"""Run V6 probe episodes in separate native environments and a frozen policy."""
import argparse
import hashlib
import os
from pathlib import Path
import random
import subprocess
import threading
import time

import jax.numpy as jnp
import numpy as np
import torch

from eval.model import load_actor
from go1study.project import ROOT, config, digest, load_json, write_json
from go1study.training import StudyBridge, registry
from mujoco_playground._src.wrapper_torch import _jax_to_torch
from tools.v3_eval import V2, base_path, store_rows
from tools.v5_calibrate import CalibrationCourse, COL, NUM_PACKET, measured_episode
from tools.v5_protocol import indices_by_band
from tools.v6_probe_protocol import complete_counts, probe_seeds


def tensor_digest(state):
    h=hashlib.sha256()
    def emit(value):
        if isinstance(value,torch.Tensor):
            t=value.detach().cpu().contiguous()
            h.update(repr((str(t.dtype),tuple(t.shape))).encode())
            h.update(t.numpy().tobytes())
        elif hasattr(value,"items"):
            for key,item in sorted(value.items(),key=lambda pair:repr(pair[0])):
                h.update(repr(key).encode())
                emit(item)
        elif isinstance(value,(list,tuple)):
            h.update(repr((type(value).__name__,len(value))).encode())
            for item in value:
                emit(item)
        else:
            h.update(repr(value).encode())
    emit(state)
    return h.hexdigest()


def training_snapshot(runner):
    alg=runner.alg
    bridge=runner.env
    storage=alg.storage
    tracked={k:v for k,v in vars(storage).items() if isinstance(v,torch.Tensor) or hasattr(v,"batch_size") or k=="step"}
    return {"model_and_normalizers":tensor_digest(alg.policy.state_dict()),"adam":tensor_digest(alg.optimizer.state_dict()),
            "ppo_storage":tensor_digest(tracked),"environment_state_id":id(bridge.env_state),
            "pending_rollout_ids":[id(x) for x in bridge.pending],
            "training_enabled":alg.policy.training}


def gpu_samples(stop, rows):
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")[0]
    cmd=["nvidia-smi","--id="+gpu,"--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"]
    while not stop.is_set():
        try:
            result=subprocess.check_output(cmd,timeout=3,text=True,stderr=subprocess.DEVNULL)
            utilization,used=map(int,result.strip().split(","))
            rows.append((time.perf_counter(),utilization,used))
        except (ValueError,subprocess.SubprocessError):
            pass
        stop.wait(.5)


def run_probe(source, train_seed, update, *, target, frontier_cap=None, runner=None, smoke=False, seed_base=None):
    target.mkdir(parents=True,exist_ok=True)
    spec=load_json(ROOT/"configs/v6.json")
    count=2 if smoke else spec["probe_per_speed_cell"]
    pool=48 if smoke else spec["probe_pool"]
    begin=time.perf_counter()
    settings=config()
    settings["course"].update(load_json(ROOT/"configs/v5_course_locked.json")["frozen_course"])
    weights=load_json(V2/"configs/v2_training_frozen.json")["weights"]
    if runner is not None:
        frozen_training=training_snapshot(runner)
    torch_cpu=torch.get_rng_state()
    torch_device=torch.cuda.get_rng_state()
    np_rng=np.random.get_state()
    py_rng=random.getstate()
    seeds=probe_seeds(spec["probe_seed"] if seed_base is None else seed_base,train_seed,update)
    rows, cases, compile_times, execution_seconds = [], [], [], []
    observations=[]
    stop=threading.Event()
    meter=threading.Thread(target=gpu_samples,args=(stop,observations),daemon=True)
    meter.start()
    try:
        with torch.random.fork_rng(devices=[0]),torch.inference_mode():
            actor=load_actor(source).requires_grad_(False)
            original=tensor_digest(actor.state_dict())
            if runner is not None:
                assert original==frozen_training["model_and_normalizers"]
            assert not actor.training
            raw=CalibrationCourse(settings,"B1",1000,24,pool,"push",weights)
            sim=StudyBridge(raw,pool,seeds[0],None,24,device_rank=0,
                            randomization_fn=registry.get_domain_randomizer(settings["task"]))
            start=time.perf_counter()
            sim.reset_fn=sim.reset_fn.lower(sim.key_reset).compile()
            reset_compile=time.perf_counter()-start
            obs=sim.reset()
            initial=sim.env_state
            selected=indices_by_band(initial.info["study_bin"],3*count).reshape(3,3,count)
            selected=selected.transpose(1,0,2).reshape(3,-1)
            ordered=torch.as_tensor(selected.reshape(-1),device="cuda")
            amp=np.zeros(pool,np.float32)
            high=np.zeros(pool,np.float32)
            ranges=[]
            for j,slots in enumerate(selected):
                lo,hi=spec["challenge_intervals"][j] if frontier_cap is None else (.8*frontier_cap,frontier_cap)
                u=np.random.default_rng(seeds[1+j]).uniform(size=len(slots))
                values=np.minimum((lo+(hi-lo)*u).astype(np.float32),
                                  np.nextafter(np.float32(hi),np.float32(lo)))
                amp[slots]=values
                high[slots]=hi
                ranges.append((lo,hi))
            planned=high>0
            info=dict(initial.info,pert_mag=jnp.asarray(amp),study_planned=jnp.asarray(planned),
                      study_episode_cap=jnp.asarray(high))
            sim.env_state=initial.replace(info=info)
            start=time.perf_counter()
            sim.step_fn=sim.step_fn.lower(sim.env_state,jnp.zeros((pool,12),jnp.float32)).compile()
            compile_times.append({"reset_lower_compile_seconds":reset_compile,
                                  "step_lower_compile_seconds":time.perf_counter()-start,
                                  "reset_execution_seconds":sim.reset_seconds[-1]})
            torch.manual_seed(seeds[4])
            trace=[]
            start=time.perf_counter()
            for _ in range(sim.max_episode_length):
                obs,_,done,extra=sim.step(actor.act(obs))
                data=sim.pending.pop()[:, :NUM_PACKET]
                measured=_jax_to_torch(sim.env_state.info["v3_packet"])
                health=_jax_to_torch(sim.env_state.info["v5_step"])
                trace.append(torch.cat((data,measured,health,done[:,None],extra["time_outs"][:,None]),dim=-1
                                       ).index_select(0,ordered))
            values=torch.stack(trace).cpu().numpy().swapaxes(0,1)
            execution_seconds.append(time.perf_counter()-start)
            snapshots={k:np.asarray(initial.info[k]) for k in ("study_bin","command","steps_until_next_pert",
                                                               "pert_duration","pert_dir")}
            qpos=np.asarray(initial.data.qpos)
            for k,(idx,data) in enumerate(zip(selected.reshape(-1),values,strict=True)):
                j=k//(3*count)
                lo,hi=ranges[j]
                case={"pair_id":k,"slot":int(idx),"interval":j,"band":int(snapshots["study_bin"][idx]),
                      "command":snapshots["command"][idx].tolist(),
                      "start_step":int(snapshots["steps_until_next_pert"][idx]),
                      "duration_steps":int(snapshots["pert_duration"][idx]),
                      "direction":snapshots["pert_dir"][idx].tolist(),"initial_qpos":qpos[idx].tolist(),
                      "amplitude":float(amp[idx]),"amplitude_lower":lo,"amplitude_upper":hi}
                assert data[0,COL["amplitude"]]==case["amplitude"] and data[0,COL["start"]]==case["start_step"]
                assert lo-1e-6<=case["amplitude"]<=hi and int(data[0,COL["bin"]])==case["band"]
                result=measured_episode(data,case,raw.dt,sim.max_episode_length,raw.stable_ticks,
                                        settings["course"]["force_epsilon"],
                                        settings["evaluation"]["post_failure_speed_error"])
                cases.append(case)
                rows.append({"pair_id":case["pair_id"],"band":case["band"],"interval":j,
                             "amplitude":case["amplitude"],"min":lo,"max":hi,
                             "direction_x":case["direction"][0],"direction_y":case["direction"][1],
                             "scheduled_tick":case["start_step"],"scheduled_duration_ticks":case["duration_steps"],
                             **result})
            assert original==tensor_digest(actor.state_dict())
            assert not any(p.requires_grad for p in actor.parameters())
    finally:
        stop.set()
        meter.join()
    assert torch.equal(torch_cpu,torch.get_rng_state()) and torch.equal(torch_device,torch.cuda.get_rng_state())
    after_np=np.random.get_state()
    assert np.array_equal(np_rng[1],after_np[1]) and np_rng[0]==after_np[0] and np_rng[2:]==after_np[2:]
    assert py_rng==random.getstate()
    if runner is not None:
        assert training_snapshot(runner)==frozen_training
    counts,n=complete_counts(rows,count,frontier_cap is not None)
    store_rows(rows,target/"episodes.csv")
    write_json(target/"cases.json",{"seeds":seeds,"cases":cases})
    nominal=len(rows)*1000
    effective=sum(row["steps"] for row in rows)
    receipt=dict(update=update,seed=train_seed,policy_sha256=digest(source),model_and_normalizers=original,
                 isolation_verified=True, optimizer_steps=0, training_snapshot_verified=runner is not None,
                 planned_cases=len(rows),counts=counts,n=n,numerical=sum(row["nonfinite_physics"] for row in rows),
                 episodes_sha256=digest(target/"episodes.csv"),case_sha256=digest(target/"cases.json"),
                 cost={"nominal_episode_steps":nominal,"used_episode_steps":effective,
                       "actual_environment_steps":pool*1000,"unused_after_episode":nominal-effective,
                       "parallel_padding_steps":pool*1000-nominal,"lower_compile":compile_times,
                       "execution_seconds":execution_seconds,"wall_seconds":time.perf_counter()-begin,
                       "shared_gpu_util_mean":float(np.mean([x[1] for x in observations])) if observations else None,
                       "shared_gpu_peak_mib":max((x[2] for x in observations),default=None),
                       "gpu_samples":len(observations)})
    write_json(target/"gpu_samples.json",observations)
    write_json(target/"receipt.json",receipt)
    print(f"V6 probe seed={train_seed} update={update} {len(rows)} episodes",flush=True)
    return receipt


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    run_probe(base_path(args.seed),args.seed,0,target=ROOT/"results/calibration"/str(args.seed),smoke=args.smoke)
