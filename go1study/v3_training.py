"""Train matched Stage 2 forks with read-only PPO and simulation instrumentation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import jax
import jax.numpy as jnp
import numpy as np
import torch
import warp

from eval.model import load_actor
from go1study.environment import CourseJoystick, PACKET_COLUMNS
from go1study.project import ROOT, config, digest, load_json, write_json
from go1study.training import StudyBridge, TimedRunner, get_rl_config, registry
from go1study.v3_ppo_audit import PPOAudit, policy_on
from mujoco_playground._src.wrapper_torch import RSLRLBraxWrapper, _jax_to_torch
from tools.v3_eval import SPEC, VARIANT, V2, base_path


class MeasuredCourse(CourseJoystick):
    def reset(self, rng):
        state=super().reset(rng)
        if hasattr(self,"starting_version"):
            version=jnp.int32(self.starting_version)
            state.info.update(study_version=version, study_episode_version=version)
        state.info.update(v3_totals=jnp.zeros(5,jnp.float32), v3_packet=jnp.zeros(5,jnp.float32),
                          v3_action=jnp.zeros(12,jnp.float32), v3_finite=jnp.bool_(True))
        return state

    def step(self,state,action):
        prev=state.info["last_act"]
        out=super().step(state,action)
        vel=self.get_local_linvel(out.data)
        w,x,y,z=out.data.qpos[3:7]
        roll=jnp.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
        pitch=jnp.arcsin(jnp.clip(2*(w*y-z*x),-1.,1.))
        delta=jnp.sum(jnp.square(action-prev))
        error=jnp.sum(jnp.square(vel[:2]-out.info["command"][:2]))
        totals=out.info["v3_totals"]+jnp.stack([vel[0],error,roll**2,pitch**2,delta])
        out.info.update(v3_totals=totals, v3_packet=totals, v3_action=action,
                        v3_finite=jnp.all(jnp.isfinite(out.data.qpos)) &
                        jnp.all(jnp.isfinite(out.data.qvel)) & jnp.isfinite(out.reward))
        return out

    def batched_step(self,wrapped,state,action):
        out=super().batched_step(wrapped,state,action)
        out.info["v3_totals"]=jnp.where(out.done[:,None],0.,out.info["v3_totals"])
        return out


class MeasuredBridge(StudyBridge):
    def __init__(self, *args, **kwargs):
        self.first_actions=None
        self.counts=[]
        super().__init__(*args,**kwargs)

    def step(self, action):
        start=time.perf_counter()
        result=RSLRLBraxWrapper.step(self,action)
        info=self.env_state.info
        if self.first_step_seconds is None:
            self.first_step_seconds=time.perf_counter()-start
            self.first_actions=(action.detach().clone(),_jax_to_torch(info["v3_action"]).clone())
        _, _, done, extra = result
        rows=torch.cat((_jax_to_torch(info["study_packet"]),_jax_to_torch(info["v3_packet"]),
                        extra["time_outs"].reshape(-1,1)),dim=1)
        self.pending.append((rows,done.bool()))
        self.counts.append(torch.stack(((action.abs()>1).sum(), (~torch.isfinite(action)).sum(),
                                         (~_jax_to_torch(info["v3_finite"])).sum())))
        return result

    def finish_measurements(self, horizon, failure_rmse):
        count=torch.stack(self.counts).sum(0).cpu().tolist()
        rows, ends=tuple(zip(*self.pending))
        selected=torch.stack(rows)[torch.stack(ends)].cpu().numpy()
        denom=sum(mask.numel() for mask in ends)*self.num_actions
        self.counts.clear()
        self.pending.clear()
        return {"motion_by_speed":motion_rows(selected,horizon,failure_rmse),
                "raw_action_clip_fraction":count[0]/denom,"nonfinite_actions":count[1],"nonfinite_physics":count[2]}


def motion_rows(rows,horizon,failure_rmse):
    at={name:i for i,name in enumerate(PACKET_COLUMNS)}
    outputs=[]
    for band in range(3):
        group=rows[rows[:,at["bin"]]==band]
        if len(group)==0:
            outputs.append({"band":band,"completed":0})
            continue
        step=group[:,at["episode_step"]]
        failed=group[:,at["failed"]].astype(bool)
        planned=group[:,at["planned"]].astype(bool)
        exposed=group[:,at["exposed"]].astype(bool)
        recovered=group[:,at["recovered"]].astype(bool)
        survived=group[:,-1].astype(bool)&~failed&(step>=horizon)
        score=group[:,at["tracking_sum"]]/horizon
        early=planned&failed&(step<=group[:,at["start"]])
        vx,error,roll,pitch,smooth=group[:,len(PACKET_COLUMNS):-1].T
        outputs.append({"band":band,"completed":int(len(group)),"survived":int(survived.sum()),
                        "task_success":int((survived&(score>=.8)).sum()),"episode_length":float(step.mean()),
                        "average_forward_speed":float((vx/step).mean()),"full_horizon_tracking":float(score.mean()),
                        "fixed_horizon_rmse":float(np.sqrt((error+(horizon-step)*failure_rmse**2)/horizon).mean()),
                        "roll_rms_deg":float(np.degrees(np.sqrt(roll/step)).mean()),
                        "pitch_rms_deg":float(np.degrees(np.sqrt(pitch/step)).mean()),
                        "action_delta":float((smooth/step).mean()),"planned":int(planned.sum()),
                        "pre_push_failure":int(early.sum()),"exposed":int(exposed.sum()),
                        "recovered":int(recovered.sum()),"recovered_and_survived":int((recovered&survived).sum())})
    return outputs


class DiagnosticRunner(TimedRunner):
    def save(self, path, infos=None):
        if Path(path).name.startswith("update_"):
            super().save(path, infos=infos)


def check_initial(runner, source, checkpoint, folder):
    model=runner.alg.policy
    fixed=runner.env.get_observations()[:128].clone()
    with torch.random.fork_rng(devices=[0]), torch.no_grad():
        original=load_actor(source)
        expected=policy_on(original,fixed)
        deterministic=original.act_inference(fixed)
        old_stats={k:v.detach().clone() for k,v in original.state_dict().items() if "obs_normalizer." in k}
        assert all(torch.equal(v.cpu(),checkpoint["model_state_dict"][k]) for k,v in model.state_dict().items())
        runner.train_mode()
        actual=policy_on(model,fixed)
        assert all(torch.equal(old,new) for old,new in zip(expected,actual))
        assert torch.equal(deterministic,model.act_inference(fixed))
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in old_stats.items())
    tensors={k:v.cpu() for k,v in fixed.items()}
    np.savez_compressed(folder/"probe_observations.npz",**{k:v.numpy() for k,v in tensors.items()})
    return fixed, {"baseline_sha256":digest(source),"probe_sha256":digest(folder/"probe_observations.npz"),
                   "exact":{"actor_mean":True,"actor_std":True,"critic":True,"normalizers":True,"deterministic_action":True},
                   "optimizer_initial_entries":len(runner.alg.optimizer.state)}


def finite_json(value):
    """Keep a numerical alert when a measurement cannot be represented in JSON."""
    if isinstance(value,float) and not math.isfinite(value):
        return None
    if isinstance(value,list):
        return [finite_json(v) for v in value]
    if isinstance(value,dict):
        return {k:finite_json(v) for k,v in value.items()}
    return value


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--base",action="store_true")
    a=parser.parse_args()
    spec=load_json(SPEC)
    frozen=load_json(V2/"configs/v2_training_frozen.json")
    extras=ROOT/"configs/v3_followups.json"
    alternatives=load_json(extras) if extras.exists() else {}
    condition=(spec["conditions"]|alternatives).get(a.group)
    if a.base:
        assert a.group=="BASE" and a.seed in spec["holdout_training_seeds"]
        condition={"cap":0.0,"learning_rate":frozen["weights"]["base_learning_rate"]}
    else:
        assert condition is not None
        assert a.seed in spec["development_seeds"]+spec["holdout_training_seeds"]
    selected=frozen["base_budget"] if a.base else frozen["budget"]
    envs, updates, steps=(selected[k] for k in ("environments","updates","steps_per_update"))
    checkpoints=[0,updates] if a.base else spec["updates"]
    if a.smoke:
        envs,updates,checkpoints=128,5,[0,1,5]
    condition_sha=hashlib.sha256(json.dumps(condition,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    location="smoke" if a.smoke else "diagnostic"
    folder=(ROOT/"logs/base"/str(a.seed)) if a.base else ROOT/"logs"/location/a.group/str(a.seed)
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"receipt.json"
    if receipt.exists():
        assert load_json(receipt)["condition"]==condition
        return
    if (folder/"configuration.json").exists():
        raise RuntimeError(f"Incomplete run exists: {folder}")
    assert torch.cuda.device_count()==len(jax.devices("gpu"))==1
    began=time.perf_counter()
    effective=a.seed if a.base else a.seed+load_json(ROOT/"configs/v2.json")["stage2_rng_offset"]
    random.seed(effective)
    np.random.seed(effective)
    torch.manual_seed(effective)
    torch.set_num_threads(2)
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    settings=config()
    settings["course"].update(load_json(ROOT/"configs/v2.json")["course"])
    settings["course"]["maximum"]=condition["cap"]
    if condition["cap"]==0:
        settings["course"]["push_episode_probability"]=0.0
    phase="base" if a.base else "push"
    course=MeasuredCourse(settings,"BASE" if a.base else "B0",updates,steps,envs,phase,frozen["weights"])
    bridge=MeasuredBridge(course,envs,effective,None,steps,device_rank=0,
                         randomization_fn=registry.get_domain_randomizer(settings["task"]))
    rl=get_rl_config(settings["task"])
    rl.obs_groups={"policy":["state"],"critic":["privileged_state"]}
    rl.seed=effective
    rl.logger="tensorboard"
    rl.run_name=f"{a.group}-{a.seed}"
    rl.num_steps_per_env=steps
    rl.max_iterations=updates
    rl.algorithm.learning_rate=condition["learning_rate"]
    rl.algorithm.schedule=condition.get("schedule","fixed")
    train=rl.to_dict()
    write_json(folder/"configuration.json",{"condition":condition,"seed":a.seed,"runtime_seed":effective,"phase":phase,
               "envs":envs,"updates":updates,"steps":steps,"checkpoints":checkpoints,"rsl_rl":train,"environment":course._config.to_dict(),
               "configuration_sha256":digest(SPEC),"condition_sha256":condition_sha,"slurm_job":os.environ.get("SLURM_JOB_ID"),
               "slurm_step":os.environ.get("SLURM_STEP_ID"),"gpu":torch.cuda.get_device_name(0)})
    runner=DiagnosticRunner(bridge,train,log_dir=str(folder),device="cuda:0")
    alg=runner.alg
    source=base_path(a.seed) if not a.base else None
    initial=None
    if source is not None:
        state=torch.load(source,map_location="cpu",weights_only=False)
        alg.policy.load_state_dict(state["model_state_dict"],strict=True)
        assert not alg.optimizer.state
        fixed,initial=check_initial(runner,source,state,folder)
        if condition.get("restore_adam"):
            alg.optimizer.load_state_dict(state["optimizer_state_dict"])
            for group in alg.optimizer.param_groups:
                group["lr"]=condition["learning_rate"]
        if condition.get("freeze_norm"):
            alg.policy.update_normalization=lambda obs: None
        if "exploration_scale" in condition:
            with torch.no_grad():
                alg.policy.std.mul_(condition["exploration_scale"])
        initial.update(optimizer_used="restored Adam state" if condition.get("restore_adam") else "new Adam",
                       actual_optimizer_entries=len(alg.optimizer.state),learning_rate=alg.optimizer.param_groups[0]["lr"])
        write_json(folder/"initialization.json",initial)
    else:
        fixed=bridge.get_observations()[:128].clone()
    monitor=PPOAudit(alg,fixed,bridge)
    native_update=alg.update
    alg.update=lambda: monitor.audit_update(native_update)
    native_log=runner.logger.log
    save_states={}
    observed=[]
    def save(n):
        path=folder/f"update_{n:04d}.pt"
        runner.save(str(path),infos={"completed_ppo_updates":n})
        save_states[str(n)]=digest(path)
    save(0)
    zero={name:p.detach().clone() for name,p in alg.policy.state_dict().items()}
    original_act=alg.act
    def first_act(obs):
        assert all(torch.equal(value,alg.policy.state_dict()[name]) for name,value in zero.items())
        alg.act=original_act
        write_json(folder/"pre_rollout_state_check.json",{"identical_after_learn_reset_and_train_mode":True,"update":0})
        return original_act(obs)
    alg.act=first_act
    with (folder/"ppo_updates.jsonl").open("w",buffering=1) as stream:
        def measure(**kwargs):
            n=kwargs["it"]+1
            actual=bridge.finish_measurements(course._config.episode_length,settings["evaluation"]["post_failure_speed_error"])
            record={"update":n,"timing":{"rollout_seconds":kwargs["collect_time"],"learning_seconds":kwargs["learn_time"]},
                    "losses":kwargs["loss_dict"],**monitor.update_log,**actual}
            stream.write(json.dumps(finite_json(record),allow_nan=False,separators=(",",":"))+"\n")
            observed.append(n)
            if n in checkpoints:
                save(n)
            if n==1 or n==updates or n%10==0:
                print(f"{a.group}/{a.seed} completed update {n}/{updates}",flush=True)
            native_log(**kwargs)
        runner.logger.log=measure
        runner.learn(num_learning_iterations=updates,init_at_random_ep_len=False)
    assert observed==list(range(1,updates+1))
    assert set(save_states)==set(map(str,checkpoints))
    write_json(folder/"ppo_correctness.json",{"first_rollout":monitor.first_rollout,"timeout":monitor.timeout_proof,
               "ppo_sha256":digest(Path(__import__("rsl_rl.algorithms.ppo",fromlist=["PPO"]).__file__))})
    final=folder/f"update_{updates:04d}.pt"
    if a.base:
        (folder/"final.pt").hardlink_to(final)
    write_json(receipt,{"condition":condition,"condition_sha256":condition_sha,"seed":a.seed,"group":a.group,"completed_updates":updates,
                       "environment_steps":updates*envs*steps,"init":initial,"checkpoint_sha256":digest(final),
                       "checkpoint_hashes":save_states,"wall_seconds":time.perf_counter()-began,
                       "time_first_step":bridge.first_step_seconds,"reset_seconds":bridge.reset_seconds,
                       "checkpoint_seconds":sum(runner.checkpoint_seconds)})


if __name__=="__main__":
    main()
