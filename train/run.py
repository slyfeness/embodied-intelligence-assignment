"""Train one clean Go1 policy with the pinned RSL-RL PPO runner."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import warp
from rsl_rl.runners import OnPolicyRunner
from mujoco_playground.config.locomotion_params import rsl_rl_config

from curriculum.method import save_state
from train.bridge import COLUMNS, CourseBridge


def dump(path,obj):
    path=Path(path)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def init_sha(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def policy_config(seed):
    cfg=rsl_rl_config("Go1JoystickFlatTerrain")
    cfg.seed=seed
    cfg.logger="tensorboard"
    cfg.obs_groups={"policy":["state"],"critic":["privileged_state"]}
    # Use RSL-RL's native observation normalization on both observation groups.
    cfg.policy.actor_obs_normalization=bool(cfg.empirical_normalization)
    cfg.policy.critic_obs_normalization=bool(cfg.empirical_normalization)
    cfg.save_interval=999_999
    return cfg


def randomization_audit(bridge):
    # Brax auto reset -> EpisodeWrapper -> domain randomized vmap.
    model=bridge.env.env.env._mjx_model_v
    fields={}
    for name in ("geom_friction","body_mass","body_ipos","dof_frictionloss","dof_armature","qpos0"):
        actual=np.asarray(getattr(model,name))
        fields[name]={"shape":list(actual.shape),"min":actual.min(axis=0).tolist(),
                      "max":actual.max(axis=0).tolist(),"variable_entries":int(np.count_nonzero(actual.max(axis=0)-actual.min(axis=0)))}
    for name in ("geom_friction","body_mass","body_ipos","dof_frictionloss"):
        assert fields[name]["variable_entries"]>0,name
    return fields


def run(args):
    raw=json.loads(args.config.read_text())
    spec=raw["training"]|dict(bounds=raw["bounds"],threshold=raw["threshold"])
    if args.smoke:
        spec.update(environments=128,updates=3,episode_steps=32)
    if args.kind=="formal":
        assert not args.smoke and args.seed in raw["formal_seeds"] and raw["frozen"]
    else:
        assert args.seed==raw["development_seed"]
    output=args.output
    output.mkdir(parents=True,exist_ok=False)
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    begun=time.perf_counter()
    bridge=CourseBridge(args.arm,args.seed,spec)
    cfg=policy_config(args.seed)
    cfg.max_iterations=spec["updates"]
    cfg.num_steps_per_env=spec["rollout_steps"]
    runner=OnPolicyRunner(bridge,cfg.to_dict(),str(output),device="cuda:0")
    actor_dim,critic_dim=bridge.num_obs[0],bridge.num_privileged_obs[0]
    assert (actor_dim,critic_dim,bridge.num_actions)==(48,123,12)
    assert not runner.alg.optimizer.state
    assert bridge.runtime_config.reward_config.scales.action_rate==(0. if args.arm=="G-R" else -.01)
    dump(output/"randomization.json",randomization_audit(bridge))
    initial=init_sha(runner.alg.policy.state_dict())
    dump(output/"effective_config.json",dict(method=args.arm,seed=args.seed,scope=args.kind,settings=spec,
        config_sha256=sha(args.config),rsl_rl=cfg.to_dict(),go1=bridge.runtime_config.to_dict(),init_model_sha256=initial,
        actor_dim=actor_dim,critic_dim=critic_dim,action_dim=bridge.num_actions,
        gpu=torch.cuda.get_device_name(0),slurm_job=os.getenv("SLURM_JOB_ID"),slurm_step=os.getenv("SLURM_STEP_ID")))
    checkpoints={0,spec["updates"]}
    if not args.smoke:
        checkpoints.update(round(spec["updates"]*ratio) for ratio in (.25,.5,.75))
    saves={}
    def snapshot(n):
        checkpoint=output/f"update_{n:04d}.pt"
        runner.save(str(checkpoint),infos={"updates":n,"method":args.arm,"seed":args.seed})
        save_state(output/f"course_{n:04d}.json",bridge.mask,n,args.arm,bridge.bounds,bridge.threshold)
        saves[str(n)]=sha(checkpoint)
    snapshot(0)
    old_log=runner.logger.log
    last=0
    open_set=np.asarray(bridge.mask,bool)
    starts=np.bincount(np.asarray(bridge.env_state.info["grid_cell"])[:,0]*6+np.asarray(bridge.env_state.info["grid_cell"])[:,1],minlength=36)
    with gzip.open(output/"episodes.csv.gz","wt",compresslevel=3,newline="") as tape, \
         (output/"training.jsonl").open("w",buffering=1) as log:
        events=csv.writer(tape)
        events.writerow(("tick","environment",*COLUMNS,"r_v_fixed","r_yaw_fixed"))
        def record(**kwargs):
            nonlocal last,open_set
            last=int(kwargs["it"])+1
            packets,ends=zip(*bridge.packets)
            bridge.packets.clear()
            ended=torch.stack(ends).bool()
            samples=torch.stack(packets)[ended].detach().cpu().numpy()
            positions=torch.nonzero(ended,as_tuple=False).detach().cpu().numpy()
            for (tick,envid),row in zip(positions,samples,strict=True):
                events.writerow((bridge.clock-len(packets)+1+tick,envid,*row,row[4]/spec["episode_steps"],row[5]/spec["episode_steps"]))
            active=np.asarray(bridge.mask,bool)
            opened=np.argwhere(active & ~open_set).tolist()
            open_set=active
            losses={k:float(v) for k,v in kwargs["loss_dict"].items()}
            if not np.isfinite(samples).all() or not all(np.isfinite(v) for v in losses.values()):
                dump(output/"numerical_error.json",{"update":last,"samples_nonfinite":not np.isfinite(samples).all()})
                raise FloatingPointError("Non-finite PPO or episode feedback")
            log.write(json.dumps(dict(update=last,tick=bridge.clock,rollout_seconds=float(kwargs["collect_time"]),
                learn_seconds=float(kwargs["learn_time"]),ended=len(samples),
                mean_episode_return=float(samples[:,8].mean()) if len(samples) else None,
                mean_linear_reward=float((samples[:,4]/spec["episode_steps"]).mean()) if len(samples) else None,
                mean_yaw_reward=float((samples[:,5]/spec["episode_steps"]).mean()) if len(samples) else None,
                open_cells=int(active.sum()),mask=active.tolist(),opened=opened,losses=losses),allow_nan=False)+"\n")
            if last in checkpoints:
                snapshot(last)
            old_log(**kwargs)
        runner.logger.log=record
        runner.learn(num_learning_iterations=spec["updates"],init_at_random_ep_len=False)
    torch.cuda.synchronize()
    assert last==spec["updates"] and bridge.clock==last*spec["rollout_steps"]
    final=torch.load(output/f"update_{last:04d}.pt",map_location="cpu",weights_only=False)
    assert final["optimizer_state_dict"]["state"]
    assert init_sha(final["model_state_dict"])!=initial
    assert all(torch.isfinite(x).all() for x in final["model_state_dict"].values())
    active_cells=np.asarray(bridge.env_state.info["grid_cell"])
    active_steps=np.asarray(bridge.env_state.info["grid_totals"])[:,2].astype(int)
    active_commands=np.asarray(bridge.env_state.info["command"])
    with (output/"final_active_episodes.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("environment","vx_bin","yaw_bin","vx_cmd","yaw_cmd","steps"))
        for env,(cell,command,n) in enumerate(zip(active_cells,active_commands,active_steps,strict=True)):
            writer.writerow((env,*cell,command[0],command[2],n))
    dump(output/"receipt.json",dict(arm=args.arm,seed=args.seed,scope=args.kind,smoke=args.smoke,
        updates=last,steps=bridge.clock*bridge.num_envs,seconds=time.perf_counter()-begun,
        checkpoint_sha256=saves,init_model_sha256=initial,course_state_sha256=sha(output/f"course_{last:04d}.json"),
        initial_bin_counts=starts.reshape(6,6).tolist(),final_open_bins=int(np.asarray(bridge.mask).sum()),
        maximum_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
    print(f"{args.arm}/{args.seed}: {last} native PPO updates saved",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--arm",choices=("F","B","G","G-R"),required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--kind",choices=("development","formal"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())


if __name__=="__main__":
    main()
