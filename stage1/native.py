"""Run the pinned official RSL-RL script with auditable logging compatibility hooks."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from absl import app

from train.run import dump, init_sha, sha


def run(seed, profile, implementation):
    settings=json.loads(Path("stage1/configs/protocol.json").read_text())["official_baseline"]
    out=(Path("stage1/data/native")/profile/str(seed)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    logroot=out/"upstream_logs"
    logroot.mkdir()
    source=Path("vendor/playground/learning/train_rsl_rl.py").resolve()
    pristine=source.read_text()
    target='"/tmp/rslrl-training-logs/"'
    assert pristine.count(target)==2
    adjusted=pristine.replace(target,repr(str(logroot)))
    scope={"__name__":"stage1._official_entry","__file__":str(source),"__package__":"learning"}
    exec(compile(adjusted,str(source),"exec"),scope)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    started=time.perf_counter()

    class LoggedRunner(OnPolicyRunner):
        def __init__(self,env,train_cfg,log_dir,device):
            assert env.__class__.__name__=="RSLRLBraxWrapper"
            raw=env.env.env.unwrapped
            # Playground v0.2 does not expose the metadata field RSL-RL 3.2 requires.
            env.cfg=raw._config.to_dict()
            untouched=json.loads(json.dumps(train_cfg))
            super().__init__(env,train_cfg,log_dir,device)
            impl_effective=raw.mjx_model.impl.value
            assert impl_effective==implementation
            assert untouched["max_iterations"]==settings["updates"]
            assert untouched["num_steps_per_env"]==settings["rollout_steps"]
            assert env.num_envs==settings["num_envs"]
            assert self.policy_cfg["actor_obs_normalization"] and self.policy_cfg["critic_obs_normalization"]
            assert not self.alg.optimizer.state
            self.plan=untouched
            self.initial_model=init_sha(self.alg.policy.state_dict())
            model=env.env.env.env._mjx_model_v
            randomized={}
            for field in ("body_mass","geom_friction","body_ipos","dof_frictionloss"):
                a=np.asarray(getattr(model,field))
                randomized[field]=dict(min=float(a.min()),max=float(a.max()),changed=int((a.max(0)>a.min(0)).sum()))
                assert randomized[field]["changed"]
            dump(out/"effective.json",dict(official_entry_sha256=sha(source),impl=implementation,
                 official_cli_default_impl=settings["cli_default_impl"],env_cfg=env.cfg,ppo=untouched,
                 effective_policy=json.loads(json.dumps(self.policy_cfg)),batch=env.num_envs,
                 seed=seed,slurm_job=os.getenv("SLURM_JOB_ID"),slurm_step=os.getenv("SLURM_STEP_ID"),
                 torch_initial_model_sha256=self.initial_model,randomized=randomized,
                 changes=["logging path moved to the experiment directory",
                          "native wrapper cfg exposed to RSL-RL 3.2 logger",
                          "Torch, NumPy and Python seeded to match native environment seed",
                          "read-only loss/throughput sampling and fixed-iteration checkpoint copies",
                          *([] if profile!="smoke" else ["smoke only: three PPO updates"])]))

        def learn(self,num_learning_iterations,init_at_random_ep_len):
            assert not init_at_random_ep_len
            actual=3 if profile=="smoke" else num_learning_iterations
            checkpoints={actual} if profile=="smoke" else set(settings["checkpoints"])
            last=0
            snapshot_sha={}
            old_log=self.logger.log

            def snapshot(n):
                f=out/f"update_{n:04d}.pt"
                self.save(str(f),infos={"seed":seed,"update":n,"source":"stock official wrapper","impl":implementation})
                snapshot_sha[str(n)]=sha(f)

            snapshot(0)
            with (out/"training.jsonl").open("w",buffering=1) as stream:
                def log(**kw):
                    nonlocal last
                    last=kw["it"]+1
                    losses={k:float(v) for k,v in kw["loss_dict"].items()}
                    if not np.isfinite(list(losses.values())).all():
                        raise FloatingPointError(f"Non-finite official PPO loss at update {last}")
                    old_log(**kw)
                    reward=self.logger.rewbuffer
                    lengths=self.logger.lenbuffer
                    row=dict(update=last,rollout_seconds=kw["collect_time"],learn_seconds=kw["learn_time"],
                             loss=losses,action_std=float(kw["action_std"].mean()),
                             reward_mean=statistics.mean(reward) if reward else None,
                             episode_length_mean=statistics.mean(lengths) if lengths else None)
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
                    if last in checkpoints:
                        snapshot(last)
                self.logger.log=log
                super().learn(actual,init_at_random_ep_len)
            torch.cuda.synchronize()
            assert last==actual and self.alg.optimizer.state
            assert init_sha(self.alg.policy.state_dict())!=self.initial_model
            assert all(torch.isfinite(x).all() for x in self.alg.policy.state_dict().values())
            dump(out/"receipt.json",dict(seed=seed,profile=profile,impl=implementation,
                 budget_steps=actual*settings["rollout_steps"]*settings["num_envs"],updates=actual,
                 elapsed_seconds=time.perf_counter()-started,snapshots=snapshot_sha,
                 init_sha=self.initial_model,torch_peak_bytes=torch.cuda.max_memory_allocated()))

    scope["OnPolicyRunner"]=LoggedRunner
    print("Official source",source,sha(source),"seed",seed,"profile",profile,"impl",implementation,flush=True)
    argv=[str(source),f'--env_name={settings["env_name"]}',f'--num_envs={settings["num_envs"]}',
          f'--impl={implementation}', f'--seed={seed}', '--device=cuda:0',
          f'--wp_kernel_cache_dir={os.environ["WARP_CACHE_PATH"]}',f'--suffix={profile}-{seed}']
    app.run(scope["main"],argv=argv)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=int)
    p.add_argument("profile",choices=("smoke","dev","formal"))
    args=p.parse_args()
    lock=Path("stage1/configs/native_runtime.json")
    impl=json.loads(lock.read_text())["impl"] if lock.exists() else "jax"
    if args.profile=="formal":
        manifest=json.loads(Path("stage1/configs/formal_plan.json").read_text())
        assert args.seed in manifest["training_seeds"]
        assert sha(lock)==manifest["native_runtime_sha256"]
        assert sha(Path("stage1/configs/protocol.json"))==manifest["protocol_sha256"]
    if args.profile!="smoke" and not lock.is_file():
        p.error("verify the official smoke before freezing native development")
    run(args.seed,args.profile,impl)
