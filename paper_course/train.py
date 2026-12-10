"""Run the exact pinned official Brax entry with fixed or adaptive course sampling."""
import argparse
import hashlib
import importlib.metadata as md
import inspect
import json
from pathlib import Path
import sys
import time

from brax.io import model
from brax.training.agents.ppo import train as ppo
import jax
import jax.numpy as jp
from mujoco_playground import registry
import numpy as np

from brax_diagnostics.instrument import compile_source, once
from brax_diagnostics.plan import TASK, schedule, write_json
from brax_dr.randomization import audit
from paper_course.curriculum import Curriculum, State
from paper_course.integration import patch_environment, patch_trainer

ROOT=Path("paper_course")
FROZEN=ROOT/"configs"/"frozen.json"
GROUPS=("A","B","G","G-R")
SEEDS=(9001,101,202,303)
COUNTERS=("natural_completed","interrupted_or_short","linear_success","yaw_success",
          "joint_success","actor_reward_command_different","periodic_partial")

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd,"sha256").hexdigest()

def train(group,seed,stage,out_root):
    if stage=="formal":
        seal=read(ROOT/"data"/"DEVELOPMENT_GATE.json")
        assert seed!=9001 and seal["status"]=="PASS" and seal["protocol_sha256"]==sha(FROZEN)
    else:
        assert seed==9001
    assert (out_root.parent/"course_tests_passed").exists() or (ROOT/"data"/"course_tests_passed").exists()
    output=out_root/f"{group}_{seed}"
    output.mkdir(parents=True,exist_ok=False)
    patch_dir=output/"source_patches"
    frozen=read(FROZEN)
    baseline=read(ROOT/"configs"/"brax_baseline.json")["runtime"]
    recipe=dict(baseline["official_recipe"])
    if stage=="smoke":
        recipe.update(num_timesteps=163840,num_evals=2)
    schedule_cfg=schedule(recipe)
    planned=schedule_cfg["realized_env_steps"]
    snapshots={"100":planned} if stage=="smoke" else dict(schedule_cfg["checkpoints"])
    expected_phases={v:k for k,v in snapshots.items()}
    batch=int(schedule_cfg["update_env_steps"])
    interval=planned//max(recipe["num_evals"]-1,1)
    observed_steps=set(expected_phases)|set(range(interval,planned+1,interval))|{batch}
    course=Curriculum(frozen,group)
    assets=read(Path("brax_dr/configs/upstream_receipt.json"))
    for item in assets["verified"]:
        assert sha(Path("vendor/playground")/item["file"])==item["sha256"],item
    for dist,expected in baseline["versions"].items():
        try:
            actual_version=md.version(dist)
        except md.PackageNotFoundError:
            actual_version=None
        assert expected==actual_version,dist
    devices=jax.local_devices()
    assert len(devices)==4 and all("A800" in d.device_kind for d in devices),devices
    (output/"checkpoints").mkdir()
    (output/"course").mkdir()

    def boot(params):
        digest=hashlib.sha256()
        for tree in params:
            for leaf in jax.tree.leaves(tree):
                arr=np.asarray(leaf)
                assert np.isfinite(arr).all()
                digest.update(str((arr.shape,arr.dtype)).encode())
                digest.update(arr.tobytes())
        write_json(output/"INITIAL_NETWORK.json",{"seed":seed,"tree_sha256":digest.hexdigest()})
        if stage=="formal":
            for other in GROUPS:
                match=out_root/f"{other}_{seed}"/"INITIAL_NETWORK.json"
                if match.is_file():
                    assert read(match)["tree_sha256"]==digest.hexdigest(), other

    def on_step(step,params,weights):
        t=int(step)
        state=State(*weights)
        assert np.all(np.isfinite(np.array(state.weights))) and np.isfinite(state.reward_sum)
        assert int(np.asarray(state.exposure,dtype=np.int64).sum())==t,t
        dest=output/"course"/f"step_{t:012d}.npz"
        assert not dest.exists()
        course.save(dest,state)
        w=np.asarray(state.weights)
        active=int(np.prod(np.count_nonzero(w.reshape(2,course.n),axis=1))) if group=="B" else int(np.count_nonzero(w))
        report=dict(step=t,supported=active,
                    reward_sum=float(state.reward_sum), **dict(zip(COUNTERS,map(int,state.counters),strict=True)))
        with (output/"course.jsonl").open("a") as fd:
            fd.write(json.dumps(report)+"\n")
        if t in expected_phases:
            label=expected_phases[t]
            path=output/"checkpoints"/f"p{label}.params"
            temp=path.with_suffix(".tmp")
            model.save_params(temp,params)
            temp.replace(path)
            print("PAPER_CHECKPOINT",group,seed,label,t,flush=True)

    def observe(step,params,weights):
        interval_hit=(step%interval)==0
        do=(interval_hit | (step==batch) | jp.any(jp.stack([step==n for n in expected_phases]))) & (jax.lax.axis_index("i")==0)
        def send(_):
            jax.debug.callback(on_step,step,params,weights)
        jax.lax.cond(do,send,lambda _:None,operand=None)

    signature=inspect.signature(ppo.train)
    patch_environment(course,patch_dir)
    patched=patch_trainer(ppo,course,observe,boot,patch_dir)

    def checked_train(*args,**kwargs):
        binding=signature.bind(*args,**kwargs)
        binding.apply_defaults()
        actual=binding.arguments
        inherited=dict(baseline["ppo"])
        assert actual["randomization_fn"] is registry.get_domain_randomizer(TASK)
        assert actual["restore_params"] is None and actual["restore_checkpoint_path"] is None
        inherited["seed"]=seed
        if stage=="smoke":
            inherited.update(num_timesteps=recipe["num_timesteps"],num_evals=recipe["num_evals"])
        only={k:v for k,v in actual.items() if isinstance(v,(int,float,bool,str,type(None)))}
        assert inherited==only,{k:(inherited.get(k),only.get(k)) for k in inherited.keys()|only.keys() if inherited.get(k)!=only.get(k)}
        env=actual["environment"]
        assert json.loads(json.dumps(env._config.to_dict()))==baseline["environment"]
        assert json.loads(json.dumps(actual["network_factory"].keywords))==recipe["network_factory"]
        env._paper_training=True
        if group=="G-R":
            env._config.reward_config.scales.action_rate=0.
        assert env.action_size==12 and np.isclose(env.dt,.02) and np.isclose(env.sim_dt,.004)
        runtime=dict(group=group,seed=seed,stage=stage,ppo=only, environment=env._config.to_dict(),
                     versions=baseline["versions"],model=baseline["official_recipe"]["network_factory"],
                     domain_randomization=True,devices=[d.device_kind for d in devices],protocol_sha256=sha(FROZEN),
                     planned_environment_steps=planned,planned_checkpoints=snapshots)
        write_json(output/"runtime.json",runtime)
        print("EFFECTIVE_CONFIG",json.dumps(runtime),flush=True)
        base_wrap=actual["wrap_env_fn"]

        def wrap(native,**opts):
            wrapped=base_wrap(native,**opts)
            name="training" if native is env else "internal_eval"
            expected=actual["num_envs"]//len(devices) if name=="training" else actual["num_eval_envs"]
            audit(native,wrapped,opts["randomization_fn"],output/f"randomization_{name}",expected)
            return wrapped

        started=time.monotonic()
        phases=[]
        orig_progress=actual["progress_fn"]
        def progress(step,metrics):
            scalar={key:float(val) for key,val in metrics.items() if np.asarray(val).ndim==0}
            assert np.isfinite(list(scalar.values())).all()
            record=dict(step=int(step),seconds=time.monotonic()-started,**scalar)
            phases.append(record)
            with (output/"progress.jsonl").open("a") as fd:
                fd.write(json.dumps(record)+"\n")
            orig_progress(step,metrics)

        actual["wrap_env_fn"]=wrap
        actual["progress_fn"]=progress
        make,params,metrics=patched(*binding.args,**binding.kwargs)
        jax.effects_barrier()
        assert phases[-1]["step"]==planned
        finished=list((output/"course").glob("step_*.npz"))
        assert len(finished)==len(observed_steps),(len(finished),observed_steps)
        nominal=registry.load(TASK,config_overrides={"impl":"jax"})
        keys=jax.random.split(jax.random.PRNGKey(590001),16)
        obs=jax.jit(jax.vmap(nominal.reset))(keys).obs
        actions=jax.jit(make(params,deterministic=True))(obs,jax.random.PRNGKey(0))[0]
        shapes={key:list(v.shape[1:]) for key,v in obs.items()}
        assert shapes=={"state":[48],"privileged_state":[123]} and actions.shape==(16,12)
        np.savez_compressed(output/"probe.npz",**{k:np.asarray(v) for k,v in obs.items()},action=np.asarray(actions))
        native_path=list((output/"native").glob(f"*/checkpoints/{planned:012d}"))
        assert len(native_path)==1 and (output/"checkpoints"/"p100.params").exists()
        write_json(output/"TRAINING_COMPLETE.json",dict(actual_environment_steps=planned,elapsed_seconds=time.monotonic()-started,
                   checkpoints={k:sha(output/"checkpoints"/f"p{k}.params") for k in snapshots},
                   samples_logged=len(finished),observations=shapes,actions=12,protocol_sha256=sha(FROZEN)))
        return make,params,metrics
    ppo.train=checked_train
    entry=Path("vendor/playground/learning/train_jax_ppo.py")
    old=entry.read_text()
    new=once(old,'  print("Starting inference...")\n','  return  # Frozen motion evaluation is a separate app.\n\n  print("Starting inference...")\n')
    sys.argv=[str(entry),f"--env_name={TASK}",f"--seed={seed}","--domain_randomization=True",
              f"--logdir={output.resolve()/'native'}"]
    if stage=="smoke":
        sys.argv.extend(["--num_timesteps=163840","--num_evals=2"])
    compile_source(entry,old,new,dict(__name__="__main__",__file__=str(entry)),patch_dir)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=GROUPS)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("stage",choices=("smoke","development","formal"))
    args=p.parse_args()
    train(args.group,args.seed,args.stage,ROOT/"data"/args.stage)
