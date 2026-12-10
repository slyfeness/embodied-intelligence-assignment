"""Run the pinned Go1 entry with official domain randomization and checkpoint observers."""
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
from brax_dr.randomization import audit, smoke

ROOT = Path("brax_dr")
SEEDS = (9001,101,202,303)
PUBLIC_PARENT = "4bac1910ebbd2879c6ed2860b0dac067b90b2377"
FORMAL_PLAN_SHA = "44c573adbfc7339f0589861d0f023371abda488a5107437cc0ad1057e6482246"


def load_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd,"sha256").hexdigest()


def constant_fields(arguments):
    return {k:v for k,v in arguments.items() if isinstance(v,(str,float,int,bool,type(None)))}


def train(seed, base):
    assert (base/"smoke"/"PASS.json").is_file(), "M2 must pass"
    if seed != 9001:
        frozen = load_json(base/"FROZEN_FORMAL.json")
        assert frozen["m3_status"]=="PASS" and list(frozen["formal_seeds"])==[101,202,303]
    path = base/f"seed_{seed}"
    path.mkdir(exist_ok=False,parents=True)
    checkpoints = path/"checkpoints"
    checkpoints.mkdir()
    previous = load_json(ROOT/"configs"/"previous_runtime.json")
    previous_plan = load_json(ROOT/"configs"/"previous_plan.json")
    source_receipt = load_json(ROOT/"configs"/"upstream_receipt.json")
    for item in source_receipt["verified"]:
        assert digest(Path("vendor/playground")/item["file"])==item["sha256"], item
    assert digest(Path("stage1/configs/formal_plan.json"))==FORMAL_PLAN_SHA
    versions = {}
    for package in previous["versions"]:
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = None
    assert versions==previous["versions"]
    devices = jax.local_devices()
    assert len(devices)==4 and all("A800" in d.device_kind for d in devices), devices
    write_json(path/"hardware.json",dict(devices=[d.device_kind for d in devices],topology="single-process Brax pmap x4"))
    ppo_original = ppo.train
    start = time.monotonic()
    checkpoint_labels = {n:p for p,n in previous_plan["checkpoints"].items()}

    def emit(step, params):
        key = int(step)
        target = checkpoints/f"p{checkpoint_labels[key]}.params"
        assert not target.exists(), target
        temp = target.with_suffix(".tmp")
        model.save_params(temp,params)
        temp.replace(target)
        print(f"CHECKPOINT {seed} {checkpoint_labels[key]} {key}",flush=True)

    def checkpoint(steps, params):
        active = jp.any(jp.stack([steps==limit for limit in checkpoint_labels]))
        def save(_):
            jax.debug.callback(emit,steps,params)
        jax.lax.cond(active & (jax.lax.axis_index("i")==0),save,lambda _: None,operand=None)

    train_file = Path(ppo.__file__)
    original = train_file.read_text()
    modified = once(original,'    if log_training_metrics:  # log unroll metrics\n',
        '    _observe_checkpoint(new_training_state.env_steps.lo, (normalizer_params, params.policy, params.value))\n'
        '\n    if log_training_metrics:  # log unroll metrics\n')
    namespace = dict(vars(ppo), _observe_checkpoint=checkpoint)
    compile_source(train_file,original,modified,namespace,path/"source_patches")

    def verified_train(*args, **kwargs):
        binding = inspect.signature(ppo_original).bind(*args, **kwargs)
        binding.apply_defaults()
        actual = binding.arguments
        scalars = constant_fields(actual)
        prior = dict(previous["ppo"])
        assert prior.pop("randomization_fn") is None
        prior["seed"] = seed
        assert scalars==prior, {k:(scalars.get(k),prior.get(k)) for k in scalars.keys()|prior.keys() if scalars.get(k)!=prior.get(k)}
        assert actual["randomization_fn"] is registry.get_domain_randomizer(TASK)
        assert actual["restore_params"] is None and actual["restore_checkpoint_path"] is None
        factory = actual["network_factory"]
        recipe = previous["official_recipe"]
        assert json.loads(json.dumps(factory.keywords))==recipe["network_factory"]
        assert json.loads(json.dumps(actual["environment"]._config.to_dict()))==previous["environment"]
        realized = schedule(recipe)
        for key in ("checkpoints","nominal_env_steps","realized_env_steps","environments","update_env_steps","reset_period_ticks"):
            assert realized[key]==previous_plan[key], key
        snapshot = dict(ppo=scalars, official_recipe=recipe, environment=actual["environment"]._config.to_dict(),
                        previous_public_commit=PUBLIC_PARENT,randomizer="official registry Go1 domain_randomize",
                        domain_randomization=True,versions=versions,python_sys=sys.version,
                        planned_checkpoints=realized["checkpoints"],fresh_start=True,device_count=4,
                        training_instrumentation="Host checkpoint callback only inside optimizer scan")
        if seed!=9001:
            assert snapshot["ppo"]|{"seed":9001}==frozen["runtime"]["ppo"]
            assert snapshot["environment"]==frozen["runtime"]["environment"]
            assert snapshot["versions"]==frozen["runtime"]["versions"]
            assert snapshot["official_recipe"]==frozen["runtime"]["official_recipe"]
        write_json(path/"runtime.json",snapshot)
        original_wrap = actual["wrap_env_fn"]
        seen = set()

        def observed_wrap(native, **opts):
            wrapped = original_wrap(native, **opts)
            name = "training" if native is actual["environment"] else "official_internal_eval"
            assert name not in seen
            seen.add(name)
            wanted = actual["num_envs"]//len(devices) if name=="training" else actual["num_eval_envs"]
            audit(native,wrapped,opts["randomization_fn"],path/f"randomization_{name}",wanted)
            print(f"WRAPPED_PHYSICS {seed} {name} {wanted}",flush=True)
            return wrapped

        original_progress = actual["progress_fn"]
        progress = []
        def logged_progress(step, metrics):
            values = {key:float(v) for key,v in metrics.items() if np.asarray(v).ndim==0}
            assert np.isfinite(list(values.values())).all(), step
            record = dict(step=int(step),wall_seconds=time.monotonic()-start,**values)
            progress.append(record)
            with (path/"progress.jsonl").open("a") as log:
                log.write(json.dumps(record)+"\n")
            original_progress(step,metrics)

        actual["wrap_env_fn"] = observed_wrap
        actual["progress_fn"] = logged_progress
        before = time.monotonic()
        make,params,metrics = namespace["train"](*binding.args,**binding.kwargs)
        jax.effects_barrier()
        elapsed = time.monotonic()-before
        assert set(seen)=={"training","official_internal_eval"}
        assert progress[-1]["step"]==realized["realized_env_steps"]
        for label in checkpoint_labels.values():
            assert (checkpoints/f"p{label}.params").is_file(), label
        # Save exact inputs and deterministic actions from the final in-memory policy.
        nominal = registry.load(TASK,config_overrides={"impl":"jax"})
        obs = jax.jit(jax.vmap(nominal.reset))(jax.random.split(jax.random.PRNGKey(590001),8)).obs
        output = jax.jit(make(params,deterministic=True))(obs,jax.random.PRNGKey(0))[0]
        np.savez_compressed(path/"inference_probe.npz",state=np.asarray(obs["state"]),
                            privileged_state=np.asarray(obs["privileged_state"]),actions=np.asarray(output))
        write_json(path/"TRAINING_COMPLETE.json",dict(seed=seed,actual_env_steps=progress[-1]["step"],
                  checkpoint_steps=realized["checkpoints"],ppo_wall_seconds=elapsed, total_wall_seconds=time.monotonic()-start,
                  actual_checkpoints_sha256={str(p):digest(checkpoints/f"p{p}.params") for p in checkpoint_labels.values()},
                  initialized_from_weights=False,formal_plan_sha256=FORMAL_PLAN_SHA))
        return make,params,metrics
    ppo.train = verified_train

    driver = Path("vendor/playground/learning/train_jax_ppo.py")
    source = driver.read_text()
    applied = once(source,'  print("Starting inference...")\n',
                   '  return  # Use the frozen motion assay and renderer after training.\n\n  print("Starting inference...")\n')
    sys.argv = [str(driver),f"--seed={seed}",f"--env_name={TASK}","--domain_randomization=True",
                f"--logdir={path.resolve()/'official'}"]
    compile_source(driver,source,applied,dict(__name__="__main__",__file__=str(driver)),path/"source_patches")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","train"))
    parser.add_argument("--seed",type=int,choices=SEEDS,default=9001)
    parser.add_argument("--root",type=Path,default=ROOT/"data")
    args=parser.parse_args()
    if args.mode=="smoke":
        smoke(args.root/"smoke")
    else:
        train(args.seed,args.root)
