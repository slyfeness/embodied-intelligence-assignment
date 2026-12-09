"""Run the exact official Go1 entry with a read-only trace and checkpoint observer."""
import hashlib
import importlib.metadata as md
import inspect
import json
import sys
import tempfile
import numpy as np
from pathlib import Path

from brax.training.agents.ppo import train as ppo
import jax
from mujoco_playground import registry
from mujoco_playground._src.locomotion.go1 import joystick
from mujoco_playground.config import locomotion_params

from brax_diagnostics.instrument import compile_source, install, once
from brax_diagnostics.plan import Recorder, SEED, TASK, schedule, write_json


def verify_overlapping_windows(parent):
    with tempfile.TemporaryDirectory(dir=parent) as scratch:
        root = Path(scratch) / "overlap"
        plan = dict(windows=[dict(label="first", tick_start=0, tick_end_exclusive=3),
                             dict(label="overlap", tick_start=1, tick_end_exclusive=4)],
                    environments=4, environment_ids=[1])
        test = Recorder(root,plan,[],[])
        for tick in range(4):
            test.step(tick, {"probe": np.asarray([tick])})
        test.finish()
        for path,expected in ((root/"training_first.npz", [0,1,2]),
                              (root/"training_overlap.npz", [1,2,3])):
            with np.load(path) as f:
                np.testing.assert_array_equal(f["tick"], expected)
                np.testing.assert_array_equal(f["probe"][:,0], expected)
        print("OVERLAPPING_WINDOWS_VERIFIED", flush=True)


def main(raw_path):
    root = Path(raw_path).resolve()
    if not (root.parent / "preflight" / "PASS.json").is_file():
        raise RuntimeError("Paired interaction test must pass before training")
    verify_overlapping_windows(root.parent)
    root.mkdir(parents=True, exist_ok=False)
    cfg = locomotion_params.brax_ppo_config(TASK, "jax").to_dict()
    plan = schedule(cfg)
    if max(plan["environment_ids"]) >= cfg["num_envs"] // jax.local_device_count():
        raise RuntimeError("Fixed environments must fit on the first data-parallel replica")
    print("DEVICES", jax.devices(), flush=True)
    write_json(root / "effective_plan.json", plan)
    reward_scales = registry.get_default_config(TASK).reward_config.scales.to_dict()
    names = sorted(reward_scales)
    recorder = Recorder(root / "training_windows", plan, names, [reward_scales[k] for k in names])

    defaults = inspect.signature(ppo.train)
    versions = {}
    for name in ("jax", "jaxlib", "brax", "flax", "optax", "mujoco", "mujoco-mjx", "mujoco-warp",
                 "tensorflow-probability", "numpy", "orbax-checkpoint", "playground", "warp-lang"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    native_env = joystick.Joystick
    install(recorder, root, native_env, plan)
    instrumented = ppo.train

    def train(*args, **kwargs):
        resolved = defaults.bind(*args, **kwargs)
        resolved.apply_defaults()
        kw = resolved.arguments
        actual_config = {k: v for k,v in kw.items() if isinstance(v, (str, float, int, bool, type(None)))}
        assert kw["num_envs"] == cfg["num_envs"] and kw["num_timesteps"] == cfg["num_timesteps"]
        assert kw["reward_scaling"] == 1 and not kw["bootstrap_on_timeout"]
        assert kw["seed"] == SEED
        write_json(root / "runtime.json", dict(ppo=actual_config, official_recipe=cfg, versions=versions,
                   environment=kw["environment"]._config.to_dict(), gpu_devices=[str(x) for x in jax.devices()],
                   domain_randomization=kw["randomization_fn"] is not None,
                   raw_advantage="Not emitted during collection; computed again in each shuffled SGD minibatch.",
                   policy_values="Saved only if a native rollout value is emitted by the training recipe.",
                   network_factory=repr(kw["network_factory"]), python=sys.version))
        result = instrumented(*args, **kwargs)
        jax.effects_barrier()
        recorder.finish()
        for label in plan["checkpoints"]:
            assert (root / "checkpoints" / f"p{label}.params").is_file(), label
        write_json(root / "TRAINING_COMPLETE.json", dict(steps=plan["realized_env_steps"],
                                                       checkpoints=plan["checkpoints"]))
        return result
    ppo.train = train

    driver = Path("vendor/playground/learning/train_jax_ppo.py")
    native = driver.read_text()
    source = once(native, '  print("Starting inference...")\n',
                  '  return  # Fixed-assay replay/rendering is performed after training.\n\n  print("Starting inference...")\n')
    sys.argv = [str(driver), "--seed=9001", f"--env_name={TASK}", f"--logdir={root/'official'}"]
    compile_source(driver, native, source, dict(__name__="__main__", __file__=str(driver)), root/"source_patches")


if __name__ == "__main__":
    main(sys.argv[1])
