"""Recreate only the frozen high-speed diagnostic cases with existing parameters."""
import argparse
import csv
import json
from pathlib import Path

from brax.io import model
import jax
import jax.numpy as jp
import numpy as np

from paper_course.evaluate import cases, make_policy_factory
from paper_course.nominal_assay import Recorder, sha, summarize

ROOT = Path("paper_course")
OUT = Path("final_analysis")
DATA = ROOT / "data"

def replay(method):
    protocol = json.loads((OUT / "protocol.json").read_text())
    config = json.loads((ROOT / "configs/frozen.json").read_text())
    settings = config["eval_options"]
    diag = protocol["diagnostic"]
    all_cases = cases(config, "expanded")
    spec = [r for r in all_cases if r["vx"] in diag["vx"] and r["yaw"] in diag["yaw"]
            and r["seed"] < config["eval_seed_first"] + diag["initializations"]]
    assert len(spec) == 48
    env = Recorder("straight", settings, len(spec), "jax")
    commands = jp.asarray([[x["vx"],0,x["yaw"]] for x in spec])
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray([r["seed"] for r in spec],jp.uint32))
    zeros = jp.zeros(len(spec))
    state = jax.jit(jax.vmap(env.reset_case))(keys,commands,zeros,zeros)
    factory = make_policy_factory(state.obs, env.action_size)

    def scan(initial, params):
        policy = factory(params, deterministic=True)
        def step(s, _):
            act = policy(s.obs, jax.random.PRNGKey(0))[0]
            new, packet, rec = jax.vmap(env.tick)(s, act)
            return new, (packet, act, rec)
        return jax.lax.scan(step, initial, None, length=1000)[1]

    runner = jax.jit(scan)
    for seed in protocol["training_seeds"]:
        if method == "BASE":
            weight = DATA / f"reference_weights/BASE_{seed}_p100.params"
            formal = DATA / f"reference_extras_{seed}"
        else:
            weight = DATA / f"formal/{method}_{seed}/checkpoints/p100.params"
            formal = DATA / f"assays/{method}_{seed}_p100"
        receipt = json.loads((formal / "receipt.json").read_text())
        weight_sha = sha(weight)
        assert weight_sha == receipt["weight_sha256"]
        directory = OUT / "raw" / f"{method}_{seed}"
        directory.mkdir(exist_ok=False)
        packet, action, snapshots = jax.device_get(runner(state,model.load_params(weight)))
        rows = summarize(packet, spec, "expanded", settings)
        arrays = dict(zip(("qpos","qvel","ctrl","local","world","rpy","contacts","raw_rewards","command"),snapshots,strict=True))
        lengths = np.asarray([r["steps"] for r in rows])
        valid = np.arange(len(packet))[:,None] < lengths
        np.savez_compressed(directory/"steps.npz", **arrays, packet=packet, action=action, valid=valid,
                            initial_qpos=np.asarray(state.data.qpos))
        with (directory / "episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest=dict(model=method,training_seed=seed,weight_sha256=weight_sha,
                      formal_csv_sha256=receipt["results"]["expanded"]["csv_sha256"],
                      steps_sha256=sha(directory/"steps.npz"),episode_sha256=sha(directory/"episodes.csv"),
                      count=len(rows),gpu=str(jax.devices()[0]),control_dt=.02,
                      raw_reward_order=sorted(env._config.reward_config.scales.to_dict()),
                      foot_order=[env.mj_model.sensor(i).name for i in env._feet_floor_found_sensor],
                      contains_post_terminal_steps="Arrays retain fixed shape. Read valid only; numerical terminal recorded in episodes.csv.",
                      shapes={k:list(v.shape) for k,v in arrays.items()})
        (directory/"receipt.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print(method,seed,len(rows),"episodes archived",flush=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("method", choices=("BASE","B","G"))
    replay(parser.parse_args().method)
