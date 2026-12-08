"""Compare the effect of planning a push on a shared pre-force simulation."""
import argparse

from jax import numpy as jnp
import numpy as np
from tensordict import TensorDict
import torch

from go1study.project import ROOT, write_json
from go1study.rootcause_probe import construct
from mujoco_playground._src.wrapper_torch import _jax_to_torch
from tools.v2_grid import run_grid


def reset_pair(bridge):
    bridge.get_observations()
    initial = bridge.env_state
    no_plan = dict(initial.info, study_planned=jnp.zeros_like(initial.info["study_planned"]),
                   pert_mag=jnp.zeros_like(initial.info["pert_mag"]))
    return initial, initial.replace(info=no_plan)


def sample(bridge, policy, initial, label):
    state = initial
    # Copy the pre-step tensors because the GPU physics implementation can reuse buffers.
    keys = ("actor", "critic", "qpos", "actual_action", "reward", "done", "force")
    records = {key: [] for key in keys}
    envs = bridge.num_envs
    for _ in range(150):
        obs = TensorDict({name: _jax_to_torch(state.obs[name])
                          for name in ("state", "privileged_state")}, batch_size=[envs])
        action = policy.act_inference(obs)
        bridge.env_state = state
        after, reward, done, _ = bridge.step(action)
        state = bridge.env_state
        bridge.pending.clear()
        bridge.counts.clear()
        values = (after["state"], after["privileged_state"], _jax_to_torch(state.data.qpos),
                  _jax_to_torch(state.info["v3_action"]), reward, done,
                  _jax_to_torch(state.data.xfrc_applied))
        for key, value in zip(keys, values):
            records[key].append(value.clone())
    out = {key: torch.stack(seq).cpu().numpy() for key, seq in records.items()}
    assert all(np.isfinite(values).all() for values in out.values()), label
    assert np.max(np.abs(out["force"])) == 0, label
    return out


def compare(baseline, variation):
    result = {}
    for key, lhs in baseline.items():
        rhs = variation[key]
        delta = np.abs(lhs.astype("float64")-rhs.astype("float64"))
        by_tick = delta.reshape(len(delta), -1).max(1)
        tick = np.flatnonzero(by_tick)
        result[key] = {"exact": not len(tick), "max_abs": float(delta.max()),
                       "first_different_step": int(tick[0])+1 if len(tick) else None}
    return result


@torch.inference_mode()
def run(seed):
    out = ROOT/"results/preforce_state"/str(seed)
    out.mkdir(parents=True, exist_ok=True)
    runner, _, _, _ = construct(seed, "B2", out, may_push=True, envs=256)
    bridge = runner.env
    policy = runner.alg.policy
    plan, no_plan = reset_pair(bridge)
    choices = int(jnp.sum(plan.info["study_planned"]))
    assert choices > 0
    primary = sample(bridge, policy, plan, "planned")
    disabled = sample(bridge, policy, no_plan, "no_plan")
    new_plan, _ = reset_pair(bridge)
    repeated = sample(bridge, policy, new_plan, "repeated_plan")
    np.savez_compressed(out/"sample.npz", **{f"{label}_{key}": data[:, :12] for label, record in
                            (("plan", primary), ("off", disabled), ("repeat", repeated))
                            for key, data in record.items()})
    write_json(out/"receipt.json", {
        "seed": seed, "initial_planned": choices, "num_envs": bridge.num_envs, "steps": 150,
        "initial_states_share_data_and_observations": True, "max_applied_force": 0,
        "planned_vs_off": compare(primary, disabled), "planned_vs_repeat": compare(primary, repeated),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.seed:
        run(args.seed)
    else:
        run_grid("V3-root-preforce", [(str(seed), "tools.rootcause_preforce", ["--seed", str(seed)])
                                     for seed in (404, 808)], 1)


if __name__ == "__main__":
    main()
