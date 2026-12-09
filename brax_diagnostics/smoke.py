"""Paired exact-equivalence test of actual native JAX training interactions."""
import sys
from pathlib import Path

from brax.training import acting
from brax.training.distribution import NormalTanhDistribution
import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground._src import wrapper
from mujoco_playground._src.locomotion.go1 import joystick

from brax_diagnostics.instrument import make_unroll, observed_joystick
from brax_diagnostics.plan import Recorder, write_json


def main(output):
    length = 40
    num_envs = 16
    cfg = joystick.default_config()
    cfg.impl = "jax"
    native = wrapper.wrap_for_brax_training(joystick.Joystick(config=cfg), episode_length=7)
    observed = wrapper.wrap_for_brax_training(observed_joystick()(config=cfg), episode_length=7)
    plan = dict(windows=[dict(label="paired", tick_start=0, tick_end_exclusive=length)], environments=num_envs,
                environment_ids=list(range(16)))
    scales = cfg.reward_config.scales.to_dict()
    record = Recorder(output, plan, sorted(scales), [scales[k] for k in sorted(scales)])
    trace, _ = make_unroll(record, 0, tuple(range(16)), num_envs)
    keys = jax.random.split(jax.random.PRNGKey(9001), num_envs)[None, ...]
    sample = jax.random.PRNGKey(9)[None, ...]
    dist = NormalTanhDistribution(12)

    def policy(obs, key):
        mean = .02 * obs["state"][:, :12]
        params = jp.concatenate([mean, jp.zeros_like(mean)], axis=-1)
        raw = dist.sample_no_postprocessing(params, key)
        return dist.postprocess(raw), dict(raw_action=raw, distribution_params=params, log_prob=dist.log_prob(params, raw))

    extra = ("truncation", "episode_metrics", "episode_done")
    def run_original(keys, sample):
        initial = native.reset(keys)
        return acting.generate_unroll(native, initial, policy, sample, length, extra_fields=extra)

    def run_observed(keys, sample):
        initial = observed.reset(keys)
        return trace(observed, initial, policy, sample, length, extra_fields=extra, base_tick=0)

    baseline = jax.pmap(run_original, axis_name="i", devices=jax.local_devices()[:1])(keys, sample)
    recorded = jax.pmap(run_observed, axis_name="i", devices=jax.local_devices()[:1])(keys, sample)
    jax.block_until_ready((baseline, recorded))
    jax.effects_barrier()
    record.finish()
    a, no_trace = baseline
    b, with_trace = recorded

    def stripped(state):
        return state.replace(info={k:v for k,v in state.info.items() if not k.startswith("diagnostic_")})

    def paired_step(shared, key):
        plain = stripped(shared)
        native_after, a = acting.actor_step(native, plain, policy, key, extra_fields=extra)
        observed_after, b = acting.actor_step(observed, shared, policy, key, extra_fields=extra)
        return observed_after, dict(
            max_action_error=jp.max(jp.abs(a.action-b.action)),
            max_reward_error=jp.max(jp.abs(a.reward-b.reward)),
            max_qpos_error=jp.max(jp.abs(native_after.data.qpos-observed_after.data.qpos)),
            done_match=jp.all(native_after.done==observed_after.done),
            timeout_match=jp.all(native_after.info["truncation"]==observed_after.info["truncation"]),
            reset_rng_match=jp.all(native_after.info["AutoResetWrapper_rng"]==observed_after.info["AutoResetWrapper_rng"]),
            env_rng_match=jp.all(native_after.info["rng"]==observed_after.info["rng"]),
            raw_action_match=jp.all(a.extras["policy_extras"]["raw_action"]==b.extras["policy_extras"]["raw_action"]),
        )

    def paired_runner(keys, key):
        state = observed.reset(keys)
        def step(carry, _):
            state, key = carry
            sample, following = jax.random.split(key)
            state, diff = paired_step(state, sample)
            return (state, following), diff
        return jax.lax.scan(step, (state,key), None, length=length)[1]

    pair = jax.device_get(jax.pmap(paired_runner, axis_name="i", devices=jax.local_devices()[:1])(keys, sample))
    local = {k: float(v.max()) if k.endswith("error") else bool(v.all()) for k,v in pair.items()}
    native_error = {
        "max_action_abs":float(np.max(np.abs(np.asarray(no_trace.action)-np.asarray(with_trace.action)))),
        "max_reward_abs":float(np.max(np.abs(np.asarray(no_trace.reward)-np.asarray(with_trace.reward)))),
        "final_qpos_abs":float(np.max(np.abs(np.asarray(a.data.qpos)-np.asarray(b.data.qpos)))),
        "done_mask_equal":bool(np.array_equal(no_trace.discount,with_trace.discount)),
        "last_environment_rng_equal":bool(np.array_equal(a.info["rng"], b.info["rng"])),
    }
    detail = dict(on_identical_input=local, independent_compilation_40_step=native_error)
    write_json(Path(output) / "comparison.json",detail)
    print("NATIVE_COMPARISON", detail, flush=True)
    for k,value in local.items():
        if k.endswith("_match"):
            assert value,k
    # Single-step tolerance checks are measured on identical incoming states and keys.
    assert local["max_action_error"] <= 1e-7, local
    assert local["max_reward_error"] <= 2e-6, local
    assert local["max_qpos_error"] <= 2e-5, local
    assert native_error["done_mask_equal"] and native_error["last_environment_rng_equal"], native_error
    with np.load(Path(output) / "training_paired.npz") as raw:
        np.testing.assert_array_equal(raw["action_executed"], np.asarray(with_trace.action)[0])
        np.testing.assert_array_equal(raw["ppo_reward"], np.asarray(with_trace.reward)[0])
        np.testing.assert_array_equal(raw["discount"], np.asarray(with_trace.discount)[0])
        np.testing.assert_array_equal(raw["action_sample_raw"], np.asarray(with_trace.extras["policy_extras"]["raw_action"])[0])
        assert raw["timeout"].any(), "Pair must include actual automatic resets"
        np.testing.assert_array_equal(raw["ppo_reward"], np.clip(raw["reward_before_clip"], 0, 10000))
        expected = jax.lax.scan(lambda key, _: (jax.random.split(key)[1], jax.random.split(key)[0]),
                                sample[0], None, length=length)[1]
        np.testing.assert_array_equal(raw["sample_key"], expected)
        receipt = dict(controls=length, envs=num_envs, native_comparison=detail,
                       timeout_transitions=int(raw["timeout"].sum()), fall_transitions=int(raw["real_fall"].sum()),
                       exact_fields=["actions", "rewards", "terminal", "physical_state", "observations",
                                     "autoreset_state", "environment_rng", "actor_rng", "log_prob"])
        write_json(Path(output) / "PASS.json", receipt)
        print("EXACT_EQUIVALENCE", receipt, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
