"""Read-only observation of the pinned native PPO collector and the Go1 transition."""
import difflib
import hashlib
import inspect
import functools
from pathlib import Path

from brax.io import model
from brax.training import acting
from brax.training.agents.ppo import train as ppo
from brax.training.distribution import NormalTanhDistribution
import jax
import jax.numpy as jp
from mujoco_playground._src.locomotion.go1 import joystick

HISTORY = ("last_act", "last_last_act", "steps_until_next_cmd", "last_contact",
           "feet_air_time", "swing_peak", "rng", "steps", "AutoResetWrapper_rng",
           "AutoResetWrapper_done_count")


def once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"Native source anchor missing or ambiguous: {before!r}")
    return source.replace(before, after)


def compile_source(path, before, new, context, patch_dir):
    patch = difflib.unified_diff(before.splitlines(True), new.splitlines(True),
                                 fromfile=path.name, tofile=f"{path.name}.observed")
    digest = hashlib.sha256(before.encode()).hexdigest()
    print(f"NATIVE_SOURCE {path.name} {digest}", flush=True)
    if patch_dir:
        patch_dir.mkdir(exist_ok=True, parents=True)
        (patch_dir / (path.name + ".diff")).write_text("".join(patch))
        (patch_dir / (path.name + ".sha256")).write_text(digest + "\n")
    exec(compile(new, str(path), "exec"), context)


def observed_joystick(patch_dir=None):
    path = Path(joystick.__file__)
    native = path.read_text()
    source = once(native, '    reward, done = jp.zeros(2)\n', '''
    info["diagnostic_raw_reward"] = jp.zeros(len(self._config.reward_config.scales))
    info["diagnostic_reward_before_clip"] = jp.zeros(())
    info["diagnostic_terminal"] = _diag_snapshot(self, data, info["last_contact"])
    info["diagnostic_fall"] = jp.zeros((), dtype=bool)
    reward, done = jp.zeros(2)
''')
    source = once(source, '    rewards = {\n        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()\n', '''
    state.info["diagnostic_raw_reward"] = jp.stack([rewards[k] for k in sorted(rewards)])
    state.info["diagnostic_terminal"] = _diag_snapshot(self, data, contact)
    state.info["diagnostic_fall"] = done
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
''')
    source = once(source, '    reward = jp.clip(sum(rewards.values()) * self.dt, 0.0, 10000.0)\n', '''
    before_clip = sum(rewards.values()) * self.dt
    state.info["diagnostic_reward_before_clip"] = before_clip
    reward = jp.clip(before_clip, 0.0, 10000.0)
''')
    namespace = dict(vars(joystick), _diag_snapshot=physics)
    compile_source(path, native, source, namespace, patch_dir)
    return namespace["Joystick"]


def physics(env, data, contacts):
    return dict(qpos=data.qpos, qvel=data.qvel, motor_ctrl=data.ctrl,
                local_velocity=env.get_local_linvel(data), world_velocity=env.get_global_linvel(data),
                body_angular_velocity=env.get_gyro(data), contacts=contacts)


def history(state, select):
    return {name: select(state.info[name]) for name in HISTORY}


def make_unroll(recorder, episode_ticks, ids, env_count):
    """Use the stock policy and actor_step. Add side-effecting capture to their scan."""
    native = inspect.getsource(acting.generate_unroll)
    source = once(native, '    state, current_key = carry\n', '''
    state, current_key = carry
    tick = base_tick + unused_t
    pre = _history(state, _select)
    pre_qpos = _select(state.data.qpos)
''')
    source = once(source, '    return (nstate, next_key), transition\n', '''
    _emit(tick, pre, pre_qpos, nstate, transition, current_key, next_key)
    return (nstate, next_key), transition
''')
    source = once(source, '    extra_fields: Sequence[str] = (),\n', '''
    extra_fields: Sequence[str] = (),
    base_tick=0,
''')
    source = once(source, '      f_jit, (env_state, key), (), length=unroll_length\n',
                  '      f_jit, (env_state, key), _indices(unroll_length), length=unroll_length\n')
    indices = jp.array(ids)
    windows = [(w["tick_start"], w["tick_end_exclusive"]) for w in recorder.windows]
    distribution = NormalTanhDistribution(event_size=12)

    def select(array):
        return array[indices]

    def emit(tick, pre, pre_qpos, nstate, transition, sample_key, next_key):
        active = jp.any(jp.stack([(tick >= lo) & (tick < hi) for lo, hi in windows]))
        active &= jax.lax.axis_index("i") == 0

        def capture(_):
            obs = select(transition.observation["state"])
            obs_after = select(nstate.obs["state"])
            extras = transition.extras["policy_extras"]
            dist = distribution.create_dist(select(extras["distribution_params"]))
            term = jax.tree.map(select, nstate.info["diagnostic_terminal"])
            epoch = tick // episode_ticks if episode_ticks else jp.int32(0)
            local_episode = pre["AutoResetWrapper_done_count"]
            record = dict(
                environment_step=pre["steps"], raw_episode_counter=local_episode,
                episode_id=epoch * 100_000 + local_episode, official_reset_block=epoch,
                actor_command=obs[:, -3:], reward_command=pre_command(transition, select),
                next_actor_command=obs_after[:, -3:], next_info_command=select(nstate.info["command"]),
                actor_observation=obs, actor_observation_after=obs_after,
                history_before=pre, history_after=_history_after(nstate, select),
                pre_qpos=pre_qpos, post_wrapper_qpos=select(nstate.data.qpos),
                displacement_world=term["qpos"][:, :3] - pre_qpos[:, :3],
                sample_key=sample_key, next_scan_key=next_key,
                action_gaussian_mean=dist.loc, action_exploration_std=dist.scale,
                action_sample_raw=select(extras["raw_action"]), action_executed=select(transition.action),
                log_prob=select(extras["log_prob"]),
                reward_raw=select(nstate.info["diagnostic_raw_reward"]),
                reward_before_clip=select(nstate.info["diagnostic_reward_before_clip"]),
                ppo_reward=select(transition.reward), discount=select(transition.discount),
                done=select(nstate.done).astype(bool), real_fall=select(nstate.info["diagnostic_fall"]),
                timeout=select(nstate.info["truncation"]).astype(bool), **term)
            if "value" in extras:
                record["rollout_value"] = select(extras["value"])
            # Flatten once for NPZ; stable field names keep the pre/post state explicit.
            flattened = {}
            for name, value in record.items():
                if isinstance(value, dict):
                    flattened.update({f"{name}_{key}": item for key, item in value.items()})
                else:
                    flattened[name] = value
            jax.debug.callback(recorder.step, tick, flattened)

        jax.lax.cond(active, capture, lambda _: None, operand=None)

    def pre_command(transition, choose):
        return transition.extras["state_extras"]["diagnostic_reward_command"][indices]

    def _history_after(state, choose):
        return history(state, choose)

    namespace = dict(vars(acting), _history=history, _select=select, _emit=emit, _indices=jp.arange)
    exec(compile(source, acting.__file__, "exec"), namespace)
    baseline_step = acting.actor_step

    def actor_step(env, state, policy, key, extra_fields=()):
        reward_command = state.info["command"]
        next_state, transition = baseline_step(env, state, policy, key, extra_fields)
        transition.extras["state_extras"]["diagnostic_reward_command"] = reward_command
        return next_state, transition

    namespace["actor_step"] = actor_step
    # Strip the evidence-only leaf before the optimizer, normalizer, or epochs consume transitions.
    def generate(*args, **kwargs):
        state, data = namespace["generate_unroll"](*args, **kwargs)
        return state, data._replace(extras=dict(
            data.extras, state_extras={k: value for k, value in data.extras["state_extras"].items()
                                       if k != "diagnostic_reward_command"}))
    return generate, (native, source)


def install(recorder, root, native_env, plan):
    patch_dir = root / "source_patches"
    joystick.Joystick = observed_joystick(patch_dir)
    from mujoco_playground._src import locomotion
    entry = locomotion._envs[plan["task"]]
    if entry.func is not native_env:
        raise RuntimeError("Unexpected Go1 registry binding")
    locomotion._envs[plan["task"]] = functools.partial(
        joystick.Joystick, *entry.args, **entry.keywords)

    gen, sources = make_unroll(recorder, plan["reset_period_ticks"], plan["environment_ids"], plan["environments"])
    acting_src = Path(acting.__file__)
    native, modified = sources
    (patch_dir / "acting.py.diff").write_text("".join(difflib.unified_diff(
        native.splitlines(True), modified.splitlines(True), fromfile="acting.generate_unroll",
        tofile="observed_generate_unroll")))
    (patch_dir / "acting.py.sha256").write_text(hashlib.sha256(acting_src.read_bytes()).hexdigest()+"\n")
    path = Path(ppo.__file__)
    native = path.read_text()
    source = once(native, '      next_state, data = acting.generate_unroll(\n',
                  '      next_state, data = _trace_generate_unroll(\n')
    source = once(source, '          extra_fields=tuple(extra_fields),\n',
                  '          extra_fields=tuple(extra_fields),\n          base_tick=training_state.env_steps.lo // num_envs,\n')
    source = once(source, '    if log_training_metrics:  # log unroll metrics\n', '''
    _trace_checkpoint(new_training_state.env_steps.lo,
                      (normalizer_params, params.policy, params.value))

    if log_training_metrics:  # log unroll metrics
''')
    labels = {step: label for label, step in plan["checkpoints"].items()}
    ckpt = root / "checkpoints"
    ckpt.mkdir()

    def save(step, params):
        key = int(step)
        leaf = ckpt / f"p{labels[key]}.params"
        if leaf.exists():
            raise RuntimeError(f"Duplicate checkpoint: {leaf}")
        model.save_params(leaf.with_suffix(".tmp"), params)
        leaf.with_suffix(".tmp").replace(leaf)
        print(f"DIAGNOSTIC_CHECKPOINT {labels[key]} {key}", flush=True)

    def checkpoint(step, params):
        same_tick = jp.any(jp.stack([step == limit for limit in labels]))
        def record(_):
            jax.debug.callback(save, step, params)
        jax.lax.cond(same_tick & (jax.lax.axis_index("i") == 0), record, lambda _: None, operand=None)

    space = dict(vars(ppo), _trace_generate_unroll=gen, _trace_checkpoint=checkpoint)
    compile_source(path, native, source, space, patch_dir)
    ppo.train = space["train"]
