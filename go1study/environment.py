"""Common Go1 protocol and a narrow adapter around the inherited push waveform."""
from jax import lax, random
import jax
from jax import numpy as jnp

from mujoco_playground._src.locomotion.go1 import joystick

PACKET_COLUMNS = (
    "bin", "episode_step", "tracking_sum", "exposed", "eligible", "vx", "event_start",
    "event_a", "event_cap", "duration_s", "duration_steps", "dir_x", "dir_y", "signed_force_n", "current_cap",
)


class CourseJoystick(joystick.Joystick):
    def __init__(self, settings, group, updates, steps, parallel_envs):
        self.study = settings
        self.group = group
        self.control_steps = updates * steps
        self.course = settings["course"]
        cfg = joystick.default_config()
        cfg.impl = settings["sim_impl"]
        cfg.naconmax = min(cfg.naconmax, max(2048, 8 * parallel_envs))
        cfg.pert_config.enable = True
        cfg.reward_config.scales.action_rate = settings["groups"][group]["action_rate"]
        self.base_caps = jnp.full(
            (3,), self.course["maximum"] if settings["groups"][group]["caps"] == "fixed"
            else self.course["initial"], dtype=jnp.float32
        )
        super().__init__("flat_terrain", cfg)

    def reset(self, rng):
        native, key = random.split(rng)
        state = super().reset(native)
        info = dict(state.info)
        info.update(
            study_rng=key, study_clock=jnp.int32(0), study_caps=self.base_caps,
            study_bin=jnp.int32(0), study_eligible=jnp.bool_(False),
            study_exposed=jnp.bool_(False), study_elapsed=jnp.int32(0),
            study_track=jnp.float32(0), study_event=jnp.bool_(False),
            study_event_cap=jnp.float32(0), study_packet=jnp.zeros(len(PACKET_COLUMNS), jnp.float32),
        )
        return self._start_episode(state.replace(info=info))

    def _start_episode(self, state):
        info, obs = self._start_bits(state.info, state.obs)
        return state.replace(info=info, obs=obs)

    def _start_bits(self, fields, observed):
        info = dict(fields)
        key, band_key, speed_key, yaw_key, enable_key, wait_key, duration_key = random.split(info["study_rng"], 7)
        limits = jnp.array(self.study["command"]["bins"], dtype=jnp.float32)
        band = random.randint(band_key, (), 0, 3, dtype=jnp.int32)
        low, high = limits[band]
        fraction = info["study_clock"] / self.control_steps
        ramp_period = self.study["command"]["ramp_budget_fraction"]
        ramp = self.study["command"]["start_scale"] + (1.0 - self.study["command"]["start_scale"]) * jnp.minimum(fraction / ramp_period, 1.0)
        vx = random.uniform(speed_key, (), minval=low, maxval=high) * ramp
        yaw_low, yaw_high = self.study["command"]["yaw_range"]
        yaw = random.uniform(yaw_key, (), minval=yaw_low, maxval=yaw_high) * ramp
        command = jnp.array([vx, 0.0, yaw], dtype=jnp.float32)
        duration = random.uniform(duration_key, (), minval=self._config.pert_config.kick_durations[0],
                                  maxval=self._config.pert_config.kick_durations[1])
        waiting = random.uniform(wait_key, (), minval=self._config.pert_config.kick_wait_times[0],
                                 maxval=self._config.pert_config.kick_wait_times[1])
        info.update(
            study_rng=key, command=command,
            steps_until_next_cmd=jnp.int32(self._config.episode_length + 1),
            last_act=jnp.zeros_like(info["last_act"]), last_last_act=jnp.zeros_like(info["last_last_act"]),
            feet_air_time=jnp.zeros_like(info["feet_air_time"]), last_contact=jnp.zeros_like(info["last_contact"]),
            swing_peak=jnp.zeros_like(info["swing_peak"]),
            steps_until_next_pert=jnp.rint(waiting / self.dt).astype(jnp.int32),
            pert_duration_seconds=duration, pert_duration=jnp.rint(duration / self.dt).astype(jnp.int32),
            steps_since_last_pert=jnp.int32(0), pert_steps=jnp.int32(0),
            pert_dir=jnp.zeros_like(info["pert_dir"]), pert_mag=jnp.float32(0),
            study_eligible=(fraction >= ramp_period) & random.bernoulli(enable_key, self.course["push_episode_probability"]),
            study_bin=band, study_elapsed=jnp.int32(0), study_track=jnp.float32(0), study_exposed=jnp.bool_(False),
            study_event=jnp.bool_(False), study_event_cap=jnp.float32(0),
        )
        obs = {
            "state": observed["state"].at[33:45].set(0).at[45:48].set(command),
            "privileged_state": observed["privileged_state"].at[33:45].set(0).at[45:48].set(command),
        }
        return info, obs

    def _maybe_apply_perturbation(self, state):
        def apply(value):
            info = dict(value.info)
            starting = ((info["steps_since_last_pert"] >= info["steps_until_next_pert"]) & (info["pert_steps"] == 0))
            key, draw = random.split(info["study_rng"])
            cap = info["study_caps"][info["study_bin"]]
            a = random.uniform(draw, (), minval=0.0, maxval=cap)
            info["study_rng"] = jnp.where(starting, key, info["study_rng"])
            info["pert_mag"] = jnp.where(starting, a, info["pert_mag"])
            info["study_event_cap"] = jnp.where(starting, cap, info["study_event_cap"])
            info["study_event"] = starting
            return super(CourseJoystick, self)._maybe_apply_perturbation(value.replace(info=info))

        def no_push(value):
            info = dict(value.info)
            info["study_event"] = jnp.bool_(False)
            return value.replace(info=info, data=value.data.replace(xfrc_applied=jnp.zeros_like(value.data.xfrc_applied)))

        return lax.cond(state.info["study_eligible"], apply, no_push, state)

    def step(self, state, action):
        next_state = super().step(state, action)
        info = next_state.info
        force = jnp.dot(next_state.data.xfrc_applied[self._torso_body_id, :3], info["pert_dir"])
        info["study_exposed"] = info["study_exposed"] | (jnp.abs(force) > self.course["force_epsilon"])
        info["study_elapsed"] += 1
        info["study_clock"] += 1
        info["study_track"] += next_state.metrics["reward/tracking_lin_vel"]
        info["study_packet"] = jnp.stack([
            info["study_bin"], info["study_elapsed"], info["study_track"], info["study_exposed"],
            info["study_eligible"], info["command"][0], info["study_event"], info["pert_mag"],
            info["study_event_cap"], info["pert_duration_seconds"], info["pert_duration"],
            info["pert_dir"][0], info["pert_dir"][1], force, info["study_caps"][info["study_bin"]],
        ]).astype(jnp.float32)
        return next_state

    def batched_step(self, wrapped, state, action):
        after = wrapped.step(state, action)
        names = (
            "study_rng", "study_clock", "study_eligible", "study_bin", "study_elapsed",
            "study_track", "study_exposed", "study_event", "study_event_cap", "command",
            "steps_until_next_cmd", "last_act", "last_last_act", "feet_air_time",
            "last_contact", "swing_peak", "steps_until_next_pert", "pert_duration_seconds",
            "pert_duration", "steps_since_last_pert", "pert_steps", "pert_dir", "pert_mag",
        )
        fields = {name: after.info[name] for name in names}
        init_info, init_obs = jax.vmap(self._start_bits)(fields, after.obs)
        def choose(old, new):
            mask = after.done.reshape((after.done.shape[0],) + (1,) * (old.ndim - 1))
            return jnp.where(mask, new, old)
        updated = dict(after.info)
        updated.update({key: choose(fields[key], init_info[key]) for key in names})
        obs = jax.tree.map(choose, after.obs, init_obs)
        return after.replace(info=updated, obs=obs)

