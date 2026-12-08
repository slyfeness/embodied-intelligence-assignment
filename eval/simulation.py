"""Go1 evaluation using the same native joystick physics and single scheduled push."""
from contextlib import contextmanager
from functools import partial
import time

import jax
from jax import lax, numpy as jnp, random
import mujoco
from mujoco import mjx
import numpy as np
import torch

from mujoco_playground import registry
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import joystick
from mujoco_playground._src.wrapper_torch import _jax_to_torch, _torch_to_jax

from eval.model import policy_input
from go1study.project import ROOT, load_json

METRIC_FIELDS = (
    "x", "y", "z", "v_x", "v_y", "roll", "pitch", "reward", "action_delta",
    "force_x", "force_y", "force_z", "fall",
)
TRACE_FIELDS = ("qpos", "qvel", "ctrl", "xfrc_applied", "mocap_pos", "mocap_quat")


class EvaluationGo1(joystick.Joystick):
    def __init__(self, settings, kind, n, terrain_scale=1.0):
        self.scenario = kind
        cfg = joystick.default_config()
        cfg.impl = settings["sim_impl"]
        if kind == "S3":
            capacity = load_json(ROOT / "configs/eval_physics.json")
            cfg.impl = settings.get("rough_backend_override",capacity["backend"])
        cfg.pert_config.enable = kind == "S2"
        super().__init__("rough_terrain" if kind == "S3" else "flat_terrain", cfg)
        if kind == "S3":
            self.mj_model.hfield_size[:, 2] *= terrain_scale
            self.mj_model.opt.ccd_iterations = settings.get("rough_iterations_override",capacity["rough_ccd_iterations"])
            self.mj_model.opt.iterations = settings.get(
                "rough_solver_iterations_override", capacity.get("rough_solver_iterations", self.mj_model.opt.iterations)
            )
            self._mjx_model = mjx.put_model(self.mj_model, impl=cfg.impl)
        self._config.naconmax = max(2048, 8 * n)
        self.rough_ccd_capacity = None
        if kind == "S3" and cfg.impl=="warp":
            workspace = load_json(ROOT / "configs/runtime_capacity.json")
            self._config.njmax = workspace["rough_constraint_rows_per_env"]
            self._config.naconmax = capacity["rough_contact_capacity"]
            self.rough_ccd_capacity = capacity["rough_ccd_capacity"]

    def reset_case(self, key, observation_key, qpos, qvel, command, a, duration, direction, start_step):
        if self.rough_ccd_capacity is None:
            state = super().reset(key)
        else:
            original = mjx_env.make_data
            try:
                mjx_env.make_data = partial(original, naccdmax=self.rough_ccd_capacity)
                state = super().reset(key)
            finally:
                mjx_env.make_data = original
        state = state.replace(data=mjx.forward(
            self.mjx_model, state.data.replace(qpos=qpos, qvel=qvel, ctrl=qpos[7:])
        ))
        info = state.info
        info.update(rng=observation_key, command=command, steps_until_next_cmd=jnp.int32(self._config.episode_length+1),
                    pert_mag=a, pert_duration_seconds=duration, pert_duration=jnp.rint(duration/self.dt).astype(jnp.int32),
                    pert_dir=direction, eval_clock=jnp.int32(0), eval_push_step=start_step)
        return state.replace(obs=self._get_obs(state.data, info))

    def step(self, state, action):
        previous = state.info["last_act"]
        new = super().step(state, action)
        new.info["eval_clock"] += 1
        force = new.data.xfrc_applied[self._torso_body_id, :3]
        position = new.data.qpos[:3]
        w, x, y, z = new.data.qpos[3:7]
        roll = jnp.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
        pitch = jnp.arcsin(jnp.clip(2*(w*y-z*x), -1, 1))
        vel = self.get_local_linvel(new.data)[:2]
        stats = jnp.concatenate([position, vel, jnp.array([roll, pitch, new.reward, ((action-previous)**2).sum()]),
                                 force, jnp.atleast_1d(new.done)])
        return new, stats

    def _maybe_apply_perturbation(self, state):
        def apply(s):
            local = dict(s.info)
            local["steps_since_last_pert"] = local["steps_until_next_pert"]
            local["pert_steps"] = local["eval_clock"] - local["eval_push_step"]
            return super(EvaluationGo1, self)._maybe_apply_perturbation(s.replace(info=local))
        relative = state.info["eval_clock"] - state.info["eval_push_step"]
        on = (relative >= 0) & (relative <= state.info["pert_duration"])
        def empty(s):
            return s.replace(data=s.data.replace(xfrc_applied=jnp.zeros_like(s.data.xfrc_applied)))
        return lax.cond(on, apply, empty, state)


@contextmanager
def with_model(env, model):
    previous = env._mjx_model
    env._mjx_model = model
    try:
        yield env
    finally:
        env._mjx_model = previous


def make_cases(settings, env, layout, kind, count, seed):
    rng = np.random.default_rng(seed)
    ev = settings["evaluation"]
    base = env.mj_model.key("home").qpos.copy()
    ray_data = mujoco.MjData(env.mj_model)
    mujoco.mj_forward(env.mj_model, ray_data)
    tests = []
    for i in range(count):
        band = i % len(ev["speeds"]) if kind != "S3" else 0
        q = base.copy()
        q[3:7] = [1, 0, 0, 0]
        if kind == "S3":
            q[:2] = layout["spawn"]
            result = np.array([-1], np.int32)
            distance = mujoco.mj_ray(env.mj_model, ray_data, np.array([q[0], q[1], 4.0]),
                                     np.array([0., 0., -1.]), None, 1, env._torso_body_id, result)
            if distance < 0 or result[0] != env.mj_model.geom("floor").id:
                # The known heightfield has zero offset and nonnegative samples.
                field = env.mj_model.hfield_data.reshape(env.mj_model.hfield_nrow[0], env.mj_model.hfield_ncol[0])
                sx, sy, sz, _ = env.mj_model.hfield_size[0]
                ix = round(np.clip((q[0]+sx)/(2*sx),0,1) * (field.shape[1]-1))
                iy = round(np.clip((q[1]+sy)/(2*sy),0,1) * (field.shape[0]-1))
                q[2] += float(field[iy,ix] * sz)
            else:
                q[2] += 4.0 - distance
        else:
            q[:2] += rng.uniform(-.5, .5, 2)
        qvel = np.zeros(env.mj_model.nv)
        qvel[:6] = rng.uniform(-.5, .5, 6)
        a = float(layout.get("amplitude", 0.0))
        direction = [0.0, float(-1 if (i//3)%2 else 1), 0.0]
        seeds = rng.integers(0, 2**31-1, size=3).tolist()
        tests.append({
            "episode": i, "speed_bin": band, "command": [float(ev["rough_speed"] if kind=="S3" else ev["speeds"][band]), 0.0, 0.0],
            "qpos": q.tolist(), "qvel": qvel.tolist(), "direction": direction, "a": a,
            "duration": ev["push_duration_s"], "start_step": round(ev["push_time_s"]/env.dt),
            "noise_seed": seeds[0], "reset_seed": seeds[1], "dynamics_seed": seeds[2],
        })
    return tests


class Simulator:
    def __init__(self, settings, scenario, items, terrain_scale=1.0):
        tick = time.perf_counter()
        self.settings, self.scenario = settings, scenario
        self.items = items
        self.env = EvaluationGo1(settings, scenario, len(items), terrain_scale)
        env = self.env
        keys = lambda key: jax.vmap(random.PRNGKey)(jnp.array([r[key] for r in items], jnp.uint32))
        randomize = registry.get_domain_randomizer(settings["rough_task"] if scenario == "S3" else settings["task"])
        shared = env.mjx_model
        models, axes = randomize(shared, keys("dynamics_seed"))
        if scenario == "S4":
            geom = models.geom_friction.at[:, env.mj_model.geom("floor").id, 0].set(settings["evaluation"]["ood_friction"])
            mass = models.body_mass.at[:, env._torso_body_id].set(
                shared.body_mass[env._torso_body_id] + settings["evaluation"]["ood_torso_added_mass"])
            models = models.tree_replace({"geom_friction": geom, "body_mass": mass})
        self.models = models
        def reset_one(model, *args):
            with with_model(env, model) as wrapped:
                return wrapped.reset_case(*args)
        def advance_one(model, state, action):
            with with_model(env, model) as wrapped:
                return wrapped.step(state, action)
        fields = ("qpos", "qvel", "command", "a", "duration", "direction", "start_step")
        arguments = [jnp.asarray([x[key] for x in items], jnp.int32 if key=="start_step" else jnp.float32) for key in fields]
        reset = jax.jit(jax.vmap(reset_one, in_axes=(axes, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
        self.advance = jax.jit(jax.vmap(advance_one, in_axes=(axes, 0, 0)))
        self.state = reset(models, keys("reset_seed"), keys("noise_seed"), *arguments)
        jax.block_until_ready(self.state.obs)
        self.reset_seconds = time.perf_counter() - tick

    def simulate(self, actor, trace=False, horizon=None, trace_case=0, *, action_seed=None, audit_actions=False):
        env = self.env
        length = env._config.episode_length if horizon is None else horizon
        samples, history = [], []
        first = None
        audit = []
        active = generator = None
        if action_seed is not None or audit_actions:
            device = next(actor.parameters()).device
            active = torch.ones(len(self.items), dtype=torch.bool, device=device)
            if action_seed is not None:
                generator = torch.Generator(device=device).manual_seed(action_seed)
        start = time.perf_counter()
        with torch.no_grad():
            for step in range(length):
                tick = time.perf_counter()
                obs = _jax_to_torch(self.state.obs["state"])
                actor_obs = policy_input(obs)
                if generator is None:
                    raw = actor.act_inference(actor_obs)
                else:
                    actor._update_distribution(actor.actor_obs_normalizer(actor.get_actor_obs(actor_obs)))
                    noise = torch.randn(actor.action_mean.shape, generator=generator, device=obs.device)
                    raw = actor.action_mean + actor.action_std * noise
                action = raw.clamp(-1.,1.)
                self.state, packet = self.advance(self.models, self.state, _torch_to_jax(action))
                tensor = _jax_to_torch(packet)
                samples.append(tensor)
                if active is not None:
                    mask = active.unsqueeze(-1)
                    ticks = torch.stack((active.sum() * action.shape[-1], ((action != raw) & mask).sum(),
                                         (raw * mask).sum(), (raw.square() * mask).sum(),
                                         (action * mask).sum(), (action.square() * mask).sum(),
                                         ((action - raw).abs() * mask).sum()))
                    audit.append(ticks)
                    active = active & ~tensor[:,METRIC_FIELDS.index("fall")].bool()
                if step == 0:
                    jax.block_until_ready(packet)
                    first = time.perf_counter() - tick
                if trace:
                    history.append({key: _jax_to_torch(getattr(self.state.data,key)[trace_case]) for key in TRACE_FIELDS})
        metrics = torch.stack(samples).cpu().numpy()
        physical = None
        if trace:
            physical = {key: np.stack([entry[key].cpu().numpy() for entry in history]) for key in TRACE_FIELDS}
            for name in ("geom_friction", "body_ipos", "body_mass", "qpos0", "dof_frictionloss", "dof_armature"):
                physical[name] = np.array(getattr(self.models, name)[trace_case])
            physical["hfield_size"] = env.mj_model.hfield_size.copy()
            physical["hfield_data"] = env.mj_model.hfield_data.copy()
        timing = {"first_step_seconds": first, "reset_seconds": self.reset_seconds,
                  "evaluation_seconds": time.perf_counter()-start}
        if audit:
            n, clipped, raw, raw2, executed, executed2, delta = torch.stack(audit).sum(0, dtype=torch.float64).cpu().tolist()
            timing["action_audit"] = {"count": int(n), "clipped_fraction": clipped/n, "raw_mean": raw/n,
                                      "raw_sd": max(0., raw2/n-(raw/n)**2)**.5, "executed_mean": executed/n,
                                      "executed_sd": max(0., executed2/n-(executed/n)**2)**.5,
                                      "mean_abs_clip_delta": delta/n, "action_seed": action_seed}
        return metrics, physical, timing

