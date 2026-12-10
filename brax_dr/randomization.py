"""Audit exactly the physical model the official Playground wrapper constructs."""
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jp
from mujoco_playground import registry
from mujoco_playground._src import wrapper
from mujoco_playground._src.locomotion.go1 import randomize
import numpy as np

from brax_diagnostics.plan import TASK, write_json

FIELDS = ("geom_friction", "body_mass", "body_ipos", "dof_frictionloss", "dof_armature", "qpos0")


def torso_draws(keys, nbody):
    def one(key):
        for _ in range(4):
            key, _ = jax.random.split(key)
        key, mass_key = jax.random.split(key)
        _, offset_key = jax.random.split(key)
        return (jax.random.uniform(mass_key, (nbody,), minval=.9,maxval=1.1),
                jax.random.uniform(offset_key,minval=-1.,maxval=1.))
    return jax.vmap(one)(keys)


def stats(nominal, actual):
    arr = np.asarray(actual,dtype=np.float64)
    assert np.isfinite(arr).all()
    return dict(nominal=np.asarray(nominal).tolist(), minimum=arr.min(axis=0).tolist(),
                maximum=arr.max(axis=0).tolist(), mean=arr.mean(axis=0).tolist(),
                std=arr.std(axis=0).tolist(), q05=np.quantile(arr,.05,axis=0).tolist(),
                q50=np.quantile(arr,.5,axis=0).tolist(), q95=np.quantile(arr,.95,axis=0).tolist())


def audit(native, wrapped, source_fn, out, expected):
    assert source_fn.func is randomize.domain_randomize
    layer = wrapped.env.env
    assert isinstance(layer,wrapper.BraxDomainRandomizationVmapWrapper)
    base, actual = native.mjx_model, layer._mjx_model_v
    nominal = {k:np.asarray(getattr(base,k)) for k in FIELDS}
    raw = {k:np.asarray(getattr(actual,k)) for k in FIELDS}
    for k in FIELDS:
        assert getattr(layer._in_axes,k)==0 and raw[k].shape==(expected,*nominal[k].shape), k
        assert np.isfinite(raw[k]).all(), k
    floor, torso = randomize.FLOOR_GEOM_ID, randomize.TORSO_BODY_ID
    geom_id = int(native.mj_model.geom("floor").id)
    torso_id = int(native.mj_model.body("trunk").id)
    assert (geom_id,torso_id)==(floor,torso)
    assert np.all(raw["body_mass"][:,1:]>0)
    assert np.all(raw["dof_frictionloss"]>=0) and np.all(raw["dof_armature"]>=0)
    ratio, extra = (np.asarray(x) for x in torso_draws(source_fn.keywords["rng"],base.nbody))
    expected_mass = nominal["body_mass"][None,:]*ratio
    expected_mass[:,torso] += extra
    np.testing.assert_allclose(raw["body_mass"],expected_mass,rtol=2e-7,atol=2e-7)
    wall = {
        "floor_friction":(nominal["geom_friction"][floor,0],raw["geom_friction"][:,floor,0],(.4,1.)),
        "torso_com_offset_m":(np.zeros(3),raw["body_ipos"][:,torso]-nominal["body_ipos"][torso],(-.05,.05)),
        "all_link_mass_factor":(np.ones(base.nbody),ratio,(.9,1.1)),
        "torso_additive_mass_kg":(0.,extra,(-1.,1.)),
        "joint_static_friction_factor":(np.ones(12),raw["dof_frictionloss"][:,6:]/nominal["dof_frictionloss"][6:],(.9,1.1)),
        "joint_armature_factor":(np.ones(12),raw["dof_armature"][:,6:]/nominal["dof_armature"][6:],(1.,1.05)),
        "joint_qpos0_offset_rad":(np.zeros(12),raw["qpos0"][:,7:]-nominal["qpos0"][7:],(-.05,.05)),
    }
    for key,(_,v,(a,b)) in wall.items():
        assert np.isfinite(v).all() and v.min()>=a-1e-6 and v.max()<=b+1e-6, key
        assert np.max(np.ptp(v,axis=0))>0, key
    noise = native._config.noise_config.to_dict()
    assert noise["level"]>0
    verification = {
        "samples":expected, "noise_config":noise, "floor_geom_id":floor,"torso_body_id":torso,
        "body_names":[native.mj_model.body(i).name for i in range(base.nbody)],
        "joint_names":[native.mj_model.joint(i).name for i in range(1,13)],
        "asset_xml":Path(native._xml_path).name,
        "actual_mjx_fields":{k:stats(nominal[k],raw[k]) for k in FIELDS},
        "range_checks":{k:dict(stats(v0,v), configured_bounds=bounds) for k,(v0,v,bounds) in wall.items()},
        "torso_mass_kg":stats(nominal["body_mass"][torso],raw["body_mass"][:,torso]),
        "torso_com_m":stats(nominal["body_ipos"][torso],raw["body_ipos"][:,torso]),
        "mass_decomposition_reproduces_wrapped_model":True,"all_finite":True,"all_dynamic_link_masses_positive":True,
        "axis_mapping":{k:getattr(layer._in_axes,k) for k in FIELDS},
    }
    np.savez_compressed(out.with_suffix(".npz"),**raw,
        **{f"nominal_{k}":v for k,v in nominal.items()},
        **{k:v for k,(_,v,_) in wall.items()},native_randomizer_rng=np.asarray(source_fn.keywords["rng"]))
    write_json(out.with_suffix(".json"),verification)
    return verification


def smoke(out):
    out.mkdir(parents=True, exist_ok=False)
    batch = 16
    native = registry.load(TASK,config_overrides={"impl":"jax"})
    rng = jax.random.split(jax.random.PRNGKey(9001),batch)
    fn = functools.partial(registry.get_domain_randomizer(TASK),rng=rng)
    env = wrapper.wrap_for_brax_training(native, randomization_fn=fn)
    verified = audit(native, env, fn, out/"actual_wrapper",batch)
    initial = jax.jit(env.reset)(rng)
    def rollout(state):
        def step(s,_):
            n = env.step(s, jp.zeros((batch,native.action_size),dtype=jp.float32))
            return n,(n.obs,n.reward,n.done,n.data.qpos)
        return jax.lax.scan(step,state,None,length=12)
    end,(obs,reward,done,qpos) = jax.device_get(jax.jit(rollout)(initial))
    for leaf in (obs["state"],obs["privileged_state"],reward,done,qpos):
        assert np.isfinite(leaf).all()
    clean = np.asarray(jax.vmap(native.get_local_linvel)(end.data))
    residual = np.asarray(end.obs["state"])[:,:3]-clean
    assert np.max(np.abs(residual))>0
    write_json(out/"PASS.json",dict(wrapped_models=batch,control_steps=12,
        observed_linear_velocity_noise_max_abs=float(np.max(np.abs(residual))),
        observation_shape=list(end.obs["state"].shape), action_size=native.action_size,
        body_names=verified["body_names"],backend=native.mjx_model.impl.value))
    print("DOMAIN_RANDOMIZATION_SMOKE_PASS", flush=True)
