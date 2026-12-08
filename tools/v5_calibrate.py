"""Paired, frozen-policy calibration on the original Stage 2 training environment."""
import argparse
import os
from time import perf_counter

import jax.numpy as jnp
import numpy as np
import torch
import warp

from eval.model import load_actor
from go1study.environment import PACKET_COLUMNS
from go1study.project import ROOT, config, digest, load_json, write_json
from go1study.training import StudyBridge, registry
from go1study.v3_training import MeasuredCourse
from mujoco_playground._src.wrapper_torch import _jax_to_torch
from tools.v3_eval import V2, base_path, store_rows
from tools.v5_protocol import amplitudes, indices_by_band, outcome

SPEC=ROOT/"configs/v5.json"
COL={name:i for i,name in enumerate(PACKET_COLUMNS)}
NUM_PACKET=len(PACKET_COLUMNS)


class CalibrationCourse(MeasuredCourse):
    def reset(self, rng):
        state=super().reset(rng)
        state.info["v5_step"]=jnp.zeros(2,jnp.float32)
        return state

    def step(self,state,action):
        result=super().step(state,action)
        velocity=self.get_local_linvel(result.data)
        error=jnp.linalg.norm(velocity[:2]-result.info["command"][:2])
        qw,qx,qy,qz=result.data.qpos[3:7]
        roll=jnp.arctan2(2*(qw*qx+qy*qz),1-2*(qx*qx+qy*qy))
        pitch=jnp.arcsin(jnp.clip(2*(qw*qy-qz*qx),-1,1))
        e=self.study["evaluation"]
        bound=e["stable_attitude_deg"]*jnp.pi/180
        stable=(error<e["stable_velocity_error"]) & (jnp.abs(roll)<bound) & (jnp.abs(pitch)<bound)
        result.info["v5_step"]=jnp.stack((stable,result.info["v3_finite"]))
        return result


def measured_episode(traj, case, dt, horizon, window, epsilon, penalty):
    done=traj[:,-2].astype(bool)
    bad=~traj[:,NUM_PACKET+6].astype(bool)
    end=np.flatnonzero(done|bad)
    n=int(end[0])+1 if len(end) else horizon
    traj=traj[:n]
    last=traj[-1]
    force=traj[:,COL["signed_force_n"]]
    numerical=bool(bad[:n].any() or not np.isfinite(traj).all())
    exposed=bool((np.abs(force)>epsilon).any())
    if not numerical:
        assert exposed==bool(last[COL["exposed"]])
        assert int(last[COL["episode_step"]])==n
    planned=bool(last[COL["planned"]])
    recovered=bool(last[COL["recovered"]]) and not numerical
    survived,early,success=outcome(n,horizon,bool(last[COL["failed"]]) or numerical,bool(last[-1]),
                                   planned,recovered,case["start_step"])
    first=np.flatnonzero(traj[:,COL["recovered"]])
    start=case["start_step"]
    prior=traj[start-window:start,NUM_PACKET+5]
    out={"command_vx":case["command"][0],"command_yaw":case["command"][2],"steps":n,
         "planned_push":planned,"failed_before_push":early,"actual_exposed":exposed,
         "actual_force_samples":int((np.abs(force)>epsilon).sum()),
         "peak_force_N":float(np.abs(force).max()) if not numerical else None,
         "impulse_Ns":float(force.sum()*dt) if not numerical else None,
         "pre_push_stable":bool(len(prior)==window and prior.all()),
         "recovery_time_s":(float(first[0]-start-case["duration_steps"]-1)*dt if recovered else None),
         "recovered":recovered,"survived":survived,"course_success":success,
         "nonfinite_physics":numerical}
    values=last[NUM_PACKET:NUM_PACKET+5]
    values=values if not numerical else (None,)*5
    vx,sq,roll,pitch,change=values
    out.update(actual_force_duration_s=out["actual_force_samples"]*dt,
               actual_vx=None if numerical else float(vx/n),
               tracking_full_horizon=None if numerical else float(last[COL["tracking_sum"]]/horizon),
               fixed_horizon_rmse=None if numerical else float(np.sqrt((sq+(horizon-n)*penalty**2)/horizon)),
               roll_rms_deg=None if numerical else float(np.degrees(np.sqrt(roll/n))),
               pitch_rms_deg=None if numerical else float(np.degrees(np.sqrt(pitch/n))),
               actual_action_delta=None if numerical else float(change/n))
    return out


def save_cases(root,bridge,ordered,draws,cfg):
    state=bridge.env_state
    info=state.info
    def array(x):
        return np.asarray(x)[ordered]
    raw={k:array(state.data.__getattribute__(k)) for k in ("qpos","qvel")}
    raw["native_reset_keys"]=array(bridge.key_reset)
    raw["state_observation"]=array(state.obs["state"])
    raw["critic_observation"]=array(state.obs["privileged_state"])
    wrapped=bridge.env
    while "_mjx_model_v" not in vars(wrapped):
        wrapped=wrapped.env
    for k in ("geom_friction","body_ipos","body_mass","qpos0","dof_frictionloss","dof_armature"):
        field=getattr(wrapped._mjx_model_v,k)
        raw[k]=array(field) if getattr(wrapped._in_axes,k)==0 else np.asarray(field)
    np.savez_compressed(root/"initial_state.npz",**raw)
    cases=[]
    for i,idx in enumerate(ordered):
        cases.append({"pair_id":i,"env":int(idx),"band":int(info["study_bin"][idx]),
                      "command":array(info["command"])[i].tolist(),
                      "direction":array(info["pert_dir"])[i].tolist(),
                      "start_step":int(info["steps_until_next_pert"][idx]),
                      "duration_s":float(info["pert_duration_seconds"][idx]),
                      "duration_steps":int(info["pert_duration"][idx]),
                      "frontier_uniform":float(draws[idx])})
    write_json(root/"cases.json",{"population_seed":cfg["population_seed"],"cases":cases,
                                 "initial_state_sha256":digest(root/"initial_state.npz")})
    return cases


def run(seed, policy_mode, smoke=False):
    full=load_json(SPEC)
    cfg=full["calibration"]
    n=2 if smoke else cfg["per_band"]
    population=16 if smoke else cfg["pool_size"]
    assert seed in full["development_seeds"] and torch.cuda.device_count()==1
    root=ROOT/"results"/("calibration-smoke" if smoke else "calibration")/str(seed)/policy_mode
    root.mkdir(parents=True,exist_ok=True)
    if (root/"receipt.json").is_file():
        assert load_json(root/"receipt.json")["csv_sha256"]==digest(root/"episodes.csv")
        return
    settings=config()
    settings["course"].update(load_json(ROOT/"configs/v2.json")["course"])
    f=settings["course"]["frontier_fraction"]
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    torch.set_num_threads(2)
    weights=load_json(V2/"configs/v2_training_frozen.json")["weights"]
    raw=CalibrationCourse(settings,"B2",1000,24,population,"push",weights)
    bridge=StudyBridge(raw,population,cfg["population_seed"],None,24,device_rank=0,
                       randomization_fn=registry.get_domain_randomizer(settings["task"]))
    initial_obs=bridge.reset()
    initial=bridge.env_state
    ordered=indices_by_band(initial.info["study_bin"],n)
    # Conditioning on a planned push or a frontier draw leaves these native reset draws unchanged.
    draws=np.random.default_rng(cfg["dose_seed"]).uniform(size=population)
    cases=save_cases(root,bridge,ordered,draws,cfg)
    source=base_path(seed)
    actor=load_actor(source).requires_grad_(False)
    before={k:v.detach().clone() for k,v in actor.state_dict().items()}
    actions=actor.act if policy_mode=="stochastic" else actor.act_inference
    combos=[(mode,level) for mode in ("fixed","frontier") for level in cfg[mode]]
    if smoke:
        combos=[("fixed",0),("frontier",6)]
    rng=np.random.default_rng(cfg["ordering_seed"])
    rng.shuffle(combos)
    rows=[]
    start=perf_counter()
    horizon=bridge.max_episode_length
    compute=bridge.step
    with torch.inference_mode():
        selected=torch.as_tensor(ordered,device="cuda")
        for mode,level in combos:
            amp=amplitudes(mode,level,draws,f).astype(np.float32)
            info=dict(initial.info,pert_mag=jnp.asarray(amp),study_planned=jnp.full((population,),level>0),
                      study_episode_cap=jnp.full((population,),level,dtype=jnp.float32))
            bridge.env_state=initial.replace(info=info)
            obs=initial_obs
            torch.manual_seed(cfg["action_seed"])
            chunks=[]
            for _ in range(horizon):
                obs,_,done,extra=compute(actions(obs))
                p=bridge.pending.pop()[:, :NUM_PACKET]
                q=_jax_to_torch(bridge.env_state.info["v3_packet"])
                health=_jax_to_torch(bridge.env_state.info["v5_step"])
                values=torch.cat((p,q,health,done[:,None],extra["time_outs"][:,None]),dim=-1)
                chunks.append(values.index_select(0,selected))
            data=torch.stack(chunks).cpu().numpy().swapaxes(0,1)
            for i,(trajectory,case) in enumerate(zip(data,cases,strict=True)):
                measured=measured_episode(trajectory,case,raw.dt,horizon,raw.stable_ticks,settings["course"]["force_epsilon"],
                                          settings["evaluation"]["post_failure_speed_error"])
                assert measured["planned_push"]==(level>0)
                assert np.isclose(trajectory[0,COL["amplitude"]],amp[case["env"]],rtol=0,atol=1e-6)
                assert int(trajectory[0,COL["start"]])==case["start_step"]
                rows.append({"seed":seed,"policy":policy_mode,"mode":mode,"level":level,"band":case["band"],
                             "pair_id":i,"amplitude":float(amp[case["env"]]),"start_step":case["start_step"],
                             "planned_duration_s":case["duration_s"],"direction_x":case["direction"][0],
                             "direction_y":case["direction"][1],**measured})
            store_rows(rows,root/"episodes.partial.csv")
            print(f"calibration {seed} {policy_mode} {mode} a={level} rows={len(rows)}",flush=True)
    assert all(torch.equal(v,actor.state_dict()[k]) for k,v in before.items())
    assert not any(p.requires_grad for p in actor.parameters())
    assert len(rows)==3*n*len(combos)
    final=root/"episodes.csv"
    (root/"episodes.partial.csv").replace(final)
    write_json(root/"receipt.json",{"policy_sha256":digest(source),"normalizers_and_full_state_unchanged":True,
               "optimizer_steps":0,"spec_sha256":digest(SPEC),"pair_cases_sha256":digest(root/"cases.json"),
               "csv_sha256":digest(final),"rows":len(rows),"condition_order":combos,"actual_backend":raw._config.impl,
               "warnings":"Native solver stderr is kept in the worker log. Warp does not export warning bits per episode.",
               "nonfinite_episodes":sum(r["nonfinite_physics"] for r in rows),"wall_seconds":perf_counter()-start})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--policy",choices=("stochastic","mean"),required=True)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    run(a.seed,a.policy,a.smoke)


if __name__=="__main__":
    main()
