"""Native Go1 evaluation with fixed commands, matched pushes and measured traces."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jp
from jax import random
import mujoco
from mujoco import mjx
from mujoco_playground._src.locomotion.go1.joystick import Joystick, default_config
from mujoco_playground._src.wrapper_torch import _jax_to_torch, _torch_to_jax
import numpy as np
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
import torch
import warp

from train.run import dump, policy_config, sha

FEATURES=("vx","vy","yaw","roll","pitch","reward","fall","action_change","force_y","height")


class Assay(Joystick):
    def __init__(self,scenario,settings,episodes):
        cfg=default_config()
        cfg.noise_config.level=float(scenario[-1]) if scenario.startswith("noise") else 1.
        cfg.naconmax=max(2048,8*episodes)
        self.options=settings
        self.scenario=scenario
        super().__init__(config=cfg)
        if scenario=="slope":
            angle=np.deg2rad(settings["slope_deg"])
            floor=self.mj_model.geom("floor").id
            self.mj_model.geom_quat[floor]=[np.cos(angle/2),0,np.sin(angle/2),0]
            self.mj_model.geom_friction[floor,0]=1.
            self._mjx_model=mjx.put_model(self.mj_model,impl=cfg.impl)
        self.cameras=self.mj_model.cam_pos.copy()

    def reset_case(self,key,command,push,direction):
        state=super().reset(key)
        # The planar position offset is irrelevant in flat conditions. Start on
        # the same zero-height line on the inclined plane as on flat.
        if self.scenario=="slope":
            data=state.data.replace(qpos=state.data.qpos.at[0].set(0.))
            state=state.replace(data=mjx.forward(self.mjx_model,data))
        state.info.update(command=command,steps_until_next_cmd=jp.int32(1<<26),
                          fixed_peak=push,force_sign=direction,eval_tick=jp.int32(0))
        return state.replace(obs=self._get_obs(state.data,state.info))

    def step(self,state,action):
        tick=state.info["eval_tick"]
        rel=tick-self.options["push_start"]
        duration=self.options["push_ticks"]
        y=jp.where((rel>=0)&(rel<duration),
                  state.info["force_sign"]*state.info["fixed_peak"]*jp.sin(jp.pi*(rel+.5)/duration),0.)
        force=jp.zeros_like(state.data.xfrc_applied).at[self._torso_body_id,1].set(y)
        before=state.info["last_act"]
        out=super().step(state.replace(data=state.data.replace(xfrc_applied=force)),action)
        out.info["eval_tick"]=tick+1
        data=out.data
        w,x,a,z=data.qpos[3:7]
        roll=jp.arctan2(2*(w*x+a*z),1-2*(x*x+a*a))
        pitch=jp.arcsin(jp.clip(2*(w*a-z*x),-1,1))
        vel=self.get_local_linvel(data)
        packet=jp.stack((vel[0],vel[1],self.get_gyro(data)[2],roll,pitch,out.reward,out.done,
                         jp.square(action-before).sum(),data.xfrc_applied[self._torso_body_id,1],data.qpos[2]))
        return out,packet


def load_policy(checkpoint,seed=1):
    cfg=policy_config(seed)
    config=cfg.policy.to_dict()
    config.pop("class_name")
    obs=TensorDict({"state":torch.zeros((1,48)),"privileged_state":torch.zeros((1,123))},batch_size=[1])
    actor=ActorCritic(obs,cfg.obs_groups.to_dict(),12,**config)
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    actor.load_state_dict(state["model_state_dict"],strict=True)
    return actor.eval().requires_grad_(False).to("cuda:0")


def valid_window(flags,required):
    current=0
    for good in flags:
        current=current+1 if good else 0
        if current>=required:
            return True
    return False


def summarize(packet,cases,scenario,options):
    horizon=len(packet)
    rows=[]
    for i,case in enumerate(cases):
        data=packet[:,i]
        numeric=~np.isfinite(data).all(1)
        failures=np.flatnonzero(numeric | (data[:,6]>0))
        fail=int(failures[0]) if failures.size else None
        invalid=bool(fail is not None and numeric[fail])
        n=horizon if fail is None else fail+(not invalid)
        obs=data[:n]
        dv=obs[:,0]-case["vx"]
        dw=obs[:,2]-case["yaw"]
        dx2,dw2=np.square(dv),np.square(dw)
        penalty_v=max(float(np.abs(dv).max(initial=0)),options["failure_error"][0])
        penalty_w=max(float(np.abs(dw).max(initial=0)),options["failure_error"][1])
        rmse_v=float(np.sqrt((dx2.sum()+(horizon-n)*penalty_v**2)/horizon))
        rmse_w=float(np.sqrt((dw2.sum()+(horizon-n)*penalty_w**2)/horizon))
        angles=np.rad2deg(obs[:,3:5])
        passed=fail is None and rmse_v<=options["joint_rmse_thresholds"][0] and rmse_w<=options["joint_rmse_thresholds"][1]
        recovery=None
        if scenario=="push":
            start=options["push_start"]+options["push_ticks"]
            end=min(n,start+options["recovery_steps"])
            stable=(np.hypot(dv,obs[:,1])<options["recovery_speed_tol"]) & (
                np.abs(angles).max(axis=1)<options["recovery_attitude_limit_deg"])
            recovery=valid_window(stable[start:end],options["recovery_contiguous_steps"])
        rows.append(dict(episode=i,seed=case["seed"],scenario=scenario,vx=case["vx"],yaw=case["yaw"],
            vx_bin=case["cell"][0] if case["cell"] is not None else None,
            yaw_bin=case["cell"][1] if case["cell"] is not None else None,pair=case.get("pair"),peak_target_n=case.get("peak_n"),
            direction=case.get("direction"),steps=n,stop="HORIZON" if fail is None else "NUMERICAL" if invalid else "FALL",
            success=passed,rmse_v=rmse_v,rmse_yaw=rmse_w,rmse_v_while_valid=float(np.sqrt(dx2.mean())) if n else None,
            rmse_yaw_while_valid=float(np.sqrt(dw2.mean())) if n else None,
            roll_rmse_deg=float(np.sqrt(np.square(angles[:,0]).mean())) if n else None,
            pitch_rmse_deg=float(np.sqrt(np.square(angles[:,1]).mean())) if n else None,
            action_change=float(obs[:,7].sum()),reward=float(obs[:,5].sum()),
            actual_peak_n=float(np.abs(obs[:,8]).max(initial=0)),actual_impulse_y_ns=float(.02*obs[:,8].sum()),
            window=recovery,recovery_survived=(recovery and fail is None) if recovery is not None else None))
    return rows


def render_frames(env,frames,case,scenario,path):
    data=mujoco.MjData(env.mj_model)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    env.mj_model.vis.global_.offwidth=1280
    env.mj_model.vis.global_.offheight=720
    with mujoco.Renderer(env.mj_model,height=720,width=1280) as renderer:
        plt_fig,axes=plt.subplots(2,2,figsize=(13,8))
        for axis,(tick,qpos,qvel,ctrl) in zip(axes.flat,frames,strict=True):
            data.qpos[:],data.qvel[:],data.ctrl[:]=qpos,qvel,ctrl
            mujoco.mj_forward(env.mj_model,data)
            cam=mujoco.MjvCamera()
            cam.lookat[:]=qpos[:3]
            cam.distance=2.4
            cam.azimuth=122
            cam.elevation=-20
            renderer.update_scene(data,camera=cam)
            axis.imshow(renderer.render())
            axis.set_title(f"{scenario} · t = {(tick+1)*env.dt:.2f} s")
            axis.axis("off")
        plt_fig.suptitle(f"Go1 · vx={case['vx']:.2f} m/s · yaw={case['yaw']:.2f} rad/s")
        plt_fig.tight_layout()
        plt_fig.savefig(path,dpi=130)
        plt.close(plt_fig)


def evaluate(checkpoint,scenes,manifest,config,out,trace=False,smoke=False):
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    options=config["evaluation"]
    actor=load_policy(checkpoint)
    trained_sha=sha(checkpoint)
    horizon=1000
    out.mkdir(exist_ok=True,parents=True)
    for scenario in scenes:
        dest=out/f"{scenario}.csv"
        receipt=out/f"{scenario}.json"
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            assert saved["checkpoint_sha256"]==trained_sha and saved["csv_sha256"]==sha(dest)
            continue
        trials=manifest["cases"][scenario]
        if smoke:
            trials=trials[:2]
        sim=Assay(scenario,options,len(trials))
        reset=jax.jit(jax.vmap(sim.reset_case))
        advance=jax.jit(jax.vmap(sim.step))
        keys=jax.vmap(random.PRNGKey)(jp.asarray([x["seed"] for x in trials],jp.uint32))
        commands=jp.asarray([[r["vx"],0.,r["yaw"]] for r in trials],jp.float32)
        push=jp.asarray([r.get("peak_n",0.) for r in trials],jp.float32)
        direction=jp.asarray([r.get("direction",1) for r in trials],jp.float32)
        started=time.perf_counter()
        state=reset(keys,commands,push,direction)
        stack=[]
        snapshots=[]
        capture_ticks=(0,1,2,3,5,9,19,49,149,299)
        with torch.inference_mode():
            for tick in range(horizon):
                obs=_jax_to_torch(state.obs["state"])
                action=actor.act_inference(TensorDict({"state":obs},batch_size=[len(trials)])).clamp(-1,1)
                state,packet=advance(state,_torch_to_jax(action))
                stack.append(_jax_to_torch(packet))
                if trace and scenario in ("straight","slope") and tick in capture_ticks:
                    snapshots.append((tick,np.asarray(state.data.qpos),np.asarray(state.data.qvel),np.asarray(state.data.ctrl)))
        packet=torch.stack(stack).cpu().numpy()
        rows=summarize(packet,trials,scenario,options)
        with dest.open("w",newline="") as file:
            writer=csv.DictWriter(file,list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        record=dict(episodes=len(trials),checkpoint_sha256=trained_sha,csv_sha256=sha(dest),
                    seconds=time.perf_counter()-started,simulator=sim.mjx_model.impl.value,
                    numerical=sum(r["stop"]=="NUMERICAL" for r in rows),control_dt=sim.dt,
                    physics_dt=float(sim.mj_model.opt.timestep),n_substeps=sim.n_substeps)
        if scenario=="slope":
            floor=sim.mj_model.geom("floor").id
            record["floor_quaternion"]=sim.mj_model.geom_quat[floor].tolist()
            record["floor_slope_deg"]=float(np.rad2deg(2*np.arccos(record["floor_quaternion"][0])))
            assert np.isclose(record["floor_slope_deg"],options["slope_deg"]),record

        if snapshots:
            selected=next((i for i,r in enumerate(rows) if r["steps"]>299),None)
            wanted=(0,49,149,299)
            if selected is None:
                selected=max(range(len(rows)),key=lambda i:rows[i]["steps"])
                available=[tick for tick in capture_ticks if tick<rows[selected]["steps"]]
                if len(available)>=4:
                    wanted=tuple(available[i] for i in np.linspace(0,len(available)-1,4,dtype=int))
                else:
                    selected=None
            if selected is not None:
                frames=[(tick,qpos[selected],qvel[selected],ctrl[selected])
                        for tick,qpos,qvel,ctrl in snapshots if tick in wanted]
                raw=out/f"{scenario}_frames.npz"
                np.savez_compressed(raw,episode=selected,tick=[r[0] for r in frames],
                    qpos=[r[1] for r in frames],qvel=[r[2] for r in frames],ctrl=[r[3] for r in frames],
                    packet=packet[:rows[selected]["steps"],selected],fields=FEATURES)
                render_frames(sim,frames,trials[selected],scenario,out/f"{scenario}_frames.png")
                record.update(render_episode=selected,frame_ticks=[int(t) for t in wanted],frames_sha256=sha(raw),png_sha256=sha(out/f"{scenario}_frames.png"))
        dump(receipt,record)
        print(f"{scenario}: {len(rows)} episodes, {sum(r['success'] for r in rows)} passed; {record['seconds']:.1f} s",flush=True)
        del sim,advance,reset,state,packet,stack
        gc.collect()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scenes",nargs="+",default=["main"])
    p.add_argument("--trace",action="store_true")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    evaluate(a.checkpoint,a.scenes,json.loads(a.cases.read_text()),json.loads(a.config.read_text()),a.out,a.trace,a.smoke)


if __name__=="__main__":
    main()
