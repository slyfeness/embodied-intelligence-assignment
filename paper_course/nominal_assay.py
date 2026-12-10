"""Fixed-case Go1 assay derived from eval/run.py and stage1/diagnose.py.

Keeping the evaluator separate also excludes the former training bridge
and policy-loading dependencies.
"""
import hashlib
from pathlib import Path

import cv2
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
from mujoco_playground._src.locomotion.go1.joystick import Joystick, default_config
import numpy as np

jnp=jp


def sha(path):
    with Path(path).open("rb") as fd:
        return hashlib.file_digest(fd,"sha256").hexdigest()


class Assay(Joystick):
    def __init__(self,scenario,settings,episodes):
        cfg=default_config()
        cfg.impl="jax"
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


class Recorder(Assay):
    def __init__(self,scenario,settings,episodes,implementation):
        super().__init__(scenario,settings,episodes)
        if implementation!=self.mjx_model.impl.value:
            self._config.impl=implementation
            self._mjx_model=mjx.put_model(self.mj_model,impl=implementation)

    def reset_case(self, key, command, push, side):
        state = super().reset_case(key, command, push, side)
        fields = self._config.reward_config.scales.to_dict()
        state.metrics["stage1_raw"] = jnp.zeros(len(fields))
        return state

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        parts = super()._get_reward(data,action,info,metrics,done,first_contact,contact)
        metrics["stage1_raw"] = jnp.stack([parts[k] for k in sorted(parts)])
        return parts

    def snapshot(self, state):
        data = state.data
        w,x,y,z=data.qpos[3:7]
        roll=jnp.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
        pitch=jnp.arcsin(jnp.clip(2*(w*y-z*x),-1,1))
        yaw=jnp.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        toe=jnp.asarray([data.sensordata[self.mj_model.sensor_adr[i]] > 0 for i in self._feet_floor_found_sensor])
        return (data.qpos,data.qvel,data.ctrl,self.get_local_linvel(data),self.get_global_linvel(data),
                jnp.stack([roll,pitch,yaw]),toe,state.metrics["stage1_raw"],state.info["command"])

    def tick(self,state,action):
        state, metrics = super().step(state,action)
        return state, metrics, self.snapshot(state)


def make_video(sim, arrays, chosen, row, path):
    data=mujoco.MjData(sim.mj_model)
    height,width=720,1280
    sim.mj_model.vis.global_.offwidth=width
    sim.mj_model.vis.global_.offheight=height
    stream=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),25,(width,height))
    if not stream.isOpened():
        raise RuntimeError("Cannot open MP4 renderer")
    try:
        with mujoco.Renderer(sim.mj_model,height=height,width=width) as renderer:
            camera=mujoco.MjvCamera()
            camera.distance=2.6
            camera.azimuth=112
            camera.elevation=-19
            for tick in range(0,int(row["steps"]),2):
                data.qpos[:]=arrays["qpos"][tick,chosen]
                data.qvel[:]=arrays["qvel"][tick,chosen]
                data.ctrl[:]=arrays["ctrl"][tick,chosen]
                mujoco.mj_forward(sim.mj_model,data)
                camera.lookat[:]=data.qpos[:3]
                renderer.update_scene(data,camera=camera)
                frame=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
                vx,world=arrays["local"][tick,chosen,0],arrays["world"][tick,chosen,0]
                overlay=f"target {row['vx']:+.2f} m/s, yaw {row['yaw']:+.2f} rad/s | local {vx:+.2f} | world {world:+.2f} | {tick/50:.2f} s"
                cv2.rectangle(frame,(0,0),(width,30),(20,26,31),-1)
                cv2.putText(frame,overlay,(14,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(250,245,235),1,cv2.LINE_AA)
                stream.write(frame)
    finally:
        stream.release()
    reader=cv2.VideoCapture(str(path))
    try:
        assert reader.isOpened() and int(reader.get(cv2.CAP_PROP_FRAME_COUNT))==(int(row["steps"])+1)//2,path
    finally:
        reader.release()
