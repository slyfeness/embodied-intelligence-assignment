"""Evaluate frozen policies and archive actual observations, actions and MuJoCo states."""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
from jax import random
import mujoco
from mujoco import mjx
from mujoco_playground._src.wrapper_torch import _jax_to_torch, _torch_to_jax
import numpy as np
from tensordict import TensorDict
import torch
import warp

from eval.run import Assay, load_policy, summarize
from train.run import dump, sha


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
    height,width=540,960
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


def capture(checkpoint, cases, options, out, traced=False, videos=False, stochastic=False,
            full_tape=True, implementation="warp"):
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    policy=load_policy(checkpoint)
    sim=Recorder("straight",options,len(cases),implementation) if traced else Assay("straight",options,len(cases))
    reset=jax.jit(jax.vmap(sim.reset_case))
    advance=jax.jit(jax.vmap(sim.tick if traced else sim.step))
    keys=jax.vmap(random.PRNGKey)(jnp.asarray([r["seed"] for r in cases],jnp.uint32))
    commands=jnp.asarray([[r["vx"],0.,r["yaw"]] for r in cases],jnp.float32)
    state=reset(keys,commands,jnp.zeros(len(cases)),jnp.ones(len(cases)))
    base=np.asarray(state.data.qpos)
    rng=torch.Generator(device="cuda:0").manual_seed(677319)
    packets=[]
    tape=[]
    fields=("qpos","qvel","ctrl","local","world","rpy","contacts","raw_rewards","command",
            "state_pre","critic_pre","actor_mean","actor_executed")
    # Transfer each field once at the end to preserve the exact policy inputs and controls.
    with torch.inference_mode():
        for _ in range(1000):
            obs=_jax_to_torch(state.obs["state"])
            critic=_jax_to_torch(state.obs["privileged_state"]) if traced else None
            td=TensorDict({"state":obs},batch_size=[len(cases)])
            mu=policy.act_inference(td)
            commanded=mu if not stochastic else mu+torch.randn(mu.shape,device=mu.device,generator=rng)*policy.std
            active=commanded.clamp(-1,1)
            if traced:
                state, packet, raw=advance(state,_torch_to_jax(active))
                tape.append((*map(_jax_to_torch,raw),obs,critic,mu,active))
            else:
                state,packet=advance(state,_torch_to_jax(active))
            packets.append(_jax_to_torch(packet))
    packet=torch.stack(packets).cpu().numpy()
    rows=summarize(packet,cases,"straight",options)
    if traced:
        arrays={name:torch.stack(column).cpu().numpy()
                for name,column in zip(fields,zip(*tape,strict=True),strict=True)}
        arrays["valid"]=np.arange(1000)[:,None]<np.asarray([r["steps"] for r in rows])[None,:]
        valid=arrays["valid"]
        dv=arrays["qpos"][:,:,:3]-base[None,:,:3]
        arrays["displacement_world"]=dv
        q=base[:,3:7]
        heading=np.stack((1.-2.*(q[:,2]**2+q[:,3]**2),2.*(q[:,1]*q[:,2]+q[:,0]*q[:,3])),axis=1)
        initial_forward_displacement=(dv[:,:,:2]*heading[None,:,:]).sum(axis=2)
        arrays["initial_forward_displacement"]=initial_forward_displacement
        segments=np.diff(arrays["qpos"][:,:,:3],axis=0,prepend=base[None,:,:3])
        arrays["cumulative_distance_m"]=np.linalg.norm(segments,axis=2).cumsum(axis=0)
        scales=sim._config.reward_config.scales.to_dict()
        names=sorted(scales)
        arrays["weighted_rewards"]=arrays["raw_rewards"]*np.asarray([scales[k] for k in names],dtype=np.float32)
        recomposed=np.clip(.02*arrays["weighted_rewards"].sum(axis=-1),0,10000)
        assert np.allclose(recomposed[valid],packet[:,:,5][valid],rtol=1e-5,atol=1e-6)
        assert np.allclose(arrays["state_pre"][:,:,45:48][valid],arrays["command"][valid])
        for i,r in enumerate(rows):
            n=int(r["steps"])
            r["forward_body_mean_ms"]=float(arrays["local"][:n,i,0].mean()) if n else None
            r["displacement_world_x_m"]=float(dv[n-1,i,0]) if n else None
            r["displacement_initial_heading_m"]=float(initial_forward_displacement[n-1,i]) if n else None
            r["valid_motion_steps"]=n
        motion_fields=("qpos","local","world","rpy","contacts","valid","command","displacement_world",
                       "initial_forward_displacement","cumulative_distance_m")
        if full_tape:
            saved=arrays
        else:
            saved={k:arrays[k] for k in motion_fields}
        np.savez_compressed(out/"steps.npz",**saved,reward_names=np.asarray(names),
                            case_seeds=np.asarray([r["seed"] for r in rows]),initial_qpos=base,summary_packet=packet)
        if videos:
            showcased=(sorted({(r["vx"],r["yaw"]) for r in rows}) if full_tape else
                       [(0.8,0.),(-0.8,0.),(0.,0.6),(0.8,0.6)])
            for vx,yaw in showcased:
                eligible=[i for i,r in enumerate(rows) if (r["vx"],r["yaw"])==(vx,yaw)]
                i=max(eligible,key=lambda k:rows[k]["steps"])
                make_video(sim,arrays,i,rows[i],out/f"vx_{vx:+.1f}_yaw_{yaw:+.1f}.mp4")
    else:
        # Preserve signed body velocity for every formal case even without the high-volume tape.
        for i,r in enumerate(rows):
            n=int(r["steps"])
            r["forward_body_mean_ms"]=float(packet[:n,i,0].mean()) if n else None
        # World interpolation is never used in traced diagnostic data. For the gate,
        # re-run via the traced path to record actual world displacement.
    with (out/"episodes.csv").open("w",newline="") as log:
        writer=csv.DictWriter(log,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dump(out/"receipt.json",dict(cases=len(rows),stochastic=stochastic,controller_backend=sim.mjx_model.impl.value,
          checkpoint_sha256=sha(checkpoint),episodes_sha256=sha(out/"episodes.csv"),
          steps_sha256=sha(out/"steps.npz") if traced else None,
          valid_steps=sum(int(r["steps"]) for r in rows),numeric=sum(r["stop"]=="NUMERICAL" for r in rows)))
    print(f"{out}: {len(rows)} cases, {sum(r['success'] for r in rows)} passed",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--suite",choices=("m2","stochastic","development","acceptance"),required=True)
    a=p.parse_args()
    plan=json.loads(Path("stage1/configs/protocol.json").read_text())["evaluation"]
    settings=json.loads(Path("configs/frozen.json").read_text())["evaluation"]
    suite=a.suite
    if suite in ("m2","stochastic"):
        commands=[(v,0.) for v in plan["diagnostic_vx"]] if suite=="m2" else [(.8,0.)]
        count=plan["diagnostic_seeds"]
        first=plan["diagnostic_seed_first"]
    else:
        commands=plan["fixed_cases_vx_yaw"]
        count=plan["formal_eval_seeds"]
        first=plan["formal_eval_seed_first"] if suite=="acceptance" else plan["development_eval_seed_first"]
    cases=[dict(vx=v,yaw=w,cell=None,seed=k) for v,w in commands for k in range(first,first+count)]
    if suite=="acceptance":
        sealed=json.loads(Path("stage1/configs/formal_plan.json").read_text())
        assert sha(Path("stage1/configs/protocol.json"))==sealed["protocol_sha256"]
        assert sha(Path("stage1/configs/native_runtime.json"))==sealed["native_runtime_sha256"]
        assert cases==[{k:v for k,v in row.items() if k!="vy"} for row in sealed["cases"]]
    historical=suite in ("m2","stochastic")
    implementation="warp" if historical else json.loads(Path("stage1/configs/native_runtime.json").read_text())["impl"]
    capture(a.checkpoint,cases,settings,a.out,traced=True,videos=suite in ("m2","acceptance"),
            stochastic=suite=="stochastic",full_tape=historical,implementation=implementation)


if __name__=="__main__":
    main()
