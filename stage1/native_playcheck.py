"""Read-only reproduction of the native play loop on the developer checkpoint."""
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jp
from jax import random
from mujoco_playground import registry, wrapper_torch
import numpy as np
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
import torch

from eval.run import load_policy
from train.run import dump, sha


def main():
    out=Path("stage1/data/native_playcheck")
    out.mkdir(exist_ok=False)
    base=Path("stage1/data/native/dev/9001")
    cfg_data=json.loads((base/"effective.json").read_text())
    checkpoint=base/"update_1000.pt"
    native_cfg=registry.get_default_config("Go1JoystickFlatTerrain")
    native_cfg.impl=cfg_data["impl"]
    env=registry.load("Go1JoystickFlatTerrain",config=native_cfg)
    torch.set_num_threads(2)
    wrapper=wrapper_torch.RSLRLBraxWrapper(env,12,9001,native_cfg.episode_length,1,device_rank=0)
    wrapper.cfg=native_cfg.to_dict()
    runner=OnPolicyRunner(wrapper,cfg_data["ppo"],None,device="cuda:0")
    runner.load(str(checkpoint),load_optimizer=False,map_location="cpu")
    official=runner.get_inference_policy(device="cuda:0")
    alternate=load_policy(checkpoint)

    def reset(key,command,hold):
        state=env.reset(key)
        def fixed(current):
            current.info.update(command=command,steps_until_next_cmd=jp.int32(1<<26))
            return current.replace(obs=env._get_obs(current.data,current.info))
        return jax.lax.cond(hold,fixed,lambda current:current,state)

    def step(state,input_):
        command=state.info["command"]
        supplied=state.obs["state"][45:48]
        out=env.step(state,input_)
        p=out.data
        features=(command,supplied,env.get_local_linvel(p),env.get_global_linvel(p),
                  p.qpos,p.qvel,p.ctrl,out.done)
        return out,features

    reset_many=jax.jit(jax.vmap(reset))
    step_many=jax.jit(jax.vmap(step))
    modes=("official_commands",)*10+("fixed_forward",)*10+("fixed_backward",)*10
    goals=[0.]*10+[.8]*10+[-.8]*10
    keys=jax.vmap(random.PRNGKey)(jp.asarray(list(range(586001,586011))*3,jp.uint32))
    inputs=jp.asarray([[g,0.,0.] for g in goals],jp.float32)
    state=reset_many(keys,inputs,jp.asarray([m!="official_commands" for m in modes]))
    initial=np.asarray(state.data.qpos)
    tensors=[]
    largest=0.
    with torch.inference_mode():
        for tick in range(1000):
            obs=wrapper_torch._jax_to_torch(state.obs["state"])
            td=TensorDict({"state":obs},batch_size=[len(modes)])
            raw=official(td)
            if tick%100==0:
                largest=max(largest,float(torch.max(abs(raw-alternate.act_inference(td))).item()))
            action=raw.clamp(-1.,1.)
            state,result=step_many(state,wrapper_torch._torch_to_jax(action))
            tensors.append((*map(wrapper_torch._jax_to_torch,result),raw,action))
    keys=("command","obs_command","local_vel","world_vel","qpos","qvel","ctrl","done","action_mean","action_executed")
    arrays={k:torch.stack(items).cpu().numpy() for k,items in zip(keys,zip(*tensors,strict=True),strict=True)}
    arrays["initial_qpos"]=initial
    rows=[]
    for i,mode in enumerate(modes):
        flag=arrays["done"][:,i]
        idx=np.flatnonzero(flag)
        n=int(idx[0]+1) if idx.size else 1000
        body=arrays["local_vel"][:n,i,0]
        movement=np.diff(arrays["qpos"][:n,i,:2],axis=0,prepend=initial[i:i+1,:2])
        cmd=arrays["command"][:n,i,0]
        match=np.any(arrays["command"][:n,i]!=arrays["obs_command"][:n,i],axis=1)
        forward=[1.-2.*(initial[i,5]**2+initial[i,6]**2),
                 2.*(initial[i,4]*initial[i,5]+initial[i,3]*initial[i,6])]
        q=arrays["qpos"][n-1,i,:2]-initial[i,:2]
        rows.append(dict(mode=mode,seed=586001+i%10,steps=n,fall=bool(idx.size),
                    mean_body_vx_ms=float(body.mean()),mean_abs_body_vx_ms=float(np.abs(body).mean()),
                    mean_abs_target_ms=float(np.abs(cmd).mean()),
                    fixed_or_dynamic_rmse_ms=float(np.sqrt(((body-cmd)**2).mean())),
                    path_m=float(np.linalg.norm(movement,axis=1).sum()),
                    net_initial_heading_m=float(q@forward),command_obs_mismatch_steps=int(match.sum()),
                    command_changes=int(np.any(np.diff(arrays["command"][:n,i],axis=0)!=0,axis=1).sum())))
    np.savez_compressed(out/"steps.npz",**arrays)
    with (out/"episodes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    stats=dict(checkpoint_sha256=sha(checkpoint),max_abs_original_vs_eval_actor=largest,groups={},episodes=rows)
    for mode in set(modes):
        cohort=[x for x in rows if x["mode"]==mode]
        stats["groups"][mode]={k:float(np.mean([x[k] for x in cohort])) for k in cohort[0] if k not in ("mode","seed")}
    dump(out/"receipt.json",stats)
    print(json.dumps(stats["groups"]),flush=True)


if __name__=="__main__":
    main()
