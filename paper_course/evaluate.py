"""Fixed nominal motion, gradient-free stress cases and real trajectory renders."""
import argparse
import csv
import json
from pathlib import Path

from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks
import jax
import jax.numpy as jp
import numpy as np

from brax_diagnostics.plan import write_json
from paper_course.nominal_assay import Recorder, make_video, summarize, sha

ROOT=Path("paper_course")
STAGE1=Path("stage1/configs/formal_plan.json")
BASELINE_PLAN_SHA="44c573adbfc7339f0589861d0f023371abda488a5107437cc0ad1057e6482246"


def cases(config, scenario):
    if scenario=="fundamental":
        assert sha(STAGE1)==BASELINE_PLAN_SHA
        return json.loads(STAGE1.read_text())["cases"]
    seed=config["eval_seed_first"]
    e=config["eval_extra_episodes_per_case"]
    motion=[(.8,0.),(-.8,0.),(.8,.6),(-.8,-.6)]
    if scenario=="expanded":
        width=config["bin_width"]
        centers=np.arange(config["target_low"]+width/2,config["target_high"],width)
        return [dict(vx=float(v),vy=0.,yaw=float(w),seed=seed+k,cell=[i,j],push=0.,direction=0)
                for i,v in enumerate(centers) for j,w in enumerate(centers)
                for k in range(config["eval_primary_episodes_per_cell"])]
    if scenario.startswith("push"):
        strength=config["eval_options"]["push_peak_n"] if scenario=="push" else 0.
        return [dict(vx=v,vy=0.,yaw=w,seed=seed+100+k,cell=None,push=strength,direction=side,
                     pair=f"{i}:{side}:{k}") for i,(v,w) in enumerate(motion)
                for side in (-1,1) for k in range(e)]
    return [dict(vx=v,vy=0.,yaw=w,seed=seed+100+k,cell=None,push=0.,direction=0)
            for v,w in motion for k in range(e)]


def make_policy_factory(obs, action_size):
    recipe=json.loads((ROOT/"configs"/"brax_baseline.json").read_text())["runtime"]["official_recipe"]
    net=networks.make_ppo_networks({k:v.shape[1:] for k,v in obs.items()},action_size,
                                   running_statistics.normalize, **recipe["network_factory"])
    return networks.make_inference_fn(net)


def load_policy(params,obs,action_size,deterministic=True):
    return make_policy_factory(obs,action_size)(params,deterministic=deterministic)


def evaluate(weights,out,scenarios,config,render=False,policy_override=None):
    out.mkdir(parents=True,exist_ok=False)
    params=model.load_params(weights) if policy_override is None else None
    result={}
    for sc in scenarios:
        spec=cases(config,sc)
        options=(json.loads(Path("configs/frozen.json").read_text())["evaluation"]
                 if sc=="fundamental" else config["eval_options"])
        use_render=render and sc in ("fundamental","slope","push")
        env=Recorder("push" if sc=="push_control" else (sc if sc.startswith("noise") or sc in ("push","slope") else "straight"),
                     options,len(spec),"jax")
        keys=jax.vmap(jax.random.PRNGKey)(jp.asarray([x["seed"] for x in spec],jp.uint32))
        targets=jp.asarray([[r["vx"],r["vy"],r["yaw"]] for r in spec],jp.float32)
        force=jp.asarray([r.get("push",0.) for r in spec],jp.float32)
        side=jp.asarray([r.get("direction",0.) for r in spec],jp.float32)
        state=jax.jit(jax.vmap(env.reset_case))(keys,targets,force,side)
        base=np.asarray(state.data.qpos)
        factory=make_policy_factory(state.obs,env.action_size) if policy_override is None else None
        trace_names=("qpos","qvel","ctrl","local","world","rpy","contacts","raw_rewards","command")
        if policy_override is None:
            def scan(initial,parameters):
                net=factory(parameters,deterministic=True)
                def step(s,_):
                    a=net(s.obs,jax.random.PRNGKey(0))[0]
                    new,packet,rec=jax.vmap(env.tick)(s,a)
                    fields=rec if use_render else ()
                    return new,(packet,rec[0][:,:3],rec[6],fields)
                return jax.lax.scan(step,initial,None,length=1000)[1]
            packet,pos,feet,tape=jax.device_get(jax.jit(scan)(state,params))
        else:
            advance=jax.jit(jax.vmap(env.tick))
            packets,poses,contacts=[],[],[]
            for _ in range(1000):
                a=policy_override(np.asarray(state.obs["state"]))
                state,packet,tr=advance(state,jp.asarray(a))
                packets.append(np.asarray(packet)); poses.append(np.asarray(tr[0][:,:3])); contacts.append(np.asarray(tr[6]))
            packet,pos,feet,tape=np.asarray(packets),np.asarray(poses),np.asarray(contacts),()
        rows=summarize(packet,spec,"push" if sc in ("push","push_control") else sc,options)
        q=base[:,3:7]
        heading=np.stack((1-2*(q[:,2]**2+q[:,3]**2),2*(q[:,1]*q[:,2]+q[:,0]*q[:,3])),axis=-1)
        disp=np.sum((pos[:,:,:2]-base[None,:,:2])*heading[None,:,:],axis=-1)
        for i,r in enumerate(rows):
            n=r["steps"]
            p=packet[:n,i]
            begin=options["push_start"]+options["push_ticks"]
            after=p[begin:]
            vxerr=np.square(after[:,0]-r["vx"])
            yawerr=np.square(after[:,2]-r["yaw"])
            denom=1000-begin
            if sc=="push":
                r["post_push_rmse_v"]=float(np.sqrt((vxerr.sum()+(denom-len(after))*max(options["failure_error"][0],np.abs(after[:,0]-r["vx"]).max(initial=0))**2)/denom))
                r["post_push_rmse_yaw"]=float(np.sqrt((yawerr.sum()+(denom-len(after))*max(options["failure_error"][1],np.abs(after[:,2]-r["yaw"]).max(initial=0))**2)/denom))
            r.update(scenario=sc,survived=r["stop"]=="HORIZON",
                     vx_mean=float(p[:,0].mean()) if n else None,yaw_mean=float(p[:,2].mean()) if n else None,
                     heading_displacement=float(disp[n-1,i]) if n else None,
                     action_change_per_step=r["action_change"]/n if n else None,
                     contacts_after_2s=int(np.count_nonzero(feet[101:n,i]!=feet[100:n-1,i])) if n>101 else 0)
        path=out/f"{sc}.csv"
        with path.open("w",newline="") as f:
            writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        if use_render:
            named=dict(zip(trace_names,tape,strict=True))
            group=[i for i,r in enumerate(rows) if (r["vx"],r["yaw"])==(.8,0.) and (sc!="push" or r["direction"]==1)]
            median=float(np.median([rows[i]["rmse_v"] for i in group]))
            i=min(group,key=lambda i:(abs(rows[i]["rmse_v"]-median),rows[i]["seed"]))
            n=rows[i]["steps"]
            if n>0:
                make_video(env,named,i,rows[i],out/f"{sc}.mp4")
                np.savez_compressed(out/f"{sc}_episode.npz",**{k:v[:n,i] for k,v in named.items()},
                                    case_index=i,seed=rows[i]["seed"],initial_qpos=base[i])
        result[sc]=dict(episodes=len(rows),success=sum(r["success"] for r in rows),falls=sum(r["stop"]=="FALL" for r in rows),
                        numerical=sum(r["stop"]=="NUMERICAL" for r in rows),csv_sha256=sha(path))
        print(sc,result[sc],flush=True)
    write_json(out/"receipt.json",dict(weight_sha256=sha(weights),results=result,nominal_physics=True,config=config))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--config",type=Path,default=ROOT/"configs"/"frozen.json")
    p.add_argument("--scenarios",nargs="+",default=["expanded","fundamental"])
    p.add_argument("--render",action="store_true")
    a=p.parse_args()
    evaluate(a.weights,a.out,a.scenarios,json.loads(a.config.read_text()),a.render)
