"""Read the frozen-policy diagnostic tapes and display measured mechanics."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train.run import dump, sha

MODELS=("B_101","B_202","F_202")
SPEEDS=(.4,.8,-.4,-.8)
ROOT=Path("stage1")


def audit():
    charts=ROOT/"figures"
    charts.mkdir(exist_ok=True)
    fs, axs=plt.subplots(3,4,figsize=(16,9),sharex=True,constrained_layout=True)
    ps, ap=plt.subplots(3,4,figsize=(16,9),sharex=True,constrained_layout=True)
    acts, aa=plt.subplots(3,4,figsize=(16,9),sharex=True,constrained_layout=True)
    reward, ar=plt.subplots(3,4,figsize=(18,10),sharex=True,constrained_layout=True)
    results=[]
    for i,model in enumerate(MODELS):
        folder=ROOT/"data/m2"/model
        receipt=json.loads((folder/"receipt.json").read_text())
        assert receipt["cases"]==40 and not receipt["stochastic"]
        assert receipt["steps_sha256"]==sha(folder/"steps.npz")
        assert receipt["episodes_sha256"]==sha(folder/"episodes.csv")
        with (folder/"episodes.csv").open(newline="") as f:
            records=list(csv.DictReader(f))
        with np.load(folder/"steps.npz",allow_pickle=False) as file:
            tape={k:file[k] for k in ("initial_qpos","qpos","qvel","local","world","rpy","contacts",
                                     "actor_mean","actor_executed","weighted_rewards","reward_names","valid",
                                     "displacement_world","cumulative_distance_m","command")}
        time=np.arange(1000)*.02+.02
        base=tape["initial_qpos"][:,3:7]
        heading=np.stack((1.-2.*(base[:,2]**2+base[:,3]**2),2.*(base[:,1]*base[:,2]+base[:,0]*base[:,3])),axis=1)
        displacement=(tape["displacement_world"][:,:,:2]*heading[None,:,:]).sum(axis=-1)
        for j,v in enumerate(SPEEDS):
            inds=[k for k,r in enumerate(records) if float(r["vx"])==v]
            assert len(inds)==10
            assert [int(records[k]["seed"]) for k in inds]==list(range(580001,580011))
            local=tape["local"][:,inds,0]
            valid=tape["valid"][:,inds]
            weighted=tape["weighted_rewards"][:,inds]
            days=[]
            for idx in inds:
                n=int(records[idx]["steps"])
                begin=min(100,max(0,n-1))
                foot=tape["contacts"][begin:n,idx].astype(bool)
                qpos=tape["qpos"][begin:n,idx,7:]
                qvel=tape["qvel"][begin:n,idx,6:]
                action=tape["actor_executed"][begin:n,idx]
                mean=tape["actor_mean"][begin:n,idx]
                speed=tape["local"][begin:n,idx,0]
                if n:
                    days.append(dict(seed=int(records[idx]["seed"]),steps=n,
                        signed_mean_local_speed_ms=float(speed.mean()),
                        local_speed_p05_p95_ms=np.quantile(speed,[.05,.95]).tolist(),
                        initial_heading_final_displacement_m=float(displacement[n-1,idx]),
                        world_displacement_m=tape["displacement_world"][n-1,idx].tolist(),
                        cumulative_path_m=float(tape["cumulative_distance_m"][n-1,idx]),
                        executed_action_rms=float(np.sqrt(np.mean(action**2))),
                        actor_mean_rms=float(np.sqrt(np.mean(mean**2))),
                        action_temporal_sd=float(action.std(axis=0).mean()),
                        joint_position_temporal_sd_rad=float(qpos.std(axis=0).mean()),
                        joint_speed_rms_rads=float(np.sqrt(np.mean(qvel**2))),
                        foot_contact_fraction=foot.mean(axis=0).tolist(),
                        foot_switch_counts=np.sum(foot[1:]!=foot[:-1],axis=0).tolist(),
                        cross_zero_fraction=float(np.mean(speed*v<0)),
                        global_mean_linear_velocity=tape["world"][begin:n,idx].mean(axis=0).tolist(),
                        weighted_reward_means=tape["weighted_rewards"][begin:n,idx].mean(axis=0).tolist(),
                        actual_start_heading_rad=float(np.arctan2(heading[idx,1],heading[idx,0]))))
            def avg(k):
                return float(np.mean([r[k] for r in days]))
            rows=[records[k] for k in inds]
            result=dict(model=model,target_ms=v,count=len(rows),passes=sum(r["success"]=="True" for r in rows),
                falls=sum(r["stop"]=="FALL" for r in rows),
                velocity_ms=avg("signed_mean_local_speed_ms"),projection_m=avg("initial_heading_final_displacement_m"),
                path_m=avg("cumulative_path_m"),joint_speed_rms=avg("joint_speed_rms_rads"),
                action_temporal_sd=avg("action_temporal_sd"),joint_angle_temporal_sd=avg("joint_position_temporal_sd_rad"),
                wrong_sign_fraction=avg("cross_zero_fraction"),
                foot_switches=np.mean([r["foot_switch_counts"] for r in days],axis=0).tolist(),
                contact_fraction=np.mean([r["foot_contact_fraction"] for r in days],axis=0).tolist(),
                episode_evidence=days)
            results.append(result)
            title=f"{model}, {v:+.1f} m/s"
            for axis in (axs[i,j],ap[i,j],aa[i,j],ar[i,j]):
                axis.set_title(title,fontsize=10)
            axs[i,j].plot(time,np.where(valid,local,np.nan),c="#355f81",alpha=.25)
            axs[i,j].axhline(v,color="#af6033",ls="--")
            ap[i,j].plot(time,np.where(valid,displacement[:,inds],np.nan),c="#456650",alpha=.25)
            chosen=inds[0]
            n=int(records[chosen]["steps"])
            aa[i,j].plot(time[:n],tape["actor_executed"][:n,chosen],linewidth=.65,alpha=.65)
            center=np.mean(np.asarray([r["weighted_reward_means"] for r in days]),axis=0)
            ar[i,j].bar(np.arange(len(center)),center,color=np.where(center>=0,"#3b6d51","#a76147"))
            ar[i,j].set_xticks(np.arange(len(center)))
            if i==2:
                ar[i,j].set_xticklabels([x.replace("tracking_","trk_").replace("dof_pos_","") for x in tape["reward_names"]],
                                       rotation=68,ha="right",fontsize=6)
            if j==0:
                axs[i,j].set_ylabel("Body x velocity (m/s)")
                ap[i,j].set_ylabel("Projected displacement (m)")
                aa[i,j].set_ylabel("Clipped action (seed 580001)")
                ar[i,j].set_ylabel("Mean weighted term")
    for ax in (*axs[-1],*ap[-1],*aa[-1]):
        ax.set_xlabel("Time (s)")
    for fig,name in ((fs,"velocity"),(ps,"position"),(acts,"action"),(reward,"reward_decomposition")):
        fig.savefig(charts/f"M2_{name}.png",dpi=120)
        plt.close(fig)
    dump(ROOT/"reports/M2_MOTION.json",dict(statistics="motion after the first 2 s, valid prefix only; displacement from reset",
                 feet_order="official floor-found sensor collection, FR FL RR RL",conditions=results))


if __name__=="__main__":
    audit()
