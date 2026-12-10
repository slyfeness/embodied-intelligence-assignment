"""Summarize the sealed diagnostic rollouts and matched formal transitions."""
from collections import Counter, defaultdict
from pathlib import Path
import math
from statistics import mean

import numpy as np

from final_analysis.audit import DATA, OUT, STAT, SEEDS, METHODS, table, read, digest, save, key, band, model_folder

def qualify(row, packet, diag):
    if row["stop"]=="NUMERICAL":
        return "NUMERICAL"
    if row["stop"]=="FALL":
        return "FALL"
    if row["success"]=="True":
        return "TRACKED"
    core=packet[diag["warmup_controls"]:]
    if not len(core):
        return "NOT_ENOUGH_VALID_STEPS"
    v=core[:,0]; yaw=core[:,2]; pose=np.rad2deg(core[:,3:5])
    target=float(row["vx"]); sign=np.sign(target)
    if np.mean(np.max(np.abs(pose),axis=1)>diag["unstable_deg"])>=diag["unstable_fraction"]:
        return "UNSTABLE_SURVIVAL"
    if np.mean(sign*v) < -diag["wrong_way_m_s"]:
        return "WRONG_DIRECTION"
    if np.mean(np.hypot(v,core[:,1]))<diag["min_active_speed_m_s"]:
        return "LONGITUDINAL_STILL_TURNING" if np.mean(np.abs(yaw))>=diag["min_active_yaw_rad_s"] else "OVERALL_STILL"
    if np.mean(np.abs(v))<diag["min_active_speed_m_s"]:
        return "LONGITUDINAL_STILL_LATERAL_MOTION"
    if np.mean(sign*v)<abs(target)-.3:
        return "MOVING_UNDERSPEED"
    return "MOVING_OTHER_TRACKING_ERROR"

def behavior(protocol):
    result=[]
    diag=protocol["diagnostic"]
    for method in protocol["methods"]:
        for seed in protocol["training_seeds"]:
            d=OUT/"raw"/f"{method}_{seed}"
            rc=read(d/"receipt.json")
            for f,k in (("steps.npz","steps_sha256"),("episodes.csv","episode_sha256")):
                assert digest(d/f)==rc[k], (d,f)
            ref=model_folder(method,seed)
            assert digest(ref/"expanded.csv")==rc["formal_csv_sha256"]
            formal={key(x):x for x in table(ref/"expanded.csv")}
            with np.load(d/"steps.npz") as raw:
                packet,contacts,action,pos,valid=(raw[k] for k in ("packet","contacts","action","qpos","valid"))
                for i,r in enumerate(table(d/"episodes.csv")):
                    old=formal[key(r)]
                    mask=valid[:,i]
                    n=int(r["steps"])
                    assert mask.sum()==n and np.all(mask[:n]) and not np.any(mask[n:])
                    p=packet[mask,i]; a=action[mask,i]; q=pos[mask,i]; c=contacts[mask,i]
                    first=min(n,diag["warmup_controls"])
                    stable=p[first:]
                    q0=raw["initial_qpos"][i,:2]
                    travel=float(np.linalg.norm(np.diff(q[:,:2],axis=0,prepend=q0[None,:]),axis=1).sum()) if n else None
                    _avg=lambda x:float(np.mean(x)) if len(x) else None
                    result.append(dict(method=method,seed=seed,vx=r["vx"],yaw=r["yaw"],initialization=r["seed"],diagnostic_row=i,
                        branch=qualify(r,p,diag),diagnostic_stop=r["stop"],formal_stop=old["stop"],diagnostic_success=r["success"],
                        formal_success=old["success"],valid_steps=n,formal_steps=old["steps"],diagnostic_v_rmse=r["rmse_v"],formal_v_rmse=old["rmse_v"],
                        diagnostic_yaw_rmse=r["rmse_yaw"],formal_yaw_rmse=old["rmse_yaw"],
                        post_2s_mean_body_vx=_avg(stable[:,0]),valid_mean_body_vx=_avg(p[:,0]),post_2s_mean_abs_body_vx=_avg(np.abs(stable[:,0])),
                        post_2s_mean_abs_body_yaw=_avg(np.abs(stable[:,2])),
                        signed_along_body_travel_m=float(.02*p[:,0].sum()) if n else None,world_xy_path_length_m=travel,
                        world_xy_chord_m=float(np.linalg.norm(q[-1,:2]-q0)) if n else None,
                        roll_rms_deg=r["roll_rmse_deg"],pitch_rms_deg=r["pitch_rmse_deg"],foot_changes_after_2s=int(np.count_nonzero(np.diff(c[first:],axis=0))),
                        action_change_per_valid_step=float(p[:,7].mean()) if n else None,
                        joint_action_span=float(np.ptp(a,axis=0).mean()) if n else None,
                        source=str(d/"steps.npz")))
    assert len(result)==432
    save("DIAGNOSTIC_BY_EPISODE",result)
    groups=defaultdict(list)
    for r in result:
        groups[r["method"],r["vx"]].append(r)
    out=[]
    for (m,v),rows in groups.items():
        c=Counter(x["branch"] for x in rows)
        out.append(dict(method=m,vx=v,n=len(rows),**dict(c),
                 post_2s_mean_body_vx=mean([r["post_2s_mean_body_vx"] for r in rows if r["post_2s_mean_body_vx"] is not None]) if any(r["post_2s_mean_body_vx"] is not None for r in rows) else None,
                 median_body_displacement=float(np.median([r["signed_along_body_travel_m"] for r in rows if r["signed_along_body_travel_m"] is not None])),
                 median_contact_changes=float(np.median([r["foot_changes_after_2s"] for r in rows])),
                 formal_outcome_matches=sum((r["formal_stop"],r["formal_success"])==(r["diagnostic_stop"],r["diagnostic_success"]) for r in rows)))
    save("DIAGNOSTIC_BY_SPEED",out)

def trajectory_regions(protocol):
    raw=table(STAT/"MATCHED_FINAL.csv")
    cells=defaultdict(list); region=defaultdict(list); speed=defaultdict(list); trans=defaultdict(Counter)
    for r in raw:
        vx=float(r["vx"]); yaw=float(r["yaw"]); seed=int(r["seed"]); method=r["method"]
        cells[method,vx,yaw].append(r)
        region[method,seed,r["region"]].append(r)
        speed[method,seed,vx].append(r)
        trans[method,r["region"]][r["baseline"],r["course"]]+=1
    def agg(rows):
        return dict(episodes=len(rows),delta_success=mean(int(r["change"]) for r in rows),
           delta_fall=mean(int(r["delta_fall"]) for r in rows),
           delta_v_rmse=mean(float(r["delta_rmse_v"]) for r in rows),
           delta_yaw_rmse=mean(float(r["delta_rmse_yaw"]) for r in rows),
           fall_to_survival_failure=sum((r["baseline"],r["course"])==("FALL","TRACKING_FAILURE") for r in rows),
           fall_to_success=sum((r["baseline"],r["course"])==("FALL","SUCCESS") for r in rows))
    cs=[]
    cut=protocol["strata"]["near_hold_per_cell_success_delta"]
    for (m,v,w),rows in cells.items():
        a=agg(rows)
        delta=a["delta_success"]
        label="better" if delta>cut+1e-12 else "worse" if delta<-cut-1e-12 else "near_hold"
        cs.append(dict(method=m,vx=v,yaw=w,paired_success_band=label,**a))
    save("MATCHED_CELLS",cs)
    for title,groups in (("REGION_CONTRIBUTIONS",region),("SPEED_CONTRIBUTIONS",speed)):
        tracks=defaultdict(dict)
        for (m,s,k),rows in groups.items():
            a=agg(rows)
            a["success_contribution"]=sum(int(r["change"]) for r in rows)/1440
            tracks[m,k][s]=a
        result=[]
        for (m,k),by in tracks.items():
            row=dict(method=m,level=k,episodes_per_seed=by[101]["episodes"])
            row.update({f"{met}_{part}":val for met in by[101] if met!="episodes"
                        for part,val in band([by[s][met] for s in SEEDS]).items()})
            result.append(row)
        save(title,result)
    save("REGION_TRANSITIONS",[dict(method=m,region=r,baseline=a,course=b,count=n)
        for (m,r),counts in trans.items() for (a,b),n in sorted(counts.items())])

def exposure_records():
    raw=table(STAT/"ACTUAL_EXPOSURE.csv")
    all_steps=defaultdict(list)
    for r in raw:
        all_steps[r["method"],int(r["seed"]),int(r["step"])].append(r)
    result=[]; first={}
    for (method,seed,step),rows in sorted(all_steps.items()):
        common=dict(method=method,seed=seed,step=step,phase=rows[0]["phase"])
        n=sum(int(r["actual_exposure"]) for r in rows)
        assert n==step
        for x in rows:
            i,j=int(x["i"]),int(x["j"])
            if float(x["weight"])>0:
                first.setdefault((method,seed,i,j),step)
        groups={
         "all": rows,"inside_initial":[x for x in rows if 4<=int(x["i"])<8 and 4<=int(x["j"])<8],
         "outside_initial":[x for x in rows if not (4<=int(x["i"])<8 and 4<=int(x["j"])<8)],
         "fast_forward":[x for x in rows if int(x["i"])>=9],
         "fast_backward":[x for x in rows if int(x["i"])<=2],
         "high_joint":[x for x in rows if (int(x["i"])>=9 or int(x["i"])<=2) and (int(x["j"])>=9 or int(x["j"])<=2)]}
        for label,sub in groups.items():
            actual=sum(int(x["actual_exposure"]) for x in sub)
            result.append(dict(**common,region=label,actual_steps=actual,fraction=actual/n,
                cells=len(sub),positive_cells=sum(float(x["weight"])>0 for x in sub),
                saturated_cells=sum(float(x["weight"])>=1-1e-9 for x in sub)))
    save("EXPOSURE_REGIONS",result)
    openings=[]
    for m in METHODS[1:]:
        for s in SEEDS:
            for i in range(12):
                for j in range(12):
                    openings.append(dict(method=m,seed=s,i=i,j=j,first_positive_snapshot=first.get((m,s,i,j))))
    save("FIRST_POSITIVE_SNAPSHOT",openings)

def recovery_examples():
    result=[]
    for method in METHODS:
        for seed in SEEDS:
            d=model_folder(method,seed)
            source=d/"push_episode.npz"
            with np.load(source) as tr:
                r=table(d/"push.csv")[int(tr["case_index"])]
                assert int(tr["seed"])==int(r["seed"])
                local,rpy=tr["local"],tr["rpy"]
                assert len(local)==int(r["steps"])
                a=258; b=min(len(local),a+100)
                v=np.hypot(local[:,0]-float(r["vx"]),local[:,1])<.2
                pose=np.abs(np.rad2deg(rpy[:,:2])).max(axis=1)<15
                good=(v & pose)[a:b]
                start=next((i for i in range(max(0,len(good)-24)) if np.all(good[i:i+25])),None)
                assert (start is not None)==(r["window"]=="True")
                result.append(dict(method=method,seed=seed,condition=f"{r['vx']} / {r['yaw']} / {r['direction']}",
                   example_init_seed=r["seed"],recovery_start_s=None if start is None else .02*start,
                   recovery_window_confirmed_s=None if start is None else .02*(start+25),complete_replay=r["survived"],file=str(source)))
    save("RECOVERY_TIME_RECORDED_CASES",result)

if __name__=="__main__":
    protocol=read(OUT/"protocol.json")
    behavior(protocol)
    trajectory_regions(protocol)
    exposure_records()
    recovery_examples()
