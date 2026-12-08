"""Case-paired summaries and intervals across independent training seeds."""
import argparse
import csv
import math
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from go1study.project import ROOT, digest, load_json, write_json


def load_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def dump(path,rows):
    with path.open("w",newline="") as file:
        out=csv.DictWriter(file,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def count(rows,key):
    return sum(row[key]=="True" for row in rows)


def angle(rows,key):
    observed=[float(row[key]) for row in rows if row[key] not in ("",None)]
    return mean(observed) if observed else None


def metrics(rows,control=None):
    n=len(rows)
    values={
        "episodes":n,"survival":count(rows,"survived")/n,"task_success":count(rows,"task_success")/n,
        "tracking_score":angle(rows,"tracking_reward_full_horizon"),"rmse":angle(rows,"fixed_horizon_rmse"),
        "mean_forward_speed":angle(rows,"mean_forward_speed"),
        "roll_rms":angle(rows,"roll_rms_deg"),"pitch_rms":angle(rows,"pitch_rms_deg"),
        "action_delta":angle(rows,"mean_action_delta"),"action_delta_sum":angle(rows,"action_delta_sum"),
        "peak_force_N":angle(rows,"force_peak_n"),"mean_abs_impulse_y_Ns":mean(abs(float(r["impulse_y_ns"])) for r in rows),
        "scheduled":sum(r["scheduled_push"]=="True" for r in rows), "before_push_failures":count(rows,"failed_before_push"),
        "pre_stable":None, "pre_stable_n":None,"prestable_not_recovered":None,"unstable_recovered":None,
        "recovery":None,"recovery_and_survival":None,"conditional_recovery":None,
        "virtual_stable":None,"control_virtual_stable":None,"control_task_success":None,
        "paired_virtual_drop":None,"paired_task_drop":None,"paired_rmse_increase":None,
        "baseline_virtual_ok_then_fail":None,"baseline_virtual_fail_then_ok":None,
    }
    if rows[0]["pre_push_stable"]!="":
        subset=[r for r in rows if r["pre_push_stable"]=="True"]
        values.update(pre_stable=len(subset)/n,pre_stable_n=len(subset))
        if not values["scheduled"]:
            values["virtual_stable"]=count(rows,"virtual_stable")/n
        else:
            assert values["scheduled"]==n and control is not None
            parallel=[control[row["pair_id"]] for row in rows]
            recovered=count(rows,"recovered")
            values.update(recovery=recovered/n,recovery_and_survival=count(rows,"recovered_and_survived")/n,
                          conditional_recovery=count(subset,"recovered")/len(subset) if subset else None,
                          prestable_not_recovered=len(subset)-count(subset,"recovered"),
                          unstable_recovered=recovered-count(subset,"recovered"),
                          control_virtual_stable=count(parallel,"virtual_stable")/n,
                          control_task_success=count(parallel,"task_success")/n,
                          paired_virtual_drop=(count(parallel,"virtual_stable")-recovered)/n,
                          paired_task_drop=(count(parallel,"task_success")-count(rows,"task_success"))/n,
                          paired_rmse_increase=values["rmse"]-angle(parallel,"fixed_horizon_rmse"),
                          baseline_virtual_ok_then_fail=sum(a["virtual_stable"]=="True" and b["recovered"]!="True"
                                                            for a,b in zip(parallel,rows)),
                          baseline_virtual_fail_then_ok=sum(a["virtual_stable"]!="True" and b["recovered"]=="True"
                                                            for a,b in zip(parallel,rows)))
    return values


def interval(values):
    middle=mean(values)
    n=len(values)
    sd=stdev(values) if n>1 else None
    half=float(t.ppf(.975,n-1)*sd/math.sqrt(n)) if sd is not None else None
    return {"n_seeds":n,"mean":middle,"sd":sd,"ci_low":None if half is None else middle-half,
            "ci_high":None if half is None else middle+half,"seed_scores":values}


def summarize(phase,groups,seeds,scenarios):
    results=ROOT/"results"/phase
    path=ROOT/"configs/eval_manifest_v2.json"
    manifest=load_json(path)
    signature=digest(path)
    per_seed=[]
    models=[]
    for group in groups:
        for seed in seeds:
            model_cells=[]
            for scene in scenarios:
                target=results/f"{group}_{seed}_{scene}"
                info=load_json(target.with_suffix(".json"))
                assert info["manifest_sha256"]==signature and info["group"]==group and info["seed"]==seed
                source=ROOT.parent/"logs/train" if phase=="v1" else ROOT/"logs/push"
                assert info["checkpoint_sha256"]==load_json(source/group/str(seed)/"receipt.json")["checkpoint_sha256"]
                if phase=="push" and scene=="rough":
                    protocol=load_json(ROOT/"results/rough_protocol.json")
                    assert protocol["validated"] and protocol["formal_physics_sha256"]==digest(ROOT/"configs/eval_physics.json")
                    if protocol.get("device")=="cpu":
                        assert (info["backend"],info["device"],info["rough_solver_iterations"],info["physics_sha256"])==(
                            protocol["backend"],protocol["device"],protocol["iterations"][0],protocol["formal_physics_sha256"]
                        )
                rows=load_csv(target.with_suffix(".csv"))
                cases=manifest[scene]["cases"]
                assert len(rows)==len(cases)==info["rows"]
                cell=defaultdict(list)
                for row,case in zip(rows,cases):
                    assert int(row["episode"])==case["episode"] and float(row["vx"])==case["command"][0]
                    assert float(row["push_amplitude_a"])==case["a"]
                    cell[int(row["speed_bin"]),case["a"]].append(row)
                for (band,amp),batch in sorted(cell.items()):
                    control=None if scene!="flat" else {r["pair_id"]:r for r in cell[band,0]}
                    result={"group":group,"seed":seed,"scene":scene,"speed_bin":band,"a":amp,
                            **metrics(batch,control)}
                    per_seed.append(result)
                    model_cells.append(result)
            normal=[r for r in model_cells if r["scene"]=="flat" and r["a"]==0]
            recovery=[r for r in model_cells if r["scene"]=="flat" and r["a"]>0]
            band_auc=[]
            band_recovery=[]
            by_scene={}
            for band in range(3):
                values=sorted((r["a"],r["recovery"]) for r in recovery if r["speed_bin"]==band)
                axis,ys=zip(*values)
                band_auc.append(float(np.trapezoid(ys,axis)/(axis[-1]-axis[0])))
                band_recovery.append(mean(ys))
            for scene in scenarios[1:]:
                subset=[r for r in model_cells if r["scene"]==scene]
                by_scene[f"{scene}_task"]=mean(r["task_success"] for r in subset)
                by_scene[f"{scene}_rmse"]=mean(r["rmse"] for r in subset)
                by_scene[f"{scene}_survival"]=mean(r["survival"] for r in subset)
            models.append({"group":group,"seed":seed,"normal_task":mean(r["task_success"] for r in normal),
                           "normal_survival":mean(r["survival"] for r in normal),
                           "normal_rmse":mean(r["rmse"] for r in normal),
                           "normal_roll":mean(r["roll_rms"] for r in normal),
                           "normal_pitch":mean(r["pitch_rms"] for r in normal),
                           "stationary":max(abs(r["mean_forward_speed"])/v for r,v in zip(normal,(.4,.8,1.2)))<.25,
                           "recovery":mean(r["recovery"] for r in recovery),
                           "recovery_and_survival":mean(r["recovery_and_survival"] for r in recovery),
                           "recovery_auc":mean(band_auc),"worst_band_recovery":min(band_recovery),
                           "paired_virtual_drop":mean(r["paired_virtual_drop"] for r in recovery),
                           "paired_task_drop":mean(r["paired_task_drop"] for r in recovery),
                           "paired_rmse_increase":mean(r["paired_rmse_increase"] for r in recovery),
                           "push_rmse":mean(r["rmse"] for r in recovery),
                           "push_roll":mean(r["roll_rms"] for r in recovery),"push_pitch":mean(r["pitch_rms"] for r in recovery),
                           "push_action_delta":mean(r["action_delta"] for r in recovery),**by_scene})
    dump(results/"cells.csv",per_seed)
    dump(results/"model_metrics.csv",models)
    group_rows=[]
    paired=[]
    display=[k for k in models[0] if k not in ("group","seed","stationary")]
    for group in groups:
        for metric in display:
            group_rows.append({"group":group,"metric":metric,**interval([r[metric] for r in models if r["group"]==group])})
    for group in ("B0","B1","B3"):
        target={r["seed"]:r for r in models if r["group"]=="B2"}
        control={r["seed"]:r for r in models if r["group"]==group}
        for metric in display:
            paired.append({"comparison":"B2-"+group,"metric":metric,
                           **interval([target[s][metric]-control[s][metric] for s in seeds])})
    dump(results/"summary.csv",group_rows)
    dump(results/"paired_differences.csv",paired)
    case_summary=[]
    metrics_cells=("survival","task_success","recovery","conditional_recovery","recovery_and_survival","virtual_stable",
                   "pre_stable","rmse","roll_rms","pitch_rms","action_delta","paired_virtual_drop","paired_task_drop")
    ids=sorted({(r["group"],r["scene"],r["speed_bin"],r["a"]) for r in per_seed})
    for group,scene,band,a in ids:
        cell=[r for r in per_seed if (r["group"],r["scene"],r["speed_bin"],r["a"])==(group,scene,band,a)]
        for metric in metrics_cells:
            values=[r[metric] for r in cell if r[metric] is not None]
            if values:
                case_summary.append({"group":group,"scene":scene,"speed_bin":band,"a":a,"metric":metric,**interval(values)})
    dump(results/"condition_summary.csv",case_summary)
    receipt={"models":len(models),"episodes":sum(r["episodes"] for r in per_seed),
             "stationary":[f"{r['group']}/{r['seed']}" for r in models if r["stationary"]],
             "scope":phase,"manifest_sha256":signature}
    write_json(results/"coverage.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("v1","push"))
    a=p.parse_args()
    stages=load_json(ROOT/"configs/v2.json")
    summarize(a.phase,("B0","B1","B2","B3"),(101,202,303) if a.phase=="v1" else stages["formal_seeds"],
              ("flat",) if a.phase=="v1" else ("flat","rough","ood"))
