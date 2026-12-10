"""Count complete fixed-horizon outcomes and compare independent matched training seeds."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics as st

import numpy as np

from brax_diagnostics.plan import write_json
from paper_course.evaluate import ROOT, cases
from paper_course.nominal_assay import sha

DATA=ROOT/"data"
REPORT=ROOT/"reports"
CONFIG=ROOT/"configs"/"frozen.json"
SEEDS=(101,202,303)
METHODS=("BASE","A","B","G","G-R")
SCENARIOS=("expanded","fundamental","slope","push","push_control","noise0","noise1","noise2")
METRICS=("success","survival","fall","numerical","rmse_v","rmse_yaw","roll","pitch","action_step","action_total")
DIFFS=(("B","A"),("G","A"),("B","BASE"),("G","BASE"),("G","B"),("G-R","G"))


def tab(path):
    with path.open() as fd:
        return list(csv.DictReader(fd))


def csv_write(path,rows):
    assert rows,path
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as fd:
        w=csv.DictWriter(fd,keys,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def avg(rows,key):
    obs=[float(r[key]) for r in rows if r[key]]
    return st.mean(obs) if obs else None


def checked_rows(folder,sc,config):
    spec=cases(config,sc)
    receipt=json.loads((folder/"receipt.json").read_text())
    path=folder/f"{sc}.csv"
    assert receipt["results"][sc]["csv_sha256"]==sha(path),(folder,sc)
    rows=tab(path)
    assert len(rows)==len(spec)
    for got,case in zip(rows,spec,strict=True):
        assert (int(got["seed"]),float(got["vx"]),float(got["yaw"]))==(case["seed"],case["vx"],case["yaw"])
        assert 0<=int(got["steps"])<=1000
        if got["success"]=="True":
            assert got["stop"]=="HORIZON" and float(got["rmse_v"])<=.3 and float(got["rmse_yaw"])<=.35
    return rows


def summarize(rows,sc):
    n=len(rows)
    s=sum(r["success"]=="True" for r in rows)
    return dict(episodes=n,success_count=s, success=s/n, survival=sum(r["stop"]=="HORIZON" for r in rows)/n,
                fall=sum(r["stop"]=="FALL" for r in rows)/n,numerical=sum(r["stop"]=="NUMERICAL" for r in rows)/n,
                rmse_v=avg(rows,"rmse_v"),rmse_yaw=avg(rows,"rmse_yaw"),roll=avg(rows,"roll_rmse_deg"),
                pitch=avg(rows,"pitch_rmse_deg"),action_step=avg(rows,"action_change_per_step"),action_total=avg(rows,"action_change"))


def bins(rows,config):
    groups=defaultdict(list)
    for row in rows:
        groups[(int(row["vx_bin"]),int(row["yaw_bin"]))].append(row)
    n=int(round((config["target_high"]-config["target_low"])/config["bin_width"]))
    assert len(groups)==n*n
    out=[]
    for (i,j),cell in sorted(groups.items()):
        r=summarize(cell,"expanded")
        assert len(cell)==config["eval_primary_episodes_per_cell"]
        out.append(dict(i=i,j=j,vx=float(cell[0]["vx"]),yaw=float(cell[0]["yaw"]),
                        active=r["success"]>=config["primary_cell_success_fraction"],**r))
    return out


def regular_area(bins_rows,config):
    return sum(row["active"] for row in bins_rows)*config["bin_width"]**2


def matched_push(push,control):
    index={x["pair"]:x for x in control}
    paired=[]
    assert len(index)==len(push)==len(control)
    for row in push:
        c=index[row["pair"]]
        assert (c["seed"],c["vx"],c["yaw"])==(row["seed"],row["vx"],row["yaw"])
        paired.append((row,c))
    clear=[(r,c) for r,c in paired if c["success"]=="True"]
    return dict(no_push_tracking=sum(c["success"]=="True" for r,c in paired)/len(paired),
                push_survives=sum(r["stop"]=="HORIZON" for r,c in paired)/len(paired),
                recovered=sum(r["recovery_survived"]=="True" for r,c in paired)/len(paired),
                push_loss_after_control_success=sum(r["success"]!="True" for r,c in clear)/len(clear) if clear else None,
                push_control_success_count=len(clear),post_push_rmse_v=avg(push,"post_push_rmse_v"),
                post_push_rmse_yaw=avg(push,"post_push_rmse_yaw"))


def boundary(config):
    result=[]
    matrices=[]
    for seed in SEEDS:
        parent=DATA/f"boundary_{seed}"
        primary=checked_rows(parent,"expanded",config)
        fundamental=checked_rows(parent,"fundamental",config)
        bd=bins(primary,config)
        matrices.extend(dict(method="BASE",seed=seed,phase=100,**r) for r in bd)
        result.append(dict(seed=seed,area=regular_area(bd,config),fundamental_success=sum(r["success"]=="True" for r in fundamental),
                           **summarize(primary,"expanded")))
    csv_write(REPORT/"BOUNDARY.csv",result)
    csv_write(REPORT/"BOUNDARY_CELLS.csv",matrices)


def seed_level_summary(records):
    grouped=defaultdict(list)
    for r in records:
        grouped[r["method"],r["phase"],r["scenario"]].append(r)
    at=defaultdict(dict)
    out=[]
    for (method,phase,scene),group in grouped.items():
        assert sorted(r["seed"] for r in group)==list(SEEDS)
        columns=[k for k in group[0] if k not in ("method","phase","scenario","seed","episodes","success_count","push_control_success_count")]
        for k in columns:
            values=[r[k] for r in group]
            mean,sd=(None,None) if any(v is None for v in values) else (st.mean(values),st.stdev(values))
            out.append(dict(method=method,phase=phase,scenario=scene,metric=k,
                seed101=values[0],seed202=values[1],seed303=values[2],mean=mean,sample_sd=sd))
            if phase==100 and mean is not None:
                at[scene,k][method]=values
    pairs=[]
    for (scene,k),methods in at.items():
        for a,b in DIFFS:
            if a not in methods or b not in methods:
                continue
            vals=[u-v for u,v in zip(methods[a],methods[b],strict=True)]
            m,sd=st.mean(vals),st.stdev(vals)
            h=4.302652729911275*sd/math.sqrt(3)
            pairs.append(dict(comparison=f"{a} vs {b}",scenario=scene,metric=k,
                              seed101=vals[0],seed202=vals[1],seed303=vals[2],
                              mean=m,sample_sd=sd,ci95_lo=m-h,ci95_hi=m+h))
    csv_write(REPORT/"GROUP_STATS.csv",out)
    csv_write(REPORT/"PAIRED_DIFFS.csv",pairs)


def main(boundary_only):
    config=json.loads(CONFIG.read_text())
    REPORT.mkdir(exist_ok=True)
    boundary(config)
    if boundary_only:
        return
    ledger=[]; maps=[]; thresholds=[]; exposure=[]; costs=[]; loaded=[]
    for method in METHODS:
        for seed in SEEDS:
            for phase in ((100,) if method=="BASE" else config["phases"]):
                folder=DATA/(f"reference_extras_{seed}" if method=="BASE" else f"assays/{method}_{seed}_p{phase}")
                identity=dict(method=method,seed=seed,phase=phase)
                loaded_scenes={}
                for scene in (SCENARIOS if phase==100 else ("expanded","fundamental")):
                    rows=checked_rows(folder,scene,config)
                    row=dict(**identity,scenario=scene,**summarize(rows,scene))
                    loaded_scenes[scene]=rows
                    if scene=="expanded":
                        m=bins(rows,config)
                        maps.extend(dict(**identity,**cell) for cell in m)
                        row["area"]=regular_area(m,config)
                        for t in config["area_thresholds"]:
                            covered=sum(c["rmse_v"]+c["rmse_yaw"]<t for c in m)
                            thresholds.append(dict(**identity,threshold=t,area=covered*config["bin_width"]**2))
                    elif scene=="push":
                        control=checked_rows(folder,"push_control",config)
                        row.update(matched_push(rows,control))
                    ledger.append(row)
                if phase==100:
                    exp=DATA/"exports"/f"{method}_{seed}"/"verification.json"
                    proof=json.loads(exp.read_text())
                    assert proof["export_sha256"]==sha(exp.parent/"actor.jit")
                    loaded.append(dict(**identity,**proof))
            if method=="BASE":
                continue
            base=DATA/"formal"/f"{method}_{seed}"
            native=json.loads((base/"TRAINING_COMPLETE.json").read_text())
            init=json.loads((base/"INITIAL_NETWORK.json").read_text())
            assert native["actual_environment_steps"]==206438400
            costs.append(dict(method=method,seed=seed,environment_steps=native["actual_environment_steps"],
                              elapsed_seconds=native["elapsed_seconds"],gpu_hours=4*native["elapsed_seconds"]/3600,
                              initial_network_sha256=init["tree_sha256"]))
            phases={int(step):int(phase) for phase,step in zip(config["phases"],(50135040,100106240,150077440,206438400),strict=True)}
            for p in sorted((base/"course").glob("*.npz")):
                step=int(p.stem.split("_")[1])
                with np.load(p) as a:
                    w=a["weights"]
                    show=(w.reshape(2,-1)[0,:,None]*w.reshape(2,-1)[1,None,:]).ravel() if method=="B" else w
                    assert np.sum(a["exposure"])==step
                    for cell,(weight,envsteps) in enumerate(zip(show,a["exposure"],strict=True)):
                        exposure.append(dict(method=method,seed=seed,step=step,phase=phases.get(step),i=cell//12,j=cell%12,
                                             weight=float(weight),actual_exposure=int(envsteps)))
    for m in METHODS[1:]:
        for seed in SEEDS:
            subset=sorted((r for r in ledger if r["method"]==m and r["seed"]==seed and r["scenario"]=="expanded"),key=lambda r:r["phase"])
            assert len(subset)==4
            rates=[r["success"] for r in subset]
            areas=[r["area"] for r in subset]
            ledger.append(dict(method=m,seed=seed,phase=100,scenario="learning_auc",episodes=None,success_count=None,
                               success=float(np.trapezoid(rates,dx=25)/75),area=float(np.trapezoid(areas,dx=25)/75)))
    for seed in SEEDS:
        assert len({c["initial_network_sha256"] for c in costs if c["seed"]==seed})==1
    csv_write(REPORT/"SCENARIO_BY_SEED.csv",ledger)
    csv_write(REPORT/"COMMAND_CELLS.csv",maps)
    csv_write(REPORT/"AREA_THRESHOLDS.csv",thresholds)
    csv_write(REPORT/"ACTUAL_EXPOSURE.csv",exposure)
    csv_write(REPORT/"TRAINING_COST.csv",costs)
    csv_write(REPORT/"EXPORT_VALIDATION.csv",loaded)
    seed_level_summary(ledger)
    assert len(loaded)==15
    write_json(REPORT/"VALIDATION.json",dict(formal_models=len(costs),formal_checkpoints=len(costs)*4,
               formal_simulator_steps=sum(c["environment_steps"] for c in costs),reference_models=3,
               evaluated_episodes=sum(r["episodes"] or 0 for r in ledger),
               complete_export_replays=sum(r["complete_replay"] for r in loaded),
               export_receipts=len(loaded),frozen_sha256=sha(CONFIG)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--boundary-only",action="store_true")
    main(p.parse_args().boundary_only)
