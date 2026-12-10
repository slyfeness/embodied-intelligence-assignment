"""Independently audit the sealed Go1 episodes and recompute the reported statistics."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path("paper_course")
DATA = ROOT / "data"
OLD = ROOT / "reports"
OUT = Path("final_analysis")
STAT = OUT / "stats"
METHODS = ("BASE","A","B","G","G-R")
SEEDS = (101,202,303)
PHASES = (25,50,75,100)
SCENES = ("expanded","fundamental","slope","push","push_control","noise0","noise1","noise2")
CHECKS = (("B","A"),("G","A"),("B","BASE"),("G","BASE"),("G","B"),("G-R","G"))
NUMBERS = {"rmse_v":"rmse_v","rmse_yaw":"rmse_yaw","roll":"roll_rmse_deg","pitch":"pitch_rmse_deg",
           "action_step":"action_change_per_step","action_total":"action_change"}
GROUP_COLS = ("SUCCESS","TRACKING_FAILURE","FALL","NUMERICAL")
T95 = 4.302652729911275

def table(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))

def read(path):
    return json.loads(Path(path).read_text())

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(name, rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    assert columns, name
    with (STAT / f"{name}.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,columns,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")

def flag(value):
    assert value in ("True","False"), value
    return value == "True"

def avg(rows,k):
    values=[float(r[k]) for r in rows if r[k] not in ("",None)]
    return mean(values) if values else None

def summarize(rows):
    count=Counter(r["category"] for r in rows)
    n=len(rows)
    return dict(episodes=n,success_count=count["SUCCESS"],success=count["SUCCESS"]/n,
                survival=(count["SUCCESS"]+count["TRACKING_FAILURE"])/n,
                **{key:count[val]/n for key,val in (("tracking_failure","TRACKING_FAILURE"),("fall","FALL"),("numerical","NUMERICAL"))},
                **{key:avg(rows,val) for key,val in NUMBERS.items()})

def key(row):
    return (float(row["vx"]), float(row["yaw"]), int(row["seed"]))

def model_folder(method,seed,phase=100):
    return DATA/(f"reference_extras_{seed}" if method=="BASE" else f"assays/{method}_{seed}_p{phase}")

def check_expected(scene,cfg,first_plan):
    origin=cfg["eval_seed_first"]
    if scene == "fundamental":
        return [(float(c["vx"]),float(c["yaw"]),c["seed"]) for c in first_plan]
    if scene == "expanded":
        low=cfg["target_low"]; width=cfg["bin_width"]
        centers=[low+width*(j+.5) for j in range(round((cfg["target_high"]-low)/width))]
        return [(x,y,origin+k) for x in centers for y in centers for k in range(cfg["eval_primary_episodes_per_cell"])]
    fixed=((.8,0),(-.8,0),(.8,.6),(-.8,-.6))
    repeats=2 if scene.startswith("push") else 1
    return [(x,y,origin+100+k) for x,y in fixed for _ in range(repeats) for k in range(cfg["eval_extra_episodes_per_case"])]

def episodes(folder,scene,cfg,plan):
    path=folder/f"{scene}.csv"
    rc=read(folder/"receipt.json")["results"][scene]
    assert digest(path)==rc["csv_sha256"], path
    rows=table(path)
    assert [key(r) for r in rows]==check_expected(scene,cfg,plan), path
    for index,r in enumerate(rows):
        stop=r["stop"]; steps=int(r["steps"])
        ok=stop=="HORIZON" and float(r["rmse_v"])<=cfg["eval_options"]["joint_rmse_thresholds"][0] and float(r["rmse_yaw"])<=cfg["eval_options"]["joint_rmse_thresholds"][1]
        assert int(r["episode"])==index and 0<=steps<=1000 and stop in ("HORIZON","FALL","NUMERICAL"),(path,r)
        assert flag(r["success"])==ok and flag(r["survived"])==(stop=="HORIZON"),(path,r)
        assert stop!="HORIZON" or steps==1000,(path,r)
        if scene=="expanded":
            width=cfg["bin_width"]; low=cfg["target_low"]
            assert (int(r["vx_bin"]),int(r["yaw_bin"]))==tuple(int((x-low)/width) for x in key(r)[:2])
        r["category"]=("SUCCESS" if ok else "TRACKING_FAILURE") if stop=="HORIZON" else stop
    assert (len(rows),sum(r["category"]=="SUCCESS" for r in rows),sum(r["stop"]=="FALL" for r in rows),sum(r["stop"]=="NUMERICAL" for r in rows))==tuple(rc[k] for k in ("episodes","success","falls","numerical")),path
    return rows

def bar_cells(rows,cfg):
    buckets=defaultdict(list)
    for r in rows:
        buckets[int(r["vx_bin"]),int(r["yaw_bin"])].append(r)
    assert len(buckets)==144
    result=[]
    for (i,j),seq in sorted(buckets.items()):
        out=summarize(seq)
        coords=key(seq[0])[:2]
        assert len(seq)==10
        result.append(dict(i=i,j=j,vx=coords[0],yaw=coords[1],
                           active=out["success"]>=cfg["primary_cell_success_fraction"],**out))
    return result

def region(row):
    vx,yaw,_=key(row)
    return ("high_joint" if abs(vx)>=1.75 and abs(yaw)>=1.75 else
            "speed_only" if abs(vx)>=1.75 else "yaw_only" if abs(yaw)>=1.75 else "basic")

def subgroups(rows):
    masks=defaultdict(list)
    for r in rows:
        vx,yaw,_=key(r)
        masks["vx",f"{vx:+.2f}"].append(r)
        masks["direction","forward" if vx>0 else "backward"].append(r)
        masks["yaw","small" if abs(yaw)<=.75 else "medium" if abs(yaw)<=1.75 else "high"].append(r)
        masks["partition",region(r)].append(r)
        if abs(vx)>=1.75:
            masks["overlap","high_speed"].append(r)
        if abs(yaw)>=1.75:
            masks["overlap","high_yaw"].append(r)
    return masks

def band(values):
    m=mean(values); sd=stdev(values); h=T95*sd/math.sqrt(len(values))
    return dict(seed101=values[0],seed202=values[1],seed303=values[2],mean=m,sample_sd=sd,ci95_lo=m-h,ci95_hi=m+h)

def combine(rows,ids):
    group=defaultdict(dict)
    for r in rows:
        identity=tuple(r[k] for k in ids)
        assert r["seed"] not in group[identity], identity
        group[identity][r["seed"]]=r
    for identity,group in group.items():
        assert tuple(sorted(group))==SEEDS, identity
        for k in group[101]:
            if k in (*ids,"seed","episodes","success_count") or not all(isinstance(group[s][k],(float,int)) for s in SEEDS):
                continue
            yield dict(zip(ids,identity,strict=True),metric=k,**band([group[s][k] for s in SEEDS]))

def check_old(name, fresh, keys):
    path=OLD/(name+".csv")
    old=table(path)
    lookup={tuple(str(x[k]) for k in keys):x for x in fresh}
    assert len(old)==len(fresh)==len(lookup), (name,len(old),len(fresh))
    deltas=0
    for r in old:
        a=lookup[tuple(r[k] for k in keys)]
        for k in r:
            if k not in a or (r.get("scenario")=="learning_auc" and k=="survival" and not r[k]):
                continue
            x=a[k]
            if isinstance(x,(float,int)) and not isinstance(x,bool):
                match=bool(r[k]) and math.isclose(float(r[k]),x,rel_tol=1e-9,abs_tol=1e-10)
            else:
                match=(r[k]==("" if x is None else str(x)))
            if not match:
                if deltas<5:
                    print("SUMMARY_DELTA",name,k,r[k],x,flush=True)
                deltas+=1
    assert not deltas,(name,deltas)
    return len(old)

def main():
    cfg=read(ROOT/"configs/frozen.json")
    assert digest(ROOT/"configs/frozen.json")=="51b00dbe4325ab8e6b1e14daab70306b1814f5fce2192546ba3641456acc288e"
    plan=read("stage1/configs/formal_plan.json")["cases"]
    archives=table(OLD/"RAW_FILE_MANIFEST.csv")
    for x in archives:
        p=Path(x["path"])
        assert p.stat().st_size==int(x["size"]) and digest(p)==x["sha256"], p
    total=0
    summary=[]; cells=[]; strata=[]; thresholds=[]; exposures=[]; costs=[]; exports=[]; pairs=[]; final={}; push_rows=[]
    initial=[]
    for method in METHODS:
        for seed in SEEDS:
            if method=="BASE":
                weight=DATA/f"reference_weights/BASE_{seed}_p100.params"
                train={}
            else:
                base=DATA/f"formal/{method}_{seed}"
                train=read(base/"TRAINING_COMPLETE.json")
                init=read(base/"INITIAL_NETWORK.json")["tree_sha256"]
                assert train["protocol_sha256"]==digest(ROOT/"configs/frozen.json")
                assert train["actual_environment_steps"]==206438400
                verify=read(base/"runtime.json")
                assert len(verify["devices"])==4 and verify["domain_randomization"] is True
                costs.append(dict(method=method,seed=seed,environment_steps=train["actual_environment_steps"],
                                  elapsed_seconds=train["elapsed_seconds"],gpu_hours=train["elapsed_seconds"]*4/3600,initial_network_sha256=init))
                initial.append((seed,init))
                series={r["step"]:r for r in map(json.loads,(base/"course.jsonl").read_text().splitlines())}
                for p in sorted((base/"course").glob("step*.npz")):
                    step=int(p.stem.split("_")[1])
                    pct=dict(zip((50135040,100106240,150077440,206438400),PHASES)).get(step)
                    with np.load(p) as x:
                        w=x["weights"]; exp=x["exposure"]
                        if method=="B":
                            w=(w.reshape(2,12)[0,:,None]*w.reshape(2,12)[1,None,:]).ravel()
                        assert len(w)==len(exp)==144 and int(sum(exp))==step and all(0<=v<=1 for v in w)
                        assert int(np.count_nonzero(w))==series[step]["supported"]
                        exposures.extend(dict(method=method,seed=seed,step=step,phase=pct,i=i//12,j=i%12,
                                              weight=float(y),actual_exposure=int(n)) for i,(y,n) in enumerate(zip(w,exp,strict=True)))
            for phase in ((100,) if method=="BASE" else PHASES):
                folder=model_folder(method,seed,phase)
                idn=dict(method=method,seed=seed,phase=phase)
                if method!="BASE":
                    weight=base/f"checkpoints/p{phase}.params"
                    assert digest(weight)==train["checkpoints"][str(phase)]
                assert digest(weight)==read(folder/"receipt.json")["weight_sha256"]
                data={sc:episodes(folder,sc,cfg,plan) for sc in (SCENES if phase==100 else SCENES[:2])}
                total+=sum(map(len,data.values()))
                expanded=data["expanded"]
                m=bar_cells(expanded,cfg)
                cells.extend(dict(**idn,**c) for c in m)
                thresholds.extend(dict(**idn,threshold=x,area=.25*sum(r["rmse_v"]+r["rmse_yaw"]<x for r in m)) for x in cfg["area_thresholds"])
                for (cat,group),rows in subgroups(expanded).items():
                    strata.append(dict(**idn,stratum=cat,level=group,weight=len(rows)/len(expanded),**summarize(rows)))
                by_scenario={}
                for sc,rows in data.items():
                    r=dict(**idn,scenario=sc,**summarize(rows))
                    if sc=="expanded":
                        r["area"]=.25*sum(c["active"] for c in m)
                    summary.append(r)
                    by_scenario[sc]=r
                if phase==100:
                    final[method,seed]=expanded
                    path=DATA / "exports" / f"{method}_{seed}"
                    exp=read(path/"verification.json")
                    assert exp["native_sha256"]==digest(weight) and exp["export_sha256"]==digest(path/"actor.jit")
                    a=np.load(path/"comparison.npz")
                    claim=float(np.max(np.abs(a["native"]-a["exported"])))
                    assert claim<=exp["max_abs_error"]+1e-12<=exp["tolerance"] and exp["complete_replay"] and exp["controls_executed"]==1000 and len(a["rollout"])==1000
                    assert not np.any(a["rollout"][:,6]>0)
                    exports.append(dict(**idn,**exp,archived_batch_max_abs_error=claim))
                    p=data["push"]; c=data["push_control"]
                    assert [(key(r),r["direction"],r["pair"]) for r in p]==[(key(r),r["direction"],r["pair"]) for r in c]
                    assert all(float(r["actual_peak_n"])==float(r["actual_impulse_y_ns"])==0 for r in c)
                    peak=cfg["eval_options"]["push_peak_n"]; ticks=cfg["eval_options"]["push_ticks"]
                    pulses=[peak*math.sin(math.pi*(k+.5)/ticks) for k in range(ticks)]
                    for r in p:
                        n=max(0,min(ticks,int(r["steps"])-cfg["eval_options"]["push_start"]))
                        assert abs(float(r["actual_peak_n"])-max(pulses[:n],default=0))<.001, (idn,r)
                        assert abs(float(r["actual_impulse_y_ns"])-int(r["direction"])*.02*sum(pulses[:n]))<.0001
                        partner=c[int(r["episode"])]
                        push_rows.append(dict(**idn, pair=r["pair"],vx=r["vx"],yaw=r["yaw"],init_seed=r["seed"],direction=r["direction"],
                                              peak_n=r["actual_peak_n"], impulse_ns=r["actual_impulse_y_ns"],force_controls=n,duration_s=.02*n,
                                              push_stop=r["stop"],control_stop=partner["stop"],push_success=r["success"],control_success=partner["success"],
                                              recovered=r["recovery_survived"]))
                    selected=[r for r,q in zip(p,c,strict=True) if flag(q["success"])]
                    by_scenario["push"].update(no_push_tracking=by_scenario["push_control"]["success"],
                        push_survives=by_scenario["push"]["survival"],recovered=sum(flag(r["recovery_survived"]) for r in p)/len(p),
                        push_loss_after_control_success=sum(not flag(r["success"]) for r in selected)/len(selected) if selected else None,
                        push_control_success_count=len(selected),post_push_rmse_v=avg(p,"post_push_rmse_v"),post_push_rmse_yaw=avg(p,"post_push_rmse_yaw"))
    for seed in SEEDS:
        assert len({h for s,h in initial if s==seed})==1
    for method in METHODS[1:]:
        for seed in SEEDS:
            rs=[r for r in summary if (r["method"],r["seed"],r["scenario"])==(method,seed,"expanded")]
            assert len(rs)==4
            vals={k:float(np.trapezoid([r[k] for r in rs],dx=25)/75) for k in ("success","area","survival")}
            summary.append(dict(method=method,seed=seed,phase=100,scenario="learning_auc",episodes=None,success_count=None,**vals))
    lookup={(r["method"],r["seed"],r["phase"],r["scenario"]):r for r in summary}
    for a,b in CHECKS:
        for scene in (*SCENES,"learning_auc"):
            r=[(lookup.get((a,s,100,scene)),lookup.get((b,s,100,scene))) for s in SEEDS]
            if any(x is None or y is None for x,y in r):
                continue
            for k in r[0][0]:
                if k in ("method","seed","phase","scenario","episodes","success_count","push_control_success_count") or not all(x.get(k) is not None and y.get(k) is not None for x,y in r):
                    continue
                pairs.append(dict(comparison=f"{a} vs {b}",scenario=scene,metric=k,**band([x[k]-y[k] for x,y in r])))
    matched=[]
    for method in METHODS[1:]:
        for seed in SEEDS:
            for a,b in zip(final[method,seed],final["BASE",seed],strict=True):
                assert key(a)==key(b)
                vx,yaw,test=key(a)
                matched.append(dict(method=method,seed=seed,vx=vx,yaw=yaw,init_seed=test,region=region(a),
                                    baseline=b["category"],course=a["category"],change=int(flag(a["success"]))-int(flag(b["success"])),
                                    delta_fall=int(a["stop"]=="FALL")-int(b["stop"]=="FALL"),
                                    delta_rmse_v=float(a["rmse_v"])-float(b["rmse_v"]),delta_rmse_yaw=float(a["rmse_yaw"])-float(b["rmse_yaw"])))
    drift=[]; drift_summary=[]
    for seed in SEEDS:
        pre=DATA/f"boundary_{seed}"
        now=model_folder("BASE",seed)
        a,b=read(pre/"receipt.json"),read(now/"receipt.json")
        assert a["weight_sha256"]==b["weight_sha256"]
        config_changes=[k for k in set(a["config"]) | set(b["config"]) if a["config"].get(k)!=b["config"].get(k)]
        assert a["config"]["eval_options"]==b["config"]["eval_options"]
        for sc in SCENES[:2]:
            old=episodes(pre,sc,cfg,plan); new=episodes(now,sc,cfg,plan)
            changes=Counter(); diffs=[]
            for x,y in zip(old,new,strict=True):
                assert key(x)==key(y)
                changes[x["category"],y["category"]]+=1
                diffs.append(abs(float(x["rmse_v"])-float(y["rmse_v"])))
                if x["category"]!=y["category"]:
                    vx,yaw,test=key(x)
                    drift.append(dict(seed=seed,scenario=sc,vx=vx,yaw=yaw,init_seed=test,
                                      old=x["category"],new=y["category"],steps_old=x["steps"],steps_new=y["steps"],
                                      v_old=x["rmse_v"],v_new=y["rmse_v"],yaw_old=x["rmse_yaw"],yaw_new=y["rmse_yaw"]))
            drift_summary.append(dict(seed=seed,scenario=sc,old_success=sum(flag(r["success"]) for r in old),
                new_success=sum(flag(r["success"]) for r in new),changed=sum(n for (x,y),n in changes.items() if x!=y),
                metrics_max_v_difference=max(diffs),median_v_difference=float(np.median(diffs)),matching_weight_sha=a["weight_sha256"],
                record_config_key_differences=";".join(sorted(config_changes))))
    old_keys=dict(SCENARIO_BY_SEED=(summary,("method","seed","phase","scenario")),COMMAND_CELLS=(cells,("method","seed","phase","i","j")),
                  PAIRED_DIFFS=([r for r in pairs if r["metric"] not in ("tracking_failure",) and not(r["scenario"]=="learning_auc" and r["metric"]=="survival")],("comparison","scenario","metric")),
                  ACTUAL_EXPOSURE=(exposures,("method","seed","step","i","j")),AREA_THRESHOLDS=(thresholds,("method","seed","phase","threshold")),
                  TRAINING_COST=(costs,("method","seed")),EXPORT_VALIDATION=(exports,("method","seed","phase")))
    manifest={n:check_old(n,rows,keys) for n,(rows,keys) in old_keys.items()}
    assert total==91500
    for name,rows in (
        ("SCENARIO_BY_SEED",summary),("COMMAND_CELLS",cells),("PAIR_CI",pairs),
        ("GROUP_STATS",list(combine(summary,("method","phase","scenario")))),
        ("STRATA_BY_SEED",strata),("STRATA_GROUP",list(combine(strata,("method","phase","stratum","level")))),
        ("AREA_THRESHOLDS",thresholds),("ACTUAL_EXPOSURE",exposures),("TRAINING_COST",costs),("EXPORTS",exports),
        ("MATCHED_FINAL",matched),("PUSH_MATCHED",push_rows),("BASE_DRIFT",drift),("BASE_DRIFT_SUMMARY",drift_summary)):
        save(name,rows)
    write(STAT/"AUDIT.json",dict(formal_episodes=total,archive_hashes=len(archives),recalculated_prior_summary_rows=manifest,
          formal_export_models=len(exports),maximum_export_absolute_action_difference=max(x["max_abs_error"] for x in exports),
          primary_test_commands=144,initializations_per_command=10,seed_level_unit=True))
    print("INDEPENDENT_AUDIT",len(archives),total,manifest,flush=True)

if __name__ == "__main__":
    STAT.mkdir(exist_ok=True)
    main()
