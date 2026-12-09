"""Verify coverage and recompute all course outcomes from the raw evaluation CSVs."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from train.run import dump, sha

ARMS=("F","B","G","G-R")
SEEDS=(101,202,303)
SCENES=("main","straight","slope","push","noise0","noise1","noise2")
PAIRS=(("B","F"),("G","F"),("G","B"),("G-R","G"))


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    with Path(path).open("w",newline="") as f:
        writer=csv.DictWriter(f,list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def bounds_interval(values):
    center=mean(values)
    dispersion=stdev(values)
    distance=4.30265272975*dispersion/np.sqrt(3)
    return center,dispersion,float(center-distance),float(center+distance)


def scores(rows):
    success=mean(x["success"]=="True" for x in rows)
    grid=defaultdict(list)
    push={}
    for x in rows:
        if x["vx_bin"]:
            grid[int(x["vx_bin"]),int(x["yaw_bin"])].append(x["success"]=="True")
        if x["scenario"]=="push":
            push.setdefault(x["pair"],{})[float(x["peak_target_n"])>0]=x
    coverage=None
    if grid:
        assert len(grid)==36
        coverage=mean(mean(y)>=.5 for y in grid.values())
    force=None
    forced_rows=[x for x in rows if float(x.get("peak_target_n") or 0)>0]
    if forced_rows:
        assert all(len(pair)==2 and pair[True]["seed"]==pair[False]["seed"] for pair in push.values())
        force=mean(x["recovery_survived"]=="True" for x in forced_rows)
    measured={k:mean(float(x[k]) for x in rows) for k in ("rmse_v","rmse_yaw","action_change","reward")}
    angle_fields=("roll_rmse_deg","pitch_rmse_deg")
    angle_counts={key:sum(bool(x[key]) for x in rows) for key in angle_fields}
    for key in angle_fields:
        values=[float(x[key]) for x in rows if x[key]]
        measured[key]=mean(values) if values else None
    return dict(episodes=len(rows),success=success,coverage=coverage,fall=mean(x["stop"]=="FALL" for x in rows),
                angle_valid_episodes=min(angle_counts.values()),
                numerical=sum(x["stop"]=="NUMERICAL" for x in rows),
                recovered=force,**measured)


def run(root=Path(".")):
    config=json.loads((root/"configs/frozen.json").read_text())
    manifest=json.loads((root/"configs/frozen_cases.json").read_text())
    assert config["frozen"] and tuple(config["formal_seeds"])==SEEDS
    updates=config["training"]["updates"]
    clocks=(0,round(updates*.25),round(updates*.5),round(updates*.75),updates)
    results=root/"results"
    table_dir=results/"summary"
    table_dir.mkdir(exist_ok=True,parents=True)
    trial, grid, pair, training, costs, strata=[],[],[],[],[],[]
    initial={}
    for arm in ARMS:
        for seed in SEEDS:
            name=f"{arm}_{seed}"
            run=root/"logs/formal"/name
            proof=json.loads((run/"receipt.json").read_text())
            conf=json.loads((run/"effective_config.json").read_text())
            assert conf["config_sha256"]==sha(root/"configs/frozen.json")
            assert proof["updates"]==updates and proof["steps"]==updates*24*4096
            assert proof["init_model_sha256"]==initial.setdefault(seed,proof["init_model_sha256"])
            for step in clocks:
                assert str(step) in proof["checkpoint_sha256"]
            innings=[json.loads(x) for x in (run/"training.jsonl").read_text().splitlines()]
            assert [x["update"] for x in innings]==list(range(1,updates+1))
            assert all(row["open_cells"]==sum(np.ravel(row["mask"])) for row in innings)
            training.extend(dict(arm=arm,seed=seed,**x) for x in innings)
            draw_count=np.zeros((6,6),int)
            with gzip.open(run/"episodes.csv.gz","rt") as f:
                for x in csv.DictReader(f):
                    i,j=int(float(x["vx_bin"])),int(float(x["yaw_bin"]))
                    draw_count[i,j]+=1
                    if int(float(x["episode_steps"]))<config["training"]["episode_steps"] or x["fall"]!="0.0":
                        continue
                    assert -1e-6<=float(x["r_v_fixed"])<=1.00001
                    assert -1e-6<=float(x["r_yaw_fixed"])<=1.00001
            active_count=np.zeros((6,6),int)
            active=read_csv(run/"final_active_episodes.csv")
            assert len(active)==config["training"]["environments"]
            for x in active:
                active_count[int(x["vx_bin"]),int(x["yaw_bin"])]+=1
            for i,j in np.ndindex(6,6):
                grid.append(dict(arm=arm,seed=seed,vx_bin=i,yaw_bin=j,completed_commands=int(draw_count[i,j]),
                    commands_sampled=int(draw_count[i,j]+active_count[i,j]),active_at_budget=int(active_count[i,j]),
                    first_open_update=0 if 2<=i<4 and 2<=j<4 else next(
                        (x["update"] for x in innings if x["mask"][i][j]),None),
                    final_open=bool(innings[-1]["mask"][i][j])))
            costs.append(dict(arm=arm,seed=seed,updates=updates,steps=proof["steps"],elapsed_seconds=proof["seconds"],
             steps_per_s=proof["steps"]/proof["seconds"],peak_gpu_bytes=proof["maximum_gpu_allocated_bytes"],
             collected_seconds=sum(x["rollout_seconds"] for x in innings),update_seconds=sum(x["learn_seconds"] for x in innings),
             completed_commands=int(draw_count.sum()),commands_sampled=int(draw_count.sum()+active_count.sum()),final_open_bins=proof["final_open_bins"]))
            for step in clocks:
                folder=results/"formal"/name/f"{step:04d}"
                files=SCENES if step==updates else ("main",)
                if step!=updates and not folder.exists():
                    continue
                for scenario in files:
                    rows=read_csv(folder/f"{scenario}.csv")
                    result=json.loads((folder/f"{scenario}.json").read_text())
                    assert sha(folder/f"{scenario}.csv")==result["csv_sha256"]
                    assert result["checkpoint_sha256"]==proof["checkpoint_sha256"][str(step)]
                    reference=manifest["cases"][scenario]
                    assert len(rows)==len(reference)==result["episodes"]
                    for i,(row,case) in enumerate(zip(rows,reference,strict=True)):
                        assert int(row["episode"])==i and int(row["seed"])==case["seed"] and float(row["vx"])==case["vx"]
                        assert float(row["yaw"])==case["yaw"]
                    overall=scores(rows)
                    trial.append(dict(arm=arm,seed=seed,update=step,scene=scenario,**overall))
                    if scenario in ("straight","slope") and step==updates:
                        commands=sorted({(row["vx"],row["yaw"]) for row in rows})
                        for vx,yaw in commands:
                            cohort=[row for row in rows if (row["vx"],row["yaw"])==(vx,yaw)]
                            strata.append(dict(arm=arm,seed=seed,scene=scenario,vx=vx,yaw=yaw,**scores(cohort)))
                    if scenario=="push" and step==updates:
                        pushed={x["pair"]:x for x in rows if float(x["peak_target_n"])>0}
                        for x in rows:
                            if float(x["peak_target_n"])!=0:
                                continue
                            y=pushed[x["pair"]]
                            pair.append(dict(arm=arm,seed=seed,pair=x["pair"],case_seed=x["seed"],
                                neutral_window=x["recovery_survived"],actual_window=y["recovery_survived"],
                                neutral_stop=x["stop"],actual_stop=y["stop"],force_peak=y["actual_peak_n"],
                                neutral_rmse=x["rmse_v"],actual_rmse=y["rmse_v"]))
    expected={(a,s,k,f) for a in ARMS for s in SEEDS for k in clocks for f in (SCENES if k==updates else ("main",))}
    assert {(r["arm"],r["seed"],r["update"],r["scene"]) for r in trial}==expected
    contrasts=[]
    groups=[]
    metrics=("success","coverage","fall","rmse_v","rmse_yaw","roll_rmse_deg","pitch_rmse_deg","action_change","recovered")
    runs={(r["arm"],r["seed"],r["scene"]):r for r in trial if r["update"]==updates}
    for sc in SCENES:
        for metric in metrics:
            data={(a,s):runs[a,s,sc][metric] for a in ARMS for s in SEEDS}
            if all(v is None for v in data.values()):
                continue
            assert all(v is not None for v in data.values())
            for arm in ARMS:
                seq=[data[arm,s] for s in SEEDS]
                groups.append(dict(scene=sc,metric=metric,arm=arm,mean=mean(seq),sd=stdev(seq),
                                   seed_101=seq[0],seed_202=seq[1],seed_303=seq[2]))
            for a,b in PAIRS:
                seq=[data[a,s]-data[b,s] for s in SEEDS]
                center,sd,lo,hi=bounds_interval(seq)
                contrasts.append(dict(scene=sc,metric=metric,comparison=f"{a} - {b}",diff=center,sd=sd,
                                      ci95_lo=lo,ci95_hi=hi,seed_101=seq[0],seed_202=seq[1],seed_303=seq[2]))
    for name,values in (("per_seed",trial),("group_metrics",groups),("paired_differences",contrasts),
                        ("training_commands",grid),("push_pairs",pair),("cost",costs),("fixed_command_strata",strata)):
        write_csv(table_dir/f"{name}.csv",values)
    lines=["# 平地主结果","",
           "每组为三个正式训练种子的均值 ± 样本标准差。配对差对应同一种子。","",
           "| 配置 | 联合成功率 | 有效区域覆盖率 | 线速度 RMSE（m/s） | 偏航 RMSE（rad/s） |",
           "|---|---:|---:|---:|---:|"]
    lookup={(g["scene"],g["metric"],g["arm"]):g for g in groups}
    for arm in ARMS:
        cells=[]
        for field,scale,unit in (("success",100,"%"),("coverage",100,"%"),("rmse_v",1,""),("rmse_yaw",1,"")):
            row=lookup["main",field,arm]
            cells.append(f'{row["mean"]*scale:.3f} ± {row["sd"]*scale:.3f}{unit}')
        lines.append("| "+arm+" | "+" | ".join(cells)+" |")
    lines.extend(("", "| 配对 | 成功率差（百分点） | 95% 配对区间 |",
                  "|---|---:|---:|"))
    for row in contrasts:
        if row["scene"]=="main" and row["metric"]=="success":
            lines.append(f'| {row["comparison"]} | {row["diff"]*100:+.2f} | [{row["ci95_lo"]*100:+.2f}, {row["ci95_hi"]*100:+.2f}] |')
    lines.extend(("", "[逐种子结果](per_seed.csv) · [分场景指标](group_metrics.csv) · [全量配对差](paired_differences.csv) · [训练成本](cost.csv)"))
    (table_dir/"MAIN_RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (table_dir/"training.jsonl").open("w") as f:
        for row in training:
            f.write(json.dumps(row,separators=(",",":"))+"\n")
    dump(table_dir/"validation.json",dict(models=len(costs),evaluation_checkpoints=len(trial),
         main_episodes=sum(r["episodes"] for r in trial if r["scene"]=="main" and r["update"]==updates),
         evaluated_rows=sum(r["episodes"] for r in trial),evaluated_numerical_episodes=sum(r["numerical"] for r in trial),
         training_ppo_steps=sum(r["steps"] for r in costs),matched_push_pairs=len(pair),same_initial_policy_per_seed=True))
    print((table_dir/"validation.json").read_text(),flush=True)


if __name__=="__main__":
    run()
