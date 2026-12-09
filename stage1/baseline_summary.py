"""Check the predeclared baseline gate per training seed and forward/backward command."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train.run import dump, sha

BASE=Path("stage1")
ROOT=BASE/"data"
REPORT=BASE/"reports"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def cases(data, profile, seed, checkpoint, gate):
    folder=ROOT/"native_eval"/profile/f"{seed}_{checkpoint}"
    receipt=json.loads((folder/"receipt.json").read_text())
    trained=ROOT/"native"/profile/str(seed)/f"update_{checkpoint:04d}.pt"
    assert sha(trained)==receipt["checkpoint_sha256"]
    source=folder/"episodes.csv"
    assert receipt["episodes_sha256"]==sha(source)
    rows=read(source)
    assert len(rows)==receipt["cases"]
    expected=data["evaluation"]
    first=expected["formal_eval_seed_first"] if profile=="formal" else expected["development_eval_seed_first"]
    per_case=expected["formal_eval_seeds"]
    assert len(rows)==per_case*len(expected["fixed_cases_vx_yaw"])
    strata=defaultdict(list)
    for row in rows:
        strata[float(row["vx"]),float(row["yaw"])].append(row)
    assert set(strata)=={tuple(c) for c in expected["fixed_cases_vx_yaw"]}
    results=[]
    for (vx,yaw),subset in strata.items():
        assert [int(x["seed"]) for x in subset]==list(range(first,first+per_case))
        n=len(subset)
        horizon=sum(x["stop"]=="HORIZON" for x in subset)
        falls=sum(x["stop"]=="FALL" for x in subset)
        numeric=sum(x["stop"]=="NUMERICAL" for x in subset)
        assert horizon+falls+numeric==n
        ok=sum(x["success"]=="True" for x in subset)
        rmse=mean(float(x["rmse_v"]) for x in subset)
        velocity=mean(float(x["forward_body_mean_ms"] or 0) for x in subset)
        displacement=mean(float(x["displacement_initial_heading_m"] or 0) for x in subset)
        signs=sum(vx*float(x["forward_body_mean_ms"] or 0)>0 and
                  vx*float(x["displacement_initial_heading_m"] or 0)>0 for x in subset)
        tests=None
        if vx!=0 and yaw==0:
            tests=dict(survival=horizon/n>=gate["straight_survival_min"],success=ok/n>=gate["straight_joint_success_min"],
                vx_rmse=rmse<=gate["straight_mean_vx_rmse_max"],motion_sign=(vx*velocity>0 and vx*displacement>0),
                numerical=numeric<=gate["numerical_episodes_allowed"])
        results.append(dict(profile=profile,seed=seed,checkpoint=checkpoint,vx=vx,yaw=yaw,eval_n=n,
            survival=horizon,fall=falls,numerical=numeric,success=ok,vx_rmse=rmse,
            yaw_rmse=mean(float(x["rmse_yaw"]) for x in subset),actual_vx_ms=velocity,
            initial_heading_displacement_m=displacement,episodes_matching_direction=signs,
            gate=tests,passes_gate=all(tests.values()) if tests is not None else None,
            data_path=str(source),sha256=sha(source)))
    return results


def save_charts(dev,formal,seeds):
    chart=BASE/"figures"
    chart.mkdir(exist_ok=True)
    f,ax=plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
    profiles=[("dev",9001)]+[("formal",seed) for seed in seeds]
    for profile,seed in profiles:
        raw=ROOT/"native"/profile/str(seed)/"training.jsonl"
        rows=[json.loads(line) for line in raw.read_text().splitlines()]
        steps=[r["update"] for r in rows]
        assert steps==list(range(1,1001))
        tag=f"{profile} {seed}"
        ax[0].plot(steps,[r["reward_mean"] for r in rows],label=tag,alpha=.8)
        ax[1].plot(steps,[r["episode_length_mean"] for r in rows],label=tag,alpha=.8)
        ax[2].plot(steps,[r["action_std"] for r in rows],label=tag,alpha=.8)
    for a,y in zip(ax,("Native episode return","Native episode length (steps)","Actor exploration standard deviation"),strict=True):
        a.legend(fontsize=8)
        a.set(xlabel="PPO update",ylabel=y)
    f.savefig(chart/"NATIVE_TRAINING.png",dpi=145)
    plt.close(f)
    f,ax=plt.subplots(1,2,figsize=(12.4,5.1),layout="constrained")
    for g,name,color in ((lambda x:x["yaw"]==0 and x["vx"]>0,"forward","#b75a2c"),
        (lambda x:x["yaw"]==0 and x["vx"]<0,"backward","#2b6d82"),
        (lambda x:x["vx"]==0,"turn in place","#8170a1"),
        (lambda x:x["vx"]!=0 and x["yaw"]!=0,"joint","#51885f")):
        u=sorted({r["checkpoint"] for r in dev})
        ys=[mean(r["success"]/r["eval_n"] for r in dev if r["checkpoint"]==n and g(r)) for n in u]
        ax[0].plot(u,ys,"o-",label=name,color=color)
        ax[1].scatter(seeds,[mean(r["success"]/r["eval_n"] for r in formal if r["seed"]==s and g(r)) for s in seeds],label=name,c=color)
    for a,title,x in zip(ax,("Development checkpoints","Frozen acceptance"),("PPO update","Independent training seed"),strict=True):
        a.set(title=title,xlabel=x,ylabel="Joint success rate",ylim=(-.03,1.06))
        a.legend()
    ax[1].set_xticks(seeds)
    f.savefig(chart/"NATIVE_MOTION.png",dpi=145)
    plt.close(f)


def main():
    config=json.loads((BASE/"configs/protocol.json").read_text())
    params=config["official_baseline"]
    gate=config["formal_gate"]
    dev=[]; formal=[]
    for n in params["checkpoints"]:
        dev.extend(cases(config,"dev",params["development_seed"],n,gate))
    for s in params["acceptance_seeds"]:
        formal.extend(cases(config,"formal",s,1000,gate))
    checks=[r for r in formal if r["passes_gate"] is not None]
    assert len(checks)==18
    counts={s:sum(r["passes_gate"] for r in checks if r["seed"]==s) for s in params["acceptance_seeds"]}
    if all(v==6 for v in counts.values()):
        status="通过"
    elif any(counts.values()):
        status="部分通过"
    else:
        status="未通过"
    proof=dict(provisional_by_strata=status,pass_by_training_seed=counts,gate_checks=len(checks),
               total_dev_cases=sum(r["eval_n"] for r in dev),total_formal_cases=sum(r["eval_n"] for r in formal),
               development=dev,formal=formal)
    dump(REPORT/"M5_NATIVE_METRICS.json",proof)
    save_charts(dev,formal,params["acceptance_seeds"])
    header=["# 官方基线分档验收","",
            "存活、通过和方向一致均按 20 回合报告。位移沿初始朝向投影。转向和联合指令只描述结果。","",
            "| 训练种子 | 前向 m/s | 偏航 rad/s | 存活 | 通过 | 前向 RMSE | 偏航 RMSE | 实际机身均速 | 净位移 m | 方向一致 | 单档门槛 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in formal:
        result="描述" if r["passes_gate"] is None else ("符合" if r["passes_gate"] else "未达")
        n=r["eval_n"]
        header.append(f'| {r["seed"]} | {r["vx"]:+.1f} | {r["yaw"]:+.1f} | {r["survival"]}/{n} | {r["success"]}/{n} | '
                     f'{r["vx_rmse"]:.3f} | {r["yaw_rmse"]:.3f} | {r["actual_vx_ms"]:+.3f} | '
                     f'{r["initial_heading_displacement_m"]:+.3f} | {r["episodes_matching_direction"]}/{n} | {result} |')
    header.extend(("", "[完整裁定与原件路径](M5_NATIVE_METRICS.json) · [冻结门槛](../configs/protocol.json)"))
    (REPORT/"M5_NATIVE_TABLE.md").write_text("\n".join(header)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=status,by_seed=counts),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
