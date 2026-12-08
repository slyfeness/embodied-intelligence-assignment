"""Build the measured V5 report, including negative and gated-off outcomes."""
import argparse
import csv
from collections import defaultdict
from statistics import mean,stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from go1study.project import ROOT,load_json,write_json
from tools.v2_stats import load_csv
from tools.v4_report import frames
from tools import v5_aggregate as aggregate
from tools.v5_gates import GROUPS

COLORS=("#37618e","#af5d35","#417d5d")
ARM={"BASE":"#444e61","C0":"#8699ac","B0":"#8c7558","B1":COLORS[0],"B2":COLORS[2]}


def save(fig,name):
    fig.savefig(ROOT/"figures"/name,dpi=160)
    plt.close(fig)


def series(cohort,band,mode,policy):
    return sorted([r for r in cohort if r["mode"]==mode and r["policy"]==policy and int(r["band"])==band
                   and float(r["level"])>0],key=lambda r:float(r["level"]))


def curves(rows,seeds,mode,name):
    fig,axes=plt.subplots(1,len(seeds),figsize=(13,5),layout="constrained",sharey=True)
    for seed,ax in zip(seeds,axes,strict=True):
        subset=[r for r in rows if int(r["seed"])==seed]
        for band,color in enumerate(COLORS):
            main=series(subset,band,mode,"stochastic")
            auxiliary=series(subset,band,mode,"mean")
            x=[float(r["level"]) for r in main]
            y=[float(r["rate"]) for r in main]
            ax.plot(x,y,marker="o",color=color,label=("Low","Middle","High")[band])
            ax.fill_between(x,[float(r["low"]) for r in main],[float(r["high"]) for r in main],color=color,alpha=.13)
            ax.plot(x,[float(r["rate"]) for r in auxiliary],linestyle="--",color=color,alpha=.8)
        ax.axhline(.8,color=".3",linestyle=":")
        ax.set(xlabel="Fixed amplitude" if mode=="fixed" else "Course cap d; a uniformly sampled in [0.8d, d]",
               ylabel="Recovery and survival per planned push",title=f"Base seed {seed}",ylim=(0,1.04))
        ax.legend(ncol=3,fontsize=8)
    save(fig,name)


def boundaries(rows,seeds):
    values={}
    for seed in seeds:
        cohort=[r for r in rows if int(r["seed"])==seed]
        for band in range(3):
            for mode in ("fixed","frontier"):
                points=[(float(r["level"]),float(r["rate"])) for r in series(cohort,band,mode,"stochastic")]
                crossing=None
                for (x,y),(z,w) in zip(points,points[1:]):
                    if y>=.8>w:
                        crossing=x+(z-x)*(y-.8)/(y-w)
                        break
                state=("interpolated" if crossing is not None else "below_at_first_level" if points[0][1]<.8
                       else "always_at_or_above")
                values[str(seed),band,mode]=(crossing,state)
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for i,((seed,band,mode),(level,state)) in enumerate(values.items()):
        if level is not None:
            x=level
        else:
            x=2.9 if state=="below_at_first_level" else 6.1
        ax.scatter(x,i,marker="o" if level else "x",color=COLORS[band])
    ax.set(xlim=(2.75,6.25),xlabel="Interpolated 80% crossing; x outside support means boundary not found",
           yticks=range(len(values)),yticklabels=[f"{s} | {('low','middle','high')[b]} | {m}" for s,b,m in values])
    save(fig,"03_speed_conditioned_boundaries.png")
    return values


def physical_curves(rows):
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,key,title in zip(axes,("peak_N_mean","impulse_Ns_mean"),("Mean peak force (N)","Mean impulse (N·s)")):
        for r in rows:
            if r["policy"]=="stochastic" and float(r["level"])>0:
                band=int(r["band"])
                ax.scatter(float(r[key]),float(r["rate"]),color=COLORS[band],alpha=.54,
                           marker="o" if r["mode"]=="fixed" else "+")
        ax.set(xlabel=title,ylabel="Recovery and survival per planned push",ylim=(0,1.03))
    save(fig,"M1_actual_force_and_impulse.png")


def schedules(data,cohort):
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout="constrained",sharex=True)
    for group,ax in zip(("B1","B2"),axes):
        for row in data:
            if row["group"]!=group:
                continue
            path=ROOT/"logs/diagnostic"/row["label"]/str(row["seed"])/"course_updates.jsonl"
            import json
            log=[json.loads(line) for line in path.read_text().splitlines()]
            for band in ((0,) if group=="B1" else range(3)):
                ax.plot([r["iteration"] for r in log],[r["caps"][band] for r in log],
                        color=COLORS[band],alpha=.60)
        ax.set(title=f"{cohort} {group}; paired training seeds overlaid",ylabel="Course cap")
    axes[1].set_xlabel("Completed PPO updates")
    save(fig,"04_course_cap_paths.png")


def exposure(data,width):
    fig,axes=plt.subplots(1,3,figsize=(13,5.1),layout="constrained",sharey=True)
    for band,ax in enumerate(axes):
        for group in ("B0","B1","B2"):
            bins=defaultdict(int)
            for r in data:
                if r["label"].startswith(group+"_") and int(r["band"])==band and int(r["exposed"]):
                    bins[int(r["a_bin"])]+=int(r["exposed"])
            total=sum(bins.values())
            if total:
                keys=sorted(bins)
                ax.plot([k*width for k in keys],[bins[k]/total for k in keys],label=group,color=ARM[group])
        ax.set(title=("Low","Middle","High")[band],xlabel="Amplitude bucket lower bound",ylabel="Share of actual exposed episodes")
    axes[-1].legend()
    save(fig,"05_actual_exposure_by_speed.png")


def formal_figures(models,contrasts):
    for metric,filename,ylabel in ((aggregate.PRIMARY,"06_formal_primary_auc.png","Strong recovery and survival AUC"),
            (aggregate.WORST,"07_seed_worst_band_auc.png","Each policy's weakest speed-band AUC")):
        fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
        for i,g in enumerate(GROUPS):
            vals=[m[metric] for m in models if m["group"]==g]
            if vals:
                ax.scatter(i+np.linspace(-.13,.13,len(vals)),vals,color=ARM[g])
                ax.errorbar(i,mean(vals),yerr=stdev(vals) if len(vals)>1 else None,fmt="_",color=".2",capsize=4)
        ax.set(xticks=range(len(GROUPS)),xticklabels=GROUPS,ylabel=ylabel,ylim=(0,1.05))
        save(fig,filename)
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    primary=[r for r in contrasts if r["metric"]==aggregate.PRIMARY and r["mean"] is not None]
    for i,r in enumerate(primary):
        d=100*r["mean"]
        ax.scatter([100*x for x in r["seed_scores"]],[i]*len(r["seed_scores"]),color=".5")
        ax.errorbar(d,i,xerr=[[d-100*r["ci_low"]],[100*r["ci_high"]-d]] if r["ci_low"] is not None else None,
                    fmt="o",color="#37618e",capsize=4)
    ax.axvline(0,color=".45",linestyle=":")
    ax.set(yticks=range(len(primary)),yticklabels=[r["comparison"] for r in primary],xlabel="Matched-seed differences (percentage points)")
    save(fig,"08_matched_differences.png")
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for g in GROUPS:
        points=[m for m in models if m["group"]==g]
        ax.scatter([m["normal_rmse"] for m in points],[m[aggregate.PRIMARY] for m in points],label=g,color=ARM[g])
    ax.set(xlabel="Unperturbed fixed-horizon speed RMSE (m/s)",ylabel="Strong recovery and survival AUC")
    ax.legend()
    save(fig,"09_motion_robustness_tradeoff.png")


def prior_v4():
    path=ROOT/"source/v4/results/v4/summary/formal_cells.csv"
    rows=load_csv(path)
    base={amp:[r for r in rows if r["group"]=="BASE" and r["scene"]=="flat" and float(r["a"])==amp]
          for amp in (3.,4.5,6.)}
    measures={str(k):mean(float(row["recovery_and_survival"]) for row in v) for k,v in base.items()}
    write_json(ROOT/"results/v5_reference_v4.json",{"source":"v4/results/v4/summary/formal_cells.csv",
                "baseline_strong_amplitude_rates":measures})
    return measures


def points(x):
    return "—" if x is None else f"{100*x:+.2f}"


def report():
    spec=load_json(ROOT/"configs/v5.json")
    cal=load_json(ROOT/"results/v5_calibration_verification.json")
    locked=load_json(ROOT/"configs/v5_course_locked.json")
    rows=load_csv(ROOT/"results/v5_calibration_cells.csv")
    for mode,name in (("fixed","01_fixed_difficulty.png"),("frontier","02_frontier_difficulty.png")):
        curves(rows,spec["development_seeds"],mode,name)
    threshold=boundaries(rows,spec["development_seeds"])
    physical_curves(rows)
    v4=prior_v4()
    text=["# Go1 V5｜扰动难度与速度条件化课程","",
          "[冻结协议](../EXPERIMENT_PLAN.md) · [证据索引](../EVIDENCE_INDEX.md) · [配置](../configs/)","",
          "## V1–V5 的研究过程","",
          "| 版本 | 研究问题 | 证据 |","|---|---|---|",
          "| V1 | 建立 Go1 抗扰复现与基础控制 | [原实验固定提交](https://github.com/slyfeness/embodied-intelligence-assignment/tree/95b8e8d2bbc97c33b2089d39d87a0593c740ae9a) |",
          "| V2 | 在共同基础策略下比较课程，保留分速度未建立稳定优势的结果 | [V2 报告](../../v2/report/REPORT_V2.md) |",
          "| V3 | 工程与优化诊断，复现首轮 PPO 策略偏移 | [V3 报告](../../v3/report/REPORT_V3.md) |",
          "| V4 | 低学习率支持长期稳定；两种课表的实际轨迹重合 | [V4 报告](../../v4/report/REPORT_V4.md) |",
          "| V5 | 用真实训练条件标定难度，再用实际分离和施力判断课程算法是否具备有效对照 | [冻结计划](../EXPERIMENT_PLAN.md) |",
          "",f"V4 基础策略在 3.0、4.5、6.0 的恢复且存活率依次为 {100*v4['3.0']:.2f}%、{100*v4['4.5']:.2f}%、{100*v4['6.0']:.2f}%。",
          "", "## 无更新难度标定","",
          f"实际收集 {cal['total']:,} 个回合、{cal['n_cells']} 个条件单元。两种动作方式各有 600 个无扰回合、4,200 个正幅值回合及 4,200 个前沿回合。"
          "同一工作进程在各剂量间精确恢复同一初态与随机流，含施力前失败。随机动作数据用于冻结，均值动作仅作辅助。全部策略和归一化参数核验逐项相同，优化器未执行。",
          ""]
    audit_path=ROOT/"results/v5_calibration_initial_state_audit.json"
    if audit_path.exists():
        observations=load_json(audit_path)["cross_worker_comparisons"]
        actor_match=all(v["equal"] for c in observations.values() for k,v in c["comparisons"].items() if k!="critic_observation")
        critic_margin=max(c["comparisons"]["critic_observation"]["max_abs_difference"] for c in observations.values())
        note=f"跨进程 Actor 输入、保存的物理状态和域随机化字段{'均逐元素相同' if actor_match else '出现差异'}。"
        note+=f"附带 Critic 观测最大差为 {critic_margin:.2e}，标定动作由 Actor 独立产生。"
        text.extend(["",note,"[初态逐数组核验](../results/v5_calibration_initial_state_audit.json)",""])
    text.extend(["| 开发种子 | 速度档 | 固定幅值 80% 交点 | 课程前沿 80% 交点 |","|---:|---|---:|---:|"])
    label={"below_at_first_level":"最低测试幅值已低于阈值","always_at_or_above":"测试范围内未下穿"}
    for seed in spec["development_seeds"]:
        for i,band in enumerate(("低速","中速","高速")):
            entries=[]
            for mode in ("fixed","frontier"):
                value,state=threshold[str(seed),i,mode]
                entries.append(f"{value:.2f}" if value is not None else label[state])
            text.append(f"| {seed} | {band} | {entries[0]} | {entries[1]} |")
    text.extend(["","交点为首次从 ≥80% 降到 <80% 的线性插值。区间由各条件的回合估计，按原策略分别保留。"
                 "同幅值下短时推力可产生更大峰值力，实际冲量和恢复结果与幅值一起查看。"
                 "MuJoCo Warp 没有可读取的每回合求解器警告标志。逐回合保留非有限标志，原始进程日志保留后端警告。",
                 "[逐单元原始统计](../results/v5_calibration_cells.csv) · [标定逐回合数据](../results/calibration/) · "
                 "[实测力与冲量](../figures/M1_actual_force_and_impulse.png)",
                 "",f"共同课程的 M2 难度门槛为 {'通过' if locked['passed'] else '未通过'}。"
                 f"满足同策略跨档分离的候选组合有 {len(locked['threshold_crossings'])} 个。"
                 "[冻结依据](../configs/v5_course_locked.json)"])
    if locked["passed"]:
        course=locked["frozen_course"]
        text.append(f"冻结共同起点 {course['initial']:.1f}，最大上界 {course['maximum']:.1f}，沿用升级 {100*course['raise_threshold']:.0f}% 与降级 {100*course['lower_threshold']:.0f}% 的阈值。")
        text.append("5.5 是标定观测点。固定 0.3 调整步长从 3.0 附近会经过约 5.4 与 5.7，开发验收以实际课表和真实施力为准。")
    gate_path=ROOT/"results/v5_mechanism_gate.json"
    if gate_path.exists():
        dev=load_json(gate_path)
        text.extend(["","## 开发阶段机制验证","",
                     "| 开发分支 | 最终运动通过 | 更新数值有限 | 连续退化 | 初始 / 最终恢复 AUC |",
                     "|---|---|---|---|---:|"])
        for r in dev["runs"]:
            before=r.get("initial_recovery_auc")
            after=r.get("final_recovery_auc")
            auc="—" if before is None else f"{before:.3f} / {after:.3f}"
            text.append(f"| {r['label']} | {r['final_pass']} | {r['finite']} | {r['sustained_failure']} | {auc} |")
        text.extend(["","| 条件 | B2 档差达到 0.3 的更新 | 最大档差 | 仿真实际施力超过同种子另一臂同期档上界的回合数 |",
                     "|---|---:|---:|---:|"])
        for row in dev["course_comparison"]:
            text.append(f"| {row['label']} | {row['split_updates']} | {row['maximum_spread']:.2f} | {sum(row['actual_exposures_outside_pair_cap_by_band'])} |")
        text.extend(["","| 开发课表 | 达到反馈样本门槛的检查 | 全档至少 80% | 跨 80% 的检查 | 至少一档低于 60% | 有效检查时的最高上界 |",
                     "|---|---:|---:|---:|---:|---:|"])
        for row in dev["course_comparison"]:
            g=row["group"]
            if g in ("B1","B2"):
                f=row["frontier_checks"]
                maximum="—" if f["max_sampled_previous_cap"] is None else f"{f['max_sampled_previous_cap']:.1f}"
                text.append(f"| {row['label']} | {f['qualified']} | {f['all_bands_ge_raise']} | {f['straddled_raise']} | {f['any_band_lt_drop']} | {maximum} |")
        text.append("标定测的是冻结基础策略，训练检查测的是当时正在更新的策略及该课程版本的前沿回合。对比上表可区分实际未进入挑战区间、进入后各档均保持升级资格，以及仅短暂出现分离。")
        text.extend(["",f"M3 门槛为 {'通过' if dev['passed'] else '未通过'}。通过差异与实际施力联动核验的种子为 {dev['activation_seeds']}。",
                     "[完整门槛账本](../results/v5_mechanism_gate.json) · [逐档暴露](../results/v5_dev/training_exposure.csv)"])
        reporting="formal" if (ROOT/"results/v5_formal/course_comparison.json").exists() else "dev"
        course_dir=ROOT/"results"/f"v5_{reporting}"
        schedules(load_json(course_dir/"course_comparison.json"),reporting)
        exposure(load_csv(course_dir/"training_exposure.csv"),spec["mechanism_gate"]["dose_bin_width"])
    formal_base=ROOT/"results/v5_base_gate.json"
    if formal_base.exists():
        base=load_json(formal_base)
        text.extend(["","## 正式基础模型","",
                     f"原始 {len(base['all_seeds'])} 个种子中 {len(base['eligible'])} 个通过资格门槛。合格种子为 {base['eligible']}。",
                     "所有种子与未通过原因均可见。[逐种子验收](../results/v5_base_gate.json)"])
    if (ROOT/"results/v5_formal_terminal.json").exists():
        terminal=load_json(ROOT/"results/v5_formal_terminal.json")
        models,groups,contrasts=aggregate.run()
        formal_figures(models,contrasts)
        primary=next(r for r in contrasts if r["comparison"]=="B2-B1" and r["metric"]==aggregate.PRIMARY)
        text.extend(["","## 正式结果","",
                     f"共 {len(models)} 个完成评价的模型和 {440*len(models):,} 个回合。主指标取 3.0、4.5、6.0 的恢复且存活归一化梯形积分。"
                     "区间按训练种子配对。训练上界以内的 4.5、6.0 计作强扰工况，OOD 指低摩擦及增重。",
                     "", "| 比较 | 指标 | 差值（百分点） | 95% 配对区间 | 种子 |","|---|---|---:|---:|---:|"])
        for r in contrasts:
            if r["metric"] in (aggregate.PRIMARY,aggregate.WORST):
                metric="强扰 AUC" if r["metric"]==aggregate.PRIMARY else "每策略最弱速度档 AUC"
                text.append(f"| {r['comparison']} | {metric} | {points(r['mean'])} | [{points(r['ci_low'])}, {points(r['ci_high'])}] | {r['n_seeds']} |")
        text.extend(["","### 正式训练覆盖与课程实效","",
                     "| 组 | 计划 | 有最终评估 | 发生数值异常 | B2 至少 100 次档差更新 |",
                     "|---|---:|---:|---:|---:|"])
        records=load_json(ROOT/"results/v5_formal/course_comparison.json")
        for group in GROUPS:
            subset=[r for r in terminal["records"] if r["group"]==group]
            split=[r["seed"] for r in records if group=="B2" and r["group"]==group and
                   r["split_updates"]>=spec["mechanism_gate"]["min_split_updates"]]
            text.append(f"| {group} | {len(subset)} | {sum(r['evaluable'] for r in subset)} | "
                        f"{sum('numerical' in r['status'] for r in subset)} | {split if group=='B2' else '—'} |")
        numeric=sum(load_json(f).get("nonfinite_evaluation_episodes",0)
                    for f in (ROOT/"results/v5/formal").glob("*/*/*_*.json"))
        text.append(f"正式评价记录 {numeric} 个非有限仿真终态，按未恢复且未存活计入对应预定分母。")
        text.append("[全部模型终态](../results/v5_formal_terminal.json) · [逐种子课表分离与实际施力](../results/v5_formal/course_comparison.json)")
        low,high=primary["ci_low"],primary["ci_high"]
        if primary["n_seeds"]<spec["min_formal_seeds"]:
            remark="主比较的有效配对少于预定阈值，结果仅作描述。"
        elif low>0:
            remark="主指标的配对区间位于零以上，本测试支持分档课程的收益。"
        elif high<0:
            remark="主指标的配对区间位于零以下，本测试中的分档课程表现低于全局课程。"
        else:
            remark="主指标的配对区间包含零，现有证据不足以确认分档课程有稳定优势。"
        text.extend(["",remark,
                     "实际施力剂量的总量和分布附在逐档数据中。存在总体剂量差异时，仅凭该对照无法分离速度条件化与训练剂量的各自贡献。",
                     "[逐模型结果](../results/v5/summary/models.csv) · [全部辅助指标与配对区间](../results/v5/summary/paired.csv)"])
    else:
        text.extend(["","## 停止边界","",
                     "正式课程比较未执行。开发条件下获得的难度与实际施力证据可以说明机制有没有启动；"
                     "当前结果无法回答分档训练相对全局训练的正式性能收益，也无法判断最弱档的改善。"])
    text.extend(["","## 适用范围与复算","",
                 "同一工况的预定配对条件用来减少比较误差。统计单位是独立训练策略，单个调度规则下反复跑同一策略不能替代独立训练种子。"
                 "图表和结论仅涉及本轮仿真，未做更高幅值的分布外测试。"
                 "[完整证据](../EVIDENCE_INDEX.md) · [图表](../figures/)"])
    (ROOT/"report/REPORT_V5.md").write_text("\n".join(text)+"\n")
    index=["# Go1 V5 证据索引","", "| 结论 | 方法与证据 |", "|---|---|",
          "| 无更新、真实 Stage 2 样本 | [入口](../../tools/v5_calibrate.py) · [逐回合数据与回执](../results/calibration/) · [标定配置](../configs/v5.json) |",
          "| 训练前沿难度与 80% 判据 | [标定复算](../../tools/v5_calibration_summary.py) · [宽表](../results/v5_calibration_cells.csv) · [冻结依据](../configs/v5_course_locked.json) |",
          "| V4 锁定参照 | [固定报告与度量](../../v4/report/REPORT_V4.md) · [复算基线](../results/v5_reference_v4.json) |"]
    if gate_path.exists():
        index.append("| 开发阶段稳定性、课表分离、真实剂量 | [门槛与曝光代码](../../tools/v5_gates.py) · [训练逐更新](../training/diagnostic/) · [逐回合剂量字段和验收](../results/v5_dev/) · [门槛账本](../results/v5_mechanism_gate.json) |")
    if formal_base.exists():
        index.append("| 独立训练种子资格 | [种子锁](../results/v5_seed_lock.json) · [资格账本](../results/v5_base_gate.json) |")
    if (ROOT/"results/v5_formal_terminal.json").exists():
        index.append("| 同种子主比较和最弱速度档 | [完整逐回合证据](../results/v5/formal/) · [所有配对差](../results/v5/summary/paired.csv) · [统计程序](../../tools/v5_aggregate.py) |")
    index.append("| 公开复算与归档 | [复算脚本](../../tools/v5_public_recompute.py) · [归档索引](../MANIFEST.json) · [SHA-256](../SHA256SUMS.txt) |")
    (ROOT/"report/EVIDENCE_REVIEW.md").write_text("\n".join(index)+"\n")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames",action="store_true")
    a=ap.parse_args()
    if not a.frames:
        report()
        return
    formal=ROOT/"results/v5_formal_terminal.json"
    if formal.exists():
        cohort="formal"
        seeds=load_json(ROOT/"results/v5_base_gate.json")["eligible"]
    else:
        cohort="dev"
        seeds=load_json(ROOT/"configs/v5.json")["development_seeds"]
    frames(seeds,namespace="v5",cohort=cohort,filename="10_same_case_keyframes.png")


if __name__=="__main__":
    main()
