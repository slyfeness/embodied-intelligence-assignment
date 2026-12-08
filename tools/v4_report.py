"""Render the V4 report and result figures exclusively from experiment receipts."""
import argparse
import json
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from go1study.project import ROOT, digest, load_json, write_json
from tools.v2_stats import load_csv
from tools.v4_eval import SPEC

OUT=ROOT/"results/v4/summary"
COLORS={"BASE":"#324d6a","C0":"#6a99b4","B0":"#8b795d","B1":"#357a62","B2":"#bc6136","B3":"#78538d"}


def percent(number):
    return f"{100*float(number):.1f}%"


def points(number):
    return f"{100*float(number):+.1f}" if number not in (None,"") else "—"


def save(fig,name):
    fig.savefig(ROOT/"figures"/name,dpi=160)
    plt.close(fig)


def dev_figure(dev):
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout="constrained")
    for run in dev:
        changes=run["checks"]
        axes[0].plot([x["update"] for x in changes],[x["normal_success"] for x in changes],marker=".",label=run["label"])
        perturbed=[x for x in changes if "recovery_auc" in x]
        axes[1].plot([x["update"] for x in perturbed],[x["recovery_auc"] for x in perturbed],marker="o",label=run["label"])
    for ax,label in zip(axes,("No-push task success","All positive-amplitude recovery AUC")):
        ax.set(xlabel="Completed PPO updates",ylabel=label,ylim=(0,1.04))
        ax.legend(ncol=2,fontsize=8)
        ax.grid(alpha=.2)
    save(fig,"01_development_stability.png")


def base_figure(gate):
    fig,axes=plt.subplots(1,3,figsize=(12.5,5),layout="constrained",sharey=True)
    for ax,band in zip(axes,range(3)):
        for row in gate["rows"]:
            cell=row["cells"][band]
            ax.scatter(row["seed"],cell["tracking_score"],color="#34725f" if row["motion_pass"] else "#a44938")
        ax.axhline(.8,linestyle=":",color=".4")
        ax.set(title=f"Speed band {band+1}",ylabel="Fixed-horizon tracking score",xlabel="Training seed",ylim=(0,1.03))
        ax.tick_params(axis="x",rotation=35)
    save(fig,"02_formal_base_acceptance.png")


def group_figure(data,groups):
    fig,axes=plt.subplots(1,3,figsize=(14,5.1),layout="constrained",sharey=True)
    for ax,key,title in zip(axes,("strong_recovered_survived_auc","rough_task_success","ood_task_success"),
                           ("Strong recovery and survival AUC","Rough task success","Low friction and added mass task success")):
        for i,group in enumerate(groups):
            scores=[float(r[key]) for r in data if r["group"]==group]
            if scores:
                ax.scatter(i+np.linspace(-.12,.12,len(scores)),scores,color=COLORS[group])
                ax.errorbar(i,mean(scores),yerr=stdev(scores) if len(scores)>1 else None,fmt="_",capsize=4,color="#263644")
        ax.set(xticks=range(len(groups)),xticklabels=groups,title=title,ylim=(-.03,1.05))
        ax.grid(axis="y",alpha=.2)
    save(fig,"03_model_performance.png")


def response_figure(cells,groups,spec):
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.2),layout="constrained",sharey=True)
    for band,ax in enumerate(axes):
        for group in groups:
            support=[a for a in spec["amplitudes"] if a]
            if not any(r["group"]==group for r in cells):
                continue
            values=[mean(float(r["recovery_and_survival"]) for r in cells if r["scene"]=="flat"
                         and int(r["band"])==band and r["group"]==group and float(r["a"])==a) for a in support]
            ax.plot(support,values,marker="o",color=COLORS[group],label=group)
        ax.set(title=f"{spec['speed_bins'][band]} m/s",xlabel="Disturbance amplitude a",ylim=(0,1.03))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Recovery and survival rate")
    axes[-1].legend()
    save(fig,"04_recovery_by_speed_and_amplitude.png")


def paired_figure(models,summary):
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    found={(r["group"],int(r["seed"])):r for r in models}
    for seed in summary["seeds"]:
        start,stop=(found[g,seed] for g in ("B1","B2"))
        y=[float(r["strong_recovered_survived_auc"]) for r in (start,stop)]
        ax.plot((0,1),y,marker="o",label=str(seed))
    ax.set(xticks=[0,1],xticklabels=["B1","B2"],ylabel="Strong recovery and survival AUC",ylim=(0,1.025))
    if summary["seeds"]:
        ax.legend(title="Seed")
    ax.grid(axis="y",alpha=.2)
    save(fig,"05_primary_paired_seeds.png")


def course_figure(seeds):
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained",sharex=True,sharey=True)
    for ax,group in zip(axes,("B1","B2")):
        for seed in seeds:
            file=ROOT/"logs/diagnostic"/f"{group}_{seed}"/str(seed)/"course_updates.jsonl"
            if not file.exists():
                continue
            rows=[json.loads(line) for line in file.read_text().splitlines()]
            for band,c in zip((0,1,2),("#325c83","#bb603b","#418367")):
                if group=="B1" and band:
                    continue
                ax.plot([r["iteration"] for r in rows],[r["caps"][band] for r in rows],alpha=.65,color=c)
        ax.set(title=f"{group} | seeds overlaid",ylabel="Amplitude cap",ylim=(0,3.15))
        ax.grid(alpha=.17)
    axes[1].set_xlabel("Completed PPO updates | B2 blue low, orange middle, green high")
    save(fig,"06_course_bounds.png")


def exposure_figure(seeds):
    raw=load_csv(OUT/"training_exposure.csv")
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.1),layout="constrained",sharey=True)
    for band,ax in enumerate(axes):
        for group in ("B0","B1","B2","B3"):
            entries=[r for r in raw if r["label"].startswith(group+"_")
                     and int(r["seed"]) in seeds and int(r["band"])==band and int(r["amplitude_bucket"])>=0]
            total=sum(int(r["exposed"]) for r in entries)
            keys=sorted({int(r["amplitude_bucket"]) for r in entries})
            values=[sum(int(r["exposed"]) for r in entries if int(r["amplitude_bucket"])==k)/total
                    if total else 0 for k in keys]
            ax.plot([k*.3 for k in keys],values,marker=".",label=group,color=COLORS[group])
        ax.set(title=f"Speed band {band+1}",xlabel="Amplitude bucket lower bound")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Share of exposed completed episodes")
    axes[-1].legend()
    save(fig,"07_real_training_exposure.png")


def tradeoff_figure(models,groups):
    fig,ax=plt.subplots(figsize=(10,5.8),layout="constrained")
    for group in groups:
        rows=[r for r in models if r["group"]==group]
        ax.scatter([float(r["normal_rmse"]) for r in rows],[float(r["strong_recovered_survived_auc"]) for r in rows],
                   label=group,color=COLORS[group])
    ax.set(xlabel="No-push fixed-horizon RMSE (m/s)",ylabel="Strong recovery and survival AUC")
    ax.grid(alpha=.25)
    ax.legend(ncol=2)
    save(fig,"08_motion_robustness_tradeoff.png")


def frames(seeds,*, namespace="v4", cohort="formal", filename="09_same_case_keyframes.png"):
    from PIL import Image,ImageDraw
    from tools.render_traces import draw
    root=ROOT/"results"/namespace
    trace_dir=root/cohort
    first=next((s for s in seeds if all((trace_dir/f"{g}_{s}"/str(s)/"1000_flat.npz").exists()
                                        for g in ("B1","B2"))),None)
    if first is None:
        write_json(root/"summary/frame_provenance.json",{"status":"No paired final state traces were available"})
        return
    files=[trace_dir/f"{name}_{first}"/str(first)/"1000_flat.npz" for name in ("B1","B2")]
    case,other=[load_json(f.with_suffix(".json"))["trace_case"] for f in files]
    assert case==other
    lengths=[len(np.load(f)["qpos"]) for f in files]
    tick=case["start_step"]
    points=[tick-16,tick+3,tick+24,tick+80] if max(lengths)>tick+24 else np.linspace(0,max(lengths)-1,4).astype(int).tolist()
    canvas=Image.new("RGB",(1920,900),"#172430")
    pen=ImageDraw.Draw(canvas)
    pen.text((30,20),f"Go1 paired trajectories | seed {first} | vx {case['command'][0]} m/s | a={case['a']}",
             fill="white",font_size=28)
    for j,(label,path,length) in enumerate(zip(("B1","B2"),files,lengths)):
        valid=[p for p in points if p<length]
        observed=draw(path,valid,scene="S2",title=label,labels=case["pair_id"])[0] if valid else []
        mapping=dict(zip(valid,observed))
        for i,point in enumerate(points):
            x,y=i*480,65+j*410
            if point in mapping:
                pic=mapping[point]
                pic.thumbnail((465,365))
                canvas.paste(pic,(x+(480-pic.width)//2,y))
            else:
                pen.text((x+25,y+155),f"{label} | episode already ended",fill="white",font_size=21)
            pen.text((x+15,y+365),f"t={(point+1)*.02:.2f} s",fill="white",font_size=21)
    canvas.save(ROOT/"figures"/filename)
    write_json(root/"summary/frame_provenance.json",{"case":case,"ticks":points,"trace_sha256":{str(f.relative_to(ROOT)):digest(f) for f in files}})


def report():
    receipts=sorted((ROOT/"results").glob("v4_dev_*_gate.json"))
    known=[load_json(receipt) for receipt in receipts]
    assert known
    stable=ROOT/"results/v4_stable.json"
    accepted=load_json(stable) if stable.is_file() else None
    runs=[run for stage in known for run in stage["runs"]]
    dev_figure(runs)
    lines=["# Go1 V4｜长期强化学习微调与分速度扰动课程",
           "",
           "[冻结协议](../EXPERIMENT_PLAN.md) · [证据索引](../EVIDENCE_INDEX.md) · [生效配置与评估清单](../configs/)",
           "", "## 开发长期验收", "",
           "| 条件 | 有推力 | 运动门槛 | 连续失败 | 初始→最终恢复 AUC | 验收 |",
           "|---|---|---|---|---:|---|"]
    for row in runs:
        initial,final=row["checks"][0],row["checks"][-1]
        lines.append(f"| {row['label']} | {row['with_push']} | {row['final_motion_pass']} | {row['sustained_failure']} | "
                     f"{percent(initial['recovery_auc'])} → {percent(final['recovery_auc'])} | {row['passed']} |")
    lines.extend(["","开发门槛按各速度档检查，每点使用固定清单。记录学习率后核对实际 Adam，所有策略变化和失败行均保留。",
                  "", "| 环境与种子 | 壁钟秒 | 稳态收集加优化秒/更新 | 实测施力活跃步 | 最大实际力 N |",
                  "|---|---:|---:|---:|---:|"])
    for run in runs:
        force=run["verified_actual_force"]
        lines.append(f"| {run['label']} | {run['wall_seconds']:.1f} | {run['steady_update_seconds_median']:.3f} | "
                     f"{force['active_samples']:,} | {force['max_abs_force_N']:.2f} |")
    lines.extend(["","### 开发高幅值和同条件复跑","","| 种子 | a | 三档恢复且存活 | 平均峰值力 N | 平均绝对冲量 N·s |",
                  "|---:|---:|---|---:|---:|"])
    for observed in known[0]["strong_calibration"]:
        row=" / ".join(map(percent,observed["recovery_and_survival_by_speed"]))
        lines.append(f"| {observed['seed']} | {observed['amplitude']} | {row} | "
                     f"{observed['mean_force_N']:.2f} | {observed['mean_abs_impulse_Ns']:.3f} |")
    repeat=known[0]["warp_same_conditions_repeat"]
    if repeat:
        lines.append(f"\n同一权重和输入清单分别初始化，{repeat['matched_cases']} 个回合中 "
                     f"{repeat['success_flag_disagreement']} 个成功标记不同，{repeat['survival_flag_disagreement']} 个存活标记不同。")
    gate_file=ROOT/"results/v4_base_gate.json"
    if not accepted:
        lines.extend(["","开发配置未通过长期验收。正式对照未启动，因此 RQ2–RQ6 暂无来自 V4 的正式证据。"])
    elif not gate_file.exists():
        lines.extend(["","开发长期稳定性通过。新种子正式基础模型尚无完整验收结果。"])
    else:
        gate=load_json(gate_file)
        base_figure(gate)
        lines.extend(["",f"正式基础模型通过 {len(gate['eligible'])}/{len(gate['all_seeds'])}。所有训练种子记录均公开。",
                      "", "| 种子 | 无扰成功率 | 固定时域 RMSE | 合格 |","|---|---:|---:|---|"])
        for row in gate["rows"]:
            lines.append(f"| {row['seed']} | {percent(row['normal_success'])} | {row['normal_rmse']:.3f} | {row['motion_pass']} |")
        if not gate["passed"]:
            lines.extend(["","独立基础模型数量未达到预定最低要求，正式课程比较停止。"])
        else:
            formal(lines,gate)
    lines.extend(["","## 可重复性与适用边界","",
                  "重复仿真使用同一冻结条件。Warp 结果可能有浮点和数值差异，评价回合用于估计各训练种子自身的性能。"
                  "区间和组间对比按独立训练种子计算。"
                  "跨版本需限定为共同正幅值 1.5、3.0、4.5 后重算恢复 AUC。",
                  "", "[图表](../figures/) · [逐回合、成本和训练诊断](../results/)"])
    (ROOT/"report/REPORT_V4.md").write_text("\n".join(lines)+"\n")
    index(gate_file.exists(),(OUT/"primary_comparison.json").exists())


def index(accepted,formal_complete):
    rows=[
        "| ID | 问题和结论范围 | 源码与重算 | 实际证据 |",
        "|---|---|---|---|",
        "| V4-01 | 原权重、独立种子和实际生效配置 | [训练入口](../../go1study/rootcause_updates.py) · [复核](../../tools/v4_verify_runs.py) | [开发权重审计](../results/input_qualification.json) · [种子锁](../results/v4_seed_lock.json) · [全运行复核](../results/v4_run_verification.json) · [每分支配置与日志](../training/) |",
        "| V4-02 | 低学习率在 1,000 更新、四个开发分支上的通过范围 | [开发门槛](../../tools/v4_gates.py) · [独立 AUC 复算](../../tools/v4_public_recompute.py) | [门槛、逐回合与条件](../results/) · [开发曲线](../figures/01_development_stability.png) |",
        "| V4-03 | 强幅值经开发模型检查，且相同条件的 Warp 复跑可能有数值差异 | [冻结评估器](../../tools/v4_eval.py) | [冻结情形与其 SHA](../results/v4_manifests.json) · [开发逐回合](../results/v4/dev/) |",
        "| V4-04 | 实际施扰、C0 无扰和课程逻辑 | [课程](../../go1study/scheduler.py) · [账本](../../go1study/ledger.py) · [暴露复算](../../tools/v4_aggregate.py) | [每更新日志](../training/) · [完成回合暴露分布](../results/v4/summary/training_exposure.csv) |",
    ]
    if accepted:
        rows.append("| V4-05 | 所有新基础模型均保留，课程分叉使用事先定义的合格子集 | [基础验收](../../tools/v4_gates.py) | [原始种子与通过率](../results/v4_base_gate.json) · [逐回合](../results/v4/base/) |")
    if formal_complete:
        rows.append("| V4-06 | 主要和辅助的正式训练种子配对，研究结果受样本及工况限制 | [统计与重算](../../tools/v4_aggregate.py) | [正式逐回合](../results/v4/formal/) · [平均差和置信区间](../results/v4/summary/formal_paired_contrasts.csv) · [主比较](../results/v4/summary/primary_comparison.json) |")
        rows.append("| V4-07 | 真实训练暴露和速度上限与最终性能关联，关键帧来自配对真实轨迹 | [绘图和回放](../../tools/v4_report.py) | [数据及图表](../figures/) · [帧来源](../results/v4/summary/frame_provenance.json) |")
    (ROOT/"report/EVIDENCE_REVIEW.md").write_text("# 可追溯结论\n\n"+"\n".join(rows)+"\n")


def formal(lines,gate):
    cfg=load_json(SPEC)
    models=load_csv(OUT/"formal_models.csv")
    cells=load_csv(OUT/"formal_cells.csv")
    summary=load_json(OUT/"primary_comparison.json")
    groups=cfg["groups"]
    rows=load_csv(OUT/"formal_paired_contrasts.csv")
    lines.extend(["","## 正式评价","",
        f"共 {len(models)} 个模型和 {len(models)*440:,} 个正式回合。主指标为 3.0、4.5、6.0 幅值范围的恢复且存活 AUC。",
        "", "| 比较 | 强扰动 AUC 差（百分点） | 95% 配对区间（百分点） | 独立种子 |",
        "|---|---:|---:|---:|"])
    for row in rows:
        if row["metric"]=="strong_recovered_survived_auc":
            lines.append(f"| {row['comparison']} | {points(row['mean'])} | [{points(row['ci_low'])}, {points(row['ci_high'])}] | {row['n_seeds']} |")
    lines.append("")
    terminal=load_json(ROOT/"results/v4_formal_terminal.json")
    lines.append(f"\n预定 {terminal['planned_models']} 个模型，{terminal['evaluable_models']} 个有可评分最终权重。终态账本保留未完成或数值失败的原因。")
    if summary["n_seeds"]<cfg["minimum_eligible_seeds"]:
        lines.append("有效完整配对数低于预定最小种子数，主比较仅作描述。")
    elif summary["ci_low"]>0:
        lines.append("主比较的配对区间完全高于零，当前协议下 B2 的强扰动恢复且存活优于 B1。")
    elif summary["ci_high"]<0:
        lines.append("主比较的配对区间完全低于零，当前协议下 B2 的强扰动表现低于 B1。")
    else:
        lines.append("主比较的配对区间包含零，当前实验没有支持分速度课程的稳定优势。")
    lines.extend(["","正式范围同时报告无扰、粗糙地形和质量与摩擦分布外指标。"
        "共同强度上限允许的实际暴露仍可能不同，课程上限和幅值统计用于解释配对差而不能单独充当机制证据。",
        "[主指标可复算数据](../results/v4/summary/formal_models.csv) · [配对区间](../results/v4/summary/formal_paired_contrasts.csv)"])
    lines.extend(["","### RQ1–RQ6 的直接比较","",
                  "区间按同种子训练条件配对。以下同时保留常规运动与主指标，即使方向相反也分别报告。",
                  "", "| 问题 | 比较 | 对应指标 | 平均变化 | 95% 配对区间 | 种子数 |",
                  "|---|---|---|---:|---:|---:|"])
    for question,a,b,metric,title in (
        ("RQ1 长期微调","C0","BASE","normal_success","无扰成功率"),
        ("RQ1 运动质量","C0","BASE","normal_rmse","无扰 RMSE（m/s）"),
        ("RQ2 相对基础","B0","BASE","strong_recovered_survived_auc","强扰恢复且存活 AUC"),
        ("RQ2 相对等预算无扰","B0","C0","strong_recovered_survived_auc","强扰恢复且存活 AUC"),
        ("RQ3 自适应课程","B1","B0","strong_recovered_survived_auc","强扰恢复且存活 AUC"),
        ("RQ3 最弱速度档","B1","B0","worst_band_strong_recovered_survived_auc","每种子最弱档的强扰 AUC"),
        ("RQ4 分速度","B2","B1","strong_recovered_survived_auc","强扰恢复且存活 AUC"),
        ("RQ4 低速","B2","B1","low_strong_recovered_survived_auc","0.4 m/s 强扰 AUC"),
        ("RQ4 中速","B2","B1","mid_strong_recovered_survived_auc","0.8 m/s 强扰 AUC"),
        ("RQ4 高速","B2","B1","high_strong_recovered_survived_auc","1.2 m/s 强扰 AUC"),
        ("RQ5 平滑惩罚","B2","B3","strong_action_delta","强扰动作变化量"),
        ("RQ5 恢复","B2","B3","strong_recovered_survived_auc","强扰恢复且存活 AUC"),
        ("RQ5 跟踪","B2","B3","strong_rmse","强扰 RMSE（m/s）"),
        ("RQ5 姿态","B2","B3","strong_roll_rms","强扰横滚 RMS（度）"),
        ("RQ5 姿态","B2","B3","strong_pitch_rms","强扰俯仰 RMS（度）"),
        ("RQ6 最终能力","B2","BASE","strong_recovered_survived_auc","强扰恢复且存活 AUC"),
    ):
        evidence=next(r for r in rows if r["comparison"]==f"{a}-{b}" and r["metric"]==metric)
        raw=metric in {"normal_rmse","strong_action_delta","strong_rmse","strong_roll_rms","strong_pitch_rms"}
        def fmt(v):
            if v in (None,""):
                return "—"
            return f"{float(v):+.4f}" if raw else points(v)
        units="" if raw else " 个百分点"
        lines.append(f"| {question} | {a}−{b} | {title} | {fmt(evidence['mean'])}{units} | "
                     f"[{fmt(evidence['ci_low'])}, {fmt(evidence['ci_high'])}]{units} | {evidence['n_seeds']} |")
    motion=load_csv(OUT/"formal_long_run_motion.csv")
    lines.extend(["", "| 继续训练组 | 最终通过/训练种子 | 连续失败 | 某更新非有限 |",
                  "|---|---:|---:|---:|"])
    for group in ("C0","B0","B1","B2","B3"):
        sample=[x for x in motion if x["group"]==group]
        lines.append(f"| {group} | {sum(x['final_pass']=='True' for x in sample)}/{len(sample)} | "
                     f"{sum(bool(x['first_sustained_failure_update']) for x in sample)} | "
                     f"{sum(x['all_updates_finite']=='False' for x in sample)} |")
    lines.append("[完整中间检查点与首次退化位置](../results/v4/summary/formal_motion_checkpoints.csv) · "
                 "[相邻 KL、累计 KL、实际动作与长期稳定](../results/v4/summary/formal_long_run_motion.csv)")
    verification=load_json(ROOT/"results/v4_run_verification.json")
    actual_b2=[r for r in verification["runs"] if r["label"].startswith("B2_")]
    lines.extend(["","### B2 各档上界与同种子表现","",f"在 B2 的 {len(actual_b2)} 个完成运行中，"
                  f"{sum(r['beyond_common_cap'] for r in actual_b2)} 个形成过不同档的扰动上界。"
                  "上界为训练调度记录，差值为独立正式测试结果。观察两者能否随种子同向变化。样本量有限，关联仅供描述。",
                  "", "| 种子 | B1 最终上界 | B2 最终低/中/高上界 | B2 上界不同的更新数 | B2−B1 强扰 AUC 差（百分点） |",
                  "|---:|---:|---|---:|---:|"])
    b1={r["seed"]:r for r in verification["runs"] if r["label"].startswith("B1_")}
    differences=dict(zip(summary["seeds"],summary["seed_scores"]))
    for r in actual_b2:
        seed=r["seed"]
        caps=" / ".join(f"{v:.1f}" for v in r["final_caps"])
        comparator=f"{b1[seed]['final_caps'][0]:.1f}" if seed in b1 else "—"
        lines.append(f"| {seed} | {comparator} | {caps} | {r['split_cap_updates']} / {cfg['stage2_updates']} | {points(differences.get(seed))} |")
    course_settings=load_json(ROOT/"configs/study.json")["course"]
    same_schedules=[]
    usable_feedback=[]
    reached_cap=[]
    for seed in summary["seeds"]:
        histories=[]
        for name in ("B1","B2"):
            path=ROOT/"logs/diagnostic"/f"{name}_{seed}"/str(seed)/"course_updates.jsonl"
            histories.append([json.loads(row) for row in path.read_text().splitlines()])
        global_history,separate_history=histories
        same_schedules.append(all(x["caps"]==y["caps"] for x,y in zip(global_history,separate_history)))
        reached_cap.extend(r["iteration"] for r in separate_history if min(r["caps"])>=course_settings["maximum"])
        decisions=[r.get("decision") for r in separate_history]
        usable_feedback.extend(min(d["rates"]) for d in decisions if d and
                               min(d["seen"])>=course_settings["min_episodes"])
    if same_schedules and all(same_schedules):
        lines.extend(["",f"全部 {len(same_schedules)} 个配对种子的 B1、B2 在每次更新记录的上界完全相同。",
                      "本轮对比测到了两套调度规则在这一训练分布下的实际效果，尚未观测到上界分开后的效果。"])
    if usable_feedback:
        threshold=course_settings["raise_threshold"]
        raise_votes=sum(x>=threshold for x in usable_feedback)
        lines.append(f"B2 达到各档反馈样本下限的 {len(usable_feedback)} 次检查中，"
                     f"{raise_votes} 次的最低档成功率也达到 {percent(threshold)} 的调高阈值。"
                     f"这些有足量样本的检查最低档成功率为 {percent(min(usable_feedback))}。")
    if reached_cap:
        lines.append(f"B2 最早在第 {min(reached_cap)} 次更新记录到三档均等于精确上限 {course_settings['maximum']:.1f}。")
    lines.append("[B1/B2 每次更新的课程记录](../training/diagnostic/) · [课程实现](../../go1study/scheduler.py)")
    lines.extend(["","### 实际训练暴露及计算量","",
                  "暴露来自训练账本中的完成回合。以下档内均值用各合格训练种子等权，未接受到外力的回合不进冲量均值。",
                  "", "| 组 | 指令速度（m/s） | 实际受扰回合 | 绝对冲量（N·s/受扰回合） | 种子 |",
                  "|---|---:|---:|---:|---:|"])
    exposed=[r for r in load_csv(OUT/"training_exposure.csv") if int(r["amplitude_bucket"])>=0]
    for group in ("B1","B2"):
        for band,speed in enumerate(cfg["speed_bins"]):
            counts=[]
            impulses=[]
            for seed in gate["eligible"]:
                sampled=[r for r in exposed if r["label"]==f"{group}_{seed}" and int(r["band"])==band]
                total=sum(int(r["exposed"]) for r in sampled)
                if total:
                    counts.append(total)
                    impulses.append(sum(float(r["abs_impulse_Ns"]) for r in sampled)/total)
            if counts:
                lines.append(f"| {group} | {speed} | {sum(counts):,} | {mean(impulses):.3f} | {len(counts)} |")
    cost=load_json(ROOT/"results/v4_cost_receipt.json")
    lines.extend(["",f"记录的训练与 GPU 评价阶段共 {cost['total_allocated_gpu_hours']:.2f} GPU 小时。",
                  "[逐阶段实测用时、利用率与峰值显存](../results/v4_cost_receipt.json) · "
                  "[逐种子逐档实际暴露](../results/v4/summary/training_exposure.csv) · [对应恢复曲线](../figures/04_recovery_by_speed_and_amplitude.png)"])
    group_figure(models,groups)
    response_figure(cells,groups,cfg)
    paired_figure(models,summary)
    course_figure(gate["eligible"])
    exposure_figure(gate["eligible"])
    tradeoff_figure(models,groups)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--frames",action="store_true")
    args=p.parse_args()
    if args.frames:
        frames(load_json(ROOT/"results/v4_base_gate.json")["eligible"])
    else:
        report()


if __name__=="__main__":
    main()
