"""Build Go1 V6 figures and a measured report, including failed gate outcomes."""
from collections import defaultdict
import json
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from go1study.project import ROOT,load_json,write_json
from tools.v2_stats import dump,load_csv
from tools.v4_report import frames
from tools import v6_aggregate as agg

COLORS=("#3b6795","#bf6a40","#4c8265")
RESULT=ROOT/"results"


def save(fig,name):
    fig.savefig(ROOT/"figures"/name,dpi=160)
    plt.close(fig)


def audit_figure(audit):
    decisions=load_csv(audit/"feedback_bias_by_decision.csv")
    fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
    for i,arm in enumerate(("B1","B2")):
        rows=[d for d in decisions if d["arm"]==arm]
        for j,seed in enumerate(sorted({d["seed"] for d in rows},key=int)):
            values=[r for r in rows if r["seed"]==seed]
            for changed in (False,True):
                diffs=[100*float(r["complete_minus_accepted_equal_band"]) for r in values
                       if (r["gate_case"]=="True")==changed]
                ax.scatter(diffs,[j+(.16 if i else -.16)]*len(diffs),
                           marker="x" if changed else "o",color=COLORS[i],alpha=.7)
        ax.scatter([],[],label=arm,color=COLORS[i])
    ax.axvline(0,color=".25",linestyle=":")
    ax.set(yticks=range(6),yticklabels=sorted({d["seed"] for d in decisions},key=int),
           xlabel="Eventually observed minus accepted (percentage points), equal speed weights",
           ylabel="V5 training seeds",title="Completed V5 course decisions; x indicates a verified change of applied cap")
    ax.legend()
    save(fig,"01_feedback_bias.png")


def schedules(cohort):
    result={}
    for r in cohort:
        if r.get("complete",True):
            label,seed=r["label"],r["seed"]
            path=ROOT/"logs/diagnostic"/label/str(seed)/"sampling_decisions.json"
            if path.exists():
                result[label]=load_json(path)
    return result


def dev_figures(dev, tables):
    selected=[row for row in dev["mechanics"] if row["label"] in tables]
    if selected:
        fig,a=plt.subplots(1,len(selected),figsize=(12,5),layout="constrained",sharey=True,squeeze=False)
        for ax,row in zip(a[0],selected,strict=True):
            d=tables[row["label"]]
            cell=np.asarray([r["p"] for r in d]).reshape(len(d),9).T
            image=ax.imshow(cell,origin="lower",vmin=0,vmax=1,aspect="auto")
            ax.set(xticks=range(len(d)),xticklabels=[r["update"] for r in d],title=row["label"],
                   xlabel="PPO updates",yticks=range(9),
                   yticklabels=[f"{speed}, {level}" for speed in ("low","mid","high") for level in ("3–4","4–5","5–6")])
        fig.colorbar(image,ax=a.ravel().tolist(),label="Recovery and survival")
        save(fig,"02_task_success_heatmap.png")
        fig,axes=plt.subplots(len(selected),1,figsize=(11,6),layout="constrained",squeeze=False)
        for ax,r in zip(axes[:,0],selected,strict=True):
            d=tables[r["label"]]
            cells=np.asarray([q["scores"] for q in d])
            for b in range(3):
                for i in range(3):
                    ax.plot([r["update"] for r in d],cells[:,b,i],alpha=.65,color=COLORS[i],
                            linestyle=("-",":","--")[b],label=f"interval {i+1}" if b==0 else None)
            ax.set(ylabel="4p(1−p)",title=r["label"])
            ax.legend(ncol=3)
        save(fig,"03_learnability_by_update.png")
    fig,axes=plt.subplots(1,3,figsize=(13,5),layout="constrained",sharey=True)
    for ax,group in zip(axes,("D0","D1","D2"),strict=True):
        for label,d in tables.items():
            if not label.startswith(group+"_"):
                continue
            for i in range(3):
                ax.step([r["update"] for r in d]+[1000],
                        [r["applied_q"][i] for r in d]+[d[-1]["applied_q"][i]],
                        where="post",color=COLORS[i],alpha=.65,label=str(i+1) if label.endswith("9021") else None)
        ax.set(title=group,xlabel="PPO updates",ylabel="Challenge probability by interval")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend()
    save(fig,"04_challenge_probabilities.png")


def cost_exposure(roster,tables,dose):
    if dose:
        fig,axes=plt.subplots(1,3,figsize=(13,5),layout="constrained",sharey=True)
        groups=sorted({r["label"].split("_")[0] for r in dose})
        for i,ax in enumerate(axes):
            for group in groups:
                vals=[sum(int(r["exposed"]) for r in dose if r["label"].startswith(group+"_")
                          and int(r["speed_bin"])==i and int(r["interval"])==j) for j in (-1,0,1,2)]
                if sum(vals):
                    ax.plot(range(4),np.asarray(vals)/sum(vals),marker="o",label=group)
            ax.set(title=("Low","Middle","High")[i],xticks=range(4),xticklabels=["<3","3–4","4–5","5–6"],
                   xlabel="Amplitude interval",ylabel="Share of actual forced episodes")
        axes[-1].legend(ncol=2)
        save(fig,"05_actual_exposure.png")
    summaries=[]
    for r in roster:
        label,seed=r["label"],r["seed"]
        folder=(ROOT/"logs/base"/str(seed)) if label=="BASE" else ROOT/"logs/diagnostic"/label/str(seed)
        if not (folder/"receipt.json").exists():
            continue
        raw=load_json(folder/"receipt.json")
        probes=tables.get(label,[])
        costs=[d["probe"]["cost"] for d in probes]
        summaries.append(dict(label=label,group=r["group"],seed=seed,ppo_steps=raw["environment_steps"],
                              probe_steps=sum(e["actual_environment_steps"] for e in costs),
                              probe_measured_rows=sum(d["probe"]["planned_cases"] for d in probes),
                              used_episode_steps=sum(e["used_episode_steps"] for e in costs),
                              padding_steps=sum(e["parallel_padding_steps"] for e in costs),
                              unused_after_episode=sum(e["unused_after_episode"] for e in costs),
                              wall_seconds=raw["wall_seconds"],probe_seconds=sum(e["wall_seconds"] for e in costs),
                              probe_compile_seconds=sum(x["reset_lower_compile_seconds"]+x["step_lower_compile_seconds"]
                                                        for e in costs for x in e["lower_compile"]),
                              shared_peak_gpu_mib=max((e["shared_gpu_peak_mib"] or 0 for e in costs),default=0),
                              shared_gpu_util_mean=mean(e["shared_gpu_util_mean"] for e in costs
                                                        if e["shared_gpu_util_mean"] is not None) if any(
                                  e["shared_gpu_util_mean"] is not None for e in costs) else None))
    if summaries:
        (RESULT/"summary").mkdir(exist_ok=True)
        dump(RESULT/"summary/compute_cost.csv",summaries)
        names=sorted({r["group"] for r in summaries})
        base=[mean(r["ppo_steps"] for r in summaries if r["group"]==g)/1e6 for g in names]
        add=[mean(r["probe_steps"] for r in summaries if r["group"]==g)/1e6 for g in names]
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
        axes[0].bar(names,base,label="PPO")
        axes[0].bar(names,add,bottom=base,label="Probe, including padding and unused transitions")
        axes[0].set(ylabel="Mean environment steps (million)")
        axes[0].legend()
        wall=[mean(r["wall_seconds"] for r in summaries if r["group"]==g)/60 for g in names]
        probe=[mean(r["probe_seconds"] for r in summaries if r["group"]==g)/60 for g in names]
        axes[1].bar(names,[a-b for a,b in zip(wall,probe,strict=True)],label="Other run time")
        axes[1].bar(names,probe,bottom=[a-b for a,b in zip(wall,probe,strict=True)],label="Probe")
        axes[1].set(ylabel="Mean wall time per run (minutes)")
        axes[1].legend()
        save(fig,"12_training_and_probe_cost.png")
    return summaries


def formal_figures(models,cells,pairs):
    groups=list(dict.fromkeys(p["group"] for p in models))
    fig,axs=plt.subplots(1,3,figsize=(14,5),layout="constrained",sharey=True)
    for i,ax in enumerate(axs):
        for group in groups:
            values=[(x,mean(row["recovery_and_survival"] for row in cells if row["scene"]=="flat"
                             and row["group"]==group and row["band"]==i and row["a"]==x)) for x in (3,4.5,6)]
            ax.plot(*zip(*values),label=group,marker="o")
        ax.set(title=("Low","Middle","High")[i],xlabel="Amplitude",ylabel="Recovery and survival")
    axs[-1].legend(ncol=2)
    save(fig,"06_strong_recovery_curves.png")
    for key,name,title in ((agg.PRIMARY,"07_primary_auc.png","Strong-disturbance AUC"),
                           (agg.WORST,"08_weakest_speed.png","Lowest speed-band AUC per model")):
        fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
        for i,g in enumerate(groups):
            x=[m[key] for m in models if m["group"]==g]
            ax.scatter(i+np.linspace(-.12,.12,len(x)),x)
            ax.plot([i-.16,i+.16],[mean(x)]*2,color=".3")
        ax.set(xticks=range(len(groups)),xticklabels=groups,ylabel=title)
        save(fig,name)
    effects=[r for r in pairs if r["metric"]==agg.PRIMARY and r["n_seeds"]]
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    for i,r in enumerate(effects):
        x=100*r["mean"]
        ax.scatter([100*v for v in r["seed_scores"]],[i]*r["n_seeds"],color=".6")
        if r["ci_low"] is not None:
            ax.errorbar(x,i,xerr=[[x-100*r["ci_low"]],[100*r["ci_high"]-x]],fmt="o",color=COLORS[0],capsize=4)
    ax.axvline(0,color=".3",linestyle=":")
    ax.set(yticks=range(len(effects)),yticklabels=[r["comparison"] for r in effects],xlabel="Paired seed effect (points)")
    save(fig,"09_paired_effects.png")
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for group in groups:
        points=[r for r in models if r["group"]==group]
        ax.scatter([r["normal_rmse"] for r in points],[r[agg.PRIMARY] for r in points],label=group)
    ax.set(xlabel="Unperturbed speed RMSE (m/s)",ylabel="Strong-disturbance AUC")
    ax.legend()
    save(fig,"10_motion_vs_robustness.png")
    frames(sorted({p["seed"] for p in models}),namespace="v6",filename="11_paired_keyframes.png",arms=("B1","D2"))


def estimate(row):
    return "无配对值" if not row["n_seeds"] else (
        f"{100*row['mean']:+.2f} 个百分点" if row["ci_low"] is None else
        f"{100*row['mean']:+.2f} 个百分点，95% 配对区间 [{100*row['ci_low']:+.2f}, {100*row['ci_high']:+.2f}]")


def sampling_distribution(roster, stage):
    all_rows=[]
    numeric_rows=[]
    for label,points in schedules(roster).items():
        for p in points:
            probe=p["probe"]
            all_rows.append({"cohort":stage,"label":label,"seed":probe["seed"],"after_ppo_update":p["update"],
                             "sampling_version":p["version"],"applied_q":p["applied_q"],"rho":p["rho"],
                             "applied_frontier_cap":p["applied_cap"],"candidate_q":p.get("q"),
                             "speed_interval_p":p.get("p"),"per_speed_interval_score":p.get("scores"),
                             "b1p_speed_frontier":p.get("frontier_p"),"tv_from_zero":p["tv_from_zero"],
                             "planned_probe_episodes":probe["planned_cases"],"policy_sha256":probe["policy_sha256"],
                             "episode_source":f"../probes/{label}/{p['update']:04d}/episodes.csv"})
            if p["update"]==0:
                numeric_rows.append(all_rows[-1])
    if all_rows:
        out=RESULT/"sampling_distribution"
        out.mkdir(exist_ok=True)
        dump(out/f"{stage}.csv",all_rows)
        cal=RESULT/"calibration"
        cal.mkdir(exist_ok=True)
        dump(cal/f"{stage}_initial_probe.csv",numeric_rows)


def motion_and_finiteness(models, numerical):
    d2=[r for r in models if r["group"]=="D2"]
    b1=[r for r in models if r["group"]=="B1"]
    passed=lambda rows: sum(str(r["motion_pass"])=="True" for r in rows)
    return (f"按各速度档的原门槛，D2 有 {passed(d2)}/{len(d2)} 个最终策略通过，B1 为 {passed(b1)}/{len(b1)}。"
            f"正式评价记录 {numerical} 个数值异常回合。全部预定回合仍在分母中。")


def measured_cost(cost):
    d2=[r for r in cost if r["group"]=="D2"]
    if not d2:
        return ""
    probe=sum(float(r["probe_seconds"]) for r in d2)
    total=sum(float(r["wall_seconds"]) for r in d2)
    return f"D2 的测评平均耗时 {probe/60/len(d2):.2f} 分钟，占完整训练墙钟时间的 {100*probe/total:.1f}%。"

def report():
    audit=RESULT/"feedback_audit"
    m0=load_json(audit/"audit_gate.json")
    audit_figure(audit)
    source_audit=load_csv(audit/"feedback_bias_by_decision.csv")
    discarded=load_csv(audit/"expired_feedback.csv")
    picked=max((r for r in source_audit if r["gate_case"]=="True"),
               key=lambda r:float(r["max_absolute_relevant_delta"]))
    expired_count=sum(int(e["expired"]) for e in discarded)
    expired_successes=sum(int(e["successes"]) for e in discarded)
    path=RESULT/"v6_mechanism_gate.json"
    dev=load_json(path) if path.exists() else None
    lines=["# Go1 V6｜可学习性引导的扰动课程采样","",
           "[实验协议](../EXPERIMENT_PLAN.md) · [算法](../ALGORITHM.md) · [证据索引](../EVIDENCE_INDEX.md)","",
           "## V5 反馈偏差","",
           f"复算 {m0['runs']} 个运行与 {m0['true_decisions']} 次有效课程决定。无右截断且改变实际上界的决定有 "
           f"{m0['qualifying_decisions']} 次。满足重复变化条件的独立种子为 {m0['triggered_seeds']}。"
           f"{m0['censored_decisions']} 次决定有潜在前沿右截断，排除于触发判据。"
           f"过期的前沿回合共 {expired_count:,} 个，其中 {expired_successes:,} 个恢复且存活。"
           f"最大已确认门槛跨越之一发生在 {picked['arm']} 种子 {picked['seed']} 的第 {picked['update']} 次更新，"
           f"原接纳成功率为 {picked['accepted_rates']}，后来补齐的启动群体为 {picked['full_observed_rates']}，"
           f"实际与回顾上界分别为 {picked['applied_next']}、{picked['retrospective_next']}。",
           "该比较用实际继续训练中后来完成的回合，策略随训练更新。V6 保留 B1，并加入同时改变测评方式和调度节奏的 B1-P。",
           "[原始账本索引和审计表](../results/feedback_audit/) · [反馈偏差图](../figures/01_feedback_bias.png)","",
           "## 冻结测评与开发验收",""]
    roster=[]
    if dev:
        roster=dev["records"]
        tables=schedules(roster)
        sampling_distribution(roster,"development")
        dev_figures(dev,tables)
        initial_cells=[float(x) for label,d in tables.items() if label.startswith("D2_") for speed in d[0]["p"] for x in speed]
        if initial_cells:
            lines.extend([f"D2 的第 0 轮共有 {len(initial_cells)} 个速度×扰动单元。"
                          f"其中 {sum(0<p<1 for p in initial_cells)} 个出现过成功和失败，"
                          f"成功率范围 {min(initial_cells):.1%}–{max(initial_cells):.1%}。"
                          "逐轮 Wilson 区间和每档评分保留在逐轮记录，单个高分只表达当前成功率接近中段。",""])
        lines.append(f"开发门槛 {'通过' if dev['passed'] else '未通过'}。D2 运动和数值稳定性 {dev['stable']}，采样激活 {dev['activated']}。")
        lines.append("")
        lines.extend(["| D2 种子 | TV≥0.05 轮次 | 真实采样和实际曝光随之变化的轮次 | 最大 TV |",
                      "|---|---:|---:|---:|"])
        for d in dev["mechanics"]:
            lines.append(f"| {d['seed']} | {d['threshold_rounds']} | {d['exposure_linked_rounds']} | {max(r['q_tv'] for r in d['rounds']):.4f} |")
        lines.extend(["","[开发验收明细](../results/v6_mechanism_gate.json) · [冻结测评逐回合](../results/probes/)",""])
        if not dev["passed"]:
            lines.extend(["未满足开发门槛，按冻结协议停止正式比较。可学习性分数衡量困难任务的当前表现区间，开发数据能检验采样响应与运动稳定性。D2 对 D0、D1、B1 的正式抗扰收益本轮未测。",""])
    else:
        lines.append("开发验收尚未完成。正式实验未生成可汇报结论。")
    base_path=RESULT/"v6_base_gate.json"
    if base_path.exists():
        base=load_json(base_path)
        lines.extend(["", "## 正式基础策略资格","",
                      f"共训练 {len(base['all_seeds'])} 个预先锁定的 BASE，{len(base['eligible'])} 个通过资格；"
                      f"合格种子为 {base['eligible']}。全部失败权重和逐回合结果保留。",""])
        for row in base["rows"]:
            if row["motion_pass"] or "motion" not in row:
                continue
            seed=row["seed"]
            path=RESULT/"v6/base/BASE"/str(seed)/"0850_flat.csv"
            raw=load_csv(path)
            for b in row["motion"]["failed_bands"]:
                band=[r for r in raw if int(r["speed_bin"])==b]
                rmse=mean(float(r["fixed_horizon_rmse"]) for r in band)
                survival=mean(r["survived"]=="True" for r in band)
                track=mean(float(r["tracking_reward_full_horizon"]) for r in band)
                lines.append(f"- 种子 {seed}，{'低中高'[b]}速档。RMSE {rmse:.3f} m/s，存活率 {survival:.1%}，"
                             f"跟踪得分 {track:.3f}。")
        lines.extend(["","[资格账本](../results/v6_base_gate.json) · [独立基础评价](../results/base/)"])
    terminal=RESULT/"v6_formal_terminal.json"
    if terminal.exists():
        official=load_json(terminal)
        roster=official["records"]
        sampling_distribution(roster,"formal")
        models,cells,pairs=agg.run()
        formal_figures(models,cells,pairs)
        primary=next(r for r in pairs if r["primary"])
        if primary["n_seeds"]<4:
            verdict="主比较的可评配对不足四个，结果仅作描述。"
        elif primary["ci_low"]>0:
            verdict="主比较支持 D2 在本轮仿真中优于 B1。"
        elif primary["ci_high"]<0:
            verdict="主比较支持 D2 在本轮仿真中低于 B1。"
        else:
            verdict="主比较区间跨零，本轮未建立 D2 相对 B1 的稳定优势。"
        lines.extend(["","## 正式评价","",verdict,"",
                      f"计划最终模型 {official['planned_models']} 个，完成正式评价 {len(models)} 个，共 {len(models)*440:,} 个预定回合。",
                      "主比较为同训练种子的 D2−B1 强扰 AUC。配对区间以独立训练种子为单位。强扰和最弱档的辅助比较按同一家族报告 Holm 校正 p 值。",
                      "", "| 比较 | 指标 | 效应与区间 | 配对种子 | Holm p |","|---|---|---|---:|---:|"])
        for r in pairs:
            if r["metric"] in (agg.PRIMARY,agg.WORST):
                adj="—" if r["p_value_holm"] is None else f"{r['p_value_holm']:.4g}"
                lines.append(f"| {r['comparison']} | {'强扰 AUC' if r['metric']==agg.PRIMARY else '最弱档 AUC'} | {estimate(r)} | {r['n_seeds']} | {adj} |")
        for comparison,question in (("D2-D0","相对均匀挑战采样"),("D2-D1","周期更新相对只用初始评分"),
                                    ("D2-B1","相对传统全局课程")):
            by_question=next(r for r in pairs if r["comparison"]==comparison and r["metric"]==agg.PRIMARY)
            lines.extend(["",f"{question}的强扰 AUC 差为 {estimate(by_question)}。"])
        exposed=RESULT/"v6_formal_sampling_behavior.json"
        if exposed.exists():
            e=load_json(exposed)
            lines.extend(["",f"正式续训已核对 {e['paired_native_probe_rows']:,} 个跨方法配对测评回合。"
                          "D2 各种子达到 TV≥0.05 的轮数与确认实际曝光变化的轮数如下。",
                          "", "| 种子 | TV 达标轮数 | 施力和采样联动轮数 |", "|---|---:|---:|"])
            for row in e["records"]:
                lines.append(f"| {row['seed']} | {row['threshold_rounds']} | {row['exposure_linked_rounds']} |")
            lines.extend(["","[正式采样核对](../results/v6_formal_sampling_behavior.json)"])
        normal=next(r for r in pairs if r["comparison"]=="D2-B1" and r["metric"]=="normal_rmse")
        numeric=sum(load_json(f)["nonfinite_evaluation_episodes"] for f in
                    (RESULT/"v6/formal").glob("*/*/*_*.json"))
        if normal["n_seeds"]:
            lines.extend(["",f"D2−B1 平地无扰速度 RMSE 平均差为 {normal['mean']:+.4f} m/s。",
                          motion_and_finiteness(models,numeric),
                          "三个训练课程的采样幅值和实际施力分布均可逐回合复核。D2、D1、D0 控制允许范围和预计挑战比例，所接触的实际扰动分布仍随采样策略而变。",
                          "[逐模型和配对表](../results/summary/) · [正式逐回合评价](../results/formal/) · [正式训练终态](../results/v6_formal_terminal.json)"])
    tables=schedules(roster)
    stage="formal" if terminal.exists() else "development"
    dose=[row for f in sorted((RESULT/"training_exposure"/stage).glob("*_bins.csv")) for row in load_csv(f)]
    cost=cost_exposure(roster,tables,dose)
    if cost:
        active=[r for r in cost if r["probe_steps"]]
        if active:
            lines.extend(["","## 计算成本","",
                          f"有测评的分支实际均值为 {mean(r['probe_steps'] for r in active):,.0f} 个额外环境步，"
                          f"占 PPO 步数的 {100*mean(r['probe_steps']/r['ppo_steps'] for r in active):.2f}%。"
                          "账本分列完整预定回合、占位环境和自动重置后的未用步，并记录编译、实测墙钟和整卡显存。",
                          measured_cost(active),
                          "[成本表](../results/summary/compute_cost.csv) · [实际训练曝光分布](../results/training_exposure/)"])
    lines.extend(["","本结论适用于本轮仿真、速度范围和冻结扰动幅值。可学习性评分反映当前难度，潜在的边际训练收益由正式组间对照估计。"])
    (ROOT/"report/REPORT_V6.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report()
