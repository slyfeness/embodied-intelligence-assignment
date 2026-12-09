"""Write the evidence-linked V7 report from locked raw-derived statistics."""
from collections import Counter
from pathlib import Path

from go1study.project import ROOT, load_json
from tools.v7_aggregate import ARMS, avg, groups
from tools.v7_capability import read_rows

RESULTS=ROOT/"results"
OUT=ROOT/"repo/v7/report/REPORT_V7.md"


def pct(x):
    return f"{100*x:.1f}%"


def pp(x):
    return f"{100*x:+.1f} 个百分点"


def main():
    summary=RESULTS/"summary"
    gates=load_json(summary/"gates.json")
    cap=read_rows(summary/"historical_capability.csv")
    paired=read_rows(RESULTS/"capability_audit/paired_motion_push_outcomes.csv")
    replay=read_rows(summary/"replay_window_failures.csv")
    checks=read_rows(summary/"repeatability.csv")
    controls=read_rows(summary/"controlled_metrics.csv")
    n_runs=len({(r["arm"],r["seed"]) for r in controls})
    exposure=read_rows(summary/"controlled_exposure.csv")
    sensitivity=read_rows(RESULTS/"learnability_analysis/sampling_saturation_analysis.csv")
    behavior=load_json(ROOT/"repo/v6/results/v6_formal_sampling_behavior.json")["records"]
    formal={int(r["update"]):r for r in sensitivity if r["arm"]=="D2" and r["seed"]=="11022" and float(r["lambda_"])==0}
    rows=[r for r in cap if r["band"]=="2"]
    historical={r["group"]:r for r in rows}
    high=[r for r in paired if r["group"]=="BASE" and r["speed_bin"]=="2"]
    seed_gap=gates["m1"]
    high_fails=[r for r in replay if float(r["amplitude"])==0 and r["observed_outcome"]!="passed"]
    failed_count=Counter(r["observed_outcome"] for r in high_fails)
    reps=sum(r["within_repeat_flip"]=="True" for r in checks)
    max_delta=max(float(r["exact_shape_rmse_diff"]) for r in checks)
    c0=gates["m3"]
    qualification=load_json(ROOT/"configs/v7_controls.json")
    d2=gates["d2"]
    if d2["add"]:
        assert any(r["arm"]=="D2" for r in controls)
    if c0["add_A1"]:
        assert any(r["arm"]=="A1" for r in controls)
    if gates.get("m4",{}).get("add_A2"):
        assert any(r["arm"]=="A2" for r in controls)
    lines=[
        "# Go1 V7｜运动能力瓶颈与能力感知任务采样",
        "",
        "[证据索引](../EVIDENCE_INDEX.md) · [实验计划](../EXPERIMENT_PLAN.md) · [源码审计](../CODE_AUDIT.md)",
        "",
        "## 1. 高速恢复的基础运动瓶颈",
        "",
        f"V6 的 35 个模型共 12,600 条平地记录。逐条验证检查点、冻结样例和 CSV 哈希后，得到 "
        f"{sum(int(r['n']) for r in paired):,} 个剂量对，正幅值分别与同一无扰样例配对。"
        f"五个 BASE 高速普通无扰任务成功率为 {pct(float(historical['BASE']['ordinary_no_push']))}，"
        f"严格无扰稳定窗为 {pct(seed_gap['base_high_strict'])}，低、中速严格窗平均为 {pct(seed_gap['base_low_mid_strict'])}。"
        f"原模型高速强扰 AUC 为 {pct(float(historical['BASE']['strong_auc']))}。",
        "",
        f"500 个无更新主回放中，高速无扰有 {len(high_fails)}/100 个回合未通过严格窗。以窗口内真实阈值区分，"
        f"速度单项超限 {failed_count['velocity_only']}、姿态单项超限 {failed_count['attitude_only']}、"
        f"两项均有超限 {failed_count['both_thresholds_crossed']}、物理跌倒 {failed_count['physical_fall']}、"
        f"数值异常 {failed_count['numerical']}。类别描述窗口内可见现象，两项超限表示至少各有越界。"
        f"同输入、同批宽的重复回放 {len(checks)} 对中，严格结果翻转 {reps} 对，最大固定时域 RMSE 差 {max_delta:.4f} m/s。"
        "另附主回放与重复小批次的对照，二者批宽不同。",
        "",
        "[历史分档](../results/summary/historical_capability.csv) · [回放失效分类](../results/summary/replay_window_failures.csv) · "
        "[重复回放](../results/summary/repeatability.csv) · [速度、姿态、施力时序](../figures/03_high_speed_traces.png)",
        "",
        "## 2. 匹配后的额外外力损失",
        "",
        "| 幅值 a，高速 BASE | 分母 | 两边成功 | 加扰失败 | 加扰反而成功 | 两边失败 | 净损失 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for amplitude in (.6,1.5,3.,4.5,6.):
        data=[r for r in high if float(r["amplitude"])==amplitude]
        total=lambda k:sum(int(r[k]) for r in data)
        n=total("n")
        lines.append(f"| {amplitude:g} | {n} | {total('both_pass')} | {total('loss')} | {total('reverse')} | {total('both_fail')} | {pp((total('loss')-total('reverse'))/n)} |")
    lines.extend(["","两边失败、反向通过和计划后未实际受推的失败都保留。按种子查看差异与随剂量变化，个别匹配翻转的成因无法从仿真确定。",
        "",
        "| V6 高速组 | 严格无扰窗率 | 强扰 AUC | 强扰净损失 | 无扰固定时域 RMSE m/s |",
        "|---|---:|---:|---:|---:|"])
    for name in ("BASE","B0","B1","B1-P","D0","D1","D2"):
        item=historical[name]
        lines.append(f"| {name} | {pct(float(item['strict_no_push']))} | {pct(float(item['strong_auc']))} | {pp(float(item['strict_no_push'])-float(item['strong_auc']))} | {float(item['fixed_rmse_no_push']):.3f} |")
    base=historical["BASE"]
    for arm in ("B1","D1","D2"):
        r=historical[arm]
        delta0=float(r["strict_no_push"])-float(base["strict_no_push"])
        deltaa=float(r["strong_auc"])-float(base["strong_auc"])
        lines.append(f"- {arm} 相对 BASE，严格无扰窗 {pp(delta0)}，强扰 AUC {pp(deltaa)}，额外净损失 {pp(delta0-deltaa)}。")
    lines.extend(["","[逐模型剂量配对](../results/capability_audit/paired_motion_push_outcomes.csv) · [失败分解](../results/capability_audit/failure_decomposition.csv) · [剂量图](../figures/04_incremental_push_loss.png)",
        "",
        "## 3. 可学习性评分和周期更新",
        "",
        f"D0、D1、D2 共 150 轮 × 576 个冻结测评回合。对每个单元使用三个预先锁定的划分并交换两半。"
        f"D0 有 {d2['positive_seed_majorities']}/5 个种子在六个拆分中多数为正，种子内中位 Spearman 再取中位为 "
        f"{d2['median_of_seed_medians']:.3f}。这是有限的方向证据。配额与实际施力有差异，策略也会跨速度与幅值迁移，"
        "相关系数只描述共享策略的随后变化。",
        "",
        f"D2/11022 在更新 300、400 分别为 {formal[300]['failures']}、{formal[400]['failures']} 个失败，"
        f"最大采样概率均为 {pct(float(formal[300]['concentration']))}。穷举一条二值结果改变，"
        f"两轮最大 TV 分别为 {float(formal[300]['flip_tv_max']):.3f}、{float(formal[400]['flip_tv_max']):.3f}。"
        "分数总量很低时，少量失败能显著改变归一化后的概率。V6 D2 各种子的 TV≥.05 轮数分别为 "
        + "、".join(f"{x['seed']} {sum(r['q_tv']>=.05 for r in x['rounds'])} 轮" for x in behavior) + "。"
        "离线平滑的 TV 与抽样区间已记录。少量种子实际频繁改变分布，另有些种子变化小。"
        "对动态课程未产生稳定优势的原因没有完成独立因果验证。",
        "",
        f"按预先锁定的开发门槛，D2 独立诊断分支 {'已纳入' if d2['add'] else '未纳入'}。"
        "历史 D2 的平均效应及不确定性继续沿用 V6 评估。",
        "",
        "[种子相关性](../results/learnability_analysis/per_seed_correlations.csv) · [有限样本敏感性](../results/learnability_analysis/sampling_saturation_analysis.csv) · "
        "[关联散点](../figures/05_learnability_future_progress.png) · [噪声敏感性图](../figures/06_probe_noise_sensitivity.png)",
        "",
        "## 4. 共享初始测评后的短程控制实验",
        "",
        "按预定规则，先查看原开发检查点的高速严稳缺口。"
        + "、".join(f"{r['seed']} {pp(r['gap'])}" for r in qualification["all_qualification"] if r["seed"] in (9021,9022))
        + "。缺口不足 20 个百分点时，按既定种子顺序转用符合条件的历史 BASE。"
        "被选中的旧 BASE 在 V7 只具有开发身份。",
        "",
        f"开发源为 {', '.join(str(r['seed']) for r in c0['c0_high_per_seed_changes'])}。"
        "每个开发源只有一份正式初始挑战探测。继承 Actor、Critic 与归一化后新建 Adam。4096 并行环境，24 步，"
        "固定学习率 3e-5，clip 0.2，5 epoch，4 minibatch。每模型 250 更新并在 0、100、250 次评价。"
        f"共 {n_runs} 个开发分支。第 0 次完整评价也按源共享，核对对应分支的权重和归一化一致后直接引用。"
        f"两个起点与各分支后续合计 {(2+2*n_runs)*360:,} 个实际评价回合。"
        "下表为 250 更新减 0 更新，速度档 1.2 m/s，每格先按同源计算。",
        "",
        "| 组 | 种子 | 无扰严格窗 | 强扰 AUC | 外力额外净损失 | 无扰 RMSE 变化 m/s | 强扰实际暴露回合 | 训练秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for (arm,seed), data in sorted(groups([r for r in controls if r["band"]=="2"],("arm","seed")).items()):
        by={int(r["update"]):r for r in data}
        delta=lambda k:float(by[250][k])-float(by[0][k])
        x=next(r for r in exposure if r["arm"]==arm and r["seed"]==seed and r["band"]=="2")
        lines.append(f"| {arm} | {seed} | {pp(delta('strict'))} | {pp(delta('strong_auc'))} | {pp(delta('strong_net_loss'))} | {delta('normal_rmse'):+.3f} | {x['strong_exposed']} | {float(x['wall_seconds']):.1f} |")
    alerts=sorted({f"{x['arm']}/{x['seed']}" for x in exposure if x["training_numerical_alert"]=="True"})
    lines.append("\n训练数值告警分支：" + ("、".join(alerts) if alerts else "无") + "。")
    cmp=[]
    high_final=[r for r in controls if r["band"]=="2" and r["update"]=="250"]
    for (seed,), data in sorted(groups(high_final,("seed",)).items()):
        arm={r["arm"]:r for r in data}
        cmp.append((seed,float(arm["D1"]["strong_auc"])-float(arm["D0"]["strong_auc"])))
    lines.extend([
        "",
        "静态采样 D1 相对 D0 的高速强扰 AUC 差分别为 "
        + "、".join(f"{s} {pp(v)}" for s,v in cmp) + "。两种开发源的短期观察保留全部结果。",
        "",
        f"仅增加无扰基础训练的 C0 平均高速严格窗变化 {pp(c0['mean_strict_change'])}，"
        f"强扰 AUC 变化 {pp(c0['mean_recovery_change'])}。受扰总恢复可随基础能力一起变化。"
        "配对净损失与正向损失、反向翻转分别留在逐档表，供区分独立抗扰变化。",
        "",
        "[原始评价](../results/controlled_training/) · [全速度 AUC](../results/summary/controlled_overall.csv) · [共享初始探测](../results/shared_initial_probes/) · "
        "[实际曝光](../results/summary/controlled_exposure.csv) · [控制曲线](../figures/07_controlled_training.png)",
        "",
        "## 5. 能力感知任务采样",
        "",
    ])
    if not c0["add_A1"]:
        lines.extend(["M3 的 C0 对照未达到本轮预定的基础训练效果门槛，因此本轮未执行 A1 或 A2 的研究级训练。"
            "新增的速度概率和条件无扰概率仅通过独立软件短跑。这轮诊断支持把高速严格稳定单独作为验证指标，"
            "训练资源重新分配的效益仍待后续证据。"])
    else:
        lines.append("M1 与 M3 触发 A1。A0 直接采用本轮 D1。A1 共享静态挑战分布，独立重新分配速度档。")
        for r in gates["m4"]["A1_minus_D1"]:
            lines.append(f"- {r['seed']}：A1 相比 D1 的高速严格窗 {pp(r['strict'])}，强扰 AUC {pp(r['strong_auc'])}。")
        if gates["m4"]["add_A2"]:
            lines.append("A1 未达到开发门槛，按预定规则补 A2。A2 在总无扰概率 .3 固定的条件下优先给弱档无扰机会。")
        else:
            lines.append("按预定开发门槛止于 A1。")
        lines.append("")
        lines.append("| 开发组 | 速度档 | 实际任务启动份额 | 该档计划无扰份额 | 相比 D1 严格窗 | 相比 D1 强扰 AUC | 相比 D1 外力净损失 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        last=[r for r in controls if r["update"]=="250"]
        for arm in ("D1","A1","A2"):
            if not any(r["arm"]==arm for r in last):
                continue
            for band in ("0","1","2"):
                r=[x for x in last if x["arm"]==arm and x["band"]==band]
                d=[x for x in last if x["arm"]=="D1" and x["band"]==band]
                exp=[x for x in exposure if x["arm"]==arm and x["band"]==band]
                delta=lambda k:avg(float(x[k]) for x in r)-avg(float(x[k]) for x in d)
                share=avg(float(x["start_share"]) for x in exp)
                no_force=avg(1-int(x["planned"])/int(x["starts"]) for x in exp)
                lines.append(f"| {arm} | {(.4,.8,1.2)[int(band)]} m/s | {pct(share)} | {pct(no_force)} | {pp(delta('strict'))} | {pp(delta('strong_auc'))} | {pp(delta('strong_net_loss'))} |")
        lines.append("")
        if gates["m4"]["A1_material_and_consistent"]:
            lines.append("A1 可作为下一轮独立正式实验的候选。当前两种开发起点的结果仍须用新训练种子复验。")
        else:
            a2_high=[x for x in last if x["arm"] in ("A1","A2") and x["band"]=="2"]
            comparisons=[]
            for (seed,), points in sorted(groups(a2_high,("seed",)).items()):
                item={x["arm"]:x for x in points}
                if set(item)=={"A1","A2"}:
                    d={k:float(item["A2"][k])-float(item["A1"][k]) for k in ("strict","strong_auc")}
                    comparisons.append(d)
                    lines.append(f"- {seed}，A2 相对 A1 的高速严格窗 {pp(d['strict'])}，强扰 AUC {pp(d['strong_auc'])}。")
            consistent=(len(comparisons)==2 and all(d["strict"]>=0 and d["strong_auc"]>=0 for d in comparisons)
                        and avg(d["strict"] for d in comparisons)>=.10-1e-12
                        and avg(d["strong_auc"] for d in comparisons)>=.05-1e-12)
            if consistent:
                lines.append("A2 的定向无扰机会可作为下一轮正式实验的候选，仍需独立种子与更长预算核验。")
            else:
                lines.append("本轮能力感知重分配暂不作为下一轮正式方法。低、中速结果、额外扰动损失和代价继续保留。")
        lines.append("[各速度档实际训练份额与性能](../figures/08_capability_sampling.png)")
    lines.extend(["","## 6. 结论范围","",
        "V6 固定条件的数据支持高中低速度档的严格稳定差异、小幅和强幅条件的配对结果分布，以及接近饱和时采样概率的敏感性。"
        "V7 的两个开发源控制了共享初始概率、预算、奖励和物理，能比较短程训练选择。"
        "控制实验样本为两个开发源，重复回放使用 Warp；推广到新种子、长期训练、其他仿真以及真机需要另行检验。",
        "",
        "[各开发判断的可复算条件](../results/summary/gates.json) · [完整数据与代码索引](../EVIDENCE_INDEX.md)",
    ])
    OUT.write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
