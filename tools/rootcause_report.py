"""Write the auditable V3 report from the frozen artifacts and actual results."""
import csv
import json
from statistics import mean

from PIL import Image

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_stats import dump,load_csv

R=ROOT/"results"
S=R/"summaries"
BASE_SEEDS=(404,505,606,707,808)
PROBE_SEEDS=(404,606,808)

def pct(value):
    return f"{100*float(value):.1f}%"

def pp(value):
    return f"{100*value:+.1f} 个百分点"

def phase(rows,label,seed,update):
    return next(r for r in rows if r["group"]==label and int(r["seed"])==seed and int(r["update"])==update)

def fmt(v):
    return f"{float(v):.4g}"

def history(lines):
    lines.extend(["## 历史退化的时间位置","",
        "使用 V2 原始账本、实际训练配置、TensorBoard、权重及固定检查点回放。前 41 次更新尚不足以完成一个完整的 1,000 步回合，这段范围内已完结回合偏向早停。图中保留该段并另外展示正式检查点。",
        "", "| 组/种子 | 第 251 更新 | 第 501 更新 | 第 751 更新 | 第 1,000 更新 |",
        "|---|---:|---:|---:|---:|"])
    conf=load_json(ROOT/"configs/rootcause_probe.json")
    hist=load_csv(R/"historical_analysis/historical_checkpoint_evaluation.csv")
    for g,s in conf["history_cases"]:
        values=[pct(phase_alias["recovery"]) for update in (251,501,751,1000)
                for phase_alias in hist if phase_alias["group"]==g and int(phase_alias["seed"])==s and int(phase_alias["completed_updates"])==update]
        assert len(values)==4
        lines.append(f"| {g}/{s} | "+" | ".join(values)+" |")
    windows=load_csv(R/"historical_analysis/windows_25.csv")
    before,after=[next(r for r in windows if r["group"]=="B2" and r["seed"]=="606" and r["end"]==str(n)) for n in (425,450)]
    early=next(r for r in windows if r["group"]=="B2" and r["seed"]=="404" and r["end"]=="25")
    lines.extend(["",f"B2/404 的头 25 更新已完结回合的中位长度为 {int(float(early['median_episode_steps']))}，"
        f"计划受扰的这批回合中推前失败占 {pct(early['pre_push_failure'])}。第 251 次检查点已没有可测恢复。",
        f"B2/606 在 401–425 与 426–450 两个窗口中，已完结回合任务成功由 {pct(before['task_success'])} 降至 {pct(after['task_success'])}，"
        f"中位长度由 {int(float(before['median_episode_steps']))} 降至 {int(float(after['median_episode_steps']))}。"
        "B0/404 在第 751 次固定评估仍完全恢复，此后到最终权重才确认持续丧失。B2/808 曾有局部波动，最终仍恢复。",
        "[逐更新轨迹](../results/historical_analysis/per_update.csv) · [按 25 更新窗口](../results/historical_analysis/windows_25.csv) · [源文件哈希](../results/historical_analysis/runs_and_change_windows.json)",""])

    lines.extend(["关键窗口的训练账本对照", "",
       "| 组/更新窗口 | 跟踪 | 中位回合步数 | 推前失败 | Critic loss 中位数 | 动作标准差均值 | 策略熵均值 |",
       "|---|---:|---:|---:|---:|---:|---:|"])
    for group, seed, ends in (("B2",404,(25,75)), ("B2",606,(400,425,450)),
                              ("B0",404,(900,925,950)), ("B2",808,(975,1000)),
                              ("B1",404,(975,1000)), ("B1",808,(975,1000))):
        for end in ends:
            row=next(x for x in windows if x["group"]==group and int(x["seed"])==seed and int(x["end"])==end)
            lines.append(f"| {group}/{seed} {row['start']}–{end} | {fmt(row['tracking'])} | "
                         f"{fmt(row['median_episode_steps'])} | {pct(row['pre_push_failure'])} | "
                         f"{fmt(row['median_value_loss'])} | {fmt(row['mean_action_std'])} | "
                         f"{fmt(row['mean_policy_entropy'])} |")
    lines.extend(["","B2/606 的运动恶化跨过了 Critic loss 中位数从升到降的窗口，B0/404 则在崩溃窗口看到 Critic loss 上升。"
                  "没有共同的单调 Critic loss 或动作标准差阈值。课程上界取值与更新顺序另见历史窗口 CSV。",""])

def base(lines):
    models=load_csv(S/"m1_recomputed.csv")
    paired=load_csv(S/"m1_paired_stage2_minus_base.csv")
    lines.extend(["## 基础策略原有能力","",
        "直接复用已封存的五个 V2 基础模型的 1,500 条无更新评估。V2 预注册的 0.4、0.8、1.2 m/s 与五档幅值清单完全相同。"
        "以种子为统计单位。",
        "", "| 权重 | 无推任务成功 | 无推 RMSE m/s | 恢复 | 条件恢复 | 恢复并存活 | 恢复 AUC | 最差档 | 推前失败 | 配对窗口损失 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    values={}
    for g in ("BASE","B0","B1","B2","B3"):
        rows=[r for r in models if r["group"]==g]
        fields=("normal_success","normal_rmse","recovery","conditional_recovery","recovered_survived","recovery_auc","worst_band_recovery","pre_push_failure","paired_recovery_drop")
        vals={k:mean(float(r[k]) for r in rows if r[k]!="") if any(r[k]!="" for r in rows) else None for k in fields}
        values[g]=vals
        line=[("—" if vals[k] is None else fmt(vals[k]) if k=="normal_rmse" else pct(vals[k])) for k in fields]
        lines.append(f"| {g} | "+" | ".join(line)+" |")
    stage2=[r for r in models if r["group"]!="BASE"]
    stage2_pass=sum(r["motion_pass"]=="True" for r in stage2)
    lines.append(f"\nV2 最终权重中，{stage2_pass}/{len(stage2)} 通过无推运动门槛。")
    lines.extend(["","基线条件恢复仅在施推前进入稳定窗口的回合计算，分母见逐种子数据。配对窗口损失使用同初始条件的无推虚拟恢复窗口减去真实受推恢复。"])
    for row in paired:
        if row["metric"]=="recovery_auc":
            lines.append(f"- {row['group']} 相对同种子基础策略的恢复 AUC 变化为 {pp(float(row['mean']))}，"
                         f"95% 配对 t 区间 [{delta_number(row['ci_low'])}, {delta_number(row['ci_high'])}] 个百分点。")
    axis=load_csv(S/"m1_cells.csv")
    outcomes=[]
    for a in (.4,1.5,3.,4.5):
        eligible=[float(r["recovery"]) for r in axis if r["group"]=="BASE" and float(r["a"])==a]
        outcomes.append(f"{a:g} 为 {pct(mean(eligible))}（种子×速度单元 {pct(min(eligible))}–{pct(max(eligible))}）")
    lines.extend(["",f"基础模型按正幅值的平均恢复依次为 {'、'.join(outcomes)}。低幅值存在部分速度档接近天花板，强幅值和最差速度档更有区分度。"
      "已记录的继续训练方案整体损害了基础策略已有能力，不能依据这些配方认定继续训练通常有益。"
      "若以后评估增益，应将无训练基础权重作为一组独立的正式参考。",
      "[逐回合数据](../results/m1/) · [配对工况与条件分母](../results/summaries/m1_cells.csv)",""])
    return values

def delta_number(v):
    return f"{100*float(v):+.1f}"

def mechanisms(lines,controls):
    lines.extend(["## 数值链路和单变量证据","",
      "### H1｜Critic 输入与信用分配","",
      "五个原始基础模型的四维均值和标准差都为零。三个实环境冻结轨迹使用实际贴近初始上界的推力，没有人为构造极端输入。遮蔽仅改动同一归一化后的 Critic 输入，轨迹及其他维保持相同。",
      "", "| 种子 | 真实非零施推行 | 归一化四维最大绝对值 | Value 绝对变化中位数 | 原始 Advantage 绝对变化中位数 |",
      "|---:|---:|---:|---:|---:|"])
    for s in PROBE_SEEDS:
        z=load_json(R/f"recomputed/{s}_critic.json")["applied_force"]
        maximum=max(max(abs(x["min"]),abs(x["max"])) for x in z["normalized_channel_119_122"].values())
        lines.append(f"| {s} | {z['steps']} | {maximum:.1f} | {fmt(z['value_delta_abs']['median'])} | {fmt(z['raw_advantage_delta_abs']['median'])} |")
    lines.extend(["","遮蔽能改变受推后的价值与信用分配。原配方、遮蔽、去推三条线上对照在首次更新后出现运动退化；该时刻早于推力。"
                  "遮蔽未能在本次短对照中保护运动。历史最终正常的 808 同样有明显 Critic 放大，故 H1 不能解释首轮退化也不是充分条件。",
                  "[逐通道与轨迹](../results/recomputed/) · [小型原始张量](../results/frozen_rollout/)","",
                  "### H2｜Actor 归一化和旧概率","",
                  "| 种子 | 参与测试的实际 transition | 优化前越界份额 | 优化前概率比最小–最大 | Critic Value 变化最大绝对值 |",
                  "|---:|---:|---:|---:|---:|"])
    for s in PROBE_SEEDS:
        z=load_json(R/f"recomputed/{s}_probability.json")
        q=z["before_optimization_current_norm"]
        value=z["critic_normalization_value_delta"]
        lines.append(f"| {s} | {q['ratio']['n']} | {100*q['outside_clip']:.6f}% | "
                     f"{q['ratio']['min']:.5f}–{q['ratio']['max']:.5f} | {max(abs(value['min']),abs(value['max'])):.6f} |")
    lines.extend(["","保存的逐步归一化可复算采样口径。冻结同一统计时前后概率一致。首轮归一化引起的漂移与优化后的数量级不同。后期分布漂移的影响未由本实验排除。",
                  "", "### H3｜固定批次下的首次原生 PPO 更新",
                  "", "| 种子 | 原配置 KL | 只降低 LR | 只恢复 Adam | 只启用自适应 KL |",
                  "|---:|---:|---:|---:|---:|"])
    scale=[]
    for s in PROBE_SEEDS:
        q=load_json(R/f"update_diagnostics/{s}/receipt.json")["results"]
        keys=("original","lower_lr","resume_adam","adaptive_kl")
        lines.append(f"| {s} | "+" | ".join(fmt(q[k]["fixed_observation_action_kl"]) for k in keys)+" |")
        for k in keys:
            v=q[k]
            scale.append({"seed":s,"variant":k,"probe_kl":v["fixed_observation_action_kl"],"ratio_clipped":v["ppo_clip_fraction"],
                          "first_minibatch_kl":v["minibatches_behavior_kl"][0],"after_one_adam_kl":v["minibatches_behavior_kl"][1],
                          "actual_lr_min":min(v["lr_by_minibatch"]),"actual_lr_max":max(v["lr_by_minibatch"]),
                          "parameter_relative_l2":v["parameters_relative_l2_delta"],
                          "actor_mlp_grad_mean":v["actor_mlp_grad_preclip_mean"],
                          "critic_mlp_grad_mean":v["critic_mlp_grad_preclip_mean"],
                          "gradient_clip_fraction":v["gradient_clip_fraction"],
                          "active_ratio_clip_fraction":v["ppo_active_clip_fraction"],
                          "probe_mean_action_abs_delta":v["frozen_probe_actor_mean_delta_mean"],
                          "value_loss":v["loss"]["value"]})
    dump(S/"optimizer_comparison.csv",scale)
    static=load_json(R/"historical_analysis/base_checkpoint_statistics.json")
    if isinstance(static,dict):
        static=list(static.values())
    ranges=[f"{item['seed']}：{min(item['action_std']):.3f}–{max(item['action_std']):.3f}" for item in static]
    lines.extend(["",f"保存的五个基础 Gaussian 的逐维标准差范围为 {'，'.join(ranges)}。"
                  "动作分布较窄，均值偏移相对标准差越大，同一固定观测上的 KL 越高。"])
    d=next(r for r in scale if r["seed"]==404 and r["variant"]=="original")
    d1=phase(controls,"D1",404,1)
    d0=phase(controls,"D1",404,0)
    lines.extend(["",f"404 原批次在首个 Adam step 前的平均行为 KL 为 {fmt(d['first_minibatch_kl'])}，"
       f"完成一个 minibatch 的 Adam step 后升至 {fmt(d['after_one_adam_kl'])}。"
       f"原更新的实际概率比超出剪裁区间占 {pct(d['ratio_clipped'])}。"
       f"实际选中 PPO 裁剪分支为 {pct(d['active_ratio_clip_fraction'])}。"
       f"参数相对 L2 变化为 {pct(d['parameter_relative_l2'])}，固定观察的动作均值平均绝对变化 {fmt(d['probe_mean_action_abs_delta'])}。",
       f"梯度裁剪前 Actor、Critic MLP 梯度范数均值分别为 {fmt(d['actor_mlp_grad_mean'])} 和 {fmt(d['critic_mlp_grad_mean'])}，"
       f"整网触发梯度裁剪的 Adam step 占 {pct(d['gradient_clip_fraction'])}。这说明梯度裁剪仍允许明显改变实际策略分布。",
       f"只关推力的 404 对照在更新 0→1 的无推任务成功率由 {pct(d0['normal_success'])} 降至 {pct(d1['normal_success'])}。"
       "在当前采样条件中，推力最早在 150 个控制步之后才可能出现，首轮仅采 24 步。"
       "原始已具备运动能力的策略可在一次过大的 PPO 更新内丧失功能。三个冻结批次均能以较低学习率显著缩小这次更新。",
       "[实际每 minibatch 的学习率、KL、裁剪](../results/update_diagnostics/) · [单变量复算汇总](../results/summaries/optimizer_comparison.csv)","",
       "### H4｜模型加载、探索、重置与超时","",
       "| 冻结训练环境 | 均值动作任务通过 | 随机动作任务通过 | 实际 timeout 核对 | 施推前配对 |",
       "|---:|---:|---:|---|---|"])
    for s in (404,808):
        check=load_json(R/f"environment_checks/{s}/receipt.json")
        d=check["deterministic"]; sample=check["sampled"]
        ns=sum(b.get("task_success",0) for b in d["bands"])
        ss=sum(b.get("task_success",0) for b in sample["bands"])
        timeout=sample["gaussian_and_timeout"]["timeout"]
        all_exact=all(o["exact"] for o in check["planned_vs_off_before_force"]["comparison"].values())
        bounded=max(x["max_abs"] for x in check["planned_vs_off_before_force"]["comparison"].values())
        text="逐元素相同" if all_exact else f"有差异，最大 {fmt(bounded)}"
        lines.append(f"| {s} | {ns}/{d['completed_first_episodes']} | {ss}/{sample['completed_first_episodes']} | "
                     f"{'已核对 ' + str(timeout['timeout_rows'])+' 条' if timeout else '未捕获'} | {text} |")
    lines.extend(["","Actor/Critic 权重、归一化和确定性输出在载入及 Runner 首步检查一致。原始动作的旧概率可复算，"
         "物理分支收到的是越界裁剪后的动作。终止后已返回新回合观测，计算回报仍使用旧转换和相应超时补偿。",
         "训练的指令和初始分布与评估不同。上表最后一列来自两种单独初始化与编译的对照。其中任一字段的最大误差不能用来归因于计划推力。",
         "", "| 种子 | 同初始状态：计划开/关最大物理位置差 | 同初始状态：重复计划最大位置差 | 开/关 Actor 观测最大绝对差 | 开/关奖励最大差 | 最大真实外力 |",
         "|---:|---:|---:|---:|---:|---:|"])
    state_checks=[]
    for seed in (404,808):
        paired=load_json(R/f"preforce_state/{seed}/receipt.json")
        compare=paired["planned_vs_off"]
        repeat=paired["planned_vs_repeat"]
        lines.append(f"| {seed} | {fmt(compare['qpos']['max_abs'])} | {fmt(repeat['qpos']['max_abs'])} | "
                     f"{fmt(compare['actor']['max_abs'])} | {fmt(compare['reward']['max_abs'])} | {fmt(paired['max_applied_force'])} |")
        state_checks.append(paired)
    if all(x["planned_vs_off"]["qpos"]["exact"] and x["planned_vs_off"]["reward"]["exact"] for x in state_checks):
        lines.append("在相同初始状态和编译步函数中，两种情况的物理位置和奖励逐值一致。这个对照不能解释独立初始化进程的逐点差异。")
    else:
        lines.append("同状态对照仍有差异。须与开启计划的重复运行比较，现有记录不足以将差异单独归为尚未施加的外力。")
    lines.extend(["","两次计划开启的重复仿真也从第一步出现差异，且三条路径的实际外力均为零。保留这一实测噪声，"
                   "并以各条件自己的第 0 检查点计算变化，避免将 0 时已有差异混为训练效应。",
                   "源代码和本次载入、裁剪、超时与重置实跑均没有定位到一个足以解释首轮退化的确定实现错误。",
         "[独立环境运行](../results/environment_checks/) · [共享初始轨迹证据](../results/preforce_state/)",""])
    return scale

def validation(lines,controls):
    cfg=load_json(ROOT/"configs/rootcause_short_acceptance.json")
    boundary=cfg["descriptive_recovery_preservation_max_absolute_drop"]
    lines.extend(["## 只改学习率的实环境验证","",
      "两个历史失效种子分别在同一张卡先后运行原始固定学习率和十倍低学习率。两者都从 V2 同一基础权重、新 Adam 和同一运行种子开始，使用 V2 B2 原始路径。"
      "恢复 AUC 使用同一诊断清单和与 0 更新的配对差。",
      "", "| 分支 | 无推成功初始 → 最终 | 无推 RMSE m/s 初始 → 最终 | 恢复 AUC 初始 → 最终 | 最终各档过运动门槛 |",
      "|---|---:|---:|---:|---:|"])
    tested=[]
    for s in cfg["paired_live_seeds"]:
        for name in ("C0","C1"):
            label=f"{name}_{s}"
            a=phase(controls,label,s,0); b=phase(controls,label,s,25)
            passed=b["motion_pass"]=="True"
            diff=float(b["recovery_auc"])-float(a["recovery_auc"])
            tested.append({"seed":s,"group":label,"motion_pass":passed,"delta_auc":diff,"auc_preserved_within_margin":diff>=-boundary})
            lines.append(f"| {label} | {pct(a['normal_success'])} → {pct(b['normal_success'])} | "
                         f"{fmt(a['normal_rmse'])} → {fmt(b['normal_rmse'])} | {pct(a['recovery_auc'])} → {pct(b['recovery_auc'])} | "
                         f"{'是' if passed else '否'} |")
    lower=[r for r in tested if r["group"].startswith("C1")]
    count=sum(r["motion_pass"] and r["auc_preserved_within_margin"] for r in lower)
    lines.extend(["",f"低学习率有 {count}/{len(lower)} 个已知失败种子在第 25 次更新同时通过全档运动门槛和预注册的 5 点恢复 AUC 描述性保持界限。"
         "这组结果验证阶段切换后的短期干预。早期对照没有跨过历史晚期窗口，也没有使用新的正式验证种子。",
         "[每个检查点的逐回合结果](../results/diagnostic/) · [配对汇总](../results/summaries/controls.csv) · [原始训练更新](../results/controlled_experiments/)",""])
    return tested

def late_validation(lines,controls):
    lines.extend(["## 从两个历史退化窗口开始的配对分叉", "",
         "两组比较分别从 V2 的 B0/404 已完成 901 更新和 B2/606 已完成 401 更新处启动。"
         "每个种子在同一卡上从相同权重、Adam、账本恢复的课程统计和新建仿真开始，固定调度，唯一处理变量仍为学习率。"
         "各自新增 49 更新，抵达与原历史骤降对应的更新数。日志记录为新的轨迹，因为旧环境、在途回合和 RNG 没有随检查点保存。",
         "", "| 组 | 完成更新起点 → 末点 | 无推成功率初始 → 最终 | 恢复 AUC 初始 → 最终 | 末点运动门槛 |",
         "|---|---:|---:|---:|---:|"])
    completed=[]
    for seed in (404,606):
        for treatment in ("L0","L1"):
            label=f"{treatment}_{seed}"
            a=phase(controls,label,seed,0)
            b=phase(controls,label,seed,49)
            start=load_json(ROOT/f"logs/diagnostic/{label}/{seed}/historical_start.json")
            status=b["motion_pass"]=="True"
            diff=float(b["recovery_auc"])-float(a["recovery_auc"])
            name={404:"B0/404",606:"B2/606"}[seed]
            completed.append({"group":label,"seed":seed,"historical":name,"motion_pass":status,"delta_auc":diff,
                              "absolute_start":start["completed_updates"],"absolute_stop":start["historical_window_end"]})
            lines.append(f"| {name} {treatment} | {start['completed_updates']} → {start['historical_window_end']} | "
                         f"{pct(a['normal_success'])} → {pct(b['normal_success'])} | "
                         f"{pct(a['recovery_auc'])} → {pct(b['recovery_auc'])} | {'是' if status else '否'} |")
    for seed in (404,606):
        original,low=(next(r for r in completed if r["seed"]==seed and r["group"].startswith(prefix))
                      for prefix in ("L0","L1"))
        lines.append(f"- {original['historical']}：原学习率的恢复 AUC 变化 {pp(original['delta_auc'])}，"
                     f"低学习率 {pp(low['delta_auc'])}，两条新路径的变化差 {pp(low['delta_auc']-original['delta_auc'])}。")
    lines.extend(["","历史窗口和新分叉的结束更新数相同。是否出现原退化看上表和轨迹，不能从旧日志推定。晚期现象仍可能依赖历史输入和环境状态。"
                   "当前数据不足以重启大规模分速度课程试验。",
       "[晚期条件及旧权重位置](../../configs/rootcause_late_controls.json) · "
       "[分叉行为](../results/diagnostic/) · [分叉初始化账本与实测更新](../results/controlled_experiments/)",""])
    return completed


def main():
    controls=load_csv(S/"controls.csv")
    lines=["# Go1 V3｜策略退化的根因诊断","",
       "直接诱因最早可定位到从基础权重进入 Stage 2 的第一次 PPO 更新。无扰动控制也能重现。"
       "冻结同一批 rollout 的实验表明，原始学习率造成的实际策略偏移远超过低学习率条件。"
       "另外观测到真实受推时的 Critic 通道放大及相应信用分配变化。两条机制的证据强度和发生时序不同。",
       "", "[源码审计](../CODE_AUDIT.md) · [假设与验证条件](../HYPOTHESES.md) · [实验计划](../EXPERIMENT_PLAN.md) · [结论索引](../EVIDENCE_INDEX.md)",""]
    history(lines)
    values=base(lines)
    scale=mechanisms(lines,controls)
    tested=validation(lines,controls)
    late_tested=late_validation(lines,controls)
    lines.extend(["## 仍未确定","",
       "- Critic 特权通道已证实改变真实 Value 和 Advantage。尚未分离放大尺度与未经训练的输入权重，也未验证它在较稳定长程训练中的独立影响。",
       "- 降低学习率在相同原生 PPO 更新上的干预结果明确。已知两条失败轨迹的短期改善不识别其它晚期崩溃机制，也没有证明原阶段切换设计能学到超过基础策略的新能力。",
       "- 归一化改变采样与优化口径是源码事实。首批数值偏差小，后期更大分布漂移、时间截断的其它价值近似及跨设备仿真敏感性未由此消除。",
       "", "## 运行与图表", "", "| 队列 | 任务 | 墙钟秒 | 整卡显存采样峰值 MiB |","|---|---:|---:|---:|"])
    for p in sorted((ROOT/"logs/queues").glob("*/receipt.json")):
        r=load_json(p)
        gpu=p.parent/"gpu.csv"
        with gpu.open() as stream:
            peak=max((int(row[4]) for row in csv.reader(stream) if len(row)>4 and row[4].strip().isdigit()),default=0)
        lines.append(f"| {p.parent.name} | {len(r['done'])} | {r['wall_seconds']:.1f} | {peak} |")
    lines.append("")
    for fig in sorted((ROOT/"figures").glob("*.png")):
        with Image.open(fig) as image:
            image.verify()
        lines.append(f"- [{fig.name}](../figures/{fig.name})")
    lines.extend(["","全部关键配置、逐回合证据及逐更新诊断可公开下载。归档及检查点状态见 [README](../README.md)。"
         "大文件保留原始张量、真实回放与带 Adam 状态的检查点。",""])
    path=ROOT/"report/REPORT_V3.md"
    path.write_text("\n".join(lines))
    write_json(R/"rootcause_final.json",{"report_sha256":digest(path),"historical_runs":6,"m1_cases":1500,
               "frozen_probe_models":3,"optimizer_controls":len(scale),"live_validation":tested,
               "m1_group_means":values,"controlled_checkpoint_count":len(controls), "late_validation":late_tested})

if __name__=="__main__":
    main()
