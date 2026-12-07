"""Build the V2 report from verified ledgers and seed-level benchmark files."""
import argparse
import csv
import json

from PIL import Image

from go1study.project import ROOT,digest,load_json,write_json
from tools.v2_stats import load_csv

GROUPS=("B0","B1","B2","B3")
FIGURES={
    "stage1_learning.png":"logs/base/<seed>/course_updates.jsonl",
    "stage2_learning.png":"results/efficiency/learning_curve.csv",
    "b1_b2_course_caps.png":"logs/push/{B1,B2}/<seed>/course_updates.jsonl",
    "recovery_by_speed_and_amplitude.png":"results/push/cells.csv",
    "main_and_ablation.png":"results/push/model_metrics.csv",
    "normal_recovery_tradeoff.png":"results/push/model_metrics.csv",
    "v1_v2_locomotion_stability.png":"results/{v1,push}/model_metrics.csv and results/base_gate.json",
    "v2_paired_keyframes.png":"results/v2_frame_receipt.json and source .npz files",
}


def short(value):
    return f"{float(value):.3f}"


def rate(value):
    return f"{100*float(value):.1f}%"


def contrast(rows,comp,metric,percentage=False):
    r=next(row for row in rows if row["comparison"]==comp and row["metric"]==metric)
    scale=100 if percentage else 1
    coords=[float(r[key])*scale for key in ("mean","ci_low","ci_high")]
    unit=" 个百分点" if percentage else ""
    state=("该配对区间位于零以上。" if coords[1]>0 else
           "该配对区间位于零以下。" if coords[2]<0 else "该区间包含零。")
    return f"{coords[0]:+.3f}{unit}，95% 配对 t 区间 [{coords[1]:+.3f}, {coords[2]:+.3f}]。{state}"


def v1_text():
    models=load_csv(ROOT/"results/v1/model_metrics.csv")
    cells=load_csv(ROOT/"results/v1/cells.csv")
    data=[r for r in cells if float(r["a"])>0]
    n=sum(int(r["episodes"]) for r in data)
    stable=sum(int(r["pre_stable_n"]) for r in data)
    early=sum(int(r["before_push_failures"]) for r in data)
    recovered_all=sum(round(int(r["episodes"])*float(r["recovery"])) for r in data)
    stable_no=sum(int(r["prestable_not_recovered"]) for r in data)
    unstable_yes=sum(int(r["unstable_recovered"]) for r in data)
    unavailable=sum(int(r["baseline_virtual_ok_then_fail"]) for r in data)
    rescued=sum(int(r["baseline_virtual_fail_then_ok"]) for r in data)
    lines=["## V1 的 12 个模型重新评估","",
           "| 配置/种子 | 无推任务成功率 | 无推存活率 | 无推 RMSE | 受推恢复率 | 配对无推稳定率减受推恢复率 |",
           "|---|---:|---:|---:|---:|---:|"]
    for row in models:
        lines.append(f"| {row['group']}/{row['seed']} | {rate(row['normal_task'])} | {rate(row['normal_survival'])} | "
                     f"{short(row['normal_rmse'])} | {rate(row['recovery'])} | {100*float(row['paired_virtual_drop']):+.1f} pp |")
    stationary=[f"{r['group']}/{r['seed']}" for r in models if r["stationary"]=="True"]
    lines+=["",f"按三个速度档各自平均前向速度均低于目标的 25% 判定近乎站立，命中 {len(stationary)}/12 个模型。"
              f"模型为 {'、'.join(stationary) if stationary else '无'}。该标签仅用于描述，全部种子进入所有分母。",
            "",f"正幅值计划受推共有 {n} 回合，其中 {early} 回合在计划施力前已经失败。"
               f"总体恢复率为 {recovered_all}/{n}（{rate(recovered_all/n)}）。"
               f"有 {stable} 回合在施力前连续稳定跟踪，条件恢复率为 {stable-stable_no}/{stable}"
               f"（{rate((stable-stable_no)/stable)}）。"
               f"施力前不稳定的 {n-stable} 回合中有 {unstable_yes} 后来满足恢复窗口。",
            f"把每次受推与同初始状态、同种子的无推虚拟窗口比较，有 {unavailable} 对从达成变为未达成，"
            f"有 {rescued} 对反向变化。这些配对结果区分了基础跟踪不足与受扰后的额外表现下降，不能独立证明训练中形成某种策略的原因。",
            "", "逐模型、速度及幅值的总体恢复率、条件恢复率、无推表现、力峰和冲量位于 [V1 cells](../results/v1/cells.csv)。"]
    return lines


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--v1-only",action="store_true")
    args=ap.parse_args()
    if args.v1_only:
        (ROOT/"report/M1_V1_REEVALUATION.md").write_text("\n".join(v1_text())+"\n")
        return
    spec=load_json(ROOT/"configs/v2.json")
    fixed=load_json(ROOT/"configs/v2_training_frozen.json")
    gate=load_json(ROOT/"results/base_gate.json")
    coverage=load_json(ROOT/"results/push/coverage.json")
    numerical=load_json(ROOT/"results/rough_protocol.json")
    audit=load_json(ROOT/"results/v2_training_audit.json")
    assert gate["all_passed"] and coverage["models"]==20 and coverage["episodes"]==7600 and len(audit)==25
    summary=load_csv(ROOT/"results/push/summary.csv")
    diffs=load_csv(ROOT/"results/push/paired_differences.csv")
    models=load_csv(ROOT/"results/push/model_metrics.csv")
    matrix=load_json(ROOT/"configs/eval_manifest_v2.json")
    manifest_hash=digest(ROOT/"configs/eval_manifest_v2.json")
    budget=fixed["budget"]
    model_steps=budget["environments"]*budget["steps_per_update"]*budget["updates"]
    base_budget=fixed.get("base_budget",budget)
    base_steps=base_budget["environments"]*base_budget["steps_per_update"]*base_budget["updates"]
    study=load_json(ROOT/"configs/study.json")
    cells=load_csv(ROOT/"results/push/cells.csv")
    sub={(r["group"],r["metric"]):r for r in summary}
    val=lambda group,key:sub[group,key]["mean"]
    def display(group,key,percent=False):
        transform=rate if percent else short
        r=sub[group,key]
        return f'{transform(r["mean"])} ± {transform(r["sd"])}'
    report=["# Go1 实验 V2｜分速度扰动课程",
            "", "## 摘要", "",
            "本实验将公共行走学习与抗扰动强化分开。每个训练种子的四种扰动课程从同一基础模型出发，"
            "并用配对、多强度评估区分行走不足与受扰后的能力下降。",
            f"正式训练共 5 个基础模型、20 个抗扰动模型。基础模型各用 {base_steps:,} 环境步，抗扰动模型各用 {model_steps:,} 环境步。"
            f"正式最终评估覆盖 {coverage['episodes']:,} 回合。"
            f"B2 的三档正幅值恢复曲线面积为 {rate(val('B2','recovery_auc'))}。",
            "", "## 修订与实验控制","",
            "- 存活、任务成功、受推恢复和恢复且存活分别记录。任务成功要求完整回合及完整时域速度跟踪得分 ≥0.8。",
            "- 恢复窗口在推力结束后两秒内，需要连续 0.5 秒满足误差 <0.2 m/s，且横滚、俯仰绝对值均 <15°。所有计划受推回合进入总体分母。"
            "条件恢复只在施力前紧邻的 0.5 秒已经稳定跟踪的回合计算，实际数量随模型和工况变化。",
            "- 0.4、0.8、1.2 m/s 与 a=0、0.4、1.5、3.0、4.5 逐组合使用 20 个回合，每个方向各 10。"
            "同一速度下各幅值共享初始姿态、物理参数与噪声种子。a=0 只参与虚拟恢复窗口和配对无扰对照。"
            "a=4.5 超过训练上界 3.0。AUC 对正幅值 0.4–4.5 作梯形积分、按区间宽度归一化，先按速度再按训练种子平均。",
            "- 每个 Stage 2 回合预先锁定强度、速度档、课程版本和推力时刻，使用原半正弦施力。70% 回合计划在 3–6 s 推一次。"
            "受推恢复且完成回合才给课程正反馈。幅值低于当期上界的 80%、旧版本或无扰回合不进入更新。",
            "- 自适应课程每 25 次更新检查一次，三个速度档都达到 32 条合格回合才决策。B1 对三档等权平均，B2 依据各档各自的成功率调整。",
            "- Stage 2 装载相同种子的策略、价值网络和归一化统计，初始化新的 Adam。B3 只在 Stage 2 移除动作变化代价。"
            "各模型使用同一预算的最终权重。",
            "",f"原版 PPO、48/123 维 actor/critic 观测、12 维动作及分通道噪声的来源见 [V1 源码审计]"
              "(../../results/source_audit.md) 和 MuJoCo Playground v0.2.0。方法灵感来自 [Rapid Locomotion 的网格课程](https://arxiv.org/abs/2205.02824)。",
            ""]
    report+=v1_text()
    report+=["","## 公共基础策略验收","",
             f"独立开发种子为 {'、'.join(map(str,spec['development_seeds']))}。验收后冻结的训练配方为 `{fixed['variant']}`，"
             f"平移跟踪权重 {fixed['weights']['tracking_lin_vel']}、默认姿态权重 {fixed['weights']['pose']}，"
             f"Stage 1 学习率 {fixed['weights']['base_learning_rate']:.6f}。"
             "配方试验、失败种子及中间账本均随版本存档。开发、正式基线验收与最终评估使用独立清单。",
             "", "| 训练种子 | 速度 m/s | 存活率 | 任务成功率 | 跟踪分 | 完整时域 RMSE |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in gate["rows"]:
        report.append(f"| {r['seed']} | {(.4,.8,1.2)[r['band']]} | {rate(r['survival'])} | {rate(r['task_success'])} | "
                      f"{r['tracking']:.3f} | {r['rmse']:.3f} |")
    archives=sorted((ROOT/"results/failed_base_cohorts").glob("*/archive_receipt.json"))
    if archives:
        report+=["","### 未通过门槛的完整基础训练批次",""]
        for archived in archives:
            rejected=load_json(archived)
            failed=sorted({r["seed"] for r in rejected["failed_cells"]})
            report.append(
                f"- `{rejected['original_recipe']}` 的 {rejected['models_preserved']} 个原权重及全部评估已封存。"
                f"未达标种子为 {'、'.join(map(str,failed))}，未达标速度档共 {len(rejected['failed_cells'])} 个。"
                f"随后从独立开发的 `{rejected['next_development_recipe']}` 配方继续核验。"
            )
        report.append("后续基础训练整批重做，使用同一配方覆盖所有正式种子。旧批次不进入抗扰动训练。")
    if fixed.get("base_budget",fixed["budget"])!=fixed["budget"]:
        report.append("缩短基础训练只在独立开发种子验证后统一冻结。所有正式基础模型均重新从头训练至同一预算，Stage 2 仍用原预算。")
    report+=["","## 五种子正式结果","",
             "以下为均值 ± 种子间样本标准差。基础运动指平地无扰。最差速度档先确保每种子内按正幅值等权，再取最小档。"
             "完整每种子、每速度和每幅值数据及配对区间见 [逐条件](../results/push/cells.csv)、"
             "[逐种子](../results/push/model_metrics.csv) 和 [配对区间](../results/push/paired_differences.csv)。",
             "",
             "| 配置 | 无扰任务成功 | 无扰 RMSE | 恢复率 | 恢复且存活 | 恢复 AUC | 最差速度档恢复率 | 粗糙任务成功 | S4 任务成功 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        values=[display(g,k,k!="normal_rmse") for k in ("normal_task","normal_rmse","recovery","recovery_and_survival",
                                                        "recovery_auc","worst_band_recovery","rough_task","ood_task")]
        report.append(f"| {g} | "+" | ".join(values)+" |")
    gate_spec=fixed["gate"]
    normal_qualified={}
    for g in GROUPS:
        passed=0
        for seed in spec["formal_seeds"]:
            bands=[r for r in cells if r["group"]==g and int(r["seed"])==seed
                   and r["scene"]=="flat" and float(r["a"])==0]
            assert len(bands)==3
            passed+=all(float(r["survival"])>=gate_spec["survival_min"]
                        and float(r["tracking_score"])>=gate_spec["tracking_min"]
                        and float(r["rmse"])<=gate_spec["rmse_max"] for r in bands)
        normal_qualified[g]=passed
    qualifiers="、".join(f"{g} 为 {n}/{len(spec['formal_seeds'])}" for g,n in normal_qualified.items())
    report+=["",f"将基础运动门槛原样应用于固定清单的最终无推评估，三档均达标的模型数分别为 {qualifiers}。"
                 "这些是诊断数，所有最终模型仍计入主结果。",
             f"按前文的近乎站立描述口径，V2 有 {len(coverage['stationary'])}/{coverage['models']} 个最终模型命中。"
             "所有 V2 Stage 1 共同起点均通过门槛，因而不能把本轮最终模型的运动退化归到基础模型未达标。",
             "", "### RQ1 与 RQ2｜固定随机、全局自适应与分速度","",
              "- B2 对 B0 的恢复 AUC 差为 "+contrast(diffs,"B2-B0","recovery_auc",True),
              "- B2 对 B1 的恢复 AUC 差为 "+contrast(diffs,"B2-B1","recovery_auc",True),
              "- B2 对 B1 的最差速度档恢复差为 "+contrast(diffs,"B2-B1","worst_band_recovery",True),
              "", "### RQ3｜跟踪、姿态和动作","",
              "- B2 对 B1 的无扰速度 RMSE 差为 "+contrast(diffs,"B2-B1","normal_rmse")+" RMSE 单位为 m/s。",
              "- B2 对 B1 的无扰横滚 RMS 差为 "+contrast(diffs,"B2-B1","normal_roll")+" 角度单位为度。",
              "- B2 对 B1 的无扰俯仰 RMS 差为 "+contrast(diffs,"B2-B1","normal_pitch")+" 角度单位为度。",
              "- B2 对 B1 的受推时横滚 RMS 差为 "+contrast(diffs,"B2-B1","push_roll")+" 角度单位为度。",
              "- B2 对 B1 的受推时俯仰 RMS 差为 "+contrast(diffs,"B2-B1","push_pitch")+" 角度单位为度。",
              "- B2 对 B3 的单位步动作变化差为 "+contrast(diffs,"B2-B3","push_action_delta"),
              "- B2 对 B3 的恢复 AUC 差为 "+contrast(diffs,"B2-B3","recovery_auc",True),
              "", "| 配置 | 配对虚拟窗口−真实恢复 | 配对任务成功率下降 | 配对 RMSE 增量 | 受推横滚 RMS | 受推俯仰 RMS | 每步动作变化 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        report.append(f"| {g} | {rate(val(g,'paired_virtual_drop'))} | {rate(val(g,'paired_task_drop'))} | "
                      f"{short(val(g,'paired_rmse_increase'))} | {short(val(g,'push_roll'))} | {short(val(g,'push_pitch'))} | "
                      f"{short(val(g,'push_action_delta'))} |")
    report+=["","### RQ4｜实际课程难度","",
             "| 配置/种子 | 低速 / 中速 / 高速最终上界 | 计划受扰 | 提前失败 | 满足反馈筛选 | 排除的过期回合 | 版本推进 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in audit:
        if r["phase"]=="push":
            caps=" / ".join(f"{v:.1f}" for v in r["final_caps"])
            report.append(f"| {r['group']}/{r['seed']} | {caps} | {r['planned']} | {r['early_failures']} | "
                          f"{r['frontier_accepted']} | {r['expired_planned_episodes']} | {r['version_updates']} |")
    b2=[r for r in audit if r["group"]=="B2"]
    count=sum(max(r["final_caps"])-min(r["final_caps"])>1e-6 for r in b2)
    history={}
    for row in b2:
        seed=row["seed"]
        with (ROOT/"logs/push/B2"/str(seed)/"course_updates.jsonl").open() as stream:
            updates=[entry for entry in map(json.loads,stream) if entry["iteration"]>0]
        history[seed]=sum(max(entry["caps"])-min(entry["caps"])>1e-6 for entry in updates)
    ever=sum(value>0 for value in history.values())
    detail="、".join(f"{seed} 为 {value}" for seed,value in sorted(history.items()))
    floor=float(spec["course"].get("minimum",study["course"]["minimum"]))
    floor_counts={g:sum(max(r["final_caps"])<=floor+1e-6 for r in audit
                        if r["phase"]=="push" and r["group"]==g) for g in ("B1","B2","B3")}
    floor_text="、".join(f"{g} 有 {n}/{len(spec['formal_seeds'])}" for g,n in floor_counts.items())
    early_by_group={}
    for g in GROUPS:
        rates=[row["early_failures"]/row["planned"] for row in audit if row["phase"]=="push" and row["group"]==g]
        assert len(rates)==len(spec["formal_seeds"])
        early_by_group[g]=(sum(rates)/len(rates),min(rates),max(rates))
    early_text="、".join(f"{g} 为 {rate(middle)}（{rate(low)}–{rate(high)}）"
                         for g,(middle,low,high) in early_by_group.items())
    report+=["",f"结束时三个速度档均在下界 {floor:.1f} 的种子数为 {floor_text}。"
                 "共同下界会限制后续档间强度差异。解释该情况时可对照预定受扰数、提前失败数和更新时的近上界反馈。",
             f"各组计划受扰回合的推前失败率，以种子等权平均并附种子最小到最大值，分别为 {early_text}。"
             "提前失败计入恢复反馈，说明课程有时是在应对推力尚未发生前的运动失败。"
             "这一现象与上界下调同时出现。本实验未单独操纵造成提前失败的因素。", "",
             "表中的筛选计数对固定上界 B0 也计算，B0 无自适应更新。"
                  f"B2 有 {ever}/{len(b2)} 个种子曾出现档间上界差异。各训练种子在上界不等的状态下记录的更新数分别为 {detail}。"
                  f"最终有 {count}/{len(b2)} 个种子的三档上界不同。",
             "上界差异说明同一反馈机制在不同速度档曾有不同的恢复反馈。分档收益需结合 B2 对 B1 的固定评估差值。",
             "", "## 样本效率、评估参数与数值检查","",
             "样本效率使用 251、501、751 次更新的既定检查点和最终模型。在每个阶段用相同速度、种子和 a=1.5 的受推组报告恢复率。"
             "这些按预算选定的检查点只用于绘制曲线。最终测试权重按固定训练预算选取。",
             "", "[固定扰动学习曲线](../figures/stage2_learning.png) 与 [原始效率表](../results/efficiency/learning_curve.csv) "
             "列出实际每个种子的取样点。Stage 1 的训练期间成功曲线另外按回合完成的速度档统计。",
             "",f"粗糙地形的正式评估使用 {numerical.get('backend','warp').upper()} 后端和 "
             f"{numerical.get('device','GPU').upper()}，迭代上限验证为 {numerical['iterations']}。"
             f"独立开发模型 {len({pair['seed'] for pair in numerical['pairs']})} 个。"
             "逐回合一致性、输入证据与初始 Warp 检查保存在 [正式数值回执](../results/rough_protocol.json)"
             "和 [未通过的 Warp 数值预检](../results/rough_protocol_unqualified.json)。",
             f"S4 的名义 trunk 质量为 {matrix['ood']['layout']['torso_nominal_kg']:.3f} kg，"
             f"训练支持上界为 {matrix['ood']['layout']['training_torso_max_kg']:.3f} kg，"
             f"S4 实际设定为 {matrix['ood']['layout']['ood_torso_kg']:.3f} kg。"
             f"摩擦系数 {matrix['ood']['layout']['test_friction']} 低于训练下限 {matrix['ood']['layout']['training_friction_min']}。",
             "", "## 局限与复核","",
             "这次训练统计以五个训练种子为独立单位。每一回合只增加策略行为测量精度。差值使用同一训练种子配对。"
             "百分比的 t 区间保留未裁剪的端点。V1、V2 的种子不同，跨版本图按描述性比较。"
             "虚拟窗口与受推恢复的同案例差值不能直接外推到未评估的速度、推力方向或真机。",
             f"最终评估清单 SHA-256 为 `{manifest_hash}`。",
             "", "## 图与数据索引",""]
    frames=load_json(ROOT/"results/v2_frame_receipt.json")
    observed=frames["observed"]
    states="、".join(f"{r['group']} 在 {r['steps']*.02:.2f} s 结束，实际峰值力 {r['peak_force_N']:.1f} N"
                  for r in observed)
    report.append(f"配对关键帧用同一预定事件和实际保存状态。{states}。空格表示该时刻之前回合已结束。")
    for name,source in FIGURES.items():
        with Image.open(ROOT/"figures"/name) as image:
            assert image.format=="PNG" and image.width>=1280 and image.height>=720
            image.verify()
        report.append(f"- [{name}](../figures/{name}) 数据来源 `{source}`。")
    report+=["","## 计算时间与显存","",
             "| 执行阶段 | 并行队列墙钟秒 | 进程合计秒 | GPU 峰值 MiB |",
             "|---|---:|---:|---:|"]
    elapsed=[]
    queues=ROOT/"logs/queues"
    variants=sorted(p.name for p in queues.glob("M2-dev-*-train"))
    labels=["M1-v1-paired",*variants,"M2-stage1-formal","M2-stage1-gate","M4-rough-numerics",
            "M4-stage2-train","M4-stage2-eval","M4-efficiency"]
    for label in labels:
        place=queues/label
        job=load_json(place/"receipt.json")
        with (place/"gpu.csv").open() as file:
            ram=[int(r[4]) for r in csv.reader(file) if len(r)>4 and r[4].strip().isdigit()]
        wall=job["wall_seconds"]
        elapsed.append({"phase":label,"wall":wall,"sum_process_seconds":sum(r["elapsed_seconds"] for r in job["done"]),
                        "gpu_peak_mib":max(ram) if ram else None})
        report.append(f"| {label} | {wall:.1f} | {elapsed[-1]['sum_process_seconds']:.1f} | {max(ram) if ram else '—'} |")
    if numerical.get("device")=="cpu":
        rough=load_json(ROOT/"results/rough_formal_receipt.json")
        report+=["",f"正式粗糙评估的 CPU 作业为 {rough['job']}，覆盖 {rough['models']} 个模型的 "
                    f"{rough['episodes']} 个回合，仿真进程评估时间合计 {rough['eval_seconds']:.1f} 秒。"]
    report+=["","显存是阶段内整张卡的采样峰值，包含同卡并发进程。逐模型使用的设备、训练时间、稳态环境步每秒与首次编译耗时见原训练回执。",
             "", "## AI 工具使用声明","",
             "Codex 参与代码修订、回归测试、作业调度、指标复算和报告撰写。图表和数字来自实际运行日志与评估文件。"]
    path=ROOT/"report/REPORT_V2.md"
    path.write_text("\n".join(report)+"\n")
    official={"base_models":5,"push_models":20,"formal_each_steps":model_steps,
              "base_each_steps":base_steps,"formal_total_steps":5*base_steps+20*model_steps,"rejected_base_training_runs":5*len(archives),
              "v2_final_episodes":coverage["episodes"],"figures":len(FIGURES),
              "report_sha256":digest(path),"manifest_sha256":manifest_hash,"timing":elapsed}
    write_json(ROOT/"results/v2_final_receipt.json",official)
    print(official,flush=True)


if __name__=="__main__":
    main()
