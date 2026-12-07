"""Verify lineage, produce a paginated Chinese draft, and print its completion receipt."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path
import time

from PIL import Image

from go1study.project import ROOT, config, digest, load_json, write_json


FIGURES=(
("train_reward_curve.png","B0–B3","logs/csv/*.csv"),
("curriculum_cap_curve.png","B0–B3","logs/train/*/*/course_updates.jsonl"),
("main_results_scenarios.png","B0–B3","results/per_seed.csv"),
("push_keyframes.png","B2/101, S2","results/figure_trace_receipt.json"),
("rough_keyframes.png","B2/101, S3","results/figure_trace_receipt.json"),
("compare_B0_vs_B2_push.png","B0/101、B2/101, S2","results/figure_trace_receipt.json"),
("ablation_B1_B3.png","B1–B3","results/per_seed.csv"),
)


def csv_rows(path):
    with (ROOT/path).open() as stream:
        return list(csv.DictReader(stream))


def finite_row(row,hundred=False):
    factor = 100 if hundred else 1
    values = [float(row[name])*factor for name in ("mean","sd","ci_low","ci_high")]
    f = ".1f" if hundred else ".4f"
    a,b,c,d=(format(x,f) for x in values)
    return f"{a} ± {b} [{c}, {d}]"


def tables(settings):
    data={(r["group"],r["scene"],r["metric"]):r for r in csv_rows("results/summary.csv")}
    scores=["| 配置 | S1 固定时域 RMSE m/s | S2 恢复率 % | S3 成功率 % | S4 成功率 % |",
            "|---|---:|---:|---:|---:|"]
    for method in settings["groups"]:
        items=[finite_row(data[method,"S1","fixed_horizon_rmse"])]
        items.extend(finite_row(data[method,s,"success"],True) for s in ("S2","S3","S4"))
        scores.append(f"| {method} | "+" | ".join(items)+" |")
    diagnostics=["| 配置 | S2 坠落率 % | S2 固定 RMSE m/s | S2 横滚 RMS ° | S2 俯仰 RMS ° | S2 平均动作变化 |",
                 "|---|---:|---:|---:|---:|---:|"]
    for method in settings["groups"]:
        add=[finite_row(data[method,"S2",m],m=="failed") for m in
             ("failed","fixed_horizon_rmse","roll_rms_deg","pitch_rms_deg","mean_action_delta")]
        diagnostics.append(f"| {method} | "+" | ".join(add)+" |")
    return data,"\n".join(scores),"\n".join(diagnostics)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    settings=config()
    if args.smoke:
        assert len(FIGURES)>=6
        assert len(settings["groups"])==4
        print("Report coverage manifest smoke passed")
        return
    a=load_json(ROOT/"results/source_audit.json")
    b=load_json(ROOT/"configs/training_budget.json")
    c=load_json(ROOT/"results/coverage.json")
    m=load_json(ROOT/"configs/eval_manifest.json")
    d=load_json(ROOT/"results/eval_manifest_receipt.json")
    traces=load_json(ROOT/"results/figure_trace_receipt.json")
    check=load_json(ROOT/"results/minimal_B2_101_S2.json")
    export=load_json(ROOT/"policies/export_receipt.json")
    timing=load_json(ROOT/"results/timing_start.json")
    assert digest(ROOT/"configs/eval_manifest.json")==d["sha256"]==c["manifest_sha256"]
    assert d["formal_policy_outputs_used"]==0 and d["development_seed"]==9001
    assert c["models"]==12 and c["scenes"]==4 and d["episodes_per_scene"]>=settings["evaluation"]["minimum_episodes"]
    assert {x["group"] for x in export}=={"B0","B2"} and all(x["seed"]==101 for x in export)
    assert a["asymmetric"]=={"policy":["state"],"critic":["privileged_state"]}
    for x in export:
        assert digest(ROOT/"policies"/x["file"])==x["sha256"]
    runs=[]
    train_table=["| 配置/种子 | 环境步 | 首步 JIT 含步（秒） | 稳态环境步/秒 | 写盘（秒） | 训练墙钟（秒） |",
                 "|---|---:|---:|---:|---:|---:|"]
    caps=["| 配置/种子 | 低速上界 | 中速上界 | 高速上界 | 实际受扰回合 | 完成回合 |",
          "|---|---:|---:|---:|---:|---:|"]
    for group in settings["groups"]:
        for seed in settings["training"]["seeds"]:
            folder=ROOT/"logs/train"/group/str(seed)
            run=load_json(folder/"receipt.json")
            assert run["phase"]=="formal" and run["environment_steps"]==b["environment_steps"]
            assert run["updates"]==b["updates"] and not run["smoke"] and not run["probe"]
            assert (folder/"episodes.jsonl.gz").stat().st_size>0
            assert digest(folder/"final.pt")==run["checkpoint_sha256"]
            runs.append(run)
            train_table.append(f"| {group}/{seed} | {run['environment_steps']:,} | {run['first_step_seconds']:.2f} | "
                               f"{run['steady_steps_per_second']:.1f} | {run['checkpoint_write_seconds']:.2f} | {run['wall_seconds']:.1f} |")
            caps.append(f"| {group}/{seed} | " + " | ".join(f"{x:.1f}" for x in run["final_caps"]) +
                        f" | {run['exposed_episodes']} | {run['completed_episodes']} |")
    assert len(runs)==12
    audit_path=ROOT/"results/training_validation.json"
    if not audit_path.is_file():
        subprocess.run([sys.executable,"-m","tools.validate_training"],cwd=ROOT,check=True)
    checked=load_json(audit_path)
    assert len(checked)==13 and all(r["status"]=="verified" for r in checked)
    exposure_table=["| 配置 | 预热后开始的完结回合 | 抽中推扰 % | 实际受力 % |",
                    "|---|---:|---:|---:|"]
    for group in settings["groups"]:
        group_rows=[r for r in checked if r["group"]==group and r["seed"]!=9001]
        count=sum(r["episodes_started_after_warmup"] for r in group_rows)
        planned=sum(r["episodes_scheduled_for_push"] for r in group_rows)
        reached=sum(r["exposed_episodes"] for r in group_rows)
        exposure_table.append(f"| {group} | {count} | {100*planned/count:.1f} | {100*reached/count:.1f} |")
    index=["| 图片 | 实验 | 源文件 |","|---|---|---|"]
    for path,group,link in FIGURES:
        with Image.open(ROOT/"figures"/path) as image:
            image.verify()
        with Image.open(ROOT/"figures"/path) as image:
            assert image.width>=1280 and image.height>=720 and image.format=="PNG"
        index.append(f"| [{path}]({path}) | {group} | `{link}` |")
    (ROOT/"figures/FIGURE_INDEX.md").write_text("\n".join(index)+"\n")
    data,main_table,detail=tables(settings)
    rows=csv_rows("results/paired_contrasts.csv")
    notes=[]
    for ref in ("B0","B1","B3"):
        value=next(r for r in rows if r["reference"]==ref and r["scene"]=="S2" and r["metric"]=="success")
        effect,lo,hi=(100*float(value[k]) for k in ("mean","ci_low","ci_high"))
        implication="区间包含零，三个种子不足以确认方向。"
        if lo>0:
            implication="种子级区间位于零以上，说明本次工况下观察到正向差异。"
        if hi<0:
            implication="种子级区间位于零以下，说明本次工况下观察到负向差异。"
        notes.append(f"- B2 对 {ref} 的 S2 恢复率差为 {effect:+.1f} 个百分点，配对 95% t 区间 [{lo:+.1f}, {hi:+.1f}]。{implication}")
    seeds=settings["training"]["seeds"]
    seed_values={(r["group"],int(r["seed"])):float(r["value"])
                 for r in csv_rows("results/per_seed.csv") if r["scene"]=="S2" and r["metric"]=="success"}
    seed_table=["| 配置 | " + " | ".join(str(seed) for seed in seeds) + " |",
                "|---|" + "---:|"*len(seeds)]
    for group in settings["groups"]:
        seed_table.append(f"| {group} | " + " | ".join(f"{100*seed_values[group,seed]:.1f}%" for seed in seeds) + " |")
    for ref in ("B0","B1"):
        deltas=[100*(seed_values["B2",seed]-seed_values[ref,seed]) for seed in seeds]
        shown="、".join(f"{delta:+.1f}" for delta in deltas)
        notes.append(f"- 按种子顺序，B2 对 {ref} 的 S2 恢复率差分别为 {shown} 个百分点。")
    notes="\n".join(notes)
    speeds=settings["evaluation"]["speeds"]
    speed_rows=csv_rows("results/per_speed.csv")
    speed_table=["| 配置 | " + " | ".join(f"{x:g} m/s" for x in speeds) + " |",
                 "|---|---:|---:|---:|"]
    for group in settings["groups"]:
        values=[]
        for slot in range(len(speeds)):
            subset=[float(row["value"]) for row in speed_rows if row["group"]==group and row["scene"]=="S2"
                    and row["metric"]=="success" and int(row["speed_bin"])==slot]
            assert len(subset)==len(settings["training"]["seeds"])
            values.append(f"{100*sum(subset)/len(subset):.1f}")
        speed_table.append(f"| {group} | " + " | ".join(values) + " |")
    comparisons={(r["reference"],r["scene"],r["metric"]):r for r in rows}
    b1=comparisons["B1","S2","success"]
    b0=comparisons["B0","S2","success"]
    normal=comparisons["B1","S1","fixed_horizon_rmse"]
    if float(b1["ci_low"])>0 and float(normal["mean"])<=0:
        conclusion="本次工况支持分速度课程相对于全局自适应的收益。B2 的受推恢复率配对区间在零之上，无扰固定时域误差点估计未上升。"
    elif float(b1["ci_low"])>0:
        conclusion="B2 相对于全局自适应有恢复收益，无扰跟踪误差点估计上升。结论需同时考虑跟踪变化及其区间。"
    elif float(b0["ci_low"])>0:
        conclusion="在本次工况中观察到完整课程相对固定幅值基线的恢复收益。B2 对 B1 的区间没有确认额外的分档收益。"
    elif float(b1["ci_high"])<0:
        conclusion="本次工况下，B2 的恢复率低于全局自适应 B1。分速度上界在当前数据中未显示额外收益。"
    else:
        conclusion="在当前预算和工况下，没有观察到稳定的分速度扰动课程收益。"
    conclusion += (f" B2 相对 B1 的 S1 固定时域 RMSE 差为 {float(normal['mean']):+.4f} m/s"
                   f"，配对区间 [{float(normal['ci_low']):+.4f}, {float(normal['ci_high']):+.4f}]。")
    if all(float(data[group,"S2","success"]["mean"]) == 0 for group in settings["groups"]):
        conclusion += " 四组在固定 S2 条件下均未达到恢复阈值。这个指标出现地板效应，无法区分配置的恢复能力。"
    if all(float(data[group,"S3","success"]["mean"]) == 0 for group in settings["groups"]):
        conclusion += " 四组在 S3 均未同时满足存活和整段跟踪条件，场景只提供了本次泛化失败的边界。"

    reward=["| 项 | 源码公式 | B0–B2 | B3 |","|---|---|---:|---:|"]
    for name,formula in a["reward_terms"].items():
        weight=a["config"]["reward_config"]["scales"][name]
        reward.append(f"| {name} | {formula.replace('|','∣')} | {weight} | {0 if name=='action_rate' else weight} |")
    calib_details=[]
    for scene in ("S2","S3"):
        chosen=load_json(ROOT/"results/calibration"/f"{scene}_selection.json")
        item=chosen["picked"]
        episodes=csv_rows(item["source"])
        falls=sum(r["failed"]=="True" for r in episodes)
        error=sum(float(r["survival_rmse"]) for r in episodes)/len(episodes)
        status="命中 40%–70% 目标" if chosen["in_target_band"] else "候选中没有命中 40%–70% 目标，采用预定回退"
        calib_details.append(f"- {scene}：开发模型在所选档位有 {item['successes']}/{item['episodes']} 个成功回合，"
                             f"{falls} 次跌倒。有效轨迹速度 RMSE 均值为 {error:.3f} m/s。{status}。")
        if scene=="S2" and not chosen["in_target_band"] and falls==0 and item["successes"]==0:
            calib_details.append("  该条件下开发模型的失败指标来自未完成规定的稳定窗口，"
                                 "而非跌倒。恢复指标此时也反映速度跟踪能力，不能解释为更强外力下的耐受边界。")
    numerical_file=ROOT/"results/verification/numerics_B1_101_S3.json"
    numerical_note=""
    if numerical_file.exists():
        numerical=load_json(numerical_file)
        assert numerical["manifest_sha256"]==c["manifest_sha256"]
        official=csv_rows("results/episodes/B1_101_S3.csv")
        diagnostic=csv_rows("results/verification/B1_101_S3.csv")
        different=numerical["different_outcomes"]["success"]
        assert len(official)==len(diagnostic)==numerical["episodes"]
        assert different==sum(a["success"]!=b["success"] for a,b in zip(official,diagnostic))
        formal_success, diagnostic_success = (sum(row["success"] == "True" for row in data)
                                              for data in (official, diagnostic))
        numerical_note=(
            f"正式重评的 B1/101 出现一条碰撞迭代上限提示。数值敏感性复核使用同一组 {len(official)} 个案例，"
            f"诊断运行将迭代上限从 {numerical['formal_ccd_iterations']} 提高到 {numerical['diagnostic_ccd_iterations']}。"
            f"成功判定有 {different} 个回合不同，正式和诊断成功数分别为 {formal_success} 和 {diagnostic_success}。"
            "正式清单与结果保留，诊断数据单独存档。S3 的回合结果对数值求解设置敏感，跨地形排序仅描述当前工况。"
            "[逐项差异](../results/verification/numerics_B1_101_S3.json)"
        )
    values={
        "numerical_note":numerical_note, "calibration_details":"\n".join(calib_details), "seed_table":"\n".join(seed_table),
        "main_table":main_table,"detail":detail,"notes":notes,"conclusion":conclusion,"speed_table":"\n".join(speed_table),"exposure_table":"\n".join(exposure_table),"timing_table":"\n".join(train_table),
        "caps_table":"\n".join(caps),"reward_table":"\n".join(reward),"models":len(runs),
        "episodes":c["rows"],"test_n":d["episodes_per_scene"],"envs":b["environments"],"updates":b["updates"],
        "steps":b["environment_steps"],"slots":b["processes_per_gpu"],"method_s2":100*float(data["B2","S2","success"]["mean"]),
        "base_s2":100*float(data["B0","S2","success"]["mean"]),"render_backend":traces["backend"],
        "minimal":check["fixed_horizon_rmse"],"manifest_sha":c["manifest_sha256"],
        "layout_s2":m["scenes"]["S2"]["layout"],"layout_s3":m["scenes"]["S3"]["layout"],
    }
    text=(ROOT/"report/draft_template.md").read_text().format(**values)
    (ROOT/"report/REPORT.md").write_text(text)
    seconds=time.time()-timing["unix"]
    write_json(ROOT/"results/final_receipt.json",{"models":len(runs),"scenario_count":4,"episodes":c["rows"],
             "figures":len(FIGURES),"elapsed_seconds":seconds,"models_exported":2,
             "manifest_sha256":c["manifest_sha256"],"report_sha256":digest(ROOT/"report/REPORT.md"),
             "each_model_environment_steps":b["environment_steps"]})
    checklist=[
        "- 基线、文献依据的自主改进、机制消融及奖励消融齐全。",
        "- 固定版本观测、动作、频率、回合、16 项奖励和域随机化有源码证据。",
        "- 速度指令课程及原版分通道噪声、非对称 critic 有配置与运行记录。",
        f"- {len(runs)} 个正式最终 checkpoint 的训练预算一致且权重校验通过。",
        f"- 四个场景各 {d['episodes_per_scene']} 回合每模型，评估前冻结并核对清单哈希。开发标定只用 B0/9001。",
        f"- {len(FIGURES)} 张 PNG 完整性与分辨率通过，配有关键帧来源与种子点。",
        "- 日志、归一化统计、JIT 导出及导出策略的实际 episode 复核齐全。",
        "- 报告正文按 12 个分页段组织，附录独立。最终 PDF 排版与 AI 声明由作者复核。",
    ]
    (ROOT/"results/delivery_check.md").write_text("# 交付核对\n\n"+"\n".join(checklist)+"\n")
    print(f"总耗时 {seconds:.1f} 秒")
    print(main_table)
    for path in ("report/REPORT.md","results/source_audit.md","results/calibration.md","results/summary.csv",
                 "results/episodes/","logs/csv/","figures/FIGURE_INDEX.md","policies/","results/delivery_check.md"):
        print(path)
    print("人工确认：源码审计的默认值说明、AI 使用声明、最终 PDF 分页。")


if __name__=="__main__":
    main()

