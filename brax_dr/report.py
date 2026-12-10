"""Render the final acceptance report from verified result ledgers."""
import csv
import json
from pathlib import Path

R=Path("brax_dr/reports")
D=Path("brax_dr/data")
URL="https://github.com/slyfeness/embodied-intelligence-assignment"
RELEASE=f"{URL}/releases/tag/go1-native-brax-domain-randomization"
UPSTREAM="https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb"
DEV="https://github.com/slyfeness/embodied-intelligence-assignment/blob/4bac1910ebbd2879c6ed2860b0dac067b90b2377/brax_diagnostics/reports/REPORT.md"
LABEL={"PASS":"通过","FAIL":"未通过","PARTIAL_PASS":"部分通过"}
SEEDS=(101,202,303)


def read(path):
    with path.open() as fd:
        return list(csv.DictReader(fd))


def f(value,n=3):
    return f"{float(value):.{n}f}" if value not in ("",None) else "—"


def whole(value):
    return f"{int(value):,}"


def percent(value):
    return f"{float(value)*100:.1f}%"


def write(lines):
    (R/"BASELINE_ACCEPTANCE.md").write_text("\n".join(lines).rstrip()+"\n")


def main():
    validation=json.loads((R/"VALIDATION.json").read_text())
    outcomes=read(R/"FINAL_PER_SEED.csv")
    conditions=read(R/"MOTION_PER_CONDITION.csv")
    draws=read(R/"RANDOMIZATION_STATISTICS.csv")
    d=outcomes[0]
    final=outcomes[1:]
    lines=["# Go1 官方 Brax 基线 · 第一阶段正式验收","",
        f"**第一阶段{LABEL[validation['phase_one']]}。** 开启官方域随机化后，开发种子 9001 {LABEL[validation['development']]}。"
        f"正式种子 {validation['formal_seeds_passed']}/{validation['formal_seeds_present']} 通过。"
        "最终结论以完整预算的检查点和逐条件验收为准。","",
        "## 最终运动能力","",
        "| 种子 | 六档直行符合 | 直行跟踪 | 转向跟踪 | 联合跟踪 | 数值异常 | 结论 |",
        "|---:|---:|---:|---:|---:|---:|---|"]
    for o in outcomes:
        track=lambda k:f'{o[f"{k}_success_episodes"]}/{dict(straight=120,turn=40,combined=100)[k]}'
        dev="（开发）" if o["seed"]=="9001" else ""
        lines.append(f"| {o['seed']}{dev} | {o['straight_bins_passed']}/6 | {track('straight')} | {track('turn')} | "
                     f"{track('combined')} | {o['stops_numeric']} | {LABEL[o['acceptance']]} |")
    if final:
        lines += ["", "| 最终直行指令（m/s） | 101 存活／跟踪 | 202 存活／跟踪 | 303 存活／跟踪 | 实测纵速（m/s，均值 ± SD） | 纵向 RMSE（m/s，均值 ± SD） |",
                  "|---:|---:|---:|---:|---:|---:|"]
        means=read(R/"FORMAL_MEAN_STD.csv")
        def mean_str(speed,yaw,key):
            hits=[m for m in means if m["percent"]=="100" and m["vx"]!="all" and m["metric"]==key
                  and (float(m["vx"]),float(m["yaw"]))==(float(speed),float(yaw))]
            assert len(hits)==1,(speed,yaw,key,hits)
            m=hits[0]
            return f"{f(m['mean'])} ± {f(m['sample_sd'])}"
        for speed in (.4,.8,1.2,-.4,-.8,-1.2):
            q=sorted((r for r in conditions if r["seed"] in {"101","202","303"} and r["percent"]=="100"
                      and float(r["vx"])==speed and float(r["yaw"])==0),key=lambda r:int(r["seed"]))
            assert len(q)==3
            counts=" | ".join(f"{r['survival']}/20 · {r['success']}/20" for r in q)
            lines.append(f"| {speed:+.1f} | {counts} | {mean_str(str(speed),'0','actual_vx')} | {mean_str(str(speed),'0','vx_rmse')} |")
        lines += ["","正反向、转向和联合运动的最终汇总如下。均值与样本标准差以三个正式训练种子为单位。","",
                  "| 指标 | 三种子均值 ± SD |","|---|---:|"]
        group={
            "straight_success_rate":"直行跟踪成功率","turn_success_rate":"转向跟踪成功率",
            "combined_success_rate":"联合跟踪成功率","forward_vx_rmse":"前进纵向 RMSE（m/s）",
            "backward_vx_rmse":"后退纵向 RMSE（m/s）","turn_yaw_rmse":"转向偏航 RMSE（rad/s）",
            "combined_vx_rmse":"联合纵向 RMSE（m/s）","combined_yaw_rmse":"联合偏航 RMSE（rad/s）",
            "ppo_wall_seconds":"PPO 墙钟（秒）","ppo_gpu_hours":"每种子 PPO GPU 小时",
        }
        for k,name in group.items():
            m=next(x for x in means if (x["vx"],x["metric"])==("all",k))
            if k.endswith("_rate"):
                metric=f"{percent(m['mean'])} ± {float(m['sample_sd'])*100:.1f} 个百分点"
            else:
                metric=f"{f(m['mean'])} ± {f(m['sample_sd'])}"
            lines.append(f"| {name} | {metric} |")
    lines += ["", "各档通过检查由公式和真实逐回合证据共同决定。直行沿用第一阶段门槛，每档存活 ≥95%、跟踪 "
        "≥90%、平均纵向 RMSE ≤0.25 m/s，实测纵速与位移方向正确，且有持续足部接触切换。"
        "转向与联合运动在开跑前固定为每条件存活 ≥95%、跟踪 ≥90%，实测偏航方向一致，联合指令还核验纵向方向。所有组均要求无数值异常。",
        "", "[逐种子逐条件结果](MOTION_PER_CONDITION.csv) · [最终逐种子汇总](FINAL_PER_SEED.csv)" +
        (" · [正式种子均值和样本标准差](FORMAL_MEAN_STD.csv)" if final else ""),
        "", "## 运动能力形成与训练成本","",
        "| 种子 | 25% 通过／260 | 50% 通过／260 | 75% 通过／260 | 100% 通过／260 | 实际环境步 | PPO 墙钟（分钟） | GPU 小时 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for o in outcomes:
        r=[x for x in conditions if x["seed"]==o["seed"]]
        points=[sum(int(x["success"]) for x in r if int(x["percent"])==n) for n in (25,50,75,100)]
        lines.append(f"| {o['seed']} | "+ " | ".join(map(str,points))+f" | {whole(o['actual_env_steps'])} | "
            f"{float(o['ppo_wall_seconds'])/60:.2f} | {float(o['ppo_gpu_hours']):.3f} |")
    lines += ["",f"共 {validation['formal_checkpoints']} 个正式检查点、{whole(validation['formal_evaluation_episodes'])} 个正式冻结评估回合。"
              "检查点按官方优化批次取整。左侧奖励曲线是训练期间官方内评的回合回报。"
              "右侧学习曲线是固定名义物理参数下 13 类运动测试的跟踪成功率。数据源是各运行的 progress.jsonl 和逐回合表。",
              "", "[训练回报与固定测试曲线](figures/learning_curves.png) · [目标实际速度与跟踪误差](figures/speed_and_errors.png)",
              "", "## 域随机化核验","",
              "官方包装器为 8192 个训练环境生成每卡 2048 组物理参数，四卡按官方实现复用这组样本。内部随机化评估另有 128 组。"
              "固定验收沿用名义物理参数和原感知噪声。冒烟测试实际推进了 16 个不同模型的 12 步，测得线速度观测噪声。"
              "实际包装器的采样值均为有限数，动态连杆质量均为正。","",
              "| 参数 | 官方范围 | 9001 训练包装器实测范围 |", "|---|---:|---:|"]
    names={
        "floor_friction":"地面滑动摩擦", "all_link_mass_factor":"连杆质量倍率",
        "torso_additive_mass_kg":"躯干附加质量（kg）","wrapped_torso_mass_kg":"躯干总质量（kg）",
        "torso_com_offset_m":"躯干质心三轴偏移（m）","joint_static_friction_factor":"关节静态摩擦倍率",
        "joint_armature_factor":"转子等效惯量倍率","joint_qpos0_offset_rad":"参考关节姿态偏移（rad）"}
    for key in names:
        q=[r for r in draws if (r["seed"],r["sampling"],r["parameter"])==("9001","training",key)]
        a,b=q[0]["configured_min"],q[0]["configured_max"]
        bounds=f"{a} 至 {b}" if a!="" else "由质量倍率与附加质量共同决定"
        lines.append(f"| {names[key]} | {bounds} | {min(float(x['minimum']) for x in q):.5f} 至 "
                     f"{max(float(x['maximum']) for x in q):.5f} |")
    lines += ["","各字段名义值、最小、最大、均值、标准差和分位数见统计表。连杆倍率和躯干附加量以原生随机键复算，"
              "合成后的每连杆质量已与实际传入 MJX 的数组核对。姿态项是 MJX 模型的 qpos0 字段，保留官方关节动作和重置实现。",
              "",f"[域随机化实际分布](figures/randomization_distributions.png) · [逐字段统计](RANDOMIZATION_STATISTICS.csv) · "
              f"[官方随机化源码]({UPSTREAM}/mujoco_playground/_src/locomotion/go1/randomize.py)",
              "", "## 重载与交付核验",""]
    for o in outcomes:
        check=json.loads((D/f"seed_{o['seed']}"/"eval/100/INDEPENDENT_LOAD.json").read_text())
        replay=f"完整回放 {check['controls']} 步" if check["complete_replay"] else "未得到该工况完整回放"
        lines.append(f"- 种子 {o['seed']}：原生检查点的 {check['checkpoint_leaves_equal']} 个参数和归一化数组逐个一致。"
                     f"八组探针确定性动作逐值一致，Actor 观测 {check['observation_shapes']['state'][0]} 维，"
                     f"特权观测 {check['observation_shapes']['privileged_state'][0]} 维，动作 {check['action_size']} 维。{replay}。")
    if final:
        lines += ["", "[正式冻结运行配置及依赖](FROZEN_FORMAL.json) · [开发验收原始判据](DEVELOPMENT_GATE.json)"]
    images=sorted(x.name for x in (R/"figures").glob("seed*.png"))
    if images:
        lines += ["", "真实评估回合关键帧：" + " · ".join(f"[{x.removesuffix('.png')}](figures/{x})" for x in images)]
    manifest=read(R/"RAW_FILE_MANIFEST.csv")
    assets=json.loads((R/"ASSET_MANIFEST.json").read_text())
    lines += ["",f"{len(manifest)} 个归档内文件通过解档 SHA-256 核对。发布包含 {len(assets)} 个文件。"
              f"最终权重、逐回合数据、原始训练日志、真实前后向视频、完整配置与原生随机化数组均可下载。 "
              f"[Release]({RELEASE}) · [逐文件哈希](RAW_FILE_MANIFEST.csv) · [发布文件哈希](ASSET_MANIFEST.json)",
              "", "## 解释边界与停止","",
              "本轮开启官方域随机化，沿用原 PPO、奖励、探索、命令生成、归一化及重置。工程记录从大规模逐控制步采集缩减为"
              "优化器边界保存、随机化包装器参数快照、官方进度和最终确定性动作基准。跨不同编译路径的独立训练无法保证逐位一致。",
              "",f"无域随机化开发种子 9001 只作描述性参照。名义物理验收检验的是基础步态形成与种子间复现，"
              f"扰动性能与第一阶段之后的方案留待人工审核。 [上一轮开发报告]({DEV})",
              "", "第一阶段验收后停止。"]
    write(lines)


if __name__=="__main__":
    main()
