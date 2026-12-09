"""Produce the Chinese report from audited receipts and draw a verifiable PDF."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
import json

import pymupdf as pdf

from tools.aggregate import ARMS, read_csv


@dataclass
class Page:
    title: str
    text: str
    figures: tuple = ()


def series(rows, scene, metric, digits=1):
    matched = [row for row in rows if row["scene"] == scene and row["metric"] == metric]
    if not matched:
        raise ValueError((scene, metric))
    rate = metric in {"success", "coverage", "fall", "recovered"}
    scale = 100 if rate else 1
    unit = "%" if rate else ""
    def value(row):
        m, sd = [float(row[key]) * scale for key in ("mean", "sd")]
        seeds = " / ".join(f"{float(row['seed_'+seed])*scale:.{digits}f}" for seed in ("101", "202", "303"))
        return f"{row['arm']}　{m:.{digits}f} ± {sd:.{digits}f}{unit}　（{seeds}）"
    return "，".join(value(row) for row in matched) + "。"


def comparison(rows, name, metric, scene="main"):
    row, = [r for r in rows if (r["comparison"],r["metric"],r["scene"]) == (name, metric, scene)]
    rate = metric in {"success", "coverage", "fall", "recovered"}
    scale = 100 if rate else 1
    unit = " 个百分点" if rate else ""
    center, lo, hi = [float(row[k])*scale for k in ("diff", "ci95_lo", "ci95_hi")]
    seeds = [float(row["seed_"+s])*scale for s in ("101","202","303")]
    return f"{name}：{center:+.3f}{unit}，95% 区间 [{lo:+.3f}, {hi:+.3f}]，三种子差为 " + " / ".join(f"{x:+.3f}" for x in seeds) + "。"


def criterion(pairs):
    contrasts = {(x["comparison"],x["metric"]):x for x in pairs if x["scene"] == "main"}
    supported={c:all(float(contrasts[(c,m)]["ci95_lo"])>0 for m in ("success","coverage"))
               for c in ("G - F","G - B")}
    if all(supported.values()):
        return "在本仿真工况，G 相对 F 和 B 的两个主指标的配对区间下界均大于零。"
    if supported["G - F"]:
        return ("G 相对固定课程 F 提高了联合跟踪成功率和有效区域覆盖率。"
                "目前缺少 G 稳定优于矩形自适应课程 B 的证据，量化提升目标尚未完全验收。")
    return "在本配置和三个训练种子下，两个主指标未同时支持 G 相对 F 和 B 的稳定优势，量化提升目标尚未完全验收。"


def directional_support(pairs):
    result=[]
    for comparison_name in ("B - F","G - F","G - B","G-R - G"):
        row, = [x for x in pairs if x["scene"]=="main" and x["metric"]=="success"
                and x["comparison"]==comparison_name]
        seq=[float(row["seed_"+seed]) for seed in ("101","202","303")]
        increased=sum(x>0 for x in seq)
        equal=sum(x==0 for x in seq)
        decreased=sum(x<0 for x in seq)
        result.append(f"{comparison_name}：升 {increased}、相同 {equal}、降 {decreased}")
    return "联合成功率的配对方向（各三个种子）为 "+"，".join(result)+"。"


def pages():
    summary = Path("results/summary")
    groups = read_csv(summary/"group_metrics.csv")
    pairs = read_csv(summary/"paired_differences.csv")
    costs = read_csv(summary/"cost.csv")
    command_counts = read_csv(summary/"training_commands.csv")
    validation = json.loads((summary/"validation.json").read_text())
    protocol = json.loads(Path("configs/frozen.json").read_text())
    seed_dev = protocol["development_receipt"]
    e = protocol["evaluation"]
    test = json.loads(Path("configs/frozen_cases.json").read_text())["cases"]
    out = []
    out.append(Page("摘要", f"""同一策略要同时追踪前后速度和偏航速度，训练中容易遇到不同难度的指令组合。本文在 Unitree Go1 的 MuJoCo 仿真中复现 Rapid Locomotion 提出的网格自适应指令课程，比较固定时间课程 F、独立扩展两个轴的矩形课程 B、联合网格课程 G，以及去掉动作变化惩罚的 G-R。四组共 {validation['models']} 个从头训练的策略。每组使用相同训练预算、独立的三组种子和冻结的评估清单。

主评估对二维指令空间中的全部格子作均匀分层抽样。每个回合同时检查前向速度和偏航跟踪，并对提前终止保留固定时域惩罚。辅助评估覆盖直行、坡面、匹配有推与无推和感知噪声。最终主场景联合成功率如下，括号中按 101、202、303 顺序列出种子结果。

{series(groups, "main", "success")}

{criterion(pairs)} 四组的可重复性依据包括固定指令清单、原始逐回合账本、策略与观测归一化权重、原始训练日志、课程状态快照和统计脚本。

关键词　四足机器人、PPO、指令课程、联合跟踪、MuJoCo"""))
    out.append(Page("一、引言与相关工作", """指令跟踪策略需要在同一套关节控制模型下保持本体稳定，并响应速度大小与方向的变化。常见的课程做法先训练运动幅度较小的任务，再逐渐提高任务难度。大规模并行强化学习使这种任务分布适配可以在仿真中按每轮真实表现迭代[1]。若训练初期把大量样本分配给未掌握的联合转向指令，控制器可能无法获得有用反馈。扩展过于缓慢又会减少对目标域的覆盖。

Rapid Locomotion 第 III-D 节描述两种基于表现的扩展。矩形课程单独推进速度和转向维度，联合支持区由两轴乘积形成。网格课程在当前格的两个跟踪量同时达标时开放四邻域[2]。作者发布代码可用于核验观测和更新调用链。源代码按相邻范围增加权值，本文按论文文字和任务要求使用二值支持与四邻域。具体区别与引用见文献审计。

本项目使用 MuJoCo Playground 的 Go1 任务[3]与原生 RSL-RL PPO。研究对象是课程规则在 Go1 仿真中的效果。在相同策略网络和交互预算下，B−F 对照时钟扩展和成绩扩展，G−B 对照联动和独立扩展，G−F 比较整体效果，G-R−G 检查动作平滑权重的影响。

本文自主实现课程状态维护、共同任务边界、逐步回执、固定评估和统计。指令与步态的关系也见文献[4]。本项目保留官方 Go1 物理、原生 PPO 和策略网络。实验限于平地训练及指定仿真测试。真机和跨平台复现不在实验范围。"""))
    out.append(Page("二、控制任务与感知", """MDP 的仿真状态包含机身位置和姿态、关节位置和速度、接触、上个动作和当前目标。每回合命令 c=(vx,0,ωz) 固定。控制周期 0.02 s，由 5 个 0.004 s 物理步组成。动作是 12 个关节的目标偏移，a 裁剪到 [−1,1] 再乘 0.5，加上 Go1 home 关节角。控制采取官方位置执行器。机身向上轴的世界 z 分量小于零判跌倒，正常回合至 1000 步。

Actor 使用 48 维带噪观测。依次为机体系线速度 (3)、陀螺角速度 (3)、投影重力 (3)、关节位置相对 home (12)、关节速度 (12)、前次动作 (12) 和指令 (3)。每维加性均匀噪声 ε∼U(−s,s)。前五类的 s 分别为 0.1、0.2、0.05、0.03、1.5。动作和指令不加噪。评估对原默认强度使用 0、1、2 倍，配用同一组噪声种子。

Critic 使用 123 维观测。除 Actor 的输入，另加入陀螺、加速度、重力、线速度和世界系角速度（各 3），真实关节位差、关节速度、执行力（各 12），脚接触标记（4）、足端速度（12）、腾空时间（4）、机体外力（3）和扰动标记（1）。仿真参与价值估计，部署接口只需要 Actor 观测。

两条网络均为 ELU，隐藏层 512/256/128。Actor 输出 12，Critic 输出 1。RSL-RL 更新独立的经验归一化统计并随策略权重一并保存。确定性评估读取 Actor 动作均值。观察、动作、控制和终止均由实际环境形状、仿真时钟及日志交叉核验。"""))
    out.append(Page("三、官方奖励与敏感性设定", """每步奖励 r = clip(0.02 × Σ wᵢ fᵢ, 0, 10000)。下列项目为官方 Go1 joystick.py 中的实际计算。v 与 ω 分别表示速度和角速度，u 为机身向上方向，q₀ 为默认关节角，I 表示条件指示，j 表示关节，i 表示足。
1. 平移跟踪（+1.0） exp(−‖v_body,xy−c_xy‖²/0.25)。
2. 偏航跟踪（+0.5） exp(−(gyro_z−c_z)²/0.25)。
3. 竖直速度（−0.5） v_world,z²。
4. 机身横滚与俯仰角速度（−0.05） ‖ω_world,xy‖²。
5. 姿态（−5.0） ‖u_xy‖²。
6. 关节软限位（−1.0） Σ_j[max(q_low−q,0)+max(q−q_high,0)]。
7. 默认姿态（+0.5） exp(−Σ_j α_j(q_j−q₀,j)²)，每腿 α=(1,1,0.1)。
8. 跌倒终止（−1.0） I(u_z<0)。时间截断由外层回合管理处理。
9. 静止姿态（−1.0） I(‖c‖<0.01) Σ_j |q_j−q₀,j|。
10. 执行力（−0.0002） ‖τ‖₂+‖τ‖₁。
11. 动作变化（−0.01） ‖a_t−a_(t−1)‖²。G-R 将权重置 0。
12. 机械功率代理（−0.001） Σ_j |q̇_j||τ_j|。
13. 足端净空（−2.0） Σ_i |z_i−0.1| √‖v_i,xy‖₂。
14. 足端峰高（−0.2） I(‖c‖>0.01) Σ_i (z_i,peak/0.1−1)² I_i,first。
15. 接触脚滑（−0.1） I(‖c‖>0.01) Σ_i ‖v_i,xy‖² I_i,contact。
16. 腾空时间（+0.1） I(‖c‖>0.01) Σ_i (air_i−0.1) I_i,first。

跟踪反馈使用归一化的原始分量，偏航先除以 0.5，再对完整指令时域求平均。跌倒回合的奖励留在账本中，课程不从这类回合打开新格。总奖励裁剪后可掩盖单项改善，因此报告同步使用独立跟踪误差。"""))
    out.append(Page("四、三种课程如何扩展", """同一任务空间的前后速度为 [−1.5,1.5] m/s，偏航为 [−1.2,1.2] rad/s。两维各六档，每档内均匀抽样，初始支持都是中心 2×2。初始时不给外圈指令采样概率。一次并行环境交互中的完整反馈只影响后续回合的任务。

F 根据消耗的训练预算推进，达到 25% 时开放中心 4×4，达到 50% 时开放全部 6×6。已经开始的指令仍完成自身回合。B 的线速度和角速度各自维护一维支持。当对应独立成绩达到阈值，向该维的相邻区间扩展，另一维是否达标不影响它。取样分别从两个支持集抽取。

G 维护二维的 0/1 开关，已开放格均匀取样。只有完成回合且当前命令的线速度、偏航速度两个归一化跟踪分量均 ≥0.8 时，开放所在格的上下左右相邻格。越界邻居忽略。打开状态不回退。批量回合同时到期时取所有合法更新的并集。G-R 使用同一更新规则，奖励改动仅发生于动作变化项。

这些规则分别影响早期探索、样本分配和组合指令难度。覆盖的测试指标按公共固定集计算。开放的训练格数同时记录，用于分辨有没有因为低支持区域而出现追踪成绩偏高。""", ("01_curriculum_mechanisms.png",)))
    out.append(Page("五、域随机化、开发和正式冻结", f"""训练逐并行环境采样原生物理随机化。地面摩擦 U(0.4,1.0)。连杆质量乘 U(0.9,1.1)，机身另加 U(−1,1) kg。质心每轴增加 U(−0.05,0.05) m。关节静态摩擦乘 U(0.9,1.1)，armature 乘 U(1,1.05)，参考关节姿态增加 U(−0.05,0.05) rad。运行核验直接读取原生物理数组，每次运行的 randomization.json 给出分布到环境后的实际极值。

开发种子为 9001。先在一组 128 并行环境上跑通四种课程的原生 PPO 更新，检查观察、动作、loss 有限值及从空优化器到训练后状态。固定课程完成一次开发训练，并用开发清单看 250、500、1000 更新的表现。报告冻结的正式种子为 101、202、303。正式测试清单种子为 {protocol['evaluation']['seed']}。开发模型未参与正式比较。

正式每次 4096 个环境，每次 PPO 更新 24 步，共 1000 次，即 {costs[0]['steps']} 个环境步。PPO 为官方 ELU 网络、Adam、学习率 3×10⁻⁴ 固定。γ=0.99、GAE λ=0.95、裁剪 0.2、熵 0.001、5 次更新 epoch、4 个 minibatch，梯度范数上限 1。匹配种子的四次训练具有相同的初始参数指纹。物理、奖励和预算通用，G-R 的单一权重变化见上节。

开发 F 基线端到端训练耗时 {seed_dev['elapsed_seconds']:.1f} s，记录了 250、500 与 1000 三次评估。正式预算和容差均在读取正式结果之前冻结。"""))
    out.append(Page("六、评价协议与失败统计", f"""主要平地评估在 36 个共同格子各抽 {e['episodes_per_case']} 条固定案例，共 {len(test['main'])} 回合。格内两轴独立分层，整套命令与随机种子在四组和五个检查点均一一匹配。联合跟踪成功要求存活全回合且固定时域的线速度 RMSE≤{e['joint_rmse_thresholds'][0]} m/s 和偏航 RMSE≤{e['joint_rmse_thresholds'][1]} rad/s。单格至少半数回合成功才计入有效控制区域。等面积格的覆盖比例作为第二主指标。

失败后的剩余步在线速度使用 max(3.0 m/s, 已观察最大绝对误差)，偏航使用 max(2.4 rad/s, 已观察最大绝对误差)。RMSE 仍按计划全长计算。姿态角 RMSE 仅统计实际可用步，配合跌倒率阅读。数值异常单列并且影响主成功率。逐回合记录终态和有效长度。

直行使用 0.4、0.8、1.2 m/s 三档。斜坡 {e['slope_deg']:.0f}°，用 0.4 m/s 加 0 或 0.5 rad/s。推力在统一 0.8 m/s 指令下，第 5 s 开始，正负横向交替，持续 {e['push_ticks']*0.02:.2f} s，半正弦参数 {e['push_peak_n']:.0f} N，另有同 seed 无外力对照。记录离散峰值和冲量，恢复要求推力结束后 2 s 内连续 0.5 s 满足平移跟踪误差小于 0.2 m/s、横滚和俯仰绝对值均小于 15°，且最终存活。受推前失败留在分母。推力只用于评估。

每个模型先按各场景求均值，随后以训练种子为单位给出均值、标准差和三个配对差。95% 区间用自由度 2 的 Student t，用于报告小样本不确定性[5]。统计按训练种子进行。"""))
    out.append(Page("七、训练过程与样本效率", f"""从有效训练时域统计两个课程反馈，失败回合也保留。不同课程看过的指令分布不同，因此把训练奖励用于描述同一组内的学习过程，并用五次相同测试清单的成功率比较样本效率。检查点按固定预算时间取，最终结果使用最后一次。课程输出分开记录完成的任务和结束时仍活跃的任务。原始运行配置、模型和逐回合作用反馈可以用发布资产复算。

每个模型的总体环境交互率（环境步/秒，包含初始化和保存）范围为 {min(float(r['steps_per_s']) for r in costs):.0f} 至 {max(float(r['steps_per_s']) for r in costs):.0f}，端到端时间为 {min(float(r['elapsed_seconds']) for r in costs):.1f} 至 {max(float(r['elapsed_seconds']) for r in costs):.1f} s。训练过程分开记录收集和 PPO 更新耗时，并由四卡设备监控日志补充测量。不同种子的真实执行耗时保存在 cost.csv，没有根据时间差另给任何方法增加更新次数。""", ("02_training_reward.png","09_fixed_grid_learning.png")))
    out.append(Page("八、平地联合跟踪与配对结果", f"""主指标均值±标准差，括号依序为种子 101、202、303。联合成功率（%）：
{series(groups,"main","success")}
有效区域覆盖率（%）：
{series(groups,"main","coverage")}
线速度 RMSE（m/s）：
{series(groups,"main","rmse_v",3)}
偏航 RMSE（rad/s）：
{series(groups,"main","rmse_yaw",3)}
跌倒率（%）：
{series(groups,"main","fall")}

四个预先指定对照的联合成功率对比：
{comparison(pairs,"B - F","success")}
{comparison(pairs,"G - F","success")}
{comparison(pairs,"G - B","success")}
{comparison(pairs,"G-R - G","success")}

网格相对两个基准的有效区域差：
{comparison(pairs,"G - F","coverage")}
{comparison(pairs,"G - B","coverage")}

固定协议下，最终主网格合计 {validation['main_episodes']} 回合，所有正式评估共 {validation['evaluated_rows']} 回合，其中数值异常 {validation['evaluated_numerical_episodes']} 回合。比较一并展示覆盖和失败惩罚，以免靠减少测试的高难指令获得优势。""", ("05_success_and_coverage.png",)))
    progress = []
    for arm in ARMS:
        rows = [r for r in costs if r["arm"] == arm]
        open_bins = "/".join(r["final_open_bins"] for r in rows)
        draws = "/".join(r["commands_sampled"] for r in rows)
        progress.append(f"{arm} 最终开放格 {open_bins}，实际采样命令 {draws}。")
    out.append(Page("九、课程开放与控制区域", """课程热图标的是对应单元第一次开放所在的更新，起始开放格标为 0。训练“开放”表示某个任务有抽到的机会，测试“通过”表示固定清单上满足联合约束。两者来自不同的随机数和信息来源。以下开放格与采样命令数按 101、202、303 排列。
""" + "\n".join(progress) + """

网格可以约束组合命令的开放条件，避免把单维达标直接当成整个二维角落已掌握。同一格拿到更多练习也不会自动导致普遍的泛化收益。热图把全部评估格的两种物理误差分开绘制，对照表可由公开的逐回合序列重新生成。""", ("03_actual_box_grid_progress.png","04_final_tracking_error_heatmaps.png")))
    out.append(Page("十、场景泛化、噪声和推力", f"""直行联合成功率（%）：
{series(groups,"straight","success")}
斜坡联合成功率（%）：
{series(groups,"slope","success")}
匹配有推与无推共 {validation['matched_push_pairs']} 对。有推组恢复且存活（%）：
{series(groups,"push","recovered")}
噪声 0、1、2 倍联合成功率（%）：
{series(groups,"noise0","success")}
{series(groups,"noise1","success")}
{series(groups,"noise2","success")}

同命令、同初态、同噪声种子对照，使推力测试的路径差异可由 push_pairs.csv 追溯。坡面使用名义机器人参数，和训练的域随机化设置分开。分速度的直行与坡面分层结果可见 fixed_command_strata.csv。""", ("10_generalization_scenarios.png",)))
    out.append(Page("十一、消融、姿态与真实回放", f"""动作变化量按每回合 Σ_tΣ_j (a_t,j−a_(t−1),j)² 累加，区间为该回合实际控制步，单位为动作平方。提前跌倒的累计量可能偏小，需和跌倒率及有效步一起阅读。G-R 只移除动作变化惩罚。平地主网格的动作变化量：
{series(groups,"main","action_change",2)}
{comparison(pairs,"G-R - G","action_change")}
横滚 RMSE（度）：
{series(groups,"main","roll_rmse_deg",2)}
俯仰 RMSE（度）：
{series(groups,"main","pitch_rmse_deg",2)}

渲染条带采自同一正式检查点的冻结案例。回放以评估保存的 qpos、qvel、ctrl 为输入，平地和坡面分别四帧。它只说明所展示回合的动作和地形条件，正式指标由全体测试回合计算。所有图的取数文件、受推配对和回放路径由 FIGURE_INDEX 列明。""", ("06_action_penalty_ablation.png",)))
    out.append(Page("十二、结论与局限", f"""{criterion(pairs)}

F、B、G 的对比检验同一 PPO 系统内的课程推进和取样规则，G-R 只用于分析动作变化惩罚。最终政策的整体成功率和有效区域决定量化判断。支持区大小、局部 RMSE、跌倒和耗时解释可能的训练轨迹差异，不替代主指标。{directional_support(pairs)}

训练只使用平地。坡面、外推力和加大噪声的测试给出指定模拟条件下的边界。

每组只有三个独立训练种子，配对区间对单一种子波动敏感。固定指令训练代表机制在本程序中的实现，地形角度、命令范围和扰动条件均限制外推。项目只验证仿真。扩展到其他种子、地形和真实机器需要额外验证。

参考文献
[1] RUDIN N, HOELLER D, REIST P, et al. Learning to walk in minutes using massively parallel deep reinforcement learning[C]//Proceedings of the 5th Conference on Robot Learning. PMLR, 2022, 164: 91–100.
[2] MARGOLIS G B, YANG G, PAIGWAR K, et al. Rapid locomotion via reinforcement learning[C]//Robotics: Science and Systems XVIII. 2022. DOI: 10.15607/RSS.2022.XVIII.022.
[3] ZAKKA K, TABANPOUR B, LIAO Q, et al. Demonstrating MuJoCo Playground[C]//Robotics: Science and Systems XXI. 2025. DOI: 10.15607/RSS.2025.XXI.020.
[4] MARGOLIS G B, AGRAWAL P. Walk these ways: tuning robot control for generalization with multiplicity of behavior[C]//Proceedings of the 6th Conference on Robot Learning. PMLR, 2023, 205: 22–31.
[5] AGARWAL R, SCHWARZER M, CASTRO P S, et al. Deep reinforcement learning at the edge of the statistical precipice[C]//Advances in Neural Information Processing Systems. 2021, 34: 29304–29320."""))
    trace_root = Path("results/formal/G_101")/f"{protocol['training']['updates']:04d}"
    frame_ticks = {scene:json.loads((trace_root/f"{scene}.json").read_text())["frame_ticks"]
                   for scene in ("straight","slope")}
    out.append(Page("附录 A　评估关键帧", f"""同一 G/101 检查点，固定平地直行和 7° 坡面场景。图内 timestamp 来自控制步，索引和原始仿真状态保存在对应 frames.npz。图中四格分别源于本案例回放，控制步从零计，平地为 {frame_ticks["straight"]}，坡面为 {frame_ticks["slope"]}。""",
        ("07_straight_keyframes.png","08_slope_keyframes.png")))
    out.append(Page("附录 B　复算与 AI 使用声明", """代码入口为 tools/reproduce.sh，训练配置及冻结个案见 configs。逐回合 CSV 与回执使独立复核可以逐行核对同一清单、正式种子、策略 SHA、终止和误差。图表从原始输出生成，引用索引见 figures/FIGURE_INDEX.md。训练资产包包括五个策略快照、课程记录、PPO 日志、随机化和模型命令采样账本。评估资产包包括所有场景、逐回合输出与帧状态。用 Release 的 SHA256SUMS.txt 校验。

Playground v0.2.0 保留 Apache-2.0 源声明，Menagerie Go1、Rapid 参考代码和 RSL-RL 的许可证各自列于上游附带材料。所有源码及包的锁定来源与引用见 docs/LITERATURE_AND_SOURCE_AUDIT.md 和 configs/upstream.json。

AI 工具使用声明：Codex 参与资料检索与代码来源核验、课程与评估接口实现、实验调度和日志复算、图表生成与报告撰写。本报告所有数值取自训练和仿真日志。人工需核对课程提交与署名要求，并可用公开数据独立重算。"""))
    return out


def wrap(source, font, size, width):
    lines = []
    for paragraph in source.splitlines():
        if not paragraph:
            lines.append("")
            continue
        line, used = "", 0.0
        for ch, advance in zip(paragraph, font.char_lengths(paragraph, fontsize=size), strict=True):
            if used + advance > width and line:
                lines.append(line)
                line, used = "", 0.0
            line += ch
            used += advance
        lines.append(line)
    return lines


def build(details, font_path):
    target = Path("report")
    target.mkdir(exist_ok=True)
    title = "基于网格自适应指令课程的四足机器人运动控制能力提升与仿真验证"
    md = ["# "+title, "", "Go1 课程作业报告", ""]
    font = pdf.Font(fontfile=str(font_path))
    document = pdf.open()
    width, height, margin = 595, 842, 53
    navy, bright = (0.105,.19,.28), (.16,.33,.46)
    for idx, part in enumerate(details, 1):
        md.extend(["## "+part.title, "", part.text, ""])
        md.extend(f"![{item}](../figures/{item})" for item in part.figures)
        md.append("")
        page = document.new_page(width=width,height=height)
        writer = pdf.TextWriter(page.rect)
        page.draw_line((margin,63),(width-margin,63),color=bright,width=.8)
        writer.append((margin,50),"Go1 / 网格自适应指令课程",font,9)
        writer.append((margin,99),part.title,font,22)
        y = 133
        if idx == 1:
            for line in wrap(title,font,21,width-2*margin):
                writer.append((margin,y),line,font,21)
                y += 30
            y += 18
        size = 10.8
        for line in wrap(part.text,font,size,width-2*margin):
            if line:
                writer.append((margin,y),line,font,size)
            y += 16 if line else 8
        for image in part.figures:
            available = 782-y
            later = len(part.figures)-part.figures.index(image)
            card = min(285,available/later-12)
            assert card >= 120,(part.title,image,y)
            page.insert_image(pdf.Rect(margin,y,width-margin,y+card),filename=str(Path("figures")/image),keep_proportion=True)
            y += card+12
        assert y < 799,(part.title,y)
        page.draw_line((margin,796),(width-margin,796),color=bright,width=.6)
        writer.append((margin,813),"仿真实验与复算说明",font,8)
        writer.append((width-margin-42,813),f"{idx:02d} / {len(details):02d}",font,8)
        writer.write_text(page,color=navy)
    document.set_metadata({"title":title,"subject":"Unitree Go1 simulation course project","keywords":"Go1, PPO, Grid Adaptive Curriculum"})
    document.save(target/"REPORT.pdf",garbage=4,deflate=True)
    (target/"REPORT.md").write_text("\n".join(md).rstrip()+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", required=True,type=Path)
    args = parser.parse_args()
    build(pages(),args.font)


if __name__ == "__main__":
    main()
