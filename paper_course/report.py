"""Render an evidence-driven Chinese course report and appendices."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import pymupdf as pdf

from paper_course.metrics import DATA,REPORT,ROOT,SEEDS,tab,csv_write

TITLE="基于自适应指令课程学习的四足机器人运动控制能力提升与仿真验证"
OUTPUT=ROOT/"report"
FIG=ROOT/"figures"
PAPER="https://arxiv.org/abs/2205.02824"
FONTPATH=Path(os.environ.get("GO1_REPORT_FONT",
    "/file_storage01/home/weiyu/lanyi/reports/go1-grid-cleanup-20261209/upstream/NotoSansCJKsc-Regular.otf"))
FIGURES={
    "01_framework.png":("图1　四卡采集和共享课程状态","paper_course/integration.py"),
    "02_box_vs_grid.png":("图2　矩形边缘分布与联合网格示意","paper_course/curriculum.py（示意）"),
    "03_training_and_learning.png":("图3　训练控制步奖励和固定测试学习曲线","paper_course/data/formal/*/course.jsonl；GROUP_STATS.csv"),
    "04_course_weights.png":("图4　矩形和网格的实际采样权重","ACTUAL_EXPOSURE.csv；paper_course/data/formal/*/course/*.npz"),
    "05_final_heatmaps.png":("图5　最终纵向误差、偏航误差与联合成功率","COMMAND_CELLS.csv"),
    "06_area_thresholds.png":("图6　误差阈值与有效控制面积","AREA_THRESHOLDS.csv"),
    "07_policy_comparison.png":("图7　共同任务下的基线和课程方法","GROUP_STATS.csv；SCENARIO_BY_SEED.csv"),
    "08_robustness.png":("图8　斜坡、推力与噪声场景表现","SCENARIO_BY_SEED.csv；各最终模型逐回合表"),
    "09_ablation.png":("图9　动作变化惩罚消融与对照","SCENARIO_BY_SEED.csv；PAIRED_DIFFS.csv"),
    "10_fundamental_keyframes.png":("图10　平地前进代表性实际评估回合","FIGURE_FRAMES_fundamental.json"),
    "11_slope_keyframes.png":("图11　斜坡代表性实际评估回合","FIGURE_FRAMES_slope.json"),
    "12_effective_regions.png":("图12　各格有效控制能力的跨种子一致性","COMMAND_CELLS.csv"),
    "BOUNDARY_EFFECTIVE_REGION.png":("附图　旧基线的逐种子有效控制区","BOUNDARY_CELLS.csv"),
    "BOUNDARY_HEATMAP.png":("图13　初始共同空间的旧基线边界检查","BOUNDARY.csv；BOUNDARY_CELLS.csv"),
}


@dataclass
class Page:
    title:str
    text:str
    figures:tuple=()


def output_value(stats,method,scene,measure,percentage=False):
    row,=[r for r in stats if (r["method"],r["phase"],r["scenario"],r["metric"])==(method,"100",scene,measure)]
    if not row["mean"]:
        return "缺少可定义的配对分母"
    k=100. if percentage else 1.
    u="%" if percentage else ""
    return f"{float(row['mean'])*k:.2f}±{float(row['sample_sd'])*k:.2f}{u}"


def paired(pairs,compare,scene,metric,pct=False):
    matches=[r for r in pairs if (r["comparison"],r["scenario"],r["metric"])==(compare,scene,metric)]
    if not matches:
        return f"{compare}　缺少完整的种子配对数据"
    row,=matches
    magnitude=100. if pct else 1.
    unit=" 个百分点" if pct else ""
    values=[float(row[k])*magnitude for k in ("mean","ci95_lo","ci95_hi")]
    return f"{compare}　{values[0]:+.2f}{unit}　95% 区间 [{values[1]:+.2f}, {values[2]:+.2f}]"


def pages():
    stats=tab(REPORT/"GROUP_STATS.csv")
    pairs=tab(REPORT/"PAIRED_DIFFS.csv")
    model=tab(REPORT/"TRAINING_COST.csv")
    validation=json.loads((REPORT/"VALIDATION.json").read_text())
    gate=json.loads((DATA/"DEVELOPMENT_GATE.json").read_text())
    seedrows=tab(REPORT/"SCENARIO_BY_SEED.csv")
    readout=[]
    for method in ("BASE","A","B","G","G-R"):
        s=output_value(stats,method,"expanded","success",True)
        a=output_value(stats,method,"expanded","area")
        f=output_value(stats,method,"fundamental","success",True)
        readout.append(f"{method}　扩展跟踪 {s}　面积 {a} m·rad/s²　原 13 类 {f}")
    effects={(r["comparison"],r["scenario"],r["metric"]):r for r in pairs}
    def statement(p1,p2):
        r=effects[p1,"expanded",p2]
        value=float(r["mean"])
        if float(r["ci95_lo"])>0:
            message="正向配对差的区间下界大于零"
        elif float(r["ci95_hi"])<0:
            message="负向配对差的区间上界小于零"
        else:
            message="三种子的区间包含零"
        label="联合成功率" if p2=="success" else "有效面积"
        status="均值提高" if value>0 else "均值降低" if value<0 else "均值相同"
        return f"{p1} 的{label}{status}，{message}。"
    improvements=[]
    for m in ("B","G"):
        greater=all(float(effects[f"{m} vs BASE","expanded",k]["ci95_lo"])>0 for k in ("success","area"))
        kept=all(float(r["success"])>=.9 for r in seedrows if (r["method"],r["phase"],r["scenario"])==(m,"100","fundamental"))
        if greater and kept:
            improvements.append(m)
    if improvements:
        conclusion="、".join(improvements)+" 相对已有可靠基线的两个主指标均有正向配对证据，且原基础指令仍能跟踪。"
    else:
        conclusion="当前三种子结果未同时支持自适应方法相对已有可靠基线的持续双指标改善。可在新预注册实验中用更多独立种子缩小区间，沿用当前测试清单。"
    budget=sum(int(r["environment_steps"]) for r in model)
    baseline=tab(REPORT/"BOUNDARY.csv")
    b0=sum(int(r["success_count"]) for r in baseline)
    btotal=sum(int(r["episodes"]) for r in baseline)
    fom=f"G 开发种子保留了 {gate['final_supported_cells']} 个正权重任务格，最终基本运动通过 {gate['final_fundamental']['success']}/260。"
    exposures=tab(REPORT/"ACTUAL_EXPOSURE.csv")
    progression=[]
    for method in ("B","G"):
        labels=[]
        for phase in (25,100):
            parts=[[r for r in exposures if (r["method"],r["phase"],r["seed"])==(method,str(phase),str(seed))] for seed in SEEDS]
            s=[sum(float(r["weight"])>0 for r in part) for part in parts]
            outer=[sum(int(r["actual_exposure"]) for r in part if int(r["i"]) not in range(4,8) or int(r["j"]) not in range(4,8)) /
                   sum(int(r["actual_exposure"]) for r in part) for part in parts]
            labels.append(f"{phase}%　正权重格均值 {sum(s)/3:.1f}，初始区外实际暴露 {sum(outer)*100/3:.1f}%")
        progression.append(method+"　"+"；".join(labels))
    info=[]
    info.append(Page("摘要与关键词",f"""同一控制策略需要同时跟踪前后速度和偏航角速度。高速度和高转向组合容易造成训练早期反馈不足。本文以已验收的 Go1 Brax 策略为能力参照，在共同任务空间内实现固定范围、矩形、网格和动作变化惩罚消融四组实验。

每组三个独立训练种子，共 {validation['formal_models']} 个从头训练的策略和 {budget:,} 个真实训练环境步。评估覆盖二维平地指令网格、斜坡、成对有推与无推及三档感知噪声。采用同一平地成功判据、逐回合数据和种子级配对比较。

{conclusion}

关键词　足式机器人；Brax PPO；指令课程；域随机化；运动控制

学号　[待填写]　姓名　[待填写]　赛道 A"""))
    info.append(Page("1　引言与相关工作","""指令条件策略把用户给出的速度目标映射为关节控制。在初始策略能力较低时，大量困难指令可使有效跟踪奖励稀少。Rapid Locomotion 以低速小范围作为起点，并依据跟踪回报扩张探索频率。矩形方法沿两轴分开更新，联合网格能针对速度和转向组合保留更细的采样结构。

大规模并行仿真提高了 PPO 的环境采样吞吐。MuJoCo Playground 提供本项目采用的 Go1 动力学、策略训练入口和带噪观测。本文沿用已通过验收的官方 JAX/Brax 基线，只对指令课程及预先固定的奖励敏感性做实验。

论文以 Mini Cheetah 为对象。本项目运行在 Go1 / MuJoCo 仿真，验证同类课程机制在这一配方下的表现。教师—学生、在线系统辨识及真机验证均不在本实验范围。"""))
    info.append(Page("2　MDP 与基础策略","""一个控制步由当前物理状态、运动指令、观测噪声和原生历史共同决定。Actor 观测 48 维。顺序为带噪机身线速、陀螺和重力各 3 维，关节位置差和速度各 12 维，上一动作 12 维，最后为前向、横向和偏航指令 3 维。

Critic 的 123 维加入真实陀螺、加速度、重力、线速度和世界角速度，关节状态、执行力、足端接触、端速、腾空时间与外力等字段。非对称 Actor–Critic、运行观测归一化和策略探索分布均由官方配置提供。

Actor 输出 12 维关节动作。确定性路径用高斯位置参数经过 tanh；训练时先从高斯抽样再做 tanh。目标角等于默认关节角加 0.5 倍动作。控制 50 Hz，物理 250 Hz。以躯干上轴 z 分量小于零作为跌倒，上限 1000 控制步。保留官方缓存自动重置、周期重置和原生命令时钟。"""))
    info.append(Page("3　奖励函数和敏感性","""总奖励为 clip(0.02×Σ w·r, 0, 10000)。记 c 为运动指令，v 为速度，ω 为角速度，q、q₀ 为关节角和默认角，a 为动作，τ 为驱动力矩。公式与实际训练配置的 16 个分量对应。

线速跟踪 +1.0　exp(−||c_xy−v_xy,body||²/0.25)
偏航跟踪 +0.5　exp(−(c_yaw−ω_z,gyro)²/0.25)
竖直速度 −0.5　v_z,world²
水平角速度 −0.05　||ω_xy,world||²
机身朝向 −5.0　机身上轴的水平分量平方和
站立约束 −1.0　||q−q₀||₁·I(||c||<0.01)
提前终止 −1.0　跌倒指示值
姿态奖励 +0.5　exp(−Σ α(q−q₀)²)，每腿 α=(1,1,0.1)
力矩 −0.0002　||τ||₂+||τ||₁
动作变化 −0.01　||a_t−a_(t−1)||²；G-R 只把该系数置零
功率 −0.001　Σ |q̇|·|τ|
足端滑动 −0.1　Σ ||v_foot,xy||²·接触·I(||c||>0.01)
净空 −2.0　Σ |z_foot−0.1|√(||v_foot,xy||₂)
摆动高度 −0.2　Σ (z_peak/0.1−1)²·初触地·I(||c||>0.01)
腾空时间 +0.1　Σ (t_air−0.1)·初触地·I(||c||>0.01)
软限位 −1.0　Σ [max(q_low−q,0)+max(q−q_high,0)]"""))
    info.append(Page("4　域随机化、感知噪声和训练框架","""沿用官方真实域随机化。地面摩擦取 0.4–1.0，各连杆质量乘以 0.9–1.1，躯干另加 ±1 kg，躯干质心各轴偏移 ±0.05 m。各关节静态摩擦乘以 0.9–1.1、转子等效惯量乘以 1.0–1.05，qpos0 各关节扰动 ±0.05 rad。原生包装器保存实际数组、名义物理与分位统计。

官方加性均匀噪声的半宽依次为机身线速 0.1、角速度 0.2、投影重力 0.05、关节角 0.03、关节速 1.5。外部评估使用同种子噪声，噪声场景只改变倍数。固定其他条件，有助于描述感知鲁棒性。""",("01_framework.png",)))
    info.append(Page("5　自适应命令课程","""A 始终在共同空间均匀抽样。B 分别归一化两个一维权重并独立抽格，联合概率为两个边缘概率相乘。G 和 G-R 将二维权重整体归一化并抽取联合格。所有方法以同一网格划分且在格内连续均匀采样。

两项跟踪分量分别与 0.8、0.5 比较。B 每轴独立，G 要求两项同时严格达标。按作者代码处理重复索引：成功格直接加 0.2 一次，每个成功样本的含自身闭邻域再加 0.2，重叠邻域累积，权重上限 1。图2为方式示意。""",("02_box_vs_grid.png",)))
    info.append(Page("6　工程适配与冻结评估","""训练保持平均约 5 秒的原生命令时钟，用真实执行的旧格绑定未加权的原始跟踪回报。合格自然段至少 50 步，段平均排除跌倒、超时和周期重置残段。全局权重每个采集批次更新一次，在四卡上聚合整数频数。该工程适配保留 PPO 更新，原运动命令的横向采样和奖励时序也保留。

主空间为前向和偏航两轴各 [−3,3]，格宽 0.5，课程初始区域各 [−1,1]。每个等面积格固定中心指令，10 个测试初始态。完整回合且纵速 RMSE≤0.3 m/s、偏航 RMSE≤0.35 rad/s 即成功。格内成功率≥0.8 计入主控制面积，单格面积 0.25 m·rad/s²。另绘制格平均联合误差阈值曲线。

原固定 13 类仍每条件 20 回合。辅助场景为 7° 斜坡、同初始条件下有推和无推、以及 0/1/2 倍噪声。所有提前终止回合保留，扩展场景的剩余步采用预先冻结的误差惩罚。三种子是统计单位，配对区间采用 t 分布。"""))
    learning = {m: output_value(stats,m,"learning_auc","success",True) for m in ("A","B","G","G-R")}
    info.append(Page("7　训练过程与学习效率",f"""旧基线在试扫扩展空间通过 {b0:,}/{btotal:,} 回合，13 类基础指令保持 780/780，因此保留共同范围。{fom}

正式模型由同一 PPO 配方和四卡运行，全部从随机初始化开始。相同种子在各方法间的初始参数哈希逐一匹配。本轮实际预算每模型 206,438,400 步，各检查点在优化器边界保存。图3左侧为真实 PPO 输入奖励在连续记录区间的均值，右侧为冻结主评估学习曲线。图13为基线试扫。

按 25%–100% 检查点的梯形积分、除以该预算区间长度，扩展跟踪成功率的曲线均值为 A {learning['A']}、B {learning['B']}、G {learning['G']}、G-R {learning['G-R']}。""",("03_training_and_learning.png","BOUNDARY_HEATMAP.png")))
    info.append(Page("8　实际课程推进","""图4显示 B 的轴权重乘积和 G 的联合权重。权重是采样分配依据，实际训练暴露量另以每个控制步计。ACTUAL_EXPOSURE.csv 保留每个快照、种子和格子的实际用步数，累积总量与全局训练环境步核对。A 的概率无推进，B 可独立扩张两个轴，G 的支持取决于同一旧命令段的两项成功。

记录同时区分完成、短段、跌倒/超时和官方周期重置残段。分岔段的 Actor 所见指令可能短暂落后，归因按奖励实际读取的命令。四设备的更新与拼接后单次更新经过实测比对。

"""+"\n".join(progression),("04_course_weights.png",)))
    info.append(Page("9　最终平地跟踪与有效区域","""图5每种方法展示最终三个种子的逐格纵速 RMSE、偏航 RMSE 和联合成功率均值。每个颜色值来自同一指令格与共同初始条件。下列统计按种子均值±样本标准差报告。

"""+"\n".join(readout),("05_final_heatmaps.png",)))
    info.append(Page("10　主对照与面积阈值",f"""{statement('B vs A','success')}{statement('G vs A','success')}
{statement('G vs B','area')}
{paired(pairs,'G vs B','expanded','success',True)}
{paired(pairs,'G vs B','expanded','area')}

论文式阈值曲线按两种格均值 RMSE 的数值之和判定，不把该曲线与预定 0.8 成功比例主面积混用。图6同时展示已有可行基线与四个新组。图12给出达到主判据的种子比例。""",("06_area_thresholds.png","12_effective_regions.png")))
    info.append(Page("11　与已有可行策略的比较",f"""{paired(pairs,'B vs BASE','expanded','success',True)}
{paired(pairs,'G vs BASE','expanded','success',True)}
{paired(pairs,'B vs BASE','expanded','area')}
{paired(pairs,'G vs BASE','expanded','area')}

{conclusion} 同一模型的多个评估回合作为测量，不能增加独立训练重复数量。基线在相同的扩展网格和基础指令上重新接受同一评估。""",("07_policy_comparison.png",)))
    best=["B","G"]
    robustness=[]
    for method in ("BASE",*best):
        robust=[output_value(stats,method,scene,key,True) for scene,key in
                (("slope","success"),("push","no_push_tracking"),("push","push_survives"),
                 ("push","recovered"),("push","push_loss_after_control_success"),("noise2","success"))]
        robustness.append(method+"　"+"　".join(robust))
    info.append(Page("12　复杂工况与推力恢复","""斜坡是在平地训练后的跨地形测试。推力在第 5 秒开始，峰值 130 N、8 控制步。恢复要求在窗口内连续 25 步满足速度误差与姿态阈值。跟踪成功、受推存活和恢复各有独立口径。匹配的无推/有推试验共用初始态和命令；额外单列无推成功而受推失败的条件比例。

下列各行依次为斜坡跟踪、无推跟踪、受推存活、恢复、无推成功后受推转坏、2 倍噪声跟踪，均按三个训练种子汇总。

"""+"\n".join(robustness),("08_robustness.png",)))
    info.append(Page("13　动作变化奖励消融",f"""{paired(pairs,'G-R vs G','expanded','action_step')}
{paired(pairs,'G-R vs G','expanded','roll')}
{paired(pairs,'G-R vs G','expanded','rmse_v')}
{paired(pairs,'G-R vs G','expanded','success',True)}

动作变化按每个实际有效控制步归一化，累计量仍可追溯。G-R 与 G 保留同一课程实现和预算，接受的命令分布可随学习反馈而不同。姿态、跟踪和成功率一起解读。""",("09_ablation.png",)))
    info.append(Page("14　平地与斜坡实际回放","""两个场景的代表样本来自同工况 RMSE 最接近中位数的回合，等值时用最小试验种子。图中时刻对应实际步号，两组各四帧。原始视频及步级姿态与控制量可从证据索引定位。""",("10_fundamental_keyframes.png","11_slope_keyframes.png")))
    info.append(Page("15　结论、复现与局限",f"""{statement('B vs A','success')}{statement('G vs A','success')}
{statement('G vs B','success')}{statement('G vs B','area')}{conclusion}

完成 MDP、官方奖励及敏感性对照、指令课程、多类域随机化、非对称 Critic、三种子对照及四场景评估。完整训练预算与权重核对见原始账本。{validation['complete_export_replays']}/{validation['export_receipts']} 个导出策略完成 1000 控制步独立回放。使用 TorchScript 保存归一化、状态到动作映射与原尺度关节目标。

局限包括训练种子只有三个、测试为仿真、网格中心评价不能覆盖格内所有状态，且参考方法环境与论文不同。跨地形和扰动是泛化测试。评估无独立无噪声训练对照。保留全部结果，课程目标的量化改善按上述证据验收。"""))
    info.append(Page("参考文献","""[1] MARGOLIS G B, YANG G, PAIGWAR K, 等. Rapid Locomotion via Reinforcement Learning[C]//Proceedings of Robotics: Science and Systems. 2022. DOI:10.15607/RSS.2022.XVIII.022.

[2] MARGOLIS G B, YANG G, PAIGWAR K, 等. Rapid locomotion via reinforcement learning[J]. The International Journal of Robotics Research, 2024, 43(4). DOI:10.1177/02783649231224053.

[3] ZAKKA K, et al. MuJoCo Playground[EB/OL]. 2025. https://arxiv.org/abs/2502.08844.

[4] RUDIN N, HOELLER D, REIST P, et al. Learning to walk in minutes using massively parallel deep reinforcement learning[C]//Conference on Robot Learning. PMLR, 2022, 164: 91–100.

[5] Google DeepMind. MuJoCo Playground v0.2.0[CP/OL]. Commit 124a73fa3303f75a62f8fe04d329b829ed0ebdfb.

[6] MIT Improbable AI Lab. Rapid Locomotion Official Implementation[CP/OL]. Commit f5143ef940e934849c00284e34caf164d6ce7b6e."""))
    info.append(Page("附录 A　配置、证据和实验编号","""实验编号为方法_训练种子_p预算比例。BASE 表示此前已正式验收的原生 Brax 策略。A、B、G、G-R 为本次共同扩展范围的新模型。原始测试文件以 expanded、fundamental、slope、push、push_control、noise0、noise1、noise2 命名。

正式配置读取 brax_baseline.json 与 frozen.json，依赖和实际打印参数逐运行保存。模型训练后保存 Brax 原生参数，转换导出文件的 TorchScript 独立加载、参数和动作等价账本同目录。训练配置不含仿真外扰，推力只在评估场景使用。

图1、图2为机制示意。图3源自各模型 course.jsonl 与 GROUP_STATS.csv。图4源为 ACTUAL_EXPOSURE.csv。图5对照 COMMAND_CELLS.csv，图6源为 AREA_THRESHOLDS.csv，图7、图8、图9来自逐种子和配对统计。图10、图11的时间、真实回合和视频帧索引见 FIGURE_FRAMES_*.json。图12源为 COMMAND_CELLS.csv，图13和附图源为初次扫描的 BOUNDARY_CELLS.csv。""",("BOUNDARY_EFFECTIVE_REGION.png",)))
    info.append(Page("附录 B　开源来源、复跑与 AI 声明","""MuJoCo Playground 提供仿真模型、Go1 任务、观测和原生训练入口，采用 Apache-2.0。论文作者提供加权命令课程及源码，采用 MIT。本项目完成二维适配、多卡课程更新、配对实验、真实评估和模型导出。固定第三方提交及许可证与工程同发。

复跑时按 README 先验证依赖、数据和课程测试，再按预先冻结的 M5 门槛完成开发运行。正式训练和所有评估原始文件均保留，审阅用图与统计可由脚本复算。TorchScript 最终模型保存默认关节角与动作目标缩放。

AI 工具使用声明（待学生核对）：Codex 参与论文与原代码核对、移植实现、数值测试、运行控制、数据统计、模型导出、图表生成与本稿编排。实验数字来自保存的报告与逐回合日志。真实仿真关键帧由对应评估回合渲染。学号和姓名留待提交人填写。"""))
    return info


def wrap(text,font,sz,width):
    for paragraph in text.splitlines():
        if not paragraph:
            yield ""
            continue
        line=""
        for char in paragraph:
            if line and font.text_length(line+char,fontsize=sz)>width:
                yield line
                line=""
            line+=char
        if line:
            yield line


def render(items,fontpath):
    OUTPUT.mkdir(exist_ok=True)
    doc=pdf.open()
    font=pdf.Font(fontfile=str(fontpath))
    md=["# "+TITLE,""]
    dark=(.10,.18,.23)
    for index,part in enumerate(items,1):
        md.extend(["## "+part.title,"",part.text,""])
        p=doc.new_page(width=595,height=842)
        p.draw_rect((0,0,595,62),color=None,fill=(.91,.96,.94))
        t=pdf.TextWriter(p.rect)
        t.append((49,38),"UNITREE GO1  /  四足机器人强化学习课程作业",font,10)
        t.append((49,99),part.title,font,22)
        y=129
        if index==1:
            for line in wrap(TITLE,font,21,497):
                t.append((49,y),line,font,21)
                y+=31
            y+=18
        for line in wrap(part.text,font,10.8,497):
            if line:
                t.append((49,y),line,font,10.8)
            y+=16.7 if line else 10
        for name in part.figures:
            caption,src=FIGURES[name]
            remaining=len(part.figures)-part.figures.index(name)
            card=min(315,(775-y)/remaining-24)
            assert card>=135,(part.title,y,card)
            p.insert_image((49,y,546,y+card),filename=str(FIG/name),keep_proportion=True)
            y+=card+12
            t.append((49,y),caption,font,9)
            y+=14
            md.extend([f"![{caption}](../figures/{name})",f"原始数据：{src}",""])
        assert y<780,(part.title,y)
        p.draw_line((49,795),(546,795),color=(.70,.77,.75),width=.7)
        t.append((49,814),"仿真验证 · 可复算课程作业",font,8)
        t.append((504,814),f"{index:02d} / {len(items):02d}",font,8)
        t.write_text(p,color=dark)
    assert 12<=sum(not x.title.startswith("附录") for x in items)<=20
    doc.set_metadata(dict(title=TITLE,subject="Go1 Brax curriculum learning"))
    path=OUTPUT/"REPORT.pdf"
    doc.save(path,garbage=4,deflate=True)
    doc.close()
    (OUTPUT/"REPORT.md").write_text("\n".join(md).rstrip()+"\n")
    with pdf.open(path) as checked:
        assert len(checked)==len(items) and "基于自适应指令课程" in checked[0].get_text()
        preview=ROOT/"control"/"pdf_previews"
        preview.mkdir(exist_ok=True)
        for i in (0,5,8,13,17):
            checked[i].get_pixmap(matrix=pdf.Matrix(.7,.7),alpha=False).save(preview/f"page-{i+1:02d}.png")
    csv_write(REPORT/"FIGURE_INDEX.csv",[dict(file=name,caption=caption,source=source) for name,(caption,source) in FIGURES.items()])


if __name__=="__main__":
    render(pages(),FONTPATH)
