# 基于分速度扰动课程的四足机器人抗扰动训练与仿真验证

## 1　摘要与研究问题

本实验在 MuJoCo Playground v0.2.0 的 Go1 平地任务中考察推扰训练。保留原版 PPO、网络、机器人资产与奖励，在原施力机制上比较固定幅值上界、全局自适应上界与分速度自适应上界，最后移除动作变化惩罚作奖励消融。所有正式模型使用相同环境交互预算。四类评估使用同一冻结清单，难度仅由单独训练的开发模型标定。

正式训练包括 {models} 个最终模型，共评估 {episodes} 回合。平地受推时，全范围随机推扰基线的恢复率为 {base_s2:.1f}%，分速度自适应的恢复率为 {method_s2:.1f}%。本文同时报告种子分布、无扰跟踪、动作变化和失败率。结果只适用于当前仿真设定。

**关键词**　四足机器人，近端策略优化，速度指令课程，扰动恢复，域随机化

<div style="page-break-after: always;"></div>

## 2　相关工作与实验假设

Rudin 等通过在单台 GPU 上大规模并行仿真缩短了足式控制策略训练时间 [1]。MuJoCo Playground 将运动环境和 GPU 并行仿真封装成统一接口，也提供 RSL-RL 训练路径 [5]。本研究复用该路径，令四组之间的主要区别发生在任务采样和一项奖励消融层面。

Rapid Locomotion 的自适应指令课程把指令空间划分网格，根据当前表现扩展可训练的指令集合 [2]。本研究借鉴这一思想，把原本作用于单一幅值分布的上界改成速度档条件化的上界。与原论文的网格分配方式相比，本任务只维护三个速度档上的标量上界，底层施力和 PPO 都保持一致。Li 等根据学习进度自适应调节任务分布 [4]。Tiboni 等在域随机化中根据成功约束调整训练分布 [3]。本项目沿用这类反馈调节思路开展课程级迁移。

B2 对 B0 检验完整扰动课程的效果。B2 对 B1 检验速度条件化是否提供额外收益。B2 对 B3 检验动作变化惩罚的作用。未设置线性推力课程组，因此无法判断反馈式课程相对线性课程的效果。

<div style="page-break-after: always;"></div>

## 3　任务与策略输入输出

训练和评估的机器人为原版 Unitree Go1 资产。平地采用 `Go1JoystickFlatTerrain`，粗糙地形采用 `Go1JoystickRoughTerrain`。控制周期 0.02 s，物理子步 0.004 s，每回合最长 1000 个控制步。上游的真实跌倒条件读取 upvector 的 z 分量。时间截断由外层封装产生，和真实终止分开用于价值学习。

策略观察依次为局部线速度、陀螺仪角速度、投影重力、相对默认姿态的关节角、关节速度、上一步动作和局部指令。48 个输入均使用保存的经验归一化统计。策略结果裁剪至 [−1,1]，再以 0.5 缩放并加到默认关节角。PD 增益使用原版 Kp=35、Kd=0.5。没有开发真机状态估计器，局部线速度来自仿真。

[源码审计](../results/source_audit.md) 逐维列出观测噪声、执行器顺序和默认关节角。模型导出说明在 [policies](../policies/README.md)。

<div style="page-break-after: always;"></div>

## 4　奖励构成与敏感性分析设计

按固定版源码，总奖励为 rₜ = clip(Δt·Σwᵢfᵢ, 0, 10000)，Δt=0.02 s。跟踪速度和姿态项与能耗和动作变化项同时作用，非负裁剪施加在合计结果上。足清空项使用世界坐标中的足端高度。短时回放的姿态不替代回合汇总指标。

{reward_table}

B3 只将动作变化代价的权重从 −0.01 设为 0。评估仍计算各策略实际执行动作的平方差，保留动作变化总量和单位控制步变化量，便于分析早摔对累计指标的影响。

<div style="page-break-after: always;"></div>

## 5　原版非对称 critic、噪声和域随机化

原版 RSL-RL 入口已经将 `state` 接给策略、将 `privileged_state` 接给 critic。后者包含实际速度和 IMU、关节状态、足端接触与速度、力矩和推扰信息，提供更完整的价值估计。四组统一复用这一结构，actor 和 critic 都保存各自的归一化统计。两张网络各有三层 ELU 隐层，宽度为 512、256、128。actor 输出 12 维动作分布，critic 输出标量价值。评估使用 actor 的确定性输出。训练配置可在各模型的配置快照中核对。

观测噪声形式为 õᵢ=oᵢ+εᵢ，εᵢ~U(−sᵢ,sᵢ)。关节角、关节速度、角速度、投影重力和局部线速度的噪声半宽分别为 0.03 rad、1.5 rad/s、0.2 rad/s、0.05 和 0.1 m/s。上一个动作与指令不加噪。精确索引见 [源码审计](../results/source_audit.md)。

训练域随机化包括地面摩擦、各链节质量、trunk 附加质量和质心、关节摩擦、armature 及参考关节姿态。物理参数按并行环境抽样。统一的参数范围和实际评估时保存的参数，使不同方法的比较保持可复算。

<div style="page-break-after: always;"></div>

## 6　统一指令课程与一个自主改进

每回合先等概率抽取低、中、高速度档，再在档内均匀采样。三个档的边界分别为 0.3、0.6、1.0 和 1.5 m/s。偏航使用公共固定分布，侧向指令为零。前 10% 训练步内，下一回合采样的指令范围系数由 0.3 线性增加到 1。重置前已抽取的指令在回合内保持不变。推扰仅对预热之后开始且抽中受扰的回合开放，避免半个回合改变实验条件。

所有组沿用原版半正弦推力。幅值 a 的物理含义取决于持续时间、质量和力的作用位置。名义质量归一化冲量的连续近似为 a/π。实际离散外力和冲量存于逐回合训练日志与评估结果。

B0 的上界固定为 3.0。B1 的三档共享一个上界。B2 和 B3 各档维护独立上界，初值 0.6，步幅 0.3，限制于 [0.3,3.0]。每 25 次 PPO 更新读取当前批次真实受扰回合，每档至少 32 回合。全局控制在三档都满足样本量条件时按档等权平均，分档控制只消费当前满足条件的速度档。成功率达到 0.8 则上调，低于 0.6 则下调。存活和跟踪构成训练反馈，评估期间从未更新上界。

<div style="page-break-after: always;"></div>

## 7　统一训练预算与计算记录

实测探针冻结所有正式组和独立开发模型的预算：{envs:,} 个并行环境，{updates} 次 PPO 更新，每模型 {steps:,} 环境步。每张 A800 的并行进程数为 {slots}。模型取达到预算时的最终权重，正式评估结果不参与选择。

{timing_table}

表中的首次步时间包含首次 JIT 与首个实际 rollout 步的成本。稳态吞吐剔除首次更新。环境注册、reset、检查点写出和训练迭代耗时分别记录在每次运行的 JSON，原始 TensorBoard event 文件留在对应目录。受扰条件、动作变化与适应器参数以配置快照为准。

<div style="page-break-after: always;"></div>

## 8　开发模型标定、评估条件与指标

只用 B0/9001 完整训练后的权重为受推和粗糙地形标定难度。正式 S2 配置是 `{layout_s2}`，S3 配置是 `{layout_s3}`。逐候选成功数和测试回合保存在 [calibration.md](../results/calibration.md)。各正式模型每场景均评估 {test_n} 回合，指令、初始化姿态、物理参数种子和观测噪声种子按同一清单固定。S4 按训练域随机化边界设置 0.20 地面摩擦和相对名义值的 +1.50 kg trunk 质量。

{calibration_details}

粗糙地形预标定的日志曾出现接触缓存溢出，扩大缓存后又出现碰撞求解达到迭代上限。两轮预标定按技术异常隔离。S3 的接触缓存容量和碰撞求解上限随后统一冻结在 [eval_physics.json](../configs/eval_physics.json)。所有模型采用同一配置。正式首轮 S3 在 B3/202、B0/303 和 B1/303 出现约束工作区容量不足的诊断。首轮 S3 全部回执另存，随后只扩大数值求解工作区，按同一冻结测试清单重新评估全部 12 个权重的 S3。其余场景仍使用首次评估数据。物理输入、评估场景与权重保持一致。

{numerical_note}

S2 的主指标是在推力结束后 2 s 内找到连续 0.5 s 稳定窗口。窗口内平移误差严格小于 0.2 m/s，横滚和俯仰的绝对值严格小于 15°。有效窗口必须在 2 s 内完成，受推前失败的计划回合保留在分母。提前终止后不重置或拼接轨迹。

速度 RMSE 同时报告有效控制步版本和固定时域版本。固定时域在失败后的缺失段填入预先配置的 2.5 m/s 与该回合实测误差峰值中的较大值。S3 和 S4 的成功定义为存活完整回合且整段速度跟踪分数达到 0.8。横滚和俯仰按有效轨迹计算 RMS。

<div style="page-break-after: always;"></div>

## 9　主结果和三种子证据

下表按训练种子等权汇总。各项依次为均值 ± 样本标准差和 95% t 区间，区间未截断。S1、S2 和 S4 先在每个种子内把速度档等权汇总。完整指标和逐个种子的点在 [summary.csv](../results/summary.csv) 与 [主结果图](../figures/main_results_scenarios.png)。

{main_table}

S2 各种子恢复率如下。

{seed_table}

{notes}

每组只有三个训练种子。逐回合数据增加了对单个策略的测量精度，不能替代独立训练复现。配对区间对相同训练种子求差，再对差值计算区间。结果接近或区间跨零时保留不确定性。

<div style="page-break-after: always;"></div>

## 10　奖励消融、动作变化与成本权衡

{detail}

B2 与 B1 保持相同的动作惩罚，以全局上界和分速度上界的差异比较条件化。B2 与 B3 取消的是单个奖励项，训练和评估保留相同的动作裁剪与机械控制设置。查看 S2 的失败率、动作变化量和固定时域误差，可以分辨变化来自平滑度、幸存区间，或少数早摔回合。[消融图](../figures/ablation_B1_B3.png)

累计动作变化同时受回合长度影响，解释时优先与单位步动作变化、失败率一起看。如果恢复率提高但正常跟踪误差增大，或动作变化增加，这些结果反映权衡。没有达到明显差异时，单个成功关键帧不能作为总体提升的证据。

<div style="page-break-after: always;"></div>

## 11　训练暴露、地形泛化与关键帧

{caps_table}

终点上界只是课程状态。训练和测试结果须结合每档真实受扰回合数量与评估成绩解释。训练中档位可能停在低幅度，即使训练成功率较高也不能据此推断外推能力。三档上界的时间演化见 [上界图](../figures/curriculum_cap_curve.png)。

训练中抽中推扰的回合与实际达到首次推扰的回合是两件事。下表均以预热后开始且已完成的回合作分母，数据经 [训练账本复算](../results/training_validation.json)。

{exposure_table}

S2 按实际速度档给出三种子平均恢复率（%）。各档只包含固定清单中的速度和左右向条件。

{speed_table}

其中 S3 的源地形与平地训练不同，S4 的低摩擦和附加质量超出各自训练范围。关键帧从正式评估中提前指定的第一个回合取样，使用当次真实记录的位姿、扰动力、质量、摩擦、质心和关节参数。渲染路径为 {render_backend}，调用 MuJoCo 的运动学回放，没有重新生成演示轨迹。[关键帧来源](../results/figure_trace_receipt.json)

<div style="page-break-after: always;"></div>

## 12　结论、边界及复现核对

{conclusion}

正常跟踪、动作变化和失败率用于限制单项恢复指标的解释。

目前只验证固定速度档、仿真推扰和指定地形，也未引入真机状态估计。研究只覆盖当前预算的最终模型，不能外推更长训练、更高速度或额外地形。合成扰动不应直接转换为对现实机器人的安全边界。

复现入口、各阶段指令和固定版本在 [README](../README.md)。使用 B2/101 的导出模型独立运行的 S2 样例中，固定时域 RMSE 为 {minimal:.4f} m/s。详细回执见 [复核运行](../results/minimal_B2_101_S2.json)。正式评估清单的 SHA-256 为 `{manifest_sha}`。

<div style="page-break-after: always;"></div>

## 参考文献

[1] RUDIN N, HOELLER D, REIST P, et al. Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning[C]//Proceedings of the Fifth Conference on Robot Learning. PMLR, 2022, 164: 91–100. https://proceedings.mlr.press/v164/rudin22a.html

[2] MARGOLIS G B, YANG G, PAIGWAR K, et al. Rapid Locomotion via Reinforcement Learning[C]//Robotics: Science and Systems. 2022. https://arxiv.org/abs/2205.02824

[3] TIBONI G, KLINK P, PETERS J, et al. Domain Randomization via Entropy Maximization[C]//International Conference on Learning Representations. 2024. https://arxiv.org/abs/2311.01885

[4] LI Z, LI C, HUTTER M. Scaling Rough Terrain Locomotion With Automatic Curriculum Reinforcement Learning[J]. IEEE Robotics and Automation Letters, 2026, 11(8): 9295–9302. https://doi.org/10.1109/LRA.2026.3703486

[5] ZAKKA K, TABANPOUR B, LIAO Q, et al. MuJoCo Playground[C]//Robotics: Science and Systems. 2025. https://arxiv.org/abs/2502.08844

[6] AGARWAL R, SCHWARZER M, CASTRO P S, et al. Deep Reinforcement Learning at the Edge of the Statistical Precipice[C]//Advances in Neural Information Processing Systems. 2021. https://arxiv.org/abs/2108.13264

## 附录 A　超参数、指令与数据入口

| 部分 | 冻结参数 |
|---|---|
| PPO | 每次收集 24 步，更新 5 个 epoch、4 个小批次。学习率 0.0003，固定调度，裁剪系数 0.2，折扣 0.99，GAE λ=0.95 |
| PPO 目标与更新 | 熵系数 0.001，价值损失系数 1.0，启用价值裁剪，梯度范数上限 1.0，配置记录目标 KL 0.01 |
| 网络 | actor 与 critic 均为 512/256/128 ELU，初始动作标准差 1.0，保存两套观测归一化统计 |
| 推扰分布 | 预热后每个新回合以 0.7 概率启用推扰，事件间隔 1–3 s，持续 0.05–0.20 s，方向在水平面均匀采样 |
| 课程更新 | 每 25 次 PPO 更新检查，单档至少 32 个实际受扰回合。上界 0.3–3.0，初值 0.6，每次最多改 0.3 |
| 种子与预算 | 正式种子 101/202/303，标定种子 9001。每个最终权重使用 {steps:,} 环境步 |

- [任务配置](../configs/study.json)、[固定训练预算](../configs/training_budget.json)、[评估清单](../configs/eval_manifest.json)。
- [固定版源码审计与实际观测布局](../results/source_audit.md)、[标定原始数据入口](../results/calibration.md)。
- 每个训练目录的 configuration.json、receipt.json、iteration_times.jsonl、course_updates.jsonl、episodes.jsonl.gz 与 TensorBoard event 文件。
- [汇总数据](../results/summary.csv)、[种子级结果](../results/per_seed.csv)、[各速度档](../results/per_speed.csv)、[全量逐回合结果目录](../results/episodes/)。
- [图像与证据索引](../figures/FIGURE_INDEX.md)、[导出说明](../policies/README.md)、[交付检查](../results/delivery_check.md)。

## AI 工具使用声明

Codex 参与了来源审计、环境搭建、公共任务适配与课程调度代码、训练调度、清单校验、指标复算、绘图和报告初稿。训练与评估数字来自运行输出。作者最后核对研究结论、AI 辅助范围及 PDF 版式。

