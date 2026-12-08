# 源码与机制审计

## V1、V2 的证据与适用范围

V1 将推扰课程从基础训练开始共同运行，三种子各训 B0–B3。V1 的存活率曾把部分近似原地站立的策略归入成功。V2 以双阶段设计减少起点差异，并区分存活、正常运动、恢复及恢复且存活。V2 同一阶段里同时发生采样分布、学习率、优化器时序和 Critic 输入变化。因此 V2 能对照四种完整训练配方，阶段前后的差不能直接识别其中某一变量。历史范围以 V2 固定提交和现存原始检查点为准。

## 实际调用链

| 步骤 | 输入与调用 | 数据去向及直接作用 |
|---|---|---|
| Stage 1 | [资格门槛及顺序](../tools/v2_stage1.py#L24)，[训练入口](../go1study/training.py#L100)，固定种子、4096 环境、24 控制步、850 完成更新 | 保存完整 Actor、Critic、经验归一化和 Adam。用冻结清单验收正常运动 |
| Stage 2 切换 | [训练入口及加载](../go1study/training.py#L145)，同种子的最终基础权重，新的环境实例与运行种子 | Stage 2 开始即在完整速度范围。加载整份权重和统计，构造时初始化的 Adam 保持空状态 |
| Rollout | [原生 Runner](diagnostics/upstream/rsl_rl/runners/on_policy_runner.py#L62)，[PPO.act](diagnostics/upstream/rsl_rl/algorithms/ppo.py#L126) | 保存原始观测、Gaussian 原始动作、旧 log probability、行为均值和标准差、Critic 当前值 |
| 环境步 | [MuJoCo Playground Torch 桥](../vendor/mujoco_playground/mujoco_playground/_src/wrapper_torch.py#L160)，[V2 施力与重置](../go1study/environment.py#L84) | 出位裁剪至 [−1,1] 后进入仿真。上游步长 wrapper 与自动重置分开处理真实终止和时间截断 |
| 处理 rollout | [PPO.process_env_step](diagnostics/upstream/rsl_rl/algorithms/ppo.py#L139)，[经验归一化](diagnostics/upstream/rsl_rl/networks/normalization.py#L43) | 先用环境返回的下一观测更新 Actor/Critic 归一化。旧行为概率仍对应采样时各自的归一化。存储原始动作和原始采样观测 |
| 回报与优势 | [PPO.compute_returns](diagnostics/upstream/rsl_rl/algorithms/ppo.py#L170)，[Brax EpisodeWrapper](diagnostics/upstream/brax/training.py#L75) | 真实 done 阻断跨回合。纯超时补偿使用上游动作前的 `gamma · V(s_t)`。采用原生 GAE 与整批优势归一化 |
| PPO | [概率比与损失](diagnostics/upstream/rsl_rl/algorithms/ppo.py#L247)，[梯度裁剪](diagnostics/upstream/rsl_rl/algorithms/ppo.py#L372) | 新概率用优化时的归一化。以新旧概率比裁剪代理损失，联合 Critic 误差和策略熵。全模型梯度裁剪后执行 Adam |
| 课程 | [StudyBridge.complete_update](../go1study/training.py#L48)，[账本](../go1study/ledger.py#L24)，[上界调度](../go1study/scheduler.py#L28) | PPO 已完成后才消费该 rollout 的回合反馈。新上界和版本只影响下一批新回合，已经开始的回合保留旧方案 |
| 评估 | [加载脚本](../eval/model.py)，[评估仿真](../eval/simulation.py)，[逐回合指标](../eval/metrics.py) | 确定性均值动作与固定评估任务。训练使用完整速度区间和偏航，评估使用三种固定前进速度、零偏航及固定侧推时刻，比较时保留这一区别 |

## 两阶段真实变化

| 变量 | Stage 1 | Stage 2 | 来源 |
|---|---|---|---|
| Actor 和 Critic | 各种子独立训练 | 同种子同一起始 state dict，更新 0 后才可改变 | 预期 |
| 经验归一化 | Actor 48、Critic 123 维，各 83,558,400 样本 | 继承各维均值、方差和计数，再按上游每步更新 | 继承是设计，更新时机是框架 |
| 学习率 | 固定 0.00015 | 固定 0.0003，`desired_kl` 的自适应分支未启用 | 配置 |
| Adam | Stage 1 结束时有两阶矩和步数 | 新建空状态，保留源 checkpoint 供恢复对照 | 预期 |
| 动作 | 可训练的独立 Gaussian 尺度 | 原始尺度完整继承，随着更新继续训练。采样动作裁剪为物理执行动作 | 上游实现 |
| 奖励 | 速度跟踪权重 2、姿态 0.5，统一非负合计裁剪 | B0–B2 相同，B3 的动作变化惩罚归零 | 预期 |
| 速度指令 | 前 10% 从 30% 线性放大 | 从第 0 步使用完整指令范围。指令在回合内固定 | 预期 |
| 初始物理状态和域随机化 | 与训练种子绑定，各环境维护自己的实例 | 用同种子加 10000 重建物理状态及域随机化样本。四个叉之间共享随机化机制和运行种子 | 预期 |
| 外力 | 关闭 | B0 固定，B1/B2/B3 课程，70% 回合计划一次 3–6 秒推扰 | 预期 |
| Critic 特权输入 | 119–122 无变异 | 119–121 接收世界系推力，122 来自上游计时状态条件。该位不等于力始终非零 | 分布变化，强度待数值核验 |
| 真实终止和超时 | 同一 MuJoCo 判定及 Brax 包装器 | 共用，超时和物理终止分别透传 | 框架 |
| 自动重置 | 缓存该环境初始 data 和 obs，终止时重置 | 共用，V2 汇入新 command 和动作、足端历史。结束回合的度量在独立 packet | 框架与 V2 封装 |
| Advantage、Return 和 Value | 上游 PPO 的全部运算 | 算法相同。外力可能使相同 Critic 的输入和信用分配发生突变 | 机制待检验 |

快照中的 RSL-RL 3.2.0 和 Brax 关键文件来自实际安装环境，保留原版权说明。训练和评估在项目固定的 0.02 s 控制步、0.004 s 物理步及 MuJoCo Playground v0.2.0 资产上执行。
