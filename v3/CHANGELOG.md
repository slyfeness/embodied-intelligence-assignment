# V3 变更记录

本分支基于 V2 固定提交 52f751905ad1791fea35bd4753bca547cd9964f5。V3 只增加记录、诊断、评估和单因素对照。旧训练入口、课程实现、主分支和两版已发布数据独立保留。

- 新增 [历史日志对齐](../tools/rootcause_history.py)、[独立指标计算](../tools/rootcause_aggregate.py)、[原始数值复算](../tools/rootcause_recompute.py)、[图表](../tools/rootcause_plots.py)和[公开样本复算](../tools/rootcause_public_sample.py)。
- [冻结轨迹采集](../go1study/rootcause_probe.py)通过真实 Stage 2 仿真收集固定环境索引和全批首更新数据。[PPO 观测器](../go1study/v3_ppo_audit.py)记录采样、归一化、回报和原生优化步骤，不替换梯度与损失。
- [相同批次的 PPO 对照](../tools/rootcause_first_step.py)分别改变原配置的学习率、Adam 状态或调度。实环境 A1 只有 Critic 四维遮蔽，D1 关闭外力，C1 只有学习率变化。控制条件由[冻结配置](../configs/rootcause_controls.json)约束。
- [环境审计](../tools/rootcause_h4.py)检查随机动作、载入、自动重置和时间截断。[共享初始环境对照](../tools/rootcause_preforce.py)额外隔离施推计划本身与分别初始化的仿真路径。
- [回归测试](../tests/)和[证据索引](EVIDENCE_INDEX.md)随源码提交；权重和大型原始文件由 Release 提供。
