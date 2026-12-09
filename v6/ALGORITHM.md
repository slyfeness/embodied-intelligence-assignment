# Go1 V6 可学习性采样

保留原 Go1 阶段二 PPO、奖励、动力学和速度采样。每个挑战区间和速度档用完整、冻结策略的二值测评得到成功率 p。等权平均三个速度档各自的 4p(1−p)，再按 ε=0.2 混入均匀探索。D0 保持均匀，D1 在第 0 轮锁定，D2 每 100 个 PPO 更新重估。计划受扰回合中 20% 从挑战区间采样，其余用 [0,3)，无扰回合仍占全部计划的 30%。已经启动的回合继续执行原抽样。回合账本分别记录起始条件、提前失败、真实施力和未完成预算。

公式借鉴 Rutherford 等的 SFL 优先级思想。它度量当前成功率的中间性，真实训练收益由 D2、D1、D0 和传统课程对照检验。[No Regrets](https://arxiv.org/abs/2408.15099) · [Rapid Locomotion](https://arxiv.org/abs/2205.02824) · [Scaling Rough Terrain Locomotion](https://arxiv.org/abs/2601.17428)
