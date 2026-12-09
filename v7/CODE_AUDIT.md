# V7 代码审计

- V6 固定提交为 734a30f0182369494b3b7cf91021e697c4833644，树为 529402539240cf03dff9487a8e61146bdf197241。V7 从实际公开提交分支。
- eval/evaluate.py 从同一基础样例生成各剂量，记录 pair_id、episode、qpos/qvel、速度、方向、起始、时长和三组种子。eval/simulation.py 以 dynamics_seed 构建域随机化模型，用 reset_seed、noise_seed 分别初始化。V7 回放另逐个核验实际随机化字段一致。
- eval/metrics.py 用同一稳定窗函数评价虚拟及真实施推。普通无扰任务还要求完整回合存活和原跟踪奖励门槛。旧逐回合 CSV 无逐步速度和姿态，V7 配对回放保留了每一控制步。
- go1study/learnability.py 在每速度上算 4p(1−p)，三档等权取每扰动区间分数，再归一化并混合均匀概率。在总分接近零时，一次翻转可能大幅移动分配。
- V6 D1 与 D2 各自执行第 0 轮。V7 用 tools/v7_control.py 和 go1study/v7_session.py 确保每个起点的第 0 轮探测只有一个正式读件。原 PPO 路径、奖励、动作钳位和物理不变。能力采样复用相同的新回合启动入口，默认方法仍通过原采样函数。
- tools/v6_probe.py 在隔离的仿真和策略上执行，保留模型、优化器、训练存储和主 RNG 不变的回执。V7 仅添加可选探测种子。
