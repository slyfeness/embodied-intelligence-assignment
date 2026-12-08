# Go1 V4

[最终报告](report/REPORT_V4.md) · [冻结协议](EXPERIMENT_PLAN.md) · [证据索引](EVIDENCE_INDEX.md) · [改动](CHANGELOG.md)

V4 用两份已有模型验证 1,000 更新的低学习率微调，并按预定门槛约束新种子和正式课程的启动。V3 根因和短期结果见[固定父提交](https://github.com/slyfeness/embodied-intelligence-assignment/tree/a5eeef6cb7cf2ac0e3cda6a992b1d14e87446560)。

[冻结配置与评估工况](configs/) · [逐回合及汇总](results/) · [每更新 PPO 诊断与课程记录](training/) · [图表](figures/) · [检验日志](tests/)

独立验证以公开仓库检出件为输入，执行 python tools/v4_public_recompute.py v4 --output /tmp/go1-v4-recomputed.json。这会按实际完成范围从逐回合结果复算正式主指标或开发 AUC。完整统计用 tools.v4_aggregate，以逐回合评价、冻结配置及资格回执为输入。

公开 [Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v4-stability-course-20261208) 包含本轮普通与失败运行已保存的权重、Adam、检查点、原始轨迹/账本和可用的仿真回放。[SHA-256 清单](SHA256SUMS.txt) · [逐文件 Manifest](MANIFEST.json)

V4 权重保存 Actor、Critic、归一化、动作标准差与优化器。检查点不包括完整的 Warp 进程、在途回合或随机数生成器状态，从旧检查点开始是独立分叉。
