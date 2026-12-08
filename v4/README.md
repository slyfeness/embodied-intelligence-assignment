# Go1 V4

[最终报告](report/REPORT_V4.md) · [冻结协议](EXPERIMENT_PLAN.md) · [证据索引](EVIDENCE_INDEX.md) · [改动](CHANGELOG.md)

V4 用两份已有模型验证 1,000 更新的低学习率微调，并按预定门槛约束新种子和正式课程的启动。V3 根因和短期结果见[固定父提交](https://github.com/slyfeness/embodied-intelligence-assignment/tree/a5eeef6cb7cf2ac0e3cda6a992b1d14e87446560)。

[冻结配置与评估工况](configs/) · [逐回合及汇总](results/) · [每更新 PPO 诊断与课程记录](training/) · [图表](figures/) · [检验日志](tests/)

独立验证以公开仓库检出件为输入，执行 python tools/v4_public_recompute.py v4 --output /tmp/go1-v4-recomputed.json。这会按实际完成范围从逐回合结果复算正式主指标或开发 AUC。完整统计用 tools.v4_aggregate，以逐回合评价、冻结配置及资格回执为输入。

公开 [Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v4-stability-course-20261208) 包含本轮普通与失败运行已保存的权重、Adam、检查点、原始轨迹/账本和可用的仿真回放。[SHA-256 清单](SHA256SUMS.txt) · [逐文件 Manifest](MANIFEST.json)

V4 权重保存 Actor、Critic、归一化、动作标准差与优化器。检查点不包括完整的 Warp 进程、在途回合或随机数生成器状态，从旧检查点开始是独立分叉。

## 运行和独立审查

在独立运行根发布本分支源码、训练环境和冻结配置后设置 GO1_PROJECT。V2 两个开发输入可从 V4 的 dev-source 归档取得，原始 V2 配置见固定 V3 / V2 提交。既有 V2 实验根可以用 V3_V2_SOURCE 显式指定。

1. 开发训练用 tools.v4_qualification，然后用其 --eval 模式消费刚生成的完整检查点。在 CPU 作业内运行 tools.v4_gates develop。门槛只使用预先冻结的 V3 selection 输入。
2. 独立种子检查和清单冻结用 tools.v4_gates seeds 与 tools.v4_eval --freeze。长期合格后运行 tools.v4_formal base，加上 tools.v4_gates base。两项验收均须有真实回执。
3. 运行 tools.v4_formal push。各次提交都使用相同冻结计划，只消费尚未生成的分支。分支的中间能力检查使用 60 回合的基础资格清单。运行 tools.v4_formal ledger 后，才能运行正式 tools.v4_formal test。平地与低摩擦增重在 GPU 运行，粗糙地形用 CPU 任务数组运行 tools/v4_rough_job.sh。
4. CPU 复算用 tools.v4_verify_runs、tools.v4_aggregate、tools.v4_cost、tools.v4_report 和仓库的 unittest。报告计算覆盖所有实际记录的模型，并从终态账本读取各比较缺失的原因。

使用 tools/v4_verify_package.py 可验证检出的公开文件及 Release 压缩归档。程序直接校验每个成员，不执行档案内的代码，也不必解出到原实验目录。
