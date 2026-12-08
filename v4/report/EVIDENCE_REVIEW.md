# 可追溯结论

| ID | 问题和结论范围 | 源码与重算 | 实际证据 |
|---|---|---|---|
| V4-01 | 原权重、独立种子和实际生效配置 | [训练入口](../../go1study/rootcause_updates.py) · [复核](../../tools/v4_verify_runs.py) | [开发权重审计](../results/input_qualification.json) · [种子锁](../results/v4_seed_lock.json) · [全运行复核](../results/v4_run_verification.json) · [每分支配置与日志](../training/) |
| V4-02 | 低学习率在 1,000 更新、四个开发分支上的通过范围 | [开发门槛](../../tools/v4_gates.py) · [独立 AUC 复算](../../tools/v4_public_recompute.py) | [门槛、逐回合与条件](../results/) · [开发曲线](../figures/01_development_stability.png) |
| V4-03 | 强幅值经开发模型检查，且相同条件的 Warp 复跑可能有数值差异 | [冻结评估器](../../tools/v4_eval.py) | [冻结情形与其 SHA](../results/v4_manifests.json) · [开发逐回合](../results/v4/dev/) |
| V4-04 | 实际施扰、C0 无扰和课程逻辑 | [课程](../../go1study/scheduler.py) · [账本](../../go1study/ledger.py) · [暴露复算](../../tools/v4_aggregate.py) | [每更新日志](../training/) · [完成回合暴露分布](../results/v4/summary/training_exposure.csv) |
| V4-05 | 所有新基础模型均保留，课程分叉使用事先定义的合格子集 | [基础验收](../../tools/v4_gates.py) | [原始种子与通过率](../results/v4_base_gate.json) · [逐回合](../results/v4/base/) |
| V4-06 | 主要和辅助的正式训练种子配对，研究结果受样本及工况限制 | [统计与重算](../../tools/v4_aggregate.py) | [正式逐回合](../results/v4/formal/) · [平均差和置信区间](../results/v4/summary/formal_paired_contrasts.csv) · [主比较](../results/v4/summary/primary_comparison.json) |
| V4-07 | 真实训练暴露和速度上限与最终性能关联，关键帧来自配对真实轨迹 | [绘图和回放](../../tools/v4_report.py) | [数据及图表](../figures/) · [帧来源](../results/v4/summary/frame_provenance.json) |
