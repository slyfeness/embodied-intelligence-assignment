# Go1 V5 证据索引

| 结论 | 方法与证据 |
|---|---|
| 无更新、真实 Stage 2 样本 | [入口](../../tools/v5_calibrate.py) · [逐回合数据与回执](../results/calibration/) · [标定配置](../configs/v5.json) |
| 训练前沿难度与 80% 判据 | [标定复算](../../tools/v5_calibration_summary.py) · [宽表](../results/v5_calibration_cells.csv) · [冻结依据](../configs/v5_course_locked.json) |
| V4 锁定参照 | [固定报告与度量](../../v4/report/REPORT_V4.md) · [复算基线](../results/v5_reference_v4.json) |
| 开发阶段稳定性、课表分离、真实剂量 | [门槛与曝光代码](../../tools/v5_gates.py) · [训练逐更新](../training/diagnostic/) · [逐回合剂量字段和验收](../results/v5_dev/) · [门槛账本](../results/v5_mechanism_gate.json) |
| 独立训练种子资格 | [种子锁](../results/v5_seed_lock.json) · [资格账本](../results/v5_base_gate.json) |
| 同种子主比较和最弱速度档 | [完整逐回合证据](../results/v5/formal/) · [所有配对差](../results/v5/summary/paired.csv) · [统计程序](../../tools/v5_aggregate.py) |
| 公开复算与归档 | [复算脚本](../../tools/v5_public_recompute.py) · [归档索引](../MANIFEST.json) · [SHA-256](../SHA256SUMS.txt) |
