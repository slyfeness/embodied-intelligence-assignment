# Go1 第一阶段：基础运动验收

**结论：未通过。** 三个官方原生 RSL-RL 种子各测试六档基础直行，360 个回合全部存活，0 个通过。阶段二没有启动。

- [最终验收与下一阶段决策](reports/M6_ACCEPTANCE.md)
- [历史统计与分向暴露](reports/M1_REVIEW.md)
- [冻结策略逐步运动](reports/M2_BEHAVIOR.md)
- [推理接口与回合重置](reports/M3_INTERFACE.md)
- [原生入口、训练设置和原始配置](reports/M4_OFFICIAL_PROTOCOL.md)
- [冻结清单与质量门槛](configs/formal_plan.json)
- [正式分档结果](reports/M5_NATIVE_TABLE.md)
- [校验、代码、原始仿真、日志与权重](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-native-baseline-stage1-20261209)

## 复核数据

发布中的 Motion_Evidence 包含三个旧权重的 120 条逐步轨迹、12 个真实视频，以及接口与重置对照。Development 包含官方冒烟、四个开发检查点的测评、以及原生命令复查。Official_101、Official_202、Official_303 各含对应种子的权重、配置、滚动日志、正式评估和视频。压缩包保持项目内的相对原路径。 [文件 SHA-256](reports/RELEASE_FILES.json) · [压缩包成员 SHA-256](reports/RELEASE_ARCHIVES.json)

准备已锁定的 Playground 和 RSL-RL 运行时后，在项目根目录通过 Slurm 运行 `stage1/run.sh`。开发、验收阶段分别为 `native-dev`、`development-eval`、`native-formal`、`formal-eval`。正式启动前使用 `stage1.freeze_acceptance` 封存独立清单。部署新目录时复用脚本中指定的保留四卡分配，或按本机构的 Slurm 规则调用同一分发模块。

读取已下载并校验的正式权重，可以独立重跑一组验收，也可以解压原件只重算。以下命令在相应 Slurm 作业内运行。

```bash
source tools/runtime.sh
"$GRID_PY" -m stage1.diagnose stage1/data/native/formal/101/update_1000.pt stage1/data/replay_101 --suite acceptance
# 原始数据解压完成后，可在 CPU 作业中执行：
export JAX_PLATFORMS=cpu
"$GRID_PY" -m stage1.baseline_summary
```

[历史固定工程与已有结果](https://github.com/slyfeness/embodied-intelligence-assignment/tree/3e52719b12b5f1322b4284cec301c914bbc653d7)
