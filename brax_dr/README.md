# Go1 官方 Brax 基线 · 域随机化与正式验收

本分支从已公开的无域随机化开发版本 `4bac1910ebbd2879c6ed2860b0dac067b90b2377` 开始。沿用固定 MuJoCo Playground 源码、Go1 资产、四卡 JAX、官方 PPO 入口与配置。训练机制的唯一改动是官方 `--domain_randomization=True`。开发种子 9001 独立初始化，通过第一阶段标准后才开放正式种子 101、202、303。固定运动评估始终使用名义物理参数和同一份 13 类运动清单。

## 报告和配置

- [基线验收报告](reports/BASELINE_ACCEPTANCE.md)
- [逐种子逐条件记录](reports/MOTION_PER_CONDITION.csv) · [最终结果](reports/FINAL_PER_SEED.csv)
- [M2 域随机化核验](reports/M2_RANDOMIZATION.md) · [域随机化参数统计](reports/RANDOMIZATION_STATISTICS.csv)
- [上一轮实测运行配置](configs/previous_runtime.json) · [官方源文件核验](configs/upstream_receipt.json)
- [固定评价清单](../stage1/configs/formal_plan.json) · [验收的接触、转向和联合运动判据](configs/acceptance_extension.json)
- [发布文件和逐文件哈希](reports/ASSET_MANIFEST.json) · [原始数据与模型](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-native-brax-domain-randomization)

原训练配方、检查点计划和依赖版本来自上一轮 `runtime.json` 与 `effective_plan.json`。程序在进入训练前核对实际参数，只允许本种子与官方随机化函数在既有配置上变化。上一轮的逐控制步记录不再接入训练扫描，只在原优化器更新边界保存权重，并读出原生包装器实际构建的物理参数。训练期间的官方内部评估也使用官方随机化，独立留有参数快照。正式表格使用固定名义物理评估。

## 复现

准备 `vendor/playground` 为 MuJoCo Playground `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`，包括官方 Go1 assets。设 `GO1_RUNTIME` 指向符合锁定版本的 Python 环境。默认复用同仓 `tools/runtime.sh`，其中的路径面向本实验计算环境。使用同一个四卡 Slurm 作业，为冒烟、开发、正式训练依次执行：

```bash
bash brax_dr/run.sh smoke
bash brax_dr/run.sh development
bash brax_dr/run.sh formal
sbatch --chdir="$PWD" brax_dr/postprocess.sbatch
```

`development` 先训练再评估四个权重，然后写入 M3 结果。开发验收通过会生成 `brax_dr/data/FROZEN_FORMAL.json`，正式训练入口运行前会读取并核对。单种子训练和评价入口分别为 `bash brax_dr/run.sh train 101` 与 `bash brax_dr/run.sh assay 101`。三次正式训练依次运行，每次都用四卡。四个检查点的固定评估相互独立，可按四卡并行。

独立模型加载和回放入口为 `python -m brax_dr.assay 101 100 brax_dr/data`。需先把相应种子的原始证据解档到一个只含训练结果的新工作目录，保留原有相对路径和固定清单，另建空的评估输出目录，避免覆盖已封存结果。该入口比对官方检查点与最终导出的参数和归一化数组、重算确定性探针动作、跑冻结评估并记录 1000 步完整回放。输出的代表视频使用最终实际评估轨迹，按同工况 RMSE 中位数规则选取。

训练及评估使用 Apache-2.0 许可的 MuJoCo Playground，上游作品保留其已有许可。 [官方训练入口](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/learning/train_jax_ppo.py)
