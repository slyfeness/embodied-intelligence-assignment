# 具身智能作业 · Go1 V2

[Go1 V5 扰动难度标定与速度条件化课程](v5/README.md)。

[Go1 V4 长期稳定性与分速度抗扰动课程](v4/README.md)。


[Go1 V3 根因诊断与可复算材料](v3/README.md)。

Go1 的第二版实验分支使用公共基础模型与三个速度档的受扰恢复训练。V1 冻结在 [原提交](https://github.com/slyfeness/embodied-intelligence-assignment/tree/95b8e8d2bbc97c33b2089d39d87a0593c740ae9a) 和 [原数据发布](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-study-20261207)。

- [V2 实验报告](v2/report/REPORT_V2.md)、[V1 新口径逐模型复评](v2/report/M1_V1_REEVALUATION.md)、[修改清单](V2_CHANGES.md)。
- [正式逐回合评估与统计](v2/results/push/)、[基础模型验收](v2/results/base/)、[图表](v2/figures/)。
- [完整训练数据与权重](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v2-20261207)、[SHA-256](v2/RELEASE_SHA256SUMS.txt)、[逐文件清单](v2/MANIFEST.json)。

用 Release 的 SHA256SUMS.txt 核对压缩包，再解压到独立的 V2 实验输出根。原日志路径为 `logs/base`、`logs/push`、`logs/dev` 和 `logs/queues`。Git 中的 V1 文件属于历史快照，V2 发布结果在 `v2/`。

## 祝融复现入口

运行环境沿用 V1 MuJoCo Playground v0.2.0、RSL-RL 3.2.0、JAX 和 MuJoCo Warp。参见 [原环境说明](reproduction/server_README.md)。复现前调整 `tools/runtime.sh` 和 `tools/v2_launch.sh` 中的路径与作业配置，输入 V1 的 12 个正式最终权重作为 M1 的只读输入。以下每个模块都通过 Slurm 执行。CPU 的 Python 命令须在 CPU 作业内、从 V2 项目根目录加载 `tools/runtime.sh` 后运行。已发布的冻结配置和回执可按 SHA-256 核验，复现实验使用独立输出目录。

```bash
bash tools/v2_launch.sh "$ALLOCATION" tools.v2_m1
bash tools/v2_launch.sh "$ALLOCATION" tools.v2_stage1 --develop --formal --start-variant track2_base850_half_lr
bash tools/v2_launch.sh "$ALLOCATION" tools.v2_stage2 --train-only

# 先完成开发种子的粗糙地形诊断，再由验证器冻结求解配置。
sbatch --array=0-5%3 -c 8 --mem=24G -o 'logs/M4-rough-cpu-diag-%A_%a.log' tools/v2_rough_cpu.sh diagnostic
# CPU Slurm 步骤中使用实际诊断作业号，等全部 array 元素完成。
python -m tools.v2_rough_validation --job "$ROUGH_DIAGNOSTIC_JOB"

bash tools/v2_launch.sh "$ALLOCATION" tools.v2_stage2 --evaluate-only
sbatch --array=0-19%8 -c 8 --mem=24G -o 'logs/M4-rough-formal-%A_%a.log' tools/v2_rough_cpu.sh formal
# 两批评估均完成后，在 CPU Slurm 步骤使用正式粗糙评估作业号。
python -m tools.v2_stage2 --summarize-only --rough-job "$ROUGH_FORMAL_JOB"

bash tools/v2_launch.sh "$ALLOCATION" tools.v2_m5_gpu
sbatch -c 8 --mem=16G tools/v2_m5_cpu.sh
```

评估指标和验收由各模块落盘。结果整理使用 `tools.v2_verify_ledger`、`tools.v2_plots` 和 `tools.v2_report`。真实关键帧通过 `tools.v2_plots --render-only` 在获配 GPU 的步骤中生成。

## V1 历史项目入口


## Go1 分速度扰动课程

使用 MuJoCo Playground v0.2.0 和 RSL-RL PPO，比较固定推扰、全局自适应、分速度自适应以及去掉动作变化惩罚四种配置。正式训练使用 3 个种子，共 12 个模型。每个模型评估 4 个场景，每个场景 100 回合。

B2 的平地受推恢复率为 67.0%，B0 和 B1 分别为 42.5% 和 64.3%。三种子配对区间均包含零，本实验未确认分速度课程有稳定收益。

| 材料 | 入口 |
|---|---|
| 实验报告 | [REPORT.md](report/REPORT.md) |
| 源码、评估与配置 | [go1study](go1study/)、[eval](eval/)、[tools](tools/)、[configs](configs/) |
| 逐回合数据与汇总 | [episodes](results/episodes/)、[summary.csv](results/summary.csv)、[标定](results/calibration.md) |
| 图表及原始曲线 | [图表索引](figures/FIGURE_INDEX.md)、[曲线 CSV](logs/csv/) |
| 导出策略 | [policies](policies/) |
| 训练原始账本、权重和运行日志 | [GitHub Release](../../releases/tag/go1-study-20261207) |
| 发布清单与校验 | [逐文件清单](MANIFEST.json)、[下载包 SHA-256](RELEASE_SHA256SUMS.txt) |

## 获取完整项目

克隆仓库，再从 Release 下载五个压缩包及 SHA-256 清单。在下载目录运行 `sha256sum -c SHA256SUMS.txt`，随后将五个包解压到仓库根目录。压缩包保留原有的 `logs/train/`、`logs/smoke/`、`logs/probe/` 等相对路径。每个训练组合的最终权重、阶段检查点、训练回合账本、TensorBoard 事件与运行配置都在对应目录。开发模型 B0/9001 位于 B0 下载包。

依赖版本和祝融复现命令见[原始运行说明](reproduction/server_README.md)。代码保留原实验的集群路径。迁移到其他机器时需调整项目根路径、环境路径和作业启动配置。Python 环境和编译缓存可按锁定依赖重建。

MuJoCo Playground 和 Go1 资产保留各自许可证。实验局限、源码审计及 AI 工具使用声明见[报告](report/REPORT.md)。

- [Go1 V6 可学习性引导的扰动课程](v6/README.md)
