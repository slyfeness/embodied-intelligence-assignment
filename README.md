# 具身智能作业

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
