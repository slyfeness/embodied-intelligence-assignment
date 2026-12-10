# Go1 强化学习课程作业

最终 Brax 项目入口为 [最终分析与提交](final_analysis/README.md)，包含正式评估复算、高速诊断、结论和课程交付。下方保留早期 RSL-RL 项目记录。

## 历史记录 · Go1 网格自适应指令课程

在 MuJoCo Playground v0.2.0 上，使用 RSL-RL 3.2.0 PPO 训练 Go1。比较固定时间课程 F、矩形自适应 B、网格自适应 G 和动作变化惩罚消融 G-R。每组使用三个独立训练种子，以相同预算和冻结的全域二维指令测试衡量跟踪。本文在 Go1 仿真中实现 Rapid Locomotion 的论文规则。 [论文及复现边界](docs/LITERATURE_AND_SOURCE_AUDIT.md)

| 资料 | 入口 |
|---|---|
| 课程报告 | [PDF 和完整原始数据](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-grid-adaptive-course-20261209) · [在线报告](report/REPORT.md) |
| 主要结果 | [主结果表](results/summary/MAIN_RESULTS.md) · [各组与逐种子指标](results/summary/group_metrics.csv) · [配对差值与区间](results/summary/paired_differences.csv) |
| 配置与试验索引 | [冻结参数](configs/frozen.json) · [冻结测试案例](configs/frozen_cases.json) · [图表索引](figures/FIGURE_INDEX.md) |
| 权重与复现 | [观测、动作和单回合加载](policies/README.md) · [数据文件及 SHA-256](results/summary/RELEASE_SHA256.json) |
| 过程回执 | [原生 PPO 短训与重载](results/smoke_checks/) · [清理记录](docs/CLEANUP.md) · [最终机械验收](results/summary/publication_checks.json) |

## 准备已锁定的依赖

建议 Linux、NVIDIA 驱动、CUDA 12、Python 3.11。源码版本和实际核心依赖由 [上游锁](configs/upstream.json) 与 [核心运行时版本](configs/runtime_versions.json) 与 [Python 包清单](configs/runtime_packages.txt) 记录。对新的 Python 环境安装列出的版本与 Playground 的依赖。CUDA 版本需满足本机驱动与 JAX、Torch 二者的要求。祝融运行使用已封存的软件环境；自定义环境可设 GO1_RUNTIME 为该环境绝对路径。运行时的 GPU 与 CUDA 路径由 tools/runtime.sh 载入。首次使用应通过下面两个冒烟入口。

从 Release 下载 `go1-grid-upstream.tar.gz` 和 `SHA256SUMS.txt`，核验校验和，在项目目录内解压该资产。压缩包带有官方固定源码快照、真实运行所用 Go1 资产和许可证。以下命令适用于准备阶段，服务器计算和解压按集群规则提交 Slurm。

```bash
sha256sum --ignore-missing -c SHA256SUMS.txt
mkdir -p vendor/upstream vendor/playground
tar -xf go1-grid-upstream.tar.gz -C vendor/upstream
tar -xf vendor/upstream/playground.tar.gz --strip-components=1 -C vendor/playground
mkdir -p vendor/playground/mujoco_playground/external_deps
ln -s "$PWD/vendor/upstream" vendor/playground/mujoco_playground/external_deps/mujoco_menagerie
```

## 从配置复现

在 Slurm 已分配的四张卡上运行以下入口。每张卡同时运行一个独立进程，实验入口读取对应开发或冻结配置。为保留原件，每次复现从干净运行目录开始，已有结果和发布资产可读。

```bash
bash tools/reproduce.sh smoke
bash tools/reproduce.sh smoke-eval
bash tools/reproduce.sh formal
bash tools/reproduce.sh formal-eval
```

只复算汇总和图片时，先从发布资产解压十二个训练包和评估包，保持其内部目录结构，再运行以下程序。配备 CPU 即可执行。

```bash
source tools/runtime.sh
export JAX_PLATFORMS=cpu
"$GRID_PY" -m tools.aggregate
"$GRID_PY" -m tools.figures
```

`go1-<组别>_<种子>-training.tar.gz` 保存该模型的五个检查点、随机化及课程记录、逐回合训练反馈和原始更新日志。`go1-grid-evaluations.tar.gz` 保存全部评估 CSV、仿真状态及 GPU 调度回执。`go1-grid-development.tar.gz` 单独保存开发回执与冒烟迭代。

## 来源与许可

第三方配置与资产的原 LICENSE 文件见 docs 和上游包。官方 Go1 环境、RSL-RL PPO、物理随机化和传感噪声均有独立来源。研究内改动为课程适配、终止及指标记录、评估和统计。 [源码审计](docs/LITERATURE_AND_SOURCE_AUDIT.md)
