# Go1 课程作业 · 最终分析

本目录补充 `1cdc30d98062f597e481029ce788701476d989b8` 的正式实验。本轮只复算已有评估，并使用原最终模型补充高速工况的诊断回放。两轮的结果各自保留。

| 文件 | 内容 |
|---|---|
| [新版报告](report/REPORT.md) · [PDF 与完整提交包](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-final-analysis) | 正文、附录、实验图和最终提交材料 |
| [最终实验分析](FINAL_ANALYSIS.md) · [原始结果核验](RAW_RESULT_AUDIT.md) | 主结果、稳定性、分层贡献、诊断与边界扫描差异 |
| [指标总表](stats/GROUP_STATS.csv) · [配对差](stats/PAIR_CI.csv) | 各种子、均值、样本标准差和差值区间 |
| [分层结果](stats/STRATA_BY_SEED.csv) · [配对回合](stats/MATCHED_FINAL.csv) | 速度、转向、难度及结局迁移 |
| [课程暴露](stats/EXPOSURE_REGIONS.csv) · [逐格权重](stats/ACTUAL_EXPOSURE.csv) | 实际控制步计数和最早非零快照 |
| [高速诊断](stats/DIAGNOSTIC_BY_EPISODE.csv) · [实际帧](FRAME_INDEX.json) | 432 支诊断回合、机体系位移、足部接触和图像定位 |
| [导出模型复核](stats/EXPORTS.csv) · [图表索引](FIGURE_INDEX.csv) | 1000 步独立复核、动作误差和图表源文件 |

### 从课程提交包复现

完整提交包含原始正式数据、旧报告、冻结代码、第三方 Go1 资源及许可证，以及修订版分析。文件路径从 ZIP 根目录算起。按 [原工程说明](../paper_course/README.md) 设置 `GO1_RUNTIME` 并核对冻结依赖。工作目录使用新解压副本。祝融上的计算通过 Slurm 执行。

```bash
sha256sum -c SHA256SUMS_SUBMISSION.txt
source tools/runtime.sh
python -m final_analysis.audit
python -m final_analysis.behavior
python -m final_analysis.conditional
python -m final_analysis.figures
# 将 PyMuPDF 1.26.7 安装到同一环境，GO1_REPORT_FONT 指向 Noto Sans CJK SC 原始 OTF
python -m final_analysis.reporting
```

`final_analysis/replay.sh` 仅用于在预先分配的 GPU 上复跑固定诊断。它需要一个没有 `final_analysis/raw/{BASE,B,G}_*` 输出的运行副本，并对照 [冻结协议](protocol.json) 与 [回放源码哈希](PROTOCOL_SHA256.txt)。`python -m final_analysis.frames` 从保存的物理状态渲染关键帧。报告统计仍以原始正式评估为准。

`audit.py` 独立重建评估命令和统计，并核对 [此前的 SHA-256 账本](../paper_course/reports/RAW_FILE_MANIFEST.csv)。出版后的顶层 Release SHA 另从公开 Release 下载，ZIP 内的 SHA 清单用于验内容。统计审计参考 Kassis 等的 [Scientific Agent Skills](https://arxiv.org/abs/2609.00065)。

下载的课程提交包留有姓名、学号待填写字段。实际提交时按课程要求更名为 `学号-姓名-赛道A.zip`，并核对报告内 AI 使用声明。
