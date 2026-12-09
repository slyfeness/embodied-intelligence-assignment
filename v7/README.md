# Go1 V7

[报告](report/REPORT_V7.md) · [证据索引](EVIDENCE_INDEX.md) · [实验计划](EXPERIMENT_PLAN.md) · [GitHub Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v7-capability-aware-20261209)

## 独立复算

使用固定提交检出 V7，并下载 Release 的全部训练归档和 SHA256SUMS.txt。Python 环境沿用 [V6 版本](../v6/README.md)。在仓库目录运行以下命令，两个输出目录均应是新建的可写路径。

    export GO1_PROJECT=/path/to/empty/recompute-root
    python -m tools.v7_public_recompute "$PWD" /path/to/release-assets /path/to/recomputed "$(git rev-parse HEAD)"

复算校验 Git 文件、每个归档及归档成员，从历史评估和实际训练数据重建 M1 至 M4 表格，再用逐控制步记录独立检查恢复窗口。仿真与训练代码及源权重声明见各配置和归档回执。
