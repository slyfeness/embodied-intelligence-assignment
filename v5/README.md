# Go1 V5

[报告](report/REPORT_V5.md) · [证据索引](EVIDENCE_INDEX.md) · [实验冻结](EXPERIMENT_PLAN.md) · [历史 V4](../v4/README.md)

本研究使用真实 Stage 2 状态和训练噪声标定 Go1 扰动剂量。开发门槛通过后才会启动独立正式训练。读取完整报告可查看实际执行范围。

在独立的服务器运行根中保留仓库源码及环境，设定 `GO1_PROJECT`。用 Slurm 分配加载 `tools/runtime.sh`。GPU 工作入口为 `python -m tools.v5_jobs`，按冻结方案的 calibration、dev、base、formal、test 顺序执行，同一组内先核对门槛证据。使用 `python -m tools.v5_eval --freeze` 冻结分开的评估清单，CPU 粗糙地形入口为 `python -m tools.v5_jobs rough`。参见 `tools.v5_gates` 的阶段门槛和 `tools.v5_calibration_summary` 的正式参数选择。

公开数据可用 `python tools/v5_public_recompute.py v5 --output /tmp/go1-v5-recomputed.json` 复算。所有原始训练权重、更新检查点和账本见 [Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v5-disturbance-course-20261208)，归档成员与 SHA-256 见 [清单](MANIFEST.json)。从 V4/V2 继承的训练器、机器人和第三方代码沿用原许可证。
