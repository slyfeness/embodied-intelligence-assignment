# Go1 V3：策略退化根因诊断

[最终报告](report/REPORT_V3.md) · [源码审计](CODE_AUDIT.md) · [假设](HYPOTHESES.md) · [实验计划](EXPERIMENT_PLAN.md) · [证据索引](EVIDENCE_INDEX.md) · [变更记录](CHANGELOG.md)

V2 比较的固定输入为提交 [52f7519](https://github.com/slyfeness/embodied-intelligence-assignment/tree/52f751905ad1791fea35bd4753bca547cd9964f5)，其 [既有 Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v2-20261207) 提供六条被审计历史轨迹的完整训练账本、事件和原检查点。V3 使用其实际模型和现存评估，并新增冻结实验与必要的短控制。

## 证据和运行入口

| 需要核对什么 | 公开入口 |
|---|---|
| 基础模型能力、与 V2 配对的评估 | [1,500 个回合](results/m1/)、[原评估清单](../configs/eval_manifest_v2.json)、[逐种子复算](results/summaries/m1_recomputed.csv) |
| V2 退化时间及统计口径 | [6,000 行历史更新](results/historical_analysis/per_update.csv)、[同一扰动的检查点对照](results/historical_analysis/historical_checkpoint_evaluation.csv) |
| 真实观测、归一化和价值反事实 | [冻结小样本及配置](results/frozen_rollout/)、[五个基础 Critic 权重和统计](results/historical_analysis/base_checkpoint_statistics.json)、[完整逐步计算结果](results/recomputed/) |
| 学习率、恢复 Adam、自适应 KL | [四组×三种子原生 PPO 证据](results/update_diagnostics/)、[线下对照配置](../configs/rootcause_first_update.json) |
| 行走、恢复、削减 Critic 通道和去推 | [短控制逐回合](results/diagnostic/)、[训练更新与初始化](results/controlled_experiments/)、[固定对照配置](../configs/rootcause_controls.json)、[诊断评估清单](../configs/eval_manifest_v3_diagnostic.json) |
| 实际环境、重置、时间截断 | [框架实跑回执](results/environment_checks/)、[同状态初始扰动对照](results/preforce_state/) |
| 代码、版本、回归测试 | [复算代码](../tools/)、[RSL-RL/Brax 实际快照及许可证](diagnostics/upstream/)、[依赖及权重来源](results/reused/old_frozen_inputs.json)、[测试日志](tests/) |

运行命令中的 repo 指这个分支在本机的检出目录。GPU 复现沿用 [V2 的公开环境配置](../reproduction/server_README.md) 和 RSL-RL 3.2.0。项目路径、Slurm 账号、现有虚拟环境和 GPU 执行容器应改成读者自身对应值。源权重与公开文件先通过下面的校验。下载的历史、V3 诊断和复算输出分别存放。

### 独立复算

最小程序只依赖 Python 3 和 NumPy。它从公开 CSV 计算每个基础种子的无推成功、恢复和 AUC，从保存的原始动作、均值和标准差重算行为概率，并从单更新小样本重算对照 KL。发布复算回执为 v3/PUBLIC_RECOMPUTE.json。

~~~bash
python tools/rootcause_public_sample.py v3 --output /tmp/go1-v3-public-replay.json
~~~

完整复算在配套 Python 环境内运行。另准备一个临时输出目录，将下载的 v3/results 复制为其中的 results，将仓库 configs 链接到同目录。将 Release 的冻结大包解到该临时根。下列代码使用各自的输出路径，报告和图不会写入原始归档。

~~~bash
export GO1_PROJECT=/path/to/v3-replay-root
export PYTHONPATH="$PWD:$PWD/vendor/mujoco_playground"
python -m tools.rootcause_aggregate --v2-eval-dir "$PWD/v2/results/push"
python -m tools.rootcause_compare_conditions --controlled v3/results/controlled_experiments --frozen-updates v3/results/update_diagnostics --output /tmp/go1-v3-config-check.json
python -m tools.rootcause_recompute --weights "$GO1_PROJECT/weights"
python -m tools.rootcause_plots
python -m unittest discover -s tests -v
~~~

要复算历史窗口，可从 V2 Release 展开六条历史训练轨迹，再将相应根配置为 V3_V2_SOURCE，运行 python -m tools.rootcause_history。单次 PPO 重跑用 tools.rootcause_first_step，短实环境的配对重跑用 tools.rootcause_live_pair。需先从已核对的指定基础模型和评估清单构造独立目标目录。[实际实验计划](EXPERIMENT_PLAN.md)列出各脚本和诊断控制条件。

## 归档完整性与训练状态

[Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v3-rootcause-20261208) 分包提供三个冻结种子的全批次、诊断权重、短训练检查点和日志。直接可查的数据与大包内相对路径、文件字节数及 SHA-256 一起登记在 [MANIFEST.json](MANIFEST.json)，包 SHA-256 见 [SHA256SUMS.txt](SHA256SUMS.txt)。如需校验归档，下载到独立目录，在目录内执行 sha256sum -c SHA256SUMS.txt，再用 tar -tzf 列出内容，校验解出的文件与 Manifest 一致。

可用 [完整性校验工具](../tools/rootcause_verify.py) 直接验证检出的 Git 文件及下载归档，不必解压。运行 python tools/rootcause_verify.py . --assets /path/to/downloaded-release。

基础和短控制检查点保存 Actor、Critic、各归一化缓冲、动作标准差和 Adam。训练检查点另外保存完成更新数和诊断运行信息。独立 PPO 更新权重记录对应输入批次哈希，冻结 rollout 包存有统一批次和固定环境的状态证据。检查点未序列化整个模拟器、在途环境状态与完整随机数生成器状态，因此从旧权重启动是新分叉。恢复 Adam 也不会恢复旧仿真进程的随机轨迹。

作者许可证沿用仓库和各上游文件。V3 改动详见 [CHANGELOG.md](CHANGELOG.md)。
