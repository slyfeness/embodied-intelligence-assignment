# Go1 V7 证据索引

公开历史基线使用 [V6 固定提交 734a30f](https://github.com/slyfeness/embodied-intelligence-assignment/tree/734a30f0182369494b3b7cf91021e697c4833644/v6)。该提交包含正式清单、检查点与结果哈希、训练样例和曝光、以及各组的原始评估。V7 从该 Git 对象分支，报告分别标明原正式数据、无更新回放以及开发控制。

| 主问题 | 源码 | 配置／原始证据 | 复算、结果与边界 |
| --- | --- | --- | --- |
| 三种能力与真实配对 | [原评估配对](../eval/evaluate.py)、[原评分](../eval/metrics.py) | [V6 正式清单](../v6/configs/v6_formal_manifest.json)、[V6 正式逐回合](../v6/results/formal/)、[来源核验](results/capability_audit/source_audit.csv) | [复算](../tools/v7_capability.py)、[逐配对](results/capability_audit/paired_episodes.csv)、[能力分解](figures/01_capability_decomposition.png)、[配对矩阵](figures/02_paired_matrix.png)、[额外损失](figures/04_incremental_push_loss.png) |
| 高速窗、施力与非确定性 | [回放](../tools/v7_replay.py) | [剂量与重复样例](configs/v7_replay_manifest.json)、[逐控制步记录](results/paired_replay/) | [失败分解](results/summary/replay_window_failures.csv)、[重复性](results/summary/repeatability.csv)、[真实时序](figures/03_high_speed_traces.png) |
| 分数的预测与饱和敏感性 | [评分](../go1study/learnability.py)、[重建与拆分](../tools/v7_progress.py) | [V6 探测](../v6/results/probes/)、[实际曝光](../v6/results/training_exposure/formal/)、[预先锁定拆分](EXPERIMENT_PLAN.md) | [评分与差值](results/learnability_analysis/learnability_vs_future_progress.csv)、[逐种子](results/learnability_analysis/per_seed_correlations.csv)、[翻转与 Bootstrap](results/learnability_analysis/sampling_saturation_analysis.csv) |
| 干预控制与代价 | [原生 PPO](../go1study/rootcause_updates.py)、[共享探测](../tools/v7_control.py)、[新回合采样](../go1study/v7_session.py) | [开发评估清单](configs/v7_development_manifest.json)、[起点选择](configs/v7_controls.json)、[训练配置](configs/v7_train_plan.json)、[共用探测](results/shared_initial_probes/)、[逐回合与实际配置](results/controlled_training/) | [汇总程序](../tools/v7_aggregate.py)、[控制组结果](results/summary/controlled_metrics.csv)、[曝光和耗时](results/summary/controlled_exposure.csv)、[实际调度与 GPU 记录](results/summary/dispatch/)、[开发门槛](results/summary/gates.json) |
| 可复算性与交付 | [回归测试](../tests/test_v7.py)、[发布复算](../tools/v7_public_recompute.py) | [文件哈希](SHA256SUMS.txt)、[归档清单](MANIFEST.json)、[GitHub Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-v7-capability-aware-20261209) | [报告与限制](report/REPORT_V7.md)，独立复算回执在同一 Release |

控制步文件 pickle-free。NPZ 中 packet 的列名由 fields 给出，targets 对应各回合的前向与侧向指令，steps 给出第一回合截止点。超出首回合的样本存为 NaN。控制时长以对应 receipt 的 dt 标注。每个模型的主回放与两次重复均保留其样例、逐回合结果、诊断和 SHA-256。

训练归档包含三个更新位置的权重与归一化、真实训练样本和右截断状态、逐更新 PPO 诊断、课程与采样状态。Release 的 SHA256SUMS.txt 核验包字节，Git 中的 MANIFEST.json 也记录归档内每个文件。探测原始文件与逐回合评估可以直接在仓库读取。
