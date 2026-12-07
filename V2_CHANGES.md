# Go1 V2 修改清单

V1 公开提交为 `95b8e8d2bbc97c33b2089d39d87a0593c740ae9a`，公开归档为 `go1-study-20261207`。新工作分支为 `go1-v2-20261207`。训练和评估分别存储 V2 原始数据，保留 V1全部 12 个模型和开发模型。验收、诊断和正式测试分别存档。

| 模块 | 文件和入口 | 变更及实验影响 |
|---|---|---|
| M0 | `TASK_CARD.md`、`results/V1_FROZEN.json` | 记下 V1 提交、报告、权重 SHA 和公开 Release，V2 单独计账 |
| M1 | `eval/metrics.py` 的 `summarize`、`first_stable_window` | 从每个真实未拼接回合分别算存活、任务成功、恢复及恢复且存活。幅值零记录虚拟窗口，提前跌倒进入计划受推主分母 |
| M1 | `eval/evaluate.py` 的 `manifest_for`、`run` | 每速度/方向/幅值统一条件，对旧权重用新指标重评。正式指标始终关联权重和清单 SHA |
| M1/M4 | `eval/simulation.py` 的 `EvaluationGo1`、`Simulator.simulate` | 按计划推力和相同初始状态评估，保存可回放的指定回合以及随机化后的参数。粗糙场景使用经过验证的工作区大小和迭代上限 |
| M2 | `go1study/training.py` 的 `main`、`StudyBridge`；`tools/v2_stage1.py` | 从公共基础权重分叉，包含 actor、critic、归一化统计。所有分支使用新建 Adam 和各自独立环境。开发试验只按预设的单变量顺序尝试 |
| M3 | `go1study/environment.py` 的 `_start_bits`、`_maybe_apply_perturbation`、`step`、`batched_step` | 第 3–6 秒一次预定扰动，回合固定指令与课程版本。复用原幅值、半正弦施力和 RSL-RL 重置，保留终止回合的统计快照 |
| M3 | `go1study/scheduler.py` 的 `register`、`maybe_update`；`go1study/ledger.py` 的 `consume` | 反馈从回合跟踪改为恢复并完成。用强度上缘和版本控制两类适应课程的同三档门槛，保留所有回合证据 |
| M3 | `tests/test_v2.py`、`tools/v2_smoke.py`、`tools/v2_verify_ledger.py` | 行为单测、实际施力与重置测试、按原始账本重算版本和更新 |
| M4 | `configs/{v2,study,eval_physics,runtime_capacity}.json` 和生成的冻结文件 | 固定种子、预算、入组验收阈值、扰动集合、接触求解工作区与 S4 的域外质量。最终回执记录实际生效来源 |
| M4 | `tools/v2_stage2.py`、`v2_efficiency.py`、`v2_stats.py` | 阻断未通过验收的基础模型，按种子配对对照并保留逐回合结果。固定预算取样用于样本效率，统计按训练种子汇总 |
| M5 | `tools/v2_plots.py`、`tools/v2_report.py` | 从原始曲线、固定测试与真实状态回放生成可追溯图表和报告 |
| 执行 | `tools/{runtime,v2_run,v2_launch,v2_after_m1,v2_cpu_tests}.sh`、`tools/v2_grid.py`、`README.md` | 分离工作目录与 V1 环境复用，用 Slurm 四卡调度并记录吞吐、时间和显存 |

## 基础验收迭代

正式资格筛选始终用冻结的 20 回合每档清单和同一阈值。未达标的完整正式尝试按配方归档，保留每个种子的模型、日志和全部评估。原奖励、跟踪权重 2.0、附加降低姿态奖励、去除零下限裁剪、750 更新预算及 Stage 1 学习率减半均作为有明确父配置的试验。旧条件和失败种子的产物不替换为中途权重。最终通过的是跟踪权重 2.0、姿态权重 0.5、原版奖励裁剪、Stage 1 学习率 0.00015、850 次更新的共同配方。Stage 2 的学习率按现有 PPO 保持 0.0003，预算固定 1,000 次更新。

## 粗糙地形数值验收

`eval/evaluate.py`、`eval/simulation.py`、`tools/v2_stage2.py` 和 `tools/v2_rough_cpu.sh` 把粗糙地形的求解配置单独记录。最初 Warp 迭代上限对照没有通过两台开发策略的配对成败门槛，原结果保留。本轮另用开发策略核验 CPU MJX JAX 的重复性与求解迭代上限敏感性。正式清单、控制频率、地形和策略不随求解器改变。通过的配置与警告筛查由 `tools/v2_rough_validation.py` 和评估回执记录。Stage 2 所有组在相同平地物理配置下训练。
