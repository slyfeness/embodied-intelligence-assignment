# Go1 官方 Brax PPO 开发种子 9001

本实验沿用第一阶段的 260 回合固定运动测试清单，检验官方 Brax 配方是否学会基础步态。训练只用开发种子 9001。训练录制和固定评估分别保存，实际环境步数以 `effective_plan.json` 为准。

- [结果与限制](reports/REPORT.md)
- [训练窗口统计](reports/training_windows.csv)
- [训练回合片段索引](reports/training_episode_segments.csv)
- [四个检查点 × 13 条件汇总](reports/fixed_motion.csv)
- [训练与评估时间对照图](reports/training_timeline.png)
- [逐原始文件 SHA-256](reports/RAW_FILE_MANIFEST.csv) · [Release 文件 SHA-256](reports/ASSET_MANIFEST.json)
- [原始数据和检查点](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-native-brax-dev-diagnostics)

## 复现

依赖的实际版本见 Release 中的 `brax_diagnostics/data/dev9001/runtime.json`。将 MuJoCo Playground 固定在 `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`，以 `vendor/playground` 引入，并准备其官方 Go1 及基础资源。训练调用原版 `learning/train_jax_ppo.py` 的 PPO 入口。未改动原生奖赏、指令采样、重置逻辑或训练名义预算。加载的 Brax 版本和训练接口由 `runtime.json` 及 `source_patches/` 核对。

在具备四张 CUDA 卡的 Slurm 分配下设置 `GO1_RUNTIME` 指向对应的 Python 环境，并从项目根目录执行 `bash brax_diagnostics/launch.sh --all`。单独的逐步等价性检查使用 `--smoke`，核验通过后可以单独用 `--train` 启动训练。工作目录和环境缓存保留在服务器大容量存储。训练通过后执行 `bash brax_diagnostics/evaluate_all.sh`。使用同一冻结计划从参数文件重放单个检查点可调用 `python -m brax_diagnostics.assay 100 brax_diagnostics/data`，其中 `100` 可替换为 `25`、`50`、`75`。评估为确定性推理，条件固定在原项目的 13 个指令和 20 个配对种子。

## 数据字段

- `training_windows/training_*.npz` 每个窗口有固定的 1000 个控制步。除一维采集时钟、环境 ID、PPO key 与常量表外，各数据阵列前两维为控制步 × 环境。 `tick` 从 0 起算，`global_step_before` 与 `global_step_after` 是跨全部训练环境计的步数边界。 `episode_id` 由官方周期重置块与块内自动重置计数组合，需与 `env_id` 联用。 `environment_step` 是动作采样时包装器持有的原生步数，自动重置后的首步记录可见前回合末步值。实际时间位置使用 `tick` 与 `episode_id`。
- `actor_command` 来自采样动作时的真实 Actor 观测。 `reward_command` 是同一控制步由奖励函数读取的环境命令。下一观测和下一环境命令分别保存。 `done`、`timeout` 和 `real_fall` 分列。 `qpos` 前三维为世界坐标，接着四维四元数表示姿态。 `qpos`、`motor_ctrl` 和速度字段取原生物理步结束时，`post_wrapper_qpos` 取原生重置包装之后。 `history_before_*` 与 `history_after_*` 保存动作、触地、命令重采样计时和随机数状态等。
- `action_gaussian_mean` 和 `action_exploration_std` 是实际采样分布的 tanh 之前参数。 `action_sample_raw` 是真实随机采样值。 `action_executed` 是 tanh 后交给环境的动作。 `motor_ctrl` 是仿真实际接到的目标控制量。 `reward_raw` 与 `reward_names`、`reward_weights` 对齐。 `reward_before_clip` 已乘控制 `dt`，`ppo_reward` 是优化器收到的训练奖励，此配置缩放为 1，未对超时另加价值补偿。
- `eval/{25,50,75,100}/steps.npz` 为固定测试逐步状态，同目录 `episodes.csv` 保存逐回合结果。 `valid` 在首次跌倒或数值错误后的部分为假。视频由最终模型实际被记录的逐步状态渲染。 `receipt.json` 定位到权重、测试清单、步级数据和视频对应回合。
- 训练的优势由 PPO 在每次打乱的小批次中计算。取不到直接对应录制动作的唯一原生优势时，美观重算值也不会写入证据。原生 PPO 若在采集时提供价值估计，文件中会出现 `rollout_value`。

官方源码遵循 MuJoCo Playground 随仓 Apache-2.0 许可，项目留有第三方许可证副本。环境、仿真、主训练器、评估判据沿用已引用来源。训练采样记录、四个预算检查点导出和证据校验为本次工程适配。 [官方入口](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/learning/train_jax_ppo.py)
