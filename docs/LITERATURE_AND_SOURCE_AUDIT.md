# 文献与源码核验

## 复现边界

Margolis 等把速度指令看作任务分布。论文第 III-D 节的 Box 分别按线速度和转向成绩扩展一维支持，Grid 要求两项均达标，并开放二维四邻域。第 III-E 节在公共指令网格按回合计算两种 RMSE，分别衡量 m/s 和 rad/s。本文在 Go1 和 MuJoCo 仿真中复现该课程机制。训练侧使用单个 PPO Actor 和带特权观测的 Critic。Mini Cheetah、Isaac Gym、教师—学生、真机试验和在线系统辨识均在本项目范围之外。 [RSS 论文第 III-D、III-E 节](https://arxiv.org/html/2205.02824#S3) · [扩展期刊版](https://doi.org/10.1177/02783649231224053) · [项目主页](https://agility.csail.mit.edu/)

作者公开仓库固定在 `f5143ef940e934849c00284e34caf164d6ce7b6e`（MIT）。`mini_gym/envs/base/legged_robot.py` 的 `_resample_commands` 先取旧 bin，在指令周期与最长回合长度的较小值上归一化两种跟踪回报，对训练环境调用 `RewardThresholdCurriculum.update`，再从新权重分布取样并清空累计量。发布版类使用严格大于阈值、在坐标范围内给相邻格增加 0.2 并截到 1，也增加成功格本身的权重。本文遵循论文及任务指定的二值支持、四邻域与达标包含等号。F 使用 25% 与 50% 两个预先安排的扩展点，B 分别采样两维，G 直接采样联合格；区间内独立均匀。维度、范围、边界处理和案例数据均由本项目固定。 [官方调用](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/f5143ef940e934849c00284e34caf164d6ce7b6e/mini_gym/envs/base/legged_robot.py) · [官方课程类](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/f5143ef940e934849c00284e34caf164d6ce7b6e/mini_gym/envs/base/curriculum.py)

## Go1 官方基线与适配

MuJoCo Playground v0.2.0 锁定在 `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`（Apache-2.0）。RSL-RL 3.2.0 保留官方 PPO、Adam、ELU 网络、归一化模块和超参数配置。卡间各自独立训练。同一正式种子在四组间共享初始网络和随机种子，独立训练种子才是统计单位。 [Playground v0.2.0](https://github.com/google-deepmind/mujoco_playground/releases/tag/v0.2.0) · [RSL-RL](https://github.com/leggedrobotics/rsl_rl)

- 观测 48 维。0–2 为带噪机体系线速度，3–5 为陀螺角速度，6–8 为投影重力，9–20 为关节位置减默认位置，21–32 为关节速度，33–44 为前次动作，45–47 为指令。
- Critic 的 123 维由该 48 维及陀螺、加速度计、重力、线速度、世界系角速度（各 3），关节位置误差、速度和执行力（各 12），四足接触（4）、足端线速度（12）、腾空时间（4）、机体外力（3）和扰动标记（1）构成。
- 12 维动作裁剪到 [-1,1] 后乘 0.5，加到默认关节角。官方控制时钟 50 Hz，物理 250 Hz，1000 个控制步上限。官方用机身向上轴的 z 分量小于零判跌倒。
- 感知噪声为独立均匀加性噪声。默认半宽依次为线速度 .1、角速度 .2、重力 .05、关节位置 .03、关节速度 1.5。正式噪声鲁棒性评估使用倍数 0、1、2，同案例共用随机数。实际物理随机化另记录体质量、质心、摩擦、关节阻力和转动惯量采样范围。
- 训练每回合固定一个命令，完整 1000 步作两项课程成绩的分母。跌倒或数值异常从不触发开放。箱形和网格课程只使用已完整结束的训练任务。新指令在原生自动重置后赋值。课程反馈直接复用官方未乘权的两条跟踪奖励。
- 评估使用相同官方 Go1 物理任务，公共分层平地网格覆盖全部 36 格。复杂地形是一块已知倾角的斜坡。扰动只用于测试，匹配有推和无推的初始条件、噪声种子和指定时刻；固定时域误差保留失败惩罚。静态评估不调用课程更新。

[官方 Go1 环境和奖励](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/go1/joystick.py) · [官方域随机化](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/go1/randomize.py) · [官方 RSL-RL 入口](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/learning/train_rsl_rl.py)

RSL-RL 3.2.0 的 runner 要求 VecEnv 提供 cfg 供日志记录，Playground v0.2.0 的桥接类没有暴露这一属性。本工程适配层提供实际原生配置的字典。冒烟失败日志保留。该修改不介入物理、动作、奖励和 PPO 更新。

重新启动后，桥接层暴露的维度 tuple 已按原生 wrapper 的返回结构拆出数值。随后短训及重载完成。四组 GPU 回执、直行和坡面文件哈希在 results/smoke_checks，失败启动 stderr 在开发归档。

[Rapid Locomotion 正式会议版](https://roboticsproceedings.org/rss18/p022.html) · [Demonstrating MuJoCo Playground 正式会议版](https://www.roboticsproceedings.org/rss21/p020.html)
