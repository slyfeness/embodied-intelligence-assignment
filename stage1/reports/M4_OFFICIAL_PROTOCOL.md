# M4 官方入口与实际配置

固定 MuJoCo Playground v0.2.0 提交 124a73fa3303f75a62f8fe04d329b829ed0ebdfb。实际走官方 learning/train_rsl_rl.py 的 main 和原生 RSLRLBraxWrapper、registry.load、官方随机化与 RSL-RL 3.2.0 OnPolicyRunner。Go1 官方配置在 locomotion_params.py 将训练上限设为 1,000 更新。入口默认分配 4,096 个环境，Go1 每次更新采集 24 步，每次完整训练共 98,304,000 步。

入口默认 MJX JAX，Go1 环境类本身默认为 Warp。执行使用入口默认的 JAX，足量 4,096 环境冒烟已经完成三次实际 PPO 更新。历史 M2 与 M3 复现 Warp 环境；官方复现开发与正式评估使用和官方训练相同的 JAX 物理后端。评价协议仍锁定原主项目成功误差定义、原有限步规则和名义物理参数。

官方生成含前后、侧向、偏航三维命令。回合内按原生时钟重新采样。没有使用 CourseBridge 固定整回合指令和课程分箱。官方超时、跌倒处理和缓存重置保持原样。源码中定时命令切换先计算该步观测、再改写内部下一指令，属于原生时间顺序；本轮没有修订该实现。定长评估通过受控固定目标避免测试阶段的命令变化。

工程适配只有四项。将官方硬编码日志根重定向到项目大盘。向 native wrapper 暴露 RSL-RL 3.2 日志构造所需的 cfg。用相同种子初始化 Torch、NumPy、Python，官方本来使用该种子初始化环境。附加更新回执和预定检查点副本，冒烟单独限制为三次更新。PPO、物理、奖励、噪声、随机化与 RSL 原生观测归一化没有改动。开发种子 9001，检查点 250、500、750、1000，三个验收种子为 101、202、303，均从空优化器与新初始化开始。

[官方训练入口](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/learning/train_rsl_rl.py) · [Go1 环境和命令时序](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/go1/joystick.py) · [官方 PPO 配置](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/config/locomotion_params.py)
