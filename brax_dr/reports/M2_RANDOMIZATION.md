# M2 官方域随机化核验

**通过。** Go1 平地任务的注册器返回固定版本的 `go1.randomize.domain_randomize`。官方命令行开关把函数传给 Brax。Brax 为训练环境构建随机化包装器，并将包装后的模型按字段映射到原生 `reset` 和 `step`。核验读取包装器实际持有的 `_mjx_model_v`，并检查六个字段的映射轴均为 0。

| 物理输入 | 官方抽样 |
|---|---|
| 地面滑动摩擦 | 均匀 0.4 至 1.0 |
| 全部连杆质量 | 独立均匀乘以 0.9 至 1.1 |
| 躯干附加质量 | 另加均匀 −1 至 +1 kg |
| 躯干质心 | 三轴独立均匀偏移 −0.05 至 +0.05 m |
| 关节静态摩擦 | 各关节独立均匀乘以 0.9 至 1.1 |
| 转子等效惯量 | 各关节独立均匀乘以 1.0 至 1.05 |
| 参考关节姿态 `qpos0` | 各关节独立均匀偏移 −0.05 至 +0.05 rad |

16 个随机化模型实际执行 12 个控制步，动作 12 维、Actor 观测 48 维，观测、奖励、终态和广义位置均为有限数。原感知噪声仍生效，观测线速度与同状态未加噪速度的最大绝对差为 0.09985 m/s。冒烟输出和真实训练包装器的采样证据均已封存。

正式运行中，每卡 2,048 个模型样本按原生 Brax 实现复用给四张卡。官方内部评估使用另一套 128 个随机化模型。验收清单上的 13 类外部运动测试使用名义模型和原观测噪声。每个种子的包装器 JSON 保存实际绝对字段的名义值、最小、最大、均值、标准差与分位数，NPZ 保存原数组与实际随机键。连杆倍率和附加躯干质量的独立复算与包装器实际质量一致。未发现非有限值、负动态连杆质量或超出源码范围的样本。

[实际采样统计](RANDOMIZATION_STATISTICS.csv) · [上游固定实现](https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/go1/randomize.py) · [原始数组与冒烟回执](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-native-brax-domain-randomization)
