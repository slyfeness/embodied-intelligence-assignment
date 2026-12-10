# 论文机制与作者源码核验

## 论文比较与评价

Margolis 等在 RSS 2022 的 III-D 节比较完整范围均匀抽样、Box 的独立边缘分布和 Grid 的联合分布。论文的 Box 更新独立判断相应维度的跟踪回报。Grid 同时要求两项达标，论文示意用二值支持及二维四邻域。III-E 节先在同一格内对各回合的纵向、偏航时域 RMSE 分别取期望，再统计两种误差相加低于给定阈值的格子面积。论文第四节的排名仅是其 Mini Cheetah 工况的观察。 [RSS 论文 III-D、III-E、IV-A](https://arxiv.org/html/2205.02824#S3) · [期刊扩展版](https://doi.org/10.1177/02783649231224053)

本项目主成功判据为完整存活、纵向 RMSE ≤0.3 m/s 和偏航 RMSE ≤0.35 rad/s。等面积格子中成功比例 ≥0.8 才计入主有效区。附加曲线对照论文第 13 式，在固定网格中心评估，逐格计算平均回合 RMSE 之和，对低于每个阈值的格子求面积。格面面积为 0.5 m/s × 0.5 rad/s，单位为 m·rad/s²。横向指令在固定评估置零。训练中仍由 Go1 原生采样生成。

## 作者代码及阈值

固定提交 `f5143ef940e934849c00284e34caf164d6ce7b6e`。训练入口 `scripts/train.py:1–35` 继承基础 `Cfg`，再调用 `config_mini_cheetah`。该覆盖设置 10 秒重采样、开启指令课程及初始范围，保留基础类的纵向阈值 0.8 和偏航阈值 0.5。两类跟踪奖励权重分别为 1.0 和 0.5。实际构造的 VelocityTrackingEasyEnv 继承 LeggedRobot，在 step 中调用父类，未覆盖命令重采样和课程初始化。训练任务中实际构造课程的 `legged_robot.py:1014–1030` 指定 51×2×51 的前向、横向、偏航三维格。前向及偏航限制为 ±10，横向限制 ±0.6。初始赋权用被覆盖为 ±0.6、±0.6、±1 的三个中心轴范围。 [训练入口](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/f5143ef940e934849c00284e34caf164d6ce7b6e/scripts/train.py) · [训练覆盖配置](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/f5143ef940e934849c00284e34caf164d6ce7b6e/mini_gym/envs/mini_cheetah/mini_cheetah_config.py) · [基础配置](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/f5143ef940e934849c00284e34caf164d6ce7b6e/mini_gym/envs/base/legged_robot_config.py)

`legged_robot.py:494–544` 在步进回调中按时钟定位命令重采样，取旧格索引，使用命令时长与最长回合的较小值作分母，分别把阈值乘上实际跟踪奖励权重。权重表已经被乘以仿真控制步长，原实现中的评分和阈值具有相同因子。最终更新只用训练环境成绩，抽取新格和格内指令，再清空旧累计量。 [调用链及阈值](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/f5143ef940e934849c00284e34caf164d6ce7b6e/mini_gym/envs/base/legged_robot.py#L494-L544)

`curriculum.py:50–62,84–107` 按归一化权重抽格，在格内连续均匀抽样。成功条件是两项都严格大于阈值。NumPy 的直接索引赋值使同一批重复成功格直接增权一次。随后每个成功样本的坐标邻域各加一次，邻域包含自身，重叠贡献保留。每次增量 0.2，上限 1。原调用的邻域半宽为 0.5，检查各坐标的闭区间。 [作者权重更新与采样](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/f5143ef940e934849c00284e34caf164d6ce7b6e/mini_gym/envs/base/curriculum.py#L50-L107)

## Go1 / Brax 对应实现

用每轴 12 格覆盖 `[-3,3]`，初始 `[-1,1]` 的 16 个二维格权重为 1。末端闭区间的单点没有采样概率。A 自始全权重为 1。B 各轴独立归一化、独立抽样、独立评分和增权。G/G-R 用联合权重，两个原生未缩放跟踪分量均严格达标才更新。G-R 只调整训练的 `action_rate` 权重。官方内评沿用未消融奖励作为共同参照，外部运动指标按冻结清单计算。

状态包含旧指令格、未缩放两项回报和累计控制步数。原生奖励实际计算所使用的指令控制本步归属。以完整自然指令段实际长度归一化，沿用 0.8/0.5 阈值。为保留 Go1 的指数时钟，排除不足 50 控制步的自然段，以及跌倒、超时和 Brax 周期重置造成的残段。以上长度口径与作者固定周期的分母不同。全部组保留原生自动重置与上一动作历史。Brax 周期整批 reset 后，首个动作前刷新课程的纵向、偏航和对应观测槽位。通常命令重采样后的原生观测时差保留并计数。横向沿用原生转移。分配课程 extra key 采用已存在 key 的 fold-in，未推进原生随机流。

每个原生采集批次使用开始时的一份全局权重。每批 20 控制步结束后，先将本地成功频数在四卡整型归约，再应用直接占位掩码与邻域重叠计数，最后截断。下一批用更新后的课程。此处将原作者事件后即时更新改成了 163,840 个环境步一次，四组共用相同采集顺序。其余 PPO 更新、观测归一化、模型结构及仿真参数沿用验收过的 Brax 配方。静态评估不会驱动课程更新。

A、B、G 与 G-R 的初始配方、源码和证据均在独立分支。测试直接与作者原始 NumPy 类对照，覆盖重复索引、多个成功样本与重叠邻域。四设备的全局归约与把数据集中后一次计算的结果逐项核对。作者源码采用 MIT 许可，固定文件与 blob SHA 见实验目录的 `reference_sources.json`。MuJoCo Playground 为 Apache-2.0。
