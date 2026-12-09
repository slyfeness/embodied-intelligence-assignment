# 策略使用与张量接口

`update_1000.pt` 是正式预算末尾由 RSL-RL 保存的权重。包含 Actor、Critic、经验归一化及优化器状态。`eval/run.py::load_policy` 重新构建同架构并严格加载张量。推理输出 PPO Actor 的均值动作。权重为 PyTorch 序列化文件，只加载可核验的本项目存档。

| 0 起始下标 | 策略观测 | 加性均匀噪声的半宽 |
|---|---|---|
| 0–2 | 机体系线速度 x、y、z（m/s） | 0.1 |
| 3–5 | 机体系陀螺三轴角速度（rad/s） | 0.2 |
| 6–8 | 机体系重力方向的三个分量 | 0.05 |
| 9–20 | 12 个关节位置减 home 姿态（rad） | 0.03 |
| 21–32 | 12 个关节速度（rad/s） | 1.5 |
| 33–44 | 前次控制动作 | 无 |
| 45–47 | 前向速度、侧向速度（固定 0）、偏航角速度 | 无 |

12 个关节依次为右前 FR、左前 FL、右后 RR、左后 RL，每腿顺序为 hip、thigh、calf。实际 XML 的右侧初值为 (0.1, 0.9, −1.8) rad，左侧为 (−0.1, 0.9, −1.8) rad。执行器目标 q = q_home + 0.5 clip(a, −1, 1)，每个控制周期内保持 5 个 0.004 秒仿真步。Critic 的 123 维和源位置见源码审计。

在已准备的四卡作业内，将当前进程限定到一张分配到的 GPU 后，可运行如下命令核验一条直行回合。正常运行到 1000 步，真实跌倒或数值失败可更早结束并单独记录。

```bash
source tools/runtime.sh
"$GRID_PY" -m eval.verify_minimal logs/formal/G_101/update_1000.pt --case 20 --out results/replay-g101
```

[评估参数](../configs/frozen.json) · [独立加载和固定速度回放](../eval/verify_minimal.py) · [官方关节控制及观测](../docs/LITERATURE_AND_SOURCE_AUDIT.md)
