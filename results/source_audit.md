# MuJoCo Playground v0.2.0 Go1 源码核查

上游固定修订 `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`。原版 48 维 actor 与 123 维 critic 的静态拼接检查，12 维动作、控制 50 Hz，物理 250 Hz，每回合 20 秒。运行时张量形状在各训练回执独立记录。原版真实失败条件是 upvector_z<0，时间截断由外层 wrapper 处理。

## 观测和动作

每个分量独立加均匀扰动，õᵢ=oᵢ+εᵢ，εᵢ~U(−sᵢ,sᵢ)。噪声总级别为 1。

| 0 基索引 | 参数 | 单位 | 半宽 |
|---|---|---|---:|
| 0 | 机体系线速度 x/y/z · x | m/s | 0.1 |
| 1 | 机体系线速度 x/y/z · y | m/s | 0.1 |
| 2 | 机体系线速度 x/y/z · z | m/s | 0.1 |
| 3 | 陀螺仪角速度 x/y/z · x | rad/s | 0.2 |
| 4 | 陀螺仪角速度 x/y/z · y | rad/s | 0.2 |
| 5 | 陀螺仪角速度 x/y/z · z | rad/s | 0.2 |
| 6 | 机体系投影重力 x/y/z · x | 无量纲 | 0.05 |
| 7 | 机体系投影重力 x/y/z · y | 无量纲 | 0.05 |
| 8 | 机体系投影重力 x/y/z · z | 无量纲 | 0.05 |
| 9 | 关节位置减默认姿态 · FR_hip_joint | rad | 0.03 |
| 10 | 关节位置减默认姿态 · FR_thigh_joint | rad | 0.03 |
| 11 | 关节位置减默认姿态 · FR_calf_joint | rad | 0.03 |
| 12 | 关节位置减默认姿态 · FL_hip_joint | rad | 0.03 |
| 13 | 关节位置减默认姿态 · FL_thigh_joint | rad | 0.03 |
| 14 | 关节位置减默认姿态 · FL_calf_joint | rad | 0.03 |
| 15 | 关节位置减默认姿态 · RR_hip_joint | rad | 0.03 |
| 16 | 关节位置减默认姿态 · RR_thigh_joint | rad | 0.03 |
| 17 | 关节位置减默认姿态 · RR_calf_joint | rad | 0.03 |
| 18 | 关节位置减默认姿态 · RL_hip_joint | rad | 0.03 |
| 19 | 关节位置减默认姿态 · RL_thigh_joint | rad | 0.03 |
| 20 | 关节位置减默认姿态 · RL_calf_joint | rad | 0.03 |
| 21 | 关节速度 · FR_hip_joint | rad/s | 1.5 |
| 22 | 关节速度 · FR_thigh_joint | rad/s | 1.5 |
| 23 | 关节速度 · FR_calf_joint | rad/s | 1.5 |
| 24 | 关节速度 · FL_hip_joint | rad/s | 1.5 |
| 25 | 关节速度 · FL_thigh_joint | rad/s | 1.5 |
| 26 | 关节速度 · FL_calf_joint | rad/s | 1.5 |
| 27 | 关节速度 · RR_hip_joint | rad/s | 1.5 |
| 28 | 关节速度 · RR_thigh_joint | rad/s | 1.5 |
| 29 | 关节速度 · RR_calf_joint | rad/s | 1.5 |
| 30 | 关节速度 · RL_hip_joint | rad/s | 1.5 |
| 31 | 关节速度 · RL_thigh_joint | rad/s | 1.5 |
| 32 | 关节速度 · RL_calf_joint | rad/s | 1.5 |
| 33 | 上一步裁剪动作 · FR_hip_joint | 无量纲 | 0 |
| 34 | 上一步裁剪动作 · FR_thigh_joint | 无量纲 | 0 |
| 35 | 上一步裁剪动作 · FR_calf_joint | 无量纲 | 0 |
| 36 | 上一步裁剪动作 · FL_hip_joint | 无量纲 | 0 |
| 37 | 上一步裁剪动作 · FL_thigh_joint | 无量纲 | 0 |
| 38 | 上一步裁剪动作 · FL_calf_joint | 无量纲 | 0 |
| 39 | 上一步裁剪动作 · RR_hip_joint | 无量纲 | 0 |
| 40 | 上一步裁剪动作 · RR_thigh_joint | 无量纲 | 0 |
| 41 | 上一步裁剪动作 · RR_calf_joint | 无量纲 | 0 |
| 42 | 上一步裁剪动作 · RL_hip_joint | 无量纲 | 0 |
| 43 | 上一步裁剪动作 · RL_thigh_joint | 无量纲 | 0 |
| 44 | 上一步裁剪动作 · RL_calf_joint | 无量纲 | 0 |
| 45 | 局部 x/y 指令、偏航率指令 · x | m/s、rad/s | 0 |
| 46 | 局部 x/y 指令、偏航率指令 · y | m/s、rad/s | 0 |
| 47 | 局部 x/y 指令、偏航率指令 · yaw | m/s、rad/s | 0 |

critic 输入由 actor 的带噪状态与真实 IMU、局部线速度、全局角速度、关节位置速度、力矩、足端触地／速度／腾空以及施力和推扰指示拼接。上游 RSL 入口已设置 policy=[state]、critic=[privileged_state]，桥接交付两个字段。四组共用，保持归一化并保存其统计。

桥接将动作裁剪到 [−1,1]，目标角 q0+0.5a。Kp=35.0，Kd=0.5。动作次序由实际模型执行器映射取得。

| 动作索引 | 关节 | q0 rad |
|---:|---|---:|
| 0 | FR_hip_joint | 0.10000 |
| 1 | FR_thigh_joint | 0.90000 |
| 2 | FR_calf_joint | -1.80000 |
| 3 | FL_hip_joint | -0.10000 |
| 4 | FL_thigh_joint | 0.90000 |
| 5 | FL_calf_joint | -1.80000 |
| 6 | RR_hip_joint | 0.10000 |
| 7 | RR_thigh_joint | 0.90000 |
| 8 | RR_calf_joint | -1.80000 |
| 9 | RL_hip_joint | -0.10000 |
| 10 | RL_thigh_joint | 0.90000 |
| 11 | RL_calf_joint | -1.80000 |

## 推扰、域随机化及奖励

原版默认启用推扰为 False。间隔 [1.0, 3.0] 秒，持续时间 [0.05, 0.2] 秒，方向在水平面均匀抽样。原施力为 F(t)=0.5 sin(πt/T)·m_torso·a/T，写入 trunk 外力张量。连续冲量除以名义 torso 质量为 a/π。机器人实际速度增量由整机质量、接触、控制和脉冲共同决定。离散积分直接从每个控制步真实外力求和乘 0.02 s，保留因 round(T/Δt) 与 inclusive 终点造成的偏差。

上游随机化为地面摩擦 U(0.4,1.0)、关节静摩擦乘 U(0.9,1.1)、armature 乘 U(1,1.05)、trunk 质心三轴加 U(−0.05,0.05) m、各刚体质量乘 U(0.9,1.1)、trunk 加 U(−1,1) kg，以及默认关节位置加 U(−0.05,0.05) rad。S4 的 0.20 摩擦和 +1.50 kg 从训练边界推出。

总奖励 r_t = clip(Δt·Σ wᵢ fᵢ, 0, 10000)，Δt=0.02 s。附录 A 的权重逐项一致。角速度跟踪使用陀螺仪 z 通道，姿态、全局角速度和竖直速度按原坐标系，触地首帧使用源码的接触滤波。

| 项 | 原版公式 | B0–B2 | B3 |
|---|---|---:|---:|
| tracking_lin_vel | exp(−Σxy(c−v_body)²/0.25) | 1.0 | 1.0 |
| tracking_ang_vel | exp(−(c_yaw−ω_gyro,z)²/0.25) | 0.5 | 0.5 |
| lin_vel_z | v_world,z² | -0.5 | -0.5 |
| ang_vel_xy | Σxy ω_world² | -0.05 | -0.05 |
| orientation | Σxy u²，其中 u 是机身向上轴在世界系的表达 | -5.0 | -5.0 |
| dof_pos_limits | Σ[max(软下限−q,0)+max(q−软上限,0)] | -1.0 | -1.0 |
| pose | exp(−Σ α(q−q0)²)，每条腿 α=(1,1,0.1) | 0.5 | 0.5 |
| termination | I(upvector_z<0)，不惩罚外层时间截断 | -1.0 | -1.0 |
| stand_still | Σ∣q−q0∣ I(‖cmd‖<0.01) | -1.0 | -1.0 |
| torques | ‖τ‖₂+‖τ‖₁ | -0.0002 | -0.0002 |
| action_rate | Σ(a_t−a_{t−1})² | -0.01 | 0 |
| energy | Σ∣q̇∣·∣τ∣ | -0.001 | -0.001 |
| feet_clearance | Σ∣foot_z−0.1∣ sqrt(‖v_foot,xy‖₂)，world frame | -2.0 | -2.0 |
| feet_height | Σ(peak_z/0.1−1)² I_first I(‖cmd‖>0.01) | -0.2 | -0.2 |
| feet_slip | Σ‖v_foot,xy‖² I_contact I(‖cmd‖>0.01) | -0.1 | -0.1 |
| feet_air_time | Σ(t_air−0.1) I_first I(‖cmd‖>0.01) | 0.1 | 0.1 |

## 溯源

- [mujoco_playground/_src/locomotion/go1/joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/locomotion/go1/joystick.py)
- [mujoco_playground/_src/locomotion/go1/randomize.py](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/locomotion/go1/randomize.py)
- [mujoco_playground/_src/wrapper_torch.py](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/wrapper_torch.py)
- [mujoco_playground/config/locomotion_params.py](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/config/locomotion_params.py)
- [learning/train_rsl_rl.py](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/learning/train_rsl_rl.py)
- [mujoco_playground/_src/mjx_env.py](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/mujoco_playground/_src/mjx_env.py)
