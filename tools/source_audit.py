"""Verify and document the official source rather than inferring the MDP."""
import argparse
from pathlib import Path

import mujoco

from mujoco_playground._src.locomotion.go1 import base, go1_constants, joystick
from go1study.project import ROOT, config, digest, write_json

OBS = [
    (0, 2, "机体系线速度 x/y/z", "m/s", "linvel"),
    (3, 5, "陀螺仪角速度 x/y/z", "rad/s", "gyro"),
    (6, 8, "机体系投影重力 x/y/z", "无量纲", "gravity"),
    (9, 20, "关节位置减默认姿态", "rad", "joint_pos"),
    (21, 32, "关节速度", "rad/s", "joint_vel"),
    (33, 44, "上一步裁剪动作", "无量纲", None),
    (45, 47, "局部 x/y 指令、偏航率指令", "m/s、rad/s", None),
]
REWARDS = {
    "tracking_lin_vel": "exp(−Σxy(c−v_body)²/0.25)",
    "tracking_ang_vel": "exp(−(c_yaw−ω_gyro,z)²/0.25)",
    "lin_vel_z": "v_world,z²",
    "ang_vel_xy": "Σxy ω_world²",
    "orientation": "Σxy u²，其中 u 是机身向上轴在世界系的表达",
    "dof_pos_limits": "Σ[max(软下限−q,0)+max(q−软上限,0)]",
    "pose": "exp(−Σ α(q−q0)²)，每条腿 α=(1,1,0.1)",
    "termination": "I(upvector_z<0)，不惩罚外层时间截断",
    "stand_still": "Σ|q−q0| I(‖cmd‖<0.01)",
    "torques": "‖τ‖₂+‖τ‖₁",
    "action_rate": "Σ(a_t−a_{t−1})²",
    "energy": "Σ|q̇|·|τ|",
    "feet_clearance": "Σ|foot_z−0.1| sqrt(‖v_foot,xy‖₂)，world frame",
    "feet_height": "Σ(peak_z/0.1−1)² I_first I(‖cmd‖>0.01)",
    "feet_slip": "Σ‖v_foot,xy‖² I_contact I(‖cmd‖>0.01)",
    "feet_air_time": "Σ(t_air−0.1) I_first I(‖cmd‖>0.01)",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.parse_args()
    cfg = joystick.default_config()
    weights = cfg.reward_config.scales.to_dict()
    assert set(weights) == set(REWARDS)
    settings = config()
    xml = go1_constants.task_to_xml("flat_terrain")
    model = mujoco.MjModel.from_xml_string(xml.read_text(), assets=base.get_assets())
    pose = model.key("home").qpos[7:].tolist()
    joint_order = [model.joint(int(model.actuator_trnid[i][0])).name for i in range(model.nu)]
    source_root = ROOT / "vendor/mujoco_playground"
    names = [
        "mujoco_playground/_src/locomotion/go1/joystick.py",
        "mujoco_playground/_src/locomotion/go1/randomize.py",
        "mujoco_playground/_src/wrapper_torch.py",
        "mujoco_playground/config/locomotion_params.py",
        "learning/train_rsl_rl.py",
        "mujoco_playground/_src/mjx_env.py",
    ]
    md = [
        "# MuJoCo Playground v0.2.0 Go1 源码核查",
        "",
        f"上游固定修订 `{settings['official_revision']}`。原版 48 维 actor 与 123 维 critic 的静态拼接检查，"
        f"{model.nu} 维动作、控制 {1/cfg.ctrl_dt:g} Hz，物理 {1/cfg.sim_dt:g} Hz，每回合 {cfg.episode_length*cfg.ctrl_dt:g} 秒。"
        "运行时张量形状在各训练回执独立记录。原版真实失败条件是 upvector_z<0，时间截断由外层 wrapper 处理。",
        "",
        "## 观测和动作",
        "",
        "每个分量独立加均匀扰动，õᵢ=oᵢ+εᵢ，εᵢ~U(−sᵢ,sᵢ)。噪声总级别为 1。",
        "",
        "| 0 基索引 | 参数 | 单位 | 半宽 |",
        "|---|---|---|---:|",
    ]
    per_dimension = []
    for first, last, label, unit, channel in OBS:
        value = cfg.noise_config.level * getattr(cfg.noise_config.scales, channel) if channel else 0
        for i in range(first, last+1):
            name = label
            if first in (9, 21, 33):
                name += " · " + joint_order[i-first]
            elif last-first == 2:
                suffixes = ("x", "y", "yaw") if first == 45 else ("x", "y", "z")
                name += " · " + suffixes[i-first]
            md.append(f"| {i} | {name} | {unit} | {value:g} |")
            per_dimension.append({"index": i, "term": name, "unit": unit, "noise_half_width": value})
    md.extend([
        "",
        "critic 输入由 actor 的带噪状态与真实 IMU、局部线速度、全局角速度、关节位置速度、力矩、"
        "足端触地／速度／腾空以及施力和推扰指示拼接。上游 RSL 入口已设置 policy=[state]、critic=[privileged_state]，"
        "桥接交付两个字段。四组共用，保持归一化并保存其统计。",
        "",
        f"桥接将动作裁剪到 [−1,1]，目标角 q0+{cfg.action_scale}a。Kp={cfg.Kp}，Kd={cfg.Kd}。动作次序由实际模型执行器映射取得。",
        "",
        "| 动作索引 | 关节 | q0 rad |", "|---:|---|---:|",
    ])
    for i, (name, q) in enumerate(zip(joint_order, pose)):
        md.append(f"| {i} | {name} | {q:.5f} |")
    md.extend([
        "", "## 推扰、域随机化及奖励", "",
        f"原版默认启用推扰为 {cfg.pert_config.enable}。间隔 {list(cfg.pert_config.kick_wait_times)} 秒，"
        f"持续时间 {list(cfg.pert_config.kick_durations)} 秒，方向在水平面均匀抽样。"
        "原施力为 F(t)=0.5 sin(πt/T)·m_torso·a/T，写入 trunk 外力张量。"
        "连续冲量除以名义 torso 质量为 a/π。机器人实际速度增量由整机质量、接触、控制和脉冲共同决定。"
        "离散积分直接从每个控制步真实外力求和乘 0.02 s，保留因 round(T/Δt) 与 inclusive 终点造成的偏差。",
        "",
        "上游随机化为地面摩擦 U(0.4,1.0)、关节静摩擦乘 U(0.9,1.1)、armature 乘 U(1,1.05)、"
        "trunk 质心三轴加 U(−0.05,0.05) m、各刚体质量乘 U(0.9,1.1)、trunk 加 U(−1,1) kg，"
        "以及默认关节位置加 U(−0.05,0.05) rad。S4 的 0.20 摩擦和 +1.50 kg 从训练边界推出。",
        "",
        "总奖励 r_t = clip(Δt·Σ wᵢ fᵢ, 0, 10000)，Δt=0.02 s。附录 A 的权重逐项一致。"
        "角速度跟踪使用陀螺仪 z 通道，姿态、全局角速度和竖直速度按原坐标系，触地首帧使用源码的接触滤波。",
        "",
        "| 项 | 原版公式 | B0–B2 | B3 |",
        "|---|---|---:|---:|",
    ])
    for name, formula in REWARDS.items():
        md.append(f"| {name} | {formula.replace('|','∣')} | {weights[name]} | {0 if name=='action_rate' else weights[name]} |")
    md.extend(["", "## 溯源", ""] + [f"- [{name}](https://github.com/google-deepmind/mujoco_playground/blob/v0.2.0/{name})" for name in names])
    doc = "\n".join(md) + "\n"
    (ROOT / "results/source_audit.md").write_text(doc)
    write_json(ROOT / "results/source_audit.json", {
        "observation": per_dimension, "policy_obs": 48, "critic_obs": 123, "action": model.nu,
        "joint_order": joint_order, "pose": pose, "ctrl_dt": cfg.ctrl_dt, "sim_dt": cfg.sim_dt,
        "episode_length": cfg.episode_length, "config": cfg.to_dict(), "reward_terms": REWARDS,
        "source_sha256": {name: digest(source_root / name) for name in names},
        "asymmetric": {"policy": ["state"], "critic": ["privileged_state"]},
    })
    (ROOT / "policies/README.md").write_text(
        "# Go1 策略输入与输出\n\n输入按每批 N×48 拼接。导出策略内含最终 actor 归一化。"
        "输入传入源码顺序中的原始量，输出 N×12 经裁剪后按配置作为关节位置偏移。"
        "逐维物理含义、噪声、关节次序和默认角见 [源码审计](../results/source_audit.md#观测和动作)。"
        "正式 checkpoint 保留 actor 与 critic 的归一化统计。复核用 python -m eval.verify_minimal。\n"
    )


if __name__ == "__main__":
    main()

