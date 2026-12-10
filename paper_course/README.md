# Go1 Brax 自适应指令课程

课程题目为《基于自适应指令课程学习的四足机器人运动控制能力提升与仿真验证》。学号、姓名待填写。赛道 A。

本轮始于 [已验收 Brax 基线](https://github.com/slyfeness/embodied-intelligence-assignment/commit/95770704f1a3b5213c9d6d8858dbc037a5fd58a5)。新训练沿用官方域随机化与感知噪声，Brax 单进程四卡数据并行。A 从完整空间均匀采样，B 按两个独立轴的加权课程，G 按联合网格的加权课程，G-R 将动作变化项系数置零。BASE 是旧权重在共同清单下的能力参照。原基线和课程实验各自封存。

- [论文与源码逐项核验](../docs/PAPER_REPRODUCTION_AUDIT.md)
- [冻结课程和评估配置](configs/frozen.json) · [已验收训练配置与依赖](configs/brax_baseline.json)
- [逐种子场景指标](reports/SCENARIO_BY_SEED.csv) · [分组统计](reports/GROUP_STATS.csv) · [配对差与区间](reports/PAIRED_DIFFS.csv)
- [正式报告源文件](report/REPORT.md) · [图表来源](reports/FIGURE_INDEX.csv)
- [GitHub Release](https://github.com/slyfeness/embodied-intelligence-assignment/releases/tag/go1-brax-paper-curriculum)

## 一键训练和评估

复跑使用新建的代码副本。如果从提交包复跑，先保留原封存目录，再把代码和资产复制到新的工作目录。训练和评估脚本会新建结果路径。第三方源码与许可证在 `vendor/`，Go1 模型资产在其中的 `external_deps/mujoco_menagerie/unitree_go1/`。Git 仓库中的轻量版需按 `configs/reference_sources.json` 获取作者固定文件，用 Playground 固定提交与 Menagerie Go1 资产补足相同目录。运行时使用 Python 3.11、JAX 0.6.2、Brax 0.14.2、MuJoCo/MJX 3.6.0 及实际配置指定的依赖。按自己的机器设置 `GO1_RUNTIME`。另准备 OpenCV、Matplotlib、Torch，报告重建用 PyMuPDF 1.26.7 与 Noto Sans CJK SC。

在四张 A800 的同一 Slurm 分配内运行，`CUDA_VISIBLE_DEVICES` 由作业设置。

```bash
bash paper_course/workflow.sh train-all
bash paper_course/workflow.sh evaluate-all
```

训练命令顺序执行四组冒烟、G 完整开发和 12 次正式训练。开发门禁须通过才能开始正式训练。每个结果目录只创建一次，复跑请使用新副本。评估命令使用同一固定清单，用四个独立进程分担组别，每次评估使用一张卡。提交包中的参考权重可直接用于评估。在只克隆源码的环境可设置 `GO1_BASELINE_ROOT` 指向已解档的上一阶段 `brax_dr/data/`。

模型采用 TorchScript 导出。 `paper_course/data/exports/<方法>_<种子>/actor.jit` 接收末维为 48 的浮点观测，输出 12 维 [-1,1] 动作。 `motor_targets()` 输出带默认角和 0.5 缩放的控制目标。用 `python -m paper_course.export_policy 原生权重.params 新输出目录` 重做独立加载、同输入 FP32 对比和 1000 步回放。已归档验证含实际动作、原生默认执行精度探针与控制回执。

基线额外场景含 7° 斜坡、带同初始态的 130 N 推力及无推力、0/1/2 倍感知噪声。固定评估不加载可变课程状态。按 [原始文件哈希](reports/RAW_FILE_MANIFEST.csv) 检查可追溯性。

## 提交

服务器归档名为 `学号-姓名-赛道A.zip`。GitHub 发布的同字节资产为 `Go1_Course_Submission_A.zip`。提交者填写实际信息后更名，核对 AI 使用声明，并保留原始归档与 SHA-256 以供复查。
