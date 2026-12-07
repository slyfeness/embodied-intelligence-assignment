# Go1 分速度扰动课程

## 项目与来源

祝融业务目录为 `/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum`。数据、日志、环境、权重、图表、报告与外部源码保存于此。自编源码和控制脚本保存在同名控制目录，经目录入口链接访问。

- **复现部分**：MuJoCo Playground tag `v0.2.0`，提交 `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`，[上游](https://github.com/google-deepmind/mujoco_playground/tree/v0.2.0)，Apache-2.0。精确源码归档与 LICENSE 在 vendor 下。
- **复现部分**：RSL-RL 3.2.0，BSD-3-Clause，复用 v0.2.0 提供的 PPO 参数、训练器、JAX→PyTorch 桥接、模型和归一化逻辑。许可证随依赖包保存于其 dist-info。
- **复现部分**：Go1 的 MuJoCo Menagerie 资产对应 Playground 所固定的上游提交 `1b86ece576591213e2b666ebf59508454200ca97`，Go1 子目录 LICENSE 保留，逐文件 Git blob 与 SHA-256 见 `results/go1_assets.json`。
- **公共适配**：`go1study/environment.py` 存放统一分档指令、回合内不改指令、预热与推扰抽样约定。原施力函数及奖励代码继承上游。评估、图像和放盘流程位于 `eval/`、`tools/`。
- **自主改进**：`go1study/scheduler.py` 根据受扰回合表现维护一个全局上界或三个速度条件化上界。B3 仅移除动作变化惩罚。

## 一键运行

以下命令在大盘项目目录下运行，依赖遵循直连下载规则。外部源码下载后以 SHA-256 锁定。清华 PyPI 镜像提供 Python 依赖。基础 PyTorch 2.10.0+cu128 与 CUDA 库从既有环境只读复用。JAX、Brax、MuJoCo、Warp 和 RSL-RL 使用 Playground 的锁版本。

```bash
SOURCE=$(sbatch --parsable -p gre -A professors -c4 --mem=8G -o logs/fetch-source-%j.log tools/fetch_source.sh)
ASSETS=$(sbatch --parsable --dependency=afterok:$SOURCE -p gre -A professors -c4 --mem=8G -o logs/assets-%j.log tools/fetch_assets.sh)
DEPS=$(sbatch --parsable -p gre -A professors -c8 --mem=20G -o logs/bootstrap-%j.log tools/bootstrap.sh)
# JOB_ID 为自己的四卡常驻分配。按组使用共享锁，不释放分配。
bash tools/launch.sh smoke "$DEPS" "$ASSETS" "$JOB_ID"
nohup bash tools/launch.sh pipeline "$DEPS" "$ASSETS" "$JOB_ID" > logs/go1-pipeline.log 2>&1 &
```

冒烟阶段生成 Go1 原版相机测试图、源码审计、四组开发种子短训练、独立 checkpoint 评估和关键帧回放。正式入口先用生产环境数测吞吐，再写入统一预算，顺序完成正式与开发训练、只用开发权重标定、冻结测试清单、评估、图片、导出和报告。

## 结果与复核

- 正式模型 `logs/train/B*/<种子>/final.pt` 带训练端归一化统计。B0/9001 只用来标定。B0/101 与 B2/101 的独立 JIT 输出位于 `policies/`。
- 在获配 GPU 的 Slurm 步骤内使用 `source tools/runtime.sh` 后执行 `"$PY" -m eval.verify_minimal --group B2 --seed 101 --scene S2`。
- 每回合完整指标位于 `results/episodes/`。训练受扰事件及离散力位于训练目录的 `episodes.jsonl.gz`，曲线原时序位于 TensorBoard event 文件和 `logs/csv/`。
- [源码审计](results/source_audit.md)、[难度标定](results/calibration.md)、[统计结果](results/summary.md)、[图像证据索引](figures/FIGURE_INDEX.md)、[报告草稿](report/REPORT.md)。所有结果仅保存于服务器。
