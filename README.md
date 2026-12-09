# 基于网格自适应指令课程的四足机器人运动控制

使用 Unitree Go1、MuJoCo Playground v0.2.0 和 RSL-RL 3.2.0。比较固定时间指令课程 F、矩形自适应 B、网格自适应 G，以及取消动作变化惩罚的 G-R。主要证据为公共二维指令网格的跟踪成功率与覆盖。课程依据为已发表的 Rapid Locomotion，训练与评估仅限仿真。

- [旧项目清理回执](docs/CLEANUP.md)
- [文献、源码与复现边界](docs/LITERATURE_AND_SOURCE_AUDIT.md)
- [固定上游版本](configs/upstream.json)
- [课程实现和单元测试](curriculum/method.py)

开发入口为 tools/phase.py。正式运行通过独立开发验证、锁定正式配置后启动。旧发布历史可通过 GitHub 的原分支与 Release 查看。
