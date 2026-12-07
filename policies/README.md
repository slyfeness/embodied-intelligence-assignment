# Go1 策略输入与输出

输入按每批 N×48 拼接。导出策略内含最终 actor 归一化。输入传入源码顺序中的原始量，输出 N×12 经裁剪后按配置作为关节位置偏移。逐维物理含义、噪声、关节次序和默认角见 [源码审计](../results/source_audit.md#观测和动作)。正式 checkpoint 保留 actor 与 critic 的归一化统计。复核用 python -m eval.verify_minimal。
