# 补充实验 · NPU 前向延迟

[汇总 CSV](npu_latency_summary.csv) 与[原始统计 JSON](npu_variant_benchmark_all.json) 覆盖六个 **80 类初始模型**，用于比较结构开销。100 轮微调后的 20 类权重未在此表中计时。

- 单卡 Ascend 910B3，输入为随机张量，图像边长 416 或 640，batch 1 或 16。
- 各配置预热 8 次，随后测试 5 组，每组连续 20 次前向后同步设备。记录每组单批平均耗时，再取 5 组的中位数。
- `median_ms_per_batch` 为每批毫秒数，`median_images_per_s` 为每秒图像数。数据读取、预处理和 NMS 均未计入。

[返回 100 轮主实验](../mars20_100e/README.md)
