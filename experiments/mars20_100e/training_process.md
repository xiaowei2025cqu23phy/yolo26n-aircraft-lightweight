# 训练过程

六组训练于 2026 年 12 月 20 日至 21 日串行完成，每组从独立的 80 类初始权重开始。每份 `results.csv` 都包含连续的第 1–100 轮，队列中的六个退出码均为 0。时间取自[队列日志](logs/wrapper.log)，使用北京时间。

| 实验 | 开始 | 结束 | 训练计时（秒） | 参数与逐轮结果 | 日志 |
|---|---|---|---:|---|---|
| `base_m100` | 12-20 21:46:44 | 12-20 22:50:13 | 3784.7 | [配置](logs/base_m100/args.yaml) · [CSV](logs/base_m100/results.csv) | [摘录](logs/base_m100.log) |
| `ghost_m100` | 12-20 22:50:13 | 12-20 23:48:08 | 3454.5 | [配置](logs/ghost_m100/args.yaml) · [CSV](logs/ghost_m100/results.csv) | [摘录](logs/ghost_m100.log) |
| `mbv3_m100` | 12-20 23:48:08 | 12-21 00:59:41 | 4270.4 | [配置](logs/mbv3_m100/args.yaml) · [CSV](logs/mbv3_m100/results.csv) | [摘录](logs/mbv3_m100.log) |
| `mbv3_cbam_m100` | 12-21 00:59:41 | 12-21 01:44:59 | 2696.1 | [配置](logs/mbv3_cbam_m100/args.yaml) · [CSV](logs/mbv3_cbam_m100/results.csv) | [摘录](logs/mbv3_cbam_m100.log) |
| `ghost_partial_m100` | 12-21 01:44:59 | 12-21 02:26:49 | 2489.4 | [配置](logs/ghost_partial_m100/args.yaml) · [CSV](logs/ghost_partial_m100/results.csv) | [摘录](logs/ghost_partial_m100.log) |
| `mbv3_partial_m100` | 12-21 02:26:49 | 12-21 03:13:37 | 2786.8 | [配置](logs/mbv3_partial_m100/args.yaml) · [CSV](logs/mbv3_partial_m100/results.csv) | [摘录](logs/mbv3_partial_m100.log) |

`elapsed_s` 由训练脚本计时，截止到训练调用返回。`wrapper_elapsed_s` 是队列启动至进程结束的墙钟时间，包含单独的最佳权重复验等开销。二者都不能用作单图推理延迟。

## 共同配置

- Ultralytics 8.4.234，Python 3.11.4，torch 2.7.1+cpu，Ascend 910B3 单卡，`npu:0`。
- 训练 603 张、验证 150 张，输入尺寸 640，batch 32，workers 0，训练种子 0，AMP 关闭。前 90 轮使用 Mosaic 配置，`close_mosaic=10`。
- 六份配置均设置 `optimizer=auto`。各日志记录实际选择 AdamW，初始学习率 0.000417，momentum 0.9。配置中的 `lr0=0.01` 由自动选择覆盖。
- 训练后另行加载最佳权重复验，batch 8，`max_det=300`。以脚本输出的 JSON 为报告依据。[逐轮峰值与复验对照](overnight_100e_summary.md)

## 验证警告

训练环境记录了 `torchvision::nms` 回退 CPU 的警告。前几轮验证还出现 NMS 超时。下表按原始进度日志中的轮次整理，摘录保留警告及其出现次数。

| 模型 | 涉及轮次 | 超时警告数 |
|---|---|---:|
| YOLO26n baseline | 2 | 2 |
| GhostNet 0–8 | 3 | 3 |
| MobileNetV3 0–8 | 3–7 | 13 |
| MobileNetV3 0–8 + CBAM | 3–7 | 13 |
| GhostNet 5–8 | 4 | 2 |
| MobileNetV3 5–8 | 3–4 | 5 |

超时可能使当批部分预测未完成处理，日志无法确定受影响的图像数。最佳权重复验阶段未见这类超时警告。公开归档保留原始指标，未对早期曲线进行平滑或校正。

![训练内逐轮 mAP50–95，菱形指示峰值，圆圈指示末轮](training_curves.png)
