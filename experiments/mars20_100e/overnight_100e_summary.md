# 100 轮最佳权重复验

[汇总 CSV](overnight_100e_summary.csv) 中的四项指标取自训练脚本最后一次加载 `best.pt` 后写出的 JSON。模型链接可查看每类 AP50。P 和 R 为 Ultralytics 返回的平均精确率和召回率。

| 模型 | P | R | mAP50 | mAP50–95 | 融合后参数量 | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| [YOLO26n baseline](logs/mars20_base_m100.json) | 0.7492 | 0.7590 | 0.8217 | 0.6264 | 2,394,352 | 5.4 |
| [GhostNet 0–8](logs/mars20_ghost_m100.json) | 0.6371 | 0.5140 | 0.5578 | 0.3806 | 1,908,784 | 4.5 |
| [MobileNetV3 0–8](logs/mars20_mbv3_m100.json) | 0.5500 | 0.4643 | 0.4993 | 0.3522 | 1,800,448 | 4.1 |
| [MobileNetV3 0–8 + CBAM](logs/mars20_mbv3_cbam_m100.json) | 0.5229 | 0.4732 | 0.4529 | 0.3130 | 1,887,206 | 4.1 |
| [GhostNet 5–8](logs/mars20_ghost_partial_m100.json) | 0.7819 | 0.6238 | 0.7185 | 0.5320 | 1,925,088 | 4.7 |
| [MobileNetV3 5–8](logs/mars20_mbv3_partial_m100.json) | 0.6250 | 0.6649 | 0.6967 | 0.5196 | 1,835,552 | 4.6 |

参数量与 GFLOPs 均从各组复验日志的 `summary (fused)` 行读取，输入尺寸 640。模型构建记录对应 80 类初始权重。部分模型的 JSON 还提供了 `metrics.params_saved`，该列与日志中的融合后参数量分别保留。

## 训练时的峰值和复验值

| 模型 | 峰值轮次 | 逐轮 mAP50–95 峰值 | 第 100 轮 | 最佳权重复验 |
|---|---:|---:|---:|---:|
| [YOLO26n baseline](logs/base_m100/results.csv) | 54 | 0.62674 | 0.61781 | 0.6264 |
| [GhostNet 0–8](logs/ghost_m100/results.csv) | 83 | 0.38144 | 0.37151 | 0.3806 |
| [MobileNetV3 0–8](logs/mbv3_m100/results.csv) | 100 | 0.35300 | 0.35300 | 0.3522 |
| [MobileNetV3 0–8 + CBAM](logs/mbv3_cbam_m100/results.csv) | 89 | 0.31290 | 0.30440 | 0.3130 |
| [GhostNet 5–8](logs/ghost_partial_m100/results.csv) | 94 | 0.53245 | 0.52614 | 0.5320 |
| [MobileNetV3 5–8](logs/mbv3_partial_m100/results.csv) | 75 | 0.51902 | 0.49923 | 0.5196 |

峰值轮次按 `results.csv` 中 `metrics/mAP50-95(B)` 的最大值定位。训练内验证、末轮和独立加载权重后的复验可能有小幅差异。例如，baseline 的逐轮峰值为 0.62674，最后一轮为 0.61781，复验为 0.6264。三项数据均保留原有精度。

[逐轮数据摘要](epoch_diagnostics.csv) · [训练曲线](training_curves.png) · [训练记录](training_process.md)
