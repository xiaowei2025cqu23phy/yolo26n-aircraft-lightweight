# 替换范围如何影响结果

以下差值取自六个模型在同一自建验证集上的最佳权重复验。两行数值相减后乘以 100 得到百分点。参数量按同一复验阶段的融合后模型计算。

| 前者相对后者 | mAP50 变化 | mAP50–95 变化 | 参数量变化 |
|---|---:|---:|---:|
| GhostNet 5–8 相对 0–8 | +16.07 | +15.14 | +16,304 |
| MobileNetV3 5–8 相对 0–8 | +19.74 | +16.74 | +35,104 |
| GhostNet 5–8 相对 YOLO26n baseline | −10.32 | −9.44 | −469,264 |
| MobileNetV3 5–8 相对 YOLO26n baseline | −12.50 | −10.68 | −558,800 |
| MobileNetV3 0–8 加 CBAM 相对未加 | −4.64 | −3.92 | +86,758 |

## 保留第 0–4 层

保留前五层后，GhostNet 有 18 类、MobileNetV3 有 19 类的 AP50 上升。两种部分替换模型都额外保留了浅层 COCO 权重，结构和初始化同时变化。本实验无法单独估计这两个因素各自的贡献。[逐类成对比较](class_contrasts.csv)

GhostNet 5–8 在五个轻量变体中 mAP50–95 最高，融合后参数量较 baseline 少约 19.6%。它的 AP50 仅在 F-22 和 C-17 上超过 baseline，分别提高 4.99 和 0.45 个百分点。TU160 从 0.9707 降至 0.4994，但只有 3 张验证图、11 个标注框，少数样本即可显著改变逐类结果。

![GhostNet 5–8 与 baseline 的逐类 AP50 差值](../../figures/ap50_delta_ghost_partial.png)

## 错误构成

在置信度 0.25、匹配 IoU 0.50 下，GhostNet 5–8 相对 baseline 少 73 个类别正确的匹配框，多 49 个错类、24 个未检出、98 个背景误检。以 B-52 为例，37 个标注中被判为 KC-135 的数量从 7 增至 15。[原始矩阵](diagnostics/confusions_100e.json)

![六组模型的固定阈值混淆计数](../../figures/confusion_counts.png)

## CBAM 与训练长度

加 CBAM 后，MobileNetV3 整段替换模型有 7 类 AP50 上升，整体 mAP50–95 下降 3.92 个百分点。未加 CBAM 的模型在第 100 轮才达到本次逐轮峰值，最后 10 轮的 mAP50–95 均值较前 10 轮高约 0.87 个百分点。无法从这次单种子试验判断继续训练是否会改变排名。[逐轮诊断](epoch_diagnostics.csv) · [模型差值](model_contrasts.csv)
