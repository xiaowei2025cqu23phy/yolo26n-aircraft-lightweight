# 100 轮图表与验证样例

图表均来自六组连续 100 轮实验。输入图像来自 [MARS20](https://huggingface.co/datasets/yubaiscat/MARS20) 的 train 划分，ID 均属于[自建验证集](../data/splits.json)。

## 整体与逐类结果

| 图 | 数据与读法 |
|---|---|
| [六模型 mAP](map_comparison.png) | [复验汇总](../experiments/mars20_100e/overnight_100e_summary.csv)，实色为 mAP50，斜线为 mAP50–95，图中保留三位小数。 |
| [逐轮曲线](training_curves.png) | [各实验目录](../experiments/mars20_100e/logs/) 的 `results.csv`，取 `metrics/mAP50-95(B)`。每个点为该轮验证值，未平滑。 |
| [逐类 AP50 差值](ap50_delta_ghost_partial.png) | [逐类数据](../experiments/mars20_100e/per_class_comparison.csv) 的 `AP50_100e`，按 GhostNet 5–8 减 baseline 计算，单位为百分点。 |

## 混淆统计

[六模型错误分布](confusion_counts.png)和[两组混淆矩阵](confusion_matrices.png)都来自 [21 × 21 原始矩阵](../experiments/mars20_100e/diagnostics/confusions_100e.json)。[统计 CSV](../experiments/mars20_100e/diagnostics/confusion_counts.csv) 可直接读取四项计数。

[混淆脚本](../src/make_100e_confusions.py)调用 Ultralytics 验证器，`conf=0.25`，匹配 IoU 阈值 0.50，`max_det=300`。纵轴为预测类别，横轴为真实类别。前 20 类的对角线是正确匹配，其他前景格是错类。背景行是未检出，背景列是误检。JSON 内的 `metrics_at_conf_025` 也使用该固定置信度截断，不能替换主表的常规 AP 复验。

## 真实影像预测对比

[逐图预测](../experiments/mars20_100e/diagnostics/predictions_100e.json)由[预测脚本](../src/make_100e_predictions.py)独立导出，覆盖 150 张验证图和六个模型。输入尺寸 640，置信度阈值 0.25，NMS 的 `iou` 参数设为 0.60，`max_det=300`。这里的 0.60 与混淆统计用来匹配标注的 0.50 用途不同。预测坐标按原图像素记录，类别 ID 与[配置](../data/mars20_lite.yaml)一致。

每张图对比人工标注、baseline 和两种部分替换模型。各面板下方按类别列出全部框数。颜色对应机型，预测框间 IoU 达到 0.70 时，后绘制的框使用虚线便于辨认。虚线仅用于显示，不影响预测框和指标。

| 验证图 | 观察 |
|---|---|
| [1106](predictions_1106.png) | 标注为 3 个 KC-135 和 1 个 E-8。MobileNetV3 5–8 在 E-8 附近额外给出一个 E-3 框。 |
| [3070](predictions_3070.png) | 13 个标注均为 B-52。GhostNet 5–8 也输出 13 框，其中只有 2 个预测为 B-52。 |
| [755](predictions_755.png) | 6 个 B-52 标注。baseline 给出 1 个 B-52 框，GhostNet 5–8 给出 1 个 KC-135 框，MobileNetV3 5–8 没有达到阈值的框。 |

样例用于展示具体错误。逐图 `predict` 与批量 `val` 是两次独立推理，不能直接从示例框数推算整体验证指标。

## 主干特征

[部分替换 · 1106](features_partial_1106.png)和[整段替换 · 3070](features_full_3070.png)来自[特征提取脚本](../src/make_backbone_features.py)。图像缩放至 640 × 640，白框为标注。第 4、6、8 层分别对应 P3、P4、P5，空间尺寸为 80 × 80、40 × 40、20 × 20。热图对激活取绝对值后按通道平均，每张图独立按第 1 至 99.5 百分位缩放。颜色仅展示空间分布，不能用来比较模型间绝对激活强度。
