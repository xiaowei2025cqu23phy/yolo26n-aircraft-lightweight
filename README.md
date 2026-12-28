# MARS20 20 类遥感飞机目标检测的 YOLO26n 轻量化主干实验

在同一组遥感图像上，用水平框（HBB）定位飞机并区分 20 种机型。实验比较了 YOLO26n 原始主干、两种轻量模块的不同替换范围，以及在 MobileNetV3 方案上加入 CBAM 的效果。

**本次实验中，保留前 5 层的两种方案都优于整段替换。** 五个轻量变体里，GhostNet 5–8 的 mAP50–95 最高，为 0.5320，仍比 YOLO26n baseline 低 9.44 个百分点。

[复现实验](docs/reproduce.md) · [数据划分](data/README.md) · [100 轮归档](experiments/mars20_100e/README.md) · [图表与样例](figures/README.md)

## 数据与训练设置

- 数据来自 [MARS20 的 train 划分](https://huggingface.co/datasets/yubaiscat/MARS20)。2,563 对图像和标签中，2,413 张进入训练池，另取 150 张作为覆盖全部 20 类的自建验证集，共 930 个标注框。
- 在训练池内按文件名的字符串顺序排序，取前 603 张（`fraction=0.25`，3,320 个框）。六个模型使用完全相同的样本。[实际 ID 与类别计数](data/label_counts.json)
- 每个模型独立从 COCO 基础权重或由其构建的变体权重开始，连续训练 100 轮。输入尺寸 640，batch 32，workers 0，训练种子 0，关闭 AMP，单卡 Ascend 910B3。
- 整段替换第 0–8 层，部分替换第 5–8 层，层号从 0 开始。CBAM 加在颈部第 16、19、22 层的输出端。[模型构建细节](docs/reproduce.md#构建模型)

## 100 轮结果

训练结束后，分别加载各自的 `best.pt`，在同一组 150 张验证图上复验。表中每个模型都链接到复验 JSON。参数量取自复验日志的融合后模型，统一按 20 类检测头统计。

| 模型 | 融合后参数量 | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| [YOLO26n baseline](experiments/mars20_100e/logs/mars20_base_m100.json) | 2,394,352 | 0.7492 | 0.7590 | **0.8217** | **0.6264** |
| [GhostNet 0–8](experiments/mars20_100e/logs/mars20_ghost_m100.json) | 1,908,784 | 0.6371 | 0.5140 | 0.5578 | 0.3806 |
| [MobileNetV3 0–8](experiments/mars20_100e/logs/mars20_mbv3_m100.json) | 1,800,448 | 0.5500 | 0.4643 | 0.4993 | 0.3522 |
| [MobileNetV3 0–8 + CBAM](experiments/mars20_100e/logs/mars20_mbv3_cbam_m100.json) | 1,887,206 | 0.5229 | 0.4732 | 0.4529 | 0.3130 |
| [GhostNet 5–8](experiments/mars20_100e/logs/mars20_ghost_partial_m100.json) | 1,925,088 | **0.7819** | 0.6238 | 0.7185 | 0.5320 |
| [MobileNetV3 5–8](experiments/mars20_100e/logs/mars20_mbv3_partial_m100.json) | 1,835,552 | 0.6250 | 0.6649 | 0.6967 | 0.5196 |

![六个模型最佳权重在验证集上的 mAP50 与 mAP50–95，图中保留三位小数](figures/map_comparison.png)

### 主要发现

- GhostNet 和 MobileNetV3 从整段替换改为部分替换后，mAP50–95 分别提高 **15.14** 和 **16.74** 个百分点，20 个类别中分别有 18 个和 19 个类别的 AP50 提高。[模型差值](experiments/mars20_100e/model_contrasts.csv) · [逐类差值](experiments/mars20_100e/class_contrasts.csv)
- GhostNet 5–8 比 baseline 少 **469,264** 个融合后参数（约 19.6%），Precision 高 3.27 个百分点，Recall 低 13.52 个百分点。其 AP50 仅在 F-22 和 C-17 上高于 baseline。[逐类 AP50 图](figures/ap50_delta_ghost_partial.png)
- 在 MobileNetV3 0–8 上加入 **CBAM** 后，增加 86,758 个参数，mAP50–95 下降 3.92 个百分点，Recall 提高 0.89 个百分点。本次没有观察到 mAP 收益。[模块明细](experiments/mars20_100e/logs/source/yolo26n-mobilenetv3-cbam_build.json)

### 固定阈值下的错误

混淆矩阵使用置信度 0.25，匹配 IoU 0.50。每个标注框归入正确、错类或未检出，背景误检另计。主表采用常规验证流程计算 AP，固定阈值结果用于分析错误。

| 模型 | 正确 | 错类 | 未检出 | 背景误检 |
|---|---:|---:|---:|---:|
| YOLO26n baseline | 739 | 119 | 72 | 63 |
| GhostNet 5–8 | 666 | 168 | 96 | 161 |

[六模型统计](figures/confusion_counts.png) · [混淆矩阵](figures/confusion_matrices.png) · [逐轮曲线](figures/training_curves.png) · [P3/P4/P5 特征图](figures/features_partial_1106.png) · [密集目标预测样例](figures/predictions_3070.png)

本实验只有一个训练种子，训练子集仅 603 张。自建验证集同时用于选取最佳权重和复验，未设独立测试集。部分早期验证出现 NMS 超时，详见[训练记录](experiments/mars20_100e/training_process.md)。这些结果只适用于本次设置。

## 复现入口

仅核对数据划分、600 行逐轮记录、复验指标、逐类 AP 和混淆计数时，使用 Python 标准库即可。

```bash
python experiments/mars20_100e/verify.py
```

完整训练请先按[复现说明](docs/reproduce.md)配置环境并准备 `weights/yolo26n.pt`，再从仓库根目录执行以下命令。

```bash
python src/prepare_mars20.py
python src/build_ghost.py
python src/build_mobilenetv3.py
python src/add_cbam.py --src weights/yolo26n-mobilenetv3.pt --out weights/yolo26n-mobilenetv3-cbam.pt
python src/build_partial.py
bash src/run_100e.sh
```

## 目录

| 路径 | 内容 |
|---|---|
| [src/](src/) | 数据准备、主干构建、训练、复验与诊断 |
| [data/](data/) | 类别配置、完整划分和实际训练子集清单 |
| [experiments/mars20_100e/](experiments/mars20_100e/) | 主实验的 CSV、配置、复验 JSON、日志摘录和校验清单 |
| [experiments/supplement/](experiments/supplement/) | 初始模型的 NPU 前向延迟，单独列示 |
| [figures/](figures/) | 100 轮图表、特征图和验证集预测对比 |
| [docs/](docs/) | 环境、构建、训练和诊断步骤 |

仓库不含原始数据集、模型权重、本地依赖或运行缓存。图中的输入影像来自 MARS20 验证样本，样本 ID 和阈值见[图表说明](figures/README.md)。
