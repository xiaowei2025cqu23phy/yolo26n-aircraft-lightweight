# MARS20 遥感飞机检测 · YOLO26n 主干轻量化实验

用 YOLO26n 在 MARS20 遥感图像中定位飞机并识别 20 种机型，标注采用水平框（HBB）。原始模型和五种轻量变体共用 603 张训练图和 150 张自建验证图。

本次实验中，保留浅层 COCO 预训练权重、只替换第 5–8 层时，GhostNet 和 MobileNetV3 的 mAP50–95 分别比整段替换（第 0–8 层）高 **15.14 和 16.74 个百分点**。两者仍低于原始 YOLO26n。在 MobileNetV3 0–8 上加入 CBAM 后，两项 mAP 均下降。

[实验结果](#实验结果) · [实验设计](#实验设计) · [混淆与错误分析](#混淆与错误分析) · [复现与校验](#复现与校验) · [数据结构](#数据结构) · [图表归档](figures/README.md)

![六组模型在 MARS20 自建验证集上的 mAP50 和 mAP50–95。原始 YOLO26n 最高，轻量变体中 GhostNet 5–8 最高。](figures/map_comparison.png)

## 实验结果

每组连续训练 100 轮，结束后重新加载各自的 `best.pt` 在自建验证集上复验。点击模型名可查看复验 JSON 和逐类 AP50。参数量按配备 20 类检测头的完整模型统计，取自复验日志的 `summary (fused)`。

| 模型 | 融合后参数量 | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| [YOLO26n baseline](experiments/mars20_100e/logs/mars20_base_m100.json) | 2,394,352 | 0.7492 | 0.7590 | **0.8217** | **0.6264** |
| [GhostNet 0–8](experiments/mars20_100e/logs/mars20_ghost_m100.json) | 1,908,784 | 0.6371 | 0.5140 | 0.5578 | 0.3806 |
| [MobileNetV3 0–8](experiments/mars20_100e/logs/mars20_mbv3_m100.json) | 1,800,448 | 0.5500 | 0.4643 | 0.4993 | 0.3522 |
| [MobileNetV3 0–8 + CBAM](experiments/mars20_100e/logs/mars20_mbv3_cbam_m100.json) | 1,887,206 | 0.5229 | 0.4732 | 0.4529 | 0.3130 |
| [GhostNet 5–8](experiments/mars20_100e/logs/mars20_ghost_partial_m100.json) | 1,925,088 | 0.7819 | 0.6238 | 0.7185 | 0.5320 |
| [MobileNetV3 5–8](experiments/mars20_100e/logs/mars20_mbv3_partial_m100.json) | 1,835,552 | 0.6250 | 0.6649 | 0.6967 | 0.5196 |

mAP50 在 IoU 阈值为 0.50 时计算。mAP50–95 则对 0.50 至 0.95 的 10 个 IoU 阈值（步长 0.05）下的 mAP 取平均。图中保留三位小数，表中保留四位。

[复验汇总 CSV](experiments/mars20_100e/overnight_100e_summary.csv) · [逐轮峰值、末轮与复验对照](experiments/mars20_100e/overnight_100e_summary.md) · [训练曲线](figures/training_curves.png)

### 主要观察

- **替换范围**　从整段改为部分替换，GhostNet 多用 16,304 个参数，mAP50–95 从 0.3806 升至 0.5320。MobileNetV3 多用 35,104 个参数，mAP50–95 从 0.3522 升至 0.5196。两组分别有 18 类和 19 类的 AP50 提高。[逐类差值](experiments/mars20_100e/class_contrasts.csv)
- **参数量与精度**　GhostNet 5–8 的 mAP50–95 在五个轻量变体中最高。与 baseline 相比，它少 469,264 个参数（约 **19.6%**），mAP50–95 低 **9.44 个百分点**。只有 F-22 和 C-17 的 AP50 高于 baseline。[逐类 AP50 对比图](figures/ap50_delta_ghost_partial.png)
- **CBAM**　在 MobileNetV3 0–8 的三个颈部输出端加入注意力模块后，模型增加了 86,758 个参数。Recall 提高 0.89 个百分点，mAP50 和 mAP50–95 分别下降 4.64 和 3.92 个百分点。[模块明细](experiments/mars20_100e/logs/source/yolo26n-mobilenetv3-cbam_build.json) · [模型差值](experiments/mars20_100e/model_contrasts.csv)

## 实验设计

### 数据与训练设置

| 项目 | 六组共用设置 |
|---|---|
| 数据来源 | [MARS20](https://huggingface.co/datasets/yubaiscat/MARS20) 的 `default` 配置、`train` 划分，2,563 对图像与标签，15,431 个水平框，20 类 |
| 数据划分 | 以种子 42 划出 150 张作为自建验证集（20 类、930 个框），其余 2,413 张进入训练池 |
| 实际训练样本 | `fraction=0.25`，每组使用相同的 603 张图、3,320 个框 |
| 初始化 | 各组独立从 COCO 80 类基础权重或由其构建的变体权重开始，训练时适配 20 类检测头 |
| 训练 | 640 × 640，连续 100 轮，`batch=32`，`workers=0`，`seed=0`，关闭 AMP |
| 环境 | 单卡 Ascend 910B3，Python 3.11.4，PyTorch 2.7.1+cpu，Ultralytics 8.4.234 |
| 最佳权重复验 | `batch=8`，`max_det=300`，验证集与训练期间选取最佳权重时相同 |

**为什么是 603 张？** Ultralytics 将训练池中的图像路径按字符串排序，再取前 `round(2413 × 0.25) = 603` 张。例如，`10.jpg` 排在 `2.jpg` 前。复现时请保留完整训练池。若手动筛到 603 张再设置 `fraction=0.25`，框架会再次截取子集。

[划分方法](data/README.md) · [训练池与验证集 ID](data/splits.json) · [实际样本 ID 与类别计数](data/label_counts.json)

### 六个模型如何构建

层号从 0 开始，区间包含两端。整段替换覆盖 SPPF 之前的第 0–8 层。GhostNet 和 MobileNetV3 指替换所用的模块，两种方案都保留 YOLO26n 的多尺度特征接口。

| 模型 | 主干替换范围 | 构建方式 |
|---|---|---|
| YOLO26n baseline | 无 | 沿用原始 YOLO26n 主干 |
| GhostNet 0–8 | 整段 | 用 [GhostConv 和 C3Ghost](src/yolo26n-ghost.yaml) 替换前九层，迁移键名和形状匹配的权重 |
| MobileNetV3 0–8 | 整段 | 采用 [MobileNetV3 倒残差模块](src/build_mobilenetv3.py)和窄通道配置 |
| MobileNetV3 0–8 + CBAM | 整段 | 在上一组的基础上，给颈部第 16、19、22 层的输出分别接入 [CBAM](src/add_cbam.py) |
| GhostNet 5–8 | 部分 | 保留原始第 0–4 层，换入 GhostNet 变体的第 5–8 层 |
| MobileNetV3 5–8 | 部分 | 保留原始第 0–4 层，换入 MobileNetV3 变体的第 5–8 层 |

整段替换改变了从输入到 P3 的特征提取过程，无法完整沿用原来的浅层 COCO 权重。部分替换保留第 0–4 层，[构建脚本](src/build_partial.py)逐个张量核对其初始值与基础权重是否一致。**微调时这五层也参与训练**。

两种方案的网络结构和初始化同时变化，因此这组对照无法单独量化浅层预训练的贡献。

[模型构建细节](docs/reproduce.md#构建模型) · [对照分析](experiments/mars20_100e/comparison_analysis.md)

### 主干特征图

输入为 640 × 640 时，三个尺度中 P3 的空间分辨率最高。部分替换从 P3 输出后的第 5 层开始，改动的是生成 P4 和 P5 的模块。

| 特征层 | 主干输出层号 | 下采样倍数 | 空间尺寸 |
|---|---:|---:|---:|
| P3 | 4 | 8 | 80 × 80 |
| P4 | 6 | 16 | 40 × 40 |
| P5 | 8 | 32 | 20 × 20 |

[部分替换样例 1106](figures/features_partial_1106.png) 与 [整段替换样例 3070](figures/features_full_3070.png) 中，白框表示人工标注。
[提取脚本](src/make_backbone_features.py)先对激活取绝对值，再按通道求均值。每张热图按自身第 1 至第 99.5 百分位独立归一化，只能定性观察空间响应，不能跨图比较绝对强度或据此推断精度变化的原因。

## 混淆与错误分析

[混淆统计](src/make_100e_confusions.py)固定 `conf=0.25`、匹配 IoU 为 0.50、`max_det=300`。每个标注框归入正确、错类或未检出，三项合计 930。未匹配到标注的预测框单列为背景误检。这些计数用于分析错误，无法直接换算出主表中的常规复验指标。

| 模型 | 正确 | 错类 | 未检出 | 背景误检 |
|---|---:|---:|---:|---:|
| YOLO26n baseline | 739 | 119 | 72 | 63 |
| GhostNet 5–8 | 666 | 168 | 96 | 161 |

相对 baseline，GhostNet 5–8 多了 49 个错类、24 个未检出和 98 个背景误检。

- **双向混淆**　在[混淆矩阵](figures/confusion_matrices.png)中，列表示真实类别，行表示预测类别。将 F-15 误判为 F-16 的次数从 17 降至 11，反向却从 0 增至 7。双向合计从 17 次变为 18 次。
- **框数相同，类别不同**　[验证图 3070](figures/predictions_3070.png) 有 13 个 B-52 标注。baseline 和 GhostNet 5–8 都输出 13 个框。前者全部预测为 B-52，后者仅 2 个为 B-52，另有 10 个 KC-135 和 1 个 C-130。

[逐图预测](src/make_100e_predictions.py)单独调用 `predict`，其中 0.60 是 NMS 的 IoU 参数。混淆统计用 0.50 匹配标注，两者用途不同。

[六模型错误分布](figures/confusion_counts.png) · [原始矩阵 JSON](experiments/mars20_100e/diagnostics/confusions_100e.json) · [计数 CSV](experiments/mars20_100e/diagnostics/confusion_counts.csv) · [逐图预测 JSON](experiments/mars20_100e/diagnostics/predictions_100e.json)

## 复现与校验

以下命令均在仓库根目录运行。

### 仅校验归档结果

只需 Python 标准库，无需下载图像、权重或安装训练依赖。

```bash
python experiments/mars20_100e/verify.py
```

脚本核对数据划分、600 行逐轮记录、六组复验指标、120 条逐类 AP50、六张混淆矩阵和模型差值。通过时最后一行如下。

```text
OK: 603 train / 150 val, 600 epochs, 120 class APs, 6 matrices and all comparisons
```

[SHA-256 清单](experiments/mars20_100e/SHA256SUMS.txt)记录的是提交 `b16bfac` 的文件内容。此后仅更新了根目录的 `README.md`，直接校验整份清单时只有这一项不匹配，其余 80 项均一致。

### 完整训练

仓库不含原始图像、逐图标签或模型权重。先按[环境说明](docs/reproduce.md#环境)配置 Ascend 驱动、CANN、PyTorch、`torch_npu` 和[项目依赖](requirements.txt)。下列命令使用 Bash，默认设备为 `npu:0`。

**1. 准备数据与基础权重**

[数据脚本](src/prepare_mars20.py)从 Hugging Face 读取 MARS20 的训练集，按仓库中的 ID 下载图像、生成标签。有本地缓存时可按[离线流程](data/README.md#从元数据生成-hbb)准备。基础权重取自 [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0)。

```bash
python src/prepare_mars20.py
mkdir -p weights
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt -o weights/yolo26n.pt
echo '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef  weights/yolo26n.pt' | sha256sum -c -
```

**2. 构建五个变体并训练六组模型**

先构建两个整段替换模型。CBAM 和部分替换模型使用上一步生成的初始权重。

```bash
python src/build_ghost.py
python src/build_mobilenetv3.py
python src/add_cbam.py --src weights/yolo26n-mobilenetv3.pt --out weights/yolo26n-mobilenetv3-cbam.pt
python src/build_partial.py
bash src/run_100e.sh
```

[批量脚本](src/run_100e.sh)按结果表顺序串行训练并复验。MobileNetV3 和部分替换模型使用[专用训练器](docs/reproduce.md#训练与复验)，以免默认训练器按基础 YAML 重建模型时丢失替换的模块。

| 本地输出 | 路径 |
|---|---|
| 逐轮记录 | `runs/mars20/<run>/results.csv` |
| 最佳权重 | `runs/mars20/<run>/weights/best.pt` |
| 复验指标 | `runs/mars20_<run>.json` |

[完整复现说明](docs/reproduce.md)还给出了单模型训练、切换 CPU、导出预测和提取特征图的步骤。

## 数据结构

[类别配置](data/mars20_lite.yaml)固定了 0–19 的机型顺序。准备脚本将像素坐标框裁至图像边界，去除零面积框，生成以下训练目录。

```text
data/mars20_lite/
├── images/
│   ├── train/        # 2,413 张训练池图像
│   └── val/          # 150 张自建验证图像
├── labels/
│   ├── train/        # 与图像同名的 .txt 文件
│   └── val/
└── mars20_lite.yaml  # 训练脚本实际读取的配置
```

每行标签为 `class_id cx cy width height`，后四项分别为框中心坐标、宽和高，按原图宽高归一化并保留六位小数。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [src/](src/) | 数据准备、模型构建、训练、复验和诊断脚本 |
| [data/](data/) | 类别配置、固定划分、实际训练子集与类别计数 |
| [experiments/mars20_100e/](experiments/mars20_100e/) | [100 轮实验归档](experiments/mars20_100e/README.md)，含训练配置、日志、复验数据和校验清单 |
| [figures/](figures/) | [图表与样例说明](figures/README.md)，含图像 ID、阈值和统计方法 |
| [docs/](docs/) | 环境配置、权重构建、训练与诊断步骤 |
| [experiments/supplement/](experiments/supplement/) | [补充 NPU 前向延迟](experiments/supplement/README.md)，仅测量 80 类初始模型，未测量微调后的 20 类模型 |

## 结果的适用范围

- 六组实验都只用一个训练种子和同一批 603 张图。150 张自建验证图同时用于选择最佳权重和复验，**未使用独立测试集**。结果仅反映这次划分和训练设置。
- 验证集每类有 6–134 个框，SU-24 仅有 2 张图、6 个框。解读[逐类 AP50](experiments/mars20_100e/per_class_comparison.csv) 时需一并查看样本量。
- 部分早期验证出现 NMS 超时，最佳权重复验阶段未见同类警告。受影响的图像数无法从[训练记录](experiments/mars20_100e/training_process.md)确定。
- 原始记录缺少 Ghost 构建脚本，也未记录 Ghost 和 CBAM 的构建种子。公开脚本默认用种子 0 构建这两个变体，无法保证训练数值完全一致。详见[初始权重的复现边界](docs/reproduce.md#初始权重的复现边界)。

## 数据来源与参考文献

- [MARS20 数据卡](https://huggingface.co/datasets/yubaiscat/MARS20#citation)推荐引用 *AirplaneGen*，Remote Sensing，2026，DOI `10.3390/rs18121940`。
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26)，基础检测模型与预训练权重说明。
- [GhostNet: More Features from Cheap Operations](https://arxiv.org/abs/1911.11907)，CVPR 2020。
- [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)，ICCV 2019。
- [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521)，ECCV 2018。
