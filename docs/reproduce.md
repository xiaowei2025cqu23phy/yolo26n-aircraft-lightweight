# 复现 MARS20 100 轮实验

以下命令以仓库根目录为工作目录。只需检查[归档结果](../experiments/mars20_100e/README.md)时，可跳过训练依赖安装。

## 环境

原始训练日志记录了 Python 3.11.4、Ultralytics 8.4.234、torch 2.7.1+cpu 和单卡 Ascend 910B3。配套环境记录为 torch_npu 2.7.1.post4。`torchvision==0.22.1` 是与此 torch 版本配套并经本地 CPU 流程验证的选择，原始训练日志未单独打印 torchvision 版本。

在已配置驱动和匹配 CANN 环境的 Ascend 主机上，优先使用已有的同版本 PyTorch 环境。新建环境时可以按以下顺序安装。只有 Ascend 环境需要安装 torch_npu。

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch_npu==2.7.1.post4
python -m pip install -r requirements.txt
python -c "import torch, torch_npu, ultralytics; print(torch.__version__, torch_npu.__version__, ultralytics.__version__, torch.npu.is_available())"
```

如果只用 CPU 构建模型和检查流程，跳过 torch_npu 安装和最后一行 NPU 检查。`DEVICE=cpu` 可用于批量训练和诊断，单模型训练命令使用 `--device cpu`。

## 准备数据和基础权重

执行 `python src/prepare_mars20.py`，或按[离线说明](../data/README.md)使用已有缓存。默认训练配置为 `data/mars20_lite/mars20_lite.yaml`。

基础权重取自 [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0)。下面的 SHA-256 与实验所用的 `yolo26n.pt` 一致。

```bash
mkdir -p weights
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt -o weights/yolo26n.pt
echo '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef  weights/yolo26n.pt' | sha256sum -c -
```

## 构建模型

```bash
python src/build_ghost.py
python src/build_mobilenetv3.py
python src/add_cbam.py --src weights/yolo26n-mobilenetv3.pt --out weights/yolo26n-mobilenetv3-cbam.pt
python src/build_partial.py
```

各步骤将变体权重写入 `weights/`，把参数量、前向检查等记录写入 `runs/`。先构建两个整段变体，再构建 CBAM 和部分替换模型。

| 变体 | 结构和权重来源 |
|---|---|
| GhostNet 0–8 | [配置](../src/yolo26n-ghost.yaml)以 GhostConv、C3Ghost 替换前九层。构建时按键名与张量形状迁移兼容的 COCO 参数和缓冲区。 |
| MobileNetV3 0–8 | 使用 torchvision 的倒残差模块和窄通道配置，保持 P3/P4/P5 接口和原有层号，沿用第 9 层及以后的模块。 |
| MobileNetV3 0–8 + CBAM | 在第 16、19、22 层原输出后接 CBAM，分别增加 4,258、16,610、65,890 个参数。 |
| GhostNet 5–8、MobileNetV3 5–8 | 以原始 YOLO26n 为模板，换入对应整段变体的第 5–8 层。脚本逐个张量验证第 0–4 层与基础权重相同。 |

### 初始权重的复现边界

原始归档保留了 [Ghost 构建记录](../experiments/mars20_100e/logs/source/yolo26n-ghost_build.json)和 YAML，未包含独立的构建脚本。补写的 [build_ghost.py](../src/build_ghost.py) 按名称与形状匹配，复现 750 个状态条目中迁移 540 个的记录。其中 522 个位于第 9–23 层，另 18 个位于第 0–8 层。归档的文字备注只概述了替换范围，无法逐项还原原始初始化。Ghost 和 CBAM 的构建种子在公开脚本中默认设为 0，原始构建记录未给出这两个种子。训练种子均有记录。此流程支持复现实验设置和结构，不保证训练数值逐位一致。

## 训练与复验

```bash
bash src/run_100e.sh
```

[批量入口](../src/run_100e.sh)按主结果表顺序串行执行。默认 `DEVICE=npu:0`。每组都从相应的 80 类初始模型开始，适配 20 类检测头，采用 `epochs=100 imgsz=640 batch=32 workers=0 fraction=0.25 seed=0`，关闭 AMP。默认输出目录按实验名固定，重新运行前请保留需要的旧结果。

| 训练入口 | 模型选择 |
|---|---|
| [finetune_mars20.py](../src/finetune_mars20.py) | `--model weights/yolo26n.pt` 或 `--model weights/yolo26n-ghost.pt` |
| [finetune_mbv3.py](../src/finetune_mbv3.py) | `--arch mbv3` 或 `--arch mbv3_cbam` |
| [finetune_partial.py](../src/finetune_partial.py) | `--arch ghost_partial` 或 `--arch mbv3_partial` |

MobileNetV3 和部分替换检查点保存了基础模型的 YAML。专用训练器会在加载权重前重新插入相应模块，并检查最佳权重的层类型。直接用默认训练器可能使这些变体退回原始结构。

例如，只运行 GhostNet 5–8 时可以执行下面的命令。

```bash
python src/finetune_partial.py --arch ghost_partial --name ghost_partial_m100 --device npu:0
```

训练器把逐轮记录和权重写到 `runs/mars20/<run>/`。随后重新加载 `weights/best.pt`，在同一自建验证集上复验，batch 为 8，`max_det=300`，输出 `runs/mars20_<run>.json`。主表取自该 JSON。

## 诊断

六组训练结束后执行以下命令。脚本从各实验名对应的 `best.pt` 读取权重。

```bash
python src/make_100e_confusions.py
python src/make_100e_predictions.py
python src/make_backbone_features.py
FEATURE_IMG_ID=3070 python src/make_backbone_features.py
```

前两项写到 `runs/mars20_confusion_100e/`。特征图在 CPU 上计算，默认样本为 1106，结果写到 `runs/featuremaps_100e/`。阈值、图像 ID 和统计口径见[图表说明](../figures/README.md)。
