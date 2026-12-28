# MARS20 划分与标注

数据源为 [Hugging Face 上的 yubaiscat/MARS20](https://huggingface.co/datasets/yubaiscat/MARS20)，仅使用 `default` 配置中的 `train`。本目录只保存划分和统计，图像与逐图标签由[数据准备脚本](../src/prepare_mars20.py)生成。

| 范围 | 图像 | 水平框 | 类别 |
|---|---:|---:|---:|
| 原始 train | 2,563 | 15,431 | 20 |
| 训练池 | 2,413 | 14,501 | 20 |
| 训练池内实际参与训练的子集 | 603 | 3,320 | 20 |
| 自建验证集 | 150 | 930 | 20 |

## 两次取样

1. 使用 `random.Random(42)` 打乱原始行序号，取前 150 张。若未覆盖 20 类，则继续尝试。其余 2,413 张进入训练池。完整 ID 见 [splits.json](splits.json)。验证集来自这次划分，未使用数据源的 validation 或 test。
2. Ultralytics 对训练图像路径按字符串排序后取前 `round(2413 × 0.25) = 603` 张。例如 `10.jpg` 排在 `2.jpg` 前。六个模型共享这份名单，训练随机种子为 0。可在 [label_counts.json](label_counts.json) 的 `train.selected_ids` 和 `val.selected_ids` 查看实际 ID，`boxes` 表示各类框数，`images_with_class` 表示含该类的图像数。

训练时保留完整的训练池目录。若先手工缩减到 603 张再传 `fraction=0.25`，框架会再次截取子集。

## 从元数据生成 HBB

[mars20_lite.yaml](mars20_lite.yaml) 定义了 0–19 的类别顺序和默认路径。原始 `objects[].bbox` 为像素坐标。脚本将越界框裁到图像边界，忽略零面积框，写为 `class_id cx cy width height`，后四项按原图宽高归一化并保留六位小数。

在仓库根目录执行以下命令。第一条仅拉取元数据，按种子重算划分并核对类别计数。第二条使用仓库内已固定的 ID，下载图像并生成训练目录，可单独运行。

```bash
python src/prepare_mars20.py --check-only --verify-split
python src/prepare_mars20.py
```

脚本通过 Hugging Face 数据集服务的 [rows 接口](https://datasets-server.huggingface.co/rows?dataset=yubaiscat%2FMARS20&config=default&split=train&offset=0&length=1) 分页读取记录。图像缓存于 `data/raw/images/<id>.jpg`，输出到 `data/mars20_lite/{images,labels}/{train,val}/`。生成的 `data/mars20_lite/mars20_lite.yaml` 使用相对于自身的路径。下载中断后可重新运行，已有图像会检查尺寸。

若已缓存元数据和图像，可完全离线准备。`train.json` 应为按原始顺序拼接的 `rows[].row` 数组。若上游行顺序变化，可依据已固定的 ID 复现，`--verify-split` 会额外报告行序变化。

```bash
python src/prepare_mars20.py --meta data/raw/train.json \
  --download-dir data/raw/images --skip-download
```

自建验证集中每类只有 6–134 个框，SU-24 的 6 个框仅来自 2 张图。分析逐类差异时需同时查看样本量。
