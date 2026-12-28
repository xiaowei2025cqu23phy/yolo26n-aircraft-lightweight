# MARS20 连续 100 轮实验归档

[最佳权重复验](overnight_100e_summary.md) · [训练过程](training_process.md) · [模型比较](comparison_analysis.md) · [图表说明](../../figures/README.md)

六组实验使用同一组 603 张训练图像和 150 张验证图像。每组连续训练 100 轮，复验使用该组的最佳权重。验证集也参与权重选择。

## 文件索引

| 内容 | 数据位置 |
|---|---|
| 六模型复验、初始权重名、峰值轮次、计时和来源 | [overnight_100e_summary.csv](overnight_100e_summary.csv) |
| 每组 100 轮记录、参数、复验 JSON 和日志摘录 | [logs/](logs/) 内的 `<run>/results.csv`、`<run>/args.yaml`、`mars20_<run>.json` 和 `<run>.log` |
| 排队顺序与退出码 | [wrapper.log](logs/wrapper.log) |
| 五个 80 类初始变体的构建记录 | [logs/source/](logs/source/) |
| 各阶段指标、末段均值与峰值 | [epoch_diagnostics.csv](epoch_diagnostics.csv) · [训练曲线](training_curves.png) |
| 同轮次模型间差值 | [model_contrasts.csv](model_contrasts.csv) · [class_contrasts.csv](class_contrasts.csv) |
| 六组各 20 个类别的 AP50 和样本量 | [per_class_comparison.csv](per_class_comparison.csv) 中的 `AP50_100e` 列 |
| 固定阈值下的诊断 | [混淆矩阵 JSON](diagnostics/confusions_100e.json) · [计数表](diagnostics/confusion_counts.csv) · [逐图预测](diagnostics/predictions_100e.json) |
| 历史对照 | [paired_metrics.csv](paired_metrics.csv) 和逐类表中的 `AP50_15e` 列 |

旧实验采用三段各 5 轮的训练方式。历史表中的 15 轮结果与本次连续训练的第 15 轮含义不同。查看本次训练第 15 轮请读取 `epoch_diagnostics.csv` 的 `at_15` 列。所有以 `pp` 结尾的差值列使用百分点。

## 归档范围与校验

公开副本统一使用相对路径，训练日志仅保留环境、模型结构、训练参数、警告与复验摘录。数据清单集中放在 [data/](../../data/)，代码集中放在 [src/](../../src/)。CSV 中的 `initial_weights`、`best_pt` 和 JSON 中的运行目录描述训练时的预期位置。

在仓库根目录运行下列命令。第一条使用标准库核对实验数据，第二条核对公开文件字节。校验清单依据公开副本重新生成。

```bash
python experiments/mars20_100e/verify.py
sha256sum -c experiments/mars20_100e/SHA256SUMS.txt
```

[返回项目首页](../../README.md)
