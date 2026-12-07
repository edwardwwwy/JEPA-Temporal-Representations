# 两个基线实验怎样复算

先看主笔记第 1 节的模型和基线。下方两个命令分别从保存的 TwoRoom 图像编码重新拟合位置读出器，用官方 Reacher 预测器重新计算全部 1,216 个窗口。CSV 可用来逐行核对输出。两套编码均来自作者发布的模拟器录像。[打开基线概览](../Notebook/CN_Exploration.html#section-1)

| 实验 | 计算前确定的规则 | 可逐条检查的结果 |
|---|---|---|
| TwoRoom，同一时刻的小球位置，缩小复算论文表 3 | [分组、坐标尺度与拟合方法](official_protocol.md) | [256 帧坐标真值与预测](results/official_tworoom_predictions.csv) · [汇总](results/official_tworoom.json) |
| Reacher，下一帧编码，本项目的预测评估 | [固定窗口、参照与区间](prediction_protocol.md) | [1,216 个窗口](results/prediction_windows.csv) · [32 条轨迹](results/prediction_episodes.csv) · [汇总](results/prediction_summary.json) |

## 从冻结编码开始

在仓库根目录激活项目的 Python 环境，再运行以下命令。第一条只需 NumPy；第二条还会读取官方 Reacher 权重。输出写到本目录的 `results/`。

```sh
python -m baseline.official_tworoom
python -m baseline.prediction
```

随版本提供的 `data/tworoom_probe.npz` 含每帧的图像编码、位置标签、轨迹号与时刻。`data/prediction_inputs.npz` 含 Reacher 的每帧编码、原始动作和时刻索引。若想在命令行单独运行第一阶段的像素推理或单次训练，可以看[阶段一说明](../stage1/README.md)。

## 从作者原始图像重算

以下步骤在同一环境中额外安装三项读档依赖。从固定数据版本分别取出 TwoRoom 的前 32 MiB 和 Reacher 的前 120 MiB 压缩归档，核验摘要后读取所需的图像。权重、下载缓存和公开数据的修订号见对应脚本。[TwoRoom 提取和评估](official_tworoom.py) · [Reacher 提取](prediction_inputs.py) · [Reacher 评估](prediction.py)

```sh
python -m pip install h5py==3.15.1 hdf5plugin==7.1.0 zstandard==0.24.0
python -m baseline.official_tworoom --rebuild
python -m baseline.prediction_inputs
python -m baseline.prediction
```

制作图像编码时使用作者公开的两份检查点和两份数据集。上游标注 MIT 许可。[TwoRoom 权重](https://huggingface.co/quentinll/lewm-tworooms/tree/77adaae0bc31deab21c93740d1f8bb947cd0bdec) · [TwoRoom 轨迹](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4) · [Reacher 权重](https://huggingface.co/quentinll/lewm-reacher/tree/62adae4b71dc474ddf8f794c476ebfe737a743ca) · [Reacher 轨迹](https://huggingface.co/datasets/quentinll/lewm-reacher/tree/e70a080d0d04c6072123c9ebd343acf7fff28dbf)
