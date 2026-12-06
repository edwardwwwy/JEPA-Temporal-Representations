# 训练历史与表征容量 · 复算说明

这个目录研究训练时预测器能回看多少帧，是否会改变单帧编码器保留的物理信息。振子实验把编码改变和预测头改变分开；Reacher 实验在相同录像与训练预算下比较从头训练的图像编码器。[主笔记的振子实验](../LeWorldModel_lab.html#section-3) · [图像训练实验](../LeWorldModel_lab.html#section-4)

## 研究依据

振子问题来自《LeWorldModel 的表征容量与历史记忆》（2026 年 12 月 6 日修订）。对应页为第 1、4、7–8、10–12、15 页，其中第 7–8 页给出同一振子的位置与能量，第 10 页讨论固定编码后改变预测头。这里用新轨迹独立复算一个简化情形，报告中的其他训练和理论结果不计入这些数值。用户提供的 HTML 文件的 SHA-256 为 `c806f448ead26602b1bd69a460e9c0151a20b15aa154a7c54872fb3dd9652c78`。[本次复算方案](phase_energy_protocol.md)

Richthofer 与 Wiskott 的 Predictable Feature Analysis 已提出按给定预测模型下的可预测性选择低维特征。本项目具体检验改变预测器的历史长度时，同一个振子的位置与能量之间的取舍会怎样变化。[Predictable Feature Analysis（作者预印本，2013）](https://arxiv.org/abs/1311.2503)

| 实验 | 训练与评估 | 核对结果 |
|---|---|---|
| 主实验 · 同一振子 | 从振子状态生成有符号位置与中心化能量。训练集选择单坐标编码，固定它后分别拟合一帧和两帧预测头。 | [四种配对结果](results/phase_energy_runs.csv) · [所有候选编码](results/phase_energy_search.csv) · [计算代码](phase_energy.py) |
| 主实验 · Reacher 录像 | 从作者的 Reacher 数据中取轨迹 9–40，按面积平均将图像缩小至 64×64。仅在轨迹 9–32 用图像和动作训练；冻结编码后用相同划分拟合与测试肩角、腕角读出。 | [12 次训练结果](results/visual_runs.csv) · [按留出轨迹拆分的结果](results/visual_episodes.csv) · [源数据与许可](../stage1/data/SOURCES.md) |
| 辅助实验 · 两个独立信号 | 另生成无噪声振子位置和独立的随机缓变信号，比较五个初值下的一帧与三帧训练。此处的缓变量与主实验中由同一振子状态计算的能量含义不同。 | [辅助实验协议](protocol.md) · [各初值结果](results/controlled_runs.csv) · [计算代码](controlled.py) |

## 在仓库根目录运行

使用项目的 Python 3.13 环境。第一条命令重新选择振子编码并拟合两种头，第二条从随仓库提供的编码重算图像读出，第三条从随附的 64×64 图像重新训练四个条件、三个种子。显式指定的输出路径用于保存个人复算结果。

```sh
python -m capacity.phase_energy --output local_inputs/rebuild-oscillator
python -m capacity.visual --probe-only
python -m capacity.visual --device cpu --output local_inputs/rebuild-visual
```

额外复算两独立信号实验可运行 `python -m capacity.controlled --output local_inputs/rebuild-controlled`。如需从官方 224×224 录像开始，可按基线说明安装读档依赖，再运行 `python -m capacity.frames`。图像训练使用的模型、损失、配对初值和批次规则均列在协议中。[数据重建说明](../baseline/README.md) · [训练与读出协议](protocol.md) · [小型 JEPA 实现](visual.py)

本次图像实验使用 PyTorch 2.12.0+cu130 和 RTX 5070 Ti Laptop GPU，读出在 CPU 完成。一次独立复核从空的录像缓存开始，重新下载数据并生成 64×64 图像，随后按相同软硬件配置重新训练全部 12 个模型。两份 CSV 和初始／最终编码包均与本版逐字节相同。图像输入包的 SHA-256 为 `47bf5f49b3b8106354b1d2839156b4647c5f8bbb95c23f1df1b82d1acbdb4b92`。[训练图像及动作](data/reacher64.npz) · [保存的初始与最终单帧编码](results/visual_encodings.npz)
