# JEPA 的表征容量与历史记忆

**[科研申请展示版 V1.0 · 发布页与可离线打开的实验笔记](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)**

本页属于后续研究分支 `research/history-capacity`。V1.0 的前五节从 LeWorldModel 的公开模型出发，发现训练时增加预测历史，有时会让一维图像编码从能量转向有符号相位，其他训练也会学到三倍角成分。本分支在第 6 节追问：**当两个物理系统共用一个单帧编码时，过去几帧能弥补压缩造成的物理预测能力差距吗？** [本分支主 Notebook](LeWorldModel_lab.ipynb) · [可离线阅读的 HTML](LeWorldModel_lab.html) · [直接读第 6 节](LeWorldModel_lab.html#section-6)

## 一个数怎样同时描述两个振子？

两个独立振子分别显示在左右面板。光点横纵坐标是该振子的位置和速度。左边每步转 60°，右边转 60° 或 120°，两种设置的单帧总体分布相同。

先手算一个参考系统。假设每帧只保留两个位置的和。无噪声时，两个振子同频，四次读数只能区分四维状态中的两个方向；角速度不同时，四次读数能区分全部四个方向。加上实验使用的过程噪声，异频时，“位置之和看四帧”的下一状态 MSE 为 0.648，低于“分别保留两个位置看一帧”的 0.680。这给出了一种**用历史弥补窄编码**的具体方式。接下来的网络只拿到像素，能否学出支持同样预测的编码需要实测。[解析参考与生成器](research/two_modes.py)

## 让网络从图像学习

训练时，预测器根据 H 帧视觉编码预测下一帧编码。两种频率组合分别比较编码宽度 d=1、2 和训练历史 H=1、4，每组有四个参数初始化，共 32 个模型。全部模型使用相同的抽样窗口顺序，同一宽度内的条件逐初始化配对。训练只看亮度图。训练结束后冻结编码器，在 256 条校准轨迹上另拟合一个线性读出器，从最近 k 帧编码预测下一步真实的 (x₁,v₁,x₂,v₂)。同一种动力学下，所有模型使用相同的 512 条测试轨迹，对四个坐标等权计算 MSE，越低越好。两种动力学共用初态和基础噪声抽样。[训练前约定](research/protocol.md) · [训练实现](research/two_training.py) · [评分实现](research/two_evaluation.py)

| 两侧步进角 | 一维，一帧训练与读出 | 一维，四帧训练与读出 | 二维，一帧训练与读出 | 一维弥补了多少差距？ |
|---|---:|---:|---:|---|
| 60° / 60° | 0.991 | 0.808 | 0.680 | 3 对部分弥补，1 对没有改善 |
| 60° / 120° | 0.953 | 0.798 | 0.672 | 3 对部分弥补，1 对没有改善 |

表中是四个初始化的均值。两种动力学各自的四个配对都存在一维与二维的起始差距。按种子逐一检查，四帧的一维模型共六次缩小差距，八次比较均未追平本种子的二维单帧模型。在异频设置下，事先给定的位置编码显示追平在数学上可行；本次从像素训练出的编码没有达到它。[八项逐种子比较](research/results/two_compensation.csv) · [64 种训练与读出组合及分坐标误差](research/results/two_forecasts.csv)

**帮助来自读出器多看了几帧，还是训练改变了编码？** 先固定一帧训练所得的编码，让物理读出从一帧扩到四帧；再固定四帧读出条件，改用四帧训练所得的编码并重新拟合读出。沿这条比较路径，同频时，一维模型的平均 MSE 改善 0.183，其中两步分别贡献约 0.0002 与 0.1830；异频时总改善 0.155，两步分别贡献 0.019 与 0.136。异频种子 83 的第二步反而使误差上升约 0.110。平均收益主要出现在训练条件改变后，具体结果仍取决于参数初值。[逐种子分解](research/results/two_decomposition.csv) · [单帧可读出的物理量](research/results/two_probes.csv)

这些结论针对两个给定转角、小网络、四个初始化和线性物理读出。增加宽度还改变了训练头参数数目与去相关项。测试轨迹的配对重采样区间衡量的是这批已训练模型的误差波动，推广到其他初始化或架构还需要新的训练。[区间估计](research/results/two_intervals.csv)

## 复算与版本恢复

在本分支仓库根目录下，用 Python 3.13 安装依赖。以下命令依次重算解析参考、用随附权重重评分、从像素重训并评估新权重。有 CUDA 环境时可以把 `--device cpu` 改为 `--device cuda`。

```sh
python -m pip install -r stage1/requirements.txt
python -m research.two_modes
python -m research.two_evaluation --output local_inputs/two-readouts
python -m research.two_training --device cpu --output local_inputs/two-rebuild
python -m research.two_evaluation --models local_inputs/two-rebuild/two_models.npz --output local_inputs/two-rebuild
```

用 `python -m jupyterlab LeWorldModel_lab.ipynb` 打开完整研究过程。第 6 节的模拟数据可由种子本地生成；全本首次运行的官方 LeWM 复现还需模型文件。[分支归档模型](research/results/two_models.npz) · [前五节复算说明](capacity/README.md)

如需同时保留两版，可在仓库旁新建 V1.0 的独立工作目录。发布页的恢复包另含 Git 历史和复算主笔记所需的官方模型资产。[冻结版源代码](https://github.com/edwardwwwy/lewm-history-representation/tree/v1.0.0) · [V1.0 发布与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

```sh
git fetch origin tag v1.0.0
git worktree add --detach ../lewm-v1.0 v1.0.0
```
