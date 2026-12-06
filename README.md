# LeWorldModel 实验记录：先建立预测基线

**从这里开始：用 Jupyter 打开根目录的 [LeWorldModel_lab.ipynb](LeWorldModel_lab.ipynb)。** 如果只想看图和已经算好的结果，用浏览器打开旁边的 [LeWorldModel_lab.html](LeWorldModel_lab.html)。

机械臂出现在同一个位置时，可以正向左转，也可以正向右转。从一张图中能看见姿态，第二张图还可能透露运动方向。要把这个直觉变成一个实验，先弄清楚 LeWorldModel（LeWM）究竟看见了什么，又在预测什么。

这是一个从物理观测出发的本科研究项目。前一轮用作者发布的 Reacher 检查点完成了从像素和动作到下一帧编码的推理，并验证了一次参数更新。本轮先回答两个可测量的问题：已训练的单帧编码能读出多准的位置？完整预测器在一批运动轨迹上比直接沿用当前编码好多少？

## 这次得到的基线

| 问题 | 在哪些数据上评分 | 结果 |
|---|---|---|
| 原论文表 3 的缩小复算：TwoRoom 的位置是否容易线性读出？ | 64 条轨迹拟合，另外 16 条、256 帧测试 | 两个位置坐标的平均 Pearson 相关系数为 **0.99548**。论文报告 0.996。原文没有完整说明目标尺度和划分，MSE 的精确数值不能直接对表。 |
| 本项目的 Reacher 评估：给定记录中的动作，下一帧编码能预测多准？ | 固定第 9–40 条模拟器轨迹，共 1,216 个三帧窗口 | LeWM 的平均 MSE 为 **0.006454**，沿用当前编码为 **0.503699**。全部 32 条轨迹的平均误差都有改善；逐窗看，有 6 个窗口沿用当前编码更准。 |

两项结果分别衡量当前位置和下一步视觉编码。官方数据可能参与过预训练。可在主笔记第 4、5 节查看取样方法、反例和全部图形，或直接复算。[本轮代码、输入与逐条记录](baseline/README.md)

## 文件夹里有什么

| 位置 | 什么时候打开 |
|---|---|
| [LeWorldModel_lab.ipynb](LeWorldModel_lab.ipynb) | 学习、改参数和重跑实验。它是整个项目的主笔记。 |
| [LeWorldModel_lab.html](LeWorldModel_lab.html) | 离线阅读同一份笔记，直接查看代码、图和运行结果。 |
| [stage1/](stage1/) | 追踪第一阶段的实现。推理和训练代码在这里，用到的机械臂片段在 [data/](stage1/data/)。 |
| [baseline/](baseline/) | 核对本轮两个实验的取样规则、重算代码和逐条结果。 |
| `local_inputs/`、`.venv/` | 本机运行时使用的模型文件与 Python 环境。 |
| [archive/](archive/) | 查阅重构前的材料。 |

## 在主 Notebook 里怎样检查证据

1. **先看图，再读代码。** 取一段真实的 Reacher 模拟机械臂轨迹。给前三张图编号，在纸上标出相邻两帧之间的控制动作。第四张图留到最后检查预测。
2. **亲手跟一次前向计算。** 同一个编码器将每张图变成 192 个数。给预测器三份编码及相应动作，取最后位置的输出，再跟实际第四张图的编码逐项比较。Notebook 同时展示真实图像和潜空间预测图。
3. **看模型怎样更新。** 在临时模型上，用官方三帧上下文完成一次训练更新。检查编码器与预测器是否都收到梯度。一次更新只用于理解训练过程。
4. **按原论文选一项实验。** 附录 F.2 表 3 报告了 TwoRoom 小球位置的线性读出。本轮使用作者的 TwoRoom 权重和图像，按整条轨迹划分拟合和测试。原仓库的 `eval.py` 是闭环规划入口。探针的缩小复算采用单独列出的拟合与评分规则。[论文表 3](https://arxiv.org/html/2603.19312v3#A6.T3) · [作者评估代码](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/eval.py) · [本地探针协议](baseline/official_protocol.md)
5. **回到 Reacher，看整批轨迹。** 冻结官方预测器，保留原三帧与对应动作，对同一个未来编码比较模型与“沿用当前编码”的均方误差。轨迹 9–40 的每个合法窗口都纳入统计；窗口在同一轨迹内有重叠，汇总以整条轨迹为单位。[本项目的预测评估协议](baseline/prediction_protocol.md)

项目研究的模型是 **LeWorldModel（LeWM）**，JEPA 是它采用的学习框架。两个环境各用作者为该环境训练的检查点。[原论文第 3.1 节](https://arxiv.org/html/2603.19312v3#S3.SS1) · [作者代码](https://github.com/lucas-maes/le-wm) · [Reacher 权重](https://huggingface.co/quentinll/lewm-reacher/tree/62adae4b71dc474ddf8f794c476ebfe737a743ca) · [TwoRoom 权重](https://huggingface.co/quentinll/lewm-tworooms/tree/77adaae0bc31deab21c93740d1f8bb947cd0bdec)

## 在自己的机器上运行

在这台 Windows 电脑上，仓库已有配置好的本地环境。从本目录的 PowerShell 运行以下命令，进入后选择 **Python (LeWM stage 1)** 内核。

```powershell
.\.venv\Scripts\python.exe -m jupyterlab LeWorldModel_lab.ipynb
```

在另一台电脑上，下载或克隆整个项目，打开一个 Python 3.13 虚拟环境，在仓库根目录执行：

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

在 Jupyter 中选择上述环境的内核，再选 **Restart Kernel and Run All Cells**。默认使用 CPU。项目包含教学所需的图像和动作片段。首次运行时需要取得固定版本的原始权重（约 72 MB）及模型定义；本机已有的匹配文件可复用。只想查看本次输出时，直接用浏览器打开离线阅读版。[命令行入口](stage1/README.md) · [图像、动作与权重的来源](stage1/data/SOURCES.md)

## 基线审核后再决定的问题

两段运动可能经过相近的位置，却有不同的速度。模型的预测有多少得益于过去两张画面？本轮基线将动作和原始三帧都交给预测器，无法分开它们的贡献。后续可以在相同当前帧、动作和目标下改变视觉历史；用当前帧填满三个槽会产生模型训练时少见的输入，解释差值时也要考虑这种分布变化。
