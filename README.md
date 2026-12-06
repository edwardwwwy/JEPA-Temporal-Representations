# LeWorldModel 实验记录：过去两帧怎样影响机械臂预测？

**从这里开始：用 Jupyter 打开根目录的 [LeWorldModel_lab.ipynb](LeWorldModel_lab.ipynb)。** 如果只想看图和已经算好的结果，用浏览器打开旁边的 [LeWorldModel_lab.html](LeWorldModel_lab.html)。

机械臂出现在同一个位置时，可以正向左转，也可以正向右转。从一张图中能看见姿态，第二张图还可能透露运动方向。要把这个直觉变成一个实验，先弄清楚 LeWorldModel（LeWM）究竟看见了什么，又在预测什么。

这是一个从物理观测出发的本科研究项目。主笔记从读懂模型、运行官方权重开始，逐步建立预测基线。**本轮审核从第 6 节开始读。** 可以先看 32 条轨迹的整体结果，再回到机械臂画面，检查哪些时刻与平均趋势不同。

## 当前实验：保留或替换过去两帧

在同一份冻结的 Reacher 模型上，对每个窗口各预测两次。第一次给模型三张连续画面，第二次把当前画面放进全部三个视觉槽。两次使用完全相同的当前帧、三段实录动作和下一帧目标。评分比较 0.2 秒后预测与实际图像编码之间的均方误差（MSE），数值越小越准。

| 冻结预测器的视觉输入 | 32 条轨迹等权平均的 MSE |
|---|---:|
| 真实三帧 | 0.006454 |
| 当前帧重复三次 | 0.009127 |

重复帧使 MSE 平均增加 **0.002674**，相对真实三帧上升 **41.4%**。将整条轨迹成对重采样得到的 95% 区间为 **[0.002385, 0.002974]**（绝对 MSE 差）。32 条轨迹各自的平均值都偏向真实历史。逐窗看，真实历史在 901 个窗口误差较低，重复历史在 315 个窗口误差较低，无平局。[实验协议](history/protocol.md) · [逐窗误差](history/results/windows.csv) · [逐轨迹误差](history/results/episodes.csv)

第 6 节还展示了按运动幅度预选的三个片段。它们恰好都是重复帧更准。例如，轨迹 9 的第 60、65、70 步，腕关节在相邻画面间依次转过 −20.3°、−14.0°，运动方向清晰，但保留历史与重复当前帧预测第 75 步的 MSE 很接近（0.003229、0.003174）。重复画面同时抹去了运动变化，也可能与实录动作不协调。这次实验说明训练好的预测器对历史输入敏感；哪些物理信息有助于预测，仍待检验。[片段选择规则](history/clip_protocol.md)

## 已审核的原模型基线

| 问题 | 在哪些数据上评分 | 结果 |
|---|---|---|
| 原论文表 3 的缩小复算：TwoRoom 的位置是否容易线性读出？ | 64 条轨迹拟合，另外 16 条、256 帧测试 | 两个位置坐标的平均 Pearson 相关系数为 **0.99548**。论文报告 0.996。原文没有完整说明目标尺度和划分，MSE 的精确数值不能直接对表。 |
| 本项目的 Reacher 评估：给定记录中的动作，下一帧编码能预测多准？ | 固定第 9–40 条模拟器轨迹，共 1,216 个三帧窗口 | LeWM 的平均 MSE 为 **0.006454**，沿用当前编码为 **0.503699**。全部 32 条轨迹的平均误差都有改善；逐窗看，有 6 个窗口沿用当前编码更准。 |

两项结果分别衡量当前位置和下一步视觉编码。官方数据可能参与过预训练。可在主笔记第 4、5 节查看取样方法、反例和全部图形，或直接复算。[基线代码、输入与逐条记录](baseline/README.md)

## 文件夹里有什么

| 位置 | 什么时候打开 |
|---|---|
| [LeWorldModel_lab.ipynb](LeWorldModel_lab.ipynb) | 学习、改参数和重跑实验。它是整个项目的主笔记。 |
| [LeWorldModel_lab.html](LeWorldModel_lab.html) | 离线阅读同一份笔记，直接查看代码、图和运行结果。 |
| [stage1/](stage1/) | 追踪第一阶段的实现。推理和训练代码在这里，用到的机械臂片段在 [data/](stage1/data/)。 |
| [baseline/](baseline/) | 核对 TwoRoom 原论文指标与 Reacher 多轨迹预测基线。 |
| [history/](history/) | 重跑本轮配对消融，核对逐窗误差和三段机械臂录像的选择规则。 |
| `local_inputs/`、`.venv/` | 本机运行时使用的模型文件与 Python 环境。 |
| [archive/](archive/) | 查阅重构前的材料。 |

## 在主 Notebook 里怎样检查证据

1. **先看图，再读代码。** 取一段真实的 Reacher 模拟机械臂轨迹。给前三张图编号，在纸上标出相邻两帧之间的控制动作。第四张图留到最后检查预测。
2. **亲手跟一次前向计算。** 同一个编码器将每张图变成 192 个数。给预测器三份编码及相应动作，取最后位置的输出，再跟实际第四张图的编码逐项比较。Notebook 同时展示真实图像和潜空间预测图。
3. **看模型怎样更新。** 在临时模型上，用官方三帧上下文完成一次训练更新。检查编码器与预测器是否都收到梯度。一次更新只用于理解训练过程。
4. **按原论文选一项实验。** 附录 F.2 表 3 报告了 TwoRoom 小球位置的线性读出。第 4 节使用作者的 TwoRoom 权重和图像，按整条轨迹划分拟合和测试。原仓库的 `eval.py` 是闭环规划入口。探针的缩小复算采用单独列出的拟合与评分规则。[论文表 3](https://arxiv.org/html/2603.19312v3#A6.T3) · [作者评估代码](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/eval.py) · [本地探针协议](baseline/official_protocol.md)
5. **回到 Reacher，看整批轨迹。** 冻结官方预测器，保留原三帧与对应动作，对同一个未来编码比较模型与“沿用当前编码”的均方误差。轨迹 9–40 的每个合法窗口都纳入统计；窗口在同一轨迹内有重叠，汇总以整条轨迹为单位。[本项目的预测评估协议](baseline/prediction_protocol.md)
6. **只替换过去两张画面。** 在同一预测器中改变视觉历史，对每个窗口做配对比较。先看每条轨迹的平均差，再用三段原始录像核对逐窗结果。[消融代码](history/ablation.py) · [完整结果摘要](history/results/summary.json)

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

只复算第 6 节的两组预测误差，可在同一环境的仓库根目录运行：

```sh
python -m history.ablation
```

这条命令使用随仓库提供的逐帧冻结编码和实录动作，逐窗执行官方预测器，并将结果写入 `history/results/`。主笔记另附三段原始录像。下一次审核可以讨论一个问题：在当前姿态和动作相近的片段中，过去的运动方向能否帮助解释真实历史何时更有用？
