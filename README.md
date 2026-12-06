# 从零读 LeWorldModel：一次机械臂运动的预测

**从这里开始：用 Jupyter 打开根目录的 [LeWorldModel_lab.ipynb](LeWorldModel_lab.ipynb)。** 如果只想看图和已经算好的结果，用浏览器打开旁边的 [LeWorldModel_lab.html](LeWorldModel_lab.html)。

机械臂出现在同一个位置时，可以正向左转，也可以正向右转。从一张图中能看见姿态，第二张图还可能透露运动方向。要把这个直觉变成一个实验，先弄清楚 LeWorldModel（LeWM）究竟看见了什么，又在预测什么。

本项目是一份面向物理系本科生的机器学习实验笔记。当前进度是**第一阶段：理解官方模型并跑通基本流程**。所有学习和后续实验都从同一本 Notebook 开始。

## 文件夹里有什么

| 位置 | 什么时候打开 |
|---|---|
| [LeWorldModel_lab.ipynb](LeWorldModel_lab.ipynb) | 学习、改参数和重跑实验。它是整个项目的主笔记。 |
| [LeWorldModel_lab.html](LeWorldModel_lab.html) | 离线阅读同一份笔记，直接查看代码、图和运行结果。 |
| [stage1/](stage1/) | 追踪第一阶段的实现。推理和训练代码在这里，用到的机械臂片段在 [data/](stage1/data/)。 |
| `local_inputs/`、`.venv/` | 本机运行时使用的模型文件与 Python 环境。 |
| [archive/](archive/) | 查阅重构前的材料。 |

## 从哪一格开始

1. **先看图，再读代码。** 取一段真实的 Reacher 模拟机械臂轨迹。给前三张图编号，在纸上标出相邻两帧之间的控制动作。第四张图留到最后检查预测。
2. **亲手跟一次前向计算。** 同一个编码器将每张图变成 192 个数。给预测器三份编码及相应动作，取最后位置的输出，再跟实际第四张图的编码逐项比较。Notebook 同时展示真实图像和潜空间预测图。
3. **看模型怎样更新。** 在临时模型上，用官方三帧上下文完成一次训练更新。检查编码器与预测器是否都收到梯度。一次更新只用于理解训练过程。
4. **换一个起始时刻。** 先根据图像写下对运动的判断，再重跑并记下误差。这个小练习保留原窗口长度。

复现入口采用作者发布的 **LeWM-Reacher** 权重。JEPA 是它采用的学习框架。论文从像素和动作开始训练模型；本阶段复用其检查点，目的是学会读、运行和修改一套真正的训练与预测代码。[原论文第 3.1 节](https://arxiv.org/html/2603.19312v3#S3.SS1) · [作者代码](https://github.com/lucas-maes/le-wm) · [Reacher 检查点](https://huggingface.co/quentinll/lewm-reacher/tree/62adae4b71dc474ddf8f794c476ebfe737a743ca)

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

## 第二阶段只留下一个实验设计

冻结当前检查点，选取相同轨迹片段，比较“真实三帧”与“三个视觉槽都放当前帧”。两组使用相同动作和相同下一帧目标，先只计算一种指标——下一帧编码的均方误差。这个对照能检验已训练预测器对过去画面的依赖。要问训练时的历史是否改变单帧编码器学到的内容，需要另行训练和评估。具体配对和判读方式留在主 Notebook 末尾，等检查完第一阶段再决定是否运行。
