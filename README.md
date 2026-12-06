# JEPA 的表征容量与历史记忆

从 LeWorldModel 的机械臂录像出发，我们要问：预测器能回看几帧，会改变单帧编码器学到什么吗？当编码只允许几个坐标时，训练要求预测器用它们预测未来。如果预测器还可以回看过去几帧，哪些线索依然需要保存在当前帧的编码里？**项目研究训练时可用的历史，如何影响有限容量的单帧表征。**

[打开主 Jupyter Notebook](LeWorldModel_lab.ipynb) · [离线阅读版](LeWorldModel_lab.html) · [简单模型的推导](LeWorldModel_lab.html#section-3) · [真实图像上的训练对照](LeWorldModel_lab.html#section-4) · [训练结果、来源与复算](capacity/README.md)

## 怎样检验训练时的信息取舍

先从原研究记录《LeWorldModel 的表征容量与历史记忆》（2026 年 12 月 6 日修订，第 7–8、10 页）提取一个能手算的问题。振子在平衡点两侧的对称位置可以具有相同的能量，而位置坐标的符号相反。让单帧编码器只输出**位置与能量的一项线性组合**，分别在一帧与两帧预测头下，按训练误差共同选择编码系数和头的权重。训练结束后，把每个编码器都固定，再为它各拟合一帧与两帧的预测头。这样可以分开观察“头多看一帧”和“编码器在训练中改选了特征”。[振子参数、取样和交换预测头的方法](capacity/phase_energy_protocol.md)

在预定的转角和噪声下，**一帧训练选择保留能量，两帧训练选择保留有符号位置**。固定学到的位置编码后，把预测头从一帧改成两帧，留出集误差从 0.8424 降到 0.5657；固定能量编码时，两种头的误差都约为 0.5955。相邻位置有助于判断振子正往哪边走，位置的未来因而更可预测；能量的延续性从当前一帧就能利用。这一取舍在预先给定的两个候选特征之间发生。[拟合与评分代码](capacity/phase_energy.py) · [四种组合的留出集结果](capacity/results/phase_energy_runs.csv)

再用 Reacher 的模拟器录像从头训练小型卷积 JEPA。每个编码器始终逐帧处理图像，预测器分别只看一帧或看三帧。把编码维度分别设为 2 和 8，每组做三个配对初始化。同一维度内共享初值、轨迹、动作、批次和 600 步训练预算。训练过程只使用图像和动作。训练后冻结编码器，单独编码同一批留出图像，用线性读出预测肩角、腕角。输出维度在这里衡量瓶颈宽度。[训练与评分协议](capacity/protocol.md)

| 单帧编码维度 | 预测器用一帧训练 | 预测器用三帧训练 |
|---|---:|---:|
| 2 | 44.83° | 44.09° |
| 8 | 44.53° | 43.67° |

表中是 8 条留出轨迹上肩、腕等权的绝对角度误差，再对三个初值取平均。三帧训练使这个平均误差分别降低 0.74° 和 0.86°。各设置的肩角误差约 9°，腕角仍约 78–80°，且不同初值下的关节误差变化方向并不完全一致。这组图像实验给出了训练历史影响单帧线性读出的量级，尚不能据此判定瓶颈越窄，肩、腕信息就越会发生竞争。[逐次训练与角度误差](capacity/results/visual_runs.csv)

## 这个问题从何而来

项目从复现 LeWorldModel（LeWM）开始。它用单帧编码器把图像变为向量，再用预测器根据这些向量和动作预测未来编码。先运行作者发布的权重，在较小数据集上复算论文中的 TwoRoom 位置读出，再在一批 Reacher 轨迹上建立预测基线。[原论文](https://arxiv.org/html/2603.19312v3) · [基线的代码与记录](baseline/README.md)

接下来固定已训练的模型，替换较早的视觉输入。在 32 条 Reacher 轨迹上，重复当前帧使平均编码预测误差上升 **41.4%**。但在 8 条留出轨迹上，用同一个腕角读出器评估下一步物理姿态，两种历史的平均腕角误差只相差约 **0.05°**。这提出了一个解释上的困难：误差变小，究竟是哪些关于世界的信息变得更有用？[历史消融](history/protocol.md) · [腕角读出](dynamics/protocol.md)

为检验预测差别有没有实际后果，项目设计了一个双动作对照。让模拟器从同一状态分别执行 A 和 B，检查模型能否预测两种未来的中点、两者的差，以及选出通向目标的动作。原 Reacher 动作对中，真实历史在 **29/32** 条轨迹上降低了动作差分误差，但两组都选对了 256 个目标。把动作拉近后，真实历史与重复帧分别错选 9、14 次，平均物理收益的轨迹重采样区间跨零。重复画面还可能与实录动作不协调。这些结果说明了冻结预测器如何使用历史。要观察编码器怎样学会保留信息，需要在训练时改变预测器能看到的历史。[主笔记中的冻结模型实验](LeWorldModel_lab.html#section-2) · [逐起点结果与评估代码](branches/README.md)

## 怎样运行

在仓库根目录用 Python 3.13 环境运行：

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

本机已有虚拟环境时，可直接运行 `.\.venv\Scripts\python.exe -m jupyterlab LeWorldModel_lab.ipynb`。在 Jupyter 中选择该环境的内核，执行 **Restart Kernel and Run All Cells**。也可以在同一环境中独立重算振子实验和 12 次图像训练，输出保存在本机目录：

```sh
python -m capacity.phase_energy --output local_inputs/rebuild-oscillator
python -m capacity.visual --device cpu --output local_inputs/rebuild-visual
```

HTML 已内嵌图形，下载后可直接阅读。首次运行官方模型需要下载检查点和模型定义；模拟器重建另有入口。[重建与核验说明](branches/README.md) · [冻结模型阶段的完整实验笔记](https://github.com/edwardwwwy/lewm-history-representation/blob/d963e0bd36e1eee98c95431dd7605a66be3e806a/LeWorldModel_lab.ipynb)
