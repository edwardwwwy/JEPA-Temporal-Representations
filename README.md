# JEPA 的表征容量与历史记忆 · V1.0

机械臂经过同一姿态时可以向不同方向运动。过去的画面能帮助预测未来，但如果预测器在**训练时**就能回看过去，只看当前一帧的视觉编码器会把有限的坐标留给什么？本项目从 LeWorldModel（LeWM）的官方模型出发，围绕这个问题做配对实验。

[主 Jupyter Notebook](LeWorldModel_lab.ipynb) · [离线阅读版](LeWorldModel_lab.html) · [核心像素实验（第 5 节）](LeWorldModel_lab.html#section-5) · [训练代码、数据与复算说明](capacity/README.md)

## 从原模型走到表征学习问题

1. **复现与冻结模型。** 在较小数据集上复算原论文 TwoRoom 位置读出，得到相关系数 0.99548，论文为 0.996。在 32 条 Reacher 轨迹上，给官方预测器重复当前帧，预测误差比真实三帧高 41.4%，但从预测编码读出的腕角误差仅相差约 0.05°。冻结编码器时，同一张图始终得到同一向量。要观察它如何学会保留信息，需要把历史干预移到训练期间。[论文](https://arxiv.org/html/2603.19312v3) · [复算记录](baseline/README.md) · [冻结模型实验](LeWorldModel_lab.html#section-2)
2. **可手算的例子。** 原研究报告《LeWorldModel 的表征容量与历史记忆》提出让同一个振子的有符号位置和能量竞争一个编码坐标。在预先限定的二者线性组合中，新数据的训练结果是：一帧预测头选择能量，两帧头选择位置。固定位置编码再换头，测试 MSE 从 0.8424 降至 0.5657；固定能量编码后，两种头的 MSE 都约为 0.5955。多一帧让位置变得更可预测，改变了哪种特征值得保留。[推导与实测](LeWorldModel_lab.html#section-3)
3. **真实录像上的训练。** 在同一批 Reacher 图像和动作上从头训练小型卷积 JEPA。给预测器一帧或三帧历史后，再分别冻结编码器，从一张留出图像读真实关节角。三帧训练使肩腕平均角误差在二维编码下从 44.83° 降至 44.09°，八维下从 44.53° 降至 43.67°。肩角容易读，腕角在所有模型中都较难读。为进一步区分物理量本身的可见性与训练造成的选择，下一步回到已知动力学的图像。[录像上的训练对照](LeWorldModel_lab.html#section-4)

## 去掉特征字典后，网络从像素学到了什么？

将振子的位置和速度显示为相平面上一个光点的横纵坐标。编码器逐帧读取 16×16 像素，自行学习一维或二维向量。训练只要求预测下一帧的编码，并约束编码的方差和坐标相关性。在每个宽度内，给预测器一帧或两帧历史，其他训练条件逐种子配对。训练结束后，才用物理标签检查冻结编码里能否线性读出**能量**和**某个有符号相位方向**。相位方向可以是位置与速度的任意线性组合，由校准集选定；最终评分使用另外 512 条轨迹。[训练前的比较规则](capacity/pixel_protocol.md) · [模型与训练循环](capacity/pixel_jepa.py)

| 编码宽度 | 四组配对中观察到什么？ |
|---|---|
| 一个坐标 | 种子 11、53 下，一帧训练后能量 R² 约 0.97，两帧训练后相位 R² 约 0.99，原本占优的物理量发生翻转。种子 23 下两种历史的两项读出均接近零。种子 37 下，两帧训练反而让能量 R² 从约零升至 0.97。 |
| 两个坐标 | 四个种子内部的相位与能量 R² 随历史改变均不足 0.006。种子 37 的两种模型都能读出位置和速度（两坐标平均 R² 约 0.993），其余三个种子的两种模型都易读出能量。 |

**历史窗口可以改变神经网络从像素学到的单帧表征。** 一维的两对强翻转说明手算模型中的现象可以出现，另两对则划出了它的边界。二维条件下同一种子的读出较稳定，不同种子却得到了不同的物理解。这里的“读出”指从冻结编码做线性预测。同一配对只改变历史；不同种子同时改变初始权重和批次顺序，因而种子之间的分化还不能单独归因于初始化。宽度变化也改变了预测头的大小和去相关约束。[全部物理读出与换头误差](capacity/results/pixel_probes.csv) · [逐种子配对差](capacity/results/pixel_pairs.csv)

![同一个振子的一维编码响应。四列为配对初值，上行为一帧训练，下行为两帧训练。](capacity/results/pixel_response_maps.png)

图中横轴是位置 x，纵轴是速度坐标 v，颜色是编码器对该状态图像的单个输出。比较同一列的形状：种子 11 和 53 从环状变成沿一个方向变化，种子 23 的两种历史都保留了绕中心交替的颜色区域。每个模型的整体正负号可以互换。

**两项读出都接近零时，编码里还有什么？** 三个一维模型的响应图绕中心出现六个交替区域，由此提出了事后的三倍角解释。用物理量反过来预测冻结的编码，在位置、速度、能量上加入 (x+iv)³ 的实部与虚部后，三组在另一批 512 条轨迹上的解释 R² 分别增加 0.928、0.924、0.891，相邻帧编码的相关系数约为 −0.47。振子每步转 60°，三倍角恰好转 180°，这个结构提供了一种与特定动力学吻合的解释。[看图后写定的检验](capacity/pixel_symmetry_protocol.md) · [全部八个标量模型的结果](capacity/results/pixel_symmetry.csv)

## 怎样运行

在仓库根目录用 Python 3.13 安装依赖并打开主笔记。选择该环境的内核，从头执行所有单元。HTML 已内嵌图形，可直接离线阅读。首次运行官方模型需要获取检查点与模型定义。

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

核心像素实验可以单独复算。第一条使用随仓库提供的全部权重，在 CPU 上重新生成独立轨迹并拟合读出器。后两条从像素重新训练，再用新权重执行同样的评估。有 CUDA 环境时可将 `--device cpu` 换成 `--device cuda`。

```sh
python -m capacity.pixel_evaluation --output local_inputs/pixel-readouts
python -m capacity.pixel_jepa --device cpu --output local_inputs/pixel-rebuild
python -m capacity.pixel_evaluation --models local_inputs/pixel-rebuild/pixel_models.npz --output local_inputs/pixel-rebuild
```

[全部实验的命令与数据出处](capacity/README.md) · [冻结模型时期的完整历史笔记](https://github.com/edwardwwwy/lewm-history-representation/blob/d963e0bd36e1eee98c95431dd7605a66be3e806a/LeWorldModel_lab.ipynb)

## 查看与恢复 V1.0

申请展示使用标签 `v1.0.0`。下载发布页的 `LeWorldModel_lab.html`，双击即可离线阅读正文和图。已有仓库时，下面两条命令会在旁边打开一个独立的 V1.0 目录，方便与研究分支并存。[V1.0 发布页与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

```sh
git fetch origin tag v1.0.0
git worktree add --detach ../lewm-v1.0 v1.0.0
```

恢复包 `lewm-v1.0-recovery.zip` 包含 Git 历史、标签及主笔记所需的官方 Reacher 权重和模型定义。解压后可按包内说明从本地 Git bundle 克隆，复制随附的 `local_inputs` 后复跑。Python 环境仍需按依赖清单安装。仅重算振子主实验时，代码、权重和生成轨迹所需的种子都已包含在 Git 版本里。
