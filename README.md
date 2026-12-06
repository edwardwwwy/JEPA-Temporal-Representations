# JEPA 的表征容量与历史记忆

**预测器能看见过去几帧，会怎样改变编码器从当前一帧保留的信息？** 项目从 LeWorldModel 对机械臂轨迹的预测入手，逐步走到一个可以控制动力学、编码宽度和训练目标的双振子实验。[主 Notebook](LeWorldModel_lab.ipynb) · [离线阅读版](LeWorldModel_lab.html) · [最新研究 · 第 8 节](LeWorldModel_lab.html#section-8) · [V1.0 科研申请展示版与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

## 第 8 节 · 历史让原来的信息更好预测，还是改变了被预测的内容？

第 7 节用物理监督验证训练目标会影响编码选择。第 8 节回到无标签训练，编码器只凭图像学习预测自己下一步的输出。我们让两只振子沿固定方向旋转，或让它们在每一步独立随机选择转向。两种环境的单帧分布和一步位置相关相同。冻结各编码器后，在同一组测试轨迹上分别替换读出窗口、过去编码和未来目标，并从同一个物理状态再抽取一次未来，估计每种目标自身的不可预测程度。[实验约定](research/turn_protocol.md) · [动力学](research/turn_dynamics.py) · [交叉评分与两次未来](research/turn_evaluation.py)

固定转向且每帧只有一个编码坐标时，从一帧训练得到的编码出发，只把预测窗口从一帧扩到四帧，自预测误差平均降低 **0.0110**。换成四帧训练得到的编码，同样只扩大预测窗口，误差降低 **0.2074**。两个数字各自在同一编码上比较，均为四个初值的标准化 MSE 降幅。两种编码分别用各自的训练窗口预测自己，误差总共降低 0.154。由两次未来估计，目标自身的不可预测部分降低 0.209，剩余误差反而增加 0.055。随机转向时，两次扩大窗口的平均降幅都仅约 **0.0002**。对位置这个手算例子，随机转向使下一位置的条件均值只取决于当前位置；过去的位置即使有助于推断速度，也不能预知下一次转向。[逐初值比较](research/results/turn_comparisons.csv) · [位置与能量的手算参照](research/turn_reference.py)

相似的误差也可能对应不同的物理内容。固定转向的二维模型中，种子 83 的一帧训练编码主要保留右振子的状态，四帧训练编码主要保留左振子的状态，对各自这侧位置和速度的平均线性读出 R² 均约为 **0.98**。它们预测自身的误差分别为 **0.385** 和 **0.374**；让四帧训练编码预测旧编码的未来，误差升至 **1.010**。这是本次双振子实验中的一个初始化，其他初值的完整结果也已保留。[单帧物理读出](research/results/turn_probes.csv) · [全部输入与目标组合](research/results/turn_risks.csv)

## 从复现走到研究问题

- **第 1–5 节**从公开权重与 Reacher 轨迹开始。先冻结模型，观察替换历史帧如何改变预测。再从头训练小型视觉编码器，发现训练时增加历史可以改变单帧可读出的物理特征，一维编码也会随初始化偏向不同特征。这部分已封存在 V1.0。
- **第 6 节**让左右两个独立振子竞争同一个编码。每个光点的横、纵坐标表示位置和速度。左侧每步转 60°，右侧转 60° 或 120°。我们比较单帧编码有一个或两个数、预测器看一帧或四帧。在其他条件相同的八次配对中，一维模型有六次通过增加历史缩小了下一状态预测误差与二维单帧模型的差距，八次都未追平。固定物理读出的历史长度后，更换在不同历史条件下训练的编码器，仍能解释平均改善的大部分。[第 6 节](LeWorldModel_lab.html#section-6) · [逐初始化对照](research/results/two_compensation.csv) · [固定读出历史的比较](research/results/two_decomposition.csv)

## 第 7 节 · 为什么网络没有学到理论上可行的窄编码？

以两个转速不同的振子为例，每帧允许存一个数。比较两种编码，分别存左侧位置、存两侧位置之和。两个候选都标准化到方差 1。用过去四个数预测下一步，最优线性预测器给出如下总体均方误差，越低越好。[第 7 节](LeWorldModel_lab.html#section-7) · [解析计算](research/target_geometry.py) · [同一视觉网络内的显式构造](research/target_witness.py)

| 预测什么？ | 只存左侧位置 | 存两侧位置之和 |
|---|---:|---:|
| 该编码自己的下一个数 | **0.553** | 0.792 |
| 两个振子的下一状态，四坐标等权 | 0.744 | **0.648** |

排序随目标反转。把一个振子完全丢掉，可以让编码本身更容易预测；两个频率混在一起，连续读数却能帮助分辨两侧运动。这给出了训练可能偏好单侧编码的理由。下一步可以改变训练目标，直接检验编码器会不会跟着改变。

**改变目标，看单帧编码是否跟着变。** 在异频设置下保留自预测损失，额外让独立的线性预测头根据同样的历史预测下一物理状态。对左、右振子的误差分别给 9∶1、1∶1 或 1∶9 的权重。数据、每批窗口、初始化与训练步数配对。训练结束后冻结编码器，另拟合统一的线性读出，在 512 条新轨迹上评分。[训练前写定的方案](research/target_protocol.md) · [48 个新增模型的训练代码](research/target_training.py) · [统一评分代码](research/target_evaluation.py)

- 将强调的对象从右侧换成左侧，16 个宽度、历史与初始化组合中，左侧位置和速度的单帧平均读出 R² 均上升，右侧均下降。预测目标改变了可以从单帧读出的物理内容。[逐组配对](research/results/target_pairs.csv)
- 当两侧同等重要时，一维四帧模型在四个初始化中有三个取得低于对应二维单帧模型的四坐标预测误差。例外是种子 97，两者分别为 **0.708 和 0.689**。只用自预测目标或侧重任一振子时，均为四次中的零次。带物理标签的结果说明训练目标能改变这种宽度与历史的权衡。该实验只检验了上述异频系统、线性读出和四个初始化，仍无法确定每个网络最终选择某个解的全部原因。[全部容量配对](research/results/target_capacity.csv) · [64 个模型的原始评分](research/results/target_rows.csv)

## 阅读、复算与恢复

离线 HTML 可直接打开。若要操作 Notebook，在 `research/history-capacity` 分支根目录使用 Python 3.13。第 6–8 节的模拟轨迹可由种子生成。前五节涉及官方模型资产，获取方式见 [V1.0 复算说明](capacity/README.md)。

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

第 8 节的固定转向条件沿用第 6 节的 16 个无标签模型，随机转向条件另训练 16 个模型。前两条命令计算手算参照、用归档权重重做评估；后两条从头训练随机组并评分。训练脚本自动选择 CUDA 或 CPU。[固定转向权重](research/results/two_models.npz) · [随机转向训练](research/turn_training.py) · [随机转向权重](research/results/turn_models.npz)

```sh
python -m research.turn_reference
python -m research.turn_evaluation --output local_inputs/turn-review
python -m research.turn_training --output local_inputs/turn-rebuild
python -m research.turn_evaluation --random local_inputs/turn-rebuild/turn_models.npz --output local_inputs/turn-rebuild
```

第 6–7 节也可用归档权重重评分。下列命令计算解析误差、检验像素编码的显式构造，分别重算两节结果。[第 7 节归档权重](research/results/target_models.npz)

```sh
python -m research.target_geometry
python -m research.target_witness --output local_inputs/review
python -m research.two_evaluation --output local_inputs/review
python -m research.target_evaluation --output local_inputs/review
```

如要重训第 7 节的 48 个模型，脚本默认优先使用 CUDA，无 CUDA 时使用 CPU。可显式传入 `--device cpu`。第 7 节的评分默认读取第 6 节随附的对照权重。

```sh
python -m research.target_training --output local_inputs/target-rebuild
python -m research.target_evaluation --models local_inputs/target-rebuild/target_models.npz --output local_inputs/target-rebuild
```

V1.0 与后续工作分开保存。下列命令在仓库旁打开冻结源码，发布页另附 Git 历史与官方模型资产。[冻结版源码](https://github.com/edwardwwwy/lewm-history-representation/tree/v1.0.0) · [V1.0 发布页](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

```sh
git fetch origin tag v1.0.0
git worktree add --detach ../lewm-v1.0 v1.0.0
```
