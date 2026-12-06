# JEPA 的表征容量与历史记忆

**预测器能看见过去几帧，会怎样改变编码器从当前一帧保留的信息？** 项目从 LeWorldModel 对机械臂轨迹的预测入手，逐步走到一个可以控制动力学、编码宽度和训练目标的双振子实验。[主 Notebook](LeWorldModel_lab.ipynb) · [离线阅读版](LeWorldModel_lab.html) · [V1.0 科研申请展示版与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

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

离线 HTML 可直接打开。若要操作 Notebook，在 `research/history-capacity` 分支根目录使用 Python 3.13。第 6–7 节的模拟轨迹可由种子生成。前五节涉及官方模型资产，获取方式见 [V1.0 复算说明](capacity/README.md)。

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

用随附权重复核数据可跳过训练。以下命令分别计算解析误差、检验像素编码的显式构造、重算第 6 节和第 7 节结果。新输出写入 `local_inputs/`。[第 6 节归档权重](research/results/two_models.npz) · [第 7 节归档权重](research/results/target_models.npz)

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
