# 训练历史与表征容量 · 复算说明

这个目录研究训练时预测器能回看多少帧，是否会改变单帧编码器保留的物理信息。在完整实验记录中，第 3 节在两个指定特征中选择，第 4 节在 Reacher 录像上训练视觉网络，第 5 节把神经网络与物理真值放回同一个振子实验。[特征字典](../LeWorldModel_experiment_log.html#section-3) · [Reacher 图像训练](../LeWorldModel_experiment_log.html#section-4) · [从光点像素学习表征](../LeWorldModel_experiment_log.html#section-5)

## 研究依据

振子问题来自《LeWorldModel 的表征容量与历史记忆》（2026 年 12 月 6 日修订）。对应页为第 1、4、7–8、10–12、15 页，其中第 7–8 页给出同一振子的位置与能量，第 10 页讨论固定编码后改变预测头。这里用新轨迹独立复算一个简化情形，报告中的其他训练和理论结果不计入这些数值。用户提供的 HTML 文件的 SHA-256 为 `c806f448ead26602b1bd69a460e9c0151a20b15aa154a7c54872fb3dd9652c78`。[本次复算方案](phase_energy_protocol.md)

Richthofer 与 Wiskott 的 Predictable Feature Analysis 已提出按给定预测模型下的可预测性选择低维特征。本项目具体检验改变预测器的历史长度时，同一个振子的位置与能量之间的取舍会怎样变化。[Predictable Feature Analysis（作者预印本，2013）](https://arxiv.org/abs/1311.2503)

| 实验 | 训练与评估 | 核对结果 |
|---|---|---|
| 受控编码选择 · 同一振子 | 从振子状态生成有符号位置与中心化能量。训练集选择单坐标编码，固定它后分别拟合一帧和两帧预测头。 | [四种配对结果](results/phase_energy_runs.csv) · [所有候选编码](results/phase_energy_search.csv) · [计算代码](phase_energy.py) |
| 主实验 · Reacher 录像 | 从作者的 Reacher 数据中取轨迹 9–40，按面积平均将图像缩小至 64×64。仅在轨迹 9–32 用图像和动作训练；冻结编码后用相同划分拟合与测试肩角、腕角读出。 | [12 次训练结果](results/visual_runs.csv) · [按留出轨迹拆分的结果](results/visual_episodes.csv) · [源数据与许可](../stage1/data/SOURCES.md) |
| 核心实验 · 振子相平面图像 | 用 16×16 像素显示相状态。仅用像素训练 16 个模型，配对改变预测器历史 H 或编码宽度 d，用共同的物理真值评分。 | [事前协议](pixel_protocol.md) · [渲染与物理读出](oscillator_pixels.py) · [训练实现](pixel_jepa.py) · [全部权重](results/pixel_models.npz) |
| 辅助实验 · 两个独立信号 | 另生成无噪声振子位置和独立的随机缓变信号，比较五个初值下的一帧与三帧训练。此处的缓变量与主实验中由同一振子状态计算的能量含义不同。 | [辅助实验协议](protocol.md) · [各初值结果](results/controlled_runs.csv) · [计算代码](controlled.py) |

## 在仓库根目录运行

**振子图像实验。** 以下命令依次从归档的初始和最终权重重做全部物理读出与换头评分、从像素重新训练 16 个模型、评估新训练得到的权重。协议固定了动力学参数，训练／校准／测试轨迹种子，四个训练种子，每个种子的批次顺序和 1,000 步更新。一个模型看到的训练数据只包含图像。评估脚本生成独立的校准及测试集，表中的 H=0 表示同一宽度与种子的共同初始编码。[评估实现](pixel_evaluation.py) · [像素真值检查](results/pixel_oracle.json)

```sh
python -m capacity.pixel_evaluation --output local_inputs/pixel-readouts
python -m capacity.pixel_jepa --device cpu --output local_inputs/pixel-rebuild
python -m capacity.pixel_evaluation --models local_inputs/pixel-rebuild/pixel_models.npz --output local_inputs/pixel-rebuild
```

归档训练使用 PyTorch 2.12.0+cu130 和 RTX 5070 Ti Laptop GPU。在干净目录用相同硬件重新训练全部 16 个模型，归档中的 167 项数组（包括权重与校验记录）逐元素相同，重新生成的读出、换头和三倍角评分表也一致。另用独立 NumPy 实现从权重直接前向计算，所有最终模型的相位与能量 R²、两种头的 MSE 的绝对差均小于 4×10⁻⁹。用归档权重在 CPU 上评分，可以直接核对表中数字。本机也按上面的 CPU 命令独立重训了全部模型，同样只有一维的种子 11 和 53 发生能量到有符号相位的翻转。测试中，一维四对只有种子 11、53 发生从能量占优到相位占优的翻转，二维则是同种子内读出变化小、不同种子间物理读出分化。[原始读出与诊断](results/pixel_probes.csv) · [全部配对差](results/pixel_pairs.csv)

三个标量编码器的响应图提出了三倍角假设。锁定检验后，使用另一批独立轨迹，从已知物理量拟合网络输出，并对八个标量模型统一评分。对图中提出的三个模型，加入 (x+iv)³ 的实部与虚部使留出 R² 增加 0.891–0.928，其余五个的增量绝对值都小于 0.0004。可运行 `python -m capacity.pixel_symmetry --output local_inputs/pixel-readouts` 在 CPU 核验。这是针对 60° 旋转的探索性诊断。[事后检验协议](pixel_symmetry_protocol.md) · [计算代码](pixel_symmetry.py) · [逐模型结果](results/pixel_symmetry.csv)

**早期实验。** 下列命令在项目的 Python 3.13 环境中运行，依次重新选择振子编码、从已保存的 Reacher 编码重算图像读出、从随附的 64×64 图像重新训练四个条件和三个种子。显式指定的输出路径用于保存个人复算结果。

```sh
python -m capacity.phase_energy --output local_inputs/rebuild-oscillator
python -m capacity.visual --probe-only
python -m capacity.visual --device cpu --output local_inputs/rebuild-visual
```

额外复算两独立信号实验可运行 `python -m capacity.controlled --output local_inputs/rebuild-controlled`。如需从官方 224×224 录像开始，可按基线说明安装读档依赖，再运行 `python -m capacity.frames`。图像训练使用的模型、损失、配对初值和批次规则均列在协议中。[数据重建说明](../baseline/README.md) · [训练与读出协议](protocol.md) · [小型 JEPA 实现](visual.py)

Reacher 图像实验使用 PyTorch 2.12.0+cu130 和 RTX 5070 Ti Laptop GPU，读出在 CPU 完成。一次独立复核从空的录像缓存开始，重新下载数据并生成 64×64 图像，随后按相同软硬件配置重新训练全部 12 个模型。两份 CSV 和初始／最终编码包均与本版逐字节相同。图像输入包的 SHA-256 为 `47bf5f49b3b8106354b1d2839156b4647c5f8bbb95c23f1df1b82d1acbdb4b92`。[训练图像及动作](data/reacher64.npz) · [保存的初始与最终单帧编码](results/visual_encodings.npz)
