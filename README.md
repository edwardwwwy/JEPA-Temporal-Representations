# JEPA 的表征容量与历史记忆

**V2.0 研究进行中。** 让预测器多看两帧，能否让每一帧的视觉编码少存一些信息，仍然预测好机械臂接下来的运动？研究从 LeWorldModel（LeWM）的官方模型起步，经过可以手算的双振子实验，在第 9 节回到官方视觉编码器与 Reacher 的原始图像、动作及关节真值。[直接读第 9 节](LeWorldModel_lab.html#section-9) · [主 Jupyter Notebook](LeWorldModel_lab.ipynb) · [离线阅读版](LeWorldModel_lab.html) · [V1.0 申请展示版与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

## 在真实视觉编码上比较三帧窄编码与一帧宽编码

Reacher 图像由 DeepMind Control 模拟器录制，官方视觉编码器用 192 个实数表示一帧。先冻结它，只在拟合轨迹上用 PCA 得到按方差排序的主轴。每张图保留前 16 个主轴看三帧，或保留前 48 个主轴看一帧；两组的预测头总共都收到 48 个视觉实数以及相同的动作。这里约束的是进入预测头的坐标数，ViT 仍处理原始 224×224 图像。128 条完整录制轨迹按 64 条拟合、32 条验证、32 条测试划分。研究各节此前未用过这批轨迹，官方预训练可能包含其中的记录。[预先写定的对照](research/reacher_protocol.md) · [数据来源、样本编号及重建说明](research/data/README.md)

| 测试目标 | 三帧 × 16 维 | 一帧 × 48 维 | 只有动作 |
|---|---:|---:|---:|
| 下一帧的原始 192 维官方编码，MSE | 0.8341 | **0.5663** | 1.0013 |
| 下一时刻的肩腕关节速度，按拟合集方差归一的 MSE | 0.06666 | 0.06714 | 0.06668 |

第一行的两组视觉输入在 32 条测试轨迹上均是宽单帧的误差更低。第二行则很难分出哪组保留了更多运动信息：只用电机动作，误差也几乎相同。这个速度任务没有建立明确的单帧宽度差距，无法据此判断历史补回了多少速度信息。两个端点均用按条件重新拟合的线性预测头评分。[逐轨迹比较与区间](research/results/reacher_capacity_contrasts.csv) · [含肩腕分项的完整结果](research/results/reacher_capacity_summary.csv)

换回官方三帧预测器，也可以直接问它会不会用过去的画面。保持全部 192 维编码和动作，将三个槽从重复当前帧改为三张真实观测，预测误差从 **0.00954 降至 0.00662**，从预测向量读出的下一肩腕角平均误差从 **1.61° 降至 1.48°**。压缩至每帧 16 维后，三张真实观测的角误差为 34.96°，仍高于 48 维重复当前帧的 8.21°。PCA 压缩再映回原空间、重复当前帧都可能偏离官方预测器的训练分布。以上测试均冻结视觉编码器，只检验已有表征能支持哪些预测。[官方预测器的测试结果](research/results/reacher_native_summary.json)

## 训练时给三帧，能让一张图更准确地表达姿态吗？

为给模型重选信息的机会，我们在固定 16 维瓶颈下，实际微调官方 ViT 最后一块 MLP 的 295,872 个参数。三组配对共享各自的起始权重、训练批次、动作和优化步数。单帧组在预测器的三个槽重复当前编码，三帧组给真实历史；训练均只使用未来图像编码。完成后丢开预测器，在另留的 32 条轨迹（169–200）上，从一张图线性读出当前肩腕角。[训练前协议](research/reacher_adapt_protocol.md) · [真实骨干微调实现](research/reacher_adapt.py)

单帧姿态的平均角误差，初始为 **42.501°**，一帧训练后为 **40.659°**，三帧训练后为 **40.622°**。三帧减一帧的差为 **−0.037°**，整条测试轨迹重采样的 95% 区间为 **[−0.0771°, +0.00095°]**；32 条中 17 条倾向三帧。两种训练相对初始编码都使肩角误差下降约 5.3°，腕角误差上升约 1.6°。这些共同变化说明单帧可读的物理内容可以因微调而改变，单凭两组之间很小的差距，尚难判断历史对这一变化的贡献。本阶段评估了物理读出和短时预测，规划或控制收益仍待检验。[逐模型结果](research/results/reacher_adapt_summary.csv) · [配对差及区间](research/results/reacher_adapt_comparisons.csv)

## 研究怎样走到这一步

- **第 1–5 节**从官方 LeWM 权重出发，复现一个小规模结果，观察机械臂多轨迹预测；随后改变小型视觉模型训练时可用的历史，在单帧编码中检查位置、相位与能量。这部分构成单独保存的 V1.0。[冻结版 Notebook](https://github.com/edwardwwwy/lewm-history-representation/blob/v1.0.0/LeWorldModel_lab.ipynb)
- **第 6 节**让两个振子竞争一个编码。已知的位置和可以借异频分辨两侧运动；从像素自学的一维网络在八个配对中有六次因历史缩小了与二维单帧的物理预测差距。[第 6 节](LeWorldModel_lab.html#section-6) · [逐初始化结果](research/results/two_compensation.csv)
- **第 7 节**比较预测自身与预测完整物理状态的目标，发现两者能给同一对编码相反的排序。用物理监督改变左右目标权重的实验仅用于验证这种取舍。[第 7 节](LeWorldModel_lab.html#section-7) · [训练目标干预](research/target_protocol.md)
- **第 8 节**回到无标签训练，将旋转方向固定或逐步随机化。固定转向时，在一帧训练的一维编码上单独扩大读出窗口，平均收益为 0.011；换成四帧训练的一维编码，同样的历史带来 0.207 的收益。随机转向时两者都约为 0.0002。[第 8 节](LeWorldModel_lab.html#section-8) · [旧目标与新目标的交叉比较](research/results/turn_comparisons.csv)

## 亲自复算

在研究分支仓库根目录使用 Python 3.13。打开离线 HTML 即可阅读全部已执行结果；Notebook 可从第一格开始运行，涉及官方模型的部分使用固定检查点。[模型及代码来源](stage1/README.md) · [V1.0 实验与安装说明](capacity/README.md)

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

第 9 节的下列两条命令分别重算冻结编码的线性读出和原版预测器评估。仓库已包含带有帧步号、实测动作和物理真值的逐帧嵌入，额外产物写入 `local_inputs/`。[原图重建与归档校验值](research/data/README.md)

```sh
python -m research.reacher_capacity --output local_inputs/reacher-review
python -m research.reacher_native --output local_inputs/reacher-review
```

第 9 节的末块微调也可直接用已归档的六组参数重评分。以下命令分别用归档权重评分、重新训练到独立目录、对新权重评分。[适配权重](research/results/reacher_adapt_weights.npz) · [确认集评分实现](research/reacher_adapt_eval.py)

```sh
python -m research.reacher_adapt_eval --output local_inputs/reacher-adapt-review
python -m research.reacher_adapt --output local_inputs/reacher-adapt/weights.npz
python -m research.reacher_adapt_eval --weights local_inputs/reacher-adapt/weights.npz --output local_inputs/reacher-adapt
```

从上游 224×224 RGB 和官方权重独立重建第 9 节资产时，依次运行：

```sh
python -m pip install h5py==3.15.1 hdf5plugin==7.1.0 zstandard==0.24.0
python -m research.reacher_data --output local_inputs/reacher-rebuild/reacher_transfer.npz --residual-output local_inputs/reacher-rebuild/reacher_last_block.npz --confirmation-output local_inputs/reacher-rebuild/reacher_confirmation.npz
```

第 6–8 节可从零生成模拟轨迹，用归档权重直接重评分。若要重训，第 7、8 节分别使用后两组命令，输出会单独保存。

```sh
python -m research.two_evaluation --output local_inputs/two-review
python -m research.target_geometry
python -m research.target_witness --output local_inputs/target-review
python -m research.target_evaluation --output local_inputs/target-review
python -m research.turn_reference
python -m research.turn_evaluation --output local_inputs/turn-review

python -m research.target_training --output local_inputs/target-rebuild
python -m research.target_evaluation --models local_inputs/target-rebuild/target_models.npz --output local_inputs/target-rebuild
python -m research.turn_training --output local_inputs/turn-rebuild
python -m research.turn_evaluation --random local_inputs/turn-rebuild/turn_models.npz --output local_inputs/turn-rebuild
```

## 恢复展示版

V1.0 的标签、源码和含官方模型资产的恢复包独立保存。可用下列命令在仓库旁打开这一冻结版本。[V1.0 发布与恢复](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

```sh
git fetch origin tag v1.0.0
git worktree add --detach ../lewm-v1.0 v1.0.0
```
