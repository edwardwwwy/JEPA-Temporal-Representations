# JEPA 的表征容量与历史记忆

**V2.0 探索笔记** · [打开离线阅读版](LeWorldModel_lab.html) · [打开主 Jupyter Notebook](LeWorldModel_lab.ipynb) · [V1.0 申请展示版与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

## 从这里读起

我从一个具体的预测开始：给 LeWorldModel 三张机械臂图和一串电机指令，它把下一张图预测成什么？冻结模型可以拿走过去的画面，却看不到训练过程中编码器怎样选择信息。我因此转向能写出运动方程的振子，再回到官方 Reacher 视觉模型，检验手算得到的直觉还能保留多少。

- **从原模型出发**。第 1–2 节包含官方权重推理、小规模论文结果复算和真实录像的历史消融。可以先看四张图，再顺着一格代码看预测器究竟收到了什么。[从第一节开始](LeWorldModel_lab.html#section-1)
- **只给一个数，编码器存什么？** 第 3–8 节从位置与能量的手算例子走到像素训练。不同的初值有时选了完全不同的物理量，两个振子还让预测目标和动力学的影响显现出来。[单振子](LeWorldModel_lab.html#section-3) · [双振子](LeWorldModel_lab.html#section-6)
- **带回真实视觉模型**。第 9 节比较三帧窄编码与一帧宽编码，再配对微调视觉骨干。真实历史改善部分预测，但没有追平宽单帧；额外训练历史对单帧姿态读出的影响也很小。[容量与历史](LeWorldModel_lab.html#section-9)
- **经过同一姿态，未来还会不同吗？** 第 10 节让两条模拟轨迹共享当前画面和全部动作。64 对轨迹里，过去画面让官方模型预测两支未来编码差的平方误差下降 86.7%（按 32 条来源轨迹重采样，95% 区间 83.8%–89.1%）。未来肩角平均仅差 1.05°。普通单支 MSE 改善中，区分两支贡献约 18%，预测共同中点贡献约 82%。这是特定配对上冻结模型对历史的利用。 [相机画面与配对评分](LeWorldModel_lab.html#section-10) · [事先写定的对照](research/reacher_motion_protocol.md)
- **同一物理差别怎样沿时间传播？** 第 11 节再跟踪五步。关节角的偏移几乎沿原方向，表达这一偏移的视觉编码方向却随着姿态改变。把完全相同的角度偏移移到另一姿态，输入像素的差图也会变化。冻结模型在 1 秒后仍能跟踪两支的差别，同时在它们共同的去向上积累误差。[五步轨迹与静态相机对照](LeWorldModel_lab.html#section-11) · [完整多步结果](research/results/reacher_motion_rollout.json)

## 亲自复算

在研究分支仓库根目录使用 Python 3.13。打开离线 HTML 即可阅读全部已执行结果；Notebook 可从第一格开始运行，涉及官方模型的部分使用固定检查点。[模型及代码来源](stage1/README.md) · [V1.0 实验与安装说明](capacity/README.md)

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

第 10–11 节可以直接用随附的配对、官方权重与以下命令重算，结果写到个人目录。从实录重新生成模拟轨迹的步骤见[数据说明](research/data/README.md)。

```sh
python -m research.reacher_motion_score --output local_inputs/reacher-motion-review
python -m research.reacher_motion_rollout --output local_inputs/reacher-motion-review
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
