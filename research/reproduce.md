# 完整记录的复算入口

从[中文研究探索 Notebook](../Notebook/CN_Exploration.ipynb)阅读六章研究主线，从[中文实验工作记录](../Notebook/CN_Log.ipynb)查看按时间顺序保留的十一节。[英文展示 Notebook](../Notebook/EN_Showcase.ipynb)选取其中五个问题。三本都放在 `Notebook/` 中。从仓库根目录执行 `python -m jupyterlab Notebook/EN_Showcase.ipynb` 可打开英文展示，下文的命令也从仓库根目录运行。默认路径会从原始片段、归档权重或逐帧编码重算相应的推理和评分。重训及重新渲染需要的时间和依赖另列在各实验说明中。

| 主笔记 | 完整记录 | 代码、数据与判断依据 |
|---|---|---|
| 1　模型与历史输入 | 1–2 | [官方推理与一次更新](../stage1/README.md)、[论文小规模复算与多轨迹基线](../baseline/README.md)、[冻结历史消融](../history/protocol.md)、[腕角](../dynamics/protocol.md)、[双动作分支](../branches/README.md) |
| 2　受限编码与像素网络 | 3–5 | [振子与视觉训练的复现命令](../capacity/README.md)、[逐种子图形及三倍角检验](../capacity/pixel_symmetry_protocol.md) |
| 3　多个物体、预测目标和随机性 | 6–8 | [双振子训练对照](protocol.md)、[物理目标干预](target_protocol.md)、[改变转向后的共同目标评分](turn_evaluation.py) |
| 4　预算与真实骨干微调 | 9 | [冻结宽度对照](reacher_protocol.md)、[末块微调与共同目标](reacher_adapt_protocol.md)、[实际录像、摘要和重建步骤](data/README.md) |
| 5–6　配对运动与五步预测 | 10–11 | [一步配对](reacher_motion_protocol.md)、[五步对照和事后检查](reacher_rollout_protocol.md)、[相机快照及原始数据还原](data/README.md) |

在已安装[主环境](../stage1/requirements.txt)的情况下，可以单独核查一组指标。以下输出均写入 `local_inputs/`，便于和仓库里的原始结果比较。

```sh
python -m research.two_evaluation --output local_inputs/two-review
python -m research.target_geometry
python -m research.target_witness --output local_inputs/target-review
python -m research.target_evaluation --output local_inputs/target-review
python -m research.turn_reference
python -m research.turn_evaluation --output local_inputs/turn-review
python -m research.reacher_capacity --output local_inputs/reacher-review
python -m research.reacher_native --output local_inputs/reacher-review
python -m research.reacher_adapt_eval --output local_inputs/reacher-adapt-review
python -m research.reacher_motion_score --output local_inputs/reacher-motion-review
python -m research.reacher_motion_rollout --output local_inputs/reacher-motion-review
```

若要重做双振子的目标干预、随机转向训练或官方视觉末块微调，模型可以另存后再评分。合成轨迹的随机种子、原模型检查点、数据划分与评估口径沿用各协议。

```sh
python -m research.target_training --output local_inputs/target-rebuild
python -m research.target_evaluation --models local_inputs/target-rebuild/target_models.npz --output local_inputs/target-rebuild
python -m research.turn_training --output local_inputs/turn-rebuild
python -m research.turn_evaluation --random local_inputs/turn-rebuild/turn_models.npz --output local_inputs/turn-rebuild
python -m research.reacher_adapt --output local_inputs/reacher-adapt/weights.npz
python -m research.reacher_adapt_eval --weights local_inputs/reacher-adapt/weights.npz --output local_inputs/reacher-adapt
```

新机器首次安装依赖需要软件包索引或本地安装包。恢复包包含运行主笔记和完整实验记录所用的模型与归档；如需从上游完整图像重新导出、模拟器积分和渲染，还须按数据说明取得原始数据及可选依赖。[原图复建和 SHA-256 核对](data/README.md)
