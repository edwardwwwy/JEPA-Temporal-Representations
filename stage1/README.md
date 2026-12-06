# 在 CPU 上运行 LeWM

用 Python 3.13 在仓库根目录安装依赖并运行。新机器首次加载时会获取 72 MB 官方权重和约 300 KB 的固定版本模型定义。已有的 `local_inputs/reacher/weights.pt` 会优先使用。随附片段可直接读取。[权重、片段与校验记录](data/SOURCES.md)

```sh
python -m pip install -r stage1/requirements.txt
python -B stage1/lewm_inference.py
python -B stage1/lewm_training.py
```

**推理。** `load_clip()` 返回原始 RGB、动作、关节量和帧号。`load_model()` 在 CPU 上载入官方完整模型并切换到推理模式。`predict_next(model, clip, start=0)` 读取从 `start` 起的三帧、三组动作，另外编码第四张真实图来评分。它返回三帧编码 `context_z`（3×192）、预测 `prediction` 与真实编码 `target`（各 192）、平均平方误差 `mse`、目标在片段中的索引 `target_frame` 与原始控制步 `target_source_step`。本片段允许的起点是 0 至 29。[推理代码](lewm_inference.py)

**单次更新。** `one_update_check()` 在独立的内存模型上使用另外 8 条轨迹。每条读入四帧，前三个位置分别预测下一帧，24 个预测一起计算 MSE。再加入全部四帧的 SIGReg，用 AdamW 更新一次。输出包括两种损失、两组梯度范数，以及视觉 patch 投影权重与预测器位置编码的参数变化范数。该调用只更新临时模型。结果用于确认数据、损失和梯度路径能够连通。[单次训练代码](lewm_training.py)

若需单独核对发布实现和作者训练仓库中的实现，在同一环境执行 `python -B stage1/verify_reference.py`。这会下载已固定提交并校验 SHA 的作者源码，对照同一条原始轨迹的 30 次单步预测。
