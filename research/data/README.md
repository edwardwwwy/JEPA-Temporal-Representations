# Reacher 真值、动作与逐帧视觉编码

`reacher_transfer.npz` 记录作者公开的连续轨迹 41–168，共 128 条。另存的独立确认集 `reacher_confirmation.npz` 是随后 169–200 的 32 条完整轨迹，包含同名字段，并额外保留最后 ViT 块的 `residual`。每条从原始控制步 0 到 200，每隔五步保留一帧，共 41 帧。轨迹划分按完整编号进行，数据导出不按动作、状态或模型表现筛选。虽然这些轨迹与本项目此前已评分的轨迹分开，公开检查点可能在预训练时见过它们。[作者数据的固定修订](https://huggingface.co/datasets/quentinll/lewm-reacher/tree/e70a080d0d04c6072123c9ebd343acf7fff28dbf) · [Reacher 权重的固定修订](https://huggingface.co/quentinll/lewm-reacher/tree/62adae4b71dc474ddf8f794c476ebfe737a743ca)

| 字段 | 形状 | 含义 |
|---|---|---|
| `episode_id`, `frame_step` | (128,), (41,) | 原始轨迹编号、各图像的原始控制步 |
| `z` | (128,41,192) | 用冻结官方 ViT 与官方 projector 从每张原始 224×224 RGB 图得到的单帧向量，FP32 |
| `action` | (128,40,5,2) | 相邻两帧间的五组原始双电机动作，按时间排序，尚未标准化 |
| `qpos`, `qvel` | 各 (128,41,2) | 与图像同时刻的肩、腕关节角（rad）和角速度（rad/s） |

相邻图像间隔 0.2 秒。程序逐条检查原始 `ep_idx`、`step_idx`、`ep_len`，并用单独的 `observation` 列核对每一帧的角度和角速度。原始动作不含最终一步的缺失标记。示例文件 `reacher_example.npz` 保存事先指定的轨迹 137、控制步 90、95、100、105 的四张原始 RGB，并附 `episode_id` 与 `frame_step`。[数据字段与采样步长来源](../../stage1/data/SOURCES.md)

在仓库根目录运行下列命令可重建所有文件。命令会同时重建 41–168 的主资产和 169–200 的确认集。若仅需重建确认集，可加 `--only-confirmation`。默认把官方压缩归档的固定 512 MiB 前缀缓存到 `local_inputs/reacher-transfer/`，解压期间约需另 2.2 GB 临时磁盘空间。权重获取与图像标准化沿用项目第一阶段。CPU 复算可改用 `--device cpu`；不同硬件、底层库或数值内核可能改变嵌入的浮点末位。[原图、真值和嵌入的重建代码](../reacher_data.py)

```sh
python -m pip install -r stage1/requirements.txt
python -m pip install h5py==3.15.1 hdf5plugin==7.1.0 zstandard==0.24.0
python -m research.reacher_data --device cuda
```

| 归档 | 本次构建的 SHA-256 |
|---|---|
| 官方压缩归档前 512 MiB | `60baf113b435f2ca171839760b1f29bdc0a4f5727caaa971a36362bf1e64af5b` |
| `reacher_transfer.npz` | `3209ae0eea8adfa13c85c859056e7f023b8ddbe09afe40b3254d440f91b71aa3` |
| `reacher_last_block.npz` | `963f937f5ace6e4c2c10bd6b4768464beb407f9c54e905315a4894aa55ae514f` |
| `reacher_confirmation.npz` | `ecf2b957fa673a0cad051a9146f5ae8efc633ca197734ff839560a8ea7ee057b` |
| `reacher_example.npz` | `c86fe193cbf72378e181776fab85ff4877467e0b69250c7b1cb887daa9d2f0fc` |

随附的 `reacher_last_block.npz` 具有与主资产相同的轨迹号、步号。其 `residual` 为 ViT 最后一块 attention 残差相加之后、最后 MLP 的 layer norm 之前的 CLS，形状 (128,41,192)，FP32。确认集中的 `residual` 以相同方式构造。若需官方 projector 输入的 ViT CLS，可在完整重建时加 `--cls-output local_inputs/reacher-transfer/reacher_cls.npz`。回放全部 5,248 帧，直接用这一残差运行原版最后 MLP、残差相加、输出层归一化和 projector，与完整编码器得到的 `z` 最大绝对差为 9.54×10⁻⁶。GPU 对照旧轨迹 9 的 41 个已归档 CPU 编码，最大绝对差为 3.81×10⁻⁶；独立取出示例四帧重新推理，与轨迹 137 的对应嵌入相差至多 1.67×10⁻⁶。
