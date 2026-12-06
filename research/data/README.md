# Reacher 真值、动作与逐帧视觉编码

下文的节号沿用[完整实验记录](../../LeWorldModel_experiment_log.html)。最终主笔记的[第 4 至 6 章](../../LeWorldModel_lab.html#section-4)使用这些数据。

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

## 共享当前画面与控制的两条运动

第 10 节复用确认集的 32 条实录指令，重新模拟了 64 对运动。`reacher_motion_pairs.npz` 的 `z` 为 (64,2,4,192)，`qpos` 和 `qvel` 为 (64,2,4,2)，时间顺序为 −0.4、−0.2、0、+0.2 秒，分支顺序为初始肩速减 2、加 2 rad/s。`controls` 为两支共用的 (64,3,5,2) 原始动作，`example_rgb` 保存第一对的全部八张相机图。`attempt_*` 字段保留全部求解尝试。当前两个关节位置相同，当前速度因支而异。未干预的模拟器回放相对这批原录像的最大关节角和角速度误差分别小于 9×10⁻¹⁶ rad、1.2×10⁻¹⁵ rad/s，平均 RGB 绝对误差 0.0601/255。两条干预轨迹相遇时的最大姿态校正是 3.91×10⁻¹⁴ rad。128 个干预初态中有 5 个腕角略超名义软限位 ±160°，64 个实录初态中有 3 个。全部保留。[配对与采样约定](../reacher_motion_protocol.md) · [实现](../reacher_motion_pairs.py)

仓库随附的配对归档 SHA-256 为 `651c24f90d613753f91aef3c0e60f9585dc8c7f7ad79a71b0e118772cdb5082e`。直接评分只需主 Notebook 环境与冻结的官方权重。若要从官方轨迹重新生成图像和编码，在项目根目录先安装上文的 HDF5 依赖，再执行：

```sh
python -m pip install scipy==1.17.1 mujoco==3.3.7
python -m pip install --no-deps dm-control==1.0.34
python -m research.reacher_motion_pairs --output local_inputs/reacher-motion-rebuild/pairs.npz
python -m research.reacher_motion_score --data local_inputs/reacher-motion-rebuild/pairs.npz --output local_inputs/reacher-motion-rebuild
```

## 从同一个姿态继续五步

`reacher_motion_paths.npz` 沿用第 10 节全部 64 对。时间轴按原动作步 −10、−5、0、5、10、15、20、25 排列，对应 −0.4 至 +1.0 秒。`z` 为 (64,2,8,192)，`qpos`、`qvel` 和 `fingertip_xy` 均为 (64,2,8,2)，依次使用 rad、rad/s 和米。`controls` 为 (64,7,5,2)，同一对共用七块未标准化的双电机动作。`example_rgb` 保存来源 169、原步 65 的两支完整画面。全部 512 个未干预的事实回放帧相对作者录像的最大角度、角速度误差分别小于 1.34×10⁻¹⁵ rad、2.67×10⁻¹⁵ rad/s，平均 RGB 绝对误差为 0.0601/255。重叠四帧在同机重编码，最大绝对差为零。

`reacher_pose_offsets.npz` 只用于事后静态对照。`gap_z` 为 (64,2,2,192)，中间两个轴依次为早/晚姿态中点、早/晚关节角差。`center_q` 与 `offset_q` 保存用于渲染的角度，`example_fixed_early_rgb` 保留首例在早晚两个中点上施加同一早期角差的两对图。`rgb_early_offset_moments` 的三列为每个窗口两幅有符号像素差图的内积、早期平方和、晚期平方和。沿用第 10 节的权重、相机与仿真依赖。研究分支默认读取这些归档；要从官方轨迹前缀和已归档的第 10 节起点重建，可运行：

```sh
python -m research.reacher_motion_paths --output local_inputs/trajectory-review/paths.npz
python -m research.reacher_motion_rollout --data local_inputs/trajectory-review/paths.npz --output local_inputs/trajectory-review
python -m research.reacher_pose_offsets --paths local_inputs/trajectory-review/paths.npz --output local_inputs/trajectory-review/offsets.npz
```

自由递推按官方 PyPI 0.1.1 包中 Reacher 的三槽窗口逐次推进。评分脚本还将第一对的原始 RGB 和动作直接交给官方 `model.rollout` 比较全部五步。多步预测只使用每对最初的三帧，逐步补观测条件在每一步仅看到目标之前的新图。[官方包](https://pypi.org/project/stable-worldmodel/0.1.1/) · [评分代码](../reacher_motion_rollout.py) · [预定比较与事后检查](../reacher_rollout_protocol.md)

| 第 11 节归档 | 本机重建 SHA-256 |
|---|---|
| `reacher_motion_paths.npz` | `b1b19189e96d92e53383c0e4d6e3ea893e2df92b31ae9a262344e39c5db139cc` |
| `reacher_pose_offsets.npz` | `9983c50a2a911ba067bea9fc55e2085bd2bc8fd463e2159bee9b0aea8da369e7` |
