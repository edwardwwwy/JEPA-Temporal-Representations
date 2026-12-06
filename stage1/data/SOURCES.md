# Reacher 片段与模型出处

两份片段取自 LeWorldModel 作者发布的 DeepMind Control Reacher 离线数据，保留原始截图及动作。数据卡和模型卡均标注 MIT。两份上游材料均由 `quentinll/lewm-reacher` 发布，在 Hugging Face 上分别使用独立的修订号。原论文作者为 Lucas Maes、Quentin Le Lidec、Damien Scieur、Yann LeCun 和 Randall Balestriero。此处随附作者代码仓库的 MIT 许可和版权声明。[上游许可原文](LeWorldModel-LICENSE.txt) · [作者数据集](https://huggingface.co/datasets/quentinll/lewm-reacher/tree/e70a080d0d04c6072123c9ebd343acf7fff28dbf) · [作者模型](https://huggingface.co/quentinll/lewm-reacher/tree/62adae4b71dc474ddf8f794c476ebfe737a743ca)

## 取了哪些帧

| 文件 | 轨迹编号，从 0 开始 | 每条轨迹的原始控制步 | 提供的字段 |
|---|---|---|---|
| `reacher_clip.npz` | 0 | 0、5、10，直到 160 | 33 张 RGB，32 组动作，肩腕关节角与角速度，原始控制步与轨迹号 |
| `reacher_train8.npz` | 1 至 8 | 0、5、10、15 | 每条 4 张 RGB、3 组动作，原始控制步与轨迹号 |

本次制作从数据修订 `e70a080d0d04c6072123c9ebd343acf7fff28dbf` 的 `reacher.tar.zst` 重新取得前 32 MiB，核对 SHA-256，再解压读取 `reacher.h5` 对应的分块。脚本核对了每一帧的 `step_idx`。RGB 是 H×W×3 的 224×224 原图，像素类型 uint8。原始动作类型是 float64。[取数脚本](../rebuild_data.py)

| 对象 | SHA-256 |
|---|---|
| 官方压缩归档前 32 MiB | `e00fef082701537a7f1cca66d3629a4aef801baf6ae65b8fb26142068fb4f5e3` |
| 生成的推理片段文件 | `51e58ac516cb501b2e930f0f37e26160a43041331b5ef10bf9d6a8cbb6d09a7d` |
| 生成的训练片段文件 | `6b3f2aabd4160356d120869dc3d8d7da358be68dfc6fd1861a6bf44a29a8c778` |

记片段第 `i` 帧的原始控制步为 `s`。`action[i]` 依次含原始行 `s, s+1, s+2, s+3, s+4` 的两个电机控制值，作用于该图像到下一张图像的时间段。按时间在前、电机在后的顺序展平得到 10 维。环境中单个动作重复执行两次，每个物理步 0.02 秒，故相邻片段帧间隔 0.2 秒。图像先除以 255，再逐 RGB 通道按 ImageNet 的均值 `[0.485,0.456,0.406]` 和标准差 `[0.229,0.224,0.225]` 标准化。[作者帧间隔配置](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/data/dmc.yaml) · [原图变换](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/utils.py#L5-L9) · [动作重复](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/dmcontrol/dmcontrol.py#L101-L110) · [物理步长](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/reacher.xml#L5)

## 动作归一化怎样得到

作者的函数删去含 NaN 的动作行，逐电机减均值、除以样本标准差。本次另外重新下载固定修订的 float32 动作镜像整列，SHA-256 为 `912e82536d67a04734c66966e5f042389ea826ea0e349b37b99dbaa88c0330c1`。共 10,000 条轨迹，每条的 201 行中取 200 行有效控制，用 float64 累积这 200 万行。重新计算的总体标准差和均值还与镜像发布的统计表核对。模型实际使用样本标准差，分母为 1,999,999。[作者归一化函数](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/utils.py#L22-L29) · [动作镜像固定修订](https://huggingface.co/datasets/JU9999/lewm_reacher_64px/tree/d8152761e83cb9b51cf169c84909b016d8c0cf5f) · [本次统计量](action_normalization.json)

原 HDF5 的前 1,000 行中有 996 个有效动作行和 4 个末行缺失值。996 个有效行转换为 float32 后与镜像逐元素相同，转换前后的最大绝对差为 2.98 × 10⁻⁸。其余原始 float64 行没有逐行复核。两维动作均值为 `[0.00003572766954, -0.00050562224318]`，样本标准差为 `[0.57741422505, 0.57718282363]`。

## 权重、前向与训练自检

官方模型修订 `62adae4b71dc474ddf8f794c476ebfe737a743ca` 的 `weights.pt` 大小是 72,290,849 字节，SHA-256 为 `eb70b1fd5409f8f81875d62f5ee5a20dd220a3128a477de66b5760f475f0f469`。代码采用该修订的架构配置，严格载入 303 个参数与缓冲张量。模型封装与动作预测器取自 `stable-worldmodel==0.1.1` 发布包，两个文件都在导入前核验内容 SHA。模型定义及权重首次取得后可以缓存在本机。[固定架构配置](https://huggingface.co/quentinll/lewm-reacher/blob/62adae4b71dc474ddf8f794c476ebfe737a743ca/config.json) · [发行包](https://pypi.org/project/stable-worldmodel/0.1.1/) · [软件包与模块校验值](../official_modules.py)

作为独立复核，另从作者训练仓库的固定提交载入原版 `JEPA`、`ARPredictor` 和 `SIGReg`，用同一权重重新计算轨迹 0 的 30 次单步预测。CPU FP32 上，两种实现预测的 192 个坐标之间最大绝对差约为 1.2 × 10⁻⁶，真实目标编码的最大差约为 2.0 × 10⁻⁶。在同一批输入和随机方向上也比较了两种 SIGReg 实现。单步训练自检采用通用训练配置的系数 0.09，检查点内没有记录此次原始训练所用的正则系数。[独立复核脚本](../verify_reference.py) · [作者训练目标](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/train.py#L16-L38) · [通用训练配置](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/lewm.yaml#L30-L41)

重新取数需要 HDF5、Blosc 与 Zstandard 解码支持。在仓库根目录运行以下命令，脚本将从固定公开来源重建两个片段和归一化统计。

```sh
python -m pip install h5py==3.15.1 hdf5plugin==7.1.0 zstandard==0.24.0
python -B stage1/rebuild_data.py
```
