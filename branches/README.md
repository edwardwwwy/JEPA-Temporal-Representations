# 同一起点的两种未来 · 复算入口

完整实验记录第 2 节把双动作实验作为冻结模型的检验。每个起点都有两张未来图，分别来自同一模拟器状态执行动作 A 和 B 后的画面。图像编码、完整动作、归一化统计和真实物理端点均随仓库提供。[冻结模型实验](../LeWorldModel_experiment_log.html#section-2) · [分支数据](data/)

## 从冻结编码重新运行

在项目根目录安装[主 Notebook 依赖](../stage1/requirements.txt)后执行：

```sh
python -m branches.evaluate reacher
python -m branches.evaluate tworoom
python -m branches.evaluate reacher_close
```

| 数据 | 逐起点（每份 128 行） | 逐轨迹（每份 32 行） | 汇总与配对区间 |
|---|---|---|---|
| Reacher，原动作 | [明细](results/reacher_windows.csv) | [轨迹](results/reacher_episodes.csv) | [汇总](results/reacher_summary.json) |
| TwoRoom，原动作 | [明细](results/tworoom_windows.csv) | [轨迹](results/tworoom_episodes.csv) | [汇总](results/tworoom_summary.json) |
| Reacher，动作差缩小为 ¼ | [明细](results/reacher_close_windows.csv) | [轨迹](results/reacher_close_episodes.csv) | [汇总](results/reacher_close_summary.json) |

`episode_id` 与 `current_step` 标识起点，`donor_id` 是提供原始备选动作的轨迹。每一行都保留两种未来。`center` 和 `contrast` 分别是中点和动作半差的编码预测误差，它们之和是 `total`。`regret_a/b` 是分别以 A、B 的未来图为目标时，所选动作的终点到目标端点的物理距离。Reacher 的 CSV 用米，Notebook 的动作选择结果转成毫米。TwoRoom 用球心像素。`delta_` 始终表示重复当前帧减真实历史。`target_contrast_energy` 是真实 A、B 编码差的平方均值除以四，可用于了解这对动作本身造成了多大的编码变化。[评分实现](evaluate.py)

## 从模拟器重建

在同一环境中安装[原始 HDF5 读档依赖](../baseline/README.md)。下列附加依赖只用于重建 Reacher，`dm-control` 提供已核验的 XML 与场景资产。

```sh
python -m pip install mujoco==3.3.7
python -m pip install --no-deps dm-control==1.0.34
python -m branches.reacher
python -m branches.reacher --closer
python -m branches.tworoom
```

- **Reacher** 恢复原记录的关节角、角速度与场景，用 MuJoCo 在同一相机下渲染两路结果。128 个原动作分支的指尖端点与实录最大差约 10⁻¹⁶ m，匹配录像的 512 张画面平均 RGB 差为 0.060/255。接近动作复用了同一批状态，记录中的 A 分支、历史编码均相同。[生成代码](reacher.py) · [原始数据与时间约定](../stage1/data/SOURCES.md) · [上游环境封装](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/dmcontrol/reacher.py)
- **TwoRoom** 复用公开轨迹中的固定布局，按原环境的移动、边界与墙门碰撞规则走五步。实录 A 分支的 128 个端点和数据集一致，目标图的 19,267,584 个色彩通道中有 500 个与录像相差一个色阶。原版环境交叉核验覆盖两种动作的 1,280 个中间位置、目标触达标记和 256 张端点图。B 中有 3 个起点在前四步进入了原任务目标半径，两路都保留五步物理后果。若环境中安装了 `stable-worldmodel==0.1.1` 及 TwoRoom 的运行依赖，可运行 `python -m branches.verify_tworoom` 再查一次。[生成代码](tworoom.py) · [独立复核](verify_tworoom.py) · [上游环境](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/two_room/env.py)
- **动作归一化**使用各自训练语料的统计。TwoRoom 按固定镜像的字节区间取得完整动作列（约 7.4 MB），与官方归档前缀重叠数据核对，校验列哈希，并在 910,809 个有效动作上计算样本标准差。两个环境分别严格载入对应的已发布权重。[TwoRoom 动作统计](tworoom_actions.py) · [TwoRoom 权重](https://huggingface.co/quentinll/lewm-tworooms/tree/77adaae0bc31deab21c93740d1f8bb947cd0bdec) · [原始轨迹](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4) · [动作镜像](https://huggingface.co/datasets/LeWAM/lewam-tworoom/tree/4b33ce2e480e13590e2dc43c3d09aee14ab0caeb)
