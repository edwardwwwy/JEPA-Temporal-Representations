# 从时间与动力学看表征学习

**JEPA 与 LeWorldModel 的表征容量与历史记忆 · V2.0 最终研究版**

LeWorldModel 的编码器一次只看一张图，预测器却能回看过去。如果未来可以靠过去几帧来预测，当前帧还值得用有限的坐标记住什么？这个问题把我从机械臂录像带到了能手算的振子，又带回实际的视觉世界模型。

**阅读主线**　[离线阅读版](LeWorldModel_lab.html) · [主 Jupyter Notebook](LeWorldModel_lab.ipynb) · [下载 V2.0 阅读版与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v2.0.0)

## 笔记里的三个转折

1. **拿走过去，能看到什么？** 从官方权重推理和论文中的位置读出开始。机械臂的冻结预测器对真实历史有反应，但潜空间误差的改善没有稳定转化为腕角的改善。这让我把问题从预测器的输入转到编码器的训练过程。[模型与消融](LeWorldModel_lab.html#section-1)
2. **让网络自己选，一个数会存什么？** 在受控振子里，两帧位置有助于判断转向，因而会改变位置与能量的预测误差排序。像素网络有时学到了这种取舍，有些初始化却学出了三倍角。两个振子还表明，容易预测自身的编码，未必能最好地预测完整物理状态。[单振子](LeWorldModel_lab.html#section-2) · [容量、目标与可预测性](LeWorldModel_lab.html#section-3)
3. **这一直觉能带回机械臂吗？** 三帧窄编码没能追平宽单帧，配对微调也没有显示训练历史带来清楚的额外姿态读出收益。把相机画面与动作严格对齐后，才看见微小运动差别怎样沿五步预测传递：模型能跟随两支之间的区别，同时在它们共同的去向上走偏。[视觉编码对照](LeWorldModel_lab.html#section-4) · [同姿态的两种未来](LeWorldModel_lab.html#section-5) · [一秒内的潜空间动力学](LeWorldModel_lab.html#section-6)

## 亲自运行

在包含主 Notebook 的仓库根目录使用 Python 3.13。下面的命令安装 CPU 环境并打开笔记；选用安装了这些依赖的内核，按顺序运行。主线使用随附的模拟轨迹、小模型权重及视觉编码。官方 Reacher 权重与模型定义可在首次加载时下载，也可使用 V2.0 恢复包中的校验副本。[模型来源与环境](stage1/README.md)

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_lab.ipynb
```

## 完整记录与版本

整理前的 11 节实验笔记按原顺序保存，包含训练目标的实现、逐初始化对照、置信区间、静态相机实验与全部图表。两本 Notebook 都从仓库根目录运行。[完整记录 HTML](LeWorldModel_experiment_log.html) · [完整记录 Notebook](LeWorldModel_experiment_log.ipynb) · [从归档评分、从头重训与原图重建](research/reproduce.md)

V2.0 的 Git 标签是 `v2.0.0`，V1.0 申请展示版的标签是 `v1.0.0`。两个版本都有独立的恢复包。要单独取得本版的源码，可执行下列命令；若使用下载的恢复包，按包内说明恢复源码、官方权重与模型定义。[V2.0 发布](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v2.0.0) · [V1.0 原发布与恢复包](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0)

```sh
git clone --branch v2.0.0 https://github.com/edwardwwwy/lewm-history-representation.git lewm-v2
```
