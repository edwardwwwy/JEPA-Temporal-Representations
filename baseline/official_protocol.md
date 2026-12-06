# TwoRoom 位置线性探针：计算前确定的方案

复算原论文附录 F.2 表 3 中的一个问题：仅看作者发布的 TwoRoom 视觉编码，二维小球位置能否被线性读出？原表 LeWM 的线性探针 MSE 为 0.008 ± 0.018，Pearson r 为 0.996。作者的公开主评估脚本 eval.py 执行闭环目标规划；论文和该脚本均未给出表 3 的探针样本索引、目标缩放、具体拟合器或两个相关系数的聚合方式。[论文表 3](https://arxiv.org/html/2603.19312v3#A6.T3) · [作者评估入口](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/eval.py#L44-L132)

在查看预测值前固定以下细节。

1. 使用固定修订的作者 TwoRoom 检查点及数据集。读取归档的前 80 条完整轨迹，按整条轨迹划分。0–63 用于拟合，64–79 用于测试。每条轨迹从首帧到末帧用 `np.linspace(0, length-1, 16, dtype=int)` 取 16 帧，两组分别有 1,024 和 256 帧。这个切分只约束本次探针拟合，图像可能参加过官方模型预训练。[权重](https://huggingface.co/quentinll/lewm-tworooms/tree/77adaae0bc31deab21c93740d1f8bb947cd0bdec) · [数据](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4)
2. 输入单张 RGB；以与作者一致的图像归一化、ViT 的 CLS token 和已训练投影层得到 192 维向量。冻结编码器，使用带截距的普通最小二乘从向量拟合 HDF5 中的 `pos_agent` 两个坐标，无选参。尺度对照统一猜测拟合集平均位置。
3. 报告所有测试帧两个原坐标的 MSE，并给出使用拟合集逐轴标准差（总体标准差，ddof=0）归一化后的 MSE。按轴计算测试集所有帧上的 Pearson r，再等权平均；同时保存两个轴的结果。按轨迹保留预测记录。论文未报告与本次完全相同的数据划分及单位，因而两组 MSE 的数值对应关系待定。
