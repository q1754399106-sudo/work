# T8.1 Marmousi2 验证

按顺序运行 train.py、benchmark.py、plot.py。使用 D:\pcdl6\env\Scripts\python.exe。依赖同项目的 T6、T7、T8、T8_1 原权重以及 M6_PhysicsCoupled/data 下的速度模型。训练只更新本目录的两个消融权重。

采用 T6 反射系数与 30 Hz Ricker 子波合成数据，从第 330 道起分为 12 个相邻的 256×48 窗口，2 ms 采样，衰减从窗口起点累计。未用 Marmousi2 训练。每个窗口加噪 15 dB，白噪声和 AR(1) 系数 0.85 的彩色噪声使用相同随机创新。单次训练，窗口不是独立地质模型。

constant 使用 Q=50。known 使用 70 线性降到 30 的真实 Q 正演与反演矩阵。mismatch 反演矩阵改为 Q=50。所有网络的频带先验均使用标量 50。scores.csv 为逐窗 SNR，summary.csv 为各窗 SNR 的算术平均，单位 dB。phys6 和 phys30 是固定步数的 Landweber 迭代，tuned 是同条件微调 T8，no_shrink 关闭阶段末频谱收缩，no_band_q 只关闭 Haar 门控 Q 项，full 是原 T8.1。两个消融均从 T8 初始化，各重新训练 150 步。example.npz 为 mismatch 彩色噪声窗口 5 的归一化数据。
