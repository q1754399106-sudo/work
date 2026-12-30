# 自适应反射系数协方差试验

在本目录使用原有环境依次运行 run.py、sweep.py、analyze.py、check.py、plot.py。复用相邻 CR_v1、A81_QBias、A7_v1、Section_v1。依赖 NumPy、SciPy、Matplotlib、PyTorch CUDA 双精度。输出覆盖同名文件。

AutoFull 用观测边际高斯似然同时拟合 log Q、l、f，协方差为 (1-f)((1-l)I+l Lag)+f Full。权重限定在 0 到 1，Q 为 20 到 150。AutoLag 固定 f 为零。固定 Lag、Full 的 Q 复用 CR_v1 的 30 Hz 结果，重新补偿核验。Known 仅作真实 Q 对照。所有恢复使用相同 30 Hz 子波和 30 步正则化共轭梯度。反演不使用真实波形。results.csv 的 I、Lag、Full 列是各先验权重。deep 为 0.7 s 起的 SNR。paired.csv 为 AutoFull 减所列模型，按剖面配对重采样 20000 次，改善计数阈值 0.001。

Marmousi2 权重完全回到 I，Q=48.822，SNR=14.132 dB。十次新噪声均选 I。sweep.csv 固定该剖面的反射结构和原噪声方向，改变 Q，按 15 dB 缩放噪声。50 的结果已与原观测核对，属于重复对照。标准剖面只代表两种地质结构，重复噪声不提供独立地质样本。独立 30 张与完整先验共享模拟器，已在以前试验中使用。AutoFull 相对 I 平均提高 1.198 dB，相对 Full 降低 0.221 dB。未训练新网络。

W1 优化出现一次线搜索异常。check.csv 检查每个自适应解将 Q 上下移动千分之一、权重向各可用基向量移动千分之一后的最大似然目标下降量，均小于 1e-12，不代表全局最优。analyze.py 从保存的波形重算全部 SNR。图中 Marmousi2 扫描的独立与自适应曲线重叠。
