# 文件与复算

[训练设计](PLAN.md) · [指标表](TABLES.md) · [逐轮检查点](scores.csv) · [频段误差](bands.csv)

本目录运行环境为 Windows、Python 3.12、PyTorch 2.6.0+cu124、RTX 4060 Laptop 8 GB。需在项目根目录运行，使用 requirements.txt 指定的依赖和支持 CUDA 的 PyTorch。原始工作区和压缩包均包含 out 目录。long.py 自动从五组各自最近的状态继续，全部达到 180 轮时不会重训。如需独立重训，另建空目录，仅复制 scripts、runs.csv、config.json、requirements.txt 和 MAT 文件。runs.csv 仅供旧版公共函数导入，不是本轮运行计划。并行运行期间不要重复启动 long.py。

~~~powershell
$py='D:\pcdl6\env\Scripts\python.exe'
& $py -u scripts/long.py
& $py scripts/verify.py 180
$env:OPENBLAS_NUM_THREADS='2'
& $py scripts/report.py
& $py scripts/bands.py
~~~

- data.npz 中 x、y 是未衰减真值、含噪观测，L 是正演矩阵，p、c 是倾角和相干性，tw 为时间权重。输入哈希、初始化、频带及各块索引见 setup.json。
- out 下 B4new 为带外权重 1，B4 为权重 4。带轮数的 pt 是纯模型权重，npy 是拼接后的波形，json 是即时指标。无轮数的 pt 为断点续训状态。train.log 每轮输出模型、轮次、平均训练目标、秒数和进程历史显存分配峰值 MiB。不同损失权重下不能直接用训练目标排名。
- scores.csv 含每个保存轮次的指标，amp 为逐道 RMS 向量之差的范数除以参考 RMS 向量范数。gain 为整幅范数比。band 为未加窗 45–65 Hz 复谱相对误差。seam 与 interior 分别为每个拼接点左右各两道及其余区域的 SNR，地质分布不同，不能据此单独判断拼接影响。
- verified_180.json 记录重载预测相对误差和另一分块方案。第二次推理将内部分界线从 80、160、… 改到 40、120、…，两端核心各 40 道，其余仍为 80 道。shift_difference 为两次预测之差的范数与原预测范数之比。
- bands.csv 与 spectrum.png 为额外 Hann 窗诊断，与主表不加窗的 band 不直接比较。频段左闭右开，err 是频段内复谱相对误差，level 为输出与真值的频段范数比，misfit 为频段残差平方范数除以全频参考平方范数。100_501 包含 Nyquist 点。
