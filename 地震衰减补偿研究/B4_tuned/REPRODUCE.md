# 复现实验

沿用 B4_loss 环境与数据生成器。输入 5 dB，Q=50，断层两侧共 48 道，每道 1200 点，末轮固定为第 30 轮。每张剖面从头无监督拟合，模型结构和初始权重按种子配对。W 后的数值为带外系数乘 100，S 额外取消 L1 和逐道 L2。B4 为原权重 4，noOOB 为 0。E 表示对盘到时附近的归一化残差，包含噪声与波形恢复误差，不等同于跨断层传播量。

使用 Python 3.12、PyTorch 2.6.0 及 requirements.txt。已有结果会被跳过。独立重训时在空目录复制 scripts、config.json、runs.csv 和 requirements.txt。末两条命令可在已有结果上重放。筛选阶段的 B4 与 noOOB 复用 B4_loss 结果。

~~~powershell
$py='D:\pcdl6\env\Scripts\python.exe'
foreach($seed in 61001,61002,61003){ & $py scripts/fit.py $seed 60 B4 noOOB W25 W50 W100 W200 }
foreach($seed in 61011,61012,61013){ & $py scripts/fit.py $seed '60,30' B4 W100 S100 }
& $py scripts/eval.py --verify
& $py scripts/table.py
~~~

结果表中 amp 为峰值相对误差，quiet 为距各事件真到时 60 ms 以外的 RMS，OOB 为归一化数据的带外原始能量。末三列依次为 E、quiet、OOB 与原版均值之比。
