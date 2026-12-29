# 实验复现

使用 Windows、Python 3.12、PyTorch 2.6.0+cu124 和 requirements.txt。实际在 CPU 上运行。当前目录 out 包含已完成的 54 个检查点、预测和日志摘要。原基准分别来自 T4_Axial/out 的 X1on、X3、ATS。未改写上轮目录。

~~~powershell
$py = 'D:\pcdl6\env\Scripts\python.exe'
foreach ($seed in 61001,61002,61003) { & $py scripts/fit.py $seed }
& $py scripts/check.py
& $py scripts/audit.py
& $py scripts/summary.py
~~~

训练默认跳过已有 JSON。若要从头复现实验，将 scripts、runs.csv、config.json 与 out 中的 X1on、X3、ATS 文件复制到新的空目录，保持相对路径。原训练使用三个后台 CPU 进程，每个种子一个。上面的串行命令也可复算。更换配置须使用新的输出目录。

- hybrid.py 与 models.py 实现 B4 和 T4 集成。fit.py 负责训练，trainers.py 保留原损失。
- check.py 对照 X1 初始化，核验 27 个混合检查点的 QKV 更新。再对每个变体一个训练后模型隔离新增分支，检查各层梯度、跨道范围及相干性为零时的回退。应先隔离 CNN 再算梯度，避免两次卷积反传的浮点抵消误差。
- audit.py 从观测重建结构与物理上下文，重载基准和混合检查点，执行有噪、无噪及固定权重诊断。只取自身 V 通过在推理时将 attention 输出换成 V 实现，仅影响 B4 的空间注意力。
- summary.py 生成 TABLES.md、scores.csv、paired.csv、comparison.png。CSV 的 X1on 是报告中的 X1，paired 的差值方向是 B4 减 ref，s61001 等列为对应配对种子。
