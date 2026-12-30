# T10.2 复现说明

研究候选。以 [结果报告](RESULTS_ZH.md) 和 [全量对照](TABLES.md) 为准。模型保持外部 Q 假设。baseline 目录为只读依赖，解压后请保留两个同级目录。

实测环境使用 Python 3.10、PyTorch 2.6、NumPy、SciPy、Matplotlib 3.10 和 Pillow。绘图使用微软雅黑。运行目录为 T102_WeakCoherent。建议在解压副本运行，训练和评测会更新对应结果文件。

## 使用归档权重

输入是未归一化实数 NPY，501 行时间采样，采样间隔 2 ms，至少 2 道。两个 Q 参数代表线性曲线的起止值。输出为 CPU 双视图版。保留 T10.1 作为对照，勿将新增高频直接当作反射依据。

~~~powershell
python scripts/model102.py input.npy output.npy --q 50 50 --seed 91
python scripts/audit_report_integrity.py
~~~

## 重跑实验

~~~powershell
python scripts/prune.py
foreach ($s in 91,92,93) { python scripts/train102.py $s 240 }
python scripts/eval102.py
python scripts/verify.py
python scripts/report.py
python scripts/plot.py
python scripts/audit_report_integrity.py
~~~

eval102.py 读取本机 Volve 测线，可通过 VOLVE_SEGY 环境变量指定同一 IBM SEG-Y 路径。实测剖面未打包。缺少该文件时，在单独副本运行 python scripts/eval102.py --synthetic 仅复测合成组。全量报告及完整性审计需要实测汇总行，请在原始解压副本上审计。评测进程为缓存 GPU 算子临时替换基线模块的算子入口，请使用独立进程。评分时固定三种子和末步权重，无测试集模型选择。不同设备可能出现浮点误差。

results/paired.csv 的 positive 为数值差大于零的案例个数，误差类指标越小越好。p 为空表示仅一个案例或所有差值为零。汇总表中不把同一事件的三次种子运行当成独立样本。Viking 指初始速度模型产生的合成地震记录。未向外部仓库上传。
