# T10.3 局部弱反射统计校正

阅读 RESULTS_ZH.md 与 METHOD_ZH.md。当前仍为研究版本。假定外部给定 Q，501 个时间采样、2 ms 采样间隔。双视图 T10.1 作为主干，按记录判定是否启用单事件校正。对多层记录、低可靠度输入不建议强制校正。

## 推理

解压后保留 baseline、T102_WeakCoherent、T103_Recoverability 三个同级目录。以下命令在 T103_Recoverability 目录运行。使用 Python 3.10，PyTorch 2.6、NumPy、SciPy、Matplotlib 及 Pillow。为避免误覆盖输出文件，输出路径必须尚不存在。

~~~powershell
python scripts/model103.py input.npy output.npy --q 50 50 --seed 91
~~~

输入为实数时间×地震道 NPY。--q 为 Q 的首尾两个值。--mode 默认 full，另有 direct 和 reject 两种诊断。输出元数据 active=0 表示回退，accepted=1 表示通过主检验，direct=1 只有在同时 accepted=1 时才代表通过高频确认。p_approx 为近似值。统计量不适合作为现场解释概率。

## 复核

~~~powershell
python scripts/audit.py
python scripts/plot103.py
~~~

已有 csv 足以复算报告与图。以独立目录副本重跑下列实验，以免覆盖归档评分。cache 下的中间数组仅在本机使用。原始实测与所有实测波形不随包分发。T10.2 的 summary.csv 用于历史对比。

~~~powershell
python scripts/cache101.py
python scripts/eval103.py
python scripts/simulation.py --test
python scripts/stress.py
python scripts/applicability.py
python scripts/plot103.py
python scripts/audit.py
~~~

cache101 与 eval103 使用同一份 SEG-Y，通过 VOLVE_SEGY 环境变量指定。无实测数据时两条命令都增加 --synthetic 即可获得合成部分，跳过 applicability 与全量汇总，保留原始解压副本以查看完整报告。GPU 批量和 CPU 分块存在微小数值差异。前两轮结果仅保留作开发记录。sim 中的 120 例检验针对统计模块，不是全部 120 例都计算了 T10.1 输出。保护覆盖情况单独检查。
