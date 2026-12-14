# P4.4 共同幅相偏差与可辨识性

- [结果与反例](RESULTS_ZH.md)
- [冻结方案](PLAN_ZH.md) · [配置](config.json) · [运行前哈希](PRE_RUN_HASHES.json)
- [全量 CSV](results/summary.csv) · [汇总 JSON](results/summary.json) · [逐试次原始 JSON](results/trials.json.gz)
- [MATLAB 对照差](results/matlab_comparison.json) · [审计日志](logs/integrity_audit.log) · [交付文件哈希](SHA256SUMS.txt)

## 复跑

在本目录启动命令。已验证 Python 3.12.14、NumPy 2.3.5、MATLAB R2024b Update 9。选择新输出目录，保留归档结果。

~~~
python scripts/experiment.py --smoke D:\scratch\p44_smoke
python scripts/experiment.py --formal D:\scratch\p44_formal
python scripts/run_matlab_fixture.py D:\scratch\p44_formal --session P4Research
python scripts/audit_report_integrity.py D:\scratch\p44_formal
~~~

MATLAB 核对脚本只连接已共享的指定名称会话。需要为当前 Python 进程提供 R2024b Engine。此机器用 MATLAB 自带安装源的 build_py 生成工程私有目录。以下为 PowerShell 执行示例，Python 需已带 setuptools。

~~~powershell
$engineOutput = Join-Path $PWD 'p44_engine_local'
Push-Location 'C:\Program Files\MATLAB\R2024b\extern\engines\python'
try { python setup.py build_py --build-lib $engineOutput } finally { Pop-Location }
$env:PYTHONPATH = $engineOutput
~~~

正式入口检查冻结哈希。固定输入用独立种子生成，Python 与 MATLAB 读取同一批观测。逐试次 JSON 以 gzip 压缩，每个体制和方法保留 1,000 组同序的误差、开启、拒算和高频增益。CSV 给出全部方法和全部汇总指标。

不补偿记为 R0。always 对可解的估计值截断后开启；positive 要求逆 Q 为正。准确、带偏和共污染分别用 accurate、biased、shared 表示。instrument、reference、vsp 为单渠道，fused 为三路融合。拒算统计数值无解和无标定情形。证据冲突、相位检查未过和下限不足均按关闭进入分母。oracle 使用留出真值，只是参考对照。
