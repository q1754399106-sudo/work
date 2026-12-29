# P4.7 等增益补偿分配

[研究报告](RESULTS_ZH.md) · [冻结方案](PLAN_ZH.md) · [开发记录](DEVELOPMENT_ZH.md) · [配置](config.json) · [运行前哈希](PRE_RUN_HASHES.json)

- [全方法 CSV](results/summary.csv) · [簇配对自助法](results/cluster_bootstrap.csv) · [增益匹配](results/matching.csv) · [开关分解](results/transitions.csv)
- [来源与冲突](results/provenance.csv) · [模拟来源记录](results/source_register.csv) · [反超与受损条件索引](RESULTS_INDEX_ZH.md)
- [核对日志](logs/audit.log) · [MATLAB 逐项比对](results/matlab_comparison.json) · [归档 SHA-256](SHA256SUMS.txt)

按条件保存 results/main_*.json.gz、stress_*.json.gz 和 mix_*.json.gz。每个 raw 文件含按独立批次和试验编号配对的全部方法。主条件的同一文件同时保留所有复用来源。正式 summary.json 记录冻结裁决、CSV 的完整内容、盲测隔离和成立／失败的子条件。

逐样本错误索引分介质存为 failures_main.csv.gz、failures_stress.csv.gz、failures_mix.csv.gz、failures_source.csv.gz，均在 results 下。索引列出误开、严重恶化、拒算和误关闭。未计算的旧基线低、中频增益和相位误差为空。

## 复跑

从本目录运行，需要同级冻结的 P4.4、P4.5 和 P4.6。验证平台为 Python 3.12.14、NumPy 2.3.5 和 MATLAB R2024b Update 9。使用新的临时目录。

~~~powershell
python -B scripts/experiment.py --develop C:\temp\p47_dev
python -B scripts/experiment.py --formal C:\temp\p47_formal
python -B scripts/fixture.py C:\temp\p47_native --session P4Research
Copy-Item -LiteralPath C:\temp\p47_native\fixture.json,C:\temp\p47_native\matlab_fixture.json,C:\temp\p47_native\matlab_comparison.json -Destination C:\temp\p47_formal
python -B scripts/audit_report_integrity.py C:\temp\p47_formal
~~~

使用 [共享 MATLAB 连接说明](../uq_rtm_p4_4_identifiability_20261212/README_ZH.md)。固定核对单独写在临时目录，再复制结果。正式入口校验开发选择、环境、代码和早期依赖散列。若要复核旧件，从 P4.6 目录调用本阶段 scripts/replay_p46.py，其输出是历史事后分析。
