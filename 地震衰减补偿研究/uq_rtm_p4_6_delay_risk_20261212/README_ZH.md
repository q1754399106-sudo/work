# P4.6 时移识别与风险分层的部分补偿

[正式中文报告](RESULTS_ZH.md) · [确认方案](PLAN_ZH.md) · [开发与选择记录](DEVELOPMENT_ZH.md) · [配置](config.json) · [运行前 SHA-256](PRE_RUN_HASHES.json)

- [方法全表](results/summary.csv) · [统计汇总 JSON](results/summary.json) · [逐条件强基线和恶化索引](RESULTS_INDEX_ZH.md)
- [重选模与覆盖率](results/phase_diagnostics.csv) · [开关转换](results/transitions.csv) · [配对尾部区间](results/tail_bootstrap.csv)
- [外证冲突](results/provenance.csv) · [来源登记](results/calibration_register.csv) · [逐样本失败索引](results/failures.csv.gz)
- [主试验逐次数据](results/main.json.gz) · [压力试验逐次数据](results/stress.json.gz)。14 种外证的原始数据按主工况分别保存在 results/source_*.json.gz。
- [MATLAB 所有对照与逐项差](results/matlab_comparison.json) · [机械审计](logs/audit.log) · [文件清单及 SHA-256](SHA256SUMS.txt)

## 复跑

使用 Python 3.12.14、NumPy 2.3.5，保留同级 P4.4 与 P4.5 的冻结依赖。在本目录使用新输出路径。

~~~powershell
python -B scripts/experiment.py --dev D:\scratch\p46_development
python -B scripts/experiment.py --formal D:\scratch\p46_confirm
python -B scripts/fixture.py D:\scratch\p46_native --session P4Research
Copy-Item -LiteralPath D:\scratch\p46_native\fixture.json,D:\scratch\p46_native\matlab_fixture.json,D:\scratch\p46_native\matlab_comparison.json -Destination D:\scratch\p46_confirm
python -B scripts/audit_report_integrity.py D:\scratch\p46_confirm
~~~

MATLAB Engine 加载与共享会话采用 [P4.4 后台连接说明](../uq_rtm_p4_4_identifiability_20261212/README_ZH.md)。本轮在临时诊断目录后台调用 R2024b Update 9，只有核对结果复制入归档。正式入口校验冻结哈希和 Python 版本。已归档的开发目录含正式抽样前的开发输入选择记录，后续开发复跑默认用已冻结配置，主候选的开发原始指标以归档为准。

逐次方法记录列为相对 L2、非零补偿、拒算、实际高频增益、该候选全剂量的反事实 L2、反事实是否可算、剂量和训练高频增益。旧基线未计算训练增益，用空值展示。所有压缩 JSON 中同一主工况的第 j 行共享相同独立试验编号。外证设置共享样本，不累加为独立样本。失败索引保留每个受损、重度受损、拒算或错过可用补偿的样本，包括比较基线。

P4.5 历史复核需从 P4.5 目录运行本目录的 scripts/replay_p45.py。该入口读取历史冻结数据，运行附录的精度上限消融，不改历史文件。
