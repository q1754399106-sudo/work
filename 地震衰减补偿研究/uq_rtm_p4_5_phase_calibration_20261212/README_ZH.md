# P4.5 相位检查与校准来源

[中文结果](RESULTS_ZH.md) · [冻结方案](PLAN_ZH.md) · [开发记录](DEVELOPMENT_ZH.md) · [配置](config.json) · [执行前哈希](PRE_RUN_HASHES.json)

- [全方法 CSV](results/summary.csv) · [全量汇总 JSON](results/summary.json) · [逐试次结果及逐源观测](results/trials.json.gz)
- [相位诊断](results/phase_diagnostics.csv) · [开关转换](results/gate_conversions.csv) · [逐样本相位归因](results/phase_cases.csv) · [来源冲突统计](results/provenance.csv)
- [固定输入](results/fixture.json) · [MATLAB 对照差值](results/matlab_comparison.json) · [机械审计](logs/audit.log) · [归档哈希](SHA256SUMS.txt)

## 复跑

从本目录运行，保持本目录和 P4.4 目录同级。依赖 Python 3.12、NumPy 和 P4.4 的冻结配置及脚本。验证环境为 Python 3.12.14、NumPy 2.3.5、MATLAB R2024b Update 9。使用新的输出目录。正式入口检查冻结文件和 P4.4 依赖的 SHA-256。

~~~
python scripts/experiment.py --dev D:\scratch\p45_dev
python scripts/experiment.py --formal D:\scratch\p45_formal
python scripts/fixture.py D:\scratch\p45_formal --session P4Research
python scripts/audit_report_integrity.py D:\scratch\p45_formal
~~~

MATLAB 连接依赖当前 Python 可导入该 MATLAB 版本的 Engine。参照 [P4.4 的本地安装与后台连接说明](../uq_rtm_p4_4_identifiability_20261212/README_ZH.md)。核对只使用指定的共享会话，任务结束恢复临时 MATLAB 路径。固定输入从预计算的每块幅度逆 Q 和观测交叉谱开始，覆盖相位选模、刀切、校准、补偿输出、空数据和阈值边界。

原始 JSON 的列顺序为相对 L2、开启、拒算、实际高频增益、强制该候选开启时的相对 L2、该反事实是否可计算。主表和压力表的源证为 P4.4 独立模拟，来源试验另存每条校准读数、精度、记录链 ID、锚点登记状态和冲突结果。若证据不足而拒算，机会损失用同样本上未经来源核验的三路估计评分。开发 v1 与 v2 的全量输出存于 development 下，正式样本与这两轮独立。
