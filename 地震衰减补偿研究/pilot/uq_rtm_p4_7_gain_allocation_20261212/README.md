# P4.7 复跑与数据字典

在本目录用 PowerShell，指定只读 P4.6 路径。需要原提交的同级 P4.4、P4.5、P4.6 依赖。Python 3.12.14 / NumPy 2.3.5。原始环境的系统与可执行文件也纳入哈希。正式复跑必须使用空的新路径，禁止覆盖原输出。若换环境，须另立清单并明确标为复现。

~~~powershell
$old="$HOME\Documents\Codex\2026-12-12\new-chat\work\地震衰减补偿研究\uq_rtm_p4_6_delay_risk_20261212"
$py="$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$env:PYTHONPATH="$old\scripts;$old\..\..\..\outputs\P4_engine_probe_20261212"
$env:OPENBLAS_NUM_THREADS="1"
$env:PYTHONUTF8="1"
& $py -B core.py
& $py -B run.py audit
& $py -B run.py formal replay
& $py -B verify.py replay
& $py -B supplement.py replay
~~~

原始冻结命令为 python -B run.py freeze，已有 freeze.json 不要重新冻结。开发日志记录了最初的窄截距区间，当前代码含冒烟修复，复跑开发时浮点末位可能不同。fixtures.py 仅读取共享 P4Research，运行后查看数值误差和布尔一致性，勿用旧结果替代。check47.m 只核剂量求解和记录门控，完整旧核还需用原 fixture.py 复核。

- PLAN.md、dev.log、smoke*.log、audit.log、freeze.json、formal.log 依次记录设计、开发、冒烟、依赖审计、冻结和执行。verify.py、supplement.py 是冻结后核对与描述性扩展，不参与裁决。
- results/checks.json 为冻结判据。summary.csv 含标准及来源全表。均值推断使用 cluster_ 前缀列，忽略未加前缀的区间列（兼容旧导出，部分上界已替换为聚类口径）。tails.csv 是D3对P4.5。paired.csv 是配对整批区间。diagnostics.csv 记录均值、尾部、实际增益、相位绝对误差弧度、30–34 Hz 各频点平均幅值增益 dB、相对原方案的开关变化和不可达数。固定增益曲线仅统计可达批，同一目标横比。不可跨目标视为同一样本。
- raw_*.npz、supp_*.npz 每个方法矩阵列依次为相对L2、开、拒、实际高频增益、全量候选损失、候选可用、剂量、训练增益。旧方法缺测列为NaN。register_* 对应同名来源，values、sigma、groups、anchor 为外证，altered 仅标补充漂移或误登记注入，不代表所有污染。source_audit.csv 是记录策略比较。supplement.csv 是同一种子重建混合条件追加历史基线，不参与E1–E4。
- 其余工况npz每方法列依次为L2、实际增益、R0损失、剂量、相位绝对误差、9个逐频增益。design_* 存放混合样本排列和训练特征。行号从0开始，主批号为行号整除20。failures.csv 和 severe.csv 分别记录标准全方法与剂量诊断重度索引。mix1/5/40复用mix，不能相加。drift/jump仅描述。
- risk或risk_partial为P4.6。adapt为λ=.25，batch为λ=0，replay为λ=1，known为全工况共同匹配，global或uniform_gain沿用旧开发常数，shuffle保留批内剂量分布再平移裁剪匹配。仅噪声和仅离散度指分配项，开关和预算仍共享。
