# P4.8 补偿预算控制

[中文报告](RESULTS_ZH.md) · [交接文件](Codex_P4_8_Handoff.md) · [开发协议](DEVELOPMENT_PROTOCOL_ZH.md) · [冻结停机记录](FREEZE_STATUS.json) · [完整哈希](SHA256SUMS.txt)

## 文件索引

| 交付物 | 位置 |
|---|---|
| 拟合、经验分位、200 次预算重拟合和批次重采样编号 | [fit.json](development/fit.json) |
| 六候选、全部筛选子项、所有配对区间 | [candidates.csv](development/candidates.csv) · [screen_checks.csv](development/screen_checks.csv) · [intervals.csv](development/intervals.csv) |
| 筛选和精度流全方法指标、阈值命中与预算状态 | [筛选方法表](development/methods.csv) · [精度方法表](precision/methods.csv) · [筛选匹配](development/matching.csv) · [精度匹配](precision/matching.csv) |
| 逐样本 13 列指标、逐批决策与决策哈希 | [筛选目录](development/) · [精度目录](precision/) |
| 样本量规划、边际及联合功效、极少事件界 | [power_plan.json](precision/power_plan.json) · [power_by_criterion.csv](precision/power_by_criterion.csv) · [rare_events.csv](precision/rare_events.csv) |
| 预算曲线及逐批差中之差 | [PNG](exports/budget_curves.png) · [逐点数据](exports/budget_curves.csv) · [批级差中之差](exports/budget_interaction_by_batch.csv) · [配对区间](exports/budget_interactions.csv) |
| 逐样本失败、反超索引与各指标的反超明细 | [failure_index.csv.gz](exports/failure_index.csv.gz) · [all_method_contrasts.csv](exports/all_method_contrasts.csv) |
| 来源登记、机会损失、最坏单例和等观测反例 | [provenance.csv](source_development/provenance.csv) · [全方法表](source_development/methods.csv) · [等观测反例](source_development/equal_observation_counterexample.json) |
| 固定输入与复算 | [MATLAB 日志](matlab.log) · [P4.7](fixed_inputs/p47/matlab_comparison.json) · [P4.8](fixed_inputs/p48/matlab_comparison.json) · [机械审计](audit.log) |

原始 NPZ 以 `columns` 为列字典，各方法按批号、批内样本、指标存储。每个工况的 `trial_id` 和 `batch_id` 从 1 开始。跨流标识由阶段、工况和编号组成。逐批 JSONL 每行包含该批训练观测、剂量、目标和哈希。来源数据的配对编号在同一组的 19 种来源间复用。失败索引收录相对 R0 恶化或有方法胜过主候选的记录，来源阶段的 `chosen_delta` 以 P4.7 分配为参照。全方法表包含各指标及分母。

## 复跑

使用 Python 3.12.14、NumPy 2.3.5。绘图使用 Matplotlib 3.11.2，数值环境与报告渲染依赖可放在各自的目录。保留正式 P4.7 提交 `75bd2e85f0dab8ec94072606c3674f1ba708ca39` 的 P4.4–P4.7 同级依赖。新复跑应在同样的同级目录结构中使用独立副本并保留原归档。命令的工作目录为 P4.8。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
python -B -u scripts/develop.py development
python -B -u scripts/precision.py collect development precision
python -B -u scripts/precision.py plan development precision
python -B -u scripts/source_check.py source_development
python -B -u scripts/native_check.py fixed_inputs
python -B -u scripts/audit_report_integrity.py .
python -B -u scripts/report_tables.py .
```

生成数据和图表的命令使用尚未存在的产出目录。`precision.py plan` 读取 `collect` 写出的精度目录。在原归档中可直接运行 `python -B scripts/seal_delivery.py verify .` 核验 SHA-256 和停机记录。机械审计从训练数组复算逐批剂量和增益，重算全量方法表和筛选区间，并核验来源开关与 MATLAB 结果。报告脚本另接受 `--matplotlib-dir`，用于加载隔离安装的绘图库。MATLAB 需要 R2024b Engine 客户端和事先存在的共享会话 `P4Research`。脚本使用后台命名连接。

精度测试低于预设目标，正式冻结文件和正式样本均未生成。停机记录保留预设 23 项正式判据及其待裁决状态。拟合首轮和审计首轮的错误保存在相应尝试日志中，供复查。
