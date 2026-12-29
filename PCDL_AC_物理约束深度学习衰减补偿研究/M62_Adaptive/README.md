# M6.2 冻结 M5.6 后的自适应三步补偿

[研究结论](RESULTS_ZH.md) · [运行前协议](PLAN_ZH.md) · [权重、合成数据与示例](https://github.com/q1754399106-sudo/work/releases/tag/m62-adaptive-20261228)

## 复现步骤

使用 [原运行环境](logs/environment.txt) 或兼容的 NVIDIA GPU 环境，从本目录运行。下载五个附件，按 [SHA-256 清单](release.json) 核对。按 001、002、003 的顺序二进制拼接 M62-data.zip 的三个分卷，例如在 Windows 命令提示符运行以下命令。

    copy /b M62-data.zip.001+M62-data.zip.002+M62-data.zip.003 M62-data.zip

将合并的 ZIP、权重 ZIP 和案例 ZIP 在本目录解压。使用 GitHub 源码压缩包保留冻结文件换行。请在独立副本运行，已完成的种子 CSV 自动跳过，全量重算时使用仅保留 field.csv 和 timing.csv 的 results 目录。

1. python scripts/run.py 核验哈希、数值对照、三种子推理与案例保存。
2. python scripts/field.py 外部F11目录 需要 inputs/posthoc_curtain.mat 和 analysis/posthoc_references.mat。原始 Volve 数据不分发，缺少时保留归档的诊断和计时表即可。
3. python scripts/analyze.py 计算分层配对区间及裁决。python scripts/plot.py 绘图，使用微软雅黑。python scripts/audit_report_integrity.py 核对冻结状态、原始记录、案例及区间。
4. 可选重建合成数据用 scripts/generate.py。历史反射率查重依赖本机 D 盘 M53_run27 至 M56_run 和同级 M61_Frozen/data/test_meta.json。异机复核请直接使用附件和 [元数据](data/test_meta.json)。

## 原始数据

[61001](results/61001.csv) · [61002](results/61002.csv) · [61003](results/61003.csv) · [全部均值](results/means.csv) · [全部配对差](results/paired.csv) · [分情景表](results/regime.csv) · [单井](results/field.csv) · [计时](results/timing.csv) · [审计](logs/audit.log)

start 是采样点索引，每点 4 ms。regime 0 至 3 依次为白噪声、有色混合、气烟囱有色、极强有色混合。group 为起点毫秒数或晚窗极强子集 strong。deep 是后半窗 SNR，phase 为参考谱能量加权绝对相位误差（度），noise 为带噪和无噪输出差 RMS 除以输入差 RMS。beta、prefix_ms 分别为 100/Q 和起点累计 t* 的均方根误差，后者以毫秒计。change 为归一化输出改变量 RMS。gate 为实际混合系数，proxy 为归一化物理残差，clean_ 前缀表示无噪分支。actual_noise 为观测窗内真实噪声 RMS 占比，仅用于诊断。
