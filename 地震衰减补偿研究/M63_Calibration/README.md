# M6.3 独立确认与噪声门控校准

[实验结论](RESULTS_ZH.md) · [全量主表](TABLES.md) · [运行前协议](PLAN_ZH.md) · [继承的判据](M62_PLAN.md) · [附件](https://github.com/q1754399106-sudo/work/releases/tag/m63-calibration-20261228)

## 复核路径

按 [清单](release.json) 核验五个附件。Windows 命令提示符下拼接，随后在本目录解压三个 ZIP。源码用仓库 ZIP，保留字节与换行。依赖见 [环境](logs/environment.txt)。

    copy /b M63-data.zip.001+M63-data.zip.002+M63-data.zip.003 M63-data.zip

从本目录运行。已有 3361 行的种子表会跳过，重新推理请使用独立副本与空的种子输出路径。CUDA 数值和耗时可能随环境变化。

1. python scripts/run.py 冻结推理及数值测试。初次启动继承的 M6.2 哈希表将新协议误作旧协议，在推理前停止。逐项核对旧协议、旧生成器与未变的检查点后单列新文件哈希。[初次错误](logs/run_err.log) 和 [正式运行](logs/infer.log) 均保留。
2. python scripts/field.py 外部F11目录 需要 inputs/posthoc_curtain.mat 和 analysis/posthoc_references.mat。原始 Volve 不分发，无数据时保留随附 field.csv 和 timing.csv。
3. python scripts/analyze.py 生成配对区间与裁决。python scripts/audit_report_integrity.py 独立重算决策、噪声标签及校准系数。python scripts/plot.py 绘图。python -X utf8 scripts/tables.py 输出全表至标准输出。
4. 可选重建在独立副本进行。scripts/calibration.py 使用同级 M62_Adaptive 的原始数据和三种子表。案例包含拟合矩阵及目标。scripts/generate.py 查重还依赖本机历史 D 盘 M53_run27 至 M56_run、同级 M61_Frozen 和 M62_Adaptive 元数据。异机可用附件 data/history.json 核验。锁定摘要见 logs/lock.txt。

## 数据与指标

[种子一](results/61001.csv) · [种子二](results/61002.csv) · [种子三](results/61003.csv) · [均值](results/means.csv) · [分情景](results/regime.csv) · [配对区间](results/paired.csv) · [单井](results/field.csv) · [计时](results/timing.csv) · [审计](logs/audit.log)

start 为 4 ms 样点号。group 为毫秒或晚窗极强子集。regime 0–3 为白噪声、有色混合、气烟囱有色、极强有色混合。deep 为后半窗 SNR，phase 为参考谱能量加权绝对相位误差（度），noise 为带噪与无噪输出差 RMS 除以输入差 RMS，两个分支独立计算门控。beta 和 prefix_ms 是 100/Q 与起点 t* 的 RMSE，后者以毫秒计。change 为归一化更新 RMS。gate 为混合比例，proxy 和 est 分别为原残差与校准估计，clean_ 对应无噪输入。actual_noise、physics、reconstruction 为相对观测 RMS 的噪声、算子失配和重建分量。mr、mn、rn 为三对分量的内积除以观测能量。err0 和 err1 为原残差与校准估计各自相对 actual_noise 的绝对误差。paired 的 mae 表示后者减前者。
