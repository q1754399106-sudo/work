# M6.4 冻结 M5.6 的 Q 敏感性与物理误差归因

[报告](RESULTS_ZH.md) · [完整主表](TABLES.md) · [预设方案](PLAN_ZH.md) · [数据与权重](https://github.com/q1754399106-sudo/work/releases/tag/m64-q-20261229)

## 复现

保持仓库源文件的原始换行，可用 GitHub ZIP 下载。下载四个发布附件，按 [SHA-256 清单](release.json) 核对。Windows 命令提示符拼接两个二进制分卷，然后在本目录解压三个 ZIP。

    copy /b M64-data.zip.001+M64-data.zip.002 M64-data.zip

使用 [环境](logs/environment.txt) 或兼容 CUDA 环境，从本目录独立副本运行以下步骤。运行推理将重新生成种子表与示例。使用保存的种子表可跳过推理直接复算区间。

1. python scripts/run.py 核验哈希并推理。可选 scripts/generate.py 重建数据，其历史查重依赖 D 盘 M53_run27 到 M56_run、同级 M61_Frozen、M62_Adaptive、M63_Calibration 元数据。本轮已在数据包内保留 data/history.json，异机复核不需要上述历史环境。
2. python scripts/field.py 外部F11目录 需要 inputs/posthoc_curtain.mat 和 analysis/posthoc_references.mat。原始 Volve 不分发，可保留已归档单井表。
3. python scripts/analyze.py 计算配对差、Shapley 分配和准入条件。python scripts/audit_report_integrity.py 独立复算关键指标与区间。python -X utf8 scripts/tables.py 输出全量 Markdown，python scripts/plot.py 绘图（微软雅黑）。

## 方法字典

所有臂共用每次推理的冻结输出 d0。除 raw 外，三步更新的系数为 0.15，正则 0.1，门控恒为 1。不同于 M6.3 的自适应步长归一化及门控，本轮数值仅限同批比较。预测等效前史由起始时间除以预测 t* 得到。除指定臂外前史保留预测值。

- raw 原网络，constant 全时段 Q=60，q60 仅窗内 Q=60，mean 为整张剖面预测 Q 的调和均值，swap 在同起点、同噪声情景相邻两张间互换预测 Q。
- smooth 对 1/Q 做 33 样点 × 9 道平均再求倒数，jitter 按点乘 [0.8,1.2] 均匀扰动（同一母体跨种子与带噪/无噪复用），low、high 分别乘 0.8、1.2。
- pred 使用完整预测。trueQ 换真窗内 Q，hist 换真前史传播因子（包含窗接口积分端点），edge 从观测扣除真实窗外贡献。both、qe、he 分别替换 Q 与前史、Q 与边界、前史与边界。full 三项全换。noNoise 还将更新观测改为无噪记录，d0 仍由带噪预测得到。真值只用于合成诊断。实测没有互换臂或真值臂。
- 统计表 group 为起点毫秒、两晚窗合并 late 或其中极强子集 strong。regime 0–3 为白噪声、有色混合、气烟囱有色、极强有色混合。每个窗均为 256 点 × 128 道，4 ms，FFT 1024，母体 416 点。
- snr、deep、cleanSNR 分别为全窗、后半窗、无噪输入重跑的全窗 SNR（dB）。phase 为真值谱能量加权相位绝对误差（度）。noise 为带噪、无噪输出差 RMS 除以输入差 RMS，各自独立预测、共用观测归一尺度。change 为更新 RMS。beta 为 100/Q 的 RMSE。misfit 为真实未衰减剖面经该算子传播与相应无噪目标之差 RMS。residual 为 d0 的初始数据残差 RMS。bound 为各剖面所有道矩阵谱范数平方上界的最大值。raw 无对应算子，CSV 相关零值为占位。
- 全因子归因用六种替换顺序平均边际增量。三项之和等于 full 减 pred。噪声仅在 full 后单独替换，不能与前三项解释为无交互的独立方差占比。

[61001](results/61001.csv) · [61002](results/61002.csv) · [61003](results/61003.csv) · [均值](results/means.csv) · [逐情景](results/regime.csv) · [配对](results/paired.csv) · [单井](results/field.csv) · [审计](logs/audit.log)

额外数值核验可运行 python scripts/check_update.py，在六个保存剖面上用双精度矩阵多项式独立复算 36 次更新，见 [核验日志](logs/polynomial.log)。
