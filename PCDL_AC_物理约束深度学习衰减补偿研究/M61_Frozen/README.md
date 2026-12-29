# M6.1｜M5.6 冻结权重与可微物理移窗验证

[结论与决策](RESULTS_ZH.md) · [预设协议](PLAN_ZH.md) · [数据与权重下载](https://github.com/q1754399106-sudo/work/releases/tag/m61-frozen-20261228)

## 复现
在独立目录使用 Python 3.12、PyTorch 2.6.0+cu124、NumPy 2.2.6、SciPy 1.15.3、Matplotlib 3.11.2 与 NVIDIA GPU。实际版本见 logs/environment.txt。下载三个附件，按 release.json 中的 SHA-256 核对后在本目录解压。Windows 中文图使用微软雅黑与 Arial。保留冻结源文件字节，不做换行转换。脚本从本目录运行。

1. python scripts/run.py 检查 frozen.json、前史正演和 M6 解法一致性，运行冻结推理。已有完整种子 CSV 时跳过。重新计算请先将结果复制到独立目录并在干净的 results 目录运行。日志 run.log 为初始运行，第二种子首次在 40 张后中断，resume.log 为重新完整执行第二和第三种子。未采用半个种子的结果。
2. python scripts/field.py 外部F11目录 单井诊断和计时。该目录需含 inputs/posthoc_curtain.mat 和 analysis/posthoc_references.mat。无外部资料可使用已归档的 field.csv、timing.csv 复核统计。无原始 Volve 资料分发。
3. python scripts/analyze.py 汇总、配对、筛选、绘图。python scripts/audit_report_integrity.py 核查冻结文件、记录完整性和重抽区间。所有场景和方法均在 [均值表](results/means.csv)、[配对表](results/paired.csv)、[实测表](results/field_summary.csv) 中。原始三种子分别存 results/61001.csv 至 61003.csv。start 为4 ms采样点索引，ms 为毫秒，prefix_ms 为窗前 t* 误差。
4. scripts/generate.py 可重新合成长母体。历史查重使用本机 D:/M53_run27 到 M56_run 的反射率哈希，异机没有这些缓存时应使用附件及随附元数据核验。新增96个母体互不重叠，并核对既有2616条记录。训练集、确认集都没有参与本轮选择。保留种子只是未来计划，未生成确认集。

## 方法与接线
M5.6 模型和权重取自本机 M56，M6 来源提交 6df259fc9748428da9986274969e32e381cd1d6f。run.py 第17行起按原始路由计算 Q 和波形。E 先逐点平均 β 再转 Q。F52 在各场景使用同一个模型。第26行起将真实历史端点的频率核消除局部载波后与窗口核相乘，保留跨边界梯形项。等效历史则将首点预测 t* 除以起始秒数作为历史平均逆 Q，首点外推用当前 Q 的首点。零起点两者完全相同。第30–43行复用 wang.py 的频散核、实矩阵和谱界，第39行执行逐道三次更新。每次步长为 0.5/(矩阵最大绝对行和×最大绝对列和+0.1)。核不随迭代变化。推理使用 no_grad，冻结所有权重，真实前史与窗外贡献只进诊断组。第44行起构造配对组，所有方法固定各自骨干的波形初值和 Q 头输出，常数只替换求解器中的 Q。

波形 SNR 是相对无衰减真值的能量比。相位误差按真值时间频谱功率加权。噪声放大率为含噪与无噪输出差的 RMS 除以输入差 RMS。尾部按最差三张取均值。真实资料报告相对输入的相位变化和二阶差分噪声代理。时延在 256×128 张量上同步计时，预热两次，每种子十次取合并中位数，计时输入由井旁剖面裁取并横向拼接，仅用于系统计时。GPU 有并发负载。
