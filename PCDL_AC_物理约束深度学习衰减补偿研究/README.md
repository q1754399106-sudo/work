# PCDL-AC 物理约束深度学习地震衰减补偿研究

## 实验导航

早期六轮实验 [01](01_v1_复现与横向初探_20261224/) · [02](02_v2_架构修复与止损_20261224/) · [03](03_4x4时间横向选拔_20261224/) · [04](04_大规模五套件旗舰验证_20261225/) · [05](05_自适应横向与三因素验证_20261225/) · [06](06_M3有效性与断层保护验证/)

[附件下载](https://github.com/q1754399106-sudo/work/releases/tag/research-20261229) · [SHA-256](SHA256SUMS-29.txt) · [逐文件清单](archive29.csv) · [目录标签](目录标签.csv)

完整目录保留训练记录、原始裁决与未通过项。按清单选择附件，核验后解压至本专题目录。M5 系列补充文件位于各实验的 original 子目录。历史文档中的旧路径前缀“地震衰减补偿研究/”用于下列实验时，请替换为本专题目录。

- 普通附件解压至本目录。复现 T10.1 可直接在空目录解压 T10_1-reproduce.zip。若按清单组装，先解压 T10_1.zip，再用 T10_1-viking.zip 更新六份预测数组。B4_single 先解压同名包，再解压 B4_single-update.zip，包含事后选择的 S 组复测。T10_validation-update.zip 是北京时间 11:06 的训练快照，完整验证请另行解压 T10_validation.zip，包含依赖源码及消融权重。

- [T10 追加验证](T10_validation/README.md) 包含弱反射未改善和噪声放大的限制。Volve 原始道数据与实测剖面图未公开。部分原始报告引用本机路径，请按清单定位文件。
- [05_自适应横向结构约束 · 自适应横向约束](05_自适应横向结构约束/)
- [A2_A4 · 双变量展开对照](A2_A4/)
- [A5_tstar · 时间衰减参数估计](A5_tstar/)
- [A6_v1 · 统计初始化与受约束更新](A6_v1/)
- [A7_v1 · 三项物理约束](A7_v1/)
- [B4_cal · 可校准衰减算子](B4_cal/)
- [B4_loss · 损失函数消融](B4_loss/)
- [B4_ops · 四种衰减算子](B4_ops/)
- [B4_single · 单观测相位基准可辨识性](B4_single/)
- [B4_standard · 标准剖面长训练](B4_standard/)
- [B4_tuned · 带外损失调权](B4_tuned/)
- [FaultAblation · 跨断层误差消融](FaultAblation/)
- [M53_Diagnostic · 物理时间诊断](M53_Diagnostic/)
- [M54 · Q分支变窗](M54/)
- [M55 · 随机裁窗与双分支时间特征](M55/)
- [M56 · 标准窗与变窗对照](M56/)
- [M57 · 单网络蒸馏](M57/)
- [M6_epoch_compare · 最优轮与末轮对照](M6_epoch_compare/)
- [Marmousi_B4_long · 完整横向剖面长训练](Marmousi_B4_long/)
- [Phase_v1 · 相位响应](Phase_v1/)
- [Q_diagnosis_v1 · Q反演诊断](Q_diagnosis_v1/)
- [Q_unfold_pilot · Q展开预实验](Q_unfold_pilot/)
- [Section_v1 · 固定剖面评估](Section_v1/)
- [T10 · 端到端地震衰减反演](T10/)
- [T4_Axial · 轴向注意力消融](T4_Axial/)
- [T4_B4 · 卷积与空间轴注意力](T4_B4/)
- [T5_BiMamba · 双向状态空间网络](T5_BiMamba/)
- [T6_Parallel · 并联卷积与双向状态空间网络](T6_Parallel/)
- [T7_WaveMamba · 小波状态空间网络](T7_WaveMamba/)
- [T8 · 留出集验证](T8/)
- [T8_1 · 标准模型验证](T8_1/)
- [T9_0 · 物理条件双向状态空间网络](T9_0/)
- [T9_1 · 深部弱信号补偿](T9_1/)
- [T9_2 · 横向传播与断层保护](T9_2/)
- [T9_3 · 深部高频自适应校正](T9_3/)
- [X3R_pilot · 复现实验](X3R_pilot/)
- [M6.4 物理归因与 Q 敏感性实验](M64_Q/RESULTS_ZH.md) · M5.6 加三步 Wang 迭代，窗内 Q 与前史、边界配对消融
- [T10.1 联合模型与弱信号消融](T10_1/) · 追加快照，含三个种子的权重与验证记录。实测本地数组未上传。

### PCDL-AC 原始实验目录

- [pcdl_ac_champion_probe_20261227](pcdl_ac_champion_probe_20261227/)
- [pcdl_ac_combo_search_20261224](pcdl_ac_combo_search_20261224/)
- [pcdl_ac_large_scale_20261225](pcdl_ac_large_scale_20261225/)
- [pcdl_ac_lateral_20261224](pcdl_ac_lateral_20261224/)
- [pcdl_ac_lateral_v2_20261224](pcdl_ac_lateral_v2_20261224/)
- [pcdl_ac_m3_validation_20261226](pcdl_ac_m3_validation_20261226/)
- [pcdl_ac_m52_decoupled_attn_20261226](pcdl_ac_m52_decoupled_attn_20261226/)
- [pcdl_ac_m53_phystime_pilot_20261227](pcdl_ac_m53_phystime_pilot_20261227/)
- [pcdl_ac_m5_global_attn_20261226](pcdl_ac_m5_global_attn_20261226/)
- [pcdl_ac_tf_jointq_20261226](pcdl_ac_tf_jointq_20261226/)

## 2026-12-24 PCDL-AC 论文复现与横向信息融合研究（含红队去泡沫反审）

[完整验证报告](pcdl_ac_lateral_20261224/RESULTS_ZH.md) · [预登记方案](pcdl_ac_lateral_20261224/PLAN_ZH.md) · [冻结哈希](pcdl_ac_lateral_20261224/PRE_RUN_HASHES.json) · [reports 副本](../reports/PCDL_AC_LATERAL_20261224_ZH.md)。复现 Gao et al. (2025, IEEE TGRS) PCDL-AC 并测试 4 级横向信息融合阶梯，预登记冻结门控 **2/7 PASS**（G0、G4 通过；G1、G2、G3、G5、G6 未通过，AUDIT=0）。**红队去泡沫反审核心纠偏（Section 8）**：① **未复现出原文声称的 1D 领先优势**（E1 冻结版定标失误失败、事后回调单一 `lam_l1` 仍无法通吃全 Q 档；E2 复杂 Marmousi-II 上 1D 原版低于 `ACI`，原文 4/5 交替 SS 过拟合崩塌至 3.43 dB）；② **戳破“神经 2D 超越经典线性反演”假象**：给最简单 1D 线性 `ACI` 补上与 `PCDL` 相同的深浅权重 $\mathbf{T}$ 后，`ACI_1D_TimeWeighted_Oracle` 15 dB 达 **11.52 dB**（深层 11.35、断层 12.17 dB），全面反超 `PCDL_2D_StructNet_US` 3 种子均值（9.95±0.33 / 深层 9.26 / 断层 9.45 dB）`+1.57~+2.72 dB`；5 dB 下同权 1D `ACI`（7.48 dB）深层与 `StructNet`（7.46 dB）持平且断层区反超（7.94 vs 7.30 dB）；冻结 `G4 PASS` 含单道平缓验证道选参偏置导致的稻草人成分；③ **架构混杂与种子噪声**：15 dB 严格零横向同构 1D 对照 `PCDL_1D_MatchedResBiGRU_US` 达 9.05 dB（断层 9.75 dB 高于 2D `StructNet` 9.45 dB），且 3 种子下 15 dB `StructNet`（9.95±0.33）与 `IsoSmooth`（9.87±0.27）统计不可区分；④ **仅存窄范围收益与实测负面**：仅在 **5 dB 强噪且限定于 PCDL 神经家族内部**，`StructNet`（7.98±0.18 dB）稳定优于 1D LSTM（6.18 dB）、同构 1D（-0.91 dB）与 `IsoSmooth`（7.39±0.06 dB），但其相对 1D 同权 `ACI` 的领先仅来自平缓翼部；实测 Volve F-11A 上**无任何方法超越未补偿 `Uncomp`（L0=+0.3274）**，且神经方法存在带外零空间高频泄漏（16–136x vs `ACI` 1.15–1.29x）。

## 2026-12-24 PCDL-AC v2 严格公平对决与独立红队根因排查（触发止损：3/7 PASS）

[完整验证与红队报告](pcdl_ac_lateral_v2_20261224/RESULTS_ZH.md) · [预登记方案](pcdl_ac_lateral_v2_20261224/PLAN_ZH.md) · [冻结哈希](pcdl_ac_lateral_v2_20261224/PRE_RUN_HASHES.json) · [reports 副本](../reports/PCDL_AC_LATERAL_V2_20261224_ZH.md)。隔离重建的 v2 严格公平对决（全部经典基线补齐同款深浅权重 $\mathbf{T}$、双区代表道验证、3 独立种子、Hann 加窗相干带外零空间损失、Volve 主频基准、新增显式倾角对齐相干门控 `PCDL_2D_DipWarpNet` 与 3 点 UQ 消融），预登记冻结门控 **3/7 PASS**（V0/V1/V4 PASS；V2/V3/V5/V6 FAIL，**正式触发 V3 止损线**，AUDIT=0）。① **核心止损裁决（V3 FAIL）**：经典同 $\mathbf{T}$ 权无监督线性反演全面碾压冻结神经组——Marmousi-II 15 dB 达 `11.31–11.59 dB`、5 dB 达 `7.13–7.69 dB`、E3c 变 Q 达 `13.18 dB`（断层 `14.03 dB`），CPU 解析解仅需 `2.4–3.8 s`、零种子方差、OOB `0.0003`；而冻结 2D `DipWarpNet_US` 仅 `6.06±0.22 / 5.33±0.29 / 6.38 dB`（V5 中 3 点 UQ 在 `Q=40` 仅 `+0.03 dB` 失效，Volve 实测出现 `-4 ms` 偏移致 `L0=+0.2872` 未过 V6）；仅 E1 含噪 15 dB 自动定标 1D 复现（V1 5/5 胜）与 3 种子断层核区胜过各向同性平滑（V4 `+0.96/+1.06 dB`）通过。② **暴露 3 项实现缺陷与事后单因子根因排查（Section 7，非预登记）**：实锤冻结神经欠收敛根因为逐像素 `ChannelLayerNorm` 抹平地震深浅振幅包络致梯度暴涨百倍（`11,408` vs `34.6`），另含 E3c `ConstQ_Mismatch` 误留 `150 ep` 笔误。事后单种子去掉 `ChannelLayerNorm`（保留 100% 块宽不变性 + Hann OOB + Morozov）后，**严格 1D 无横向 `Matched1D_NoLN` 飙升至 15 dB `12.20 dB` / 5 dB `8.08 dB`（双双反超含 Oracle 在内的全部同权经典基线，`OOB=0.0001`）**；**但 2D 横向 `DipWarp_NoLN` 仍是严格权衡而非普适增益**——15 dB 下 `DipWarp_NoLN`（`10.93–11.53 dB`）反输同构 1D（`12.20 dB`），5 dB 下仅平缓翼部净赚 `+2.48~+2.92 dB`（全段升至 `8.42 dB`）但断层核区仍输严格 1D（`7.54–7.92` vs `8.24 dB`），Volve 实测 `L0=+0.3260` 与经典 `ACI_2D_Dip_Tw_Unsup`（`+0.3217`, `1.0 s`）统计持平但 OOB 反弹至 `4.54x`（远脏于经典 `1.09x`）。

## 2026-12-24 PCDL-AC 时间主干 × 横向模块 4×4 自由组合锦标赛（5/7 PASS，C2/C5 首次全面胜过同 T 权经典）

[完整锦标赛审计报告](pcdl_ac_combo_search_20261224/RESULTS_ZH.md) · [预登记方案](pcdl_ac_combo_search_20261224/PLAN_ZH.md) · [冻结哈希](pcdl_ac_combo_search_20261224/PRE_RUN_HASHES.json) · [reports 副本](../reports/PCDL_AC_COMBO_SEARCH_20261224_ZH.md)。隔离开展 4 时间主干（`T1_OrigLSTM`、`T2_ResBiGRU_NoLN`、`T3_TCN_FiLM_NoLN`、`T4_UnrolledProx` 4 步可微 HQS 物理展开）× 4 横向模块（`X0_None_1D`、`X1_CNN_NoLN`、`X2_Bilateral` 凸权、`X3_LocalAttn` V 保幅）= 16 组合两阶段锦标赛（全系列禁用 GroupNorm 与逐像素 ChannelLayerNorm，统一无监督 `lam_lat=0` 物理+Hann OOB 损失与 Morozov 偏差屏障早停），预登记冻结门控 **5/7 PASS**（C0/C1/C2/C5/C6 PASS；C3/C4 FAIL；AUDIT=0）。① **核心突破（C2/C5 PASS）**：物理展开 **`T4_UnrolledProx`** 包揽 Stage 1 前 4 并在 Stage 2 3 种子中以 `>10σ–20σ` 稳赢全部无监督同 $\mathbf{T}$ 权经典及 Oracle——仅 7,048 参数的 1D `T4__X0` 15 dB 达 `12.77±0.16`（vs 经典 `11.32`/Oracle `11.59`）、5 dB 达 `9.14±0.14`（vs `7.27`/`7.69`）、E3c 时空变 Q 达 **`15.59 dB`**（断层 `16.30` vs 经典 `13.18`）、全部合成 `OOB=0.0000`、`lag=0ms`；纯前馈主干排序 `T3_TCN_FiLM > T2_ResBiGRU >> T1_OrigLSTM`。② **横向模块与未过项 C3**：在纯 `lam_lat=0` 下，`T4` 的 2D 变体（`X2_Bilateral` `12.83/9.07`、`X3_LocalAttn` `12.68/9.14`）与严格 1D `T4__X0` 几乎统计持平致 C3 未过；但 Stage 2D 消融显示叠加轻度 `+lam_lat`（0 标签）后 `T4__X1_CNN` 飙升至 15 dB `13.73` / 5 dB `10.20 dB`（断层不降反升至 `14.01/10.33`）、1 道标签 `+SS` 达 `14.14 dB`。③ **硬伤与实测 C4 复核**：`T4` 在严重低估 Q（`Q=40/-20%`）下继承物理算子过补偿（`1.15–1.41` 低于经典 `2.03`）；冻结 Volve 因遗漏 `min(..., 58.0)` 截断使 `f_max=112.5 Hz` 误关停带外惩罚致 C4 FAIL（`OOB 4.62–21.11x`，但凸权 `X3/X2` 仍比 CNN 干净 4 倍）；事后独立复核（Section 7，非预登记）恢复 `f_max=58.0 Hz` 后全 16 组与 `T4` 3 种子全部恢复 `0.0 ms` 与 `OOB 0.41–1.44x < 2x`（`T4` 3 种子 `L0=+0.3237~+0.3258`，与 `1.2 s` 经典 `+0.3219` 在 $N=1$ 上统计持平、未超 `Uncomp +0.3274`）。

## 2026-12-25 PCDL-AC 最强搭配大规模五套件旗舰验证（3/7 PASS，4 项边界/缺陷正面留档）

[专题总目录（含 4 轮完整源码）](../PCDL_AC_物理约束深度学习衰减补偿研究/README.md) · [完整全量报告](pcdl_ac_large_scale_20261225/RESULTS_ZH.md) · [预登记方案](pcdl_ac_large_scale_20261225/PLAN_ZH.md) · [冻结哈希](pcdl_ac_large_scale_20261225/PRE_RUN_HASHES.json) · [reports 副本](../reports/PCDL_AC_LARGE_SCALE_20261225_ZH.md)。围绕物理展开骨干 `T4_UnrolledProx` × 横向结构耦合展开五大套件（15 格×3 种子相图、Volve 全部 10 口实测斜井 US + 空间分组 2-Fold 跨井 SS、Q 误差+`SafeRho`+变 Q+有色非高斯 45°+Volve 半合成/GSLS 双源零逆犯罪、左右零重叠零样本泛化与 GPU 显存缩放、`K` 深度/`lam_lat`/1D 稀疏消融），预登记门控 **3/7 PASS**（L0/L2/L5 PASS；**L1/L3/L4/L6 FAIL**；**L7 AUDIT=0**）。核心证实：① 白噪连续地质 15 格全胜无监督强基线 `ACI2D_Unsup`（15/15）、12/15 胜 `Oracle`、15/15 胜原论文 `T1_OrigLSTM`，GSLS 22.9% 零逆犯罪仍胜 `Oracle`（`7.01 vs 6.83`），左训右测零样本落差 `<0.45 dB`，满宽 1,360 道峰值显存较原论文 LSTM（`9,343 MB`）省 **22–24 倍**（`378–418 MB`）；Volve 10 井显式锁定 `f_max<=58 Hz` 后全员 OOB `0.09–0.65×`，显著胜 `Uncomp`（`+0.184, p=0.0022`）。② 正面暴露的失败项与红队纠偏：`Q=25, 0 dB` 下 `T4_X1_lat` 出现 `+1.33 ms` 倾角微漂致 L1 严门槛未过（纯 1D `T4_X0_1D` 15/15 零漂）；`-20% Q` 下 `SafeRho` 补丁证伪（`+0.01 dB`，L3 FAIL）；有色噪下 MAD 低估输给 `ACS (6.20)` 与 `T1 (4.67)`；Volve 半合成真噪落后 `ACI2D` `-0.48 dB`（L4 FAIL）且实测 10 井与 `ACI2D` 统计持平（`Δ=-0.0008~+0.0053`，难井 `F-14` 全员退化）；1D 极稀疏 5 脉冲 `15 dB` (`Q=400..50`) 输给 `T1`（L6 FAIL）；红队剥离证实 `lam_lat=0` 时 `X3` 近休眠，85%–100% 基础增益来自 7k 参数纯 1D `T4_X0_1D`。
## 2026-12-26 多工区大数据集有监督预训练与未知 Q(t,x) 联合反演：Transformer vs CNN 严格受控对照（1/7 PASS，G1–G6 FAIL，AUDIT=0）

[完整验证报告](pcdl_ac_tf_jointq_20261226/RESULTS_ZH.md) · [预登记方案](pcdl_ac_tf_jointq_20261226/PLAN_ZH.md) · [冻结哈希](pcdl_ac_tf_jointq_20261226/PRE_RUN_HASHES.json) · [reports 副本](../reports/PCDL_AC_TF_JOINTQ_20261226_ZH.md)。在 1,200 张涵盖 6 类多工区地质构造、未知随机子波（$f_0 \in [20,38]$ Hz、混合相位）、5 类时空变 $Q(t,x) \in [20,150]$ 及有色空间相关/冲突倾角相干噪的训练集上，开展 4 套严格参数齐平（`263k ± 1.0%`）神经架构（`M1_LocalCNN`、`M2_MultiScaleUNet`、`M3_PureGlobalViT`、`M4_HybridConvTrans`）共 46 轮完整训练与 0 步零样本 OOD/零逆犯罪/Volve 10 井实测验证，预登记门控 **1/7 PASS**（G0 PASS，**G1–G6 FAIL**，独立红队审计 `AUDIT=0`）。① **多工区监督联合反演收益显著**：最优模型将未知 $Q(t,x)$ 反演误差 `β_RMSE` 较经典 `SpecRatio_LSR` 减半（`1.0056 → 0.4970`），有色噪补偿 SNR（`8.30 dB`）大幅超越已知精确 $Q$ 的 `Oracle_TrueQ+ACI2D`（`5.54 dB`），且联合训练反哺 $Q$ 反演降错 `3.8%–9.6%`；② **Transformer vs CNN 精细分界（G1–G3 FAIL）**：相对纯局部 `M1_LocalCNN`（`β=0.6004`），`M3/M4` 优势显著（`-10.1% ~ -15.7%`）；但在同分布 `N=1,200, 263k` 下，具备 4 级下采样+空洞+SE 的强 CNN `M2_MultiScaleUNet` 已获全剖面垂直 ERF（`536 ms`），在 `T1` 上 `β_RMSE` 与 `M4` 统计持平（`0.4970 vs 0.5064, p=0.21`）且 SNR 显著领先 `+0.21 dB`；但在训练期 100% 未见的复杂真实地质 **`T2a Marmousi-II OOD`** 上，**`M3_PureGlobalViT`（`β=0.509, Plug-in ACI2D=7.44 dB`）与 `M4_HybridConvTrans`（`β=0.562, 7.08 dB`）均大幅反超 `M2_MultiScaleUNet`（`β=0.681, 5.75 dB`）**；③ **正面留档两项硬缺陷（致 G4–G6 FAIL）**：`T2b Viking` 平滑初模深层无反射（浅/深能量比 `50,803:1`）导致全局模型误判低 $Q$ 并拖垮 `G4/G5`；Volve 10 井（`1.80 s, t_offset=1.2 s`）相对训练窗（`1.024 s, t_offset=0`）的时间坐标压缩致 4 架构均低估 $Q$ 至 `31.8–43.4`（vs VSP `101.05`），使 `Q_hat→ACI2D` 失效（`0.179–0.253`），而 `Direct_Dhat` 虽达 `0.325–0.345`（`p<0.002` 胜 `Uncomp`）但因 `f_ref=125 Hz` 偏移引入 `-11~-16 ms` 相位前移。

## 2026-12-26 M5 瓶颈层单层全局自注意力受控消融（M5.0 复现 PASS；M5.1-Dev 筛选 FAIL：β 改善、波形 SNR 下降，确认集未开启，转 M5.2，AUDIT=0）

[完整结果与诊断报告](pcdl_ac_m5_global_attn_20261226/RESULTS_ZH.md) · [预登记方案 v1.1](pcdl_ac_m5_global_attn_20261226/PLAN_ZH.md) · [冻结哈希](pcdl_ac_m5_global_attn_20261226/PRE_RUN_HASHES.json) · [reports 结果副本](../reports/PCDL_AC_M5_GLOBAL_ATTN_20261226_ZH.md) · [reports 方案副本](../reports/PCDL_AC_M5_GLOBAL_ATTN_PLAN_V1_1_20261226_ZH.md)。以提交 `1ed17fad` 为起点完成 12 次完整 22 轮 GPU 训练（8/8 单测通过、13 份冻结文件零漂移、4 集合 1,680 母模型零泄漏）：① **M5.0 复现 PASS**：`M2`（`0.4995 / 8.245 dB`，差 `+0.0025 / -0.055 dB`）与 `M4`（`0.5124 / 8.024 dB`，差 `+0.0060 / -0.066 dB`）全部落入排查线；② **M5.1-Dev (`dev_240`) 筛选 FAIL（确认集 `confirm_480` 严格未生成未触碰）**：`M5-G` 相对 `M2` 在 $\beta$ 误差上 `3/3` 种子降错（`0.4701 vs 0.4768`, `Δ=-0.0067`, CI 跨零 `p=0.297`），相对等参同初始化局部对照 `M5-L`（`0.4828`）具显著全局范围收益（**`Δβ=-0.0126`, CI `[-0.0192, -0.0062]`, `p=6.14e-4`, 3/3 种子及全 LOSO 显著**）；但直接输出波形 SNR `0/3` 种子改善（`8.299 vs 8.335 dB`, `Δ=-0.036 dB`, `p=3.44e-4`；`T1d` 显著降 `-0.104 dB`, `p=8.44e-6`）；③ **第六节根因诊断**：训练后 `M5-G` 全局注意力确处高活跃态（垂直跨度 `355.5 ms`、95.2% 质量在局部 `5×5` 窗外），但移除 `bot2.conv2` 空洞卷积并将高熵全局特征直连共享波形解码器，导致深层 `40-125 Hz` 高频/带外残差放大（`85-125 Hz +27.0%`, `deep_oob_ratio +39.5%`），且单轮/单张推理耗时为 `M2` 的 `2.0-2.1×`。按预登记第六节路由至 **M5.2（保留完整 M2 波形主干，将注意力增量仅送入 Q 分支或零初始化门控融合）**。

## 2026-12-26 PCDL-AC 第六轮 M3 解析伴随横向更新严格大规模验证（Stage 1 3/5 PASS / 2/5 FAIL；事后扩展阶段汇总，AUDIT=0）

[阶段汇总报告（含 S2-B/S2-D）](pcdl_ac_m3_validation_20261226/RESULTS_STAGE2_INTERIM_ZH.md) · [冻结 Stage 1 报告](pcdl_ac_m3_validation_20261226/RESULTS_STAGE1_ZH.md) · [冻结协议](pcdl_ac_m3_validation_20261226/FROZEN_PROTOCOL_ZH.md) · [冻结哈希](pcdl_ac_m3_validation_20261226/PRE_RUN_HASHES.json) · [reports 阶段汇总副本](../reports/PCDL_AC_M3_VALIDATION_20261226_INTERIM_ZH.md) · [reports Stage 1 副本](../reports/PCDL_AC_M3_VALIDATION_20261226_STAGE1_ZH.md)。严格执行左半幅开发（Stage 0a–0d）与右半幅未见测试（`m680`+`F3`）零泄漏隔离，冻结主推 `M3* = T4_X0_C10_afterHQS`（`7,048` 参数，零 2D CNN、零外层 `lam_lat`、`HQS→C→Prox1D` 逐级交替解析伴随梯度步）。① **冻结 Stage 1 因果机理门（237 组，3/5 PASS、2/5 FAIL，AUDIT=0）**：`G1-1`（12/12 零漂移，`mean updR=5.07%`）、`G1-2`（相对 `M0` 核心 18 对盲道 `+0.751 dB, p=2.29e-5`、复杂区 `+0.551 dB`；`Q50/5dB` `+0.371 dB, p=0.023`）与 `G1-5`（`F3` 阶跃断层 `E -2.53%`、峰值误差 `-0.0136`）通过；**`G1-3` FAIL**（固定 `ep50/ep85` 18/18 胜 `POST +1.04/+1.11 dB`，但 `Q50/5dB` Morozov 早停在 `ep=23.5` 截断致盲道 `-0.204 dB`）与 **`G1-4` FAIL**（`Q25/15dB` 离散 `|lag|` P95 台阶 `+0.64 ms > 0.50 ms`，虽均值仅 `+0.015 ms` 且 `L0` 升至 `0.8808` 第一）；`Q50/0dB` 暴露 `lam_lat=0` 失效边界（`5.082` vs `X1_lat 8.255 dB`）。② **事后扩展 Stage 2 已完成双套件（`S2-B` & `S2-D`，`S2-C`/`S2-A` 待续）**：Volve 10 口实测斜井（`f_max<=58 Hz`）上，`M3*` 与 `M0`/`ACI2D` 井震相关处于 `|Δr|<0.01` 统计持平（US `0.3969`，2-Fold SS `0.4090`，难井 `F-14` 全员低于 `Uncomp`），但全后置 `M3*_post` 发生 **`11.48x / 11.83x` 严重带外噪声爆炸**，`M3*` 将 `OOB` 压低至 **`0.66x / 0.22x`**；跨地质零样本 `D1`（0 梯度步）上，`7k M3*_ZS` 15 dB 达 `13.283 dB`（略超 `27k X1_ZS 13.221`，远超 `M0_ZS 12.347` 与 `POST_ZS 11.729`）、5 dB 达 `8.811 dB`（与 `X1_ZS 8.841` 持平、复杂区反超 `+0.670 dB`、跨区落差仅 `-0.382` vs `X1 -1.238 dB`）；`D2` 全宽 `nx=1360` 推理仅 `267.4 ms / 374.7 MB`（比 `X1_lat` 快 `2.39x`，比 `T1_OrigLSTM` 快 `9.42x` 且省 `24.9x` 显存）。

## 2026-12-26 M5.2 保留空洞卷积主干的旁路解耦全局自注意力（Dev 筛选 PASS；锁定 confirm_480 C1/C2/C3 均 FAIL，局部对照 ZeroGate_L 在 Q 上反超全局与 M2，AUDIT=0）

[完整结果与诊断报告](pcdl_ac_m52_decoupled_attn_20261226/RESULTS_ZH.md) · [预登记方案](pcdl_ac_m52_decoupled_attn_20261226/PLAN_ZH.md) · [冻结哈希](pcdl_ac_m52_decoupled_attn_20261226/PRE_RUN_HASHES.json) · [reports 副本](../reports/PCDL_AC_M52_DECOUPLED_ATTN_20261226_ZH.md)。承接 M5.1 止损分支，保留 `bot1(dilation=2)` 与 `bot2(dilation=4)` 全部 6 层瓶颈卷积（微调 `c3: 50→48` 并配 `32` 维 4 头纯残差旁路，参数严格齐平 `262,614–262,662`），完成 27 次 GPU 训练（Dev 4 架构×3 种子=12 次 + Confirm 3 架构×5 新种子=15 次）并在 15 个检查点全部锁定后一次性生成并评价独立确认集 `confirm_480`（五集合合计 `2,160` 唯一母模型零碰撞，独立红队审计 `AUDIT=0`）。① **M5.2-Dev 筛选与阶梯归因**：保留 `bot2.conv2` 挽回 `+0.028 dB` 波形；严格隔离 Q 分支（`M52_QOnly_G`）取得 `dev_240` 最低 `beta_rmse=0.4630`（`Δ=-0.0138, p=6.66e-5, 3/3` 种子，且再次以 `-0.0116, p=0.0192` 胜局部对照 `QOnly_L`），但 SNR 仅 `1/3` 种子未过筛选；零起步波形门控 `M52_ZeroGate_G`（`Δβ=-0.0099, ΔSNR=+0.052 dB`, `3/3` 与 `2/3` 种子）唯一通过开发筛选晋级确认；② **独立确认集 `confirm_480` 裁决（C1/C2/C3 均 FAIL）**：在 5 个全新种子与 480 张独立剖面上，`M52_ZeroGate_G` 相对 `M2` 的 `beta_rmse` 优势完全消失（`0.48561 vs 0.48489`, `Δ=+0.00071, p=0.827`），`snr_full` 仅微升 `+0.0379 dB`（CI `[+0.0051, +0.0714]` 但 Wilcoxon `p=0.212`, `3/5` 种子，双指标同时改善仅 `2/5`），C1/C2/C3 全部未通过；③ **关键反例与机理发现**：保留 `bot2.conv2` 彻底修复了 M5.1 的带外高频噪声退化（`deep_oob_ratio 0.00017 vs M2 0.00025, p=2.47e-80, 478/480` 胜出，单轮耗时缩至 `1.10×`）；但在 `confirm_480` 上，**局部 `5×5` 旁路对照 `M52_ZeroGate_L`（`0.47692`）在全部 4 工况与 6 类地质上显著反超全局 `ZeroGate_G`（`G−L=+0.00869, p=4.37e-5`）与 `M2`（`L−M2=-0.00798, p=4.25e-5, 4/5` 种子，全 LOSO 稳健）**——门控审计查明全局组波形门控开度（`|tanh(α)|=0.120`）为局部组（`0.056`）的 `2.16×`，过宽耦合拉扯叠加无位置编码高熵全局平均稀释了 `T1c/T1d` 衰减边界。

## 2026-12-27 M5.3 物理时间与有符号相对走时偏置小规模预研（预研裁决 PILOT_STOP：变窗长 Q 降错 -12.5%，但波形 SNR 退化，AUDIT=0）

[完整预研报告](pcdl_ac_m53_phystime_pilot_20261227/RESULTS_ZH.md) · [预登记方案](pcdl_ac_m53_phystime_pilot_20261227/PLAN_ZH.md) · [冻结哈希](pcdl_ac_m53_phystime_pilot_20261227/PRE_RUN_HASHES.json) · [reports 副本](../reports/PCDL_AC_M53_PHYSTIME_PILOT_20261227_ZH.md)。承接 M5.2 确认集反转诊断，在 M5.2 旁路架构上仅新增 `660` 参物理时间编码（物理秒数第 6 通道 + 零初始化绝对物理时间傅里叶注入 + 有符号相对走时 `Δt_sec` 与横向间距偏置，总参 `263,274–263,322`），完成 9 次小规模 GPU 训练（3 架构×3 种子，耗时 `56 分钟`）及零样本变窗探针 `dev_time_ood_72`（碰撞 `0`，红队审计 `AUDIT=0`），预研裁决 **`PILOT_STOP`**（未动用新确认集）。① **物理时间对变窗 Q 定标收益显著**：在 `1.41 s` 长窗（`S2_Long_141s`）上 `M53_QOnly_PhysTime_G` 将 `beta_rmse` 较 `M2`（`0.5301`）压降至 **`0.4638`**（`-0.0663, p=0.0028, 3/3` 种子, `-12.5%`），`M53_ZeroGate_PhysTime_G` 亦在 `dev_240` 刷新全系列最低 `beta_rmse=0.4624`（`p=1.34e-4`）并反超局部对照（`-0.0084`）；② **波形退化触发止损**：将超范围物理时间通道喂入固定窗口训练的共享 CNN 波形主干导致 `dev_240` 与 `S2_Long` 波形显著下降（`ZeroGate_PT_G` 较 M5.2 降 `-0.062 dB`, `S2_Long` 降 `-0.235 ~ -0.336 dB`），且未经移窗增强时对 `t_start=0.256 s` 无法自动零样本外推；③ **局部对照组再次稳健胜出**：`M53_ZeroGate_PhysTime_L` 在 `dev_240` 取得全 7 模型最高波形（`8.397 dB, +0.062 dB vs M2`, SD 仅 `±0.050 dB`）且 Q 降错 `-0.0060`。
- [M6 预测 Q 可微物理耦合](M6_PhysicsCoupled/reports/核心实验与下一阶段_ZH.md) · 三种子开发研究，含反例与配对统计。
- [M6.1 冻结移窗实验](M61_Frozen/RESULTS_ZH.md) · M5.6 加三步 Wang 迭代，独立开发样本
- [M6.2 噪声感知自适应实验](M62_Adaptive/RESULTS_ZH.md) · M5.6 加三步 Wang 迭代，独立开发样本
- [M6.3 独立确认与噪声校准实验](M63_Calibration/RESULTS_ZH.md) · M5.6 加三步 Wang 迭代，独立确认未通过强噪声门槛


## 早期专题说明

本专题目录系统整理了基于 **Gao et al. (2025, *IEEE TGRS*, Vol. 63, Art. 4502415)**《Physics-Constrained Deep Learning for Attenuation Compensation of Nonstationary Seismic Data》展开的**连续五轮隔离实验、全部完整源码、单元测试、冻结 SHA-256 哈希、原始 JSON、出版级图件（含地震剖面/残差/权重可视化）、UTF-8 日志及红队独立审计报告**。

> **科研诚信声明**：全部五轮实验严格遵循预登记冻结门控、全量零省略汇报、反超/恶化项单列核查与自动化完整性审计（均以 `AUDIT_ERRORS = 0` 通过）。所有失败门控、参数定标缺陷、假设证伪与实测边界均原样留档，严禁美化。

---

## 一、五轮研究演进总览（含全部失败项与核心发现）

| 轮次与目录 | 核心目标 | 预登记门控裁决 | 核心证实结论与暴露的硬伤 / 边界 | 入口报告 |
|---|---|---|---|---|
| **[01_v1_复现与横向初探_20261224/](01_v1_复现与横向初探_20261224/)** | 复现原文 1D LSTM 并初探 4 级 2D 横向耦合 | **2/7 PASS**（G0/G4 通过；G1/G2/G3/G5/G6 FAIL；AUDIT=0） | 红队反审戳破权重不对等假象：给 1D 经典 `ACI` 补上同款深浅权重 `T` 后反超 v1 神经 2D；暴露 `GroupNorm` 切片偏移与实测带外泄漏（16–136×）。 | [v1 报告](01_v1_复现与横向初探_20261224/RESULTS_ZH.md) |
| **[02_v2_架构修复与止损_20261224/](02_v2_架构修复与止损_20261224/)** | 同 `T`-权公平对决、`DipWarpNet` 与 3 点 UQ | **3/7 PASS**（V0/V1/V4 通过；V2/V3/V5/V6 FAIL 触发止损；AUDIT=0） | 实锤逐像素 `ChannelLayerNorm` 抹平地震深浅振幅包络导致欠收敛；事后去 LN 恢复至 12.20/8.08 dB 但 2D 仍在 15 dB 输给 1D。 | [v2 报告](02_v2_架构修复与止损_20261224/RESULTS_ZH.md) |
| **[03_4x4时间横向选拔_20261224/](03_4x4时间横向选拔_20261224/)** | 4 时间主干 × 4 横向模块 = 16 组合两阶段锦标赛 | **5/7 PASS**（C0/C1/C2/C5/C6 通过；C3/C4 FAIL；AUDIT=0） | 物理展开 HQS-Proximal 骨干 `T4_UnrolledProx` 包揽前 4，3 种子 >10σ 击败同 `T` 权经典及 Oracle；暴露 Volve 未设 `58 Hz` 上限的定标失误（C4 FAIL）。 | [v3 报告](03_4x4时间横向选拔_20261224/RESULTS_ZH.md) |
| **[04_大规模五套件旗舰验证_20261225/](04_大规模五套件旗舰验证_20261225/)** | 15 格×3 种子相图 + Volve 10 井 + 物理失配/零逆犯罪 + 零样本 + 消融 | **3/7 PASS**（L0/L2/L5 通过；**L1/L3/L4/L6 FAIL**；**L7 AUDIT=0**） | ① **Suite A（15 格×3 种子）**：`15/15` 胜 `ACI2D_Unsup`、`12/15` 胜 `Oracle`、`15/15` 胜 `T1_LSTM`，但 `Q=25, 0 dB` 下 `T4_X1_lat` 出现 `+1.33 ms` 倾角微漂致 `L1 FAIL`（纯 1D `T4_X0_1D` 15/15 均 `0.0 ms`）；② **Suite B（Volve 10 井）**：`f_max<=58 Hz` 彻底锁死 OOB（`0.09–0.65×`），9/10 井显著胜 `Uncomp`（`+0.184, p=0.0022`）并胜 `T1_LSTM`，但与强经典 `ACI2D` 统计持平（`Δ=-0.0008~+0.0053`），难井 `F-14` 全员退化；③ **Suite C**：GSLS 22.9% 零逆犯罪仍胜 `Oracle`（`7.01 vs 6.83`），但 Volve 半合成真噪落后 `ACI2D` `-0.48 dB`（`L4 FAIL`）、`-20% Q` 下 `SafeRho` 补丁证伪（`+0.01 dB`，`L3 FAIL`）、有色噪声 MAD 低估致输给 `ACS`；④ **Suite D**：跨剖面零微调泛化落差 `<0.45 dB`，显存较原论文 LSTM（9,343 MB）省 **22–24 倍**（`378–418 MB`）；⑤ **Suite E**：1D 极稀疏 5 脉冲 `15 dB` (`Q=400..50`) 被 `T1_LSTM` 反超（`L6 FAIL`）；⑥ **红队核心归因纠偏**：`lam_lat=0` 时 `X3_LocalAttn` 近休眠，85%–100% 基础增益来自 7k 参数纯 1D `T4_X0_1D`，横向增益需 `lam_lat>0` 激活。 | [v4 旗舰报告](04_大规模五套件旗舰验证_20261225/RESULTS_ZH.md) |
| **[05_自适应横向与三因素验证_20261225/](05_自适应横向与三因素验证_20261225/)** | 主方案 Batch F0（自适应权 `A1` vs `B1/R1`）+ 补充方案 Batch G0（`A/B/C` 2×2×2 析因，48 条） | **F0/G0 筛查过线（`M3/M5`）；GPU `≤0.01 dB` 回归与因素 B FAIL；AUDIT=0**（`F1–F4, G1–G3` 未验证） | ① **因素 C（`M3`, 逐层显式解析伴随，零新增参数）**是唯一两档噪声边际主效应均为正的因素，`5 dB` 盲道/复杂区/缓层/高频保真均列 8 组第一（`10.044/10.162/10.780 dB`，`+0.097/+0.134/+0.036 vs M0`），`15 dB` 与 `M0` 持平且缓层最优，但 `5 dB` 仍有 `1/3` 种子反转且 `ep50` 与 `M0` 持平；② **因素 B（多频带 `0.5/1.0/1.5` + `κ` 配平）全线证伪**（主效应 `-1.78 / -1.60 dB`，高频 RMS 比塌至 `0.27–0.41` 且跌破纯 1D `T4_X0_1D`）；③ **因素 A（`A1/M1`）双刃暴露**：`15 dB` 复杂区微正 `+0.071 dB` 但 `lagP95` 增至 `1.0 ms`，`5 dB` 全项退化且败给错位 `R1`（块配平放大 `1.449×` 损害缓层）；④ **CUDA 确定性缺陷**：`reflection_pad2d_backward_cuda` 导致 GPU 端到端回归差 `0.011–0.168 dB`（CPU 单测 `<1e-6`）；⑤ 附 `5 dB` 与 `15 dB` 全剖面/复杂区放大/残差/`b,S,P,w` 权重与单道波形对比图。 | [v5 F0+G0 报告](05_自适应横向与三因素验证_20261225/RESULTS_ZH.md) |

---

## 二、快速代码审阅导航（聚焦最新旗舰版 `04_大规模五套件旗舰验证_20261225/`）

- **交互式网络架构图**：[架构图/pcdl_network_architectures.html](架构图/pcdl_network_architectures.html)（下载后浏览器打开可交互查看原文 LSTM 与 `T4_UnrolledProx × X0/X1/X2/X3` 完整数据流）
- **核心算法源码（6 个核心模块）**：
  - [scripts/physics_ops.py](04_大规模五套件旗舰验证_20261225/scripts/physics_ops.py)：Wang 幂律 `L_Q`、独立三机制 GSLS 因果黏弹性正演 `L_GSLS`、有色非高斯+45° 混合相位构造、结构张量倾角
  - [scripts/baselines.py](04_大规模五套件旗舰验证_20261225/scripts/baselines.py)：全 `T`-权公平经典基线（`ACS`、`ACI_1D_Tw`、`ACI_2D_Dip_Tw_Unsup/Oracle`，支持常 Q 与分块变 Q `L_blocks`）
  - [scripts/models.py](04_大规模五套件旗舰验证_20261225/scripts/models.py)：`T1_OrigLSTM`、`T4UnrolledProxCombo`（可配级数 `K` 与 `SafeRho` 下界）、向量化 `LateralLocalAttnPreserveV (X3)`、`LateralCNNNoLN (X1)` 及倾角横向/带外零空间损失
  - [scripts/trainers.py](04_大规模五套件旗舰验证_20261225/scripts/trainers.py)：确定性 GPU 训练器、Morozov 偏差屏障早停、0 步零样本推理 `infer_zero_shot`、2-Fold 跨井 SS 训练器 `train_multiwell_ss_model` 及显存/延迟基准
  - [scripts/datasets.py](04_大规模五套件旗舰验证_20261225/scripts/datasets.py)：Marmousi-II 参数化与左右零重叠切分、Volve 全部 10 口实测斜井曲折任意测线幕帘提取、官方 Volve 半合成零逆犯罪构造、1D 稀疏五层基准
  - [scripts/metrics.py](04_大规模五套件旗舰验证_20261225/scripts/metrics.py)：零省略评价指标（`L0`/`max_r`/`lag_ms`/`OOB`/谱质心与斜率）及配对 `t` 检验 / Wilcoxon / Bootstrap 置信区间
- **五大实验套件运行脚本**：
  - [run_suite_a_phase_3seed.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_a_phase_3seed.py) · [run_suite_b_volve10.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_b_volve10.py) · [run_suite_c_stress_zic.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_c_stress_zic.py) · [run_suite_d_generalization.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_d_generalization.py) · [run_suite_e_ablations.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_e_ablations.py)
- **单元测试、冻结哈希与自动化完整性审计**：
  - [tests/test_large_scale_integrity.py](04_大规模五套件旗舰验证_20261225/tests/test_large_scale_integrity.py) · [PRE_RUN_HASHES.json](04_大规模五套件旗舰验证_20261225/PRE_RUN_HASHES.json) · [audit_large_scale_integrity.py](04_大规模五套件旗舰验证_20261225/scripts/audit_large_scale_integrity.py) · [integrity_audit.log](04_大规模五套件旗舰验证_20261225/logs/integrity_audit.log)

## 2026-12-29 实验记录（A、M、T）

本次归档包括代码、方案、已有报告、结果表和图件。数组、模型权重和压缩包保留在本地。原始报告中的本机路径需在对应工作区使用。

- [更新方向偏差复核](A81_QBias_swarm/RESULTS_ZH.md) — 未通过门控
- [反射系数协方差对照](CR_v1/RESULTS.md) — 30 张剖面对照
- [自适应反射系数协方差](CR_auto/README.md) — 参数扫描
- [噪声加权物理一致性](M65_NoiseWeighted/RESULTS_ZH.md) — 未通过门控并冻结
- [弱相干高频恢复](T102_WeakCoherent_local/RESULTS_ZH.md) — 未通过门控
- [弱相干高频恢复独立试验](T102_WeakCoherent/RESULTS_ZH.md) — 未通过门控并止损
- [弱相干高频可恢复性](T103_Recoverability/RESULTS_ZH.md) — 冻结骨干的统计校正评测
