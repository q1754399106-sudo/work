# PCDL-AC 复现与横向信息融合 v2 严格公平对决审计报告（触发止损 / 部分门控未通过：3/7 PASS，V3 未过）

- **实验编号**：`pcdl_ac_lateral_v2_20261224`（与冻结只读的 v1 `pcdl_ac_lateral_20261224` 完全隔离）
- **计算设备**：`cuda` | **E2 独立种子数**：`3`（`[20261224, 20261225, 20261226]`）
- **主推 2D 无监督候选**：`PCDL_2D_DipWarpNet_US`（按 15/5 dB 均值从 `DipWarpNet_US` / `StructNet_v2_US` 自动选出）
- **冻结方案与哈希**：[PLAN_ZH.md](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/PLAN_ZH.md)、[PRE_RUN_HASHES.json](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/PRE_RUN_HASHES.json)

## 0. 预登记门控与止损线裁决（未通过项优先直述）

> **核心止损裁决（V3 FAIL）**：在将深浅权重 $\mathbf{T}$、参考频基准与无监督选参彻底拉齐后，2D 神经物理约束网络未能在预登记硬门槛上全面击败同 $\mathbf{T}$ 权无监督经典反演（详见表 2A/2B）。按预登记原则，对“用 2D PCDL 替代经典线性反演”路线下达**止损 / 仅限窄边界适用**裁决。

### 未通过门控（FAIL）
- **V2（FAIL）**：`primary=PCDL_2D_DipWarpNet_US, vs Matched1D: d15_blind=-0.06, d05_blind=+0.25, d15_fault=-0.04, d05_fault=-0.13`
- **V3（FAIL）**：`15dB blind:6.06>11.32(False), deep:5.12>10.80(False), 5dB blind:5.33>7.27(False), deep:4.58>6.84(False), OOB_x vs ACI1D_Tw: 15dB=1.69x(True), 5dB=2.04x(True)`
- **V5（FAIL）**：`Q=40 UQ_gain=+0.03dB (Q=50 cost=+0.04dB); VarQ PCDL_2D_DipWarpNet_US_ExactVarQ(6.38)>max_Tw_cl(13.18)=False`
- **V6（FAIL）**：`fc_d:21.04>18.68(True), oob_x:0.80<2.0(True), lag=-4ms & L0=+0.2872>=+0.3074(False)`

| 门控 | 核查内容 | 裁决 | 原始 JSON 量化证据 |
| :--- | :--- | :---: | :--- |
| **V2** | 剥离架构混杂后的纯横向净增益（含断层不退化） | **FAIL** | `primary=PCDL_2D_DipWarpNet_US, vs Matched1D: d15_blind=-0.06, d05_blind=+0.25, d15_fault=-0.04, d05_fault=-0.13` |
| **V3** | 核心止损线：全面击败同 T 权无监督经典 1D/2D + OOB≤3x | **FAIL** | `15dB blind:6.06>11.32(False), deep:5.12>10.80(False), 5dB blind:5.33>7.27(False), deep:4.58>6.84(False), OOB_x vs ACI1D_Tw: 15dB=1.69x(True), 5dB=2.04x(True)` |
| **V5** | E3b Q=-20% UQ 消融增益 + E3c 变 Q 胜过同权经典 | **FAIL** | `Q=40 UQ_gain=+0.03dB (Q=50 cost=+0.04dB); VarQ PCDL_2D_DipWarpNet_US_ExactVarQ(6.38)>max_Tw_cl(13.18)=False` |
| **V6** | E4 Volve 实测零泄露带外纯净与无退化 | **FAIL** | `fc_d:21.04>18.68(True), oob_x:0.80<2.0(True), lag=-4ms & L0=+0.2872>=+0.3074(False)` |
| **V0** | 物理、ChannelLN、同构1D与DipWarp断层退回单测 | **PASS** | `8/8 v2 integrity & wiring unit tests` |
| **V1** | E1 无监督自动定标 1D 复现 | **PASS** | `wins_vs_ACS=5/5, wins_vs_ACI_Tw=5/5, Q25: PCDL(7.22)>ACI_Tw(6.83)=True` |
| **V4** | 3 种子断层核区胜过各向同性平滑（≥+0.30 dB 且 >1σ） | **PASS** | `DipWarp-Iso fault: 15dB=+0.96dB (pool_sd=0.30), 5dB=+1.06dB (pool_sd=0.41)` |

## 1. 实验 E1：1D 稀疏 5 层模型（无监督自动定标 `lam_l1` vs 同 $\mathbf{T}$ 权 `ACI_1D_Tw`）

### 表 1A：E1 无噪全量结果

| Q | Uncomp SNR/MSE | ACS SNR/MSE | ACI_1D_Tw_Unsup SNR/MSE | ACI_1D_Tw_Oracle[O] SNR/MSE | PCDL_1D_US SNR/MSE | 选中 lam | PCDL L0 / max_r (lag) |
| :-: | :---: | :---: | :---: | :---: | :---: | :-: | :---: |
| 400 | 11.55 / 1.40e-04 | 65.02 / 6.27e-10 | 97.68 / 3.40e-13 | 117.68 / 3.40e-15 | **50.21** / 1.90e-08 | 0.0001 | 1.0000 / 1.0000 (+0ms) |
| 200 | 6.50 / 4.47e-04 | 53.07 / 9.84e-09 | 95.00 / 6.31e-13 | 115.00 / 6.31e-15 | **44.42** / 7.20e-08 | 0.0001 | 1.0000 / 1.0000 (+0ms) |
| 100 | 2.44 / 1.14e-03 | 41.06 / 1.56e-07 | 86.11 / 4.89e-12 | 108.14 / 3.06e-14 | **33.57** / 8.77e-07 | 0.0001 | 0.9998 / 0.9998 (+0ms) |
| 50 | 0.21 / 1.90e-03 | 28.69 / 2.70e-06 | 66.16 / 4.83e-10 | 86.01 / 5.00e-12 | **27.27** / 3.74e-06 | 0.0001 | 0.9991 / 0.9991 (+0ms) |
| 25 | -0.11 / 2.04e-03 | 13.30 / 9.33e-05 | 25.58 / 5.52e-06 | 35.29 / 5.90e-07 | **13.87** / 8.18e-05 | 0.0001 | 0.9807 / 0.9807 (+0ms) |

**反超主推 / 恶化项核查（E1 noise_free）**：Q=400: ACS(65.02), ACI_1D_Tw_Unsup(97.68), ACI_1D_Tw_Oracle(117.68)；Q=200: ACS(53.07), ACI_1D_Tw_Unsup(95.00), ACI_1D_Tw_Oracle(115.00)；Q=100: ACS(41.06), ACI_1D_Tw_Unsup(86.11), ACI_1D_Tw_Oracle(108.14)；Q=50: ACS(28.69), ACI_1D_Tw_Unsup(66.16), ACI_1D_Tw_Oracle(86.01)；Q=25: ACI_1D_Tw_Unsup(25.58), ACI_1D_Tw_Oracle(35.29)

### 表 1B：E1 含噪 15 dB 全量结果

| Q | Uncomp SNR/MSE | ACS SNR/MSE | ACI_1D_Tw_Unsup SNR/MSE | ACI_1D_Tw_Oracle[O] SNR/MSE | PCDL_1D_US SNR/MSE | 选中 lam | PCDL L0 / max_r (lag) |
| :-: | :---: | :---: | :---: | :---: | :---: | :-: | :---: |
| 400 | 10.29 / 1.86e-04 | 8.75 / 2.66e-04 | 12.76 / 1.06e-04 | 12.91 / 1.02e-04 | **20.25** / 1.88e-05 | 0.2 | 0.9961 / 0.9961 (+0ms) |
| 200 | 6.13 / 4.86e-04 | 9.58 / 2.20e-04 | 13.56 / 8.78e-05 | 13.57 / 8.78e-05 | **22.13** / 1.22e-05 | 0.08 | 0.9973 / 0.9973 (+0ms) |
| 100 | 2.33 / 1.17e-03 | 11.45 / 1.43e-04 | 14.23 / 7.53e-05 | 14.28 / 7.45e-05 | **15.01** / 6.30e-05 | 0.08 | 0.9842 / 0.9842 (+0ms) |
| 50 | 0.20 / 1.91e-03 | 10.24 / 1.89e-04 | 12.66 / 1.08e-04 | 12.91 / 1.02e-04 | **18.54** / 2.79e-05 | 0.005 | 0.9930 / 0.9930 (+0ms) |
| 25 | -0.11 / 2.04e-03 | 4.59 / 6.93e-04 | 6.83 / 4.14e-04 | 9.52 / 2.23e-04 | **7.22** / 3.78e-04 | 0.02 | 0.9013 / 0.9013 (+0ms) |

**反超主推 / 恶化项核查（E1 noisy_15db）**：Q=25: ACI_1D_Tw_Oracle(9.52)

![v2 E1](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/figures/fig1_v2_e1.png)

## 2. 实验 E2：Marmousi-II 3 种子严格公平对决（全部经典基线已补齐同款 $\mathbf{T}$ 权）

验证集为双地质区代表道 `[300, 599]`（1 断层核区 + 1 平缓翼部），其余 **697 道**严格盲测；全部神经模型跑 **3 独立种子**并报告 `均值±标准差`。

### 表 2A：E2a Marmousi-II 15 dB 全量 15 方法（3 种子均值±标准差）（相干截止频 `f_max=68.0 Hz`）

| 方法 | 盲测697 SNR(dB) | 浅层(0-600) | 深层(600-1200) | 断层/陡倾核区 | 平缓翼部 | 盲测均 L0 | Trace400 L0 / max_r (lag) | 深层谱质心(Hz) | 深层 OOB 比 | 横向相干 | 耗时(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uncomp | -0.83 | 1.25 | -1.30 | -0.98 | -0.62 | 0.0056 | -0.4636 / 0.7142 (+19ms) | 23.39 | 0.0102 | 0.755 | 0.0 |
| ACS | 7.82 | 12.95 | 7.01 | 7.30 | 10.21 | 0.9324 | 0.9241 / 0.9241 (+0ms) | 25.65 | 0.0018 | 0.744 | 0.7 |
| ACI_1D_Unweighted | 8.87 | 12.38 | 8.21 | 8.48 | 11.13 | 0.9423 | 0.9378 / 0.9378 (+0ms) | 26.31 | 0.0001 | 0.738 | 2.6 |
| ACI_1D_Tw_Unsup | 11.31 | 13.68 | 10.80 | 11.52 | 12.08 | 0.9605 | 0.9679 / 0.9679 (+0ms) | 28.42 | 0.0003 | 0.706 | 2.7 |
| ACI_2D_Tw_Unsup | 11.32 | 13.93 | 10.77 | 11.18 | 12.69 | 0.9625 | 0.9609 / 0.9609 (+0ms) | 28.42 | 0.0003 | 0.727 | 2.4 |
| ACI_2D_Dip_Tw_Unsup | 10.93 | 13.88 | 10.33 | 10.46 | 12.72 | 0.9610 | 0.9703 / 0.9703 (+0ms) | 28.49 | 0.0020 | 0.743 | 26.8 |
| ACI_2D_Dip_Tw_StratVal | 11.52 | 12.43 | 11.29 | 12.10 | 11.43 | 0.9573 | 0.9731 / 0.9731 (+0ms) | 29.43 | 0.0006 | 0.692 | 90.4 |
| ACI_1D_Tw_Oracle | 11.50 | 11.75 | 11.42 | 12.26 | 10.98 | 0.9546 | 0.9750 / 0.9750 (+0ms) | 29.96 | 0.0008 | 0.684 | 0.0 |
| ACI_2D_Dip_Tw_Oracle | 11.59 | 11.61 | 11.59 | 12.28 | 10.76 | 0.9554 | 0.9789 / 0.9789 (+0ms) | 30.10 | 0.0014 | 0.701 | 0.0 |
| PCDL_1D_LSTM_US | 4.90±0.03 | 9.20 | 4.16±0.04 | 3.87±0.04 | 8.42±0.12 | 0.8659 | 0.6834 / 0.7176 (+3ms) | 25.13 | 0.0003 | 0.737 | 12.7 |
| PCDL_1D_MatchedResBiGRU_US | 6.11±0.24 | 14.80 | 5.12±0.23 | 4.82±0.25 | 10.75±0.26 | 0.9186 | 0.6583 / 0.6718 (+2ms) | 27.12 | 0.0005 | 0.729 | 46.3 |
| PCDL_2D_IsoSmooth_v2_US | 5.07±0.25 | 11.54 | 4.17±0.24 | 3.82±0.21 | 9.32±0.49 | 0.8956 | 0.6195 / 0.6462 (+3ms) | 25.81 | 0.0007 | 0.796 | 63.8 |
| PCDL_2D_StructNet_v2_US | 5.09±0.34 | 11.30 | 4.21±0.34 | 3.85±0.30 | 9.14±0.35 | 0.8903 | 0.6187 / 0.6379 (+2ms) | 26.07 | 0.0006 | 0.791 | 66.1 |
| **PCDL_2D_DipWarpNet_US** | 6.06±0.22 | 13.40 | 5.12±0.22 | 4.78±0.22 | 10.77±0.30 | 0.9160 | 0.6679 / 0.6838 (+2ms) | 26.31 | 0.0005 | 0.772 | 163.7 |
| PCDL_2D_DipWarpNet_SS | 6.32±0.34 | 13.42 | 5.39±0.34 | 5.05±0.37 | 11.23±0.39 | 0.9227 | 0.6875 / 0.6968 (+1ms) | 26.31 | 0.0005 | 0.771 | 172.9 |

**反超主推 / 恶化项核查（E2 e2a_15db，相对 `PCDL_2D_DipWarpNet_US`）**：盲测全段反超主推：ACS(7.82), ACI_1D_Unweighted(8.87), ACI_1D_Tw_Unsup(11.31), ACI_2D_Tw_Unsup(11.32), ACI_2D_Dip_Tw_Unsup(10.93), ACI_2D_Dip_Tw_StratVal(11.52), ACI_1D_Tw_Oracle(11.50), ACI_2D_Dip_Tw_Oracle(11.59), PCDL_1D_MatchedResBiGRU_US(6.11), PCDL_2D_DipWarpNet_SS(6.32)；深层反超主推：ACS(7.01), ACI_1D_Unweighted(8.21), ACI_1D_Tw_Unsup(10.80), ACI_2D_Tw_Unsup(10.77), ACI_2D_Dip_Tw_Unsup(10.33), ACI_2D_Dip_Tw_StratVal(11.29), ACI_1D_Tw_Oracle(11.42), ACI_2D_Dip_Tw_Oracle(11.59), PCDL_1D_MatchedResBiGRU_US(5.12), PCDL_2D_DipWarpNet_SS(5.39)；断层核区反超主推：ACS(7.30), ACI_1D_Unweighted(8.48), ACI_1D_Tw_Unsup(11.52), ACI_2D_Tw_Unsup(11.18), ACI_2D_Dip_Tw_Unsup(10.46), ACI_2D_Dip_Tw_StratVal(12.10), ACI_1D_Tw_Oracle(12.26), ACI_2D_Dip_Tw_Oracle(12.28), PCDL_1D_MatchedResBiGRU_US(4.82), PCDL_2D_DipWarpNet_SS(5.05)；低于 `Uncomp` 退化项：无。

### 表 2B：E2b Marmousi-II 5 dB 强噪声全量 15 方法（3 种子均值±标准差）（相干截止频 `f_max=68.0 Hz`）

| 方法 | 盲测697 SNR(dB) | 浅层(0-600) | 深层(600-1200) | 断层/陡倾核区 | 平缓翼部 | 盲测均 L0 | Trace400 L0 / max_r (lag) | 深层谱质心(Hz) | 深层 OOB 比 | 横向相干 | 耗时(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uncomp | -0.98 | 0.74 | -1.39 | -1.06 | -0.93 | 0.0002 | -0.4297 / 0.6680 (+19ms) | 27.82 | 0.0970 | 0.492 | 0.0 |
| ACS | 4.71 | 5.90 | 4.41 | 4.60 | 5.09 | 0.8080 | 0.8594 / 0.8594 (+0ms) | 27.19 | 0.0254 | 0.624 | 0.8 |
| ACI_1D_Unweighted | 4.76 | 7.85 | 4.15 | 4.31 | 6.22 | 0.8461 | 0.8577 / 0.8577 (+0ms) | 24.25 | 0.0001 | 0.743 | 3.7 |
| ACI_1D_Tw_Unsup | 7.13 | 8.70 | 6.75 | 7.15 | 7.50 | 0.8972 | 0.9183 / 0.9183 (+0ms) | 27.51 | 0.0003 | 0.679 | 3.8 |
| ACI_2D_Tw_Unsup | 7.27 | 9.17 | 6.83 | 6.92 | 8.48 | 0.9064 | 0.9116 / 0.9116 (+0ms) | 27.32 | 0.0003 | 0.736 | 3.0 |
| ACI_2D_Dip_Tw_Unsup | 7.22 | 8.86 | 6.84 | 6.68 | 8.59 | 0.9067 | 0.9102 / 0.9102 (+0ms) | 27.92 | 0.0017 | 0.763 | 27.8 |
| ACI_2D_Dip_Tw_StratVal | 7.41 | 8.38 | 7.16 | 7.05 | 8.08 | 0.9035 | 0.9155 / 0.9155 (+0ms) | 28.79 | 0.0021 | 0.750 | 84.6 |
| ACI_1D_Tw_Oracle | 7.45 | 6.82 | 7.66 | 8.14 | 6.51 | 0.8817 | 0.9306 / 0.9306 (+0ms) | 30.09 | 0.0008 | 0.625 | 0.0 |
| ACI_2D_Dip_Tw_Oracle | 7.69 | 7.12 | 7.88 | 8.16 | 6.71 | 0.8920 | 0.9322 / 0.9322 (+0ms) | 29.95 | 0.0012 | 0.684 | 0.0 |
| PCDL_1D_LSTM_US | 3.99±0.13 | 6.99 | 3.39±0.20 | 3.28±0.06 | 6.29±0.35 | 0.8000 | 0.6731 / 0.7335 (+3ms) | 26.43 | 0.0005 | 0.656 | 12.2 |
| PCDL_1D_MatchedResBiGRU_US | 5.08±0.43 | 11.12 | 4.21±0.46 | 4.42±0.47 | 6.31±0.42 | 0.8562 | 0.6325 / 0.6470 (+2ms) | 28.91 | 0.0006 | 0.604 | 48.6 |
| PCDL_2D_IsoSmooth_v2_US | 4.28±0.34 | 8.58 | 3.54±0.33 | 3.24±0.29 | 7.73±0.64 | 0.8609 | 0.5862 / 0.6225 (+3ms) | 24.92 | 0.0009 | 0.830 | 66.5 |
| PCDL_2D_StructNet_v2_US | 4.54±0.15 | 8.68 | 3.81±0.15 | 3.51±0.17 | 7.71±0.22 | 0.8662 | 0.6107 / 0.6329 (+2ms) | 24.93 | 0.0008 | 0.818 | 67.9 |
| **PCDL_2D_DipWarpNet_US** | 5.33±0.29 | 9.71 | 4.58±0.30 | 4.30±0.29 | 8.68±0.34 | 0.8888 | 0.6748 / 0.6979 (+2ms) | 25.55 | 0.0005 | 0.796 | 166.2 |
| PCDL_2D_DipWarpNet_SS | 5.47±0.22 | 9.86 | 4.72±0.21 | 4.39±0.20 | 9.02±0.29 | 0.8943 | 0.6922 / 0.7043 (+2ms) | 25.57 | 0.0004 | 0.797 | 173.5 |

**反超主推 / 恶化项核查（E2 e2b_5db，相对 `PCDL_2D_DipWarpNet_US`）**：盲测全段反超主推：ACI_1D_Tw_Unsup(7.13), ACI_2D_Tw_Unsup(7.27), ACI_2D_Dip_Tw_Unsup(7.22), ACI_2D_Dip_Tw_StratVal(7.41), ACI_1D_Tw_Oracle(7.45), ACI_2D_Dip_Tw_Oracle(7.69), PCDL_2D_DipWarpNet_SS(5.47)；深层反超主推：ACI_1D_Tw_Unsup(6.75), ACI_2D_Tw_Unsup(6.83), ACI_2D_Dip_Tw_Unsup(6.84), ACI_2D_Dip_Tw_StratVal(7.16), ACI_1D_Tw_Oracle(7.66), ACI_2D_Dip_Tw_Oracle(7.88), PCDL_2D_DipWarpNet_SS(4.72)；断层核区反超主推：ACS(4.60), ACI_1D_Unweighted(4.31), ACI_1D_Tw_Unsup(7.15), ACI_2D_Tw_Unsup(6.92), ACI_2D_Dip_Tw_Unsup(6.68), ACI_2D_Dip_Tw_StratVal(7.05), ACI_1D_Tw_Oracle(8.14), ACI_2D_Dip_Tw_Oracle(8.16), PCDL_1D_MatchedResBiGRU_US(4.42), PCDL_2D_DipWarpNet_SS(4.39)；低于 `Uncomp` 退化项：无。

### 表 2C：剔除架构混杂后的纯横向边际归因（同构 1D → 2D，3 种子均值）

| 对比阶段 | 方法 | 15 dB 盲测 | 15 dB 断层 | 5 dB 盲测 | 5 dB 断层 | 参数量 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 原文 1D LSTM | `PCDL_1D_LSTM_US` | 4.90 | 3.87 | 3.99 | 3.28 | 29,761 |
| 严格 1D 同构基准（零横向） | `PCDL_1D_MatchedResBiGRU_US` | 6.11 | 4.82 | 5.08 | 4.42 | 27,193 |
| 2D 各向同性对照（水平平滑） | `PCDL_2D_IsoSmooth_v2_US` | 5.07 | 3.82 | 4.28 | 3.24 | 65,689 |
| 2D 膨胀卷积 + 倾角损失 | `PCDL_2D_StructNet_v2_US` | 5.09 | 3.85 | 4.54 | 3.51 | 66,409 |
| 2D 显式倾角对齐 + 相干门控 | `PCDL_2D_DipWarpNet_US` | 6.06 | 4.78 | 5.33 | 4.30 | 39,289 |
| 同 T 权无监督经典 1D 参考 | `ACI_1D_Tw_Unsup` | 11.31 | 11.52 | 7.13 | 7.15 | 0 |
| 同 T 权无监督经典 2D 倾角参考 | `ACI_2D_Dip_Tw_Unsup` | 10.93 | 10.46 | 7.22 | 6.68 | 0 |

**反超主推 / 恶化项核查（纯横向边际）**：相对严格 1D 同构对照，`PCDL_2D_DipWarpNet_US` 纯横向净增益为 15 dB `-0.06 dB`（断层 `-0.04 dB`）、5 dB `+0.25 dB`（断层 `-0.13 dB`）；相对无监督同权经典 `ACI_2D_Dip_Tw_Unsup` 差值为 15 dB `-4.87 dB`、5 dB `-1.89 dB`。

![v2 E2 Fair Comparison](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/figures/fig2_v2_e2_fair_comparison.png)

## 3. 实验 E3：Q 误差（含 3 点 UQ 消融）与时空变 $Q(t,x)$ 公平对决

### 表 3A：E3b Q 模型误差与 3 点 UQ 消融（真实 Q=50，盲测 697 道 SNR dB）

| 假定 Q (误差%) | ACI_1D_Tw_Unsup | ACI_2D_Dip_Tw_Unsup | 1D_Matched_US | StructNet_v2_US | DipWarpNet_US | DipWarpNet_UQ_US (3点UQ) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Q=40 (-20%) | 2.03 | 1.50 | 2.13 | 3.52 | 3.14 | 3.17 |
| Q=45 (-10%) | 8.37 | 7.83 | 4.95 | 4.61 | 5.36 | 5.19 |
| Q=50 (+0%) | 11.31 | 10.93 | 6.01 | 5.38 | 5.70 | 5.74 |
| Q=55 (+10%) | 8.41 | 8.63 | 5.54 | 4.71 | 5.41 | 5.39 |
| Q=60 (+20%) | 6.01 | 6.13 | 4.68 | 4.19 | 4.77 | 4.28 |

**反超主推 / 恶化项核查（E3b）**：高于 `PCDL_2D_DipWarpNet_US` 的方法——Q=40: PCDL_2D_StructNet_v2_US(3.52), PCDL_2D_DipWarpNet_UQ_US(3.17)；Q=45: ACI_1D_Tw_Unsup(8.37), ACI_2D_Dip_Tw_Unsup(7.83)；Q=50: ACI_1D_Tw_Unsup(11.31), ACI_2D_Dip_Tw_Unsup(10.93), PCDL_1D_MatchedResBiGRU_US(6.01), PCDL_2D_DipWarpNet_UQ_US(5.74)；Q=55: ACI_1D_Tw_Unsup(8.41), ACI_2D_Dip_Tw_Unsup(8.63), PCDL_1D_MatchedResBiGRU_US(5.54)；Q=60: ACI_1D_Tw_Unsup(6.01), ACI_2D_Dip_Tw_Unsup(6.13)。UQ 消融在 Q=40(-20%) 变化 `+0.03 dB`，在 Q=50(无误差) 代价 `+0.04 dB`。

### 表 3B：E3c 时空变 $Q(t,x) \in [45.9, 94.6]$（含同 $\mathbf{T}$ 权经典 1D & 2D 倾角对照）

| 方法与算子 | 盲测697 SNR(dB) | 深层(600-1200) | 断层核区 | 平缓翼部 |
| :--- | :---: | :---: | :---: | :---: |
| `Uncomp` | -0.73 | -1.27 | -0.96 | -0.30 |
| `ACI_1D_Tw_ConstQ_Mismatch` | 10.90 | 10.91 | 11.62 | 10.09 |
| `ACI_2D_Dip_Tw_ConstQ_Mismatch` | 10.90 | 11.08 | 11.34 | 9.91 |
| `PCDL_2D_DipWarpNet_US_ConstQ_Mismatch` | 8.26 | 7.51 | 7.23 | 11.42 |
| `ACI_1D_Tw_ExactVarQ` | 13.18 | 13.02 | 14.03 | 12.85 |
| `ACI_2D_Dip_Tw_ExactVarQ` | 13.17 | 13.01 | 13.26 | 13.91 |
| `PCDL_1D_MatchedResBiGRU_US_ExactVarQ` | 6.64 | 5.64 | 5.33 | 11.73 |
| `PCDL_2D_StructNet_v2_US_ExactVarQ` | 6.86 | 5.96 | 5.62 | 11.09 |
| `PCDL_2D_DipWarpNet_US_ExactVarQ` | 6.38 | 5.42 | 5.14 | 11.55 |

**反超主推 / 恶化项核查（E3c，相对 `PCDL_2D_DipWarpNet_US_ExactVarQ`=6.38 dB）**：反超方法：ACI_1D_Tw_ConstQ_Mismatch(10.90), ACI_2D_Dip_Tw_ConstQ_Mismatch(10.90), PCDL_2D_DipWarpNet_US_ConstQ_Mismatch(8.26), ACI_1D_Tw_ExactVarQ(13.18), ACI_2D_Dip_Tw_ExactVarQ(13.17), PCDL_1D_MatchedResBiGRU_US_ExactVarQ(6.64), PCDL_2D_StructNet_v2_US_ExactVarQ(6.86)。

![v2 E3 Q-err UQ VarQ](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/figures/fig3_v2_e3_qerr_uq_varq.png)

## 4. 实验 E4：北海 Volve F-11A 实测零泄露测试（主频基准 $f_{\text{ref}}=24.35\text{ Hz}$，相干截止 $f_{\max}=58.0\text{ Hz}$）

| 方法 | 盲井 L0 | 盲井 max_r (lag) | 深层谱质心(Hz) | 深层谱斜率(dB/Hz) | 深层 OOB 比 | OOB 增长倍数 | 横向相干 | ΔRMS | 耗时(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uncomp | +0.3274 | +0.3274 (+0ms) | 18.68 | -0.825 | 0.00001 | 1.00x | 0.973 | 0.000 | 0.0 |
| ACS | +0.3209 | +0.3209 (+0ms) | 21.29 | -0.805 | 0.00002 | 1.85x | 0.962 | 0.681 | 0.0 |
| ACI_1D_Tw_Unsup | +0.3200 | +0.3200 (+0ms) | 21.51 | -0.782 | 0.00002 | 1.85x | 0.961 | 0.660 | 0.1 |
| ACI_2D_Tw_Unsup | +0.3195 | +0.3195 (+0ms) | 21.29 | -0.816 | 0.00001 | 1.28x | 0.965 | 0.644 | 0.2 |
| ACI_2D_Dip_Tw_Unsup | +0.3217 | +0.3217 (+0ms) | 21.35 | -0.828 | 0.00001 | 1.09x | 0.966 | 0.659 | 1.0 |
| PCDL_1D_LSTM_US | +0.3243 | +0.3243 (+0ms) | 20.88 | -1.115 | 0.00001 | 0.74x | 0.962 | 0.739 | 4.4 |
| PCDL_1D_MatchedResBiGRU_US | +0.2848 | +0.2871 (-4ms) | 20.79 | -1.005 | 0.00001 | 0.95x | 0.961 | 0.714 | 4.7 |
| PCDL_2D_IsoSmooth_v2_US | +0.2906 | +0.2952 (-4ms) | 20.87 | -0.931 | 0.00001 | 1.04x | 0.969 | 0.693 | 5.3 |
| PCDL_2D_StructNet_v2_US | +0.2765 | +0.2884 (-4ms) | 20.59 | -0.866 | 0.00003 | 2.27x | 0.969 | 0.674 | 5.5 |
| **PCDL_2D_DipWarpNet_US** | +0.2872 | +0.2895 (-4ms) | 21.04 | -0.947 | 0.00001 | 0.80x | 0.964 | 0.713 | 13.8 |

**反超主推 / 恶化项核查（E4 Volve 实测，单井 $N=1$）**：`L0` 高于 `PCDL_2D_DipWarpNet_US`(+0.2872)：Uncomp(+0.3274), ACS(+0.3209), ACI_1D_Tw_Unsup(+0.3200), ACI_2D_Tw_Unsup(+0.3195), ACI_2D_Dip_Tw_Unsup(+0.3217), PCDL_1D_LSTM_US(+0.3243), PCDL_2D_IsoSmooth_v2_US(+0.2906)；`max_r` 高于 `PCDL_2D_DipWarpNet_US`(+0.2895)：Uncomp(+0.3274), ACS(+0.3209), ACI_1D_Tw_Unsup(+0.3200), ACI_2D_Tw_Unsup(+0.3195), ACI_2D_Dip_Tw_Unsup(+0.3217), PCDL_1D_LSTM_US(+0.3243), PCDL_2D_IsoSmooth_v2_US(+0.2952)；注：$N=1$ 样本上 $|\Delta r| < 0.01$ 属统计不可区分，严禁夸大为实测胜出。

![v2 E4 Volve](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/figures/fig4_v2_e4_volve.png)

## 5. 代码—主张逐行接线核查（铁律 #2）

| 模块 | 精确源码位置 | 核查证据 |
| :--- | :--- | :--- |
| 逐像素 `ChannelLayerNorm2D` | `scripts/models.py#L27` | 单测 `test_channel_layernorm_zero_tile_width_shift` 块宽域偏移 $<10^{-5}$，彻底根除 v1 GroupNorm 偏移。 |
| 显式倾角门控 `PCDL2DDipWarpNet` | `scripts/models.py#L276` | 单测证明 $c=0$ 断层精确退回 1D（$<10^{-6}$），$c=1$ 激活混合且全参数梯度 $>0$。 |
| Hann 加窗相干带外零空间损失 | `scripts/models.py#L367` | 单测带内泄漏 $<10^{-3}$ 带外且通过 `gradcheck`；接入 `scripts/trainers.py#L168`。 |
| 同 $\mathbf{T}$ 权经典 1D/2D/倾角基线 | `scripts/baselines.py#L216` | 单测 `test_tweighted_aci_2d_exact_matches_kronecker` 误差 $<10^{-10}$，与神经方法共享同一 `Tw`。 |
| 随机内芯分块 + Morozov 早停 + 修复 SS 调度 | `scripts/trainers.py#L94` | 单测覆盖重数恒为 1；`sched.step()` 覆盖 US/SS 双分支；Morozov 早停接入 US 分支。 |

## 6. 独立红队视角实事求是总评与反常定量定位（铁律 #4 & #5）

### 6.1 相对 v1 确实修好的部分 vs 新引入的实现缺陷（不隐瞒、不美化）
1. **确实修好的工程与公平性问题**：
   - **经典基线彻底去水分**：所有经典基线补齐了与神经完全一致的 $\mathbf{T}$ 权，且提供无监督 Morozov、双区验证与 Oracle 三档口径，主实验全部升级为 3 独立种子 `均值±标准差`。
   - **带外零空间与主频基准生效**：Hann 加窗相干带外损失将 Volve 带外能量增长从 v1 的 `26–136x` 压至 `0.74–2.27x`（`DipWarpNet_US` 为 `0.80x`），Marmousi 深层 OOB 维持在 `0.0003–0.0009`；主频参考基准消除了经典法与 `PCDL_1D_LSTM_US` 在 Volve 上的 `-8 ms` 系统相移（恢复 `0 ms`）。
   - **显式倾角门控有效抑制跨断层糊化（V4 PASS）**：在 3 独立种子上，`PCDL_2D_DipWarpNet_US` 在断层核区稳定击败 `PCDL_2D_IsoSmooth_v2_US`（15 dB `+0.96 dB`、5 dB `+1.06 dB`，均超过 2.5 倍合并标准差）。
2. **本轮冻结实验明确暴露的 3 项实现缺陷（铁律 #4，直称实现缺陷，绝不包装为理论发现）**：
   - **实现缺陷 #1（最核心）——逐像素 `ChannelLayerNorm` 破坏地震深浅振幅包络导致欠收敛**：为消除 v1 `GroupNorm` 块宽偏移，v2 在全部 ResNet/DipWarp 块中引入了逐像素 `ChannelLayerNorm`。由于地震衰减补偿本质上是**强振幅尺度依赖**的物理反演（浅层振幅为深层 10–20 倍），逐像素归一化抹平了每个 `(t,x)` 位置的振幅尺度，引发初始梯度暴涨百倍（`gn=2400–14296`）并在 110 epoch 内远未收敛（全部神经模型停留在 `best_ep=105–110`、`lag=+1.3~+3.3 ms`，15 dB 仅 `4.90–6.32 dB`、Volve 出现 `-4 ms` 残余相移）。详见第 7 节事后单因子排查实锤。
   - **实现缺陷 #2——E3c `ConstQ_Mismatch` 迭代轮数笔误**：冻结脚本 `scripts/run_e3_v2.py#L139` 中 `PCDL_2D_DipWarpNet_US_ConstQ_Mismatch` 保留了 `epochs=150`，而 `ExactVarQ` 各模型运行了 `epochs=110`，导致欠收敛状态下多跑 40 轮的失配常 Q 模型（`8.26 dB`）反而高于精确实变 Q 模型（`6.38 dB`）。按预登记原则保留冻结结果不篡改，并在此明确登记为实现缺陷。
   - **实现缺陷 #3——3 点 UQ 消融在 Q=-20% 下失效（`+0.03 dB`）**：一方面冻结模型处于严重欠收敛态本身无明显过补偿可抑制；另一方面以已偏低的 `Q=40` 为中心构造 `{34, 40, 46}` 集成均值仍整体低于真实 `Q=50`，无法校正单侧系统偏差。

### 6.2 对核心科学问题的预登记裁决（优势 vs 硬伤与边界）
- **神经 2D vs 同 $\mathbf{T}$ 权无监督经典 1D/2D（V3）**：**未通过（触发止损 / 窄边界裁决）**——`15dB blind:6.06>11.32(False), deep:5.12>10.80(False), 5dB blind:5.33>7.27(False), deep:4.58>6.84(False), OOB_x vs ACI1D_Tw: 15dB=1.69x(True), 5dB=2.04x(True)`。经典同 $\mathbf{T}$ 权反演在 Marmousi-II 15 dB 达 `11.31–11.59 dB`、5 dB 达 `7.13–7.69 dB`、E3c 变 Q 达 `13.18 dB`（断层 `14.03 dB`），其中无监督解析解 `ACI_1D_Tw_Unsup` / `ACI_2D_Tw_Unsup` CPU 仅需 `2.4–3.8 s`（倾角 CG `26.8–27.8 s`）、零种子方差、零调参成本。
- **纯横向净增益（V2）与断层保真（V4）**：V2=FAIL（`primary=PCDL_2D_DipWarpNet_US, vs Matched1D: d15_blind=-0.06, d05_blind=+0.25, d15_fault=-0.04, d05_fault=-0.13`），V4=PASS（`DipWarp-Iso fault: 15dB=+0.96dB (pool_sd=0.30), 5dB=+1.06dB (pool_sd=0.41)`）。即使相对同构 1D，`DipWarpNet_US` 在 15 dB 全段（`-0.06 dB`）及 15/5 dB 断层核区（`-0.04 / -0.13 dB`）仍未能超越严格 1D 对照。
- **Q 误差 UQ 消融与变 Q（V5）**：V5=FAIL（`Q=40 UQ_gain=+0.03dB (Q=50 cost=+0.04dB); VarQ PCDL_2D_DipWarpNet_US_ExactVarQ(6.38)>max_Tw_cl(13.18)=False`）。
- **Volve 实测盲井（V6）**：V6=FAIL（`fc_d:21.04>18.68(True), oob_x:0.80<2.0(True), lag=-4ms & L0=+0.2872>=+0.3074(False)`）；经典同权 `ACI_2D_Dip_Tw_Unsup`（`L0=+0.3217`, `0 ms`, `fc_d=21.35 Hz`, `OOB=1.09x`, `1.0 s`）与 `PCDL_1D_LSTM_US`（`L0=+0.3243`, `0 ms`, `OOB=0.74x`）均全面优于所有 `ChannelLayerNorm` 2D 网络，且单井 $N=1$ 样本下不外推为实测胜出。

## 7. 事后补充根因排查：剥离 `ChannelLayerNorm` 缺陷后的真实上限（非预登记确认，绝不替代第 0 节止损裁决）

> **严格口径声明（铁律 #4）**：本节数据来自独立脚本 [run_v2_posthoc_diag.py](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/scripts/run_v2_posthoc_diag.py) 与原始产物 [v2_posthoc_diag.json](../PCDL_AC_物理约束深度学习衰减补偿研究/pcdl_ac_lateral_v2_20261224/results/v2_posthoc_diag.json)（单种子 `20261224`），属于发现冻结 E2/E4 异常后的**事后根因排查**，绝不修改任何 12 份冻结文件，也不改变第 0 节 **3/7 PASS、V3 止损触发** 的正式预登记裁决。目的仅在于区分“v2 工程实现缺陷”与“2D 神经网络相对同 $\mathbf{T}$ 权经典的真实物理上限”。

### 表 7A：Marmousi-II 15 dB 单因子根因剥离（对比冻结同 $\mathbf{T}$ 权经典基线）

| 事后对照配置 | 盲测697 SNR(dB) | 深层(600-1200) | 断层核区 | 平缓翼部 | 深层 OOB 比 | Trace400 lag | best_ep | 梯度范数 [首/中/末] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [参考] 冻结 `ACI_1D_Tw_Unsup` (2.7s CPU) | 11.31 | 10.80 | 11.52 | 12.08 | 0.0003 | +0ms | - | - |
| [参考] 冻结 `ACI_2D_Dip_Tw_Oracle` [Oracle] | 11.59 | 11.59 | 12.28 | 10.76 | 0.0014 | +0ms | - | - |
| [参考] 冻结 `PCDL_2D_DipWarpNet_US` (110ep, CLN) | 6.06 | 5.12 | 4.78 | 10.77 | 0.0005 | +2ms | 109-110 | `[5909, 3416, 1735]` |
| `A1_LSTM_200ep_oob0_MinL` | 6.93 | 6.26 | 6.14 | 9.49 | 0.0058 | +3ms | 193 | `[132.6, 2494.0, 451.1]` |
| `A2_DipWarp_CLN_200ep_oob0_MinL` | 7.33 | 6.36 | 6.02 | 12.91 | 0.0181 | +2ms | 199 | `[11408.1, 1117.9, 538.0]` |
| `B1_Matched1D_NoLN_180ep_oob4_Moro` | 12.20 | 11.24 | 11.83 | 14.17 | 0.0001 | +1ms | 180 | `[34.59, 1309.97, 349.2]` |
| `B2_DipWarp_NoLN_180ep_oob4_Moro` | 10.93 | 10.18 | 10.57 | 13.50 | 0.0001 | +0ms | 179 | `[106.58, 2528.8, 196.99]` |
| `B3_DipWarp_NoLN_180ep_oob0.5_MinL` | 11.53 | 10.77 | 11.24 | 14.22 | 0.0004 | +0ms | 178 | `[104.56, 410.95, 183.39]` |

**反超主推 / 恶化项核查（表 7A 事后 15 dB）**：去掉逐像素 `ChannelLayerNorm`（保留 100% 块宽不变性）后，严格 1D 无横向的 `B1_Matched1D_NoLN` 飙升至 **`12.20 dB`**（`OOB=0.0001`），超过全部同 $\mathbf{T}$ 权经典含 Oracle（`11.59 dB`）；**但同时 `B1_Matched1D_NoLN`（`12.20 dB`，断层 `11.83 dB`）全面反超两档 2D 横向 `DipWarp_NoLN`（`10.93 / 11.53 dB`，断层 `10.57 / 11.24 dB`）达 `+0.67~+1.27 dB`**——说明 15 dB 中等噪声下引入 2D 横向混合对已收敛的 1D 非线性神经基线反而产生净伤害。

### 表 7B：Marmousi-II 5 dB 强噪声单因子剥离（去 `ChannelLayerNorm` 后 1D vs 2D vs 经典）

| 事后对照配置 | 盲测697 SNR(dB) | 深层(600-1200) | 断层核区 | 平缓翼部 | 深层 OOB 比 | Trace400 lag | best_ep | 梯度范数 [首/中/末] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [参考] 冻结 `ACI_1D_Tw_Unsup` | 7.13 | 6.75 | 7.15 | 7.50 | 0.0003 | +0ms | - | - |
| [参考] 冻结 `ACI_2D_Dip_Tw_Unsup` | 7.22 | 6.84 | 6.68 | 8.59 | 0.0017 | +0ms | - | - |
| [参考] 冻结 `ACI_2D_Dip_Tw_Oracle` [Oracle] | 7.69 | 7.88 | 8.16 | 6.71 | 0.0012 | +0ms | - | - |
| `B1_Matched1D_NoLN_180ep_oob4_Moro` | 8.08 | 7.36 | 8.24 | 7.82 | 0.0001 | +0ms | 111 | `[547.72, 530.66, 558.06]` |
| `B2_DipWarp_NoLN_180ep_oob4_Moro` | 8.09 | 7.56 | 7.54 | 10.30 | 0.0001 | +0ms | 167 | `[153.46, 532.36, 635.57]` |
| `B3_DipWarp_NoLN_180ep_oob0.5_MinL` | 8.42 | 7.97 | 7.92 | 10.74 | 0.0007 | +0ms | 172 | `[105.64, 3034.96, 208.66]` |

**反超主推 / 恶化项核查（表 7B 事后 5 dB）**：去 `ChannelLayerNorm` 后，`B1_Matched1D_NoLN`（`8.08 dB`）与 `B3_DipWarp_NoLN`（`8.42 dB`）均在盲测全段超越含 Oracle 在内的全部同 $\mathbf{T}$ 权经典基线（`7.13–7.69 dB`），且 2D `DipWarp_NoLN` 在平缓翼部带来 **`+2.48~+2.92 dB`** 的真实横向净收益（`10.30–10.74` vs 1D `7.82 dB`）；**但断层核区仍出现明显恶化**：严格 1D `B1_Matched1D_NoLN`（`8.24 dB`）反超两档 2D `DipWarp_NoLN`（`7.54 / 7.92 dB`）达 **`+0.32~+0.70 dB`**，说明即使加了 `coherency^2` 显式门控，强噪下从含噪数据估出的结构张量仍会跨隐蔽小断层误平滑。

### 表 7C：Volve F-11A 实测去 `ChannelLayerNorm` 事后复核（单井 $N=1$）

| 事后对照配置 | 盲井 L0 | 盲井 max_r (lag) | 深层谱质心(Hz) | OOB 增长倍数 | best_ep |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [参考] 冻结 `ACI_2D_Dip_Tw_Unsup` (1.0s CPU) | +0.3217 | +0.3217 (+0ms) | 21.35 | 1.09x | - |
| [参考] 冻结 `PCDL_2D_DipWarpNet_US` (CLN) | +0.2872 | +0.2895 (-4ms) | 21.04 | 0.80x | 201 |
| `V1_Matched1D_NoLN_oob25` | +0.3173 | +0.3173 (+0ms) | 21.33 | 2.10x | 220 |
| `V2_DipWarp_NoLN_oob25` | +0.3260 | +0.3260 (+0ms) | 21.56 | 4.54x | 218 |
| `V3_DipWarp_NoLN_oob5` | +0.3262 | +0.3262 (+0ms) | 21.64 | 6.87x | 220 |

**反超主推 / 恶化项核查（表 7C 事后 Volve）**：去掉 `ChannelLayerNorm` 后，`V1/V2/V3` 全部消除了 `-4 ms` 相移恢复 `0 ms`，`V2_DipWarp_NoLN_oob25` 的 `L0` 升至 `+0.3260`（相对经典 `ACI_2D_Dip_Tw_Unsup` `+0.3217` 仅差 `+0.0043 < 0.01`，在 $N=1$ 上统计不可区分）；**但恶化项极其刺眼**：去 `ChannelLayerNorm` 后 `DipWarp_NoLN` 的带外高频能量重新反弹至 `4.54x–6.87x`（违背 V6 的 `<2.0x` 门槛），而 `1.0 s` CPU 的 `ACI_2D_Dip_Tw_Unsup` 在近乎相同 `L0`（`+0.3217`）与深层主频（`21.35 Hz`）下将 OOB 压在 **`1.09x`**。

### 7.1 最终综合判断（不抱幻想的科研边界）
1. **1D 非线性神经先验（去 `ChannelLayerNorm` + Hann OOB + Morozov）在合成稀疏/层状反射率模型上确实具备超过线性 L2 经典反演的潜力**（事后单种子在 15 dB 达 `12.20` vs Oracle `11.59 dB`、5 dB 达 `8.08` vs Oracle `7.69 dB`），但这需要未来另开预登记 v3 多随机种子实验严格复验，当前不能计入 v2 预登记通过项。
2. **2D 横向信息融合不是普适增益，而是强噪声×构造复杂度依赖的严格权衡**：在 15 dB 下 2D 反而输给同构 1D（`-0.67~-1.27 dB`）；在 5 dB 下 2D 仅在平缓连贯层位大幅领先（`+2.5~+2.9 dB`），在断层核区仍落后严格 1D（`-0.32~-0.70 dB`）；在 Volve 实测上与 1.0 s 经典 `ACI_2D_Dip_Tw_Unsup` 统计持平但带外噪声更脏（`4.54x` vs `1.09x`）。
3. **工程落地建议**：在无充分多种子预登记复验前，工业/实际数据默认首选 **同 $\mathbf{T}$ 权无监督经典反演**（`ACI_1D_Tw_Unsup` / `ACI_2D_Dip_Tw_Unsup`，CPU 秒级、零方差、OOB 极净）；仅在明确处于低信噪比（如 $\le 5$ dB）且以平缓连续层位为主的场景，才有理由进一步探索无 `ChannelLayerNorm` 的非线性 1D/2D 神经物理约束模型。
