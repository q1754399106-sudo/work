# 预登记实验方案：时间主干 × 横向模块 4×4 自由组合锦标赛（`pcdl_ac_combo_search_20261224`）

> **隔离与冻结声明**：本实验完全独立于已冻结只读的 v1（`pcdl_ac_lateral_20261224`）与 v2（`pcdl_ac_lateral_v2_20261224`）。所有核心脚本、预登记门控与评测脚本在运行 Stage 1 前计算 SHA-256 并冻结至 `PRE_RUN_HASHES.json`，实验开始后严禁修改任何冻结文件或调整门槛。

## 1. 研究目标与 4×4 自由组合矩阵（16 组合）

系统检验 **4 套垂向时间主干（`T1–T4`）× 4 套横向空间模块（`X0–X3`）= 16 种架构组合** 在完全统一的无监督物理损失、严格同 $\mathbf{T}$ 权经典基线对比与零测试泄露口径下的真实表现，回答三个科学问题：
1. 哪种时间主干（原文单向 LSTM、无 LN 膨胀 ResBiGRU、纯卷积 TCN+FiLM、物理展开 HQS-Proximal）最适合非平稳反 $Q$ 补偿？
2. 哪种横向模块（零横向 1D、无 LN 门控 CNN、可微结构导向双边凸权聚合、保幅局部横向 Attention）能在**不伤断层、不炸带外**的前提下带来净收益？
3. 最佳神经组合能否在 3 独立种子上同时超越同 $\mathbf{T}$ 权无监督经典线性反演（`ACI_1D_Tw_Unsup` / `ACI_2D_Dip_Tw_Unsup`）并通过实测零泄露带外门控？

### 1.1 四套垂向时间主干（全部禁用 GroupNorm 与逐像素 ChannelLayerNorm）
- **`T1_OrigLSTM`**：原文 Gao et al. (2025) Fig. 1 忠实 1D 单向滑窗 LSTM（`W=42, hidden=64, FC 64→32→1`，29,761 参数）。
- **`T2_ResBiGRU_NoLN`**：无归一化 1D 多尺度垂向膨胀残差网（`d_t ∈ {1,2,4,2}`，可学习残差缩放 `α=0.2`）+ 垂向 BiGRU（`24×2`）+ 深度坐标 `t_coord` + 残差直连 `D_obs + Δ`。
- **`T3_TCN_FiLM_NoLN`**：纯卷积无 RNN 瓶颈的 5 层膨胀 1D TCN（`d_t ∈ {1,2,4,8,16}`，感受野 ±62 ms）+ 深度 FiLM 仿射调制 `(1+0.1γ(t))h + 0.1β(t)` + 残差直连。
- **`T4_UnrolledProx`**：$K=4$ 步物理展开半二次分裂（HQS）网络——每步先做精确可微特征分解物理反演 $\mathbf{z}^{(k)} = (\mathbf{L}_Q^\top \mathbf{T}^2 \mathbf{L}_Q + \rho_k \mathbf{I})^{-1}(\mathbf{L}_Q^\top \mathbf{T}^2 \mathbf{d}_{\text{obs}} + \rho_k \mathbf{d}^{(k-1)})$（$\rho_k>0$ 可学习，初值来自无监督 Morozov 经典阻尼），再接入轻量无 LN 1D 近端去噪块与内嵌横向模块 `X0/X1/X2/X3`。

### 1.2 四套横向模块（零初始化保底：第 0 轮严格退回对应 1D 主干）
- **`X0_None_1D`**：恒等映射（0 参数，严格零横向泄漏对照）。
- **`X1_CNN_NoLN`**：3 层无归一化轻量 2D 残差 CNN（16 ch，末层严格零初始化）× 相干门控 $c^2$。
- **`X2_Bilateral`**：可微结构导向 7 道（`x±3`）双边/非局部**凸权聚合层**（沿观测倾角 `p(t,x)` 线性插值采样 + 局部相对波形 L2 相似度 + 相干偏置 + Softmax 凸组合，数学保证非扩张、不炸带外、波形错断自动单侧保断层）。
- **`X3_LocalAttn`**：轻量局部 7 道横向交叉注意力（仅对 Q/K 局部形态特征做归一化，**Value 严格保留原始地震振幅**，Softmax 凸权重 + 相干门控 + 零初始化残差）。

> **耦合拓扑**：`T1/T2/T3` 采用**后置零初始化残差耦合**；`T4_UnrolledProx` 将 `X0/X1/X2/X3` 嵌入全部 $K=4$ 步近端去噪器内部实现“精确物理梯度反演 ↔ 横向去噪”交替。

## 2. 统一公平训练与防泄露协议

- **同 $\mathbf{T}$ 权经典基线**：`Uncomp`、`ACS`、`ACI_1D_Unweighted`、`ACI_1D_Tw_Unsup`、`ACI_2D_Tw_Unsup`、`ACI_2D_Dip_Tw_Unsup`、`ACI_1D_Tw_Oracle [Oracle]`、`ACI_2D_Dip_Tw_Oracle [Oracle]` 共享完全一致的 $\mathbf{T}$ 权与观测结构张量。
- **Stage 1 统一损失函数（纯无监督 `US`）**：全部 16 组合优化完全一致的物理损失 `Eq.(8) (Tw拟合 + L1 + L2) + Hann oob_nullspace_loss`，外部横向平滑 `lam_lat = 0.0`（避免外部硬平滑跨断层误伤并纯粹检验横向网络模块本身价值），配合 Morozov 偏差屏障早停（高于噪声底时取最低正则总损失，低于噪声底时强惩罚过拟合）。
- **数据集与盲测划分**：
  - Marmousi-II（700×1200 @ 1 ms，30 Hz Ricker，$Q=50$）：15 dB 与 5 dB，双区验证道 `[300, 599]`，其余 **697 道严格盲测**。
  - Volve F-11A 实测剖面（451×99 @ 4 ms，1.2–3.0 s，VSP 分层 $Q \in [78.5, 135.2]$）：0 标签纯无监督，无监督浅层主频基准 $f_{\text{ref}} = 24.35\text{ Hz}$，盲井 F-11A 严格不参与训练与选参。

## 3. 两阶段锦标赛晋级规则（严格机械化、无人工挑拣）

- **Stage 1（16 组合全筛，种子 `20261224`）**：全量运行 Marmousi 15 dB、Marmousi 5 dB、Volve F-11A。
  - **合格硬门槛（Qualified）**：① 15 dB 与 5 dB 深层 OOB ≤ `3.0x ACI_1D_Tw_Unsup`；② Volve 实测满足 `fc_deep > Uncomp (18.68 Hz)`、`oob_growth_vs_obs < 2.0x`、`|well_lag_ms| <= 4 ms`、`well_L0 >= Uncomp - 0.02 (+0.3074)`。
  - **Stage 1 综合排名分**：`score_s1 = 0.5 * (SNR_blind_15dB + SNR_blind_5dB)`。
  - **Stage 2 晋级名单（自动去重，上限 5–6 个模型）**：
    1. 若存在合格模型：取合格池中 `score_s1` **Top-3**；若合格不足 3 个，则由全池 `score_s1` 顺延补足至 3 个（并在报告中显式标明 `UNQUALIFIED_PROMOTED`）；
    2. 自动纳入最优严格 1D 对照 `best_1d`（`X0` 组最高 `score_s1`）；
    3. 自动纳入每个晋级 2D 组合 `(T*, X*)` 对应的**同主干严格 1D 对照 `(T*, X0)`**（确保 C3 纯横向净增益零混杂）；
    4. 若 `T4_UnrolledProx` 系列尚无成员进入，额外纳入 `T4` 组最高者。
- **Stage 2（3 独立种子复核 + 压力测试 + 消融）**：
  - 3 独立种子（`20261224, 20261225, 20261226`）复跑 Marmousi 15 dB、Marmousi 5 dB 与 Volve F-11A；
  - 压力测试：E3b Q 误差（`Q = 40, 45, 50, 55, 60`）与 E3c 时空变 `Q(t,x)`（`ExactVarQ` vs 同 $\mathbf{T}$ 权经典 `ACI_1D_Tw_ExactVarQ` / `ACI_2D_Dip_Tw_ExactVarQ`）；
  - 消融对照：对晋级 Top-3 补跑“加轻度倾角横向损失 `lam_lat > 0`”与“1 道标签半监督 `SS`（双区验证 `[300, 599]`）”。

## 4. 预登记门控（`C0–C6`）与止损原则

| 门控 | 严格量化通过门槛 |
| :--- | :--- |
| **C0** | 全部单测与接线核查（16 组合前向/梯度、无毁振幅 Norm 与块宽不变性 `<1e-5`、`X0` 零横向 `<1e-6`、零初始化等价 `<1e-6`、`X2` 凸权与非扩张性、`X3` V 保幅、`T4` 物理 HQS 接线）100% PASS |
| **C1** | Stage 1 全部 16 组合 + 经典基线在 15 dB / 5 dB / Volve 全量跑通，零 NaN、零休眠算子、零漏报行/列 |
| **C2（核心止损线）** | 存在 Stage 2 优胜模型在 **3 种子均值**上同时满足：① 15 dB & 5 dB 盲测 697 SNR 与深层 SNR 均高于全部 3 个无监督同 $\mathbf{T}$ 权经典基线（`ACI_1D_Tw_Unsup` / `ACI_2D_Tw_Unsup` / `ACI_2D_Dip_Tw_Unsup`）且超幅 `> 1 std`；② 15 dB & 5 dB 深层 OOB `<= 3.0x ACI_1D_Tw_Unsup` |
| **C3（纯横向无退化净增益）** | Stage 2 最优 2D 组合 `(T*, X*)` 相对其严格同主干 1D `(T*, X0)` 在 **3 种子均值**上：15 dB 与 5 dB 盲测全段净增益均 `> 0.0 dB`，且两档噪声下断层核区均无明显退化（`Δfault >= -0.10 dB`） |
| **C4（实测零泄露带外安全）** | Stage 2 综合主推在 Volve F-11A **3 种子均值**上满足：`fc_deep > 18.68 Hz`、`oob_growth_vs_obs < 2.0x`、`|well_lag_ms| <= 4 ms` 且 `well_L0 >= +0.3074` |
| **C5（变 Q 与 Q 误差压力测试）** | Stage 2 综合主推在 E3c `ExactVarQ` 上盲测 SNR 超越 `ACI_1D_Tw_ExactVarQ` 与 `ACI_2D_Dip_Tw_ExactVarQ`，且 E3b 5 档 Q（40–60）均值 `>= ACI_1D_Tw_Unsup` 均值 |
| **C6（消融完整闭合）** | Stage 2 Top-3 全部完成 `+lam_lat > 0` 与 `+SS` 消融并全量定量归因（允许负结果，但必须完整产出并如实解释） |

> **止损与不乐观原则**：若无任何单一组合同时通过 `C2 + C3 + C4 + C5`，严禁强行包装“全面冠军”，必须分别客观标出“合成最佳”、“纯横向最佳（若有）”与“实测/综合最稳（含经典基线）”，并明确列出全部未通过门控与适用边界。
