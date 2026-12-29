# PCDL-AC 复现与横向信息融合 v2 严格公平对决预登记方案（PLAN_ZH）

- **实验编号**：`pcdl_ac_lateral_v2_20261224`
- **隔离原则**：v1 目录 `pcdl_ac_lateral_20261224/` 保持 100% 只读不动；本目录为完全独立的 v2 工程。
- **核心研究目标（止损 / 留存严格对决）**：
  在彻底修复 v1 暴露的 15 项实现、公平性与物理建模缺陷后，让升级后的 2D 横向物理约束网络（`StructNet_v2` 与显式倾角对齐+相干门控 `DipWarpNet`）与**享有完全相同深浅权重 $\mathbf{T}$、相同参考频 $f_{\text{ref}}$ 与相同观测结构张量的经典 1D/2D 线性反演**（`ACI_1D_Tw`、`ACI_2D_Tw`、`ACI_2D_Dip_Tw`）及**严格零横向同构 1D 网络对照**（`PCDL_1D_MatchedResBiGRU`）进行 **3 种子均值±标准差** 严格公平对决。若神经 2D 无法在预登记硬指标上击败同权无监督经典反演，则直接下达**止损 / 窄边界裁决**，绝不包装或美化。

---

## 1. v2 相对 v1 的全部定向修复清单

1. **基线 $\mathbf{T}$ 权重与验证集彻底拉齐**：
   - 所有经典基线 `ACI_1D_Tw`、`ACI_2D_Tw`、`ACI_2D_Dip_Tw` 全部接入与 `PCDL` **逐点相同**的时间平衡权重 $\mathbf{T}$。
   - 取消 v1 平缓单道（trace 600）选参偏置：提供 **纯无监督 Morozov 经典基线（`*_Unsup`，与神经 `US` 严格零标签对等）**、**双区代表道验证基线（`*_StratVal`，平缓 trace 600 + 断层 trace 300，严格移出 697 盲测道）** 与 **`[Oracle]` 理论上限** 三档透明对照。
2. **消除架构混杂与训练/推理 `GroupNorm` 域偏移**：
   - 将全部 2D `GroupNorm` 替换为逐像素通道归一化 **`ChannelLayerNorm`（仅沿通道维 $C$ 归一）**，彻底消除训练（128 道块）与推理（700 道全图）统计域偏移及跨道统计泄漏，并纳入 V0 单元测试强制核验（块/全图差异 $<10^{-5}$）。
   - 纳入严格零横向同构对照 `PCDL_1D_MatchedResBiGRU`（`Conv1d + ChannelLN + BiGRU + t_coord + 残差跳连`，V0 单测验证邻道扰动响应 $<10^{-6}$）。
3. **新增显式倾角对齐+相干门控架构 `PCDL_2D_DipWarpNet`**：
   - 摒弃易横穿断层的常规大空洞矩形卷积，显式将邻道 $x\pm 1, x\pm 2$ 沿观测倾角 $p(t,x)$ 微分插值对齐，再用相干度平方加权门控 $g(t,x) = c(t,x)^2 \cdot \sigma(\cdot)$ 控制横向融合——**数学保证在断层/低相干区（$c \to 0$）自动关闭横向混合并平滑退回同构 1D 残差分支**（V0 单测强制核验）。
4. **训练工程硬 Bug 全修**：
   - 空间分块每轮随机打乱 + 内部核心区损失掩码（屏蔽块边缘 16 道反射伪边界）；
   - 无监督模式新增 **Morozov 噪声底早停机制**（记录最接近估计噪声方差底的权重，杜绝盲目追低训练损失导致的 5 dB 噪声过拟合）；
   - 修复 `SS` 分支漏调 `sched.step()` 与单道交替过拟合，改为对称联合更新；
   - E1 含噪组改用无监督 Morozov 残差自动选 `lam_l1`（零真值泄露），修复 v1 固定 `lam_l1=0.25` 定标失误。
5. **物理建模两项实测修复 + UQ 消融分支**：
   - **数据驱动相干频带零空间软惩罚**：完全无监督地由相邻道相干信噪比 $\text{SNR}_{\text{coh}}(f) \ge 1$ 确定有效截止频 $f_{\max}$，仅对 $f > f_{\max}$ 带外频谱施加二次惩罚（不碰 $0\sim f_{\max}$ 有效带内信号）。
   - **实测主频参考基准**：E4 Volve 统一采用观测主频 $f_{\text{ref}} = f_{\text{dom}}$（经典法与神经法完全同口径），消除 Nyquist 基准导致的 `-8 ms` 系统相移。
   - **E3b/E3c 独立 UQ 消融分支**：保持主方法为严格单 $Q$ 物理约束，单列 `DipWarpNet_UQ_US`（3 点对数正态 $Q$ 集合 $\{0.85Q, Q, 1.15Q\}$ 边缘化物理损失），定量检验抗 `-20%` 低估 $Q$ 过补偿能力及 $Q$ 准确时的精度代价。

---

## 2. 预登记实验矩阵

- **E1（1D 稀疏 5 层，无噪 & 15 dB，$Q \in \{400,200,100,50,25\}$）**：对比 `Uncomp`、`ACS`、`ACI_1D_Tw_Unsup`、`ACI_1D_Tw_Oracle`、`PCDL_1D_US`（无监督自动选 `lam_l1`）。
- **E2（官方 Marmousi-II 700×1200，$Q=50$，15 dB 与 5 dB，3 独立种子 `20261224/25/26`）**：
  - 划分：trace 100 为 SS 训练标签，trace 300（断层核区）+ trace 600（平缓翼部）为 2 道分层验证集，其余 **697 道**严格盲测。
  - 全量 14 方法（零省略）：
    - 经典基线：`Uncomp`、`ACS`、`ACI_1D_Unweighted`、`ACI_1D_Tw_Unsup`、`ACI_2D_Tw_Unsup`、`ACI_2D_Dip_Tw_Unsup`、`ACI_2D_Dip_Tw_StratVal`、`ACI_1D_Tw_Oracle`、`ACI_2D_Dip_Tw_Oracle`。
    - 神经阶梯（全部 3 种子 `mean±std`）：`PCDL_1D_LSTM_US`（原文复现）、`PCDL_1D_MatchedResBiGRU_US`（严格 1D 同构对照）、`PCDL_2D_IsoSmooth_v2_US`（各向同性对照）、`PCDL_2D_StructNet_v2_US`（修 Bug 2D 膨胀网）、`PCDL_2D_DipWarpNet_US`（显式倾角门控网）、`PCDL_2D_DipWarpNet_SS`（平衡联合半监督）。
- **E3（稳健性与变 $Q$ 公平对决）**：
  - **E3b（$Q$ 误差 $Q \in \{40,45,50,55,60\}$ vs 真实 50，15 dB）**：对比 `ACI_1D_Tw_Unsup`、`ACI_2D_Dip_Tw_Unsup`、`PCDL_1D_MatchedResBiGRU_US`、`PCDL_2D_DipWarpNet_US`（单 $Q$）与 `PCDL_2D_DipWarpNet_UQ_US`（3 点 UQ 消融）。
  - **E3c（时空变 $Q(t,x) \in [45.9, 94.6]$，15 dB）**：常 $Q$ 失配 vs 精确分块变 $Q$，严格补齐同 $\mathbf{T}$ 权经典基线 `ACI_1D_Tw_ExactVarQ` 与 `ACI_2D_Dip_Tw_ExactVarQ`。
- **E4（北海 Volve F-11A 实测零泄露盲井，$f_{\text{ref}}=f_{\text{dom}}$，纯无监督）**：
  - 全量对比 `Uncomp`、`ACS`、`ACI_1D_Tw_Unsup`、`ACI_2D_Tw_Unsup`、`ACI_2D_Dip_Tw_Unsup`、`PCDL_1D_LSTM_US`、`PCDL_1D_MatchedResBiGRU_US`、`PCDL_2D_IsoSmooth_v2_US`、`PCDL_2D_StructNet_v2_US`、`PCDL_2D_DipWarpNet_US`。

---

## 3. 预登记严格裁决与止损门控（V0–V6，冻结后严禁修改）

| 门控 | 名称 | 精确通过判据 |
| :--- | :--- | :--- |
| **V0** | 物理、同构与门控单测 | 全部单测通过：$\mathbf{L}_\infty=\mathbf{I}$、复矩阵等价、ChannelLN 块/全图零域偏移（$<10^{-5}$）、Matched1D 零横向泄漏（$<10^{-6}$）、DipWarpNet 在 $c=0$ 精确退回 1D（$<10^{-6}$）、OOB 频域损失与倾角损失 `gradcheck` 通过、同 $\mathbf{T}$ 权经典 2D DCT-II 精确解验证。 |
| **V1** | E1 无监督自动定标 1D | E1 含噪 15 dB 上无监督自动选参 `PCDL_1D_US` 在至少 4/5 档 $Q$ 优于 `ACS` 且 $Q=25$ 优于 `ACI_1D_Tw_Unsup`（记录与 `ACI_1D_Tw_Unsup` 全 5 档差值）。 |
| **V2** | 剥离混杂后的净横向增益 | E2 3 种子均值上，主推 2D 无监督模型（从 `DipWarpNet_US` / `StructNet_v2_US` 按 15+5 dB 均值选出）在 15 dB 与 5 dB 盲测 697 道均高于严格同构 1D `PCDL_1D_MatchedResBiGRU_US`（$\Delta > 0$），且 **15 dB 与 5 dB 断层核区均不退化**（$\Delta_{\text{fault}} \ge 0.0\text{ dB}$）。 |
| **V3** | **核心止损线：击败同 $\mathbf{T}$ 权无监督经典 1D/2D** | E2 3 种子均值上，主推 2D 无监督模型在 **15 dB 与 5 dB** 的盲测 697 道全段与深层窗（600–1200 ms）均高于全部 3 个公平无监督同 $\mathbf{T}$ 权经典基线（`ACI_1D_Tw_Unsup`、`ACI_2D_Tw_Unsup`、`ACI_2D_Dip_Tw_Unsup`），且 15/5 dB 深层 OOB 能量比均 $\le 3.0\times$ `ACI_1D_Tw_Unsup`。**若 V3 未通过，则明确给出神经 2D 路线止损/窄边界裁决。** |
| **V4** | 3 种子断层保真（胜过各向同性） | E2 3 种子均值上，`PCDL_2D_DipWarpNet_US` 在 15 dB 与 5 dB 断层核区均高于 `PCDL_2D_IsoSmooth_v2_US` 至少 `+0.30 dB` 且超过 1 倍合并标准差。 |
| **V5** | Q 误差 UQ 消融与变 Q 公平对决 | (a) E3b 在 `-20%` $Q=40$ 上 `DipWarpNet_UQ_US` 较单 $Q$ `DipWarpNet_US` 提升 $\ge +1.0\text{ dB}$；(b) E3c 精确变 $Q$ 下主推 2D 无监督高于同 $\mathbf{T}$ 权经典 `ACI_1D_Tw_ExactVarQ` 与 `ACI_2D_Dip_Tw_ExactVarQ`。 |
| **V6** | Volve 实测带外纯净与无退化 | E4 零井标签运行下，主推 2D 无监督同时满足：① 深层谱质心 `> Uncomp`（确为拓频而非低通）；② `oob_growth_vs_obs < 2.0x`；③ `|well_lag_ms| <= 4 ms` 且 `well_L0 >= Uncomp - 0.02`。 |
