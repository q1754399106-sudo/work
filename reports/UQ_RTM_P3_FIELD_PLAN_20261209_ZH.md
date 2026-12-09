# UQ-RTM P3 多工区实测证据扩展预登记方案 (`uq_rtm_p3_field_20261209`)

- **目标**：在 P2 已冻结闭环（`uq_rtm_p2_geophysics_20261207`，`7/9 PASS`、单条 Volve OBC 电缆 `dline=5081`、`2` 口井 `F-5/F-14`）之外，不改动任何历史冻结目录，新增**跨盆地、跨采集观测系统（固定海底 OBC 平行电缆 + 移动拖缆端放）、多口独立盲井与多口 VSP Q 井**的 100% 实测证据。
- **隔离原则**：全部历史目录（`P0/P1/P2/20261126/20261117` 及 `D:\tmp_uqrtm_p1/p2_*`）严格只读；大体积 SEGY 与临时波场缓存全部置于 `D:\tmp_uqrtm_p3_field_20261209\`；代码/测试/JSON/图件位于本目录；运行前锁定 `PRE_RUN_HASHES.txt`。
- **数据来源与许可归属**：
  1. **Volve OBC / VSP / 测井**：Equinor ASA Volve Data Village（Equinor Open Data License）。
  2. **Mobil AVO Viking Graben Line 12**：Public Domain；引文 Keys, R. G., & Foster, D. J. (1998), *SEG Open File Publications No. 4*, 1–12, `doi:10.1190/1.9781560802082.ch1`（Zenodo `23481108` / HuggingFace 镜像）。
  3. **Viking Graben 初始速度模型 `viking_initial_vp_12.5m.npy`**：Copyright 2026 Shaowen Wang，**CC BY 4.0**（0–1.2 km 初至层析 + >1.7 km Wells 4 & 5 平滑速度趋势 + 350 m 海水 `1485.6 m/s`；**注意透明披露**：>1.7 km 背景速度使用了 Wells 4 & 5 平滑趋势，但盲 `Q_eff` 估计严格零井泄漏）。
- **核心算法与 P2 红队审查修正继承**：
  - 直接只读复用 `uq_rtm_p2_core.m`（不修改 P2 任何字节）。
  - 在全部 3 条新增实测测线上**正交并列对比 5 种几何**：`DSA_Str (str)`、`SoftDSA_Str (sstr)`、**`SoftDSA_Str_Cone18 (sc18)`**、`DSA_Bent_v2 (b2)`、`SoftDSA_Bent_v2 (sb2)`，并在 `str/sstr/sc18/sb2` 上全部计算**严格独立半数据集**（`P1/P2` 成对与 `Odd/Even` 阵列，各自独立 `EBv2` + `PSAE`）分半重复性。
  - **端放拖缆接收端 eikonal 延拓修正**：`build_dsa_str_ex` / `build_dsa_bent_v2` 原本按炮点范围 `xs_sort` 插值接收端 `F_ts`，对端放拖缆（`gx < min(sx)`）会产生截断误差；P3 前置 `n_pad` 个接收端扩展 eikonal 列（`100 m` 间距覆盖 `[min(gx), min(sx)]`）后切片，零改动复用 `uq_rtm_p2_core.m` 且完全消除截断（由 `T1/T2` 数值单测验证）。
  - 所有报告表格严格零省略、由原始 JSON 导出，必含 `R²`、`R0_Eq` 基线、`s20` 截断 vs 贝叶斯 `α=0.5` 阶梯边际占比、`L0 + lag + trunc`，以及每表下方的“反超主推 / 恶化项核查”行。

## 工作包清单

| 工作包 | 实测数据与几何 | 网格 / 频带 / PPW | 核心输出 |
|---|---|---|---|
| **F-WP1** | **7 口北海实测声波/密度井**（Volve `F-1A/F-1B/F-11A/F-5/F-14` + Viking `Well 4/5`）+ **4 口独立 VSP Q 井**（Volve `F-15A` + Viking `well4/5/7.Q`） | Backus `1 ms / 2 ms` 双程时 + `10 m` 深度 | 实测 Walden–Hosken 蓝反射指数 `β_c`、深浅差 `Δβ_c`、VSP 透射/区间 Q、与 P2 `Q̂_eff` 闭式对账 |
| **F-WP2A** | **新增第 3 口盲井 `15/9-F-11A`**（`0.10 m` LAS，距 `dline=5081` 最近 `1 m`）在只读 `dline=5081`（`4–25` & `4–45 Hz`）零-LU 盲评 | 复用冻结 P1/P2 缓存 | 全井段（`2400–3040 m`）与近线段（`|dCL|≤250 m`）全方法井震相关 |
| **F-WP2B** | **Volve 第 2 条平行 OBC 电缆**（`seq079`, `sline=5079`, `dline=5065`, `248` 炮，接收缆横移 `398.2 m`，中点横移 `199.1 m`，`dy=340.5 m` 宽方位/侧偏测试） | `dx=10.0 m`, `401×671`, `4–25 Hz` (`df=0.25 Hz`, `85` 频, `PPW=5.92`) | 5 几何 3 矩偏移、盲 `Q_eff` + 8 块空间 CV + `P1→P2` CV、独立分半 HF、多 Q 扫描、`FreqNormLap` 消融、3 口井（`F-5/F-14/F-11A`）标定、与 `dline=5081` 跨缆一致性 |
| **F-WP3A** | **Viking Graben Line 12 窗口 A（@ Well 4, CDP 808, `x=11706 m`）**（移动端放拖缆，`off=[-3237..-262] m`，水深 `350 m`） | `dx=8.0 m`, `474×799`, `8–35 Hz` (`df=0.25 Hz`, `109` 频, `PPW=5.31`, `32°` 内无假频至 `56.1 Hz`) | 同上全套指标 + `Well 4`（`1012–3114 m` 与 `2200–3114 m`）标定（含 `±150 m` 与极性诊断） |
| **F-WP3B** | **Viking Graben Line 12 窗口 B（@ Well 5, CDP 1572, `x=21256 m`）**（与窗口 A 间隔 **`3,550 m`**，零共享炮/道/CMP，含 `2650–3150 m` 低速超压页岩） | `dx=8.0 m`, `534×799`, `8–35 Hz` (`df=0.25 Hz`, `109` 频, `PPW=5.31`) | 同上全套指标 + `Well 5`（`deepAI 3184–3762 m`、`upperVP`、`blk`）标定 |

> **实测边界条件预先说明**：(1) Volve `dline=5065` 存在 `340.5 m` 炮检横偏（2D 近似下 `z=2800 m` 处 3D 时差约 `5.2 m`，`z=1200 m` 处约 `12.0 m`）；(2) Viking Graben Line 12 存在未压制的自由表面海底多次波（周期 `~0.471 s`），且原始地震为因果气枪子波（`FarField.dat` 采样率文档存在歧义，故不作未证实反褶积，统一采用零相位余弦窗 + `PSAE` 锚点均衡，井震标定同步报告 `±30/±80/±150 m` 及极性诊断）。

## 预登记机械裁决门控 (`scripts/judge_p3_field.py`，显式浮点容差 `1e-12`，零 `== 0.0`)

1. **`P3_G0_Integrity_Hashes_And_Disjointness`**：P3 & P2 `PRE_RUN_HASHES.txt` 全量精确匹配；MATLAB `test_p3_selftests.m` 全通过；Viking SHA-256 全匹配；`viking_w4` 与 `viking_w5` 物理间隔 `≥ 1000 m` 且零共享炮。
2. **`P3_G1_WellVSP_7Wells_4VSP_Synthesis`**：7 口声波/密度井 + 4 口 VSP Q 井全部解析；蓝反射闭式转换与 P2 `est_q_eff_spectral_ratio` 误差 `< 1e-6`；`6–45 Hz` 汇总 `β_c` 中位数有限。
3. **`P3_G2_Volve5065_ZeroClip_And_BlindQ`**：`max ovb_clip ≤ 1e-4`；`n_eff(sb2)/n_eff(str) ≥ 1.0`；盲 `Q̂_eff_ols ∈ [30, 600]` 且 `beta_ols < 0`；`G_HF(UQWSym20) ≥ 1.05x`；8 块空间 CV 拉平率 `≥ 40%`。
4. **`P3_G3_Volve5065_Smile_And_IndepSplitHalf`**：`Smile_Frac(sb2_UQWSym20) < 0.50 * Smile_Frac(RAW_R0)` 且 `≤ 0.15`；独立半数据集 `paired HF (18–24 Hz, m=0.6, Q=120)` 满足 `UQWSym20 ≥ W1b20`、`> W1b`、`> IQ70`。
5. **`P3_G4_Volve_Blind_F11A_NonDegradation`**：`dline=5081 4–45 Hz` 盲 `Q̂_eff` 下，`F-11A` 近线交叉段（`|dCL| ≤ 250 m`, `±30 m`）`sb2_UQWSym20 − sb2_W1b ≥ -0.02`。
6. **`P3_G5_VikingW4_TowedStreamer_BlindQ_And_HF`**：`PPW ≥ 5.25`、`max ovb_clip ≤ 1e-4`、`Smile(sb2) < Smile(RAW_R0)`、`beta_ols < 0`、`G_HF(Q=100) ≥ 1.20x`、独立半数据集 `paired HF (24–34 Hz, m=0.6, Q=100)` 满足 `UQWSym20 ≥ W1b20`、`> W1b`、`> IQ70`。
7. **`P3_G6_VikingW5_TowedStreamer_BlindQ_And_HF`**：同 `P3_G5` 门控施加于空间独立的窗口 B（`Well 5`）。
8. **`P3_G7_Orthogonal_Cone18_vs_BentV2_FieldCheck`**：3 条新增实测测线上，`SoftDSA_Bent_v2_UQWSym20` 相对 `SoftDSA_Str_Cone18_UQWSym20` 至少 `2/3` 满足 `HF ≥ -0.01` 且 `Smile ≤ +0.02`（同时如实报告每条测线的精确胜者，不隐藏 `Str` / `Str_Cone18` 反超）。
