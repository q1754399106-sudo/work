# UQ-RTM P3 审稿大修补算与前瞻验证预登记方案 (`uq_rtm_p3_rev_20261209`)

- **隔离原则**：全部历史冻结目录（`uq_rtm_p1_geophysics_20261202`、`uq_rtm_p2_geophysics_20261207`、`uq_rtm_p3_field_20261209`）及历史缓存**严格只读零改动**；所有新建脚本、单测、结果 JSON 与报告位于 `uq_rtm_p3_rev_20261209/`；大体积二进制与波场缓存位于 `D:\tmp_uqrtm_p3_rev_20261209\`。
- **锁定顺序（严禁窥探前瞻窗口）**：本方案与全部 Part A / Part B 脚本及单测在运行 `prep_viking_wc.py` 读取任何 `viking_wc` 地震振幅样本**之前**完成编写、通过 `test_p3_rev_selftests.m` 自测，并写入 `PRE_RUN_HASHES.txt`（SHA-256 冻结）。
- **事后复核 vs 前瞻验证边界声明**：
  - **Part A（基于现有 P1/P2/P3 冻结缓存的零 Helmholtz LU 补算）**：属于针对大修审稿意见 #1–#5 的**事后补充复核（非原 P3 预登记确认）**；原 P3 机械裁决（`p3_field_verdict.json`，6/8 通过，失败项为 `P3_G3` 与 `P3_G6`）原样保留。
  - **Part B（Mobil AVO Viking Graben Line 12 西段前瞻窗口 `viking_wc`）**：在 `ID-Rule v1.0` 规则、窗口坐标与全部成像参数通过 `PRE_RUN_HASHES.txt` 锁定后执行的一次性**前瞻盲测**（此前仅读取 SEG-Y 道头坐标以确认隔离度与覆盖次数，零振幅样本读取）。需同时明示边界：`viking_wc` 仍位于 **Viking Graben Line 12 同一测线**且窗内无声波测井，检验的是**同线前瞻盲判与补偿决策规则**，不作为“第 3 个独立盆地/采集工区”外推。

---

## 1. 审稿意见与工作包映射

| 工作包 | 对应审稿意见 | 核心内容与输出 JSON |
|---|---|---|
| **R-WP1 (Part A1)** | #1 逐块绝对斜率与 CV 泄漏；#2 `1/Q` 理论方程与可辨识性 | (a) 全量 3 条 P3 测线的**原报有符号均值改善** vs **逐块绝对斜率改善** vs 改善块数（含同限幅 `UQW1b20`、`UQW1b20_MU`、`UQWSym20_MU`）；(b) **严格折内 8 块空间 CV**（每折仅用 7 个训练块重估浅层均衡 `W_psae1` 与 EBv2 收缩权重 `w_eb(f)`，且 `box_pow` 在训练区与留出块内部严格隔离，零跨缝平滑泄漏；同时透明披露 `dip` 与 `mu` 仍源自全线 `I_raw_sum` / eikonal）；(c) 全部 5 组历史实测窗口（`volve5081 4–25/4–45 Hz`、`volve5065`、`viking_w4`、`viking_w5`）的**未截断 `1000/Q`**、折内刀切 `95% CI`、频域 Newey–West HAC `95% CI`（`L=4, L=10`）与 Huber-IRLS 诊断，并应用 `ID-Rule v1.0` / `v1.0b` / `EB-Shrink`。→ `results/rev_a1_strict_cv_and_id.json` |
| **R-WP2 (Part A2)** | #3 两参数混淆拆解；固定 `σ_Q` vs 资料估计 `σ̂_Q` 决定性对照 | (a) 同限幅 `s20 (20 dB)` 两步单因素拆解：`R0_Eq → W1b20 (σ=0, α=0) → UQW1b20 (0.447, 0) → UQWSym20 (0.447, 0.50)`，外加均值无偏对照 `UQW1b20_MU` 与 `UQWSym20_MU`（说明 `σ=0` 时 `α` 在 `uq_tab_rel` 中恒等消去）；同步报告 `m=0.6` 与 `m=1.0` 同口径 `G_HF`、斜率、`Res_Cen`、`Smile_Frac` 及 `m ∈ [0.5, 2.5]` 扫描的等增益前沿；(b) **固定 `σ=0.447` vs 仅用训练数据估计的 `σ̂_se`（均值相对 SE）与 `σ̂_pred`（预测性伪值相对 SD）**（同 `α ∈ {0, 0.50}`、同 `mean_unbiased ∈ {false, true}`、同 `s20` 限幅）：① 3 条实测线严格 8 块 CV 逐块配对差值与 `P1→P2` 独立分半对照；② 2,000 次受控合成蒙特卡洛（5 种体制：白谱窄/宽/零 `Q` 方差、北海 7 井尺度蓝/红反射率漂移 `Δβ_c ~ N(0, 0.6²)`、W5 类似弱衰减+周期 `0.471 s` 海底多次波），报告名义 95% 区间覆盖率、规则触发率及含噪图像 `rel_L2`/`CC`/斜率 MAE；③ 复用 P2 `Marm2_ScalarQ` 与 `Marm2_SpatialQErr` 4-SLS GSLS-FD 缓存（零反演犯罪真值参考图 `I_ref_lap`）评估多 `σ` 信号保真度，并并列引用 P2 原 5-seed 含噪全量单因素表。→ `results/rev_a2_factorial_and_sigmaq.json` |
| **R-WP3 (Part A3)** | #4 井震标定固定配准、深度误差与自相关校正区间 | 用独立校准井/段在基线 `SoftDSA_Bent_v2_R0_Eq` 上估计配准参数（冻结 `(lag_cal, pol_cal)` 为主口径，补充冻结 `(lag_cal, φ_cal)` 常相位校准），对**全部方法施加完全相同的配准**后在盲段报告：有符号零时移 `L0`、固定配准有符号相关、强反射前 3 峰值深度误差 `Δz` 及 MAE、考虑深度自相关的**移动块自助法（MBB, `B=2000`, `L_blk ∈ {40, 60, 80} m`）配对差值 95% CI**（相对 `R0_Eq`、`W1b20`、`W1b`）；宽窗自由滞后最优值仅保留为诊断列。校准→盲评划分：(i) Volve `5081 (4–25 & 4–45 Hz)` 与 `5065 (4–25 Hz)`：`F-5 + F-14` 联合校准 → 盲第 3 井 `F-11A`（另附 `F-11A` 子带 `[4–15, 10–25, 18–32, 25–42] Hz` 相关拆解解释宽/窄带分化）；(ii) Viking `W4`：浅段 `1016–2200 m` 校准 → 深段目标 `2208–3112 m`（`VG4_res`）；(iii) Viking `W5`：浅段 `1000–2672 m`（`VG5_upperVP`）校准 → 深段 `3192–3760 m`（`VG5_deepAI`，不翻转测试集极性）。显式披露 Viking `>1.7 km` 初始速度含 Wells 4/5 平滑趋势（盲性仅覆盖 `Q` 估计）。→ `results/rev_a3_fixed_reg_welltie.json` |
| **R-WP4 (Part B)** | 优先修订项 #2：未触碰窗口前瞻验证 `ID-Rule v1.0` | 在 **`viking_wc`**（`x ∈ [1500, 7500] m`, `z ∈ [0, 3400] m`, `dx = 8.0 m`, `474×799`, `8–35 Hz`, `df = 0.25 Hz`, `109` 频, `sx ∈ [3300, 7480] m`, `160` 炮, `fldr [6, 165]`, `cdp [64, 454]`, 与 `viking_w4 [8700, 14700]` 隔离带 **`1,200 m`**、与 `viking_w5` 隔离带 **`10,750 m`**、零共享炮/道/CMP）上运行单几何 `SoftDSA_Bent_v2 (sb2)`，**沿用与 `viking_w4` 完全相同的深度窗**（`z_mute=400`, `anc_z=[900, 1500]`, `ovb_z=[1500, 2200]`, `res_z=[2200, 3100]`）与平移后的核心横向窗 `anc_x = res_x = [3100, 5900] m`（`2,800 m` 全满覆盖核心）。按冻结 `ID-Rule v1.0` 执行盲判并同时记录 `R0_Eq`（零补偿）、`W1b20`、`UQW1b20`、`UQW1b20_MU`、`UQWSym20`、`UQWSym20_MU`、`UQW1b`、`UQWSym`、`W1b`、`IQ70`、`PH` 在门控方案、`EB-Shrink`、未门控截断 `Q_eff` 及标称 `Q=100` 下的全量指标、严格折内 8 块 CV 逐块绝对斜率、固定 vs 训练估计 `σ̂_Q` 以及独立分半 HF 相关。→ `results/rev_b_viking_wc_prospective.json` |
| **R-WP5** | #5 结论去“6/8”化与逐条回复 | 按实际验证单元重构 `RESULTS_ZH.md`（由脚本直接从原始 JSON 零省略渲染并执行自动化红队审计 `AUDIT_ERRORS=0`），撰写非防御性逐条回复 `REBUTTAL_ZH.md`，并同步归档至 GitHub `q1754399106-sudo/work`。 |

---

## 2. 预登记对数谱比模型与可辨识性决策规则 (`ID-Rule v1.0`)

在浅层锚点对数线性均衡 \(W_{\mathrm{PSAE1}}(f) = \exp(-\hat{b}_{\mathrm{anc}}(f - f_{\mathrm{mid}}))\) 后，定义深浅层对数谱比残差观测方程：
$$\ln S_{\mathrm{res,eq}}(f) = c_0 - K\,\eta\,f + \Delta R_{\log}(f) + \varepsilon(f), \qquad \eta \equiv \frac{1}{Q_{\mathrm{eff}}}, \qquad K \equiv \pi \Delta t^*_{\mathrm{ref}} Q_0 > 0$$
- **资料约束项**：在拟合频带 \([f_{\mathrm{lo}}, f_{\mathrm{hi}}]\)（Volve 4–25 Hz 为 `[6, 23] Hz`，Volve 4–45 Hz 为 `[6, 38] Hz`，Viking 8–35 Hz 为 `[10, 34] Hz`）上，数据直接约束的是总线性斜率 \(\beta = -K\eta + \beta_{\Delta R} + \beta_\varepsilon\)，而非单独的本征衰减 \(\eta\)。
- **先验依赖项**：\(\Delta R_{\log}(f) = \ln |R_{\mathrm{res}}(f)| - \ln |R_{\mathrm{anc}}(f)|\) 为深浅层反射率谱差（默认白谱差先验 \(\mathbb{E}[\Delta \beta_c] = 0\)）。
- **残差项**：\(\varepsilon(f)\) 包含未压制自由表面多次波（如 Viking `~0.471 s` 周期、`~2.12 Hz` 频谱陷波）、薄层调谐、3D 侧偏残差与有限覆盖偏移噪声，导致相邻频率点高度自相关。
- **未截断报告口径**：所有估计与置信区间一律在 \(\eta\)（单位 `1000/Q`）上保留未截断数值报告；物理内点边界设定为 \([\eta_{\min}, \eta_{\max}] = [1/600, 1/30]\)（即 `1000/Q ∈ [1.6667, 33.3333]`）。

### `ID-Rule v1.0`（主规则，运行 `viking_wc` 前冻结）
仅当以下 **4 项条件同时满足**时，判定为 **`IDENTIFIABLE`** 并使用 \(\eta_{\mathrm{use}} = \hat{\eta}_{\mathrm{OLS}}\)；否则判定为 **`UNIDENTIFIABLE`**，**主动作置 \(\eta_{\mathrm{use}} = 0\)（\(Q_{\mathrm{use}} = \infty\)，关闭振幅与频散 Q 补偿，退回 `R0_Eq`）**：
1. **`C1`（物理衰减符号）**：全带 OLS 斜率 \(\hat{\beta}_{\mathrm{OLS}} < 0\)（即未截断 \(\hat{\eta}_{\mathrm{OLS}} > 0\)）；
2. **`C2`（严格非触界内点）**：\(\eta_{\min} < \hat{\eta}_{\mathrm{OLS}} < \eta_{\max}\)（`1.6667 < 1000/Q < 33.3333`）；
3. **`C3`（严格折内横向块刀切 95% CI 严格大于零）**：在 `B` 个等宽连续横向区块（全窗口 `B=8`，\(t_{7,0.975}=2.364624\)；8 块 CV 训练折内嵌套 `B=7`，\(t_{6,0.975}=2.446912\)）上，逐折仅用剩余 `B-1` 块重估 `W_psae1` 与 `β_OLS`，要求 \(\hat{\eta}_{\mathrm{JK}} - t_{B-1, 0.975}\,\mathrm{SE}_{\mathrm{JK}}(\hat{\eta}) > 0\)；
4. **`C4`（稳健回归符号一致）**：Huber-IRLS 未截断斜率 \(\hat{\beta}_{\mathrm{Huber}} < 0\)。

### 同步记录的次级对照规则（不替代主规则）
- **`ID-Rule v1.0b`（叠加频域自相关检验）**：在 `C1–C4` 基础上额外要求频域 Bartlett 核 Newey–West HAC（滞后 `L = 4` 频点 = `1.0 Hz`）95% CI 下界 \(> 0\)（同时另列 `L = 10` 频点 = `2.5 Hz` 以跨过 Viking `~2.12 Hz` 多次波周期作为诊断）。
- **`EB-Shrink`（连续经验贝叶斯保守收缩）**：\(\eta_{\mathrm{shrink}} = \max\!\big(0, 1 - \mathrm{SE}_{\mathrm{JK}}^2 / (\hat{\eta}_{\mathrm{JK}}^2 + 10^{-18})\big) \cdot \max(\hat{\eta}_{\mathrm{JK}}, 0)\)，若 `η_shrink < 1e-6` 则退回零补偿 `R0_Eq`。

### 资料估计不确定度宽度 \(\hat{\sigma}_Q\)（仅用训练集，零调参）
- `sig_fixed = 0.447`（原 P1–P3 固定先验宽度）；
- `sig_hat_se = clip(SE_JK / max(eta_JK, 1e-12), 0.0, 1.0)`（全局标量 `1/Q` 均值的 Delta 法相对标准误）；
- `sig_hat_pred = clip(sqrt(B_tr + 1) * SE_JK / max(eta_JK, 1e-12), 0.0, 1.0)`（考虑单块空间离散与均值估计方差的预测性相对标准差）。

---

## 3. 前瞻窗口 `viking_wc` 预登记评估准则（`REV_G0–REV_G4`，机械判别、原样报告）
- **`REV_G0`（完整性与隔离）**：`P1 (11/11)`、`P2 (13/13)`、`P3 (10/10)` 与 `P3-Rev` 全部 `PRE_RUN_HASHES.txt` 精确匹配；`test_p3_rev_selftests.m` 全通过；`viking_wc` 原始 SHA-256 精确匹配；与 `viking_w4`、`viking_w5` 物理隔离带 `≥ 1000 m` 且共享炮数 `= 0`。
- **`REV_G1`（`viking_wc` 数值质量）**：`PPW ≥ 5.25`；`max_ovb_clip ≤ 1e-4`。
- **`REV_G2`（`viking_wc` 前瞻门控决策安全性）**：在严格折内 8 块留一空间 CV 中，经冻结 `ID-Rule v1.0` 门控后的 `UQWSym20` 与 `W1b20` 的**逐块平均绝对斜率**不劣于未补偿基线 `R0_Eq`（即 `mean|slope_gated| ≤ mean|slope_eq| + 1e-4`；若判定 `IDENTIFIABLE` 则验证其是否实际减小多数区块绝对斜率；若判定 `UNIDENTIFIABLE` 则验证退回零补偿是否避免类似 W5 的系统性斜率恶化，并与未门控截断 `Q_eff` 并列对比）。
- **客观呈现承诺**：无论 `viking_wc` 最终判定为 `IDENTIFIABLE` 还是 `UNIDENTIFIABLE`、无论固定 `σ=0.447` 还是资料估计 `σ̂_Q` 表现更优、无论固定配准井震改善还是退化，全部原始结果均 100% 如实汇报，严禁事后修改门槛或重选窗口。
