# 路线 1 v3 精准修复预登记方案：`rnpe_bayesq_v3_closure_20261208`

> **文档状态**：运行前冻结预登记方案（SHA-256 锁定于 `PRE_RUN_HASHES.txt`）。所有历史目录（`rnpe_qest_gate0_20261207`、`bayes_q_rtm_coupling_20261207`、`fk_diff_qcomp_gate0_20261202`、`uq_rtm_*`、`volve_avo_*`、`D:\ChatGPT\研究`、`D:\tmp_uqrtm_*`）全程保持 **100% 只读零改动**。  
> **严格遵循科研诚信六条铁律**：全量零省略机械导出、代码精确行号逐一核查、阶梯边际归因与统计克制、FAIL-First 直述（严禁事后改门槛或洗白失误）、异常定量定位、独立自动化审计（`AUDIT_ERRORS=0`）与对称优劣声明。

---

## 1. 背景与待修的三项精确根因（承接两轮 2026-12-07 预登记实验）

前两轮严格预登记实验（均已归档至 GitHub `q1754399106-sudo/work` `main`）已完成路线 1 最小证伪与 `v2` 初版修复，并精确定位了 3 项硬伤：

1. **`rnpe_qest_gate0_20261207`（commit `a235f0c`，WP-A `0/6 FAIL`，WP-B `B1/B2 FAIL`）**：
   - 证实 `RNPE_DR_v1` 在 `T2` OOD 均值上优于 `Bayes_StudentT_SR_v1`（`5.60 vs 6.35`），且 Ward Spike-and-Slab 在未见 `T2g`（`P=0.98–0.99`）与实测 Volve `T5`（将崩溃的 `NPE_DR_v1 Q=29–47` 拉回 `60–263`）上有效防崩溃；但 `T3` 盲 Volve 上 `Bayes_StudentT_SR_v1 (4.24)` 优于 `RNPE_DR_v1 (5.37)`，且 `T2c` 薄层调谐偏低、`T4 Q=∞` 边界均值偏置损失 `-10.57 dB`。
2. **`bayes_q_rtm_coupling_20261207`（commit `01ca782`，`2/7 PASS / FAIL`）**：
   - **根因 1（`Fix 1` 宽截距共线性）**：将 $\sigma_{a_0}$ 放宽至 `2.0 s⁻¹` 且在 `RNPE_DR_v2` 中丢弃 `alpha_loc`（等价于 $\sigma_{a_0}=\infty$），虽通过 `G1`（`T2c` 降 `-29.8% / -32.6%`），但在窄带 `[10.5, 55.5] Hz` 引入严重 $(a_0, \eta, c_2)$ 共线性，导致 `T3` 盲井从 `4.24 / 5.33` 退化至 `12.41 / 8.01`，`T5` 实测全部下移至 `Q=26–52`（`G2 FAIL`）。
   - **根因 2（`Fix 2` 弱/零衰减通带噪底误判）**：`estimate_inband_noise_v2` 在横向不相干道块（`M=8`）中直接取 `[42, 54] Hz` 下四分位功率作噪底。当 $Q=\infty / 120 / 200 / 300$ 时，25 Hz Ricker 信号在 `50 Hz` 仍高于 `25 dB` 白噪 `~11 dB`，导致 `sigma_n_blind` 被高估数倍、`T4 Q=∞ NoGate` 高频被 Wiener 压碎至 `HF_45_75 = 0.43`（`ΔSNR = -11.31 / -11.46 dB`），且 `T3c (Q=120)` 从 `5.38` 恶化至 `9.99`。
   - **根因 3（`Fix 3` 1D/2D 门控跨尺度失配）**：1D 下宽 $\sigma_{a_0}=2.0$ 叠加硬截断 `Hard95` 导致 `T1` 弱衰误关机（`-2.60 / -2.01 dB`，`G3 FAIL`）；2D RTM 成像域（`227 / 362` 道）沿用 1D 经验硬下限 `se_b ≥ 0.15`（`estimators_v2.py:304, 472`），将 `JK_SE = 0.365 / 0.470` 的 `8.2σ / 9.2σ` 显著衰减虚高为 `σ_η = 3.07 / 2.94`，致 `Hard95` 误关机（`p_act = 0.589 / 0.805 < 0.95`，`G5 FAIL`）。

---

## 2. v3 三项第一性原理修复（1D 与 2D 分离配置，零历史修改）

### 2.1 `Fix-A`：悬崖感知自适应噪底估计 `estimate_noise_v3` + 有界神经 SNR（`SNR_CAP_V3 = 200.0`）
- **高切悬崖自动检测（完全盲测，零真值/零 Volve 调参）**：在浅中窗合并谱 `P_01` 上检验 `[85, 120] Hz` 是否为真实平稳白噪平台：① `p_oob >= 5e-6 * p_peak`；② `[80, 118] Hz` 对数平滑斜率 `|d log P_sm / df| <= 0.065 /Hz`；③ `p_oob >= 0.25 * median(P_01[68..82])`。三者同满足时直接采用逐窗 `[85, 120] Hz` 10% 截尾均值（对所有 $Q \in [10, \infty]$ 无偏且零信号泄漏）。
- **高切触发后严格仅读通带内 `f <= f_safe = min(56.0, f_cliff - 4.0)`（完全忽略死阻带 `[60, 125] Hz`）**：
  - 若横向相干（倾斜不变互谱幅值相干 `mean_coh_mag > 0.25`，如实测 Volve 剖面）：采用**相位/倾角不变互谱残差** `max(P_sm - |C_sm|, 0)`（有限样本偏差修正后取有效通带 25% 分位）。
  - 若横向不相干（如独立合成 `T2h`）：在 `[38, f_safe]` 内寻找平坦噪底平台（`|d log P_sm / df| <= 0.09 /Hz`）；若整个 `[38, f_safe]` 仍呈显著指数下降（`d log P_sm / df < -0.09 /Hz`，即**高 $Q$ + 高切滤波**场景），则拟合非负两项尾谱 `P(f) ≈ c·exp(b·f) + N_0`（受 `[DYN_FLOOR * p_pk, 0.25 * p_tail_min]` 约束），避免把未衰减 Ricker 有效信号误减为噪声。
- **有界神经 SNR 特征**：`s[17], s[18]` 使用 `log1p(min(snr, 200.0))`（上限 `5.30`），消除 `v1` 阻带归零导致的 `s[17..18]=9.21` 坐标爆炸。

### 2.2 `Fix-B`：1D 紧/重尾截距先验与保留 `alpha_b` 的 `RNPE_DR_v3`（解除共线性）
- **经典向量化 `BayesStudentTSR`（精确双精度 `<1e-13` 对齐标量版，提速 ~15×）** 并列评测三类截距先验：
  - `Bayes_StudentT_SR_v3_tight`（预登记主经典对照）：$a_0 \sim \mathcal{N}(0, 0.35^2)$；
  - `Bayes_StudentT_SR_v3_ht`（重尾对称对照）：$a_0 \sim \text{Student-}t(\nu=2, s=0.35)$；
  - `Bayes_StudentT_SR_v3_ss`（稀疏跳跃对照）：$a_0 \sim 0.85\,\mathcal{N}(0, 0.25^2) + 0.15\,\mathcal{N}(0, 1.50^2)$。
- **神经 `NPE_DR_v3` / `RNPE_DR_v3`（2 参，100% 合成零泄漏训练）**：
  - 保留**未去均值** `alpha_b`（`s[0:11]`）以锁定 $(a_0, \eta, c_2)$ 可辨识性；
  - 保留 `bw_shift_Hz_per_s`（`s[16]`）替代易受深层强 Chalk 反射污染的 `env_decay`（Volve 实测 `-0.78 /s`）；
  - 使用 `estimate_noise_v3` 的有界 `logSNR`（`s[17:19]`）；
  - 训练深度增益采用**混合先验**（`75%` 紧高斯 $g \sim \mathcal{N}(0, 0.35^2)$ + `25%` 稀疏跳跃 $g \sim \mathcal{U}[-1.4, +1.4]$）；**严格排除**高切滤波（`T2h1/T2h2/T2h3` 100% 严格未见 OOD）、窄带尖峰（`T2g` 100% 严格未见 OOD）及任何 Volve/SEGY/VSP 数据。
- 同时保留 1 参 `NPE_Clean_v3` / `RNPE_Clean_v3` 与**全部只读冻结 `v1`、`v2` 对照**（共 **17 个前端方法全量零省略**）。

### 2.3 `Fix-C`：1D/2D 尺度分离零假设门控（`Ramp75_92` + 2D `JK_SE` / `EB` `Hard95`）
- **1D（`M=8` 道块）**：并列汇报全部 **5 类门控**（`NoGate`, `Hard90`, `Hard95`, `SoftProb`, `Ramp75_92`）。预登记 1D 主门控为 **`Ramp75_92`**：令 $p_{\text{act}} = P(\eta > 1.5 \mid s)$，平滑权重 $w = \text{clip}((p_{\text{act}} - 0.75)/(0.92 - 0.75), 0, 1)$；当 $w \le 0$ 时精确回退 $Q=\infty$（零退化），否则 $\eta_{\text{use}} = w\,\hat{\eta}$、`c2_use = w·c2_guard`。
- **2D `UQ-RTM` 成像域（`227 / 362` 道，`K_blk = 10` 独立空间块，严格屏蔽 `F-5/F-14 ±300 m`）**：
  - 移除 `estimators_v2.py:304, 472` 的 1D 经验硬下限 `se_b ≥ 0.15`（设置 `se_floor = 0.0`），直接使用 10 块空间留一刀切 `se_jk_b` 与频带残差经验贝叶斯缩放 `s_eb = max(MAD(r_b / se_jk_b), 1.0)`；
  - 综合空间与频域不确定度：`se_cal_eta = max(se_jk_eta, se_freq_eb_eta)`，按保守自由度 `df = min(K_blk - 1, nb - p)` 的 Student-$t$ 分布计算 $p_{\text{act,2D}} = P(T_{\text{df}} > (1.5 - \hat{\eta}) / \text{se}_{\text{cal}})$ 驱动 `Hard95`（`>= 0.95`）；
  - **强制 2D 零衰减对抗验证（`T_RTM_Null`）**：针对 `V25`（9 频带）与 `V45`（11 频带）各跑 `500` 次含空间相关块噪声 + 横向相干地层谱凹口（`Q_true = ∞`）的蒙特卡洛零假设检验，证明移除 `0.15` 下限后 `Hard95` 虚警率仍 `≤ 5%`；
  - 复用 `bayes_q_rtm_coupling_20261207/results/rtm_bg_spectra.json`（已核验井旁屏蔽 `≥ 303.08 m`），并在 MATLAB 中以**零 Helmholtz LU 重算 + 单频缓存查表**（单测验证与未缓存版 `<1e-13` 逐比特等价）完整执行 **Volve 4–25 Hz（85 频全深度）** 与 **Volve 4–45 Hz 248 炮（165 频 `z ≥ 2200 m` 零截断 + `PSH/ASH` 双套劈分）**。

---

## 3. 测试套件（配对同种子 + 新增严格未见高 $Q$ 高切对抗档）

- **WP-1（1D Python，共 27 个合成/盲井档 + 4 个真实 Volve `T5` 探针，全 17 前端 × 5 门控 × 后端）**：
  - `T1_ConstQ`（10 档，30 块/档，与 v1/v2 同种子）
  - `T2_OOD`（10 档：`T2a–T2g` 旧 7 档 + `T2h1_HighCut_60Hz` + `T2h2_HighCut_70Hz` + **新增严格未见 `T2h3_HighCut_60Hz_Qinf`** [$Q=\infty, 25\text{ dB}, 60\text{ Hz}$ 4 阶零相 Butterworth]）
  - `T3_BlindVolve`（4 档 × 3 条无镜像真实井反射率测线 × 5 种子，零训练泄漏）
  - `T4_Null_HighQ`（3 档，与 v1/v2 同种子：`T4a_Null_Qinf_sp` [$Q=\infty, 25\text{ dB}$, stationary]、`T4b_Null_Qinf_dc` [$Q=\infty, 25\text{ dB}$, dense blue]、`T4c_Weak_Q300_dc` [$Q=300, 25\text{ dB}$, dense blue]）
  - `T5_Volve_FieldProbe`（4 个真实 Volve 实测窗口，探索性无 GT 探针）
- **WP-2（2D `UQ-RTM` 零 LU 耦合，Python 桥接 + 500×2 零衰减蒙特卡洛 + MATLAB 实跑）**：
  - `T_RTM_Null`（`V25` 与 `V45` 频带各 500 次 $Q=\infty$ 合成 10 块零假设检验，含白噪与地层谱凹口双子场景）
  - **Volve 4–25 Hz**（85 频全深度，`sb2` 主几何 + `str` 副几何，全 18 方法零省略）
  - **Volve 4–45 Hz 248 炮**（165 频 `z ≥ 2200 m` 零截断，`dsa` 主几何 + `sray` 副几何，全 18 方法 + `PSH`/`ASH` 双套劈分零省略）

---

## 4. 严格预登记硬门控 `G0–G7`（运行前冻结，严禁事后修改）

| 门控 | 名称 | 冻结硬门槛（全部子项同满足方判 `PASS`） |
| :---: | :--- | :--- |
| **`G0`** | `G0_Integrity_And_UnitTests` | `PRE_RUN_HASHES.txt` 100% 匹配；Python 单测全过（含 AST 零泄漏）；MATLAB 单测全过（含缓存查表 `<1e-13`）；井屏蔽 `≥ 300 m`；零 `circshift`；零 `NaN/Inf`；`AUDIT_ERRORS=0`。 |
| **`G1`** | `G1_WP1_NoiseFix_HighQ_And_HighCut` | `T4 Q=∞ (25 dB)`：`sigma_n_v3 / sigma_n_true` 中位比 `∈ [0.75, 1.35]`，且 `BayesT_v3_tight` 与 `RNPE_DR_v3` 的 `NoGate UQW_Adapt_Bent` `HF_45_75 ∈ [0.85, 1.35]`；严格未见 `T2h1/T2h2` 均值：`NPE_DR_v3 ≤ 5.5`（且较 `NPE_DR_v1` 降 `≥45%`）、`RNPE_DR_v3 ≤ 5.5`；严格未见 `T2h3 (60Hz, Q=∞)`：`BayesT_v3_tight` 与 `RNPE_DR_v3` `MAE(η) ≤ 4.5` 且 `Ramp75_92` `HF_45_75 ∈ [0.75, 1.35]`。 |
| **`G2`** | `G2_WP1_Collinearity_Recovery_T2_T3_T5` | `T3` 盲 Volve 4 档均值：`BayesT_v3_tight ≤ 5.0`、`RNPE_DR_v3 ≤ 6.0`；`T2` 原 9 档均值：`BayesT_v3_tight ≤ 6.5`、`RNPE_DR_v3 ≤ 5.5`；`T5a–T5d` 实测：`BayesT_v3_tight` 与 `RNPE_DR_v3` 均 **`4/4` 窗口中位 `Q̂ ∈ [45, 400]`**。 |
| **`G3`** | `G3_WP1_ThinBed_Pareto_Test` | 严格可证伪帕累托检验：`BayesT_v3_ht`、`BayesT_v3_ss` 或 `RNPE_DR_v3` 中至少 1 项在 `T2c_ThinBed_Tuning` 上较对应 `v1`（`11.13 / 11.55`）降 `≥ 15%` **且** 同期 `T3_BlindVolve` 均值 `≤ 6.5`（若均无法兼得，如实判 `FAIL` 并记录窄带 3 参共线性硬边界）。 |
| **`G4`** | `G4_WP1_NullGate_Power_Protection_1D` | 主 1D 门控 `Ramp75_92`（`UQW_Adapt_Bent`）对 `BayesT_v3_tight` 与 `RNPE_DR_v3` 同时满足：`T4 Q=∞ (25 dB)` 强激活率（`w>0.5`）`≤ 0.05`、`ΔSNR ≥ -1.0 dB`、`HF_45_75 ∈ [0.90, 1.15]`；`T4 Q=300` `ΔSNR ≥ -0.5 dB`、`HF ≤ 1.30`；`T1` 10 档均 `SNR` 相对 `NoGate` 损失 `≥ -0.8 dB`。 |
| **`G5`** | `G5_WP1_RNPE_vs_BayesT_HeadToHead` | 神经 `RNPE_DR_v3` 是否全面超越零训练经典 `BayesT_v3_tight`：`MAE(η)` 在 `T1`、`T2(全10档)`、`T3` 三套件同时 `≤ BayesT_v3_tight`，且 `CI90_Cov` 满足 `T1 ∈ [0.80, 0.97]`、`T2 ∈ [0.72, 0.98]`、`T3 ∈ [0.70, 0.98]`（未过则客观维持经典 `BayesT_v3_tight` 为默认 1D 前端）。 |
| **`G6`** | `G6_WP2_RTM_2D_NullControl_And_JK_Gate` | `T_RTM_Null`（`V25` & `V45` 各 500 次 $Q=\infty$）：移除 `0.15` 硬下限后的 `Hard95`（`se_cal = max(se_jk, se_freq_eb)`, `t_df`）虚警率在**白噪与凹口双子场景均 `≤ 0.05`**；真实 `seq079` 屏蔽背景上，主推 `BayesT_1p_v3` 与 `BayesT_2p_v3` 在 **V25 (`sb2`) 与 V45 (`dsa`) 上 `Hard95` 均正确开机（`p_act_jk ≥ 0.95`）**。 |
| **`G7`** | `G7_WP2_RTM_EndToEnd_ZeroLU_Closure` | 对真实开机态的 **`Hard95` 门控主推 `S2_v3_BayesT_1p_Sym20_Gated` 与 `S2_v3_BayesT_2p_Sym20_Bent_Gated`**（零井泄漏、零 LU）：**V25 (`sb2`)** `|Res_Slope|` 较 `R0_Eq` 与 `Q=120` 均降 `≥50%`、`G_HF > 1.05`、`RAW_R0 rel_L2 < 1e-6`；**V45 248 炮 (`dsa`)** `z≥2200 m` 零截断 `==0`、`|Res_Slope|` 较 `R0_Eq` 与 `Q=120` 均降 `≥50%`、`G_HF > 1.05`、`PSH_hf(m=0.6)` 与 `ASH_hf(m=0.6)` 均 `≥` 同 `Q̂` `W1b` 与 `IQ70`；缓存查表与 `same_eval` 误差 `<1e-12`。 |

---

## 5. 归档与止损规则

- 所有实验原始 JSON 同步备份至 `results/v1_prereg_archive/`，报告定稿为 `RESULTS_ZH.md`、工作区镜像 `RNPE_BAYESQ_V3_CLOSURE_20261208_ZH.md`，并同步推送归档至 `https://github.com/q1754399106-sudo/work.git`（`main` 分支 `reports/` 目录）。
- 若 `G5 FAIL` 而 `G1/G2/G4/G6/G7 PASS`：正式裁定**以零训练 `Bayes_StudentT_SR_v3_tight`（1D）与 `Bayes_StudentT_SR_1p/2p_v3`（2D `JK_SE+EB` 门控）作为工程默认定 $Q$ 前端**，`RNPE_DR_v3` 仅作为强 OOD/多特征弯曲场景高阶选项。
- 若 `G3 FAIL`：明确记录窄带 `[10.5, 55.5] Hz` 下 $(a_0, \eta, c_2)$ 不可兼得的共线性帕累托边界，不再尝试用纯先验调宽硬解薄层截距。
