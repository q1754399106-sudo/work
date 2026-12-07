# 严格预登记实验方案：`bayes_q_rtm_coupling_20261207`

> **状态**：运行前冻结方案（哈希锁定于 `PRE_RUN_HASHES.txt`）。全程仅以科学真伪、物理机制与工程实用性为准则，不修改任何历史目录（`rnpe_qest_gate0_20261207`、`fk_diff_qcomp_gate0_20261202`、`uq_rtm_*`、`volve_avo_*`、`D:\ChatGPT\研究`、`D:\tmp_uqrtm_*` 均 100% 只读）。

---

## 1. 研究目标与两大隔离工作包

本轮串联两项高回报任务：

1. **WP-1（前端 v2 三项硬伤定点修复与公平消融，Python）**：
   - 在 `rnpe_qest_gate0_20261207` 完全配对的随机种子与测试套件上保留 `v1` 精确对照行（其中 `NPE_DR_v1`、`RNPE_DR_v1` 直接只读加载上一轮检查点），实施阶梯消融：`v1 → +Fix1(自由/弱截距 a0) → +Fix2(通带内噪底) → +Fix3(后验零假设门控)`。
   - **Fix 1（自由/弱截距 $a_0$，针对 `T2c_ThinBed_Tuning` 反例）**：
     - 物理背景：纯代数 Fisher 信息矩阵（`[10.5..60.5] Hz`, 典型深窗 `se_b`）显示，当真实深度幅度截距 $a_0 = -1.0\text{ s}^{-1}$ 时，v1 紧先验 $\sigma_{a_0} = 0.35$ 将 $\hat{a}_0$ 压缩至 $-0.385$，导致 $\eta$ 偏差高达 $-9.37$；放宽至弱先验 $\sigma_{a_0} = 2.0\text{ s}^{-1}$ 时，$\hat{a}_0 = -0.953$，偏差降至 $-0.71$（降幅 `92%`），代价是 `(a0, η, c2)` 共线性使 Cramér-Rao `std(η)` 从 `5.01` 升至 `7.13`。
     - `Bayes_StudentT_SR_v2`：在精确 3 参 Student-$t$（$\nu = 3$）模型 $\alpha(f) = a_0 + \alpha_{\text{bent}}(f; \eta, c_2)$ 上，采用弱高斯先验 $a_0 \sim \mathcal{N}(0, 2.0^2)$ 与 `51` 点精细均匀积分（自适应居中于观测带权中位截距，覆盖 $\pm 5.0\text{ s}^{-1}$、步长 $0.20\text{ s}^{-1}$）；同时在预登记 $\sigma_{a_0}$ 敏感性表中完整汇报 $\sigma_{a_0} \in \{0.35, 0.75, 1.25, 2.00, 4.00, \infty(\text{profile})\}$ 与重尾 $\text{StudentT}(\nu=2, s=0.35)$ 的方差-偏差权衡（不偷看测试集调参）。
     - `Huber_Quad_SR_v2`：弱/自由截距 $\sigma_{a_0} = 10.0\text{ s}^{-1}$，边界 $[-6.0, +6.0]$。
     - `NPE_DR_v2 / RNPE_DR_v2`（及可选 1 参 `NPE_Clean_v2 / RNPE_Clean_v2`）：将 `s[0:11]` 替换为精确截距不变的中心化衰减率 $d\alpha_b = \alpha_b - \alpha_{\text{loc}}$（$\alpha_{\text{loc}}$ 为带权中位数，确保单频带 `T2g` 尖峰仅污染对应坐标而不扩散至全频带），移除绝对包络衰减 $a_0$ 敏感项（改用相对高/低频谱宽比），并在 100% 合成 DR 模拟器中加入宽幅随机深度增益趋势 $\exp(g(u - 0.5)),\, g \sim \mathcal{U}[-1.8, +1.8]$。
   - **Fix 2（通带内噪底替代 `[95, 120] Hz` 阻带，针对实测高切滤波 OOD）**：
     - `estimate_inband_noise_v2` **严禁访问 $f > 58\text{ Hz}$ 的任何频率分量**（单元测试验证将 $f \ge 60\text{ Hz}$ 置零后噪底估计逐位不变）。
     - 对横向相干块（$M \ge 2$，`[15, 45] Hz` 邻道互谱相干 `mean_coh`）：采用 `[15, 55] Hz` 有效通带内的邻道互谱非相干残差 $P_{\text{sm}}(f) - \max(\operatorname{Re} C_{\text{sm}}(f), 0)$ 的 25% 分位数（抑制微弱倾角在主频峰处的残差泄漏）。
     - 对横向独立块（如合成 `T1–T4` 或单道 $M=1$）：采用 `[42, 54] Hz` 未被高切悬崖截断的通带高频尾部跨窗下包络（排除 `T2g` 深窗单点尖峰：取 `w ∈ {1,2,3}` 中次低/最低两个窗的下分位数均值），并以 $w_{\text{coh}} = \operatorname{clip}((\text{mean\_coh} - 0.15)/0.25, 0, 1)$ 平滑融合；施加 `40 dB` 动态范围下限 $10^{-4} P_{\text{pk}}$，且 `s[17], s[18]` 使用 $\ln(1 + \min(\text{snr}, 100))$ 封顶（自然有界于 $[0, 4.62]$）。
     - **新增严格未见 OOD 档 `T2h_HighCut_Filter`**（训练模拟器**绝不包含**高切滤波！）：`T2h1_HighCut_60Hz`（4 阶零相位 Butterworth 60 Hz 高切）与 `T2h2_HighCut_70Hz`（70 Hz 高切），均在 `Q=50, SNR=25 dB, dense_blue_synth` 下施加于含噪道 `Y`，并在真实 Volve `T5a–T5d` 复测验证。
   - **Fix 3（后验零假设门控，针对 `G6` `Q=∞` `-10.57 dB` 退化）**：
     - 定义可忽略衰减物理阈值 $\eta_{\min} = 1.5$（对应 $Q_{\max} = 667$，25 Hz / 1 s 振幅损失 `< 1.0 dB`）。由完整边缘后验计算激活概率 $p_{\text{act}} = P(\eta > \eta_{\min} \mid s)$（高斯基线用 $1 - \Phi((\eta_{\min} - \eta_{\text{raw}})/\sigma_\eta)$）。
     - 并列对比 4 种门控策略：① `NoGate`（v1 基线 $\hat{\eta} > 1.0$）；② `Hard90`（$p_{\text{act}} \ge 0.90$ 开机，否则 $\eta_{\text{use}} = 0$ 回退 `Uncomp`）；③ **`Hard95`（$p_{\text{act}} \ge 0.95$ 开机，否则回退 `Uncomp`——`G3` 预登记主门控）**；④ `SoftProb`（线性概率软收缩 $w_{\text{act}} = p_{\text{act}},\, \eta_{\text{use}} = w_{\text{act}} \hat{\eta}$，若 $\le 0.5$ 回退 `Uncomp`）。
     - 后端统一评测 5 族 1 ms 解析算子：`UQW_Adapt`、`UQW_Adapt_Bent`、`UQWSym20_Adapt`、`UQWSym20_Adapt_Bent`、`SC_a_Dense`，对照 `Uncomp`、`Oracle_UQW`、`Oracle_UQW_Bent`、`UQW_Wide_Q50`、`UQW_Wide_Q80`。

2. **WP-2（零 LU 精确接入 `UQ-RTM` 与 `P1_G5` 过冲机理解剖，MATLAB + Python）**：
   - 基于只读缓存 `volve25_p1`（85 频全深度 3 矩）与 `fld45_248 + p1_248`（248 炮 165 频 `z ≥ 2200 m` 零截断 2 矩 + 双套劈分），利用基准沉积层常 $Q_{\text{base}} = 120$（水层 $Q = \infty$）的精确缩放 $m_{\text{eff}} = Q_{\text{res}} / 120$ 与弯曲传递表 `uq_tab_rel_bent`（与 `physics_core_v2` 符号与 65% 被动截断严格一致，物理时差 $\tau = Q_{\text{nom}} x = 120\, t^*_{\text{rel}}(120)$）。
   - **层 A（`[Diagnostic Sweep]`，非盲）**：多深度窗（锚点/上覆/白垩/储层）+ 多子带（4–25 Hz：`6–14 / 14–24 Hz`；4–45 Hz：`8–18 / 18–28 / 28–40 Hz`）+ 6 组浅层锚点深度敏感性 + 去 $\omega^2$ `PSAE-w2` 对比，以 RSS / $R^2$ / AIC 定量辨别：
     - **H1**：储层段真实弱衰减（有效 $Q_{\text{res}} > 120$，常-$Q$ 线性斜率）；
     - **H2**：正谱弯曲 $c_2 > 0$（低频衰减、高频走平或上翘）；
     - **H3**：`PSAE` 浅层锚点深度/反射率色性偏置。
     - 同步执行精确零 LU 扫描 $Q_{\text{res}} \in \{80, 100, 120, 160, 200, 250, 300, 400, \infty\}$ 与代表性 $(Q_{\text{res}}, c_2)$ 网格。
   - **层 B（严格零井泄漏纯盲前端直连 `UQ-RTM`）**：
     - **来源 1（外部 3D 区域数据，零 `seq079` 泄漏）**：WP-1 `T5a–T5d` 盲估 `(Q̂, σ̂_lnQ, ĉ_2)` + 历史 `CW-BOSR (64.6 / 90.1)` 与 `VSP (115.6)`。
     - **来源 2（同测线 `seq079` 成像域 `R0` 背景自估，严格剔除 `F-5` 与 `F-14` 井轨迹全深度 `±300 m` 缓冲带，零井泄漏）**：将剩余 `2259 m` 背景划为 `10` 个互不重叠空间块（左翼 4 块、右翼 6 块），由锚点窗 `[1000, 1600] m` 至储层窗 `[2600, 3200] m`（2 窗为主口径，4 窗 `[1000-1600, 1600-2100, 2100-2600, 2600-3200] m` 作敏感性对照）构造等效时间-频率对数谱比与留一块空间刀切 `SE`，直接送入冻结的 Python 估计器（`OLS_SR`, `Repo_SR`, `Huber_Quad_SR_v2`, `Bayes_StudentT_SR_v2`, `Bayes_StudentT_SR_1p`, 以及精确缺失频带边缘化 `RNPE_DR_v2`），再接入 `UQ-RTM` 做阶梯边际归因：`Q=120 → +盲估 Q̂ → +数据驱动 σ̂ → +弯曲护栏 ĉ_2 → +Hard95 门控`。
   - **层 C（`P1_G6` 查表尾差归零验证）**：在 `volve45_248` 上保持旧查表网格步长 `dxg_old` 不变向右延拓 `xg_ext`，精确拆解 `6.93e-06` 尾差来源（网格拉伸 vs 中心/前向有限差分）并验证同算子延拓漂移 `< 1e-12` 及旧前向差分复现漂移 `< 1e-12`。

---

## 2. 冻结预登记硬门控 `G0–G6`（运行后严禁修改门槛）

| 门控 | 硬门槛定义（全量零放水） | 失败降级/裁决规则 |
| :--- | :--- | :--- |
| **`G0`** | `PRE_RUN_HASHES.txt` 100% 匹配；Python 与 MATLAB 单测全绿；AST 审计模拟器零 Volve 泄漏；`seq079` 背景掩码距 `F-5`/`F-14` 均 `≥ 300.0 m`；全部 `.m` 零 `circshift`；无非法 `NaN/Inf`；`AUDIT_ERRORS == 0` | 任一子项失败即判实验无效 |
| **`G1`** | WP-1 Fix 1：`Bayes_StudentT_SR_v2` 或 `RNPE_DR_v2` 中至少一个在 `T2c_ThinBed_Tuning` 上 `MAE(η) ≤ 0.75 × MAE_v1`（降幅 `≥ 25%`），**且**该估计器在 `T1_ConstQ` 10 档均值上 `MAE_v2 ≤ MAE_v1 + 1.0` | 如实记录方差-偏差权衡失败子项 |
| **`G2`** | WP-1 Fix 2：在严格未见 `T2h_HighCut_Filter`（`60 Hz / 70 Hz` 两档均值）上，`NPE_DR_v2` 与 `RNPE_DR_v2` **均**满足 `MAE(η) ≤ 6.0`；**且**在真实 Volve `T5a–T5d` 全部 4/4 窗口上，裸 `NPE_DR_v2` 中位有效 `Q ∈ [45.0, 400.0]` | 裸神经外推仍不安全时禁止脱离 `RNPE` 使用 |
| **`G3`** | WP-1 Fix 3（主门控 `Hard95: P(η > 1.5 \| s) ≥ 0.95`，后端 `UQW_Adapt_Bent`）：对 `Bayes_StudentT_SR_v2` 与 `RNPE_DR_v2` **均**满足：`T4` `Q=∞` 两档均值 `fa_gate_act ≤ 0.05`、`fa_q_lt_100 ≤ 0.05`、`ΔSNR(vs Uncomp) ≥ -1.0 dB`、`HF_45_75 ≤ 1.15`；**且** `T1` 10 档均值 `SNR(Hard95) - SNR(NoGate) ≥ -0.5 dB` | 若门控误伤 `T1` 弱衰减或未能守住 `T4` 则直判 FAIL |
| **`G4`** | WP-1 神经 vs 经典硬碰硬：`RNPE_DR_v2` 在 `T3_BlindVolve` 4 档均值 `MAE < Bayes_StudentT_SR_v2` 且 `≤ 5.0`；`T2` 9 档均值 `MAE ≤ Bayes_StudentT_SR_v2`；`CI90_Cov` 满足 `T1 ∈ [0.80, 0.97]`、`T2 ∈ [0.70, 0.98]`、`T3 ∈ [0.75, 0.98]` | **若 FAIL，坚持以零训练经典 `Bayes_StudentT_SR_v2` 为默认首选** |
| **`G5`** | WP-2 `UQ-RTM` 解决 `P1_G5`（主推：来源 2 `seq079` 零井泄漏 2 窗 `Bayes_StudentT_SR_v2` → `UQWSym20_Adapt_Bent`）：① **Volve 4–25 Hz**（`SoftDSA_Bent_v2`）：`|Res_Slope|` 较 `R0_Eq` 与 `UQWSym20(120)` 均压平 `≥ 50%`、`Res_Slope ≤ +0.008 /Hz`、`G_HF_18_24 > 1.0`；② **Volve 4–45 Hz 248 炮**（`DSA`）：`|Res_Slope|` 较 `R0_Eq` 与 `UQWSym20(120)` 均压平 `≥ 50%`、`Res_Slope ≤ +0.008 /Hz`、`G_HF_28_40 > 1.0`，且配对劈分高频 `[28–40 Hz]` `m_rel=0.6` `coh_hf ≥ W1b(Q̂)` 且 `≥ IQ70(Q̂)`；③ **`Hard95` 门控在两套数据上均保持开机（`p_act ≥ 0.95`）**（若门控判定衰减不显著而关机，如实记录并按规则裁决 FAIL，同时并列展示未门控行） | 不事后改门槛；如实报告未门控与门控双行 |
| **`G6`** | WP-2 数值精确性：`volve45_248` `deep_shift_mask_z_min_m == 2200.0` 且 4 几何 `z2200_zero_clip_frac == 0.0`；向右延拓 `xg_ext` 上同算子 `max_same_eval_smile_drift < 1e-12` 且旧前向差分复现 `max_legacy_json_smile_drift_fwd < 1e-12`；`volve25` `RAW_R0` 复现 `rel_L2 < 1e-6` | 定位残留数值漂移根因 |

---

## 3. 固定随机种子与只读数据清单

- WP-1 基础种子：`SEED_BASE = 20261207`（与 `rnpe_qest_gate0_20261207` `T1–T4` 逐块严格配对；`T2h1/T2h2` 使用 `SEED_BASE + 208 / 209`；`v2` 模拟器使用 `SEED_BASE + 1001..1004`）。
- 训练集规模：`Clean_v2`: `2000 × 8 = 16,000` train / `300 × 8 = 2,400` val；`DR_v2`: `3000 × 8 = 24,000` train / `400 × 8 = 3,200` val（100% 合成）。
- 只读外部输入（零改动）：
  - `rnpe_qest_gate0_20261207/checkpoints/{npe_dr_ensemble.npz, gmm_dr.npz}`
  - `rnpe_qest_gate0_20261207/data/{volve_field_probe_cache.npz, volve_field_probe_manifest.json}`
  - `fk_diff_qcomp_gate0_20261202/data/volve_blind_well_reflectivity.mat`
  - `D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1\{ac_worker_1of3.mat, ac_worker_2of3.mat, ac_worker_3of3.mat, volve25_p1_geom.mat}`
  - `D:\tmp_uqrtm_geophys_20261126\fld45_248\` 与 `p1_248\f_*.mat`（165 频）
  - `D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld\{state1.mat, well_F-5.bin, well_F-14.bin}`
  - `uq_rtm_geophysics_20261126\results\goal_volve45_248shot_v3.json`
