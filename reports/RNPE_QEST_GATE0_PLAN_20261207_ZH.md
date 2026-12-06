# 选项 B（AI + 物理结合）Gate 0 最小可证伪预登记实验方案：`rnpe_qest_gate0_20261207`

> **冻结状态**：本方案及全部核心代码、单元测试、审计脚本在正式实验运行前通过 `PRE_RUN_HASHES.txt`（SHA-256）逐字节锁定。实验全程不考虑投稿话术，仅以科学真伪、物理机制与工程实用性为准；历史目录（`fk_diff_qcomp_gate0_20261202`、`uq_rtm_*`、`volve_avo_*`、`D:\ChatGPT\研究`）保持 **100% 只读零改动**。
>
> **日期**：2026-12-07
> **计算环境**：Windows 11 / PowerShell 5.1；GPU `NVIDIA GeForce RTX 3070 Ti Laptop GPU` (8 GB VRAM)；Python 3.10.11 (`numpy 2.2.6`, `scipy 1.15.3`, `matplotlib 3.10.3`, `segyio`)；MATLAB R2024b (`dlnetwork` GPU)。

---

## 1. 科学问题与两大隔离工作包

吸取历史路线 `ei_qcomp_20261104`（直出波形对错 $Q$ 脆弱且未打赢经典 `SC-a`）与 `fk_diff_qcomp_gate0_20261202`（无条件 1D 扩散先验在单道常-$Q$ 上既未超越 1 ms `UQW_Calib` 又暴露带限 `log det` 劫持且耗时高 `~1000×`）的教训，本 Gate 0 严格隔离两个最小可证伪工作包：

1. **工作包 A（核心主任务）**：**绝不用神经网络生成高维波形**，仅用错配鲁棒摊销贝叶斯推理（RNPE / SBI，Ward et al. NeurIPS 2022 思路）做低维物理参数后验估计 $\theta = (\eta, c_2)$，输出校准后的 $(\hat{Q}, \hat{\sigma}_{\ln Q}, \hat{c}_2)$，后端接入 **1 ms 级零幻觉解析补偿算子**（`UQW_Adapt`、`UQW_Adapt_Bent`、`UQWSym20_Adapt`、`SC_a_Dense`）。核心可证伪问题：**在完全相同的多道物理汇总统计量 $s(y)$ 上，神经后验（`NPE`/`RNPE`）能否真正击败强经典低维稳健估计器（`Huber_Quad_SR` 与显式 2D 网格重尾贝叶斯 `Bayes_StudentT_SR`）？**
2. **工作包 B（轻量独立 1D 理论验证）**：只读复用 `fk_diff_qcomp_gate0_20261202/checkpoints/prior_*.mat`，检验将 `RB_FK_UQ_Diff` 中各向同性 Tweedie 协方差 $r_t^2 I$ 替换为子波谱加权各向异性协方差 $r_t^2 \tilde{W}\tilde{W}^\top$（并列对比已知 `Oracle_W` 与盲浅窗估计 `Est_W`，外加仅改证据项的 `EvOnly` 消融）后，是否从数学机理上消除带限 `log det` 劫持（$\hat{Q}$ 回归 `~50`、`HF_45_75` 消除 `3×–10×` 爆炸），以及恢复后的 `SNR_all` 相对 `UQW_Calib` 是否仍存在差距。

---

## 2. 精确物理算子与符号约定（与 `fk_diff_core.m` 逐行对齐）

- 采样：`N = 256`，`dt = 0.004 s`（时长 `1.024 s`，Nyquist `125 Hz`），`nfft = 2*N = 512`，基准频率 `fref = 25.0 Hz`，标准 Ricker 主频 `fp = 25.0 Hz`（半长 `40` 样点）。
- **Kolsky 常-$Q$ 算子**（`fk_diff_core.m:27-44`）：对第 $j$ 列 $\tau_j = (j-1)\Delta t$，
  $$H_j(f) = \exp\!\left(-\frac{\pi f \tau_j}{Q}\right)\exp\!\left(-i 2\pi f \tau_j \left(1 - \frac{\ln(f/f_{\text{ref}})}{\pi Q}\right)\right).$$
  相对纯时延 $e^{-i 2\pi f \tau_j}$ 的传播因子为 $G(f, t^*) = \exp\big((-\pi f + i 2 f \ln(f/f_{\text{ref}})) t^*\big)$，其中 $t^* = \tau/Q$。
- **参数化 $\theta = (\eta, \tilde{c}_2)$ 与 `c_2` 符号约定**（`fk_diff_core.m:46-65` `atten_matrix_bent`）：
  - $\eta = 1000 / Q \in [0, 45]$（$\eta = 0 \Leftrightarrow Q=\infty$，平滑覆盖零衰减护栏与强衰减 $Q \approx 22.2$）。
  - 缩放弯曲系数 $\tilde{c}_2 = 10^3 c_2 \in [-1.5, +2.0]$（单位 $10^{-3}\,\text{Hz}^{-2}$），参考双程时 $\tau_{\text{ref}} = 0.8\text{ s}$：
    $$\text{base}(f,\tau) = \frac{\pi \eta}{1000} f \tau, \qquad \text{bend}(f,\tau) = \frac{\tau}{\tau_{\text{ref}}} c_2 \max(f - 10, 0)^2,$$
    $$\text{net\_atten}(f,\tau) = \max\!\Big(\text{base}(f,\tau) - \min\big(\text{bend}(f,\tau),\, 0.65\,\text{base}(f,\tau)\big),\; 0\Big).$$
  - **符号明确定义**：
    - **`c_2 > 0`（正弯曲，如 Volve 级 $c_2 = +1.32\times 10^{-3}\,\text{Hz}^{-2}$）**：**减弱**高频衰减（使 `>10 Hz` 对数谱变平缓，被动上限最多削减 `65%` 基础衰减，绝不产生 $>1$ 的非物理放大）。
    - **`c_2 < 0`（负弯曲，如对照 $c_2 = -0.80\times 10^{-3}\,\text{Hz}^{-2}$）**：`bend < 0 <= 0.65*base`，因此 `net_atten = base + |bend|`，**增强**高频衰减（使高频谱更陡峭，类似迁移拉伸/散射效应）。
  - 频散相位仍采用基础 $Q$ 项，与 `fk_diff_core.m:60` 保持完全一致。

---

## 3. 工作包 A：输入道数、物理汇总统计量与 8 个前端 / 4 类后端

### 3.1 局部同 $Q$ 道块大小与可辨识性设定
- 单道（`M=1`）随机反射系数对数功率谱服从指数分布（标准差 $\pi/\sqrt{6}\approx 1.28$），在 `10–60 Hz` 上联合辨识 $(\eta, c_2)$ 的理论标准误高达 $\sigma_\eta \sim 20$–$25$。
- **主设定统一采用局部 `M = 8` 道同 $Q$ 块**（公平提供给全部 8 个前端估计器）：
  - 与盲测资产 `volve_blind_well_reflectivity.mat`（3 条未见 Volve 测线 × 每线 8 道 = 24 道，无镜像）天然整除为 3 个零重叠独立测线块；
  - 与 `ST0202R08` 64-CMP 区域测网（4 条 inline × 16 xline）整除为 8 个零重叠块；与 `posthoc_curtain.mat`（99 道）切分为 12 个零重叠块。
- 另设辅助敏感性测试 **`T6_Aperture_Sensitivity`**，在 `M ∈ {1, 8, 16}` 上定量汇报单道 vs 小道集的可辨识性缩放曲线。

### 3.2 可解释带限物理汇总统计量 `s(y) ∈ R^20`（零 Volve 拟合）
对 `Y ∈ R^{256×M}` 切分 **4 个重叠 Hann 窗**（窗长 `88` 样点 = `352 ms`，起点 `[8, 56, 104, 152]`，中心 $\tau_w = [0.206, 0.398, 0.590, 0.782]\text{ s}$，`nfft=256`）：
1. 盲噪底 $\hat{N}_{0,w}$：由各窗带外 `95–120 Hz` 功率谱的 10% 截尾均值估计（零真值泄漏）。
2. **`s[0..10]`（11 个子带有效衰减率 $\hat{\alpha}_b$, $\text{s}^{-1}$）**：覆盖 `8–63 Hz`，每带 `5 Hz`（中心 `10.5, 15.5, ..., 60.5 Hz`）。以软去噪功率 $\tilde{P}_{w,b} = \max(\bar{P}_{w,b} - 0.85\hat{N}_{0,w}, 0.10\hat{N}_{0,w})$ 与 SNR 权重 $u_{w,b} = \text{SNR}_{w,b}/(1+\text{SNR}_{w,b})$ 对 $-0.5\ln \tilde{P}_{w,b}$ 关于 $\tau_w$ 做加权线性回归斜率。源子波谱 $|W(f_b)|^2$ 与平稳反射率谱色 $\beta$ 在深度差分中严格抵消。
3. **`s[11..19]`（9 个物理/诊断辅助量）**：浅窗谱质心 $f_{c,\text{sh}}$、质心漂移率 $-\Delta f_c/\Delta\tau$、浅窗谱带宽 $\sigma_{f,\text{sh}}$、低频段（`10–30 Hz`）稳健斜率代理 $\hat{\eta}_{\text{low}}$、高频段（`30–58 Hz`）稳健斜率代理 $\hat{\eta}_{\text{high}}$、宽带包络衰减率 $-0.5\,\Delta\ln E/\Delta\tau$、中频窗 `28–43 Hz` 对数 SNR、深窗 `43–63 Hz` 对数 SNR、以及 `30–55 Hz` 深浅半段衰减曲率差 $\hat{\alpha}_{\text{deep}}-\hat{\alpha}_{\text{shal}}$。

### 3.3 全部 8 个前端定参方法（零省略、无稻草人）
| 编号 | 方法 | 类别 | 核心公式 / 训练数据 |
| :---: | :--- | :--- | :--- |
| 1 | `OLS_SR` | 经典基线 | 盲 SNR 截断频带（$\text{SNR}_{\text{deep}} \ge 2.0$）常-$Q$ OLS 线性谱比回归（$c_2=0$），OLS 残差 SE 给 `CI90/CI50` |
| 2 | `Repo_SR` | 仓库基线 | 复刻 `specslope_q_volve_20261028/lib.py` 5 点平滑多窗邻道互谱相干 SNR 频带（独立合成道集相干 $\le 0.25$ 时平滑退化为带外噪底 SNR 频带，避免人为失效）+ Huber 稳健常-$Q$ 斜率 |
| 3 | `Huber_Quad_SR` | **强经典基线** | Huber/soft-L1 IRLS 联合回归 $\hat{\alpha}_b = a_0 + \frac{\pi}{1000}\eta f_b - \frac{c_2}{\tau_{\text{ref}}}(f_b-10)_+^2$（带弱正则保辨识度），留一道刀切 + 三明治 SE 给不确定度 |
| 4 | `Bayes_StudentT_SR` | **极强公平经典基线** | 在**完全相同的 `s(y)` 频带统计量与盲噪底**上，用显式 `91×71` 2D 网格（$\eta\in[0,45], \tilde{c}_2\in[-1.5,+2.0]$）、精确被动截断弯曲物理模型 + 盲噪底饱和前向修正与 Student-$t$（$\nu=3$）重尾似然做精确贝叶斯积分（并边缘化幅度非平稳截距 $a_0$），输出精确后验均值、标准差、NLL、`CI50`/`CI90` |
| 5 | `NPE_Clean` | 神经基线 | 3 成员集成 8 分量 Logit-Gaussian 混合密度网络（`MDN`, 3 层 SiLU 残差 MLP，width=160），**仅在理想常-$Q$ 白谱稀疏模拟器**（`24,000` 块, $c_2=0, f_p=25\text{ Hz}$）训练，含精确 Logit 边界 Jacobian 归一化（$\int q(\eta|s)d\eta = 1$） |
| 6 | `NPE_DomainRand` | 神经域随机化 | 同款 3 成员集成 8 分量全协方差 2D Logit-MDN（联合估计 $\eta, \tilde{c}_2$），在 `32,000` 块**纯合成域随机化模拟器**（随机 $\eta, c_2$、随机蓝/白谱色 $\rho\in[-0.15, 0.60]$、随机 $f_p\in[18, 42]\text{ Hz}$、随机 SNR、随机薄层双反射/低衰减多次波/非平稳滤波/高频拉伸扰动；**零 Volve 数据泄漏**）训练 |
| 7 | `RNPE_Clean` | 错配鲁棒 NPE | 冻结 `NPE_Clean` + 清洁训练汇总统计量上 EM 拟合的 `K_s=32` 全协方差 GMM $q_\psi(\tilde{s}_{\text{sim}})$ + 推理期**逐维 Spike-and-Slab（Gaussian spike + Student-$t_{\nu=2}$ slab, $\rho=0.20$）分块 Gibbs 采样器**，边缘化潜变量 $s_{\text{sim}}$ 自动降权异常频带并输出逐带错配概率 $P(z_d=1|s_{\text{obs}})$ |
| 8 | **`RNPE_DR`**（主推） | 错配鲁棒 DR-NPE | 冻结 `NPE_DomainRand` + DR 训练汇总统计量上 EM 拟合的 `K_s=40` 全协方差 GMM + 同款分块 Gibbs Spike-and-Slab 错配模型 |

> **反反演犯罪透明度声明**：`NPE_DomainRand` 训练集包含广义薄层、多次波、非平稳、高频拉伸等域随机化族，但 `T2` 测试集使用独立的更强/不同结构参数（例如 `T2d` 三阶周期 peg-leg 多次波、`T2e` 精确 `fk_diff_core.m` `narrow2broad`），并专门增设 **`T2g_Unseen_BandSpike`（训练期完全未见的 `42–54 Hz` 深窗窄带相干干扰）** 以无偏检验 `RNPE` 对真正未见结构错配的降权能力。

### 3.4 端到端 1 ms 零幻觉解析后端
将每个前端输出的 $(\hat{\eta}, \hat{\sigma}_\eta, \hat{c}_2, \hat{\sigma}_{c_2})$ 经零衰减安全映射：$\hat{\eta} \le 1.0 \Rightarrow (\hat{Q}=\infty, \hat{\sigma}_{\ln Q}=0)$，否则 $\hat{Q}=1000/\hat{\eta},\;\hat{\sigma}_{\ln Q}=\text{clip}(\hat{\sigma}_\eta/\max(\hat{\eta},2.0), 0.05, 0.65)$，输入以下解析算子（全部使用盲噪底 $\hat{\sigma}_n$ 与浅窗盲功率谱标定，零真值泄漏）：
- 固定/参考对照：`Uncomp`、`Oracle_UQW` `[Oracle]`、`Oracle_UQW_Bent` `[Oracle]`、`UQW_Wide_Q50` ($\sigma=0.447$)、`UQW_Wide_Q80` ($\sigma=0.447$)。
- 接全部 8 个盲前端：`UQW_Adapt`（精确 41 点 GH `alpha=0` Wiener MMSE，对齐 `fk_diff_core.m:175-238`）、`UQW_Adapt_Bent`（叠加收缩弯曲护栏 $\hat{c}_{2,\text{guard}}=\text{clip}(\hat{c}_2 - \hat{\sigma}_{c_2}, 0, 2\times 10^{-3})$）、`UQWSym20_Adapt`（相对风险 `alpha=0.5` 对称几何均值 + 20 dB 稳定水准，对齐 `uq_rtm_p1_core.m:129-163`）、`SC_a_Dense`（FISTA $a=2^{-13}$，对齐 `fk_diff_core.m:240-278`）。

---

## 4. 预登记测试套件（`T1–T5` + `T6` 敏感性）

1. **`T1_ConstQ_InDist`**（10 档 × 30 块 = 300 块 / 2400 道）：
   - 稀疏白谱：`Q ∈ {30, 50, 80, 120, 200}` @ `25 dB`，外加 `Q=50` @ `15 dB` 与 `30 dB`；
   - 密集蓝谱合成（`dense_blue_synth`）：`Q ∈ {50, 80, 120}` @ `25 dB`。
2. **`T2_OOD_Mismatch`**（7 档 × 30 块 = 210 块 / 1680 道，`SNR=25 dB`）：
   - `T2a_PosBend_Volve`（$Q=50, c_2=+1.32\times 10^{-3}$，密集蓝谱）、`T2b_NegBend_Ctrl`（$Q=50, c_2=-0.80\times 10^{-3}$，密集蓝谱）、`T2c_ThinBed_Tuning`（$Q=50$，中深层强薄层调谐簇）、`T2d_SlowMultiple_HF`（$Q=50$，三阶低衰减 $Q_m=400$ 慢速多次波高频劫持）、`T2e_Narrow2Broad`（$Q=50$，精确 `fk_diff_core.m` 非平稳反射率）、`T2f_NMO_Stretch`（$Q=80$，`30–55 Hz` 虚假迁移拉伸衰减）、`T2g_Unseen_BandSpike`（$Q=50$，训练期完全未见的 `42–54 Hz` 深窗窄带相干干扰）。
3. **`T3_BlindVolve_Reflectivity`**（4 档 × 3 条未见测线 `ZM/ZN/ZO` × 5 噪声种子 = 60 块次；同步单列单种子 3 线独立分解并明示 $N_{\text{lines}}=3$）：
   - `T3a_Volve_Q40_25dB`、`T3b_Volve_Q50_30dB`、`T3c_Volve_Q120_25dB`、`T3d_Volve_Q50_Bent_25dB` ($c_2=+1.32\times 10^{-3}$)。
4. **`T4_Null_HighQ_Guard`**（3 档 × 30 块 = 90 块，`SNR=25 dB`）：
   - `T4a_Null_Qinf_sp` ($Q=\infty$ 稀疏)、`T4b_Null_Qinf_dc` ($Q=\infty$ 密集蓝谱)、`T4c_Weak_Q300_dc` ($Q=300$ 密集蓝谱)。
5. **`T5_Volve_Field_Probe`**（探索性实测探针，零微调前向，**不设伪真值计分**）：
   - `posthoc_curtain.mat`（F-11 叠后剖面 99 道 → 12 块 `M=8`）在 `[1.20, 2.22] s` 与 `[1.80, 2.82] s`；
   - `ST0202R08_regional_transect_64cmp.segy`（64 CMP 近偏 `|offset|<=1000 m` 叠加 → 8 块 `M=8`）在 `[1.20, 2.22] s` 与 `[1.80, 2.82] s`；
   - 交叉比对 VSP 实测层 Q（`78.5` @ `0–2.03 s`, `135.2` @ `2.05–3.50 s`；调和等效 `[1.20,2.22] s ≈ 85.4`, `[1.80,2.82] s ≈ 116.5`）及历史 64-CMP `CW-BOSR`（`64.6 / 90.1`，`A2-EB: 79.2 / 120.0`）。
6. **`T6_Aperture_Sensitivity`**（辅助道数消融）：`M ∈ {1, 8, 16}` 在 `Q=50` 密集蓝谱与 `T2a_PosBend_Volve` 上对比前端精度与校准。

---

## 5. 全量零省略指标与预登记硬门控 `G0–G6`（冻结门槛）

- **前端全量指标**：`MAE(η)`、`RMSE(η)`、`Bias(η)`、`Med|ln(Q̂/Q)|`、`Hit@±25%`、`MAE(c2_1e3)`、`CI90_Cov`、`CI50_Cov`、`CI90_Width`、`NLL_eta`、`FA(Q̂<100)`（`T4`）、`Misspec_P`（`RNPE`）、`Time_ms`。
- **后端全量指标**：`SNR_all (dB)`、`SNR_deep (dB)`、`Corr_L0`、`Corr_BestLag`、`BestLag_ms`（强制与 `L0` 并列）、`HF_45_75`、`Time_ms`。

| 门控 | 主测对象 | 预登记硬门槛 |
| :--- | :--- | :--- |
| **`G0_Integrity_And_UnitTests`** | 全工程 | `PRE_RUN_HASHES.txt` 100% 匹配；Python 与 MATLAB 单测全绿；`AUDIT_ERRORS == 0` |
| **`G1_T1_ConstQ_Accuracy`** | `RNPE_DR` | `T1` 10 档均值：`MAE(η) <= 4.0`，且 `<= 0.90 * min(OLS_SR, Repo_SR)`，**且** `<= min(Huber_Quad_SR, Bayes_StudentT_SR) + 0.30` |
| **`G2_T2_OOD_Mismatch_Resilience`** | `RNPE_DR` | `T2` 7 档均值：`MAE(η) <= 0.70 * min(OLS_SR, Repo_SR)`，**且强基线门槛 `<= 0.90 * min(Huber_Quad_SR, Bayes_StudentT_SR)`**；且消融项满足 `RNPE_Clean` `T2` 均值优于 `NPE_Clean`，`RNPE_DR` 在未见 `T2g` 上 `MAE(η)` 或 `|CI90_Cov - 0.90|` 优于 `NPE_DomainRand` |
| **`G3_T3_BlindVolve_Generalization`** | `RNPE_DR` | `T3` 4 档均值：`MAE(η) <= 5.0`、`Hit@±25% >= 0.55`，**且** `<= min(Huber_Quad_SR, Bayes_StudentT_SR)` |
| **`G4_UQ_Calibration`** | `RNPE_DR` | `T1` 均值 `CI90_Cov ∈ [0.80, 0.97]`、`T2` 均值 `CI90_Cov ∈ [0.70, 0.98]`、`T3` 均值 `CI90_Cov ∈ [0.75, 0.98]`，且 `T1` 均值 `CI90_Width <= 22.0` |
| **`G5_Backend_EndToEnd_Gain`** | `UQW_Adapt(RNPE_DR)` | `T1+T2+T3` 21 档均值：`SNR_all` 超 `Uncomp >= +5.0 dB`、超 `UQW_Wide_Q50 >= +1.0 dB`、超 `UQW_Adapt(OLS_SR) >= +0.5 dB`、**超 `max(UQW_Adapt(Huber_Quad_SR), UQW_Adapt(Bayes_StudentT_SR)) >= +0.3 dB`**，且 `ΔCorr_L0 >= -0.005`、`HF_45_75 ∈ [0.40, 1.45]`，单块总耗时 `< 50 ms` |
| **`G6_T4_Null_HighQ_Guard`** | `RNPE_DR` | `T4a+T4b (Q=∞)` 均值 `FA(Q̂<100) <= 0.10`、`UQW_Adapt` `SNR_all >= Uncomp - 0.5 dB`、`HF_45_75 <= 1.35`；`T4c (Q=300)` `SNR_all >= Uncomp - 0.5 dB`、`HF_45_75 <= 1.35` |

### 预登记止损 / 降级规则
- 若 `G1–G6` 全通过（`6/6 PASS`）：具备推进 2D/叠前 Volve 扩展验证的定量依据。
- 若 `RNPE_DR` 仅胜过 `OLS_SR`/`Repo_SR`，但**未通过强经典基线子项（`Huber_Quad_SR` / `Bayes_StudentT_SR`）**：**直述 FAIL 并触发降级/止损裁决**——在低维 1D/多道 $Q$ 定参上优先采用经典稳健贝叶斯（`Bayes_StudentT_SR`）+ 1 ms 解析后端，而非强行部署神经摊销前端。
- 若 `G4`（校准）或 `G6`（零衰减护栏）失败：禁止实测部署，先定位校准/先验缺陷。

---

## 6. 工作包 B：各向异性 Tweedie 协方差 `r_t^2 W W^T` 1D 理论验证（独立轻量）

- 只读复用 `fk_diff_qcomp_gate0_20261202/checkpoints/prior_sparse.mat` 与 `prior_dense_col.mat` 及相同测试道与噪声种子（`S1_fref25` 全 32 道 × 5 档 `Qerr ∈ {0, ±10%, ±20%}`、`S2b_Volve_DenseCol` 全 24 道 × 3 档 `Qerr ∈ {0, ±10%}`、`S4a_NullQinf` 全 24 道，共 9 档）。
- 归一化子波矩阵 $\tilde{W} = W / \sqrt{\frac{1}{N}\|W\|_F^2}$（满足 $\frac{1}{N}\text{tr}(\tilde{W}\tilde{W}^\top)=1$）。对 $B_\ell = A_\ell \tilde{W} = U_\ell S_\ell V_\ell^\top$ 做精确 SVD：
  - 边际预测协方差：$\Sigma_{\ell,t}^{\text{aniso}} = r_t^2 B_\ell B_\ell^\top + \sigma_n^2 I = U_\ell (r_t^2 S_\ell^2 + \sigma_n^2 I) U_\ell^\top$；
  - 闭式后验均值更新：$\Delta x_\ell = (\tilde{W} V_\ell)\big(\frac{r_t^2 s_\ell}{r_t^2 s_\ell^2 + \sigma_n^2} \odot U_\ell^\top(y - A_\ell \hat{x}_0)\big)$。
- 对比 7 个方法：`Uncomp`、`UQW_Calib`、`SC_a_Dense`、`Iso_I`（原 `RB_FK_UQ_Diff` 劫持态）、`Aniso_OracleW_EvOnly`（仅证据改用 $\tilde{W}\tilde{W}^\top$，更新保持 `I`）、`Aniso_OracleW`（证据与更新均用精确 Ricker $\tilde{W}$）、`Aniso_EstW`（证据与更新均用浅窗盲估零相位子波 $\hat{W}$）。
- 理论证伪判定指标（独立记录，不混入工作包 A `G1–G6`）：
  1. `B1`（`log det` 劫持解除）：`S1_fref25` 与 `S2b` `Qerr=0` 的后验 $\hat{Q}$ 从原 `Iso_I` 的 `30–42` 恢复至 `[44, 58]`；
  2. `B2`（高频爆炸消除）：`S1`/`S2b` `Qerr∈{0,±10%}` 的 `HF_45_75` 均从 `3×–10×` 降至 `[0.45, 1.50]`；
  3. `B3`（工程竞争力核查）：记录 `Aniso_OracleW` / `Aniso_EstW` 相对 `UQW_Calib` 的 `ΔSNR_all (dB)` 与耗时倍率（明确说明即使修复 `log det` 劫持，扩散采样是否仍落后于 1 ms `UQW_Calib`）。
