# 预登记实验方案：`fk_diff_qcomp_gate0_20261202`（路线 2：推理期费曼–卡茨引导扩散 $Q$-不确定度边缘化补偿 Gate 0 最小否决检验）

- **预登记日期**：2026-12-02（在执行任何正式训练、采样或评估之前定稿，并以 `PRE_RUN_HASHES.txt` 逐字节锁定本方案与全部源码/测试脚本）
- **目录与隔离原则**：历史冻结目录（`ei_qcomp_20261104`、`volve_avo_well_tie_20261128`、`volve_avo_p0_redesign_20261202`、`uq_rtm_*` 等）全程保持 **100% 只读零改动**；本目录 `fk_diff_qcomp_gate0_20261202` 为完全独立的 Gate 0 最小可证伪验证工程。

---

## 1. 科学假说与核心算法设计

### 1.1 针对的核心痛点（直面 `ei_qcomp_20261104` 失败根因）
1. 在 `ei_qcomp_20261104` 中，自监督物理网络 `MC+EI` 将单一模型算子 $A(Q_m)$ 写死在训练损失中，实测在 $Q_{\text{err}} = \pm 10\%$ 时损失 `4.41–6.90 dB`（25 Hz 参考频）/ `5.99–8.62 dB`（Nyquist），在 $\pm 20\%$ 时损失 `10.07–14.74 dB`，且在非平稳 `narrow2broad` 场景下失效（`-0.69 dB`）。
2. 本方案验证**推理期费曼–卡茨引导 / 扭曲扩散（Feynman-Kac Steering / Twisted Diffusion Sampler, `FK-UQ-Diff`）**：
   - **训练期彻底与 $Q$ 解耦**：在 RTX 3070 Ti GPU 上训练无条件 1D 扩散先验 $\epsilon_\theta(x_t, t)$（VP-DDPM，余弦噪声调度，1D 膨胀残差卷积 + 正弦时间 FiLM 调制），训练数据仅为无衰减干净地震道 $x_0$，**训练期零 $Q$、零 $A(Q)$ 依赖**。
   - **推理期执行 $Q$-不确定度边缘化 SMC 补偿**：在 $M = 60$ 步反向随机扩散中维护 $K = 16$ 个粒子，利用 Tweedie 干净估计 $\hat{x}_{0\mid t}(x_t) = (x_t - \sqrt{1-\bar{\alpha}_t}\epsilon_\theta(x_t, t))/\sqrt{\bar{\alpha}_t}$，对来自前端误差预算（例如 `CW-BOSR + A2-EB`）的 $Q$ 分布 $u = Q_m / Q \sim \text{LogNormal}(0, \sigma_Q^2)$ 用 $L = 21$ 点对数均匀高精求积节点（覆盖 $[-3\sigma_Q, +3\sigma_Q]$，最大半格距仅 `3%`，精确标准正态先验权 $\omega_\ell \propto \exp(-z_\ell^2/2)$）构造**精确高斯混合边缘对数似然势能**：
     $$\log \tilde{p}_t^{\text{UQ}}(y \mid x_t) = \operatorname{logsumexp}_{\ell=1}^{L}\!\left(\log \omega_\ell - \frac{\big\|A(q_\ell)\hat{x}_{0\mid t}(x_t) - y\big\|_2^2}{2 \tilde{\sigma}_{y,t}^2}\right)$$
     其中退火似然方差 $\tilde{\sigma}_{y,t}^2 = \sigma_n^2 + \gamma_t^2$（$\gamma_t^2 = \frac{1-\bar{\alpha}_t}{\bar{\alpha}_t}\bar{a}^2$，在 $t\to 0$ 时严格收敛到真实观测噪声方差 $\sigma_n^2$）。
   - **扭曲提议与精确 Feynman-Kac 增量重要度权重（Wu et al., NeurIPS 2023; Singhal et al., ICLR 2025）**：
     $$\tilde{p}_\theta(x_{t-1}\mid x_t, y) = \mathcal{N}\!\left(\mu_\theta(x_t, t) + \eta_t \sigma_t^2 g_t,\; \sigma_t^2 I\right), \quad g_t = \nabla_{x_t} \log \tilde{p}_t^{\text{UQ}}(y \mid x_t)$$
     $$\log w_t^{(i)} = \log \tilde{p}_{t-1}(y\mid x_{t-1}^{(i)}) - \log \tilde{p}_t(y\mid x_t^{(i)}) + \log p_\theta(x_{t-1}^{(i)}\mid x_t^{(i)}) - \log \tilde{p}_\theta(x_{t-1}^{(i)}\mid x_t^{(i)}, y)$$
     当有效样本数 $\text{ESS} < 0.5K$ 时执行系统重采样（Systematic Resampling）；终点输出后验均值 $\hat{x}_{\text{MMSE}} = \sum_i \bar{w}_0^{(i)} x_0^{(i)}$ 与后验标准差 $\hat{\sigma}_{\text{post}}(t)$。
   - **联合 $(x_0, q)$ SMC 变体（`FK_JointQ_Diff`）**：每个粒子显式携带 $(x_t^{(i)}, q^{(i)})$，初始 $q^{(i)} \sim \text{LogNormal}(\ln Q_m, \sigma_Q^2)$，以单粒子对应 $A(q^{(i)})$ 计算势能并在重采样时附带轻微核平滑扰动，同时输出后验估计 $\hat{Q}_{\text{post}}$。

---

## 2. 全量 12 组对比方法（零省略汇报，铁律 #1）

所有场景下全部 12 种方法在**完全相同的配对测试道**上评估，**绝不隐藏任何击败主推的基线**：

| # | 方法代号 | 说明与公平性标注 |
|---|---|---|
| 1 | `Uncomp` | 未补偿原始衰减道 $y$ |
| 2 | `Tikhonov_Oracle` | 预言机 Tikhonov（用真值在 25 档网格上挑最优 $\mu$，复现 `ei_qcomp_20261104` 口径，显式标注 `[Oracle]`） |
| 3 | `Tikhonov_Fair` | 公平噪声匹配 Tikhonov（$\mu = \sigma_n^2 / \hat{\sigma}_x^2$，零真值泄漏） |
| 4 | `UQW_Wide` | 仓库闭式 `UQ-W`（对数正态宽先验 $\sigma = 0.447$，$\gamma=0$ MMSE 维纳形式） |
| 5 | `UQW_Calib` | **核心公平对照**：仓库闭式 `UQ-W`，给予与 `FK_UQ_Diff` **完全相同的标定误差预算** $\sigma = \sigma_Q = 0.20$ |
| 6 | `SC_a_Sparse` | 经典非线性 L1 稀疏反 $Q$（FISTA 求解 $\min_x \frac{1}{2}\|A(Q_m)x-y\|_2^2 + \lambda_{\text{L1}}\|W^\top x\|_1$，稀疏正则针对稀疏合成调定） |
| 7 | `SC_a_Dense` | 仓库验证的实测密集反射率小 $a$ 稀疏反 $Q$（$a = 2^{-13}$，无测试集泄漏） |
| 8 | `DPS_FixedQ` | 单粒子扩散后验采样（$K=1$，无 SMC 重采样，固定 $Q_m$） |
| 9 | `DPS_UQ_Marg` | 消融对照：单粒子 DPS + $Q$-边缘化混合似然（分离 SMC 边际贡献） |
| 10 | `FK_FixedQ` | 消融对照：$K=16$ `FK Steering` SMC + 固定 $Q_m$（分离 $Q$-边缘化边际贡献） |
| 11 | `FK_UQ_Diff` | **本文主推**：$K=16$ `FK Steering` SMC + $L=21$ 高斯混合 $Q$-边缘化似然（全程盲用 $\sigma_Q = 0.20$，即便 `Qerr=0` 也不作弊设 0） |
| 12 | `FK_JointQ_Diff` | **本文联合变体**：$K=16$ 粒子联合携带 $(x_t^{(i)}, q^{(i)})$ 的 SMC（同 $L=21$ 网格），输出波形与后验 $\hat{Q}_{\text{post}}$ |

*(在 S1 基准上同步并列列出 `ei_qcomp_20261104` commit `c26103a` 的历史 `MC+EI` 精确数值作参考。)*

---

## 3. 四大预登记测试套件（反挑题、反反演犯罪）

全部测试统一采样间隔 $\Delta t = 4\text{ ms}$、道长 $N = 256$（$1.024\text{ s}$）、主频 $f_p = 25\text{ Hz}$ Ricker 子波、信噪比 $\text{SNR} = 30\text{ dB}$、真实 $Q_{\text{true}} = 50$（除 S4a $Q_{\text{true}} = \infty$）；主参考频率 $f_{\text{ref}} = 25\text{ Hz}$（S1 额外补跑 $f_{\text{ref}} = 125\text{ Hz}$ Nyquist 对标 `ei_qcomp`）。

1. **Suite S1（`ei_qcomp` 严格同口径稀疏平稳基准）**：
   - 8% Bernoulli-Gaussian 平稳反射系数；扩散先验 `Prior_Sparse` 在 6000 条独立合成干净道上训练；
   - 测试 5 档 $Q$ 误差：$Q_{\text{err}} \in \{0.0,\; +0.10,\; -0.10,\; +0.20,\; -0.20\}$（对应 $Q_m \in \{50, 55, 45, 60, 40\}$），每档 $N_{\text{test}} = 32$ 条配对独立测试道（在 `fref = 25 Hz` 与 `fref = 125 Hz` 各跑全套）。
2. **Suite S2（盲 Volve 多井派生密集有色反射率 — 反反演犯罪硬仗）**：
   - 从仓库封存的未见 Volve 测井派生密集有色反射率基准（`semisynth_fault_q5_20261109` 三条真实 Volve 构造线 `IL10007 [ZM]`、`IL10105 [ZN]`、`IL10213 [ZO]`，`1 ms` 抗混叠箱式聚合至 `4 ms`）中，每线等间隔抽取 `8` 条独立无镜像完整 `256` 点（`1.024 s`）实测级密集蓝谱反射率序列（共 $N_{\text{test}} = 24$ 条，实测谱色斜率 $\beta \approx +0.27\text{–}+0.30$、非零占比 `94.4%–95.1%`；弃用 `F-11A/F-1A` 仅 `0.35 s` 的短 `DTS/RHOB` 窗以杜绝人工镜像填充），施加 $Q_{\text{true}} = 50$（$f_{\text{ref}} = 25\text{ Hz}$）与 30 dB 噪声；
   - **S2a（先验失配压力测试）**：直接把 S1 的稀疏先验 `Prior_Sparse` 用在盲实测密集 Volve 井上（如实暴露先验分布偏移代价）；
   - **S2b（合成有色密集先验 → 盲实测 Volve 井）**：纯粹用合成蓝谱密集反射系数（一阶分数差分/AR(1) 蓝谱随机模型，**比特级零 Volve 测井泄漏**）训练第二个无条件扩散先验 `Prior_DenseCol`，在盲实测 Volve 井段上评估 5 档 $Q_{\text{err}} \in \{0.0, \pm 0.10, \pm 0.20\}$。
3. **Suite S3（非平稳反射率与非恒定 $Q$ 结构错配压力测试，`fref = 25 Hz`）**：
   - **S3a（`narrow2broad`）**：精确复现 `ei_qcomp_net.m` 中 `MC+EI` 失败的“浅窄深宽”场景（$Q_{\text{err}} = 0.0$ 与 $-0.10$，各 24 道）；
   - **S3b（Volve 实测式非常-$Q$ 谱弯曲错配）**：正演数据同时包含 $Q = 50$ 衰减与 Volve 实测级正曲率谱白化弯曲 $c_2 = +1.32\times 10^{-3}\text{ /Hz}^2$（在高频端抑制衰减使谱走平），而反演算子仍假设常-$Q$（$Q_m = 50, \sigma_Q = 0.20$），如实暴露结构性物理算子错配边界。
4. **Suite S4（零衰减幻觉核查与不确定度校准审计）**：
   - **S4a（$Q_{\text{true}} = \infty$ 零衰减过补偿护栏）**：真实无衰减（仅 30 dB 噪声），模型误设 $Q_m = 50, \sigma_Q = 0.20$，检验各方法是否大面积造假高频（深窗 `[45, 75] Hz` 能量比与 SNR 退化）；
   - **S4b（后验 90% 置信区间覆盖率与 `FK_JointQ_Diff` 反演 $Q$ 精度）**：在 S1 与 S2b 全部 $Q_{\text{err}}$ 档位核查逐样点 90% 后验区间经验覆盖率。

---

## 4. 全量评价指标（零省略）与预登记硬通过/失败门控（`G0–G6`）

每张结果表必须全量输出：`SNR_all (dB)`、`SNR_deep (t > 0.6s, dB)`、`Corr_L0`（零时移相关）、`Corr_BestLag`、`BestLag_ms`（严格与 `L0` 并列）、`HF_Ratio_45_75`（深窗 `45–75 Hz` 能量比，直接监测高频幻觉）、`CI90_Cov`（SMC 后验 90% 区间覆盖率）与 `Runtime_s`。

| 门控 | 预登记硬门槛（运行前冻结，严禁事后放宽） |
|---|---|
| **`G0_Integrity_And_UnitTests`** | 运行前 `PRE_RUN_HASHES.txt` 全部源码与本方案 SHA-256 100% 匹配；MATLAB 数学单测（Kolsky $A(Q)$ 精度、`UQ-W` 恒等性、Tweedie 恒等式、SMC 权重无偏收缩检验）与 Python 完整性审计（零 Volve 泄漏、`AUDIT_ERRORS == 0`）全部通过。 |
| **`G1_S1_QExact_Advantage`** | S1（`fref=25 Hz, Qerr=0`）上，`FK_UQ_Diff`（盲用 $\sigma_Q=0.20$）的 `SNR_all` 超过 `Tikhonov_Fair`、`UQW_Wide` 与 `UQW_Calib` 均 $\ge +1.0\text{ dB}$。 |
| **`G2_S1_QErr_Resilience`** | S1（`fref=25 Hz`）核心假说验证：① `FK_UQ_Diff` 在 `Qerr = +10%` 与 `-10%` 相对 `Qerr = 0` 的 `SNR_all` 损失均 **$< 3.0\text{ dB}$**（显著优于 `MC+EI` 的 `4.41 / 6.90 dB` 崩塌）；② 在 `Qerr ∈ {±10%, ±20%}` 四档均值上，`FK_UQ_Diff` 超过 `UQW_Calib`、`UQW_Wide`、`SC_a_Sparse` 与 `SC_a_Dense` 均 $\ge +0.5\text{ dB}$。 |
| **`G3_S1_SMC_And_Marg_Ablation`** | S1（`fref=25 Hz`, `Qerr ∈ {±10%, ±20%}` 均值）上，`FK_UQ_Diff` 超过 `DPS_FixedQ` 与 `FK_FixedQ` 均 $\ge +1.0\text{ dB}$，且相对 `DPS_UQ_Marg` 的 `SNR_all` 增益 $\ge +0.2\text{ dB}$。 |
| **`G4_S2b_BlindVolve_Dense`** | 盲实测 Volve 密集有色测井 S2b（`Qerr ∈ {0, ±10%, ±20%}` 5 档均值）上，`FK_UQ_Diff` 超过 `UQW_Calib` 与 `SC_a_Dense` 均 $\ge +0.3\text{ dB}$，且零时移相关 `Corr_L0` 不劣于 `UQW_Calib`（$\ge -0.005$）。 |
| **`G5_S3a_Narrow2Broad`** | 非平稳 `narrow2broad`（`Qerr=0`）上，`FK_UQ_Diff` 满足 `SNR_all >= UQW_Calib - 0.5 dB` 且深窗 `40–70 Hz` 能量比 $\ge 0.75$（证明克服 `MC+EI` 丢真高频缺陷）。 |
| **`G6_Hallucination_And_Calib`** | S1 与 S2b 的 `Qerr ∈ {0, ±10%}` 上，深窗 `HF_Ratio_45_75 ∈ [0.45, 1.40]`（无剧烈高频幻觉），且 90% 后验区间经验覆盖率 `CI90_Cov ∈ [0.75, 0.98]`。 |

**止损裁决原则**：若 `G2` 或 `G4` 未通过，说明 `FK-UQ-Diff` 未能实质战胜 `UQW_Calib / SC-a` 或无法泛化到真实密集有色测井反射率，必须在 `RESULTS_ZH.md` 第 0 节如实直述失败项并**停止向大型 2D/3D 扩散投入**，绝不事后放宽门槛。
