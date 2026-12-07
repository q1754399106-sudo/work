# Volve 叠前 AVO 井震闭环 P0-5 预登记整改、红队缺陷修复补跑与完整性审计报告（存在待修复缺陷：实测端未通过全套 C1–C5 门控）

> **文档状态与科研诚信定性声明（Iron Rule #4）**：
> 1. 历史冻结目录 `volve_avo_well_tie_20261128` 全程保持 **100% 只读零改动**。
> 2. 本工程 `volve_avo_p0_redesign_20261202` 首先按 `PLAN_ZH.md` 第 1–3 节完成了 **v1 原始预登记冻结运行**（31 份冻结文件与全部 8 组原始 `run_summary.json` 已不可变归档于 `PRE_RUN_HASHES_V1_PREREG.txt` 与 `outputs/v1_prereg_archive/`），**v1 原始预登记裁决为 `0/8 PASS`（全部 FAIL）**。
> 3. 随后独立红队代码复核查实了 **6 项明确的实现缺陷 / 物理接线失误**（① `conditioning.py` `compute_oblique_t_star` 固定 `vp_ref` 违反逐层 Snell 定律，低估 `0.8–2.4 s` 斜路径 $\Delta\tau$ 达 `1.8×–4.3×`；② `production_hooks.py` `_estimate_cmp_shuey_noise_psd_fa` 跨 `0.15–2.51 s` 静态中位数失配，被浅层 `64×` 强振幅污染；③ `production_hooks.py:652` 64-CMP 时域相干叠加求质心；④ `pipeline.py:351-353` Gate 1 在 `32.0°` 误触扩展分支并丢弃抛物线 RMO；⑤ `production_hooks.py` Morozov 静默未收敛；⑥ `plotting.py` Fig. 2/3 未按 `-ref_phase_deg` 统一至零相位参考框架）。
> 4. 在**不修改任何 C1–C5 预登记门槛**的前提下，本轮完成了上述 6 项实现缺陷修复、补充了 4 项回归单元测试（`pytest -v` **19/19 PASSED**）、于运行前重新锁定 `PRE_RUN_HASHES.txt`（32/32 比特一致），并执行了 **Rev 2 事后缺陷修复补跑（Post-hoc Bug-Fix Remediation，非原始预登记确认）**。补跑结果显示：全部 16/16 次补偿 Morozov 均正常收敛，64-CMP 区域纯盲 Q 恢复至物理区间（`F-11 A: 64.56 / A2-EB 79.16`，`F-1 A: 90.07 / A2-EB 120.00`），盲井 `F-1 A` 纯盲 `M3` 在公平 `PB_IndivRefPhase` 下全面逼近 `M4_Oracle`（`r(P)=0.888, r(G)=0.684, |Δθ_AVO|=4.44°, Kennett PASS`），但**全部 8 组补跑总门控仍为 `0/8 PASS`（全部 FAIL）**，**不构成 Volve 实测端 AVO 闭环完成**。

---

## 第 0 节：预登记裁决与事后缺陷修复补跑未通过项直述（FAIL-First）、根因定位与优劣对称声明

严格遵循科研诚信六条铁律与客观表述规则，优先于任何正面结果直述 **v1 原始预登记裁决**与 **Rev 2 事后缺陷修复补跑**的全部未通过项、实现缺陷根因与物理限制边界。

### 0.1 原始 v1 预登记裁决（不可变归档）vs Rev 2 事后缺陷修复补跑（非原始预登记确认）对照

| Run ID | 分类 | v1 原始预登记（已归档）：Q_est / Morozov / PB NRMSE(G) [M0→M3→M4] / Verdict | Rev 2 事后修复补跑（非预登记确认）：Q_est / Morozov / PB NRMSE(G) [M0→M3→M4] / Verdict |
| :--- | :--- | :--- | :--- |
| `smoke_p0_blind` | PreReg_Synth | `Q=52.68` / conv (`maxG=102.7x`) / `0.657→0.379→0.304` / **FAIL** (4/5, C5 FAIL) | `Q=54.39` / conv (`maxG=40.8x`) / `0.595→0.356→0.302` / **FAIL** (3/5, C2/C5 FAIL) |
| `volve_f11a_measured_vspq_reg_blind` | PreReg_MainWell | `Q=33.47` / **未收敛** (`ratio=2.98, maxG=182.9x`) / `0.796→0.781→0.989` / **FAIL** (1/5) | `Q=64.56` / conv (`ratio=0.993, maxG=19.7x`) / `0.796→1.050→1.036` / **FAIL** (0/5) |
| `volve_f11a_measured_vspq_reg_a2eb` | PreReg_MainWell | `Q=42.21` / conv (`maxG=106.2x`) / `0.796→0.996→0.989` / **FAIL** (2/5) | `Q=79.16` / conv (`ratio=0.846, maxG=11.6x`) / `0.796→1.045→1.036` / **FAIL** (0/5) |
| `volve_f11a_provisional_vspq_reg_a2eb` | PreReg_Sensitivity | `Q=42.21` / conv (`maxG=106.2x`) / `0.796→0.996→1.021` / **FAIL** (2/5) | `Q=79.16` / conv (`ratio=0.846, maxG=11.6x`) / `0.796→1.045→1.023` / **FAIL** (0/5) |
| `volve_f1a_blind_reg_blind` | PreReg_BlindWell | `Q=32.14` / **未收敛** (`ratio=6.22, maxG=365.7x, rG=0.015`) / `0.979→1.117→0.941` / **FAIL** (2/5) | `Q=90.07` / conv (`ratio=0.981, maxG=17.4x, rG=0.684`) / `0.979→0.939→0.941` / **FAIL** (2/5, C1/C4 PASS, Kennett PASS) |
| `volve_f1a_blind_reg_a2eb` | PreReg_BlindWell | `Q=37.34` / **未收敛** (`ratio=4.11, maxG=370.5x, rG=-0.009`) / `0.979→1.053→0.941` / **FAIL** (1/5) | `Q=120.00` / conv (`ratio=0.831, maxG=8.6x, rG=0.712`) / `0.979→0.933→0.941` / **FAIL** (2/5, C1/C5 PASS, Kennett PASS) |
| `volve_f11a_ablation_local50_a2eb` | PreReg_Ablation | `Q=29.89` / **未收敛** (`ratio=5.55, maxG=207.8x`) / `0.796→1.028→0.989` / **FAIL** (1/5) | `Q=120.00` / conv (`ratio=0.943, maxG=4.6x`) / `0.796→0.922→1.036` / **FAIL** (0/5) |
| `volve_f11a_ablation_single25_a2eb` | PreReg_Ablation | `Q=120.00` (`1000/Q=-143.4±111.1`) / conv (`4.5x`) / `0.796→0.927→0.989` / **FAIL** (0/5) | `Q=120.00` (`1000/Q=-51.3±60.1`) / conv (`4.6x`) / `0.796→0.922→1.036` / **FAIL** (0/5) |

- **反超主推 / 恶化项核查（v1 vs Rev 2 总览对照表）**：v1 原始预登记（`0/8 PASS`）与 Rev 2 事后缺陷修复补跑（`0/8 PASS`）均未通过全套 C1–C5 总门控；Rev 2 修复实现缺陷后消除了全部 4 次 Morozov 未收敛与 `106×–370×` 过增益崩溃，但在 `smoke_p0_blind` Protocol B 中 `M2_ConvInvQ (0.345)` 略优于 `M3_Proposed (0.356)`（触发 `C2 FAIL`），且在 `F-1 A` 与 `F-11 A` 上 `M1_Ctrl / M2_ConvInvQ` 及未补偿 `M0_Raw` 仍在多项指标上高于 `M3_Proposed`（详见第 3 节全部 8 张零省略展开表）。

### 0.2 Rev 2 全部 8 组事后补跑未通过项逐项拆解（FAIL-First）

1. **合成基准（`smoke_p0_blind`）：`3/5 PASS`，`C2` 与 `C5` 报 `FAIL`**
   - 盲估 Q 误差进一步收敛至 **`54.39` vs 真值 `55.52`（偏差 `-2.0%`）**；Protocol A 下 `M3_Proposed` 的 `NRMSE(G)` 从 `0.917` 骤降至 **`0.172`**（逼近 `M4_Oracle = 0.164`，远优于 `M2_ConvInvQ = 1.017`），`|Δθ_AVO|` 从 `120.92°` 收敛至 `5.73°`，1D 弹性 Kennett 检验通过（`0.786 < 0.843`）。
   - **未通过项**：① `C2` 在 Protocol B 下失败——`M3_Proposed NRMSE(G) = 0.356` 较 `M0_Raw (0.595)` 虽降 `40.2%`，但略逊于 `M2_ConvInvQ (0.345)` 差 `+0.011`（`r(G): 0.939` vs `M2 0.966`），原因系中性 `wav_cb` 抽自未补偿 `M0_Raw`，高频衰减更大的 `M0` 子波与欠补偿 `M2` 在带通内更接近，而 `M3` 在 `|Δθ_AVO| = 0.29°`（vs `M2 3.41°`）与 `rel_G_RMS = 0.682/0.717`（vs `M2 0.570/0.717`）上更准确；② `C5` 失败——远角 `[42, 65] Hz` 增幅 `+6.94 / +9.08 dB > +6.0 dB`（同期真值 `M4_Oracle` 亦为 `+6.43 / +8.38 dB`），因该频段与 38 Hz 雷克有效信号通带 `F_sig = [7.8, 64.5] Hz` 重叠。
2. **主井 `15/9-F-11 A` 区域 64-CMP 测试（3 组：`reg_blind`、`reg_a2eb`、`provisional_vspq_reg_a2eb`）：均 `0/5 PASS / FAIL`**
   - **Gate 0 仍为 `FAIL`**：完整 25 CDP（`hw=4`）下原始近角井震相关 `0.815`（`lag=0.0 ms`），但目标窗远近角谱斜率降为 **`-0.00330 /Hz`**（`near fc = 17.22 Hz, far fc = 16.76 Hz`），表明该井处 Hugin 目标窗缺乏明显的物理远近角高频衰减。
   - **修复实现缺陷后的真实物理表现**：消除 `compute_oblique_t_star` 固定 `vp_ref` 与静态噪声谱缺陷后，64-CMP 区域纯盲 Q 从失真的 `33.47` 回归至 **`64.56`**（`1000/Q = +15.49 ± 4.52`，标准误再降 `2.6×`；`A2-EB = 79.16`，接近上游未偏移 `pz_up` 的 `75.8`），Morozov 全部收敛（`c = 0.050 / 0.126`, `maxG = 19.67x / 11.59x`, `Far HF Δ = -1.44 / -0.94 dB`），`M3_Proposed` 与实测 VSP `M4_Oracle` 表现高度一致（Protocol A `NRMSE(G): 0.930 / 0.985` vs `M4 0.997`；Protocol B `r(P): 0.853 / 0.871` vs `M4 0.863`，`Horizon R²: 0.779 / 0.777` vs `M4 0.772`）。
   - **未通过项**：`F-11 A` 未补偿 `M0_Raw` 的 `rel_G_RMS = 1.458` 已高于 Zoeppritz 合成 `1.078`（高 `+35%`），任何在参考窗 $\alpha$ 标定下提升深层能量的反 Q 补偿（包括实测 VSP `M4_Oracle`、`Q=79` `M3` 及 `Q=120` 消融）均使 Protocol B `NRMSE(G)` 升至 `0.922–1.050`（高于 `M0_Raw 0.796`）、`NRMSE(P)` 升至 `0.869–0.923`（`C1 FAIL`）且 1D Kennett `1.727–1.769 > M0 1.613`（`C5 FAIL`）；同时在 `F-11 A` 上常规 `M1_Ctrl / M2_ConvInvQ`（`NRMSE(G) = 0.830/0.815`, `r(G) = 0.893/0.899`, `|Δθ| = 3.83°/3.85°`）全面高于 `M3_Proposed` 与 `M4_Oracle`。
3. **跨井盲井 `15/9-F-1 A` 区域 64-CMP 测试（2 组：`reg_blind`、`reg_a2eb`）：均 `2/5 PASS / FAIL`**
   - **`Gate 0 PASS`**（`near fc = 15.05 Hz > far fc = 13.51 Hz`, `slope_drop = +0.03163 /Hz`, `corr = 0.671`, `lag = -16.0 ms`）。
   - **修复实现缺陷后的显著逆转**：区域 64-CMP 盲估在 `F-1 A` 速度场下由 v1 崩溃值 `32.14` 修正为 **`Q_blind = 90.07`**（`1000/Q = +11.10 ± 4.74`，`alt_Q(c_s=2.0) = 103.5`；`A2-EB` 因 `|11.10 - 8.33| < SE = 4.74` 诚实收缩至 `Q = 120.00`），Morozov 全部收敛（`c = 0.079 / 0.251`, `maxG = 17.36x / 8.55x`）。在公平 `PB_IndivRefPhase` 下：
     - 纯盲 `reg_blind` `M3_Proposed`：**`r(P): 0.344 -> 0.888`**、**`r(G): 0.288 -> 0.684`**、**`NRMSE(G): 0.979 -> 0.939`**、**`|Δθ_AVO|: 19.97° -> 4.44°`**、`ref_φ = +10.0°`，与实测 VSP `M4_Oracle`（`r(P)=0.882, r(G)=0.679, NRMSE(G)=0.941, |Δθ|=4.56°`）几乎重合（**`C1 / C4 / Kennett (0.972 < 0.997)` 均 PASS**）；
     - 收缩版 `reg_a2eb` `M3_Proposed`：**`r(P): 0.344 -> 0.900`**、**`r(G): 0.288 -> 0.712`**、**`NRMSE(G): 0.979 -> 0.933`**、**`|Δθ_AVO|: 19.97° -> 4.33°`**、`Far HF Δ = +5.38 dB <= +6.0 dB`（**`C1 / C5 / Kennett (0.974 < 0.997)` 均 PASS**）。
   - **未通过项（实事求是直述）**：① **Protocol B 下 `M1_Ctrl / M2_ConvInvQ` 反超 `M3_Proposed`**：在修正后的合理 `Q = 90–120` 下，常规固定水准 `M1_Ctrl (NRMSE(G)=0.910/0.913, r(G)=0.776/0.759)` 与 `M2_ConvInvQ (0.913/0.916, r(G)=0.774/0.754)` 在 `NRMSE(G)` 与 `r(G)` 上均优于 `M3_Proposed (0.939/0.933, 0.684/0.712)`，且 `M3` 相对 `M0` 的 `NRMSE(G)` 降幅仅 `4.1%–4.7%`（未达 `>= 10%` 红线），故 `C2 FAIL`；② **Protocol A 下 `r(G)` 与 `|Δθ_AVO|` 失效**：因斜井 `F-1 A` 垂直超级道集存在 `-16.0 ms` 视时移与全频带噪声，Protocol A 下 `M0/M3/M4` 的 `r(G)` 均接近零或为负（`-0.020 / -0.087 / -0.149`），`|Δθ_AVO|` 由 `33.19°` 略增至 `34.54° / 39.68°`（`C3 FAIL`）；③ `reg_blind` 远角高频 `Far HF Δ = +7.18 dB` 略超 `+6.0 dB`（`C5 FAIL`；同期 `M4_Oracle` 亦为 `+8.17 dB`）。
4. **孔径消融（2 组：`local50_a2eb` 与 `single25_a2eb`）：均 `0/5 PASS / FAIL`**
   - 空间标准误 `SE(1000/Q)` 随孔径严格单调下降：`±60.08`（单井 25 CDP，`1000/Q = -51.27` 负值发散）→ `±11.89`（本地 50 CDP `608 m`，`1000/Q = +13.05`，8 块仍在 `-61.9 ~ +59.3` 剧烈震荡）→ `±4.52`（区域 64 CMP `3195 m`，降幅 `92.5%`）。两组因标准误超过均值距先验之差，经 `A2-EB` 收缩至 `Q = 120.0`（`eb_f = 0.000`），同样受 `F-11 A` `Gate 0 FAIL` 限制而全部 `FAIL`。

### 0.3 核心异常、v1 实现缺陷与反例的定量根因解释（Iron Rule #5）

1. **v1 区域盲估 `Q ≈ 32–33` 崩溃的真实主因是两项实现缺陷（而非单纯的 PrSDM 迁移拉伸）**：
   - **实现缺陷 1（`conditioning.py` 固定 `vp_ref` 违反逐层 Snell 定律）**：v1 将 `compute_oblique_t_star` 中全部深度的水平慢度锁死在目标层 $V_p(2.596\text{ s}) = 3923\text{ m/s}$，而 `offset_to_angle_gather` 使用逐深度局部入射角 $\theta(t_0)$，导致 `0.8–2.4 s` 斜路径时差 $\Delta\tau$ 被低估 `1.8×–4.3×`，将 `1000/Q` 人为放大 `2×–3×`。
   - **实现缺陷 2（`production_hooks.py` 全局静态中位数噪底跨 `64×` 浅深振幅衰减）**：v1 对 `0.15–2.51 s` 全时段取单一全局中位数噪声谱，而浅层 `0.2–0.8 s` 振幅比 `1.6–2.2 s` 强 `8×`（功率 `64×`），导致中深层窗口被高估噪底淘汰、中浅层 `0.95–1.43 s` 因近远角减噪不对称产生虚假负斜率。
   - 修复上述两项实现缺陷与 `near_centroid_hz` 相干叠加缺陷后，64-CMP 区域盲估立即恢复至 **`Q = 64.56`（`F-11 A`）与 `Q = 90.07`（`F-1 A`）**（`10-30 Hz` 子带 `+20.45 / +19.52`，`30-55 Hz` 仍有 `+37.88 / +44.60` 的残余迁移拉伸高频偏置，说明高频段仍存在次级 PrSDM 拉伸效应，但全柱主偏置已由修复实现缺陷消除）。
2. **为何盲井 `F-1 A` Protocol B 下 `r(P)=0.888–0.900, r(G)=0.684–0.712, |Δθ|=4.3°`，但 `NRMSE(G)` 仅降至 `0.933–0.939` 且 `M1/M2` 反超？**
   - 直接目视核查 `outputs/volve_f1a_blind_reg_blind/Fig2_dual_protocol_avo.png` 与 `run_summary.json` 查实：盲井 `F-1 A` 的参考窗 $\Omega_{\text{ref}} = [2.38, 2.56]\text{ s}$（强 Chalk 反射）相对目标窗 Hugin 的地震/合成振幅比极不平衡，导致严格在 $\Omega_{\text{ref}}$ 标定的全局标量 $\alpha$ 仅 `0.048–0.089`，使 `M3 / M4` 标定后目标窗振幅虽波形高度一致（`r(P)=0.888, r(G)=0.684`）、极化角误差仅 `4.4°`，但绝对幅值仅为合成的 `~10%–15%`，进而把 `NRMSE(G)` 下限锁在 `~0.93–0.94`；而固定水准 `M1/M2`（`wang_sigma2 = 0.02`）在浅层参考窗增益较小，得到更大 $\alpha = 0.095–0.113$，因而获得略低的 `NRMSE(G) = 0.910–0.916`。
3. **为何 `F-11 A` 在修复 `hw=4`（全 25 CDP）后出现 `Gate 0 FAIL` 且全补偿组均不及 `M0_Raw`？**
   - 全 25 CDP 叠加后，`F-11 A` Hugin 目标窗远近角谱斜率降为 `-0.00330 /Hz`（几乎无远角额外衰减），且 `M0_Raw` 的梯度比 `rel_G_RMS = 1.458` 已高于合成 `1.078` 达 `35%`，故即便使用实测 VSP `M4_Oracle (Q=109.5)` 或先验 `Q=120`，都会使 `rel_G_RMS` 进一步偏高（`1.52–1.55`），推高整体 `NRMSE(G)`。

### 0.4 对称性评估：已证实优势 vs 已证实限制与代价

| 维度 | 已证实优势（可核查数据与测试依据） | 已证实限制与代价（前提、失效边界与未解缺陷） |
| :--- | :--- | :--- |
| **工程正确性与数学不变量（全部 5 项 P0-5 + 6 项 Rev 2 缺陷修复）** | `pytest -v` **19/19 PASSED**（含逐层 Snell、Gate 1 `32°==ProtocolB`、非相干质心+10×非平稳衰减、`morozov_converged` 四项新增回归测试）；Rev 2 `PRE_RUN_HASHES.txt` **32/32** 比特一致且完整保留 `PRE_RUN_HASHES_V1_PREREG.txt` 与 `outputs/v1_prereg_archive/`；`hw=4` 准确加载全部 25 CDP；Gate 1 `32.0°` 在全部 8 组运行中与 Protocol B 严格一致（误差 `< 1e-6`）；AST+数值双证无 `15.0` 硬截断且 $f \le f_b$ 角度不变性 `< 1e-11`；目视验证 Fig. 2/3 零相位对齐图件与表内指标一致。 | Rev 2 属于**事后缺陷修复补跑（非原始预登记确认）**，不能替代或覆盖 v1 原始 `0/8 PASS` 预登记裁决；全 8 组完整运行耗时 `761.1 s`。 |
| **多 CMP 区域 `CW-BOSR`（64 CMP, `3.20 km`）** | 成功从 OSDU S3 流式抽取 `3.20 km` 64-CMP 区域测网；修复逐层 Snell 与局部噪底缺陷后，将 8 块刀切标准误从单井 `±60.08`、本地 50-CDP `±11.89` 压缩 `92.5%` 至 `±4.52–4.74`，区域纯盲 Q 恢复至物理区间（`64.56 / 90.07`，`A2-EB: 79.16 / 120.00`），且对 `vsp_q_profile` 保持比特级零泄漏。 | 在高频子带 `30–55 Hz` 仍可见残余 PrSDM 迁移拉伸正偏置（`+37.9 ~ +44.6`），且估计值对局部井速度模型存在一定敏感性（`F-11 A` 速度场得 `64.6`，`F-1 A` 速度场得 `90.1`）。 |
| **频变 Shuey Wiener `SatDamp_Wiener_P0` 算子** | 全 8 组 16/16 次调用 Morozov **100% 收敛**（`ratio = 0.744–0.993`），彻底消除历史标量 Morozov 噪爆与 v1 `106×–370×` 崩溃；合成 Protocol A `NRMSE(G)` 达 **`0.172`**（vs `M0 0.917`, `M2 1.017`）；盲井 `F-1 A` Protocol B 下纯盲 `M3` 取得 `r(P)=0.888–0.900`、`r(G)=0.684–0.712`、`|Δθ|=4.33°–4.44°` 且 Kennett 全波检验通过。 | 实测双井均未通过全套 C1–C5 门控（`0/8 PASS`）：在 `F-1 A` Protocol B 中 `M1/M2` 固定水准基线在 `NRMSE(G)` 与 `r(G)` 上仍反超 `M3`；在 `F-11 A`（`Gate 0 FAIL`）上 `M3` 与 `M4_Oracle` 均未优于 `M0_Raw`；在合成 Protocol B 中 `M2 (0.345)` 略优于 `M3 (0.356)`。 |

---

## 第 1 节：代码—主张逐行接线与双版本哈希冻结核查表（Iron Rule #2）

以下逐行核对全部 P0-5 改造及 Rev 2 缺陷修复在冻结代码中的精确路径、行号、运行期开机态与 `PRE_RUN_HASHES.txt` 锁定状态（32/32 文件 SHA-256 比特级一致；v1 原始 31 份冻结哈希归档于 `PRE_RUN_HASHES_V1_PREREG.txt`）：

| 模块 / 修复项 | 精确文件路径与行号 | 主流程接线、开机态与实测作用幅度核查 | Rev 2 运行前 SHA-256 锁定 |
| :--- | :--- | :--- | :--- |
| **P0-5a：`io_volve.py hw=4` 与 64-CMP 区域加载** | `src/volve_avo/io_volve.py:243, 248`（`half_width=4`）；`:345`（`load_volve_regional_cmp_pool`） | 全部 7 组 Volve 实测运行 `n_cdps_supergather == 25`（`F-11 A: 2500` 道，`F-1 A: 2380` 道）；OSDU S3 区域测网精确载入 `64` CMP（`3195.4 m`）。 | `io_volve.py` **一致** |
| **P0-5b + Rev2-1/2/3：逐层 Snell + 局部噪底 + 非相干质心多 CMP `CW-BOSR`** | `src/volve_avo/conditioning.py:129-172`（逐深度 `p=sinθ/Vp(t0)`）；`src/volve_avo/production_hooks.py:553`（单道集局部邻窗噪底）、`:705-720`（ROI 非相干质心）、`:816-865`（块内同窗无偏均值 Shuey 噪底）；经 `operators.py:210` 接线 | 真实接入 `M1/M2/M3` 的 `t_star_est`；64-CMP 8 块刀切 `SE = ±4.52–4.74`，区域盲估 `Q = 64.56 / 90.07`（`A2-EB: 79.16 / 120.00`）；单元测试证实比特级零 VSP 泄漏与抗 96 ms 倾角 / 10× 非平稳衰减。 | `conditioning.py`、`production_hooks.py`、`operators.py` **一致** |
| **P0-5c + Rev2-5：频变 Wiener `SatDamp`（无 `15.0` 硬截断 + Morozov 收敛标志）** | `src/volve_avo/production_hooks.py:79`（Shuey PSD）、`:167, 234`（频变噪声界与权重）、`:259, 389-410, 464-478`（`morozov_converged`, 无硬截断 `gain_all`）；经 `operators.py:254, 257` 接线 | 全 8 组 16/16 次调用均 `active=True`、`has_hard_gain_cap=False`、`morozov_converged=True`（`ratio = 0.744–0.993`）；`λ_stop / λ_in ≈ 48×–58×`（实测）至 `5072×`（合成），`maxG_all = 4.61×–40.82×`。 | 同上 **一致** |
| **P0-5d + Rev2-4/5：`PB_IndivRefPhase` + Gate 1 RMO 修复 + 零相位对齐图件** | `src/volve_avo/pipeline.py:101`（独立参考窗相位）、`:286`（中性 `m0_cb`）、`:330`（Protocol B）、`:348-415`（Gate 1 统一 `condition_gather` RMO）、`:440-465`（单 CDP & Kennett 5 方法）；`src/volve_avo/plotting.py:124-220`（`-ref_phase_deg` 零相位对齐） | 全 8 组 `protocol_b_phase_scheme == "PB_IndivRefPhase"`，Gate 1 `32.0°` 与主 Protocol B 100% 比特一致（经自动化审计核验），目视检查 `Fig2/Fig3` 已消除相位错框与 `28°→32°` 跳变。 | `pipeline.py`、`plotting.py` **一致** |
| **P0-5e + Rev2-6：稳健 RMS `rel_g_ratio` + CWD 无关路径 + 逐行全量审计** | `src/volve_avo/avo_metrics.py:250, 253`；`scripts/run_volve_experiment.py:34`；`scripts/render_and_audit_p0_report.py:275-320` | 全部 80 行 `rel_g_ratio_obs` 稳定在 `0.27–2.60`（零发散），并列保留旧单点列 `rel_g_point_obs`；逐行机械审计 80/80 表格行、Gate 1 一致性与 32/32 哈希全部 `AUDIT_ERRORS=0`。 | `avo_metrics.py`、`run_volve_experiment.py`、`render_and_audit_p0_report.py` **一致** |

---

## 第 2 节：阶梯边际归因分析（Iron Rule #3）

严格按模块与阶段拆分正/负边际效应，绝不把数据修复或单一模块收益张冠李戴：

1. **数据端修复（`hw=2 [9 CDP]` → `hw=4 [25 CDP]`）对 `F-11 A` 未补偿基线 `M0_Raw` 的纯边际贡献**：
   - 原始近角井震相关：`0.806 -> 0.815`（`+0.009`，单井统计持平）；Protocol A `M0_Raw NRMSE(G)` `1.329 -> 1.085`（`-0.244`）；Protocol B `M0_Raw NRMSE(G)` `1.016 -> 0.796`（`-0.220`），`|Δθ_AVO|` `11.70° -> 6.58°`；同步暴露 `Gate 0 slope_drop = -0.00330 /Hz`（`FAIL`）。
2. **固定合理 Q 下“历史标量 Morozov → 频变 Wiener `SatDamp_Wiener_P0`”的纯算子边际贡献**：
   - `F-11 A` 实测 VSP `M4_Oracle (Q=109.47)`：Protocol A `NRMSE(G)` `1.608 -> 0.997`（降 `38.0%`）、`Far HF Δ` `+10.41 -> -6.06 dB`；Protocol B `NRMSE(G)` `1.593 -> 1.036`（降 `35.0%`）、`Horizon R²` `0.417 -> 0.772`、`Far HF Δ` `+9.77 -> -0.45 dB`。
   - 合成基准 `smoke_p0_blind`：Protocol A `M3 NRMSE(G)` 由历史 `0.387` 与 v1 `0.281` 降至 **`0.172`**（`M4 = 0.164`），`|Δθ_AVO|` 降至 `5.73°`（Protocol B `0.29°`）；但 Protocol B 下中性 `M0_Raw` 子波导致 `M3 NRMSE(G) = 0.356` 略高于 `M2_ConvInvQ (0.345)`。
3. **Rev 2 三项 `CW-BOSR` 实现缺陷修复（逐层 Snell + 局部噪底 + 非相干质心）的边际影响（v1 → Rev 2）**：
   - **盲估 Q 与收敛性**：`F-11 A` 64-CMP `Q_blind` `33.47 -> 64.56`（`SE: ±11.55 -> ±4.52`），Morozov 由未收敛（`ratio=2.98, maxG=183x`）变为收敛（`ratio=0.993, maxG=19.7x`）；`F-1 A` 64-CMP `Q_blind` `32.14 -> 90.07`（`SE: ±9.94 -> ±4.74`），Morozov 由未收敛（`ratio=6.22, maxG=366x`）变为收敛（`ratio=0.981, maxG=17.4x`）。
   - **盲井 `F-1 A` AVO 指标逆转**：Protocol B 下纯盲 `M3_Proposed` 的 `r(P)` 由 `0.396 -> 0.888`（`+0.492`）、`r(G)` 由 `0.015 -> 0.684`（`+0.669`）、`NRMSE(G)` 由 `1.117 -> 0.939`（`-0.178`）、`|Δθ_AVO|` 由 `14.61° -> 4.44°`、Kennett 由 `FAIL (1.049)` 逆转为 `PASS (0.972 < 0.997)`；但 `M1/M2` 固定水准基线在同 `Q=90` 下同步改善至 `NRMSE(G) = 0.910/0.913`，反超 `M3`。
4. **`F-11 A` 多 CMP 空间孔径消融阶梯（Rev 2：`Single-25CDP [0 m] → Local-50CDP [608 m] → Regional-64CMP [3195 m]`）**：
   - 估 Q 标准误严格单调下降：`±60.08 → ±11.89 → ±4.52`（总降幅 `92.5%`）；
   - 因 `F-11 A` 自身 `Gate 0 FAIL`（`rel_G_RMS = 1.458 > 1.078`），高 `Q=120` 回退组（`Single-25 / Local-50`）因补偿幅度更弱而取得较低的 Protocol B `NRMSE(G) = 0.922`（相对 `Regional-64CMP` 的 `1.045/1.050`），但仍高于未补偿 `M0_Raw (0.796)`。

---

## 第 3 节：Rev 2 事后缺陷修复补跑全部 8 组全量零省略原始 JSON 机械导出表（Iron Rule #1）

> 本文件由 `scripts/render_and_audit_p0_report.py` 直接从 `outputs/*/run_summary.json` 机械导出，未做任何人工删行、删列或选择性裁剪。

## 总览表：全部 8 组预登记实验门控、Q 估计与频变 Wiener SatDamp 算子诊断

| Run ID | 分类 | n_CDP(SG) | n_CMP(Reg) | Q_est | Q_vsp | Gate0(corr/lag/slope) | C1 | C2 | C3 | C4 | C5 | Verdict | Comp[M3] c / λ_in / λ_stop / maxG / G_15_30(n,f) / G_30_50(n,f) | Comp[M4] c / maxG / G_30_50(f) | FullWave |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| `smoke_p0_blind` | PreReg_Synth | syn | 1 | 54.39 | 55.52 | 0.896/+0.0/+0.00279 | PASS | **FAIL** | PASS | PASS | **FAIL** | **FAIL** | `5.01e-01` / `1.11e-04` / `5.63e-01` / `40.82x` / 2.92,3.30 / 7.58,11.27 | `7.94e-01` / `35.68x` / 9.16 | PASS |
| `volve_f11a_measured_vspq_reg_blind` | PreReg_MainWell | 25 | 64 | 64.56 | 109.47 | 0.815/+0.0/-0.00330 | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | `5.01e-02` / `1.23e-03` / `7.09e-02` / `19.67x` / 8.84,9.37 / 5.34,3.48 | `1.58e-01` / `9.32x` / 2.57 | **FAIL** |
| `volve_f11a_measured_vspq_reg_a2eb` | PreReg_MainWell | 25 | 64 | 79.16 | 109.47 | 0.815/+0.0/-0.00330 | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | `1.26e-01` / `3.10e-03` / `1.78e-01` / `11.59x` / 5.70,5.96 / 3.79,2.69 | `1.58e-01` / `9.32x` / 2.57 | **FAIL** |
| `volve_f11a_provisional_vspq_reg_a2eb` | PreReg_Sensitivity | 25 | 64 | 79.16 | 57.74 | 0.815/+0.0/-0.00330 | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | `1.26e-01` / `3.10e-03` / `1.78e-01` / `11.59x` / 5.70,5.96 / 3.79,2.69 | `3.98e-03` / `65.89x` / 9.30 | **FAIL** |
| `volve_f1a_blind_reg_blind` | PreReg_BlindWell | 25 | 64 | 90.07 | 109.47 | 0.671/-16.0/+0.03163 | PASS | **FAIL** | **FAIL** | PASS | **FAIL** | **FAIL** | `7.94e-02` / `1.81e-03` / `8.77e-02` / `17.36x` / 4.63,10.26 / 6.91,7.31 | `5.01e-02` / `16.16x` / 8.84 | PASS |
| `volve_f1a_blind_reg_a2eb` | PreReg_BlindWell | 25 | 64 | 120.00 | 109.47 | 0.671/-16.0/+0.03163 | PASS | **FAIL** | **FAIL** | **FAIL** | PASS | **FAIL** | `2.51e-01` / `5.72e-03` / `2.77e-01` / `8.55x` / 3.07,5.30 / 3.98,3.86 | `5.01e-02` / `16.16x` / 8.84 | PASS |
| `volve_f11a_ablation_local50_a2eb` | PreReg_Ablation | 25 | 50 | 120.00 | 109.47 | 0.815/+0.0/-0.00330 | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | `6.31e-01` / `1.55e-02` / `8.92e-01` / `4.61x` / 2.85,2.92 / 1.91,1.46 | `1.58e-01` / `9.32x` / 2.57 | **FAIL** |
| `volve_f11a_ablation_single25_a2eb` | PreReg_Ablation | 25 | 1 | 120.00 | 109.47 | 0.815/+0.0/-0.00330 | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | `6.31e-01` / `1.55e-02` / `8.92e-01` / `4.61x` / 2.85,2.92 / 1.91,1.46 | `1.58e-01` / `9.32x` / 2.57 | **FAIL** |

- **反超主推 / 恶化项核查（8 组总览表）**：全部 8 组预登记运行中总门控 `Verdict PASS` 计 **0/8** 组；所有未通过项及各方法反超 `M3_Proposed` 的指标均于下方 8 张展开表中 100% 逐项列出。

## 详表 `smoke_p0_blind`（PreReg_Synth：合成冒烟（P0-5：单道集 CW-BOSR + 频变 Wiener SatDamp + PB_IndivRefPhase））

- 盲估 Q 诊断：`CW_BOSR_Regional_PureBlind_P0`，`n_cmps=1`，`n_groups=7`（`delete_one_time_window`），孔径 `0.0 m`（`is_regional_transect=False`），`1000/Q = +18.39 ± 3.73`，子带 `10-30 Hz = +11.93` / `30-55 Hz = +7.34`，CW 尺度对照 `alt_Q(c_s=2.0) = 54.5`，`eb_f=None`，`Q_final=54.39`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=5.01e-01`（`morozov_conv=True, ratio=0.944`），`F_sig=[7.8, 64.5] Hz`，`SNR_inband=35.9 dB`，`λ_in=1.11e-04`，`λ_stop=5.63e-01`，`fb_far=250.0 Hz`，`maxG_all=40.82x`（`maxG_tar=30.29x`, `hard_cap=False`），`G_15_30(n/f)=2.92/3.30`，`G_30_50(n/f)=7.58/11.27`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=7.94e-01`（`morozov_conv=True, ratio=0.875`），`F_sig=[7.8, 64.5] Hz`，`SNR_inband=35.9 dB`，`λ_in=1.76e-04`，`λ_stop=8.92e-01`，`fb_far=250.0 Hz`，`maxG_all=35.68x`（`maxG_tar=25.84x`, `hard_cap=False`），`G_15_30(n/f)=2.71/2.98`，`G_30_50(n/f)=6.41/9.16`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | +5.0 | 0.0005 | 0.840 | 0.669 | 0.402 | 0.917 | -66.99 | +53.93 | 120.92 | 0.215 | 0.962 | 1.252 | -0.097/-0.571 | 0.265/0.870 | -0.159/0.670 | +0.00 |
| ProtocolA | M1_Ctrl | -5.0 | 0.0002 | 0.946 | 0.475 | 0.188 | 1.000 | -16.93 | +53.16 | 70.09 | 0.277 | 0.902 | 1.115 | -0.415/-0.790 | 0.313/1.030 | -0.087/0.931 | +2.88 |
| ProtocolA | M2_ConvInvQ | -5.0 | 0.0002 | 0.946 | 0.474 | 0.177 | 1.017 | -22.65 | +53.17 | 75.82 | 0.024 | 0.898 | 1.157 | -0.415/-0.791 | 0.440/1.030 | -0.143/0.932 | +2.88 |
| ProtocolA | M3_Proposed | -5.0 | 0.0002 | 0.982 | 0.226 | 0.985 | 0.172 | +59.00 | +53.27 | 5.73 | 0.079 | 0.990 | 0.002 | -0.708/-0.860 | 1.176/1.083 | 1.143/1.020 | +6.94 |
| ProtocolA | M4_Oracle | +0.0 | 0.0002 | 0.984 | 0.182 | 0.987 | 0.164 | +55.84 | +53.73 | 2.11 | 0.006 | 0.991 | 0.062 | 0.740/0.822 | 1.020/1.034 | -1.095/-1.116 | +6.43 |
| ProtocolB | M0_Raw | -5.0 | 0.0008 | 0.977 | 0.429 | 0.914 | 0.595 | -118.51 | -110.04 | 8.47 | 0.177 | 0.989 | 0.601 | 0.223/0.359 | 0.300/0.717 | -0.302/-0.854 | +0.00 |
| ProtocolB | M1_Ctrl | +0.0 | 0.0004 | 0.941 | 0.355 | 0.886 | 0.541 | -126.01 | -110.12 | 15.89 | 0.209 | 0.982 | 0.561 | 0.302/0.352 | 0.383/0.717 | -0.304/-0.836 | +4.97 |
| ProtocolB | M2_ConvInvQ | +0.0 | 0.0004 | 0.940 | 0.360 | 0.966 | 0.345 | -113.53 | -110.12 | 3.41 | 0.030 | 0.996 | 0.280 | 0.297/0.352 | 0.570/0.717 | -0.609/-0.836 | +5.49 |
| ProtocolB | M3_Proposed | +0.0 | 0.0003 | 0.893 | 0.452 | 0.939 | 0.356 | -109.83 | -110.12 | 0.29 | 0.065 | 0.996 | 0.071 | 0.315/0.352 | 0.682/0.717 | -0.821/-0.836 | +9.08 |
| ProtocolB | M4_Oracle | +0.0 | 0.0004 | 0.910 | 0.424 | 0.957 | 0.302 | -110.22 | -110.12 | 0.10 | 0.008 | 0.996 | 0.066 | 0.325/0.352 | 0.660/0.717 | -0.780/-0.836 | +8.38 |

- **反超主推 / 恶化项核查（`smoke_p0_blind`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：`Far HF Δ` 超限（`+6.94 dB > +6.0 dB`）。反超 M3 项：r(P)[M3=0.982]: M4_Oracle(0.984)；NRMSE(P)[M3=0.226]: M4_Oracle(0.182)；r(G)[M3=0.985]: M4_Oracle(0.987)；NRMSE(G)[M3=0.172]: M4_Oracle(0.164)；|Δθ_AVO|[M3=5.73]: M4_Oracle(2.11)；Horizon R²[M3=0.990]: M4_Oracle(0.991)。
  - **ProtocolB**：相对 M0 恶化/超限项：`r(P)` 退化（`0.977 -> 0.893`）；`NRMSE(P)` 恶化（`0.429 -> 0.452`）；`Far HF Δ` 超限（`+9.08 dB > +6.0 dB`）。反超 M3 项：r(P)[M3=0.893]: M0_Raw(0.977), M1_Ctrl(0.941), M2_ConvInvQ(0.940), M4_Oracle(0.910)；NRMSE(P)[M3=0.452]: M0_Raw(0.429), M1_Ctrl(0.355), M2_ConvInvQ(0.360), M4_Oracle(0.424)；r(G)[M3=0.939]: M2_ConvInvQ(0.966), M4_Oracle(0.957)；NRMSE(G)[M3=0.356]: M2_ConvInvQ(0.345), M4_Oracle(0.302)；|Δθ_AVO|[M3=0.29]: M4_Oracle(0.10)；Horizon R²[M3=0.996]: M4_Oracle(0.996)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=0.533, M1=0.465, M2=0.318, M3=0.335, M4=0.283 | 28.0°: M0=0.556, M1=0.493, M2=0.328, M3=0.346, M4=0.292 | 32.0°: M0=0.595, M1=0.541, M2=0.345, M3=0.356, M4=0.302 | 35.0°: M0=0.609, M1=0.559, M2=0.343, M3=0.339, M4=0.304。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=0.594, M1_Ctrl=0.536, M2_ConvInvQ=0.346, M3_Proposed=0.364, M4_Oracle=0.335。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=0.843, M1_Ctrl=0.801, M2_ConvInvQ=0.740, M3_Proposed=0.786, M4_Oracle=0.766（`ranking_preserved=True`）。

## 详表 `volve_f11a_measured_vspq_reg_blind`（PreReg_MainWell：主井 F-11 A（hw=4/25CDP + 64-CMP 3.2km 区域纯盲 CW-BOSR + 频变 Wiener SatDamp + 实测 VSP Q））

- 盲估 Q 诊断：`CW_BOSR_Regional_PureBlind_P0`，`n_cmps=64`，`n_groups=8`（`delete_one_spatial_block`），孔径 `3195.4 m`（`is_regional_transect=True`），`1000/Q = +15.49 ± 4.52`，子带 `10-30 Hz = +20.45` / `30-55 Hz = +44.60`，CW 尺度对照 `alt_Q(c_s=2.0) = 65.3`，`eb_f=None`，`Q_final=64.56`，各空间块 `1000/Q=[+21.5, -1.5, +8.4, +24.7, +19.6, +34.4, +6.3, +5.0]`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=5.01e-02`（`morozov_conv=True, ratio=0.993`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=1.23e-03`，`λ_stop=7.09e-02`，`fb_far=125.0 Hz`，`maxG_all=19.67x`（`maxG_tar=18.19x`, `hard_cap=False`），`G_15_30(n/f)=8.84/9.37`，`G_30_50(n/f)=5.34/3.48`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=1.58e-01`（`morozov_conv=True, ratio=0.744`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=3.90e-03`，`λ_stop=2.24e-01`，`fb_far=125.0 Hz`，`maxG_all=9.32x`（`maxG_tar=8.77x`, `hard_cap=False`），`G_15_30(n/f)=4.96/5.08`，`G_30_50(n/f)=3.57/2.57`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | +11.30 | -68.42 | 79.72 | 0.362 | 0.030 | 1.052 | 0.542/0.463 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA | M1_Ctrl | -40.0 | 1.8518 | 0.813 | 0.886 | 0.858 | 0.899 | -60.54 | -72.58 | 12.04 | 0.447 | 0.857 | 0.199 | 1.061/0.334 | 1.488/1.022 | 1.185/0.887 | -5.22 |
| ProtocolA | M2_ConvInvQ | -40.0 | 1.8560 | 0.813 | 0.889 | 0.859 | 0.892 | -59.82 | -72.57 | 12.75 | 0.426 | 0.851 | 0.167 | 1.063/0.333 | 1.506/1.019 | 1.186/0.886 | -5.82 |
| ProtocolA | M3_Proposed | -45.0 | 0.9801 | 0.857 | 0.753 | 0.825 | 0.930 | -55.88 | -71.59 | 15.71 | 0.950 | 0.647 | 0.014 | 1.147/0.369 | 1.527/1.341 | 1.174/0.947 | -7.89 |
| ProtocolA | M4_Oracle | -45.0 | 1.5705 | 0.842 | 0.783 | 0.821 | 0.997 | -53.54 | -71.72 | 18.18 | 0.764 | 0.521 | 0.202 | 0.962/0.363 | 1.572/1.220 | 0.890/0.929 | -6.06 |
| ProtocolB | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | -57.82 | -64.41 | 6.58 | 0.368 | 0.603 | 0.424 | 0.935/0.646 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB | M1_Ctrl | -40.0 | 1.8699 | 0.832 | 0.917 | 0.893 | 0.830 | -64.85 | -68.67 | 3.83 | 0.478 | 0.948 | 0.592 | 1.311/0.489 | 1.482/1.092 | 1.874/0.940 | -4.98 |
| ProtocolB | M2_ConvInvQ | -40.0 | 1.8689 | 0.832 | 0.917 | 0.899 | 0.815 | -64.83 | -68.67 | 3.85 | 0.455 | 0.948 | 0.597 | 1.317/0.489 | 1.501/1.092 | 1.910/0.940 | -5.92 |
| ProtocolB | M3_Proposed | -40.0 | 0.9365 | 0.853 | 0.923 | 0.799 | 1.050 | -59.01 | -68.67 | 9.67 | 0.830 | 0.779 | 0.178 | 1.326/0.489 | 1.522/1.092 | 1.563/0.940 | -1.44 |
| ProtocolB | M4_Oracle | -45.0 | 1.5665 | 0.863 | 0.882 | 0.828 | 1.036 | -59.40 | -67.77 | 8.37 | 0.726 | 0.772 | 0.082 | 1.176/0.528 | 1.540/1.089 | 1.408/0.946 | -0.45 |

- **反超主推 / 恶化项核查（`volve_f11a_measured_vspq_reg_blind`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：无相对 M0_Raw 的主指标恶化。反超 M3 项：r(G)[M3=0.825]: M1_Ctrl(0.858), M2_ConvInvQ(0.859)；NRMSE(G)[M3=0.930]: M1_Ctrl(0.899), M2_ConvInvQ(0.892)；|Δθ_AVO|[M3=15.71]: M1_Ctrl(12.04), M2_ConvInvQ(12.75)；Horizon R²[M3=0.647]: M1_Ctrl(0.857), M2_ConvInvQ(0.851)。
  - **ProtocolB**：相对 M0 恶化/超限项：`NRMSE(P)` 恶化（`0.795 -> 0.923`）；`r(G)` 退化（`0.853 -> 0.799`）；`NRMSE(G)` 恶化（`0.796 -> 1.050`）；`|Δθ_AVO|` 恶化（`6.58° -> 9.67°`）。反超 M3 项：r(P)[M3=0.853]: M4_Oracle(0.863)；NRMSE(P)[M3=0.923]: M0_Raw(0.795), M1_Ctrl(0.917), M2_ConvInvQ(0.917), M4_Oracle(0.882)；r(G)[M3=0.799]: M0_Raw(0.853), M1_Ctrl(0.893), M2_ConvInvQ(0.899), M4_Oracle(0.828)；NRMSE(G)[M3=1.050]: M0_Raw(0.796), M1_Ctrl(0.830), M2_ConvInvQ(0.815), M4_Oracle(1.036)；|Δθ_AVO|[M3=9.67]: M0_Raw(6.58), M1_Ctrl(3.83), M2_ConvInvQ(3.85), M4_Oracle(8.37)；Horizon R²[M3=0.779]: M1_Ctrl(0.948), M2_ConvInvQ(0.948)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=0.916, M1=1.093, M2=1.070, M3=1.394, M4=1.281 | 28.0°: M0=0.820, M1=0.910, M2=0.890, M3=1.178, M4=1.103 | 32.0°: M0=0.796, M1=0.830, M2=0.815, M3=1.050, M4=1.036 | 35.0°: M0=0.770, M1=0.773, M2=0.768, M3=0.943, M4=0.953。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.133, M1_Ctrl=1.099, M2_ConvInvQ=1.079, M3_Proposed=1.376, M4_Oracle=1.366。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.613, M1_Ctrl=1.667, M2_ConvInvQ=1.647, M3_Proposed=1.727, M4_Oracle=1.769（`ranking_preserved=False`）。

## 详表 `volve_f11a_measured_vspq_reg_a2eb`（PreReg_MainWell：主井 F-11 A（hw=4/25CDP + 64-CMP 3.2km 区域 CW-BOSR+A2EB + 频变 Wiener SatDamp + 实测 VSP Q））

- 盲估 Q 诊断：`CW_BOSR_Regional_A2EB_P0`，`n_cmps=64`，`n_groups=8`（`delete_one_spatial_block`），孔径 `3195.4 m`（`is_regional_transect=True`），`1000/Q = +15.49 ± 4.52`，子带 `10-30 Hz = +20.45` / `30-55 Hz = +44.60`，CW 尺度对照 `alt_Q(c_s=2.0) = 65.3`，`eb_f=0.601`，`Q_final=79.16`，各空间块 `1000/Q=[+21.5, -1.5, +8.4, +24.7, +19.6, +34.4, +6.3, +5.0]`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=1.26e-01`（`morozov_conv=True, ratio=0.846`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=3.10e-03`，`λ_stop=1.78e-01`，`fb_far=125.0 Hz`，`maxG_all=11.59x`（`maxG_tar=10.62x`, `hard_cap=False`），`G_15_30(n/f)=5.70/5.96`，`G_30_50(n/f)=3.79/2.69`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=1.58e-01`（`morozov_conv=True, ratio=0.744`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=3.90e-03`，`λ_stop=2.24e-01`，`fb_far=125.0 Hz`，`maxG_all=9.32x`（`maxG_tar=8.77x`, `hard_cap=False`），`G_15_30(n/f)=4.96/5.08`，`G_30_50(n/f)=3.57/2.57`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | +11.30 | -68.42 | 79.72 | 0.362 | 0.030 | 1.052 | 0.542/0.463 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA | M1_Ctrl | -45.0 | 1.8655 | 0.826 | 0.832 | 0.838 | 0.970 | -59.57 | -71.81 | 12.24 | 0.629 | 0.693 | 0.031 | 0.976/0.365 | 1.503/1.078 | 0.996/0.926 | -2.19 |
| ProtocolA | M2_ConvInvQ | -45.0 | 1.8675 | 0.826 | 0.835 | 0.839 | 0.942 | -58.60 | -71.81 | 13.20 | 0.629 | 0.666 | 0.002 | 0.985/0.365 | 1.488/1.077 | 0.999/0.925 | -2.99 |
| ProtocolA | M3_Proposed | -45.0 | 1.4265 | 0.845 | 0.793 | 0.821 | 0.985 | -54.08 | -71.69 | 17.61 | 0.804 | 0.568 | 0.130 | 1.035/0.364 | 1.566/1.243 | 0.985/0.932 | -6.80 |
| ProtocolA | M4_Oracle | -45.0 | 1.5705 | 0.842 | 0.783 | 0.821 | 0.997 | -53.54 | -71.72 | 18.18 | 0.764 | 0.521 | 0.202 | 0.962/0.363 | 1.572/1.220 | 0.890/0.929 | -6.06 |
| ProtocolB | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | -57.82 | -64.41 | 6.58 | 0.368 | 0.603 | 0.424 | 0.935/0.646 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB | M1_Ctrl | -45.0 | 1.9974 | 0.864 | 0.896 | 0.897 | 0.907 | -63.76 | -67.77 | 4.00 | 0.642 | 0.900 | 0.418 | 1.235/0.528 | 1.500/1.089 | 1.634/0.946 | -1.25 |
| ProtocolB | M2_ConvInvQ | -45.0 | 1.9950 | 0.864 | 0.897 | 0.898 | 0.877 | -63.20 | -67.77 | 4.57 | 0.633 | 0.891 | 0.393 | 1.245/0.528 | 1.487/1.089 | 1.659/0.946 | -2.13 |
| ProtocolB | M3_Proposed | -45.0 | 1.4123 | 0.871 | 0.897 | 0.824 | 1.045 | -59.06 | -67.77 | 8.71 | 0.745 | 0.777 | 0.119 | 1.243/0.528 | 1.547/1.089 | 1.477/0.946 | -0.94 |
| ProtocolB | M4_Oracle | -45.0 | 1.5665 | 0.863 | 0.882 | 0.828 | 1.036 | -59.40 | -67.77 | 8.37 | 0.726 | 0.772 | 0.082 | 1.176/0.528 | 1.540/1.089 | 1.408/0.946 | -0.45 |

- **反超主推 / 恶化项核查（`volve_f11a_measured_vspq_reg_a2eb`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：无相对 M0_Raw 的主指标恶化。反超 M3 项：NRMSE(P)[M3=0.793]: M4_Oracle(0.783)；r(G)[M3=0.821]: M1_Ctrl(0.838), M2_ConvInvQ(0.839), M4_Oracle(0.821)；NRMSE(G)[M3=0.985]: M1_Ctrl(0.970), M2_ConvInvQ(0.942)；|Δθ_AVO|[M3=17.61]: M1_Ctrl(12.24), M2_ConvInvQ(13.20)；Horizon R²[M3=0.568]: M1_Ctrl(0.693), M2_ConvInvQ(0.666)。
  - **ProtocolB**：相对 M0 恶化/超限项：`NRMSE(P)` 恶化（`0.795 -> 0.897`）；`r(G)` 退化（`0.853 -> 0.824`）；`NRMSE(G)` 恶化（`0.796 -> 1.045`）；`|Δθ_AVO|` 恶化（`6.58° -> 8.71°`）。反超 M3 项：NRMSE(P)[M3=0.897]: M0_Raw(0.795), M1_Ctrl(0.896), M2_ConvInvQ(0.897), M4_Oracle(0.882)；r(G)[M3=0.824]: M0_Raw(0.853), M1_Ctrl(0.897), M2_ConvInvQ(0.898), M4_Oracle(0.828)；NRMSE(G)[M3=1.045]: M0_Raw(0.796), M1_Ctrl(0.907), M2_ConvInvQ(0.877), M4_Oracle(1.036)；|Δθ_AVO|[M3=8.71]: M0_Raw(6.58), M1_Ctrl(4.00), M2_ConvInvQ(4.57), M4_Oracle(8.37)；Horizon R²[M3=0.777]: M1_Ctrl(0.900), M2_ConvInvQ(0.891)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=0.916, M1=1.149, M2=1.138, M3=1.321, M4=1.281 | 28.0°: M0=0.820, M1=0.973, M2=0.956, M3=1.128, M4=1.103 | 32.0°: M0=0.796, M1=0.907, M2=0.877, M3=1.045, M4=1.036 | 35.0°: M0=0.770, M1=0.793, M2=0.789, M3=0.962, M4=0.953。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.133, M1_Ctrl=1.230, M2_ConvInvQ=1.202, M3_Proposed=1.372, M4_Oracle=1.366。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.613, M1_Ctrl=1.716, M2_ConvInvQ=1.683, M3_Proposed=1.767, M4_Oracle=1.769（`ranking_preserved=False`）。

## 详表 `volve_f11a_provisional_vspq_reg_a2eb`（PreReg_Sensitivity：主井 F-11 A（hw=4/25CDP + 64-CMP 区域 CW-BOSR+A2EB + 频变 Wiener SatDamp + 暂定 VSP Q 敏感性））

- 盲估 Q 诊断：`CW_BOSR_Regional_A2EB_P0`，`n_cmps=64`，`n_groups=8`（`delete_one_spatial_block`），孔径 `3195.4 m`（`is_regional_transect=True`），`1000/Q = +15.49 ± 4.52`，子带 `10-30 Hz = +20.45` / `30-55 Hz = +44.60`，CW 尺度对照 `alt_Q(c_s=2.0) = 65.3`，`eb_f=0.601`，`Q_final=79.16`，各空间块 `1000/Q=[+21.5, -1.5, +8.4, +24.7, +19.6, +34.4, +6.3, +5.0]`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=1.26e-01`（`morozov_conv=True, ratio=0.846`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=3.10e-03`，`λ_stop=1.78e-01`，`fb_far=125.0 Hz`，`maxG_all=11.59x`（`maxG_tar=10.62x`, `hard_cap=False`），`G_15_30(n/f)=5.70/5.96`，`G_30_50(n/f)=3.79/2.69`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=3.98e-03`（`morozov_conv=True, ratio=0.881`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=9.80e-05`，`λ_stop=5.63e-03`，`fb_far=125.0 Hz`，`maxG_all=65.89x`（`maxG_tar=65.81x`, `hard_cap=False`），`G_15_30(n/f)=25.30/25.64`，`G_30_50(n/f)=16.48/9.30`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | +11.30 | -68.42 | 79.72 | 0.362 | 0.030 | 1.052 | 0.542/0.463 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA | M1_Ctrl | -45.0 | 1.8655 | 0.826 | 0.832 | 0.838 | 0.970 | -59.57 | -71.81 | 12.24 | 0.629 | 0.693 | 0.031 | 0.976/0.365 | 1.503/1.078 | 0.996/0.926 | -2.19 |
| ProtocolA | M2_ConvInvQ | -45.0 | 1.8675 | 0.826 | 0.835 | 0.839 | 0.942 | -58.60 | -71.81 | 13.20 | 0.629 | 0.666 | 0.002 | 0.985/0.365 | 1.488/1.077 | 0.999/0.925 | -2.99 |
| ProtocolA | M3_Proposed | -45.0 | 1.4265 | 0.845 | 0.793 | 0.821 | 0.985 | -54.08 | -71.69 | 17.61 | 0.804 | 0.568 | 0.130 | 1.035/0.364 | 1.566/1.243 | 0.985/0.932 | -6.80 |
| ProtocolA | M4_Oracle | -45.0 | 0.3599 | 0.871 | 0.633 | 0.815 | 0.903 | -59.24 | -71.48 | 12.24 | 1.192 | 0.676 | 0.183 | 1.196/0.378 | 1.530/1.609 | 1.325/0.991 | -7.55 |
| ProtocolB | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | -57.82 | -64.41 | 6.58 | 0.368 | 0.603 | 0.424 | 0.935/0.646 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB | M1_Ctrl | -45.0 | 1.9974 | 0.864 | 0.896 | 0.897 | 0.907 | -63.76 | -67.77 | 4.00 | 0.642 | 0.900 | 0.418 | 1.235/0.528 | 1.500/1.089 | 1.634/0.946 | -1.25 |
| ProtocolB | M2_ConvInvQ | -45.0 | 1.9950 | 0.864 | 0.897 | 0.898 | 0.877 | -63.20 | -67.77 | 4.57 | 0.633 | 0.891 | 0.393 | 1.245/0.528 | 1.487/1.089 | 1.659/0.946 | -2.13 |
| ProtocolB | M3_Proposed | -45.0 | 1.4123 | 0.871 | 0.897 | 0.824 | 1.045 | -59.06 | -67.77 | 8.71 | 0.745 | 0.777 | 0.119 | 1.243/0.528 | 1.547/1.089 | 1.477/0.946 | -0.94 |
| ProtocolB | M4_Oracle | -40.0 | 0.2833 | 0.847 | 0.731 | 0.719 | 1.023 | -60.01 | -68.67 | 8.66 | 0.901 | 0.731 | 0.007 | 1.304/0.489 | 1.525/1.092 | 1.509/0.940 | -0.30 |

- **反超主推 / 恶化项核查（`volve_f11a_provisional_vspq_reg_a2eb`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：无相对 M0_Raw 的主指标恶化。反超 M3 项：r(P)[M3=0.845]: M4_Oracle(0.871)；NRMSE(P)[M3=0.793]: M4_Oracle(0.633)；r(G)[M3=0.821]: M1_Ctrl(0.838), M2_ConvInvQ(0.839)；NRMSE(G)[M3=0.985]: M1_Ctrl(0.970), M2_ConvInvQ(0.942), M4_Oracle(0.903)；|Δθ_AVO|[M3=17.61]: M1_Ctrl(12.24), M2_ConvInvQ(13.20), M4_Oracle(12.24)；Horizon R²[M3=0.568]: M1_Ctrl(0.693), M2_ConvInvQ(0.666), M4_Oracle(0.676)。
  - **ProtocolB**：相对 M0 恶化/超限项：`NRMSE(P)` 恶化（`0.795 -> 0.897`）；`r(G)` 退化（`0.853 -> 0.824`）；`NRMSE(G)` 恶化（`0.796 -> 1.045`）；`|Δθ_AVO|` 恶化（`6.58° -> 8.71°`）。反超 M3 项：NRMSE(P)[M3=0.897]: M0_Raw(0.795), M1_Ctrl(0.896), M2_ConvInvQ(0.897), M4_Oracle(0.731)；r(G)[M3=0.824]: M0_Raw(0.853), M1_Ctrl(0.897), M2_ConvInvQ(0.898)；NRMSE(G)[M3=1.045]: M0_Raw(0.796), M1_Ctrl(0.907), M2_ConvInvQ(0.877), M4_Oracle(1.023)；|Δθ_AVO|[M3=8.71]: M0_Raw(6.58), M1_Ctrl(4.00), M2_ConvInvQ(4.57), M4_Oracle(8.66)；Horizon R²[M3=0.777]: M1_Ctrl(0.900), M2_ConvInvQ(0.891)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=0.916, M1=1.149, M2=1.138, M3=1.321, M4=1.334 | 28.0°: M0=0.820, M1=0.973, M2=0.956, M3=1.128, M4=1.157 | 32.0°: M0=0.796, M1=0.907, M2=0.877, M3=1.045, M4=1.023 | 35.0°: M0=0.770, M1=0.793, M2=0.789, M3=0.962, M4=0.933。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.133, M1_Ctrl=1.230, M2_ConvInvQ=1.202, M3_Proposed=1.372, M4_Oracle=1.224。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.613, M1_Ctrl=1.716, M2_ConvInvQ=1.683, M3_Proposed=1.767, M4_Oracle=1.537（`ranking_preserved=False`）。

## 详表 `volve_f1a_blind_reg_blind`（PreReg_BlindWell：盲井 F-1 A（hw=4/25CDP + 64-CMP 3.2km 区域纯盲 CW-BOSR + 频变 Wiener SatDamp + 实测 F-11 VSP Q 参考））

- 盲估 Q 诊断：`CW_BOSR_Regional_PureBlind_P0`，`n_cmps=64`，`n_groups=8`（`delete_one_spatial_block`），孔径 `3195.4 m`（`is_regional_transect=True`），`1000/Q = +11.10 ± 4.74`，子带 `10-30 Hz = +19.52` / `30-55 Hz = +37.88`，CW 尺度对照 `alt_Q(c_s=2.0) = 103.5`，`eb_f=None`，`Q_final=90.07`，各空间块 `1000/Q=[-9.9, +5.7, +1.1, +35.4, +22.7, +9.7, +14.3, +14.9]`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=7.94e-02`（`morozov_conv=True, ratio=0.981`），`F_sig=[2.0, 35.2] Hz`，`SNR_inband=17.9 dB`，`λ_in=1.81e-03`，`λ_stop=8.77e-02`，`fb_far=125.0 Hz`，`maxG_all=17.36x`（`maxG_tar=12.24x`, `hard_cap=False`），`G_15_30(n/f)=4.63/10.26`，`G_30_50(n/f)=6.91/7.31`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=5.01e-02`（`morozov_conv=True, ratio=0.816`），`F_sig=[2.0, 35.2] Hz`，`SNR_inband=17.9 dB`，`λ_in=1.14e-03`，`λ_stop=5.53e-02`，`fb_far=125.0 Hz`，`maxG_all=16.16x`（`maxG_tar=14.76x`, `hard_cap=False`），`G_15_30(n/f)=4.98/11.73`，`G_30_50(n/f)=9.01/8.84`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | -115.0 | 1.2884 | 0.013 | 1.037 | -0.020 | 1.112 | -11.60 | +21.59 | 33.19 | 0.400 | 0.073 | 1.160 | -1.647/-0.405 | 2.213/1.596 | -1.815/0.125 | +0.00 |
| ProtocolA | M1_Ctrl | -75.0 | 0.2741 | 0.269 | 0.966 | 0.146 | 1.000 | -63.79 | -14.08 | 49.71 | 0.698 | 0.883 | 0.092 | -1.725/-1.129 | 1.874/1.616 | -1.815/-0.239 | -0.16 |
| ProtocolA | M2_ConvInvQ | -75.0 | 0.2710 | 0.271 | 0.966 | 0.173 | 0.991 | -62.66 | -14.04 | 48.63 | 0.743 | 0.858 | 0.131 | -1.773/-1.125 | 1.826/1.612 | -1.859/-0.237 | -0.94 |
| ProtocolA | M3_Proposed | -70.0 | 0.2123 | 0.257 | 0.969 | -0.087 | 1.063 | -61.45 | -26.91 | 34.54 | 1.031 | 0.611 | 0.705 | -1.172/-1.386 | 1.415/1.839 | -0.858/-0.574 | +3.77 |
| ProtocolA | M4_Oracle | -70.0 | 0.1954 | 0.239 | 0.972 | -0.149 | 1.081 | -61.96 | -27.64 | 34.32 | 1.111 | 0.568 | 0.720 | -1.073/-1.425 | 1.314/1.911 | -0.769/-0.602 | +4.78 |
| ProtocolB | M0_Raw | -90.0 | 0.2117 | 0.344 | 0.984 | 0.288 | 0.979 | -53.64 | -33.68 | 19.97 | 0.013 | 0.880 | 0.936 | 1.623/1.054 | 2.600/1.346 | 3.366/0.395 | +0.00 |
| ProtocolB | M1_Ctrl | +10.0 | 0.0946 | 0.905 | 0.940 | 0.776 | 0.910 | -66.82 | -62.05 | 4.77 | 0.261 | 0.854 | 0.921 | -2.014/0.753 | 2.234/1.334 | -2.474/0.859 | +1.29 |
| ProtocolB | M2_ConvInvQ | +10.0 | 0.0945 | 0.904 | 0.940 | 0.774 | 0.913 | -66.49 | -62.05 | 4.45 | 0.287 | 0.848 | 0.921 | -2.036/0.753 | 2.180/1.334 | -2.352/0.859 | +0.57 |
| ProtocolB | M3_Proposed | +10.0 | 0.0555 | 0.888 | 0.954 | 0.684 | 0.939 | -66.49 | -62.05 | 4.44 | 0.465 | 0.640 | 0.950 | -1.337/0.753 | 1.793/1.334 | -1.683/0.859 | +7.18 |
| ProtocolB | M4_Oracle | +10.0 | 0.0479 | 0.882 | 0.957 | 0.679 | 0.941 | -66.61 | -62.05 | 4.56 | 0.536 | 0.591 | 0.954 | -1.261/0.753 | 1.667/1.334 | -1.557/0.859 | +8.17 |

- **反超主推 / 恶化项核查（`volve_f1a_blind_reg_blind`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：`r(G)` 退化（`-0.020 -> -0.087`）；`|Δθ_AVO|` 恶化（`33.19° -> 34.54°`）。反超 M3 项：r(P)[M3=0.257]: M1_Ctrl(0.269), M2_ConvInvQ(0.271)；NRMSE(P)[M3=0.969]: M1_Ctrl(0.966), M2_ConvInvQ(0.966)；r(G)[M3=-0.087]: M0_Raw(-0.020), M1_Ctrl(0.146), M2_ConvInvQ(0.173)；NRMSE(G)[M3=1.063]: M1_Ctrl(1.000), M2_ConvInvQ(0.991)；|Δθ_AVO|[M3=34.54]: M0_Raw(33.19), M4_Oracle(34.32)；Horizon R²[M3=0.611]: M1_Ctrl(0.883), M2_ConvInvQ(0.858)。
  - **ProtocolB**：相对 M0 恶化/超限项：`Horizon R²` 下降（`0.880 -> 0.640`）；`Far HF Δ` 超限（`+7.18 dB > +6.0 dB`）。反超 M3 项：r(P)[M3=0.888]: M1_Ctrl(0.905), M2_ConvInvQ(0.904)；NRMSE(P)[M3=0.954]: M1_Ctrl(0.940), M2_ConvInvQ(0.940)；r(G)[M3=0.684]: M1_Ctrl(0.776), M2_ConvInvQ(0.774)；NRMSE(G)[M3=0.939]: M1_Ctrl(0.910), M2_ConvInvQ(0.913)；Horizon R²[M3=0.640]: M0_Raw(0.880), M1_Ctrl(0.854), M2_ConvInvQ(0.848)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=1.001, M1=0.945, M2=0.949, M3=0.963, M4=0.962 | 28.0°: M0=0.997, M1=0.946, M2=0.949, M3=0.960, M4=0.960 | 32.0°: M0=0.979, M1=0.910, M2=0.913, M3=0.939, M4=0.941 | 35.0°: M0=0.968, M1=0.860, M2=0.859, M3=0.938, M4=0.930。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=0.868, M1_Ctrl=0.829, M2_ConvInvQ=0.849, M3_Proposed=0.887, M4_Oracle=0.892。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=0.997, M1_Ctrl=0.967, M2_ConvInvQ=0.967, M3_Proposed=0.972, M4_Oracle=0.972（`ranking_preserved=True`）。

## 详表 `volve_f1a_blind_reg_a2eb`（PreReg_BlindWell：盲井 F-1 A（hw=4/25CDP + 64-CMP 3.2km 区域 CW-BOSR+A2EB + 频变 Wiener SatDamp + 实测 F-11 VSP Q 参考））

- 盲估 Q 诊断：`CW_BOSR_Regional_A2EB_P0`，`n_cmps=64`，`n_groups=8`（`delete_one_spatial_block`），孔径 `3195.4 m`（`is_regional_transect=True`），`1000/Q = +11.10 ± 4.74`，子带 `10-30 Hz = +19.52` / `30-55 Hz = +37.88`，CW 尺度对照 `alt_Q(c_s=2.0) = 103.5`，`eb_f=0.000`，`Q_final=120.00`，各空间块 `1000/Q=[-9.9, +5.7, +1.1, +35.4, +22.7, +9.7, +14.3, +14.9]`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=2.51e-01`（`morozov_conv=True, ratio=0.831`），`F_sig=[2.0, 35.2] Hz`，`SNR_inband=17.9 dB`，`λ_in=5.72e-03`，`λ_stop=2.77e-01`，`fb_far=125.0 Hz`，`maxG_all=8.55x`（`maxG_tar=6.35x`, `hard_cap=False`），`G_15_30(n/f)=3.07/5.30`，`G_30_50(n/f)=3.98/3.86`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=5.01e-02`（`morozov_conv=True, ratio=0.816`），`F_sig=[2.0, 35.2] Hz`，`SNR_inband=17.9 dB`，`λ_in=1.14e-03`，`λ_stop=5.53e-02`，`fb_far=125.0 Hz`，`maxG_all=16.16x`（`maxG_tar=14.76x`, `hard_cap=False`），`G_15_30(n/f)=4.98/11.73`，`G_30_50(n/f)=9.01/8.84`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | -115.0 | 1.2884 | 0.013 | 1.037 | -0.020 | 1.112 | -11.60 | +21.59 | 33.19 | 0.400 | 0.073 | 1.160 | -1.647/-0.405 | 2.213/1.596 | -1.815/0.125 | +0.00 |
| ProtocolA | M1_Ctrl | -70.0 | 0.3844 | 0.325 | 0.951 | 0.056 | 1.038 | -61.61 | -21.47 | 40.14 | 1.030 | 0.694 | 0.501 | -1.117/-1.338 | 1.551/1.797 | -0.786/-0.416 | +3.70 |
| ProtocolA | M2_ConvInvQ | -70.0 | 0.3826 | 0.327 | 0.951 | 0.059 | 1.035 | -60.45 | -21.49 | 38.96 | 1.040 | 0.685 | 0.523 | -1.142/-1.336 | 1.528/1.794 | -0.807/-0.417 | +3.09 |
| ProtocolA | M3_Proposed | -75.0 | 0.3257 | 0.260 | 0.967 | -0.020 | 1.050 | -57.64 | -17.95 | 39.68 | 0.907 | 0.673 | 0.490 | -1.543/-1.246 | 1.586/1.748 | -1.016/-0.346 | +1.77 |
| ProtocolA | M4_Oracle | -70.0 | 0.1954 | 0.239 | 0.972 | -0.149 | 1.081 | -61.96 | -27.64 | 34.32 | 1.111 | 0.568 | 0.720 | -1.073/-1.425 | 1.314/1.911 | -0.769/-0.602 | +4.78 |
| ProtocolB | M0_Raw | -90.0 | 0.2117 | 0.344 | 0.984 | 0.288 | 0.979 | -53.64 | -33.68 | 19.97 | 0.013 | 0.880 | 0.936 | 1.623/1.054 | 2.600/1.346 | 3.366/0.395 | +0.00 |
| ProtocolB | M1_Ctrl | -10.0 | 0.1128 | 0.915 | 0.940 | 0.759 | 0.913 | -64.75 | -53.77 | 10.98 | 0.447 | 0.777 | 0.931 | -1.312/1.069 | 1.943/1.329 | -1.055/0.862 | +4.16 |
| ProtocolB | M2_ConvInvQ | -10.0 | 0.1122 | 0.915 | 0.940 | 0.754 | 0.916 | -64.65 | -53.77 | 10.88 | 0.434 | 0.772 | 0.931 | -1.322/1.069 | 1.919/1.329 | -1.053/0.862 | +4.05 |
| ProtocolB | M3_Proposed | +5.0 | 0.0887 | 0.900 | 0.950 | 0.712 | 0.933 | -64.08 | -59.75 | 4.33 | 0.365 | 0.732 | 0.944 | -1.472/0.851 | 1.982/1.333 | -1.710/0.880 | +5.38 |
| ProtocolB | M4_Oracle | +10.0 | 0.0479 | 0.882 | 0.957 | 0.679 | 0.941 | -66.61 | -62.05 | 4.56 | 0.536 | 0.591 | 0.954 | -1.261/0.753 | 1.667/1.334 | -1.557/0.859 | +8.17 |

- **反超主推 / 恶化项核查（`volve_f1a_blind_reg_a2eb`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：`r(G)` 退化（`-0.020 -> -0.020`）；`|Δθ_AVO|` 恶化（`33.19° -> 39.68°`）。反超 M3 项：r(P)[M3=0.260]: M1_Ctrl(0.325), M2_ConvInvQ(0.327)；NRMSE(P)[M3=0.967]: M1_Ctrl(0.951), M2_ConvInvQ(0.951)；r(G)[M3=-0.020]: M0_Raw(-0.020), M1_Ctrl(0.056), M2_ConvInvQ(0.059)；NRMSE(G)[M3=1.050]: M1_Ctrl(1.038), M2_ConvInvQ(1.035)；|Δθ_AVO|[M3=39.68]: M0_Raw(33.19), M2_ConvInvQ(38.96), M4_Oracle(34.32)；Horizon R²[M3=0.673]: M1_Ctrl(0.694), M2_ConvInvQ(0.685)。
  - **ProtocolB**：相对 M0 恶化/超限项：`Horizon R²` 下降（`0.880 -> 0.732`）。反超 M3 项：r(P)[M3=0.900]: M1_Ctrl(0.915), M2_ConvInvQ(0.915)；NRMSE(P)[M3=0.950]: M1_Ctrl(0.940), M2_ConvInvQ(0.940)；r(G)[M3=0.712]: M1_Ctrl(0.759), M2_ConvInvQ(0.754)；NRMSE(G)[M3=0.933]: M1_Ctrl(0.913), M2_ConvInvQ(0.916)；Horizon R²[M3=0.732]: M0_Raw(0.880), M1_Ctrl(0.777), M2_ConvInvQ(0.772)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=1.001, M1=0.966, M2=0.969, M3=0.965, M4=0.962 | 28.0°: M0=0.997, M1=0.955, M2=0.959, M3=0.963, M4=0.960 | 32.0°: M0=0.979, M1=0.913, M2=0.916, M3=0.933, M4=0.941 | 35.0°: M0=0.968, M1=0.879, M2=0.885, M3=0.913, M4=0.930。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=0.868, M1_Ctrl=0.836, M2_ConvInvQ=0.845, M3_Proposed=0.874, M4_Oracle=0.892。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=0.997, M1_Ctrl=0.970, M2_ConvInvQ=0.971, M3_Proposed=0.974, M4_Oracle=0.972（`ranking_preserved=True`）。

## 详表 `volve_f11a_ablation_local50_a2eb`（PreReg_Ablation：主井 F-11 A 孔径消融（仅本地 50-CDP 池化 ~0.5km + A2EB + 频变 Wiener SatDamp））

- 盲估 Q 诊断：`CW_BOSR_Regional_A2EB_P0`，`n_cmps=50`，`n_groups=8`（`delete_one_spatial_block`），孔径 `608.3 m`（`is_regional_transect=False`），`1000/Q = +13.05 ± 11.89`，子带 `10-30 Hz = +27.37` / `30-55 Hz = +42.13`，CW 尺度对照 `alt_Q(c_s=2.0) = 67.9`，`eb_f=0.000`，`Q_final=120.00`，各空间块 `1000/Q=[-61.9, -13.4, +2.1, +28.1, +36.5, +3.7, +30.0, +59.3]`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=6.31e-01`（`morozov_conv=True, ratio=0.943`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=1.55e-02`，`λ_stop=8.92e-01`，`fb_far=125.0 Hz`，`maxG_all=4.61x`（`maxG_tar=4.27x`, `hard_cap=False`），`G_15_30(n/f)=2.85/2.92`，`G_30_50(n/f)=1.91/1.46`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=1.58e-01`（`morozov_conv=True, ratio=0.744`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=3.90e-03`，`λ_stop=2.24e-01`，`fb_far=125.0 Hz`，`maxG_all=9.32x`（`maxG_tar=8.77x`, `hard_cap=False`），`G_15_30(n/f)=4.96/5.08`，`G_30_50(n/f)=3.57/2.57`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | +11.30 | -68.42 | 79.72 | 0.362 | 0.030 | 1.052 | 0.542/0.463 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA | M1_Ctrl | -55.0 | 2.0096 | 0.822 | 0.741 | 0.732 | 1.266 | -33.00 | -69.84 | 36.84 | 0.728 | -0.042 | 0.751 | 0.688/0.460 | 1.548/1.057 | 0.265/1.036 | +4.43 |
| ProtocolA | M2_ConvInvQ | -55.0 | 2.0046 | 0.823 | 0.739 | 0.725 | 1.240 | -28.70 | -69.84 | 41.14 | 0.719 | -0.057 | 0.788 | 0.695/0.459 | 1.531/1.058 | 0.235/1.035 | +3.89 |
| ProtocolA | M3_Proposed | -50.0 | 2.5683 | 0.840 | 0.836 | 0.832 | 0.992 | -52.04 | -70.77 | 18.73 | 0.555 | 0.389 | 0.308 | 0.889/0.387 | 1.568/1.095 | 0.785/0.916 | -6.87 |
| ProtocolA | M4_Oracle | -45.0 | 1.5705 | 0.842 | 0.783 | 0.821 | 0.997 | -53.54 | -71.72 | 18.18 | 0.764 | 0.521 | 0.202 | 0.962/0.363 | 1.572/1.220 | 0.890/0.929 | -6.06 |
| ProtocolB | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | -57.82 | -64.41 | 6.58 | 0.368 | 0.603 | 0.424 | 0.935/0.646 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB | M1_Ctrl | -50.0 | 2.4396 | 0.869 | 0.855 | 0.834 | 1.144 | -59.18 | -66.90 | 7.72 | 0.751 | 0.678 | 0.082 | 1.010/0.569 | 1.607/1.087 | 1.099/0.952 | +4.53 |
| ProtocolB | M2_ConvInvQ | -50.0 | 2.4308 | 0.869 | 0.856 | 0.823 | 1.124 | -57.57 | -66.90 | 9.34 | 0.731 | 0.631 | 0.132 | 1.019/0.569 | 1.594/1.087 | 1.100/0.952 | +4.26 |
| ProtocolB | M3_Proposed | -50.0 | 2.5650 | 0.859 | 0.869 | 0.862 | 0.922 | -59.30 | -66.90 | 7.60 | 0.561 | 0.790 | 0.007 | 1.110/0.569 | 1.521/1.087 | 1.345/0.952 | -1.69 |
| ProtocolB | M4_Oracle | -45.0 | 1.5665 | 0.863 | 0.882 | 0.828 | 1.036 | -59.40 | -67.77 | 8.37 | 0.726 | 0.772 | 0.082 | 1.176/0.528 | 1.540/1.089 | 1.408/0.946 | -0.45 |

- **反超主推 / 恶化项核查（`volve_f11a_ablation_local50_a2eb`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：无相对 M0_Raw 的主指标恶化。反超 M3 项：r(P)[M3=0.840]: M4_Oracle(0.842)；NRMSE(P)[M3=0.836]: M1_Ctrl(0.741), M2_ConvInvQ(0.739), M4_Oracle(0.783)；|Δθ_AVO|[M3=18.73]: M4_Oracle(18.18)；Horizon R²[M3=0.389]: M4_Oracle(0.521)。
  - **ProtocolB**：相对 M0 恶化/超限项：`NRMSE(P)` 恶化（`0.795 -> 0.869`）；`NRMSE(G)` 恶化（`0.796 -> 0.922`）；`|Δθ_AVO|` 恶化（`6.58° -> 7.60°`）。反超 M3 项：r(P)[M3=0.859]: M1_Ctrl(0.869), M2_ConvInvQ(0.869), M4_Oracle(0.863)；NRMSE(P)[M3=0.869]: M0_Raw(0.795), M1_Ctrl(0.855), M2_ConvInvQ(0.856)；NRMSE(G)[M3=0.922]: M0_Raw(0.796)；|Δθ_AVO|[M3=7.60]: M0_Raw(6.58)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=0.916, M1=1.298, M2=1.305, M3=1.140, M4=1.281 | 28.0°: M0=0.820, M1=1.171, M2=1.168, M3=0.978, M4=1.103 | 32.0°: M0=0.796, M1=1.144, M2=1.124, M3=0.922, M4=1.036 | 35.0°: M0=0.770, M1=0.917, M2=0.891, M3=0.948, M4=0.953。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.133, M1_Ctrl=1.493, M2_ConvInvQ=1.483, M3_Proposed=1.278, M4_Oracle=1.366。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.613, M1_Ctrl=1.875, M2_ConvInvQ=1.848, M3_Proposed=1.729, M4_Oracle=1.769（`ranking_preserved=False`）。

## 详表 `volve_f11a_ablation_single25_a2eb`（PreReg_Ablation：主井 F-11 A 孔径消融（禁用多 CMP 池化，仅单井 25-CDP + A2EB + 频变 Wiener SatDamp））

- 盲估 Q 诊断：`CW_BOSR_Regional_A2EB_P0`，`n_cmps=1`，`n_groups=8`（`delete_one_time_window`），孔径 `0.0 m`（`is_regional_transect=False`），`1000/Q = -51.27 ± 60.08`，子带 `10-30 Hz = +44.37` / `30-55 Hz = -90.58`，CW 尺度对照 `alt_Q(c_s=2.0) = 120.0`，`eb_f=0.000`，`Q_final=120.00`。
- 补偿算子 `M3`（`SatDamp_Wiener_P0`）：`c=6.31e-01`（`morozov_conv=True, ratio=0.943`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=1.55e-02`，`λ_stop=8.92e-01`，`fb_far=125.0 Hz`，`maxG_all=4.61x`（`maxG_tar=4.27x`, `hard_cap=False`），`G_15_30(n/f)=2.85/2.92`，`G_30_50(n/f)=1.91/1.46`，`active=True`。
- 补偿算子 `M4`（`SatDamp_Wiener_P0`）：`c=1.58e-01`（`morozov_conv=True, ratio=0.744`），`F_sig=[2.0, 29.3] Hz`，`SNR_inband=17.2 dB`，`λ_in=3.90e-03`，`λ_stop=2.24e-01`，`fb_far=125.0 Hz`，`maxG_all=9.32x`（`maxG_tar=8.77x`, `hard_cap=False`），`G_15_30(n/f)=4.96/5.08`，`G_30_50(n/f)=3.57/2.57`，`active=True`。

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | +11.30 | -68.42 | 79.72 | 0.362 | 0.030 | 1.052 | 0.542/0.463 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA | M1_Ctrl | -55.0 | 2.0096 | 0.822 | 0.741 | 0.732 | 1.266 | -33.00 | -69.84 | 36.84 | 0.728 | -0.042 | 0.751 | 0.688/0.460 | 1.548/1.057 | 0.265/1.036 | +4.43 |
| ProtocolA | M2_ConvInvQ | -55.0 | 2.0046 | 0.823 | 0.739 | 0.725 | 1.240 | -28.70 | -69.84 | 41.14 | 0.719 | -0.057 | 0.788 | 0.695/0.459 | 1.531/1.058 | 0.235/1.035 | +3.89 |
| ProtocolA | M3_Proposed | -50.0 | 2.5683 | 0.840 | 0.836 | 0.832 | 0.992 | -52.04 | -70.77 | 18.73 | 0.555 | 0.389 | 0.308 | 0.889/0.387 | 1.568/1.095 | 0.785/0.916 | -6.87 |
| ProtocolA | M4_Oracle | -45.0 | 1.5705 | 0.842 | 0.783 | 0.821 | 0.997 | -53.54 | -71.72 | 18.18 | 0.764 | 0.521 | 0.202 | 0.962/0.363 | 1.572/1.220 | 0.890/0.929 | -6.06 |
| ProtocolB | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | -57.82 | -64.41 | 6.58 | 0.368 | 0.603 | 0.424 | 0.935/0.646 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB | M1_Ctrl | -50.0 | 2.4396 | 0.869 | 0.855 | 0.834 | 1.144 | -59.18 | -66.90 | 7.72 | 0.751 | 0.678 | 0.082 | 1.010/0.569 | 1.607/1.087 | 1.099/0.952 | +4.53 |
| ProtocolB | M2_ConvInvQ | -50.0 | 2.4308 | 0.869 | 0.856 | 0.823 | 1.124 | -57.57 | -66.90 | 9.34 | 0.731 | 0.631 | 0.132 | 1.019/0.569 | 1.594/1.087 | 1.100/0.952 | +4.26 |
| ProtocolB | M3_Proposed | -50.0 | 2.5650 | 0.859 | 0.869 | 0.862 | 0.922 | -59.30 | -66.90 | 7.60 | 0.561 | 0.790 | 0.007 | 1.110/0.569 | 1.521/1.087 | 1.345/0.952 | -1.69 |
| ProtocolB | M4_Oracle | -45.0 | 1.5665 | 0.863 | 0.882 | 0.828 | 1.036 | -59.40 | -67.77 | 8.37 | 0.726 | 0.772 | 0.082 | 1.176/0.528 | 1.540/1.089 | 1.408/0.946 | -0.45 |

- **反超主推 / 恶化项核查（`volve_f11a_ablation_single25_a2eb`）**：
  - **ProtocolA**：相对 M0 恶化/超限项：无相对 M0_Raw 的主指标恶化。反超 M3 项：r(P)[M3=0.840]: M4_Oracle(0.842)；NRMSE(P)[M3=0.836]: M1_Ctrl(0.741), M2_ConvInvQ(0.739), M4_Oracle(0.783)；|Δθ_AVO|[M3=18.73]: M4_Oracle(18.18)；Horizon R²[M3=0.389]: M4_Oracle(0.521)。
  - **ProtocolB**：相对 M0 恶化/超限项：`NRMSE(P)` 恶化（`0.795 -> 0.869`）；`NRMSE(G)` 恶化（`0.796 -> 0.922`）；`|Δθ_AVO|` 恶化（`6.58° -> 7.60°`）。反超 M3 项：r(P)[M3=0.859]: M1_Ctrl(0.869), M2_ConvInvQ(0.869), M4_Oracle(0.863)；NRMSE(P)[M3=0.869]: M0_Raw(0.795), M1_Ctrl(0.855), M2_ConvInvQ(0.856)；NRMSE(G)[M3=0.922]: M0_Raw(0.796)；|Δθ_AVO|[M3=7.60]: M0_Raw(6.58)。
- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：25.0°: M0=0.916, M1=1.298, M2=1.305, M3=1.140, M4=1.281 | 28.0°: M0=0.820, M1=1.171, M2=1.168, M3=0.978, M4=1.103 | 32.0°: M0=0.796, M1=1.144, M2=1.124, M3=0.922, M4=1.036 | 35.0°: M0=0.770, M1=1.077, M2=1.082, M3=0.821, M4=0.953。
- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.133, M1_Ctrl=1.493, M2_ConvInvQ=1.483, M3_Proposed=1.278, M4_Oracle=1.366。
- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：M0_Raw=1.613, M1_Ctrl=1.875, M2_ConvInvQ=1.848, M3_Proposed=1.729, M4_Oracle=1.769（`ranking_preserved=False`）。


---

## 第 4 节：未闭合缺陷总结与下一步前置整改条件

本轮 Phase 1（AVO P0-5）在保持 `volve_avo_well_tie_20261128` 100% 只读、完整归档 v1 原始预登记证据（`0/8 PASS`）的前提下，完成了全部 5 项 P0-5 设计整改与独立红队查实的 6 项实现缺陷修复，19/19 单元测试与 32/32 哈希冻结及逐行全量审计（`AUDIT_ERRORS=0`）全部通过。但实测双井总门控仍为 **`0/8 PASS`**，在闭环以下 3 项物理与数据前置问题之前，**严禁宣称 Volve 叠前 AVO 实测闭环完成**：

1. **斜井轨迹抽道与参考/目标振幅标定解耦（针对盲井 `F-1 A`）**：盲井 `F-1 A` 在修复实现缺陷后纯盲 `M3` 已取得 `r(P)=0.888–0.900, r(G)=0.684–0.712, |Δθ_AVO|=4.33°–4.44°` 且 Kennett 通过，但垂直超级道集的 `-16.0 ms` 视时移破坏了 Protocol A `r(G)`，且 Chalk 参考窗与 Hugin 目标窗的振幅比失配把 Protocol B `NRMSE(G)` 下限锁在 `~0.93` 并使固定水准 `M1/M2 (0.910)` 反超。后续需改用沿井眼轨迹逐层抽道并评估局部无量纲/分窗标定。
2. **尊重 `Gate 0` 物理准入边界（针对主井 `F-11 A`）**：`F-11 A` 在完整 25 CDP 下 `Gate 0 FAIL`（`slope_drop = -0.00330 /Hz`, `rel_G_RMS = 1.458 > 1.078`），不应作为强衰减反 Q 提升梯度 NRMSE 的主验证井。
3. **合成端 `C5` 噪声监测带与 `38 Hz` 信号通带解耦，以及 `30–55 Hz` 残余 PrSDM 拉伸核验**：下一轮预登记方案若评测 `38 Hz` 宽带合成基准，应将 `C5` 带外防噪爆红线置于真实阻带（如 `[75, 110] Hz`），并针对已偏移 CIP 道集高频段（`30–55 Hz`）验证反迁移拉伸或未偏移域 `CW-BOSR` 的残余偏置。

### 复现与审计核查命令

```bash
# 1. 运行全部 19 项单元测试（含 4 项 Rev 2 回归测试）
python -B -m pytest -v

# 2. 机械导出全部 8 组全量零省略表并执行 6 条铁律逐行全量审计（要求 AUDIT_ERRORS=0）
python -B scripts/render_and_audit_p0_report.py --export-md outputs/MECHANICAL_TABLES_ALL_RUNS.md --audit-report RESULTS_ZH.md --audit-log logs/integrity_audit.log
```
