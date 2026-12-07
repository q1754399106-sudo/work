# 预登记实验方案：`uq_rtm_p0_remediation_20261202`（RTM P0-1 / P0-2 / P0-3 专项整改）

- **预登记日期**：2026-12-02（在执行任何合成或实测 Volve 正式实验运行之前完成定稿，并以 `PRE_RUN_HASHES.txt` 锁定全部源码、测试与本方案的 SHA-256）
- **历史目录只读铁律**：全部历史冻结目录（`uq_rtm_xmir_qrtm_v2_20261126`、`uq_rtm_closure_20261125`、`uq_rtm_geophysics_20261126`、`volve_avo_well_tie_20261128` 等）保持 100% 只读零修改；本目录为完全独立、自包含的预登记整改目录，运行后**严禁篡改任何已冻结文件或门槛**。

---

## 1. 整改目标与三大 P0 核心修复（逐一消除审稿人一票否决硬伤）

1. **P0-1：彻底消除 `well_tie_full` 与 `well_tie_split` 的周期 `circshift` 卷绕污染与硬编码 `-30 m` 滞后**
   - 在 `scripts/uq_rtm_p0_core.m`（`well_tie_full` L725–L815，`well_tie_split` L817–L826）中**完全移除 `circshift`**（静态代码审计强制 `scripts/*.m` 出现 `0` 次 `circshift`）。
   - **主井震指标**：改为在真实偏移剖面 `A` 上直接按 `z_q = w.zw - lag_m` 滑动截取实深度窗口（线性深度插值，保持恒定 `61 / 41` 样点，零周期卷绕，超界滞后自动跳过而非边缘重复）。
   - **次级交叉复核列**：同步计算并保存**有效重叠截断互相关**（`*_trunc`，仅在井段内部截断重叠区求相关，零卷绕且零井外读取），全部入 JSON 与主报告表。
   - **分段井震**：`well_tie_split` 直接接收各方法在各自最优滞后下已对齐的无卷绕子波道 `tr_best_b`（消除硬编码 `-30 m` 偏置与白垩盖层向储层卷绕污染），同时并列输出零时移 `L0`、`BestLag_m`、`F5_Lag80`、`F14_ZeroLag` 等全部列。

2. **P0-2：将浅层锚点 `tstar_anc` 修复为孔径权重 `w`-加权中位数，并完成全套 Volve 实测重算**
   - 在 `scripts/uq_rtm_p0_core.m`（`weighted_median` L626–L666）实现精确 `w`-加权中位数，显式剥离 `w_floor = 1e-4` 远偏移切除炮（`w_eff = max(w - w_floor, 0)`），使被切除炮权重严格归零。
   - **Volve 4–25 Hz（85 频 $\Delta f = 0.25\text{ Hz}$）**：
     - (a) 零 LU 精确储层/井震重算（复用只读缓存 `ac_worker_1..3.mat` + 对称 `est_eb_v2` 用于 `DSA_Str / DSA_Bent_v1 / DSA_Bent_v2`，消除任何非对称估噪差异）+ 在旧 `ac_merged.mat` 上做纯 P0-1 无卷绕重打分以精确拆解 P0-1 与 P0-2 各自增量；
     - (b) 全深度 85 频并行声波重算（`run_volve25_p0.m`），彻底消除上覆层 `[1600–2400 m]` 33.3% 截断失真，输出 100% 无截断真 `Smile_Frac`，并与零 LU 储层结果逐像素校验机器精度一致性；
     - (c) 历史 510-LU 黏声波方程 `we_m_050/100/200.mat`（~81 min）按 Q4 跳过重跑，仅以新版无卷绕 `well_tie_full` 重新打分并显式标注 `[Legacy WE]`（同时明示即使在修正后的 `Δt*_res = 10.50 ms` 下，4–25 Hz `m=1` 24 Hz 理论最大增益仅 `+6.9 dB`）。
   - **Volve 4–45 Hz 248-Shot（165 频 6.25 m 网格）**：
     - 直接从只读 `tfields_248.mat` 重建 4 种几何（`dsa / sa / dray / sray`）在浅层锚点 `anc_mask` 上的未截断 `TS(am, :)`，先验证复现旧 `tanc_old` 误差 `< 1e-3 ms`，再计算精确 `w`-加权 `tanc_new`；验证储层 `rm` 与延拓井窗 `wm` 截断率均为 `0.0000%` 后，基于只读 `p1_248/f_001..f_165.mat` 完成全 21 方法、奇偶炮劈分（10 方法）及平衡配对劈分（6 方法）的零 LU 精确重算；按 Q4 跳过 10.8 小时上覆层 LU 重跑并将 `Smile_Frac` 显式标为旧上覆参考。

3. **P0-3：以 `eb9b961`（`eikonal_factored`）为基准移植 `S6_VolveTwin_ChalkGrad`，并以真实开机 `15 / 20 / 25 dB` 彻底替换休眠 `70 dB` 波方程基线**
   - 统一构建完整 `S1–S6` 基准（`S1–S5` 严格沿用 `eb9b961` 定义与种子 `20261601–20261605`，`S5` 复用只读缓存时域 8 阶 GSLS FD 道集；`S6_VolveTwin_ChalkGrad` 洁净移植自 `b2dd213`，种子 `20261606`，预冻结 34 频定标 `snr_db = +5.0 dB` 对应 `RAW_R0 SNR_img ≈ +4.5 dB`）。
   - 对全部三类波方程 Q-RTM 家族统一启用真实开机 `15 / 20 / 25 dB` 稳定化（`gain_s(15) / gain_s(20) / gain_s(25)`）：
     - `WE_QRTM_Reg15 / Reg20 / Reg25`
     - `DSA_WE_QRTM_Reg15 / Reg20 / Reg25`
     - `DSA_WE_QRTM_Reg15_W1b / Reg20_W1b / Reg25_W1b`（彻底移除 `s70`！）
   - 在每个 `synth_S*.json` 中强制写入 `we_reg_activation`（`|E1_Reg - E1_Unreg|`、`rel_L2(Reg, Unreg)` 及高频 `ws` 权重分位数），定量证明非休眠开机。

---

## 2. 预登记硬通过 / 失败门控（冻结于 `scripts/judge_p0_remediation.py`，开跑后零篡改）

| 门控编号 | 预登记硬门槛 |
|---|---|
| **`G0_P0_Integrity_And_SelfTests`** | MATLAB 自动化自测 `T1–T7` 100% 通过；`scripts/*.m` 零 `circshift`；7 关机械完整性审计 `render_and_audit_p0_rtm_report.py --audit-only` 返回 `AUDIT_ERRORS=0`（含零行省略、零列省略、`PRE_RUN_HASHES.txt` 哈希核验、行号+符号真存在核验、禁用夸大词零命中）。 |
| **`G1_P0_1_WrapFree_WellTie`** | `T1–T4` 证明零卷绕（边界 500× 脉冲污染 `< 1e-12` vs 旧 `circshift` `> 0.15`）、10 m 与 6.25 m 网格移位精确复原、自优滞后分段零泄漏；Volve 4–25 Hz 与 4–45 Hz JSON 完整包含扩展网格主指标、次级 `*_trunc` 截断复核列与自优滞后分段列。 |
| **`G2_P0_2_Volve25_WeightedTanc_And_Agreement`** | `tanc_new(b2) ∈ [10.0, 13.0] ms`、`Δt*_res(b2) >= 9.5 ms`、上覆有效射线截断率归 `0.0%`；零 LU 与 85 频全深度重算在储层窗 `rm` 内 `max rel_L2 < 1e-4` 且 `max |ΔF5| < 0.002`、`max |ΔF14_80| < 0.002`；主推 `G_HF[18–24 Hz] >= 1.25x` 且 `Smile_Frac <= 8.0%`。 |
| **`G3_P0_2_Volve45_248_ZeroLU_Exact`** | 4 种几何重建未截断 `TS(am,:)` 复现旧 `tanc_old` 误差 `< 1e-3 ms`，储层/井窗截断率均 `0.0000%`，`tanc_new ∈ [10.0, 13.0] ms`；主推 `DSA_UQW1b_v2_25_248` 满足 `G_HF[28–40 Hz] >= 1.40x`，且在平衡配对劈分 HF `[28–40 Hz]` `m=0.6` 过补偿端同时高于确定性 `DSA_W1b_25_248` 与 `DSA_IQ70_25_248`（诚实 Volve 主主张）。 |
| **`G4_P0_3_Active_WE_QRTM_15_20_25dB`** | 6/6 模型波方程块零 `s70`；强衰减模型 `S1/S3/S5/S6` 在 `m_lo` 满足 `|E1(WE_QRTM_Reg15) - E1(WE_QRTM_Unreg)| >= 0.05` 且 `rel_L2 >= 0.10`；6/6 模型 `m_lo` 高频权重中位数严格单调开机 `ws_Reg15 < ws_Reg20 < ws_Reg25 < 0.99`。 |
| **`G5_P0_3_S1_S6_HardHeadToHead_UncertainQ`** | 6/6 模型 `RAW_R0 SNR_img ∈ [+2.0, +6.0] dB` 且 `|EBv2 log2err| <= 0.50`；过补偿端 `m_lo` 上主推 `DSA_Bent_v2_UQW1b_25` 在 `>= 5/6` 模型高于全部 6 档确定性稳定真 Q-RTM（`WE_QRTM_Reg15/20/25`、`DSA_WE_QRTM_Reg15/20/25`），并在 `>= 5/6` 模型高于或持平（`>= -0.005`）全部 3 档开机噪声自适应 `DSA_WE_QRTM_Reg15/20/25_W1b`。 |
| **`G6_P0_3_S6_VolveTwin_And_S5_GSLS`** | `S6_VolveTwin_ChalkGrad` 上 `n_eff_v2 > n_eff_v1`、`E1_mean(Bent_v2) > E1_mean(Bent_v1)` 且 `Smile_Frac <= 8.0%`；独立时域 GSLS FD `S5` 上主推 `E1_mean` 高于 `RAW_R0`、`WE_QRTM_Unreg` 与 `WE_QRTM_Reg15/20/25`。 |

---

## 3. 反选择性汇报与客观表述承诺

- 任一预登记门控未通过时，必须在 `RESULTS_ZH.md` 第 0 节**优先于通过项直述 `FAIL` 及根因**，严禁事后修改本方案、冻结脚本或门槛。
- 全部表格直接由 `scripts/render_and_audit_p0_rtm_report.py` 从原始 JSON 渲染，每表下方强制单列“**反超主推 / 恶化项核查**”，并对优势、局限与未覆盖的 P1 边界作对称陈述。
