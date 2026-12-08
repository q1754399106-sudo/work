# UQ-RTM P2 *Geophysics* 主刊预登记补强实验方案（冻结版）

> **状态**：**PRE-REGISTERED & FROZEN**（随全部 `scripts/*.m`、`scripts/*.py`、`tests/*.m`、`tests/*.py` 共同锁定于 `PRE_RUN_HASHES.txt`；冻结后严禁修改脚本或门控门槛）。  
> **隔离原则**：本实验位于全新独立目录 `uq_rtm_p2_geophysics_20261207/`，大缓存位于 `D:\tmp_uqrtm_p2_geophysics_20261207\`；全部历史目录（含 `uq_rtm_p1_geophysics_20261202`、`uq_rtm_p0_remediation_20261202`、`uq_rtm_geophysics_20261126`、`volve_avo_*`、`fk_diff_qcomp_gate0_20261202` 与旧 `D:\tmp_*` 缓存）保持 **100% 只读零改动**。  
> **前置依据**：2026-12-07 `/grill-me` 8 项对齐决策 + 独立红队审计报告 [`PEER_REVIEW_UQ_RTM_P1_20261207_ZH.md`](../PEER_REVIEW_UQ_RTM_P1_20261207_ZH.md)（M1–M8）。

---

## 1. 核心理论定位与实测主张边界

1. **目标期刊**：*Geophysics* 主刊完整方法论文。
2. **统一算子族定位**：以 **$\alpha \in [0, 0.5]$ 相对风险贝叶斯帕累托算子族** 为核心贡献，杜绝把单一点包装为“全指标占优”，冻结选型规则：
   - **默认均衡保幅档**：`UQWSym20`（$\alpha=0.5, s_{20}$），适用于 $Q$ 误差中低（$|\Delta Q/Q| \lesssim 30\%$）且重视振幅/频带恢复的场景；
   - **强不确定度保守档**：`UQW1b`（$\alpha=0, s_{70}$），适用于强空间 $Q$ 错位 / 过补偿风险优先的构造保真场景；
   - **帕累托前沿参考档**：`UQWRel025`（$\alpha=0.25, s_{70}$）、`UQWSym`（$\alpha=0.5, s_{70}$）、`UQW1b20`（$\alpha=0, s_{20}$）与均值无偏对照 `UQWSym20_MU`（$x = \hat{x}\exp(\sigma e - \frac{1}{2}\sigma^2)$）。
3. **实测主张边界**：Volve OBC 实测仅主张 **储层频带/高频恢复、上覆画弧压制、零井泄漏盲估有效 $Q$ 下的谱斜率压平、以及独立半集配对劈分高频可重复性**；**不**宣称后端振幅补偿单独提升单井 `F-5` / `F-14` 相关性（单井 $|\Delta r| < 0.01$ 属统计不可区分）。

---

## 2. 四大工作包（WP-1 至 WP-4）

- **WP-1（`scripts/run_synth_p2_s1_s6.m`）**：`S1–S6` 独立 8 阶时域 **4-SLS** GSLS-FD（复用只读 P1 道集；`f_relax = [1.981, 8.613, 52.86, 176.3] Hz`），**`N = 10` 独立种子**（前 5 个与 P1 相同），**42 个方法**全量对比：
  - M1 公平软帽：`SoftDSA_Bent_v2_W1b20_25`、`SoftDSA_Str_W1b20_25`、`SoftDSA_Bent_v2_UQW1b20_25`；
  - M2 正交 `dip_cone`：`SoftDSA_Str_Cone18_*` 与 `SoftDSA_Bent_v2_NoCone_*`；
  - M5a 盲波方程 `b_WE2`：`WE_QRTM_Reg15_Blind`、`SoftDSA_WE_QRTM_Reg15/20_W1b_Blind`（与 `[Oracle-b]` 并列）；
  - M5b 独立 `NoLap` 盲倾角；
  - M5c 伴随核验：`S2`、`S6` 独立 GPU 4-SLS **黏声背景减除** `fd(M_vi) - fd(M_bg(Q_true))`（`N = 5`）；
  - M5d 三口径 `E_amp`（含噪 `T2`、**去噪偏置信号分量 `S2`**、无噪 `NF0`）；
  - M6 均值无偏 `SoftDSA_Bent_v2_UQWSym20_MU_25`；
  - M8 加法因式分解程函 `eikonal_factored` 与中心差分因式分解 `eikonal_factored_tstar`。
- **WP-2（`scripts/run_volve25_p2.m`）**：Volve `4–25 Hz`（85 频，`df=0.25 Hz`）零 LU 复用 P1 全深度 3-矩缓存，评估 **28 方法**于标称 `Q=120`（过补偿压力测试）、零井泄漏盲估 `Q̂_eff (OLS)` 与 `Q̂_eff (Huber)`；8 块横向留一空间交叉验证（LOBO `500 m/块`）+ 刀切 `σ_Q` + 蓝谱反射率色性灵敏度 `β_c ∈ {0, 0.15, 0.28}`；多 `Q` 扫描；实测 `FreqNormLap` 消融；补齐 `med_w_EB`、`F5_Broad`、`F14_BestLag80_m`。
- **WP-3（`scripts/run_volve45_248_p2_fulldepth.m`，过夜任务 #1）**：Volve `4–45 Hz` 全 **248 炮**（`6.25 m`，165 频，`df=0.25 Hz`）真 2D 因式分解程函 `SoftDSA_Bent_v2` 全深度流式重跑（4 套几何 `str, sstr, b2, sb2`，`w`-加权中位数 `tstar_anc`，零上覆截断，31 炮分块 `≤ 6.5 GB` 内存，逐频原子检查点）。严格 **独立半集 `iv_eb` & `PSAE`** 的配对（`P1/P2`）与源阵（`Odd/Even`）劈分相干（修 M5e，并列共享先验对照）；零井泄漏 `P1→P2` 交叉验证盲 `Q_eff`；多 `Q` 扫描；实测 `FreqNormLap` 消融；旧上覆 `Smile_Frac` 精确零漂验证（`P2_G7`）。
- **WP-4（`scripts/run_marmousi2_p2.m`，过夜任务 #2）**：官方 **AGL/SEG Elastic Marmousi-II** 模型（Martin, Wiley & Marfurt, 2006, *The Leading Edge*, 25(2), 156–161, `doi:10.1190/1.2172306`, **CC BY 4.0**；下载自 `shaowinw/seismic-benchmark-models`，SHA-256 `b6fe8d10ce6a6dfadf203a8d0e1a040ce9f2c6cb52c1366193d35113d61797fe`）。中央断层/背斜核心 `x ∈ [7000, 11800) m, z ∈ [0, 3000) m`，`dx = 12.5 m`（`240×384` 内域 + `20 PML`），`88` 炮（`dx_s = 50 m`，`24 Hz` 水层奈奎斯特角 `38.7° > surf_max=35°`），双低 `Q` 气烟囱（`Q_min=18`）叠加背景速度相关 `Q_bg ∈ [65, 140]`（8 级离散 4-SLS，450 m 水层 `Q=∞`），`dt=0.001 s, nt=3200 (3.2 s)` 零卷绕，`64` 频 `4.375:0.3125:24.0625 Hz`，`f_ref=18 Hz`，**精确黏声背景减除**。两场景：`Marm2_ScalarQ`（`m=[0.5,0.7,1.0,1.4,2.0]`）与 `Marm2_SpatialQErr`（`m=[0.6,1.0,1.4]`，横向错位 `+250/-200 m` + `1.25×` 展宽 + 浅 `1.25` / 深 `0.80` 反向比例），`N = 5` 独立种子，全 42 方法（含真开机 `15/20/25 dB` `[Oracle-b]` 与 `[Blind-b]` 波方程 Q-RTM）。

---

## 3. 预登记 9 项机械门控（`scripts/judge_p2_geophysics.py`，冻结后严禁修改）

| 门控 | 定量通过条件 |
|---|---|
| `P2_G0` | `PRE_RUN_HASHES.txt` 100% `EXACT`；MATLAB `T1–T15` 全过；代码零 `circshift`；8/8 合成模型 WE-QRTM 零 `s70` 且标注 `independent_8th_order_4SLS_GSLS_FD`；全部 JSON 零 NaN/Inf |
| `P2_G1` | `S1–S6` 上 `SoftDSA_Bent_v2_UQWSym20_25` 的 `E1(m_lo)` 在 `≥ 5/6` 模型严格高于同 20 dB 帽确定性 `SoftDSA_Bent_v2_W1b20_25` |
| `P2_G2` | `S2` 24° 陡倾强梯度上，`NoCone` 对称组或 `Cone18` 对称组中至少一组满足 `Bent_v2` `ΔE1_mean > 0` 且 `ΔE_amp_sig(m=1) < 0`（同时报告双组明细） |
| `P2_G3` | 独立 `NoLap` 盲倾角下，`S6` `E1_lap - E1_nolap ≥ +0.15` 且 `|EBv2_lap| ≤ 0.80`；`S1–S5` 均差 `≥ -0.05` 且多 seed 均值 `|EBv2_lap| ≤ 0.60`（`5/5`） |
| `P2_G4` | `S1–S6` 上 `UQWSym20` 在 `≥ 5/6` 模型降低无偏信号分量 `E_amp_sig(m=1)` 相对 `UQW1b` `≥ 20%`；同时 `UQW1b` 在强空间错位 `S4` 上 `m_lo` 满足 `≥ SoftDSA_WE_QRTM_Reg15_W1b - 0.01` |
| `P2_G5` | Volve `4–25 Hz` 零井泄漏盲估 `Q̂_eff (OLS)` 下，`UQWSym20` 全域 `G_HF ≥ 1.20x`、全域 `|Slope|` 压平 `≥ 50%`、且 8 块空间 CV 留出块 `|Slope|` 压平 `≥ 50%` |
| `P2_G6` | Volve `4–45 Hz` 全 248 炮重跑：`n_eff(sb2)/n_eff(str) ≥ 0.90`、`ovb_clip(sb2) == 0.0`、`Smile_Frac(sb2, Q=120, m=1) ≤ 6%`、且独立半集估噪配对劈分高频 `m=0.6` 满足 `UQW1b` 与 `UQWSym20` 均高于 `max(W1b, W1b20, IQ70)` |
| `P2_G7` | Volve `4–45 Hz` 未改动旧缓存上覆 `Smile_Frac` 精确复现最大差 `< 1e-6` 且 `DSA_R0_Eq == 0.0` |
| `P2_G8` | `Marm2_ScalarQ` 与 `Marm2_SpatialQErr` 双场景均满足 `RAW_R0 SNR_img ∈ [+3.0, +5.0] dB`、`WE_QRTM_Reg15 rel_L2(m_lo) ≥ 10%`、`UQWSym20` 降 `E_amp_sig(m=1)` 相对 `UQW1b ≥ 15%`、且 `E1(m_lo)` 严格高于 `W1b` 与 `W1b20` |

**诚实降级与止损规则**：任何未通过门控必须在 `RESULTS_ZH.md` 第 0 节优先于通过项直述失败原因，严禁修改冻结脚本或门槛。
