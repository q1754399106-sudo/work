# RTM P1 面向《Geophysics》主刊独立预登记实验计划（`uq_rtm_p1_geophysics_20261202`）

- **冻结日期**：2026-12-02（本计划与全部源码/测试/判决/审计脚本在实验运行前锁定 SHA-256 至 `PRE_RUN_HASHES.txt`；运行后严禁篡改任何冻结文件或门槛）
- **历史隔离**：全部历史目录（`uq_rtm_p0_remediation_20261202`、`uq_rtm_xmir_qrtm_v2_20261126`、`uq_rtm_geophysics_20261126`、`uq_rtm_closure_20261125`、`volve_avo_*`）保持 100% 只读零修改；AVO 线暂缓。

---

## 1. 四项 P1 核心靶点与第一性原理设计

1. **P1-1（彻底破除反演犯罪 + 多种子统计效力）**：
   - 将全部 6 套合成基准模型（`S1–S6`，含气烟囱、24° 陡倾强梯度、尖锐透镜多路径、非标量错位/深浅反向 Q 误差、倾斜气烟囱及强折射白垩系盖层 Volve 孪生体 `S6`）均改用**独立 8 阶时域交错网格 3-SLS GSLS 有限差分正演**（`fd2d_visco.m`，$\Delta t = 0.8\text{ ms}, n_t = 1875, n_{\text{fft}} = 2500$，$\Delta f = 0.5\text{ Hz}$ 精确对齐 `4:1:37 Hz` 整数频点，全模型 $\text{CFL} < 0.85$）；
   - 每模型执行 **`N = 5` 个独立横向相关噪声随机种子**（`seed0 + 100*(0:4)`，由独立校准种子 `seed0 - 1` 统一将 `RAW_R0 FreqNormLap` 成像信噪比盲校准至 `+4.0 dB`，消除手工 `snr_db` 定标失误），每种子独立盲估倾角与盲估噪，报告 `mean ± std` 及配对差值 `t` 统计量与 `wins/5`。
2. **P1-2（根治 `S6` 白垩系高速盖层低-$k_z$ 潜行波反散射）**：
   - 引入**频域无量纲速度归一化 RTM 拉普拉斯算子**：
     $$\mathcal{L}_f[I_f](\mathbf{x}) = \frac{v_{\text{mig}}(\mathbf{x})^2}{4 f^2}\mathcal{F}^{-1}\!\Big[k_{\text{cyc}}^2\, W_{\text{evan}}(k_{\text{cyc}}; f)\,\mathcal{F}[I_f]\Big] \;\equiv\; \cos^2\theta \cdot I_f(\mathbf{x})$$
     其中 $W_{\text{evan}}$ 在 $[1.05, 1.25]\cdot \frac{2f}{v_{\min}}$ 平滑滚降压制非物理倏逝网格噪声。该算子在 180° 潜行波背散射（$\theta = 90^\circ$）处精确过零、在法向反射（$\theta = 0^\circ$）处无量纲增益恒为 `1.000`（零 $\omega^2$ 蓝倾、零 $1/v^2$ 深度振幅偏置），严格线性且与 `B=1`/`B=300` 极性翻转可交换。
   - **对称施加**于 `I_ref`、盲倾角、盲估噪 `est_eb_v2` 及全部 31 种对比方法，同时并列记录无滤波 `NoLap` 分支以验证对 `S1–S5` 无害。
3. **P1-3（真 2D 因式分解程函 `Soft-DSA-Bent-v2` 与角限解耦 + Volve 实测验证）**：
   - 以真 2D 加性因式分解程函（`eikonal_factored`）+ 2D 异质 RK2 上行射线追踪 + 表面角防假频 `surf_max_deg` 与局部角 `inc_max_deg` 解耦 + 连续软收缩倾角门控（`soft_dip_shrinkage`, $\phi_0 = 8^\circ$）构造 `SoftDSA_Bent_v2`，并同步构造对称施加软收缩的直射线基线 `SoftDSA_Str`；
   - 在已有 `volve10m_FT_factored.mat` 缓存的 **Volve 4–25 Hz 85 频全深度**上完整运行 5 几何 23 法（`w`-加权 `tstar_anc` 零上覆截断 + 对称 `est_eb_v2` + 无回卷 `well_tie_full` 与 `*_trunc`），并在 **Volve 4–45 Hz 248 炮**上修复 `deep_shift_mask = (z >= 2200.0 m)` 做零 LU 精确评估（保证旧上覆 `Smile_Frac` 零漂移）。
4. **P1-4（第一性原理推导并修正 `UQW1b` `m=1` 振幅欠补偿偏置）**：
   - 解析证明原版 `UQW1b`（$\alpha=0$）最小化非对称线性振幅误差 $|H G - 1|^2$，导致 `m=1` 处 `32%–54%` 振幅欠补偿；
   - 推导出**无奇点 $\alpha$-加权相对风险贝叶斯算子族**（$\alpha \in [0, 0.5]$，所有对数正态 MGF 指数非正、严格有限、100% 兼容 2-矩/3-矩环形缓冲）：
     $$A_\alpha(\hat{x}) = \frac{\mathbb{E}[|G|^{-2\alpha} G^*]}{\mathbb{E}[|G|^{2-2\alpha}]}, \qquad C_\alpha(\hat{x}) = \big(\mathbb{E}[|G|^{2-2\alpha}]\big)^{-1/(1-\alpha)}, \qquad H_\alpha = \frac{A_\alpha + (s_g C_\alpha + \text{iv})\,P_1}{1 + s_g C_\alpha + \text{iv}}$$
     当 $\alpha = 0.5$ 时自然幅相解耦为 $A_{1/2} = P_1(\hat{x})/\mathbb{E}[e^{-\pi f x}]$；本实验以 **`UQW-Sym-20dB`（$\alpha=0.5, s_{20}$）** 为主推候选，全表并列无帽 `UQW-Sym`（$\alpha=0.5, s_{70}$）、无帽折中 `UQW-Rel025`（$\alpha=0.25, s_{70}$）与原版 `UQW1b`（$\alpha=0, s_{70}$）完整呈现帕累托前沿。

---

## 2. 预登记 7 项机械判决门控（`scripts/judge_p1_geophysics.py` 冻结，严禁事后修改）

| 门控编号 | 定量通过标准 |
|---|---|
| `P1_G0_Integrity_And_SelfTests` | MATLAB `T1–T10` 10/10 PASS、`PRE_RUN_HASHES.txt` 100% 匹配、`scripts/*.m` 零 `circshift`、WE-QRTM 块零休眠 `s70` |
| `P1_G1_P1_1_ZeroInverseCrime_MultiSeed` | 6/6 模型均为独立 3-SLS GSLS-FD 正演、`N=5` 独立种子、`RAW_R0 FreqNormLap SNR_img ∈ [+3.0, +5.0] dB`（6/6）、全输出零 NaN/Inf |
| `P1_G2_P1_2_FreqNormLap_Rescues_S6_NoHarm_S1_S5` | `S6`：`E1_lap - E1_nolap >= +0.15`、`|EBv2_lap| <= 0.80`、`WE_Reg15` `rel_L2_m_lo >= 10%` 且 `|ΔE1_m_lo| >= 0.03`；`S1–S5`：均差 `>= -0.05` 且 `5/5` `|EBv2_lap| <= 0.60` |
| `P1_G3_P1_4_AmplitudeBias_Pareto_Improvement` | `UQWSym20` 在 `>= 5/6` 模型降低 `E_amp(m=1)`（均值降幅 `>= 20%`），且在 `m_lo` 上 `6/6` 优于 `W1b`、`>= 5/6` 优于或持平（`Δ >= -0.01`）开机 `SoftDSA_WE_QRTM_Reg15_W1b` |
| `P1_G4_P1_3_SoftDSABent_Coverage_And_Fair_Ablation` | `S2` & `S6` `n_eff(sv2) > n_eff(v1)`、`S2` `SoftBent >= SoftStr`；Volve 4–25 Hz `n_eff(sb2)/n_eff(str) >= 0.90`、`Smile_Frac <= 6%`、`ovb_clip_new == 0`、`RAW_R0` 复现误差 `< 1e-6` |
| `P1_G5_P1_3_Volve25_FullDepth_Active_And_Pareto` | Volve 4–25 Hz：`G_HF(UQWSym20) >= 1.50x` 且 `> G_HF(UQW1b)`，储层谱斜率较 `R0_Eq` 压平 `>= 50%` |
| `P1_G6_P1_4_Volve45_248_ZeroLU_Exact_And_PairedSplitHalf` | Volve 4–45 Hz 248 炮：`deep_shift_mask == 2200 m`（4 几何截断率 `0.0000%`，上覆 `Smile_Frac` 相对旧版漂移 `< 1e-6`）；`G_HF(DSA_UQWSym20) >= 2.0x`；平衡配对劈分高频 `m=0.6` 满足 `UQWSym20 > W1b > IQ70` |

---

## 3. 显式计算范围边界

- Volve 4–45 Hz 248 炮跳过 10.8 小时新几何全量重跑（仅做严格 `z >= 2200 m` 零 LU 精确评估新 P1-4 算子与配对劈分）；
- Volve 4–25 Hz 跳过 81 分钟 510-LU 波方程重跑（因 `24 Hz m=1` 最高增益仅 `+6.88 dB`，低于 `15/20/25 dB` 稳定上限）。
