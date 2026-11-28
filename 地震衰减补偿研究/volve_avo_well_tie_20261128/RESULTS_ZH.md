# Volve 实测叠前 CIP 道集自校准 Q 补偿与 AVO 井震定量对比框架：首跑结果与核查报告

> **归档定位**：本目录归档面向 Equinor Volve 实测叠前 CIP 道集的“自校准 Q 补偿 → AVO 截距/梯度井震定量对比”可复现实验框架、OSDU S3 数据精准抓取脚本及参考算子首跑结果，用于后续直接对接仓库生产版 `CW-BOSR`、`A2-EB` 与实测 VSP Q 剖面。**当前结果不是最终论文定稿闭环**，详见第 0 节。

---

## 第 0 节：预登记未过项、当前边界与缺陷直述

严格遵守 `AGENTS.md` 六条铁律，先于通过项明示所有未通过项、占位边界与开发期失误修复：

1. **总体判定为 `FAIL`（未全部通过预登记 C1–C5）**：
   - **实测端（`outputs/volve_real_f11a`）**：`C1 / C2 / C4 / C5` 通过，**`C3_polarization_convergence` 未通过**。原因：在 Protocol B（8–34 Hz 公共带通）下，`M3_Proposed` 的目标界面极化角偏差 `|Δθ_AVO| = 4.83°`（较 `M0_Raw 15.50°` 收敛 `10.67°`），但未优于无自校准基线 `M2_ConvInvQ`（`3.67°`，差 `+1.16°`）和 `M1_Ctrl`（`3.76°`，差 `+1.07°`），触发严格判据 `M3 <= M2` 失败。
   - **合成冒烟端（`outputs/smoke_run`）**：`C1 / C2 / C3 / C5` 通过，**`C4_oracle_proximity` 未通过**。原因：内置占位谱比估 Q 算子在薄层调谐合成集上估得 `Q_est = 141.5`（真值 `Q_vsp_mean = 55.5`），导致盲测 `M3` 显著落后于 `M4_Oracle`（差距比 `2.61 / 1.65 > 0.50`）。
2. **当前算子与 VSP Q 均为对接占位（尚未接入生产版）**：
   - 本次归档运行中，`M3_Proposed` 与 `M4_Oracle` 调用的是 `src/volve_avo/operators.py` 内置参考算子 `reference_cw_bosr_q_estimator` 与 `reference_a2_eb_compensator`，**尚未接入仓库生产版 `CW-BOSR` 与 `A2-EB` 模块**。
   - `M4_Oracle` 使用的 `data/raw/vsp/15_9_F_11A_vsp_q_provisional.csv` 为结合 Volve 地质层序设定的**暂定参考 Q 剖面**（第三系覆盖层 `42–45`、Shetland 白垩系 `140`、Hugin `65`），并非实测 VSP 波形反演 Q，待接入真实 VSP Q 后重跑。
3. **样本量边界**：
   - 实测端当前仅完成单井 $N = 1$（`15/9-F-11 A`，NPD-7079），尚未在第二口具备实测偶极 `DTS` 的盲井 `15/9-F-1 A`（NPD-7224）上运行；单井小样本下任何微小差值均不做统计学显著性外推。
4. **开发期代码/参数失误修复（均为事后补充，非预登记确认）**：
   - 失误 1（`gate0_audit.py`）：初版关键词子串匹配把 `"NO AGC"` 误判为含 AGC，已改为否定前瞻正则。
   - 失误 2（`forward_model.py`）：初版 1D Kennett 全波反射率法默认 `layer_stride=2` 在 4 ms 实测数据上产生 8 ms 层厚混叠，且单常数时移导致参考窗 $\tau\text{–}p$ 失配，已修复为精确 $\tau\text{–}p \to t_0$ 拉伸映射与 `layer_stride=1`（修复后与一次波相关由 `0.9762` 升至 `0.9965`）。
   - 失误 3（`operators.py` / `avo_metrics.py`）：初版无下限 EB 算子在远角噪声底过小导致过补（`Far HF Δ = +10.56 dB`），且 `±12 ms` 窗口在薄层双峰上发生极性跳变；已增补角度均衡目标传递函数 $H_{\mathrm{target}}(\omega)$ 与 `sigma2_floor = wang_sigma2`、并将层位拾取收紧至 `±6 ms`。上述修改均属于**开发期缺陷修复与事后补充**。

---

## 第 1 节：代码—主张逐行接线核查表

| 组别 / 模块 | 实际调用函数与精确代码位置 | 接线状态与实测频段有效作用核查 |
| :--- | :--- | :--- |
| **`M0_Raw`** | `src/volve_avo/operators.py:397` (`gather.copy()`) | 真实零补偿基线 |
| **`M1_Ctrl`** | `src/volve_avo/operators.py:403` (`wang_stabilized_inverse_q`, 使用零偏 `t_star_zero`) | 已接入主流程；仅按零偏移距 $t_0$ 补偿，无倾斜射线角差校正 |
| **`M2_ConvInvQ`** | `src/volve_avo/operators.py:415` (`wang_stabilized_inverse_q`, 使用倾斜 `t_star_est`, `sigma2=0.02`) | 已接入主流程；无角度均衡自校准 |
| **`M3_Proposed`** | `src/volve_avo/operators.py:376` (`reference_cw_bosr_q_estimator`, 行 `181`) + `operators.py:427` (`reference_a2_eb_compensator`, 行 `268`) | **占位参考算子已真实接入主成像**（`pipeline.py:177`）；通过 `--q-estimator-hook` 与 `--compensator-hook`（`operators.py:18`）零修改替换为生产版。**实测高频作用核查**：因 `sigma2_floor=0.02` 与远角锚定 $H_{\mathrm{target}}(\omega)$，实测 35–55 Hz 远角高频相对 `M0` 为 `-19.65 dB`（Protocol A）/ `-15.44 dB`（Protocol B），即 **35 Hz 以上处于强阻尼截断状态，有效补偿集中在 8–32 Hz 相干信号带** |
| **`M4_Oracle`** | `src/volve_avo/operators.py:430` (`reference_a2_eb_compensator`, 驱动输入为 `vsp_q_profile`) | 同 `M3` 算子，仅替换 Q 输入；35–55 Hz 相对 `M0` 为 `-32.84 / -29.74 dB` |
| **标定与正演防泄漏** | `config.py:92`（强制 $\Omega_{\mathrm{ref}} \cap \Omega_{\mathrm{tar}} = \varnothing$）；`avo_metrics.py:114`（$\alpha$ 仅在 $\Omega_{\mathrm{ref}}$ 拟合）；`forward_model.py:451`（常相位仅在 $\Omega_{\mathrm{ref}}$ 拟合） | 经 `tests/test_pipeline_math.py`（6/6 通过）自动化验证，修改目的层窗数据不改变标定因子 $\alpha$ |

---

## 第 2 节：全量零省略定量结果总表

### 2.1 Volve 实测端（`15/9-F-11 A` + `ST0202R08` 5×5 CIP 超级道集 `IL=10203, XL=2270`）

- **Gate 0 真振幅体检**（`outputs/volve_real_f11a/run_summary.json`）：
  - `passed = True`，`trigger_gate2 = False`，`header_flags = []`（EBCDIC 确认零 AGC、零谱白化、零反 Q，已完成抛物线 Radon 去多次波）
  - 目的层近角质心 `near_centroid_hz = 17.42 Hz`（`near_slope = -0.0797 /Hz`），远角质心 `far_centroid_hz = 18.47 Hz`（`far_slope = -0.0805 /Hz`），`spectral_slope_drop = +0.00082 /Hz`
  - 原始近道井震相关 `raw_near_well_corr = 0.806`，零滞后 `raw_near_lag_ms = 0.0 ms`；`rms_step_jump_ratio = 34.00x`（浅部水层/顶界面能量跳变警告）；平滑低阶 RMO 系数 `rmo_c2_s = -0.0030 s`
  - Backus 粗化窗长 `6.41 m`，中位各向异性 `backus_median_eta = 0.0034`
  - 盲估 Q 均值 `q_est_mean = 60.45`，暂定参考 VSP Q 均值 `q_vsp_mean = 57.74`

#### 表 1A：实测主指标全量表（直出 `outputs/volve_real_f11a/Table1_metrics.csv` 全部 10 行 × 全部核心列）

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | 5.0701 | 0.774 | 0.976 | 0.737 | 1.329 | +54.23 | -69.61 | 123.84 | 0.402 | 0.270 | 1.313 | 0.463 / 0.435 | -0.551 / 0.917 | +0.00 |
| ProtocolA | M1_Ctrl | 1.7899 | 0.816 | 0.922 | 0.851 | 1.025 | -60.00 | -73.49 | 13.49 | 0.408 | 0.894 | 0.197 | 1.140 / 0.306 | 1.315 / 0.865 | -6.07 |
| ProtocolA | M2_ConvInvQ | 1.7929 | 0.817 | 0.923 | 0.853 | 1.021 | -60.63 | -73.48 | 12.85 | 0.390 | 0.894 | 0.237 | 1.147 / 0.306 | 1.387 / 0.865 | -6.46 |
| ProtocolA | M3_Proposed | 2.3300 | 0.811 | 0.913 | 0.857 | 0.855 | -60.29 | -73.07 | 12.78 | 0.093 | 0.921 | 0.211 | 1.138 / 0.308 | 1.632 / 0.846 | -19.65 |
| ProtocolA | M4_Oracle | 2.3604 | 0.766 | 0.851 | 0.850 | 0.770 | -60.68 | -74.59 | 13.91 | 0.189 | 0.937 | 0.100 | 1.047 / 0.273 | 1.494 / 0.855 | -32.84 |
| ProtocolB | M0_Raw | 5.1797 | 0.605 | 1.083 | 0.769 | 0.985 | -53.53 | -69.03 | 15.50 | 0.399 | 0.611 | 0.549 | 0.838 / 0.488 | 0.730 / 0.986 | +0.00 |
| ProtocolB | M1_Ctrl | 1.9003 | 0.846 | 0.968 | 0.884 | 0.989 | -65.27 | -69.03 | 3.76 | 0.447 | 0.963 | 0.635 | 1.420 / 0.488 | 2.065 / 0.986 | -6.33 |
| ProtocolB | M2_ConvInvQ | 1.9006 | 0.847 | 0.966 | 0.890 | 0.978 | -65.36 | -69.03 | 3.67 | 0.423 | 0.964 | 0.647 | 1.426 / 0.488 | 2.124 / 0.986 | -7.02 |
| ProtocolB | M3_Proposed | 2.2501 | 0.811 | 0.909 | 0.855 | 0.803 | -64.21 | -69.03 | 4.83 | 0.170 | 0.968 | 0.451 | 1.398 / 0.488 | 2.269 / 0.986 | -15.44 |
| ProtocolB | M4_Oracle | 2.0324 | 0.761 | 0.785 | 0.753 | 0.786 | -65.06 | -69.03 | 3.98 | 0.052 | 0.976 | 0.209 | 1.332 / 0.488 | 2.078 / 0.986 | -29.74 |

- **反超主推 / 恶化项核查（表 1A）**：
  - Protocol A：`r(P)` 上 `M2 (0.817)`、`M1 (0.816)` 略高于 `M3 (0.811)`（差 `0.005–0.006`，属持平范围）；`hor_slope_err` 上 `M1 (0.197)` 略优于 `M3 (0.211)`；`rel_P` 与 `rel_G` 上 `M0` 更接近测井比值；`M3 / M4` 远角 35–55 Hz 高频能量大幅衰减（`-19.65 / -32.84 dB`）。
  - Protocol B：**`M2` 与 `M1` 在 `r(P)`（`0.847 / 0.846` vs `M3 0.811`）、`r(G)`（`0.890 / 0.884` vs `M3 0.855`）以及 `|Δθ_AVO|`（`3.67° / 3.76°` vs `M3 4.83°`）三项上反超 `M3`**，导致预登记 `C3` 未通过；而 `M3` 在 `NRMSE(P)`（`0.909` vs `0.966`）、`NRMSE(G)`（`0.803` vs `0.978`）、`bg_slope_err`（`0.170` vs `0.423`）、`hor_slope_err`（`0.451` vs `0.647`）和 `Horizon R²`（`0.968` vs `0.964`）占优。

#### 表 1B：Gate 1 角窗扫描、单 CDP 与 1D Kennett 全波反射率敏感性全量表（Protocol B `NRMSE(G)`）

| 检查项 | M0_Raw | M1_Ctrl | M2_ConvInvQ | M3_Proposed | M4_Oracle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gate 1 最大角 25° | 1.059 | 1.181 | 1.161 | 1.053 | 0.974 |
| Gate 1 最大角 28° | 0.987 | 1.021 | 1.006 | 0.896 | 0.873 |
| Gate 1 最大角 32° | 1.013 | 1.005 | 0.996 | 0.813 | 0.772 |
| Gate 1 最大角 35° | 0.973 | 0.978 | 0.973 | 0.800 | 0.747 |
| 未叠加单 CDP（32°） | 1.012 | — | 0.983 | 0.835 | — |
| 1D Kennett 全波核查（stride=1） | 1.748 | — | — | 1.721 | — |

- **反超主推 / 恶化项核查（表 1B）**：25° 窄角窗下 `M3 (1.053)` 与 `M0 (1.059)` 几乎持平（差 `0.006`），`M1 / M2` 反而劣化高于 `M0`；1D 全波反射率法下绝对 `NRMSE(G)` 整体偏高（`1.748 → 1.721`，改善幅度 `0.027`），因 `ST0202R08` 已做 Radon 去多次波而 1D 全波含内部多次波。

---

### 2.2 合成冒烟端（`outputs/smoke_run/Table1_metrics.csv` 全量 10 行）

- Gate 0：`passed = True`；`q_est_mean = 141.5` vs `q_vsp_mean = 55.5`；`C1 / C2 / C3 / C5 = PASS`，**`C4_oracle_proximity = FAIL`**。

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | \|Δθ_AVO\| (°) | bg_slope_err | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA | M0_Raw | 0.0005 | 0.841 | 0.667 | 0.207 | 0.996 | 126.05 | 0.354 | 0.978 | +0.00 |
| ProtocolA | M1_Ctrl | 0.0004 | 0.932 | 0.516 | -0.058 | 1.136 | 107.99 | 0.400 | 0.885 | +1.97 |
| ProtocolA | M2_ConvInvQ | 0.0004 | 0.933 | 0.518 | 0.392 | 0.920 | 79.22 | 0.216 | 0.526 | +3.21 |
| ProtocolA | M3_Proposed | 0.0004 | 0.931 | 0.530 | 0.482 | 0.882 | 75.43 | 0.206 | 0.852 | +3.29 |
| ProtocolA | M4_Oracle | 0.0003 | 0.889 | 0.600 | 0.884 | 0.583 | 0.62 | 0.008 | 0.984 | +4.55 |
| ProtocolB | M0_Raw | 0.0008 | 0.967 | 0.430 | 0.818 | 0.659 | 12.22 | 0.290 | 0.978 | +0.00 |
| ProtocolB | M1_Ctrl | 0.0006 | 0.978 | 0.335 | 0.808 | 0.637 | 15.01 | 0.308 | 0.973 | +2.89 |
| ProtocolB | M2_ConvInvQ | 0.0006 | 0.978 | 0.338 | 0.932 | 0.501 | 6.93 | 0.162 | 0.990 | +3.99 |
| ProtocolB | M3_Proposed | 0.0006 | 0.979 | 0.341 | 0.938 | 0.500 | 6.85 | 0.157 | 0.991 | +3.93 |
| ProtocolB | M4_Oracle | 0.0004 | 0.984 | 0.246 | 0.992 | 0.237 | 0.31 | 0.011 | 0.996 | +5.65 |

- **反超主推 / 恶化项核查（合成冒烟表）**：Protocol A 中 `M1/M2` 的 `NRMSE(P)`（`0.516/0.518`）略低于 `M3 (0.530)`；Protocol B 中 `M3 (0.500)` 与 `M2 (0.501)` 持平，且因占位估 Q 偏高（`141.5` vs `55.5`）均显著落后于 `M4_Oracle (0.237)`，直接体现出替换生产版 `CW-BOSR` 的必要性。

---

## 第 3 节：异常与反例定量解释

1. **为何 Protocol B 下 `M2_ConvInvQ` 的 `r(P) / r(G) / |Δθ_AVO|` 反超 `M3_Proposed`，但 `NRMSE(G)` 反而比 `M3` 差 `0.175`？**
   - 根因在 `Fig2` 与 `Fig3` 中清晰可见：`M2`（Wang 固定稳定因子）在远角因正则化收缩导致近远道有效增益不均衡，使 Hugin 顶界面梯度幅值大幅过冲至 `(P=+0.205, G=-0.495)`（测井真值为 `(+0.135, -0.295)`），但因 `P` 与 `G` 同比例放大，波形相关 `r` 和夹角 $\operatorname{atan2}(G,P)$ 对比例失真不敏感（表现为 `|Δθ_AVO|=3.67°` 偏小但 `hor_slope_err=0.647`、`NRMSE(G)=0.978` 偏大）；而 `M3 / M4` 经角度均衡自校准后有效压制了幅值过冲（`M3: (+0.174, -0.375)`，`M4: (+0.139, -0.301)`），但因高频段被重度阻尼（`-15.44 / -29.74 dB`），波形主频略窄，使纯相关指标 `r(P) / r(G)` 低于 `M2`。
2. **为何实测 `M3 / M4` 远角高频 `Far HF Δ` 低至 `-15` 至 `-33 dB`？**
   - 在 `t = 2.6 s`、`Q ≈ 58` 条件下，40 Hz 处远角衰减因子 $\beta_{\mathrm{far}}^2 = \exp(-\omega t_{\mathrm{far}}^*) \ll \sigma_{\min}^2 = 0.02$，角度均衡传递函数 $H_{\mathrm{target}}(\omega) = \beta_{\mathrm{far}}^2 / (\beta_{\mathrm{far}}^2 + \sigma_{\min}^2)$ 在 35 Hz 以上急剧滚降，等价于对 35 Hz 以上高频做了强低通抑制。接入正式 `A2-EB` 时需核查目标频段谱比，防止在实测噪声下发生过度截断。

---

## 第 4 节：与仓库生产版 `CW-BOSR / A2-EB` 对接步骤

1. 拉取大体积原始实测文件（本仓库仅存小表与结果图，不提交 `.segy/.las/.pdf`）：
   ```bash
   python scripts/hydrate_volve_data.py
   ```
2. 用实测 VSP Q 剖面替换 `data/raw/vsp/15_9_F_11A_vsp_q_provisional.csv`。
3. 通过插件钩子接入仓库生产版 `CW-BOSR` 与 `A2-EB` 后重跑并复核 `C1–C5`，同时在盲井 `15/9-F-1 A`（已备好 LAS `15_9_F_1A_NPD7224.las`）上做跨井盲验：
   ```bash
   python scripts/run_volve_experiment.py \
     --config configs/volve_f11a_real.yaml --inline 10203 --xline 2270 \
     --q-estimator-hook your_pkg.cw_bosr:estimate_q \
     --compensator-hook your_pkg.a2_eb:self_calibrated_compensate
   ```
