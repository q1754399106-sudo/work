# 预登记实验方案：`volve_avo_p0_redesign_20261202`（Volve 叠前 AVO 井震闭环 P0-5 专项整改）

- **预登记日期**：2026-12-02（在执行任何实测 Volve 或合成基准正式运行之前完成定稿并锁定 SHA-256）
- **目录与隔离原则**：历史冻结目录 `volve_avo_well_tie_20261128` 保持 100% 只读未改动；本目录 `volve_avo_p0_redesign_20261202` 为完全独立的预登记整改工程，运行前以 `PRE_RUN_HASHES.txt` 锁定全部源码、配置、测试、数据清单与本方案，运行后**严禁修改任何已冻结文件**。

---

## 1. 整改目标与五大核心工程/算法改动（针对历史红队审计全部 P0-5 缺陷）

1. **修复 `io_volve.py` 步长=2 缺陷（`supergather_half_width: 2 -> 4`）**：
   - ST0202R08 有效道头按步长 2 存储（奇数 INLINE、偶数 XLINE）；旧配置 `half_width=2` 仅抽取 `3×3 = 9` 个 CDP 而非完整的 `5×5 = 25` 个 CDP。
   - 本方案将默认与实测配置统一改为 `half_width=4`，确保 `15/9-F-11 A` 与 `15/9-F-1 A` 超级道集均精确使用全部 `25` 个 CDP，并在 `run_summary.json` 强制记录 `n_cdps_supergather == 25`。
2. **多 CMP 区域宏孔径 `CW-BOSR` 池化（消除单井 `N_eff ≈ 1` 方差崩溃，零 VSP 泄漏）**：
   - 从公共 OSDU S3 `ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy` 精确流式抽取横跨 `15/9-F-11 A`（`IL=10203, XL=2270`）与 `15/9-F-1 A`（`IL=10211, XL=2308`）的 **64-CMP 区域测网**（4 条主测线 `IL=10163, 10203, 10211, 10251` × 每线 16 个联络点 `XL=2150..2390` 间隔 200 m，空间总孔径 **`3195.4 m`**，覆盖多个独立菲涅耳带；`5936` 道，`28.16 MB`）。
   - 将 64 个 CMP 沿主空间轴划分为 `K = 8` 个互斥空间宏块，块内做**非相干功率谱平均**（免疫地层倾角时移并平均掉薄层调谐凹口）、块内采用 Shuey 正交带内噪底（免疫 82 Hz 高截滤波），并执行**删一空间宏块刀切标准误**（`delete_one_spatial_block`）与 $\gamma = 1.0$ `A2-EB` 收缩（仅向零井泄漏处理头先验 `Q_prior = 120.0` 收缩，对 `vsp_q_profile` 具备比特级零泄漏）。
3. **频变 Shuey 正交盲 Wiener 正则化 $\lambda(f)$ 替换标量 $\lambda$ Morozov，并彻底移除隐藏 `15.0` 硬截断**：
   - 在活 ROI Gabor 窗内按 2 项线性 Shuey 子空间投影 $H = X(X^\top X)^{-1} X^\top$ 进行频域毕达哥拉斯分解，获得盲估计带内噪声谱 $\hat{S}_n(f)$（经精确 $\chi^2_{2(n_a-2)}$ 中位数无偏校正）与去偏信号谱 $\hat{S}_s(f) = \max(\hat{S}_{\text{sub}}(f) - \frac{2}{n_a}\hat{S}_n(f), 0)$，平滑后构造频变正则化谱：
     $$\lambda(f; c) = c \cdot \frac{S_{n,\text{eff}}(f)}{\max(\hat{S}_s(f), \epsilon)}, \qquad \epsilon = 10^{-4}\max_f \hat{S}_s(f).$$
   - 单一标量安全系数 $c \in [10^{-3}, 10^2]$（51 点对数网格降序扫描）严格按**有效信号通带 $\mathcal{F}_{\text{sig}}$ 内 Morozov 偏差原理**自动定标。
   - 与有色噪声频变饱和阻尼 $|L(f, k, j)|^2 = \exp(-2\pi \min(f, f_b(k, j)) a_x(k, j))$ 结合，在 $f \le f_b$ 下**严格保持传递函数角度不变性 $\rho(f, k, j) \equiv \rho(f, k, 0)$（精度 $< 10^{-11}$）**，并在高通阻带随 $1/\hat{S}_s(f)$ 自动平滑衰减，**彻底移除旧版 L629/L863 的 `np.minimum(gain_all, 15.0)` 隐式硬截断**。
4. **修复 `pipeline.py` Protocol B 相位锚定偏差（全调用点统一升级为 `PB_IndivRefPhase`）**：
   - Protocol B 公共带通零相位子波改由中性基线 `M0_Raw` 抽取（消除 `M3` 自锚定），并对全部 5 组方法 `M0..M4` 在参考窗 $\Omega_{\text{ref}}$ 独立拟合常相位（`PB_IndivRefPhase`）。
   - 同步覆盖主 Protocol B、Gate 1 角窗扫描（含扩展至 35° 分支）、单 CDP 敏感性检验及 1D 弹性 Kennett 全波检验（记录全部 5 组方法）。
5. **升级 `avo_metrics.py` `rel_g_ratio_obs` 指标为稳健 RMS 比值**：
   - 将原易在参考窗过零点发散的单样点比值 `g[h_idx]/g[r_idx]` 升级为无标量依赖的目标窗/参考窗梯度 RMS 比值 `RMS(G_tar) / RMS(G_ref)`，同时完整保留旧单点比值作为次级列 `rel_g_point_obs / rel_g_point_syn` 以便历史对比。

---

## 2. 预登记实验矩阵（共 8 组，全部运行结果 100% 零省略汇报）

| Run ID | 数据集与配置 | Q 估计策略 | 补偿策略 | 目的 |
| :--- | :--- | :--- | :--- | :--- |
| `smoke_p0_blind` | 合成 Volve-like 薄层调谐（`seed=42`） | 单道集多窗 `CW-BOSR+A1b` 纯盲 | `SatDamp_Wiener_P0` | 合成基准闭环与无硬截断检验 |
| `volve_f11a_measured_vspq_reg_blind` | 主井 `F-11 A`（`hw=4`, 实测 VSP Q） | 64-CMP 区域纯盲 `CW-BOSR` | `SatDamp_Wiener_P0` | 主井核心预登记测试（纯盲） |
| `volve_f11a_measured_vspq_reg_a2eb` | 主井 `F-11 A`（`hw=4`, 实测 VSP Q） | 64-CMP 区域 `CW-BOSR + A2-EB` | `SatDamp_Wiener_P0` | 主井核心预登记测试（含空间块 EB） |
| `volve_f11a_provisional_vspq_reg_a2eb` | 主井 `F-11 A`（`hw=4`, 暂定 VSP Q） | 64-CMP 区域 `CW-BOSR + A2-EB` | `SatDamp_Wiener_P0` | `M4_Oracle` VSP Q 敏感性对照 |
| `volve_f1a_blind_reg_blind` | 盲井 `F-1 A`（`hw=4`, 实测 F-11 VSP Q 参考） | 64-CMP 区域纯盲 `CW-BOSR` | `SatDamp_Wiener_P0` | 跨井盲井验证（纯盲） |
| `volve_f1a_blind_reg_a2eb` | 盲井 `F-1 A`（`hw=4`, 实测 F-11 VSP Q 参考） | 64-CMP 区域 `CW-BOSR + A2-EB` | `SatDamp_Wiener_P0` | 跨井盲井验证（含空间块 EB） |
| `volve_f11a_ablation_local50_a2eb` | 主井 `F-11 A`（`hw=4`, 实测 VSP Q） | 仅本地 50-CDP（~0.5 km）+ `A2-EB` | `SatDamp_Wiener_P0` | 阶梯消融：有限孔径对比 3.2 km 区域线 |
| `volve_f11a_ablation_single25_a2eb` | 主井 `F-11 A`（`hw=4`, 实测 VSP Q） | 禁用区域池化（仅单井 25-CDP）+ `A2-EB` | `SatDamp_Wiener_P0` | 阶梯消融：拆分 `Wiener λ(f)` 与多 CMP 贡献 |

---

## 3. 预登记硬通过 / 失败门控（运行前冻结，严禁事后放宽）

1. **工程与数学不变量门控（P0-Integrity）**：
   - `pytest -v` 全部 15 项单元测试 100% 通过（含 `hw=4 -> 25 CDPs`、`lambda(f)` $f \le f_b$ 角度不变性 `< 1e-11`、无 `15.0` 硬截断 AST+数值验证、多 CMP 零 VSP 泄漏、`PB_IndivRefPhase` 抗偏置、`RMS rel_g` 过零稳定性）。
   - 所有 8 组运行的 `run_summary.json` 必须满足：`protocol_b_phase_scheme == "PB_IndivRefPhase"`、实测运行 `n_cdps_supergather == 25`、补偿算子 `has_hard_gain_cap == False` 且 `active == True`。
2. **Gate 0 物理真振幅准入门控**：
   - `raw_near_well_corr >= 0.60` 且 `spectral_slope_drop >= 0.0` 且无 `trigger_gate2`。
3. **C1–C5 预登记 AVO 闭环门控（沿用原严苛门槛，同时在 Protocol A 与 Protocol B 裁决）**：
   - **C1（截距不退化）**：`NRMSE(P)_M3 - NRMSE(P)_M0 <= 0.05`；
   - **C2（双协议梯度显著改善且胜过基线）**：`NRMSE(G)` 较 `M0` 改善 `>= 10%`，且 `NRMSE(G)_M3 < NRMSE(G)_M1`、`<= NRMSE(G)_M2 + 1e-6`、`r(G)_M3 >= r(G)_M0`；
   - **C3（极化角收敛）**：`|Δθ_AVO|` 较 `M0` 改善 `>= 1.0°` 且不劣于 `M1` 与 `M2`；
   - **C4（逼近 VSP Oracle）**：`|NRMSE(G)_M3 - NRMSE(G)_M4| / max(NRMSE(G)_M0 - NRMSE(G)_M3, 1e-6) <= 0.50`；
   - **C5（高频噪声与全波护栏）**：远角高频带相对 `M0` 功率增幅 `<= +6.0 dB`（Volve `[35, 55] Hz`；合成 `[42, 65] Hz`）且 1D Kennett 全波检验 `NRMSE(G)_M3 < NRMSE(G)_M0`。
4. **反美化原则**：
   - 若任一预登记门控未通过，必须在 `RESULTS_ZH.md` 第 0 节**先于任何正面结果直述 `FAIL` 及根因**，绝不事后修改本方案、门槛或冻结代码。

---

## 附录 A：Rev 2 事后实现缺陷修复说明（2026-12-02 独立红队代码复核追加，非原始预登记确认）

> **科研诚信声明（Iron Rule #4）**：原始 v1 预登记代码与全部 8 组原始运行结果（**0/8 PASS**）均已不可变归档至 `PRE_RUN_HASHES_V1_PREREG.txt` 与 `outputs/v1_prereg_archive/`。以下 6 项改动均系独立红队代码复核中查实的**实现缺陷 / 物理接线失误**（未放宽第 3 节任何 C1–C5 预登记门槛），对应补跑结果在 `RESULTS_ZH.md` 中严格标注为 **Rev 2 事后缺陷修复补跑（非原始预登记确认）**，与 v1 原始预登记裁决并列呈现：

1. **修复 `conditioning.py` `compute_oblique_t_star` 固定 `vp_ref` 违反逐层 Snell 定律缺陷**：旧版将所有深度 $t_0$ 的水平慢度锁死在单个参考层 $V_p(t_{\text{ref}})$（如 `F-11 A` `3923 m/s`），与 `offset_to_angle_gather` 的逐层局部入射角 $\theta(t_0)$ 矛盾，导致浅中层 `0.8–2.4 s` 斜路径时差 $\Delta\tau$ 被低估 `1.8×–4.3×`；现改为精确逐深度慢度 $p(t_0, \theta) = \sin\theta / V_p(t_0)$ 积分。
2. **修复 `production_hooks.py` `_estimate_cmp_shuey_noise_psd_fa` 跨全时段静态中位数失配缺陷**：旧版在 `0.15–2.51 s`（浅深振幅衰减 `8×` = 功率 `64×`）上取单一全局中位数噪声谱，导致深层 `1.5–2.2 s` 窗口被高估噪底淘汰、中浅层 `0.95–1.43 s` 产生负斜率偏置；现改为多 CMP 块内同时间窗局部无偏均值 Shuey 正交噪底（单道集采用 `±0.40 s` 局部邻窗中位数）。
3. **修复 `production_hooks.py:652` 64-CMP 相干叠加求 `near_centroid_hz` 缺陷**：旧版对跨 `3.2 km` 的 64 个 CMP 做时域相干平均导致倾角抵消高频（`32.4 Hz -> 19.8 Hz`），违背第 1.2 节非相干平均设计；现改为目标/参考窗邻域非相干平均振幅谱求质心。
4. **修复 `pipeline.py:351-353` Gate 1 角窗扫描在 `32.0°` 丢弃 RMO 缺陷**：旧版以 `max(angles_main) = 31.0° < 32.0°` 误触扩展分支且未对扩展分支执行 `condition_gather` 抛物线 RMO，致使 Gate 1 `32.0°` 与主 Protocol B 结果不一致；现按 `cfg.conditioning.angle_max_deg` 与是否存在真实新增角道判定，并对真扩展分支（`35.0°`）施加同等 RMO 调理。
5. **修复 `production_hooks.py` Morozov 静默未收敛与 `plotting.py` Fig. 2/3 相位错框缺陷**：在补偿诊断中显式记录 `morozov_converged` 与 `morozov_ratio`；将 Fig. 2/3 各方法按 `-ref_phase_deg` 统一回旋至零相位参考合成框架，使图件与 `PB_IndivRefPhase` 指标一致。
6. **加固 `scripts/run_volve_experiment.py` 路径解析与 `scripts/render_and_audit_p0_report.py` 逐行全量审计**：支持任意工作目录调用相对配置路径；升级审计脚本逐行核对全部 `8 组 × 5 方法 × 双协议` 原始 JSON 表格行、校验 `Gate 1[32.0°] == Protocol B` 及 v1 归档完整性。
