# 预登记实验方案（Round 2 修复与复验）：`uq_rtm_xmir_qrtm_v2_20261126`
## 面向 Round 1 审计暴露缺陷的 `xmir_bent_v2` 物理修复、去稻草人真 Q-RTM（15/20 dB + Volve 真 `A_disp`）与全量盲测闭环方案

- **创建日期**：2026-11-27
- **实验分支**：`agy/uq-rtm-xmir-qrtm-20261126`
- **与 Round 1 的严格隔离**：Round 1（`uq_rtm_xmir_qrtm_20261126`，冻结提交 `7a25687`，预登记裁决 `4/8 PASS`）全部脚本、哈希清单与结果文件**一字不动、100% 完整留存**；本目录为独立预登记的 Round 2，使用全新随机种子 `20261601–20261605` 与独立冻结哈希清单 `PRE_RUN_HASHES.txt`，开跑前提交 Git 冻结，开跑后严禁篡改任何脚本或门槛。

---

## 1. Round 1 独立审计暴露的 6 项核心缺陷与 Round 2 第一性原理修复

独立代码与结果审计对 Round 1（`uq_rtm_xmir_qrtm_20261126`）逐行核查后，共定位 **6 项实质性缺陷**（除 Round 1 报告自承的 `X3/X4/X6/X7 FAIL` 外，额外暴露了 3 项未察觉的隐蔽物理/实现/审计缺陷）：

| 编号 | Round 1 缺陷（含隐蔽缺陷） | 实测后果 | Round 2 第一性原理修复 |
|---|---|---|---|
| **D1** | **`WE_QRTM_Reg` 70 dB 稻草人缺陷（隐蔽）**：`s70 = 2.50e-8` 对应 `3,162×` 增益上限，在全 6 个数据集上 `ws_reg ≈ 1.000`，导致 `WE_QRTM_Reg` 与 `WE_QRTM_Unreg` 数值精确重合至小数点后 4 位；且 `Diag C` 未同步 RNG 且未在同实现对比 `UQW1b` | 文献标准的 Wang (2006) / Sun–Zhu (2018) 稳定真 Q-RTM（通常 `10–20 dB`）实质处于休眠态 | 淘汰休眠的 `70 dB` `WE_QRTM_Reg`，正式引入文献标准 **`15 dB` (`5.6×`) 与 `20 dB` (`10×`)** 两档真黏声波方程稳定对照（`WE_QRTM_Reg15/Reg20` 及 `DSA_WE_QRTM_Reg15/Reg20`），并与 `WE_QRTM_Unreg`、`WE_QRTM_ZhuLP` 及同域 `est_eb_v2` 噪声自适应 `DSA_WE_QRTM_W1b` 正面对决 |
| **D2** | **Volve `F-5` 白垩系高速盖层（`4326 m/s`）`inc_max_deg=55°` 过切 + `X_tab` 转弯射线插值污染（`X7 FAIL` + 隐蔽插值污染）**：拆段诊断证实 `F-5` 掉分 `-0.0653` 100% 来自白垩系盖层 `F5_upper (<2820m)`（覆盖由 `85.7` 塌至 `47.2`，`p90 |θ_s|=98.4°` 潜行初至，井震由 `0.666` 掉至 `0.488`），而下伏储层 `F5_lower (>=2820m)` 反超直射线（`0.6355 vs 0.6316`）；同时 `X_tab` 将转弯点冻结坐标与有效出射坐标线性平均导致最高 `2,260 m` 跳跃污染 | Volve `F-5` 掉分 `-0.0653`；`X_tab` 在临界角边界出现非物理出射点混合 | ① 将防空间假频角限严格施加在守恒的**地表出射角** `surf_max_deg = 32°`（由 Snell 定律 $\arcsin(1687/3745)=26.8^\circ$，100% 放行全部储层与白垩系传播射线，同时在 `2200 m/s` 浅层精确切除 $>44^\circ$ 偏移画弧），局部角限放宽至 `inc_max_deg = 85°`；<br/>② `X_tab` 改为**有效射线掩码 `V_tab` 归一化三线性插值 + 平滑临界角余弦渐缩 `cos_taper(w_val, 0.25, 0.85)`**，彻底根除转弯点坐标污染 |
| **D3** | **一阶 Godunov 程函 `eikonal_fs` 点源奇异性数值扩散**：在 $v(z)=1500+0.8z$ 水平层（`dip=0°`）留有 `20.6 m` 残余误差（`+20°` 达 `43.2 m`） | 局部入射角存在 `0.86°–1.21°` 系统扩散 | 升级为**加法因式分解程函求解器 `eikonal_factored`**（$T = T_0 + \tau, T_0 = s_0 r$），在 `Test 1A` 将入射角与 `xmir_bent` 误差再压降 **`10×–34×`**（`dip=0°`: `1.91 m`；`±10°/±20°`: `1.26–1.86 m`，误差削减 **`98.6%–99.8%`**） |
| **D4** | **单倾角结构张量在交叉陡倾层 `S2` 失效 + 窄缆低覆盖未集成 `est_eb_v2` 去偏（`X3 FAIL`）**：`S2` 交叉 `+23.7°/-19.8°` 倾角偏置叠加 `B=300` `+1.90 log2` 信号泄漏 | `S2` `DSA_Bent` 低于 `DSA_Str` `-0.0096` 且 `E_amp` 恶化至 `0.3399` | ① 统一引入**相干度加权倾角不确定锥** `dphi = (1 - c_st) * 18°`（统一用于合成与实测，高相干处保持锐利，交叉层低相干处自动保护双支镜面路径）；<br/>② 统一集成零参数 `1/n_eff` 经验贝叶斯去偏估噪 **`est_eb_v2`**（同时公平赋予 `DSA_Str_UQW1b_25`、`DSA_Bent_v2_UQW1b_25`、`DSA_WE_QRTM_W1b` 与 `WE_Disp_UQW1b_25`！） |
| **D5** | **Volve 真 Q-RTM 缺少独立 `A_disp` 求解（混用声波相移 `cph_sh`）且未披露 + `F-14` 速度深标误差假设未验证（隐蔽）**：Round 1 在 Volve 上未独立求解 `A_disp`，且将 `F-14 (+0.425)` 归因于绝对频散相移而未设对照验证 | 实测对比非 100% 纯波方程融合；`F-14` `±30 m` 窗被 `-60/-70 m` 真实速度误差截断 | ① Volve 4–25 Hz（全 85 频 $\Delta f = 0.25\text{ Hz}$ 零混叠）对 `m ∈ {0.5, 1.0, 2.0}` **完整求解真黏声 `A_comp`（255 LU）+ 真黏声 `A_disp`（255 LU）**，全部 11 种真波方程方法 100% 脱离声波相移近似；<br/>② 增设 **`DSA_Bent_v2_UQW1b_AbsPhase`** 对照，并全量输出 **`±30 m` 与 `±80 m` 双时移窗** 及 **`F5_upper / F5_lower` 分段井震** |
| **D6** | **合成 `S2 / S5` 信噪比定标失误 + RNG 覆盖 Bug + Gate 6 审计漏洞（`X4 / X6 FAIL` + 隐蔽审计漏洞）**：`S2 (+1.06 dB)`、`S5 (+1.08 dB)` 未落入 `[+2,+6] dB`；`audit_report_integrity.py` 未核验引用行号内符号存在性致使 `RESULTS_ZH.md` `S5` 行号漂移漏过；`fig1(c)` 存在 `\n` 字面量 | `X4 / X6` 判负；行号审计形同虚设 | ① 全 5 模型 `S1–S5` 经 34 频实测定标至 `[+3.5, +5.0] dB` 并修复 RNG 顺序；<br/>② 升级 `audit_report_integrity_v2.py` Gate 6 强制校验引用行号区间内存在真实 MATLAB 函数/变量符号；<br/>③ 修复 `fig1(c)` `sprintf` 换行标签 |

---

## 2. 预登记机械门控（冻结于 `scripts/judge_xmir_qrtm_v2.py`，开跑后零篡改）

- **`V0_Integrity_Gate_Strict`**：升级版 `scripts/audit_report_integrity_v2.py`（含 Gate 6 代码行号符号真存在校验）退出码 `0`，零违规零警告。
- **`V1_Analytical_BentRay_v2_xmir`**：解析 $v(z)=1500+0.8z$ 全部 4 个非零倾角（`±10°, ±20°`）`xmir_bent_v2` 中位误差降幅均 **`>= 95%`**（较 Round 1 的 `>= 80%` 大幅加严！），且 `dip=0°` 中位残差 **`<= 5.0 m`**（较 Round 1 `20.6 m` 压降 `>4×`）。
- **`V2_TrueQRTM_NoStrawman_Proof`**：`S1–S3` 无噪 `m=1` 下 `WE_QRTM_Unreg` 3/3 模型实现 `E1 >= RAW_R0 + 0.04` 且 `E_amp` 降幅 `>= 60%`；同时验证 `WE_QRTM_Reg15` 与 `WE_QRTM_Unreg` 在含噪过补偿端 `m_lo` 上存在显著差异（`|E1_Reg15 - E1_Unreg| >= 0.05` on `S1, S3, S5`，证明正则化真 Q-RTM 真实开机非稻草人！）。
- **`V3_BentRay_v2_Imaging_Benefit_S2`**：`S2`（`RAW_R0 SNR_img ∈ [+2, +6] dB`）上，`DSA_Bent_v2_UQW1b_25` 较同款 `est_eb_v2` 的 `DSA_Str_UQW1b_25` 实现 **`E1_mean >= +0.010` 且 `E_amp` 降幅 `>= 10%`**，且 `Smile_Frac <= 8%`，且 `est_eb_v2` 估噪误差 `|log2err| <= 0.50`。
- **`V4_HardHeadToHead_UncertainQ_v2`**：`S1–S4` 全 4/4 模型 `RAW_R0 SNR_img ∈ [+2, +6] dB`；在过补偿高压端 `m_lo`，`DSA_Bent_v2_UQW1b_25` 在 **4/4** 模型上高于全部 5 种确定性真 Q-RTM（`WE_QRTM_Unreg / ZhuLP / Reg20 / Reg15 / DSA_WE_QRTM_Reg15`），且在 **4/4** 模型上高于或持平（`>= -0.005`）同域最强噪声自适应真 Q-RTM（`DSA_WE_QRTM_W1b`）。
- **`V5_Multipath_Crossover_Audit_S3`**：尖锐多路径透镜 `S3` 上无噪 `m=1` 下真 Q-RTM 反超射线 `UQW1b`（诚实记录有限频多路径优势区），而含噪全 $m$ 下 `DSA_Bent_v2_UQW1b_25` 与 `WE_Disp_UQW1b_25` 最坏 `min E1 >= RAW_R0 + 0.020` 且高于全部确定性真 Q-RTM。
- **`V6_Independent_GSLS_FD_S5_v2`**：独立时间域 8 阶 GSLS FD `S5`（`RAW_R0 SNR_img ∈ [+2, +6] dB`）上，`DSA_Bent_v2_UQW1b_25` 在 5-$m$ `E1_mean` 上高于 `RAW_R0`、`DSA_Str_UQW1b_25`、`WE_QRTM_Unreg`、`WE_QRTM_Reg20`、`WE_QRTM_Reg15`，在 `m=0.5` 高于 `DSA_WE_QRTM_W1b`，且 `E_amp` 较 `WE_Q_DispOnly` 压降 `>= 25%`。
- **`V7_Volve25_Field_Showdown_v2`**：Volve 4–25 Hz 全 85 频零混叠下（含真 `A_comp` + 真 `A_disp` 510 次黏声 LU），`DSA_Bent_v2_UQW1b_PAnc_25` 满足：① 真实开机 `G_HF[18-24Hz] >= 1.20x`；② 过补偿稳守 `m=0.5 F5_R0band >= RAW_R0 - 0.010`；③ `F5_R0band` 均值恢复至 **`>= DSA_Str_UQW1b_PAnc_25 - 0.010`**（彻底消除 Round 1 `-0.0653` 崩盘缺陷！）；④ 浅层画弧 `Smile_Frac <= 8.0%`；⑤ 100% 全量呈现 25 种方法（含 `±30 m / ±80 m` 双窗、`F5_upper/F5_lower` 拆段与 `AbsPhase` 对照）。
