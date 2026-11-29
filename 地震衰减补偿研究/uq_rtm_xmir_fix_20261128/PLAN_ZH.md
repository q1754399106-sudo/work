# 预登记实验方案（Round 2）：`uq_rtm_xmir_fix_20261128`
## 修复强梯度角限、交叉陡倾边界与信噪比定标的新一轮独立预登记验证（硬刚真黏声波方程 Q-RTM）

- **创建日期**：2026-11-28
- **目标**：针对上一轮 `uq_rtm_xmir_qrtm_20261126` 暴露出的全部 4 项预登记未过项（`X3 / X4 / X6 / X7`）开展第一性原理修复，并在**全新未见盲测种子 `20261601–20261606`** 上与 8 种真黏声波方程 Q-RTM（含同等升级的 `DSA_WE_QRTM_W1b`）正面硬刚。
- **科研诚信约束**：严格执行 `AGENTS.md` 六条永久铁律与原生 MATLAB Gate `X0` 机械审计（`scripts/render_and_audit_v2.m` 退出码 `0` 零违规）；全部冻结门槛锁定于 `scripts/judge_xmir_v2.m`，开跑前计算全部脚本与本方案的 SHA-256 写入 `PRE_RUN_HASHES.txt`，开跑后禁止篡改。
- **实测数据诚实声明**：本机未保存 `.gitignore` 排除的 Volve 原始二进制缓存 `cache/fld/`（GitHub 远端未托管该缓存）。因此本轮同步交付：① 精确复现 Volve 强梯度（`1650→3950 m/s`）+ 高速白垩系盖层速度反转的合成孪生模型 `S6_VolveTwin_ChalkGrad`（Gate `X7` 实跑验证）；② 可直接在含 `cache/fld/` 主机零修改运行的实测修复脚本 `scripts/run_volve25_xmir_qrtm_v2.m`（真实 Volve 复跑显式标注 `PENDING_EXTERNAL_FIELD_CACHE`，严禁编造或替代实测指标）。

---

## 1. 三项第一性原理修复（对应 `uq_rtm_xmir_qrtm_v2_core.m`）

1. **强梯度角限迁移（修复上一轮 `X7` Volve `F-5` 误杀有效炮缺陷）**：
   - 空间防假频角限由**守恒水平慢度控制的地表出射角** `th_s_surf / th_r_surf`（`cfg.surf_max_deg = 40°`）主导，将深部局部反射入射角上限 `cfg.inc_max_deg` 从 `55°` 放宽至 `72°`（`field_obc` / `synth_volve_twin`）及 `75°`（`synth_10m`），避免强垂向速度梯度折射将真实局部入射角抬至 `60°–68°` 时被误切。
2. **相干度驱动的软倾角弯曲射线门控 `Soft-DSA-Bent-v2`（修复上一轮 `X3` `S2` 交叉陡倾失效边界）**：
   - 连续软倾角收缩 $\phi_{\text{soft}} = \phi_{\text{eff}} \cdot \frac{\phi_{\text{eff}}^2}{\phi_{\text{eff}}^2 + \phi_0^2}$（$\phi_0 = 8^\circ$），平滑过渡缓倾与陡倾；
   - 由结构张量相干度 $c_{\text{st}} \in [0, 1]$ 导出倾角不确定度 $\delta\phi = (1 - c_{\text{st}})^2 \phi_{\text{cap}}$ 及其几何镜面出射点容差 $\delta x_{\text{mir}} = \min(2 \Delta z_r \sec^2(\theta_r) \delta\phi, 600\text{ m})$，令 `d_in_eff = d_in + delta_xmir`：单一清晰界面（$c_{\text{st}} \to 1$）保持紧致镜面画弧压制，反向陡倾相交区（$c_{\text{st}}$ 骤降）自动放宽接收孔径容差，避免窄单边拖缆切丢真反射。
3. **有限覆盖去偏经验贝叶斯估噪 `est_eb_v2`（消除窄缆低覆盖下 `B=300` `+1.90 log2` 信号泄漏）**：
   - 利用精确有限覆盖恒等式 $E[P_{f3}] = P_{\text{noise}} + \frac{1}{N_{\text{eff}}} P_{\text{sig}}$ 解析剔除 $1/N_{\text{eff}}$ 信号泄漏得到去偏噪声功率 $P_{\text{noise,deb}}$，再在对数功率域执行零自由参数 James–Stein 经验贝叶斯收缩融合 `B=1` 与去偏 `B=300`。
4. **冻结前全 34 频独立种子冒烟定标（修复上一轮 `X4 / X6` SNR 偏窗失误）**：
   - 在独立校准种子 `20261699`（与评估种子完全隔离）上逐模型实测全 34 频 `4:1:37 Hz` 成像 `RAW_R0 SNR_img`，锁定 `snr_db`：`S1 = 0.0`、`S2 = +14.0`、`S3 = 0.0`、`S4 = 0.0`、`S5 = +3.5`、`S6 = +3.5 dB`（预测全部落于 `+3.76 ~ +4.14 dB`）。

---

## 2. 预登记 18 法对照矩阵与 6 模型盲测套件

每个模型均在**无噪真 $Q$ (`m=1`) 理论金标**与**含 `l30`（50 m 横向相关）噪声多 $m$ 盲测**下全量评估全部 **18 种方法**（含同域公平接入 `SoftDSABent_v2 + est_eb_v2` 的最强真黏声波方程对手 `DSA_WE_QRTM_W1b` 与旧版 `DSA_Bent_v1_UQW1b_25` 直接消融）：
- 声波 `R0`（4）：`RAW_R0`, `DSA_Str_R0`, `DSA_Bent_v1_R0`, `SoftDSABent_v2_R0`
- 真黏声波方程 Q-RTM（8）：`WE_Q_Adj`, `WE_Q_DispOnly`, `DSA_WE_DispOnly`, `WE_QRTM_Unreg`, `WE_QRTM_ZhuLP`, `WE_QRTM_Reg`, `DSA_WE_QRTM_Reg`, `DSA_WE_QRTM_W1b`
- 声波射线 UQ / 确定性消融阶梯（5）：`DSA_Str_IQ70_25`, `DSA_Str_UQW1b_25`, `DSA_Bent_v1_UQW1b_25`, `SoftDSABent_v2_W1b_25`, **`SoftDSABent_v2_UQW1b_25`（主推）**
- 混合探索（1）：`WE_Disp_UQW1b_25`

---

## 3. 预登记机械门控（冻结于 `scripts/judge_xmir_v2.m`，开跑后禁止篡改）

- **`X0_Integrity_Gate`**：`render_and_audit_v2('audit', ...)` 退出码 `0`（全 6 模型 × 18 法零行省略、全列保留、反超核查、阶梯边际归因、反夸大词、代码精确行号接线全过）。
- **`X1_Analytical_BentRay_xmir`**：解析圆弧 `v(z)=1500+0.8z` 4 个非零倾角（`±10°, ±20°`）出射点中位误差降幅均 $\ge 80\%$；`S6` Volve-Twin 上 `v2 (surf40+inc72)` 较 `v1 (inc55)` 储层有效覆盖恢复 $\ge +15\%$；真 Q-RTM 在 `m=0.5 (Q_min=7) @ 36 Hz` 保持有限稳定。
- **`X2_TrueQRTM_NoStrawman_Proof`**：`S1–S3` 无噪 `m=1` 下 `WE_QRTM_Unreg` 在 3/3 模型上满足 `E1 >= RAW_R0 + 0.04` 且 `E_amp` 降幅 $\ge 60\%$。
- **`X3_S2_CrossingDip_Remediation`**：`S2`（`RAW_R0 SNR_img ∈ [+2, +6] dB`）上主推 `SoftDSABent_v2_UQW1b_25` 较旧版 `DSA_Bent_v1_UQW1b_25` 实现 `E1_mean >= +0.015`、高于或持平 `RAW_R0`（`>= RAW_R0`）、`Smile_Frac <= 12%`，且 `|log2err(EBv2)| < |log2err(v1_B300)|`。
- **`X4_HardHeadToHead_UncertainQ`**：`S1–S4` 全 4 模型 `RAW_R0 SNR_img ∈ [+2, +6] dB`，在过补偿端（`S1–S3` `m=0.5`、`S4` `m=0.6`），主推 `SoftDSABent_v2_UQW1b_25` 在 **4/4** 模型上高于全部 3 种标准真 Q-RTM（`WE_QRTM_Unreg / ZhuLP / Reg`），且在 **$\ge 3/4$** 模型上高于或持平（$\ge -0.005$）同等升级后的最强噪声自适应真 Q-RTM（`DSA_WE_QRTM_W1b`）。
- **`X5_Multipath_Crossover_Audit_S3`**：尖锐多路径透镜 `S3` 上定量记录无噪 `m=1`（真 Q-RTM 物理优势）与含噪不确定 $Q$（贝叶斯 UQ 稳健）交叉边界，且主推与 `WE_Disp_UQW1b_25` 最坏 `min E1 >= RAW_R0 - 0.010`。
- **`X6_Independent_GSLS_FD_S5`**：独立时间域 8 阶 GSLS FD `S5`（`RAW_R0 SNR_img ∈ [+2, +6] dB`）上，主推 `E1_mean` 高于 `RAW_R0`、`WE_QRTM_Unreg`、`WE_QRTM_Reg`，`m=0.5` 高于 `DSA_WE_QRTM_W1b`，且 `E_amp` 较 `WE_Q_DispOnly` 压降 $\ge 25\%$。
- **`X7_VolveTwin_AngleCap_Fix_S6`**：强梯度 + 高速白垩系盖层 `S6_VolveTwin_ChalkGrad`（`RAW_R0 SNR_img ∈ [+2, +6] dB`）上，主推 `SoftDSABent_v2_UQW1b_25` 较旧版 `DSA_Bent_v1_UQW1b_25 (inc55)` 实现 `E1_mean >= +0.015`、高于或持平直射线 `DSA_Str_UQW1b_25 - 0.005`、`m=0.5` 高于 `DSA_WE_QRTM_W1b`，且 `Smile_Frac <= 12%`。
