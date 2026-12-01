# 跨方法独立审稿人全面审计报告（RTM 系列 + Volve AVO 系列，2026-12-02）

- **审稿日期**：2026-12-02
- **审稿标准**：*Geophysics* / *GJI* 独立审稿人红队审计标准（严格以原始源码、原始 `.json`/`.csv`、预登记 `PRE_RUN_HASHES.txt`、原始日志与现场运行单元测试为准，不采信报告自我总结）
- **审稿范围**：仓库内 2026-11-23 至 2026-11-28 期间的 4 组主要实验与方法套件（含前序探索工作树 `bosr-wsuq-20261123`），并与前序独立审稿的 [`PEER_REVIEW_UQ_RTM_XMIR_QRTM_V2_20261129_ZH.md`](PEER_REVIEW_UQ_RTM_XMIR_QRTM_V2_20261129_ZH.md) 横向联动：
  1. `uq_rtm_xmir_fix_20261128`（GitHub `origin/main` 提交 `b2dd213`）
  2. `volve_avo_well_tie_20261128`（本地仓库提交 `49c594c`）
  3. `uq_rtm_geophysics_20261126`（本地提交 `72eaabf` / `fc87e80`）
  4. `uq_rtm_closure_20261125` & `uqw1b_v2`（`uqw1b_v2_core.m` + `uq-rtm-closure-20261125` 工作树）+ 前序分支 `bosr-wsuq-20261123`（6 个子套件）
- **后续 P0 专项整改联动**：基于本审稿报告提出的全部 5 项 P0 优先整改项，同日已完成两套独立预登记 P0 整改实验与 `GOAL` 报告措辞收敛（详见第 5 节交叉索引与 [`VOLVE_AVO_P0_REDESIGN_20261202_ZH.md`](VOLVE_AVO_P0_REDESIGN_20261202_ZH.md)、[`UQ_RTM_P0_REMEDIATION_20261202_ZH.md`](UQ_RTM_P0_REMEDIATION_20261202_ZH.md)、[`UQ_RTM_GEOPHYSICS_248SHOT_AND_IMPROVEMENTS_20261127_ZH.md`](UQ_RTM_GEOPHYSICS_248SHOT_AND_IMPROVEMENTS_20261127_ZH.md)）。

---

## 0. 全局审稿判决总览（跨套件横向对标）

| 套件 / 方法 | 核心定位 | 预登记 / 机械门控核验 | 独立审稿判决 | 最强已证实资产 | 最致命阻断项 |
|---|---|---|---|---|---|
| **`uq_rtm_xmir_fix_20261128`**<br>(`origin/main@b2dd213`) | 弯射线 `SoftDSABent_v2` + `WE_QRTM` 修复版 | 预登记 **`6/8 PASS`**（`X1`/`X7` FAIL）；`PRE_RUN_HASHES.txt` 存在 1 处未披露实改（`scripts/render_and_audit_v2.m`） | **拒稿 / 已被替代（Reject / Superseded）** | 诚实保留 2 项 FAIL；`S6` 定位放宽 `inc_max` `55°→72°` 注入低-$k_z$ 折射背散射的物理机制 | ① `WE_QRTM_Reg` 在 6 个模型上仍为 **100% 休眠 70 dB 稻草人**（`\|Unreg-Reg\| ≤ 3.4e-6`）；② **零实测数据执行**且实测脚本潜伏 4 处未修 Bug；③ `S1–S5` 增益全 `< 0.01`（`N=1`），`S6` 崩塌 `-0.1935` |
| **`volve_avo_well_tie_20261128`**<br>(`VOLVE_AVO_WELL_TIE_PROD_INTEGRATION_20261128_ZH.md`) | Volve 井震标定 + AVO 保幅 Q 补偿（`CW-BOSR` + Gabor Morozov） | 现场实跑 `pytest -q tests` **11/11 PASS**（56.03s）；冻结哈希 9/10 精确吻合（`production_hooks.py` L695–925 事后隔离追加）；`AUDIT_ERRORS=0`；实测门控 **`0/12 PASS`** | **不可投稿 / 需核心算法重构（Reject — 科研诚信标杆）** | **全库最高工程与诚信水准**：独立 Kennett 弹性层状反射率正演、Backus 升尺度、Huber IRLS、零作弊如实报 `0/12 PASS`、合成烟雾闭环成立（`NRMSE(G) 0.659→0.236`） | ① 标量 $\lambda$ Morozov 错配窄带色信号与全频白噪，使实测 `30–50 Hz` 翼部噪声炸裂 `9×–20×`（`F-11 A NRMSE(G)` 恶化至 `1.33–1.63` vs `Raw 0.77–0.91`）；② 单井超级道集（且存在 `hw=2` 步长 Bug 仅叠 9 CDP）盲 `CW-BOSR` 方差发散；③ 上游 Protocol B 以 `M3` 定相破坏 `M0`/`M4` |
| **`uq_rtm_geophysics_20261126`**<br>(`GOAL_FINAL_RESULTS_ZH.md`) | Volve 4–45 Hz 全 248 炮无混叠流式迁移 + `Soft-DSA-Ray` + `J0+J1` + `est_eb_v2` | **事后探索（无预登记冻结）**；`SpatialUQ_v3` 与 `PSAE-w2` 负向消融如实留档 | **大修（Major Revision）**（距《Geophysics》主刊仍缺关键实证闭环） | 全 248 炮 6.25 m 无混叠实测跑通（识别 `seq079` 双源 Flip-Flop 3D 跨线偏置）；配对劈分高频可重复性（`m=0.6`）将过补偿损失相对 `IQ70`/`W1b` 削减 `46%–81%`；`J0+J1` 气烟囱误差 `<1%` | ① **原版结论过度拔高**（原 L270 称“无懈可击”），实测 `F-5` 井震提升 **`+95.9%` 来自 `PSAE`**，`UQW1b-v2` 边际贡献 **`-2.9%`**，主推 `SoftDSARay` 因 50° 局部角限裁掉 33% 覆盖跌至 `0.5019`（低于零补偿 `0.5272`）；② `est_eb_v2` 实测几乎无差异（`w_EB=0.967`）；③ 缺波方程黏声 Q-RTM 基线与常数 `Q=120` |
| **`uq_rtm_closure_20261125`** & **`uqw1b_v2`**<br>(`UQ_RTM_CLOSURE_AND_ERRATA_20261125_ZH.md`, `uqw1b_v2_core.m`) | 对 `20261124` 报告的公开勘误、真无混叠开机闭环与 `v2` 核心算子 | 预登记 **`8/8 PASS`**；9/9 冻结文件 SHA-256 **100% 精确匹配**；Gate `R0` 零报错 | **RTM 系诚信与整改标杆，但科学层面仍为大修（Major Revision）** | 主动公开 5 项旧报告勘误（`E-1`–`E-5`）并首创 `audit_report_integrity.py`（旧报告抓 38 处违规）；`uqw1b_v2_core.m` 的 `J0+J1`（内存降 `35.5×`）与 `est_eb_v2` 去 Jensen 偏置扎实可靠 | ① `8/8 PASS` 检验的是内部整改闭环而非顶刊外部完备性（`R2` 仅要求超 `RAW_R0 +0.04`，实则 `PSAE` 占 `+117.7%`、`UQW1b` 占 `-17.4%`，且 7 个基线在 `F5_fix` 上反超主推）；② 4–45 Hz 仍用 `[::2]` 124 炮混叠炮距与常数 `Q=120`；③ 遗留 `circshift` 与无权全炮 `tstar_anc` 两项源头 Bug |
| **前序探索线 `bosr-wsuq-20261123`**<br>（6 个子套件） | `wsuq_rtm`, `uq_rtm_spg`, `dsa_confirm`, `offset_q_bosr`, `anchor_norm_phasediag`, `volve_closure` | 仅 `volve_closure` `5/5 PASS`；其余 5 项均未全通（`0/3` 至 `3/5`） | **已归档研究演进史（诚实负结果留档，不可直接作为主推方法）** | 诚实记录了多条被证伪路线（`WS-UQ`、`SPG`、`BOSR T11` 实测 Q 恢复失败等），未美化结果 | 多数核心假设被自身预登记判决证伪，仅保留经验教训与局部组件 |

---

## 1. 逐套件深度审稿意见

### 1.1 `uq_rtm_xmir_fix_20261128`（GitHub `origin/main@b2dd213`）

- **审稿判决**：**拒稿 / 已被替代（Reject / Superseded）**
- **已证实优势**：
  1. **诚实保留预登记失败项**：按冻结脚本如实报告 `6/8 PASS`（`X1_Synth_Win_Rate` 仅 `1/5` 失败、`X7_Volve_Field_Validation` 未跑失败），未事后改门槛洗白。
  2. **`S6_VolveTwin_ChalkGrad` 物理机制诊断有参考价值**：定量揭示了将 `inc_max_deg` 从 `55°` 放宽至 `72°` 时，强垂向速度梯度中的广角折射/回转波背散射灌入未滤波 RTM 导致全带 `E1` 从 `0.4719` 骤降至 `0.1692`（同期高频 `E1_HF` 由 `0.6342` 升至 `0.6529`，`E_amp` 由 `0.1581` 减半至 `0.0742`）。
- **核心阻断缺陷（原始源码与 `synth_S1..S6.json` 核实）**：
  1. **`WE_QRTM_Reg` 在全部 6 个合成模型上仍是 100% 休眠的 70 dB 稻草人**：直接比对原始 JSON 中 `WE_QRTM_Unreg` 与 `WE_QRTM_Reg` 的 `E1` 均值，差值仅为：`S1` `3.4e-6`（`0.664590 vs 0.664593`）、`S2` `2.5e-7`（`0.694830 vs 0.694830`）、`S3` `8.2e-7`（`0.715785 vs 0.715786`）、`S4` `8.8e-7`（`0.623784 vs 0.623785`）、`S5` `1.4e-6`（`0.681382 vs 0.681384`）、`S6` `2.5e-8`（`0.019156 vs 0.019156`）。`gain_s(70) = 2.5008e-8` 远超全模型最大衰减，无任何真实可用的 `15/20/25 dB` 稳定化波方程 Q-RTM 对照。
  2. **零实测数据执行 + 实测脚本潜伏 4 处硬伤**：`run_volve25_xmir_qrtm_v2.m` 处于 `PENDING_EXTERNAL_FIELD_CACHE` 从未运行；代码审计查实该脚本仍含：① 无权全炮中位数定标 `tstar_anc`（L76–78：`median(double(TS_bv2(am,:)), 'all')`）；② **不公平估噪对比**（L127–129：`DSA_Str` 与 `DSA_Bent_v1` 喂原始 `INV3`，仅主推 `SoftDSABent_v2` 喂去偏 `INV_EB2`）；③ `uq_rtm_xmir_qrtm_v2_core.m` L252–260 未屏蔽折射回转点致 `X_tab` 插值污染；④ 仅使用普通 1 阶 `eikonal_fs`（非因式分解程函，致 `dip=0°` 仍有 `20.6 m`、`+20°` 达 `43.2 m` 残差）且沿用 `circshift`。
  3. **极微小效应量 + 不对称升级**：即便给 `SoftDSABent_v2_UQW1b_25` 独享 `soft_dip_shrinkage`（`phi0=8°`）与 `delta_xmir(c_st)` 展宽（未同步给 `DSA_Str`），在 `S1–S5` 上相对 `DSA_Str_UQW1b_25` 的 `E1` 增量仅 `+0.0040 / +0.0085 / +0.0051 / +0.0038 / +0.0046`（全 `< 0.01` 且单随机种子 `N=1`），而在 `S6` 上反跌 `-0.1935`（相对 `DSA_Bent_v1` 跌 `-0.3027`）。
  4. **未披露哈希失配 + ~2× 振幅欠补偿偏置**：`PRE_RUN_HASHES.txt` 9 个文件中 8 个为 `LF_MATCH`，但 `scripts/render_and_audit_v2.m` 存在未披露的实质修改（`REAL_MISMATCH`）；6 个模型全部在 $m=0.5/0.6$（2 倍强补偿）处 `E_amp` 达到最低（`S1: 0.061 vs 0.136`, `S5: 0.001 vs 0.066`, `S6: 0.017 vs 0.080`）。

---

### 1.2 `volve_avo_well_tie_20261128`

- **审稿判决**：**不可投稿 / 需核心算法重构（Reject — 全库工程质量与科研诚信标杆）**
- **已证实优势**：
  1. **全库最高工程规范与独立正演验证**：现场运行 `pytest -q tests` **11/11 PASSED（56.03 s）**；`PRE_RUN_HASHES_PROD_20261128.txt` 9/10 精确吻合（仅 `production_hooks.py` L695–925 隔离追加事后钩子）；`AUDIT_ERRORS=0`；具备独立 Kennett 全波弹性层状反射率正演（`forward_model.py:238-377`）、Backus 升尺度与 Huber IRLS 稳健 Shuey 回归（`avo_metrics.py:51-98`）。
  2. **合成概念验证闭环扎实**：`smoke_run_prod` 合成测试中，`CW-BOSR` 将 $Q_{\text{est}}$ 从 `141.45` 修正至 `60.40`（真值 `55.52`），公平 Protocol B 下 `NRMSE(G)` 从 `0.659` 降至 `0.236`，`|Δθ_AVO|` 从 `12.22°` 压至 `0.09°`。
  3. **典范级 FAIL-First 科研诚信**：实测 12 项门控 **`0/12 PASS`** 置顶直述，主动揭示上游 `pipeline.py` Protocol B 的 `M3` 定相偏差制造虚假 `C2 PASS`。
- **核心阻断缺陷（作者自诊 + 审稿人新增查实）**：
  1. **实测全败（`0/12 PASS`）的数学根因 — 标量 $\lambda$ Morozov 错配窄带色信号**：`production_hooks.py:612-621` 将窄带色信号残差与全频（`0–125 Hz`）白噪目标能量匹配，使标量 $\lambda \in [1.78\times 10^{-6}, 3.16\times 10^{-3}]$ 触底，即便输入实测 VSP Q 并使用事后 Shuey 正交噪底（`11.4 dB`），仍将 `30–50 Hz` 翼部噪声放大 `9×–20×`，导致 `F-11 A` 上 `NRMSE(G)` 恶化至 `1.329–1.626`（远差于无补偿 `M0_Raw` 的 `0.772–0.910`）。
  2. **单井超级道集盲 `CW-BOSR` 方差崩溃 + `io_volve.py` 步长 Bug**：两口 Volve 井盲估均发散（`F-11 A`: $1000/Q = +2.94 \pm 82.63 \to Q=250$；`F-1 A`: $+64.85 \pm 35.76 \to Q=15.42$）；代码复核另查实 `io_volve.py:340-342` 在 Volve 线/道步长为 `2` 的 SEGY 上使用 `supergather_half_width=2`，实际仅叠加 **`3×3 = 9` 个 CDP**，静默丢弃了本地 `5×5` SEGY 中 `16/25` 个 CDP。
  3. **上游 `pipeline.py:220-235` Protocol B 相位锚定污染**：以 `M3_Proposed` 的统一子波相位作为全场基准，在 `F-1 A` 上人为破坏 `M0_Raw`（`r(P): 0.861 → 0.195`）与 `M4_Oracle`（`-0.496`），制造伪 `C2 PASS`。
  4. **审稿人新查出 3 处隐藏硬伤**：① `production_hooks.py:629` 写死 `gain_all <= 15.0`（注释误称 `"never active in normal SNR"`），实测在临时 VSP Q 档实际触发并意外改善 `M4`，而 Gabor 频散搬移仍使 `F-1 A` 目标窗 `G_15_30` 飙升至 `25×–38.7×`；② `avo_metrics.py:231-235` 在 `P` 峰值索引 `r_idx` 处计算 `rel_g_obs = g[h_idx]/g[r_idx]`，存在梯度过零分母爆破风险；③ `F-11` 实测 VSP Q 未过 `G1` QC（深层 $R^2 = 0.032$，浅层 $Q_{\text{top}} = -63.1$），盲井 `F-1 A` 缺独立 VSP Q 且因 `440 m` 井斜存在 `-12 ms` 滞后。

---

### 1.3 `uq_rtm_geophysics_20261126`

- **审稿判决**：**大修（Major Revision — 尚未达到《Geophysics》主刊接收标准）**
- **已证实优势**：
  1. **真实全 248 炮 6.25 m 无混叠流式迁移与双源诊断**：`run_goal_volve45_248shot_v3.m` 完成 165 频（`df = 0.25 Hz`）全 248 炮实测运行（~10.76 h），定位 Volve `seq079` 双源 Flip-Flop 3D 跨线偏移（Source A `116 m` vs B `67 m`），并构建零跨线偏置的配对平衡劈分。
  2. **配对劈分高频可重复性优势真实可核验**：在真实提升 `28–40 Hz` 振幅（`1.49×–1.62×`）的所有方法中，配对劈分过补偿端（`m=0.6`）`SoftDSARay_UQW1b_v2_25_248`（`0.8848`）与 `DSA_UQW1b_v2_25_248`（`0.8728`）相对零补偿 `DSA_R0_Eq`（`0.8934`）的损失为 `-0.0086` / `-0.0206`，较确定性 `DSA_W1b`（`0.8552`, `-0.0382`）与 `DSA_IQ70`（`0.8470`, `-0.0464`）显著更稳健。
  3. **负向消融与定标失误透明留档**：显式标注“事后补充（非预登记确认）”；如实淘汰并保留 `SpatialUQ_v3`、`PSAE-w2` 与 `U11` `-12.58 dB` 定标失误；二阶矩 `J0+J1` 误差验证扎实（`m=1` `0.20%–0.95%`，`m=0.5` `≤2.2%`）。
- **核心阻断缺陷（原始源码与 JSON 核实）**：
  1. **结论过度拔高且与自身边际归因表矛盾**：原版 `GOAL_FINAL_RESULTS_ZH.md` L270 宣称构成“无懈可击的《Geophysics》实测证据链”，但同文第 3.2 节（L222–225）阶梯归因表显示 Volve 248 炮 `F-5` 井震提升 **`+95.9%`（`+0.0457`）来自 `PSAE`**，而 **`UQW1b-v2` 本身边际贡献为负（`-0.0014`, `-2.9%`）**；主推 `DSA_UQW1b_v2_25_248`（`0.5258`）在 `F-5` 上低于零补偿 `DSA_R0_Eq`（`0.5272`）、`SA_R0_Eq`（`0.5306`）、`DSA_PH`（`0.5337`）与 `SA_UQW1b_v2`（`0.5288`），独立源阵劈分高频均值（`0.8205`）亦略低于零补偿 `DSA_R0_Eq`（`0.8236`）。
  2. **论文最终推荐的统一主推算法 `SoftDSARay_UQW1b_v2_25_248` 在实测 `F-5` 掉分最多**：`F5_fix` 跌至 **`0.5019`**（低于直射线 `DSA_UQW1b_v2` `-0.0239`，低于零补偿 `-0.0253`）。根因在于 `prep_volve45_248_eikonal.m:108,121` 对弯曲后更大的局部折射角硬套相同 `th_cap = 50°`，将有效覆盖次数从 `150.9` 砍至 `101.5`（损失 33%）；且 `uqw1b_v3_core.m:46-112` 为忽略 $\partial v/\partial x$ 的 **1D 垂向柱 Snell 积分** + 普通 1 阶 `eikonal_fs`。
  3. **`est_eb_v2` 在实测端几乎无数值差异**：Volve 4–25 Hz `med_w_EB_dsa = 0`（100% `B=1`）；Volve 4–45 Hz 248 炮 `w_EB = 0.967`（97% `B=300`），致 `DSA_UQW1b_v2_25_248`（`0.5258`, `coh_hf 0.8205`, `G_HF 1.55x`）与未用 `est_eb_v2` 的 `B300` 对照（`0.5258`, `0.8207`, `1.54x`）小数点后 4 位几乎完全重合。
  4. **底层物理与实验局限**：Volve 沿用海底以下常数 `Qm = 120`（`prep_volve45_248_eikonal.m:41`）+ 无权全炮 `tanc = median(double(TS(anc_mask(:), :)), 'all')`（L82/95/109/122）；`F-14 L0` 全负（`-0.16 ~ -0.18`）且 `±60 m` 全撞 `-60 m` 搜索墙并沿用 `circshift`；合成 `U6–U11b` 零波方程黏声 Q-RTM 对照、同求解器 Helmholtz 反演犯罪、单随机种子（`N=1`），且 `U6/U7/U9/U10/U11b` 全在 `m=0.5` 达最优 `E_amp`、`U6/U9/U10` 上平层 `SA` 胜过或持平 `SoftDSARay`。

---

### 1.4 `uq_rtm_closure_20261125` + `uqw1b_v2`（`uqw1b_v2_core.m`）

- **审稿判决**：**RTM 系列科研诚信与流程最扎实（预登记 `8/8 PASS`、9/9 精确 SHA-256 吻合、Gate `R0` 0 报错），但科学层面仍为大修（Major Revision）**
- **已证实优势**：
  1. **典范级公开勘误与机械化自审体系**：对 `20261124` 报告公开发布 5 项勘误台账（`E-1`–`E-5`），构建 `audit_report_integrity.py`（在旧报告上捕获 38 项违规，新报告 0 报错通过），9/9 冻结文件逐字节 SHA-256 一致。
  2. **四项异常 `D1–D4` 定量物理归因清晰**：查实 `F-14` `-55~-60 m` 速度深标滞后、`RAW > DSA` 双因拆分（49.5% 斜率 + 50.5% 覆盖）、`100 Hz` 偶然相移过零及 `PSAE` 去 `(2πf)^2` 独立归因（4–25 Hz 上约 61% 去 `(2πf)^2` + 39% 盲子波与浅层锚定）。
  3. **`uqw1b_v2_core.m` 核心组件具工程复用价值**：`est_eb_v2` 消除 v1 逐点 `max(..., iv1)` 的 Jensen 正偏置（最坏 `|e|` 由 `1.69` 降至 `0.57`）；单遍二阶矩环形缓冲 `J0+J1` 将 41 频缓冲内存从 `22.66 GB` 压至 `0.64 GB`（`35.5×`）且 42 Hz 误差仅 `0.55%`；频变 Nyquist 门控 `DSA(f)` 物理清晰。
- **核心阻断缺陷（原始源码与 JSON 核实）**：
  1. **`8/8 PASS` 验证的是内部整改闭环而非外部顶刊完备性**：`R2` 仅考核 `F5_fix > RAW_R0 + 0.04`，但同报告阶梯归因表（`UQ_RTM_CLOSURE_AND_ERRATA_20261125_ZH.md:221-226`）显示 `+PSAE` 贡献 **`+117.7%`（`+0.0797`）**，而真开机 `UQW1b` 贡献 **`-17.4%`（`-0.0118`）**；`volve45_closure` 18 法中 **7 种基线在 `F5_fix` 上反超主推**（`0.5418`），包括 `DSA_R0_Eq (0.5536)`、`DSA_PH (0.5561)`、`NoW2 (0.5569)` 与休眠态 `S4Hiv (0.5597)`。
  2. **仍运行在 `[::2]` 124 炮空间混叠数据与常数 `Q=120` 上**：未整合 248 炮 `[::1]`，35–45 Hz 炮距空间假频角仅 `26.4°–34.9°`。
  3. **两个跨代遗传的底层源头 Bug**：① `uq_rtm_unified_core.m:297` `well_tie_full` 使用 `circshift(tr_b, L)` 导致 41–61 点短测井边界周期卷绕；② `uqw1b_v2_core.m:181` 与 `run_closure_volve25_psae_ctrl.m:63` 均使用无权全炮中位数 `median(double(TS_dsa(am, :)), 'all')` 定标 `tstar_anc`，混入大量被切除远炮，系统性抬高浅层锚点并压低储层相对衰减。
  4. **合成 `U6–U9` 局限**：3/4 模型上平层 `SA` 胜过 `DSA`（`U6/U8/U9`）；`U8` 上纯相位 `DSA_PH (0.7644)` 反超主推（`0.7355`）；`E_amp` 在 `U7/U8/U9` 上劣于确定性 `DSA_W1b`；单随机种子、同求解器 Helmholtz 正反演、零波方程黏声 Q-RTM 对照。

---

### 1.5 前序探索分支 `bosr-wsuq-20261123` 速审（原始 `*_verdict.json` 核验）

| 子套件 | 原始预登记判决 | 审稿定位 |
|---|---|---|
| `wsuq_rtm_20261123` | **0/3 PASS**（`T21_Eik_Volve`, `T21_RTM2D_Gain`, `T21_RTM2D_NoHarm` 全 FAIL） | 已被证伪：2D RTM 上 `WS_UQ1` `E1` 低于旧 `UQW1`（`0.7379 vs 0.7562`，`m=1` 降 `-0.0263`），属诚实保留的负结果 |
| `uq_rtm_spg_20261123` | **1/4 PASS**（仅 `G4` PASS；`G1/G2/G3` FAIL） | 已被证伪：平层 `SPG` 在陡倾 `G2` 退化且未能拉开公平 UQ 裕度，催生后续 `DSA` 路线 |
| `uq_rtm_dsa_confirm_20261123` | **2/5 PASS**（`K1/K2/K4` FAIL，`CORE_CONFIRM_PASS=False`；仅 `K3/K5` PASS） | 确认性实验核心未通过（`K2` 陡倾与 `K4` 振幅均未达标），仅证明 `DSA` 需配合 `B=300` 与 `PSAE` 升级 |
| `offset_q_bosr_20261123` | `bosr`: **4/6 PASS**（`M0_repro`/`M_Tune` FAIL）；`T11`: **3/5 PASS**（`T11_S1_Recov`/`T11_Raw_TrueQ` FAIL） | 关键短板：合成 Q 恢复（`S1_Recov`）与实测真 Q（`Raw_TrueQ`）双双失败，与后续 `volve_avo_well_tie_20261128` 单井盲 `CW-BOSR` 发散一脉相承 |
| `anchor_norm_phasediag_20261123` | **1/3 PASS**（`N0` PASS；`N1_ClosedForm`/`N3_DepthScaling` FAIL） | 浅层锚定归一化相图诊断，闭式近似与深度缩放律未达预登记精度门槛 |
| `uq_rtm_volve_closure_20261123` | **5/5 PASS**（Volve 4–25 Hz 窄带单井闭环） | 较早的 4–25 Hz 窄带闭环；`F5` 对 `W1` 差值仅 `+0.0024`（统计持平），未覆盖 4–45 Hz 宽带与 `F-14` 深标问题 |

---

## 2. 跨仓库系统性共性病灶审计（6 项共性根因）

1. **`tstar_anc` 无权全炮中位数 Bug 跨 4 代脚本传播**：`run_closure_volve25_psae_ctrl.m:63` → `uqw1b_v2_core.m:181` → `prep_volve45_248_eikonal.m:82/95/109/122` → `run_volve25_xmir_qrtm_v2.m:76-78`，因 `w_floor = 1e-4` 使所有被孔径切除的远炮均参与浅层中位数计算，将 `tstar_anc` 系统性抬高约 `1.42×`（`11.55 → 16.37 ms`），进而把储层相对衰减 $\Delta t^*_{\text{rel}}$ 低估约 `1.85×`（`10.50 → 5.67 ms`）。
2. **`circshift` 周期回卷井震评测 Bug 贯穿全部 RTM 套件**：`uq_rtm_unified_core.m:297` 及其拷贝版本在 41–61 点短测井段上使用周期循环移位 `circshift`，同时 `well_tie_split` 硬编码 `-30 m` 滞后。
3. **`UQW1b`（$\sigma=0.447$）存在跨模型普遍的 ~2× 振幅欠补偿偏置**：在 `U6–U11b` 与 `S1–S6` 上，`E_amp` 普遍在 $m=0.5/0.6$（2 倍补偿）而非 $m=1$ 处最优。
4. **全 RTM 线长期缺乏“真实开机 15–25 dB 波方程黏声 Q-RTM”与“多随机种子独立时域 GSLS-FD 基准”**：`closure`/`geophysics` 无波方程对照；`xmir_fix` 的 `WE_QRTM_Reg` 因 `70 dB` 阈值休眠（`≤ 3.4e-6`）；全线合成为单随机种子（`N=1`）且除 `S5` 外多为 Helmholtz 同求解器基准。
5. **实测 Volve 端高度受限于常数 `Q=120` 与单井 1D 标定**：单井 `F-5` 增益 95%–118% 来自前端 `PSAE` 浅层均衡，`UQW1b` 后端在 `F-5` 上常为负或统计不可区分（`< 0.01`），单凭 `F-5` 无法支撑“实测精度领先”主张。
6. **AVO 线与 RTM 线各自长短板互补却未打通**：AVO 线具备全库最严密的独立弹性正演与工程测试体系，但受困于标量 $\lambda$ Morozov 炸噪、单井 `3×3` 盲 `CW-BOSR` 发散与 `compute_oblique_t_star` 固定 `vp_ref` 失配；RTM 线在无混叠 248 炮配对劈分上跑出真实高频可重复性稳健收益，但缺真实开机波方程对照、干净的锚定/井震实现与无反演犯罪多种子基准。

---

## 3. P0 / P1 优先整改路线建议（审稿原建议）

### P0（立即可修、成本低、直接消除审稿人一票否决点）
1. **P0-1**：修复 `well_tie_full` / `well_tie_split` 的 `circshift` → 改为无回卷互相关（迁移剖面真实深度滑窗主口径 + 有效重叠截断副核验，并修正 `well_tie_split` 硬编码 `-30 m` 滞后）；
2. **P0-2**：修复 `tstar_anc` → 改为孔径权重 `w_dsa` 加权中位数（仅统计有效照明炮），并在 Volve 4–25 Hz / 4–45 Hz 上精确重算验证；
3. **P0-3**：为 `WE_QRTM_Reg` 与 `DSA_WE_QRTM_W1b` 补跑真实开机 `15 / 20 / 25 dB` 稳定化波方程 Q-RTM 对照，彻底替换 `70 dB` 休眠基线；
4. **P0-4**：删除 `GOAL_FINAL_RESULTS_ZH.md`（及其生成器与根目录镜像）中“无懈可击”等过满措辞，将 Volve 主主张诚实收敛为高频恢复与过补偿配对劈分稳健性，不宣称提升单井 `F-5` 相关性；
5. **P0-5**：若继续推进 `volve_avo_well_tie_20261128`，用 Shuey 正交残差盲估频变正则 $\lambda(f)$ 替换标量 $\lambda$ Morozov，彻底移除 L629 隐式 `15.0` 硬截断，修复 `hw=2→4` 并把 `CW-BOSR` 升级为多 CMP 区域池化，修正 `pipeline.py` Protocol B 相位锚定（`PB_IndivRefPhase`）与 `avo_metrics.py` 梯度比零点风险。

### P1（冲击 *Geophysics* 主刊必需的外部硬核证据）
1. **P1-1**：用独立时域 GSLS 有限差分（或伪谱）正演生成多随机种子（$N \ge 5$）合成基准，破除 Helmholtz 同求解器反演犯罪并给出均值±标准差；
2. **P1-2**：升级 `Soft-DSA-Ray` 为真 2D 因式分解程函（Factored Eikonal）射线追踪并解耦 `th_cap`（同时在强速度反转盖层如 `S6` 上引入拉普拉斯/波数域低-$k_z$ 潜行波滤波），验证 Volve `F-5` 不再掉分；
3. **P1-3**：从第一性原理推导并修正 `UQW1b` 在 `m=1` 处的系统性振幅欠补偿偏置（区分振幅增益无偏性与相位阻尼）。

---

## 4. 附记：2026-12-02 同日双线 P0 专项整改完成状态索引

按照上述 P0 建议与用户逐项确认的设计规范，历史冻结目录均保持 100% 只读未动，同日已全部完成双线 P0 独立整改与机械审计，详情请见对应归档报告：
- **RTM P0-4（措辞收敛与生成器加固）**：已从 `render_and_audit_goal_master_report.py` 源头修订并重新生成同步镜像，零违禁词、`AUDIT_ERRORS=0` → 见 [`UQ_RTM_GEOPHYSICS_248SHOT_AND_IMPROVEMENTS_20261127_ZH.md`](UQ_RTM_GEOPHYSICS_248SHOT_AND_IMPROVEMENTS_20261127_ZH.md)。
- **AVO P0-5（`volve_avo_p0_redesign_20261202`）**：已抽取 OSDU S3 64-CMP（`3.20 km`）区域测网并修复 `hw=4`、逐层 Snell、局部噪底、Gate 1 RMO、频变 Wiener $\lambda(f)$（零 `15.0` 硬截断）、`PB_IndivRefPhase` 与稳健 RMS 梯度比（`19/19 pytest`、`32/32` 哈希一致、`AUDIT_ERRORS=0`、`16/16` Morozov 收敛，区域盲估恢复至 `Q=64.6/90.1`，盲井 `F-1 A` `r(P)=0.888–0.900, r(G)=0.684–0.712, |Δθ|=4.3°–4.4°`），并如实报告 v1 原始预登记与 Rev 2 补跑总门控仍为 `0/8 PASS` → 见 [`VOLVE_AVO_P0_REDESIGN_20261202_ZH.md`](VOLVE_AVO_P0_REDESIGN_20261202_ZH.md)。
- **RTM P0-1/2/3（`uq_rtm_p0_remediation_20261202`）**：已以 `eb9b961` 为基座移植 `S6` 并完成 `15/20/25 dB` 真实开机波方程 Q-RTM 对照、无回卷 `well_tie_full`、孔径加权中位数 `tstar_anc` 双 Volve 零 LU 精确重算 + `volve25_v2` 全深度声学补跑（`10/10` 冻结哈希吻合、v1 7-关与 v2 9-关审计均 `AUDIT_ERRORS=0`、`10/10` MATLAB 测试 + `10/10` Python 测试全过；预登记总判决如实为 `4/7 PASS`，`G4/G5/G6` 单一集中于 `S6` 低-$k_z$ 白垩系潜行波反散射）→ 见 [`UQ_RTM_P0_REMEDIATION_20261202_ZH.md`](UQ_RTM_P0_REMEDIATION_20261202_ZH.md)。
