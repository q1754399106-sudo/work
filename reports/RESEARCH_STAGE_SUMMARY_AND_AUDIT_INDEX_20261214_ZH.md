# 地震衰减补偿与 UQ-RTM 阶段性成果总账、独立代码审计与多 Agent 审核指南（2026-12-14）

> **文档用途**：本文件作为 `q1754399106-sudo/work`（`main` 分支）截至 **2026-12-14** 的阶段性研究总账、实事求是成熟度评估、P4.4/P4.5 独立红队代码评审记录及下一步详细方案，旨在帮助外部审稿人与多 Agent 协作团队快速定位全部冻结代码、原始 JSON/CSV、预登记裁决与核心争议点。
> **科研诚信声明**：本文全部预登记裁决与定量指标均直接核对自仓库冻结文件与原始 `.json`/`.csv`，严格遵循 **FAIL-First 优先直述、全量零省略、不修改历史冻结门槛、优势与限制对称陈述**原则。历史冻结目录全程保持 100% 只读零篡改。

---

## 0. 当前关键未通过项与未闭合硬伤直述（FAIL-First）

在总结阶段性进展前，按红队审计规范优先列出当前核心未闭合项与已止损支线：

1. **实测穿井波形保真度尚未形成正面闭环**：
   - 固定配准井震标定（`uq_rtm_p3_rev_20261209`）显示，Volve `dline=5081` 两个频带（`4–25 Hz` / `4–45 Hz`）均以未补偿基线 `R0_Eq` 固定配准相关最高（`+0.8160` / `+0.3252`）；4–45 Hz 的 `25–42 Hz` 子带存在约 `40 m` 残余时深错配（来源尚未定案）；Viking 井震相关绝对值极低（`0.066–0.104`，W5 为负）且深部速度非全盲；Utah FORGE 陆地两测线无直接穿井（井 `58-32` 侧偏 `2.4–2.7 km`）。
2. **陆地实测与多盆地实测存在明确失效边界**：
   - `uq_rtm_p4_land_20261209`（Utah FORGE 2D）预登记裁决 **`3/7 PASS, 4/7 FAIL`**（`P4_G2` 因 `0.21%` 浅层截断越过 `0.01%` 门槛；`P4_G4/G5` 揭示 `Line 302` 陡地形结晶岩无静校正下高频相干坍塌至 `~0.30`、深部花岗岩高 Q 触顶 `600`；`P4_G6` 揭示陆地低速表层 Snell 聚束使直射线 `SoftDSA_Str / Cone18` 优于 `inc_max=85°` `SoftDSA_Bent_v2`）。
   - `uq_rtm_p3_field_20261209` 原裁决 **`6/8 PASS, 2/8 FAIL`**（`P3_G3` Volve 5065 画弧降 43% 未达 50%；`P3_G6` Viking W5 `1/Q` 不可辨识）。大修后的 `ID-Rule v1.0` 在前瞻窗口 `viking_wc` 仅验证了“开启”分支，**尚缺“关闭”分支的前瞻实测实例**。
3. **贝叶斯 Q 不确定性的实测额外收益极小，局部估计 `σ̂_Q` 被证伪**：
   - 合成 4-SLS 阶梯归因表明 `20 dB` 软帽 `s20` 贡献了 `71.0%–99.2%` 过补偿保护；实测严格折内 CV 上，`UQWSym20` 相对同限幅确定性 `W1b20` 仅 `+0.24 ~ +0.36 pp`（前瞻 `viking_wc` 反低 `-2.46 pp`），等增益高频相关差 `<0.003`（统计不可区分）；局部估计 `σ̂_Q` 为负面结果。
4. **最新机制研究 P4.4 / P4.5（`2026-12-12`）仅停留在 49 频点零维合成与理想外证**：
   - P4.4 预登记 **`8/9 PASS`**（`C2_wide` 失败：`accurate_fused - P43_6 = +0.00532`，95% CI `[+0.00159, +0.00905]`）；P4.5 预登记 **`12/12 PASS`**（加 MATLAB C9 计 13/13），但独立代码审稿发现 4 项重要限制与瑕疵（见第 2 节）：8% 精度神谕级外证假设（`anchor_only` 拿走几乎全部收益）、`±1 ms` 后选择推断覆盖率跌至 `0.73–0.76`、`mismatch/confounded` `19.6%` 误选时移、补偿算子错用训练块 `smooth` 致 `wide` 上主法反超 `oracle`（`0.49023` vs `0.49038`）。
5. **已止损/暂缓支线（预登记均未过，保留为负面知识资产）**：
   - 路线 2 扩散先验 + SMC（`fk_diff_qcomp_gate0_20261202`）：v1 与事后 SVD 预条件均 **`0/6 PASS`**，正式止损；
   - 路线 1 v3 神经 RNPE vs 经典 Student-t（`rnpe_bayesq_v3_closure_20261208`）：**`1/8 PASS`**，零训练经典 `Bayes_StudentT_SR_v3_tight` 反超神经 `RNPE_DR_v3`（盲 Volve `4.22 vs 7.01`），收敛为弃神经；
   - Volve AVO 闭环（`volve_avo_p0_redesign_20261202`）：v1 与修 6 处缺陷后 Rev 2 均 **`0/8 PASS`**，按规划暂缓。

---

## 1. 全阶段研究成果总账（面向多 Agent 审核快速索引）

仓库内全部核心实验均位于 `main` 分支的 `地震衰减补偿研究/` 目录，且核心报告统一镜像至 `reports/` 目录。

| 阶段 | 仓库实验目录（`地震衰减补偿研究/...`） | 归档主报告（`reports/...`） | 预登记裁决 | 冻结哈希与审计 | 核心定位与结论摘要 |
|---|---|---|---|---|---|
| **P1 合成与 Volve** | `uq_rtm_p1_geophysics_20261202` | `UQ_RTM_P1_GEOPHYSICS_20261202_ZH.md` | `4/7 PASS`（`G2/G5/G6 FAIL`） | `11/11`, `10/10` 单测, `AUDIT=0` | 建立 4-SLS（原误标 3-SLS，P2 勘误）多模型框架，发现 Volve `4–25 Hz` `Q=120` 蓝倾过冲 |
| **P2 公平消融与 Marmousi-II** | `uq_rtm_p2_geophysics_20261207` | `UQ_RTM_P2_GEOPHYSICS_20261207_ZH.md`<br>`UQ_RTM_P2_AUDIT_ADDENDUM_20261208_ZH.md` | `7/9 PASS`（`G2/G7 FAIL`） | `13/13`, `15/15` 单测, `AUDIT=0` | 修复 P1 M1–M8；8 个 4-SLS 模型公平阶梯归因（`s20` 71%–99% + 贝叶斯 8/8 正边际）；确立 `Cone18` vs `Bent_v2` 切换边界 |
| **P3 北海多盆地实测** | `uq_rtm_p3_field_20261209` | `UQ_RTM_P3_FIELD_EVIDENCE_20261209_ZH.md`<br>`UQ_RTM_P3_AUDIT_ADDENDUM_20261209_ZH.md` | `6/8 PASS`（`G3/G6 FAIL`） | `10/10`, `AUDIT=0` | 扩展至 Volve `5065` + Viking Line 12 `W4/W5` + 7 井 `β_c` + 4 VSP；暴露 W5 不可辨识恶化 |
| **P3 审稿大修与前瞻检验** | `uq_rtm_p3_rev_20261209` | `UQ_RTM_P3_REV_REBUTTAL_20261209_ZH.md`<br>`UQ_RTM_P3_REV_RESPONSE_REPORT_20261209_ZH.md` | 事后复核 + 前瞻 `viking_wc` 启用通过 | 补丁登记一致, `12/12` 审计 `AUDIT=0` | **关键叙事收敛**：转向“基于 `1/Q` 可辨识性的补偿开关规则”；修 `1/Q<0` 钳位与 `mean_unbiased`；证伪 `σ̂_Q`；固定配准井震不支持提成像精度 |
| **P4 陆地二维实测** | `uq_rtm_p4_land_20261209` | `UQ_RTM_P4_LAND_EVIDENCE_20261209_ZH.md`<br>`UQ_RTM_P4_LAND_AUDIT_ADDENDUM_20261209_ZH.md` | `3/7 PASS`（`G2/G4/G5/G6 FAIL`） | `43/43`（P1–P4 全链）, `14/14` 审计 | Utah FORGE `L301` 正面泛化（`Q_eff=84.9–156.3`, `CV8 63.4%`, `PSDM env 0.2667→0.3212`）；`L302` 划定缺静校正陡地形失效边界与 `shared` 伪相关陷阱 |
| **P4.4 幅相不可辨识机制** | `uq_rtm_p4_4_identifiability_20261212` | `UQ_RTM_P4_4_IDENTIFIABILITY_20261212_ZH.md`<br>`UQ_RTM_P4_4_IDENTIFIABILITY_PLAN_20261212_ZH.md` | `8/9 PASS`（`C2_wide FAIL`） | `6/6`, MATLAB 30 项 `≤4.0e-15` | 精确构造等观测异真值反例（`<5e-16`, minimax `≥0.18766`）；暴露 3 参联合拟合损 `wide`、共污染穿透三路一致 |
| **P4.5 相位选模与校准来源** | `uq_rtm_p4_5_phase_calibration_20261212` | `UQ_RTM_P4_5_PHASE_CALIBRATION_20261212_ZH.md`<br>`UQ_RTM_P4_5_RESULTS_INDEX_20261212_ZH.md` | `12/12 PASS`（+C9 MATLAB 245 项 `≤2.22e-15`） | `10/10`（含 P4.4）, 4 CSV 全校验 | 幅度约束选模 `adaptive_guard` 修复 `C2_wide`，但损 `delay`（`+0.01007`）；`lineage_policy` 依赖元数据真实性 |
| **Teapot Dome 实施前方案** | —（方案阶段，未下载/运行） | `TEAPOT_DOME_LAND_Q_RTM_EXPERIMENT_PLAN_20261210_ZH.md` | 未运行（`protocol_audit PASS`） | 仅文档校验 | 规划 3D 陆上穿井盲验（独立炮检路径 $\Delta T$ + 留炮线 4 折开关 + A/B/C/D 对照 + 固定配准符号检验） |
| **已止损/暂缓支线** | `fk_diff_qcomp_gate0_20261202`<br>`rnpe_bayesq_v3_closure_20261208`<br>`volve_avo_p0_redesign_20261202` | `FK_DIFF_QCOMP_GATE0_20261202_ZH.md`<br>`RNPE_BAYESQ_V3_CLOSURE_20261208_ZH.md`<br>`VOLVE_AVO_P0_REDESIGN_20261202_ZH.md` | `0/6` / `1/8` / `0/8 PASS` | 均已冻结并审计 `AUDIT=0` | 分别排除扩散先验（`log det` 劫持）、神经 RNPE（不及经典 Student-t）与暂缓 Volve AVO |

---

## 2. 对 P4.4 / P4.5 的独立代码审稿与量化核查记录（2026-12-14）

在将分支 `research/p4-attenuation-20261212` 合入 `main` 前，已完成 P4.4（21/21 文件）与 P4.5（41/41 文件）的独立纯标准库复算审计（`trials.json.gz` → `summary.json` → CSV → MATLAB 残差 → `RESULTS_ZH.md` 正文表格全部 **0 误差**）。同时，逐行源码审查识别出以下 **5 项关键审稿发现**，供后续多 Agent 评审重点关注：

1. **物理模型与 `UQ-RTM` 主线断层**：P4.4/P4.5 为 49 频点（10–34 Hz, `df=0.5 Hz`）零维复谱乘积模型，无波动方程/倾角/RTM 几何；融合后的不确定度 `eta_se` 仅作二值阈值门控，未进入幅相贝叶斯收缩算子（`scripts/model.py:L280-L295`）。
2. **外证精度假设过强，`source_policy` 相对 `anchor_only` 边际收益极小**：模拟器直接以训练块真实逆 Q 均值加 `σ = 0.0006–0.0008 s⁻¹`（在 `Q=120` 时相对误差仅约 7%–10% 且严格无偏，并天然免疫 `mismatch`/`confounded` 路径失配）生成外证（`scripts/model.py:L88-L91`）。核查全量 JSON 可见：
   - 在 `independent_anchor` / `one_positive` / `partial_negative` 下，`source_policy - anchor_only` 仅 `-0.00040 ~ -0.00244`；
   - 在 `shared_positive` / `shared_negative` 全部 5 个主要体制上，**`anchor_only` 反而全面小幅优于 `source_policy`**（`sp - ao = +0.00001 ~ +0.00057`，`zero__shared_positive` 误开 `0` vs `8`）；
   - `source_policy` 仅在锚点 30% 随机缺失且方差翻倍的 `missing_precision` 场景拉开明显差距（`-0.00611 ~ -0.01918`）；
   - `H2_no_anchor` 的 100% 拒算本质上是确定性元数据查表（同组去重后 `count=1<2` 或 `groups=0` 过滤），一旦元数据误标（`hidden_shared` / `bad_anchor`）即溃败（`zero` 误开 `98.7% / 99.8%`）；此外当 `anchor=True` 时，`enough & valid & (anchor | agreement)`（`model.py:L277`）短路了主渠道间的两两 `3σ` 一致性核查。
3. **P4.5 相位选模的三重代价**：
   - **共线性跷跷板**：10–34 Hz 内 `0.5K(f)` 与 `2πf` 相关系数 `0.9841`；`delay` 中 1,000/1,000 选 3 参数后平均 `SE = 0.00896 > guard_max_se (0.008)`，致 **`628/1,000`** 样本直接被 SE 上限拦死（较 P4.4 新检查多关 299 个全部源于 SE 超限），`narrow`（14–34 Hz）与 `high_noise` 下仅开 `5/240` 与 `17/240`。
   - **临界时移后选择推断覆盖率塌陷**：`phase_diagnostics.csv` 显示 `tm1/tp1`（±1 ms）仅 `180/240`（75%）选时移，名义 90% 零差覆盖率跌至 **`0.729 / 0.758`**（全模型为 `0.921 / 0.900`）。
   - **幅度失配向线性时移混叠**：因 `v2` 选模强行将频散固定于 `amplitude_loo`（`model.py:L161-L171`），在真实零时移的 `mismatch` 与 `confounded` 上出现 **`196/1,000`（19.6%）误选时移模型**（其中 132 / 134 个随后被 SE 上限被动关停）。
4. **补偿算子 SNR 权重错用训练块功率，导致 `wide` 上主法反超 `oracle`**：P4.5 `wide` 上 `adaptive_guard` 平均 L2 为 `0.49023`（`tail10=+0.13163`），反而低于使用留出块真值 `holdout_eta` 的 `oracle`（`0.49038`, `tail10=+0.18646`, 恶化 `101/1,000`）。根因是 `1 - floor / smooth` 误用 8 个训练块平均功率 `smooth` 而非留出块自身功率（`model.py:L293-L294`），导致极端强衰减留出块中 `oracle` 将噪底放大高达 `10×`。
5. **审计脚本覆盖盲区**：P4.4 与 P4.5 的 `audit_report_integrity.py` 均未自动解析核对 `RESULTS_ZH.md` 的正文与 Markdown 表格数值（已于本次人工补核确认 0 误差，但自动化脚本仍需补齐该环节）。

---

## 3. 总体研究成熟度评估（面向 *Geophysics* / *GJI* 审稿标尺）

| 评估维度 | 当前水准 | 客观事实依据 |
|---|---|---|
| **科研规范与可复现工程** | 高（≈ 90%–95%） | 预登记哈希锁、严格防泄漏隔离、全量零省略制表、跨语言 MATLAB/Python 浮点核对、直面失败与红队勘误闭环 |
| **理论边界与失败机理** | 扎实（≈ 85%） | 清晰界定软帽 vs 贝叶斯边际、证伪 `σ̂_Q` / 扩散 / 神经 1D 前端、严格证明共同幅相不可辨识下界与频散-时移共线性边界 |
| **跨工区实测与投稿闭环** | 中后期（≈ 65%–70%） | 已具 3 盆地 4 采集集（Volve OBC + Viking 拖缆 + Utah 陆地）+ 12 井/VSP；但尚缺“合格静校正 + 直接穿井 + 固定配准正向闭环”实测工区，且机制线（P4.4/P4.5）与实测 RTM 线尚待收束统一 |

---

## 4. 下一步详细执行方案（三阶段 + 硬止损闸门）

**核心战略约束**：停止在 49 频点零维合成器上继续裂变 P4.6/P4.7；不重启已止损的扩散/神经/AVO 支线；全部算力与人力聚焦于以下三阶段。

### Stage 1：低算力收口补漏与 Teapot Dome 数据可行性闸门（2–4 天）
1. **任务 1.1（最高优先级）— Teapot Dome 数据清点与 Gate TD-0 硬止损**：
   - 按 `reports/TEAPOT_DOME_LAND_Q_RTM_EXPERIMENT_PLAN_20261210_ZH.md` 第 3 节清点 RMOTC/Madagascar 原始炮集、几何、穿井 `DT+RHOB`、checkshot/VSP 与静校正资料，产出 `input_manifest.csv`、`geometry_qc.json`、`well_eligibility.csv`。
   - **GO 条件**：原始几何可无歧义复原 + 合格穿井满足 `≥2` 校准井与 `≥6` 独立盲块 + 基线 A 在校准井达到可用相关底线（建议 `r_A ≥ 0.40`）。
   - **NO-GO 止损**：若不满足（或全区 3D RTM 算力超出预算），立即降级为 2D/窄条带探索案例或直接转入 Stage 3（Plan B）成稿，绝不在脏数据泥潭里耗费数周。
2. **任务 1.2 — P4.5 轻量补遗与封存（1 天）**：
   - 修正 `oracle` 与补偿算子的留出块自身 SNR 权重；
   - 补做现实外证精度敏感性扫描（`σ = 0.0015 / 0.0025 / 0.0040 s⁻¹`，对应 18%–50% 相对误差 + 反射率色偏）；
   - 将 `RESULTS_ZH.md` 表格解析校验加入 `audit_report_integrity.py`，并补齐 `tm1/tp1` 覆盖率与 `mismatch` 误选时移说明；完成后封存 49 频点线。
3. **任务 1.3 — 零 LU 复核两项实测遗留诊断（0.5–1 天）**：
   - 复用 Volve `4–45 Hz` 缓存定位 `25–42 Hz` 约 `40 m` 残余时深错配根因（速度平滑 vs 子波相位 vs 反 Q 频散 `f_ref`）；
   - 复用 Utah FORGE 缓存测试 `SoftDSA_Bent_v2` `inc_max_deg`（`85° → 50°`）以验证 `P4_G6` 陆地低速表层 Snell 聚束假说。

### Stage 2：Teapot Dome 陆上穿井预登记验证（条件触发：仅当 Gate TD-0 通过；1–2 周）
1. **两级推进**：先跑穿过 ≥2 口校准井的 2D/窄条带 Pilot（实测静校正效果、基线 A 井震相关与每炮资源开销），通过后再放量至盲区。
2. **前置物理诊断护栏**：在独立炮检路径回归模型中强制加入（a）走时 $T_i$ 与入射角共线性诊断（防 AVO 变色混叠衰减）；（b）跨层有效 Q 代表性校验（校准井核验目标窗路径斜率能否外推至参考层-目标层区间）。
3. **公平四组对照（A/B/C/D + `D_no_coh` + 等增益对照）与双赢验收**：若 D 通过相对 A/B/C 的固定配准符号检验与 `<λ_z/8` 层位非劣 → 达成强穿井闭环（Plan A）；若未全面超 B 但通过预测开关正确关闭不可辨识盲块并显著压低 C 的最差区误补偿 → 补齐“关闭分支前瞻实测证据”。

### Stage 3：主刊论文收束与公开复现包交付（1–2 周）
- **统一论文主轴**（Plan A 含 Teapot Dome 穿井；Plan B 以现有 3 盆地 + 4-SLS + 可辨识性定理成稿）：
  *Identifiability-Gated Q-Compensated Acoustic RTM: Theoretical Ambiguity Bounds, Stabilization Trade-offs, and Multi-Basin Field Validation*
- **主张红线**：严格坚持 P3 大修确立的克制口径——以“可辨识性条件、门控开关与跨海陆适用边界”为核心贡献，诚实披露 `s20` 占主边际、`σ̂_Q` 负面结果、实测固定配准井震限制与已止损支线。

---

## 5. 多 Agent 审核建议切入路径

外部或协作 Agent 审核本仓库 `main` 分支时，建议按以下顺序抽检（零遗漏、防误读）：
1. **先读全局定位**：本文件（`reports/RESEARCH_STAGE_SUMMARY_AND_AUDIT_INDEX_20261214_ZH.md`）+ `reports/UQ_RTM_P3_REV_REBUTTAL_20261209_ZH.md`（理解主张收敛的科学依据）；
2. **核查核心实测与合成裁决**：依次对照 `uq_rtm_p2_geophysics_20261207/results/p2_geophysics_verdict.json`、`uq_rtm_p3_field_20261209/results/p3_field_verdict.json`、`uq_rtm_p3_rev_20261209/results/rev_audit_summary.json`、`uq_rtm_p4_land_20261209/results/p4_land_verdict.json`；
3. **核查最新机制代码与边界**：审阅 `uq_rtm_p4_4_identifiability_20261212/scripts/experiment.py` 与 `uq_rtm_p4_5_phase_calibration_20261212/scripts/model.py`，结合第 2 节 5 项独立红队发现评估外推边界；
4. **审阅下一步方案可行性**：重点审查 `reports/TEAPOT_DOME_LAND_Q_RTM_EXPERIMENT_PLAN_20261210_ZH.md` 与本文件第 4 节的 Gate TD-0 硬止损条件是否合理。
