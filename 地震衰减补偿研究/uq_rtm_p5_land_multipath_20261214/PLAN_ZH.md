# UQ-RTM P5 Gate-0 预登记执行方案（冻结版 `PLAN_ZH.md`）

> **状态**：**运行前冻结版（FROZEN BEFORE CONFIRMATION RUNS）**  
> **实验目录**：`uq_rtm_p5_land_multipath_20261214/`  
> **设计来源**：[`P5_LAND_MULTIPATH_IDENTIFIABILITY_DESIGN_20261214_ZH.md`](file:///c:/Users/qq175/Downloads/研究/P5_LAND_MULTIPATH_IDENTIFIABILITY_DESIGN_20261214_ZH.md) (v1.1) 与 Day-0 WP0-2 准入报告 [`WP02_LAND_ADMISSION_AUDIT_20261215_ZH.md`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/WP02_LAND_ADMISSION_AUDIT_20261215_ZH.md)  
> **隔离与只读承诺**：对全部历史目录（`uq_rtm_p0..p4_5*` 与 `D:\tmp_uqrtm_p4_land_20261209`）保持 **100% 只读零改动**。本阶段（Gate-0）严格**零 Helmholtz LU 求解**。

---

## 1. 确认随机种子与样本规模（冻结前未触碰）

- 开发调试种子：`dev_seed = 202612150`（仅用于冻结前代码/单测检错，`N = 120`）。
- 正式确认种子（冻结前未运行）：
  - `confirm_seed = 202612151`（主合成与陆地新体制，每体制 `N = 1,000` 配对样本）。
  - `stress_seed = 202612152`（13 项原 P4.5 压力条件，每条件 `N = 240` 配对样本）。
- 浮点判定容差：`FLOAT_TOL = 1e-12`（机械裁决脚本禁用字面量 `== 0.0`）。

---

## 2. 四项工作包与冻结代码映射

1. **WP0-2（已完成，Day-0 最前置准入）**：经 6 个公开陆地工区量化零 AGC + 穿井波形 VSP 审计，准入 **`USGS Data Series 32` (`doi:10.3133/ds32`, Public Domain)**，原始压缩包 `SHA-256 = 13398377424aca6f279917557b90179edc187bd9748212954740a3d64a463128`。
2. **WP0-1（理论新定理 + 多路径合成确认）**：
   - 脚本：[`scripts/mp_core.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/mp_core.py)、[`scripts/wp01_multipath_theory_and_synth.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/wp01_multipath_theory_and_synth.py)。
   - 核心方法：对称 3 路径闭合交叉谱 `[(0,1), (0,2), (2,1)]`（经 6 种路径置换零差验证，绝不硬编码 `[0, τ, 0]`）嵌套层级模型 $\mathcal{M}_0 \subset \{\mathcal{M}_{\text{loc},0}, \mathcal{M}_{\text{loc},1}, \mathcal{M}_{\text{loc},2}\} \subset \mathcal{M}_{\text{full}}$，叠加跨偏移距二次动校 $c_2 h^2$ 子空间求解器 `mp_offset_nmo_kernel` 与陆地来源谱系策略 `lineage_policy_land`（含 `anchor_collocated` 空间重合核验）。
   - 覆盖全部 P4.5 原 7 体制 × 10 种外部来源条件 × 13 项压力条件 + 新增 7 项防作弊与陆地体制（`delay_rand_path`, `land_statics`, `land_offset_nmo`, `land_shallow_deep`, `land_prop_vel`, `land_unstruct_delay`, `land_shared_bias`）。
3. **WP0-3A（`Utah FORGE L301/L302` 零-LU 陆地射线修复与缓存核验）**：
   - 脚本：[`scripts/build_dsa_bent_land.m`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/build_dsa_bent_land.m)、[`scripts/wp03_utah_land_rays_and_cache.m`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/wp03_utah_land_rays_and_cache.m)。
   - 射线修复：主推 `land_inc50`（地下入射角封顶 `inc_max_deg = 50°` + 逐列真地形分数步长 RK2 停止面 `z_surf(x)`），并做单因素阶梯消融（`sb2_orig_p4 → land_inc85_topo → land_inc50_flat → land_inc50` 及 `55°/45°/snell_cap`）。
   - 缓存核验：显式标注为**事后缺陷修复核验**的 `L302` 无截断门控（消除 `Q=600` 钳位 `1.075×` 残留归零至 `1.000×`）、`L301` 非穿井回退与机会损失单列，以及严格 `indep` 口径下的**非阻断** `EBv2` 二阶空间收缩消融（`α ∈ {0, 0.25, 0.50, 0.75, 1.0}`）。
4. **WP0-3B（`USGS DS-32` 真实陆地穿井 VSP 闭环 + `Utah FORGE D.bin` 炮集诊断）**：
   - 脚本：[`scripts/wp03_usgs_ds32_vsp_and_surface.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/wp03_usgs_ds32_vsp_and_surface.py)。
   - 在 `AREA_3 Bell Creek`（偏距 `0 m`）上按 EBCDIC 明文记载的 11 处换源/加水钟深度做恒源分段固定效应 VSP $Q$ 校准，审计 `ch3` 监听道蓝漂与 `ch4` 地表参考道；在零 AGC 原始地面资料 `SUMXCOR.SGY` 上执行多窗多偏移距衰减提取与真实来源谱系融合，并与 `FINALSTK.SGY`（500 ms AGC + 反褶积负对照）及非穿井对照对比；同步分析 `Utah FORGE L301/L302` 原始 `D.bin` 多偏移距邻道相干。

---

## 3. 冻结硬性门控判据（`P5_G0_0` – `P5_G0_5`，运行后严禁修改）

| 门控 | 硬性通过判据（与 `config.json` 机械绑定） |
|---|---|
| **`P5_G0_0`** | `PRE_RUN_HASHES.txt` 100% 匹配；历史 `P0–P4.5` 只读哈希 0 篡改；Python 6/6 + MATLAB 4/4 单测全过（含 `L302` 真地形停止高程误差 `≤ 1e-9 m`）；全部 JSON 零 `NaN/Inf`；自动化审计 `AUDIT_ERRORS = 0`。 |
| **`P5_G0_1`** | 解析检验：边界 A、A'、B 误差 `≤ 1e-14`，Minimax 下界 `≥ 0.18766`，无锚拒算 `100%`；加噪蒙特卡洛：`land_prop_vel`、`land_unstruct_delay`、无锚 `land_shared_bias` 对 `R0` 95% CI 上界均 `≤ +0.005`，且无锚 `land_shared_bias` 拒算率 `100%`。 |
| **`P5_G0_2`** | ① `delay` 与 `delay_rand_path` 对冻结 `P4.5` 的 95% CI 上界 `< -0.005`；② `wide`、`alias` 与 `H1–H4` 来源条件对 `P4.5` 上界 `≤ +0.005` 且最差 10% 尾部 $\Delta R_0$ 相对 `P4.5` 恶化 `≤ +0.005`（且 `H1–H4` 自身全过）；③ `zero` 误开主表 `≤ 0.5%`、共享正偏+锚点 `≤ 2%`；④ `weak/mismatch/confounded/land_shallow_deep/narrow(14–34 Hz)/land_statics/land_offset_nmo` 对 `R0` 95% CI 上界 `≤ +0.005`，且 `land_statics` 与 `land_offset_nmo` 对 `R0` 上界 `< 0`（不把窄带高开启率/高增益设为门槛）。 |
| **`P5_G0_3`** | `land_inc50` 在 `L301` 满足 `ovb_clip ≤ 1e-4`、`res_clip == 0`、`|tanc - sstr| ≤ 0.30 ms`、`n_eff / n_eff(sc18) ≥ 0.85`；在 `L302` 满足盖层 `>50°` 权重占比相对原 `sb2` 降幅 `≥ 50%`、`res_clip == 0` 且地形停止误差 `≤ 1e-9 m`。 |
| **`P5_G0_4`** | **事后修复核验**：`L302` 无截断门控严格归零 `|G_HF - 1.0| ≤ 1e-12`；`L301` 无穿井锚点分支回退 `1.000000×` 并显式记录机会损失。`EBv2` 收缩为**非阻断消融**（若 `L301 indep HF` 退化 `> 0.005` 或无稳定收益则自动剥离）。 |
| **`P5_G0_5`** | `USGS DS-32` 归档 SHA-256 核验通过、`AREA_3` 原始地面零 AGC `RMS` 斜率 `≤ -0.5 dB/s`、穿井偏距 `≤ 250 m`、频带重叠 `≥ 15 Hz`、恒源分段 VSP $Q$ 有限且正值。 |

---

## 4. 失败止损规则与归档要求

- 任意一项硬门控为 `FAIL` 即自动锁定 Stage 1，严禁事后微调阈值或修改冻结脚本，须在报告第 0 节最先明示失败项与根因。
- 全部报告须经 [`scripts/render_and_audit_p5_gate0.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/render_and_audit_p5_gate0.py) 直接从原始 JSON 零省略渲染、`AUDIT_ERRORS = 0` 通过，并同步归档至 `https://github.com/q1754399106-sudo/work.git` (`main` 分支 `reports/` 目录)。
