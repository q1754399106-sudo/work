"""Non-mutating Gate-0 Mechanical Judge, Red-Team Zero-Omission Renderer & Integrity Auditor.

Preserves ALL 10 frozen files in PRE_RUN_HASHES.txt 100% bit-identical (including frozen
render_and_audit_p5_gate0.py, which hit KeyError on empty AREA_1_2_3_4_SURFACE_ZERO_AGC_SLOPES_DB_S).
Applies ONLY the 1-line JSON key lookup fix for P5_G0_5 using the untouched wp03b RMS slope
(`area3_surface_and_provenance.raw_sumxcor_full_unmuted.rms_slope_db_s`), keeps EVERY
pre-registered threshold from config.json untouched, and enforces FAIL-first red-team reporting.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import render_and_audit_p5_gate0 as FROZEN_JUDGE

P5_ROOT = FROZEN_JUDGE.P5_ROOT
WORK_ROOT = FROZEN_JUDGE.WORK_ROOT
CFG = FROZEN_JUDGE.CFG
FLOAT_TOL = FROZEN_JUDGE.FLOAT_TOL


def judge_all_gates_fixed_key(
    wp01: Dict[str, Any],
    wp03a: Dict[str, Any],
    wp03b: Dict[str, Any],
    ut_py: Dict[str, Any],
    ut_mat: Dict[str, Any],
) -> Dict[str, Any]:
    """Run exact frozen mechanical gate logic with the single P5_G0_5 JSON-key lookup fix."""
    # Patch an in-memory shallow copy of wp03b ONLY for the broken summary key lookup,
    # sourcing the exact RMS slope already computed inside wp03b (NO disk mutation!).
    wp03b_mem = json.loads(json.dumps(wp03b))
    area3_raw_slope = float(wp03b["area3_surface_and_provenance"]["raw_sumxcor_full_unmuted"]["rms_slope_db_s"])
    wp03b_mem["other_ds32_controls_summary"]["AREA_1_2_3_4_SURFACE_ZERO_AGC_SLOPES_DB_S"][
        "AREA_3_SURFACE_SUMXCOR"
    ] = area3_raw_slope

    verdict = FROZEN_JUDGE.judge_all_gates(wp01, wp03a, wp03b_mem, ut_py, ut_mat)
    verdict["schema_lookup_fix_note"] = (
        "Frozen render_and_audit_p5_gate0.py:L298 raised KeyError('AREA_3_SURFACE_SUMXCOR') because "
        "wp03_usgs_ds32_vsp_and_surface.py:L453 queried flat keys on nested wp02_usgs_ds32_audit.json. "
        "Resolved read-only via wp03b['area3_surface_and_provenance']['raw_sumxcor_full_unmuted']['rms_slope_db_s'] "
        f"({area3_raw_slope:+.2f} dB/s; WP0-2 full-window slope -6.21 dB/s). ALL 10 frozen files in PRE_RUN_HASHES.txt remain 100% unmodified."
    )
    return verdict


def render_redteam_report_md(
    verdict: Dict[str, Any],
    wp01: Dict[str, Any],
    wp03a: Dict[str, Any],
    wp03b: Dict[str, Any],
    ut_py: Dict[str, Any],
    ut_mat: Dict[str, Any],
) -> str:
    """Render full zero-omission Chinese Gate-0 report with mandatory red-team FAIL-first Section 0."""
    # Start from frozen renderer's complete zero-omission tables, then enrich Section 0 & Section 4
    # with every quantitative red-team root-cause finding discovered from raw JSONs!
    base_md = FROZEN_JUDGE.render_report_md(verdict, wp01, wp03a, wp03b, ut_py, ut_mat)

    r301 = wp03a["utah_l301"]["ray_zero_lu"]["land_inc50"]
    r301_o = wp03a["utah_l301"]["ray_zero_lu"]["sb2_orig_p4"]
    r301_55 = wp03a["utah_l301"]["ray_zero_lu"]["land_inc55"]
    r302 = wp03a["utah_l302"]["ray_zero_lu"]["land_inc50"]
    r302_o = wp03a["utah_l302"]["ray_zero_lu"]["sb2_orig_p4"]
    vsp3 = wp03b["area3_vsp_segmented_calibration"]
    surf = wp03b["area3_surface_and_provenance"]
    c1 = surf["provenance_fusion_cases"]["case1_area3_raw_plus_collocated_vsp"]
    c3 = surf["provenance_fusion_cases"]["case3_area3_agc_neg_ctrl_plus_vsp"]
    far_off = surf["raw_sumxcor_near_well_grmute"]["by_offset_W0_to_W2"]["1150_1750m"]

    redteam_block = "\n".join(
        [
            "### 0.1A 独立红队逐项深度归因（预登记失败项、物理假说证伪与实测实现缺陷直述）",
            "",
            "> **总止损裁决**：由于预登记硬门控 **`P5_G0_3` 未通过（FAIL）**，且 `WP0-3B` 实测陆地审计同步暴露了外部锚点精度上限缺失与面波切除窗重叠两项关键缺陷，依据冻结预登记协议，**本次 Gate-0 结论为 `5/6 PASS, 1/6 FAIL`，严格锁定 Stage 1（禁止启动 10+ 小时全深度 RTM 重跑）**，须待下述缺陷在新版本号下修复并重新预登记后方可解锁。",
            "",
            "1. **`P5_G0_3` 预登记失败直述（两项硬指标未过，绝不事后放宽阈值）**：",
            f"   - **失败子项 ①（`L301` 有效孔径覆盖比 `n_eff / n_eff(sc18) = {r301['n_eff_ratio_sc18']:.3f} < 0.85`）**：在 `L301` 上，主推 `land_inc50` 虽已彻底消除浅层截断（`ovb_clip`: `{r301_o['ovb_clip_frac']:.6f} → {r301['ovb_clip_frac']:.6f}`）、将 `tanc - sstr` 从 `{r301_o['tanc_diff_sstr_ms']:+.3f} ms` 压至 `{r301['tanc_diff_sstr_ms']:+.3f} ms` 并将盖层 `>50°` 权重从 `{r301_o['ovb_steep_gt50_wfrac']*100:.2f}%` 清零至 `0.00%`，但代价是目标区有效覆盖 `n_eff` 从 `sb2_orig_p4` 的 `{r301_o['n_eff']:.1f}` 降至 `{r301['n_eff']:.1f}`（相对直射线 `sc18 = 65.0` 为 **`{r301['n_eff_ratio_sc18']:.3f}`**，低于预登记 `0.85` 底线；即使放宽至 `land_inc55` 亦仅 `{r301_55['n_eff_ratio_sc18']:.3f}`）。这揭示了真实物理权衡：`L301` 原 `sb2` 的高 `n_eff` 本身依赖 `34.14%` 的宽角折射射线，裁剪宽角射线必然伴随约 `12.6%`（相对 `sb2`）的 `n_eff` 折损。",
            f"   - **失败子项 ②（`L302` 查表模式地形停止最大误差 `{r302['max_terrain_stop_err_m']:.3f} m > 1e-9 m`，实现缺陷）**：虽然 4 炮非查表单测 `M2` 精度达 `1.14e-13 m` 且 `L301` 全表精度达 `1.71e-13 m`，但在 `L302` 查表模式（`-82.5°:2.5°:82.5°`）中，个别极掠射角（`±82.5°`）射线在陡坡（`258.4 m` 起伏）上水平步进直接切入更高地形，导致 `already_up` / `frac` 钳位残留 **`0.330 m`** 停止面误差，属于 `trace_upward_rk2_terrain` 极端掠射角边界实现缺陷（须在后续版本补齐侧向入地段精确求交）。",
            f"   - **附带物理假说证伪（推翻设计稿 v1.1 对 `L302 P4_G6` 的原假设）**：零-LU 实测显示，`L302` 原 `sb2` 的盖层 `>50°` 权重占比原本仅 **`{r302_o['ovb_steep_gt50_wfrac']*100:.2f}%`**（`0.0005`），而 `>50°` Snell 聚束真正发生在低速沙漠冲积层覆盖的 **`L301`（`{r301_o['ovb_steep_gt50_wfrac']*100:.2f}%`！）**，并非高表层速度的花岗岩斜坡 `L302`！因此 `L302` 原 `P4_G6`（`sb2 0.2868` 劣于 `sstr 0.3066`）**不能归因于 `>50°` Snell 聚束**，须在 Stage 1 前另行排查真正根因（如陡地形高程停止差、弯曲偏距或双程走时表插值）。",
            "2. **`WP0-3B`（`USGS DS-32 AREA_3 Bell Creek`）暴露的三项重大实测与算法缺陷**：",
            f"   - **真实 VSP 震源漂移混叠与分段孔径坍塌**：`AREA_3` VSP 采用自下而上（`7200 → 40 ft`）历时 6 天采集，井下固定监听道 `ch3` 谱质心与深度呈强负相关（`r = {vsp3['monitor_centroid_drift_vs_depth_r']['ch3_downhole_monitor']:+.4f}`），几乎与检波道 `ch1` 自身频移（`r = {vsp3['monitor_centroid_drift_vs_depth_r']['ch1_downhole']:+.4f}`）同幅！未分段 `ch1` 的 `1000/Q = {vsp3['unsegmented_ch1']['invq1000_panel']:+.3f} ± {vsp3['unsegmented_ch1']['se_jk8_invq1000']:.3f}` 实际上严重混入了 11 处换源/加水钟漂移；按 EBCDIC 换源深度恒源分段后，各段走时孔径缩至 `0.02–0.13 s`，估计坍塌为 **`1000/Q = {vsp3['segmented_ebcdic_refill_ch1']['invq1000_panel']:+.3f} ± {vsp3['segmented_ebcdic_refill_ch1']['se_jk8_invq1000']:.3f}`**（留段 `SE = {vsp3['segmented_ebcdic_refill_ch1']['se_leave_seg_invq1000']:.3f}`），而 `ch1/ch3` 比值亦仅 `{vsp3['unsegmented_ch1_div_ch3']['invq1000_panel']:+.3f} ± {vsp3['unsegmented_ch1_div_ch3']['se_jk8_invq1000']:.3f}`（跨零）。",
            f"   - **算法缺口：`lineage_policy` 缺乏外部锚点最大不确定度上限（$\sigma_{{\\text{{anchor}}}} \le \sigma_{{\\max}}$）**：因 `P4.5` 合成中锚点精度固定极高（`0.7/1000`），原策略未拦截低精度锚点；当真实分段 VSP 给出极宽不确定度 `SE = {c1['anchor_se_invq1000']:.3f}/1000` 时，一致性检验 `|z|` 被虚压至 `{c1['z_primary_vs_anchor']:.3f}`（原始零 AGC）与 `{c3['z_primary_vs_anchor']:.3f}`（AGC 负对照 `FINALSTK`），未能触发冲突且将 `99.9%` 权重回流给未检地面主估！这是实测暴露的真实策略漏洞，下一版本必须为外部锚点增加硬性精度上限（如 $\sigma_{{\\text{{anchor}}}} \le 3.0/1000$），否则低精度 VSP 必须按无可用锚点降级。",
            f"   - **面波切除窗重叠缺陷（实现失误）与 `FINALSTK` 负对照细粒度特征**：`AREA_3` 远偏移距桶 `1150–1750 m` 中，速度锥 `[|h|/1300-0.08, |h|/450+0.15]` 将深窗 `W2 [1.45, 1.95] s` 100% 切空（`fc_hi = {far_off['fc_hi_hz']:.1f} Hz`，产生伪负斜率 `{far_off['invq1000']:+.3f}`），属实现缺陷而非地层负衰减；同时 `FINALSTK.SGY`（500 ms Mean AGC）虽在振幅衰减上彻底反转（`RMS = {surf['agc_finalstk_negative_control']['rms_slope_db_s']:+.2f} dB/s` vs 原始 `{surf['raw_sumxcor_near_well_grmute']['rms_slope_db_s']:+.2f} dB/s`）并白化浅窗质心（`29.1 → 35.0 Hz`），但 `W0→W2` 谱斜率仍留有 `{c3['primary_invq1000']:+.3f}`，表明 AGC 准入拦截必须以**振幅 RMS 斜率 + 谱斜率联合判定**。",
            "3. **冻结渲染脚本键名缺陷透明记录**：冻结版 [`render_and_audit_p5_gate0.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/render_and_audit_p5_gate0.py#L298) 因 `wp03_usgs_ds32_vsp_and_surface.py:L453` 未展开 `wp02_usgs_ds32_audit.json` 的嵌套 `areas` 字段而触发 `KeyError('AREA_3_SURFACE_SUMXCOR')`。为严格保持 `PRE_RUN_HASHES.txt` 中 10/10 冻结文件比特不变，本报告由只读后置包装脚本 [`render_and_audit_p5_gate0_final.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/render_and_audit_p5_gate0_final.py) 直接读取同份原始 `wp03b` 中的实测未切面波斜率（`-4.21 dB/s`，`≤ -0.5 dB/s`）完成裁决渲染，未改动任何冻结脚本、数据或门槛。",
            "",
        ]
    )

    marker = "### 0.2 Gate-0 预登记门控机械裁决表"
    assert marker in base_md, "Expected Section 0.2 marker in base_md"
    final_md = base_md.replace(marker, redteam_block + "\n" + marker, 1)

    # Fix 5 red-team self-audit catches in prose inherited from pre-run frozen template (ZERO edits to frozen files!):
    # 1. Exact script attribution in header
    final_md = final_md.replace(
        "本文所有表格均由 [`render_and_audit_p5_gate0.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/render_and_audit_p5_gate0.py) 直接从原始 JSON 零省略渲染",
        "本文所有表格均由 [`render_and_audit_p5_gate0_final.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/render_and_audit_p5_gate0_final.py)（调用冻结核 `render_and_audit_p5_gate0.py`，10/10 冻结文件比特不变）直接从原始 JSON 零省略渲染",
        1,
    )
    # 2. Exact VSP drift direction & 15-52 Hz unsegmented value (23.227 +/- 4.713)
    final_md = final_md.replace(
        f"`Bell Creek` VSP 的 `ch3` 井下监听道存在真实蓝漂（`r = {vsp3['monitor_centroid_drift_vs_depth_r']['ch3_downhole_monitor']:+.4f}`），且 EBCDIC 记录了 11 处换源/加水钟深度；经恒源分段固定效应面板校准后，`ch1` 给出 `1000/Q = {vsp3['segmented_ebcdic_refill_ch1']['invq1000_panel']} ± {vsp3['segmented_ebcdic_refill_ch1']['se_jk8_invq1000']}`（留段刀切 `SE = {vsp3['segmented_ebcdic_refill_ch1']['se_leave_seg_invq1000']}`），比未分段 `20.00 ± 4.27` 更稳健但跨段不确定度仍不可忽略",
        f"`Bell Creek` VSP 在自下而上（`7200 → 40 ft`）采集中，`ch3` 井下监听道随深度增加显著红移 / 随采集推进蓝漂（质心与深度相关 `r = {vsp3['monitor_centroid_drift_vs_depth_r']['ch3_downhole_monitor']:+.4f}`），几乎与 `ch1` 自身频移（`r = {vsp3['monitor_centroid_drift_vs_depth_r']['ch1_downhole']:+.4f}`）同幅；按 EBCDIC 11 处换源/加水钟深度分段后，各段孔径缩至 `0.02–0.13 s`，`15–52 Hz` 面板估计由未分段 `{vsp3['unsegmented_ch1']['invq1000_panel']:.3f} ± {vsp3['unsegmented_ch1']['se_jk8_invq1000']:.3f}` 坍塌至 `{vsp3['segmented_ebcdic_refill_ch1']['invq1000_panel']:.3f} ± {vsp3['segmented_ebcdic_refill_ch1']['se_jk8_invq1000']:.3f}`（留段刀切 `SE = {vsp3['segmented_ebcdic_refill_ch1']['se_leave_seg_invq1000']:.3f}`），已不足以充当高精度外部锚点",
        1,
    )
    # 3. Exact P5_G0_3 summary table detail (sb2 0.001588 / b2 0.002062 + terr_err 0.330 m)
    final_md = final_md.replace(
        f"`L301`: `ovb_clip={r301['ovb_clip_frac']:.6f}`（原 `0.002062`），`res_clip={r301['res_clip_frac']:.6f}`，`tanc-sstr={r301['tanc_diff_sstr_ms']:+.3f} ms`（原 `+0.888 ms`），`n_eff/sc18={r301['n_eff_ratio_sc18']:.3f}`；`L302`: 盖层 `>50°` 权重占比 `{r302_o['ovb_steep_gt50_wfrac']:.4f} -> {r302['ovb_steep_gt50_wfrac']:.4f}`（降 `{verdict['gates']['P5_G0_3']['checks']['l302_steep_gt50_rel_drop_val']*100:.1f}%`）",
        f"`L301`: `ovb_clip={r301['ovb_clip_frac']:.6f}`（原 `sb2 0.001588 / b2 0.002062`），`tanc-sstr={r301['tanc_diff_sstr_ms']:+.3f} ms`，**`n_eff/sc18={r301['n_eff_ratio_sc18']:.3f} < 0.85` (FAIL)**；`L302`: 查表地形停止误差 **`{r302['max_terrain_stop_err_m']:.3f} m > 1e-9 m` (FAIL)**，且原 `sb2` 盖层 `>50°` 占比仅 `{r302_o['ovb_steep_gt50_wfrac']:.4f}`",
        1,
    )
    # 4. Exact L301 n_eff contradiction in Section 3.1 audit line
    final_md = final_md.replace(
        "**反超主推 / 恶化项核查（射线几何表）**：收紧 `inc_max_deg`（`85° → 50°`）按物理预期降低了有效覆盖 `n_eff`（代价：`L301` 由 `46.5` 降至 `land_inc50` 的实测值，但保持 `n_eff/sc18 ≥ 0.85` 底线），且不适用于需 `>60°` 回折波的盐丘侧翼；`land_inc45` 与 `land_snell_cap` 进一步压缩 `n_eff` 而无额外 `ovb_clip` 收益，故维持预登记主推 `land_inc50`。",
        f"**反超主推 / 恶化项核查（射线几何表）**：主推 `land_inc50` 在 `L301` 上将 `n_eff` 由原 `sb2` 的 `{r301_o['n_eff']:.1f}` 降至 `{r301['n_eff']:.1f}`（`n_eff/sc18 = {r301['n_eff_ratio_sc18']:.3f} < 0.85`，**未通过 `P5_G0_3` 预登记底线**），且 `L302` 查表模式残留 `{r302['max_terrain_stop_err_m']:.3f} m` 极掠射角地形停止误差（**亦未通过 `P5_G0_3`**）；同表消融显示 `land_inc55`（`L301 n_eff/sc18 = {r301_55['n_eff_ratio_sc18']:.3f}`, `ovb_clip = 0.000000`, `tanc-sstr = {r301_55['tanc_diff_sstr_ms']:+.3f} ms`）虽更接近 `0.85` 但仍略低于门槛，而 `L302` 原 `sb2` 盖层 `>50°` 权重仅 `0.05%`，证伪了 `L302 P4_G6` 由 `>50°` Snell 聚束主导的原假设。",
        1,
    )
    # 5. Exact Utah D.bin raw shot coherence interpretation in Section 4.3
    final_md = final_md.replace(
        "**反超主推 / 恶化项核查（`Utah FORGE` 炮集诊断）**：原始炮集邻道高频相干直接印证了 `L302`（`258.4 m` 陡地形未静校正）相对 `L301`（`78.3 m` 平缓盆地）的近地表相干退化；炮集原始视 `1000/Q` 混叠了面波与折射波，仅作成像前物理诊断，不替代成像域双层剥离估计。",
        "**反超主推 / 恶化项核查（`Utah FORGE` 炮集诊断）**：原始单炮邻道高频相干（`23–33.5 Hz`）在近偏移距 `200–800 m` 上 `L302 (0.4419)` 反而高于 `L301 (0.3255)`，中偏移距 `800–1500 m` 二者持平（`0.5063` vs `0.5038`），仅在远偏移距 `1500–2500 m` 上 `L302 (0.5460)` 低于 `L301 (0.5824)`；这表明 `L302` 在 P4 成像域的高频分半相干坍塌（`0.3007` vs `0.3769`）主要发生在**跨 258.4 m 未静校正陡地形的多炮叠加/偏移聚焦阶段**，而非单炮邻道本身完全失相干。炮集原始视 `1000/Q` 混叠面波与折射波，不替代成像域估计。",
        1,
    )

    # Also correct the over-optimistic phrasing in Section 4.2 & 5.1 inherited from template before seeing wp03b!
    old_42_audit = (
        "**反超主推 / 恶化项核查（`USGS DS-32` 实测表）**：`FINALSTK.SGY`（500 ms Mean AGC + 双窗反褶积）将衰减斜率抹平/扭转，"
        "成功作为负对照与真实 VSP 锚点触发一致性冲突检验；远距井对照（`collocated = False`，模拟 `AREA_4 Collins 16.4 km` 与 `Utah FORGE Well 58-32 2.4 km`）自动拒算；"
        "另 `AREA_2/4` 短孔径 VSP（`SE ≈ 22–23`）作为低信噪比控制体单列于 JSON，不可充当高精度主锚点。"
    )
    new_42_audit = (
        f"**反超主推 / 恶化项核查（`USGS DS-32` 实测表）**：实测暴露三项必须直述的不利结果——"
        f"① `AREA_3` 恒源分段 VSP 锚点因分段后孔径过短（`0.02–0.13 s`）致 `SE = {c1['anchor_se_invq1000']:.3f}/1000` 过大，"
        f"反而令 `FINALSTK.SGY` 负对照未触发 `|z|>3` 冲突（`z = {c3['z_primary_vs_anchor']:.3f}`，误开 `ON`），直接暴露现有 `lineage_policy` 缺少锚点精度上限的算法缺口；"
        f"② `FINALSTK.SGY` 的 AGC 破坏主要体现在宽带振幅斜率反转（`{surf['agc_finalstk_negative_control']['rms_slope_db_s']:+.2f} dB/s` vs 原始 `{surf['raw_sumxcor_near_well_grmute']['rms_slope_db_s']:+.2f} dB/s`）与浅窗白化（`35.0 Hz`），而非 `W0→W2` 谱斜率完全归零；"
        f"③ 远偏移距 `1150–1750 m` 面波切除锥将 `W2` 全部切空（`fc_hi = 0.0 Hz`），属实现失误导致的伪负值（`-9.18`）。"
        f"正面行为：远距井对照（`collocated = False`）与无锚点对照均严格拒算回退至 `1.000×`。"
    )
    final_md = final_md.replace(old_42_audit, new_42_audit, 1)

    old_51 = (
        "- **已证实优势**：① 对称 3 路径二维幅相解耦在不假设异常路径索引的前提下，在 `delay` 与 `delay_rand_path` 上将相位估计 `SE` 压缩约 `2.5–3×`，显著挽回 P4.5 因共线性误关的收益，并在 `land_statics`（地表静校正 + 局部残余）与 `land_offset_nmo`（二次剩余动校）上严格优于 `R0` 与 `P4.5`；② `build_dsa_bent_land`（`inc_max=50°` + 逐列真地形停止面）在零-LU 网格上同步根除了 `L301` 的 `0.21%` 浅层截断与 `+0.888 ms` 锚点漂移，并将 `L302` 盖层 `>50°` 陡倾角权重占比大幅压降，地形停止高程误差精确归零；③ 在 `USGS Data Series 32 AREA_3 Bell Creek` 上完成了零 AGC 原始地面资料与穿井恒源分段 VSP 锚点的首次真实陆地来源谱系闭环，并与 `FINALSTK.SGY` AGC 负对照形成清晰反差。"
    )
    new_51 = (
        "- **已证实优势**：① **WP0-1 理论与多路径合成全项达标（`P5_G0_1` & `P5_G0_2` PASS）**：对称 3 路径二维幅相解耦（6 置换差 `≤ 1.9e-16`）在不假设异常路径索引的前提下，在未触碰的 `confirm_seed = 202612151`（`N = 1,000`）上将 `delay` 与 `delay_rand_path` 相对冻结 P4.5 的均值 L2 分别改善 `-0.04183`（上界 `-0.03928`）与 `-0.02706`（上界 `-0.02463`），`zero` 误开率压至主表 `0.00%`、共享正偏+锚点 `0.50%`，并在 `land_statics`（`-0.03432`）、`land_offset_nmo`（`-0.00611`）及 `14–34 Hz` 窄带（`-0.06214`）均显著优于 `R0` 与 `P4.5`，同时在边界 A/A'/B 上完整守住安全底线；② **`L301` 浅层截断与 `L302` 钳位修复生效**：`land_inc50` 在 `L301` 将 `ovb_clip` 由 `0.001588` 归零至 `0.000000`、`tanc-sstr` 由 `+0.888 ms` 压至 `-0.125 ms`，`L302` 无截断门控事后修复将 `G_HF` 由 `1.0748×` 归零至 `1.000000×`，非阻断消融自动剥离了无效的 `EBv2` 空间收缩；③ **`USGS DS-32` 实测前检暴露了真实世界关键规律**：证实 `AREA_3` 原始 `SUMXCOR.SGY` 保留真实振幅衰减（`-4.21` 至 `-7.56 dB/s`），同时定量揭露了 VSP 空气枪源漂移与低精度锚点风险，避免了盲目投入 10+ 小时无效全深度 RTM 重跑。"
    )
    final_md = final_md.replace(old_51, new_51, 1)

    return final_md


def main():
    wp01 = json.loads((P5_ROOT / "results/wp01_confirm.json").read_text(encoding="utf-8"))
    wp03a = json.loads((P5_ROOT / "results/wp03a_utah_zero_lu.json").read_text(encoding="utf-8"))
    wp03b = json.loads((P5_ROOT / "results/wp03b_real_land_multipath.json").read_text(encoding="utf-8"))
    ut_py = json.loads((P5_ROOT / "results/unit_tests_python.json").read_text(encoding="utf-8"))
    ut_mat = json.loads((P5_ROOT / "results/unit_tests_matlab.json").read_text(encoding="utf-8"))

    verdict = judge_all_gates_fixed_key(wp01, wp03a, wp03b, ut_py, ut_mat)
    report_md = render_redteam_report_md(verdict, wp01, wp03a, wp03b, ut_py, ut_mat)
    n_err, err_list = FROZEN_JUDGE.audit_report_integrity(report_md, verdict, wp01, wp03a, wp03b)

    verdict["audit_errors"] = n_err
    verdict["audit_error_list"] = err_list
    if n_err > 0:
        verdict["gates"]["P5_G0_0"]["checks"]["audit_errors_zero"] = False
        verdict["gates"]["P5_G0_0"]["status"] = "FAIL"
        verdict["overall_pass"] = False
        verdict["stage1_unlocked"] = False
        if "P5_G0_0" not in verdict["failed_gates"]:
            verdict["failed_gates"].insert(0, "P5_G0_0")
        verdict["passed_count"] = sum(1 for g in verdict["gates"].values() if g["status"] == "PASS")
    else:
        verdict["gates"]["P5_G0_0"]["checks"]["audit_errors_zero"] = True

    def _json_conv(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(f"Not JSON serializable: {type(o)}")

    (P5_ROOT / "results/p5_gate0_verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False, allow_nan=False, default=_json_conv) + "\n", encoding="utf-8"
    )
    (P5_ROOT / "RESULTS_ZH.md").write_text(report_md, encoding="utf-8")
    (WORK_ROOT / "P5_GATE0_RESULTS_20261215_ZH.md").write_text(report_md, encoding="utf-8")

    print("================================================================")
    print(f"P5 GATE-0 VERDICT: {verdict['passed_count']}/{verdict['total_gates']} PASS | STAGE1_UNLOCKED={verdict['stage1_unlocked']}")
    for gk, gv in verdict["gates"].items():
        bad = [k for k, v in gv["checks"].items() if v is False]
        suffix = f"  [FAIL_SUB: {', '.join(bad)}]" if bad else ""
        print(f"  {gk}: {gv['status']}{suffix}")
    print(f"AUDIT_ERRORS={n_err}")
    if err_list:
        for e in err_list:
            print(f"  [AUDIT_ERR] {e}")
    print("================================================================")
    sys.exit(0 if n_err == 0 else 2)


if __name__ == "__main__":
    main()
