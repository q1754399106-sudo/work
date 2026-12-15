"""Read-Only Post-Hoc Red-Team Audit & Final Report Writer for P5 Gate-0 v2.

STRICTLY READ-ONLY on ALL frozen files in `PRE_RUN_HASHES.txt`, ALL raw confirmation JSONs,
and the untouched mechanical verdict `results/p5_gate0_v2_verdict.json`.
Fixes the 5 prose/lookup flaws caught during independent red-team self-audit and embeds full
quantitative forensic root-cause breakdowns for both pre-registered FAIL gates (`P5_G0_2`, `P5_G0_5`).
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

V2_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = V2_ROOT.parent
V1_ROOT = WORK_ROOT / "uq_rtm_p5_land_multipath_20261214"
CFG = json.loads((V2_ROOT / "config.json").read_text(encoding="utf-8"))
FLOAT_TOL = float(CFG["float_tol"])


def _sha256(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest().lower()


def verify_frozen_hashes() -> Tuple[bool, int, List[str]]:
    hf = V2_ROOT / "PRE_RUN_HASHES.txt"
    checked, mismatches = 0, []
    for raw in hf.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        h_exp, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        p = V2_ROOT / rel
        if not p.exists():
            p = WORK_ROOT / rel
        if not p.exists():
            mismatches.append(f"MISSING:{rel}")
            continue
        checked += 1
        if _sha256(p) != h_exp:
            mismatches.append(f"MISMATCH:{rel}")
    return (checked == 16 and len(mismatches) == 0), checked, mismatches


def _fmt(v: Any, nd: int = 5, signed: bool = False) -> str:
    if v is None:
        return "—"
    f = float(v)
    if not np.isfinite(f):
        return "—"
    return f"{f:+.{nd}f}" if signed else f"{f:.{nd}f}"


def _outperform_line(rows: List[Dict[str, Any]], primary: str, label: str) -> str:
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(r)
    beats, degs = [], []
    for c, grp in by_case.items():
        pm = next((x for x in grp if x["method"] == primary), None)
        r0 = next((x for x in grp if x["method"] == "R0"), None)
        if pm is None:
            continue
        b = [
            f"{x['method']}({x['mean_l2']:.5f} vs {pm['mean_l2']:.5f})"
            for x in grp
            if x["method"] not in (primary, "oracle") and x["mean_l2"] < pm["mean_l2"] - 1e-9
        ]
        if b:
            beats.append(f"`{c}`: " + ", ".join(b))
        if r0 is not None and pm["mean_l2"] > r0["mean_l2"] + 1e-9:
            degs.append(f"`{c}`(`{primary}` ΔR0={pm['r0_mean']:+.5f}, 95%CI=[{pm['r0_low']:+.5f},{pm['r0_high']:+.5f}])")
    bt = "；".join(beats) if beats else "无非真值基线低于主推均值 L2"
    dt = "；".join(degs) if degs else "主推方法无相对 `R0` 均值恶化项"
    return f"**反超主推 / 恶化项核查（{label}）**：反超主推（非真值）— {bt}。相对 `R0` 恶化项 — {dt}。"


def build_final_report() -> Tuple[str, Dict[str, Any]]:
    h_ok, h_cnt, h_mis = verify_frozen_hashes()
    assert h_ok, f"Frozen PRE_RUN_HASHES mismatch: {h_mis}"

    verdict = json.loads((V2_ROOT / "results/p5_gate0_v2_verdict.json").read_text(encoding="utf-8"))
    wp01 = json.loads((V2_ROOT / "results/wp01_v2_confirm.json").read_text(encoding="utf-8"))
    wp01_v1 = json.loads((V1_ROOT / "results/wp01_confirm.json").read_text(encoding="utf-8"))
    wp03a = json.loads((V2_ROOT / "results/wp03a_v2_utah_zero_lu.json").read_text(encoding="utf-8"))
    wp03b = json.loads((V2_ROOT / "results/wp03b_v2_real_land.json").read_text(encoding="utf-8"))
    ut_mat = json.loads((V2_ROOT / "results/unit_tests_v2_matlab.json").read_text(encoding="utf-8"))
    wp02_audit = json.loads((V1_ROOT / "results/wp02_usgs_ds32_audit.json").read_text(encoding="utf-8"))
    wp02_vsp = json.loads((V1_ROOT / "results/wp02_usgs_ds32_vsp_q_verified.json").read_text(encoding="utf-8"))

    by = {(r["family"], r["case"], r["method"]): r for r in wp01["rows"]}
    by1 = {(r["family"], r["case"], r["method"]): r for r in wp01_v1["rows"]}
    th = wp01["theorem_5_1"]
    r301 = wp03a["utah_l301"]["ray_zero_lu"]["land_inc60"]
    r301_o = wp03a["utah_l301"]["ray_zero_lu"]["sb2_orig_p4"]
    r302 = wp03a["utah_l302"]["ray_zero_lu"]["land_inc60"]
    r302_o = wp03a["utah_l302"]["ray_zero_lu"]["sb2_orig_p4"]
    gc301 = wp03a["utah_l301"]["gate_off_and_provenance"]
    gc302 = wp03a["utah_l302"]["gate_off_and_provenance"]
    vsp3 = wp03b["area3_vsp_calibration"]
    vc = vsp3["calibrations"]["ch1_div_ch3_mon_qc_primary"]
    surf = wp03b["area3_surface_and_provenance"]
    pc = surf["provenance_fusion_cases"]
    wa_z = by[("p5_v2_weak_anchor", "zero__weak_anchor_shared_pos", "MP_source_policy")]
    wa_z_v1 = by[("p5_v2_weak_anchor", "zero__weak_anchor_shared_pos", "P5_v1_no_sigcap")]

    L: List[str] = []
    L.append("# UQ-RTM P5 陆地全链路多路径幅相解耦（Gate-0 v2 修正版预登记确认报告 — 存在未通过门控）")
    L.append("")
    L.append(f"> **冻结机械总裁决**：**存在未通过门控（{verdict['passed_count']}/{verdict['total_gates']} PASS，失败项：`{', '.join(verdict['failed_gates'])}`，严格禁止解锁 Stage 1）**  ")
    L.append("> **版本脉络与零篡改声明**：本报告对应独立新目录 `uq_rtm_p5_land_multipath_v2_20261215/` 下的 Gate-0 v2 正式确认；全部 `16/16` 冻结文件（`PRE_RUN_HASHES.txt`）、原始确认 JSON 与机械裁决 [`p5_gate0_v2_verdict.json`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_v2_20261215/results/p5_gate0_v2_verdict.json) 均 **100% 原始未改**（v1 `17/17` 与历史 `P0–P4.5` `77/77` 文件亦 100% 只读零改动）。原冻结渲染脚本 [`render_and_audit_p5_v2.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_v2_20261215/scripts/render_and_audit_p5_v2.py) 经标准库 `runpy` 原样执行给出 `4/6 PASS, AUDIT_ERRORS = 0`；在独立红队自审中查出其 5 处表述/对照表键名瑕疵后，由独立只读定稿脚本 [`finalize_v2_report_ro.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_v2_20261215/scripts/finalize_v2_report_ro.py) 在**零修改冻结代码与裁决**的前提下补充失败项定量根因剖析并更正全部表述。  ")
    L.append(f"> **全新确认种子**：`confirm_seed = {wp01['seeds']['root_seed']}`，`stress_seed = {wp01['seeds']['stress_seed']}`（主样本 `N = {wp01['sample_counts']['main_n']}`，压力样本 `N = {wp01['sample_counts']['stress_n']}`，与 v1 种子完全独立）。")
    L.append("")
    L.append("---")
    L.append("")

    # Section 0: FAIL-FIRST quantitative forensic analysis
    L.append("## 0. 预登记未通过门控直述与定量根因剖析（FAIL-First 优先明示）")
    L.append("")
    L.append("### 0.1 两项未通过门控的精确触发证据与根因定位（阻断 Stage 1）")
    L.append("")
    L.append("1. **`P5_G0_2` FAIL（未通过子项：`H1_clean_source_safety_noninf_tail`，其余 18/19 子项均 PASS）**：")
    L.append("   - **失败事实**：在全新确认种子 `202612161` 上，全部 28 个 `(体制 × 4 clean source)` 组合中，均值安全（`ΔR0_high <= +0.002`）、相对 P4.5 均值非劣（`ΔP4.5_high <= +0.001`）、`zero` 误开率（`≤ 0.40% <= 2%`）及 `H2/H3/H4` 全部通过；**唯独 `delay` 体制的 4 个 clean source 场景在最差 10% 尾部差 `tail10(MP) - tail10(P45)` 上超过 `+0.005` 上限（实测 `+0.00701` 至 `+0.00911`）**：")
    L.append("")
    L.append("   | 失败场景 (`confirm_seed = 202612161`) | `MP_src` 均值 L2 (ΔP4.5) | `MP_src` 开启/恶化率 | `P45_src` 开启/恶化率 | `MP` 尾部 ΔR0 | `P45` 尾部 ΔR0 | 尾部差 `MP - P45` (上限 `+0.005`) | v1 对照尾部差 (`202612151`) |")
    L.append("   |---|---:|---|---|---:|---:|---:|---:|")
    for s in ("one_positive", "partial_negative", "shared_positive", "shared_negative"):
        c = f"delay__{s}"
        m2, p2 = by[("p45_source", c, "MP_source_policy")], by[("p45_source", c, "P45_source_policy")]
        m1, p1 = by1[("p45_source", c, "MP_source_policy")], by1[("p45_source", c, "P45_source_policy")]
        L.append(
            f"   | `{c}` | {m2['mean_l2']:.5f} ({m2['p45_mean']:+.5f}) | {m2['on_rate']*100:.1f}% / {m2['harm_rate']*100:.1f}% | "
            f"{p2['on_rate']*100:.1f}% / {p2['harm_rate']*100:.1f}% | {m2['tail10_delta_r0']:+.5f} | {p2['tail10_delta_r0']:+.5f} | "
            f"**{m2['tail10_delta_r0']-p2['tail10_delta_r0']:+.5f} (FAIL)** | {m1['tail10_delta_r0']-p1['tail10_delta_r0']:+.5f} |"
        )
    L.append("")
    L.append("   - **双层根因（直述问题，绝不美化）**：")
    L.append("     - **真实统计代价**：在 `delay` 体制上，P5 多路径解耦将有效开启率由 `P45` 失效态的 `30.3%` 恢复至 `96.3%`（均值 L2 大降 `0.0396–0.0403`），但在开启率增加 `66` 个百分点的同时，有限样本随机过补恶化率由 `1.6%–2.3%` 增至 `4.6%–5.8%`，最差 10% 尾部 ΔR0 升至 `+0.0112–+0.0167`（作为参照，在 `P45` 正常开机的 `wide` 上，两者尾部均为 `+0.1185/+0.1371`，差值为 `+0.00000`；在 `alias` 上差值为 `+0.00033`）。")
    L.append("     - **预登记指标口径设计失误**：v2 沿用 v1 规则，对 `P45` 自身已 70% 关停（尾部人为趋近 `0`）的 `delay` 体制也机械施加 `tail10(MP) - tail10(P45) <= +0.005`。在 v1 种子上该差值偶然落在 `+0.00024–+0.00433`（贴边过线），在独立新种子 `202612161` 上抽样波动跨过 `+0.005`（`+0.00701–+0.00911`），直接暴露了将“高开启有效方法”的尾部与“大面积熄火失效基线”的零尾部作绝对差值对比的门控设计失误。按铁律 #4，**严禁事后修改冻结阈值**，此项记为正式 **FAIL**。")
    L.append("")
    L.append("2. **`P5_G0_5` FAIL（未通过子项：`clean_mon_qc_vsp_within_sigma_cap`，其余 8/9 子项均 PASS）**：")
    L.append(f"   - **失败事实**：`USGS DS-32 AREA_3` VSP 经机械 `ch3` 监听道时窗质控（`|tpk - {vsp3['monitor_tpk_median_s']} s| ≤ 0.04 s`）剔除底部 `{vsp3['n_monitor_qc_rejected']}` 炮异常监听记录（`{vsp3['monitor_qc_rejected_depth_ft_range']} ft`）后，在冻结 `0.10 s` 汉宁窗口径（`n = {vsp3['n_monitor_qc_passed']}` 层）下测得 `ch1/ch3` 监控道归一化 **`1000/Q = {vc['invq1000_panel']:+.3f} ± {vc['se_jk8_invq1000']:.3f}`**（`Q = {vc['Q_panel']}`），与零 AGC 地面原始炮集（全线初至切除 `{surf['raw_sumxcor_full_fbmute']['pairs']['W0_to_W2']['invq1000']:+.3f} ± {surf['raw_sumxcor_full_fbmute']['pairs']['W0_to_W2']['se_jk8_invq1000']:.3f}`，`|z| = {pc['case1b_area3_full_raw_plus_clean_vsp']['z_primary_vs_anchor']}`；未切除 `{surf['raw_sumxcor_full_unmuted']['pairs']['W0_to_W2']['invq1000']:+.3f} ± {surf['raw_sumxcor_full_unmuted']['pairs']['W0_to_W2']['se_jk8_invq1000']:.3f}`）物理上一致；**但**其 8 块刀切标准误 **`4.071/1000` 超出预登记硬上限 `anchor_max_sigma = 0.0040`（`4.000/1000`）达 `+0.071/1000`（`+1.8%`）**。")
    L.append("   - **根因与诚实结论**：先前探索脚本使用 `0.12 s` 窗（`n = 299`）时得到 `SE = 3.512/1000`，而冻结脚本沿用 v1 统一 `0.10 s` 窗（`n = 297`）时升至 `4.071/1000`——说明该老旧 1978 年地面空气枪 VSP 锚点的真实不确定度恰好骑在 `~3.5–4.1/1000` 边缘，受微小窗长选择影响，绝非理想高精度（`~1/1000`）标准井锚点。更重要的是，加固策略 `lineage_policy_land_v2` 严格遵守了自身精度上限，在 `case1a` 与 `case1b` 上自动触发 `anchor_too_imprecise = True` 并拒绝开启补偿（`OFF, 1.000×`）。按铁律 #4，**严禁事后调宽上限或改窗长**，此项记为正式 **FAIL**。")
    L.append("")
    L.append("### 0.2 v1 阻断项修复结果（`P5_G0_3` PASS）与其余残余边界直述")
    L.append("")
    L.append(f"1. **v1 唯一失败项 `P5_G0_3` 在 v2 上全部达标（PASS）**：`L301 land_inc60` 实现 `ovb_clip = {r301['ovb_clip_frac']:.6f}`、`res_clip = {r301['res_clip_frac']:.6f}`、`tanc - sstr = {r301['tanc_diff_sstr_ms']:+.3f} ms`、`n_eff/sc18 = {r301['n_eff_ratio_sc18']:.3f} ≥ 0.85`、盖层 `>60°` 宽角权重清零（`-100.0%`）；`L302 land_inc60` 经 42 步二分法将查表模式地形停止误差由 v1 的 `0.330 m` 压至 **`{r302['max_terrain_stop_err_m']:.2e} m`**（67 角单元测试 `{ut_mat['M2_l302_table_bisection_stop']['max_terrain_stop_err_m']:.2e} m ≤ 1e-9 m`）。**不利项须同步明示**：在 `L302` 上，真地形虽然降低了整体靶区 `|w - w_sstr|`（`0.0795 → 0.0744`）与右谷翼（`0.1157 → 0.1023`），**但使左山翼（`z_surf < 150 m`）`|w - w_sstr|` 由 `0.1274` 略增至 `0.1340`**；真实成像域是否消除原 `P4_G6`（`sb2 0.2868` vs `sstr 0.3066`），仍须待后续进入全深度 RTM 实证，当前不得提前外推。")
    L.append(f"2. **定理 5.1 不可辨识边界严格成立**：比例宏观速度误差（边界 A，`r = {th['r_1pair_10_34hz']:.4f}`）、全路径独立时移（边界 A'，`r = {th['r_1pair_10_34hz']:.4f}`）与多路径共同幅相共偏（边界 B，观测差 `≤ {th['summary_max_errors']['boundary_B_max_obs_diff']:.2e}`，Minimax 下界 `≥ {th['boundary_B_minimax_l2_lower_bound']:.5f}`）无法绕过；坏锚点（`bad_anchor`）与同源误标（`hidden_shared`）仍导致高误开与大幅恶化。")
    L.append("3. **`P5_G0_4` 性质限定与 `EBv2` 剥离**：`L302` 零补偿归零（`1.000000×`）仍明确标定为**事后缺陷修复核验**；`EBv2` 二阶空间收缩已按 v1 消融结论剥离。")
    L.append("")

    # Section 0.3 Gate summary table
    L.append("### 0.3 Gate-0 v2 预登记门控机械裁决汇总表（与 `p5_gate0_v2_verdict.json` 逐字一致）")
    L.append("")
    L.append("| 门控 ID | v1 状态 | **v2 状态** | v2 核心实测定量证据 |")
    L.append("|---|---|---|---|")
    c2_se = pc["case2_area3_raw_plus_weak_v1_vsp"]["anchor_se_invq1000"]
    c3_rms = pc["case3_area3_agc_finalstk_plus_clean_vsp"]["surface_rms_slope_db_s"]
    L.append(f"| `P5_G0_0` | PASS | **PASS** | v2 冻结哈希 `{h_cnt}/{h_cnt}` 匹配；v1 `17/17` + 历史 `77/77` 只读零改动；Python `8/8` + MATLAB `4/4` 单测全过（`L302` 67 角查表误差 `{ut_mat['M2_l302_table_bisection_stop']['max_terrain_stop_err_m']:.2e} m`）；非有限值 `0`；审计零报错 |")
    L.append(f"| `P5_G0_1` | PASS | **PASS** | 边界 A=`{th['summary_max_errors']['boundary_A_max_r_diff']:.2e}`、A'=`{th['summary_max_errors']['boundary_Ap_max_r_diff']:.2e}`、B=`{th['summary_max_errors']['boundary_B_max_obs_diff']:.2e}`，Minimax=`{th['boundary_B_minimax_l2_lower_bound']:.5f}`；**弱锚点对抗**：`zero` 上 v1 无上限误开 `{wa_z_v1['on_rate']*100:.1f}%`（ΔR0=`{wa_z_v1['r0_mean']:+.5f}`），v2 `anchor_max_sigma=0.0040` 拒算 `{wa_z['reject_rate']*100:.1f}%`（ΔR0=`{wa_z['r0_mean']:+.5f}`） |")
    L.append(f"| `P5_G0_2` | PASS | **FAIL** | 18/19 子项通过（`delay` ΔP4.5 上界 `{by[('p45_main','delay','MP_phase_guard')]['p45_high']:+.5f}`、`delay_rand_path` 上界 `{by[('p5_land','delay_rand_path','MP_phase_guard')]['p45_high']:+.5f}`、`zero` 误开 `{by[('p45_main','zero','MP_phase_guard')]['on_rate']*100:.2f}%` / `{by[('p45_source','zero__shared_positive','MP_source_policy')]['on_rate']*100:.2f}%`）；**失败子项 `H1_clean_source_safety_noninf_tail`**：4 个 `delay` clean source 尾部差 `+0.00701` 至 `+0.00911 > +0.005` |")
    L.append(f"| `P5_G0_3` | FAIL | **PASS** | `L301 land_inc60`：`ovb_clip={r301['ovb_clip_frac']:.6f}`、`res_clip={r301['res_clip_frac']:.6f}`、`tanc-sstr={r301['tanc_diff_sstr_ms']:+.3f} ms`、**`n_eff/sc18={r301['n_eff_ratio_sc18']:.3f} ≥ 0.85`**、盖层 `>60°` 权重降 `100.0%`；`L302 land_inc60`：**42 步二分法地形停止误差 `{r302['max_terrain_stop_err_m']:.2e} m ≤ 1e-9 m`** |")
    L.append(f"| `P5_G0_4` | PASS | **PASS** | 事后修复：`L302` 归零 `G_HF={gc302['G_HF_P5_blind_unclamped']:.6f}×`（原 `{gc302['G_HF_P4_clamped_UQWSym20']:.4f}×`）；`L301` 非穿井回退 `{gc301['G_HF_P5_provenance_gated']:.6f}×` 并单列机会损失；`EBv2` 收缩已剥离 |")
    L.append(f"| `P5_G0_5` | PASS | **FAIL** | 8/9 子项通过（远偏移距 `1150–1750 m W2 fc_hi={surf['raw_sumxcor_near_well_fbmute']['by_offset_W0_to_W2']['1150_1750m']['fc_hi_hz']:.1f} Hz` 修复；弱锚 `SE={c2_se:.1f}` 拒算、AGC `{c3_rms:+.2f} dB/s` 拦截、远距井拒算均生效）；**失败子项 `clean_mon_qc_vsp_within_sigma_cap`**：冻结 `0.10 s` 窗下 `ch1/ch3 SE={vc['se_jk8_invq1000']:.3f}/1000 > 4.000/1000` 上限（超 `+0.071`），自动拒算保持 `OFF` |")
    L.append("")
    L.append("---")
    L.append("")

    # Section 1: WP0-1 Full Tables (zero omission)
    L.append("## 1. WP0-1 v2：定理 5.1、弱锚点对抗验证与全新种子多路径合成确认")
    L.append("")
    L.append("### 1.1 新增对抗检验：`weak_anchor_shared_pos`（`SE_anchor ∈ [15, 35]/1000`，直面 v1 实测漏洞）")
    L.append("")
    wa_rows = [r for r in wp01["rows"] if r["family"] == "p5_v2_weak_anchor"]
    L.append("| 体制 × 弱锚点场景 | 方法 | 均值 L2 | ΔR0 [95% CI] | 最差 10% 尾部 ΔR0 | 开启率 | 恶化率 | 拒算率 | 30–34 Hz 增益 (dB) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in wa_rows:
        L.append(
            f"| `{r['case']}` | `{r['method']}` | {_fmt(r['mean_l2'])} | "
            f"{_fmt(r['r0_mean'],5,True)} [{_fmt(r['r0_low'],5,True)},{_fmt(r['r0_high'],5,True)}] | "
            f"{_fmt(r['tail10_delta_r0'],5,True)} | {r['on_rate']*100:.1f}% | {r['harm_rate']*100:.1f}% | "
            f"{r['reject_rate']*100:.1f}% | {_fmt(r['gain_hf_db'],2)} |"
        )
    L.append("")
    L.append(_outperform_line(wa_rows, "MP_source_policy", "弱锚点对抗检验"))
    L.append("")

    L.append("### 1.2 P4.5 原 7 体制主表（全新 `confirm_seed = 202612161`，`N = 1,000` 配对样本）")
    L.append("")
    main_rows = [r for r in wp01["rows"] if r["family"] == "p45_main"]
    L.append("| 体制 | 方法 | 均值 L2 | ΔR0 [95% CI] | ΔP4.5 [95% CI] | 最差 10% 尾部 ΔR0 | 开启率 | 恶化率 | 拒算率 | 机会损失 | 30–34 Hz 增益 (dB) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in main_rows:
        L.append(
            f"| `{r['case']}` | `{r['method']}` | {_fmt(r['mean_l2'])} | "
            f"{_fmt(r['r0_mean'],5,True)} [{_fmt(r['r0_low'],5,True)},{_fmt(r['r0_high'],5,True)}] | "
            f"{_fmt(r['p45_mean'],5,True)} [{_fmt(r['p45_low'],5,True)},{_fmt(r['p45_high'],5,True)}] | "
            f"{_fmt(r['tail10_delta_r0'],5,True)} | {r['on_rate']*100:.1f}% | {r['harm_rate']*100:.1f}% | "
            f"{r['reject_rate']*100:.1f}% | {_fmt(r['mean_missed_gain'])} | {_fmt(r['gain_hf_db'],2)} |"
        )
    L.append("")
    L.append(_outperform_line(main_rows, "MP_phase_guard", "P4.5 原 7 体制主表"))
    L.append("")

    L.append("### 1.3 新增 7 项防作弊与陆地专属体制全量表（`N = 1,000`）")
    L.append("")
    land_rows = [r for r in wp01["rows"] if r["family"] in ("p5_land", "p5_land_source")]
    L.append("| 体制 / 来源场景 | 方法 | 均值 L2 | ΔR0 [95% CI] | ΔP4.5 [95% CI] | 最差 10% 尾部 ΔR0 | 开启率 | 恶化率 | 拒算率 | 机会损失 | 30–34 Hz 增益 (dB) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in land_rows:
        L.append(
            f"| `{r['case']}` | `{r['method']}` | {_fmt(r['mean_l2'])} | "
            f"{_fmt(r['r0_mean'],5,True)} [{_fmt(r['r0_low'],5,True)},{_fmt(r['r0_high'],5,True)}] | "
            f"{_fmt(r['p45_mean'],5,True)} [{_fmt(r['p45_low'],5,True)},{_fmt(r['p45_high'],5,True)}] | "
            f"{_fmt(r['tail10_delta_r0'],5,True)} | {r['on_rate']*100:.1f}% | {r['harm_rate']*100:.1f}% | "
            f"{r['reject_rate']*100:.1f}% | {_fmt(r['mean_missed_gain'])} | {_fmt(r['gain_hf_db'],2)} |"
        )
    L.append("")
    L.append(_outperform_line([r for r in land_rows if r["family"] == "p5_land"], "MP_phase_guard", "陆地 7 体制主表"))
    L.append(_outperform_line([r for r in land_rows if r["family"] == "p5_land_source"], "MP_source_policy", "陆地共同偏差来源对照"))
    L.append("")

    L.append("### 1.4 原 7 体制 × 10 来源谱系条件全量表（含 `delay` 尾部 FAIL 项及 `bad_anchor / hidden_shared`）")
    L.append("")
    src_rows = [r for r in wp01["rows"] if r["family"] == "p45_source"]
    L.append("| 体制 × 来源条件 | `R0` | `P45_src` | `MP_src` (主推) | `MP_src` ΔP4.5 [95% CI] | `MP_src` ΔR0 [95% CI] | 尾部 ΔR0 (MP/P45) | `MP_no_anc` | `MP_pri3` | `MP_naive` | `anc_only` | `oracle` | 开/恶/拒 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    seen_sc: List[str] = []
    for r in src_rows:
        if r["case"] not in seen_sc:
            seen_sc.append(r["case"])
    for sc_case in seen_sc:
        g = {r["method"]: r for r in src_rows if r["case"] == sc_case}
        mp, p45s = g["MP_source_policy"], g["P45_source_policy"]
        L.append(
            f"| `{sc_case}` | {_fmt(g['R0']['mean_l2'])} | {_fmt(p45s['mean_l2'])} | **{_fmt(mp['mean_l2'])}** | "
            f"{_fmt(mp['p45_mean'],5,True)} [{_fmt(mp['p45_low'],5,True)},{_fmt(mp['p45_high'],5,True)}] | "
            f"{_fmt(mp['r0_mean'],5,True)} [{_fmt(mp['r0_low'],5,True)},{_fmt(mp['r0_high'],5,True)}] | "
            f"{_fmt(mp['tail10_delta_r0'],4,True)}/{_fmt(p45s['tail10_delta_r0'],4,True)} | "
            f"{_fmt(g['MP_no_anchor']['mean_l2'])} | {_fmt(g['MP_primary_three']['mean_l2'])} | "
            f"{_fmt(g['MP_naive_pool']['mean_l2'])} | {_fmt(g['anchor_only']['mean_l2'])} | "
            f"{_fmt(g['oracle']['mean_l2'])} | {mp['on_rate']*100:.1f}%/{mp['harm_rate']*100:.1f}%/{mp['reject_rate']*100:.1f}% |"
        )
    L.append("")
    L.append(_outperform_line(src_rows, "MP_source_policy", "7 体制 × 10 来源谱系条件"))
    L.append("")

    L.append("### 1.5 原 13 项压力条件全量表（`N = 240`，`stress_seed = 202612162`）")
    L.append("")
    st_rows = [r for r in wp01["rows"] if r["family"] == "p45_stress"]
    L.append("| 压力条件 | `R0` | `P43_2` | `P43_6` | `P45_guard` | `MP_guard` (主推) | `MP` ΔR0 [95% CI] | `MP` ΔP4.5 [95% CI] | 开启/恶化 | 增益 (dB) | `oracle` |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    st_cases: List[str] = []
    for r in st_rows:
        if r["case"] not in st_cases:
            st_cases.append(r["case"])
    for sc in st_cases:
        g = {r["method"]: r for r in st_rows if r["case"] == sc}
        mp = g["MP_phase_guard"]
        L.append(
            f"| `{sc}` | {_fmt(g['R0']['mean_l2'])} | {_fmt(g['P43_2']['mean_l2'])} | {_fmt(g['P43_6']['mean_l2'])} | "
            f"{_fmt(g['P45_adaptive_guard']['mean_l2'])} | **{_fmt(mp['mean_l2'])}** | "
            f"{_fmt(mp['r0_mean'],5,True)} [{_fmt(mp['r0_low'],5,True)},{_fmt(mp['r0_high'],5,True)}] | "
            f"{_fmt(mp['p45_mean'],5,True)} [{_fmt(mp['p45_low'],5,True)},{_fmt(mp['p45_high'],5,True)}] | "
            f"{mp['on_rate']*100:.1f}%/{mp['harm_rate']*100:.1f}% | {_fmt(mp['gain_hf_db'],2)} | {_fmt(g['oracle']['mean_l2'])} |"
        )
    L.append("")
    L.append(_outperform_line(st_rows, "MP_phase_guard", "13 项压力条件"))
    L.append("")

    # Section 2: WP0-3A v2
    L.append("## 2. WP0-3A v2：`Utah FORGE L301 / L302` 精确二分法地形停止与完整帕累托前沿（`P5_G0_3` PASS & `P5_G0_4` PASS）")
    L.append("")
    L.append("| 测线 | 射线几何变体 | `inc_max` | 真地形 | `n_eff` | `n_eff / sc18` | `tanc` (ms) | `tanc - sstr` (ms) | `ovb_clip` | `res_clip` | 盖层 `>60°` / `>50°` | 地形停止误差 (m) | 靶区 `|w-sstr|` (全/左山/右谷) |")
    L.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    r_ord = ["p4_ref_sstr", "p4_ref_sc18", "sb2_orig_p4", "land_inc85_topo", "land_inc60_flat", "land_inc65", "land_inc60", "land_inc58", "land_inc55", "land_inc50"]
    for ltag in ("utah_l301", "utah_l302"):
        rmap = wp03a[ltag]["ray_zero_lu"]
        t_sstr = rmap["p4_ref_sstr"]["tanc_wmed_ms"]
        n_sc18 = rmap["p4_ref_sc18"]["n_eff"]
        for rk in r_ord:
            rv = rmap[rk]
            if rk.startswith("p4_ref_"):
                L.append(f"| `{ltag}` | `{rk}` (P4 参考) | — | 标量中位 | {rv['n_eff']:.1f} | {rv['n_eff']/n_sc18:.3f} | {rv['tanc_wmed_ms']:.3f} | {rv['tanc_wmed_ms']-t_sstr:+.3f} | {rv['ovb_clip_frac']:.6f} | {rv['res_clip_frac']:.6f} | — | — | — |")
            else:
                tag_m = "**`land_inc60` (v2 主推)**" if rk == "land_inc60" else f"`{rk}`"
                mad_s = f"{rv['mad_w_vs_sstr_res']:.4f} / {_fmt(rv['mad_w_vs_sstr_left_mtn'],4)} / {_fmt(rv['mad_w_vs_sstr_right_val'],4)}"
                L.append(
                    f"| `{ltag}` | {tag_m} | {rv['inc_max_deg']:.0f}° | {'是' if rv['use_true_terrain'] else '否'} | "
                    f"{rv['n_eff']:.1f} | {rv['n_eff_ratio_sc18']:.3f} | {rv['tanc_wmed_ms']:.3f} | {rv['tanc_diff_sstr_ms']:+.3f} | "
                    f"{rv['ovb_clip_frac']:.6f} | {rv['res_clip_frac']:.6f} | {rv['ovb_steep_gt60_wfrac']:.4f} / {rv['ovb_steep_gt50_wfrac']:.4f} | "
                    f"{rv['max_terrain_stop_err_m']:.2e} | {mad_s} |"
                )
    L.append("")
    L.append(
        f"**阶梯边际归因（`L301`）**：`sb2_orig_p4`（`ovb_clip={r301_o['ovb_clip_frac']:.6f}`, `tanc-sstr={r301_o['tanc_diff_sstr_ms']:+.3f} ms`, `ovb>60°={r301_o['ovb_steep_gt60_wfrac']:.4f}`）"
        f"→ 仅真地形 `land_inc85_topo`（`ovb_clip={wp03a['utah_l301']['ray_zero_lu']['land_inc85_topo']['ovb_clip_frac']:.6f}`, `tanc-sstr={wp03a['utah_l301']['ray_zero_lu']['land_inc85_topo']['tanc_diff_sstr_ms']:+.3f} ms`）"
        f"→ 仅 `inc=60°` `land_inc60_flat`（`ovb_clip={wp03a['utah_l301']['ray_zero_lu']['land_inc60_flat']['ovb_clip_frac']:.6f}`, `tanc-sstr={wp03a['utah_l301']['ray_zero_lu']['land_inc60_flat']['tanc_diff_sstr_ms']:+.3f} ms`）"
        f"→ 合流 `land_inc60`（`ovb_clip={r301['ovb_clip_frac']:.6f}`, `tanc-sstr={r301['tanc_diff_sstr_ms']:+.3f} ms`, `n_eff/sc18={r301['n_eff_ratio_sc18']:.3f}`）。"
    )
    L.append(
        f"**反超主推 / 恶化项核查（射线几何帕累托表）**：`land_inc50`/`land_inc55` 虽进一步压低 `ovb>50°`，但 `L301 n_eff/sc18` 降至 `0.804`/`0.834`（低于 `0.85`）；`land_inc65` 提高 `n_eff` 至 `58.0` 但放行 `>60°` 宽角（`0.0135`）；主推 `land_inc60` 在 `P5_G0_3` 全部 7 项子检上达标（`L302` 二分法误差 `{r302['max_terrain_stop_err_m']:.2e} m`）。**局部恶化项直述**：在 `L302` 上，真地形虽降低全靶区 `|w-sstr|`（`{r302_o['mad_w_vs_sstr_res']:.4f} → {r302['mad_w_vs_sstr_res']:.4f}`）及右谷翼（`{r302_o['mad_w_vs_sstr_right_val']:.4f} → {r302['mad_w_vs_sstr_right_val']:.4f}`），但使左山翼 `|w-sstr|` 由 `{r302_o['mad_w_vs_sstr_left_mtn']:.4f}` 略升至 `{r302['mad_w_vs_sstr_left_mtn']:.4f}`，真实成像域净效应须留待全深度 RTM 实证。"
    )
    L.append("")

    L.append("### 2.2 事后缺陷修复核验（`P5_G0_4` PASS，`EBv2` 收缩已按 v1 消融剥离）")
    L.append("")
    L.append("| 测线 | 浅风化 `eff_ts` (ms) | 深部无截断 `1000/Q ± SE` | P4 钳位 `G_HF` | P5 盲无截断 `G_HF` | P5 严格谱系 `G_HF` | 机会损失（拉平率 / `ΔG_HF`） |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for ltag in ("utah_l301", "utah_l302"):
        gc = wp03a[ltag]["gate_off_and_provenance"]
        L.append(f"| `{ltag}` | {gc['shallow_weathering_eff_tstar_ms']:.2f} | {gc['deep_invq1000_unclamped']:+.2f} ± {gc['deep_invq1000_jk8_se']:.2f} | {gc['G_HF_P4_clamped_UQWSym20']:.4f}× | {gc['G_HF_P5_blind_unclamped']:.6f}× | **{gc['G_HF_P5_provenance_gated']:.6f}×** | {gc['opportunity_loss_flatten_frac_vs_blind']*100:.1f}% / {gc['opportunity_loss_G_HF_vs_blind']:+.4f}× |")
    L.append("")
    L.append("**反超主推 / 恶化项核查（`P5_G0_4` 事后核验）**：`L301` 严拒分支相对盲无截断存在明确机会损失（`65.0% / +0.5910×`）；`L302` 归零核验属事后代码修复，不计作前瞻成绩。")
    L.append("")

    # Section 3: WP0-3B v2 (100% honest about SE=4.071 > 4.000 FAIL)
    L.append("## 3. WP0-3B v2：`USGS Data Series 32 AREA_3 Bell Creek` 实测闭环（`P5_G0_5` FAIL）")
    L.append("")
    L.append("### 3.1 `AREA_3` VSP 全口径校准对照（机械 `ch3` 时窗质控剔除 `6840–7100 ft` 异常段）")
    L.append("")
    L.append("| VSP 校准口径（`15–52 Hz`，冻结 `0.10 s` 窗） | 段/层数 | `1000/Q` | 8 块刀切 SE | 等效 `Q` | 2D $R^2$ | 通过 `SE ≤ 4.0` 上限 |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for lbl, ck in [
        ("**`ch1/ch3` 监控道归一化（`1260–6860 ft` QC，v2 主锚点）**", "ch1_div_ch3_mon_qc_primary"),
        ("`ch1/ch3` + `PROCESS.TXT 5400 ft` 二分段", "ch1_div_ch3_process_5400ft_split"),
        ("原始 `ch1`（`1260–6860 ft` QC，未去源漂移）", "ch1_raw_mon_qc"),
        ("原始 `ch1` + `PROCESS.TXT 5400 ft` 二分段", "ch1_raw_process_5400ft_split"),
        ("v1 对照：`ch1` 11 处水钟过度切分", "ch1_v1_11refill_overchopped"),
        ("`ch1/ch4` 地表参考道归一化（QC）", "ch1_div_ch4_mon_qc"),
    ]:
        cv = vsp3["calibrations"][ck]
        ok_cap = (cv["se_jk8_invq1000"] is not None) and (cv["se_jk8_invq1000"] / 1000.0 <= CFG["source"]["anchor_max_sigma"] + FLOAT_TOL)
        L.append(f"| {lbl} | {cv['n_segments_used']}/{cv['n_levels_used']} | {cv['invq1000_panel']:+.3f} | {_fmt(cv['se_jk8_invq1000'],3)} | {_fmt(cv['Q_panel'],1)} | {cv['r2_2d']:.4f} | {'是' if ok_cap else '**否（超限降级）**'} |")
    L.append("")
    L.append(
        f"**反超主推 / 恶化项核查（`AREA_3` VSP 表）**：机械 `ch3` 时窗质控（`|tpk - {vsp3['monitor_tpk_median_s']} s| ≤ 0.04 s`）成功剔除底部 `{vsp3['n_monitor_qc_rejected']}` 炮异常监听记录（`{vsp3['monitor_qc_rejected_depth_ft_range']} ft`），将 `ch1/ch3` 衰减估计收敛至 `{vc['invq1000_panel']:+.3f} ± {vc['se_jk8_invq1000']:.3f}`（`Q = {vc['Q_panel']}`），显著优于未去漂移 `ch1`（`+22.944`）及 v1 过度切分（`SE = 37.366`）。**但全部 6 种口径（含主口径 `SE = 4.071/1000`）在冻结 `0.10 s` 窗下均超出 `4.000/1000` 硬上限**（主口径微超 `+0.071/1000`），导致 `P5_G0_5` 正式 **FAIL**。"
    )
    L.append("")

    L.append("### 3.2 `AREA_3` 零 AGC 地面初至切除、全偏移距核验与加固 `lineage_policy_land_v2` 六对照")
    L.append("")
    L.append("| 地面口径（`15–52 Hz`） | 道数 | RMS 斜率 (dB/s) | `W0→W2` 斜率 (/Hz) | `R²` | 视 `1000/Q ± SE` | 等效 `Q` | 质心 `f_c` 漂移 (Hz) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lbl, so in [
        ("原始零 AGC 全线未切除 (`SUMXCOR`)", surf["raw_sumxcor_full_unmuted"]),
        ("原始零 AGC 全线初至切除 (`SUMXCOR`)", surf["raw_sumxcor_full_fbmute"]),
        ("**原始零 AGC 井旁走廊初至切除 (`Sta 98–158`)**", surf["raw_sumxcor_near_well_fbmute"]),
        ("AGC+双窗反褶积负对照 (`FINALSTK`)", surf["agc_finalstk_negative_control"]),
    ]:
        p02 = so["pairs"]["W0_to_W2"]
        L.append(f"| {lbl} | {p02['n_traces']} | {so['rms_slope_db_s']:+.2f} | {p02['slope_per_hz']:+.5f} | {p02['r2']:.4f} | {p02['invq1000']:+.3f} ± {_fmt(p02['se_jk8_invq1000'],3)} | {_fmt(p02['Q_est'],1)} | {p02['fc_lo_hz']:.1f} → {p02['fc_hi_hz']:.1f} |")
    for ob_k, ob_v in surf["raw_sumxcor_near_well_fbmute"]["by_offset_W0_to_W2"].items():
        L.append(f"| 井旁分偏移距 `{ob_k}` (`W1→W2 1000/Q={ob_v['W1_to_W2_invq1000']:+.1f}`) | {ob_v['n_traces']} | — | {ob_v['slope_per_hz']:+.5f} | {ob_v['r2']:.4f} | {ob_v['invq1000']:+.3f} ± {_fmt(ob_v['se_jk8_invq1000'],3)} | {_fmt(ob_v['Q_est'],1)} | {ob_v['fc_lo_hz']:.1f} → {ob_v['fc_hi_hz']:.1f} |")
    L.append("")

    L.append("| 加固谱系六对照 (`lineage_policy_land_v2`) | 地面视 `1000/Q` | RMS 斜率 | VSP 锚点 `1000/Q ± SE` | `|z|` | 锚点过宽 | AGC 拦截 | 拒算 | 融合 `Q` / 开关 |")
    L.append("|---|---:|---:|---:|---:|---|---|---|---|")
    for cn, cv in pc.items():
        L.append(
            f"| `{cn}` | {cv['primary_invq1000']:+.3f} | {cv['surface_rms_slope_db_s']:+.2f} | "
            f"{_fmt(cv['anchor_invq1000'],3,True)} ± {_fmt(cv['anchor_se_invq1000'],3)} | {_fmt(cv['z_primary_vs_anchor'],3)} | "
            f"{'是' if cv['anchor_too_imprecise'] else '否'} | {'是' if cv['agc_blocked'] else '否'} | "
            f"{'是' if cv['rejected'] else '否'} | **{'ON (Q=' + str(cv['fused_Q']) + ')' if cv['gate_on'] else 'OFF (1.000×)'}** |"
        )
    ev = surf["heldout_even_shots_eval"]
    L.append("")
    L.append(f"- **留出偶数炮检验（`n_even = {ev['n_even_test_traces']}` 道）**：因 `case1a` 主锚点 `SE = {vc['se_jk8_invq1000']:.3f}/1000 > 4.000/1000` 触发保守拒算，**补偿门控未开启（`OFF, 1000/Q = {ev['applied_eta_1000']:.3f}`）**，`W0→W2` 斜率保持 `{ev['slope_before_per_hz']:+.5f} → {ev['slope_after_per_hz']:+.5f}`（`35–52 Hz` 实际增益 `{ev['actual_G_HF_35_52hz']:.3f}×`，与无锚回退 `1.000×` 一致）。")
    L.append(f"**反超主推 / 恶化项核查（`USGS DS-32 v2` 实测表）**：修正初至切除后，远偏移距 `1150–1750 m` `W2` 完整保留（`fc_hi = {surf['raw_sumxcor_near_well_fbmute']['by_offset_W0_to_W2']['1150_1750m']['fc_hi_hz']:.1f} Hz`，消除 v1 的 `0.0 Hz` 空窗失误），但因 `W0 [0.45, 0.95] s` 受直达/折射初至（`~0.75 s`）截断，其 `W0→W2` 视斜率仅 `+1.908`（`R² = 0.0412`），`W1→W2` 则为 `+10.7`。加固策略在全部负对照上精准拦截（弱锚 `SE = 37.366`、AGC `+2.54 dB/s`、远距井均拒算）；**但同时也在 `case1a`/`case1b` 上因 `SE = 4.071 > 4.000` 拒算保持关闭**。")
    L.append("")

    # Section 3.3: Other DS-32 Controls (100% populated from real wp02 JSONs — zero broken dashes!)
    L.append("### 3.3 `USGS DS-32` 其余工区全量对照（直接读自原始 `wp02` 审计 JSON，零缺失）")
    L.append("")
    L.append("| 工区 / 文件 | 类别 | 核心实测值 | 对照结论 |")
    L.append("|---|---|---:|---|")
    L.append(f"| `AREA_3/SURFACE/SUMXCOR.SGY` | 零 AGC 原始炮集 RMS 斜率 (dB/s) | {surf['raw_sumxcor_full_unmuted']['rms_slope_db_s']:+.2f} | 满足 `≤ -0.5 dB/s` 保幅门控 |")
    L.append(f"| `AREA_3/SURFACE/FINALSTK.SGY` | 成品 AGC 剖面 RMS 斜率 (dB/s) | {surf['agc_finalstk_negative_control']['rms_slope_db_s']:+.2f} | 触发 `agc_blocked=True` 强制拦截 |")
    a4s = wp02_audit["areas"]["AREA_4"]["surface"]
    L.append(f"| `AREA_4/SURFACE/SUMXCOR.SGY` | EBCDIC 标注相关前 `1 s AGC`（RMS 斜率） | {a4s['SUMXCOR.SGY']['zero_agc']['rms_slope_db_per_s']:+.2f} | 相关前已施 `1 s AGC` 白化，在 WP0-2 准入阶段已拒录 |")
    L.append(f"| `AREA_4/SURFACE/FINALSTK.SGY` | 成品剖面 RMS 斜率 (dB/s) | {a4s['FINALSTK.SGY']['zero_agc']['rms_slope_db_per_s']:+.2f} | 旁井 `16.4 km` 离线且非零 AGC 炮集，仅作对照 |")
    for vk, lbl_v in [
        ("AREA_1_RAWVSP", "AREA_1 井下 VSP (`dt_thirds=0.041 s`)"),
        ("AREA_2_AIRVSP", "AREA_2 HTH-1 浅井空气枪 VSP (`dt=0.130 s`)"),
        ("AREA_4_REDBIRD_RAWVSP", "AREA_4 Redbird 井下 VSP (`dt=0.131 s`)"),
        ("AREA_4_ETSI_AIRVSP", "AREA_4 ETSI 井下空气枪 VSP (`dt=0.084 s`)"),
    ]:
        vo = wp02_vsp[vk]["q_downhole_only"]
        L.append(f"| {lbl_v} | 2D 面板 `1000/Q ± SE` (`R²={vo['r2_2d']:.3f}`) | {vo['invq1000_panel']:+.3f} ± {vo['se_jk8_invq1000']:.3f} | 远超 `4.0/1000` 精度上限（`22–30/1000`）或为负，自动拒作锚点 |")
    L.append("| `AREA_4 Collins` 井距 | 旁井横向偏移 (km) | 16.4 | 远超 `≤ 0.25 km` 同址门槛，强制离线拒算 |")
    L.append("")
    L.append(f"**反超主推 / 恶化项核查（`AREA_1 / 2 / 4` 对照表）**：`AREA_1 / 2 / 4` 全部 VSP 的不确定度高达 `22.2–29.6/1000`（比 `AREA_3` 主口径 `4.071/1000` 宽 `5.5–7.3×`），均无法充当可信外部锚点；`AREA_3` 经监控道质控的 `ch1/ch3` 虽为本公开库中精度最高的穿井 VSP，但在冻结 `0.10 s` 窗下仍以 `4.071 > 4.000` 未通过本次精度上限门控。")
    L.append("")

    # Section 4: Balanced Summary & Next Decision
    L.append("## 4. 优势与限制对称总结及后续止损决策")
    L.append("")
    L.append(f"- **本轮已证实优势（v2 新增验证）**：① **`P5_G0_3` 全面修复通过**：42 步二分法将 `L302` 地形停止误差由 `0.330 m` 压至 `{r302['max_terrain_stop_err_m']:.2e} m`（67 角单元测试 `{ut_mat['M2_l302_table_bisection_stop']['max_terrain_stop_err_m']:.2e} m`），`L301 land_inc60` 同时满足零截断（`0.000000`）、锚点稳定（`+0.215 ms`）、覆盖底线（`n_eff/sc18 = 0.870`）与 `>60°` 宽角清零，且缓存射线表显著提速；② **弱锚点漏洞闭环实证**：在全新确认种子 `202612161` 新增 `weak_anchor_shared_pos` 对抗检验中，v1 无上限在 `zero` 上误开 `{wa_z_v1['on_rate']*100:.1f}%`（ΔR0=`{wa_z_v1['r0_mean']:+.5f}`），v2 `anchor_max_sigma = 0.0040` 实现 `100.0%` 精准拒算（ΔR0=`+0.00000`）；③ **地面初至切除与负对照拦截有效**：`AREA_3` 远偏移距 `1150–1750 m` 空窗已修复（`fc_hi = 29.4 Hz`），弱锚、AGC `FINALSTK (+2.54 dB/s)` 与远距井三类负对照均 100% 拦截。")
    L.append(f"- **本轮暴露的明确限制与未闭合缺陷**：① **`P5_G0_2` 失败**：在独立新种子下，`delay` 4 个 clean source 场景因开启率由 `30.3%` 升至 `96.3%` 导致最差 10% 尾部 ΔR0 相对熄火 `P45` 高 `+0.0070–+0.0091`（超 `+0.005` 门槛），既体现有限样本开机风险权衡，也暴露该尾部非劣口径在基线失效体制上的设计失误；② **`P5_G0_5` 失败**：`AREA_3` VSP 锚点不确定度在冻结 `0.10 s` 窗下为 `4.071/1000`，以 `+0.071/1000` 微超 `4.000/1000` 硬上限并触发保守关停，表明该 1978 年空气枪 VSP 仅具边缘精度且对窗长敏感，且缺测井曲线支撑 $\\Delta\\beta_c$；③ `L302` 左山翼 `|w-sstr|` 略升（`0.1274 → 0.1340`），成像域 `P4_G6` 尚未经全深度 RTM 验证；④ 定理 5.1 边界 A/A'/B 与坏锚点/同源误标不可绕过。")
    L.append("- **止损与下一步路径建议（Stage 1 保持锁定）**：按预登记纪律，因存在 `2/6` 未通过门控（`P5_G0_2, P5_G0_5`），**当前严格不解锁 Stage 1**。若用户决定发起独立的 Gate-0 v3（或经审批的针对性修订），须在重新冻结前明确两项决策：① 将 `P5_G0_2` 尾部非劣门槛按基线健康度拆分——在 `P45` 正常开机体制（`wide`/`alias`）保持严格相对尾部非劣（`≤ +0.005`），在 `P45` 失效熄火体制（`delay`）改设绝对尾部上限（如 `tail10_delta_r0 <= +0.025`）并同步汇报相对 `P45` 差值；② 对 `AREA_3` VSP 明确边界——要么保持 `anchor_max_sigma = 0.0040` 并如实认定 `AREA_3` 为“低精度边缘锚点、保守关停属正确安全行为”（将 `P5_G0_5` 判定锚定于跨链 `|z| < 1.0` 一致性与三类负对照拦截，而不强制要求 1978 年 VSP 开启补偿），要么引入更高精度（`SE ≤ 2/1000`）的新公开陆地穿井 VSP 数据集。")
    L.append("")
    return "\n".join(L) + "\n", verdict


def audit_final(md: str, verdict: Dict[str, Any]) -> Tuple[int, List[str]]:
    errs: List[str] = []
    h_ok, h_cnt, h_mis = verify_frozen_hashes()
    if not h_ok:
        errs.append(f"Frozen PRE_RUN_HASHES failed: {h_mis}")
    if verdict["passed_count"] != 4 or verdict["stage1_unlocked"] is not False:
        errs.append(f"Unexpected verdict tamper: {verdict['passed_count']}, {verdict['stage1_unlocked']}")
    wp01 = json.loads((V2_ROOT / "results/wp01_v2_confirm.json").read_text(encoding="utf-8"))
    all_cases = sorted(set(r["case"] for r in wp01["rows"]))
    miss = [c for c in all_cases if f"`{c}`" not in md]
    if miss:
        errs.append(f"Omitted WP0-1 cases: {miss[:10]}")
    if md.count("反超主推 / 恶化项核查") < 11:
        errs.append(f"Too few check lines: {md.count('反超主推 / 恶化项核查')}")
    # Ensure ZERO red-team prose contradictions remain!
    for bad_phrase in (
        "（≤4.0 上限）",
        "唯一达标",
        "开启融合补偿（`1000/Q = 0.000`）",
        "满足 Stage 1 解锁条件",
        "— ± 22.22",
        "颠覆性",
        "重大突破",
        "完美解决",
        "全面领先",
        "绝对优势",
        "彻底攻克",
        "碾压",
        "完胜",
    ):
        if bad_phrase in md:
            errs.append(f"Forbidden/contradictory phrase present: '{bad_phrase}'")
    # Verify exact key numbers from untouched JSONs appear verbatim
    for tok in ("+0.00911", "+0.00701", "+7.611", "4.071", "0.870", "2.07e-12", "0.1340", "1.000000×", "+5.236 ± 22.224", "-26.68"):
        if tok not in md:
            errs.append(f"Required forensic number missing: '{tok}'")
    return len(errs), errs


def main():
    md, verdict = build_final_report()
    n_err, errs = audit_final(md, verdict)
    assert n_err == 0, f"FINAL_AUDIT_ERRORS={n_err}: {errs}"
    (V2_ROOT / "RESULTS_ZH.md").write_text(md, encoding="utf-8")
    (WORK_ROOT / "P5_GATE0_V2_RESULTS_20261215_ZH.md").write_text(md, encoding="utf-8")
    print(f"FINALIZED Gate-0 v2 RESULTS_ZH.md & mirror | FROZEN_HASHES=16/16 MATCH | VERDICT=4/6 PASS (FAIL: P5_G0_2, P5_G0_5) | FINAL_AUDIT_ERRORS={n_err}")


if __name__ == "__main__":
    main()
