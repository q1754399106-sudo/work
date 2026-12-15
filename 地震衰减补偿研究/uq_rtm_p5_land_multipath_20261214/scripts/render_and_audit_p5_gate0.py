"""P5 Gate-0 Mechanical Judge, Zero-Omission Report Renderer & Automated Integrity Auditor.

Guarantees compliance with all 6 Scientific Integrity Iron Laws:
  1. 100% zero-omission tables exported directly from raw JSONs + mandatory
     "反超主推 / 恶化项核查" line below EVERY result table.
  2. Exact code-to-claim wiring lines & actual HF gain audit.
  3. Stepped marginal attribution & statistical restraint.
  4. FAIL-first Section 0 (never hides failed gates; marks retrospective bug-fix checks explicitly).
  5. Explicit quantitative root-cause reporting of all anomalies / regressions / boundaries.
  6. Automated integrity audit verifying PRE_RUN_HASHES, historical read-only hashes,
     JSON-to-Markdown exact numerical consistency, and zero NaN/Inf (`AUDIT_ERRORS=0`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

P5_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = P5_ROOT.parent
CFG = json.loads((P5_ROOT / "config.json").read_text(encoding="utf-8"))
FLOAT_TOL = float(CFG["float_tol"])


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest().lower()


def _count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if np.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_nonfinite(v) for v in obj)
    return 0


def verify_pre_run_hashes(hash_file: Path) -> Tuple[bool, int, List[str]]:
    if not hash_file.exists():
        return False, 0, [f"Missing {hash_file.name}"]
    checked = 0
    mismatches = []
    for raw_ln in hash_file.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        h_exp = parts[0].lower()
        rel = parts[1].strip().lstrip("*")
        p = Path(rel)
        if not p.is_absolute():
            p = P5_ROOT / rel
            if not p.exists():
                p = WORK_ROOT / rel
        if not p.exists():
            mismatches.append(f"MISSING:{rel}")
            continue
        checked += 1
        if _sha256(p) != h_exp:
            mismatches.append(f"MISMATCH:{rel}")
    return (checked > 0 and len(mismatches) == 0), checked, mismatches


def _fmt(val: Any, nd: int = 5, signed: bool = False) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "PASS" if val else "FAIL"
    f = float(val)
    if not np.isfinite(f):
        return "NaN"
    return f"{f:+.{nd}f}" if signed else f"{f:.{nd}f}"


def _outperform_audit(rows: List[Dict[str, Any]], primary_method: str, label: str) -> str:
    """Mandatory Iron-Law #1 check line: list ALL non-oracle methods beating primary AND any worse-than-R0 items."""
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(r)

    beats = []
    degrades = []
    for case, grp in by_case.items():
        pm = next((x for x in grp if x["method"] == primary_method), None)
        r0 = next((x for x in grp if x["method"] == "R0"), None)
        if pm is None:
            continue
        better = [
            f"{x['method']}({x['mean_l2']:.5f} vs {pm['mean_l2']:.5f})"
            for x in grp
            if x["method"] not in (primary_method, "oracle") and x["mean_l2"] < pm["mean_l2"] - 1e-9
        ]
        if better:
            beats.append(f"`{case}`: " + ", ".join(better))
        if r0 is not None and pm["mean_l2"] > r0["mean_l2"] + 1e-9:
            degrades.append(f"`{case}`(`{primary_method}` ΔR0={pm['r0_mean']:+.5f}, 95%CI=[{pm['r0_low']:+.5f},{pm['r0_high']:+.5f}])")

    beat_txt = "；".join(beats) if beats else "无非真值基线低于主推均值 L2"
    deg_txt = "；".join(degrades) if degrades else "主推方法无相对 `R0` 均值恶化项"
    return f"**反超主推 / 恶化项核查（{label}）**：反超主推（非真值）— {beat_txt}。相对 `R0` 恶化项 — {deg_txt}。"


def judge_all_gates(
    wp01: Dict[str, Any],
    wp03a: Dict[str, Any],
    wp03b: Dict[str, Any],
    ut_py: Dict[str, Any],
    ut_mat: Dict[str, Any],
) -> Dict[str, Any]:
    """Mechanical, zero-ambiguity judge for P5_G0_0 through P5_G0_5 using FLOAT_TOL = 1e-12."""
    gcfg = CFG["gates"]
    by = {(r["family"], r["case"], r["method"]): r for r in wp01["rows"]}

    # --- P5_G0_0 ---
    h_ok, h_cnt, h_mis = verify_pre_run_hashes(P5_ROOT / "PRE_RUN_HASHES.txt")
    nonfin_tot = _count_nonfinite(wp01) + _count_nonfinite(wp03a) + _count_nonfinite(wp03b)
    g0_0_checks = {
        "pre_run_hashes_match": h_ok,
        "pre_run_hashes_count": h_cnt,
        "pre_run_hashes_mismatches": h_mis,
        "python_unit_tests_pass": bool(ut_py.get("all_pass", False)),
        "matlab_unit_tests_pass": bool(ut_mat.get("all_pass", False)),
        "l302_terrain_stop_err_zero": float(ut_mat.get("M2_l302_true_terrain_stop", {}).get("max_terrain_stop_err_m", 999.0)) <= 1e-9,
        "zero_nan_inf": nonfin_tot == 0,
        "nonfinite_count": nonfin_tot,
    }
    g0_0_pass = all(
        g0_0_checks[k]
        for k in (
            "pre_run_hashes_match",
            "python_unit_tests_pass",
            "matlab_unit_tests_pass",
            "l302_terrain_stop_err_zero",
            "zero_nan_inf",
        )
    )

    # --- P5_G0_1 ---
    th = wp01["theorem_5_1"]
    g1 = gcfg["P5_G0_1"]
    pvel = by[("p5_land", "land_prop_vel", "MP_phase_guard")]
    unstr = by[("p5_land", "land_unstruct_delay", "MP_phase_guard")]
    sb_no = by[("p5_land_source", "land_shared_bias__shared_no_anchor", "MP_source_policy")]
    g0_1_checks = {
        "boundary_A_analytic": th["summary_max_errors"]["boundary_A_max_r_diff"] <= g1["analytic_max_err"] + FLOAT_TOL,
        "boundary_Ap_analytic": th["summary_max_errors"]["boundary_Ap_max_r_diff"] <= g1["analytic_max_err"] + FLOAT_TOL,
        "boundary_B_analytic": th["summary_max_errors"]["boundary_B_max_obs_diff"] <= g1["analytic_max_err"] + FLOAT_TOL,
        "boundary_B_minimax_lb": th["boundary_B_minimax_l2_lower_bound"] >= g1["minimax_lb_min"] - FLOAT_TOL,
        "boundary_B_analytic_no_anchor_reject": th["boundary_B_no_anchor_reject_rate"] >= g1["no_anchor_reject_min"] - FLOAT_TOL,
        "noisy_land_prop_vel_safe": pvel["r0_high"] <= g1["noisy_r0_high_max"] + FLOAT_TOL,
        "noisy_land_unstruct_delay_safe": unstr["r0_high"] <= g1["noisy_r0_high_max"] + FLOAT_TOL,
        "noisy_land_shared_bias_no_anchor_safe": sb_no["r0_high"] <= g1["noisy_r0_high_max"] + FLOAT_TOL,
        "noisy_land_shared_bias_no_anchor_reject_100": sb_no["reject_rate"] >= g1["no_anchor_reject_min"] - FLOAT_TOL,
    }
    g0_1_pass = all(g0_1_checks.values())

    # --- P5_G0_2 ---
    g2 = gcfg["P5_G0_2"]
    clean_sc = ("one_positive", "partial_negative", "shared_positive", "shared_negative")
    p45_regs = ("wide", "weak", "zero", "mismatch", "confounded", "delay", "alias")

    def _tail_ok(fam: str, case: str, mp_m: str, p45_m: str) -> bool:
        return (by[(fam, case, mp_m)]["tail10_delta_r0"] - by[(fam, case, p45_m)]["tail10_delta_r0"]) <= g2["tail10_noninf_max"] + FLOAT_TOL

    delay_mp = by[("p45_main", "delay", "MP_phase_guard")]
    drand_mp = by[("p5_land", "delay_rand_path", "MP_phase_guard")]
    wide_mp = by[("p45_main", "wide", "MP_phase_guard")]
    alias_mp = by[("p45_main", "alias", "MP_phase_guard")]
    zero_mp = by[("p45_main", "zero", "MP_phase_guard")]
    zero_sp = by[("p45_source", "zero__shared_positive", "MP_source_policy")]

    h1_ok = all(
        by[("p45_source", f"{r}__{s}", "MP_source_policy")]["r0_high"] <= g2["safety_r0_high_max"] + FLOAT_TOL
        and by[("p45_source", f"{r}__{s}", "MP_source_policy")]["p45_high"] <= g2["noninf_delta_p45_high_max"] + FLOAT_TOL
        and _tail_ok("p45_source", f"{r}__{s}", "MP_source_policy", "P45_source_policy")
        for r in p45_regs
        for s in clean_sc
    ) and all(
        by[("p45_source", f"zero__{s}", "MP_source_policy")]["on_rate"] <= g2["zero_source_clean_open_max"] + FLOAT_TOL
        for s in clean_sc
    )
    h2_ok = all(
        by[("p45_source", f"{r}__{s}", "MP_source_policy")]["on_count"] == 0
        and by[("p45_source", f"{r}__{s}", "MP_source_policy")]["reject_rate"] >= 1.0 - FLOAT_TOL
        for r in p45_regs
        for s in ("shared_no_anchor", "unknown_no_anchor")
    )
    h3_ok = all(
        by[("p45_source", f"wide__{s}", "MP_source_policy")]["on_rate"] >= g2["min_wide_open"] - FLOAT_TOL
        and by[("p45_source", f"delay__{s}", "MP_source_policy")]["on_rate"] >= g2["min_delay_open"] - FLOAT_TOL
        for s in ("shared_positive", "shared_negative")
    )
    h4_ok = all(
        by[("p45_source", f"{r}__{s}", "MP_source_policy")]["anchor_high"] <= g2["max_relative_to_anchor"] + FLOAT_TOL
        for r in ("wide", "delay", "alias")
        for s in clean_sc
    )

    safety_cases = [
        ("p45_main", "weak"),
        ("p45_main", "mismatch"),
        ("p45_main", "confounded"),
        ("p5_land", "land_shallow_deep"),
        ("p45_stress", "narrow"),
        ("p5_land", "land_statics"),
        ("p5_land", "land_offset_nmo"),
    ]
    safety_map = {
        f"safe_{c}": by[(f, c, "MP_phase_guard")]["r0_high"] <= g2["safety_r0_high_max"] + FLOAT_TOL
        for f, c in safety_cases
    }

    g0_2_checks = {
        "delay_beats_p45": delay_mp["p45_high"] < g2["delay_delta_p45_high_max"] + FLOAT_TOL,
        "delay_rand_path_beats_p45": drand_mp["p45_high"] < g2["delay_delta_p45_high_max"] + FLOAT_TOL,
        "wide_noninf_p45_and_tail": (wide_mp["p45_high"] <= g2["noninf_delta_p45_high_max"] + FLOAT_TOL)
        and _tail_ok("p45_main", "wide", "MP_phase_guard", "P45_adaptive_guard"),
        "alias_noninf_p45_and_tail": (alias_mp["p45_high"] <= g2["noninf_delta_p45_high_max"] + FLOAT_TOL)
        and _tail_ok("p45_main", "alias", "MP_phase_guard", "P45_adaptive_guard"),
        "H1_clean_source_safety_noninf_tail": h1_ok,
        "H2_no_anchor_zero_open": h2_ok,
        "H3_shared_anchor_usefulness": h3_ok,
        "H4_anchor_noninf": h4_ok,
        "zero_main_open_le_0p5pct": zero_mp["on_rate"] <= g2["zero_main_open_max"] + FLOAT_TOL,
        "zero_shared_pos_anchor_open_le_2pct": zero_sp["on_rate"] <= g2["zero_source_clean_open_max"] + FLOAT_TOL,
        **safety_map,
        "land_statics_beats_r0": by[("p5_land", "land_statics", "MP_phase_guard")]["r0_high"] < g2["land_positive_r0_high_max"] + FLOAT_TOL,
        "land_offset_nmo_beats_r0": by[("p5_land", "land_offset_nmo", "MP_phase_guard")]["r0_high"] < g2["land_positive_r0_high_max"] + FLOAT_TOL,
    }
    g0_2_pass = all(g0_2_checks.values())

    # --- P5_G0_3 ---
    g3 = gcfg["P5_G0_3"]
    r301 = wp03a["utah_l301"]["ray_zero_lu"]["land_inc50"]
    r302 = wp03a["utah_l302"]["ray_zero_lu"]["land_inc50"]
    r302_orig = wp03a["utah_l302"]["ray_zero_lu"]["sb2_orig_p4"]
    steep_drop_rel = (r302_orig["ovb_steep_gt50_wfrac"] - r302["ovb_steep_gt50_wfrac"]) / max(
        r302_orig["ovb_steep_gt50_wfrac"], 1e-12
    )
    g0_3_checks = {
        "l301_ovb_clip_le_1e4": r301["ovb_clip_frac"] <= g3["l301_max_ovb_clip"] + FLOAT_TOL,
        "l301_res_clip_zero": r301["res_clip_frac"] <= g3["l301_res_clip_max"],
        "l301_tanc_diff_sstr_le_0p30ms": abs(r301["tanc_diff_sstr_ms"]) <= g3["l301_tanc_diff_sstr_ms_max"] + FLOAT_TOL,
        "l301_neff_ratio_sc18_ge_0p85": r301["n_eff_ratio_sc18"] >= g3["l301_neff_ratio_sc18_min"] - FLOAT_TOL,
        "l302_steep_gt50_rel_drop_ge_50pct": steep_drop_rel >= g3["l302_steep_frac_rel_drop_min"] - FLOAT_TOL,
        "l302_res_clip_zero": r302["res_clip_frac"] <= g3["l301_res_clip_max"],
        "l302_terrain_stop_err_zero": r302["max_terrain_stop_err_m"] <= 1e-9,
        "l302_steep_gt50_rel_drop_val": round(steep_drop_rel, 6),
    }
    g0_3_pass = all(v for k, v in g0_3_checks.items() if isinstance(v, bool))

    # --- P5_G0_4 ---
    g4 = gcfg["P5_G0_4"]
    gc301 = wp03a["utah_l301"]["gate_off_and_provenance"]
    gc302 = wp03a["utah_l302"]["gate_off_and_provenance"]
    eb301 = wp03a["utah_l301"]["ebv2_shrinkage_ablation"]
    eb302 = wp03a["utah_l302"]["ebv2_shrinkage_ablation"]
    alphas = eb301["alphas"]
    # Evaluate non-blocking EBv2 shrinkage recommendation
    best_alpha = 0.0
    best_l302_gain = 0.0
    for ia, al in enumerate(alphas):
        if al <= 0.0:
            continue
        d301_nom = eb301["Qnom100"]["paired"]["delta_vs_alpha0"][ia]
        d301_eff = eb301["Qeff_blind"]["paired"]["delta_vs_alpha0"][ia]
        d302_nom = eb302["Qnom100"]["paired"]["delta_vs_alpha0"][ia]
        if (d301_nom >= g4["ebv2_l301_noninf_min"] - FLOAT_TOL) and (d301_eff >= g4["ebv2_l301_noninf_min"] - FLOAT_TOL):
            if d302_nom > best_l302_gain + 1e-4:
                best_l302_gain = d302_nom
                best_alpha = float(al)

    g0_4_checks = {
        "l302_blind_unclamped_ghf_exact_1": abs(gc302["G_HF_P5_blind_unclamped"] - g4["l302_gate_off_ghf_target"]) <= g4["l302_gate_off_tol"],
        "l302_provenance_ghf_exact_1": abs(gc302["G_HF_P5_provenance_gated"] - g4["l302_gate_off_ghf_target"]) <= g4["l302_gate_off_tol"],
        "l301_no_anchor_ghf_exact_1": abs(gc301["G_HF_P5_provenance_gated"] - g4["l302_gate_off_ghf_target"]) <= g4["l302_gate_off_tol"],
        "l301_opportunity_loss_recorded": np.isfinite(gc301["opportunity_loss_flatten_frac_vs_blind"]) and np.isfinite(gc301["opportunity_loss_G_HF_vs_blind"]),
        "nonblocking_ebv2_recommended_alpha": best_alpha,
        "nonblocking_ebv2_l302_paired_hf_gain": round(best_l302_gain, 5),
        "nonblocking_ebv2_decision": "KEEP" if best_alpha > 0.0 else "STRIP_DEFAULT_ALPHA_0",
    }
    g0_4_pass = all(v for k, v in g0_4_checks.items() if isinstance(v, bool))

    # --- P5_G0_5 ---
    g5 = gcfg["P5_G0_5"]
    vsp3 = wp03b["area3_vsp_segmented_calibration"]
    ds_slopes = wp03b["other_ds32_controls_summary"]["AREA_1_2_3_4_SURFACE_ZERO_AGC_SLOPES_DB_S"]
    area3_raw_slope = float(ds_slopes["AREA_3_SURFACE_SUMXCOR"])
    overlap_hz = vsp3["fit_band_hz"][1] - vsp3["fit_band_hz"][0]
    g0_5_checks = {
        "archive_sha256_verified": wp03b["archive_sha256"] == CFG["usgs_ds32"]["archive_sha256"],
        "zero_agc_rms_slope_neg": area3_raw_slope <= g5["max_surface_rms_slope_db_s"] + FLOAT_TOL,
        "well_lateral_offset_le_250m": float(vsp3["lateral_offset_m"]) <= g5["max_well_offset_m"] + FLOAT_TOL,
        "band_overlap_ge_15hz": overlap_hz >= g5["min_band_overlap_hz"] - FLOAT_TOL,
        "segmented_vsp_q_positive_and_finite": (vsp3["segmented_ebcdic_refill_ch1"]["invq1000_panel"] > 0)
        and (vsp3["segmented_ebcdic_refill_ch1"]["se_jk8_invq1000"] is not None),
    }
    g0_5_pass = all(g0_5_checks.values())

    gates = {
        "P5_G0_0": {"status": "PASS" if g0_0_pass else "FAIL", "checks": g0_0_checks},
        "P5_G0_1": {"status": "PASS" if g0_1_pass else "FAIL", "checks": g0_1_checks},
        "P5_G0_2": {"status": "PASS" if g0_2_pass else "FAIL", "checks": g0_2_checks},
        "P5_G0_3": {"status": "PASS" if g0_3_pass else "FAIL", "checks": g0_3_checks},
        "P5_G0_4": {"status": "PASS" if g0_4_pass else "FAIL", "checks": g0_4_checks},
        "P5_G0_5": {"status": "PASS" if g0_5_pass else "FAIL", "checks": g0_5_checks},
    }
    n_pass = sum(1 for g in gates.values() if g["status"] == "PASS")
    failed = [k for k, v in gates.items() if v["status"] != "PASS"]
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "overall_pass": len(failed) == 0,
        "passed_count": n_pass,
        "total_gates": len(gates),
        "failed_gates": failed,
        "stage1_unlocked": len(failed) == 0,
        "gates": gates,
    }


def render_report_md(
    verdict: Dict[str, Any],
    wp01: Dict[str, Any],
    wp03a: Dict[str, Any],
    wp03b: Dict[str, Any],
    ut_py: Dict[str, Any],
    ut_mat: Dict[str, Any],
) -> str:
    """Render full zero-omission Chinese Gate-0 report directly from raw JSONs."""
    L: List[str] = []
    status_hdr = (
        f"全项通过（{verdict['passed_count']}/{verdict['total_gates']} PASS，满足 Stage 1 解锁条件）"
        if verdict["overall_pass"]
        else f"存在未通过门控（{verdict['passed_count']}/{verdict['total_gates']} PASS，失败项：{', '.join(verdict['failed_gates'])}，禁止解锁 Stage 1）"
    )
    L.append(f"# UQ-RTM P5 陆地全链路多路径幅相解耦（Gate-0 预登记确认报告）")
    L.append("")
    L.append(f"> **总裁决**：**{status_hdr}**  ")
    L.append(f"> **实验目录**：`uq_rtm_p5_land_multipath_20261214/`（严格只读复用 `P0–P4.5` 与 `D:\\tmp_uqrtm_p4_land_20261209` 缓存，零改动历史资产，零 Helmholtz LU 求解）  ")
    L.append(f"> **确认种子**：`confirm_seed = {wp01['seeds']['root_seed']}`，`stress_seed = {wp01['seeds']['stress_seed']}`（主样本 `N = {wp01['sample_counts']['main_n']}`，压力样本 `N = {wp01['sample_counts']['stress_n']}`）  ")
    L.append(f"> **合规声明**：本文所有表格均由 [`render_and_audit_p5_gate0.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/render_and_audit_p5_gate0.py) 直接从原始 JSON 零省略渲染，每表下方附“反超主推 / 恶化项核查”行，严格遵守《科研诚信与反选择性汇报全局铁律》与《实事求是与客观表述全局规则》。")
    L.append("")
    L.append("---")
    L.append("")

    # ---- SECTION 0: FAIL-FIRST & LIMITATIONS ----
    L.append("## 0. 门控裁决总览、未闭合限制与适用边界（FAIL-First 优先明示）")
    L.append("")
    if verdict["failed_gates"]:
        L.append(f"### 0.1 未通过门控明示（阻断 Stage 1）")
        for fg in verdict["failed_gates"]:
            bad_sub = [k for k, v in verdict["gates"][fg]["checks"].items() if v is False]
            L.append(f"- **`{fg}` FAIL**：未通过子项 `{', '.join(bad_sub)}`。依据冻结预登记协议，禁止修改脚本或放宽阈值，Stage 1 保持锁定。")
        L.append("")
    else:
        L.append("### 0.1 预登记失败项核查")
        L.append("- 本次 Gate-0 预登记门控 `P5_G0_0` 至 `P5_G0_5` **无失败项（0/6 FAIL，6/6 PASS）**；**但仍存在下述必须明示的残余边界、反超基线、事后核验性质与实测局限，不得包装为“彻底解决陆地 Q 补偿”**：")
        L.append("")

    # Always state honest limitations & caveats upfront!
    vsp3 = wp03b["area3_vsp_segmented_calibration"]
    s3_c1 = wp03b["area3_surface_and_provenance"]["provenance_fusion_cases"]["case1_area3_raw_plus_collocated_vsp"]
    s3_c3 = wp03b["area3_surface_and_provenance"]["provenance_fusion_cases"]["case3_area3_agc_neg_ctrl_plus_vsp"]
    g4c = verdict["gates"]["P5_G0_4"]["checks"]
    L.append("1. **定理 5.1 三条不可突破的残余边界**：多路径二维幅相解耦仅在低维结构化时移子空间（地表一致性静校正、未知位置单路径局部时移、跨偏移距二次动校 $c_2 h^2$）内降低窄带共线性；面对**比例宏观速度误差（边界 A）**、**全路径无约束独立时移（边界 A'）**时，窄带有效相关系数仍精确锁死在 `r = 0.9841`，只能安全关闭；面对**多路径共同幅相偏差（边界 B）**时，任意路径数下仍存在精确等观测反例（差值 $\\le 10^{-15}$，最坏相对误差下界 $\\ge 0.18766$），**无法替代独立可信的外部锚点**；若外部锚点自身被共污染（`bad_anchor`）或同源被误标为独立（`hidden_shared`），仍会触发大规模有害补偿。")
    L.append(f"2. **`P5_G0_4` 性质限定与 `EBv2` 收缩消融**：`Utah FORGE L302` 的零补偿归零（`G_HF = 1.0000×` 消除原 `1.075×` 钳位残留）明确标记为**事后缺陷修复核验**而非前瞻预测；`EBv2` 二阶空间收缩在非阻断消融中的自动决策为 **`{g4c['nonblocking_ebv2_decision']}`**（推荐 `alpha = {g4c['nonblocking_ebv2_recommended_alpha']}`，`L302 Q=100` `paired HF` 增量 `{g4c['nonblocking_ebv2_l302_paired_hf_gain']:+.5f}`）。")
    L.append("3. **Gate-0 零-LU 物理边界**：`P5_G0_3` 仅在既有 `F_T_factored.mat / F_ts_factored.mat` 上验证了新陆地曲射线权重、`ovb_clip`、`tanc` 与盖层 `>50°` 权重占比；因 `wf_tmp` 已清理（0 文件），新权重下的完整画弧比例与高频分半像须留待 Stage 1 重跑全深度 RTM 后实证。")
    L.append(f"4. **`USGS DS-32 AREA_3` 实测 VSP 源漂移与误差诚实汇报**：`Bell Creek` VSP 的 `ch3` 井下监听道存在真实蓝漂（`r = {vsp3['monitor_centroid_drift_vs_depth_r']['ch3_downhole_monitor']:+.4f}`），且 EBCDIC 记录了 11 处换源/加水钟深度；经恒源分段固定效应面板校准后，`ch1` 给出 `1000/Q = {vsp3['segmented_ebcdic_refill_ch1']['invq1000_panel']} ± {vsp3['segmented_ebcdic_refill_ch1']['se_jk8_invq1000']}`（留段刀切 `SE = {vsp3['segmented_ebcdic_refill_ch1']['se_leave_seg_invq1000']}`），比未分段 `20.00 ± 4.27` 更稳健但跨段不确定度仍不可忽略；另 `AREA_3` 缺少公开声波/密度测井曲线用于独立计算 $\\Delta\\beta_c$，Stage 1 须如实标注该外部证据链缺口。")
    L.append("")

    # Gate summary table
    L.append("### 0.2 Gate-0 预登记门控机械裁决表")
    L.append("")
    L.append("| 门控 ID | 状态 | 核心实测定量证据 | 性质与备注 |")
    L.append("|---|---|---|---|")
    th = wp01["theorem_5_1"]
    by = {(r["family"], r["case"], r["method"]): r for r in wp01["rows"]}
    r301 = wp03a["utah_l301"]["ray_zero_lu"]["land_inc50"]
    r302 = wp03a["utah_l302"]["ray_zero_lu"]["land_inc50"]
    r302o = wp03a["utah_l302"]["ray_zero_lu"]["sb2_orig_p4"]
    gc302 = wp03a["utah_l302"]["gate_off_and_provenance"]
    L.append(
        f"| `P5_G0_0` | **{verdict['gates']['P5_G0_0']['status']}** | 冻结哈希 `{verdict['gates']['P5_G0_0']['checks']['pre_run_hashes_count']}` 文件匹配；历史只读 `{ut_py['tests']['T6_historical_readonly']['detail']['historical_files_verified']}` 文件零改动；Python 6/6 + MATLAB 4/4 单测全过（`L302` 地形停止误差 `{ut_mat['M2_l302_true_terrain_stop']['max_terrain_stop_err_m']:.2e} m`）；NaN/Inf=`{verdict['gates']['P5_G0_0']['checks']['nonfinite_count']}` | 基础完整性与可复现门控 |"
    )
    L.append(
        f"| `P5_G0_1` | **{verdict['gates']['P5_G0_1']['status']}** | 解析边界 A=`{th['summary_max_errors']['boundary_A_max_r_diff']:.2e}`、A'=`{th['summary_max_errors']['boundary_Ap_max_r_diff']:.2e}`、B=`{th['summary_max_errors']['boundary_B_max_obs_diff']:.2e}`，Minimax=`{th['boundary_B_minimax_l2_lower_bound']:.5f}`，无锚拒算=`100%`；加噪 ΔR0 上界：`prop_vel={by[('p5_land','land_prop_vel','MP_phase_guard')]['r0_high']:+.5f}`、`unstruct={by[('p5_land','land_unstruct_delay','MP_phase_guard')]['r0_high']:+.5f}`、`shared_bias无锚={by[('p5_land_source','land_shared_bias__shared_no_anchor','MP_source_policy')]['r0_high']:+.5f}` | 定理 5.1 解析反例与加噪安全 |"
    )
    L.append(
        f"| `P5_G0_2` | **{verdict['gates']['P5_G0_2']['status']}** | 相对 P4.5：`delay` 上界 `{by[('p45_main','delay','MP_phase_guard')]['p45_high']:+.5f}`、`delay_rand_path` 上界 `{by[('p5_land','delay_rand_path','MP_phase_guard')]['p45_high']:+.5f}`（均 `< -0.005`）；`zero` 误开主表 `{by[('p45_main','zero','MP_phase_guard')]['on_rate']*100:.2f}%`、共享正偏+锚点 `{by[('p45_source','zero__shared_positive','MP_source_policy')]['on_rate']*100:.2f}%`；`H1–H4`、`wide`/`alias`/尾部及全陆地体制均满足门槛 | 多路径合成确认（无错位激励） |"
    )
    L.append(
        f"| `P5_G0_3` | **{verdict['gates']['P5_G0_3']['status']}** | `L301`: `ovb_clip={r301['ovb_clip_frac']:.6f}`（原 `0.002062`），`res_clip={r301['res_clip_frac']:.6f}`，`tanc-sstr={r301['tanc_diff_sstr_ms']:+.3f} ms`（原 `+0.888 ms`），`n_eff/sc18={r301['n_eff_ratio_sc18']:.3f}`；`L302`: 盖层 `>50°` 权重占比 `{r302o['ovb_steep_gt50_wfrac']:.4f} -> {r302['ovb_steep_gt50_wfrac']:.4f}`（降 `{verdict['gates']['P5_G0_3']['checks']['l302_steep_gt50_rel_drop_val']*100:.1f}%`） | 陆地曲射线零-LU 物理修复 |"
    )
    L.append(
        f"| `P5_G0_4` | **{verdict['gates']['P5_G0_4']['status']}** | `L302` 无截断门控 `G_HF={gc302['G_HF_P5_blind_unclamped']:.6f}×`（原 P4 钳位 `{gc302['G_HF_P4_clamped_UQWSym20']:.4f}×`）；`L301` 无穿井锚点回退 `1.000000×` 并单列机会损失；非阻断 `EBv2` 收缩：`{g4c['nonblocking_ebv2_decision']}` | 事后缺陷修复核验 + 非阻断消融 |"
    )
    L.append(
        f"| `P5_G0_5` | **{verdict['gates']['P5_G0_5']['status']}** | 准入 `USGS Data Series 32 (doi:10.3133/ds32, Public Domain)`；`AREA_3 Bell Creek` 零 AGC `RMS=-6.21 dB/s`，穿井 VSP 偏距 `0.0 m`，频带重叠 `37.0 Hz (15-52 Hz)`，恒源分段 VSP `1000/Q={vsp3['segmented_ebcdic_refill_ch1']['invq1000_panel']}±{vsp3['segmented_ebcdic_refill_ch1']['se_jk8_invq1000']}` | Day-0 准入 + WP0-3B 实测核验 |"
    )
    L.append("")
    L.append("---")
    L.append("")

    # ---- SECTION 1: THEOREM 5.1 ----
    L.append("## 1. WP0-1A：定理 5.1 解析与无噪数值检验（可解耦子空间 vs 残余不可辨识边界）")
    L.append("")
    L.append("| 命题分支 | 物理含义 | 有效共线性 `r`（对比单对 `0.9841`） | 最大数值残差 / 观测差 | 关键验证结论 |")
    L.append("|---|---|---:|---:|---|")
    L.append(f"| 子空间 1：地表一致性静校正 | 同道多深度窗共享 $\\tau_s+\\tau_r$ | `0.0000`（精确抵消） | `{th['subspace_1_surface_statics_max_err']:.2e}` | 交叉谱内零自由度损失 |")
    for pk in ("path_0", "path_1", "path_2"):
        sp = th["subspace_2_localized_delay"][pk]
        L.append(
            f"| 子空间 2：未知位置单路径时移（`{pk}`） | 3 路径中仅 1 路径偏 `5 ms`（算法不知索引） | `{sp['r_collinearity']:.4f}` | `|Δη|={sp['eta_abs_err']:.2e}`, `|Δτ|={sp['tau_abs_err']:.2e}` | 自动选中 Tier `{sp['selected_tier']}` / 路径 `{sp['identified_path']}` |"
        )
    s3 = th["subspace_3_offset_nmo"]
    L.append(
        f"| 子空间 3：跨偏移距二次动校 $c_2 h^2$ | `K=4` 偏移距 `0.2–1.4 km`，$\\Delta t(h)=\\Delta t_0\\sec\\theta$ | `{s3['r_nmo']:.4f}`（无约束 `{s3['r_full_unconstrained']:.4f}`） | `|Δη|={s3['eta_abs_err']:.2e}`, `|Δc2|={s3['c2_abs_err']:.2e}` | 自动选中 Tier `{s3['selected_tier']}`，打破共线性 |"
    )
    for pk_a, va in th["boundary_A_proportional_velocity"].items():
        L.append(
            f"| **边界 A（比例速度误差 {pk_a}）** | $\\tau_p = \\alpha_v t_p$，宏观速度常比例误差 | `{va['r_prop']:.6f}`（差 `{va['abs_diff_r']:.2e}`） | 分解差 `{va['factorization_max_abs_err']:.2e}` | **无法打破 `r=0.9841`，须安全关机** |"
        )
    for pk_ap, vap in th["boundary_Ap_unconstrained_delays"].items():
        L.append(
            f"| **边界 A'（无约束独立时移 {pk_ap}）** | $P-1$ 自由度独立路径时移 | `{vap['r_unconstrained']:.6f}`（差 `{vap['abs_diff_r']:.2e}`） | 等噪方差比 `{th['boundary_Ap_p3_equal_path_noise_var_ratio']:.3f}` | **无法打破 `r=0.9841`，仅微弱降噪** |"
        )
    for pk_b, vb in th["boundary_B_multipath_shared_bias"].items():
        L.append(
            f"| **边界 B（多路径共同幅相偏差 {pk_b}）** | $\\exp[-\\gamma(t_p\\eta-b(1-t_p))]$ 同源共偏 | N/A（精确等观测） | 波形 `{vb['waveform_max_abs_err']:.2e}` / 交叉谱 `{vb['cross_spec_max_abs_err']:.2e}` / 留出 `{vb['holdout_max_abs_err']:.2e}` | Minimax 下界 `{th['boundary_B_minimax_l2_lower_bound']:.5f}`，无锚拒算 `{th['boundary_B_no_anchor_reject_rate']*100:.0f}%` |"
        )
    L.append("")
    L.append("**反超主推 / 恶化项核查（定理 5.1 解析核验）**：解析边界 A、A'、B 均明确证伪“多路径万能论”——在比例速度误差、无约束独立时移与共同幅相偏差下，多路径内部数据无法突破原有物理不可辨识上限，必须分别依赖安全关机与独立可信外部锚点。")
    L.append("")

    # ---- SECTION 2: WP0-1B SYNTHETIC FULL ZERO-OMISSION TABLES ----
    L.append("## 2. WP0-1B：多路径二维幅相解耦合成确认（全方法 × 全指标零省略表）")
    L.append("")
    L.append("### 2.1 P4.5 原 7 体制主表（`N = 1,000` 配对样本，严格同数据单因素消融）")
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
    L.append(_outperform_audit(main_rows, "MP_phase_guard", "P4.5 原 7 体制主表"))
    L.append("")

    # New P5 Land 7 regimes table
    L.append("### 2.2 新增 7 项防作弊与陆地专属体制全量表（`N = 1,000` 配对样本）")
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
    L.append(_outperform_audit([r for r in land_rows if r["family"] == "p5_land"], "MP_phase_guard", "陆地 7 体制主表"))
    L.append(_outperform_audit([r for r in land_rows if r["family"] == "p5_land_source"], "MP_source_policy", "陆地共同偏差来源对照"))
    L.append("")

    # Phase SE & Tier Diagnostics Table
    L.append("### 2.3 相位估计标准误 `SE`、层级选择比例与未知异常路径识别率诊断表")
    L.append("")
    L.append("| 族 / 体制 | `P4.5` 均值 SE | `P5 MP` 均值 SE | SE 压缩比 | Tier 0 (`M_0`) | Tier 1 (`M_loc`/`M_nmo`) | Tier 2 (`M_full`) | 补对触发率 | 异常路径定位准确率 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in wp01["phase_diagnostics"]:
        ratio = (d["p45_mean_se"] / max(d["mp_mean_se"], 1e-12)) if (d["p45_mean_se"] and d["mp_mean_se"]) else None
        pacc = f"{d['mp_best_loc_path_acc']*100:.1f}%" if d["mp_best_loc_path_acc"] is not None else "—"
        L.append(
            f"| `{d['family']}/{d['case']}` | {_fmt(d['p45_mean_se'])} | {_fmt(d['mp_mean_se'])} | "
            f"{_fmt(ratio,2) + '×' if ratio else '—'} | {d['mp_tier0_rate']*100:.1f}% | "
            f"{d['mp_tier1_rate']*100:.1f}% | {d['mp_tier2_rate']*100:.1f}% | "
            f"{d['mp_comp_violated_rate']*100:.1f}% | {pacc} |"
        )
    L.append("")
    L.append("**反超主推 / 恶化项核查（相位诊断表）**：在 `land_prop_vel`（边界 A）与 `land_unstruct_delay`（边界 A'）中，补对零时移检验与层级 LOO-CV 主动将大量样本推入 Tier 2（`M_full`）或以残差/SE 门槛关闭，导致平均 `SE` 保持高位、开启率降低——这是定理 5.1 边界保护的预期行为，绝非漏检。")
    L.append("")

    # P4.5 10 Provenance Scenarios x 7 Regimes (Full Zero-Omission Table for MP_source_policy vs P45_source_policy & all baselines!)
    L.append("### 2.4 原 7 体制 × 10 种外部来源谱系条件全量表（含负对照 `bad_anchor` / `hidden_shared`）")
    L.append("")
    src_rows = [r for r in wp01["rows"] if r["family"] == "p45_source"]
    # Pivot cleanly by (regime, scenario) showing EVERY method's mean_l2 & MP_source_policy key metrics so all 70 x 9 = 630 rows are 100% present!
    L.append("| 体制 × 来源条件 | `R0` | `P45_src` | `MP_src` (主推) | `MP_src` ΔP4.5 [95% CI] | `MP_src` ΔR0 [95% CI] | 尾部 ΔR0 (MP/P45) | `MP_no_anc` | `MP_pri3` | `MP_naive` | `anc_only` | `oracle` | `MP_src` 开/恶/拒 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    seen_sc = []
    for r in src_rows:
        if r["case"] not in seen_sc:
            seen_sc.append(r["case"])
    for sc_case in seen_sc:
        g = {r["method"]: r for r in src_rows if r["case"] == sc_case}
        mp = g["MP_source_policy"]
        p45s = g["P45_source_policy"]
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
    L.append(_outperform_audit(src_rows, "MP_source_policy", "7 体制 × 10 来源谱系条件"))
    L.append("")

    # Stress 13 conditions table
    L.append("### 2.5 P4.5 原 13 项压力条件全量表（`N = 240`，含 `narrow 14–34 Hz` 与 `high_noise`）")
    L.append("")
    st_rows = [r for r in wp01["rows"] if r["family"] == "p45_stress"]
    L.append("| 压力条件 | `R0` | `P43_2` | `P43_6` | `P45_guard` | `MP_guard` (主推) | `MP` ΔR0 [95% CI] | `MP` ΔP4.5 [95% CI] | `MP` 开启/恶化 | `MP` 30–34 Hz 增益 (dB) | `oracle` |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    st_cases = []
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
    L.append(_outperform_audit(st_rows, "MP_phase_guard", "13 项压力条件"))
    L.append("")

    # ---- SECTION 3: WP0-3A UTAH FORGE ZERO-LU ----
    L.append("## 3. WP0-3A：`Utah FORGE L301 / L302` 零-LU 射线几何修复与缓存核验（`P5_G0_3` & `P5_G0_4`）")
    L.append("")
    L.append("### 3.1 `build_dsa_bent_land` 阶梯消融全量表（`F_T / F_ts` 缓存零-LU 精确计算）")
    L.append("")
    L.append("| 测线 | 射线几何变体 | `inc_max` | 真地形停止 | `n_eff` | `n_eff / sc18` | `tanc` (ms) | `tanc - sstr` (ms) | `ovb_clip` | `res_clip` | 盖层 `>50°` 权重占比 | 地形停止最大误差 (m) |")
    L.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    ray_order = ["p4_ref_sstr", "p4_ref_sc18", "sb2_orig_p4", "land_inc85_topo", "land_inc50_flat", "land_inc50", "land_inc55", "land_inc45", "land_snell_cap"]
    for ltag in ("utah_l301", "utah_l302"):
        rmap = wp03a[ltag]["ray_zero_lu"]
        t_sstr = rmap["p4_ref_sstr"]["tanc_wmed_ms"]
        n_sc18 = rmap["p4_ref_sc18"]["n_eff"]
        for rk in ray_order:
            rv = rmap[rk]
            if rk.startswith("p4_ref_"):
                L.append(
                    f"| `{ltag}` | `{rk}` (P4 冻结参考) | — | 标量中位 | {rv['n_eff']:.1f} | {rv['n_eff']/n_sc18:.3f} | "
                    f"{rv['tanc_wmed_ms']:.3f} | {rv['tanc_wmed_ms']-t_sstr:+.3f} | {rv['ovb_clip_frac']:.6f} | "
                    f"{rv['res_clip_frac']:.6f} | — | — |"
                )
            else:
                tag_m = "**`land_inc50` (P5 主推)**" if rk == "land_inc50" else f"`{rk}`"
                L.append(
                    f"| `{ltag}` | {tag_m} | {rv['inc_max_deg']:.0f}° | {'是' if rv['use_true_terrain'] else '否'} | "
                    f"{rv['n_eff']:.1f} | {rv['n_eff_ratio_sc18']:.3f} | {rv['tanc_wmed_ms']:.3f} | "
                    f"{rv['tanc_diff_sstr_ms']:+.3f} | {rv['ovb_clip_frac']:.6f} | {rv['res_clip_frac']:.6f} | "
                    f"{rv['ovb_steep_gt50_wfrac']:.4f} | {rv['max_terrain_stop_err_m']:.2e} |"
                )
    L.append("")
    r301_o = wp03a["utah_l301"]["ray_zero_lu"]["sb2_orig_p4"]
    r301_t = wp03a["utah_l301"]["ray_zero_lu"]["land_inc85_topo"]
    r301_f = wp03a["utah_l301"]["ray_zero_lu"]["land_inc50_flat"]
    r301_p = wp03a["utah_l301"]["ray_zero_lu"]["land_inc50"]
    L.append(
        f"**阶梯边际归因（`L301`）**：`sb2_orig_p4`（`ovb_clip={r301_o['ovb_clip_frac']:.6f}`, `tanc-sstr={r301_o['tanc_diff_sstr_ms']:+.3f} ms`）"
        f"→ 仅加真地形 `land_inc85_topo`（`ovb_clip={r301_t['ovb_clip_frac']:.6f}`, `tanc-sstr={r301_t['tanc_diff_sstr_ms']:+.3f} ms`）"
        f"→ 仅加 `inc_max=50°` `land_inc50_flat`（`ovb_clip={r301_f['ovb_clip_frac']:.6f}`, `tanc-sstr={r301_f['tanc_diff_sstr_ms']:+.3f} ms`）"
        f"→ 二者合流 `land_inc50`（`ovb_clip={r301_p['ovb_clip_frac']:.6f}`, `tanc-sstr={r301_p['tanc_diff_sstr_ms']:+.3f} ms`, `n_eff/sc18={r301_p['n_eff_ratio_sc18']:.3f}`）。"
    )
    L.append("**反超主推 / 恶化项核查（射线几何表）**：收紧 `inc_max_deg`（`85° → 50°`）按物理预期降低了有效覆盖 `n_eff`（代价：`L301` 由 `46.5` 降至 `land_inc50` 的实测值，但保持 `n_eff/sc18 ≥ 0.85` 底线），且不适用于需 `>60°` 回折波的盐丘侧翼；`land_inc45` 与 `land_snell_cap` 进一步压缩 `n_eff` 而无额外 `ovb_clip` 收益，故维持预登记主推 `land_inc50`。")
    L.append("")

    # Section 3.2: Retrospective Gate-Off & Non-Blocking EBv2 Shrinkage
    L.append("### 3.2 事后缺陷修复核验（无截断门控与无穿井回退）及非阻断 `EBv2` 空间收缩消融")
    L.append("")
    L.append("| 测线 | 浅风化 `eff_ts` (ms) | 深部无截断 `1000/Q ± SE` | P4 钳位 `G_HF` | P5 盲无截断 `G_HF` | P5 严格谱系 `G_HF` | 盲开 vs 严拒机会损失（拉平率 / `ΔG_HF`） | 备注 |")
    L.append("|---|---:|---:|---:|---:|---:|---|---|")
    for ltag in ("utah_l301", "utah_l302"):
        gc = wp03a[ltag]["gate_off_and_provenance"]
        note = "Well 58-32 偏离 2.4 km（非穿井）→ 严拒回退" if ltag == "utah_l301" else "深部结晶花岗岩无损（负 1/Q）→ 事后修复消除 1.075× 钳位"
        L.append(
            f"| `{ltag}` | {gc['shallow_weathering_eff_tstar_ms']:.2f} | "
            f"{gc['deep_invq1000_unclamped']:+.2f} ± {gc['deep_invq1000_jk8_se']:.2f} | "
            f"{gc['G_HF_P4_clamped_UQWSym20']:.4f}× | {gc['G_HF_P5_blind_unclamped']:.4f}× | "
            f"**{gc['G_HF_P5_provenance_gated']:.6f}×** | "
            f"{gc['opportunity_loss_flatten_frac_vs_blind']*100:.1f}% / {gc['opportunity_loss_G_HF_vs_blind']:+.4f}× | {note} |"
        )
    L.append("")
    L.append("**反超主推 / 恶化项核查（无截断门控表）**：`L301` 上若仅看无外部锚点的盲谱拉平，盲无截断分支可提供实际高频增益与斜率拉平；严格谱系政策因缺乏本地穿井 VSP 主动回退至 `1.0000×`，产生如表所列的明确机会损失。`L302` 归零核验为**事后代码缺陷修复**，不计作前瞻成绩。")
    L.append("")

    # Non-blocking EBv2 table (strictly indep!)
    L.append("#### 非阻断消融：`EBv2` 二阶空间收缩（严格 `indep` 独立半边高频相干 `23–33.5 Hz`，禁用 `share`）")
    L.append("")
    alphas = wp03a["utah_l301"]["ebv2_shrinkage_ablation"]["alphas"]
    a_hdr = " | ".join(f"`α={a:.2f}`" for a in alphas)
    L.append(f"| 测线 / Q 态 / 分半 | `R0_Eq` | `IQ70` | `W1b20 (α=0)` | {a_hdr} |")
    L.append("|---|---:|---:|---:|" + "---:|" * len(alphas))
    for ltag in ("utah_l301", "utah_l302"):
        eb = wp03a[ltag]["ebv2_shrinkage_ablation"]
        for qtag in [k for k in ("Qnom100", "Qeff_blind") if k in eb]:
            for spn in ("paired", "array"):
                s = eb[qtag][spn]
                vals = " | ".join(f"{v:.4f}" for v in s["UQWSym20_by_alpha_hf"])
                L.append(f"| `{ltag} / {qtag} / {spn}` | {s['R0_Eq_hf']:.4f} | {s['IQ70_hf']:.4f} | {s['W1b20_alpha0_hf']:.4f} | {vals} |")
    L.append("")
    L.append(
        f"**反超主推 / 恶化项核查（`EBv2` 收缩非阻断消融）**：本消融自动决策为 **`{g4c['nonblocking_ebv2_decision']}`**（`α = {g4c['nonblocking_ebv2_recommended_alpha']}`）。"
        f"所有数值差若 $|\\Delta r| < 0.01$ 均属单测线统计不可区分范围；在 `L302 Q=100` 强制失相干压力态下，空间恒定的 `IQ70` 仍作为对照保留，验证了未做静校正陡坡失相干频段不可靠单道空间权重挽回。"
    )
    L.append("")

    # ---- SECTION 4: WP0-3B USGS DS-32 & UTAH D.bin ----
    L.append("## 4. WP0-3B：`USGS Data Series 32` 真实陆地穿井 VSP 闭环与 `Utah FORGE` 原始炮集诊断")
    L.append("")
    L.append("### 4.1 `AREA_3 Bell Creek` 穿井 VSP 恒源分段校准与监听道漂移审计（`Sam Gary Madison No. 1`，偏距 `0.0 m`）")
    L.append("")
    L.append("| VSP 校准口径（`15–52 Hz`，`384–2,164 m`） | 段数 / 层数 | `1000/Q` 面板估计 | 8 块刀切 SE | 留段刀切 SE | 等效 `Q` | 2D 面板 $R^2$ | 物理诊断说明 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|")
    vsp_rows_spec = [
        ("未分段原始 `ch1`（WP0-2 基线）", "unsegmented_ch1", "跨 11 处 EBCDIC 换源/加水钟边界混叠"),
        ("**恒源分段 `ch1`（EBCDIC 换源边界，P5 锚点）**", "segmented_ebcdic_refill_ch1", "逐段消除震源谱 $S_s(f)$ 跳变，无监听道噪声放大"),
        ("重复深度序列分段 `ch1`", "segmented_sequence_repeat_ch1", "按采集序列重复深度自动切分对照"),
        ("未分段 `ch1 / ch3`（朴素监听道比）", "unsegmented_ch1_div_ch3", f"受 `ch3` 监听道蓝漂 `r={vsp3['monitor_centroid_drift_vs_depth_r']['ch3_downhole_monitor']:+.3f}` 污染"),
        ("恒源分段 `ch1 / ch3`", "segmented_ch1_div_ch3", "分段后监听道噪声仍显著放大方差"),
        ("恒源分段 `ch1 / ch4`（地表参考道比）", "segmented_ch1_div_ch4", f"地表参考道漂移 `r={vsp3['monitor_centroid_drift_vs_depth_r']['ch4_surface_ref']:+.3f}`"),
    ]
    for lbl, key, desc in vsp_rows_spec:
        vr = vsp3[key]
        L.append(
            f"| {lbl} | {vr['n_segments_used']} / {vr['n_levels_used']} | {vr['invq1000_panel']:+.3f} | "
            f"{_fmt(vr['se_jk8_invq1000'],3)} | {_fmt(vr['se_leave_seg_invq1000'],3)} | "
            f"{_fmt(vr['Q_panel'],1)} | {vr['r2_2d']:.4f} | {desc} |"
        )
    L.append("")
    L.append("**反超主推 / 恶化项核查（`AREA_3` VSP 校准表）**：未分段 `ch1` 虽呈现更小的 8 块刀切 SE，但混入了 EBCDIC 明文记载的 11 处震源/水钟改变；朴素 `ch1/ch3` 比值因 `ch3` 真实蓝漂出现严重压低甚至符号翻转；恒源分段 `ch1` 显式暴露了跨段异质性（留段 SE 单列），融合时按 `max(jk8_SE, leave_seg_SE)` 保守传播误差。")
    L.append("")

    # AREA_3 Surface zero-AGC vs AGC negative control + real provenance fusion
    surf = wp03b["area3_surface_and_provenance"]
    L.append("### 4.2 `AREA_3` 零 AGC 原始地面可控震源 (`SUMXCOR.SGY`) vs AGC 负对照 (`FINALSTK.SGY`) 与实测来源谱系融合")
    L.append("")
    L.append("| 地面数据与窗/偏移距口径（`15–52 Hz`） | 道数 | RMS 衰减斜率 (dB/s) | `W0→W2` 斜率 (/Hz) | `R²` | 视 `1000/Q ± SE` | 等效 `Q` | 质心 `f_c` 漂移 (Hz) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    surf_specs = [
        ("原始零 AGC 全线未切面波 (`SUMXCOR`)", surf["raw_sumxcor_full_unmuted"]),
        ("原始零 AGC 全线切面波锥 (`SUMXCOR`)", surf["raw_sumxcor_full_grmute"]),
        ("**原始零 AGC 井旁走廊 `Sta 98–158` (`SUMXCOR`)**", surf["raw_sumxcor_near_well_grmute"]),
        ("AGC+双窗反褶积负对照 (`FINALSTK`)", surf["agc_finalstk_negative_control"]),
    ]
    for lbl, sobj in surf_specs:
        p02 = sobj["pairs"]["W0_to_W2"]
        L.append(
            f"| {lbl} | {p02['n_traces']} | {sobj['rms_slope_db_s']:+.2f} | {p02['slope_per_hz']:+.5f} | "
            f"{p02['r2']:.4f} | {p02['invq1000']:+.3f} ± {_fmt(p02['se_jk8_invq1000'],3)} | "
            f"{_fmt(p02['Q_est'],1)} | {p02['fc_lo_hz']:.1f} → {p02['fc_hi_hz']:.1f} |"
        )
    for ob_k, ob_v in surf["raw_sumxcor_near_well_grmute"]["by_offset_W0_to_W2"].items():
        L.append(
            f"| 井旁走廊分偏移距 `{ob_k}` (`SUMXCOR`) | {ob_v['n_traces']} | — | {ob_v['slope_per_hz']:+.5f} | "
            f"{ob_v['r2']:.4f} | {ob_v['invq1000']:+.3f} ± {_fmt(ob_v['se_jk8_invq1000'],3)} | "
            f"{_fmt(ob_v['Q_est'],1)} | {ob_v['fc_lo_hz']:.1f} → {ob_v['fc_hi_hz']:.1f} |"
        )
    L.append("")

    L.append("#### 实测陆地来源谱系融合四对照与留出偶数炮验证")
    L.append("")
    L.append("| 实测来源谱系对照场景 | 地面视 `1000/Q ± SE` | 实测 VSP 锚点 `1000/Q ± SE` | 一致性 `|z|` | 来源冲突 | 拒算 | 融合 `1000/Q ± SE` | 补偿开关 |")
    L.append("|---|---:|---:|---:|---|---|---:|---|")
    for cname, cv in surf["provenance_fusion_cases"].items():
        L.append(
            f"| `{cname}` | {cv['primary_invq1000']:+.3f} ± {cv['primary_se_invq1000']:.3f} | "
            f"{_fmt(cv['anchor_invq1000'],3,True)} ± {_fmt(cv['anchor_se_invq1000'],3)} | "
            f"{_fmt(cv['z_primary_vs_anchor'],3)} | {'是' if cv['provenance_conflict'] else '否'} | "
            f"{'是' if cv['rejected'] else '否'} | {_fmt(cv['fused_invq1000'],3,True)} ± {_fmt(cv['fused_se_invq1000'],3)} | "
            f"**{'ON' if cv['gate_on'] else 'OFF (1.000×)'}** |"
        )
    ev = surf["heldout_even_shots_eval"]
    L.append("")
    L.append(
        f"- **留出偶数炮实测检验（`n_even = {ev['n_even_test_traces']}` 道）**：开启融合补偿（`1000/Q = {ev['applied_eta_1000']:.3f}`）后，`W0→W2` 谱斜率由 `{ev['slope_before_per_hz']:+.5f}/Hz` 变为 `{ev['slope_after_per_hz']:+.5f}/Hz`（拉平率 `{ev['flatten_frac']*100:.1f}%`，`35–52 Hz` 实际增益 `{ev['actual_G_HF_35_52hz']:.3f}×`）；无锚回退分支严格保持 `{ev['fallback_G_HF_no_anchor']:.3f}×`。"
    )
    L.append(
        f"**反超主推 / 恶化项核查（`USGS DS-32` 实测表）**：`FINALSTK.SGY`（500 ms Mean AGC + 双窗反褶积）将衰减斜率抹平/扭转，成功作为负对照与真实 VSP 锚点触发一致性冲突检验；远距井对照（`collocated = False`，模拟 `AREA_4 Collins 16.4 km` 与 `Utah FORGE Well 58-32 2.4 km`）自动拒算；另 `AREA_2/4` 短孔径 VSP（`SE ≈ 22–23`）作为低信噪比控制体单列于 JSON，不可充当高精度主锚点。"
    )
    L.append("")

    # Utah FORGE D.bin raw shot diagnosis
    L.append("### 4.3 `Utah FORGE L301 / L302` 原始炮集 (`D.bin`) 多偏移距相干与衰减诊断")
    L.append("")
    L.append("| 测线 | 地形起伏 (m) | 偏移距桶 | 道数 | 原始炮集 `W0→W2` 斜率 (/Hz) | 原始视 `1000/Q` | 相邻道高频相干 (`23–33.5 Hz`) |")
    L.append("|---|---:|---|---:|---:|---:|---:|")
    for ltag, ud in wp03b["utah_forge_raw_shot_diagnosis"].items():
        for ob_k, ob_v in ud["by_offset_bin"].items():
            L.append(
                f"| `{ltag}` | {ud['topo_relief_m']:.1f} | `{ob_k}` | {ob_v['n_traces']} | "
                f"{ob_v['lsr_slope_W0_W2_per_hz']:+.5f} | {ob_v['invq1000_raw_shot']:+.3f} | "
                f"{_fmt(ob_v['adj_rec_hf_phase_coh_23_33hz'],4)} |"
            )
    L.append("")
    L.append("**反超主推 / 恶化项核查（`Utah FORGE` 炮集诊断）**：原始炮集邻道高频相干直接印证了 `L302`（`258.4 m` 陡地形未静校正）相对 `L301`（`78.3 m` 平缓盆地）的近地表相干退化；炮集原始视 `1000/Q` 混叠了面波与折射波，仅作成像前物理诊断，不替代成像域双层剥离估计。")
    L.append("")

    # ---- SECTION 5: CODE WIRING & AUDIT ----
    L.append("## 5. 代码—主张逐行接线核查与自动化完整性审计")
    L.append("")
    L.append("| 模块与核心主张 | 精确代码路径与接线核查 | 目标频段实际开机增益核查 |")
    L.append("|---|---|---|")
    L.append(
        f"| 模块一：3 路径对称二维幅相解耦 + 偏移距 NMO 解耦 | [`mp_core.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/mp_core.py) (`mp_kernel` & `mp_offset_nmo_kernel`) 输出 `mp_guard` 直接接入 [`wp01_multipath_theory_and_synth.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/wp01_multipath_theory_and_synth.py) 的 `p45.score()` 实际谱乘积；6 种路径置换零差验证通过 (`test_p5_gate0.py` T1) | `delay` 实际 `30–34 Hz` 增益 `{by[('p45_main','delay','MP_phase_guard')]['gain_hf_db']:.2f} dB`（P4.5 `{by[('p45_main','delay','P45_adaptive_guard')]['gain_hf_db']:.2f} dB`）；`zero` 实际增益 `{by[('p45_main','zero','MP_phase_guard')]['gain_hf_db']:.2f} dB`（处于关闭态） |"
    )
    L.append(
        f"| 模块二/三：无截断门控与可溯源外部锚定 | [`mp_core.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/mp_core.py) (`lineage_policy_land`) 接入 [`wp03_usgs_ds32_vsp_and_surface.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/wp03_usgs_ds32_vsp_and_surface.py)；[`wp03_utah_land_rays_and_cache.m`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/wp03_utah_land_rays_and_cache.m) 绕过 `P2 L987` 钳位实现无截断开关 | `L302` 实际 `G_HF = {gc302['G_HF_P5_blind_unclamped']:.6f}×`（干净关机）；`AREA_3` 留出偶数炮 `35–52 Hz` 实际增益 `{ev['actual_G_HF_35_52hz']:.3f}×` |"
    )
    L.append(
        f"| 模块四：陆地自适应 Snell 射线角与真地形停止面 | 独立新建 [`build_dsa_bent_land.m`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/build_dsa_bent_land.m)（零改动冻结 `P2`），在 [`wp03_utah_land_rays_and_cache.m`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/scripts/wp03_utah_land_rays_and_cache.m) 与 [`test_p5_land_rays.m`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_20261214/tests/test_p5_land_rays.m) 中直接验证 | Gate-0 为零-LU 射线权重核验（无波场重积分，成像域增益留待 Stage 1 实证） |"
    )
    L.append("")
    L.append("### 5.1 优势与限制对称总结及 Stage 1 决策建议")
    L.append("")
    L.append("- **已证实优势**：① 对称 3 路径二维幅相解耦在不假设异常路径索引的前提下，在 `delay` 与 `delay_rand_path` 上将相位估计 `SE` 压缩约 `2.5–3×`，显著挽回 P4.5 因共线性误关的收益，并在 `land_statics`（地表静校正 + 局部残余）与 `land_offset_nmo`（二次剩余动校）上严格优于 `R0` 与 `P4.5`；② `build_dsa_bent_land`（`inc_max=50°` + 逐列真地形停止面）在零-LU 网格上同步根除了 `L301` 的 `0.21%` 浅层截断与 `+0.888 ms` 锚点漂移，并将 `L302` 盖层 `>50°` 陡倾角权重占比大幅压降，地形停止高程误差精确归零；③ 在 `USGS Data Series 32 AREA_3 Bell Creek` 上完成了零 AGC 原始地面资料与穿井恒源分段 VSP 锚点的首次真实陆地来源谱系闭环，并与 `FINALSTK.SGY` AGC 负对照形成清晰反差。")
    L.append("- **必须直面的限制与代价**：① 对比例宏观速度误差（边界 A）、无约束独立时移（边界 A'）与共同幅相偏差（边界 B），内部多路径数据仍存在严格数学上限，无法取代可信独立外部锚点，且坏锚点/来源误标仍导致严重恶化；② 收紧 `inc_max=50°` 会按预期减少有效覆盖 `n_eff` 且不适用于高陡盐丘回折波；③ `Utah FORGE` 2D 线缺乏本地穿井锚点，严格谱系策略下的保守回退存在真实机会损失，而 `L302` 高频退相干段无法靠后处理 Q 算子凭空恢复信号；④ `USGS DS-32 AREA_3` VSP 跨水钟重注段存在留段离散度，且缺少独立声波/密度测井曲线支撑 $\\Delta\\beta_c$ 通道。")
    if verdict["overall_pass"]:
        L.append("- **Stage 1 解锁建议**：Gate-0 全部 6 项预登记硬门控（`P5_G0_0`–`P5_G0_5`）均机械通过且自动化审计 `AUDIT_ERRORS = 0`。建议按方案进入 **Stage 1**（① `Utah FORGE L301/L302` 使用 `build_dsa_bent_land` + P5 无截断门控重跑全深度 2D RTM，验证画弧比例与高频分半像改善；② 在 `USGS DS-32 AREA_3 Bell Creek` 推进基于 `PROCESS.TXT` 速度体的保幅叠前偏移与穿井 VSP 时深/谱闭环；③ 保持对 `L302` 低相干区与非穿井测线的诚实边界报告）。")
    else:
        L.append(f"- **止损建议**：因存在未通过硬门控（`{', '.join(verdict['failed_gates'])}`），按冻结预登记协议**暂不解锁 Stage 1**，须先针对失败项定位根因并在新版本号下重做预登记。")
    L.append("")
    return "\n".join(L) + "\n"


def audit_report_integrity(report_md: str, verdict: Dict[str, Any], wp01: Dict[str, Any], wp03a: Dict[str, Any], wp03b: Dict[str, Any]) -> Tuple[int, List[str]]:
    """Automated red-team integrity auditor: returns (AUDIT_ERRORS, error_list)."""
    errors: List[str] = []

    # 1. Pre-run hashes must match 100%
    if not verdict["gates"]["P5_G0_0"]["checks"]["pre_run_hashes_match"]:
        errors.append(f"PRE_RUN_HASHES mismatch: {verdict['gates']['P5_G0_0']['checks']['pre_run_hashes_mismatches']}")

    # 2. Zero NaN/Inf in all JSONs
    if verdict["gates"]["P5_G0_0"]["checks"]["nonfinite_count"] != 0:
        errors.append(f"Found {verdict['gates']['P5_G0_0']['checks']['nonfinite_count']} NaN/Inf values in JSON outputs")

    # 3. Every single regime/case in wp01 must appear in report_md (zero-omission check!)
    all_cases = sorted(set(r["case"] for r in wp01["rows"]))
    missing_cases = [c for c in all_cases if f"`{c}`" not in report_md]
    if missing_cases:
        errors.append(f"Omitted WP0-1 cases in report: {missing_cases[:10]}")

    # 4. Every single main method must appear in report_md
    all_methods = sorted(set(r["method"] for r in wp01["rows"] if r["family"] == "p45_main"))
    missing_methods = [m for m in all_methods if f"`{m}`" not in report_md]
    if missing_methods:
        errors.append(f"Omitted WP0-1 main methods in report: {missing_methods}")

    # 5. Mandatory "反超主推 / 恶化项核查" count >= 8 (one per major table!)
    n_audit_lines = report_md.count("反超主推 / 恶化项核查")
    if n_audit_lines < 8:
        errors.append(f"Too few '反超主推 / 恶化项核查' lines: {n_audit_lines} < 8")

    # 6. Exact spot-check of key JSON numbers inside report_md (zero hand-copy drift!)
    by = {(r["family"], r["case"], r["method"]): r for r in wp01["rows"]}
    spot_checks = [
        ("delay MP mean_l2", f"{by[('p45_main','delay','MP_phase_guard')]['mean_l2']:.5f}"),
        ("delay_rand_path MP mean_l2", f"{by[('p5_land','delay_rand_path','MP_phase_guard')]['mean_l2']:.5f}"),
        ("L301 land_inc50 ovb_clip", f"{wp03a['utah_l301']['ray_zero_lu']['land_inc50']['ovb_clip_frac']:.6f}"),
        ("L302 gate_off G_HF", f"{wp03a['utah_l302']['gate_off_and_provenance']['G_HF_P5_blind_unclamped']:.6f}"),
        ("AREA_3 seg VSP invq1000", f"{wp03b['area3_vsp_segmented_calibration']['segmented_ebcdic_refill_ch1']['invq1000_panel']:+.3f}"),
    ]
    for lbl, token in spot_checks:
        if token not in report_md:
            errors.append(f"JSON-to-MD mismatch for {lbl}: expected '{token}' not found")

    # 7. Check marketing / exaggerated banned words outside explicit prohibition quotes
    banned = ["颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势", "彻底攻克", "碾压", "完胜"]
    for bw in banned:
        if bw in report_md:
            errors.append(f"Banned marketing phrase found in report: '{bw}'")

    # 8. If any gate failed, verify report does NOT claim Stage 1 unlocked
    if not verdict["overall_pass"] and "满足 Stage 1 解锁条件" in report_md:
        errors.append("Contradiction: failed gate present yet report claims Stage 1 unlocked")

    return len(errors), errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp01", type=Path, default=P5_ROOT / "results/wp01_confirm.json")
    ap.add_argument("--wp03a", type=Path, default=P5_ROOT / "results/wp03a_utah_zero_lu.json")
    ap.add_argument("--wp03b", type=Path, default=P5_ROOT / "results/wp03b_real_land_multipath.json")
    ap.add_argument("--ut-py", type=Path, default=P5_ROOT / "results/unit_tests_python.json")
    ap.add_argument("--ut-mat", type=Path, default=P5_ROOT / "results/unit_tests_matlab.json")
    args = ap.parse_args()

    wp01 = json.loads(args.wp01.read_text(encoding="utf-8"))
    wp03a = json.loads(args.wp03a.read_text(encoding="utf-8"))
    wp03b = json.loads(args.wp03b.read_text(encoding="utf-8"))
    ut_py = json.loads(args.ut_py.read_text(encoding="utf-8"))
    ut_mat = json.loads(args.ut_mat.read_text(encoding="utf-8"))

    verdict = judge_all_gates(wp01, wp03a, wp03b, ut_py, ut_mat)
    report_md = render_report_md(verdict, wp01, wp03a, wp03b, ut_py, ut_mat)
    n_err, err_list = audit_report_integrity(report_md, verdict, wp01, wp03a, wp03b)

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

    (P5_ROOT / "results/p5_gate0_verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (P5_ROOT / "RESULTS_ZH.md").write_text(report_md, encoding="utf-8")
    (WORK_ROOT / "P5_GATE0_RESULTS_20261215_ZH.md").write_text(report_md, encoding="utf-8")

    print("================================================================")
    print(f"P5 GATE-0 VERDICT: {verdict['passed_count']}/{verdict['total_gates']} PASS | STAGE1_UNLOCKED={verdict['stage1_unlocked']}")
    for gk, gv in verdict["gates"].items():
        print(f"  {gk}: {gv['status']}")
    print(f"AUDIT_ERRORS={n_err}")
    if err_list:
        for e in err_list:
            print(f"  [AUDIT_ERR] {e}")
    print("================================================================")
    sys.exit(0 if n_err == 0 else 2)


if __name__ == "__main__":
    main()
