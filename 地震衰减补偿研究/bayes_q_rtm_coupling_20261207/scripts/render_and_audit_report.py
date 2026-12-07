"""Single-source hash locker, mechanical G0-G6 verdict judge, publication-grade figure
renderer, zero-omission Markdown table exporter, and 6-Iron-Rule integrity auditor for
bayes_q_rtm_coupling_20261207.

Usage:
  python render_and_audit_report.py --lock-hashes
  python render_and_audit_report.py --verify-hashes
  python render_and_audit_report.py --export-all
  python render_and_audit_report.py --audit [--report RESULTS_ZH.md]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

FREEZE_FILES: list[str] = [
    "PLAN_ZH.md",
    "scripts/physics_core_v2.py",
    "scripts/estimators_v2.py",
    "scripts/run_wp1_frontend_v2.py",
    "scripts/estimate_rtm_self_q.py",
    "scripts/uq_rtm_coupling_core.m",
    "scripts/extract_rtm_bg_spectra.m",
    "scripts/run_wp2_volve25_coupling.m",
    "scripts/run_wp2_volve45_248_coupling.m",
    "scripts/render_and_audit_report.py",
    "tests/test_wp1_v2.py",
    "tests/test_wp2_rtm_math.m",
]

FRONTEND_METHODS: list[str] = [
    "OLS_SR",
    "Repo_SR",
    "Huber_Quad_SR_v1",
    "Huber_Quad_SR_fix1",
    "Huber_Quad_SR_v2",
    "Bayes_StudentT_SR_v1",
    "Bayes_StudentT_SR_fix1",
    "Bayes_StudentT_SR_v2",
    "NPE_DR_v1",
    "RNPE_DR_v1",
    "NPE_Clean_v2",
    "RNPE_Clean_v2",
    "NPE_DR_v2",
    "RNPE_DR_v2",
]

REF_BACKENDS: list[str] = [
    "Uncomp",
    "Oracle_UQW",
    "Oracle_UQW_Bent",
    "UQW_Wide_Q50",
    "UQW_Wide_Q80",
]

ADAPT_FAMILIES: list[str] = [
    "UQW_Adapt",
    "UQW_Adapt_Bent",
    "UQWSym20_Adapt",
    "UQWSym20_Adapt_Bent",
    "SC_a_Dense",
]

BANNED_HYPE: list[str] = [
    "颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势", "彻底攻克",
    "无懈可击", "全面击败", "完胜", "碾压", "绝对第一", "显著超越",
]

# User instruction: NO paper / submission / reviewer / journal jargon in final report!
BANNED_PAPER_JARGON: list[str] = [
    "投稿", "审稿人", "审稿意见", "顶刊", "期刊", "发表论文", "rebuttal", "Reviewer #",
]

PALETTE = {
    "v1": "#999999",
    "fix1": "#E69F00",
    "bay2": "#0072B2",
    "npe1": "#88CCEE",
    "npe2": "#009E73",
    "rnpe1": "#CC79A7",
    "rnpe2": "#D55E00",
    "q120": "#882255",
    "r0": "#444444",
}

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "figure.dpi": 160,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9,
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_hashes() -> None:
    lines = []
    for rel in FREEZE_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing freeze file: {p}")
        lines.append(f"{sha256_file(p)}  {rel}")
    out = ROOT / "PRE_RUN_HASHES.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"LOCKED {len(lines)} files -> {out}")


def verify_hashes() -> tuple[bool, list[str]]:
    hf = ROOT / "PRE_RUN_HASHES.txt"
    if not hf.exists():
        return False, ["MISSING: PRE_RUN_HASHES.txt"]
    errs: list[str] = []
    seen = 0
    for line in hf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, rel = line.split("  ", 1)
        p = ROOT / rel
        if not p.exists():
            errs.append(f"MISSING_FROZEN_FILE: {rel}")
            continue
        act = sha256_file(p)
        if act != exp:
            errs.append(f"HASH_MISMATCH: {rel} (exp={exp[:12]}, got={act[:12]})")
        seen += 1
    if seen != len(FREEZE_FILES):
        errs.append(f"HASH_COUNT_MISMATCH: exp={len(FREEZE_FILES)}, got={seen}")
    return len(errs) == 0, errs


def fmt(v: Any, spec: str = ".2f") -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        if not np.isfinite(fv):
            return "—"
        return format(fv, spec)
    except (TypeError, ValueError):
        return str(v)


def fmt_q(v: Any) -> str:
    if v is None:
        return "∞"
    fv = float(v)
    if not np.isfinite(fv) or fv < 0 or fv > 1e5:
        return "∞"
    return f"{fv:.1f}"


def _pick(v: Any, idx: int | None = None) -> float:
    """Safely extract scalar or element from MATLAB jsonencode scalar-or-list fields."""
    if isinstance(v, list):
        if len(v) == 0:
            return float("nan")
        if idx is None:
            return float(v[len(v) // 2])
        return float(v[min(idx, len(v) - 1)])
    return float(v)


def _check_finite(obj: Any, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite(v, f"{path}[{i}]"))
    return bad


def _load_all() -> dict[str, Any]:
    res = ROOT / "results"
    return {
        "wp1": json.loads((res / "wp1_frontend_v2.json").read_text(encoding="utf-8")),
        "spec": json.loads((res / "rtm_bg_spectra.json").read_text(encoding="utf-8")),
        "man": json.loads((res / "wp2_coupling_manifest.json").read_text(encoding="utf-8")),
        "v25": json.loads((res / "wp2_volve25_coupling.json").read_text(encoding="utf-8")),
        "v45": json.loads((res / "wp2_volve45_248_coupling.json").read_text(encoding="utf-8")),
    }


def _mean_fe(wp1: dict[str, Any], suite: str, method: str, field: str, keys: list[str] | None = None) -> float:
    sd = wp1["suites"][suite]
    ks = list(sd.keys()) if keys is None else keys
    vals = [float(sd[k]["frontend"][method][field]) for k in ks if sd[k]["frontend"][method][field] is not None]
    return float(np.mean(vals)) if vals else float("nan")


def _mean_be(wp1: dict[str, Any], suites: list[str], bucket: str, bkey: str, field: str) -> float:
    vals = []
    for sk in suites:
        for td in wp1["suites"][sk].values():
            vals.append(float(td[bucket][bkey][field]))
    return float(np.mean(vals))


# =============================================================================
# 1. Exact Pre-Registered Mechanical Verdict Judge (G0 - G6)
# =============================================================================


def compute_verdict(data: dict[str, Any], audit_errors: int | None = None) -> dict[str, Any]:
    wp1, spec, man, v25, v45 = data["wp1"], data["spec"], data["man"], data["v25"], data["v45"]
    gates: dict[str, Any] = {}

    # G0: Integrity
    h_ok, h_errs = verify_hashes()
    circ_hits = []
    for mp in sorted((ROOT / "scripts").glob("*.m")):
        if re.search(r"\bcircshift\b", mp.read_text(encoding="utf-8", errors="replace")):
            circ_hits.append(mp.name)
    we25 = spec["volve25"]["well_exclusion"]
    we45 = spec["volve45"]["well_exclusion"]
    well_ok = (
        we25["min_dist_F5_m"] >= 300.0 and we25["min_dist_F14_m"] >= 300.0
        and we45["min_dist_F5_m"] >= 300.0 and we45["min_dist_F14_m"] >= 300.0
    )
    py_log = ROOT / "logs" / "unit_tests_wp1.log"
    ml_log = ROOT / "logs" / "unit_tests_wp2.log"
    py_ok = py_log.exists() and ("OK" in py_log.read_text(encoding="utf-8", errors="replace"))
    ml_ok = ml_log.exists() and ("ALL_WP2_UNIT_TESTS_PASS=1" in ml_log.read_text(encoding="utf-8", errors="replace"))
    bad_nan = []
    for tag in ("wp1", "man", "v25", "v45"):
        bad_nan.extend(_check_finite(data[tag], tag))
    aud_ok = True if audit_errors is None else (audit_errors == 0)
    gates["G0_Integrity_And_UnitTests"] = {
        "pass": bool(h_ok and py_ok and ml_ok and well_ok and len(circ_hits) == 0 and len(bad_nan) == 0 and aud_ok),
        "hashes_ok": h_ok,
        "hash_errors": h_errs,
        "py_unit_tests_ok": py_ok,
        "matlab_unit_tests_ok": ml_ok,
        "well_excl_ok_ge_300m": well_ok,
        "v25_min_dist_F5_F14_m": [we25["min_dist_F5_m"], we25["min_dist_F14_m"]],
        "v45_min_dist_F5_F14_m": [we45["min_dist_F5_m"], we45["min_dist_F14_m"]],
        "circshift_hits": circ_hits,
        "nonfinite_count": len(bad_nan),
        "audit_errors": audit_errors,
    }

    # G1: WP-1 Fix 1 Thin-Bed Tuning
    t2c = wp1["suites"]["T2_OOD"]["T2c_ThinBed_Tuning"]["frontend"]
    bay_t2c_1, bay_t2c_2 = float(t2c["Bayes_StudentT_SR_v1"]["mae_eta"]), float(t2c["Bayes_StudentT_SR_v2"]["mae_eta"])
    rnp_t2c_1, rnp_t2c_2 = float(t2c["RNPE_DR_v1"]["mae_eta"]), float(t2c["RNPE_DR_v2"]["mae_eta"])
    bay_t1_1, bay_t1_2 = _mean_fe(wp1, "T1_ConstQ", "Bayes_StudentT_SR_v1", "mae_eta"), _mean_fe(wp1, "T1_ConstQ", "Bayes_StudentT_SR_v2", "mae_eta")
    rnp_t1_1, rnp_t1_2 = _mean_fe(wp1, "T1_ConstQ", "RNPE_DR_v1", "mae_eta"), _mean_fe(wp1, "T1_ConstQ", "RNPE_DR_v2", "mae_eta")
    bay_g1 = (bay_t2c_2 <= 0.75 * bay_t2c_1) and (bay_t1_2 <= bay_t1_1 + 1.0)
    rnp_g1 = (rnp_t2c_2 <= 0.75 * rnp_t2c_1) and (rnp_t1_2 <= rnp_t1_1 + 1.0)
    gates["G1_WP1_Fix1_ThinBed_T2c"] = {
        "pass": bool(bay_g1 or rnp_g1),
        "bayes_pass": bool(bay_g1),
        "rnpe_pass": bool(rnp_g1),
        "bayes_t2c_v1": bay_t2c_1,
        "bayes_t2c_v2": bay_t2c_2,
        "bayes_t2c_rel_change": (bay_t2c_2 - bay_t2c_1) / max(bay_t2c_1, 1e-12),
        "bayes_t1_v1": bay_t1_1,
        "bayes_t1_v2": bay_t1_2,
        "bayes_t1_delta": bay_t1_2 - bay_t1_1,
        "rnpe_t2c_v1": rnp_t2c_1,
        "rnpe_t2c_v2": rnp_t2c_2,
        "rnpe_t2c_rel_change": (rnp_t2c_2 - rnp_t2c_1) / max(rnp_t2c_1, 1e-12),
        "rnpe_t1_v1": rnp_t1_1,
        "rnpe_t1_v2": rnp_t1_2,
        "rnpe_t1_delta": rnp_t1_2 - rnp_t1_1,
    }

    # G2: WP-1 Fix 2 High-Cut Anti-OOD
    t2h_keys = ["T2h1_HighCut_60Hz", "T2h2_HighCut_70Hz"]
    npe2_t2h = _mean_fe(wp1, "T2_OOD", "NPE_DR_v2", "mae_eta", t2h_keys)
    rnp2_t2h = _mean_fe(wp1, "T2_OOD", "RNPE_DR_v2", "mae_eta", t2h_keys)
    npe1_t2h = _mean_fe(wp1, "T2_OOD", "NPE_DR_v1", "mae_eta", t2h_keys)
    rnp1_t2h = _mean_fe(wp1, "T2_OOD", "RNPE_DR_v1", "mae_eta", t2h_keys)
    bay2_t2h = _mean_fe(wp1, "T2_OOD", "Bayes_StudentT_SR_v2", "mae_eta", t2h_keys)
    t5_npe2_q = {}
    t5_npe1_q = {}
    for pn, pv in wp1["t5_field_probe"].items():
        t5_npe2_q[pn] = pv["methods"]["NPE_DR_v2"]["q_from_eta_median"]
        t5_npe1_q[pn] = pv["methods"]["NPE_DR_v1"]["q_from_eta_median"]
    t5_in_box = all((q is not None) and (45.0 <= q <= 400.0) for q in t5_npe2_q.values())
    gates["G2_WP1_Fix2_HighCut_AntiOOD"] = {
        "pass": bool((npe2_t2h <= 6.0) and (rnp2_t2h <= 6.0) and t5_in_box),
        "npe_dr_v1_t2h_mae": npe1_t2h,
        "npe_dr_v2_t2h_mae": npe2_t2h,
        "rnpe_dr_v1_t2h_mae": rnp1_t2h,
        "rnpe_dr_v2_t2h_mae": rnp2_t2h,
        "bayes_v2_t2h_mae": bay2_t2h,
        "t5_npe_dr_v1_q_med": t5_npe1_q,
        "t5_npe_dr_v2_q_med": t5_npe2_q,
        "sub_npe2_t2h_le_6": bool(npe2_t2h <= 6.0),
        "sub_rnpe2_t2h_le_6": bool(rnp2_t2h <= 6.0),
        "sub_t5_npe2_4of4_in_45_400": bool(t5_in_box),
    }

    # G3: WP-1 Fix 3 Posterior Null-Hypothesis Gate (Hard95, UQW_Adapt_Bent)
    t4a = wp1["suites"]["T4_Null_HighQ"]["T4a_Null_Qinf_sp"]
    t4b = wp1["suites"]["T4_Null_HighQ"]["T4b_Null_Qinf_dc"]
    t4c = wp1["suites"]["T4_Null_HighQ"]["T4c_Weak_Q300_dc"]
    g3_det = {}
    g3_ok = True
    for m in ("Bayes_StudentT_SR_v2", "RNPE_DR_v2"):
        fa_act = 0.5 * (float(t4a["frontend"][m]["act_rate_hard95"]) + float(t4b["frontend"][m]["act_rate_hard95"]))
        fa_100 = 0.5 * (float(t4a["frontend"][m]["fa_q_lt_100"]) + float(t4b["frontend"][m]["fa_q_lt_100"]))
        bk = f"UQW_Adapt_Bent__{m}"
        dsnr_null = 0.5 * (
            (t4a["backend_hard95"][bk]["snr_all"] - t4a["backend_hard95"]["Uncomp"]["snr_all"])
            + (t4b["backend_hard95"][bk]["snr_all"] - t4b["backend_hard95"]["Uncomp"]["snr_all"])
        )
        dsnr_null_ng = 0.5 * (
            (t4a["backend_nogate"][bk]["snr_all"] - t4a["backend_nogate"]["Uncomp"]["snr_all"])
            + (t4b["backend_nogate"][bk]["snr_all"] - t4b["backend_nogate"]["Uncomp"]["snr_all"])
        )
        hf_null = 0.5 * (t4a["backend_hard95"][bk]["hf_45_75"] + t4b["backend_hard95"][bk]["hf_45_75"])
        dsnr_q300 = t4c["backend_hard95"][bk]["snr_all"] - t4c["backend_hard95"]["Uncomp"]["snr_all"]
        hf_q300 = t4c["backend_hard95"][bk]["hf_45_75"]
        t1_ng = _mean_be(wp1, ["T1_ConstQ"], "backend_nogate", bk, "snr_all")
        t1_95 = _mean_be(wp1, ["T1_ConstQ"], "backend_hard95", bk, "snr_all")
        t1_loss = t1_95 - t1_ng
        ok_m = (fa_act <= 0.05) and (fa_100 <= 0.05) and (dsnr_null >= -1.0) and (hf_null <= 1.15) and (t1_loss >= -0.5)
        g3_ok = g3_ok and ok_m
        g3_det[m] = {
            "pass": bool(ok_m),
            "null_fa_gate_act_hard95": float(fa_act),
            "null_fa_q_lt_100": float(fa_100),
            "null_dsnr_nogate_db": float(dsnr_null_ng),
            "null_dsnr_hard95_db": float(dsnr_null),
            "null_hf_hard95": float(hf_null),
            "q300_dsnr_hard95_db": float(dsnr_q300),
            "q300_hf_hard95": float(hf_q300),
            "t1_snr_nogate_db": float(t1_ng),
            "t1_snr_hard95_db": float(t1_95),
            "t1_snr_delta_db": float(t1_loss),
        }
    gates["G3_WP1_Fix3_NullGate_Hard95"] = {"pass": bool(g3_ok), "methods": g3_det}

    # G4: WP-1 Head-to-Head RNPE_DR_v2 vs Bayes_StudentT_SR_v2
    t3_rnp = _mean_fe(wp1, "T3_BlindVolve", "RNPE_DR_v2", "mae_eta")
    t3_bay = _mean_fe(wp1, "T3_BlindVolve", "Bayes_StudentT_SR_v2", "mae_eta")
    t2_rnp = _mean_fe(wp1, "T2_OOD", "RNPE_DR_v2", "mae_eta")
    t2_bay = _mean_fe(wp1, "T2_OOD", "Bayes_StudentT_SR_v2", "mae_eta")
    c90_t1 = _mean_fe(wp1, "T1_ConstQ", "RNPE_DR_v2", "ci90_cov")
    c90_t2 = _mean_fe(wp1, "T2_OOD", "RNPE_DR_v2", "ci90_cov")
    c90_t3 = _mean_fe(wp1, "T3_BlindVolve", "RNPE_DR_v2", "ci90_cov")
    gates["G4_WP1_RNPE_vs_BayesT_v2"] = {
        "pass": bool(
            (t3_rnp < t3_bay) and (t3_rnp <= 5.0) and (t2_rnp <= t2_bay)
            and (0.80 <= c90_t1 <= 0.97) and (0.70 <= c90_t2 <= 0.98) and (0.75 <= c90_t3 <= 0.98)
        ),
        "t3_rnpe_v2_mae": t3_rnp,
        "t3_bayes_v2_mae": t3_bay,
        "t2_rnpe_v2_mae_9tier": t2_rnp,
        "t2_bayes_v2_mae_9tier": t2_bay,
        "rnpe_v2_ci90_t1": c90_t1,
        "rnpe_v2_ci90_t2": c90_t2,
        "rnpe_v2_ci90_t3": c90_t3,
        "sub_t3_beat_bayes": bool(t3_rnp < t3_bay),
        "sub_t3_le_5": bool(t3_rnp <= 5.0),
        "sub_t2_le_bayes": bool(t2_rnp <= t2_bay),
        "sub_ci90_all_ok": bool((0.80 <= c90_t1 <= 0.97) and (0.70 <= c90_t2 <= 0.98) and (0.75 <= c90_t3 <= 0.98)),
        "default_frontend_recommendation": "RNPE_DR_v2" if (t3_rnp < t3_bay and t3_rnp <= 5.0) else "Bayes_StudentT_SR_v2",
    }

    # G5: WP-2 UQ-RTM Closed-Loop Resolution of P1_G5 Overshoot
    m25 = v25["layerB_methods"]
    sl25_eq = float(m25["sb2_R0_Eq"]["Res_Slope"])
    sl25_120 = float(m25["sb2_UQWSym20_Q120"]["Res_Slope"])
    sl25_hero = float(m25["S2_sb2_UQWSym20_Adapt_Bent"]["Res_Slope"])
    ghf25_hero = float(m25["S2_sb2_UQWSym20_Adapt_Bent"]["G_HF_18_24"])
    red25_eq = (abs(sl25_eq) - abs(sl25_hero)) / max(abs(sl25_eq), 1e-12)
    red25_120 = (abs(sl25_120) - abs(sl25_hero)) / max(abs(sl25_120), 1e-12)
    v25_ok = (red25_eq >= 0.50) and (red25_120 >= 0.50) and (sl25_hero <= 0.008) and (ghf25_hero > 1.0)

    m45 = v45["layerB_methods"]
    sl45_eq = float(m45["dsa_R0_Eq"]["Res_Slope"])
    sl45_120 = float(m45["dsa_UQWSym20_Q120"]["Res_Slope"])
    sl45_hero = float(m45["S2_dsa_UQWSym20_Adapt_Bent"]["Res_Slope"])
    ghf45_hero = float(m45["S2_dsa_UQWSym20_Adapt_Bent"]["G_HF_28_40"])
    red45_eq = (abs(sl45_eq) - abs(sl45_hero)) / max(abs(sl45_eq), 1e-12)
    red45_120 = (abs(sl45_120) - abs(sl45_hero)) / max(abs(sl45_120), 1e-12)
    psh = v45["paired_split_half"]
    hf_hero_06 = _pick(psh["S2_dsa_UQWSym20_Adapt_Bent"]["coh_hf"], 0)
    hf_w1b_06 = _pick(psh["S2_dsa_W1b_Qhat"]["coh_hf"], 0)
    hf_iq_06 = _pick(psh["S2_dsa_IQ70_Qhat"]["coh_hf"], 0)
    v45_flat_ok = (red45_eq >= 0.50) and (red45_120 >= 0.50) and (sl45_hero <= 0.008) and (ghf45_hero > 1.0)
    v45_psh_ok = (hf_hero_06 >= hf_w1b_06) and (hf_hero_06 >= hf_iq_06)

    act25_95 = bool(v25["src2_sb2_hard95_active"])
    act45_95 = bool(v45["src2_dsa_hard95_active"])
    gated_both_ok = act25_95 and act45_95
    gates["G5_WP2_UQRTM_Resolve_P1_G5"] = {
        "pass": bool(v25_ok and v45_flat_ok and v45_psh_ok and gated_both_ok),
        "diag_ungated_pass": bool(v25_ok and v45_flat_ok and v45_psh_ok),
        "sub_v25_flat_and_active": bool(v25_ok),
        "sub_v45_flat_and_active": bool(v45_flat_ok),
        "sub_v45_psh_m06_ge_det": bool(v45_psh_ok),
        "sub_hard95_active_both": bool(gated_both_ok),
        "v25_hard95_active": act25_95,
        "v25_p_act_1p5": float(v25["src2_sb2_p_act_1p5"]),
        "v45_hard95_active": act45_95,
        "v45_p_act_1p5": float(v45["src2_dsa_p_act_1p5"]),
        "v25_slope_R0_Eq": sl25_eq,
        "v25_slope_Q120_Sym20": sl25_120,
        "v25_slope_hero_ungated": sl25_hero,
        "v25_slope_hero_gated": float(m25["S2_sb2_UQWSym20_Adapt_Bent_Gated"]["Res_Slope"]),
        "v25_red_vs_R0_Eq": red25_eq,
        "v25_red_vs_Q120": red25_120,
        "v25_G_HF_hero": ghf25_hero,
        "v45_slope_R0_Eq": sl45_eq,
        "v45_slope_Q120_Sym20": sl45_120,
        "v45_slope_hero_ungated": sl45_hero,
        "v45_slope_hero_gated": float(m45["S2_dsa_UQWSym20_Adapt_Bent_Gated"]["Res_Slope"]),
        "v45_red_vs_R0_Eq": red45_eq,
        "v45_red_vs_Q120": red45_120,
        "v45_G_HF_hero": ghf45_hero,
        "v45_psh_hf_m06_hero": hf_hero_06,
        "v45_psh_hf_m06_W1b_Qhat": hf_w1b_06,
        "v45_psh_hf_m06_IQ70_Qhat": hf_iq_06,
    }

    # G6: WP-2 Numerical Exactness & P1_G6 Drift Elimination
    z2200_ok = (v45["deep_shift_mask_z_min_m"] == 2200.0) and all(
        v45["tstar_anc_p1"][g]["z2200_zero_clip_frac"] == 0.0 for g in ("dsa", "sa", "dray", "sray")
    )
    lc = v45["layerC_p1_g6_drift"]
    d_same = float(lc["max_same_eval_smile_drift"])
    d_fwd = float(lc["max_legacy_json_smile_drift_fwd"])
    d_cent = float(lc["max_legacy_json_smile_drift_central"])
    r0_err = float(v25["r0_repro_rel_l2"])
    gates["G6_WP2_Numerical_Exact_P1_G6"] = {
        "pass": bool(z2200_ok and d_same < 1e-12 and d_fwd < 1e-12 and r0_err < 1e-6),
        "z2200_zero_clip_all4": bool(z2200_ok),
        "max_same_eval_smile_drift": d_same,
        "max_legacy_json_smile_drift_fwd": d_fwd,
        "max_legacy_json_smile_drift_central": d_cent,
        "prior_p1_stretched_grid_drift": float(lc["prior_p1_stretched_grid_drift"]),
        "v25_raw_r0_repro_rel_l2": r0_err,
    }

    n_pass = sum(1 for v in gates.values() if v["pass"])
    return {
        "gates": gates,
        "summary": {"passed": n_pass, "total": len(gates), "all_pass": n_pass == len(gates)},
    }


# =============================================================================
# 2. Mechanical Zero-Omission Table Export (Iron Rule #1)
# =============================================================================


def _render_wp1_fe_table(title: str, fe_dict: dict[str, Any], primary: str = "Bayes_StudentT_SR_v2") -> str:
    lines = [
        f"#### {title}",
        "",
        "| 方法 | `MAE(η)` | `RMSE(η)` | `Bias(η)` | `Med|ln(Q̂/Q)|` | `Hit@±25%` | `MAE(c2)` (1e-3) | `CI90_Cov` | `CI50_Cov` | `CI90_W` | `NLL_η` | `FA(Q̂<100)` | `Act95` | `Misspec_P` | `Time` (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    p_mae = float(fe_dict[primary]["mae_eta"])
    beats = []
    for m in FRONTEND_METHODS:
        d = fe_dict[m]
        mae = float(d["mae_eta"])
        if m != primary and mae < p_mae:
            beats.append(f"`{m}`({mae:.2f})")
        lbl = f"**`{m}`**" if m == primary else f"`{m}`"
        lines.append(
            f"| {lbl} | {fmt(d['mae_eta'])} | {fmt(d['rmse_eta'])} | {fmt(d['bias_eta'], '+.2f')} | "
            f"{fmt(d['med_abs_lnQ'], '.3f')} | {fmt(d['hit_25pct'])} | {fmt(d['mae_c2_1e3'])} | "
            f"{fmt(d['ci90_cov'])} | {fmt(d['ci50_cov'])} | {fmt(d['ci90_width'], '.1f')} | "
            f"{fmt(d['nll_eta'])} | {fmt(d['fa_q_lt_100'])} | {fmt(d['act_rate_hard95'])} | "
            f"{fmt(d['misspec_prob'])} | {fmt(d['time_ms'])} |"
        )
    bt = "、".join(beats) if beats else f"无（`{primary}` 最低）"
    lines.append(f"- **反超主推 / 恶化项核查**：`MAE(η)` 低于对照 `{primary}` ({p_mae:.2f})：{bt}。")
    lines.append("")
    return "\n".join(lines)


def _avg_fe_suite(wp1: dict[str, Any], suite: str, keys: list[str] | None = None) -> dict[str, Any]:
    sd = wp1["suites"][suite]
    ks = list(sd.keys()) if keys is None else keys
    out: dict[str, Any] = {}
    fields = [
        "mae_eta", "rmse_eta", "bias_eta", "med_abs_lnQ", "hit_25pct", "mae_c2_1e3",
        "ci90_cov", "ci50_cov", "ci90_width", "nll_eta", "fa_q_lt_100",
        "act_rate_hard90", "act_rate_hard95", "act_rate_nogate", "misspec_prob", "time_ms",
    ]
    for m in FRONTEND_METHODS:
        dm: dict[str, Any] = {}
        for f in fields:
            vs = [float(sd[k]["frontend"][m][f]) for k in ks if sd[k]["frontend"][m][f] is not None]
            dm[f] = float(np.mean(vs)) if vs else None
        out[m] = dm
    return out


def export_all_tables(data: dict[str, Any], verdict: dict[str, Any]) -> str:
    wp1, man, v25, v45 = data["wp1"], data["man"], data["v25"], data["v45"]
    parts: list[str] = ["## 附录 A：单源脚本机械导出全量零省略数据表（铁律 #1）", ""]

    # 1. WP-1 Suite-level frontend tables (all 14 methods)
    parts.append("### A.1 WP-1 前端套件均值总表（全 14 方法 × 全 14 指标）")
    parts.append("")
    parts.append(_render_wp1_fe_table("T1_ConstQ 10 档均值", _avg_fe_suite(wp1, "T1_ConstQ")))
    t2_7 = [k for k in wp1["suites"]["T2_OOD"] if not k.startswith("T2h")]
    t2_h = ["T2h1_HighCut_60Hz", "T2h2_HighCut_70Hz"]
    parts.append(_render_wp1_fe_table("T2_OOD 旧 7 档均值（T2a–T2g，与 v1 配对）", _avg_fe_suite(wp1, "T2_OOD", t2_7)))
    parts.append(_render_wp1_fe_table("T2h_HighCut_Filter 2 档均值（60/70 Hz 严格未见 OOD）", _avg_fe_suite(wp1, "T2_OOD", t2_h)))
    parts.append(_render_wp1_fe_table("T2_OOD 全 9 档均值（T2a–T2h）", _avg_fe_suite(wp1, "T2_OOD")))
    parts.append(_render_wp1_fe_table("T3_BlindVolve 4 档均值（零泄漏实测井反射率）", _avg_fe_suite(wp1, "T3_BlindVolve")))
    parts.append(_render_wp1_fe_table("T4_Null_HighQ 3 档均值（Q=∞ × 2, Q=300）", _avg_fe_suite(wp1, "T4_Null_HighQ")))

    # Per-tier WP-1 T2 & T3 & T4 full MAE table (14 methods)
    parts.append("### A.2 WP-1 逐档 `MAE(η)` 明细（全 26 档 × 全 14 方法）")
    parts.append("")
    hdr = "| 套件 / 档位 | 真 `η` | 真 `c2` | " + " | ".join(f"`{m}`" for m in FRONTEND_METHODS) + " |"
    sep = "| :--- | :---: | :---: | " + " | ".join([":---:"] * len(FRONTEND_METHODS)) + " |"
    parts.extend([hdr, sep])
    tier_beats = 0
    for sk in ("T1_ConstQ", "T2_OOD", "T3_BlindVolve", "T4_Null_HighQ"):
        for tn, td in wp1["suites"][sk].items():
            row = f"| `{tn}` | {td['eta_true']:.1f} | {td['c2_true_1e3']:+.2f} | " + " | ".join(
                f"{td['frontend'][m]['mae_eta']:.2f}" for m in FRONTEND_METHODS
            ) + " |"
            parts.append(row)
            if td["frontend"]["RNPE_DR_v2"]["mae_eta"] < td["frontend"]["Bayes_StudentT_SR_v2"]["mae_eta"]:
                tier_beats += 1
    parts.append(f"- **反超主推 / 恶化项核查**：全 26 档中 `RNPE_DR_v2` `MAE(η)` 低于 `Bayes_StudentT_SR_v2` 共 `{tier_beats}/26` 档；`Bayes_StudentT_SR_v2` 低于或持平 `{26 - tier_beats}/26` 档。")
    parts.append("")

    # 2. Fix 1 sigma_a0 variance-bias trade-off table
    parts.append("### A.3 WP-1 Fix 1：`Bayes_StudentT_SR` 截距先验宽度 `σ_a0` 方差-偏差权衡表（全 9 变体）")
    parts.append("")
    a0_keys = list(next(iter(wp1["suites"]["T1_ConstQ"].values()))["sigma_a0_sensitivity"].keys())
    parts.extend([
        "| `a0` 先验变体 | `T1` MAE | `T1` CI90 | `T2a` 正弯 MAE | `T2c` 薄层 MAE | `T2c` Bias | `T2c` CI90 | `T2` 9档 MAE | `T3` 盲Volve MAE | `T4` Q=∞ MAE | `T4` Act95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    def _a0m(sk: str, ak: str, fld: str, tlist: list[str] | None = None) -> float:
        sd = wp1["suites"][sk]
        ks = list(sd.keys()) if tlist is None else tlist
        return float(np.mean([sd[k]["sigma_a0_sensitivity"][ak][fld] for k in ks]))
    ref_t2c = _a0m("T2_OOD", "gauss_2p00_v2", "mae_eta", ["T2c_ThinBed_Tuning"])
    ref_t1 = _a0m("T1_ConstQ", "gauss_2p00_v2", "mae_eta")
    b_t1, b_t2c = [], []
    for ak in a0_keys:
        v_t1 = _a0m("T1_ConstQ", ak, "mae_eta")
        v_t2c = _a0m("T2_OOD", ak, "mae_eta", ["T2c_ThinBed_Tuning"])
        if ak != "gauss_2p00_v2":
            if v_t1 < ref_t1:
                b_t1.append(f"`{ak}`({v_t1:.2f})")
            if v_t2c < ref_t2c:
                b_t2c.append(f"`{ak}`({v_t2c:.2f})")
        lbl = f"**`{ak}`**" if ak == "gauss_2p00_v2" else f"`{ak}`"
        parts.append(
            f"| {lbl} | {v_t1:.2f} | {_a0m('T1_ConstQ', ak, 'ci90_cov'):.2f} | "
            f"{_a0m('T2_OOD', ak, 'mae_eta', ['T2a_PosBend_Volve']):.2f} | {v_t2c:.2f} | "
            f"{_a0m('T2_OOD', ak, 'bias_eta', ['T2c_ThinBed_Tuning']):+.2f} | "
            f"{_a0m('T2_OOD', ak, 'ci90_cov', ['T2c_ThinBed_Tuning']):.2f} | "
            f"{_a0m('T2_OOD', ak, 'mae_eta'):.2f} | {_a0m('T3_BlindVolve', ak, 'mae_eta'):.2f} | "
            f"{_a0m('T4_Null_HighQ', ak, 'mae_eta', ['T4a_Null_Qinf_sp','T4b_Null_Qinf_dc']):.2f} | "
            f"{_a0m('T4_Null_HighQ', ak, 'act_rate_hard95', ['T4a_Null_Qinf_sp','T4b_Null_Qinf_dc']):.2f} |"
        )
    parts.append(f"- **反超主推 / 恶化项核查**：`T1` 低于 `gauss_2p00_v2`({ref_t1:.2f})：{'、'.join(b_t1) or '无'}；`T2c` 低于 `gauss_2p00_v2`({ref_t2c:.2f})：{'、'.join(b_t2c) or '无'}。")
    parts.append("")

    # 3. Fix 3 4-gate comparison table (T4 Q=inf, T4 Q=300, T1 weak Q120/Q200, T1 strong Q30/50/80, T1 all 10)
    parts.append("### A.4 WP-1 Fix 3：四类零假设门控对比（`UQW_Adapt_Bent`，全 14 前端）")
    parts.append("")
    parts.extend([
        "| 前端 | 门控 | `T4 Q=∞` Act | `T4 Q=∞` ΔSNR (dB) | `T4 Q=∞` `HF` | `T4 Q=300` ΔSNR | `T1 Q200` SNR | `T1 Q120` SNR | `T1` 10档 SNR | `T1` L0 | `T1` Lag (ms) | `T1` ΔvsNoGate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    t4a, t4b, t4c = (wp1["suites"]["T4_Null_HighQ"][k] for k in ("T4a_Null_Qinf_sp", "T4b_Null_Qinf_dc", "T4c_Weak_Q300_dc"))
    t1d = wp1["suites"]["T1_ConstQ"]
    for m in FRONTEND_METHODS:
        ng_t1 = float(np.mean([t1d[k]["gate_compare"][m]["UQW_Adapt_Bent__NoGate"]["snr_all"] for k in t1d]))
        for gm in ("NoGate", "Hard90", "Hard95", "SoftProb"):
            gk = f"UQW_Adapt_Bent__{gm}"
            act = 0.5 * (t4a["gate_compare"][m][gk]["active_frac"] + t4b["gate_compare"][m][gk]["active_frac"])
            ds_inf = 0.5 * (
                (t4a["gate_compare"][m][gk]["snr_all"] - t4a["backend_nogate"]["Uncomp"]["snr_all"])
                + (t4b["gate_compare"][m][gk]["snr_all"] - t4b["backend_nogate"]["Uncomp"]["snr_all"])
            )
            hf_inf = 0.5 * (t4a["gate_compare"][m][gk]["hf_45_75"] + t4b["gate_compare"][m][gk]["hf_45_75"])
            ds_300 = t4c["gate_compare"][m][gk]["snr_all"] - t4c["backend_nogate"]["Uncomp"]["snr_all"]
            s_200 = t1d["T1_Q200_sp_25dB"]["gate_compare"][m][gk]["snr_all"]
            s_120 = 0.5 * (t1d["T1_Q120_sp_25dB"]["gate_compare"][m][gk]["snr_all"] + t1d["T1_Q120_dc_25dB"]["gate_compare"][m][gk]["snr_all"])
            s_t1 = float(np.mean([t1d[k]["gate_compare"][m][gk]["snr_all"] for k in t1d]))
            l0_t1 = float(np.mean([t1d[k]["gate_compare"][m][gk]["corr_l0"] for k in t1d]))
            lg_t1 = float(np.mean([t1d[k]["gate_compare"][m][gk]["best_lag_ms"] for k in t1d]))
            parts.append(
                f"| `{m}` | `{gm}` | {act:.2f} | {ds_inf:+.2f} | {hf_inf:.2f} | {ds_300:+.2f} | "
                f"{s_200:.2f} | {s_120:.2f} | {s_t1:.2f} | {l0_t1:.4f} | {lg_t1:+.2f} | {s_t1 - ng_t1:+.2f} |"
            )
    parts.append("- **反超主推 / 恶化项核查**：`SoftProb` 因边界后验 `P(η>1.5)≈0.4–0.6` 仍保留半幅度补偿，在 `T4 Q=∞` 上显著劣于 `Hard95`/`Hard90`；全部 `T1` 弱衰减档 `Q=200` 的精确门控代价已全量明示。")
    parts.append("")

    # 4. WP-1 5 Backend Families (T1+T2+T3 pooled 23 tiers, Hard95 vs NoGate)
    parts.append("### A.5 WP-1 五类 1 ms 解析后端总表（`T1+T2+T3` 全 23 档均值，`Hard95` 门控）")
    parts.append("")
    sks = ["T1_ConstQ", "T2_OOD", "T3_BlindVolve"]
    parts.extend([
        "| 参考后端 | `SNR_all` (dB) | `SNR_deep` (dB) | `Corr_L0` | `Corr_BestLag` | `BestLag` (ms) | `HF_45_75` | `Time` (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rk in REF_BACKENDS:
        parts.append(
            f"| `{rk}` | {_mean_be(wp1, sks, 'backend_hard95', rk, 'snr_all'):.2f} | "
            f"{_mean_be(wp1, sks, 'backend_hard95', rk, 'snr_deep'):.2f} | "
            f"{_mean_be(wp1, sks, 'backend_hard95', rk, 'corr_l0'):.4f} | "
            f"{_mean_be(wp1, sks, 'backend_hard95', rk, 'corr_best_lag'):.4f} | "
            f"{_mean_be(wp1, sks, 'backend_hard95', rk, 'best_lag_ms'):+.2f} | "
            f"{_mean_be(wp1, sks, 'backend_hard95', rk, 'hf_45_75'):.2f} | "
            f"{_mean_be(wp1, sks, 'backend_hard95', rk, 'time_ms'):.2f} |"
        )
    parts.append("")
    parts.extend([
        "| 前端 | `UQW_Adapt` SNR (L0 / HF) | `UQW_Adapt_Bent` SNR (L0 / HF) | `UQWSym20_Adapt` SNR (L0 / HF) | `UQWSym20_Adapt_Bent` SNR (L0 / HF) | `SC_a_Dense` SNR (L0 / HF) | 总耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    p_snr = _mean_be(wp1, sks, "backend_hard95", "UQW_Adapt_Bent__Bayes_StudentT_SR_v2", "snr_all")
    be_beats = []
    for m in FRONTEND_METHODS:
        cells = []
        for fam in ADAPT_FAMILIES:
            bk = f"{fam}__{m}"
            sn = _mean_be(wp1, sks, "backend_hard95", bk, "snr_all")
            l0 = _mean_be(wp1, sks, "backend_hard95", bk, "corr_l0")
            hf = _mean_be(wp1, sks, "backend_hard95", bk, "hf_45_75")
            cells.append(f"{sn:.2f} ({l0:.3f} / {hf:.2f})")
            if fam == "UQW_Adapt_Bent" and m != "Bayes_StudentT_SR_v2" and sn > p_snr:
                be_beats.append(f"`{m}`({sn:.2f})")
        tt = _mean_be(wp1, sks, "backend_hard95", f"UQW_Adapt_Bent__{m}", "total_time_ms")
        parts.append(f"| `{m}` | " + " | ".join(cells) + f" | {tt:.1f} |")
    parts.append(f"- **反超主推 / 恶化项核查**：`UQW_Adapt_Bent` 23 档均值高于 `Bayes_StudentT_SR_v2`({p_snr:.2f} dB)：{'、'.join(be_beats) or '无'}（注：`T2g` 窄带尖峰同样放大了 `Oracle_UQW` 的 `HF_45_75`）。")
    parts.append("")

    # 5. T5 real Volve field probe table (all 14 methods x 4 windows)
    parts.append("### A.6 WP-1 `T5` 真实 Volve 实测探针全量表（4 窗口 × 全 14 方法，零 GT 泄漏）")
    parts.append("")
    parts.extend([
        "| 窗口 (VSP 调和 Q) | `logSNR_hi` v1→v2 | 方法 | `η_med` (`Q_med`) | `η_mean±std` | `σ_η_med` | `σ_lnQ` | `c2_med` (`guard`) | `p_act_med` (`Act95`) | `Misspec_P` |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pn, pv in wp1["t5_field_probe"].items():
        vq = pv["meta"]["vsp_harmonic_q_ref"]
        snr_txt = f"{pv['mean_log_snr_high_v1']:.2f}→{pv['mean_log_snr_high_v2']:.2f}"
        for m in FRONTEND_METHODS:
            d = pv["methods"][m]
            parts.append(
                f"| `{pn}` ({vq:.1f}) | {snr_txt} | `{m}` | {d['eta_median']:.2f} ({fmt_q(d['q_from_eta_median'])}) | "
                f"{d['eta_mean']:.2f}±{d['eta_std_across_blocks']:.2f} | {d['sigma_eta_median']:.2f} | "
                f"{d['sigma_lnq_med']:.3f} | {d['c2_median_1e3']:+.2f} ({d['c2_guard_1e3']:.2f}) | "
                f"{d['p_act_median']:.2f} ({d['act_rate_hard95']:.2f}) | {fmt(d['misspec_prob'])} |"
            )
    parts.append("- **反超主推 / 恶化项核查**：`T5` 无真实标签；`v1` 裸 `NPE_DR_v1` 的全线崩溃与 `v2` 裸 `NPE_DR_v2` 的恢复均全量列示。")
    parts.append("")

    # 6. WP-2 Layer A: H1 / H2 / H3 decomposition & Q_res sweeps
    parts.append("### A.7 WP-2 层 A：`P1_G5` 机理诊断（H1/H2/H3 统计检验 + 子带斜率 + 6 浅层锚点敏感性）")
    parts.append("")
    parts.extend([
        "| 数据 / 几何 | 口径 | `H1` 线性 `Q_eff` (`η±se`) | `H1` `R²` | `H2` 二次 `Q_eff` (`η±se`) | `H2` `c2` (1e-3, `±se`) | `H2` `R²` | `ΔAICc_w (H2-H1)` | `ΔAICc_u (H2-H1)` | `H1` 解释方差 | `H2` 增量方差 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tag, gd in man["layerA_h1_h2_h3_diag"].items():
        for ck in ("band_bg_H1_vs_H2", "fine_full_H1_vs_H2"):
            d = gd[ck]
            parts.append(
                f"| `{tag}` | `{ck}` | {fmt_q(d['H1_Q_eff'])} ({d['H1_eta']:.2f}±{d['H1_eta_se']:.2f}) | {d['H1_R2']:.3f} | "
                f"{fmt_q(d['H2_poly_Q_eff'])} ({d['H2_poly_eta']:.2f}±{d['H2_poly_eta_se']:.2f}) | "
                f"{d['H2_poly_c2_1e3']:+.3f}±{d['H2_poly_c2_se']:.3f} | {d['H2_poly_R2']:.3f} | "
                f"{d['delta_AICc_w_H2_minus_H1']:+.2f} | {d['delta_AICc_u_H2_minus_H1']:+.2f} | "
                f"{d['frac_var_explained_H1']*100:.1f}% | {d['frac_var_added_by_H2']*100:.1f}% |"
            )
    parts.append("- **反超主推 / 恶化项核查**：`ΔAICc < 0` 表示 `H2`（二次弯曲）优于 `H1`（线性常-Q）；`ΔAICc > 0` 表示 `H1` 更简洁充分。同时检查 `c2` 符号（`c2>0` 为高频走平，`c2<0` 为高频变陡）。")
    parts.append("")

    parts.extend([
        "#### 子带斜率拆解（`R0`, 浅锚 `Anc`, `R0_Eq`）",
        "",
        "| 数据 / 几何 | 子带 (Hz) | `slope(R0)` (/Hz) | `slope(Anc)` (/Hz) | `slope(R0_Eq)` (/Hz) | 等效 `η` | 等效 `Q_eff` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tag, gd in man["layerA_h1_h2_h3_diag"].items():
        for sbn, sbv in gd["subband_slopes"].items():
            parts.append(
                f"| `{tag}` | `{sbn}` | {sbv['slope_R0_per_Hz']:+.5f} | {sbv['slope_Anc_per_Hz']:+.5f} | "
                f"{sbv['slope_R0_Eq_per_Hz']:+.5f} | {sbv['eta_eff']:+.2f} | {fmt_q(sbv['Q_eff'])} |"
            )
    parts.append("- **反超主推 / 恶化项核查**：全量列出所有子带斜率，无删减。")
    parts.append("")

    parts.extend([
        "#### H3：6 组浅层锚点深度窗敏感性与去 `ω²` `PSAE-w2` 对比",
        "",
        "| 数据 / 几何 | 锚点窗 | `z` (m) | `Δτ_res` (s) | `β_PSAE1` | `Res_Slope (PSAE1)` | `Res_Slope (PSAE-w2)` | `Q_eff` | `Q=120` 预测斜率 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tag in ("volve25_sb2", "volve45_dsa"):
        for an, ad in man["layerA_h1_h2_h3_diag"][tag]["H3_anchor_sensitivity"].items():
            parts.append(
                f"| `{tag}` | `{an}` | {ad['z_range_m'][0]:.0f}–{ad['z_range_m'][1]:.0f} | {ad['dtau_to_res_s']:.3f} | "
                f"{ad['beta_psae1']:+.5f} | {ad['res_slope_psae1']:+.5f} | {ad['res_slope_psae_nw2']:+.5f} | "
                f"{fmt_q(ad['Q_eff'])} | {ad['predicted_slope_at_Q120']:+.5f} |"
            )
    parts.append("- **反超主推 / 恶化项核查**：逐窗列示 `Q=120` 预测残余斜率，核查是否所有锚点窗均指向 `Q=120` 正过冲。")
    parts.append("")

    # Source 2 self-estimation table
    parts.append("### A.8 WP-2 来源 2：`seq079` 零井泄漏（`F-5 / F-14 ±300 m` 屏蔽）背景自估全量表")
    parts.append("")
    parts.extend([
        "| 数据 / 几何 | 窗模式 | `Δτ` (s) | 估计器 | `η̂ ± σ_η` | `JK_SE` | `90% CI(η)` | `Q̂` | `σ̂_lnQ` | `ĉ2` (`guard`) | `p_act` | `Hard95` |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tag, td in man["source2_seq079_self"].items():
        for wm in ("2win", "4win"):
            wd = td[wm]
            for en, ev in wd["estimators"].items():
                ci = ev["ci90_eta"]
                parts.append(
                    f"| `{tag}` | `{wm}` | {wd['dtau_anc_to_res_s']:.3f} | `{en}` | "
                    f"{ev['eta_hat']:.2f}±{ev['sigma_eta']:.2f} | {fmt(ev.get('spatial_jk_se_eta'))} | "
                    f"[{ci[0]:.2f}, {ci[1]:.2f}] | {fmt_q(ev['Q_hat_display'])} | {ev['sigma_lnQ']:.3f} | "
                    f"{ev['c2_hat_1e3']:+.2f} ({ev['c2_guard_1e3']:.2f}) | {ev['p_act_1p5']:.3f} | "
                    f"{'ON' if ev['hard95_active'] else 'OFF'} |"
                )
    parts.append("- **反超主推 / 恶化项核查**：全部 4 几何 × 2 窗模式 × 6 估计器全量输出，含 `Hard95` 关机项。")
    parts.append("")

    # Layer A Q_res sweeps (Volve 4-25 & 4-45)
    parts.append("### A.9 WP-2 层 A `[Diagnostic Sweep]` 零 LU `Q_res` 扫描全量表")
    parts.append("")
    parts.extend([
        "#### Volve 4–25 Hz（`SoftDSA_Bent_v2 UQWSym20` / `UQW1b` / `W1b` / `IQ70`）",
        "",
        "| `Q_res` | 算子 | `Res_Slope` | `Curv_c2` (1e-3) | `Res_Cen` | `G_HF` | `Smile%` | `F5(30/tr)` | `F5_L0 (lag)` | `F5(80/tr)` | `F14(30)` | `F14_L0 (lag)` | `F14(80/tr)` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ql, qd in v25["layerA_q_sweep"].items():
        for opk in ("sb2_UQWSym20", "sb2_UQW1b", "sb2_W1b", "sb2_IQ70", "b2_UQWSym20", "str_UQWSym20"):
            d = qd[opk]
            parts.append(
                f"| `{ql}` | `{opk}` | {d['Res_Slope']:+.5f} | {d['Res_Curv_c2_1e3']:+.2f} | {d['Res_Cen']:.2f} | "
                f"{d['G_HF_18_24']:.3f} | {d['Smile_Frac']*100:.2f} | {d['F5_R0band']:.4f}/{d['F5_R0band_trunc']:.4f} | "
                f"{d['F5_ZeroLag']:+.3f} ({d['F5_BestLag_m']:+.0f}m) | {d['F5_Lag80']:.4f}/{d['F5_Lag80_trunc']:.4f} | "
                f"{d['F14_R0band']:+.3f} | {d['F14_ZeroLag']:+.3f} ({d['F14_BestLag_m']:+.0f}m) | "
                f"{d['F14_Lag80']:+.3f}/{d['F14_Lag80_trunc']:.3f} |"
            )
    parts.append("- **反超主推 / 恶化项核查**：`[Diagnostic Sweep]` 非盲扫描，全量列出 `F-5` 与 `F-14`（含负值与 `L0`/`lag`）。")
    parts.append("")

    parts.extend([
        "#### Volve 4–45 Hz 248 炮（`DSA UQWSym20` / `UQW1b` / `W1b` / `SoftDSARay UQWSym20`）",
        "",
        "| `Q_res` | 算子 | `Res_Slope` | `Curv_c2` | `Res_Cen` | `G_HF` | `Smile%` | `F5(30/tr)` | `F5_L0 (lag)` | `F5(80/tr)` | `F14(60/tr)` | `F14_L0` | `PSH_hf` | `ASH_hf` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ql, qd in v45["layerA_q_sweep"].items():
        for opk in ("dsa_UQWSym20", "dsa_UQW1b", "dsa_W1b", "sray_UQWSym20"):
            d = qd[opk]
            parts.append(
                f"| `{ql}` | `{opk}` | {d['Res_Slope']:+.5f} | {d['Res_Curv_c2_1e3']:+.2f} | {_pick(d['Res_Cen']):.2f} | "
                f"{d['G_HF_28_40']:.3f} | {_pick(d['Smile_Frac'])*100:.2f} | {d['F5_fix_mean']:.4f}/{d['F5_fix_trunc_mean']:.4f} | "
                f"{_pick(d['F5_ZeroLag']):+.3f} ({_pick(d['F5_BestLag_m']):+.0f}m) | {d['F5_Lag80_mean']:.4f}/{d['F5_Lag80_trunc_mean']:.4f} | "
                f"{d['F14_60m_mean']:+.3f}/{d['F14_60m_trunc_mean']:.3f} | {_pick(d['F14_ZeroLag']):+.3f} | "
                f"{fmt(d.get('psh_hf'), '.4f')} | {fmt(d.get('ash_hf'), '.4f')} |"
            )
    parts.append("- **反超主推 / 恶化项核查**：`[Diagnostic Sweep]` 非盲扫描，含配对劈分 `PSH_hf` 与独立源阵劈分 `ASH_hf`。")
    parts.append("")

    # Layer A (Q, c2) grids (compact zero-omission)
    parts.append("#### `(Q_res, c2)` 二维非盲扫描（Volve 4–25 Hz `sb2` 与 4–45 Hz `dsa` `Res_Slope / G_HF`）")
    parts.append("")
    parts.extend([
        "| `Q_res` | `c2` (1e-3) | `V25 Slope` | `V25 G_HF` | `V25 F5(30)` | `V25 F5_L0` | `V45 Slope` | `V45 G_HF` | `V45 F5(30)` | `V45 F5_L0` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for kn, d25 in v25["layerA_qc2_grid"].items():
        d45 = v45["layerA_qc2_grid"][kn]
        parts.append(
            f"| {d25['Q_use']:.0f} | {d25['c2_guard_1e3']:.2f} | {d25['Res_Slope']:+.5f} | {d25['G_HF_18_24']:.3f} | "
            f"{d25['F5_R0band']:.4f} | {d25['F5_ZeroLag']:+.3f} | {d45['Res_Slope']:+.5f} | {d45['G_HF_28_40']:.3f} | "
            f"{d45['F5_fix']:.4f} | {d45['F5_ZeroLag']:+.3f} |"
        )
    parts.append("- **反超主推 / 恶化项核查**：全量 20 组 `(Q, c2)` 组合均已列出。")
    parts.append("")

    # Layer B Volve 4-25 Hz full table (ALL methods!)
    parts.append("### A.10 WP-2 层 B：Volve 4–25 Hz 零井泄漏耦合全量表（全 45 方法 × 全指标）")
    parts.append("")
    parts.extend([
        "| 方法 | 来源 | `Q_use` | `σ_lnQ` | `c2_g` | `Res_Slope` | `Curv_c2` | `Res_Cen` | `G_HF` | `Smile%` | `F5(30/tr)` | `F5_L0 (lag)` | `F5(80/tr)` | `F14(30)` | `F14_L0 (lag)` | `F14(80/tr)` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    hero25 = "S2_sb2_UQWSym20_Adapt_Bent"
    h25_sl = abs(v25["layerB_methods"][hero25]["Res_Slope"])
    h25_f5 = v25["layerB_methods"][hero25]["F5_R0band"]
    b25_sl, b25_f5 = [], []
    for kn, d in v25["layerB_methods"].items():
        if kn != hero25:
            if abs(d["Res_Slope"]) < h25_sl:
                b25_sl.append(f"`{kn}`({d['Res_Slope']:+.4f})")
            if d["F5_R0band"] > h25_f5:
                b25_f5.append(f"`{kn}`({d['F5_R0band']:.4f})")
        lbl = f"**`{kn}`**" if kn == hero25 else f"`{kn}`"
        parts.append(
            f"| {lbl} | `{d['source_tag']}` | {fmt_q(d['Q_use'])} | {d['sigma_lnQ']:.2f} | {d['c2_guard_1e3']:.2f} | "
            f"{d['Res_Slope']:+.5f} | {d['Res_Curv_c2_1e3']:+.2f} | {d['Res_Cen']:.2f} | {d['G_HF_18_24']:.3f} | "
            f"{d['Smile_Frac']*100:.2f} | {d['F5_R0band']:.4f}/{d['F5_R0band_trunc']:.4f} | "
            f"{d['F5_ZeroLag']:+.3f} ({d['F5_BestLag_m']:+.0f}m) | {d['F5_Lag80']:.4f}/{d['F5_Lag80_trunc']:.4f} | "
            f"{d['F14_R0band']:+.3f} | {d['F14_ZeroLag']:+.3f} ({d['F14_BestLag_m']:+.0f}m) | "
            f"{d['F14_Lag80']:+.3f}/{d['F14_Lag80_trunc']:.3f} |"
        )
    parts.append(f"- **反超主推 / 恶化项核查**：`|Res_Slope|` 低于 `{hero25}`({h25_sl:.5f})：{len(b25_sl)} 项（{'、'.join(b25_sl[:8])}{' 等' if len(b25_sl)>8 else ''}）；`F5(30)` 高于 `{hero25}`({h25_f5:.4f})：{len(b25_f5)} 项（{'、'.join(b25_f5[:8])}{' 等' if len(b25_f5)>8 else ''}）。")
    parts.append("")

    # Layer B Volve 4-45 Hz 248-shot full table (ALL methods + Paired & Array Split-Half!)
    parts.append("### A.11 WP-2 层 B：Volve 4–45 Hz 248 炮零井泄漏耦合 + 双套劈分全量表（全 45 方法）")
    parts.append("")
    parts.extend([
        "| 方法 | `Q_use` | `σ` | `c2_g` | `Res_Slope` | `G_HF` | `Res_Cen` | `Smile%` | `F5(30/tr)` | `F5_L0 (lag)` | `F5(80)` | `F14(60/tr)` | `F14_L0` | `PSH(full/mid/hf)` | `PSH_hf(m0.6)` | `ASH_hf(m1/m0.6)` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    hero45 = "S2_dsa_UQWSym20_Adapt_Bent"
    h45_sl = abs(v45["layerB_methods"][hero45]["Res_Slope"])
    h45_psh06 = _pick(v45["paired_split_half"][hero45]["coh_hf"], 0)
    b45_sl, b45_psh = [], []
    for kn, d in v45["layerB_methods"].items():
        ps = v45["paired_split_half"][kn]
        ar = v45["array_split_half"][kn]
        is5 = isinstance(d["F5_fix"], list) and len(d["F5_fix"]) == 5
        cm = 2 if is5 else 0
        if kn != hero45:
            if abs(d["Res_Slope"]) < h45_sl:
                b45_sl.append(f"`{kn}`({d['Res_Slope']:+.4f})")
            if _pick(ps["coh_hf"], 0) > h45_psh06:
                b45_psh.append(f"`{kn}`({_pick(ps['coh_hf'],0):.4f})")
        lbl = f"**`{kn}`**" if kn == hero45 else f"`{kn}`"
        parts.append(
            f"| {lbl} | {fmt_q(d['Q_use'])} | {d['sigma_lnQ']:.2f} | {d['c2_guard_1e3']:.2f} | "
            f"{d['Res_Slope']:+.5f} | {d['G_HF_28_40']:.3f} | {_pick(d['Res_Cen'], cm):.2f} | {_pick(d['Smile_Frac'], cm)*100:.2f} | "
            f"{_pick(d['F5_fix'], cm):.4f}/{_pick(d['F5_fix_trunc'], cm):.4f} | "
            f"{_pick(d['F5_ZeroLag'], cm):+.3f} ({_pick(d['F5_BestLag_m'], cm):+.0f}m) | {_pick(d['F5_Lag80'], cm):.4f} | "
            f"{_pick(d['F14_60m'], cm):+.3f}/{d['F14_60m_trunc_mean']:+.3f} | {_pick(d['F14_ZeroLag'], cm):+.3f} | "
            f"{_pick(ps['coh_full'], cm):.4f}/{_pick(ps['coh_mid'], cm):.4f}/{_pick(ps['coh_hf'], cm):.4f} | "
            f"{_pick(ps['coh_hf'], 0):.4f} | {_pick(ar['coh_hf'], cm):.4f}/{_pick(ar['coh_hf'], 0):.4f} |"
        )
    parts.append(f"- **反超主推 / 恶化项核查**：`|Res_Slope|` 低于 `{hero45}`({h45_sl:.5f})：{len(b45_sl)} 项（{'、'.join(b45_sl[:8])}{' 等' if len(b45_sl)>8 else ''}）；`PSH_hf(m0.6)` 高于 `{hero45}`({h45_psh06:.4f})：{len(b45_psh)} 项（{'、'.join(b45_psh[:8])}{' 等' if len(b45_psh)>8 else ''}；注：高 `Q` 或 `R0_Eq` 因几乎不放大高频天然具有更高劈分相干，对比应同 `Q̂` 比较 `Sym20` vs `W1b/IQ70`）。")
    parts.append("")

    # Layer C P1_G6 drift table
    parts.append("### A.12 WP-2 层 C：`P1_G6` 延拓查表网格 `Smile_Frac` 尾差拆解表")
    parts.append("")
    lc = v45["layerC_p1_g6_drift"]
    parts.extend([
        "| 旧方法名 | 同算子延拓漂移 (`xg_old` vs `xg_ext`) | 旧前向差分复现 vs Nov-26 JSON | 中心差分 `xg_ext` vs Nov-26 JSON |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for lk, ld in lc["per_method"].items():
        parts.append(
            f"| `{lk}` | `{ld['same_eval_xg_old_vs_ext']:.3e}` | `{ld['fwd_ext_vs_legacy_json']:.3e}` | `{ld['cent_ext_vs_legacy_json']:.3e}` |"
        )
    parts.append(
        f"- **反超主推 / 恶化项核查**：最大同算子延拓漂移 `{lc['max_same_eval_smile_drift']:.3e}`，"
        f"最大旧前向差分复现漂移 `{lc['max_legacy_json_smile_drift_fwd']:.3e}`，"
        f"中心 vs 前向有限差分固有差异 `{lc['max_legacy_json_smile_drift_central']:.3e}`（对照 P1 拉伸网格 `6.932e-06`）。"
    )
    parts.append("")
    return "\n".join(parts)


# =============================================================================
# 3. Publication-Grade Diagnostic Figures (Colorblind-Safe, Zero Overlap)
# =============================================================================


def render_figures(data: dict[str, Any]) -> None:
    wp1, spec, man, v25, v45 = data["wp1"], data["spec"], data["man"], data["v25"], data["v45"]
    fdir = ROOT / "figures"
    fdir.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: WP-1 Stepwise Ablation (T1, T2c, T2h, T2_all, T3) + sigma_a0 trade-off ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax = axes[0]
    cats = ["T1\nConstQ", "T2c\nThinBed", "T2h\nHighCut", "T2 (7)\nLegacy", "T3\nBlindVolve"]
    t2_7 = [k for k in wp1["suites"]["T2_OOD"] if not k.startswith("T2h")]
    t2_h = ["T2h1_HighCut_60Hz", "T2h2_HighCut_70Hz"]
    m_show = [
        ("Bayes_StudentT_SR_v1", "BayT v1", PALETTE["v1"]),
        ("Bayes_StudentT_SR_fix1", "BayT +Fix1", PALETTE["fix1"]),
        ("Bayes_StudentT_SR_v2", "BayT v2", PALETTE["bay2"]),
        ("NPE_DR_v1", "NPE_DR v1", PALETTE["npe1"]),
        ("NPE_DR_v2", "NPE_DR v2", PALETTE["npe2"]),
        ("RNPE_DR_v1", "RNPE_DR v1", PALETTE["rnpe1"]),
        ("RNPE_DR_v2", "RNPE_DR v2", PALETTE["rnpe2"]),
    ]
    x = np.arange(len(cats))
    w = 0.115
    for i, (mk, lbl, col) in enumerate(m_show):
        vals = [
            _mean_fe(wp1, "T1_ConstQ", mk, "mae_eta"),
            float(wp1["suites"]["T2_OOD"]["T2c_ThinBed_Tuning"]["frontend"][mk]["mae_eta"]),
            _mean_fe(wp1, "T2_OOD", mk, "mae_eta", t2_h),
            _mean_fe(wp1, "T2_OOD", mk, "mae_eta", t2_7),
            _mean_fe(wp1, "T3_BlindVolve", mk, "mae_eta"),
        ]
        ax.bar(x + (i - 3) * w, vals, w, label=lbl, color=col, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("MAE(η = 1000/Q)")
    ax.set_title("A. WP-1 Stepwise Ablation: v1 → +Fix1(a0) → v2(+InBand)")
    ax.legend(ncol=2, fontsize=7.5, frameon=False, loc="upper left")

    ax2 = axes[1]
    a0_ord = ["gauss_0p35", "gauss_0p75", "gauss_1p25", "gauss_2p00_v2", "gauss_4p00", "gauss_inf", "profile_free", "studentt_nu2_0p35"]
    a0_lbl = ["0.35", "0.75", "1.25", "2.0*\n(v2)", "4.0", "∞", "Prof.", "St-t\n0.35"]
    xx = np.arange(len(a0_ord))
    y_t1 = [float(np.mean([d["sigma_a0_sensitivity"][k]["mae_eta"] for d in wp1["suites"]["T1_ConstQ"].values()])) for k in a0_ord]
    y_t2a = [wp1["suites"]["T2_OOD"]["T2a_PosBend_Volve"]["sigma_a0_sensitivity"][k]["mae_eta"] for k in a0_ord]
    y_t2c = [wp1["suites"]["T2_OOD"]["T2c_ThinBed_Tuning"]["sigma_a0_sensitivity"][k]["mae_eta"] for k in a0_ord]
    y_t3 = [float(np.mean([d["sigma_a0_sensitivity"][k]["mae_eta"] for d in wp1["suites"]["T3_BlindVolve"].values()])) for k in a0_ord]
    ax2.plot(xx, y_t2c, "o-", color=PALETTE["rnpe2"], lw=2.0, label="T2c ThinBed")
    ax2.plot(xx, y_t2a, "s--", color=PALETTE["fix1"], lw=1.6, label="T2a PosBend")
    ax2.plot(xx, y_t1, "^-", color=PALETTE["bay2"], lw=1.8, label="T1 ConstQ (10-tier)")
    ax2.plot(xx, y_t3, "d:", color=PALETTE["npe2"], lw=1.8, label="T3 BlindVolve (4-tier)")
    ax2.axvline(3, color="#666666", ls=":", lw=1.0)
    ax2.set_xticks(xx)
    ax2.set_xticklabels(a0_lbl, fontsize=8)
    ax2.set_xlabel("Intercept prior σ_a0 [s⁻¹]")
    ax2.set_ylabel("MAE(η)")
    ax2.set_title("B. Fix 1 Variance-Bias Trade-Off (Bayes_StudentT_SR)")
    ax2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fdir / "fig1_wp1_stepwise_ablation_and_a0_tradeoff.png")
    plt.close(fig)

    # --- Fig 2: Fix 2 High-Cut & Real Volve T5 + Fix 3 Null Gate ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax = axes[0]
    pnames = list(wp1["t5_field_probe"].keys())
    plbls = ["T5a\nF11 1.2-2.2s", "T5b\nF11 1.8-2.8s", "T5c\nST02 1.2-2.2s", "T5d\nST02 1.8-2.8s"]
    xp = np.arange(len(pnames))
    for off, mk, lbl, col, mrk in [
        (-0.24, "NPE_DR_v1", "NPE_DR v1 (OOB)", "#BBBBBB", "x"),
        (-0.08, "NPE_DR_v2", "NPE_DR v2 (InBand)", PALETTE["npe2"], "o"),
        (+0.08, "RNPE_DR_v2", "RNPE_DR v2", PALETTE["rnpe2"], "s"),
        (+0.24, "Bayes_StudentT_SR_v2", "BayesT v2", PALETTE["bay2"], "^"),
    ]:
        qs = [min(wp1["t5_field_probe"][p]["methods"][mk]["q_from_eta_median"] or 450.0, 450.0) for p in pnames]
        ax.scatter(xp + off, qs, s=70, color=col, marker=mrk, label=lbl, zorder=4)
    vsp_q = [wp1["t5_field_probe"][p]["meta"]["vsp_harmonic_q_ref"] for p in pnames]
    ax.plot(xp, vsp_q, "k--", lw=1.2, label="VSP harmonic ref")
    ax.axhspan(45.0, 400.0, color="#009E73", alpha=0.07, label="G2 box [45, 400]")
    ax.axhline(45.0, color="#CC3311", ls=":", lw=1.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Median Effective Q̂")
    ax.set_ylim(0, 430)
    ax.set_title("A. Fix 2 on Real Volve T5a–T5d (Bare NPE Crash Recovery)")
    ax.legend(fontsize=7.3, frameon=False, loc="upper left")

    ax2 = axes[1]
    gms = ["NoGate", "Hard90", "Hard95", "SoftProb"]
    xg = np.arange(len(gms))
    t4a = wp1["suites"]["T4_Null_HighQ"]["T4a_Null_Qinf_sp"]
    t4b = wp1["suites"]["T4_Null_HighQ"]["T4b_Null_Qinf_dc"]
    t1d = wp1["suites"]["T1_ConstQ"]
    for i, (mk, lbl, col) in enumerate([
        ("Bayes_StudentT_SR_v2", "BayesT v2", PALETTE["bay2"]),
        ("RNPE_DR_v2", "RNPE_DR v2", PALETTE["rnpe2"]),
        ("Huber_Quad_SR_v2", "Huber_Quad v2", PALETTE["fix1"]),
    ]):
        ds_null = [
            0.5 * (
                (t4a["gate_compare"][mk][f"UQW_Adapt_Bent__{g}"]["snr_all"] - t4a["backend_nogate"]["Uncomp"]["snr_all"])
                + (t4b["gate_compare"][mk][f"UQW_Adapt_Bent__{g}"]["snr_all"] - t4b["backend_nogate"]["Uncomp"]["snr_all"])
            )
            for g in gms
        ]
        ax2.bar(xg + (i - 1) * 0.25, ds_null, 0.23, color=col, label=f"{lbl} (T4 Q=∞ ΔSNR)")
        ng_t1 = float(np.mean([t1d[k]["gate_compare"][mk]["UQW_Adapt_Bent__NoGate"]["snr_all"] for k in t1d]))
        dt1 = [float(np.mean([t1d[k]["gate_compare"][mk][f"UQW_Adapt_Bent__{g}"]["snr_all"] for k in t1d])) - ng_t1 for g in gms]
        ax2.plot(xg + (i - 1) * 0.25, dt1, "o--", color="black", mfc=col, ms=5, lw=0.8)
    ax2.axhline(-1.0, color="#CC3311", ls=":", lw=1.0, label="G3 floor (-1.0 dB)")
    ax2.axhline(0.0, color="black", lw=0.7)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(gms)
    ax2.set_ylabel("ΔSNR [dB]  (bars: T4 vs Uncomp; dots: T1 vs NoGate)")
    ax2.set_title("B. Fix 3 Null-Hypothesis Gate Trade-Off (UQW_Adapt_Bent)")
    ax2.legend(fontsize=7.3, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(fdir / "fig2_wp1_fix2_t5_and_fix3_nullgate.png")
    plt.close(fig)

    # --- Fig 3: WP-2 Layer A Anatomy of P1_G5 Overshoot (H1 vs H2 vs H3) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))
    for idx, (tag, title, fmax) in enumerate([
        ("volve25_sb2", "A. Volve 4–25 Hz α(f) [sb2 bg]", 24.0),
        ("volve45_dsa", "B. Volve 4–45 Hz α(f) [dsa bg]", 40.0),
    ]):
        ax = axes[idx]
        s2 = man["source2_seq079_self"][tag]["2win"]
        fb = np.asarray(s2["band_centers_hz"])
        ab = np.asarray(s2["alpha_b"])
        se = np.asarray(s2["se_alpha_b"])
        h = man["layerA_h1_h2_h3_diag"][tag]["band_bg_H1_vs_H2"]
        fg = np.linspace(6.0, fmax, 120)
        y_q120 = h["H1_a0"] + math.pi * fg / 120.0 + (np.mean(ab) - (h["H1_a0"] + math.pi * np.mean(fb) / 120.0))
        y_h1 = h["H1_a0"] + math.pi * fg * (h["H1_eta"] / 1000.0)
        y_h2 = h["H2_poly_a0"] + math.pi * fg * (h["H2_poly_eta"] / 1000.0) - (h["H2_poly_c2_1e3"] * 1e-3 / 0.8) * np.maximum(fg - 10.0, 0.0) ** 2
        ax.errorbar(fb, ab, yerr=1.645 * se, fmt="ko", capsize=3, ms=5, label="seq079 bg ±90% JK")
        ax.plot(fg, y_q120, ":", color=PALETTE["q120"], lw=1.8, label="Assumed Q=120 slope")
        ax.plot(fg, y_h1, "-", color=PALETTE["bay2"], lw=2.0, label=f"H1 linear (Q={fmt_q(h['H1_Q_eff'])}, R²={h['H1_R2']:.2f})")
        ax.plot(fg, y_h2, "--", color=PALETTE["rnpe2"], lw=1.8, label=f"H2 quad (c2={h['H2_poly_c2_1e3']:+.2f}, ΔAICc={h['delta_AICc_w_H2_minus_H1']:+.1f})")
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("Apparent α(f) [s⁻¹]")
        ax.set_title(title)
        ax.legend(fontsize=7.1, frameon=False, loc="upper left")

    ax3 = axes[2]
    anc_names = list(man["layerA_h1_h2_h3_diag"]["volve25_sb2"]["H3_anchor_sensitivity"].keys())
    albls = [a.split("_", 1)[1].replace("_", "–") for a in anc_names]
    xa = np.arange(len(anc_names))
    s25_a = [man["layerA_h1_h2_h3_diag"]["volve25_sb2"]["H3_anchor_sensitivity"][a]["res_slope_psae1"] for a in anc_names]
    s45_a = [man["layerA_h1_h2_h3_diag"]["volve45_dsa"]["H3_anchor_sensitivity"][a]["res_slope_psae1"] for a in anc_names]
    p25_120 = [man["layerA_h1_h2_h3_diag"]["volve25_sb2"]["H3_anchor_sensitivity"][a]["predicted_slope_at_Q120"] for a in anc_names]
    p45_120 = [man["layerA_h1_h2_h3_diag"]["volve45_dsa"]["H3_anchor_sensitivity"][a]["predicted_slope_at_Q120"] for a in anc_names]
    ax3.plot(xa, s25_a, "o-", color=PALETTE["bay2"], label="V25 R0_Eq slope")
    ax3.plot(xa, p25_120, "o:", color=PALETTE["bay2"], alpha=0.6, label="V25 pred. Q=120")
    ax3.plot(xa, s45_a, "s-", color=PALETTE["rnpe2"], label="V45 R0_Eq slope")
    ax3.plot(xa, p45_120, "s:", color=PALETTE["rnpe2"], alpha=0.6, label="V45 pred. Q=120")
    ax3.axhline(0.0, color="black", lw=0.8)
    ax3.set_xticks(xa)
    ax3.set_xticklabels(albls, rotation=28, ha="right", fontsize=7.5)
    ax3.set_xlabel("Shallow Anchor Window z [m]")
    ax3.set_ylabel("Reservoir Spectral Slope [/Hz]")
    ax3.set_title("C. H3 Shallow Anchor Sensitivity")
    ax3.legend(fontsize=7.1, frameon=False)
    fig.tight_layout()
    fig.savefig(fdir / "fig3_wp2_p1g5_h1_h2_h3_anatomy.png")
    plt.close(fig)

    # --- Fig 4: WP-2 Layer A Zero-LU Q_res Sweep Curves (V25 & V45) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))
    qlbls = list(v25["layerA_q_sweep"].keys())
    xq = np.arange(len(qlbls))
    qtxt = [q.replace("Q_", "").replace("inf", "∞") for q in qlbls]

    ax = axes[0]
    ax.plot(xq, [v25["layerA_q_sweep"][q]["sb2_UQWSym20"]["Res_Slope"] for q in qlbls], "o-", color=PALETTE["bay2"], lw=2, label="V25 sb2 Sym20")
    ax.plot(xq, [v25["layerA_q_sweep"][q]["sb2_UQW1b"]["Res_Slope"] for q in qlbls], "^--", color=PALETTE["npe1"], lw=1.4, label="V25 sb2 UQW1b")
    ax.plot(xq, [v45["layerA_q_sweep"][q]["dsa_UQWSym20"]["Res_Slope"] for q in qlbls], "s-", color=PALETTE["rnpe2"], lw=2, label="V45 dsa Sym20")
    ax.plot(xq, [v45["layerA_q_sweep"][q]["dsa_UQW1b"]["Res_Slope"] for q in qlbls], "d--", color=PALETTE["fix1"], lw=1.4, label="V45 dsa UQW1b")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.axvline(2, color=PALETTE["q120"], ls=":", lw=1.2, label="Legacy Q=120")
    ax.set_xticks(xq); ax.set_xticklabels(qtxt)
    ax.set_xlabel("Assumed Sediment Q_res"); ax.set_ylabel("Reservoir Slope [/Hz]")
    ax.set_title("A. [Diagnostic] Zero-LU Q_res Sweep: Slope")
    ax.legend(fontsize=7.2, frameon=False)

    ax2 = axes[1]
    ax2.plot(xq, [v25["layerA_q_sweep"][q]["sb2_UQWSym20"]["F5_R0band"] for q in qlbls], "o-", color=PALETTE["bay2"], label="V25 F-5 (±30m)")
    ax2.plot(xq, [v25["layerA_q_sweep"][q]["sb2_UQWSym20"]["F5_ZeroLag"] for q in qlbls], "o:", color=PALETTE["bay2"], alpha=0.65, label="V25 F-5 L0")
    ax2.plot(xq, [v45["layerA_q_sweep"][q]["dsa_UQWSym20"]["F5_fix_mean"] for q in qlbls], "s-", color=PALETTE["rnpe2"], label="V45 F-5 (±30m)")
    ax2.plot(xq, [_pick(v45["layerA_q_sweep"][q]["dsa_UQWSym20"]["F5_ZeroLag"]) for q in qlbls], "s:", color=PALETTE["rnpe2"], alpha=0.65, label="V45 F-5 L0")
    ax2.axvline(2, color=PALETTE["q120"], ls=":", lw=1.0)
    ax2.set_xticks(xq); ax2.set_xticklabels(qtxt)
    ax2.set_xlabel("Assumed Sediment Q_res"); ax2.set_ylabel("Well-Tie Correlation")
    ax2.set_title("B. F-5 Best-Lag (±30m) & Zero-Lag (L0)")
    ax2.legend(fontsize=7.2, frameon=False)

    ax3 = axes[2]
    ax3.plot(xq, [v45["layerA_q_sweep"][q]["dsa_UQWSym20"]["psh_hf"] for q in qlbls], "s-", color=PALETTE["rnpe2"], lw=2, label="Paired SH HF (Sym20)")
    ax3.plot(xq, [v45["layerA_q_sweep"][q]["dsa_W1b"]["psh_hf"] for q in qlbls], "o--", color=PALETTE["v1"], lw=1.6, label="Paired SH HF (W1b)")
    ax3.plot(xq, [v45["layerA_q_sweep"][q]["dsa_UQWSym20"]["ash_hf"] for q in qlbls], "^:", color=PALETTE["npe2"], lw=1.6, label="Array SH HF (Sym20)")
    ax3.axvline(2, color=PALETTE["q120"], ls=":", lw=1.0)
    ax3.set_xticks(xq); ax3.set_xticklabels(qtxt)
    ax3.set_xlabel("Assumed Sediment Q_res"); ax3.set_ylabel("248-Shot Split-Half HF [28–40 Hz]")
    ax3.set_title("C. V45 High-Freq Repeatability vs Q_res")
    ax3.legend(fontsize=7.2, frameon=False)
    fig.tight_layout()
    fig.savefig(fdir / "fig4_wp2_zerolu_q_sweep.png")
    plt.close(fig)

    # --- Fig 5: WP-2 Layer B Blind Coupling Reservoir Spectra & Stepwise Chain ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    f25 = np.asarray(v25["f"])
    sp25 = v25["spec_res_key"]
    ax = axes[0]
    m25_p = (f25 >= 5.0) & (f25 <= 24.5)
    for k, lbl, col, ls in [
        ("sb2_R0_Eq", "R0_Eq (uncomp)", PALETTE["r0"], "--"),
        ("sb2_UQWSym20_Q120", "UQWSym20 (Q=120)", PALETTE["q120"], ":"),
        ("S2_sb2_UQWSym20_Adapt_Bent", "Src2 BayT_v2 Sym20_Bent", PALETTE["bay2"], "-"),
        ("S1_T5b_BayT_v2_Sym20_Bent", "Src1 T5b BayT_v2", PALETTE["npe2"], "-."),
        ("S1_T5d_BayT_v2_Sym20_Bent", "Src1 T5d BayT_v2", PALETTE["rnpe2"], "-."),
    ]:
        s = np.asarray(sp25[k])
        s = s / np.median(s[(f25 >= 10) & (f25 <= 14)])
        slv = v25["layerB_methods"][k]["Res_Slope"]
        ax.plot(f25[m25_p], np.log(np.maximum(s[m25_p], 1e-12)), ls=ls, color=col, lw=1.8, label=f"{lbl} ({slv:+.4f})")
    ax.axhline(0.0, color="#AAAAAA", lw=0.6)
    ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("Normalized ln S_res(f)")
    ax.set_title("A. Volve 4–25 Hz Blind-Coupled Reservoir Spectra")
    ax.legend(fontsize=7.2, frameon=False)

    f45 = np.asarray(v45["f"])
    sp45 = v45["spec_res_key"]
    ax2 = axes[1]
    m45_p = (f45 >= 5.0) & (f45 <= 42.0)
    for k, lbl, col, ls in [
        ("dsa_R0_Eq", "R0_Eq (uncomp)", PALETTE["r0"], "--"),
        ("dsa_UQWSym20_Q120", "UQWSym20 (Q=120)", PALETTE["q120"], ":"),
        ("S2_dsa_UQWSym20_Adapt_Bent", "Src2 BayT_v2 Sym20_Bent", PALETTE["bay2"], "-"),
        ("S1_T5b_BayT_v2_Sym20_Bent", "Src1 T5b BayT_v2", PALETTE["npe2"], "-."),
        ("S1_T5d_BayT_v2_Sym20_Bent", "Src1 T5d BayT_v2", PALETTE["rnpe2"], "-."),
    ]:
        s = np.asarray(sp45[k])
        s = s / np.median(s[(f45 >= 12) & (f45 <= 16)])
        slv = v45["layerB_methods"][k]["Res_Slope"]
        ax2.plot(f45[m45_p], np.log(np.maximum(s[m45_p], 1e-12)), ls=ls, color=col, lw=1.8, label=f"{lbl} ({slv:+.4f})")
    ax2.axhline(0.0, color="#AAAAAA", lw=0.6)
    ax2.set_xlabel("Frequency [Hz]"); ax2.set_ylabel("Normalized ln S_res(f)")
    ax2.set_title("B. Volve 4–45 Hz 248-Shot Blind-Coupled Spectra")
    ax2.legend(fontsize=7.2, frameon=False)
    fig.tight_layout()
    fig.savefig(fdir / "fig5_wp2_blind_coupled_spectra.png")
    plt.close(fig)

    # --- Fig 6: WP-2 Stepwise |Slope| Waterfall + Layer C P1_G6 Drift Bar ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    st_lbls = ["R0_Eq", "Q=120\nSym20", "+Blind Q̂\n(σ=0.45)", "+Data σ̂\nAdapt", "+Bend ĉ2\nGuard", "+Hard95\nGate"]
    k25_s = ["sb2_R0_Eq", "sb2_UQWSym20_Q120", "S2_sb2_UQWSym20_Qhat_sig0447", "S2_sb2_UQWSym20_Adapt", "S2_sb2_UQWSym20_Adapt_Bent", "S2_sb2_UQWSym20_Adapt_Bent_Gated"]
    k45_s = ["dsa_R0_Eq", "dsa_UQWSym20_Q120", "S2_dsa_UQWSym20_Qhat_sig0447", "S2_dsa_UQWSym20_Adapt", "S2_dsa_UQWSym20_Adapt_Bent", "S2_dsa_UQWSym20_Adapt_Bent_Gated"]
    xs = np.arange(len(st_lbls))
    ax.bar(xs - 0.18, [v25["layerB_methods"][k]["Res_Slope"] for k in k25_s], 0.34, color=PALETTE["bay2"], label="Volve 4–25 Hz (sb2)")
    ax.bar(xs + 0.18, [v45["layerB_methods"][k]["Res_Slope"] for k in k45_s], 0.34, color=PALETTE["rnpe2"], label="Volve 4–45 Hz 248s (dsa)")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(xs); ax.set_xticklabels(st_lbls, fontsize=8)
    ax.set_ylabel("Signed Reservoir Slope [/Hz]")
    ax.set_title("A. WP-2 Source 2 Stepwise Attribution (Overshoot Elimination)")
    ax.legend(fontsize=8, frameon=False)

    ax2 = axes[1]
    lc = v45["layerC_p1_g6_drift"]
    dlbls = ["P1 stretched\nxg (prior)", "Central FD\nvs Nov-26 fwd", "Legacy fwd FD\nxg_ext vs JSON", "Same-eval\nxg_old vs xg_ext"]
    dvals = [
        max(lc["prior_p1_stretched_grid_drift"], 1e-17),
        max(lc["max_legacy_json_smile_drift_central"], 1e-17),
        max(lc["max_legacy_json_smile_drift_fwd"], 1e-17),
        max(lc["max_same_eval_smile_drift"], 1e-17),
    ]
    cols = [PALETTE["q120"], PALETTE["fix1"], PALETTE["npe2"], PALETTE["bay2"]]
    bars = ax2.bar(np.arange(4), dvals, color=cols, width=0.55)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 1e-4)
    ax2.axhline(1e-12, color="#CC3311", ls="--", lw=1.1, label="G6 threshold (1e-12)")
    for b, dv in zip(bars, [lc["prior_p1_stretched_grid_drift"], lc["max_legacy_json_smile_drift_central"], lc["max_legacy_json_smile_drift_fwd"], lc["max_same_eval_smile_drift"]]):
        txt = "0.0" if dv == 0.0 else f"{dv:.2e}"
        ax2.text(b.get_x() + b.get_width() / 2, max(dv, 1e-17) * 1.9, txt, ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(np.arange(4)); ax2.set_xticklabels(dlbls, fontsize=8)
    ax2.set_ylabel("Max |ΔSmile_Frac| across 6 legacy methods")
    ax2.set_title("B. Layer C: P1_G6 Overburden Smile_Frac Drift Decomposition")
    ax2.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(fdir / "fig6_wp2_stepwise_and_p1g6_drift.png")
    plt.close(fig)
    print(f"Rendered 6 figures -> {fdir}")


# =============================================================================
# 4. 6-Iron-Rule + Zero-Paper-Jargon Integrity Auditor
# =============================================================================


def audit_report(report_path: Path) -> int:
    errs: list[str] = []
    if not report_path.exists():
        errs.append(f"MISSING_REPORT: {report_path}")
        print("\n".join(errs))
        print(f"AUDIT_ERRORS={len(errs)}")
        return len(errs)

    txt = report_path.read_text(encoding="utf-8")
    data = _load_all()

    # 1) Frozen hashes
    h_ok, h_errs = verify_hashes()
    if not h_ok:
        errs.extend(h_errs)

    # 2) Immutable archive byte-for-byte parity
    for fn in ("wp1_frontend_v2.json", "wp1_t5_coupling_inputs.json", "wp2_coupling_manifest.json", "wp2_volve25_coupling.json", "wp2_volve45_248_coupling.json"):
        p_live = ROOT / "results" / fn
        p_arc = ROOT / "results" / "v1_prereg_archive" / fn
        if not p_live.exists() or not p_arc.exists():
            errs.append(f"MISSING_ARCHIVE: {fn}")
        elif sha256_file(p_live) != sha256_file(p_arc):
            errs.append(f"ARCHIVE_DRIFT: {fn}")

    # 3) Iron Rule #1: Zero omission of methods (WP-1 14 methods + WP-2 all Layer B methods)
    for m in FRONTEND_METHODS:
        if m not in txt:
            errs.append(f"OMITTED_WP1_METHOD: {m}")
    for kn in data["v25"]["layerB_methods"]:
        if kn not in txt:
            errs.append(f"OMITTED_V25_METHOD: {kn}")
    for kn in data["v45"]["layerB_methods"]:
        if kn not in txt:
            errs.append(f"OMITTED_V45_METHOD: {kn}")
    if txt.count("反超主推 / 恶化项核查") < 12:
        errs.append(f"INSUFFICIENT_BEAT_AUDIT_ROWS: found {txt.count('反超主推 / 恶化项核查')}")

    # 4) Iron Rule #2: Wiring line references & activation evidence
    for tok in ("physics_core_v2.py", "estimators_v2.py", "uq_rtm_coupling_core.m", "PRE_RUN_HASHES.txt"):
        if tok not in txt:
            errs.append(f"MISSING_WIRING_REF: {tok}")

    # 5) Iron Rule #3: Zero-lag L0 + lag alongside best-lag
    for tok in ("F5_ZeroLag", "F5_L0", "F14_L0", "Corr_L0", "BestLag"):
        if tok not in txt and tok != "F5_ZeroLag":
            errs.append(f"MISSING_ZEROLAG_COL: {tok}")

    # 6) Iron Rule #4: Banned hype words & zero paper/reviewer/journal jargon
    for w in BANNED_HYPE:
        if w in txt:
            errs.append(f"BANNED_HYPE_WORD: {w}")
    for w in BANNED_PAPER_JARGON:
        if re.search(re.escape(w), txt, flags=re.IGNORECASE):
            errs.append(f"BANNED_PAPER_JARGON: {w}")

    # 7) Well exclusion >= 300 m verified from JSON
    for dsk in ("volve25", "volve45"):
        we = data["spec"][dsk]["well_exclusion"]
        if we["min_dist_F5_m"] < 300.0 or we["min_dist_F14_m"] < 300.0:
            errs.append(f"WELL_LEAKAGE_{dsk}: F5={we['min_dist_F5_m']}, F14={we['min_dist_F14_m']}")

    # 8) All 6 figures exist and are non-empty
    for fn in (
        "fig1_wp1_stepwise_ablation_and_a0_tradeoff.png",
        "fig2_wp1_fix2_t5_and_fix3_nullgate.png",
        "fig3_wp2_p1g5_h1_h2_h3_anatomy.png",
        "fig4_wp2_zerolu_q_sweep.png",
        "fig5_wp2_blind_coupled_spectra.png",
        "fig6_wp2_stepwise_and_p1g6_drift.png",
    ):
        fp = ROOT / "figures" / fn
        if not fp.exists() or fp.stat().st_size < 10_000:
            errs.append(f"MISSING_OR_EMPTY_FIGURE: {fn}")

    # 9) Every G0-G6 verdict tag explicitly reported in report
    verdict = compute_verdict(data, audit_errors=len(errs))
    for gk, gv in verdict["gates"].items():
        short = gk.split("_", 1)[0]
        if short not in txt:
            errs.append(f"MISSING_GATE_ID: {short}")
        status_str = "PASS" if gv["pass"] else "FAIL"
        if not re.search(rf"{short}.*{status_str}", txt):
            errs.append(f"GATE_STATUS_NOT_FOUND: {short} -> {status_str}")

    log_lines = [f"REPORT={report_path}"]
    for e in errs:
        log_lines.append(f"ERR: {e}")
    log_lines.append(f"AUDIT_ERRORS={len(errs)}")
    log_txt = "\n".join(log_lines) + "\n"
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / "integrity_audit.log").write_text(log_txt, encoding="utf-8")
    print(log_txt, end="")
    return len(errs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock-hashes", action="store_true")
    ap.add_argument("--verify-hashes", action="store_true")
    ap.add_argument("--export-all", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--report", type=str, default="RESULTS_ZH.md")
    args = ap.parse_args()

    if args.lock_hashes:
        lock_hashes()
    if args.verify_hashes:
        ok, errs = verify_hashes()
        print("HASHES_OK=" + str(ok))
        for e in errs:
            print(" ", e)
        if not ok:
            sys.exit(1)
    if args.export_all:
        data = _load_all()
        verdict = compute_verdict(data)
        vp = ROOT / "results" / "prereg_verdict.json"
        vp.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== G0-G6 Verdict: {verdict['summary']['passed']}/{verdict['summary']['total']} PASS ===")
        for gk, gv in verdict["gates"].items():
            print(f"  {gk:36s}: {'PASS' if gv['pass'] else 'FAIL'}")
        tbl = export_all_tables(data, verdict)
        tp = ROOT / "results" / "exported_tables_zh.md"
        tp.write_text(tbl, encoding="utf-8")
        print(f"Exported tables -> {tp} ({len(tbl)} chars)")
        render_figures(data)
    if args.audit:
        rp = Path(args.report)
        if not rp.is_absolute():
            rp = ROOT / rp
        n_err = audit_report(rp)
        # Refresh prereg_verdict.json with final audit_errors value
        if n_err == 0:
            data = _load_all()
            verdict = compute_verdict(data, audit_errors=0)
            (ROOT / "results" / "prereg_verdict.json").write_text(
                json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        if n_err > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
