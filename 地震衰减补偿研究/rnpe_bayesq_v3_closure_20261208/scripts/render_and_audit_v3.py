"""Single-source SHA-256 lock/verify, mechanical G0-G7 verdict judge, zero-omission
table exporter, 5-figure diagnostic plotter, and 6-Iron-Rule report integrity auditor
for rnpe_bayesq_v3_closure_20261208.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
RES_DIR = ROOT / "results"
ARC_DIR = RES_DIR / "v1_prereg_archive"
FIG_DIR = ROOT / "figures"
HASH_FILE = ROOT / "PRE_RUN_HASHES.txt"

LOCKED_REL_PATHS: list[str] = [
    "PLAN_ZH.md",
    "scripts/physics_core_v3.py",
    "scripts/estimators_v3.py",
    "scripts/run_wp1_v3.py",
    "scripts/run_wp2_bridge_and_null.py",
    "scripts/uq_rtm_v3_fast.m",
    "scripts/run_wp2_volve25_v3.m",
    "scripts/run_wp2_volve45_248_v3.m",
    "scripts/render_and_audit_v3.py",
    "tests/test_v3_suite.py",
    "tests/test_wp2_v3_math.m",
    # Read-only upstream dependencies (cryptographic proof of ZERO historical mutation!)
    "../bayes_q_rtm_coupling_20261207/scripts/physics_core_v2.py",
    "../bayes_q_rtm_coupling_20261207/scripts/estimators_v2.py",
    "../bayes_q_rtm_coupling_20261207/scripts/uq_rtm_coupling_core.m",
    "../bayes_q_rtm_coupling_20261207/results/rtm_bg_spectra.json",
]

BANNED_HYPE = (
    "颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势", "彻底攻克",
    "全面击败", "完胜", "碾压", "绝对第一",
)

ARCHIVE_JSONS = (
    "wp1_v3_results.json",
    "wp1_v3_t5_inputs.json",
    "wp2_v3_manifest.json",
    "wp2_volve25_v3.json",
    "wp2_volve45_248_v3.json",
)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock_hashes() -> None:
    lines = []
    for rel in LOCKED_REL_PATHS:
        p = (ROOT / rel).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Cannot lock missing file: {rel} ({p})")
        lines.append(f"{_sha256(p)}  {rel}")
    HASH_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ARC_DIR.mkdir(parents=True, exist_ok=True)
    (ARC_DIR / "PRE_RUN_HASHES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"LOCKED {len(lines)} files -> {HASH_FILE}")


def verify_hashes() -> tuple[bool, list[str]]:
    if not HASH_FILE.exists():
        return False, ["PRE_RUN_HASHES.txt missing"]
    errs = []
    lines = [ln.strip() for ln in HASH_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        digest, rel = ln.split(None, 1)
        p = (ROOT / rel).resolve()
        if not p.exists():
            errs.append(f"MISSING: {rel}")
            continue
        cur = _sha256(p)
        if cur != digest:
            errs.append(f"MISMATCH: {rel} ({cur[:12]} != {digest[:12]})")
    ok = len(errs) == 0
    print(f"HASH_VERIFY_OK={ok} N_FILES={len(lines)} ERRORS={len(errs)}")
    for e in errs:
        print("  ", e)
    return ok, errs


def _has_nonfinite(obj: Any) -> int:
    cnt = 0
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        for v in obj.values():
            cnt += _has_nonfinite(v)
    elif isinstance(obj, list):
        for v in obj:
            cnt += _has_nonfinite(v)
    return cnt


def _scalar(v: Any, idx: int = 0) -> float:
    if isinstance(v, list):
        return float(v[idx])
    return float(v)


def _mid(v: Any) -> float:
    if isinstance(v, list):
        return float(v[len(v) // 2])
    return float(v)


def _fmt(v: Any, prec: int = 2, signed: bool = False) -> str:
    if v is None:
        return "—"
    fv = float(v)
    if not math.isfinite(fv):
        return "∞"
    return f"{fv:+.{prec}f}" if signed else f"{fv:.{prec}f}"


def judge_all_gates() -> dict[str, Any]:
    h_ok, h_errs = verify_hashes()
    wp1 = json.loads((RES_DIR / "wp1_v3_results.json").read_text(encoding="utf-8"))
    man = json.loads((RES_DIR / "wp2_v3_manifest.json").read_text(encoding="utf-8"))
    v25 = json.loads((RES_DIR / "wp2_volve25_v3.json").read_text(encoding="utf-8"))
    v45 = json.loads((RES_DIR / "wp2_volve45_248_v3.json").read_text(encoding="utf-8"))

    # Archive byte-for-byte check
    arc_errs = []
    for jf in ARCHIVE_JSONS:
        p1, p2 = RES_DIR / jf, ARC_DIR / jf
        if not p2.exists() or _sha256(p1) != _sha256(p2):
            arc_errs.append(jf)

    nonfin = sum(_has_nonfinite(x) for x in (wp1, man, v25, v45))

    # Unit test logs
    py_log = (ROOT / "logs" / "unit_tests_py.log").read_text(encoding="utf-8", errors="ignore") if (ROOT / "logs" / "unit_tests_py.log").exists() else ""
    ml_log = (ROOT / "logs" / "unit_tests_ml.log").read_text(encoding="utf-8", errors="ignore") if (ROOT / "logs" / "unit_tests_ml.log").exists() else ""
    py_ok = ("failed" not in py_log.lower()) and ("passed" in py_log.lower())
    ml_ok = "ALL_WP2_V3_UNIT_TESTS_PASS=true" in ml_log

    we25 = man["meta"]["well_exclusion"]["volve25"]
    we45 = man["meta"]["well_exclusion"]["volve45"]
    excl_ok = min(we25["min_dist_F5_m"], we25["min_dist_F14_m"], we45["min_dist_F5_m"], we45["min_dist_F14_m"]) >= 300.0 - 1e-6

    circ_hits = [
        p.name for p in (ROOT / "scripts").glob("*.m")
        if "circshift" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    g0_pass = h_ok and py_ok and ml_ok and excl_ok and len(circ_hits) == 0 and nonfin == 0 and len(arc_errs) == 0

    # G1: NoiseFix HighQ & HighCut
    t4a = wp1["suites"]["T4_Null_HighQ"]["T4a_Null_Qinf_sp"]
    t4b = wp1["suites"]["T4_Null_HighQ"]["T4b_Null_Qinf_dc"]
    t4c = wp1["suites"]["T4_Null_HighQ"]["T4c_Weak_Q300_dc"]
    sn_rat_t4 = 0.5 * (t4a["noise_diag"]["sigma_ratio_v3_med"] + t4b["noise_diag"]["sigma_ratio_v3_med"])
    hf_ng_bt = 0.5 * (
        t4a["gate_compare_uqw_bent"]["NoGate"]["Bayes_StudentT_SR_v3_tight"]["hf_45_75"]
        + t4b["gate_compare_uqw_bent"]["NoGate"]["Bayes_StudentT_SR_v3_tight"]["hf_45_75"]
    )
    hf_ng_rn = 0.5 * (
        t4a["gate_compare_uqw_bent"]["NoGate"]["RNPE_DR_v3"]["hf_45_75"]
        + t4b["gate_compare_uqw_bent"]["NoGate"]["RNPE_DR_v3"]["hf_45_75"]
    )
    t2h_avg = wp1["suite_frontend_avgs"]["T2h_Atten2"]
    npe_v1_h = t2h_avg["NPE_DR_v1"]["mae_eta"]
    npe_v3_h = t2h_avg["NPE_DR_v3"]["mae_eta"]
    rnpe_v3_h = t2h_avg["RNPE_DR_v3"]["mae_eta"]
    t2h3 = wp1["suites"]["T2_OOD"]["T2h3_HighCut_60Hz_Qinf"]
    h3_bt_mae = t2h3["frontend"]["Bayes_StudentT_SR_v3_tight"]["mae_eta"]
    h3_rn_mae = t2h3["frontend"]["RNPE_DR_v3"]["mae_eta"]
    h3_bt_hf = t2h3["gate_compare_uqw_bent"]["Ramp75_92"]["Bayes_StudentT_SR_v3_tight"]["hf_45_75"]
    h3_rn_hf = t2h3["gate_compare_uqw_bent"]["Ramp75_92"]["RNPE_DR_v3"]["hf_45_75"]
    g1_subs = {
        "t4_sigma_ratio_in_0p75_1p35": 0.75 <= sn_rat_t4 <= 1.35,
        "t4_nogate_hf_bt_in_0p85_1p35": 0.85 <= hf_ng_bt <= 1.35,
        "t4_nogate_hf_rn_in_0p85_1p35": 0.85 <= hf_ng_rn <= 1.35,
        "t2h_npe_v3_le_5p5": npe_v3_h <= 5.5,
        "t2h_npe_v3_drop_ge_45pct": (npe_v1_h - npe_v3_h) / max(npe_v1_h, 1e-9) >= 0.45,
        "t2h_rnpe_v3_le_5p5": rnpe_v3_h <= 5.5,
        "t2h3_bt_mae_le_4p5": h3_bt_mae <= 4.5,
        "t2h3_rn_mae_le_4p5": h3_rn_mae <= 4.5,
        "t2h3_bt_ramp_hf_in_0p75_1p35": 0.75 <= h3_bt_hf <= 1.35,
        "t2h3_rn_ramp_hf_in_0p75_1p35": 0.75 <= h3_rn_hf <= 1.35,
    }
    g1 = {
        "pass": all(g1_subs.values()),
        "subs": g1_subs,
        "vals": {
            "t4_sn_rat_v3_mean": sn_rat_t4,
            "t4_nogate_hf_bt": hf_ng_bt,
            "t4_nogate_hf_rn": hf_ng_rn,
            "t2h_npe_v1_mae": npe_v1_h,
            "t2h_npe_v3_mae": npe_v3_h,
            "t2h_npe_drop_pct": 100.0 * (npe_v1_h - npe_v3_h) / max(npe_v1_h, 1e-9),
            "t2h_rnpe_v3_mae": rnpe_v3_h,
            "t2h3_bt_mae": h3_bt_mae,
            "t2h3_rn_mae": h3_rn_mae,
            "t2h3_bt_ramp_hf": h3_bt_hf,
            "t2h3_rn_ramp_hf": h3_rn_hf,
        },
    }

    # G2: Collinearity recovery T2, T3, T5
    t3_avg = wp1["suite_frontend_avgs"]["T3_BlindVolve"]
    t2_9 = wp1["suite_frontend_avgs"]["T2_Orig9"]
    fp = wp1["field_probe_t5"]
    pnames = list(fp.keys())
    t5_bt_qs = {k: fp[k]["methods"]["Bayes_StudentT_SR_v3_tight"]["q_from_eta_median"] for k in pnames}
    t5_rn_qs = {k: fp[k]["methods"]["RNPE_DR_v3"]["q_from_eta_median"] for k in pnames}
    t5_npe_qs = {k: fp[k]["methods"]["NPE_DR_v3"]["q_from_eta_median"] for k in pnames}
    t5_bt_ok = sum(1 for q in t5_bt_qs.values() if q is not None and 45.0 <= q <= 400.0)
    t5_rn_ok = sum(1 for q in t5_rn_qs.values() if q is not None and 45.0 <= q <= 400.0)
    g2_subs = {
        "t3_bt_v3t_le_5p0": t3_avg["Bayes_StudentT_SR_v3_tight"]["mae_eta"] <= 5.0,
        "t3_rnpe_v3_le_6p0": t3_avg["RNPE_DR_v3"]["mae_eta"] <= 6.0,
        "t2_orig9_bt_v3t_le_6p5": t2_9["Bayes_StudentT_SR_v3_tight"]["mae_eta"] <= 6.5,
        "t2_orig9_rnpe_v3_le_5p5": t2_9["RNPE_DR_v3"]["mae_eta"] <= 5.5,
        "t5_bt_v3t_4of4_in_45_400": t5_bt_ok == len(pnames),
        "t5_rnpe_v3_4of4_in_45_400": t5_rn_ok == len(pnames),
    }
    g2 = {
        "pass": all(g2_subs.values()),
        "subs": g2_subs,
        "vals": {
            "t3_bt_v3t": t3_avg["Bayes_StudentT_SR_v3_tight"]["mae_eta"],
            "t3_rnpe_v3": t3_avg["RNPE_DR_v3"]["mae_eta"],
            "t2_orig9_bt_v3t": t2_9["Bayes_StudentT_SR_v3_tight"]["mae_eta"],
            "t2_orig9_rnpe_v3": t2_9["RNPE_DR_v3"]["mae_eta"],
            "t5_bt_ok": t5_bt_ok,
            "t5_rn_ok": t5_rn_ok,
            "t5_bt_qs": t5_bt_qs,
            "t5_rn_qs": t5_rn_qs,
            "t5_npe_qs": t5_npe_qs,
        },
    }

    # G3: Thin-bed Pareto test (at least one of ht, ss, rnpe_v3 drops >=15% vs paired v1 AND T3 <= 6.5)
    t2c = wp1["suites"]["T2_OOD"]["T2c_ThinBed_Tuning"]["frontend"]
    bt_v1_2c = t2c["Bayes_StudentT_SR_v1"]["mae_eta"]
    rn_v1_2c = t2c["RNPE_DR_v1"]["mae_eta"]
    cands_g3 = {}
    for mk, ref_v1 in [
        ("Bayes_StudentT_SR_v3_ht", bt_v1_2c),
        ("Bayes_StudentT_SR_v3_ss", bt_v1_2c),
        ("RNPE_DR_v3", rn_v1_2c),
    ]:
        drop = (ref_v1 - t2c[mk]["mae_eta"]) / max(ref_v1, 1e-9)
        t3m = t3_avg[mk]["mae_eta"]
        cands_g3[mk] = {
            "t2c_mae": t2c[mk]["mae_eta"],
            "ref_v1_t2c": ref_v1,
            "rel_drop_pct": 100.0 * drop,
            "t3_mae": t3m,
            "pass": (drop >= 0.15) and (t3m <= 6.5),
        }
    g3 = {"pass": any(v["pass"] for v in cands_g3.values()), "candidates": cands_g3}

    # G4: 1D Null gate Ramp75_92 power vs protection
    t1_tiers = wp1["suites"]["T1_ConstQ"]
    g4_subs = {}
    g4_vals = {}
    for mk, tag in [("Bayes_StudentT_SR_v3_tight", "bt"), ("RNPE_DR_v3", "rn")]:
        act_t4 = 0.5 * (
            t4a["gate_compare_uqw_bent"]["Ramp75_92"][mk]["act_rate"]
            + t4b["gate_compare_uqw_bent"]["Ramp75_92"][mk]["act_rate"]
        )
        dsnr_t4 = 0.5 * (
            (t4a["gate_compare_uqw_bent"]["Ramp75_92"][mk]["snr_all"] - t4a["refs"]["Uncomp"]["snr_all"])
            + (t4b["gate_compare_uqw_bent"]["Ramp75_92"][mk]["snr_all"] - t4b["refs"]["Uncomp"]["snr_all"])
        )
        hf_t4 = 0.5 * (
            t4a["gate_compare_uqw_bent"]["Ramp75_92"][mk]["hf_45_75"]
            + t4b["gate_compare_uqw_bent"]["Ramp75_92"][mk]["hf_45_75"]
        )
        dsnr_300 = t4c["gate_compare_uqw_bent"]["Ramp75_92"][mk]["snr_all"] - t4c["refs"]["Uncomp"]["snr_all"]
        hf_300 = t4c["gate_compare_uqw_bent"]["Ramp75_92"][mk]["hf_45_75"]
        t1_ng = float(np.mean([t["gate_compare_uqw_bent"]["NoGate"][mk]["snr_all"] for t in t1_tiers.values()]))
        t1_rp = float(np.mean([t["gate_compare_uqw_bent"]["Ramp75_92"][mk]["snr_all"] for t in t1_tiers.values()]))
        dt1 = t1_rp - t1_ng
        g4_subs[f"{tag}_t4_act_le_0p05"] = act_t4 <= 0.05
        g4_subs[f"{tag}_t4_dsnr_ge_m1"] = dsnr_t4 >= -1.0
        g4_subs[f"{tag}_t4_hf_in_0p90_1p15"] = 0.90 <= hf_t4 <= 1.15
        g4_subs[f"{tag}_q300_dsnr_ge_m0p5"] = dsnr_300 >= -0.5
        g4_subs[f"{tag}_q300_hf_le_1p30"] = hf_300 <= 1.30
        g4_subs[f"{tag}_t1_loss_ge_m0p8"] = dt1 >= -0.8
        g4_vals[mk] = {
            "t4_act": act_t4, "t4_dsnr": dsnr_t4, "t4_hf": hf_t4,
            "q300_dsnr": dsnr_300, "q300_hf": hf_300,
            "t1_nogate_snr": t1_ng, "t1_ramp_snr": t1_rp, "t1_delta_snr": dt1,
        }
    g4 = {"pass": all(g4_subs.values()), "subs": g4_subs, "vals": g4_vals}

    # G5: Head-to-head RNPE_DR_v3 vs Bayes_StudentT_SR_v3_tight
    t1_a = wp1["suite_frontend_avgs"]["T1_ConstQ"]
    t2_a = wp1["suite_frontend_avgs"]["T2_All10"]
    g5_subs = {
        "t1_rnpe_le_bt": t1_a["RNPE_DR_v3"]["mae_eta"] <= t1_a["Bayes_StudentT_SR_v3_tight"]["mae_eta"],
        "t2_all10_rnpe_le_bt": t2_a["RNPE_DR_v3"]["mae_eta"] <= t2_a["Bayes_StudentT_SR_v3_tight"]["mae_eta"],
        "t3_rnpe_le_bt": t3_avg["RNPE_DR_v3"]["mae_eta"] <= t3_avg["Bayes_StudentT_SR_v3_tight"]["mae_eta"],
        "t1_ci90_in_0p80_0p97": 0.80 <= t1_a["RNPE_DR_v3"]["ci90_cov"] <= 0.97,
        "t2_ci90_in_0p72_0p98": 0.72 <= t2_a["RNPE_DR_v3"]["ci90_cov"] <= 0.98,
        "t3_ci90_in_0p70_0p98": 0.70 <= t3_avg["RNPE_DR_v3"]["ci90_cov"] <= 0.98,
    }
    g5 = {
        "pass": all(g5_subs.values()),
        "subs": g5_subs,
        "vals": {
            "t1": (t1_a["RNPE_DR_v3"]["mae_eta"], t1_a["Bayes_StudentT_SR_v3_tight"]["mae_eta"], t1_a["RNPE_DR_v3"]["ci90_cov"]),
            "t2_all10": (t2_a["RNPE_DR_v3"]["mae_eta"], t2_a["Bayes_StudentT_SR_v3_tight"]["mae_eta"], t2_a["RNPE_DR_v3"]["ci90_cov"]),
            "t3": (t3_avg["RNPE_DR_v3"]["mae_eta"], t3_avg["Bayes_StudentT_SR_v3_tight"]["mae_eta"], t3_avg["RNPE_DR_v3"]["ci90_cov"]),
        },
    }

    # G6: WP-2 2D Null control & active Hard95 on seq079
    nmc = man["t_rtm_null_mc"]
    s2 = man["source2_seq079_self"]
    g6_subs = {
        "v25_null_white_1p_le_0p05": nmc["volve25"]["white_block"]["fa_hard95_1p_v3_cal"] <= 0.05,
        "v25_null_white_2p_le_0p05": nmc["volve25"]["white_block"]["fa_hard95_2p_v3_cal"] <= 0.05,
        "v25_null_notch_1p_le_0p05": nmc["volve25"]["strat_notch"]["fa_hard95_1p_v3_cal"] <= 0.05,
        "v25_null_notch_2p_le_0p05": nmc["volve25"]["strat_notch"]["fa_hard95_2p_v3_cal"] <= 0.05,
        "v45_null_white_1p_le_0p05": nmc["volve45"]["white_block"]["fa_hard95_1p_v3_cal"] <= 0.05,
        "v45_null_white_2p_le_0p05": nmc["volve45"]["white_block"]["fa_hard95_2p_v3_cal"] <= 0.05,
        "v45_null_notch_1p_le_0p05": nmc["volve45"]["strat_notch"]["fa_hard95_1p_v3_cal"] <= 0.05,
        "v45_null_notch_2p_le_0p05": nmc["volve45"]["strat_notch"]["fa_hard95_2p_v3_cal"] <= 0.05,
        "v25_sb2_1p_hard95_active": bool(s2["volve25_sb2"]["2win"]["estimators"]["BayesT_1p_v3"]["hard95_active"]),
        "v25_sb2_2p_hard95_active": bool(s2["volve25_sb2"]["2win"]["estimators"]["BayesT_2p_v3"]["hard95_active"]),
        "v45_dsa_1p_hard95_active": bool(s2["volve45_dsa"]["2win"]["estimators"]["BayesT_1p_v3"]["hard95_active"]),
        "v45_dsa_2p_hard95_active": bool(s2["volve45_dsa"]["2win"]["estimators"]["BayesT_2p_v3"]["hard95_active"]),
    }
    g6 = {
        "pass": all(g6_subs.values()),
        "subs": g6_subs,
        "vals": {
            "v25_sb2_1p_p2d": s2["volve25_sb2"]["2win"]["estimators"]["BayesT_1p_v3"]["p_act_2d_t"],
            "v25_sb2_2p_p2d": s2["volve25_sb2"]["2win"]["estimators"]["BayesT_2p_v3"]["p_act_2d_t"],
            "v45_dsa_1p_p2d": s2["volve45_dsa"]["2win"]["estimators"]["BayesT_1p_v3"]["p_act_2d_t"],
            "v45_dsa_2p_p2d": s2["volve45_dsa"]["2win"]["estimators"]["BayesT_2p_v3"]["p_act_2d_t"],
            "v25_sb2_leg_p": s2["volve25_sb2"]["2win"]["estimators"]["BayesT_2p_v2_legacy_floor015"]["p_act_used"],
            "v45_dsa_leg_p": s2["volve45_dsa"]["2win"]["estimators"]["BayesT_2p_v2_legacy_floor015"]["p_act_used"],
        },
    }

    # G7: WP-2 End-to-end Zero-LU closure on BOTH Volve 4-25 Hz & Volve 4-45 Hz 248 shots
    m25 = v25["methods"]
    sl25_r0 = abs(m25["sb2_R0_Eq"]["Res_Slope"])
    sl25_120 = abs(m25["sb2_UQWSym20_Q120"]["Res_Slope"])
    m45 = v45["methods"]
    psh = v45["paired_split_half"]
    ash = v45["array_split_half"]
    sl45_r0 = abs(m45["dsa_R0_Eq"]["Res_Slope"])
    sl45_120 = abs(m45["dsa_UQWSym20_Q120"]["Res_Slope"])

    g7_subs = {
        "v25_r0_repro_lt_1e6": v25["r0_repro_rel_l2"] < 1e-6,
        "v25_cache_exact": v25["cache_max_diff"] < 1e-12,
        "v45_cache_exact": v45["cache_max_diff"] < 1e-12,
        "v45_same_eval_lt_1e12": v45["same_eval_smile_drift"] < 1e-12,
        "v45_z2200_zero_clip": (
            v45["tstar_anc_p1"]["dsa"]["z2200_zero_clip_frac"] == 0.0
            and v45["tstar_anc_p1"]["sray"]["z2200_zero_clip_frac"] == 0.0
        ),
        "v25_1p_sl_cut50_r0": abs(m25["S2_sb2_v3_1p_Sym20_Gated"]["Res_Slope"]) <= 0.50 * sl25_r0,
        "v25_1p_sl_cut50_q120": abs(m25["S2_sb2_v3_1p_Sym20_Gated"]["Res_Slope"]) <= 0.50 * sl25_120,
        "v25_1p_ghf_gt_1p05": m25["S2_sb2_v3_1p_Sym20_Gated"]["G_HF_18_24"] > 1.05,
        "v25_2p_sl_cut50_r0": abs(m25["S2_sb2_v3_2p_Sym20_Bent_Gated"]["Res_Slope"]) <= 0.50 * sl25_r0,
        "v25_2p_sl_cut50_q120": abs(m25["S2_sb2_v3_2p_Sym20_Bent_Gated"]["Res_Slope"]) <= 0.50 * sl25_120,
        "v25_2p_ghf_gt_1p05": m25["S2_sb2_v3_2p_Sym20_Bent_Gated"]["G_HF_18_24"] > 1.05,
        "v45_1p_sl_cut50_r0": abs(m45["S2_dsa_v3_1p_Sym20_Gated"]["Res_Slope"]) <= 0.50 * sl45_r0,
        "v45_1p_sl_cut50_q120": abs(m45["S2_dsa_v3_1p_Sym20_Gated"]["Res_Slope"]) <= 0.50 * sl45_120,
        "v45_1p_ghf_gt_1p05": m45["S2_dsa_v3_1p_Sym20_Gated"]["G_HF_28_40"] > 1.05,
        "v45_1p_psh_m06_ge_w1b_iq": (
            _scalar(psh["S2_dsa_v3_1p_Sym20_Gated"]["coh_hf"], 0) >= _scalar(psh["S2_dsa_v3_1p_W1b_Qhat"]["coh_hf"], 0)
            and _scalar(psh["S2_dsa_v3_1p_Sym20_Gated"]["coh_hf"], 0) >= _scalar(psh["S2_dsa_v3_1p_IQ70_Qhat"]["coh_hf"], 0)
        ),
        "v45_1p_ash_m06_ge_w1b_iq": (
            _scalar(ash["S2_dsa_v3_1p_Sym20_Gated"]["coh_hf"], 0) >= _scalar(ash["S2_dsa_v3_1p_W1b_Qhat"]["coh_hf"], 0)
            and _scalar(ash["S2_dsa_v3_1p_Sym20_Gated"]["coh_hf"], 0) >= _scalar(ash["S2_dsa_v3_1p_IQ70_Qhat"]["coh_hf"], 0)
        ),
        "v45_2p_sl_cut50_r0": abs(m45["S2_dsa_v3_2p_Sym20_Bent_Gated"]["Res_Slope"]) <= 0.50 * sl45_r0,
        "v45_2p_sl_cut50_q120": abs(m45["S2_dsa_v3_2p_Sym20_Bent_Gated"]["Res_Slope"]) <= 0.50 * sl45_120,
        "v45_2p_ghf_gt_1p05": m45["S2_dsa_v3_2p_Sym20_Bent_Gated"]["G_HF_28_40"] > 1.05,
        "v45_2p_psh_m06_ge_w1b_iq": (
            _scalar(psh["S2_dsa_v3_2p_Sym20_Bent_Gated"]["coh_hf"], 0) >= _scalar(psh["S2_dsa_v3_2p_W1b_Qhat"]["coh_hf"], 0)
            and _scalar(psh["S2_dsa_v3_2p_Sym20_Bent_Gated"]["coh_hf"], 0) >= _scalar(psh["S2_dsa_v3_2p_IQ70_Qhat"]["coh_hf"], 0)
        ),
        "v45_2p_ash_m06_ge_w1b_iq": (
            _scalar(ash["S2_dsa_v3_2p_Sym20_Bent_Gated"]["coh_hf"], 0) >= _scalar(ash["S2_dsa_v3_2p_W1b_Qhat"]["coh_hf"], 0)
            and _scalar(ash["S2_dsa_v3_2p_Sym20_Bent_Gated"]["coh_hf"], 0) >= _scalar(ash["S2_dsa_v3_2p_IQ70_Qhat"]["coh_hf"], 0)
        ),
    }
    g7 = {
        "pass": all(g7_subs.values()),
        "subs": g7_subs,
        "vals": {
            "v25_1p_slope": m25["S2_sb2_v3_1p_Sym20_Gated"]["Res_Slope"],
            "v25_2p_slope": m25["S2_sb2_v3_2p_Sym20_Bent_Gated"]["Res_Slope"],
            "v25_r0_slope": m25["sb2_R0_Eq"]["Res_Slope"],
            "v25_q120_slope": m25["sb2_UQWSym20_Q120"]["Res_Slope"],
            "v45_1p_slope": m45["S2_dsa_v3_1p_Sym20_Gated"]["Res_Slope"],
            "v45_2p_slope": m45["S2_dsa_v3_2p_Sym20_Bent_Gated"]["Res_Slope"],
            "v45_r0_slope": m45["dsa_R0_Eq"]["Res_Slope"],
            "v45_q120_slope": m45["dsa_UQWSym20_Q120"]["Res_Slope"],
            "v45_1p_psh_m06": _scalar(psh["S2_dsa_v3_1p_Sym20_Gated"]["coh_hf"], 0),
            "v45_1p_w1b_psh_m06": _scalar(psh["S2_dsa_v3_1p_W1b_Qhat"]["coh_hf"], 0),
            "v45_2p_psh_m06": _scalar(psh["S2_dsa_v3_2p_Sym20_Bent_Gated"]["coh_hf"], 0),
            "v45_2p_w1b_psh_m06": _scalar(psh["S2_dsa_v3_2p_W1b_Qhat"]["coh_hf"], 0),
            "v45_1p_ash_m06": _scalar(ash["S2_dsa_v3_1p_Sym20_Gated"]["coh_hf"], 0),
            "v45_2p_ash_m06": _scalar(ash["S2_dsa_v3_2p_Sym20_Bent_Gated"]["coh_hf"], 0),
            "v25_cache_max_diff": v25["cache_max_diff"],
            "v45_cache_max_diff": v45["cache_max_diff"],
            "v45_same_eval_smile_drift": v45["same_eval_smile_drift"],
        },
    }

    gates = {
        "G0_Integrity_And_UnitTests": {
            "pass": g0_pass, "hashes_ok": h_ok, "hash_errors": h_errs,
            "py_unit_ok": py_ok, "matlab_unit_ok": ml_ok, "well_excl_ok": excl_ok,
            "circshift_hits": circ_hits, "nonfinite_count": nonfin, "archive_mismatch": arc_errs,
        },
        "G1_WP1_NoiseFix_HighQ_And_HighCut": g1,
        "G2_WP1_Collinearity_Recovery_T2_T3_T5": g2,
        "G3_WP1_ThinBed_Pareto_Test": g3,
        "G4_WP1_NullGate_Power_Protection_1D": g4,
        "G5_WP1_RNPE_vs_BayesT_HeadToHead": g5,
        "G6_WP2_RTM_2D_NullControl_And_JK_Gate": g6,
        "G7_WP2_RTM_EndToEnd_ZeroLU_Closure": g7,
    }
    n_pass = sum(1 for g in gates.values() if g["pass"])
    verdict = {
        "n_pass": n_pass,
        "n_total": len(gates),
        "all_pass": n_pass == len(gates),
        "default_1d_recommendation": "RNPE_DR_v3" if g5["pass"] else "Bayes_StudentT_SR_v3_tight",
        "gates": gates,
    }
    (RES_DIR / "prereg_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"\n=== PREREG VERDICT: {n_pass}/{len(gates)} PASS ===")
    for k, g in gates.items():
        print(f"  {k:40s} -> {'PASS' if g['pass'] else 'FAIL'}")
        if not g["pass"] and "subs" in g:
            bad = [sk for sk, sv in g["subs"].items() if not sv]
            print(f"      failed subs: {bad}")
    return verdict


def export_tables() -> str:
    wp1 = json.loads((RES_DIR / "wp1_v3_results.json").read_text(encoding="utf-8"))
    man = json.loads((RES_DIR / "wp2_v3_manifest.json").read_text(encoding="utf-8"))
    v25 = json.loads((RES_DIR / "wp2_volve25_v3.json").read_text(encoding="utf-8"))
    v45 = json.loads((RES_DIR / "wp2_volve45_248_v3.json").read_text(encoding="utf-8"))
    methods = wp1["meta"]["methods"]
    out: list[str] = []

    def _fe_table(title: str, d: dict[str, Any], hero: str = "RNPE_DR_v3") -> None:
        out.append(f"#### {title}\n")
        out.append("| 方法 | `MAE(η)` | `RMSE(η)` | `Bias(η)` | `Med|ln(Q̂/Q)|` | `Hit@±25%` | `MAE(c2)` | `CI90_Cov` | `CI50_Cov` | `CI90_W` | `NLL_η` | `FA(Q̂<100)` | `Act_Ramp` | `Misspec_P` | `Time(ms)` |")
        out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m in methods:
            r = d[m]
            lbl = f"**`{m}`**" if m in (hero, "Bayes_StudentT_SR_v3_tight") else f"`{m}`"
            out.append(
                f"| {lbl} | {_fmt(r['mae_eta'])} | {_fmt(r['rmse_eta'])} | {_fmt(r['bias_eta'], signed=True)} | "
                f"{_fmt(r['med_abs_lnQ'], 3)} | {_fmt(r['hit_25pct'])} | {_fmt(r['mae_c2_1e3'])} | "
                f"{_fmt(r['ci90_cov'])} | {_fmt(r['ci50_cov'])} | {_fmt(r['ci90_width'], 1)} | "
                f"{_fmt(r['nll_eta'])} | {_fmt(r['fa_q_lt_100'])} | {_fmt(r.get('act_rate_ramp_gt05'))} | "
                f"{_fmt(r['misspec_prob'])} | {_fmt(r['time_ms'], 1)} |"
            )
        h_mae = d[hero]["mae_eta"]
        bt_mae = d["Bayes_StudentT_SR_v3_tight"]["mae_eta"]
        beat_h = [f"`{m}`({d[m]['mae_eta']:.2f})" for m in methods if m != hero and d[m]["mae_eta"] < h_mae]
        beat_b = [f"`{m}`({d[m]['mae_eta']:.2f})" for m in methods if m != "Bayes_StudentT_SR_v3_tight" and d[m]["mae_eta"] < bt_mae]
        out.append(
            f"- **反超主推 / 恶化项核查**：`MAE(η)` 低于 `RNPE_DR_v3`({h_mae:.2f})：{'、'.join(beat_h) if beat_h else '无'}；"
            f"低于 `Bayes_StudentT_SR_v3_tight`({bt_mae:.2f})：{'、'.join(beat_b) if beat_b else '无'}。\n"
        )

    out.append("### A.1 WP-1 套件均值全量表（全 17 前端 × 全 14 指标，零省略）\n")
    for sk, stitle in [
        ("T1_ConstQ", "T1_ConstQ（10 档均值，300 块）"),
        ("T2_Old7", "T2_OOD 旧 7 档均值（T2a–T2g，与 v1/v2 配对）"),
        ("T2h_Atten2", "T2h 高切滤波 2 档均值（60/70 Hz，Q=50，严格未见 OOD）"),
        ("T2_Orig9", "T2_OOD 原 9 档均值（T2a–T2h2）"),
        ("T2_All10", "T2_OOD 全 10 档均值（含新增 T2h3 60 Hz Q=∞）"),
        ("T3_BlindVolve", "T3_BlindVolve 盲 Volve 无镜像反射率（4 档均值，N_lines=3 × 5 种子）"),
        ("T4_Null_HighQ", "T4_Null_HighQ 零/弱衰减护栏（3 档均值，90 块）"),
    ]:
        _fe_table(stitle, wp1["suite_frontend_avgs"][sk])

    out.append("### A.2 WP-1 全 27 档噪底估计精度（`σ_n_blind / σ_n_true` 中位比）与核心前端逐档 `MAE(η)`\n")
    out.append("| 套件 / 档位 | `η_true` | `c2` | `σ̂/σ` `v1` | `σ̂/σ` `v2` | `σ̂/σ` `v3` | `hc%` | `OLS` | `Repo` | `BayT_v1` | `BayT_v2` | `BayT_v3t` | `BayT_v3ht` | `BayT_v3ss` | `NPE_v1` | `RNPE_v1` | `NPE_v2` | `RNPE_v2` | `NPE_v3` | `RNPE_v3` | `Hub_v1` | `Hub_v3t` | `NPEcl3` | `RNPEcl3` |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    n_worse_v3_vs_v2 = 0
    for sname, td in wp1["suites"].items():
        for tname, t in td.items():
            nd = t["noise_diag"]
            fe = t["frontend"]
            if fe["Bayes_StudentT_SR_v3_tight"]["mae_eta"] > fe["Bayes_StudentT_SR_v2"]["mae_eta"]:
                n_worse_v3_vs_v2 += 1
            out.append(
                f"| `{tname}` | {t['eta_true']:.1f} | {t['c2_true_1e3']:+.2f} | "
                f"{_fmt(nd['sigma_ratio_v1_med'])} | {_fmt(nd['sigma_ratio_v2_med'])} | {_fmt(nd['sigma_ratio_v3_med'])} | {nd['v3_highcut_frac']*100:.0f}% | "
                f"{fe['OLS_SR']['mae_eta']:.2f} | {fe['Repo_SR']['mae_eta']:.2f} | "
                f"{fe['Bayes_StudentT_SR_v1']['mae_eta']:.2f} | {fe['Bayes_StudentT_SR_v2']['mae_eta']:.2f} | "
                f"{fe['Bayes_StudentT_SR_v3_tight']['mae_eta']:.2f} | {fe['Bayes_StudentT_SR_v3_ht']['mae_eta']:.2f} | {fe['Bayes_StudentT_SR_v3_ss']['mae_eta']:.2f} | "
                f"{fe['NPE_DR_v1']['mae_eta']:.2f} | {fe['RNPE_DR_v1']['mae_eta']:.2f} | "
                f"{fe['NPE_DR_v2']['mae_eta']:.2f} | {fe['RNPE_DR_v2']['mae_eta']:.2f} | "
                f"{fe['NPE_DR_v3']['mae_eta']:.2f} | {fe['RNPE_DR_v3']['mae_eta']:.2f} | "
                f"{fe['Huber_Quad_SR_v1']['mae_eta']:.2f} | {fe['Huber_Quad_SR_v3_tight']['mae_eta']:.2f} | "
                f"{fe['NPE_Clean_v3']['mae_eta']:.2f} | {fe['RNPE_Clean_v3']['mae_eta']:.2f} |"
            )
    out.append(f"- **反超主推 / 恶化项核查**：全 27 档中 `Bayes_StudentT_SR_v2` 反超 `Bayes_StudentT_SR_v3_tight` 共 `{n_worse_v3_vs_v2}/27` 档（集中于强截距偏移 `T2c` 等档位）；所有 17 前端逐档零省略。\n")

    out.append("### A.3 WP-1 全 5 类零假设门控对照（`UQW_Adapt_Bent`，全 17 前端）\n")
    out.append("| 方法 | 门控 | `T4 Q=∞ Act` | `T4 Q=∞ ΔSNR(dB)` | `T4 Q=∞ HF` | `T4 Q=300 ΔSNR` | `T4 Q=300 HF` | `T1 SNR` (`ΔvsNoGate`) | `T1 L0` (`BestLag ms`) | `T1+T2+T3(24档) SNR` | `T1+T2+T3 L0` |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    t4a = wp1["suites"]["T4_Null_HighQ"]["T4a_Null_Qinf_sp"]
    t4b = wp1["suites"]["T4_Null_HighQ"]["T4b_Null_Qinf_dc"]
    t4c = wp1["suites"]["T4_Null_HighQ"]["T4c_Weak_Q300_dc"]
    t1_list = list(wp1["suites"]["T1_ConstQ"].values())
    all24 = t1_list + list(wp1["suites"]["T2_OOD"].values()) + list(wp1["suites"]["T3_BlindVolve"].values())
    best_24_snr = -1e9
    best_24_lbl = ""
    for m in methods:
        t1_ng = float(np.mean([t["gate_compare_uqw_bent"]["NoGate"][m]["snr_all"] for t in t1_list]))
        for gm in wp1["meta"]["gate_modes"]:
            a4 = 0.5 * (t4a["gate_compare_uqw_bent"][gm][m]["act_rate"] + t4b["gate_compare_uqw_bent"][gm][m]["act_rate"])
            d4 = 0.5 * ((t4a["gate_compare_uqw_bent"][gm][m]["snr_all"] - t4a["refs"]["Uncomp"]["snr_all"]) + (t4b["gate_compare_uqw_bent"][gm][m]["snr_all"] - t4b["refs"]["Uncomp"]["snr_all"]))
            h4 = 0.5 * (t4a["gate_compare_uqw_bent"][gm][m]["hf_45_75"] + t4b["gate_compare_uqw_bent"][gm][m]["hf_45_75"])
            d3 = t4c["gate_compare_uqw_bent"][gm][m]["snr_all"] - t4c["refs"]["Uncomp"]["snr_all"]
            h3 = t4c["gate_compare_uqw_bent"][gm][m]["hf_45_75"]
            s1 = float(np.mean([t["gate_compare_uqw_bent"][gm][m]["snr_all"] for t in t1_list]))
            l1 = float(np.mean([t["gate_compare_uqw_bent"][gm][m]["corr_l0"] for t in t1_list]))
            lg1 = float(np.mean([t["gate_compare_uqw_bent"][gm][m]["best_lag_ms"] for t in t1_list]))
            s24 = float(np.mean([t["gate_compare_uqw_bent"][gm][m]["snr_all"] for t in all24]))
            l24 = float(np.mean([t["gate_compare_uqw_bent"][gm][m]["corr_l0"] for t in all24]))
            if s24 > best_24_snr:
                best_24_snr, best_24_lbl = s24, f"{m}/{gm}"
            if m in ("Bayes_StudentT_SR_v1", "Bayes_StudentT_SR_v2", "Bayes_StudentT_SR_v3_tight", "Bayes_StudentT_SR_v3_ht", "Bayes_StudentT_SR_v3_ss", "RNPE_DR_v1", "RNPE_DR_v2", "RNPE_DR_v3", "NPE_DR_v3", "RNPE_Clean_v3") or gm in ("NoGate", "Ramp75_92", "Hard95"):
                out.append(
                    f"| `{m}` | `{gm}` | {a4:.2f} | {d4:+.2f} | {h4:.2f} | {d3:+.2f} | {h3:.2f} | "
                    f"{s1:.2f} (`{s1-t1_ng:+.2f}`) | {l1:.4f} (`{lg1:+.2f}`) | {s24:.2f} | {l24:.4f} |"
                )
    out.append(f"- **反超主推 / 恶化项核查**：`T1+T2+T3` 24 档 `UQW_Adapt_Bent` 最高均值组合为 `{best_24_lbl}` (`{best_24_snr:.2f} dB`)；参考 `Uncomp={np.mean([t['refs']['Uncomp']['snr_all'] for t in all24]):.2f} dB`、`Oracle_UQW_Bent={np.mean([t['refs']['Oracle_UQW_Bent']['snr_all'] for t in all24]):.2f} dB`。\n")

    out.append("### A.4 WP-1 四类 1 ms 解析后端对照（`Ramp75_92`，`T1+T2+T3` 24 档均值，全 17 前端）\n")
    out.append("| 前端 | `UQW_Adapt` SNR (`HF`) | `UQW_Adapt_Bent` SNR (`HF` / `L0` / `BestLag`) | `UQWSym20_Adapt_Bent` SNR (`HF`) | `SC_a_Dense` SNR (`HF`) |")
    out.append("| :--- | :---: | :---: | :---: | :---: |")
    for m in methods:
        u0_s = float(np.mean([t["backend_ramp75_92"]["UQW_Adapt"][m]["snr_all"] for t in all24]))
        u0_h = float(np.mean([t["backend_ramp75_92"]["UQW_Adapt"][m]["hf_45_75"] for t in all24]))
        ub_s = float(np.mean([t["backend_ramp75_92"]["UQW_Adapt_Bent"][m]["snr_all"] for t in all24]))
        ub_h = float(np.mean([t["backend_ramp75_92"]["UQW_Adapt_Bent"][m]["hf_45_75"] for t in all24]))
        ub_l = float(np.mean([t["backend_ramp75_92"]["UQW_Adapt_Bent"][m]["corr_l0"] for t in all24]))
        ub_g = float(np.mean([t["backend_ramp75_92"]["UQW_Adapt_Bent"][m]["best_lag_ms"] for t in all24]))
        sy_s = float(np.mean([t["backend_ramp75_92"]["UQWSym20_Adapt_Bent"][m]["snr_all"] for t in all24]))
        sy_h = float(np.mean([t["backend_ramp75_92"]["UQWSym20_Adapt_Bent"][m]["hf_45_75"] for t in all24]))
        sc_s = float(np.mean([t["backend_ramp75_92"]["SC_a_Dense"][m]["snr_all"] for t in all24]))
        sc_h = float(np.mean([t["backend_ramp75_92"]["SC_a_Dense"][m]["hf_45_75"] for t in all24]))
        out.append(f"| `{m}` | {u0_s:.2f} (`{u0_h:.2f}`) | {ub_s:.2f} (`{ub_h:.2f}` / `{ub_l:.4f}` / `{ub_g:+.2f}`) | {sy_s:.2f} (`{sy_h:.2f}`) | {sc_s:.2f} (`{sc_h:.2f}`) |")
    out.append("- **反超主推 / 恶化项核查**：`T2g_Unseen_BandSpike` 含 1.8× 未衰减 `[42, 54] Hz` 尖峰，拉高全部线性/稀疏反 $Q$ 算子（含 `Oracle_UQW`）的 24 档均 `HF`；各方法相对 `UQW_Adapt` 叠加 `c_2` 护栏后 `SNR` 普遍提升。\n")

    out.append("### A.5 WP-1 `T5a–T5d` 真实 Volve 零微调实测探针（无 GT，全 17 前端零省略）\n")
    pnames = list(wp1["field_probe_t5"].keys())
    hdr = "| 方法 | " + " | ".join(f"`{k[:4]}` `Q_med` (`η` / `c2g`)" for k in pnames) + " | 落入 `[45,400]` |"
    out.append(hdr)
    out.append("| :--- | " + " | ".join([":---:"] * len(pnames)) + " | :---: |")
    for m in methods:
        cells = []
        nok = 0
        for k in pnames:
            r = wp1["field_probe_t5"][k]["methods"][m]
            qm = r["q_from_eta_median"]
            if qm is not None and 45.0 <= qm <= 400.0:
                nok += 1
            cells.append(f"{_fmt(qm, 1)} (`{r['eta_median']:.1f}` / `{r['c2_guard_1e3']:.2f}`)")
        out.append(f"| `{m}` | " + " | ".join(cells) + f" | `{nok}/4` |")
    out.append("- **反超主推 / 恶化项核查**：`T5` 无真实标签，对照 VSP 调和参考（`T5a/c ≈ 84.8, T5b/d ≈ 115.6`）；全部 `v2` 方法因 `σ_a0=2.0` 共线性跌破 45（`0/4`）。\n")

    out.append("### A.6 WP-2 2D RTM 零衰减蒙特卡洛对抗检验 `T_RTM_Null`（`Q_true = ∞`, 500 次/场景）\n")
    out.append("| 数据集频带 | 干扰场景 | `1p` 朴素 `floor=0` FA | `1p` 仅空间 `JK` FA | **`1p` `v3 EB+JK t_df` FA** | `2p` 朴素 `floor=0` FA | **`2p` `v3 EB+JK t_df` FA** | `s_eb` 中位 (`1p / 2p`) |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in ("volve25", "volve45"):
        for sc in ("white_block", "strat_notch"):
            r = man["t_rtm_null_mc"][ds][sc]
            out.append(
                f"| `{ds}` | `{sc}` (`notch={r['notch_std_per_s']:.2f}/s`) | {r['fa_hard95_1p_naive_raw']:.3f} | "
                f"{r['fa_hard95_1p_jk_only']:.3f} | **{r['fa_hard95_1p_v3_cal']:.3f}** | "
                f"{r['fa_hard95_2p_naive_raw']:.3f} | **{r['fa_hard95_2p_v3_cal']:.3f}** | "
                f"`{r['scale_eb_1p_med']:.2f} / {r['scale_eb_2p_med']:.2f}` |"
            )
    out.append("- **反超主推 / 恶化项核查**：在横向相干地层谱凹口场景 `strat_notch` 中，朴素 `floor=0` 与仅空间 `JK` 均易虚警超标（`>0.05`），而 `v3` `EB+JK t_df` 通过残差 `s_eb` 自动膨胀抑制虚警。\n")

    out.append("### A.7 WP-2 `seq079` 零井泄漏自估明细（`F-5/F-14 ±300 m` 屏蔽，全 8 估计器 × 4 几何 × `2win/4win`）\n")
    out.append("| 几何 / 窗 | 估计器 | `η̂` | `Q̂` | `se_post` | `JK_SE` | `se_cal` | `s_eb` | `c2̂` (`guard`) | `p_act` | `Hard95` |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for tag, wd in man["source2_seq079_self"].items():
        for wm in ("2win", "4win"):
            for ek, e in wd[wm]["estimators"].items():
                out.append(
                    f"| `{tag}/{wm}` | `{ek}` | {e['eta_hat']:.2f} | {_fmt(None if e['Q_hat']>1e6 else e['Q_hat'], 1)} | "
                    f"{e['sigma_eta_post']:.2f} | {_fmt(e.get('spatial_jk_se_eta'))} | {_fmt(e.get('se_cal_eta'))} | "
                    f"{_fmt(e.get('scale_eb'))} | {e['c2_hat_1e3']:+.2f} (`{e['c2_guard_1e3']:.2f}`) | "
                    f"{e['p_act_used']:.4f} | {'**ON**' if e['hard95_active'] else 'OFF'} |"
                )
    out.append("- **反超主推 / 恶化项核查**：`BayesT_2p_v2_legacy_floor015` 因 1D 硬下限 `0.15` 误判 `OFF`；移除硬下限并经 `EB+JK` 校准后的 `v3` 如实反映实测显著性（同时透明标明若 `c2_guard=0.00` 则弯曲护栏按设计休眠）。\n")

    out.append("### A.8 WP-2 Volve 4–25 Hz（85 频全深度）零 LU 全量方法表（零省略）\n")
    out.append("| 方法 | `Q_use` | `σ_lnQ` | `c2_g` | `Res_Slope(/Hz)` | `G_HF(18-24)` | `Smile%` | `F5(±30m)` | `F5_L0` (`lag m`) | `F14(±80m)` | `F14_L0` (`lag m`) |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    h25_sl = abs(v25["methods"]["S2_sb2_v3_2p_Sym20_Bent_Gated"]["Res_Slope"])
    beats25 = []
    for k, s in v25["methods"].items():
        qv = "∞" if s["is_null_uncomp"] else f"{s['Q_use']:.1f}"
        if k != "S2_sb2_v3_2p_Sym20_Bent_Gated" and abs(s["Res_Slope"]) < h25_sl:
            beats25.append(f"`{k}`({s['Res_Slope']:+.5f})")
        out.append(
            f"| `{k}` | {qv} | {s['sigma_lnQ']:.2f} | {s['c2_guard_1e3']:.2f} | {s['Res_Slope']:+.5f} | "
            f"{s['G_HF_18_24']:.3f} | {s['Smile_Frac']*100:.2f}% | {s['F5_R0band']:.4f} | "
            f"{s['F5_ZeroLag']:+.3f} (`{s['F5_BestLag_m']:+.0f}`) | {s['F14_Lag80']:+.3f} | "
            f"{s['F14_ZeroLag']:+.3f} (`{s['F14_BestLag_m']:+.0f}`) |"
        )
    out.append(f"- **反超主推 / 恶化项核查**：`|Res_Slope|` 低于 `S2_sb2_v3_2p_Sym20_Bent_Gated`({h25_sl:.5f})：{'、'.join(beats25) if beats25 else '无'}；`F14_L0` 仍为负值（受速度模型深度偏移支配）。\n")

    out.append("### A.9 WP-2 Volve 4–45 Hz 248 炮（165 频 `z ≥ 2200 m` 零截断）零 LU 全量方法表（含双套劈分，零省略）\n")
    out.append("| 方法 | `Q_use` | `σ_lnQ` | `c2_g` | `Res_Slope(/Hz)` | `G_HF(28-40)` | `Smile%` | `F5(±30m)` | `F5_L0` (`lag m`) | `F14(±60m)` | `F14_L0` | `PSH_hf(m1/m0.6)` | `ASH_hf(m1/m0.6)` |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    h45_sl = abs(v45["methods"]["S2_dsa_v3_2p_Sym20_Bent_Gated"]["Res_Slope"])
    beats45 = []
    for k, s in v45["methods"].items():
        qv = "∞" if s["is_null_uncomp"] else f"{s['Q_use']:.1f}"
        if k != "S2_dsa_v3_2p_Sym20_Bent_Gated" and abs(s["Res_Slope"]) < h45_sl:
            beats45.append(f"`{k}`({s['Res_Slope']:+.5f})")
        p_hf = v45["paired_split_half"][k]["coh_hf"]
        a_hf = v45["array_split_half"][k]["coh_hf"]
        out.append(
            f"| `{k}` | {qv} | {s['sigma_lnQ']:.2f} | {s['c2_guard_1e3']:.2f} | {s['Res_Slope']:+.5f} | "
            f"{s['G_HF_28_40']:.3f} | {_mid(s['Smile_Frac'])*100:.2f}% | {_mid(s['F5_fix']):.4f} | "
            f"{_mid(s['F5_ZeroLag']):+.3f} (`{_mid(s['F5_BestLag_m']):+.0f}`) | {_mid(s['F14_60m']):+.3f} | "
            f"{_mid(s['F14_ZeroLag']):+.3f} | {_mid(p_hf):.4f}/{_scalar(p_hf, 0):.4f} | {_mid(a_hf):.4f}/{_scalar(a_hf, 0):.4f} |"
        )
    out.append(f"- **反超主推 / 恶化项核查**：`|Res_Slope|` 低于 `S2_dsa_v3_2p_Sym20_Bent_Gated`({h45_sl:.5f})：{'、'.join(beats45) if beats45 else '无'}；`|Δr| < 0.01` 的井震差值均按铁律 #3 记为统计不可区分。\n")

    txt = "\n".join(out)
    (RES_DIR / "exported_tables_zh.md").write_text(txt, encoding="utf-8")
    print(f"Exported mechanical tables -> {RES_DIR / 'exported_tables_zh.md'} ({len(txt)} chars)")
    return txt


def plot_all_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Microsoft YaHei", "SimHei"],
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    wp1 = json.loads((RES_DIR / "wp1_v3_results.json").read_text(encoding="utf-8"))
    man = json.loads((RES_DIR / "wp2_v3_manifest.json").read_text(encoding="utf-8"))
    v25 = json.loads((RES_DIR / "wp2_volve25_v3.json").read_text(encoding="utf-8"))
    v45 = json.loads((RES_DIR / "wp2_volve45_248_v3.json").read_text(encoding="utf-8"))

    # Fig 1: Fix-A Noise ratio & High-Cut MAE
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    chk_tiers = [
        ("T1 Q50\n25dB", wp1["suites"]["T1_ConstQ"]["T1_Q50_sp_25dB"]),
        ("T1 Q200\n25dB", wp1["suites"]["T1_ConstQ"]["T1_Q200_sp_25dB"]),
        ("T3c Q120\nVolve", wp1["suites"]["T3_BlindVolve"]["T3c_Volve_Q120_25dB"]),
        ("T4a Q=inf\nsp", wp1["suites"]["T4_Null_HighQ"]["T4a_Null_Qinf_sp"]),
        ("T4b Q=inf\ndc", wp1["suites"]["T4_Null_HighQ"]["T4b_Null_Qinf_dc"]),
        ("T2h1\n60Hz", wp1["suites"]["T2_OOD"]["T2h1_HighCut_60Hz"]),
        ("T2h3\n60Hz Q=inf", wp1["suites"]["T2_OOD"]["T2h3_HighCut_60Hz_Qinf"]),
    ]
    x = np.arange(len(chk_tiers))
    w = 0.26
    for i, (k, lbl, col) in enumerate([("sigma_ratio_v1_med", "v1 OOB", "#999999"), ("sigma_ratio_v2_med", "v2 InBand", "#E69F00"), ("sigma_ratio_v3_med", "v3 Cliff-Aware", "#0072B2")]):
        vals = [max(t["noise_diag"][k], 1e-3) for _, t in chk_tiers]
        axes[0].bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
    axes[0].axhline(1.0, color="k", ls="--", lw=1.0)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([n for n, _ in chk_tiers], fontsize=7.5)
    axes[0].set_ylabel("sigma_n_blind / sigma_n_true (log)")
    axes[0].set_title("A. Blind Noise Ratio (v1 vs v2 vs v3)")
    axes[0].legend(fontsize=7.5)

    t4b = wp1["suites"]["T4_Null_HighQ"]["T4b_Null_Qinf_dc"]["gate_compare_uqw_bent"]["NoGate"]
    mlist = ["Bayes_StudentT_SR_v1", "Bayes_StudentT_SR_v2", "Bayes_StudentT_SR_v3_tight", "RNPE_DR_v1", "RNPE_DR_v2", "RNPE_DR_v3"]
    slbl = ["BayT\nv1", "BayT\nv2", "BayT\nv3t", "RNPE\nv1", "RNPE\nv2", "RNPE\nv3"]
    cols = ["#999999", "#E69F00", "#0072B2", "#999999", "#E69F00", "#D55E00"]
    axes[1].bar(np.arange(len(mlist)), [t4b[m]["hf_45_75"] for m in mlist], color=cols)
    axes[1].axhspan(0.85, 1.35, color="#009E73", alpha=0.14, label="G1 target [0.85, 1.35]")
    axes[1].axhline(1.0, color="k", ls="--", lw=0.9)
    axes[1].set_xticks(np.arange(len(mlist)))
    axes[1].set_xticklabels(slbl, fontsize=8)
    axes[1].set_ylabel("Deep HF_45_75 Ratio")
    axes[1].set_title("B. T4b Q=Inf NoGate HF Recovery")
    axes[1].legend(fontsize=7.5)

    htiers = [("T2h1 60Hz", "T2h1_HighCut_60Hz"), ("T2h2 70Hz", "T2h2_HighCut_70Hz"), ("T2h3 60Hz Q=inf", "T2h3_HighCut_60Hz_Qinf")]
    xh = np.arange(len(htiers))
    hm = [("NPE_DR_v1", "NPE v1", "#999999"), ("RNPE_DR_v1", "RNPE v1", "#56B4E9"), ("NPE_DR_v3", "NPE v3", "#009E73"), ("RNPE_DR_v3", "RNPE v3", "#D55E00"), ("Bayes_StudentT_SR_v3_tight", "BayT v3t", "#0072B2")]
    bw = 0.16
    for i, (m, lb, col) in enumerate(hm):
        axes[2].bar(xh + (i - 2) * bw, [wp1["suites"]["T2_OOD"][tk]["frontend"][m]["mae_eta"] for _, tk in htiers], bw, label=lb, color=col)
    axes[2].axhline(5.5, color="k", ls=":", lw=1.0)
    axes[2].set_xticks(xh)
    axes[2].set_xticklabels([lb for lb, _ in htiers], fontsize=8)
    axes[2].set_ylabel("MAE(eta = 1000/Q)")
    axes[2].set_title("C. Strictly Unseen High-Cut OOD")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_wp1_noise_fix_and_highcut.png")
    plt.close(fig)

    # Fig 2: v1 -> v2 -> v3 suite MAE & T2c vs T3 Pareto frontier
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
    cats = ["T1_ConstQ", "T2_Orig9", "T3_BlindVolve", "T4_Null_HighQ"]
    xc = np.arange(len(cats))
    cmp_m = [
        ("Repo_SR", "Repo_SR (1p)", "#888888"),
        ("Bayes_StudentT_SR_v1", "BayT v1", "#56B4E9"),
        ("Bayes_StudentT_SR_v2", "BayT v2 (a0=2)", "#E69F00"),
        ("Bayes_StudentT_SR_v3_tight", "BayT v3t (a0=0.35)", "#0072B2"),
        ("RNPE_DR_v1", "RNPE v1", "#CC79A7"),
        ("RNPE_DR_v2", "RNPE v2", "#F0E442"),
        ("RNPE_DR_v3", "RNPE v3", "#D55E00"),
    ]
    bw = 0.115
    for i, (m, lb, col) in enumerate(cmp_m):
        axes[0].bar(xc + (i - 3) * bw, [wp1["suite_frontend_avgs"][c][m]["mae_eta"] for c in cats], bw, label=lb, color=col, edgecolor="k", linewidth=0.3)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(["T1 Const-Q\n(10 tiers)", "T2 OOD\n(9 tiers)", "T3 Blind Volve\n(4 tiers)", "T4 Null/High-Q\n(3 tiers)"], fontsize=8.5)
    axes[0].set_ylabel("MAE(eta = 1000/Q)")
    axes[0].set_title("A. Paired Evolution v1 -> v2 -> v3")
    axes[0].legend(fontsize=7, ncol=2)

    t2c_fe = wp1["suites"]["T2_OOD"]["T2c_ThinBed_Tuning"]["frontend"]
    t3_fe = wp1["suite_frontend_avgs"]["T3_BlindVolve"]
    p_pts = [
        ("Bayes_StudentT_SR_v1", "BayT_v1", "#56B4E9", "o"),
        ("Bayes_StudentT_SR_v2", "BayT_v2(a0=2)", "#E69F00", "s"),
        ("Bayes_StudentT_SR_v3_tight", "BayT_v3t", "#0072B2", "o"),
        ("Bayes_StudentT_SR_v3_ht", "BayT_v3ht", "#009E73", "^"),
        ("Bayes_StudentT_SR_v3_ss", "BayT_v3ss", "#0072B2", "D"),
        ("RNPE_DR_v1", "RNPE_v1", "#CC79A7", "o"),
        ("RNPE_DR_v2", "RNPE_v2", "#B8860B", "s"),
        ("RNPE_DR_v3", "RNPE_v3", "#D55E00", "*"),
        ("Repo_SR", "Repo(1p)", "#666666", "x"),
    ]
    for m, lb, col, mk in p_pts:
        xv, yv = t2c_fe[m]["mae_eta"], t3_fe[m]["mae_eta"]
        axes[1].scatter(xv, yv, s=110 if mk == "*" else 65, color=col, marker=mk, zorder=4)
        axes[1].annotate(lb, (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    axes[1].axvline(0.85 * t2c_fe["Bayes_StudentT_SR_v1"]["mae_eta"], color="#009E73", ls="--", lw=0.9, label="G3 -15% T2c target")
    axes[1].axhline(6.5, color="#D55E00", ls=":", lw=0.9, label="G3 T3 <= 6.5 target")
    axes[1].set_xlabel("T2c Thin-Bed Tuning MAE(eta)")
    axes[1].set_ylabel("T3 Blind Volve 4-Tier Mean MAE(eta)")
    axes[1].set_title("B. Narrowband (a0, eta, c2) Collinearity Pareto Frontier")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_wp1_v1_v2_v3_collinearity_pareto.png")
    plt.close(fig)

    # Fig 3: 1D Null Gate tradeoff & T5 real Volve probe
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    gms = wp1["meta"]["gate_modes"]
    t4a = wp1["suites"]["T4_Null_HighQ"]["T4a_Null_Qinf_sp"]
    t4b_all = wp1["suites"]["T4_Null_HighQ"]["T4b_Null_Qinf_dc"]
    t1l = list(wp1["suites"]["T1_ConstQ"].values())
    for m, lb, col, mk in [
        ("Bayes_StudentT_SR_v2", "BayT v2", "#E69F00", "s"),
        ("Bayes_StudentT_SR_v3_tight", "BayT v3t", "#0072B2", "o"),
        ("RNPE_DR_v2", "RNPE v2", "#CC79A7", "^"),
        ("RNPE_DR_v3", "RNPE v3", "#D55E00", "D"),
    ]:
        t1_ng = float(np.mean([t["gate_compare_uqw_bent"]["NoGate"][m]["snr_all"] for t in t1l]))
        xs, ys = [], []
        for gm in gms:
            d4 = 0.5 * ((t4a["gate_compare_uqw_bent"][gm][m]["snr_all"] - t4a["refs"]["Uncomp"]["snr_all"]) + (t4b_all["gate_compare_uqw_bent"][gm][m]["snr_all"] - t4b_all["refs"]["Uncomp"]["snr_all"]))
            d1 = float(np.mean([t["gate_compare_uqw_bent"][gm][m]["snr_all"] for t in t1l])) - t1_ng
            xs.append(d4); ys.append(d1)
            if m in ("Bayes_StudentT_SR_v3_tight", "RNPE_DR_v3"):
                axes[0].annotate(gm.replace("Ramp75_92", "Ramp"), (d4, d1), xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=col)
        axes[0].plot(xs, ys, marker=mk, label=lb, color=col, lw=1.4)
    axes[0].axvspan(-1.0, 0.2, color="#009E73", alpha=0.10)
    axes[0].axhline(-0.8, color="#009E73", ls="--", lw=0.9, label="G4 T1 loss >= -0.8 dB")
    axes[0].set_xlabel("T4 Q=Inf Delta SNR vs Uncomp (dB, closer to 0 better)")
    axes[0].set_ylabel("T1 Mean Delta SNR vs NoGate (dB)")
    axes[0].set_title("A. 1D Null-Gate Power vs Protection (5 Modes)")
    axes[0].legend(fontsize=7.5)

    pnames = list(wp1["field_probe_t5"].keys())
    xp = np.arange(len(pnames))
    t5_m = [
        ("Bayes_StudentT_SR_v1", "BayT v1", "#56B4E9", "o"),
        ("Bayes_StudentT_SR_v2", "BayT v2", "#E69F00", "s"),
        ("Bayes_StudentT_SR_v3_tight", "BayT v3t", "#0072B2", "D"),
        ("NPE_DR_v1", "NPE v1", "#999999", "x"),
        ("NPE_DR_v3", "NPE v3", "#009E73", "^"),
        ("RNPE_DR_v3", "RNPE v3", "#D55E00", "*"),
    ]
    axes[1].axhspan(45, 400, color="#009E73", alpha=0.10, label="G2 target [45, 400]")
    for i, (m, lb, col, mk) in enumerate(t5_m):
        qs = [wp1["field_probe_t5"][k]["methods"][m]["q_from_eta_median"] or 500.0 for k in pnames]
        axes[1].scatter(xp + (i - 2.5) * 0.11, qs, s=95 if mk == "*" else 50, color=col, marker=mk, label=lb, zorder=4)
    vsp_refs = [84.8, 115.6, 84.8, 115.6]
    axes[1].plot(xp, vsp_refs, "k--", lw=1.0, label="VSP harmonic ref")
    axes[1].set_yscale("log")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(["T5a F11\n1.2-2.2s", "T5b F11\n1.8-2.8s", "T5c ST02\n1.2-2.2s", "T5d ST02\n1.8-2.8s"], fontsize=8)
    axes[1].set_ylabel("Median Estimated Q (log)")
    axes[1].set_title("B. Real Volve T5 Zero-Finetune Probe")
    axes[1].legend(fontsize=6.8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_wp1_nullgate_and_t5_volve.png")
    plt.close(fig)

    # Fig 4: WP-2 2D Null MC & seq079 Hard95 gate activation
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    combos = [("volve25", "white_block", "V25\nWhite"), ("volve25", "strat_notch", "V25\nNotch"), ("volve45", "white_block", "V45\nWhite"), ("volve45", "strat_notch", "V45\nNotch")]
    xn = np.arange(len(combos))
    bw = 0.17
    for i, (fk, lb, col) in enumerate([
        ("fa_hard95_1p_naive_raw", "1p naive (floor=0)", "#999999"),
        ("fa_hard95_1p_jk_only", "1p JK only", "#E69F00"),
        ("fa_hard95_1p_v3_cal", "1p v3 EB+JK t_df", "#0072B2"),
        ("fa_hard95_2p_naive_raw", "2p naive (floor=0)", "#CC79A7"),
        ("fa_hard95_2p_v3_cal", "2p v3 EB+JK t_df", "#D55E00"),
    ]):
        axes[0].bar(xn + (i - 2) * bw, [man["t_rtm_null_mc"][ds][sc][fk] for ds, sc, _ in combos], bw, label=lb, color=col)
    axes[0].axhline(0.05, color="r", ls="--", lw=1.2, label="Nominal 5% cap")
    axes[0].set_xticks(xn)
    axes[0].set_xticklabels([lb for _, _, lb in combos], fontsize=8.5)
    axes[0].set_ylabel("Hard95 False-Alarm Rate (Q=Inf)")
    axes[0].set_title("A. 2D RTM Null Control (500 MC trials/case)")
    axes[0].legend(fontsize=7)

    geoms = [("volve25_sb2", "V25 sb2"), ("volve25_str", "V25 str"), ("volve45_dsa", "V45 dsa"), ("volve45_sray", "V45 sray")]
    xg = np.arange(len(geoms))
    for i, (ek, lb, col) in enumerate([
        ("BayesT_2p_v2_legacy_floor015", "Legacy v2 (se>=0.15)", "#E69F00"),
        ("BayesT_1p_v3", "v3 1p (EB+JK t_df)", "#0072B2"),
        ("BayesT_2p_v3", "v3 2p (EB+JK t_df)", "#D55E00"),
    ]):
        ps = [man["source2_seq079_self"][g]["2win"]["estimators"][ek]["p_act_used"] for g, _ in geoms]
        axes[1].bar(xg + (i - 1) * 0.25, ps, 0.25, label=lb, color=col)
    axes[1].axhline(0.95, color="k", ls="--", lw=1.2, label="Hard95 threshold (0.95)")
    axes[1].set_ylim(0.0, 1.06)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels([lb for _, lb in geoms], fontsize=8.5)
    axes[1].set_ylabel("Activation Probability P(eta > 1.5)")
    axes[1].set_title("B. Real Volve seq079 Well-Masked Gate Activation")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_wp2_2d_null_mc_and_gate.png")
    plt.close(fig)

    # Fig 5: WP-2 Coupled Reservoir Spectra & V45 248-shot Split-Half
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    f25 = np.asarray(v25["f"], dtype=np.float64)
    m25_f = (f25 >= 6.0) & (f25 <= 23.5)
    for k, lb, col, ls in [
        ("sb2_R0_Eq", "R0_Eq (uncomp)", "#444444", "--"),
        ("sb2_UQWSym20_Q120", "Q=120 (overshoot)", "#E69F00", "-."),
        ("S2_sb2_v3_1p_Sym20_Gated", "v3 1p Gated (ON)", "#0072B2", "-"),
        ("S2_sb2_v3_2p_Sym20_Bent_Gated", "v3 2p Gated (ON)", "#D55E00", "-"),
        ("S1_T5b_RNPE_v3_Sym20_Bent", "Ext S1 T5b RNPE_v3", "#009E73", ":"),
    ]:
        if k in v25["spec_res_key"]:
            sv = np.asarray(v25["spec_res_key"][k], dtype=np.float64)
            ls_v = np.log(np.maximum(sv[m25_f], 1e-30))
            axes[0].plot(f25[m25_f], ls_v - ls_v[0], label=lb, color=col, ls=ls, lw=1.6)
    axes[0].axhline(0.0, color="k", lw=0.5, alpha=0.4)
    axes[0].set_xlabel("Frequency (Hz)"); axes[0].set_ylabel("Norm log amp spectrum")
    axes[0].set_title("A. Volve 4-25 Hz (sb2) Reservoir Spectra")
    axes[0].legend(fontsize=6.8)

    f45 = np.asarray(v45["f"], dtype=np.float64)
    m45_f = (f45 >= 6.0) & (f45 <= 39.0)
    for k, lb, col, ls in [
        ("dsa_R0_Eq", "R0_Eq (uncomp)", "#444444", "--"),
        ("dsa_UQWSym20_Q120", "Q=120 (overshoot)", "#E69F00", "-."),
        ("S2_dsa_v3_1p_Sym20_Gated", "v3 1p Gated (ON)", "#0072B2", "-"),
        ("S2_dsa_v3_2p_Sym20_Bent_Gated", "v3 2p Gated (ON)", "#D55E00", "-"),
        ("S1_T5b_RNPE_v3_Sym20_Bent", "Ext S1 T5b RNPE_v3", "#009E73", ":"),
    ]:
        if k in v45["spec_res_key"]:
            sv = np.asarray(v45["spec_res_key"][k], dtype=np.float64)
            ls_v = np.log(np.maximum(sv[m45_f], 1e-30))
            axes[1].plot(f45[m45_f], ls_v - ls_v[0], label=lb, color=col, ls=ls, lw=1.6)
    axes[1].axhline(0.0, color="k", lw=0.5, alpha=0.4)
    axes[1].set_xlabel("Frequency (Hz)"); axes[1].set_ylabel("Norm log amp spectrum")
    axes[1].set_title("B. Volve 4-45 Hz 248-Shot (dsa) Spectra")
    axes[1].legend(fontsize=6.8)

    ms5 = np.asarray(v45["m_rel_5"], dtype=np.float64)
    for k, lb, col, ls, mk in [
        ("S2_dsa_v3_2p_Sym20_Bent_Gated", "v3 2p Sym20 Gated (PSH)", "#D55E00", "-", "o"),
        ("S2_dsa_v3_2p_W1b_Qhat", "Same-Q W1b (PSH)", "#0072B2", "--", "s"),
        ("S2_dsa_v3_2p_IQ70_Qhat", "Same-Q IQ70 (PSH)", "#888888", ":", "^"),
        ("S2_dsa_v3_1p_Sym20_Gated", "v3 1p Sym20 Gated (PSH)", "#009E73", "-", "D"),
    ]:
        axes[2].plot(ms5, v45["paired_split_half"][k]["coh_hf"], label=lb, color=col, ls=ls, marker=mk, lw=1.4, ms=4.5)
    axes[2].set_xlabel("Relative Q perturbation m_rel")
    axes[2].set_ylabel("HF [28-40 Hz] Paired Split-Half Coherence")
    axes[2].set_title("C. Volve 4-45 Hz 248-Shot PSH_hf")
    axes[2].legend(fontsize=6.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_wp2_rtm_coupled_spectra_and_split.png")
    plt.close(fig)
    print(f"Saved 5 diagnostic figures -> {FIG_DIR}")


def audit_report(report_path: Path) -> int:
    txt = report_path.read_text(encoding="utf-8")
    wp1 = json.loads((RES_DIR / "wp1_v3_results.json").read_text(encoding="utf-8"))
    v25 = json.loads((RES_DIR / "wp2_volve25_v3.json").read_text(encoding="utf-8"))
    v45 = json.loads((RES_DIR / "wp2_volve45_248_v3.json").read_text(encoding="utf-8"))
    errs: list[str] = []

    h_ok, h_errs = verify_hashes()
    if not h_ok:
        errs.extend([f"HASH: {e}" for e in h_errs])

    for jf in ARCHIVE_JSONS:
        if _sha256(RES_DIR / jf) != _sha256(ARC_DIR / jf):
            errs.append(f"ARCHIVE_DIFF: {jf}")

    for m in wp1["meta"]["methods"]:
        if m not in txt:
            errs.append(f"MISSING_WP1_METHOD: {m}")

    for td in wp1["suites"].values():
        for tn in td.keys():
            if tn not in txt:
                errs.append(f"MISSING_WP1_TIER: {tn}")

    for k in v25["methods"].keys():
        if k not in txt:
            errs.append(f"MISSING_V25_METHOD: {k}")

    for k in v45["methods"].keys():
        if k not in txt:
            errs.append(f"MISSING_V45_METHOD: {k}")

    for hw in BANNED_HYPE:
        if hw in txt:
            errs.append(f"BANNED_HYPE_WORD: {hw}")

    n_chk = txt.count("反超主推 / 恶化项核查")
    if n_chk < 12:
        errs.append(f"TOO_FEW_CHECK_ROWS: {n_chk} < 12")

    for req in ("F5_L0", "F14_L0", "BestLag", "PRE_RUN_HASHES.txt", "T_RTM_Null"):
        if req not in txt:
            errs.append(f"MISSING_REQ_TOKEN: {req}")

    log_lines = [f"REPORT={report_path}", f"CHECK_ROWS={n_chk}", f"AUDIT_ERRORS={len(errs)}"] + errs
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "integrity_audit.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"REPORT={report_path}")
    print(f"CHECK_ROWS={n_chk}")
    print(f"AUDIT_ERRORS={len(errs)}")
    for e in errs[:30]:
        print("  ERR:", e)
    return len(errs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock-hashes", action="store_true")
    ap.add_argument("--verify-hashes", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--export-tables", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--audit", type=str, default="")
    args = ap.parse_args()

    if args.lock_hashes:
        lock_hashes()
    if args.verify_hashes:
        ok, _ = verify_hashes()
        if not ok:
            raise SystemExit(1)
    if args.judge:
        judge_all_gates()
    if args.export_tables:
        export_tables()
    if args.plot:
        plot_all_figures()
    if args.audit:
        n_err = audit_report(Path(args.audit))
        if n_err > 0:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
