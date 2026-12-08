#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge_xmir_qrtm_v2.py
=====================
Pre-registered frozen mechanical verdict script for Round-2 Gates V0-V7
(uq_rtm_xmir_qrtm_v2_20261126). NEVER modify thresholds after pre-registration freeze.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict


def load_j(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    res_dir = os.path.join(root, "results")
    log_dir = os.path.join(root, "logs")
    report_path = os.path.join(root, "RESULTS_ZH.md")

    verdict: Dict[str, Any] = {"gates": {}, "summary": {}}

    # V0: Strengthened Integrity Gate (with Gate 6 symbol-in-line-range check)
    v0_pass = False
    if os.path.isfile(report_path):
        cmd = [
            sys.executable,
            os.path.join(here, "audit_report_integrity_v2.py"),
            "--report", report_path,
            "--results-dir", res_dir,
            "--scripts-dir", here,
            "--log-out", os.path.join(log_dir, "integrity_audit_v2.log"),
        ]
        rc = subprocess.run(cmd, capture_output=True, text=True).returncode
        v0_pass = (rc == 0)
    verdict["gates"]["V0_Integrity_Gate_Strict"] = {"pass": bool(v0_pass), "report_exists": os.path.isfile(report_path)}

    # V1: Analytical Circular-Arc Factored-Eikonal xmir_bent_v2 (>=95% red on non-zero dips, <=5.0m on dip=0)
    wp1_p = os.path.join(res_dir, "wp1_physics_verify_v2.json")
    if os.path.isfile(wp1_p):
        w1 = load_j(wp1_p)
        t1a = w1["test1a_analytical_ray"]
        reds = {k: float(t1a[k]["error_reduction_v2_pct"]) for k in ("dip_m20", "dip_m10", "dip_p10", "dip_p20")}
        d0_err = float(t1a["dip_p0"]["xmir_med_err_v2_m"])
        v1_ok = all(v >= 95.0 for v in reds.values()) and (d0_err <= 5.0) and ("test1c_volve_xmir_audit" in w1)
        verdict["gates"]["V1_Analytical_BentRay_v2_xmir"] = {
            "pass": bool(v1_ok),
            "dip_error_reduction_v2_pct": reds,
            "dip_0_med_err_v2_m": d0_err,
            "volve_fold_f5_upper_str_v1_v2": w1["test1c_volve_xmir_audit"]["fold_f5_upper_str_v1_v2"],
        }
    else:
        verdict["gates"]["V1_Analytical_BentRay_v2_xmir"] = {"pass": False, "status": "PENDING_WP1"}

    s_names = ["S1_Chimney_Base", "S2_StrongGrad_SteepDip", "S3_SharpQ_Multipath", "S4_NonScalar_SpatialQ"]
    s_data: Dict[str, Dict[str, Any]] = {}
    for sn in s_names:
        sp = os.path.join(res_dir, f"synth_{sn}.json")
        if os.path.isfile(sp):
            s_data[sn] = load_j(sp)
    s5_p = os.path.join(res_dir, "synth_S5_FD_GSLS_NoInvCrime.json")
    s5_data = load_j(s5_p) if os.path.isfile(s5_p) else None

    # V2: True Q-RTM No-Strawman Proof (NF m=1 recovery + Reg15 genuinely active vs Unreg >= 0.05!)
    if all(k in s_data for k in s_names[:3]) and s5_data is not None:
        nf_e1_gains, nf_eamp_reds = {}, {}
        for sn in s_names[:3]:
            nf = s_data[sn]["NoiseFree_m1"]
            nf_e1_gains[sn] = float(nf["WE_QRTM_Unreg"]["E1"]) - float(nf["RAW_R0"]["E1"])
            nf_eamp_reds[sn] = 1.0 - float(nf["WE_QRTM_Unreg"]["E_amp"]) / max(float(nf["RAW_R0"]["E_amp"]), 1e-12)
        reg15_diffs = {
            "S1": abs(float(s_data["S1_Chimney_Base"]["W_deep"]["WE_QRTM_Reg15"]["E1"][0]) - float(s_data["S1_Chimney_Base"]["W_deep"]["WE_QRTM_Unreg"]["E1"][0])),
            "S3": abs(float(s_data["S3_SharpQ_Multipath"]["W_deep"]["WE_QRTM_Reg15"]["E1"][0]) - float(s_data["S3_SharpQ_Multipath"]["W_deep"]["WE_QRTM_Unreg"]["E1"][0])),
            "S5": abs(float(s5_data["W_deep"]["WE_QRTM_Reg15"]["E1"][0]) - float(s5_data["W_deep"]["WE_QRTM_Unreg"]["E1"][0])),
        }
        v2_ok = all(v >= 0.04 for v in nf_e1_gains.values()) and all(v >= 0.60 for v in nf_eamp_reds.values()) and all(v >= 0.05 for v in reg15_diffs.values())
        verdict["gates"]["V2_TrueQRTM_NoStrawman_Proof"] = {
            "pass": bool(v2_ok),
            "NF_m1_WE_Unreg_E1_gain": nf_e1_gains,
            "NF_m1_WE_Unreg_Eamp_red": nf_eamp_reds,
            "Noisy_m05_Reg15_vs_Unreg_delta": reg15_diffs,
        }
    else:
        verdict["gates"]["V2_TrueQRTM_NoStrawman_Proof"] = {"pass": False, "status": "PENDING_SYNTH"}

    # V3: Bent-Ray v2 Imaging Benefit on S2 (E1 >= +0.010 AND E_amp red >= 10% vs fair est_eb_v2 Str!)
    if "S2_StrongGrad_SteepDip" in s_data:
        s2_full = s_data["S2_StrongGrad_SteepDip"]
        s2 = s2_full["W_deep"]
        e1_b = float(s2["DSA_Bent_v2_UQW1b_25"]["E1_mean"])
        e1_s = float(s2["DSA_Str_UQW1b_25"]["E1_mean"])
        ea_b = float(s2["DSA_Bent_v2_UQW1b_25"]["E_amp_mean"])
        ea_s = float(s2["DSA_Str_UQW1b_25"]["E_amp_mean"])
        sm_b = float(s2["DSA_Bent_v2_UQW1b_25"]["Smile_Frac_mean"])
        snr_s2 = float(s2["RAW_R0"]["SNR_img_dB_mean"])
        eb_l2 = float(s2_full["noise_acc"]["DSA_EBv2_log2err"])
        ea_red = 1.0 - ea_b / max(ea_s, 1e-12)
        v3_ok = (2.0 <= snr_s2 <= 6.0) and ((e1_b - e1_s) >= 0.010) and (ea_red >= 0.10) and (sm_b <= 0.08) and (abs(eb_l2) <= 0.50)
        verdict["gates"]["V3_BentRay_v2_Imaging_Benefit_S2"] = {
            "pass": bool(v3_ok),
            "S2_RAW_R0_SNR_dB": snr_s2,
            "E1_Bent_v2_vs_Str": [e1_b, e1_s],
            "delta_E1": e1_b - e1_s,
            "Eamp_Bent_v2_vs_Str": [ea_b, ea_s],
            "Eamp_red_pct": ea_red * 100.0,
            "Smile_Frac_Bent_v2": sm_b,
            "EBv2_log2err": eb_l2,
        }
    else:
        verdict["gates"]["V3_BentRay_v2_Imaging_Benefit_S2"] = {"pass": False, "status": "PENDING_S2"}

    # V4: Head-to-Head Uncertain-Q Showdown (S1-S4, vs ALL 5 deterministic WE-QRTM incl. Reg15/Reg20 & DSA_WE_W1b)
    if len(s_data) == 4:
        snr_ok = all(2.0 <= float(s_data[sn]["W_deep"]["RAW_R0"]["SNR_img_dB_mean"]) <= 6.0 for sn in s_names)
        beat_det_cnt, beat_w1b_cnt = 0, 0
        details = {}
        det_keys = ("WE_QRTM_Unreg", "WE_QRTM_ZhuLP", "WE_QRTM_Reg20", "WE_QRTM_Reg15", "DSA_WE_QRTM_Reg15")
        for sn in s_names:
            wd = s_data[sn]["W_deep"]
            p_lo = float(wd["DSA_Bent_v2_UQW1b_25"]["E1"][0])
            det_max = max(float(wd[k]["E1"][0]) for k in det_keys)
            w1b_lo = float(wd["DSA_WE_QRTM_W1b"]["E1"][0])
            beat_det_cnt += int(p_lo > det_max)
            beat_w1b_cnt += int(p_lo >= w1b_lo - 0.005)
            details[sn] = {
                "RAW_R0_SNR_dB": float(wd["RAW_R0"]["SNR_img_dB_mean"]),
                "m_lo_Bent_v2_UQW1b": p_lo,
                "m_lo_max_det_WE": det_max,
                "m_lo_DSA_WE_W1b": w1b_lo,
                "delta_vs_max_det_WE": p_lo - det_max,
                "delta_vs_DSA_WE_W1b": p_lo - w1b_lo,
            }
        v4_ok = snr_ok and (beat_det_cnt == 4) and (beat_w1b_cnt == 4)
        verdict["gates"]["V4_HardHeadToHead_UncertainQ_v2"] = {
            "pass": bool(v4_ok),
            "all_snr_in_2_6_dB": snr_ok,
            "beat_all_5_det_WE_count": f"{beat_det_cnt}/4",
            "beat_or_tie_DSA_WE_W1b_count": f"{beat_w1b_cnt}/4",
            "details": details,
        }
    else:
        verdict["gates"]["V4_HardHeadToHead_UncertainQ_v2"] = {"pass": False, "status": "PENDING_WP2"}

    # V5: Multipathing Crossover Audit on S3
    if "S3_SharpQ_Multipath" in s_data:
        s3 = s_data["S3_SharpQ_Multipath"]
        nf3, wd3 = s3["NoiseFree_m1"], s3["W_deep"]
        nf_we = float(nf3["WE_QRTM_Unreg"]["E1"])
        nf_uq = float(nf3["DSA_Bent_v2_UQW1b_25"]["E1"])
        min_uq = min(float(x) for x in wd3["DSA_Bent_v2_UQW1b_25"]["E1"])
        min_hy = min(float(x) for x in wd3["WE_Disp_UQW1b_25"]["E1"])
        r0_s3 = float(wd3["RAW_R0"]["E1_mean"])
        max_det_mean = max(float(wd3[k]["E1_mean"]) for k in ("WE_QRTM_Unreg", "WE_QRTM_ZhuLP", "WE_QRTM_Reg20", "WE_QRTM_Reg15", "DSA_WE_QRTM_Reg15"))
        v5_ok = (min_uq >= r0_s3 + 0.020) and (min_hy >= r0_s3 + 0.020) and (float(wd3["DSA_Bent_v2_UQW1b_25"]["E1_mean"]) > max_det_mean)
        verdict["gates"]["V5_Multipath_Crossover_Audit_S3"] = {
            "pass": bool(v5_ok),
            "NF_m1_WE_Unreg_vs_Bent_v2_UQW1b": [nf_we, nf_uq],
            "Noisy_min_E1_Bent_v2_vs_Hybrid_vs_R0": [min_uq, min_hy, r0_s3],
            "Noisy_mean_Bent_v2_vs_max_det_WE": [float(wd3["DSA_Bent_v2_UQW1b_25"]["E1_mean"]), max_det_mean],
        }
    else:
        verdict["gates"]["V5_Multipath_Crossover_Audit_S3"] = {"pass": False, "status": "PENDING_S3"}

    # V6: Independent Time-Domain 8th-Order GSLS FD Verification (S5)
    if s5_data is not None:
        s5 = s5_data["W_deep"]
        snr5 = float(s5["RAW_R0"]["SNR_img_dB_mean"])
        p_m = float(s5["DSA_Bent_v2_UQW1b_25"]["E1_mean"])
        str_m = float(s5["DSA_Str_UQW1b_25"]["E1_mean"])
        r0_m = float(s5["RAW_R0"]["E1_mean"])
        wu_m = float(s5["WE_QRTM_Unreg"]["E1_mean"])
        wr20_m = float(s5["WE_QRTM_Reg20"]["E1_mean"])
        wr15_m = float(s5["WE_QRTM_Reg15"]["E1_mean"])
        p_lo = float(s5["DSA_Bent_v2_UQW1b_25"]["E1"][0])
        ww_lo = float(s5["DSA_WE_QRTM_W1b"]["E1"][0])
        ea_red = 1.0 - float(s5["DSA_Bent_v2_UQW1b_25"]["E_amp_mean"]) / max(float(s5["WE_Q_DispOnly"]["E_amp_mean"]), 1e-12)
        v6_ok = (2.0 <= snr5 <= 6.0) and (p_m > max(r0_m, str_m, wu_m, wr20_m, wr15_m)) and (p_lo > ww_lo) and (ea_red >= 0.25)
        verdict["gates"]["V6_Independent_GSLS_FD_S5_v2"] = {
            "pass": bool(v6_ok),
            "S5_RAW_R0_SNR_dB": snr5,
            "E1_mean_Bent_v2_vs_Str_R0_Unreg_Reg20_Reg15": [p_m, str_m, r0_m, wu_m, wr20_m, wr15_m],
            "m05_Bent_v2_vs_DSA_WE_W1b": [p_lo, ww_lo],
            "Eamp_red_vs_WE_DispOnly_pct": ea_red * 100.0,
        }
    else:
        verdict["gates"]["V6_Independent_GSLS_FD_S5_v2"] = {"pass": False, "status": "PENDING_S5"}

    # V7: Volve 4-25 Hz Real Field Showdown (with genuine A_comp + A_disp & Bent_v2 Chalk fix!)
    v25_p = os.path.join(res_dir, "volve25_xmir_qrtm_v2.json")
    if os.path.isfile(v25_p):
        v25 = load_j(v25_p)
        md = v25["methods"]
        prop = "DSA_Bent_v2_UQW1b_PAnc_25"
        ghf = float(v25["G_HF_18_24"][prop])
        sm_m1 = float(md[prop]["Smile_Frac"][1])
        p_m05 = float(md[prop]["F5_R0band"][0])
        p_mean = float(md[prop]["F5_R0band_mean"])
        str_mean = float(md["DSA_Str_UQW1b_PAnc_25"]["F5_R0band_mean"])
        b1_mean = float(md["DSA_Bent_v1_UQW1b_PAnc_25"]["F5_R0band_mean"])
        r0_f5 = float(md["RAW_R0"]["F5_R0band_mean"])
        v7_ok = (ghf >= 1.20) and (sm_m1 <= 0.08) and (p_m05 >= r0_f5 - 0.010) and (p_mean >= str_mean - 0.010)
        verdict["gates"]["V7_Volve25_Field_Showdown_v2"] = {
            "pass": bool(v7_ok),
            "G_HF_18_24": ghf,
            "Smile_Frac_m1": sm_m1,
            "F5_Bent_v2_mean": p_mean,
            "F5_Str_mean": str_mean,
            "F5_Bent_v1_mean": b1_mean,
            "F5_Bent_v2_m05_vs_R0": [p_m05, r0_f5],
            "F5_WE_Reg15_DSA_mean": float(md["DSA_WE_QRTM_Reg15_PAnc"]["F5_R0band_mean"]),
            "F5_WE_W1b_DSA_mean": float(md["DSA_WE_QRTM_W1b_PAnc"]["F5_R0band_mean"]),
            "F14_Lag80_m1_Str_Bentv2_AbsPhase_WEW1b": [
                float(md["DSA_Str_UQW1b_PAnc_25"]["F14_Lag80"][1]),
                float(md[prop]["F14_Lag80"][1]),
                float(md["DSA_Bent_v2_UQW1b_AbsPhase"]["F14_Lag80"][1]),
                float(md["DSA_WE_QRTM_W1b_PAnc"]["F14_Lag80"][1]),
            ],
        }
    else:
        verdict["gates"]["V7_Volve25_Field_Showdown_v2"] = {"pass": False, "status": "PENDING_WP4"}

    n_pass = sum(1 for v in verdict["gates"].values() if v.get("pass"))
    n_tot = len(verdict["gates"])
    verdict["summary"] = {"passed": n_pass, "total": n_tot}
    out_p = os.path.join(res_dir, "xmir_qrtm_v2_verdict.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)
    print(f"=== Round-2 Pre-Registered Verdict (uq_rtm_xmir_qrtm_v2_20261126): {n_pass}/{n_tot} PASS ===")
    for k, v in verdict["gates"].items():
        print(f"  {k:<40s}: {'PASS' if v.get('pass') else 'FAIL'}")
    print(f"Saved {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
