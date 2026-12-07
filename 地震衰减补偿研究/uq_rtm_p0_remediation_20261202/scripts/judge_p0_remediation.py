#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge_p0_remediation.py
=======================
Frozen pre-registered mechanical verdict script for Phase-2 RTM P0 Remediation
(uq_rtm_p0_remediation_20261202, Gates G0-G6). NEVER alter thresholds after freeze.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List


def load_j(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_no_circshift(scripts_dir: str) -> List[str]:
    hits: List[str] = []
    for fp in sorted(glob.glob(os.path.join(scripts_dir, "*.m"))):
        txt = open(fp, "r", encoding="utf-8").read()
        for lineno, line in enumerate(txt.splitlines(), start=1):
            code_part = line.split("%", 1)[0]
            if re.search(r"\bcircshift\b", code_part):
                hits.append(f"{os.path.basename(fp)}:L{lineno}")
    return hits


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    res_dir = os.path.join(root, "results")
    log_dir = os.path.join(root, "logs")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    report_path = os.path.join(root, "RESULTS_ZH.md")

    verdict: Dict[str, Any] = {"gates": {}, "summary": {}}

    # G0: Integrity Audit & Automated Self-Tests
    mt_path = os.path.join(res_dir, "p0_matlab_selftests.json")
    mt_data = load_j(mt_path) if os.path.isfile(mt_path) else None
    mt_ok = bool(mt_data and mt_data.get("all_pass"))
    circ_hits = check_no_circshift(here)
    audit_ok = False
    if os.path.isfile(report_path):
        cmd = [
            sys.executable,
            os.path.join(here, "render_and_audit_p0_rtm_report.py"),
            "--audit-only",
            "--report", report_path,
            "--results-dir", res_dir,
            "--scripts-dir", here,
            "--root-dir", root,
            "--log-out", os.path.join(log_dir, "integrity_audit_p0.log"),
        ]
        rc = subprocess.run(cmd, capture_output=True, text=True).returncode
        audit_ok = (rc == 0)
    verdict["gates"]["G0_P0_Integrity_And_SelfTests"] = {
        "pass": bool(mt_ok and len(circ_hits) == 0 and audit_ok),
        "matlab_selftests_pass": mt_ok,
        "matlab_selftests_count": f"{mt_data['passed']}/{mt_data['total']}" if mt_data else "MISSING",
        "circshift_hits_in_scripts": circ_hits,
        "report_integrity_audit_pass": audit_ok,
    }

    # G1: P0-1 Wrap-Free Well-Tie Verification
    v25_fd_p = os.path.join(res_dir, "volve25_p0_fulldepth.json")
    v45_zl_p = os.path.join(res_dir, "volve45_248_p0_zerolu.json")
    v25_fd = load_j(v25_fd_p) if os.path.isfile(v25_fd_p) else None
    v45_zl = load_j(v45_zl_p) if os.path.isfile(v45_zl_p) else None
    t1_t4_ok = bool(
        mt_data
        and all(
            mt_data["tests"][tk]["pass"]
            for tk in ("T1_zero_wraparound", "T2_shifted_trace_recovery", "T3_well_tie_split_self_lag", "T4_edge_cases")
        )
    )
    v25_cols_ok = bool(
        v25_fd
        and "DSA_Bent_v2_UQW1b_PAnc_25" in v25_fd["methods"]
        and all(
            k in v25_fd["methods"]["DSA_Bent_v2_UQW1b_PAnc_25"]
            for k in ("F5_R0band_trunc", "F5_Lag80_trunc", "F14_Lag80_trunc", "F5_UpperChalk", "F5_LowerRes", "F5_UpperChalk_80", "F5_LowerRes_80")
        )
    )
    v45_cols_ok = bool(
        v45_zl
        and "DSA_UQW1b_v2_25_248" in v45_zl["methods"]
        and all(
            k in v45_zl["methods"]["DSA_UQW1b_v2_25_248"]
            for k in ("F5_fix_trunc", "F5_r0_trunc", "F14_30m_trunc", "F14_60m_trunc", "F14_80m_trunc", "F5_UpperChalk", "F5_LowerRes")
        )
    )
    verdict["gates"]["G1_P0_1_WrapFree_WellTie"] = {
        "pass": bool(t1_t4_ok and len(circ_hits) == 0 and v25_cols_ok and v45_cols_ok),
        "selftests_T1_T4_pass": t1_t4_ok,
        "zero_circshift_in_scripts": len(circ_hits) == 0,
        "volve25_has_trunc_and_split": v25_cols_ok,
        "volve45_has_trunc_and_split": v45_cols_ok,
    }

    # G2: P0-2 Weighted tstar_anc & Volve 4-25 Hz Zero-LU vs Full-Depth Agreement
    if v25_fd is not None and "zerolu_vs_fulldepth_agreement" in v25_fd:
        ta = v25_fd["tstar_anc_p0"]
        ag = v25_fd["zerolu_vs_fulldepth_agreement"]
        prop25 = "DSA_Bent_v2_UQW1b_PAnc_25"
        t_b2_new = float(ta["tanc_new_wmed_ms"]["b2"])
        dt_b2_new = float(ta["dt_res_new_ms"]["b2"])
        ovb_clip_new = float(ta["clip_diag"]["ovb_clip_new_b2_act"])
        max_rl2 = float(ag["max_res_rel_L2"])
        max_df5 = float(ag["max_F5_R0band_abs_diff"])
        max_df14 = float(ag["max_F14_Lag80_abs_diff"])
        ghf25 = float(v25_fd["G_HF_18_24"][prop25])
        sm25 = float(v25_fd["methods"][prop25]["Smile_Frac"][1])
        g2_ok = (
            (10.0 <= t_b2_new <= 13.0)
            and (dt_b2_new >= 9.5)
            and (ovb_clip_new <= 1e-6)
            and (max_rl2 < 1e-4)
            and (max_df5 < 0.002)
            and (max_df14 < 0.002)
            and (ghf25 >= 1.25)
            and (sm25 <= 0.08)
        )
        verdict["gates"]["G2_P0_2_Volve25_WeightedTanc_And_Agreement"] = {
            "pass": bool(g2_ok),
            "tanc_b2_old_to_new_ms": [float(ta["tanc_old_ms"]["b2"]), t_b2_new],
            "dt_res_b2_old_to_new_ms": [float(ta["dt_res_old_ms"]["b2"]), dt_b2_new],
            "ovb_clip_old_to_new": [float(ta["clip_diag"]["ovb_clip_old_b2_act"]), ovb_clip_new],
            "zerolu_vs_fulldepth_max_res_rel_L2": max_rl2,
            "zerolu_vs_fulldepth_max_F5_abs_diff": max_df5,
            "zerolu_vs_fulldepth_max_F14_abs_diff": max_df14,
            "G_HF_18_24_Bent_v2_UQW1b": ghf25,
            "Smile_Frac_m1_Bent_v2_UQW1b": sm25,
        }
    else:
        verdict["gates"]["G2_P0_2_Volve25_WeightedTanc_And_Agreement"] = {"pass": False, "status": "PENDING_VOLVE25"}

    # G3: P0-2 Volve 4-45 Hz 248-Shot Zero-LU Exact Re-Evaluation
    if v45_zl is not None:
        td = v45_zl["tstar_anc_p0"]
        geoms = ("dsa", "sa", "dray", "sray")
        repro_ok = all(float(td[g]["repro_abs_err_ms"]) < 1e-3 for g in geoms)
        zero_clip_ok = all(
            float(td[g]["rm_zero_clip_frac"]) == 0.0 and float(td[g]["wel_ext_zero_clip_frac"]) == 0.0
            for g in geoms
        )
        tnew_ok = all(10.0 <= float(td[g]["tanc_new_wmed_ms"]) <= 13.0 for g in geoms)
        prop45 = "DSA_UQW1b_v2_25_248"
        ghf45 = float(v45_zl["G_HF_28_40"][prop45])
        psh = v45_zl["paired_split_half"]
        psh_uq_m06 = float(psh[prop45]["coh_hf"][0])
        psh_w1_m06 = float(psh["DSA_W1b_25_248"]["coh_hf"][0])
        psh_iq_m06 = float(psh["DSA_IQ70_25_248"]["coh_hf"][0])
        psh_beats = (psh_uq_m06 > psh_w1_m06) and (psh_uq_m06 > psh_iq_m06)
        g3_ok = repro_ok and zero_clip_ok and tnew_ok and (ghf45 >= 1.40) and psh_beats
        verdict["gates"]["G3_P0_2_Volve45_248_ZeroLU_Exact"] = {
            "pass": bool(g3_ok),
            "tanc_repro_all_lt_1e3_ms": repro_ok,
            "zero_clip_rm_and_wellext": zero_clip_ok,
            "tanc_new_wmed_ms": {g: float(td[g]["tanc_new_wmed_ms"]) for g in geoms},
            "dt_res_new_ms": {g: float(td[g]["dt_res_new_ms"]) for g in geoms},
            "G_HF_28_40_DSA_UQW1b": ghf45,
            "paired_hf_m06_UQW1b_vs_W1b_vs_IQ70": [psh_uq_m06, psh_w1_m06, psh_iq_m06],
            "paired_hf_m06_beats_det": psh_beats,
        }
    else:
        verdict["gates"]["G3_P0_2_Volve45_248_ZeroLU_Exact"] = {"pass": False, "status": "PENDING_VOLVE45"}

    # Load S1-S6 synthetic results
    s_names = [
        "S1_Chimney_Base",
        "S2_StrongGrad_SteepDip",
        "S3_SharpQ_Multipath",
        "S4_NonScalar_SpatialQ",
        "S5_FD_GSLS_NoInvCrime",
        "S6_VolveTwin_ChalkGrad",
    ]
    s_data: Dict[str, Dict[str, Any]] = {}
    for sn in s_names:
        sp = os.path.join(res_dir, f"synth_{sn}.json")
        if os.path.isfile(sp):
            s_data[sn] = load_j(sp)

    # G4: P0-3 Active WE_QRTM_Reg15/20/25 & DSA_WE_QRTM_Reg15/20/25_W1b (No Dormant 70 dB!)
    if len(s_data) == 6:
        no_s70_flag = all(bool(s_data[sn]["we_reg_params"]["dormant_s70_removed_from_we_qrtm"]) for sn in s_names)
        strong_models = ("S1_Chimney_Base", "S3_SharpQ_Multipath", "S5_FD_GSLS_NoInvCrime", "S6_VolveTwin_ChalkGrad")
        act_e1 = {sn: float(s_data[sn]["we_reg_activation"]["WE_QRTM_Reg15"]["abs_delta_E1_m_lo"]) for sn in s_names}
        act_l2 = {sn: float(s_data[sn]["we_reg_activation"]["WE_QRTM_Reg15"]["rel_L2_vs_Unreg_m_lo"]) for sn in s_names}
        strong_ok = all(act_e1[sn] >= 0.05 and act_l2[sn] >= 0.10 for sn in strong_models)
        mono_map = {}
        for sn in s_names:
            ms_list = s_data[sn]["m"]
            tag_mlo = f"m_{round(float(ms_list[0]) * 100):03d}"
            wq = s_data[sn]["we_reg_activation"]["ws_quantiles"][tag_mlo]
            w15 = float(wq["ws_Reg15_p10_med_p90"][1])
            w20 = float(wq["ws_Reg20_p10_med_p90"][1])
            w25 = float(wq["ws_Reg25_p10_med_p90"][1])
            mono_map[sn] = {"ws_med_15_20_25": [w15, w20, w25], "monotonic_active": bool(w15 < w20 < w25 < 0.99)}
        mono_ok = all(v["monotonic_active"] for v in mono_map.values())
        g4_ok = no_s70_flag and strong_ok and mono_ok
        verdict["gates"]["G4_P0_3_Active_WE_QRTM_15_20_25dB"] = {
            "pass": bool(g4_ok),
            "no_dormant_s70_in_we_qrtm": no_s70_flag,
            "strong_models_Reg15_active": strong_ok,
            "abs_delta_E1_Reg15_vs_Unreg_m_lo": act_e1,
            "rel_L2_Reg15_vs_Unreg_m_lo": act_l2,
            "ws_monotonicity_m_lo": mono_map,
        }
    else:
        verdict["gates"]["G4_P0_3_Active_WE_QRTM_15_20_25dB"] = {"pass": False, "status": f"PENDING_SYNTH ({len(s_data)}/6)"}

    # G5: P0-3 S1-S6 Hard Head-to-Head vs Active 15/20/25 dB WE-QRTM (including active Reg*_W1b!)
    if len(s_data) == 6:
        snr_map_out = {sn: float(s_data[sn]["W_deep"]["RAW_R0"]["SNR_img_dB_mean"]) for sn in s_names}
        eb_map_out = {sn: float(s_data[sn]["noise_acc"]["DSA_EBv2_log2err"]) for sn in s_names}
        snr_ok = all(2.0 <= v <= 6.0 for v in snr_map_out.values())
        eb_ok = all(abs(v) <= 0.50 for v in eb_map_out.values())
        det_keys = ("WE_QRTM_Reg15", "WE_QRTM_Reg20", "WE_QRTM_Reg25",
                    "DSA_WE_QRTM_Reg15", "DSA_WE_QRTM_Reg20", "DSA_WE_QRTM_Reg25")
        w1b_keys = ("DSA_WE_QRTM_Reg15_W1b", "DSA_WE_QRTM_Reg20_W1b", "DSA_WE_QRTM_Reg25_W1b")
        beat_det, beat_w1b = 0, 0
        details = {}
        for sn in s_names:
            wd = s_data[sn]["W_deep"]
            p_lo = float(wd["DSA_Bent_v2_UQW1b_25"]["E1"][0])
            det_max = max(float(wd[k]["E1"][0]) for k in det_keys)
            w1b_max = max(float(wd[k]["E1"][0]) for k in w1b_keys)
            beat_det += int(p_lo > det_max)
            beat_w1b += int(p_lo >= w1b_max - 0.005)
            details[sn] = {
                "m_lo_Bent_v2_UQW1b": p_lo,
                "m_lo_max_det_Reg15_20_25": det_max,
                "m_lo_max_active_WE_Reg_W1b": w1b_max,
                "delta_vs_max_det": p_lo - det_max,
                "delta_vs_max_WE_Reg_W1b": p_lo - w1b_max,
                "E_amp_mean_UQW1b_vs_DSA_WE_Reg15_W1b": [
                    float(wd["DSA_Bent_v2_UQW1b_25"]["E_amp_mean"]),
                    float(wd["DSA_WE_QRTM_Reg15_W1b"]["E_amp_mean"]),
                ],
            }
        g5_ok = snr_ok and eb_ok and (beat_det >= 5) and (beat_w1b >= 5)
        verdict["gates"]["G5_P0_3_S1_S6_HardHeadToHead_UncertainQ"] = {
            "pass": bool(g5_ok),
            "all_snr_in_2_6_dB": snr_ok,
            "all_eb_abs_log2err_le_050": eb_ok,
            "RAW_R0_SNR_dB": snr_map_out,
            "EBv2_log2err": eb_map_out,
            "beat_all_6_det_Reg_count": f"{beat_det}/6",
            "beat_or_tie_all_3_WE_Reg_W1b_count": f"{beat_w1b}/6",
            "details": details,
        }
    else:
        verdict["gates"]["G5_P0_3_S1_S6_HardHeadToHead_UncertainQ"] = {"pass": False, "status": f"PENDING_SYNTH ({len(s_data)}/6)"}

    # G6: P0-3 S6_VolveTwin_ChalkGrad Fold Recovery + Independent GSLS FD S5
    if "S6_VolveTwin_ChalkGrad" in s_data and "S5_FD_GSLS_NoInvCrime" in s_data:
        s6 = s_data["S6_VolveTwin_ChalkGrad"]
        s5 = s_data["S5_FD_GSLS_NoInvCrime"]
        neff_v1 = float(s6["xmir_stats"]["W_deep_med_neff_v1"])
        neff_v2 = float(s6["xmir_stats"]["W_deep_med_neff_v2"])
        s6_v1 = float(s6["W_deep"]["DSA_Bent_v1_UQW1b_25"]["E1_mean"])
        s6_v2 = float(s6["W_deep"]["DSA_Bent_v2_UQW1b_25"]["E1_mean"])
        s6_sm = float(s6["W_deep"]["DSA_Bent_v2_UQW1b_25"]["Smile_Frac_mean"])
        s6_ok = (neff_v2 > neff_v1) and (s6_v2 > s6_v1) and (s6_sm <= 0.08)

        wd5 = s5["W_deep"]
        s5_p = float(wd5["DSA_Bent_v2_UQW1b_25"]["E1_mean"])
        s5_base_max = max(
            float(wd5[k]["E1_mean"])
            for k in ("RAW_R0", "WE_QRTM_Unreg", "WE_QRTM_Reg15", "WE_QRTM_Reg20", "WE_QRTM_Reg25")
        )
        s5_ok = s5_p > s5_base_max
        verdict["gates"]["G6_P0_3_S6_VolveTwin_And_S5_GSLS"] = {
            "pass": bool(s6_ok and s5_ok),
            "S6_neff_v1_vs_v2": [neff_v1, neff_v2],
            "S6_E1_mean_v1_vs_v2": [s6_v1, s6_v2],
            "S6_Smile_Frac_v2": s6_sm,
            "S6_pass": s6_ok,
            "S5_E1_mean_UQW1b_vs_max_R0_WE": [s5_p, s5_base_max],
            "S5_pass": s5_ok,
        }
    else:
        verdict["gates"]["G6_P0_3_S6_VolveTwin_And_S5_GSLS"] = {"pass": False, "status": "PENDING_S5_S6"}

    n_pass = sum(1 for v in verdict["gates"].values() if v.get("pass"))
    n_tot = len(verdict["gates"])
    verdict["summary"] = {"passed": n_pass, "total": n_tot}
    out_p = os.path.join(res_dir, "p0_remediation_verdict.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)
    print(f"=== Pre-Registered P0 Remediation Verdict: {n_pass}/{n_tot} PASS ===")
    for k, v in verdict["gates"].items():
        print(f"  {k:<46s}: {'PASS' if v.get('pass') else 'FAIL'}")
    print(f"Saved {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
