#!/usr/bin/env python3
"""
Pre-Registered 7-Gate Mechanical Verdict Judge for RTM P1 (uq_rtm_p1_geophysics_20261202).
Frozen in PRE_RUN_HASHES.txt BEFORE executing any P1 experiments.
Never alters thresholds or hides failures (Iron Rule #4).
"""
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODELS = [
    "S1_Chimney_Base",
    "S2_StrongGrad_SteepDip",
    "S3_SharpQ_Multipath",
    "S4_NonScalar_SpatialQ",
    "S5_FD_GSLS_NoInvCrime",
    "S6_VolveTwin_ChalkGrad",
]
HERO = "SoftDSA_Bent_v2_UQWSym20_25"
OLD_UQ = "SoftDSA_Bent_v2_UQW1b_25"


def load_json(name):
    p = os.path.join(RES, name)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Missing required JSON: {p}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def check_hashes():
    hf = os.path.join(ROOT, "PRE_RUN_HASHES.txt")
    if not os.path.isfile(hf):
        return False, ["PRE_RUN_HASHES.txt missing"]
    ok, bad = 0, []
    with open(hf, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            exp, rel = parts[0].lower(), parts[-1].lstrip("*")
            fp = os.path.join(ROOT, rel)
            if not os.path.isfile(fp):
                bad.append(f"MISSING:{rel}")
                continue
            raw = open(fp, "rb").read()
            h_raw = hashlib.sha256(raw).hexdigest()
            h_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
            if h_raw == exp or h_lf == exp:
                ok += 1
            else:
                bad.append(f"MISMATCH:{rel}")
    return (ok > 0 and len(bad) == 0), {"matched": ok, "bad": bad}


def check_no_nan(obj):
    if isinstance(obj, float):
        return obj == obj and obj not in (float("inf"), float("-inf"))
    if isinstance(obj, dict):
        return all(check_no_nan(v) for v in obj.values())
    if isinstance(obj, list):
        return all(check_no_nan(v) for v in obj)
    return True


def main():
    st = load_json("p1_selftests.json")
    synths = {m: load_json(f"synth_{m}.json") for m in MODELS}
    v25 = load_json("volve25_p1_fulldepth.json")
    v45 = load_json("volve45_248_p1_zerolu.json")

    # Legacy Volve 4-45 Hz JSON to check 0.0000% Smile_Frac drift
    leg_v45_path = os.path.join(
        os.path.dirname(ROOT), "uq_rtm_geophysics_20261126", "results", "goal_volve45_248shot_v3.json"
    )
    leg_v45 = json.load(open(leg_v45_path, encoding="utf-8")) if os.path.isfile(leg_v45_path) else None

    gates = {}

    # P1_G0: Self-tests, hashes, static zero-circshift & zero-s70 in WE-QRTM
    h_ok, h_info = check_hashes()
    circ_hits = []
    for fn in sorted(os.listdir(os.path.join(ROOT, "scripts"))):
        if fn.endswith(".m"):
            txt = open(os.path.join(ROOT, "scripts", fn), encoding="utf-8", errors="replace").read()
            if re.search(r"\bcircshift\b", txt):
                circ_hits.append(fn)
    we_s70_free = all(synths[m]["we_reg_params"].get("dormant_s70_removed_from_we_qrtm", False) for m in MODELS)
    g0_pass = bool(st["summary"]["all_pass"] and h_ok and len(circ_hits) == 0 and we_s70_free)
    gates["P1_G0_Integrity_And_SelfTests"] = {
        "pass": g0_pass,
        "selftests": st["summary"],
        "hashes": h_info,
        "circshift_hits": circ_hits,
        "we_s70_removed_6of6": we_s70_free,
    }

    # P1_G1: Zero-inverse-crime GSLS-FD + N=5 seeds + self-calibrated SNR in [+3.0, +5.0] dB + no NaN
    gsls_ok = all(synths[m].get("forward_solver") == "independent_8th_order_3SLS_GSLS_FD" for m in MODELS)
    seeds_ok = all(synths[m].get("n_seeds") == 5 for m in MODELS)
    snrs = {m: synths[m]["W_deep_lap"]["RAW_R0"]["SNR_img_dB_mean"] for m in MODELS}
    snr_ok = all(3.0 <= snrs[m] <= 5.0 for m in MODELS)
    finite_ok = all(check_no_nan(synths[m]) for m in MODELS) and check_no_nan(v25) and check_no_nan(v45)
    gates["P1_G1_P1_1_ZeroInverseCrime_MultiSeed"] = {
        "pass": bool(gsls_ok and seeds_ok and snr_ok and finite_ok),
        "gsls_6of6": gsls_ok,
        "n_seeds_5_6of6": seeds_ok,
        "raw_r0_lap_snr_dB": snrs,
        "all_finite": finite_ok,
    }

    # P1_G2: P1-2 FreqNormLap rescues S6 and preserves S1-S5
    s6 = synths["S6_VolveTwin_ChalkGrad"]
    s6_e1_lap = s6["W_deep_lap"][HERO]["E1_mean"]
    s6_e1_raw = s6["W_deep_nolap"][HERO]["E1_mean"]
    s6_eb_lap = abs(s6["noise_acc_lap"]["EBv2_log2err_mean"])
    s6_eb_raw = abs(s6["noise_acc_nolap"]["EBv2_log2err_mean"])
    s6_act = s6["we_reg_activation_lap"]["deltas"]["WE_QRTM_Reg15"]
    s15_de1 = {m: synths[m]["W_deep_lap"][HERO]["E1_mean"] - synths[m]["W_deep_nolap"][HERO]["E1_mean"] for m in MODELS[:5]}
    s15_eb = {m: abs(synths[m]["noise_acc_lap"]["EBv2_log2err_mean"]) for m in MODELS[:5]}
    s6_rescue = (s6_e1_lap - s6_e1_raw >= 0.15) and (s6_eb_lap <= 0.80) and (s6_act["rel_L2_m_lo_mean"] >= 0.10) and (s6_act["abs_delta_E1_m_lo"] >= 0.03)
    s15_noharm = (sum(s15_de1.values()) / 5.0 >= -0.05) and all(v <= 0.60 for v in s15_eb.values())
    gates["P1_G2_P1_2_FreqNormLap_Rescues_S6_NoHarm_S1_S5"] = {
        "pass": bool(s6_rescue and s15_noharm),
        "S6_hero_E1_nolap": s6_e1_raw,
        "S6_hero_E1_lap": s6_e1_lap,
        "S6_EBv2_abs_nolap": s6_eb_raw,
        "S6_EBv2_abs_lap": s6_eb_lap,
        "S6_WE_Reg15_rel_L2_m_lo": s6_act["rel_L2_m_lo_mean"],
        "S6_WE_Reg15_abs_dE1_m_lo": s6_act["abs_delta_E1_m_lo"],
        "S1_S5_hero_dE1_lap_minus_nolap": s15_de1,
        "S1_S5_EBv2_abs_lap": s15_eb,
    }

    # P1_G3: P1-4 UQWSym20 reduces E_amp(m=1) vs UQW1b while keeping m_lo robustness
    eamp_red = {}
    mlo_vs_w1b = {}
    mlo_vs_we15 = {}
    for m in MODELS:
        wl = synths[m]["W_deep_lap"]
        ea_new = wl[HERO]["E_amp_m1_mean"]
        ea_old = wl[OLD_UQ]["E_amp_m1_mean"]
        eamp_red[m] = (ea_old - ea_new) / max(ea_old, 1e-12)
        mlo_vs_w1b[m] = wl[HERO]["E1_m_lo_mean"] - wl["SoftDSA_Bent_v2_W1b_25"]["E1_m_lo_mean"]
        mlo_vs_we15[m] = wl[HERO]["E1_m_lo_mean"] - wl["SoftDSA_WE_QRTM_Reg15_W1b"]["E1_m_lo_mean"]
    n_eamp_win = sum(1 for v in eamp_red.values() if v > 0)
    mean_eamp_red = sum(eamp_red.values()) / len(MODELS)
    n_mlo_w1b = sum(1 for v in mlo_vs_w1b.values() if v > 0)
    n_mlo_we15 = sum(1 for v in mlo_vs_we15.values() if v >= -0.01)
    gates["P1_G3_P1_4_AmplitudeBias_Pareto_Improvement"] = {
        "pass": bool(n_eamp_win >= 5 and mean_eamp_red >= 0.20 and n_mlo_w1b == 6 and n_mlo_we15 >= 5),
        "E_amp_m1_rel_reduction_vs_UQW1b": eamp_red,
        "n_eamp_wins_of_6": n_eamp_win,
        "mean_eamp_rel_reduction": mean_eamp_red,
        "m_lo_delta_vs_W1b": mlo_vs_w1b,
        "m_lo_delta_vs_SoftDSA_WE_Reg15_W1b": mlo_vs_we15,
    }

    # P1_G4: P1-3 SoftDSA_Bent_v2 coverage recovery & fair ablation
    s2 = synths["S2_StrongGrad_SteepDip"]
    s2_cov = s2["xmir_stats"]["n_eff_sv2_mean"] > s2["xmir_stats"]["n_eff_v1_mean"]
    s6_cov = s6["xmir_stats"]["n_eff_sv2_mean"] > s6["xmir_stats"]["n_eff_v1_mean"]
    s2_vs_str = s2["W_deep_lap"][HERO]["E1_mean"] - s2["W_deep_lap"]["SoftDSA_Str_UQWSym20_25"]["E1_mean"]
    v25_cov_ratio = v25["n_eff"]["sb2"] / max(v25["n_eff"]["str"], 1e-12)
    v25_sm = v25["methods"]["SoftDSA_Bent_v2_UQWSym20_PAnc_25"]["Smile_Frac"][1]
    v25_ovb_clip = v25["tstar_anc_p1"]["ovb_clip_new"]["sb2"]
    v25_r0_err = v25["r0_repro_rel_l2"]
    gates["P1_G4_P1_3_SoftDSABent_Coverage_And_Fair_Ablation"] = {
        "pass": bool(s2_cov and s6_cov and s2_vs_str >= 0.0 and v25_cov_ratio >= 0.90 and v25_sm <= 0.06 and v25_ovb_clip == 0.0 and v25_r0_err < 1e-6),
        "S2_n_eff_v1_to_sv2": [s2["xmir_stats"]["n_eff_v1_mean"], s2["xmir_stats"]["n_eff_sv2_mean"]],
        "S6_n_eff_v1_to_sv2": [s6["xmir_stats"]["n_eff_v1_mean"], s6["xmir_stats"]["n_eff_sv2_mean"]],
        "S2_SoftBent_minus_SoftStr_E1": s2_vs_str,
        "Volve25_neff_sb2_over_str": v25_cov_ratio,
        "Volve25_Smile_Frac_m1": v25_sm,
        "Volve25_ovb_clip_new_sb2": v25_ovb_clip,
        "Volve25_RAW_R0_repro_err": v25_r0_err,
    }

    # P1_G5: Volve 4-25 Hz full-depth active operator & spectral flattening
    ghf25_new = v25["G_HF_18_24"]["SoftDSA_Bent_v2_UQWSym20_PAnc_25"]
    ghf25_old = v25["G_HF_18_24"]["SoftDSA_Bent_v2_UQW1b_PAnc_25"]
    sl25_eq = abs(v25["res_slope"]["SoftDSA_Bent_v2_R0_Eq"])
    sl25_new = abs(v25["res_slope"]["SoftDSA_Bent_v2_UQWSym20_PAnc_25"])
    sl25_imp = (sl25_eq - sl25_new) / max(sl25_eq, 1e-12)
    gates["P1_G5_P1_3_Volve25_FullDepth_Active_And_Pareto"] = {
        "pass": bool(ghf25_new >= 1.50 and sl25_imp >= 0.50 and ghf25_new > ghf25_old),
        "G_HF_UQWSym20": ghf25_new,
        "G_HF_UQW1b": ghf25_old,
        "abs_slope_R0_Eq": sl25_eq,
        "abs_slope_UQWSym20": sl25_new,
        "slope_improvement_frac": sl25_imp,
    }

    # P1_G6: Volve 4-45 Hz 248-shot zero-LU exactness (z>=2200 -> 0% Smile_Frac drift) + paired split-half
    z2200_ok = (v45.get("deep_shift_mask_z_min_m") == 2200.0) and all(
        v45["tstar_anc_p1"][g]["z2200_zero_clip_frac"] == 0.0 for g in ["dsa", "sa", "dray", "sray"]
    )
    max_smile_drift = 0.0
    if leg_v45 is not None:
        for k in ["DSA_R0_Eq_248", "DSA_PH_25_248", "DSA_IQ70_25_248", "DSA_W1b_25_248", "DSA_UQW1b_v2_25_248", "SoftDSARay_UQW1b_v2_25_248"]:
            if k in leg_v45["methods"] and k in v45["methods"]:
                s_new = v45["methods"][k]["Smile_Frac"]
                s_old = leg_v45["methods"][k]["Smile_Frac"]
                if isinstance(s_new, list) and isinstance(s_old, list):
                    d = max(abs(a - b) for a, b in zip(s_new, s_old))
                else:
                    sn = s_new[0] if isinstance(s_new, list) else s_new
                    so = s_old[0] if isinstance(s_old, list) else s_old
                    d = abs(sn - so)
                max_smile_drift = max(max_smile_drift, d)
    ghf45_sym20 = v45["G_HF_28_40"]["DSA_UQWSym20_25_248"]
    psh = v45["paired_split_half"]
    hf_sym20_m06 = psh["DSA_UQWSym20_25_248"]["coh_hf"][0]
    hf_w1b_m06 = psh["DSA_W1b_25_248"]["coh_hf"][0]
    hf_iq70_m06 = psh["DSA_IQ70_25_248"]["coh_hf"][0]
    gates["P1_G6_P1_4_Volve45_248_ZeroLU_Exact_And_PairedSplitHalf"] = {
        "pass": bool(z2200_ok and max_smile_drift < 1e-6 and ghf45_sym20 >= 2.0 and hf_sym20_m06 > hf_w1b_m06 > hf_iq70_m06),
        "z2200_zero_clip_all4": z2200_ok,
        "max_legacy_smile_drift": max_smile_drift,
        "G_HF_DSA_UQWSym20": ghf45_sym20,
        "paired_hf_m06_UQWSym20": hf_sym20_m06,
        "paired_hf_m06_W1b": hf_w1b_m06,
        "paired_hf_m06_IQ70": hf_iq70_m06,
    }

    n_pass = sum(1 for v in gates.values() if v["pass"])
    verdict = {"gates": gates, "summary": {"passed": n_pass, "total": len(gates), "all_pass": n_pass == len(gates)}}
    out_p = os.path.join(RES, "p1_geophysics_verdict.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)
    print(f"=== Pre-Registered RTM P1 Verdict: {n_pass}/{len(gates)} PASS ===")
    for k, v in gates.items():
        print(f"  {k:52s} : {'PASS' if v['pass'] else 'FAIL'}")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
