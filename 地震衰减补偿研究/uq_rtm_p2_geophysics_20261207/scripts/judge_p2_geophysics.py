#!/usr/bin/env python3
"""
Pre-Registered 9-Gate Mechanical Verdict Judge for UQ-RTM P2 (uq_rtm_p2_geophysics_20261207).
Frozen in PRE_RUN_HASHES.txt BEFORE executing any P2 experiments.
NEVER alters thresholds or hides failures (Scientific Integrity Iron Rule #4).
Pure Python 3.10 stdlib.
"""
import hashlib
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
S_MODELS = [
    "S1_Chimney_Base",
    "S2_StrongGrad_SteepDip",
    "S3_SharpQ_Multipath",
    "S4_NonScalar_SpatialQ",
    "S5_FD_GSLS_NoInvCrime",
    "S6_VolveTwin_ChalkGrad",
]
M_MODELS = ["Marm2_ScalarQ", "Marm2_SpatialQErr"]


def load_json(name):
    p = os.path.join(RES, name)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Missing required JSON: {p}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def check_hashes():
    hf = os.path.join(ROOT, "PRE_RUN_HASHES.txt")
    if not os.path.isfile(hf):
        return False, {"matched": 0, "bad": ["PRE_RUN_HASHES.txt missing"]}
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
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(check_no_nan(v) for v in obj.values())
    if isinstance(obj, list):
        return all(check_no_nan(v) for v in obj)
    return True


def main():
    st = load_json("p2_selftests.json")
    synths = {m: load_json(f"synth_{m}.json") for m in S_MODELS}
    marms = {m: load_json(f"synth_{m}.json") for m in M_MODELS}
    v25 = load_json("volve25_p2_fulldepth.json")
    v45 = load_json("volve45_248_p2_fulldepth.json")

    gates = {}

    # P2_G0: Integrity, hashes, T1-T15 self-tests, zero circshift, zero s70 in WE-QRTM, 4-SLS label, all finite
    h_ok, h_info = check_hashes()
    circ_hits = []
    for fn in sorted(os.listdir(os.path.join(ROOT, "scripts"))):
        if fn.endswith(".m"):
            txt = open(os.path.join(ROOT, "scripts", fn), encoding="utf-8", errors="replace").read()
            code = "\n".join(re.sub(r"%.*$", "", ln) for ln in txt.splitlines())
            if re.search(r"\bcircshift\b", code):
                circ_hits.append(fn)
    all_8 = {**synths, **marms}
    we_s70_free = all(all_8[m]["we_reg_params"].get("dormant_s70_removed_from_we_qrtm", False) for m in all_8)
    label_4sls = all(all_8[m].get("forward_solver") == "independent_8th_order_4SLS_GSLS_FD" for m in all_8)
    all_finite = all(check_no_nan(all_8[m]) for m in all_8) and check_no_nan(v25) and check_no_nan(v45)
    st_ok = bool(st["summary"]["all_pass"] and st["summary"]["total"] == 15)
    g0_pass = bool(st_ok and h_ok and len(circ_hits) == 0 and we_s70_free and label_4sls and all_finite)
    gates["P2_G0_Integrity_SelfTests_And_4SLS"] = {
        "pass": g0_pass,
        "selftests": st["summary"],
        "hashes": h_info,
        "circshift_hits": circ_hits,
        "we_s70_removed_8of8": we_s70_free,
        "solver_label_4sls_8of8": label_4sls,
        "all_finite": all_finite,
    }

    # P2_G1: Fair 20 dB soft-cap ablation (M1) on S1-S6: UQWSym20 m_lo > W1b20 m_lo on >= 5/6 models
    hero = "SoftDSA_Bent_v2_UQWSym20_25"
    w1b20 = "SoftDSA_Bent_v2_W1b20_25"
    w1b = "SoftDSA_Bent_v2_W1b_25"
    g1_deltas = {}
    g1_cap_share = {}
    for m in S_MODELS:
        wl = synths[m]["W_deep_lap"]
        d_bayes = wl[hero]["E1_m_lo_mean"] - wl[w1b20]["E1_m_lo_mean"]
        d_tot = wl[hero]["E1_m_lo_mean"] - wl[w1b]["E1_m_lo_mean"]
        d_cap = wl[w1b20]["E1_m_lo_mean"] - wl[w1b]["E1_m_lo_mean"]
        g1_deltas[m] = round(d_bayes, 6)
        g1_cap_share[m] = round(d_cap / d_tot, 4) if abs(d_tot) > 1e-9 else 0.0
    g1_wins = sum(1 for d in g1_deltas.values() if d > 0.0)
    gates["P2_G1_Fair_W1b20_Cap_Ablation"] = {
        "pass": bool(g1_wins >= 5),
        "wins_over_W1b20": g1_wins,
        "delta_m_lo_vs_W1b20": g1_deltas,
        "s20_cap_share_of_total_gain": g1_cap_share,
    }

    # P2_G2: Orthogonal dip_cone geometry ablation (M2) on steep-dip strong-gradient S2
    s2l = synths["S2_StrongGrad_SteepDip"]["W_deep_lap"]
    d_e1_nocone = s2l["SoftDSA_Bent_v2_NoCone_UQWSym20_25"]["E1_mean"] - s2l["SoftDSA_Str_UQWSym20_25"]["E1_mean"]
    d_ea_nocone = s2l["SoftDSA_Bent_v2_NoCone_UQWSym20_25"]["E_amp_sig_m1_mean"] - s2l["SoftDSA_Str_UQWSym20_25"]["E_amp_sig_m1_mean"]
    d_e1_cone18 = s2l["SoftDSA_Bent_v2_UQWSym20_25"]["E1_mean"] - s2l["SoftDSA_Str_Cone18_UQWSym20_25"]["E1_mean"]
    d_ea_cone18 = s2l["SoftDSA_Bent_v2_UQWSym20_25"]["E_amp_sig_m1_mean"] - s2l["SoftDSA_Str_Cone18_UQWSym20_25"]["E_amp_sig_m1_mean"]
    g2_pass = bool((d_e1_nocone > 0 and d_ea_nocone < 0) or (d_e1_cone18 > 0 and d_ea_cone18 < 0))
    gates["P2_G2_Orthogonal_DipCone_Ablation_S2"] = {
        "pass": g2_pass,
        "both_symmetric_pairs_pass": bool(d_e1_nocone > 0 and d_ea_nocone < 0 and d_e1_cone18 > 0 and d_ea_cone18 < 0),
        "NoCone_delta_E1_mean": round(d_e1_nocone, 6),
        "NoCone_delta_Eamp_sig_m1": round(d_ea_nocone, 6),
        "Cone18_delta_E1_mean": round(d_e1_cone18, 6),
        "Cone18_delta_Eamp_sig_m1": round(d_ea_cone18, 6),
    }

    # P2_G3: FreqNormLap robustness with strictly INDEPENDENT NoLap blind dip (fixes P1_G2 & M5b)
    s6 = synths["S6_VolveTwin_ChalkGrad"]
    s6_gain = s6["W_deep_lap"][hero]["E1_mean"] - s6["W_deep_nolap"][hero]["E1_mean"]
    s6_eb = abs(s6["noise_acc_lap"]["EBv2_log2err_mean"])
    s15_gains = {m: round(synths[m]["W_deep_lap"][hero]["E1_mean"] - synths[m]["W_deep_nolap"][hero]["E1_mean"], 6) for m in S_MODELS[:5]}
    s15_ebs = {m: round(abs(synths[m]["noise_acc_lap"]["EBv2_log2err_mean"]), 4) for m in S_MODELS[:5]}
    s15_gain_ok = all(v >= -0.05 for v in s15_gains.values())
    s15_eb_ok = all(v <= 0.60 for v in s15_ebs.values())
    indep_dip_ok = all(synths[m].get("nolap_blind_dip_independent", False) for m in S_MODELS)
    g3_pass = bool(indep_dip_ok and s6_gain >= 0.15 and s6_eb <= 0.80 and s15_gain_ok and s15_eb_ok)
    gates["P2_G3_FreqNormLap_IndependentDip_Robustness"] = {
        "pass": g3_pass,
        "independent_nolap_dip_6of6": indep_dip_ok,
        "S6_E1_gain_lap_minus_nolap": round(s6_gain, 6),
        "S6_abs_EBv2_log2err": round(s6_eb, 4),
        "S1_S5_E1_diff_lap_minus_nolap": s15_gains,
        "S1_S5_abs_EBv2_log2err": s15_ebs,
    }

    # P2_G4: Pareto frontier separation using NOISE-UNBIASED signal-component E_amp_sig(m=1) (M5d)
    uq1 = "SoftDSA_Bent_v2_UQW1b_25"
    eamp_red = {}
    for m in S_MODELS:
        wl = synths[m]["W_deep_lap"]
        ea_new = wl[hero]["E_amp_sig_m1_mean"]
        ea_old = wl[uq1]["E_amp_sig_m1_mean"]
        eamp_red[m] = round((ea_old - ea_new) / max(ea_old, 1e-12), 4)
    g4_wins = sum(1 for r in eamp_red.values() if r >= 0.20)
    s4l = synths["S4_NonScalar_SpatialQ"]["W_deep_lap"]
    s4_diff_we_oracle = s4l[uq1]["E1_m_lo_mean"] - s4l["SoftDSA_WE_QRTM_Reg15_W1b"]["E1_m_lo_mean"]
    s4_diff_we_blind = s4l[uq1]["E1_m_lo_mean"] - s4l["SoftDSA_WE_QRTM_Reg15_W1b_Blind"]["E1_m_lo_mean"]
    g4_pass = bool(g4_wins >= 5 and s4_diff_we_oracle >= -0.01)
    gates["P2_G4_Pareto_Frontier_NoiseUnbiased_Eamp"] = {
        "pass": g4_pass,
        "models_with_ge20pct_Eamp_sig_reduction": g4_wins,
        "Eamp_sig_m1_reduction_frac": eamp_red,
        "S4_UQW1b_minus_WE15_W1b_oracle_m_lo": round(s4_diff_we_oracle, 6),
        "S4_UQW1b_minus_WE15_W1b_blind_m_lo": round(s4_diff_we_blind, 6),
    }

    # P2_G5: Volve 4-25 Hz zero-well-leakage blind Q_eff closure (G_HF >= 1.20x, CV slope flatten >= 50%)
    cv25 = v25["spatial_8block_cv"]
    sq25 = v25["suite_Qeff_ols"]
    ghf25_full = sq25["G_HF_18_24"]["SoftDSA_Bent_v2_UQWSym20_PAnc_25"]
    sl25_eq = abs(sq25["res_slope"]["SoftDSA_Bent_v2_R0_Eq"])
    sl25_s20 = abs(sq25["res_slope"]["SoftDSA_Bent_v2_UQWSym20_PAnc_25"])
    flat25_full = (sl25_eq - sl25_s20) / max(sl25_eq, 1e-12)
    flat25_cv = cv25["cv_flatten_frac_UQWSym20"]
    ghf25_cv = cv25["cv_G_HF_UQWSym20_mean"]
    q_eff_25 = v25["blind_q_eff_zero_well_leak"]["Q_eff_ols"]
    g5_pass = bool(ghf25_full >= 1.20 and flat25_full >= 0.50 and flat25_cv >= 0.50)
    gates["P2_G5_Volve25_Blind_Qeff_Closure"] = {
        "pass": g5_pass,
        "Q_eff_ols": round(q_eff_25, 2),
        "full_G_HF_UQWSym20": round(ghf25_full, 4),
        "full_flatten_frac": round(flat25_full, 4),
        "cv8_G_HF_UQWSym20": round(ghf25_cv, 4),
        "cv8_flatten_frac": round(flat25_cv, 4),
    }

    # P2_G6: Volve 4-45 Hz 248-shot unified true 2D SoftDSA_Bent_v2 full-depth + indep-half split-half
    gm = v45["geom_meta"]
    cov_ratio_45 = gm["sb2"]["n_eff"] / max(gm["str"]["n_eff"], 1e-12)
    ovb_clip_sb2 = gm["sb2"]["ovb_clip_frac"]
    sm_sb2_120 = v45["suite_Q120_nominal"]["methods"]["SoftDSA_Bent_v2_UQWSym20_25_248"]["Smile_Frac"][2]
    psh_i = v45["split_half_indep_Q120"]["paired"]
    hf_uq1_m06 = psh_i["SoftDSA_Bent_v2_UQW1b_25_248"]["coh_hf"][0]
    hf_sym20_m06 = psh_i["SoftDSA_Bent_v2_UQWSym20_25_248"]["coh_hf"][0]
    hf_w1b_m06 = psh_i["SoftDSA_Bent_v2_W1b_25_248"]["coh_hf"][0]
    hf_w1b20_m06 = psh_i["SoftDSA_Bent_v2_W1b20_25_248"]["coh_hf"][0]
    hf_iq70_m06 = psh_i["SoftDSA_Bent_v2_IQ70_25_248"]["coh_hf"][0]
    cv45 = v45["cv_p1_to_p2"]
    det_max_m06 = max(hf_w1b_m06, hf_w1b20_m06, hf_iq70_m06)
    g6_pass = bool(
        cov_ratio_45 >= 0.90
        and ovb_clip_sb2 == 0.0
        and sm_sb2_120 <= 0.06
        and hf_uq1_m06 > det_max_m06
        and hf_sym20_m06 > det_max_m06
    )
    gates["P2_G6_Volve45_248_True2D_FullDepth_IndepSH"] = {
        "pass": g6_pass,
        "neff_sb2_over_str": round(cov_ratio_45, 4),
        "ovb_clip_sb2": ovb_clip_sb2,
        "Smile_Frac_sb2_Q120_m1": round(sm_sb2_120, 6),
        "indep_paired_hf_m06_UQW1b": round(hf_uq1_m06, 6),
        "indep_paired_hf_m06_UQWSym20": round(hf_sym20_m06, 6),
        "indep_paired_hf_m06_W1b20": round(hf_w1b20_m06, 6),
        "indep_paired_hf_m06_W1b": round(hf_w1b_m06, 6),
        "indep_paired_hf_m06_IQ70": round(hf_iq70_m06, 6),
        "cv_P1_to_P2_Q_ols": round(cv45["Q_train_P1_ols"], 2),
        "cv_P1_to_P2_flatten_frac": round(cv45["P2_flatten_frac_UQWSym20"], 4),
        "cv_P1_to_P2_G_HF": round(cv45["P2_G_HF_UQWSym20"], 4),
    }

    # P2_G7: Volve 4-45 Hz legacy overburden Smile_Frac zero-drift verification (< 1e-6)
    lc = v45["legacy_overburden_repro_p2_g7"]
    d_fwd = lc["max_diff_exact_fwd"]
    d_r0 = lc["per_method"]["DSA_R0_Eq_248"]["max_diff_exact_fwd"]
    g7_pass = bool(d_fwd < 1e-6 and d_r0 == 0.0)
    gates["P2_G7_Volve45_Legacy_Smile_ZeroDrift"] = {
        "pass": g7_pass,
        "max_diff_exact_fwd": d_fwd,
        "max_diff_central_diff": lc["max_diff_central_diff"],
        "DSA_R0_Eq_diff": d_r0,
    }

    # P2_G8: Official Marmousi-II independent 4-SLS GSLS-FD multi-seed benchmark
    m_hero = "SoftDSA_Bent_v2_UQWSym20_18"
    m_uq1 = "SoftDSA_Bent_v2_UQW1b_18"
    m_w1b = "SoftDSA_Bent_v2_W1b_18"
    m_w20 = "SoftDSA_Bent_v2_W1b20_18"
    m_detail = {}
    m_all_ok = True
    for mn in M_MODELS:
        d = marms[mn]
        wl = d["W_deep_lap"]
        snr_r0 = wl["RAW_R0"]["SNR_img_dB_mean"]
        rl2_15 = d["we_reg_activation_lap"]["deltas"]["WE_QRTM_Reg15"]["rel_L2_m_lo_mean"]
        ea_red = (wl[m_uq1]["E_amp_sig_m1_mean"] - wl[m_hero]["E_amp_sig_m1_mean"]) / max(wl[m_uq1]["E_amp_sig_m1_mean"], 1e-12)
        d_w1b = wl[m_hero]["E1_m_lo_mean"] - wl[m_w1b]["E1_m_lo_mean"]
        d_w20 = wl[m_hero]["E1_m_lo_mean"] - wl[m_w20]["E1_m_lo_mean"]
        d_we = wl[m_hero]["E1_m_lo_mean"] - wl["SoftDSA_WE_QRTM_Reg15_W1b"]["E1_m_lo_mean"]
        ok_m = (3.0 <= snr_r0 <= 5.0) and (rl2_15 >= 0.10) and (ea_red >= 0.15) and (d_w1b > 0.0) and (d_w20 > 0.0)
        m_all_ok = m_all_ok and ok_m
        m_detail[mn] = {
            "pass": ok_m,
            "RAW_R0_SNR_dB": round(snr_r0, 3),
            "WE15_rel_L2_m_lo": round(rl2_15, 4),
            "Eamp_sig_m1_reduction_vs_UQW1b": round(ea_red, 4),
            "delta_m_lo_vs_W1b": round(d_w1b, 6),
            "delta_m_lo_vs_W1b20": round(d_w20, 6),
            "delta_m_lo_vs_WE15_W1b_oracle": round(d_we, 6),
            "lu_speedup_all_m": d["compute_cost"]["lu_speedup_ratio_all_m"],
        }
    gates["P2_G8_Marmousi2_4SLS_MultiSeed"] = {"pass": bool(m_all_ok), "models": m_detail}

    n_pass = sum(1 for g in gates.values() if g["pass"])
    verdict = {
        "gates": gates,
        "summary": {
            "passed": n_pass,
            "total": len(gates),
            "all_pass": n_pass == len(gates),
            "failed_gates": [k for k, v in gates.items() if not v["pass"]],
        },
    }
    out_p = os.path.join(RES, "p2_geophysics_verdict.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)
    print(f"=== Pre-Registered UQ-RTM P2 Verdict: {n_pass}/{len(gates)} PASS ===")
    for k, v in gates.items():
        print(f"  {k:48s} : {'PASS' if v['pass'] else 'FAIL'}")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
