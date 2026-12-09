#!/usr/bin/env python3
"""
Pre-Registered Mechanical Judge for UQ-RTM P3 Multi-Field Real-Data Validation
(uq_rtm_p3_field_20261209). Pure stdlib Python 3.10.

FROZEN BEFORE EXECUTION (see PRE_RUN_HASHES.txt).
NEVER modify thresholds post-hoc! All floating-point comparisons use explicit tolerances
(zero literal == 0.0 float checks, incorporating the P2_G7 lesson).
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

FLOAT_TOL = 1e-12


def load_json(name: str):
    p = os.path.join(RES, name)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def check_hashes(hash_file: str):
    if not os.path.isfile(hash_file):
        return False, {"error": f"Missing {hash_file}"}
    mismatches = []
    checked = 0
    for ln in open(hash_file, encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        want, rel = ln.split(None, 1)
        rel = rel.strip().lstrip("*")
        p = os.path.join(os.path.dirname(hash_file), rel.replace("/", os.sep))
        if not os.path.isfile(p):
            mismatches.append({"file": rel, "error": "missing"})
            continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest().lower()
        checked += 1
        if h != want.lower():
            mismatches.append({"file": rel, "want": want.lower(), "got": h})
    return (checked > 0 and len(mismatches) == 0), {"checked": checked, "mismatches": mismatches}


def main():
    gates = []

    def add_gate(gid: str, passed: bool, summary: str, details: dict):
        gates.append({
            "gate_id": gid,
            "status": "PASS" if bool(passed) else "FAIL",
            "summary": summary,
            "details": details,
        })

    # P3_G0: Pre-run hashes, selftests, SHA-256 & Viking disjointness
    st_m = load_json("p3_selftests.json")
    prep = load_json("p3_data_prep_manifest.json")
    h_ok, h_det = check_hashes(os.path.join(ROOT, "PRE_RUN_HASHES.txt"))
    p2_ok, p2_det = check_hashes(r"c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\PRE_RUN_HASHES.txt")
    st_ok = bool(st_m and st_m.get("all_pass") is True and st_m.get("n_failed", 1) == 0)
    sha_ok = bool(prep and prep.get("all_sha256_exact") is True)
    disj = (prep or {}).get("viking_disjointness", {})
    disj_ok = bool(disj.get("domain_gap_m", -1) >= 1000.0 and disj.get("shared_shots", -1) == 0)
    g0_pass = h_ok and p2_ok and st_ok and sha_ok and disj_ok
    add_gate(
        "P3_G0_Integrity_Hashes_And_Disjointness",
        g0_pass,
        f"P3_hashes={h_ok} ({h_det.get('checked',0)}), P2_hashes={p2_ok} ({p2_det.get('checked',0)}), "
        f"selftests={st_ok}, viking_sha={sha_ok}, gap_m={disj.get('domain_gap_m')}",
        {"p3_hashes": h_det, "p2_hashes": p2_det, "selftests": st_m, "viking_sha_ok": sha_ok, "disjointness": disj},
    )

    # P3_G1: Cross-basin 7-well beta_c & 4-well VSP Q synthesis + exact formula check vs P2
    wv = load_json("p3_well_vsp_synthesis.json")
    if wv:
        nw = len(wv.get("wells", {}))
        nv = len(wv.get("vsp_q_wells", {}))
        errs = []
        for k in ("Volve_5081_4_25Hz", "Volve_5081_4_45Hz"):
            rc = wv.get("p2_volve_reconciliation", {}).get(k)
            if rc:
                for a, b in zip(rc["p2_reported_blue_sens_0_015_028"], rc["formula_check_vs_p2"]):
                    errs.append(abs(float(a) - float(b)))
        max_err = max(errs) if errs else float("inf")
        med45 = wv["pooled_fine_ai_beta_c"]["6_45Hz"]["median"]
        g1_pass = (nw == 7 and nv == 4 and max_err < 1e-6 and math.isfinite(med45))
        add_gate(
            "P3_G1_WellVSP_7Wells_4VSP_Synthesis",
            g1_pass,
            f"wells={nw}/7, vsp={nv}/4, max_formula_err={max_err:.2e} (<1e-6), pooled_beta_6_45Hz_med={med45:+.4f}",
            {"n_wells": nw, "n_vsp": nv, "max_formula_err": max_err, "pooled_beta_6_45Hz_med": med45},
        )
    else:
        add_gate("P3_G1_WellVSP_7Wells_4VSP_Synthesis", False, "Missing p3_well_vsp_synthesis.json", {})

    # P3_G2 & P3_G3: Volve 2nd OBC cable dline=5065 (248 shots, 4-25 Hz)
    v65 = load_json("p3_volve5065_fulldepth.json")
    if v65:
        gm = v65["geom_meta"]
        max_clip = max(float(gm[g]["ovb_clip_frac"]) for g in gm)
        ne_ratio = float(gm["sb2"]["n_eff"]) / max(float(gm["str"]["n_eff"]), 1e-12)
        qe = v65["blind_q_eff_full"]
        q_ols = float(qe["Q_eff_ols"])
        beta_ols = float(qe["beta_ols"])
        r2_ols = float(qe["r2_ols"])
        ghf_qeff = float(v65["suite_Qeff_ols"]["G_HF"]["SoftDSA_Bent_v2_UQWSym20"])
        cv_flat = float(v65["spatial_8block_cv"]["cv_flatten_frac_UQWSym20"])
        g2_pass = (
            max_clip <= 1e-4 + FLOAT_TOL
            and ne_ratio >= 1.0 - FLOAT_TOL
            and (30.0 <= q_ols <= 600.0)
            and beta_ols < 0.0
            and ghf_qeff >= 1.05
            and cv_flat >= 0.40
        )
        add_gate(
            "P3_G2_Volve5065_ZeroClip_And_BlindQ",
            g2_pass,
            f"max_ovb_clip={max_clip:.6f}, neff_sb2/str={ne_ratio:.4f}, Q_ols={q_ols:.1f} (R2={r2_ols:.3f}, beta={beta_ols:+.5f}), G_HF={ghf_qeff:.3f}x, CV8_flat={cv_flat*100:.1f}%",
            {"max_ovb_clip": max_clip, "ne_ratio": ne_ratio, "Q_eff_ols": q_ols, "beta_ols": beta_ols,
             "r2_ols": r2_ols, "G_HF_Qeff_Sym20": ghf_qeff, "cv8_flat_Sym20": cv_flat},
        )

        sm_raw = float(v65["suite_Qnom"]["methods"]["RAW_R0"]["Smile_Frac_mean"])
        sm_sb2 = float(v65["suite_Qnom"]["methods"]["SoftDSA_Bent_v2_UQWSym20"]["Smile_Frac"][2])  # m=1
        sh_p = v65["split_half_indep_Qnom"]["paired"]
        c_sym = float(sh_p["SoftDSA_Bent_v2_UQWSym20"]["coh_hf"][0])  # m=0.6
        c_w20 = float(sh_p["SoftDSA_Bent_v2_W1b20"]["coh_hf"][0])
        c_w1  = float(sh_p["SoftDSA_Bent_v2_W1b"]["coh_hf"][0])
        c_iq  = float(sh_p["SoftDSA_Bent_v2_IQ70"]["coh_hf"][0])
        c_r0  = float(sh_p["SoftDSA_Bent_v2_R0_Eq"]["coh_hf"][0]) if isinstance(sh_p["SoftDSA_Bent_v2_R0_Eq"]["coh_hf"], list) else float(sh_p["SoftDSA_Bent_v2_R0_Eq"]["coh_hf"])
        g3_pass = (
            sm_sb2 < 0.50 * sm_raw
            and sm_sb2 <= 0.15
            and c_sym >= c_w20 - FLOAT_TOL
            and c_sym > c_w1 + FLOAT_TOL
            and c_sym > c_iq + FLOAT_TOL
        )
        add_gate(
            "P3_G3_Volve5065_Smile_And_IndepSplitHalf",
            g3_pass,
            f"Smile RAW={sm_raw*100:.2f}% -> sb2={sm_sb2*100:.2f}% | Paired HF m=0.6 (Q120): Sym20={c_sym:.4f} vs W1b20={c_w20:.4f}, W1b={c_w1:.4f}, IQ70={c_iq:.4f} (R0_Eq={c_r0:.4f})",
            {"smile_raw": sm_raw, "smile_sb2_m1": sm_sb2, "hf_m06_Sym20": c_sym, "hf_m06_W1b20": c_w20,
             "hf_m06_W1b": c_w1, "hf_m06_IQ70": c_iq, "hf_R0_Eq": c_r0},
        )
    else:
        add_gate("P3_G2_Volve5065_ZeroClip_And_BlindQ", False, "Missing p3_volve5065_fulldepth.json", {})
        add_gate("P3_G3_Volve5065_Smile_And_IndepSplitHalf", False, "Missing p3_volve5065_fulldepth.json", {})

    # P3_G4: Brand-new blind 3rd Volve well F-11A audit (dline=5081 4-25 & 4-45 + dline=5065)
    f11 = load_json("p3_volve5081_f11a_blind.json")
    if f11 and v65:
        q45 = f11["volve5081_4_45hz"]["Qeff"]
        n_sym = float(q45["SoftDSA_Bent_v2_UQWSym20"]["near_30_mean"])
        n_w1  = float(q45["SoftDSA_Bent_v2_W1b"]["near_30_mean"])
        n_w20 = float(q45["SoftDSA_Bent_v2_W1b20"]["near_30_mean"])
        n_r0  = float(q45["SoftDSA_Bent_v2_R0_Eq"]["near_30_mean"])
        f_sym = float(q45["SoftDSA_Bent_v2_UQWSym20"]["full_30_mean"])
        delta_w1 = n_sym - n_w1
        g4_pass = (math.isfinite(n_sym) and math.isfinite(f_sym) and (delta_w1 >= -0.02))
        add_gate(
            "P3_G4_Volve_Blind_F11A_NonDegradation",
            g4_pass,
            f"F-11A near5081 (4-45Hz Qeff, 30m): Sym20={n_sym:.4f} vs W1b={n_w1:.4f} (d={delta_w1:+.4f}, >=-0.02), W1b20={n_w20:.4f}, R0_Eq={n_r0:.4f} | full={f_sym:.4f}",
            {"v45_qeff_near30_Sym20": n_sym, "v45_qeff_near30_W1b": n_w1, "v45_qeff_near30_W1b20": n_w20,
             "v45_qeff_near30_R0_Eq": n_r0, "v45_qeff_full30_Sym20": f_sym, "delta_Sym20_minus_W1b": delta_w1},
        )
    else:
        add_gate("P3_G4_Volve_Blind_F11A_NonDegradation", False, "Missing F-11A or volve5065 JSON", {})

    # P3_G5 & P3_G6: Mobil AVO Viking Graben Line 12 Window A (Well 4) & Window B (Well 5)
    vg_jsons = {}
    for gid, tag, label in [
        ("P3_G5_VikingW4_TowedStreamer_BlindQ_And_HF", "viking_w4", "Well 4 (CDP 808)"),
        ("P3_G6_VikingW5_TowedStreamer_BlindQ_And_HF", "viking_w5", "Well 5 (CDP 1572)"),
    ]:
        vj = load_json(f"p3_{tag}_fulldepth.json")
        vg_jsons[tag] = vj
        if not vj:
            add_gate(gid, False, f"Missing p3_{tag}_fulldepth.json", {})
            continue
        gm = vj["geom_meta"]
        max_clip = max(float(gm[g]["ovb_clip_frac"]) for g in gm)
        ppw = float(vj["ppw_water_fmax"])
        sm_raw = float(vj["suite_Qnom"]["methods"]["RAW_R0"]["Smile_Frac_mean"])
        sm_sb2 = float(vj["suite_Qnom"]["methods"]["SoftDSA_Bent_v2_UQWSym20"]["Smile_Frac"][2])
        qe = vj["blind_q_eff_full"]
        q_ols = float(qe["Q_eff_ols"])
        beta_ols = float(qe["beta_ols"])
        r2_ols = float(qe["r2_ols"])
        ghf_qnom = float(vj["suite_Qnom"]["G_HF"]["SoftDSA_Bent_v2_UQWSym20"])
        sh_p = vj["split_half_indep_Qnom"]["paired"]
        c_sym = float(sh_p["SoftDSA_Bent_v2_UQWSym20"]["coh_hf"][0])
        c_w20 = float(sh_p["SoftDSA_Bent_v2_W1b20"]["coh_hf"][0])
        c_w1  = float(sh_p["SoftDSA_Bent_v2_W1b"]["coh_hf"][0])
        c_iq  = float(sh_p["SoftDSA_Bent_v2_IQ70"]["coh_hf"][0])
        c_r0_raw = sh_p["SoftDSA_Bent_v2_R0_Eq"]["coh_hf"]
        c_r0 = float(c_r0_raw[0] if isinstance(c_r0_raw, list) else c_r0_raw)
        ok = (
            ppw >= 5.25
            and max_clip <= 1e-4 + FLOAT_TOL
            and sm_sb2 < sm_raw
            and beta_ols < 0.0
            and ghf_qnom >= 1.20
            and c_sym >= c_w20 - FLOAT_TOL
            and c_sym > c_w1 + FLOAT_TOL
            and c_sym > c_iq + FLOAT_TOL
        )
        add_gate(
            gid,
            ok,
            f"{label}: PPW={ppw:.3f}, clip={max_clip:.5f}, Smile {sm_raw*100:.1f}%->{sm_sb2*100:.1f}%, "
            f"Q_ols={q_ols:.1f} (beta={beta_ols:+.5f}, R2={r2_ols:.3f}), G_HF(Q100)={ghf_qnom:.3f}x | "
            f"Paired HF m=0.6: Sym20={c_sym:.4f} vs W1b20={c_w20:.4f}, W1b={c_w1:.4f}, IQ70={c_iq:.4f} (R0_Eq={c_r0:.4f})",
            {"ppw": ppw, "max_ovb_clip": max_clip, "smile_raw": sm_raw, "smile_sb2_m1": sm_sb2,
             "Q_eff_ols": q_ols, "beta_ols": beta_ols, "r2_ols": r2_ols, "G_HF_Qnom_Sym20": ghf_qnom,
             "hf_m06_Sym20": c_sym, "hf_m06_W1b20": c_w20, "hf_m06_W1b": c_w1, "hf_m06_IQ70": c_iq, "hf_R0_Eq": c_r0},
        )

    # P3_G7: Honest orthogonal field check SoftDSA_Bent_v2 vs SoftDSA_Str_Cone18 & SoftDSA_Str (all 3 NEW lines)
    lines_map = [("volve5065", v65), ("viking_w4", vg_jsons.get("viking_w4")), ("viking_w5", vg_jsons.get("viking_w5"))]
    if all(x[1] is not None for x in lines_map):
        hf_noninf = 0
        sm_noninf = 0
        per_line = {}
        for tag, js in lines_map:
            shp = js["split_half_indep_Qnom"]["paired"]
            c_sb2  = float(shp["SoftDSA_Bent_v2_UQWSym20"]["coh_hf"][0])
            c_sc18 = float(shp["SoftDSA_Str_Cone18_UQWSym20"]["coh_hf"][0])
            c_sstr = float(shp["SoftDSA_Str_UQWSym20"]["coh_hf"][0])
            c_str  = float(shp["DSA_Str_UQWSym20"]["coh_hf"][0])
            ms = js["suite_Qnom"]["methods"]
            s_sb2  = float(ms["SoftDSA_Bent_v2_UQWSym20"]["Smile_Frac"][2])
            s_sc18 = float(ms["SoftDSA_Str_Cone18_UQWSym20"]["Smile_Frac"][2])
            s_sstr = float(ms["SoftDSA_Str_UQWSym20"]["Smile_Frac"][2])
            winner_hf = max([("sb2", c_sb2), ("sc18", c_sc18), ("sstr", c_sstr), ("str", c_str)], key=lambda x: x[1])[0]
            if c_sb2 >= c_sc18 - 0.01:
                hf_noninf += 1
            if s_sb2 <= s_sc18 + 0.02:
                sm_noninf += 1
            per_line[tag] = {
                "hf_m06_sb2": c_sb2, "hf_m06_sc18": c_sc18, "hf_m06_sstr": c_sstr, "hf_m06_str": c_str,
                "delta_sb2_minus_sc18": c_sb2 - c_sc18, "delta_sb2_minus_sstr": c_sb2 - c_sstr,
                "winner_hf_m06": winner_hf,
                "smile_m1_sb2": s_sb2, "smile_m1_sc18": s_sc18, "smile_m1_sstr": s_sstr,
            }
        g7_pass = (hf_noninf >= 2 and sm_noninf >= 2)
        add_gate(
            "P3_G7_Orthogonal_Cone18_vs_BentV2_FieldCheck",
            g7_pass,
            f"sb2 non-inferior to sc18: HF={hf_noninf}/3 (>=-0.01), Smile={sm_noninf}/3 (<=+0.02) | winners="
            + ",".join(f"{t}:{per_line[t]['winner_hf_m06']}" for t, _ in lines_map),
            {"hf_noninf_count": hf_noninf, "smile_noninf_count": sm_noninf, "per_line": per_line},
        )
    else:
        add_gate("P3_G7_Orthogonal_Cone18_vs_BentV2_FieldCheck", False, "Missing one or more field line JSONs", {})

    n_pass = sum(1 for g in gates if g["status"] == "PASS")
    n_fail = len(gates) - n_pass
    verdict = {
        "experiment": "uq_rtm_p3_field_20261209",
        "overall": "ALL_PASS" if n_fail == 0 else f"PARTIAL_{n_pass}_OF_{len(gates)}_PASS",
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_total": len(gates),
        "failed_gates": [g["gate_id"] for g in gates if g["status"] == "FAIL"],
        "passed_gates": [g["gate_id"] for g in gates if g["status"] == "PASS"],
        "gates": gates,
    }
    out_fn = os.path.join(RES, "p3_field_verdict.json")
    with open(out_fn, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)
    print(f"=== P3 VERDICT: {n_pass}/{len(gates)} PASS ({n_fail} FAIL) ===")
    for g in gates:
        print(f"  [{g['status']}] {g['gate_id']}: {g['summary']}")
    print(f"Saved {out_fn}")


if __name__ == "__main__":
    main()
