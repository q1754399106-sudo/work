#!/usr/bin/env python3
"""
Pre-Registered Mechanical Judge for UQ-RTM P4 Onshore Land 2D Real-Data Validation
(uq_rtm_p4_land_20261209). Pure stdlib Python 3.10.

FROZEN BEFORE EXECUTION (see PRE_RUN_HASHES.txt).
NEVER modify thresholds post-hoc! All floating-point comparisons use explicit FLOAT_TOL = 1e-12
(zero literal == 0.0 float checks).
"""
import hashlib
import json
import math
import os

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


def calibrated_smile_ok(sm_raw: float, sm_sb2: float):
    ratio_lim = 0.50 if sm_raw >= 0.10 else 0.85
    ok = (sm_sb2 < sm_raw - FLOAT_TOL) and (sm_sb2 <= 0.15 + FLOAT_TOL) and (sm_sb2 < ratio_lim * sm_raw + FLOAT_TOL)
    return ok, ratio_lim


def first_val(x):
    return float(x[0]) if isinstance(x, list) else float(x)


def main():
    gates = []

    def add_gate(gid: str, passed: bool, summary: str, details: dict):
        gates.append({
            "gate_id": gid,
            "status": "PASS" if bool(passed) else "FAIL",
            "summary": summary,
            "details": details,
        })

    # P4_G0: Pre-run hashes across P4, P3, P2, P1 + selftests + GDR SHA-256 + disjointness
    st_m = load_json("p4_selftests.json")
    prep = load_json("p4_data_prep_manifest.json")
    h4_ok, h4_det = check_hashes(os.path.join(ROOT, "PRE_RUN_HASHES.txt"))
    h3_ok, h3_det = check_hashes(r"c:\Users\qq175\Downloads\研究\uq_rtm_p3_field_20261209\PRE_RUN_HASHES.txt")
    h2_ok, h2_det = check_hashes(r"c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\PRE_RUN_HASHES.txt")
    h1_ok, h1_det = check_hashes(r"c:\Users\qq175\Downloads\研究\uq_rtm_p1_geophysics_20261202\PRE_RUN_HASHES.txt")
    st_ok = bool(st_m and st_m.get("all_pass") is True and st_m.get("n_failed", 1) == 0)
    sha_ok = bool(prep and prep.get("all_sha256_exact") is True)
    disj = (prep or {}).get("disjointness", {})
    gap_m = float(disj.get("min_euclidean_station_gap_m", -1.0))
    sh_shots = int(disj.get("shared_shots", -1))
    sh_recs = int(disj.get("shared_receivers", -1))
    disj_ok = (gap_m >= 4000.0 - FLOAT_TOL) and (sh_shots == 0) and (sh_recs == 0)
    g0_ok = h4_ok and h3_ok and h2_ok and h1_ok and st_ok and sha_ok and disj_ok
    add_gate(
        "P4_G0_Integrity_Hashes_SHA_And_Disjointness",
        g0_ok,
        f"P4={h4_ok}({h4_det.get('checked',0)}), P3={h3_ok}({h3_det.get('checked',0)}), "
        f"P2={h2_ok}({h2_det.get('checked',0)}), P1={h1_ok}({h1_det.get('checked',0)}), "
        f"selftests={st_ok}, gdr_sha={sha_ok}, gap={gap_m:.1f}m, shared=({sh_shots},{sh_recs})",
        {
            "p4_hashes": h4_det, "p3_hashes": h3_det, "p2_hashes": h2_det, "p1_hashes": h1_det,
            "selftests_ok": st_ok, "gdr_sha_ok": sha_ok, "disjointness": disj,
        },
    )

    # P4_G1: Regional Well 58-32 rock-physics & beta_c reference (explicit non-intersection!)
    w58 = load_json("p4_well58_32_ref.json")
    if w58:
        nv = int(w58.get("n_valid_dtco", 0))
        iv = w58["intervals_beta_c"]["full_log_655_2307m"]
        b12 = float(iv["12_33.5Hz"]["beta_c"])
        b45 = float(iv["6_45Hz"]["beta_c"])
        gc = w58["granitoid_contact_vp5000"]
        vc = float(gc["vp_cover_655_960_med_m_s"])
        vg = float(gc["vp_granite_1050_2307_med_m_s"])
        no_int = (w58.get("intersects_2d_lines") is False)
        lo = w58.get("lateral_offset_to_2d_lines", {})
        off_ok = (float(lo.get("utah_l301_min_m", 0.0)) > 2400.0) and (float(lo.get("utah_l302_min_m", 0.0)) > 2400.0)
        g1_ok = (nv >= 10000) and math.isfinite(b12) and math.isfinite(b45) and (vg > vc + 1000.0) and no_int and off_ok
        add_gate(
            "P4_G1_Well58_32_Regional_RockPhysics",
            g1_ok,
            f"valid_DTCO={nv}, Vp={vc:.0f}->{vg:.0f}m/s (top={gc['md_m']:.1f}m MD), "
            f"beta_c(12-33.5/6-45)=({b12:+.4f}/{b45:+.4f}), intersects={w58.get('intersects_2d_lines')}, "
            f"dist=({lo.get('utah_l301_min_m',0):.0f}m, {lo.get('utah_l302_min_m',0):.0f}m)",
            {"n_valid_dtco": nv, "vp_cover": vc, "vp_granite": vg, "beta_12_33p5": b12, "beta_6_45": b45, "lateral_offset": lo},
        )
    else:
        add_gate("P4_G1_Well58_32_Regional_RockPhysics", False, "Missing p4_well58_32_ref.json", {})

    # P4_G2..P4_G5: Utah FORGE Line 301 & Line 302
    jmap = {}
    specs = [
        ("utah_l301", "P4_G2_UtahL301_ZeroClip_PPW_And_BlindQ", "P4_G3_UtahL301_Smile_And_IndepSplitHalf", 5.0, True),
        ("utah_l302", "P4_G4_UtahL302_ZeroClip_PPW_And_BlindQ", "P4_G5_UtahL302_Smile_And_IndepSplitHalf", 5.5, False),
    ]
    for tag, gid_q, gid_s, ppw_min_req, req_cv_qeff in specs:
        dj = load_json(f"p4_{tag}_fulldepth.json")
        jmap[tag] = dj
        if not dj:
            add_gate(gid_q, False, f"Missing p4_{tag}_fulldepth.json", {})
            add_gate(gid_s, False, f"Missing p4_{tag}_fulldepth.json", {})
            continue
        gm = dj["geom_meta"]
        ppw = float(dj["ppw_min_raw_fmax"])
        ppw_sm = float(dj["ppw_min_vmig_fmax"])
        max_clip = max(float(gm[g]["ovb_clip_frac"]) for g in gm)
        ne_ratio = float(gm["sb2"]["n_eff"]) / max(float(gm["str"]["n_eff"]), FLOAT_TOL)
        mom_nom = float(dj["moment_3_vs_2_rel_l2"]["Qnom_sb2_UQWSym20_max"])
        mom_eff = float(dj["moment_3_vs_2_rel_l2"]["Qeff_sb2_UQWSym20_max"])
        qe = dj["blind_q_eff_full"]
        q_ols = float(qe["Q_eff_ols"])
        q_hub = float(qe["Q_eff_huber"])
        beta_ols = float(qe["beta_ols"])
        r2_ols = float(qe["r2_ols"])
        ghf_qnom = float(dj["suite_Qnom"]["G_HF"]["SoftDSA_Bent_v2_UQWSym20"])
        ghf_qeff = float(dj["suite_Qeff_ols"]["G_HF"]["SoftDSA_Bent_v2_UQWSym20"])
        cv_flat = float(dj["spatial_8block_cv"]["cv_flatten_frac_UQWSym20"])

        sub_q = {
            "ppw_raw_ok": ppw >= ppw_min_req - FLOAT_TOL,
            "zero_clip_ok": max_clip <= 1e-4 + FLOAT_TOL,
            "neff_ratio_ok": ne_ratio >= 1.0 - FLOAT_TOL,
            "mom3v2_ok": max(mom_nom, mom_eff) < 0.05,
            "beta_neg_ok": beta_ols < -FLOAT_TOL,
            "q_in_bounds_ok": (15.0 - FLOAT_TOL <= q_ols <= 600.0 + FLOAT_TOL),
        }
        if req_cv_qeff:
            sub_q["ghf_qeff_ok"] = ghf_qeff >= 1.05 - FLOAT_TOL
            sub_q["cv8_flat_ok"] = cv_flat >= 0.30 - FLOAT_TOL
        else:
            sub_q["ghf_qnom_ok"] = ghf_qnom >= 1.05 - FLOAT_TOL

        add_gate(
            gid_q,
            all(sub_q.values()),
            f"PPW={ppw:.3f}(vmig {ppw_sm:.3f},>={ppw_min_req}), max_clip={max_clip:.6f}, neff_sb2/str={ne_ratio:.4f}, "
            f"mom3v2={max(mom_nom,mom_eff):.2e}, Q_ols={q_ols:.1f}/Hub={q_hub:.1f} (beta={beta_ols:+.5f}, R2={r2_ols:.3f}), "
            f"G_HF(Q100={ghf_qnom:.3f}x, Qeff={ghf_qeff:.3f}x), CV8_flat={cv_flat*100:.1f}%",
            {
                "ppw_raw": ppw, "ppw_vmig": ppw_sm, "max_ovb_clip": max_clip, "ne_ratio": ne_ratio,
                "mom3v2_max": max(mom_nom, mom_eff), "Q_eff_ols": q_ols, "Q_eff_huber": q_hub,
                "beta_ols": beta_ols, "r2_ols": r2_ols, "G_HF_Qnom": ghf_qnom, "G_HF_Qeff": ghf_qeff,
                "cv8_flat": cv_flat, "subchecks": sub_q,
            },
        )

        sm_raw = float(dj["suite_Qnom"]["methods"]["RAW_R0"]["Smile_Frac_mean"])
        sm_sb2 = float(dj["suite_Qnom"]["methods"]["SoftDSA_Bent_v2_UQWSym20"]["Smile_Frac"][2])  # m=1.0
        sm_ok, r_lim = calibrated_smile_ok(sm_raw, sm_sb2)
        sh_p = dj["split_half_indep_Qnom"]["paired"]
        c_sym = first_val(sh_p["SoftDSA_Bent_v2_UQWSym20"]["coh_hf"])  # m=0.6
        c_w20 = first_val(sh_p["SoftDSA_Bent_v2_W1b20"]["coh_hf"])
        c_w1  = first_val(sh_p["SoftDSA_Bent_v2_W1b"]["coh_hf"])
        c_iq  = first_val(sh_p["SoftDSA_Bent_v2_IQ70"]["coh_hf"])
        c_r0  = first_val(sh_p["SoftDSA_Bent_v2_R0_Eq"]["coh_hf"])
        sh_s = dj["split_half_shared_Qnom"]["paired"]
        cs_sym = first_val(sh_s["SoftDSA_Bent_v2_UQWSym20"]["coh_hf"])
        cs_iq  = first_val(sh_s["SoftDSA_Bent_v2_IQ70"]["coh_hf"])

        sub_s = {
            "smile_ok": sm_ok,
            "sym_ge_w1b20": c_sym >= c_w20 - FLOAT_TOL,
            "sym_gt_w1b": c_sym > c_w1 + FLOAT_TOL,
            "sym_gt_iq70": c_sym > c_iq + FLOAT_TOL,
        }
        add_gate(
            gid_s,
            all(sub_s.values()),
            f"Smile {sm_raw*100:.2f}%->{sm_sb2*100:.2f}% (ratio={sm_sb2/max(sm_raw,FLOAT_TOL):.3f}, lim<{r_lim:.2f}, ok={sm_ok}) | "
            f"Indep paired HF m=0.6(Q100): Sym20={c_sym:.4f} vs W1b20={c_w20:.4f}, W1b={c_w1:.4f}, IQ70={c_iq:.4f} (R0_Eq={c_r0:.4f}) | "
            f"Shared: Sym20={cs_sym:.4f} vs IQ70={cs_iq:.4f}",
            {
                "smile_raw": sm_raw, "smile_sb2_m1": sm_sb2, "smile_ratio_lim": r_lim,
                "indep_hf_m06_Sym20": c_sym, "indep_hf_m06_W1b20": c_w20, "indep_hf_m06_W1b": c_w1,
                "indep_hf_m06_IQ70": c_iq, "indep_hf_R0_Eq": c_r0,
                "shared_hf_m06_Sym20": cs_sym, "shared_hf_m06_IQ70": cs_iq, "subchecks": sub_s,
            },
        )

    # P4_G6: Orthogonal geometry comparison (sb2 non-inferior to sc18 on 2/2 lines) + full winner log
    if jmap.get("utah_l301") and jmap.get("utah_l302"):
        g_rows = {}
        ok_all = True
        g_map = [("str", "DSA_Str"), ("sstr", "SoftDSA_Str"), ("sc18", "SoftDSA_Str_Cone18"), ("sb2", "SoftDSA_Bent_v2")]
        for tag in ("utah_l301", "utah_l302"):
            dj = jmap[tag]
            sh_p = dj["split_half_indep_Qnom"]["paired"]
            hf_by = {g: first_val(sh_p[f"{p}_UQWSym20"]["coh_hf"]) for g, p in g_map}
            sm_by = {g: float(dj["suite_Qnom"]["methods"][f"{p}_UQWSym20"]["Smile_Frac"][2]) for g, p in g_map}
            sm_by["b2"] = float(dj["suite_Qnom"]["methods"]["DSA_Bent_v2_UQWSym20"]["Smile_Frac"][2])
            d_hf = hf_by["sb2"] - hf_by["sc18"]
            d_sm = sm_by["sb2"] - sm_by["sc18"]
            line_ok = (d_hf >= -0.02 - FLOAT_TOL) and (d_sm <= 0.02 + FLOAT_TOL)
            if not line_ok:
                ok_all = False
            hf_win = max(hf_by.items(), key=lambda kv: kv[1])[0]
            sm_win = min(sm_by.items(), key=lambda kv: kv[1])[0]
            g_rows[tag] = {
                "hf_m06_indep": hf_by, "smile_m1": sm_by,
                "delta_sb2_minus_sc18_hf": d_hf, "delta_sb2_minus_sc18_smile": d_sm,
                "hf_winner": hf_win, "smile_winner": sm_win, "non_inferior": line_ok,
            }
        w_str = ", ".join(f"{t}:hf_win={g_rows[t]['hf_winner']}/sm_win={g_rows[t]['smile_winner']}" for t in ("utah_l301", "utah_l302"))
        add_gate(
            "P4_G6_Onshore_GeomAblation_And_NoDeg",
            ok_all,
            f"sb2 vs sc18 non-inferior (tol -0.02/+0.02): {ok_all} | {w_str}",
            g_rows,
        )
    else:
        add_gate("P4_G6_Onshore_GeomAblation_And_NoDeg", False, "Missing one or both line JSONs", {})

    n_pass = sum(1 for g in gates if g["status"] == "PASS")
    n_fail = len(gates) - n_pass
    verdict = {
        "suite": "uq_rtm_p4_land_20261209",
        "float_tol": FLOAT_TOL,
        "n_gates": len(gates),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "overall": "ALL_PASS" if n_fail == 0 else f"PARTIAL_{n_pass}_OF_{len(gates)}_WITH_{n_fail}_FAIL",
        "failed_gate_ids": [g["gate_id"] for g in gates if g["status"] == "FAIL"],
        "gates": gates,
    }
    out_p = os.path.join(RES, "p4_land_verdict.json")
    tmp_p = out_p + ".tmp"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
    os.replace(tmp_p, out_p)

    print(f"=== P4 VERDICT: {n_pass}/{len(gates)} PASS, {n_fail} FAIL ===")
    for g in gates:
        print(f"  [{g['status']}] {g['gate_id']}: {g['summary']}")


if __name__ == "__main__":
    main()
