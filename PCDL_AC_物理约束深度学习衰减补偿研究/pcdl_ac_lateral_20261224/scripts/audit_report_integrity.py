"""Independent reverse integrity auditor (Iron Law #6).

Reads ONLY raw JSON files, PRE_RUN_HASHES.json, unit test log, figures, and RESULTS_ZH.md.
Exits with code 0 ONLY when ALL integrity checks pass with zero errors.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"


def check_hashes(errors: List[str]) -> None:
    hpath = ROOT / "PRE_RUN_HASHES.json"
    if not hpath.exists():
        errors.append("Missing PRE_RUN_HASHES.json")
        return
    frozen = json.loads(hpath.read_text(encoding="utf-8"))
    for rel, expected in frozen.items():
        p = ROOT / rel
        if not p.exists():
            errors.append(f"Frozen file missing: {rel}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"Hash mismatch for frozen file {rel}: expected {expected[:12]}, got {actual[:12]}")


def evaluate_gates_from_raw(e1: dict, e2: dict, e3: dict, e4: dict, g0_ok: bool) -> dict:
    """Recompute exact pre-registered gate verdicts G0-G6 strictly from raw JSONs."""
    # G0: Unit & wiring tests
    gates = {"G0": {"pass": bool(g0_ok), "detail": "pytest unit & wiring suite"}}

    # G1: 1D sparse reproduction
    qs = [400, 200, 100, 50, 25]
    noisy_wins = 0
    for q in qs:
        row = e1["noisy_15db"][f"Q={q}"]
        if row["PCDL_1D_US"]["snr"] > row["ACS"]["snr"] and row["PCDL_1D_US"]["snr"] > row["ACI"]["snr"]:
            noisy_wins += 1
    q25_n = e1["noisy_15db"]["Q=25"]
    q25_margin = q25_n["PCDL_1D_US"]["snr"] - max(q25_n["ACS"]["snr"], q25_n["ACI"]["snr"])
    q25_nf_beats_acs = e1["noise_free"]["Q=25"]["PCDL_1D_US"]["snr"] > e1["noise_free"]["Q=25"]["ACS"]["snr"]
    g1_pass = (noisy_wins >= 4) and (q25_margin >= 2.0) and q25_nf_beats_acs
    gates["G1"] = {
        "pass": bool(g1_pass),
        "detail": f"noisy_wins={noisy_wins}/5, Q25_margin={q25_margin:+.2f}dB, nf_Q25>ACS={q25_nf_beats_acs}",
    }

    # G2: Marmousi 1D reproduction
    m15 = e2["e2a_15db"]["methods"]
    g2_a = m15["PCDL_1D_US"]["snr_blind"] > m15["ACI"]["snr_blind"]
    g2_b = m15["PCDL_1D_US"]["snr_blind"] > m15["DL_AC"]["snr_blind"]
    g2_c = m15["PCDL_1D_SS"]["snr_blind"] > m15["PCDL_1D_US"]["snr_blind"]
    gates["G2"] = {
        "pass": bool(g2_a and g2_b and g2_c),
        "detail": (
            f"1D_US({m15['PCDL_1D_US']['snr_blind']:.2f})>ACI({m15['ACI']['snr_blind']:.2f})={g2_a}, "
            f">DL_AC({m15['DL_AC']['snr_blind']:.2f})={g2_b}, "
            f"1D_SS({m15['PCDL_1D_SS']['snr_blind']:.2f})>1D_US={g2_c}"
        ),
    }

    # Pick primary lateral US candidate from {PCDL_2D_PatchLSTM_US, PCDL_2D_StructNet_US} by E2a+E2b average blind SNR
    m05 = e2["e2b_5db"]["methods"]
    cands = ["PCDL_2D_StructNet_US", "PCDL_2D_PatchLSTM_US"]
    primary = max(cands, key=lambda c: 0.5 * (m15[c]["snr_blind"] + m05[c]["snr_blind"]))

    # G3: Lateral US gain on Marmousi 15 dB (>= +1.0 dB) and 5 dB (>= +2.0 dB), deep & fault positive
    d15_blind = m15[primary]["snr_blind"] - m15["PCDL_1D_US"]["snr_blind"]
    d05_blind = m05[primary]["snr_blind"] - m05["PCDL_1D_US"]["snr_blind"]
    d15_deep = m15[primary]["snr_deep"] - m15["PCDL_1D_US"]["snr_deep"]
    d05_deep = m05[primary]["snr_deep"] - m05["PCDL_1D_US"]["snr_deep"]
    d15_fault = m15[primary]["snr_fault"] - m15["PCDL_1D_US"]["snr_fault"]
    d05_fault = m05[primary]["snr_fault"] - m05["PCDL_1D_US"]["snr_fault"]
    g3_pass = (
        (d15_blind >= 1.0)
        and (d05_blind >= 2.0)
        and (d15_deep > 0.0)
        and (d05_deep > 0.0)
        and (d15_fault > 0.0)
        and (d05_fault > 0.0)
    )
    gates["G3"] = {
        "pass": bool(g3_pass),
        "primary": primary,
        "detail": (
            f"primary={primary}, d15_blind={d15_blind:+.2f}dB, d05_blind={d05_blind:+.2f}dB, "
            f"d15_deep={d15_deep:+.2f}, d05_deep={d05_deep:+.2f}, "
            f"d15_fault={d15_fault:+.2f}, d05_fault={d05_fault:+.2f}"
        ),
    }

    # G4: Beats fair classical 2D baseline ACI_2D on both 15 dB and 5 dB (blind full + deep)
    g4_checks = [
        m15[primary]["snr_blind"] > m15["ACI_2D"]["snr_blind"],
        m15[primary]["snr_deep"] > m15["ACI_2D"]["snr_deep"],
        m05[primary]["snr_blind"] > m05["ACI_2D"]["snr_blind"],
        m05[primary]["snr_deep"] > m05["ACI_2D"]["snr_deep"],
    ]
    gates["G4"] = {
        "pass": bool(all(g4_checks)),
        "detail": (
            f"15dB blind:{m15[primary]['snr_blind']:.2f}>{m15['ACI_2D']['snr_blind']:.2f}, "
            f"deep:{m15[primary]['snr_deep']:.2f}>{m15['ACI_2D']['snr_deep']:.2f}; "
            f"5dB blind:{m05[primary]['snr_blind']:.2f}>{m05['ACI_2D']['snr_blind']:.2f}, "
            f"deep:{m05[primary]['snr_deep']:.2f}>{m05['ACI_2D']['snr_deep']:.2f}"
        ),
    }

    # G5: (a) Fault/dip StructNet >= IsoSmooth on E2a or E2b (strict: check both, report exact)
    #     (b) Q-error ±20% & varQ primary beats PCDL_1D_US and ACI
    f15_diff = m15["PCDL_2D_StructNet_US"]["snr_fault"] - m15["PCDL_2D_IsoSmooth_US"]["snr_fault"]
    f05_diff = m05["PCDL_2D_StructNet_US"]["snr_fault"] - m05["PCDL_2D_IsoSmooth_US"]["snr_fault"]
    g5a = (f15_diff >= 0.0) and (f05_diff >= 0.0)
    q40 = e3["e3b_q_error"]["Q=40"]
    q60 = e3["e3b_q_error"]["Q=60"]
    g5b_q40 = q40[primary]["snr_blind"] > max(q40["PCDL_1D_US"]["snr_blind"], q40["ACI"]["snr_blind"])
    g5b_q60 = q60[primary]["snr_blind"] > max(q60["PCDL_1D_US"]["snr_blind"], q60["ACI"]["snr_blind"])
    vq = e3["e3c_var_q"]
    vq_key = f"{primary}_ExactVarQ"
    g5b_vq = vq[vq_key]["snr_blind"] > max(vq["PCDL_1D_US_ExactVarQ"]["snr_blind"], vq["ACI_ExactVarQ"]["snr_blind"])
    gates["G5"] = {
        "pass": bool(g5a and g5b_q40 and g5b_q60 and g5b_vq),
        "detail": (
            f"fault Struct-Iso: 15dB={f15_diff:+.2f}, 5dB={f05_diff:+.2f}; "
            f"Q40_ok={g5b_q40}, Q60_ok={g5b_q60}, VarQ_ok={g5b_vq}"
        ),
    }

    # G6: Volve real field zero-leakage gate
    mf = e4["methods"]
    pf = mf[primary]
    uf = mf["Uncomp"]
    g6_fc = pf["deep_spec_centroid_hz"] > uf["deep_spec_centroid_hz"]
    g6_oob = pf["oob_growth_vs_obs"] < 3.0
    g6_coh = pf["lat_coh_deep"] >= mf["PCDL_1D_US"]["lat_coh_deep"]
    g6_l0 = pf["well_L0"] >= (uf["well_L0"] - 0.05)
    gates["G6"] = {
        "pass": bool(g6_fc and g6_oob and g6_coh and g6_l0),
        "detail": (
            f"fc_deep:{pf['deep_spec_centroid_hz']:.2f}>{uf['deep_spec_centroid_hz']:.2f}={g6_fc}, "
            f"oob_x:{pf['oob_growth_vs_obs']:.2f}<3.0={g6_oob}, "
            f"coh:{pf['lat_coh_deep']:.3f}>={mf['PCDL_1D_US']['lat_coh_deep']:.3f}={g6_coh}, "
            f"L0:{pf['well_L0']:+.4f}>={uf['well_L0']-0.05:+.4f}={g6_l0}"
        ),
    }
    return {"primary_lateral_us": primary, "gates": gates}


def main() -> int:
    errors: List[str] = []
    check_hashes(errors)

    # Check raw JSONs exist
    json_files = {
        "e1": RES / "e1_sparse_1d.json",
        "e2": RES / "e2_marmousi_lateral.json",
        "e3": RES / "e3_stress_ablations.json",
        "e4": RES / "e4_volve_field.json",
    }
    data = {}
    for k, p in json_files.items():
        if not p.exists():
            errors.append(f"Missing raw JSON: {p}")
        else:
            data[k] = json.loads(p.read_text(encoding="utf-8"))

    # Check G0 pytest log (PowerShell Tee-Object may emit UTF-16 LE BOM)
    g0_log = ROOT / "logs" / "unit_tests.log"
    if g0_log.exists():
        raw_b = g0_log.read_bytes()
        g0_txt = (raw_b.decode("utf-16", errors="ignore") if raw_b.startswith((b"\xff\xfe", b"\xfe\xff")) else raw_b.decode("utf-8", errors="ignore")).lower()
    else:
        g0_txt = ""
    g0_ok = g0_log.exists() and ("failed" not in g0_txt) and ("passed" in g0_txt)
    if not g0_ok:
        errors.append("Unit test log missing or failed (G0)")

    # Check figures exist and non-empty
    expected_figs = [
        "fig1_e1_sparse_1d.png",
        "fig2_e2_marmousi_15db_sections.png",
        "fig2b_e2_marmousi_5db_sections.png",
        "fig3_e2_ablation_and_spectra.png",
        "fig4_e3_stress_tests.png",
        "fig5_e4_volve_field.png",
    ]
    for fn in expected_figs:
        fp = FIG / fn
        if not fp.exists() or fp.stat().st_size < 5000:
            errors.append(f"Figure missing or tiny: {fn}")

    if len(data) == 4:
        # Wiring & active operator checks (Iron Law #2)
        for reg in ("e2a_15db", "e2b_5db"):
            for mname, m in data["e2"][reg]["methods"].items():
                if mname != "Uncomp":
                    if m.get("rms_delta_vs_obs", 0.0) <= 1e-5:
                        errors.append(f"Dormant operator detected: {reg}/{mname} rms_delta_vs_obs={m.get('rms_delta_vs_obs')}")
                if m.get("category") in ("pcdl_us", "pcdl_ss"):
                    gns = m.get("grad_norms", [])
                    if not gns or max(gns) <= 0.0:
                        errors.append(f"Zero/missing gradient norm in {reg}/{mname}")

        # Recompute gate verdicts independently
        verdicts = evaluate_gates_from_raw(data["e1"], data["e2"], data["e3"], data["e4"], g0_ok)
        (RES / "gate_verdicts_audited.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")

        # Audit RESULTS_ZH.md content
        rep_path = ROOT / "RESULTS_ZH.md"
        if not rep_path.exists():
            errors.append("Missing RESULTS_ZH.md")
        else:
            txt = rep_path.read_text(encoding="utf-8")
            # 1. All E2 methods present in report (zero omitted rows)
            for mname in data["e2"]["e2a_15db"]["methods"].keys():
                if mname not in txt:
                    errors.append(f"Omitted E2 method in RESULTS_ZH.md: {mname}")
            # 2. All E4 methods present in report
            for mname in data["e4"]["methods"].keys():
                if mname not in txt:
                    errors.append(f"Omitted E4 method in RESULTS_ZH.md: {mname}")
            # 3. Every gate G0..G6 verdict present and matches recomputed status
            for gk, gv in verdicts["gates"].items():
                expected_tag = "PASS" if gv["pass"] else "FAIL"
                pat = rf"\|\s*\*\*{gk}\*\*\s*\|[^|\n]*\|\s*\*\*{expected_tag}\*\*"
                if not re.search(pat, txt):
                    errors.append(f"Gate {gk} expected verdict {expected_tag} not verified in RESULTS_ZH.md")
            # 4. Mandatory check lines under tables (Iron Law #1)
            n_checks = txt.count("反超主推 / 恶化项核查")
            if n_checks < 6:
                errors.append(f"Too few '反超主推 / 恶化项核查' lines in RESULTS_ZH.md: {n_checks} < 6")
            # 5. If any gate failed, ensure FAIL appears before PASS in Section 0
            any_fail = any(not gv["pass"] for gv in verdicts["gates"].values())
            if any_fail:
                sec0 = txt.split("## 1.")[0]
                if "未通过门控" not in sec0 and "FAIL" not in sec0:
                    errors.append("Failed gate exists but not highlighted in Section 0")
                if "存在待修复缺陷" not in txt.splitlines()[0] and "部分门控未通过" not in txt.splitlines()[0]:
                    errors.append("Report title must flag failed gates when any gate FAILS")

    # Write audit log
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    audit_summary = {
        "n_errors": len(errors),
        "errors": errors,
        "status": "PASS" if len(errors) == 0 else "FAIL",
    }
    (log_dir / "integrity_audit.log").write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit_summary, indent=2, ensure_ascii=False))
    return 0 if len(errors) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
