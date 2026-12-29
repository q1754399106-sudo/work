"""Independent v2 Reverse Integrity Auditor (Iron Law #6, Zero-Optimism Enforcement).

Independently recomputes V0-V6 directly from raw JSONs, verifies PRE_RUN_HASHES.json,
verifies zero omitted rows/columns, enforces V3 Stop-Loss disclosure if V3 FAILS,
and exits 0 ONLY when n_errors == 0.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"


def _read_text_auto(p: Path) -> str:
    raw = p.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def check_hashes(errors: List[str]) -> None:
    hp = ROOT / "PRE_RUN_HASHES.json"
    if not hp.exists():
        errors.append("Missing PRE_RUN_HASHES.json")
        return
    frozen = json.loads(hp.read_text(encoding="utf-8"))
    for rel, exp in frozen.items():
        p = ROOT / rel
        if not p.exists():
            errors.append(f"Missing frozen file: {rel}")
            continue
        act = hashlib.sha256(p.read_bytes()).hexdigest()
        if act != exp:
            errors.append(f"Frozen hash mismatch: {rel} expected {exp[:12]} got {act[:12]}")


def evaluate_v2_gates(e1: dict, e2: dict, e3: dict, e4: dict, v0_ok: bool) -> Dict:
    gates: Dict[str, Dict] = {}
    gates["V0"] = {"pass": bool(v0_ok), "detail": "8/8 v2 integrity & wiring unit tests"}

    # V1: E1 noisy 15 dB auto-calibrated PCDL_1D_US beats ACS on >=4/5 Q and beats ACI_1D_Tw_Unsup at Q=25
    qs = (400, 200, 100, 50, 25)
    acs_wins = sum(1 for q in qs if e1["noisy_15db"][f"Q={q}"]["PCDL_1D_US"]["snr"] > e1["noisy_15db"][f"Q={q}"]["ACS"]["snr"])
    aci_wins = sum(1 for q in qs if e1["noisy_15db"][f"Q={q}"]["PCDL_1D_US"]["snr"] > e1["noisy_15db"][f"Q={q}"]["ACI_1D_Tw_Unsup"]["snr"])
    q25_row = e1["noisy_15db"]["Q=25"]
    q25_ok = q25_row["PCDL_1D_US"]["snr"] > q25_row["ACI_1D_Tw_Unsup"]["snr"]
    gates["V1"] = {
        "pass": bool((acs_wins >= 4) and q25_ok),
        "detail": f"wins_vs_ACS={acs_wins}/5, wins_vs_ACI_Tw={aci_wins}/5, Q25: PCDL({q25_row['PCDL_1D_US']['snr']:.2f})>ACI_Tw({q25_row['ACI_1D_Tw_Unsup']['snr']:.2f})={q25_ok}",
    }

    # Pick primary 2D US model from {PCDL_2D_DipWarpNet_US, PCDL_2D_StructNet_v2_US} by 15+5 dB mean blind SNR
    m15 = e2["e2a_15db"]["methods"]
    m05 = e2["e2b_5db"]["methods"]
    cands = ("PCDL_2D_DipWarpNet_US", "PCDL_2D_StructNet_v2_US")
    primary = max(cands, key=lambda c: 0.5 * (m15[c]["snr_blind"] + m05[c]["snr_blind"]))

    # V2: True isolated lateral gain over strictly-1D matched control + NO fault regression at 15 dB or 5 dB
    d15_b = m15[primary]["snr_blind"] - m15["PCDL_1D_MatchedResBiGRU_US"]["snr_blind"]
    d05_b = m05[primary]["snr_blind"] - m05["PCDL_1D_MatchedResBiGRU_US"]["snr_blind"]
    d15_f = m15[primary]["snr_fault"] - m15["PCDL_1D_MatchedResBiGRU_US"]["snr_fault"]
    d05_f = m05[primary]["snr_fault"] - m05["PCDL_1D_MatchedResBiGRU_US"]["snr_fault"]
    v2_pass = (d15_b > 0.0) and (d05_b > 0.0) and (d15_f >= 0.0) and (d05_f >= 0.0)
    gates["V2"] = {
        "pass": bool(v2_pass),
        "primary": primary,
        "detail": f"primary={primary}, vs Matched1D: d15_blind={d15_b:+.2f}, d05_blind={d05_b:+.2f}, d15_fault={d15_f:+.2f}, d05_fault={d05_f:+.2f}",
    }

    # V3 (DECISIVE GO / STOP-LOSS GATE): Beats ALL 3 fair unsupervised T-weighted classical baselines
    # on blind AND deep at BOTH 15 dB and 5 dB, AND deep OOB ratio <= 3.0x ACI_1D_Tw_Unsup
    tw_baselines = ("ACI_1D_Tw_Unsup", "ACI_2D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup")
    best_cl_15_b = max(m15[b]["snr_blind"] for b in tw_baselines)
    best_cl_15_d = max(m15[b]["snr_deep"] for b in tw_baselines)
    best_cl_05_b = max(m05[b]["snr_blind"] for b in tw_baselines)
    best_cl_05_d = max(m05[b]["snr_deep"] for b in tw_baselines)
    oob15_x = m15[primary]["deep_oob_ratio"] / max(m15["ACI_1D_Tw_Unsup"]["deep_oob_ratio"], 1e-12)
    oob05_x = m05[primary]["deep_oob_ratio"] / max(m05["ACI_1D_Tw_Unsup"]["deep_oob_ratio"], 1e-12)
    v3_checks = [
        m15[primary]["snr_blind"] > best_cl_15_b,
        m15[primary]["snr_deep"] > best_cl_15_d,
        m05[primary]["snr_blind"] > best_cl_05_b,
        m05[primary]["snr_deep"] > best_cl_05_d,
        oob15_x <= 3.0,
        oob05_x <= 3.0,
    ]
    gates["V3"] = {
        "pass": bool(all(v3_checks)),
        "stop_loss_triggered": not bool(all(v3_checks)),
        "detail": (
            f"15dB blind:{m15[primary]['snr_blind']:.2f}>{best_cl_15_b:.2f}({v3_checks[0]}), "
            f"deep:{m15[primary]['snr_deep']:.2f}>{best_cl_15_d:.2f}({v3_checks[1]}), "
            f"5dB blind:{m05[primary]['snr_blind']:.2f}>{best_cl_05_b:.2f}({v3_checks[2]}), "
            f"deep:{m05[primary]['snr_deep']:.2f}>{best_cl_05_d:.2f}({v3_checks[3]}), "
            f"OOB_x vs ACI1D_Tw: 15dB={oob15_x:.2f}x({v3_checks[4]}), 5dB={oob05_x:.2f}x({v3_checks[5]})"
        ),
    }

    # V4: DipWarpNet_US beats IsoSmooth_v2_US on fault core >= +0.30 dB and > 1 pooled std at BOTH 15 & 5 dB
    f15_diff = m15["PCDL_2D_DipWarpNet_US"]["snr_fault"] - m15["PCDL_2D_IsoSmooth_v2_US"]["snr_fault"]
    f15_sd = (m15["PCDL_2D_DipWarpNet_US"]["snr_fault_std"] ** 2 + m15["PCDL_2D_IsoSmooth_v2_US"]["snr_fault_std"] ** 2) ** 0.5
    f05_diff = m05["PCDL_2D_DipWarpNet_US"]["snr_fault"] - m05["PCDL_2D_IsoSmooth_v2_US"]["snr_fault"]
    f05_sd = (m05["PCDL_2D_DipWarpNet_US"]["snr_fault_std"] ** 2 + m05["PCDL_2D_IsoSmooth_v2_US"]["snr_fault_std"] ** 2) ** 0.5
    v4_pass = (f15_diff >= 0.30) and (f15_diff > f15_sd) and (f05_diff >= 0.30) and (f05_diff > f05_sd)
    gates["V4"] = {
        "pass": bool(v4_pass),
        "detail": f"DipWarp-Iso fault: 15dB={f15_diff:+.2f}dB (pool_sd={f15_sd:.2f}), 5dB={f05_diff:+.2f}dB (pool_sd={f05_sd:.2f})",
    }

    # V5: (a) E3b Q=40 UQ ablation >= +1.0 dB over single-Q DipWarp; (b) E3c ExactVarQ primary beats both T-weighted classical VarQ
    q40 = e3["e3b_q_error"]["Q=40"]
    q50 = e3["e3b_q_error"]["Q=50"]
    uq_gain_q40 = q40["PCDL_2D_DipWarpNet_UQ_US"]["snr_blind"] - q40["PCDL_2D_DipWarpNet_US"]["snr_blind"]
    uq_cost_q50 = q50["PCDL_2D_DipWarpNet_UQ_US"]["snr_blind"] - q50["PCDL_2D_DipWarpNet_US"]["snr_blind"]
    vq = e3["e3c_var_q"]
    vq_key = f"{primary}_ExactVarQ"
    vq_cl_max = max(vq["ACI_1D_Tw_ExactVarQ"]["snr_blind"], vq["ACI_2D_Dip_Tw_ExactVarQ"]["snr_blind"])
    v5b = vq[vq_key]["snr_blind"] > vq_cl_max
    gates["V5"] = {
        "pass": bool((uq_gain_q40 >= 1.0) and v5b),
        "detail": f"Q=40 UQ_gain={uq_gain_q40:+.2f}dB (Q=50 cost={uq_cost_q50:+.2f}dB); VarQ {vq_key}({vq[vq_key]['snr_blind']:.2f})>max_Tw_cl({vq_cl_max:.2f})={v5b}",
    }

    # V6: Volve zero-leakage strict band-safe gate
    mf = e4["methods"]
    pf, uf = mf[primary], mf["Uncomp"]
    c1 = pf["deep_spec_centroid_hz"] > uf["deep_spec_centroid_hz"]
    c2 = pf["oob_growth_vs_obs"] < 2.0
    c3 = (abs(pf["well_lag_ms"]) <= 4.0) and (pf["well_L0"] >= uf["well_L0"] - 0.02)
    gates["V6"] = {
        "pass": bool(c1 and c2 and c3),
        "detail": (
            f"fc_d:{pf['deep_spec_centroid_hz']:.2f}>{uf['deep_spec_centroid_hz']:.2f}({c1}), "
            f"oob_x:{pf['oob_growth_vs_obs']:.2f}<2.0({c2}), "
            f"lag={pf['well_lag_ms']:+.0f}ms & L0={pf['well_L0']:+.4f}>={uf['well_L0']-0.02:+.4f}({c3})"
        ),
    }

    return {"primary_2d_us": primary, "gates": gates}


def main() -> int:
    errors: List[str] = []
    check_hashes(errors)

    paths = {"e1": RES / "e1_v2.json", "e2": RES / "e2_v2.json", "e3": RES / "e3_v2.json", "e4": RES / "e4_v2.json"}
    data = {}
    for k, p in paths.items():
        if not p.exists():
            errors.append(f"Missing raw JSON: {p}")
        else:
            data[k] = json.loads(p.read_text(encoding="utf-8"))

    log_p = ROOT / "logs" / "unit_tests.log"
    v0_txt = _read_text_auto(log_p).lower() if log_p.exists() else ""
    v0_ok = log_p.exists() and ("failed" not in v0_txt) and ("8 passed" in v0_txt)
    if not v0_ok:
        errors.append("V0 unit tests missing or did not pass 8/8")

    for fn in ("fig1_v2_e1.png", "fig2_v2_e2_fair_comparison.png", "fig3_v2_e3_qerr_uq_varq.png", "fig4_v2_e4_volve.png"):
        fp = FIG / fn
        if not fp.exists() or fp.stat().st_size < 5000:
            errors.append(f"Missing or tiny figure: {fn}")

    if len(data) == 4:
        # Active operator & gradient checks
        for reg in ("e2a_15db", "e2b_5db"):
            for mname, m in data["e2"][reg]["methods"].items():
                if mname != "Uncomp" and m.get("rms_delta_vs_obs", 0.0) <= 1e-5:
                    errors.append(f"Dormant operator: {reg}/{mname}")
                if m.get("category") in ("pcdl_us", "pcdl_ss"):
                    gns = m.get("grad_norms", [])
                    if not gns or max(gns) <= 0.0:
                        errors.append(f"Zero gradient norms: {reg}/{mname}")

        verdicts = evaluate_v2_gates(data["e1"], data["e2"], data["e3"], data["e4"], v0_ok)
        (RES / "v2_gate_verdicts_audited.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")

        rep = ROOT / "RESULTS_ZH.md"
        if not rep.exists():
            errors.append("Missing RESULTS_ZH.md")
        else:
            txt = rep.read_text(encoding="utf-8")
            for mname in data["e2"]["e2a_15db"]["methods"].keys():
                if mname not in txt:
                    errors.append(f"Omitted E2 method: {mname}")
            for mname in data["e4"]["methods"].keys():
                if mname not in txt:
                    errors.append(f"Omitted E4 method: {mname}")
            for gk, gv in verdicts["gates"].items():
                tag = "PASS" if gv["pass"] else "FAIL"
                if not re.search(rf"\|\s*\*\*{gk}\*\*\s*\|[^|\n]*\|\s*\*\*{tag}\*\*", txt):
                    errors.append(f"Gate {gk} expected {tag} not matched in RESULTS_ZH.md")
            if txt.count("反超主推 / 恶化项核查") < 6:
                errors.append("Too few mandatory check lines (<6)")
            if any(not gv["pass"] for gv in verdicts["gates"].values()):
                if "部分门控未通过" not in txt.splitlines()[0] and "触发止损" not in txt.splitlines()[0]:
                    errors.append("Title must flag failed gates / stop-loss when any gate fails")
            if verdicts["gates"]["V3"]["stop_loss_triggered"]:
                if "止损" not in txt and "窄边界" not in txt:
                    errors.append("V3 failed -> report must explicitly state Stop-Loss / Narrow-Boundary verdict")

    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    summary = {"n_errors": len(errors), "errors": errors, "status": "PASS" if not errors else "FAIL"}
    (log_dir / "integrity_audit.log").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
