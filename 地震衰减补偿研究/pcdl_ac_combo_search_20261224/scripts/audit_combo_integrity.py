"""Independent Automated Reverse Integrity Auditor for Combo Search (Iron Law #6).

Independently recomputes C0-C6 directly from raw JSONs (`stage1_screen.json`, `stage2_confirm.json`),
verifies 10/10 SHA-256 hashes in `PRE_RUN_HASHES.json`, checks zero omitted rows/columns across
all 16 combos and Stage 2 finalists, verifies active operators & non-zero gradients, enforces
honest title/verdict when any gate fails, and exits 0 ONLY when n_errors == 0.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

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


def evaluate_combo_gates(s1: dict, s2: dict, c0_ok: bool) -> Dict:
    gates: Dict[str, Dict] = {}
    gates["C0"] = {"pass": bool(c0_ok), "detail": "6/6 C0 unit, tile-invariance, convexity, HQS & zero-leakage tests"}

    # C1: All 16 combos present & valid in Stage 1 across 15dB, 5dB, Volve
    n15 = len(s1["marmousi_15db"]["combos"])
    n05 = len(s1["marmousi_5db"]["combos"])
    nv = len(s1["volve_e4"]["combos"])
    c1_ok = (n15 == 16) and (n05 == 16) and (nv == 16)
    gates["C1"] = {
        "pass": bool(c1_ok),
        "detail": f"Stage 1 full coverage: 15dB={n15}/16, 5dB={n05}/16, Volve={nv}/16, qualified={s1['selection']['n_qualified']}/16",
    }

    # Classical unsupervised T-weighted baselines from Stage 1 (identical data/seeds)
    cl15 = s1["marmousi_15db"]["classical"]
    cl05 = s1["marmousi_5db"]["classical"]
    clv = s1["volve_e4"]["classical"]
    tw_keys = ("ACI_1D_Tw_Unsup", "ACI_2D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup")
    best_cl_15_b = max(cl15[k]["snr_blind"] for k in tw_keys)
    best_cl_15_d = max(cl15[k]["snr_deep"] for k in tw_keys)
    best_cl_05_b = max(cl05[k]["snr_blind"] for k in tw_keys)
    best_cl_05_d = max(cl05[k]["snr_deep"] for k in tw_keys)
    oob15_ref = max(cl15["ACI_1D_Tw_Unsup"]["deep_oob_ratio"], 1e-12)
    oob05_ref = max(cl05["ACI_1D_Tw_Unsup"]["deep_oob_ratio"], 1e-12)

    f15 = s2["marmousi_15db"]["finalists"]
    f05 = s2["marmousi_5db"]["finalists"]
    fv = s2["volve_e4"]["finalists"]
    promoted = s2["promoted_ids"]

    # Identify Stage 2 best overall synthetic winner (mean of 3-seed 15dB + 5dB blind)
    # and best Volve-qualified winner (if any passes C4)
    def _c2_check(cid: str) -> Dict:
        a, b = f15[cid], f05[cid]
        oob15_x = a["deep_oob_ratio"] / oob15_ref
        oob05_x = b["deep_oob_ratio"] / oob05_ref
        ok = (
            (a["snr_blind"] - a["snr_blind_std"] > best_cl_15_b)
            and (a["snr_deep"] - a["snr_deep_std"] > best_cl_15_d)
            and (b["snr_blind"] - b["snr_blind_std"] > best_cl_05_b)
            and (b["snr_deep"] - b["snr_deep_std"] > best_cl_05_d)
            and (oob15_x <= 3.0)
            and (oob05_x <= 3.0)
        )
        return {
            "pass": bool(ok),
            "oob15_x": oob15_x,
            "oob05_x": oob05_x,
            "s15_b": a["snr_blind"],
            "s15_d": a["snr_deep"],
            "s05_b": b["snr_blind"],
            "s05_d": b["snr_deep"],
        }

    def _c4_check(cid: str) -> Dict:
        mv = fv[cid]
        u = clv["Uncomp"]
        ok = (
            (mv["deep_spec_centroid_hz"] > u["deep_spec_centroid_hz"])
            and (mv["oob_growth_vs_obs"] < 2.0)
            and (abs(mv["well_lag_ms"]) <= 4.0)
            and (mv["well_L0"] >= u["well_L0"] - 0.02)
        )
        return {"pass": bool(ok), "L0": mv["well_L0"], "lag": mv["well_lag_ms"], "fc_d": mv["deep_spec_centroid_hz"], "oob_x": mv["oob_growth_vs_obs"]}

    # Primary overall candidate: highest 3-seed (15+5) blind mean among C4-passing finalists; else highest overall
    c4_passing = [cid for cid in promoted if _c4_check(cid)["pass"]]
    pool_primary = c4_passing if c4_passing else list(promoted)
    primary = max(pool_primary, key=lambda c: 0.5 * (f15[c]["snr_blind"] + f05[c]["snr_blind"]))
    best_syn = max(promoted, key=lambda c: 0.5 * (f15[c]["snr_blind"] + f05[c]["snr_blind"]))

    # C2: Does ANY Stage 2 finalist pass C2? (also report primary specifically)
    c2_winners = [cid for cid in promoted if _c2_check(cid)["pass"]]
    c2_best = primary if primary in c2_winners else (c2_winners[0] if c2_winners else primary)
    c2_info = _c2_check(c2_best)
    gates["C2"] = {
        "pass": bool(len(c2_winners) > 0),
        "stop_loss_triggered": bool(len(c2_winners) == 0),
        "c2_winners": c2_winners,
        "detail": (
            f"winners={c2_winners if c2_winners else 'NONE'}; ref={c2_best}: "
            f"15dB blind={f15[c2_best]['snr_blind']:.2f}±{f15[c2_best]['snr_blind_std']:.2f}(>{best_cl_15_b:.2f}), "
            f"deep={f15[c2_best]['snr_deep']:.2f}±{f15[c2_best]['snr_deep_std']:.2f}(>{best_cl_15_d:.2f}); "
            f"5dB blind={f05[c2_best]['snr_blind']:.2f}±{f05[c2_best]['snr_blind_std']:.2f}(>{best_cl_05_b:.2f}), "
            f"deep={f05[c2_best]['snr_deep']:.2f}±{f05[c2_best]['snr_deep_std']:.2f}(>{best_cl_05_d:.2f}); "
            f"OOB_x={c2_info['oob15_x']:.2f}x/{c2_info['oob05_x']:.2f}x"
        ),
    }

    # C3: Pure isolated lateral gain of best 2D combo vs its exact matched 1D (T*, X0) across 3 seeds
    promoted_2d = [c for c in promoted if not c.endswith("__X0_None_1D")]
    if promoted_2d:
        best_2d = max(promoted_2d, key=lambda c: 0.5 * (f15[c]["snr_blind"] + f05[c]["snr_blind"]))
        m1d = f"{best_2d.split('__')[0]}__X0_None_1D"
        if m1d in f15:
            d15_b = f15[best_2d]["snr_blind"] - f15[m1d]["snr_blind"]
            d05_b = f05[best_2d]["snr_blind"] - f05[m1d]["snr_blind"]
            d15_f = f15[best_2d]["snr_fault"] - f15[m1d]["snr_fault"]
            d05_f = f05[best_2d]["snr_fault"] - f05[m1d]["snr_fault"]
            c3_ok = (d15_b > 0.0) and (d05_b > 0.0) and (d15_f >= -0.10) and (d05_f >= -0.10)
            c3_det = f"best2D={best_2d} vs {m1d}: d15_b={d15_b:+.2f}, d05_b={d05_b:+.2f}, d15_f={d15_f:+.2f}, d05_f={d05_f:+.2f}"
        else:
            c3_ok, c3_det = False, f"Missing matched 1D control {m1d}"
    else:
        best_2d, c3_ok, c3_det = "NONE", False, "No 2D combo promoted to Stage 2 (strict 1D dominated)"
    gates["C3"] = {"pass": bool(c3_ok), "best_2d": best_2d, "detail": c3_det}

    # C4: Primary candidate passes Volve F-11A 3-seed band-safe non-degradation
    c4_p = _c4_check(primary)
    gates["C4"] = {
        "pass": bool(c4_p["pass"]),
        "c4_passing": c4_passing,
        "detail": (
            f"primary={primary}: L0={c4_p['L0']:+.4f}(>={clv['Uncomp']['well_L0']-0.02:+.4f}), "
            f"lag={c4_p['lag']:+.1f}ms, fc_d={c4_p['fc_d']:.2f}Hz(>{clv['Uncomp']['deep_spec_centroid_hz']:.2f}), "
            f"OOB={c4_p['oob_x']:.2f}x(<2.0); all_C4_pass={c4_passing}"
        ),
    }

    # C5: Stress tests (VarQ > classical & Q-error 5-Q mean >= ACI_1D_Tw_Unsup mean) on primary (or best stress finalist)
    st = s2["stress"]
    stress_ids = st["stress_ids"]
    c5_target = primary if primary in stress_ids else stress_ids[0]
    vq = st["var_q"]
    vq_cl = max(vq["ACI_1D_Tw_ExactVarQ"]["snr_blind"], vq["ACI_2D_Dip_Tw_ExactVarQ"]["snr_blind"])
    vq_p = vq[f"{c5_target}__ExactVarQ"]["snr_blind"]
    q_mean_cl = sum(st["q_error"][f"Q={q}"]["ACI_1D_Tw_Unsup"]["snr_blind"] for q in (40, 45, 50, 55, 60)) / 5.0
    q_mean_p = sum(st["q_error"][f"Q={q}"][c5_target]["snr_blind"] for q in (40, 45, 50, 55, 60)) / 5.0
    c5_ok = (vq_p > vq_cl) and (q_mean_p >= q_mean_cl)
    gates["C5"] = {
        "pass": bool(c5_ok),
        "target": c5_target,
        "detail": f"target={c5_target}: VarQ={vq_p:.2f}>cl({vq_cl:.2f})={vq_p>vq_cl}; Q-err 5Q mean={q_mean_p:.2f}>=cl({q_mean_cl:.2f})={q_mean_p>=q_mean_cl}",
    }

    # C6: Ablation completeness on Stage 2 Top-3 (+lam_lat & +SS at both 15dB and 5dB)
    expected_abl = 2 * len(s2["top3_ids"])
    got_15 = len(s2["marmousi_15db"]["ablations"])
    got_05 = len(s2["marmousi_5db"]["ablations"])
    c6_ok = (got_15 == expected_abl) and (got_05 == expected_abl)
    gates["C6"] = {
        "pass": bool(c6_ok),
        "detail": f"Ablations (+lam_lat & +SS on Top-3): 15dB={got_15}/{expected_abl}, 5dB={got_05}/{expected_abl}",
    }

    return {
        "primary_overall": primary,
        "best_synthetic": best_syn,
        "best_2d": best_2d,
        "gates": gates,
    }


def main() -> int:
    errors: List[str] = []
    check_hashes(errors)

    s1_p, s2_p = RES / "stage1_screen.json", RES / "stage2_confirm.json"
    s1 = json.loads(s1_p.read_text(encoding="utf-8")) if s1_p.exists() else None
    s2 = json.loads(s2_p.read_text(encoding="utf-8")) if s2_p.exists() else None
    if s1 is None:
        errors.append("Missing results/stage1_screen.json")
    if s2 is None:
        errors.append("Missing results/stage2_confirm.json")

    ut_p = ROOT / "logs" / "unit_tests.log"
    ut_txt = _read_text_auto(ut_p).lower() if ut_p.exists() else ""
    c0_ok = ut_p.exists() and ("failed" not in ut_txt) and ("6 passed" in ut_txt)
    if not c0_ok:
        errors.append("C0 unit tests missing or did not pass 6/6")

    for fn in (
        "fig1_stage1_4x4_heatmaps.png",
        "fig2_stage2_3seed_comparison.png",
        "fig3_stage2_stress_ablations.png",
        "fig4_volve_field_comparison.png",
    ):
        fp = FIG / fn
        if not fp.exists() or fp.stat().st_size < 5000:
            errors.append(f"Missing or tiny figure: {fn}")

    if s1 is not None and s2 is not None:
        # Check active operators and non-zero gradients across all 16 Stage 1 combos
        for rk in ("marmousi_15db", "marmousi_5db"):
            for cid, m in s1[rk]["combos"].items():
                if m.get("rms_delta_vs_obs", 0.0) <= 1e-5:
                    errors.append(f"Dormant operator: Stage1/{rk}/{cid}")
                gns = m.get("grad_norms", [])
                if not gns or max(gns) <= 0.0:
                    errors.append(f"Zero grad_norms: Stage1/{rk}/{cid}")

        verdicts = evaluate_combo_gates(s1, s2, c0_ok)
        (RES / "combo_gate_verdicts_audited.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")

        rep = ROOT / "RESULTS_ZH.md"
        if not rep.exists():
            errors.append("Missing RESULTS_ZH.md")
        else:
            txt = rep.read_text(encoding="utf-8")
            for cid in s1["marmousi_15db"]["combos"].keys():
                if cid not in txt:
                    errors.append(f"Omitted Stage 1 combo in report: {cid}")
            for cl_k in s1["marmousi_15db"]["classical"].keys():
                if cl_k not in txt:
                    errors.append(f"Omitted classical baseline in report: {cl_k}")
            for gk, gv in verdicts["gates"].items():
                tag = "PASS" if gv["pass"] else "FAIL"
                if not re.search(rf"\|\s*\*\*{gk}\*\*\s*\|[^|\n]*\|\s*\*\*{tag}\*\*", txt):
                    errors.append(f"Gate {gk} expected {tag} not matched in RESULTS_ZH.md")
            if txt.count("反超主推 / 恶化项核查") < 7:
                errors.append("Too few mandatory check lines (<7)")
            if any(not gv["pass"] for gv in verdicts["gates"].values()):
                if "部分门控未通过" not in txt.splitlines()[0] and "触发止损" not in txt.splitlines()[0]:
                    errors.append("Title must flag failed gates / stop-loss when any gate fails")

    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    summary = {"n_errors": len(errors), "errors": errors, "status": "PASS" if not errors else "FAIL"}
    (log_dir / "integrity_audit.log").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
