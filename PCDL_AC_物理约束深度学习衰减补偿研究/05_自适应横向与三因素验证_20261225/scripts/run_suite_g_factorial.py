"""Round 5 Supplement Entry Point: 2x2x2 Factorial Matrix (M0-M7) from supplement_runs.csv (Batches G0-G3).

Features:
- Strict verified reuse of main-plan F0/F2/F3/F4 runs via `source_run_id`: validates input_sha256,
  config_hash, and prediction `.npz` existence before reusing; re-runs cleanly on any mismatch.
- Supports `--run-parity` to independently recompute M0 and M1 on one G0 condition and verify
  |Delta snr_blind| <= 0.01 dB and |Delta snr_fault| <= 0.01 dB against F0 B1/A1.
- Enforces full 8-arm completeness (`M0-M7`) per `pair_id` before computing 2x2x2 main effects,
  2-way/3-way interactions, and G0 screening verdicts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from datasets import VOLVE_10_WELLS, load_round5_config, load_volve_10well_curtains
from models import precompute_hqs_context
from run_suite_f_lateral import (
    PREDS_DIR,
    RESULTS_DIR,
    RUNS_DIR,
    build_input_bundle,
    canonical_config_hash,
    ensure_classical_baselines,
    evaluate_prediction_for_bundle,
    execute_single_run,
    make_run_config_fingerprint,
    save_json_atomic,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device

SUPP_RUNS_DIR = RESULTS_DIR / "supp_runs"
SUPP_PREDS_DIR = RESULTS_DIR / "supp_preds"
for _d in (SUPP_RUNS_DIR, SUPP_PREDS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALL_ARMS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7")


def load_supplement_csv(csv_path: Optional[Path] = None) -> List[Dict[str, str]]:
    p = csv_path or (ROOT / "supplement_runs.csv")
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _row_to_f_compat_row(srow: Dict[str, str]) -> Tuple[Dict[str, str], bool, bool]:
    adaptive = int(srow["adaptive"]) == 1
    multiband = int(srow["multiband"]) == 1
    stage_update = int(srow["stage_update"]) == 1
    compat = {
        "run_id": srow["run_id"],
        "batch": srow["batch"],
        "section": srow["section"],
        "q": srow["q"],
        "snr_db": srow["snr_db"],
        "throw_ms": srow["throw_ms"],
        "seed": srow["seed"],
        "arm": srow["arm"],
        "x_key": srow["x_key"],
        "loss": "adaptive" if adaptive else "v4",
        "alpha": srow["alpha"],
        "max_epochs": srow["max_epochs"],
    }
    return compat, multiband, stage_update


def _try_reuse_source_run(
    srow: Dict[str, str],
    compat_row: Dict[str, str],
    multiband: bool,
    stage_update: bool,
    bundle: Dict[str, object],
    cfg: Dict[str, object],
) -> Optional[Dict[str, object]]:
    src_id = str(srow.get("source_run_id", "")).strip()
    if not src_id or multiband or stage_update:
        return None
    src_json = RUNS_DIR / f"{src_id}.json"
    src_npz = PREDS_DIR / f"{src_id}.npz"
    if not src_json.exists() or not src_npz.exists():
        return None

    src_rec = json.loads(src_json.read_text(encoding="utf-8"))
    if src_rec.get("status") != "ok":
        return None
    expected_fp = make_run_config_fingerprint(compat_row, bundle, cfg, multiband=False, stage_update=False)
    expected_hash = canonical_config_hash(expected_fp)
    if src_rec.get("config_hash") != expected_hash or src_rec.get("input_sha256") != bundle["input_sha256"]:
        return None

    # Verified exact match! Load prediction & ensure multiband_errors are populated
    npz = np.load(src_npz)
    pred = np.asarray(npz["pred"], dtype=np.float64)
    pred_ep50 = np.asarray(npz["pred_ep50"], dtype=np.float64)
    ev_best = src_rec["metrics"]
    ev_ep50 = src_rec["metrics_ep50"]
    if bundle["kind"] in ("marmousi", "step") and "multiband_errors" not in ev_best:
        ev_best = evaluate_prediction_for_bundle(pred, bundle, cfg)
        ev_ep50 = evaluate_prediction_for_bundle(pred_ep50, bundle, cfg)

    reused_rec: Dict[str, object] = {
        "status": "ok",
        "reused_from": src_id,
        "run_id": srow["run_id"],
        "pair_id": srow["pair_id"],
        "row": dict(srow),
        "input_key": bundle["input_key"],
        "input_sha256": bundle["input_sha256"],
        "config_hash": expected_hash,
        "pred_sha256": src_rec["pred_sha256"],
        "f_max_hz": float(bundle["f_max_hz"]),
        "metrics": ev_best,
        "metrics_ep50": ev_ep50,
        "diagnostics": src_rec["diagnostics"],
    }
    save_json_atomic(SUPP_RUNS_DIR / f"{srow['run_id']}.json", reused_rec)
    return reused_rec


def compute_factorial_decomposition(pair_values: List[Dict[str, float]]) -> Dict[str, float]:
    """Compute exact 2x2x2 main effects, 2-way interactions, and 3-way interaction averaged across pairs."""
    keys = ALL_ARMS
    means = {a: float(np.mean([pv[a] for pv in pair_values])) for a in keys}
    y0, y1, y2, y3, y4, y5, y6, y7 = [means[a] for a in keys]

    # Single-factor vs M0
    s_A = y1 - y0
    s_B = y2 - y0
    s_C = y3 - y0

    # Marginal average main effects across all 4 states of the other 2 switches
    d_A = 0.25 * ((y1 - y0) + (y4 - y2) + (y5 - y3) + (y7 - y6))
    d_B = 0.25 * ((y2 - y0) + (y4 - y1) + (y6 - y3) + (y7 - y5))
    d_C = 0.25 * ((y3 - y0) + (y5 - y1) + (y6 - y2) + (y7 - y4))

    # Conditional 2-way interactions
    int_AB_C0 = y4 - y1 - y2 + y0
    int_AB_C1 = y7 - y5 - y6 + y3
    int_AC_B0 = y5 - y1 - y3 + y0
    int_AC_B1 = y7 - y4 - y6 + y2
    int_BC_A0 = y6 - y2 - y3 + y0
    int_BC_A1 = y7 - y4 - y5 + y1

    # 3-way interaction
    int_ABC = int_AB_C1 - int_AB_C0

    return {
        "arm_means": means,
        "single_vs_M0": {"A_M1": s_A, "B_M2": s_B, "C_M3": s_C},
        "marginal_main_effects": {"Delta_A": d_A, "Delta_B": d_B, "Delta_C": d_C},
        "interactions": {
            "AB_given_C0": int_AB_C0,
            "AB_given_C1": int_AB_C1,
            "AB_avg": 0.5 * (int_AB_C0 + int_AB_C1),
            "AC_given_B0": int_AC_B0,
            "AC_given_B1": int_AC_B1,
            "AC_avg": 0.5 * (int_AC_B0 + int_AC_B1),
            "BC_given_A0": int_BC_A0,
            "BC_given_A1": int_BC_A1,
            "BC_avg": 0.5 * (int_BC_A0 + int_BC_A1),
            "ABC_3way": int_ABC,
        },
        "M7_minus_pairs": {"M7_minus_M4": y7 - y4, "M7_minus_M5": y7 - y5, "M7_minus_M6": y7 - y6},
    }


def run_batch(batch_name: str, run_parity: bool = False) -> Dict[str, object]:
    cfg = load_round5_config()
    dev = get_device()
    rows = [r for r in load_supplement_csv() if r["batch"] == batch_name]
    if not rows:
        raise ValueError(f"No rows found for batch={batch_name} in supplement_runs.csv")

    # Group by pair_id and enforce exact M0..M7 completeness
    by_pair: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)
    for pid, prows in by_pair.items():
        arms_present = {x["arm"] for x in prows}
        assert arms_present == set(ALL_ARMS), f"Incomplete pair {pid}: missing {set(ALL_ARMS) - arms_present}"

    print(f"[Suite G/{batch_name}] {len(by_pair)} paired conditions x 8 arms = {len(rows)} total entries on {dev}", flush=True)
    t_batch0 = time.perf_counter()

    volve_cache = None
    if batch_name == "G3":
        volve_cache = load_volve_10well_curtains(
            wells=VOLVE_10_WELLS, f_max_cap_hz=float(cfg["volve_band"]["fmax_cap_hz"]), config=cfg  # type: ignore[index]
        )

    completed_runs: Dict[str, Dict[str, object]] = {}
    parity_checks: Dict[str, Dict[str, object]] = {}
    reused_count = 0
    trained_count = 0

    for p_idx, (pid, prows) in enumerate(by_pair.items(), start=1):
        r0 = prows[0]
        bundle = build_input_bundle(r0["section"], r0["q"], r0["snr_db"], r0["throw_ms"], int(r0["seed"]), cfg, volve_cache=volve_cache)
        ensure_classical_baselines(bundle, cfg)

        D_obs = np.asarray(bundle["D_obs"], dtype=np.float64)
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        Tw = np.asarray(bundle["T_weight"], dtype=np.float64)
        L_Q = np.asarray(bundle["L_Q"], dtype=np.float64)
        mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        for srow in prows:
            compat_row, multiband, stage_update = _row_to_f_compat_row(srow)
            reused = _try_reuse_source_run(srow, compat_row, multiband, stage_update, bundle, cfg)
            if reused is not None:
                rec = reused
                reused_count += 1
                tag = f"REUSED({reused['reused_from']})"
            else:
                rec = execute_single_run(
                    compat_row,
                    bundle,
                    cfg,
                    hqs_ctx,
                    rho0,
                    mu_u,
                    dev,
                    multiband=multiband,
                    stage_update=stage_update,
                    save_dir_runs=SUPP_RUNS_DIR,
                    save_dir_preds=SUPP_PREDS_DIR,
                )
                rec["pair_id"] = pid
                rec["reused_from"] = None
                rec["row"] = dict(srow)
                save_json_atomic(SUPP_RUNS_DIR / f"{srow['run_id']}.json", rec)
                trained_count += 1
                tag = f"TRAINED({rec['diagnostics']['train_s']:.1f}s)"

            completed_runs[srow["run_id"]] = rec
            m = rec["metrics"]
            d = rec["diagnostics"]
            if bundle["kind"] == "marmousi":
                mb = m.get("multiband_errors", {})
                print(
                    f"[Suite G/{batch_name}] Pair {p_idx}/{len(by_pair)} {srow['arm']} ({tag}) | "
                    f"blind={m['snr_blind']:.3f} fault={m['snr_fault']:.3f} gentle={m['snr_gentle']:.3f} "
                    f"hiErr={mb.get('high_rel_err', float('nan')):.4f} ep={d['best_epoch']}/{d['epochs_run']} "
                    f"vram={d['peak_vram_mb']:.0f}MB",
                    flush=True,
                )

            # G0 parity check: independently recompute M0 and M1 on Q50_15dB seed=20261224
            if (
                run_parity
                and batch_name == "G0"
                and pid == "G0_m330_50_15_na_20261224"
                and srow["arm"] in ("M0", "M1")
            ):
                pr_compat = dict(compat_row)
                pr_compat["run_id"] = f"G0_PARITY_{srow['run_id']}"
                pr_rec = execute_single_run(
                    pr_compat,
                    bundle,
                    cfg,
                    hqs_ctx,
                    rho0,
                    mu_u,
                    dev,
                    multiband=False,
                    stage_update=False,
                    save_dir_runs=SUPP_RUNS_DIR,
                    save_dir_preds=SUPP_PREDS_DIR,
                )
                db = abs(float(pr_rec["metrics"]["snr_blind"]) - float(rec["metrics"]["snr_blind"]))
                df = abs(float(pr_rec["metrics"]["snr_fault"]) - float(rec["metrics"]["snr_fault"]))
                parity_checks[srow["arm"]] = {
                    "reused_run_id": srow["run_id"],
                    "recomputed_run_id": pr_compat["run_id"],
                    "abs_diff_snr_blind": db,
                    "abs_diff_snr_fault": df,
                    "pass_0p01": bool(db <= 0.01 and df <= 0.01),
                }
                print(f"[G0 PARITY] {srow['arm']}: |d_blind|={db:.5f} dB, |d_fault|={df:.5f} dB", flush=True)

        del hqs_ctx

    # Build factorial summary and G0 screening gate
    summary: Dict[str, object] = {
        "batch": batch_name,
        "elapsed_s": round(time.perf_counter() - t_batch0, 2),
        "n_pairs": len(by_pair),
        "n_total_entries": len(completed_runs),
        "reused_count": reused_count,
        "trained_count": trained_count,
        "parity_checks": parity_checks,
        "runs": {k: {kk: vv for kk, vv in v.items() if kk != "config_fingerprint"} for k, v in completed_runs.items()},
    }

    if batch_name == "G0":
        summary["g0_factorial"] = _evaluate_g0_factorial(completed_runs)

    out_path = RESULTS_DIR / f"batch_{batch_name}_summary.json"
    save_json_atomic(out_path, summary)
    print(f"[Suite G/{batch_name}] COMPLETE in {summary['elapsed_s']}s (reused={reused_count}, trained={trained_count}) -> {out_path}", flush=True)
    return summary


def _evaluate_g0_factorial(runs: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {"by_snr": {}, "overall": {}}
    all_fault_pairs: List[Dict[str, float]] = []
    all_blind_pairs: List[Dict[str, float]] = []

    for snr in ("15", "5"):
        p_fault, p_blind, p_gentle, p_fault50 = [], [], [], []
        for seed in ("20261224", "20261225", "20261226"):
            pid = f"G0_m330_50_{snr}_na_{seed}"
            pf = {a: float(runs[f"{pid}_{a}"]["metrics"]["snr_fault"]) for a in ALL_ARMS}  # type: ignore[index]
            pb = {a: float(runs[f"{pid}_{a}"]["metrics"]["snr_blind"]) for a in ALL_ARMS}  # type: ignore[index]
            pg = {a: float(runs[f"{pid}_{a}"]["metrics"]["snr_gentle"]) for a in ALL_ARMS}  # type: ignore[index]
            pf50 = {a: float(runs[f"{pid}_{a}"]["metrics_ep50"]["snr_fault"]) for a in ALL_ARMS}  # type: ignore[index]
            p_fault.append(pf)
            p_blind.append(pb)
            p_gentle.append(pg)
            p_fault50.append(pf50)
            all_fault_pairs.append(pf)
            all_blind_pairs.append(pb)
        out["by_snr"][f"snr_{snr}dB"] = {  # type: ignore[index]
            "snr_fault": compute_factorial_decomposition(p_fault),
            "snr_blind": compute_factorial_decomposition(p_blind),
            "snr_gentle": compute_factorial_decomposition(p_gentle),
            "snr_fault_ep50": compute_factorial_decomposition(p_fault50),
        }

    out["overall"] = {
        "snr_fault": compute_factorial_decomposition(all_fault_pairs),
        "snr_blind": compute_factorial_decomposition(all_blind_pairs),
    }

    # G0 screening gate: check if ANY arm in M2..M7 beats M0 on mean snr_fault in BOTH 15 & 5 dB
    # AND has mean snr_blind drop <= 0.10 dB in BOTH 15 & 5 dB
    f15 = out["by_snr"]["snr_15dB"]["snr_fault"]["arm_means"]  # type: ignore[index]
    f5 = out["by_snr"]["snr_5dB"]["snr_fault"]["arm_means"]  # type: ignore[index]
    b15 = out["by_snr"]["snr_15dB"]["snr_blind"]["arm_means"]  # type: ignore[index]
    b5 = out["by_snr"]["snr_5dB"]["snr_blind"]["arm_means"]  # type: ignore[index]

    arm_screening = {}
    passing_m2_m7 = []
    for a in ALL_ARMS[1:]:
        df15 = f15[a] - f15["M0"]
        df5 = f5[a] - f5["M0"]
        db15 = b15[a] - b15["M0"]
        db5 = b5[a] - b5["M0"]
        passed = bool((df15 > 0.0) and (df5 > 0.0) and (db15 >= -0.10) and (db5 >= -0.10))
        arm_screening[a] = {
            "d_fault_15dB": df15,
            "d_fault_5dB": df5,
            "d_blind_15dB": db15,
            "d_blind_5dB": db5,
            "pass_g0_screen": passed,
        }
        if a != "M1" and passed:
            passing_m2_m7.append(a)

    out["g0_screening_gate"] = {
        "per_arm": arm_screening,
        "passing_new_arms_M2_to_M7": passing_m2_m7,
        "proceed_to_G1_G2": bool(len(passing_m2_m7) > 0),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 5 Supplement 2x2x2 Factorial Runner (Batches G0-G3)")
    ap.add_argument("--batch", type=str, required=True, choices=("G0", "G1", "G2", "G3"))
    ap.add_argument("--run-parity", action="store_true", help="Recompute M0 & M1 on G0 Q50_15dB seed=20261224 to verify <=0.01 dB parity")
    args = ap.parse_args()
    run_batch(args.batch, run_parity=args.run_parity)


if __name__ == "__main__":
    main()
