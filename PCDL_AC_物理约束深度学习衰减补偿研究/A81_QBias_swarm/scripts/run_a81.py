"""Execute A8.1 across Section_v1 regression (control, marmousi) and 30 independent profiles (CPU float64)."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch as t

from solvers_a81 import (
    A7_DIR,
    ARM_NAMES,
    DEVICE,
    ROOT,
    SECTION_DIR,
    A81Problem,
    eval_tf,
)

if str(A7_DIR) not in sys.path:
    sys.path.insert(0, str(A7_DIR))

import frozen_score as sc  # noqa: E402  (read-only SHA-256 verified loader from A7_v1)

sc.ROOT = SECTION_DIR
REG_CASES = ["control", "marmousi"]
DEEP_START_IDX = 350  # t = 350 * 0.002 = 0.700 s (exact match to Section_v1 masks: t >= 0.7)


def compute_waveform_metrics(ref: t.Tensor, pred: t.Tensor, B_ref: t.Tensor) -> Dict[str, float]:
    """Compute exact full-section metrics matching A7_v1/score.py and Section_v1/frozen_score.py."""
    Z = eval_tf(pred)
    B_pow = B_ref.abs().square()
    phase_deg = float((t.angle(Z * B_ref.conj()).abs() * B_pow).sum() / B_pow.sum()) * (180.0 / np.pi)
    amp_nrmse = float((Z.abs() - B_ref.abs()).norm() / B_ref.norm())

    def snr_db(start_idx: int) -> float:
        err = (ref[start_idx:] - pred[start_idx:]).norm()
        return float(20.0 * t.log10(ref[start_idx:].norm() / err)) if float(err) > 0.0 else float("inf")

    ref_np = ref.numpy().ravel()
    pred_np = pred.numpy().ravel()
    l0 = float(np.corrcoef(ref_np, pred_np)[0, 1])
    norm_ratio = float(np.linalg.norm(pred_np) / np.linalg.norm(ref_np))
    return {
        "SNR": snr_db(0),
        "deep_SNR": snr_db(DEEP_START_IDX),
        "phase_deg": phase_deg,
        "amplitude_NRMSE": amp_nrmse,
        "L0": l0,
        "norm_ratio": norm_ratio,
    }


def load_a7_baseline_lookup() -> tuple[Dict, Dict]:
    """Load read-only A7_v1/summary.csv and A7_v1/regions.csv for exact < 1e-6 regression check."""
    sum_map = {}
    with (A7_DIR / "summary.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sum_map[(row["case"], row["model"])] = row
    deep_map = {}
    with (A7_DIR / "regions.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["region"] == "deep":
                deep_map[(row["case"], row["model"])] = float(row["SNR"])
    return sum_map, deep_map


def write_csv(path: Path, rows: List[Dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


@t.no_grad()
def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prof_meta = {p["tag"]: p for p in manifest["profiles"]}
    indep_tags = [p["tag"] for p in manifest["profiles"]]

    a7_sum_map, a7_deep_map = load_a7_baseline_lookup()
    a7_arm_alias = {"B0_CG_fixed": "CG_fixed", "B1_A7": "A7", "B2_CG_trueQ": "CG50"}

    summary_rows: List[Dict] = []
    path_rows: List[Dict] = []
    regression_records: List[Dict] = []

    all_tags = REG_CASES + indep_tags
    for idx_case, tag in enumerate(all_tags):
        tc0 = time.time()
        if tag in REG_CASES:
            d = sc.load_case(tag)
            obs_np = d["observed"].astype(np.float64)
            ref_np = d["reference"].astype(np.float64)
            true_q = float(d["q"])
            assumed_db = 15.0
            actual_db = 15.0
            suite = "Section_v1"
            subgroup = tag
            true_freq = 30.0
            true_phase_deg = 0.0
            ar1 = 0.0
        else:
            d = np.load(ROOT / "data" / f"{tag}.npz")
            pm = prof_meta[tag]
            obs_np = d["observed"].astype(np.float64)
            ref_np = d["reference"].astype(np.float64)
            true_q = float(d["true_q"])
            assumed_db = float(d["assumed_db"])
            actual_db = float(d["actual_db"])
            suite = pm["suite"]
            subgroup = pm["subgroup"]
            true_freq = float(d["true_freq"])
            true_phase_deg = float(d["true_phase_deg"])
            ar1 = float(d["ar1"])

        y_t = t.tensor(obs_np, dtype=t.float64, device=DEVICE)
        ref_t = t.tensor(ref_np, dtype=t.float64, device=DEVICE)
        B_ref = eval_tf(ref_t)
        pb = A81Problem(y_t, assumed_db=assumed_db, assumed_freq=30.0)

        arm_qs = []
        for arm in ARM_NAMES:
            pred_t, q_final, hist, meta = pb.run_arm(arm, true_q=true_q if arm == "B2_CG_trueQ" else None)
            np.save(out_dir / f"{tag}_{arm}.npy", pred_t.numpy())
            wf = compute_waveform_metrics(ref_t, pred_t, B_ref)

            # Gradient sign statistics over the 5 update steps (k = 5, 10, 15, 20, 25)
            upd_steps = [h for h in hist if h["k"] < 30]
            n_upd = len(upd_steps)
            agree_ap = sum(1 for h in upd_steps if h["sign_agree_ap"] == 1) / n_upd
            conflict_ap = sum(1 for h in upd_steps if h["sign_agree_ap"] == -1) / n_upd
            conflict_as = sum(1 for h in upd_steps if h["sign_agree_as"] == -1) / n_upd
            agree_ps = sum(1 for h in upd_steps if h["sign_agree_ps"] == 1) / n_upd
            amp_conf_rate = sum(int(h["amp_conflict"]) for h in upd_steps) / n_upd
            steps_acc = sum(int(h["step_accepted"]) for h in upd_steps)
            mean_rho = float(np.mean([h["mean_wiener_rho"] for h in upd_steps]))
            mean_gain = float(np.mean([h["proj_gain"] for h in upd_steps]))

            q_signed_bias = q_final - true_q
            q_abs_err = abs(q_signed_bias)
            beta_abs_err = abs((100.0 / q_final) - (100.0 / true_q))

            row = {
                "case": tag,
                "suite": suite,
                "subgroup": subgroup,
                "model": arm,
                "Q_true": true_q,
                "actual_db": actual_db,
                "assumed_db": assumed_db,
                "ar1": ar1,
                "true_freq": true_freq,
                "true_phase_deg": true_phase_deg,
                "Q_init": meta["Q_init"],
                "Q_final": q_final,
                "Q_signed_bias": q_signed_bias,
                "Q_abs_err": q_abs_err,
                "beta_abs_err": beta_abs_err,
                "SNR": wf["SNR"],
                "deep_SNR": wf["deep_SNR"],
                "phase_deg": wf["phase_deg"],
                "amplitude_NRMSE": wf["amplitude_NRMSE"],
                "L0": wf["L0"],
                "norm_ratio": wf["norm_ratio"],
                "grad_agree_ap_rate": agree_ap,
                "grad_conflict_ap_rate": conflict_ap,
                "grad_conflict_as_rate": conflict_as,
                "grad_agree_ps_rate": agree_ps,
                "amp_conflict_rate": amp_conf_rate,
                "steps_accepted": steps_acc,
                "mean_wiener_rho": mean_rho,
                "mean_proj_gain": mean_gain,
                "f0_fit": meta["f0_fit"],
                "db_fit": meta["db_fit"],
                "nll_init": meta["nll_init"],
                "nll_mle": meta["nll_mle"],
            }
            summary_rows.append(row)
            arm_qs.append(round(q_final, 2))

            for h in hist:
                path_rows.append({"case": tag, "suite": suite, "subgroup": subgroup, "model": arm, **h})

            # Step 2: Strict < 1e-6 regression check against A7_v1 on Section_v1
            if tag in REG_CASES and arm in a7_arm_alias:
                a7_name = a7_arm_alias[arm]
                old = a7_sum_map[(tag, a7_name)]
                old_deep = a7_deep_map[(tag, a7_name)]
                diffs = {
                    "Q": abs(q_final - float(old["Q"])),
                    "Q_error": abs(q_abs_err - float(old["Q_error"])),
                    "SNR": abs(wf["SNR"] - float(old["SNR"])),
                    "deep_SNR": abs(wf["deep_SNR"] - old_deep),
                    "phase_deg": abs(wf["phase_deg"] - float(old["phase_deg"])),
                    "amplitude_NRMSE": abs(wf["amplitude_NRMSE"] - float(old["amplitude_NRMSE"])),
                    "L0": abs(wf["L0"] - float(old["correlation"])),
                }
                max_diff = max(diffs.values())
                assert max_diff < 1e-6, f"Regression failed for {tag}/{arm}: max_diff={max_diff} ({diffs})"
                regression_records.append(
                    {
                        "case": tag,
                        "arm": arm,
                        "a7_model": a7_name,
                        "a7_Q": float(old["Q"]),
                        "repro_Q": q_final,
                        "a7_SNR": float(old["SNR"]),
                        "repro_SNR": wf["SNR"],
                        "a7_deep_SNR": old_deep,
                        "repro_deep_SNR": wf["deep_SNR"],
                        "a7_phase_deg": float(old["phase_deg"]),
                        "repro_phase_deg": wf["phase_deg"],
                        "a7_amplitude_NRMSE": float(old["amplitude_NRMSE"]),
                        "repro_amplitude_NRMSE": wf["amplitude_NRMSE"],
                        "a7_L0": float(old["correlation"]),
                        "repro_L0": wf["L0"],
                        "diffs": diffs,
                        "max_abs_diff": max_diff,
                        "passed_1e6": max_diff < 1e-6,
                    }
                )

        # Incremental flush for safety & observability
        write_csv(ROOT / "summary.csv", summary_rows)
        write_csv(ROOT / "paths.csv", path_rows)
        print(
            f"[{idx_case + 1:02d}/{len(all_tags)}] {tag:8s} ({suite:10s}) "
            f"Q_true={true_q:5.1f} Q_init={pb.q0:6.2f} | Q_arms={arm_qs} | {time.time() - tc0:.2f}s",
            flush=True,
        )

    reg_summary = {
        "device": "cpu",
        "dtype": "float64",
        "num_threads": 4,
        "all_passed_1e6": all(r["passed_1e6"] for r in regression_records),
        "global_max_abs_diff": max(r["max_abs_diff"] for r in regression_records),
        "records": regression_records,
    }
    (ROOT / "regression_check.json").write_text(json.dumps(reg_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "metrics.json").write_text(
        json.dumps(
            {
                "compute": {"device": "cpu", "dtype": "float64", "num_threads": 4},
                "n_cases": len(all_tags),
                "n_summary_rows": len(summary_rows),
                "n_path_rows": len(path_rows),
                "elapsed_s": round(time.time() - t0, 2),
                "regression": reg_summary,
                "summary": summary_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"DONE: {len(summary_rows)} summary rows, {len(path_rows)} path rows, "
        f"max regression diff={reg_summary['global_max_abs_diff']:.2e}, elapsed={time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
