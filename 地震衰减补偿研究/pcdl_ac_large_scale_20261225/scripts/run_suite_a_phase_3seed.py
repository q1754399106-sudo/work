"""Suite A: Full 5 x 3 = 15-Cell (SNR x Q) Phase Diagram across 3 Independent Seeds (45 realizations).

Grid:
- SNR in {20, 15, 10, 5, 0} dB
- Q in {25, 50, 100}
- Seeds in {20261224, 20261225, 20261226}

Contenders (10 methods, 100% full T-weight parity, zero omission):
- Classical: Uncomp, ACS, ACI_1D_Tw_Unsup, ACI_2D_Dip_Tw_Unsup, ACI_2D_Dip_Tw_Oracle
- Neural:    T1_OrigLSTM, T4_X0_1D, T4_X3_0lat, T4_X1_lat, T4_X3_lat

Saves atomic checkpoint JSON after EVERY completed (SNR, Q) cell for 100% crash-resumability.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_oracle,
    aci_2d_dip_tw_unsupervised,
    acs_inverse_q,
)
from datasets import make_marmousi2_benchmark
from metrics import evaluate_2d_synthetic
from models import precompute_hqs_context
from physics_ops import (
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device, train_combo_model

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "suite_a_phase_3seed.json"

SNRS_DB = (20.0, 15.0, 10.0, 5.0, 0.0)
QS = (25.0, 50.0, 100.0)
SEEDS = (20261224, 20261225, 20261226)
ALL_METHODS = (
    "Uncomp",
    "ACS",
    "ACI_1D_Tw_Unsup",
    "ACI_2D_Dip_Tw_Unsup",
    "ACI_2D_Dip_Tw_Oracle",
    "T1_OrigLSTM",
    "T4_X0_1D",
    "T4_X3_0lat",
    "T4_X1_lat",
    "T4_X3_lat",
)


def _save_atomic(path: Path, data: Dict[str, object]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _mean_std_across_seeds(runs: List[Dict[str, float]]) -> Dict[str, float]:
    keys = [k for k in runs[0].keys() if isinstance(runs[0][k], (int, float))]
    out: Dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def main() -> None:
    t0_all = time.perf_counter()
    dev = get_device()
    state: Dict[str, object] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists()
        else {
            "meta": {
                "snrs_db": list(SNRS_DB),
                "qs": list(QS),
                "seeds": list(SEEDS),
                "methods": list(ALL_METHODS),
            },
            "cells": {},
        }
    )

    total_cells = len(SNRS_DB) * len(QS)
    cell_i = 0
    for q_val in QS:
        for snr_db in SNRS_DB:
            cell_i += 1
            ckey = f"Q{int(q_val)}_SNR{int(snr_db)}dB"
            existing = state["cells"].get(ckey)  # type: ignore[union-attr]
            if existing is not None and len(existing.get("per_seed", {})) == len(SEEDS):
                print(f"[Suite A] ({cell_i:2d}/{total_cells}) {ckey}: cached, skipping.", flush=True)
                continue

            t_cell = time.perf_counter()
            per_seed: Dict[str, Dict[str, Dict[str, float]]] = {}
            for seed in SEEDS:
                data = make_marmousi2_benchmark(q_const=q_val, snr_db=snr_db, seed=seed)
                dt, nt = float(data["dt"]), int(data["nt"])
                D_obs = np.asarray(data["D_obs"], dtype=np.float64)
                D_sta = np.asarray(data["D_sta"], dtype=np.float64)
                L_Q = np.asarray(data["L_Q"], dtype=np.float64)
                bmask = np.asarray(data["blind_mask"], dtype=bool)
                fmask = np.asarray(data["fault_mask"], dtype=bool)
                gmask = np.asarray(data["gentle_mask"], dtype=bool)

                Tw = build_time_weight(nt=nt, dt=dt, q_eff=q_val, f_dom=30.0, max_gain=4.0)
                slope, coh = estimate_structure_tensor_dip(D_obs)
                band = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=65.0)
                f_max_hz = float(min(band["f_max_hz"], 85.0))

                sres: Dict[str, Dict[str, float]] = {}
                sres["Uncomp"] = evaluate_2d_synthetic(D_obs, D_sta, D_obs, dt, bmask, fmask, gmask)
                sres["ACS"] = evaluate_2d_synthetic(
                    acs_inverse_q(D_obs, dt=dt, q_profile=q_val, sigma2=0.02), D_sta, D_obs, dt, bmask, fmask, gmask
                )
                pred_aci1, mu1 = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
                sres["ACI_1D_Tw_Unsup"] = evaluate_2d_synthetic(pred_aci1, D_sta, D_obs, dt, bmask, fmask, gmask)
                sres["ACI_1D_Tw_Unsup"]["mu_unsup"] = float(mu1)

                pred_aci2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh)
                sres["ACI_2D_Dip_Tw_Unsup"] = evaluate_2d_synthetic(pred_aci2, D_sta, D_obs, dt, bmask, fmask, gmask)

                pred_orac, _ = aci_2d_dip_tw_oracle(D_obs, D_sta, L_Q, Tw=Tw, slope=slope, coherency=coh, eval_mask=bmask)
                sres["ACI_2D_Dip_Tw_Oracle"] = evaluate_2d_synthetic(pred_orac, D_sta, D_obs, dt, bmask, fmask, gmask)

                obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
                Y_norm = D_obs / obs_scale
                sigma_est = estimate_noise_sigma(Y_norm)
                lam_lat_val = 0.20 * max(sigma_est, 0.10)
                mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
                hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

                neural_specs = [
                    ("T1_OrigLSTM", "T1_OrigLSTM", "X0_None_1D", 0.0),
                    ("T4_X0_1D", "T4_UnrolledProx", "X0_None_1D", 0.0),
                    ("T4_X3_0lat", "T4_UnrolledProx", "X3_LocalAttn", 0.0),
                    ("T4_X1_lat", "T4_UnrolledProx", "X1_CNN_NoLN", lam_lat_val),
                    ("T4_X3_lat", "T4_UnrolledProx", "X3_LocalAttn", lam_lat_val),
                ]
                for mname, tk, xk, llat in neural_specs:
                    tr = train_combo_model(
                        t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt,
                        f_max_hz=f_max_hz, slope=slope, coherency=coh, mode="US",
                        hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                        rho_init_cached=rho0 if tk == "T4_UnrolledProx" else None,
                        mu_unsup_cached=mu_u if tk == "T4_UnrolledProx" else None,
                        epochs=180, lam_lat=llat, mu_oob=4.0, seed=seed, device=dev,
                    )
                    ev = evaluate_2d_synthetic(np.asarray(tr["pred"]), D_sta, D_obs, dt, bmask, fmask, gmask)
                    ev["train_s"] = float(tr["train_s"])
                    ev["best_epoch"] = int(tr["best_epoch"])
                    ev["epochs_run"] = int(tr["epochs_run"])
                    sres[mname] = ev

                del hqs_ctx
                per_seed[str(seed)] = sres

            agg = {m: _mean_std_across_seeds([per_seed[str(s)][m] for s in SEEDS]) for m in ALL_METHODS}
            state["cells"][ckey] = {  # type: ignore[index]
                "Q": float(q_val),
                "snr_db": float(snr_db),
                "cell_s": round(time.perf_counter() - t_cell, 1),
                "per_seed": per_seed,
                "summary": agg,
            }
            _save_atomic(OUT_JSON, state)
            print(
                f"[Suite A] ({cell_i:2d}/{total_cells}) {ckey:11s} ({state['cells'][ckey]['cell_s']:5.1f}s) | "  # type: ignore[index]
                f"ACI2D={agg['ACI_2D_Dip_Tw_Unsup']['snr_blind_mean']:5.2f} "
                f"Orac={agg['ACI_2D_Dip_Tw_Oracle']['snr_blind_mean']:5.2f} | "
                f"T1={agg['T1_OrigLSTM']['snr_blind_mean']:5.2f} "
                f"T4_X0={agg['T4_X0_1D']['snr_blind_mean']:5.2f} "
                f"T4_X3={agg['T4_X3_0lat']['snr_blind_mean']:5.2f} "
                f"T4_X1l={agg['T4_X1_lat']['snr_blind_mean']:5.2f} "
                f"T4_X3l={agg['T4_X3_lat']['snr_blind_mean']:5.2f}",
                flush=True,
            )

    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    _save_atomic(OUT_JSON, state)
    print(f"[Suite A] COMPLETE (all {total_cells} cells x 3 seeds) in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
