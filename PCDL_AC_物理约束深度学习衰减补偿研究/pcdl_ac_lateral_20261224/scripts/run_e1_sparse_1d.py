"""Experiment E1: Faithful reproduction of Gao et al. (2025) Section III-A & III-B.

1D 5-layer sparse reflectivity benchmark (noise-free and 15 dB Gaussian noise)
across Q in {400, 200, 100, 50, 25}.
Compares: Uncomp, ACS, ACI (fair unsupervised discrepancy), ACI_Oracle [Oracle], PCDL_1D_US.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (  # noqa: E402
    aci_1d_grid_search,
    aci_1d_unsupervised_lcurve_or_noise,
    acs_inverse_q,
)
from datasets import make_sparse_1d_benchmark  # noqa: E402
from metrics import zero_and_max_lag_corr  # noqa: E402
from physics_ops import build_time_weight, compute_snr_mse  # noqa: E402
from trainers import get_device, train_1d_single_trace_us  # noqa: E402


def run_e1() -> dict:
    dev = get_device()
    print(f"[E1] Running on device: {dev}", flush=True)
    t_all = time.perf_counter()

    results = {"device": str(dev), "noise_free": {}, "noisy_15db": {}}
    plot_arrays = {}

    for regime_name, snr_db in [("noise_free", None), ("noisy_15db", 15.0)]:
        bm = make_sparse_1d_benchmark(q_values=(400, 200, 100, 50, 25), snr_db=snr_db, seed=20261224)
        dt = float(bm["dt"])
        nt = int(bm["nt"])
        plot_arrays[f"{regime_name}_t"] = bm["t"]
        plot_arrays[f"{regime_name}_d_sta"] = bm["d_sta"]

        for q in (400, 200, 100, 50, 25):
            case = bm["cases"][q]
            L_Q = case["L_Q"]
            d_sta = case["d_sta"]
            d_obs = case["d_obs"]
            d_clean_att = case["d_clean_att"]

            # 1. Uncomp
            snr_u, mse_u = compute_snr_mse(d_obs, d_sta)
            corr_u = zero_and_max_lag_corr(d_obs, d_sta, dt=dt)

            # 2. ACS (Wang 2006): sigma2 calibrated purely by noise regime (zero truth leakage)
            # Wang (2006) standard: noiseless sigma2 ~ 1e-4, noisy (15 dB) sigma2 ~ 0.025
            sigma2_acs = 1e-4 if snr_db is None else 0.025
            t0 = time.perf_counter()
            d_acs = acs_inverse_q(d_obs, dt=dt, q_profile=float(q), sigma2=sigma2_acs)
            t_acs = time.perf_counter() - t0
            snr_acs, mse_acs = compute_snr_mse(d_acs, d_sta)
            corr_acs = zero_and_max_lag_corr(d_acs, d_sta, dt=dt)

            # 3. ACI (Fair unsupervised discrepancy-principle selection)
            t0 = time.perf_counter()
            d_aci, mu_fair = aci_1d_unsupervised_lcurve_or_noise(d_obs, L_Q)
            t_aci = time.perf_counter() - t0
            snr_aci, mse_aci = compute_snr_mse(d_aci, d_sta)
            corr_aci = zero_and_max_lag_corr(d_aci, d_sta, dt=dt)

            # 4. ACI_Oracle [Oracle upper bound for honest reference]
            d_aci_or, mu_or = aci_1d_grid_search(d_obs, L_Q, d_val_truth=d_sta)
            snr_aci_or, mse_aci_or = compute_snr_mse(d_aci_or, d_sta)
            corr_aci_or = zero_and_max_lag_corr(d_aci_or, d_sta, dt=dt)

            # 5. PCDL_1D_US (Faithful single-trace unsupervised LSTM, 1000 epochs)
            # Scale-invariant time balance weight T(tau) and noise-regime regularization
            Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(q), f_dom=30.0, max_gain=6.0 if snr_db is None else 4.0)
            if snr_db is None:
                lam_l1, mu_l2 = 1e-4, 1e-4
                epochs = 1000
                lr = 3e-3
            else:
                # Sparse L1 + smooth L2 regularization for 15 dB noise (fixed across all Q, zero truth leakage)
                lam_l1, mu_l2 = 0.25, 0.15
                epochs = 1000
                lr = 2e-3

            out_pcdl = train_1d_single_trace_us(
                d_obs=d_obs,
                L_Q=L_Q,
                T_weight=Tw,
                win_size=42,
                epochs=epochs,
                lr=lr,
                lam_l1=lam_l1,
                mu_l2=mu_l2,
                seed=20261224 + q,
                device=dev,
            )
            d_pcdl = out_pcdl["pred"]
            d_pcdl_att = out_pcdl["pred_att"]
            snr_pcdl, mse_pcdl = compute_snr_mse(d_pcdl, d_sta)
            corr_pcdl = zero_and_max_lag_corr(d_pcdl, d_sta, dt=dt)
            snr_att_pred, mse_att_pred = compute_snr_mse(d_pcdl_att, d_clean_att)

            results[regime_name][f"Q={q}"] = {
                "Q": q,
                "Uncomp": {"snr": snr_u, "mse": mse_u, **corr_u, "time_s": 0.0},
                "ACS": {"snr": snr_acs, "mse": mse_acs, **corr_acs, "sigma2": sigma2_acs, "time_s": t_acs},
                "ACI": {"snr": snr_aci, "mse": mse_aci, **corr_aci, "mu": mu_fair, "time_s": t_aci},
                "ACI_Oracle": {"snr": snr_aci_or, "mse": mse_aci_or, **corr_aci_or, "mu": mu_or},
                "PCDL_1D_US": {
                    "snr": snr_pcdl,
                    "mse": mse_pcdl,
                    **corr_pcdl,
                    "pred_att_snr_vs_clean": snr_att_pred,
                    "pred_att_mse_vs_clean": mse_att_pred,
                    "lam_l1": lam_l1,
                    "mu_l2": mu_l2,
                    "time_s": out_pcdl["elapsed_s"],
                },
            }
            print(
                f"[E1 {regime_name} Q={q:3d}] Uncomp={snr_u:6.2f} | ACS={snr_acs:6.2f} | "
                f"ACI={snr_aci:6.2f} (Or={snr_aci_or:6.2f}) | PCDL_1D_US={snr_pcdl:6.2f} dB "
                f"(pred_att SNR={snr_att_pred:5.2f} dB, {out_pcdl['elapsed_s']:.1f}s)",
                flush=True,
            )

            # Save traces for figure reproduction
            tag = f"{regime_name}_Q{q}"
            plot_arrays[f"{tag}_obs"] = d_obs
            plot_arrays[f"{tag}_clean_att"] = d_clean_att
            plot_arrays[f"{tag}_acs"] = d_acs
            plot_arrays[f"{tag}_aci"] = d_aci
            plot_arrays[f"{tag}_pcdl"] = d_pcdl
            plot_arrays[f"{tag}_pcdl_att"] = d_pcdl_att
            if q == 50:
                plot_arrays[f"{tag}_loss"] = np.asarray(out_pcdl["loss_hist"], dtype=np.float64)

    results["total_elapsed_s"] = float(time.perf_counter() - t_all)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e1_sparse_1d.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "e1_plot_data.npz", **plot_arrays)
    print(f"[E1] Saved results/e1_sparse_1d.json in {results['total_elapsed_s']:.1f}s", flush=True)
    return results


if __name__ == "__main__":
    run_e1()
