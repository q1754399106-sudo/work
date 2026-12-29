"""v2 Experiment E1: 1D 5-layer sparse benchmark with ZERO-LEAKAGE auto-calibrated lam_l1
and T-weighted classical ACI parity.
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
    aci_1d_tw_oracle,
    aci_1d_tw_unsupervised,
    acs_inverse_q,
)
from datasets import make_sparse_1d_benchmark  # noqa: E402
from metrics import zero_and_max_lag_corr  # noqa: E402
from physics_ops import (  # noqa: E402
    build_time_weight,
    compute_snr_mse,
    estimate_coherence_band,
)
from trainers import get_device, train_1d_single_trace_auto_us  # noqa: E402


def run_e1() -> dict:
    dev = get_device()
    print(f"[v2 E1] Running on {dev}", flush=True)
    t_all = time.perf_counter()
    results = {"device": str(dev), "noise_free": {}, "noisy_15db": {}}
    plot_arrays = {}

    for regime_name, snr_db in [("noise_free", None), ("noisy_15db", 15.0)]:
        bm = make_sparse_1d_benchmark(q_values=(400, 200, 100, 50, 25), snr_db=snr_db, seed=20261224)
        dt, nt = float(bm["dt"]), int(bm["nt"])
        plot_arrays[f"{regime_name}_t"] = bm["t"]
        plot_arrays[f"{regime_name}_d_sta"] = bm["d_sta"]

        for q in (400, 200, 100, 50, 25):
            case = bm["cases"][q]
            L_Q, d_sta, d_obs, d_clean_att = case["L_Q"], case["d_sta"], case["d_obs"], case["d_clean_att"]
            # Shared T_weight used IDENTICALLY by classical ACI_1D_Tw and neural PCDL_1D_US
            Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(q), f_dom=30.0, max_gain=6.0 if snr_db is None else 5.0)
            band = estimate_coherence_band(d_obs, dt=dt, min_fmax_hz=75.0)
            f_max = float(band["f_max_hz"])

            snr_u, mse_u = compute_snr_mse(d_obs, d_sta)
            corr_u = zero_and_max_lag_corr(d_obs, d_sta, dt=dt)

            sigma2_acs = 1e-4 if snr_db is None else 0.025
            t0 = time.perf_counter()
            d_acs = acs_inverse_q(d_obs, dt=dt, q_profile=float(q), sigma2=sigma2_acs)
            t_acs = time.perf_counter() - t0
            snr_acs, mse_acs = compute_snr_mse(d_acs, d_sta)
            corr_acs = zero_and_max_lag_corr(d_acs, d_sta, dt=dt)

            t0 = time.perf_counter()
            d_aci_tw, mu_tw = aci_1d_tw_unsupervised(d_obs, L_Q, Tw)
            t_aci = time.perf_counter() - t0
            snr_aci, mse_aci = compute_snr_mse(d_aci_tw, d_sta)
            corr_aci = zero_and_max_lag_corr(d_aci_tw, d_sta, dt=dt)

            d_aci_or, mu_or = aci_1d_tw_oracle(d_obs, d_sta, L_Q, Tw)
            snr_or, mse_or = compute_snr_mse(d_aci_or, d_sta)
            corr_or = zero_and_max_lag_corr(d_aci_or, d_sta, dt=dt)

            out_p = train_1d_single_trace_auto_us(
                d_obs=d_obs,
                L_Q=L_Q,
                T_weight=Tw,
                dt=dt,
                f_max_hz=f_max,
                is_noiseless=(snr_db is None),
                win_size=42,
                epochs=800,
                seed=20261224 + q,
                device=dev,
            )
            d_p = out_p["pred"]
            snr_p, mse_p = compute_snr_mse(d_p, d_sta)
            corr_p = zero_and_max_lag_corr(d_p, d_sta, dt=dt)
            snr_att, _ = compute_snr_mse(out_p["pred_att"], d_clean_att)

            results[regime_name][f"Q={q}"] = {
                "Q": q,
                "f_max_hz": f_max,
                "Uncomp": {"snr": snr_u, "mse": mse_u, **corr_u, "time_s": 0.0},
                "ACS": {"snr": snr_acs, "mse": mse_acs, **corr_acs, "time_s": t_acs},
                "ACI_1D_Tw_Unsup": {"snr": snr_aci, "mse": mse_aci, **corr_aci, "mu": mu_tw, "time_s": t_aci},
                "ACI_1D_Tw_Oracle": {"snr": snr_or, "mse": mse_or, **corr_or, "mu": mu_or},
                "PCDL_1D_US": {
                    "snr": snr_p,
                    "mse": mse_p,
                    **corr_p,
                    "selected_lam": out_p["selected_lam"],
                    "pred_att_snr_vs_clean": snr_att,
                    "time_s": out_p["elapsed_s"],
                },
            }
            print(
                f"[v2 E1 {regime_name:10s} Q={q:3d}] ACS={snr_acs:6.2f} | ACI_Tw={snr_aci:6.2f} (Or={snr_or:6.2f}) | "
                f"PCDL_1D_US={snr_p:6.2f} dB (lam={out_p['selected_lam']}, {out_p['elapsed_s']:.1f}s)",
                flush=True,
            )
            tag = f"{regime_name}_Q{q}"
            plot_arrays[f"{tag}_obs"] = d_obs
            plot_arrays[f"{tag}_acs"] = d_acs
            plot_arrays[f"{tag}_aci_tw"] = d_aci_tw
            plot_arrays[f"{tag}_pcdl"] = d_p

    results["total_elapsed_s"] = float(time.perf_counter() - t_all)
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e1_v2.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "e1_v2_plot_data.npz", **plot_arrays)
    print(f"[v2 E1] Saved results/e1_v2.json in {results['total_elapsed_s']:.1f}s", flush=True)
    return results


if __name__ == "__main__":
    run_e1()
