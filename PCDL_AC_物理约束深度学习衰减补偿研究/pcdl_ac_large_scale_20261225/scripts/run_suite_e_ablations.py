"""Suite E: Mechanistic Deep Ablations (E1: Unrolling Depth K, E2: lam_lat Pareto Sweep, E3: 1D Sparse 5-Q).

E1: K in {1, 2, 4, 6, 8} at Q=50, SNR in {15, 5} dB for T4_X3_0lat & T4_X1_lat.
E2: lam_lat / max(sigma_est, 0.10) in {0.0, 0.05, 0.10, 0.20, 0.40, 0.80} at Q=50, SNR in {15, 5} dB
    for T4_X1 & T4_X3 (mapping overall SNR vs fault-zone SNR vs over-smoothing knee).
E3: 1D sparse 5-layer benchmark aligned to Gao et al. Table I & II (Q in {400, 200, 100, 50, 25},
    noise-free & 15 dB), comparing Uncomp, ACS, ACI_1D_Tw_Unsup, T1_OrigLSTM, T4_X0_1D.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_1d_tw_unsupervised, aci_2d_dip_tw_unsupervised, acs_inverse_q
from datasets import make_marmousi2_benchmark, make_sparse_1d_benchmark
from metrics import evaluate_2d_synthetic, spectral_diagnostics, zero_and_max_lag_corr
from models import precompute_hqs_context
from physics_ops import (
    build_time_weight,
    compute_snr_mse,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device, train_combo_model

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "suite_e_ablations.json"

K_VALUES = (1, 2, 4, 6, 8)
LAM_SCALES = (0.0, 0.05, 0.10, 0.20, 0.40, 0.80)
Q_1D_VALUES = (400, 200, 100, 50, 25)
SEED = 20261224


def _save_atomic(path: Path, data: Dict[str, object]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    t0_all = time.perf_counter()
    dev = get_device()
    state: Dict[str, object] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists()
        else {
            "meta": {"K_values": list(K_VALUES), "lam_scales": list(LAM_SCALES), "q_1d": list(Q_1D_VALUES), "seed": SEED},
            "e1_depth_k": {},
            "e2_lam_lat": {},
            "e3_sparse_1d": {},
        }
    )

    # Pre-build 15 dB & 5 dB Marmousi-II benchmarks once for E1 & E2
    for snr_db in (15.0, 5.0):
        skey = f"snr_{int(snr_db)}dB"
        need_e1 = skey not in state["e1_depth_k"]
        need_e2 = skey not in state["e2_lam_lat"]
        if not need_e1 and not need_e2:
            print(f"[Suite E1/E2] {skey}: already cached, skipping.", flush=True)
            continue

        data = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=SEED)
        dt, nt = float(data["dt"]), int(data["nt"])
        D_obs = np.asarray(data["D_obs"], dtype=np.float64)
        D_sta = np.asarray(data["D_sta"], dtype=np.float64)
        L_Q = np.asarray(data["L_Q"], dtype=np.float64)
        bmask = np.asarray(data["blind_mask"], dtype=bool)
        fmask = np.asarray(data["fault_mask"], dtype=bool)
        gmask = np.asarray(data["gentle_mask"], dtype=bool)
        Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0)
        slope, coh = estimate_structure_tensor_dip(D_obs)
        band = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=65.0)
        f_max_hz = float(min(band["f_max_hz"], 85.0))

        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        sigma_est = estimate_noise_sigma(Y_norm)
        mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        pred_aci2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh)
        ev_aci2 = evaluate_2d_synthetic(pred_aci2, D_sta, D_obs, dt, bmask, fmask, gmask)

        # E1: Unrolling Depth K in {1, 2, 4, 6, 8}
        if need_e1:
            e1_res: Dict[str, object] = {"ACI_2D_Dip_Tw_Unsup": ev_aci2, "T4_X3_0lat": {}, "T4_X1_lat": {}}
            for K in K_VALUES:
                for mname, xk, llat in (
                    ("T4_X3_0lat", "X3_LocalAttn", 0.0),
                    ("T4_X1_lat", "X1_CNN_NoLN", 0.20 * max(sigma_est, 0.10)),
                ):
                    tr = train_combo_model(
                        t_key="T4_UnrolledProx", x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt,
                        f_max_hz=f_max_hz, slope=slope, coherency=coh, mode="US",
                        hqs_ctx_cached=hqs_ctx, rho_init_cached=rho0, mu_unsup_cached=mu_u,
                        n_stages=K, epochs=180, lam_lat=llat, mu_oob=4.0, seed=SEED, device=dev,
                    )
                    ev = evaluate_2d_synthetic(np.asarray(tr["pred"]), D_sta, D_obs, dt, bmask, fmask, gmask)
                    ev["n_params"] = int(tr["n_params"])
                    ev["train_s"] = float(tr["train_s"])
                    ev["infer_s"] = float(tr["infer_s"])
                    ev["best_epoch"] = int(tr["best_epoch"])
                    e1_res[mname][f"K={K}"] = ev  # type: ignore[index]
                    print(
                        f"[Suite E1] {skey} {mname:10s} K={K} | snr_blind={ev['snr_blind']:.2f} "
                        f"fault={ev['snr_fault']:.2f} params={ev['n_params']} infer={ev['infer_s']*1000:.1f}ms",
                        flush=True,
                    )
            state["e1_depth_k"][skey] = e1_res  # type: ignore[index]
            _save_atomic(OUT_JSON, state)

        # E2: lam_lat Pareto sweep
        if need_e2:
            e2_res: Dict[str, object] = {"sigma_est": float(sigma_est), "ACI_2D_Dip_Tw_Unsup": ev_aci2, "T4_X1": {}, "T4_X3": {}}
            for sc in LAM_SCALES:
                llat = float(sc) * max(sigma_est, 0.10) if sc > 0.0 else 0.0
                for mname, xk in (("T4_X1", "X1_CNN_NoLN"), ("T4_X3", "X3_LocalAttn")):
                    tr = train_combo_model(
                        t_key="T4_UnrolledProx", x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt,
                        f_max_hz=f_max_hz, slope=slope, coherency=coh, mode="US",
                        hqs_ctx_cached=hqs_ctx, rho_init_cached=rho0, mu_unsup_cached=mu_u,
                        n_stages=4, epochs=180, lam_lat=llat, mu_oob=4.0, seed=SEED, device=dev,
                    )
                    ev = evaluate_2d_synthetic(np.asarray(tr["pred"]), D_sta, D_obs, dt, bmask, fmask, gmask)
                    ev["lam_lat_val"] = float(llat)
                    ev["best_epoch"] = int(tr["best_epoch"])
                    e2_res[mname][f"scale={sc:.2f}"] = ev  # type: ignore[index]
                    print(
                        f"[Suite E2] {skey} {mname:5s} lam/sig={sc:.2f} | snr_blind={ev['snr_blind']:.2f} "
                        f"fault={ev['snr_fault']:.2f} gentle={ev['snr_gentle']:.2f} coh={ev['lat_coh_deep']:.3f}",
                        flush=True,
                    )
            state["e2_lam_lat"][skey] = e2_res  # type: ignore[index]
            _save_atomic(OUT_JSON, state)

        del hqs_ctx

    # =========================================================================
    # E3: 1D Sparse 5-Layer Benchmark (Gao et al. Table I & II alignment)
    # =========================================================================
    for snr_label, snr_val in (("noisefree", None), ("snr_15dB", 15.0)):
        if snr_label in state["e3_sparse_1d"]:
            print(f"[Suite E3] {snr_label}: already cached, skipping.", flush=True)
            continue
        bench = make_sparse_1d_benchmark(q_values=Q_1D_VALUES, snr_db=snr_val, seed=SEED)
        dt, nt = float(bench["dt"]), int(bench["nt"])
        res_snr: Dict[str, Dict[str, Dict[str, float]]] = {}

        for q in Q_1D_VALUES:
            case = bench["cases"][int(q)]  # type: ignore[index]
            d_sta = np.asarray(case["d_sta"], dtype=np.float64)
            d_obs = np.asarray(case["d_obs"], dtype=np.float64)
            L_Q = np.asarray(case["L_Q"], dtype=np.float64)
            Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(q), f_dom=30.0, max_gain=4.0)

            def _eval1d(pred_1d: np.ndarray) -> Dict[str, float]:
                snr, mse = compute_snr_mse(pred_1d, d_sta)
                corr = zero_and_max_lag_corr(pred_1d, d_sta, dt=dt, max_lag_ms=20.0)
                sp = spectral_diagnostics(pred_1d, dt=dt, f_signal_band=(5.0, 80.0), f_oob_band=(85.0, 200.0))
                return {
                    "snr": float(snr),
                    "mse": float(mse),
                    "L0": float(corr["L0"]),
                    "max_r": float(corr["max_r"]),
                    "lag_ms": float(corr["lag_ms"]),
                    "oob_ratio": float(sp["oob_energy_ratio"]),
                    "spec_centroid_hz": float(sp["spec_centroid_hz"]),
                }

            qres: Dict[str, Dict[str, float]] = {}
            qres["Uncomp"] = _eval1d(d_obs)
            qres["ACS"] = _eval1d(acs_inverse_q(d_obs, dt=dt, q_profile=float(q), sigma2=0.02))
            p_aci1, mu_1d = aci_1d_tw_unsupervised(d_obs, L_Q, Tw=Tw)
            qres["ACI_1D_Tw_Unsup"] = _eval1d(p_aci1)
            qres["ACI_1D_Tw_Unsup"]["mu_unsup"] = float(mu_1d)

            D2 = d_obs[:, None]
            z_sl = np.zeros((nt, 1), dtype=np.float32)
            z_co = np.zeros((nt, 1), dtype=np.float32)
            for mname, tk in (("T1_OrigLSTM", "T1_OrigLSTM"), ("T4_X0_1D", "T4_UnrolledProx")):
                tr = train_combo_model(
                    t_key=tk, x_key="X0_None_1D", D_obs=D2, L_Q=L_Q, T_weight=Tw, dt=dt,
                    f_max_hz=85.0, slope=z_sl, coherency=z_co, mode="US",
                    epochs=200, lam_l1=0.002 if snr_val is None else 0.005,
                    mu_l2=0.002 if snr_val is None else 0.01,
                    lam_lat=0.0, mu_oob=2.0 if snr_val is None else 4.0,
                    use_morozov_barrier=(snr_val is not None),
                    post_barrier_patience=40, seed=SEED, device=dev,
                )
                ev = _eval1d(np.asarray(tr["pred"])[:, 0])
                ev["best_epoch"] = int(tr["best_epoch"])
                qres[mname] = ev

            res_snr[f"Q={q}"] = qres
            print(
                f"[Suite E3] {snr_label:9s} Q={q:3d} | Uncomp={qres['Uncomp']['snr']:5.2f} "
                f"ACS={qres['ACS']['snr']:5.2f} ACI1D={qres['ACI_1D_Tw_Unsup']['snr']:5.2f} "
                f"T1_LSTM={qres['T1_OrigLSTM']['snr']:5.2f} T4_X0={qres['T4_X0_1D']['snr']:5.2f}",
                flush=True,
            )

        state["e3_sparse_1d"][snr_label] = res_snr  # type: ignore[index]
        _save_atomic(OUT_JSON, state)

    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    _save_atomic(OUT_JSON, state)
    print(f"[Suite E] COMPLETE in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
