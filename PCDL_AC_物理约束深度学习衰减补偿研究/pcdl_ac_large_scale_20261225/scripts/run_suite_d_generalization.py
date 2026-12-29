"""Suite D: Cross-Section Zero-Shot Generalization (D1) & GPU Latency/VRAM Scaling (D2).

D1: Strictly disjoint Left Half (x=0..679, 680 traces) -> freeze weights -> 0-gradient-step
    ZERO-SHOT inference on unseen Right Half (x=680..1359, 680 traces) at SNR=15 dB & 5 dB (Q=50),
    across 3 independent seeds (20261224, 20261225, 20261226), compared against classical baselines
    and directly trained Right-Half reference models.
D2: Exact RTX 3070 Ti inference latency (ms) and peak GPU VRAM (MB) for nx in {128, 256, 512, 1024, 1360}.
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
from datasets import make_marmousi2_split_benchmark
from metrics import evaluate_2d_synthetic
from models import precompute_hqs_context
from physics_ops import (
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import (
    benchmark_scaling,
    estimate_unsupervised_mu_and_rho,
    get_device,
    infer_zero_shot,
    train_combo_model,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "suite_d_generalization.json"
PLOT_NPZ = RESULTS_DIR / "suite_d_plot_data.npz"

SEEDS = (20261224, 20261225, 20261226)
SNRS = (15.0, 5.0)
Q_CONST = 50.0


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
        else {"meta": {"seeds": list(SEEDS), "snrs_db": list(SNRS), "Q": Q_CONST}, "d1_zero_shot": {}, "d2_scaling": {}}
    )
    plot_store: Dict[str, np.ndarray] = {}

    for snr_db in SNRS:
        skey = f"snr_{int(snr_db)}dB"
        if skey in state["d1_zero_shot"] and len(state["d1_zero_shot"][skey].get("per_seed", {})) == len(SEEDS):  # type: ignore[index]
            print(f"[Suite D1] {skey}: already cached, skipping.", flush=True)
            continue

        per_seed: Dict[str, Dict[str, Dict[str, float]]] = {}
        for si, seed in enumerate(SEEDS):
            split = make_marmousi2_split_benchmark(q_const=Q_CONST, snr_db=snr_db, seed=seed)
            L_sec, R_sec = split["left"], split["right"]
            dt, nt = float(L_sec["dt"]), int(L_sec["nt"])
            L_Q = np.asarray(L_sec["L_Q"], dtype=np.float64)
            Tw = build_time_weight(nt=nt, dt=dt, q_eff=Q_CONST, f_dom=30.0, max_gain=4.0)

            D_obs_L = np.asarray(L_sec["D_obs"], dtype=np.float64)
            D_obs_R = np.asarray(R_sec["D_obs"], dtype=np.float64)
            D_sta_R = np.asarray(R_sec["D_sta"], dtype=np.float64)
            bmask_R = np.asarray(R_sec["blind_mask_all"], dtype=bool)
            fmask_R = np.asarray(R_sec["fault_mask"], dtype=bool)
            gmask_R = np.asarray(R_sec["gentle_mask"], dtype=bool)

            slope_L, coh_L = estimate_structure_tensor_dip(D_obs_L)
            slope_R, coh_R = estimate_structure_tensor_dip(D_obs_R)

            band_L = estimate_coherence_band(D_obs_L, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=65.0)
            f_max_L = float(min(band_L["f_max_hz"], 85.0))
            band_R = estimate_coherence_band(D_obs_R, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=65.0)
            f_max_R = float(min(band_R["f_max_hz"], 85.0))

            sres: Dict[str, Dict[str, float]] = {}

            # Classical baselines on unseen Right Half
            sres["Uncomp"] = evaluate_2d_synthetic(D_obs_R, D_sta_R, D_obs_R, dt, bmask_R, fmask_R, gmask_R, probe_trace_idx=340)
            pred_acs = acs_inverse_q(D_obs_R, dt=dt, q_profile=Q_CONST, sigma2=0.02)
            sres["ACS"] = evaluate_2d_synthetic(pred_acs, D_sta_R, D_obs_R, dt, bmask_R, fmask_R, gmask_R, probe_trace_idx=340)
            pred_aci1, _ = aci_1d_tw_unsupervised(D_obs_R, L_Q, Tw=Tw)
            sres["ACI_1D_Tw_Unsup"] = evaluate_2d_synthetic(pred_aci1, D_sta_R, D_obs_R, dt, bmask_R, fmask_R, gmask_R, probe_trace_idx=340)
            pred_aci2, _ = aci_2d_dip_tw_unsupervised(D_obs_R, L_Q, Tw=Tw, slope=slope_R, coherency=coh_R)
            sres["ACI_2D_Dip_Tw_Unsup"] = evaluate_2d_synthetic(pred_aci2, D_sta_R, D_obs_R, dt, bmask_R, fmask_R, gmask_R, probe_trace_idx=340)
            pred_orac, _ = aci_2d_dip_tw_oracle(D_obs_R, D_sta_R, L_Q, Tw=Tw, slope=slope_R, coherency=coh_R, eval_mask=bmask_R)
            sres["ACI_2D_Dip_Tw_Oracle"] = evaluate_2d_synthetic(pred_orac, D_sta_R, D_obs_R, dt, bmask_R, fmask_R, gmask_R, probe_trace_idx=340)

            # Precompute HQS contexts for Left (train) and Right (zero-shot target)
            scale_L = max(float(np.sqrt(np.mean(D_obs_L ** 2))), 1e-8)
            Y_L = D_obs_L / scale_L
            sigma_L = estimate_noise_sigma(Y_L)
            lam_lat_L = 0.20 * max(sigma_L, 0.10)
            mu_L, rho0_L = estimate_unsupervised_mu_and_rho(Y_L, Tw, L_Q, None)
            hqs_L = precompute_hqs_context(Y_L, Tw, L_Q=L_Q, device=dev)

            scale_R = max(float(np.sqrt(np.mean(D_obs_R ** 2))), 1e-8)
            Y_R = D_obs_R / scale_R
            sigma_R = estimate_noise_sigma(Y_R)
            lam_lat_R = 0.20 * max(sigma_R, 0.10)
            mu_R, rho0_R = estimate_unsupervised_mu_and_rho(Y_R, Tw, L_Q, None)
            hqs_R = precompute_hqs_context(Y_R, Tw, L_Q=L_Q, device=dev)

            zs_specs = [
                ("T1_OrigLSTM_ZS", "T1_OrigLSTM", "X0_None_1D", 0.0),
                ("T4_X0_1D_ZS", "T4_UnrolledProx", "X0_None_1D", 0.0),
                ("T4_X3_0lat_ZS", "T4_UnrolledProx", "X3_LocalAttn", 0.0),
                ("T4_X1_lat_ZS", "T4_UnrolledProx", "X1_CNN_NoLN", lam_lat_L),
                ("T4_X3_lat_ZS", "T4_UnrolledProx", "X3_LocalAttn", lam_lat_L),
            ]
            for mname, tk, xk, llat in zs_specs:
                tr_L = train_combo_model(
                    t_key=tk, x_key=xk, D_obs=D_obs_L, L_Q=L_Q, T_weight=Tw, dt=dt,
                    f_max_hz=f_max_L, slope=slope_L, coherency=coh_L, mode="US",
                    hqs_ctx_cached=hqs_L if tk == "T4_UnrolledProx" else None,
                    rho_init_cached=rho0_L if tk == "T4_UnrolledProx" else None,
                    mu_unsup_cached=mu_L if tk == "T4_UnrolledProx" else None,
                    epochs=180, lam_lat=llat, mu_oob=4.0, return_state=True, seed=seed, device=dev,
                )
                zs = infer_zero_shot(
                    state_dict=tr_L["state_dict"],  # type: ignore[arg-type]
                    model_meta=tr_L["model_meta"],  # type: ignore[arg-type]
                    D_obs=D_obs_R, L_Q=L_Q, T_weight=Tw, slope=slope_R, coherency=coh_R,
                    hqs_ctx_cached=hqs_R if tk == "T4_UnrolledProx" else None, device=dev,
                )
                ev = evaluate_2d_synthetic(np.asarray(zs["pred"]), D_sta_R, D_obs_R, dt, bmask_R, fmask_R, gmask_R, probe_trace_idx=340)
                ev["train_left_s"] = float(tr_L["train_s"])
                ev["zs_infer_s"] = float(zs["infer_s"])
                sres[mname] = ev
                if si == 0 and mname in ("T4_X3_0lat_ZS", "T4_X1_lat_ZS"):
                    plot_store[f"{skey}__{mname}"] = np.asarray(zs["pred"]).astype(np.float32)

            # Direct Right-Half reference models (measures exact zero-shot generalization gap!)
            direct_specs = [
                ("T4_X3_0lat_DirectR", "T4_UnrolledProx", "X3_LocalAttn", 0.0),
                ("T4_X1_lat_DirectR", "T4_UnrolledProx", "X1_CNN_NoLN", lam_lat_R),
            ]
            for mname, tk, xk, llat in direct_specs:
                tr_R = train_combo_model(
                    t_key=tk, x_key=xk, D_obs=D_obs_R, L_Q=L_Q, T_weight=Tw, dt=dt,
                    f_max_hz=f_max_R, slope=slope_R, coherency=coh_R, mode="US",
                    hqs_ctx_cached=hqs_R, rho_init_cached=rho0_R, mu_unsup_cached=mu_R,
                    epochs=180, lam_lat=llat, mu_oob=4.0, seed=seed, device=dev,
                )
                ev = evaluate_2d_synthetic(np.asarray(tr_R["pred"]), D_sta_R, D_obs_R, dt, bmask_R, fmask_R, gmask_R, probe_trace_idx=340)
                ev["train_s"] = float(tr_R["train_s"])
                sres[mname] = ev
                if si == 0 and mname == "T4_X1_lat_DirectR":
                    plot_store[f"{skey}__{mname}"] = np.asarray(tr_R["pred"]).astype(np.float32)

            if si == 0:
                plot_store[f"{skey}__truth_R"] = D_sta_R.astype(np.float32)
                plot_store[f"{skey}__obs_R"] = D_obs_R.astype(np.float32)
                plot_store[f"{skey}__aci2d_R"] = pred_aci2.astype(np.float32)

            del hqs_L, hqs_R
            per_seed[str(seed)] = sres
            print(
                f"[Suite D1] {skey} seed={seed} | ACI2D={sres['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} | "
                f"T4_X3_0lat_ZS={sres['T4_X3_0lat_ZS']['snr_blind']:.2f} (Direct={sres['T4_X3_0lat_DirectR']['snr_blind']:.2f}) | "
                f"T4_X1_lat_ZS={sres['T4_X1_lat_ZS']['snr_blind']:.2f} (Direct={sres['T4_X1_lat_DirectR']['snr_blind']:.2f})",
                flush=True,
            )

        methods = list(per_seed[str(SEEDS[0])].keys())
        agg = {m: _mean_std_across_seeds([per_seed[str(s)][m] for s in SEEDS]) for m in methods}
        state["d1_zero_shot"][skey] = {"per_seed": per_seed, "summary": agg}  # type: ignore[index]
        _save_atomic(OUT_JSON, state)

    # =========================================================================
    # D2: Latency & Peak GPU VRAM Scaling across nx in {128, 256, 512, 1024, 1360}
    # =========================================================================
    if not state["d2_scaling"]:
        print("[Suite D2] Running GPU latency & peak VRAM scaling benchmark...", flush=True)
        for mname, tk, xk in (
            ("T1_OrigLSTM", "T1_OrigLSTM", "X0_None_1D"),
            ("T4_X0_1D", "T4_UnrolledProx", "X0_None_1D"),
            ("T4_X3_0lat", "T4_UnrolledProx", "X3_LocalAttn"),
            ("T4_X1_lat", "T4_UnrolledProx", "X1_CNN_NoLN"),
        ):
            rows = benchmark_scaling(tk, xk, nt=1200, nx_list=(128, 256, 512, 1024, 1360), n_repeats=5, device=dev)
            state["d2_scaling"][mname] = rows  # type: ignore[index]
            last = rows[-1]
            print(f"[Suite D2] {mname:12s} @ nx=1360: {last['median_infer_ms']:.1f} ms, peak VRAM={last['peak_vram_mb']:.1f} MB", flush=True)

    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    _save_atomic(OUT_JSON, state)
    if plot_store:
        np.savez_compressed(PLOT_NPZ, **plot_store)
    print(f"[Suite D] COMPLETE in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
