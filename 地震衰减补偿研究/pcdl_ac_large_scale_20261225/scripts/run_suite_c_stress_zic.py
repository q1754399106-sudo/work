"""Suite C: Physical Mismatch & Zero-Inverse-Crime Stress Tests (C1, C2, C3, C4a, C4b).

- C1 (3 seeds): Q-error {-20%, -10%, 0%, +10%, +20%} at Q_true=50, SNR=15 dB + targeted
                T4_SafeRho ablation (rho_min = 0.75 * mu_unsup) alongside untouched 4 T4 champions.
- C2 (3 seeds): Spatially & vertically varying Q(t,x) in [30, 100] with low-Q anomaly, SNR=15 dB,
                exact 25-block L_blocks parity across BOTH classical & neural solvers.
- C3 (3 seeds): Colored band-limited (8-85 Hz) + Student-t heavy-tail + spikes + 45-deg mixed-phase
                wavelet mismatch at Q=50, SNR=10 dB.
- C4a (ZIC):    Official Volve Semi-Synthetic (1 ms -> 4 ms Futterman + real F-11 T2 reflectivity +
                real Inline 10141 structure + real extracted Volve field noise from Inline 10041).
- C4b (3 seeds): Marmousi-II Independent 3-Mechanism GSLS Viscoelastic forward operator vs Wang L_Q.

Checkpoints atomically after EVERY sub-test to results/suite_c_stress_zic.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_oracle,
    aci_2d_dip_tw_unsupervised,
    acs_inverse_q,
)
from datasets import (
    build_volve_semisynthetic_zic_benchmark,
    make_marmousi2_benchmark,
    make_marmousi2_colored_mixedphase_benchmark,
    make_marmousi2_gsls_zic_benchmark,
    make_marmousi2_variable_q_benchmark,
)
from metrics import evaluate_2d_synthetic
from models import precompute_hqs_context
from physics_ops import (
    build_attenuation_matrix,
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device, train_combo_model

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "suite_c_stress_zic.json"
PLOT_NPZ = RESULTS_DIR / "suite_c_plot_data.npz"

SEEDS = (20261224, 20261225, 20261226)
Q_ERR_SCALES = (0.80, 0.90, 1.00, 1.10, 1.20)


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


def _run_standard_suite_on_dataset(
    D_obs: np.ndarray,
    D_sta: np.ndarray,
    L_Q: Optional[np.ndarray],
    Tw: np.ndarray,
    dt: float,
    q_for_acs: object,
    f_max_hz: float,
    bmask: np.ndarray,
    fmask: np.ndarray,
    gmask: np.ndarray,
    seed: int,
    dev,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    f_ref_acs: Optional[float] = None,
    t_offset_acs: float = 0.0,
    include_safe_rho: bool = False,
    include_oracle: bool = True,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (85.0, 200.0),
    probe_idx: int = 399,
    epochs: int = 180,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    slope, coh = estimate_structure_tensor_dip(D_obs)
    res: Dict[str, Dict[str, float]] = {}
    preds_keep: Dict[str, np.ndarray] = {}

    def _ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(
            pred, D_sta, D_obs, dt, bmask, fmask, gmask,
            probe_trace_idx=probe_idx, f_signal_band=f_signal_band, f_oob_band=f_oob_band,
        )

    res["Uncomp"] = _ev(D_obs)
    if L_blocks is None:
        pred_acs = acs_inverse_q(D_obs, dt=dt, q_profile=q_for_acs, sigma2=0.02, f_ref=f_ref_acs, t_offset=t_offset_acs)
    else:
        pred_acs = np.empty_like(D_obs)
        for j0, j1, _ in L_blocks:
            q_col = np.mean(np.asarray(q_for_acs)[:, j0:j1], axis=1)
            pred_acs[:, j0:j1] = acs_inverse_q(D_obs[:, j0:j1], dt=dt, q_profile=q_col, sigma2=0.02)
    res["ACS"] = _ev(pred_acs)

    if L_blocks is None:
        assert L_Q is not None
        pred_aci1, mu1 = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    else:
        pred_aci1 = np.empty_like(D_obs)
        mus = []
        for j0, j1, Lb in L_blocks:
            pb, mb = aci_1d_tw_unsupervised(D_obs[:, j0:j1], Lb, Tw=Tw)
            pred_aci1[:, j0:j1] = pb
            mus.append(mb)
        mu1 = float(np.median(mus))
    res["ACI_1D_Tw_Unsup"] = _ev(pred_aci1)
    res["ACI_1D_Tw_Unsup"]["mu_unsup"] = float(mu1)

    pred_aci2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh, L_blocks=L_blocks)
    res["ACI_2D_Dip_Tw_Unsup"] = _ev(pred_aci2)
    preds_keep["ACI_2D_Dip_Tw_Unsup"] = pred_aci2

    if include_oracle:
        pred_orac, _ = aci_2d_dip_tw_oracle(
            D_obs, D_sta, L_Q, Tw=Tw, slope=slope, coherency=coh, eval_mask=bmask, L_blocks=L_blocks
        )
        res["ACI_2D_Dip_Tw_Oracle"] = _ev(pred_orac)

    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    sigma_est = estimate_noise_sigma(Y_norm)
    lam_lat_val = 0.20 * max(sigma_est, 0.10)
    mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, L_blocks)
    hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, L_blocks=L_blocks, device=dev)

    neural_specs: List[Tuple[str, str, str, float, Optional[float]]] = [
        ("T1_OrigLSTM", "T1_OrigLSTM", "X0_None_1D", 0.0, None),
        ("T4_X0_1D", "T4_UnrolledProx", "X0_None_1D", 0.0, None),
        ("T4_X3_0lat", "T4_UnrolledProx", "X3_LocalAttn", 0.0, None),
        ("T4_X1_lat", "T4_UnrolledProx", "X1_CNN_NoLN", lam_lat_val, None),
        ("T4_X3_lat", "T4_UnrolledProx", "X3_LocalAttn", lam_lat_val, None),
    ]
    if include_safe_rho:
        neural_specs.append(("T4_X3_SafeRho", "T4_UnrolledProx", "X3_LocalAttn", 0.0, 0.75))
        neural_specs.append(("T4_X1_SafeRho", "T4_UnrolledProx", "X1_CNN_NoLN", lam_lat_val, 0.75))

    for mname, tk, xk, llat, rmin_f in neural_specs:
        tr = train_combo_model(
            t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_Q, L_blocks=L_blocks, T_weight=Tw, dt=dt,
            f_max_hz=f_max_hz, slope=slope, coherency=coh, mode="US",
            hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
            rho_init_cached=rho0 if tk == "T4_UnrolledProx" else None,
            mu_unsup_cached=mu_u if tk == "T4_UnrolledProx" else None,
            rho_min_frac=rmin_f, epochs=epochs, lam_lat=llat, mu_oob=4.0, seed=seed, device=dev,
        )
        ev = _ev(np.asarray(tr["pred"]))
        ev["train_s"] = float(tr["train_s"])
        ev["best_epoch"] = int(tr["best_epoch"])
        res[mname] = ev
        if mname in ("T4_X3_0lat", "T4_X1_lat", "T4_X3_SafeRho"):
            preds_keep[mname] = np.asarray(tr["pred"])

    del hqs_ctx
    return res, preds_keep


def main() -> None:
    t0_all = time.perf_counter()
    dev = get_device()
    state: Dict[str, object] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists()
        else {
            "meta": {"seeds": list(SEEDS), "q_err_scales": list(Q_ERR_SCALES)},
            "c1_q_error": {},
            "c2_varq": {},
            "c3_colored_mixedphase": {},
            "c4a_volve_semisynth_zic": {},
            "c4b_gsls_zic": {},
        }
    )
    plot_store: Dict[str, np.ndarray] = {}

    # =========================================================================
    # C1: Q-Error {-20%, -10%, 0%, +10%, +20%} x 3 seeds + T4_SafeRho ablation
    # =========================================================================
    for sc in Q_ERR_SCALES:
        q_est = 50.0 * sc
        qkey = f"qerr_{int(round((sc - 1.0) * 100)):+d}pct"
        if qkey in state["c1_q_error"] and len(state["c1_q_error"][qkey].get("per_seed", {})) == len(SEEDS):  # type: ignore[index]
            print(f"[Suite C1] {qkey}: cached, skipping.", flush=True)
            continue
        per_seed = {}
        L_Q_est = build_attenuation_matrix(nt=1200, dt=0.001, q_profile=q_est)
        Tw_est = build_time_weight(nt=1200, dt=0.001, q_eff=q_est, f_dom=30.0, max_gain=4.0)
        for seed in SEEDS:
            data = make_marmousi2_benchmark(q_const=50.0, snr_db=15.0, seed=seed)
            D_obs = np.asarray(data["D_obs"], dtype=np.float64)
            D_sta = np.asarray(data["D_sta"], dtype=np.float64)
            band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=65.0)
            f_max = float(min(band["f_max_hz"], 85.0))
            sres, _ = _run_standard_suite_on_dataset(
                D_obs, D_sta, L_Q_est, Tw_est, dt=0.001, q_for_acs=q_est, f_max_hz=f_max,
                bmask=np.asarray(data["blind_mask"], dtype=bool),
                fmask=np.asarray(data["fault_mask"], dtype=bool),
                gmask=np.asarray(data["gentle_mask"], dtype=bool),
                seed=seed, dev=dev, include_safe_rho=True, include_oracle=False,
            )
            per_seed[str(seed)] = sres
            print(
                f"[Suite C1] {qkey:11s} seed={seed} | ACI2D={sres['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
                f"T4_X3={sres['T4_X3_0lat']['snr_blind']:.2f} SafeRho_X3={sres['T4_X3_SafeRho']['snr_blind']:.2f} "
                f"T4_X1={sres['T4_X1_lat']['snr_blind']:.2f} SafeRho_X1={sres['T4_X1_SafeRho']['snr_blind']:.2f}",
                flush=True,
            )
        methods = list(per_seed[str(SEEDS[0])].keys())
        agg = {m: _mean_std_across_seeds([per_seed[str(s)][m] for s in SEEDS]) for m in methods}
        state["c1_q_error"][qkey] = {"q_true": 50.0, "q_est": q_est, "per_seed": per_seed, "summary": agg}  # type: ignore[index]
        _save_atomic(OUT_JSON, state)

    # =========================================================================
    # C2: Spatially/Vertically Varying Q(t,x) x 3 seeds (exact L_blocks parity)
    # =========================================================================
    if not state["c2_varq"] or len(state["c2_varq"].get("per_seed", {})) < len(SEEDS):  # type: ignore[union-attr]
        per_seed = {}
        for seed in SEEDS:
            data = make_marmousi2_variable_q_benchmark(snr_db=15.0, seed=seed)
            D_obs = np.asarray(data["D_obs"], dtype=np.float64)
            D_sta = np.asarray(data["D_sta"], dtype=np.float64)
            Tw = build_time_weight(nt=1200, dt=0.001, q_eff=float(data["Q_harm_mean"]), f_dom=30.0, max_gain=4.0)
            band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=65.0)
            f_max = float(min(band["f_max_hz"], 85.0))
            sres, _ = _run_standard_suite_on_dataset(
                D_obs, D_sta, L_Q=None, L_blocks=data["L_blocks"], Tw=Tw, dt=0.001,  # type: ignore[arg-type]
                q_for_acs=data["Q_field"], f_max_hz=f_max,
                bmask=np.asarray(data["blind_mask"], dtype=bool),
                fmask=np.asarray(data["fault_mask"], dtype=bool),
                gmask=np.asarray(data["gentle_mask"], dtype=bool),
                seed=seed, dev=dev, include_safe_rho=False, include_oracle=True,
            )
            per_seed[str(seed)] = sres
            print(
                f"[Suite C2] VarQ seed={seed} | ACI2D={sres['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
                f"Orac={sres['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} "
                f"T4_X3={sres['T4_X3_0lat']['snr_blind']:.2f} T4_X1_lat={sres['T4_X1_lat']['snr_blind']:.2f}",
                flush=True,
            )
        methods = list(per_seed[str(SEEDS[0])].keys())
        agg = {m: _mean_std_across_seeds([per_seed[str(s)][m] for s in SEEDS]) for m in methods}
        state["c2_varq"] = {"per_seed": per_seed, "summary": agg}
        _save_atomic(OUT_JSON, state)

    # =========================================================================
    # C3: Colored Non-Gaussian Noise + 45-deg Mixed-Phase Wavelet Mismatch (3 seeds)
    # =========================================================================
    if not state["c3_colored_mixedphase"] or len(state["c3_colored_mixedphase"].get("per_seed", {})) < len(SEEDS):  # type: ignore[union-attr]
        per_seed = {}
        for seed in SEEDS:
            data = make_marmousi2_colored_mixedphase_benchmark(q_const=50.0, snr_db=10.0, phase_deg=45.0, seed=seed)
            D_obs = np.asarray(data["D_obs"], dtype=np.float64)
            D_sta = np.asarray(data["D_sta"], dtype=np.float64)
            L_Q = np.asarray(data["L_Q"], dtype=np.float64)
            Tw = build_time_weight(nt=1200, dt=0.001, q_eff=50.0, f_dom=30.0, max_gain=4.0)
            band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=65.0)
            f_max = float(min(band["f_max_hz"], 85.0))
            sres, _ = _run_standard_suite_on_dataset(
                D_obs, D_sta, L_Q=L_Q, Tw=Tw, dt=0.001, q_for_acs=50.0, f_max_hz=f_max,
                bmask=np.asarray(data["blind_mask"], dtype=bool),
                fmask=np.asarray(data["fault_mask"], dtype=bool),
                gmask=np.asarray(data["gentle_mask"], dtype=bool),
                seed=seed, dev=dev, include_safe_rho=False, include_oracle=True,
            )
            per_seed[str(seed)] = sres
            print(
                f"[Suite C3] Colored+45deg seed={seed} | ACI2D={sres['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
                f"Orac={sres['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} "
                f"T4_X3={sres['T4_X3_0lat']['snr_blind']:.2f} T4_X1_lat={sres['T4_X1_lat']['snr_blind']:.2f}",
                flush=True,
            )
        methods = list(per_seed[str(SEEDS[0])].keys())
        agg = {m: _mean_std_across_seeds([per_seed[str(s)][m] for s in SEEDS]) for m in methods}
        state["c3_colored_mixedphase"] = {"per_seed": per_seed, "summary": agg}
        _save_atomic(OUT_JSON, state)

    # =========================================================================
    # C4a: Official Volve Semi-Synthetic Zero-Inverse-Crime (1ms Futterman + Real Noise)
    # =========================================================================
    if not state["c4a_volve_semisynth_zic"]:
        print("[Suite C4a] Building official Volve Semi-Synthetic Zero-Inverse-Crime benchmark...", flush=True)
        vs = build_volve_semisynthetic_zic_benchmark(seed=20261225)
        D_obs = np.asarray(vs["D_obs"], dtype=np.float64)
        D_sta = np.asarray(vs["D_sta"], dtype=np.float64)
        L_Q = np.asarray(vs["L_Q"], dtype=np.float64)
        dt = float(vs["dt"])
        Tw = build_time_weight(nt=int(vs["nt"]), dt=dt, q_eff=float(vs["q_harm_mean"]), f_dom=30.0, max_gain=4.0)
        sres, pkeep = _run_standard_suite_on_dataset(
            D_obs, D_sta, L_Q=L_Q, Tw=Tw, dt=dt, q_for_acs=np.asarray(vs["q_profile"]),
            f_max_hz=float(vs["f_max_hz"]),
            bmask=np.asarray(vs["blind_mask"], dtype=bool),
            fmask=np.asarray(vs["fault_mask"], dtype=bool),
            gmask=np.asarray(vs["gentle_mask"], dtype=bool),
            seed=20261225, dev=dev, f_ref_acs=float(vs["f_ref"]), t_offset_acs=1.2,
            include_safe_rho=False, include_oracle=True,
            f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0),
            probe_idx=int(vs["centre_idx"]), epochs=180,
        )
        state["c4a_volve_semisynth_zic"] = {
            "rel_forward_mismatch": float(vs["rel_forward_mismatch"]),
            "f_max_hz": float(vs["f_max_hz"]),
            "results": sres,
        }
        plot_store["c4a__truth"] = D_sta.astype(np.float32)
        plot_store["c4a__obs"] = D_obs.astype(np.float32)
        for pk, arr in pkeep.items():
            plot_store[f"c4a__{pk}"] = arr.astype(np.float32)
        _save_atomic(OUT_JSON, state)
        print(
            f"[Suite C4a] Volve Semi-Synth ZIC (fwd_mismatch={vs['rel_forward_mismatch']*100:.1f}%) | "
            f"Uncomp={sres['Uncomp']['snr_blind']:.2f} ACI2D={sres['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
            f"T4_X3={sres['T4_X3_0lat']['snr_blind']:.2f} T4_X1_lat={sres['T4_X1_lat']['snr_blind']:.2f}",
            flush=True,
        )

    # =========================================================================
    # C4b: Marmousi-II Independent 3-Mechanism GSLS Viscoelastic ZIC (3 seeds)
    # =========================================================================
    if not state["c4b_gsls_zic"] or len(state["c4b_gsls_zic"].get("per_seed", {})) < len(SEEDS):  # type: ignore[union-attr]
        per_seed = {}
        gsls_meta = {}
        for si, seed in enumerate(SEEDS):
            data = make_marmousi2_gsls_zic_benchmark(q_target=50.0, snr_db=15.0, seed=seed)
            gsls_meta = {"rel_forward_mismatch": float(data["rel_forward_mismatch"]), "gsls_diag": data["gsls_diag"]}
            D_obs = np.asarray(data["D_obs"], dtype=np.float64)
            D_sta = np.asarray(data["D_sta"], dtype=np.float64)
            L_Q = np.asarray(data["L_Q"], dtype=np.float64)
            Tw = build_time_weight(nt=1200, dt=0.001, q_eff=50.0, f_dom=30.0, max_gain=4.0)
            band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=65.0)
            f_max = float(min(band["f_max_hz"], 85.0))
            sres, pkeep = _run_standard_suite_on_dataset(
                D_obs, D_sta, L_Q=L_Q, Tw=Tw, dt=0.001, q_for_acs=50.0, f_max_hz=f_max,
                bmask=np.asarray(data["blind_mask"], dtype=bool),
                fmask=np.asarray(data["fault_mask"], dtype=bool),
                gmask=np.asarray(data["gentle_mask"], dtype=bool),
                seed=seed, dev=dev, include_safe_rho=False, include_oracle=True,
            )
            per_seed[str(seed)] = sres
            if si == 0:
                plot_store["c4b__truth"] = D_sta.astype(np.float32)
                plot_store["c4b__obs"] = D_obs.astype(np.float32)
                for pk, arr in pkeep.items():
                    plot_store[f"c4b__{pk}"] = arr.astype(np.float32)
            print(
                f"[Suite C4b] GSLS ZIC seed={seed} (fwd_mismatch={gsls_meta['rel_forward_mismatch']*100:.1f}%) | "
                f"ACI2D={sres['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
                f"Orac={sres['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} "
                f"T4_X3={sres['T4_X3_0lat']['snr_blind']:.2f} T4_X1_lat={sres['T4_X1_lat']['snr_blind']:.2f}",
                flush=True,
            )
        methods = list(per_seed[str(SEEDS[0])].keys())
        agg = {m: _mean_std_across_seeds([per_seed[str(s)][m] for s in SEEDS]) for m in methods}
        state["c4b_gsls_zic"] = {**gsls_meta, "per_seed": per_seed, "summary": agg}
        _save_atomic(OUT_JSON, state)

    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    _save_atomic(OUT_JSON, state)
    if plot_store:
        np.savez_compressed(PLOT_NPZ, **plot_store)
    print(f"[Suite C] COMPLETE in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
