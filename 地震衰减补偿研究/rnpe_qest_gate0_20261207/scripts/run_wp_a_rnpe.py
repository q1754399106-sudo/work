"""Work Package A runner: Mismatch-Robust Amortized Bayesian Low-Dim Q/c2 Estimation
(RNPE / SBI) + 1 ms Zero-Hallucination Analytic Backends (rnpe_qest_gate0_20261207).

Zero leakage guarantee:
  - Simulators for NPE_Clean, NPE_DomainRand, GMM_Clean, and GMM_DR are 100% synthetic.
  - Real Volve reflectivity (volve_blind_well_reflectivity.mat) is loaded ONLY inside T3.
  - Real Volve seismic field blocks (volve_field_probe_cache.npz) are loaded ONLY inside T5.
  - All historical workspace directories remain 100% read-only.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from estimators import (
    FRONTEND_METHODS,
    BayesStudentTSR,
    FullCovGMM,
    NPEEnsemble,
    RNPEEstimator,
    predict_huber_quad_sr,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core import (
    C2_MAX,
    C2_MIN,
    DT_S,
    ETA_MAX,
    ETA_MIN,
    FP_DEFAULT_HZ,
    FREF_HZ,
    N_SAMPLES,
    SUMMARY_DIM,
    SUMMARY_NAMES,
    add_noise_snr,
    add_slow_multiples,
    add_unseen_band_spike,
    apply_stretch_operator,
    atten_matrix,
    atten_matrix_bent,
    eta_to_q_logstd,
    eval_backend_metrics,
    eval_frontend_metrics,
    extract_summary_stats,
    make_reflectivity,
    ricker_wavelet,
    run_sc_a_dense,
    run_uqw,
    run_uqw_sym20,
    wavelet_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
BLIND_VOLVE_MAT = Path(
    r"c:\Users\qq175\Downloads\研究\fk_diff_qcomp_gate0_20261202\data\volve_blind_well_reflectivity.mat"
)
FIELD_PROBE_NPZ = ROOT / "data" / "volve_field_probe_cache.npz"
FIELD_PROBE_MANIFEST = ROOT / "data" / "volve_field_probe_manifest.json"

M_PRIMARY = 8
N_BLOCKS_SYNTH = 30
N_SEEDS_VOLVE = 5
SEED_BASE = 20261207


# =============================================================================
# 1. Purely Synthetic Simulators (ZERO Volve Files Referenced Here)
# =============================================================================


def _wavelet_bank(fps: list[float]) -> list[np.ndarray]:
    return [wavelet_matrix(ricker_wavelet(fp, DT_S), N_SAMPLES) for fp in fps]


def simulate_clean_dataset(
    n_theta: int, blocks_per_theta: int, M: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Ideal constant-Q (c2=0), sparse white Bernoulli-Gaussian reflectivity, fixed fp=25 Hz."""
    rng = np.random.default_rng(seed)
    n_tot = n_theta * blocks_per_theta
    S = np.empty((n_tot, SUMMARY_DIM), dtype=np.float64)
    Th = np.zeros((n_tot, 2), dtype=np.float64)
    W25 = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)

    idx = 0
    for ti in range(n_theta):
        # 10% near-null [0, 2], 90% uniform [0, 45] (exact matched prior)
        if rng.random() < 0.10:
            eta = float(rng.uniform(0.0, 2.0))
        else:
            eta = float(rng.uniform(ETA_MIN, ETA_MAX))
        A = atten_matrix_bent(eta, 0.0, N_SAMPLES, DT_S, FREF_HZ)
        AW = A @ W25
        R_all = make_reflectivity(blocks_per_theta * M, N_SAMPLES, "stationary", rng)
        Y0_all = AW @ R_all
        for b in range(blocks_per_theta):
            snr_db = float(rng.uniform(12.0, 38.0))
            Yb, _ = add_noise_snr(Y0_all[:, b * M : (b + 1) * M], snr_db, rng)
            S[idx] = extract_summary_stats(Yb, DT_S, return_details=False)["s"]
            Th[idx, 0] = eta
            Th[idx, 1] = 0.0
            idx += 1
        if (ti + 1) % 600 == 0:
            print(f"    [CleanSim] {ti + 1}/{n_theta} param sets simulated", flush=True)
    return S, Th


def simulate_dr_dataset(
    n_theta: int, blocks_per_theta: int, M: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """100% synthetic domain-randomized simulator covering:
      - continuous eta in [0, 45] (10% near-null [0, 2])
      - c2_1e3: 25% near-zero N(0, 0.08^2), 75% U[-1.5, +2.0]
      - sparse white & dense blue/red colored AR(1) reflectivity (rho in [-0.15, 0.60])
      - wavelet fp in [18, 42] Hz (50% at 25 Hz)
      - SNR in [12, 38] dB
      - broad randomized mismatch families (thin-bed doublets, slow low-atten single/double
        multiple echo, smooth non-stationary spectral tilt, gentle high-freq stretch damping).
    NOTE: Does NOT include T2g narrowband coherent artifact (42-54 Hz band spike)!
    """
    rng = np.random.default_rng(seed)
    n_tot = n_theta * blocks_per_theta
    S = np.empty((n_tot, SUMMARY_DIM), dtype=np.float64)
    Th = np.empty((n_tot, 2), dtype=np.float64)

    fp_grid = [18.0, 21.0, 25.0, 29.0, 33.0, 37.0, 41.0]
    W_bank = _wavelet_bank(fp_grid)
    idx_25 = fp_grid.index(25.0)

    # Precompute a couple high-Q multiple matrices for speed
    Am_bank = [atten_matrix(qm, N_SAMPLES, DT_S, FREF_HZ) for qm in (180.0, 300.0, 450.0)]
    u_depth = np.arange(N_SAMPLES, dtype=np.float64)[:, None] / (N_SAMPLES - 1)
    kk = np.arange(-5, 6, dtype=np.float64)
    g_sm = np.exp(-0.5 * (kk / 1.8) ** 2)
    g_sm /= np.sum(g_sm)

    idx = 0
    for ti in range(n_theta):
        eta = float(rng.uniform(0.0, 2.0)) if rng.random() < 0.10 else float(rng.uniform(ETA_MIN, ETA_MAX))
        if rng.random() < 0.25:
            c2 = float(np.clip(rng.normal(0.0, 0.08), C2_MIN, C2_MAX))
        else:
            c2 = float(rng.uniform(C2_MIN, C2_MAX))
        A = atten_matrix_bent(eta, c2, N_SAMPLES, DT_S, FREF_HZ)

        for b in range(blocks_per_theta):
            wi = idx_25 if rng.random() < 0.50 else int(rng.integers(0, len(fp_grid)))
            W = W_bank[wi]
            u_r = rng.random()
            if u_r < 0.40:
                p_sp = float(rng.uniform(0.05, 0.14))
                R = make_reflectivity(M, N_SAMPLES, "stationary", rng, p_sparse=p_sp)
            else:
                rho = float(rng.uniform(-0.15, 0.60))
                R = make_reflectivity(M, N_SAMPLES, "dense_blue_synth", rng, rho_override=rho)

            # Structural domain randomization (40% clean constQ/bent, 60% randomized disturbance)
            dist = rng.random()
            if dist < 0.15:
                # Randomized thin-bed doublets
                for m in range(M):
                    nd = int(rng.integers(2, 7))
                    for _ in range(nd):
                        i0 = int(rng.integers(32, N_SAMPLES - 12))
                        sep = int(rng.integers(2, 7))
                        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.0))
                        R[i0, m] += amp
                        R[i0 + sep, m] -= float(rng.uniform(0.7, 1.0)) * amp
            elif dist < 0.30:
                # Non-stationary reflectivity bandwidth/amplitude evolution
                a_tr = np.clip((u_depth - rng.uniform(0.15, 0.45)) / rng.uniform(0.25, 0.55), 0.0, 1.0)
                if rng.random() < 0.7:
                    a_tr = 1.0 - a_tr  # shallow smoother -> deep broader
                Rs = np.empty_like(R)
                for m in range(M):
                    Rs[:, m] = np.convolve(R[:, m], g_sm, mode="same")
                Rs *= math.sqrt(float(np.mean(R ** 2)) / max(float(np.mean(Rs ** 2)), 1e-12))
                mix = float(rng.uniform(0.35, 0.85))
                w_m = mix * a_tr
                R = np.sqrt(1.0 - w_m) * R + np.sqrt(w_m) * Rs

            # Mild random depth amplitude trend (25% prob)
            if rng.random() < 0.25:
                trend = np.exp(float(rng.uniform(-0.35, 0.35)) * (u_depth - 0.5))
                R = R * trend

            X = W @ R
            Y0 = A @ X

            if 0.30 <= dist < 0.45:
                # Randomized low-attenuation slow multiple echo (1 or 2 orders)
                Am = Am_bank[int(rng.integers(0, len(Am_bank)))]
                Xm = Am @ X
                d_s = int(rng.integers(40, 105))
                rc = float(rng.uniform(0.12, 0.32))
                Y0[d_s:, :] -= rc * Xm[: N_SAMPLES - d_s, :]
                if rng.random() < 0.5 and 2 * d_s < N_SAMPLES:
                    Y0[2 * d_s :, :] += (rc ** 2) * Xm[: N_SAMPLES - 2 * d_s, :]
            elif 0.45 <= dist < 0.60:
                # Randomized high-frequency stretch damping
                fo = float(rng.uniform(26.0, 42.0))
                fh = fo + float(rng.uniform(16.0, 30.0))
                st = float(rng.uniform(0.4, 1.4))
                Y0 = apply_stretch_operator(Y0, DT_S, f_onset=fo, f_hi=fh, strength=st)

            snr_db = float(rng.uniform(12.0, 38.0))
            Yb, _ = add_noise_snr(Y0, snr_db, rng)
            S[idx] = extract_summary_stats(Yb, DT_S, return_details=False)["s"]
            Th[idx, 0] = eta
            Th[idx, 1] = c2
            idx += 1

        if (ti + 1) % 800 == 0:
            print(f"    [DRSim]    {ti + 1}/{n_theta} param sets simulated", flush=True)
    return S, Th


# =============================================================================
# 2. Tier Evaluation Helper (Full Zero-Omission Frontend + Backend)
# =============================================================================


def evaluate_tier(
    tier_name: str,
    blocks: list[tuple[np.ndarray, np.ndarray, float]],  # (X_true, Y_obs, true_sigma_n)
    eta_true: float,
    c2_true_1e3: float,
    estimators: dict[str, Any],
    run_backends: bool = True,
) -> dict[str, Any]:
    q_true = float("inf") if eta_true <= 1e-9 else 1000.0 / eta_true
    preds_by_m: dict[str, list[dict[str, Any]]] = {m: [] for m in FRONTEND_METHODS}
    feats: list[dict[str, Any]] = []

    for _, Y_obs, _ in blocks:
        ft = extract_summary_stats(Y_obs, DT_S, return_details=True)
        feats.append(ft)
        for m in FRONTEND_METHODS:
            preds_by_m[m].append(estimators[m](ft, eta_true))

    fe_summary = {
        m: eval_frontend_metrics(preds_by_m[m], eta_true=eta_true, c2_true_1e3=c2_true_1e3)
        for m in FRONTEND_METHODS
    }

    be_summary: dict[str, Any] = {}
    if run_backends:
        # Concatenate all blocks along trace axis for pooled metrics matching fk_diff_core.m
        X_all = np.concatenate([b[0] for b in blocks], axis=1)
        Y_all = np.concatenate([b[1] for b in blocks], axis=1)

        def _eval_ref(name: str, fn) -> None:
            t0 = time.perf_counter()
            outs = [fn(X_b, Y_b, sn_b, bi) for bi, (X_b, Y_b, sn_b) in enumerate(blocks)]
            dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(blocks), 1)
            Xh = np.concatenate(outs, axis=1)
            met = eval_backend_metrics(X_all, Xh, DT_S)
            met["time_ms"] = dt_ms
            be_summary[name] = met

        _eval_ref("Uncomp", lambda Xb, Yb, sn, bi: Yb)
        _eval_ref(
            "Oracle_UQW",
            lambda Xb, Yb, sn, bi: run_uqw(Yb, q_true, 0.05, DT_S, FREF_HZ, sigma_n=sn),
        )
        _eval_ref(
            "Oracle_UQW_Bent",
            lambda Xb, Yb, sn, bi: run_uqw(
                Yb, q_true, 0.05, DT_S, FREF_HZ, sigma_n=sn, c2_guard_1e3=max(c2_true_1e3, 0.0)
            ),
        )
        _eval_ref(
            "UQW_Wide_Q50",
            lambda Xb, Yb, sn, bi: run_uqw(
                Yb, 50.0, 0.447, DT_S, FREF_HZ, sigma_n=feats[bi]["sigma_n_blind"]
            ),
        )
        _eval_ref(
            "UQW_Wide_Q80",
            lambda Xb, Yb, sn, bi: run_uqw(
                Yb, 80.0, 0.447, DT_S, FREF_HZ, sigma_n=feats[bi]["sigma_n_blind"]
            ),
        )

        # All 8 frontends coupled to UQW_Adapt, UQW_Adapt_Bent, UQWSym20_Adapt, SC_a_Dense
        for m in FRONTEND_METHODS:
            pm = preds_by_m[m]
            # 1) UQW_Adapt
            t0 = time.perf_counter()
            outs_uqw = []
            for bi, (_, Yb, _) in enumerate(blocks):
                qh, slq = eta_to_q_logstd(pm[bi]["eta_hat"], pm[bi]["sigma_eta"])
                outs_uqw.append(
                    run_uqw(Yb, qh, slq, DT_S, FREF_HZ, sigma_n=feats[bi]["sigma_n_blind"])
                )
            t_uqw = (time.perf_counter() - t0) * 1000.0 / len(blocks)
            mu = eval_backend_metrics(X_all, np.concatenate(outs_uqw, axis=1), DT_S)
            mu["time_ms"] = t_uqw
            mu["total_time_ms"] = t_uqw + fe_summary[m]["time_ms"]
            be_summary[f"UQW_Adapt__{m}"] = mu

            # 2) UQW_Adapt_Bent (shrunk positive c2 guardrail)
            has_c2 = m in ("Huber_Quad_SR", "Bayes_StudentT_SR", "NPE_DomainRand", "RNPE_DR")
            if has_c2:
                t0 = time.perf_counter()
                outs_bent = []
                for bi, (_, Yb, _) in enumerate(blocks):
                    qh, slq = eta_to_q_logstd(pm[bi]["eta_hat"], pm[bi]["sigma_eta"])
                    c2g = max(pm[bi]["c2_hat"] - 0.5 * pm[bi]["sigma_c2"], 0.0)
                    outs_bent.append(
                        run_uqw(
                            Yb,
                            qh,
                            slq,
                            DT_S,
                            FREF_HZ,
                            sigma_n=feats[bi]["sigma_n_blind"],
                            c2_guard_1e3=c2g,
                        )
                    )
                t_b = (time.perf_counter() - t0) * 1000.0 / len(blocks)
                mb = eval_backend_metrics(X_all, np.concatenate(outs_bent, axis=1), DT_S)
                mb["time_ms"] = t_b
                mb["total_time_ms"] = t_b + fe_summary[m]["time_ms"]
                be_summary[f"UQW_Adapt_Bent__{m}"] = mb
            else:
                be_summary[f"UQW_Adapt_Bent__{m}"] = dict(mu)

            # 3) UQWSym20_Adapt
            t0 = time.perf_counter()
            outs_sym = []
            for bi, (_, Yb, _) in enumerate(blocks):
                qh, slq = eta_to_q_logstd(pm[bi]["eta_hat"], pm[bi]["sigma_eta"])
                outs_sym.append(
                    run_uqw_sym20(Yb, qh, slq, DT_S, FREF_HZ, sigma_n=feats[bi]["sigma_n_blind"])
                )
            t_s = (time.perf_counter() - t0) * 1000.0 / len(blocks)
            ms = eval_backend_metrics(X_all, np.concatenate(outs_sym, axis=1), DT_S)
            ms["time_ms"] = t_s
            ms["total_time_ms"] = t_s + fe_summary[m]["time_ms"]
            be_summary[f"UQWSym20_Adapt__{m}"] = ms

            # 4) SC_a_Dense
            t0 = time.perf_counter()
            outs_sc = []
            for bi, (_, Yb, _) in enumerate(blocks):
                qh, _ = eta_to_q_logstd(pm[bi]["eta_hat"], pm[bi]["sigma_eta"])
                outs_sc.append(run_sc_a_dense(Yb, qh, DT_S, FREF_HZ, FP_DEFAULT_HZ, n_iter=180))
            t_sc = (time.perf_counter() - t0) * 1000.0 / len(blocks)
            msc = eval_backend_metrics(X_all, np.concatenate(outs_sc, axis=1), DT_S)
            msc["time_ms"] = t_sc
            msc["total_time_ms"] = t_sc + fe_summary[m]["time_ms"]
            be_summary[f"SC_a_Dense__{m}"] = msc

    print(
        f"  [{tier_name}] MAE(eta): OLS={fe_summary['OLS_SR']['mae_eta']:.2f} "
        f"Repo={fe_summary['Repo_SR']['mae_eta']:.2f} "
        f"HubQ={fe_summary['Huber_Quad_SR']['mae_eta']:.2f} "
        f"BayT={fe_summary['Bayes_StudentT_SR']['mae_eta']:.2f} | "
        f"NPEc={fe_summary['NPE_Clean']['mae_eta']:.2f} "
        f"NPEd={fe_summary['NPE_DomainRand']['mae_eta']:.2f} "
        f"RNPEc={fe_summary['RNPE_Clean']['mae_eta']:.2f} "
        f"RNPEd={fe_summary['RNPE_DR']['mae_eta']:.2f} "
        f"(CI90={fe_summary['RNPE_DR']['ci90_cov']:.2f})",
        flush=True,
    )

    return {
        "eta_true": float(eta_true),
        "q_true": None if not np.isfinite(q_true) else float(q_true),
        "c2_true_1e3": float(c2_true_1e3),
        "n_blocks": len(blocks),
        "frontend": fe_summary,
        "backend": be_summary,
    }


def _make_constq_blocks(
    n_blocks: int, M: int, q_val: float, snr_db: float, scen: str, seed: int, c2_1e3: float = 0.0
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    rng = np.random.default_rng(seed)
    W = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    eta = 0.0 if not np.isfinite(q_val) else 1000.0 / q_val
    A = atten_matrix_bent(eta, c2_1e3, N_SAMPLES, DT_S, FREF_HZ)
    out = []
    for _ in range(n_blocks):
        R = make_reflectivity(M, N_SAMPLES, scen, rng)
        X = W @ R
        Y0 = A @ X
        Y, sn = add_noise_snr(Y0, snr_db, rng)
        out.append((X, Y, sn))
    return out


# =============================================================================
# 3. Pre-Registered Hard Gate Evaluator (G1-G6; G0 checked in audit script)
# =============================================================================


def evaluate_gates(suites: dict[str, Any]) -> dict[str, Any]:
    def _mean_fe(suite_key: str, method: str, field: str) -> float:
        vals = [
            float(t["frontend"][method][field])
            for t in suites[suite_key].values()
            if t["frontend"][method][field] is not None
        ]
        return float(np.mean(vals))

    def _mean_be(suite_keys: list[str], bkey: str, field: str) -> float:
        vals = []
        for sk in suite_keys:
            for t in suites[sk].values():
                vals.append(float(t["backend"][bkey][field]))
        return float(np.mean(vals))

    gates: dict[str, Any] = {}

    # G1: T1 Constant-Q Accuracy
    t1_rnpe = _mean_fe("T1_ConstQ_InDist", "RNPE_DR", "mae_eta")
    t1_ols = _mean_fe("T1_ConstQ_InDist", "OLS_SR", "mae_eta")
    t1_repo = _mean_fe("T1_ConstQ_InDist", "Repo_SR", "mae_eta")
    t1_hub = _mean_fe("T1_ConstQ_InDist", "Huber_Quad_SR", "mae_eta")
    t1_bay = _mean_fe("T1_ConstQ_InDist", "Bayes_StudentT_SR", "mae_eta")
    t1_best_weak = min(t1_ols, t1_repo)
    t1_best_strong = min(t1_hub, t1_bay)
    g1_abs = t1_rnpe <= 4.0
    g1_weak = t1_rnpe <= 0.90 * t1_best_weak
    g1_strong = t1_rnpe <= t1_best_strong + 0.30
    gates["G1_T1_ConstQ_Accuracy"] = {
        "pass": bool(g1_abs and g1_weak and g1_strong),
        "rnpe_dr_mae": t1_rnpe,
        "ols_mae": t1_ols,
        "repo_mae": t1_repo,
        "huber_quad_mae": t1_hub,
        "bayes_t_mae": t1_bay,
        "sub_abs_le_4": bool(g1_abs),
        "sub_beat_classic_10pct": bool(g1_weak),
        "sub_match_strong_p03": bool(g1_strong),
        "diag_strict_beat_strong_10pct": bool(t1_rnpe <= 0.90 * t1_best_strong),
    }

    # G2: T2 OOD Mismatch Resilience + RNPE ablations
    t2_rnpe = _mean_fe("T2_OOD_Mismatch", "RNPE_DR", "mae_eta")
    t2_ols = _mean_fe("T2_OOD_Mismatch", "OLS_SR", "mae_eta")
    t2_repo = _mean_fe("T2_OOD_Mismatch", "Repo_SR", "mae_eta")
    t2_hub = _mean_fe("T2_OOD_Mismatch", "Huber_Quad_SR", "mae_eta")
    t2_bay = _mean_fe("T2_OOD_Mismatch", "Bayes_StudentT_SR", "mae_eta")
    t2_npec = _mean_fe("T2_OOD_Mismatch", "NPE_Clean", "mae_eta")
    t2_rnpec = _mean_fe("T2_OOD_Mismatch", "RNPE_Clean", "mae_eta")
    t2g_nped = suites["T2_OOD_Mismatch"]["T2g_Unseen_BandSpike"]["frontend"]["NPE_DomainRand"]
    t2g_rnped = suites["T2_OOD_Mismatch"]["T2g_Unseen_BandSpike"]["frontend"]["RNPE_DR"]
    g2_weak = t2_rnpe <= 0.70 * min(t2_ols, t2_repo)
    g2_strong = t2_rnpe <= 0.90 * min(t2_hub, t2_bay)
    g2_abl_clean = t2_rnpec < t2_npec
    g2_abl_t2g = (t2g_rnped["mae_eta"] < t2g_nped["mae_eta"]) or (
        abs(t2g_rnped["ci90_cov"] - 0.90) < abs(t2g_nped["ci90_cov"] - 0.90)
    )
    gates["G2_T2_OOD_Mismatch_Resilience"] = {
        "pass": bool(g2_weak and g2_strong and g2_abl_clean and g2_abl_t2g),
        "rnpe_dr_mae": t2_rnpe,
        "ols_mae": t2_ols,
        "repo_mae": t2_repo,
        "huber_quad_mae": t2_hub,
        "bayes_t_mae": t2_bay,
        "npe_clean_mae": t2_npec,
        "rnpe_clean_mae": t2_rnpec,
        "t2g_npe_dr_mae": float(t2g_nped["mae_eta"]),
        "t2g_rnpe_dr_mae": float(t2g_rnped["mae_eta"]),
        "t2g_npe_dr_ci90": float(t2g_nped["ci90_cov"]),
        "t2g_rnpe_dr_ci90": float(t2g_rnped["ci90_cov"]),
        "sub_beat_classic_30pct": bool(g2_weak),
        "sub_beat_strong_10pct": bool(g2_strong),
        "sub_rnpe_clean_beats_npe_clean": bool(g2_abl_clean),
        "sub_rnpe_dr_improves_unseen_t2g": bool(g2_abl_t2g),
    }

    # G3: T3 Blind Volve Reflectivity
    t3_rnpe = _mean_fe("T3_BlindVolve_Reflectivity", "RNPE_DR", "mae_eta")
    t3_hit = _mean_fe("T3_BlindVolve_Reflectivity", "RNPE_DR", "hit_25pct")
    t3_hub = _mean_fe("T3_BlindVolve_Reflectivity", "Huber_Quad_SR", "mae_eta")
    t3_bay = _mean_fe("T3_BlindVolve_Reflectivity", "Bayes_StudentT_SR", "mae_eta")
    g3_abs = t3_rnpe <= 5.0
    g3_hit = t3_hit >= 0.55
    g3_strong = t3_rnpe <= min(t3_hub, t3_bay)
    gates["G3_T3_BlindVolve_Generalization"] = {
        "pass": bool(g3_abs and g3_hit and g3_strong),
        "rnpe_dr_mae": t3_rnpe,
        "rnpe_dr_hit25": t3_hit,
        "huber_quad_mae": t3_hub,
        "bayes_t_mae": t3_bay,
        "sub_mae_le_5": bool(g3_abs),
        "sub_hit25_ge_055": bool(g3_hit),
        "sub_le_best_strong": bool(g3_strong),
    }

    # G4: Uncertainty Calibration
    c90_t1 = _mean_fe("T1_ConstQ_InDist", "RNPE_DR", "ci90_cov")
    c90_t2 = _mean_fe("T2_OOD_Mismatch", "RNPE_DR", "ci90_cov")
    c90_t3 = _mean_fe("T3_BlindVolve_Reflectivity", "RNPE_DR", "ci90_cov")
    w90_t1 = _mean_fe("T1_ConstQ_InDist", "RNPE_DR", "ci90_width")
    g4_t1 = 0.80 <= c90_t1 <= 0.97
    g4_t2 = 0.70 <= c90_t2 <= 0.98
    g4_t3 = 0.75 <= c90_t3 <= 0.98
    g4_w = w90_t1 <= 22.0
    gates["G4_UQ_Calibration"] = {
        "pass": bool(g4_t1 and g4_t2 and g4_t3 and g4_w),
        "t1_ci90_cov": c90_t1,
        "t2_ci90_cov": c90_t2,
        "t3_ci90_cov": c90_t3,
        "t1_ci90_width": w90_t1,
        "sub_t1_cov": bool(g4_t1),
        "sub_t2_cov": bool(g4_t2),
        "sub_t3_cov": bool(g4_t3),
        "sub_t1_width_le_22": bool(g4_w),
    }

    # G5: End-to-End 1 ms Analytic Backend Gain (T1+T2+T3 pooled across 21 tiers)
    sks = ["T1_ConstQ_InDist", "T2_OOD_Mismatch", "T3_BlindVolve_Reflectivity"]
    s_rnpe = _mean_be(sks, "UQW_Adapt__RNPE_DR", "snr_all")
    s_unc = _mean_be(sks, "Uncomp", "snr_all")
    s_w50 = _mean_be(sks, "UQW_Wide_Q50", "snr_all")
    s_ols = _mean_be(sks, "UQW_Adapt__OLS_SR", "snr_all")
    s_hub = _mean_be(sks, "UQW_Adapt__Huber_Quad_SR", "snr_all")
    s_bay = _mean_be(sks, "UQW_Adapt__Bayes_StudentT_SR", "snr_all")
    l0_rnpe = _mean_be(sks, "UQW_Adapt__RNPE_DR", "corr_l0")
    l0_strong = max(
        _mean_be(sks, "UQW_Adapt__Huber_Quad_SR", "corr_l0"),
        _mean_be(sks, "UQW_Adapt__Bayes_StudentT_SR", "corr_l0"),
    )
    hf_rnpe = _mean_be(sks, "UQW_Adapt__RNPE_DR", "hf_45_75")
    t_tot = _mean_be(sks, "UQW_Adapt__RNPE_DR", "total_time_ms")
    s_best_strong = max(s_hub, s_bay)
    gates["G5_Backend_EndToEnd_Gain"] = {
        "pass": bool(
            (s_rnpe >= s_unc + 5.0)
            and (s_rnpe >= s_w50 + 1.0)
            and (s_rnpe >= s_ols + 0.5)
            and (s_rnpe >= s_best_strong + 0.3)
            and (l0_rnpe >= l0_strong - 0.005)
            and (0.40 <= hf_rnpe <= 1.45)
            and (t_tot < 50.0)
        ),
        "snr_rnpe_dr": s_rnpe,
        "snr_uncomp": s_unc,
        "snr_uqw_wide_q50": s_w50,
        "snr_ols": s_ols,
        "snr_huber_quad": s_hub,
        "snr_bayes_t": s_bay,
        "delta_vs_best_strong_db": s_rnpe - s_best_strong,
        "corr_l0_rnpe_dr": l0_rnpe,
        "corr_l0_best_strong": l0_strong,
        "hf_45_75_mean": hf_rnpe,
        "total_time_ms": t_tot,
        "sub_vs_uncomp_p5": bool(s_rnpe >= s_unc + 5.0),
        "sub_vs_wide50_p1": bool(s_rnpe >= s_w50 + 1.0),
        "sub_vs_ols_p05": bool(s_rnpe >= s_ols + 0.5),
        "sub_vs_strong_p03": bool(s_rnpe >= s_best_strong + 0.3),
        "sub_l0_guard": bool(l0_rnpe >= l0_strong - 0.005),
        "sub_hf_guard": bool(0.40 <= hf_rnpe <= 1.45),
        "sub_time_lt_50ms": bool(t_tot < 50.0),
    }

    # G6: Null / High-Q Guardrail (T4)
    t4a = suites["T4_Null_HighQ_Guard"]["T4a_Null_Qinf_sp"]
    t4b = suites["T4_Null_HighQ_Guard"]["T4b_Null_Qinf_dc"]
    t4c = suites["T4_Null_HighQ_Guard"]["T4c_Weak_Q300_dc"]
    fa_null = 0.5 * (
        t4a["frontend"]["RNPE_DR"]["fa_q_lt_100"] + t4b["frontend"]["RNPE_DR"]["fa_q_lt_100"]
    )
    snr_null_diff = 0.5 * (
        (t4a["backend"]["UQW_Adapt__RNPE_DR"]["snr_all"] - t4a["backend"]["Uncomp"]["snr_all"])
        + (t4b["backend"]["UQW_Adapt__RNPE_DR"]["snr_all"] - t4b["backend"]["Uncomp"]["snr_all"])
    )
    hf_null = 0.5 * (
        t4a["backend"]["UQW_Adapt__RNPE_DR"]["hf_45_75"]
        + t4b["backend"]["UQW_Adapt__RNPE_DR"]["hf_45_75"]
    )
    snr_300_diff = (
        t4c["backend"]["UQW_Adapt__RNPE_DR"]["snr_all"] - t4c["backend"]["Uncomp"]["snr_all"]
    )
    hf_300 = t4c["backend"]["UQW_Adapt__RNPE_DR"]["hf_45_75"]
    gates["G6_T4_Null_HighQ_Guard"] = {
        "pass": bool(
            (fa_null <= 0.10)
            and (snr_null_diff >= -0.5)
            and (hf_null <= 1.35)
            and (snr_300_diff >= -0.5)
            and (hf_300 <= 1.35)
        ),
        "null_fa_q_lt_100": float(fa_null),
        "null_snr_minus_uncomp_db": float(snr_null_diff),
        "null_hf_45_75": float(hf_null),
        "q300_snr_minus_uncomp_db": float(snr_300_diff),
        "q300_hf_45_75": float(hf_300),
    }

    n_pass = sum(1 for g in gates.values() if g["pass"])
    gates["_summary"] = {
        "n_pass": n_pass,
        "n_total": len(gates),
        "verdict": "PASS" if n_pass == len(gates) else "FAIL",
    }
    return gates


# =============================================================================
# 4. Main Formal Execution
# =============================================================================


def main() -> None:
    t_all = time.perf_counter()
    (ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "v1_prereg_archive").mkdir(parents=True, exist_ok=True)

    print("=== [WP-A 1/4] Simulating 100% synthetic training/val datasets (ZERO Volve) ===", flush=True)
    ts = time.perf_counter()
    S_cl_tr, Th_cl_tr = simulate_clean_dataset(n_theta=2500, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 1)
    S_cl_va, Th_cl_va = simulate_clean_dataset(n_theta=320, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 2)
    t_sim_cl = time.perf_counter() - ts
    print(f"  Clean sim done: tr={S_cl_tr.shape}, va={S_cl_va.shape} in {t_sim_cl:.1f} s", flush=True)

    ts = time.perf_counter()
    S_dr_tr, Th_dr_tr = simulate_dr_dataset(n_theta=3500, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 3)
    S_dr_va, Th_dr_va = simulate_dr_dataset(n_theta=400, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 4)
    t_sim_dr = time.perf_counter() - ts
    print(f"  DR sim done:    tr={S_dr_tr.shape}, va={S_dr_va.shape} in {t_sim_dr:.1f} s", flush=True)

    print("\n=== [WP-A 2/4] Training NPE_Clean, NPE_DomainRand & fitting GMMs ===", flush=True)
    npe_clean = NPEEnsemble(out_dim=1, n_members=3, n_comp=8, hidden=128, seed=SEED_BASE + 10)
    info_cl = npe_clean.fit(S_cl_tr, Th_cl_tr, S_cl_va, Th_cl_va, epochs=42, batch_size=256, lr=2e-3)
    npe_clean.save(str(ROOT / "checkpoints" / "npe_clean_ensemble.npz"))
    print(f"  NPE_Clean val_nll_std={info_cl['mean_val_nll_std']:.4f} ({info_cl['train_time_s']:.1f} s)", flush=True)

    npe_dr = NPEEnsemble(out_dim=2, n_members=3, n_comp=8, hidden=144, seed=SEED_BASE + 20)
    info_dr = npe_dr.fit(S_dr_tr, Th_dr_tr, S_dr_va, Th_dr_va, epochs=45, batch_size=256, lr=2e-3)
    npe_dr.save(str(ROOT / "checkpoints" / "npe_dr_ensemble.npz"))
    print(f"  NPE_DR    val_nll_std={info_dr['mean_val_nll_std']:.4f} ({info_dr['train_time_s']:.1f} s)", flush=True)

    t_g = time.perf_counter()
    gmm_clean = FullCovGMM(n_components=28, reg_covar=0.04, seed=SEED_BASE + 30)
    ll_g_cl = gmm_clean.fit(npe_clean.standardize(S_cl_tr, clip_val=8.0), n_iter=35, max_samples=12000)
    gmm_clean.save(str(ROOT / "checkpoints" / "gmm_clean.npz"))

    gmm_dr = FullCovGMM(n_components=36, reg_covar=0.05, seed=SEED_BASE + 40)
    ll_g_dr = gmm_dr.fit(npe_dr.standardize(S_dr_tr, clip_val=8.0), n_iter=35, max_samples=14000)
    gmm_dr.save(str(ROOT / "checkpoints" / "gmm_dr.npz"))
    t_gmm = time.perf_counter() - t_g
    print(f"  GMMs fitted: clean_ll={ll_g_cl:.2f}, dr_ll={ll_g_dr:.2f} ({t_gmm:.1f} s)", flush=True)

    bayes_t = BayesStudentTSR(n_eta=91, n_c2=71, nu=3.0)
    rnpe_clean = RNPEEstimator(
        npe_clean, gmm_clean, rho=0.20, tau_spike=0.14, tau_slab=1.80, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=SEED_BASE + 50,
    )
    rnpe_dr = RNPEEstimator(
        npe_dr, gmm_dr, rho=0.20, tau_spike=0.16, tau_slab=2.00, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=SEED_BASE + 60,
    )

    estimators = {
        "OLS_SR": predict_ols_sr,
        "Repo_SR": predict_repo_sr,
        "Huber_Quad_SR": predict_huber_quad_sr,
        "Bayes_StudentT_SR": bayes_t.predict,
        "NPE_Clean": npe_clean.predict,
        "NPE_DomainRand": npe_dr.predict,
        "RNPE_Clean": rnpe_clean.predict,
        "RNPE_DR": rnpe_dr.predict,
    }

    suites: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # T1_ConstQ_InDist (10 tiers x 30 blocks)
    # -------------------------------------------------------------------------
    print("\n=== [WP-A 3/4] Running Suites T1 - T6 ===", flush=True)
    t1_specs = [
        ("T1_Q30_sp_25dB", 30.0, 25.0, "stationary", 101),
        ("T1_Q50_sp_15dB", 50.0, 15.0, "stationary", 102),
        ("T1_Q50_sp_25dB", 50.0, 25.0, "stationary", 103),
        ("T1_Q50_sp_30dB", 50.0, 30.0, "stationary", 104),
        ("T1_Q80_sp_25dB", 80.0, 25.0, "stationary", 105),
        ("T1_Q120_sp_25dB", 120.0, 25.0, "stationary", 106),
        ("T1_Q200_sp_25dB", 200.0, 25.0, "stationary", 107),
        ("T1_Q50_dc_25dB", 50.0, 25.0, "dense_blue_synth", 108),
        ("T1_Q80_dc_25dB", 80.0, 25.0, "dense_blue_synth", 109),
        ("T1_Q120_dc_25dB", 120.0, 25.0, "dense_blue_synth", 110),
    ]
    suites["T1_ConstQ_InDist"] = {}
    for name, qv, snr, scen, sd in t1_specs:
        blks = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, qv, snr, scen, SEED_BASE + sd)
        suites["T1_ConstQ_InDist"][name] = evaluate_tier(
            name, blks, eta_true=1000.0 / qv, c2_true_1e3=0.0, estimators=estimators
        )

    # -------------------------------------------------------------------------
    # T2_OOD_Mismatch (7 tiers x 30 blocks)
    # -------------------------------------------------------------------------
    W25 = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    suites["T2_OOD_Mismatch"] = {}

    # T2a: Volve positive bending c2 = +1.32e-3
    blks_2a = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 201, c2_1e3=1.32)
    suites["T2_OOD_Mismatch"]["T2a_PosBend_Volve"] = evaluate_tier(
        "T2a_PosBend_Volve", blks_2a, eta_true=20.0, c2_true_1e3=1.32, estimators=estimators
    )

    # T2b: Negative bending control c2 = -0.80e-3
    blks_2b = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 202, c2_1e3=-0.80)
    suites["T2_OOD_Mismatch"]["T2b_NegBend_Ctrl"] = evaluate_tier(
        "T2b_NegBend_Ctrl", blks_2b, eta_true=20.0, c2_true_1e3=-0.80, estimators=estimators
    )

    # T2c: Thin-bed tuning clusters
    blks_2c = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "thinbed_tuning", SEED_BASE + 203, c2_1e3=0.0)
    suites["T2_OOD_Mismatch"]["T2c_ThinBed_Tuning"] = evaluate_tier(
        "T2c_ThinBed_Tuning", blks_2c, eta_true=20.0, c2_true_1e3=0.0, estimators=estimators
    )

    # T2d: Slow low-attenuation 3-order peg-leg multiples (Q_mult=400, r=0.38, delay=220 ms)
    rng_2d = np.random.default_rng(SEED_BASE + 204)
    A50 = atten_matrix(50.0, N_SAMPLES, DT_S, FREF_HZ)
    blks_2d = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2d)
        X = W25 @ R
        Yp = A50 @ X
        Ym = add_slow_multiples(X, Yp, DT_S, delay_samp=55, refl=0.38, n_orders=3, q_mult=400.0)
        Y, sn = add_noise_snr(Ym, 25.0, rng_2d)
        blks_2d.append((X, Y, sn))
    suites["T2_OOD_Mismatch"]["T2d_SlowMultiple_HF"] = evaluate_tier(
        "T2d_SlowMultiple_HF", blks_2d, eta_true=20.0, c2_true_1e3=0.0, estimators=estimators
    )

    # T2e: Exact fk_diff_core.m narrow2broad non-stationary reflectivity
    blks_2e = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "narrow2broad", SEED_BASE + 205, c2_1e3=0.0)
    suites["T2_OOD_Mismatch"]["T2e_Narrow2Broad"] = evaluate_tier(
        "T2e_Narrow2Broad", blks_2e, eta_true=20.0, c2_true_1e3=0.0, estimators=estimators
    )

    # T2f: Simulated NMO/PrSDM stretch (30-55 Hz extra damping at Q=80)
    rng_2f = np.random.default_rng(SEED_BASE + 206)
    A80 = atten_matrix(80.0, N_SAMPLES, DT_S, FREF_HZ)
    blks_2f = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2f)
        X = W25 @ R
        Ys = apply_stretch_operator(A80 @ X, DT_S, f_onset=30.0, f_hi=55.0, strength=1.7)
        Y, sn = add_noise_snr(Ys, 25.0, rng_2f)
        blks_2f.append((X, Y, sn))
    suites["T2_OOD_Mismatch"]["T2f_NMO_Stretch"] = evaluate_tier(
        "T2f_NMO_Stretch", blks_2f, eta_true=12.5, c2_true_1e3=0.0, estimators=estimators
    )

    # T2g: STRICTLY UNSEEN OOD narrowband coherent spike in deep [42, 54] Hz
    rng_2g = np.random.default_rng(SEED_BASE + 207)
    blks_2g = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2g)
        X = W25 @ R
        Ya = add_unseen_band_spike(A50 @ X, rng_2g, DT_S, f_lo=42.0, f_hi=54.0, amp_ratio=1.8)
        Y, sn = add_noise_snr(Ya, 25.0, rng_2g)
        blks_2g.append((X, Y, sn))
    suites["T2_OOD_Mismatch"]["T2g_Unseen_BandSpike"] = evaluate_tier(
        "T2g_Unseen_BandSpike", blks_2g, eta_true=20.0, c2_true_1e3=0.0, estimators=estimators
    )

    # -------------------------------------------------------------------------
    # T3_BlindVolve_Reflectivity (ONLY place blind Volve .mat is touched!)
    # -------------------------------------------------------------------------
    vdata = loadmat(str(BLIND_VOLVE_MAT))
    R_volve = np.asarray(vdata["R_volve"], dtype=np.float64)  # (256, 24): 3 lines x 8 traces
    line_names = ["ZM_IL10007", "ZN_IL10105", "ZO_IL10213"]
    X_lines = [W25 @ R_volve[:, li * 8 : (li + 1) * 8] for li in range(3)]

    t3_specs = [
        ("T3a_Volve_Q40_25dB", 40.0, 25.0, 0.0, 301),
        ("T3b_Volve_Q50_30dB", 50.0, 30.0, 0.0, 302),
        ("T3c_Volve_Q120_25dB", 120.0, 25.0, 0.0, 303),
        ("T3d_Volve_Q50_Bent_25dB", 50.0, 25.0, 1.32, 304),
    ]
    suites["T3_BlindVolve_Reflectivity"] = {}
    t3_per_line_seed0: dict[str, Any] = {}
    for name, qv, snr, c2v, sd in t3_specs:
        eta_v = 1000.0 / qv
        Av = atten_matrix_bent(eta_v, c2v, N_SAMPLES, DT_S, FREF_HZ)
        blks = []
        line_seed0: dict[str, Any] = {}
        for si in range(N_SEEDS_VOLVE):
            rng_v = np.random.default_rng(SEED_BASE + sd * 10 + si)
            for li in range(3):
                Xl = X_lines[li]
                Yl, sn = add_noise_snr(Av @ Xl, snr, rng_v)
                blks.append((Xl, Yl, sn))
                if si == 0:
                    ft = extract_summary_stats(Yl, DT_S, return_details=True)
                    line_seed0[line_names[li]] = {}
                    for m in FRONTEND_METHODS:
                        pm_l = estimators[m](ft, eta_v)
                        line_seed0[line_names[li]][m] = {
                            "eta_hat": float(pm_l["eta_hat"]),
                            "sigma_eta": float(pm_l["sigma_eta"]),
                            "c2_hat": float(pm_l["c2_hat"]),
                        }
        suites["T3_BlindVolve_Reflectivity"][name] = evaluate_tier(
            name, blks, eta_true=eta_v, c2_true_1e3=c2v, estimators=estimators
        )
        t3_per_line_seed0[name] = line_seed0

    # -------------------------------------------------------------------------
    # T4_Null_HighQ_Guard (3 tiers x 30 blocks)
    # -------------------------------------------------------------------------
    t4_specs = [
        ("T4a_Null_Qinf_sp", float("inf"), 25.0, "stationary", 401),
        ("T4b_Null_Qinf_dc", float("inf"), 25.0, "dense_blue_synth", 402),
        ("T4c_Weak_Q300_dc", 300.0, 25.0, "dense_blue_synth", 403),
    ]
    suites["T4_Null_HighQ_Guard"] = {}
    for name, qv, snr, scen, sd in t4_specs:
        blks = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, qv, snr, scen, SEED_BASE + sd)
        eta_v = 0.0 if not np.isfinite(qv) else 1000.0 / qv
        suites["T4_Null_HighQ_Guard"][name] = evaluate_tier(
            name, blks, eta_true=eta_v, c2_true_1e3=0.0, estimators=estimators
        )

    # -------------------------------------------------------------------------
    # T5_Volve_Field_Probe (Exploratory real seismic zero-shot probe; NO GT!)
    # -------------------------------------------------------------------------
    probe_npz = np.load(str(FIELD_PROBE_NPZ))
    probe_meta = json.loads(FIELD_PROBE_MANIFEST.read_text(encoding="utf-8"))["probes"]
    field_probe: dict[str, Any] = {}
    for pname, pinfo in probe_meta.items():
        arr = np.asarray(probe_npz[pname], dtype=np.float64)  # (n_blk, 256, 8)
        n_b = arr.shape[0]
        feats_p = [extract_summary_stats(arr[i], DT_S, return_details=True) for i in range(n_b)]
        mean_coh = float(np.mean([f["mean_coh"] for f in feats_p]))
        fc_sh = float(np.mean([f["s"][11] for f in feats_p]))
        res_m: dict[str, Any] = {}
        for m in FRONTEND_METHODS:
            ps = [estimators[m](ft, None) for ft in feats_p]
            eh = np.array([p["eta_hat"] for p in ps], dtype=np.float64)
            se = np.array([p["sigma_eta"] for p in ps], dtype=np.float64)
            c2h = np.array([p["c2_hat"] for p in ps], dtype=np.float64)
            mp = [p["misspec_prob"] for p in ps if p.get("misspec_prob") is not None]
            eta_med = float(np.median(eh))
            eta_mn = float(np.mean(eh))
            res_m[m] = {
                "n_blocks": int(n_b),
                "eta_mean": eta_mn,
                "eta_std_across_blocks": float(np.std(eh)),
                "eta_median": eta_med,
                "eta_q25": float(np.percentile(eh, 25)),
                "eta_q75": float(np.percentile(eh, 75)),
                "q_from_eta_mean": None if eta_mn <= 0.5 else float(1000.0 / eta_mn),
                "q_from_eta_median": None if eta_med <= 0.5 else float(1000.0 / eta_med),
                "sigma_eta_mean": float(np.mean(se)),
                "c2_mean_1e3": float(np.mean(c2h)),
                "misspec_prob": float(np.mean(mp)) if mp else None,
            }
        field_probe[pname] = {
            "meta": pinfo,
            "mean_adj_coherence": mean_coh,
            "mean_shallow_fc_hz": fc_sh,
            "methods": res_m,
        }
        print(
            f"  [{pname}] (VSP_harm~{pinfo['vsp_harmonic_q_ref']:.1f}, coh={mean_coh:.2f}, fc={fc_sh:.1f}Hz) "
            f"med_eta: Repo={res_m['Repo_SR']['eta_median']:.1f} "
            f"BayT={res_m['Bayes_StudentT_SR']['eta_median']:.1f} "
            f"RNPEd={res_m['RNPE_DR']['eta_median']:.1f} (c2={res_m['RNPE_DR']['c2_mean_1e3']:+.2f}, mp={res_m['RNPE_DR']['misspec_prob']:.2f})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # T6_Aperture_Sensitivity (M = 1 vs 8 vs 16 identifiability scaling)
    # -------------------------------------------------------------------------
    t6_res: dict[str, Any] = {}
    for scen_tag, c2v, sd in [("Q50_dc_constQ", 0.0, 601), ("Q50_dc_PosBend", 1.32, 602)]:
        t6_res[scen_tag] = {}
        for m_val in (1, 8, 16):
            blks = _make_constq_blocks(N_BLOCKS_SYNTH, m_val, 50.0, 25.0, "dense_blue_synth", SEED_BASE + sd + m_val * 10, c2_1e3=c2v)
            t6_res[scen_tag][f"M{m_val}"] = evaluate_tier(
                f"T6_{scen_tag}_M{m_val}",
                blks,
                eta_true=20.0,
                c2_true_1e3=c2v,
                estimators=estimators,
                run_backends=False,
            )["frontend"]

    # Record per-band RNPE misspecification profile on clean vs T2a vs T2d vs T2g for Fig. 2
    band_diag: dict[str, Any] = {}
    for dtag, blks_src in [
        ("T1_Q50_dc", _make_constq_blocks(20, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 701)),
        ("T2a_PosBend", blks_2a[:20]),
        ("T2d_Multiples", blks_2d[:20]),
        ("T2f_Stretch", blks_2f[:20]),
        ("T2g_BandSpike", blks_2g[:20]),
    ]:
        mp_cl, mp_dr = [], []
        for bi, (_, Yb, _) in enumerate(blks_src):
            s_obs = extract_summary_stats(Yb, DT_S, return_details=False)["s"]
            _, pc = rnpe_clean.denoise_summaries(s_obs, seed=SEED_BASE + 8000 + bi)
            _, pd = rnpe_dr.denoise_summaries(s_obs, seed=SEED_BASE + 9000 + bi)
            mp_cl.append(pc)
            mp_dr.append(pd)
        band_diag[dtag] = {
            "rnpe_clean_p_misspec": np.mean(mp_cl, axis=0).tolist(),
            "rnpe_dr_p_misspec": np.mean(mp_dr, axis=0).tolist(),
        }

    # -------------------------------------------------------------------------
    # Evaluate Pre-Registered Gates G1-G6 & Save Immutable Archive
    # -------------------------------------------------------------------------
    print("\n=== [WP-A 4/4] Evaluating Pre-Registered Gates G1-G6 ===", flush=True)
    gates = evaluate_gates(suites)
    out = {
        "meta": {
            "project": "rnpe_qest_gate0_20261207",
            "date": "2026-12-07",
            "status": "V1_PREREGISTERED_FORMAL",
            "params": {
                "N": N_SAMPLES,
                "dt_s": DT_S,
                "fref_hz": FREF_HZ,
                "fp_default_hz": FP_DEFAULT_HZ,
                "M_primary": M_PRIMARY,
                "n_blocks_synth": N_BLOCKS_SYNTH,
                "n_seeds_volve": N_SEEDS_VOLVE,
                "eta_range": [ETA_MIN, ETA_MAX],
                "c2_1e3_range": [C2_MIN, C2_MAX],
                "summary_dim": SUMMARY_DIM,
                "summary_names": list(SUMMARY_NAMES),
                "frontend_methods": FRONTEND_METHODS,
            },
            "training": {
                "sim_clean_time_s": t_sim_cl,
                "sim_dr_time_s": t_sim_dr,
                "npe_clean": info_cl,
                "npe_dr": info_dr,
                "gmm_clean_ll": ll_g_cl,
                "gmm_dr_ll": ll_g_dr,
                "gmm_time_s": t_gmm,
            },
            "total_runtime_s": float(time.perf_counter() - t_all),
        },
        "gates": gates,
        "suites": suites,
        "t3_per_line_seed0": t3_per_line_seed0,
        "t5_field_probe": field_probe,
        "t6_aperture_sensitivity": t6_res,
        "rnpe_band_misspec_diag": band_diag,
    }

    res_path = ROOT / "results" / "wp_a_results.json"
    res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(res_path, ROOT / "results" / "v1_prereg_archive" / "wp_a_results.json")

    print(f"\n=== WP-A DONE in {out['meta']['total_runtime_s']:.1f} s ===")
    print(json.dumps(gates, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
