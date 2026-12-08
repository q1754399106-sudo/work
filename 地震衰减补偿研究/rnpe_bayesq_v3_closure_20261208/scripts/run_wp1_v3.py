"""WP-1 formal pre-registered runner for rnpe_bayesq_v3_closure_20261208.

Strict zero-leakage guarantees (AST-audited by tests/test_v3_suite.py):
  - simulate_clean_v3 & simulate_dr_v3 are 100% synthetic (ZERO Volve / SEGY / VSP).
  - High-cut filters (T2h1/T2h2/T2h3) & narrowband spikes (T2g) NEVER enter training!
  - Real Volve reflectivity (.mat) is loaded ONLY inside T3_BlindVolve.
  - Real Volve field probe cache (.npz) is loaded ONLY inside T5_Volve_Field_Probe.
  - Historical v1 & v2 checkpoints are loaded 100% READ-ONLY without mutation.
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

from estimators_v3 import (
    FRONTEND_METHODS_V3,
    BayesStudentTSRv3,
    FullCovGMM,
    NPEEnsemble,
    RNPEEstimator,
    predict_huber_quad_sr,
    predict_huber_quad_sr_v3,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core_v3 import (
    C2_MAX,
    C2_MIN,
    DT_S,
    ETA_MAX,
    ETA_MIN,
    FP_DEFAULT_HZ,
    FREF_HZ,
    GATE_MODES_V3,
    N_SAMPLES,
    SUMMARY_DIM,
    SUMMARY_NAMES_V3,
    add_noise_snr,
    add_slow_multiples,
    add_unseen_band_spike,
    apply_highcut_filter,
    apply_null_gate_v3,
    apply_stretch_operator,
    atten_matrix,
    atten_matrix_bent,
    eval_backend_metrics,
    eval_frontend_metrics,
    extract_summary_stats_v1,
    extract_summary_stats_v2,
    extract_summary_stats_v3,
    make_reflectivity,
    ricker_wavelet,
    run_sc_a_dense,
    run_uqw,
    run_uqw_sym20,
    wavelet_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent

V1_CKPT_DIR = WORKSPACE / "rnpe_qest_gate0_20261207" / "checkpoints"
V2_CKPT_DIR = WORKSPACE / "bayes_q_rtm_coupling_20261207" / "checkpoints"
BLIND_VOLVE_MAT = WORKSPACE / "fk_diff_qcomp_gate0_20261202" / "data" / "volve_blind_well_reflectivity.mat"
FIELD_PROBE_NPZ = WORKSPACE / "rnpe_qest_gate0_20261207" / "data" / "volve_field_probe_cache.npz"
FIELD_PROBE_MANIFEST = WORKSPACE / "rnpe_qest_gate0_20261207" / "data" / "volve_field_probe_manifest.json"

M_PRIMARY = 8
N_BLOCKS_SYNTH = 30
N_SEEDS_VOLVE = 5
# Exact same test-suite seed base as rnpe_qest_gate0_20261207 & bayes_q_rtm_coupling_20261207
# for 100% paired trace-for-trace benchmarking across v1, v2, and v3!
SEED_BASE = 20261207
TRAIN_SEED_BASE = 20261208

V1_FEAT_METHODS = {
    "OLS_SR",
    "Repo_SR",
    "Huber_Quad_SR_v1",
    "Bayes_StudentT_SR_v1",
    "NPE_DR_v1",
    "RNPE_DR_v1",
}
V2_FEAT_METHODS = {
    "Bayes_StudentT_SR_v2",
    "NPE_DR_v2",
    "RNPE_DR_v2",
}
C2_CAPABLE_METHODS = {
    "Huber_Quad_SR_v1",
    "Bayes_StudentT_SR_v1",
    "NPE_DR_v1",
    "RNPE_DR_v1",
    "Bayes_StudentT_SR_v2",
    "NPE_DR_v2",
    "RNPE_DR_v2",
    "Huber_Quad_SR_v3_tight",
    "Bayes_StudentT_SR_v3_tight",
    "Bayes_StudentT_SR_v3_ht",
    "Bayes_StudentT_SR_v3_ss",
    "NPE_DR_v3",
    "RNPE_DR_v3",
}


# =============================================================================
# 1. 100% Synthetic Zero-Leakage v3 Simulators
#    (ZERO Volve / SEGY / VSP, ZERO High-Cut, ZERO Band-Spike!)
# =============================================================================


def _wavelet_bank(fps: list[float]) -> list[np.ndarray]:
    return [wavelet_matrix(ricker_wavelet(fp, DT_S), N_SAMPLES) for fp in fps]


def simulate_clean_v3(
    n_theta: int, blocks_per_theta: int, M: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """1-param clean constant-Q synthetic simulator with v3 summary stats
    (uncentered alpha_b + bw_shift + cliff-aware bounded SNR).
    """
    rng = np.random.default_rng(seed)
    n_tot = n_theta * blocks_per_theta
    S = np.empty((n_tot, SUMMARY_DIM), dtype=np.float64)
    Th = np.zeros((n_tot, 2), dtype=np.float64)
    W25 = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    u_depth = np.arange(N_SAMPLES, dtype=np.float64)[:, None] / (N_SAMPLES - 1)

    idx = 0
    for ti in range(n_theta):
        eta = float(rng.uniform(0.0, 2.0)) if rng.random() < 0.12 else float(rng.uniform(ETA_MIN, ETA_MAX))
        A = atten_matrix_bent(eta, 0.0, N_SAMPLES, DT_S, FREF_HZ)
        AW = A @ W25
        R_all = make_reflectivity(blocks_per_theta * M, N_SAMPLES, "stationary", rng)
        for b in range(blocks_per_theta):
            Rb = R_all[:, b * M : (b + 1) * M]
            # Mild stationary gain fluctuation (tight intercept regime)
            if rng.random() < 0.40:
                g = float(np.clip(rng.normal(0.0, 0.30), -0.9, 0.9))
                Rb = Rb * np.exp(g * (u_depth - 0.5))
            Y0 = AW @ Rb
            snr_db = float(rng.uniform(12.0, 38.0))
            Yb, _ = add_noise_snr(Y0, snr_db, rng)
            S[idx] = extract_summary_stats_v3(Yb, DT_S, return_details=False)["s"]
            Th[idx, 0] = eta
            idx += 1
        if (ti + 1) % 400 == 0:
            print(f"    [CleanSim_v3] {ti + 1}/{n_theta} param sets", flush=True)
    return S, Th


def simulate_dr_v3(
    n_theta: int, blocks_per_theta: int, M: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """2-param domain-randomized synthetic simulator for v3:
      - Uncentered alpha_b + bw_shift + cliff-aware bounded SNR (SNR_CAP_V3=200)
      - Spike-and-slab depth amplitude gain prior:
          75% tight Gaussian g ~ N(0, 0.35^2) preserving (a0, eta, c2) identifiability!
          25% sparse jump g ~ U[-1.4, +1.4] covering occasional non-stationary reflection steps
      - Generic thin-bed doublets, smooth spectral tilt, slow multiples, NMO stretch
      - STRICTLY EXCLUDES: high-cut filters (T2h1/T2h2/T2h3), narrowband spikes (T2g), Volve!
    """
    rng = np.random.default_rng(seed)
    n_tot = n_theta * blocks_per_theta
    S = np.empty((n_tot, SUMMARY_DIM), dtype=np.float64)
    Th = np.empty((n_tot, 2), dtype=np.float64)

    fp_grid = [18.0, 21.0, 25.0, 29.0, 33.0, 37.0, 41.0]
    W_bank = _wavelet_bank(fp_grid)
    idx_25 = fp_grid.index(25.0)
    Am_bank = [atten_matrix(qm, N_SAMPLES, DT_S, FREF_HZ) for qm in (180.0, 300.0, 450.0)]
    u_depth = np.arange(N_SAMPLES, dtype=np.float64)[:, None] / (N_SAMPLES - 1)
    kk = np.arange(-5, 6, dtype=np.float64)
    g_sm = np.exp(-0.5 * (kk / 1.8) ** 2)
    g_sm /= np.sum(g_sm)

    idx = 0
    for ti in range(n_theta):
        eta = float(rng.uniform(0.0, 2.0)) if rng.random() < 0.12 else float(rng.uniform(ETA_MIN, ETA_MAX))
        if rng.random() < 0.25:
            c2 = float(np.clip(rng.normal(0.0, 0.08), C2_MIN, C2_MAX))
        else:
            c2 = float(rng.uniform(C2_MIN, C2_MAX))
        A = atten_matrix_bent(eta, c2, N_SAMPLES, DT_S, FREF_HZ)

        for _ in range(blocks_per_theta):
            wi = idx_25 if rng.random() < 0.50 else int(rng.integers(0, len(fp_grid)))
            W = W_bank[wi]
            if rng.random() < 0.40:
                R = make_reflectivity(M, N_SAMPLES, "stationary", rng, p_sparse=float(rng.uniform(0.05, 0.14)))
            else:
                R = make_reflectivity(M, N_SAMPLES, "dense_blue_synth", rng, rho_override=float(rng.uniform(-0.15, 0.60)))

            dist = rng.random()
            if dist < 0.20:
                # Generic thin-bed opposite-polarity doublets across varying depths
                for m in range(M):
                    nd = int(rng.integers(2, 9))
                    z_start = int(rng.integers(24, N_SAMPLES // 2))
                    for _ in range(nd):
                        i0 = int(rng.integers(z_start, N_SAMPLES - 12))
                        sep = int(rng.integers(2, 7))
                        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.35))
                        R[i0, m] += amp
                        R[i0 + sep, m] -= float(rng.uniform(0.75, 1.0)) * amp
            elif dist < 0.34:
                a_tr = np.clip((u_depth - rng.uniform(0.15, 0.45)) / rng.uniform(0.25, 0.55), 0.0, 1.0)
                if rng.random() < 0.7:
                    a_tr = 1.0 - a_tr
                Rs = np.empty_like(R)
                for m in range(M):
                    Rs[:, m] = np.convolve(R[:, m], g_sm, mode="same")
                Rs *= math.sqrt(float(np.mean(R ** 2)) / max(float(np.mean(Rs ** 2)), 1e-12))
                w_m = float(rng.uniform(0.35, 0.85)) * a_tr
                R = np.sqrt(1.0 - w_m) * R + np.sqrt(w_m) * Rs

            # Fix-B mixture depth gain: 75% tight N(0, 0.35^2) + 25% sparse jump U[-1.4, +1.4]
            if rng.random() < 0.75:
                g = float(np.clip(rng.normal(0.0, 0.35), -1.0, 1.0))
            else:
                g = float(rng.uniform(-1.4, 1.4))
            R = R * np.exp(g * (u_depth - 0.5))

            X = W @ R
            Y0 = A @ X

            if 0.34 <= dist < 0.48:
                Am = Am_bank[int(rng.integers(0, len(Am_bank)))]
                Xm = Am @ X
                d_s = int(rng.integers(40, 105))
                rc = float(rng.uniform(0.12, 0.32))
                Y0[d_s:, :] -= rc * Xm[: N_SAMPLES - d_s, :]
                if rng.random() < 0.5 and 2 * d_s < N_SAMPLES:
                    Y0[2 * d_s :, :] += (rc ** 2) * Xm[: N_SAMPLES - 2 * d_s, :]
            elif 0.48 <= dist < 0.62:
                fo = float(rng.uniform(26.0, 42.0))
                fh = fo + float(rng.uniform(16.0, 30.0))
                Y0 = apply_stretch_operator(Y0, DT_S, f_onset=fo, f_hi=fh, strength=float(rng.uniform(0.4, 1.4)))

            snr_db = float(rng.uniform(12.0, 38.0))
            Yb, _ = add_noise_snr(Y0, snr_db, rng)
            S[idx] = extract_summary_stats_v3(Yb, DT_S, return_details=False)["s"]
            Th[idx, 0] = eta
            Th[idx, 1] = c2
            idx += 1

        if (ti + 1) % 500 == 0:
            print(f"    [DRSim_v3]    {ti + 1}/{n_theta} param sets", flush=True)
    return S, Th


def _make_constq_blocks(
    n_blocks: int, M: int, q_val: float, snr_db: float, scen: str, seed: int, c2_1e3: float = 0.0
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    rng = np.random.default_rng(seed)
    W25 = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    eta = 0.0 if not np.isfinite(q_val) else 1000.0 / q_val
    A = atten_matrix_bent(eta, c2_1e3, N_SAMPLES, DT_S, FREF_HZ)
    out = []
    for _ in range(n_blocks):
        R = make_reflectivity(M, N_SAMPLES, scen, rng)
        X = W25 @ R
        Y, sn = add_noise_snr(A @ X, snr_db, rng)
        out.append((X, Y, sn))
    return out


def _feat_for_method(m: str, f1: dict, f2: dict, f3: dict) -> dict:
    if m in V1_FEAT_METHODS:
        return f1
    if m in V2_FEAT_METHODS:
        return f2
    return f3


def evaluate_tier(
    tier_name: str,
    blocks: list[tuple[np.ndarray, np.ndarray, float]],
    eta_true: float,
    c2_true_1e3: float,
    estimators: dict[str, Any],
) -> dict[str, Any]:
    q_true = float("inf") if eta_true <= 1e-9 else 1000.0 / eta_true
    f1s, f2s, f3s = [], [], []
    preds_by_m: dict[str, list[dict[str, Any]]] = {m: [] for m in FRONTEND_METHODS_V3}
    sn_ratio_v1, sn_ratio_v2, sn_ratio_v3 = [], [], []
    hc_flags, plat_flags = [], []

    for _, Y_obs, sn_true in blocks:
        f1 = extract_summary_stats_v1(Y_obs, DT_S, return_details=True)
        f2 = extract_summary_stats_v2(Y_obs, DT_S, return_details=True)
        f3 = extract_summary_stats_v3(Y_obs, DT_S, return_details=True)
        f1s.append(f1)
        f2s.append(f2)
        f3s.append(f3)
        if sn_true > 1e-12:
            sn_ratio_v1.append(f1["sigma_n_blind"] / sn_true)
            sn_ratio_v2.append(f2["sigma_n_blind"] / sn_true)
            sn_ratio_v3.append(f3["sigma_n_blind"] / sn_true)
        hc_flags.append(float(f3["noise_info"]["highcut_detected"]))
        plat_flags.append(float(f3["noise_info"]["plateau_found"]))
        for m in FRONTEND_METHODS_V3:
            ft = _feat_for_method(m, f1, f2, f3)
            preds_by_m[m].append(estimators[m](ft, eta_true))

    fe_summary = {}
    for m in FRONTEND_METHODS_V3:
        d = eval_frontend_metrics(preds_by_m[m], eta_true=eta_true, c2_true_1e3=c2_true_1e3)
        p_arr = np.array([float(p.get("p_act_1p5", 0.0)) for p in preds_by_m[m]])
        w_ramp = np.clip((p_arr - 0.75) / (0.92 - 0.75), 0.0, 1.0)
        d["act_rate_ramp_gt05"] = float(np.mean(w_ramp > 0.5))
        d["w_ramp_mean"] = float(np.mean(w_ramp))
        fe_summary[m] = d

    noise_diag = {
        "sigma_ratio_v1_med": float(np.median(sn_ratio_v1)) if sn_ratio_v1 else None,
        "sigma_ratio_v2_med": float(np.median(sn_ratio_v2)) if sn_ratio_v2 else None,
        "sigma_ratio_v3_med": float(np.median(sn_ratio_v3)) if sn_ratio_v3 else None,
        "v3_highcut_frac": float(np.mean(hc_flags)),
        "v3_plateau_frac": float(np.mean(plat_flags)),
    }

    # Backends: Uncomp + Oracle + Wide + ALL 17 methods under NoGate & Ramp75_92 & Hard95
    # Plus full 5-gate UQW_Adapt_Bent matrix for ALL 17 methods (zero omission!)
    X_all = np.concatenate([b[0] for b in blocks], axis=1)
    Y_all = np.concatenate([b[1] for b in blocks], axis=1)
    refs: dict[str, Any] = {
        "Uncomp": eval_backend_metrics(X_all, Y_all, DT_S),
        "Oracle_UQW": eval_backend_metrics(
            X_all,
            np.concatenate([run_uqw(Y, q_true, 0.0, DT_S, FREF_HZ, sigma_n=sn) for _, Y, sn in blocks], axis=1),
            DT_S,
        ),
        "Oracle_UQW_Bent": eval_backend_metrics(
            X_all,
            np.concatenate(
                [run_uqw(Y, q_true, 0.0, DT_S, FREF_HZ, sigma_n=sn, c2_guard_1e3=max(c2_true_1e3, 0.0)) for _, Y, sn in blocks],
                axis=1,
            ),
            DT_S,
        ),
        "UQW_Wide_Q50": eval_backend_metrics(
            X_all,
            np.concatenate([run_uqw(Y, 50.0, 0.45, DT_S, FREF_HZ, sigma_n=f3["sigma_n_blind"]) for (_, Y, _), f3 in zip(blocks, f3s)], axis=1),
            DT_S,
        ),
    }

    # Gate comparison (all 5 gate modes on UQW_Adapt_Bent for all 17 frontends)
    gate_compare: dict[str, dict[str, Any]] = {gm: {} for gm in GATE_MODES_V3}
    # Backend family comparison under primary Ramp75_92 (and NoGate for UQW_Adapt / UQW_Adapt_Bent)
    be_ramp: dict[str, dict[str, Any]] = {
        "UQW_Adapt": {},
        "UQW_Adapt_Bent": {},
        "UQWSym20_Adapt_Bent": {},
        "SC_a_Dense": {},
    }
    be_nogate_uqw: dict[str, Any] = {}

    for m in FRONTEND_METHODS_V3:
        ps = preds_by_m[m]
        fl = f1s if m in V1_FEAT_METHODS else (f2s if m in V2_FEAT_METHODS else f3s)
        allow_c2 = m in C2_CAPABLE_METHODS

        for gm in GATE_MODES_V3:
            xh_list = []
            act_cnt = 0
            w_list = []
            for (_, Y, _), ft, p in zip(blocks, fl, ps):
                qu, slq, c2g, act, wa = apply_null_gate_v3(p, gate_mode=gm)
                act_cnt += int(act)
                w_list.append(wa)
                xh_list.append(
                    run_uqw(Y, qu, slq, DT_S, FREF_HZ, sigma_n=ft["sigma_n_blind"], c2_guard_1e3=(c2g if allow_c2 else 0.0))
                )
            met = eval_backend_metrics(X_all, np.concatenate(xh_list, axis=1), DT_S)
            met["act_rate"] = act_cnt / max(len(blocks), 1)
            met["w_mean"] = float(np.mean(w_list))
            gate_compare[gm][m] = met
            if gm == "Ramp75_92":
                be_ramp["UQW_Adapt_Bent"][m] = met

        # Also evaluate UQW_Adapt (no c2), UQWSym20_Adapt_Bent, and SC_a_Dense under Ramp75_92
        xh_uqw, xh_sym, xh_sca, xh_ng_noc2 = [], [], [], []
        for (_, Y, _), ft, p in zip(blocks, fl, ps):
            qu, slq, c2g, _, _ = apply_null_gate_v3(p, gate_mode="Ramp75_92")
            sn_b = ft["sigma_n_blind"]
            xh_uqw.append(run_uqw(Y, qu, slq, DT_S, FREF_HZ, sigma_n=sn_b, c2_guard_1e3=0.0))
            xh_sym.append(run_uqw_sym20(Y, qu, slq, DT_S, FREF_HZ, sigma_n=sn_b, c2_guard_1e3=(c2g if allow_c2 else 0.0)))
            xh_sca.append(run_sc_a_dense(Y, qu, DT_S, FREF_HZ))
            qu0, slq0, _, _, _ = apply_null_gate_v3(p, gate_mode="NoGate")
            xh_ng_noc2.append(run_uqw(Y, qu0, slq0, DT_S, FREF_HZ, sigma_n=sn_b, c2_guard_1e3=0.0))
        be_ramp["UQW_Adapt"][m] = eval_backend_metrics(X_all, np.concatenate(xh_uqw, axis=1), DT_S)
        be_ramp["UQWSym20_Adapt_Bent"][m] = eval_backend_metrics(X_all, np.concatenate(xh_sym, axis=1), DT_S)
        be_ramp["SC_a_Dense"][m] = eval_backend_metrics(X_all, np.concatenate(xh_sca, axis=1), DT_S)
        be_nogate_uqw[m] = eval_backend_metrics(X_all, np.concatenate(xh_ng_noc2, axis=1), DT_S)

    print(
        f"  [{tier_name:24s}] sn_rat(v1/v2/v3)={noise_diag['sigma_ratio_v1_med']:.2f}/"
        f"{noise_diag['sigma_ratio_v2_med']:.2f}/{noise_diag['sigma_ratio_v3_med']:.2f} "
        f"hc={noise_diag['v3_highcut_frac']:.2f} | "
        f"MAE BayT_v1={fe_summary['Bayes_StudentT_SR_v1']['mae_eta']:.2f} "
        f"BayT_v2={fe_summary['Bayes_StudentT_SR_v2']['mae_eta']:.2f} "
        f"BayT_v3t={fe_summary['Bayes_StudentT_SR_v3_tight']['mae_eta']:.2f} "
        f"BayT_v3ht={fe_summary['Bayes_StudentT_SR_v3_ht']['mae_eta']:.2f} "
        f"RNPE_v1={fe_summary['RNPE_DR_v1']['mae_eta']:.2f} "
        f"RNPE_v3={fe_summary['RNPE_DR_v3']['mae_eta']:.2f} | "
        f"SNR_ramp(v3t/rv3)={be_ramp['UQW_Adapt_Bent']['Bayes_StudentT_SR_v3_tight']['snr_all']:.2f}/"
        f"{be_ramp['UQW_Adapt_Bent']['RNPE_DR_v3']['snr_all']:.2f} dB",
        flush=True,
    )
    return {
        "tier": tier_name,
        "eta_true": float(eta_true),
        "q_true": None if not np.isfinite(q_true) else float(q_true),
        "c2_true_1e3": float(c2_true_1e3),
        "n_blocks": len(blocks),
        "noise_diag": noise_diag,
        "frontend": fe_summary,
        "refs": refs,
        "gate_compare_uqw_bent": gate_compare,
        "backend_ramp75_92": be_ramp,
        "backend_nogate_uqw": be_nogate_uqw,
    }


def _avg_suite_frontend(tier_dict: dict[str, Any], tier_keys: list[str] | None = None) -> dict[str, Any]:
    keys = list(tier_dict.keys()) if tier_keys is None else tier_keys
    out = {}
    num_fields = [
        "mae_eta", "rmse_eta", "bias_eta", "med_abs_lnQ", "hit_25pct",
        "mae_c2_1e3", "ci90_cov", "ci50_cov", "ci90_width", "nll_eta",
        "fa_q_lt_100", "p_act_mean", "act_rate_hard90", "act_rate_hard95",
        "act_rate_ramp_gt05", "w_ramp_mean", "misspec_prob", "time_ms",
    ]
    for m in FRONTEND_METHODS_V3:
        agg = {}
        for f in num_fields:
            vals = [tier_dict[k]["frontend"][m][f] for k in keys if tier_dict[k]["frontend"][m].get(f) is not None]
            agg[f] = float(np.mean(vals)) if vals else None
        out[m] = agg
    return out


def main() -> None:
    t_start = time.perf_counter()
    ckpt_dir = ROOT / "checkpoints"
    res_dir = ROOT / "results"
    arc_dir = res_dir / "v1_prereg_archive"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arc_dir.mkdir(parents=True, exist_ok=True)

    print("=== [WP-1 v3 1/4] Loading read-only v1 & v2 checkpoints ===", flush=True)
    npe_dr_v1 = NPEEnsemble.load(str(V1_CKPT_DIR / "npe_dr_ensemble.npz"))
    gmm_dr_v1 = FullCovGMM.load(str(V1_CKPT_DIR / "gmm_dr.npz"))
    rnpe_dr_v1 = RNPEEstimator(
        npe_dr_v1, gmm_dr_v1, rho=0.20, tau_spike=0.16, tau_slab=2.00, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=SEED_BASE + 60,
    )
    npe_dr_v2 = NPEEnsemble.load(str(V2_CKPT_DIR / "npe_dr_v2_ensemble.npz"))
    gmm_dr_v2 = FullCovGMM.load(str(V2_CKPT_DIR / "gmm_dr_v2.npz"))
    rnpe_dr_v2 = RNPEEstimator(
        npe_dr_v2, gmm_dr_v2, rho=0.20, tau_spike=0.16, tau_slab=2.00, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=SEED_BASE + 1060,
    )

    print("\n=== [WP-1 v3 2/4] Simulating 100% synthetic v3 datasets & training NPE/GMM ===", flush=True)
    ts = time.perf_counter()
    S_cl_tr, Th_cl_tr = simulate_clean_v3(n_theta=1600, blocks_per_theta=8, M=M_PRIMARY, seed=TRAIN_SEED_BASE + 101)
    S_cl_va, Th_cl_va = simulate_clean_v3(n_theta=240, blocks_per_theta=8, M=M_PRIMARY, seed=TRAIN_SEED_BASE + 102)
    t_sim_cl = time.perf_counter() - ts
    print(f"  Clean_v3 sim: tr={S_cl_tr.shape}, va={S_cl_va.shape} in {t_sim_cl:.1f} s", flush=True)

    ts = time.perf_counter()
    S_dr_tr, Th_dr_tr = simulate_dr_v3(n_theta=2600, blocks_per_theta=8, M=M_PRIMARY, seed=TRAIN_SEED_BASE + 103)
    S_dr_va, Th_dr_va = simulate_dr_v3(n_theta=320, blocks_per_theta=8, M=M_PRIMARY, seed=TRAIN_SEED_BASE + 104)
    t_sim_dr = time.perf_counter() - ts
    print(f"  DR_v3 sim:    tr={S_dr_tr.shape}, va={S_dr_va.shape} in {t_sim_dr:.1f} s", flush=True)

    npe_cl_v3 = NPEEnsemble(out_dim=1, n_members=3, n_comp=8, hidden=128, seed=TRAIN_SEED_BASE + 201)
    info_cl = npe_cl_v3.fit(S_cl_tr, Th_cl_tr, S_cl_va, Th_cl_va, epochs=40, batch_size=256, lr=2e-3)
    npe_cl_v3.save(str(ckpt_dir / "npe_clean_v3_ensemble.npz"))
    print(f"  NPE_Clean_v3 val_nll={info_cl['mean_val_nll_std']:.4f} ({info_cl['train_time_s']:.1f} s)", flush=True)

    npe_dr_v3 = NPEEnsemble(out_dim=2, n_members=3, n_comp=8, hidden=144, seed=TRAIN_SEED_BASE + 202)
    info_dr = npe_dr_v3.fit(S_dr_tr, Th_dr_tr, S_dr_va, Th_dr_va, epochs=44, batch_size=256, lr=2e-3)
    npe_dr_v3.save(str(ckpt_dir / "npe_dr_v3_ensemble.npz"))
    print(f"  NPE_DR_v3    val_nll={info_dr['mean_val_nll_std']:.4f} ({info_dr['train_time_s']:.1f} s)", flush=True)

    tg = time.perf_counter()
    gmm_cl_v3 = FullCovGMM(n_components=28, reg_covar=0.05, seed=TRAIN_SEED_BASE + 203)
    ll_cl = gmm_cl_v3.fit(npe_cl_v3.standardize(S_cl_tr, clip_val=8.0), n_iter=35, max_samples=12000)
    gmm_cl_v3.save(str(ckpt_dir / "gmm_clean_v3.npz"))

    gmm_dr_v3 = FullCovGMM(n_components=36, reg_covar=0.06, seed=TRAIN_SEED_BASE + 204)
    ll_dr = gmm_dr_v3.fit(npe_dr_v3.standardize(S_dr_tr, clip_val=8.0), n_iter=35, max_samples=14000)
    gmm_dr_v3.save(str(ckpt_dir / "gmm_dr_v3.npz"))
    t_gmm = time.perf_counter() - tg
    print(f"  GMM_v3 fit: clean_ll={ll_cl:.2f}, dr_ll={ll_dr:.2f} ({t_gmm:.1f} s)", flush=True)

    rnpe_cl_v3 = RNPEEstimator(
        npe_cl_v3, gmm_cl_v3, rho=0.20, tau_spike=0.14, tau_slab=1.80, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=TRAIN_SEED_BASE + 205,
    )
    rnpe_dr_v3 = RNPEEstimator(
        npe_dr_v3, gmm_dr_v3, rho=0.20, tau_spike=0.16, tau_slab=2.00, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=TRAIN_SEED_BASE + 206,
    )

    # Vectorized exact classical Bayesian estimators (1D se_floor=0.15)
    bay_v1 = BayesStudentTSRv3(91, 71, 3.0, "gh_v1", sigma_a0=0.35, se_floor=0.15)
    bay_v2 = BayesStudentTSRv3(91, 71, 3.0, "gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0, se_floor=0.15)
    bay_v3_tight = BayesStudentTSRv3(91, 71, 3.0, "gh_v1", sigma_a0=0.35, se_floor=0.15)
    bay_v3_ht = BayesStudentTSRv3(91, 71, 3.0, "student_t", sigma_a0=0.35, n_a0=41, a0_half_span=4.0, se_floor=0.15)
    bay_v3_ss = BayesStudentTSRv3(
        91, 71, 3.0, "spike_slab", ss_pi=0.15, ss_spike=0.25, ss_slab=1.50,
        n_a0=41, a0_half_span=4.0, se_floor=0.15,
    )

    estimators = {
        "OLS_SR": predict_ols_sr,
        "Repo_SR": predict_repo_sr,
        "Huber_Quad_SR_v1": lambda ft, et: predict_huber_quad_sr(ft, et, sig_a0_prior=0.45, a0_bound=2.5),
        "Bayes_StudentT_SR_v1": bay_v1.predict,
        "NPE_DR_v1": npe_dr_v1.predict,
        "RNPE_DR_v1": rnpe_dr_v1.predict,
        "Bayes_StudentT_SR_v2": bay_v2.predict,
        "NPE_DR_v2": npe_dr_v2.predict,
        "RNPE_DR_v2": rnpe_dr_v2.predict,
        "Huber_Quad_SR_v3_tight": lambda ft, et: predict_huber_quad_sr_v3(ft, et, sig_a0_prior=0.45, a0_bound=2.5, se_floor=0.15),
        "Bayes_StudentT_SR_v3_tight": bay_v3_tight.predict,
        "Bayes_StudentT_SR_v3_ht": bay_v3_ht.predict,
        "Bayes_StudentT_SR_v3_ss": bay_v3_ss.predict,
        "NPE_Clean_v3": npe_cl_v3.predict,
        "RNPE_Clean_v3": rnpe_cl_v3.predict,
        "NPE_DR_v3": npe_dr_v3.predict,
        "RNPE_DR_v3": rnpe_dr_v3.predict,
    }

    print("\n=== [WP-1 v3 3/4] Running Paired Suites T1 - T4 (27 tiers x 17 frontends x 5 gates) ===", flush=True)
    suites: dict[str, Any] = {}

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
    suites["T1_ConstQ"] = {}
    for name, qv, snr, scen, sd in t1_specs:
        blks = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, qv, snr, scen, SEED_BASE + sd)
        suites["T1_ConstQ"][name] = evaluate_tier(name, blks, 1000.0 / qv, 0.0, estimators)

    W25 = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    A50 = atten_matrix(50.0, N_SAMPLES, DT_S, FREF_HZ)
    A80 = atten_matrix(80.0, N_SAMPLES, DT_S, FREF_HZ)
    suites["T2_OOD"] = {}

    suites["T2_OOD"]["T2a_PosBend_Volve"] = evaluate_tier(
        "T2a_PosBend_Volve",
        _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 201, c2_1e3=1.32),
        20.0, 1.32, estimators,
    )
    suites["T2_OOD"]["T2b_NegBend_Ctrl"] = evaluate_tier(
        "T2b_NegBend_Ctrl",
        _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 202, c2_1e3=-0.80),
        20.0, -0.80, estimators,
    )
    suites["T2_OOD"]["T2c_ThinBed_Tuning"] = evaluate_tier(
        "T2c_ThinBed_Tuning",
        _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "thinbed_tuning", SEED_BASE + 203, c2_1e3=0.0),
        20.0, 0.0, estimators,
    )
    rng_2d = np.random.default_rng(SEED_BASE + 204)
    blks_2d = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2d)
        X = W25 @ R
        Ym = add_slow_multiples(X, A50 @ X, DT_S, delay_samp=55, refl=0.38, n_orders=3, q_mult=400.0)
        Y, sn = add_noise_snr(Ym, 25.0, rng_2d)
        blks_2d.append((X, Y, sn))
    suites["T2_OOD"]["T2d_SlowMultiple_HF"] = evaluate_tier("T2d_SlowMultiple_HF", blks_2d, 20.0, 0.0, estimators)

    suites["T2_OOD"]["T2e_Narrow2Broad"] = evaluate_tier(
        "T2e_Narrow2Broad",
        _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "narrow2broad", SEED_BASE + 205, c2_1e3=0.0),
        20.0, 0.0, estimators,
    )
    rng_2f = np.random.default_rng(SEED_BASE + 206)
    blks_2f = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2f)
        X = W25 @ R
        Ys = apply_stretch_operator(A80 @ X, DT_S, f_onset=30.0, f_hi=55.0, strength=1.7)
        Y, sn = add_noise_snr(Ys, 25.0, rng_2f)
        blks_2f.append((X, Y, sn))
    suites["T2_OOD"]["T2f_NMO_Stretch"] = evaluate_tier("T2f_NMO_Stretch", blks_2f, 12.5, 0.0, estimators)

    rng_2g = np.random.default_rng(SEED_BASE + 207)
    blks_2g = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2g)
        X = W25 @ R
        Ya = add_unseen_band_spike(A50 @ X, rng_2g, DT_S, f_lo=42.0, f_hi=54.0, amp_ratio=1.8)
        Y, sn = add_noise_snr(Ya, 25.0, rng_2g)
        blks_2g.append((X, Y, sn))
    suites["T2_OOD"]["T2g_Unseen_BandSpike"] = evaluate_tier("T2g_Unseen_BandSpike", blks_2g, 20.0, 0.0, estimators)

    for tag, fcut, sd in [("T2h1_HighCut_60Hz", 60.0, 208), ("T2h2_HighCut_70Hz", 70.0, 209)]:
        rng_hc = np.random.default_rng(SEED_BASE + sd)
        blks_hc = []
        for _ in range(N_BLOCKS_SYNTH):
            R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_hc)
            X = W25 @ R
            Y_raw, sn = add_noise_snr(A50 @ X, 25.0, rng_hc)
            blks_hc.append((X, apply_highcut_filter(Y_raw, f_cut_hz=fcut, dt=DT_S, order=4), sn))
        suites["T2_OOD"][tag] = evaluate_tier(tag, blks_hc, 20.0, 0.0, estimators)

    # NEW strictly unseen adversarial tier: high-Q (Q=Inf) + 60 Hz high-cut filter!
    rng_hc0 = np.random.default_rng(SEED_BASE + 210)
    blks_hc0 = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_hc0)
        X = W25 @ R
        Y_raw, sn = add_noise_snr(X, 25.0, rng_hc0)
        blks_hc0.append((X, apply_highcut_filter(Y_raw, f_cut_hz=60.0, dt=DT_S, order=4), sn))
    suites["T2_OOD"]["T2h3_HighCut_60Hz_Qinf"] = evaluate_tier("T2h3_HighCut_60Hz_Qinf", blks_hc0, 0.0, 0.0, estimators)

    # T3_BlindVolve (ONLY place blind Volve reflectivity .mat is read!)
    vdata = loadmat(str(BLIND_VOLVE_MAT))
    R_volve = np.asarray(vdata["R_volve"], dtype=np.float64)
    X_lines = [W25 @ R_volve[:, li * 8 : (li + 1) * 8] for li in range(3)]
    t3_specs = [
        ("T3a_Volve_Q40_25dB", 40.0, 25.0, 0.0, 301),
        ("T3b_Volve_Q50_30dB", 50.0, 30.0, 0.0, 302),
        ("T3c_Volve_Q120_25dB", 120.0, 25.0, 0.0, 303),
        ("T3d_Volve_Q50_Bent_25dB", 50.0, 25.0, 1.32, 304),
    ]
    suites["T3_BlindVolve"] = {}
    for name, qv, snr, c2v, sd in t3_specs:
        eta_v = 1000.0 / qv
        Av = atten_matrix_bent(eta_v, c2v, N_SAMPLES, DT_S, FREF_HZ)
        blks = []
        for si in range(N_SEEDS_VOLVE):
            rng_v = np.random.default_rng(SEED_BASE + sd * 10 + si)
            for li in range(3):
                Xl = X_lines[li]
                Yl, sn = add_noise_snr(Av @ Xl, snr, rng_v)
                blks.append((Xl, Yl, sn))
        suites["T3_BlindVolve"][name] = evaluate_tier(name, blks, eta_v, c2v, estimators)

    # T4_Null_HighQ (exact paired seeds with v1/v2)
    t4_specs = [
        ("T4a_Null_Qinf_sp", float("inf"), 25.0, "stationary", 401),
        ("T4b_Null_Qinf_dc", float("inf"), 25.0, "dense_blue_synth", 402),
        ("T4c_Weak_Q300_dc", 300.0, 25.0, "dense_blue_synth", 403),
    ]
    suites["T4_Null_HighQ"] = {}
    for name, qv, snr, scen, sd in t4_specs:
        blks = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, qv, snr, scen, SEED_BASE + sd)
        eta_v = 0.0 if not np.isfinite(qv) else 1000.0 / qv
        suites["T4_Null_HighQ"][name] = evaluate_tier(name, blks, eta_v, 0.0, estimators)

    print("\n=== [WP-1 v3 4/4] Running T5 Real Volve Exploratory Field Probe (zero GT) ===", flush=True)
    probe_npz = np.load(str(FIELD_PROBE_NPZ))
    probe_meta = json.loads(FIELD_PROBE_MANIFEST.read_text(encoding="utf-8"))["probes"]
    field_probe: dict[str, Any] = {}
    t5_coupling: dict[str, Any] = {}
    for pname, pinfo in probe_meta.items():
        arr = np.asarray(probe_npz[pname], dtype=np.float64)
        n_b = arr.shape[0]
        f1_list = [extract_summary_stats_v1(arr[i], DT_S, True) for i in range(n_b)]
        f2_list = [extract_summary_stats_v2(arr[i], DT_S, True) for i in range(n_b)]
        f3_list = [extract_summary_stats_v3(arr[i], DT_S, True) for i in range(n_b)]
        res_m: dict[str, Any] = {}
        coup_m: dict[str, Any] = {}
        for m in FRONTEND_METHODS_V3:
            fl = f1_list if m in V1_FEAT_METHODS else (f2_list if m in V2_FEAT_METHODS else f3_list)
            ps = [estimators[m](ft, None) for ft in fl]
            eh = np.array([p["eta_hat"] for p in ps], dtype=np.float64)
            se = np.array([p["sigma_eta"] for p in ps], dtype=np.float64)
            c2h = np.array([p["c2_hat"] for p in ps], dtype=np.float64)
            sc2 = np.array([p["sigma_c2"] for p in ps], dtype=np.float64)
            pa = np.array([p["p_act_1p5"] for p in ps], dtype=np.float64)
            mp = [p["misspec_prob"] for p in ps if p.get("misspec_prob") is not None]
            eta_med = float(np.median(eh))
            se_med = float(np.median(se))
            c2_med = float(np.median(c2h))
            sc2_med = float(np.median(sc2))
            q_med = None if eta_med <= 0.5 else float(1000.0 / eta_med)
            sig_lnq_med = float(np.clip(se_med / max(eta_med, 2.0), 0.05, 0.65))
            c2_guard = max(c2_med - 0.5 * sc2_med, 0.0)
            res_m[m] = {
                "n_blocks": int(n_b),
                "eta_mean": float(np.mean(eh)),
                "eta_median": eta_med,
                "eta_iqr": [float(np.percentile(eh, 25)), float(np.percentile(eh, 75))],
                "q_from_eta_median": q_med,
                "sigma_eta_median": se_med,
                "c2_median_1e3": c2_med,
                "c2_guard_1e3": float(c2_guard),
                "p_act_median": float(np.median(pa)),
                "misspec_prob": float(np.mean(mp)) if mp else None,
            }
            coup_m[m] = {
                "eta_median": eta_med,
                "Q_hat": 1e9 if q_med is None else q_med,
                "sigma_lnQ": sig_lnq_med,
                "c2_guard_1e3": float(c2_guard),
            }
        field_probe[pname] = {
            "meta": pinfo,
            "v1_logSNR_hi_med": float(np.median([f["s"][18] for f in f1_list])),
            "v2_logSNR_hi_med": float(np.median([f["s"][18] for f in f2_list])),
            "v3_logSNR_hi_med": float(np.median([f["s"][18] for f in f3_list])),
            "v3_highcut_frac": float(np.mean([f["noise_info"]["highcut_detected"] for f in f3_list])),
            "v3_w_coh_med": float(np.median([f["w_coh"] for f in f3_list])),
            "methods": res_m,
        }
        t5_coupling[pname] = coup_m
        print(
            f"  [{pname:34s}] hc={field_probe[pname]['v3_highcut_frac']:.2f} "
            f"w_coh={field_probe[pname]['v3_w_coh_med']:.2f} "
            f"logSNR_hi={field_probe[pname]['v1_logSNR_hi_med']:.2f}->"
            f"{field_probe[pname]['v3_logSNR_hi_med']:.2f} | "
            f"Q_med: BayT_v1={res_m['Bayes_StudentT_SR_v1']['q_from_eta_median']:.1f} "
            f"BayT_v2={res_m['Bayes_StudentT_SR_v2']['q_from_eta_median']:.1f} "
            f"BayT_v3t={res_m['Bayes_StudentT_SR_v3_tight']['q_from_eta_median']:.1f} "
            f"BayT_v3ht={res_m['Bayes_StudentT_SR_v3_ht']['q_from_eta_median']:.1f} "
            f"NPE_v3={res_m['NPE_DR_v3']['q_from_eta_median']:.1f} "
            f"RNPE_v3={res_m['RNPE_DR_v3']['q_from_eta_median']:.1f}",
            flush=True,
        )

    t2_old7 = [
        "T2a_PosBend_Volve", "T2b_NegBend_Ctrl", "T2c_ThinBed_Tuning",
        "T2d_SlowMultiple_HF", "T2e_Narrow2Broad", "T2f_NMO_Stretch", "T2g_Unseen_BandSpike",
    ]
    t2_orig9 = t2_old7 + ["T2h1_HighCut_60Hz", "T2h2_HighCut_70Hz"]
    t2_all10 = t2_orig9 + ["T2h3_HighCut_60Hz_Qinf"]
    suite_avgs = {
        "T1_ConstQ": _avg_suite_frontend(suites["T1_ConstQ"]),
        "T2_Old7": _avg_suite_frontend(suites["T2_OOD"], t2_old7),
        "T2h_Atten2": _avg_suite_frontend(suites["T2_OOD"], ["T2h1_HighCut_60Hz", "T2h2_HighCut_70Hz"]),
        "T2_Orig9": _avg_suite_frontend(suites["T2_OOD"], t2_orig9),
        "T2_All10": _avg_suite_frontend(suites["T2_OOD"], t2_all10),
        "T3_BlindVolve": _avg_suite_frontend(suites["T3_BlindVolve"]),
        "T4_Null_HighQ": _avg_suite_frontend(suites["T4_Null_HighQ"]),
    }

    payload = {
        "meta": {
            "project": "rnpe_bayesq_v3_closure_20261208",
            "date": "2026-12-08",
            "methods": list(FRONTEND_METHODS_V3),
            "gate_modes": list(GATE_MODES_V3),
            "summary_names_v3": list(SUMMARY_NAMES_V3),
            "seed_base_paired": SEED_BASE,
            "train_seed_base": TRAIN_SEED_BASE,
            "training": {
                "clean_v3": {"sim_s": t_sim_cl, "n_train": int(S_cl_tr.shape[0]), **info_cl, "gmm_ll": float(ll_cl)},
                "dr_v3": {"sim_s": t_sim_dr, "n_train": int(S_dr_tr.shape[0]), **info_dr, "gmm_ll": float(ll_dr)},
                "gmm_time_s": t_gmm,
            },
            "total_runtime_s": time.perf_counter() - t_start,
        },
        "suite_frontend_avgs": suite_avgs,
        "suites": suites,
        "field_probe_t5": field_probe,
    }

    out_main = res_dir / "wp1_v3_results.json"
    out_t5 = res_dir / "wp1_v3_t5_inputs.json"
    out_main.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_t5.write_text(json.dumps(t5_coupling, indent=2), encoding="utf-8")
    shutil.copy2(out_main, arc_dir / "wp1_v3_results.json")
    shutil.copy2(out_t5, arc_dir / "wp1_v3_t5_inputs.json")
    print(f"\nSaved {out_main} in {payload['meta']['total_runtime_s']:.1f} s (and archived).", flush=True)


if __name__ == "__main__":
    main()
