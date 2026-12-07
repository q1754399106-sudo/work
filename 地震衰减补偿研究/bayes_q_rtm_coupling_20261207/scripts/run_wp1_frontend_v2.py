"""Work Package 1 (WP-1) formal runner: Frontend v2 3-defect remediation & stepwise ablation
(bayes_q_rtm_coupling_20261207).

Zero-leakage guarantee:
  - simulate_clean_v2 and simulate_dr_v2 are 100% synthetic (ZERO Volve / SEGY / VSP refs).
  - Neither T2g_Unseen_BandSpike nor T2h_HighCut_Filter appears anywhere in training simulators.
  - Real Volve reflectivity (volve_blind_well_reflectivity.mat) is read ONLY inside T3.
  - Real Volve field probe cache (volve_field_probe_cache.npz) is read ONLY inside T5.
  - Historical v1 checkpoints (NPE_DR_v1, RNPE_DR_v1) are loaded 100% READ-ONLY.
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

from estimators_v2 import (
    FRONTEND_METHODS_ALL,
    BayesStudentTSR,
    FullCovGMM,
    NPEEnsemble,
    RNPEEstimator,
    predict_huber_quad_sr,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core_v2 import (
    C2_MAX,
    C2_MIN,
    DT_S,
    ETA_MAX,
    ETA_MIN,
    ETA_NULL_MIN_V2,
    FP_DEFAULT_HZ,
    FREF_HZ,
    GATE_MODES,
    N_SAMPLES,
    SUMMARY_DIM,
    SUMMARY_NAMES_V1,
    SUMMARY_NAMES_V2,
    add_noise_snr,
    add_slow_multiples,
    add_unseen_band_spike,
    apply_highcut_filter,
    apply_stretch_operator,
    apply_null_gate,
    atten_matrix,
    atten_matrix_bent,
    eta_to_q_logstd,
    eval_backend_metrics,
    eval_frontend_metrics,
    extract_summary_stats_v1,
    extract_summary_stats_v2,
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
BLIND_VOLVE_MAT = WORKSPACE / "fk_diff_qcomp_gate0_20261202" / "data" / "volve_blind_well_reflectivity.mat"
FIELD_PROBE_NPZ = WORKSPACE / "rnpe_qest_gate0_20261207" / "data" / "volve_field_probe_cache.npz"
FIELD_PROBE_MANIFEST = WORKSPACE / "rnpe_qest_gate0_20261207" / "data" / "volve_field_probe_manifest.json"

M_PRIMARY = 8
N_BLOCKS_SYNTH = 30
N_SEEDS_VOLVE = 5
SEED_BASE = 20261207

V1_FEAT_METHODS = {
    "OLS_SR",
    "Repo_SR",
    "Huber_Quad_SR_v1",
    "Huber_Quad_SR_fix1",
    "Bayes_StudentT_SR_v1",
    "Bayes_StudentT_SR_fix1",
    "NPE_DR_v1",
    "RNPE_DR_v1",
}

C2_CAPABLE_METHODS = {
    "Huber_Quad_SR_v1",
    "Huber_Quad_SR_fix1",
    "Huber_Quad_SR_v2",
    "Bayes_StudentT_SR_v1",
    "Bayes_StudentT_SR_fix1",
    "Bayes_StudentT_SR_v2",
    "NPE_DR_v1",
    "RNPE_DR_v1",
    "NPE_DR_v2",
    "RNPE_DR_v2",
}


# =============================================================================
# 1. 100% Synthetic v2 Simulators (ZERO Volve, ZERO High-Cut, ZERO Band-Spike!)
# =============================================================================


def _wavelet_bank(fps: list[float]) -> list[np.ndarray]:
    return [wavelet_matrix(ricker_wavelet(fp, DT_S), N_SAMPLES) for fp in fps]


def simulate_clean_v2(
    n_theta: int, blocks_per_theta: int, M: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """1-param clean constant-Q synthetic simulator with v2 centered/in-band summary stats
    and random depth amplitude intercept trend (50% prob, g in [-1.5, +1.5]).
    """
    rng = np.random.default_rng(seed)
    n_tot = n_theta * blocks_per_theta
    S = np.empty((n_tot, SUMMARY_DIM), dtype=np.float64)
    Th = np.zeros((n_tot, 2), dtype=np.float64)
    W25 = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    u_depth = np.arange(N_SAMPLES, dtype=np.float64)[:, None] / (N_SAMPLES - 1)

    idx = 0
    for ti in range(n_theta):
        eta = float(rng.uniform(0.0, 2.0)) if rng.random() < 0.10 else float(rng.uniform(ETA_MIN, ETA_MAX))
        A = atten_matrix_bent(eta, 0.0, N_SAMPLES, DT_S, FREF_HZ)
        AW = A @ W25
        R_all = make_reflectivity(blocks_per_theta * M, N_SAMPLES, "stationary", rng)
        for b in range(blocks_per_theta):
            Rb = R_all[:, b * M : (b + 1) * M]
            if rng.random() < 0.50:
                g = float(rng.uniform(-1.5, 1.5))
                Rb = Rb * np.exp(g * (u_depth - 0.5))
            Y0 = AW @ Rb
            snr_db = float(rng.uniform(12.0, 38.0))
            Yb, _ = add_noise_snr(Y0, snr_db, rng)
            S[idx] = extract_summary_stats_v2(Yb, DT_S, return_details=False)["s"]
            Th[idx, 0] = eta
            idx += 1
        if (ti + 1) % 500 == 0:
            print(f"    [CleanSim_v2] {ti + 1}/{n_theta} param sets", flush=True)
    return S, Th


def simulate_dr_v2(
    n_theta: int, blocks_per_theta: int, M: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """100% synthetic domain-randomized v2 simulator.
    Upgrade vs v1:
      - Uses extract_summary_stats_v2 (Fix 1 intercept-centered d_alpha_b + Fix 2 in-band noise)
      - Broad random depth amplitude trend exp(g * (u - 0.5)), g ~ U[-1.8, +1.8] (60% prob)
      - Generic thin-bed doublets, smooth non-stationary tilt, slow multiples, high-freq stretch
    STRICTLY EXCLUDES:
      - High-cut filtering (so T2h_HighCut_60Hz / 70Hz are 100% strictly UNSEEN OOD!)
      - Narrowband coherent artifact (so T2g_Unseen_BandSpike is 100% strictly UNSEEN OOD!)
      - Any real seismic / well / Volve files!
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
        eta = float(rng.uniform(0.0, 2.0)) if rng.random() < 0.10 else float(rng.uniform(ETA_MIN, ETA_MAX))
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
            if dist < 0.18:
                # Generic thin-bed opposite-polarity doublet clusters across varying depth spans
                for m in range(M):
                    nd = int(rng.integers(2, 9))
                    z_start = int(rng.integers(24, N_SAMPLES // 2))
                    for _ in range(nd):
                        i0 = int(rng.integers(z_start, N_SAMPLES - 12))
                        sep = int(rng.integers(2, 7))
                        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.35))
                        R[i0, m] += amp
                        R[i0 + sep, m] -= float(rng.uniform(0.75, 1.0)) * amp
            elif dist < 0.33:
                a_tr = np.clip((u_depth - rng.uniform(0.15, 0.45)) / rng.uniform(0.25, 0.55), 0.0, 1.0)
                if rng.random() < 0.7:
                    a_tr = 1.0 - a_tr
                Rs = np.empty_like(R)
                for m in range(M):
                    Rs[:, m] = np.convolve(R[:, m], g_sm, mode="same")
                Rs *= math.sqrt(float(np.mean(R ** 2)) / max(float(np.mean(Rs ** 2)), 1e-12))
                w_m = float(rng.uniform(0.35, 0.85)) * a_tr
                R = np.sqrt(1.0 - w_m) * R + np.sqrt(w_m) * Rs

            # Fix 1 training augmentation: broad frequency-independent depth amplitude intercept a0
            if rng.random() < 0.60:
                g = float(rng.uniform(-1.8, 1.8))
                R = R * np.exp(g * (u_depth - 0.5))

            X = W @ R
            Y0 = A @ X

            if 0.33 <= dist < 0.47:
                Am = Am_bank[int(rng.integers(0, len(Am_bank)))]
                Xm = Am @ X
                d_s = int(rng.integers(40, 105))
                rc = float(rng.uniform(0.12, 0.32))
                Y0[d_s:, :] -= rc * Xm[: N_SAMPLES - d_s, :]
                if rng.random() < 0.5 and 2 * d_s < N_SAMPLES:
                    Y0[2 * d_s :, :] += (rc ** 2) * Xm[: N_SAMPLES - 2 * d_s, :]
            elif 0.47 <= dist < 0.62:
                fo = float(rng.uniform(26.0, 42.0))
                fh = fo + float(rng.uniform(16.0, 30.0))
                Y0 = apply_stretch_operator(Y0, DT_S, f_onset=fo, f_hi=fh, strength=float(rng.uniform(0.4, 1.4)))

            snr_db = float(rng.uniform(12.0, 38.0))
            Yb, _ = add_noise_snr(Y0, snr_db, rng)
            S[idx] = extract_summary_stats_v2(Yb, DT_S, return_details=False)["s"]
            Th[idx, 0] = eta
            Th[idx, 1] = c2
            idx += 1

        if (ti + 1) % 600 == 0:
            print(f"    [DRSim_v2]    {ti + 1}/{n_theta} param sets", flush=True)
    return S, Th


# =============================================================================
# 2. Tier Evaluator (All 14 Methods + 5 Backends + All 4 Gate Modes!)
# =============================================================================


def evaluate_tier(
    tier_name: str,
    blocks: list[tuple[np.ndarray, np.ndarray, float]],
    eta_true: float,
    c2_true_1e3: float,
    estimators: dict[str, Any],
    a0_sens_models: dict[str, BayesStudentTSR] | None = None,
    run_backends: bool = True,
) -> dict[str, Any]:
    q_true = float("inf") if eta_true <= 1e-9 else 1000.0 / eta_true
    feats_v1: list[dict[str, Any]] = []
    feats_v2: list[dict[str, Any]] = []
    preds_by_m: dict[str, list[dict[str, Any]]] = {m: [] for m in FRONTEND_METHODS_ALL}
    ols_v2_preds: list[dict[str, Any]] = []
    repo_v2_preds: list[dict[str, Any]] = []
    a0_preds: dict[str, list[dict[str, Any]]] = (
        {k: [] for k in a0_sens_models} if a0_sens_models else {}
    )

    for _, Y_obs, _ in blocks:
        f1 = extract_summary_stats_v1(Y_obs, DT_S, return_details=True)
        f2 = extract_summary_stats_v2(Y_obs, DT_S, return_details=True)
        feats_v1.append(f1)
        feats_v2.append(f2)
        for m in FRONTEND_METHODS_ALL:
            ft = f1 if m in V1_FEAT_METHODS else f2
            preds_by_m[m].append(estimators[m](ft, eta_true))
        ols_v2_preds.append(predict_ols_sr(f2, eta_true))
        repo_v2_preds.append(predict_repo_sr(f2, eta_true))
        if a0_sens_models:
            for ak, amod in a0_sens_models.items():
                a0_preds[ak].append(amod.predict(f2, eta_true))

    fe_summary = {
        m: eval_frontend_metrics(preds_by_m[m], eta_true=eta_true, c2_true_1e3=c2_true_1e3)
        for m in FRONTEND_METHODS_ALL
    }
    fe_extra_v2 = {
        "OLS_SR_v2": eval_frontend_metrics(ols_v2_preds, eta_true=eta_true, c2_true_1e3=c2_true_1e3),
        "Repo_SR_v2": eval_frontend_metrics(repo_v2_preds, eta_true=eta_true, c2_true_1e3=c2_true_1e3),
    }
    a0_summary = (
        {ak: eval_frontend_metrics(a0_preds[ak], eta_true=eta_true, c2_true_1e3=c2_true_1e3) for ak in a0_preds}
        if a0_sens_models
        else {}
    )

    be_nogate: dict[str, Any] = {}
    be_hard95: dict[str, Any] = {}
    gate_compare: dict[str, dict[str, Any]] = {}

    if run_backends:
        X_all = np.concatenate([b[0] for b in blocks], axis=1)

        def _eval_ref(name: str, fn) -> None:
            t0 = time.perf_counter()
            outs = [fn(Xb, Yb, sn, bi) for bi, (Xb, Yb, sn) in enumerate(blocks)]
            dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(blocks), 1)
            met = eval_backend_metrics(X_all, np.concatenate(outs, axis=1), DT_S)
            met["time_ms"] = dt_ms
            be_nogate[name] = met
            be_hard95[name] = dict(met)

        _eval_ref("Uncomp", lambda Xb, Yb, sn, bi: Yb)
        _eval_ref("Oracle_UQW", lambda Xb, Yb, sn, bi: run_uqw(Yb, q_true, 0.05, DT_S, FREF_HZ, sigma_n=sn))
        _eval_ref(
            "Oracle_UQW_Bent",
            lambda Xb, Yb, sn, bi: run_uqw(Yb, q_true, 0.05, DT_S, FREF_HZ, sigma_n=sn, c2_guard_1e3=max(c2_true_1e3, 0.0)),
        )
        _eval_ref("UQW_Wide_Q50", lambda Xb, Yb, sn, bi: run_uqw(Yb, 50.0, 0.447, DT_S, FREF_HZ, sigma_n=feats_v2[bi]["sigma_n_blind"]))
        _eval_ref("UQW_Wide_Q80", lambda Xb, Yb, sn, bi: run_uqw(Yb, 80.0, 0.447, DT_S, FREF_HZ, sigma_n=feats_v2[bi]["sigma_n_blind"]))

        for m in FRONTEND_METHODS_ALL:
            pm = preds_by_m[m]
            f_list = feats_v1 if m in V1_FEAT_METHODS else feats_v2
            has_c2 = m in C2_CAPABLE_METHODS
            fe_ms = float(fe_summary[m]["time_ms"])

            # Compute per-block NoGate outputs once for all 5 analytic families
            t0 = time.perf_counter()
            outs_uqw_ng = []
            for bi, (_, Yb, _) in enumerate(blocks):
                qh, slq, _, _ = apply_null_gate(pm[bi], "NoGate")
                outs_uqw_ng.append(run_uqw(Yb, qh, slq, DT_S, FREF_HZ, sigma_n=f_list[bi]["sigma_n_blind"]))
            t_uqw = (time.perf_counter() - t0) * 1000.0 / len(blocks)

            t0 = time.perf_counter()
            if has_c2:
                outs_uqwb_ng = []
                for bi, (_, Yb, _) in enumerate(blocks):
                    qh, slq, c2g, _ = apply_null_gate(pm[bi], "NoGate")
                    outs_uqwb_ng.append(run_uqw(Yb, qh, slq, DT_S, FREF_HZ, sigma_n=f_list[bi]["sigma_n_blind"], c2_guard_1e3=c2g))
                t_uqwb = (time.perf_counter() - t0) * 1000.0 / len(blocks)
            else:
                outs_uqwb_ng = outs_uqw_ng
                t_uqwb = t_uqw

            t0 = time.perf_counter()
            outs_sym_ng = []
            for bi, (_, Yb, _) in enumerate(blocks):
                qh, slq, _, _ = apply_null_gate(pm[bi], "NoGate")
                outs_sym_ng.append(run_uqw_sym20(Yb, qh, slq, DT_S, FREF_HZ, sigma_n=f_list[bi]["sigma_n_blind"]))
            t_sym = (time.perf_counter() - t0) * 1000.0 / len(blocks)

            t0 = time.perf_counter()
            if has_c2:
                outs_symb_ng = []
                for bi, (_, Yb, _) in enumerate(blocks):
                    qh, slq, c2g, _ = apply_null_gate(pm[bi], "NoGate")
                    outs_symb_ng.append(run_uqw_sym20(Yb, qh, slq, DT_S, FREF_HZ, sigma_n=f_list[bi]["sigma_n_blind"], c2_guard_1e3=c2g))
                t_symb = (time.perf_counter() - t0) * 1000.0 / len(blocks)
            else:
                outs_symb_ng = outs_sym_ng
                t_symb = t_sym

            t0 = time.perf_counter()
            outs_sc_ng = []
            for bi, (_, Yb, _) in enumerate(blocks):
                qh, _, _, _ = apply_null_gate(pm[bi], "NoGate")
                outs_sc_ng.append(run_sc_a_dense(Yb, qh, DT_S, FREF_HZ, FP_DEFAULT_HZ, n_iter=180))
            t_sc = (time.perf_counter() - t0) * 1000.0 / len(blocks)

            def _score_list(lst: list[np.ndarray], dt_b: float, act_flags: list[bool]) -> dict[str, float]:
                mm = eval_backend_metrics(X_all, np.concatenate(lst, axis=1), DT_S)
                mm["time_ms"] = dt_b
                mm["total_time_ms"] = dt_b + fe_ms
                mm["active_frac"] = float(np.mean(act_flags))
                return mm

            act_ng = [apply_null_gate(pm[bi], "NoGate")[3] for bi in range(len(blocks))]
            be_nogate[f"UQW_Adapt__{m}"] = _score_list(outs_uqw_ng, t_uqw, act_ng)
            be_nogate[f"UQW_Adapt_Bent__{m}"] = _score_list(outs_uqwb_ng, t_uqwb, act_ng)
            be_nogate[f"UQWSym20_Adapt__{m}"] = _score_list(outs_sym_ng, t_sym, act_ng)
            be_nogate[f"UQWSym20_Adapt_Bent__{m}"] = _score_list(outs_symb_ng, t_symb, act_ng)
            be_nogate[f"SC_a_Dense__{m}"] = _score_list(outs_sc_ng, t_sc, act_ng)

            # Reuse exact per-block outputs when Hard95 is active (and eta_hat > 1.0 -> identical Q, sig, c2g!)
            act_95: list[bool] = []
            o_u95, o_ub95, o_s95, o_sb95, o_sc95 = [], [], [], [], []
            for bi, (_, Yb, _) in enumerate(blocks):
                qh95, slq95, c2g95, is_a95 = apply_null_gate(pm[bi], "Hard95")
                qh0, _, _, is_a0 = apply_null_gate(pm[bi], "NoGate")
                act_95.append(is_a95)
                if not is_a95:
                    o_u95.append(Yb)
                    o_ub95.append(Yb)
                    o_s95.append(Yb)
                    o_sb95.append(Yb)
                    o_sc95.append(Yb)
                elif is_a0 and abs(qh95 - qh0) < 1e-12:
                    o_u95.append(outs_uqw_ng[bi])
                    o_ub95.append(outs_uqwb_ng[bi])
                    o_s95.append(outs_sym_ng[bi])
                    o_sb95.append(outs_symb_ng[bi])
                    o_sc95.append(outs_sc_ng[bi])
                else:
                    sn_b = f_list[bi]["sigma_n_blind"]
                    o_u95.append(run_uqw(Yb, qh95, slq95, DT_S, FREF_HZ, sigma_n=sn_b))
                    o_ub95.append(run_uqw(Yb, qh95, slq95, DT_S, FREF_HZ, sigma_n=sn_b, c2_guard_1e3=c2g95 if has_c2 else 0.0))
                    o_s95.append(run_uqw_sym20(Yb, qh95, slq95, DT_S, FREF_HZ, sigma_n=sn_b))
                    o_sb95.append(run_uqw_sym20(Yb, qh95, slq95, DT_S, FREF_HZ, sigma_n=sn_b, c2_guard_1e3=c2g95 if has_c2 else 0.0))
                    o_sc95.append(run_sc_a_dense(Yb, qh95, DT_S, FREF_HZ, FP_DEFAULT_HZ, n_iter=180))

            be_hard95[f"UQW_Adapt__{m}"] = _score_list(o_u95, t_uqw, act_95)
            be_hard95[f"UQW_Adapt_Bent__{m}"] = _score_list(o_ub95, t_uqwb, act_95)
            be_hard95[f"UQWSym20_Adapt__{m}"] = _score_list(o_s95, t_sym, act_95)
            be_hard95[f"UQWSym20_Adapt_Bent__{m}"] = _score_list(o_sb95, t_symb, act_95)
            be_hard95[f"SC_a_Dense__{m}"] = _score_list(o_sc95, t_sc, act_95)

            # Full 4-gate Fix 3 comparison on UQW_Adapt_Bent & UQW_Adapt
            gc_m: dict[str, Any] = {}
            for gm in GATE_MODES:
                if gm == "NoGate":
                    gc_m["UQW_Adapt_Bent__NoGate"] = be_nogate[f"UQW_Adapt_Bent__{m}"]
                    gc_m["UQW_Adapt__NoGate"] = be_nogate[f"UQW_Adapt__{m}"]
                    continue
                if gm == "Hard95":
                    gc_m["UQW_Adapt_Bent__Hard95"] = be_hard95[f"UQW_Adapt_Bent__{m}"]
                    gc_m["UQW_Adapt__Hard95"] = be_hard95[f"UQW_Adapt__{m}"]
                    continue
                ou, oub, af = [], [], []
                for bi, (_, Yb, _) in enumerate(blocks):
                    qhg, slqg, c2gg, is_ag = apply_null_gate(pm[bi], gm)
                    qh0, _, _, is_a0 = apply_null_gate(pm[bi], "NoGate")
                    af.append(is_ag)
                    if not is_ag:
                        ou.append(Yb)
                        oub.append(Yb)
                    elif gm == "Hard90" and is_a0 and abs(qhg - qh0) < 1e-12:
                        ou.append(outs_uqw_ng[bi])
                        oub.append(outs_uqwb_ng[bi])
                    else:
                        sn_b = f_list[bi]["sigma_n_blind"]
                        ou.append(run_uqw(Yb, qhg, slqg, DT_S, FREF_HZ, sigma_n=sn_b))
                        oub.append(
                            run_uqw(Yb, qhg, slqg, DT_S, FREF_HZ, sigma_n=sn_b, c2_guard_1e3=c2gg if has_c2 else 0.0)
                        )
                gc_m[f"UQW_Adapt__{gm}"] = _score_list(ou, t_uqw, af)
                gc_m[f"UQW_Adapt_Bent__{gm}"] = _score_list(oub, t_uqwb, af)
            gate_compare[m] = gc_m

    print(
        f"  [{tier_name:24s}] MAE: "
        f"Bay1={fe_summary['Bayes_StudentT_SR_v1']['mae_eta']:5.2f} "
        f"BayF1={fe_summary['Bayes_StudentT_SR_fix1']['mae_eta']:5.2f} "
        f"Bay2={fe_summary['Bayes_StudentT_SR_v2']['mae_eta']:5.2f} | "
        f"NPE1={fe_summary['NPE_DR_v1']['mae_eta']:5.2f} "
        f"NPE2={fe_summary['NPE_DR_v2']['mae_eta']:5.2f} | "
        f"RNPE1={fe_summary['RNPE_DR_v1']['mae_eta']:5.2f} "
        f"RNPE2={fe_summary['RNPE_DR_v2']['mae_eta']:5.2f} "
        f"(CI90={fe_summary['RNPE_DR_v2']['ci90_cov']:.2f}, act95={fe_summary['Bayes_StudentT_SR_v2']['act_rate_hard95']:.2f})",
        flush=True,
    )

    return {
        "eta_true": float(eta_true),
        "q_true": None if not np.isfinite(q_true) else float(q_true),
        "c2_true_1e3": float(c2_true_1e3),
        "n_blocks": len(blocks),
        "mean_log_snr_high_v1": float(np.mean([f["s"][18] for f in feats_v1])),
        "mean_log_snr_high_v2": float(np.mean([f["s"][18] for f in feats_v2])),
        "frontend": fe_summary,
        "frontend_extra_v2": fe_extra_v2,
        "sigma_a0_sensitivity": a0_summary,
        "backend_nogate": be_nogate,
        "backend_hard95": be_hard95,
        "gate_compare": gate_compare,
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
        Y, sn = add_noise_snr(A @ X, snr_db, rng)
        out.append((X, Y, sn))
    return out


# =============================================================================
# 3. Main Formal Execution
# =============================================================================


def main() -> None:
    t_all = time.perf_counter()
    (ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "v1_prereg_archive").mkdir(parents=True, exist_ok=True)

    print("=== [WP-1 1/4] Loading read-only v1 checkpoints & simulating 100% synthetic v2 data ===", flush=True)
    npe_dr_v1 = NPEEnsemble.load(str(V1_CKPT_DIR / "npe_dr_ensemble.npz"))
    gmm_dr_v1 = FullCovGMM.load(str(V1_CKPT_DIR / "gmm_dr.npz"))
    rnpe_dr_v1 = RNPEEstimator(
        npe_dr_v1, gmm_dr_v1, rho=0.20, tau_spike=0.16, tau_slab=2.00, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=SEED_BASE + 60,
    )

    ts = time.perf_counter()
    S_cl_tr, Th_cl_tr = simulate_clean_v2(n_theta=2000, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 1001)
    S_cl_va, Th_cl_va = simulate_clean_v2(n_theta=300, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 1002)
    t_sim_cl = time.perf_counter() - ts
    print(f"  Clean_v2 sim: tr={S_cl_tr.shape}, va={S_cl_va.shape} in {t_sim_cl:.1f} s", flush=True)

    ts = time.perf_counter()
    S_dr_tr, Th_dr_tr = simulate_dr_v2(n_theta=3000, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 1003)
    S_dr_va, Th_dr_va = simulate_dr_v2(n_theta=400, blocks_per_theta=8, M=M_PRIMARY, seed=SEED_BASE + 1004)
    t_sim_dr = time.perf_counter() - ts
    print(f"  DR_v2 sim:    tr={S_dr_tr.shape}, va={S_dr_va.shape} in {t_sim_dr:.1f} s", flush=True)

    print("\n=== [WP-1 2/4] Training NPE_Clean_v2, NPE_DR_v2 & fitting v2 GMMs ===", flush=True)
    npe_cl_v2 = NPEEnsemble(out_dim=1, n_members=3, n_comp=8, hidden=128, seed=SEED_BASE + 1010)
    info_cl = npe_cl_v2.fit(S_cl_tr, Th_cl_tr, S_cl_va, Th_cl_va, epochs=42, batch_size=256, lr=2e-3)
    npe_cl_v2.save(str(ROOT / "checkpoints" / "npe_clean_v2_ensemble.npz"))
    print(f"  NPE_Clean_v2 val_nll={info_cl['mean_val_nll_std']:.4f} ({info_cl['train_time_s']:.1f} s)", flush=True)

    npe_dr_v2 = NPEEnsemble(out_dim=2, n_members=3, n_comp=8, hidden=144, seed=SEED_BASE + 1020)
    info_dr = npe_dr_v2.fit(S_dr_tr, Th_dr_tr, S_dr_va, Th_dr_va, epochs=45, batch_size=256, lr=2e-3)
    npe_dr_v2.save(str(ROOT / "checkpoints" / "npe_dr_v2_ensemble.npz"))
    print(f"  NPE_DR_v2    val_nll={info_dr['mean_val_nll_std']:.4f} ({info_dr['train_time_s']:.1f} s)", flush=True)

    tg = time.perf_counter()
    gmm_cl_v2 = FullCovGMM(n_components=28, reg_covar=0.05, seed=SEED_BASE + 1030)
    ll_cl = gmm_cl_v2.fit(npe_cl_v2.standardize(S_cl_tr, clip_val=8.0), n_iter=35, max_samples=12000)
    gmm_cl_v2.save(str(ROOT / "checkpoints" / "gmm_clean_v2.npz"))

    gmm_dr_v2 = FullCovGMM(n_components=36, reg_covar=0.06, seed=SEED_BASE + 1040)
    ll_dr = gmm_dr_v2.fit(npe_dr_v2.standardize(S_dr_tr, clip_val=8.0), n_iter=35, max_samples=14000)
    gmm_dr_v2.save(str(ROOT / "checkpoints" / "gmm_dr_v2.npz"))
    t_gmm = time.perf_counter() - tg
    print(f"  GMM_v2 fit: clean_ll={ll_cl:.2f}, dr_ll={ll_dr:.2f} ({t_gmm:.1f} s)", flush=True)

    rnpe_cl_v2 = RNPEEstimator(
        npe_cl_v2, gmm_cl_v2, rho=0.20, tau_spike=0.14, tau_slab=1.80, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=SEED_BASE + 1050,
    )
    rnpe_dr_v2 = RNPEEstimator(
        npe_dr_v2, gmm_dr_v2, rho=0.20, tau_spike=0.16, tau_slab=2.00, nu_slab=2.0,
        n_chains=4, n_burn=32, n_keep=8, thin=2, seed=SEED_BASE + 1060,
    )

    bayes_v1 = BayesStudentTSR(n_eta=91, n_c2=71, nu=3.0, a0_prior="gh_v1", sigma_a0=0.35)
    bayes_v2 = BayesStudentTSR(n_eta=91, n_c2=71, nu=3.0, a0_prior="gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0)

    a0_sens_models = {
        "gh_v1_0p35": bayes_v1,
        "gauss_0p35": BayesStudentTSR(91, 71, 3.0, "gaussian", 0.35, 41, 4.0),
        "gauss_0p75": BayesStudentTSR(91, 71, 3.0, "gaussian", 0.75, 41, 4.0),
        "gauss_1p25": BayesStudentTSR(91, 71, 3.0, "gaussian", 1.25, 41, 4.0),
        "gauss_2p00_v2": bayes_v2,
        "gauss_4p00": BayesStudentTSR(91, 71, 3.0, "gaussian", 4.00, 51, 5.0),
        "gauss_inf": BayesStudentTSR(91, 71, 3.0, "gaussian", float("inf"), 51, 5.0),
        "profile_free": BayesStudentTSR(91, 71, 3.0, "profile", float("inf"), 51, 5.0),
        "studentt_nu2_0p35": BayesStudentTSR(91, 71, 3.0, "student_t", 0.35, 51, 5.0),
    }

    estimators = {
        "OLS_SR": predict_ols_sr,
        "Repo_SR": predict_repo_sr,
        "Huber_Quad_SR_v1": lambda ft, et: predict_huber_quad_sr(ft, et, sig_a0_prior=0.45, a0_bound=2.5),
        "Huber_Quad_SR_fix1": lambda ft, et: predict_huber_quad_sr(ft, et, sig_a0_prior=10.0, a0_bound=6.0),
        "Huber_Quad_SR_v2": lambda ft, et: predict_huber_quad_sr(ft, et, sig_a0_prior=10.0, a0_bound=6.0),
        "Bayes_StudentT_SR_v1": bayes_v1.predict,
        "Bayes_StudentT_SR_fix1": bayes_v2.predict,  # Fix1 on v1 OOB features!
        "Bayes_StudentT_SR_v2": bayes_v2.predict,    # Fix1 + Fix2 on v2 in-band features!
        "NPE_DR_v1": npe_dr_v1.predict,
        "RNPE_DR_v1": rnpe_dr_v1.predict,
        "NPE_Clean_v2": npe_cl_v2.predict,
        "RNPE_Clean_v2": rnpe_cl_v2.predict,
        "NPE_DR_v2": npe_dr_v2.predict,
        "RNPE_DR_v2": rnpe_dr_v2.predict,
    }

    print("\n=== [WP-1 3/4] Running Paired Suites T1 - T5 ===", flush=True)
    suites: dict[str, Any] = {}

    # T1_ConstQ (exact same seeds as rnpe_qest_gate0_20261207!)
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
        suites["T1_ConstQ"][name] = evaluate_tier(name, blks, 1000.0 / qv, 0.0, estimators, a0_sens_models)

    # T2_OOD (T2a-T2g exact paired + NEW strictly unseen T2h1_HighCut_60Hz & T2h2_HighCut_70Hz!)
    W25 = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    A50 = atten_matrix(50.0, N_SAMPLES, DT_S, FREF_HZ)
    A80 = atten_matrix(80.0, N_SAMPLES, DT_S, FREF_HZ)
    suites["T2_OOD"] = {}

    blks_2a = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 201, c2_1e3=1.32)
    suites["T2_OOD"]["T2a_PosBend_Volve"] = evaluate_tier("T2a_PosBend_Volve", blks_2a, 20.0, 1.32, estimators, a0_sens_models)

    blks_2b = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 202, c2_1e3=-0.80)
    suites["T2_OOD"]["T2b_NegBend_Ctrl"] = evaluate_tier("T2b_NegBend_Ctrl", blks_2b, 20.0, -0.80, estimators, a0_sens_models)

    blks_2c = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "thinbed_tuning", SEED_BASE + 203, c2_1e3=0.0)
    suites["T2_OOD"]["T2c_ThinBed_Tuning"] = evaluate_tier("T2c_ThinBed_Tuning", blks_2c, 20.0, 0.0, estimators, a0_sens_models)

    rng_2d = np.random.default_rng(SEED_BASE + 204)
    blks_2d = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2d)
        X = W25 @ R
        Ym = add_slow_multiples(X, A50 @ X, DT_S, delay_samp=55, refl=0.38, n_orders=3, q_mult=400.0)
        Y, sn = add_noise_snr(Ym, 25.0, rng_2d)
        blks_2d.append((X, Y, sn))
    suites["T2_OOD"]["T2d_SlowMultiple_HF"] = evaluate_tier("T2d_SlowMultiple_HF", blks_2d, 20.0, 0.0, estimators, a0_sens_models)

    blks_2e = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, 50.0, 25.0, "narrow2broad", SEED_BASE + 205, c2_1e3=0.0)
    suites["T2_OOD"]["T2e_Narrow2Broad"] = evaluate_tier("T2e_Narrow2Broad", blks_2e, 20.0, 0.0, estimators, a0_sens_models)

    rng_2f = np.random.default_rng(SEED_BASE + 206)
    blks_2f = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2f)
        X = W25 @ R
        Ys = apply_stretch_operator(A80 @ X, DT_S, f_onset=30.0, f_hi=55.0, strength=1.7)
        Y, sn = add_noise_snr(Ys, 25.0, rng_2f)
        blks_2f.append((X, Y, sn))
    suites["T2_OOD"]["T2f_NMO_Stretch"] = evaluate_tier("T2f_NMO_Stretch", blks_2f, 12.5, 0.0, estimators, a0_sens_models)

    rng_2g = np.random.default_rng(SEED_BASE + 207)
    blks_2g = []
    for _ in range(N_BLOCKS_SYNTH):
        R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_2g)
        X = W25 @ R
        Ya = add_unseen_band_spike(A50 @ X, rng_2g, DT_S, f_lo=42.0, f_hi=54.0, amp_ratio=1.8)
        Y, sn = add_noise_snr(Ya, 25.0, rng_2g)
        blks_2g.append((X, Y, sn))
    suites["T2_OOD"]["T2g_Unseen_BandSpike"] = evaluate_tier("T2g_Unseen_BandSpike", blks_2g, 20.0, 0.0, estimators, a0_sens_models)

    # NEW strictly unseen T2h: Zero-phase 4th-order Butterworth high-cut filters at 60 Hz & 70 Hz
    for tag, fcut, sd in [("T2h1_HighCut_60Hz", 60.0, 208), ("T2h2_HighCut_70Hz", 70.0, 209)]:
        rng_hc = np.random.default_rng(SEED_BASE + sd)
        blks_hc = []
        for _ in range(N_BLOCKS_SYNTH):
            R = make_reflectivity(M_PRIMARY, N_SAMPLES, "dense_blue_synth", rng_hc)
            X = W25 @ R
            Y_raw, sn = add_noise_snr(A50 @ X, 25.0, rng_hc)
            Y_hc = apply_highcut_filter(Y_raw, f_cut_hz=fcut, dt=DT_S, order=4)
            blks_hc.append((X, Y_hc, sn))
        suites["T2_OOD"][tag] = evaluate_tier(tag, blks_hc, 20.0, 0.0, estimators, a0_sens_models)

    # T3_BlindVolve (ONLY place blind Volve reflectivity .mat is read!)
    vdata = loadmat(str(BLIND_VOLVE_MAT))
    R_volve = np.asarray(vdata["R_volve"], dtype=np.float64)
    line_names = ["ZM_IL10007", "ZN_IL10105", "ZO_IL10213"]
    X_lines = [W25 @ R_volve[:, li * 8 : (li + 1) * 8] for li in range(3)]
    t3_specs = [
        ("T3a_Volve_Q40_25dB", 40.0, 25.0, 0.0, 301),
        ("T3b_Volve_Q50_30dB", 50.0, 30.0, 0.0, 302),
        ("T3c_Volve_Q120_25dB", 120.0, 25.0, 0.0, 303),
        ("T3d_Volve_Q50_Bent_25dB", 50.0, 25.0, 1.32, 304),
    ]
    suites["T3_BlindVolve"] = {}
    t3_per_line_seed0: dict[str, Any] = {}
    for name, qv, snr, c2v, sd in t3_specs:
        eta_v = 1000.0 / qv
        Av = atten_matrix_bent(eta_v, c2v, N_SAMPLES, DT_S, FREF_HZ)
        blks = []
        ls0: dict[str, Any] = {}
        for si in range(N_SEEDS_VOLVE):
            rng_v = np.random.default_rng(SEED_BASE + sd * 10 + si)
            for li in range(3):
                Xl = X_lines[li]
                Yl, sn = add_noise_snr(Av @ Xl, snr, rng_v)
                blks.append((Xl, Yl, sn))
                if si == 0:
                    f1 = extract_summary_stats_v1(Yl, DT_S, True)
                    f2 = extract_summary_stats_v2(Yl, DT_S, True)
                    ls0[line_names[li]] = {}
                    for m in FRONTEND_METHODS_ALL:
                        pm_l = estimators[m](f1 if m in V1_FEAT_METHODS else f2, eta_v)
                        ls0[line_names[li]][m] = {
                            "eta_hat": float(pm_l["eta_hat"]),
                            "sigma_eta": float(pm_l["sigma_eta"]),
                            "c2_hat": float(pm_l["c2_hat"]),
                            "p_act_1p5": float(pm_l["p_act_1p5"]),
                        }
        suites["T3_BlindVolve"][name] = evaluate_tier(name, blks, eta_v, c2v, estimators, a0_sens_models)
        t3_per_line_seed0[name] = ls0

    # T4_Null_HighQ (exact paired seeds)
    t4_specs = [
        ("T4a_Null_Qinf_sp", float("inf"), 25.0, "stationary", 401),
        ("T4b_Null_Qinf_dc", float("inf"), 25.0, "dense_blue_synth", 402),
        ("T4c_Weak_Q300_dc", 300.0, 25.0, "dense_blue_synth", 403),
    ]
    suites["T4_Null_HighQ"] = {}
    for name, qv, snr, scen, sd in t4_specs:
        blks = _make_constq_blocks(N_BLOCKS_SYNTH, M_PRIMARY, qv, snr, scen, SEED_BASE + sd)
        eta_v = 0.0 if not np.isfinite(qv) else 1000.0 / qv
        suites["T4_Null_HighQ"][name] = evaluate_tier(name, blks, eta_v, 0.0, estimators, a0_sens_models)

    # T5_Volve_Field_Probe (read-only exploratory real Volve blocks; zero GT)
    probe_npz = np.load(str(FIELD_PROBE_NPZ))
    probe_meta = json.loads(FIELD_PROBE_MANIFEST.read_text(encoding="utf-8"))["probes"]
    field_probe: dict[str, Any] = {}
    t5_coupling: dict[str, Any] = {}
    for pname, pinfo in probe_meta.items():
        arr = np.asarray(probe_npz[pname], dtype=np.float64)
        n_b = arr.shape[0]
        f1_list = [extract_summary_stats_v1(arr[i], DT_S, True) for i in range(n_b)]
        f2_list = [extract_summary_stats_v2(arr[i], DT_S, True) for i in range(n_b)]
        res_m: dict[str, Any] = {}
        coup_m: dict[str, Any] = {}
        for m in FRONTEND_METHODS_ALL:
            fl = f1_list if m in V1_FEAT_METHODS else f2_list
            ps = [estimators[m](ft, None) for ft in fl]
            eh = np.array([p["eta_hat"] for p in ps], dtype=np.float64)
            se = np.array([p["sigma_eta"] for p in ps], dtype=np.float64)
            c2h = np.array([p["c2_hat"] for p in ps], dtype=np.float64)
            sc2 = np.array([p["sigma_c2"] for p in ps], dtype=np.float64)
            pa = np.array([p["p_act_1p5"] for p in ps], dtype=np.float64)
            mp = [p["misspec_prob"] for p in ps if p.get("misspec_prob") is not None]
            eta_med = float(np.median(eh))
            eta_mn = float(np.mean(eh))
            se_med = float(np.median(se))
            c2_med = float(np.median(c2h))
            sc2_med = float(np.median(sc2))
            q_med = None if eta_med <= 0.5 else float(1000.0 / eta_med)
            q_mn = None if eta_mn <= 0.5 else float(1000.0 / eta_mn)
            # Combine within-block posterior variance + across-block scatter for regional sigma_lnQ
            sig_eta_tot = math.sqrt(float(np.median(se) ** 2 + np.var(eh)))
            sig_lnq_med = float(np.clip(se_med / max(eta_med, 2.0), 0.05, 0.65))
            sig_lnq_tot = float(np.clip(sig_eta_tot / max(eta_med, 2.0), 0.05, 0.65))
            c2_guard = max(c2_med - 0.5 * sc2_med, 0.0)
            res_m[m] = {
                "n_blocks": int(n_b),
                "eta_mean": eta_mn,
                "eta_std_across_blocks": float(np.std(eh)),
                "eta_median": eta_med,
                "eta_q25": float(np.percentile(eh, 25)),
                "eta_q75": float(np.percentile(eh, 75)),
                "q_from_eta_mean": q_mn,
                "q_from_eta_median": q_med,
                "sigma_eta_mean": float(np.mean(se)),
                "sigma_eta_median": se_med,
                "sigma_lnq_med": sig_lnq_med,
                "sigma_lnq_total": sig_lnq_tot,
                "c2_mean_1e3": float(np.mean(c2h)),
                "c2_median_1e3": c2_med,
                "sigma_c2_median_1e3": sc2_med,
                "c2_guard_1e3": float(c2_guard),
                "p_act_mean": float(np.mean(pa)),
                "p_act_median": float(np.median(pa)),
                "act_rate_hard90": float(np.mean(pa >= 0.90)),
                "act_rate_hard95": float(np.mean(pa >= 0.95)),
                "misspec_prob": float(np.mean(mp)) if mp else None,
            }
            coup_m[m] = {
                "eta_median": eta_med,
                "Q_hat": 1e9 if q_med is None else q_med,
                "sigma_eta_median": se_med,
                "sigma_lnQ": sig_lnq_med,
                "sigma_lnQ_total": sig_lnq_tot,
                "c2_hat_1e3": c2_med,
                "sigma_c2_1e3": sc2_med,
                "c2_guard_1e3": float(c2_guard),
                "p_act_median": float(np.median(pa)),
                "act_rate_hard95": float(np.mean(pa >= 0.95)),
                "hard95_active": bool(float(np.median(pa)) >= 0.95),
            }
        field_probe[pname] = {
            "meta": pinfo,
            "mean_adj_coherence_v1": float(np.mean([f["mean_coh"] for f in f1_list])),
            "mean_adj_coherence_v2": float(np.mean([f["mean_coh"] for f in f2_list])),
            "mean_w_coh_v2": float(np.mean([f["w_coh"] for f in f2_list])),
            "mean_log_snr_mid_v1": float(np.mean([f["s"][17] for f in f1_list])),
            "mean_log_snr_high_v1": float(np.mean([f["s"][18] for f in f1_list])),
            "mean_log_snr_mid_v2": float(np.mean([f["s"][17] for f in f2_list])),
            "mean_log_snr_high_v2": float(np.mean([f["s"][18] for f in f2_list])),
            "methods": res_m,
        }
        t5_coupling[pname] = coup_m
        print(
            f"  [{pname}] logSNR_hi: v1={field_probe[pname]['mean_log_snr_high_v1']:.2f} -> "
            f"v2={field_probe[pname]['mean_log_snr_high_v2']:.2f} | "
            f"Q_med: NPE1={res_m['NPE_DR_v1']['q_from_eta_median']:.1f} -> "
            f"NPE2={res_m['NPE_DR_v2']['q_from_eta_median']:.1f} | "
            f"RNPE2={res_m['RNPE_DR_v2']['q_from_eta_median']:.1f} | "
            f"Bay2={res_m['Bayes_StudentT_SR_v2']['q_from_eta_median']:.1f} "
            f"(p_act={res_m['Bayes_StudentT_SR_v2']['p_act_median']:.2f})",
            flush=True,
        )

    # Per-band RNPE_DR_v2 misspecification profile diagnostic (clean vs T2a, T2c, T2g, T2h1)
    band_diag: dict[str, Any] = {}
    for dtag, blks_src in [
        ("T1_Q50_dc", _make_constq_blocks(20, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 701)),
        ("T2a_PosBend", blks_2a[:20]),
        ("T2c_ThinBed", blks_2c[:20]),
        ("T2g_BandSpike", blks_2g[:20]),
        ("T2h1_HighCut60", [
            (b[0], apply_highcut_filter(b[1], 60.0, DT_S, 4), b[2])
            for b in _make_constq_blocks(20, M_PRIMARY, 50.0, 25.0, "dense_blue_synth", SEED_BASE + 702)
        ]),
    ]:
        mp_v1, mp_v2 = [], []
        for bi, (_, Yb, _) in enumerate(blks_src):
            s1 = extract_summary_stats_v1(Yb, DT_S, False)["s"]
            s2 = extract_summary_stats_v2(Yb, DT_S, False)["s"]
            _, p1 = rnpe_dr_v1.denoise_summaries(s1, seed=SEED_BASE + 8000 + bi)
            _, p2 = rnpe_dr_v2.denoise_summaries(s2, seed=SEED_BASE + 9000 + bi)
            mp_v1.append(p1)
            mp_v2.append(p2)
        band_diag[dtag] = {
            "rnpe_dr_v1_p_misspec": np.mean(mp_v1, axis=0).tolist(),
            "rnpe_dr_v2_p_misspec": np.mean(mp_v2, axis=0).tolist(),
        }

    # Pre-registered WP-1 gates G1-G4 quick summary (authoritative copy also checked in render_and_audit_report.py)
    print("\n=== [WP-1 4/4] Saving results & immutable archive ===", flush=True)
    out = {
        "meta": {
            "project": "bayes_q_rtm_coupling_20261207",
            "package": "WP-1",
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
                "eta_null_min_v2": ETA_NULL_MIN_V2,
                "bayes_v2_sigma_a0": 2.0,
                "bayes_v2_n_a0": 51,
                "huber_v2_sigma_a0": 10.0,
                "frontend_methods": FRONTEND_METHODS_ALL,
                "gate_modes": list(GATE_MODES),
                "summary_names_v1": list(SUMMARY_NAMES_V1),
                "summary_names_v2": list(SUMMARY_NAMES_V2),
            },
            "training": {
                "sim_clean_v2_s": t_sim_cl,
                "sim_dr_v2_s": t_sim_dr,
                "npe_clean_v2": info_cl,
                "npe_dr_v2": info_dr,
                "gmm_clean_v2_ll": ll_cl,
                "gmm_dr_v2_ll": ll_dr,
                "gmm_v2_s": t_gmm,
                "v1_checkpoints_source": str(V1_CKPT_DIR),
            },
            "total_runtime_s": float(time.perf_counter() - t_all),
        },
        "suites": suites,
        "t3_per_line_seed0": t3_per_line_seed0,
        "t5_field_probe": field_probe,
        "rnpe_band_misspec_diag": band_diag,
    }

    res_path = ROOT / "results" / "wp1_frontend_v2.json"
    res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(res_path, ROOT / "results" / "v1_prereg_archive" / "wp1_frontend_v2.json")

    t5_path = ROOT / "results" / "wp1_t5_coupling_inputs.json"
    t5_path.write_text(json.dumps(t5_coupling, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(t5_path, ROOT / "results" / "v1_prereg_archive" / "wp1_t5_coupling_inputs.json")

    print(f"=== WP-1 DONE in {out['meta']['total_runtime_s']:.1f} s -> {res_path} ===", flush=True)


if __name__ == "__main__":
    main()
