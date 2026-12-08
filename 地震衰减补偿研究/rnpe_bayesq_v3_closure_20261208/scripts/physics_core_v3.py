"""Route 1 v3 core physics extensions: Fix-A (cliff-aware adaptive noise estimator +
bounded SNR_CAP_V3=200), uncentered alpha_b + bw_shift summary stats (Fix-B),
and 5-mode posterior null-hypothesis gate incl. smooth Ramp75_92 (Fix-C).

Read-only reuses exact frozen Kolsky operators & 1 ms analytic backends from:
  ../bayes_q_rtm_coupling_20261207/scripts/physics_core_v2.py (ZERO mutation).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_V2_SCRIPTS = _THIS_DIR.parent.parent / "bayes_q_rtm_coupling_20261207" / "scripts"
if str(_V2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_V2_SCRIPTS))

# Re-export frozen immutable constants & exact operators (read-only)
from physics_core_v2 import (  # noqa: E402, F401
    A_DENSE_SCA,
    BAND_CENTERS_HZ,
    BAND_EDGES_HZ,
    BEND_CAP_FRAC,
    BEND_F0_HZ,
    C2_MAX,
    C2_MIN,
    DT_S,
    ETA_MAX,
    ETA_MIN,
    ETA_NULL_MIN_V2,
    FP_DEFAULT_HZ,
    FREF_HZ,
    N_BANDS,
    N_SAMPLES,
    NFFT_WIN,
    SUMMARY_DIM,
    SUMMARY_NAMES_V1,
    SUMMARY_NAMES_V2,
    TAU_REF_BEND_S,
    WIN_LEN,
    WIN_STARTS,
    _huber_line_slope,
    _smooth_1d,
    _trimmed_mean,
    _weighted_time_slope,
    add_noise_snr,
    add_slow_multiples,
    add_unseen_band_spike,
    apply_highcut_filter,
    apply_stretch_operator,
    atten_matrix,
    atten_matrix_bent,
    atten_rate_exact,
    eta_to_q_logstd,
    eval_backend_metrics,
    eval_frontend_metrics,
    extract_summary_stats_v1,
    extract_summary_stats_v2,
    gain_sigma2,
    gauss_hermite_normal,
    make_reflectivity,
    ricker_wavelet,
    run_sc_a_dense,
    run_uqw,
    run_uqw_sym20,
    wavelet_matrix,
    weighted_median_1d,
)

# Pre-registered v3 constants
SNR_CAP_V3: float = 200.0
DYN_FLOOR_V3: float = 1e-4  # 40 dB dynamic-range floor for high-cut mode
OOB_FLAT_MIN_HZ: float = 85.0
OOB_FLAT_MAX_HZ: float = 120.0
GATE_MODES_V3: tuple[str, ...] = ("NoGate", "Hard90", "Hard95", "SoftProb", "Ramp75_92")
RAMP_P_LO: float = 0.75
RAMP_P_HI: float = 0.92

SUMMARY_NAMES_V3: tuple[str, ...] = tuple(
    [f"alpha_{c:.1f}Hz" for c in BAND_CENTERS_HZ]
    + [
        "fc_shallow_Hz",
        "fc_shift_Hz_per_s",
        "bw_shallow_Hz",
        "eta_proxy_low",
        "eta_proxy_high",
        "bw_shift_Hz_per_s",
        "log_snr_mid_v3",
        "log_snr_high_v3",
        "hf_depth_curv",
    ]
)


def _fit_exp_tail_plus_floor(
    f_seg: np.ndarray, p_seg: np.ndarray, n0_lo: float, n0_hi: float
) -> float:
    """Fast 1D grid search for non-negative flat noise floor N0 in P(f) ~= c*exp(b*f) + N0
    when the upper safe band [36, f_safe] is still signal-dominated (high-Q + high-cut!).
    Uses log-scale RSS with weak preference against subtracting steep signal tail.
    """
    n0_lo = max(float(n0_lo), 1e-18)
    n0_hi = max(float(n0_hi), n0_lo * 1.001)
    if len(f_seg) < 4:
        return n0_lo
    x = f_seg - float(np.mean(f_seg))
    xx = float(np.dot(x, x))
    if xx < 1e-12:
        return n0_lo
    # Include candidates spanning [n0_lo, n0_hi] in log space
    cands = np.geomspace(n0_lo, n0_hi, 25)
    y_min = float(np.min(p_seg))
    cands = cands[cands < 0.85 * y_min]
    if len(cands) == 0:
        return min(n0_lo, 0.25 * max(y_min, 1e-18))

    best_n0 = float(cands[0])
    best_loss = float("inf")
    log_p = np.log(np.maximum(p_seg, 1e-30))
    for n0 in cands:
        rem = np.maximum(p_seg - n0, 1e-30)
        ly = np.log(rem)
        b = float(np.dot(x, ly - np.mean(ly)) / xx)
        if b > -0.02:
            continue
        a = float(np.mean(ly))
        pred = np.exp(np.clip(a + b * x, -60.0, 40.0)) + n0
        rss = float(np.mean((log_p - np.log(np.maximum(pred, 1e-30))) ** 2))
        # Tiny conservative penalty avoiding overfitting random upward wiggle as huge N0
        loss = rss + 0.002 * math.log(max(n0 / n0_lo, 1.0))
        if loss < best_loss:
            best_loss = loss
            best_n0 = float(n0)
    return float(np.clip(best_n0, n0_lo, n0_hi))


def detect_highcut_cliff(
    freqs: np.ndarray, P_01: np.ndarray
) -> tuple[bool, float, dict[str, float]]:
    """Blind detector testing whether [85, 120] Hz contains a genuine flat white noise floor
    or has been attenuated by a high-cut / anti-alias filter.

    Returns (highcut_detected, f_safe_hz, diag).
    """
    P_sm = _smooth_1d(np.maximum(P_01, 1e-30), 5)
    pk_m = (freqs >= 8.0) & (freqs <= 60.0)
    p_pk = max(float(np.max(P_sm[pk_m])), 1e-30)

    oob_m = (freqs >= OOB_FLAT_MIN_HZ) & (freqs <= OOB_FLAT_MAX_HZ)
    up_m = (freqs >= 68.0) & (freqs <= 82.0)
    sl_m = (freqs >= 80.0) & (freqs <= 118.0)

    p_oob = _trimmed_mean(P_01[oob_m], 0.10)
    p_up = float(np.median(P_01[up_m]))

    # Linear slope of log(P_sm) in [80, 118] Hz
    f_sl = freqs[sl_m]
    lp_sl = np.log(np.maximum(P_sm[sl_m], 1e-30))
    fc_sl = f_sl - float(np.mean(f_sl))
    oob_slope = float(np.dot(fc_sl, lp_sl - np.mean(lp_sl)) / max(float(np.dot(fc_sl, fc_sl)), 1e-12))

    # Spectral flatness in [85, 120] Hz (geometric / arithmetic mean)
    po = np.maximum(P_sm[oob_m], 1e-30)
    oob_flatness = float(math.exp(float(np.mean(np.log(po)))) / max(float(np.mean(po)), 1e-30))

    above_floor = p_oob >= 5.0e-6 * p_pk
    slope_flat = abs(oob_slope) <= 0.065
    no_drop = p_oob >= 0.25 * max(p_up, 1e-30)
    flat_ok = oob_flatness >= 0.45

    highcut = not (above_floor and slope_flat and no_drop and flat_ok)

    f_safe = 56.0
    if highcut:
        # Locate sharp cliff above 44 Hz strictly from smoothed spectrum
        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
        lp = np.log(np.maximum(P_sm, 1e-30))
        dlog = np.gradient(lp, df)
        # Note: a 25 Hz Ricker unattenuated has dlog ~ -0.24 /Hz at 50 Hz;
        # a high-cut filter steepens sharply below -0.45 /Hz or drops < 5e-5 * p_pk.
        cliff_idx = np.where(
            (freqs >= 46.0) & ((dlog < -0.45) | (P_sm < 2.0e-5 * p_pk))
        )[0]
        if len(cliff_idx) > 0:
            f_cliff = float(freqs[int(cliff_idx[0])])
            f_safe = float(np.clip(f_cliff - 4.0, 44.0, 56.0))
        else:
            f_safe = 56.0

    diag = {
        "p_oob_over_pk": float(p_oob / p_pk),
        "p_oob_over_up": float(p_oob / max(p_up, 1e-30)),
        "oob_slope_per_hz": oob_slope,
        "oob_flatness": oob_flatness,
        "f_safe_hz": f_safe,
    }
    return highcut, f_safe, diag


def estimate_noise_v3(
    freqs: np.ndarray,
    P_w_full: np.ndarray,
    C_w_cplx: np.ndarray,
    M: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fix-A: Cliff-aware adaptive noise PSD estimator N0_w (n_win,).

    1. Tests if [85, 120] Hz is a genuine flat white noise floor (detect_highcut_cliff).
       - If NO high-cut cliff: uses per-window 10%-trimmed mean on [85, 120] Hz
         (exact & unbiased for ALL Q in [10, Inf], fixing v2's T4 Q=Inf HF=0.43 collapse!).
    2. If high-cut cliff IS detected (e.g. unseen 60/70 Hz Butterworth or real Volve T5):
       - Strictly slices f <= f_safe (<= 56 Hz), NEVER touching dead stopband [60, 125] Hz!
       - Coherent branch (dip-invariant complex cross-spectral magnitude |C_sm|):
         handles mild lateral dip without inflating P - Re(C).
       - Incoherent branch: distinguishes flat noise plateau (|dlogP/df| <= 0.10 /Hz)
         from still-decaying high-Q Ricker signal tail (fits c*exp(b*f) + N0).
    """
    n_win = P_w_full.shape[0]
    P_01 = np.mean(P_w_full[: min(2, n_win)], axis=0)
    highcut, f_safe, hc_diag = detect_highcut_cliff(freqs, P_01)

    # Dip-invariant smoothed coherence diagnostics inside [15, 42] Hz
    ib_slice = freqs <= f_safe
    f_ib = freqs[ib_slice]
    P_ib = P_w_full[:, ib_slice]
    P_sm = np.vstack([_smooth_1d(np.maximum(P_ib[i], 1e-30), 5) for i in range(n_win)])

    if M >= 2:
        C_ib = C_w_cplx[:, ib_slice]
        C_sm_re = np.vstack([_smooth_1d(C_ib[i].real, 5) for i in range(n_win)])
        C_sm_im = np.vstack([_smooth_1d(C_ib[i].imag, 5) for i in range(n_win)])
        C_sm_mag = np.sqrt(C_sm_re ** 2 + C_sm_im ** 2)
        coh_m = (f_ib >= 15.0) & (f_ib <= min(42.0, f_safe))
        p_cb = float(np.mean(P_sm[: min(2, n_win), coh_m]))
        c_cb = float(np.mean(C_sm_mag[: min(2, n_win), coh_m]))
        mean_coh_mag = float(np.clip(c_cb / max(p_cb, 1e-30), 0.0, 1.0))
        # Finite-sample null expectation of |C_sm|/P_sm for independent white traces (k_eff ~ 3 bins)
        k_dof = max(3.0 * (M - 1), 1.0)
        coh_bias0 = min(0.886 / math.sqrt(k_dof), 0.55)
        w_coh = float(np.clip((mean_coh_mag - (coh_bias0 + 0.14)) / 0.24, 0.0, 1.0))
    else:
        C_sm_mag = np.zeros_like(P_sm)
        mean_coh_mag = 0.0
        coh_bias0 = 0.55
        w_coh = 0.0

    if not highcut:
        oob_m = (freqs >= OOB_FLAT_MIN_HZ) & (freqs <= OOB_FLAT_MAX_HZ)
        N0_w = np.empty(n_win, dtype=np.float64)
        for wi in range(n_win):
            n0 = _trimmed_mean(P_w_full[wi, oob_m], 0.10)
            p_pk = max(float(np.max(P_w_full[wi])), 1e-30)
            N0_w[wi] = max(n0, 1e-6 * p_pk, 1e-18)
        info = {
            "highcut_detected": False,
            "branch": "oob_flat",
            "f_safe_hz": f_safe,
            "mean_coh_mag": mean_coh_mag,
            "w_coh": 0.0,
            "plateau_found": True,
            **hc_diag,
        }
        return N0_w, info

    # --- High-cut mode: strictly f <= f_safe (<= 56 Hz) ---
    p_pk_w = np.maximum(np.max(P_sm[:, (f_ib >= 8.0) & (f_ib <= f_safe)], axis=1), 1e-18)
    p_pk_0 = max(float(np.max(p_pk_w)), 1e-18)
    pass_m = (f_ib >= 15.0) & (f_ib <= f_safe)

    # 1) Dip-invariant coherent residual noise
    N0_coh = np.empty(n_win, dtype=np.float64)
    if M >= 2:
        for wi in range(n_win):
            active = pass_m & (P_sm[wi] >= 0.01 * p_pk_w[wi])
            if np.sum(active) < 4:
                active = pass_m
            inc = np.maximum(P_sm[wi, active] - C_sm_mag[wi, active], 0.0)
            n_c = float(np.percentile(inc, 25))
            N0_coh[wi] = float(np.clip(n_c, DYN_FLOOR_V3 * p_pk_w[wi], 0.5 * p_pk_w[wi]))
    else:
        N0_coh[:] = DYN_FLOOR_V3 * p_pk_w

    # 2) Incoherent branch: flat-plateau check vs steep high-Q signal-tail fit
    df = float(f_ib[1] - f_ib[0]) if len(f_ib) > 1 else 1.0
    tail_m = (f_ib >= 38.0) & (f_ib <= f_safe)
    if np.sum(tail_m) < 4:
        tail_m = (f_ib >= 34.0) & (f_ib <= f_safe)
    f_tail = f_ib[tail_m]

    plat_vals: list[float] = []
    tail_q20: list[float] = []
    fit_vals: list[float] = []
    win_indices = list(range(1, n_win)) if n_win >= 2 else [0]
    for wi in win_indices:
        lp_w = np.log(np.maximum(P_sm[wi], 1e-30))
        dlog_w = np.gradient(lp_w, df)
        p_t = P_sm[wi, tail_m]
        dl_t = dlog_w[tail_m]
        q20 = float(np.percentile(p_t, 20))
        tail_q20.append(q20)

        flat_bins = (np.abs(dl_t) <= 0.095) & (f_tail >= 40.0)
        # Protect against local narrowband spike bump (require power < 0.08 * p_pk_0)
        if np.sum(flat_bins) >= 3 and float(np.median(p_t[flat_bins])) < 0.08 * p_pk_0:
            plat_vals.append(float(np.percentile(p_t[flat_bins], 30)) / 0.88)
        else:
            # Steep signal tail (high-Q + high-cut): upper-bound floor tightly!
            n_lo = DYN_FLOOR_V3 * p_pk_0
            n_hi = min(0.22 * q20, 0.08 * p_pk_0)
            fit_vals.append(_fit_exp_tail_plus_floor(f_tail, p_t, n_lo, max(n_hi, n_lo * 1.1)))

    if len(plat_vals) >= 1:
        ps = np.sort(np.asarray(plat_vals, dtype=np.float64))
        if len(ps) >= 2 and ps[1] <= 4.0 * max(ps[0], 1e-18):
            n_inc = float(0.70 * ps[0] + 0.30 * ps[1])
        else:
            n_inc = float(ps[0])
        plateau_found = True
        branch = "inband_plateau" if w_coh < 0.5 else "inband_coh_blend"
    else:
        # All deep windows still steeply decaying -> signal-dominated high-Q high-cut!
        n_inc = float(np.min(fit_vals)) if fit_vals else DYN_FLOOR_V3 * p_pk_0
        plateau_found = False
        branch = "inband_tail_fit" if w_coh < 0.5 else "inband_coh_blend"

    n_inc = float(np.clip(n_inc, DYN_FLOOR_V3 * p_pk_0, 0.25 * p_pk_0))
    N0_incoh = np.full(n_win, n_inc, dtype=np.float64)

    N0_w = np.exp(
        w_coh * np.log(np.maximum(N0_coh, 1e-18))
        + (1.0 - w_coh) * np.log(np.maximum(N0_incoh, 1e-18))
    )
    N0_w = np.maximum(N0_w, DYN_FLOOR_V3 * p_pk_w)
    info = {
        "highcut_detected": True,
        "branch": branch,
        "f_safe_hz": f_safe,
        "mean_coh_mag": mean_coh_mag,
        "w_coh": w_coh,
        "plateau_found": plateau_found,
        **hc_diag,
    }
    return N0_w, info


def extract_summary_stats_v3(
    Y: np.ndarray, dt: float = DT_S, return_details: bool = True
) -> dict[str, Any]:
    """Route 1 v3 20-D summary statistics:
      - Fix-A: Cliff-aware adaptive noise estimator (exact OOB when flat, dip-invariant
               in-band / steep-tail fit when high-cut cliff detected) + SNR_CAP_V3=200.
      - Fix-B: Retains UNCENTERED alpha_b (s[0:11]) to preserve (a0, eta, c2) identifiability,
               while retaining bw_shift_rate (s[16]) invariant to strong deep reflector env_decay.
    """
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    _, M = Y2.shape
    scale = max(float(np.sqrt(np.mean(Y2 ** 2))), 1e-12)
    Yn = Y2 / scale

    hw = np.hanning(WIN_LEN)
    wnorm = float(np.sum(hw ** 2))
    freqs = np.fft.rfftfreq(NFFT_WIN, dt)
    band_masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BAND_EDGES_HZ]

    n_win = len(WIN_STARTS)
    tau_w = np.array(
        [(s + 0.5 * (WIN_LEN - 1)) * dt for s in WIN_STARTS], dtype=np.float64
    )

    P_w_full = np.empty((n_win, len(freqs)), dtype=np.float64)
    C_w_cplx = np.empty((n_win, len(freqs)), dtype=np.complex128)
    P_wb_tr = np.empty((M, n_win, N_BANDS), dtype=np.float64)
    env_w = np.empty(n_win, dtype=np.float64)

    for wi, st in enumerate(WIN_STARTS):
        seg = Yn[st : st + WIN_LEN, :]
        env_w[wi] = max(float(np.mean(seg ** 2)), 1e-18)
        X = np.fft.rfft(seg * hw[:, None], n=NFFT_WIN, axis=0)
        Pw_tr = (np.abs(X) ** 2) / wnorm
        P_w_full[wi] = np.mean(Pw_tr, axis=1)
        if M >= 2:
            C_w_cplx[wi] = np.mean(X[:, :-1] * np.conj(X[:, 1:]), axis=1) / wnorm
        else:
            C_w_cplx[wi] = 0.0
        for bi, bm in enumerate(band_masks):
            P_wb_tr[:, wi, bi] = np.mean(Pw_tr[bm, :], axis=0)

    N0_w, noise_info = estimate_noise_v3(freqs, P_w_full, C_w_cplx, M)
    sigma_n_blind = math.sqrt(max(float(np.median(N0_w)), 0.0)) * scale
    f_safe = float(noise_info["f_safe_hz"])

    P_wb = np.mean(P_wb_tr, axis=0)
    N0_col = N0_w[:, None]
    snr_wb = np.maximum(P_wb - N0_col, 0.0) / N0_col
    # When high-cut steep tail (plateau_found=False), avoid over-subtracting residual signal
    sub_fac = 0.85 if noise_info["plateau_found"] else 0.50
    P_wb_clean = np.maximum(P_wb - sub_fac * N0_col, 0.10 * N0_col)
    L_wb = np.log(P_wb_clean)

    u_wb = (snr_wb / (2.0 + snr_wb)) ** 2 + 1e-3
    alpha_b = _weighted_time_slope(L_wb, u_wb, tau_w[:, None])

    k_eff = 1.4
    dof = max(k_eff * M, 1.0)
    snr_eff = np.maximum(snr_wb, 0.35)
    var_L_wb = (1.0 / dof) * ((1.0 + 1.0 / snr_eff) ** 2)
    sw = np.sum(u_wb, axis=0, keepdims=True)
    tb = np.sum(u_wb * tau_w[:, None], axis=0, keepdims=True) / np.maximum(sw, 1e-12)
    dtau = tau_w[:, None] - tb
    den = np.sum(u_wb * dtau * dtau, axis=0) + 1e-4
    var_alpha_th = 0.25 * np.sum((u_wb * dtau) ** 2 * var_L_wb, axis=0) / (den ** 2)
    n_good_win = np.sum(snr_wb >= 1.5, axis=0)
    var_alpha_th = np.where(n_good_win >= 2, var_alpha_th, var_alpha_th + 9.0)

    # Mild variance inflation only for frequency bands strictly above a detected high-cut cliff
    if noise_info["highcut_detected"]:
        above_hc = BAND_CENTERS_HZ > (f_safe + 2.0)
        var_alpha_th = np.where(above_hc, var_alpha_th + 16.0, var_alpha_th)

    if M >= 3:
        P_jk = (M * P_wb[None, :, :] - P_wb_tr) / (M - 1.0)
        L_jk = np.log(np.maximum(P_jk - sub_fac * N0_col[None, :, :], 0.10 * N0_col[None, :, :]))
        a_jk = _weighted_time_slope(L_jk, u_wb[None, :, :], tau_w[None, :, None])
        se_jk = np.sqrt(
            ((M - 1.0) / M) * np.sum((a_jk - np.mean(a_jk, axis=0, keepdims=True)) ** 2, axis=0)
        )
        se_alpha_b = np.sqrt(0.5 * (se_jk ** 2) + 0.5 * var_alpha_th)
        se_alpha_b = np.maximum(se_alpha_b, 0.70 * np.sqrt(var_alpha_th))
    else:
        se_alpha_b = np.sqrt(var_alpha_th)

    # Keep centroid/bandwidth strictly inside [8, 56] Hz (immune to >= 60 Hz high-cut!)
    sig_mask = (freqs >= 8.0) & (freqs <= min(56.0, f_safe))
    f_sig = freqs[sig_mask]
    fc_w = np.empty(n_win, dtype=np.float64)
    bw_w = np.empty(n_win, dtype=np.float64)
    for wi in range(n_win):
        ps = np.maximum(P_w_full[wi, sig_mask] - sub_fac * N0_w[wi], 0.0)
        tot = float(np.sum(ps))
        if tot <= 1e-18:
            fc_w[wi] = 25.0
            bw_w[wi] = 10.0
        else:
            pnorm = ps / tot
            mu_f = float(np.sum(pnorm * f_sig))
            fc_w[wi] = mu_f
            bw_w[wi] = math.sqrt(max(float(np.sum(pnorm * (f_sig - mu_f) ** 2)), 1.0))

    w_env = np.array([1.0, 1.0, 0.9, 0.8], dtype=np.float64)
    fc_shift_rate = -_huber_line_slope(tau_w, fc_w, w_env, n_iter=6)
    bw_shift_rate = -_huber_line_slope(tau_w, bw_w, w_env, n_iter=6)

    inv_var_b = 1.0 / np.maximum(se_alpha_b ** 2, 0.04)
    eta_proxy_low = (1000.0 / math.pi) * _huber_line_slope(
        BAND_CENTERS_HZ[0:5], alpha_b[0:5], inv_var_b[0:5]
    )
    eta_proxy_high = (1000.0 / math.pi) * _huber_line_slope(
        BAND_CENTERS_HZ[4:10], alpha_b[4:10], inv_var_b[4:10]
    )
    env_decay = -0.5 * _huber_line_slope(tau_w, np.log(env_w), np.ones(n_win), n_iter=5)

    hf_idx = slice(4, 10)
    a_sh_hf = -0.5 * float(np.median((L_wb[1, hf_idx] - L_wb[0, hf_idx]) / (tau_w[1] - tau_w[0])))
    a_dp_hf = -0.5 * float(np.median((L_wb[3, hf_idx] - L_wb[2, hf_idx]) / (tau_w[3] - tau_w[2])))
    hf_depth_curv = a_dp_hf - a_sh_hf

    alpha_loc = weighted_median_1d(alpha_b[:10], inv_var_b[:10])
    d_alpha_b = alpha_b - alpha_loc

    # v3 summary vector: uncentered alpha_b + bw_shift_rate + bounded v3 logSNR!
    s = np.empty(SUMMARY_DIM, dtype=np.float64)
    s[:N_BANDS] = np.clip(alpha_b, -15.0, 25.0)
    s[11] = np.clip(fc_w[0], 5.0, 60.0)
    s[12] = np.clip(fc_shift_rate, -60.0, 80.0)
    s[13] = np.clip(bw_w[0], 1.0, 35.0)
    s[14] = np.clip(eta_proxy_low, -80.0, 150.0)
    s[15] = np.clip(eta_proxy_high, -80.0, 150.0)
    s[16] = np.clip(bw_shift_rate, -40.0, 40.0)
    s[17] = math.log1p(min(float(np.median(snr_wb[1:3, 3:7])), SNR_CAP_V3))
    s[18] = math.log1p(min(float(np.median(snr_wb[2:4, 6:10])), SNR_CAP_V3))
    s[19] = np.clip(hf_depth_curv, -20.0, 20.0)

    if not return_details:
        return {"s": s}

    return {
        "mode": "v3",
        "s": s,
        "alpha_b": alpha_b,
        "d_alpha_b": d_alpha_b,
        "alpha_loc": float(alpha_loc),
        "se_alpha_b": se_alpha_b,
        "band_centers_hz": BAND_CENTERS_HZ.copy(),
        "P_wb": P_wb,
        "P_wb_tr": P_wb_tr,
        "snr_wb": snr_wb,
        "u_wb": u_wb,
        "N0_w": N0_w,
        "tau_w": tau_w,
        "freqs": freqs,
        "P_w_full": P_w_full,
        "C_w_cplx": C_w_cplx,
        "noise_info": noise_info,
        "mean_coh": float(noise_info["mean_coh_mag"]),
        "w_coh": float(noise_info["w_coh"]),
        "env_decay": float(env_decay),
        "sigma_n_blind": float(sigma_n_blind),
        "M": M,
    }


def apply_null_gate_v3(
    pred: dict[str, Any],
    gate_mode: str = "Ramp75_92",
    eta_min: float = ETA_NULL_MIN_V2,
    p_lo: float = RAMP_P_LO,
    p_hi: float = RAMP_P_HI,
) -> tuple[float, float, float, bool, float]:
    """Fix-C: 5-mode posterior null-hypothesis gate returning
    (Q_use, sigma_lnQ, c2_guard_1e3, active_flag, w_act).

    Modes:
      - 'NoGate'    : legacy v1 threshold eta_hat > 1.0
      - 'Hard90'    : p_act >= 0.90 -> w=1, else Q=Inf
      - 'Hard95'    : p_act >= 0.95 -> w=1, else Q=Inf
      - 'SoftProb'  : w = p_act, eta_use = w * eta_hat
      - 'Ramp75_92' : w = clip((p_act - 0.75)/(0.92 - 0.75), 0, 1); w==0 -> exact Q=Inf!
                      (Primary 1D gate: zero-degradation null protection + preserves weak Q=120..200)
    """
    eta_hat = max(float(pred["eta_hat"]), 0.0)
    sig_eta = max(float(pred["sigma_eta"]), 0.0)
    c2_hat = float(pred.get("c2_hat", 0.0) or 0.0)
    sig_c2 = float(pred.get("sigma_c2", 0.0) or 0.0)
    c2_guard = max(c2_hat - 0.5 * sig_c2, 0.0)
    p_act = float(np.clip(pred.get("p_act_1p5", 1.0 if eta_hat > eta_min else 0.0), 0.0, 1.0))

    if gate_mode == "NoGate":
        if eta_hat <= 1.0:
            return float("inf"), 0.0, 0.0, False, 0.0
        qh, slq = eta_to_q_logstd(eta_hat, sig_eta, eta_null_thr=1.0)
        return qh, slq, c2_guard, True, 1.0

    if gate_mode == "Hard90":
        if p_act < 0.90 or eta_hat <= 0.5:
            return float("inf"), 0.0, 0.0, False, 0.0
        qh, slq = eta_to_q_logstd(eta_hat, sig_eta, eta_null_thr=0.5)
        return qh, slq, c2_guard, True, 1.0

    if gate_mode == "Hard95":
        if p_act < 0.95 or eta_hat <= 0.5:
            return float("inf"), 0.0, 0.0, False, 0.0
        qh, slq = eta_to_q_logstd(eta_hat, sig_eta, eta_null_thr=0.5)
        return qh, slq, c2_guard, True, 1.0

    if gate_mode == "SoftProb":
        w = p_act
        eta_use = w * eta_hat
        if eta_use <= 0.5:
            return float("inf"), 0.0, 0.0, False, 0.0
        q_hat = 1000.0 / eta_use
        sig_lnq = float(np.clip((w * sig_eta) / max(eta_use, 2.0), 0.05, 0.65))
        return q_hat, sig_lnq, w * c2_guard, bool(w > 0.5), w

    if gate_mode == "Ramp75_92":
        w = float(np.clip((p_act - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0))
        eta_use = w * eta_hat
        if w <= 0.0 or eta_use <= 0.5:
            return float("inf"), 0.0, 0.0, False, 0.0
        q_hat = 1000.0 / eta_use
        # Preserve relative damping cleanly without exploding sigma_lnQ when w is small
        sig_lnq = float(np.clip((w * sig_eta) / max(eta_use, 2.5), 0.05, 0.55))
        return q_hat, sig_lnq, w * c2_guard, bool(w > 0.5), w

    raise ValueError(f"Unknown gate_mode: {gate_mode}")
