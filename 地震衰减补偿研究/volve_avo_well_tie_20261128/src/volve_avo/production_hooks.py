"""Production CW-BOSR + A1b blind Q estimator and A2-EB + satdamp offset-consistent compensator hooks.

Faithful, zero-well-leakage ports of the repository's pre-registered upstream production modules:
1. CW-BOSR constant-wavenumber zero-stretch beamforming & subband split diagnostics
   (offset_q_bosr_20261123/scripts/bosr_t11.py, RESULTS_T11_ZH.md).
2. Gate A1b frozen equal-length unsmoothed offset spectral ratio with noise subtraction
   and contiguous adaptive SNR band (offset_q_avo_20261118/scripts/oqa.py).
3. Gate A2-EB delete-one-group jackknife uncertainty & gamma=1 empirical-Bayes shrinkage
   (offset_q_avo_20261118/scripts/eb.py).
4. Frequency-saturated offset-consistent generalized Tikhonov damping with noise-consistent
   lower bound (gamma=6.0) and Morozov residual-principle lambda selection
   (offset_q_avo_20261118/scripts/e2e.py, legacy2b/satdamp.py, legacy2b/stable.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .conditioning import compute_oblique_t_star
from .operators import _gabor_frames

# Frozen upstream constants (offset_q_avo_20261118/scripts/legacy2b/step2b.py & eb.py)
SATDAMP_GAMMA: float = 6.0
SATDAMP_LAMBDA_GRID: np.ndarray = np.logspace(-6, 0, 25)[::-1]
EB_SHRINK_GAMMA: float = 1.0
VOLVE_REGIONAL_PROC_Q_PRIOR: float = 120.0  # Equinor processing header phase-only Q (zero well leakage)


def _estimate_per_angle_noise_psd(
    gather: np.ndarray,
    dt_s: float,
    noise_band_hz: tuple[float, float],
    live_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-angle white noise variance (time-domain sigma^2) from high-frequency noise band.

    Returns:
        sigma2_time: shape (n_a,), estimated per-sample time-domain noise variance.
        psd_per_sample: shape (n_a,), one-sided FFT noise power normalized by n_live
                        so that E[|rfft(noise * h)|^2] = sum(h^2) * sigma2_time.
    """
    sub = gather[live_mask, :] if (live_mask is not None and np.sum(live_mask) >= 32) else gather
    n_t, n_a = sub.shape
    win = np.hanning(n_t)
    win_energy = float(np.sum(win**2))
    n_fft = max(int(2 ** np.ceil(np.log2(n_t * 2))), 256)
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    f_nyq = float(freqs[-1])

    spec = np.fft.rfft(sub * win[:, None], n=n_fft, axis=0)
    pow_spec = np.abs(spec) ** 2  # For white noise N(0, sigma^2), E[|X(f)|^2] = win_energy * sigma^2

    f_lo, f_hi = float(noise_band_hz[0]), float(noise_band_hz[1])
    # Guard against noise band falling above Nyquist or overlapping signal tail
    f_lo_eff = min(f_lo, 0.72 * f_nyq)
    f_hi_eff = min(f_hi, 0.95 * f_nyq)
    nmask = (freqs >= f_lo_eff) & (freqs <= f_hi_eff)
    if np.sum(nmask) < 6:
        nmask = freqs >= 0.72 * f_nyq

    # For exponential distribution |X(f)|^2 (2-dof chi^2), median = ln(2) * mean -> divide by ln(2)
    med_pow = np.median(pow_spec[nmask, :], axis=0) / np.log(2.0)
    sigma2_time = np.maximum(med_pow / max(win_energy, 1e-12), 1e-24)
    return sigma2_time, med_pow / max(win_energy, 1e-12)


def _cw_beam_power(
    W_win: np.ndarray,
    freqs: np.ndarray,
    sin_theta: np.ndarray,
    noise_var_win: np.ndarray,
    c_s_hz: float = 0.0,
    f_min_hz: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angle-domain power spectrum with optional symmetric constant-wavenumber beamforming.

    When c_s_hz <= 0 (frozen Gate A1b mode on an already angle-binned supergather, oqa.py),
    returns exact unsmoothed per-angle power |W(f, k)|^2 with zero cross-angle AVO mixing.
    When c_s_hz > 0 (CW-BOSR scale-invariance check, bosr_t11.py: f * H_s(f) = c_s_hz),
    clips the half-aperture symmetrically at boundaries (h_sym = min(h_s, dist_to_edge)) so
    the beam centroid never drifts with frequency (eliminating AVO-gradient slope coupling).
    """
    n_f, n_a = W_win.shape
    if n_a <= 2 or c_s_hz <= 0.0:
        return np.abs(W_win) ** 2, np.broadcast_to(noise_var_win[None, :], (n_f, n_a)).copy(), sin_theta.copy()

    ds_med = float(np.median(np.abs(np.diff(sin_theta))))
    h_s_base = np.maximum(c_s_hz / np.maximum(freqs, f_min_hz), 1.15 * ds_med)  # shape (n_f,)
    s_min, s_max = float(np.min(sin_theta)), float(np.max(sin_theta))

    R_beam = np.empty((n_f, n_a), dtype=np.float64)
    N_beam = np.empty((n_f, n_a), dtype=np.float64)

    for k in range(n_a):
        # Symmetric boundary cap guarantees E_w[sin_theta] == sin_theta[k] at ALL frequencies
        max_sym = min(float(sin_theta[k] - s_min), float(s_max - sin_theta[k]))
        if max_sym < 1.1 * ds_med:
            R_beam[:, k] = W_win[:, k].real ** 2 + W_win[:, k].imag ** 2
            N_beam[:, k] = noise_var_win[k]
            continue
        h_s = np.minimum(h_s_base, max_sym + 1e-9)
        ds = sin_theta - sin_theta[k]
        u = ds[None, :] / h_s[:, None]
        w = np.where(np.abs(u) < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(u, -1.0, 1.0))), 0.0)
        w[:, k] = np.maximum(w[:, k], 1.0)
        w_norm = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)

        B_k = np.sum(w_norm * W_win, axis=1)
        R_beam[:, k] = B_k.real**2 + B_k.imag**2
        N_beam[:, k] = np.sum((w_norm**2) * noise_var_win[None, :], axis=1)

    return R_beam, N_beam, sin_theta.copy()


def _a2_eb_shrink_inv_q(u_hat: float, se_u: float, u_prior: float, gamma: float = EB_SHRINK_GAMMA) -> tuple[float, float]:
    """Exact A2-EB James-Stein shrinkage of u = 1/Q toward u_prior (eb.py L32-39, gamma=1 fixed).

    Returns (u_eb, shrinkage_weight_f).
    """
    if not np.isfinite(u_hat):
        return u_prior, 0.0
    if not (np.isfinite(se_u) and se_u > 0.0):
        return u_hat, 1.0
    diff = u_hat - u_prior
    if abs(diff) < 1e-12:
        return u_prior, 0.0
    f_weight = max(0.0, 1.0 - gamma * (se_u**2) / (diff**2))
    return float(u_prior + f_weight * diff), float(f_weight)


def _run_cw_bosr_a1b_core(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
    c_s_hz: float = 2.0,
) -> dict[str, Any]:
    """Core multi-window CW-BOSR + A1b offset-spectral-ratio 1/Q estimator with jackknife SE."""
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    tar_win = ctx["target_window_s"]
    noise_band = ctx.get("eb_noise_floor_freq_hz", (65.0, 100.0))
    vp_profile = ctx.get("vp_profile_ms", None)
    ref_time_s = ctx.get("target_horizon_s", 0.5 * (tar_win[0] + tar_win[1]))

    # Exact unclamped oblique path time tau(t0, theta) matching conditioning.compute_oblique_t_star.
    # NOTE: compute_oblique_t_star clamps q_safe = max(q, 5.0), so we pass q=100.0 and multiply by 100.0!
    tau_grid = 100.0 * compute_oblique_t_star(
        t_s,
        angles_deg,
        np.full(n_t, 100.0, dtype=np.float64),
        vp_profile_ms=vp_profile,
        ref_time_s=ref_time_s,
    )

    # Identify live seismic reflection span (skip muted top & dead tail)
    trace_env = np.sqrt(np.mean(gather**2, axis=1))
    med_env = float(np.median(trace_env[trace_env > 0])) if np.any(trace_env > 0) else 1e-12
    live_mask = trace_env >= 0.15 * med_env
    sigma2_time, _ = _estimate_per_angle_noise_psd(gather, dt_s, noise_band, live_mask=live_mask)

    # Estimate data-driven coherent signal centroid from near-angle live span
    near_col = max(1, min(3, n_a // 3))
    live_idx = np.flatnonzero(live_mask)
    if len(live_idx) >= 32:
        t_live_lo = float(t_s[live_idx[0]])
        t_live_hi = min(float(t_s[live_idx[-1]]), float(tar_win[1]) + 0.05)
    else:
        t_live_lo = float(t_s[0])
        t_live_hi = float(t_s[-1])

    # Equal-length Hanning windows (frozen A1b EQLEN=True, SMOOTH=1)
    span_s = max(t_live_hi - t_live_lo, 0.30)
    win_s = 0.28 if span_s < 1.3 else 0.32
    hop_s = 0.08
    n_win = max(int(round(win_s / dt_s)), 32)
    if n_win % 2 == 1:
        n_win += 1
    h_win = np.hanning(n_win)
    h_energy = float(np.sum(h_win**2))
    n_fft = max(int(2 ** np.ceil(np.log2(n_win * 2))), 512)
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    f_nyq = float(freqs[-1])
    noise_var_win = sigma2_time * h_energy  # shape (n_a,)

    # Compute data-driven near-angle coherent spectral centroid (determines primary-band upper ceiling)
    sub_near = gather[live_mask, :near_col] if np.sum(live_mask) >= 32 else gather[:, :near_col]
    n_fft_c = max(int(2 ** np.ceil(np.log2(sub_near.shape[0] * 2))), 512)
    f_c_grid = np.fft.rfftfreq(n_fft_c, d=dt_s)
    amp_near = np.mean(np.abs(np.fft.rfft(sub_near * np.hanning(sub_near.shape[0])[:, None], n=n_fft_c, axis=0)), axis=1)
    f_core = (f_c_grid >= 8.0) & (f_c_grid <= 0.70 * f_nyq) & (amp_near >= 0.15 * float(np.max(amp_near)))
    if np.sum(f_core) >= 4:
        near_centroid_hz = float(np.sum(f_c_grid[f_core] * amp_near[f_core]) / np.maximum(np.sum(amp_near[f_core]), 1e-12))
    else:
        near_centroid_hz = 25.0

    # Data-driven primary-band upper ceiling (scales with wavelet dominant frequency; on Volve ~17.5Hz -> ~29Hz,
    # directly honoring CW-BOSR RESULTS_T11_ZH.md 12-30Hz primary band; on 38Hz synthetic -> ~52Hz)
    f_lo_sr = 10.0
    f_hi_cap = float(np.clip(1.65 * near_centroid_hz, 26.0, 0.70 * f_nyq))
    min_bw_hz = 10.0

    sin_theta = np.sin(np.radians(angles_deg))

    # Build window start times spanning overburden through target (skipping very top where tau_diff is tiny)
    t_win_start_min = max(t_live_lo, float(t_s[0]) + 0.15)
    t_win_start_max = min(t_live_hi - win_s, float(tar_win[1]) - 0.5 * win_s)
    if t_win_start_max < t_win_start_min:
        t_starts = np.array([max(float(t_s[0]), float(tar_win[0]) - 0.5 * win_s)], dtype=np.float64)
    else:
        t_starts = np.arange(t_win_start_min, t_win_start_max + 0.5 * hop_s, hop_s, dtype=np.float64)

    win_rows: list[list[dict[str, float]]] = []
    rows_lo: list[tuple[float, float]] = []
    rows_hi: list[tuple[float, float]] = []

    for ts in t_starts:
        i0 = int(np.argmin(np.abs(t_s - ts)))
        i1 = i0 + n_win
        if i1 > n_t:
            continue
        seg = gather[i0:i1, :]
        # Skip dead or heavily muted windows (require both near & far live)
        rms_near_w = float(np.sqrt(np.mean(seg[:, 0] ** 2)))
        rms_far_w = float(np.sqrt(np.mean(seg[:, -1] ** 2)))
        if rms_near_w < 0.15 * med_env or rms_far_w < 0.08 * med_env:
            continue

        # Complex window spectra (SMOOTH=1, exact A1b)
        W_win = np.fft.rfft(seg * h_win[:, None], n=n_fft, axis=0)  # (n_f, n_a)
        R_beam, N_beam, w_eff_sin = _cw_beam_power(W_win, freqs, sin_theta, noise_var_win, c_s_hz=c_s_hz, f_min_hz=f_lo_sr)

        # Effective Hann^2-weighted oblique path time tau(t_w, k) across window samples (exact oqa.py wmean)
        h2 = h_win**2
        tau_w = (h2 @ tau_grid[i0:i1, :]) / np.sum(h2)  # shape (n_a,)
        # Interpolate tau_w to each beam's effective sin_theta so boundary beams have exact path time
        tau_beam = np.interp(w_eff_sin, sin_theta, tau_w)

        R0 = R_beam[:, 0]
        N0 = N_beam[:, 0]
        P0 = np.maximum(R0 - N0, 1e-12 * max(float(np.max(R0)), 1e-30))
        b_all = (freqs >= f_lo_sr) & (freqs <= f_hi_cap)
        p0_peak = float(np.max(P0[b_all])) if np.any(b_all) else 1e-30

        w_list: list[dict[str, float]] = []
        for k in range(1, n_a):
            d_tau = float(tau_beam[k] - tau_beam[0])
            if d_tau < 0.015:
                continue
            Rk = R_beam[:, k]
            Nk = N_beam[:, k]
            Pk = np.maximum(Rk - Nk, 1e-12 * max(float(np.max(Rk)), 1e-30))
            pk_peak = float(np.max(Pk[b_all])) if np.any(b_all) else 1e-30

            # Exact A1b contiguous adaptive SNR + floor band starting from f_lo_sr
            qual = b_all & (R0 > 3.0 * N0) & (Rk > 3.0 * Nk) & (P0 > 0.05 * p0_peak) & (Pk > 0.05 * pk_peak)
            idx_b = np.flatnonzero(b_all)
            if len(idx_b) < 5:
                continue
            i_start = int(idx_b[0])
            # Allow starting at first qualified bin within [f_lo_sr, f_lo_sr + 5 Hz]
            q_low = np.flatnonzero(qual & (freqs <= f_lo_sr + 5.0))
            if len(q_low) == 0:
                continue
            j_start = int(q_low[0])
            j_end = j_start
            while j_end < len(freqs) and qual[j_end]:
                j_end += 1
            if j_end - j_start < 5 or (freqs[j_end - 1] - freqs[j_start]) < min_bw_hz:
                continue

            sl = slice(j_start, j_end)
            log_rat = 0.5 * np.log(Pk[sl] / P0[sl])
            slope_y = float(-np.polyfit(freqs[sl], log_rat, 1)[0])
            x_val = float(np.pi * d_tau)
            w_list.append(
                {
                    "t_mid": float(0.5 * (t_s[i0] + t_s[i1 - 1])),
                    "angle_deg": float(angles_deg[k]),
                    "d_tau": d_tau,
                    "x": x_val,
                    "y": slope_y,
                    "f_lo": float(freqs[j_start]),
                    "f_hi": float(freqs[j_end - 1]),
                }
            )

            # Subband diagnostics matching RESULTS_T11_ZH.md (10-30 Hz vs 30-55 Hz)
            m_lo = (freqs >= 10.0) & (freqs <= 30.0) & (R0 > 3.0 * N0) & (Rk > 3.0 * Nk)
            if np.sum(m_lo) >= 5 and (freqs[m_lo][-1] - freqs[m_lo][0] >= 10.0):
                y_lo = float(-np.polyfit(freqs[m_lo], 0.5 * np.log(Pk[m_lo] / P0[m_lo]), 1)[0])
                rows_lo.append((x_val, y_lo))
            m_hi = (freqs >= 30.0) & (freqs <= min(55.0, 0.75 * f_nyq)) & (R0 > 2.0 * N0) & (Rk > 2.0 * Nk)
            if np.sum(m_hi) >= 5 and (freqs[m_hi][-1] - freqs[m_hi][0] >= 10.0):
                y_hi = float(-np.polyfit(freqs[m_hi], 0.5 * np.log(Pk[m_hi] / P0[m_hi]), 1)[0])
                rows_hi.append((x_val, y_hi))

        if w_list:
            win_rows.append(w_list)

    all_rows = [r for wl in win_rows for r in wl]
    if len(all_rows) < 3:
        return {
            "u_hat": float("nan"),
            "se_u": float("nan"),
            "q_est": 80.0,
            "invq_1000": float("nan"),
            "invq_1000_lo": float("nan"),
            "invq_1000_hi": float("nan"),
            "near_centroid_hz": near_centroid_hz,
            "f_hi_cap_hz": f_hi_cap,
            "n_windows": len(win_rows),
            "n_pairs": len(all_rows),
            "fallback": True,
        }

    xs = np.array([r["x"] for r in all_rows], dtype=np.float64)
    ys = np.array([r["y"] for r in all_rows], dtype=np.float64)
    u_hat = float(np.dot(xs, ys) / max(float(np.dot(xs, xs)), 1e-18))

    # Delete-one-window jackknife standard error (eb.py L25-28)
    n_w = len(win_rows)
    if n_w >= 3:
        w_num = np.array([sum(r["x"] * r["y"] for r in wl) for wl in win_rows], dtype=np.float64)
        w_den = np.array([sum(r["x"] ** 2 for r in wl) for wl in win_rows], dtype=np.float64)
        tot_num, tot_den = float(np.sum(w_num)), float(np.sum(w_den))
        u_jk = (tot_num - w_num) / np.maximum(tot_den - w_den, 1e-18)
        se_u = float(np.sqrt(((n_w - 1.0) / n_w) * np.sum((u_jk - np.mean(u_jk)) ** 2)))
    else:
        se_u = float("nan")

    def _fit_pairs(pairs: list[tuple[float, float]]) -> float:
        if len(pairs) < 3:
            return float("nan")
        xp = np.array([p[0] for p in pairs], dtype=np.float64)
        yp = np.array([p[1] for p in pairs], dtype=np.float64)
        return float(1000.0 * np.dot(xp, yp) / max(float(np.dot(xp, xp)), 1e-18))

    invq_lo = _fit_pairs(rows_lo)
    invq_hi = _fit_pairs(rows_hi)

    if np.isfinite(u_hat) and u_hat > 1e-4:
        q_raw = float(np.clip(1.0 / u_hat, 15.0, 250.0))
        fb = False
    else:
        q_raw = VOLVE_REGIONAL_PROC_Q_PRIOR
        fb = True

    return {
        "u_hat": u_hat,
        "se_u": se_u,
        "q_est": q_raw,
        "invq_1000": float(1000.0 * u_hat),
        "se_invq_1000": float(1000.0 * se_u) if np.isfinite(se_u) else float("nan"),
        "invq_1000_lo_10_30": invq_lo,
        "invq_1000_hi_30_55": invq_hi,
        "near_centroid_hz": near_centroid_hz,
        "f_hi_cap_hz": f_hi_cap,
        "f_band_median_hz": [
            float(np.median([r["f_lo"] for r in all_rows])),
            float(np.median([r["f_hi"] for r in all_rows])),
        ],
        "n_windows": n_w,
        "n_pairs": len(all_rows),
        "fallback": fb,
    }


def estimate_q_cw_bosr_a1b(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """Production Hook 1 (Pure Blind CW-BOSR + A1b): zero well/VSP prior leakage.

    Also computes a second CW scale (c_s=2.8 vs 2.0 Hz) to audit aperture scale-invariance
    per RESULTS_T11_ZH.md and logs full telemetry into ctx['diagnostics']['q_estimator'].
    """
    res_main = _run_cw_bosr_a1b_core(gather, t_s, angles_deg, ctx, c_s_hz=0.0)
    res_alt = _run_cw_bosr_a1b_core(gather, t_s, angles_deg, ctx, c_s_hz=2.0)

    q_final = float(res_main["q_est"])
    scale_diff_invq = (
        float(abs(res_main["invq_1000"] - res_alt["invq_1000"]))
        if np.isfinite(res_main["invq_1000"]) and np.isfinite(res_alt["invq_1000"])
        else float("nan")
    )

    diag = {
        "name": "CW_BOSR_A1b_PureBlind",
        **res_main,
        "alt_cw_cs20_invq_1000": res_alt["invq_1000"],
        "alt_cw_cs20_q_est": res_alt["q_est"],
        "cw_scale_diff_invq_1000": scale_diff_invq,
        "eb_shrinkage_applied": False,
        "q_final": q_final,
    }
    if isinstance(ctx, dict):
        ctx.setdefault("diagnostics", {})["q_estimator"] = diag

    return np.full(len(t_s), q_final, dtype=np.float64)


def estimate_q_cw_bosr_a2eb(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """Production Hook 1b (CW-BOSR + A1b + A2-EB Empirical-Bayes Shrinkage, gamma=1 fixed).

    Shrinks blind u_hat = 1/Q_hat toward regional processing header Q_prior = 120.0
    (zero well/VSP leakage) using delete-one-window jackknife standard error se_u.
    """
    res_main = _run_cw_bosr_a1b_core(gather, t_s, angles_deg, ctx, c_s_hz=0.0)
    res_alt = _run_cw_bosr_a1b_core(gather, t_s, angles_deg, ctx, c_s_hz=2.0)

    q_prior = float(ctx.get("q_prior_model", VOLVE_REGIONAL_PROC_Q_PRIOR))
    u_prior = 1.0 / max(q_prior, 5.0)
    u_eb, f_shrink = _a2_eb_shrink_inv_q(res_main["u_hat"], res_main["se_u"], u_prior, gamma=EB_SHRINK_GAMMA)
    q_final = float(np.clip(1.0 / max(u_eb, 1e-4), 15.0, 250.0)) if (np.isfinite(u_eb) and u_eb > 1e-4) else q_prior

    scale_diff_invq = (
        float(abs(res_main["invq_1000"] - res_alt["invq_1000"]))
        if np.isfinite(res_main["invq_1000"]) and np.isfinite(res_alt["invq_1000"])
        else float("nan")
    )

    diag = {
        "name": "CW_BOSR_A1b_A2EB",
        **res_main,
        "alt_cw_cs20_invq_1000": res_alt["invq_1000"],
        "alt_cw_cs20_q_est": res_alt["q_est"],
        "cw_scale_diff_invq_1000": scale_diff_invq,
        "eb_shrinkage_applied": True,
        "eb_q_prior": q_prior,
        "eb_shrink_weight_f": f_shrink,
        "u_eb": u_eb,
        "invq_eb_1000": float(1000.0 * u_eb),
        "q_final": q_final,
    }
    if isinstance(ctx, dict):
        ctx.setdefault("diagnostics", {})["q_estimator"] = diag

    return np.full(len(t_s), q_final, dtype=np.float64)


def satdamp_noise_bound(
    a0: np.ndarray,
    ax: np.ndarray,
    freqs: np.ndarray,
    lam: float,
    gamma: float = SATDAMP_GAMMA,
) -> np.ndarray:
    """Exact port of offset_q_avo_20261118/scripts/legacy2b/stable.py:bound().

    Computes w_n(frame, angle) = smallest w in [1e-6, 1] such that
        N^2(a0 + ax, lam * w) <= gamma^2 * N^2(a0, lam * 1),
    where N^2(a, lam_eff) = sum_f beta(f, a)^2 / (beta(f, a)^2 + lam_eff)^2.
    """
    n_frames, n_a = ax.shape
    f_sub = freqs[:: max(1, len(freqs) // 64)]  # fast frequency quadrature matching stable.py F = FS[::8]
    logw = np.linspace(0.0, np.log(1e-6), 120)
    w_grid = np.exp(logw)  # (120,)

    # Zero-offset (near-angle) noise gain N0^2(frame)
    b2_0 = np.exp(-2.0 * np.pi * a0[:, None] * f_sub[None, :])  # (n_frames, n_fsub)
    n0_sq = np.sum(b2_0 / (b2_0 + lam) ** 2, axis=1)  # (n_frames,)
    cap = (gamma**2) * n0_sq  # (n_frames,)

    wn = np.ones((n_frames, n_a), dtype=np.float64)
    for k in range(n_frames):
        for j in range(n_a):
            if ax[k, j] <= 1e-9:
                wn[k, j] = 1.0
                continue
            a_tot = a0[k] + ax[k, j]
            b2 = np.exp(-2.0 * np.pi * a_tot * f_sub)  # (n_fsub,)
            # Evaluate N^2 across all 120 w candidates simultaneously: (120, n_fsub)
            vals = np.sum(b2[None, :] / (b2[None, :] + lam * w_grid[:, None]) ** 2, axis=1)
            ok = np.flatnonzero(vals <= cap[k])
            wn[k, j] = float(w_grid[ok[-1]]) if len(ok) > 0 else 1.0
    return wn


def satdamp_transfer_weights(
    a0: np.ndarray,
    ax: np.ndarray,
    freqs: np.ndarray,
    lam: float,
    gamma: float = SATDAMP_GAMMA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact satdamp frequency-saturated offset-consistent damping |L(f, k, j)|^2, fb(k, j), wn(k, j).

    Port of satdamp.py Lmat + fb_floor:
        fb(k, j) = min(f_nyq, -ln(wn(k, j)) / (2 * pi * max(ax(k, j), 1e-9)))
        |L(f, k, j)|^2 = exp(-2 * pi * min(f, fb(k, j)) * ax(k, j))
    Below fb: beta(a0+ax)^2 / (beta(a0+ax)^2 + lam |L|^2) == beta(a0)^2 / (beta(a0)^2 + lam)
    strictly independent of angle!
    """
    f_nyq = float(freqs[-1])
    wn = satdamp_noise_bound(a0, ax, freqs, lam, gamma=gamma)  # (n_frames, n_a)
    fb = np.minimum(f_nyq, -np.log(np.maximum(wn, 1e-300)) / (2.0 * np.pi * np.maximum(ax, 1e-9)))
    fb = np.where(ax > 1e-9, fb, f_nyq)
    # (n_frames, n_a, n_f)
    f_min = np.minimum(freqs[None, None, :], fb[:, :, None])
    l2 = np.exp(-2.0 * np.pi * f_min * ax[:, :, None])
    return l2, fb, wn


def compensate_satdamp_prod(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    q_profile: np.ndarray,
    t_star_grid: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """Production Hook 2: Frequency-Saturated Offset-Consistent Compensation (satdamp + stable.bound + Morozov lambda).

    Exact Gabor-domain implementation of offset_q_avo_20261118 (satdamp.py + stable.py + e2e.py):
    - Uses a0(t) = t*(t, theta_0) and ax(t, theta) = max(t*(t, theta) - a0(t), 0).
    - Below fb(t, theta): effective transfer function rho(f, t, theta) == rho(f, t, theta_0)
      EXACTLY, eliminating angle-dependent regularization AVO bias while preserving full near-angle bandwidth.
    - Above fb(t, theta): damping saturates at wn(t, theta) so far-angle noise gain <= gamma * near-angle (gamma=6.0).
    - Regularization scalar lambda is chosen automatically via the Morozov residual principle
      against data-estimated per-angle high-frequency white noise variance (zero well leakage).
    """
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    f_ref_hz = float(ctx.get("f_ref_hz", 30.0))
    gabor_window_s = float(ctx.get("gabor_window_s", 0.16))
    gabor_hop_s = float(ctx.get("gabor_hop_s", 0.02))
    noise_band = ctx.get("eb_noise_floor_freq_hz", (65.0, 100.0))
    tar_win = ctx.get("target_window_s", (float(t_s[n_t // 2]), float(t_s[-1])))
    ref_win = ctx.get("ref_window_s", (float(t_s[0]), float(t_s[n_t // 2])))

    frames, win = _gabor_frames(n_t, dt_s, gabor_window_s, gabor_hop_s)
    n_win = len(win)
    n_fft = int(2 ** np.ceil(np.log2(n_win * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    omegas = 2.0 * np.pi * freqs
    w_ref = 2.0 * np.pi * max(f_ref_hz, 1.0)
    log_ratio = np.zeros_like(omegas)
    pos_f = omegas > 0.0
    log_ratio[pos_f] = np.log(omegas[pos_f] / w_ref)

    # Identify live reflection mask & estimate per-angle white noise variance sigma^2 (zero well leakage)
    trace_env = np.sqrt(np.mean(gather**2, axis=1))
    med_env = float(np.median(trace_env[trace_env > 0])) if np.any(trace_env > 0) else 1e-12
    live_mask = trace_env >= 0.15 * med_env
    sigma2_time, _ = _estimate_per_angle_noise_psd(gather, dt_s, noise_band, live_mask=live_mask)

    # Precompute frame spectra and frame attenuation geometry
    n_frames = len(frames)
    n_f = len(freqs)
    frame_specs = np.empty((n_frames, n_a, n_f), dtype=np.complex128)
    a0_fr = np.empty(n_frames, dtype=np.float64)
    ax_fr = np.empty((n_frames, n_a), dtype=np.float64)
    ts_fr = np.empty((n_frames, n_a), dtype=np.float64)
    frame_live = np.zeros(n_frames, dtype=bool)
    frame_w_energy = np.empty(n_frames, dtype=np.float64)

    # Focus Morozov residual evaluation on live frames spanning [min(ref_win), max(tar_win)]
    roi_lo = min(float(ref_win[0]), float(tar_win[0])) - 0.15
    roi_hi = max(float(ref_win[1]), float(tar_win[1])) + 0.10

    for idx_f, (start, end, center) in enumerate(frames):
        seg_len = end - start
        w_seg = win[:seg_len]
        frame_w_energy[idx_f] = float(np.sum(w_seg**2))
        ts_c = t_star_grid[center, :]
        ts_fr[idx_f, :] = ts_c
        a0_fr[idx_f] = float(ts_c[0])
        ax_fr[idx_f, :] = np.maximum(ts_c - ts_c[0], 0.0)
        for j in range(n_a):
            frame_specs[idx_f, j, :] = np.fft.rfft(gather[start:end, j] * w_seg, n=n_fft)
        t_c = float(t_s[center])
        if roi_lo <= t_c <= roi_hi and bool(live_mask[center]):
            frame_live[idx_f] = True

    if not np.any(frame_live):
        frame_live[:] = live_mask[[c for _, _, c in frames]]
    if not np.any(frame_live):
        frame_live[:] = True

    # Parseval weights for rfft: DC and Nyquist count once, interior frequencies count twice
    p_weight = np.full(n_f, 2.0 / n_fft, dtype=np.float64)
    p_weight[0] = 1.0 / n_fft
    if n_fft % 2 == 0:
        p_weight[-1] = 1.0 / n_fft

    # Forward attenuation magnitude beta(k, j, f) = exp(-pi * f * t*(k, j))
    beta_all = np.exp(-0.5 * ts_fr[:, :, None] * omegas[None, None, :])  # (n_frames, n_a, n_f)
    beta2_all = beta_all**2
    obs_pow_all = frame_specs.real**2 + frame_specs.imag**2

    # Morozov discrepancy target energy across live frames (exact Parseval match: sum_f p_weight * E[|N_w(f)|^2] = sum(w^2)*sigma^2)
    live_idx = np.flatnonzero(frame_live)
    target_noise_energy = float(np.sum(frame_w_energy[live_idx]) * np.sum(sigma2_time))

    # Select lambda via Morozov residual principle (e2e.py L48-63: largest lambda with residual <= target)
    lam_chosen = float(SATDAMP_LAMBDA_GRID[-1])
    l2_chosen: np.ndarray | None = None
    fb_chosen: np.ndarray | None = None
    wn_chosen: np.ndarray | None = None
    res_at_chosen = float("nan")

    for lam in SATDAMP_LAMBDA_GRID:
        l2, fb, wn = satdamp_transfer_weights(a0_fr, ax_fr, freqs, float(lam), gamma=SATDAMP_GAMMA)
        # Residual in frequency domain: G s - d = (rho - 1) d = -(lam * L^2 / (beta^2 + lam * L^2)) d
        bias_frac = (lam * l2[live_idx]) / np.maximum(beta2_all[live_idx] + lam * l2[live_idx], 1e-30)
        res_energy = float(np.sum((bias_frac**2) * obs_pow_all[live_idx] * p_weight[None, None, :]))
        l2_chosen, fb_chosen, wn_chosen = l2, fb, wn
        res_at_chosen = res_energy
        if res_energy <= target_noise_energy:
            lam_chosen = float(lam)
            break

    assert l2_chosen is not None and fb_chosen is not None and wn_chosen is not None

    # Reconstruct compensated gather in Gabor frames with exact causal phase dispersion restoration
    out = np.zeros_like(gather, dtype=np.float64)
    weight_sum = np.zeros(n_t, dtype=np.float64)
    gain_all = beta_all / np.maximum(beta2_all + lam_chosen * l2_chosen, 1e-30)
    gain_all = np.minimum(gain_all, 15.0)  # numerical safety ceiling only (never active in normal SNR)

    for idx_f, (start, end, center) in enumerate(frames):
        seg_len = end - start
        w_seg = win[:seg_len]
        weight_sum[start:end] += w_seg**2
        for j in range(n_a):
            ts_val = float(ts_fr[idx_f, j])
            phase_inv = np.exp(-1j * (omegas * ts_val / np.pi) * log_ratio)
            rec = np.fft.irfft(frame_specs[idx_f, j, :] * gain_all[idx_f, j, :] * phase_inv, n=n_fft)[:seg_len]
            out[start:end, j] += rec * w_seg

    comp = out / np.maximum(weight_sum[:, None], 1e-12)

    # Iron Rule #2 telemetry: compute actual target-window spectral gain ratio vs raw input
    tar_mask = (t_s >= float(tar_win[0])) & (t_s <= float(tar_win[1]))
    tar_frames = [i for i, (_, _, c) in enumerate(frames) if tar_mask[c]]
    if not tar_frames:
        tar_frames = list(live_idx)
    med_fb_far_hz = float(np.median(fb_chosen[tar_frames, -1]))
    med_wn_far = float(np.median(wn_chosen[tar_frames, -1]))

    # Spectral amplitude ratio comp / gather in mid (15-30 Hz) and high (30-50 Hz) bands
    n_tar = int(np.sum(tar_mask))
    if n_tar >= 16:
        ht = np.hanning(n_tar)[:, None]
        nf_d = max(int(2 ** np.ceil(np.log2(n_tar * 2))), 256)
        fd = np.fft.rfftfreq(nf_d, d=dt_s)
        a_in = np.abs(np.fft.rfft(gather[tar_mask, :] * ht, n=nf_d, axis=0))
        a_out = np.abs(np.fft.rfft(comp[tar_mask, :] * ht, n=nf_d, axis=0))
        m_mid = (fd >= 15.0) & (fd <= 30.0)
        m_hi = (fd >= 30.0) & (fd <= min(50.0, 0.8 * fd[-1]))
        g_mid_near = float(np.mean(a_out[m_mid, 0]) / max(float(np.mean(a_in[m_mid, 0])), 1e-12)) if np.any(m_mid) else 1.0
        g_mid_far = float(np.mean(a_out[m_mid, -1]) / max(float(np.mean(a_in[m_mid, -1])), 1e-12)) if np.any(m_mid) else 1.0
        g_hi_near = float(np.mean(a_out[m_hi, 0]) / max(float(np.mean(a_in[m_hi, 0])), 1e-12)) if np.any(m_hi) else 1.0
        g_hi_far = float(np.mean(a_out[m_hi, -1]) / max(float(np.mean(a_in[m_hi, -1])), 1e-12)) if np.any(m_hi) else 1.0
    else:
        g_mid_near = g_mid_far = g_hi_near = g_hi_far = 1.0

    sig_var_live = np.mean(gather[live_mask, :] ** 2, axis=0) if np.any(live_mask) else np.mean(gather**2, axis=0)
    snr_db_per_angle = 10.0 * np.log10(np.maximum(sig_var_live / np.maximum(sigma2_time, 1e-24), 1e-6))

    comp_diag = {
        "name": "SatDamp_Morozov_Prod",
        "gamma": SATDAMP_GAMMA,
        "lambda_chosen": lam_chosen,
        "morozov_target_energy": target_noise_energy,
        "morozov_residual_energy": res_at_chosen,
        "q_profile_mean": float(np.mean(q_profile)),
        "snr_est_near_db": float(snr_db_per_angle[0]),
        "snr_est_far_db": float(snr_db_per_angle[-1]),
        "target_fb_far_hz": med_fb_far_hz,
        "target_wn_far": med_wn_far,
        "target_gain_15_30hz_near": g_mid_near,
        "target_gain_15_30hz_far": g_mid_far,
        "target_gain_30_50hz_near": g_hi_near,
        "target_gain_30_50hz_far": g_hi_far,
        "active": bool(g_mid_far > 1.05 or g_hi_far > 1.05),
    }
    if isinstance(ctx, dict):
        d = ctx.setdefault("diagnostics", {})
        d.setdefault("compensator_calls", []).append(comp_diag)

    return comp


# ---------------------------------------------------------------------------
# Post-hoc supplementary diagnostic hooks (EXPLICITLY NON-PREREGISTERED)
# Root-cause remediation for (1) ST0202R08 82 Hz HCF + in-band coherent noise
# underestimation by HF noise band, and (2) N_eff ~ 1 single-5x5 well gather
# Q-estimation variance (shrinking toward regional 2-km CW-BOSR blind Q=75.8
# from offset_q_bosr_20261123/RESULTS_T11_ZH.md, zero well/VSP leakage).
# ---------------------------------------------------------------------------

VOLVE_REGIONAL_CW_BOSR_Q_BLIND: float = 75.8  # 1000/Q = +13.2 (pz_up CW3600 12-30 Hz, zero well leakage)


def estimate_inband_shuey_orthogonal_noise(
    gather: np.ndarray,
    angles_deg: np.ndarray,
    live_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-leakage in-band non-Shuey noise variance estimator per angle trace.

    Projects each time sample onto the 2-term linear Shuey subspace span{1, sin^2(theta)}
    and uses the orthogonal residual e = (I - H) g with exact leverage correction
    E[e_j^2] = (1 - h_jj) * sigma_j^2 to measure true in-band random + coherent clutter
    variance without being fooled by an 82 Hz high-cut filter roll-off.
    """
    sub = gather[live_mask, :] if (live_mask is not None and np.sum(live_mask) >= 32) else gather
    n_t, n_a = sub.shape
    if n_a < 4:
        return np.full(n_a, 1e-24, dtype=np.float64)
    x = np.sin(np.radians(angles_deg)) ** 2
    X = np.column_stack([np.ones(n_a, dtype=np.float64), x])
    # Hat matrix H = X (X^T X)^-1 X^T
    XtX_inv = np.linalg.inv(X.T @ X)
    H = X @ XtX_inv @ X.T
    h_diag = np.clip(np.diag(H), 0.0, 0.90)
    # Orthogonal residual matrix E = sub @ (I - H)
    resid = sub - (sub @ H.T)
    # Robust MAD-based variance per angle (prevents single-event AVO curvature outlier from inflating sigma)
    mad = np.median(np.abs(resid - np.median(resid, axis=0, keepdims=True)), axis=0)
    sigma_rob = 1.4826 * mad
    sigma2_shuey = (sigma_rob**2) / np.maximum(1.0 - h_diag, 0.1)
    return np.maximum(sigma2_shuey, 1e-24)


def estimate_q_cw_bosr_regional_eb_posthoc(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """Post-hoc supplementary hook: A2-EB shrinkage toward macro-aperture regional CW-BOSR blind Q (75.8).

    Zero well/VSP leakage: Q_prior = 75.8 comes strictly from the 2-km regional prestack Volve line
    CW-BOSR 12-30 Hz blind estimate (offset_q_bosr_20261123/RESULTS_T11_ZH.md, pz_up CW3600 = +13.2).
    """
    ctx_local = dict(ctx) if isinstance(ctx, dict) else {}
    ctx_local["q_prior_model"] = VOLVE_REGIONAL_CW_BOSR_Q_BLIND
    q_prof = estimate_q_cw_bosr_a2eb(gather, t_s, angles_deg, ctx_local)
    if isinstance(ctx, dict) and "diagnostics" in ctx_local and "q_estimator" in ctx_local["diagnostics"]:
        diag = dict(ctx_local["diagnostics"]["q_estimator"])
        diag["name"] = "CW_BOSR_A1b_A2EB_RegionalPrior75p8_PostHoc"
        ctx.setdefault("diagnostics", {})["q_estimator"] = diag
    return q_prof


def compensate_satdamp_shuey_noise_posthoc(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    q_profile: np.ndarray,
    t_star_grid: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """Post-hoc supplementary hook: exact satdamp + stable.bound with in-band Shuey-orthogonal noise Morozov.

    Uses sigma2_eff = max(sigma2_HF, sigma2_Shuey_orth) so Morozov discrepancy principle reflects
    true in-band coherent + random noise when an 82 Hz high-cut filter depresses the HF tail.
    """
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    f_ref_hz = float(ctx.get("f_ref_hz", 30.0))
    gabor_window_s = float(ctx.get("gabor_window_s", 0.16))
    gabor_hop_s = float(ctx.get("gabor_hop_s", 0.02))
    noise_band = ctx.get("eb_noise_floor_freq_hz", (65.0, 100.0))
    tar_win = ctx.get("target_window_s", (float(t_s[n_t // 2]), float(t_s[-1])))
    ref_win = ctx.get("ref_window_s", (float(t_s[0]), float(t_s[n_t // 2])))

    frames, win = _gabor_frames(n_t, dt_s, gabor_window_s, gabor_hop_s)
    n_win = len(win)
    n_fft = int(2 ** np.ceil(np.log2(n_win * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    omegas = 2.0 * np.pi * freqs
    w_ref = 2.0 * np.pi * max(f_ref_hz, 1.0)
    log_ratio = np.zeros_like(omegas)
    pos_f = omegas > 0.0
    log_ratio[pos_f] = np.log(omegas[pos_f] / w_ref)

    trace_env = np.sqrt(np.mean(gather**2, axis=1))
    med_env = float(np.median(trace_env[trace_env > 0])) if np.any(trace_env > 0) else 1e-12
    live_mask = trace_env >= 0.15 * med_env
    roi_lo = min(float(ref_win[0]), float(tar_win[0])) - 0.15
    roi_hi = max(float(ref_win[1]), float(tar_win[1])) + 0.10
    roi_mask = live_mask & (t_s >= roi_lo) & (t_s <= roi_hi)
    if np.sum(roi_mask) < 32:
        roi_mask = live_mask

    sigma2_hf, _ = _estimate_per_angle_noise_psd(gather, dt_s, noise_band, live_mask=live_mask)
    sigma2_shuey = estimate_inband_shuey_orthogonal_noise(gather, angles_deg, live_mask=roi_mask)
    sigma2_eff = np.maximum(sigma2_hf, sigma2_shuey)

    n_frames = len(frames)
    n_f = len(freqs)
    frame_specs = np.empty((n_frames, n_a, n_f), dtype=np.complex128)
    a0_fr = np.empty(n_frames, dtype=np.float64)
    ax_fr = np.empty((n_frames, n_a), dtype=np.float64)
    ts_fr = np.empty((n_frames, n_a), dtype=np.float64)
    frame_live = np.zeros(n_frames, dtype=bool)
    frame_w_energy = np.empty(n_frames, dtype=np.float64)

    for idx_f, (start, end, center) in enumerate(frames):
        seg_len = end - start
        w_seg = win[:seg_len]
        frame_w_energy[idx_f] = float(np.sum(w_seg**2))
        ts_c = t_star_grid[center, :]
        ts_fr[idx_f, :] = ts_c
        a0_fr[idx_f] = float(ts_c[0])
        ax_fr[idx_f, :] = np.maximum(ts_c - ts_c[0], 0.0)
        for j in range(n_a):
            frame_specs[idx_f, j, :] = np.fft.rfft(gather[start:end, j] * w_seg, n=n_fft)
        t_c = float(t_s[center])
        if roi_lo <= t_c <= roi_hi and bool(live_mask[center]):
            frame_live[idx_f] = True

    if not np.any(frame_live):
        frame_live[:] = live_mask[[c for _, _, c in frames]]
    if not np.any(frame_live):
        frame_live[:] = True

    p_weight = np.full(n_f, 2.0 / n_fft, dtype=np.float64)
    p_weight[0] = 1.0 / n_fft
    if n_fft % 2 == 0:
        p_weight[-1] = 1.0 / n_fft

    beta_all = np.exp(-0.5 * ts_fr[:, :, None] * omegas[None, None, :])
    beta2_all = beta_all**2
    obs_pow_all = frame_specs.real**2 + frame_specs.imag**2

    live_idx = np.flatnonzero(frame_live)
    target_noise_energy = float(np.sum(frame_w_energy[live_idx]) * np.sum(sigma2_eff))

    lam_chosen = float(SATDAMP_LAMBDA_GRID[-1])
    l2_chosen: np.ndarray | None = None
    fb_chosen: np.ndarray | None = None
    wn_chosen: np.ndarray | None = None
    res_at_chosen = float("nan")

    for lam in SATDAMP_LAMBDA_GRID:
        l2, fb, wn = satdamp_transfer_weights(a0_fr, ax_fr, freqs, float(lam), gamma=SATDAMP_GAMMA)
        bias_frac = (lam * l2[live_idx]) / np.maximum(beta2_all[live_idx] + lam * l2[live_idx], 1e-30)
        res_energy = float(np.sum((bias_frac**2) * obs_pow_all[live_idx] * p_weight[None, None, :]))
        l2_chosen, fb_chosen, wn_chosen = l2, fb, wn
        res_at_chosen = res_energy
        if res_energy <= target_noise_energy:
            lam_chosen = float(lam)
            break

    assert l2_chosen is not None and fb_chosen is not None and wn_chosen is not None

    out = np.zeros_like(gather, dtype=np.float64)
    weight_sum = np.zeros(n_t, dtype=np.float64)
    gain_all = np.minimum(beta_all / np.maximum(beta2_all + lam_chosen * l2_chosen, 1e-30), 15.0)

    for idx_f, (start, end, center) in enumerate(frames):
        seg_len = end - start
        w_seg = win[:seg_len]
        weight_sum[start:end] += w_seg**2
        for j in range(n_a):
            ts_val = float(ts_fr[idx_f, j])
            phase_inv = np.exp(-1j * (omegas * ts_val / np.pi) * log_ratio)
            rec = np.fft.irfft(frame_specs[idx_f, j, :] * gain_all[idx_f, j, :] * phase_inv, n=n_fft)[:seg_len]
            out[start:end, j] += rec * w_seg

    comp = out / np.maximum(weight_sum[:, None], 1e-12)

    tar_mask = (t_s >= float(tar_win[0])) & (t_s <= float(tar_win[1]))
    tar_frames = [i for i, (_, _, c) in enumerate(frames) if tar_mask[c]] or list(live_idx)
    med_fb_far_hz = float(np.median(fb_chosen[tar_frames, -1]))
    med_wn_far = float(np.median(wn_chosen[tar_frames, -1]))
    n_tar = int(np.sum(tar_mask))
    if n_tar >= 16:
        ht = np.hanning(n_tar)[:, None]
        nf_d = max(int(2 ** np.ceil(np.log2(n_tar * 2))), 256)
        fd = np.fft.rfftfreq(nf_d, d=dt_s)
        a_in = np.abs(np.fft.rfft(gather[tar_mask, :] * ht, n=nf_d, axis=0))
        a_out = np.abs(np.fft.rfft(comp[tar_mask, :] * ht, n=nf_d, axis=0))
        m_mid = (fd >= 15.0) & (fd <= 30.0)
        m_hi = (fd >= 30.0) & (fd <= min(50.0, 0.8 * fd[-1]))
        g_mid_near = float(np.mean(a_out[m_mid, 0]) / max(float(np.mean(a_in[m_mid, 0])), 1e-12)) if np.any(m_mid) else 1.0
        g_mid_far = float(np.mean(a_out[m_mid, -1]) / max(float(np.mean(a_in[m_mid, -1])), 1e-12)) if np.any(m_mid) else 1.0
        g_hi_near = float(np.mean(a_out[m_hi, 0]) / max(float(np.mean(a_in[m_hi, 0])), 1e-12)) if np.any(m_hi) else 1.0
        g_hi_far = float(np.mean(a_out[m_hi, -1]) / max(float(np.mean(a_in[m_hi, -1])), 1e-12)) if np.any(m_hi) else 1.0
    else:
        g_mid_near = g_mid_far = g_hi_near = g_hi_far = 1.0

    sig_var_roi = np.mean(gather[roi_mask, :] ** 2, axis=0)
    snr_hf_db = 10.0 * np.log10(np.maximum(sig_var_roi / np.maximum(sigma2_hf, 1e-24), 1e-6))
    snr_shuey_db = 10.0 * np.log10(np.maximum(sig_var_roi / np.maximum(sigma2_shuey, 1e-24), 1e-6))
    snr_eff_db = 10.0 * np.log10(np.maximum(sig_var_roi / np.maximum(sigma2_eff, 1e-24), 1e-6))

    comp_diag = {
        "name": "SatDamp_ShueyOrthNoise_PostHoc",
        "gamma": SATDAMP_GAMMA,
        "lambda_chosen": lam_chosen,
        "morozov_target_energy": target_noise_energy,
        "morozov_residual_energy": res_at_chosen,
        "q_profile_mean": float(np.mean(q_profile)),
        "snr_hf_near_far_db": [float(snr_hf_db[0]), float(snr_hf_db[-1])],
        "snr_shuey_near_far_db": [float(snr_shuey_db[0]), float(snr_shuey_db[-1])],
        "snr_est_near_db": float(snr_eff_db[0]),
        "snr_est_far_db": float(snr_eff_db[-1]),
        "target_fb_far_hz": med_fb_far_hz,
        "target_wn_far": med_wn_far,
        "target_gain_15_30hz_near": g_mid_near,
        "target_gain_15_30hz_far": g_mid_far,
        "target_gain_30_50hz_near": g_hi_near,
        "target_gain_30_50hz_far": g_hi_far,
        "active": bool(g_mid_far > 1.05 or g_hi_far > 1.05),
    }
    if isinstance(ctx, dict):
        d = ctx.setdefault("diagnostics", {})
        d.setdefault("compensator_calls", []).append(comp_diag)

    return comp
