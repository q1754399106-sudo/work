"""P0-5 redesigned production hooks: Multi-CMP regional CW-BOSR + A2-EB and frequency-dependent Wiener SatDamp.

Core P0-5 algorithmic redesigns (pre-registered in PLAN_ZH.md):
1. Multi-CMP regional CW-BOSR + A1b with incoherent power-spectrum pooling across spatial macro-blocks
   and delete-one-spatial-block jackknife SE -> A2-EB shrinkage (gamma=1.0, zero VSP/well Q leakage).
   Uses Shuey-orthogonal in-band noise PSD per CMP so 82 Hz HCF never fools noise subtraction.
2. Frequency-dependent Shuey-orthogonal blind Wiener regularization:
       lambda(f) = c * S_n_eff(f) / max(S_s(f), eps)
   calibrated via a single scalar safety factor c using in-band Morozov discrepancy strictly inside
   the data-driven signal passband F_sig, coupled with colored-noise frequency-saturated offset-consistent
   damping |L(f, k, j)|^2 = exp(-2*pi*min(f, fb(k, j))*ax(k, j)).
   - Strictly preserves exact angle-invariance rho(f, k, j) == rho(f, k, 0) for ALL f <= fb(k, j).
   - Completely removes the legacy hidden 15.0 hard gain cap (gain_all has zero hard clipping).
   - Logs full active-state, passband, lambda(f), and max_gain_observed telemetry (Iron Rule #2).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2

from .conditioning import compute_oblique_t_star
from .operators import _gabor_frames

SATDAMP_GAMMA: float = 6.0
EB_SHRINK_GAMMA: float = 1.0
VOLVE_REGIONAL_PROC_Q_PRIOR: float = 120.0  # Equinor processing header phase-only Q (zero well/VSP leakage)
WIENER_C_GRID: np.ndarray = np.logspace(-3, 2, 51)[::-1]


def _smooth_1d_hanning(arr: np.ndarray, width: int = 5) -> np.ndarray:
    """Smooth a 1D non-negative spectral array with an energy-preserving Hanning kernel."""
    if len(arr) < width or width < 3:
        return arr.copy()
    if width % 2 == 0:
        width += 1
    kernel = np.hanning(width + 2)[1:-1]
    kernel = kernel / np.sum(kernel)
    pad = width // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _shuey_hat_matrix(angles_deg: np.ndarray) -> np.ndarray:
    """Projection matrix H = X (X^T X)^-1 X^T onto 2-term linear Shuey subspace span{1, sin^2(theta)}."""
    x = np.sin(np.radians(angles_deg)) ** 2
    design = np.column_stack([np.ones(len(angles_deg), dtype=np.float64), x])
    xtx_inv = np.linalg.inv(design.T @ design)
    return design @ xtx_inv @ design.T


def _estimate_hf_noise_var_per_angle(
    gather: np.ndarray,
    dt_s: float,
    noise_band_hz: tuple[float, float],
    live_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Fallback per-angle white noise variance from high-frequency band (used only when n_a < 4)."""
    sub = gather[live_mask, :] if (live_mask is not None and np.sum(live_mask) >= 32) else gather
    n_t = sub.shape[0]
    win = np.hanning(n_t)
    win_energy = float(np.sum(win**2))
    n_fft = max(int(2 ** np.ceil(np.log2(n_t * 2))), 256)
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    f_nyq = float(freqs[-1])
    spec = np.fft.rfft(sub * win[:, None], n=n_fft, axis=0)
    pow_spec = spec.real**2 + spec.imag**2
    f_lo = min(float(noise_band_hz[0]), 0.72 * f_nyq)
    f_hi = min(float(noise_band_hz[1]), 0.95 * f_nyq)
    nmask = (freqs >= f_lo) & (freqs <= f_hi)
    if np.sum(nmask) < 6:
        nmask = freqs >= 0.72 * f_nyq
    med_pow = np.median(pow_spec[nmask, :], axis=0) / np.log(2.0)
    return np.maximum(med_pow / max(win_energy, 1e-12), 1e-24)


def estimate_shuey_signal_and_noise_psd(
    frame_specs_live: np.ndarray,
    angles_deg: np.ndarray,
    freqs: np.ndarray,
    frame_w_energy_live: np.ndarray,
    fallback_sigma2_time: np.ndarray | None = None,
) -> dict[str, Any]:
    """Blind frequency-domain Pythagorean Shuey signal PSD S_s(f) and orthogonal residual noise PSD S_n(f).

    Args:
        frame_specs_live: complex rfft array of shape (n_live, n_a, n_f).
        angles_deg: angle vector of shape (n_a,).
        freqs: frequency grid of shape (n_f,).
        frame_w_energy_live: Hann window energy sum(w^2) per live frame, shape (n_live,).
        fallback_sigma2_time: optional per-angle time-domain white noise variance if n_a < 4.

    Returns dict with keys:
        s_n: blind estimated noise PSD per angle (scaled to mean window energy), shape (n_f,).
        s_n_eff: stopband-floored noise PSD preventing 0/0 above HCF cutoffs, shape (n_f,).
        s_s: debiased Shuey-subspace signal PSD per angle, shape (n_f,).
        r_ns: normalized Wiener noise-to-signal ratio S_n_eff(f) / max(S_s(f), eps), shape (n_f,).
        passband_mask: boolean mask of signal passband F_sig, shape (n_f,).
        eps_s: numerical signal floor scalar.
        mean_w_energy: reference frame window energy.
    """
    n_live, n_a, n_f = frame_specs_live.shape
    mean_w_energy = float(np.mean(frame_w_energy_live)) if n_live > 0 else 1.0
    scale = np.sqrt(mean_w_energy / np.maximum(frame_w_energy_live, 1e-12))[:, None, None]
    specs_norm = frame_specs_live * scale  # (n_live, n_a, n_f)

    if n_a >= 4:
        h_mat = _shuey_hat_matrix(angles_deg)  # (n_a, n_a), symmetric idempotent rank 2
        # Project along angle axis (axis=1): D_par[k, :, f] = H @ D[k, :, f]
        d_par = np.einsum("ij,kjf->kif", h_mat, specs_norm)
        e_orth = specs_norm - d_par

        dof = n_a - 2
        # Unbiased per-frame noise power averaged across angles: sum_j |E_j|^2 / (n_a - 2)
        orth_pow = np.sum(e_orth.real**2 + e_orth.imag**2, axis=1) / float(dof)  # (n_live, n_f)
        # Exact median-to-mean factor for chi^2_{2*dof} / (2*dof) (complex Gaussian -> 2 real dof per angle)
        chi2_med_factor = float(chi2.ppf(0.5, df=2 * dof) / (2.0 * dof))
        s_n_raw = np.median(orth_pow, axis=0) / max(chi2_med_factor, 1e-6)  # (n_f,)

        sub_pow = np.mean(d_par.real**2 + d_par.imag**2, axis=1)  # (n_live, n_f)
        s_sub_raw = np.mean(sub_pow, axis=0)
        s_s_raw = np.maximum(s_sub_raw - (2.0 / float(n_a)) * s_n_raw, 0.0)
    else:
        sig2 = float(np.mean(fallback_sigma2_time)) if fallback_sigma2_time is not None else 1e-24
        s_n_raw = np.full(n_f, max(sig2 * mean_w_energy, 1e-24), dtype=np.float64)
        tot_pow = np.mean(specs_norm.real**2 + specs_norm.imag**2, axis=(0, 1))
        s_s_raw = np.maximum(tot_pow - s_n_raw, 0.0)

    # Gentle 5-bin Hanning smoothing along frequency to suppress isolated single-bin notches
    s_n = np.maximum(_smooth_1d_hanning(s_n_raw, width=5), 1e-30)
    s_s = np.maximum(_smooth_1d_hanning(s_s_raw, width=5), 0.0)

    f_nyq = float(freqs[-1])
    s_s_peak = float(np.max(s_s[freqs > 0.0])) if np.any(freqs > 0.0) else float(np.max(s_s))

    # Data-driven signal passband F_sig: >= 5% of peak signal power (-13 dB) AND SNR > 0 dB
    passband = (freqs > 0.0) & (s_s >= 0.05 * s_s_peak) & (s_s > s_n)
    if int(np.sum(passband)) < 3:
        passband = (freqs > 0.0) & (s_s >= 0.05 * max(s_s_peak, 1e-30))
    if int(np.sum(passband)) < 3:
        passband = (freqs > 0.0) & (freqs <= 0.5 * f_nyq)

    # Guard against 0/0 above anti-alias / 82 Hz HCF roll-offs by flooring stopband S_n
    sn_inband_med = float(np.median(s_n[passband]))
    s_n_eff = np.maximum(s_n, 0.05 * max(sn_inband_med, 1e-30))
    eps_s = max(1e-4 * s_s_peak, 1e-30)

    # Handle degenerate pure-zero or pure-noise gather cleanly
    if s_s_peak <= 1e-28:
        r_ns = np.ones(n_f, dtype=np.float64) * 1e4
    else:
        r_ns = s_n_eff / np.maximum(s_s, eps_s)

    return {
        "s_n": s_n,
        "s_n_eff": s_n_eff,
        "s_s": s_s,
        "r_ns": r_ns,
        "passband_mask": passband,
        "eps_s": eps_s,
        "mean_w_energy": mean_w_energy,
    }


def satdamp_noise_bound_freq(
    a0: np.ndarray,
    ax: np.ndarray,
    freqs: np.ndarray,
    lam_f: np.ndarray,
    noise_weight_f: np.ndarray | None = None,
    gamma: float = SATDAMP_GAMMA,
) -> np.ndarray:
    """Vectorized frequency-dependent satdamp noise bound w_n(frame, angle) in [1e-6, 1.0].

    Finds the smallest w on the 120-point log grid [1e-6, 1.0] satisfying the colored-noise bound:
        sum_f W_n(f) * beta(f, a0+ax)^2 / (beta(f, a0+ax)^2 + lam(f)*w)^2
            <= gamma^2 * sum_f W_n(f) * beta(f, a0)^2 / (beta(f, a0)^2 + lam(f))^2.
    Exploits strict monotonicity of N^2(w) in w > 0 via vectorized binary search (bit-exact with
    exhaustive 120-point scan, ~50x faster).
    """
    n_frames, n_a = ax.shape
    step = max(1, len(freqs) // 64)
    f_sub = freqs[::step]  # (n_fsub,)
    lam_sub = np.maximum(np.asarray(lam_f, dtype=np.float64)[::step], 1e-30)  # (n_fsub,)
    if noise_weight_f is None:
        nw_sub = np.ones_like(f_sub)
    else:
        nw_sub = np.maximum(np.asarray(noise_weight_f, dtype=np.float64)[::step], 0.0)
        if float(np.sum(nw_sub)) <= 0.0:
            nw_sub = np.ones_like(f_sub)

    # Descending log grid from 1.0 down to 1e-6 (index 0 -> w=1.0 smallest N^2, index 119 -> w=1e-6 largest N^2)
    w_grid = np.exp(np.linspace(0.0, np.log(1e-6), 120))  # (120,)

    # Near-angle noise power N0^2(frame)
    b2_0 = np.exp(-2.0 * np.pi * a0[:, None] * f_sub[None, :])  # (n_frames, n_fsub)
    n0_sq = np.sum(nw_sub[None, :] * b2_0 / (b2_0 + lam_sub[None, :]) ** 2, axis=1)  # (n_frames,)
    cap = (gamma**2) * n0_sq[:, None]  # (n_frames, 1)

    a_tot = a0[:, None] + ax  # (n_frames, n_a)
    b2_all = np.exp(-2.0 * np.pi * a_tot[:, :, None] * f_sub[None, None, :])  # (n_frames, n_a, n_fsub)

    # Because N^2(w_grid[idx]) is strictly increasing with idx (as w decreases), binary search finds
    # the largest idx in [0, 119] with N^2(w_grid[idx]) <= cap.
    lo = np.zeros((n_frames, n_a), dtype=np.int64)
    hi = np.full((n_frames, n_a), len(w_grid) - 1, dtype=np.int64)
    best = np.full((n_frames, n_a), -1, dtype=np.int64)

    # Check whether even idx=0 (w=1.0) satisfies cap; binary search over remaining active entries
    for _ in range(7):  # 2^7 = 128 >= 120
        mid = (lo + hi) // 2
        w_mid = w_grid[mid]  # (n_frames, n_a)
        denom = b2_all + lam_sub[None, None, :] * w_mid[:, :, None]
        vals = np.sum(nw_sub[None, None, :] * b2_all / np.maximum(denom * denom, 1e-60), axis=2)
        ok = vals <= cap
        best = np.where(ok & (mid > best), mid, best)
        lo = np.where(ok, np.minimum(mid + 1, len(w_grid) - 1), lo)
        hi = np.where(ok, hi, np.maximum(mid - 1, 0))

    # Final check on lo in case lo == hi wasn't checked on last step
    w_lo = w_grid[lo]
    denom_lo = b2_all + lam_sub[None, None, :] * w_lo[:, :, None]
    vals_lo = np.sum(nw_sub[None, None, :] * b2_all / np.maximum(denom_lo * denom_lo, 1e-60), axis=2)
    ok_lo = vals_lo <= cap
    best = np.where(ok_lo & (lo > best), lo, best)

    wn = np.where(best >= 0, w_grid[np.maximum(best, 0)], 1.0)
    wn = np.where(ax <= 1e-9, 1.0, wn)
    return wn


def satdamp_transfer_weights_freq(
    a0: np.ndarray,
    ax: np.ndarray,
    freqs: np.ndarray,
    lam_f: np.ndarray,
    noise_weight_f: np.ndarray | None = None,
    gamma: float = SATDAMP_GAMMA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequency-dependent satdamp weights |L(f, k, j)|^2, fb(k, j), wn(k, j).

    For ANY positive frequency-dependent regularization lam_f(f) independent of angle:
        |L(f, k, j)|^2 = exp(-2 * pi * min(f, fb(k, j)) * ax(k, j))
    guarantees exact angle-invariance below fb:
        beta(f, a0+ax)^2 / (beta(f, a0+ax)^2 + lam(f)*|L|^2) == beta(f, a0)^2 / (beta(f, a0)^2 + lam(f))
    to machine precision (< 1e-12), while bounding far-angle noise power <= gamma^2 * near-angle noise power.
    """
    f_nyq = float(freqs[-1])
    wn = satdamp_noise_bound_freq(a0, ax, freqs, lam_f, noise_weight_f=noise_weight_f, gamma=gamma)
    fb = np.minimum(f_nyq, -np.log(np.maximum(wn, 1e-300)) / (2.0 * np.pi * np.maximum(ax, 1e-9)))
    fb = np.where(ax > 1e-9, fb, f_nyq)
    f_min = np.minimum(freqs[None, None, :], fb[:, :, None])
    l2 = np.exp(-2.0 * np.pi * f_min * ax[:, :, None])
    return l2, fb, wn


def compensate_satdamp_wiener_p0(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    q_profile: np.ndarray,
    t_star_grid: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """P0-5 Compensator: Shuey-orthogonal blind frequency-dependent Wiener SatDamp (NO 15.0 hard cap).

    - Estimates blind frequency-dependent signal PSD S_s(f) and Shuey-orthogonal noise PSD S_n(f)
      directly inside live ROI Gabor frames (zero well/VSP leakage, immune to 82 Hz HCF).
    - Forms lambda(f; c) = c * S_n_eff(f) / max(S_s(f), eps) and calibrates the single scalar
      safety factor c via in-band Morozov discrepancy strictly inside the signal passband F_sig.
    - Enforces exact angle-invariance for f <= fb(t, theta) via frequency-saturated |L(f, t, theta)|^2
      and colored-noise bound gamma=6.0.
    - Contains ZERO hidden hard gain clipping (no np.minimum(..., 15.0)).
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
    pos_env = trace_env[trace_env > 0.0]
    med_env = float(np.median(pos_env)) if len(pos_env) > 0 else 0.0
    if med_env <= 1e-24:
        # Pure-zero input edge case: return zeros cleanly without NaN/Inf
        if isinstance(ctx, dict):
            ctx.setdefault("diagnostics", {}).setdefault("compensator_calls", []).append(
                {
                    "name": "SatDamp_Wiener_P0",
                    "gamma": SATDAMP_GAMMA,
                    "c_chosen": float(WIENER_C_GRID[0]),
                    "max_gain_observed": 0.0,
                    "has_hard_gain_cap": False,
                    "active": False,
                }
            )
        return np.zeros_like(gather, dtype=np.float64)

    live_mask = trace_env >= 0.15 * med_env
    roi_lo = min(float(ref_win[0]), float(tar_win[0])) - 0.15
    roi_hi = max(float(ref_win[1]), float(tar_win[1])) + 0.10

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

    live_idx = np.flatnonzero(frame_live)
    fallback_sig2 = _estimate_hf_noise_var_per_angle(gather, dt_s, noise_band, live_mask=live_mask) if n_a < 4 else None
    psd = estimate_shuey_signal_and_noise_psd(
        frame_specs[live_idx],
        angles_deg,
        freqs,
        frame_w_energy[live_idx],
        fallback_sigma2_time=fallback_sig2,
    )
    s_n = psd["s_n"]
    s_n_eff = psd["s_n_eff"]
    s_s = psd["s_s"]
    r_ns = psd["r_ns"]
    passband = psd["passband_mask"]
    mean_w_energy = psd["mean_w_energy"]

    # Exact Parseval weights for rfft
    p_weight = np.full(n_f, 2.0 / n_fft, dtype=np.float64)
    p_weight[0] = 1.0 / n_fft
    if n_fft % 2 == 0:
        p_weight[-1] = 1.0 / n_fft

    noise_weight_f = s_n_eff * p_weight

    beta_all = np.exp(-0.5 * ts_fr[:, :, None] * omegas[None, None, :])
    beta2_all = beta_all**2
    obs_pow_live_pb = (frame_specs[live_idx][:, :, passband].real ** 2) + (
        frame_specs[live_idx][:, :, passband].imag ** 2
    )
    b2_live_pb = beta2_all[live_idx][:, :, passband]
    pw_pb = p_weight[passband]

    # In-band Morozov noise energy target strictly inside signal passband F_sig
    w_scale_sum = float(np.sum(frame_w_energy[live_idx]) / max(mean_w_energy, 1e-12))
    target_noise_energy = float(w_scale_sum * n_a * np.sum(pw_pb * s_n[passband]))

    c_chosen = float(WIENER_C_GRID[-1])
    lam_f_chosen = c_chosen * r_ns
    l2_chosen: np.ndarray | None = None
    fb_chosen: np.ndarray | None = None
    wn_chosen: np.ndarray | None = None
    res_at_chosen = float("nan")
    morozov_converged = False

    for c_cand in WIENER_C_GRID:
        lam_f = float(c_cand) * r_ns
        l2, fb, wn = satdamp_transfer_weights_freq(
            a0_fr, ax_fr, freqs, lam_f, noise_weight_f=noise_weight_f, gamma=SATDAMP_GAMMA
        )
        lam_pb = lam_f[None, None, passband]
        l2_pb = l2[live_idx][:, :, passband]
        bias_frac = (lam_pb * l2_pb) / np.maximum(b2_live_pb + lam_pb * l2_pb, 1e-30)
        res_energy = float(np.sum((bias_frac**2) * obs_pow_live_pb * pw_pb[None, None, :]))
        l2_chosen, fb_chosen, wn_chosen = l2, fb, wn
        lam_f_chosen = lam_f
        res_at_chosen = res_energy
        if res_energy <= target_noise_energy:
            c_chosen = float(c_cand)
            morozov_converged = True
            break

    assert l2_chosen is not None and fb_chosen is not None and wn_chosen is not None

    # Exact Wiener-SatDamp gain WITHOUT ANY hard 15.0 cap
    gain_all = beta_all / np.maximum(beta2_all + lam_f_chosen[None, None, :] * l2_chosen, 1e-30)
    max_gain_observed = float(np.max(gain_all))

    out = np.zeros_like(gather, dtype=np.float64)
    weight_sum = np.zeros(n_t, dtype=np.float64)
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

    # Iron Rule #2 telemetry: actual target-window spectral gains vs raw input
    tar_mask = (t_s >= float(tar_win[0])) & (t_s <= float(tar_win[1]))
    tar_frames = [i for i, (_, _, c) in enumerate(frames) if tar_mask[c]] or list(live_idx)
    med_fb_far_hz = float(np.median(fb_chosen[tar_frames, -1]))
    med_wn_far = float(np.median(wn_chosen[tar_frames, -1]))
    max_gain_target = float(np.max(gain_all[tar_frames, :, :]))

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

    pb_freqs = freqs[passband]
    stop_mask = (freqs > float(pb_freqs[-1])) & (freqs <= 0.90 * float(freqs[-1]))
    sig_pb_energy = float(np.sum(pw_pb * s_s[passband]))
    noise_pb_energy = float(np.sum(pw_pb * s_n[passband]))
    snr_inband_db = float(10.0 * np.log10(max(sig_pb_energy / max(noise_pb_energy, 1e-30), 1e-6)))

    comp_diag = {
        "name": "SatDamp_Wiener_P0",
        "gamma": SATDAMP_GAMMA,
        "c_chosen": c_chosen,
        "passband_hz": [float(pb_freqs[0]), float(pb_freqs[-1])],
        "lambda_inband_median": float(np.median(lam_f_chosen[passband])),
        "lambda_stopband_median": float(np.median(lam_f_chosen[stop_mask])) if np.any(stop_mask) else float(np.max(lam_f_chosen)),
        "snr_inband_db": snr_inband_db,
        "morozov_target_energy": target_noise_energy,
        "morozov_residual_energy": res_at_chosen,
        "morozov_ratio": float(res_at_chosen / max(target_noise_energy, 1e-30)),
        "morozov_converged": bool(morozov_converged),
        "q_profile_mean": float(np.mean(q_profile)),
        "target_fb_far_hz": med_fb_far_hz,
        "target_wn_far": med_wn_far,
        "max_gain_observed": max_gain_observed,
        "max_gain_target": max_gain_target,
        "has_hard_gain_cap": False,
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
# Multi-CMP Regional CW-BOSR + A1b + Spatial-Block Jackknife A2-EB
# ---------------------------------------------------------------------------


def _cw_beam_power_freq(
    w_win: np.ndarray,
    freqs: np.ndarray,
    sin_theta: np.ndarray,
    noise_psd_fa: np.ndarray,
    c_s_hz: float = 0.0,
    f_min_hz: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angle-domain power spectrum with optional symmetric constant-wavenumber beamforming.

    Supports frequency-dependent noise PSD noise_psd_fa of shape (n_f, n_a).
    """
    n_f, n_a = w_win.shape
    if n_a <= 2 or c_s_hz <= 0.0:
        return w_win.real**2 + w_win.imag**2, noise_psd_fa.copy(), sin_theta.copy()

    ds_med = float(np.median(np.abs(np.diff(sin_theta))))
    h_s_base = np.maximum(c_s_hz / np.maximum(freqs, f_min_hz), 1.15 * ds_med)
    s_min, s_max = float(np.min(sin_theta)), float(np.max(sin_theta))

    r_beam = np.empty((n_f, n_a), dtype=np.float64)
    n_beam = np.empty((n_f, n_a), dtype=np.float64)

    for k in range(n_a):
        max_sym = min(float(sin_theta[k] - s_min), float(s_max - sin_theta[k]))
        if max_sym < 1.1 * ds_med:
            r_beam[:, k] = w_win[:, k].real ** 2 + w_win[:, k].imag ** 2
            n_beam[:, k] = noise_psd_fa[:, k]
            continue
        h_s = np.minimum(h_s_base, max_sym + 1e-9)
        ds = sin_theta - sin_theta[k]
        u = ds[None, :] / h_s[:, None]
        w = np.where(np.abs(u) < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(u, -1.0, 1.0))), 0.0)
        w[:, k] = np.maximum(w[:, k], 1.0)
        w_norm = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)

        b_k = np.sum(w_norm * w_win, axis=1)
        r_beam[:, k] = b_k.real**2 + b_k.imag**2
        n_beam[:, k] = np.sum((w_norm**2) * noise_psd_fa, axis=1)

    return r_beam, n_beam, sin_theta.copy()


def _a2_eb_shrink_inv_q(
    u_hat: float,
    se_u: float,
    u_prior: float,
    gamma: float = EB_SHRINK_GAMMA,
) -> tuple[float, float]:
    """Exact A2-EB James-Stein shrinkage of u = 1/Q toward u_prior (gamma=1 fixed)."""
    if not np.isfinite(u_hat):
        return u_prior, 0.0
    if not (np.isfinite(se_u) and se_u > 0.0):
        return u_hat, 1.0
    diff = u_hat - u_prior
    if abs(diff) < 1e-12:
        return u_prior, 0.0
    f_weight = max(0.0, 1.0 - gamma * (se_u**2) / (diff**2))
    return float(u_prior + f_weight * diff), float(f_weight)


def _estimate_single_gather_local_noise_psds(
    gather: np.ndarray,
    t_starts: np.ndarray,
    t_s: np.ndarray,
    n_win: int,
    h_win: np.ndarray,
    n_fft: int,
    angles_deg: np.ndarray,
    noise_band: tuple[float, float],
    dt_s: float,
    local_half_span_s: float = 0.40,
) -> dict[int, np.ndarray]:
    """Estimate locally time-adaptive per-frequency per-angle Shuey noise PSD for a single gather.

    Pools Shuey-orthogonal residual powers across neighbor windows within +-local_half_span_s
    (or all live windows when fewer than 5 exist) so non-stationary shallow-to-deep amplitude
    decay never biases deep-window noise floors while preserving angle-dependent noise estimation.
    """
    n_t, n_a = gather.shape
    n_f = n_fft // 2 + 1
    h_energy = float(np.sum(h_win**2))
    if n_a < 4:
        sig2 = _estimate_hf_noise_var_per_angle(gather, dt_s, noise_band)
        base = np.broadcast_to((sig2 * h_energy)[None, :], (n_f, n_a)).copy()
        return {idx: base for idx in range(len(t_starts))}

    h_mat = _shuey_hat_matrix(angles_deg)
    one_minus_h = np.maximum(1.0 - np.diag(h_mat), 0.1)
    valid_idxs: list[int] = []
    valid_ts: list[float] = []
    orth_list: list[np.ndarray] = []

    for idx_w, ts in enumerate(t_starts):
        i0 = int(np.argmin(np.abs(t_s - ts)))
        i1 = i0 + n_win
        if i1 > n_t:
            continue
        seg = gather[i0:i1, :]
        if float(np.sqrt(np.mean(seg**2))) <= 1e-18:
            continue
        w_spec = np.fft.rfft(seg * h_win[:, None], n=n_fft, axis=0)
        d_par = w_spec @ h_mat.T
        e_orth = w_spec - d_par
        valid_idxs.append(idx_w)
        valid_ts.append(float(ts))
        orth_list.append((e_orth.real**2 + e_orth.imag**2) / one_minus_h[None, :])

    if not orth_list:
        fallback = np.full((n_f, n_a), 1e-24, dtype=np.float64)
        return {idx: fallback for idx in range(len(t_starts))}

    stack = np.stack(orth_list, axis=0)  # (n_valid, n_f, n_a)
    ts_arr = np.asarray(valid_ts, dtype=np.float64)
    out: dict[int, np.ndarray] = {}
    for pos_v, idx_w in enumerate(valid_idxs):
        nb = np.abs(ts_arr - ts_arr[pos_v]) <= local_half_span_s
        if int(np.sum(nb)) < min(5, len(valid_idxs)):
            # Pick the nearest min(5, n_valid) windows
            nearest = np.argsort(np.abs(ts_arr - ts_arr[pos_v]))[: min(5, len(valid_idxs))]
            sub_stack = stack[nearest]
        else:
            sub_stack = stack[nb]
        n_fa = np.median(sub_stack, axis=0) / np.log(2.0)
        for j in range(n_a):
            n_fa[:, j] = np.maximum(_smooth_1d_hanning(n_fa[:, j], width=5), 1e-24)
        out[idx_w] = n_fa
    return out


def _partition_cmps_into_spatial_blocks(
    regional_angle_gathers: list[dict[str, Any]],
    n_blocks_target: int = 8,
) -> list[list[dict[str, Any]]]:
    """Partition regional CMPs along their principal spatial UTM axis into disjoint macro-blocks."""
    n_cmps = len(regional_angle_gathers)
    if n_cmps < 4:
        return [regional_angle_gathers]

    coords = np.array(
        [[float(g.get("cdpx_m", idx)), float(g.get("cdpy_m", 0.0))] for idx, g in enumerate(regional_angle_gathers)],
        dtype=np.float64,
    )
    centered = coords - np.mean(coords, axis=0, keepdims=True)
    if float(np.linalg.norm(centered)) > 1e-6:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vt[0]
        order = np.argsort(proj)
    else:
        order = np.arange(n_cmps)

    n_blocks = max(2, min(int(n_blocks_target), n_cmps // 2))
    idx_splits = np.array_split(order, n_blocks)
    return [[regional_angle_gathers[int(i)] for i in sp] for sp in idx_splits if len(sp) > 0]


def _run_cw_bosr_multi_cmp_core(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
    c_s_hz: float = 0.0,
) -> dict[str, Any]:
    """Multi-CMP spatial-block-pooled CW-BOSR + A1b blind 1/Q estimator (single-gather fallback if <4 CMPs)."""
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    tar_win = ctx["target_window_s"]
    noise_band = ctx.get("eb_noise_floor_freq_hz", (65.0, 100.0))
    vp_profile = ctx.get("vp_profile_ms", None)
    ref_time_s = ctx.get("target_horizon_s", 0.5 * (tar_win[0] + tar_win[1]))
    n_blocks_target = int(ctx.get("regional_n_spatial_blocks", 8))

    # Exact unclamped oblique path time tau(t0, theta) matching conditioning.compute_oblique_t_star
    tau_grid = 100.0 * compute_oblique_t_star(
        t_s,
        angles_deg,
        np.full(n_t, 100.0, dtype=np.float64),
        vp_profile_ms=vp_profile,
        ref_time_s=ref_time_s,
    )

    regional_cmps = ctx.get("regional_angle_gathers")
    use_regional = isinstance(regional_cmps, list) and len(regional_cmps) >= 4
    regional_meta = ctx.get("regional_meta", {}) if isinstance(ctx, dict) else {}

    # Live time span from pooled regional mean envelope (or single gather)
    if use_regional:
        env_acc = np.mean([np.sqrt(np.mean(item["traces"] ** 2, axis=1)) for item in regional_cmps], axis=0)
    else:
        env_acc = np.sqrt(np.mean(gather**2, axis=1))

    pos_env = env_acc[env_acc > 0.0]
    med_env = float(np.median(pos_env)) if len(pos_env) > 0 else 1e-12
    live_mask = env_acc >= 0.15 * med_env
    live_idx = np.flatnonzero(live_mask)
    if len(live_idx) >= 32:
        t_live_lo = float(t_s[live_idx[0]])
        t_live_hi = min(float(t_s[live_idx[-1]]), float(tar_win[1]) + 0.05)
    else:
        t_live_lo = float(t_s[0])
        t_live_hi = float(t_s[-1])

    span_s = max(t_live_hi - t_live_lo, 0.30)
    win_s = 0.28 if span_s < 1.3 else 0.32
    hop_s = 0.08
    n_win = max(int(round(win_s / dt_s)), 32)
    if n_win % 2 == 1:
        n_win += 1
    h_win = np.hanning(n_win)
    n_fft = max(int(2 ** np.ceil(np.log2(n_win * 2))), 512)
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    f_nyq = float(freqs[-1])

    # Incoherent near-angle spectral centroid inside target/reference ROI (immune to 3.2 km structural dip
    # and shallow water-bottom high-frequency distortion) sets primary band upper cap
    ref_win = ctx.get("ref_window_s", tar_win)
    roi_lo_c = max(t_live_lo, min(float(ref_win[0]), float(tar_win[0])) - 0.30)
    roi_hi_c = min(t_live_hi, float(tar_win[1]) + 0.05)
    roi_mask_c = (t_s >= roi_lo_c) & (t_s <= roi_hi_c)
    if int(np.sum(roi_mask_c)) < 32:
        roi_mask_c = live_mask if int(np.sum(live_mask)) >= 32 else np.ones(n_t, dtype=bool)
    n_sub_c = int(np.sum(roi_mask_c))
    n_fft_c = max(int(2 ** np.ceil(np.log2(n_sub_c * 2))), 512)
    f_c_grid = np.fft.rfftfreq(n_fft_c, d=dt_s)
    hw_c = np.hanning(n_sub_c)[:, None]
    n_near_c = max(1, min(3, n_a // 3))
    if use_regional:
        amp_near = np.mean(
            [
                np.mean(np.abs(np.fft.rfft(item["traces"][roi_mask_c, :n_near_c] * hw_c, n=n_fft_c, axis=0)), axis=1)
                for item in regional_cmps
            ],
            axis=0,
        )
    else:
        amp_near = np.mean(np.abs(np.fft.rfft(gather[roi_mask_c, :n_near_c] * hw_c, n=n_fft_c, axis=0)), axis=1)
    f_core = (f_c_grid >= 8.0) & (f_c_grid <= 0.70 * f_nyq) & (amp_near >= 0.15 * max(float(np.max(amp_near)), 1e-30))
    if np.sum(f_core) >= 4:
        near_centroid_hz = float(np.sum(f_c_grid[f_core] * amp_near[f_core]) / np.maximum(np.sum(amp_near[f_core]), 1e-12))
    else:
        near_centroid_hz = 25.0

    f_lo_sr = 10.0
    f_hi_cap = float(np.clip(1.65 * near_centroid_hz, 26.0, 0.70 * f_nyq))
    min_bw_hz = 10.0
    sin_theta = np.sin(np.radians(angles_deg))

    t_win_start_min = max(t_live_lo, float(t_s[0]) + 0.15)
    t_win_start_max = min(t_live_hi - win_s, float(tar_win[1]) - 0.5 * win_s)
    if t_win_start_max < t_win_start_min:
        t_starts = np.array([max(float(t_s[0]), float(tar_win[0]) - 0.5 * win_s)], dtype=np.float64)
    else:
        t_starts = np.arange(t_win_start_min, t_win_start_max + 0.5 * hop_s, hop_s, dtype=np.float64)

    def _extract_pairs_from_block_spectra(
        r_beam: np.ndarray,
        n_beam: np.ndarray,
        w_eff_sin: np.ndarray,
        i0: int,
        i1: int,
    ) -> tuple[list[dict[str, float]], list[tuple[float, float]], list[tuple[float, float]]]:
        h2 = h_win**2
        tau_w = (h2 @ tau_grid[i0:i1, :]) / np.sum(h2)
        tau_beam = np.interp(w_eff_sin, sin_theta, tau_w)
        r0 = r_beam[:, 0]
        n0 = n_beam[:, 0]
        p0 = np.maximum(r0 - n0, 1e-12 * max(float(np.max(r0)), 1e-30))
        b_all = (freqs >= f_lo_sr) & (freqs <= f_hi_cap)
        p0_peak = float(np.max(p0[b_all])) if np.any(b_all) else 1e-30

        w_list: list[dict[str, float]] = []
        lo_pairs: list[tuple[float, float]] = []
        hi_pairs: list[tuple[float, float]] = []
        for k in range(1, n_a):
            d_tau = float(tau_beam[k] - tau_beam[0])
            if d_tau < 0.015:
                continue
            rk = r_beam[:, k]
            nk = n_beam[:, k]
            pk = np.maximum(rk - nk, 1e-12 * max(float(np.max(rk)), 1e-30))
            pk_peak = float(np.max(pk[b_all])) if np.any(b_all) else 1e-30

            qual = b_all & (r0 > 3.0 * n0) & (rk > 3.0 * nk) & (p0 > 0.05 * p0_peak) & (pk > 0.05 * pk_peak)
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
            log_rat = 0.5 * np.log(pk[sl] / p0[sl])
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

            m_lo = (freqs >= 10.0) & (freqs <= 30.0) & (r0 > 3.0 * n0) & (rk > 3.0 * nk)
            if np.sum(m_lo) >= 5 and (freqs[m_lo][-1] - freqs[m_lo][0] >= 10.0):
                y_lo = float(-np.polyfit(freqs[m_lo], 0.5 * np.log(pk[m_lo] / p0[m_lo]), 1)[0])
                lo_pairs.append((x_val, y_lo))
            m_hi = (freqs >= 30.0) & (freqs <= min(55.0, 0.75 * f_nyq)) & (r0 > 2.0 * n0) & (rk > 2.0 * nk)
            if np.sum(m_hi) >= 5 and (freqs[m_hi][-1] - freqs[m_hi][0] >= 10.0):
                y_hi = float(-np.polyfit(freqs[m_hi], 0.5 * np.log(pk[m_hi] / p0[m_hi]), 1)[0])
                hi_pairs.append((x_val, y_hi))
        return w_list, lo_pairs, hi_pairs

    group_rows: list[list[dict[str, float]]] = []
    rows_lo: list[tuple[float, float]] = []
    rows_hi: list[tuple[float, float]] = []
    block_invq_1000: list[float] = []

    if use_regional:
        blocks = _partition_cmps_into_spatial_blocks(regional_cmps, n_blocks_target=n_blocks_target)
        h_mat_reg = _shuey_hat_matrix(angles_deg) if n_a >= 4 else None
        one_minus_h_reg = np.maximum(1.0 - np.diag(h_mat_reg), 0.1) if h_mat_reg is not None else None
        h_energy = float(np.sum(h_win**2))

        for blk in blocks:
            b_rows: list[dict[str, float]] = []
            for ts in t_starts:
                i0 = int(np.argmin(np.abs(t_s - ts)))
                i1 = i0 + n_win
                if i1 > n_t:
                    continue
                w_specs_blk: list[np.ndarray] = []
                n_orth_blk: list[np.ndarray] = []
                for item in blk:
                    g_cmp = item["traces"]
                    seg = g_cmp[i0:i1, :]
                    rms_near_w = float(np.sqrt(np.mean(seg[:, 0] ** 2)))
                    rms_far_w = float(np.sqrt(np.mean(seg[:, -1] ** 2)))
                    if rms_near_w < 0.15 * med_env or rms_far_w < 0.08 * med_env:
                        continue
                    w_win = np.fft.rfft(seg * h_win[:, None], n=n_fft, axis=0)
                    w_specs_blk.append(w_win)
                    if h_mat_reg is not None and one_minus_h_reg is not None:
                        d_par = w_win @ h_mat_reg.T
                        e_orth = w_win - d_par
                        n_orth_blk.append((e_orth.real**2 + e_orth.imag**2) / one_minus_h_reg[None, :])
                    else:
                        sig2 = _estimate_hf_noise_var_per_angle(seg, dt_s, noise_band)
                        n_orth_blk.append(np.broadcast_to((sig2 * h_energy)[None, :], w_win.shape).copy())
                if not w_specs_blk:
                    continue
                # Time-local unbiased block-mean Shuey orthogonal noise PSD (matches block-mean power spectrum)
                n_blk_raw = np.mean(n_orth_blk, axis=0)
                for j in range(n_a):
                    n_blk_raw[:, j] = np.maximum(_smooth_1d_hanning(n_blk_raw[:, j], width=5), 1e-24)

                r_acc: list[np.ndarray] = []
                n_acc: list[np.ndarray] = []
                w_eff_sin = sin_theta
                for w_win in w_specs_blk:
                    r_b, n_b, w_eff_sin = _cw_beam_power_freq(
                        w_win, freqs, sin_theta, n_blk_raw, c_s_hz=c_s_hz, f_min_hz=f_lo_sr
                    )
                    r_acc.append(r_b)
                    n_acc.append(n_b)
                # Incoherent power-spectrum averaging across CMPs in spatial macro-block
                r_blk = np.mean(r_acc, axis=0)
                n_blk = np.mean(n_acc, axis=0)
                wl, lp, hp = _extract_pairs_from_block_spectra(r_blk, n_blk, w_eff_sin, i0, i1)
                b_rows.extend(wl)
                rows_lo.extend(lp)
                rows_hi.extend(hp)
            if b_rows:
                group_rows.append(b_rows)
                xb = np.array([r["x"] for r in b_rows], dtype=np.float64)
                yb = np.array([r["y"] for r in b_rows], dtype=np.float64)
                block_invq_1000.append(float(1000.0 * np.dot(xb, yb) / max(float(np.dot(xb, xb)), 1e-18)))
        n_cmps_used = len(regional_cmps)
        jackknife_mode = "delete_one_spatial_block"
    else:
        n_fa_by_win = _estimate_single_gather_local_noise_psds(
            gather, t_starts, t_s, n_win, h_win, n_fft, angles_deg, noise_band, dt_s
        )
        default_n_fa = np.full((len(freqs), n_a), 1e-24, dtype=np.float64)
        for idx_w, ts in enumerate(t_starts):
            i0 = int(np.argmin(np.abs(t_s - ts)))
            i1 = i0 + n_win
            if i1 > n_t:
                continue
            seg = gather[i0:i1, :]
            rms_near_w = float(np.sqrt(np.mean(seg[:, 0] ** 2)))
            rms_far_w = float(np.sqrt(np.mean(seg[:, -1] ** 2)))
            if rms_near_w < 0.15 * med_env or rms_far_w < 0.08 * med_env:
                continue
            w_win = np.fft.rfft(seg * h_win[:, None], n=n_fft, axis=0)
            n_fa_loc = n_fa_by_win.get(idx_w, default_n_fa)
            r_b, n_b, w_eff_sin = _cw_beam_power_freq(
                w_win, freqs, sin_theta, n_fa_loc, c_s_hz=c_s_hz, f_min_hz=f_lo_sr
            )
            wl, lp, hp = _extract_pairs_from_block_spectra(r_b, n_b, w_eff_sin, i0, i1)
            if wl:
                group_rows.append(wl)
            rows_lo.extend(lp)
            rows_hi.extend(hp)
        n_cmps_used = 1
        jackknife_mode = "delete_one_time_window"

    all_rows = [r for grp in group_rows for r in grp]
    if len(all_rows) < 3:
        return {
            "u_hat": float("nan"),
            "se_u": float("nan"),
            "q_est": VOLVE_REGIONAL_PROC_Q_PRIOR,
            "invq_1000": float("nan"),
            "se_invq_1000": float("nan"),
            "invq_1000_lo_10_30": float("nan"),
            "invq_1000_hi_30_55": float("nan"),
            "near_centroid_hz": near_centroid_hz,
            "f_hi_cap_hz": f_hi_cap,
            "n_cmps": n_cmps_used,
            "n_groups": len(group_rows),
            "jackknife_mode": jackknife_mode,
            "block_invq_1000": block_invq_1000,
            "spatial_aperture_m": float(regional_meta.get("spatial_aperture_m", 0.0)),
            "is_regional_transect": bool(regional_meta.get("is_regional_transect", False)),
            "n_pairs": len(all_rows),
            "fallback": True,
        }

    xs = np.array([r["x"] for r in all_rows], dtype=np.float64)
    ys = np.array([r["y"] for r in all_rows], dtype=np.float64)
    u_hat = float(np.dot(xs, ys) / max(float(np.dot(xs, xs)), 1e-18))

    # Delete-one-group jackknife SE (spatial blocks when multi-CMP, time windows when single-gather)
    n_g = len(group_rows)
    if n_g >= 3:
        g_num = np.array([sum(r["x"] * r["y"] for r in grp) for grp in group_rows], dtype=np.float64)
        g_den = np.array([sum(r["x"] ** 2 for r in grp) for grp in group_rows], dtype=np.float64)
        tot_num, tot_den = float(np.sum(g_num)), float(np.sum(g_den))
        u_jk = (tot_num - g_num) / np.maximum(tot_den - g_den, 1e-18)
        se_u = float(np.sqrt(((n_g - 1.0) / n_g) * np.sum((u_jk - np.mean(u_jk)) ** 2)))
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
        "n_cmps": n_cmps_used,
        "n_groups": n_g,
        "jackknife_mode": jackknife_mode,
        "block_invq_1000": block_invq_1000,
        "spatial_aperture_m": float(regional_meta.get("spatial_aperture_m", 0.0)),
        "is_regional_transect": bool(regional_meta.get("is_regional_transect", False)),
        "n_pairs": len(all_rows),
        "fallback": fb,
    }


def estimate_q_cw_bosr_regional_blind(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """P0-5 Pure Blind Multi-CMP Regional CW-BOSR + A1b Q estimator (zero well/VSP Q leakage)."""
    res_main = _run_cw_bosr_multi_cmp_core(gather, t_s, angles_deg, ctx, c_s_hz=0.0)
    res_alt = _run_cw_bosr_multi_cmp_core(gather, t_s, angles_deg, ctx, c_s_hz=2.0)

    q_final = float(res_main["q_est"])
    scale_diff = (
        float(abs(res_main["invq_1000"] - res_alt["invq_1000"]))
        if np.isfinite(res_main["invq_1000"]) and np.isfinite(res_alt["invq_1000"])
        else float("nan")
    )
    diag = {
        "name": "CW_BOSR_Regional_PureBlind_P0",
        **res_main,
        "alt_cw_cs20_invq_1000": res_alt["invq_1000"],
        "alt_cw_cs20_q_est": res_alt["q_est"],
        "cw_scale_diff_invq_1000": scale_diff,
        "eb_shrinkage_applied": False,
        "q_final": q_final,
    }
    if isinstance(ctx, dict):
        ctx.setdefault("diagnostics", {})["q_estimator"] = diag

    return np.full(len(t_s), q_final, dtype=np.float64)


def estimate_q_cw_bosr_regional_a2eb(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """P0-5 Multi-CMP Regional CW-BOSR + A1b + Spatial-Block Jackknife A2-EB (gamma=1.0, zero VSP leakage)."""
    res_main = _run_cw_bosr_multi_cmp_core(gather, t_s, angles_deg, ctx, c_s_hz=0.0)
    res_alt = _run_cw_bosr_multi_cmp_core(gather, t_s, angles_deg, ctx, c_s_hz=2.0)

    q_prior = float(ctx.get("q_prior_model", VOLVE_REGIONAL_PROC_Q_PRIOR))
    u_prior = 1.0 / max(q_prior, 5.0)
    u_eb, f_shrink = _a2_eb_shrink_inv_q(res_main["u_hat"], res_main["se_u"], u_prior, gamma=EB_SHRINK_GAMMA)
    q_final = float(np.clip(1.0 / max(u_eb, 1e-4), 15.0, 250.0)) if (np.isfinite(u_eb) and u_eb > 1e-4) else q_prior

    scale_diff = (
        float(abs(res_main["invq_1000"] - res_alt["invq_1000"]))
        if np.isfinite(res_main["invq_1000"]) and np.isfinite(res_alt["invq_1000"])
        else float("nan")
    )
    diag = {
        "name": "CW_BOSR_Regional_A2EB_P0",
        **res_main,
        "alt_cw_cs20_invq_1000": res_alt["invq_1000"],
        "alt_cw_cs20_q_est": res_alt["q_est"],
        "cw_scale_diff_invq_1000": scale_diff,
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
