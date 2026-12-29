"""Physics operators and adaptive edge factors for Round 5 PCDL-AC (pcdl_ac_adaptive_lat_20261225).

Preserves 100% compatibility with Round 4 physics_ops.py and adds:
- `build_edge_factors(Y, p, c, dt, ...)`: strictly unsupervised local waveform similarity S and
  dip consistency P factors for adaptive lateral structure regularization.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt


def ricker_wavelet(f0: float, dt: float, duration: float = 0.128) -> np.ndarray:
    half = int(round((duration / 2.0) / dt))
    t = np.arange(-half, half + 1, dtype=np.float64) * dt
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def mixed_phase_ricker_wavelet(
    f0: float,
    dt: float,
    phase_deg: float = 45.0,
    duration: float = 0.128,
) -> np.ndarray:
    """Constant-phase-rotated Ricker wavelet (mixed-phase mismatch test)."""
    w0 = ricker_wavelet(f0=f0, dt=dt, duration=duration)
    n = len(w0)
    nfft = 1 << int(math.ceil(math.log2(max(4 * n, 512))))
    W = np.fft.rfft(w0, n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=dt)
    phi = np.deg2rad(float(phase_deg))
    rot = np.exp(-1j * phi * (freqs > 0.0))
    W_rot = W * rot
    W_rot[0] = W[0].real
    if nfft % 2 == 0:
        W_rot[-1] = W[-1].real
    w_rot = np.fft.irfft(W_rot, n=nfft)[:n]
    return w_rot * (np.linalg.norm(w0) / max(np.linalg.norm(w_rot), 1e-12))


def build_attenuation_matrix(
    nt: int,
    dt: float,
    q_profile: Union[float, np.ndarray],
    f_ref: Optional[float] = None,
    t_offset: float = 0.0,
    nfft: Optional[int] = None,
) -> np.ndarray:
    """Exact real (nt, nt) time-domain Wang power-law forward attenuation operator L_Q."""
    if f_ref is None:
        f_ref = 1.0 / (2.0 * dt)
    if nfft is None:
        nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))

    freqs = np.fft.rfftfreq(nfft, d=dt)
    nf = freqs.shape[0]
    omega = 2.0 * np.pi * freqs
    ratio = np.maximum(freqs / float(f_ref), 1e-12)

    if np.ndim(q_profile) == 0:
        q_arr = np.full(nt, float(q_profile), dtype=np.float64)
        is_const = True
    else:
        q_arr = np.asarray(q_profile, dtype=np.float64).ravel()
        if q_arr.shape[0] != nt:
            raise ValueError(f"q_profile length {q_arr.shape[0]} != nt {nt}")
        is_const = bool(np.allclose(q_arr, q_arr[0]))

    t_local = np.arange(nt, dtype=np.float64) * dt
    t_abs = t_offset + t_local

    if is_const:
        q0 = float(q_arr[0])
        if np.isinf(q0) or q0 > 1e12:
            amp_exp = np.zeros((nt, nf), dtype=np.float64)
            disp_shift = np.zeros((nt, nf), dtype=np.float64)
        else:
            gamma = 1.0 / (np.pi * q0)
            pow_w = ratio ** gamma
            pow_w[0] = 1.0
            amp_exp = -np.outer(t_abs, (omega / (2.0 * q0)) * pow_w)
            disp_shift = np.outer(t_abs, omega * (pow_w - 1.0))
    else:
        gamma_arr = np.where(np.isfinite(q_arr) & (q_arr < 1e12), 1.0 / (np.pi * q_arr), 0.0)
        inv_2q = np.where(np.isfinite(q_arr) & (q_arr < 1e12), 1.0 / (2.0 * q_arr), 0.0)
        pow_w = np.power(ratio[None, :], gamma_arr[:, None])
        pow_w[:, 0] = 1.0
        atten_rate = (omega[None, :] * inv_2q[:, None]) * pow_w
        disp_rate = omega[None, :] * (pow_w - 1.0)

        amp_exp = np.zeros((nt, nf), dtype=np.float64)
        disp_shift = np.zeros((nt, nf), dtype=np.float64)
        if t_offset > 0.0:
            amp_exp[0] = -t_offset * atten_rate[0]
            disp_shift[0] = t_offset * disp_rate[0]
        if nt > 1:
            amp_exp[1:] = amp_exp[0:1] - np.cumsum(0.5 * (atten_rate[:-1] + atten_rate[1:]) * dt, axis=0)
            disp_shift[1:] = disp_shift[0:1] + np.cumsum(0.5 * (disp_rate[:-1] + disp_rate[1:]) * dt, axis=0)

    H = np.exp(amp_exp + 1j * disp_shift)
    k_idx = np.arange(nf, dtype=np.float64)
    m_idx = np.arange(nt, dtype=np.float64)
    phase_m = np.exp(1j * (2.0 * np.pi / nfft) * np.outer(m_idx, k_idx))
    L_full = np.fft.irfft(np.conj(H * phase_m), n=nfft, axis=1)
    return np.ascontiguousarray(L_full[:, :nt], dtype=np.float64)


def build_gsls_viscoelastic_matrix(
    nt: int,
    dt: float,
    q_target: float = 50.0,
    relax_freqs_hz: Tuple[float, ...] = (6.0, 26.0, 95.0),
    f_ref_hz: Optional[float] = None,
    nfft: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Independent causal 3-mechanism GSLS viscoelastic forward operator."""
    if f_ref_hz is None:
        f_ref_hz = 1.0 / (2.0 * dt)
    if nfft is None:
        nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))

    w_l = 2.0 * np.pi * np.asarray(relax_freqs_hz, dtype=np.float64)
    f_fit = np.geomspace(5.0, 100.0, 60)
    w_fit = 2.0 * np.pi * f_fit
    A_fit = (w_fit[:, None] * w_l[None, :]) / (w_fit[:, None] ** 2 + w_l[None, :] ** 2)
    rhs_fit = np.full(len(f_fit), 1.0 / float(q_target), dtype=np.float64)
    y_l, _, _, _ = np.linalg.lstsq(A_fit, rhs_fit, rcond=None)
    y_l = np.maximum(y_l, 1e-6)

    freqs = np.fft.rfftfreq(nfft, d=dt)
    nf = freqs.shape[0]
    omega = 2.0 * np.pi * freqs

    iw = 1j * omega[:, None]
    M_rel = 1.0 + np.sum(y_l[None, :] * (iw / (iw + w_l[None, :])), axis=1)
    iw_ref = 1j * (2.0 * np.pi * float(f_ref_hz))
    M_ref = 1.0 + float(np.sum(y_l * np.real(iw_ref / (iw_ref + w_l))))
    s_ratio = np.sqrt(M_ref / M_rel)
    s_re = np.abs(np.real(s_ratio))
    s_im = -np.abs(np.imag(s_ratio))

    t_local = np.arange(nt, dtype=np.float64) * dt
    amp_exp = np.outer(t_local, omega * s_im)
    disp_shift = np.outer(t_local, -omega * (s_re - 1.0))
    amp_exp[:, 0] = 0.0
    disp_shift[:, 0] = 0.0

    H = np.exp(amp_exp + 1j * disp_shift)
    k_idx = np.arange(nf, dtype=np.float64)
    m_idx = np.arange(nt, dtype=np.float64)
    phase_m = np.exp(1j * (2.0 * np.pi / nfft) * np.outer(m_idx, k_idx))
    L_full = np.fft.irfft(np.conj(H * phase_m), n=nfft, axis=1)
    L_gsls = np.ascontiguousarray(L_full[:, :nt], dtype=np.float64)

    q_eff_band = np.real(M_rel) / np.maximum(np.imag(M_rel), 1e-12)
    m_band = (freqs >= 10.0) & (freqs <= 80.0)
    diag = {
        "relax_freqs_hz": list(relax_freqs_hz),
        "y_l": [float(v) for v in y_l],
        "q_gsls_10_80_min": float(np.min(q_eff_band[m_band])),
        "q_gsls_10_80_max": float(np.max(q_eff_band[m_band])),
        "q_gsls_10_80_mean": float(np.mean(q_eff_band[m_band])),
    }
    return L_gsls, diag


def build_time_weight(
    nt: int,
    dt: float,
    q_eff: float,
    f_dom: float = 30.0,
    max_gain: float = 4.0,
) -> np.ndarray:
    """Bounded exponential shallow-deep balance vector T(tau) (RMS-normalized to 1)."""
    t_local = np.arange(nt, dtype=np.float64) * dt
    exponent = np.pi * f_dom * t_local / max(2.0 * float(q_eff), 1.0)
    exponent = np.minimum(exponent, math.log(max(max_gain, 1.0)))
    w = np.exp(exponent)
    return w / np.sqrt(np.mean(w ** 2))


def estimate_noise_sigma(data: np.ndarray) -> float:
    """Unsupervised white-noise sigma estimate via 2nd temporal difference MAD."""
    Y = np.asarray(data, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    d2 = Y[2:, :] - 2.0 * Y[1:-1, :] + Y[:-2, :]
    return float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))


def estimate_coherence_band(
    section: np.ndarray,
    dt: float,
    t_slice: Optional[slice] = None,
    snr_thresh: float = 1.0,
    min_fmax_hz: float = 45.0,
) -> Dict[str, float]:
    """Data-driven unsupervised effective signal bandwidth f_max and dominant peak f_dom."""
    X = np.asarray(section, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if t_slice is not None:
        X = X[t_slice, :]
    nt, nx = X.shape
    win = np.hanning(nt)[:, None]
    nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 512))))
    F = np.fft.rfft(X * win, n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=dt)

    def _sm(v: np.ndarray, k: int = 5) -> np.ndarray:
        return np.convolve(v, np.ones(k) / k, mode="same")

    P = _sm(np.mean(np.abs(F) ** 2, axis=1), 5)
    amp = np.sqrt(np.maximum(P, 0.0))
    m_peak = freqs >= 5.0
    f_dom = float(freqs[m_peak][int(np.argmax(amp[m_peak]))])

    if nx >= 2:
        C = _sm(np.mean(np.real(F[:, :-1] * np.conj(F[:, 1:])), axis=1), 5)
        C_pos = np.maximum(C, 0.0)
        snr = C_pos / np.maximum(P - C_pos, 1e-30 * max(float(np.max(P)), 1e-30))
        i0 = int(np.argmin(np.abs(freqs - f_dom)))
        i = i0
        while i + 1 < len(freqs) and snr[i + 1] >= snr_thresh:
            i += 1
        f_coh_max = float(freqs[i])
        amp_rel = np.sqrt(C_pos) / max(float(np.max(np.sqrt(C_pos))), 1e-30)
        idx_amp = np.where((freqs >= f_dom) & (amp_rel >= 0.06))[0]
        f_amp_max = float(freqs[idx_amp[-1]]) if len(idx_amp) > 0 else f_coh_max
        f_max = max(min(max(f_coh_max, f_amp_max), 0.90 * freqs[-1]), min_fmax_hz)
    else:
        amp_rel = amp / max(float(np.max(amp)), 1e-30)
        idx = np.where((freqs >= f_dom) & (amp_rel >= 0.06))[0]
        f_max = max(float(freqs[idx[-1]]) if len(idx) > 0 else min_fmax_hz, min_fmax_hz)
        f_coh_max = f_max

    return {
        "f_dom_hz": f_dom,
        "f_coh_max_hz": float(f_coh_max),
        "f_max_hz": float(f_max),
        "f_nyq_hz": float(freqs[-1]),
    }


def add_gaussian_noise_snr(clean: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = float(np.mean(clean.astype(np.float64) ** 2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    return clean + rng.normal(0.0, math.sqrt(noise_power), size=clean.shape)


def add_colored_nongaussian_noise_snr(
    clean: np.ndarray,
    dt: float,
    snr_db: float,
    rng: np.random.Generator,
    band_hz: Tuple[float, float] = (8.0, 85.0),
    student_df: float = 3.0,
    spike_frac: float = 0.004,
) -> np.ndarray:
    """Band-limited colored noise + heavy-tail Student-t + sparse erratic spikes."""
    nt, nx = clean.shape
    nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    lo, hi = band_hz
    w = np.zeros_like(freqs)
    w[(freqs >= lo) & (freqs <= hi)] = 1.0
    t_lo = (freqs > max(lo - 4.0, 0.0)) & (freqs < lo)
    t_hi = (freqs > hi) & (freqs < hi + 10.0)
    w[t_lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[t_lo] - max(lo - 4.0, 0.0)) / max(lo - max(lo - 4.0, 0.0), 1e-6)))
    w[t_hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[t_hi] - hi) / 10.0))
    w = w * np.exp(-0.5 * ((freqs - 32.0) / 28.0) ** 2) + 0.15 * w

    raw = rng.standard_t(df=student_df, size=(nt, nx))
    F = np.fft.rfft(raw, n=nfft, axis=0)
    colored = np.fft.irfft(F * w[:, None], n=nfft, axis=0)[:nt]
    colored = gaussian_filter(colored, sigma=(0.0, 0.7), mode="reflect")

    n_sp = max(1, int(round(spike_frac * nt * nx)))
    sp_t = rng.integers(0, nt, size=n_sp)
    sp_x = rng.integers(0, nx, size=n_sp)
    sp_amp = rng.choice([-1.0, 1.0], size=n_sp) * (3.5 * float(np.std(colored)))
    colored[sp_t, sp_x] += sp_amp

    sig_power = float(np.mean(clean.astype(np.float64) ** 2))
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    cur_power = max(float(np.mean(colored ** 2)), 1e-30)
    noise = colored * math.sqrt(target_noise_power / cur_power)
    return clean + noise


def compute_snr_mse(pred: np.ndarray, truth: np.ndarray) -> Tuple[float, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    diff = p - t
    mse = float(np.mean(diff ** 2))
    snr = float(10.0 * np.log10(float(np.sum(t ** 2)) / max(float(np.sum(diff ** 2)), 1e-30)))
    return snr, mse


def estimate_structure_tensor_dip(
    section: np.ndarray,
    sigma_grad: Tuple[float, float] = (3.5, 1.8),
    sigma_smooth: Tuple[float, float] = (12.0, 4.0),
    max_slope: float = 3.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate local reflector slope p = dt_idx / dx_idx and coherency c in [0, 1] strictly from D_obs."""
    sec = np.asarray(section, dtype=np.float64)
    s = gaussian_filter(sec, sigma=sigma_grad, mode="nearest")
    gt = np.gradient(s, axis=0)
    gx = np.gradient(s, axis=1)

    j_tt = gaussian_filter(gt * gt, sigma=sigma_smooth, mode="nearest")
    j_xx = gaussian_filter(gx * gx, sigma=sigma_smooth, mode="nearest")
    j_tx = gaussian_filter(gt * gx, sigma=sigma_smooth, mode="nearest")

    tr = j_tt + j_xx
    df = j_tt - j_xx
    disc = np.sqrt(np.maximum(df * df + 4.0 * j_tx * j_tx, 0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)

    eps = 1e-12 * max(float(np.max(lam1)), 1.0)
    coherency = np.clip((lam1 - lam2) / (lam1 + lam2 + eps), 0.0, 1.0)
    denom = np.maximum(j_tt - lam2, 1e-12 * max(float(np.max(j_tt)), 1.0))
    slope = np.clip(-j_tx / denom, -max_slope, max_slope) * coherency
    return slope.astype(np.float32), coherency.astype(np.float32)


def build_edge_factors(
    Y: np.ndarray,
    p: np.ndarray,
    c: np.ndarray,
    dt: float,
    bandpass_order: int = 4,
    bandpass_lo_hz: float = 8.0,
    bandpass_hi_cap_hz: float = 45.0,
    bandpass_nyq_frac: float = 0.8,
    win_half_ms: float = 20.0,
    rms_fallback_frac: float = 0.05,
    std_fallback_frac: float = 1e-8,
    s_scale: float = 0.5,
    p_scale: float = 0.25,
) -> Dict[str, object]:
    """Compute strictly unsupervised adjacent-pair edge factors S (waveform similarity) and
    P (dip consistency) directly from normalized observation Y and structure-tensor (p, c).

    Frozen Round-5 specification:
    - Zero-phase temporal bandpass: butter(N=4, [8, min(45, 0.8*f_Nyquist)], output='sos') + sosfiltfilt
      (used strictly for S estimation, never replacing Y in forward physics).
    - Pre-warped right trace along p[:, :-1] with explicit out-of-bounds mask valid_warp.
    - Masked +-20 ms demeaned Pearson correlation r clipped to [-1, 1]; S = exp(-(1 - r) / 0.5).
    - Fallback S = 1.0 whenever valid samples < 0.5 * win_len, or either window RMS < 5% of global
      bandpassed RMS, or either demeaned window std < 1e-8 * global bandpassed RMS (constant traces).
    - Dip consistency delta = |p_i - warp(p_{i+1})|, P = exp(-0.5 * (delta / p_scale)^2), P = 1 out of bounds.
    """
    Y_f = np.asarray(Y, dtype=np.float64)
    p_f = np.asarray(p, dtype=np.float64)
    c_f = np.asarray(c, dtype=np.float64)
    if Y_f.ndim != 2:
        raise ValueError(f"Expected 2D section (nt, nx), got shape {Y_f.shape}")
    nt, nx = Y_f.shape
    if p_f.shape != (nt, nx) or c_f.shape != (nt, nx):
        raise ValueError(f"Shape mismatch: Y={Y_f.shape}, p={p_f.shape}, c={c_f.shape}")

    fs = 1.0 / float(dt)
    f_nyq = 0.5 * fs
    f_hi = min(float(bandpass_hi_cap_hz), float(bandpass_nyq_frac) * f_nyq)
    f_lo = min(float(bandpass_lo_hz), 0.5 * f_hi)
    half_w = max(1, int(round((float(win_half_ms) / 1000.0) / float(dt))))
    win_len = 2 * half_w + 1

    if nx < 2:
        empty_f = np.empty((nt, 0), dtype=np.float32)
        empty_b = np.empty((nt, 0), dtype=bool)
        return {
            "S": empty_f,
            "P": empty_f,
            "b": empty_f,
            "delta": empty_f,
            "r": empty_f,
            "valid_warp": empty_b,
            "valid_window": empty_b,
            "fallback_mask": empty_b,
            "fallback_frac": 0.0,
            "rms_global": 0.0,
            "f_hi_hz": float(f_hi),
            "win_len": int(win_len),
            "s_quantiles": {},
            "p_quantiles": {},
            "delta_quantiles": {},
        }

    p_pair = p_f[:, :-1]
    c_pair = np.clip(c_f[:, :-1], 0.0, 1.0)
    b = c_pair ** 2

    t_idx = np.arange(nt, dtype=np.float64)[:, None]
    t_q = t_idx + p_pair
    valid_warp = (t_q >= 0.0) & (t_q <= float(nt - 1))
    t_q_clip = np.clip(t_q, 0.0, float(nt - 1))
    i0 = np.floor(t_q_clip).astype(np.int64)
    i1 = np.minimum(i0 + 1, nt - 1)
    a = t_q_clip - i0
    cols = np.arange(nx - 1, dtype=np.int64)[None, :]

    # Dip consistency P
    p_right = p_f[:, 1:]
    p_warp = (1.0 - a) * p_right[i0, cols] + a * p_right[i1, cols]
    delta = np.abs(p_pair - p_warp)
    P = np.where(valid_warp, np.exp(-0.5 * (delta / float(p_scale)) ** 2), 1.0)

    # Zero-phase temporal Butterworth bandpass strictly for S estimation
    sos = butter(int(bandpass_order), [f_lo, f_hi], btype="bandpass", fs=fs, output="sos")
    default_padlen = 3 * (2 * len(sos) + 1 - min(int(np.sum(sos[:, 2] == 0)), int(np.sum(sos[:, 5] == 0))))
    if nt > default_padlen + 1:
        Y_bp = sosfiltfilt(sos, Y_f, axis=0)
    else:
        Y_bp = sosfiltfilt(sos, Y_f, axis=0, padlen=max(0, nt - 1))

    rms_global = float(np.sqrt(np.mean(Y_bp ** 2)))
    if not np.isfinite(rms_global) or rms_global < 1e-12:
        S = np.ones((nt, nx - 1), dtype=np.float64)
        r = np.ones((nt, nx - 1), dtype=np.float64)
        fallback = np.ones((nt, nx - 1), dtype=bool)
        valid_window = np.zeros((nt, nx - 1), dtype=bool)
    else:
        Y_left = Y_bp[:, :-1]
        Y_right = Y_bp[:, 1:]
        Y_warp = (1.0 - a) * Y_right[i0, cols] + a * Y_right[i1, cols]

        m = valid_warp.astype(np.float64)
        u = Y_left * m
        v = Y_warp * m

        lo_idx = np.maximum(0, np.arange(nt) - half_w)
        hi_idx = np.minimum(nt, np.arange(nt) + half_w + 1)

        def _win_sum(arr: np.ndarray) -> np.ndarray:
            cs = np.zeros((nt + 1, nx - 1), dtype=np.float64)
            cs[1:] = np.cumsum(arr, axis=0)
            return cs[hi_idx] - cs[lo_idx]

        cnt = _win_sum(m)
        su = _win_sum(u)
        sv = _win_sum(v)
        su2 = _win_sum(u * u)
        sv2 = _win_sum(v * v)
        suv = _win_sum(u * v)

        safe_cnt = np.maximum(cnt, 1.0)
        rms_u = np.sqrt(np.maximum(su2 / safe_cnt, 0.0))
        rms_v = np.sqrt(np.maximum(sv2 / safe_cnt, 0.0))
        var_u = np.maximum(su2 - (su * su) / safe_cnt, 0.0)
        var_v = np.maximum(sv2 - (sv * sv) / safe_cnt, 0.0)
        std_u = np.sqrt(var_u / safe_cnt)
        std_v = np.sqrt(var_v / safe_cnt)
        cov_uv = suv - (su * sv) / safe_cnt

        rms_thr = float(rms_fallback_frac) * rms_global
        std_thr = float(std_fallback_frac) * rms_global
        fallback = (
            (cnt < 0.5 * float(win_len))
            | (rms_u < rms_thr)
            | (rms_v < rms_thr)
            | (std_u < std_thr)
            | (std_v < std_thr)
        )
        valid_window = ~fallback
        denom = np.sqrt(np.maximum(var_u * var_v, 1e-30))
        r = np.where(fallback, 1.0, np.clip(cov_uv / denom, -1.0, 1.0))
        S = np.where(fallback, 1.0, np.exp(-(1.0 - r) / float(s_scale)))

    pct_keys = ("q01", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q99")
    pct_vals = [1, 5, 10, 25, 50, 75, 90, 95, 99]

    def _qdict(arr: np.ndarray) -> Dict[str, float]:
        qs = np.percentile(arr, pct_vals)
        return {k: round(float(v), 5) for k, v in zip(pct_keys, qs)}

    return {
        "S": S.astype(np.float32),
        "P": P.astype(np.float32),
        "b": b.astype(np.float32),
        "delta": delta.astype(np.float32),
        "r": r.astype(np.float32),
        "valid_warp": valid_warp,
        "valid_window": valid_window,
        "fallback_mask": fallback,
        "fallback_frac": float(np.mean(fallback)),
        "rms_global": float(rms_global),
        "f_hi_hz": float(f_hi),
        "win_len": int(win_len),
        "s_quantiles": _qdict(S),
        "p_quantiles": _qdict(P),
        "delta_quantiles": _qdict(delta[valid_warp]) if np.any(valid_warp) else {},
    }


def build_multiband_masks(
    n_pad: int,
    dt: float,
    f_max_hz: float,
    low_frac: float = 0.35,
    mid_frac: float = 0.70,
    high_frac: float = 1.00,
    trans_half_frac: float = 0.025,
) -> Dict[str, np.ndarray]:
    """Build 4 complementary real rFFT masks (low, mid, high, oob) summing strictly to 1 at every bin.

    Boundaries: 0.35*F, 0.70*F, F, each with half-cosine transition +-0.025*F.
    """
    freqs = np.fft.rfftfreq(int(n_pad), d=float(dt))
    F = float(f_max_hz)
    f1 = float(low_frac) * F
    f2 = float(mid_frac) * F
    f3 = float(high_frac) * F
    hw = max(float(trans_half_frac) * F, 1e-6)

    def _smooth_step(f: np.ndarray, fb: float) -> np.ndarray:
        s = np.zeros_like(f, dtype=np.float64)
        lo, hi = fb - hw, fb + hw
        in_tr = (f > lo) & (f < hi)
        s[in_tr] = 0.5 * (1.0 - np.cos(np.pi * (f[in_tr] - lo) / (2.0 * hw)))
        s[f >= hi] = 1.0
        return s

    s1 = _smooth_step(freqs, f1)
    s2 = _smooth_step(freqs, f2)
    s3 = _smooth_step(freqs, f3)

    m_low = np.clip(1.0 - s1, 0.0, 1.0)
    m_mid = np.clip(s1 - s2, 0.0, 1.0)
    m_high = np.clip(s2 - s3, 0.0, 1.0)
    m_oob = np.clip(s3, 0.0, 1.0)
    assert float(np.max(np.abs((m_low + m_mid + m_high + m_oob) - 1.0))) < 1e-12
    return {
        "freqs": freqs,
        "low": m_low,
        "mid": m_mid,
        "high": m_high,
        "oob": m_oob,
    }


def apply_band_filter_np(x: np.ndarray, mask: np.ndarray, pad: int) -> np.ndarray:
    """Apply real rFFT band mask with temporal reflection padding of `pad` samples on both ends."""
    arr = np.asarray(x, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]
    nt = arr.shape[0]
    p = min(int(pad), max(nt - 2, 0))
    if p > 0:
        padded = np.concatenate([arr[1 : p + 1][::-1], arr, arr[nt - 1 - p : nt - 1][::-1]], axis=0)
    else:
        padded = arr
    n_pad = padded.shape[0]
    spec = np.fft.rfft(padded, n=n_pad, axis=0)
    out_pad = np.fft.irfft(spec * mask[:, None], n=n_pad, axis=0)
    out = out_pad[p : p + nt] if p > 0 else out_pad
    return out[:, 0] if was_1d else out

