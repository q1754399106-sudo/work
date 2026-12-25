"""Physics operators for large-scale PCDL-AC flagship benchmark.

Includes:
- Exact Wang (2006) / Gao (2025) constant-Q and depth-varying Q(tau) forward operator L_Q
- Independent 3-Mechanism Generalized Standard Linear Solid (GSLS / Emmerich-Korn) causal
  viscoelastic forward operator L_GSLS for Zero-Inverse-Crime stress testing (Suite C4b)
- Bounded shallow-deep time weight T(tau)
- Unsupervised noise sigma and coherence-SNR bandwidth estimation
- Colored band-limited + heavy-tail non-Gaussian noise and mixed-phase Ricker wavelets (Suite C3)
- Structure-tensor dip and coherency estimation
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter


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
    """Constant-phase-rotated Ricker wavelet (mixed-phase mismatch test, Suite C3)."""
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
    """Independent causal 3-mechanism Generalized Standard Linear Solid (GSLS / Emmerich-Korn)
    viscoelastic forward operator for Zero-Inverse-Crime testing (Suite C4b).

    Uses physical Zener / Maxwell relaxation bodies:
        M(w) / M_r = 1 + sum_{l=1}^L y_l * (i * w / (i * w + w_l))
    where weights y_l are fitted via nonnegative least squares (Emmerich & Korn 1987) so that
    Q^{-1}(w) = Im(M(w)) / Re(M(w)) approximates 1 / q_target across 5-100 Hz with genuine
    physical multi-mechanism Q(f) ripple and Kramers-Kronig causal dispersion distinct from
    Wang's frequency-domain power-law L_Q.
    """
    if f_ref_hz is None:
        f_ref_hz = 1.0 / (2.0 * dt)
    if nfft is None:
        nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))

    w_l = 2.0 * np.pi * np.asarray(relax_freqs_hz, dtype=np.float64)
    # Fit relaxation weights y_l on log-spaced frequency band [5, 100] Hz
    f_fit = np.geomspace(5.0, 100.0, 60)
    w_fit = 2.0 * np.pi * f_fit
    # Q^{-1}(w) ≈ sum_l y_l * (w * w_l) / (w^2 + w_l^2)
    A_fit = (w_fit[:, None] * w_l[None, :]) / (w_fit[:, None] ** 2 + w_l[None, :] ** 2)
    rhs_fit = np.full(len(f_fit), 1.0 / float(q_target), dtype=np.float64)
    y_l, _, _, _ = np.linalg.lstsq(A_fit, rhs_fit, rcond=None)
    y_l = np.maximum(y_l, 1e-6)

    freqs = np.fft.rfftfreq(nfft, d=dt)
    nf = freqs.shape[0]
    omega = 2.0 * np.pi * freqs

    # Exact causal complex modulus M(omega) / M_r
    iw = 1j * omega[:, None]
    M_rel = 1.0 + np.sum(y_l[None, :] * (iw / (iw + w_l[None, :])), axis=1)
    # Reference complex modulus at f_ref_hz so phase velocity at f_ref_hz matches elastic c0
    iw_ref = 1j * (2.0 * np.pi * float(f_ref_hz))
    M_ref = 1.0 + float(np.sum(y_l * np.real(iw_ref / (iw_ref + w_l))))
    # Complex slowness ratio s(w)/s_ref = sqrt(M_ref / M(w)) = c_ref / c_complex(w)
    s_ratio = np.sqrt(M_ref / M_rel)
    # Enforce causal sign: Re(s_ratio) > 0, Im(s_ratio) <= 0 so exp(-i * omega * t * s_ratio) decays!
    s_re = np.abs(np.real(s_ratio))
    s_im = -np.abs(np.imag(s_ratio))

    t_local = np.arange(nt, dtype=np.float64) * dt
    # In travel-time coordinates: attenuation exp(omega * t * s_im), dispersion exp(-i * omega * t * (s_re - 1))
    # Sign convention matching build_attenuation_matrix (conjugate IRFFT -> causal delay for s_re > 1)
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
    """Band-limited colored noise + heavy-tail Student-t + sparse erratic spikes (Suite C3)."""
    nt, nx = clean.shape
    nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    # Smooth cosine bandpass weight concentrating noise inside seismic signal band!
    lo, hi = band_hz
    w = np.zeros_like(freqs)
    w[(freqs >= lo) & (freqs <= hi)] = 1.0
    t_lo = (freqs > max(lo - 4.0, 0.0)) & (freqs < lo)
    t_hi = (freqs > hi) & (freqs < hi + 10.0)
    w[t_lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[t_lo] - max(lo - 4.0, 0.0)) / max(lo - max(lo - 4.0, 0.0), 1e-6)))
    w[t_hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[t_hi] - hi) / 10.0))
    # Colored pink-ish tilt emphasizing 15-60 Hz
    w = w * np.exp(-0.5 * ((freqs - 32.0) / 28.0) ** 2) + 0.15 * w

    # Heavy-tail Student-t base -> temporally colored + mild lateral correlation (3-trace)
    raw = rng.standard_t(df=student_df, size=(nt, nx))
    F = np.fft.rfft(raw, n=nfft, axis=0)
    colored = np.fft.irfft(F * w[:, None], n=nfft, axis=0)[:nt]
    # Mild 3-trace spatial correlation (realistic coherent-ish ambient noise)
    colored = gaussian_filter(colored, sigma=(0.0, 0.7), mode="reflect")

    # Add sparse heavy impulsive glitches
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
