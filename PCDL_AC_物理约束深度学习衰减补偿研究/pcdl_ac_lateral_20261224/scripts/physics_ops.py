"""Physics forward attenuation operators L_Q and structure-tensor dip/coherency estimators.

Implements:
1. Exact constant-Q and layered/depth-varying time-domain attenuation matrix L_Q
   following Wang (2002, 2006, 2009) and Gao et al. (2025, IEEE TGRS, Eqs. 2-5),
   fixing the algebraic factoring typo in Gao et al. Eq. (3) lines 5-6.
2. Exponential shallow-deep balancing weight vector T(tau) with bounded dynamic range.
3. Structure-tensor local dip & coherency estimation purely from observed seismic section
   (zero ground-truth leakage) for dip-steered edge-preserving lateral regularization.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter


def ricker_wavelet(f0: float, dt: float, duration: float = 0.128) -> np.ndarray:
    """Zero-phase Ricker wavelet centered at sample len//2."""
    half = int(round((duration / 2.0) / dt))
    t = np.arange(-half, half + 1, dtype=np.float64) * dt
    a = (np.pi * f0 * t) ** 2
    w = (1.0 - 2.0 * a) * np.exp(-a)
    return w


def build_attenuation_matrix(
    nt: int,
    dt: float,
    q_profile: Union[float, np.ndarray],
    f_ref: Optional[float] = None,
    t_offset: float = 0.0,
    nfft: Optional[int] = None,
) -> np.ndarray:
    """Construct the (nt, nt) real time-domain forward attenuation operator L_Q.

    Supports both constant Q (float) and depth/time-varying Q(tau) (1D array of length nt).
    Follows Gao et al. (2025) Eq. (2) / Eq. (3) line 4:
        D(tau, w) = D(0, w) * exp( -int_0^tau [w / (2 Q(u)) * (w/w0)^gamma(u)] du
                                   + i * int_0^tau [w * (w/w0)^gamma(u)] du )
    When t_offset > 0 (e.g. a field window starting at t0 = 1.2 s), t_offset is handled
    consistently by placing the trace window on [t_offset, t_offset + (nt-1)*dt] or
    computing relative attenuation from t_offset if desired. Here tau_m = t_offset + m*dt
    for cumulative attenuation while preserving exact phase alignment t_m - t_k via:
        phase = w * ( tau_eff(m) - t_k )
    Notice that for t_offset = 0, tau_m = m*dt and t_k = k*dt, which matches Eq. (3) exactly
    and satisfies L_{Q->inf} = I exactly (within numerical tolerance).

    Parameters
    ----------
    nt : int
        Number of time samples per trace.
    dt : float
        Sampling interval in seconds.
    q_profile : float or np.ndarray
        Constant Q value or 1D array of length `nt` specifying Q(t_m).
    f_ref : float, optional
        Reference frequency in Hz. Defaults to Nyquist frequency 1 / (2 * dt),
        consistent with Wang (2002, 2006, 2009).
    t_offset : float
        Starting traveltime of sample 0 (seconds). When t_offset == 0, exact
        Wang/Gao formulation from t=0. When t_offset > 0, attenuation accumulates
        from t=0 through the first-sample Q value Q(0) up to t_offset, then integrates
        step-by-step over the window; phase dispersion is relative to tau_m so
        Q->inf still yields exact identity matrix I.
    nfft : int, optional
        FFT size used to discretize the Fourier integral (>= 2 * nt to prevent wraparound).

    Returns
    -------
    L_Q : np.ndarray of shape (nt, nt), float64
        Real time-domain attenuation matrix such that d_obs = L_Q @ d_sta.
    """
    if f_ref is None:
        f_ref = 1.0 / (2.0 * dt)
    if nfft is None:
        # Next power of 2 >= 2 * nt to eliminate circular wrap-around
        nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))

    # One-sided frequency grid [0, f_nyq]
    freqs = np.fft.rfftfreq(nfft, d=dt)  # shape (nf,)
    nf = freqs.shape[0]
    omega = 2.0 * np.pi * freqs  # (nf,)
    w0 = 2.0 * np.pi * f_ref
    ratio = np.maximum(freqs / f_ref, 1e-12)  # safe for f=0

    # Prepare Q(tau) profile
    if np.ndim(q_profile) == 0:
        q_val = float(q_profile)
        is_const_q = True
        q_arr = np.full(nt, q_val, dtype=np.float64)
    else:
        q_arr = np.asarray(q_profile, dtype=np.float64).ravel()
        if q_arr.shape[0] != nt:
            raise ValueError(f"q_profile length {q_arr.shape[0]} != nt {nt}")
        is_const_q = bool(np.allclose(q_arr, q_arr[0]))

    # Local time grid within window
    t_local = np.arange(nt, dtype=np.float64) * dt  # (nt,)
    t_abs = t_offset + t_local

    # Cumulative attenuation A_cum(m, k) and cumulative dispersion-shifted traveltime phase_cum(m, k)
    # where total phase relative to input sample t_local[j] is:
    #   i * omega_k * (t_local[m] - t_local[j]) + i * delta_phi(m, k)
    # and delta_phi(m, k) = int_0^{t_abs[m]} omega_k * ((w/w0)^gamma(u) - 1) du
    # Notice: when t_offset == 0, t_local[m] + int_0^{t_abs[m]} ((w/w0)^gamma - 1) du
    #         == int_0^{t_m} (w/w0)^gamma(u) du, IDENTICAL to Gao et al. Eq. (2)!
    if is_const_q:
        q0 = float(q_arr[0])
        if np.isinf(q0) or q0 > 1e12:
            amp_exp = np.zeros((nt, nf), dtype=np.float64)
            disp_shift = np.zeros((nt, nf), dtype=np.float64)
        else:
            gamma = 1.0 / (np.pi * q0)
            pow_w = ratio ** gamma  # (nf,)
            pow_w[0] = 1.0
            # Attenuation exponent: -omega * tau / (2Q) * (w/w0)^gamma
            amp_exp = -np.outer(t_abs, (omega / (2.0 * q0)) * pow_w)
            # Dispersion excess phase: omega * tau * ((w/w0)^gamma - 1)
            disp_shift = np.outer(t_abs, omega * (pow_w - 1.0))
    else:
        # Depth/time-varying Q(tau): exact trapezoidal / piecewise-constant cumulative integral
        gamma_arr = np.where(np.isfinite(q_arr) & (q_arr < 1e12), 1.0 / (np.pi * q_arr), 0.0)
        inv_2q = np.where(np.isfinite(q_arr) & (q_arr < 1e12), 1.0 / (2.0 * q_arr), 0.0)
        # pow_w[m, k] = (w_k / w0)^gamma(t_m)
        pow_w = np.power(ratio[None, :], gamma_arr[:, None])  # (nt, nf)
        pow_w[:, 0] = 1.0

        # Attenuation rate per unit time: (nt, nf)
        atten_rate = (omega[None, :] * inv_2q[:, None]) * pow_w
        disp_rate = omega[None, :] * (pow_w - 1.0)

        # Cumulative integral from t=0 to t_abs[m]
        # Before t_offset: constant overburden with q_arr[0]
        amp_exp = np.zeros((nt, nf), dtype=np.float64)
        disp_shift = np.zeros((nt, nf), dtype=np.float64)
        if t_offset > 0.0:
            amp_exp[0] = -t_offset * atten_rate[0]
            disp_shift[0] = t_offset * disp_rate[0]
        if nt > 1:
            # Trapezoidal cumulative integration over window intervals
            seg_atten = 0.5 * (atten_rate[:-1] + atten_rate[1:]) * dt
            seg_disp = 0.5 * (disp_rate[:-1] + disp_rate[1:]) * dt
            amp_exp[1:] = amp_exp[0:1] - np.cumsum(seg_atten, axis=0)
            disp_shift[1:] = disp_shift[0:1] + np.cumsum(seg_disp, axis=0)

    # Exact discrete Fourier weights for one-sided rfft -> real inverse transform:
    # d_obs(m) = (1/nfft) * Re( sum_{k=0}^{nfft/2} c_k * D_k * exp(i * 2pi*k*m/nfft) * H(m, k) )
    # where c_k = 1 for k=0 and k=nfft/2 (even nfft), else 2.
    # For matrix B: D_k = sum_{j=0}^{nt-1} d_j * exp(-i * 2pi*k*j/nfft).
    # Therefore L_Q[m, j] = (1/nfft) * Re( sum_k c_k * H(m, k) * exp(i * 2pi*k*(m - j)/nfft) )
    # Notice that if H(m, k) = 1 identically (Q -> inf), sum_k c_k * exp(i*2pi*k*(m-j)/nfft) / nfft = delta_{m,j}!
    weights = np.full(nf, 2.0 / nfft, dtype=np.float64)
    weights[0] = 1.0 / nfft
    if nfft % 2 == 0:
        weights[-1] = 1.0 / nfft

    # Transfer factor H(m, k) = exp(amp_exp + i * disp_shift)
    H = np.exp(amp_exp + 1j * disp_shift)  # (nt, nf)

    # Compute L_Q = Re( (H * weights) @ F_shift ) using batched irfft!
    # Wait: For fixed row m, L_Q[m, j] = (1/nfft) * Re( sum_k c_k * H(m,k) * exp(i*2pi*k*m/nfft) * exp(-i*2pi*k*j/nfft) )
    # Recall np.fft.irfft(X, n=nfft)[j] = (1/nfft) * Re( sum_k c_k * X_k * exp(+i*2pi*k*j/nfft) )
    # Since we need exp(-i*2pi*k*j/nfft) = conj(exp(+i*2pi*k*j/nfft)), and Re(Z) = Re(conj(Z)):
    #   L_Q[m, j] = irfft( conj(H(m, k) * exp(i*2pi*k*m/nfft)), n=nfft )[j]
    # Let's double check:
    #   irfft(conj(Y))[j] = (1/nfft) * Re( sum_k c_k * conj(Y_k) * exp(+i*2pi*k*j/nfft) )
    #                     = (1/nfft) * Re( sum_k c_k * Y_k * exp(-i*2pi*k*j/nfft) )  [QED!]
    k_idx = np.arange(nf, dtype=np.float64)
    m_idx = np.arange(nt, dtype=np.float64)
    phase_m = np.exp(1j * (2.0 * np.pi / nfft) * np.outer(m_idx, k_idx))  # (nt, nf)
    Y = H * phase_m
    L_full = np.fft.irfft(np.conj(Y), n=nfft, axis=1)
    L_Q = np.ascontiguousarray(L_full[:, :nt], dtype=np.float64)
    return L_Q


def build_time_weight(
    nt: int,
    dt: float,
    q_eff: float,
    f_dom: float = 30.0,
    max_gain: float = 5.0,
    t_offset: float = 0.0,
) -> np.ndarray:
    """Bounded exponential shallow-deep residual balance vector T(tau) (RMS-normalized to 1).

    Matches the exponential balancing principle in Gao et al. (2025) Eq. (8) while
    capping maximum weight ratio to `max_gain` to avoid unbounded deep noise amplification.
    """
    t_local = np.arange(nt, dtype=np.float64) * dt
    # Half-power attenuation compensation curve: exp(pi * f_dom * t / (2 * Q_eff))
    # (relative to window start so shallow sample has weight ~1)
    exponent = np.pi * f_dom * t_local / max(2.0 * float(q_eff), 1.0)
    exponent = np.minimum(exponent, math.log(max(max_gain, 1.0)))
    w = np.exp(exponent)
    w = w / np.sqrt(np.mean(w ** 2))
    return w


def add_gaussian_noise_snr(
    clean: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Add zero-mean white Gaussian noise at exact target SNR (dB) matching Eq. (11)."""
    sig_power = float(np.mean(clean.astype(np.float64) ** 2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, math.sqrt(noise_power), size=clean.shape)
    return clean + noise


def compute_snr_mse(pred: np.ndarray, truth: np.ndarray) -> Tuple[float, float]:
    """Exact evaluation metrics from Appendix Eqs. (11)-(12)."""
    pred_f = np.asarray(pred, dtype=np.float64)
    truth_f = np.asarray(truth, dtype=np.float64)
    diff = pred_f - truth_f
    mse = float(np.mean(diff ** 2))
    num = float(np.sum(truth_f ** 2))
    den = float(np.sum(diff ** 2))
    snr = float(10.0 * np.log10(num / max(den, 1e-30)))
    return snr, mse


def estimate_structure_tensor_dip(
    section: np.ndarray,
    sigma_grad: Tuple[float, float] = (3.0, 1.5),
    sigma_smooth: Tuple[float, float] = (12.0, 4.0),
    max_slope: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate local reflector slope p = dt_idx / dx_idx and coherency c in [0, 1].

    Computed purely from the observed seismic section `section` of shape (nt, nx)
    using the 2D gradient structure tensor (Fehmers & Höcker 2003 / Hale 2009).
    Zero ground-truth leakage.

    Returns
    -------
    slope : np.ndarray of shape (nt, nx), float32
        Local event slope in samples per trace (dt_samples / dx_traces), clipped to [-max_slope, max_slope].
        Along an event: u(t + slope, x + 1) ≈ u(t, x).
    coherency : np.ndarray of shape (nt, nx), float32
        Planarity / lateral coherency in [0, 1]: high along smooth coherent reflectors,
        low at faults, truncations, and random-noise-dominated zones.
    """
    sec = np.asarray(section, dtype=np.float64)
    # Pre-smooth slightly to suppress pixel-scale noise before derivatives
    s = gaussian_filter(sec, sigma=sigma_grad, mode="nearest")
    gt = np.gradient(s, axis=0)
    gx = np.gradient(s, axis=1)

    j_tt = gaussian_filter(gt * gt, sigma=sigma_smooth, mode="nearest")
    j_xx = gaussian_filter(gx * gx, sigma=sigma_smooth, mode="nearest")
    j_tx = gaussian_filter(gt * gx, sigma=sigma_smooth, mode="nearest")

    # Eigenvalues of 2x2 symmetric structure tensor [[j_tt, j_tx], [j_tx, j_xx]]
    trace = j_tt + j_xx
    diff = j_tt - j_xx
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * j_tx * j_tx, 0.0))
    lam1 = 0.5 * (trace + disc)  # largest eigenvalue (normal to reflector)
    lam2 = 0.5 * (trace - disc)  # smallest eigenvalue (tangent along reflector)

    # Coherency (anisotropy): (lam1 - lam2) / (lam1 + lam2 + eps)
    eps = 1e-12 * max(float(np.max(lam1)), 1.0)
    coherency = np.clip((lam1 - lam2) / (lam1 + lam2 + eps), 0.0, 1.0)

    # Principal gradient eigenvector (v_t, v_x) corresponds to lam1:
    # (j_tt - lam1) v_t + j_tx v_x = 0 => tangent along event (dt, dx) satisfies v_t*dt + v_x*dx = 0
    # => slope p = dt / dx = -v_x / v_t = -j_tx / (j_tt - lam2)  (since lam1 - j_xx = j_tt - lam2)
    denom = np.maximum(j_tt - lam2, 1e-12 * max(float(np.max(j_tt)), 1.0))
    slope = -j_tx / denom
    # Downweight unreliable slopes in near-zero-coherency zones
    slope = np.clip(slope, -max_slope, max_slope) * coherency

    return slope.astype(np.float32), coherency.astype(np.float32)
