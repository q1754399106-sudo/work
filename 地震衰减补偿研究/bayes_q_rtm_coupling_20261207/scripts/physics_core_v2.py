"""Core physics operators, v1/v2 summary statistics, in-band noise estimation (Fix 2),
posterior null-hypothesis gating (Fix 3), 1 ms analytic backends (incl. bent UQW-Sym20),
and zero-omission metrics for bayes_q_rtm_coupling_20261207.

Exact sign & operator parity preserved with:
  - rnpe_qest_gate0_20261207/scripts/physics_core.py
  - fk_diff_qcomp_gate0_20261202/scripts/fk_diff_core.m
  - uq_rtm_p1_geophysics_20261202/scripts/uq_rtm_p1_core.m
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

# Global pre-registered constants
N_SAMPLES: int = 256
DT_S: float = 0.004
FREF_HZ: float = 25.0
FP_DEFAULT_HZ: float = 25.0
TAU_REF_BEND_S: float = 0.8
BEND_F0_HZ: float = 10.0
BEND_CAP_FRAC: float = 0.65

ETA_MIN: float = 0.0
ETA_MAX: float = 45.0
C2_MIN: float = -1.5
C2_MAX: float = 2.0

# Fix 3 pre-registered negligible-attenuation threshold (Q_max = 667, <1 dB @ 25 Hz / 1 s)
ETA_NULL_MIN_V2: float = 1.5
GATE_MODES: tuple[str, ...] = ("NoGate", "Hard90", "Hard95", "SoftProb")

# Summary-statistic windowing & bands
WIN_LEN: int = 88  # 352 ms at 4 ms
WIN_STARTS: tuple[int, ...] = (8, 56, 104, 152)
NFFT_WIN: int = 256
BAND_EDGES_HZ: tuple[tuple[float, float], ...] = tuple(
    (8.0 + 5.0 * k, 13.0 + 5.0 * k) for k in range(11)
)
BAND_CENTERS_HZ: np.ndarray = np.array(
    [0.5 * (a + b) for a, b in BAND_EDGES_HZ], dtype=np.float64
)
N_BANDS: int = len(BAND_EDGES_HZ)  # 11
SUMMARY_DIM: int = 20

# Strict upper frequency allowed in Fix 2 in-band noise estimator (never touches [95, 120] Hz!)
INBAND_NOISE_MAX_HZ: float = 56.0
SNR_CAP_V2: float = 100.0
DYN_FLOOR_V2: float = 1e-4  # 40 dB dynamic range floor

SUMMARY_NAMES_V1: tuple[str, ...] = tuple(
    [f"alpha_{c:.1f}Hz" for c in BAND_CENTERS_HZ]
    + [
        "fc_shallow_Hz",
        "fc_shift_Hz_per_s",
        "bw_shallow_Hz",
        "eta_proxy_low",
        "eta_proxy_high",
        "env_decay_per_s",
        "log_snr_mid",
        "log_snr_high",
        "hf_depth_curv",
    ]
)

SUMMARY_NAMES_V2: tuple[str, ...] = tuple(
    [f"dalpha_{c:.1f}Hz" for c in BAND_CENTERS_HZ]
    + [
        "fc_shallow_Hz",
        "fc_shift_Hz_per_s",
        "bw_shallow_Hz",
        "eta_proxy_low",
        "eta_proxy_high",
        "bw_shift_Hz_per_s",
        "log_snr_mid_ib",
        "log_snr_high_ib",
        "hf_depth_curv",
    ]
)

A_DENSE_SCA: float = 2.0 ** -13


# =============================================================================
# 1. Exact Kolsky Constant-Q and Bent Attenuation Operators
# =============================================================================


def atten_rate_exact(
    f: np.ndarray, eta: float | np.ndarray, c2_1e3: float | np.ndarray = 0.0
) -> np.ndarray:
    """Exact effective amplitude attenuation rate alpha(f) [s^-1]."""
    base = np.pi * f * (eta / 1000.0)
    c2 = c2_1e3 * 1e-3
    bend = (c2 / TAU_REF_BEND_S) * np.maximum(f - BEND_F0_HZ, 0.0) ** 2
    return np.maximum(base - np.minimum(bend, BEND_CAP_FRAC * base), 0.0)


def atten_matrix(
    Q: float, N: int = N_SAMPLES, dt: float = DT_S, fref: float = FREF_HZ
) -> np.ndarray:
    if not np.isfinite(Q) or Q > 1e8:
        return np.eye(N, dtype=np.float64)
    return atten_matrix_bent(eta=1000.0 / float(Q), c2_1e3=0.0, N=N, dt=dt, fref=fref)


def atten_matrix_bent(
    eta: float,
    c2_1e3: float = 0.0,
    N: int = N_SAMPLES,
    dt: float = DT_S,
    fref: float = FREF_HZ,
) -> np.ndarray:
    eta_f = float(eta)
    c2_f = float(c2_1e3)
    if eta_f <= 1e-10 and abs(c2_f) <= 1e-12:
        return np.eye(N, dtype=np.float64)
    M = 2 * N
    f = np.arange(M // 2 + 1, dtype=np.float64) / (M * dt)
    f[0] = 1e-6
    f_col = f[:, None]
    tau = (np.arange(N, dtype=np.float64) * dt)[None, :]
    inv_q = max(eta_f, 0.0) / 1000.0

    base_atten = np.pi * f_col * tau * inv_q
    c2 = c2_f * 1e-3
    bend = (tau / TAU_REF_BEND_S) * c2 * (np.maximum(f_col - BEND_F0_HZ, 0.0) ** 2)
    net_atten = np.maximum(base_atten - np.minimum(bend, BEND_CAP_FRAC * base_atten), 0.0)

    phase = -2.0 * np.pi * f_col * tau * (1.0 - np.log(f_col / fref) * inv_q / np.pi)
    H = np.exp(-np.minimum(net_atten, 80.0) + 1j * phase)
    H[0, :] = H[0, :].real
    H[-1, :] = H[-1, :].real
    return np.fft.irfft(H, n=M, axis=0)[:N, :]


def ricker_wavelet(fp: float = FP_DEFAULT_HZ, dt: float = DT_S, half_len: int = 40) -> np.ndarray:
    tw = np.arange(-half_len, half_len + 1, dtype=np.float64) * dt
    arg = (np.pi * fp * tw) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


def wavelet_matrix(w: np.ndarray, N: int = N_SAMPLES) -> np.ndarray:
    L = len(w)
    half = L // 2
    W = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        i0 = max(0, j - half)
        i1 = min(N, j + L - half)
        k0 = i0 - j + half
        k1 = k0 + (i1 - i0)
        W[i0:i1, j] = w[k0:k1]
    return W


_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def gauss_hermite_normal(n_pts: int = 41) -> tuple[np.ndarray, np.ndarray]:
    cached = _GH_CACHE.get(n_pts)
    if cached is not None:
        return cached
    if n_pts == 1:
        res = (np.array([0.0]), np.array([1.0]))
        _GH_CACHE[n_pts] = res
        return res
    i = np.arange(1, n_pts, dtype=np.float64)
    a = np.sqrt(i / 2.0)
    J = np.diag(a, 1) + np.diag(a, -1)
    eigvals, eigvecs = np.linalg.eigh(J)
    nodes = np.sqrt(2.0) * eigvals
    weights = eigvecs[0, :] ** 2
    weights = weights / np.sum(weights)
    res = (nodes, weights)
    _GH_CACHE[n_pts] = res
    return res


def gain_sigma2(g_db: float) -> float:
    target = 10.0 ** (g_db / 20.0)
    lo, hi = -40.0, 0.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        s = math.exp(mid)
        b = -s + math.sqrt(s * s + s)
        g = (b + s) / (b * b + s)
        if g > target:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


# =============================================================================
# 2. Purely Synthetic Reflectivity & Structural Mismatch Generators (ZERO Volve)
# =============================================================================


def make_reflectivity(
    n_traces: int,
    N: int,
    scen: str,
    rng: np.random.Generator,
    rho_override: float | None = None,
    p_sparse: float = 0.08,
) -> np.ndarray:
    if scen == "stationary":
        r = (rng.random((N, n_traces)) < p_sparse) * rng.standard_normal((N, n_traces))
        rms = np.sqrt(np.mean(r ** 2, axis=0, keepdims=True))
        bad = rms < 1e-12
        if np.any(bad):
            r[N // 2, bad[0]] = math.sqrt(0.08 * N)
        return r

    if scen == "dense_blue_synth":
        r = np.zeros((N, n_traces), dtype=np.float64)
        for k in range(n_traces):
            rho = (
                float(rho_override)
                if rho_override is not None
                else float(rng.uniform(0.15, 0.55))
            )
            g1 = rng.standard_normal(N + 1)
            g2 = (rng.random(N + 1) < 0.15) * (2.5 * rng.standard_normal(N + 1))
            e = 0.55 * g1 + g2
            rk = e[1:] - rho * e[:-1]
            rk -= rk.mean()
            rk *= math.sqrt(0.08) / max(float(rk.std()), 1e-12)
            r[:, k] = rk
        return r

    if scen == "narrow2broad":
        u = np.arange(N, dtype=np.float64)[:, None] / (N - 1)
        a = 1.0 - np.clip((u - 0.2) / 0.4, 0.0, 1.0)
        rw = (rng.random((N, n_traces)) < 0.08) * rng.standard_normal((N, n_traces))
        rc = (rng.random((N, n_traces)) < 0.08) * rng.standard_normal((N, n_traces))
        kk = np.arange(-6, 7, dtype=np.float64)
        g = np.exp(-0.5 * (kk / 2.0) ** 2)
        for k in range(n_traces):
            rc[:, k] = np.convolve(rc[:, k], g, mode="same")
        rc *= math.sqrt(0.08) / max(float(np.sqrt(np.mean(rc ** 2))), 1e-12)
        r = np.sqrt(1.0 - a) * rw + np.sqrt(a) * rc
        r *= math.sqrt(0.08) / max(float(np.sqrt(np.mean(r ** 2))), 1e-12)
        return r

    if scen == "thinbed_tuning":
        r = make_reflectivity(n_traces, N, "dense_blue_synth", rng)
        for k in range(n_traces):
            n_dbl = int(rng.integers(5, 10))
            for _ in range(n_dbl):
                i0 = int(rng.integers(N // 3, N - 10))
                sep = int(rng.integers(2, 5))
                amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.4))
                r[i0, k] += amp
                r[i0 + sep, k] -= 0.92 * amp
            r[:, k] -= r[:, k].mean()
            r[:, k] *= math.sqrt(0.08) / max(float(r[:, k].std()), 1e-12)
        return r

    raise ValueError(f"Unknown reflectivity scenario: {scen}")


def apply_stretch_operator(
    Y: np.ndarray,
    dt: float = DT_S,
    f_onset: float = 30.0,
    f_hi: float = 55.0,
    strength: float = 1.6,
) -> np.ndarray:
    N, M = Y.shape
    nfft = 2 * N
    f = np.fft.rfftfreq(nfft, dt)
    u = np.clip((f - f_onset) / max(f_hi - f_onset, 5.0), 0.0, 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * u))
    t = np.arange(N, dtype=np.float64) * dt
    tau_norm = t / max(t[-1], 1e-6)
    Yf = np.fft.rfft(Y, n=nfft, axis=0)
    knots = np.linspace(0.0, 1.0, 9)
    bank = np.empty((len(knots), N, M), dtype=np.float64)
    for ki, kn in enumerate(knots):
        H = np.exp(-strength * kn * ramp)[:, None]
        bank[ki] = np.fft.irfft(Yf * H, n=nfft, axis=0)[:N, :]
    pos = tau_norm * (len(knots) - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, len(knots) - 2)
    fr = (pos - i0)[:, None]
    idx = np.arange(N)
    return (1.0 - fr) * bank[i0, idx, :] + fr * bank[i0 + 1, idx, :]


def apply_highcut_filter(
    Y: np.ndarray, f_cut_hz: float, dt: float = DT_S, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth high-cut filter simulating Volve processing mute above f_cut_hz."""
    f_nyq = 0.5 / dt
    wn = min(max(float(f_cut_hz) / f_nyq, 0.05), 0.95)
    sos = butter(order, wn, btype="lowpass", output="sos")
    return sosfiltfilt(sos, np.asarray(Y, dtype=np.float64), axis=0)


def add_slow_multiples(
    X_clean: np.ndarray,
    Y_prim: np.ndarray,
    dt: float = DT_S,
    delay_samp: int = 55,
    refl: float = 0.38,
    n_orders: int = 3,
    q_mult: float = 400.0,
) -> np.ndarray:
    N, _ = X_clean.shape
    A_m = atten_matrix(q_mult, N=N, dt=dt, fref=FREF_HZ)
    X_m = A_m @ X_clean
    Y_out = Y_prim.copy()
    for order in range(1, n_orders + 1):
        shift = order * delay_samp
        if shift >= N:
            break
        coef = (-refl) ** order
        Y_out[shift:, :] += coef * X_m[: N - shift, :]
    return Y_out


def add_unseen_band_spike(
    Y: np.ndarray,
    rng: np.random.Generator,
    dt: float = DT_S,
    f_lo: float = 42.0,
    f_hi: float = 54.0,
    amp_ratio: float = 1.8,
) -> np.ndarray:
    N, M = Y.shape
    t = np.arange(N, dtype=np.float64) * dt
    env = 1.0 / (1.0 + np.exp(-(t - 0.55) / 0.07))
    deep_mask = t > 0.55
    deep_rms = float(np.sqrt(np.mean(Y[deep_mask] ** 2)))
    nfft = 2 * N
    f = np.fft.rfftfreq(nfft, dt)
    band = (f >= f_lo) & (f <= f_hi)
    z = rng.standard_normal((N, M))
    Zf = np.fft.rfft(z, n=nfft, axis=0)
    Zf[~band, :] = 0.0
    art = np.fft.irfft(Zf, n=nfft, axis=0)[:N, :] * env[:, None]
    art_rms = max(float(np.sqrt(np.mean(art[deep_mask] ** 2))), 1e-12)
    return Y + (amp_ratio * deep_rms / art_rms) * art


def add_noise_snr(
    Y0: np.ndarray, snr_db: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    sig_n = float(np.sqrt(np.mean(Y0 ** 2))) * (10.0 ** (-snr_db / 20.0))
    return Y0 + sig_n * rng.standard_normal(Y0.shape), sig_n


# =============================================================================
# 3. Robust Helpers, v1 OOB Noise & v2 In-Band Noise (Fix 2)
# =============================================================================


def _trimmed_mean(x: np.ndarray, frac: float = 0.10) -> float:
    xs = np.sort(x.ravel())
    n = len(xs)
    if n == 0:
        return 0.0
    k = int(math.floor(frac * n))
    if n - 2 * k <= 0:
        return float(np.mean(xs))
    return float(np.mean(xs[k : n - k]))


def _smooth_1d(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(k) / k, mode="valid")


def weighted_median_1d(vals: np.ndarray, wts: np.ndarray) -> float:
    v = np.asarray(vals, dtype=np.float64).ravel()
    w = np.maximum(np.asarray(wts, dtype=np.float64).ravel(), 0.0)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return float(np.median(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else 0.0
    v = v[ok]
    w = w[ok]
    ord_i = np.argsort(v)
    vs = v[ord_i]
    ws = w[ord_i]
    cw = np.cumsum(ws) / np.sum(ws)
    idx = int(np.searchsorted(cw, 0.5))
    return float(vs[min(idx, len(vs) - 1)])


def _huber_line_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray, n_iter: int = 8) -> float:
    ww = np.maximum(w.astype(np.float64), 0.0).copy()
    if ww.sum() < 1e-12:
        return 0.0
    a, b = 0.0, 0.0
    for _ in range(n_iter):
        sw = ww.sum()
        if sw < 1e-12:
            break
        xm = np.sum(ww * x) / sw
        ym = np.sum(ww * y) / sw
        dx = x - xm
        den = np.sum(ww * dx * dx)
        if den < 1e-12:
            b = 0.0
            a = ym
            break
        b = np.sum(ww * dx * (y - ym)) / den
        a = ym - b * xm
        res = np.abs(y - (a + b * x))
        pos = res[w > 0]
        mad = float(np.median(pos)) * 1.4826 if len(pos) > 0 else 1.0
        delta = max(1.345 * mad, 0.05)
        h_w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-12))
        ww = np.maximum(w, 0.0) * h_w
    return float(b)


def _weighted_time_slope(
    L_wb: np.ndarray, u_wb: np.ndarray, tau_w: np.ndarray
) -> np.ndarray:
    sw = np.sum(u_wb, axis=-2, keepdims=True)
    tau_b = np.sum(u_wb * tau_w, axis=-2, keepdims=True) / np.maximum(sw, 1e-12)
    L_b = np.sum(u_wb * L_wb, axis=-2, keepdims=True) / np.maximum(sw, 1e-12)
    dtau = tau_w - tau_b
    num = np.sum(u_wb * dtau * (L_wb - L_b), axis=-2)
    den = np.sum(u_wb * dtau * dtau, axis=-2) + 1e-4
    return -0.5 * (num / den)


def estimate_blind_sigma_n_v1(Y: np.ndarray, dt: float = DT_S) -> float:
    """Exact v1 out-of-band [95, 120] Hz noise std (kept ONLY for v1 baseline row)."""
    N = Y.shape[0]
    win = np.hanning(N)[:, None]
    wnorm = float(np.sum(win ** 2))
    nfft = 2 * N
    F = np.fft.rfft(Y * win, n=nfft, axis=0)
    P = np.mean(np.abs(F) ** 2, axis=1) / max(wnorm, 1e-12)
    freqs = np.fft.rfftfreq(nfft, dt)
    oob = (freqs >= 95.0) & (freqs <= 120.0)
    n0 = _trimmed_mean(P[oob], 0.10)
    p_peak = float(np.max(P))
    if n0 < 1e-7 * p_peak and p_peak > 0:
        n0 = 1e-6 * p_peak
    return math.sqrt(max(n0, 0.0))


def estimate_inband_noise_v2(
    freqs: np.ndarray,
    P_w_full: np.ndarray,
    C_w_full: np.ndarray,
    M: int,
) -> tuple[np.ndarray, float, float]:
    """Fix 2: Strictly in-band (f <= 56 Hz) noise power density N0_w (n_win,).

    NEVER reads any frequency bin above INBAND_NOISE_MAX_HZ (56.0 Hz), so zeroing
    [60, 125] Hz via aggressive high-cut filtering produces bit-identical N0_w!
    """
    # Slice strictly inside [0, INBAND_NOISE_MAX_HZ] before any smoothing so edge pad stays in-band!
    ib_slice = freqs <= INBAND_NOISE_MAX_HZ
    f_ib = freqs[ib_slice]
    P_ib = P_w_full[:, ib_slice]
    C_ib = C_w_full[:, ib_slice]
    n_win = P_ib.shape[0]

    P_sm = np.vstack([_smooth_1d(P_ib[i], 5) for i in range(n_win)])
    C_sm = np.vstack([np.maximum(_smooth_1d(C_ib[i], 5), 0.0) for i in range(n_win)])

    pass_m = (f_ib >= 15.0) & (f_ib <= 55.0)
    coh_m = (f_ib >= 15.0) & (f_ib <= 45.0)
    tail_m = (f_ib >= 42.0) & (f_ib <= 54.0)
    p_pk_w = np.maximum(np.max(P_sm[:, (f_ib >= 8.0) & (f_ib <= 55.0)], axis=1), 1e-18)
    p_pk_0 = max(float(np.max(p_pk_w)), 1e-18)

    # 1) Lateral adjacent-trace coherence in [15, 45] Hz (shallow-mid windows)
    if M >= 2:
        p_cb = float(np.mean(P_sm[:2, coh_m]))
        c_cb = float(np.mean(C_sm[:2, coh_m]))
        mean_coh = float(np.clip(c_cb / max(p_cb, 1e-18), 0.0, 1.0))
    else:
        mean_coh = 0.0

    # 2) Coherent in-band residual noise N0_coh_w from [15, 55] Hz cross-power gap
    N0_coh = np.empty(n_win, dtype=np.float64)
    if M >= 2:
        for wi in range(n_win):
            active = pass_m & (P_sm[wi] >= 0.01 * p_pk_w[wi])
            if np.sum(active) < 4:
                active = pass_m
            inc = np.maximum(P_sm[wi, active] - C_sm[wi, active], 0.0)
            # 25th percentile suppresses mild lateral dip residual near the spectral peak
            n_c = float(np.percentile(inc, 25))
            N0_coh[wi] = float(np.clip(n_c, DYN_FLOOR_V2 * p_pk_w[wi], 0.5 * p_pk_w[wi]))
    else:
        N0_coh[:] = DYN_FLOOR_V2 * p_pk_w

    # 3) Incoherent in-band noise floor N0_incoh from unmuted upper passband [42, 54] Hz
    #    Exclude sharp high-cut cliff bins (d log P_0 / df < -0.55 /Hz for f > 46 Hz)
    df = float(f_ib[1] - f_ib[0]) if len(f_ib) > 1 else 1.0
    log_p0 = np.log(np.maximum(P_sm[0], 1e-30))
    dlog_p0 = np.gradient(log_p0, df)
    valid_tail = tail_m & ~((f_ib > 46.0) & (dlog_p0 < -0.55))
    if np.sum(valid_tail) < 3:
        valid_tail = (f_ib >= 38.0) & (f_ib <= 50.0)

    # Per-window lower-quartile power on valid_tail; taking minimum across windows w>=1
    # protects against deep-window narrowband spikes (like T2g) while hitting stationary
    # white noise floor cleanly when signal attenuates with depth!
    cand_w = np.array(
        [float(np.percentile(P_sm[wi, valid_tail], 25)) for wi in range(n_win)],
        dtype=np.float64,
    )
    if n_win >= 3:
        # Take min of w in {1, 2, 3} (or mean of 2 lowest if w=3 isn't spiked)
        s_cand = np.sort(cand_w[1:])
        n_inc_global = float(s_cand[0]) if s_cand[1] > 4.0 * max(s_cand[0], 1e-18) else float(0.7 * s_cand[0] + 0.3 * s_cand[1])
    else:
        n_inc_global = float(np.min(cand_w))
    # Gamma(M, 1/M) 25th-percentile mild downward correction (1/0.85 for 5-pt smoothed M>=1)
    n_inc_global = float(np.clip(n_inc_global / 0.85, DYN_FLOOR_V2 * p_pk_0, 0.25 * p_pk_0))
    N0_incoh = np.full(n_win, n_inc_global, dtype=np.float64)

    # Smooth coherence-adaptive blend (geometric mean in log space prevents jump artifacts)
    w_coh = float(np.clip((mean_coh - 0.15) / 0.25, 0.0, 1.0)) if M >= 2 else 0.0
    N0_w = np.exp(
        w_coh * np.log(np.maximum(N0_coh, 1e-18))
        + (1.0 - w_coh) * np.log(np.maximum(N0_incoh, 1e-18))
    )
    N0_w = np.maximum(N0_w, DYN_FLOOR_V2 * p_pk_w)
    return N0_w, mean_coh, w_coh


def _extract_summary_common(
    Y: np.ndarray,
    dt: float,
    mode: str,
    return_details: bool = True,
) -> dict[str, Any]:
    assert mode in ("v1", "v2")
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    _, M = Y2.shape
    scale = max(float(np.sqrt(np.mean(Y2 ** 2))), 1e-12)
    Yn = Y2 / scale

    hw = np.hanning(WIN_LEN)
    wnorm = float(np.sum(hw ** 2))
    freqs = np.fft.rfftfreq(NFFT_WIN, dt)
    oob_mask = (freqs >= 95.0) & (freqs <= 120.0)
    band_masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BAND_EDGES_HZ]
    sig_mask = (freqs >= 8.0) & (freqs <= (56.0 if mode == "v2" else 75.0))

    n_win = len(WIN_STARTS)
    tau_w = np.array(
        [(s + 0.5 * (WIN_LEN - 1)) * dt for s in WIN_STARTS], dtype=np.float64
    )

    P_w_full = np.empty((n_win, len(freqs)), dtype=np.float64)
    C_w_full = np.empty((n_win, len(freqs)), dtype=np.float64)
    P_wb_tr = np.empty((M, n_win, N_BANDS), dtype=np.float64)
    env_w = np.empty(n_win, dtype=np.float64)

    for wi, st in enumerate(WIN_STARTS):
        seg = Yn[st : st + WIN_LEN, :]
        env_w[wi] = max(float(np.mean(seg ** 2)), 1e-18)
        X = np.fft.rfft(seg * hw[:, None], n=NFFT_WIN, axis=0)
        Pw_tr = (np.abs(X) ** 2) / wnorm
        Pw = np.mean(Pw_tr, axis=1)
        P_w_full[wi] = Pw
        if M >= 2:
            Cw = np.mean(np.real(X[:, :-1] * np.conj(X[:, 1:])), axis=1) / wnorm
        else:
            Cw = np.zeros_like(Pw)
        C_w_full[wi] = Cw
        for bi, bm in enumerate(band_masks):
            P_wb_tr[:, wi, bi] = np.mean(Pw_tr[bm, :], axis=0)

    if mode == "v1":
        N0_w = np.empty(n_win, dtype=np.float64)
        for wi in range(n_win):
            n0 = _trimmed_mean(P_w_full[wi, oob_mask], 0.10)
            p_pk = float(np.max(P_w_full[wi]))
            if n0 < 1e-6 * p_pk and p_pk > 0:
                n0 = 1e-6 * p_pk
            N0_w[wi] = max(n0, 1e-18)
        coh_band = (freqs >= 12.0) & (freqs <= 45.0)
        if M >= 2:
            mean_coh = float(
                np.clip(
                    np.mean(C_w_full[:2, coh_band]) / max(float(np.mean(P_w_full[:2, coh_band])), 1e-18),
                    0.0,
                    1.0,
                )
            )
        else:
            mean_coh = 0.0
        w_coh = 0.0
        sigma_n_blind = estimate_blind_sigma_n_v1(Y2, dt=dt) if return_details else 0.0
    else:
        N0_w, mean_coh, w_coh = estimate_inband_noise_v2(freqs, P_w_full, C_w_full, M)
        # Convert normalized Hann PSD power back to raw amplitude std
        sigma_n_blind = math.sqrt(max(float(np.median(N0_w)), 0.0)) * scale

    P_wb = np.mean(P_wb_tr, axis=0)  # (n_win, N_BANDS)
    N0_col = N0_w[:, None]
    snr_wb = np.maximum(P_wb - N0_col, 0.0) / N0_col
    P_wb_clean = np.maximum(P_wb - 0.85 * N0_col, 0.10 * N0_col)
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

    if M >= 3:
        P_jk = (M * P_wb[None, :, :] - P_wb_tr) / (M - 1.0)
        L_jk = np.log(np.maximum(P_jk - 0.85 * N0_col[None, :, :], 0.10 * N0_col[None, :, :]))
        a_jk = _weighted_time_slope(L_jk, u_wb[None, :, :], tau_w[None, :, None])
        se_jk = np.sqrt(
            ((M - 1.0) / M) * np.sum((a_jk - np.mean(a_jk, axis=0, keepdims=True)) ** 2, axis=0)
        )
        se_alpha_b = np.sqrt(0.5 * (se_jk ** 2) + 0.5 * var_alpha_th)
        se_alpha_b = np.maximum(se_alpha_b, 0.70 * np.sqrt(var_alpha_th))
    else:
        se_alpha_b = np.sqrt(var_alpha_th)

    # Auxiliary physics summaries
    f_sig = freqs[sig_mask]
    fc_w = np.empty(n_win, dtype=np.float64)
    bw_w = np.empty(n_win, dtype=np.float64)
    for wi in range(n_win):
        ps = np.maximum(P_w_full[wi, sig_mask] - 0.85 * N0_w[wi], 0.0)
        tot = float(np.sum(ps))
        if tot <= 1e-18:
            fc_w[wi] = 25.0
            bw_w[wi] = 10.0
        else:
            pnorm = ps / tot
            mu_f = float(np.sum(pnorm * f_sig))
            fc_w[wi] = mu_f
            bw_w[wi] = math.sqrt(max(float(np.sum(pnorm * (f_sig - mu_f) ** 2)), 1.0))

    fc_shallow = fc_w[0]
    bw_shallow = bw_w[0]
    w_env = np.array([1.0, 1.0, 0.9, 0.8], dtype=np.float64)
    fc_shift_rate = -_huber_line_slope(tau_w, fc_w, w_env, n_iter=6)
    bw_shift_rate = -_huber_line_slope(tau_w, bw_w, w_env, n_iter=6)

    inv_var_b = 1.0 / np.maximum(se_alpha_b ** 2, 0.04)
    low_idx = slice(0, 5)   # 10.5 - 30.5 Hz
    high_idx = slice(4, 10)  # 30.5 - 55.5 Hz
    eta_proxy_low = (1000.0 / math.pi) * _huber_line_slope(
        BAND_CENTERS_HZ[low_idx], alpha_b[low_idx], inv_var_b[low_idx]
    )
    eta_proxy_high = (1000.0 / math.pi) * _huber_line_slope(
        BAND_CENTERS_HZ[high_idx], alpha_b[high_idx], inv_var_b[high_idx]
    )

    env_decay = -0.5 * _huber_line_slope(tau_w, np.log(env_w), np.ones(n_win), n_iter=5)

    # Depth curvature in 30-55 Hz (invariant to constant depth gain exp(-a0*t) because a_dp - a_sh cancels a0!)
    hf_idx = slice(4, 10)
    dt_sh = tau_w[1] - tau_w[0]
    dt_dp = tau_w[3] - tau_w[2]
    a_sh_hf = -0.5 * float(np.median((L_wb[1, hf_idx] - L_wb[0, hf_idx]) / dt_sh))
    a_dp_hf = -0.5 * float(np.median((L_wb[3, hf_idx] - L_wb[2, hf_idx]) / dt_dp))
    hf_depth_curv = a_dp_hf - a_sh_hf

    # Robust intercept location alpha_loc for Fix 1 centered neural summaries
    alpha_loc = weighted_median_1d(alpha_b[:10], inv_var_b[:10])
    d_alpha_b = alpha_b - alpha_loc

    s = np.empty(SUMMARY_DIM, dtype=np.float64)
    if mode == "v1":
        s[:N_BANDS] = np.clip(alpha_b, -15.0, 25.0)
        s[11] = np.clip(fc_shallow, 5.0, 80.0)
        s[12] = np.clip(fc_shift_rate, -60.0, 80.0)
        s[13] = np.clip(bw_shallow, 1.0, 40.0)
        s[14] = np.clip(eta_proxy_low, -80.0, 150.0)
        s[15] = np.clip(eta_proxy_high, -80.0, 150.0)
        s[16] = np.clip(env_decay, -10.0, 15.0)
        s[17] = math.log1p(min(float(np.median(snr_wb[1:3, 4:7])), 1e4))
        s[18] = math.log1p(min(float(np.median(snr_wb[2:4, 7:11])), 1e4))
        s[19] = np.clip(hf_depth_curv, -20.0, 20.0)
    else:
        # v2: Fix 1 exact constant-intercept shift-invariance + Fix 2 bounded in-band SNR!
        s[:N_BANDS] = np.clip(d_alpha_b, -15.0, 20.0)
        s[11] = np.clip(fc_shallow, 5.0, 60.0)
        s[12] = np.clip(fc_shift_rate, -60.0, 80.0)
        s[13] = np.clip(bw_shallow, 1.0, 35.0)
        s[14] = np.clip(eta_proxy_low, -80.0, 150.0)
        s[15] = np.clip(eta_proxy_high, -80.0, 150.0)
        s[16] = np.clip(bw_shift_rate, -40.0, 40.0)  # strictly a0-invariant replacement for env_decay!
        s[17] = math.log1p(min(float(np.median(snr_wb[1:3, 3:7])), SNR_CAP_V2))
        s[18] = math.log1p(min(float(np.median(snr_wb[2:4, 6:10])), SNR_CAP_V2))
        s[19] = np.clip(hf_depth_curv, -20.0, 20.0)

    if not return_details:
        return {"s": s}

    return {
        "mode": mode,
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
        "C_w_full": C_w_full,
        "mean_coh": mean_coh,
        "w_coh": w_coh,
        "env_decay": float(env_decay),
        "sigma_n_blind": float(sigma_n_blind),
        "M": M,
    }


def extract_summary_stats_v1(
    Y: np.ndarray, dt: float = DT_S, return_details: bool = True
) -> dict[str, Any]:
    """Exact v1 summary stats (OOB [95, 120] Hz noise floor, uncentered alpha_b)."""
    return _extract_summary_common(Y, dt=dt, mode="v1", return_details=return_details)


def extract_summary_stats_v2(
    Y: np.ndarray, dt: float = DT_S, return_details: bool = True
) -> dict[str, Any]:
    """v2 summary stats: Fix 1 intercept-invariant d_alpha_b + Fix 2 in-band [<=56 Hz] noise."""
    return _extract_summary_common(Y, dt=dt, mode="v2", return_details=return_details)


# =============================================================================
# 4. Fix 3: Posterior Null-Hypothesis Gate & 1 ms Analytic Backends
# =============================================================================


def eta_to_q_logstd(
    eta_hat: float, sigma_eta: float, eta_null_thr: float = 1.0
) -> tuple[float, float]:
    """Legacy v1 mapping (NoGate baseline: activates whenever eta_hat > 1.0)."""
    ef = max(float(eta_hat), 0.0)
    if ef <= eta_null_thr:
        return float("inf"), 0.0
    q_hat = 1000.0 / ef
    sig_lnq = float(np.clip(float(sigma_eta) / max(ef, 2.0), 0.05, 0.65))
    return q_hat, sig_lnq


def apply_null_gate(
    pred: dict[str, Any],
    gate_mode: str = "Hard95",
    eta_min: float = ETA_NULL_MIN_V2,
) -> tuple[float, float, float, bool]:
    """Map frontend posterior summary dict to (Q_use, sigma_lnQ, c2_guard_1e3, active_flag).

    Supported gate_mode values:
      - 'NoGate'   : v1 legacy threshold eta_hat > 1.0
      - 'Hard90'   : P(eta > eta_min | s) >= 0.90, else fallback Q = inf (Uncomp)
      - 'Hard95'   : P(eta > eta_min | s) >= 0.95, else fallback Q = inf (Uncomp) [G3 primary]
      - 'SoftProb' : w_act = P(eta > eta_min | s), eta_use = w_act * eta_hat (mute if <= 0.5)
    """
    eta_hat = max(float(pred["eta_hat"]), 0.0)
    sig_eta = max(float(pred["sigma_eta"]), 0.0)
    c2_hat = float(pred.get("c2_hat", 0.0) or 0.0)
    sig_c2 = float(pred.get("sigma_c2", 0.0) or 0.0)
    c2_guard = max(c2_hat - 0.5 * sig_c2, 0.0)
    p_act = float(pred.get("p_act_1p5", 1.0 if eta_hat > eta_min else 0.0))

    if gate_mode == "NoGate":
        if eta_hat <= 1.0:
            return float("inf"), 0.0, 0.0, False
        qh, slq = eta_to_q_logstd(eta_hat, sig_eta, eta_null_thr=1.0)
        return qh, slq, c2_guard, True

    if gate_mode == "Hard90":
        if p_act < 0.90 or eta_hat <= 0.5:
            return float("inf"), 0.0, 0.0, False
        qh, slq = eta_to_q_logstd(eta_hat, sig_eta, eta_null_thr=0.5)
        return qh, slq, c2_guard, True

    if gate_mode == "Hard95":
        if p_act < 0.95 or eta_hat <= 0.5:
            return float("inf"), 0.0, 0.0, False
        qh, slq = eta_to_q_logstd(eta_hat, sig_eta, eta_null_thr=0.5)
        return qh, slq, c2_guard, True

    if gate_mode == "SoftProb":
        w = float(np.clip(p_act, 0.0, 1.0))
        eta_use = w * eta_hat
        if eta_use <= 0.5:
            return float("inf"), 0.0, 0.0, False
        q_hat = 1000.0 / eta_use
        sig_lnq = float(np.clip((w * sig_eta) / max(eta_use, 2.0), 0.05, 0.65))
        return q_hat, sig_lnq, w * c2_guard, True

    raise ValueError(f"Unknown gate_mode: {gate_mode}")


def _blind_signal_psd(
    Y: np.ndarray, dt: float, sigma_n: float, fp_hint: float | None = None
) -> np.ndarray:
    N = Y.shape[0]
    nfft = 2 * N
    n_sh = max(16, N // 4)
    var_x_est = max(float(np.mean(Y[:n_sh, :] ** 2)) - sigma_n ** 2, 1e-12)
    if fp_hint is not None:
        w = ricker_wavelet(fp_hint, dt)
        Wf = np.abs(np.fft.rfft(w, n=nfft)) ** 2
        Wf = Wf / max(float(np.mean(Wf)), 1e-12)
        return var_x_est * Wf
    seg = Y[: max(64, n_sh), :]
    hw = np.hanning(seg.shape[0])[:, None]
    F = np.fft.rfft(seg * hw, n=nfft, axis=0)
    P = np.mean(np.abs(F) ** 2, axis=1) / max(float(np.sum(hw ** 2)), 1e-12)
    P = np.maximum(P - sigma_n ** 2, 1e-4 * float(np.max(P)))
    k = np.ones(7) / 7.0
    P = np.convolve(np.pad(P, 3, mode="edge"), k, mode="valid")
    P = P / max(float(np.mean(P)), 1e-12)
    return var_x_est * P


def run_uqw(
    Y: np.ndarray,
    Q_m: float,
    sig_Q: float,
    dt: float = DT_S,
    fref: float = FREF_HZ,
    sigma_n: float | None = None,
    c2_guard_1e3: float = 0.0,
    fp_hint: float | None = FP_DEFAULT_HZ,
    n_knots: int = 17,
) -> np.ndarray:
    """Exact 41-pt Gauss-Hermite lognormal UQ-W (alpha=0) with optional positive c2 guardrail."""
    Y2 = np.asarray(Y, dtype=np.float64)
    if not np.isfinite(Q_m) or Q_m > 1e8:
        return Y2.copy()
    N = Y2.shape[0]
    nfft = 2 * N
    f = np.arange(nfft // 2 + 1, dtype=np.float64) / (nfft * dt)
    f[0] = 1e-6
    lf = np.log(f / fref)
    t_max = (N - 1) * dt

    sig_n = extract_summary_stats_v2(Y2, dt)["sigma_n_blind"] if sigma_n is None else float(sigma_n)
    S_sig_f = _blind_signal_psd(Y2, dt, sig_n, fp_hint=fp_hint)
    S_n_val = sig_n ** 2

    if sig_Q <= 1e-9:
        u_vec = np.array([1.0])
        lw_u = np.array([0.0])
    else:
        e_gh, w_gh = gauss_hermite_normal(41)
        u_vec = np.exp(sig_Q * e_gh)
        lw_u = np.log(w_gh)

    s70 = 1e-7
    c2_pos = float(np.clip(c2_guard_1e3, 0.0, 2.0)) * 1e-3
    bend_f = (c2_pos / TAU_REF_BEND_S) * (np.maximum(f - BEND_F0_HZ, 0.0) ** 2)

    knots = np.linspace(0.0, t_max, n_knots)
    tau_k = knots[:, None, None]
    f_k = f[None, :, None]
    k_disp = (2.0 * f * lf)[None, :, None]
    xs = (tau_k / Q_m) * u_vec[None, None, :]
    base_att = np.pi * f_k * xs
    if c2_pos > 0.0:
        bend_att = tau_k * bend_f[None, :, None]
        att = np.maximum(base_att - np.minimum(bend_att, BEND_CAP_FRAC * base_att), 0.0)
    else:
        att = base_att

    l2 = -2.0 * att + lw_u[None, None, :]
    mx = np.max(l2, axis=2, keepdims=True)
    lG2 = mx + np.log(np.sum(np.exp(l2 - mx), axis=2, keepdims=True))
    EG2 = np.exp(lG2[:, :, 0])
    w_amp = np.exp(-att + lw_u[None, None, :] - lG2)
    ang = -k_disp * xs
    A1 = np.sum(w_amp * np.cos(ang), axis=2) + 1j * np.sum(w_amp * np.sin(ang), axis=2)
    C1 = np.exp(-lG2[:, :, 0])
    inv_snr = S_n_val / np.maximum(EG2 * S_sig_f[None, :], 1e-30)
    H = A1 / (1.0 + s70 * C1 + inv_snr)
    H[0, :] = 1.0
    H[:, 0] = H[:, 0].real
    H[:, -1] = H[:, -1].real

    Yf = np.fft.rfft(Y2, n=nfft, axis=0)
    bank = np.fft.irfft(H[:, :, None] * Yf[None, :, :], n=nfft, axis=1)[:, :N, :]
    pos = np.arange(N, dtype=np.float64) * (n_knots - 1) / max(N - 1, 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, n_knots - 2)
    fr = (pos - i0)[:, None]
    row_idx = np.arange(N)
    return (1.0 - fr) * bank[i0, row_idx, :] + fr * bank[i0 + 1, row_idx, :]


def run_uqw_sym20(
    Y: np.ndarray,
    Q_m: float,
    sig_Q: float,
    dt: float = DT_S,
    fref: float = FREF_HZ,
    sigma_n: float | None = None,
    c2_guard_1e3: float = 0.0,
    g_db: float = 20.0,
    fp_hint: float | None = FP_DEFAULT_HZ,
    n_knots: int = 17,
) -> np.ndarray:
    """Exact alpha=0.5 symmetric geometric-mean relative-risk Bayes operator (UQW-Sym20)
    with optional positive c2 bending guardrail (exact parity with MATLAB uq_tab_rel_bent).
    """
    Y2 = np.asarray(Y, dtype=np.float64)
    if not np.isfinite(Q_m) or Q_m > 1e8:
        return Y2.copy()
    N = Y2.shape[0]
    nfft = 2 * N
    f = np.arange(nfft // 2 + 1, dtype=np.float64) / (nfft * dt)
    f[0] = 1e-6
    k_disp = (2.0 * f * np.log(f / fref))[None, :, None]
    t_max = (N - 1) * dt

    sig_n = extract_summary_stats_v2(Y2, dt)["sigma_n_blind"] if sigma_n is None else float(sigma_n)
    S_sig_f = _blind_signal_psd(Y2, dt, sig_n, fp_hint=fp_hint)
    S_n_val = sig_n ** 2
    s_floor = gain_sigma2(g_db)

    if sig_Q <= 1e-9:
        u_vec = np.array([1.0])
        lw_u = np.array([0.0])
        w_u = np.array([1.0])
    else:
        e_gh, w_gh = gauss_hermite_normal(41)
        u_vec = np.exp(sig_Q * e_gh)
        lw_u = np.log(w_gh)
        w_u = w_gh

    c2_pos = float(np.clip(c2_guard_1e3, 0.0, 2.0)) * 1e-3
    bend_f = (c2_pos / TAU_REF_BEND_S) * (np.maximum(f - BEND_F0_HZ, 0.0) ** 2)

    knots = np.linspace(0.0, t_max, n_knots)
    tau_k = knots[:, None, None]
    xs = (tau_k / Q_m) * u_vec[None, None, :]
    f_k = f[None, :, None]
    base_att = np.pi * f_k * xs
    if c2_pos > 0.0:
        bend_att = tau_k * bend_f[None, :, None]
        att = np.maximum(base_att - np.minimum(bend_att, BEND_CAP_FRAC * base_att), 0.0)
    else:
        att = base_att

    ld = -att + lw_u[None, None, :]
    mx = np.max(ld, axis=2, keepdims=True)
    Ld = (mx + np.log(np.sum(np.exp(ld - mx), axis=2, keepdims=True)))[:, :, 0]
    ang = -k_disp * xs
    P_ph = np.sum(w_u[None, None, :] * np.cos(ang), axis=2) + 1j * np.sum(
        w_u[None, None, :] * np.sin(ang), axis=2
    )
    A_sym = P_ph * np.exp(-Ld)
    C_sym = np.exp(-2.0 * Ld)
    l2 = -2.0 * att + lw_u[None, None, :]
    mx2 = np.max(l2, axis=2, keepdims=True)
    EG2 = np.exp((mx2 + np.log(np.sum(np.exp(l2 - mx2), axis=2, keepdims=True)))[:, :, 0])
    inv_snr = S_n_val / np.maximum(EG2 * S_sig_f[None, :], 1e-30)
    reg = s_floor * C_sym + inv_snr
    H = (A_sym + reg * P_ph) / (1.0 + reg)
    H[0, :] = 1.0
    H[:, 0] = H[:, 0].real
    H[:, -1] = H[:, -1].real

    Yf = np.fft.rfft(Y2, n=nfft, axis=0)
    bank = np.fft.irfft(H[:, :, None] * Yf[None, :, :], n=nfft, axis=1)[:, :N, :]
    pos = np.arange(N, dtype=np.float64) * (n_knots - 1) / max(N - 1, 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, n_knots - 2)
    fr = (pos - i0)[:, None]
    row_idx = np.arange(N)
    return (1.0 - fr) * bank[i0, row_idx, :] + fr * bank[i0 + 1, row_idx, :]


_W_CACHE: dict[tuple[float, float, int], np.ndarray] = {}


def run_sc_a_dense(
    Y: np.ndarray,
    Q_m: float,
    dt: float = DT_S,
    fref: float = FREF_HZ,
    fp: float = FP_DEFAULT_HZ,
    a_val: float = A_DENSE_SCA,
    n_iter: int = 180,
) -> np.ndarray:
    Y2 = np.asarray(Y, dtype=np.float64)
    if not np.isfinite(Q_m) or Q_m > 1e8:
        return Y2.copy()
    N = Y2.shape[0]
    wkey = (float(fp), float(dt), int(N))
    W_mat = _W_CACHE.get(wkey)
    if W_mat is None:
        W_mat = wavelet_matrix(ricker_wavelet(fp, dt), N)
        _W_CACHE[wkey] = W_mat
    A_mod = atten_matrix(Q_m, N=N, dt=dt, fref=fref)
    B = A_mod @ W_mat
    col_norms = np.sqrt(np.sum(B ** 2, axis=0))
    med_norm = float(np.median(col_norms[col_norms > 0]))
    BtB = B.T @ B
    v = np.ones(N, dtype=np.float64) / math.sqrt(N)
    for _ in range(18):
        v_new = BtB @ v
        vn = float(np.linalg.norm(v_new))
        if vn < 1e-12:
            return Y2.copy()
        v = v_new / vn
    L_lip = 1.02 * float(v @ (BtB @ v))
    if L_lip < 1e-12:
        return Y2.copy()
    step = 1.0 / L_lip

    y_rms = np.maximum(np.sqrt(np.mean(Y2 ** 2, axis=0, keepdims=True)), 1e-12)
    Yn = Y2 / y_rms
    lam = a_val * med_norm
    thr = lam * step
    BtY = B.T @ Yn

    R = np.zeros_like(Yn)
    Z = np.zeros_like(Yn)
    tk = 1.0
    for _ in range(n_iter):
        U = Z - step * (BtB @ Z - BtY)
        R_new = np.sign(U) * np.maximum(np.abs(U) - thr, 0.0)
        tk_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        Z = R_new + ((tk - 1.0) / tk_new) * (R_new - R)
        R = R_new
        tk = tk_new
    return (W_mat @ R) * y_rms


# =============================================================================
# 5. Zero-Omission Metrics (Iron Rules #1 & #3)
# =============================================================================


def eval_backend_metrics(
    X_true: np.ndarray, X_hat: np.ndarray, dt: float = DT_S, max_lag: int = 5
) -> dict[str, float]:
    N, B = X_true.shape
    t = np.arange(N, dtype=np.float64) * dt
    deep = t > 0.6

    snr_all = 10.0 * math.log10(
        float(np.sum(X_true ** 2)) / max(float(np.sum((X_true - X_hat) ** 2)), 1e-30)
    )
    snr_deep = 10.0 * math.log10(
        float(np.sum(X_true[deep] ** 2))
        / max(float(np.sum((X_true[deep] - X_hat[deep]) ** 2)), 1e-30)
    )

    corr_l0 = np.empty(B, dtype=np.float64)
    corr_best = np.empty(B, dtype=np.float64)
    best_lag_ms = np.empty(B, dtype=np.float64)
    for j in range(B):
        xt = X_true[:, j]
        xh = X_hat[:, j]
        d0 = math.sqrt(max(float(np.dot(xt, xt) * np.dot(xh, xh)), 1e-30))
        corr_l0[j] = float(np.dot(xt, xh)) / d0
        bc, bl = -2.0, 0
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                a, b = xt[lag:], xh[: N - lag]
            else:
                a, b = xt[: N + lag], xh[-lag:]
            dn = math.sqrt(max(float(np.dot(a, a) * np.dot(b, b)), 1e-30))
            c = float(np.dot(a, b)) / dn
            if c > bc:
                bc, bl = c, lag
        corr_best[j] = bc
        best_lag_ms[j] = bl * dt * 1000.0

    nd = int(np.sum(deep))
    fz = np.fft.rfftfreq(nd, dt)
    Ft = np.fft.rfft(X_true[deep], n=nd, axis=0)
    Fh = np.fft.rfft(X_hat[deep], n=nd, axis=0)
    b45 = (fz >= 45.0) & (fz <= 75.0)
    hf_45_75 = float(np.sum(np.abs(Fh[b45]) ** 2)) / max(
        float(np.sum(np.abs(Ft[b45]) ** 2)), 1e-30
    )

    return {
        "snr_all": snr_all,
        "snr_deep": snr_deep,
        "corr_l0": float(np.mean(corr_l0)),
        "corr_best_lag": float(np.mean(corr_best)),
        "best_lag_ms": float(np.mean(best_lag_ms)),
        "hf_45_75": hf_45_75,
    }


def eval_frontend_metrics(
    preds: list[dict[str, Any]],
    eta_true: float,
    c2_true_1e3: float = 0.0,
) -> dict[str, float | None]:
    eta_hat = np.array([p["eta_hat"] for p in preds], dtype=np.float64)
    c2_hat = np.array([p["c2_hat"] for p in preds], dtype=np.float64)
    lo90 = np.array([p["ci90_lo"] for p in preds], dtype=np.float64)
    hi90 = np.array([p["ci90_hi"] for p in preds], dtype=np.float64)
    lo50 = np.array([p["ci50_lo"] for p in preds], dtype=np.float64)
    hi50 = np.array([p["ci50_hi"] for p in preds], dtype=np.float64)
    sig_eta = np.array([p["sigma_eta"] for p in preds], dtype=np.float64)
    p_act = np.array([p.get("p_act_1p5", float(p["eta_hat"] > ETA_NULL_MIN_V2)) for p in preds], dtype=np.float64)
    times_ms = np.array([p["time_ms"] for p in preds], dtype=np.float64)
    nlls = [p.get("nll_eta") for p in preds if p.get("nll_eta") is not None and np.isfinite(p["nll_eta"])]
    mp = [p.get("misspec_prob") for p in preds if p.get("misspec_prob") is not None and np.isfinite(p["misspec_prob"])]
    ssh = [p.get("s_shift_l2") for p in preds if p.get("s_shift_l2") is not None and np.isfinite(p["s_shift_l2"])]

    err = eta_hat - eta_true
    mae_eta = float(np.mean(np.abs(err)))
    rmse_eta = float(np.sqrt(np.mean(err ** 2)))
    bias_eta = float(np.mean(err))

    if eta_true > 0.5:
        q_true = 1000.0 / eta_true
        q_hat = 1000.0 / np.maximum(eta_hat, 0.5)
        med_abs_logq = float(np.median(np.abs(np.log(q_hat / q_true))))
        hit_25 = float(np.mean((q_hat >= 0.75 * q_true) & (q_hat <= 1.25 * q_true)))
    else:
        med_abs_logq = None
        hit_25 = None

    return {
        "n_blocks": len(preds),
        "eta_hat_mean": float(np.mean(eta_hat)),
        "eta_hat_std": float(np.std(eta_hat)),
        "sigma_eta_mean": float(np.mean(sig_eta)),
        "mae_eta": mae_eta,
        "rmse_eta": rmse_eta,
        "bias_eta": bias_eta,
        "med_abs_lnQ": med_abs_logq,
        "hit_25pct": hit_25,
        "c2_hat_mean": float(np.mean(c2_hat)),
        "mae_c2_1e3": float(np.mean(np.abs(c2_hat - c2_true_1e3))),
        "ci90_cov": float(np.mean((eta_true >= lo90) & (eta_true <= hi90))),
        "ci50_cov": float(np.mean((eta_true >= lo50) & (eta_true <= hi50))),
        "ci90_width": float(np.mean(hi90 - lo90)),
        "nll_eta": float(np.mean(nlls)) if nlls else None,
        "fa_q_lt_100": float(np.mean(eta_hat > 10.0)),
        "p_act_mean": float(np.mean(p_act)),
        "act_rate_hard90": float(np.mean(p_act >= 0.90)),
        "act_rate_hard95": float(np.mean(p_act >= 0.95)),
        "act_rate_nogate": float(np.mean(eta_hat > 1.0)),
        "misspec_prob": float(np.mean(mp)) if mp else None,
        "s_shift_l2": float(np.mean(ssh)) if ssh else None,
        "time_ms": float(np.mean(times_ms)),
    }
