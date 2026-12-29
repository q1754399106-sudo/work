"""Classical Unsupervised Q(t,x) Estimation & Physics-Coupled ACI2D Compensation Baselines.

Provides:
1. `estimate_q_specratio_2d`: Unsupervised 2D sliding-window Log-Spectral-Ratio (LSR) estimator
   with lateral smoothing & cumulative t*(t, x) isotonic/monotonic regression -> Q_hat(t, x).
2. `aci_2d_varq_unsupervised`: T-weighted dip-steered 2D classical inversion (`ACI2D`) supporting
   spatially-varying Q(t, x) via lateral blocks, used for:
   - `SpecRatio_LSR + ACI2D` (fully blind classical baseline)
   - `Oracle_TrueQ + ACI2D` (known-Q classical upper bound)
   - Physics-coupled plug-in evaluation (`Neural Q_hat -> ACI2D`) on synthetic, OOD, ZIC, & Volve 10 wells!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import LinearOperator, cg

from physics_jointq import (
    build_attenuation_matrix,
    build_time_weight,
    compute_cumulative_tstar,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
    lowpass_guard_np,
)


def estimate_q_specratio_2d(
    D_obs: np.ndarray,
    dt: float = 0.004,
    q_min: float = 20.0,
    q_max: float = 150.0,
    win_t: int = 48,
    step_t: int = 16,
    win_x: int = 16,
    step_x: int = 8,
    f_band: Tuple[float, float] = (12.0, 58.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Classical unsupervised 2D sliding-window Log-Spectral-Ratio (LSR) estimator for Q(t, x).

    Computes local log-amplitude spectra S(t_c, f, x_c) in overlapping (win_t, win_x) patches,
    estimates relative cumulative absorption t*(t_c, x_c) via frequency-weighted linear regression of
    ln(|S(t_c, f)| / |S(t_ref, f)|) ~ -pi * f * (t*(t_c) - t*(t_ref)), enforces non-negative incremental
    1/Q(t, x) via regularized finite differences + Gaussian smoothing, and maps back to (nt, nx).
    """
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    nfft = 1 << int(math.ceil(math.log2(max(2 * win_t, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    fmask = (freqs >= f_band[0]) & (freqs <= min(f_band[1], 0.85 * freqs[-1]))
    f_use = freqs[fmask]

    t_starts = list(range(0, max(1, nt - win_t + 1), step_t))
    if t_starts[-1] + win_t < nt:
        t_starts.append(max(0, nt - win_t))
    x_starts = list(range(0, max(1, nx - win_x + 1), step_x))
    if x_starts[-1] + win_x < nx:
        x_starts.append(max(0, nx - win_x))

    t_centers = np.array([s + 0.5 * (min(win_t, nt - s) - 1) for s in t_starts], dtype=np.float64)
    x_centers = np.array([s + 0.5 * (min(win_x, nx - s) - 1) for s in x_starts], dtype=np.float64)
    n_tc, n_xc = len(t_centers), len(x_centers)

    # Local mean amplitude spectra (n_tc, nf_use, n_xc)
    log_spec = np.empty((n_tc, len(f_use), n_xc), dtype=np.float64)
    amp_w = np.empty((n_tc, len(f_use), n_xc), dtype=np.float64)
    for it, ts in enumerate(t_starts):
        te = min(ts + win_t, nt)
        w_t = np.hanning(te - ts)[:, None]
        for ix, xs in enumerate(x_starts):
            xe = min(xs + win_x, nx)
            patch = Y[ts:te, xs:xe] * w_t
            sp = np.mean(np.abs(np.fft.rfft(patch, n=nfft, axis=0))[fmask, :], axis=1)
            floor = 1e-4 * max(float(np.max(sp)), 1e-12)
            log_spec[it, :, ix] = np.log(np.maximum(sp, floor))
            amp_w[it, :, ix] = np.maximum(sp, floor) ** 2

    # Reference shallow spectrum (average of top 2 time windows per lateral column, mildly smoothed laterally)
    ref_log = np.mean(log_spec[: min(2, n_tc), :, :], axis=0)  # (nf, n_xc)
    ref_log = gaussian_filter(ref_log, sigma=(0.5, 1.5), mode="nearest")
    ref_w = np.mean(amp_w[: min(2, n_tc), :, :], axis=0)

    # Weighted LSR regression at every (t_c, x_c): ln(A(t)/A(t0)) = c - pi * f * delta_t*
    tstar_coarse = np.zeros((n_tc, n_xc), dtype=np.float64)
    t_ref_s = float(np.mean(t_centers[: min(2, n_tc)])) * dt
    for ix in range(n_xc):
        for it in range(n_tc):
            ratio = log_spec[it, :, ix] - ref_log[:, ix]
            w = np.sqrt(np.maximum(amp_w[it, :, ix] * ref_w[:, ix], 1e-24))
            w = w / max(float(np.sum(w)), 1e-24)
            f_bar = float(np.sum(w * f_use))
            r_bar = float(np.sum(w * ratio))
            df = f_use - f_bar
            dr = ratio - r_bar
            den = float(np.sum(w * df * df))
            slope = float(np.sum(w * df * dr) / max(den, 1e-12))
            # slope = -pi * (t*(t_c) - t*(t_ref))
            dtstar = -slope / np.pi
            tstar_coarse[it, ix] = max(0.0, dtstar)

    # Smooth coarse t* and compute regularized local 1/Q = d(t*)/dt
    tstar_sm = gaussian_filter(tstar_coarse, sigma=(1.2, 1.2), mode="nearest")
    t_sec = t_centers * dt
    inv_q_coarse = np.empty_like(tstar_sm)
    for ix in range(n_xc):
        # Local slope via gradient + blend with global secant slope (tstar / (t - t_ref)) for stability
        g_loc = np.gradient(tstar_sm[:, ix], np.maximum(t_sec, 1e-6))
        dt_span = np.maximum(t_sec - t_ref_s, 0.15)
        g_sec = tstar_sm[:, ix] / dt_span
        # Top windows use secant from lower half so shallow Q isn't collapsed to 0
        g_mix = 0.55 * g_loc + 0.45 * np.median(g_sec[max(1, n_tc // 3) :])
        inv_q_coarse[:, ix] = np.clip(g_mix, 1.0 / q_max, 1.0 / q_min)

    inv_q_coarse = gaussian_filter(inv_q_coarse, sigma=(1.0, 1.2), mode="nearest")

    # Bilinear interpolate from (n_tc, n_xc) to full (nt, nx)
    inv_q_t = np.empty((nt, n_xc), dtype=np.float64)
    t_full = np.arange(nt, dtype=np.float64)
    x_full = np.arange(nx, dtype=np.float64)
    for ix in range(n_xc):
        inv_q_t[:, ix] = np.interp(t_full, t_centers, inv_q_coarse[:, ix])
    inv_q_full = np.empty((nt, nx), dtype=np.float64)
    for it in range(nt):
        inv_q_full[it, :] = np.interp(x_full, x_centers, inv_q_t[it, :])

    inv_q_full = np.clip(inv_q_full, 1.0 / q_max, 1.0 / q_min)
    beta_hat = (100.0 * inv_q_full).astype(np.float64)
    tstar_hat = compute_cumulative_tstar(inv_q_full, dt=dt)
    return beta_hat, tstar_hat


# ============================================================================
# Classical T-Weighted Dip-Steered 2D ACI Solver (Supports Spatially Varying Q)
# ============================================================================

def _aci_1d_tw_morozov_mu(d_obs: np.ndarray, L_Q: np.ndarray, Tw: np.ndarray) -> float:
    Y = np.asarray(d_obs, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    nt, nx = Y.shape
    sigma_est = estimate_noise_sigma(Y)
    WL = Tw[:, None] * L_Q
    eigvals, V = np.linalg.eigh(WL.T @ WL)
    eigvals = np.maximum(eigvals, 0.0)
    WY = Tw[:, None] * Y
    rhs = V.T @ (WL.T @ WY)
    tw_pow = float(np.sum(Tw ** 2))
    target_res = max((sigma_est ** 2) * tw_pow * nx * 0.98, 1e-14)

    if sigma_est < 1e-6 * max(float(np.std(Y)), 1e-12):
        return 1e-5
    best_mu, best_gap = 1e-2, float("inf")
    for mu in np.logspace(-4.5, 1.5, 45):
        X = V @ (rhs / (eigvals[:, None] + mu))
        res = float(np.sum((WL @ X - WY) ** 2))
        gap = abs(math.log(max(res, 1e-30)) - math.log(target_res))
        if gap < best_gap:
            best_gap, best_mu = gap, float(mu)
    return float(best_mu)


def aci_2d_varq_unsupervised(
    D_obs: np.ndarray,
    Q_field: np.ndarray,
    dt: float = 0.004,
    f_ref: Optional[float] = None,
    t_offset: float = 0.0,
    n_blocks: int = 8,
    f_max_guard_hz: Optional[float] = None,
    maxiter: int = 55,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """T-weighted 2D dip-steered classical inversion (ACI2D) given any 2D Q(t, x) field (estimated or oracle)."""
    Y = np.asarray(D_obs, dtype=np.float64)
    Q = np.clip(np.asarray(Q_field, dtype=np.float64), 16.0, 250.0)
    nt, nx = Y.shape
    if Q.ndim == 1:
        Q = np.repeat(Q[:, None], nx, axis=1)

    q_hm = float(1.0 / np.mean(1.0 / Q))
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=q_hm, f_dom=28.0, max_gain=4.0)
    slope, coherency = estimate_structure_tensor_dip(Y)

    # Check if Q is laterally constant to avoid building redundant blocks
    lat_std = float(np.mean(np.std(1.0 / Q, axis=1)))
    if lat_std < 1e-7 or n_blocks <= 1:
        q_prof = np.mean(Q, axis=1)
        L_single = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_prof, f_ref=f_ref, t_offset=t_offset)
        L_blocks = None
        mu_1d = _aci_1d_tw_morozov_mu(Y, L_single, Tw=Tw)
    else:
        nb = min(int(n_blocks), nx)
        edges = np.linspace(0, nx, nb + 1, dtype=int)
        L_blocks = []
        for b in range(nb):
            j0, j1 = int(edges[b]), int(edges[b + 1])
            q_prof = np.mean(Q[:, j0:j1], axis=1)
            Lb = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_prof, f_ref=f_ref, t_offset=t_offset)
            L_blocks.append((j0, j1, Lb))
        L_single = None
        mid = L_blocks[len(L_blocks) // 2]
        mu_1d = _aci_1d_tw_morozov_mu(Y[:, mid[0] : mid[1]], mid[2], Tw=Tw)

    # Clamp mu_1d slightly above tiny floor to prevent catastrophic colored-noise explosion
    mu_1d = max(mu_1d, 1e-4)
    mu_t = 0.5 * mu_1d
    mu_dip = 1.5 * mu_1d

    WY = Tw[:, None] * Y
    if L_blocks is None:
        assert L_single is not None
        WL = Tw[:, None] * L_single
        G_single = WL.T @ WL
        rhs = (WL.T @ WY).ravel()
        G_blocks = None
    else:
        G_single = None
        G_blocks = []
        rhs_2d = np.empty_like(Y)
        for j0, j1, Lb in L_blocks:
            WLb = Tw[:, None] * Lb
            G_blocks.append((j0, j1, WLb.T @ WLb))
            rhs_2d[:, j0:j1] = WLb.T @ WY[:, j0:j1]
        rhs = rhs_2d.ravel()

    p = np.asarray(slope, dtype=np.float64)[:, :-1]
    w2 = (np.asarray(coherency, dtype=np.float64)[:, :-1]) ** 2
    t_base = np.arange(nt, dtype=np.float64)[:, None]
    t_shifted = np.clip(t_base + p, 0.0, nt - 1.000001)
    idx0 = np.floor(t_shifted).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, nt - 1)
    alpha = t_shifted - idx0
    col_idx = np.arange(nx - 1, dtype=np.int64)[None, :]

    def matvec(v: np.ndarray) -> np.ndarray:
        X = v.reshape(nt, nx)
        if G_single is not None:
            out = G_single @ X + float(mu_t) * X
        else:
            out = float(mu_t) * X
            assert G_blocks is not None
            for j0, j1, Gb in G_blocks:
                out[:, j0:j1] += Gb @ X[:, j0:j1]
        if mu_dip > 0.0 and nx > 1:
            x_next = (1.0 - alpha) * X[idx0, col_idx + 1] + alpha * X[idx1, col_idx + 1]
            wdiff = float(mu_dip) * w2 * (x_next - X[:, :-1])
            out[:, :-1] -= wdiff
            np.add.at(out, (idx0, col_idx + 1), (1.0 - alpha) * wdiff)
            np.add.at(out, (idx1, col_idx + 1), alpha * wdiff)
        return out.ravel()

    A_op = LinearOperator((nt * nx, nt * nx), matvec=matvec, dtype=np.float64)
    sol, info = cg(A_op, rhs, rtol=1e-4, maxiter=maxiter)
    if info != 0 or not np.isfinite(sol).all():
        raise RuntimeError(f"ACI2D failed to converge (cg info={info}, maxiter={maxiter})")
    pred = sol.reshape(nt, nx)
    if f_max_guard_hz is not None:
        pred = lowpass_guard_np(pred, dt=dt, f_max_hz=float(f_max_guard_hz))
    return pred, {"mu_1d": float(mu_1d), "mu_t": float(mu_t), "mu_dip": float(mu_dip), "q_hm": q_hm}
