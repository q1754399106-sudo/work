"""v2 Classical 1D and 2D baselines with FULL T-weight parity and zero strawman bias.

Every classical inversion baseline receives the EXACT SAME shallow-deep balance vector T(tau)
as the neural PCDL models, plus fair zero-label Morozov discrepancy calibration,
stratified 2-zone validation (gentle + fault), and explicit [Oracle] ceilings.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.fft import dct, idct
from scipy.sparse.linalg import LinearOperator, cg

from physics_ops import estimate_noise_sigma


def acs_inverse_q(
    d_obs: np.ndarray,
    dt: float,
    q_profile: Union[float, np.ndarray],
    sigma2: float = 0.02,
    f_ref: Optional[float] = None,
    t_offset: float = 0.0,
    nfft: Optional[int] = None,
) -> np.ndarray:
    """Wang (2006) stabilized inverse Q filtering (ACS) supporting arbitrary f_ref and layered Q."""
    was_1d = d_obs.ndim == 1
    Y = d_obs[:, None].astype(np.float64) if was_1d else np.asarray(d_obs, dtype=np.float64)
    nt, nx = Y.shape

    if f_ref is None:
        f_ref = 1.0 / (2.0 * dt)
    if nfft is None:
        nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))

    freqs = np.fft.rfftfreq(nfft, d=dt)
    nf = freqs.shape[0]
    omega = 2.0 * np.pi * freqs
    ratio = np.maximum(freqs / float(f_ref), 1e-12)

    q_arr = np.full(nt, float(q_profile), dtype=np.float64) if np.ndim(q_profile) == 0 else np.asarray(q_profile, dtype=np.float64).ravel()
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

    beta = np.exp(amp_exp)
    gain = (beta + sigma2) / (beta * beta + sigma2)
    H_inv = gain * np.exp(-1j * disp_shift)

    D_spec = np.fft.rfft(Y, n=nfft, axis=0)
    weights = np.full(nf, 2.0 / nfft, dtype=np.float64)
    weights[0] = 1.0 / nfft
    if nfft % 2 == 0:
        weights[-1] = 1.0 / nfft
    k_idx = np.arange(nf, dtype=np.float64)
    m_idx = np.arange(nt, dtype=np.float64)
    phase_m = np.exp(1j * (2.0 * np.pi / nfft) * np.outer(m_idx, k_idx))
    out = np.real(((H_inv * phase_m) * weights[None, :]) @ D_spec)
    return out[:, 0] if was_1d else out


def _weighted_eigh(L_Q: np.ndarray, Tw: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    WL = L_Q if Tw is None else (Tw[:, None] * L_Q)
    eigvals, V = np.linalg.eigh(WL.T @ WL)
    return np.maximum(eigvals, 0.0), V, WL


def aci_1d_tw_solve(
    d_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
    mu: float,
    eig_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Exact 1D time-weighted ACI: min_d ||Tw * (L_Q d - y)||_2^2 + mu ||d||_2^2."""
    was_1d = d_obs.ndim == 1
    Y = d_obs[:, None].astype(np.float64) if was_1d else np.asarray(d_obs, dtype=np.float64)
    eigvals, V, WL = _weighted_eigh(L_Q, Tw) if eig_cache is None else eig_cache
    WY = Y if Tw is None else (Tw[:, None] * Y)
    rhs = V.T @ (WL.T @ WY)
    X = V @ (rhs / np.maximum(eigvals[:, None] + float(mu), 1e-15))
    return X[:, 0] if was_1d else X


def aci_1d_tw_unsupervised(
    d_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
) -> Tuple[np.ndarray, float]:
    """Zero-label fair 1D T-weighted ACI via weighted Morozov discrepancy principle:
    chooses mu so ||Tw * (L_Q x(mu) - y)||_F^2 ≈ sigma_est^2 * sum(Tw^2) * nx.
    """
    was_1d = d_obs.ndim == 1
    Y = d_obs[:, None].astype(np.float64) if was_1d else np.asarray(d_obs, dtype=np.float64)
    nt, nx = Y.shape
    sigma_est = estimate_noise_sigma(Y)
    eigvals, V, WL = _weighted_eigh(L_Q, Tw)
    WY = Y if Tw is None else (Tw[:, None] * Y)
    tw_pow = float(nt) if Tw is None else float(np.sum(Tw ** 2))
    target_res = max((sigma_est ** 2) * tw_pow * nx * 0.98, 1e-14)
    rhs = V.T @ (WL.T @ WY)

    if sigma_est < 1e-6 * max(float(np.std(Y)), 1e-12):
        best_mu = 1e-6
    else:
        best_mu, best_gap = 1e-2, float("inf")
        for mu in np.logspace(-5, 1.5, 65):
            X = V @ (rhs / (eigvals[:, None] + mu))
            res = float(np.sum((WL @ X - WY) ** 2))
            gap = abs(math.log(max(res, 1e-30)) - math.log(target_res))
            if gap < best_gap:
                best_gap, best_mu = gap, float(mu)
    X_best = V @ (rhs / (eigvals[:, None] + best_mu))
    return (X_best[:, 0] if was_1d else X_best), best_mu


def aci_1d_tw_oracle(
    d_obs: np.ndarray,
    d_truth: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
    eval_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Explicit [Oracle] upper bound for 1D T-weighted ACI."""
    was_1d = d_obs.ndim == 1
    Y = d_obs[:, None].astype(np.float64) if was_1d else np.asarray(d_obs, dtype=np.float64)
    T_ref = d_truth[:, None].astype(np.float64) if was_1d else np.asarray(d_truth, dtype=np.float64)
    eigvals, V, WL = _weighted_eigh(L_Q, Tw)
    WY = Y if Tw is None else (Tw[:, None] * Y)
    rhs = V.T @ (WL.T @ WY)

    best_mu, best_mse, best_x = 1e-2, float("inf"), Y
    for mu in np.logspace(-6, 1.5, 55):
        cand = V @ (rhs / (eigvals[:, None] + mu))
        diff = cand - T_ref if eval_mask is None else (cand[:, eval_mask] - T_ref[:, eval_mask])
        mse = float(np.mean(diff ** 2))
        if mse < best_mse:
            best_mse, best_mu, best_x = mse, float(mu), cand
    return (best_x[:, 0] if was_1d else best_x), best_mu


def aci_2d_tw_exact_solve(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
    mu_t: float,
    mu_x: float,
    eig_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Exact closed-form DCT-II solver for T-weighted 2D laterally-regularized ACI:
        min_D ||Tw * (L_Q D - D_obs)||_F^2 + mu_t ||D||_F^2 + mu_x ||D Dx^T||_F^2
    """
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    eigvals, V, WL = _weighted_eigh(L_Q, Tw) if eig_cache is None else eig_cache
    WY = Y if Tw is None else (Tw[:, None] * Y)

    k = np.arange(nx, dtype=np.float64)
    lam_x = 2.0 * (1.0 - np.cos(np.pi * k / nx))
    rhs_dct = dct(V.T @ (WL.T @ WY), type=2, norm="ortho", axis=1)
    denom = eigvals[:, None] + float(mu_t) + float(mu_x) * lam_x[None, :]
    return V @ idct(rhs_dct / np.maximum(denom, 1e-15), type=2, norm="ortho", axis=1)


def aci_2d_tw_unsupervised(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Zero-label fair T-weighted 2D ACI using Morozov discrepancy with modest lateral coupling.

    Splits the total discrepancy budget between temporal Tikhonov mu_t and mild lateral smoothness
    mu_x = 0.5 * mu_t (balanced so dipping structures are not over-smeared while noise is reduced).
    """
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    sigma_est = estimate_noise_sigma(Y)
    eigvals, V, WL = _weighted_eigh(L_Q, Tw)
    WY = Y if Tw is None else (Tw[:, None] * Y)
    tw_pow = float(nt) if Tw is None else float(np.sum(Tw ** 2))
    target_res = max((sigma_est ** 2) * tw_pow * nx * 0.98, 1e-14)

    k = np.arange(nx, dtype=np.float64)
    lam_x = 2.0 * (1.0 - np.cos(np.pi * k / nx))
    rhs_dct = dct(V.T @ (WL.T @ WY), type=2, norm="ortho", axis=1)

    best_mt, best_gap = 1e-2, float("inf")
    for mt in np.logspace(-4.5, 1.0, 45):
        mx = 0.5 * mt
        denom = eigvals[:, None] + mt + mx * lam_x[None, :]
        X = V @ idct(rhs_dct / np.maximum(denom, 1e-15), type=2, norm="ortho", axis=1)
        res = float(np.sum((WL @ X - WY) ** 2))
        gap = abs(math.log(max(res, 1e-30)) - math.log(target_res))
        if gap < best_gap:
            best_gap, best_mt = gap, float(mt)
    mx_b = 0.5 * best_mt
    X_best = aci_2d_tw_exact_solve(Y, L_Q, Tw, best_mt, mx_b, eig_cache=(eigvals, V, WL))
    return X_best, {"mu_t": best_mt, "mu_x": mx_b}


def aci_2d_dip_tw_solve(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
    slope: np.ndarray,
    coherency: np.ndarray,
    mu_t: float,
    mu_dip: float,
    maxiter: int = 75,
) -> np.ndarray:
    """Exact CG solver for T-weighted 2D dip-steered classical inversion:
        min_D ||Tw * (L_Q D - D_obs)||_F^2 + mu_t ||D||_F^2 + mu_dip ||c * R_dip(D)||_F^2
    """
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    WL = L_Q if Tw is None else (Tw[:, None] * L_Q)
    WY = Y if Tw is None else (Tw[:, None] * Y)
    G = WL.T @ WL
    rhs = (WL.T @ WY).ravel()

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
        out = G @ X + float(mu_t) * X
        if mu_dip > 0.0 and nx > 1:
            x_next = (1.0 - alpha) * X[idx0, col_idx + 1] + alpha * X[idx1, col_idx + 1]
            wdiff = float(mu_dip) * w2 * (x_next - X[:, :-1])
            out[:, :-1] -= wdiff
            np.add.at(out, (idx0, col_idx + 1), (1.0 - alpha) * wdiff)
            np.add.at(out, (idx1, col_idx + 1), alpha * wdiff)
        return out.ravel()

    op = LinearOperator((nt * nx, nt * nx), matvec=matvec, dtype=np.float64)
    x0 = aci_1d_tw_solve(Y, L_Q, Tw, mu=max(mu_t, 1e-4)).ravel()
    sol, _ = cg(op, rhs, x0=x0, rtol=1e-5, maxiter=maxiter)
    return sol.reshape(nt, nx)


def aci_2d_dip_tw_unsupervised(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
    slope: np.ndarray,
    coherency: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Zero-label fair T-weighted 2D dip-steered ACI calibrated via Morozov discrepancy.

    Uses mu_1d from 1D Morozov as scale anchor and searches ratio of dip regularization so
    total weighted residual stays aligned with noise floor.
    """
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    sigma_est = estimate_noise_sigma(Y)
    _, mu_1d = aci_1d_tw_unsupervised(Y, L_Q, Tw)
    WL = L_Q if Tw is None else (Tw[:, None] * L_Q)
    WY = Y if Tw is None else (Tw[:, None] * Y)
    tw_pow = float(nt) if Tw is None else float(np.sum(Tw ** 2))
    target_res = max((sigma_est ** 2) * tw_pow * nx * 0.98, 1e-14)

    # Search scaled (mu_t, mu_dip) along Morozov contour (balanced 50% Tikhonov + dip smoothing)
    best_x, best_cfg, best_gap = Y, {"mu_t": mu_1d, "mu_dip": 0.0}, float("inf")
    for scale in (0.25, 0.5, 0.8, 1.2, 1.8):
        mt = 0.5 * mu_1d * scale
        md = 1.5 * mu_1d * scale
        cand = aci_2d_dip_tw_solve(Y, L_Q, Tw, slope, coherency, mu_t=mt, mu_dip=md, maxiter=55)
        res = float(np.sum((WL @ cand - WY) ** 2))
        gap = abs(math.log(max(res, 1e-30)) - math.log(target_res))
        if gap < best_gap:
            best_gap, best_x, best_cfg = gap, cand, {"mu_t": float(mt), "mu_dip": float(md)}
    return best_x, best_cfg


def aci_2d_dip_tw_search(
    D_obs: np.ndarray,
    D_truth: np.ndarray,
    L_Q: np.ndarray,
    Tw: Optional[np.ndarray],
    slope: np.ndarray,
    coherency: np.ndarray,
    eval_indices: Union[List[int], np.ndarray],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Joint grid search over (mu_t, mu_dip) on either 2-zone StratVal traces or Oracle blind mask."""
    _, mu_1d = aci_1d_tw_unsupervised(D_obs, L_Q, Tw)
    mt_grid = sorted({mu_1d * f for f in (0.1, 0.3, 0.7, 1.5, 3.0)})
    md_grid = [0.0, mu_1d * 0.3, mu_1d * 1.0, mu_1d * 3.0, mu_1d * 8.0]

    best_mse, best_cfg, best_x = float("inf"), {}, D_obs
    for mt in mt_grid:
        for md in md_grid:
            cand = aci_2d_dip_tw_solve(D_obs, L_Q, Tw, slope, coherency, mu_t=mt, mu_dip=md, maxiter=55)
            mse = float(np.mean((cand[:, eval_indices] - D_truth[:, eval_indices]) ** 2))
            if mse < best_mse:
                best_mse, best_cfg, best_x = mse, {"mu_t": float(mt), "mu_dip": float(md)}, cand
    return best_x, best_cfg
