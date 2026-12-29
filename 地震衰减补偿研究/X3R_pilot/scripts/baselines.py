"""Classical 1D and 2D baselines with FULL T-weight parity and spatially varying Q support.

Includes:
- ACS (Wang 2006 stabilized inverse Q)
- ACI_1D_Tw_Unsup / ACI_1D_Tw_Oracle
- ACI_2D_Dip_Tw_Unsup / ACI_2D_Dip_Tw_Oracle (constant L_Q AND spatially varying L_blocks!)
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
    nt, _ = Y.shape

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
    """Zero-label fair 1D T-weighted ACI via weighted Morozov discrepancy principle."""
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


def aci_2d_dip_tw_solve(
    D_obs: np.ndarray,
    L_Q: Optional[np.ndarray],
    Tw: Optional[np.ndarray],
    slope: np.ndarray,
    coherency: np.ndarray,
    mu_t: float,
    mu_dip: float,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    maxiter: int = 75,
) -> np.ndarray:
    """Exact CG solver for T-weighted 2D dip-steered classical inversion (ConstQ & VarQ L_blocks)."""
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    WY = Y if Tw is None else (Tw[:, None] * Y)

    if L_blocks is None:
        assert L_Q is not None
        WL = L_Q if Tw is None else (Tw[:, None] * L_Q)
        G_single = WL.T @ WL
        rhs = (WL.T @ WY).ravel()
        G_blocks = None
    else:
        G_single = None
        G_blocks = []
        rhs_2d = np.empty_like(Y)
        for j0, j1, Lb in L_blocks:
            WLb = Lb if Tw is None else (Tw[:, None] * Lb)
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
    sol, _ = cg(A_op, rhs, rtol=1e-4, maxiter=maxiter)
    return sol.reshape(nt, nx)


def aci_2d_dip_tw_unsupervised(
    D_obs: np.ndarray,
    L_Q: Optional[np.ndarray],
    Tw: Optional[np.ndarray],
    slope: np.ndarray,
    coherency: np.ndarray,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Zero-label fair T-weighted 2D dip-steered ACI calibrated from 1D Morozov mu (ConstQ & VarQ)."""
    if L_blocks is None:
        assert L_Q is not None
        _, mu_1d = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    else:
        mid = L_blocks[len(L_blocks) // 2]
        _, mu_1d = aci_1d_tw_unsupervised(D_obs[:, mid[0] : mid[1]], mid[2], Tw=Tw)
    mu_t = 0.5 * mu_1d
    mu_dip = 1.5 * mu_1d
    pred = aci_2d_dip_tw_solve(
        D_obs, L_Q, Tw, slope, coherency, mu_t=mu_t, mu_dip=mu_dip, L_blocks=L_blocks, maxiter=70
    )
    return pred, {"mu_t": float(mu_t), "mu_dip": float(mu_dip), "mu_1d_morozov": float(mu_1d)}


def aci_2d_dip_tw_oracle(
    D_obs: np.ndarray,
    D_truth: np.ndarray,
    L_Q: Optional[np.ndarray],
    Tw: Optional[np.ndarray],
    slope: np.ndarray,
    coherency: np.ndarray,
    eval_mask: Optional[np.ndarray] = None,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Explicit [Oracle] upper bound for T-weighted 2D dip-steered classical inversion."""
    if L_blocks is None:
        assert L_Q is not None
        _, mu_1d = aci_1d_tw_oracle(D_obs, D_truth, L_Q, Tw=Tw, eval_mask=eval_mask)
    else:
        mid = L_blocks[len(L_blocks) // 2]
        _, mu_1d = aci_1d_tw_oracle(D_obs[:, mid[0] : mid[1]], D_truth[:, mid[0] : mid[1]], mid[2], Tw=Tw)

    best_mse, best_pred, best_cfg = float("inf"), D_obs.copy(), {"mu_t": mu_1d, "mu_dip": 0.0}
    for s_t in (0.15, 0.4, 0.8):
        for s_d in (0.3, 1.0, 2.5, 5.0):
            mt = max(mu_1d * s_t, 1e-6)
            md = max(mu_1d * s_d, 1e-6)
            cand = aci_2d_dip_tw_solve(
                D_obs, L_Q, Tw, slope, coherency, mu_t=mt, mu_dip=md, L_blocks=L_blocks, maxiter=55
            )
            diff = cand - D_truth if eval_mask is None else (cand[:, eval_mask] - D_truth[:, eval_mask])
            mse = float(np.mean(diff ** 2))
            if mse < best_mse:
                best_mse, best_pred, best_cfg = mse, cand, {"mu_t": float(mt), "mu_dip": float(md)}
    return best_pred, best_cfg
