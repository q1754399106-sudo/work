"""Classical 1D and 2D attenuation compensation baselines for fair benchmarking.

Includes:
- ACS: Wang (2006) stabilized inverse Q filtering (stabilization factor).
- ACI: Wang et al. (2014) 1D inversion-based attenuation compensation (Tikhonov).
- ACI_2D: Exact 2D laterally-regularized inversion (DCT-II + eigendecomposition exact solver).
- ACI_2D_Dip: Dip-steered 2D classical inversion (PCG solver using exact same structure-tensor dip).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.fft import dct, idct
from scipy.sparse.linalg import LinearOperator, cg

from physics_ops import build_attenuation_matrix


def acs_inverse_q(
    d_obs: np.ndarray,
    dt: float,
    q_profile: Union[float, np.ndarray],
    sigma2: float = 0.01,
    f_ref: Optional[float] = None,
    t_offset: float = 0.0,
    nfft: Optional[int] = None,
) -> np.ndarray:
    """Wang (2006) stabilized inverse Q filtering (ACS).

    Applies exact unconditionally stable phase compensation combined with
    stabilized amplitude gain:
        Lambda(tau, w) = (beta + sigma^2) / (beta^2 + sigma^2)
    where beta(tau, w) = exp(-int_0^tau [w / (2Q) * (w/w0)^gamma] du).
    Works for both 1D trace (nt,) and 2D section (nt, nx).
    """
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
    ratio = np.maximum(freqs / f_ref, 1e-12)

    if np.ndim(q_profile) == 0:
        q_arr = np.full(nt, float(q_profile), dtype=np.float64)
    else:
        q_arr = np.asarray(q_profile, dtype=np.float64).ravel()

    t_local = np.arange(nt, dtype=np.float64) * dt
    t_abs = t_offset + t_local

    # Cumulative attenuation and dispersion shift matching forward model exactly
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

    beta = np.exp(amp_exp)  # forward attenuation amplitude in (0, 1]
    # Wang (2006) stabilized amplitude gain and inverse phase shift
    gain = (beta + sigma2) / (beta * beta + sigma2)
    # Inverse transfer factor relative to local Fourier basis
    H_inv = gain * np.exp(-1j * disp_shift)  # (nt, nf)

    # Apply via rfft of observed data:
    # d_comp(m) = (1/nfft) * Re( sum_k c_k * D_obs(k) * H_inv(m, k) * exp(+i * 2pi*k*m/nfft) )
    D_spec = np.fft.rfft(Y, n=nfft, axis=0)  # (nf, nx)
    weights = np.full(nf, 2.0 / nfft, dtype=np.float64)
    weights[0] = 1.0 / nfft
    if nfft % 2 == 0:
        weights[-1] = 1.0 / nfft

    k_idx = np.arange(nf, dtype=np.float64)
    m_idx = np.arange(nt, dtype=np.float64)
    phase_m = np.exp(1j * (2.0 * np.pi / nfft) * np.outer(m_idx, k_idx))  # (nt, nf)
    kernel = (H_inv * phase_m) * weights[None, :]  # (nt, nf)
    out = np.real(kernel @ D_spec)  # (nt, nx)

    return out[:, 0] if was_1d else out


def aci_1d_solve(
    d_obs: np.ndarray,
    L_Q: np.ndarray,
    mu: float,
    use_diff_reg: bool = False,
) -> np.ndarray:
    """Wang et al. (2014) 1D inversion-based attenuation compensation (ACI).

    Solves: min_d ||L_Q d - d_obs||_2^2 + mu ||R d||_2^2
    where R = I (default Tikhonov) or first-order vertical difference matrix.
    """
    was_1d = d_obs.ndim == 1
    Y = d_obs[:, None].astype(np.float64) if was_1d else np.asarray(d_obs, dtype=np.float64)
    nt = L_Q.shape[0]
    G = L_Q.T @ L_Q
    if use_diff_reg:
        D1 = np.eye(nt, k=1) - np.eye(nt)
        D1[-1, :] = 0.0
        reg_mat = D1.T @ D1
    else:
        reg_mat = np.eye(nt, dtype=np.float64)
    A = G + float(mu) * reg_mat
    rhs = L_Q.T @ Y
    X = np.linalg.solve(A, rhs)
    return X[:, 0] if was_1d else X


def aci_1d_grid_search(
    d_obs: np.ndarray,
    L_Q: np.ndarray,
    d_val_truth: np.ndarray,
    val_idx: Optional[int] = None,
    mu_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Select mu on validation trace (or oracle trace if explicitly requested) using SVD/eigh."""
    if mu_grid is None:
        mu_grid = np.logspace(-7, 0.5, 40)

    was_1d = d_obs.ndim == 1
    Y = d_obs[:, None].astype(np.float64) if was_1d else np.asarray(d_obs, dtype=np.float64)
    G = L_Q.T @ L_Q
    eigvals, V = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 0.0)
    VtLtY = V.T @ (L_Q.T @ Y)  # (nt, nx)

    col = 0 if val_idx is None else val_idx
    y_col = VtLtY[:, col]
    truth_col = np.asarray(d_val_truth, dtype=np.float64).ravel()

    best_mu = float(mu_grid[0])
    best_mse = float("inf")
    for mu in mu_grid:
        x_col = V @ (y_col / (eigvals + mu))
        mse = float(np.mean((x_col - truth_col) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_mu = float(mu)

    X_best = V @ (VtLtY / (eigvals[:, None] + best_mu))
    return (X_best[:, 0] if was_1d else X_best), best_mu


def aci_1d_unsupervised_lcurve_or_noise(
    d_obs: np.ndarray,
    L_Q: np.ndarray,
    noise_std_est: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Zero-label fair 1D ACI using Morozov discrepancy / noise-variance matching.

    Estimates noise level from high-frequency / temporal-difference MAD if not supplied,
    then chooses mu such that ||L_Q x(mu) - y||_2^2 ≈ target_noise_energy (Morozov principle).
    """
    was_1d = d_obs.ndim == 1
    Y = d_obs[:, None].astype(np.float64) if was_1d else np.asarray(d_obs, dtype=np.float64)
    nt, nx = Y.shape

    if noise_std_est is None:
        # Robust noise sigma estimate from second temporal difference (kills smooth signal)
        d2 = Y[2:, :] - 2.0 * Y[1:-1, :] + Y[:-2, :]
        # Var(d2) = 6 * sigma^2 for white noise
        sigma_est = float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))
    else:
        sigma_est = float(noise_std_est)

    # Discrepancy principle target residual power (slightly conservative factor 0.98)
    target_res = max((sigma_est ** 2) * nt * nx * 0.98, 1e-12)

    G = L_Q.T @ L_Q
    eigvals, V = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 0.0)
    VtLtY = V.T @ (L_Q.T @ Y)

    # Precompute ||L_Q x(mu) - y||^2 efficiently across grid
    mu_grid = np.logspace(-6, 0.5, 60)
    best_mu = float(mu_grid[-1])
    best_gap = float("inf")
    # Also fallback to sigma^2 / var(Y) if noise_est is tiny (near noiseless)
    if sigma_est < 1e-6 * float(np.std(Y)):
        best_mu = 1e-6
    else:
        for mu in mu_grid:
            X = V @ (VtLtY / (eigvals[:, None] + mu))
            res = float(np.sum((L_Q @ X - Y) ** 2))
            gap = abs(math.log(max(res, 1e-30)) - math.log(target_res))
            if gap < best_gap:
                best_gap = gap
                best_mu = float(mu)

    X_best = V @ (VtLtY / (eigvals[:, None] + best_mu))
    return (X_best[:, 0] if was_1d else X_best), best_mu


def aci_2d_exact_solve(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    mu_t: float,
    mu_x: float,
    eig_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Exact closed-form solver for 2D laterally-regularized ACI:
        min_D ||L_Q D - D_obs||_F^2 + mu_t ||D||_F^2 + mu_x ||D Dx^T||_F^2
    where Dx is the 1D Neumann lateral difference operator diagonalized exactly by DCT-II.
    """
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape

    if eig_cache is None:
        eigvals, V = np.linalg.eigh(L_Q.T @ L_Q)
        eigvals = np.maximum(eigvals, 0.0)
    else:
        eigvals, V = eig_cache

    # Lateral Neumann Laplacian eigenvalues: lambda_k = 2 * (1 - cos(pi * k / nx))
    k = np.arange(nx, dtype=np.float64)
    lam_x = 2.0 * (1.0 - np.cos(np.pi * k / nx))

    # Transform to joint eigenbasis: V^T (L_Q^T Y) U
    rhs = V.T @ (L_Q.T @ Y)
    rhs_dct = dct(rhs, type=2, norm="ortho", axis=1)

    denom = eigvals[:, None] + float(mu_t) + float(mu_x) * lam_x[None, :]
    sol_dct = rhs_dct / np.maximum(denom, 1e-15)

    sol_v = idct(sol_dct, type=2, norm="ortho", axis=1)
    return V @ sol_v


def aci_2d_grid_search(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    d_val_truth: Optional[np.ndarray] = None,
    val_idx: Optional[int] = None,
    mu_t_grid: Optional[np.ndarray] = None,
    mu_x_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Select (mu_t, mu_x) for fair classical 2D ACI using validation trace (or unsupervised Morozov)."""
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    eigvals, V = np.linalg.eigh(L_Q.T @ L_Q)
    eigvals = np.maximum(eigvals, 0.0)

    if mu_t_grid is None:
        mu_t_grid = np.logspace(-5, -0.5, 10)
    if mu_x_grid is None:
        mu_x_grid = np.concatenate([[0.0], np.logspace(-4, 0.5, 10)])

    k = np.arange(nx, dtype=np.float64)
    lam_x = 2.0 * (1.0 - np.cos(np.pi * k / nx))
    rhs_dct = dct(V.T @ (L_Q.T @ Y), type=2, norm="ortho", axis=1)

    if d_val_truth is not None and val_idx is not None:
        truth_col = np.asarray(d_val_truth, dtype=np.float64).ravel()
        best_mse = float("inf")
        best_params = (float(mu_t_grid[0]), float(mu_x_grid[0]))
        for mt in mu_t_grid:
            for mx in mu_x_grid:
                denom = eigvals[:, None] + mt + mx * lam_x[None, :]
                X_hat = V @ idct(rhs_dct / np.maximum(denom, 1e-15), type=2, norm="ortho", axis=1)
                mse = float(np.mean((X_hat[:, val_idx] - truth_col) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_params = (float(mt), float(mx))
        mt_b, mx_b = best_params
    else:
        # Unsupervised noise-matching calibration (zero well labels)
        d2 = Y[2:, :] - 2.0 * Y[1:-1, :] + Y[:-2, :]
        sigma_est = float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))
        sig_var = max(float(np.var(Y)) - sigma_est ** 2, 1e-8)
        mt_b = float(np.clip((sigma_est ** 2) / sig_var, 1e-5, 0.5))
        mx_b = float(np.clip(2.0 * mt_b, 1e-4, 1.0))

    X_best = aci_2d_exact_solve(Y, L_Q, mt_b, mx_b, eig_cache=(eigvals, V))
    return X_best, {"mu_t": mt_b, "mu_x": mx_b}


def aci_2d_dip_solve(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    slope: np.ndarray,
    coherency: np.ndarray,
    mu_t: float,
    mu_dip: float,
    maxiter: int = 80,
) -> np.ndarray:
    """Classical 2D dip-steered attenuation inversion solved via Conjugate Gradients:
        min_D ||L_Q D - D_obs||_F^2 + mu_t ||D||_F^2 + mu_dip ||W * R_dip(D)||_F^2
    Uses linear fractional shift along observed slope p(t, x) weighted by c(t, x).
    """
    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    p = np.asarray(slope, dtype=np.float64)[:, :-1]
    w2 = (np.asarray(coherency, dtype=np.float64)[:, :-1]) ** 2

    # Precompute bilinear interpolation indices for t + p(t, x)
    t_base = np.arange(nt, dtype=np.float64)[:, None]
    t_shifted = np.clip(t_base + p, 0.0, nt - 1.000001)
    idx0 = np.floor(t_shifted).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, nt - 1)
    alpha = t_shifted - idx0
    col_idx = np.arange(nx - 1, dtype=np.int64)[None, :]

    G = L_Q.T @ L_Q
    rhs = (L_Q.T @ Y).ravel()

    def matvec(v: np.ndarray) -> np.ndarray:
        X = v.reshape(nt, nx)
        out = G @ X + mu_t * X
        # Forward dip difference: diff[t, x] = X[t+p, x+1] - X[t, x]
        x_next = (1.0 - alpha) * X[idx0, col_idx + 1] + alpha * X[idx1, col_idx + 1]
        diff = x_next - X[:, :-1]
        wdiff = mu_dip * w2 * diff
        # Adjoint of dip difference
        out[:, :-1] -= wdiff
        # Scatter-add to x+1
        np.add.at(out, (idx0, col_idx + 1), (1.0 - alpha) * wdiff)
        np.add.at(out, (idx1, col_idx + 1), alpha * wdiff)
        return out.ravel()

    op = LinearOperator((nt * nx, nt * nx), matvec=matvec, dtype=np.float64)
    x0 = aci_1d_solve(Y, L_Q, mu=max(mu_t, 1e-4)).ravel()
    sol, _ = cg(op, rhs, x0=x0, rtol=1e-5, maxiter=maxiter)
    return sol.reshape(nt, nx)
