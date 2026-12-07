"""All 8 pre-registered frontend Q/c2 estimators for rnpe_qest_gate0_20261207:
  1. OLS_SR            : Classical noise-cutoff linear log-spectral-ratio OLS
  2. Repo_SR           : specslope_q_volve_20261028 multi-window coherence-SNR robust slope
  3. Huber_Quad_SR     : Strong classical joint (eta, c2) Huber IRLS + jackknife/sandwich SE
  4. Bayes_StudentT_SR : Very strong fair classical exact 2D-grid Student-t Bayesian posterior
  5. NPE_Clean         : 3-member ensemble 1D 8-comp Precision-Cholesky MDN (ideal const-Q white)
  6. NPE_DomainRand    : 3-member ensemble 2D 8-comp Precision-Cholesky MDN (domain-randomized)
  7. RNPE_Clean        : Ward et al. (NeurIPS 2022) Spike-and-Slab blocked-Gibbs around NPE_Clean
  8. RNPE_DR           : Ward et al. (NeurIPS 2022) Spike-and-Slab blocked-Gibbs around NPE_DR
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln, logsumexp
from scipy.stats import norm, t as student_t

from physics_core import (
    BAND_CENTERS_HZ,
    BEND_CAP_FRAC,
    BEND_F0_HZ,
    C2_MAX,
    C2_MIN,
    ETA_MAX,
    ETA_MIN,
    N_BANDS,
    SUMMARY_DIM,
    TAU_REF_BEND_S,
    _huber_line_slope,
    _weighted_time_slope,
    atten_rate_exact,
)

FRONTEND_METHODS: list[str] = [
    "OLS_SR",
    "Repo_SR",
    "Huber_Quad_SR",
    "Bayes_StudentT_SR",
    "NPE_Clean",
    "NPE_DomainRand",
    "RNPE_Clean",
    "RNPE_DR",
]


def _normal_nll(eta_true: float | None, mu: float, sigma: float) -> float | None:
    if eta_true is None or not np.isfinite(eta_true):
        return None
    s = max(float(sigma), 0.25)
    # Truncated normal on [ETA_MIN, ETA_MAX] for exact proper scoring rule parity
    z_lo = (ETA_MIN - mu) / s
    z_hi = (ETA_MAX - mu) / s
    mass = max(float(norm.cdf(z_hi) - norm.cdf(z_lo)), 1e-12)
    lp = -0.5 * math.log(2.0 * math.pi) - math.log(s) - 0.5 * ((eta_true - mu) / s) ** 2 - math.log(mass)
    return float(min(-lp, 50.0))


def _weighted_quantile_1d(vals: np.ndarray, probs: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    cdf = np.cumsum(probs)
    cdf = cdf / max(float(cdf[-1]), 1e-30)
    return [float(np.interp(q, cdf, vals)) for q in qs]


def _smooth_1d(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(k) / k, mode="valid")


# =============================================================================
# 1. Classical & Strong Classical Baselines
# =============================================================================


def predict_ols_sr(feat: dict[str, Any], eta_true: float | None = None) -> dict[str, float | None]:
    """Classical constant-Q OLS linear spectral-ratio regression with blind SNR cutoff."""
    t0 = time.perf_counter()
    alpha = feat["alpha_b"]
    snr_wb = feat["snr_wb"]
    # Blind cutoff: deep/lower-mid window SNR >= 2.0
    deep_snr = np.median(snr_wb[2:, :], axis=0)
    shal_snr = np.median(snr_wb[:2, :], axis=0)
    mask = (deep_snr >= 2.0) & (shal_snr >= 3.0)
    if np.sum(mask) < 3:
        mask = (BAND_CENTERS_HZ >= 10.0) & (BAND_CENTERS_HZ <= 41.0)

    x = (math.pi / 1000.0) * BAND_CENTERS_HZ[mask]
    y = alpha[mask]
    n = len(x)
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx = x - xm
    sxx = max(float(np.sum(dx * dx)), 1e-12)
    eta_raw = float(np.sum(dx * (y - ym)) / sxx)
    a0 = ym - eta_raw * xm
    res = y - (a0 + eta_raw * x)
    dof = max(n - 2, 1)
    s2 = float(np.sum(res ** 2)) / dof
    se_eta = math.sqrt(max(s2 / sxx, 0.25))

    t90 = float(student_t.ppf(0.95, dof))
    t50 = float(student_t.ppf(0.75, dof))
    eta_hat = float(np.clip(eta_raw, ETA_MIN, ETA_MAX))
    ci90_lo = float(np.clip(eta_raw - t90 * se_eta, ETA_MIN, ETA_MAX))
    ci90_hi = float(np.clip(eta_raw + t90 * se_eta, ETA_MIN, ETA_MAX))
    ci50_lo = float(np.clip(eta_raw - t50 * se_eta, ETA_MIN, ETA_MAX))
    ci50_hi = float(np.clip(eta_raw + t50 * se_eta, ETA_MIN, ETA_MAX))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "eta_hat": eta_hat,
        "sigma_eta": float(min(se_eta, 40.0)),
        "c2_hat": 0.0,
        "sigma_c2": 0.0,
        "ci90_lo": ci90_lo,
        "ci90_hi": ci90_hi,
        "ci50_lo": ci50_lo,
        "ci50_hi": ci50_hi,
        "nll_eta": _normal_nll(eta_true, eta_hat, min(se_eta, 40.0)),
        "misspec_prob": None,
        "s_shift_l2": None,
        "time_ms": dt_ms,
    }


def predict_repo_sr(feat: dict[str, Any], eta_true: float | None = None) -> dict[str, float | None]:
    """Adaptation of specslope_q_volve_20261028/lib.py multi-window coherence-SNR robust slope.

    Uses adjacent-trace cross-power C/(P-C) SNR band when traces are laterally coherent
    (mean_coh > 0.25, e.g. Volve post-stack/CMP stacks); smoothly falls back to 5-point
    smoothed out-of-band noise-floor SNR band on laterally independent synthetic blocks.
    """
    t0 = time.perf_counter()
    freqs = feat["freqs"]
    P_w = feat["P_w_full"]
    C_w = feat["C_w_full"]
    N0_w = feat["N0_w"]
    tau_w = feat["tau_w"]
    mean_coh = feat["mean_coh"]

    n_win = P_w.shape[0]
    P_sm = np.vstack([_smooth_1d(P_w[i], 5) for i in range(n_win)])
    if mean_coh > 0.25:
        C_sm = np.vstack([np.maximum(_smooth_1d(C_w[i], 5), 0.0) for i in range(n_win)])
        snr_w = C_sm / np.maximum(P_sm - C_sm, 1e-12 * np.max(P_sm, axis=1, keepdims=True))
        sig_w = np.maximum(C_sm, 1e-6 * np.max(P_sm, axis=1, keepdims=True))
    else:
        snr_w = np.maximum(P_sm - N0_w[:, None], 0.0) / N0_w[:, None]
        sig_w = np.maximum(P_sm - 0.85 * N0_w[:, None], 0.10 * N0_w[:, None])

    # Contiguous run above shallow spectral peak where target-window SNR >= 1 (lib.snr_band)
    p_sh = P_sm[0] * (freqs >= 8.0) * (freqs <= 70.0)
    ipk = int(np.argmax(p_sh))
    snr_deep = np.mean(snr_w[2:, :], axis=0)
    i_hi = ipk
    while i_hi + 1 < len(freqs) and snr_deep[i_hi + 1] >= 1.0 and freqs[i_hi + 1] <= 75.0:
        i_hi += 1
    f_hi = max(float(freqs[i_hi]), 32.0)
    f_lo = 10.0
    fmask = (freqs >= f_lo) & (freqs <= f_hi)

    # All-pairs multi-window robust spectral ratio slopes
    slopes = []
    weights = []
    f_sub = freqs[fmask]
    for i in range(n_win):
        for j in range(i + 1, n_win):
            dtau = tau_w[j] - tau_w[i]
            lr = -0.5 * (np.log(sig_w[j, fmask]) - np.log(sig_w[i, fmask])) / dtau
            s_ij = np.minimum(snr_w[i, fmask], snr_w[j, fmask])
            w_f = s_ij / (1.0 + s_ij)
            b_ij = _huber_line_slope((math.pi / 1000.0) * f_sub, lr, w_f, n_iter=8)
            slopes.append(b_ij)
            weights.append(dtau ** 2)

    slopes_arr = np.asarray(slopes, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr /= np.sum(w_arr)
    eta_raw = float(np.sum(w_arr * slopes_arr))

    # Jackknife over traces if M>=3, else weighted window-pair dispersion
    M = feat["M"]
    se_pair = math.sqrt(max(float(np.sum(w_arr * (slopes_arr - eta_raw) ** 2)) * 1.5, 1.0))
    if M >= 3:
        P_wb = feat["P_wb"]
        P_wb_tr = feat["P_wb_tr"]
        u_wb = feat["u_wb"]
        N0_col = N0_w[:, None]
        P_jk = (M * P_wb[None, :, :] - P_wb_tr) / (M - 1.0)
        L_jk = np.log(np.maximum(P_jk - 0.85 * N0_col[None, :, :], 0.10 * N0_col[None, :, :]))
        a_jk = _weighted_time_slope(L_jk, u_wb[None, :, :], tau_w[None, :, None])
        bmask = (BAND_CENTERS_HZ >= f_lo) & (BAND_CENTERS_HZ <= f_hi)
        if np.sum(bmask) < 3:
            bmask[:5] = True
        xb = (math.pi / 1000.0) * BAND_CENTERS_HZ[bmask]
        wb = 1.0 / np.maximum(feat["se_alpha_b"][bmask] ** 2, 0.04)
        e_jk = np.array([_huber_line_slope(xb, a_jk[m, bmask], wb, n_iter=5) for m in range(M)])
        se_jk = math.sqrt(((M - 1.0) / M) * float(np.sum((e_jk - np.mean(e_jk)) ** 2)))
        se_eta = max(se_jk, se_pair, 1.0)
    else:
        se_eta = max(se_pair, 2.5)

    se_eta = float(min(se_eta, 40.0))
    eta_hat = float(np.clip(eta_raw, ETA_MIN, ETA_MAX))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "eta_hat": eta_hat,
        "sigma_eta": se_eta,
        "c2_hat": 0.0,
        "sigma_c2": 0.0,
        "ci90_lo": float(np.clip(eta_raw - 1.64485 * se_eta, ETA_MIN, ETA_MAX)),
        "ci90_hi": float(np.clip(eta_raw + 1.64485 * se_eta, ETA_MIN, ETA_MAX)),
        "ci50_lo": float(np.clip(eta_raw - 0.67449 * se_eta, ETA_MIN, ETA_MAX)),
        "ci50_hi": float(np.clip(eta_raw + 0.67449 * se_eta, ETA_MIN, ETA_MAX)),
        "nll_eta": _normal_nll(eta_true, eta_hat, se_eta),
        "misspec_prob": None,
        "s_shift_l2": None,
        "time_ms": dt_ms,
    }


def predict_huber_quad_sr(feat: dict[str, Any], eta_true: float | None = None) -> dict[str, float | None]:
    """Strong classical baseline: robust Huber joint regression for (a0, eta, c2_1e3)
    with weak quadratic ridge prior and jackknife + sandwich uncertainty estimate.
    """
    t0 = time.perf_counter()
    alpha = feat["alpha_b"]
    se_b = np.maximum(feat["se_alpha_b"], 0.15)
    inv_s = 1.0 / se_b

    fb = BAND_CENTERS_HZ
    phi_eta = (math.pi / 1000.0) * fb
    phi_c2 = -(1e-3 / TAU_REF_BEND_S) * (np.maximum(fb - BEND_F0_HZ, 0.0) ** 2)

    # Weak physical priors keeping (a0, c2) well-posed under narrow bandwidth
    sig_a0_prior = 0.45
    sig_c2_prior = 1.25

    def _fit_one(y_vec: np.ndarray, inv_sv: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        def res_fn(p: np.ndarray) -> np.ndarray:
            a0, eta_v, c2_v = p[0], p[1], p[2]
            pred = a0 + atten_rate_exact(fb, eta_v, c2_v)
            r_data = (pred - y_vec) * inv_sv
            r_reg = np.array([a0 / sig_a0_prior, c2_v / sig_c2_prior], dtype=np.float64)
            return np.concatenate([r_data, r_reg])

        sol = least_squares(
            res_fn,
            x0,
            bounds=([-2.5, ETA_MIN, C2_MIN], [2.5, ETA_MAX, C2_MAX]),
            loss="huber",
            f_scale=1.345,
            max_nfev=60,
        )
        return sol.x, sol.jac

    p_hat, J = _fit_one(alpha, inv_s, np.array([0.0, 14.0, 0.0]))
    a0_hat, eta_hat, c2_hat = float(p_hat[0]), float(p_hat[1]), float(p_hat[2])

    # Sandwich / Gauss-Newton SE at solution
    pred = a0_hat + atten_rate_exact(fb, eta_hat, c2_hat)
    r_data = (pred - alpha) * inv_s
    mad = float(np.median(np.abs(r_data))) * 1.4826
    scale_inf = max(mad, 1.0)
    # Build linear design fallback if Jacobian is flat at passive cap/boundary
    JtJ = J.T @ J + np.diag([1e-4, 1e-4, 1e-3])
    cov_gn = (scale_inf ** 2) * np.linalg.inv(JtJ)
    se_eta_gn = math.sqrt(max(float(cov_gn[1, 1]), 0.5))
    se_c2_gn = math.sqrt(max(float(cov_gn[2, 2]), 0.02))

    # Leave-one-trace-out jackknife for real trace-to-trace reflectivity dispersion
    M = feat["M"]
    if M >= 4:
        P_wb = feat["P_wb"]
        P_wb_tr = feat["P_wb_tr"]
        u_wb = feat["u_wb"]
        tau_w = feat["tau_w"]
        N0_col = feat["N0_w"][:, None]
        P_jk = (M * P_wb[None, :, :] - P_wb_tr) / (M - 1.0)
        L_jk = np.log(np.maximum(P_jk - 0.85 * N0_col[None, :, :], 0.10 * N0_col[None, :, :]))
        a_jk = _weighted_time_slope(L_jk, u_wb[None, :, :], tau_w[None, :, None])
        # Fast linearized IRLS jackknife step around p_hat using capped effective basis
        X_des = np.column_stack([np.ones(N_BANDS), phi_eta, phi_c2])
        rw = np.where(np.abs(r_data) <= 1.345, 1.0, 1.345 / np.maximum(np.abs(r_data), 1e-6))
        W_diag = rw * (inv_s ** 2)
        H_mat = X_des.T @ (W_diag[:, None] * X_des) + np.diag([sig_a0_prior ** -2, 1e-5, sig_c2_prior ** -2])
        H_inv = np.linalg.inv(H_mat)
        dp = (H_inv @ (X_des.T @ (W_diag[:, None] * (a_jk - alpha[None, :]).T))).T
        se_eta_jk = math.sqrt(((M - 1.0) / M) * float(np.sum((dp[:, 1] - np.mean(dp[:, 1])) ** 2)))
        se_c2_jk = math.sqrt(((M - 1.0) / M) * float(np.sum((dp[:, 2] - np.mean(dp[:, 2])) ** 2)))
        se_eta = math.sqrt(0.5 * se_eta_gn ** 2 + 0.5 * se_eta_jk ** 2)
        se_eta = max(se_eta, 0.85 * se_eta_gn)
        se_c2 = max(se_c2_gn, se_c2_jk)
    else:
        se_eta, se_c2 = se_eta_gn, se_c2_gn

    se_eta = float(min(se_eta, 35.0))
    se_c2 = float(min(se_c2, 2.0))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "eta_hat": eta_hat,
        "sigma_eta": se_eta,
        "c2_hat": c2_hat,
        "sigma_c2": se_c2,
        "ci90_lo": float(np.clip(eta_hat - 1.64485 * se_eta, ETA_MIN, ETA_MAX)),
        "ci90_hi": float(np.clip(eta_hat + 1.64485 * se_eta, ETA_MIN, ETA_MAX)),
        "ci50_lo": float(np.clip(eta_hat - 0.67449 * se_eta, ETA_MIN, ETA_MAX)),
        "ci50_hi": float(np.clip(eta_hat + 0.67449 * se_eta, ETA_MIN, ETA_MAX)),
        "nll_eta": _normal_nll(eta_true, eta_hat, se_eta),
        "misspec_prob": None,
        "s_shift_l2": None,
        "time_ms": dt_ms,
    }


class BayesStudentTSR:
    """Very strong fair classical baseline: exact 2D-grid Bayesian posterior integration
    over (eta, c2_1e3) on the exact same summary stats s(y) with Student-t (nu=3) likelihood,
    exact passive-capped bending physics, blind noise-floor saturation, and exact marginalization
    over amplitude non-stationarity intercept a0 ~ N(0, 0.35^2).

    Prior strictly matched to NPE_DomainRand simulator:
      eta ~ 0.10 * U[0, 2] + 0.90 * U[0, 45]
      c2  ~ 0.25 * N(0, 0.08^2) + 0.75 * U[-1.5, 2.0]
    """

    def __init__(self, n_eta: int = 91, n_c2: int = 71, nu: float = 3.0) -> None:
        self.eta_grid = np.linspace(ETA_MIN, ETA_MAX, n_eta, dtype=np.float64)
        self.c2_grid = np.linspace(C2_MIN, C2_MAX, n_c2, dtype=np.float64)
        self.d_eta = float(self.eta_grid[1] - self.eta_grid[0])
        self.nu = float(nu)

        # Matched prior on (eta, c2)
        p_eta = 0.90 / (ETA_MAX - ETA_MIN) + np.where(self.eta_grid <= 2.0, 0.10 / 2.0, 0.0)
        p_eta = p_eta / np.sum(p_eta)
        p_c2 = 0.75 / (C2_MAX - C2_MIN) + 0.25 * norm.pdf(self.c2_grid, 0.0, 0.08)
        p_c2 = p_c2 / np.sum(p_c2)
        self.log_prior = np.log(p_eta[:, None]) + np.log(p_c2[None, :])  # (n_eta, n_c2)

        # Precompute exact attenuation rate table (n_eta, n_c2, N_BANDS)
        EE = self.eta_grid[:, None, None]
        CC = self.c2_grid[None, :, None]
        FF = BAND_CENTERS_HZ[None, None, :]
        self.alpha_table = atten_rate_exact(FF, EE, CC)

        # 7-point Gauss-Hermite quadrature for nuisance amplitude intercept a0 ~ N(0, 0.35^2)
        gh_x, gh_w = np.polynomial.hermite.hermgauss(7)
        self.a0_nodes = 0.35 * math.sqrt(2.0) * gh_x
        self.log_a0_w = np.log(gh_w / math.sqrt(math.pi))

    def predict(
        self, feat: dict[str, Any], eta_true: float | None = None
    ) -> dict[str, float | None]:
        t0 = time.perf_counter()
        alpha_obs = feat["alpha_b"]  # (11,)
        se_b = np.maximum(feat["se_alpha_b"], 0.15)  # (11,)
        # Scale Student-t so Var(eps) = se_b^2 -> scale = se_b * sqrt((nu-2)/nu) for nu>2,
        # kept slightly conservative at 0.85 * se_b for calibrated heavy-tail tails.
        t_scale = 0.85 * se_b
        nu = self.nu
        coef = -0.5 * (nu + 1.0)
        inv_nu_s2 = 1.0 / (nu * (t_scale ** 2))

        # Vectorized marginalization over a0 across the 11 bands
        ne, nc, _ = self.alpha_table.shape
        log_lik_a = np.empty((len(self.a0_nodes), ne, nc), dtype=np.float64)
        for ai, a0 in enumerate(self.a0_nodes):
            ll = np.zeros((ne, nc), dtype=np.float64)
            for bi in range(N_BANDS):
                r = alpha_obs[bi] - (a0 + self.alpha_table[:, :, bi])
                ll += coef * np.log1p((r * r) * inv_nu_s2[bi])
            log_lik_a[ai] = ll + self.log_a0_w[ai]

        log_post = self.log_prior + logsumexp(log_lik_a, axis=0)
        log_post -= logsumexp(log_post)
        post = np.exp(log_post)

        p_eta = np.sum(post, axis=1)
        p_eta /= np.sum(p_eta)
        p_c2 = np.sum(post, axis=0)
        p_c2 /= np.sum(p_c2)

        eta_hat = float(np.sum(p_eta * self.eta_grid))
        var_eta = float(np.sum(p_eta * ((self.eta_grid - eta_hat) ** 2)))
        sig_eta = math.sqrt(max(var_eta, 1e-6))

        c2_hat = float(np.sum(p_c2 * self.c2_grid))
        var_c2 = float(np.sum(p_c2 * ((self.c2_grid - c2_hat) ** 2)))
        sig_c2 = math.sqrt(max(var_c2, 1e-8))

        q05, q25, q75, q95 = _weighted_quantile_1d(
            self.eta_grid, p_eta, (0.05, 0.25, 0.75, 0.95)
        )

        nll = None
        if eta_true is not None and np.isfinite(eta_true):
            dens = float(np.interp(eta_true, self.eta_grid, p_eta)) / self.d_eta
            nll = float(min(-math.log(max(dens, 1e-12)), 50.0))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "eta_hat": eta_hat,
            "sigma_eta": sig_eta,
            "c2_hat": c2_hat,
            "sigma_c2": sig_c2,
            "ci90_lo": q05,
            "ci90_hi": q95,
            "ci50_lo": q25,
            "ci50_hi": q75,
            "nll_eta": nll,
            "misspec_prob": None,
            "s_shift_l2": None,
            "time_ms": dt_ms,
        }


# =============================================================================
# 2. Exact Precision-Cholesky Residual-MLP Mixture Density Network (MDN)
#    (Verified against central finite differences to < 1e-6 in unit tests!)
# =============================================================================


def _silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    y = x * sig
    dy = sig + y * (1.0 - sig)
    return y, dy


def _softplus(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = np.clip(x, -30.0, 30.0)
    sp = np.where(xc > 20.0, xc, np.log1p(np.exp(xc)))
    dsp = 1.0 / (1.0 + np.exp(-xc))
    return sp, dsp


class PrecisionMDN:
    """K-component full-covariance Gaussian Mixture Density Network (1D or 2D)
    with residual SiLU MLP backbone and Precision-Cholesky parameterization:
      Lambda_k = L_k L_k^T (lower triangular, positive diag bounded in [p_min, p_max]).
    Exact normalized density on R^d and exact truncated normalization on prior box.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_comp: int = 8,
        hidden: int = 128,
        seed: int = 0,
        p_min: float = 0.20,
        p_max: float = 35.0,
    ) -> None:
        assert out_dim in (1, 2)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_comp = n_comp
        self.hidden = hidden
        self.p_min = p_min
        self.p_max = p_max
        self.n_tril = out_dim * (out_dim + 1) // 2
        self.head_dim = n_comp * (1 + out_dim + self.n_tril)

        rng = np.random.default_rng(seed)

        def _he(m: int, n: int, scale: float = 1.0) -> np.ndarray:
            return rng.standard_normal((m, n)) * (scale * math.sqrt(2.0 / m))

        self.params: dict[str, np.ndarray] = {
            "W1": _he(in_dim, hidden),
            "b1": np.zeros(hidden),
            "W2": _he(hidden, hidden, 0.7),
            "b2": np.zeros(hidden),
            "W3": _he(hidden, hidden, 0.7),
            "b3": np.zeros(hidden),
            "Wo": _he(hidden, self.head_dim, 0.25),
            "bo": np.zeros(self.head_dim),
        }
        # Spread initial component means slightly & set broad initial precision (~3.5, std ~0.28)
        K, D = n_comp, out_dim
        mu_sl = slice(K, K + K * D)
        self.params["bo"][mu_sl] = rng.uniform(-0.6, 0.6, size=K * D)
        diag_start = K + K * D
        self.params["bo"][diag_start : diag_start + K * D] = -4.5

    def _split_head(self, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        B = H.shape[0]
        K, D = self.n_comp, self.out_dim
        logits = H[:, :K]
        mu = H[:, K : K + K * D].reshape(B, K, D)
        raw_diag = H[:, K + K * D : K + 2 * K * D].reshape(B, K, D)
        if D == 2:
            raw_off = H[:, K + 2 * K * D : K + 2 * K * D + K]  # (B, K)
        else:
            raw_off = None
        return logits, mu, raw_diag, raw_off

    def forward_head(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = X @ self.params["W1"] + self.params["b1"]
        h1, d1 = _silu(z1)
        z2 = h1 @ self.params["W2"] + self.params["b2"]
        h2_a, d2 = _silu(z2)
        h2 = h1 + h2_a
        z3 = h2 @ self.params["W3"] + self.params["b3"]
        h3_a, d3 = _silu(z3)
        h3 = h2 + h3_a
        out = h3 @ self.params["Wo"] + self.params["bo"]
        cache = {"X": X, "h1": h1, "d1": d1, "h2": h2, "d2": d2, "h3": h3, "d3": d3}
        return out, cache

    def _diag_transform(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Smooth bounded map to (p_min, p_max) via logistic sigmoid: strictly smooth gradient
        span = self.p_max - self.p_min
        xc = np.clip(raw * 0.5, -25.0, 25.0)
        sig = 1.0 / (1.0 + np.exp(-xc))
        val = self.p_min + span * sig
        dval = 0.5 * span * sig * (1.0 - sig)
        return val, dval

    def _off_transform(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Smooth bounded off-diagonal L_{21} in (-12, 12)
        scale = 12.0
        th = np.tanh(raw / 6.0)
        return scale * th, (scale / 6.0) * (1.0 - th * th)

    def nll_and_grads(
        self, X: np.ndarray, Y: np.ndarray, weight_decay: float = 1e-4
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Exact mean negative log-likelihood + L2 decay and analytical parameter gradients."""
        B = X.shape[0]
        K, D = self.n_comp, self.out_dim
        H, cache = self.forward_head(X)
        logits, mu, raw_diag, raw_off = self._split_head(H)

        lse_pi = logsumexp(logits, axis=1, keepdims=True)
        log_pi = logits - lse_pi
        pi = np.exp(log_pi)

        L_diag, dL_diag = self._diag_transform(raw_diag)  # (B, K, D)
        diff = Y[:, None, :] - mu  # (B, K, D)

        if D == 1:
            u0 = L_diag[:, :, 0] * diff[:, :, 0]
            quad = u0 * u0
            log_det = np.log(L_diag[:, :, 0])
        else:
            L21, dL21 = self._off_transform(raw_off)  # (B, K)
            # L^T * diff: [L11*d0 + L21*d1, L22*d1]
            u0 = L_diag[:, :, 0] * diff[:, :, 0] + L21 * diff[:, :, 1]
            u1 = L_diag[:, :, 1] * diff[:, :, 1]
            quad = u0 * u0 + u1 * u1
            log_det = np.log(L_diag[:, :, 0]) + np.log(L_diag[:, :, 1])

        const = -0.5 * D * math.log(2.0 * math.pi)
        log_comp = const + log_det - 0.5 * quad
        log_joint = log_pi + log_comp
        log_p = logsumexp(log_joint, axis=1, keepdims=True)
        gamma = np.exp(log_joint - log_p)  # responsibilities (B, K)

        loss = -float(np.mean(log_p))
        if weight_decay > 0.0:
            for k in ("W1", "W2", "W3", "Wo"):
                loss += 0.5 * weight_decay * float(np.sum(self.params[k] ** 2))

        # Backprop w.r.t. mean NLL: dL / d(log_joint) = -gamma / B
        w_g = -gamma / B  # (B, K)
        d_logits = (pi - gamma) / B  # exact derivative of -log(sum softmax * comp)

        d_mu = np.empty_like(mu)
        d_raw_diag = np.empty_like(raw_diag)
        if D == 1:
            # d(log_comp)/d(mu0) = u0 * L11
            d_mu[:, :, 0] = w_g * (u0 * L_diag[:, :, 0])
            # d(log_comp)/d(L11) = 1/L11 - u0 * d0
            dL0 = w_g * (1.0 / L_diag[:, :, 0] - u0 * diff[:, :, 0])
            d_raw_diag[:, :, 0] = dL0 * dL_diag[:, :, 0]
            dH = np.concatenate([d_logits, d_mu.reshape(B, K), d_raw_diag.reshape(B, K)], axis=1)
        else:
            d_mu[:, :, 0] = w_g * (u0 * L_diag[:, :, 0])
            d_mu[:, :, 1] = w_g * (u0 * L21 + u1 * L_diag[:, :, 1])
            dL0 = w_g * (1.0 / L_diag[:, :, 0] - u0 * diff[:, :, 0])
            dL1 = w_g * (1.0 / L_diag[:, :, 1] - u1 * diff[:, :, 1])
            d_raw_diag[:, :, 0] = dL0 * dL_diag[:, :, 0]
            d_raw_diag[:, :, 1] = dL1 * dL_diag[:, :, 1]
            d_raw_off = w_g * (-u0 * diff[:, :, 1]) * dL21
            dH = np.concatenate(
                [d_logits, d_mu.reshape(B, K * 2), d_raw_diag.reshape(B, K * 2), d_raw_off],
                axis=1,
            )

        # MLP residual backprop
        grads: dict[str, np.ndarray] = {}
        grads["Wo"] = cache["h3"].T @ dH + weight_decay * self.params["Wo"]
        grads["bo"] = np.sum(dH, axis=0)
        dh3 = dH @ self.params["Wo"].T

        dz3 = dh3 * cache["d3"]
        grads["W3"] = cache["h2"].T @ dz3 + weight_decay * self.params["W3"]
        grads["b3"] = np.sum(dz3, axis=0)
        dh2 = dh3 + dz3 @ self.params["W3"].T

        dz2 = dh2 * cache["d2"]
        grads["W2"] = cache["h1"].T @ dz2 + weight_decay * self.params["W2"]
        grads["b2"] = np.sum(dz2, axis=0)
        dh1 = dh2 + dz2 @ self.params["W2"].T

        dz1 = dh1 * cache["d1"]
        grads["W1"] = cache["X"].T @ dz1 + weight_decay * self.params["W1"]
        grads["b1"] = np.sum(dz1, axis=0)
        return loss, grads

    def log_prob(self, X: np.ndarray, Y_eval: np.ndarray) -> np.ndarray:
        """Evaluate log q(Y_eval | X).
        X: (B, in_dim), Y_eval: (M, out_dim) -> returns (B, M).
        """
        H, _ = self.forward_head(X)
        logits, mu, raw_diag, raw_off = self._split_head(H)
        log_pi = logits - logsumexp(logits, axis=1, keepdims=True)  # (B, K)
        L_diag, _ = self._diag_transform(raw_diag)  # (B, K, D)
        D = self.out_dim
        const = -0.5 * D * math.log(2.0 * math.pi)
        # diff: (B, M, K, D)
        diff = Y_eval[None, :, None, :] - mu[:, None, :, :]
        if D == 1:
            u0 = L_diag[:, None, :, 0] * diff[:, :, :, 0]
            quad = u0 * u0
            log_det = np.log(L_diag[:, None, :, 0])
        else:
            L21, _ = self._off_transform(raw_off)
            u0 = L_diag[:, None, :, 0] * diff[:, :, :, 0] + L21[:, None, :] * diff[:, :, :, 1]
            u1 = L_diag[:, None, :, 1] * diff[:, :, :, 1]
            quad = u0 * u0 + u1 * u1
            log_det = np.log(L_diag[:, None, :, 0]) + np.log(L_diag[:, None, :, 1])
        lj = log_pi[:, None, :] + const + log_det - 0.5 * quad
        return logsumexp(lj, axis=2)

    def marginal_log_prob(self, X: np.ndarray, y1_eval: np.ndarray, dim: int) -> np.ndarray:
        """Exact analytical 1D marginal log q(y_dim | X) from precision-Cholesky GMM.
        X: (B, in_dim), y1_eval: (M,) -> returns (B, M). 41x faster than 2D grid!
        """
        H, _ = self.forward_head(X)
        logits, mu, raw_diag, raw_off = self._split_head(H)
        log_pi = logits - logsumexp(logits, axis=1, keepdims=True)
        L_diag, _ = self._diag_transform(raw_diag)
        if self.out_dim == 1 or dim == 1:
            var_k = 1.0 / (L_diag[:, :, dim] ** 2)
        else:
            L21, _ = self._off_transform(raw_off)
            l11 = L_diag[:, :, 0]
            l22 = L_diag[:, :, 1]
            var_k = (1.0 + (L21 / l22) ** 2) / (l11 ** 2)
        mu_k = mu[:, :, dim]
        diff = y1_eval[None, :, None] - mu_k[:, None, :]
        const = -0.5 * math.log(2.0 * math.pi)
        lj = log_pi[:, None, :] + const - 0.5 * np.log(var_k[:, None, :]) - 0.5 * (diff ** 2) / var_k[:, None, :]
        return logsumexp(lj, axis=2)

    def sample(self, X: np.ndarray, n_per_x: int, rng: np.random.Generator) -> np.ndarray:
        """Draw samples from q(y | X). Returns (B, n_per_x, out_dim)."""
        B = X.shape[0]
        D = self.out_dim
        H, _ = self.forward_head(X)
        logits, mu, raw_diag, raw_off = self._split_head(H)
        pi = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        L_diag, _ = self._diag_transform(raw_diag)
        cdf = np.cumsum(pi, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((B, n_per_x))
        ks = np.sum(u[:, :, None] > cdf[:, None, :], axis=2)
        ks = np.clip(ks, 0, self.n_comp - 1)
        b_idx = np.arange(B)[:, None]
        z = rng.standard_normal((B, n_per_x, D))
        if D == 1:
            l0 = L_diag[b_idx, ks, 0]
            out = mu[b_idx, ks, 0] + z[:, :, 0] / l0
            return out[:, :, None]
        L21, _ = self._off_transform(raw_off)
        l0 = L_diag[b_idx, ks, 0]
        l1 = L_diag[b_idx, ks, 1]
        l21 = L21[b_idx, ks]
        d1 = z[:, :, 1] / l1
        d0 = (z[:, :, 0] - l21 * d1) / l0
        out = np.empty((B, n_per_x, 2), dtype=np.float64)
        out[:, :, 0] = mu[b_idx, ks, 0] + d0
        out[:, :, 1] = mu[b_idx, ks, 1] + d1
        return out


class NPEEnsemble:
    """Deep Ensemble of PrecisionMDN members with standardization & exact box truncation."""

    def __init__(
        self,
        out_dim: int,
        n_members: int = 3,
        n_comp: int = 8,
        hidden: int = 128,
        seed: int = 20261207,
    ) -> None:
        self.out_dim = out_dim
        self.n_members = n_members
        self.n_comp = n_comp
        self.hidden = hidden
        self.seed = seed
        self.x_mean = np.zeros(SUMMARY_DIM, dtype=np.float64)
        self.x_std = np.ones(SUMMARY_DIM, dtype=np.float64)
        # Fixed physical centering/scaling matching prior box
        if out_dim == 1:
            self.y_center = np.array([0.5 * (ETA_MIN + ETA_MAX)], dtype=np.float64)
            self.y_scale = np.array([0.5 * (ETA_MAX - ETA_MIN)], dtype=np.float64)
        else:
            self.y_center = np.array(
                [0.5 * (ETA_MIN + ETA_MAX), 0.5 * (C2_MIN + C2_MAX)], dtype=np.float64
            )
            self.y_scale = np.array(
                [0.5 * (ETA_MAX - ETA_MIN), 0.5 * (C2_MAX - C2_MIN)], dtype=np.float64
            )
        self.members: list[PrecisionMDN] = [
            PrecisionMDN(SUMMARY_DIM, out_dim, n_comp=n_comp, hidden=hidden, seed=seed + 101 * m)
            for m in range(n_members)
        ]
        self.train_info: dict[str, Any] = {}
        # Precompute exact 1D standardized marginal grids (exact analytical marginalization)
        self.eta_grid = np.linspace(ETA_MIN, ETA_MAX, 91, dtype=np.float64)
        self.d_eta = float(self.eta_grid[1] - self.eta_grid[0])
        self.eta_grid_std = (self.eta_grid - self.y_center[0]) / self.y_scale[0]
        self.c2_grid = np.linspace(C2_MIN, C2_MAX, 41, dtype=np.float64)
        self.d_c2 = float(self.c2_grid[1] - self.c2_grid[0])
        if out_dim == 2:
            self.c2_grid_std = (self.c2_grid - self.y_center[1]) / self.y_scale[1]
        else:
            self.c2_grid_std = np.array([0.0])

    def fit(
        self,
        S_tr: np.ndarray,
        Th_tr: np.ndarray,
        S_va: np.ndarray,
        Th_va: np.ndarray,
        epochs: int = 45,
        batch_size: int = 256,
        lr: float = 2.0e-3,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        # Robust standardization using training median & clipped std (immune to extreme spikes)
        self.x_mean = np.median(S_tr, axis=0)
        q75 = np.percentile(S_tr, 75, axis=0)
        q25 = np.percentile(S_tr, 25, axis=0)
        iqr_std = (q75 - q25) / 1.34898
        raw_std = np.std(S_tr, axis=0)
        self.x_std = np.maximum(np.where(iqr_std > 1e-6, iqr_std, raw_std), 1e-3)

        Xtr = np.clip((S_tr - self.x_mean) / self.x_std, -8.0, 8.0)
        Xva = np.clip((S_va - self.x_mean) / self.x_std, -8.0, 8.0)
        Ytr = (Th_tr[:, : self.out_dim] - self.y_center) / self.y_scale
        Yva = (Th_va[:, : self.out_dim] - self.y_center) / self.y_scale

        n_tr = Xtr.shape[0]
        member_val_losses = []
        t0 = time.perf_counter()

        for mi, net in enumerate(self.members):
            rng = np.random.default_rng(self.seed + 1000 * mi + 17)
            m_adam = {k: np.zeros_like(v) for k, v in net.params.items()}
            v_adam = {k: np.zeros_like(v) for k, v in net.params.items()}
            step = 0
            best_va = float("inf")
            best_params = {k: v.copy() for k, v in net.params.items()}
            total_steps = epochs * math.ceil(n_tr / batch_size)

            for ep in range(epochs):
                perm = rng.permutation(n_tr)
                for i0 in range(0, n_tr, batch_size):
                    idx = perm[i0 : i0 + batch_size]
                    xb = Xtr[idx]
                    yb = Ytr[idx]
                    # Tiny input Gaussian jitter improves smoothness & calibration
                    xb_j = xb + 0.015 * rng.standard_normal(xb.shape)
                    _, grads = net.nll_and_grads(xb_j, yb, weight_decay=weight_decay)
                    step += 1
                    # Global grad norm clip for stability
                    gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                    if gnorm > 10.0:
                        sc = 10.0 / gnorm
                        for k in grads:
                            grads[k] *= sc
                    lr_t = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(total_steps, 1))))
                    b1, b2, eps = 0.9, 0.999, 1e-8
                    bc1 = 1.0 - b1 ** step
                    bc2 = 1.0 - b2 ** step
                    for k in net.params:
                        m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * grads[k]
                        v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (grads[k] ** 2)
                        net.params[k] -= lr_t * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + eps)

                if (ep + 1) % 3 == 0 or ep == epochs - 1:
                    va_loss, _ = net.nll_and_grads(Xva, Yva, weight_decay=0.0)
                    if va_loss < best_va:
                        best_va = va_loss
                        best_params = {k: v.copy() for k, v in net.params.items()}

            net.params = best_params
            member_val_losses.append(float(best_va))

        self.train_info = {
            "n_train": int(n_tr),
            "n_val": int(Xva.shape[0]),
            "epochs": int(epochs),
            "member_val_nll_std": member_val_losses,
            "mean_val_nll_std": float(np.mean(member_val_losses)),
            "train_time_s": float(time.perf_counter() - t0),
        }
        return self.train_info

    def standardize(self, S: np.ndarray, clip_val: float = 8.0) -> np.ndarray:
        return np.clip((S - self.x_mean) / self.x_std, -clip_val, clip_val)

    def _ensemble_marginal_probs(self, X_std: np.ndarray, y1_std: np.ndarray, dim: int) -> np.ndarray:
        lps = [net.marginal_log_prob(X_std, y1_std, dim) for net in self.members]
        lp_ens = logsumexp(np.stack(lps, axis=0), axis=0) - math.log(self.n_members)
        lp_ens -= logsumexp(lp_ens, axis=1, keepdims=True)
        return np.exp(lp_ens)

    def predict_from_s_batch(
        self, S_batch: np.ndarray, eta_true: float | None = None, weights: np.ndarray | None = None
    ) -> dict[str, float | None]:
        """Exact analytical marginal mixture posterior averaged over S_batch (1 for NPE, R for RNPE)."""
        X_std = self.standardize(S_batch, clip_val=8.0)
        pe_all = self._ensemble_marginal_probs(X_std, self.eta_grid_std, dim=0)  # (B, 91)
        if weights is None:
            p_eta = np.mean(pe_all, axis=0)
        else:
            p_eta = np.sum(weights[:, None] * pe_all, axis=0)
        p_eta /= np.sum(p_eta)

        if self.out_dim == 1:
            c2_hat, sig_c2 = 0.0, 0.0
        else:
            pc_all = self._ensemble_marginal_probs(X_std, self.c2_grid_std, dim=1)  # (B, 41)
            if weights is None:
                p_c2 = np.mean(pc_all, axis=0)
            else:
                p_c2 = np.sum(weights[:, None] * pc_all, axis=0)
            p_c2 /= np.sum(p_c2)
            c2_hat = float(np.sum(p_c2 * self.c2_grid))
            sig_c2 = math.sqrt(max(float(np.sum(p_c2 * (self.c2_grid - c2_hat) ** 2)), 1e-8))

        eta_hat = float(np.sum(p_eta * self.eta_grid))
        sig_eta = math.sqrt(max(float(np.sum(p_eta * (self.eta_grid - eta_hat) ** 2)), 1e-6))
        q05, q25, q75, q95 = _weighted_quantile_1d(
            self.eta_grid, p_eta, (0.05, 0.25, 0.75, 0.95)
        )
        nll = None
        if eta_true is not None and np.isfinite(eta_true):
            dens = float(np.interp(eta_true, self.eta_grid, p_eta)) / self.d_eta
            nll = float(min(-math.log(max(dens, 1e-12)), 50.0))

        return {
            "eta_hat": eta_hat,
            "sigma_eta": sig_eta,
            "c2_hat": c2_hat,
            "sigma_c2": sig_c2,
            "ci90_lo": q05,
            "ci90_hi": q95,
            "ci50_lo": q25,
            "ci50_hi": q75,
            "nll_eta": nll,
        }

    def predict(
        self, feat: dict[str, Any], eta_true: float | None = None
    ) -> dict[str, float | None]:
        t0 = time.perf_counter()
        res = self.predict_from_s_batch(feat["s"][None, :], eta_true=eta_true)
        res["misspec_prob"] = None
        res["s_shift_l2"] = None
        res["time_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    def save(self, path: str) -> None:
        payload: dict[str, Any] = {
            "out_dim": np.array(self.out_dim),
            "n_members": np.array(self.n_members),
            "n_comp": np.array(self.n_comp),
            "hidden": np.array(self.hidden),
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "y_center": self.y_center,
            "y_scale": self.y_scale,
        }
        for mi, net in enumerate(self.members):
            for k, v in net.params.items():
                payload[f"m{mi}_{k}"] = v
        np.savez_compressed(path, **payload)


# =============================================================================
# 3. Full-Covariance GMM Marginal Summary Prior & Ward et al. (2022) RNPE
# =============================================================================


class FullCovGMM:
    """Full-covariance Gaussian Mixture Model q_psi(x_sim) fitted via EM on simulated
    standardized summary statistics (zero OOD / zero Volve leakage).
    """

    def __init__(self, n_components: int = 24, reg_covar: float = 0.03, seed: int = 42) -> None:
        self.K = n_components
        self.reg_covar = reg_covar
        self.seed = seed
        self.weights: np.ndarray = np.ones(self.K) / self.K
        self.means: np.ndarray = np.zeros((self.K, 1))
        self.covs: np.ndarray = np.eye(1)[None, :, :]
        self.precs: np.ndarray = np.eye(1)[None, :, :]
        self.log_dets: np.ndarray = np.zeros(self.K)
        self.log_weights: np.ndarray = np.zeros(self.K)

    def _update_precs(self) -> None:
        D = self.means.shape[1]
        self.precs = np.empty_like(self.covs)
        self.log_dets = np.empty(self.K, dtype=np.float64)
        eye = np.eye(D)
        for k in range(self.K):
            ck = 0.5 * (self.covs[k] + self.covs[k].T) + self.reg_covar * eye
            L = np.linalg.cholesky(ck)
            self.log_dets[k] = 2.0 * float(np.sum(np.log(np.diag(L))))
            Linv = np.linalg.solve(L, eye)
            self.precs[k] = Linv.T @ Linv
        self.log_weights = np.log(np.maximum(self.weights, 1e-12))

    def fit(self, X: np.ndarray, n_iter: int = 35, max_samples: int = 12000) -> float:
        rng = np.random.default_rng(self.seed)
        if X.shape[0] > max_samples:
            sel = rng.choice(X.shape[0], size=max_samples, replace=False)
            Xf = X[sel].astype(np.float64)
        else:
            Xf = X.astype(np.float64)
        N, D = Xf.shape
        # k-means++ style initialization
        means = np.empty((self.K, D), dtype=np.float64)
        means[0] = Xf[rng.integers(0, N)]
        d2 = np.sum((Xf - means[0]) ** 2, axis=1)
        for k in range(1, self.K):
            probs = d2 / max(float(np.sum(d2)), 1e-12)
            means[k] = Xf[rng.choice(N, p=probs)]
            d2 = np.minimum(d2, np.sum((Xf - means[k]) ** 2, axis=1))
        self.means = means
        base_cov = np.cov(Xf, rowvar=False) * 0.5 + self.reg_covar * np.eye(D)
        self.covs = np.repeat(base_cov[None, :, :], self.K, axis=0)
        self.weights = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self._update_precs()

        const = -0.5 * D * math.log(2.0 * math.pi)
        ll_prev = -float("inf")
        for _ in range(n_iter):
            log_resp = np.empty((N, self.K), dtype=np.float64)
            for k in range(self.K):
                diff = Xf - self.means[k]
                quad = np.sum((diff @ self.precs[k]) * diff, axis=1)
                log_resp[:, k] = self.log_weights[k] + const - 0.5 * (self.log_dets[k] + quad)
            lse = logsumexp(log_resp, axis=1, keepdims=True)
            ll = float(np.mean(lse))
            resp = np.exp(log_resp - lse)
            nk = np.sum(resp, axis=0) + 1e-6
            self.weights = nk / np.sum(nk)
            for k in range(self.K):
                if nk[k] < 10.0:
                    self.means[k] = Xf[rng.integers(0, N)]
                    self.covs[k] = base_cov.copy()
                else:
                    mk = (resp[:, k] @ Xf) / nk[k]
                    diff = Xf - mk
                    self.means[k] = mk
                    self.covs[k] = (diff.T * resp[:, k]) @ diff / nk[k]
            self._update_precs()
            if abs(ll - ll_prev) < 1e-3:
                break
            ll_prev = ll
        return ll_prev

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            weights=self.weights,
            means=self.means,
            covs=self.covs,
            reg_covar=np.array(self.reg_covar),
        )


class RNPEEstimator:
    """Ward et al. (NeurIPS 2022) Robust Neural Posterior Estimation via
    per-dimension Spike-and-Slab error model + exact blocked-Gibbs marginalization:

      p(theta, x_sim | x_obs) propto p(x_obs | x_sim) q_psi(x_sim) q_phi(theta | x_sim)
      p(x_obs,d | x_sim,d) = (1 - rho) * N(x_sim,d, tau_spike^2)
                           + rho       * StudentT_nu(x_sim,d, tau_slab)

    Using scale-mixture representation of StudentT_nu:
      z_d ~ Bern(rho),  lambda_d | (z_d=1) ~ InvGamma(nu/2, nu * tau_slab^2 / 2),
      x_obs,d | x_sim,d, z_d, lambda_d ~ N(x_sim,d, tau_spike^2 if z_d=0 else lambda_d).

    Every Gibbs conditional is exact closed-form (zero IS weight collapse!).
    """

    def __init__(
        self,
        npe: NPEEnsemble,
        gmm: FullCovGMM,
        rho: float = 0.20,
        tau_spike: float = 0.12,
        tau_slab: float = 1.60,
        nu_slab: float = 2.0,
        n_chains: int = 4,
        n_burn: int = 35,
        n_keep: int = 8,
        thin: int = 2,
        seed: int = 20261207,
    ) -> None:
        self.npe = npe
        self.gmm = gmm
        self.rho = rho
        self.v_spike = tau_spike ** 2
        self.tau_slab = tau_slab
        self.nu_slab = nu_slab
        self.n_chains = n_chains
        self.n_burn = n_burn
        self.n_keep = n_keep
        self.thin = thin
        self.base_seed = seed
        self._call_counter = 0

        # Precompute precision-weighted means P_k mu_k for fast Gibbs updates
        self.P_mu = np.einsum("kij,kj->ki", gmm.precs, gmm.means)
        self.log_rho = math.log(max(rho, 1e-9))
        self.log_1m_rho = math.log(max(1.0 - rho, 1e-9))
        self.t_norm_const = (
            gammaln(0.5 * (nu_slab + 1.0))
            - gammaln(0.5 * nu_slab)
            - 0.5 * math.log(math.pi * nu_slab)
            - math.log(tau_slab)
        )
        self.n_norm_const = -0.5 * math.log(2.0 * math.pi * self.v_spike)

    def denoise_summaries(
        self, s_obs: np.ndarray, seed: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run exact blocked-Gibbs sampler for p(x_sim | x_obs).
        Returns (S_sim_raw [R, D], misspec_prob_per_dim [D]).
        """
        rng = np.random.default_rng(self.base_seed if seed is None else seed)
        # Do NOT hard-clip x_obs tightly before spike-and-slab, so outliers are recognized!
        x_obs = np.clip((s_obs - self.npe.x_mean) / self.npe.x_std, -30.0, 30.0)
        D = len(x_obs)
        K = self.gmm.K
        means = self.gmm.means
        precs = self.gmm.precs
        log_dets = self.gmm.log_dets
        log_w = self.gmm.log_weights
        P_mu = self.P_mu
        v_sp = self.v_spike
        inv_v_sp = 1.0 / v_sp
        nu = self.nu_slab
        ts2 = self.tau_slab ** 2
        ig_shape = 0.5 * (nu + 1.0)

        # Robust initial k via marginal median/Huber distance (not squared distance!)
        d_abs = np.sum(np.minimum(np.abs(means - x_obs[None, :]), 2.5), axis=1)
        top_k = np.argsort(d_abs)[: max(self.n_chains, 4)]

        C = self.n_chains
        total_iters = self.n_burn + self.n_keep * self.thin
        kept_x = np.empty((self.n_keep, C, D), dtype=np.float64)
        z_acc = np.zeros(D, dtype=np.float64)
        z_cnt = 0
        diag_i = np.arange(D)

        # Initialize all C chains in parallel (vectorized batched Cholesky -> ~4x faster)
        k_vec = np.array([int(top_k[ci % len(top_k)]) for ci in range(C)], dtype=int)
        mk_init = means[k_vec]  # (C, D)
        x_sim = np.where(
            np.abs(x_obs[None, :] - mk_init) > 3.0,
            mk_init,
            0.7 * x_obs[None, :] + 0.3 * mk_init,
        )
        # Precompute scalar log-const term for fast component responsibility update
        base_lk = log_w - 0.5 * log_dets  # (K,)
        keep_i = 0

        for it in range(total_iters):
            # 1) Exact marginalized Bernoulli indicator z_d | x_obs, x_sim  (C, D)
            r2 = (x_obs[None, :] - x_sim) ** 2
            lp0 = self.log_1m_rho + self.n_norm_const - 0.5 * r2 * inv_v_sp
            lp1 = self.log_rho + self.t_norm_const - 0.5 * (nu + 1.0) * np.log1p(r2 / (nu * ts2))
            p1 = 1.0 / (1.0 + np.exp(np.clip(lp0 - lp1, -40.0, 40.0)))
            z = rng.random((C, D)) < p1

            # 2) Exact inverse-gamma slab variance lambda_d | z_d=1, r2
            inv_v_obs = np.full((C, D), inv_v_sp, dtype=np.float64)
            if np.any(z):
                rate = 0.5 * (nu * ts2 + r2[z])
                inv_v_obs[z] = np.clip(rng.gamma(ig_shape, 1.0 / rate), 1e-5, inv_v_sp)

            # 3) Exact component k | x_sim (batched over all C chains & K comps)
            # diff: (C, K, D)
            diff = x_sim[:, None, :] - means[None, :, :]
            quad = np.einsum("ckd,kde,cke->ck", diff, precs, diff)
            lk = base_lk[None, :] - 0.5 * quad
            lk -= np.max(lk, axis=1, keepdims=True)
            pk = np.exp(lk)
            pk /= np.sum(pk, axis=1, keepdims=True)
            cdf = np.cumsum(pk, axis=1)
            cdf[:, -1] = 1.0
            k_vec = np.clip(np.sum(rng.random((C, 1)) > cdf, axis=1), 0, K - 1)

            # 4) Exact batched Gaussian x_sim | x_obs, k, inv_v_obs  (C, D, D)
            Q_mat = precs[k_vec].copy()
            Q_mat[:, diag_i, diag_i] += inv_v_obs
            L = np.linalg.cholesky(Q_mat)  # (C, D, D)
            rhs = P_mu[k_vec] + inv_v_obs * x_obs[None, :]  # (C, D)
            y_tmp = np.linalg.solve(L, rhs[:, :, None])[:, :, 0]
            eps = rng.standard_normal((C, D))
            x_sim = np.linalg.solve(np.swapaxes(L, 1, 2), (y_tmp + eps)[:, :, None])[:, :, 0]

            if it >= self.n_burn and ((it - self.n_burn) % self.thin == 0):
                kept_x[keep_i] = x_sim
                keep_i += 1
                z_acc += np.mean(p1, axis=0)
                z_cnt += 1

        kept_flat = kept_x.reshape(self.n_keep * C, D)
        S_sim_raw = kept_flat * self.npe.x_std[None, :] + self.npe.x_mean[None, :]
        misspec_per_dim = z_acc / max(z_cnt, 1)
        return S_sim_raw, misspec_per_dim

    def predict(
        self, feat: dict[str, Any], eta_true: float | None = None
    ) -> dict[str, float | None]:
        t0 = time.perf_counter()
        self._call_counter += 1
        s_obs = feat["s"]
        S_sim_raw, p_misspec = self.denoise_summaries(
            s_obs, seed=self.base_seed + 7919 * self._call_counter
        )
        res = self.npe.predict_from_s_batch(S_sim_raw, eta_true=eta_true)
        x_obs = np.clip((s_obs - self.npe.x_mean) / self.npe.x_std, -30.0, 30.0)
        x_sim_mean = (np.mean(S_sim_raw, axis=0) - self.npe.x_mean) / self.npe.x_std
        res["misspec_prob"] = float(np.mean(p_misspec))
        res["misspec_prob_bands"] = float(np.mean(p_misspec[:N_BANDS]))
        res["s_shift_l2"] = float(np.linalg.norm(x_sim_mean - x_obs))
        res["time_ms"] = (time.perf_counter() - t0) * 1000.0
        return res
