"""Route 1 v3 estimators:
  - Fast vectorized exact double-precision BayesStudentTSRv3 supporting:
      * a0_prior in {'gh_v1', 'gaussian', 'student_t', 'spike_slab', 'profile'}
      * configurable se_floor (0.15 for 1D M<=16 blocks; 0.0 for multi-block 2D RTM!)
      * optional Empirical-Bayes residual MAD variance inflation (eb_scale=True for 2D RTM
        so coherent stratigraphic notches are properly accounted for without a 1D magic floor!)
  - predict_huber_quad_sr_v3 with configurable se_floor
  - compute_2d_calibrated_gate: conservative max(se_jk, se_freq_eb) + Student-t_{df} Hard95 gate
  - Read-only re-exports of PrecisionMDN, NPEEnsemble, FullCovGMM, RNPEEstimator, OLS_SR, Repo_SR
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp
from scipy.stats import norm, t as student_t

_THIS_DIR = Path(__file__).resolve().parent
_V2_SCRIPTS = _THIS_DIR.parent.parent / "bayes_q_rtm_coupling_20261207" / "scripts"
if str(_V2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_V2_SCRIPTS))

from estimators_v2 import (  # noqa: E402, F401
    FullCovGMM,
    NPEEnsemble,
    PrecisionMDN,
    RNPEEstimator,
    _grid_prob_gt,
    _normal_nll,
    _trunc_norm_prob_gt,
    _weighted_quantile_1d,
    predict_huber_quad_sr,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core_v3 import (  # noqa: E402
    BAND_CENTERS_HZ,
    BEND_F0_HZ,
    C2_MAX,
    C2_MIN,
    ETA_MAX,
    ETA_MIN,
    ETA_NULL_MIN_V2,
    TAU_REF_BEND_S,
    _weighted_time_slope,
    atten_rate_exact,
    weighted_median_1d,
)

# All 17 zero-omission WP-1 frontend methods (v1 + v2 frozen baselines + v3 fixes)
FRONTEND_METHODS_V3: tuple[str, ...] = (
    # Classical 1-param baselines
    "OLS_SR",
    "Repo_SR",
    # Frozen v1 baselines (OOB noise, tight a0=0.35)
    "Huber_Quad_SR_v1",
    "Bayes_StudentT_SR_v1",
    "NPE_DR_v1",
    "RNPE_DR_v1",
    # Frozen v2 baselines (inband <=56Hz noise, wide a0=2.0 / centered dalpha)
    "Bayes_StudentT_SR_v2",
    "NPE_DR_v2",
    "RNPE_DR_v2",
    # v3 classical baselines (Fix-A cliff-aware noise + Fix-B intercept priors)
    "Huber_Quad_SR_v3_tight",
    "Bayes_StudentT_SR_v3_tight",
    "Bayes_StudentT_SR_v3_ht",
    "Bayes_StudentT_SR_v3_ss",
    # v3 neural estimators (Fix-A noise + Fix-B uncentered alpha_b + bw_shift + mixture gain)
    "NPE_Clean_v3",
    "RNPE_Clean_v3",
    "NPE_DR_v3",
    "RNPE_DR_v3",
)


def predict_huber_quad_sr_v3(
    feat: dict[str, Any],
    eta_true: float | None = None,
    sig_a0_prior: float = 0.45,
    a0_bound: float = 2.5,
    sig_c2_prior: float = 1.25,
    se_floor: float = 0.15,
) -> dict[str, float | None]:
    """Huber joint regression for (a0, eta, c2_1e3) with explicit scale-aware se_floor
    (fixes hardcoded estimators_v2.py:304 se_floor=0.15 cross-scale mismatch on 2D RTM).
    """
    t0 = time.perf_counter()
    alpha = np.asarray(feat["alpha_b"], dtype=np.float64)
    fb = np.asarray(feat.get("band_centers_hz", BAND_CENTERS_HZ), dtype=np.float64)
    nb = len(fb)
    se_b = np.maximum(np.asarray(feat["se_alpha_b"], dtype=np.float64), max(float(se_floor), 1e-4))
    inv_s = 1.0 / se_b

    phi_eta = (math.pi / 1000.0) * fb
    phi_c2 = -(1e-3 / TAU_REF_BEND_S) * (np.maximum(fb - BEND_F0_HZ, 0.0) ** 2)
    a0_init = (
        float(np.clip(weighted_median_1d(alpha, inv_s ** 2) - 0.5, -a0_bound + 0.1, a0_bound - 0.1))
        if sig_a0_prior > 1.0
        else 0.0
    )

    def res_fn(p: np.ndarray) -> np.ndarray:
        pred = p[0] + atten_rate_exact(fb, p[1], p[2])
        r_data = (pred - alpha) * inv_s
        r_reg = np.array([p[0] / sig_a0_prior, p[2] / sig_c2_prior], dtype=np.float64)
        return np.concatenate([r_data, r_reg])

    sol = least_squares(
        res_fn,
        np.array([a0_init, 10.0, 0.0]),
        bounds=([-a0_bound, ETA_MIN, C2_MIN], [a0_bound, ETA_MAX, C2_MAX]),
        loss="huber",
        f_scale=1.345,
        max_nfev=80,
    )
    a0_hat, eta_hat, c2_hat = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    J = sol.jac

    pred = a0_hat + atten_rate_exact(fb, eta_hat, c2_hat)
    r_data = (pred - alpha) * inv_s
    mad = float(np.median(np.abs(r_data))) * 1.4826
    scale_inf = max(mad, 1.0)
    JtJ = J.T @ J + np.diag([1e-4, 1e-4, 1e-3])
    cov_gn = (scale_inf ** 2) * np.linalg.inv(JtJ)
    min_var = 0.5 if se_floor >= 0.05 else 1e-4
    se_eta_gn = math.sqrt(max(float(cov_gn[1, 1]), min_var))
    se_c2_gn = math.sqrt(max(float(cov_gn[2, 2]), 0.02 if se_floor >= 0.05 else 1e-4))

    X_des = np.column_stack([np.ones(nb), phi_eta, phi_c2])
    rw = np.where(np.abs(r_data) <= 1.345, 1.0, 1.345 / np.maximum(np.abs(r_data), 1e-6))
    W_diag = rw * (inv_s ** 2)
    H_mat = X_des.T @ (W_diag[:, None] * X_des) + np.diag([sig_a0_prior ** -2, 1e-5, sig_c2_prior ** -2])
    H_inv = np.linalg.inv(H_mat)

    M = int(feat.get("M", 1))
    alpha_blk = feat.get("alpha_b_blocks")
    if alpha_blk is not None and alpha_blk.shape[0] >= 3:
        kb = alpha_blk.shape[0]
        a_all = np.mean(alpha_blk, axis=0)
        a_jk = (kb * a_all[None, :] - alpha_blk) / (kb - 1.0)
        dp = (H_inv @ (X_des.T @ (W_diag[:, None] * (a_jk - a_all[None, :]).T))).T
        se_eta_jk = math.sqrt(((kb - 1.0) / kb) * float(np.sum((dp[:, 1] - np.mean(dp[:, 1])) ** 2)))
        se_c2_jk = math.sqrt(((kb - 1.0) / kb) * float(np.sum((dp[:, 2] - np.mean(dp[:, 2])) ** 2)))
        se_eta = max(se_eta_gn, se_eta_jk)
        se_c2 = max(se_c2_gn, se_c2_jk)
    elif M >= 4 and "P_wb_tr" in feat:
        P_wb = feat["P_wb"]
        P_wb_tr = feat["P_wb_tr"]
        u_wb = feat["u_wb"]
        tau_w = feat["tau_w"]
        N0_col = feat["N0_w"][:, None]
        P_jk = (M * P_wb[None, :, :] - P_wb_tr) / (M - 1.0)
        L_jk = np.log(np.maximum(P_jk - 0.85 * N0_col[None, :, :], 0.10 * N0_col[None, :, :]))
        a_jk = _weighted_time_slope(L_jk, u_wb[None, :, :], tau_w[None, :, None])
        dp = (H_inv @ (X_des.T @ (W_diag[:, None] * (a_jk - alpha[None, :]).T))).T
        se_eta_jk = math.sqrt(((M - 1.0) / M) * float(np.sum((dp[:, 1] - np.mean(dp[:, 1])) ** 2)))
        se_c2_jk = math.sqrt(((M - 1.0) / M) * float(np.sum((dp[:, 2] - np.mean(dp[:, 2])) ** 2)))
        se_eta = max(math.sqrt(0.5 * se_eta_gn ** 2 + 0.5 * se_eta_jk ** 2), 0.85 * se_eta_gn)
        se_c2 = max(se_c2_gn, se_c2_jk)
    else:
        se_eta, se_c2 = se_eta_gn, se_c2_gn

    se_eta = float(min(se_eta, 35.0))
    se_c2 = float(min(se_c2, 2.0))
    p_lin = H_inv @ (X_des.T @ (W_diag * alpha))
    eta_unc = float(p_lin[1]) if eta_hat <= 0.5 else eta_hat
    p_act = (
        _trunc_norm_prob_gt(eta_unc, se_eta, ETA_NULL_MIN_V2)
        if eta_hat > 0.5
        else float(1.0 - norm.cdf((ETA_NULL_MIN_V2 - eta_unc) / max(se_eta, 0.05)))
    )
    return {
        "eta_hat": eta_hat,
        "a0_hat": a0_hat,
        "sigma_eta": se_eta,
        "c2_hat": c2_hat,
        "sigma_c2": se_c2,
        "ci90_lo": float(np.clip(eta_hat - 1.64485 * se_eta, ETA_MIN, ETA_MAX)),
        "ci90_hi": float(np.clip(eta_hat + 1.64485 * se_eta, ETA_MIN, ETA_MAX)),
        "ci50_lo": float(np.clip(eta_hat - 0.67449 * se_eta, ETA_MIN, ETA_MAX)),
        "ci50_hi": float(np.clip(eta_hat + 0.67449 * se_eta, ETA_MIN, ETA_MAX)),
        "p_act_1p5": float(np.clip(p_act, 0.0, 1.0)),
        "nll_eta": _normal_nll(eta_true, eta_hat, se_eta),
        "misspec_prob": None,
        "s_shift_l2": None,
        "scale_eb": float(scale_inf),
        "time_ms": (time.perf_counter() - t0) * 1000.0,
    }


class BayesStudentTSRv3:
    """Fast vectorized exact double-precision Bayesian Student-t posterior over (eta, c2_1e3)
    marginalizing (or profiling) frequency-independent intercept a0.

    Upgrades over estimators_v2.BayesStudentTSR:
      1. Eliminates inner Python band loops via vectorized chunked NumPy (exact <1e-13 parity).
      2. Adds 'spike_slab' intercept prior: (1-pi)*N(0, s_spike^2) + pi*N(0, s_slab^2).
      3. Configurable se_floor (default 0.15 for 1D M<=16 blocks; pass se_floor=0.0 for 2D RTM!).
      4. Optional eb_scale=True: 1-pass Empirical-Bayes residual MAD inflation s_eb = max(MAD, 1.0)
         so coherent across-frequency stratigraphic notches cannot produce overconfident 2D posteriors.
    """

    def __init__(
        self,
        n_eta: int = 91,
        n_c2: int = 71,
        nu: float = 3.0,
        a0_prior: str = "gh_v1",
        sigma_a0: float = 0.35,
        n_a0: int = 41,
        a0_half_span: float = 4.0,
        ss_pi: float = 0.15,
        ss_spike: float = 0.25,
        ss_slab: float = 1.50,
        band_centers_hz: np.ndarray | None = None,
        fixed_c2_zero: bool = False,
        se_floor: float = 0.15,
        eb_scale: bool = False,
    ) -> None:
        self.eta_grid = np.linspace(ETA_MIN, ETA_MAX, n_eta, dtype=np.float64)
        self.d_eta = float(self.eta_grid[1] - self.eta_grid[0])
        self.fixed_c2_zero = bool(fixed_c2_zero)
        self.c2_grid = (
            np.array([0.0], dtype=np.float64)
            if self.fixed_c2_zero
            else np.linspace(C2_MIN, C2_MAX, n_c2, dtype=np.float64)
        )
        self.nu = float(nu)
        self.a0_prior = a0_prior
        self.sigma_a0 = float(sigma_a0)
        self.n_a0 = int(n_a0)
        self.a0_half_span = float(a0_half_span)
        self.ss_pi = float(ss_pi)
        self.ss_spike = float(ss_spike)
        self.ss_slab = float(ss_slab)
        self.se_floor = max(float(se_floor), 1e-4)
        self.eb_scale = bool(eb_scale)
        self.fb = (
            BAND_CENTERS_HZ.copy()
            if band_centers_hz is None
            else np.asarray(band_centers_hz, dtype=np.float64).ravel()
        )

        # Matched prior on (eta, c2)
        p_eta = 0.90 / (ETA_MAX - ETA_MIN) + np.where(self.eta_grid <= 2.0, 0.10 / 2.0, 0.0)
        p_eta /= np.sum(p_eta)
        if self.fixed_c2_zero:
            p_c2 = np.array([1.0], dtype=np.float64)
        else:
            p_c2 = 0.75 / (C2_MAX - C2_MIN) + 0.25 * norm.pdf(self.c2_grid, 0.0, 0.08)
            p_c2 /= np.sum(p_c2)
        self.log_prior = np.log(p_eta[:, None]) + np.log(p_c2[None, :])

        EE = self.eta_grid[:, None, None]
        CC = self.c2_grid[None, :, None]
        FF = self.fb[None, None, :]
        # Flatten (ne*nc, nb) for cache-friendly BLAS-speed NumPy evaluation
        self.alpha_table = atten_rate_exact(FF, EE, CC)  # (ne, nc, nb)
        self.ne, self.nc, self.nb = self.alpha_table.shape
        self._at_flat = np.ascontiguousarray(self.alpha_table.reshape(self.ne * self.nc, self.nb))

        if a0_prior == "gh_v1":
            gh_x, gh_w = np.polynomial.hermite.hermgauss(7)
            self.a0_offsets = self.sigma_a0 * math.sqrt(2.0) * gh_x
            self.log_a0_w_fixed = np.log(gh_w / math.sqrt(math.pi))
        else:
            self.a0_offsets = np.linspace(-self.a0_half_span, self.a0_half_span, self.n_a0, dtype=np.float64)
            self.log_a0_w_fixed = None

    def _build_a0_nodes(self, alpha_obs: np.ndarray, se_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.a0_prior == "gh_v1":
            return self.a0_offsets, self.log_a0_w_fixed
        inv_v = 1.0 / (se_b ** 2)
        a0_c = weighted_median_1d(alpha_obs - 0.03 * self.fb, inv_v)
        a0_c = float(np.clip(a0_c, -12.0, 12.0))
        a0_nodes = a0_c + self.a0_offsets
        if self.a0_prior == "gaussian":
            if not np.isfinite(self.sigma_a0) or self.sigma_a0 > 1e4:
                lw = np.zeros_like(a0_nodes)
            else:
                lw = -0.5 * (a0_nodes / self.sigma_a0) ** 2
            return a0_nodes, lw - logsumexp(lw)
        if self.a0_prior == "student_t":
            nu_a = 2.0
            lw = -0.5 * (nu_a + 1.0) * np.log1p((a0_nodes / self.sigma_a0) ** 2 / nu_a)
            return a0_nodes, lw - logsumexp(lw)
        if self.a0_prior == "spike_slab":
            l1 = math.log(1.0 - self.ss_pi) - math.log(self.ss_spike) - 0.5 * (a0_nodes / self.ss_spike) ** 2
            l2 = math.log(self.ss_pi) - math.log(self.ss_slab) - 0.5 * (a0_nodes / self.ss_slab) ** 2
            lw = np.logaddexp(l1, l2)
            return a0_nodes, lw - logsumexp(lw)
        if self.a0_prior == "profile":
            return a0_nodes, np.zeros_like(a0_nodes)
        raise ValueError(f"Unknown a0_prior: {self.a0_prior}")

    def _eval_posterior(
        self, alpha_obs: np.ndarray, se_b: np.ndarray, a0_nodes: np.ndarray, log_w_a0: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[int, int, float]]:
        t_scale = 0.85 * se_b
        nu = self.nu
        coef = -0.5 * (nu + 1.0)
        inv_nu_s2 = 1.0 / (nu * (t_scale ** 2))  # (nb,)
        na = len(a0_nodes)
        ng = self.ne * self.nc
        base_diff = alpha_obs[None, :] - self._at_flat  # (ng, nb)

        # Chunk over a0_nodes so peak temp array stays <= ~4 MB (L3 cache friendly!)
        chunk = max(1, min(na, 8))
        if self.a0_prior == "profile":
            ll_marg = np.full(ng, -np.inf, dtype=np.float64)
            a0_best = np.zeros(ng, dtype=np.float64)
            for s0 in range(0, na, chunk):
                ac = a0_nodes[s0 : s0 + chunk]  # (c,)
                r = base_diff[None, :, :] - ac[:, None, None]  # (c, ng, nb)
                ll = coef * np.sum(np.log1p((r * r) * inv_nu_s2[None, None, :]), axis=2)  # (c, ng)
                idx = np.argmax(ll, axis=0)
                mx = ll[idx, np.arange(ng)]
                better = mx > ll_marg
                ll_marg = np.where(better, mx, ll_marg)
                a0_best = np.where(better, ac[idx], a0_best)
            ll_marg_2d = ll_marg.reshape(self.ne, self.nc)
            a0_cond_2d = a0_best.reshape(self.ne, self.nc)
        else:
            log_a_stack = np.empty((na, ng), dtype=np.float64)
            for s0 in range(0, na, chunk):
                ac = a0_nodes[s0 : s0 + chunk]
                lwc = log_w_a0[s0 : s0 + chunk]
                r = base_diff[None, :, :] - ac[:, None, None]
                log_a_stack[s0 : s0 + chunk] = lwc[:, None] + coef * np.sum(
                    np.log1p((r * r) * inv_nu_s2[None, None, :]), axis=2
                )
            ll_max = np.max(log_a_stack, axis=0)
            w_exp = np.exp(log_a_stack - ll_max[None, :])
            sum_w = np.sum(w_exp, axis=0)
            ll_marg_2d = (ll_max + np.log(sum_w)).reshape(self.ne, self.nc)
            a0_cond_2d = ((a0_nodes @ w_exp) / np.maximum(sum_w, 1e-30)).reshape(self.ne, self.nc)

        log_post = self.log_prior + ll_marg_2d
        log_post -= logsumexp(log_post)
        post = np.exp(log_post)
        a0_hat = float(np.sum(post * a0_cond_2d))
        map_flat = int(np.argmax(log_post))
        ie, ic = divmod(map_flat, self.nc)
        return post, a0_hat, (ie, ic, float(a0_cond_2d[ie, ic]))

    def predict(
        self,
        feat: dict[str, Any],
        eta_true: float | None = None,
        return_posterior: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        alpha_obs = np.asarray(feat["alpha_b"], dtype=np.float64)
        se_b = np.maximum(np.asarray(feat["se_alpha_b"], dtype=np.float64), self.se_floor)
        assert len(alpha_obs) == self.nb, f"Band count mismatch: {len(alpha_obs)} vs {self.nb}"

        a0_nodes, log_w_a0 = self._build_a0_nodes(alpha_obs, se_b)
        post, a0_hat, (ie_m, ic_m, a0_m) = self._eval_posterior(alpha_obs, se_b, a0_nodes, log_w_a0)

        scale_eb = 1.0
        if self.eb_scale:
            # 1-pass Empirical-Bayes dispersion inflation accounting for coherent across-frequency
            # stratigraphic notches (never shrinks below 1.0; finite-df correction sqrt(nb/(nb-p))).
            p_dim = 2 if self.fixed_c2_zero else 3
            pred_map = a0_m + self.alpha_table[ie_m, ic_m, :]
            z_res = (alpha_obs - pred_map) / se_b
            dof_fac = math.sqrt(self.nb / max(self.nb - p_dim, 1))
            mad_z = 1.4826 * float(np.median(np.abs(z_res))) * dof_fac
            # Also compare Huberized RMS (protects when <=2 bands are outliers, catches global dispersion)
            z_clip = np.clip(z_res, -2.5, 2.5)
            hrms_z = math.sqrt(float(np.mean(z_clip ** 2))) * dof_fac
            scale_eb = max(mad_z, hrms_z, 1.0)
            if scale_eb > 1.001:
                se_eb = se_b * scale_eb
                post, a0_hat, _ = self._eval_posterior(alpha_obs, se_eb, a0_nodes, log_w_a0)

        p_eta = np.sum(post, axis=1)
        p_eta /= np.sum(p_eta)
        p_c2 = np.sum(post, axis=0)
        p_c2 /= np.sum(p_c2)

        eta_hat = float(np.sum(p_eta * self.eta_grid))
        sig_eta = math.sqrt(max(float(np.sum(p_eta * (self.eta_grid - eta_hat) ** 2)), 1e-6))
        c2_hat = float(np.sum(p_c2 * self.c2_grid))
        sig_c2 = (
            0.0
            if self.fixed_c2_zero
            else math.sqrt(max(float(np.sum(p_c2 * (self.c2_grid - c2_hat) ** 2)), 1e-8))
        )
        q05, q25, q75, q95 = _weighted_quantile_1d(self.eta_grid, p_eta, (0.05, 0.25, 0.75, 0.95))
        p_act = _grid_prob_gt(self.eta_grid, p_eta, ETA_NULL_MIN_V2)

        nll = None
        if eta_true is not None and np.isfinite(eta_true):
            dens = float(np.interp(eta_true, self.eta_grid, p_eta)) / self.d_eta
            nll = float(min(-math.log(max(dens, 1e-12)), 50.0))

        out: dict[str, Any] = {
            "eta_hat": eta_hat,
            "a0_hat": a0_hat,
            "sigma_eta": sig_eta,
            "c2_hat": c2_hat,
            "sigma_c2": sig_c2,
            "ci90_lo": q05,
            "ci90_hi": q95,
            "ci50_lo": q25,
            "ci50_hi": q75,
            "p_act_1p5": p_act,
            "nll_eta": nll,
            "misspec_prob": None,
            "s_shift_l2": None,
            "scale_eb": float(scale_eb),
            "time_ms": (time.perf_counter() - t0) * 1000.0,
        }
        if return_posterior:
            out["p_eta"] = p_eta
            out["p_c2"] = p_c2
        return out


def compute_2d_calibrated_gate(
    eta_hat: float,
    se_freq_eb: float,
    se_jk: float,
    K_blk: int,
    n_bands: int,
    n_params: int,
    eta_min: float = ETA_NULL_MIN_V2,
) -> dict[str, Any]:
    """Scale-aware 2D RTM null-hypothesis gate combining across-space block jackknife
    and Empirical-Bayes across-frequency dispersion without any 1D hardcoded se_floor=0.15.
    """
    se_cal = max(float(se_jk), float(se_freq_eb), 1e-4)
    df = max(min(int(K_blk) - 1, int(n_bands) - int(n_params)), 1)
    t_stat = (float(eta_hat) - float(eta_min)) / se_cal
    p_act_2d = float(student_t.cdf(t_stat, df=df))
    z_snr0 = float(eta_hat) / se_cal
    t90 = float(student_t.ppf(0.95, df=df))
    return {
        "se_cal_eta": se_cal,
        "df": df,
        "t_stat_vs_eta_min": t_stat,
        "z_snr_vs_zero": z_snr0,
        "p_act_2d_t": p_act_2d,
        "hard90_active_2d": bool(p_act_2d >= 0.90),
        "hard95_active_2d": bool(p_act_2d >= 0.95),
        "ci90_cal_eta": [
            float(max(ETA_MIN, eta_hat - t90 * se_cal)),
            float(min(ETA_MAX, eta_hat + t90 * se_cal)),
        ],
    }
