"""WP-2 Bridge: Run exact frozen WP-1 v2 Python estimators on seq079 imaging-domain
background R0 spectra (strictly masked >= 300 m from F-5 and F-14), perform quantitative
H1/H2/H3 AIC/RSS/R^2 decomposition of P1_G5 overshoot, and build wp2_coupling_manifest.json
combining Source 1 (external 3D Volve T5a-T5d + historical CW-BOSR/VSP) and Source 2 (seq079 self).
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from estimators_v2 import (
    BayesStudentTSR,
    FullCovGMM,
    NPEEnsemble,
    RNPEEstimator,
    predict_huber_quad_sr,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core_v2 import (
    BAND_CENTERS_HZ,
    BAND_EDGES_HZ,
    BEND_F0_HZ,
    C2_MAX,
    C2_MIN,
    ETA_MAX,
    ETA_MIN,
    ETA_NULL_MIN_V2,
    N_BANDS,
    SNR_CAP_V2,
    SUMMARY_DIM,
    TAU_REF_BEND_S,
    _huber_line_slope,
    atten_rate_exact,
    eta_to_q_logstd,
    weighted_median_1d,
)

ROOT = Path(__file__).resolve().parent.parent


def _fit_h1_h2_models(f: np.ndarray, alpha: np.ndarray, se: np.ndarray) -> dict[str, Any]:
    """Compare H1 (linear const-Q: a0 + pi*f*eta/1000) vs H2 (quadratic bent: + c2 term)
    using weighted RSS, R^2, AIC, and AICc on imaging-domain attenuation rate alpha(f) [s^-1].
    Also reports unconstrained polynomial quadratic curvature (allowing c2 < 0 or > 0).
    """
    ok = np.isfinite(alpha) & np.isfinite(se) & (se > 0)
    f = f[ok]
    y = alpha[ok]
    s = np.maximum(se[ok], 0.05)
    w = 1.0 / (s ** 2)
    n = len(f)

    phi_eta = (math.pi / 1000.0) * f
    phi_c2 = -(1e-3 / TAU_REF_BEND_S) * (np.maximum(f - BEND_F0_HZ, 0.0) ** 2)

    # Null model H0 (flat a0 only, eta=0, c2=0)
    a0_0 = float(np.sum(w * y) / np.sum(w))
    rss_0 = float(np.sum(w * (y - a0_0) ** 2))
    tss_raw = float(np.sum((y - np.mean(y)) ** 2))

    # H1: constant-Q linear (k=2 params: a0, eta)
    X1 = np.column_stack([np.ones(n), phi_eta])
    p1 = np.linalg.lstsq(X1 * (1.0 / s)[:, None], y / s, rcond=None)[0]
    y1 = X1 @ p1
    rss_1 = float(np.sum(w * (y - y1) ** 2))
    r2_1 = 1.0 - float(np.sum((y - y1) ** 2)) / max(tss_raw, 1e-18)
    r2w_1 = 1.0 - rss_1 / max(rss_0, 1e-18)
    cov1 = np.linalg.inv(X1.T @ (w[:, None] * X1)) * max(rss_1 / max(n - 2, 1), 1.0)
    eta1_se = math.sqrt(max(float(cov1[1, 1]), 0.0))

    # H2_poly: unconstrained quadratic (k=3 params: a0, eta, c2_1e3)
    X2 = np.column_stack([np.ones(n), phi_eta, phi_c2])
    p2 = np.linalg.lstsq(X2 * (1.0 / s)[:, None], y / s, rcond=None)[0]
    y2 = X2 @ p2
    rss_2 = float(np.sum(w * (y - y2) ** 2))
    r2_2 = 1.0 - float(np.sum((y - y2) ** 2)) / max(tss_raw, 1e-18)
    r2w_2 = 1.0 - rss_2 / max(rss_0, 1e-18)
    cov2 = np.linalg.inv(X2.T @ (w[:, None] * X2) + np.diag([1e-9, 1e-9, 1e-9])) * max(rss_2 / max(n - 3, 1), 1.0)

    # H2_phys: passive-capped exact bent attenuation rate (eta >= 0, c2 in [-1.5, 2.0])
    def _res_phys(p: np.ndarray) -> np.ndarray:
        return (p[0] + atten_rate_exact(f, p[1], p[2]) - y) / s

    sol = least_squares(
        _res_phys,
        np.array([float(p1[0]), float(np.clip(p1[1], 0.1, 40.0)), 0.0]),
        bounds=([-10.0, ETA_MIN, C2_MIN], [10.0, ETA_MAX, C2_MAX]),
        max_nfev=200,
    )
    rss_2p = float(np.sum(sol.fun ** 2))

    # Gaussian profile AIC / AICc using variance-calibrated chi2
    def _aicc(rss: float, k: int) -> float:
        sig2 = max(rss / max(n, 1), 1e-12)
        aic = n * math.log(sig2) + 2.0 * k
        corr = (2.0 * k * (k + 1.0)) / max(n - k - 1.0, 1.0)
        return float(aic + corr)

    # Unweighted residual AICc for robustness against se scaling
    rss0_u = float(np.sum((y - np.mean(y)) ** 2))
    rss1_u = float(np.sum((y - y1) ** 2))
    rss2_u = float(np.sum((y - y2) ** 2))

    return {
        "n_freq": int(n),
        "f_min_hz": float(f.min()),
        "f_max_hz": float(f.max()),
        "H0_a0": a0_0,
        "H0_chi2": rss_0,
        "H1_a0": float(p1[0]),
        "H1_eta": float(p1[1]),
        "H1_eta_se": eta1_se,
        "H1_Q_eff": None if p1[1] <= 0.2 else float(1000.0 / p1[1]),
        "H1_chi2": rss_1,
        "H1_R2": float(r2_1),
        "H1_R2_weighted": float(r2w_1),
        "H1_AICc_w": _aicc(rss_1, 2),
        "H1_AICc_u": _aicc(rss1_u, 2),
        "H2_poly_a0": float(p2[0]),
        "H2_poly_eta": float(p2[1]),
        "H2_poly_eta_se": math.sqrt(max(float(cov2[1, 1]), 0.0)),
        "H2_poly_c2_1e3": float(p2[2]),
        "H2_poly_c2_se": math.sqrt(max(float(cov2[2, 2]), 0.0)),
        "H2_poly_Q_eff": None if p2[1] <= 0.2 else float(1000.0 / p2[1]),
        "H2_poly_chi2": rss_2,
        "H2_poly_R2": float(r2_2),
        "H2_poly_R2_weighted": float(r2w_2),
        "H2_poly_AICc_w": _aicc(rss_2, 3),
        "H2_poly_AICc_u": _aicc(rss2_u, 3),
        "delta_AICc_w_H2_minus_H1": _aicc(rss_2, 3) - _aicc(rss_1, 2),
        "delta_AICc_u_H2_minus_H1": _aicc(rss2_u, 3) - _aicc(rss1_u, 2),
        "frac_var_explained_H1": float(max(0.0, 1.0 - rss1_u / max(rss0_u, 1e-18))),
        "frac_var_added_by_H2": float(max(0.0, (rss1_u - rss2_u) / max(rss0_u, 1e-18))),
        "H2_phys_a0": float(sol.x[0]),
        "H2_phys_eta": float(sol.x[1]),
        "H2_phys_c2_1e3": float(sol.x[2]),
        "H2_phys_Q_eff": None if sol.x[1] <= 0.2 else float(1000.0 / sol.x[1]),
        "H2_phys_chi2": rss_2p,
    }


def _pack_band_alpha(
    freqs: np.ndarray,
    P_blk_win: np.ndarray,  # (K_blk, n_win, nf)
    tau_win: np.ndarray,    # (n_win,)
    snr_win: np.ndarray,    # (n_win, nf)
    band_edges: list[tuple[float, float]],
    mode: str = "2win",
) -> dict[str, Any]:
    """Compute band-averaged imaging attenuation rate alpha_b(f) [s^-1] & leave-one-block-out
    spatial jackknife SE across K_blk disjoint well-masked background blocks.
    """
    K_blk, n_win, _ = P_blk_win.shape
    nb = len(band_edges)
    fb = np.array([0.5 * (a + b) for a, b in band_edges], dtype=np.float64)
    P_bw = np.empty((K_blk, n_win, nb), dtype=np.float64)
    snr_bw = np.empty((n_win, nb), dtype=np.float64)
    for bi, (lo, hi) in enumerate(band_edges):
        m = (freqs >= lo) & (freqs < hi)
        if not np.any(m):
            m = np.argmin(np.abs(freqs - fb[bi]))
        P_bw[:, :, bi] = np.mean(P_blk_win[:, :, m], axis=-1)
        snr_bw[:, bi] = np.median(snr_win[:, m], axis=-1)

    P_pool = np.mean(P_bw, axis=0)  # (n_win, nb)

    def _slope_fn(P_w: np.ndarray) -> np.ndarray:
        L = np.log(np.maximum(P_w, 1e-30))
        if mode == "2win":
            # Exact anchor (idx 0) to reservoir (idx -1) differential log-ratio
            dtau = float(tau_win[-1] - tau_win[0])
            return -0.5 * (L[-1] - L[0]) / max(dtau, 1e-6)
        # 4-window weighted regression over tau_win
        t = tau_win[:, None]
        u = (snr_bw / (2.0 + snr_bw)) ** 2 + 1e-3
        sw = np.sum(u, axis=0, keepdims=True)
        tb = np.sum(u * t, axis=0, keepdims=True) / sw
        Lb = np.sum(u * L, axis=0, keepdims=True) / sw
        dt = t - tb
        return -0.5 * np.sum(u * dt * (L - Lb), axis=0) / (np.sum(u * dt * dt, axis=0) + 1e-6)

    alpha_pool = _slope_fn(P_pool)
    alpha_blk = np.vstack([_slope_fn(P_bw[k]) for k in range(K_blk)])
    # Leave-one-block-out spatial jackknife on pooled spectra (accounts for lateral correlation inside blocks!)
    alpha_jk = np.vstack([
        _slope_fn((K_blk * P_pool - P_bw[k]) / max(K_blk - 1, 1))
        for k in range(K_blk)
    ])
    se_jk = np.sqrt(
        ((K_blk - 1.0) / max(K_blk, 1)) * np.sum((alpha_jk - np.mean(alpha_jk, axis=0, keepdims=True)) ** 2, axis=0)
    )
    # Mild SNR-based floor so low-SNR band edges are properly downweighted
    snr_min_b = np.minimum(snr_bw[0], snr_bw[-1])
    se_floor = 0.08 * (1.0 + 1.0 / np.maximum(snr_min_b, 0.25))
    se_b = np.maximum(se_jk, se_floor)
    return {
        "band_centers_hz": fb,
        "alpha_b": alpha_pool,
        "alpha_b_blocks": alpha_blk,
        "alpha_b_jk": alpha_jk,
        "se_alpha_b": se_b,
        "snr_wb": snr_bw,
        "P_wb_pool": P_pool,
        "tau_w": tau_win,
        "K_blk": int(K_blk),
        "M": int(K_blk),
        "P_w_full": None,
    }


def _build_masked_rnpe_summary(
    freqs: np.ndarray,
    P_pool_win: np.ndarray,  # (n_win, nf)
    tau_win: np.ndarray,
    snr_win: np.ndarray,
    f_valid_max: float,
    mode: str = "2win",
) -> tuple[np.ndarray, np.ndarray]:
    """Map RTM band-limited attenuation rates onto the 20-D v2 summary space with an exact
    obs_mask indicating observed vs out-of-bandwidth coordinates for RNPE Gibbs marginalization.
    """
    s = np.full(SUMMARY_DIM, np.nan, dtype=np.float64)
    obs_mask = np.zeros(SUMMARY_DIM, dtype=bool)

    alpha_11 = np.full(N_BANDS, np.nan, dtype=np.float64)
    w_11 = np.zeros(N_BANDS, dtype=np.float64)
    snr_11 = np.zeros(N_BANDS, dtype=np.float64)
    for bi, (lo, hi) in enumerate(BAND_EDGES_HZ):
        if hi > f_valid_max + 0.5:
            continue
        m = (freqs >= lo) & (freqs < hi)
        if np.sum(m) < 2:
            continue
        pw = np.mean(P_pool_win[:, m], axis=1)
        sw = np.median(snr_win[:, m], axis=1)
        L = np.log(np.maximum(pw, 1e-30))
        if mode == "2win":
            alpha_11[bi] = -0.5 * (L[-1] - L[0]) / max(float(tau_win[-1] - tau_win[0]), 1e-6)
        else:
            u = (sw / (2.0 + sw)) ** 2 + 1e-3
            tb = np.sum(u * tau_win) / np.sum(u)
            Lb = np.sum(u * L) / np.sum(u)
            dt = tau_win - tb
            alpha_11[bi] = -0.5 * np.sum(u * dt * (L - Lb)) / (np.sum(u * dt * dt) + 1e-6)
        snr_11[bi] = float(np.median(sw))
        w_11[bi] = max(snr_11[bi] / (1.0 + snr_11[bi]), 0.05)

    avail = np.isfinite(alpha_11)
    if np.sum(avail) >= 2:
        # Center on observed bands ONLY (shift invariant, note subtle offset between partial-band
        # median and full-band median -> we shift using observed linear extrapolation to f=30.5 Hz!)
        fa = BAND_CENTERS_HZ[avail]
        ya = alpha_11[avail]
        wa = w_11[avail]
        slope_loc = _huber_line_slope(fa, ya, wa, n_iter=6)
        # Estimate location at f_ref_mid = 30.5 Hz (typical median band of full [8..63] Hz)
        f_mid_obs = float(np.sum(wa * fa) / np.sum(wa))
        y_mid_obs = float(np.sum(wa * ya) / np.sum(wa))
        alpha_loc_est = y_mid_obs + slope_loc * (30.5 - f_mid_obs)
        for bi in np.where(avail)[0]:
            s[bi] = float(np.clip(alpha_11[bi] - alpha_loc_est, -15.0, 20.0))
            obs_mask[bi] = True

    # Low sub-band slope proxy (10.5 - 30.5 Hz) if at least 3 bands present
    low_av = avail[:5]
    if np.sum(low_av) >= 3:
        s[14] = float(
            np.clip(
                (1000.0 / math.pi)
                * _huber_line_slope(BAND_CENTERS_HZ[:5][low_av], alpha_11[:5][low_av], w_11[:5][low_av]),
                -80.0,
                150.0,
            )
        )
        obs_mask[14] = True

    # High sub-band slope proxy only if f_valid_max >= 38 Hz
    hi_av = avail[4:10]
    if f_valid_max >= 38.0 and np.sum(hi_av) >= 3:
        s[15] = float(
            np.clip(
                (1000.0 / math.pi)
                * _huber_line_slope(BAND_CENTERS_HZ[4:10][hi_av], alpha_11[4:10][hi_av], w_11[4:10][hi_av]),
                -80.0,
                150.0,
            )
        )
        obs_mask[15] = True

    # Mid-band SNR feature if available
    if np.any(avail[2:6]):
        s[17] = math.log1p(min(float(np.median(snr_11[2:6][avail[2:6]])), SNR_CAP_V2))
        obs_mask[17] = True

    # Leave fc_shallow/fc_shift/bw_shallow/bw_shift/log_snr_high/hf_depth_curv MASKED (NaN)
    # because RTM Helmholtz image spectra carry (2*pi*f)^2 weighting and truncated bandwidth!
    return s, obs_mask


def _run_all_estimators_on_rtm(
    feat: dict[str, Any],
    rnpe_v2: RNPEEstimator,
    s_rnpe: np.ndarray,
    obs_mask: np.ndarray,
) -> dict[str, Any]:
    fb = feat["band_centers_hz"]
    bay_v2 = BayesStudentTSR(n_eta=91, n_c2=71, nu=3.0, a0_prior="gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0, band_centers_hz=fb)
    bay_1p = BayesStudentTSR(n_eta=91, n_c2=1, nu=3.0, a0_prior="gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0, band_centers_hz=fb, fixed_c2_zero=True)

    raw_preds = {
        "OLS_SR": predict_ols_sr(feat, None),
        "Repo_SR": predict_repo_sr(feat, None),
        "Huber_Quad_SR_v2": predict_huber_quad_sr(feat, None, sig_a0_prior=10.0, a0_bound=6.0),
        "Bayes_StudentT_SR_v2": bay_v2.predict(feat, None),
        "Bayes_StudentT_SR_1p": bay_1p.predict(feat, None),
        "RNPE_DR_v2_masked": rnpe_v2.predict({"s": s_rnpe, "obs_mask": obs_mask}, None),
    }

    # Spatial leave-one-block-out jackknife for Bayes_StudentT_SR_v2 point stability
    a_jk = feat["alpha_b_jk"]
    K_blk = a_jk.shape[0]
    jk_etas = []
    for k in range(K_blk):
        fk = dict(feat)
        fk["alpha_b"] = a_jk[k]
        jk_etas.append(float(bay_v2.predict(fk, None)["eta_hat"]))
    jk_etas_arr = np.asarray(jk_etas, dtype=np.float64)
    bay_jk_se = math.sqrt(((K_blk - 1.0) / K_blk) * float(np.sum((jk_etas_arr - np.mean(jk_etas_arr)) ** 2)))

    out: dict[str, Any] = {}
    for m, p in raw_preds.items():
        eh = float(p["eta_hat"])
        se = float(p["sigma_eta"])
        c2h = float(p.get("c2_hat", 0.0) or 0.0)
        sc2 = float(p.get("sigma_c2", 0.0) or 0.0)
        c2g = max(c2h - 0.5 * sc2, 0.0)
        qh, slq = eta_to_q_logstd(eh, se, eta_null_thr=0.5)
        pa = float(p["p_act_1p5"])
        entry: dict[str, Any] = {
            "eta_hat": eh,
            "sigma_eta": se,
            "Q_hat": 1e9 if not np.isfinite(qh) else float(qh),
            "Q_hat_display": None if not np.isfinite(qh) else float(qh),
            "sigma_lnQ": float(slq),
            "c2_hat_1e3": c2h,
            "sigma_c2_1e3": sc2,
            "c2_guard_1e3": float(c2g),
            "ci90_eta": [float(p["ci90_lo"]), float(p["ci90_hi"])],
            "p_act_1p5": pa,
            "hard90_active": bool(pa >= 0.90),
            "hard95_active": bool(pa >= 0.95),
            "misspec_prob": p.get("misspec_prob"),
        }
        if m == "Bayes_StudentT_SR_v2":
            entry["spatial_jk_se_eta"] = float(bay_jk_se)
            entry["spatial_jk_ci90_eta"] = [
                float(max(0.0, eh - 1.64485 * bay_jk_se)),
                float(min(ETA_MAX, eh + 1.64485 * bay_jk_se)),
            ]
            entry["a0_hat"] = float(p.get("a0_hat", 0.0))
        if m == "RNPE_DR_v2_masked":
            entry["n_obs_coords"] = int(np.sum(obs_mask))
            entry["obs_coords"] = [int(i) for i in np.where(obs_mask)[0]]
        out[m] = entry
    return out


def main() -> None:
    spec_path = ROOT / "results" / "rtm_bg_spectra.json"
    t5_path = ROOT / "results" / "wp1_t5_coupling_inputs.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    t5 = json.loads(t5_path.read_text(encoding="utf-8"))

    # Safety assertion: strictly zero well leakage (>= 300 m exclusion verified from JSON!)
    for ds_key in ("volve25", "volve45"):
        wm = spec[ds_key]["well_exclusion"]
        assert wm["min_dist_F5_m"] >= 300.0 - 1e-6, f"{ds_key} F-5 exclusion violated: {wm['min_dist_F5_m']}"
        assert wm["min_dist_F14_m"] >= 300.0 - 1e-6, f"{ds_key} F-14 exclusion violated: {wm['min_dist_F14_m']}"

    npe_dr_v2 = NPEEnsemble.load(str(ROOT / "checkpoints" / "npe_dr_v2_ensemble.npz"))
    gmm_dr_v2 = FullCovGMM.load(str(ROOT / "checkpoints" / "gmm_dr_v2.npz"))
    rnpe_v2 = RNPEEstimator(
        npe_dr_v2, gmm_dr_v2, rho=0.20, tau_spike=0.16, tau_slab=2.00, nu_slab=2.0,
        n_chains=6, n_burn=48, n_keep=16, thin=2, seed=20261207 + 5555,
    )

    manifest: dict[str, Any] = {
        "meta": {
            "project": "bayes_q_rtm_coupling_20261207",
            "eta_null_min_v2": ETA_NULL_MIN_V2,
            "well_exclusion_buffer_m": 300.0,
            "note": "Source 1 = external 3D Volve T5a-T5d (zero seq079 leakage). Source 2 = seq079 R0 background with F-5 & F-14 +-300 m strictly masked (zero well leakage).",
        },
        "source1_external_t5": t5,
        "source1_historical": {
            "CW_BOSR_F11A": {"Q_hat": 64.6, "sigma_lnQ": 0.447, "c2_guard_1e3": 0.0, "note": "64-CMP regional Rev2 (F-11A vel)"},
            "CW_BOSR_F1A": {"Q_hat": 90.1, "sigma_lnQ": 0.447, "c2_guard_1e3": 0.0, "note": "64-CMP regional Rev2 (F-1A vel)"},
            "VSP_F11A_Deep": {"Q_hat": 115.6, "sigma_lnQ": 0.30, "c2_guard_1e3": 0.0, "note": "VSP 15/9-F-11A harmonic 1.80-2.82 s"},
            "Baseline_Const120": {"Q_hat": 120.0, "sigma_lnQ": 0.447, "c2_guard_1e3": 0.0, "note": "Legacy constant-Q sediment model"},
        },
        "source2_seq079_self": {},
        "layerA_h1_h2_h3_diag": {},
    }

    configs = [
        ("volve25", "sb2", [(6.0 + 2.0 * k, 8.0 + 2.0 * k) for k in range(9)], 23.0),   # 9 bands: 6..24 Hz
        ("volve25", "str", [(6.0 + 2.0 * k, 8.0 + 2.0 * k) for k in range(9)], 23.0),
        ("volve45", "dsa", [(6.0 + 3.0 * k, 9.0 + 3.0 * k) for k in range(11)], 39.0),  # 11 bands: 6..39 Hz
        ("volve45", "sray", [(6.0 + 3.0 * k, 9.0 + 3.0 * k) for k in range(11)], 39.0),
    ]

    for ds_key, gn, b_edges, f_vmax in configs:
        ds = spec[ds_key]
        freqs = np.asarray(ds["f"], dtype=np.float64)
        gd = ds["geoms"][gn]
        P_blk_win = np.asarray(gd["P_blk_4win"], dtype=np.float64)  # (K_blk, 4, nf)
        tau_win = np.asarray(gd["tau_4win_s"], dtype=np.float64)    # (4,)
        snr_win = np.asarray(gd["snr_4win"], dtype=np.float64)      # (4, nf)
        P_pool_win = np.mean(P_blk_win, axis=0)

        tag = f"{ds_key}_{gn}"
        manifest["source2_seq079_self"][tag] = {}
        for wmode in ("2win", "4win"):
            feat = _pack_band_alpha(freqs, P_blk_win, tau_win, snr_win, b_edges, mode=wmode)
            s_r, om_r = _build_masked_rnpe_summary(freqs, P_pool_win, tau_win, snr_win, f_vmax, mode=wmode)
            est = _run_all_estimators_on_rtm(feat, rnpe_v2, s_r, om_r)
            manifest["source2_seq079_self"][tag][wmode] = {
                "tau_win_s": tau_win.tolist(),
                "dtau_anc_to_res_s": float(tau_win[-1] - tau_win[0]),
                "band_centers_hz": feat["band_centers_hz"].tolist(),
                "alpha_b": feat["alpha_b"].tolist(),
                "se_alpha_b": feat["se_alpha_b"].tolist(),
                "estimators": est,
            }
            b2 = est["Bayes_StudentT_SR_v2"]
            print(
                f"  [Src2 {tag:12s} {wmode}] dtau={tau_win[-1]-tau_win[0]:.3f}s | "
                f"BayT_v2: eta={b2['eta_hat']:.2f}+-{b2['sigma_eta']:.2f} (jk={b2['spatial_jk_se_eta']:.2f}) "
                f"Q={b2['Q_hat']:.1f}, sig_lnQ={b2['sigma_lnQ']:.3f}, c2={b2['c2_hat_1e3']:+.2f} "
                f"(guard={b2['c2_guard_1e3']:.2f}), p_act={b2['p_act_1p5']:.3f} | "
                f"OLS Q={est['OLS_SR']['Q_hat']:.1f} | RNPE_m Q={est['RNPE_DR_v2_masked']['Q_hat']:.1f}",
                flush=True,
            )

        # Layer A quantitative H1 / H2 / H3 hypothesis tests (full x in [-2500, 1500] AND bg-only!)
        diag_g: dict[str, Any] = {}
        f_fit_mask = (freqs >= 6.0) & (freqs <= f_vmax)
        f_sub = freqs[f_fit_mask]
        S_res_full = np.asarray(gd["S_full_res"], dtype=np.float64)
        S_anc_full = np.asarray(gd["S_full_anc_default"], dtype=np.float64)
        dtau_full = float(gd["dtau_full_anc_to_res_s"])
        alpha_full_raw = -np.log(np.maximum(S_res_full[f_fit_mask], 1e-30) / np.maximum(S_anc_full[f_fit_mask], 1e-30)) / max(dtau_full, 1e-6)
        # Band-level H1 vs H2 (avoids narrow-freq notch correlation)
        feat_2w = _pack_band_alpha(freqs, P_blk_win, tau_win, snr_win, b_edges, mode="2win")
        diag_g["band_bg_H1_vs_H2"] = _fit_h1_h2_models(
            feat_2w["band_centers_hz"], feat_2w["alpha_b"], feat_2w["se_alpha_b"]
        )
        diag_g["fine_full_H1_vs_H2"] = _fit_h1_h2_models(
            f_sub, alpha_full_raw, np.full_like(f_sub, 0.25)
        )

        # Sub-band linear slopes on R0_Eq (matching exact P1_G5 definition)
        W_psae = np.asarray(gd["W_psae1"], dtype=np.float64)
        S_eq = W_psae * S_res_full
        subbands = (
            [("low_6_14", 6.0, 14.0), ("high_14_24", 14.0, 24.0), ("full_6_23", 6.0, 23.0)]
            if ds_key == "volve25"
            else [("low_8_18", 8.0, 18.0), ("mid_18_28", 18.0, 28.0), ("high_28_40", 28.0, 40.0), ("full_6_38", 6.0, 38.0)]
        )
        sb_res = {}
        for sname, flo, fhi in subbands:
            sm = (freqs >= flo) & (freqs <= fhi)
            p_eq = np.polyfit(freqs[sm], np.log(np.maximum(S_eq[sm], 1e-30)), 1)
            p_r0 = np.polyfit(freqs[sm], np.log(np.maximum(S_res_full[sm], 1e-30)), 1)
            p_an = np.polyfit(freqs[sm], np.log(np.maximum(S_anc_full[sm], 1e-30)), 1)
            eta_eq = -float(p_eq[0]) * 1000.0 / (math.pi * max(dtau_full, 1e-6))
            sb_res[sname] = {
                "slope_R0_per_Hz": float(p_r0[0]),
                "slope_Anc_per_Hz": float(p_an[0]),
                "slope_R0_Eq_per_Hz": float(p_eq[0]),
                "eta_eff": float(eta_eq),
                "Q_eff": None if eta_eq <= 0.2 else float(1000.0 / eta_eq),
            }
        diag_g["subband_slopes"] = sb_res

        # H3: Multi-anchor sensitivity across 6 shallow anchor depth intervals
        anc_sens = {}
        slopes_h3, qeff_h3 = [], []
        for aname, ad in gd["anchor_sensitivity"].items():
            sa = np.asarray(ad["S_anc"], dtype=np.float64)
            dt_a = float(ad["dtau_to_res_s"])
            fa_m = (freqs >= 6.0) & (freqs <= (22.0 if ds_key == "volve25" else 38.0))
            pa1 = np.polyfit(freqs[fa_m], np.log(np.maximum(sa[fa_m], 1e-30)), 1)
            f_mid = 14.5 if ds_key == "volve25" else 25.0
            weq_a = np.exp(-pa1[0] * (freqs - f_mid))
            seq_a = weq_a * S_res_full
            pr = np.polyfit(freqs[f_fit_mask], np.log(np.maximum(seq_a[f_fit_mask], 1e-30)), 1)
            eta_a = -float(pr[0]) * 1000.0 / (math.pi * max(dt_a, 1e-6))
            qa = None if eta_a <= 0.2 else float(1000.0 / eta_a)
            # Also de-w^2 PSAE check
            sa_nw2 = sa / ((freqs / f_mid) ** 2)
            paw = np.polyfit(freqs[fa_m], np.log(np.maximum(sa_nw2[fa_m], 1e-30)), 1)
            weq_w = np.exp(-paw[0] * (freqs - f_mid)) / ((freqs / f_mid) ** 2)
            pr_w = np.polyfit(freqs[f_fit_mask], np.log(np.maximum((weq_w * S_res_full)[f_fit_mask], 1e-30)), 1)
            anc_sens[aname] = {
                "z_range_m": ad["z_range_m"],
                "dtau_to_res_s": dt_a,
                "beta_psae1": float(pa1[0]),
                "res_slope_psae1": float(pr[0]),
                "res_slope_psae_nw2": float(pr_w[0]),
                "eta_eff": float(eta_a),
                "Q_eff": qa,
                "predicted_slope_at_Q120": float(pr[0] + math.pi * dt_a / 120.0),
            }
            slopes_h3.append(float(pr[0]))
            if qa is not None and qa < 2000:
                qeff_h3.append(qa)
        diag_g["H3_anchor_sensitivity"] = anc_sens
        diag_g["H3_slope_range"] = [float(min(slopes_h3)), float(max(slopes_h3))]
        diag_g["H3_slope_std"] = float(np.std(slopes_h3))
        diag_g["H3_qeff_range"] = [float(min(qeff_h3)), float(max(qeff_h3))] if qeff_h3 else None
        manifest["layerA_h1_h2_h3_diag"][tag] = diag_g

    out_p = ROOT / "results" / "wp2_coupling_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(out_p, ROOT / "results" / "v1_prereg_archive" / "wp2_coupling_manifest.json")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
