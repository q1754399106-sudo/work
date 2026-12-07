"""Robust Shuey AVO extraction, out-of-sample single-scalar calibration, scalar-free invariants, and C1-C5 evaluation.

P0-5 upgrades:
- rel_g_ratio_obs / rel_g_ratio_syn upgraded from unstable single-sample g[h_idx] / g[r_idx] to
  scalar-free target-window / reference-window RMS gradient ratio (immune to zero-crossing blowup).
- Legacy single-sample ratios retained explicitly as secondary columns rel_g_point_obs / rel_g_point_syn.
- ref_phase_deg recorded per method on MethodMetrics for transparent PB_IndivRefPhase auditability.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import PipelineConfig


@dataclass
class AvoSeries:
    p: np.ndarray
    g: np.ndarray
    r2: np.ndarray


@dataclass
class MethodMetrics:
    method: str
    protocol: str
    ref_phase_deg: float
    alpha_ref: float
    r_p: float
    nrmse_p: float
    r_g: float
    nrmse_g: float
    pol_angle_obs_deg: float
    pol_angle_syn_deg: float
    pol_angle_err_deg: float
    bg_slope_obs: float
    bg_slope_syn: float
    bg_slope_err: float
    horizon_r2: float
    horizon_slope_rel_err: float
    rel_p_ratio_obs: float
    rel_p_ratio_syn: float
    rel_g_ratio_obs: float
    rel_g_ratio_syn: float
    rel_g_point_obs: float
    rel_g_point_syn: float
    far_hf_power_db_vs_raw: float


@dataclass
class AcceptanceVerdict:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, str] = field(default_factory=dict)


def extract_shuey_pg(
    gather: np.ndarray,
    angles_deg: np.ndarray,
    method: str = "huber",
    huber_delta: float = 1.345,
    n_irls: int = 12,
    weights: np.ndarray | None = None,
) -> AvoSeries:
    """Extract Shuey 2-term intercept P(t) and gradient G(t): R(theta, t) = P(t) + G(t) * sin^2(theta)."""
    n_t, n_a = gather.shape
    x = np.sin(np.radians(angles_deg)) ** 2
    design = np.column_stack([np.ones(n_a, dtype=np.float64), x])
    base_w = np.ones(n_a, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    p_out = np.zeros(n_t, dtype=np.float64)
    g_out = np.zeros(n_t, dtype=np.float64)
    r2_out = np.zeros(n_t, dtype=np.float64)

    for i in range(n_t):
        y = gather[i, :]
        w = base_w.copy()
        wd = design * w[:, None]
        beta = np.linalg.lstsq(wd, y * w, rcond=None)[0]

        if method == "huber":
            for _ in range(n_irls):
                resid = y - design @ beta
                mad = float(np.median(np.abs(resid - np.median(resid))))
                scale = max(1.4826 * mad, 1e-9)
                u = np.abs(resid) / (huber_delta * scale)
                hw = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
                w_tot = base_w * hw
                wd = design * np.sqrt(w_tot)[:, None]
                beta_new = np.linalg.lstsq(wd, y * np.sqrt(w_tot), rcond=None)[0]
                if np.max(np.abs(beta_new - beta)) < 1e-8:
                    beta = beta_new
                    break
                beta = beta_new

        p_out[i] = float(beta[0])
        g_out[i] = float(beta[1])
        y_hat = design @ beta
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2_out[i] = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0

    return AvoSeries(p=p_out, g=g_out, r2=r2_out)


def fit_out_of_sample_scalar(
    p_obs: np.ndarray,
    p_syn: np.ndarray,
    ref_mask: np.ndarray,
) -> float:
    """Estimate ONE single global amplitude scalar alpha STRICTLY inside overlying reference window Omega_ref."""
    po = p_obs[ref_mask]
    ps = p_syn[ref_mask]
    denom = float(np.dot(po, po))
    if denom < 1e-18:
        return 1.0
    return float(np.dot(po, ps) / denom)


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / denom) if denom > 1e-15 else 0.0


def _nrmse(obs: np.ndarray, syn: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((obs - syn) ** 2)))
    scale = float(np.sqrt(np.mean(syn**2)))
    return rmse / max(scale, 1e-12)


def _tls_slope(p: np.ndarray, g: np.ndarray) -> float:
    """Total Least Squares (PCA principal axis) slope dG/dP on the P-G crossplot."""
    pts = np.column_stack([p - np.mean(p), g - np.mean(g)])
    if len(pts) < 3 or np.allclose(pts, 0.0):
        return 0.0
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    v = vt[0]
    if abs(v[0]) < 1e-9:
        return float(np.sign(v[1]) * 1e3)
    return float(v[1] / v[0])


def _angular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Minimal unsigned angular difference in [0, 180] deg."""
    diff = (a_deg - b_deg + 180.0) % 360.0 - 180.0
    return float(abs(diff))


def _band_power_far_angle(
    gather: np.ndarray,
    dt_s: float,
    angles_deg: np.ndarray,
    t_mask: np.ndarray,
    freq_band_hz: tuple[float, float],
) -> float:
    far_mask = angles_deg >= max(22.0, float(np.percentile(angles_deg, 65)))
    if not np.any(far_mask):
        far_mask = np.ones(len(angles_deg), dtype=bool)
    sub = gather[np.ix_(t_mask, far_mask)]
    n_t = sub.shape[0]
    win = np.hanning(n_t)[:, None]
    spec = np.abs(np.fft.rfft(sub * win, axis=0)) ** 2
    freqs = np.fft.rfftfreq(n_t, d=dt_s)
    fmask = (freqs >= freq_band_hz[0]) & (freqs <= freq_band_hz[1])
    if not np.any(fmask):
        return 1e-12
    return float(np.mean(spec[fmask, :]))


def evaluate_method_vs_synthetic(
    method_name: str,
    protocol_name: str,
    obs_gather: np.ndarray,
    syn_gather: np.ndarray,
    raw_gather_for_snr: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    cfg: PipelineConfig,
    ref_phase_deg: float = 0.0,
) -> tuple[MethodMetrics, AvoSeries, AvoSeries]:
    """Compute out-of-sample calibrated P/G metrics and scalar-free geometric invariants."""
    dt_s = float(t_s[1] - t_s[0])
    ref_mask = (t_s >= cfg.windows.ref_window_s[0]) & (t_s <= cfg.windows.ref_window_s[1])
    tar_mask = (t_s >= cfg.windows.target_window_s[0]) & (t_s <= cfg.windows.target_window_s[1])

    avo_obs_raw = extract_shuey_pg(
        obs_gather,
        angles_deg,
        method=cfg.avo.shuey_regression,
        huber_delta=cfg.avo.huber_delta,
    )
    avo_syn = extract_shuey_pg(
        syn_gather,
        angles_deg,
        method=cfg.avo.shuey_regression,
        huber_delta=cfg.avo.huber_delta,
    )

    # Strictly ONE shared scalar alpha from overlying reference window Omega_ref ONLY
    alpha = fit_out_of_sample_scalar(avo_obs_raw.p, avo_syn.p, ref_mask)
    avo_obs = AvoSeries(p=alpha * avo_obs_raw.p, g=alpha * avo_obs_raw.g, r2=avo_obs_raw.r2)

    # Target-window out-of-sample P and G errors
    r_p = _pearson_r(avo_obs.p[tar_mask], avo_syn.p[tar_mask])
    nrmse_p = _nrmse(avo_obs.p[tar_mask], avo_syn.p[tar_mask])
    r_g = _pearson_r(avo_obs.g[tar_mask], avo_syn.g[tar_mask])
    nrmse_g = _nrmse(avo_obs.g[tar_mask], avo_syn.g[tar_mask])

    # Target horizon pick: lock to closest local extremum within +-6 ms of configured target_horizon_s
    h_mask = np.abs(t_s - cfg.windows.target_horizon_s) <= 0.006
    h_indices = np.flatnonzero(h_mask)
    if len(h_indices) == 0:
        h_idx = int(np.argmin(np.abs(t_s - cfg.windows.target_horizon_s)))
    else:
        h_idx = int(h_indices[int(np.argmax(np.abs(avo_syn.p[h_indices])))])

    # Scalar-free polarization angle at target horizon (using sign of alpha to align polarity only)
    pol_sign = 1.0 if alpha >= 0.0 else -1.0
    pol_obs_deg = float(np.degrees(np.arctan2(pol_sign * avo_obs_raw.g[h_idx], pol_sign * avo_obs_raw.p[h_idx])))
    pol_syn_deg = float(np.degrees(np.arctan2(avo_syn.g[h_idx], avo_syn.p[h_idx])))
    pol_err_deg = _angular_diff_deg(pol_obs_deg, pol_syn_deg)

    # Scalar-free background trend slope on P-G crossplot in Omega_ref
    bg_slope_obs = _tls_slope(avo_obs_raw.p[ref_mask], avo_obs_raw.g[ref_mask])
    bg_slope_syn = _tls_slope(avo_syn.p[ref_mask], avo_syn.g[ref_mask])
    bg_slope_err = abs(bg_slope_obs - bg_slope_syn)

    # Horizon sin^2(theta) fit R^2 & relative gradient slope error
    hor_r2 = float(avo_obs.r2[h_idx])
    hor_slope_err = abs(avo_obs.g[h_idx] - avo_syn.g[h_idx]) / max(abs(avo_syn.g[h_idx]), 1e-6)

    # Scalar-free relative target/reference ratios:
    # - rel_p remains horizon/ref peak ratio
    # - rel_g_ratio_* upgraded to robust target/ref RMS gradient ratio (zero-crossing safe, scalar-free)
    # - rel_g_point_* retains legacy single-sample g[h_idx]/g[r_idx] as secondary diagnostic column
    ref_indices = np.flatnonzero(ref_mask)
    r_idx = int(ref_indices[int(np.argmax(np.abs(avo_syn.p[ref_indices])))])
    rel_p_obs = float(avo_obs_raw.p[h_idx] / np.copysign(max(abs(avo_obs_raw.p[r_idx]), 1e-12), avo_obs_raw.p[r_idx]))
    rel_p_syn = float(avo_syn.p[h_idx] / np.copysign(max(abs(avo_syn.p[r_idx]), 1e-12), avo_syn.p[r_idx]))

    g_tar_rms_obs = float(np.sqrt(np.mean(avo_obs_raw.g[tar_mask] ** 2)))
    g_ref_rms_obs = float(np.sqrt(np.mean(avo_obs_raw.g[ref_mask] ** 2)))
    g_tar_rms_syn = float(np.sqrt(np.mean(avo_syn.g[tar_mask] ** 2)))
    g_ref_rms_syn = float(np.sqrt(np.mean(avo_syn.g[ref_mask] ** 2)))
    rel_g_rms_obs = float(g_tar_rms_obs / max(g_ref_rms_obs, 1e-12))
    rel_g_rms_syn = float(g_tar_rms_syn / max(g_ref_rms_syn, 1e-12))

    rel_g_pt_obs = float(avo_obs_raw.g[h_idx] / np.copysign(max(abs(avo_obs_raw.g[r_idx]), 1e-12), avo_obs_raw.g[r_idx]))
    rel_g_pt_syn = float(avo_syn.g[h_idx] / np.copysign(max(abs(avo_syn.g[r_idx]), 1e-12), avo_syn.g[r_idx]))

    # Far-angle high-frequency power change relative to raw (guardrail against noise explosion)
    p_hf_obs = _band_power_far_angle(obs_gather, dt_s, angles_deg, tar_mask, cfg.avo.high_freq_snr_band_hz)
    p_hf_raw = _band_power_far_angle(raw_gather_for_snr, dt_s, angles_deg, tar_mask, cfg.avo.high_freq_snr_band_hz)
    rms_obs2 = float(np.mean(obs_gather[tar_mask, 0] ** 2)) + 1e-12
    rms_raw2 = float(np.mean(raw_gather_for_snr[tar_mask, 0] ** 2)) + 1e-12
    hf_db = float(10.0 * np.log10(max((p_hf_obs / rms_obs2) / max(p_hf_raw / rms_raw2, 1e-18), 1e-12)))

    metrics = MethodMetrics(
        method=method_name,
        protocol=protocol_name,
        ref_phase_deg=float(ref_phase_deg),
        alpha_ref=alpha,
        r_p=r_p,
        nrmse_p=nrmse_p,
        r_g=r_g,
        nrmse_g=nrmse_g,
        pol_angle_obs_deg=pol_obs_deg,
        pol_angle_syn_deg=pol_syn_deg,
        pol_angle_err_deg=pol_err_deg,
        bg_slope_obs=bg_slope_obs,
        bg_slope_syn=bg_slope_syn,
        bg_slope_err=bg_slope_err,
        horizon_r2=hor_r2,
        horizon_slope_rel_err=float(hor_slope_err),
        rel_p_ratio_obs=rel_p_obs,
        rel_p_ratio_syn=rel_p_syn,
        rel_g_ratio_obs=rel_g_rms_obs,
        rel_g_ratio_syn=rel_g_rms_syn,
        rel_g_point_obs=rel_g_pt_obs,
        rel_g_point_syn=rel_g_pt_syn,
        far_hf_power_db_vs_raw=hf_db,
    )
    return metrics, avo_obs, avo_syn


def evaluate_c1_c5_acceptance(
    metrics_by_protocol: dict[str, dict[str, MethodMetrics]],
    cfg: PipelineConfig,
    fullwave_ranking_preserved: bool = True,
) -> AcceptanceVerdict:
    """Evaluate preregistered hard Pass/Fail criteria C1..C5 across Protocol A and Protocol B."""
    th = cfg.gates_and_thresholds
    checks: dict[str, bool] = {}
    details: dict[str, str] = {}

    c1_all = True
    c2_all = True
    c3_all = True
    c4_all = True
    c5_all = fullwave_ranking_preserved

    for proto, mdict in metrics_by_protocol.items():
        m0 = mdict["M0_Raw"]
        m1 = mdict["M1_Ctrl"]
        m2 = mdict["M2_ConvInvQ"]
        m3 = mdict["M3_Proposed"]
        m4 = mdict["M4_Oracle"]

        p_deg = m3.nrmse_p - m0.nrmse_p
        c1_ok = p_deg <= th.c1_max_p_nrmse_degradation
        c1_all &= c1_ok
        details[f"C1_{proto}"] = f"NRMSE(P): M0={m0.nrmse_p:.3f} -> M3={m3.nrmse_p:.3f} (delta={p_deg:+.3f})"

        g_imp = (m0.nrmse_g - m3.nrmse_g) / max(m0.nrmse_g, 1e-9)
        c2_ok = (
            g_imp >= th.c2_min_g_nrmse_improvement
            and m3.nrmse_g < m1.nrmse_g
            and m3.nrmse_g <= m2.nrmse_g + 1e-6
            and m3.r_g >= m0.r_g
        )
        c2_all &= c2_ok
        details[f"C2_{proto}"] = (
            f"NRMSE(G): M0={m0.nrmse_g:.3f}, M1={m1.nrmse_g:.3f}, M2={m2.nrmse_g:.3f}, "
            f"M3={m3.nrmse_g:.3f} (imp vs M0={g_imp * 100:.1f}%); r(G): {m0.r_g:.3f}->{m3.r_g:.3f}"
        )

        pol_imp = m0.pol_angle_err_deg - m3.pol_angle_err_deg
        c3_ok = (
            pol_imp >= th.c3_max_polarization_deg_improvement
            and m3.pol_angle_err_deg <= m1.pol_angle_err_deg + 1e-6
            and m3.pol_angle_err_deg <= m2.pol_angle_err_deg + 1e-6
        )
        c3_all &= c3_ok
        details[f"C3_{proto}"] = (
            f"|dTheta_AVO|: M0={m0.pol_angle_err_deg:.2f}°, M1={m1.pol_angle_err_deg:.2f}°, "
            f"M2={m2.pol_angle_err_deg:.2f}°, M3={m3.pol_angle_err_deg:.2f}°"
        )

        net_gain = max(m0.nrmse_g - m3.nrmse_g, 1e-6)
        oracle_gap = abs(m3.nrmse_g - m4.nrmse_g)
        gap_ratio = oracle_gap / net_gain
        c4_ok = gap_ratio <= th.c4_max_oracle_gap_ratio
        c4_all &= c4_ok
        details[f"C4_{proto}"] = (
            f"Oracle gap |M3-M4|={oracle_gap:.4f} vs gain |M0-M3|={net_gain:.4f} (ratio={gap_ratio:.2f})"
        )

        hf_ok = m3.far_hf_power_db_vs_raw <= th.c5_max_far_hf_noise_blowup_db
        c5_all &= hf_ok
        details[f"C5_{proto}"] = (
            f"Far HF power vs Raw={m3.far_hf_power_db_vs_raw:+.2f} dB "
            f"(limit <= {th.c5_max_far_hf_noise_blowup_db:.1f} dB); fullwave_ok={fullwave_ranking_preserved}"
        )

    checks = {
        "C1_P_non_degradation": c1_all,
        "C2_G_dual_protocol_gain": c2_all,
        "C3_polarization_convergence": c3_all,
        "C4_oracle_proximity": c4_all,
        "C5_physical_guardrails": c5_all,
    }
    return AcceptanceVerdict(passed=all(checks.values()), checks=checks, details=details)
