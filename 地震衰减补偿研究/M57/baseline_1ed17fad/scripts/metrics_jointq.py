"""Zero-Omission Evaluation Metrics & Paired Statistical Tests for Joint Q(t,x) & Compensation."""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from physics_jointq import compute_cumulative_tstar


def compute_snr_mse(pred: np.ndarray, truth: np.ndarray) -> Tuple[float, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    diff = p - t
    mse = float(np.mean(diff ** 2))
    snr = float(10.0 * np.log10(float(np.sum(t ** 2)) / max(float(np.sum(diff ** 2)), 1e-30)))
    return snr, mse


def zero_and_max_lag_corr(
    pred: np.ndarray,
    ref: np.ndarray,
    dt: float,
    max_lag_ms: float = 20.0,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    a = np.asarray(pred, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        a, b = a[m], b[m]

    def pcc(u: np.ndarray, v: np.ndarray) -> float:
        u0, v0 = u - np.mean(u), v - np.mean(v)
        den = math.sqrt(float(np.sum(u0 * u0) * np.sum(v0 * v0)))
        return 0.0 if den < 1e-30 else float(np.sum(u0 * v0) / den)

    l0 = pcc(a, b)
    max_lag = max(1, int(round((max_lag_ms / 1000.0) / dt)))
    best_r, best_lag, n = l0, 0, len(a)
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            r = l0
        elif lag > 0:
            if n - lag < 8:
                continue
            r = pcc(a[lag:], b[:-lag])
        else:
            k = -lag
            if n - k < 8:
                continue
            r = pcc(a[:-k], b[k:])
        if r > best_r:
            best_r, best_lag = r, lag
    return {"L0": float(l0), "max_r": float(best_r), "lag_ms": float(best_lag * dt * 1000.0)}


def spectral_diagnostics(
    data: np.ndarray,
    dt: float,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (88.0, 122.0),
    t_slice: Optional[slice] = None,
) -> Dict[str, float]:
    X = np.asarray(data, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if t_slice is not None:
        X = X[t_slice, :]
    nt = X.shape[0]
    win = np.hanning(nt)[:, None]
    nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 512))))
    spec = np.abs(np.fft.rfft(X * win, n=nfft, axis=0))
    amp = np.mean(spec, axis=1)
    power = np.mean(spec * spec, axis=1)
    freqs = np.fft.rfftfreq(nfft, d=dt)

    m_sig = (freqs >= f_signal_band[0]) & (freqs <= f_signal_band[1])
    m_oob = (freqs >= f_oob_band[0]) & (freqs <= min(f_oob_band[1], freqs[-1]))
    centroid = float(np.sum(freqs[m_sig] * amp[m_sig]) / max(float(np.sum(amp[m_sig])), 1e-30))

    f_mid = 0.5 * (f_signal_band[0] + f_signal_band[1])
    m_sl = (freqs >= f_mid) & (freqs <= f_signal_band[1])
    if np.sum(m_sl) >= 3:
        y_db = 20.0 * np.log10(np.maximum(amp[m_sl], 1e-12 * max(float(np.max(amp)), 1e-12)))
        slope_db_hz = float(np.polyfit(freqs[m_sl], y_db, 1)[0])
    else:
        slope_db_hz = 0.0

    sig_e = float(np.sum(power[m_sig]))
    oob_e = float(np.sum(power[m_oob])) if np.any(m_oob) else 0.0
    return {
        "spec_centroid_hz": centroid,
        "spec_slope_db_per_hz": slope_db_hz,
        "oob_energy_ratio": float(oob_e / max(sig_e, 1e-30)),
    }


def lateral_coherence_score(section: np.ndarray, t_slice: Optional[slice] = None) -> float:
    X = np.asarray(section, dtype=np.float64)
    if t_slice is not None:
        X = X[t_slice, :]
    if X.shape[1] < 2:
        return 1.0
    a = X[:, :-1] - np.mean(X[:, :-1], axis=0, keepdims=True)
    b = X[:, 1:] - np.mean(X[:, 1:], axis=0, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    valid = den > 1e-20
    return 0.0 if not np.any(valid) else float(np.mean(np.sum(a * b, axis=0)[valid] / den[valid]))


def evaluate_joint_section(
    d_pred: np.ndarray,
    beta_pred: np.ndarray,
    d_truth: np.ndarray,
    beta_truth: np.ndarray,
    d_obs: np.ndarray,
    dt: float = 0.004,
    anom_mask: Optional[np.ndarray] = None,
    trace_stride_lag: int = 4,
    t_start_s: float = 0.0,
) -> Dict[str, float]:
    """Evaluate BOTH waveform compensation (D_hat) and Q(t,x) inversion (beta_hat = 100/Q) with zero omission."""
    dp = np.asarray(d_pred, dtype=np.float64)
    dt_arr = np.asarray(d_truth, dtype=np.float64)
    do = np.asarray(d_obs, dtype=np.float64)
    bp = np.clip(np.asarray(beta_pred, dtype=np.float64), 0.4, 6.0)
    bt = np.clip(np.asarray(beta_truth, dtype=np.float64), 0.4, 6.0)
    nt, nx = dt_arr.shape
    half_t = nt // 2
    shallow, deep = slice(0, half_t), slice(half_t, nt)

    # Waveform metrics
    snr_full, mse_full = compute_snr_mse(dp, dt_arr)
    snr_shallow, _ = compute_snr_mse(dp[shallow], dt_arr[shallow])
    snr_deep, _ = compute_snr_mse(dp[deep], dt_arr[deep])

    # Per-trace L0, max_r, lag (stride=4 covers 32 traces uniformly across the section)
    idxs = list(range(0, nx, max(1, trace_stride_lag)))
    l0s, maxrs, abs_lags = [], [], []
    for j in idxs:
        cc = zero_and_max_lag_corr(dp[:, j], dt_arr[:, j], dt=dt, max_lag_ms=20.0)
        l0s.append(cc["L0"])
        maxrs.append(cc["max_r"])
        abs_lags.append(abs(cc["lag_ms"]))

    spec_deep = spectral_diagnostics(dp, dt=dt, t_slice=deep)
    spec_obs_deep = spectral_diagnostics(do, dt=dt, t_slice=deep)
    oob_growth = float(spec_deep["oob_energy_ratio"] / max(spec_obs_deep["oob_energy_ratio"], 1e-12))

    # Q(t, x) & t*(t, x) inversion metrics
    b_diff = bp - bt
    beta_rmse = float(np.sqrt(np.mean(b_diff ** 2)))
    beta_mae = float(np.mean(np.abs(b_diff)))
    bt_var = float(np.mean((bt - np.mean(bt)) ** 2))
    beta_r2 = float(1.0 - float(np.mean(b_diff ** 2)) / max(bt_var, 1e-6)) if bt_var > 1e-4 else float("nan")
    if bt_var > 1e-6 and float(np.std(bp)) > 1e-8:
        bp0, bt0 = bp - np.mean(bp), bt - np.mean(bt)
        beta_corr = float(np.sum(bp0 * bt0) / math.sqrt(float(np.sum(bp0 ** 2) * np.sum(bt0 ** 2))))
    else:
        beta_corr = float("nan")

    q_pred = 100.0 / bp
    q_true = 100.0 / bt
    q_mae = float(np.mean(np.abs(q_pred - q_true)))
    q_mape = float(np.mean(np.abs(q_pred - q_true) / np.maximum(q_true, 1.0)) * 100.0)

    tstar_p = compute_cumulative_tstar(bp / 100.0, dt=dt)
    tstar_t = compute_cumulative_tstar(bt / 100.0, dt=dt)
    if not np.isfinite(t_start_s) or t_start_s < 0:
        raise ValueError("Expected finite nonnegative t_start_s")
    window_delta = tstar_p - tstar_t
    absolute_delta = window_delta + t_start_s * (bp[:1] - bt[:1]) / 100.0
    window_ms = float(np.sqrt(np.mean(window_delta ** 2)) * 1000.0)
    tstar_rmse_ms = float(np.sqrt(np.mean(absolute_delta ** 2)) * 1000.0)

    # Low-Q anomaly localization IoU & inside-anomaly beta MAE
    if anom_mask is not None and np.any(anom_mask):
        am = np.asarray(anom_mask, dtype=bool)
        anom_beta_mae = float(np.mean(np.abs(bp[am] - bt[am])))
        # Threshold predicted low-Q zone at Q < 45 (beta > 100/45 = 2.222) or top anomaly quantile
        pred_lowq = bp >= (100.0 / 45.0)
        true_lowq = am | (bt >= (100.0 / 45.0))
        inter = float(np.sum(pred_lowq & true_lowq))
        union = float(np.sum(pred_lowq | true_lowq))
        anom_iou = float(inter / max(union, 1.0))
    else:
        anom_beta_mae = float("nan")
        anom_iou = float("nan")

    return {
        "snr_full": snr_full,
        "mse_full": mse_full,
        "snr_shallow": snr_shallow,
        "snr_deep": snr_deep,
        "mean_l0": float(np.mean(l0s)),
        "mean_max_r": float(np.mean(maxrs)),
        "abs_lag_ms_p95": float(np.percentile(abs_lags, 95)),
        "abs_lag_ms_mean": float(np.mean(abs_lags)),
        "deep_spec_centroid_hz": spec_deep["spec_centroid_hz"],
        "deep_spec_slope_db_hz": spec_deep["spec_slope_db_per_hz"],
        "deep_oob_ratio": spec_deep["oob_energy_ratio"],
        "oob_growth_vs_obs": oob_growth,
        "lat_coh_deep": lateral_coherence_score(dp, t_slice=deep),
        "beta_rmse": beta_rmse,
        "beta_mae": beta_mae,
        "beta_r2": beta_r2,
        "beta_corr": beta_corr,
        "q_mae": q_mae,
        "q_mape_pct": q_mape,
        "tstar_rmse_ms": tstar_rmse_ms,
        "tstar_absolute_rmse_ms": tstar_rmse_ms,
        "tstar_window_rmse_ms": window_ms,
        "anom_beta_mae": anom_beta_mae,
        "anom_iou": anom_iou,
    }


def evaluate_volve_well(
    pred_scaled: np.ndarray,
    obs_scaled: np.ndarray,
    dt: float,
    tw: np.ndarray,
    well_trace_idx: np.ndarray,
    ref1: np.ndarray,
    ref_mask: np.ndarray,
    max_lag_ms: float = 20.0,
) -> Dict[str, float]:
    nt, nx = pred_scaled.shape
    well_trace = np.array([
        float(np.mean(pred_scaled[i, max(0, int(well_trace_idx[i]) - 1) : min(nx, int(well_trace_idx[i]) + 2)]))
        for i in range(nt)
    ])
    corr = zero_and_max_lag_corr(well_trace, ref1, dt=dt, max_lag_ms=max_lag_ms, mask=ref_mask)
    deep = slice(int(np.searchsorted(tw, 2.0)), nt)
    spec_pred = spectral_diagnostics(pred_scaled, dt=dt, f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0), t_slice=deep)
    spec_obs = spectral_diagnostics(obs_scaled, dt=dt, f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0), t_slice=deep)
    oob_growth = float(spec_pred["oob_energy_ratio"] / max(spec_obs["oob_energy_ratio"], 1e-12))
    return {
        "well_L0": corr["L0"],
        "well_max_r": corr["max_r"],
        "well_lag_ms": corr["lag_ms"],
        "deep_spec_centroid_hz": spec_pred["spec_centroid_hz"],
        "deep_spec_slope_db_hz": spec_pred["spec_slope_db_per_hz"],
        "deep_oob_ratio": spec_pred["oob_energy_ratio"],
        "oob_growth_vs_obs": oob_growth,
        "lat_coh_deep": lateral_coherence_score(pred_scaled, t_slice=deep),
    }


def paired_bootstrap_wilcoxon(
    x_new: Sequence[float],
    x_ref: Sequence[float],
    n_boot: int = 10000,
    seed: int = 63001,
    higher_is_better: bool = True,
) -> Dict[str, float]:
    a = np.asarray(x_new, dtype=np.float64)
    b = np.asarray(x_ref, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    n = len(d)
    if n == 0:
        return {"n": 0, "mean_delta": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "p_wilcoxon": 1.0, "p_ttest": 1.0, "wins": 0}
    wins = int(np.sum(d > 0.0)) if higher_is_better else int(np.sum(d < 0.0))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(d[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    p_t = float(stats.ttest_rel(a, b).pvalue) if (n >= 2 and std_d > 1e-12) else 1.0
    nz = d[np.abs(d) > 1e-15]
    p_w = float(stats.wilcoxon(nz, alternative="two-sided", method="auto").pvalue) if len(nz) >= 3 else 1.0
    return {
        "n": int(n),
        "wins": wins,
        "mean_delta": float(np.mean(d)),
        "median_delta": float(np.median(d)),
        "std_delta": std_d,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_ttest": p_t,
        "p_wilcoxon": p_w,
    }


def exact_cluster_sign_flip_pvalue(cluster_diffs: Sequence[float]) -> Dict[str, float]:
    d = np.asarray(cluster_diffs, dtype=np.float64)
    n = len(d)
    obs = abs(float(np.mean(d)))
    n_ge = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(d * np.asarray(signs, dtype=np.float64)))) >= obs - 1e-15:
            n_ge += 1
    return {
        "n_clusters": int(n),
        "mean_diff": float(np.mean(d)),
        "n_pos": int(np.sum(d > 0.0)),
        "p_exact_twosided": float(n_ge / total),
    }
