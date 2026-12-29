"""Zero-omission evaluation metrics + paired statistical tests (Wilcoxon & paired t-test)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from physics_ops import compute_snr_mse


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
    f_oob_band: Tuple[float, float] = (85.0, 200.0),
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


def evaluate_2d_synthetic(
    pred: np.ndarray,
    truth: np.ndarray,
    obs: np.ndarray,
    dt: float,
    blind_mask: np.ndarray,
    fault_mask: np.ndarray,
    gentle_mask: np.ndarray,
    probe_trace_idx: int = 399,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (85.0, 200.0),
) -> Dict[str, float]:
    nt, nx = truth.shape
    half_t = nt // 2
    shallow, deep = slice(0, half_t), slice(half_t, nt)
    probe_idx = min(max(int(probe_trace_idx), 0), nx - 1)

    snr_full, mse_full = compute_snr_mse(pred, truth)
    snr_blind, mse_blind = compute_snr_mse(pred[:, blind_mask], truth[:, blind_mask])
    snr_shallow, mse_shallow = compute_snr_mse(pred[shallow, blind_mask], truth[shallow, blind_mask])
    snr_deep, mse_deep = compute_snr_mse(pred[deep, blind_mask], truth[deep, blind_mask])

    fb, gb = fault_mask & blind_mask, gentle_mask & blind_mask
    snr_fault, mse_fault = compute_snr_mse(pred[:, fb], truth[:, fb]) if np.any(fb) else (snr_blind, mse_blind)
    snr_gentle, mse_gentle = compute_snr_mse(pred[:, gb], truth[:, gb]) if np.any(gb) else (snr_blind, mse_blind)
    snr_fault_deep, _ = compute_snr_mse(pred[deep, fb], truth[deep, fb]) if np.any(fb) else (snr_deep, mse_deep)

    probe_corr = zero_and_max_lag_corr(pred[:, probe_idx], truth[:, probe_idx], dt=dt)

    a = pred[:, blind_mask] - np.mean(pred[:, blind_mask], axis=0, keepdims=True)
    b = truth[:, blind_mask] - np.mean(truth[:, blind_mask], axis=0, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    mean_l0_blind = float(np.mean(np.sum(a * b, axis=0) / np.maximum(den, 1e-20)))

    spec_deep = spectral_diagnostics(pred, dt=dt, f_signal_band=f_signal_band, f_oob_band=f_oob_band, t_slice=deep)
    spec_obs_deep = spectral_diagnostics(obs, dt=dt, f_signal_band=f_signal_band, f_oob_band=f_oob_band, t_slice=deep)
    lat_coh_deep = lateral_coherence_score(pred, t_slice=deep)
    rms_delta_vs_obs = float(np.sqrt(np.mean((pred - obs) ** 2)) / max(float(np.sqrt(np.mean(obs ** 2))), 1e-20))
    oob_growth = float(spec_deep["oob_energy_ratio"] / max(spec_obs_deep["oob_energy_ratio"], 1e-12))

    return {
        "snr_full": snr_full,
        "mse_full": mse_full,
        "snr_blind": snr_blind,
        "mse_blind": mse_blind,
        "snr_shallow": snr_shallow,
        "mse_shallow": mse_shallow,
        "snr_deep": snr_deep,
        "mse_deep": mse_deep,
        "snr_fault": snr_fault,
        "mse_fault": mse_fault,
        "snr_fault_deep": snr_fault_deep,
        "snr_gentle": snr_gentle,
        "mse_gentle": mse_gentle,
        "mean_l0_blind": mean_l0_blind,
        "probe_L0": probe_corr["L0"],
        "probe_max_r": probe_corr["max_r"],
        "probe_lag_ms": probe_corr["lag_ms"],
        "deep_spec_centroid_hz": spec_deep["spec_centroid_hz"],
        "deep_spec_slope_db_hz": spec_deep["spec_slope_db_per_hz"],
        "deep_oob_ratio": spec_deep["oob_energy_ratio"],
        "obs_deep_oob_ratio": spec_obs_deep["oob_energy_ratio"],
        "oob_growth_vs_obs": oob_growth,
        "lat_coh_deep": lat_coh_deep,
        "rms_delta_vs_obs": rms_delta_vs_obs,
    }


def extract_curtain_well_trace(section: np.ndarray, well_trace_idx: np.ndarray, half_avg: int = 1) -> np.ndarray:
    """Extract borehole seismic trace along arbitrary-line curtain (3-trace local mean by default)."""
    nt, nx = section.shape
    out = np.empty(nt, dtype=np.float64)
    for i in range(nt):
        c = int(well_trace_idx[i])
        lo = max(0, c - half_avg)
        hi = min(nx, c + half_avg + 1)
        out[i] = float(np.mean(section[i, lo:hi]))
    return out


def evaluate_volve_field(
    pred_scaled: np.ndarray,
    obs_scaled: np.ndarray,
    dt: float,
    tw: np.ndarray,
    well_trace_idx: np.ndarray,
    ref1: np.ndarray,
    ref_mask: np.ndarray,
    max_lag_ms: float = 20.0,
    half_avg: int = 1,
) -> Dict[str, float]:
    nt, _ = pred_scaled.shape
    well_trace_pred = extract_curtain_well_trace(pred_scaled, well_trace_idx, half_avg=half_avg)
    corr = zero_and_max_lag_corr(well_trace_pred, ref1, dt=dt, max_lag_ms=max_lag_ms, mask=ref_mask)

    deep = slice(int(np.searchsorted(tw, 2.0)), nt)
    spec_pred = spectral_diagnostics(pred_scaled, dt=dt, f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0), t_slice=deep)
    spec_obs = spectral_diagnostics(obs_scaled, dt=dt, f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0), t_slice=deep)
    oob_growth = float(spec_pred["oob_energy_ratio"] / max(spec_obs["oob_energy_ratio"], 1e-12))

    return {
        "well_L0": corr["L0"],
        "well_max_r": corr["max_r"],
        "well_lag_ms": corr["lag_ms"],
        "deep_spec_centroid_hz": spec_pred["spec_centroid_hz"],
        "obs_deep_spec_centroid_hz": spec_obs["spec_centroid_hz"],
        "deep_spec_slope_db_hz": spec_pred["spec_slope_db_per_hz"],
        "deep_oob_ratio": spec_pred["oob_energy_ratio"],
        "obs_deep_oob_ratio": spec_obs["oob_energy_ratio"],
        "oob_growth_vs_obs": oob_growth,
        "lat_coh_deep": lateral_coherence_score(pred_scaled, t_slice=deep),
        "lat_coh_full": lateral_coherence_score(pred_scaled, t_slice=None),
        "rms_delta_vs_obs": float(
            np.sqrt(np.mean((pred_scaled - obs_scaled) ** 2)) / max(float(np.sqrt(np.mean(obs_scaled ** 2))), 1e-20)
        ),
    }


def paired_stats_summary(x_new: Sequence[float], x_ref: Sequence[float], seed: int = 20261225) -> Dict[str, float]:
    """Paired statistical summary (mean/median delta, win count, paired t-test, Wilcoxon, 95% bootstrap CI)."""
    a = np.asarray(x_new, dtype=np.float64)
    b = np.asarray(x_ref, dtype=np.float64)
    d = a - b
    n = int(len(d))
    wins = int(np.sum(d > 0.0))
    ties = int(np.sum(d == 0.0))
    mean_d = float(np.mean(d))
    median_d = float(np.median(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0

    if n >= 2 and std_d > 1e-12:
        t_res = stats.ttest_rel(a, b)
        p_ttest = float(t_res.pvalue)
    else:
        p_ttest = 1.0

    nz = d[np.abs(d) > 1e-15]
    if len(nz) >= 3:
        w_res = stats.wilcoxon(nz, alternative="two-sided", method="auto")
        p_wilcoxon = float(w_res.pvalue)
    else:
        p_wilcoxon = 1.0

    rng = np.random.default_rng(seed)
    boot = [float(np.mean(rng.choice(d, size=n, replace=True))) for _ in range(2000)]
    ci95_lo, ci95_hi = [float(v) for v in np.percentile(boot, [2.5, 97.5])]

    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "mean_delta": mean_d,
        "median_delta": median_d,
        "std_delta": std_d,
        "ci95_lo": ci95_lo,
        "ci95_hi": ci95_hi,
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcoxon,
    }
