"""Comprehensive, zero-omission evaluation metrics for 1D, 2D synthetic, and field seismic benchmarks."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from physics_ops import compute_snr_mse


def zero_and_max_lag_corr(
    pred: np.ndarray,
    ref: np.ndarray,
    dt: float,
    max_lag_ms: float = 20.0,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute both zero-lag Pearson correlation L0 and optimal-lag correlation + lag (ms).

    Strictly obeys Iron Law #3: never report shifted max_r without L0 and lag_ms.
    """
    a = np.asarray(pred, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        a = a[m]
        b = b[m]

    def pcc(u: np.ndarray, v: np.ndarray) -> float:
        u0 = u - np.mean(u)
        v0 = v - np.mean(v)
        den = math.sqrt(float(np.sum(u0 * u0) * np.sum(v0 * v0)))
        if den < 1e-30:
            return 0.0
        return float(np.sum(u0 * v0) / den)

    l0 = pcc(a, b)
    max_lag_samp = max(1, int(round((max_lag_ms / 1000.0) / dt)))
    best_r = l0
    best_lag = 0
    n = len(a)
    for lag in range(-max_lag_samp, max_lag_samp + 1):
        if lag == 0:
            r = l0
        elif lag > 0:
            # pred shifted later vs ref: compare a[lag:] with b[:-lag]
            if n - lag < 8:
                continue
            r = pcc(a[lag:], b[:-lag])
        else:
            k = -lag
            if n - k < 8:
                continue
            r = pcc(a[:-k], b[k:])
        if r > best_r:
            best_r = r
            best_lag = lag

    return {
        "L0": float(l0),
        "max_r": float(best_r),
        "lag_ms": float(best_lag * dt * 1000.0),
    }


def spectral_diagnostics(
    data: np.ndarray,
    dt: float,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (90.0, 200.0),
    t_slice: Optional[slice] = None,
) -> Dict[str, float]:
    """Compute amplitude spectral centroid, log-spectral slope, and out-of-band energy ratio."""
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

    amp_sig = amp[m_sig]
    f_sig = freqs[m_sig]
    centroid = float(np.sum(f_sig * amp_sig) / max(float(np.sum(amp_sig)), 1e-30))

    # Spectral slope in dB/Hz over upper half of signal band
    f_mid = 0.5 * (f_signal_band[0] + f_signal_band[1])
    m_slope = (freqs >= f_mid) & (freqs <= f_signal_band[1])
    if np.sum(m_slope) >= 3:
        y_db = 20.0 * np.log10(np.maximum(amp[m_slope], 1e-12 * max(float(np.max(amp)), 1e-12)))
        slope_db_per_hz = float(np.polyfit(freqs[m_slope], y_db, 1)[0])
    else:
        slope_db_per_hz = 0.0

    sig_energy = float(np.sum(power[m_sig]))
    oob_energy = float(np.sum(power[m_oob])) if np.any(m_oob) else 0.0
    oob_ratio = float(oob_energy / max(sig_energy, 1e-30))

    return {
        "spec_centroid_hz": centroid,
        "spec_slope_db_per_hz": slope_db_per_hz,
        "oob_energy_ratio": oob_ratio,
        "sig_energy": sig_energy,
        "oob_energy": oob_energy,
    }


def lateral_coherence_score(section: np.ndarray, t_slice: Optional[slice] = None) -> float:
    """Mean normalized zero-lag correlation between adjacent traces (measures spatial continuity)."""
    X = np.asarray(section, dtype=np.float64)
    if t_slice is not None:
        X = X[t_slice, :]
    if X.shape[1] < 2:
        return 1.0
    a = X[:, :-1] - np.mean(X[:, :-1], axis=0, keepdims=True)
    b = X[:, 1:] - np.mean(X[:, 1:], axis=0, keepdims=True)
    num = np.sum(a * b, axis=0)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    valid = den > 1e-20
    if not np.any(valid):
        return 0.0
    return float(np.mean(num[valid] / den[valid]))


def evaluate_2d_synthetic(
    pred: np.ndarray,
    truth: np.ndarray,
    obs: np.ndarray,
    dt: float,
    blind_mask: np.ndarray,
    fault_mask: np.ndarray,
    gentle_mask: np.ndarray,
    probe_trace_idx: int = 399,
) -> Dict[str, float]:
    """Full stratified evaluation on 2D Marmousi-II benchmark (zero omitted columns)."""
    nt, nx = truth.shape
    half_t = nt // 2
    shallow = slice(0, half_t)
    deep = slice(half_t, nt)

    snr_full, mse_full = compute_snr_mse(pred, truth)
    snr_blind, mse_blind = compute_snr_mse(pred[:, blind_mask], truth[:, blind_mask])
    snr_shallow, mse_shallow = compute_snr_mse(pred[shallow, blind_mask], truth[shallow, blind_mask])
    snr_deep, mse_deep = compute_snr_mse(pred[deep, blind_mask], truth[deep, blind_mask])

    fault_blind = fault_mask & blind_mask
    gentle_blind = gentle_mask & blind_mask
    snr_fault, mse_fault = compute_snr_mse(pred[:, fault_blind], truth[:, fault_blind])
    snr_gentle, mse_gentle = compute_snr_mse(pred[:, gentle_blind], truth[:, gentle_blind])
    snr_fault_deep, _ = compute_snr_mse(pred[deep, fault_blind], truth[deep, fault_blind])

    # Probe trace (trace 400 -> idx 399) L0 & max_r + lag
    probe_corr = zero_and_max_lag_corr(pred[:, probe_trace_idx], truth[:, probe_trace_idx], dt=dt)

    # Mean L0 across all blind traces
    a = pred[:, blind_mask] - np.mean(pred[:, blind_mask], axis=0, keepdims=True)
    b = truth[:, blind_mask] - np.mean(truth[:, blind_mask], axis=0, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    mean_l0_blind = float(np.mean(np.sum(a * b, axis=0) / np.maximum(den, 1e-20)))

    # Deep spectral diagnostics (600-1200 ms, matching paper Fig. 14)
    spec_deep = spectral_diagnostics(pred, dt=dt, f_signal_band=(5.0, 80.0), f_oob_band=(85.0, 200.0), t_slice=deep)
    spec_obs_deep = spectral_diagnostics(obs, dt=dt, f_signal_band=(5.0, 80.0), f_oob_band=(85.0, 200.0), t_slice=deep)
    spec_true_deep = spectral_diagnostics(truth, dt=dt, f_signal_band=(5.0, 80.0), f_oob_band=(85.0, 200.0), t_slice=deep)

    # Spectral amplitude correlation vs true stationary in deep window (5-80 Hz)
    win = np.hanning(nt - half_t)[:, None]
    nfft = 2048
    freqs = np.fft.rfftfreq(nfft, d=dt)
    m_band = (freqs >= 5.0) & (freqs <= 80.0)
    sp_p = np.mean(np.abs(np.fft.rfft(pred[deep, :] * win, n=nfft, axis=0)), axis=1)[m_band]
    sp_t = np.mean(np.abs(np.fft.rfft(truth[deep, :] * win, n=nfft, axis=0)), axis=1)[m_band]
    sp_p = sp_p / max(float(np.max(sp_p)), 1e-20)
    sp_t = sp_t / max(float(np.max(sp_t)), 1e-20)
    spec_mae_deep = float(np.mean(np.abs(sp_p - sp_t)))

    # Lateral coherence (deep window) vs true lateral coherence
    lat_coh_deep = lateral_coherence_score(pred, t_slice=deep)
    lat_coh_true_deep = lateral_coherence_score(truth, t_slice=deep)

    # Effective operator action check: RMS difference relative to uncompensated input
    rms_delta_vs_obs = float(np.sqrt(np.mean((pred - obs) ** 2)) / max(float(np.sqrt(np.mean(obs ** 2))), 1e-20))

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
        "true_deep_spec_centroid_hz": spec_true_deep["spec_centroid_hz"],
        "deep_spec_slope_db_hz": spec_deep["spec_slope_db_per_hz"],
        "deep_oob_ratio": spec_deep["oob_energy_ratio"],
        "obs_deep_oob_ratio": spec_obs_deep["oob_energy_ratio"],
        "deep_spec_mae": spec_mae_deep,
        "lat_coh_deep": lat_coh_deep,
        "lat_coh_true_deep": lat_coh_true_deep,
        "rms_delta_vs_obs": rms_delta_vs_obs,
    }


def evaluate_volve_field(
    pred_scaled: np.ndarray,
    obs_scaled: np.ndarray,
    dt: float,
    tw: np.ndarray,
    well_trace_idx: np.ndarray,
    ref1: np.ndarray,
    ref_mask: np.ndarray,
) -> Dict[str, float]:
    """Zero-leakage blind-well + spectral + lateral coherence evaluation on real Volve F-11A curtain."""
    nt, nx = pred_scaled.shape
    # Extract compensated seismic trace along deviated well trajectory idx(t)
    t_indices = np.arange(nt)
    well_trace_pred = pred_scaled[t_indices, well_trace_idx]

    # Blind well tie metrics over w1 > 0.1 window (2.08 - 2.95 s)
    corr = zero_and_max_lag_corr(well_trace_pred, ref1, dt=dt, max_lag_ms=28.0, mask=ref_mask)

    # Deep target window: 2.0 - 3.0 s (indices where tw >= 2.0)
    deep_start = int(np.searchsorted(tw, 2.0))
    deep = slice(deep_start, nt)

    # Volve Nyquist = 125 Hz (dt = 4 ms); signal band ~ 8-55 Hz, out-of-band noise ~ 65-120 Hz
    spec_pred = spectral_diagnostics(pred_scaled, dt=dt, f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0), t_slice=deep)
    spec_obs = spectral_diagnostics(obs_scaled, dt=dt, f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0), t_slice=deep)

    oob_growth = float(spec_pred["oob_energy_ratio"] / max(spec_obs["oob_energy_ratio"], 1e-12))
    lat_coh_deep = lateral_coherence_score(pred_scaled, t_slice=deep)
    lat_coh_full = lateral_coherence_score(pred_scaled, t_slice=None)
    rms_delta_vs_obs = float(
        np.sqrt(np.mean((pred_scaled - obs_scaled) ** 2)) / max(float(np.sqrt(np.mean(obs_scaled ** 2))), 1e-20)
    )

    return {
        "well_L0": corr["L0"],
        "well_max_r": corr["max_r"],
        "well_lag_ms": corr["lag_ms"],
        "deep_spec_centroid_hz": spec_pred["spec_centroid_hz"],
        "obs_deep_spec_centroid_hz": spec_obs["spec_centroid_hz"],
        "deep_spec_slope_db_hz": spec_pred["spec_slope_db_per_hz"],
        "deep_oob_ratio": spec_pred["oob_energy_ratio"],
        "oob_growth_vs_obs": oob_growth,
        "lat_coh_deep": lat_coh_deep,
        "lat_coh_full": lat_coh_full,
        "rms_delta_vs_obs": rms_delta_vs_obs,
    }
