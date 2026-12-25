"""Zero-omission evaluation metrics for Round 5 PCDL-AC (pcdl_ac_adaptive_lat_20261225).

Reuses Round 4 evaluate_2d_synthetic & evaluate_volve_field and adds:
- Non-empty assertion for fault_mask & blind_mask and gentle_mask & blind_mask
- Per-blind-trace zero_and_max_lag_corr -> abs_lag_ms_p95 (preserving probe_lag_ms for compatibility)
- F3 controlled step-fault evaluation (wrong-extrapolation E, throw absolute error, peak relative amplitude error)
- Seed-block bootstrap 95% percentile CI (10,000 iters, seed=53001) & exact 256 sign-flip test for 8 Volve clusters
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from physics_ops import apply_band_filter_np, build_multiband_masks, compute_snr_mse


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
    require_nonempty_submasks: bool = True,
) -> Dict[str, float]:
    nt, nx = truth.shape
    half_t = nt // 2
    shallow, deep = slice(0, half_t), slice(half_t, nt)
    probe_idx = min(max(int(probe_trace_idx), 0), nx - 1)

    bmask = np.asarray(blind_mask, dtype=bool)
    fmask = np.asarray(fault_mask, dtype=bool)
    gmask = np.asarray(gentle_mask, dtype=bool)
    if not np.any(bmask):
        raise AssertionError("blind_mask is empty!")

    fb, gb = fmask & bmask, gmask & bmask
    if require_nonempty_submasks:
        assert np.any(fb), "fault_mask & blind_mask intersection is empty!"
        assert np.any(gb), "gentle_mask & blind_mask intersection is empty!"

    snr_full, mse_full = compute_snr_mse(pred, truth)
    snr_blind, mse_blind = compute_snr_mse(pred[:, bmask], truth[:, bmask])
    snr_shallow, mse_shallow = compute_snr_mse(pred[shallow, bmask], truth[shallow, bmask])
    snr_deep, mse_deep = compute_snr_mse(pred[deep, bmask], truth[deep, bmask])

    snr_fault, mse_fault = compute_snr_mse(pred[:, fb], truth[:, fb]) if np.any(fb) else (snr_blind, mse_blind)
    snr_gentle, mse_gentle = compute_snr_mse(pred[:, gb], truth[:, gb]) if np.any(gb) else (snr_blind, mse_blind)
    snr_fault_deep, _ = compute_snr_mse(pred[deep, fb], truth[deep, fb]) if np.any(fb) else (snr_deep, mse_deep)

    probe_corr = zero_and_max_lag_corr(pred[:, probe_idx], truth[:, probe_idx], dt=dt)

    # Round 5: per-blind-trace zero_and_max_lag_corr -> abs_lag_ms P95
    blind_indices = np.where(bmask)[0]
    abs_lags = np.empty(len(blind_indices), dtype=np.float64)
    blind_l0s = np.empty(len(blind_indices), dtype=np.float64)
    blind_maxrs = np.empty(len(blind_indices), dtype=np.float64)
    for k, ti in enumerate(blind_indices):
        cc = zero_and_max_lag_corr(pred[:, ti], truth[:, ti], dt=dt, max_lag_ms=20.0)
        abs_lags[k] = abs(cc["lag_ms"])
        blind_l0s[k] = cc["L0"]
        blind_maxrs[k] = cc["max_r"]

    mean_l0_blind = float(np.mean(blind_l0s))
    mean_maxr_blind = float(np.mean(blind_maxrs))
    abs_lag_ms_p95 = float(np.percentile(abs_lags, 95))
    abs_lag_ms_mean = float(np.mean(abs_lags))
    abs_lag_ms_max = float(np.max(abs_lags))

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
        "mean_maxr_blind": mean_maxr_blind,
        "abs_lag_ms_p95": abs_lag_ms_p95,
        "abs_lag_ms_mean": abs_lag_ms_mean,
        "abs_lag_ms_max": abs_lag_ms_max,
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


def evaluate_step_fault(
    pred: np.ndarray,
    truth: np.ndarray,
    obs: np.ndarray,
    dt: float = 0.001,
    throw_ms: float = 30.0,
    fault_left_idx: int = 110,
    dip_ms_per_trace: float = 0.3,
    events_ms_amp: Sequence[Tuple[float, float]] = ((300.0, 1.0), (600.0, -0.8), (900.0, 0.6)),
    eval_half_traces: int = 4,
    e_win_half_ms: float = 6.0,
    pick_win_half_ms: float = 12.0,
) -> Dict[str, object]:
    """F3 controlled step-fault evaluation:
    - Wrong-extrapolation error E (left, right, combined; None for throw_ms == 0)
    - Throw absolute error (ms) & peak relative amplitude error across 3 events (marks failure if no same-polarity peak)
    - Full-section SNR, OOB, and lateral coherence
    """
    pred_f = np.asarray(pred, dtype=np.float64)
    truth_f = np.asarray(truth, dtype=np.float64)
    obs_f = np.asarray(obs, dtype=np.float64)
    nt, nx = truth_f.shape
    t_ms = np.arange(nt, dtype=np.float64) * (dt * 1000.0)

    left_traces = list(range(fault_left_idx - eval_half_traces + 1, fault_left_idx + 1))   # 107..110
    right_traces = list(range(fault_left_idx + 1, fault_left_idx + eval_half_traces + 1))  # 111..114

    snr_full, mse_full = compute_snr_mse(pred_f, truth_f)
    spec_pred = spectral_diagnostics(pred_f, dt=dt, f_signal_band=(5.0, 80.0), f_oob_band=(85.0, 200.0))
    spec_obs = spectral_diagnostics(obs_f, dt=dt, f_signal_band=(5.0, 80.0), f_oob_band=(85.0, 200.0))

    # Wrong-extrapolation metric E (skip for throw_ms == 0)
    if abs(float(throw_ms)) < 1e-9:
        e_left = None
        e_right = None
        e_both = None
    else:
        num_l = den_l = num_r = den_r = 0.0
        for t0, _ in events_ms_amp:
            for i in left_traces:
                t_true = t0 + dip_ms_per_trace * (i - fault_left_idx)
                t_err = t_true + float(throw_ms)
                m_err = np.abs(t_ms - t_err) <= e_win_half_ms + 1e-9
                m_true = np.abs(t_ms - t_true) <= e_win_half_ms + 1e-9
                num_l += float(np.sum((pred_f[m_err, i] - truth_f[m_err, i]) ** 2))
                den_l += float(np.sum(truth_f[m_true, i] ** 2))
            for i in right_traces:
                t_true = t0 + dip_ms_per_trace * (i - fault_left_idx) + float(throw_ms)
                t_err = t0 + dip_ms_per_trace * (i - fault_left_idx)
                m_err = np.abs(t_ms - t_err) <= e_win_half_ms + 1e-9
                m_true = np.abs(t_ms - t_true) <= e_win_half_ms + 1e-9
                num_r += float(np.sum((pred_f[m_err, i] - truth_f[m_err, i]) ** 2))
                den_r += float(np.sum(truth_f[m_true, i] ** 2))
        e_left = math.sqrt(num_l / max(den_l, 1e-30))
        e_right = math.sqrt(num_r / max(den_r, 1e-30))
        e_both = math.sqrt((num_l + num_r) / max(den_l + den_r, 1e-30))

    # Throw estimation & peak amplitude preservation (same-polarity extremum within +-12 ms)
    throw_errs: List[float] = []
    amp_rel_errs: List[float] = []
    pick_failed = False
    n_failed_picks = 0

    for t0, amp in events_ms_amp:
        pol = 1.0 if amp >= 0.0 else -1.0
        left_detrended: List[float] = []
        right_detrended: List[float] = []

        for side_traces, shift, bucket in (
            (left_traces, 0.0, left_detrended),
            (right_traces, float(throw_ms), right_detrended),
        ):
            for i in side_traces:
                trend = dip_ms_per_trace * (i - fault_left_idx)
                t_true = t0 + trend + shift
                idx_win = np.where(np.abs(t_ms - t_true) <= pick_win_half_ms + 1e-9)[0]
                sig_p = pred_f[idx_win, i] * pol
                sig_t = truth_f[idx_win, i] * pol
                best_k = int(np.argmax(sig_p))
                if sig_p[best_k] <= 0.0:
                    pick_failed = True
                    n_failed_picks += 1
                else:
                    t_pick = float(t_ms[idx_win[best_k]])
                    bucket.append(t_pick - trend)
                    true_peak = float(np.max(sig_t))
                    amp_rel_errs.append(abs(float(sig_p[best_k]) - true_peak) / max(abs(true_peak), 1e-12))

        if len(left_detrended) == len(left_traces) and len(right_detrended) == len(right_traces):
            est_throw = float(np.median(right_detrended) - np.median(left_detrended))
            throw_errs.append(abs(est_throw - float(throw_ms)))

    return {
        "snr_full": float(snr_full),
        "mse_full": float(mse_full),
        "E_left": None if e_left is None else float(e_left),
        "E_right": None if e_right is None else float(e_right),
        "E_both": None if e_both is None else float(e_both),
        "throw_abs_err_ms": float(np.mean(throw_errs)) if (not pick_failed and len(throw_errs) == len(events_ms_amp)) else float("nan"),
        "peak_rel_amp_err": float(np.mean(amp_rel_errs)) if (not pick_failed and len(amp_rel_errs) > 0) else float("nan"),
        "peak_pick_failed": bool(pick_failed),
        "n_failed_picks": int(n_failed_picks),
        "oob_growth_vs_obs": float(spec_pred["oob_energy_ratio"] / max(spec_obs["oob_energy_ratio"], 1e-12)),
        "lat_coh_full": lateral_coherence_score(pred_f, t_slice=None),
    }


def extract_curtain_well_trace(section: np.ndarray, well_trace_idx: np.ndarray, half_avg: int = 1) -> np.ndarray:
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


def seed_block_bootstrap_ci(
    seed_diffs: Sequence[float],
    n_boot: int = 10000,
    seed: int = 53001,
) -> Dict[str, object]:
    """Descriptive 95% percentile CI by resampling whole-seed aggregates (n_boot=10000, seed=53001)."""
    d = np.asarray(seed_diffs, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = np.mean(d[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_seeds": int(n),
        "per_seed_diffs": [float(v) for v in d],
        "mean": float(np.mean(d)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_pos": int(np.sum(d > 0.0)),
    }


def exact_cluster_sign_flip_pvalue(cluster_diffs: Sequence[float]) -> Dict[str, float]:
    """Exact two-sided paired sign-flip permutation test (2^8 = 256 flips for 8 Volve spatial clusters)."""
    d = np.asarray(cluster_diffs, dtype=np.float64)
    n = len(d)
    obs = abs(float(np.mean(d)))
    n_ge = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        stat = abs(float(np.mean(d * np.asarray(signs, dtype=np.float64))))
        if stat >= obs - 1e-15:
            n_ge += 1
    return {
        "n_clusters": int(n),
        "mean_diff": float(np.mean(d)),
        "n_pos": int(np.sum(d > 0.0)),
        "n_permutations": int(total),
        "p_exact_twosided": float(n_ge / total),
    }


def paired_stats_summary(x_new: Sequence[float], x_ref: Sequence[float], seed: int = 53001) -> Dict[str, float]:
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
        p_ttest = float(stats.ttest_rel(a, b).pvalue)
    else:
        p_ttest = 1.0

    nz = d[np.abs(d) > 1e-15]
    if len(nz) >= 3:
        p_wilcoxon = float(stats.wilcoxon(nz, alternative="two-sided", method="auto").pvalue)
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


def compute_multiband_errors(
    pred: np.ndarray,
    truth: np.ndarray,
    dt: float,
    f_max_hz: float,
    blind_mask: Optional[np.ndarray] = None,
    pad_ms: float = 64.0,
) -> Dict[str, object]:
    """Compute low/mid/high band relative Frobenius errors ||B_j(pred - truth)||_F / ||B_j truth||_F
    and band RMS ratios RMS(B_j pred) / RMS(B_j truth) on blind traces.
    Marks any band with insufficient ground-truth energy as non-evaluable.
    """
    p_arr = np.asarray(pred, dtype=np.float64)
    t_arr = np.asarray(truth, dtype=np.float64)
    if blind_mask is not None:
        bm = np.asarray(blind_mask, dtype=bool)
        p_arr = p_arr[:, bm]
        t_arr = t_arr[:, bm]
    nt = t_arr.shape[0]
    pad = min(int(round((float(pad_ms) / 1000.0) / float(dt))), max(nt - 2, 0))
    n_pad = nt + 2 * pad
    masks = build_multiband_masks(n_pad=n_pad, dt=dt, f_max_hz=f_max_hz)

    tot_norm = float(np.linalg.norm(t_arr))
    out: Dict[str, object] = {"f_max_hz": float(f_max_hz), "n_non_evaluable_bands": 0}
    for bname in ("low", "mid", "high"):
        bp = apply_band_filter_np(p_arr, masks[bname], pad=pad)
        bt = apply_band_filter_np(t_arr, masks[bname], pad=pad)
        t_norm = float(np.linalg.norm(bt))
        if t_norm < 1e-8 * max(tot_norm, 1e-12):
            out[f"{bname}_evaluable"] = False
            out[f"{bname}_rel_err"] = None
            out[f"{bname}_rms_ratio"] = None
            out["n_non_evaluable_bands"] = int(out["n_non_evaluable_bands"]) + 1
        else:
            out[f"{bname}_evaluable"] = True
            out[f"{bname}_rel_err"] = float(np.linalg.norm(bp - bt) / t_norm)
            rms_p = float(np.sqrt(np.mean(bp ** 2)))
            rms_t = float(np.sqrt(np.mean(bt ** 2)))
            out[f"{bname}_rms_ratio"] = float(rms_p / max(rms_t, 1e-30))
    return out

