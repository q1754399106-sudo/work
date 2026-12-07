"""Gate 0 prestack true-amplitude, preprocessing history, and spectral-decay physics audit."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import PipelineConfig


RED_FLAG_HEADER_PATTERNS = (
    ("AGC", r"(?<!NO\s)(?<!WITHOUT\s)\bAGC\b"),
    ("AUTOMATIC GAIN", r"(?<!NO\s)(?<!WITHOUT\s)\bAUTOMATIC\s+GAIN\b"),
    ("SPECBAL", r"(?<!NO\s)(?<!WITHOUT\s)\bSPECBAL\b"),
    ("SPECTRAL BALANCING", r"(?<!NO\s)(?<!WITHOUT\s)\bSPECTRAL\s+BALANC"),
    ("WHITENING", r"(?<!NO\s)(?<!WITHOUT\s)\bWHITEN"),
    ("INVERSE Q", r"(?<!NO\s)(?<!WITHOUT\s)\b(INVERSE[\s\-]?Q|INV[\s\-]?Q|Q[\s\-]?COMP)"),
)


@dataclass
class Gate0Report:
    passed: bool
    trigger_gate2: bool
    header_flags: list[str] = field(default_factory=list)
    near_centroid_hz: float = 0.0
    far_centroid_hz: float = 0.0
    spectral_slope_drop: float = 0.0
    rms_step_jump_ratio: float = 1.0
    raw_near_well_corr: float | None = None
    raw_near_lag_ms: float | None = None
    messages: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _window_mask(t_s: np.ndarray, win: tuple[float, float]) -> np.ndarray:
    return (t_s >= win[0]) & (t_s <= win[1])


def _centroid_and_slope(
    traces: np.ndarray,
    dt_s: float,
    f_band: tuple[float, float] = (8.0, 55.0),
) -> tuple[float, float]:
    """Compute amplitude spectral centroid (Hz) and log-amplitude slope inside coherent signal band."""
    n_t = traces.shape[0]
    win = np.hanning(n_t)[:, None]
    n_fft = max(int(2 ** np.ceil(np.log2(n_t * 2))), 256)
    spec = np.abs(np.fft.rfft(traces * win, n=n_fft, axis=0))
    mean_spec = np.mean(spec, axis=1)
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    peak = float(np.max(mean_spec)) + 1e-12
    # Restrict to coherent signal band (>15% peak) to avoid high-frequency noise floor bias
    m = (freqs >= f_band[0]) & (freqs <= f_band[1]) & (mean_spec >= 0.15 * peak)
    if np.sum(m) < 4:
        m = (freqs >= f_band[0]) & (freqs <= min(f_band[1], 45.0)) & (mean_spec > 0)
    if np.sum(m) < 4:
        return 0.0, 0.0
    f_use = freqs[m]
    s_use = mean_spec[m]
    centroid = float(np.sum(f_use * s_use) / np.maximum(np.sum(s_use), 1e-12))
    slope = float(np.polyfit(f_use, np.log(s_use + 1e-12), 1)[0])
    return centroid, slope


def _check_rms_gain_steps(near_stack: np.ndarray, t_s: np.ndarray, win_s: float = 0.25) -> float:
    """Detect abrupt window-to-window RMS jumps indicative of aggressive AGC or piecewise scaling."""
    dt = float(t_s[1] - t_s[0])
    n_step = max(int(round(win_s / dt)), 8)
    rms_vals: list[float] = []
    for start in range(0, len(near_stack) - n_step + 1, n_step):
        seg = near_stack[start : start + n_step]
        r = float(np.sqrt(np.mean(seg**2)))
        if r > 1e-12:
            rms_vals.append(r)
    if len(rms_vals) < 3:
        return 1.0
    ratios = [max(rms_vals[i + 1] / rms_vals[i], rms_vals[i] / rms_vals[i + 1]) for i in range(len(rms_vals) - 1)]
    return float(np.max(ratios))


def run_gate0_audit(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    cfg: PipelineConfig,
    ebcdic_header: str = "",
    zero_offset_synthetic: np.ndarray | None = None,
) -> Gate0Report:
    """Execute Gate 0 true-amplitude and preprocessing audit before compensation."""
    dt_s = float(t_s[1] - t_s[0])
    messages: list[str] = []

    # 1. EBCDIC header scan (negation-aware so 'NO AGC' is not falsely flagged)
    header_upper = ebcdic_header.upper()
    header_flags = [name for name, pat in RED_FLAG_HEADER_PATTERNS if re.search(pat, header_upper)]
    if header_flags:
        messages.append(
            f"[WARN] SEG-Y EBCDIC header mentions potentially non-true-amplitude ops: {', '.join(header_flags)}"
        )
    else:
        messages.append("[OK] SEG-Y EBCDIC header contains no obvious AGC/whitening/inv-Q red flags.")

    # 2. Near-vs-far physical attenuation slope check in target window
    tar_mask = _window_mask(t_s, cfg.windows.target_window_s)
    near_mask = (angles_deg >= cfg.conditioning.angle_min_deg) & (angles_deg <= 15.0)
    far_mask = (angles_deg >= 22.0) & (angles_deg <= cfg.conditioning.angle_max_deg)
    if not np.any(near_mask):
        near_mask = angles_deg <= np.percentile(angles_deg, 35)
    if not np.any(far_mask):
        far_mask = angles_deg >= np.percentile(angles_deg, 65)

    near_tar = gather[np.ix_(tar_mask, near_mask)]
    far_tar = gather[np.ix_(tar_mask, far_mask)]
    near_fc, near_slope = _centroid_and_slope(near_tar, dt_s)
    far_fc, far_slope = _centroid_and_slope(far_tar, dt_s)
    # Positive drop means far-angle log spectrum decays faster with frequency than near-angle (physical Q)
    slope_drop = near_slope - far_slope

    if slope_drop >= cfg.gates_and_thresholds.gate0_min_spectral_slope_drop and near_fc >= far_fc - 1.5:
        messages.append(
            f"[OK] Physical near->far attenuation detected: near fc={near_fc:.2f} Hz, "
            f"far fc={far_fc:.2f} Hz, log-slope drop={slope_drop:.5f} /Hz."
        )
        spectral_ok = True
    else:
        messages.append(
            f"[FAIL] Far-angle spectrum does NOT show expected physical Q decay vs near-angle "
            f"(near fc={near_fc:.2f} Hz, far fc={far_fc:.2f} Hz, log-slope drop={slope_drop:.5f}). "
            "Gather may have undergone prior inverse-Q or aggressive offset-dependent whitening."
        )
        spectral_ok = False

    # 3. Near-stack RMS envelope smoothness check
    near_stack = np.mean(gather[:, near_mask], axis=1)
    rms_jump = _check_rms_gain_steps(near_stack, t_s)
    if rms_jump > 8.0:
        messages.append(f"[WARN] Large window-to-window RMS jump ({rms_jump:.2f}x) detected in near stack.")
    else:
        messages.append(f"[OK] Near-stack RMS decay envelope smooth (max adjacent ratio={rms_jump:.2f}x).")

    # 4. Raw near-angle well-tie baseline (if zero-offset synthetic provided)
    raw_corr: float | None = None
    raw_lag_ms: float | None = None
    tie_ok = True
    if zero_offset_synthetic is not None:
        ref_mask = _window_mask(t_s, cfg.windows.ref_window_s)
        joint_mask = ref_mask | tar_mask
        a = near_stack[joint_mask] - np.mean(near_stack[joint_mask])
        b = zero_offset_synthetic[joint_mask] - np.mean(zero_offset_synthetic[joint_mask])
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom > 1e-12:
            xcorr = np.correlate(a, b, mode="full") / denom
            lags = np.arange(-(len(a) - 1), len(a))
            max_lag_samp = min(int(round(0.020 / dt_s)), len(a) - 1)
            center = len(a) - 1
            sub = xcorr[center - max_lag_samp : center + max_lag_samp + 1]
            sub_lags = lags[center - max_lag_samp : center + max_lag_samp + 1]
            best_i = int(np.argmax(sub))
            raw_corr = float(sub[best_i])
            raw_lag_ms = float(sub_lags[best_i] * dt_s * 1000.0)
            tie_ok = raw_corr >= cfg.gates_and_thresholds.gate0_min_raw_near_corr
            tag = "OK" if tie_ok else "WARN"
            messages.append(
                f"[{tag}] Raw near-angle well tie: max r={raw_corr:.3f} at lag={raw_lag_ms:+.1f} ms "
                f"(threshold >= {cfg.gates_and_thresholds.gate0_min_raw_near_corr:.2f})."
            )

    trigger_gate2 = (not spectral_ok) and bool(header_flags)
    passed = spectral_ok and tie_ok and not trigger_gate2
    return Gate0Report(
        passed=passed,
        trigger_gate2=trigger_gate2,
        header_flags=header_flags,
        near_centroid_hz=near_fc,
        far_centroid_hz=far_fc,
        spectral_slope_drop=slope_drop,
        rms_step_jump_ratio=rms_jump,
        raw_near_well_corr=raw_corr,
        raw_near_lag_ms=raw_lag_ms,
        messages=messages,
        diagnostics={
            "near_slope": near_slope,
            "far_slope": far_slope,
        },
    )
