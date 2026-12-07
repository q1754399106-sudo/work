"""Prestack gather conditioning: offset-to-angle conversion, smooth parabolic RMO, and oblique t*(t0, theta)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ConditioningResult:
    gather: np.ndarray  # shape (n_time, n_angles)
    angles_deg: np.ndarray
    rmo_c2_s: float
    single_cdp_gather: np.ndarray | None = None


def offset_to_angle_gather(
    offset_gather: np.ndarray,
    t_s: np.ndarray,
    offsets_m: np.ndarray,
    v_int_ms: np.ndarray,
    angle_min_deg: float = 5.0,
    angle_max_deg: float = 32.0,
    angle_step_deg: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert an offset CRP gather (t, x) into a regular incidence-angle gather (t, theta).

    Uses layered RMS/interval velocity straight-to-curved Snell relation:
        sin(theta(t0, x)) = (x * V_int(t0)) / (V_rms(t0)^2 * sqrt(t0^2 + x^2 / V_rms(t0)^2))
    """
    n_t = len(t_s)
    dt = float(t_s[1] - t_s[0])
    v_int = np.asarray(v_int_ms, dtype=np.float64)
    v_rms = np.sqrt(np.cumsum(v_int**2 * dt) / np.maximum(np.cumsum(np.full(n_t, dt)), dt))

    angle_grid = np.arange(angle_min_deg, angle_max_deg + 0.5 * angle_step_deg, angle_step_deg, dtype=np.float64)
    angle_gather = np.zeros((n_t, len(angle_grid)), dtype=np.float64)

    abs_off = np.abs(np.asarray(offsets_m, dtype=np.float64))
    # Fold symmetric split-spread signed offsets (-x and +x) by averaging traces with matching |offset|
    uniq_abs = np.unique(np.round(abs_off, 3))
    g_folded = np.zeros((n_t, len(uniq_abs)), dtype=np.float64)
    for k, uo in enumerate(uniq_abs):
        m = np.isclose(abs_off, uo, atol=1e-2)
        g_folded[:, k] = np.mean(offset_gather[:, m], axis=1)
    abs_off_sorted = uniq_abs
    g_sorted = g_folded

    for i in range(n_t):
        t0 = max(float(t_s[i]), dt)
        vr = max(float(v_rms[i]), 1000.0)
        vi = max(float(v_int[i]), 1000.0)
        denom = (vr**2) * np.sqrt(t0**2 + (abs_off_sorted / vr) ** 2)
        sin_th = np.clip((abs_off_sorted * vi) / np.maximum(denom, 1e-12), 0.0, 0.999)
        th_deg = np.degrees(np.arcsin(sin_th))
        angle_gather[i, :] = np.interp(angle_grid, th_deg, g_sorted[i, :], left=0.0, right=0.0)

    return angle_gather, angle_grid


def mute_angle_range(
    gather: np.ndarray,
    angles_deg: np.ndarray,
    angle_min_deg: float,
    angle_max_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Restrict gather strictly to the linear AVO angle window [angle_min_deg, angle_max_deg]."""
    mask = (angles_deg >= angle_min_deg - 1e-9) & (angles_deg <= angle_max_deg + 1e-9)
    if np.sum(mask) < 3:
        raise ValueError(
            f"Fewer than 3 angle traces remain in [{angle_min_deg}, {angle_max_deg}] deg "
            f"(available range: [{np.min(angles_deg):.1f}, {np.max(angles_deg):.1f}])."
        )
    return gather[:, mask].copy(), angles_deg[mask].copy()


def _fractional_time_shift(trace: np.ndarray, shift_s: float, dt_s: float) -> np.ndarray:
    """Apply exact Fourier fractional shift y(t) = x(t - shift_s) preserving amplitude spectrum."""
    n = len(trace)
    freqs = np.fft.rfftfreq(n, d=dt_s)
    spec = np.fft.rfft(trace)
    shifted = spec * np.exp(-2j * np.pi * freqs * shift_s)
    return np.fft.irfft(shifted, n=n)


def apply_smooth_parabolic_rmo(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    window_s: tuple[float, float],
    max_shift_s: float = 0.008,
) -> tuple[np.ndarray, float]:
    """Fit and remove ONLY a single smooth parabolic velocity RMO: dt(theta) = c2 * sin^2(theta).

    Strictly avoids per-trace trim statics so Q-induced frequency-dependent phase dispersion is preserved.
    """
    dt_s = float(t_s[1] - t_s[0])
    wmask = (t_s >= window_s[0]) & (t_s <= window_s[1])
    sin2 = np.sin(np.radians(angles_deg)) ** 2
    max_sin2 = float(np.max(sin2))
    if max_sin2 <= 1e-6:
        return gather.copy(), 0.0

    # Grid-search global parabolic curvature c2 maximizing semblance energy in window_s
    c2_max = max_shift_s / max_sin2
    c2_grid = np.linspace(-c2_max, c2_max, 41)
    best_c2 = 0.0
    best_score = -np.inf

    sub = gather[wmask, :]
    for c2 in c2_grid:
        aligned = np.empty_like(sub)
        for j in range(sub.shape[1]):
            aligned[:, j] = _fractional_time_shift(sub[:, j], -c2 * float(sin2[j]), dt_s)
        stack = np.sum(aligned, axis=1)
        denom = float(sub.shape[1] * np.sum(aligned**2) + 1e-12)
        semblance = float(np.sum(stack**2) / denom)
        if semblance > best_score:
            best_score = semblance
            best_c2 = float(c2)

    out = np.empty_like(gather)
    for j in range(gather.shape[1]):
        out[:, j] = _fractional_time_shift(gather[:, j], -best_c2 * float(sin2[j]), dt_s)
    return out, best_c2


def compute_oblique_t_star(
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    q_profile: np.ndarray,
    vp_profile_ms: np.ndarray | None = None,
    ref_time_s: float | None = None,
) -> np.ndarray:
    """Compute cumulative oblique two-way attenuation time t*(t0, theta) along exact Snell raypath.

    For a reflection at two-way vertical time t0 recorded at local incidence angle theta in an
    angle gather (consistent with offset_to_angle_gather), Snell's law fixes horizontal slowness
    p(t0, theta) = sin(theta) / Vp(t0), so at every shallower time tau <= t0:
        sin(theta(tau; t0)) = sin(theta) * Vp(tau) / Vp(t0),
        t*(t0, theta) = integral_0^{t0} dtau / (Q(tau) * cos(theta(tau; t0))).

    Args:
        t_s: Uniform two-way time axis (s).
        angles_deg: Local incidence angles (deg).
        q_profile: Interval Q(tau) profile along t_s.
        vp_profile_ms: Optional interval P-wave velocity Vp(tau) (m/s) for exact Snell ray bending.
        ref_time_s: Retained for API compatibility (exact per-t0 Snell uses local Vp(t0) at each t0).
    """
    _ = ref_time_s
    n_t = len(t_s)
    n_a = len(angles_deg)
    dt_s = float(t_s[1] - t_s[0])
    q_safe = np.maximum(np.asarray(q_profile, dtype=np.float64), 5.0)
    inv_q_dt = dt_s / q_safe
    sin_th = np.sin(np.radians(np.asarray(angles_deg, dtype=np.float64)))

    if vp_profile_ms is None:
        sin_loc = np.clip(sin_th, 0.0, 0.95)
        cos_loc = np.sqrt(1.0 - sin_loc**2)
        return np.cumsum(inv_q_dt)[:, None] / np.maximum(cos_loc, 0.2)[None, :]

    vp = np.maximum(np.asarray(vp_profile_ms, dtype=np.float64), 1000.0)
    t_star = np.zeros((n_t, n_a), dtype=np.float64)
    for i in range(n_t):
        v_ratio = vp[: i + 1] / vp[i]
        sin_loc = np.clip(v_ratio[:, None] * sin_th[None, :], 0.0, 0.95)
        cos_loc = np.sqrt(1.0 - sin_loc**2)
        t_star[i, :] = np.sum(inv_q_dt[: i + 1, None] / np.maximum(cos_loc, 0.2), axis=0)

    return t_star


def condition_gather(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ref_window_s: tuple[float, float],
    angle_min_deg: float,
    angle_max_deg: float,
    enable_parabolic_rmo: bool = True,
    max_rmo_shift_s: float = 0.008,
    single_cdp_gather: np.ndarray | None = None,
) -> ConditioningResult:
    """Apply locked conditioning rules: angle mute + optional smooth global parabolic RMO."""
    g_muted, ang_muted = mute_angle_range(gather, angles_deg, angle_min_deg, angle_max_deg)
    c2 = 0.0
    if enable_parabolic_rmo:
        g_cond, c2 = apply_smooth_parabolic_rmo(
            g_muted, t_s, ang_muted, window_s=ref_window_s, max_shift_s=max_rmo_shift_s
        )
    else:
        g_cond = g_muted

    sc_cond: np.ndarray | None = None
    if single_cdp_gather is not None:
        sc_muted, _ = mute_angle_range(single_cdp_gather, angles_deg, angle_min_deg, angle_max_deg)
        if enable_parabolic_rmo and abs(c2) > 0.0:
            dt_s = float(t_s[1] - t_s[0])
            sin2 = np.sin(np.radians(ang_muted)) ** 2
            sc_cond = np.empty_like(sc_muted)
            for j in range(sc_muted.shape[1]):
                sc_cond[:, j] = _fractional_time_shift(sc_muted[:, j], -c2 * float(sin2[j]), dt_s)
        else:
            sc_cond = sc_muted

    return ConditioningResult(
        gather=g_cond,
        angles_deg=ang_muted,
        rmo_c2_s=c2,
        single_cdp_gather=sc_cond,
    )
