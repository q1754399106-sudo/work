"""Q-attenuation modeling, built-in ablation baselines (M0-M4), and plugin hooks for P0 redesign."""

from __future__ import annotations

import importlib
from typing import Any, Callable

import numpy as np

from .conditioning import compute_oblique_t_star
from .config import PipelineConfig


QEstimatorFn = Callable[[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]], np.ndarray]
CompensatorFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]], np.ndarray]


def load_callable_hook(hook_spec: str | None) -> Callable[..., Any] | None:
    """Dynamically load a user callable from 'package.module:function_name'."""
    if not hook_spec:
        return None
    if ":" not in hook_spec:
        raise ValueError(f"Hook spec must have format 'module.path:func_name', got: {hook_spec}")
    mod_name, fn_name = hook_spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    if not callable(fn):
        raise TypeError(f"Loaded object '{hook_spec}' is not callable.")
    return fn


def _gabor_frames(
    n_t: int,
    dt_s: float,
    win_s: float,
    hop_s: float,
) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    n_win = max(int(round(win_s / dt_s)), 16)
    if n_win % 2 == 1:
        n_win += 1
    n_hop = max(int(round(hop_s / dt_s)), 4)
    win = np.hanning(n_win)
    frames: list[tuple[int, int, int]] = []
    pos = 0
    while pos < n_t:
        center = min(pos + n_win // 2, n_t - 1)
        frames.append((pos, min(pos + n_win, n_t), center))
        if pos + n_win >= n_t:
            break
        pos += n_hop
    return frames, win


def apply_forward_q_attenuation(
    gather: np.ndarray,
    t_s: np.ndarray,
    t_star_grid: np.ndarray,
    f_ref_hz: float = 30.0,
    gabor_window_s: float = 0.16,
    gabor_hop_s: float = 0.02,
) -> np.ndarray:
    """Apply non-stationary causal Kjartansson/Futterman constant-Q attenuation along t*(t0, theta)."""
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    frames, win = _gabor_frames(n_t, dt_s, gabor_window_s, gabor_hop_s)
    n_win = len(win)
    n_fft = int(2 ** np.ceil(np.log2(n_win * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    omegas = 2.0 * np.pi * freqs
    w_ref = 2.0 * np.pi * max(f_ref_hz, 1.0)
    log_ratio = np.zeros_like(omegas)
    pos_f = omegas > 0.0
    log_ratio[pos_f] = np.log(omegas[pos_f] / w_ref)

    out = np.zeros_like(gather)
    weight_sum = np.zeros(n_t, dtype=np.float64)

    for start, end, center in frames:
        seg_len = end - start
        w_seg = win[:seg_len]
        weight_sum[start:end] += w_seg**2
        for j in range(n_a):
            ts_val = float(t_star_grid[center, j])
            seg = gather[start:end, j] * w_seg
            spec = np.fft.rfft(seg, n=n_fft)
            amp = np.exp(-0.5 * omegas * ts_val)
            phase = np.exp(1j * (omegas * ts_val / np.pi) * log_ratio)
            rec = np.fft.irfft(spec * amp * phase, n=n_fft)[:seg_len]
            out[start:end, j] += rec * w_seg

    return out / np.maximum(weight_sum[:, None], 1e-12)


def wang_stabilized_inverse_q(
    gather: np.ndarray,
    t_s: np.ndarray,
    t_star_grid: np.ndarray,
    f_ref_hz: float = 30.0,
    sigma2: float = 0.01,
    gabor_window_s: float = 0.16,
    gabor_hop_s: float = 0.02,
    apply_phase: bool = True,
) -> np.ndarray:
    """Conventional Wang (2006) stabilized non-stationary inverse-Q filter (M2 baseline)."""
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    frames, win = _gabor_frames(n_t, dt_s, gabor_window_s, gabor_hop_s)
    n_win = len(win)
    n_fft = int(2 ** np.ceil(np.log2(n_win * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    omegas = 2.0 * np.pi * freqs
    w_ref = 2.0 * np.pi * max(f_ref_hz, 1.0)
    log_ratio = np.zeros_like(omegas)
    pos_f = omegas > 0.0
    log_ratio[pos_f] = np.log(omegas[pos_f] / w_ref)

    out = np.zeros_like(gather)
    weight_sum = np.zeros(n_t, dtype=np.float64)

    for start, end, center in frames:
        seg_len = end - start
        w_seg = win[:seg_len]
        weight_sum[start:end] += w_seg**2
        for j in range(n_a):
            ts_val = float(t_star_grid[center, j])
            seg = gather[start:end, j] * w_seg
            spec = np.fft.rfft(seg, n=n_fft)
            beta = np.exp(-0.5 * omegas * ts_val)
            gain = (beta + sigma2) / (beta**2 + sigma2)
            phase = np.exp(-1j * (omegas * ts_val / np.pi) * log_ratio) if apply_phase else 1.0
            rec = np.fft.irfft(spec * gain * phase, n=n_fft)[:seg_len]
            out[start:end, j] += rec * w_seg

    return out / np.maximum(weight_sum[:, None], 1e-12)


def spectral_balance_zero_phase(
    gather: np.ndarray,
    t_s: np.ndarray,
    f_band_hz: tuple[float, float] = (10.0, 55.0),
    water_level: float = 0.05,
) -> np.ndarray:
    """M1 control option: global zero-phase spectral balancing."""
    n_t, _ = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    n_fft = int(2 ** np.ceil(np.log2(n_t * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    spec = np.fft.rfft(gather, n=n_fft, axis=0)
    mean_amp = np.mean(np.abs(spec), axis=1)
    peak = float(np.max(mean_amp)) + 1e-12

    pass_env = np.zeros_like(freqs)
    f0, f1 = f_band_hz
    m = (freqs >= f0) & (freqs <= f1)
    pass_env[m] = 1.0
    ramp_lo = (freqs >= max(f0 - 5.0, 0.0)) & (freqs < f0)
    ramp_hi = (freqs > f1) & (freqs <= f1 + 5.0)
    if np.any(ramp_lo):
        pass_env[ramp_lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[ramp_lo] - (f0 - 5.0)) / 5.0))
    if np.any(ramp_hi):
        pass_env[ramp_hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[ramp_hi] - f1) / 5.0))

    scale = pass_env / np.maximum(mean_amp / peak, water_level)
    scale = np.minimum(scale, 5.0)
    balanced = np.fft.irfft(spec * scale[:, None], n=n_fft, axis=0)[:n_t, :]
    rms_in = float(np.sqrt(np.mean(gather[:, 0] ** 2))) + 1e-12
    rms_out = float(np.sqrt(np.mean(balanced[:, 0] ** 2))) + 1e-12
    return balanced * (rms_in / rms_out)


def run_ablation_suite(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    vsp_q_profile: np.ndarray,
    vp_profile_ms: np.ndarray | None,
    cfg: PipelineConfig,
    q_estimator: QEstimatorFn | None = None,
    compensator: CompensatorFn | None = None,
    regional_angle_gathers: list[dict[str, Any]] | None = None,
    regional_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Run the locked 5-group field ablation suite (M0..M4) and return (gathers_dict, q_est, diagnostics).

    Defaults to the P0 redesigned production hooks (multi-CMP regional CW-BOSR + frequency-dependent
    Shuey-orthogonal Wiener SatDamp without any hard gain cap). Zero VSP-Q leakage into M3_Proposed.
    """
    from .production_hooks import compensate_satdamp_wiener_p0, estimate_q_cw_bosr_regional_a2eb

    q_fn = q_estimator or estimate_q_cw_bosr_regional_a2eb
    comp_fn = compensator or compensate_satdamp_wiener_p0

    ctx: dict[str, Any] = {
        "f_ref_hz": cfg.experiment.f_ref_hz,
        "ref_window_s": cfg.windows.ref_window_s,
        "target_window_s": cfg.windows.target_window_s,
        "target_horizon_s": cfg.windows.target_horizon_s,
        "gabor_window_s": cfg.operators.gabor_window_s,
        "gabor_hop_s": cfg.operators.gabor_hop_s,
        "eb_noise_floor_freq_hz": cfg.operators.eb_noise_floor_freq_hz,
        "wang_sigma2": cfg.operators.wang_sigma2,
        "regional_n_spatial_blocks": cfg.operators.regional_n_spatial_blocks,
        "vp_profile_ms": vp_profile_ms,
        "regional_angle_gathers": regional_angle_gathers,
        "regional_meta": regional_meta or {},
        "diagnostics": {},
    }

    # Blind CW-BOSR Q estimation (zero well/VSP Q leakage)
    q_est = np.asarray(q_fn(gather, t_s, angles_deg, ctx), dtype=np.float64)

    # Oblique raypath t*(t0, theta) for blind Q and VSP Oracle Q
    t_star_est = compute_oblique_t_star(
        t_s, angles_deg, q_est, vp_profile_ms=vp_profile_ms, ref_time_s=cfg.windows.target_horizon_s
    )
    t_star_vsp = compute_oblique_t_star(
        t_s, angles_deg, vsp_q_profile, vp_profile_ms=vp_profile_ms, ref_time_s=cfg.windows.target_horizon_s
    )
    t_star_zero = np.repeat(
        compute_oblique_t_star(t_s, np.array([0.0]), q_est, vp_profile_ms=None),
        len(angles_deg),
        axis=1,
    )

    # M0: Raw uncompensated lower bound
    m0_raw = gather.copy()

    # M1: Zero-offset inverse-Q OR global zero-phase spectral balance control
    if cfg.operators.m1_mode == "spectral_balance":
        m1_ctrl = spectral_balance_zero_phase(gather, t_s)
    else:
        m1_ctrl = wang_stabilized_inverse_q(
            gather,
            t_s,
            t_star_zero,
            f_ref_hz=cfg.experiment.f_ref_hz,
            sigma2=cfg.operators.wang_sigma2,
            gabor_window_s=cfg.operators.gabor_window_s,
            gabor_hop_s=cfg.operators.gabor_hop_s,
        )

    # M2: Conventional stabilized oblique inverse-Q (same blind CW-BOSR Q, fixed sigma^2)
    m2_conv = wang_stabilized_inverse_q(
        gather,
        t_s,
        t_star_est,
        f_ref_hz=cfg.experiment.f_ref_hz,
        sigma2=cfg.operators.wang_sigma2,
        gabor_window_s=cfg.operators.gabor_window_s,
        gabor_hop_s=cfg.operators.gabor_hop_s,
    )

    # M3: Proposed (Blind regional CW-BOSR Q + frequency-dependent Wiener SatDamp, zero VSP Q leakage)
    m3_prop = np.asarray(comp_fn(gather, t_s, angles_deg, q_est, t_star_est, ctx), dtype=np.float64)

    # M4: Oracle (VSP-Q + frequency-dependent Wiener SatDamp)
    m4_oracle = np.asarray(comp_fn(gather, t_s, angles_deg, vsp_q_profile, t_star_vsp, ctx), dtype=np.float64)

    return (
        {
            "M0_Raw": m0_raw,
            "M1_Ctrl": m1_ctrl,
            "M2_ConvInvQ": m2_conv,
            "M3_Proposed": m3_prop,
            "M4_Oracle": m4_oracle,
        },
        q_est,
        ctx.get("diagnostics", {}),
    )
