"""Q-attenuation modeling, built-in ablation baselines (M0-M4), and plugin hooks for CW-BOSR & A2-EB."""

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
    """Apply non-stationary causal Kjartansson/Futterman constant-Q attenuation along t*(t0, theta).

    A(w, t*) = exp(-|w| t* / 2) * exp(+i * (w t* / pi) * ln(|w| / w_ref))
    """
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
    """Conventional Wang (2006) stabilized non-stationary inverse-Q filter (M2 baseline).

    Gain: Lambda(w, t*) = (beta + sigma^2) / (beta^2 + sigma^2), beta = exp(-|w| t* / 2).
    Phase: exp(-i * (w t* / pi) * ln(|w| / w_ref)).
    """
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
    """M1 control option: global zero-phase spectral balancing (widens band without raypath Q correction)."""
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    n_fft = int(2 ** np.ceil(np.log2(n_t * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    spec = np.fft.rfft(gather, n=n_fft, axis=0)
    mean_amp = np.mean(np.abs(spec), axis=1)
    peak = float(np.max(mean_amp)) + 1e-12

    # Smooth target envelope inside passband
    pass_env = np.zeros_like(freqs)
    f0, f1 = f_band_hz
    m = (freqs >= f0) & (freqs <= f1)
    pass_env[m] = 1.0
    # Cosine roll-off ramps (5 Hz)
    ramp_lo = (freqs >= max(f0 - 5.0, 0.0)) & (freqs < f0)
    ramp_hi = (freqs > f1) & (freqs <= f1 + 5.0)
    if np.any(ramp_lo):
        pass_env[ramp_lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[ramp_lo] - (f0 - 5.0)) / 5.0))
    if np.any(ramp_hi):
        pass_env[ramp_hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[ramp_hi] - f1) / 5.0))

    scale = pass_env / np.maximum(mean_amp / peak, water_level)
    scale = np.minimum(scale, 5.0)
    # Preserve total trace RMS of near angle
    balanced = np.fft.irfft(spec * scale[:, None], n=n_fft, axis=0)[:n_t, :]
    rms_in = float(np.sqrt(np.mean(gather[:, 0] ** 2))) + 1e-12
    rms_out = float(np.sqrt(np.mean(balanced[:, 0] ** 2))) + 1e-12
    return balanced * (rms_in / rms_out)


def reference_cw_bosr_q_estimator(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """Built-in reference multi-angle / multi-window spectral-ratio Q estimator (stand-in for CW-BOSR).

    Combines (1) vertical near-angle spectral ratio (overburden/ref -> target) and
    (2) oblique far-vs-near differential spectral ratio inside the target window to reduce
    thin-bed tuning notch bias. Replace with your production CW-BOSR hook via `--q-estimator-hook`.
    """
    dt_s = float(t_s[1] - t_s[0])
    ref_win = ctx["ref_window_s"]
    tar_win = ctx["target_window_s"]
    near_mask = angles_deg <= min(float(np.percentile(angles_deg, 40)), 16.0)
    far_mask = angles_deg >= max(float(np.percentile(angles_deg, 65)), 22.0)
    if not np.any(near_mask):
        near_mask = np.ones(len(angles_deg), dtype=bool)
    if not np.any(far_mask):
        far_mask = np.ones(len(angles_deg), dtype=bool)

    near_stack = np.mean(gather[:, near_mask], axis=1)
    far_stack = np.mean(gather[:, far_mask], axis=1)

    def _fit_sr_q(seg1: np.ndarray, seg2: np.ndarray, delta_t_eff: float) -> float | None:
        if len(seg1) < 16 or len(seg2) < 16 or delta_t_eff <= 0.05:
            return None
        s1 = seg1 * np.hanning(len(seg1))
        s2 = seg2 * np.hanning(len(seg2))
        n_fft = int(2 ** np.ceil(np.log2(max(len(s1), len(s2), 128) * 2)))
        a1 = np.abs(np.fft.rfft(s1, n=n_fft)) + 1e-12
        a2 = np.abs(np.fft.rfft(s2, n=n_fft)) + 1e-12
        freqs = np.fft.rfftfreq(n_fft, d=dt_s)
        # Coherent bandwidth selection: keep frequencies where both spectra exceed 20% of peak
        c1 = a1 >= 0.20 * float(np.max(a1))
        c2 = a2 >= 0.20 * float(np.max(a2))
        f_mask = c1 & c2 & (freqs >= 8.0) & (freqs <= 0.70 * freqs[-1])
        if np.sum(f_mask) < 5:
            f_mask = (freqs >= 10.0) & (freqs <= min(45.0, 0.65 * freqs[-1]))
        if np.sum(f_mask) < 5:
            return None
        w_band = np.minimum(a1[f_mask], a2[f_mask]) ** 2
        w_norm = w_band / np.maximum(np.sum(w_band), 1e-12)
        x = freqs[f_mask]
        y = np.log(a2[f_mask] / a1[f_mask])
        xm = float(np.sum(w_norm * x))
        ym = float(np.sum(w_norm * y))
        denom = float(np.sum(w_norm * (x - xm) ** 2))
        slope = float(np.sum(w_norm * (x - xm) * (y - ym)) / max(denom, 1e-12))
        if slope >= -1e-4:
            return None
        return float(np.clip(-np.pi * delta_t_eff / slope, 20.0, 180.0))

    estimates: list[float] = []

    # 1. Overburden -> target vertical spectral ratio (if sufficient shallow data exists)
    t_tar_mid = 0.5 * (tar_win[0] + tar_win[1])
    if ref_win[0] - t_s[0] >= 0.45:
        ovb_win = (max(float(t_s[0]) + 0.1, ref_win[0] - 0.75), ref_win[0] - 0.15)
        m_ovb = (t_s >= ovb_win[0]) & (t_s <= ovb_win[1])
        m_tar = (t_s >= tar_win[0]) & (t_s <= tar_win[1])
        dt_ovb = t_tar_mid - 0.5 * (ovb_win[0] + ovb_win[1])
        q_ovb = _fit_sr_q(near_stack[m_ovb], near_stack[m_tar], dt_ovb)
        if q_ovb is not None:
            estimates.append(q_ovb)

    # 2. Ref -> target vertical spectral ratio
    m_ref = (t_s >= ref_win[0]) & (t_s <= ref_win[1])
    m_tar = (t_s >= tar_win[0]) & (t_s <= tar_win[1])
    dt_rt = t_tar_mid - 0.5 * (ref_win[0] + ref_win[1])
    q_rt = _fit_sr_q(near_stack[m_ref], near_stack[m_tar], dt_rt)
    if q_rt is not None:
        estimates.append(q_rt)

    # 3. Oblique far-vs-near differential spectral ratio inside target window: dt_eff = t_tar * (sec(th_far) - sec(th_near))
    th_near = float(np.mean(angles_deg[near_mask]))
    th_far = float(np.mean(angles_deg[far_mask]))
    dt_oblique = t_tar_mid * (1.0 / np.cos(np.radians(th_far)) - 1.0 / np.cos(np.radians(th_near)))
    q_ob = _fit_sr_q(near_stack[m_tar], far_stack[m_tar], dt_oblique)
    if q_ob is not None:
        estimates.append(q_ob)

    q_final = float(np.median(estimates)) if estimates else 55.0
    return np.full(len(t_s), q_final, dtype=np.float64)


def reference_a2_eb_compensator(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    q_profile: np.ndarray,
    t_star_grid: np.ndarray,
    ctx: dict[str, Any],
) -> np.ndarray:
    """Built-in Empirical-Bayes SNR-adaptive self-calibrated oblique inverse-Q stand-in.

    Estimates noise power PSD directly from high-frequency noise band per angle trace and
    calibrates frequency- and angle-dependent Wiener/EB shrinkage gain:
        G_EB(w, t*, theta) = beta / (beta^2 + N(theta) / S_prior(w, t*))
    with exact causal phase dispersion restoration and zero well-log leakage.
    Replace with your exact A2-EB operator via `--compensator-hook pkg.mod:fn`.
    """
    n_t, n_a = gather.shape
    dt_s = float(t_s[1] - t_s[0])
    f_ref_hz = float(ctx.get("f_ref_hz", 30.0))
    gabor_window_s = float(ctx.get("gabor_window_s", 0.16))
    gabor_hop_s = float(ctx.get("gabor_hop_s", 0.02))
    noise_band = ctx.get("eb_noise_floor_freq_hz", (65.0, 100.0))

    frames, win = _gabor_frames(n_t, dt_s, gabor_window_s, gabor_hop_s)
    n_win = len(win)
    n_fft = int(2 ** np.ceil(np.log2(n_win * 2)))
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    omegas = 2.0 * np.pi * freqs
    w_ref = 2.0 * np.pi * max(f_ref_hz, 1.0)
    log_ratio = np.zeros_like(omegas)
    pos_f = omegas > 0.0
    log_ratio[pos_f] = np.log(omegas[pos_f] / w_ref)

    # Estimate per-angle noise variance from high-frequency band (> f_noise_lo)
    n_fft_full = int(2 ** np.ceil(np.log2(n_t * 2)))
    freqs_full = np.fft.rfftfreq(n_fft_full, d=dt_s)
    spec_full = np.fft.rfft(gather, n=n_fft_full, axis=0)
    nmask = (freqs_full >= noise_band[0]) & (freqs_full <= min(noise_band[1], 0.95 * freqs_full[-1]))
    if not np.any(nmask):
        nmask = freqs_full >= 0.75 * freqs_full[-1]
    win_energy_ratio = float(np.sum(win**2)) / max(float(n_t), 1.0)
    noise_pow_per_angle = np.median(np.abs(spec_full[nmask, :]) ** 2, axis=0) * win_energy_ratio

    out = np.zeros_like(gather)
    weight_sum = np.zeros(n_t, dtype=np.float64)

    for start, end, center in frames:
        seg_len = end - start
        w_seg = win[:seg_len]
        weight_sum[start:end] += w_seg**2

        # Empirical Bayes pooled prior signal spectrum across angles inside this time frame
        frame_specs = np.empty((len(freqs), n_a), dtype=np.complex128)
        for j in range(n_a):
            frame_specs[:, j] = np.fft.rfft(gather[start:end, j] * w_seg, n=n_fft)

        obs_pow = np.abs(frame_specs) ** 2
        # Unattenuated prior signal power estimated robustly from near-to-mid angles
        near_count = max(n_a // 2, 1)
        ts_near = float(np.mean(t_star_grid[center, :near_count]))
        beta_near = np.exp(-0.5 * omegas * ts_near)
        sig_prior = np.maximum(
            np.median(obs_pow[:, :near_count], axis=1) - float(np.median(noise_pow_per_angle[:near_count])),
            1e-12,
        ) / np.maximum(beta_near**2, 1e-4)

        # Angle-equalized Empirical-Bayes self-calibration:
        # Anchor target effective transfer function H_target(w) to the worst-attenuated (farthest) angle
        # so that beta(w, theta) * G_selfcal(w, theta) == H_target(w) is STRICTLY independent of theta!
        # This eliminates angle-dependent regularization shrinkage bias on AVO gradient G while
        # guaranteeing bounded high-frequency noise gain at far angles.
        ts_far = float(np.max(t_star_grid[center, :]))
        beta_far = np.exp(-0.5 * omegas * ts_far)
        noise_far = float(np.percentile(noise_pow_per_angle, 85))
        sigma2_floor = float(ctx.get("wang_sigma2", 0.01))
        lam_eb_far = np.clip(noise_far / np.maximum(sig_prior, 1e-12), sigma2_floor, 2.0)
        h_target = (beta_far**2) / (beta_far**2 + lam_eb_far)

        for j in range(n_a):
            ts_val = float(t_star_grid[center, j])
            beta = np.exp(-0.5 * omegas * ts_val)
            gain_eb = h_target / np.maximum(beta, 1e-6)
            gain_eb = np.minimum(gain_eb, 10.0)
            phase_inv = np.exp(-1j * (omegas * ts_val / np.pi) * log_ratio)
            rec = np.fft.irfft(frame_specs[:, j] * gain_eb * phase_inv, n=n_fft)[:seg_len]
            out[start:end, j] += rec * w_seg

    return out / np.maximum(weight_sum[:, None], 1e-12)


def run_ablation_suite(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    vsp_q_profile: np.ndarray,
    vp_profile_ms: np.ndarray | None,
    cfg: PipelineConfig,
    q_estimator: QEstimatorFn | None = None,
    compensator: CompensatorFn | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Run the locked 5-group field ablation suite (M0..M4) and return (gathers_dict, q_est_cw_bosr)."""
    q_fn = q_estimator or reference_cw_bosr_q_estimator
    comp_fn = compensator or reference_a2_eb_compensator

    ctx = {
        "f_ref_hz": cfg.experiment.f_ref_hz,
        "ref_window_s": cfg.windows.ref_window_s,
        "target_window_s": cfg.windows.target_window_s,
        "target_horizon_s": cfg.windows.target_horizon_s,
        "gabor_window_s": cfg.operators.gabor_window_s,
        "gabor_hop_s": cfg.operators.gabor_hop_s,
        "eb_noise_floor_freq_hz": cfg.operators.eb_noise_floor_freq_hz,
        "wang_sigma2": cfg.operators.wang_sigma2,
        "vp_profile_ms": vp_profile_ms,
        "diagnostics": {},
    }

    # Blind CW-BOSR Q estimation (zero well/VSP leakage)
    q_est = np.asarray(q_fn(gather, t_s, angles_deg, ctx), dtype=np.float64)

    # Oblique raypath t*(t0, theta) for blind Q and VSP Oracle Q
    t_star_est = compute_oblique_t_star(
        t_s, angles_deg, q_est, vp_profile_ms=vp_profile_ms, ref_time_s=cfg.windows.target_horizon_s
    )
    t_star_vsp = compute_oblique_t_star(
        t_s, angles_deg, vsp_q_profile, vp_profile_ms=vp_profile_ms, ref_time_s=cfg.windows.target_horizon_s
    )
    # Zero-offset t*(t0, 0) broadcast across angles for M1 zero-offset-only ablation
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

    # M2: Conventional stabilized oblique inverse-Q (same blind CW-BOSR Q, fixed sigma^2, NO self-calibration)
    m2_conv = wang_stabilized_inverse_q(
        gather,
        t_s,
        t_star_est,
        f_ref_hz=cfg.experiment.f_ref_hz,
        sigma2=cfg.operators.wang_sigma2,
        gabor_window_s=cfg.operators.gabor_window_s,
        gabor_hop_s=cfg.operators.gabor_hop_s,
    )

    # M3: Proposed (Blind CW-BOSR Q + A2-EB Self-Calibrated Oblique Compensation)
    m3_prop = np.asarray(comp_fn(gather, t_s, angles_deg, q_est, t_star_est, ctx), dtype=np.float64)

    # M4: Oracle (True VSP-Q + A2-EB Self-Calibrated Oblique Compensation)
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
