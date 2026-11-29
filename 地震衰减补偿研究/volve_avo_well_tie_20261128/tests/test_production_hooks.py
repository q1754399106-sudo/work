"""Unit tests for production CW-BOSR + A1b + A2-EB + satdamp plugin hooks."""

from __future__ import annotations

import numpy as np

from volve_avo.conditioning import compute_oblique_t_star
from volve_avo.config import PipelineConfig
from volve_avo.forward_model import ricker_wavelet
from volve_avo.operators import apply_forward_q_attenuation, run_ablation_suite
from volve_avo.production_hooks import (
    SATDAMP_GAMMA,
    _a2_eb_shrink_inv_q,
    compensate_satdamp_prod,
    compensate_satdamp_shuey_noise_posthoc,
    estimate_inband_shuey_orthogonal_noise,
    estimate_q_cw_bosr_a1b,
    estimate_q_cw_bosr_a2eb,
    estimate_q_cw_bosr_regional_eb_posthoc,
    satdamp_transfer_weights,
)


def test_satdamp_exact_angle_invariance_below_fb_and_noise_cap() -> None:
    """Verify core satdamp theorem: rho(f, theta) == rho(f, 0) for f <= fb and N^2 <= gamma^2 N0^2."""
    freqs = np.linspace(0.0, 125.0, 257)
    a0 = np.array([0.020, 0.035, 0.050])
    ax = np.array([[0.0, 0.003, 0.008], [0.0, 0.005, 0.012], [0.0, 0.007, 0.016]])
    lam = 1e-3

    l2, fb, wn = satdamp_transfer_weights(a0, ax, freqs, lam, gamma=SATDAMP_GAMMA)
    assert np.all(wn >= 1e-6 - 1e-12) and np.all(wn <= 1.0 + 1e-12)

    # Check exact transfer invariance below fb
    for k in range(len(a0)):
        b2_0 = np.exp(-2.0 * np.pi * a0[k] * freqs)
        rho_0 = b2_0 / (b2_0 + lam)
        for j in range(ax.shape[1]):
            b2_j = np.exp(-2.0 * np.pi * (a0[k] + ax[k, j]) * freqs)
            rho_j = b2_j / (b2_j + lam * l2[k, j, :])
            below = freqs <= fb[k, j] - 1e-9
            assert np.allclose(rho_j[below], rho_0[below], atol=1e-11)

            # Check exact noise cap on quadrature grid
            f_sub = freqs[:: max(1, len(freqs) // 64)]
            b2_0s = np.exp(-2.0 * np.pi * a0[k] * f_sub)
            n0_sq = float(np.sum(b2_0s / (b2_0s + lam) ** 2))
            b2_js = np.exp(-2.0 * np.pi * (a0[k] + ax[k, j]) * f_sub)
            nj_sq = float(np.sum(b2_js / (b2_js + lam * wn[k, j]) ** 2))
            assert nj_sq <= (SATDAMP_GAMMA**2) * n0_sq * (1.0 + 1e-6)


def test_a2_eb_shrinkage_exact_formula() -> None:
    """Verify exact eb.py formula: gamma=1 fixed, zero SE -> no shrinkage, huge SE -> full shrinkage."""
    u_prior = 1.0 / 120.0
    u_hat = 1.0 / 60.0
    # Zero SE -> f=1, u_eb = u_hat
    u1, f1 = _a2_eb_shrink_inv_q(u_hat, 0.0, u_prior)
    assert np.isclose(u1, u_hat) and np.isclose(f1, 1.0)
    # SE >= |u_hat - u_prior| -> f=0, u_eb = u_prior
    u2, f2 = _a2_eb_shrink_inv_q(u_hat, abs(u_hat - u_prior) * 1.2, u_prior)
    assert np.isclose(u2, u_prior) and np.isclose(f2, 0.0)
    # Intermediate SE = 0.5 * |diff| -> f = 1 - 0.25 = 0.75
    u3, f3 = _a2_eb_shrink_inv_q(u_hat, 0.5 * abs(u_hat - u_prior), u_prior)
    assert np.isclose(f3, 0.75)
    assert np.isclose(u3, u_prior + 0.75 * (u_hat - u_prior))


def test_cw_bosr_recovers_known_q_independent_of_start_time() -> None:
    """Verify blind CW-BOSR+A1b recovers known Q=55 without kinematic start-time bug."""
    rng = np.random.default_rng(123)
    dt_s = 0.002
    t_s = np.arange(1.80, 3.05, dt_s, dtype=np.float64)  # non-zero start time like smoke test
    angles_deg = np.arange(6.0, 33.0, 2.0, dtype=np.float64)
    q_true = 55.0
    vp = np.linspace(2400.0, 3200.0, len(t_s))

    # Sparse random reflectivity with mild AVO
    spikes_a = (rng.random(len(t_s)) < 0.12) * rng.standard_normal(len(t_s))
    spikes_b = -0.5 * spikes_a + 0.2 * (spikes_a != 0) * rng.standard_normal(len(t_s))
    sin2 = np.sin(np.radians(angles_deg)) ** 2
    refl = spikes_a[:, None] + spikes_b[:, None] * sin2[None, :]
    wav = ricker_wavelet(38.0, dt_s=dt_s, length_s=0.128)
    clean = np.column_stack([np.convolve(refl[:, j], wav, mode="same") for j in range(len(angles_deg))])

    t_star = compute_oblique_t_star(t_s, angles_deg, np.full_like(t_s, q_true), vp_profile_ms=vp, ref_time_s=2.65)
    att = apply_forward_q_attenuation(clean, t_s, t_star, f_ref_hz=30.0)
    rms = float(np.sqrt(np.mean(att**2)))
    noisy = att + rng.normal(0.0, 0.02 * rms, att.shape)

    ctx = {
        "f_ref_hz": 30.0,
        "ref_window_s": (2.18, 2.42),
        "target_window_s": (2.52, 2.82),
        "target_horizon_s": 2.65,
        "eb_noise_floor_freq_hz": (70.0, 110.0),
        "vp_profile_ms": vp,
        "diagnostics": {},
    }
    q_prof = estimate_q_cw_bosr_a1b(noisy, t_s, angles_deg, ctx)
    q_est = float(np.mean(q_prof))
    assert 38.0 <= q_est <= 78.0, f"Expected blind Q near {q_true}, got {q_est:.1f}"
    assert "q_estimator" in ctx["diagnostics"]
    assert not ctx["diagnostics"]["q_estimator"]["fallback"]


def test_zero_vsp_leakage_into_m3_proposed() -> None:
    """Mutating vsp_q_profile must NOT change q_est or M3_Proposed by a single bit."""
    rng = np.random.default_rng(7)
    t_s = np.arange(0.0, 2.8, 0.004)
    angles = np.arange(9.0, 32.0, 2.0)
    gather = rng.normal(0.0, 1.0, (len(t_s), len(angles)))
    vp = np.linspace(1800.0, 3200.0, len(t_s))
    cfg = PipelineConfig()
    cfg.windows.ref_window_s = (2.15, 2.40)
    cfg.windows.target_window_s = (2.45, 2.70)
    cfg.windows.target_horizon_s = 2.58

    res1, q1, _ = run_ablation_suite(
        gather,
        t_s,
        angles,
        np.full_like(t_s, 40.0),
        vp,
        cfg,
        q_estimator=estimate_q_cw_bosr_a2eb,
        compensator=compensate_satdamp_prod,
    )
    res2, q2, _ = run_ablation_suite(
        gather,
        t_s,
        angles,
        np.full_like(t_s, 180.0),
        vp,
        cfg,
        q_estimator=estimate_q_cw_bosr_a2eb,
        compensator=compensate_satdamp_prod,
    )
    assert np.array_equal(q1, q2)
    assert np.array_equal(res1["M3_Proposed"], res2["M3_Proposed"])
    assert not np.array_equal(res1["M4_Oracle"], res2["M4_Oracle"])


def test_shuey_orthogonal_inband_noise_estimator_and_posthoc_zero_leakage() -> None:
    """Verify leverage-corrected Shuey-orthogonal noise recovers true sigma^2 even under 82 Hz HCF."""
    rng = np.random.default_rng(2026)
    n_t = 400
    angles = np.arange(9.0, 32.0, 2.0, dtype=np.float64)
    sin2 = np.sin(np.radians(angles)) ** 2
    p = rng.normal(0.0, 1.0, n_t)
    g = -0.6 * p + rng.normal(0.0, 0.3, n_t)
    clean = p[:, None] + g[:, None] * sin2[None, :]
    true_sigma = 0.08
    noisy = clean + rng.normal(0.0, true_sigma, clean.shape)

    sig2_est = estimate_inband_shuey_orthogonal_noise(noisy, angles)
    # Must recover true sigma^2 within ~25% across angles without any high-frequency band assumption
    med_sigma = float(np.sqrt(np.median(sig2_est)))
    assert 0.06 <= med_sigma <= 0.10, f"Expected sigma near {true_sigma}, got {med_sigma:.4f}"

    # Verify post-hoc regional EB + Shuey-noise compensator still has ZERO VSP leakage into M3
    t_s = np.arange(0.0, 2.8, 0.004)
    gather = rng.normal(0.0, 1.0, (len(t_s), len(angles)))
    vp = np.linspace(1800.0, 3200.0, len(t_s))
    cfg = PipelineConfig()
    cfg.windows.ref_window_s = (2.15, 2.40)
    cfg.windows.target_window_s = (2.45, 2.70)
    cfg.windows.target_horizon_s = 2.58

    r1, q1, _ = run_ablation_suite(
        gather,
        t_s,
        angles,
        np.full_like(t_s, 40.0),
        vp,
        cfg,
        q_estimator=estimate_q_cw_bosr_regional_eb_posthoc,
        compensator=compensate_satdamp_shuey_noise_posthoc,
    )
    r2, q2, _ = run_ablation_suite(
        gather,
        t_s,
        angles,
        np.full_like(t_s, 180.0),
        vp,
        cfg,
        q_estimator=estimate_q_cw_bosr_regional_eb_posthoc,
        compensator=compensate_satdamp_shuey_noise_posthoc,
    )
    assert np.array_equal(q1, q2)
    assert np.array_equal(r1["M3_Proposed"], r2["M3_Proposed"])
    assert not np.array_equal(r1["M4_Oracle"], r2["M4_Oracle"])
