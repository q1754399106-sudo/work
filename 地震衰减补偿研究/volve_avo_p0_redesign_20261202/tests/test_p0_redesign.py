"""Unit tests specifically covering all P0-5 redesign requirements and edge cases."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, filtfilt

from volve_avo.conditioning import compute_oblique_t_star
from volve_avo.config import PipelineConfig
from volve_avo.forward_model import apply_constant_phase_rotation, ricker_wavelet
from volve_avo.io_volve import (
    GatherData,
    TimeDepthTable,
    VspQProfile,
    WellLogData,
    load_volve_regional_cmp_pool,
    load_volve_segy_well_gather,
)
from volve_avo.operators import apply_forward_q_attenuation, run_ablation_suite
from volve_avo.pipeline import run_pipeline
from volve_avo.production_hooks import (
    SATDAMP_GAMMA,
    _a2_eb_shrink_inv_q,
    compensate_satdamp_wiener_p0,
    estimate_q_cw_bosr_regional_a2eb,
    estimate_q_cw_bosr_regional_blind,
    estimate_shuey_signal_and_noise_psd,
    satdamp_noise_bound_freq,
    satdamp_transfer_weights_freq,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_io_volve_hw4_loads_all_25_cdps_vs_legacy_hw2_9_cdps() -> None:
    """Verify ST0202R08 step-2 bug fix: hw=4 loads all 25 CDPs (5x5), whereas hw=2 only loaded 9 (3x3)."""
    f11_segy = PROJECT_ROOT / "data" / "raw" / "seismic" / "ST0202R08_F11A_hugin_5x5.segy"
    f1a_segy = PROJECT_ROOT / "data" / "raw" / "seismic" / "ST0202R08_F1A_hugin_5x5.segy"
    assert f11_segy.exists() and f1a_segy.exists()

    g_old = load_volve_segy_well_gather(f11_segy, target_inline=10203, target_xline=2270, half_width=2)
    g_new = load_volve_segy_well_gather(f11_segy, target_inline=10203, target_xline=2270, half_width=4)
    assert g_old.metadata["n_cdps_supergather"] == 9
    assert g_new.metadata["n_cdps_supergather"] == 25
    assert g_new.metadata["cdp_step_detected"] == [2, 2]

    g_f1a = load_volve_segy_well_gather(f1a_segy, target_inline=10211, target_xline=2308, half_width=4)
    assert g_f1a.metadata["n_cdps_supergather"] == 25

    # Local 50-CDP deduplicated pool check
    pool50 = load_volve_regional_cmp_pool([f11_segy, f1a_segy], is_regional_transect=False)
    assert len(pool50.cmps) == 50
    assert pool50.spatial_aperture_m > 400.0

    # OSDU S3 64-CMP regional transect check (if present)
    reg_segy = PROJECT_ROOT / "data" / "raw" / "seismic" / "ST0202R08_regional_transect_64cmp.segy"
    if reg_segy.exists():
        pool64 = load_volve_regional_cmp_pool([reg_segy], is_regional_transect=True)
        assert len(pool64.cmps) == 64
        assert pool64.spatial_aperture_m > 3000.0


def test_freq_dependent_satdamp_exact_angle_invariance_and_binary_search_equivalence() -> None:
    """Verify lambda(f) preserves rho(f, theta)==rho(f, 0) for f <= fb and matches brute-force bound."""
    freqs = np.linspace(0.0, 125.0, 257)
    a0 = np.array([0.020, 0.035, 0.050])
    ax = np.array([[0.0, 0.003, 0.008], [0.0, 0.005, 0.012], [0.0, 0.007, 0.016]])
    # Non-constant frequency-dependent Wiener-like lambda(f) spanning 5 decades + colored noise weight
    lam_f = 1e-4 + 2.0 * (freqs / 60.0) ** 4
    s_n_w = np.exp(-((freqs - 25.0) / 30.0) ** 2) + 0.05

    l2, fb, wn = satdamp_transfer_weights_freq(a0, ax, freqs, lam_f, noise_weight_f=s_n_w, gamma=SATDAMP_GAMMA)
    assert np.all(wn >= 1e-6 - 1e-12) and np.all(wn <= 1.0 + 1e-12)

    # Brute-force reference check on same sub-grid
    step = max(1, len(freqs) // 64)
    f_sub = freqs[::step]
    lam_sub = lam_f[::step]
    nw_sub = s_n_w[::step]
    w_grid = np.exp(np.linspace(0.0, np.log(1e-6), 120))
    for k in range(len(a0)):
        b2_0 = np.exp(-2.0 * np.pi * a0[k] * freqs)
        rho_0 = b2_0 / (b2_0 + lam_f)
        b2_0s = np.exp(-2.0 * np.pi * a0[k] * f_sub)
        n0_sq = float(np.sum(nw_sub * b2_0s / (b2_0s + lam_sub) ** 2))
        cap = (SATDAMP_GAMMA**2) * n0_sq
        for j in range(ax.shape[1]):
            b2_j = np.exp(-2.0 * np.pi * (a0[k] + ax[k, j]) * freqs)
            rho_j = b2_j / (b2_j + lam_f * l2[k, j, :])
            below = freqs <= fb[k, j] - 1e-9
            assert np.allclose(rho_j[below], rho_0[below], atol=1e-11)

            if ax[k, j] <= 1e-9:
                assert wn[k, j] == 1.0
            else:
                b2_js = np.exp(-2.0 * np.pi * (a0[k] + ax[k, j]) * f_sub)
                vals = np.sum(nw_sub[None, :] * b2_js[None, :] / (b2_js[None, :] + lam_sub[None, :] * w_grid[:, None]) ** 2, axis=1)
                ok = np.flatnonzero(vals <= cap)
                wn_bf = float(w_grid[ok[-1]]) if len(ok) > 0 else 1.0
                assert np.isclose(wn[k, j], wn_bf, rtol=1e-12, atol=1e-12)
                nj_sq = float(np.sum(nw_sub * b2_js / (b2_js + lam_sub * wn[k, j]) ** 2))
                assert nj_sq <= cap * (1.0 + 1e-6)


def test_wiener_compensator_has_no_15x_hard_cap_and_suppresses_stopband() -> None:
    """Confirm complete removal of hidden 15.0 hard cap while stopband lambda(f) prevents HF explosion."""
    import ast

    src_code = inspect.getsource(compensate_satdamp_wiener_p0)
    tree = ast.parse(src_code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"minimum", "clip"}:
                arg_src = ast.unparse(node)
                assert "gain_all" not in arg_src, f"Forbidden hard gain cap found: {arg_src}"

    # High-SNR strong attenuation where true passband gain legitimately exceeds 15x
    rng = np.random.default_rng(11)
    dt_s = 0.004
    t_s = np.arange(0.0, 2.8, dt_s)
    angles = np.arange(8.0, 31.0, 2.0)
    sin2 = np.sin(np.radians(angles)) ** 2
    p = np.zeros_like(t_s)
    p[550] = 1.0
    p[620] = -0.8
    wav = ricker_wavelet(22.0, dt_s=dt_s, length_s=0.16)
    refl = p[:, None] + (-0.5 * p)[:, None] * sin2[None, :]
    clean = np.column_stack([np.convolve(refl[:, j], wav, mode="same") for j in range(len(angles))])

    # Strong Q=25 at t=2.5s -> t* ~ 0.10s -> exp(+pi*25*0.10) >> 15x in passband!
    q_prof = np.full_like(t_s, 25.0)
    t_star = compute_oblique_t_star(t_s, angles, q_prof)
    att = apply_forward_q_attenuation(clean, t_s, t_star, f_ref_hz=22.0, gabor_window_s=0.24, gabor_hop_s=0.04)
    rms = float(np.sqrt(np.mean(att[500:660, :] ** 2)))
    noisy = att + rng.normal(0.0, 1e-4 * rms, att.shape)

    ctx = {
        "f_ref_hz": 22.0,
        "ref_window_s": (2.10, 2.32),
        "target_window_s": (2.38, 2.62),
        "gabor_window_s": 0.24,
        "gabor_hop_s": 0.04,
        "diagnostics": {},
    }
    comp = compensate_satdamp_wiener_p0(noisy, t_s, angles, q_prof, t_star, ctx)
    assert np.all(np.isfinite(comp))
    diag = ctx["diagnostics"]["compensator_calls"][-1]
    assert diag["has_hard_gain_cap"] is False
    assert diag["max_gain_observed"] > 15.0, f"Expected uncapped passband gain > 15x, got {diag['max_gain_observed']:.2f}"
    assert diag["lambda_stopband_median"] > 10.0 * diag["lambda_inband_median"]


def test_shuey_psd_estimator_immune_to_82hz_hcf() -> None:
    """Verify frequency-domain Shuey-orthogonal PSD recovers in-band noise even under 82 Hz HCF."""
    rng = np.random.default_rng(2026)
    dt_s = 0.004  # f_nyq = 125 Hz
    n_t = 512
    angles = np.arange(9.0, 32.0, 2.0)
    sin2 = np.sin(np.radians(angles)) ** 2
    wav = ricker_wavelet(18.0, dt_s=dt_s, length_s=0.16)
    p = np.convolve(rng.normal(0.0, 1.0, n_t), wav, mode="same")
    g = np.convolve(rng.normal(0.0, 0.5, n_t), wav, mode="same")
    clean = p[:, None] + g[:, None] * sin2[None, :]
    sigma_n = 0.15
    noisy = clean + rng.normal(0.0, sigma_n, clean.shape)

    # Apply strong 75 Hz low-pass (simulating ST0202R08 82 Hz HCF destroying HF tail)
    b, a = butter(6, 75.0 / 125.0, btype="low")
    noisy_hcf = filtfilt(b, a, noisy, axis=0)

    n_win = 64
    win = np.hanning(n_win)
    w_energy = float(np.sum(win**2))
    n_fft = 128
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    starts = np.arange(0, n_t - n_win, 16)
    specs = np.empty((len(starts), len(angles), len(freqs)), dtype=np.complex128)
    for idx, s0 in enumerate(starts):
        for j in range(len(angles)):
            specs[idx, j, :] = np.fft.rfft(noisy_hcf[s0 : s0 + n_win, j] * win, n=n_fft)

    psd = estimate_shuey_signal_and_noise_psd(
        specs, angles, freqs, np.full(len(starts), w_energy, dtype=np.float64)
    )
    inband = (freqs >= 12.0) & (freqs <= 30.0)
    expected_sn = (sigma_n**2) * w_energy
    est_sn = float(np.median(psd["s_n"][inband]))
    assert 0.55 * expected_sn <= est_sn <= 1.65 * expected_sn
    # Stopband ratio must dwarf passband ratio even though HCF depressed HF noise
    assert float(np.median(psd["r_ns"][freqs >= 85.0])) > 20.0 * float(np.median(psd["r_ns"][inband]))


def test_wiener_compensator_edge_cases_zero_pure_noise_and_few_angles() -> None:
    """Edge cases: all-zero gather, pure noise gather, and n_a=3 must never emit NaN/Inf."""
    rng = np.random.default_rng(99)
    t_s = np.arange(0.0, 2.0, 0.004)
    for angles in (np.array([10.0, 20.0, 30.0]), np.arange(8.0, 32.0, 2.0)):
        q_prof = np.full_like(t_s, 80.0)
        t_star = compute_oblique_t_star(t_s, angles, q_prof)
        ctx = {"f_ref_hz": 22.0, "ref_window_s": (0.8, 1.1), "target_window_s": (1.2, 1.6), "diagnostics": {}}

        out_zero = compensate_satdamp_wiener_p0(np.zeros((len(t_s), len(angles))), t_s, angles, q_prof, t_star, ctx)
        assert np.all(out_zero == 0.0)

        out_noise = compensate_satdamp_wiener_p0(rng.normal(0.0, 1.0, (len(t_s), len(angles))), t_s, angles, q_prof, t_star, ctx)
        assert np.all(np.isfinite(out_noise))


def test_multi_cmp_regional_cw_bosr_recovers_q_and_zero_vsp_leakage() -> None:
    """Multi-CMP regional CW-BOSR pools spatial blocks, recovers Q=60, and has bitwise zero VSP leakage."""
    rng = np.random.default_rng(321)
    dt_s = 0.004
    t_s = np.arange(0.0, 3.0, dt_s, dtype=np.float64)
    angles_deg = np.arange(8.0, 33.0, 2.0, dtype=np.float64)
    sin2 = np.sin(np.radians(angles_deg)) ** 2
    q_true = 60.0
    vp = np.linspace(2000.0, 3300.0, len(t_s))
    wav = ricker_wavelet(28.0, dt_s=dt_s, length_s=0.16)
    t_star = compute_oblique_t_star(t_s, angles_deg, np.full_like(t_s, q_true), vp_profile_ms=vp, ref_time_s=2.6)

    regional_cmps = []
    for idx in range(24):
        sp_a = (rng.random(len(t_s)) < 0.14) * rng.standard_normal(len(t_s))
        sp_b = -0.5 * sp_a + 0.2 * (sp_a != 0) * rng.standard_normal(len(t_s))
        refl = sp_a[:, None] + sp_b[:, None] * sin2[None, :]
        clean = np.column_stack([np.convolve(refl[:, j], wav, mode="same") for j in range(len(angles_deg))])
        att = apply_forward_q_attenuation(clean, t_s, t_star, f_ref_hz=25.0, gabor_window_s=0.24, gabor_hop_s=0.04)
        rms = float(np.sqrt(np.mean(att**2)))
        noisy = att + rng.normal(0.0, 0.04 * rms, att.shape)
        regional_cmps.append(
            {
                "traces": noisy,
                "inline": 10203,
                "xline": 2150 + 16 * idx,
                "cdpx_m": 434000.0 + 120.0 * idx,
                "cdpy_m": 6479000.0,
            }
        )

    ctx = {
        "f_ref_hz": 25.0,
        "ref_window_s": (2.20, 2.45),
        "target_window_s": (2.50, 2.75),
        "target_horizon_s": 2.60,
        "eb_noise_floor_freq_hz": (70.0, 115.0),
        "regional_n_spatial_blocks": 6,
        "vp_profile_ms": vp,
        "regional_angle_gathers": regional_cmps,
        "regional_meta": {"spatial_aperture_m": 2760.0, "is_regional_transect": True},
        "diagnostics": {},
    }
    q_blind = estimate_q_cw_bosr_regional_blind(regional_cmps[0]["traces"], t_s, angles_deg, ctx)
    q_val = float(np.mean(q_blind))
    assert 42.0 <= q_val <= 85.0, f"Expected regional blind Q near {q_true}, got {q_val:.2f}"
    q_diag = ctx["diagnostics"]["q_estimator"]
    assert q_diag["n_cmps"] == 24
    assert q_diag["n_groups"] == 6
    assert q_diag["jackknife_mode"] == "delete_one_spatial_block"

    # Bitwise zero VSP-Q leakage check into M3_Proposed
    cfg = PipelineConfig()
    cfg.windows.ref_window_s = (2.20, 2.45)
    cfg.windows.target_window_s = (2.50, 2.75)
    cfg.windows.target_horizon_s = 2.60
    cfg.operators.regional_n_spatial_blocks = 6

    r1, q1, _ = run_ablation_suite(
        regional_cmps[0]["traces"],
        t_s,
        angles_deg,
        np.full_like(t_s, 40.0),
        vp,
        cfg,
        q_estimator=estimate_q_cw_bosr_regional_a2eb,
        compensator=compensate_satdamp_wiener_p0,
        regional_angle_gathers=regional_cmps,
        regional_meta={"spatial_aperture_m": 2760.0, "is_regional_transect": True},
    )
    r2, q2, _ = run_ablation_suite(
        regional_cmps[0]["traces"],
        t_s,
        angles_deg,
        np.full_like(t_s, 180.0),
        vp,
        cfg,
        q_estimator=estimate_q_cw_bosr_regional_a2eb,
        compensator=compensate_satdamp_wiener_p0,
        regional_angle_gathers=regional_cmps,
        regional_meta={"spatial_aperture_m": 2760.0, "is_regional_transect": True},
    )
    assert np.array_equal(q1, q2)
    assert np.array_equal(r1["M3_Proposed"], r2["M3_Proposed"])
    assert not np.array_equal(r1["M4_Oracle"], r2["M4_Oracle"])


def test_protocol_b_indiv_ref_phase_prevents_m3_anchor_bias(tmp_path: Path) -> None:
    """Deliberately rotating M3 by +65 deg must NOT corrupt M0_Raw or M4_Oracle under PB_IndivRefPhase."""
    rng = np.random.default_rng(77)
    z = np.arange(2000.0, 3200.0, 1.0)
    vp = 2600.0 + 0.4 * (z - 2000.0)
    vs = 0.5 * vp
    rho = np.full_like(z, 2300.0)
    vp[(z >= 2450) & (z <= 2550)] += 700.0
    vs[(z >= 2450) & (z <= 2550)] += 450.0
    vp[(z >= 2850) & (z <= 2900)] -= 450.0
    vs[(z >= 2850) & (z <= 2900)] += 80.0
    rho[(z >= 2850) & (z <= 2900)] -= 200.0
    twt = 1.90 + np.cumsum(2.0 * 1.0 / vp)
    td = TimeDepthTable(tvdss_m=z, twt_s=twt)
    well = WellLogData("SYN_PB", z, vp, vs, rho)
    t_s = np.arange(2.00, 2.85, 0.004)
    angles = np.arange(6.0, 33.0, 2.0)

    cfg = PipelineConfig()
    cfg.windows.ref_window_s = (2.15, 2.38)
    cfg.windows.target_window_s = (2.45, 2.72)
    cfg.windows.target_horizon_s = float(td.depth_to_twt(2865.0))
    cfg.conditioning.enable_parabolic_rmo = False
    cfg.conditioning.angle_min_deg = 6.0
    cfg.conditioning.angle_max_deg = 32.0
    cfg.conditioning.gate1_angle_sweep_max_deg = [26.0, 32.0]
    cfg.forward_model.common_bandpass_hz = (8.0, 35.0)
    cfg.forward_model.run_fullwave_reflectivity_check = True

    from volve_avo.forward_model import build_multilayer_zoeppritz_reflectivity, convolve_reflectivity, resample_well_to_twt

    vp_t, vs_t, rho_t, _ = resample_well_to_twt(well, td, t_s, f_max_hz=cfg.forward_model.f_max_hz)
    refl = build_multilayer_zoeppritz_reflectivity(vp_t, vs_t, rho_t, angles)
    wav = ricker_wavelet(24.0, dt_s=0.004, length_s=0.16)
    clean = convolve_reflectivity(refl, wav) + rng.normal(0.0, 1e-4, refl.shape)
    gather = GatherData(traces=clean, t_s=t_s, angles_deg=angles, single_cdp_traces=clean.copy())
    vsp_q = VspQProfile(twt_s=t_s, q_vsp=np.full_like(t_s, 100.0))

    # Adversarially inject +65 deg phase shift ONLY into M3_Proposed (simulating biased low-Q M3)
    call_counter = {"n": 0}

    def _biased_m3_comp(g, ts, ang, qp, tsg, ctx):
        call_counter["n"] += 1
        # Odd calls are M3_Proposed, even calls are M4_Oracle inside run_ablation_suite
        if call_counter["n"] % 2 == 1:
            return apply_constant_phase_rotation(g, 65.0)
        return g.copy()

    def _const_q(g, ts, ang, ctx):
        return np.full(len(ts), 100.0)

    res = run_pipeline(
        gather_data=gather,
        well_data=well,
        td_table=td,
        vsp_q=vsp_q,
        cfg=cfg,
        q_estimator=_const_q,
        compensator=_biased_m3_comp,
        output_dir=tmp_path,
        generate_plots=False,
    )
    pb = res.metrics_by_protocol["ProtocolB_CommonBandpass"]
    # M0_Raw must retain near-zero ref_phase and high r(P) > 0.95 despite M3's +65 deg rotation!
    assert abs(pb["M0_Raw"].ref_phase_deg) <= 10.0
    assert pb["M0_Raw"].r_p > 0.95
    assert pb["M4_Oracle"].r_p > 0.95
    # M3_Proposed should receive its own ~+65 deg reference-window phase alignment
    assert abs(pb["M3_Proposed"].ref_phase_deg - 65.0) <= 10.0
    # Full-wave check logged all 5 methods
    assert set(res.fullwave_nrmse_g.keys()) == {"M0_Raw", "M1_Ctrl", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle"}


def test_a2_eb_shrinkage_exact_formula() -> None:
    u_prior = 1.0 / 120.0
    u_hat = 1.0 / 60.0
    u1, f1 = _a2_eb_shrink_inv_q(u_hat, 0.0, u_prior)
    assert np.isclose(u1, u_hat) and np.isclose(f1, 1.0)
    u2, f2 = _a2_eb_shrink_inv_q(u_hat, abs(u_hat - u_prior) * 1.2, u_prior)
    assert np.isclose(u2, u_prior) and np.isclose(f2, 0.0)
    u3, f3 = _a2_eb_shrink_inv_q(u_hat, 0.5 * abs(u_hat - u_prior), u_prior)
    assert np.isclose(f3, 0.75) and np.isclose(u3, u_prior + 0.75 * (u_hat - u_prior))


def test_compute_oblique_t_star_exact_per_t0_snell_vs_velocity_gradient() -> None:
    """Verify compute_oblique_t_star uses exact per-reflector Snell p(t0, theta)=sin(theta)/Vp(t0).

    Previously, fixing vp_ref=Vp(target_horizon_s) caused a 2x-4x oblique path-time underestimation
    above high-velocity chalk/reservoir layers compared to offset_to_angle_gather.
    """
    dt_s = 0.004
    t_s = np.arange(0.0, 2.8, dt_s)
    angles = np.array([9.0, 31.0])
    q_prof = np.full_like(t_s, 100.0)
    # 2x velocity jump from shallow overburden (2000 m/s) to deep chalk (4000 m/s)
    vp = np.where(t_s < 2.2, 2000.0, 4000.0)
    ts = compute_oblique_t_star(t_s, angles, q_prof, vp_profile_ms=vp, ref_time_s=2.6)

    # At t0=1.2 s (entirely inside homogeneous 2000 m/s overburden!), ray angle is constant 31 deg:
    # t*(1.2, 31) - t*(1.2, 9) MUST equal (1.2 / 100) * (1/cos(31) - 1/cos(9))!
    i_sh = int(np.argmin(np.abs(t_s - 1.2)))
    t_eff = (i_sh + 1) * dt_s
    expected_dt = (t_eff / 100.0) * (1.0 / np.cos(np.radians(31.0)) - 1.0 / np.cos(np.radians(9.0)))
    actual_dt = float(ts[i_sh, 1] - ts[i_sh, 0])
    assert np.isclose(actual_dt, expected_dt, rtol=1e-6), f"Shallow oblique dt*={actual_dt:.6f} != exact {expected_dt:.6f}"

    # At t0=2.6 s (inside 4000 m/s layer), ray spends 2.2 s at sin_loc=0.5*sin(31) and 0.4 s at 31 deg
    i_dp = int(np.argmin(np.abs(t_s - 2.6)))
    n_lo = int(np.sum(t_s[: i_dp + 1] < 2.2))
    n_hi = (i_dp + 1) - n_lo
    cos_lo_31 = np.sqrt(1.0 - (0.5 * np.sin(np.radians(31.0))) ** 2)
    cos_lo_9 = np.sqrt(1.0 - (0.5 * np.sin(np.radians(9.0))) ** 2)
    expected_deep = (dt_s / 100.0) * (
        n_lo * (1.0 / cos_lo_31 - 1.0 / cos_lo_9)
        + n_hi * (1.0 / np.cos(np.radians(31.0)) - 1.0 / np.cos(np.radians(9.0)))
    )
    actual_deep = float(ts[i_dp, 1] - ts[i_dp, 0])
    assert np.isclose(actual_deep, expected_deep, rtol=1e-6)


def test_gate1_matches_protocol_b_at_angle_max_with_rmo_enabled(tmp_path: Path) -> None:
    """When angle_min=9, angle_max=32, step=2 (max(angles_main)=31 < 32) and RMO=True, Gate1[32.0] MUST equal Protocol B."""
    rng = np.random.default_rng(123)
    z = np.arange(2000.0, 3200.0, 1.0)
    vp = 2600.0 + 0.4 * (z - 2000.0)
    vs = 0.5 * vp
    rho = np.full_like(z, 2300.0)
    vp[(z >= 2450) & (z <= 2550)] += 600.0
    vs[(z >= 2450) & (z <= 2550)] += 400.0
    vp[(z >= 2850) & (z <= 2900)] -= 420.0
    vs[(z >= 2850) & (z <= 2900)] += 70.0
    rho[(z >= 2850) & (z <= 2900)] -= 180.0
    twt = 1.90 + np.cumsum(2.0 * 1.0 / vp)
    td = TimeDepthTable(tvdss_m=z, twt_s=twt)
    well = WellLogData("SYN_G1", z, vp, vs, rho)
    t_s = np.arange(2.00, 2.85, 0.004)
    # Odd angle grid stopping at 31 deg (< angle_max=32) plus extended 33, 35 deg
    full_angles = np.arange(9.0, 36.0, 2.0)

    cfg = PipelineConfig()
    cfg.windows.ref_window_s = (2.15, 2.38)
    cfg.windows.target_window_s = (2.45, 2.72)
    cfg.windows.target_horizon_s = float(td.depth_to_twt(2865.0))
    cfg.conditioning.enable_parabolic_rmo = True
    cfg.conditioning.max_rmo_shift_s = 0.008
    cfg.conditioning.angle_min_deg = 9.0
    cfg.conditioning.angle_max_deg = 32.0
    cfg.conditioning.angle_bin_step_deg = 2.0
    cfg.conditioning.gate1_angle_sweep_max_deg = [25.0, 32.0, 35.0]
    cfg.forward_model.common_bandpass_hz = (8.0, 35.0)
    cfg.forward_model.run_fullwave_reflectivity_check = False

    from volve_avo.conditioning import _fractional_time_shift
    from volve_avo.forward_model import build_multilayer_zoeppritz_reflectivity, convolve_reflectivity, resample_well_to_twt

    vp_t, vs_t, rho_t, _ = resample_well_to_twt(well, td, t_s, f_max_hz=cfg.forward_model.f_max_hz)
    refl = build_multilayer_zoeppritz_reflectivity(vp_t, vs_t, rho_t, full_angles)
    wav = ricker_wavelet(24.0, dt_s=0.004, length_s=0.16)
    clean = convolve_reflectivity(refl, wav)
    # Inject real parabolic RMO (+6 ms at 35 deg) so dropping RMO in Gate 1 would break match!
    sin2 = np.sin(np.radians(full_angles)) ** 2
    rmo_shifted = np.column_stack(
        [_fractional_time_shift(clean[:, j], 0.018 * float(sin2[j]), 0.004) for j in range(len(full_angles))]
    )
    noisy = rmo_shifted + rng.normal(0.0, 2e-4, rmo_shifted.shape)
    gather = GatherData(traces=noisy, t_s=t_s, angles_deg=full_angles)
    vsp_q = VspQProfile(twt_s=t_s, q_vsp=np.full_like(t_s, 100.0))

    res = run_pipeline(
        gather_data=gather,
        well_data=well,
        td_table=td,
        vsp_q=vsp_q,
        cfg=cfg,
        q_estimator=lambda g, ts, ang, ctx: np.full(len(ts), 100.0),
        compensator=lambda g, ts, ang, qp, tsg, ctx: g.copy(),
        output_dir=tmp_path,
        generate_plots=False,
    )
    assert 32.0 in res.gate1_angle_sweep and 35.0 in res.gate1_angle_sweep
    pb = res.metrics_by_protocol["ProtocolB_CommonBandpass"]
    for m in ("M0_Raw", "M1_Ctrl", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle"):
        assert np.isclose(res.gate1_angle_sweep[32.0][m], pb[m].nrmse_g, atol=1e-12), (
            f"Gate1[32.0]/{m}={res.gate1_angle_sweep[32.0][m]} != ProtocolB={pb[m].nrmse_g}"
        )


def test_cw_bosr_incoherent_centroid_and_nonstationary_local_noise() -> None:
    """Dipping reflectors across 24 CMPs + 10x shallow-to-deep decay must preserve centroid and deep Q."""
    rng = np.random.default_rng(456)
    dt_s = 0.004
    t_s = np.arange(0.0, 2.8, dt_s, dtype=np.float64)
    angles_deg = np.arange(8.0, 33.0, 2.0, dtype=np.float64)
    sin2 = np.sin(np.radians(angles_deg)) ** 2
    q_true = 65.0
    vp = np.linspace(2000.0, 3200.0, len(t_s))
    wav = ricker_wavelet(30.0, dt_s=dt_s, length_s=0.16)
    t_star = compute_oblique_t_star(t_s, angles_deg, np.full_like(t_s, q_true), vp_profile_ms=vp)

    # Strong non-stationary shallow-to-deep amplitude envelope (10x amplitude = 100x power decay!)
    env = np.where(t_s < 1.0, 10.0, 1.0)
    regional_flat = []
    regional_dip = []
    for idx in range(24):
        sp_a = (rng.random(len(t_s)) < 0.16) * rng.standard_normal(len(t_s)) * env
        sp_b = -0.4 * sp_a
        refl = sp_a[:, None] + sp_b[:, None] * sin2[None, :]
        clean = np.column_stack([np.convolve(refl[:, j], wav, mode="same") for j in range(len(angles_deg))])
        att = apply_forward_q_attenuation(clean, t_s, t_star, f_ref_hz=25.0, gabor_window_s=0.24, gabor_hop_s=0.04)
        noise = rng.normal(0.0, 0.04, att.shape) * (env[:, None] * float(np.sqrt(np.mean(att[t_s >= 1.2] ** 2))))
        tr = att + noise
        regional_flat.append(
            {
                "traces": tr,
                "inline": 10203,
                "xline": 2150 + 16 * idx,
                "cdpx_m": 434000.0 + 120.0 * idx,
                "cdpy_m": 6479000.0,
            }
        )
        # Same signal with strong linear structural dip (1 sample = 4 ms shift per CMP across 24 CMPs = 96 ms!)
        tr_dip = np.roll(tr, idx - 12, axis=0)
        regional_dip.append(
            {
                "traces": tr_dip,
                "inline": 10203,
                "xline": 2150 + 16 * idx,
                "cdpx_m": 434000.0 + 120.0 * idx,
                "cdpy_m": 6479000.0,
            }
        )

    base_ctx = {
        "f_ref_hz": 25.0,
        "ref_window_s": (2.00, 2.30),
        "target_window_s": (2.35, 2.65),
        "target_horizon_s": 2.50,
        "eb_noise_floor_freq_hz": (70.0, 115.0),
        "regional_n_spatial_blocks": 6,
        "vp_profile_ms": vp,
        "regional_meta": {"spatial_aperture_m": 2760.0, "is_regional_transect": True},
    }
    ctx_flat = {**base_ctx, "regional_angle_gathers": regional_flat, "diagnostics": {}}
    ctx_dip = {**base_ctx, "regional_angle_gathers": regional_dip, "diagnostics": {}}
    q_flat = estimate_q_cw_bosr_regional_blind(regional_flat[0]["traces"], t_s, angles_deg, ctx_flat)
    q_dip = estimate_q_cw_bosr_regional_blind(regional_dip[0]["traces"], t_s, angles_deg, ctx_dip)
    d_flat = ctx_flat["diagnostics"]["q_estimator"]
    d_dip = ctx_dip["diagnostics"]["q_estimator"]

    # Incoherent centroid MUST be invariant to 96 ms structural dip across the transect
    assert abs(d_dip["near_centroid_hz"] - d_flat["near_centroid_hz"]) < 1.5, (
        f"Incoherent centroid drifted under dip: flat={d_flat['near_centroid_hz']:.2f}, dip={d_dip['near_centroid_hz']:.2f}"
    )
    assert 45.0 <= float(np.mean(q_flat)) <= 95.0, f"Expected Q near {q_true}, got {float(np.mean(q_flat)):.2f}"
    assert 45.0 <= float(np.mean(q_dip)) <= 95.0, f"Expected dipping Q near {q_true}, got {float(np.mean(q_dip)):.2f}"
    assert d_flat["n_pairs"] >= 100 and d_dip["n_pairs"] >= 100


def test_morozov_converged_telemetry_and_nonconvergence_flag() -> None:
    """Verify compensator logs morozov_converged=True normally and explicitly False when hitting c grid floor."""
    rng = np.random.default_rng(789)
    dt_s = 0.004
    t_s = np.arange(0.0, 2.6, dt_s)
    angles = np.arange(8.0, 31.0, 2.0)
    sin2 = np.sin(np.radians(angles)) ** 2
    p = np.zeros_like(t_s)
    p[500] = 1.0
    p[580] = -0.8
    wav = ricker_wavelet(22.0, dt_s=dt_s, length_s=0.16)
    refl = p[:, None] + (-0.4 * p)[:, None] * sin2[None, :]
    clean = np.column_stack([np.convolve(refl[:, j], wav, mode="same") for j in range(len(angles))])
    rms = float(np.sqrt(np.mean(clean[450:620, :] ** 2)))
    noisy = clean + rng.normal(0.0, 0.05 * rms, clean.shape)

    ctx_ok = {"f_ref_hz": 22.0, "ref_window_s": (1.85, 2.15), "target_window_s": (2.20, 2.48), "diagnostics": {}}
    q_ok = np.full_like(t_s, 110.0)
    compensate_satdamp_wiener_p0(noisy, t_s, angles, q_ok, compute_oblique_t_star(t_s, angles, q_ok), ctx_ok)
    d_ok = ctx_ok["diagnostics"]["compensator_calls"][-1]
    assert d_ok["morozov_converged"] is True
    assert d_ok["morozov_ratio"] <= 1.0 + 1e-9

    # Unrealistically tiny Q=15 on moderate-SNR unattenuated gather forces Morozov to hit c=1e-3 floor
    ctx_bad = {"f_ref_hz": 22.0, "ref_window_s": (1.85, 2.15), "target_window_s": (2.20, 2.48), "diagnostics": {}}
    q_bad = np.full_like(t_s, 15.0)
    compensate_satdamp_wiener_p0(noisy, t_s, angles, q_bad, compute_oblique_t_star(t_s, angles, q_bad), ctx_bad)
    d_bad = ctx_bad["diagnostics"]["compensator_calls"][-1]
    assert d_bad["morozov_converged"] is False
    assert d_bad["morozov_ratio"] > 1.0
