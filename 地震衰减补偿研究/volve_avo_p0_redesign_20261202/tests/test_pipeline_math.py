"""Core physics, AVO metric invariants (incl. RMS rel_g), and end-to-end synthetic closed-loop tests."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

from volve_avo.avo_metrics import evaluate_method_vs_synthetic, extract_shuey_pg, fit_out_of_sample_scalar
from volve_avo.config import PipelineConfig
from volve_avo.forward_model import backus_average, zoeppritz_rpp, zoeppritz_scattering_blocks


def test_zoeppritz_normal_incidence_and_identical_media() -> None:
    vp1, vs1, rho1 = 2800.0, 1400.0, 2300.0
    vp2, vs2, rho2 = 3400.0, 1850.0, 2500.0
    expected_r0 = (rho2 * vp2 - rho1 * vp1) / (rho2 * vp2 + rho1 * vp1)
    rpp0 = zoeppritz_rpp(vp1, vs1, rho1, vp2, vs2, rho2, np.array([0.0]))[0]
    assert np.isclose(rpp0, expected_r0, atol=1e-12)

    p = np.sin(np.radians(22.0)) / vp1
    r_d, t_d, t_u, r_u = zoeppritz_scattering_blocks(vp1, vs1, rho1, vp1, vs1, rho1, p)
    assert np.allclose(r_d, 0.0, atol=1e-12)
    assert np.allclose(r_u, 0.0, atol=1e-12)
    assert np.allclose(t_d, np.eye(2), atol=1e-12)
    assert np.allclose(t_u, np.eye(2), atol=1e-12)


def test_backus_average_homogeneous_and_layered() -> None:
    z = np.arange(2000.0, 2200.0, 0.5)
    vp = np.full_like(z, 3200.0)
    vs = np.full_like(z, 1700.0)
    rho = np.full_like(z, 2400.0)
    res_hom = backus_average(z, vp, vs, rho, f_max_hz=60.0)
    assert np.allclose(res_hom.vp0_ms, 3200.0, atol=1e-6)
    assert np.allclose(res_hom.vs0_ms, 1700.0, atol=1e-6)
    assert np.allclose(res_hom.eps_thomsen, 0.0, atol=1e-9)
    assert np.allclose(res_hom.gamma_thomsen, 0.0, atol=1e-9)

    alt = (np.arange(len(z)) % 2) == 0
    vp_l = np.where(alt, 2600.0, 3800.0)
    vs_l = np.where(alt, 1200.0, 2100.0)
    rho_l = np.where(alt, 2250.0, 2550.0)
    res_lay = backus_average(z, vp_l, vs_l, rho_l, f_max_hz=60.0)
    assert float(np.median(res_lay.gamma_thomsen)) > 0.05
    assert float(np.median(res_lay.eps_thomsen)) > 0.01


def test_config_forbids_overlapping_calibration_and_target_windows() -> None:
    cfg = PipelineConfig()
    cfg.windows.ref_window_s = (2.20, 2.60)
    cfg.windows.target_window_s = (2.50, 2.80)
    cfg.windows.target_horizon_s = 2.65
    with pytest.raises(ValueError, match="MUST NOT overlap"):
        cfg.validate()


def test_out_of_sample_scalar_is_independent_of_target_window() -> None:
    n = 100
    ref_mask = np.zeros(n, dtype=bool)
    ref_mask[10:40] = True
    p_syn = np.sin(np.linspace(0, 6, n))
    p_obs = 500.0 * p_syn.copy()
    alpha1 = fit_out_of_sample_scalar(p_obs, p_syn, ref_mask)
    assert np.isclose(alpha1, 1.0 / 500.0, rtol=1e-12)

    p_obs_mut = p_obs.copy()
    p_obs_mut[60:90] *= 99.0
    alpha2 = fit_out_of_sample_scalar(p_obs_mut, p_syn, ref_mask)
    assert alpha2 == alpha1


def test_huber_shuey_resists_far_angle_outlier() -> None:
    angles = np.arange(5.0, 33.0, 3.0)
    sin2 = np.sin(np.radians(angles)) ** 2
    p_true, g_true = -0.08, -0.22
    clean = p_true + g_true * sin2
    corrupted = clean.copy()
    corrupted[-1] += 0.35
    gather = corrupted[None, :]

    huber = extract_shuey_pg(gather, angles, method="huber")
    ols = extract_shuey_pg(gather, angles, method="ols")
    assert abs(huber.g[0] - g_true) < abs(ols.g[0] - g_true)
    assert abs(huber.g[0] - g_true) < 0.03


def test_rms_rel_g_is_scalar_free_and_immune_to_ref_zero_crossing() -> None:
    """Verify RMS rel_g_ratio_obs stays finite & scalar-invariant even when g[r_idx] crosses zero."""
    t_s = np.arange(2.0, 2.9, 0.004)
    angles = np.arange(8.0, 33.0, 2.0)
    sin2 = np.sin(np.radians(angles)) ** 2
    cfg = PipelineConfig()
    cfg.windows.ref_window_s = (2.15, 2.45)
    cfg.windows.target_window_s = (2.55, 2.85)
    cfg.windows.target_horizon_s = 2.70

    # Construct P peaking at t=2.30 where G(2.30) == 0 (zero crossing!) while RMS(G_ref) is non-zero
    p_sig = np.exp(-((t_s - 2.30) / 0.025) ** 2) - 0.8 * np.exp(-((t_s - 2.70) / 0.025) ** 2)
    g_sig = np.sin(2.0 * np.pi * (t_s - 2.30) / 0.08) * np.exp(-((t_s - 2.30) / 0.05) ** 2) - 1.2 * np.exp(
        -((t_s - 2.70) / 0.025) ** 2
    )
    syn = p_sig[:, None] + g_sig[:, None] * sin2[None, :]
    obs1 = 3.7 * syn
    obs2 = -912.5 * syn

    m1, _, _ = evaluate_method_vs_synthetic("M3_Proposed", "ProtocolB", obs1, syn, obs1, t_s, angles, cfg)
    m2, _, _ = evaluate_method_vs_synthetic("M3_Proposed", "ProtocolB", obs2, syn, obs2, t_s, angles, cfg)

    # Legacy single-point ratio explodes at the G zero crossing, whereas RMS ratio is stable and exact
    assert abs(m1.rel_g_point_obs) > 1e6
    assert np.isfinite(m1.rel_g_ratio_obs) and 0.1 < m1.rel_g_ratio_obs < 10.0
    assert np.isclose(m1.rel_g_ratio_obs, m1.rel_g_ratio_syn, rtol=1e-6)
    assert np.isclose(m1.rel_g_ratio_obs, m2.rel_g_ratio_obs, rtol=1e-10)


def test_end_to_end_synthetic_closed_loop(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_synthetic_smoke import build_volve_like_synthetic_dataset
    from volve_avo.pipeline import run_pipeline

    gather, well, td_table, vsp_q, cfg = build_volve_like_synthetic_dataset(seed=7)
    cfg.forward_model.run_fullwave_reflectivity_check = False
    res = run_pipeline(
        gather_data=gather,
        well_data=well,
        td_table=td_table,
        vsp_q=vsp_q,
        cfg=cfg,
        output_dir=tmp_path,
        generate_plots=False,
    )
    assert res.gate0.passed
    for proto in ("ProtocolA_StateMatched", "ProtocolB_CommonBandpass"):
        m0 = res.metrics_by_protocol[proto]["M0_Raw"]
        m3 = res.metrics_by_protocol[proto]["M3_Proposed"]
        assert m3.nrmse_g < m0.nrmse_g
        assert m3.pol_angle_err_deg <= m0.pol_angle_err_deg + 1.0
    assert (tmp_path / "Table1_metrics.csv").exists()
    assert (tmp_path / "Table1_metrics.md").exists()
    assert (tmp_path / "run_summary.json").exists()
