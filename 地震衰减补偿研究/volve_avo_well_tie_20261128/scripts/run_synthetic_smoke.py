"""Zero-data Volve-like thin-bed high-frequency tuning viscoelastic synthetic smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from volve_avo.conditioning import compute_oblique_t_star
from volve_avo.config import PipelineConfig
from volve_avo.forward_model import (
    build_multilayer_zoeppritz_reflectivity,
    convolve_reflectivity,
    resample_well_to_twt,
    ricker_wavelet,
)
from volve_avo.io_volve import GatherData, TimeDepthTable, VspQProfile, WellLogData
from volve_avo.operators import apply_forward_q_attenuation, load_callable_hook
from volve_avo.pipeline import run_pipeline


def build_volve_like_synthetic_dataset(seed: int = 42) -> tuple[GatherData, WellLogData, TimeDepthTable, VspQProfile, PipelineConfig]:
    """Generate a realistic Volve-like Shetland-Chalk + thin-bed Hugin tuning viscoelastic prestack dataset."""
    rng = np.random.default_rng(seed)

    # Fine depth log (0.5 m spacing, 1800 m to 3600 m TVDSS)
    z = np.arange(1800.0, 3600.0, 0.5, dtype=np.float64)
    n_z = len(z)

    # Background North Sea overburden shale trend
    vp = 2400.0 + 0.55 * (z - 1800.0) + rng.normal(0.0, 22.0, n_z)
    vs = 0.46 * vp + rng.normal(0.0, 12.0, n_z)
    rho = 2220.0 + 0.12 * (z - 1800.0) + rng.normal(0.0, 15.0, n_z)

    # Overlying Shetland Chalk reference interval (2480-2640 m -> ~2.25-2.36 s TWT)
    chalk = (z >= 2480.0) & (z <= 2640.0)
    vp[chalk] += 950.0
    vs[chalk] += 620.0
    rho[chalk] += 260.0

    # Thin-bed high-frequency tuning Hugin hydrocarbon sand package (3020-3054 m -> ~2.59-2.64 s TWT)
    # Two thin porous oil sands (14 m and 11 m) separated by a 9 m Heather-like shale lamina -> strong tuning!
    sand1 = (z >= 3020.0) & (z <= 3034.0)
    sand2 = (z >= 3043.0) & (z <= 3054.0)
    shale_seal = (z >= 2980.0) & (z < 3020.0)
    vp[shale_seal] -= 180.0
    vs[shale_seal] -= 140.0
    rho[shale_seal] -= 40.0

    for s_mask in (sand1, sand2):
        # Class II/III AVO signature: lower Vp & Rho, relatively high Vs (lower Vp/Vs)
        vp[s_mask] -= 480.0
        vs[s_mask] += 110.0
        rho[s_mask] -= 230.0

    # Basement / Skagerrak transition below 3140 m
    deep = z >= 3140.0
    vp[deep] += 420.0
    vs[deep] += 260.0
    rho[deep] += 130.0

    # Exact integrated two-way time from depth velocity (anchored at t(1800 m) = 1.72 s)
    dz = float(z[1] - z[0])
    twt_well = 1.72 + np.cumsum(2.0 * dz / vp)
    td_table = TimeDepthTable(tvdss_m=z, twt_s=twt_well)
    well = WellLogData(
        well_name="SYN_VOLVE_15_9_F1A",
        depth_tvdss_m=z,
        vp_ms=vp,
        vs_ms=vs,
        rho_kgm3=rho,
        has_measured_dts=True,
    )

    # Seismic TWT grid (2 ms sampling)
    t_s = np.arange(1.80, 3.05, 0.002, dtype=np.float64)
    angles_deg = np.arange(4.0, 36.1, 2.0, dtype=np.float64)

    # True VSP Q profile (realistic North Sea Q ~ 68 in overburden, dropping to ~44 across shale/reservoir)
    q_true = np.where(t_s < 2.40, 68.0, 44.0)
    vsp_q = VspQProfile(twt_s=t_s, q_vsp=q_true)

    cfg = PipelineConfig()
    cfg.experiment.name = "volve_synthetic_smoke"
    cfg.windows.ref_window_s = (2.18, 2.42)
    cfg.windows.target_window_s = (2.52, 2.82)
    cfg.windows.target_horizon_s = float(td_table.depth_to_twt(3025.0))
    cfg.conditioning.enable_parabolic_rmo = True
    cfg.conditioning.angle_min_deg = 5.0
    cfg.conditioning.angle_max_deg = 32.0

    # Build clean elastic gather with Backus + multi-layer Zoeppritz + 38 Hz Ricker wavelet
    vp_t, vs_t, rho_t, _ = resample_well_to_twt(well, td_table, t_s, f_max_hz=cfg.forward_model.f_max_hz)
    refl = build_multilayer_zoeppritz_reflectivity(vp_t, vs_t, rho_t, angles_deg)
    wav_clean = ricker_wavelet(38.0, dt_s=0.002, length_s=0.128)
    clean_gather = convolve_reflectivity(refl, wav_clean)

    # Apply realistic causal oblique Q attenuation along raypath t*(t0, theta) + realistic seismic scalar + noise
    t_star_true = compute_oblique_t_star(t_s, angles_deg, q_true, vp_profile_ms=vp_t, ref_time_s=cfg.windows.target_horizon_s)
    atten_gather = apply_forward_q_attenuation(
        clean_gather,
        t_s,
        t_star_true,
        f_ref_hz=cfg.experiment.f_ref_hz,
        gabor_window_s=cfg.operators.gabor_window_s,
        gabor_hop_s=cfg.operators.gabor_hop_s,
    )

    # Realistic field scale factor (arbitrary SEG-Y units) + angle-increasing random noise
    field_scalar = 4200.0
    sig_rms = float(np.sqrt(np.mean(atten_gather**2)))
    noise_scale = 0.03 * sig_rms * (1.0 + 0.6 * (angles_deg / 35.0) ** 2)
    super_traces = field_scalar * (atten_gather + rng.normal(0.0, noise_scale[None, :], atten_gather.shape))
    single_traces = field_scalar * (atten_gather + rng.normal(0.0, 2.2 * noise_scale[None, :], atten_gather.shape))

    gather_data = GatherData(
        traces=super_traces,
        t_s=t_s,
        angles_deg=angles_deg,
        single_cdp_traces=single_traces,
        inline=1042,
        crossline=2188,
        ebcdic_header="C01 VOLVE-LIKE SYNTHETIC TRUE-AMPLITUDE PRSDM CIP GATHER IN PP TIME (NO AGC)",
    )
    return gather_data, well, td_table, vsp_q, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-data Volve-like viscoelastic AVO well-tie smoke test.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smoke_run"), help="Output directory")
    parser.add_argument("--q-estimator-hook", type=str, default=None, help="Custom CW-BOSR hook 'pkg.mod:fn'")
    parser.add_argument("--compensator-hook", type=str, default=None, help="Custom A2-EB/satdamp hook 'pkg.mod:fn'")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure rendering")
    args = parser.parse_args()

    gather, well, td_table, vsp_q, cfg = build_volve_like_synthetic_dataset()
    q_hook = load_callable_hook(args.q_estimator_hook)
    comp_hook = load_callable_hook(args.compensator_hook)
    res = run_pipeline(
        gather_data=gather,
        well_data=well,
        td_table=td_table,
        vsp_q=vsp_q,
        cfg=cfg,
        q_estimator=q_hook,
        compensator=comp_hook,
        output_dir=args.output_dir,
        generate_plots=not args.no_plots,
    )

    print("=== SYNTHETIC SMOKE TEST COMPLETE ===")
    print(f"Estimated blind Q mean: {float(np.mean(res.q_est_cw_bosr)):.1f} vs VSP Q mean: {float(np.mean(vsp_q.q_vsp)):.1f}")
    print(f"Backus window: {res.backus.window_length_m:.2f} m | median Thomsen eta: {float(np.nanmedian(res.backus.eta_alkhalifah)):.4f}")
    print(f"Gate 0 Passed: {res.gate0.passed}")
    print(f"C1-C5 Verdict: {'PASS' if res.verdict.passed else 'FAIL'}")
    for k, ok in res.verdict.checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    print("\nGenerated files:")
    for k, v in res.output_files.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
