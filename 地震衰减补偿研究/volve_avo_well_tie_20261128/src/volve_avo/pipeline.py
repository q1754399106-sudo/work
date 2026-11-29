"""End-to-end Volve field AVO well-tie closed-loop pipeline orchestrator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .avo_metrics import (
    AcceptanceVerdict,
    AvoSeries,
    MethodMetrics,
    evaluate_c1_c5_acceptance,
    evaluate_method_vs_synthetic,
)
from .conditioning import condition_gather, mute_angle_range, offset_to_angle_gather
from .config import PipelineConfig
from .forward_model import (
    BackusResult,
    apply_constant_phase_rotation,
    build_fullwave_kennett_gather,
    build_multilayer_zoeppritz_reflectivity,
    convolve_reflectivity,
    estimate_reference_wavelet_phase_deg,
    extract_zero_phase_wavelet_from_near_gather,
    resample_well_to_twt,
    zero_phase_bandpass,
)
from .gate0_audit import Gate0Report, run_gate0_audit
from .io_volve import GatherData, TimeDepthTable, VspQProfile, WellLogData
from .operators import CompensatorFn, QEstimatorFn, run_ablation_suite
from .plotting import (
    METHOD_ORDER,
    export_table1,
    plot_fig1_gathers_and_spectra,
    plot_fig2_dual_protocol_avo,
    plot_fig3_pg_crossplot_and_sensitivity,
)


@dataclass
class PipelineResult:
    gate0: Gate0Report
    q_est_cw_bosr: np.ndarray
    backus: BackusResult
    metrics_by_protocol: dict[str, dict[str, MethodMetrics]]
    verdict: AcceptanceVerdict
    gate1_angle_sweep: dict[float, dict[str, float]] = field(default_factory=dict)
    single_cdp_nrmse_g: dict[str, float] | None = None
    fullwave_ranking_preserved: bool = True
    operator_diagnostics: dict[str, Any] = field(default_factory=dict)
    output_files: dict[str, str] = field(default_factory=dict)


def run_pipeline(
    gather_data: GatherData,
    well_data: WellLogData,
    td_table: TimeDepthTable,
    vsp_q: VspQProfile,
    cfg: PipelineConfig,
    q_estimator: QEstimatorFn | None = None,
    compensator: CompensatorFn | None = None,
    output_dir: str | Path | None = None,
    generate_plots: bool = True,
) -> PipelineResult:
    """Execute the full Volve field AVO well-tie closed-loop workflow (Gate 0 -> Conditioning -> M0-M4 -> Protocol A/B -> Gate 1 -> C1-C5)."""
    cfg.validate()
    out_path = Path(output_dir or cfg.experiment.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    t_s = gather_data.t_s
    dt_s = float(t_s[1] - t_s[0])

    # 1. Backus upscaling + mapping well Vp0, Vs0, Rho onto seismic TWT grid
    vp_t, vs_t, rho_t, backus = resample_well_to_twt(
        well_data,
        td_table,
        t_s,
        f_max_hz=cfg.forward_model.f_max_hz,
        backus_fraction=cfg.forward_model.backus_window_fraction,
    )
    vsp_q_t = vsp_q.interpolate(t_s)

    # Build full-column interval velocity from VSP T-D (surface -> top of log) spliced with Backus Vp0
    td_z, td_t = td_table.tvdss_m, td_table.twt_s
    td_ord = np.argsort(td_t)
    td_z_s, td_t_s = td_z[td_ord], td_t[td_ord]
    v_vsp_int = np.clip(2.0 * np.diff(td_z_s) / np.maximum(np.diff(td_t_s), 1e-4), 1480.0, 6000.0)
    t_mid_vsp = 0.5 * (td_t_s[:-1] + td_t_s[1:])
    v_full_int = np.interp(t_s, t_mid_vsp, v_vsp_int, left=1500.0, right=float(v_vsp_int[-1]))
    twt_log_min = float(td_table.depth_to_twt(float(backus.depth_m[0])))
    twt_log_max = float(td_table.depth_to_twt(float(backus.depth_m[-1])))
    in_log = (t_s >= twt_log_min) & (t_s <= twt_log_max)
    v_full_int[in_log] = vp_t[in_log]

    # 2. Convert offset gather to angle gather if needed
    if gather_data.angles_deg is None:
        if gather_data.offsets_m is None:
            raise ValueError("GatherData must provide either angles_deg or offsets_m.")
        raw_angle_max = max(cfg.conditioning.angle_max_deg, max(cfg.conditioning.gate1_angle_sweep_max_deg))
        full_gather, full_angles = offset_to_angle_gather(
            gather_data.traces,
            t_s,
            gather_data.offsets_m,
            v_int_ms=v_full_int,
            angle_min_deg=cfg.conditioning.angle_min_deg,
            angle_max_deg=raw_angle_max,
            angle_step_deg=cfg.conditioning.angle_bin_step_deg,
        )
        full_single = (
            offset_to_angle_gather(
                gather_data.single_cdp_traces,
                t_s,
                gather_data.offsets_m,
                v_int_ms=v_full_int,
                angle_min_deg=cfg.conditioning.angle_min_deg,
                angle_max_deg=raw_angle_max,
                angle_step_deg=cfg.conditioning.angle_bin_step_deg,
            )[0]
            if gather_data.single_cdp_traces is not None
            else None
        )
    else:
        full_gather = gather_data.traces.copy()
        full_angles = gather_data.angles_deg.copy()
        full_single = gather_data.single_cdp_traces.copy() if gather_data.single_cdp_traces is not None else None

    # 3. Conditioning: main linear AVO window (5-32 deg) + optional smooth parabolic RMO
    cond = condition_gather(
        full_gather,
        t_s,
        full_angles,
        ref_window_s=cfg.windows.ref_window_s,
        angle_min_deg=cfg.conditioning.angle_min_deg,
        angle_max_deg=cfg.conditioning.angle_max_deg,
        enable_parabolic_rmo=cfg.conditioning.enable_parabolic_rmo,
        max_rmo_shift_s=cfg.conditioning.max_rmo_shift_s,
        single_cdp_gather=full_single,
    )
    angles_main = cond.angles_deg

    # Zero-offset well synthetic for Gate 0 raw tie check (constant reference phase fitted on Omega_ref only)
    refl_main = build_multilayer_zoeppritz_reflectivity(vp_t, vs_t, rho_t, angles_main)
    wav_raw = extract_zero_phase_wavelet_from_near_gather(
        cond.gather,
        t_s,
        angles_main,
        window_s=cfg.windows.ref_window_s,
        near_angle_range=cfg.forward_model.near_angle_for_wavelet_deg,
        wavelet_length_s=cfg.forward_model.wavelet_length_s,
    )
    ref_mask_g0 = (t_s >= cfg.windows.ref_window_s[0]) & (t_s <= cfg.windows.ref_window_s[1])
    near_m_g0 = (angles_main >= cfg.forward_model.near_angle_for_wavelet_deg[0]) & (
        angles_main <= cfg.forward_model.near_angle_for_wavelet_deg[1]
    )
    if not np.any(near_m_g0):
        near_m_g0 = angles_main <= np.percentile(angles_main, 40)
    syn_raw_zero = np.convolve(refl_main[:, 0], wav_raw, mode="same")
    raw_ref_ph = estimate_reference_wavelet_phase_deg(
        np.mean(cond.gather[:, near_m_g0], axis=1), syn_raw_zero, ref_mask_g0
    )
    syn_raw_0 = apply_constant_phase_rotation(syn_raw_zero, raw_ref_ph)

    # 4. Gate 0 true-amplitude & preprocessing health audit
    gate0 = run_gate0_audit(
        cond.gather,
        t_s,
        angles_main,
        cfg,
        ebcdic_header=gather_data.ebcdic_header,
        zero_offset_synthetic=syn_raw_0,
    )

    # 5. Run 5-group ablation suite (M0..M4)
    gathers_ablation, q_est, op_diag = run_ablation_suite(
        cond.gather,
        t_s,
        angles_main,
        vsp_q_profile=vsp_q_t,
        vp_profile_ms=v_full_int,
        cfg=cfg,
        q_estimator=q_estimator,
        compensator=compensator,
    )

    # 6. Dual-protocol evaluation (Protocol A: state-matched wavelets; Protocol B: common-bandpass)
    f_lo_cb, f_hi_cb = cfg.forward_model.common_bandpass_hz
    ref_mask = (t_s >= cfg.windows.ref_window_s[0]) & (t_s <= cfg.windows.ref_window_s[1])
    near_w_mask = (angles_main >= cfg.forward_model.near_angle_for_wavelet_deg[0]) & (
        angles_main <= cfg.forward_model.near_angle_for_wavelet_deg[1]
    )
    if not np.any(near_w_mask):
        near_w_mask = angles_main <= np.percentile(angles_main, 40)

    gathers_by_proto: dict[str, dict[str, np.ndarray]] = {
        "ProtocolA_StateMatched": {},
        "ProtocolB_CommonBandpass": {},
    }
    syn_by_proto: dict[str, dict[str, np.ndarray]] = {
        "ProtocolA_StateMatched": {},
        "ProtocolB_CommonBandpass": {},
    }
    metrics_by_proto: dict[str, dict[str, MethodMetrics]] = {
        "ProtocolA_StateMatched": {},
        "ProtocolB_CommonBandpass": {},
    }
    avo_obs_map: dict[str, dict[str, AvoSeries]] = {
        "ProtocolA_StateMatched": {},
        "ProtocolB_CommonBandpass": {},
    }
    avo_syn_map: dict[str, dict[str, AvoSeries]] = {
        "ProtocolA_StateMatched": {},
        "ProtocolB_CommonBandpass": {},
    }

    # Common-bandpass unified wavelet extracted from filtered M3 near-angle stack (constant phase fitted ONLY on Omega_ref)
    m3_cb = zero_phase_bandpass(gathers_ablation["M3_Proposed"], dt_s, f_lo_cb, f_hi_cb)
    wav_cb = extract_zero_phase_wavelet_from_near_gather(
        m3_cb,
        t_s,
        angles_main,
        window_s=cfg.windows.ref_window_s,
        near_angle_range=cfg.forward_model.near_angle_for_wavelet_deg,
        wavelet_length_s=cfg.forward_model.wavelet_length_s,
    )
    syn_cb_zero = zero_phase_bandpass(convolve_reflectivity(refl_main, wav_cb), dt_s, f_lo_cb, f_hi_cb)
    ref_phase_cb_deg = estimate_reference_wavelet_phase_deg(
        np.mean(m3_cb[:, near_w_mask], axis=1),
        np.mean(syn_cb_zero[:, near_w_mask], axis=1),
        ref_mask,
    )
    syn_cb_unified = apply_constant_phase_rotation(syn_cb_zero, ref_phase_cb_deg)
    m0_cb = zero_phase_bandpass(gathers_ablation["M0_Raw"], dt_s, f_lo_cb, f_hi_cb)

    for m in METHOD_ORDER:
        g_obs = gathers_ablation[m]
        # Protocol A: state-matched wavelet from each state's own near-angle stack in Omega_ref (captures HF tuning)
        wav_state = extract_zero_phase_wavelet_from_near_gather(
            g_obs,
            t_s,
            angles_main,
            window_s=cfg.windows.ref_window_s,
            near_angle_range=cfg.forward_model.near_angle_for_wavelet_deg,
            wavelet_length_s=cfg.forward_model.wavelet_length_s,
        )
        syn_state_zero = convolve_reflectivity(refl_main, wav_state)
        ref_ph_state = estimate_reference_wavelet_phase_deg(
            np.mean(g_obs[:, near_w_mask], axis=1),
            np.mean(syn_state_zero[:, near_w_mask], axis=1),
            ref_mask,
        )
        syn_state = apply_constant_phase_rotation(syn_state_zero, ref_ph_state)

        gathers_by_proto["ProtocolA_StateMatched"][m] = g_obs
        syn_by_proto["ProtocolA_StateMatched"][m] = syn_state
        met_a, obs_a, syn_a = evaluate_method_vs_synthetic(
            m, "ProtocolA_StateMatched", g_obs, syn_state, gathers_ablation["M0_Raw"], t_s, angles_main, cfg
        )
        metrics_by_proto["ProtocolA_StateMatched"][m] = met_a
        avo_obs_map["ProtocolA_StateMatched"][m] = obs_a
        avo_syn_map["ProtocolA_StateMatched"][m] = syn_a

        # Protocol B: unified common bandpass (decouples pure bandwidth broadening)
        g_cb = zero_phase_bandpass(g_obs, dt_s, f_lo_cb, f_hi_cb)
        gathers_by_proto["ProtocolB_CommonBandpass"][m] = g_cb
        syn_by_proto["ProtocolB_CommonBandpass"][m] = syn_cb_unified
        met_b, obs_b, syn_b = evaluate_method_vs_synthetic(
            m, "ProtocolB_CommonBandpass", g_cb, syn_cb_unified, m0_cb, t_s, angles_main, cfg
        )
        metrics_by_proto["ProtocolB_CommonBandpass"][m] = met_b
        avo_obs_map["ProtocolB_CommonBandpass"][m] = obs_b
        avo_syn_map["ProtocolB_CommonBandpass"][m] = syn_b

    # 7. Gate 1: Angle-cutoff sensitivity sweep (Protocol B)
    gate1_sweep: dict[float, dict[str, float]] = {}
    for amax in cfg.conditioning.gate1_angle_sweep_max_deg:
        if amax > float(np.max(angles_main)) + 1e-6:
            # Evaluate on full_gather if available angles extend beyond main cutoff
            if amax <= float(np.max(full_angles)) + 1e-6:
                g_ext, ang_ext = mute_angle_range(full_gather, full_angles, cfg.conditioning.angle_min_deg, amax)
                abl_ext, _, _ = run_ablation_suite(
                    g_ext, t_s, ang_ext, vsp_q_t, v_full_int, cfg, q_estimator=q_estimator, compensator=compensator
                )
                refl_ext = build_multilayer_zoeppritz_reflectivity(vp_t, vs_t, rho_t, ang_ext)
                syn_ext_zero = zero_phase_bandpass(convolve_reflectivity(refl_ext, wav_cb), dt_s, f_lo_cb, f_hi_cb)
                syn_ext = apply_constant_phase_rotation(syn_ext_zero, ref_phase_cb_deg)
                raw_ext_cb = zero_phase_bandpass(abl_ext["M0_Raw"], dt_s, f_lo_cb, f_hi_cb)
                gate1_sweep[amax] = {}
                for m in METHOD_ORDER:
                    g_cb_e = zero_phase_bandpass(abl_ext[m], dt_s, f_lo_cb, f_hi_cb)
                    met_e, _, _ = evaluate_method_vs_synthetic(
                        m, "Gate1_Sweep", g_cb_e, syn_ext, raw_ext_cb, t_s, ang_ext, cfg
                    )
                    gate1_sweep[amax][m] = met_e.nrmse_g
            continue
        sub_mask = angles_main <= amax + 1e-6
        if int(np.sum(sub_mask)) < 3:
            continue
        ang_sub = angles_main[sub_mask]
        gate1_sweep[amax] = {}
        for m in METHOD_ORDER:
            met_s, _, _ = evaluate_method_vs_synthetic(
                m,
                "Gate1_Sweep",
                gathers_by_proto["ProtocolB_CommonBandpass"][m][:, sub_mask],
                syn_cb_unified[:, sub_mask],
                m0_cb[:, sub_mask],
                t_s,
                ang_sub,
                cfg,
            )
            gate1_sweep[amax][m] = met_s.nrmse_g

    # Single-CDP sensitivity check (if provided)
    single_cdp_nrmse_g: dict[str, float] | None = None
    if cond.single_cdp_gather is not None:
        sc_abl, _, _ = run_ablation_suite(
            cond.single_cdp_gather,
            t_s,
            angles_main,
            vsp_q_t,
            v_full_int,
            cfg,
            q_estimator=q_estimator,
            compensator=compensator,
        )
        sc_m0_cb = zero_phase_bandpass(sc_abl["M0_Raw"], dt_s, f_lo_cb, f_hi_cb)
        single_cdp_nrmse_g = {}
        for m in ("M0_Raw", "M2_ConvInvQ", "M3_Proposed"):
            sc_cb = zero_phase_bandpass(sc_abl[m], dt_s, f_lo_cb, f_hi_cb)
            met_sc, _, _ = evaluate_method_vs_synthetic(
                m, "SingleCDP_Check", sc_cb, syn_cb_unified, sc_m0_cb, t_s, angles_main, cfg
            )
            single_cdp_nrmse_g[m] = met_sc.nrmse_g

    # 8. 1D elastic full-wave Kennett reflectivity ranking check (transmission + internal multiples)
    fullwave_ok = True
    if cfg.forward_model.run_fullwave_reflectivity_check:
        syn_fw_zero = zero_phase_bandpass(
            build_fullwave_kennett_gather(
                vp_t, vs_t, rho_t, t_s, angles_main, wav_cb, ref_time_s=cfg.windows.target_horizon_s
            ),
            dt_s,
            f_lo_cb,
            f_hi_cb,
        )
        syn_fw = apply_constant_phase_rotation(syn_fw_zero, ref_phase_cb_deg)
        fw_m0, _, _ = evaluate_method_vs_synthetic(
            "M0_Raw", "FullWave_Check", m0_cb, syn_fw, m0_cb, t_s, angles_main, cfg
        )
        fw_m3, _, _ = evaluate_method_vs_synthetic(
            "M3_Proposed",
            "FullWave_Check",
            gathers_by_proto["ProtocolB_CommonBandpass"]["M3_Proposed"],
            syn_fw,
            m0_cb,
            t_s,
            angles_main,
            cfg,
        )
        fullwave_ok = fw_m3.nrmse_g < fw_m0.nrmse_g

    # 9. Evaluate preregistered C1-C5 acceptance criteria
    verdict = evaluate_c1_c5_acceptance(metrics_by_proto, cfg, fullwave_ranking_preserved=fullwave_ok)

    # 10. Export tables, JSON diagnostics, and publication figures
    csv_path, md_path = export_table1(metrics_by_proto, verdict, out_path)
    out_files: dict[str, str] = {
        "table1_csv": str(csv_path),
        "table1_md": str(md_path),
    }

    if generate_plots:
        f1 = out_path / "Fig1_gathers_spectra.png"
        f2 = out_path / "Fig2_dual_protocol_avo.png"
        f3 = out_path / "Fig3_pg_crossplot_sensitivity.png"
        plot_fig1_gathers_and_spectra(
            gathers_ablation,
            syn_by_proto["ProtocolA_StateMatched"]["M3_Proposed"],
            t_s,
            angles_main,
            cfg,
            f1,
        )
        plot_fig2_dual_protocol_avo(
            avo_obs_map,
            avo_syn_map,
            gathers_by_proto,
            syn_by_proto,
            metrics_by_proto,
            t_s,
            angles_main,
            cfg,
            f2,
        )
        plot_fig3_pg_crossplot_and_sensitivity(
            avo_obs_map["ProtocolB_CommonBandpass"],
            avo_syn_map["ProtocolB_CommonBandpass"],
            gate1_sweep,
            single_cdp_nrmse_g,
            t_s,
            cfg,
            f3,
        )
        out_files.update({"fig1": str(f1), "fig2": str(f2), "fig3": str(f3)})

    summary_json = out_path / "run_summary.json"
    summary_payload: dict[str, Any] = {
        "gate0": asdict(gate0),
        "rmo_c2_s": cond.rmo_c2_s,
        "backus_window_m": backus.window_length_m,
        "backus_median_eta": float(np.nanmedian(backus.eta_alkhalifah)),
        "q_est_mean": float(np.mean(q_est)),
        "q_vsp_mean": float(np.mean(vsp_q_t)),
        "operator_diagnostics": op_diag,
        "metrics_by_protocol": {
            proto: {m: asdict(met) for m, met in mdict.items()}
            for proto, mdict in metrics_by_proto.items()
        },
        "verdict": asdict(verdict),
        "gate1_angle_sweep": {str(k): v for k, v in gate1_sweep.items()},
        "single_cdp_nrmse_g": single_cdp_nrmse_g,
        "fullwave_ranking_preserved": fullwave_ok,
        "output_files": out_files,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_files["summary_json"] = str(summary_json)

    return PipelineResult(
        gate0=gate0,
        q_est_cw_bosr=q_est,
        backus=backus,
        metrics_by_protocol=metrics_by_proto,
        verdict=verdict,
        gate1_angle_sweep=gate1_sweep,
        single_cdp_nrmse_g=single_cdp_nrmse_g,
        fullwave_ranking_preserved=fullwave_ok,
        operator_diagnostics=op_diag,
        output_files=out_files,
    )
