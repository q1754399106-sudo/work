"""Mechanical zero-omission table renderer and 6-Iron-Rule red-team integrity auditor for P0-5 AVO redesign."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"

ALL_RUNS: list[tuple[str, str, str]] = [
    ("smoke_p0_blind", "PreReg_Synth", "合成冒烟（P0-5：单道集 CW-BOSR + 频变 Wiener SatDamp + PB_IndivRefPhase）"),
    ("volve_f11a_measured_vspq_reg_blind", "PreReg_MainWell", "主井 F-11 A（hw=4/25CDP + 64-CMP 3.2km 区域纯盲 CW-BOSR + 频变 Wiener SatDamp + 实测 VSP Q）"),
    ("volve_f11a_measured_vspq_reg_a2eb", "PreReg_MainWell", "主井 F-11 A（hw=4/25CDP + 64-CMP 3.2km 区域 CW-BOSR+A2EB + 频变 Wiener SatDamp + 实测 VSP Q）"),
    ("volve_f11a_provisional_vspq_reg_a2eb", "PreReg_Sensitivity", "主井 F-11 A（hw=4/25CDP + 64-CMP 区域 CW-BOSR+A2EB + 频变 Wiener SatDamp + 暂定 VSP Q 敏感性）"),
    ("volve_f1a_blind_reg_blind", "PreReg_BlindWell", "盲井 F-1 A（hw=4/25CDP + 64-CMP 3.2km 区域纯盲 CW-BOSR + 频变 Wiener SatDamp + 实测 F-11 VSP Q 参考）"),
    ("volve_f1a_blind_reg_a2eb", "PreReg_BlindWell", "盲井 F-1 A（hw=4/25CDP + 64-CMP 3.2km 区域 CW-BOSR+A2EB + 频变 Wiener SatDamp + 实测 F-11 VSP Q 参考）"),
    ("volve_f11a_ablation_local50_a2eb", "PreReg_Ablation", "主井 F-11 A 孔径消融（仅本地 50-CDP 池化 ~0.5km + A2EB + 频变 Wiener SatDamp）"),
    ("volve_f11a_ablation_single25_a2eb", "PreReg_Ablation", "主井 F-11 A 孔径消融（禁用多 CMP 池化，仅单井 25-CDP + A2EB + 频变 Wiener SatDamp）"),
]

METHOD_ORDER = ["M0_Raw", "M1_Ctrl", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle"]
PROTO_ORDER = ["ProtocolA_StateMatched", "ProtocolB_CommonBandpass"]

BANNED_HYPE_TERMS = [
    "颠覆性",
    "重大突破",
    "完美解决",
    "全面领先",
    "绝对优势",
    "彻底攻克",
    "全面击败",
    "完胜",
    "碾压",
    "绝对第一",
    "显著超越",
    "顶刊级闭环已完成",
    "无懈可击",
    "硬核闭环",
    "救命级",
    "稳压",
    "完整闭环",
    "最终定盘",
    "一锤定音",
]


def _fmt(v: Any, spec: str = ".3f") -> str:
    if v is None:
        return "None"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if fv != fv:
        return "NaN"
    return format(fv, spec)


def _compute_beat_and_degrade_summary(metrics_by_proto: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """Mechanically list every method beating M3_Proposed and every M3 degradation vs M0_Raw."""
    lines: list[str] = []
    for proto in PROTO_ORDER:
        if proto not in metrics_by_proto:
            continue
        md = metrics_by_proto[proto]
        m0 = md["M0_Raw"]
        m3 = md["M3_Proposed"]
        tag = "ProtocolA" if "ProtocolA" in proto else "ProtocolB"
        beats: list[str] = []
        degs: list[str] = []

        if m3["r_p"] < m0["r_p"] - 1e-9:
            degs.append(f"`r(P)` 退化（`{m0['r_p']:.3f} -> {m3['r_p']:.3f}`）")
        if m3["nrmse_p"] > m0["nrmse_p"] + 1e-9:
            degs.append(f"`NRMSE(P)` 恶化（`{m0['nrmse_p']:.3f} -> {m3['nrmse_p']:.3f}`）")
        if m3["r_g"] < m0["r_g"] - 1e-9:
            degs.append(f"`r(G)` 退化（`{m0['r_g']:.3f} -> {m3['r_g']:.3f}`）")
        if m3["nrmse_g"] > m0["nrmse_g"] + 1e-9:
            degs.append(f"`NRMSE(G)` 恶化（`{m0['nrmse_g']:.3f} -> {m3['nrmse_g']:.3f}`）")
        if m3["pol_angle_err_deg"] > m0["pol_angle_err_deg"] + 1e-9:
            degs.append(f"`|Δθ_AVO|` 恶化（`{m0['pol_angle_err_deg']:.2f}° -> {m3['pol_angle_err_deg']:.2f}°`）")
        if m3["horizon_r2"] < m0["horizon_r2"] - 1e-9:
            degs.append(f"`Horizon R²` 下降（`{m0['horizon_r2']:.3f} -> {m3['horizon_r2']:.3f}`）")
        if m3["far_hf_power_db_vs_raw"] > 6.0:
            degs.append(f"`Far HF Δ` 超限（`{m3['far_hf_power_db_vs_raw']:+.2f} dB > +6.0 dB`）")

        for metric_key, label, higher_is_better, fmt_s in [
            ("r_p", "r(P)", True, ".3f"),
            ("nrmse_p", "NRMSE(P)", False, ".3f"),
            ("r_g", "r(G)", True, ".3f"),
            ("nrmse_g", "NRMSE(G)", False, ".3f"),
            ("pol_angle_err_deg", "|Δθ_AVO|", False, ".2f"),
            ("horizon_r2", "Horizon R²", True, ".3f"),
        ]:
            better_list = []
            for m in METHOD_ORDER:
                if m == "M3_Proposed":
                    continue
                val = md[m][metric_key]
                ref = m3[metric_key]
                if (higher_is_better and val > ref + 1e-6) or ((not higher_is_better) and val < ref - 1e-6):
                    better_list.append(f"{m}({format(val, fmt_s)})")
            if better_list:
                beats.append(f"{label}[M3={format(m3[metric_key], fmt_s)}]: " + ", ".join(better_list))

        deg_txt = "；".join(degs) if degs else "无相对 M0_Raw 的主指标恶化"
        beat_txt = "；".join(beats) if beats else "无其他组反超 M3_Proposed"
        lines.append(f"  - **{tag}**：相对 M0 恶化/超限项：{deg_txt}。反超 M3 项：{beat_txt}。")
    return lines


def render_all_tables() -> str:
    """Render 100% zero-omission markdown tables directly from raw run_summary.json files."""
    out_lines: list[str] = [
        "# P0-5 预登记实验全量零省略原始 JSON 机械导出表（8 组运行 × 全 5 方法 × 双协议 × 全指标）",
        "",
        "> 本文件由 `scripts/render_and_audit_p0_report.py` 直接从 `outputs/*/run_summary.json` 机械导出，未做任何人工删行、删列或选择性裁剪。",
        "",
        "## 总览表：全部 8 组预登记实验门控、Q 估计与频变 Wiener SatDamp 算子诊断",
        "",
        "| Run ID | 分类 | n_CDP(SG) | n_CMP(Reg) | Q_est | Q_vsp | Gate0(corr/lag/slope) | C1 | C2 | C3 | C4 | C5 | Verdict | Comp[M3] c / λ_in / λ_stop / maxG / G_15_30(n,f) / G_30_50(n,f) | Comp[M4] c / maxG / G_30_50(f) | FullWave |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: |",
    ]

    run_payloads: dict[str, dict[str, Any]] = {}
    pass_count = 0
    total_count = 0

    for run_id, cat, _desc in ALL_RUNS:
        spath = OUTPUTS_DIR / run_id / "run_summary.json"
        if not spath.exists():
            continue
        summary = json.loads(spath.read_text(encoding="utf-8"))
        run_payloads[run_id] = summary
        total_count += 1
        if summary["verdict"]["passed"]:
            pass_count += 1

        g0 = summary["gate0"]
        chk = summary["verdict"]["checks"]
        od = summary.get("operator_diagnostics", {})
        qe = od.get("q_estimator", {})
        cc = od.get("compensator_calls", [])
        n_sg = summary.get("gather_metadata", {}).get("n_cdps_supergather", "syn")
        n_reg = qe.get("n_cmps", 1)

        if len(cc) >= 2:
            c3, c4 = cc[0], cc[1]
            c3_str = (
                f"`{c3['c_chosen']:.2e}` / `{c3['lambda_inband_median']:.2e}` / `{c3['lambda_stopband_median']:.2e}` / "
                f"`{c3['max_gain_observed']:.2f}x` / "
                f"{c3['target_gain_15_30hz_near']:.2f},{c3['target_gain_15_30hz_far']:.2f} / "
                f"{c3['target_gain_30_50hz_near']:.2f},{c3['target_gain_30_50hz_far']:.2f}"
            )
            c4_str = f"`{c4['c_chosen']:.2e}` / `{c4['max_gain_observed']:.2f}x` / {c4['target_gain_30_50hz_far']:.2f}"
        else:
            c3_str = c4_str = "N/A"

        def pf(b: bool) -> str:
            return "PASS" if b else "**FAIL**"

        out_lines.append(
            f"| `{run_id}` | {cat} | {n_sg} | {n_reg} | {summary['q_est_mean']:.2f} | {summary['q_vsp_mean']:.2f} | "
            f"{g0['raw_near_well_corr']:.3f}/{g0['raw_near_lag_ms']:+.1f}/{g0['spectral_slope_drop']:+.5f} | "
            f"{pf(chk['C1_P_non_degradation'])} | {pf(chk['C2_G_dual_protocol_gain'])} | "
            f"{pf(chk['C3_polarization_convergence'])} | {pf(chk['C4_oracle_proximity'])} | "
            f"{pf(chk['C5_physical_guardrails'])} | {pf(summary['verdict']['passed'])} | "
            f"{c3_str} | {c4_str} | {'PASS' if summary['fullwave_ranking_preserved'] else '**FAIL**'} |"
        )

    out_lines.append("")
    out_lines.append(
        f"- **反超主推 / 恶化项核查（8 组总览表）**：全部 {total_count} 组预登记运行中总门控 `Verdict PASS` 计 **{pass_count}/{total_count}** 组；"
        f"所有未通过项及各方法反超 `M3_Proposed` 的指标均于下方 8 张展开表中 100% 逐项列出。"
    )
    out_lines.append("")

    for run_id, cat, desc in ALL_RUNS:
        if run_id not in run_payloads:
            continue
        summary = run_payloads[run_id]
        metrics = summary["metrics_by_protocol"]
        out_lines.append(f"## 详表 `{run_id}`（{cat}：{desc}）")
        out_lines.append("")

        od = summary.get("operator_diagnostics", {})
        if "q_estimator" in od:
            qe = od["q_estimator"]
            blk_str = ", ".join(f"{x:+.1f}" for x in qe.get("block_invq_1000", []))
            out_lines.append(
                f"- 盲估 Q 诊断：`{qe.get('name')}`，`n_cmps={qe.get('n_cmps')}`，`n_groups={qe.get('n_groups')}`（`{qe.get('jackknife_mode')}`），"
                f"孔径 `{_fmt(qe.get('spatial_aperture_m'), '.1f')} m`（`is_regional_transect={qe.get('is_regional_transect')}`），"
                f"`1000/Q = {_fmt(qe.get('invq_1000'), '+.2f')} ± {_fmt(qe.get('se_invq_1000'), '.2f')}`，"
                f"子带 `10-30 Hz = {_fmt(qe.get('invq_1000_lo_10_30'), '+.2f')}` / `30-55 Hz = {_fmt(qe.get('invq_1000_hi_30_55'), '+.2f')}`，"
                f"CW 尺度对照 `alt_Q(c_s=2.0) = {_fmt(qe.get('alt_cw_cs20_q_est'), '.1f')}`，"
                f"`eb_f={_fmt(qe.get('eb_shrink_weight_f'), '.3f')}`，`Q_final={_fmt(qe.get('q_final'), '.2f')}`"
                + (f"，各空间块 `1000/Q=[{blk_str}]`" if blk_str else "")
                + "。"
            )
        if "compensator_calls" in od and len(od["compensator_calls"]) >= 2:
            for idx, tag in [(0, "M3"), (1, "M4")]:
                cc = od["compensator_calls"][idx]
                pb = cc.get("passband_hz", [0.0, 0.0])
                m_conv = cc.get("morozov_converged", None)
                m_rat = cc.get("morozov_ratio", cc.get("morozov_residual_energy", 0.0) / max(cc.get("morozov_target_energy", 1.0), 1e-30))
                out_lines.append(
                    f"- 补偿算子 `{tag}`（`{cc['name']}`）：`c={cc['c_chosen']:.2e}`（`morozov_conv={m_conv}, ratio={m_rat:.3f}`），"
                    f"`F_sig=[{pb[0]:.1f}, {pb[1]:.1f}] Hz`，"
                    f"`SNR_inband={cc['snr_inband_db']:.1f} dB`，`λ_in={cc['lambda_inband_median']:.2e}`，"
                    f"`λ_stop={cc['lambda_stopband_median']:.2e}`，`fb_far={cc['target_fb_far_hz']:.1f} Hz`，"
                    f"`maxG_all={cc['max_gain_observed']:.2f}x`（`maxG_tar={cc['max_gain_target']:.2f}x`, `hard_cap={cc['has_hard_gain_cap']}`），"
                    f"`G_15_30(n/f)={cc['target_gain_15_30hz_near']:.2f}/{cc['target_gain_15_30hz_far']:.2f}`，"
                    f"`G_30_50(n/f)={cc['target_gain_30_50hz_near']:.2f}/{cc['target_gain_30_50hz_far']:.2f}`，`active={cc['active']}`。"
                )

        out_lines.append("")
        out_lines.append(
            "| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \\|Δθ_AVO\\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |"
        )
        out_lines.append(
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )

        for proto in PROTO_ORDER:
            ptag = "ProtocolA" if "ProtocolA" in proto else "ProtocolB"
            for m in METHOD_ORDER:
                d = metrics[proto][m]
                out_lines.append(
                    f"| {ptag} | {m} | {d['ref_phase_deg']:+.1f} | {d['alpha_ref']:.4f} | "
                    f"{d['r_p']:.3f} | {d['nrmse_p']:.3f} | {d['r_g']:.3f} | {d['nrmse_g']:.3f} | "
                    f"{d['pol_angle_obs_deg']:+.2f} | {d['pol_angle_syn_deg']:+.2f} | {d['pol_angle_err_deg']:.2f} | "
                    f"{d['bg_slope_err']:.3f} | {d['horizon_r2']:.3f} | {d['horizon_slope_rel_err']:.3f} | "
                    f"{d['rel_p_ratio_obs']:.3f}/{d['rel_p_ratio_syn']:.3f} | "
                    f"{d['rel_g_ratio_obs']:.3f}/{d['rel_g_ratio_syn']:.3f} | "
                    f"{d['rel_g_point_obs']:.3f}/{d['rel_g_point_syn']:.3f} | {d['far_hf_power_db_vs_raw']:+.2f} |"
                )

        out_lines.append("")
        out_lines.append(f"- **反超主推 / 恶化项核查（`{run_id}`）**：")
        out_lines.extend(_compute_beat_and_degrade_summary(metrics))

        g1 = summary.get("gate1_angle_sweep", {})
        sc = summary.get("single_cdp_nrmse_g")
        fw = summary.get("fullwave_nrmse_g", {})
        if g1:
            g1_parts = [
                f"{ang_k}°: M0={v['M0_Raw']:.3f}, M1={v['M1_Ctrl']:.3f}, M2={v['M2_ConvInvQ']:.3f}, M3={v['M3_Proposed']:.3f}, M4={v['M4_Oracle']:.3f}"
                for ang_k, v in g1.items()
            ]
            out_lines.append(f"- **Gate 1 角窗 `NRMSE(G)`（`PB_IndivRefPhase`）**：{' | '.join(g1_parts)}。")
        if sc:
            sc_parts = ", ".join(f"{m}={sc[m]:.3f}" for m in METHOD_ORDER if m in sc)
            out_lines.append(f"- **单 CDP（未叠加）`NRMSE(G)`（`PB_IndivRefPhase`）**：{sc_parts}。")
        if fw:
            fw_parts = ", ".join(f"{m}={fw[m]:.3f}" for m in METHOD_ORDER if m in fw)
            out_lines.append(
                f"- **1D 弹性 Kennett 全波检验 `NRMSE(G)`（`PB_IndivRefPhase`）**：{fw_parts}（`ranking_preserved={summary['fullwave_ranking_preserved']}`）。"
            )
        out_lines.append("")

    return "\n".join(out_lines) + "\n"


def audit_report(report_path: Path) -> tuple[int, list[str]]:
    """Run automated 6-Iron-Rule red-team scientific integrity audit on RESULTS_ZH.md."""
    errors: list[str] = []
    infos: list[str] = []
    text = report_path.read_text(encoding="utf-8")

    # Rule 1: All 8 runs, all 5 methods, zero omission, strict verbatim row-by-row JSON check
    for run_id, cat, _ in ALL_RUNS:
        spath = OUTPUTS_DIR / run_id / "run_summary.json"
        if not spath.exists():
            errors.append(f"[Rule 1] Missing raw JSON for run: {run_id}")
            continue
        if run_id not in text:
            errors.append(f"[Rule 1] Run ID '{run_id}' ({cat}) omitted from report!")
        summary = json.loads(spath.read_text(encoding="utf-8"))
        # Strict verbatim row-by-row check across ALL 5 methods x BOTH protocols x ALL columns
        for proto in PROTO_ORDER:
            ptag = "ProtocolA" if "ProtocolA" in proto else "ProtocolB"
            for meth in METHOD_ORDER:
                d = summary["metrics_by_protocol"][proto][meth]
                expected_row = (
                    f"| {ptag} | {meth} | {d['ref_phase_deg']:+.1f} | {d['alpha_ref']:.4f} | "
                    f"{d['r_p']:.3f} | {d['nrmse_p']:.3f} | {d['r_g']:.3f} | {d['nrmse_g']:.3f} | "
                    f"{d['pol_angle_obs_deg']:+.2f} | {d['pol_angle_syn_deg']:+.2f} | {d['pol_angle_err_deg']:.2f} | "
                    f"{d['bg_slope_err']:.3f} | {d['horizon_r2']:.3f} | {d['horizon_slope_rel_err']:.3f} | "
                    f"{d['rel_p_ratio_obs']:.3f}/{d['rel_p_ratio_syn']:.3f} | "
                    f"{d['rel_g_ratio_obs']:.3f}/{d['rel_g_ratio_syn']:.3f} | "
                    f"{d['rel_g_point_obs']:.3f}/{d['rel_g_point_syn']:.3f} | {d['far_hf_power_db_vs_raw']:+.2f} |"
                )
                if expected_row not in text:
                    errors.append(f"[Rule 1] Verbatim JSON row missing for {run_id}/{proto}/{meth}!")
        # Verify Gate 1 at 32.0 deg matches Protocol B exactly (no dropped-RMO mismatch)
        g1 = summary.get("gate1_angle_sweep", {})
        if "32.0" in g1:
            for meth in METHOD_ORDER:
                pb_v = float(summary["metrics_by_protocol"]["ProtocolB_CommonBandpass"][meth]["nrmse_g"])
                g1_v = float(g1["32.0"][meth])
                if abs(pb_v - g1_v) > 1e-6:
                    errors.append(f"[Rule 2] {run_id} Gate1[32.0]/{meth}={g1_v:.6f} != ProtocolB={pb_v:.6f}!")
        # Verify no hard 15.0 gain cap in compensator diagnostics
        for cc in summary.get("operator_diagnostics", {}).get("compensator_calls", []):
            if cc.get("has_hard_gain_cap", True) is not False:
                errors.append(f"[Rule 2] {run_id} compensator reports has_hard_gain_cap != False!")
        # Verify real Volve runs used all 25 CDPs (hw=4 fix)
        if run_id.startswith("volve_"):
            n_cdps = summary.get("gather_metadata", {}).get("n_cdps_supergather")
            if n_cdps != 25:
                errors.append(f"[Rule 2] {run_id} expected n_cdps_supergather==25 (hw=4 fix), got {n_cdps}!")
        if summary.get("protocol_b_phase_scheme") != "PB_IndivRefPhase":
            errors.append(f"[Rule 2] {run_id} protocol_b_phase_scheme != PB_IndivRefPhase!")

    # Verify archived v1 pre-registration provenance is preserved alongside post-hoc bug-fix re-run
    v1_hash_file = ROOT / "PRE_RUN_HASHES_V1_PREREG.txt"
    v1_archive_dir = OUTPUTS_DIR / "v1_prereg_archive"
    if v1_hash_file.exists() or v1_archive_dir.exists():
        if not (v1_hash_file.exists() and v1_archive_dir.exists()):
            errors.append("[Rule 4] Incomplete v1 pre-registration archive (both PRE_RUN_HASHES_V1_PREREG.txt and outputs/v1_prereg_archive/ required)!")
        elif "事后" not in text:
            errors.append("[Rule 4] Post-hoc bug-fix re-run MUST explicitly label '事后' (non-pre-registered) in RESULTS_ZH.md!")
        else:
            infos.append("[OK][Rule 4] Verified immutable v1 pre-registration archive preserved and post-hoc bug-fix label disclosed.")

    for m in METHOD_ORDER:
        if m not in text:
            errors.append(f"[Rule 1] Method '{m}' missing from report!")
    n_check_rows = text.count("反超主推 / 恶化项核查")
    if n_check_rows < len(ALL_RUNS) + 1:
        errors.append(f"[Rule 1] Expected >= {len(ALL_RUNS) + 1} '反超主推 / 恶化项核查' rows, found {n_check_rows}")
    else:
        infos.append(f"[OK][Rule 1] Verified all 8 runs, verbatim JSON metrics, and {n_check_rows} beat/degrade rows.")

    # Rule 2: Exact code-line wiring & PRE_RUN_HASHES.txt SHA-256 bit-for-bit check
    wiring_checks = [
        ("src/volve_avo/io_volve.py", "def load_volve_regional_cmp_pool"),
        ("src/volve_avo/production_hooks.py", "def estimate_shuey_signal_and_noise_psd"),
        ("src/volve_avo/production_hooks.py", "def satdamp_transfer_weights_freq"),
        ("src/volve_avo/production_hooks.py", "def compensate_satdamp_wiener_p0"),
        ("src/volve_avo/production_hooks.py", "def estimate_q_cw_bosr_regional_blind"),
        ("src/volve_avo/production_hooks.py", "def estimate_q_cw_bosr_regional_a2eb"),
        ("src/volve_avo/pipeline.py", "def _fit_indiv_ref_phase_synthetic"),
        ("src/volve_avo/avo_metrics.py", "rel_g_rms_obs"),
    ]
    for rel_path, substr in wiring_checks:
        fp = ROOT / rel_path
        src = fp.read_text(encoding="utf-8")
        if substr not in src:
            errors.append(f"[Rule 2] Expected symbol '{substr}' missing from {rel_path}")
        else:
            infos.append(f"[OK][Rule 2] Verified code symbol '{substr}' in {rel_path}")

    hash_file = ROOT / "PRE_RUN_HASHES.txt"
    if not hash_file.exists():
        errors.append("[Rule 2] Missing PRE_RUN_HASHES.txt!")
    else:
        n_hashes = 0
        for raw_line in hash_file.read_text(encoding="utf-8-sig").splitlines():
            raw_line = raw_line.strip()
            if not raw_line or raw_line.startswith("#"):
                continue
            expected_hash, rel_p = raw_line.split(None, 1)
            fp = ROOT / rel_p
            if not fp.exists():
                errors.append(f"[Rule 2] Frozen file missing: {rel_p}")
                continue
            actual_hash = hashlib.sha256(fp.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                errors.append(f"[Rule 2] Frozen file modified after pre-run lock: {rel_p} ({actual_hash[:12]} != {expected_hash[:12]})")
            else:
                n_hashes += 1
        infos.append(f"[OK][Rule 2] Verified {n_hashes} frozen pre-run SHA-256 hashes bit-for-bit intact.")

    # Rule 3: Zero banned hype terms
    for term in BANNED_HYPE_TERMS:
        if term in text:
            errors.append(f"[Rule 3] Banned hype term found in report: '{term}'")
    if not any("[Rule 3]" in e for e in errors):
        infos.append("[OK][Rule 3] Zero banned hype/exaggeration terms found.")

    # Rule 4: Section 0 FAIL-first check
    idx_sec0 = text.find("## 第 0 节")
    idx_sec1 = text.find("## 第 1 节")
    idx_sec2 = text.find("## 第 2 节")
    if idx_sec0 < 0 or idx_sec1 < 0 or idx_sec2 < 0 or not (idx_sec0 < idx_sec1 < idx_sec2):
        errors.append("[Rule 4] Missing or out-of-order Section 0 / Section 1 / Section 2!")
    else:
        infos.append("[OK][Rule 4] Verified Section 0 appears first before Section 1 and Section 2.")

    # Rule 5 & Symmetry: Must discuss both strengths and limitations explicitly
    if "优势" not in text or "限制" not in text:
        errors.append("[Symmetry] Report must symmetrically discuss both '优势' and '限制'!")
    else:
        infos.append("[OK][Symmetry] Verified symmetric discussion of 优势 and 限制.")

    return len(errors), infos + [f"ERROR: {e}" for e in errors]


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanical P0-5 table exporter & red-team integrity auditor.")
    parser.add_argument(
        "--export-md",
        type=Path,
        default=OUTPUTS_DIR / "MECHANICAL_TABLES_ALL_RUNS.md",
        help="Output path for mechanically rendered tables",
    )
    parser.add_argument("--audit-report", type=Path, default=None, help="Report markdown file to audit")
    parser.add_argument("--audit-log", type=Path, default=ROOT / "logs" / "integrity_audit.log", help="Audit log path")
    args = parser.parse_args()

    rendered = render_all_tables()
    args.export_md.parent.mkdir(parents=True, exist_ok=True)
    args.export_md.write_text(rendered, encoding="utf-8")
    print(f"[EXPORT] Wrote {args.export_md} ({len(rendered.splitlines())} lines)")

    if args.audit_report is not None:
        n_err, msgs = audit_report(args.audit_report)
        args.audit_log.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(msgs) + f"\n\nAUDIT_ERRORS={n_err}\n"
        args.audit_log.write_text(body, encoding="utf-8")
        print(body)
        if n_err > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
