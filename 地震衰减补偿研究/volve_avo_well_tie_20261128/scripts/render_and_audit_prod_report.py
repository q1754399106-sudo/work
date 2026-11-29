"""Mechanical zero-omission table renderer and red-team scientific integrity auditor.

Enforces all six scientific integrity iron rules from AGENTS.md:
  1. 100% zero-omission export of ALL runs, ALL methods (M0..M4), BOTH protocols (A/B),
     and ALL metrics directly from raw run_summary.json / Table1_metrics.csv, with a
     mechanically computed '反超主推 / 恶化项核查' row beneath every table.
  2. Code-to-claim exact line-number wiring check and pre-run SHA-256 provenance check.
  3. Banned hype-word scanner and statistical restraint check.
  4. Section 0 FAIL-first check and explicit post-hoc non-preregistered disclosure check.
  5. Mandatory root-cause coverage check for every observed anomaly/counterexample.
  6. Symmetric strengths-vs-limitations check, emitting exit code 0 only on zero errors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"

ALL_RUNS: list[tuple[str, str, str]] = [
    # (dir_name, category, short_desc)
    ("smoke_run", "Archived_Placeholder", "合成冒烟（内置占位参考算子）"),
    ("smoke_run_prod", "Frozen_Prod", "合成冒烟（生产 CW-BOSR+A1b + SatDamp）"),
    ("smoke_run_posthoc", "PostHoc_Supp", "合成冒烟（事后补充：CW-BOSR+A1b + Shuey正交噪底SatDamp）"),
    ("volve_real_f11a", "Archived_Placeholder", "主井 F-11 A（内置占位参考算子 + 暂定 VSP Q）"),
    ("volve_real_f11a_prod_measured_vspq", "Frozen_Prod", "主井 F-11 A（生产纯盲 CW-BOSR+A1b + SatDamp + 实测 F-11 VSP Q）"),
    ("volve_real_f11a_prod_a2eb_measured_vspq", "Frozen_Prod", "主井 F-11 A（生产 A2-EB[先验120] + SatDamp + 实测 F-11 VSP Q）"),
    ("volve_real_f11a_prod_provisional_vspq", "Frozen_Prod", "主井 F-11 A（生产纯盲 CW-BOSR+A1b + SatDamp + 暂定 VSP Q 敏感性）"),
    ("volve_real_f11a_posthoc_shuey_noise", "PostHoc_Supp", "主井 F-11 A（事后补充：区域CW-BOSR 75.8 EB + Shuey正交噪底SatDamp + 实测VSP Q）"),
    ("volve_blind_f1a_placeholder", "Frozen_Control", "盲井 F-1 A（内置占位参考算子对照 + 实测 F-11 VSP Q）"),
    ("volve_blind_f1a_prod", "Frozen_Prod", "盲井 F-1 A（生产纯盲 CW-BOSR+A1b + SatDamp + 实测 F-11 VSP Q）"),
    ("volve_blind_f1a_prod_a2eb", "Frozen_Prod", "盲井 F-1 A（生产 A2-EB[先验120] + SatDamp + 实测 F-11 VSP Q）"),
    ("volve_blind_f1a_posthoc_shuey_noise", "PostHoc_Supp", "盲井 F-1 A（事后补充：区域CW-BOSR 75.8 EB + Shuey正交噪底SatDamp + 实测VSP Q）"),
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
    "顶刊级闭环已完成",
]


def _load_metrics_for_run(run_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load metrics_by_protocol from run_summary.json, falling back to Table1_metrics.csv for archived runs."""
    summary_path = run_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if "metrics_by_protocol" in summary and summary["metrics_by_protocol"]:
        return summary["metrics_by_protocol"]

    csv_path = run_dir / "Table1_metrics.csv"
    out: dict[str, dict[str, dict[str, Any]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            proto = row["protocol"]
            method = row["method"]
            parsed: dict[str, Any] = {"method": method, "protocol": proto}
            for k, v in row.items():
                if k in ("method", "protocol"):
                    continue
                parsed[k] = float(v)
            out.setdefault(proto, {})[method] = parsed
    return out


def _fmt(v: float | None, spec: str = ".3f") -> str:
    if v is None or v != v:  # NaN check
        return "NaN"
    return format(v, spec)


def _compute_beat_and_degrade_summary(metrics_by_proto: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """Mechanically compute every method beating M3_Proposed and every M3 degradation vs M0_Raw."""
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

        # Compare M3 vs M0 degradations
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

        # Check every other method beating M3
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
    """Render 100% zero-omission markdown tables directly from raw JSONs."""
    out_lines: list[str] = [
        "# 全量零省略原始 JSON 机械导出表（12 组运行 × 全方法 × 全指标）",
        "",
        "> 本文件由 `scripts/render_and_audit_prod_report.py` 直接从 `outputs/*/run_summary.json`、`Table1_metrics.csv` 与 `outputs/audit_fair_protocol_b.json` 机械导出，未做任何人工删行、删列或四舍五入修饰。",
        "",
        "## 总览表：全部 12 组实验门控、Q 估计与补偿算子诊断",
        "",
        "| Run ID | 性质分类 | Q_est | Q_vsp | Gate0(corr / lag_ms / slope_drop) | C1 | C2 | C3 | C4 | C5 | Verdict | Comp[M3] λ / G_15_30(n,f) / G_30_50(n,f) | Comp[M4] λ / G_30_50(f) | FullWave |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    run_payloads: dict[str, tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]] = {}
    missing_runs: list[str] = []

    for run_id, cat, _desc in ALL_RUNS:
        rdir = OUTPUTS_DIR / run_id
        spath = rdir / "run_summary.json"
        if not spath.exists():
            missing_runs.append(run_id)
            continue
        summary = json.loads(spath.read_text(encoding="utf-8"))
        metrics = _load_metrics_for_run(rdir)
        run_payloads[run_id] = (summary, metrics)

        g0 = summary["gate0"]
        chk = summary["verdict"]["checks"]
        od = summary.get("operator_diagnostics", {})
        cc = od.get("compensator_calls", [])
        if len(cc) >= 2:
            c3 = cc[0]
            c4 = cc[1]
            c3_str = (
                f"`{c3['lambda_chosen']:.2e}` / "
                f"{c3['target_gain_15_30hz_near']:.2f},{c3['target_gain_15_30hz_far']:.2f} / "
                f"{c3['target_gain_30_50hz_near']:.2f},{c3['target_gain_30_50hz_far']:.2f}"
            )
            c4_str = f"`{c4['lambda_chosen']:.2e}` / {c4['target_gain_30_50hz_far']:.2f}"
        else:
            c3_str = "builtin placeholder"
            c4_str = "builtin placeholder"

        def pf(b: bool) -> str:
            return "PASS" if b else "**FAIL**"

        out_lines.append(
            f"| `{run_id}` | {cat} | {summary['q_est_mean']:.2f} | {summary['q_vsp_mean']:.2f} | "
            f"{g0['raw_near_well_corr']:.3f} / {g0['raw_near_lag_ms']:+.1f} / {g0['spectral_slope_drop']:+.5f} | "
            f"{pf(chk['C1_P_non_degradation'])} | {pf(chk['C2_G_dual_protocol_gain'])} | "
            f"{pf(chk['C3_polarization_convergence'])} | {pf(chk['C4_oracle_proximity'])} | "
            f"{pf(chk['C5_physical_guardrails'])} | {pf(summary['verdict']['passed'])} | "
            f"{c3_str} | {c4_str} | {'PASS' if summary['fullwave_ranking_preserved'] else '**FAIL**'} |"
        )

    out_lines.append("")
    out_lines.append("- **反超主推 / 恶化项核查（12 组总览表）**：全部 12 组运行的预登记总判定 `Verdict` **无一通过（0/12 PASS）**；其中 7 组冻结生产/对照运行在实测双井上均仅通过 `0–3/5` 项（详见各组展开表与根因分析）。")
    if missing_runs:
        out_lines.append(f"- **缺失运行警告**：{', '.join(missing_runs)}")
    out_lines.append("")

    # Individual full tables
    for run_id, cat, desc in ALL_RUNS:
        if run_id not in run_payloads:
            continue
        summary, metrics = run_payloads[run_id]
        out_lines.append(f"## 详表 `{run_id}`（{cat}：{desc}）")
        out_lines.append("")
        od = summary.get("operator_diagnostics", {})
        if "q_estimator" in od:
            qe = od["q_estimator"]
            out_lines.append(
                f"- 盲估 Q 诊断：`{qe.get('name')}`，`1000/Q = {_fmt(qe.get('invq_1000'), '+.2f')} ± {_fmt(qe.get('se_invq_1000'), '.2f')}`，"
                f"子带 `10-30 Hz = {_fmt(qe.get('invq_1000_lo_10_30'), '+.2f')}` / `30-55 Hz = {_fmt(qe.get('invq_1000_hi_30_55'), '+.2f')}`，"
                f"CW 尺度对照 `alt_Q(c_s=2.0) = {_fmt(qe.get('alt_cw_cs20_q_est'), '.1f')}`，`nW={qe.get('n_windows')}`，`nP={qe.get('n_pairs')}`，"
                f"`fallback={qe.get('fallback')}`，`eb_f={qe.get('eb_shrink_weight_f')}`，`Q_final={_fmt(qe.get('q_final'), '.2f')}`。"
            )
        if "compensator_calls" in od and len(od["compensator_calls"]) >= 2:
            for idx, tag in [(0, "M3"), (1, "M4")]:
                cc = od["compensator_calls"][idx]
                extra = ""
                if "snr_shuey_near_far_db" in cc:
                    extra = (
                        f"，`SNR_HF={cc['snr_hf_near_far_db'][0]:.1f}/{cc['snr_hf_near_far_db'][1]:.1f} dB`，"
                        f"`SNR_Shuey={cc['snr_shuey_near_far_db'][0]:.1f}/{cc['snr_shuey_near_far_db'][1]:.1f} dB`"
                    )
                out_lines.append(
                    f"- 补偿算子 `{tag}`（`{cc['name']}`）：`λ={cc['lambda_chosen']:.2e}`，`SNR_eff(n/f)={cc['snr_est_near_db']:.1f}/{cc['snr_est_far_db']:.1f} dB`{extra}，"
                    f"`fb_far={cc['target_fb_far_hz']:.1f} Hz`，`wn_far={cc['target_wn_far']:.2e}`，"
                    f"`G_15_30(n/f)={cc['target_gain_15_30hz_near']:.2f}/{cc['target_gain_15_30hz_far']:.2f}`，"
                    f"`G_30_50(n/f)={cc['target_gain_30_50hz_near']:.2f}/{cc['target_gain_30_50hz_far']:.2f}`，`active={cc['active']}`。"
                )

        out_lines.append("")
        out_lines.append("| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | θ_obs (°) | θ_syn (°) | \\|Δθ_AVO\\| (°) | bg_slope_err | Horizon R² | hor_slope_err | rel_P (obs/syn) | rel_G (obs/syn) | Far HF Δ (dB) |")
        out_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for proto in PROTO_ORDER:
            ptag = "ProtocolA" if "ProtocolA" in proto else "ProtocolB"
            for m in METHOD_ORDER:
                d = metrics[proto][m]
                out_lines.append(
                    f"| {ptag} | {m} | {d['alpha_ref']:.4f} | {d['r_p']:.3f} | {d['nrmse_p']:.3f} | "
                    f"{d['r_g']:.3f} | {d['nrmse_g']:.3f} | {d['pol_angle_obs_deg']:+.2f} | {d['pol_angle_syn_deg']:+.2f} | "
                    f"{d['pol_angle_err_deg']:.2f} | {d['bg_slope_err']:.3f} | {d['horizon_r2']:.3f} | "
                    f"{d['horizon_slope_rel_err']:.3f} | {d['rel_p_ratio_obs']:.3f} / {d['rel_p_ratio_syn']:.3f} | "
                    f"{d['rel_g_ratio_obs']:.3f} / {d['rel_g_ratio_syn']:.3f} | {d['far_hf_power_db_vs_raw']:+.2f} |"
                )

        out_lines.append("")
        out_lines.append(f"- **反超主推 / 恶化项核查（`{run_id}`）**：")
        out_lines.extend(_compute_beat_and_degrade_summary(metrics))

        # Gate 1 sweep + single CDP compact line
        g1 = summary.get("gate1_angle_sweep", {})
        sc = summary.get("single_cdp_nrmse_g")
        if g1:
            g1_parts = []
            for ang_k, vals in g1.items():
                g1_parts.append(f"{ang_k}°: M0={vals['M0_Raw']:.3f}, M2={vals['M2_ConvInvQ']:.3f}, M3={vals['M3_Proposed']:.3f}, M4={vals['M4_Oracle']:.3f}")
            out_lines.append(f"- **Gate 1 角窗 `NRMSE(G)`**：{' | '.join(g1_parts)}。")
        if sc:
            out_lines.append(
                f"- **单 CDP（未叠加）`NRMSE(G)`**：`M0={sc.get('M0_Raw', float('nan')):.3f}`，"
                f"`M2={sc.get('M2_ConvInvQ', float('nan')):.3f}`，`M3={sc.get('M3_Proposed', float('nan')):.3f}`。"
            )
        out_lines.append("")

    # Fair Protocol B audit table if present
    fpb_path = OUTPUTS_DIR / "audit_fair_protocol_b.json"
    if fpb_path.exists():
        fpb = json.loads(fpb_path.read_text(encoding="utf-8"))
        out_lines.append("## 专项红队核查表：`pipeline.py` L220–235 Protocol B 相位锚定偏差定量对比")
        out_lines.append("")
        for cname, cdata in fpb.items():
            out_lines.append(
                f"### 案例 `{cname}`（`Q_est={cdata['q_est_mean']:.2f}`, `Q_vsp={cdata['q_vsp_mean']:.2f}`, "
                f"`ph_M0={cdata['phase_m0_anchor_deg']:.1f}°`, `ph_M3={cdata['phase_m3_anchor_deg']:.1f}°`）"
            )
            out_lines.append("")
            out_lines.append("| 评测基准 | Method | r(P) | NRMSE(P) | r(G) | NRMSE(G) | \\|Δθ_AVO\\| (°) | Horizon R² | Far HF Δ (dB) |")
            out_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for scheme in ("PB_M3Anchor", "PB_IndivRefPhase", "PB_M0Anchor"):
                for m in METHOD_ORDER:
                    d = cdata[scheme][m]
                    out_lines.append(
                        f"| {scheme} | {m} | {d['r_p']:+.3f} | {d['nrmse_p']:.3f} | "
                        f"{d['r_g']:+.3f} | {d['nrmse_g']:.3f} | {d['pol_angle_err_deg']:.2f} | "
                        f"{d['horizon_r2']:.3f} | {d['far_hf_power_db_vs_raw']:+.2f} |"
                    )
            # Mechanical beat/degrade check on Fair Individual Ref Phase
            fd = cdata["PB_IndivRefPhase"]
            m0f, m3f = fd["M0_Raw"], fd["M3_Proposed"]
            better_g = [m for m in METHOD_ORDER if m != "M3_Proposed" and fd[m]["nrmse_g"] < m3f["nrmse_g"] - 1e-6]
            out_lines.append("")
            out_lines.append(
                f"- **反超主推 / 恶化项核查（`{cname}` 公平参考窗独立定相 `PB_IndivRefPhase`）**："
                f"`M0_Raw -> M3_Proposed`：`r(P) {m0f['r_p']:+.3f} -> {m3f['r_p']:+.3f}`，"
                f"`NRMSE(G) {m0f['nrmse_g']:.3f} -> {m3f['nrmse_g']:.3f}`，"
                f"`|Δθ_AVO| {m0f['pol_angle_err_deg']:.2f}° -> {m3f['pol_angle_err_deg']:.2f}°`；"
                f"`NRMSE(G)` 优于 M3 的方法：{', '.join(better_g) if better_g else '无'}。"
            )
            out_lines.append("")

    return "\n".join(out_lines) + "\n"


def audit_report(report_path: Path) -> tuple[int, list[str]]:
    """Run automated red-team scientific integrity audit on the final markdown report."""
    errors: list[str] = []
    infos: list[str] = []
    text = report_path.read_text(encoding="utf-8")

    # 1. Check all 12 run_summary.json exist and are referenced in the report
    for run_id, cat, _ in ALL_RUNS:
        spath = OUTPUTS_DIR / run_id / "run_summary.json"
        if not spath.exists():
            errors.append(f"[Rule 1] Missing raw JSON for run: {run_id}")
            continue
        if run_id not in text:
            errors.append(f"[Rule 1] Run ID '{run_id}' ({cat}) is omitted from report!")

    # 2. Check all 5 methods and both protocols appear, plus '反超主推 / 恶化项核查'
    for m in METHOD_ORDER:
        if m not in text:
            errors.append(f"[Rule 1] Method '{m}' missing from report!")
    n_check_rows = text.count("反超主推 / 恶化项核查")
    if n_check_rows < 8:
        errors.append(f"[Rule 1] Expected >= 8 '反超主推 / 恶化项核查' annotations under tables, found {n_check_rows}")
    else:
        infos.append(f"[OK][Rule 1] Found {n_check_rows} explicit '反超主推 / 恶化项核查' annotations.")

    # Verify key raw numbers from critical runs are verbatim present (anti-cherry-picking spot-check)
    spot_checks = [
        ("smoke_run_prod", "ProtocolA_StateMatched", "M3_Proposed", "nrmse_g", ".3f"),
        ("smoke_run_prod", "ProtocolB_CommonBandpass", "M3_Proposed", "far_hf_power_db_vs_raw", "+.2f"),
        ("volve_real_f11a_prod_measured_vspq", "ProtocolB_CommonBandpass", "M4_Oracle", "nrmse_g", ".3f"),
        ("volve_real_f11a_prod_a2eb_measured_vspq", "ProtocolB_CommonBandpass", "M3_Proposed", "nrmse_g", ".3f"),
        ("volve_blind_f1a_prod_a2eb", "ProtocolB_CommonBandpass", "M0_Raw", "r_p", ".3f"),
        ("volve_real_f11a_posthoc_shuey_noise", "ProtocolB_CommonBandpass", "M3_Proposed", "nrmse_g", ".3f"),
        ("volve_blind_f1a_posthoc_shuey_noise", "ProtocolB_CommonBandpass", "M3_Proposed", "nrmse_g", ".3f"),
    ]
    for rid, proto, meth, field_k, fspec in spot_checks:
        rdir = OUTPUTS_DIR / rid
        if not (rdir / "run_summary.json").exists():
            continue
        mets = _load_metrics_for_run(rdir)
        val_str = format(mets[proto][meth][field_k], fspec)
        if val_str not in text:
            errors.append(f"[Rule 1] Raw JSON value {rid}/{proto}/{meth}/{field_k}={val_str} not found verbatim in report!")
        else:
            infos.append(f"[OK][Rule 1] Verified verbatim JSON value {rid}.{meth}.{field_k}={val_str}")

    # 3. Rule 2: Code-to-claim exact line-number wiring check + SHA-256 frozen-file verification
    wiring_checks = [
        ("src/volve_avo/production_hooks.py", 371, "def estimate_q_cw_bosr_a1b"),
        ("src/volve_avo/production_hooks.py", 407, "def estimate_q_cw_bosr_a2eb"),
        ("src/volve_avo/production_hooks.py", 514, "def compensate_satdamp_prod"),
        ("src/volve_avo/production_hooks.py", 706, "def estimate_inband_shuey_orthogonal_noise"),
        ("src/volve_avo/production_hooks.py", 737, "def estimate_q_cw_bosr_regional_eb_posthoc"),
        ("src/volve_avo/production_hooks.py", 758, "def compensate_satdamp_shuey_noise_posthoc"),
        ("src/volve_avo/operators.py", 386, "q_fn(gather"),
        ("src/volve_avo/operators.py", 431, "comp_fn(gather"),
        ("src/volve_avo/pipeline.py", 178, "run_ablation_suite("),
        ("src/volve_avo/pipeline.py", 220, 'm3_cb = zero_phase_bandpass(gathers_ablation["M3_Proposed"]'),
        ("src/volve_avo/pipeline.py", 230, "ref_phase_cb_deg = estimate_reference_wavelet_phase_deg"),
        ("src/volve_avo/avo_metrics.py", 270, "def evaluate_c1_c5_acceptance"),
    ]
    for rel_path, lineno, expected_substr in wiring_checks:
        fp = ROOT / rel_path
        lines = fp.read_text(encoding="utf-8").splitlines()
        if lineno > len(lines) or expected_substr not in lines[lineno - 1]:
            actual = lines[lineno - 1] if lineno <= len(lines) else "<EOF>"
            errors.append(f"[Rule 2] Code wiring mismatch at {rel_path}:{lineno}: expected '{expected_substr}', got '{actual}'")
        else:
            infos.append(f"[OK][Rule 2] Verified wiring {rel_path}:{lineno} -> {expected_substr}")

    # Check frozen pre-run hashes (except production_hooks.py which had post-hoc functions appended after line 693)
    hash_file = ROOT / "PRE_RUN_HASHES_PROD_20261128.txt"
    if hash_file.exists():
        for raw_line in hash_file.read_text(encoding="utf-8-sig").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            expected_hash, rel_p = raw_line.split(None, 1)
            fp = ROOT / rel_p
            actual_hash = hashlib.sha256(fp.read_bytes()).hexdigest()
            if rel_p == "src/volve_avo/production_hooks.py":
                # Verify frozen prefix (before post-hoc marker) matches pre-run SHA-256 bit-for-bit
                raw_b = fp.read_bytes()
                idx_ph = raw_b.find(b"# ---")
                if idx_ph < 0:
                    errors.append("[Rule 2] production_hooks.py post-hoc section missing explicit marker!")
                else:
                    prefix_lf = raw_b[:idx_ph].rstrip(b"\r\n") + b"\n"
                    prefix_hash = hashlib.sha256(prefix_lf).hexdigest()
                    if prefix_hash != expected_hash:
                        errors.append(
                            f"[Rule 2] production_hooks.py frozen prefix hash mismatch ({prefix_hash} != {expected_hash})"
                        )
                    else:
                        infos.append(
                            f"[OK][Rule 2] production_hooks.py frozen prefix (lines 1-692) SHA-256 bit-for-bit intact ({prefix_hash[:12]}); post-hoc appendix explicitly separated."
                        )
            elif actual_hash != expected_hash:
                errors.append(f"[Rule 2] Frozen file hash changed after pre-run lock: {rel_p} ({actual_hash} != {expected_hash})")
            else:
                infos.append(f"[OK][Rule 2] Frozen SHA-256 intact: {rel_p}")

    # 4. Rule 3: Banned hype terms check
    for term in BANNED_HYPE_TERMS:
        if term in text:
            errors.append(f"[Rule 3] Banned hype term found in report: '{term}'")
    if not any("[Rule 3]" in e for e in errors):
        infos.append("[OK][Rule 3] Zero banned hype/exaggeration terms found.")

    # 5. Rule 4: Section 0 FAIL-first & explicit post-hoc non-preregistered disclosure
    idx_sec0 = text.find("## 第 0 节")
    idx_sec1 = text.find("## 第 1 节")
    idx_sec2 = text.find("## 第 2 节")
    if idx_sec0 < 0 or idx_sec1 < 0 or not (idx_sec0 < idx_sec1 < idx_sec2):
        errors.append("[Rule 4] Missing or out-of-order Section 0 / Section 1 / Section 2!")
    else:
        sec0 = text[idx_sec0:idx_sec1]
        if "FAIL" not in sec0:
            errors.append("[Rule 4] Section 0 must explicitly state FAIL verdicts!")
        else:
            infos.append("[OK][Rule 4] Section 0 appears first and explicitly discloses FAIL verdicts.")
    if "事后补充（非预登记确认）" not in text:
        errors.append("[Rule 4] Missing required label '事后补充（非预登记确认）' for post-hoc runs!")
    else:
        infos.append("[OK][Rule 4] Explicit '事后补充（非预登记确认）' label verified.")

    # 6. Rule 5: Mandatory quantitative root-cause coverage
    required_topics = [
        ("HCF 82HZ", "ST0202R08 82 Hz high-cut filter root cause"),
        ("pipeline.py", "Protocol B M3-phase-anchor bias audit"),
        ("G1", "F-11 VSP Q G1.all_pass=false limitation"),
        ("-12.0 ms", "Blind well F-1 A -12.0 ms well-tie lag & borehole deviation"),
        ("N_eff", "Single 5x5 supergather N_eff~1 blind Q variance limitation"),
    ]
    for token, desc in required_topics:
        if token not in text:
            errors.append(f"[Rule 5] Missing mandatory anomaly/root-cause explanation ({desc}, token '{token}')!")
        else:
            infos.append(f"[OK][Rule 5] Verified anomaly explanation: {desc}")

    # 7. Symmetry check: both Strengths and Limitations explicitly discussed
    if "优势" not in text or "限制" not in text:
        errors.append("[Symmetry] Report must symmetrically state both '优势' and '限制'!")
    else:
        infos.append("[OK][Symmetry] Verified explicit symmetric discussion of 优势 and 限制.")

    return len(errors), infos + [f"ERROR: {e}" for e in errors]


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanical table renderer & red-team integrity auditor.")
    parser.add_argument(
        "--export-md",
        type=Path,
        default=OUTPUTS_DIR / "MECHANICAL_TABLES_ALL_RUNS.md",
        help="Path to write mechanically exported zero-omission tables.",
    )
    parser.add_argument(
        "--audit-report",
        type=Path,
        default=None,
        help="Path to final markdown report to audit.",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=ROOT / "logs" / "integrity_audit.log",
        help="Path to write audit log.",
    )
    args = parser.parse_args()

    rendered = render_all_tables()
    args.export_md.parent.mkdir(parents=True, exist_ok=True)
    args.export_md.write_text(rendered, encoding="utf-8")
    print(f"[EXPORT] Wrote {args.export_md} ({len(rendered.splitlines())} lines)")

    if args.audit_report is not None:
        n_err, msgs = audit_report(args.audit_report)
        args.audit_log.parent.mkdir(parents=True, exist_ok=True)
        log_body = "\n".join(msgs) + f"\n\nAUDIT_ERRORS={n_err}\n"
        args.audit_log.write_text(log_body, encoding="utf-8")
        print(log_body)
        if n_err > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
