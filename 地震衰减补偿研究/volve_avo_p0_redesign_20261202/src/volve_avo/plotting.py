"""Publication-grade figure generators (Fig. 1-3) and Table 1 Markdown/CSV exporters (P0-5 redesign)."""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .avo_metrics import AcceptanceVerdict, AvoSeries, MethodMetrics
from .config import PipelineConfig
from .forward_model import apply_constant_phase_rotation


METHOD_ORDER = ("M0_Raw", "M1_Ctrl", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle")
METHOD_LABELS = {
    "M0_Raw": "M0: Raw",
    "M1_Ctrl": "M1: 0-Off / SpecBal",
    "M2_ConvInvQ": "M2: Conv Inv-Q",
    "M3_Proposed": "M3: Proposed (Reg CW-BOSR + Wiener SatDamp)",
    "M4_Oracle": "M4: Oracle (VSP-Q + Wiener SatDamp)",
}
METHOD_COLORS = {
    "M0_Raw": "#7f7f7f",
    "M1_Ctrl": "#8c564b",
    "M2_ConvInvQ": "#ff7f0e",
    "M3_Proposed": "#d62728",
    "M4_Oracle": "#1f77b4",
}


def plot_fig1_gathers_and_spectra(
    gathers: dict[str, np.ndarray],
    syn_gather_prop: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    cfg: PipelineConfig,
    out_path: str | Path,
) -> None:
    """Fig. 1: 5-group ablation gathers + multi-layer well synthetic, plus near-vs-far normalized spectra."""
    dt_s = float(t_s[1] - t_s[0])
    t_lo = max(float(t_s[0]), cfg.windows.ref_window_s[0] - 0.12)
    t_hi = min(float(t_s[-1]), cfg.windows.target_window_s[1] + 0.12)
    t_mask = (t_s >= t_lo) & (t_s <= t_hi)
    tar_mask = (t_s >= cfg.windows.target_window_s[0]) & (t_s <= cfg.windows.target_window_s[1])

    panels = [(METHOD_LABELS[m], gathers[m]) for m in METHOD_ORDER] + [("Well Synthetic (Multi-Layer)", syn_gather_prop)]
    fig = plt.figure(figsize=(18, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, len(panels), height_ratios=[2.3, 1.0])

    near_mask = angles_deg <= min(15.0, float(np.percentile(angles_deg, 40)))
    far_mask = angles_deg >= max(22.0, float(np.percentile(angles_deg, 65)))

    for idx, (title, g) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        sub = g[t_mask, :]
        vmax = float(np.percentile(np.abs(sub), 98)) + 1e-12
        ax.imshow(
            sub,
            aspect="auto",
            cmap="seismic",
            vmin=-vmax,
            vmax=vmax,
            extent=[float(angles_deg[0]), float(angles_deg[-1]), t_hi, t_lo],
        )
        for y in cfg.windows.ref_window_s:
            ax.axhline(y, color="tab:green", ls="--", lw=1.0)
        for y in cfg.windows.target_window_s:
            ax.axhline(y, color="gold", ls="-", lw=1.2)
        ax.set_title(title, fontsize=9.0, fontweight="bold")
        ax.set_xlabel("Angle (deg)", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel("TWT (s)", fontsize=9)

        ax_s = fig.add_subplot(gs[1, idx])
        n_tar = int(np.sum(tar_mask))
        win = np.hanning(n_tar)[:, None]
        freqs = np.fft.rfftfreq(n_tar, d=dt_s)
        spec_near = np.mean(np.abs(np.fft.rfft(g[np.ix_(tar_mask, near_mask)] * win, axis=0)), axis=1)
        spec_far = np.mean(np.abs(np.fft.rfft(g[np.ix_(tar_mask, far_mask)] * win, axis=0)), axis=1)
        norm = max(float(np.max(spec_near)), 1e-12)
        ax_s.plot(freqs, spec_near / norm, label="Near", color="#1f77b4", lw=1.4)
        ax_s.plot(freqs, spec_far / norm, label="Far", color="#d62728", ls="--", lw=1.4)
        ax_s.set_xlim(0, min(80.0, float(freqs[-1])))
        ax_s.set_ylim(0, 1.1)
        ax_s.set_xlabel("Freq (Hz)", fontsize=8.5)
        if idx == 0:
            ax_s.set_ylabel("Norm. Amp", fontsize=8.5)
            ax_s.legend(fontsize=7.5, frameon=False)
        ax_s.grid(alpha=0.25)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig2_dual_protocol_avo(
    avo_obs_map: dict[str, dict[str, AvoSeries]],
    avo_syn_map: dict[str, dict[str, AvoSeries]],
    gathers_by_proto: dict[str, dict[str, np.ndarray]],
    syn_by_proto: dict[str, dict[str, np.ndarray]],
    metrics_by_proto: dict[str, dict[str, MethodMetrics]],
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    cfg: PipelineConfig,
    out_path: str | Path,
) -> None:
    """Fig. 2: Dual-protocol (A: state-matched vs B: PB_IndivRefPhase common-bandpass) P(t), G(t), and horizon fit."""
    tar_mask = (t_s >= cfg.windows.target_window_s[0]) & (t_s <= cfg.windows.target_window_s[1])
    t_tar = t_s[tar_mask]
    sin2 = np.sin(np.radians(angles_deg)) ** 2

    protocols = [
        ("ProtocolA_StateMatched", "Protocol A: State-Matched Wavelet (Incl. HF Tuning)"),
        ("ProtocolB_CommonBandpass", "Protocol B: Common-Bandpass (PB_IndivRefPhase)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)

    for row, (pkey, ptitle) in enumerate(protocols):
        ax_p, ax_g, ax_fit = axes[row]
        ph_ref = metrics_by_proto[pkey]["M3_Proposed"].ref_phase_deg
        syn_ref_p = apply_constant_phase_rotation(avo_syn_map[pkey]["M3_Proposed"].p, -ph_ref)
        syn_ref_g = apply_constant_phase_rotation(avo_syn_map[pkey]["M3_Proposed"].g, -ph_ref)
        syn_ref_gather = apply_constant_phase_rotation(syn_by_proto[pkey]["M3_Proposed"], -ph_ref)
        ax_p.plot(t_tar, syn_ref_p[tar_mask], color="black", lw=2.2, label="Well Synthetic (zero-phase ref)", zorder=5)
        ax_g.plot(t_tar, syn_ref_g[tar_mask], color="black", lw=2.2, label="Well Synthetic (zero-phase ref)", zorder=5)

        for m in ("M0_Raw", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle"):
            ls = "-" if m in ("M3_Proposed", "M4_Oracle") else "--"
            lw = 1.8 if m == "M3_Proposed" else 1.25
            ph_m = metrics_by_proto[pkey][m].ref_phase_deg
            p_al = apply_constant_phase_rotation(avo_obs_map[pkey][m].p, -ph_m)
            g_al = apply_constant_phase_rotation(avo_obs_map[pkey][m].g, -ph_m)
            lbl = f"{METHOD_LABELS[m]} (φ={ph_m:+.0f}°)"
            ax_p.plot(t_tar, p_al[tar_mask], color=METHOD_COLORS[m], ls=ls, lw=lw, label=lbl)
            ax_g.plot(t_tar, g_al[tar_mask], color=METHOD_COLORS[m], ls=ls, lw=lw, label=lbl)

        ax_p.set_title(f"{ptitle}\nIntercept P(t) (zero-phase aligned)", fontsize=9.2, fontweight="bold")
        ax_g.set_title(f"{ptitle}\nGradient G(t) (zero-phase aligned)", fontsize=9.2, fontweight="bold")
        ax_p.set_xlabel("TWT (s)")
        ax_g.set_xlabel("TWT (s)")
        ax_p.set_ylabel("Calibrated P")
        ax_g.set_ylabel("Calibrated G")
        ax_p.grid(alpha=0.25)
        ax_g.grid(alpha=0.25)
        ax_p.legend(fontsize=6.8, frameon=False, loc="best")

        h_mask = np.abs(t_s - cfg.windows.target_horizon_s) <= 0.006
        h_indices = np.flatnonzero(h_mask)
        h_idx = (
            int(h_indices[int(np.argmax(np.abs(syn_ref_p[h_indices])))])
            if len(h_indices)
            else int(np.argmin(np.abs(t_s - cfg.windows.target_horizon_s)))
        )

        syn_curve = syn_ref_gather[h_idx, :]
        ax_fit.plot(sin2, syn_curve, "ko-", lw=2.0, ms=4.5, label="Well Synthetic (0°)")
        for m in ("M0_Raw", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle"):
            alpha = metrics_by_proto[pkey][m].alpha_ref
            ph_m = metrics_by_proto[pkey][m].ref_phase_deg
            g_al_m = apply_constant_phase_rotation(gathers_by_proto[pkey][m], -ph_m)
            amp_obs = alpha * g_al_m[h_idx, :]
            ax_fit.plot(
                sin2,
                amp_obs,
                marker=".",
                lw=1.5 if m == "M3_Proposed" else 1.1,
                color=METHOD_COLORS[m],
                label=f"{METHOD_LABELS[m]} (φ={ph_m:+.0f}°)",
            )
        ax_fit.set_title(f"Target Horizon (t={t_s[h_idx]:.3f} s)\nAmplitude vs sin²θ (zero-phase aligned)", fontsize=9.2, fontweight="bold")
        ax_fit.set_xlabel("sin²θ")
        ax_fit.set_ylabel("Calibrated Amplitude")
        ax_fit.grid(alpha=0.25)
        if row == 0:
            ax_fit.legend(fontsize=6.8, frameon=False)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig3_pg_crossplot_and_sensitivity(
    avo_obs_proto_b: dict[str, AvoSeries],
    avo_syn_proto_b: dict[str, AvoSeries],
    gate1_angle_sweep: dict[float, dict[str, float]],
    single_cdp_nrmse_g: dict[str, float] | None,
    t_s: np.ndarray,
    cfg: PipelineConfig,
    out_path: str | Path,
    metrics_proto_b: dict[str, MethodMetrics] | None = None,
) -> None:
    """Fig. 3: Zero-phase-aligned P-G crossplot polarization vectors + Gate 1 & single-CDP sensitivity."""
    ref_mask = (t_s >= cfg.windows.ref_window_s[0]) & (t_s <= cfg.windows.ref_window_s[1])
    h_mask = np.abs(t_s - cfg.windows.target_horizon_s) <= 0.006
    h_indices = np.flatnonzero(h_mask)
    ph_ref = metrics_proto_b["M3_Proposed"].ref_phase_deg if metrics_proto_b else 0.0
    syn_ref_p = apply_constant_phase_rotation(avo_syn_proto_b["M3_Proposed"].p, -ph_ref)
    syn_ref_g = apply_constant_phase_rotation(avo_syn_proto_b["M3_Proposed"].g, -ph_ref)
    h_idx = (
        int(h_indices[int(np.argmax(np.abs(syn_ref_p[h_indices])))])
        if len(h_indices)
        else int(np.argmin(np.abs(t_s - cfg.windows.target_horizon_s)))
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), constrained_layout=True)

    ax1.scatter(syn_ref_p[ref_mask], syn_ref_g[ref_mask], s=14, alpha=0.35, color="black", label="Well Ref Cloud (0°)")
    ax1.annotate(
        "",
        xy=(syn_ref_p[h_idx], syn_ref_g[h_idx]),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 2.4},
    )
    ax1.scatter([syn_ref_p[h_idx]], [syn_ref_g[h_idx]], s=80, color="black", marker="*", zorder=6, label="Well Target Peak (0°)")

    for m in ("M0_Raw", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle"):
        ph_m = metrics_proto_b[m].ref_phase_deg if metrics_proto_b and m in metrics_proto_b else 0.0
        p_al = apply_constant_phase_rotation(avo_obs_proto_b[m].p, -ph_m)
        g_al = apply_constant_phase_rotation(avo_obs_proto_b[m].g, -ph_m)
        p_pt = float(p_al[h_idx])
        g_pt = float(g_al[h_idx])
        lbl = f"{METHOD_LABELS[m]} (φ={ph_m:+.0f}°)" if metrics_proto_b else METHOD_LABELS[m]
        ax1.annotate(
            "",
            xy=(p_pt, g_pt),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": METHOD_COLORS[m], "lw": 1.8 if m == "M3_Proposed" else 1.2},
        )
        ax1.scatter([p_pt], [g_pt], s=55, color=METHOD_COLORS[m], label=lbl, zorder=5)

    ax1.axhline(0, color="gray", lw=0.8, ls=":")
    ax1.axvline(0, color="gray", lw=0.8, ls=":")
    ax1.set_title("P-G Crossplot & Target Polarization (Protocol B: Zero-Phase Aligned PB_IndivRefPhase)", fontsize=9.3, fontweight="bold")
    ax1.set_xlabel("Intercept P")
    ax1.set_ylabel("Gradient G")
    ax1.legend(fontsize=7.5, frameon=False)
    ax1.grid(alpha=0.25)

    ang_cuts = sorted(gate1_angle_sweep.keys())
    for m in ("M0_Raw", "M1_Ctrl", "M2_ConvInvQ", "M3_Proposed", "M4_Oracle"):
        vals = [gate1_angle_sweep[a].get(m, np.nan) for a in ang_cuts]
        ax2.plot(ang_cuts, vals, marker="o", lw=2.0 if m == "M3_Proposed" else 1.3, color=METHOD_COLORS[m], label=METHOD_LABELS[m])

    if single_cdp_nrmse_g:
        x_sc = cfg.conditioning.angle_max_deg + 0.6
        for m in ("M0_Raw", "M3_Proposed"):
            if m in single_cdp_nrmse_g:
                ax2.scatter([x_sc], [single_cdp_nrmse_g[m]], marker="s", s=65, color=METHOD_COLORS[m], edgecolor="black", label=f"{m} (Single-CDP)")

    ax2.set_title("Gate 1 Sensitivity: NRMSE(G) vs Max Angle Cutoff (PB_IndivRefPhase)", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Max Incidence Angle Cutoff (deg)")
    ax2.set_ylabel("Target-Window NRMSE(G)")
    ax2.legend(fontsize=7.5, frameon=False)
    ax2.grid(alpha=0.25)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def export_table1(
    metrics_by_proto: dict[str, dict[str, MethodMetrics]],
    verdict: AcceptanceVerdict,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Export Table 1 quantitative benchmark results to CSV and Markdown (all columns preserved)."""
    out_dir = Path(out_dir)
    csv_path = out_dir / "Table1_metrics.csv"
    md_path = out_dir / "Table1_metrics.md"

    rows: list[dict[str, Any]] = []
    for proto, mdict in metrics_by_proto.items():
        for m in METHOD_ORDER:
            if m in mdict:
                rows.append(asdict(mdict[m]))

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# Table 1: Volve AVO P0 Redesign Quantitative Summary (PB_IndivRefPhase + RMS rel_G)",
        "",
        "| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['protocol']} | {r['method']} | {r['ref_phase_deg']:+.1f} | {r['alpha_ref']:.4f} | "
            f"{r['r_p']:.3f} | {r['nrmse_p']:.3f} | {r['r_g']:.3f} | {r['nrmse_g']:.3f} | "
            f"{r['pol_angle_err_deg']:.2f} | {r['horizon_r2']:.3f} | "
            f"{r['rel_g_ratio_obs']:.3f}/{r['rel_g_ratio_syn']:.3f} | "
            f"{r['rel_g_point_obs']:.3f}/{r['rel_g_point_syn']:.3f} | {r['far_hf_power_db_vs_raw']:+.2f} |"
        )
    lines.extend(
        [
            "",
            f"## C1–C5 Acceptance Verdict: **{'PASS' if verdict.passed else 'FAIL / DIAGNOSTIC TRIGGERED'}**",
            "",
        ]
    )
    for k, ok in verdict.checks.items():
        lines.append(f"- **{k}**: {'PASS' if ok else 'FAIL'}")
    lines.append("")
    for k, msg in verdict.details.items():
        lines.append(f"  - `{k}`: {msg}")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path
