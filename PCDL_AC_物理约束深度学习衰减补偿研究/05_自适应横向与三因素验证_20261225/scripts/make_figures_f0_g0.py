"""Generate all Round 5 F0 + G0 publication-ready figures (including 2D seismic sections,
fault-zone zoomed windows, (Pred - Truth) residual sections, and b/S/P/w edge weight maps).

Outputs (300 DPI PNG):
1. figures/fig1_f0_adaptive_vs_baseline.png
2. figures/fig2_g0_factorial_8arm_and_interactions.png
3. figures/fig3_g0_multiband_and_efficiency.png
4. figures/fig4_seismic_sections_f0_g0.png (5 dB full + fault-zone zoom + residuals + weights + waveform)
5. figures/fig5_seismic_sections_15dB.png  (15 dB fault-zone zoom + residuals + weights + waveform)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_2d_dip_tw_unsupervised
from datasets import load_round5_config
from run_suite_f_lateral import build_input_bundle

RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Clean publication typography (with CJK fallback)
plt.rcParams.update(
    {
        "font.sans-serif": ["DejaVu Sans", "Microsoft YaHei", "SimHei"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

# Colorblind-safe Okabe-Ito palette
OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "gray": "#666666",
    "black": "#111111",
}

SEEDS = ("20261224", "20261225", "20261226")
ARMS_G = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7")
ARM_LABELS = {
    "M0": "M0\n(0,0,0)",
    "M1": "M1\n(A)",
    "M2": "M2\n(B)",
    "M3": "M3\n(C)",
    "M4": "M4\n(A+B)",
    "M5": "M5\n(A+C)",
    "M6": "M6\n(B+C)",
    "M7": "M7\n(A+B+C)",
}


def load_summaries():
    f0 = json.loads((RESULTS / "batch_F0_summary.json").read_text(encoding="utf-8"))
    g0 = json.loads((RESULTS / "batch_G0_summary.json").read_text(encoding="utf-8"))
    return f0, g0


def make_fig1_f0(f0: Dict[str, object]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained")
    arms = ("B1", "A1", "R1")
    colors = {"B1": OKABE["blue"], "A1": OKABE["vermilion"], "R1": OKABE["gray"]}
    markers = {"B1": "o", "A1": "s", "R1": "^"}

    for row_i, snr in enumerate(("15", "5")):
        ax_snr = axes[row_i, 0]
        metrics = ("snr_blind", "snr_fault", "snr_gentle")
        m_labels = ("Blind SNR", "Complex-Zone SNR\n(snr_fault)", "Gentle-Zone SNR")
        x = np.arange(len(metrics))
        width = 0.24

        for k, arm in enumerate(arms):
            vals = [[f0["runs"][f"F0_m330_50_{snr}_na_{s}_{arm}"]["metrics"][m] for s in SEEDS] for m in metrics]
            means = [float(np.mean(v)) for v in vals]
            stds = [float(np.std(v, ddof=1)) for v in vals]
            pos = x + (k - 1) * width
            bars = ax_snr.bar(
                pos, means, width=width * 0.9, color=colors[arm], alpha=0.85,
                yerr=stds, capsize=3, label=f"{arm} ({'v4 c²' if arm=='B1' else ('Adaptive SP' if arm=='A1' else 'Shifted R1')})"
            )
            # Overlay raw 3 seeds
            for mi, vlist in enumerate(vals):
                ax_snr.scatter([pos[mi]] * 3, vlist, color=OKABE["black"], s=16, zorder=5, alpha=0.75)
            dy_lbl = 0.065 if snr == "15" else 0.045
            for b_rect, mn, sd, vlist in zip(bars, means, stds, vals):
                y_top = max(mn + sd, float(np.max(vlist)))
                ax_snr.text(b_rect.get_x() + b_rect.get_width() / 2, y_top + dy_lbl, f"{mn:.2f}", ha="center", va="bottom", fontsize=7.5)

        ax_snr.set_xticks(x)
        ax_snr.set_xticklabels(m_labels)
        ax_snr.set_ylabel("SNR (dB)")
        y_lo = 13.0 if snr == "15" else 9.2
        y_hi = 15.65 if snr == "15" else 11.35
        ax_snr.set_ylim(y_lo, y_hi)
        ax_snr.set_title(f"F0 ({snr} dB, Q=50): 3-Seed Mean ± SD (dots = individual seeds)")
        ax_snr.grid(axis="y", alpha=0.25)
        if row_i == 0:
            ax_snr.legend(loc="upper left", frameon=True)

        # Right panel: Paired deltas (A1 - B1) and (A1 - R1) at Best Epoch vs Fixed Epoch-50
        ax_d = axes[row_i, 1]
        cats = ("Blind\n(Best)", "Complex\n(Best)", "Gentle\n(Best)", "Blind\n(Ep50)", "Complex\n(Ep50)")
        d_a_b = []
        d_a_r = []
        for metric, key_m in (
            ("snr_blind", "metrics"),
            ("snr_fault", "metrics"),
            ("snr_gentle", "metrics"),
            ("snr_blind", "metrics_ep50"),
            ("snr_fault", "metrics_ep50"),
        ):
            ab = [
                f0["runs"][f"F0_m330_50_{snr}_na_{s}_A1"][key_m][metric]
                - f0["runs"][f"F0_m330_50_{snr}_na_{s}_B1"][key_m][metric]
                for s in SEEDS
            ]
            ar = [
                f0["runs"][f"F0_m330_50_{snr}_na_{s}_A1"][key_m][metric]
                - f0["runs"][f"F0_m330_50_{snr}_na_{s}_R1"][key_m][metric]
                for s in SEEDS
            ]
            d_a_b.append(ab)
            d_a_r.append(ar)

        xd = np.arange(len(cats))
        w2 = 0.34
        m_ab = [float(np.mean(v)) for v in d_a_b]
        m_ar = [float(np.mean(v)) for v in d_a_r]
        b1 = ax_d.bar(xd - w2 / 2, m_ab, width=w2 * 0.9, color=OKABE["vermilion"], alpha=0.85, label="A1 − B1 (Main Effect)")
        b2 = ax_d.bar(xd + w2 / 2, m_ar, width=w2 * 0.9, color=OKABE["sky"], alpha=0.90, label="A1 − R1 (Spatial Placement)")
        for i in range(len(cats)):
            ax_d.scatter([xd[i] - w2 / 2] * 3, d_a_b[i], color=OKABE["black"], s=16, zorder=5)
            ax_d.scatter([xd[i] + w2 / 2] * 3, d_a_r[i], color=OKABE["black"], s=16, zorder=5)
        for rect, val, raw in list(zip(b1, m_ab, d_a_b)) + list(zip(b2, m_ar, d_a_r)):
            if val >= 0:
                y_pos = max(val, float(np.max(raw))) + 0.015
                va = "bottom"
            else:
                y_pos = min(val, float(np.min(raw))) - 0.016
                va = "top"
            ax_d.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{val:+.3f}", ha="center", va=va, fontsize=7.2)

        ax_d.axhline(0.0, color=OKABE["black"], lw=1.0)
        if snr == "5":
            ax_d.axhline(-0.30, color=OKABE["purple"], ls="--", lw=1.0, label="F0 stop-loss (-0.30 dB)")
        ax_d.set_xticks(xd)
        ax_d.set_xticklabels(cats)
        ax_d.set_ylabel("Paired ΔSNR (dB)")
        ax_d.set_ylim(-0.48, 0.30) if snr == "15" else ax_d.set_ylim(-0.66, 0.36)
        ax_d.set_title(f"F0 ({snr} dB): Paired Gains & Fixed-Epoch-50 Sensitivity")
        ax_d.grid(axis="y", alpha=0.25)
        ax_d.legend(loc="lower right" if snr == "15" else "upper left", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Batch F0 (m330, Q=50, 3 Seeds): Adaptive Weights (A1) vs Round-4 Baseline (B1) & Shifted Control (R1)",
        fontsize=12, fontweight="bold",
    )
    fig.savefig(FIGS / "fig1_f0_adaptive_vs_baseline.png")
    plt.close(fig)


def make_fig2_g0_factorial(g0: Dict[str, object]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), layout="constrained")
    bar_colors = [
        OKABE["blue"],       # M0
        OKABE["sky"],        # M1 (A)
        OKABE["orange"],     # M2 (B)
        OKABE["green"],      # M3 (C)
        "#E69F00",           # M4 (A+B)
        "#009E73",           # M5 (A+C)
        OKABE["vermilion"],  # M6 (B+C)
        OKABE["purple"],     # M7 (A+B+C)
    ]
    hatches = ["", "", "//", "", "//", "..", "//", "//"]

    for row_i, snr in enumerate(("15", "5")):
        ax_arm = axes[row_i, 0]
        x = np.arange(len(ARMS_G))
        m0_f = [g0["runs"][f"G0_m330_50_{snr}_na_{s}_M0"]["metrics"]["snr_fault"] for s in SEEDS]
        m0_b = [g0["runs"][f"G0_m330_50_{snr}_na_{s}_M0"]["metrics"]["snr_blind"] for s in SEEDS]

        df_means, db_means, df_raw, db_raw = [], [], [], []
        for arm in ARMS_G:
            f_vals = [g0["runs"][f"G0_m330_50_{snr}_na_{s}_{arm}"]["metrics"]["snr_fault"] - m0_f[i] for i, s in enumerate(SEEDS)]
            b_vals = [g0["runs"][f"G0_m330_50_{snr}_na_{s}_{arm}"]["metrics"]["snr_blind"] - m0_b[i] for i, s in enumerate(SEEDS)]
            df_means.append(float(np.mean(f_vals)))
            db_means.append(float(np.mean(b_vals)))
            df_raw.append(f_vals)
            db_raw.append(b_vals)

        w = 0.38
        b_f = ax_arm.bar(x - w / 2, df_means, width=w * 0.9, color=OKABE["blue"], alpha=0.88, label="Δ Complex-Zone SNR (vs M0)")
        b_b = ax_arm.bar(x + w / 2, db_means, width=w * 0.9, color=OKABE["orange"], alpha=0.82, label="Δ Blind SNR (vs M0)")
        for i in range(len(ARMS_G)):
            ax_arm.scatter([x[i] - w / 2] * 3, df_raw[i], color=OKABE["black"], s=13, zorder=5)
            ax_arm.scatter([x[i] + w / 2] * 3, db_raw[i], color=OKABE["black"], s=13, zorder=5)
            if i > 0:
                vf = df_means[i]
                if vf >= 0:
                    y_txt = max(vf, float(np.max(df_raw[i]))) + 0.055
                    va_txt = "bottom"
                else:
                    y_txt = min(vf, float(np.min(df_raw[i]))) - 0.065
                    va_txt = "top"
                ax_arm.text(
                    x[i] - w / 2, y_txt,
                    f"{vf:+.2f}", ha="center", va=va_txt, fontsize=7.0, fontweight="bold" if vf > 0 else "normal"
                )
        ax_arm.axhline(0.0, color=OKABE["black"], lw=1.0)
        ax_arm.axhline(-0.10, color=OKABE["vermilion"], ls="--", lw=0.9, label="G0 blind floor (-0.10 dB)")
        ax_arm.set_xticks(x)
        ax_arm.set_xticklabels([ARM_LABELS[a] for a in ARMS_G], fontsize=7.8)
        ax_arm.set_ylabel("Paired ΔSNR vs M0 (dB)")
        ax_arm.set_ylim(-2.26, 0.68)
        ax_arm.set_title(f"G0 ({snr} dB): 8-Arm Paired Gain vs M0 (3 Seeds; B-arms sharply negative)")
        ax_arm.grid(axis="y", alpha=0.25)
        ax_arm.legend(loc="upper right", frameon=True, fontsize=7.4)

        # Right panel: 2x2x2 Marginal Main Effects & Interactions (Complex-Zone SNR: Best vs Ep50)
        ax_int = axes[row_i, 1]
        dec_best = g0["g0_factorial"]["by_snr"][f"snr_{snr}dB"]["snr_fault"]
        dec_ep50 = g0["g0_factorial"]["by_snr"][f"snr_{snr}dB"]["snr_fault_ep50"]
        eff_keys = (
            ("Δ_A\n(Adapt)", "marginal_main_effects", "Delta_A"),
            ("Δ_B\n(MultiB)", "marginal_main_effects", "Delta_B"),
            ("Δ_C\n(StageUpd)", "marginal_main_effects", "Delta_C"),
            ("A×B\n(C=0)", "interactions", "AB_given_C0"),
            ("A×C\n(B=0)", "interactions", "AC_given_B0"),
            ("B×C\n(A=0)", "interactions", "BC_given_A0"),
            ("A×B×C\n(3-way)", "interactions", "ABC_3way"),
        )
        xe = np.arange(len(eff_keys))
        vb = [float(dec_best[grp][k]) for _, grp, k in eff_keys]
        v5 = [float(dec_ep50[grp][k]) for _, grp, k in eff_keys]
        r1 = ax_int.bar(xe - 0.19, vb, width=0.35, color=OKABE["green"], alpha=0.88, label="Best-Epoch Complex SNR")
        r2 = ax_int.bar(xe + 0.19, v5, width=0.35, color=OKABE["purple"], alpha=0.78, label="Fixed Epoch-50 Complex SNR")
        for rect, val in zip(r1, vb):
            ax_int.text(
                rect.get_x() + rect.get_width() / 2, val + (0.05 if val >= 0 else -0.06),
                f"{val:+.3f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=7.0,
            )
        ax_int.axhline(0.0, color=OKABE["black"], lw=1.0)
        ax_int.set_xticks(xe)
        ax_int.set_xticklabels([lbl for lbl, _, _ in eff_keys], fontsize=8.0)
        ax_int.set_ylabel("Factorial Effect (dB)")
        ax_int.set_ylim(-2.05, 0.45)
        ax_int.set_title(f"G0 ({snr} dB): 2×2×2 Main Effects & Interactions (Best vs Ep50)")
        ax_int.grid(axis="y", alpha=0.25)
        ax_int.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Batch G0 2×2×2 Factorial Decomposition (M0–M7): Factor C Positive, Factor A Mixed, Factor B Over-Smoothed",
        fontsize=12, fontweight="bold",
    )
    fig.savefig(FIGS / "fig2_g0_factorial_8arm_and_interactions.png")
    plt.close(fig)


def make_fig3_multiband_and_efficiency(g0: Dict[str, object]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), layout="constrained")

    # Panel A: Low / Mid / High Relative Errors at 15 dB and 5 dB
    ax0 = axes[0]
    x = np.arange(len(ARMS_G))
    for snr, ls, alpha_v in (("15", "-", 0.95), ("5", "--", 0.78)):
        for bname, col, mk in (
            ("low_rel_err", OKABE["blue"], "o"),
            ("mid_rel_err", OKABE["green"], "s"),
            ("high_rel_err", OKABE["vermilion"], "^"),
        ):
            ys = [
                float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_{arm}"]["metrics"]["multiband_errors"][bname] for s in SEEDS]))
                for arm in ARMS_G
            ]
            lbl = f"{bname.split('_')[0].capitalize()} ({snr} dB)"
            ax0.plot(x, ys, linestyle=ls, marker=mk, color=col, alpha=alpha_v, lw=1.7, ms=5.5, label=lbl)
    ax0.set_xticks(x)
    ax0.set_xticklabels(ARMS_G)
    ax0.set_ylabel("Relative Frobenius Error ||B_j(x̂−x*)|| / ||B_j x*||")
    ax0.set_title("(a) Low / Mid / High-Band Errors Across M0–M7")
    ax0.grid(alpha=0.25)
    ax0.legend(ncol=2, fontsize=7.2, loc="center right")

    # Panel B: High-Band RMS Ratio (Amplitude Preservation) — proving B destroys high freq!
    ax1 = axes[1]
    w = 0.36
    rms15 = [
        float(np.mean([g0["runs"][f"G0_m330_50_15_na_{s}_{arm}"]["metrics"]["multiband_errors"]["high_rms_ratio"] for s in SEEDS]))
        for arm in ARMS_G
    ]
    rms5 = [
        float(np.mean([g0["runs"][f"G0_m330_50_5_na_{s}_{arm}"]["metrics"]["multiband_errors"]["high_rms_ratio"] for s in SEEDS]))
        for arm in ARMS_G
    ]
    b15 = ax1.bar(x - w / 2, rms15, width=w * 0.9, color=OKABE["blue"], alpha=0.88, label="15 dB")
    b5 = ax1.bar(x + w / 2, rms5, width=w * 0.9, color=OKABE["orange"], alpha=0.88, label="5 dB")
    for r, v in zip(b15, rms15):
        ax1.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    for r, v in zip(b5, rms5):
        ax1.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ARMS_G)
    ax1.set_ylim(0.0, 0.72)
    ax1.set_ylabel("High-Band RMS Ratio  RMS(B₃ x̂) / RMS(B₃ x*)  (ideal = 1.0)")
    ax1.set_title("(b) High-Band Amplitude Collapse Under Factor B")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right")

    # Panel C: Accuracy (5 dB Complex-Zone SNR) vs Runtime & Peak VRAM
    ax2 = axes[2]
    arm_cols = {
        "M0": OKABE["blue"], "M1": OKABE["sky"], "M2": OKABE["orange"], "M3": OKABE["green"],
        "M4": "#B8860B", "M5": "#006400", "M6": OKABE["vermilion"], "M7": OKABE["purple"],
    }
    label_xy = {
        "M3": (390, 10.31),
        "M5": (430, 10.03),
        "M0": (430, 9.75),
        "M1": (390, 9.45),
        "M4": (475, 8.76),
        "M2": (475, 8.12),
        "M6": (700, 8.15),
        "M7": (760, 8.84),
    }
    for arm in ARMS_G:
        rs = [g0["runs"][f"G0_m330_50_5_na_{s}_{arm}"] for s in SEEDS]
        t_mean = float(np.mean([r["diagnostics"]["train_s"] for r in rs]))
        f_mean = float(np.mean([r["metrics"]["snr_fault"] for r in rs]))
        vram = float(np.mean([r["diagnostics"]["peak_vram_mb"] for r in rs]))
        ax2.scatter(t_mean, f_mean, s=max(vram / 8.0, 50.0), color=arm_cols[arm], edgecolors="black", lw=0.9, zorder=5)
        ax2.annotate(
            f"{arm} ({f_mean:.2f} dB)",
            xy=(t_mean, f_mean),
            xytext=label_xy[arm],
            fontsize=7.6,
            fontweight="bold" if arm == "M3" else "normal",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.75, shrinkA=2, shrinkB=5),
            va="center",
        )
    ax2.set_xlabel("Mean Training Time on 5 dB (s, deterministic CUDA)")
    ax2.set_ylabel("5 dB Complex-Zone SNR (dB)")
    ax2.set_title("(c) 5 dB Complex-Zone Accuracy vs Cost (size ∝ VRAM)")
    ax2.grid(alpha=0.25)
    ax2.set_xlim(150, 1020)
    ax2.set_ylim(8.0, 10.5)

    fig.suptitle(
        "Mechanistic Diagnosis: Multiband Over-Smoothing (Factor B) & Compute-Accuracy Trade-off (G0, 3 Seeds)",
        fontsize=11.5, fontweight="bold",
    )
    fig.savefig(FIGS / "fig3_g0_multiband_and_efficiency.png")
    plt.close(fig)


def _load_pred(path: Path) -> np.ndarray:
    return np.asarray(np.load(path)["pred"], dtype=np.float64)


def make_seismic_section_figure(snr_str: str, out_name: str, seed: int = 20261224) -> None:
    """Create rich 4-row x 5-column seismic section + fault-zone zoom + residual + edge-weight + waveform figure."""
    cfg = load_round5_config()
    bundle = build_input_bundle("m330", "50", snr_str, "na", seed, cfg)
    D_obs = np.asarray(bundle["D_obs"], dtype=np.float64)
    D_sta = np.asarray(bundle["D_sta"], dtype=np.float64)
    L_Q = np.asarray(bundle["L_Q"], dtype=np.float64)
    Tw = np.asarray(bundle["T_weight"], dtype=np.float64)
    slope = np.asarray(bundle["slope"], dtype=np.float32)
    coh = np.asarray(bundle["coherency"], dtype=np.float32)
    fmask = np.asarray(bundle["fault_mask"], dtype=bool)
    ef = bundle["edge_factors"]

    # Deterministic classical ACI2D
    pred_aci2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh)

    # Load saved neural predictions
    pred_m0 = _load_pred(RESULTS / "preds" / f"F0_m330_50_{snr_str}_na_{seed}_B1.npz")
    pred_m1 = _load_pred(RESULTS / "preds" / f"F0_m330_50_{snr_str}_na_{seed}_A1.npz")
    pred_r1 = _load_pred(RESULTS / "preds" / f"F0_m330_50_{snr_str}_na_{seed}_R1.npz")
    pred_m2 = _load_pred(RESULTS / "supp_preds" / f"G0_m330_50_{snr_str}_na_{seed}_M2.npz")
    pred_m3 = _load_pred(RESULTS / "supp_preds" / f"G0_m330_50_{snr_str}_na_{seed}_M3.npz")
    pred_m5 = _load_pred(RESULTS / "supp_preds" / f"G0_m330_50_{snr_str}_na_{seed}_M5.npz")

    # Identify densest 160-trace complex/fault-zone window inside m330
    win_w = 160
    csum = np.cumsum(np.r_[0, fmask.astype(int)])
    best_x0 = int(np.argmax(csum[win_w:] - csum[:-win_w]))
    best_x1 = best_x0 + win_w
    t0, t1 = 450, 1050  # 450-1050 ms deep attenuated complex zone
    # Pick a high-complexity trace inside the zoom window for 1D waveform comparison
    fault_in_zoom = np.where(fmask[best_x0:best_x1])[0] + best_x0
    tr_idx = int(fault_in_zoom[len(fault_in_zoom) // 2])

    # Unified symmetric amplitude clips
    c_clip = float(np.percentile(np.abs(D_sta), 99.0))
    e_clip = 0.45 * c_clip

    # Edge weights in zoom window
    b_map = np.asarray(ef["b"], dtype=np.float64)
    S_map = np.asarray(ef["S"], dtype=np.float64)
    P_map = np.asarray(ef["P"], dtype=np.float64)
    g_map = 0.10 + 0.90 * S_map * P_map
    # Approximate local rebalanced w across zoom window for faithful visualization
    w_map = b_map * g_map * (float(np.sum(b_map[:, best_x0 : best_x1 - 1])) / max(float(np.sum((b_map * g_map)[:, best_x0 : best_x1 - 1])), 1e-12))

    def _win_snr(pred_arr: np.ndarray) -> float:
        p = pred_arr[t0:t1, best_x0:best_x1]
        t = D_sta[t0:t1, best_x0:best_x1]
        return float(10.0 * np.log10(np.sum(t ** 2) / max(np.sum((p - t) ** 2), 1e-30)))

    fig = plt.figure(figsize=(17.5, 13.8), layout="constrained")
    gs = gridspec.GridSpec(4, 5, figure=fig, height_ratios=[1.05, 1.05, 1.05, 1.0])

    # Row 1: Full-Section Seismic Overview (0-1200 ms, 0-700 traces)
    row1_items = [
        ("Ground Truth (D_sta)", D_sta),
        (f"Observed (D_obs, {snr_str} dB)", D_obs),
        (f"ACI2D_Unsup (zoom {_win_snr(pred_aci2):.2f} dB)", pred_aci2),
        (f"M0 / B1 (v4 c², zoom {_win_snr(pred_m0):.2f} dB)", pred_m0),
        (f"M3 (Stage Update C, zoom {_win_snr(pred_m3):.2f} dB)", pred_m3),
    ]
    im_full = None
    row1_axes = []
    for j, (title, arr) in enumerate(row1_items):
        ax = fig.add_subplot(gs[0, j])
        row1_axes.append(ax)
        im_full = ax.imshow(
            arr, aspect="auto", cmap="RdBu_r", vmin=-c_clip, vmax=c_clip,
            extent=[0, arr.shape[1], arr.shape[0], 0], interpolation="nearest",
        )
        # Draw black dashed rectangle marking the complex-zone zoom window
        rect = plt.Rectangle((best_x0, t0), best_x1 - best_x0, t1 - t0, lw=1.4, edgecolor="#111111", facecolor="none", ls="--")
        ax.add_patch(rect)
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        if j == 0:
            ax.set_ylabel("Time (ms)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Trace index")
    fig.colorbar(im_full, ax=row1_axes, location="right", shrink=0.88, pad=0.01, label="Amplitude (unified ±P99)")

    # Row 2: Complex Fault-Zone Zoomed Seismic Sections
    row2_items = [
        (f"Truth Zoom (x={best_x0}–{best_x1})", D_sta),
        (f"M0 / B1 Zoom ({_win_snr(pred_m0):.2f} dB)", pred_m0),
        (f"M1 / A1 Zoom ({_win_snr(pred_m1):.2f} dB)", pred_m1),
        (f"M2 (MultiB B, {_win_snr(pred_m2):.2f} dB)", pred_m2),
        (f"M3 (Stage C, {_win_snr(pred_m3):.2f} dB)", pred_m3),
    ]
    im_z = None
    row2_axes = []
    for j, (title, arr) in enumerate(row2_items):
        ax = fig.add_subplot(gs[1, j])
        row2_axes.append(ax)
        im_z = ax.imshow(
            arr[t0:t1, best_x0:best_x1], aspect="auto", cmap="RdBu_r", vmin=-c_clip, vmax=c_clip,
            extent=[best_x0, best_x1, t1, t0], interpolation="nearest",
        )
        ax.axvline(tr_idx, color="#111111", ls=":", lw=0.9, alpha=0.7)
        ax.set_title(title, fontsize=9.2)
        if j == 0:
            ax.set_ylabel("Zoom Time (ms)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Trace index")
    fig.colorbar(im_z, ax=row2_axes, location="right", shrink=0.88, pad=0.01, label="Amplitude (unified ±P99)")

    # Row 3: Residual Sections (Pred - Truth) in Complex Fault-Zone Zoom
    row3_items = [
        ("ACI2D − Truth", pred_aci2 - D_sta),
        ("M0 / B1 − Truth", pred_m0 - D_sta),
        ("M1 / A1 − Truth", pred_m1 - D_sta),
        ("M2 (MultiB B) − Truth", pred_m2 - D_sta),
        ("M3 (Stage C) − Truth", pred_m3 - D_sta),
    ]
    im_res = None
    row3_axes = []
    for j, (title, err) in enumerate(row3_items):
        ax = fig.add_subplot(gs[2, j])
        row3_axes.append(ax)
        sub_e = err[t0:t1, best_x0:best_x1]
        rmse = float(np.sqrt(np.mean(sub_e ** 2)))
        im_res = ax.imshow(
            sub_e, aspect="auto", cmap="PuOr_r", vmin=-e_clip, vmax=e_clip,
            extent=[best_x0, best_x1, t1, t0], interpolation="nearest",
        )
        ax.set_title(f"{title} (RMSE={rmse:.4f})", fontsize=9.0)
        if j == 0:
            ax.set_ylabel("Zoom Time (ms)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Trace index")
    fig.colorbar(im_res, ax=row3_axes, location="right", shrink=0.88, pad=0.01, label="Residual (Pred − Truth)")

    # Row 4: Edge Weights (b, S, P, w) in Zoom Window + Single Complex-Zone Trace Waveform Comparison
    w_panels = [
        ("Base Weight b = c²", b_map[t0:t1, best_x0 : best_x1 - 1], 0.0, 1.0, "viridis"),
        ("Waveform Similarity S", S_map[t0:t1, best_x0 : best_x1 - 1], 0.0, 1.0, "viridis"),
        ("Dip Consistency P (σ=0.25)", P_map[t0:t1, best_x0 : best_x1 - 1], 0.0, 1.0, "viridis"),
        ("Rebalanced w (A1, clipped 1.5)", w_map[t0:t1, best_x0 : best_x1 - 1], 0.0, 1.5, "magma"),
    ]
    for j, (title, arr, vmin, vmax, cmap_name) in enumerate(w_panels):
        ax = fig.add_subplot(gs[3, j])
        im_w = ax.imshow(
            arr, aspect="auto", cmap=cmap_name, vmin=vmin, vmax=vmax,
            extent=[best_x0, best_x1 - 1, t1, t0], interpolation="nearest",
        )
        ax.set_title(title, fontsize=9.0)
        if j == 0:
            ax.set_ylabel("Zoom Time (ms)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Pair index")
        fig.colorbar(im_w, ax=ax, shrink=0.85, pad=0.02)

    # Panel (3, 4): Single-trace deep complex-zone waveform overlay (t=550..850 ms)
    ax_w = fig.add_subplot(gs[3, 4])
    tw0, tw1 = 550, 850
    t_axis = np.arange(tw0, tw1)
    ax_w.plot(t_axis, D_sta[tw0:tw1, tr_idx], color=OKABE["black"], lw=1.6, label="Truth")
    ax_w.plot(t_axis, pred_m0[tw0:tw1, tr_idx], color=OKABE["blue"], lw=1.1, ls="--", label="M0/B1")
    ax_w.plot(t_axis, pred_m2[tw0:tw1, tr_idx], color=OKABE["orange"], lw=1.1, ls=":", label="M2(B)")
    ax_w.plot(t_axis, pred_m3[tw0:tw1, tr_idx], color=OKABE["green"], lw=1.2, alpha=0.9, label="M3(C)")
    ax_w.set_title(f"Trace x={tr_idx} Deep Waveform ({tw0}–{tw1} ms)", fontsize=9.0)
    ax_w.set_xlabel("Time (ms)")
    ax_w.set_ylabel("Amplitude")
    ax_w.grid(alpha=0.25)
    ax_w.legend(loc="upper right", fontsize=7.2, ncol=2)

    fig.suptitle(
        f"Seismic Section, Complex-Zone Zoom, Residual & Structure-Weight Comparison (Marmousi-II m330, Q=50, SNR={snr_str} dB, Seed {seed})",
        fontsize=12.5, fontweight="bold",
    )
    fig.savefig(FIGS / out_name)
    plt.close(fig)


def main() -> None:
    f0, g0 = load_summaries()
    make_fig1_f0(f0)
    print("Generated fig1_f0_adaptive_vs_baseline.png", flush=True)
    make_fig2_g0_factorial(g0)
    print("Generated fig2_g0_factorial_8arm_and_interactions.png", flush=True)
    make_fig3_multiband_and_efficiency(g0)
    print("Generated fig3_g0_multiband_and_efficiency.png", flush=True)
    make_seismic_section_figure("5", "fig4_seismic_sections_f0_g0.png", seed=20261224)
    print("Generated fig4_seismic_sections_f0_g0.png (5 dB)", flush=True)
    make_seismic_section_figure("15", "fig5_seismic_sections_15dB.png", seed=20261224)
    print("Generated fig5_seismic_sections_15dB.png (15 dB)", flush=True)


if __name__ == "__main__":
    main()
