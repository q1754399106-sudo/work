"""Generate 2 publication-grade 300-DPI figures for M5.3 Small-Scale Physical-Time Pilot."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

M53_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = M53_ROOT / "results"
FIG_DIR = M53_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#1A1A1A",
    "grey": "#777777",
}

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_fig1_dev_and_time_ood(s: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), layout="constrained")

    # Panel (a): dev_240 7-model trade-off
    ax = axes[0]
    styles = {
        "M2_MultiScaleUNet": ("M2 (Baseline)", OI["black"], "s", 74, (-30, -14)),
        "M52_QOnly_G": ("M5.2-QOnly-G", OI["sky"], "o", 70, (6, 5)),
        "M52_QOnly_L": ("M5.2-QOnly-L", OI["grey"], "v", 68, (6, -11)),
        "M52_ZeroGate_G": ("M5.2-ZeroGate-G", OI["orange"], "^", 76, (-46, 8)),
        "M53_QOnly_PhysTime_G": ("M5.3-QOnly-PT-G", OI["purple"], "D", 78, (-46, -15)),
        "M53_ZeroGate_PhysTime_G": ("M5.3-ZeroGate-PT-G", OI["vermilion"], "*", 145, (-34, 9)),
        "M53_ZeroGate_PhysTime_L": ("M5.3-ZeroGate-PT-L", OI["green"], "P", 90, (-34, 9)),
    }
    m2_o = s["dev_240_summary_7_models"]["M2_MultiScaleUNet"]["overall"]
    ax.axvline(m2_o["beta_rmse"], color=OI["black"], ls=":", lw=1.0, alpha=0.6)
    ax.axhline(m2_o["snr_full"], color=OI["black"], ls=":", lw=1.0, alpha=0.6)
    ax.axvspan(0.455, m2_o["beta_rmse"], ymin=0.42, ymax=1.0, color=OI["green"], alpha=0.05)

    for a, (lbl, col, mk, sz, (dx, dy)) in styles.items():
        o = s["dev_240_summary_7_models"][a]["overall"]
        sd = s["dev_240_summary_7_models"][a]["seed_sd"]
        ax.errorbar(o["beta_rmse"], o["snr_full"], xerr=sd["beta_rmse"], yerr=sd["snr_full"],
                    fmt="none", ecolor=col, elinewidth=0.9, alpha=0.40, zorder=2)
        ax.scatter(o["beta_rmse"], o["snr_full"], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.7, zorder=4)
        ax.annotate(lbl, (o["beta_rmse"], o["snr_full"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.3, color=col, fontweight=("bold" if a.startswith("M53_") else "normal"))
    ax.set_xlim(0.456, 0.483)
    ax.set_ylim(8.22, 8.445)
    ax.set_xlabel("Attenuation β RMSE ↓ (lower better)")
    ax.set_ylabel("Direct Waveform SNR (dB) ↑ (higher better)")
    ax.set_title("(a) Dev-240: PhysTime vs M5.2 & M2 (3 Seeds)")

    # Panels (b) and (c): Zero-shot dev_time_ood_72 across 3 scenarios (beta_rmse and snr_full)
    scenarios = [
        ("S1_Short_064s", "S1: Short\n0.64 s (t0=0)"),
        ("S2_Long_141s", "S2: Long\n1.41 s (t0=0)"),
        ("S3_Shifted_026s", "S3: Shifted\n1.02 s (t0=0.26s)"),
    ]
    bar_archs = [
        ("M2_MultiScaleUNet", "M2 (Rel t)", OI["black"], ""),
        ("M52_QOnly_G", "M5.2-QOnly-G", OI["sky"], ""),
        ("M52_ZeroGate_G", "M5.2-ZG-G", OI["orange"], ""),
        ("M53_QOnly_PhysTime_G", "M5.3-QOnly-PT-G", OI["purple"], "//"),
        ("M53_ZeroGate_PhysTime_G", "M5.3-ZG-PT-G", OI["vermilion"], "//"),
        ("M53_ZeroGate_PhysTime_L", "M5.3-ZG-PT-L", OI["green"], ".."),
    ]
    sx = np.arange(len(scenarios))
    w = 0.13

    for p_idx, (met, ylab, title, ylim, leg_loc) in enumerate([
        ("beta_rmse", "Zero-Shot β RMSE ↓ (lower better)", "(b) Time-OOD-72: Q Error (Huge Gain on S2 Long!)", (0.42, 0.72), "upper right"),
        ("snr_full", "Zero-Shot Waveform SNR (dB) ↑ (higher better)", "(c) Time-OOD-72: Waveform SNR (Drops on S1/S2!)", (5.9, 8.3), "lower left"),
    ]):
        ax = axes[1 + p_idx]
        for b_i, (a, lbl, col, h) in enumerate(bar_archs):
            vals = [s["time_ood_72_results"][sk]["by_arch"][a]["overall"][met] for sk, _ in scenarios]
            pos = sx + (b_i - 2.5) * w
            ax.bar(pos, vals, width=w, color=col, alpha=0.82, edgecolor="black", lw=0.45, hatch=h, label=lbl, zorder=3)
        ax.set_xticks(sx)
        ax.set_xticklabels([sl for _, sl in scenarios], fontsize=7.9)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        if p_idx == 0:
            ax.legend(loc=leg_loc, ncol=2, frameon=True, framealpha=0.92, fontsize=6.9)

    fig.suptitle("M5.3 Physical-Time Pilot (PILOT_STOP): PhysTime Cuts Q Error on Long/Short Windows (-12.5% on S2) but Hurts Waveform SNR", fontsize=10.3, fontweight="bold")
    out_p = FIG_DIR / "fig1_m53_dev240_and_time_ood72.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def make_fig2_learned_bias_and_activity(s: dict) -> Path:
    oa = s["operator_and_phystime_audit"]
    dt_g = np.array(oa["dt_grid_s"], dtype=float)
    dx_g = np.array(oa["dx_grid_rel"], dtype=float)
    hcols = [OI["blue"], OI["vermilion"], OI["green"], OI["purple"]]
    hlss = ["-", "--", "-.", ":"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), layout="constrained")

    # Panel (a): Learned B_h(dt_sec, dx=0) for M53_ZeroGate_PhysTime_G
    ax = axes[0]
    b_dt = np.array(oa["by_arch"]["M53_ZeroGate_PhysTime_G"]["learned_bias_vs_dt_per_head"])
    ax.axvline(0.0, color="#333333", lw=1.0, ls=":")
    ax.axhline(0.0, color="#333333", lw=0.8, ls="--")
    for h in range(4):
        ax.plot(dt_g, b_dt[h], color=hcols[h], ls=hlss[h], lw=1.8, label=f"Head {h+1}")
    ax.set_xlabel("Signed Physical Δt = t_k − t_q (s)\n(← shallower reference | deeper strata →)")
    ax.set_ylabel("Learned Attention Logit Bias B_h(Δt, Δx=0)")
    ax.set_title("(a) ZeroGate-PT-G: Learned Signed Δt Bias")
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    # Panel (b): Learned B_h(dt_sec, dx=0) for M53_QOnly_PhysTime_G
    ax = axes[1]
    b_dt_q = np.array(oa["by_arch"]["M53_QOnly_PhysTime_G"]["learned_bias_vs_dt_per_head"])
    ax.axvline(0.0, color="#333333", lw=1.0, ls=":")
    ax.axhline(0.0, color="#333333", lw=0.8, ls="--")
    for h in range(4):
        ax.plot(dt_g, b_dt_q[h], color=hcols[h], ls=hlss[h], lw=1.8, label=f"Head {h+1}")
    ax.set_xlabel("Signed Physical Δt = t_k − t_q (s)\n(← shallower reference | deeper strata →)")
    ax.set_ylabel("Learned Attention Logit Bias B_h(Δt, Δx=0)")
    ax.set_title("(b) QOnly-PT-G: Learned Signed Δt Bias")
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    # Panel (c): Operator activity comparison across the 3 M5.3 pilot models
    ax = axes[2]
    archs = ["M53_QOnly_PhysTime_G", "M53_ZeroGate_PhysTime_G", "M53_ZeroGate_PhysTime_L"]
    albls = ["QOnly-PT-G", "ZeroGate-PT-G", "ZeroGate-PT-L"]
    acols = [OI["purple"], OI["vermilion"], OI["green"]]
    ahatch = ["", "//", ".."]
    metrics = [
        ("Norm.\nEntropy", "normalized_entropy", 1.0),
        ("Non-local\n(>5×5)", "mean_nonlocal_mass_outside_5x5", 1.0),
        ("Upward\n(Δt<0)", "mean_upward_shallower_mass", 1.0),
        ("||pos||\n/||tok||", "abs_pos_over_tok_norm", 1.0),
        ("||Δb||\n/||b||", "delta_b_over_b_norm", 1.0),
    ]
    mx = np.arange(len(metrics))
    mw = 0.25
    for idx_a, (a, lbl, col, h) in enumerate(zip(archs, albls, acols, ahatch)):
        aa = oa["by_arch"][a]
        vals = [aa[mk] * sc for _, mk, sc in metrics]
        bars = ax.bar(mx + (idx_a - 1) * mw, vals, width=mw, color=col, alpha=0.80, edgecolor="black", lw=0.5, hatch=h, label=lbl, zorder=3)
        for rect, val in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(mx)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=7.6)
    ax.set_ylim(0, 1.78)
    ax.set_ylabel("Activity Magnitude")
    ax.set_title("(c) Iron Law #2 PhysTime & Attention Activity")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.2)

    fig.suptitle("M5.3 Learned Physical-Time Bias & Operator Audit: PhysTime Modules Are Active (||pos||/||tok||≈0.35, |B|≈4) Yet Global Entropy Remains 0.85–0.88", fontsize=10.1, fontweight="bold")
    out_p = FIG_DIR / "fig2_m53_learned_phystime_bias_and_activity.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def main() -> None:
    s = json.loads((RES_DIR / "m53_pilot_summary.json").read_text(encoding="utf-8"))
    for p in (make_fig1_dev_and_time_ood(s), make_fig2_learned_bias_and_activity(s)):
        print(f"[m53-fig] Saved {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
