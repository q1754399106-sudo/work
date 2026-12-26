"""Generate 4 publication-grade 300-DPI figures for M5.2 (Dev + Confirm_480) using Okabe-Ito palette."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

M52_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = M52_ROOT / "results"
FIG_DIR = M52_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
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
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_fig1_dev_8arch_and_stepwise(dev_sum: dict, dev_diag: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), layout="constrained")

    # Panel A: 8-architecture trade-off scatter on dev_240 (beta_rmse vs snr_full)
    ax = axes[0]
    arch_styles = {
        "M2_MultiScaleUNet": ("M2 (Baseline)", OI["black"], "s", 78),
        "M4_HybridConvTrans": ("M4 (Old Hybrid)", OI["grey"], "X", 70),
        "M5_GlobalAttnUNet": ("M5.1-G (Drop conv2)", OI["orange"], "^", 76),
        "M5_LocalAttnUNet": ("M5.1-L (Local)", OI["sky"], "v", 70),
        "M52_SharedParallel_G": ("M5.2-SharedPar-G", OI["purple"], "D", 72),
        "M52_QOnly_G": ("M5.2-QOnly-G", OI["blue"], "o", 86),
        "M52_QOnly_L": ("M5.2-QOnly-L", OI["sky"], "o", 68),
        "M52_ZeroGate_G": ("M5.2-ZeroGate-G*", OI["green"], "*", 150),
    }
    offsets = {
        "M2_MultiScaleUNet": (5, -13),
        "M4_HybridConvTrans": (-40, 8),
        "M5_GlobalAttnUNet": (5, -11),
        "M5_LocalAttnUNet": (-36, -13),
        "M52_SharedParallel_G": (-52, -14),
        "M52_QOnly_G": (6, 4),
        "M52_QOnly_L": (6, 6),
        "M52_ZeroGate_G": (-40, 10),
    }
    m2_o = dev_diag["arch_summary_8_models"]["M2_MultiScaleUNet"]["overall"]
    ax.axvline(m2_o["beta_rmse"], color=OI["black"], ls=":", lw=1.0, alpha=0.6)
    ax.axhline(m2_o["snr_full"], color=OI["black"], ls=":", lw=1.0, alpha=0.6)
    ax.axvspan(0.455, m2_o["beta_rmse"], ymin=0.48, ymax=1.0, color=OI["green"], alpha=0.05)

    for arch, (lbl, col, mk, sz) in arch_styles.items():
        o = dev_diag["arch_summary_8_models"][arch]["overall"]
        sd = dev_diag["arch_summary_8_models"][arch]["seed_sd"]
        ax.errorbar(
            o["beta_rmse"], o["snr_full"],
            xerr=sd["beta_rmse"], yerr=sd["snr_full"],
            fmt="none", ecolor=col, elinewidth=0.9, alpha=0.45, zorder=2,
        )
        edge = "black" if arch == "M52_ZeroGate_G" else "white"
        ax.scatter(o["beta_rmse"], o["snr_full"], c=col, marker=mk, s=sz, edgecolors=edge, linewidths=0.8, zorder=4)
        dx, dy = offsets[arch]
        ax.annotate(lbl, (o["beta_rmse"], o["snr_full"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, color=col, fontweight=("bold" if "ZeroGate" in arch or "QOnly-G" in lbl else "normal"))

    ax.set_xlim(0.458, 0.496)
    ax.set_ylim(8.15, 8.47)
    ax.set_xlabel("Attenuation β RMSE ↓ (lower better)")
    ax.set_ylabel("Direct Waveform SNR (dB) ↑ (higher better)")
    ax.set_title("(a) Dev-240: 8-Architecture Trade-off (±1 Seed SD)")
    ax.text(0.4595, 8.452, "Better-than-M2 quadrant\n(lower β, higher SNR)", fontsize=7.2, color=OI["green"], va="top")

    # Panels B & C: Stepwise marginal attribution on dev_240 (paired Δβ and ΔSNR with 95% CI)
    pairs = [
        ("M5.2-SharedPar-G\n− M5.1-G\n(Keep conv2)", dev_sum["stepwise_attribution_pairs"]["M52_SharedParallel_G_vs_M5_GlobalAttnUNet"], OI["purple"]),
        ("M5.2-QOnly-G\n− SharedPar-G\n(Q Isolation)", dev_sum["stepwise_attribution_pairs"]["M52_QOnly_G_vs_M52_SharedParallel_G"], OI["blue"]),
        ("M5.2-ZeroGate-G\n− SharedPar-G\n(ZeroGate)", dev_sum["stepwise_attribution_pairs"]["M52_ZeroGate_G_vs_M52_SharedParallel_G"], OI["green"]),
        ("M5.2-QOnly-G\n− QOnly-L\n(Global Scope)", dev_sum["stepwise_attribution_pairs"]["M52_QOnly_G_vs_M52_QOnly_L"], OI["vermilion"]),
        ("M5.2-ZeroGate-G\n− M2\n(Dev Winner*)", {
            "beta_rmse": dev_sum["screening_by_candidate"]["M52_ZeroGate_G"]["vs_M2_beta"],
            "snr_full": dev_sum["screening_by_candidate"]["M52_ZeroGate_G"]["vs_M2_snr"],
        }, OI["black"]),
    ]
    y_pos = np.arange(len(pairs))
    labels = [p[0] for p in pairs]

    # Panel B: Δbeta_rmse
    ax = axes[1]
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")
    for idx, (_, rec, col) in enumerate(pairs):
        o = rec["beta_rmse"]["overall"]
        ax.errorbar(
            o["mean_delta"], idx,
            xerr=[[o["mean_delta"] - o["ci95_lo"]], [o["ci95_hi"] - o["mean_delta"]]],
            fmt="o", color=col, capsize=3.5, markersize=6, lw=1.6, zorder=4,
        )
        pstr = f"p={o['p_wilcoxon']:.3g}"
        ax.text(o["ci95_hi"] + 0.0012, idx, f"{o['mean_delta']:+.4f} ({pstr})", va="center", ha="left", fontsize=7.3, color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(-0.024, 0.025)
    ax.set_xlabel("Paired Δβ RMSE (negative = improved)")
    ax.set_title("(b) Dev-240 Stepwise Δβ (95% Stratified CI)")

    # Panel C: Δsnr_full
    ax = axes[2]
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")
    for idx, (_, rec, col) in enumerate(pairs):
        o = rec["snr_full"]["overall"]
        ax.errorbar(
            o["mean_delta"], idx,
            xerr=[[o["mean_delta"] - o["ci95_lo"]], [o["ci95_hi"] - o["mean_delta"]]],
            fmt="s", color=col, capsize=3.5, markersize=6, lw=1.6, zorder=4,
        )
        pstr = f"p={o['p_wilcoxon']:.3g}"
        ax.text(o["ci95_hi"] + 0.008, idx, f"{o['mean_delta']:+.3f} dB ({pstr})", va="center", ha="left", fontsize=7.3, color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(-0.105, 0.245)
    ax.set_xlabel("Paired ΔSNR (dB, positive = improved)")
    ax.set_title("(c) Dev-240 Stepwise ΔSNR (95% Stratified CI)")

    fig.suptitle("M5.2 Development Screening (dev_240, N=240, 3 Seeds): Stepwise Decoupling & Winner Selection (*ZeroGate-G Passed)", fontsize=10.8, fontweight="bold")
    out_p = FIG_DIR / "fig1_m52_dev_8arch_and_stepwise.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def make_fig2_confirm480_verdicts_and_regimes(conf_sum: dict) -> Path:
    adj = conf_sum["adjudication"]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), layout="constrained")

    comps = [
        ("ZeroGate-G − M2\n(C1 Primary: FAIL)", adj["G_vs_M2"], OI["blue"]),
        ("ZeroGate-G − ZeroGate-L\n(C2 Scope: FAIL, L beats G!)", adj["G_vs_L"], OI["vermilion"]),
        ("ZeroGate-L − M2\n(Local Control vs M2)", adj["L_vs_M2"], OI["green"]),
    ]
    x = np.arange(len(comps))

    # Top-left: Overall Δbeta_rmse with 5 individual seed dots
    ax = axes[0, 0]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    for i, (lbl, rec, col) in enumerate(comps):
        o = rec["beta_rmse"]["overall"]
        ax.bar(i, o["mean_delta"], width=0.48, color=col, alpha=0.28, edgecolor=col, lw=1.3, zorder=2)
        ax.errorbar(i, o["mean_delta"], yerr=[[o["mean_delta"] - o["ci95_lo"]], [o["ci95_hi"] - o["mean_delta"]]],
                    fmt="none", ecolor=col, capsize=4.5, lw=1.8, zorder=4)
        s_deltas = [ps["mean_delta"] for ps in rec["beta_rmse"]["per_seed"]]
        jit = np.linspace(-0.14, 0.14, len(s_deltas))
        ax.scatter(np.full(len(s_deltas), i) + jit, s_deltas, color=col, edgecolors="white", s=34, zorder=5)
        y_txt = max(max(s_deltas), o["ci95_hi"], 0.0) + 0.0020 if o["mean_delta"] >= 0 else min(min(s_deltas), o["ci95_lo"], 0.0) - 0.0026
        va = "bottom" if o["mean_delta"] >= 0 else "top"
        ax.text(i, y_txt, f"{o['mean_delta']:+.4f}\np={o['p_wilcoxon']:.3g} ({rec['beta_rmse']['n_seeds_improved']}/5)",
                ha="center", va=va, fontsize=7.8, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in comps], fontsize=8.0)
    ax.set_ylim(-0.025, 0.027)
    ax.set_ylabel("Paired Δβ RMSE (negative = improved)")
    ax.set_title("(a) Confirm-480 Overall Δβ RMSE (5 New Seeds + 95% CI)")

    # Top-right: Overall Δsnr_full with 5 individual seed dots
    ax = axes[0, 1]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    for i, (lbl, rec, col) in enumerate(comps):
        o = rec["snr_full"]["overall"]
        ax.bar(i, o["mean_delta"], width=0.48, color=col, alpha=0.28, edgecolor=col, lw=1.3, zorder=2)
        ax.errorbar(i, o["mean_delta"], yerr=[[o["mean_delta"] - o["ci95_lo"]], [o["ci95_hi"] - o["mean_delta"]]],
                    fmt="none", ecolor=col, capsize=4.5, lw=1.8, zorder=4)
        s_deltas = [ps["mean_delta"] for ps in rec["snr_full"]["per_seed"]]
        jit = np.linspace(-0.14, 0.14, len(s_deltas))
        ax.scatter(np.full(len(s_deltas), i) + jit, s_deltas, color=col, edgecolors="white", s=34, zorder=5)
        y_txt = max(max(s_deltas), o["ci95_hi"], 0.0) + 0.012
        ax.text(i, y_txt, f"{o['mean_delta']:+.4f} dB\np={o['p_wilcoxon']:.3g} ({rec['snr_full']['n_seeds_improved']}/5)",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in comps], fontsize=8.0)
    ax.set_ylim(-0.13, 0.215)
    ax.set_ylabel("Paired ΔSNR (dB, positive = improved)")
    ax.set_title("(b) Confirm-480 Overall ΔSNR (5 New Seeds + 95% CI)")

    # Bottom-left & Bottom-right: Per-regime breakdown across 4 regimes (N=120 each)
    regs = [
        ("T1a_White_5_15dB", "T1a\nWhite 5-15dB"),
        ("T1b_ColoredCorr_5_15dB", "T1b\nColored+Corr"),
        ("T1c_GasChimney_Colored", "T1c\nGas Chimney"),
        ("T1d_SevereNoise_0_5dB", "T1d\nSevere 0-5dB"),
    ]
    rx = np.arange(len(regs))
    w = 0.25
    series = [
        ("ZeroGate-G − M2", adj["G_vs_M2"], OI["blue"], ""),
        ("ZeroGate-G − ZeroGate-L", adj["G_vs_L"], OI["vermilion"], "//"),
        ("ZeroGate-L − M2", adj["L_vs_M2"], OI["green"], ".."),
    ]

    for col_idx, (metric, ylabel, title, ylim) in enumerate([
        ("beta_rmse", "Regime Paired Δβ RMSE (neg = better)", "(c) Confirm-480 Four Regimes: Δβ RMSE (N=120/regime)", (-0.026, 0.026)),
        ("snr_full", "Regime Paired ΔSNR (dB, pos = better)", "(d) Confirm-480 Four Regimes: ΔSNR (N=120/regime)", (-0.11, 0.225)),
    ]):
        ax = axes[1, col_idx]
        ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
        for s_i, (slbl, srec, scol, hatch) in enumerate(series):
            means = [srec[metric]["by_regime"][rk]["mean_delta"] for rk, _ in regs]
            los = [m - srec[metric]["by_regime"][rk]["ci95_lo"] for m, (rk, _) in zip(means, regs)]
            his = [srec[metric]["by_regime"][rk]["ci95_hi"] - m for m, (rk, _) in zip(means, regs)]
            pos = rx + (s_i - 1) * w
            ax.bar(pos, means, width=w, color=scol, alpha=0.65, edgecolor="black", lw=0.6, hatch=hatch, label=slbl, zorder=3)
            ax.errorbar(pos, means, yerr=[los, his], fmt="none", ecolor="black", capsize=2.8, lw=1.0, zorder=4)
        ax.set_xticks(rx)
        ax.set_xticklabels([rl for _, rl in regs], fontsize=8.0)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper right" if col_idx == 1 else "lower left", frameon=True, framealpha=0.9)

    fig.suptitle("M5.2 Locked Independent Confirmation (confirm_480, N=480, 5 New Seeds): C1/C2/C3 FAIL — Local ZeroGate-L Beats Global on Q", fontsize=10.8, fontweight="bold")
    out_p = FIG_DIR / "fig2_m52_confirm480_verdicts_and_regimes.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def make_fig3_spectral_gate_and_cost(conf_sum: dict, conf_diag: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0), layout="constrained")

    # (a) Deep & Shallow 5-band spectral residual error % change vs M2 (confirm_480)
    ax = axes[0, 0]
    bands = ["5_20Hz", "20_40Hz", "40_65Hz", "65_85Hz", "85_125Hz_OOB"]
    blabels = ["5–20 Hz", "20–40 Hz", "40–65 Hz", "65–85 Hz", "85–125 Hz\n(OOB)"]
    bx = np.arange(len(bands))
    w = 0.20
    rel = conf_diag["band_error_rel_pct_vs_M2"]
    bars_spec = [
        ("ZeroGate-G (Deep)", [rel["M52_ZeroGate_G"]["deep"][b] for b in bands], OI["blue"], ""),
        ("ZeroGate-G (Shallow)", [rel["M52_ZeroGate_G"]["shallow"][b] for b in bands], OI["sky"], "//"),
        ("ZeroGate-L (Deep)", [rel["M52_ZeroGate_L"]["deep"][b] for b in bands], OI["green"], ""),
        ("ZeroGate-L (Shallow)", [rel["M52_ZeroGate_L"]["shallow"][b] for b in bands], OI["orange"], "//"),
    ]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    for idx, (lbl, vals, col, h) in enumerate(bars_spec):
        ax.bar(bx + (idx - 1.5) * w, vals, width=w, color=col, alpha=0.80, edgecolor="black", lw=0.5, hatch=h, label=lbl, zorder=3)
    ax.set_xticks(bx)
    ax.set_xticklabels(blabels)
    ax.set_ylabel("Residual Error Power Change vs M2 (%)")
    ax.set_title("(a) Confirm-480 Frequency-Band Residual Error vs M2 (neg = better)")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.9)

    # (b) Learned 48-channel |tanh(wave_gate)| distribution: ZeroGate-G vs ZeroGate-L (5 confirm seeds)
    ax = axes[0, 1]
    g_vals_all, l_vals_all = [], []
    g_seed_means, l_seed_means = [], []
    for ts in conf_sum["train_summaries"]:
        wg = ts.get("best_wave_gate_stats")
        if wg is None:
            continue
        abs_ch = [abs(v) for v in wg["tanh_per_channel"]]
        if ts["arch_name"] == "M52_ZeroGate_G":
            g_vals_all.extend(abs_ch)
            g_seed_means.append(wg["tanh_abs_mean"])
        elif ts["arch_name"] == "M52_ZeroGate_L":
            l_vals_all.extend(abs_ch)
            l_seed_means.append(wg["tanh_abs_mean"])

    bins = np.linspace(0.0, 0.40, 21)
    ax.hist(g_vals_all, bins=bins, alpha=0.55, color=OI["blue"], edgecolor="black", lw=0.5,
            label=f"ZeroGate-G (5×48 ch, mean={np.mean(g_seed_means):.3f})")
    ax.hist(l_vals_all, bins=bins, alpha=0.55, color=OI["green"], edgecolor="black", lw=0.5,
            label=f"ZeroGate-L (5×48 ch, mean={np.mean(l_seed_means):.3f})")
    ax.axvline(float(np.mean(g_seed_means)), color=OI["blue"], ls="--", lw=1.8)
    ax.axvline(float(np.mean(l_seed_means)), color=OI["green"], ls="--", lw=1.8)
    ax.set_xlabel("Learned Channel Gate Magnitude |tanh(α_c)| into Waveform Decoder")
    ax.set_ylabel("Channel Count (across 5 Confirm Seeds)")
    ax.set_title("(b) Learned WaveGate Opening: Global Opens 2.16× Wider than Local")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # (c) Operator Activity Audit (Entropy, Span, Non-local Mass, ||delta_b||/||b||)
    ax = axes[1, 0]
    aa_g = conf_diag["attention_activity"]["M52_ZeroGate_G"]
    aa_l = conf_diag["attention_activity"]["M52_ZeroGate_L"]
    metrics_a = [
        ("Norm.\nEntropy", aa_g["normalized_entropy"], aa_l["normalized_entropy"]),
        ("Non-local\nMass (>5×5)", aa_g["mean_nonlocal_mass_outside_5x5"], aa_l["mean_nonlocal_mass_outside_5x5"]),
        ("Vert. Span\n(/500 ms)", aa_g["mean_vertical_span_ms"] / 500.0, aa_l["mean_vertical_span_ms"] / 500.0),
        ("||Δb|| / ||b||\n(Bypass Mag)", aa_g["delta_b_over_b_norm"], aa_l["delta_b_over_b_norm"]),
        ("WaveGate\n|tanh(α)|×5", float(np.mean(g_seed_means)) * 5.0, float(np.mean(l_seed_means)) * 5.0),
    ]
    mx = np.arange(len(metrics_a))
    mw = 0.34
    g_bars = [m[1] for m in metrics_a]
    l_bars = [m[2] for m in metrics_a]
    b1 = ax.bar(mx - mw / 2, g_bars, width=mw, color=OI["blue"], alpha=0.80, edgecolor="black", lw=0.6, label="ZeroGate-G")
    b2 = ax.bar(mx + mw / 2, l_bars, width=mw, color=OI["green"], alpha=0.80, edgecolor="black", lw=0.6, hatch="//", label="ZeroGate-L")
    for bars, raw_txt in [
        (b1, [f"{aa_g['normalized_entropy']:.2f}", f"{aa_g['mean_nonlocal_mass_outside_5x5']*100:.1f}%", f"{aa_g['mean_vertical_span_ms']:.0f}ms", f"{aa_g['delta_b_over_b_norm']:.2f}", f"{np.mean(g_seed_means):.3f}"]),
        (b2, [f"{aa_l['normalized_entropy']:.2f}", "0.0%", f"{aa_l['mean_vertical_span_ms']:.0f}ms", f"{aa_l['delta_b_over_b_norm']:.2f}", f"{np.mean(l_seed_means):.3f}"]),
    ]:
        for rect, txt in zip(bars, raw_txt):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.03, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(mx)
    ax.set_xticklabels([m[0] for m in metrics_a], fontsize=7.8)
    ax.set_ylim(0, 1.82)
    ax.set_ylabel("Scaled Activity Value (exact raw values annotated)")
    ax.set_title("(c) Iron Law #2 Operator Activity Audit (24-Stratum Confirm Subset)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # (d) Confirm-stage Compute Cost Comparison (Epoch time & Inference latency)
    ax = axes[1, 1]
    cg = conf_diag["confirm_cost_and_gate"]
    archs_c = ["M2_MultiScaleUNet", "M52_ZeroGate_G", "M52_ZeroGate_L"]
    clbls = ["M2 Baseline\n(262,726 p)", "M5.2-ZeroGate-G\n(262,662 p)", "M5.2-ZeroGate-L\n(262,662 p)"]
    cx = np.arange(len(archs_c))
    ep_s = [cg[a]["mean_epoch_time_s"] for a in archs_c]
    inf_ms = [cg[a]["infer_ms_mean"] for a in archs_c]
    b_ep = ax.bar(cx - 0.18, ep_s, width=0.34, color=OI["sky"], edgecolor="black", lw=0.6, label="Mean Epoch Time (s)")
    b_inf = ax.bar(cx + 0.18, inf_ms, width=0.34, color=OI["orange"], edgecolor="black", lw=0.6, hatch="//", label="Single-Section Inference (ms)")
    for r in b_ep:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.1f} s", ha="center", va="bottom", fontsize=7.8)
    for r in b_inf:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.1f} ms", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(cx)
    ax.set_xticklabels(clbls, fontsize=8.2)
    ax.set_ylim(0, 36.0)
    ax.set_ylabel("Time (s per epoch / ms per section)")
    ax.set_title("(d) Confirm-Stage Compute Cost (RTX 3070 Ti Laptop GPU)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle("M5.2 Confirmation Mechanistic Diagnostics: OOB Noise Suppressed, Global WaveGate Opens 2.16× Wider than Local", fontsize=10.6, fontweight="bold")
    out_p = FIG_DIR / "fig3_m52_confirm480_spectral_gate_and_cost.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def make_fig4_representative_and_worst(conf_diag: dict) -> Path:
    vis = np.load(RES_DIR / "m52_confirm_vis_samples.npz")
    metas = conf_diag["vis_samples_meta"]
    n_rows = len(metas)
    fig, axes = plt.subplots(n_rows, 5, figsize=(14.5, 2.75 * n_rows), layout="constrained")
    if n_rows == 1:
        axes = axes[None, :]

    row_tags = [
        "Best G−M2 SNR (T1a)",
        "Best L−G β Win (T1c)",
        "Worst G−M2 β (T1c)",
        "Worst G−M2 SNR (T1d)",
    ]
    extent = [0, 128, 256 * 0.004, 0.0]

    for r in range(n_rows):
        m = metas[r]
        bt = vis["beta_true"][r]
        bm2 = vis["M2_b"][r]
        bg = vis["ZGG_b"][r]
        bl = vis["ZGL_b"][r]

        vmin = float(min(bt.min(), bm2.min(), bg.min(), bl.min()))
        vmax = float(max(bt.max(), bm2.max(), bg.max(), bl.max()))
        diff_gl = bg - bl
        dlim = max(float(np.percentile(np.abs(diff_gl), 99)), 0.15)

        im0 = axes[r, 0].imshow(bt, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)
        axes[r, 0].set_title(f"{row_tags[r]}\nTrue β ({m['mother_model_id'][-4:]}, {m['family'][:10]})", fontsize=8.0)

        axes[r, 1].imshow(bm2, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)
        axes[r, 1].set_title(f"M2 (β={m['M2_beta']:.3f}, SNR={m['M2_snr']:.2f})", fontsize=8.0)

        axes[r, 2].imshow(bg, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)
        axes[r, 2].set_title(f"ZeroGate-G (β={m['ZGG_beta']:.3f}, SNR={m['ZGG_snr']:.2f})", fontsize=8.0)

        im3 = axes[r, 3].imshow(bl, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)
        axes[r, 3].set_title(f"ZeroGate-L (β={m['ZGL_beta']:.3f}, SNR={m['ZGL_snr']:.2f})", fontsize=8.0)
        fig.colorbar(im3, ax=axes[r, 3], fraction=0.046, pad=0.02, label="β=100/Q")

        im4 = axes[r, 4].imshow(diff_gl, aspect="auto", cmap="RdBu_r", norm=mpl.colors.TwoSlopeNorm(vmin=-dlim, vcenter=0.0, vmax=dlim), extent=extent)
        axes[r, 4].set_title("Diff β (ZeroGate-G − ZeroGate-L)", fontsize=8.0)
        fig.colorbar(im4, ax=axes[r, 4], fraction=0.046, pad=0.02, label="Δβ")

        axes[r, 0].set_ylabel("Time (s)")
        for c in range(5):
            if r == n_rows - 1:
                axes[r, c].set_xlabel("Trace")
            else:
                axes[r, c].set_xticklabels([])
            if c > 0:
                axes[r, c].set_yticklabels([])
            axes[r, c].grid(False)

    fig.suptitle("Confirm-480 Representative & Worst-Case Sections (5-Seed Ensemble Mean Predictions, Shared β Scales per Row)", fontsize=10.6, fontweight="bold")
    out_p = FIG_DIR / "fig4_m52_confirm480_representative_and_worst.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def main() -> None:
    dev_sum = json.loads((RES_DIR / "m52_dev_summary.json").read_text(encoding="utf-8"))
    dev_diag = json.loads((RES_DIR / "m52_dev_diagnostics.json").read_text(encoding="utf-8"))
    conf_sum = json.loads((RES_DIR / "m52_confirm_M52_ZeroGate_G_480_summary.json").read_text(encoding="utf-8"))
    conf_diag = json.loads((RES_DIR / "m52_confirm_diagnostics.json").read_text(encoding="utf-8"))

    p1 = make_fig1_dev_8arch_and_stepwise(dev_sum, dev_diag)
    p2 = make_fig2_confirm480_verdicts_and_regimes(conf_sum)
    p3 = make_fig3_spectral_gate_and_cost(conf_sum, conf_diag)
    p4 = make_fig4_representative_and_worst(conf_diag)
    for p in (p1, p2, p3, p4):
        print(f"[m52-fig] Saved {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
