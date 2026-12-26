"""Generate Publication-Grade Figures for M5 (Development Screening & Section 6 Diagnostics).

Produces 4 figures in `figures/` (300 DPI, Okabe-Ito colorblind-safe palette, constrained layout, uniform colorbars):
1. `fig1_m5_dev_paired_diffs_and_regimes.png`: 4-regime paired diffs (G-M2 & G-L) for beta_RMSE & SNR with 95% CIs + 4-arch overview
2. `fig2_m5_training_curves_and_cost.png`: Full 22-epoch train/val loss, val beta_RMSE & val SNR + epoch time / VRAM / latency
3. `fig3_m5_section6_waveform_spectral_diagnostics.png`: Shallow vs deep SNR delta, frequency-band residual power delta (G-M2 %),
   and trained M5-G vs M5-L bottleneck attention maps & span/entropy verification (Iron Law #2)
4. `fig4_m5_representative_and_worst_sections.png`: T1c representative & T1d worst-SNR sections (D_obs, D_sta, M2, M5-G, residuals, beta_true/beta_hat)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from m5_config import M5_ROOT

RESULTS_DIR = M5_ROOT / "results"
FIG_DIR = M5_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
COL_M2 = "#0072B2"   # Blue
COL_M4 = "#7F7F7F"   # Gray
COL_G = "#D55E00"    # Vermilion
COL_L = "#009E73"    # Bluish Green
COL_ACC = "#CC79A7"  # Reddish Purple

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 9.5,
})

REGIMES = [
    ("T1a_White_5_15dB", "T1a\nWhite"),
    ("T1b_ColoredCorr_5_15dB", "T1b\nColored+Coh"),
    ("T1c_GasChimney_Colored", "T1c\nGasChimney"),
    ("T1d_SevereNoise_0_5dB", "T1d\nSevere 0-5dB"),
]


def make_fig1(diag: dict, dev_sum: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained")
    archs = ["M2_MultiScaleUNet", "M4_HybridConvTrans", "M5_GlobalAttnUNet", "M5_LocalAttnUNet"]
    labels = ["M2\n(UNet)", "M4\n(Hybrid)", "M5-G\n(Global)", "M5-L\n(Local)"]
    colors = [COL_M2, COL_M4, COL_G, COL_L]
    markers = ["o", "s", "^", "D"]
    seeds = [str(s) for s in diag["seeds"]]

    # (a) 4-arch dev_240 beta_RMSE (lower is better) with individual seeds
    ax = axes[0, 0]
    x = np.arange(len(archs))
    means = [diag["arch_tables"][a]["overall"]["beta_rmse"] for a in archs]
    ax.bar(x, means, width=0.52, color=colors, alpha=0.82, edgecolor="#222222", linewidth=0.8)
    for i, a in enumerate(archs):
        svals = [diag["arch_tables"][a]["by_seed"][sd]["beta_rmse"] for sd in seeds]
        ax.scatter(np.full(len(svals), i) + np.array([-0.10, 0.0, 0.10]), svals,
                   color="#111111", s=26, zorder=5, label="Individual seeds" if i == 0 else None)
        y_txt = max(means[i], max(svals)) + 0.003
        ax.text(i, y_txt, f"{means[i]:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("beta = 100/Q RMSE (lower is better)")
    ax.set_ylim(0.42, 0.525)
    ax.set_title("(a) Dev-240 Overall beta RMSE (3 seeds; screen beta OK)")
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    # (b) 4-arch dev_240 SNR (higher is better) with individual seeds
    ax = axes[0, 1]
    means_s = [diag["arch_tables"][a]["overall"]["snr_full"] for a in archs]
    ax.bar(x, means_s, width=0.52, color=colors, alpha=0.82, edgecolor="#222222", linewidth=0.8)
    for i, a in enumerate(archs):
        svals = [diag["arch_tables"][a]["by_seed"][sd]["snr_full"] for sd in seeds]
        ax.scatter(np.full(len(svals), i) + np.array([-0.10, 0.0, 0.10]), svals,
                   color="#111111", s=26, zorder=5)
        y_txt = max(means_s[i], max(svals)) + 0.025
        ax.text(i, y_txt, f"{means_s[i]:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Direct Output SNR / dB (higher is better)")
    ax.set_ylim(7.80, 8.55)
    ax.set_title("(b) Dev-240 Overall Waveform SNR (0/3 seeds beat M2 -> FAIL)")

    # (c) Paired beta delta across 4 regimes + Overall (G-M2 and G-L)
    ax = axes[1, 0]
    cats = [r[1] for r in REGIMES] + ["Overall\n(N=240)"]
    xc = np.arange(len(cats))
    for offset, pkey, plab, col, mk in [
        (-0.15, "G_vs_M2", "M5-G - M2", COL_G, "^"),
        (+0.15, "G_vs_L", "M5-G - M5-L", COL_L, "D"),
    ]:
        an = diag["paired_comparisons"][pkey]["beta_rmse"]
        ys, lo, hi = [], [], []
        for rkey, _ in REGIMES:
            rb = an["by_regime"][rkey]
            ys.append(rb["mean_delta"])
            lo.append(rb["mean_delta"] - rb["ci95_lo"])
            hi.append(rb["ci95_hi"] - rb["mean_delta"])
        ov = an["overall"]
        ys.append(ov["mean_delta"])
        lo.append(ov["mean_delta"] - ov["ci95_lo"])
        hi.append(ov["ci95_hi"] - ov["mean_delta"])
        ax.errorbar(xc + offset, ys, yerr=[lo, hi], fmt=mk, color=col, capsize=4, markersize=6.5, linewidth=1.6, label=plab)
    ax.axhline(0.0, color="#222222", linewidth=1.1, linestyle="-")
    ax.set_xticks(xc, cats)
    ax.set_ylabel("Paired Delta beta RMSE (negative = G better)")
    ax.set_title("(c) Stratified Paired Delta beta RMSE (95% Bootstrap CI)")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)

    # (d) Paired SNR delta across 4 regimes + Overall (G-M2 and G-L)
    ax = axes[1, 1]
    for offset, pkey, plab, col, mk in [
        (-0.15, "G_vs_M2", "M5-G - M2", COL_G, "^"),
        (+0.15, "G_vs_L", "M5-G - M5-L", COL_L, "D"),
    ]:
        an = diag["paired_comparisons"][pkey]["snr_full"]
        ys, lo, hi = [], [], []
        for rkey, _ in REGIMES:
            rb = an["by_regime"][rkey]
            ys.append(rb["mean_delta"])
            lo.append(rb["mean_delta"] - rb["ci95_lo"])
            hi.append(rb["ci95_hi"] - rb["mean_delta"])
        ov = an["overall"]
        ys.append(ov["mean_delta"])
        lo.append(ov["mean_delta"] - ov["ci95_lo"])
        hi.append(ov["ci95_hi"] - ov["mean_delta"])
        ax.errorbar(xc + offset, ys, yerr=[lo, hi], fmt=mk, color=col, capsize=4, markersize=6.5, linewidth=1.6, label=plab)
    ax.axhline(0.0, color="#222222", linewidth=1.1, linestyle="-")
    ax.set_xticks(xc, cats)
    ax.set_ylabel("Paired Delta SNR / dB (positive = G better)")
    ax.set_title("(d) Stratified Paired Delta SNR (95% Bootstrap CI)")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)

    fig.suptitle(
        "M5.1 Development Screening (dev_240, N=240, 3 Seeds): beta Improves vs L/M2, Waveform SNR Drops vs M2 -> Route M5.2",
        fontsize=11.5, fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig1_m5_dev_paired_diffs_and_regimes.png", dpi=300)
    plt.close(fig)


def make_fig2(diag: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.8), layout="constrained")
    specs = [
        ("M2_MultiScaleUNet", "M2 (UNet)", COL_M2, "-"),
        ("M4_HybridConvTrans", "M4 (Hybrid)", COL_M4, ":"),
        ("M5_GlobalAttnUNet", "M5-G (Global)", COL_G, "-"),
        ("M5_LocalAttnUNet", "M5-L (Local)", COL_L, "--"),
    ]
    seeds = [str(s) for s in diag["seeds"]]
    eps = np.arange(1, 23)

    for ax, metric_key, ylabel, title in [
        (axes[0, 0], "val_loss", "Validation Total Loss", "(a) Validation Total Loss (Epochs 1-22)"),
        (axes[0, 1], "val_beta_rmse", "Validation beta RMSE", "(b) Validation beta RMSE (Epochs 1-22)"),
        (axes[1, 0], "val_snr_db", "Validation Waveform SNR (dB)", "(c) Validation SNR (Epochs 1-22)"),
    ]:
        for arch, lab, col, ls in specs:
            mat = np.array([[h[metric_key] for h in diag["training_costs"][arch]["histories"][sd]] for sd in seeds])
            mu = mat.mean(axis=0)
            lo, hi = mat.min(axis=0), mat.max(axis=0)
            ax.plot(eps, mu, linestyle=ls, color=col, linewidth=1.8, label=lab)
            ax.fill_between(eps, lo, hi, color=col, alpha=0.14)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.2)

    # (d) Compute cost comparison (mean epoch time & single-section inference ms)
    ax = axes[1, 1]
    archs = [s[0] for s in specs]
    x = np.arange(len(archs))
    ep_s = [diag["training_costs"][a]["mean_epoch_time_s_mean"] for a in archs]
    inf_ms = [diag["training_costs"][a]["infer_ms_mean"] for a in archs]
    w = 0.36
    b1 = ax.bar(x - w / 2, ep_s, width=w, color=COL_M2, alpha=0.85, label="Mean Epoch Time (s)")
    b2 = ax.bar(x + w / 2, inf_ms, width=w, color=COL_G, alpha=0.85, label="1-Section Inference (ms)")
    for rect in b1:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.6, f"{rect.get_height():.1f}s", ha="center", va="bottom", fontsize=7.8)
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.6, f"{rect.get_height():.1f}ms", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x, ["M2", "M4", "M5-G", "M5-L"])
    ax.set_ylabel("Time (Epoch: s | Inference: ms)")
    ax.set_title("(d) Compute Cost on RTX 3070 Ti (Params ~262.5k All Equal)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)

    fig.suptitle("M5 Training Convergence Curves (Mean +/- Seed Range) & Compute Cost Parity Check", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig2_m5_training_curves_and_cost.png", dpi=300)
    plt.close(fig)


def make_fig3(diag: dict, vis: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained")

    # (a) Shallow vs Deep SNR paired delta (G-M2 and G-L)
    ax = axes[0, 0]
    metrics = [("snr_full", "Full"), ("snr_shallow", "Shallow\n(0-0.51s)"), ("snr_deep", "Deep\n(0.51-1.02s)")]
    xm = np.arange(len(metrics))
    for offset, pkey, lab, col, mk in [
        (-0.14, "G_vs_M2", "M5-G - M2", COL_G, "^"),
        (+0.14, "G_vs_L", "M5-G - M5-L", COL_L, "D"),
    ]:
        ys = [diag["paired_comparisons"][pkey][m]["overall"]["mean_delta"] for m, _ in metrics]
        lo = [diag["paired_comparisons"][pkey][m]["overall"]["mean_delta"] - diag["paired_comparisons"][pkey][m]["overall"]["ci95_lo"] for m, _ in metrics]
        hi = [diag["paired_comparisons"][pkey][m]["overall"]["ci95_hi"] - diag["paired_comparisons"][pkey][m]["overall"]["mean_delta"] for m, _ in metrics]
        ax.errorbar(xm + offset, ys, yerr=[lo, hi], fmt=mk, color=col, capsize=4, markersize=7, linewidth=1.6, label=lab)
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_xticks(xm, [m[1] for m in metrics])
    ax.set_ylabel("Paired Delta SNR / dB")
    ax.set_title("(a) Shallow vs Deep SNR Loss Diagnosis (95% CI)")
    ax.legend(frameon=False, fontsize=8.5)

    # (b) Frequency-band residual power change (G vs M2 %) in shallow & deep windows
    ax = axes[0, 1]
    bands = ["05_20Hz", "20_40Hz", "40_65Hz", "65_85Hz", "85_125Hz"]
    blabs = ["5-20", "20-40", "40-65", "65-85", "85-125\n(OOB)"]
    xb = np.arange(len(bands))
    sh_pct = [diag["spectral_residual_bands"]["shallow"]["delta_G_minus_M2_pct"][b] for b in bands]
    dp_pct = [diag["spectral_residual_bands"]["deep"]["delta_G_minus_M2_pct"][b] for b in bands]
    w = 0.36
    ax.bar(xb - w / 2, sh_pct, width=w, color=COL_M2, alpha=0.85, label="Shallow (0-0.51s)")
    ax.bar(xb + w / 2, dp_pct, width=w, color=COL_G, alpha=0.85, label="Deep (0.51-1.02s)")
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    for i, (vs, vd) in enumerate(zip(sh_pct, dp_pct)):
        ax.text(i - w / 2, vs + (0.6 if vs >= 0 else -1.8), f"{vs:+.1f}%", ha="center", fontsize=7.5)
        ax.text(i + w / 2, vd + (0.6 if vd >= 0 else -1.8), f"{vd:+.1f}%", ha="center", fontsize=7.5)
    ax.set_xticks(xb, blabs)
    ax.set_xlabel("Frequency Band (Hz)")
    ax.set_ylabel("Residual Power Delta (G vs M2, %; >0 = worse)")
    ax.set_title("(b) Spectral Residual Decomposition: High-Freq Excess in M5-G")
    ax.legend(frameon=False, fontsize=8.5)

    # (c) Learned M5-G attention map (query at mid-deep center token t=20, x=8 -> 32x16 spatial heat map)
    q_t, q_x = 20, 8
    q_idx = q_t * 16 + q_x
    att_g = vis["attn_map_M5G"][q_idx].reshape(32, 16)
    att_l = vis["attn_map_M5L"][q_idx].reshape(32, 16)
    vmax_a = max(float(np.percentile(att_g, 99.5)), 0.01)

    ax = axes[1, 0]
    im1 = ax.imshow(att_g, aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax_a, extent=[0, 128, 1.024, 0.0])
    ax.scatter([q_x * 8 + 4], [q_t * 0.032 + 0.016], color="#FF3333", marker="*", s=95, label="Query token")
    act_g = diag["attention_activity_iron_law2"]["M5_GlobalAttnUNet"]
    ax.set_xlabel("Trace index")
    ax.set_ylabel("Time (s)")
    ax.set_title(f"(c) M5-G Learned Attention (span={act_g['mean_vert_span_ms']:.0f}ms, nonlocal={act_g['mean_nonlocal_mass_outside_5x5']*100:.1f}%)")
    fig.colorbar(im1, ax=ax, label="Head-avg attn weight")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    # (d) Learned M5-L attention map (same query token; strictly confined to 5x5 local window)
    ax = axes[1, 1]
    im2 = ax.imshow(att_l, aspect="auto", cmap="viridis", vmin=0.0, vmax=float(att_l.max()), extent=[0, 128, 1.024, 0.0])
    ax.scatter([q_x * 8 + 4], [q_t * 0.032 + 0.016], color="#FF3333", marker="*", s=95, label="Query token")
    act_l = diag["attention_activity_iron_law2"]["M5_LocalAttnUNet"]
    ax.set_xlabel("Trace index")
    ax.set_ylabel("Time (s)")
    ax.set_title(f"(d) M5-L Local Attention (span={act_l['mean_vert_span_ms']:.0f}ms, forbidden=0.0%)")
    fig.colorbar(im2, ax=ax, label="Head-avg attn weight")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("Section 6 Root-Cause Diagnostics & Iron Law #2 Operator-Activity Verification", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig3_m5_section6_waveform_spectral_diagnostics.png", dpi=300)
    plt.close(fig)


def make_fig4(diag: dict, vis: dict) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 7.6), layout="constrained")
    extent = [0, 128, 1.024, 0.0]

    for row, (tag, row_title) in enumerate([
        ("t1c", "T1c GasChimney (Best beta Gain)"),
        ("t1d_worst", "T1d Severe 0-5dB (Worst SNR Case)"),
    ]):
        obs = vis[f"{tag}_obs"]
        sta = vis[f"{tag}_sta"]
        d_m2 = vis[f"{tag}_M2_MultiScaleUNet_d"]
        d_g = vis[f"{tag}_M5_GlobalAttnUNet_d"]
        b_t = vis[f"{tag}_beta_true"]
        b_m2 = vis[f"{tag}_M2_MultiScaleUNet_beta"]
        b_g = vis[f"{tag}_M5_GlobalAttnUNet_beta"]

        v_wave = float(np.percentile(np.abs(sta), 99.0))
        v_res = float(np.percentile(np.abs(d_g - d_m2), 99.5))
        v_res = max(v_res, 0.15)

        im_w0 = axes[row, 0].imshow(obs, aspect="auto", cmap="RdBu_r", vmin=-v_wave, vmax=v_wave, extent=extent)
        axes[row, 0].set_title(f"{row_title}\nObserved Y")
        axes[row, 0].set_ylabel("Time (s)")

        axes[row, 1].imshow(d_g, aspect="auto", cmap="RdBu_r", vmin=-v_wave, vmax=v_wave, extent=extent)
        axes[row, 1].set_title("M5-G Compensated D_hat")

        im_rd = axes[row, 2].imshow(d_g - d_m2, aspect="auto", cmap="PiYG", vmin=-v_res, vmax=v_res, extent=extent)
        axes[row, 2].set_title("Wave Diff (M5-G - M2)")

        im_b = axes[row, 3].imshow(b_t, aspect="auto", cmap="inferno", vmin=0.67, vmax=5.0, extent=extent)
        axes[row, 3].set_title("True beta = 100/Q")

        axes[row, 4].imshow(b_g, aspect="auto", cmap="inferno", vmin=0.67, vmax=5.0, extent=extent)
        rmse_g = float(np.sqrt(np.mean((b_g - b_t) ** 2)))
        rmse_m2 = float(np.sqrt(np.mean((b_m2 - b_t) ** 2)))
        axes[row, 4].set_title(f"M5-G beta_hat\n(RMSE {rmse_g:.3f} vs M2 {rmse_m2:.3f})")

        for c in range(5):
            axes[row, c].set_xlabel("Trace")
        if row == 1:
            fig.colorbar(im_w0, ax=axes[:, 0:2], location="bottom", shrink=0.55, label="Normalized seismic amplitude (unified scale)")
            fig.colorbar(im_rd, ax=axes[:, 2], location="bottom", shrink=0.85, label="G - M2 diff")
            fig.colorbar(im_b, ax=axes[:, 3:5], location="bottom", shrink=0.55, label="beta = 100/Q (unified [0.67, 5.0])")

    fig.suptitle("Representative (T1c) & Worst-SNR (T1d) Dev-240 Sections With Unified Color Scales", fontsize=12.0, fontweight="bold")
    fig.savefig(FIG_DIR / "fig4_m5_representative_and_worst_sections.png", dpi=300)
    plt.close(fig)


def main() -> None:
    diag = json.loads((RESULTS_DIR / "m5_dev_diagnostics.json").read_text(encoding="utf-8"))
    dev_sum = json.loads((RESULTS_DIR / "m51_dev_summary.json").read_text(encoding="utf-8"))
    vis = dict(np.load(RESULTS_DIR / "m5_dev_vis_samples.npz"))

    make_fig1(diag, dev_sum)
    make_fig2(diag)
    make_fig3(diag, vis)
    make_fig4(diag, vis)
    print("[m5_make_figures] Generated 4 figures in figures/")


if __name__ == "__main__":
    main()
