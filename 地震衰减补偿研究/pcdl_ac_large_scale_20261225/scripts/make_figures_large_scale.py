"""Generate 5 publication-grade, accessible, truthful figures for pcdl_ac_large_scale_20261225."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette + accessible typography
PALETTE = {
    "Uncomp": "#7F7F7F",
    "ACS": "#CC79A7",
    "ACI_1D_Tw_Unsup": "#56B4E9",
    "ACI_2D_Dip_Tw_Unsup": "#0072B2",
    "ACI_2D_Dip_Tw_Oracle": "#000000",
    "T1_OrigLSTM": "#E69F00",
    "T4_X0_1D": "#009E73",
    "T4_X3_0lat": "#332288",
    "T4_X1_lat": "#D55E00",
    "T4_X3_lat": "#882255",
    "T4_X3_0lat_SS": "#117733",
    "T4_X3_SafeRho": "#44AA99",
    "T4_X1_SafeRho": "#AA4499",
}

plt.rcParams.update(
    {
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
    }
)


def make_fig1_phase_diagram() -> None:
    a = json.loads((RESULTS / "suite_a_phase_3seed.json").read_text(encoding="utf-8"))
    qs = [25, 50, 100]
    snrs = [20, 15, 10, 5, 0]
    t4_keys = ("T4_X0_1D", "T4_X3_0lat", "T4_X1_lat", "T4_X3_lat")
    short = {"T4_X0_1D": "X0", "T4_X3_0lat": "X3", "T4_X1_lat": "X1l", "T4_X3_lat": "X3l"}

    d_unsup = np.zeros((len(qs), len(snrs)))
    d_orac = np.zeros((len(qs), len(snrs)))
    d_lat = np.zeros((len(qs), len(snrs)))
    winners = [["" for _ in snrs] for _ in qs]
    best_vals = np.zeros((len(qs), len(snrs)))

    for i, q in enumerate(qs):
        for j, s in enumerate(snrs):
            cell = a["cells"][f"Q{q}_SNR{s}dB"]["summary"]
            best_k = max(t4_keys, key=lambda k: cell[k]["snr_blind_mean"])
            best_v = cell[best_k]["snr_blind_mean"]
            best_vals[i, j] = best_v
            winners[i][j] = short[best_k]
            d_unsup[i, j] = best_v - cell["ACI_2D_Dip_Tw_Unsup"]["snr_blind_mean"]
            d_orac[i, j] = best_v - cell["ACI_2D_Dip_Tw_Oracle"]["snr_blind_mean"]
            d_lat[i, j] = cell["T4_X1_lat"]["snr_blind_mean"] - cell["T4_X0_1D"]["snr_blind_mean"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4), layout="constrained")
    panels = [
        (axes[0], d_unsup, "(a) Best T4 - ACI2D_Unsup (dB)\n[15/15 cells positive; 3-seed mean]", -1.0, 7.5, True),
        (axes[1], d_orac, "(b) Best T4 - ACI2D_Oracle (dB)\n[12/15 beat Oracle; Q=25 20-10dB <0]", -1.0, 6.0, True),
        (axes[2], d_lat, "(c) Lateral Gain: T4_X1_lat - T4_X0_1D (dB)\n[Phase flip: negative at Q=25 hi-SNR]", -1.2, 2.8, False),
    ]
    for ax, mat, title, vmin, vmax, show_win in panels:
        norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        im = ax.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_xticks(range(len(snrs)))
        ax.set_xticklabels([f"{s} dB" for s in snrs])
        ax.set_yticks(range(len(qs)))
        ax.set_yticklabels([f"Q={q}" for q in qs])
        ax.set_xlabel("Input Noise Level (SNR)")
        ax.set_title(title, fontweight="bold")
        ax.grid(False)
        for i in range(len(qs)):
            for j in range(len(snrs)):
                val = mat[i, j]
                txt = f"{val:+.2f}\n({winners[i][j]})" if show_win else f"{val:+.2f}"
                fg = "white" if abs(val) > 0.55 * max(abs(vmin), abs(vmax)) else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=fg)
        fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02, label="Delta Blind SNR (dB)")
    axes[0].set_ylabel("Attenuation Factor Q")
    fig.suptitle("Suite A: 5 x 3 (SNR x Q) Phase Diagram Across 3 Independent Seeds (45 Realizations, Marmousi-II)", fontsize=12, fontweight="bold")
    fig.savefig(FIGS / "fig1_suite_a_phase_diagram.png", dpi=300)
    plt.close(fig)


def make_fig2_volve10() -> None:
    b = json.loads((RESULTS / "suite_b_volve10.json").read_text(encoding="utf-8"))
    wells = b["meta"]["wells"]
    x = np.arange(len(wells))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), layout="constrained")

    # (a) Per-well max_r across all 10 wells
    ax = axes[0]
    plot_m = [
        ("Uncomp", "us_per_well", "o", "--"),
        ("ACI_2D_Dip_Tw_Unsup", "us_per_well", "s", "-"),
        ("T1_OrigLSTM", "us_per_well", "^", ":"),
        ("T4_X0_1D", "us_per_well", "D", "-."),
        ("T4_X3_0lat", "us_per_well", "v", "-"),
        ("T4_X3_0lat_SS", "ss_per_well", "P", "-"),
    ]
    for m, grp, mk, ls in plot_m:
        ys = [b[grp][w][m]["well_max_r"] for w in wells]
        ax.plot(x, ys, marker=mk, linestyle=ls, linewidth=1.6, markersize=5.5, color=PALETTE[m], label=m)
    ax.axvspan(6.6, 7.4, color="#FFCCCC", alpha=0.35, label="Hard well F-14")
    ax.set_xticks(x)
    ax.set_xticklabels(wells, rotation=38, ha="right")
    ax.set_ylabel("Max-Lag Well-Tie Correlation (max_r)")
    ax.set_title("(a) All 10 Volve Wells: max_r (Zero Omission)", fontweight="bold")
    ax.set_ylim(0.0, 0.78)
    ax.legend(loc="upper right", ncol=2, fontsize=7.2)

    # (b) 10-well mean max_r, mean L0, and OOB growth
    ax = axes[1]
    bar_m = [
        "Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup",
        "T1_OrigLSTM", "T4_X0_1D", "T4_X3_0lat", "T4_X1_lat", "T4_X3_0lat_SS",
    ]
    lbls = ["Unc", "ACS", "ACI1D", "ACI2D", "T1_US", "X0_US", "X3_US", "X1l_US", "X3_SS"]
    bx = np.arange(len(bar_m))
    mr = [b["summary"][m]["mean_max_r"] for m in bar_m]
    l0 = [b["summary"][m]["mean_L0"] for m in bar_m]
    w_bar = 0.38
    ax.bar(bx - w_bar / 2, mr, width=w_bar, color="#0072B2", label="Mean max_r (±20ms)")
    ax.bar(bx + w_bar / 2, l0, width=w_bar, color="#009E73", hatch="//", edgecolor="black", linewidth=0.5, label="Mean L0 (0 ms)")
    ax.axhline(b["summary"]["ACI_2D_Dip_Tw_Unsup"]["mean_max_r"], color="#0072B2", linestyle=":", linewidth=1.1)
    ax.set_xticks(bx)
    ax.set_xticklabels(lbls, rotation=35, ha="right")
    ax.set_ylabel("10-Well Mean Correlation")
    ax.set_title("(b) 10-Well Mean max_r vs Zero-Lag L0", fontweight="bold")
    ax.set_ylim(0.0, 0.50)
    ax.legend(loc="upper left")

    # (c) OOB Noise Growth Ratio (Hard Red Line < 2.0x)
    ax = axes[2]
    oobs = [b["summary"][m]["mean_oob_growth"] for m in bar_m]
    max_oobs = [b["summary"][m]["max_oob_growth"] for m in bar_m]
    cols = ["#D55E00" if v >= 2.0 else "#009E73" if v < 1.0 else "#E69F00" for v in oobs]
    ax.bar(bx, oobs, color=cols, edgecolor="black", linewidth=0.6, label="10-Well Mean OOB Ratio")
    ax.scatter(bx, max_oobs, color="black", marker="x", s=38, zorder=5, label="Worst Single Well")
    ax.axhline(2.0, color="#D55E00", linestyle="--", linewidth=1.4, label="Gate L2 Limit (2.0x)")
    ax.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0, label="Obs Baseline (1.0x)")
    ax.set_xticks(bx)
    ax.set_xticklabels(lbls, rotation=35, ha="right")
    ax.set_ylabel("Deep OOB Growth (65-120 Hz / Obs)")
    ax.set_title("(c) OOB Safety Across All 10 Real Wells (f_max<=58 Hz)", fontweight="bold")
    ax.set_ylim(0.0, 3.5)
    ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("Suite B: Real North Sea Volve Full 10-Well Benchmark (All 10 US + Spatial 2-Fold Cross-Well Zero-Shot SS)", fontsize=12, fontweight="bold")
    fig.savefig(FIGS / "fig2_suite_b_volve10_field.png", dpi=300)
    plt.close(fig)


def make_fig3_stress_zic() -> None:
    c = json.loads((RESULTS / "suite_c_stress_zic.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), layout="constrained")

    # (a) C1: Q-Error + SafeRho falsification
    ax = axes[0, 0]
    qkeys = ["qerr_-20pct", "qerr_-10pct", "qerr_+0pct", "qerr_+10pct", "qerr_+20pct"]
    qx = np.array([-20, -10, 0, 10, 20])
    for m, mk, ls in (
        ("ACI_2D_Dip_Tw_Unsup", "s", "--"),
        ("T1_OrigLSTM", "^", ":"),
        ("T4_X0_1D", "D", "-."),
        ("T4_X3_0lat", "v", "-"),
        ("T4_X3_SafeRho", "x", ":"),
        ("T4_X1_lat", "o", "-"),
        ("T4_X1_SafeRho", "+", "--"),
    ):
        ys = [c["c1_q_error"][k]["summary"][m]["snr_blind_mean"] for k in qkeys]
        sd = [c["c1_q_error"][k]["summary"][m]["snr_blind_std"] for k in qkeys]
        ax.errorbar(qx, ys, yerr=sd, marker=mk, linestyle=ls, linewidth=1.6, markersize=5.5, color=PALETTE[m], label=m, capsize=2.5)
    ax.axvline(0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Assumed Q Error (%) [Q_true = 50, SNR = 15 dB]")
    ax.set_ylabel("Blind SNR (dB, 3-seed mean ± SD)")
    ax.set_title("(a) Suite C1: Q-Error & T4_SafeRho Falsification (-20%: +0.01 dB)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4)

    # (b) C2 VarQ & C3 Colored+45deg
    ax = axes[0, 1]
    ms = ["ACS", "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle", "T1_OrigLSTM", "T4_X0_1D", "T4_X3_0lat", "T4_X1_lat", "T4_X3_lat"]
    lbls = ["ACS", "ACI2D", "Oracle", "T1", "X0", "X3", "X1l", "X3l"]
    bx = np.arange(len(ms))
    w = 0.38
    y_varq = [c["c2_varq"]["summary"][m]["snr_blind_mean"] for m in ms]
    e_varq = [c["c2_varq"]["summary"][m]["snr_blind_std"] for m in ms]
    y_col = [c["c3_colored_mixedphase"]["summary"][m]["snr_blind_mean"] for m in ms]
    e_col = [c["c3_colored_mixedphase"]["summary"][m]["snr_blind_std"] for m in ms]
    ax.bar(bx - w / 2, y_varq, yerr=e_varq, width=w, color="#0072B2", capsize=2.5, label="C2: VarQ (15 dB, L_blocks)")
    ax.bar(bx + w / 2, y_col, yerr=e_col, width=w, color="#D55E00", hatch="//", edgecolor="black", linewidth=0.5, capsize=2.5, label="C3: Colored+45° (10 dB)")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(bx)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Blind SNR (dB, 3-seed mean ± SD)")
    ax.set_title("(b) Suite C2 (VarQ) & C3 (Colored+45°: ACS/T1 > T4 > ACI2D)", fontweight="bold")
    ax.set_ylim(-5.2, 19.8)
    ax.legend(loc="upper left")

    # (c) C4a Volve Semi-Synthetic ZIC
    ax = axes[1, 0]
    c4a_m = ["Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle", "T1_OrigLSTM", "T4_X0_1D", "T4_X3_0lat", "T4_X1_lat", "T4_X3_lat"]
    c4a_l = ["Unc", "ACS", "ACI1D", "ACI2D", "Oracle", "T1", "X0", "X3", "X1l", "X3l"]
    y4a = [c["c4a_volve_semisynth_zic"]["results"][m]["snr_blind"] for m in c4a_m]
    cols4a = [PALETTE[m] for m in c4a_m]
    bars = ax.bar(np.arange(len(c4a_m)), y4a, color=cols4a, edgecolor="black", linewidth=0.5)
    for bi, val in enumerate(y4a):
        ax.text(bi, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.axhline(c["c4a_volve_semisynth_zic"]["results"]["ACI_2D_Dip_Tw_Unsup"]["snr_blind"], color="#0072B2", linestyle="--", linewidth=1.1)
    ax.set_xticks(np.arange(len(c4a_m)))
    ax.set_xticklabels(c4a_l, rotation=30, ha="right")
    ax.set_ylabel("Blind SNR vs Ideal Band Target (dB)")
    ax.set_title("(c) Suite C4a ZIC: Volve Semi-Synth Real Noise (14.4% mismatch)\n[Honest FAIL: ACI2D 5.09 > T4_X3 4.61]", fontweight="bold")
    ax.set_ylim(0.0, 6.4)

    # (d) C4b Marmousi-II GSLS ZIC
    ax = axes[1, 1]
    y4b = [c["c4b_gsls_zic"]["summary"][m]["snr_blind_mean"] for m in c4a_m]
    e4b = [c["c4b_gsls_zic"]["summary"][m]["snr_blind_std"] for m in c4a_m]
    ax.bar(np.arange(len(c4a_m)), y4b, yerr=e4b, color=cols4a, edgecolor="black", linewidth=0.5, capsize=2.5)
    for bi, val in enumerate(y4b):
        ax.text(bi, max(val, 0) + e4b[bi] + 0.16, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.axhline(c["c4b_gsls_zic"]["summary"]["ACI_2D_Dip_Tw_Oracle"]["snr_blind_mean"], color="black", linestyle=":", linewidth=1.1, label="ACI2D_Oracle")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(c4a_m)))
    ax.set_xticklabels(c4a_l, rotation=30, ha="right")
    ax.set_ylabel("Blind SNR (dB, 3-seed mean ± SD)")
    ax.set_title("(d) Suite C4b ZIC: Marmousi-II 3-Mech GSLS (22.9% mismatch)\n[PASS: T4_X3_lat 7.01 > Oracle 6.83 > ACI2D 6.64]", fontweight="bold")
    ax.set_ylim(-1.2, 8.3)

    fig.suptitle("Suite C: Physical Mismatch, SafeRho Ablation & Dual Zero-Inverse-Crime Independent Forward Physics", fontsize=12, fontweight="bold")
    fig.savefig(FIGS / "fig3_suite_c_stress_zic.png", dpi=300)
    plt.close(fig)


def make_fig4_zeroshot_scaling() -> None:
    d = json.loads((RESULTS / "suite_d_generalization.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), layout="constrained")

    # (a) D1 Zero-Shot Left -> unseen Right
    ax = axes[0]
    ms = [
        "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle", "T1_OrigLSTM_ZS",
        "T4_X0_1D_ZS", "T4_X3_0lat_ZS", "T4_X1_lat_ZS", "T4_X3_lat_ZS",
        "T4_X3_0lat_DirectR", "T4_X1_lat_DirectR",
    ]
    lbls = ["ACI2D", "Oracle", "T1_ZS", "X0_ZS", "X3_ZS", "X1l_ZS", "X3l_ZS", "X3_Dir", "X1l_Dir"]
    bx = np.arange(len(ms))
    w = 0.38
    y15 = [d["d1_zero_shot"]["snr_15dB"]["summary"][m]["snr_blind_mean"] for m in ms]
    e15 = [d["d1_zero_shot"]["snr_15dB"]["summary"][m]["snr_blind_std"] for m in ms]
    y05 = [d["d1_zero_shot"]["snr_5dB"]["summary"][m]["snr_blind_mean"] for m in ms]
    e05 = [d["d1_zero_shot"]["snr_5dB"]["summary"][m]["snr_blind_std"] for m in ms]
    ax.bar(bx - w / 2, y15, yerr=e15, width=w, color="#0072B2", capsize=2.5, label="15 dB (3-seed ± SD)")
    ax.bar(bx + w / 2, y05, yerr=e05, width=w, color="#E69F00", hatch="//", edgecolor="black", linewidth=0.5, capsize=2.5, label="5 dB (3-seed ± SD)")
    ax.set_xticks(bx)
    ax.set_xticklabels(lbls, rotation=35, ha="right")
    ax.set_ylabel("Unseen Right-Half Blind SNR (dB)")
    ax.set_title("(a) Suite D1: Left->Right Zero-Shot (0 Grad Steps)", fontweight="bold")
    ax.legend(loc="upper left")

    # (b) D2 Inference Latency Scaling
    ax = axes[1]
    for m, mk in (("T1_OrigLSTM", "^"), ("T4_X0_1D", "D"), ("T4_X1_lat", "o"), ("T4_X3_0lat", "v")):
        rows = d["d2_scaling"][m]
        nxs = [r["nx"] for r in rows]
        tms = [r["median_infer_ms"] for r in rows]
        ax.plot(nxs, tms, marker=mk, linewidth=1.8, markersize=6, color=PALETTE[m], label=f"{m} ({rows[0]['n_params']//1000}k)")
    ax.axhline(500.0, color="#D55E00", linestyle="--", linewidth=1.1, label="Gate L5 Limit (500 ms)")
    ax.set_xlabel("Section Width nx (traces, nt=1200)")
    ax.set_ylabel("Median GPU Inference Latency (ms)")
    ax.set_title("(b) Suite D2: Inference Latency (RTX 3070 Ti)", fontweight="bold")
    ax.legend(loc="upper left")

    # (c) D2 Peak GPU VRAM Scaling
    ax = axes[2]
    for m, mk in (("T1_OrigLSTM", "^"), ("T4_X0_1D", "D"), ("T4_X1_lat", "o"), ("T4_X3_0lat", "v")):
        rows = d["d2_scaling"][m]
        nxs = [r["nx"] for r in rows]
        vram = [r["peak_vram_mb"] for r in rows]
        ax.plot(nxs, vram, marker=mk, linewidth=1.8, markersize=6, color=PALETTE[m], label=f"{m} ({vram[-1]:.0f} MB)")
    ax.axhline(2048.0, color="#D55E00", linestyle="--", linewidth=1.1, label="Gate L5 Limit (2,048 MB)")
    ax.axhline(8192.0, color="#555555", linestyle=":", linewidth=1.2, label="8 GB Physical GPU Ceiling")
    ax.set_yscale("log")
    ax.set_xlabel("Section Width nx (traces, nt=1200)")
    ax.set_ylabel("Peak GPU VRAM (MB, log scale)")
    ax.set_title("(c) Suite D2: Peak VRAM (T1 Spills 9.3 GB vs T4 0.4 GB)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6)

    fig.suptitle("Suite D: Zero-Overlap Cross-Section Zero-Shot Generalization & Computational Scaling", fontsize=12, fontweight="bold")
    fig.savefig(FIGS / "fig4_suite_d_zeroshot_scaling.png", dpi=300)
    plt.close(fig)


def make_fig5_ablations() -> None:
    e = json.loads((RESULTS / "suite_e_ablations.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), layout="constrained")

    # (a) E1 Unrolling Depth K
    ax = axes[0]
    ks = [1, 2, 4, 6, 8]
    for sk, ls in (("snr_15dB", "-"), ("snr_5dB", "--")):
        for m, mk in (("T4_X1_lat", "o"), ("T4_X3_0lat", "v")):
            ys = [e["e1_depth_k"][sk][m][f"K={k}"]["snr_blind"] for k in ks]
            ax.plot(ks, ys, marker=mk, linestyle=ls, linewidth=1.7, color=PALETTE[m], label=f"{m} ({sk.replace('snr_', '')})")
        ax.axhline(e["e1_depth_k"][sk]["ACI_2D_Dip_Tw_Unsup"]["snr_blind"], color="#0072B2", linestyle=":", linewidth=1.0)
    ax.axvline(4, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_xticks(ks)
    ax.set_xlabel("Physics Unrolling Depth K (HQS Stages)")
    ax.set_ylabel("Blind SNR (dB)")
    ax.set_title("(a) Suite E1: Unrolling Depth K (Sweet Spot K=4)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6)

    # (b) E2 lam_lat Pareto frontier (Overall & Fault SNR)
    ax = axes[1]
    scs = [0.0, 0.05, 0.10, 0.20, 0.40, 0.80]
    for m, mk, col in (("T4_X1", "o", PALETTE["T4_X1_lat"]), ("T4_X3", "v", PALETTE["T4_X3_0lat"])):
        y15 = [e["e2_lam_lat"]["snr_15dB"][m][f"scale={s:.2f}"]["snr_blind"] for s in scs]
        f15 = [e["e2_lam_lat"]["snr_15dB"][m][f"scale={s:.2f}"]["snr_fault"] for s in scs]
        y05 = [e["e2_lam_lat"]["snr_5dB"][m][f"scale={s:.2f}"]["snr_blind"] for s in scs]
        ax.plot(scs, y15, marker=mk, linestyle="-", linewidth=1.7, color=col, label=f"{m} 15dB Blind")
        ax.plot(scs, f15, marker=mk, linestyle=":", linewidth=1.3, color=col, alpha=0.8, label=f"{m} 15dB Fault")
        ax.plot(scs, y05, marker=mk, linestyle="--", linewidth=1.5, color=col, label=f"{m} 5dB Blind")
    ax.axvline(0.20, color="#009E73", linestyle="--", linewidth=1.1, label="Optimal Knee (0.20)")
    ax.set_xlabel("Lateral Weight Scale (lam_lat / max(sigma_est, 0.10))")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("(b) Suite E2: Inverted-U Trade-Off & Over-Smoothing", fontweight="bold")
    ax.legend(loc="lower left", ncol=2, fontsize=6.8)

    # (c) E3 1D Sparse 5-Layer (Gao Table I/II) at 15 dB
    ax = axes[2]
    qs = [400, 200, 100, 50, 25]
    qx = np.arange(len(qs))
    for m, mk, ls in (
        ("Uncomp", "x", ":"),
        ("ACS", "s", "--"),
        ("ACI_1D_Tw_Unsup", "D", "-."),
        ("T1_OrigLSTM", "^", "-"),
        ("T4_X0_1D", "o", "-"),
    ):
        ys = [e["e3_sparse_1d"]["snr_15dB"][f"Q={q}"][m]["snr"] for q in qs]
        ax.plot(qx, ys, marker=mk, linestyle=ls, linewidth=1.8, markersize=6, color=PALETTE[m], label=m)
    ax.set_xticks(qx)
    ax.set_xticklabels([f"Q={q}" for q in qs])
    ax.set_xlabel("Q Factor (1D Sparse 5-Spike Trace, 15 dB)")
    ax.set_ylabel("1D Trace SNR (dB)")
    ax.set_title("(c) Suite E3 (15 dB): Honest Boundary\n[T1_LSTM > T4_X0 on Q=400..50; T4 wins Q=25]", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Suite E: Mechanistic Deep Ablations (Unrolling Depth K, Lateral Weight Pareto & Gao Table I/II 1D Alignment)", fontsize=12, fontweight="bold")
    fig.savefig(FIGS / "fig5_suite_e_ablations.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1_phase_diagram()
    make_fig2_volve10()
    make_fig3_stress_zic()
    make_fig4_zeroshot_scaling()
    make_fig5_ablations()
    print("Generated all 5 publication-grade figures ->", FIGS)


if __name__ == "__main__":
    main()
