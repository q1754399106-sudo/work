"""Generate publication-quality Matplotlib figures directly from raw experiment JSON and NPZ outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 180,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#555555"
C_BLACK = "#111111"


def _norm_amp_spec(x: np.ndarray, dt: float, nfft: int = 2048):
    if x.ndim == 1:
        x = x[:, None]
    win = np.hanning(x.shape[0])[:, None]
    sp = np.mean(np.abs(np.fft.rfft(x * win, n=nfft, axis=0)), axis=1)
    freqs = np.fft.rfftfreq(nfft, d=dt)
    return freqs, sp / max(float(np.max(sp)), 1e-20)


def make_fig1_e1():
    e1 = json.loads((RES / "e1_sparse_1d.json").read_text(encoding="utf-8"))
    npz = np.load(RES / "e1_plot_data.npz")
    t = npz["noisy_15db_t"]
    d_sta = npz["noisy_15db_d_sta"]
    qs = [400, 200, 100, 50, 25]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))

    # (a) SNR across Q (noise-free)
    ax = axes[0, 0]
    x_pos = np.arange(len(qs))
    w = 0.24
    for i, (m, col) in enumerate([("ACS", C_SKY), ("ACI", C_YELLOW), ("PCDL_1D_US", C_BLUE)]):
        vals = [e1["noise_free"][f"Q={q}"][m]["snr"] for q in qs]
        ax.bar(x_pos + (i - 1) * w, vals, width=w, label=m, color=col, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Q={q}" for q in qs])
    ax.set_ylabel("SNR (dB)")
    ax.set_title("(a) E1 Noise-Free 1D Sparse Benchmark (cf. Paper Table I)")
    ax.legend()

    # (b) SNR across Q (15 dB noisy)
    ax = axes[0, 1]
    for i, (m, col) in enumerate([("ACS", C_SKY), ("ACI", C_YELLOW), ("PCDL_1D_US", C_BLUE)]):
        vals = [e1["noisy_15db"][f"Q={q}"][m]["snr"] for q in qs]
        ax.bar(x_pos + (i - 1) * w, vals, width=w, label=m, color=col, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Q={q}" for q in qs])
    ax.set_ylabel("SNR (dB)")
    ax.set_title("(b) E1 Noisy 15 dB 1D Sparse Benchmark (cf. Paper Table II)")
    ax.legend()

    # (c) Waveforms at Q=25, 15 dB noisy (hardest case)
    ax = axes[1, 0]
    tag = "noisy_15db_Q25"
    offsets = [0.75, 0.50, 0.25, 0.0]
    labels_traces = [
        ("Observed (Q=25, 15 dB)", npz[f"{tag}_obs"], C_GRAY),
        ("ACS", npz[f"{tag}_acs"], C_SKY),
        ("ACI (Fair)", npz[f"{tag}_aci"], C_YELLOW),
        ("PCDL_1D_US", npz[f"{tag}_pcdl"], C_BLUE),
    ]
    for off, (lb, tr, col) in zip(offsets, labels_traces):
        ax.plot(t, d_sta + off, color=C_ORANGE, lw=0.9, alpha=0.65, label="True Stationary" if off == offsets[0] else None)
        ax.plot(t, tr + off, color=col, lw=1.0, label=lb)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (offset)")
    ax.set_title("(c) Q=25 Noisy 15 dB Waveforms vs True Stationary (orange)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.5)

    # (d) Amplitude spectrum at Q=25, 15 dB noisy
    ax = axes[1, 1]
    for lb, arr, col, ls in [
        ("True Stationary", d_sta, C_BLACK, "--"),
        ("Observed", npz[f"{tag}_obs"], C_GRAY, ":"),
        ("ACS", npz[f"{tag}_acs"], C_SKY, "-"),
        ("ACI (Fair)", npz[f"{tag}_aci"], C_YELLOW, "-"),
        ("PCDL_1D_US", npz[f"{tag}_pcdl"], C_BLUE, "-"),
    ]:
        f, sp = _norm_amp_spec(arr, dt=0.001)
        m = f <= 100.0
        ax.plot(f[m], sp[m], color=col, ls=ls, lw=1.3, label=lb)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Amplitude")
    ax.set_title("(d) Q=25 Noisy 15 dB Amplitude Spectra")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG / "fig1_e1_sparse_1d.png")
    plt.close(fig)


def make_fig2_e2_sections():
    e2 = json.loads((RES / "e2_marmousi_lateral.json").read_text(encoding="utf-8"))
    npz = np.load(RES / "e2_plot_data.npz")

    # Show 5 dB (where lateral coherence shines clearest) in top 2 rows and 15 dB residuals
    # Actually show 15 dB sections & residuals (6 panels x 2 rows) cleanly:
    for prefix, reg_key, title_tag, fname in [
        ("s15", "e2a_15db", "Marmousi-II (Q=50, 15 dB Noise)", "fig2_e2_marmousi_15db_sections.png"),
        ("s05", "e2b_5db", "Marmousi-II (Q=50, 5 dB Heavy Noise)", "fig2b_e2_marmousi_5db_sections.png"),
    ]:
        D_sta = npz[f"{prefix}_D_sta"]
        D_obs = npz[f"{prefix}_D_obs"]
        panels = [
            ("True Stationary", D_sta, None),
            ("Observed Noisy", D_obs, "Uncomp"),
            ("ACI (1D)", npz[f"{prefix}_ACI"], "ACI"),
            ("ACI_2D (Classic 2D)", npz[f"{prefix}_ACI_2D"], "ACI_2D"),
            ("PCDL_1D_US (Paper)", npz[f"{prefix}_PCDL_1D_US"], "PCDL_1D_US"),
            ("PCDL_2D_StructNet_US", npz[f"{prefix}_PCDL_2D_StructNet_US"], "PCDL_2D_StructNet_US"),
        ]
        vmax = float(np.percentile(np.abs(D_sta), 99.0))
        fig, axes = plt.subplots(2, 6, figsize=(15.5, 6.2), sharex=True, sharey=True)
        for col_i, (label, img, mkey) in enumerate(panels):
            ax = axes[0, col_i]
            ax.imshow(img, cmap="seismic", aspect="auto", vmin=-vmax, vmax=vmax, extent=[1, 700, 1200, 0])
            snr_txt = ""
            if mkey is not None:
                snr_b = e2[reg_key]["methods"][mkey]["snr_blind"]
                snr_txt = f"\nBlind SNR={snr_b:.2f} dB"
            ax.set_title(f"{label}{snr_txt}", fontsize=8.5)
            if col_i == 0:
                ax.set_ylabel("Time (ms)")
            ax.grid(False)

            ax_r = axes[1, col_i]
            res = img - D_sta
            ax_r.imshow(res, cmap="seismic", aspect="auto", vmin=-vmax, vmax=vmax, extent=[1, 700, 1200, 0])
            ax_r.set_title("Zero Ref" if mkey is None else f"Residual ({label.split()[0]})", fontsize=8)
            ax_r.set_xlabel("Trace")
            if col_i == 0:
                ax_r.set_ylabel("Time (ms)")
            ax_r.grid(False)

        fig.suptitle(title_tag, fontsize=11, y=0.995)
        plt.tight_layout()
        plt.savefig(FIG / fname)
        plt.close(fig)


def make_fig3_e2_ablation_and_spectra():
    e2 = json.loads((RES / "e2_marmousi_lateral.json").read_text(encoding="utf-8"))
    npz = np.load(RES / "e2_plot_data.npz")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # (a) Stepwise lateral ablation ladder across 15 dB & 5 dB (blind 698 traces)
    ax = axes[0, 0]
    order = [
        "ACI",
        "ACI_2D",
        "ACI_2D_Dip",
        "PCDL_1D_US",
        "PCDL_1D_DipReg_US",
        "PCDL_2D_PatchLSTM_US",
        "PCDL_2D_IsoSmooth_US",
        "PCDL_2D_StructNet_US",
        "PCDL_1D_SS",
        "PCDL_2D_StructNet_SS",
    ]
    short_names = [
        "ACI",
        "ACI_2D",
        "ACI_2D\nDip",
        "1D_US\n(Base)",
        "1D+Dip\n(+M1)",
        "Patch\n(+M2)",
        "Iso\n(Ctrl)",
        "Struct\n(+M3)",
        "1D_SS",
        "Struct\nSS",
    ]
    x = np.arange(len(order))
    v15 = [e2["e2a_15db"]["methods"][m]["snr_blind"] for m in order]
    v05 = [e2["e2b_5db"]["methods"][m]["snr_blind"] for m in order]
    ax.bar(x - 0.19, v15, width=0.38, label="15 dB Noise (Blind 698)", color=C_BLUE, edgecolor="black", lw=0.4)
    ax.bar(x + 0.19, v05, width=0.38, label="5 dB Heavy Noise (Blind 698)", color=C_ORANGE, edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.5)
    ax.set_ylabel("Blind-Trace SNR (dB)")
    ax.set_title("(a) Stepwise Lateral Integration Ladder (15 dB & 5 dB)")
    ax.legend()

    # (b) Fault/steep-dip subzone vs gentle flank (5 dB stress test, US methods)
    ax = axes[0, 1]
    sub_m = ["ACI", "ACI_2D", "ACI_2D_Dip", "PCDL_1D_US", "PCDL_1D_DipReg_US", "PCDL_2D_PatchLSTM_US", "PCDL_2D_IsoSmooth_US", "PCDL_2D_StructNet_US"]
    sub_lbl = ["ACI", "ACI_2D", "ACI_Dip", "1D_US", "+DipReg", "+Patch", "IsoCtrl", "+Struct"]
    xf = np.arange(len(sub_m))
    vf = [e2["e2b_5db"]["methods"][m]["snr_fault"] for m in sub_m]
    vg = [e2["e2b_5db"]["methods"][m]["snr_gentle"] for m in sub_m]
    ax.bar(xf - 0.19, vf, width=0.38, label="Fault / Steep-Dip Core", color=C_PURPLE, edgecolor="black", lw=0.4)
    ax.bar(xf + 0.19, vg, width=0.38, label="Gentle Flank", color=C_GREEN, edgecolor="black", lw=0.4)
    ax.set_xticks(xf)
    ax.set_xticklabels(sub_lbl, fontsize=7.8)
    ax.set_ylabel("SNR (dB) at 5 dB Noise")
    ax.set_title("(b) Fault/Steep-Dip Preservation vs Gentle Flank (5 dB)")
    ax.legend()

    # (c) Deep-window (600-1200 ms) normalized amplitude spectrum at 15 dB (cf. Paper Fig. 14)
    ax = axes[1, 0]
    deep = slice(600, 1200)
    for lb, arr, col, ls in [
        ("True Stationary", npz["s15_D_sta"][deep], C_BLACK, "--"),
        ("Observed (15 dB)", npz["s15_D_obs"][deep], C_GRAY, ":"),
        ("ACI (1D)", npz["s15_ACI"][deep], C_YELLOW, "-"),
        ("ACI_2D", npz["s15_ACI_2D"][deep], C_SKY, "-"),
        ("PCDL_1D_US", npz["s15_PCDL_1D_US"][deep], C_ORANGE, "-"),
        ("PCDL_2D_StructNet_US", npz["s15_PCDL_2D_StructNet_US"][deep], C_BLUE, "-"),
    ]:
        f, sp = _norm_amp_spec(arr, dt=0.001)
        m = f <= 160.0
        ax.plot(f[m], sp[m], color=col, ls=ls, lw=1.25, label=lb)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Amplitude")
    ax.set_title("(c) Deep Window (600-1200 ms) Spectra at 15 dB (cf. Paper Fig. 14)")
    ax.legend(fontsize=7.5)

    # (d) Single blind trace 400 (idx=399) deep zoom (500-1150 ms) at 5 dB
    ax = axes[1, 1]
    t_ms = np.arange(1200)
    sl = slice(500, 1150)
    truth_tr = npz["s05_D_sta"][sl, 399]
    for off, (lb, arr, col) in zip(
        [0.45, 0.22, 0.0, -0.22],
        [
            ("ACI (1D)", npz["s05_ACI"][sl, 399], C_YELLOW),
            ("ACI_2D", npz["s05_ACI_2D"][sl, 399], C_SKY),
            ("PCDL_1D_US", npz["s05_PCDL_1D_US"][sl, 399], C_ORANGE),
            ("PCDL_2D_StructNet_US", npz["s05_PCDL_2D_StructNet_US"][sl, 399], C_BLUE),
        ],
    ):
        ax.plot(t_ms[sl], truth_tr + off, color=C_BLACK, lw=0.85, alpha=0.6, label="True Stationary" if off == 0.45 else None)
        ax.plot(t_ms[sl], arr + off, color=col, lw=1.0, label=lb)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (offset)")
    ax.set_title("(d) Blind Trace 400 Deep Waveform Zoom (5 dB Noise)")
    ax.legend(loc="upper right", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG / "fig3_e2_ablation_and_spectra.png")
    plt.close(fig)


def make_fig4_e3_stress():
    e3 = json.loads((RES / "e3_stress_ablations.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    # (a) Window size sensitivity (Table IV)
    ax = axes[0]
    wins = [22, 32, 42, 52, 62]
    s_1d = [e3["e3a_window_size"][f"{w}ms"]["PCDL_1D_SS"]["snr_blind"] for w in wins]
    s_2d = [e3["e3a_window_size"][f"{w}ms"]["PCDL_2D_PatchLSTM_US"]["snr_blind"] for w in wins]
    ax.plot(wins, s_1d, "o-", color=C_ORANGE, lw=1.6, label="PCDL_1D_SS")
    ax.plot(wins, s_2d, "s-", color=C_BLUE, lw=1.6, label="PCDL_2D_PatchLSTM_US")
    ax.set_xlabel("Window Size (ms)")
    ax.set_ylabel("Blind-Trace SNR (dB)")
    ax.set_title("(a) E3a Window Size Sensitivity (cf. Table IV)")
    ax.legend()

    # (b) Q-model error robustness (Table V)
    ax = axes[1]
    qs = [40, 45, 50, 55, 60]
    for m, col, mk in [
        ("ACI", C_YELLOW, "^--"),
        ("ACI_2D", C_SKY, "v--"),
        ("PCDL_1D_US", C_ORANGE, "o-"),
        ("PCDL_2D_PatchLSTM_US", C_GREEN, "s-"),
        ("PCDL_2D_StructNet_US", C_BLUE, "D-"),
    ]:
        vals = [e3["e3b_q_error"][f"Q={q}"][m]["snr_blind"] for q in qs]
        ax.plot(qs, vals, mk, color=col, lw=1.5, label=m)
    ax.axvline(50, color=C_GRAY, ls=":", lw=1.0)
    ax.set_xlabel("Assumed Q (True Q = 50)")
    ax.set_ylabel("Blind-Trace SNR (dB)")
    ax.set_title("(b) E3b Q-Model Error Robustness (cf. Table V)")
    ax.legend(fontsize=7.2)

    # (c) Spatially & vertically varying Q(t,x) stress test
    ax = axes[2]
    vq = e3["e3c_var_q"]
    keys = [
        ("ACI_ConstQ_Mismatch", "ACI\nConstQ"),
        ("ACI_2D_ConstQ_Mismatch", "ACI_2D\nConstQ"),
        ("PCDL_1D_US_ConstQ_Mismatch", "1D_US\nConstQ"),
        ("PCDL_2D_StructNet_US_ConstQ_Mismatch", "Struct\nConstQ"),
        ("ACI_ExactVarQ", "ACI\nVarQ"),
        ("PCDL_1D_US_ExactVarQ", "1D_US\nVarQ"),
        ("PCDL_2D_StructNet_US_ExactVarQ", "Struct\nVarQ"),
    ]
    vals = [vq[k]["snr_blind"] for k, _ in keys]
    cols = [C_YELLOW, C_SKY, C_ORANGE, C_BLUE, C_YELLOW, C_ORANGE, C_GREEN]
    ax.bar(np.arange(len(keys)), vals, color=cols, edgecolor="black", lw=0.5)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([lb for _, lb in keys], fontsize=7.5)
    ax.set_ylabel("Blind-Trace SNR (dB)")
    ax.set_title("(c) E3c Spatially/Vertically Varying Q(t,x) [32..95]")

    plt.tight_layout()
    plt.savefig(FIG / "fig4_e3_stress_tests.png")
    plt.close(fig)


def make_fig5_e4_volve():
    e4 = json.loads((RES / "e4_volve_field.json").read_text(encoding="utf-8"))
    npz = np.load(RES / "e4_plot_data.npz")
    tw = npz["tw"]
    well_idx = npz["well_trace_idx"]
    ref1 = npz["ref1"]
    ref_mask = npz["ref_mask"]

    fig = plt.figure(figsize=(14.5, 7.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1.0])

    sec_keys = [
        ("Uncomp", "D_obs"),
        ("ACI", "ACI"),
        ("ACI_2D", "ACI_2D"),
        ("PCDL_1D_US", "PCDL_1D_US"),
        ("PCDL_2D_StructNet_US", "PCDL_2D_StructNet_US"),
    ]
    vmax = float(np.percentile(np.abs(npz["D_obs"]), 98.5))
    for i, (mname, karr) in enumerate(sec_keys):
        ax = fig.add_subplot(gs[0, i])
        img = npz[karr]
        ax.imshow(img, cmap="seismic", aspect="auto", vmin=-vmax, vmax=vmax, extent=[1, img.shape[1], tw[-1], tw[0]])
        ax.plot(well_idx + 1, tw, color="lime", lw=1.1, ls="--", alpha=0.85)
        m = e4["methods"][mname]
        ax.set_title(f"{mname}\nL0={m['well_L0']:+.3f}, coh={m['lat_coh_deep']:.3f}", fontsize=8.3)
        ax.set_xlabel("Trace")
        if i == 0:
            ax.set_ylabel("TWT (s)")
        ax.grid(False)

    # Bottom left (3 cols): Blind well tie over w1 window (2.08-2.95 s)
    ax_w = fig.add_subplot(gs[1, :3])
    t_idx = np.arange(len(tw))
    ref_norm = ref1[ref_mask] / max(float(np.std(ref1[ref_mask])), 1e-12)
    tw_m = tw[ref_mask]
    for off, (mname, karr, col) in zip(
        [6.0, 3.0, 0.0, -3.0],
        [
            ("Uncomp", "D_obs", C_GRAY),
            ("ACI", "ACI", C_YELLOW),
            ("PCDL_1D_US", "PCDL_1D_US", C_ORANGE),
            ("PCDL_2D_StructNet_US", "PCDL_2D_StructNet_US", C_BLUE),
        ],
    ):
        tr = npz[karr][t_idx, well_idx][ref_mask]
        tr = tr / max(float(np.std(tr)), 1e-12)
        m = e4["methods"][mname]
        ax_w.plot(tw_m, ref_norm + off, color=C_BLACK, lw=0.9, alpha=0.65, label="Well F-11A Synth" if off == 6.0 else None)
        ax_w.plot(tw_m, tr + off, color=col, lw=1.05, label=f"{mname} (L0={m['well_L0']:+.3f}, max={m['well_max_r']:+.3f}@{m['well_lag_ms']:+.0f}ms)")
    ax_w.set_xlabel("TWT (s)")
    ax_w.set_ylabel("Normalized Amplitude (offset)")
    ax_w.set_title("Blind Well F-11A Tie (2.08-2.95 s, Zero-Label Unsupervised)")
    ax_w.legend(loc="upper right", fontsize=7.3)

    # Bottom right (2 cols): Deep window (2.0-3.0 s) amplitude spectra
    ax_s = fig.add_subplot(gs[1, 3:])
    deep = slice(int(np.searchsorted(tw, 2.0)), len(tw))
    for mname, karr, col, ls in [
        ("Uncomp", "D_obs", C_GRAY, ":"),
        ("ACI", "ACI", C_YELLOW, "-"),
        ("ACI_2D", "ACI_2D", C_SKY, "-"),
        ("PCDL_1D_US", "PCDL_1D_US", C_ORANGE, "-"),
        ("PCDL_2D_StructNet_US", "PCDL_2D_StructNet_US", C_BLUE, "-"),
    ]:
        f, sp = _norm_amp_spec(npz[karr][deep], dt=0.004, nfft=1024)
        ax_s.plot(f, sp, color=col, ls=ls, lw=1.3, label=mname)
    ax_s.axvspan(65.0, 120.0, color="#ffcccc", alpha=0.25, label="Out-of-Band (65-120 Hz)")
    ax_s.set_xlabel("Frequency (Hz)")
    ax_s.set_ylabel("Normalized Amplitude")
    ax_s.set_title("Volve Deep Window (2.0-3.0 s) Spectra")
    ax_s.legend(fontsize=7.3)

    fig.suptitle("Experiment E4: Real North Sea Volve F-11A Curtain (Zero-Leakage Unsupervised)", fontsize=11, y=0.995)
    plt.tight_layout()
    plt.savefig(FIG / "fig5_e4_volve_field.png")
    plt.close(fig)


def main():
    make_fig1_e1()
    make_fig2_e2_sections()
    make_fig3_e2_ablation_and_spectra()
    make_fig4_e3_stress()
    make_fig5_e4_volve()
    print("[FIGS] Generated all figures successfully.")


if __name__ == "__main__":
    main()
