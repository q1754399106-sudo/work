"""Generate v2 publication-ready figures directly from raw JSON & NPZ outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 180, "savefig.dpi": 220, "axes.grid": True, "grid.alpha": 0.25})
C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_SKY, C_YELLOW, C_GRAY, C_BLACK = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#555555", "#111111"


def _spec(x: np.ndarray, dt: float, nfft: int = 2048):
    if x.ndim == 1:
        x = x[:, None]
    w = np.hanning(x.shape[0])[:, None]
    sp = np.mean(np.abs(np.fft.rfft(x * w, n=nfft, axis=0)), axis=1)
    return np.fft.rfftfreq(nfft, d=dt), sp / max(float(np.max(sp)), 1e-20)


def make_fig1():
    e1 = json.loads((RES / "e1_v2.json").read_text(encoding="utf-8"))
    qs = [400, 200, 100, 50, 25]
    x = np.arange(len(qs))
    w = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, rk, title in [(axes[0], "noise_free", "(a) v2 E1 Noise-Free (T-Weighted Parity)"), (axes[1], "noisy_15db", "(b) v2 E1 15 dB Auto-Calibrated lam_l1")]:
        for i, (m, col, lb) in enumerate([("ACS", C_SKY, "ACS"), ("ACI_1D_Tw_Unsup", C_YELLOW, "ACI_1D_Tw (Unsup)"), ("PCDL_1D_US", C_BLUE, "PCDL_1D_US (Auto)")]):
            vals = [e1[rk][f"Q={q}"][m]["snr"] for q in qs]
            ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="black", lw=0.5, label=lb)
        ax.set_xticks(x); ax.set_xticklabels([f"Q={q}" for q in qs])
        ax.set_ylabel("SNR (dB)"); ax.set_title(title); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "fig1_v2_e1.png"); plt.close(fig)


def make_fig2():
    e2 = json.loads((RES / "e2_v2.json").read_text(encoding="utf-8"))
    m15, m05 = e2["e2a_15db"]["methods"], e2["e2b_5db"]["methods"]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))

    keys = [
        ("ACI_1D_Tw_Unsup", "ACI1D\nTw"),
        ("ACI_2D_Tw_Unsup", "ACI2D\nTw"),
        ("ACI_2D_Dip_Tw_Unsup", "ACIDip\nTw"),
        ("ACI_2D_Dip_Tw_Oracle", "ACIDip\nOracle"),
        ("PCDL_1D_LSTM_US", "1D\nLSTM"),
        ("PCDL_1D_MatchedResBiGRU_US", "1D\nMatch"),
        ("PCDL_2D_IsoSmooth_v2_US", "2D\nIso"),
        ("PCDL_2D_StructNet_v2_US", "2D\nStruct"),
        ("PCDL_2D_DipWarpNet_US", "2D\nDipWarp"),
        ("PCDL_2D_DipWarpNet_SS", "DipWarp\nSS"),
    ]
    x = np.arange(len(keys))
    for ax, reg_m, ttl in [(axes[0, 0], m15, "(a) Marmousi-II 15 dB: Blind Full & Deep (3-seed mean±std)"), (axes[0, 1], m05, "(b) Marmousi-II 5 dB: Blind Full & Deep (3-seed mean±std)")]:
        vb = [reg_m[k]["snr_blind"] for k, _ in keys]
        eb = [reg_m[k].get("snr_blind_std", 0.0) for k, _ in keys]
        vd = [reg_m[k]["snr_deep"] for k, _ in keys]
        ed = [reg_m[k].get("snr_deep_std", 0.0) for k, _ in keys]
        ax.bar(x - 0.19, vb, yerr=eb, width=0.38, capsize=2.5, color=C_BLUE, edgecolor="black", lw=0.4, label="Blind 697 Full")
        ax.bar(x + 0.19, vd, yerr=ed, width=0.38, capsize=2.5, color=C_ORANGE, edgecolor="black", lw=0.4, label="Deep (600-1200ms)")
        ax.set_xticks(x); ax.set_xticklabels([lb for _, lb in keys], fontsize=7.5)
        ax.set_ylabel("SNR (dB)"); ax.set_title(ttl); ax.legend(fontsize=7.8)

    for ax, reg_m, ttl in [(axes[1, 0], m15, "(c) 15 dB Fault/Steep-Dip Core vs Gentle Flank"), (axes[1, 1], m05, "(d) 5 dB Fault/Steep-Dip Core vs Gentle Flank")]:
        vf = [reg_m[k]["snr_fault"] for k, _ in keys]
        ef = [reg_m[k].get("snr_fault_std", 0.0) for k, _ in keys]
        vg = [reg_m[k]["snr_gentle"] for k, _ in keys]
        eg = [reg_m[k].get("snr_gentle_std", 0.0) for k, _ in keys]
        ax.bar(x - 0.19, vf, yerr=ef, width=0.38, capsize=2.5, color=C_PURPLE, edgecolor="black", lw=0.4, label="Fault/Steep-Dip Core")
        ax.bar(x + 0.19, vg, yerr=eg, width=0.38, capsize=2.5, color=C_GREEN, edgecolor="black", lw=0.4, label="Gentle Flank")
        ax.set_xticks(x); ax.set_xticklabels([lb for _, lb in keys], fontsize=7.5)
        ax.set_ylabel("SNR (dB)"); ax.set_title(ttl); ax.legend(fontsize=7.8)

    plt.tight_layout(); plt.savefig(FIG / "fig2_v2_e2_fair_comparison.png"); plt.close(fig)


def make_fig3():
    e3 = json.loads((RES / "e3_v2.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    qs = [40, 45, 50, 55, 60]
    ax = axes[0]
    for m, col, mk in [
        ("ACI_1D_Tw_Unsup", C_YELLOW, "^--"),
        ("ACI_2D_Dip_Tw_Unsup", C_SKY, "v--"),
        ("PCDL_1D_MatchedResBiGRU_US", C_GRAY, "o:"),
        ("PCDL_2D_StructNet_v2_US", C_ORANGE, "s-"),
        ("PCDL_2D_DipWarpNet_US", C_BLUE, "D-"),
        ("PCDL_2D_DipWarpNet_UQ_US", C_GREEN, "P-"),
    ]:
        ax.plot(qs, [e3["e3b_q_error"][f"Q={q}"][m]["snr_blind"] for q in qs], mk, color=col, lw=1.6, label=m)
    ax.axvline(50, color=C_BLACK, ls=":", lw=0.9)
    ax.set_xlabel("Assumed Q (True Q=50)"); ax.set_ylabel("Blind SNR (dB)")
    ax.set_title("(a) v2 E3b Q-Error Robustness & 3-Point UQ Ablation"); ax.legend(fontsize=7.2)

    ax = axes[1]
    vq = e3["e3c_var_q"]
    items = [
        ("ACI_1D_Tw_ConstQ_Mismatch", "ACI1D\nConstQ"),
        ("ACI_2D_Dip_Tw_ConstQ_Mismatch", "ACIDip\nConstQ"),
        ("PCDL_2D_DipWarpNet_US_ConstQ_Mismatch", "DipWarp\nConstQ"),
        ("ACI_1D_Tw_ExactVarQ", "ACI1D\nVarQ"),
        ("ACI_2D_Dip_Tw_ExactVarQ", "ACIDip\nVarQ"),
        ("PCDL_1D_MatchedResBiGRU_US_ExactVarQ", "1DMatch\nVarQ"),
        ("PCDL_2D_StructNet_v2_US_ExactVarQ", "Struct\nVarQ"),
        ("PCDL_2D_DipWarpNet_US_ExactVarQ", "DipWarp\nVarQ"),
    ]
    cols = [C_YELLOW, C_SKY, C_BLUE, C_YELLOW, C_SKY, C_GRAY, C_ORANGE, C_GREEN]
    ax.bar(np.arange(len(items)), [vq[k]["snr_blind"] for k, _ in items], color=cols, edgecolor="black", lw=0.5)
    ax.set_xticks(np.arange(len(items))); ax.set_xticklabels([lb for _, lb in items], fontsize=7.5)
    ax.set_ylabel("Blind SNR (dB)"); ax.set_title("(b) v2 E3c Varying Q(t,x) with T-Weighted Classical Parity")
    plt.tight_layout(); plt.savefig(FIG / "fig3_v2_e3_qerr_uq_varq.png"); plt.close(fig)


def make_fig4():
    e4 = json.loads((RES / "e4_v2.json").read_text(encoding="utf-8"))
    npz = np.load(RES / "e4_v2_plot_data.npz")
    tw, widx, ref1, rmask = npz["tw"], npz["well_trace_idx"], npz["ref1"], npz["ref_mask"]
    fig = plt.figure(figsize=(14.5, 7.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1.0])
    vmax = float(np.percentile(np.abs(npz["D_obs"]), 98.5))
    for i, (mname, karr) in enumerate([("Uncomp", "D_obs"), ("ACI_1D_Tw_Unsup", "ACI_1D_Tw_Unsup"), ("ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup"), ("PCDL_1D_MatchedResBiGRU_US", "PCDL_1D_MatchedResBiGRU_US"), ("PCDL_2D_DipWarpNet_US", "PCDL_2D_DipWarpNet_US")]):
        ax = fig.add_subplot(gs[0, i])
        img = npz[karr]
        ax.imshow(img, cmap="seismic", aspect="auto", vmin=-vmax, vmax=vmax, extent=[1, img.shape[1], tw[-1], tw[0]])
        ax.plot(widx + 1, tw, color="lime", lw=1.1, ls="--", alpha=0.85)
        m = e4["methods"][mname]
        ax.set_title(f"{mname.replace('PCDL_','').replace('_Unsup','')}\nL0={m['well_L0']:+.3f} OOB={m['oob_growth_vs_obs']:.2f}x", fontsize=8.0)
        ax.set_xlabel("Trace"); ax.grid(False)
        if i == 0:
            ax.set_ylabel("TWT (s)")

    ax_w = fig.add_subplot(gs[1, :3])
    t_idx = np.arange(len(tw))
    rn = ref1[rmask] / max(float(np.std(ref1[rmask])), 1e-12)
    tw_m = tw[rmask]
    for off, (mname, karr, col) in zip([6.0, 3.0, 0.0, -3.0], [("Uncomp", "D_obs", C_GRAY), ("ACI_1D_Tw_Unsup", "ACI_1D_Tw_Unsup", C_YELLOW), ("ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", C_SKY), ("PCDL_2D_DipWarpNet_US", "PCDL_2D_DipWarpNet_US", C_BLUE)]):
        tr = npz[karr][t_idx, widx][rmask]
        tr = tr / max(float(np.std(tr)), 1e-12)
        m = e4["methods"][mname]
        ax_w.plot(tw_m, rn + off, color=C_BLACK, lw=0.85, alpha=0.65, label="Well F-11A Synth" if off == 6.0 else None)
        ax_w.plot(tw_m, tr + off, color=col, lw=1.05, label=f"{mname} (L0={m['well_L0']:+.3f}, {m['well_lag_ms']:+.0f}ms)")
    ax_w.set_xlabel("TWT (s)"); ax_w.set_ylabel("Normalized Amp (offset)")
    ax_w.set_ylim(-8.0, 12.2)
    ax_w.set_title(f"v2 Blind Well F-11A Tie (f_ref={e4['f_ref_dom_hz']:.1f} Hz, Zero Labels)"); ax_w.legend(loc="upper right", fontsize=7.0, ncol=2)

    ax_s = fig.add_subplot(gs[1, 3:])
    deep = slice(int(np.searchsorted(tw, 2.0)), len(tw))
    for mname, karr, col, ls in [("Uncomp", "D_obs", C_GRAY, ":"), ("ACI_1D_Tw_Unsup", "ACI_1D_Tw_Unsup", C_YELLOW, "-"), ("ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", C_SKY, "-"), ("PCDL_1D_MatchedResBiGRU_US", "PCDL_1D_MatchedResBiGRU_US", C_ORANGE, "-"), ("PCDL_2D_DipWarpNet_US", "PCDL_2D_DipWarpNet_US", C_BLUE, "-")]:
        f, sp = _spec(npz[karr][deep], dt=0.004, nfft=1024)
        ax_s.plot(f, sp, color=col, ls=ls, lw=1.3, label=mname.replace("PCDL_", ""))
    ax_s.axvline(e4["f_max_coh_hz"], color=C_PURPLE, ls="--", lw=1.0, label=f"f_max={e4['f_max_coh_hz']:.0f}Hz")
    ax_s.axvspan(65.0, 120.0, color="#ffcccc", alpha=0.25)
    ax_s.set_xlabel("Frequency (Hz)"); ax_s.set_ylabel("Normalized Amp")
    ax_s.set_title("v2 Volve Deep Window (2.0-3.0 s) Spectra"); ax_s.legend(fontsize=7.0)
    plt.tight_layout(); plt.savefig(FIG / "fig4_v2_e4_volve.png"); plt.close(fig)


if __name__ == "__main__":
    make_fig1(); make_fig2(); make_fig3(); make_fig4()
    print("[v2 FIGS] Generated all 4 v2 figures successfully.")
