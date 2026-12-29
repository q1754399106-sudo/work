"""Generate 4 publication-grade figures for the 4x4 Temporal x Lateral Combo Search."""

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

T_KEYS = ("T1_OrigLSTM", "T2_ResBiGRU_NoLN", "T3_TCN_FiLM_NoLN", "T4_UnrolledProx")
T_LABELS = ("T1: OrigLSTM", "T2: ResBiGRU\n(NoLN)", "T3: TCN+FiLM\n(NoLN)", "T4: Unrolled\nHQS-Prox")
X_KEYS = ("X0_None_1D", "X1_CNN_NoLN", "X2_Bilateral", "X3_LocalAttn")
X_LABELS = ("X0: 1D None", "X1: CNN\n(NoLN)", "X2: Bilateral\n(Convex)", "X3: LocalAttn\n(Preserve-V)")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 180, "savefig.dpi": 220, "axes.grid": True, "grid.alpha": 0.25})
C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_SKY, C_YELLOW, C_GRAY, C_BLACK = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#555555", "#111111"


def _short(cid: str) -> str:
    if "__" not in cid:
        return cid.replace("_Unsup", "").replace("_Tw", "\nTw")
    tk, xk = cid.split("__")
    return f"{tk.split('_')[0]}+{xk.split('_')[0]}\n{tk.split('_')[1][:6]}"


def _spec(x: np.ndarray, dt: float, nfft: int = 1024):
    w = np.hanning(x.shape[0])[:, None]
    sp = np.mean(np.abs(np.fft.rfft(x * w, n=nfft, axis=0)), axis=1)
    return np.fft.rfftfreq(nfft, d=dt), sp / max(float(np.max(sp)), 1e-20)


def make_fig1(s1: dict):
    """4x4 Heatmaps: 15 dB Blind SNR, 5 dB Blind SNR, 5 dB Fault SNR, Volve OOB growth (annotated with L0)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    panels = [
        (axes[0, 0], "marmousi_15db", "snr_blind", f"(a) Stage 1: Marmousi 15 dB Blind SNR (ACI_1D_Tw={s1['marmousi_15db']['classical']['ACI_1D_Tw_Unsup']['snr_blind']:.2f})", "viridis", ".2f", False),
        (axes[0, 1], "marmousi_5db", "snr_blind", f"(b) Stage 1: Marmousi 5 dB Blind SNR (ACI_2D_Tw={s1['marmousi_5db']['classical']['ACI_2D_Tw_Unsup']['snr_blind']:.2f})", "viridis", ".2f", False),
        (axes[1, 0], "marmousi_5db", "snr_fault", f"(c) Stage 1: Marmousi 5 dB Fault-Core SNR (ACI_1D_Tw={s1['marmousi_5db']['classical']['ACI_1D_Tw_Unsup']['snr_fault']:.2f})", "magma", ".2f", False),
        (axes[1, 1], "volve_e4", "oob_growth_vs_obs", "(d) Stage 1: Volve Field OOB Growth (x, lower better) & L0", "RdYlGn_r", ".2f", True),
    ]
    for ax, reg, key, title, cmap, fmt, is_volve in panels:
        mat = np.zeros((4, 4))
        for i, tk in enumerate(T_KEYS):
            for j, xk in enumerate(X_KEYS):
                mat[i, j] = float(s1[reg]["combos"][f"{tk}__{xk}"][key])
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.5 if is_volve else None, vmax=min(float(np.max(mat)), 5.0) if is_volve else None)
        ax.set_xticks(range(4)); ax.set_xticklabels(X_LABELS, fontsize=8.2)
        ax.set_yticks(range(4)); ax.set_yticklabels(T_LABELS, fontsize=8.2)
        ax.set_title(title, fontsize=9.2); ax.grid(False)
        mid = 0.5 * (float(np.min(mat)) + (min(float(np.max(mat)), 5.0) if is_volve else float(np.max(mat))))
        for i, tk in enumerate(T_KEYS):
            for j, xk in enumerate(X_KEYS):
                v = mat[i, j]
                if is_volve:
                    l0 = s1["volve_e4"]["combos"][f"{tk}__{xk}"]["well_L0"]
                    lag = s1["volve_e4"]["combos"][f"{tk}__{xk}"]["well_lag_ms"]
                    txt = f"{v:.2f}x\nL0={l0:+.3f}\n({lag:+.0f}ms)"
                    col = "black" if v < 3.0 else "white"
                else:
                    txt = f"{v:{fmt}}"
                    col = "white" if v < mid else "black"
                ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=8.0, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.savefig(FIG / "fig1_stage1_4x4_heatmaps.png"); plt.close(fig)


def make_fig2(s1: dict, s2: dict):
    """Stage 2 3-seed finalists vs classical T-weighted baselines (15 dB & 5 dB: Blind, Deep, Fault, Gentle)."""
    cl15, cl05 = s1["marmousi_15db"]["classical"], s1["marmousi_5db"]["classical"]
    f15, f05 = s2["marmousi_15db"]["finalists"], s2["marmousi_5db"]["finalists"]
    cl_keys = ["ACI_1D_Tw_Unsup", "ACI_2D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle"]
    all_keys = cl_keys + list(s2["promoted_ids"])
    x = np.arange(len(all_keys))
    labels = [_short(k) for k in all_keys]

    def _get(reg_cl, reg_f, k, mk):
        d = reg_cl[k] if k in reg_cl else reg_f[k]
        return float(d[mk]), float(d.get(f"{mk}_std", 0.0))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    for ax, rcl, rf, ttl in [(axes[0, 0], cl15, f15, "(a) Stage 2 (3-Seed): Marmousi 15 dB Blind & Deep"), (axes[0, 1], cl05, f05, "(b) Stage 2 (3-Seed): Marmousi 5 dB Blind & Deep")]:
        vb, eb = zip(*[_get(rcl, rf, k, "snr_blind") for k in all_keys])
        vd, ed = zip(*[_get(rcl, rf, k, "snr_deep") for k in all_keys])
        ax.bar(x - 0.19, vb, yerr=eb, width=0.38, capsize=2.5, color=C_BLUE, edgecolor="black", lw=0.4, label="Blind 697 Full")
        ax.bar(x + 0.19, vd, yerr=ed, width=0.38, capsize=2.5, color=C_ORANGE, edgecolor="black", lw=0.4, label="Deep (600-1200ms)")
        ax.axvline(len(cl_keys) - 0.5, color=C_BLACK, ls="--", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5); ax.set_ylabel("SNR (dB)"); ax.set_title(ttl); ax.legend(fontsize=7.8)

    for ax, rcl, rf, ttl in [(axes[1, 0], cl15, f15, "(c) Stage 2 (3-Seed): 15 dB Fault Core vs Gentle Flank"), (axes[1, 1], cl05, f05, "(d) Stage 2 (3-Seed): 5 dB Fault Core vs Gentle Flank")]:
        vf, ef = zip(*[_get(rcl, rf, k, "snr_fault") for k in all_keys])
        vg, eg = zip(*[_get(rcl, rf, k, "snr_gentle") for k in all_keys])
        ax.bar(x - 0.19, vf, yerr=ef, width=0.38, capsize=2.5, color=C_PURPLE, edgecolor="black", lw=0.4, label="Fault/Steep-Dip Core")
        ax.bar(x + 0.19, vg, yerr=eg, width=0.38, capsize=2.5, color=C_GREEN, edgecolor="black", lw=0.4, label="Gentle Flank")
        ax.axvline(len(cl_keys) - 0.5, color=C_BLACK, ls="--", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5); ax.set_ylabel("SNR (dB)"); ax.set_title(ttl); ax.legend(fontsize=7.8)

    plt.tight_layout(); plt.savefig(FIG / "fig2_stage2_3seed_comparison.png"); plt.close(fig)


def make_fig3(s2: dict):
    """Stage 2 Stress Tests (E3b Q-error + E3c VarQ) & Ablations (+lam_lat, +SS)."""
    st = s2["stress"]
    sids = st["stress_ids"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # (a) Q-error
    ax = axes[0]
    qs = [40, 45, 50, 55, 60]
    ax.plot(qs, [st["q_error"][f"Q={q}"]["ACI_1D_Tw_Unsup"]["snr_blind"] for q in qs], "^--", color=C_YELLOW, lw=1.6, label="ACI_1D_Tw_Unsup")
    ax.plot(qs, [st["q_error"][f"Q={q}"]["ACI_2D_Dip_Tw_Unsup"]["snr_blind"] for q in qs], "v--", color=C_SKY, lw=1.6, label="ACI_2D_Dip_Tw_Unsup")
    cols = [C_BLUE, C_GREEN, C_ORANGE, C_PURPLE, C_GRAY]
    mks = ["o-", "s-", "D-", "P-", "X-"]
    for i, cid in enumerate(sids):
        ax.plot(qs, [st["q_error"][f"Q={q}"][cid]["snr_blind"] for q in qs], mks[i % len(mks)], color=cols[i % len(cols)], lw=1.6, label=cid.replace("__", "+"))
    ax.axvline(50, color=C_BLACK, ls=":", lw=0.9)
    ax.set_xlabel("Assumed Q (True Q=50)"); ax.set_ylabel("Blind SNR (dB)"); ax.set_title("(a) E3b Q-Model Error Robustness"); ax.legend(fontsize=6.8)

    # (b) VarQ
    ax = axes[1]
    vq = st["var_q"]
    vk_list = ["ACI_1D_Tw_ExactVarQ", "ACI_2D_Dip_Tw_ExactVarQ"] + [f"{cid}__ExactVarQ" for cid in sids]
    v_labels = ["ACI1D\nVarQ", "ACIDip\nVarQ"] + [_short(cid) for cid in sids]
    v_cols = [C_YELLOW, C_SKY] + cols[: len(sids)]
    ax.bar(np.arange(len(vk_list)), [vq[k]["snr_blind"] for k in vk_list], color=v_cols, edgecolor="black", lw=0.5)
    ax.set_xticks(np.arange(len(vk_list))); ax.set_xticklabels(v_labels, fontsize=7.2)
    ax.set_ylabel("Blind SNR (dB)"); ax.set_title("(b) E3c Varying Q(t,x) ExactVarQ")

    # (c) Top-3 Ablations (+lam_lat, +SS vs base US) at 15 dB & 5 dB
    ax = axes[2]
    t3 = s2["top3_ids"]
    x = np.arange(len(t3))
    w = 0.25
    b15 = [s2["marmousi_15db"]["finalists"][c]["snr_blind"] for c in t3]
    l15 = [s2["marmousi_15db"]["ablations"][f"{c}__plus_lam_lat"]["snr_blind"] for c in t3]
    ss15 = [s2["marmousi_15db"]["ablations"][f"{c}__SS"]["snr_blind"] for c in t3]
    ax.bar(x - w, b15, width=w, color=C_BLUE, edgecolor="black", lw=0.4, label="US (lam_lat=0)")
    ax.bar(x, l15, width=w, color=C_ORANGE, edgecolor="black", lw=0.4, label="US (+lam_lat>0)")
    ax.bar(x + w, ss15, width=w, color=C_GREEN, edgecolor="black", lw=0.4, label="SS (1-trace label)")
    ax.set_xticks(x); ax.set_xticklabels([_short(c) for c in t3], fontsize=7.5)
    ax.set_ylim(0, max(ss15) * 1.24)
    ax.set_ylabel("15 dB Blind SNR (dB)"); ax.set_title("(c) Stage 2 Top-3 Ablations (15 dB)"); ax.legend(fontsize=7.2, loc="upper right")

    plt.tight_layout(); plt.savefig(FIG / "fig3_stage2_stress_ablations.png"); plt.close(fig)


def make_fig4(s1: dict, s2: dict):
    """Volve F-11A real-field comparison: Uncomp, Classical, and top 3 Stage 2 finalists."""
    npz = np.load(RES / "stage1_plot_data.npz")
    tw, widx, ref1, rmask = npz["v_tw"], npz["v_well_trace_idx"], npz["v_ref1"], npz["v_ref_mask"]
    clv = s1["volve_e4"]["classical"]
    fv = s2["volve_e4"]["finalists"]
    top_show = s2["top3_ids"][:3]

    fig = plt.figure(figsize=(14.5, 7.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1.0])
    vmax = float(np.percentile(np.abs(npz["v_D_obs"]), 98.5))
    panels = [("Uncomp", "v_D_obs", clv["Uncomp"]), ("ACI_2D_Dip_Tw_Unsup", "v_ACI_2D_Dip_Tw_Unsup", clv["ACI_2D_Dip_Tw_Unsup"])] + [
        (cid, f"v_{cid}", fv[cid]) for cid in top_show
    ]
    for i, (name, karr, m) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        img = npz[karr]
        ax.imshow(img, cmap="seismic", aspect="auto", vmin=-vmax, vmax=vmax, extent=[1, img.shape[1], tw[-1], tw[0]])
        ax.plot(widx + 1, tw, color="lime", lw=1.1, ls="--", alpha=0.85)
        ttl = name.replace("__", "+").replace("_Unsup", "")
        ax.set_title(f"{ttl[:22]}\nL0={m['well_L0']:+.3f} OOB={m['oob_growth_vs_obs']:.2f}x", fontsize=7.6)
        ax.set_xlabel("Trace"); ax.grid(False)
        if i == 0:
            ax.set_ylabel("TWT (s)")

    ax_w = fig.add_subplot(gs[1, :3])
    t_idx = np.arange(len(tw))
    rn = ref1[rmask] / max(float(np.std(ref1[rmask])), 1e-12)
    tw_m = tw[rmask]
    w_items = [("Uncomp", "v_D_obs", C_GRAY, clv["Uncomp"]), ("ACI_2D_Dip_Tw_Unsup", "v_ACI_2D_Dip_Tw_Unsup", C_SKY, clv["ACI_2D_Dip_Tw_Unsup"])] + [
        (cid, f"v_{cid}", col, fv[cid]) for cid, col in zip(top_show[:2], [C_BLUE, C_GREEN])
    ]
    for off, (name, karr, col, m) in zip([6.0, 3.0, 0.0, -3.0], w_items):
        tr = npz[karr][t_idx, widx][rmask]
        tr = tr / max(float(np.std(tr)), 1e-12)
        ax_w.plot(tw_m, rn + off, color=C_BLACK, lw=0.85, alpha=0.65, label="Well F-11A Synth" if off == 6.0 else None)
        ax_w.plot(tw_m, tr + off, color=col, lw=1.05, label=f"{name.replace('__','+')[:20]} (L0={m['well_L0']:+.3f}, {m['well_lag_ms']:+.0f}ms)")
    ax_w.set_ylim(-8.0, 12.2)
    ax_w.set_xlabel("TWT (s)"); ax_w.set_ylabel("Normalized Amp (offset)")
    ax_w.set_title(f"Volve F-11A Blind Well Tie (f_ref={s1['volve_e4']['f_ref_dom_hz']:.1f} Hz, Zero Labels)"); ax_w.legend(loc="upper right", fontsize=6.9, ncol=2)

    ax_s = fig.add_subplot(gs[1, 3:])
    deep = slice(int(np.searchsorted(tw, 2.0)), len(tw))
    for (name, karr, _), col, ls in zip(panels, [C_GRAY, C_SKY, C_BLUE, C_GREEN, C_ORANGE], [":", "-", "-", "-", "-"]):
        f, sp = _spec(npz[karr][deep], dt=0.004, nfft=1024)
        ax_s.plot(f, sp, color=col, ls=ls, lw=1.3, label=name.replace("__", "+")[:22])
    ax_s.axvline(s1["volve_e4"]["f_max_coh_hz"], color=C_PURPLE, ls="--", lw=1.0, label=f"f_max={s1['volve_e4']['f_max_coh_hz']:.0f}Hz")
    ax_s.axvspan(65.0, 120.0, color="#ffcccc", alpha=0.25)
    ax_s.set_xlabel("Frequency (Hz)"); ax_s.set_ylabel("Normalized Amp")
    ax_s.set_title("Volve Deep Window (2.0-3.0 s) Spectra"); ax_s.legend(fontsize=6.8)
    plt.tight_layout(); plt.savefig(FIG / "fig4_volve_field_comparison.png"); plt.close(fig)


def main():
    s1 = json.loads((RES / "stage1_screen.json").read_text(encoding="utf-8"))
    s2 = json.loads((RES / "stage2_confirm.json").read_text(encoding="utf-8"))
    make_fig1(s1)
    make_fig2(s1, s2)
    make_fig3(s2)
    make_fig4(s1, s2)
    print("[COMBO FIGS] Generated all 4 figures successfully.")


if __name__ == "__main__":
    main()
