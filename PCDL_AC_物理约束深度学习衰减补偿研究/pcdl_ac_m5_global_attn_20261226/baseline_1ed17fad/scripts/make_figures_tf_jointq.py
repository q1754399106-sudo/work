"""Generate 5 Publication-Ready 300-DPI Figures for Multi-Survey Joint Q(t,x) Transformer vs CNN Study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Clean colorblind-safe Okabe-Ito palette
COLORS = {
    "Uncomp": "#7F7F7F",
    "SpecRatio_ACI2D": "#A6761D",
    "Oracle_TrueQ_ACI2D": "#4D4D4D",
    "VSP_KnownQ_ACI2D": "#4D4D4D",
    "M1_LocalCNN": "#E69F00",
    "M2_MultiScaleUNet": "#0072B2",
    "M3_PureGlobalViT": "#009E73",
    "M4_HybridConvTrans": "#D55E00",
}
SHORT = {
    "Uncomp": "Uncomp",
    "SpecRatio_ACI2D": "LSR+ACI2D",
    "Oracle_TrueQ_ACI2D": "OracleQ+ACI2D",
    "M1_LocalCNN": "M1 LocalCNN",
    "M2_MultiScaleUNet": "M2 UNet",
    "M3_PureGlobalViT": "M3 PureViT",
    "M4_HybridConvTrans": "M4 HybridTF",
}

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def make_fig1_main_and_scaling(master: dict, classical: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    regs = ["T1a_White_5_15dB", "T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB"]
    reg_labels = ["T1a White\n(5-15 dB)", "T1b Colored+Corr\n(5-15 dB)", "T1c GasChimney\n+Colored", "T1d SevereNoise\n(0-5 dB)"]
    x = np.arange(len(regs))

    # (a) 1/Q (beta) RMSE across T1 regimes
    ax = axes[0, 0]
    m_list_q = ["SpecRatio_ACI2D", "M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"]
    w = 0.155
    for k, m in enumerate(m_list_q):
        vals, errs = [], []
        for r in regs:
            if m == "SpecRatio_ACI2D":
                vals.append(classical["test_id"][m]["by_regime"][r]["beta_rmse"])
                errs.append(0.0)
            else:
                d = master["main_1200_detail"][m]["test_id_by_regime"][r]
                vals.append(d["beta_rmse"])
                errs.append(d.get("beta_rmse_seed_std", 0.0))
        ax.bar(x + (k - 2) * w, vals, w, yerr=errs, capsize=2, label=SHORT[m], color=COLORS[m], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylabel(r"$\beta = 100/Q$ RMSE (lower is better)")
    ax.set_title("(a) Unknown $Q(t,x)$ Inversion Accuracy Across T1 Regimes ($N_{train}=1200$, 3 seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False, loc="upper left")

    # (b) Waveform SNR across T1 regimes
    ax = axes[0, 1]
    m_list_d = ["SpecRatio_ACI2D", "Oracle_TrueQ_ACI2D", "M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"]
    w = 0.13
    for k, m in enumerate(m_list_d):
        vals, errs = [], []
        for r in regs:
            if m in ("SpecRatio_ACI2D", "Oracle_TrueQ_ACI2D"):
                vals.append(classical["test_id"][m]["by_regime"][r]["snr_full"])
                errs.append(0.0)
            else:
                d = master["main_1200_detail"][m]["test_id_by_regime"][r]
                vals.append(d["snr_full"])
                errs.append(d.get("snr_full_seed_std", 0.0))
        ax.bar(x + (k - 2.5) * w, vals, w, yerr=errs, capsize=2, label=SHORT[m], color=COLORS[m], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylabel("Compensated Waveform SNR (dB, higher is better)")
    ax.set_title("(b) Joint Attenuation Compensation SNR Across T1 Regimes (3 seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False, loc="upper right")

    # (c) Data-scale curve: beta_RMSE vs N_train
    ax = axes[1, 0]
    ns = [60, 240, 1200]
    for m in ("M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"):
        ys = [master["scale_summary"][f"N{n}"][m]["test_id"]["beta_rmse"] for n in ns]
        es = [master["scale_summary"][f"N{n}"][m]["test_id"].get("beta_rmse_seed_std", 0.0) for n in ns]
        ax.errorbar(ns, ys, yerr=es, marker="o", lw=2.0, capsize=3, color=COLORS[m], label=SHORT[m])
    ax.axhline(classical["test_id"]["SpecRatio_ACI2D"]["overall"]["beta_rmse"], color=COLORS["SpecRatio_ACI2D"], ls="--", lw=1.2, label="LSR Classical")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(["60", "240", "1200"])
    ax.set_xlabel("Training Sections $N_{train}$ (Multi-Survey Scale)")
    ax.set_ylabel(r"Test T1 $\beta=100/Q$ RMSE")
    ax.set_title("(c) Data-Scale Scaling Law: Unknown $Q(t,x)$ Inversion")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    # (d) Data-scale curve: SNR vs N_train
    ax = axes[1, 1]
    for m in ("M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"):
        ys = [master["scale_summary"][f"N{n}"][m]["test_id"]["snr_full"] for n in ns]
        es = [master["scale_summary"][f"N{n}"][m]["test_id"].get("snr_full_seed_std", 0.0) for n in ns]
        ax.errorbar(ns, ys, yerr=es, marker="s", lw=2.0, capsize=3, color=COLORS[m], label=SHORT[m])
    ax.axhline(classical["test_id"]["Oracle_TrueQ_ACI2D"]["overall"]["snr_full"], color=COLORS["Oracle_TrueQ_ACI2D"], ls="--", lw=1.2, label="OracleQ+ACI2D")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(["60", "240", "1200"])
    ax.set_xlabel("Training Sections $N_{train}$ (Multi-Survey Scale)")
    ax.set_ylabel("Test T1 Waveform SNR (dB)")
    ax.set_title("(d) Data-Scale Scaling Law: Joint Attenuation Compensation")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="lower right")

    fig.savefig(FIGS / "fig1_main_comparison_and_scaling.png", dpi=300)
    plt.close(fig)


def make_fig2_sections(vis: dict) -> None:
    fig, axes = plt.subplots(3, 6, figsize=(16.0, 9.2), constrained_layout=True)
    extent = [0, 128, 1.024, 0.0]

    # Row 0: T1c GasChimney beta = 100/Q (True vs LSR vs M1..M4)
    q_panels = [
        ("True 100/Q (T1c Chimney)", vis["chimney_beta"]),
        ("LSR Classical", vis["chimney_lsr_beta"]),
        ("M1 LocalCNN", vis["chimney_M1_LocalCNN_beta"]),
        ("M2 MultiScaleUNet", vis["chimney_M2_MultiScaleUNet_beta"]),
        ("M3 PureGlobalViT", vis["chimney_M3_PureGlobalViT_beta"]),
        ("M4 HybridConvTrans", vis["chimney_M4_HybridConvTrans_beta"]),
    ]
    vmin_b = float(min(np.percentile(vis["chimney_beta"], 1), 0.7))
    vmax_b = float(max(np.percentile(vis["chimney_beta"], 99), 4.2))
    for j, (title, arr) in enumerate(q_panels):
        im = axes[0, j].imshow(arr, aspect="auto", extent=extent, cmap="inferno", vmin=vmin_b, vmax=vmax_b)
        axes[0, j].set_title(title, fontsize=9)
        if j == 0:
            axes[0, j].set_ylabel("Time (s)\n[T1c $100/Q$]")
        else:
            axes[0, j].set_yticklabels([])
        if j == 5:
            fig.colorbar(im, ax=axes[0, j], fraction=0.046, pad=0.02, label=r"$100/Q$")

    # Row 1: T1c GasChimney Compensated Waveform (Obs, Truth, M1..M4)
    vmax_w = float(np.percentile(np.abs(vis["chimney_sta"]), 99))
    w_panels = [
        ("Observed Y (Colored)", vis["chimney_obs"]),
        ("Ground Truth D_sta", vis["chimney_sta"]),
        ("M1 LocalCNN D_hat", vis["chimney_M1_LocalCNN_d"]),
        ("M2 UNet D_hat", vis["chimney_M2_MultiScaleUNet_d"]),
        ("M3 PureViT D_hat", vis["chimney_M3_PureGlobalViT_d"]),
        ("M4 HybridTF D_hat", vis["chimney_M4_HybridConvTrans_d"]),
    ]
    for j, (title, arr) in enumerate(w_panels):
        axes[1, j].imshow(arr, aspect="auto", extent=extent, cmap="seismic", vmin=-vmax_w, vmax=vmax_w)
        axes[1, j].set_title(title, fontsize=9)
        if j == 0:
            axes[1, j].set_ylabel("Time (s)\n[T1c Waveform]")
        else:
            axes[1, j].set_yticklabels([])

    # Row 2: Unseen OOD Marmousi-II ColoredCoh (Obs, True 100/Q, M1..M4 100/Q)
    m_panels = [
        ("Marmousi-II OOD Y", vis["marm_obs"], "seismic"),
        ("Marmousi-II True 100/Q", vis["marm_beta"], "inferno"),
        ("M1 LocalCNN (OOD)", vis["marm_M1_LocalCNN_beta"], "inferno"),
        ("M2 UNet (OOD)", vis["marm_M2_MultiScaleUNet_beta"], "inferno"),
        ("M3 PureViT (OOD)", vis["marm_M3_PureGlobalViT_beta"], "inferno"),
        ("M4 HybridTF (OOD)", vis["marm_M4_HybridConvTrans_beta"], "inferno"),
    ]
    vmax_mw = float(np.percentile(np.abs(vis["marm_obs"]), 99))
    for j, (title, arr, cmap) in enumerate(m_panels):
        if cmap == "seismic":
            axes[2, j].imshow(arr, aspect="auto", extent=extent, cmap=cmap, vmin=-vmax_mw, vmax=vmax_mw)
        else:
            im2 = axes[2, j].imshow(arr, aspect="auto", extent=extent, cmap=cmap, vmin=vmin_b, vmax=vmax_b)
            if j == 5:
                fig.colorbar(im2, ax=axes[2, j], fraction=0.046, pad=0.02, label=r"$100/Q$")
        axes[2, j].set_title(title, fontsize=9)
        axes[2, j].set_xlabel("Trace index")
        if j == 0:
            axes[2, j].set_ylabel("Time (s)\n[Marmousi-II OOD]")
        else:
            axes[2, j].set_yticklabels([])

    fig.savefig(FIGS / "fig2_gas_chimney_and_ood_sections.png", dpi=300)
    plt.close(fig)


def make_fig3_ood_zic_ablations(master: dict, classical: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    # (a) OOD & ZIC beta_RMSE comparison
    ax = axes[0, 0]
    suites = [
        ("Marmousi-II\nOOD (N=20)", "test_ood_marmousi2", "test_ood_marmousi2_overall"),
        ("Viking Graben\nOOD (N=32)", "test_ood_viking", "test_ood_viking_overall"),
        ("3-Mech GSLS\nZIC (N=30)", "test_zic_gsls", "test_zic_gsls_overall"),
        ("P1 Wavelet-Q\nAmbiguity (N=40)", "probe_p1_ambiguity", "probe_p1_overall"),
    ]
    x = np.arange(len(suites))
    w = 0.155
    for k, m in enumerate(["SpecRatio_ACI2D", "M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"]):
        vals = []
        for _, ckey, mkey in suites:
            if m == "SpecRatio_ACI2D":
                vals.append(classical[ckey][m]["overall"]["beta_rmse"])
            else:
                vals.append(master["main_1200_detail"][m][mkey]["beta_rmse"])
        ax.bar(x + (k - 2) * w, vals, w, label=SHORT[m], color=COLORS[m], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in suites])
    ax.set_ylabel(r"$\beta=100/Q$ RMSE (lower is better)")
    ax.set_title("(a) Zero-Shot OOD, Zero-Inverse-Crime (GSLS), & Wavelet-Q Ambiguity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False, loc="upper left")

    # (b) OOD & ZIC Waveform SNR comparison
    ax = axes[0, 1]
    for k, m in enumerate(["SpecRatio_ACI2D", "Oracle_TrueQ_ACI2D", "M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"]):
        vals = []
        for _, ckey, mkey in suites:
            if m in ("SpecRatio_ACI2D", "Oracle_TrueQ_ACI2D"):
                vals.append(classical[ckey][m]["overall"]["snr_full"])
            else:
                vals.append(master["main_1200_detail"][m][mkey]["snr_full"])
        ax.bar(x + (k - 2.5) * 0.13, vals, 0.13, label=SHORT[m], color=COLORS[m], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in suites])
    ax.set_ylabel("Compensated Waveform SNR (dB)")
    ax.set_title("(b) Zero-Shot Waveform SNR on OOD, GSLS ZIC, & Ambiguity Probe")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False, loc="upper right")

    # (c) Physics-Coupled Plug-in (Neural Q_hat -> ACI2D) vs Direct D_hat
    ax = axes[1, 0]
    plugin = master["plugin_summary"]
    ptags = [("T1c_GasChimney", "T1c Chimney"), ("T2a_Marmousi2", "T2a Marmousi2"), ("T3a_GSLS", "T3a GSLS")]
    xp = np.arange(len(ptags))
    m_plug = ["SpecRatio_ACI2D", "Oracle_TrueQ_ACI2D", "M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"]
    for k, m in enumerate(m_plug):
        vals = []
        for pt, _ in ptags:
            if m in ("SpecRatio_ACI2D", "Oracle_TrueQ_ACI2D"):
                if pt == "T1c_GasChimney":
                    vals.append(classical["test_id"][m]["by_regime"]["T1c_GasChimney_Colored"]["snr_full"])
                elif pt == "T2a_Marmousi2":
                    vals.append(classical["test_ood_marmousi2"][m]["overall"]["snr_full"])
                else:
                    vals.append(classical["test_zic_gsls"][m]["overall"]["snr_full"])
            else:
                sd_vals = [plugin[m][sd][pt]["snr_full"] for sd in plugin[m].keys()]
                vals.append(float(np.mean(sd_vals)))
        ax.bar(xp + (k - 2.5) * 0.13, vals, 0.13, label=SHORT[m], color=COLORS[m], edgecolor="black", linewidth=0.4)
    ax.set_xticks(xp)
    ax.set_xticklabels([p[1] for p in ptags])
    ax.set_ylabel("Physics-Coupled ACI2D(Q_hat) SNR (dB)")
    ax.set_title("(c) Physics-Coupled Plug-In: Feeding Predicted $Q(t,x)$ into Exact ACI2D")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False, loc="upper right")

    # (d) Stepwise Ablations (Raw3 vs Spec8, Single-Task vs Joint)
    ax = axes[1, 1]
    abl = master["ablation_summary"]
    cats = ["M2 Raw3\nJoint", "M2 Spec8\nSingle", "M2 Spec8\nJoint", "M4 Raw3\nJoint", "M4 Spec8\nSingle", "M4 Spec8\nJoint"]
    snr_vals = [
        abl["M2_MultiScaleUNet"]["raw3_joint"]["test_id"]["snr_full"],
        abl["M2_MultiScaleUNet"]["spec8_d_only_S61001"]["snr_full"],
        abl["M2_MultiScaleUNet"]["spec8_joint"]["test_id"]["snr_full"],
        abl["M4_HybridConvTrans"]["raw3_joint"]["test_id"]["snr_full"],
        abl["M4_HybridConvTrans"]["spec8_d_only_S61001"]["snr_full"],
        abl["M4_HybridConvTrans"]["spec8_joint"]["test_id"]["snr_full"],
    ]
    b_vals = [
        abl["M2_MultiScaleUNet"]["raw3_joint"]["test_id"]["beta_rmse"],
        abl["M2_MultiScaleUNet"]["spec8_q_only_S61001"]["beta_rmse"],
        abl["M2_MultiScaleUNet"]["spec8_joint"]["test_id"]["beta_rmse"],
        abl["M4_HybridConvTrans"]["raw3_joint"]["test_id"]["beta_rmse"],
        abl["M4_HybridConvTrans"]["spec8_q_only_S61001"]["beta_rmse"],
        abl["M4_HybridConvTrans"]["spec8_joint"]["test_id"]["beta_rmse"],
    ]
    xa = np.arange(len(cats))
    ax2 = ax.twinx()
    ax.bar(xa - 0.18, snr_vals, 0.34, color="#0072B2", alpha=0.85, label="SNR (dB, left)")
    ax2.bar(xa + 0.18, b_vals, 0.34, color="#D55E00", alpha=0.85, label=r"$\beta$ RMSE (right)")
    ax.set_xticks(xa)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Test T1 Waveform SNR (dB)", color="#0072B2")
    ax2.set_ylabel(r"Test T1 $\beta=100/Q$ RMSE", color="#D55E00")
    ax.set_title("(d) Input-Feature (Raw3 vs Spec8) & Multi-Task (Single vs Joint) Ablations")
    ax.grid(axis="y", alpha=0.2)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")

    fig.savefig(FIGS / "fig3_ood_zic_ambiguity_ablations.png", dpi=300)
    plt.close(fig)


def make_fig4_volve10(volve: dict) -> None:
    wells = volve["wells"]
    pw = volve["per_well"]
    summ = volve["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    x = np.arange(len(wells))

    # (a) Per-well max_r (all 10 wells including F-14)
    ax = axes[0]
    methods_a = ["Uncomp", "SpecRatio_Q_ACI2D", "VSP_KnownQ_ACI2D", "M2_MultiScaleUNet_Qhat_ACI2D", "M4_HybridConvTrans_Qhat_ACI2D"]
    cols_a = [COLORS["Uncomp"], COLORS["SpecRatio_ACI2D"], COLORS["VSP_KnownQ_ACI2D"], COLORS["M2_MultiScaleUNet"], COLORS["M4_HybridConvTrans"]]
    lbls_a = ["Uncomp", "LSR Q+ACI2D", "VSP Q+ACI2D", "M2 Q_hat+ACI2D", "M4 Q_hat+ACI2D"]
    w = 0.16
    for k, (m, c, lb) in enumerate(zip(methods_a, cols_a, lbls_a)):
        vals = [pw[m][wn]["well_max_r"] for wn in wells]
        ax.bar(x + (k - 2) * w, vals, w, color=c, label=lb, edgecolor="black", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(wells, rotation=35, ha="right")
    ax.set_ylabel("Well-Tie Max Correlation (max_r)")
    ax.set_title("(a) Volve 10 Real Wells (Zero-Shot Q_hat -> ACI2D)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # (b) 10-well summary: mean max_r vs mean L0 for ALL methods (including Direct D_hat!)
    ax = axes[1]
    all_m = [
        ("Uncomp", "Uncomp"),
        ("SpecRatio_Q_ACI2D", "LSR Q+ACI2D"),
        ("VSP_KnownQ_ACI2D", "VSP Q+ACI2D"),
        ("M1_LocalCNN_Qhat_ACI2D", "M1 Q+ACI2D"),
        ("M2_MultiScaleUNet_Qhat_ACI2D", "M2 Q+ACI2D"),
        ("M3_PureGlobalViT_Qhat_ACI2D", "M3 Q+ACI2D"),
        ("M4_HybridConvTrans_Qhat_ACI2D", "M4 Q+ACI2D"),
        ("M2_MultiScaleUNet_Direct_Dhat", "M2 Direct"),
        ("M4_HybridConvTrans_Direct_Dhat", "M4 Direct"),
    ]
    ym = np.arange(len(all_m))
    mr_v = [summ[m]["mean_max_r"] for m, _ in all_m]
    l0_v = [summ[m]["mean_L0"] for m, _ in all_m]
    ax.barh(ym - 0.18, mr_v, 0.34, color="#0072B2", label="10-Well Mean max_r")
    ax.barh(ym + 0.18, l0_v, 0.34, color="#E69F00", label="10-Well Mean L0")
    ax.set_yticks(ym)
    ax.set_yticklabels([lb for _, lb in all_m], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Well-Tie Correlation")
    ax.set_title("(b) 10-Well Mean max_r & Zero-Lag L0 (All Paths)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # (c) Zero-shot blind Q_harm_mean distribution vs VSP Q_VSP
    ax = axes[2]
    qst = volve["q_pred_stats"]
    q_m = ["SpecRatio_LSR", "M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans"]
    q_c = [COLORS["SpecRatio_ACI2D"], COLORS["M1_LocalCNN"], COLORS["M2_MultiScaleUNet"], COLORS["M3_PureGlobalViT"], COLORS["M4_HybridConvTrans"]]
    q_l = ["LSR", "M1 CNN", "M2 UNet", "M3 ViT", "M4 HybridTF"]
    data_box = [[qst[m][wn]["q_harm_mean"] for wn in wells] for m in q_m]
    bp = ax.boxplot(data_box, tick_labels=q_l, patch_artist=True)
    for patch, col in zip(bp["boxes"], q_c):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(volve["vsp_q_harm_mean"], color="red", ls="--", lw=1.6, label=f"Field VSP Q_hm ({volve['vsp_q_harm_mean']:.1f})")
    ax.set_ylabel("Predicted Curtain Harmonic-Mean Q")
    ax.set_title("(c) Blind Predicted Q Across 10 Real Volve Wells")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    fig.savefig(FIGS / "fig4_volve10_real_field.png", dpi=300)
    plt.close(fig)


def make_fig5_erf_and_attention(master: dict, vis: dict) -> None:
    interp = master["interpretability"]
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.2), constrained_layout=True)
    extent = [0, 128, 1.024, 0.0]

    # Top row + bottom-left: ERF maps for M1..M4
    positions = [(0, 0, "M1_LocalCNN"), (0, 1, "M2_MultiScaleUNet"), (0, 2, "M3_PureGlobalViT"), (1, 0, "M4_HybridConvTrans")]
    for r, c, arch in positions:
        ax = axes[r, c]
        em = np.log10(np.maximum(vis[f"erf_{arch}"], 1e-7))
        vmax = float(np.percentile(em, 99.5))
        ax.imshow(em, aspect="auto", extent=extent, cmap="magma", vmin=vmax - 3.0, vmax=vmax)
        ax.plot(64, 180 * 0.004, "c+", markersize=9, markeredgewidth=1.8)
        it = interp[arch]
        ax.set_title(
            f"{SHORT[arch]} ERF\n"
            f"t90={it['erf_t90_ms']:.0f}ms, x90={it['erf_x90_traces']:.0f}tr, top25%={100*it['erf_shallow_top25_mass']:.1f}%",
            fontsize=8.8,
        )
        ax.set_xlabel("Trace index")
        ax.set_ylabel("Time (s)")

    # Bottom-middle: Trained M4 Global Self-Attention map from deep shadow query
    ax = axes[1, 1]
    amap = vis["attn_M4_HybridConvTrans"]
    im = ax.imshow(amap, aspect="auto", extent=extent, cmap="viridis")
    ax.plot(64, 0.70 * 1.024, "r*", markersize=10, label="Deep Query")
    ax.set_title("M4 HybridTF Last-Layer Global Attention\n(from Deep Shadow Query -> Full Section)", fontsize=8.8)
    ax.set_xlabel("Trace index")
    ax.set_ylabel("Time (s)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="Attn weight")
    ax.legend(frameon=False, loc="lower right")

    # Bottom-right: Layer-wise Deep-to-Shallow Attention Fraction & Entropy
    ax = axes[1, 2]
    n_layers = len(interp["M4_HybridConvTrans"]["attn_stats"]["per_layer_deep_to_shallow_frac"])
    layers = np.arange(1, n_layers + 1)
    for arch in ("M3_PureGlobalViT", "M4_HybridConvTrans"):
        ast = interp[arch]["attn_stats"]
        ax.plot(layers, [100.0 * v for v in ast["per_layer_deep_to_shallow_frac"]], marker="o", lw=2.0, color=COLORS[arch], label=f"{SHORT[arch]} Deep->Shallow (%)")
    ax.axhline(25.0, color="gray", ls=":", lw=1.1, label="Uniform Random (25%)")
    ax.set_xticks(layers)
    ax.set_xlabel("Global Transformer Layer Index")
    ax.set_ylabel("Deep-Query Attention Mass on Top 25% Shallow (%)")
    ax.set_title("Trained Transformer Global Vertical Attention Activity")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="best")

    fig.savefig(FIGS / "fig5_erf_and_attention_mechanisms.png", dpi=300)
    plt.close(fig)


def main() -> None:
    master = json.loads((RESULTS / "eval_all_summary.json").read_text(encoding="utf-8"))
    classical = json.loads((RESULTS / "classical_baselines.json").read_text(encoding="utf-8"))
    volve = json.loads((RESULTS / "volve10_eval.json").read_text(encoding="utf-8"))
    vis = dict(np.load(RESULTS / "sample_visualizations.npz"))

    make_fig1_main_and_scaling(master, classical)
    make_fig2_sections(vis)
    make_fig3_ood_zic_ablations(master, classical)
    make_fig4_volve10(volve)
    make_fig5_erf_and_attention(master, vis)
    print(f"[FIGURES] Generated 5 publication-ready 300-DPI figures in {FIGS}")


if __name__ == "__main__":
    main()
