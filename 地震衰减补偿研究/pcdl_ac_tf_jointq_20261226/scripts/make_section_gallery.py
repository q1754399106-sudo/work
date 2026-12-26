"""Generate Detailed Seismic Section & Residual Galleries (Marmousi-II OOD, T1c+GSLS, and Real Volve Curtains)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from baselines_jointq import aci_2d_varq_unsupervised, estimate_q_specratio_2d
from datasets_multisurvey import load_config, load_volve_10wells
from metrics_jointq import compute_snr_mse
from physics_jointq import lowpass_guard_np
from run_all_experiments import _load_trained_model
from train_jointq import predict_section_sliding

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "savefig.dpi": 300,
})


def _plot_section_and_resid_fig(
    out_path: Path,
    suptitle: str,
    obs: np.ndarray,
    truth: np.ndarray,
    beta_true: np.ndarray,
    panels: list[tuple[str, np.ndarray, np.ndarray]],
    dt: float = 0.004,
) -> None:
    """3-row x N-col seismic gallery: Row 0 = Waveform, Row 1 = Residual (Pred - Truth), Row 2 = 100/Q."""
    nt, nx = truth.shape
    extent = [0, nx, nt * dt, 0.0]
    ncols = 2 + len(panels)  # Obs, Truth, + methods
    fig, axes = plt.subplots(3, ncols, figsize=(2.65 * ncols, 9.2), constrained_layout=True)
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold")

    vmax_w = float(np.percentile(np.abs(truth), 99.0))
    vmax_e = 0.65 * vmax_w
    vmin_b = 0.65
    vmax_b = float(max(np.percentile(beta_true, 99.0), 3.8))

    # Col 0: Observed Y
    snr_obs, _ = compute_snr_mse(obs, truth)
    axes[0, 0].imshow(obs, aspect="auto", extent=extent, cmap="seismic", vmin=-vmax_w, vmax=vmax_w)
    axes[0, 0].set_title(f"Observed Y\n(SNR={snr_obs:.2f} dB)")
    axes[0, 0].set_ylabel("Time (s)\n[Compensated Waveform]")

    axes[1, 0].imshow(obs - truth, aspect="auto", extent=extent, cmap="seismic", vmin=-vmax_e, vmax=vmax_e)
    axes[1, 0].set_title("Residual (Y - Truth)")
    axes[1, 0].set_ylabel("Time (s)\n[Residual Error]")

    axes[2, 0].imshow(beta_true, aspect="auto", extent=extent, cmap="inferno", vmin=vmin_b, vmax=vmax_b)
    axes[2, 0].set_title("Ground Truth 100/Q")
    axes[2, 0].set_ylabel("Time (s)\n[100 / Q(t,x)]")
    axes[2, 0].set_xlabel("Trace")

    # Col 1: Ground Truth D_sta
    axes[0, 1].imshow(truth, aspect="auto", extent=extent, cmap="seismic", vmin=-vmax_w, vmax=vmax_w)
    axes[0, 1].set_title("Ground Truth D_sta\n(Unattenuated Clean)")
    axes[1, 1].imshow(np.zeros_like(truth), aspect="auto", extent=extent, cmap="seismic", vmin=-vmax_e, vmax=vmax_e)
    axes[1, 1].set_title("Zero Error Reference")
    axes[2, 1].imshow(beta_true, aspect="auto", extent=extent, cmap="inferno", vmin=vmin_b, vmax=vmax_b)
    axes[2, 1].set_title("Ground Truth 100/Q")
    axes[2, 1].set_xlabel("Trace")
    for r in range(3):
        axes[r, 1].set_yticklabels([])

    # Method columns
    for k, (name, d_hat, b_hat) in enumerate(panels):
        c = 2 + k
        snr_m, _ = compute_snr_mse(d_hat, truth)
        b_rmse = float(np.sqrt(np.mean((b_hat - beta_true) ** 2)))
        axes[0, c].imshow(d_hat, aspect="auto", extent=extent, cmap="seismic", vmin=-vmax_w, vmax=vmax_w)
        axes[0, c].set_title(f"{name}\n(SNR={snr_m:.2f} dB)")
        axes[1, c].imshow(d_hat - truth, aspect="auto", extent=extent, cmap="seismic", vmin=-vmax_e, vmax=vmax_e)
        axes[1, c].set_title(f"Error ({name})")
        im_b = axes[2, c].imshow(b_hat, aspect="auto", extent=extent, cmap="inferno", vmin=vmin_b, vmax=vmax_b)
        axes[2, c].set_title(f"Pred 100/Q\n(RMSE={b_rmse:.3f})")
        axes[2, c].set_xlabel("Trace")
        for r in range(3):
            axes[r, c].set_yticklabels([])
        if c == ncols - 1:
            fig.colorbar(im_b, ax=axes[2, c], fraction=0.046, pad=0.02, label="100/Q")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_volve_curtain_fig(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wells = load_volve_10wells(cfg, f_max_cap_hz=58.0)
    wname = "F-11_A"
    wd = wells[wname]
    y = wd["D_obs"]
    tw = wd["tw"]
    nt, nx = y.shape
    extent = [0, nx, float(tw[-1]), float(tw[0])]
    f_ref_dom = float(wd["f_ref_dom"])
    f_max_hz = float(wd["f_max_hz"])

    # Classical VSP_KnownQ + ACI2D & SpecRatio + ACI2D
    q_vsp_2d = np.repeat(wd["q_profile_vsp"][:, None], nx, axis=1)
    d_vsp, _ = aci_2d_varq_unsupervised(y, q_vsp_2d, dt=0.004, f_ref=f_ref_dom, t_offset=1.2, n_blocks=1, f_max_guard_hz=f_max_hz, maxiter=55)
    b_lsr, _ = estimate_q_specratio_2d(y, dt=0.004, q_min=20.0, q_max=150.0, win_t=64, step_t=20)
    d_lsr, _ = aci_2d_varq_unsupervised(y, 100.0 / b_lsr, dt=0.004, f_ref=f_ref_dom, t_offset=1.2, n_blocks=6, f_max_guard_hz=f_max_hz, maxiter=55)

    # Neural models (seed 61001)
    cache_ckpt = Path(str(cfg["cache_dir"])) / "checkpoints"
    preds = {}
    for arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans"):
        m, _ = _load_trained_model(cache_ckpt / f"{arch}__N1200__spec8__joint__S61001.pt", device)
        dh, bh = predict_section_sliding(m, y, dt=0.004, include_spectral=True, device=device)
        dh_lp = lowpass_guard_np(dh.astype(np.float64), dt=0.004, f_max_hz=f_max_hz)
        q_hat = 100.0 / np.clip(bh.astype(np.float64), 0.4, 6.0)
        d_plug, _ = aci_2d_varq_unsupervised(y, q_hat, dt=0.004, f_ref=f_ref_dom, t_offset=1.2, n_blocks=6, f_max_guard_hz=f_max_hz, maxiter=55)
        preds[arch] = (dh_lp, d_plug, bh.astype(np.float64))

    vmax = float(np.percentile(np.abs(y), 99.0))
    w_idx = wd["well_trace_idx"]

    fig, axes = plt.subplots(2, 5, figsize=(15.5, 8.0), constrained_layout=True)
    fig.suptitle(f"North Sea Volve Real Field Seismic Curtain ({wname}, t=1.2-3.0 s, dt=4 ms, f_max<=58 Hz)", fontsize=11.5, fontweight="bold")

    # Row 0: Compensated seismic curtains with deviated well trajectory overlay
    row0 = [
        ("Uncomp (Raw Field)", y),
        ("VSP Known-Q + ACI2D\n(r=0.535, L0=+0.427)", d_vsp),
        ("SpecRatio Blind Q + ACI2D\n(r=0.367, L0=+0.367)", d_lsr),
        ("M2 UNet Direct Zero-Shot\n(10-well r=0.325)", preds["M2_MultiScaleUNet"][0]),
        ("M4 HybridTF Direct Zero-Shot\n(F-11A r=0.372, -11ms shift)", preds["M4_HybridConvTrans"][0]),
    ]
    for j, (title, sec) in enumerate(row0):
        axes[0, j].imshow(sec, aspect="auto", extent=extent, cmap="seismic", vmin=-vmax, vmax=vmax)
        axes[0, j].plot(w_idx, tw, color="lime", lw=1.4, ls="--", label="Well F-11_A")
        axes[0, j].axhspan(2.41, 2.59, color="yellow", alpha=0.14)
        axes[0, j].set_title(title, fontsize=8.8)
        if j == 0:
            axes[0, j].set_ylabel("TWT (s)\n[Seismic Curtain]")
            axes[0, j].legend(loc="upper right", fontsize=7.5, frameon=True)
        else:
            axes[0, j].set_yticklabels([])

    # Row 1: Q_hat -> ACI2D curtains + 2D Predicted Q(t,x) maps showing the 1.80s Q-underestimation defect!
    vmin_q, vmax_q = 20.0, 140.0
    axes[1, 0].imshow(preds["M4_HybridConvTrans"][1], aspect="auto", extent=extent, cmap="seismic", vmin=-vmax, vmax=vmax)
    axes[1, 0].plot(w_idx, tw, color="lime", lw=1.4, ls="--")
    axes[1, 0].set_title("M4 Q_hat -> ACI2D\n(Over-damped by Q low bias)")
    axes[1, 0].set_ylabel("TWT (s)\n[Plug-in / Q(t,x)]")
    axes[1, 0].set_xlabel("Curtain trace")

    q_panels = [
        ("Field VSP Reference Q(t)\n(Q_hm = 101.1)", q_vsp_2d),
        ("SpecRatio LSR Q_hat(t,x)\n(Q_hm ~ 47)", 100.0 / b_lsr),
        ("M2 UNet Blind Q_hat(t,x)\n(Q_hm ~ 39, 1.8s bias)", 100.0 / preds["M2_MultiScaleUNet"][2]),
        ("M4 HybridTF Blind Q_hat(t,x)\n(Q_hm ~ 43, 1.8s bias)", 100.0 / preds["M4_HybridConvTrans"][2]),
    ]
    for k, (title, qmap) in enumerate(q_panels):
        c = 1 + k
        im = axes[1, c].imshow(qmap, aspect="auto", extent=extent, cmap="viridis", vmin=vmin_q, vmax=vmax_q)
        axes[1, c].plot(w_idx, tw, color="red", lw=1.2, ls="--")
        axes[1, c].set_title(title, fontsize=8.8)
        axes[1, c].set_xlabel("Curtain trace")
        axes[1, c].set_yticklabels([])
        if c == 4:
            fig.colorbar(im, ax=axes[1, c], fraction=0.046, pad=0.02, label="Q")

    fig.savefig(FIGS / "fig8_volve_field_curtain_sections.png", dpi=300)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    vis = dict(np.load(RESULTS / "sample_visualizations.npz"))
    dt = 0.004

    # Compute classical SpecRatio+ACI2D & Oracle+ACI2D on Marmousi-II OOD and T1c Chimney for complete visual comparison
    for prefix, title_str, fname in [
        (
            "marm",
            "T2a Unseen Marmousi-II OOD (Colored+Coherent Dipping Noise, 0-Shot): Waveforms, Residuals & 100/Q",
            "fig6_marmousi2_ood_waveforms_and_residuals.png",
        ),
        (
            "chimney",
            "T1c Gas Chimney + Colored Coherent Noise: Waveforms, Residuals & 100/Q",
            "fig7_t1c_chimney_waveforms_and_residuals.png",
        ),
    ]:
        obs = vis[f"{prefix}_obs"].astype(np.float64)
        truth = vis[f"{prefix}_sta"].astype(np.float64)
        b_true = vis[f"{prefix}_beta"].astype(np.float64)
        b_lsr, _ = estimate_q_specratio_2d(obs, dt=dt, q_min=20.0, q_max=150.0)
        d_lsr, _ = aci_2d_varq_unsupervised(obs, 100.0 / b_lsr, dt=dt, f_ref=125.0, n_blocks=8, maxiter=55)
        d_ora, _ = aci_2d_varq_unsupervised(obs, 100.0 / b_true, dt=dt, f_ref=125.0, n_blocks=8, maxiter=55)

        panels = [
            ("LSR+ACI2D", d_lsr, b_lsr),
            ("OracleQ+ACI2D", d_ora, b_true),
            ("M1 LocalCNN", vis[f"{prefix}_M1_LocalCNN_d"], vis[f"{prefix}_M1_LocalCNN_beta"]),
            ("M2 UNet", vis[f"{prefix}_M2_MultiScaleUNet_d"], vis[f"{prefix}_M2_MultiScaleUNet_beta"]),
            ("M3 PureViT", vis[f"{prefix}_M3_PureGlobalViT_d"], vis[f"{prefix}_M3_PureGlobalViT_beta"]),
            ("M4 HybridTF", vis[f"{prefix}_M4_HybridConvTrans_d"], vis[f"{prefix}_M4_HybridConvTrans_beta"]),
        ]
        _plot_section_and_resid_fig(FIGS / fname, title_str, obs, truth, b_true, panels, dt=dt)

    make_volve_curtain_fig(cfg)
    print(f"[GALLERY] Generated fig6, fig7, fig8 in {FIGS}")


if __name__ == "__main__":
    main()
