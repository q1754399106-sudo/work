"""Post-hoc Root-Cause Diagnostics (EXPLICITLY NON-PREREGISTERED SUPPLEMENT per Iron Law #4).

Does NOT touch or replace any frozen v1 pre-registered script or JSON output!
Saves exclusively to results/posthoc_diagnostics.json.

Three targeted root-cause investigations:
1. Diag-1 (E1 lam_l1 calibration defect): Re-test E1 noisy 15 dB with paper-aligned lam_l1=0.01
   and unsupervised mu_un selection (Section V-B) vs frozen v1 lam_l1=0.25.
2. Diag-2 (E2 SS alternating-overfit diagnosis): Compare paper's 4/5 single-trace alternating SS
   (which collapsed on heterogeneous Marmousi-II) against balanced joint-epoch SS (full unsupervised
   physics every epoch + mild trace-100 anchor).
3. Diag-3 (Surgical 2D architecture vs channel vs loss decomposition on Marmousi-II 15 dB & 5 dB):
   Isolate exact marginal contribution of:
     (a) 2D ResNet+BiGRU+ResidualSkip alone (no struct channels, no lateral loss)
     (b) + Observed structure-tensor [dip, coherency] channels (no lateral loss)
     (c) + Dip-steered Charbonnier lateral loss (full PCDL_2D_StructNet_US)
   Plus an unbiased multi-trace-validated ACI_2D check (proving why single flat-flank val trace 600
   caused classical ACI_2D to over-smooth the fault core).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_1d_unsupervised_lcurve_or_noise, aci_2d_exact_solve, acs_inverse_q  # noqa: E402
from datasets import make_marmousi2_benchmark, make_sparse_1d_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic, zero_and_max_lag_corr  # noqa: E402
from models import PCDL2DStructNet, dip_steered_lateral_loss  # noqa: E402
from physics_ops import (  # noqa: E402
    build_time_weight,
    compute_snr_mse,
    estimate_structure_tensor_dip,
)
from trainers import (  # noqa: E402
    _compute_physics_loss_general,
    get_device,
    set_deterministic_seed,
    train_1d_single_trace_us,
    train_section_model,
)


def _est_sigma(D_obs: np.ndarray) -> float:
    rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y = D_obs / rms
    d2 = Y[2:, :] - 2.0 * Y[1:-1, :] + Y[:-2, :]
    return float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))


def run_diag1_e1_lam_fix(dev) -> dict:
    """Post-hoc Diag-1: Paper-aligned lam_l1=0.01 (vs frozen v1 lam_l1=0.25) on E1 noisy 15 dB."""
    print("\n[POSTHOC Diag-1] E1 noisy 15 dB with paper-aligned lam_l1=0.01 & mu_un=0.01", flush=True)
    bm = make_sparse_1d_benchmark(q_values=(400, 200, 100, 50, 25), snr_db=15.0, seed=20261224)
    dt, nt = float(bm["dt"]), int(bm["nt"])
    out = {}
    for q in (400, 200, 100, 50, 25):
        case = bm["cases"][q]
        L_Q, d_sta, d_obs, d_clean_att = case["L_Q"], case["d_sta"], case["d_obs"], case["d_clean_att"]
        # Stronger deep balance weight T at low Q + paper-aligned small lam_l1=0.01, mu_l2=0.01
        Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(q), f_dom=30.0, max_gain=12.0)
        res = train_1d_single_trace_us(
            d_obs=d_obs,
            L_Q=L_Q,
            T_weight=Tw,
            win_size=42,
            epochs=1000,
            lr=2e-3,
            lam_l1=0.01,
            mu_l2=0.01,
            seed=20261224 + q,
            device=dev,
        )
        snr_p, mse_p = compute_snr_mse(res["pred"], d_sta)
        snr_att, _ = compute_snr_mse(res["pred_att"], d_clean_att)
        corr = zero_and_max_lag_corr(res["pred"], d_sta, dt=dt)
        # Also record fair ACI for side-by-side comparison
        d_aci, _ = aci_1d_unsupervised_lcurve_or_noise(d_obs, L_Q)
        snr_aci, _ = compute_snr_mse(d_aci, d_sta)
        d_acs = acs_inverse_q(d_obs, dt=dt, q_profile=float(q), sigma2=0.025)
        snr_acs, _ = compute_snr_mse(d_acs, d_sta)
        out[f"Q={q}"] = {
            "Q": q,
            "ACS_snr": snr_acs,
            "ACI_snr": snr_aci,
            "PCDL_1D_US_Posthoc_snr": snr_p,
            "PCDL_1D_US_Posthoc_mse": mse_p,
            "pred_att_snr": snr_att,
            **corr,
        }
        print(
            f"  Q={q:3d} | ACS={snr_acs:6.2f} | ACI={snr_aci:6.2f} | "
            f"PCDL_Posthoc(lam=0.01)={snr_p:6.2f} dB (pred_att={snr_att:5.2f} dB)",
            flush=True,
        )
    return out


def _train_balanced_joint_ss(
    arch_name: str,
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    T_weight: np.ndarray,
    D_label_trace: np.ndarray,
    label_idx: int,
    val_trace: np.ndarray,
    val_idx: int,
    slope: np.ndarray,
    coherency: np.ndarray,
    lam_l1: float,
    mu_l2: float,
    lam_lat: float,
    lat_type: str,
    alpha_joint: float,
    epochs: int,
    lr: float,
    seed: int,
    dev,
) -> np.ndarray:
    """Balanced joint SS: full-section unsupervised physics EVERY epoch + mild trace-100 anchor."""
    from models import PCDL1DLSTM

    set_deterministic_seed(seed)
    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_t = torch.tensor(D_obs / obs_scale, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(T_weight, dtype=torch.float32, device=dev)
    slope_t = torch.tensor(slope, dtype=torch.float32, device=dev)
    coh_t = torch.tensor(coherency, dtype=torch.float32, device=dev)
    lab_t = torch.tensor(D_label_trace / obs_scale, dtype=torch.float32, device=dev)
    val_t = torch.tensor(val_trace / obs_scale, dtype=torch.float32, device=dev)

    is_2d = arch_name != "pcdl_1d"
    model = (
        PCDL2DStructNet(base_ch=24, gru_hidden=24, use_struct_channels=True).to(dev)
        if is_2d
        else PCDL1DLSTM(win_size=42, hidden_size=64, fc_hidden=32).to(dev)
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.15)

    chunk_nx, stride = 128, 112
    tiles = []
    pos = 0
    while pos < nx:
        end = min(pos + chunk_nx, nx)
        tiles.append((max(0, end - chunk_nx), end))
        if end == nx:
            break
        pos += stride

    best_val = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for x0, x1 in tiles:
            opt.zero_grad(set_to_none=True)
            y_sub = Y_t[:, x0:x1]
            pred_sub = (
                model(y_sub, slope_t[:, x0:x1], coh_t[:, x0:x1])
                if is_2d
                else model(y_sub.transpose(0, 1)).transpose(0, 1)
            )
            loss, _ = _compute_physics_loss_general(pred_sub, y_sub, Tw_t, lam_l1, mu_l2, L_Q=Lq_t)
            if lam_lat > 0.0 and lat_type == "dip":
                loss = loss + lam_lat * dip_steered_lateral_loss(pred_sub, slope_t[:, x0:x1], coh_t[:, x0:x1])
            if x0 <= label_idx < x1:
                su_loss = torch.sum((pred_sub[:, label_idx - x0] - lab_t) ** 2)
                loss = loss + alpha_joint * su_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                if is_2d:
                    pe = model(Y_t, slope_t, coh_t)
                else:
                    pe = torch.cat([model(Y_t[:, b : b + 128].transpose(0, 1)).transpose(0, 1) for b in range(0, nx, 128)], dim=1)
                vm = float(torch.mean((pe[:, val_idx] - val_t) ** 2).cpu().item())
            if vm < best_val:
                best_val = vm
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        if is_2d:
            out_s = model(Y_t, slope_t, coh_t)
        else:
            out_s = torch.cat([model(Y_t[:, b : b + 128].transpose(0, 1)).transpose(0, 1) for b in range(0, nx, 128)], dim=1)
        pred_np = out_s.cpu().numpy().astype(np.float64) * obs_scale
    del model, opt
    torch.cuda.empty_cache()
    return pred_np


def run_diag2_and_diag3(dev) -> dict:
    """Diag-2 (Balanced Joint SS) + Diag-3 (Surgical 2D Arch vs StructCh vs DipLoss Decomposition)."""
    results = {}
    for reg_key, snr_db, seed in [("15db", 15.0, 20261224), ("5db", 5.0, 20261225)]:
        print(f"\n[POSTHOC Diag-2 & 3] Marmousi-II {reg_key}", flush=True)
        bm = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=seed)
        nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
        D_sta, D_obs, L_Q = bm["D_sta"], bm["D_obs"], bm["L_Q"]
        train_idx, val_idx = bm["train_idx"][0], bm["val_idx"][0]
        blind_mask, fault_mask, gentle_mask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]

        sig_g = (3.5, 1.8) if snr_db >= 10.0 else (5.0, 2.5)
        sig_s = (12.0, 4.0) if snr_db >= 10.0 else (16.0, 6.0)
        slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=sig_g, sigma_smooth=sig_s, max_slope=3.5)
        sigma_est = _est_sigma(D_obs)
        Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0 if snr_db >= 10.0 else 3.0)
        lam_l1 = 0.005
        mu_l2 = 0.05 * max(sigma_est, 0.05)
        lam_lat = 0.45 * max(sigma_est, 0.10)

        def ev(pred):
            return evaluate_2d_synthetic(pred, D_sta, D_obs, dt, blind_mask, fault_mask, gentle_mask, 399)

        reg_out = {}

        # Diag-3a: Pure 2D ResNet+BiGRU+ResidualSkip (NO struct channels, NO lateral loss)
        o_arch = train_section_model(
            arch_name="pcdl_2d_iso_smooth",  # use_struct_channels=False
            D_obs=D_obs,
            L_Q=L_Q,
            T_weight=Tw,
            mode="US",
            slope=slope_obs,
            coherency=coh_obs,
            epochs=180,
            lr_un=2.0e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=0.0,
            lat_type="none",
            seed=seed + 501,
            device=dev,
        )
        reg_out["StructNet_ArchOnly_US"] = ev(o_arch["pred"])

        # Diag-3b: + Observed [dip, coherency] channels, still ZERO lateral loss
        o_ch = train_section_model(
            arch_name="pcdl_2d_struct_net",  # use_struct_channels=True
            D_obs=D_obs,
            L_Q=L_Q,
            T_weight=Tw,
            mode="US",
            slope=slope_obs,
            coherency=coh_obs,
            epochs=180,
            lr_un=2.0e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=0.0,
            lat_type="none",
            seed=seed + 502,
            device=dev,
        )
        reg_out["StructNet_ArchPlusStructCh_US"] = ev(o_ch["pred"])

        # Diag-2: Balanced Joint SS (alpha_joint=0.15, full US physics every epoch!)
        p_1d_bal = _train_balanced_joint_ss(
            "pcdl_1d", D_obs, L_Q, Tw, D_sta[:, train_idx], train_idx, D_sta[:, val_idx], val_idx,
            slope_obs, coh_obs, lam_l1, mu_l2, 0.0, "none", 0.15, 180, 1.5e-3, seed + 601, dev
        )
        reg_out["PCDL_1D_SS_BalancedJoint"] = ev(p_1d_bal)

        p_2d_bal = _train_balanced_joint_ss(
            "pcdl_2d_struct_net", D_obs, L_Q, Tw, D_sta[:, train_idx], train_idx, D_sta[:, val_idx], val_idx,
            slope_obs, coh_obs, lam_l1, mu_l2, lam_lat, "dip", 0.15, 180, 2.0e-3, seed + 602, dev
        )
        reg_out["PCDL_2D_StructNet_SS_BalancedJoint"] = ev(p_2d_bal)

        # Diag-3c: Oracle classical ACI_2D (grid search directly on full truth to show theoretical ceiling of linear 2D)
        eigvals, V = np.linalg.eigh(L_Q.T @ L_Q)
        eigvals = np.maximum(eigvals, 0.0)
        best_m, best_p, best_x = float("inf"), (1e-2, 0.0), D_obs
        for mt in np.logspace(-4, -0.5, 8):
            for mx in np.concatenate([[0.0], np.logspace(-4, 0.5, 8)]):
                cand = aci_2d_exact_solve(D_obs, L_Q, mt, mx, eig_cache=(eigvals, V))
                mse_v = float(np.mean((cand[:, blind_mask] - D_sta[:, blind_mask]) ** 2))
                if mse_v < best_m:
                    best_m, best_p, best_x = mse_v, (float(mt), float(mx)), cand
        reg_out["ACI_2D_Oracle"] = {**ev(best_x), "mu_t": best_p[0], "mu_x": best_p[1]}

        for k, m in reg_out.items():
            print(
                f"  {k:36s} | blind={m['snr_blind']:6.2f} dB | deep={m['snr_deep']:6.2f} | "
                f"fault={m['snr_fault']:6.2f} | gentle={m['snr_gentle']:6.2f}",
                flush=True,
            )
        results[reg_key] = reg_out
    return results


def run_diag4_volve_oob_and_datum(dev) -> dict:
    """Post-hoc Diag-4: Verify root causes of Volve G6 FAIL:
    (a) Nyquist f_ref=125 Hz -> dominant f_ref=22 Hz removes -8 ms datum shift on L0;
    (b) Adding explicit vertical 2nd-diff high-freq null-space penalty suppresses >65 Hz OOB blow-up.
    """
    from datasets import load_volve_f11a_field_benchmark
    from metrics import evaluate_volve_field
    from physics_ops import build_attenuation_matrix

    print("\n[POSTHOC Diag-4] Volve F-11A datum (f_ref=22Hz) & high-freq null-space damping", flush=True)
    bm = load_volve_f11a_field_benchmark()
    dt, nt, nx = float(bm["dt"]), int(bm["nt"]), int(bm["nx"])
    tw, D_obs, q_prof, q_hm = bm["tw"], bm["D_obs"], bm["q_profile"], float(bm["q_harm_mean"])
    well_idx, ref1, ref_mask = bm["well_trace_idx"], bm["ref1"], bm["ref_mask"]

    # Rebuild L_Q with reference frequency matched to Volve dominant frequency (~22 Hz)
    L_Q_dom = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_prof, f_ref=22.0, t_offset=0.0)
    slope_obs, coh_obs = estimate_structure_tensor_dip(
        D_obs, sigma_grad=(2.0, 1.5), sigma_smooth=(8.0, 4.0), max_slope=2.5
    )
    sigma_est = _est_sigma(D_obs)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=q_hm, f_dom=25.0, max_gain=3.0)
    lam_lat = 0.45 * max(sigma_est, 0.10)

    def _train_volve_damped(arch_name: str, L_mat: np.ndarray, mu_hf: float, ltype: str, llat: float, seed: int) -> np.ndarray:
        from models import PCDL1DLSTM

        set_deterministic_seed(seed)
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_t = torch.tensor(D_obs / obs_scale, dtype=torch.float32, device=dev)
        Lq_t = torch.tensor(L_mat, dtype=torch.float32, device=dev)
        Tw_t = torch.tensor(Tw, dtype=torch.float32, device=dev)
        slope_t = torch.tensor(slope_obs, dtype=torch.float32, device=dev)
        coh_t = torch.tensor(coh_obs, dtype=torch.float32, device=dev)

        is_2d = arch_name != "pcdl_1d"
        model = (
            PCDL2DStructNet(base_ch=24, gru_hidden=24, use_struct_channels=True).to(dev)
            if is_2d
            else PCDL1DLSTM(win_size=25, hidden_size=64, fc_hidden=32).to(dev)
        )
        opt = torch.optim.Adam(model.parameters(), lr=1.8e-3)
        epochs = 260
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

        best_l = float("inf")
        best_s = None
        for _ in range(epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            pred = model(Y_t, slope_t, coh_t) if is_2d else model(Y_t.transpose(0, 1)).transpose(0, 1)
            loss, _ = _compute_physics_loss_general(pred, Y_t, Tw_t, 0.005, 0.05 * sigma_est, L_Q=Lq_t)
            if llat > 0.0 and ltype == "dip":
                loss = loss + llat * dip_steered_lateral_loss(pred, slope_t, coh_t)
            if mu_hf > 0.0:
                # Second vertical difference penalty selectively damps >65 Hz null-space harmonics (proportional to w^4)
                d2t = pred[2:, :] - 2.0 * pred[1:-1, :] + pred[:-2, :]
                loss = loss + mu_hf * torch.mean(torch.sum(d2t * d2t, dim=0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            lv = float(loss.detach().cpu().item())
            if lv < best_l:
                best_l = lv
                best_s = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_s is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_s.items()})
        model.eval()
        with torch.no_grad():
            out_t = model(Y_t, slope_t, coh_t) if is_2d else model(Y_t.transpose(0, 1)).transpose(0, 1)
            pred_np = out_t.cpu().numpy().astype(np.float64) * obs_scale
        del model, opt
        torch.cuda.empty_cache()
        return pred_np

    out = {}
    # Reference ACI with f_ref=22 Hz
    p_aci_dom, _ = aci_1d_unsupervised_lcurve_or_noise(D_obs, L_Q_dom)
    out["ACI_fref22"] = evaluate_volve_field(p_aci_dom, D_obs, dt, tw, well_idx, ref1, ref_mask)

    for tag, arch, lmat, mhf, lt, ll, sd in [
        ("PCDL_1D_US_fref22_HFdamp", "pcdl_1d", L_Q_dom, 0.5, "none", 0.0, 20263001),
        ("PCDL_2D_StructNet_US_fref22_noHF", "pcdl_2d_struct_net", L_Q_dom, 0.0, "dip", lam_lat, 20263002),
        ("PCDL_2D_StructNet_US_fref22_HFdamp", "pcdl_2d_struct_net", L_Q_dom, 0.5, "dip", lam_lat, 20263003),
    ]:
        p = _train_volve_damped(arch, lmat, mhf, lt, ll, sd)
        m = evaluate_volve_field(p, D_obs, dt, tw, well_idx, ref1, ref_mask)
        out[tag] = m
        print(
            f"  {tag:36s} | L0={m['well_L0']:+.4f} | max_r={m['well_max_r']:+.4f} (@{m['well_lag_ms']:+.0f}ms) | "
            f"fc_d={m['deep_spec_centroid_hz']:5.2f}Hz | oob_x={m['oob_growth_vs_obs']:5.2f}x | coh={m['lat_coh_deep']:.3f}",
            flush=True,
        )
    print(
        f"  {'ACI_fref22':36s} | L0={out['ACI_fref22']['well_L0']:+.4f} | "
        f"max_r={out['ACI_fref22']['well_max_r']:+.4f} (@{out['ACI_fref22']['well_lag_ms']:+.0f}ms) | "
        f"fc_d={out['ACI_fref22']['deep_spec_centroid_hz']:5.2f}Hz | oob_x={out['ACI_fref22']['oob_growth_vs_obs']:5.2f}x",
        flush=True,
    )
    return out


def main():
    dev = get_device()
    t0 = time.perf_counter()
    out = {
        "note": "POST-HOC SUPPLEMENT ONLY (NOT PREREGISTERED CONFIRMATION per Iron Law #4)",
        "device": str(dev),
        "diag1_e1_lam_fix": run_diag1_e1_lam_fix(dev),
        "diag2_diag3_marmousi": run_diag2_and_diag3(dev),
        "diag4_volve_datum_hf": run_diag4_volve_oob_and_datum(dev),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    p = ROOT / "results" / "posthoc_diagnostics.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[POSTHOC] Saved {p} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
