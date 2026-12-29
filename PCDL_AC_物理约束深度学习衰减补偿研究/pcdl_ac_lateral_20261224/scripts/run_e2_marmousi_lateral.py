"""Experiment E2: Marmousi-II 2D benchmark — Faithful 1D reproduction + 4-rung Lateral Integration Ladder.

Runs both:
- E2a: 15 dB Gaussian noise (aligning with Gao et al. Section III-C Table III)
- E2b: 5 dB heavy Gaussian noise (testing lateral coherence advantage under harsh noise)

Evaluates ALL 15 methods (zero omission):
Classical baselines:
  Uncomp, ACS, ACI (val-selected), ACI_Oracle [Oracle], ACI_2D (fair DCT-II), ACI_2D_Dip (fair dip-steered CG)
Pure supervised DL:
  DL_AC (1 label trace = trace 100)
Unsupervised lateral ladder (ZERO well labels):
  PCDL_1D_US (Base) -> PCDL_1D_DipReg_US (+M1) -> PCDL_2D_PatchLSTM_US (+M2)
  -> PCDL_2D_IsoSmooth_US (Isotropic Control) -> PCDL_2D_StructNet_US (+M3)
Semi-supervised ladder (1 train trace = 100, 1 val trace = 600, ZERO leakage into 698 blind traces):
  PCDL_1D_SS -> PCDL_1D_DipReg_SS -> PCDL_2D_PatchLSTM_SS -> PCDL_2D_StructNet_SS
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (  # noqa: E402
    aci_1d_grid_search,
    aci_1d_unsupervised_lcurve_or_noise,
    aci_2d_dip_solve,
    aci_2d_grid_search,
    acs_inverse_q,
)
from datasets import make_marmousi2_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic  # noqa: E402
from physics_ops import (  # noqa: E402
    build_time_weight,
    estimate_structure_tensor_dip,
)
from trainers import get_device, train_section_model  # noqa: E402


def _estimate_noise_sigma_scaled(D_obs: np.ndarray) -> float:
    """Unsupervised noise sigma estimate on unit-RMS scaled section using 2nd temporal diff."""
    rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y = D_obs / rms
    d2 = Y[2:, :] - 2.0 * Y[1:-1, :] + Y[:-2, :]
    return float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))


def run_single_marmousi_regime(snr_db: float, seed: int, dev) -> Tuple[Dict, Dict]:
    print(f"\n[E2] === Marmousi-II SNR={snr_db} dB (seed={seed}) ===", flush=True)
    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=seed)
    nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
    D_sta = bm["D_sta"]
    D_obs = bm["D_obs"]
    L_Q = bm["L_Q"]
    train_idx = bm["train_idx"]  # [99]
    val_idx = bm["val_idx"][0]   # 599
    blind_mask = bm["blind_mask"]
    fault_mask = bm["fault_mask"]
    gentle_mask = bm["gentle_mask"]

    # Structure tensor estimated PURELY from noisy observed section (zero truth leakage!)
    t_st0 = time.perf_counter()
    # Slightly stronger smoothing at harsher 5 dB noise to suppress noise gradient variance
    sig_g = (3.5, 1.8) if snr_db >= 10.0 else (5.0, 2.5)
    sig_s = (12.0, 4.0) if snr_db >= 10.0 else (16.0, 6.0)
    slope_obs, coh_obs = estimate_structure_tensor_dip(
        D_obs, sigma_grad=sig_g, sigma_smooth=sig_s, max_slope=3.5
    )
    t_st = time.perf_counter() - t_st0

    sigma_est = _estimate_noise_sigma_scaled(D_obs)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0 if snr_db >= 10.0 else 3.0)

    # Fixed physics-scaled unsupervised regularization (ZERO test/val tuning for US methods!)
    # Noise-proportional smooth & lateral penalties on unit-RMS trace-summed objective:
    lam_l1_us = 0.005
    mu_l2_us = 0.05 * max(sigma_est, 0.05)
    # Lateral continuity weight scales linearly with estimated noise std (higher noise -> stronger coherence prior)
    lam_lat_dip = 0.45 * max(sigma_est, 0.10)
    lam_lat_iso = 0.45 * max(sigma_est, 0.10)

    def eval_and_log(name: str, pred: np.ndarray, extra: Dict) -> Dict:
        m = evaluate_2d_synthetic(
            pred=pred,
            truth=D_sta,
            obs=D_obs,
            dt=dt,
            blind_mask=blind_mask,
            fault_mask=fault_mask,
            gentle_mask=gentle_mask,
            probe_trace_idx=399,
        )
        m.update(extra)
        print(
            f"  {name:24s} | blind={m['snr_blind']:6.2f} dB (full={m['snr_full']:6.2f}) | "
            f"deep={m['snr_deep']:6.2f} | fault={m['snr_fault']:6.2f} | gentle={m['snr_gentle']:6.2f} | "
            f"p400 L0={m['probe_L0']:.4f} (max={m['probe_max_r']:.4f}@{m['probe_lag_ms']:+.0f}ms) | "
            f"coh={m['lat_coh_deep']:.3f}",
            flush=True,
        )
        return m

    methods_out: Dict[str, Dict] = {}
    preds_store: Dict[str, np.ndarray] = {
        "D_sta": D_sta.astype(np.float32),
        "D_obs": D_obs.astype(np.float32),
        "slope_obs": slope_obs.astype(np.float32),
        "coh_obs": coh_obs.astype(np.float32),
        "fault_mask": fault_mask,
        "gentle_mask": gentle_mask,
        "blind_mask": blind_mask,
    }

    # --- 1. Uncomp ---
    methods_out["Uncomp"] = eval_and_log("Uncomp", D_obs, {"time_s": 0.0, "category": "baseline"})

    # --- 2. ACS (Wang 2006) ---
    sigma2_acs = 0.025 if snr_db >= 10.0 else 0.08
    t0 = time.perf_counter()
    pred_acs = acs_inverse_q(D_obs, dt=dt, q_profile=50.0, sigma2=sigma2_acs)
    methods_out["ACS"] = eval_and_log(
        "ACS", pred_acs, {"time_s": time.perf_counter() - t0, "sigma2": sigma2_acs, "category": "baseline_1d"}
    )

    # --- 3. ACI (Fair validation-selected on trace 600 ONLY) ---
    t0 = time.perf_counter()
    pred_aci, mu_aci = aci_1d_grid_search(D_obs, L_Q, d_val_truth=D_sta[:, val_idx], val_idx=val_idx)
    t_aci = time.perf_counter() - t0
    methods_out["ACI"] = eval_and_log(
        "ACI", pred_aci, {"time_s": t_aci, "mu": mu_aci, "category": "baseline_1d"}
    )
    preds_store["ACI"] = pred_aci.astype(np.float32)

    # --- 4. ACI_Unsup (Pure zero-label discrepancy ACI for strict US parity) ---
    t0 = time.perf_counter()
    pred_aci_u, mu_aci_u = aci_1d_unsupervised_lcurve_or_noise(D_obs, L_Q)
    methods_out["ACI_Unsup"] = eval_and_log(
        "ACI_Unsup", pred_aci_u, {"time_s": time.perf_counter() - t0, "mu": mu_aci_u, "category": "baseline_1d"}
    )

    # --- 5. ACI_Oracle [Oracle upper bound on blind mean, explicitly tagged] ---
    # Grid search directly on full section truth (marked Oracle, never used for decisions)
    eigvals, V = np.linalg.eigh(L_Q.T @ L_Q)
    eigvals = np.maximum(eigvals, 0.0)
    VtLtY = V.T @ (L_Q.T @ D_obs)
    best_mu_or, best_mse_or, pred_aci_or = 1e-3, float("inf"), D_obs
    for mu in np.logspace(-6, 0.5, 40):
        cand = V @ (VtLtY / (eigvals[:, None] + mu))
        m_v = float(np.mean((cand - D_sta) ** 2))
        if m_v < best_mse_or:
            best_mse_or, best_mu_or, pred_aci_or = m_v, float(mu), cand
    methods_out["ACI_Oracle"] = eval_and_log(
        "ACI_Oracle", pred_aci_or, {"time_s": 0.0, "mu": best_mu_or, "category": "oracle_1d"}
    )

    # --- 6. ACI_2D (Fair classical 2D DCT-II laterally regularized, val-selected on trace 600) ---
    t0 = time.perf_counter()
    pred_aci2d, p_aci2d = aci_2d_grid_search(D_obs, L_Q, d_val_truth=D_sta[:, val_idx], val_idx=val_idx)
    methods_out["ACI_2D"] = eval_and_log(
        "ACI_2D", pred_aci2d, {"time_s": time.perf_counter() - t0, **p_aci2d, "category": "baseline_2d"}
    )
    preds_store["ACI_2D"] = pred_aci2d.astype(np.float32)

    # --- 7. ACI_2D_Dip (Fair classical 2D dip-steered CG inversion, val-selected on trace 600) ---
    t0 = time.perf_counter()
    best_dip_mse = float("inf")
    pred_aci2d_dip = pred_aci2d
    best_dip_cfg = {"mu_t": p_aci2d["mu_t"], "mu_dip": 0.0}
    for mu_dip in (0.01, 0.05, 0.2, 0.8, 2.5):
        cand = aci_2d_dip_solve(
            D_obs, L_Q, slope=slope_obs, coherency=coh_obs, mu_t=p_aci2d["mu_t"], mu_dip=mu_dip, maxiter=60
        )
        m_v = float(np.mean((cand[:, val_idx] - D_sta[:, val_idx]) ** 2))
        if m_v < best_dip_mse:
            best_dip_mse = m_v
            pred_aci2d_dip = cand
            best_dip_cfg = {"mu_t": p_aci2d["mu_t"], "mu_dip": mu_dip}
    methods_out["ACI_2D_Dip"] = eval_and_log(
        "ACI_2D_Dip",
        pred_aci2d_dip,
        {"time_s": time.perf_counter() - t0 + t_st, **best_dip_cfg, "category": "baseline_2d"},
    )
    preds_store["ACI_2D_Dip"] = pred_aci2d_dip.astype(np.float32)

    # --- 8. DL_AC (Pure supervised 1D LSTM, 1 label trace = trace 100) ---
    D_labels = {train_idx[0]: D_sta[:, train_idx[0]]}
    val_label = (val_idx, D_sta[:, val_idx])
    out_dl = train_section_model(
        arch_name="dl_ac",
        D_obs=D_obs,
        L_Q=L_Q,
        T_weight=Tw,
        mode="SS",
        D_labels=D_labels,
        val_label=val_label,
        win_size=42,
        epochs=300,
        lr_su=3e-3,
        seed=seed + 10,
        device=dev,
    )
    methods_out["DL_AC"] = eval_and_log(
        "DL_AC",
        out_dl["pred"],
        {"time_s": out_dl["train_s"], "infer_s": out_dl["infer_s"], "n_params": out_dl["n_params"], "category": "dl_sup_1d"},
    )
    preds_store["DL_AC"] = out_dl["pred"].astype(np.float32)

    # === UNSUPERVISED LATERAL LADDER (ZERO WELL LABELS) ===
    # With 6 spatial tiles/epoch (chunk_nx=128), 160-200 epochs = 960-1200 optimizer steps
    us_specs = [
        ("PCDL_1D_US", "pcdl_1d", "none", 0.0, 200, 1.5e-3),
        ("PCDL_1D_DipReg_US", "pcdl_1d", "dip", lam_lat_dip, 180, 1.5e-3),
        ("PCDL_2D_PatchLSTM_US", "pcdl_2d_patch_lstm", "dip", lam_lat_dip, 160, 1.5e-3),
        ("PCDL_2D_IsoSmooth_US", "pcdl_2d_iso_smooth", "iso", lam_lat_iso, 180, 2.0e-3),
        ("PCDL_2D_StructNet_US", "pcdl_2d_struct_net", "dip", lam_lat_dip, 180, 2.0e-3),
    ]
    for k_i, (mname, arch, ltype, llat, eps, lr_u) in enumerate(us_specs):
        out = train_section_model(
            arch_name=arch,
            D_obs=D_obs,
            L_Q=L_Q,
            T_weight=Tw,
            mode="US",
            slope=slope_obs,
            coherency=coh_obs,
            win_size=42,
            epochs=eps,
            lr_un=lr_u,
            lam_l1=lam_l1_us,
            mu_l2=mu_l2_us,
            lam_lat=llat,
            lat_type=ltype,
            seed=seed + 100 + k_i,
            device=dev,
        )
        methods_out[mname] = eval_and_log(
            mname,
            out["pred"],
            {
                "time_s": out["train_s"] + (t_st if ltype == "dip" or "StructNet" in mname or "PatchLSTM" in mname else 0.0),
                "infer_s": out["infer_s"],
                "n_params": out["n_params"],
                "lam_l1": lam_l1_us,
                "mu_l2": mu_l2_us,
                "lam_lat": llat,
                "lat_type": ltype,
                "grad_norms": out["grad_norm_samples"],
                "category": "pcdl_us",
            },
        )
        preds_store[mname] = out["pred"].astype(np.float32)
        if mname in ("PCDL_1D_US", "PCDL_2D_StructNet_US"):
            preds_store[f"{mname}_att"] = out["pred_att"].astype(np.float32)
            preds_store[f"{mname}_loss"] = np.asarray(out["loss_un_hist"], dtype=np.float32)

    # === SEMI-SUPERVISED LADDER (1 train trace=100, 1 val trace=600, ZERO blind leakage) ===
    # Select alpha_su cleanly on val trace 600 using PCDL_1D_SS (reproducing Section V-B WITHOUT test leakage!)
    best_alpha_1d = 10.0
    best_val_1d = float("inf")
    alpha_candidates = (1.0, 10.0, 50.0)
    alpha_val_log = {}
    for a_cand in alpha_candidates:
        probe = train_section_model(
            arch_name="pcdl_1d",
            D_obs=D_obs,
            L_Q=L_Q,
            T_weight=Tw,
            mode="SS",
            D_labels=D_labels,
            val_label=val_label,
            win_size=42,
            epochs=180,
            lr_un=1.5e-3,
            lr_su=3e-3,
            lam_l1=lam_l1_us,
            mu_l2=mu_l2_us,
            lam_lat=0.0,
            lat_type="none",
            alpha_su=a_cand,
            ss_period=5,
            seed=seed + 200,
            device=dev,
        )
        v_mse = float(np.mean((probe["pred"][:, val_idx] - D_sta[:, val_idx]) ** 2))
        alpha_val_log[str(a_cand)] = v_mse
        if v_mse < best_val_1d:
            best_val_1d = v_mse
            best_alpha_1d = a_cand
    print(f"  [Val-only alpha selection on trace 600]: {alpha_val_log} -> alpha={best_alpha_1d}", flush=True)

    ss_specs = [
        ("PCDL_1D_SS", "pcdl_1d", "none", 0.0, 250, 1.5e-3, 3e-3),
        ("PCDL_1D_DipReg_SS", "pcdl_1d", "dip", lam_lat_dip, 250, 1.5e-3, 3e-3),
        ("PCDL_2D_PatchLSTM_SS", "pcdl_2d_patch_lstm", "dip", lam_lat_dip, 200, 1.5e-3, 2.5e-3),
        ("PCDL_2D_StructNet_SS", "pcdl_2d_struct_net", "dip", lam_lat_dip, 220, 2.0e-3, 2.5e-3),
    ]
    for k_i, (mname, arch, ltype, llat, eps, lr_u, lr_s) in enumerate(ss_specs):
        out = train_section_model(
            arch_name=arch,
            D_obs=D_obs,
            L_Q=L_Q,
            T_weight=Tw,
            mode="SS",
            D_labels=D_labels,
            val_label=val_label,
            slope=slope_obs,
            coherency=coh_obs,
            win_size=42,
            epochs=eps,
            lr_un=lr_u,
            lr_su=lr_s,
            lam_l1=lam_l1_us,
            mu_l2=mu_l2_us,
            lam_lat=llat,
            lat_type=ltype,
            alpha_su=best_alpha_1d,
            ss_period=5,
            seed=seed + 300 + k_i,
            device=dev,
        )
        methods_out[mname] = eval_and_log(
            mname,
            out["pred"],
            {
                "time_s": out["train_s"] + (t_st if ltype == "dip" or "StructNet" in mname or "PatchLSTM" in mname else 0.0),
                "infer_s": out["infer_s"],
                "n_params": out["n_params"],
                "alpha_su": best_alpha_1d,
                "lam_lat": llat,
                "lat_type": ltype,
                "grad_norms": out["grad_norm_samples"],
                "category": "pcdl_ss",
            },
        )
        preds_store[mname] = out["pred"].astype(np.float32)

    meta = {
        "snr_db": snr_db,
        "Q_true": 50.0,
        "nt": nt,
        "nx": nx,
        "dt": dt,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "n_blind": int(np.sum(blind_mask)),
        "n_fault_blind": int(np.sum(fault_mask & blind_mask)),
        "n_gentle_blind": int(np.sum(gentle_mask & blind_mask)),
        "sigma_est_scaled": sigma_est,
        "lam_l1_us": lam_l1_us,
        "mu_l2_us": mu_l2_us,
        "lam_lat_dip": lam_lat_dip,
        "alpha_val_log": alpha_val_log,
        "selected_alpha_su": best_alpha_1d,
        "methods": methods_out,
    }
    return meta, preds_store


def run_e2() -> dict:
    dev = get_device()
    print(f"[E2] Running on device: {dev}", flush=True)
    t_all = time.perf_counter()

    res_15, plots_15 = run_single_marmousi_regime(snr_db=15.0, seed=20261224, dev=dev)
    res_05, plots_05 = run_single_marmousi_regime(snr_db=5.0, seed=20261225, dev=dev)

    full = {
        "device": str(dev),
        "e2a_15db": res_15,
        "e2b_5db": res_05,
        "total_elapsed_s": float(time.perf_counter() - t_all),
    }
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e2_marmousi_lateral.json").write_text(json.dumps(full, indent=2), encoding="utf-8")

    npz_dict = {}
    for k, v in plots_15.items():
        npz_dict[f"s15_{k}"] = v
    for k, v in plots_05.items():
        npz_dict[f"s05_{k}"] = v
    np.savez_compressed(out_dir / "e2_plot_data.npz", **npz_dict)
    print(f"[E2] Saved results/e2_marmousi_lateral.json in {full['total_elapsed_s']:.1f}s", flush=True)
    return full


if __name__ == "__main__":
    run_e2()
