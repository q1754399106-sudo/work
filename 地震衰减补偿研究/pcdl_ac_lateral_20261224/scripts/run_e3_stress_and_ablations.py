"""Experiment E3: Stress tests & sensitivity ablations (Table IV, Table V, and spatially-varying Q(t,x)).

- E3a: Window size sensitivity (22, 32, 42, 52, 62 ms) for PCDL_1D_SS and PCDL_2D_PatchLSTM_US
       (reproducing Gao et al. Section V-C Table IV).
- E3b: Q-model error robustness (Q_used in {40, 45, 50, 55, 60} for true Q=50 on Marmousi-II 15 dB,
       reproducing Section V-D Table V across ACI, ACI_2D, PCDL_1D_US, PCDL_2D_PatchLSTM_US, PCDL_2D_StructNet_US).
- E3c: Spatially & vertically varying Q(t, x) in [32, 95] stress test (testing BOTH known block-varying Q(t,x)
       and mismatched global harmonic-mean constant Q approximation).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_1d_grid_search, aci_2d_grid_search  # noqa: E402
from datasets import make_marmousi2_benchmark, make_marmousi2_variable_q_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic  # noqa: E402
from physics_ops import (  # noqa: E402
    build_attenuation_matrix,
    build_time_weight,
    estimate_structure_tensor_dip,
)
from trainers import get_device, train_section_model  # noqa: E402


def _est_sigma(D_obs: np.ndarray) -> float:
    rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y = D_obs / rms
    d2 = Y[2:, :] - 2.0 * Y[1:-1, :] + Y[:-2, :]
    return float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))


def run_e3() -> dict:
    dev = get_device()
    print(f"[E3] Running stress & ablation suite on {dev}", flush=True)
    t_all = time.perf_counter()

    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=15.0, seed=20261224)
    nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
    D_sta, D_obs, L_Q50 = bm["D_sta"], bm["D_obs"], bm["L_Q"]
    train_idx, val_idx = bm["train_idx"], bm["val_idx"][0]
    blind_mask, fault_mask, gentle_mask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=(3.5, 1.8), sigma_smooth=(12.0, 4.0))
    sigma_est = _est_sigma(D_obs)
    Tw50 = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0)

    lam_l1 = 0.005
    mu_l2 = 0.05 * max(sigma_est, 0.05)
    lam_lat = 0.45 * max(sigma_est, 0.10)
    D_labels = {train_idx[0]: D_sta[:, train_idx[0]]}
    val_label = (val_idx, D_sta[:, val_idx])

    def eval2d(pred: np.ndarray, obs_ref: np.ndarray = D_obs) -> Dict[str, float]:
        return evaluate_2d_synthetic(
            pred=pred,
            truth=D_sta,
            obs=obs_ref,
            dt=dt,
            blind_mask=blind_mask,
            fault_mask=fault_mask,
            gentle_mask=gentle_mask,
            probe_trace_idx=399,
        )

    # ================================================================
    # E3a: Window size ablation (Table IV reproduction: 22, 32, 42, 52, 62 ms)
    # ================================================================
    print("\n[E3a] Window size sensitivity (22..62 ms)", flush=True)
    e3a = {}
    for w_ms in (22, 32, 42, 52, 62):
        out_1d = train_section_model(
            arch_name="pcdl_1d",
            D_obs=D_obs,
            L_Q=L_Q50,
            T_weight=Tw50,
            mode="SS",
            D_labels=D_labels,
            val_label=val_label,
            win_size=w_ms,
            epochs=250,
            lr_un=1.5e-3,
            lr_su=3e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=0.0,
            lat_type="none",
            alpha_su=10.0,
            seed=20261300 + w_ms,
            device=dev,
        )
        m1 = eval2d(out_1d["pred"])
        m1["train_s"] = out_1d["train_s"]

        out_2d = train_section_model(
            arch_name="pcdl_2d_patch_lstm",
            D_obs=D_obs,
            L_Q=L_Q50,
            T_weight=Tw50,
            mode="US",
            slope=slope_obs,
            coherency=coh_obs,
            win_size=w_ms,
            epochs=140,
            lr_un=1.5e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=lam_lat,
            lat_type="dip",
            seed=20261400 + w_ms,
            device=dev,
        )
        m2 = eval2d(out_2d["pred"])
        m2["train_s"] = out_2d["train_s"]

        e3a[f"{w_ms}ms"] = {
            "win_ms": w_ms,
            "PCDL_1D_SS": m1,
            "PCDL_2D_PatchLSTM_US": m2,
        }
        print(
            f"  W={w_ms:2d}ms | PCDL_1D_SS blind={m1['snr_blind']:6.2f} dB ({m1['train_s']:.1f}s) | "
            f"PCDL_2D_PatchLSTM_US blind={m2['snr_blind']:6.2f} dB ({m2['train_s']:.1f}s)",
            flush=True,
        )

    # ================================================================
    # E3b: Q-model error robustness (Table V reproduction: Q_used in 40..60 vs true Q=50)
    # ================================================================
    print("\n[E3b] Q-model error sensitivity (true Q=50, Q_used in {40,45,50,55,60})", flush=True)
    e3b = {}
    for q_used in (40, 45, 50, 55, 60):
        Lq_err = build_attenuation_matrix(nt=nt, dt=dt, q_profile=float(q_used))
        Tw_err = build_time_weight(nt=nt, dt=dt, q_eff=float(q_used), f_dom=30.0, max_gain=4.0)

        p_aci, mu_a = aci_1d_grid_search(D_obs, Lq_err, d_val_truth=D_sta[:, val_idx], val_idx=val_idx)
        p_aci2d, par2d = aci_2d_grid_search(D_obs, Lq_err, d_val_truth=D_sta[:, val_idx], val_idx=val_idx)

        o_1d = train_section_model(
            arch_name="pcdl_1d",
            D_obs=D_obs,
            L_Q=Lq_err,
            T_weight=Tw_err,
            mode="US",
            win_size=42,
            epochs=160,
            lr_un=1.5e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=0.0,
            lat_type="none",
            seed=20261500 + q_used,
            device=dev,
        )
        o_patch = train_section_model(
            arch_name="pcdl_2d_patch_lstm",
            D_obs=D_obs,
            L_Q=Lq_err,
            T_weight=Tw_err,
            mode="US",
            slope=slope_obs,
            coherency=coh_obs,
            win_size=42,
            epochs=140,
            lr_un=1.5e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=lam_lat,
            lat_type="dip",
            seed=20261600 + q_used,
            device=dev,
        )
        o_struct = train_section_model(
            arch_name="pcdl_2d_struct_net",
            D_obs=D_obs,
            L_Q=Lq_err,
            T_weight=Tw_err,
            mode="US",
            slope=slope_obs,
            coherency=coh_obs,
            epochs=160,
            lr_un=2.0e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=lam_lat,
            lat_type="dip",
            seed=20261700 + q_used,
            device=dev,
        )

        row = {
            "Q_used": q_used,
            "Q_err_pct": int(round((q_used - 50) / 50.0 * 100.0)),
            "ACI": eval2d(p_aci),
            "ACI_2D": eval2d(p_aci2d),
            "PCDL_1D_US": eval2d(o_1d["pred"]),
            "PCDL_2D_PatchLSTM_US": eval2d(o_patch["pred"]),
            "PCDL_2D_StructNet_US": eval2d(o_struct["pred"]),
        }
        e3b[f"Q={q_used}"] = row
        print(
            f"  Q={q_used:2d} ({row['Q_err_pct']:+3d}%) | ACI={row['ACI']['snr_blind']:6.2f} | "
            f"ACI_2D={row['ACI_2D']['snr_blind']:6.2f} | 1D_US={row['PCDL_1D_US']['snr_blind']:6.2f} | "
            f"Patch_US={row['PCDL_2D_PatchLSTM_US']['snr_blind']:6.2f} | Struct_US={row['PCDL_2D_StructNet_US']['snr_blind']:6.2f}",
            flush=True,
        )

    # ================================================================
    # E3c: Spatially & vertically varying Q(t, x) in [32, 95]
    # ================================================================
    print("\n[E3c] Spatially & vertically varying Q(t, x) stress test", flush=True)
    bm_vq = make_marmousi2_variable_q_benchmark(snr_db=15.0, seed=20261225)
    D_obs_vq = bm_vq["D_obs"]
    D_sta_vq = bm_vq["D_sta"]
    L_const_vq = bm_vq["L_Q_const_approx"]
    L_blocks_vq = bm_vq["L_blocks"]
    q_hm = float(bm_vq["Q_harm_mean"])
    slope_vq, coh_vq = estimate_structure_tensor_dip(D_obs_vq, sigma_grad=(3.5, 1.8), sigma_smooth=(12.0, 4.0))
    sig_vq = _est_sigma(D_obs_vq)
    Tw_vq = build_time_weight(nt=nt, dt=dt, q_eff=q_hm, f_dom=30.0, max_gain=4.0)
    lam_lat_vq = 0.45 * max(sig_vq, 0.10)
    mu_l2_vq = 0.05 * max(sig_vq, 0.05)

    def eval_vq(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(
            pred=pred,
            truth=D_sta_vq,
            obs=D_obs_vq,
            dt=dt,
            blind_mask=blind_mask,
            fault_mask=fault_mask,
            gentle_mask=gentle_mask,
            probe_trace_idx=399,
        )

    e3c = {"Q_harm_mean": q_hm, "Q_min": float(bm_vq["Q_field"].min()), "Q_max": float(bm_vq["Q_field"].max())}
    e3c["Uncomp"] = eval_vq(D_obs_vq)

    # Case 1: Mismatched constant harmonic-mean Q (what constant-Q pipeline assumes)
    p_aci_c, _ = aci_1d_grid_search(D_obs_vq, L_const_vq, d_val_truth=D_sta_vq[:, val_idx], val_idx=val_idx)
    p_aci2d_c, _ = aci_2d_grid_search(D_obs_vq, L_const_vq, d_val_truth=D_sta_vq[:, val_idx], val_idx=val_idx)
    e3c["ACI_ConstQ_Mismatch"] = eval_vq(p_aci_c)
    e3c["ACI_2D_ConstQ_Mismatch"] = eval_vq(p_aci2d_c)

    for tag, arch, ltype, llat in [
        ("PCDL_1D_US_ConstQ_Mismatch", "pcdl_1d", "none", 0.0),
        ("PCDL_2D_StructNet_US_ConstQ_Mismatch", "pcdl_2d_struct_net", "dip", lam_lat_vq),
    ]:
        o = train_section_model(
            arch_name=arch,
            D_obs=D_obs_vq,
            L_Q=L_const_vq,
            T_weight=Tw_vq,
            mode="US",
            slope=slope_vq,
            coherency=coh_vq,
            win_size=42,
            epochs=160,
            lr_un=1.8e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2_vq,
            lam_lat=llat,
            lat_type=ltype,
            seed=20261800,
            device=dev,
        )
        e3c[tag] = eval_vq(o["pred"])

    # Case 2: Exact spatially/vertically varying 2D Q(t,x) operator blocks
    # Calibrate single mu on the block containing val_idx (zero blind leakage), then solve per block
    from baselines import aci_1d_solve  # noqa: E402
    mu_vq_val = 1e-2
    for j0, j1, Lb in L_blocks_vq:
        if j0 <= val_idx < j1:
            _, mu_vq_val = aci_1d_grid_search(
                D_obs_vq[:, j0:j1], Lb, d_val_truth=D_sta_vq[:, val_idx], val_idx=val_idx - j0
            )
            break
    p_aci_ex = np.empty_like(D_obs_vq)
    for j0, j1, Lb in L_blocks_vq:
        p_aci_ex[:, j0:j1] = aci_1d_solve(D_obs_vq[:, j0:j1], Lb, mu=mu_vq_val)
    e3c["ACI_ExactVarQ"] = eval_vq(p_aci_ex)

    for tag, arch, ltype, llat in [
        ("PCDL_1D_US_ExactVarQ", "pcdl_1d", "none", 0.0),
        ("PCDL_2D_PatchLSTM_US_ExactVarQ", "pcdl_2d_patch_lstm", "dip", lam_lat_vq),
        ("PCDL_2D_StructNet_US_ExactVarQ", "pcdl_2d_struct_net", "dip", lam_lat_vq),
    ]:
        o = train_section_model(
            arch_name=arch,
            D_obs=D_obs_vq,
            L_Q=None,
            L_blocks=L_blocks_vq,
            T_weight=Tw_vq,
            mode="US",
            slope=slope_vq,
            coherency=coh_vq,
            win_size=42,
            epochs=160,
            lr_un=1.8e-3,
            lam_l1=lam_l1,
            mu_l2=mu_l2_vq,
            lam_lat=llat,
            lat_type=ltype,
            seed=20261900,
            device=dev,
        )
        e3c[tag] = eval_vq(o["pred"])

    for k in (
        "Uncomp",
        "ACI_ConstQ_Mismatch",
        "ACI_2D_ConstQ_Mismatch",
        "PCDL_1D_US_ConstQ_Mismatch",
        "PCDL_2D_StructNet_US_ConstQ_Mismatch",
        "ACI_ExactVarQ",
        "PCDL_1D_US_ExactVarQ",
        "PCDL_2D_PatchLSTM_US_ExactVarQ",
        "PCDL_2D_StructNet_US_ExactVarQ",
    ):
        m = e3c[k]
        print(f"  [VarQ] {k:38s} | blind={m['snr_blind']:6.2f} dB | deep={m['snr_deep']:6.2f} | fault={m['snr_fault']:6.2f}", flush=True)

    full = {
        "device": str(dev),
        "e3a_window_size": e3a,
        "e3b_q_error": e3b,
        "e3c_var_q": e3c,
        "total_elapsed_s": float(time.perf_counter() - t_all),
    }
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e3_stress_ablations.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"[E3] Saved results/e3_stress_ablations.json in {full['total_elapsed_s']:.1f}s", flush=True)
    return full


if __name__ == "__main__":
    run_e3()
