"""v2 Experiment E3: Q-model error (+3-point UQ ablation) & Spatially-Varying Q(t,x) with
FULL T-weighted classical 1D and 2D dip-steered parity.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (  # noqa: E402
    aci_1d_tw_solve,
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_solve,
    aci_2d_dip_tw_unsupervised,
)
from datasets import make_marmousi2_benchmark, make_marmousi2_variable_q_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic  # noqa: E402
from physics_ops import (  # noqa: E402
    build_attenuation_matrix,
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import get_device, train_section_v2  # noqa: E402


def run_e3() -> dict:
    dev = get_device()
    print(f"[v2 E3] Running Q-error (+UQ) & VarQ fair comparison on {dev}", flush=True)
    t_all = time.perf_counter()

    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=15.0, seed=20261224)
    nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
    D_sta, D_obs = bm["D_sta"], bm["D_obs"]
    blind_mask, fault_mask, gentle_mask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=(3.5, 1.8), sigma_smooth=(12.0, 4.0))
    f_max = float(estimate_coherence_band(D_obs, dt=dt, min_fmax_hz=68.0)["f_max_hz"])
    sigma_s = estimate_noise_sigma(D_obs / max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8))
    lam_l1, mu_l2, lam_lat, mu_oob = 0.005, 0.05 * max(sigma_s, 0.05), 0.45 * max(sigma_s, 0.10), 4.0

    def ev(pred: np.ndarray, obs_ref: np.ndarray = D_obs) -> Dict[str, float]:
        return evaluate_2d_synthetic(pred, D_sta, obs_ref, dt, blind_mask, fault_mask, gentle_mask, 399)

    # ================================================================
    # E3b: Q-model error (Q_used in {40, 45, 50, 55, 60} vs true Q=50) + 3-point UQ ablation
    # ================================================================
    print("\n[v2 E3b] Q-model error + 3-point UQ ablation (true Q=50)", flush=True)
    e3b = {}
    for q_used in (40, 45, 50, 55, 60):
        Lq = build_attenuation_matrix(nt, dt, float(q_used))
        Tw = build_time_weight(nt, dt, float(q_used), f_dom=30.0, max_gain=4.0)

        p_aci1d, _ = aci_1d_tw_unsupervised(D_obs, Lq, Tw)
        p_acidip, _ = aci_2d_dip_tw_unsupervised(D_obs, Lq, Tw, slope_obs, coh_obs)

        o_1d = train_section_v2(
            "pcdl_1d_matched", D_obs, Lq, Tw, dt, f_max, mode="US",
            slope=slope_obs, coherency=coh_obs, epochs=110, lr=2.0e-3,
            lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=0.0, lat_type="none", mu_oob=mu_oob,
            seed=20263100 + q_used, device=dev,
        )
        o_dw = train_section_v2(
            "pcdl_2d_dipwarp", D_obs, Lq, Tw, dt, f_max, mode="US",
            slope=slope_obs, coherency=coh_obs, epochs=110, lr=2.0e-3,
            lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=lam_lat, lat_type="dip", mu_oob=mu_oob,
            seed=20263200 + q_used, device=dev,
        )
        o_st = train_section_v2(
            "pcdl_2d_struct_v2", D_obs, Lq, Tw, dt, f_max, mode="US",
            slope=slope_obs, coherency=coh_obs, epochs=110, lr=2.0e-3,
            lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=lam_lat, lat_type="dip", mu_oob=mu_oob,
            seed=20263300 + q_used, device=dev,
        )
        # 3-point log-normal Q ensemble: [0.85*Q, Q, 1.15*Q] with weights [0.25, 0.50, 0.25]
        L_uq = [
            (0.25, build_attenuation_matrix(nt, dt, float(q_used) * 0.85)),
            (0.50, Lq),
            (0.25, build_attenuation_matrix(nt, dt, float(q_used) * 1.15)),
        ]
        o_uq = train_section_v2(
            "pcdl_2d_dipwarp", D_obs, None, Tw, dt, f_max, mode="US",
            slope=slope_obs, coherency=coh_obs, L_uq=L_uq, epochs=110, lr=2.0e-3,
            lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=lam_lat, lat_type="dip", mu_oob=mu_oob,
            seed=20263400 + q_used, device=dev,
        )

        row = {
            "Q_used": q_used,
            "Q_err_pct": int(round((q_used - 50) / 50.0 * 100.0)),
            "ACI_1D_Tw_Unsup": ev(p_aci1d),
            "ACI_2D_Dip_Tw_Unsup": ev(p_acidip),
            "PCDL_1D_MatchedResBiGRU_US": ev(o_1d["pred"]),
            "PCDL_2D_StructNet_v2_US": ev(o_st["pred"]),
            "PCDL_2D_DipWarpNet_US": ev(o_dw["pred"]),
            "PCDL_2D_DipWarpNet_UQ_US": ev(o_uq["pred"]),
        }
        e3b[f"Q={q_used}"] = row
        print(
            f"  Q={q_used:2d} ({row['Q_err_pct']:+3d}%) | ACI1D_Tw={row['ACI_1D_Tw_Unsup']['snr_blind']:5.2f} | "
            f"ACIDip_Tw={row['ACI_2D_Dip_Tw_Unsup']['snr_blind']:5.2f} | 1D_M={row['PCDL_1D_MatchedResBiGRU_US']['snr_blind']:5.2f} | "
            f"Struct={row['PCDL_2D_StructNet_v2_US']['snr_blind']:5.2f} | DipWarp={row['PCDL_2D_DipWarpNet_US']['snr_blind']:5.2f} | "
            f"DipWarp+UQ={row['PCDL_2D_DipWarpNet_UQ_US']['snr_blind']:5.2f}",
            flush=True,
        )

    # ================================================================
    # E3c: Spatially & Vertically Varying Q(t,x) with FAIR T-Weighted Classical 1D & 2D Dip!
    # ================================================================
    print("\n[v2 E3c] Spatially/Vertically Varying Q(t,x) with T-weighted classical parity", flush=True)
    bm_vq = make_marmousi2_variable_q_benchmark(snr_db=15.0, seed=20261225)
    D_obs_vq, D_sta_vq = bm_vq["D_obs"], bm_vq["D_sta"]
    L_const_vq, L_blocks_vq = bm_vq["L_Q_const_approx"], bm_vq["L_blocks"]
    q_hm = float(bm_vq["Q_harm_mean"])
    slope_vq, coh_vq = estimate_structure_tensor_dip(D_obs_vq, sigma_grad=(3.5, 1.8), sigma_smooth=(12.0, 4.0))
    f_max_vq = float(estimate_coherence_band(D_obs_vq, dt=dt, min_fmax_hz=68.0)["f_max_hz"])
    sig_vq = estimate_noise_sigma(D_obs_vq / max(float(np.sqrt(np.mean(D_obs_vq ** 2))), 1e-8))
    Tw_vq = build_time_weight(nt, dt, q_hm, f_dom=30.0, max_gain=4.0)
    mu_l2_vq, lam_lat_vq = 0.05 * max(sig_vq, 0.05), 0.45 * max(sig_vq, 0.10)

    def ev_vq(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(pred, D_sta_vq, D_obs_vq, dt, blind_mask, fault_mask, gentle_mask, 399)

    e3c = {"Q_harm_mean": q_hm, "Q_min": float(bm_vq["Q_field"].min()), "Q_max": float(bm_vq["Q_field"].max())}
    e3c["Uncomp"] = ev_vq(D_obs_vq)

    # Constant-Q mismatch baselines & neural
    p_aci1d_c, _ = aci_1d_tw_unsupervised(D_obs_vq, L_const_vq, Tw_vq)
    p_acidip_c, _ = aci_2d_dip_tw_unsupervised(D_obs_vq, L_const_vq, Tw_vq, slope_vq, coh_vq)
    e3c["ACI_1D_Tw_ConstQ_Mismatch"] = ev_vq(p_aci1d_c)
    e3c["ACI_2D_Dip_Tw_ConstQ_Mismatch"] = ev_vq(p_acidip_c)

    o_dw_c = train_section_v2(
        "pcdl_2d_dipwarp", D_obs_vq, L_const_vq, Tw_vq, dt, f_max_vq, mode="US",
        slope=slope_vq, coherency=coh_vq, epochs=150, lr=2.0e-3,
        lam_l1=lam_l1, mu_l2=mu_l2_vq, lam_lat=lam_lat_vq, lat_type="dip", mu_oob=mu_oob,
        seed=20263501, device=dev,
    )
    e3c["PCDL_2D_DipWarpNet_US_ConstQ_Mismatch"] = ev_vq(o_dw_c["pred"])

    # Exact block-varying Q(t,x) — FAIR T-weighted 1D AND 2D dip-steered classical!
    p_aci1d_ex = np.empty_like(D_obs_vq)
    p_acidip_ex = np.empty_like(D_obs_vq)
    for j0, j1, Lb in L_blocks_vq:
        p_aci1d_ex[:, j0:j1], _ = aci_1d_tw_unsupervised(D_obs_vq[:, j0:j1], Lb, Tw_vq)
        p_acidip_ex[:, j0:j1], _ = aci_2d_dip_tw_unsupervised(
            D_obs_vq[:, j0:j1], Lb, Tw_vq, slope_vq[:, j0:j1], coh_vq[:, j0:j1]
        )
    e3c["ACI_1D_Tw_ExactVarQ"] = ev_vq(p_aci1d_ex)
    e3c["ACI_2D_Dip_Tw_ExactVarQ"] = ev_vq(p_acidip_ex)

    for tag, arch, ltype, llat, sd in [
        ("PCDL_1D_MatchedResBiGRU_US_ExactVarQ", "pcdl_1d_matched", "none", 0.0, 20263601),
        ("PCDL_2D_StructNet_v2_US_ExactVarQ", "pcdl_2d_struct_v2", "dip", lam_lat_vq, 20263602),
        ("PCDL_2D_DipWarpNet_US_ExactVarQ", "pcdl_2d_dipwarp", "dip", lam_lat_vq, 20263603),
    ]:
        o = train_section_v2(
            arch, D_obs_vq, None, Tw_vq, dt, f_max_vq, mode="US",
            slope=slope_vq, coherency=coh_vq, L_blocks=L_blocks_vq, epochs=110, lr=2.0e-3,
            lam_l1=lam_l1, mu_l2=mu_l2_vq, lam_lat=llat, lat_type=ltype, mu_oob=mu_oob,
            seed=sd, device=dev,
        )
        e3c[tag] = ev_vq(o["pred"])

    for k in (
        "Uncomp", "ACI_1D_Tw_ConstQ_Mismatch", "ACI_2D_Dip_Tw_ConstQ_Mismatch",
        "PCDL_2D_DipWarpNet_US_ConstQ_Mismatch",
        "ACI_1D_Tw_ExactVarQ", "ACI_2D_Dip_Tw_ExactVarQ",
        "PCDL_1D_MatchedResBiGRU_US_ExactVarQ", "PCDL_2D_StructNet_v2_US_ExactVarQ",
        "PCDL_2D_DipWarpNet_US_ExactVarQ",
    ):
        m = e3c[k]
        print(f"  [VarQ] {k:40s} | blind={m['snr_blind']:6.2f} | deep={m['snr_deep']:6.2f} | fault={m['snr_fault']:6.2f}", flush=True)

    full = {"device": str(dev), "e3b_q_error": e3b, "e3c_var_q": e3c, "total_elapsed_s": float(time.perf_counter() - t_all)}
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e3_v2.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"[v2 E3] Saved results/e3_v2.json in {full['total_elapsed_s']:.1f}s", flush=True)
    return full


if __name__ == "__main__":
    run_e3()
