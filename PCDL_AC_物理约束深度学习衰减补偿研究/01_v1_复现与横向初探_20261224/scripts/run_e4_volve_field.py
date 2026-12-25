"""Experiment E4: Zero-leakage real field data verification on North Sea Volve F-11A curtain.

Dataset: posthoc_curtain.mat (451 samples x 99 traces, dt=4 ms, tw in [1.2, 3.0] s),
VSP measured layered Q(t) = [78.5 shallow / 135.2 deep], blind well synthetic ref1 over w1 (2.08-2.95 s).

ZERO well labels are used in training or hyperparameter tuning (100% unsupervised).
Evaluates ALL 10 methods:
  Uncomp, ACS, ACI (unsupervised discrepancy), ACI_2D (unsupervised), ACI_2D_Dip (unsupervised),
  PCDL_1D_US, PCDL_1D_DipReg_US, PCDL_2D_PatchLSTM_US, PCDL_2D_IsoSmooth_US, PCDL_2D_StructNet_US.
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

from baselines import (  # noqa: E402
    aci_1d_unsupervised_lcurve_or_noise,
    aci_2d_dip_solve,
    aci_2d_grid_search,
    acs_inverse_q,
)
from datasets import load_volve_f11a_field_benchmark  # noqa: E402
from metrics import evaluate_volve_field  # noqa: E402
from physics_ops import build_time_weight, estimate_structure_tensor_dip  # noqa: E402
from trainers import get_device, train_section_model  # noqa: E402


def run_e4() -> dict:
    dev = get_device()
    print(f"[E4] Running real Volve F-11A zero-leakage field test on {dev}", flush=True)
    t_all = time.perf_counter()

    bm = load_volve_f11a_field_benchmark()
    dt = float(bm["dt"])
    nt, nx = int(bm["nt"]), int(bm["nx"])
    tw = bm["tw"]
    D_obs = bm["D_obs"]
    q_prof = bm["q_profile"]
    q_hm = float(bm["q_harm_mean"])
    L_Q = bm["L_Q"]
    well_idx = bm["well_trace_idx"]
    ref1 = bm["ref1"]
    ref_mask = bm["ref_mask"]

    # Structure tensor estimated purely from field seismic curtain (dt=4ms, ~99 traces)
    slope_obs, coh_obs = estimate_structure_tensor_dip(
        D_obs, sigma_grad=(2.0, 1.5), sigma_smooth=(8.0, 4.0), max_slope=2.5
    )

    # Unsupervised noise estimate on unit-RMS scaled curtain
    d2 = D_obs[2:, :] - 2.0 * D_obs[1:-1, :] + D_obs[:-2, :]
    sigma_est = float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))
    print(
        f"  Volve curtain: {nt}x{nx}, dt={dt*1000:.1f}ms, Q_harm={q_hm:.1f} "
        f"(layered {q_prof.min():.1f}..{q_prof.max():.1f}), sigma_est={sigma_est:.4f}",
        flush=True,
    )

    # Time balancing weight (f_dom ~ 30 Hz on Volve, bounded max_gain=3.0 for field safety)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=q_hm, f_dom=30.0, max_gain=3.0)
    # 4 ms sampling -> ~100 ms wavelet spans ~25 samples -> win_size = 25
    win_field = 25

    # Fixed physics-scaled unsupervised regularization (ZERO blind-well tuning!)
    lam_l1 = 0.005
    mu_l2 = 0.05 * max(sigma_est, 0.05)
    lam_lat = 0.45 * max(sigma_est, 0.10)

    methods_out: Dict[str, Dict] = {}
    plot_arrays = {
        "tw": tw,
        "D_obs": D_obs.astype(np.float32),
        "slope_obs": slope_obs.astype(np.float32),
        "coh_obs": coh_obs.astype(np.float32),
        "well_trace_idx": well_idx,
        "ref1": ref1.astype(np.float32),
        "ref_mask": ref_mask,
    }

    def eval_and_log(name: str, pred: np.ndarray, extra: Dict) -> Dict:
        m = evaluate_volve_field(
            pred_scaled=pred,
            obs_scaled=D_obs,
            dt=dt,
            tw=tw,
            well_trace_idx=well_idx,
            ref1=ref1,
            ref_mask=ref_mask,
        )
        m.update(extra)
        print(
            f"  {name:24s} | L0={m['well_L0']:+.4f} | max_r={m['well_max_r']:+.4f} (@{m['well_lag_ms']:+.0f}ms) | "
            f"fc_deep={m['deep_spec_centroid_hz']:5.2f}Hz | oob_x={m['oob_growth_vs_obs']:5.2f}x | "
            f"coh_d={m['lat_coh_deep']:.3f} | dRMS={m['rms_delta_vs_obs']:.3f}",
            flush=True,
        )
        return m

    # 1. Uncomp
    methods_out["Uncomp"] = eval_and_log("Uncomp", D_obs, {"time_s": 0.0, "category": "baseline"})

    # 2. ACS (Wang 2006 with conservative field sigma2 = 0.03)
    t0 = time.perf_counter()
    p_acs = acs_inverse_q(D_obs, dt=dt, q_profile=q_prof, sigma2=0.03)
    methods_out["ACS"] = eval_and_log("ACS", p_acs, {"time_s": time.perf_counter() - t0, "sigma2": 0.03, "category": "baseline_1d"})
    plot_arrays["ACS"] = p_acs.astype(np.float32)

    # 3. ACI (Unsupervised discrepancy principle)
    t0 = time.perf_counter()
    p_aci, mu_aci = aci_1d_unsupervised_lcurve_or_noise(D_obs, L_Q)
    methods_out["ACI"] = eval_and_log("ACI", p_aci, {"time_s": time.perf_counter() - t0, "mu": mu_aci, "category": "baseline_1d"})
    plot_arrays["ACI"] = p_aci.astype(np.float32)

    # 4. ACI_2D (Unsupervised noise-matched 2D DCT-II)
    t0 = time.perf_counter()
    p_aci2d, par2d = aci_2d_grid_search(D_obs, L_Q, d_val_truth=None, val_idx=None)
    methods_out["ACI_2D"] = eval_and_log("ACI_2D", p_aci2d, {"time_s": time.perf_counter() - t0, **par2d, "category": "baseline_2d"})
    plot_arrays["ACI_2D"] = p_aci2d.astype(np.float32)

    # 5. ACI_2D_Dip (Unsupervised dip-steered CG with same noise-matched weights)
    t0 = time.perf_counter()
    p_aci2d_dip = aci_2d_dip_solve(
        D_obs, L_Q, slope=slope_obs, coherency=coh_obs, mu_t=par2d["mu_t"], mu_dip=par2d["mu_x"], maxiter=60
    )
    methods_out["ACI_2D_Dip"] = eval_and_log(
        "ACI_2D_Dip", p_aci2d_dip, {"time_s": time.perf_counter() - t0, "mu_t": par2d["mu_t"], "mu_dip": par2d["mu_x"], "category": "baseline_2d"}
    )
    plot_arrays["ACI_2D_Dip"] = p_aci2d_dip.astype(np.float32)

    # 6-10. Unsupervised PCDL ladder (100% zero well labels)
    us_specs = [
        ("PCDL_1D_US", "pcdl_1d", "none", 0.0, 260, 1.5e-3),
        ("PCDL_1D_DipReg_US", "pcdl_1d", "dip", lam_lat, 260, 1.5e-3),
        ("PCDL_2D_PatchLSTM_US", "pcdl_2d_patch_lstm", "dip", lam_lat, 260, 1.5e-3),
        ("PCDL_2D_IsoSmooth_US", "pcdl_2d_iso_smooth", "iso", lam_lat, 320, 2.0e-3),
        ("PCDL_2D_StructNet_US", "pcdl_2d_struct_net", "dip", lam_lat, 320, 2.0e-3),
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
            win_size=win_field,
            epochs=eps,
            lr_un=lr_u,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=llat,
            lat_type=ltype,
            seed=20262000 + k_i,
            device=dev,
        )
        methods_out[mname] = eval_and_log(
            mname,
            out["pred"],
            {
                "time_s": out["train_s"],
                "infer_s": out["infer_s"],
                "n_params": out["n_params"],
                "lam_lat": llat,
                "lat_type": ltype,
                "grad_norms": out["grad_norm_samples"],
                "category": "pcdl_us",
            },
        )
        plot_arrays[mname] = out["pred"].astype(np.float32)

    full = {
        "device": str(dev),
        "dataset": "Volve_F11A_posthoc_curtain",
        "nt": nt,
        "nx": nx,
        "dt": dt,
        "tw_range_s": [float(tw[0]), float(tw[-1])],
        "q_vsp_range": [float(q_prof.min()), float(q_prof.max())],
        "q_harm_mean": q_hm,
        "sigma_est_scaled": sigma_est,
        "win_field": win_field,
        "methods": methods_out,
        "total_elapsed_s": float(time.perf_counter() - t_all),
    }
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e4_volve_field.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "e4_plot_data.npz", **plot_arrays)
    print(f"[E4] Saved results/e4_volve_field.json in {full['total_elapsed_s']:.1f}s", flush=True)
    return full


if __name__ == "__main__":
    run_e4()
