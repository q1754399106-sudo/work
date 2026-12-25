"""v2 Experiment E4: Zero-leakage Real Volve F-11A Field Data with:
1. Unsupervised dominant-frequency phase datum f_ref = f_dom (shared identically by classical & neural);
2. Unsupervised coherence-band out-of-band null-space penalty strictly above f_max (protects 8-55 Hz
   in-band compensation while crushing >65 Hz neural null-space harmonics);
3. Full T-weight parity across classical ACI_1D_Tw / ACI_2D_Tw / ACI_2D_Dip_Tw and neural PCDL models.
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
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_unsupervised,
    aci_2d_tw_unsupervised,
    acs_inverse_q,
)
from datasets import load_volve_f11a_field_benchmark  # noqa: E402
from metrics import evaluate_volve_field  # noqa: E402
from physics_ops import (  # noqa: E402
    build_time_weight,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import get_device, train_section_v2  # noqa: E402


def run_e4() -> dict:
    dev = get_device()
    print(f"[v2 E4] Running real Volve F-11A zero-leakage field test on {dev}", flush=True)
    t_all = time.perf_counter()

    bm = load_volve_f11a_field_benchmark()
    dt, nt, nx = float(bm["dt"]), int(bm["nt"]), int(bm["nx"])
    tw, D_obs, q_prof, q_hm = bm["tw"], bm["D_obs"], bm["q_profile"], float(bm["q_harm_mean"])
    f_ref_dom = float(bm["f_ref_dom"])
    # Use unsupervised deep/shallow coherence band ceiling for OOB null-space cutoff
    f_max_hz = float(min(bm["band_shallow"]["f_max_hz"], 58.0))
    L_Q = bm["L_Q"]
    well_idx, ref1, ref_mask = bm["well_trace_idx"], bm["ref1"], bm["ref_mask"]

    slope_obs, coh_obs = estimate_structure_tensor_dip(
        D_obs, sigma_grad=(2.0, 1.5), sigma_smooth=(8.0, 4.0), max_slope=2.5
    )
    sigma_est = estimate_noise_sigma(D_obs)
    Tw = build_time_weight(nt, dt, q_hm, f_dom=f_ref_dom, max_gain=3.0)
    print(
        f"  Volve: {nt}x{nx}, dt={dt*1000:.1f}ms, Q_harm={q_hm:.1f}, f_ref_dom={f_ref_dom:.2f}Hz, "
        f"f_max_coh={f_max_hz:.1f}Hz, sigma_est={sigma_est:.4f}",
        flush=True,
    )

    methods: Dict[str, Dict] = {}
    plots = {
        "tw": tw,
        "D_obs": D_obs.astype(np.float32),
        "well_trace_idx": well_idx,
        "ref1": ref1.astype(np.float32),
        "ref_mask": ref_mask,
    }

    def eval_log(name: str, pred: np.ndarray, extra: Dict) -> Dict:
        m = evaluate_volve_field(pred, D_obs, dt, tw, well_idx, ref1, ref_mask)
        m.update(extra)
        print(
            f"  {name:28s} | L0={m['well_L0']:+.4f} | max_r={m['well_max_r']:+.4f} (@{m['well_lag_ms']:+.0f}ms) | "
            f"fc_d={m['deep_spec_centroid_hz']:5.2f}Hz | oob_x={m['oob_growth_vs_obs']:5.2f}x | coh_d={m['lat_coh_deep']:.3f}",
            flush=True,
        )
        return m

    methods["Uncomp"] = eval_log("Uncomp", D_obs, {"time_s": 0.0, "category": "baseline"})

    t0 = time.perf_counter()
    p_acs = acs_inverse_q(D_obs, dt=dt, q_profile=q_prof, sigma2=0.03, f_ref=f_ref_dom)
    methods["ACS"] = eval_log("ACS", p_acs, {"time_s": time.perf_counter() - t0, "category": "baseline_1d"})
    plots["ACS"] = p_acs.astype(np.float32)

    t0 = time.perf_counter()
    p_aci1d, mu1 = aci_1d_tw_unsupervised(D_obs, L_Q, Tw)
    methods["ACI_1D_Tw_Unsup"] = eval_log("ACI_1D_Tw_Unsup", p_aci1d, {"mu": mu1, "time_s": time.perf_counter() - t0, "category": "baseline_1d_tw"})
    plots["ACI_1D_Tw_Unsup"] = p_aci1d.astype(np.float32)

    t0 = time.perf_counter()
    p_aci2d, par2 = aci_2d_tw_unsupervised(D_obs, L_Q, Tw)
    methods["ACI_2D_Tw_Unsup"] = eval_log("ACI_2D_Tw_Unsup", p_aci2d, {**par2, "time_s": time.perf_counter() - t0, "category": "baseline_2d_tw"})
    plots["ACI_2D_Tw_Unsup"] = p_aci2d.astype(np.float32)

    t0 = time.perf_counter()
    p_acidip, pard = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw, slope_obs, coh_obs)
    methods["ACI_2D_Dip_Tw_Unsup"] = eval_log("ACI_2D_Dip_Tw_Unsup", p_acidip, {**pard, "time_s": time.perf_counter() - t0, "category": "baseline_2d_tw"})
    plots["ACI_2D_Dip_Tw_Unsup"] = p_acidip.astype(np.float32)

    lam_l1, mu_l2 = 0.005, 0.05 * max(sigma_est, 0.05)
    lam_lat = 0.35 * max(sigma_est, 0.08)
    # Strong frequency-selective OOB penalty strictly above f_max_hz (leaves 0..f_max_hz 100% untouched!)
    mu_oob = 25.0

    specs = [
        ("PCDL_1D_LSTM_US", "pcdl_1d_lstm", "none", 0.0, 220, 1.5e-3),
        ("PCDL_1D_MatchedResBiGRU_US", "pcdl_1d_matched", "none", 0.0, 220, 1.8e-3),
        ("PCDL_2D_IsoSmooth_v2_US", "pcdl_2d_iso_v2", "iso", lam_lat, 220, 1.8e-3),
        ("PCDL_2D_StructNet_v2_US", "pcdl_2d_struct_v2", "dip", lam_lat, 220, 1.8e-3),
        ("PCDL_2D_DipWarpNet_US", "pcdl_2d_dipwarp", "dip", lam_lat, 220, 1.8e-3),
    ]
    for k_i, (mname, arch, ltype, llat, eps, lr_v) in enumerate(specs):
        out = train_section_v2(
            arch_name=arch,
            D_obs=D_obs,
            L_Q=L_Q,
            T_weight=Tw,
            dt=dt,
            f_max_hz=f_max_hz,
            mode="US",
            slope=slope_obs,
            coherency=coh_obs,
            win_size=25,
            epochs=eps,
            lr=lr_v,
            lam_l1=lam_l1,
            mu_l2=mu_l2,
            lam_lat=llat,
            lat_type=ltype,
            mu_oob=mu_oob,
            use_morozov_stop=True,
            seed=20264000 + k_i,
            device=dev,
        )
        methods[mname] = eval_log(
            mname,
            out["pred"],
            {
                "time_s": out["train_s"],
                "n_params": out["n_params"],
                "best_epoch": out["best_epoch"],
                "grad_norms": out["grad_norm_samples"],
                "category": "pcdl_us",
            },
        )
        plots[mname] = out["pred"].astype(np.float32)

    full = {
        "device": str(dev),
        "dataset": "Volve_F11A_posthoc_curtain_v2",
        "nt": nt,
        "nx": nx,
        "dt": dt,
        "tw_range_s": [float(tw[0]), float(tw[-1])],
        "q_vsp_range": [float(q_prof.min()), float(q_prof.max())],
        "q_harm_mean": q_hm,
        "f_ref_dom_hz": f_ref_dom,
        "f_max_coh_hz": f_max_hz,
        "mu_oob": mu_oob,
        "sigma_est_scaled": sigma_est,
        "methods": methods,
        "total_elapsed_s": float(time.perf_counter() - t_all),
    }
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e4_v2.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "e4_v2_plot_data.npz", **plots)
    print(f"[v2 E4] Saved results/e4_v2.json in {full['total_elapsed_s']:.1f}s", flush=True)
    return full


if __name__ == "__main__":
    run_e4()
