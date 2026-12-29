"""v2 Experiment E2: Fair Head-to-Head Marmousi-II Benchmark (15 dB & 5 dB, 3 Independent Seeds).

Strict fairness parity:
- Classical baselines (`ACI_1D_Tw_Unsup`, `ACI_2D_Tw_Unsup`, `ACI_2D_Dip_Tw_Unsup`,
  `ACI_2D_Dip_Tw_StratVal`, `ACI_1D_Tw_Oracle`, `ACI_2D_Dip_Tw_Oracle`) ALL receive the EXACT
  SAME shallow-deep weight vector T(tau) as neural models.
- Stratified 2-zone validation (1 fault-core trace + 1 gentle-flank trace) removes v1's
  flat-trace-600 strawman bias; 697 traces strictly blind.
- Strictly-1D matched control (`PCDL_1D_MatchedResBiGRU_US`) isolates pure lateral gain.
- ALL neural models run across 3 independent seeds (20261224, 20261225, 20261226) reporting mean±std.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (  # noqa: E402
    aci_1d_tw_oracle,
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_search,
    aci_2d_dip_tw_unsupervised,
    aci_2d_tw_unsupervised,
    acs_inverse_q,
)
from datasets import make_marmousi2_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic  # noqa: E402
from physics_ops import (  # noqa: E402
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import get_device, train_section_v2  # noqa: E402

SEEDS_3 = (20261224, 20261225, 20261226)
METRIC_KEYS = (
    "snr_full", "snr_blind", "mse_blind", "snr_shallow", "snr_deep",
    "snr_fault", "snr_fault_deep", "snr_gentle", "mean_l0_blind",
    "probe_L0", "probe_max_r", "probe_lag_ms",
    "deep_spec_centroid_hz", "deep_oob_ratio", "lat_coh_deep", "rms_delta_vs_obs",
)


def _summarize_runs(runs: List[Dict]) -> Dict:
    out: Dict[str, object] = {"n_seeds": len(runs), "per_seed": runs}
    for k in METRIC_KEYS:
        vals = [float(r[k]) for r in runs]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    out["time_s"] = float(np.mean([float(r["time_s"]) for r in runs]))
    out["n_params"] = int(runs[0].get("n_params", 0))
    out["best_epochs"] = [int(r.get("best_epoch", 0)) for r in runs]
    out["grad_norms"] = runs[0].get("grad_norms", [])
    return out


def run_regime(snr_db: float, data_seed: int, dev) -> Tuple[Dict, Dict]:
    print(f"\n[v2 E2] === Marmousi-II SNR={snr_db} dB (3-seed fair head-to-head) ===", flush=True)
    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=data_seed)
    nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
    D_sta, D_obs, L_Q = bm["D_sta"], bm["D_obs"], bm["L_Q"]
    train_idx = bm["train_idx"]          # [99]
    val_indices = bm["val_indices"]      # 2 traces: 1 fault + 1 gentle
    blind_mask = bm["blind_mask"]        # 697 strict blind traces
    fault_mask = bm["fault_mask"]
    gentle_mask = bm["gentle_mask"]

    # Unsupervised data-driven bandlimit f_max & structure tensor strictly from D_obs
    band = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(0, nt), min_fmax_hz=68.0)
    f_max_hz = float(band["f_max_hz"])
    sig_g = (3.5, 1.8) if snr_db >= 10.0 else (5.0, 2.5)
    sig_s = (12.0, 4.0) if snr_db >= 10.0 else (16.0, 6.0)
    t_st0 = time.perf_counter()
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=sig_g, sigma_smooth=sig_s, max_slope=3.5)
    t_st = time.perf_counter() - t_st0

    obs_rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    sigma_est_scaled = estimate_noise_sigma(D_obs / obs_rms)

    # IDENTICAL shallow-deep weight Tw shared by EVERY classical and neural method!
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0 if snr_db >= 10.0 else 3.0)
    print(f"  f_max_coh={f_max_hz:.1f} Hz | val_indices={val_indices} | n_blind={int(blind_mask.sum())} | sigma_scaled={sigma_est_scaled:.4f}", flush=True)

    def ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(pred, D_sta, D_obs, dt, blind_mask, fault_mask, gentle_mask, 399)

    def log_row(name: str, m: Dict, is_multi: bool = False) -> None:
        sd_b = f"±{m['snr_blind_std']:.2f}" if is_multi else "     "
        sd_f = f"±{m['snr_fault_std']:.2f}" if is_multi else "     "
        print(
            f"  {name:28s} | blind={m['snr_blind']:5.2f}{sd_b} | deep={m['snr_deep']:5.2f} | "
            f"fault={m['snr_fault']:5.2f}{sd_f} | gentle={m['snr_gentle']:5.2f} | "
            f"OOB={m['deep_oob_ratio']:.4f} | p400 L0={m['probe_L0']:.4f} ({m['probe_lag_ms']:+.0f}ms)",
            flush=True,
        )

    methods: Dict[str, Dict] = {}
    plots: Dict[str, np.ndarray] = {
        "D_sta": D_sta.astype(np.float32),
        "D_obs": D_obs.astype(np.float32),
        "fault_mask": fault_mask,
        "gentle_mask": gentle_mask,
        "blind_mask": blind_mask,
    }

    # ==================== CLASSICAL BASELINES (FULL T-WEIGHT PARITY) ====================
    methods["Uncomp"] = {**ev(D_obs), "time_s": 0.0, "category": "baseline"}
    log_row("Uncomp", methods["Uncomp"])

    sigma2_acs = 0.025 if snr_db >= 10.0 else 0.08
    t0 = time.perf_counter()
    p_acs = acs_inverse_q(D_obs, dt=dt, q_profile=50.0, sigma2=sigma2_acs)
    methods["ACS"] = {**ev(p_acs), "time_s": time.perf_counter() - t0, "category": "baseline_1d"}
    log_row("ACS", methods["ACS"])

    t0 = time.perf_counter()
    p_aci_unw, mu_unw = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=None)
    methods["ACI_1D_Unweighted"] = {**ev(p_aci_unw), "mu": mu_unw, "time_s": time.perf_counter() - t0, "category": "baseline_1d"}
    log_row("ACI_1D_Unweighted", methods["ACI_1D_Unweighted"])

    t0 = time.perf_counter()
    p_aci1d_tw, mu_1d_tw = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    methods["ACI_1D_Tw_Unsup"] = {**ev(p_aci1d_tw), "mu": mu_1d_tw, "time_s": time.perf_counter() - t0, "category": "baseline_1d_tw"}
    plots["ACI_1D_Tw_Unsup"] = p_aci1d_tw.astype(np.float32)
    log_row("ACI_1D_Tw_Unsup", methods["ACI_1D_Tw_Unsup"])

    t0 = time.perf_counter()
    p_aci2d_tw, par_2d = aci_2d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    methods["ACI_2D_Tw_Unsup"] = {**ev(p_aci2d_tw), **par_2d, "time_s": time.perf_counter() - t0, "category": "baseline_2d_tw"}
    plots["ACI_2D_Tw_Unsup"] = p_aci2d_tw.astype(np.float32)
    log_row("ACI_2D_Tw_Unsup", methods["ACI_2D_Tw_Unsup"])

    t0 = time.perf_counter()
    p_dip_tw_u, par_dip_u = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope_obs, coherency=coh_obs)
    methods["ACI_2D_Dip_Tw_Unsup"] = {**ev(p_dip_tw_u), **par_dip_u, "time_s": time.perf_counter() - t0 + t_st, "category": "baseline_2d_tw"}
    plots["ACI_2D_Dip_Tw_Unsup"] = p_dip_tw_u.astype(np.float32)
    log_row("ACI_2D_Dip_Tw_Unsup", methods["ACI_2D_Dip_Tw_Unsup"])

    t0 = time.perf_counter()
    p_dip_sv, par_dip_sv = aci_2d_dip_tw_search(D_obs, D_sta, L_Q, Tw, slope_obs, coh_obs, eval_indices=val_indices)
    methods["ACI_2D_Dip_Tw_StratVal"] = {**ev(p_dip_sv), **par_dip_sv, "time_s": time.perf_counter() - t0 + t_st, "category": "baseline_2d_tw_val"}
    log_row("ACI_2D_Dip_Tw_StratVal", methods["ACI_2D_Dip_Tw_StratVal"])

    p_1d_or, mu_1d_or = aci_1d_tw_oracle(D_obs, D_sta, L_Q, Tw, eval_mask=blind_mask)
    methods["ACI_1D_Tw_Oracle"] = {**ev(p_1d_or), "mu": mu_1d_or, "time_s": 0.0, "category": "oracle"}
    log_row("ACI_1D_Tw_Oracle", methods["ACI_1D_Tw_Oracle"])

    p_dip_or, par_dip_or = aci_2d_dip_tw_search(D_obs, D_sta, L_Q, Tw, slope_obs, coh_obs, eval_indices=np.where(blind_mask)[0])
    methods["ACI_2D_Dip_Tw_Oracle"] = {**ev(p_dip_or), **par_dip_or, "time_s": 0.0, "category": "oracle"}
    log_row("ACI_2D_Dip_Tw_Oracle", methods["ACI_2D_Dip_Tw_Oracle"])

    # ==================== NEURAL MODELS (3 INDEPENDENT SEEDS, ZERO LEAKAGE) ====================
    lam_l1 = 0.005
    mu_l2 = 0.05 * max(sigma_est_scaled, 0.05)
    lam_lat = 0.45 * max(sigma_est_scaled, 0.10)
    mu_oob = 4.0  # Data-driven out-of-band null-space penalty strictly above f_max_hz

    D_labels = {train_idx[0]: D_sta[:, train_idx[0]]}
    val_labels = {vi: D_sta[:, vi] for vi in val_indices}

    neural_specs = [
        ("PCDL_1D_LSTM_US", "pcdl_1d_lstm", "US", "none", 0.0, 110, 1.5e-3),
        ("PCDL_1D_MatchedResBiGRU_US", "pcdl_1d_matched", "US", "none", 0.0, 110, 2.0e-3),
        ("PCDL_2D_IsoSmooth_v2_US", "pcdl_2d_iso_v2", "US", "iso", lam_lat, 110, 2.0e-3),
        ("PCDL_2D_StructNet_v2_US", "pcdl_2d_struct_v2", "US", "dip", lam_lat, 110, 2.0e-3),
        ("PCDL_2D_DipWarpNet_US", "pcdl_2d_dipwarp", "US", "dip", lam_lat, 110, 2.0e-3),
        ("PCDL_2D_DipWarpNet_SS", "pcdl_2d_dipwarp", "SS", "dip", lam_lat, 110, 2.0e-3),
    ]

    for m_i, (mname, arch, mode, ltype, llat, eps, lr_v) in enumerate(neural_specs):
        seed_runs = []
        for s_i, sd in enumerate(SEEDS_3):
            out = train_section_v2(
                arch_name=arch,
                D_obs=D_obs,
                L_Q=L_Q,
                T_weight=Tw,
                dt=dt,
                f_max_hz=f_max_hz,
                mode=mode,
                D_labels=D_labels if mode == "SS" else None,
                val_labels=val_labels if mode == "SS" else None,
                slope=slope_obs,
                coherency=coh_obs,
                win_size=42,
                epochs=eps,
                lr=lr_v,
                lam_l1=lam_l1,
                mu_l2=mu_l2,
                lam_lat=llat,
                lat_type=ltype,
                mu_oob=mu_oob,
                alpha_su=0.15,
                use_morozov_stop=True,
                seed=sd + 100 * m_i,
                device=dev,
            )
            m = ev(out["pred"])
            m.update(
                {
                    "seed": sd + 100 * m_i,
                    "time_s": out["train_s"] + (t_st if ltype == "dip" or "DipWarp" in mname or "StructNet" in mname else 0.0),
                    "n_params": out["n_params"],
                    "best_epoch": out["best_epoch"],
                    "grad_norms": out["grad_norm_samples"],
                }
            )
            seed_runs.append(m)
            if s_i == 0 and mname in (
                "PCDL_1D_MatchedResBiGRU_US",
                "PCDL_2D_IsoSmooth_v2_US",
                "PCDL_2D_StructNet_v2_US",
                "PCDL_2D_DipWarpNet_US",
            ):
                plots[mname] = out["pred"].astype(np.float32)

        summ = _summarize_runs(seed_runs)
        summ["category"] = "pcdl_ss" if mode == "SS" else "pcdl_us"
        methods[mname] = summ
        log_row(mname, summ, is_multi=True)

    meta = {
        "snr_db": snr_db,
        "Q_true": 50.0,
        "nt": nt,
        "nx": nx,
        "dt": dt,
        "f_max_coh_hz": f_max_hz,
        "train_idx": train_idx,
        "val_indices": val_indices,
        "n_blind": int(blind_mask.sum()),
        "sigma_est_scaled": sigma_est_scaled,
        "lam_l1": lam_l1,
        "mu_l2": mu_l2,
        "lam_lat": lam_lat,
        "mu_oob": mu_oob,
        "seeds": list(SEEDS_3),
        "methods": methods,
    }
    return meta, plots


def run_e2() -> dict:
    dev = get_device()
    print(f"[v2 E2] Running on {dev}", flush=True)
    t0 = time.perf_counter()
    res15, p15 = run_regime(15.0, 20261224, dev)
    res05, p05 = run_regime(5.0, 20261225, dev)

    full = {"device": str(dev), "e2a_15db": res15, "e2b_5db": res05, "total_elapsed_s": float(time.perf_counter() - t0)}
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e2_v2.json").write_text(json.dumps(full, indent=2), encoding="utf-8")

    npz = {}
    for k, v in p15.items():
        npz[f"s15_{k}"] = v
    for k, v in p05.items():
        npz[f"s05_{k}"] = v
    np.savez_compressed(out_dir / "e2_v2_plot_data.npz", **npz)
    print(f"[v2 E2] Saved results/e2_v2.json in {full['total_elapsed_s']:.1f}s", flush=True)
    return full


if __name__ == "__main__":
    run_e2()
