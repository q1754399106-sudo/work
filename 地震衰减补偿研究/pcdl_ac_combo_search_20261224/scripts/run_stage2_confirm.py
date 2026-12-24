"""Stage 2: 3-Seed Confirmation, Stress Tests (Q-Error & VarQ), Volve 3-Seed, and Ablations (+lam_lat & +SS).

Reads mechanical promotion list directly from `results/stage1_screen.json` (zero manual selection).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (  # noqa: E402
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_unsupervised,
)
from datasets import (  # noqa: E402
    load_volve_f11a_field_benchmark,
    make_marmousi2_benchmark,
    make_marmousi2_variable_q_benchmark,
)
from metrics import evaluate_2d_synthetic, evaluate_volve_field  # noqa: E402
from models import precompute_hqs_context  # noqa: E402
from physics_ops import (  # noqa: E402
    build_attenuation_matrix,
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import estimate_unsupervised_rho_init, get_device, train_combo_model  # noqa: E402

SEEDS_3 = (20261224, 20261225, 20261226)
SYN_KEYS = (
    "snr_full", "snr_blind", "mse_blind", "snr_shallow", "snr_deep",
    "snr_fault", "snr_fault_deep", "snr_gentle", "mean_l0_blind",
    "probe_L0", "probe_max_r", "probe_lag_ms",
    "deep_spec_centroid_hz", "deep_oob_ratio", "lat_coh_deep", "rms_delta_vs_obs",
)
VOLVE_KEYS = (
    "well_L0", "well_max_r", "well_lag_ms", "deep_spec_centroid_hz",
    "deep_spec_slope_db_hz", "deep_oob_ratio", "oob_growth_vs_obs",
    "lat_coh_deep", "lat_coh_full", "rms_delta_vs_obs",
)


def _summarize(runs: List[Dict], keys: tuple) -> Dict:
    out: Dict[str, object] = {"n_seeds": len(runs), "per_seed": runs}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    out["time_s"] = float(np.mean([float(r["time_s"]) for r in runs]))
    out["n_params"] = int(runs[0].get("n_params", 0))
    out["best_epochs"] = [int(r.get("best_epoch", 0)) for r in runs]
    out["grad_norms"] = runs[0].get("grad_norms", [])
    return out


def run_marmousi_3seed(promoted_ids: List[str], top3_ids: List[str], snr_db: float, data_seed: int, dev) -> Tuple[Dict, Dict]:
    print(f"\n[STAGE 2A] === Marmousi-II {snr_db:.0f} dB (3 seeds on {len(promoted_ids)} finalists + ablations) ===", flush=True)
    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=data_seed)
    nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
    D_sta, D_obs, L_Q = bm["D_sta"], bm["D_obs"], bm["L_Q"]
    train_idx, val_indices = bm["train_idx"], bm["val_indices"]
    blind_mask, fault_mask, gentle_mask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]

    band = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(0, nt), min_fmax_hz=68.0)
    f_max_hz = float(band["f_max_hz"])
    sig_g = (3.5, 1.8) if snr_db >= 10.0 else (5.0, 2.5)
    sig_s = (12.0, 4.0) if snr_db >= 10.0 else (16.0, 6.0)
    t_st0 = time.perf_counter()
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=sig_g, sigma_smooth=sig_s, max_slope=3.5)
    t_st = time.perf_counter() - t_st0

    Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0 if snr_db >= 10.0 else 3.0)
    obs_rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_rms
    sigma_est = estimate_noise_sigma(Y_norm)
    rho_init = estimate_unsupervised_rho_init(Y_norm, Tw, L_Q, None)
    hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

    lam_l1 = 0.005
    mu_l2 = 0.05 * max(sigma_est, 0.05)
    mu_oob = 4.0
    D_labels = {train_idx[0]: D_sta[:, train_idx[0]]}
    val_labels = {vi: D_sta[:, vi] for vi in val_indices}

    def ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(pred, D_sta, D_obs, dt, blind_mask, fault_mask, gentle_mask, 399)

    finalists: Dict[str, Dict] = {}
    plots: Dict[str, np.ndarray] = {}
    for m_i, cid in enumerate(promoted_ids):
        tk, xk = cid.split("__")
        runs = []
        for s_i, sd in enumerate(SEEDS_3):
            out = train_combo_model(
                t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt, f_max_hz=f_max_hz,
                slope=slope_obs, coherency=coh_obs, mode="US",
                hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
                epochs=180, lr=2.0e-3, lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=0.0, mu_oob=mu_oob,
                use_morozov_barrier=True, seed=sd + 100 * m_i, device=dev,
            )
            m = ev(out["pred"])
            m.update({
                "seed": sd + 100 * m_i, "time_s": float(out["train_s"]) + (t_st if xk != "X0_None_1D" else 0.0),
                "n_params": out["n_params"], "best_epoch": out["best_epoch"], "grad_norms": out["grad_norms"],
            })
            runs.append(m)
            if s_i == 0:
                plots[cid] = out["pred"].astype(np.float32)
        summ = _summarize(runs, SYN_KEYS)
        summ.update({"t_key": tk, "x_key": xk})
        finalists[cid] = summ
        print(
            f"  [3-seed] {cid:34s} | blind={summ['snr_blind']:5.2f}±{summ['snr_blind_std']:.2f} | "
            f"deep={summ['snr_deep']:5.2f}±{summ['snr_deep_std']:.2f} | fault={summ['snr_fault']:5.2f}±{summ['snr_fault_std']:.2f} | "
            f"gentle={summ['snr_gentle']:5.2f} | OOB={summ['deep_oob_ratio']:.4f} | ep={summ['best_epochs']}",
            flush=True,
        )

    # Stage 2D Ablations on Top-3: (+lam_lat > 0) and (+SS 1-trace label)
    lam_lat_mild = 0.20 * max(sigma_est, 0.10)
    ablations: Dict[str, Dict] = {}
    for a_i, cid in enumerate(top3_ids):
        tk, xk = cid.split("__")
        # 1. +lam_lat > 0 ablation
        out_lat = train_combo_model(
            t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt, f_max_hz=f_max_hz,
            slope=slope_obs, coherency=coh_obs, mode="US",
            hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
            rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
            epochs=180, lr=2.0e-3, lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=lam_lat_mild, mu_oob=mu_oob,
            use_morozov_barrier=True, seed=20261224 + 500 + a_i, device=dev,
        )
        m_lat = ev(out_lat["pred"])
        m_lat.update({"lam_lat": lam_lat_mild, "best_epoch": out_lat["best_epoch"], "time_s": out_lat["train_s"]})
        ablations[f"{cid}__plus_lam_lat"] = m_lat
        print(
            f"  [+lam_lat] {cid:32s} | blind={m_lat['snr_blind']:5.2f} (vs 0-lat {finalists[cid]['snr_blind']:5.2f}) | "
            f"fault={m_lat['snr_fault']:5.2f} | gentle={m_lat['snr_gentle']:5.2f}",
            flush=True,
        )

        # 2. +SS 1-trace semi-supervised ablation (val_indices=[300, 599], 697 blind)
        out_ss = train_combo_model(
            t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt, f_max_hz=f_max_hz,
            slope=slope_obs, coherency=coh_obs, mode="SS", D_labels=D_labels, val_labels=val_labels,
            hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
            rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
            epochs=180, lr=2.0e-3, lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=0.0, mu_oob=mu_oob,
            alpha_su=0.15, use_morozov_barrier=False, seed=20261224 + 600 + a_i, device=dev,
        )
        m_ss = ev(out_ss["pred"])
        m_ss.update({"alpha_su": 0.15, "best_epoch": out_ss["best_epoch"], "time_s": out_ss["train_s"]})
        ablations[f"{cid}__SS"] = m_ss
        print(
            f"  [+SS 1tr]  {cid:32s} | blind={m_ss['snr_blind']:5.2f} (vs US {finalists[cid]['snr_blind']:5.2f}) | "
            f"fault={m_ss['snr_fault']:5.2f} | deep={m_ss['snr_deep']:5.2f}",
            flush=True,
        )

    return {"snr_db": snr_db, "lam_lat_mild": lam_lat_mild, "finalists": finalists, "ablations": ablations}, plots


def run_volve_3seed(promoted_ids: List[str], dev) -> Dict:
    print(f"\n[STAGE 2B] === Volve F-11A 3-Seed Real-Field Confirmation ({len(promoted_ids)} finalists) ===", flush=True)
    vf = load_volve_f11a_field_benchmark()
    D_obs, L_Q, tw, dt = vf["D_obs"], vf["L_Q"], vf["tw"], float(vf["dt"])
    nt = int(vf["nt"])
    f_ref_dom, f_max_hz = float(vf["f_ref_dom"]), float(vf["band_shallow"]["f_max_hz"])
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=(2.5, 1.5), sigma_smooth=(8.0, 3.0), max_slope=2.5)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(vf["q_harm_mean"]), f_dom=f_ref_dom, max_gain=2.5)
    obs_rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_rms
    rho_init = estimate_unsupervised_rho_init(Y_norm, Tw, L_Q, None)
    hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

    def ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_volve_field(pred, D_obs, dt, tw, vf["well_trace_idx"], vf["ref1"], vf["ref_mask"])

    finalists = {}
    for m_i, cid in enumerate(promoted_ids):
        tk, xk = cid.split("__")
        runs = []
        for sd in SEEDS_3:
            out = train_combo_model(
                t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt, f_max_hz=f_max_hz,
                slope=slope_obs, coherency=coh_obs, mode="US",
                hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
                win_size=21, epochs=200, lr=1.5e-3, lam_l1=0.005, mu_l2=0.02, lam_lat=0.0, mu_oob=25.0,
                use_morozov_barrier=True, seed=sd + 100 * m_i, device=dev,
            )
            m = ev(out["pred"])
            m.update({"seed": sd + 100 * m_i, "time_s": out["train_s"], "n_params": out["n_params"], "best_epoch": out["best_epoch"], "grad_norms": out["grad_norms"]})
            runs.append(m)
        summ = _summarize(runs, VOLVE_KEYS)
        summ.update({"t_key": tk, "x_key": xk})
        finalists[cid] = summ
        print(
            f"  [Volve 3s] {cid:34s} | L0={summ['well_L0']:+.4f}±{summ['well_L0_std']:.4f} ({summ['well_lag_ms']:+.1f}ms) | "
            f"fc_d={summ['deep_spec_centroid_hz']:.2f}Hz | OOB={summ['oob_growth_vs_obs']:.2f}±{summ['oob_growth_vs_obs_std']:.2f}x",
            flush=True,
        )
    return {"finalists": finalists}


def run_stress_tests(stress_ids: List[str], dev) -> Dict:
    # --- E3b: Q-error stress test (true Q=50, assumed Q=40,45,50,55,60) ---
    print(f"\n[STAGE 2C-1] === E3b Q-Model Error Stress Test ({stress_ids}) ===", flush=True)
    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=15.0, seed=20261224)
    nt, dt = int(bm["nt"]), float(bm["dt"])
    D_sta, D_obs = bm["D_sta"], bm["D_obs"]
    blind_mask, fault_mask, gentle_mask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]
    f_max_hz = float(estimate_coherence_band(D_obs, dt=dt, min_fmax_hz=68.0)["f_max_hz"])
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=(3.5, 1.8), sigma_smooth=(12.0, 4.0), max_slope=3.5)
    obs_rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_rms
    sigma_est = estimate_noise_sigma(Y_norm)
    mu_l2 = 0.05 * max(sigma_est, 0.05)

    def ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(pred, D_sta, D_obs, dt, blind_mask, fault_mask, gentle_mask, 399)

    q_err: Dict[str, Dict] = {}
    for q_ass in (40, 45, 50, 55, 60):
        L_ass = build_attenuation_matrix(nt=nt, dt=dt, q_profile=float(q_ass))
        Tw_ass = build_time_weight(nt=nt, dt=dt, q_eff=float(q_ass), f_dom=30.0, max_gain=4.0)
        p_1d, _ = aci_1d_tw_unsupervised(D_obs, L_ass, Tw=Tw_ass)
        p_dip, _ = aci_2d_dip_tw_unsupervised(D_obs, L_ass, Tw=Tw_ass, slope=slope_obs, coherency=coh_obs)
        row = {"Q_assumed": q_ass, "Q_err_pct": int(round((q_ass - 50) / 50 * 100)), "ACI_1D_Tw_Unsup": ev(p_1d), "ACI_2D_Dip_Tw_Unsup": ev(p_dip)}

        rho_init = estimate_unsupervised_rho_init(Y_norm, Tw_ass, L_ass, None)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw_ass, L_Q=L_ass, device=dev)
        parts = [f"ACI1D_Tw={row['ACI_1D_Tw_Unsup']['snr_blind']:5.2f}", f"ACIDip_Tw={row['ACI_2D_Dip_Tw_Unsup']['snr_blind']:5.2f}"]
        for i_c, cid in enumerate(stress_ids):
            tk, xk = cid.split("__")
            out = train_combo_model(
                t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_ass, T_weight=Tw_ass, dt=dt, f_max_hz=f_max_hz,
                slope=slope_obs, coherency=coh_obs, mode="US",
                hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
                epochs=180, lr=2.0e-3, lam_l1=0.005, mu_l2=mu_l2, lam_lat=0.0, mu_oob=4.0,
                use_morozov_barrier=True, seed=20261224 + 800 + q_ass + i_c, device=dev,
            )
            row[cid] = ev(out["pred"])
            parts.append(f"{cid.split('__')[0][:2]}+{cid.split('__')[1][:2]}={row[cid]['snr_blind']:5.2f}")
        q_err[f"Q={q_ass}"] = row
        print(f"  Q={q_ass} ({row['Q_err_pct']:+3d}%) | " + " | ".join(parts), flush=True)

    # --- E3c: Spatially/Vertically Varying Q(t,x) with full T-weighted parity ---
    print(f"\n[STAGE 2C-2] === E3c Spatially/Vertically Varying Q(t,x) ({stress_ids}) ===", flush=True)
    bm_v = make_marmousi2_variable_q_benchmark(snr_db=15.0, seed=20261225)
    D_sta_v, D_obs_v, L_blocks = bm_v["D_sta"], bm_v["D_obs"], bm_v["L_blocks"]
    nt_v, dt_v = int(bm_v["nt"]), float(bm_v["dt"])
    bm_m, fm_m, gm_m = bm_v["blind_mask"], bm_v["fault_mask"], bm_v["gentle_mask"]
    f_max_v = float(estimate_coherence_band(D_obs_v, dt=dt_v, min_fmax_hz=68.0)["f_max_hz"])
    slope_v, coh_v = estimate_structure_tensor_dip(D_obs_v, sigma_grad=(3.5, 1.8), sigma_smooth=(12.0, 4.0), max_slope=3.5)
    Tw_v = build_time_weight(nt=nt_v, dt=dt_v, q_eff=float(bm_v["Q_harm_mean"]), f_dom=30.0, max_gain=4.0)
    Y_norm_v = D_obs_v / max(float(np.sqrt(np.mean(D_obs_v ** 2))), 1e-8)
    sigma_v = estimate_noise_sigma(Y_norm_v)
    mu_l2_v = 0.05 * max(sigma_v, 0.05)

    def ev_v(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(pred, D_sta_v, D_obs_v, dt_v, bm_m, fm_m, gm_m, 399)

    var_q: Dict[str, object] = {
        "Q_min": float(np.min(bm_v["Q_field"])),
        "Q_max": float(np.max(bm_v["Q_field"])),
        "Q_harm_mean": float(bm_v["Q_harm_mean"]),
        "Uncomp": ev_v(D_obs_v),
    }
    p_cl1 = np.empty_like(D_obs_v)
    p_cl2 = np.empty_like(D_obs_v)
    for j0, j1, Lb in L_blocks:
        p_cl1[:, j0:j1], _ = aci_1d_tw_unsupervised(D_obs_v[:, j0:j1], Lb, Tw=Tw_v)
        p_cl2[:, j0:j1], _ = aci_2d_dip_tw_unsupervised(D_obs_v[:, j0:j1], Lb, Tw=Tw_v, slope=slope_v[:, j0:j1], coherency=coh_v[:, j0:j1])
    var_q["ACI_1D_Tw_ExactVarQ"] = ev_v(p_cl1)
    var_q["ACI_2D_Dip_Tw_ExactVarQ"] = ev_v(p_cl2)
    print(f"  [VarQ] ACI_1D_Tw_ExactVarQ               | blind={var_q['ACI_1D_Tw_ExactVarQ']['snr_blind']:5.2f} | deep={var_q['ACI_1D_Tw_ExactVarQ']['snr_deep']:5.2f} | fault={var_q['ACI_1D_Tw_ExactVarQ']['snr_fault']:5.2f}", flush=True)
    print(f"  [VarQ] ACI_2D_Dip_Tw_ExactVarQ           | blind={var_q['ACI_2D_Dip_Tw_ExactVarQ']['snr_blind']:5.2f} | deep={var_q['ACI_2D_Dip_Tw_ExactVarQ']['snr_deep']:5.2f} | fault={var_q['ACI_2D_Dip_Tw_ExactVarQ']['snr_fault']:5.2f}", flush=True)

    rho_v = estimate_unsupervised_rho_init(Y_norm_v, Tw_v, None, L_blocks)
    hqs_v = precompute_hqs_context(Y_norm_v, Tw_v, L_blocks=L_blocks, device=dev)
    for i_c, cid in enumerate(stress_ids):
        tk, xk = cid.split("__")
        out = train_combo_model(
            t_key=tk, x_key=xk, D_obs=D_obs_v, L_Q=None, L_blocks=L_blocks, T_weight=Tw_v, dt=dt_v, f_max_hz=f_max_v,
            slope=slope_v, coherency=coh_v, mode="US",
            hqs_ctx_cached=hqs_v if tk == "T4_UnrolledProx" else None,
            rho_init_cached=rho_v if tk == "T4_UnrolledProx" else None,
            epochs=180, lr=2.0e-3, lam_l1=0.005, mu_l2=mu_l2_v, lam_lat=0.0, mu_oob=4.0,
            use_morozov_barrier=True, seed=20261225 + 900 + i_c, device=dev,
        )
        mv = ev_v(out["pred"])
        mv.update({"time_s": out["train_s"], "best_epoch": out["best_epoch"]})
        var_q[f"{cid}__ExactVarQ"] = mv
        print(f"  [VarQ] {cid:33s} | blind={mv['snr_blind']:5.2f} | deep={mv['snr_deep']:5.2f} | fault={mv['snr_fault']:5.2f} | OOB={mv['deep_oob_ratio']:.4f}", flush=True)

    return {"q_error": q_err, "var_q": var_q, "stress_ids": stress_ids}


def main() -> None:
    dev = get_device()
    s1_path = ROOT / "results" / "stage1_screen.json"
    if not s1_path.exists():
        raise FileNotFoundError(f"Must run Stage 1 first: missing {s1_path}")
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    sel = s1["selection"]
    promoted_ids: List[str] = sel["promoted_ids"]
    top3_ids: List[str] = sel["top3_ids"]
    # Stress tests run on Top-3 + best_1d (deduplicated)
    stress_ids: List[str] = list(dict.fromkeys(top3_ids + [sel["best_1d_id"]]))

    print(f"[STAGE 2] Running on {dev} | promoted={promoted_ids} | stress={stress_ids}", flush=True)
    t0 = time.perf_counter()

    m15, p15 = run_marmousi_3seed(promoted_ids, top3_ids, 15.0, 20261224, dev)
    m05, p05 = run_marmousi_3seed(promoted_ids, top3_ids, 5.0, 20261225, dev)
    mv = run_volve_3seed(promoted_ids, dev)
    st = run_stress_tests(stress_ids, dev)

    out = {
        "device": str(dev),
        "seeds": list(SEEDS_3),
        "promoted_ids": promoted_ids,
        "top3_ids": top3_ids,
        "stress_ids": stress_ids,
        "marmousi_15db": m15,
        "marmousi_5db": m05,
        "volve_e4": mv,
        "stress": st,
        "total_elapsed_s": float(time.perf_counter() - t0),
    }
    res_dir = ROOT / "results"
    (res_dir / "stage2_confirm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    npz = {}
    for k, v in p15.items():
        npz[f"s15_{k}"] = v
    for k, v in p05.items():
        npz[f"s05_{k}"] = v
    np.savez_compressed(res_dir / "stage2_plot_data.npz", **npz)
    print(f"[STAGE 2] Saved results/stage2_confirm.json in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
