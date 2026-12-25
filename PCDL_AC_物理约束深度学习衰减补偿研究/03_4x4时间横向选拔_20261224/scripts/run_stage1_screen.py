"""Stage 1: Full 4x4 (16-Combination) Fair Screen on Marmousi-II (15 dB & 5 dB) + Volve F-11A.

- Evaluates all classical T-weighted baselines + all 16 (Temporal x Lateral) combinations under
  an IDENTICAL unsupervised loss (Eq. 8 + Hann OOB, lam_lat=0.0) and Morozov discrepancy barrier.
- Mechanically selects Stage 2 finalists according to preregistered PLAN_ZH.md rules (zero cherry-picking).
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
from datasets import load_volve_f11a_field_benchmark, make_marmousi2_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic, evaluate_volve_field  # noqa: E402
from models import LATERAL_KEYS, TEMPORAL_KEYS, precompute_hqs_context  # noqa: E402
from physics_ops import (  # noqa: E402
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import estimate_unsupervised_rho_init, get_device, train_combo_model  # noqa: E402


def combo_id(t_key: str, x_key: str) -> str:
    return f"{t_key}__{x_key}"


def run_marmousi_stage1(snr_db: float, data_seed: int, dev) -> Tuple[Dict, Dict]:
    print(f"\n[STAGE 1] === Marmousi-II {snr_db:.0f} dB (16 combos + T-weighted classical parity) ===", flush=True)
    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=data_seed)
    nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
    D_sta, D_obs, L_Q = bm["D_sta"], bm["D_obs"], bm["L_Q"]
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

    # Precompute zero-leakage HQS context ONCE for all 4 T4_UnrolledProx combos
    t_hqs0 = time.perf_counter()
    rho_init = estimate_unsupervised_rho_init(Y_norm, Tw, L_Q, None)
    hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)
    t_hqs = time.perf_counter() - t_hqs0
    print(f"  f_max={f_max_hz:.1f} Hz | sigma_scaled={sigma_est:.4f} | T4 rho_init={rho_init:.4f} ({t_hqs:.2f}s)", flush=True)

    def ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_2d_synthetic(pred, D_sta, D_obs, dt, blind_mask, fault_mask, gentle_mask, 399)

    def log_row(name: str, m: Dict) -> None:
        print(
            f"  {name:36s} | blind={m['snr_blind']:5.2f} | deep={m['snr_deep']:5.2f} | "
            f"fault={m['snr_fault']:5.2f} | gentle={m['snr_gentle']:5.2f} | "
            f"OOB={m['deep_oob_ratio']:.4f} | lag={m['probe_lag_ms']:+.0f}ms | t={m['time_s']:5.1f}s",
            flush=True,
        )

    classical: Dict[str, Dict] = {}
    plots: Dict[str, np.ndarray] = {"D_sta": D_sta.astype(np.float32), "D_obs": D_obs.astype(np.float32)}

    classical["Uncomp"] = {**ev(D_obs), "time_s": 0.0, "category": "baseline"}
    log_row("Uncomp", classical["Uncomp"])

    t0 = time.perf_counter()
    p_acs = acs_inverse_q(D_obs, dt=dt, q_profile=50.0, sigma2=0.025 if snr_db >= 10.0 else 0.08)
    classical["ACS"] = {**ev(p_acs), "time_s": time.perf_counter() - t0, "category": "baseline_1d"}
    log_row("ACS", classical["ACS"])

    t0 = time.perf_counter()
    p_unw, mu_unw = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=None)
    classical["ACI_1D_Unweighted"] = {**ev(p_unw), "mu": mu_unw, "time_s": time.perf_counter() - t0, "category": "baseline_1d"}
    log_row("ACI_1D_Unweighted", classical["ACI_1D_Unweighted"])

    t0 = time.perf_counter()
    p_1d_tw, mu_1d_tw = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    classical["ACI_1D_Tw_Unsup"] = {**ev(p_1d_tw), "mu": mu_1d_tw, "time_s": time.perf_counter() - t0, "category": "baseline_1d_tw"}
    plots["ACI_1D_Tw_Unsup"] = p_1d_tw.astype(np.float32)
    log_row("ACI_1D_Tw_Unsup", classical["ACI_1D_Tw_Unsup"])

    t0 = time.perf_counter()
    p_2d_tw, par_2d = aci_2d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    classical["ACI_2D_Tw_Unsup"] = {**ev(p_2d_tw), **par_2d, "time_s": time.perf_counter() - t0, "category": "baseline_2d_tw"}
    log_row("ACI_2D_Tw_Unsup", classical["ACI_2D_Tw_Unsup"])

    t0 = time.perf_counter()
    p_dip_tw, par_dip = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope_obs, coherency=coh_obs)
    classical["ACI_2D_Dip_Tw_Unsup"] = {**ev(p_dip_tw), **par_dip, "time_s": time.perf_counter() - t0 + t_st, "category": "baseline_2d_tw"}
    plots["ACI_2D_Dip_Tw_Unsup"] = p_dip_tw.astype(np.float32)
    log_row("ACI_2D_Dip_Tw_Unsup", classical["ACI_2D_Dip_Tw_Unsup"])

    p_1d_or, mu_1d_or = aci_1d_tw_oracle(D_obs, D_sta, L_Q, Tw, eval_mask=blind_mask)
    classical["ACI_1D_Tw_Oracle"] = {**ev(p_1d_or), "mu": mu_1d_or, "time_s": 0.0, "category": "oracle"}
    log_row("ACI_1D_Tw_Oracle", classical["ACI_1D_Tw_Oracle"])

    p_dip_or, par_dip_or = aci_2d_dip_tw_search(D_obs, D_sta, L_Q, Tw, slope_obs, coh_obs, eval_indices=np.where(blind_mask)[0])
    classical["ACI_2D_Dip_Tw_Oracle"] = {**ev(p_dip_or), **par_dip_or, "time_s": 0.0, "category": "oracle"}
    log_row("ACI_2D_Dip_Tw_Oracle", classical["ACI_2D_Dip_Tw_Oracle"])

    # ==================== ALL 16 (TEMPORAL x LATERAL) COMBINATIONS ====================
    lam_l1 = 0.005
    mu_l2 = 0.05 * max(sigma_est, 0.05)
    mu_oob = 4.0

    combos: Dict[str, Dict] = {}
    idx_run = 0
    for tk in TEMPORAL_KEYS:
        for xk in LATERAL_KEYS:
            cid = combo_id(tk, xk)
            idx_run += 1
            out = train_combo_model(
                t_key=tk,
                x_key=xk,
                D_obs=D_obs,
                L_Q=L_Q,
                T_weight=Tw,
                dt=dt,
                f_max_hz=f_max_hz,
                slope=slope_obs,
                coherency=coh_obs,
                mode="US",
                hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
                win_size=42,
                epochs=180,
                lr=2.0e-3,
                lam_l1=lam_l1,
                mu_l2=mu_l2,
                lam_lat=0.0,  # Pure unified unsupervised loss!
                mu_oob=mu_oob,
                use_morozov_barrier=True,
                seed=20261224 + 17 * idx_run,
                device=dev,
            )
            m = ev(out["pred"])
            extra_t = (t_st if xk != "X0_None_1D" else 0.0) + (t_hqs if tk == "T4_UnrolledProx" else 0.0)
            m.update(
                {
                    "t_key": tk,
                    "x_key": xk,
                    "time_s": float(out["train_s"]) + extra_t,
                    "infer_s": float(out["infer_s"]),
                    "n_params": int(out["n_params"]),
                    "best_epoch": int(out["best_epoch"]),
                    "grad_norms": out["grad_norms"],
                    "rhos_final": out["rhos_final"],
                    "category": "combo_1d" if xk == "X0_None_1D" else "combo_2d",
                }
            )
            combos[cid] = m
            log_row(cid, m)

    return {
        "snr_db": snr_db,
        "f_max_coh_hz": f_max_hz,
        "sigma_est_scaled": sigma_est,
        "lam_l1": lam_l1,
        "mu_l2": mu_l2,
        "mu_oob": mu_oob,
        "lam_lat": 0.0,
        "n_blind": int(blind_mask.sum()),
        "classical": classical,
        "combos": combos,
    }, plots


def run_volve_stage1(dev) -> Tuple[Dict, Dict]:
    print("\n[STAGE 1] === Volve F-11A Real Field Data (Zero Labels, 16 combos + classical) ===", flush=True)
    vf = load_volve_f11a_field_benchmark()
    D_obs, L_Q, tw, dt = vf["D_obs"], vf["L_Q"], vf["tw"], float(vf["dt"])
    nt = int(vf["nt"])
    f_ref_dom = float(vf["f_ref_dom"])
    f_max_hz = float(vf["band_shallow"]["f_max_hz"])

    t_st0 = time.perf_counter()
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=(2.5, 1.5), sigma_smooth=(8.0, 3.0), max_slope=2.5)
    t_st = time.perf_counter() - t_st0
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(vf["q_harm_mean"]), f_dom=f_ref_dom, max_gain=2.5)
    obs_rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_rms
    sigma_est = estimate_noise_sigma(Y_norm)

    t_hqs0 = time.perf_counter()
    rho_init = estimate_unsupervised_rho_init(Y_norm, Tw, L_Q, None)
    hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)
    t_hqs = time.perf_counter() - t_hqs0
    print(f"  f_ref={f_ref_dom:.2f} Hz | f_max={f_max_hz:.1f} Hz | sigma={sigma_est:.4f} | rho_init={rho_init:.4f}", flush=True)

    def ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_volve_field(pred, D_obs, dt, tw, vf["well_trace_idx"], vf["ref1"], vf["ref_mask"])

    def log_row(name: str, m: Dict) -> None:
        print(
            f"  {name:36s} | L0={m['well_L0']:+.4f} max={m['well_max_r']:+.4f}({m['well_lag_ms']:+.0f}ms) | "
            f"fc_d={m['deep_spec_centroid_hz']:5.2f}Hz | OOB={m['oob_growth_vs_obs']:5.2f}x | coh={m['lat_coh_deep']:.3f} | t={m['time_s']:4.1f}s",
            flush=True,
        )

    classical: Dict[str, Dict] = {}
    plots: Dict[str, np.ndarray] = {
        "D_obs": D_obs.astype(np.float32),
        "tw": tw.astype(np.float32),
        "well_trace_idx": vf["well_trace_idx"],
        "ref1": vf["ref1"].astype(np.float32),
        "ref_mask": vf["ref_mask"],
    }

    classical["Uncomp"] = {**ev(D_obs), "time_s": 0.0}
    log_row("Uncomp", classical["Uncomp"])

    t0 = time.perf_counter()
    p_acs = acs_inverse_q(D_obs, dt=dt, q_profile=vf["q_profile"], sigma2=0.05, f_ref=f_ref_dom)
    classical["ACS"] = {**ev(p_acs), "time_s": time.perf_counter() - t0}
    log_row("ACS", classical["ACS"])

    t0 = time.perf_counter()
    p_1d_tw, mu_1d = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    classical["ACI_1D_Tw_Unsup"] = {**ev(p_1d_tw), "mu": mu_1d, "time_s": time.perf_counter() - t0}
    plots["ACI_1D_Tw_Unsup"] = p_1d_tw.astype(np.float32)
    log_row("ACI_1D_Tw_Unsup", classical["ACI_1D_Tw_Unsup"])

    t0 = time.perf_counter()
    p_2d_tw, par_2d = aci_2d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    classical["ACI_2D_Tw_Unsup"] = {**ev(p_2d_tw), **par_2d, "time_s": time.perf_counter() - t0}
    log_row("ACI_2D_Tw_Unsup", classical["ACI_2D_Tw_Unsup"])

    t0 = time.perf_counter()
    p_dip_tw, par_dip = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope_obs, coherency=coh_obs)
    classical["ACI_2D_Dip_Tw_Unsup"] = {**ev(p_dip_tw), **par_dip, "time_s": time.perf_counter() - t0 + t_st}
    plots["ACI_2D_Dip_Tw_Unsup"] = p_dip_tw.astype(np.float32)
    log_row("ACI_2D_Dip_Tw_Unsup", classical["ACI_2D_Dip_Tw_Unsup"])

    combos: Dict[str, Dict] = {}
    mu_oob = 25.0
    idx_run = 0
    for tk in TEMPORAL_KEYS:
        for xk in LATERAL_KEYS:
            cid = combo_id(tk, xk)
            idx_run += 1
            out = train_combo_model(
                t_key=tk,
                x_key=xk,
                D_obs=D_obs,
                L_Q=L_Q,
                T_weight=Tw,
                dt=dt,
                f_max_hz=f_max_hz,
                slope=slope_obs,
                coherency=coh_obs,
                mode="US",
                hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
                win_size=21,
                epochs=200,
                lr=1.5e-3,
                lam_l1=0.005,
                mu_l2=0.02,
                lam_lat=0.0,
                mu_oob=mu_oob,
                use_morozov_barrier=True,
                seed=20261224 + 17 * idx_run,
                device=dev,
            )
            m = ev(out["pred"])
            extra_t = (t_st if xk != "X0_None_1D" else 0.0) + (t_hqs if tk == "T4_UnrolledProx" else 0.0)
            m.update(
                {
                    "t_key": tk,
                    "x_key": xk,
                    "time_s": float(out["train_s"]) + extra_t,
                    "n_params": int(out["n_params"]),
                    "best_epoch": int(out["best_epoch"]),
                    "grad_norms": out["grad_norms"],
                    "rhos_final": out["rhos_final"],
                }
            )
            combos[cid] = m
            plots[cid] = out["pred"].astype(np.float32)
            log_row(cid, m)

    return {
        "f_ref_dom_hz": f_ref_dom,
        "f_max_coh_hz": f_max_hz,
        "mu_oob": mu_oob,
        "sigma_est_scaled": sigma_est,
        "classical": classical,
        "combos": combos,
    }, plots


def select_stage2_finalists(s15: Dict, s05: Dict, sv: Dict) -> Dict:
    """Strictly mechanical preregistered Stage 1 -> Stage 2 selection (PLAN_ZH.md Section 3)."""
    oob15_ref = max(float(s15["classical"]["ACI_1D_Tw_Unsup"]["deep_oob_ratio"]), 1e-12)
    oob05_ref = max(float(s05["classical"]["ACI_1D_Tw_Unsup"]["deep_oob_ratio"]), 1e-12)
    u_v = sv["classical"]["Uncomp"]

    ranked = []
    for tk in TEMPORAL_KEYS:
        for xk in LATERAL_KEYS:
            cid = combo_id(tk, xk)
            r15, r05, rv = s15["combos"][cid], s05["combos"][cid], sv["combos"][cid]
            oob15_x = float(r15["deep_oob_ratio"]) / oob15_ref
            oob05_x = float(r05["deep_oob_ratio"]) / oob05_ref
            syn_oob_ok = (oob15_x <= 3.0) and (oob05_x <= 3.0)
            volve_ok = (
                (rv["deep_spec_centroid_hz"] > u_v["deep_spec_centroid_hz"])
                and (rv["oob_growth_vs_obs"] < 2.0)
                and (abs(rv["well_lag_ms"]) <= 4.0)
                and (rv["well_L0"] >= u_v["well_L0"] - 0.02)
            )
            qualified = bool(syn_oob_ok and volve_ok)
            score_s1 = 0.5 * (float(r15["snr_blind"]) + float(r05["snr_blind"]))
            ranked.append(
                {
                    "cid": cid,
                    "t_key": tk,
                    "x_key": xk,
                    "score_s1": score_s1,
                    "snr15": float(r15["snr_blind"]),
                    "snr05": float(r05["snr_blind"]),
                    "fault15": float(r15["snr_fault"]),
                    "fault05": float(r05["snr_fault"]),
                    "oob15_x": oob15_x,
                    "oob05_x": oob05_x,
                    "volve_L0": float(rv["well_L0"]),
                    "volve_oob_x": float(rv["oob_growth_vs_obs"]),
                    "syn_oob_ok": syn_oob_ok,
                    "volve_ok": volve_ok,
                    "qualified": qualified,
                }
            )

    ranked.sort(key=lambda d: d["score_s1"], reverse=True)
    qual_pool = [d for d in ranked if d["qualified"]]

    # 1. Top-3 from Qualified pool; backfill from overall ranked if < 3 qualified
    top3 = list(qual_pool[:3])
    if len(top3) < 3:
        seen = {d["cid"] for d in top3}
        for d in ranked:
            if d["cid"] not in seen:
                top3.append(d)
                seen.add(d["cid"])
            if len(top3) == 3:
                break

    promoted_ids: List[str] = [d["cid"] for d in top3]
    reasons: Dict[str, str] = {
        d["cid"]: ("Top-3 Qualified" if d["qualified"] else "Top-3 Backfill (UNQUALIFIED_PROMOTED)") for d in top3
    }

    # 2. Best strictly-1D (X0) across all 4 temporal backbones
    best_1d = max([d for d in ranked if d["x_key"] == "X0_None_1D"], key=lambda d: d["score_s1"])
    if best_1d["cid"] not in promoted_ids:
        promoted_ids.append(best_1d["cid"])
        reasons[best_1d["cid"]] = "Best-1D Control (X0)"

    # 3. For every promoted 2D combo (T*, X*), include its exact matched 1D (T*, X0) for confounder-free C3
    for cid in list(promoted_ids):
        tk, xk = cid.split("__")
        if xk != "X0_None_1D":
            m1d = combo_id(tk, "X0_None_1D")
            if m1d not in promoted_ids:
                promoted_ids.append(m1d)
                reasons[m1d] = f"Matched-1D Control for {cid}"

    # 4. Ensure at least one T4_UnrolledProx member is in Stage 2
    if not any(cid.startswith("T4_UnrolledProx__") for cid in promoted_ids):
        best_t4 = max([d for d in ranked if d["t_key"] == "T4_UnrolledProx"], key=lambda d: d["score_s1"])
        promoted_ids.append(best_t4["cid"])
        reasons[best_t4["cid"]] = "Best-T4_UnrolledProx Representative"

    return {
        "n_qualified": len(qual_pool),
        "ranked_all_16": ranked,
        "top3_ids": [d["cid"] for d in top3],
        "best_1d_id": best_1d["cid"],
        "promoted_ids": promoted_ids,
        "promotion_reasons": reasons,
    }


def main() -> None:
    dev = get_device()
    print(f"[STAGE 1] Running 4x4=16 combo screen on {dev}", flush=True)
    t0 = time.perf_counter()
    s15, p15 = run_marmousi_stage1(15.0, 20261224, dev)
    s05, p05 = run_marmousi_stage1(5.0, 20261225, dev)
    sv, pv = run_volve_stage1(dev)
    sel = select_stage2_finalists(s15, s05, sv)

    print("\n[STAGE 1 SUMMARY] Top-3 & Stage 2 Promoted Finalists:", flush=True)
    print(f"  Qualified combos (syn OOB<=3x & Volve pass): {sel['n_qualified']}/16", flush=True)
    for cid in sel["promoted_ids"]:
        row = next(d for d in sel["ranked_all_16"] if d["cid"] == cid)
        print(
            f"  -> {cid:36s} | score={row['score_s1']:5.2f} (15dB={row['snr15']:5.2f}, 5dB={row['snr05']:5.2f}) | "
            f"Volve L0={row['volve_L0']:+.4f} OOB={row['volve_oob_x']:.2f}x | qual={row['qualified']} | {sel['promotion_reasons'][cid]}",
            flush=True,
        )

    out = {
        "device": str(dev),
        "marmousi_15db": s15,
        "marmousi_5db": s05,
        "volve_e4": sv,
        "selection": sel,
        "total_elapsed_s": float(time.perf_counter() - t0),
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "stage1_screen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    npz = {}
    for k, v in p15.items():
        npz[f"s15_{k}"] = v
    for k, v in p05.items():
        npz[f"s05_{k}"] = v
    for k, v in pv.items():
        npz[f"v_{k}"] = v
    np.savez_compressed(res_dir / "stage1_plot_data.npz", **npz)
    print(f"[STAGE 1] Saved results/stage1_screen.json in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
