"""Stage 2 Suite S2-A: m680 Full 15-Cell (Q x SNR) Phase Diagram x 5 Seeds (51001..51005).

Post-Hoc Extended Large-Scale Validation of M3* = T4_X0_C10_afterHQS on untouched m680 (x=680..1359):
- Grid: Q in {25, 50, 100} x SNR in {20, 15, 10, 5, 0} dB (15 cells)
- 4 Core neural arms (M0, M3_star, M3_post, X1_lat) x 5 seeds (51001..51005) = 75 paired trials per arm
  (Hash-verified automatic reuse of all 80 overlapping Stage 1 runs on Q50_SNR5, Q50_SNR15, Q25_SNR15, Q50_SNR0!)
- T1_OrigLSTM x 3 seeds (51001..51003) across all 15 cells for complete stepped attribution
- Deterministic classical baselines (Uncomp, ACS, ACI_1D_Tw_Unsup, ACI_2D_Dip_Tw_Unsup, ACI_2D_Dip_Tw_Oracle)
  across all 15 cells x 5 seeds (hash-verified reuse of Stage 1 baselines on overlapping 4 cells).

Separately computes paired statistics on:
- Full 15-cell pool (75 pairs)
- Non-0dB operating regime (12 cells, SNR in {20, 15, 10, 5} dB, 60 pairs)
- 0 dB extreme-noise boundary (3 cells, 15 pairs)
plus fixed-epoch ep50 / ep85 statistics.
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

from baselines import (
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_oracle,
    aci_2d_dip_tw_unsupervised,
    acs_inverse_q,
)
from datasets import TEST_SEEDS, load_config, make_marmousi2_benchmark
from models import precompute_hqs_context
from physics_ops import build_time_weight, estimate_coherence_band, estimate_structure_tensor_dip
from stage2_common import (
    CORE_4_ARMS,
    S1_BASE_DIR,
    S2_BASE_DIR,
    arr_sha256,
    assert_frozen_hashes,
    eval_synthetic_full,
    mean_upd_pct,
    paired_boot_wilcoxon,
    run_or_load_synthetic_arm,
    save_json_atomic,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device

OUT_JSON = ROOT / "results" / "s2a_phase15.json"

QS = (25.0, 50.0, 100.0)
SNRS = (20.0, 15.0, 10.0, 5.0, 0.0)
SEEDS_5 = TEST_SEEDS[:5]  # (51001..51005)
SEEDS_T1 = TEST_SEEDS[:3]  # (51001..51003)
S1_OVERLAP_CELLS = {"Q50_SNR5", "Q50_SNR15", "Q25_SNR15", "Q50_SNR0"}
CLASSICAL_NAMES = ("Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle")


def _ensure_m680_classical(
    bkey: str,
    D_obs: np.ndarray,
    D_sta: np.ndarray,
    L_Q: np.ndarray,
    Tw: np.ndarray,
    dt: float,
    q: float,
    f_max_hz: float,
    slope: np.ndarray,
    coh: np.ndarray,
    bmask: np.ndarray,
    fmask: np.ndarray,
    gmask: np.ndarray,
    check_s1: bool,
) -> Dict[str, Dict[str, object]]:
    in_hash = arr_sha256(D_obs)
    if check_s1:
        s1_p = S1_BASE_DIR / f"{bkey}.json"
        if s1_p.exists():
            d = json.loads(s1_p.read_text(encoding="utf-8"))
            if d.get("input_sha256") == in_hash:
                return d["methods"]

    s2_p = S2_BASE_DIR / f"{bkey}.json"
    if s2_p.exists():
        d = json.loads(s2_p.read_text(encoding="utf-8"))
        if d.get("input_sha256") == in_hash:
            return d["methods"]

    p_acs = acs_inverse_q(D_obs, dt=dt, q_profile=q, sigma2=0.02)
    p_a1, _ = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    p_a2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh)
    p_or, _ = aci_2d_dip_tw_oracle(D_obs, D_sta, L_Q, Tw=Tw, slope=slope, coherency=coh, eval_mask=bmask)
    methods: Dict[str, Dict[str, object]] = {}
    for nm, pr in (
        ("Uncomp", D_obs),
        ("ACS", p_acs),
        ("ACI_1D_Tw_Unsup", p_a1),
        ("ACI_2D_Dip_Tw_Unsup", p_a2),
        ("ACI_2D_Dip_Tw_Oracle", p_or),
    ):
        methods[nm] = eval_synthetic_full(pr, D_sta, D_obs, dt, f_max_hz, bmask, fmask, gmask)
    save_json_atomic(s2_p, {"key": bkey, "input_sha256": in_hash, "methods": methods})
    return methods


def _summarize_cell_arm(recs: List[Dict[str, object]], is_neural: bool) -> Dict[str, object]:
    ms = [r["metrics"] if is_neural else r for r in recs]
    entry: Dict[str, object] = {
        "n": len(recs),
        "snr_blind_mean": float(np.mean([m["snr_blind"] for m in ms])),
        "snr_blind_std": float(np.std([m["snr_blind"] for m in ms], ddof=1)) if len(ms) > 1 else 0.0,
        "snr_fault_mean": float(np.mean([m["snr_fault"] for m in ms])),
        "snr_fault_std": float(np.std([m["snr_fault"] for m in ms], ddof=1)) if len(ms) > 1 else 0.0,
        "snr_gentle_mean": float(np.mean([m["snr_gentle"] for m in ms])),
        "snr_deep_mean": float(np.mean([m["snr_deep"] for m in ms])),
        "L0_mean": float(np.mean([m["mean_l0_blind"] for m in ms])),
        "maxr_mean": float(np.mean([m["mean_maxr_blind"] for m in ms])),
        "lag95_mean": float(np.mean([m["abs_lag_ms_p95"] for m in ms])),
        "lag_mean": float(np.mean([m["abs_lag_ms_mean"] for m in ms])),
        "oob_mean": float(np.mean([m["deep_oob_ratio"] for m in ms])),
        "hi_err_mean": float(np.mean([m["multiband_errors"]["high_rel_err"] for m in ms])),
        "hi_rms_mean": float(np.mean([m["multiband_errors"]["high_rms_ratio"] for m in ms])),
        "centroid_mean": float(np.mean([m["deep_spec_centroid_hz"] for m in ms])),
        "slope_mean": float(np.mean([m["deep_spec_slope_db_hz"] for m in ms])),
    }
    if is_neural:
        entry["ep50_blind_mean"] = float(np.mean([r["metrics_ep50"]["snr_blind"] for r in recs]))
        entry["ep85_blind_mean"] = float(np.mean([r["metrics_ep85"]["snr_blind"] for r in recs]))
        entry["best_epoch_mean"] = float(np.mean([r["diag"]["best_epoch"] for r in recs]))
        entry["updR_pct_mean"] = float(np.mean([mean_upd_pct(r) for r in recs]))
        entry["tfDiff_max"] = float(np.max([r["diag"]["tiled_vs_full_rel_diff"] for r in recs]))
    return entry


def main() -> None:
    assert_frozen_hashes()
    t0_all = time.perf_counter()
    cfg = load_config()
    dev = get_device()
    sb = cfg["synthetic_band"]  # type: ignore[index]
    n_boot = int(cfg["stats"]["bootstrap_iters"])  # type: ignore[index]
    b_seed = int(cfg["stats"]["bootstrap_seed"])  # type: ignore[index]

    print(f"[S2-A Phase15] Device={dev} | Running 15-cell m680 phase diagram x 5 seeds (reusing Stage 1 4 cells)...", flush=True)

    cells_out: Dict[str, Dict[str, object]] = {}

    # Paired pool collectors
    pools: Dict[str, Dict[str, List[float]]] = {
        p: {
            "M3_b": [], "M0_b": [], "POST_b": [], "X1_b": [], "ACI2D_b": [],
            "M3_f": [], "M0_f": [], "POST_f": [], "X1_f": [],
            "M3_g": [], "M0_g": [],
            "M3_e50": [], "M0_e50": [], "POST_e50": [],
            "M3_e85": [], "M0_e85": [], "POST_e85": [],
            "M3_lag95": [], "M0_lag95": [], "M3_oob": [], "M3_upd": [], "M3_tf": [],
        }
        for p in ("all15", "non0dB12", "zero0dB3")
    }

    cell_idx = 0
    for q in QS:
        for snr in SNRS:
            cell_idx += 1
            cname = f"Q{int(q)}_SNR{int(snr)}"
            is_s1 = cname in S1_OVERLAP_CELLS
            print(f"\n--- [S2-A] ({cell_idx:2d}/15) {cname} (stage1_overlap={is_s1}) ---", flush=True)

            cls_recs: Dict[str, List[Dict[str, object]]] = {m: [] for m in CLASSICAL_NAMES}
            neu_recs: Dict[str, List[Dict[str, object]]] = {a: [] for a in (*CORE_4_ARMS, "T1_OrigLSTM")}

            for seed in SEEDS_5:
                bm = make_marmousi2_benchmark(q_const=q, snr_db=snr, seed=seed, x_start=680, nx_target=680)
                D_obs = np.asarray(bm["D_obs"], dtype=np.float64)
                D_sta = np.asarray(bm["D_sta"], dtype=np.float64)
                L_Q = np.asarray(bm["L_Q"], dtype=np.float64)
                dt, nt = float(bm["dt"]), int(bm["nt"])
                Tw = build_time_weight(nt, dt, q_eff=q, f_dom=float(bm["f0"]))
                band = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=float(sb["min_fmax_hz"]))
                f_max = float(min(band["f_max_hz"], float(sb["fmax_cap_hz"])))
                slope, coh = estimate_structure_tensor_dip(D_obs)
                bmask = np.asarray(bm["blind_mask"], dtype=bool)
                fmask = np.asarray(bm["fault_mask"], dtype=bool)
                gmask = np.asarray(bm["gentle_mask"], dtype=bool)

                bkey = f"m680_Q{int(q)}_SNR{int(snr)}_S{int(seed)}"
                c_res = _ensure_m680_classical(
                    bkey, D_obs, D_sta, L_Q, Tw, dt, q, f_max, slope, coh, bmask, fmask, gmask, check_s1=is_s1
                )
                for m in CLASSICAL_NAMES:
                    cls_recs[m].append(c_res[m])

                obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
                Y_norm = D_obs / obs_scale
                mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
                hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

                arms_here: List[str] = list(CORE_4_ARMS)
                if seed in SEEDS_T1:
                    arms_here.append("T1_OrigLSTM")

                save_npz = (int(seed) == int(SEEDS_5[0])) and (cname in ("Q25_SNR5", "Q100_SNR5"))
                for arm in arms_here:
                    rec = run_or_load_synthetic_arm(
                        arm_name=arm,
                        run_key=bkey,
                        D_obs=D_obs,
                        D_sta=D_sta,
                        L_Q=L_Q,
                        T_weight=Tw,
                        dt=dt,
                        f_max_hz=f_max,
                        slope=slope,
                        coherency=coh,
                        blind_mask=bmask,
                        fault_mask=fmask,
                        gentle_mask=gmask,
                        seed=seed,
                        cfg=cfg,
                        dev=dev,
                        hqs_ctx_cached=hqs_ctx,
                        rho_init_cached=rho0,
                        mu_unsup_cached=mu_u,
                        stage1_reuse_key=bkey if is_s1 else None,
                        save_pred_npz=save_npz,
                    )
                    neu_recs[arm].append(rec)
                del hqs_ctx

                # Append paired trial to pools
                r_m3 = neu_recs["M3_star"][-1]
                r_m0 = neu_recs["M0"][-1]
                r_po = neu_recs["M3_post"][-1]
                r_x1 = neu_recs["X1_lat"][-1]
                r_a2 = cls_recs["ACI_2D_Dip_Tw_Unsup"][-1]
                target_pools = ["all15", "zero0dB3" if snr == 0.0 else "non0dB12"]
                for pn in target_pools:
                    pl = pools[pn]
                    pl["M3_b"].append(float(r_m3["metrics"]["snr_blind"]))
                    pl["M0_b"].append(float(r_m0["metrics"]["snr_blind"]))
                    pl["POST_b"].append(float(r_po["metrics"]["snr_blind"]))
                    pl["X1_b"].append(float(r_x1["metrics"]["snr_blind"]))
                    pl["ACI2D_b"].append(float(r_a2["snr_blind"]))
                    pl["M3_f"].append(float(r_m3["metrics"]["snr_fault"]))
                    pl["M0_f"].append(float(r_m0["metrics"]["snr_fault"]))
                    pl["POST_f"].append(float(r_po["metrics"]["snr_fault"]))
                    pl["X1_f"].append(float(r_x1["metrics"]["snr_fault"]))
                    pl["M3_g"].append(float(r_m3["metrics"]["snr_gentle"]))
                    pl["M0_g"].append(float(r_m0["metrics"]["snr_gentle"]))
                    pl["M3_e50"].append(float(r_m3["metrics_ep50"]["snr_blind"]))
                    pl["M0_e50"].append(float(r_m0["metrics_ep50"]["snr_blind"]))
                    pl["POST_e50"].append(float(r_po["metrics_ep50"]["snr_blind"]))
                    pl["M3_e85"].append(float(r_m3["metrics_ep85"]["snr_blind"]))
                    pl["M0_e85"].append(float(r_m0["metrics_ep85"]["snr_blind"]))
                    pl["POST_e85"].append(float(r_po["metrics_ep85"]["snr_blind"]))
                    pl["M3_lag95"].append(float(r_m3["metrics"]["abs_lag_ms_p95"]))
                    pl["M0_lag95"].append(float(r_m0["metrics"]["abs_lag_ms_p95"]))
                    pl["M3_oob"].append(float(r_m3["metrics"]["deep_oob_ratio"]))
                    pl["M3_upd"].append(mean_upd_pct(r_m3))
                    pl["M3_tf"].append(float(r_m3["diag"]["tiled_vs_full_rel_diff"]))

                t1_str = f"T1={neu_recs['T1_OrigLSTM'][-1]['metrics']['snr_blind']:.2f} " if seed in SEEDS_T1 else ""
                print(
                    f"[S2-A] {cname:10s} S{seed} | ACI2D={r_a2['snr_blind']:5.2f} {t1_str}"
                    f"M0={r_m0['metrics']['snr_blind']:5.2f} "
                    f"M3*={r_m3['metrics']['snr_blind']:5.2f}({r_m3['reused_from'][:4]}) "
                    f"POST={r_po['metrics']['snr_blind']:5.2f} X1={r_x1['metrics']['snr_blind']:5.2f}",
                    flush=True,
                )

            arm_sum: Dict[str, Dict[str, object]] = {}
            for m in CLASSICAL_NAMES:
                arm_sum[m] = _summarize_cell_arm(cls_recs[m], is_neural=False)
            for arm in ("T1_OrigLSTM", *CORE_4_ARMS):
                arm_sum[arm] = _summarize_cell_arm(neu_recs[arm], is_neural=True)

            m3_b = [float(r["metrics"]["snr_blind"]) for r in neu_recs["M3_star"]]
            m0_b = [float(r["metrics"]["snr_blind"]) for r in neu_recs["M0"]]
            po_b = [float(r["metrics"]["snr_blind"]) for r in neu_recs["M3_post"]]
            x1_b = [float(r["metrics"]["snr_blind"]) for r in neu_recs["X1_lat"]]
            cells_out[cname] = {
                "q": q,
                "snr_db": snr,
                "arm_summary": arm_sum,
                "paired_M3_vs_M0_blind": paired_boot_wilcoxon(m3_b, m0_b, n_boot=n_boot, seed=b_seed),
                "paired_M3_vs_POST_blind": paired_boot_wilcoxon(m3_b, po_b, n_boot=n_boot, seed=b_seed + 1),
                "paired_M3_vs_X1_blind": paired_boot_wilcoxon(m3_b, x1_b, n_boot=n_boot, seed=b_seed + 2),
            }
            # Atomic progress save after each cell
            save_json_atomic(OUT_JSON, {"cells": cells_out, "in_progress_cells_done": cell_idx})

    # Global pool statistics
    pool_stats: Dict[str, Dict[str, object]] = {}
    for pname, pl in pools.items():
        pool_stats[pname] = {
            "M3_vs_M0_blind": paired_boot_wilcoxon(pl["M3_b"], pl["M0_b"], n_boot=n_boot, seed=b_seed),
            "M3_vs_M0_fault": paired_boot_wilcoxon(pl["M3_f"], pl["M0_f"], n_boot=n_boot, seed=b_seed + 1),
            "M3_vs_M0_gentle": paired_boot_wilcoxon(pl["M3_g"], pl["M0_g"], n_boot=n_boot, seed=b_seed + 2),
            "M3_vs_POST_blind": paired_boot_wilcoxon(pl["M3_b"], pl["POST_b"], n_boot=n_boot, seed=b_seed + 3),
            "M3_vs_POST_fault": paired_boot_wilcoxon(pl["M3_f"], pl["POST_f"], n_boot=n_boot, seed=b_seed + 4),
            "M3_vs_X1_blind": paired_boot_wilcoxon(pl["M3_b"], pl["X1_b"], n_boot=n_boot, seed=b_seed + 5),
            "M3_vs_X1_fault": paired_boot_wilcoxon(pl["M3_f"], pl["X1_f"], n_boot=n_boot, seed=b_seed + 6),
            "M3_vs_ACI2D_blind": paired_boot_wilcoxon(pl["M3_b"], pl["ACI2D_b"], n_boot=n_boot, seed=b_seed + 7),
            "M3_vs_M0_ep50": paired_boot_wilcoxon(pl["M3_e50"], pl["M0_e50"], n_boot=n_boot, seed=b_seed + 8),
            "M3_vs_POST_ep50": paired_boot_wilcoxon(pl["M3_e50"], pl["POST_e50"], n_boot=n_boot, seed=b_seed + 9),
            "M3_vs_M0_ep85": paired_boot_wilcoxon(pl["M3_e85"], pl["M0_e85"], n_boot=n_boot, seed=b_seed + 10),
            "M3_vs_POST_ep85": paired_boot_wilcoxon(pl["M3_e85"], pl["POST_e85"], n_boot=n_boot, seed=b_seed + 11),
            "mean_M3_blind": float(np.mean(pl["M3_b"])),
            "mean_M0_blind": float(np.mean(pl["M0_b"])),
            "mean_POST_blind": float(np.mean(pl["POST_b"])),
            "mean_X1_blind": float(np.mean(pl["X1_b"])),
            "mean_ACI2D_blind": float(np.mean(pl["ACI2D_b"])),
            "mean_M3_fault": float(np.mean(pl["M3_f"])),
            "mean_X1_fault": float(np.mean(pl["X1_f"])),
            "mean_M3_lag95": float(np.mean(pl["M3_lag95"])),
            "mean_M0_lag95": float(np.mean(pl["M0_lag95"])),
            "max_M3_oob": float(np.max(pl["M3_oob"])),
            "mean_M3_updR_pct": float(np.mean(pl["M3_upd"])),
            "max_M3_tfDiff": float(np.max(pl["M3_tf"])),
        }

    # Cell-level win counts
    cell_wins = {
        "M3_gt_M0_all15": sum(1 for c in cells_out.values() if c["arm_summary"]["M3_star"]["snr_blind_mean"] > c["arm_summary"]["M0"]["snr_blind_mean"]),
        "M3_gt_POST_all15": sum(1 for c in cells_out.values() if c["arm_summary"]["M3_star"]["snr_blind_mean"] > c["arm_summary"]["M3_post"]["snr_blind_mean"]),
        "M3_gt_X1_blind_all15": sum(1 for c in cells_out.values() if c["arm_summary"]["M3_star"]["snr_blind_mean"] > c["arm_summary"]["X1_lat"]["snr_blind_mean"]),
        "M3_gt_X1_fault_all15": sum(1 for c in cells_out.values() if c["arm_summary"]["M3_star"]["snr_fault_mean"] > c["arm_summary"]["X1_lat"]["snr_fault_mean"]),
        "M3_gt_M0_non0dB12": sum(1 for k, c in cells_out.items() if not k.endswith("_SNR0") and c["arm_summary"]["M3_star"]["snr_blind_mean"] > c["arm_summary"]["M0"]["snr_blind_mean"]),
        "M3_gt_POST_non0dB12": sum(1 for k, c in cells_out.items() if not k.endswith("_SNR0") and c["arm_summary"]["M3_star"]["snr_blind_mean"] > c["arm_summary"]["M3_post"]["snr_blind_mean"]),
        "M3_gt_X1_blind_non0dB12": sum(1 for k, c in cells_out.items() if not k.endswith("_SNR0") and c["arm_summary"]["M3_star"]["snr_blind_mean"] > c["arm_summary"]["X1_lat"]["snr_blind_mean"]),
        "M3_gt_X1_fault_non0dB12": sum(1 for k, c in cells_out.items() if not k.endswith("_SNR0") and c["arm_summary"]["M3_star"]["snr_fault_mean"] > c["arm_summary"]["X1_lat"]["snr_fault_mean"]),
    }

    final = {
        "meta": {
            "suite": "S2-A_Phase15_PostHocExtended",
            "qs": list(QS),
            "snrs": list(SNRS),
            "seeds_core4": list(SEEDS_5),
            "seeds_t1": list(SEEDS_T1),
        },
        "cells": cells_out,
        "pool_stats": pool_stats,
        "cell_wins": cell_wins,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }
    save_json_atomic(OUT_JSON, final)
    print(f"\n[S2-A Phase15] COMPLETE in {final['elapsed_s']} s -> {OUT_JSON}", flush=True)
    print(f"  All 15 cells (n=75): M3*-M0={pool_stats['all15']['M3_vs_M0_blind']['mean_delta']:+.3f} dB, M3*-POST={pool_stats['all15']['M3_vs_POST_blind']['mean_delta']:+.3f} dB", flush=True)
    print(f"  Non-0dB 12 cells (n=60): M3*-M0={pool_stats['non0dB12']['M3_vs_M0_blind']['mean_delta']:+.3f} dB, M3*-POST={pool_stats['non0dB12']['M3_vs_POST_blind']['mean_delta']:+.3f} dB", flush=True)
    print(f"  Cell wins: {cell_wins}", flush=True)


if __name__ == "__main__":
    main()
