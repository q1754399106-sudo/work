"""Stage 0d Targeted Root-Cause Fixes on Independent Left Half (m_left, DEV_SEEDS ONLY).

Directly tests the two exact hypotheses exposed by Stage 0c:
- D1 (X0 + light lam_lat + C_fix_10__after_hqs): Does light alpha_lat in {0.03, 0.06, 0.10}
  eliminate Cand2's 0 dB 1D Prox1D overfitting vs POST while preserving its +0.6~+0.8 dB
  causal dominance and 8.0+ dB Q=25 performance?
- D2 (X1_nofloor + gentler after_hqs): Does C_sig_08__after_hqs (c_sigma=0.08) or
  C_learn__after_hqs (+4 scalar params, eta_init=0.02) eliminate Cand1's -0.165 dB dip at 5 dB
  while preserving 14.57 dB at 15 dB and 7.96 dB at 0 dB?

Strictly enforces the zero-leakage firewall (`m_left x=0..679`, `DEV_SEEDS=(49001, 49002, 49003)`).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from datasets import DEV_SEEDS, load_config
from run_stage0_dev_exploration import (
    STAGE0_4CONDS,
    _assert_zero_leakage,
    _get_bundle_cached,
    _mean_upd_pct,
    eval_pred,
    save_json_atomic,
)
from trainers import get_device, train_combo_model

RUNS_0D_DIR = ROOT / "results" / "stage0d_runs"
RUNS_0_DIR = ROOT / "results" / "stage0_runs"
FIG_DIR = ROOT / "figures"
RUNS_0D_DIR.mkdir(parents=True, exist_ok=True)


def _spec_id(spec: Dict[str, object]) -> str:
    s = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


def _make_canon(spec: Dict[str, object]) -> Dict[str, object]:
    canon = {
        "x_key": str(spec["x_key"]),
        "lam_lat_mode": str(spec["lam_lat_mode"]),
        "alpha_lat": float(spec.get("alpha_lat", 0.20)),
        "c_mode": str(spec["c_mode"]),
        "stage_eta_max": float(spec.get("stage_eta_max", 0.01)),
        "stage_rms_ratio_cap": float(spec.get("stage_rms_ratio_cap", 0.02)),
        "c_sigma_scale": float(spec.get("c_sigma_scale", 0.15)),
        "eta_init": float(spec.get("eta_init", 0.03)),
        "eta_max_cap": float(spec.get("eta_max_cap", 0.10)),
        "stage_placement": str(spec.get("stage_placement", "after_lat")),
        "c_flat_slope": bool(spec.get("c_flat_slope", False)),
    }
    if canon["lam_lat_mode"] == "zero":
        canon["alpha_lat"] = 0.0
    if canon["c_mode"] == "off":
        canon["stage_eta_max"] = 0.0
        canon["stage_rms_ratio_cap"] = 0.0
        canon["c_sigma_scale"] = 0.0
        canon["eta_init"] = 0.0
        canon["eta_max_cap"] = 0.0
        canon["stage_placement"] = "off"
        canon["c_flat_slope"] = False
    return canon


def _try_reuse_stage0(canon: Dict[str, object], bundle_key: str) -> Dict[str, object] | None:
    """Safely reuse Stage 0a-0c cache ONLY when alpha_lat matches 0.20 (or lam_lat_mode=='zero')."""
    if canon["lam_lat_mode"] != "zero" and abs(float(canon["alpha_lat"]) - 0.20) > 1e-12:
        return None
    old_canon = {k: v for k, v in canon.items() if k != "alpha_lat"}
    old_sid = _spec_id(old_canon)
    p = RUNS_0_DIR / f"{bundle_key}__{canon['x_key']}__{old_sid}.json"
    if p.exists():
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") == "ok" and rec.get("canon") == old_canon:
            rec["reused_cache"] = True
            return rec
    return None


def run_or_load_0d(
    arm_tag: str,
    spec: Dict[str, object],
    bundle: Dict[str, object],
    cfg: Dict[str, object],
    dev,
) -> Dict[str, object]:
    _assert_zero_leakage(0, 680, int(bundle["seed"]))
    canon = _make_canon(spec)
    sid = _spec_id(canon)
    fpath = RUNS_0D_DIR / f"{bundle['key']}__{canon['x_key']}__{sid}.json"
    if fpath.exists():
        rec = json.loads(fpath.read_text(encoding="utf-8"))
        if rec.get("status") == "ok" and rec.get("canon") == canon:
            rec["reused_cache"] = True
            return rec

    reused = _try_reuse_stage0(canon, str(bundle["key"]))
    if reused is not None:
        return reused

    tr_cfg = cfg["training"]
    res = train_combo_model(
        t_key=str(tr_cfg["t_key"]),
        x_key=canon["x_key"],
        D_obs=bundle["D_obs"],
        L_Q=bundle["L_Q"],
        T_weight=bundle["T_weight"],
        dt=float(bundle["dt"]),
        f_max_hz=float(bundle["f_max_hz"]),
        slope=bundle["slope"],
        coherency=bundle["coherency"],
        mode="US",
        hqs_ctx_cached=bundle["hqs_ctx"],
        rho_init_cached=float(bundle["rho_init"]),
        mu_unsup_cached=float(bundle["mu_unsup"]),
        n_stages=int(tr_cfg["n_stages"]),
        epochs=int(tr_cfg["epochs"]),
        lr=float(tr_cfg["lr"]),
        lam_l1=float(tr_cfg["lam_l1"]),
        mu_l2=float(tr_cfg["mu_l2"]),
        alpha_lat=float(canon["alpha_lat"]),
        lam_lat_mode=canon["lam_lat_mode"],
        sigma_floor=float(tr_cfg["sigma_floor"]),
        mu_oob=float(tr_cfg["mu_oob"]),
        post_barrier_patience=int(tr_cfg["post_barrier_patience"]),
        c_mode=canon["c_mode"],
        stage_eta_max=canon["stage_eta_max"],
        stage_rms_ratio_cap=canon["stage_rms_ratio_cap"],
        c_sigma_scale=canon["c_sigma_scale"],
        eta_init=canon["eta_init"],
        eta_max_cap=canon["eta_max_cap"],
        stage_placement=canon["stage_placement"],
        c_flat_slope=canon["c_flat_slope"],
        save_fixed_epochs=tuple(int(e) for e in tr_cfg["save_fixed_epochs"]),
        fast_cuda=bool(tr_cfg["fast_cuda"]),
        seed=int(bundle["seed"]),
        device=dev,
    )

    rec = {
        "status": "ok",
        "arm_tag": arm_tag,
        "bundle_key": bundle["key"],
        "q": bundle["q"],
        "snr_db": bundle["snr_db"],
        "seed": bundle["seed"],
        "canon": canon,
        "spec_id": sid,
        "metrics": eval_pred(res["pred"], bundle),
        "metrics_ep50": eval_pred(res["fixed_preds"][50], bundle),
        "metrics_ep85": eval_pred(res["fixed_preds"][85], bundle),
        "diag": {
            "train_s": res["train_s"],
            "infer_s": res["infer_s"],
            "peak_vram_mb": res["peak_vram_mb"],
            "n_params": res["n_params"],
            "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"],
            "sigma_est": res["sigma_est"],
            "lam_lat_effective": res["lam_lat_effective"],
            "stage_eta_max_effective": res["stage_eta_max_effective"],
            "rhos_final": res["rhos_final"],
            "stage_etas_final": res["stage_etas_final"],
            "infer_stage_update_ratio": res.get("infer_stage_update_ratio", []),
            "infer_stage_eta": res.get("infer_stage_eta", []),
            "tiled_vs_full_rel_diff": res.get("tiled_vs_full_rel_diff", 0.0),
            "stage_data_res": res.get("stage_data_res", []),
            "stage_lat_R": res.get("stage_lat_R", []),
        },
        "reused_cache": False,
    }
    save_json_atomic(fpath, rec)
    return rec


def eval_3seed_trio(
    name: str,
    label: str,
    spec_c: Dict[str, object],
    bundle_cache: Dict,
    cfg: Dict[str, object],
    dev,
) -> Dict[str, object]:
    spec_m0 = {
        "x_key": spec_c["x_key"],
        "lam_lat_mode": spec_c["lam_lat_mode"],
        "alpha_lat": spec_c.get("alpha_lat", 0.20),
        "c_mode": "off",
    }
    spec_post = dict(spec_c)
    spec_post["stage_placement"] = "post"

    per_cond = {}
    for cond_name, q, snr in STAGE0_4CONDS:
        seed_rows = []
        for seed in DEV_SEEDS:
            b = _get_bundle_cached(bundle_cache, q, snr, seed, dev, cfg)
            r_m0 = run_or_load_0d(f"0d_{name}_M0", spec_m0, b, cfg, dev)
            r_c = run_or_load_0d(f"0d_{name}_C", spec_c, b, cfg, dev)
            r_p = run_or_load_0d(f"0d_{name}_POST", spec_post, b, cfg, dev)
            seed_rows.append({"seed": seed, "M0": r_m0, "C": r_c, "POST": r_p})
            print(
                f"[0d-3s] {name:12s} ({label}) | {cond_name:9s} S{seed} | "
                f"M0={r_m0['metrics']['snr_blind']:6.3f} C={r_c['metrics']['snr_blind']:6.3f} POST={r_p['metrics']['snr_blind']:6.3f} | "
                f"ep50 ΔM0={r_c['metrics_ep50']['snr_blind']-r_m0['metrics_ep50']['snr_blind']:+6.3f} "
                f"ΔP={r_c['metrics_ep50']['snr_blind']-r_p['metrics_ep50']['snr_blind']:+6.3f} | "
                f"updR={_mean_upd_pct(r_c):4.2f}% etas={r_c['diag']['stage_etas_final']}",
                flush=True,
            )

        def _ms(role: str, key: str) -> Tuple[float, float]:
            vals = [sr[role]["metrics"][key] for sr in seed_rows]
            return float(np.mean(vals)), float(np.std(vals, ddof=0))

        d_cm0_b = [sr["C"]["metrics"]["snr_blind"] - sr["M0"]["metrics"]["snr_blind"] for sr in seed_rows]
        d_cp_b = [sr["C"]["metrics"]["snr_blind"] - sr["POST"]["metrics"]["snr_blind"] for sr in seed_rows]
        d_cm0_f = [sr["C"]["metrics"]["snr_fault"] - sr["M0"]["metrics"]["snr_fault"] for sr in seed_rows]
        d_cp_f = [sr["C"]["metrics"]["snr_fault"] - sr["POST"]["metrics"]["snr_fault"] for sr in seed_rows]
        d_cm0_50 = [sr["C"]["metrics_ep50"]["snr_blind"] - sr["M0"]["metrics_ep50"]["snr_blind"] for sr in seed_rows]
        d_cp_50 = [sr["C"]["metrics_ep50"]["snr_blind"] - sr["POST"]["metrics_ep50"]["snr_blind"] for sr in seed_rows]
        d_cm0_85 = [sr["C"]["metrics_ep85"]["snr_blind"] - sr["M0"]["metrics_ep85"]["snr_blind"] for sr in seed_rows]
        d_cp_85 = [sr["C"]["metrics_ep85"]["snr_blind"] - sr["POST"]["metrics_ep85"]["snr_blind"] for sr in seed_rows]

        per_cond[cond_name] = {
            "M0_blind": _ms("M0", "snr_blind"),
            "C_blind": _ms("C", "snr_blind"),
            "POST_blind": _ms("POST", "snr_blind"),
            "M0_fault": _ms("M0", "snr_fault"),
            "C_fault": _ms("C", "snr_fault"),
            "POST_fault": _ms("POST", "snr_fault"),
            "M0_gentle": _ms("M0", "snr_gentle"),
            "C_gentle": _ms("C", "snr_gentle"),
            "M0_lag95": _ms("M0", "abs_lag_ms_p95")[0],
            "C_lag95": _ms("C", "abs_lag_ms_p95")[0],
            "POST_lag95": _ms("POST", "abs_lag_ms_p95")[0],
            "C_L0": _ms("C", "mean_l0_blind")[0],
            "C_oob": _ms("C", "deep_oob_ratio")[0],
            "d_C_minus_M0_blind": float(np.mean(d_cm0_b)),
            "d_C_minus_POST_blind": float(np.mean(d_cp_b)),
            "d_C_minus_M0_fault": float(np.mean(d_cm0_f)),
            "d_C_minus_POST_fault": float(np.mean(d_cp_f)),
            "win_C_gt_M0_blind": f"{sum(x > 0 for x in d_cm0_b)}/3",
            "win_C_gt_POST_blind": f"{sum(x > 0 for x in d_cp_b)}/3",
            "d_C_minus_M0_ep50": float(np.mean(d_cm0_50)),
            "d_C_minus_POST_ep50": float(np.mean(d_cp_50)),
            "d_C_minus_M0_ep85": float(np.mean(d_cm0_85)),
            "d_C_minus_POST_ep85": float(np.mean(d_cp_85)),
            "mean_updR_pct": float(np.mean([_mean_upd_pct(sr["C"]) for sr in seed_rows])),
            "max_tfDiff": float(max(sr["C"]["diag"]["tiled_vs_full_rel_diff"] for sr in seed_rows)),
            "mean_train_s_C": float(np.mean([sr["C"]["diag"]["train_s"] for sr in seed_rows])),
            "n_params_C": int(seed_rows[0]["C"]["diag"]["n_params"]),
            "stage_etas_final": [sr["C"]["diag"]["stage_etas_final"] for sr in seed_rows],
            "per_seed_blind": {
                str(sr["seed"]): {
                    "M0": round(sr["M0"]["metrics"]["snr_blind"], 4),
                    "C": round(sr["C"]["metrics"]["snr_blind"], 4),
                    "POST": round(sr["POST"]["metrics"]["snr_blind"], 4),
                }
                for sr in seed_rows
            },
        }
    return {"name": name, "label": label, "spec": spec_c, "per_cond": per_cond}


def main() -> None:
    cfg = load_config()
    dev = get_device()
    t0 = time.perf_counter()
    bundle_cache: Dict = {}
    print(f"[Stage 0d] Device={dev} | Firewall: m_left(0..679) ONLY, DEV_SEEDS={DEV_SEEDS}", flush=True)

    # ------------------------------------------------------------------
    # Part 1a: Quick 1-seed (49001) alpha_lat screen on X0 + C_fix_10__after_hqs
    # ------------------------------------------------------------------
    print("\n================ STAGE 0d-1a: X0 light alpha_lat screen (seed=49001) ================", flush=True)
    x0_screen = []
    for alpha in (0.03, 0.06, 0.10):
        spec_c = {
            "x_key": "X0_None_1D",
            "lam_lat_mode": "nofloor",
            "alpha_lat": alpha,
            "c_mode": "fixed",
            "stage_eta_max": 0.10,
            "stage_rms_ratio_cap": 0.10,
            "stage_placement": "after_hqs",
        }
        spec_p = dict(spec_c)
        spec_p["stage_placement"] = "post"
        spec_m0 = {"x_key": "X0_None_1D", "lam_lat_mode": "nofloor", "alpha_lat": alpha, "c_mode": "off"}

        row_c = {}
        for cname, q, snr in STAGE0_4CONDS:
            b = _get_bundle_cached(bundle_cache, q, snr, 49001, dev, cfg)
            rc = run_or_load_0d(f"0d1a_X0_a{int(alpha*100):02d}_C", spec_c, b, cfg, dev)
            rp = run_or_load_0d(f"0d1a_X0_a{int(alpha*100):02d}_POST", spec_p, b, cfg, dev)
            rm = run_or_load_0d(f"0d1a_X0_a{int(alpha*100):02d}_M0", spec_m0, b, cfg, dev)
            rc_m0 = float(rm["metrics"]["snr_blind"])
            rc_c = float(rc["metrics"]["snr_blind"])
            rc_p = float(rp["metrics"]["snr_blind"])
            row_c[cname] = {
                "M0": rc_m0,
                "C": rc_c,
                "POST": rc_p,
                "ep50_dM0": float(rc["metrics_ep50"]["snr_blind"] - rm["metrics_ep50"]["snr_blind"]),
                "ep50_dP": float(rc["metrics_ep50"]["snr_blind"] - rp["metrics_ep50"]["snr_blind"]),
                "updR": _mean_upd_pct(rc),
            }
            print(
                f"[0d-1a] X0 a={alpha:.2f} | {cname:9s} | M0={rc_m0:6.3f} C={rc_c:6.3f} POST={rc_p:6.3f} | "
                f"ΔM0={rc_c-rc_m0:+6.3f} ΔP={rc_c-rc_p:+6.3f} | ep50 ΔM0={row_c[cname]['ep50_dM0']:+6.3f} ΔP={row_c[cname]['ep50_dP']:+6.3f}",
                flush=True,
            )
        mean4_c = float(np.mean([row_c[c]["C"] for c, _, _ in STAGE0_4CONDS]))
        n_both_win = sum(1 for c, _, _ in STAGE0_4CONDS if row_c[c]["C"] > row_c[c]["M0"] and row_c[c]["C"] > row_c[c]["POST"])
        mean_d_m0 = float(np.mean([row_c[c]["C"] - row_c[c]["M0"] for c, _, _ in STAGE0_4CONDS]))
        mean_d_p = float(np.mean([row_c[c]["C"] - row_c[c]["POST"] for c, _, _ in STAGE0_4CONDS]))
        x0_screen.append(
            {
                "alpha_lat": alpha,
                "spec": spec_c,
                "conds": row_c,
                "mean4_C": round(mean4_c, 4),
                "n_both_win_4c": n_both_win,
                "mean_dM0": round(mean_d_m0, 4),
                "mean_dP": round(mean_d_p, 4),
                "score": round(mean4_c + 0.5 * n_both_win + 0.3 * min(row_c["Q50_SNR0"]["C"] - row_c["Q50_SNR0"]["POST"], 0.0), 4),
            }
        )

    best_x0 = max(x0_screen, key=lambda r: (r["n_both_win_4c"], r["mean4_C"]))
    print(f"[0d-1a] Winning X0 light-alpha: alpha={best_x0['alpha_lat']} (both_win={best_x0['n_both_win_4c']}/4, mean4_C={best_x0['mean4_C']:.3f})", flush=True)

    # ------------------------------------------------------------------
    # Part 1b: Full 3-seed verification of winning X0 light-alpha
    # ------------------------------------------------------------------
    print("\n================ STAGE 0d-1b: Full 3-Seed Verification of Winning X0 Light-Alpha ================", flush=True)
    a_win = float(best_x0["alpha_lat"])
    x0_3s = eval_3seed_trio(
        name=f"D1_X0_a{int(a_win*100):02d}",
        label=f"X0_nofloor_a{a_win:.2f}_C_fix_10__after_hqs",
        spec_c=best_x0["spec"],
        bundle_cache=bundle_cache,
        cfg=cfg,
        dev=dev,
    )

    # ------------------------------------------------------------------
    # Part 2a: Quick 1-seed (49001) gentler after_hqs screen on X1_nofloor
    # ------------------------------------------------------------------
    print("\n================ STAGE 0d-2a: X1_nofloor gentler after_hqs screen (seed=49001) ================", flush=True)
    x1_cands = [
        (
            "D2a_sig08",
            "X1_nofloor_C_sig_08__after_hqs",
            {
                "x_key": "X1_CNN_NoLN",
                "lam_lat_mode": "nofloor",
                "alpha_lat": 0.20,
                "c_mode": "sigma_adaptive",
                "c_sigma_scale": 0.08,
                "eta_max_cap": 0.08,
                "stage_rms_ratio_cap": 0.06,
                "stage_placement": "after_hqs",
            },
        ),
        (
            "D2b_learn02",
            "X1_nofloor_C_learn02__after_hqs",
            {
                "x_key": "X1_CNN_NoLN",
                "lam_lat_mode": "nofloor",
                "alpha_lat": 0.20,
                "c_mode": "learnable",
                "eta_init": 0.02,
                "eta_max_cap": 0.08,
                "stage_rms_ratio_cap": 0.06,
                "stage_placement": "after_hqs",
            },
        ),
    ]
    x1_screen = []
    for xname, xlabel, xspec in x1_cands:
        spec_m0 = {"x_key": "X1_CNN_NoLN", "lam_lat_mode": "nofloor", "alpha_lat": 0.20, "c_mode": "off"}
        spec_p = dict(xspec)
        spec_p["stage_placement"] = "post"
        row_c = {}
        for cname, q, snr in STAGE0_4CONDS:
            b = _get_bundle_cached(bundle_cache, q, snr, 49001, dev, cfg)
            rm = run_or_load_0d(f"0d2a_{xname}_M0", spec_m0, b, cfg, dev)
            rc = run_or_load_0d(f"0d2a_{xname}_C", xspec, b, cfg, dev)
            rp = run_or_load_0d(f"0d2a_{xname}_POST", spec_p, b, cfg, dev)
            rc_m0 = float(rm["metrics"]["snr_blind"])
            rc_c = float(rc["metrics"]["snr_blind"])
            rc_p = float(rp["metrics"]["snr_blind"])
            row_c[cname] = {
                "M0": rc_m0,
                "C": rc_c,
                "POST": rc_p,
                "ep50_dM0": float(rc["metrics_ep50"]["snr_blind"] - rm["metrics_ep50"]["snr_blind"]),
                "ep50_dP": float(rc["metrics_ep50"]["snr_blind"] - rp["metrics_ep50"]["snr_blind"]),
                "updR": _mean_upd_pct(rc),
                "etas": rc["diag"]["stage_etas_final"],
            }
            print(
                f"[0d-2a] {xname:12s} | {cname:9s} | M0={rc_m0:6.3f} C={rc_c:6.3f} POST={rc_p:6.3f} | "
                f"ΔM0={rc_c-rc_m0:+6.3f} ΔP={rc_c-rc_p:+6.3f} | updR={row_c[cname]['updR']:4.2f}% etas={row_c[cname]['etas']}",
                flush=True,
            )
        mean4_c = float(np.mean([row_c[c]["C"] for c, _, _ in STAGE0_4CONDS]))
        n_both = sum(1 for c, _, _ in STAGE0_4CONDS if row_c[c]["C"] > row_c[c]["M0"] and row_c[c]["C"] > row_c[c]["POST"])
        x1_screen.append(
            {
                "name": xname,
                "label": xlabel,
                "spec": xspec,
                "conds": row_c,
                "mean4_C": round(mean4_c, 4),
                "n_both_win_4c": n_both,
            }
        )

    best_x1 = max(x1_screen, key=lambda r: (r["n_both_win_4c"], r["mean4_C"]))
    print(f"[0d-2a] Winning X1 gentler after_hqs: {best_x1['name']} (both_win={best_x1['n_both_win_4c']}/4, mean4_C={best_x1['mean4_C']:.3f})", flush=True)

    # ------------------------------------------------------------------
    # Part 2b: Full 3-seed verification of winning X1 gentler after_hqs
    # ------------------------------------------------------------------
    print("\n================ STAGE 0d-2b: Full 3-Seed Verification of Winning X1 Gentler after_hqs ================", flush=True)
    x1_3s = eval_3seed_trio(
        name=best_x1["name"],
        label=best_x1["label"],
        spec_c=best_x1["spec"],
        bundle_cache=bundle_cache,
        cfg=cfg,
        dev=dev,
    )

    # Load Stage 0c summary to compare side-by-side in zero-omission report + figure
    s0c = json.loads((ROOT / "results" / "stage0c_summary.json").read_text(encoding="utf-8"))
    summary = {
        "seeds": list(DEV_SEEDS),
        "x0_alpha_screen_49001": x0_screen,
        "x1_gentler_screen_49001": x1_screen,
        "finalists_3seed": [x0_3s, x1_3s] + s0c["candidates"],
    }
    save_json_atomic(ROOT / "results" / "stage0d_summary.json", summary)

    # Build comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)
    cands = summary["finalists_3seed"]
    cond_names = [c for c, _, _ in STAGE0_4CONDS]
    cx = np.arange(len(cands))
    w = 0.19

    ax = axes[0]
    for ci, cname in enumerate(cond_names):
        vals = [c["per_cond"][cname]["d_C_minus_M0_blind"] for c in cands]
        ax.bar(cx + (ci - 1.5) * w, vals, width=w, label=cname)
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_xticks(cx)
    ax.set_xticklabels([c["name"] for c in cands], fontsize=8.5, rotation=12)
    ax.set_ylabel("3-Seed Mean Δ Blind SNR: C - M0 (dB)")
    ax.set_title("(a) Causal Gain vs M0 across All 4 Dev Conditions")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    for ci, cname in enumerate(cond_names):
        vals = [c["per_cond"][cname]["d_C_minus_POST_blind"] for c in cands]
        ax.bar(cx + (ci - 1.5) * w, vals, width=w, label=cname)
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_xticks(cx)
    ax.set_xticklabels([c["name"] for c in cands], fontsize=8.5, rotation=12)
    ax.set_ylabel("3-Seed Mean Δ Blind SNR: C - POST (dB)")
    ax.set_title("(b) Interleaving Gain vs POST across All 4 Dev Conditions")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig_p = FIG_DIR / "fig0d_stage0d_comparison.png"
    fig.savefig(fig_p, dpi=300)
    plt.close(fig)

    # Build zero-omission Stage 0d report
    lines: List[str] = []
    lines.append("# Stage 0d 定向根因修复验证报告（独立左区 `m_left`, Checkpoint 1 终审）\n")
    lines.append(
        "> **零泄漏声明**：本报告全部结果严格仅在 `m_left (x=0..679)` 与开发种子 `49001..49003` 上生成，"
        "未触碰任何测试集（`m680`、`F3`、Volve、`C1–C4`、`TEST_SEEDS`）。\n"
    )
    lines.append("![Stage 0d Comparison](figures/fig0d_stage0d_comparison.png)\n")

    lines.append("## 1. Part 1a：`X0` 轻量 `alpha_lat ∈ {0.03, 0.06, 0.10}` 单种子筛查（`seed=49001`, 4 工况全量）\n")
    lines.append("| `alpha_lat` | 工况 | `M0` | **`C`** | `POST` | `Δ(C−M0)` | `Δ(C−POST)` | `ep50 ΔM0 / ΔP` | `updR` |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---|---:|")
    for r in x0_screen:
        for cname in cond_names:
            d = r["conds"][cname]
            lines.append(
                f"| `{r['alpha_lat']:.2f}` | `{cname}` | {d['M0']:.3f} | **{d['C']:.3f}** | {d['POST']:.3f} | "
                f"`{d['C']-d['M0']:+.3f}` | `{d['C']-d['POST']:+.3f}` | `{d['ep50_dM0']:+.3f}` / `{d['ep50_dP']:+.3f}` | {d['updR']:.2f}% |"
            )
    lines.append(f"\n> **反超主推 / 恶化项核查（表 1）**：胜出 `alpha_lat = {best_x0['alpha_lat']:.2f}`（双胜 `{best_x0['n_both_win_4c']}/4` 格，4 格均 `C = {best_x0['mean4_C']:.3f} dB`）。\n")

    lines.append("## 2. Part 2a：`X1_nofloor` 温和 `after_hqs`（`C_sig_08` vs `C_learn02`）单种子筛查（`seed=49001`）\n")
    lines.append("| 变体 | 工况 | `M0` | **`C`** | `POST` | `Δ(C−M0)` | `Δ(C−POST)` | `ep50 ΔM0 / ΔP` | `updR` / `etas` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|---|")
    for r in x1_screen:
        for cname in cond_names:
            d = r["conds"][cname]
            lines.append(
                f"| `{r['name']}` | `{cname}` | {d['M0']:.3f} | **{d['C']:.3f}** | {d['POST']:.3f} | "
                f"`{d['C']-d['M0']:+.3f}` | `{d['C']-d['POST']:+.3f}` | `{d['ep50_dM0']:+.3f}` / `{d['ep50_dP']:+.3f}` | {d['updR']:.2f}% / `{d['etas']}` |"
            )
    lines.append(f"\n> **反超主推 / 恶化项核查（表 2）**：胜出 `X1` 温和组为 `{best_x1['name']}`（双胜 `{best_x1['n_both_win_4c']}/4` 格，4 格均 `C = {best_x1['mean4_C']:.3f} dB`）。\n")

    lines.append("## 3. 全部 5 组决赛候选 3 种子同台终审表（`D1_X0_light`、`D2_X1_gentle` 与 Stage 0c 三组零省略并列）\n")
    lines.append("| 候选 (`配方`) | 参数 | 工况 | `M0` 盲道 | **`C` 盲道** | `POST` 盲道 | `Δ(C−M0)` 盲/复 (胜率) | `Δ(C−POST)` 盲/复 (胜率) | `ep50 ΔM0/ΔP` | `ep85 ΔM0/ΔP` | `lag95` M0/C/P | `updR` / 耗时 |")
    lines.append("|---|---:|---|---:|---:|---:|---|---|---|---|---|---|")
    worse_all = []
    for c in cands:
        for cname in cond_names:
            pc = c["per_cond"][cname]
            if pc["d_C_minus_M0_blind"] < 0 or pc["d_C_minus_POST_blind"] < 0:
                worse_all.append(f"{c['name']}@{cname}(ΔM0={pc['d_C_minus_M0_blind']:+.3f}, ΔP={pc['d_C_minus_POST_blind']:+.3f})")
            lines.append(
                f"| **{c['name']}** (`{c['label']}`) | {pc['n_params_C']} | `{cname}` | "
                f"{pc['M0_blind'][0]:.3f}±{pc['M0_blind'][1]:.3f} | **{pc['C_blind'][0]:.3f}±{pc['C_blind'][1]:.3f}** | "
                f"{pc['POST_blind'][0]:.3f}±{pc['POST_blind'][1]:.3f} | "
                f"`{pc['d_C_minus_M0_blind']:+.3f}`/`{pc['d_C_minus_M0_fault']:+.3f}` ({pc['win_C_gt_M0_blind']}) | "
                f"`{pc['d_C_minus_POST_blind']:+.3f}`/`{pc['d_C_minus_POST_fault']:+.3f}` ({pc['win_C_gt_POST_blind']}) | "
                f"`{pc['d_C_minus_M0_ep50']:+.3f}`/`{pc['d_C_minus_POST_ep50']:+.3f}` | "
                f"`{pc['d_C_minus_M0_ep85']:+.3f}`/`{pc['d_C_minus_POST_ep85']:+.3f}` | "
                f"{pc['M0_lag95']:.1f}/{pc['C_lag95']:.1f}/{pc['POST_lag95']:.1f} | "
                f"{pc['mean_updR_pct']:.2f}% / {pc['mean_train_s_C']:.0f}s |"
            )
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 3）**：全部 5 组 × 4 工况中 `M0` 或 `POST` 反超 `C` 的条目："
        f"{('; '.join(worse_all) if worse_all else '无')}。\n"
    )

    rep_p = ROOT / "RESULTS_STAGE0D_ZH.md"
    rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Stage 0d] Report -> {rep_p}", flush=True)
    print(f"[Stage 0d] Figure -> {fig_p}", flush=True)
    print(f"[Stage 0d] COMPLETE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
