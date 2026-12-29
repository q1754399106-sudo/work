"""Stage 0 Controlled Independent Left-Half (m_left) Exploration & M3* Selection.

Strictly obeys the zero-leakage firewall:
- ONLY accesses Marmousi-II left half `m_left` (`x_start=0, nx=680`).
- ONLY uses dev seeds `DEV_SEEDS = (49001, 49002, 49003)`.
- NEVER touches `m680`, `F3`, `Volve`, `C1-C4`, or `TEST_SEEDS`.

Three-step orthogonal screening:
- Phase 0a: Backbone {X0, X1, X3} x lam_lat_mode {floor, nofloor, zero} x C {off, C_fix_03} (seed 49001, 3 conds)
- Phase 0b: Step-size rules (fixed 0.01/0.03/0.06/0.10, learnable +4, sigma-adaptive 0.15/0.30) +
            stage placements (after_lat, after_hqs, after_lat_2sub, post) on Top-2 backbones from 0a (seed 49001, 3 conds)
- Phase 0c: Top-2 finalist recipes + Round 5 original M3_orig verified with matched (M0, M3_cand, M3_cand_post)
            across 4 dev conditions (Q50/15dB, Q50/5dB, Q50/0dB, Q25/15dB) x 3 dev seeds (49001..49003).
- Report:   Mechanically exports zero-omission RESULTS_STAGE0_ZH.md + figures/fig0_stage0_dev_selection.png
            and STOPS cleanly for Checkpoint 1 human approval before freezing M3*.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_1d_tw_unsupervised, aci_2d_dip_tw_unsupervised, acs_inverse_q
from datasets import DEV_SEEDS, load_config, make_marmousi2_benchmark
from metrics import compute_multiband_errors, evaluate_2d_synthetic
from models import precompute_hqs_context
from physics_ops import build_time_weight, estimate_coherence_band, estimate_structure_tensor_dip
from trainers import estimate_unsupervised_mu_and_rho, get_device, train_combo_model

RUNS_DIR = ROOT / "results" / "stage0_runs"
BASE_DIR = ROOT / "results" / "stage0_baselines"
FIG_DIR = ROOT / "figures"
for _d in (RUNS_DIR, BASE_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

STAGE0_3CONDS = [
    ("Q50_SNR5", 50.0, 5.0),
    ("Q50_SNR15", 50.0, 15.0),
    ("Q25_SNR15", 25.0, 15.0),
]
STAGE0_4CONDS = [
    ("Q50_SNR15", 50.0, 15.0),
    ("Q50_SNR5", 50.0, 5.0),
    ("Q50_SNR0", 50.0, 0.0),
    ("Q25_SNR15", 25.0, 15.0),
]


def save_json_atomic(path: Path, payload: Dict[str, object]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _assert_zero_leakage(x_start: int, nx: int, seed: int) -> None:
    assert int(x_start) == 0 and int(nx) == 680, f"FIREWALL VIOLATION: Stage 0 only allows m_left (0..679), got ({x_start}, {nx})"
    assert int(seed) in DEV_SEEDS, f"FIREWALL VIOLATION: seed={seed} not in DEV_SEEDS={DEV_SEEDS}"


def _spec_id(spec: Dict[str, object]) -> str:
    s = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


def build_dev_bundle(q_val: float, snr_db: float, seed: int, dev, cfg: Dict[str, object]) -> Dict[str, object]:
    _assert_zero_leakage(0, 680, seed)
    bm = make_marmousi2_benchmark(q_const=q_val, snr_db=snr_db, seed=seed, x_start=0, nx_target=680)
    D_obs = np.asarray(bm["D_obs"], dtype=np.float64)
    D_sta = np.asarray(bm["D_sta"], dtype=np.float64)
    L_Q = np.asarray(bm["L_Q"], dtype=np.float64)
    dt = float(bm["dt"])
    nt = int(bm["nt"])
    T_weight = build_time_weight(nt, dt, q_eff=q_val, f_dom=float(bm["f0"]))
    band = estimate_coherence_band(
        D_obs,
        dt=dt,
        t_slice=slice(nt // 2, nt),
        min_fmax_hz=float(cfg["synthetic_band"]["min_fmax_hz"]),
    )
    f_max_hz = float(min(band["f_max_hz"], float(cfg["synthetic_band"]["fmax_cap_hz"])))
    slope, coh = estimate_structure_tensor_dip(D_obs)
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    mu_unsup, rho_init = estimate_unsupervised_mu_and_rho(Y_norm, T_weight, L_Q, None)
    hqs_ctx = precompute_hqs_context(Y_norm, T_weight, L_Q=L_Q, device=dev)

    return {
        "key": f"mleft_Q{int(q_val)}_SNR{int(snr_db)}_S{int(seed)}",
        "q": float(q_val),
        "snr_db": float(snr_db),
        "seed": int(seed),
        "dt": dt,
        "nt": nt,
        "nx": int(bm["nx"]),
        "D_obs": D_obs,
        "D_sta": D_sta,
        "L_Q": L_Q,
        "T_weight": T_weight,
        "f_max_hz": f_max_hz,
        "slope": slope,
        "coherency": coh,
        "blind_mask": np.asarray(bm["blind_mask"], dtype=bool),
        "fault_mask": np.asarray(bm["fault_mask"], dtype=bool),
        "gentle_mask": np.asarray(bm["gentle_mask"], dtype=bool),
        "mu_unsup": mu_unsup,
        "rho_init": rho_init,
        "hqs_ctx": hqs_ctx,
    }


def ensure_dev_baselines(bundle: Dict[str, object]) -> Dict[str, object]:
    p = BASE_DIR / f"{bundle['key']}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    D_obs = bundle["D_obs"]
    D_sta = bundle["D_sta"]
    L_Q = bundle["L_Q"]
    Tw = bundle["T_weight"]
    dt = float(bundle["dt"])
    f_max = float(bundle["f_max_hz"])
    bm = bundle["blind_mask"]
    fm = bundle["fault_mask"]
    gm = bundle["gentle_mask"]

    preds = {
        "Uncomp": D_obs,
        "ACS": acs_inverse_q(D_obs, dt=dt, q_profile=float(bundle["q"]), sigma2=0.02),
        "ACI_1D_Tw_Unsup": aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)[0],
        "ACI_2D_Dip_Tw_Unsup": aci_2d_dip_tw_unsupervised(
            D_obs, L_Q, Tw=Tw, slope=bundle["slope"], coherency=bundle["coherency"]
        )[0],
    }
    out = {"key": bundle["key"], "f_max_hz": f_max, "methods": {}}
    for name, pr in preds.items():
        ev = evaluate_2d_synthetic(pr, D_sta, D_obs, dt=dt, blind_mask=bm, fault_mask=fm, gentle_mask=gm)
        ev["multiband_errors"] = compute_multiband_errors(pr, D_sta, dt=dt, f_max_hz=f_max, blind_mask=bm)
        out["methods"][name] = ev
    save_json_atomic(p, out)
    return out


def eval_pred(pred: np.ndarray, bundle: Dict[str, object]) -> Dict[str, object]:
    ev = evaluate_2d_synthetic(
        pred,
        bundle["D_sta"],
        bundle["D_obs"],
        dt=float(bundle["dt"]),
        blind_mask=bundle["blind_mask"],
        fault_mask=bundle["fault_mask"],
        gentle_mask=bundle["gentle_mask"],
    )
    ev["multiband_errors"] = compute_multiband_errors(
        pred, bundle["D_sta"], dt=float(bundle["dt"]), f_max_hz=float(bundle["f_max_hz"]), blind_mask=bundle["blind_mask"]
    )
    return ev


def run_or_load_arm(
    arm_tag: str,
    spec: Dict[str, object],
    bundle: Dict[str, object],
    cfg: Dict[str, object],
    dev,
) -> Dict[str, object]:
    """Execute one training spec on a dev bundle, with exact hash-keyed caching so identical configs reuse."""
    canon = {
        "x_key": str(spec["x_key"]),
        "lam_lat_mode": str(spec["lam_lat_mode"]),
        "c_mode": str(spec["c_mode"]),
        "stage_eta_max": float(spec.get("stage_eta_max", 0.01)),
        "stage_rms_ratio_cap": float(spec.get("stage_rms_ratio_cap", 0.02)),
        "c_sigma_scale": float(spec.get("c_sigma_scale", 0.15)),
        "eta_init": float(spec.get("eta_init", 0.03)),
        "eta_max_cap": float(spec.get("eta_max_cap", 0.10)),
        "stage_placement": str(spec.get("stage_placement", "after_lat")),
        "c_flat_slope": bool(spec.get("c_flat_slope", False)),
    }
    if canon["c_mode"] == "off":
        canon["stage_eta_max"] = 0.0
        canon["stage_rms_ratio_cap"] = 0.0
        canon["c_sigma_scale"] = 0.0
        canon["eta_init"] = 0.0
        canon["eta_max_cap"] = 0.0
        canon["stage_placement"] = "off"
        canon["c_flat_slope"] = False

    sid = _spec_id(canon)
    fpath = RUNS_DIR / f"{bundle['key']}__{canon['x_key']}__{sid}.json"
    if fpath.exists():
        rec = json.loads(fpath.read_text(encoding="utf-8"))
        if rec.get("status") == "ok" and rec.get("canon") == canon:
            rec["reused_cache"] = True
            return rec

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
        alpha_lat=float(tr_cfg["alpha"]),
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

    ev_best = eval_pred(res["pred"], bundle)
    ev_ep50 = eval_pred(res["fixed_preds"][50], bundle)
    ev_ep85 = eval_pred(res["fixed_preds"][85], bundle)

    rec = {
        "status": "ok",
        "arm_tag": arm_tag,
        "bundle_key": bundle["key"],
        "q": bundle["q"],
        "snr_db": bundle["snr_db"],
        "seed": bundle["seed"],
        "canon": canon,
        "spec_id": sid,
        "metrics": ev_best,
        "metrics_ep50": ev_ep50,
        "metrics_ep85": ev_ep85,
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


def _get_bundle_cached(cache: Dict, q: float, snr: float, seed: int, dev, cfg: Dict[str, object]) -> Dict[str, object]:
    k = (float(q), float(snr), int(seed))
    if k not in cache:
        cache[k] = build_dev_bundle(q, snr, seed, dev, cfg)
        ensure_dev_baselines(cache[k])
    return cache[k]


def _mean_upd_pct(rec: Dict[str, object]) -> float:
    ur = rec["diag"].get("infer_stage_update_ratio", [])
    return 100.0 * float(np.mean(ur)) if ur else 0.0


def run_phase_0a(bundle_cache: Dict, cfg: Dict[str, object], dev) -> Dict[str, object]:
    """Phase 0a: Backbone {X0, X1, X3} x lam_lat {floor, nofloor, zero} x C {off, C_fix_03} (seed 49001)."""
    print("\n================ STAGE 0a: Backbone x lam_lat x C Screen (seed=49001) ================", flush=True)
    seed = 49001
    backbones = ("X0_None_1D", "X1_CNN_NoLN", "X3_LocalAttn")
    lam_modes = ("floor", "nofloor", "zero")
    rows = []

    for xk in backbones:
        for lm in lam_modes:
            for c_on in (False, True):
                tag = f"0a_{xk[:2]}_{lm}_{'C03' if c_on else 'M0'}"
                spec = {
                    "x_key": xk,
                    "lam_lat_mode": lm,
                    "c_mode": "fixed" if c_on else "off",
                    "stage_eta_max": 0.03 if c_on else 0.0,
                    "stage_rms_ratio_cap": 0.05 if c_on else 0.0,
                    "stage_placement": "after_lat",
                }
                cond_res = {}
                for cname, q, snr in STAGE0_3CONDS:
                    b = _get_bundle_cached(bundle_cache, q, snr, seed, dev, cfg)
                    rec = run_or_load_arm(tag, spec, b, cfg, dev)
                    cond_res[cname] = rec
                    flag = "CACHE" if rec.get("reused_cache") else f"{rec['diag']['train_s']:.1f}s"
                    m = rec["metrics"]
                    print(
                        f"[0a] {tag:18s} | {cname:9s} ({flag:>6s}) | blind={m['snr_blind']:6.3f} "
                        f"fault={m['snr_fault']:6.3f} gentle={m['snr_gentle']:6.3f} "
                        f"lag95={m['abs_lag_ms_p95']:4.1f} updR={_mean_upd_pct(rec):4.2f}% ep={rec['diag']['best_epoch']}/{rec['diag']['epochs_run']}",
                        flush=True,
                    )
                rows.append({"tag": tag, "x_key": xk, "lam_lat_mode": lm, "c_on": c_on, "spec": spec, "conds": cond_res})

    # Rank (x_key, lam_lat_mode) pairs transparently
    pair_scores = []
    by_key = {(r["x_key"], r["lam_lat_mode"], r["c_on"]): r for r in rows}
    for xk in backbones:
        for lm in lam_modes:
            r0 = by_key[(xk, lm, False)]
            r1 = by_key[(xk, lm, True)]
            b_m0 = [r0["conds"][c]["metrics"]["snr_blind"] for c, _, _ in STAGE0_3CONDS]
            b_c = [r1["conds"][c]["metrics"]["snr_blind"] for c, _, _ in STAGE0_3CONDS]
            f_m0 = [r0["conds"][c]["metrics"]["snr_fault"] for c, _, _ in STAGE0_3CONDS]
            f_c = [r1["conds"][c]["metrics"]["snr_fault"] for c, _, _ in STAGE0_3CONDS]
            mean_b_c = float(np.mean(b_c))
            mean_db = float(np.mean([a - b for a, b in zip(b_c, b_m0)]))
            db_5 = float(b_c[0] - b_m0[0])
            df_5 = float(f_c[0] - f_m0[0])
            db_q25 = float(b_c[2] - b_m0[2])
            pair_scores.append(
                {
                    "x_key": xk,
                    "lam_lat_mode": lm,
                    "blind_M0_3c": [round(v, 4) for v in b_m0],
                    "blind_C_3c": [round(v, 4) for v in b_c],
                    "fault_M0_3c": [round(v, 4) for v in f_m0],
                    "fault_C_3c": [round(v, 4) for v in f_c],
                    "mean_blind_C": round(mean_b_c, 4),
                    "mean_delta_blind": round(mean_db, 4),
                    "delta_5dB_blind": round(db_5, 4),
                    "delta_5dB_fault": round(df_5, 4),
                    "delta_Q25_blind": round(db_q25, 4),
                    "Q25_blind_C": round(b_c[2], 4),
                    "ep50_delta_5dB_blind": round(
                        r1["conds"]["Q50_SNR5"]["metrics_ep50"]["snr_blind"]
                        - r0["conds"]["Q50_SNR5"]["metrics_ep50"]["snr_blind"],
                        4,
                    ),
                }
            )

    # Select best lam_lat_mode per backbone (highest mean_blind_C), then select Top-2 distinct backbones
    best_per_bb = {}
    for xk in backbones:
        cands = [p for p in pair_scores if p["x_key"] == xk]
        best_per_bb[xk] = max(cands, key=lambda p: p["mean_blind_C"])

    # Always include the #1 absolute backbone, plus either #2 absolute or X0_None_1D if X0 has strong causal gain
    ranked_bb = sorted(best_per_bb.values(), key=lambda p: p["mean_blind_C"], reverse=True)
    selected_top2 = [
        {"x_key": ranked_bb[0]["x_key"], "lam_lat_mode": ranked_bb[0]["lam_lat_mode"], "reason": "Rank-1 mean_blind_C"},
        {"x_key": ranked_bb[1]["x_key"], "lam_lat_mode": ranked_bb[1]["lam_lat_mode"], "reason": "Rank-2 mean_blind_C"},
    ]
    # Also include best X0 absolute SNR (pure-C zero-lam_lat) and best X0 causal lift if not already present
    x0_best_abs = best_per_bb["X0_None_1D"]
    if all(not (s["x_key"] == "X0_None_1D" and s["lam_lat_mode"] == x0_best_abs["lam_lat_mode"]) for s in selected_top2):
        selected_top2.append(
            {
                "x_key": "X0_None_1D",
                "lam_lat_mode": x0_best_abs["lam_lat_mode"],
                "reason": "Best X0 mean_blind_C (CNN-free pure-C)",
            }
        )
    x0_best_lift = max([p for p in pair_scores if p["x_key"] == "X0_None_1D"], key=lambda p: p["mean_delta_blind"])
    if all(not (s["x_key"] == "X0_None_1D" and s["lam_lat_mode"] == x0_best_lift["lam_lat_mode"]) for s in selected_top2) and x0_best_lift["mean_delta_blind"] > 0.15:
        selected_top2.append(
            {
                "x_key": "X0_None_1D",
                "lam_lat_mode": x0_best_lift["lam_lat_mode"],
                "reason": "CNN-free pure-C causal probe",
            }
        )

    out = {"seed": seed, "pair_scores": pair_scores, "best_per_backbone": best_per_bb, "selected_for_0b": selected_top2}
    save_json_atomic(ROOT / "results" / "stage0a_summary.json", out)
    print(f"[0a] Selected for Stage 0b: {selected_top2}", flush=True)
    return out


def run_phase_0b(s0a: Dict[str, object], bundle_cache: Dict, cfg: Dict[str, object], dev) -> Dict[str, object]:
    """Phase 0b: Step-size rules & stage placement sweep on Top-2 backbones from 0a (seed 49001)."""
    print("\n================ STAGE 0b: Step-Size Rules & Placement Sweep (seed=49001) ================", flush=True)
    seed = 49001
    selected = s0a["selected_for_0b"]
    all_variants = []

    step_templates = [
        ("M0", {"c_mode": "off"}),
        ("C_fix_01", {"c_mode": "fixed", "stage_eta_max": 0.01, "stage_rms_ratio_cap": 0.02, "stage_placement": "after_lat"}),
        ("C_fix_03", {"c_mode": "fixed", "stage_eta_max": 0.03, "stage_rms_ratio_cap": 0.05, "stage_placement": "after_lat"}),
        ("C_fix_06", {"c_mode": "fixed", "stage_eta_max": 0.06, "stage_rms_ratio_cap": 0.08, "stage_placement": "after_lat"}),
        ("C_fix_10", {"c_mode": "fixed", "stage_eta_max": 0.10, "stage_rms_ratio_cap": 0.10, "stage_placement": "after_lat"}),
        ("C_learn", {"c_mode": "learnable", "eta_init": 0.03, "eta_max_cap": 0.10, "stage_rms_ratio_cap": 0.08, "stage_placement": "after_lat"}),
        ("C_sig_15", {"c_mode": "sigma_adaptive", "c_sigma_scale": 0.15, "eta_max_cap": 0.10, "stage_rms_ratio_cap": 0.08, "stage_placement": "after_lat"}),
        ("C_sig_30", {"c_mode": "sigma_adaptive", "c_sigma_scale": 0.30, "eta_max_cap": 0.10, "stage_rms_ratio_cap": 0.08, "stage_placement": "after_lat"}),
    ]

    finalist_pool = []
    for sel in selected:
        xk = str(sel["x_key"])
        lm = str(sel["lam_lat_mode"])
        bb_records = {}

        # Step 1: Run all step-size rules at after_lat
        for vname, vspec in step_templates:
            full_spec = {"x_key": xk, "lam_lat_mode": lm, **vspec}
            tag = f"0b_{xk[:2]}_{lm}_{vname}"
            cond_res = {}
            for cname, q, snr in STAGE0_3CONDS:
                b = _get_bundle_cached(bundle_cache, q, snr, seed, dev, cfg)
                rec = run_or_load_arm(tag, full_spec, b, cfg, dev)
                cond_res[cname] = rec
                flag = "CACHE" if rec.get("reused_cache") else f"{rec['diag']['train_s']:.1f}s"
                m = rec["metrics"]
                print(
                    f"[0b] {tag:26s} | {cname:9s} ({flag:>6s}) | blind={m['snr_blind']:6.3f} "
                    f"fault={m['snr_fault']:6.3f} ep50={rec['metrics_ep50']['snr_blind']:6.3f} "
                    f"updR={_mean_upd_pct(rec):4.2f}% etas={rec['diag']['stage_etas_final']}",
                    flush=True,
                )
            bb_records[vname] = {"tag": tag, "spec": full_spec, "conds": cond_res}

        # Pick best step rule on this backbone (composite: 0.5*Q50_5 + 0.25*Q50_15 + 0.25*Q25_15, with 15dB/Q25 non-degradation)
        m0_c = bb_records["M0"]["conds"]
        best_step_name = None
        best_step_score = -1e9
        for vname, _ in step_templates[1:]:
            cr = bb_records[vname]["conds"]
            sc = (
                0.50 * cr["Q50_SNR5"]["metrics"]["snr_blind"]
                + 0.25 * cr["Q50_SNR15"]["metrics"]["snr_blind"]
                + 0.25 * cr["Q25_SNR15"]["metrics"]["snr_blind"]
            )
            # Soft penalty if 15dB or Q25 degrades > 0.10 dB vs M0
            d15 = cr["Q50_SNR15"]["metrics"]["snr_blind"] - m0_c["Q50_SNR15"]["metrics"]["snr_blind"]
            dq25 = cr["Q25_SNR15"]["metrics"]["snr_blind"] - m0_c["Q25_SNR15"]["metrics"]["snr_blind"]
            if d15 < -0.10:
                sc += 2.0 * (d15 + 0.10)
            if dq25 < -0.10:
                sc += 2.0 * (dq25 + 0.10)
            if sc > best_step_score:
                best_step_score = sc
                best_step_name = vname
        assert best_step_name is not None
        best_base_spec = dict(bb_records[best_step_name]["spec"])

        # Step 2: Test stage placement variants + post control at best_step_name
        for pname, place_val in (
            (f"{best_step_name}__after_hqs", "after_hqs"),
            (f"{best_step_name}__2sub", "after_lat_2sub"),
            (f"{best_step_name}__post", "post"),
        ):
            pspec = dict(best_base_spec)
            pspec["stage_placement"] = place_val
            tag = f"0b_{xk[:2]}_{lm}_{pname}"
            cond_res = {}
            for cname, q, snr in STAGE0_3CONDS:
                b = _get_bundle_cached(bundle_cache, q, snr, seed, dev, cfg)
                rec = run_or_load_arm(tag, pspec, b, cfg, dev)
                cond_res[cname] = rec
                flag = "CACHE" if rec.get("reused_cache") else f"{rec['diag']['train_s']:.1f}s"
                m = rec["metrics"]
                print(
                    f"[0b-place] {tag:30s} | {cname:9s} ({flag:>6s}) | blind={m['snr_blind']:6.3f} "
                    f"fault={m['snr_fault']:6.3f} ep50={rec['metrics_ep50']['snr_blind']:6.3f} "
                    f"updR={_mean_upd_pct(rec):4.2f}%",
                    flush=True,
                )
            bb_records[pname] = {"tag": tag, "spec": pspec, "conds": cond_res}

        # Summarize all variants on this backbone
        for vname, rec_pack in bb_records.items():
            cr = rec_pack["conds"]
            b3 = [cr[c]["metrics"]["snr_blind"] for c, _, _ in STAGE0_3CONDS]
            f3 = [cr[c]["metrics"]["snr_fault"] for c, _, _ in STAGE0_3CONDS]
            b3_m0 = [m0_c[c]["metrics"]["snr_blind"] for c, _, _ in STAGE0_3CONDS]
            ep50_5 = cr["Q50_SNR5"]["metrics_ep50"]["snr_blind"]
            ep85_5 = cr["Q50_SNR5"]["metrics_ep85"]["snr_blind"]
            summary_row = {
                "x_key": xk,
                "lam_lat_mode": lm,
                "variant": vname,
                "spec": rec_pack["spec"],
                "blind_3c": [round(v, 4) for v in b3],
                "fault_3c": [round(v, 4) for v in f3],
                "delta_vs_M0_3c": [round(a - b, 4) for a, b in zip(b3, b3_m0)],
                "mean_blind": round(float(np.mean(b3)), 4),
                "weighted_score": round(float(0.50 * b3[0] + 0.25 * b3[1] + 0.25 * b3[2]), 4),
                "ep50_5dB_blind": round(float(ep50_5), 4),
                "ep85_5dB_blind": round(float(ep85_5), 4),
                "mean_updR_pct": round(float(np.mean([_mean_upd_pct(cr[c]) for c, _, _ in STAGE0_3CONDS])), 3),
                "max_tfDiff": round(float(max(cr[c]["diag"]["tiled_vs_full_rel_diff"] for c, _, _ in STAGE0_3CONDS)), 5),
                "n_params": int(cr["Q50_SNR5"]["diag"]["n_params"]),
                "stage_etas_5dB": cr["Q50_SNR5"]["diag"]["stage_etas_final"],
            }
            all_variants.append(summary_row)
            if vname != "M0" and not vname.endswith("__post"):
                finalist_pool.append(summary_row)

    # Pick Finalists for Stage 0c:
    # (1) Rank-1 by weighted absolute SNR (typically X1)
    # (2) Rank-1 by causal lift over M0 (mean delta_vs_M0_3c, with non-degradation on 15dB/Q25)
    # (3) Best CNN-free X0 pure-C recipe (if not already selected)
    finalist_pool.sort(key=lambda r: r["weighted_score"], reverse=True)
    chosen: List[Dict[str, object]] = [finalist_pool[0]]
    chosen_ids = {_spec_id(finalist_pool[0]["spec"])}

    causal_ranked = sorted(
        finalist_pool,
        key=lambda r: (float(np.mean(r["delta_vs_M0_3c"])) + 0.5 * float(r["delta_vs_M0_3c"][0])),
        reverse=True,
    )
    for cand in causal_ranked:
        cid = _spec_id(cand["spec"])
        if cid not in chosen_ids:
            chosen.append(cand)
            chosen_ids.add(cid)
            break

    x0_cands = [r for r in finalist_pool if r["x_key"] == "X0_None_1D"]
    if x0_cands:
        x0_best = max(x0_cands, key=lambda r: (r["weighted_score"] + 0.5 * float(np.mean(r["delta_vs_M0_3c"]))))
        if _spec_id(x0_best["spec"]) not in chosen_ids:
            chosen.append(x0_best)
            chosen_ids.add(_spec_id(x0_best["spec"]))

    out = {"seed": seed, "variants": all_variants, "top2_finalists": chosen}
    save_json_atomic(ROOT / "results" / "stage0b_summary.json", out)
    print(f"[0b] Finalists for Stage 0c: {[(t['x_key'], t['lam_lat_mode'], t['variant']) for t in chosen]}", flush=True)
    return out


def _make_post_spec(spec: Dict[str, object]) -> Dict[str, object]:
    ps = dict(spec)
    pl = str(spec.get("stage_placement", "after_lat"))
    ps["stage_placement"] = "post_2sub" if pl == "after_lat_2sub" else "post"
    return ps


def _make_m0_spec(spec: Dict[str, object]) -> Dict[str, object]:
    return {"x_key": str(spec["x_key"]), "lam_lat_mode": str(spec["lam_lat_mode"]), "c_mode": "off"}


def run_phase_0c(s0b: Dict[str, object], bundle_cache: Dict, cfg: Dict[str, object], dev) -> Dict[str, object]:
    """Phase 0c: Top-2 finalists + Round 5 original M3_orig verified across 4 dev conds x 3 dev seeds (M0 vs C vs post)."""
    print("\n================ STAGE 0c: Finalist 3-Seed Verification (4 conds x 3 dev seeds) ================", flush=True)
    top2 = s0b["top2_finalists"]
    m3_orig_spec = {
        "x_key": "X1_CNN_NoLN",
        "lam_lat_mode": "floor",
        "c_mode": "fixed",
        "stage_eta_max": 0.01,
        "stage_rms_ratio_cap": 0.02,
        "stage_placement": "after_lat",
    }
    candidates = [
        {"name": f"Cand{i+1}", "label": f"{t['x_key'][:2]}_{t['lam_lat_mode']}_{t['variant']}", "spec": t["spec"]}
        for i, t in enumerate(top2)
    ] + [{"name": "M3_orig_R5", "label": "X1_floor_C_fix_01", "spec": m3_orig_spec}]

    # Deduplicate if one of top2 already equals M3_orig_R5
    seen_ids = set()
    uniq_cands = []
    for c in candidates:
        cid = _spec_id(c["spec"])
        if cid not in seen_ids:
            seen_ids.add(cid)
            uniq_cands.append(c)

    cand_summaries = []
    for cand in uniq_cands:
        cname_id = cand["name"]
        spec_c = cand["spec"]
        spec_m0 = _make_m0_spec(spec_c)
        spec_post = _make_post_spec(spec_c)

        per_cond = {}
        for cond_name, q, snr in STAGE0_4CONDS:
            seed_rows = []
            for seed in DEV_SEEDS:
                b = _get_bundle_cached(bundle_cache, q, snr, seed, dev, cfg)
                r_m0 = run_or_load_arm(f"0c_{cname_id}_M0", spec_m0, b, cfg, dev)
                r_c = run_or_load_arm(f"0c_{cname_id}_C", spec_c, b, cfg, dev)
                r_p = run_or_load_arm(f"0c_{cname_id}_POST", spec_post, b, cfg, dev)
                seed_rows.append({"seed": seed, "M0": r_m0, "C": r_c, "POST": r_p})
                print(
                    f"[0c] {cname_id:10s} ({cand['label']}) | {cond_name:9s} S{seed} | "
                    f"blind M0={r_m0['metrics']['snr_blind']:6.3f} C={r_c['metrics']['snr_blind']:6.3f} POST={r_p['metrics']['snr_blind']:6.3f} | "
                    f"ep50 Δ(C-M0)={r_c['metrics_ep50']['snr_blind']-r_m0['metrics_ep50']['snr_blind']:+6.3f} "
                    f"Δ(C-P)={r_c['metrics_ep50']['snr_blind']-r_p['metrics_ep50']['snr_blind']:+6.3f} | "
                    f"updR={_mean_upd_pct(r_c):4.2f}%",
                    flush=True,
                )

            def _agg(role: str, key: str, block: str = "metrics") -> Tuple[float, float]:
                vals = [sr[role][block][key] for sr in seed_rows]
                return float(np.mean(vals)), float(np.std(vals, ddof=0))

            d_cm0_b = [sr["C"]["metrics"]["snr_blind"] - sr["M0"]["metrics"]["snr_blind"] for sr in seed_rows]
            d_cp_b = [sr["C"]["metrics"]["snr_blind"] - sr["POST"]["metrics"]["snr_blind"] for sr in seed_rows]
            d_cm0_f = [sr["C"]["metrics"]["snr_fault"] - sr["M0"]["metrics"]["snr_fault"] for sr in seed_rows]
            d_cp_f = [sr["C"]["metrics"]["snr_fault"] - sr["POST"]["metrics"]["snr_fault"] for sr in seed_rows]
            d_cm0_ep50 = [sr["C"]["metrics_ep50"]["snr_blind"] - sr["M0"]["metrics_ep50"]["snr_blind"] for sr in seed_rows]
            d_cp_ep50 = [sr["C"]["metrics_ep50"]["snr_blind"] - sr["POST"]["metrics_ep50"]["snr_blind"] for sr in seed_rows]
            d_cm0_ep85 = [sr["C"]["metrics_ep85"]["snr_blind"] - sr["M0"]["metrics_ep85"]["snr_blind"] for sr in seed_rows]
            d_cp_ep85 = [sr["C"]["metrics_ep85"]["snr_blind"] - sr["POST"]["metrics_ep85"]["snr_blind"] for sr in seed_rows]

            per_cond[cond_name] = {
                "M0_blind": _agg("M0", "snr_blind"),
                "C_blind": _agg("C", "snr_blind"),
                "POST_blind": _agg("POST", "snr_blind"),
                "M0_fault": _agg("M0", "snr_fault"),
                "C_fault": _agg("C", "snr_fault"),
                "POST_fault": _agg("POST", "snr_fault"),
                "M0_gentle": _agg("M0", "snr_gentle"),
                "C_gentle": _agg("C", "snr_gentle"),
                "POST_gentle": _agg("POST", "snr_gentle"),
                "M0_lag95": _agg("M0", "abs_lag_ms_p95")[0],
                "C_lag95": _agg("C", "abs_lag_ms_p95")[0],
                "POST_lag95": _agg("POST", "abs_lag_ms_p95")[0],
                "C_L0": _agg("C", "mean_l0_blind")[0],
                "M0_L0": _agg("M0", "mean_l0_blind")[0],
                "C_oob": _agg("C", "deep_oob_ratio")[0],
                "C_hiErr": float(np.mean([sr["C"]["metrics"]["multiband_errors"]["high_rel_err"] for sr in seed_rows])),
                "M0_hiErr": float(np.mean([sr["M0"]["metrics"]["multiband_errors"]["high_rel_err"] for sr in seed_rows])),
                "C_hiRMS": float(np.mean([sr["C"]["metrics"]["multiband_errors"]["high_rms_ratio"] for sr in seed_rows])),
                "d_C_minus_M0_blind": float(np.mean(d_cm0_b)),
                "d_C_minus_POST_blind": float(np.mean(d_cp_b)),
                "d_C_minus_M0_fault": float(np.mean(d_cm0_f)),
                "d_C_minus_POST_fault": float(np.mean(d_cp_f)),
                "win_C_gt_M0_blind": f"{sum(x > 0 for x in d_cm0_b)}/3",
                "win_C_gt_POST_blind": f"{sum(x > 0 for x in d_cp_b)}/3",
                "d_C_minus_M0_ep50": float(np.mean(d_cm0_ep50)),
                "d_C_minus_POST_ep50": float(np.mean(d_cp_ep50)),
                "d_C_minus_M0_ep85": float(np.mean(d_cm0_ep85)),
                "d_C_minus_POST_ep85": float(np.mean(d_cp_ep85)),
                "mean_updR_pct": float(np.mean([_mean_upd_pct(sr["C"]) for sr in seed_rows])),
                "max_tfDiff": float(max(sr["C"]["diag"]["tiled_vs_full_rel_diff"] for sr in seed_rows)),
                "mean_train_s_C": float(np.mean([sr["C"]["diag"]["train_s"] for sr in seed_rows])),
                "mean_train_s_M0": float(np.mean([sr["M0"]["diag"]["train_s"] for sr in seed_rows])),
                "n_params_C": int(seed_rows[0]["C"]["diag"]["n_params"]),
                "n_params_M0": int(seed_rows[0]["M0"]["diag"]["n_params"]),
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
        cand_summaries.append({"name": cname_id, "label": cand["label"], "spec": spec_c, "per_cond": per_cond})

    out = {"seeds": list(DEV_SEEDS), "candidates": cand_summaries}
    save_json_atomic(ROOT / "results" / "stage0c_summary.json", out)
    return out


def make_stage0_figure(s0a: Dict[str, object], s0b: Dict[str, object], s0c: Dict[str, object]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Stage 0a Backbone x lam_lat blind SNR (3-cond mean) M0 vs C03
    ax = axes[0]
    ps = s0a["pair_scores"]
    labels = [f"{p['x_key'][:2]}\n{p['lam_lat_mode']}" for p in ps]
    x = np.arange(len(labels))
    m0_vals = [float(np.mean(p["blind_M0_3c"])) for p in ps]
    c_vals = [float(np.mean(p["blind_C_3c"])) for p in ps]
    ax.bar(x - 0.19, m0_vals, width=0.38, label="M0 (No C)", color="#64748b")
    ax.bar(x + 0.19, c_vals, width=0.38, label="C_fix_03 (eta=0.03)", color="#0ea5e9")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("3-Cond Mean Blind SNR (dB)")
    ax.set_title("(a) Stage 0a: Backbone x lam_lat (m_left)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Stage 0b Delta vs M0 across step-size & placement variants (Q50 5dB)
    ax = axes[1]
    vars_b = [v for v in s0b["variants"] if v["variant"] != "M0"]
    vlabels = [f"{v['x_key'][:2]}:{v['variant']}" for v in vars_b]
    d5 = [v["delta_vs_M0_3c"][0] for v in vars_b]
    y = np.arange(len(vlabels))
    colors = ["#ef4444" if d < 0 else ("#f59e0b" if "__post" in lb else "#10b981") for d, lb in zip(d5, vlabels)]
    ax.barh(y, d5, color=colors)
    ax.axvline(0.0, color="#111827", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(vlabels, fontsize=7.0)
    ax.set_xlabel("Δ Blind SNR vs M0 at Q50/5dB (dB)")
    ax.set_title("(b) Stage 0b: Step Rules & Placement")
    ax.grid(axis="x", alpha=0.3)

    # Panel C: Stage 0c Finalist 3-seed paired lift (C - M0) and (C - POST) at low SNR (5dB & 0dB)
    ax = axes[2]
    cands = s0c["candidates"]
    cx = np.arange(len(cands))
    w = 0.18
    d5_m0 = [c["per_cond"]["Q50_SNR5"]["d_C_minus_M0_blind"] for c in cands]
    d5_p = [c["per_cond"]["Q50_SNR5"]["d_C_minus_POST_blind"] for c in cands]
    d0_m0 = [c["per_cond"]["Q50_SNR0"]["d_C_minus_M0_blind"] for c in cands]
    d0_p = [c["per_cond"]["Q50_SNR0"]["d_C_minus_POST_blind"] for c in cands]
    ax.bar(cx - 1.5 * w, d5_m0, width=w, label="5dB: C - M0", color="#2563eb")
    ax.bar(cx - 0.5 * w, d5_p, width=w, label="5dB: C - POST", color="#60a5fa")
    ax.bar(cx + 0.5 * w, d0_m0, width=w, label="0dB: C - M0", color="#059669")
    ax.bar(cx + 1.5 * w, d0_p, width=w, label="0dB: C - POST", color="#6ee7b7")
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_xticks(cx)
    ax.set_xticklabels([f"{c['name']}\n({c['label']})" for c in cands], fontsize=7.5)
    ax.set_ylabel("3-Seed Mean Paired Δ Blind SNR (dB)")
    ax.set_title("(c) Stage 0c: 3-Seed Causal Lift (m_left)")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_p = FIG_DIR / "fig0_stage0_dev_selection.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    return out_p


def write_stage0_report(s0a: Dict[str, object], s0b: Dict[str, object], s0c: Dict[str, object]) -> Path:
    lines: List[str] = []
    lines.append("# Stage 0 独立左区（`m_left`）受控探索与 `M3*` 选型全量报告（Checkpoint 1 审批稿）\n")
    lines.append(
        "> **零泄漏声明**：本报告全部结果严格仅在 Marmousi-II 左半幅 `m_left (x=0..679)` 与开发种子 `49001..49003` 上生成，"
        "未触碰任何测试数据（`m680`、`F3`、Volve 10 井、`C1–C4`、测试种子 `51001..51008`）。本阶段用于**选定最终 `M3*` 配方**，不作为测试结论。\n"
    )
    lines.append("![Stage 0 Exploration Summary](figures/fig0_stage0_dev_selection.png)\n")

    # Section 1: Stage 0a
    lines.append("## 1. Stage 0a：骨架 × `lam_lat` 口径 × 因素 `C` 全量正交表（`seed=49001`, 全部 18 组零省略）\n")
    lines.append(
        "| 骨架 | `lam_lat` | `Q50/5dB` M0 → C (`Δ`) | `Q50/15dB` M0 → C (`Δ`) | `Q25/15dB` M0 → C (`Δ`) | 3 格均盲道 `C` | 3 格均 `Δ(C−M0)` | `ep50` 5dB `Δ(C−M0)` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    neg_0a = []
    for p in s0a["pair_scores"]:
        m0s, cs = p["blind_M0_3c"], p["blind_C_3c"]
        d0, d1, d2 = cs[0] - m0s[0], cs[1] - m0s[1], cs[2] - m0s[2]
        if p["mean_delta_blind"] < 0 or d2 < -0.10:
            neg_0a.append(f"{p['x_key'][:2]}/{p['lam_lat_mode']} (3格均Δ={p['mean_delta_blind']:+.3f}, Q25Δ={d2:+.3f})")
        lines.append(
            f"| `{p['x_key']}` | `{p['lam_lat_mode']}` | {m0s[0]:.3f} → {cs[0]:.3f} (`{d0:+.3f}`) | "
            f"{m0s[1]:.3f} → {cs[1]:.3f} (`{d1:+.3f}`) | {m0s[2]:.3f} → {cs[2]:.3f} (`{d2:+.3f}`) | "
            f"**{p['mean_blind_C']:.3f}** | `{p['mean_delta_blind']:+.3f}` | `{p['ep50_delta_5dB_blind']:+.3f}` |"
        )
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 1）**：0a 入围 0b 骨架为 `{[(s['x_key'], s['lam_lat_mode']) for s in s0a['selected_for_0b']]}`；"
        f"退化或负增益组：{('; '.join(neg_0a) if neg_0a else '无均值退化组')}。\n"
    )

    # Section 2: Stage 0b
    lines.append("## 2. Stage 0b：步长规则与级内放置全量扫描表（`seed=49001`, 零省略）\n")
    lines.append(
        "| 骨架 / `lam_lat` | 变体 | 参数量 | `Q50/5dB` (`ΔM0`) | `Q50/15dB` (`ΔM0`) | `Q25/15dB` (`ΔM0`) | 加权分 | `ep50/ep85` 5dB | 均 `updR` | `tfDiff` | 末轮 `eta_k` (5dB) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    worse_0b = []
    for v in s0b["variants"]:
        b3, d3 = v["blind_3c"], v["delta_vs_M0_3c"]
        if v["variant"] != "M0" and any(x < -0.05 for x in d3):
            worse_0b.append(f"{v['x_key'][:2]}/{v['variant']} ({d3[0]:+.3f}/{d3[1]:+.3f}/{d3[2]:+.3f})")
        lines.append(
            f"| `{v['x_key'][:2]}/{v['lam_lat_mode']}` | `{v['variant']}` | {v['n_params']} | "
            f"{b3[0]:.3f} (`{d3[0]:+.3f}`) | {b3[1]:.3f} (`{d3[1]:+.3f}`) | {b3[2]:.3f} (`{d3[2]:+.3f}`) | "
            f"**{v['weighted_score']:.3f}** | {v['ep50_5dB_blind']:.3f} / {v['ep85_5dB_blind']:.3f} | "
            f"{v['mean_updR_pct']:.2f}% | {v['max_tfDiff']:.4f} | `{v['stage_etas_5dB']}` |"
        )
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 2）**：0b 相对 `M0` 任一格退化超 `-0.05 dB` 的变体："
        f"{('; '.join(worse_0b) if worse_0b else '无')}。\n"
    )

    # Section 3: Stage 0c
    lines.append("## 3. Stage 0c：决赛候选 + 第五轮原版 `M3_orig_R5` 三种子复核（`49001..49003`, 4 工况全量配对 `M0 / C / POST`）\n")
    lines.append(
        "| 候选 (`配置`) | 工况 | `M0` 盲道 | **`C` 盲道** | `POST` 盲道 | `Δ(C−M0)` 盲/复 (胜率) | `Δ(C−POST)` 盲/复 (胜率) | `ep50` `ΔM0 / ΔP` | `ep85` `ΔM0 / ΔP` | `lag95` M0/C/P | `updR` / `tfDiff` | 耗时 C/M0 |"
    )
    lines.append("|---|---|---:|---:|---:|---|---|---|---|---|---|---|")
    worse_0c = []
    for c in s0c["candidates"]:
        for cname, _, _ in STAGE0_4CONDS:
            pc = c["per_cond"][cname]
            if pc["d_C_minus_M0_blind"] < 0 or pc["d_C_minus_POST_blind"] < 0:
                worse_0c.append(
                    f"{c['name']}@{cname}(ΔM0={pc['d_C_minus_M0_blind']:+.3f}, ΔP={pc['d_C_minus_POST_blind']:+.3f})"
                )
            lines.append(
                f"| **{c['name']}** (`{c['label']}`) | `{cname}` | "
                f"{pc['M0_blind'][0]:.3f}±{pc['M0_blind'][1]:.3f} | "
                f"**{pc['C_blind'][0]:.3f}±{pc['C_blind'][1]:.3f}** | "
                f"{pc['POST_blind'][0]:.3f}±{pc['POST_blind'][1]:.3f} | "
                f"`{pc['d_C_minus_M0_blind']:+.3f}` / `{pc['d_C_minus_M0_fault']:+.3f}` ({pc['win_C_gt_M0_blind']}) | "
                f"`{pc['d_C_minus_POST_blind']:+.3f}` / `{pc['d_C_minus_POST_fault']:+.3f}` ({pc['win_C_gt_POST_blind']}) | "
                f"`{pc['d_C_minus_M0_ep50']:+.3f}` / `{pc['d_C_minus_POST_ep50']:+.3f}` | "
                f"`{pc['d_C_minus_M0_ep85']:+.3f}` / `{pc['d_C_minus_POST_ep85']:+.3f}` | "
                f"{pc['M0_lag95']:.1f}/{pc['C_lag95']:.1f}/{pc['POST_lag95']:.1f} | "
                f"{pc['mean_updR_pct']:.2f}% / {pc['max_tfDiff']:.4f} | "
                f"{pc['mean_train_s_C']:.0f}s/{pc['mean_train_s_M0']:.0f}s |"
            )
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 3）**：在左区 3 种子上 `M0` 或 `POST` 反超 `C` 的全部条目："
        f"{('; '.join(worse_0c) if worse_0c else '无')}。\n"
    )

    lines.append("## 4. Checkpoint 1 决策清单（请审阅后拍板冻结唯一 `M3*`）\n")
    lines.append("请在上述 3 组候选（或基于上表的任意精确配置）中拍板最终冻结进入 Stage 1 的唯一 `M3*` 配方，并确认是否调整 `G1-1 ~ G1-5` 任何门槛数值；拍板后将立刻写入 `PRE_RUN_HASHES.json` 并启动 Stage 1。")

    out_p = ROOT / "RESULTS_STAGE0_ZH.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("0a", "0b", "0c", "report", "all"), default="all")
    args = parser.parse_args()

    cfg = load_config()
    dev = get_device()
    print(f"[Stage 0] Device={dev} | Firewall: m_left(0..679) ONLY, DEV_SEEDS={DEV_SEEDS}", flush=True)
    t_start = time.perf_counter()
    bundle_cache: Dict = {}

    s0a_p = ROOT / "results" / "stage0a_summary.json"
    s0b_p = ROOT / "results" / "stage0b_summary.json"
    s0c_p = ROOT / "results" / "stage0c_summary.json"

    if args.phase in ("0a", "all"):
        s0a = run_phase_0a(bundle_cache, cfg, dev)
    else:
        s0a = json.loads(s0a_p.read_text(encoding="utf-8"))

    if args.phase in ("0b", "all"):
        s0b = run_phase_0b(s0a, bundle_cache, cfg, dev)
    elif s0b_p.exists():
        s0b = json.loads(s0b_p.read_text(encoding="utf-8"))
    else:
        s0b = {}

    if args.phase in ("0c", "all"):
        s0c = run_phase_0c(s0b, bundle_cache, cfg, dev)
    elif s0c_p.exists():
        s0c = json.loads(s0c_p.read_text(encoding="utf-8"))
    else:
        s0c = {}

    if args.phase in ("report", "all") and s0a and s0b and s0c:
        fig_p = make_stage0_figure(s0a, s0b, s0c)
        rep_p = write_stage0_report(s0a, s0b, s0c)
        print(f"[Stage 0] Report written -> {rep_p}", flush=True)
        print(f"[Stage 0] Figure written -> {fig_p}", flush=True)

    print(f"[Stage 0] DONE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
