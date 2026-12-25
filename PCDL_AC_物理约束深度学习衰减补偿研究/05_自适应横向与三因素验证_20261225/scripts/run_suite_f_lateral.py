"""Round 5 Main Entry Point: Execute preregistered runs from runs.csv (Batches F0-F4).

Features:
- Config-hash + input-hash verified crash-resumable checkpointing (never skips by filename alone).
- Computes deterministic classical baselines (Uncomp, ACI_2D_Dip_Tw_Unsup) once per unique input.
- Saves atomic per-run JSON (`results/runs/<run_id>.json`) + float32 predictions (`results/preds/<run_id>.npz`).
- Evaluates both best-epoch and fixed epoch-50 predictions, plus multiband errors for direct G0 compatibility.
- Supports `--run-parity` to verify end-to-end `v4_weighted(g==1)` vs `v4` (`B1`) parity in the same GPU env.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_2d_dip_tw_unsupervised
from datasets import (
    VOLVE_10_WELLS,
    load_round5_config,
    load_volve_10well_curtains,
    make_marmousi2_benchmark,
    make_step_fault_benchmark,
)
from metrics import (
    compute_multiband_errors,
    evaluate_2d_synthetic,
    evaluate_step_fault,
    evaluate_volve_field,
)
from models import precompute_hqs_context
from physics_ops import (
    build_edge_factors,
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device, train_combo_model

RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
PREDS_DIR = RESULTS_DIR / "preds"
BASELINES_DIR = RESULTS_DIR / "baselines"
for _d in (RESULTS_DIR, RUNS_DIR, PREDS_DIR, BASELINES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def save_json_atomic(path: Path, payload: Dict[str, object]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def canonical_config_hash(payload: Dict[str, object]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_runs_csv(csv_path: Optional[Path] = None) -> List[Dict[str, str]]:
    p = csv_path or (ROOT / "runs.csv")
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_input_bundle(
    section: str,
    q_str: str,
    snr_str: str,
    throw_str: str,
    seed: int,
    cfg: Dict[str, object],
    volve_cache: Optional[Dict[str, Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Build strictly unsupervised input data, operators, dip/coherency, and edge factors."""
    ef_cfg = cfg["edge_factors"]  # type: ignore[index]
    syn_cfg = cfg["synthetic_band"]  # type: ignore[index]

    if section in ("m330", "m680"):
        x_start = 330 if section == "m330" else 680
        nx_target = 700 if section == "m330" else 680
        q_val = float(q_str)
        snr_db = float(snr_str)
        data = make_marmousi2_benchmark(
            q_const=q_val, snr_db=snr_db, seed=seed, x_start=x_start, nx_target=nx_target
        )
        dt, nt = float(data["dt"]), int(data["nt"])
        D_obs = np.asarray(data["D_obs"], dtype=np.float64)
        D_sta = np.asarray(data["D_sta"], dtype=np.float64)
        L_Q = np.asarray(data["L_Q"], dtype=np.float64)
        Tw = build_time_weight(nt=nt, dt=dt, q_eff=q_val, f_dom=30.0, max_gain=4.0)
        slope, coh = estimate_structure_tensor_dip(D_obs)
        band = estimate_coherence_band(
            D_obs, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=float(syn_cfg["min_fmax_hz"])
        )
        f_max_hz = float(min(band["f_max_hz"], float(syn_cfg["fmax_cap_hz"])))
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        ef = build_edge_factors(
            Y=Y_norm,
            p=slope,
            c=coh,
            dt=dt,
            bandpass_order=int(ef_cfg["bandpass_order"]),
            bandpass_lo_hz=float(ef_cfg["bandpass_lo_hz"]),
            bandpass_hi_cap_hz=float(ef_cfg["bandpass_hi_cap_hz"]),
            bandpass_nyq_frac=float(ef_cfg["bandpass_nyq_frac"]),
            win_half_ms=float(ef_cfg["win_half_ms"]),
            rms_fallback_frac=float(ef_cfg["rms_fallback_frac"]),
            std_fallback_frac=float(ef_cfg["std_fallback_frac"]),
            s_scale=float(ef_cfg["s_scale"]),
            p_scale=float(ef_cfg["p_scale"]),
        )
        input_key = f"{section}_Q{int(q_val)}_SNR{int(snr_db)}_S{seed}"
        return {
            "kind": "marmousi",
            "input_key": input_key,
            "input_sha256": array_sha256(D_obs),
            "dt": dt,
            "nt": nt,
            "nx": int(D_obs.shape[1]),
            "D_obs": D_obs,
            "D_sta": D_sta,
            "L_Q": L_Q,
            "T_weight": Tw,
            "slope": slope,
            "coherency": coh,
            "f_max_hz": f_max_hz,
            "sigma_est": float(estimate_noise_sigma(Y_norm)),
            "edge_factors": ef,
            "blind_mask": np.asarray(data["blind_mask"], dtype=bool),
            "fault_mask": np.asarray(data["fault_mask"], dtype=bool),
            "gentle_mask": np.asarray(data["gentle_mask"], dtype=bool),
        }

    if section == "step":
        sf_cfg = cfg["step_fault"]  # type: ignore[index]
        q_val = float(q_str)
        snr_db = float(snr_str)
        throw_ms = float(throw_str)
        data = make_step_fault_benchmark(
            throw_ms=throw_ms,
            snr_db=snr_db,
            q_const=q_val,
            seed=seed,
            nx=int(sf_cfg["nx"]),
            nt=int(sf_cfg["nt"]),
            dt=float(sf_cfg["dt"]),
            f0=float(sf_cfg["f0_hz"]),
            fault_left_idx=int(sf_cfg["fault_left_idx"]),
            dip_ms_per_trace=float(sf_cfg["dip_ms_per_trace"]),
            events_ms_amp=[tuple(e) for e in sf_cfg["events_ms_amp"]],  # type: ignore[index]
        )
        dt, nt = float(data["dt"]), int(data["nt"])
        D_obs = np.asarray(data["D_obs"], dtype=np.float64)
        D_sta = np.asarray(data["D_sta"], dtype=np.float64)
        L_Q = np.asarray(data["L_Q"], dtype=np.float64)
        Tw = build_time_weight(nt=nt, dt=dt, q_eff=q_val, f_dom=30.0, max_gain=4.0)
        slope, coh = estimate_structure_tensor_dip(D_obs)
        band = estimate_coherence_band(
            D_obs, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=float(syn_cfg["min_fmax_hz"])
        )
        f_max_hz = float(min(band["f_max_hz"], float(syn_cfg["fmax_cap_hz"])))
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        ef = build_edge_factors(
            Y=Y_norm,
            p=slope,
            c=coh,
            dt=dt,
            bandpass_order=int(ef_cfg["bandpass_order"]),
            bandpass_lo_hz=float(ef_cfg["bandpass_lo_hz"]),
            bandpass_hi_cap_hz=float(ef_cfg["bandpass_hi_cap_hz"]),
            bandpass_nyq_frac=float(ef_cfg["bandpass_nyq_frac"]),
            win_half_ms=float(ef_cfg["win_half_ms"]),
            rms_fallback_frac=float(ef_cfg["rms_fallback_frac"]),
            std_fallback_frac=float(ef_cfg["std_fallback_frac"]),
            s_scale=float(ef_cfg["s_scale"]),
            p_scale=float(ef_cfg["p_scale"]),
        )
        input_key = f"step_Q{int(q_val)}_SNR{int(snr_db)}_H{int(throw_ms)}_S{seed}"
        return {
            "kind": "step",
            "input_key": input_key,
            "input_sha256": array_sha256(D_obs),
            "dt": dt,
            "nt": nt,
            "nx": int(D_obs.shape[1]),
            "throw_ms": throw_ms,
            "fault_left_idx": int(data["fault_left_idx"]),
            "dip_ms_per_trace": float(data["dip_ms_per_trace"]),
            "events_ms_amp": data["events_ms_amp"],
            "D_obs": D_obs,
            "D_sta": D_sta,
            "L_Q": L_Q,
            "T_weight": Tw,
            "slope": slope,
            "coherency": coh,
            "f_max_hz": f_max_hz,
            "sigma_est": float(estimate_noise_sigma(Y_norm)),
            "edge_factors": ef,
            "blind_mask": np.asarray(data["blind_mask"], dtype=bool),
            "fault_mask": np.asarray(data["fault_mask"], dtype=bool),
            "gentle_mask": np.asarray(data["gentle_mask"], dtype=bool),
        }

    # Volve field well
    assert section in VOLVE_10_WELLS, f"Unknown section/well: {section}"
    vc = cfg["volve_band"]  # type: ignore[index]
    if volve_cache is None or section not in volve_cache:
        loaded = load_volve_10well_curtains(wells=(section,), f_max_cap_hz=float(vc["fmax_cap_hz"]), config=cfg)
        c = loaded[section]
    else:
        c = volve_cache[section]

    D_obs = np.asarray(c["D_obs"], dtype=np.float64)
    L_Q = np.asarray(c["L_Q"], dtype=np.float64)
    dt, nt = float(c["dt"]), int(c["nt"])
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(c["q_harm_mean"]), f_dom=float(c["f_ref_dom"]), max_gain=4.0)
    sg = tuple(float(v) for v in vc["sigma_grad"])  # type: ignore[index]
    ss = tuple(float(v) for v in vc["sigma_smooth"])  # type: ignore[index]
    slope, coh = estimate_structure_tensor_dip(D_obs, sigma_grad=sg, sigma_smooth=ss)
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    ef = build_edge_factors(
        Y=Y_norm,
        p=slope,
        c=coh,
        dt=dt,
        bandpass_order=int(ef_cfg["bandpass_order"]),
        bandpass_lo_hz=float(ef_cfg["bandpass_lo_hz"]),
        bandpass_hi_cap_hz=float(ef_cfg["bandpass_hi_cap_hz"]),
        bandpass_nyq_frac=float(ef_cfg["bandpass_nyq_frac"]),
        win_half_ms=float(ef_cfg["win_half_ms"]),
        rms_fallback_frac=float(ef_cfg["rms_fallback_frac"]),
        std_fallback_frac=float(ef_cfg["std_fallback_frac"]),
        s_scale=float(ef_cfg["s_scale"]),
        p_scale=float(ef_cfg["p_scale"]),
    )
    return {
        "kind": "volve",
        "input_key": f"volve_{section}",
        "input_sha256": array_sha256(D_obs),
        "dt": dt,
        "nt": nt,
        "nx": int(D_obs.shape[1]),
        "D_obs": D_obs,
        "L_Q": L_Q,
        "T_weight": Tw,
        "slope": slope,
        "coherency": coh,
        "f_max_hz": float(c["f_max_hz"]),
        "f_ref_dom": float(c["f_ref_dom"]),
        "curtain_vs_tie_corr": float(c["curtain_vs_tie_corr"]),
        "sigma_est": float(estimate_noise_sigma(Y_norm)),
        "edge_factors": ef,
        "tw": np.asarray(c["tw"], dtype=np.float64),
        "well_trace_idx": np.asarray(c["well_trace_idx"], dtype=np.int64),
        "ref": np.asarray(c["ref"], dtype=np.float64),
        "ref_mask": np.asarray(c["ref_mask"], dtype=bool),
    }


def evaluate_prediction_for_bundle(
    pred: np.ndarray,
    bundle: Dict[str, object],
    cfg: Dict[str, object],
) -> Dict[str, object]:
    kind = str(bundle["kind"])
    if kind == "marmousi":
        ev = evaluate_2d_synthetic(
            pred=pred,
            truth=np.asarray(bundle["D_sta"]),
            obs=np.asarray(bundle["D_obs"]),
            dt=float(bundle["dt"]),
            blind_mask=np.asarray(bundle["blind_mask"]),
            fault_mask=np.asarray(bundle["fault_mask"]),
            gentle_mask=np.asarray(bundle["gentle_mask"]),
            require_nonempty_submasks=True,
        )
        mb_cfg = cfg["multiband"]  # type: ignore[index]
        mb = compute_multiband_errors(
            pred=pred,
            truth=np.asarray(bundle["D_sta"]),
            dt=float(bundle["dt"]),
            f_max_hz=float(bundle["f_max_hz"]),
            blind_mask=np.asarray(bundle["blind_mask"]),
            pad_ms=float(mb_cfg["pad_ms"]),
        )
        return {**ev, "multiband_errors": mb}

    if kind == "step":
        sf_cfg = cfg["step_fault"]  # type: ignore[index]
        ev = evaluate_step_fault(
            pred=pred,
            truth=np.asarray(bundle["D_sta"]),
            obs=np.asarray(bundle["D_obs"]),
            dt=float(bundle["dt"]),
            throw_ms=float(bundle["throw_ms"]),
            fault_left_idx=int(bundle["fault_left_idx"]),
            dip_ms_per_trace=float(bundle["dip_ms_per_trace"]),
            events_ms_amp=bundle["events_ms_amp"],  # type: ignore[arg-type]
            eval_half_traces=int(sf_cfg["eval_half_traces"]),
            e_win_half_ms=float(sf_cfg["e_win_half_ms"]),
            pick_win_half_ms=float(sf_cfg["pick_win_half_ms"]),
        )
        mb_cfg = cfg["multiband"]  # type: ignore[index]
        mb = compute_multiband_errors(
            pred=pred,
            truth=np.asarray(bundle["D_sta"]),
            dt=float(bundle["dt"]),
            f_max_hz=float(bundle["f_max_hz"]),
            blind_mask=np.asarray(bundle["blind_mask"]),
            pad_ms=float(mb_cfg["pad_ms"]),
        )
        return {**ev, "multiband_errors": mb}

    return evaluate_volve_field(
        pred_scaled=pred,
        obs_scaled=np.asarray(bundle["D_obs"]),
        dt=float(bundle["dt"]),
        tw=np.asarray(bundle["tw"]),
        well_trace_idx=np.asarray(bundle["well_trace_idx"]),
        ref1=np.asarray(bundle["ref"]),
        ref_mask=np.asarray(bundle["ref_mask"]),
    )


def ensure_classical_baselines(bundle: Dict[str, object], cfg: Dict[str, object]) -> Dict[str, object]:
    bpath = BASELINES_DIR / f"{bundle['input_key']}.json"
    if bpath.exists():
        cached = json.loads(bpath.read_text(encoding="utf-8"))
        if cached.get("input_sha256") == bundle["input_sha256"]:
            return cached

    t0 = time.perf_counter()
    D_obs = np.asarray(bundle["D_obs"], dtype=np.float64)
    out: Dict[str, object] = {
        "input_key": bundle["input_key"],
        "input_sha256": bundle["input_sha256"],
        "kind": bundle["kind"],
        "f_max_hz": float(bundle["f_max_hz"]),
        "sigma_est": float(bundle["sigma_est"]),
        "edge_factor_summary": {
            "fallback_frac": float(bundle["edge_factors"]["fallback_frac"]),  # type: ignore[index]
            "s_quantiles": bundle["edge_factors"]["s_quantiles"],  # type: ignore[index]
            "p_quantiles": bundle["edge_factors"]["p_quantiles"],  # type: ignore[index]
            "delta_quantiles": bundle["edge_factors"]["delta_quantiles"],  # type: ignore[index]
        },
        "methods": {},
    }
    out["methods"]["Uncomp"] = evaluate_prediction_for_bundle(D_obs, bundle, cfg)  # type: ignore[index]
    if str(bundle["kind"]) in ("marmousi", "volve"):
        pred_aci2, aci_cfg = aci_2d_dip_tw_unsupervised(
            D_obs,
            np.asarray(bundle["L_Q"], dtype=np.float64),
            Tw=np.asarray(bundle["T_weight"], dtype=np.float64),
            slope=np.asarray(bundle["slope"], dtype=np.float32),
            coherency=np.asarray(bundle["coherency"], dtype=np.float32),
        )
        ev_aci2 = evaluate_prediction_for_bundle(pred_aci2, bundle, cfg)
        ev_aci2["aci_cfg"] = aci_cfg
        out["methods"]["ACI_2D_Dip_Tw_Unsup"] = ev_aci2  # type: ignore[index]
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    save_json_atomic(bpath, out)
    return out


def make_run_config_fingerprint(
    row: Dict[str, str],
    bundle: Dict[str, object],
    cfg: Dict[str, object],
    multiband: bool = False,
    stage_update: bool = False,
) -> Dict[str, object]:
    """Canonical config object hashed for crash-resume and G0 cross-batch reuse verification."""
    tr_cfg = cfg["training"]  # type: ignore[index]
    ef_cfg = cfg["edge_factors"]  # type: ignore[index]
    payload: Dict[str, object] = {
        "input_key": bundle["input_key"],
        "input_sha256": bundle["input_sha256"],
        "t_key": str(tr_cfg["t_key"]),
        "x_key": str(row["x_key"]),
        "n_stages": int(tr_cfg["n_stages"]),
        "mode": str(tr_cfg["mode"]),
        "loss": str(row["loss"]),
        "alpha": float(row["alpha"]),
        "max_epochs": int(row["max_epochs"]),
        "seed": int(row["seed"]),
        "mu_oob": float(tr_cfg["mu_oob"]),
        "lam_l1": float(tr_cfg["lam_l1"]),
        "mu_l2": float(tr_cfg["mu_l2"]),
        "lr": float(tr_cfg["lr"]),
        "sigma_floor": float(tr_cfg["sigma_floor"]),
        "post_barrier_patience": int(tr_cfg["post_barrier_patience"]),
        "deterministic_warn_only": bool(tr_cfg["deterministic_warn_only"]),
        "edge_factors_cfg": ef_cfg if str(row["loss"]) not in ("off", "v4") else None,
        "multiband": bool(multiband),
        "multiband_cfg": cfg["multiband"] if multiband else None,
        "stage_update": bool(stage_update),
        "stage_update_cfg": cfg["stage_update"] if stage_update else None,
    }
    return payload


def execute_single_run(
    row: Dict[str, str],
    bundle: Dict[str, object],
    cfg: Dict[str, object],
    hqs_ctx: Dict[str, object],
    rho_init: float,
    mu_unsup: float,
    dev,
    multiband: bool = False,
    stage_update: bool = False,
    save_dir_runs: Path = RUNS_DIR,
    save_dir_preds: Path = PREDS_DIR,
) -> Dict[str, object]:
    run_id = str(row["run_id"])
    rpath = save_dir_runs / f"{run_id}.json"
    ppath = save_dir_preds / f"{run_id}.npz"

    fp_obj = make_run_config_fingerprint(row, bundle, cfg, multiband=multiband, stage_update=stage_update)
    cfg_hash = canonical_config_hash(fp_obj)

    if rpath.exists() and ppath.exists():
        existing = json.loads(rpath.read_text(encoding="utf-8"))
        if existing.get("config_hash") == cfg_hash and existing.get("status") == "ok":
            print(f"[RESUME-VERIFIED] {run_id}: config_hash matched, skipping.", flush=True)
            return existing
        print(f"[RE-RUN] {run_id}: existing artifact hash mismatch or incomplete; recomputing.", flush=True)

    tr_cfg = cfg["training"]  # type: ignore[index]
    ef_cfg = cfg["edge_factors"]  # type: ignore[index]
    mb_cfg = cfg["multiband"]  # type: ignore[index]
    su_cfg = cfg["stage_update"]  # type: ignore[index]

    alpha = float(row["alpha"])
    loss_mode = str(row["loss"])
    sigma_est = float(bundle["sigma_est"])
    lam_lat = alpha * max(sigma_est, float(tr_cfg["sigma_floor"])) if (alpha > 0.0 and loss_mode != "off") else 0.0

    tr = train_combo_model(
        t_key=str(tr_cfg["t_key"]),
        x_key=str(row["x_key"]),
        D_obs=np.asarray(bundle["D_obs"], dtype=np.float64),
        L_Q=np.asarray(bundle["L_Q"], dtype=np.float64),
        T_weight=np.asarray(bundle["T_weight"], dtype=np.float64),
        dt=float(bundle["dt"]),
        f_max_hz=float(bundle["f_max_hz"]),
        slope=np.asarray(bundle["slope"], dtype=np.float32),
        coherency=np.asarray(bundle["coherency"], dtype=np.float32),
        mode=str(tr_cfg["mode"]),
        hqs_ctx_cached=hqs_ctx,
        rho_init_cached=rho_init,
        mu_unsup_cached=mu_unsup,
        n_stages=int(tr_cfg["n_stages"]),
        epochs=int(row["max_epochs"]),
        lr=float(tr_cfg["lr"]),
        lam_l1=float(tr_cfg["lam_l1"]),
        mu_l2=float(tr_cfg["mu_l2"]),
        lam_lat=lam_lat,
        mu_oob=float(tr_cfg["mu_oob"]),
        post_barrier_patience=int(tr_cfg["post_barrier_patience"]),
        loss_mode=loss_mode,
        edge_factors=bundle["edge_factors"],  # type: ignore[arg-type]
        g_floor=float(ef_cfg["g_floor"]),
        multiband=multiband,
        band_weights=tuple(float(v) for v in mb_cfg["band_weights"]),  # type: ignore[arg-type]
        multiband_pad_ms=float(mb_cfg["pad_ms"]),
        multiband_kappa_floor=float(mb_cfg["kappa_floor"]),
        stage_update=stage_update,
        stage_eta_max=float(su_cfg["eta_max"]),
        stage_rms_ratio_cap=float(su_cfg["rms_ratio_cap"]),
        stage_eps_rms=float(su_cfg["eps_rms"]),
        stage_placement=str(su_cfg["placement"]),
        save_fixed_epoch=int(tr_cfg["save_fixed_epoch"]),
        lat_grad_epochs=tuple(int(v) for v in tr_cfg["lat_grad_epochs"]),  # type: ignore[arg-type]
        deterministic_warn_only=bool(tr_cfg["deterministic_warn_only"]),
        seed=int(row["seed"]),
        device=dev,
    )

    pred = np.asarray(tr["pred"], dtype=np.float64)
    pred_ep50 = np.asarray(tr["pred_ep50"], dtype=np.float64)
    finite_ok = bool(np.all(np.isfinite(pred)) and np.all(np.isfinite(pred_ep50)))
    ev_best = evaluate_prediction_for_bundle(pred, bundle, cfg)
    ev_ep50 = evaluate_prediction_for_bundle(pred_ep50, bundle, cfg)

    # Atomic prediction save
    tmp_npz = ppath.with_name(ppath.stem + "_tmp.npz")
    np.savez_compressed(
        tmp_npz,
        pred=pred.astype(np.float32),
        pred_ep50=pred_ep50.astype(np.float32),
    )
    tmp_npz.replace(ppath)

    rec: Dict[str, object] = {
        "status": "ok" if finite_ok else "non_finite_error",
        "run_id": run_id,
        "row": dict(row),
        "input_key": bundle["input_key"],
        "input_sha256": bundle["input_sha256"],
        "config_hash": cfg_hash,
        "config_fingerprint": fp_obj,
        "pred_sha256": array_sha256(pred.astype(np.float32)),
        "f_max_hz": float(bundle["f_max_hz"]),
        "metrics": ev_best,
        "metrics_ep50": ev_ep50,
        "diagnostics": {
            "train_s": float(tr["train_s"]),
            "infer_s": float(tr["infer_s"]),
            "peak_vram_mb": float(tr["peak_vram_mb"]),
            "n_params": int(tr["n_params"]),
            "best_epoch": int(tr["best_epoch"]),
            "epochs_run": int(tr["epochs_run"]),
            "morozov_target": float(tr["morozov_target"]),
            "sigma_est": float(tr["sigma_est"]),
            "lam_lat_effective": float(tr["lam_lat_effective"]),
            "grad_norms": tr["grad_norms"],
            "lat_grad_norms": tr["lat_grad_norms"],
            "rhos_final": tr["rhos_final"],
            "omitted_inter_tile_pairs": tr["omitted_inter_tile_pairs"],
            "n_tiles": int(tr["n_tiles"]),
            "max_rebal_rel_err": float(tr["max_rebal_rel_err"]),
            "mean_rebal_scale": float(tr["mean_rebal_scale"]),
            "tile_weight_diagnostics": tr["tile_weight_diagnostics"],
            "multiband_core_kappas": tr["multiband_core_kappas"],
            "multiband_core_kappa_fallbacks": int(tr["multiband_core_kappa_fallbacks"]),
            "multiband_tile_kappa_fallbacks": int(tr["multiband_tile_kappa_fallbacks"]),
            "epoch_snapshots": tr["epoch_snapshots"],
            "best_epoch_metrics": tr["best_epoch_metrics"],
            "final_epoch_metrics": tr["final_epoch_metrics"],
            "train_last_stage_update_ratios": tr["train_last_stage_update_ratios"],
            "infer_stage_update_ratio": tr.get("infer_stage_update_ratio"),
            "infer_stage_eta": tr.get("infer_stage_eta"),
            "tiled_vs_full_rel_diff": tr.get("tiled_vs_full_rel_diff"),
            "tiled_vs_full_max_diff": tr.get("tiled_vs_full_max_diff"),
            "edge_fallback_frac": float(bundle["edge_factors"]["fallback_frac"]),  # type: ignore[index]
        },
    }
    save_json_atomic(rpath, rec)
    return rec


def run_batch(batch_name: str, run_parity: bool = False) -> Dict[str, object]:
    cfg = load_round5_config()
    dev = get_device()
    rows = [r for r in load_runs_csv() if r["batch"] == batch_name]
    if not rows:
        raise ValueError(f"No rows found for batch={batch_name} in runs.csv")

    print(f"[Suite F] Batch {batch_name}: {len(rows)} neural runs on {dev}", flush=True)
    t_batch0 = time.perf_counter()

    # Group by unique input so HQS eigendecomposition + classical baselines run ONCE per input
    grouped: Dict[Tuple[str, str, str, str, int], List[Dict[str, str]]] = {}
    for r in rows:
        key = (r["section"], r["q"], r["snr_db"], r["throw_ms"], int(r["seed"]))
        grouped.setdefault(key, []).append(r)

    volve_cache = None
    if batch_name == "F4":
        volve_cache = load_volve_10well_curtains(
            wells=VOLVE_10_WELLS, f_max_cap_hz=float(cfg["volve_band"]["fmax_cap_hz"]), config=cfg  # type: ignore[index]
        )

    completed_runs: Dict[str, Dict[str, object]] = {}
    baselines_out: Dict[str, Dict[str, object]] = {}
    parity_checks: Dict[str, Dict[str, object]] = {}

    done_cnt = 0
    for (sec, q_s, snr_s, thr_s, seed), grp_rows in grouped.items():
        bundle = build_input_bundle(sec, q_s, snr_s, thr_s, seed, cfg, volve_cache=volve_cache)
        base_res = ensure_classical_baselines(bundle, cfg)
        baselines_out[str(bundle["input_key"])] = base_res

        D_obs = np.asarray(bundle["D_obs"], dtype=np.float64)
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        Tw = np.asarray(bundle["T_weight"], dtype=np.float64)
        L_Q = np.asarray(bundle["L_Q"], dtype=np.float64)
        mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        for r in grp_rows:
            rec = execute_single_run(r, bundle, cfg, hqs_ctx, rho0, mu_u, dev)
            completed_runs[r["run_id"]] = rec
            done_cnt += 1
            m = rec["metrics"]
            d = rec["diagnostics"]
            if bundle["kind"] == "marmousi":
                print(
                    f"[Suite F/{batch_name}] ({done_cnt:2d}/{len(rows)}) {r['run_id']} | "
                    f"blind={m['snr_blind']:.3f} fault={m['snr_fault']:.3f} gentle={m['snr_gentle']:.3f} "
                    f"lagP95={m['abs_lag_ms_p95']:.1f}ms ep={d['best_epoch']}/{d['epochs_run']} "
                    f"rebal={d['mean_rebal_scale']:.3f} ({d['train_s']:.1f}s)",
                    flush=True,
                )
            elif bundle["kind"] == "step":
                print(
                    f"[Suite F/{batch_name}] ({done_cnt:2d}/{len(rows)}) {r['run_id']} | "
                    f"snr={m['snr_full']:.3f} E={m['E_both']} thr_err={m['throw_abs_err_ms']:.2f}ms ({d['train_s']:.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"[Suite F/{batch_name}] ({done_cnt:2d}/{len(rows)}) {r['run_id']} | "
                    f"L0={m['well_L0']:+.4f} max_r={m['well_max_r']:.4f} oob={m['oob_growth_vs_obs']:.2f}x ({d['train_s']:.1f}s)",
                    flush=True,
                )

            # End-to-end GPU parity check on F0 seed=20261224 B1 vs v4_weighted(g==1)
            if run_parity and batch_name == "F0" and r["arm"] == "B1" and int(r["seed"]) == 20261224:
                pr_row = dict(r)
                pr_row["run_id"] = f"PARITY_{r['run_id']}_g1"
                pr_row["loss"] = "v4_weighted"
                pr_rec = execute_single_run(pr_row, bundle, cfg, hqs_ctx, rho0, mu_u, dev)
                diff_b = abs(float(pr_rec["metrics"]["snr_blind"]) - float(rec["metrics"]["snr_blind"]))
                diff_f = abs(float(pr_rec["metrics"]["snr_fault"]) - float(rec["metrics"]["snr_fault"]))
                diff_b50 = abs(float(pr_rec["metrics_ep50"]["snr_blind"]) - float(rec["metrics_ep50"]["snr_blind"]))
                diff_f50 = abs(float(pr_rec["metrics_ep50"]["snr_fault"]) - float(rec["metrics_ep50"]["snr_fault"]))
                parity_checks[r["run_id"]] = {
                    "v4_run_id": r["run_id"],
                    "g1_run_id": pr_row["run_id"],
                    "abs_diff_snr_blind": diff_b,
                    "abs_diff_snr_fault": diff_f,
                    "abs_diff_ep50_snr_blind": diff_b50,
                    "abs_diff_ep50_snr_fault": diff_f50,
                    "v4_best_epoch": rec["diagnostics"]["best_epoch"],
                    "g1_best_epoch": pr_rec["diagnostics"]["best_epoch"],
                    "pass_0p01_best": bool(diff_b <= 0.01 and diff_f <= 0.01),
                    "pass_0p01_ep50": bool(diff_b50 <= 0.01 and diff_f50 <= 0.01),
                }
                print(
                    f"[PARITY g==1 vs v4] {r['run_id']}: |d_blind|={diff_b:.5f} dB, |d_fault|={diff_f:.5f} dB "
                    f"(ep50: |d_blind|={diff_b50:.5f}, |d_fault|={diff_f50:.5f})",
                    flush=True,
                )

        del hqs_ctx

    summary: Dict[str, object] = {
        "batch": batch_name,
        "elapsed_s": round(time.perf_counter() - t_batch0, 2),
        "n_runs": len(completed_runs),
        "parity_checks": parity_checks,
        "baselines": baselines_out,
        "runs": {k: {kk: vv for kk, vv in v.items() if kk != "config_fingerprint"} for k, v in completed_runs.items()},
    }

    # Add F0 progression gate verdict
    if batch_name == "F0":
        f0_gate = _evaluate_f0_progression(completed_runs)
        summary["f0_progression_gate"] = f0_gate

    out_path = RESULTS_DIR / f"batch_{batch_name}_summary.json"
    save_json_atomic(out_path, summary)
    print(f"[Suite F/{batch_name}] COMPLETE in {summary['elapsed_s']}s -> {out_path}", flush=True)
    return summary


def _evaluate_f0_progression(runs: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    by_snr: Dict[str, Dict[str, float]] = {}
    for snr in ("15", "5"):
        diffs_fault, diffs_blind, diffs_gentle, diffs_r1_fault = [], [], [], []
        diffs_fault_50, diffs_blind_50 = [], []
        for seed in ("20261224", "20261225", "20261226"):
            b1 = runs[f"F0_m330_50_{snr}_na_{seed}_B1"]
            a1 = runs[f"F0_m330_50_{snr}_na_{seed}_A1"]
            r1 = runs[f"F0_m330_50_{snr}_na_{seed}_R1"]
            diffs_fault.append(float(a1["metrics"]["snr_fault"]) - float(b1["metrics"]["snr_fault"]))  # type: ignore[index]
            diffs_blind.append(float(a1["metrics"]["snr_blind"]) - float(b1["metrics"]["snr_blind"]))  # type: ignore[index]
            diffs_gentle.append(float(a1["metrics"]["snr_gentle"]) - float(b1["metrics"]["snr_gentle"]))  # type: ignore[index]
            diffs_r1_fault.append(float(a1["metrics"]["snr_fault"]) - float(r1["metrics"]["snr_fault"]))  # type: ignore[index]
            diffs_fault_50.append(float(a1["metrics_ep50"]["snr_fault"]) - float(b1["metrics_ep50"]["snr_fault"]))  # type: ignore[index]
            diffs_blind_50.append(float(a1["metrics_ep50"]["snr_blind"]) - float(b1["metrics_ep50"]["snr_blind"]))  # type: ignore[index]
        by_snr[f"snr_{snr}dB"] = {
            "mean_delta_A1_B1_fault": float(np.mean(diffs_fault)),
            "mean_delta_A1_B1_blind": float(np.mean(diffs_blind)),
            "mean_delta_A1_B1_gentle": float(np.mean(diffs_gentle)),
            "mean_delta_A1_R1_fault": float(np.mean(diffs_r1_fault)),
            "mean_delta_A1_B1_ep50_fault": float(np.mean(diffs_fault_50)),
            "mean_delta_A1_B1_ep50_blind": float(np.mean(diffs_blind_50)),
            "per_seed_delta_A1_B1_fault": [round(v, 5) for v in diffs_fault],
            "per_seed_delta_A1_B1_blind": [round(v, 5) for v in diffs_blind],
        }
    both_fault_nonpos = (by_snr["snr_15dB"]["mean_delta_A1_B1_fault"] <= 0.0) and (
        by_snr["snr_5dB"]["mean_delta_A1_B1_fault"] <= 0.0
    )
    any_blind_drop_gt_0p30 = (by_snr["snr_15dB"]["mean_delta_A1_B1_blind"] < -0.30) or (
        by_snr["snr_5dB"]["mean_delta_A1_B1_blind"] < -0.30
    )
    proceed = (not both_fault_nonpos) and (not any_blind_drop_gt_0p30)
    return {
        "by_snr": by_snr,
        "both_fault_nonpositive": bool(both_fault_nonpos),
        "any_blind_drop_gt_0p30": bool(any_blind_drop_gt_0p30),
        "proceed_large_scale": bool(proceed),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 5 Main Runner (Batches F0-F4)")
    ap.add_argument("--batch", type=str, required=True, choices=("F0", "F1", "F2", "F3", "F4"))
    ap.add_argument("--run-parity", action="store_true", help="Also run g==1 vs v4 end-to-end parity check on F0 seed=20261224")
    args = ap.parse_args()
    run_batch(args.batch, run_parity=args.run_parity)


if __name__ == "__main__":
    main()
