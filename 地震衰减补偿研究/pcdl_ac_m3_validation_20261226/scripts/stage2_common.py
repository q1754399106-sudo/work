"""Shared Stage 2 utilities (Post-Hoc Extended Large-Scale Validation of M3* = T4_X0_C10_afterHQS).

Strictly non-invasive: never modifies any frozen file in PRE_RUN_HASHES.json or Stage 1 results.
Provides:
- Exact Stage 1 compatible ARM_SPECS + T1_OrigLSTM spec
- Hash-verified reuse of Stage 1 runs & baselines (verifies both input_sha256 and spec_hash)
- Atomic JSON checkpointing and paired statistical tests (10,000-iter bootstrap + Wilcoxon + paired t)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from freeze_hashes import verify_hashes
from metrics import compute_multiband_errors, evaluate_2d_synthetic
from trainers import train_combo_model

S1_RUNS_DIR = ROOT / "results" / "stage1_runs"
S1_PREDS_DIR = ROOT / "results" / "stage1_preds"
S1_BASE_DIR = ROOT / "results" / "stage1_baselines"

S2_RUNS_DIR = ROOT / "results" / "stage2_runs"
S2_PREDS_DIR = ROOT / "results" / "stage2_preds"
S2_BASE_DIR = ROOT / "results" / "stage2_baselines"
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "logs"

for _d in (S2_RUNS_DIR, S2_PREDS_DIR, S2_BASE_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# Exact Stage 1 compatible spec dicts (same 8 keys so spec_hash matches Stage 1 cache 100%)
S2_ARM_SPECS: Dict[str, Dict[str, object]] = {
    "M0": {
        "x_key": "X0_None_1D",
        "lam_lat_mode": "zero",
        "alpha_lat": 0.0,
        "c_mode": "off",
        "stage_eta_max": 0.0,
        "stage_rms_ratio_cap": 0.0,
        "stage_placement": "off",
        "c_flat_slope": False,
    },
    "M3_star": {
        "x_key": "X0_None_1D",
        "lam_lat_mode": "zero",
        "alpha_lat": 0.0,
        "c_mode": "fixed",
        "stage_eta_max": 0.10,
        "stage_rms_ratio_cap": 0.10,
        "stage_placement": "after_hqs",
        "c_flat_slope": False,
    },
    "M3_post": {
        "x_key": "X0_None_1D",
        "lam_lat_mode": "zero",
        "alpha_lat": 0.0,
        "c_mode": "fixed",
        "stage_eta_max": 0.10,
        "stage_rms_ratio_cap": 0.10,
        "stage_placement": "post",
        "c_flat_slope": False,
    },
    "X1_lat": {
        "x_key": "X1_CNN_NoLN",
        "lam_lat_mode": "floor",
        "alpha_lat": 0.20,
        "c_mode": "off",
        "stage_eta_max": 0.0,
        "stage_rms_ratio_cap": 0.0,
        "stage_placement": "off",
        "c_flat_slope": False,
    },
    "T1_OrigLSTM": {
        "t_key": "T1_OrigLSTM",
        "x_key": "X0_None_1D",
        "lam_lat_mode": "zero",
        "alpha_lat": 0.0,
        "c_mode": "off",
        "stage_eta_max": 0.0,
        "stage_rms_ratio_cap": 0.0,
        "stage_placement": "off",
        "c_flat_slope": False,
    },
}

CORE_4_ARMS: Tuple[str, ...] = ("M0", "M3_star", "M3_post", "X1_lat")
ALL_5_NEURAL_ARMS: Tuple[str, ...] = ("T1_OrigLSTM", "M0", "M3_star", "M3_post", "X1_lat")


def assert_frozen_hashes() -> None:
    ok_h, errs = verify_hashes()
    assert ok_h, f"PRE_RUN_HASHES.json drift detected before Stage 2 run: {errs}"


def save_json_atomic(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def spec_hash(spec: Dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def arr_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()[:16]


def get_arm_t_key(arm_name: str, cfg: Dict[str, object]) -> str:
    spec = S2_ARM_SPECS[arm_name]
    if "t_key" in spec:
        return str(spec["t_key"])
    return str(cfg["training"]["t_key"])  # type: ignore[index]


def mean_upd_pct(rec: Dict[str, object]) -> float:
    diag = rec.get("diag", {})
    ur = diag.get("infer_stage_update_ratio", []) if isinstance(diag, dict) else []
    return 100.0 * float(np.mean(ur)) if ur else 0.0


def paired_boot_wilcoxon(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 53001,
) -> Dict[str, object]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    d = xa - xb
    n = int(len(d))
    mean_d = float(np.mean(d))
    median_d = float(np.median(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    wins = int(np.sum(d > 0.0))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(d[idx], axis=1)
    ci_lo, ci_hi = [float(v) for v in np.percentile(boot_means, [2.5, 97.5])]
    nz = d[np.abs(d) > 1e-15]
    p_wil = float(stats.wilcoxon(nz, alternative="two-sided", method="auto").pvalue) if len(nz) >= 3 else 1.0
    p_tt = float(stats.ttest_rel(xa, xb).pvalue) if (n >= 2 and std_d > 1e-12) else 1.0
    return {
        "n": n,
        "wins": wins,
        "mean_delta": mean_d,
        "median_delta": median_d,
        "std_delta": std_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_wilcoxon": p_wil,
        "p_ttest": p_tt,
        "sig_pass": bool(mean_d > 0.0 and (ci_lo > 0.0 or p_wil < 0.05)),
    }


def eval_synthetic_full(
    pred: np.ndarray,
    D_sta: np.ndarray,
    D_obs: np.ndarray,
    dt: float,
    f_max_hz: float,
    blind_mask: np.ndarray,
    fault_mask: np.ndarray,
    gentle_mask: np.ndarray,
    probe_trace_idx: int = 399,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (85.0, 200.0),
) -> Dict[str, object]:
    ev: Dict[str, object] = evaluate_2d_synthetic(
        pred,
        D_sta,
        D_obs,
        dt=dt,
        blind_mask=blind_mask,
        fault_mask=fault_mask,
        gentle_mask=gentle_mask,
        probe_trace_idx=probe_trace_idx,
        f_signal_band=f_signal_band,
        f_oob_band=f_oob_band,
    )
    ev["multiband_errors"] = compute_multiband_errors(
        pred, D_sta, dt=dt, f_max_hz=f_max_hz, blind_mask=blind_mask
    )
    return ev


def run_or_load_synthetic_arm(
    arm_name: str,
    run_key: str,
    D_obs: np.ndarray,
    D_sta: np.ndarray,
    L_Q: Optional[np.ndarray],
    T_weight: np.ndarray,
    dt: float,
    f_max_hz: float,
    slope: np.ndarray,
    coherency: np.ndarray,
    blind_mask: np.ndarray,
    fault_mask: np.ndarray,
    gentle_mask: np.ndarray,
    seed: int,
    cfg: Dict[str, object],
    dev,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    hqs_ctx_cached: Optional[Dict[str, object]] = None,
    rho_init_cached: Optional[float] = None,
    mu_unsup_cached: Optional[float] = None,
    probe_trace_idx: int = 399,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (85.0, 200.0),
    stage1_reuse_key: Optional[str] = None,
    save_pred_npz: bool = False,
    epochs_override: Optional[int] = None,
) -> Dict[str, object]:
    """Run one neural arm atomically, with hash-verified reuse from Stage 1 or Stage 2 cache."""
    spec = S2_ARM_SPECS[arm_name]
    shash = spec_hash(spec)
    in_hash = arr_sha256(D_obs)
    rid = f"{run_key}__{arm_name}"

    # 1. Check Stage 1 frozen cache if eligible
    if stage1_reuse_key is not None and arm_name in CORE_4_ARMS:
        s1_j = S1_RUNS_DIR / f"{stage1_reuse_key}__{arm_name}.json"
        if s1_j.exists():
            rec = json.loads(s1_j.read_text(encoding="utf-8"))
            if (
                rec.get("status") == "ok"
                and rec.get("spec_hash") == shash
                and rec.get("input_sha256") == in_hash
            ):
                rec["reused_from"] = "stage1_cache"
                return rec

    # 2. Check Stage 2 cache
    s2_j = S2_RUNS_DIR / f"{rid}.json"
    s2_n = S2_PREDS_DIR / f"{rid}.npz"
    if s2_j.exists() and (not save_pred_npz or s2_n.exists()):
        rec = json.loads(s2_j.read_text(encoding="utf-8"))
        if (
            rec.get("status") == "ok"
            and rec.get("spec_hash") == shash
            and rec.get("input_sha256") == in_hash
        ):
            rec["reused_from"] = "stage2_cache"
            return rec

    # 3. Train fresh
    tr_cfg = cfg["training"]  # type: ignore[index]
    t_key = get_arm_t_key(arm_name, cfg)
    res = train_combo_model(
        t_key=t_key,
        x_key=str(spec["x_key"]),
        D_obs=D_obs,
        L_Q=L_Q,
        L_blocks=L_blocks,
        T_weight=T_weight,
        dt=dt,
        f_max_hz=f_max_hz,
        slope=slope,
        coherency=coherency,
        mode="US",
        hqs_ctx_cached=hqs_ctx_cached if t_key == "T4_UnrolledProx" else None,
        rho_init_cached=rho_init_cached if t_key == "T4_UnrolledProx" else None,
        mu_unsup_cached=mu_unsup_cached if t_key == "T4_UnrolledProx" else None,
        n_stages=int(tr_cfg["n_stages"]),
        epochs=int(epochs_override if epochs_override is not None else tr_cfg["epochs"]),
        lr=float(tr_cfg["lr"]),
        lam_l1=float(tr_cfg["lam_l1"]),
        mu_l2=float(tr_cfg["mu_l2"]),
        alpha_lat=float(spec["alpha_lat"]),
        lam_lat_mode=str(spec["lam_lat_mode"]),
        sigma_floor=float(tr_cfg["sigma_floor"]),
        mu_oob=float(tr_cfg["mu_oob"]),
        post_barrier_patience=int(tr_cfg["post_barrier_patience"]),
        c_mode=str(spec["c_mode"]),
        stage_eta_max=float(spec["stage_eta_max"]),
        stage_rms_ratio_cap=float(spec["stage_rms_ratio_cap"]),
        stage_placement=str(spec["stage_placement"]),
        c_flat_slope=bool(spec["c_flat_slope"]),
        save_fixed_epochs=tuple(int(e) for e in tr_cfg["save_fixed_epochs"]),
        fast_cuda=bool(tr_cfg["fast_cuda"]),
        seed=int(seed),
        device=dev,
    )

    if save_pred_npz:
        np.savez_compressed(
            s2_n,
            pred=np.asarray(res["pred"], dtype=np.float32),
            pred_ep50=np.asarray(res["fixed_preds"][50], dtype=np.float32),
            pred_ep85=np.asarray(res["fixed_preds"][85], dtype=np.float32),
        )

    rec = {
        "status": "ok",
        "run_id": rid,
        "arm": arm_name,
        "run_key": run_key,
        "seed": int(seed),
        "input_sha256": in_hash,
        "spec": spec,
        "spec_hash": shash,
        "metrics": eval_synthetic_full(
            res["pred"], D_sta, D_obs, dt, f_max_hz, blind_mask, fault_mask, gentle_mask,
            probe_trace_idx=probe_trace_idx, f_signal_band=f_signal_band, f_oob_band=f_oob_band,
        ),
        "metrics_ep50": eval_synthetic_full(
            res["fixed_preds"][50], D_sta, D_obs, dt, f_max_hz, blind_mask, fault_mask, gentle_mask,
            probe_trace_idx=probe_trace_idx, f_signal_band=f_signal_band, f_oob_band=f_oob_band,
        ),
        "metrics_ep85": eval_synthetic_full(
            res["fixed_preds"][85], D_sta, D_obs, dt, f_max_hz, blind_mask, fault_mask, gentle_mask,
            probe_trace_idx=probe_trace_idx, f_signal_band=f_signal_band, f_oob_band=f_oob_band,
        ),
        "diag": {
            "train_s": float(res["train_s"]),
            "infer_s": float(res["infer_s"]),
            "peak_vram_mb": float(res["peak_vram_mb"]),
            "n_params": int(res["n_params"]),
            "best_epoch": int(res["best_epoch"]),
            "epochs_run": int(res["epochs_run"]),
            "sigma_est": float(res["sigma_est"]),
            "lam_lat_effective": float(res["lam_lat_effective"]),
            "rhos_final": res["rhos_final"],
            "infer_stage_update_ratio": res.get("infer_stage_update_ratio", []),
            "infer_stage_eta": res.get("infer_stage_eta", []),
            "tiled_vs_full_rel_diff": float(res.get("tiled_vs_full_rel_diff", 0.0)),
            "stage_data_res": res.get("stage_data_res", []),
            "stage_lat_R": res.get("stage_lat_R", []),
        },
        "reused_from": "fresh",
    }
    save_json_atomic(s2_j, rec)
    return rec
