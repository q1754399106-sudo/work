"""Master Orchestrator for Multi-Survey Supervised Pretraining & Joint Q(t,x) Transformer vs CNN Benchmark.

Executes in clean resumable phases:
1. Multi-survey dataset synthesis & caching on D drive
2. Classical physics & oracle baselines (Uncomp, SpecRatio_LSR+ACI2D, Oracle_TrueQ+ACI2D)
3. Matched-capacity neural training suite (4 architectures x 3 seeds main + data-scale + ablations)
4. Comprehensive zero-shot ID/OOD/ZIC/Ambiguity/Physics-Coupled/Volve-10-Well/Interpretability evaluation
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from baselines_jointq import aci_2d_varq_unsupervised, estimate_q_specratio_2d
from datasets_multisurvey import (
    VOLVE_10_WELLS,
    VOLVE_SPATIAL_GROUPS,
    build_volve_c4a_zic,
    generate_all_datasets,
    load_config,
    load_volve_10wells,
)
from metrics_jointq import (
    evaluate_joint_section,
    evaluate_volve_well,
    exact_cluster_sign_flip_pvalue,
    paired_bootstrap_wilcoxon,
)
from models_jointq import build_model, count_parameters
from physics_jointq import compute_multiband_features_torch, lowpass_guard_np
from train_jointq import predict_section_sliding, train_single_run

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _load_split(npz_path: Path) -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]]]:
    z = np.load(npz_path)
    arrs = {k: z[k] for k in z.files}
    meta_path = npz_path.with_name(npz_path.stem + "_meta.json")
    metas = json.loads(meta_path.read_text(encoding="utf-8"))
    return arrs, metas


def _aggregate_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = list(rows[0].keys())
    out: Dict[str, float] = {"n_sections": float(len(rows))}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        ok = np.isfinite(vals)
        if np.any(ok):
            out[k] = float(np.mean(vals[ok]))
            out[f"{k}_std"] = float(np.std(vals[ok]))
        else:
            out[k] = float("nan")
            out[f"{k}_std"] = float("nan")
    return out


def _eval_split_predictions(
    d_preds: np.ndarray,
    beta_preds: np.ndarray,
    arrs: Dict[str, np.ndarray],
    metas: List[Dict[str, object]],
    dt: float,
) -> Dict[str, object]:
    n = arrs["D_obs"].shape[0]
    per_sec: List[Dict[str, float]] = []
    by_regime: Dict[str, List[Dict[str, float]]] = {}
    for i in range(n):
        m = evaluate_joint_section(
            d_pred=d_preds[i],
            beta_pred=beta_preds[i],
            d_truth=arrs["D_sta"][i],
            beta_truth=arrs["beta_true"][i],
            d_obs=arrs["D_obs"][i],
            dt=dt,
            anom_mask=arrs["anom_mask"][i].astype(bool),
            trace_stride_lag=4,
        )
        per_sec.append(m)
        reg = str(metas[i].get("test_regime", metas[i].get("pair_arm", "all")))
        by_regime.setdefault(reg, []).append(m)

    return {
        "overall": _aggregate_metrics(per_sec),
        "by_regime": {reg: _aggregate_metrics(rs) for reg, rs in by_regime.items()},
        "per_section_snr": [float(r["snr_full"]) for r in per_sec],
        "per_section_beta_rmse": [float(r["beta_rmse"]) for r in per_sec],
        "per_section_tstar_rmse_ms": [float(r["tstar_rmse_ms"]) for r in per_sec],
        "per_section_anom_iou": [float(r["anom_iou"]) if np.isfinite(r["anom_iou"]) else None for r in per_sec],
        "per_section_regime": [str(metas[i].get("test_regime", metas[i].get("pair_arm", "all"))) for i in range(n)],
    }


# ============================================================================
# Phase 2: Classical Physics & Oracle Baselines
# ============================================================================

def run_classical_baselines(manifest: Dict[str, str], cfg: Dict[str, object]) -> Dict[str, object]:
    out_path = RESULTS_DIR / "classical_baselines.json"
    if out_path.exists():
        print("[Phase 2] Reusing existing classical_baselines.json", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    dt = float(cfg["grid"]["dt"])  # type: ignore[index]
    f_ref = float(cfg["grid"]["f_ref_hz"])  # type: ignore[index]
    splits_to_eval = [
        ("test_id", Path(manifest["test_id"])),
        ("test_ood_marmousi2", Path(manifest["test_ood_marmousi2"])),
        ("test_ood_viking", Path(manifest["test_ood_viking"])),
        ("test_zic_gsls", Path(manifest["test_zic_gsls"])),
        ("probe_p1_ambiguity", Path(manifest["probe_p1_ambiguity"])),
    ]

    res: Dict[str, object] = {}
    for sname, spath in splits_to_eval:
        arrs, metas = _load_split(spath)
        n, nt, nx = arrs["D_obs"].shape
        print(f"[Phase 2] Classical baselines on {sname} (N={n})...", flush=True)

        # 1. Uncomp (nominal Q=60 -> beta=1.667)
        d_uncomp = arrs["D_obs"].copy()
        b_uncomp = np.full((n, nt, nx), 100.0 / 60.0, dtype=np.float32)

        # 2. SpecRatio_LSR + ACI2D & 3. Oracle_TrueQ + ACI2D
        d_lsr = np.empty_like(d_uncomp)
        b_lsr = np.empty_like(b_uncomp)
        d_ora = np.empty_like(d_uncomp)
        b_ora = arrs["beta_true"].copy()

        for i in range(n):
            y = arrs["D_obs"][i]
            b_hat, _ = estimate_q_specratio_2d(y, dt=dt, q_min=20.0, q_max=150.0)
            b_lsr[i] = b_hat.astype(np.float32)
            pred_lsr, _ = aci_2d_varq_unsupervised(y, 100.0 / b_hat, dt=dt, f_ref=f_ref, n_blocks=8, maxiter=50)
            d_lsr[i] = pred_lsr.astype(np.float32)

            q_true = 100.0 / np.clip(arrs["beta_true"][i].astype(np.float64), 0.4, 6.0)
            pred_ora, _ = aci_2d_varq_unsupervised(y, q_true, dt=dt, f_ref=f_ref, n_blocks=8, maxiter=50)
            d_ora[i] = pred_ora.astype(np.float32)

        res[sname] = {
            "Uncomp": _eval_split_predictions(d_uncomp, b_uncomp, arrs, metas, dt=dt),
            "SpecRatio_ACI2D": _eval_split_predictions(d_lsr, b_lsr, arrs, metas, dt=dt),
            "Oracle_TrueQ_ACI2D": _eval_split_predictions(d_ora, b_ora, arrs, metas, dt=dt),
        }

    # Volve Semi-Synthetic C4a
    print("[Phase 2] Classical baselines on T3b Volve C4a ZIC...", flush=True)
    c4a = build_volve_c4a_zic(cfg)
    y_c4 = c4a["D_obs"]
    b_true_c4 = (100.0 / c4a["Q_field"]).astype(np.float64)
    b_lsr_c4, _ = estimate_q_specratio_2d(y_c4, dt=0.004, q_min=20.0, q_max=150.0, win_t=64, step_t=20)
    pred_lsr_c4, _ = aci_2d_varq_unsupervised(
        y_c4, 100.0 / b_lsr_c4, dt=0.004, f_ref=float(c4a["f_ref"]), t_offset=1.2,
        n_blocks=8, f_max_guard_hz=float(c4a["f_max_hz"]), maxiter=55,
    )
    pred_ora_c4, _ = aci_2d_varq_unsupervised(
        y_c4, c4a["Q_field"], dt=0.004, f_ref=float(c4a["f_ref"]), t_offset=1.2,
        n_blocks=1, f_max_guard_hz=float(c4a["f_max_hz"]), maxiter=55,
    )
    res["test_zic_volve_c4a"] = {
        "rel_forward_mismatch": float(c4a["rel_forward_mismatch"]),
        "f_max_hz": float(c4a["f_max_hz"]),
        "Uncomp": evaluate_joint_section(y_c4, np.full_like(b_true_c4, 100.0 / 60.0), c4a["D_sta"], b_true_c4, y_c4, dt=0.004),
        "SpecRatio_ACI2D": evaluate_joint_section(pred_lsr_c4, b_lsr_c4, c4a["D_sta"], b_true_c4, y_c4, dt=0.004),
        "Oracle_TrueQ_ACI2D": evaluate_joint_section(pred_ora_c4, b_true_c4, c4a["D_sta"], b_true_c4, y_c4, dt=0.004),
    }

    res["wall_time_s"] = float(time.perf_counter() - t0)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 2] Finished classical baselines in {res['wall_time_s']:.1f}s", flush=True)
    return res


# ============================================================================
# Phase 3: Matched Neural Training Suite (46 Runs)
# ============================================================================

def run_training_suite(manifest: Dict[str, str], cfg: Dict[str, object]) -> List[Dict[str, object]]:
    cache_ckpt = Path(str(cfg["cache_dir"])) / "checkpoints"
    runs_dir = RESULTS_DIR / "train_runs"
    train_npz = Path(manifest["train"])
    val_npz = Path(manifest["val"])

    archs: List[str] = list(cfg["models"]["architectures"])  # type: ignore[index]
    seeds: List[int] = [int(s) for s in cfg["training"]["seeds"]]  # type: ignore[index]
    scale_sizes: List[int] = [int(n) for n in cfg["dataset_splits"]["data_scale_sizes"]]  # type: ignore[index]

    plan: List[Dict[str, object]] = []
    # 1. Main Full-Scale (N=1200, 8-ch, joint) + Data-Scale (N=60, 240) across ALL 4 architectures x 3 seeds
    for n_tr in (1200, 240, 60):
        if n_tr not in scale_sizes:
            continue
        for arch in archs:
            for sd in seeds:
                plan.append({
                    "run_id": f"{arch}__N{n_tr}__spec8__joint__S{sd}",
                    "arch_name": arch,
                    "n_train": n_tr,
                    "include_spectral": True,
                    "task_mode": "joint",
                    "seed": sd,
                    "group": "main_1200" if n_tr == 1200 else f"scale_{n_tr}",
                })

    # 2. Input-Feature Ablation (Raw-Y 3-ch vs 8-ch multi-band, N=1200, 3 seeds) on M2_MultiScaleUNet & M4_HybridConvTrans
    for arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans"):
        for sd in seeds:
            plan.append({
                "run_id": f"{arch}__N1200__raw3__joint__S{sd}",
                "arch_name": arch,
                "n_train": 1200,
                "include_spectral": False,
                "task_mode": "joint",
                "seed": sd,
                "group": "ablation_raw3",
            })

    # 3. Single-Task vs Joint Ablation (q_only & d_only, N=1200, seed 61001) on M2 & M4
    for arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans"):
        for tmode in ("q_only", "d_only"):
            plan.append({
                "run_id": f"{arch}__N1200__spec8__{tmode}__S{seeds[0]}",
                "arch_name": arch,
                "n_train": 1200,
                "include_spectral": True,
                "task_mode": tmode,
                "seed": seeds[0],
                "group": f"ablation_{tmode}",
            })

    summaries: List[Dict[str, object]] = []
    for idx, job in enumerate(plan, start=1):
        rid = str(job["run_id"])
        ckpt_p = cache_ckpt / f"{rid}.pt"
        log_p = runs_dir / f"{rid}.json"
        print(f"[Phase 3 | {idx:02d}/{len(plan)}] Training {rid} ...", flush=True)
        summ = train_single_run(
            run_id=rid,
            arch_name=str(job["arch_name"]),
            train_npz=train_npz,
            val_npz=val_npz,
            ckpt_path=ckpt_p,
            log_json_path=log_p,
            config=cfg,
            seed=int(job["seed"]),
            n_train=int(job["n_train"]),
            include_spectral=bool(job["include_spectral"]),
            task_mode=str(job["task_mode"]),
        )
        summ["group"] = job["group"]
        summaries.append(summ)
        bv = summ["best_val"]  # type: ignore[index]
        print(
            f"   -> done in {summ['wall_time_s']:.1f}s | best_ep={summ['best_epoch']} | "
            f"val_SNR={bv['val_snr_db']:.2f} dB | val_betaRMSE={bv['val_beta_rmse']:.3f} | "
            f"VRAM={summ['peak_vram_mb']:.0f} MB",
            flush=True,
        )

    (RESULTS_DIR / "train_manifest.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    return summaries


# ============================================================================
# Phase 4: Zero-Shot ID, OOD, ZIC, Physics-Coupled, Volve 10-Well, & Interpretability
# ============================================================================

def _load_trained_model(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, object]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = build_model(str(ckpt["arch_name"]), in_ch=int(ckpt["in_ch"]), dt=float(ckpt["dt"])).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, ckpt


@torch.no_grad()
def _infer_split(
    model: torch.nn.Module,
    D_obs: np.ndarray,
    dt: float,
    include_spectral: bool,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    n, nt, nx = D_obs.shape
    d_preds = np.empty((n, nt, nx), dtype=np.float32)
    b_preds = np.empty((n, nt, nx), dtype=np.float32)
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        yb = torch.from_numpy(D_obs[i0:i1]).to(device)
        x_in = compute_multiband_features_torch(yb, dt=dt, include_spectral=include_spectral)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(x_in)
        d_preds[i0:i1] = out["d_hat"].float().cpu().numpy()
        b_preds[i0:i1] = out["beta_hat"].float().cpu().numpy()
    return d_preds, b_preds


def run_all_evaluations(
    manifest: Dict[str, str],
    train_summaries: List[Dict[str, object]],
    cfg: Dict[str, object],
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = float(cfg["grid"]["dt"])  # type: ignore[index]
    f_ref = float(cfg["grid"]["f_ref_hz"])  # type: ignore[index]
    archs: List[str] = list(cfg["models"]["architectures"])  # type: ignore[index]
    seeds: List[int] = [int(s) for s in cfg["training"]["seeds"]]  # type: ignore[index]

    # Preload test arrays
    split_names = ["test_id", "test_ood_marmousi2", "test_ood_viking", "test_zic_gsls", "probe_p1_ambiguity"]
    loaded_splits = {sn: _load_split(Path(manifest[sn])) for sn in split_names}
    c4a = build_volve_c4a_zic(cfg)

    eval_runs_dir = RESULTS_DIR / "eval_runs"
    eval_runs_dir.mkdir(parents=True, exist_ok=True)

    # 4A. Evaluate EVERY trained run (46 runs) on all synthetic/OOD/ZIC/Probe splits
    all_run_evals: Dict[str, Dict[str, object]] = {}
    sample_vis: Dict[str, np.ndarray] = {}

    # Save ground truth samples for visualization (1 T1c GasChimney, 1 T2a Marmousi2 Colored, 1 T3a GSLS)
    id_arrs, id_metas = loaded_splits["test_id"]
    idx_chimney = next(i for i, m in enumerate(id_metas) if m.get("test_regime") == "T1c_GasChimney_Colored")
    marm_arrs, marm_metas = loaded_splits["test_ood_marmousi2"]
    idx_marm_col = next(i for i, m in enumerate(marm_metas) if m.get("test_regime") == "T2a_Marmousi2_ColoredCoh")
    gsls_arrs, _ = loaded_splits["test_zic_gsls"]
    idx_gsls = 0

    sample_vis["chimney_obs"] = id_arrs["D_obs"][idx_chimney]
    sample_vis["chimney_sta"] = id_arrs["D_sta"][idx_chimney]
    sample_vis["chimney_beta"] = id_arrs["beta_true"][idx_chimney]
    sample_vis["marm_obs"] = marm_arrs["D_obs"][idx_marm_col]
    sample_vis["marm_sta"] = marm_arrs["D_sta"][idx_marm_col]
    sample_vis["marm_beta"] = marm_arrs["beta_true"][idx_marm_col]
    sample_vis["gsls_obs"] = gsls_arrs["D_obs"][idx_gsls]
    sample_vis["gsls_sta"] = gsls_arrs["D_sta"][idx_gsls]
    sample_vis["gsls_beta"] = gsls_arrs["beta_true"][idx_gsls]

    # Also save classical SpecRatio predictions on those 3 sample sections
    b_lsr_ch, _ = estimate_q_specratio_2d(sample_vis["chimney_obs"], dt=dt)
    d_lsr_ch, _ = aci_2d_varq_unsupervised(sample_vis["chimney_obs"], 100.0 / b_lsr_ch, dt=dt, f_ref=f_ref, n_blocks=8)
    sample_vis["chimney_lsr_beta"] = b_lsr_ch.astype(np.float32)
    sample_vis["chimney_lsr_d"] = d_lsr_ch.astype(np.float32)

    for summ in train_summaries:
        rid = str(summ["run_id"])
        epath = eval_runs_dir / f"{rid}_eval.json"
        is_main_s0 = (summ["group"] == "main_1200" and int(summ["seed"]) == seeds[0])
        if epath.exists() and not is_main_s0:
            all_run_evals[rid] = json.loads(epath.read_text(encoding="utf-8"))
            continue

        print(f"[Phase 4A] Evaluating {rid} ...", flush=True)
        model, ckpt = _load_trained_model(Path(str(summ["ckpt_path"])), device)
        inc_spec = bool(ckpt["include_spectral"])
        ev: Dict[str, object] = {
            "run_id": rid,
            "arch_name": str(summ["arch_name"]),
            "group": str(summ["group"]),
            "n_train": int(summ["n_train"]),
            "include_spectral": inc_spec,
            "task_mode": str(summ["task_mode"]),
            "seed": int(summ["seed"]),
            "n_params": int(summ["n_params"]),
        }

        for sn in split_names:
            arrs, metas = loaded_splits[sn]
            dp, bp = _infer_split(model, arrs["D_obs"], dt=dt, include_spectral=inc_spec, device=device)
            ev[sn] = _eval_split_predictions(dp, bp, arrs, metas, dt=dt)

            if is_main_s0:
                arch = str(summ["arch_name"])
                if sn == "test_id":
                    sample_vis[f"chimney_{arch}_d"] = dp[idx_chimney]
                    sample_vis[f"chimney_{arch}_beta"] = bp[idx_chimney]
                elif sn == "test_ood_marmousi2":
                    sample_vis[f"marm_{arch}_d"] = dp[idx_marm_col]
                    sample_vis[f"marm_{arch}_beta"] = bp[idx_marm_col]
                elif sn == "test_zic_gsls":
                    sample_vis[f"gsls_{arch}_d"] = dp[idx_gsls]
                    sample_vis[f"gsls_{arch}_beta"] = bp[idx_gsls]

        # T3b Volve C4a (direct zero-shot + physics-coupled Q_hat -> ACI2D)
        d_c4_direct, b_c4_hat = predict_section_sliding(model, c4a["D_obs"], dt=0.004, include_spectral=inc_spec, device=device)
        d_c4_direct_lp = lowpass_guard_np(d_c4_direct, dt=0.004, f_max_hz=float(c4a["f_max_hz"]))
        b_true_c4 = (100.0 / c4a["Q_field"]).astype(np.float64)
        ev["test_zic_volve_c4a_direct"] = evaluate_joint_section(
            d_c4_direct_lp, b_c4_hat, c4a["D_sta"], b_true_c4, c4a["D_obs"], dt=0.004
        )
        if summ["group"] == "main_1200":
            q_c4_hat = 100.0 / np.clip(b_c4_hat.astype(np.float64), 0.4, 6.0)
            d_c4_plug, _ = aci_2d_varq_unsupervised(
                c4a["D_obs"], q_c4_hat, dt=0.004, f_ref=float(c4a["f_ref"]), t_offset=1.2,
                n_blocks=8, f_max_guard_hz=float(c4a["f_max_hz"]), maxiter=55,
            )
            ev["test_zic_volve_c4a_plugin_aci2d"] = evaluate_joint_section(
                d_c4_plug, b_c4_hat, c4a["D_sta"], b_true_c4, c4a["D_obs"], dt=0.004
            )

        epath.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
        all_run_evals[rid] = ev

    # 4B. Physics-Coupled Plug-in Evaluation (Neural Q_hat -> Exact ACI2D) on T1c, T2a, T3a (main_1200, 3 seeds)
    plugin_path = RESULTS_DIR / "physics_plugin_eval.json"
    if not plugin_path.exists():
        print("[Phase 4B] Running Physics-Coupled Plug-in (Neural Q_hat -> ACI2D) across T1c, T2a, T3a...", flush=True)
        plugin_res: Dict[str, object] = {}
        t1c_indices = [i for i, m in enumerate(id_metas) if m.get("test_regime") == "T1c_GasChimney_Colored"]
        for arch in archs:
            plugin_res[arch] = {}
            for sd in seeds:
                rid = f"{arch}__N1200__spec8__joint__S{sd}"
                ckpt_p = Path(str(cfg["cache_dir"])) / "checkpoints" / f"{rid}.pt"
                model, _ = _load_trained_model(ckpt_p, device)
                sd_out: Dict[str, object] = {}
                for tag, arrs, metas, sel_idx in [
                    ("T1c_GasChimney", id_arrs, id_metas, t1c_indices),
                    ("T2a_Marmousi2", marm_arrs, marm_metas, list(range(len(marm_metas)))),
                    ("T3a_GSLS", gsls_arrs, loaded_splits["test_zic_gsls"][1], list(range(len(gsls_arrs["D_obs"])))),
                ]:
                    sub_obs = arrs["D_obs"][sel_idx]
                    sub_sta = arrs["D_sta"][sel_idx]
                    sub_beta = arrs["beta_true"][sel_idx]
                    sub_anom = arrs["anom_mask"][sel_idx]
                    _, bp = _infer_split(model, sub_obs, dt=dt, include_spectral=True, device=device)
                    rows = []
                    for k in range(len(sel_idx)):
                        q_hat = 100.0 / np.clip(bp[k].astype(np.float64), 0.4, 6.0)
                        d_aci, _ = aci_2d_varq_unsupervised(sub_obs[k], q_hat, dt=dt, f_ref=f_ref, n_blocks=8, maxiter=50)
                        rows.append(
                            evaluate_joint_section(d_aci, bp[k], sub_sta[k], sub_beta[k], sub_obs[k], dt=dt, anom_mask=sub_anom[k].astype(bool))
                        )
                    sd_out[tag] = _aggregate_metrics(rows)
                plugin_res[arch][f"S{sd}"] = sd_out
        plugin_path.write_text(json.dumps(plugin_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4C. Suite T4: Volve 10 Real Deviated Wells (Zero-Shot Blind Q_hat -> ACI2D AND Direct D_hat)
    volve_path = RESULTS_DIR / "volve10_eval.json"
    if not volve_path.exists():
        print("[Phase 4C] Running Volve 10 Real Deviated Wells Blind Evaluation...", flush=True)
        f_cap = float(cfg["volve_eval"]["f_max_cap_hz"])  # type: ignore[index]
        max_lag = float(cfg["volve_eval"]["max_lag_ms"])  # type: ignore[index]
        wells_data = load_volve_10wells(cfg, f_max_cap_hz=f_cap)

        volve_methods: Dict[str, Dict[str, Dict[str, float]]] = {}
        q_pred_stats: Dict[str, Dict[str, Dict[str, float]]] = {}

        # Classical baselines on all 10 wells
        for wname in VOLVE_10_WELLS:
            wd = wells_data[wname]
            y = wd["D_obs"]
            tw = wd["tw"]
            f_ref_dom = float(wd["f_ref_dom"])
            f_max_hz = float(wd["f_max_hz"])

            volve_methods.setdefault("Uncomp", {})[wname] = evaluate_volve_well(
                y, y, 0.004, tw, wd["well_trace_idx"], wd["ref"], wd["ref_mask"], max_lag_ms=max_lag
            )
            # SpecRatio blind Q_hat -> ACI2D
            b_lsr, _ = estimate_q_specratio_2d(y, dt=0.004, q_min=20.0, q_max=150.0, win_t=64, step_t=20)
            q_lsr = 100.0 / np.clip(b_lsr, 0.4, 6.0)
            d_lsr, _ = aci_2d_varq_unsupervised(
                y, q_lsr, dt=0.004, f_ref=f_ref_dom, t_offset=1.2, n_blocks=6, f_max_guard_hz=f_max_hz, maxiter=55
            )
            volve_methods.setdefault("SpecRatio_Q_ACI2D", {})[wname] = evaluate_volve_well(
                d_lsr, y, 0.004, tw, wd["well_trace_idx"], wd["ref"], wd["ref_mask"], max_lag_ms=max_lag
            )
            q_pred_stats.setdefault("SpecRatio_LSR", {})[wname] = {
                "q_harm_mean": float(1.0 / np.mean(1.0 / q_lsr)),
                "q_p10": float(np.percentile(q_lsr, 10)),
                "q_p50": float(np.percentile(q_lsr, 50)),
                "q_p90": float(np.percentile(q_lsr, 90)),
            }

            # VSP Known Q (Oracle Field Q) -> ACI2D
            q_vsp_2d = np.repeat(wd["q_profile_vsp"][:, None], wd["nx"], axis=1)
            d_vsp, _ = aci_2d_varq_unsupervised(
                y, q_vsp_2d, dt=0.004, f_ref=f_ref_dom, t_offset=1.2, n_blocks=1, f_max_guard_hz=f_max_hz, maxiter=55
            )
            volve_methods.setdefault("VSP_KnownQ_ACI2D", {})[wname] = evaluate_volve_well(
                d_vsp, y, 0.004, tw, wd["well_trace_idx"], wd["ref"], wd["ref_mask"], max_lag_ms=max_lag
            )

        # Neural models (3-seed ensemble Q_hat -> ACI2D + per-seed Q_hat -> ACI2D + Direct zero-shot D_hat)
        for arch in archs:
            models_3 = [
                _load_trained_model(Path(str(cfg["cache_dir"])) / "checkpoints" / f"{arch}__N1200__spec8__joint__S{sd}.pt", device)[0]
                for sd in seeds
            ]
            for wname in VOLVE_10_WELLS:
                wd = wells_data[wname]
                y = wd["D_obs"]
                tw = wd["tw"]
                f_ref_dom = float(wd["f_ref_dom"])
                f_max_hz = float(wd["f_max_hz"])

                b_list, d_dir_list = [], []
                per_seed_plug_metrics = []
                for m_sd in models_3:
                    d_hat, b_hat = predict_section_sliding(m_sd, y, dt=0.004, include_spectral=True, device=device)
                    b_list.append(b_hat.astype(np.float64))
                    d_dir_list.append(lowpass_guard_np(d_hat.astype(np.float64), dt=0.004, f_max_hz=f_max_hz))
                    q_sd = 100.0 / np.clip(b_hat.astype(np.float64), 0.4, 6.0)
                    d_plug_sd, _ = aci_2d_varq_unsupervised(
                        y, q_sd, dt=0.004, f_ref=f_ref_dom, t_offset=1.2, n_blocks=6, f_max_guard_hz=f_max_hz, maxiter=55
                    )
                    per_seed_plug_metrics.append(
                        evaluate_volve_well(d_plug_sd, y, 0.004, tw, wd["well_trace_idx"], wd["ref"], wd["ref_mask"], max_lag_ms=max_lag)
                    )

                # Average across 3 seeds (for clean mean per well)
                keys_m = list(per_seed_plug_metrics[0].keys())
                volve_methods.setdefault(f"{arch}_Qhat_ACI2D", {})[wname] = {
                    k: float(np.mean([pm[k] for pm in per_seed_plug_metrics])) for k in keys_m
                }
                # Direct zero-shot D_hat averaged over 3 seeds
                per_seed_dir_metrics = [
                    evaluate_volve_well(dd, y, 0.004, tw, wd["well_trace_idx"], wd["ref"], wd["ref_mask"], max_lag_ms=max_lag)
                    for dd in d_dir_list
                ]
                volve_methods.setdefault(f"{arch}_Direct_Dhat", {})[wname] = {
                    k: float(np.mean([pm[k] for pm in per_seed_dir_metrics])) for k in keys_m
                }
                b_mean = np.mean(b_list, axis=0)
                q_mean = 100.0 / np.clip(b_mean, 0.4, 6.0)
                q_pred_stats.setdefault(arch, {})[wname] = {
                    "q_harm_mean": float(1.0 / np.mean(1.0 / q_mean)),
                    "q_p10": float(np.percentile(q_mean, 10)),
                    "q_p50": float(np.percentile(q_mean, 50)),
                    "q_p90": float(np.percentile(q_mean, 90)),
                }

        # Compute 10-well and 8-cluster summary stats for every Volve method
        volve_summary: Dict[str, object] = {}
        uncomp_r = np.array([volve_methods["Uncomp"][w]["well_max_r"] for w in VOLVE_10_WELLS])
        vsp_r = np.array([volve_methods["VSP_KnownQ_ACI2D"][w]["well_max_r"] for w in VOLVE_10_WELLS])
        lsr_r = np.array([volve_methods["SpecRatio_Q_ACI2D"][w]["well_max_r"] for w in VOLVE_10_WELLS])

        def _cluster_vec(method_dict: Dict[str, Dict[str, float]], key: str) -> np.ndarray:
            return np.array([float(np.mean([method_dict[w][key] for w in ws])) for ws in VOLVE_SPATIAL_GROUPS.values()])

        uncomp_cl = _cluster_vec(volve_methods["Uncomp"], "well_max_r")
        vsp_cl = _cluster_vec(volve_methods["VSP_KnownQ_ACI2D"], "well_max_r")

        for mname, wdict in volve_methods.items():
            mr = np.array([wdict[w]["well_max_r"] for w in VOLVE_10_WELLS])
            l0 = np.array([wdict[w]["well_L0"] for w in VOLVE_10_WELLS])
            lag = np.array([abs(wdict[w]["well_lag_ms"]) for w in VOLVE_10_WELLS])
            oob = np.array([wdict[w]["oob_growth_vs_obs"] for w in VOLVE_10_WELLS])
            fc = np.array([wdict[w]["deep_spec_centroid_hz"] for w in VOLVE_10_WELLS])
            sl = np.array([wdict[w]["deep_spec_slope_db_hz"] for w in VOLVE_10_WELLS])
            cl_r = _cluster_vec(wdict, "well_max_r")
            volve_summary[mname] = {
                "mean_max_r": float(np.mean(mr)),
                "median_max_r": float(np.median(mr)),
                "mean_L0": float(np.mean(l0)),
                "mean_abs_lag_ms": float(np.mean(lag)),
                "mean_oob_growth": float(np.mean(oob)),
                "max_oob_growth": float(np.max(oob)),
                "mean_deep_fc_hz": float(np.mean(fc)),
                "mean_deep_slope": float(np.mean(sl)),
                "vs_Uncomp_N10": paired_bootstrap_wilcoxon(mr, uncomp_r, n_boot=10000, seed=63001, higher_is_better=True),
                "vs_Uncomp_N8_exact": exact_cluster_sign_flip_pvalue(cl_r - uncomp_cl),
                "vs_SpecRatio_N10": paired_bootstrap_wilcoxon(mr, lsr_r, n_boot=10000, seed=63001, higher_is_better=True),
                "vs_VSP_N10": paired_bootstrap_wilcoxon(mr, vsp_r, n_boot=10000, seed=63001, higher_is_better=True),
                "vs_VSP_N8_exact": exact_cluster_sign_flip_pvalue(cl_r - vsp_cl),
            }

        volve_payload = {
            "wells": list(VOLVE_10_WELLS),
            "per_well": volve_methods,
            "summary": volve_summary,
            "q_pred_stats": q_pred_stats,
            "vsp_q_harm_mean": float(1.0 / np.mean(1.0 / wells_data["F-1"]["q_profile_vsp"])),
        }
        volve_path.write_text(json.dumps(volve_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4D. Interpretability, ERF, Attention Activity, and Latency/VRAM Profiling
    interp_path = RESULTS_DIR / "interpretability_eval.json"
    if not interp_path.exists():
        print("[Phase 4D] Running ERF, Attention Distance/Entropy, and Latency/VRAM Benchmarks...", flush=True)
        t1c_idx = [i for i, m in enumerate(id_metas) if m.get("test_regime") == "T1c_GasChimney_Colored"][:10]
        interp_res: Dict[str, object] = {}

        for arch in archs:
            rid = f"{arch}__N1200__spec8__joint__S{seeds[0]}"
            ckpt_p = Path(str(cfg["cache_dir"])) / "checkpoints" / f"{rid}.pt"
            model, _ = _load_trained_model(ckpt_p, device)

            # 1. Effective Receptive Field (ERF) for beta_hat at deep shadow center (t=180, x=64)
            erf_acc = np.zeros((256, 128), dtype=np.float64)
            for idx_s in t1c_idx:
                y = torch.from_numpy(id_arrs["D_obs"][idx_s : idx_s + 1]).to(device).requires_grad_(True)
                x_in = compute_multiband_features_torch(y, dt=dt, include_spectral=True)
                out = model(x_in)
                # Target: mean beta_hat in a 8x8 box around (t=180, x=64) (deep zone below typical chimney)
                target_val = out["beta_hat"][0, 176:184, 60:68].mean()
                grad_y = torch.autograd.grad(target_val, y)[0][0].detach().abs().cpu().numpy()
                erf_acc += grad_y / max(float(np.sum(grad_y)), 1e-12)
            erf_map = erf_acc / len(t1c_idx)
            sample_vis[f"erf_{arch}"] = erf_map.astype(np.float32)

            # Compute 50% and 90% ERF spatial/temporal radii around (180, 64) + shallow mass (t < 64)
            t_grid = np.arange(256, dtype=np.float64)[:, None]
            x_grid = np.arange(128, dtype=np.float64)[None, :]
            dt_abs = np.abs(t_grid - 180.0) * (dt * 1000.0)  # ms
            dx_abs = np.abs(x_grid - 64.0)  # traces
            w_flat = erf_map.ravel()
            w_flat = w_flat / max(float(np.sum(w_flat)), 1e-12)
            order_t = np.argsort(dt_abs.ravel())
            cdf_t = np.cumsum(w_flat[order_t])
            erf_t50_ms = float(dt_abs.ravel()[order_t[np.searchsorted(cdf_t, 0.50)]])
            erf_t90_ms = float(dt_abs.ravel()[order_t[np.searchsorted(cdf_t, 0.90)]])
            order_x = np.argsort(dx_abs.ravel())
            cdf_x = np.cumsum(w_flat[order_x])
            erf_x50_tr = float(dx_abs.ravel()[order_x[np.searchsorted(cdf_x, 0.50)]])
            erf_x90_tr = float(dx_abs.ravel()[order_x[np.searchsorted(cdf_x, 0.90)]])
            shallow_mass = float(np.sum(erf_map[:64, :]))
            far_flank_mass = float(np.sum(erf_map[:, :24]) + np.sum(erf_map[:, 104:]))

            # 2. Transformer Global Attention Span & Entropy (M3 & M4)
            attn_stats: Dict[str, object] = {}
            if arch in ("M3_PureGlobalViT", "M4_HybridConvTrans"):
                ent_layers, dt_span_layers, dx_span_layers, shallow_attn_layers = [], [], [], []
                attn_vis_map = None
                with torch.no_grad():
                    for k_i, idx_s in enumerate(t1c_idx):
                        y = torch.from_numpy(id_arrs["D_obs"][idx_s : idx_s + 1]).to(device)
                        x_in = compute_multiband_features_torch(y, dt=dt, include_spectral=True)
                        out = model(x_in, return_attn=True)
                        H, W = out["token_grid"]  # type: ignore[misc]
                        amaps = out["attn_maps"]  # list of (1, n_heads, N, N)
                        ty = torch.linspace(0.0, 1.0, H, device=device) * (256 * dt * 1000.0)
                        tx = torch.linspace(0.0, 1.0, W, device=device) * 128.0
                        gy, gx = torch.meshgrid(ty, tx, indexing="ij")
                        gy_f, gx_f = gy.reshape(-1), gx.reshape(-1)
                        dist_t = torch.abs(gy_f.unsqueeze(1) - gy_f.unsqueeze(0))  # (N, N) ms
                        dist_x = torch.abs(gx_f.unsqueeze(1) - gx_f.unsqueeze(0))  # (N, N) traces
                        shallow_toks = (gy_f <= 256.0).float()  # top 25% shallow tokens
                        deep_toks = (gy_f >= 512.0)  # bottom 50% deep queries

                        if k_i == 0:
                            ent_layers = [0.0] * len(amaps)
                            dt_span_layers = [0.0] * len(amaps)
                            dx_span_layers = [0.0] * len(amaps)
                            shallow_attn_layers = [0.0] * len(amaps)

                        for li, aw in enumerate(amaps):
                            aw_m = aw[0].mean(dim=0)  # (N, N) mean over heads
                            ent = -(aw_m * torch.log(aw_m.clamp_min(1e-9))).sum(dim=-1).mean().item()
                            ent_norm = ent / math.log(float(H * W))
                            ent_layers[li] += ent_norm / len(t1c_idx)
                            dt_span_layers[li] += float((aw_m * dist_t).sum(dim=-1).mean().item()) / len(t1c_idx)
                            dx_span_layers[li] += float((aw_m * dist_x).sum(dim=-1).mean().item()) / len(t1c_idx)
                            sh_mass = float((aw_m[deep_toks] * shallow_toks.unsqueeze(0)).sum(dim=-1).mean().item())
                            shallow_attn_layers[li] += sh_mass / len(t1c_idx)

                        if k_i == 0:
                            # Visualize last-layer attention from deep-center query token onto full (H, W) grid
                            q_idx = (int(0.70 * H)) * W + (W // 2)
                            attn_vis_map = amaps[-1][0].mean(dim=0)[q_idx].reshape(H, W).cpu().numpy()
                if attn_vis_map is not None:
                    sample_vis[f"attn_{arch}"] = attn_vis_map.astype(np.float32)
                attn_stats = {
                    "mean_norm_entropy": float(np.mean(ent_layers)),
                    "per_layer_norm_entropy": [float(v) for v in ent_layers],
                    "mean_vert_span_ms": float(np.mean(dt_span_layers)),
                    "max_layer_vert_span_ms": float(np.max(dt_span_layers)),
                    "mean_lat_span_traces": float(np.mean(dx_span_layers)),
                    "deep_to_shallow_attn_frac": float(np.mean(shallow_attn_layers)),
                    "per_layer_deep_to_shallow_frac": [float(v) for v in shallow_attn_layers],
                }

            # 3. GPU Inference Latency & Peak VRAM on (256, 128) and Volve (451, 132)
            bench = {}
            for tag, shape_hw in [("std_256x128", (256, 128)), ("volve_451x132", (451, 132))]:
                y_dum = torch.randn(1, shape_hw[0], shape_hw[1], device=device)
                x_dum = compute_multiband_features_torch(y_dum, dt=dt, include_spectral=True)
                with torch.no_grad():
                    for _ in range(5):
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            _ = model(x_dum)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats(device)
                    t_s = time.perf_counter()
                    n_it = 30
                    for _ in range(n_it):
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            _ = model(x_dum)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    lat_ms = (time.perf_counter() - t_s) * 1000.0 / n_it
                    vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
                bench[tag] = {"latency_ms": float(lat_ms), "peak_vram_mb": float(vram_mb)}

            interp_res[arch] = {
                "n_params": count_parameters(model),
                "erf_t50_ms": erf_t50_ms,
                "erf_t90_ms": erf_t90_ms,
                "erf_x50_traces": erf_x50_tr,
                "erf_x90_traces": erf_x90_tr,
                "erf_shallow_top25_mass": shallow_mass,
                "erf_far_flank_mass": far_flank_mass,
                "attn_stats": attn_stats,
                "inference_bench": bench,
            }

        interp_path.write_text(json.dumps(interp_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save sample visualizations
    np.savez(RESULTS_DIR / "sample_visualizations.npz", **sample_vis)

    # 4E. Assemble Master Summary & Pre-Registered Gate Verdicts (G0-G6)
    _compute_master_summary_and_gates(all_run_evals, cfg)


def _compute_master_summary_and_gates(all_run_evals: Dict[str, Dict[str, object]], cfg: Dict[str, object]) -> None:
    classical = json.loads((RESULTS_DIR / "classical_baselines.json").read_text(encoding="utf-8"))
    plugin = json.loads((RESULTS_DIR / "physics_plugin_eval.json").read_text(encoding="utf-8"))
    volve = json.loads((RESULTS_DIR / "volve10_eval.json").read_text(encoding="utf-8"))
    interp = json.loads((RESULTS_DIR / "interpretability_eval.json").read_text(encoding="utf-8"))

    archs: List[str] = list(cfg["models"]["architectures"])  # type: ignore[index]
    seeds: List[int] = [int(s) for s in cfg["training"]["seeds"]]  # type: ignore[index]
    n_boot = int(cfg["stats"]["bootstrap_iters"])  # type: ignore[index]
    b_seed = int(cfg["stats"]["bootstrap_seed"])  # type: ignore[index]

    def _collect_group(arch: str, n_tr: int, spec: str, tmode: str) -> List[Dict[str, object]]:
        out = []
        for sd in seeds:
            rid = f"{arch}__N{n_tr}__{spec}__{tmode}__S{sd}"
            if rid in all_run_evals:
                out.append(all_run_evals[rid])
        return out

    def _agg_across_seeds(runs: List[Dict[str, object]], split_key: str, regime: Optional[str] = None) -> Dict[str, float]:
        if not runs:
            return {}
        dicts = [
            (r[split_key]["overall"] if regime is None else r[split_key]["by_regime"][regime])  # type: ignore[index]
            for r in runs
        ]
        keys = [k for k in dicts[0].keys() if not k.endswith("_std") and k != "n_sections"]
        out: Dict[str, float] = {"n_seeds": float(len(runs))}
        for k in keys:
            vals = np.array([d[k] for d in dicts], dtype=np.float64)
            ok = np.isfinite(vals)
            out[k] = float(np.mean(vals[ok])) if np.any(ok) else float("nan")
            out[f"{k}_seed_std"] = float(np.std(vals[ok])) if np.any(ok) else float("nan")
        return out

    def _seed_mean_per_section(runs: List[Dict[str, object]], split_key: str, vec_key: str, regimes_filter: Optional[Tuple[str, ...]] = None) -> np.ndarray:
        mats = []
        regs = runs[0][split_key]["per_section_regime"]  # type: ignore[index]
        for r in runs:
            v = np.array([np.nan if x is None else float(x) for x in r[split_key][vec_key]], dtype=np.float64)  # type: ignore[index]
            mats.append(v)
        mean_v = np.nanmean(np.stack(mats, axis=0), axis=0)
        if regimes_filter is not None:
            mask = np.array([rg in regimes_filter for rg in regs], dtype=bool)
            return mean_v[mask]
        return mean_v

    # Paired stats: M4 & M3 vs M2_MultiScaleUNet & M1_LocalCNN across T1, T1c, Colored (T1b+c+d), OOD (T2a+T2b), T3a GSLS
    main_runs = {a: _collect_group(a, 1200, "spec8", "joint") for a in archs}

    paired_comparisons: Dict[str, object] = {}
    colored_regs = ("T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB")

    for cand in ("M4_HybridConvTrans", "M3_PureGlobalViT"):
        paired_comparisons[cand] = {}
        for ref in ("M2_MultiScaleUNet", "M1_LocalCNN"):
            comp: Dict[str, object] = {}
            for label, skey, rfilt in [
                ("T1_all", "test_id", None),
                ("T1a_white", "test_id", ("T1a_White_5_15dB",)),
                ("T1b_colored", "test_id", ("T1b_ColoredCorr_5_15dB",)),
                ("T1c_chimney", "test_id", ("T1c_GasChimney_Colored",)),
                ("T1d_severe", "test_id", ("T1d_SevereNoise_0_5dB",)),
                ("T1_colored_all90", "test_id", colored_regs),
                ("T2a_marmousi2", "test_ood_marmousi2", None),
                ("T2b_viking", "test_ood_viking", None),
                ("T3a_gsls", "test_zic_gsls", None),
                ("P1_ambiguity", "probe_p1_ambiguity", None),
            ]:
                c_snr = _seed_mean_per_section(main_runs[cand], skey, "per_section_snr", rfilt)
                r_snr = _seed_mean_per_section(main_runs[ref], skey, "per_section_snr", rfilt)
                c_b = _seed_mean_per_section(main_runs[cand], skey, "per_section_beta_rmse", rfilt)
                r_b = _seed_mean_per_section(main_runs[ref], skey, "per_section_beta_rmse", rfilt)
                c_ts = _seed_mean_per_section(main_runs[cand], skey, "per_section_tstar_rmse_ms", rfilt)
                r_ts = _seed_mean_per_section(main_runs[ref], skey, "per_section_tstar_rmse_ms", rfilt)
                comp[label] = {
                    "snr": paired_bootstrap_wilcoxon(c_snr, r_snr, n_boot=n_boot, seed=b_seed, higher_is_better=True),
                    "beta_rmse": paired_bootstrap_wilcoxon(c_b, r_b, n_boot=n_boot, seed=b_seed, higher_is_better=False),
                    "tstar_rmse_ms": paired_bootstrap_wilcoxon(c_ts, r_ts, n_boot=n_boot, seed=b_seed, higher_is_better=False),
                }
            # Combined OOD (Marmousi2 + Viking = 52 sections)
            c_ood_snr = np.concatenate([
                _seed_mean_per_section(main_runs[cand], "test_ood_marmousi2", "per_section_snr"),
                _seed_mean_per_section(main_runs[cand], "test_ood_viking", "per_section_snr"),
            ])
            r_ood_snr = np.concatenate([
                _seed_mean_per_section(main_runs[ref], "test_ood_marmousi2", "per_section_snr"),
                _seed_mean_per_section(main_runs[ref], "test_ood_viking", "per_section_snr"),
            ])
            c_ood_b = np.concatenate([
                _seed_mean_per_section(main_runs[cand], "test_ood_marmousi2", "per_section_beta_rmse"),
                _seed_mean_per_section(main_runs[cand], "test_ood_viking", "per_section_beta_rmse"),
            ])
            r_ood_b = np.concatenate([
                _seed_mean_per_section(main_runs[ref], "test_ood_marmousi2", "per_section_beta_rmse"),
                _seed_mean_per_section(main_runs[ref], "test_ood_viking", "per_section_beta_rmse"),
            ])
            comp["T2_OOD_combined52"] = {
                "snr": paired_bootstrap_wilcoxon(c_ood_snr, r_ood_snr, n_boot=n_boot, seed=b_seed, higher_is_better=True),
                "beta_rmse": paired_bootstrap_wilcoxon(c_ood_b, r_ood_b, n_boot=n_boot, seed=b_seed, higher_is_better=False),
            }
            paired_comparisons[cand][f"vs_{ref}"] = comp

    # Also M4 vs classical Oracle_TrueQ_ACI2D & SpecRatio_ACI2D on T1_colored_all90
    m4_col_snr = _seed_mean_per_section(main_runs["M4_HybridConvTrans"], "test_id", "per_section_snr", colored_regs)
    regs_id = classical["test_id"]["SpecRatio_ACI2D"]["per_section_regime"]
    col_mask = np.array([rg in colored_regs for rg in regs_id], dtype=bool)
    lsr_col_snr = np.array(classical["test_id"]["SpecRatio_ACI2D"]["per_section_snr"])[col_mask]
    ora_col_snr = np.array(classical["test_id"]["Oracle_TrueQ_ACI2D"]["per_section_snr"])[col_mask]
    paired_comparisons["M4_vs_classical_T1_colored90"] = {
        "vs_SpecRatio_ACI2D": paired_bootstrap_wilcoxon(m4_col_snr, lsr_col_snr, n_boot=n_boot, seed=b_seed, higher_is_better=True),
        "vs_Oracle_TrueQ_ACI2D": paired_bootstrap_wilcoxon(m4_col_snr, ora_col_snr, n_boot=n_boot, seed=b_seed, higher_is_better=True),
    }

    # Data-scale aggregation
    scale_summary: Dict[str, Dict[str, object]] = {}
    for n_tr in (60, 240, 1200):
        scale_summary[f"N{n_tr}"] = {}
        for arch in archs:
            runs = _collect_group(arch, n_tr, "spec8", "joint")
            scale_summary[f"N{n_tr}"][arch] = {
                "test_id": _agg_across_seeds(runs, "test_id"),
                "test_id_T1c": _agg_across_seeds(runs, "test_id", "T1c_GasChimney_Colored"),
                "test_ood_marmousi2": _agg_across_seeds(runs, "test_ood_marmousi2"),
                "test_ood_viking": _agg_across_seeds(runs, "test_ood_viking"),
                "test_zic_gsls": _agg_across_seeds(runs, "test_zic_gsls"),
                "probe_p1_ambiguity": _agg_across_seeds(runs, "probe_p1_ambiguity"),
            }

    # Ablations aggregation
    ablation_summary: Dict[str, object] = {}
    for arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans"):
        ablation_summary[arch] = {
            "spec8_joint": {
                "test_id": _agg_across_seeds(_collect_group(arch, 1200, "spec8", "joint"), "test_id"),
                "test_ood_marmousi2": _agg_across_seeds(_collect_group(arch, 1200, "spec8", "joint"), "test_ood_marmousi2"),
                "test_zic_gsls": _agg_across_seeds(_collect_group(arch, 1200, "spec8", "joint"), "test_zic_gsls"),
            },
            "raw3_joint": {
                "test_id": _agg_across_seeds(_collect_group(arch, 1200, "raw3", "joint"), "test_id"),
                "test_ood_marmousi2": _agg_across_seeds(_collect_group(arch, 1200, "raw3", "joint"), "test_ood_marmousi2"),
                "test_zic_gsls": _agg_across_seeds(_collect_group(arch, 1200, "raw3", "joint"), "test_zic_gsls"),
            },
            "spec8_q_only_S61001": all_run_evals.get(f"{arch}__N1200__spec8__q_only__S{seeds[0]}", {}).get("test_id", {}).get("overall", {}),  # type: ignore[union-attr]
            "spec8_d_only_S61001": all_run_evals.get(f"{arch}__N1200__spec8__d_only__S{seeds[0]}", {}).get("test_id", {}).get("overall", {}),  # type: ignore[union-attr]
        }

    # Evaluate Pre-Registered Gates G1-G6 strictly according to PLAN_ZH.md
    def _best_tf_g1(cand: str) -> bool:
        c2 = paired_comparisons[cand]["vs_M2_MultiScaleUNet"]  # type: ignore[index]
        c1 = paired_comparisons[cand]["vs_M1_LocalCNN"]  # type: ignore[index]
        checks = []
        for lbl in ("T1_all", "T1c_chimney"):
            for mkey in ("beta_rmse", "tstar_rmse_ms"):
                for cmp_d in (c2[lbl][mkey], c1[lbl][mkey]):
                    checks.append((cmp_d["ci95_hi"] < 0.0) and (cmp_d["p_wilcoxon"] < 0.05))
        return all(checks)

    g1_m4 = _best_tf_g1("M4_HybridConvTrans")
    g1_m3 = _best_tf_g1("M3_PureGlobalViT")
    g1_pass = bool(g1_m4 or g1_m3)

    m4_c2_col = paired_comparisons["M4_HybridConvTrans"]["vs_M2_MultiScaleUNet"]["T1_colored_all90"]["snr"]  # type: ignore[index]
    m4_c1_col = paired_comparisons["M4_HybridConvTrans"]["vs_M1_LocalCNN"]["T1_colored_all90"]["snr"]  # type: ignore[index]
    m4_cl = paired_comparisons["M4_vs_classical_T1_colored90"]  # type: ignore[index]
    m4_id_ov = scale_summary["N1200"]["M4_HybridConvTrans"]["test_id"]  # type: ignore[index]
    m2_id_ov = scale_summary["N1200"]["M2_MultiScaleUNet"]["test_id"]  # type: ignore[index]
    g2_pass = bool(
        (m4_c2_col["ci95_lo"] > 0.0 and m4_c2_col["p_wilcoxon"] < 0.05)
        and (m4_c1_col["ci95_lo"] > 0.0 and m4_c1_col["p_wilcoxon"] < 0.05)
        and (m4_cl["vs_SpecRatio_ACI2D"]["mean_delta"] > 0.0)
        and (m4_cl["vs_Oracle_TrueQ_ACI2D"]["mean_delta"] > 0.0)
        and (m4_id_ov["abs_lag_ms_p95"] <= m2_id_ov["abs_lag_ms_p95"] + 0.5)
        and (m4_id_ov["deep_oob_ratio"] < 0.05)
    )

    # G3: Delta(M4 - M2) strictly widens from N=60 to N=1200 on BOTH SNR and -beta_RMSE
    d_snr_60 = scale_summary["N60"]["M4_HybridConvTrans"]["test_id"]["snr_full"] - scale_summary["N60"]["M2_MultiScaleUNet"]["test_id"]["snr_full"]  # type: ignore[index]
    d_snr_1200 = scale_summary["N1200"]["M4_HybridConvTrans"]["test_id"]["snr_full"] - scale_summary["N1200"]["M2_MultiScaleUNet"]["test_id"]["snr_full"]  # type: ignore[index]
    d_b_60 = -(scale_summary["N60"]["M4_HybridConvTrans"]["test_id"]["beta_rmse"] - scale_summary["N60"]["M2_MultiScaleUNet"]["test_id"]["beta_rmse"])  # type: ignore[index]
    d_b_1200 = -(scale_summary["N1200"]["M4_HybridConvTrans"]["test_id"]["beta_rmse"] - scale_summary["N1200"]["M2_MultiScaleUNet"]["test_id"]["beta_rmse"])  # type: ignore[index]
    g3_pass = bool((d_snr_1200 > d_snr_60) and (d_b_1200 > d_b_60))

    # G4: Unseen Real-Geology OOD combined 52 sections
    ood_c2 = paired_comparisons["M4_HybridConvTrans"]["vs_M2_MultiScaleUNet"]["T2_OOD_combined52"]  # type: ignore[index]
    ood_c1 = paired_comparisons["M4_HybridConvTrans"]["vs_M1_LocalCNN"]["T2_OOD_combined52"]  # type: ignore[index]
    lsr_ood_snr = (20 * classical["test_ood_marmousi2"]["SpecRatio_ACI2D"]["overall"]["snr_full"] + 32 * classical["test_ood_viking"]["SpecRatio_ACI2D"]["overall"]["snr_full"]) / 52.0
    m4_ood_snr = (20 * scale_summary["N1200"]["M4_HybridConvTrans"]["test_ood_marmousi2"]["snr_full"] + 32 * scale_summary["N1200"]["M4_HybridConvTrans"]["test_ood_viking"]["snr_full"]) / 52.0  # type: ignore[index]
    lsr_ood_b = (20 * classical["test_ood_marmousi2"]["SpecRatio_ACI2D"]["overall"]["beta_rmse"] + 32 * classical["test_ood_viking"]["SpecRatio_ACI2D"]["overall"]["beta_rmse"]) / 52.0
    m4_ood_b = (20 * scale_summary["N1200"]["M4_HybridConvTrans"]["test_ood_marmousi2"]["beta_rmse"] + 32 * scale_summary["N1200"]["M4_HybridConvTrans"]["test_ood_viking"]["beta_rmse"]) / 52.0  # type: ignore[index]
    g4_pass = bool(
        (ood_c2["snr"]["mean_delta"] > 0.0 and ood_c2["beta_rmse"]["mean_delta"] < 0.0)
        and (ood_c1["snr"]["mean_delta"] > 0.0 and ood_c1["beta_rmse"]["mean_delta"] < 0.0)
        and (m4_ood_snr > lsr_ood_snr and m4_ood_b < lsr_ood_b)
    )

    # G5: Zero-Inverse-Crime T3a GSLS
    gsls_c2 = paired_comparisons["M4_HybridConvTrans"]["vs_M2_MultiScaleUNet"]["T3a_gsls"]  # type: ignore[index]
    m4_gsls = scale_summary["N1200"]["M4_HybridConvTrans"]["test_zic_gsls"]  # type: ignore[index]
    lsr_gsls = classical["test_zic_gsls"]["SpecRatio_ACI2D"]["overall"]
    g5_pass = bool(
        (gsls_c2["snr"]["mean_delta"] > 0.0 and gsls_c2["beta_rmse"]["mean_delta"] < 0.0)
        and (m4_gsls["snr_full"] > lsr_gsls["snr_full"] and m4_gsls["beta_rmse"] < lsr_gsls["beta_rmse"])
    )

    # G6: Volve 10 Real Wells (M4_HybridConvTrans_Qhat_ACI2D safety + vs Uncomp)
    v_m4 = volve["summary"]["M4_HybridConvTrans_Qhat_ACI2D"]
    g6_pass = bool(
        (v_m4["mean_oob_growth"] < 2.0)
        and (v_m4["max_oob_growth"] < 3.0)
        and (v_m4["vs_Uncomp_N10"]["mean_delta"] > 0.0)
        and (v_m4["vs_Uncomp_N10"]["p_ttest"] < 0.05)
    )

    gates = {
        "G1_Q_Inversion_Core": {
            "status": "PASS" if g1_pass else "FAIL",
            "M4_all_subchecks": g1_m4,
            "M3_all_subchecks": g1_m3,
            "M4_vs_M2_T1_beta_rmse": paired_comparisons["M4_HybridConvTrans"]["vs_M2_MultiScaleUNet"]["T1_all"]["beta_rmse"],  # type: ignore[index]
            "M4_vs_M2_T1c_beta_rmse": paired_comparisons["M4_HybridConvTrans"]["vs_M2_MultiScaleUNet"]["T1c_chimney"]["beta_rmse"],  # type: ignore[index]
            "M4_vs_M2_T1_tstar_ms": paired_comparisons["M4_HybridConvTrans"]["vs_M2_MultiScaleUNet"]["T1_all"]["tstar_rmse_ms"],  # type: ignore[index]
            "M4_vs_M2_T1c_tstar_ms": paired_comparisons["M4_HybridConvTrans"]["vs_M2_MultiScaleUNet"]["T1c_chimney"]["tstar_rmse_ms"],  # type: ignore[index]
        },
        "G2_ColoredNoise_Compensation_Core": {
            "status": "PASS" if g2_pass else "FAIL",
            "M4_vs_M2_colored90_snr": m4_c2_col,
            "M4_vs_M1_colored90_snr": m4_c1_col,
            "M4_vs_SpecRatio_colored90_snr": m4_cl["vs_SpecRatio_ACI2D"],
            "M4_vs_Oracle_colored90_snr": m4_cl["vs_Oracle_TrueQ_ACI2D"],
            "M4_abs_lag_p95_ms": m4_id_ov["abs_lag_ms_p95"],
            "M4_deep_oob": m4_id_ov["deep_oob_ratio"],
        },
        "G3_DataScale_Crossover": {
            "status": "PASS" if g3_pass else "FAIL",
            "delta_snr_M4_minus_M2_N60": float(d_snr_60),
            "delta_snr_M4_minus_M2_N1200": float(d_snr_1200),
            "delta_neg_beta_rmse_M4_minus_M2_N60": float(d_b_60),
            "delta_neg_beta_rmse_M4_minus_M2_N1200": float(d_b_1200),
        },
        "G4_OOD_RealGeology_ZeroShot": {
            "status": "PASS" if g4_pass else "FAIL",
            "M4_vs_M2_OOD52": ood_c2,
            "M4_vs_M1_OOD52": ood_c1,
            "M4_OOD52_snr": float(m4_ood_snr),
            "SpecRatio_OOD52_snr": float(lsr_ood_snr),
            "M4_OOD52_beta_rmse": float(m4_ood_b),
            "SpecRatio_OOD52_beta_rmse": float(lsr_ood_b),
        },
        "G5_ZIC_GSLS_Robustness": {
            "status": "PASS" if g5_pass else "FAIL",
            "M4_vs_M2_GSLS30": gsls_c2,
            "M4_GSLS30_snr": float(m4_gsls["snr_full"]),
            "SpecRatio_GSLS30_snr": float(lsr_gsls["snr_full"]),
            "M4_GSLS30_beta_rmse": float(m4_gsls["beta_rmse"]),
            "SpecRatio_GSLS30_beta_rmse": float(lsr_gsls["beta_rmse"]),
        },
        "G6_Volve10_RealField": {
            "status": "PASS" if g6_pass else "FAIL",
            "M4_Qhat_ACI2D_mean_max_r": v_m4["mean_max_r"],
            "M4_Qhat_ACI2D_mean_L0": v_m4["mean_L0"],
            "M4_Qhat_ACI2D_mean_oob": v_m4["mean_oob_growth"],
            "M4_Qhat_ACI2D_max_oob": v_m4["max_oob_growth"],
            "M4_vs_Uncomp_N10": v_m4["vs_Uncomp_N10"],
            "M4_vs_VSP_N10": v_m4["vs_VSP_N10"],
        },
    }

    # Main 1200 summary across all regimes for easy report export
    main_1200_detail: Dict[str, object] = {}
    for arch in archs:
        runs = main_runs[arch]
        main_1200_detail[arch] = {
            "test_id_overall": _agg_across_seeds(runs, "test_id"),
            "test_id_by_regime": {
                reg: _agg_across_seeds(runs, "test_id", reg)
                for reg in ("T1a_White_5_15dB", "T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB")
            },
            "test_ood_marmousi2_overall": _agg_across_seeds(runs, "test_ood_marmousi2"),
            "test_ood_marmousi2_by_regime": {
                reg: _agg_across_seeds(runs, "test_ood_marmousi2", reg)
                for reg in ("T2a_Marmousi2_White", "T2a_Marmousi2_ColoredCoh")
            },
            "test_ood_viking_overall": _agg_across_seeds(runs, "test_ood_viking"),
            "test_ood_viking_by_regime": {
                reg: _agg_across_seeds(runs, "test_ood_viking", reg)
                for reg in ("T2b_Viking_White", "T2b_Viking_ColoredCorr")
            },
            "test_zic_gsls_overall": _agg_across_seeds(runs, "test_zic_gsls"),
            "test_zic_gsls_by_regime": {
                reg: _agg_across_seeds(runs, "test_zic_gsls", reg)
                for reg in ("T3a_GSLS_Procedural", "T3a_GSLS_RealGeo")
            },
            "probe_p1_overall": _agg_across_seeds(runs, "probe_p1_ambiguity"),
            "probe_p1_by_arm": {
                arm: _agg_across_seeds(runs, "probe_p1_ambiguity", arm)
                for arm in ("LowF0_HighQ", "HighF0_LowQ")
            },
            "test_zic_volve_c4a_direct": _aggregate_metrics([r["test_zic_volve_c4a_direct"] for r in runs]),  # type: ignore[misc]
            "test_zic_volve_c4a_plugin": _aggregate_metrics([r["test_zic_volve_c4a_plugin_aci2d"] for r in runs]),  # type: ignore[misc]
        }

    master = {
        "experiment_id": str(cfg["experiment_id"]),
        "gates": gates,
        "main_1200_detail": main_1200_detail,
        "paired_comparisons": paired_comparisons,
        "scale_summary": scale_summary,
        "ablation_summary": ablation_summary,
        "plugin_summary": plugin,
        "interpretability": interp,
    }
    (RESULTS_DIR / "eval_all_summary.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Phase 4] Saved eval_all_summary.json! Gate Verdicts:", flush=True)
    for gk, gv in gates.items():
        print(f"   {gk:36s}: {gv['status']}", flush=True)


def main() -> None:
    cfg = load_config()
    print("[Phase 1] Generating / verifying multi-survey & OOD/ZIC datasets on D drive...", flush=True)
    t0 = time.perf_counter()
    manifest = generate_all_datasets(cfg, force=False)
    print(f"[Phase 1] Ready in {time.perf_counter() - t0:.1f}s -> {len(manifest)} dataset splits.", flush=True)

    run_classical_baselines(manifest, cfg)
    train_summaries = run_training_suite(manifest, cfg)
    run_all_evaluations(manifest, train_summaries, cfg)


if __name__ == "__main__":
    main()
