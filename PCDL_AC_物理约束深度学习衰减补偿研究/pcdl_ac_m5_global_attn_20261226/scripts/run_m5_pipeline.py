"""Staged CLI Orchestrator for M5 Controlled Global Self-Attention Experiments.

Stages (executed explicitly one stage at a time — never runs training implicitly):
- prepare-data : Build Train(1200)/Val(120)/OrigT1(120)/Dev(240), check parity vs baseline & zero leakage.
- m50-repro    : Train M2 & M4 x seeds 61001..61003 (6 runs), evaluate on Orig T1, check repro tolerances.
- m51-dev      : Train M5-G & M5-L x seeds 61001..61003 (+6 runs), evaluate M2/M4/M5-G/M5-L on Dev(240),
                 check dev screening rule & run 2,000-trial joint power simulation for N_confirm.
- m51-confirm  : Train M2/M5-G/M5-L x seeds 62001..62005 (15 runs), lock all 15 checkpoints,
                 ONLY THEN generate confirm_{N} (seed 2026122702), check zero leakage, evaluate once & adjudicate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from m5_config import M5_ROOT, load_m5_config
from m5_datasets import generate_m5_confirm_dataset, generate_m5_pre_confirm_datasets
from m5_stats import (
    count_seeds_simultaneously_improved,
    evaluate_m5_confirmation_verdicts,
    paired_mother_model_analysis,
    simulate_confirm_sample_size_power,
)
from m5_train import evaluate_checkpoint_on_split, train_m5_single_run

RESULTS_DIR = M5_ROOT / "results"


def _run_id(stage: str, arch: str, seed: int) -> str:
    return f"{stage}__{arch}__S{seed}"


def stage_prepare_data(cfg: Dict[str, Any], force: bool = False) -> None:
    manifest = generate_m5_pre_confirm_datasets(cfg, force=force)
    out_p = RESULTS_DIR / "data_manifest_pre_confirm.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[prepare-data] Ready. Leakage passed={manifest['leakage_check']['passed']}. Saved {out_p}")


def stage_m50_repro(cfg: Dict[str, Any]) -> None:
    manifest = generate_m5_pre_confirm_datasets(cfg, force=False)
    cache_ckpt = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m50_repro"
    runs_dir = RESULTS_DIR / "train_runs"
    eval_dir = RESULTS_DIR / "eval_runs"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_npz = Path(manifest["splits"]["train"])
    val_npz = Path(manifest["splits"]["val"])
    t1_npz = Path(manifest["splits"]["orig_t1"])
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["repro_and_dev_seeds"]]
    archs = list(cfg["models"]["repro_architectures"])

    summaries: List[Dict[str, Any]] = []
    eval_rows_by_arch: Dict[str, List[Dict[str, Any]]] = {a: [] for a in archs}
    seed_means: Dict[str, List[Dict[str, float]]] = {a: [] for a in archs}

    for arch in archs:
        for sd in seeds:
            rid = _run_id("m50", arch, sd)
            ckpt_p = cache_ckpt / f"{rid}.pt"
            log_p = runs_dir / f"{rid}.json"
            print(f"[m50-repro] Training {rid} ...", flush=True)
            s = train_m5_single_run(rid, arch, train_npz, val_npz, ckpt_p, log_p, cfg, seed=sd)
            summaries.append(s)

            ep = eval_dir / f"{rid}__orig_t1.json"
            if ep.exists():
                ev = json.loads(ep.read_text(encoding="utf-8"))
            else:
                ev = evaluate_checkpoint_on_split(ckpt_p, t1_npz, dt=dt)
                ep.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
            eval_rows_by_arch[arch].extend(ev["per_section"])
            seed_means[arch].append({
                "seed": sd,
                "beta_rmse": float(ev["overall"]["beta_rmse"]),
                "snr_full": float(ev["overall"]["snr_full"]),
            })

    hist = cfg["baseline_reference"]["historical_t1_120"]
    tol = cfg["baseline_reference"]["repro_tolerance"]
    repro_checks: Dict[str, Any] = {}
    all_within_tol = True
    for arch in archs:
        b_mean = float(np.mean([r["beta_rmse"] for r in seed_means[arch]]))
        s_mean = float(np.mean([r["snr_full"] for r in seed_means[arch]]))
        hb = float(hist[arch]["beta_rmse"])
        hs = float(hist[arch]["snr_full_db"])
        db = b_mean - hb
        ds = s_mean - hs
        ok = (abs(db) <= float(tol["max_abs_delta_beta_rmse"])) and (abs(ds) <= float(tol["max_abs_delta_snr_db"]))
        if not ok:
            all_within_tol = False
        repro_checks[arch] = {
            "seed_means": seed_means[arch],
            "repro_beta_rmse_mean": b_mean,
            "hist_beta_rmse": hb,
            "delta_beta_rmse": db,
            "repro_snr_full_mean": s_mean,
            "hist_snr_full_db": hs,
            "delta_snr_db": ds,
            "within_tolerance": ok,
        }

    report = {
        "stage": "m50_repro",
        "all_within_tolerance": all_within_tol,
        "tolerance": tol,
        "checks": repro_checks,
        "train_summaries": [{k: v for k, v in s.items() if k != "history"} for s in summaries],
    }
    out_p = RESULTS_DIR / "m50_repro_summary.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m50-repro] Saved {out_p} | all_within_tolerance={all_within_tol}")
    if not all_within_tol:
        raise RuntimeError(
            "M5.0 reproduction exceeded tolerance line (|Δβ|>0.0100 or |ΔSNR|>0.10 dB). "
            "Investigate input/norm/ckpt/precision/eval before proceeding to M5.1!"
        )


def stage_m51_dev(cfg: Dict[str, Any]) -> None:
    manifest = generate_m5_pre_confirm_datasets(cfg, force=False)
    repro_p = RESULTS_DIR / "m50_repro_summary.json"
    if not repro_p.exists():
        raise FileNotFoundError("Run --stage m50-repro before --stage m51-dev")

    cache_root = Path(str(cfg["resolved_cache_dir"])) / "checkpoints"
    runs_dir = RESULTS_DIR / "train_runs"
    eval_dir = RESULTS_DIR / "eval_runs"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_npz = Path(manifest["splits"]["train"])
    val_npz = Path(manifest["splits"]["val"])
    dev_npz = Path(manifest["splits"]["dev"])
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["repro_and_dev_seeds"]]
    dev_archs = list(cfg["models"]["dev_architectures"])
    all_eval_archs = list(cfg["models"]["repro_architectures"]) + dev_archs

    # 1. Train M5-G and M5-L (6 runs)
    dev_summaries: List[Dict[str, Any]] = []
    for arch in dev_archs:
        for sd in seeds:
            rid = _run_id("m51dev", arch, sd)
            ckpt_p = cache_root / "m51_dev" / f"{rid}.pt"
            log_p = runs_dir / f"{rid}.json"
            print(f"[m51-dev] Training {rid} ...", flush=True)
            s = train_m5_single_run(rid, arch, train_npz, val_npz, ckpt_p, log_p, cfg, seed=sd)
            dev_summaries.append(s)

    # 2. Evaluate M2, M4 (reused from M5.0), M5-G, M5-L on new dev_240
    dev_rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in all_eval_archs}
    for arch in all_eval_archs:
        is_repro = arch in cfg["models"]["repro_architectures"]
        for sd in seeds:
            stage_tag = "m50" if is_repro else "m51dev"
            sub_dir = "m50_repro" if is_repro else "m51_dev"
            rid = _run_id(stage_tag, arch, sd)
            ckpt_p = cache_root / sub_dir / f"{rid}.pt"
            ep = eval_dir / f"{rid}__dev_240.json"
            if ep.exists():
                ev = json.loads(ep.read_text(encoding="utf-8"))
            else:
                ev = evaluate_checkpoint_on_split(ckpt_p, dev_npz, dt=dt)
                ep.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
            dev_rows[arch].extend(ev["per_section"])

    # 3. Screening gate (Section 4 Step 2)
    st = cfg["stats"]
    an_beta = paired_mother_model_analysis(
        dev_rows["M5_GlobalAttnUNet"], dev_rows["M2_MultiScaleUNet"],
        "beta_rmse", False, n_boot=int(st["bootstrap_iters"]), seed=int(st["bootstrap_seed"]),
    )
    an_snr = paired_mother_model_analysis(
        dev_rows["M5_GlobalAttnUNet"], dev_rows["M2_MultiScaleUNet"],
        "snr_full", True, n_boot=int(st["bootstrap_iters"]), seed=int(st["bootstrap_seed"]) + 1,
    )
    an_gl_beta = paired_mother_model_analysis(
        dev_rows["M5_GlobalAttnUNet"], dev_rows["M5_LocalAttnUNet"],
        "beta_rmse", False, n_boot=int(st["bootstrap_iters"]), seed=int(st["bootstrap_seed"]) + 2,
    )
    an_gl_snr = paired_mother_model_analysis(
        dev_rows["M5_GlobalAttnUNet"], dev_rows["M5_LocalAttnUNet"],
        "snr_full", True, n_boot=int(st["bootstrap_iters"]), seed=int(st["bootstrap_seed"]) + 3,
    )

    min_sd = int(st["min_dev_seeds_each_metric"])
    beta_screen_ok = (an_beta["overall"]["mean_delta"] < 0.0) and (an_beta["n_seeds_improved"] >= min_sd)
    snr_screen_ok = (an_snr["overall"]["mean_delta"] > 0.0) and (an_snr["n_seeds_improved"] >= min_sd)
    screen_pass = bool(beta_screen_ok and snr_screen_ok)

    # 4. Empirical power simulation (Section 4 Step 3)
    power = simulate_confirm_sample_size_power(
        dev_rows["M5_GlobalAttnUNet"],
        dev_rows["M2_MultiScaleUNet"],
        candidate_sizes=cfg["dataset_splits"]["confirm_candidate_sizes"],
        target_delta_beta=float(st["power_target_delta_beta"]),
        target_delta_snr=float(st["power_target_delta_snr_db"]),
        n_trials=int(st["power_sim_trials"]),
        n_inner_boot=int(st["power_sim_inner_boot"]),
        min_joint_pass_rate=float(st["power_min_joint_pass_rate"]),
        alpha=float(st["alpha"]),
        seed=int(st["power_sim_seed"]),
    )

    report = {
        "stage": "m51_dev",
        "screen_pass": screen_pass,
        "beta_screen_ok": beta_screen_ok,
        "snr_screen_ok": snr_screen_ok,
        "G_vs_M2_beta": {k: v for k, v in an_beta.items() if k != "per_mother_delta"},
        "G_vs_M2_snr": {k: v for k, v in an_snr.items() if k != "per_mother_delta"},
        "G_vs_M2_simultaneous": count_seeds_simultaneously_improved(an_beta, an_snr),
        "G_vs_L_beta": {k: v for k, v in an_gl_beta.items() if k != "per_mother_delta"},
        "G_vs_L_snr": {k: v for k, v in an_gl_snr.items() if k != "per_mother_delta"},
        "power_simulation": power,
        "train_summaries": [{k: v for k, v in s.items() if k != "history"} for s in dev_summaries],
    }
    out_p = RESULTS_DIR / "m51_dev_summary.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m51-dev] Saved {out_p} | screen_pass={screen_pass} | power_decision={power['decision']}")


def stage_m51_confirm(cfg: Dict[str, Any], n_confirm: int) -> None:
    manifest = generate_m5_pre_confirm_datasets(cfg, force=False)
    cache_ckpt = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m51_confirm"
    runs_dir = RESULTS_DIR / "train_runs"
    eval_dir = RESULTS_DIR / "eval_runs"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_npz = Path(manifest["splits"]["train"])
    val_npz = Path(manifest["splits"]["val"])
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["confirm_seeds"]]
    archs = list(cfg["models"]["confirm_architectures"])

    # 1. Train & lock ALL 15 confirmation checkpoints BEFORE generating confirm_{N}
    ckpt_list: List[Path] = []
    summaries: List[Dict[str, Any]] = []
    for arch in archs:
        for sd in seeds:
            rid = _run_id("m51conf", arch, sd)
            ckpt_p = cache_ckpt / f"{rid}.pt"
            log_p = runs_dir / f"{rid}.json"
            print(f"[m51-confirm] Training {rid} ...", flush=True)
            s = train_m5_single_run(rid, arch, train_npz, val_npz, ckpt_p, log_p, cfg, seed=sd)
            summaries.append(s)
            ckpt_list.append(ckpt_p)

    # 2. Only now generate locked confirmation set & check zero leakage across all 5 splits
    manifest = generate_m5_confirm_dataset(cfg, n_confirm=n_confirm, required_checkpoints=ckpt_list, force=False)
    conf_key = f"confirm_{int(n_confirm)}"
    conf_npz = Path(manifest["splits"][conf_key])

    # 3. One-shot evaluation of all 15 checkpoints on confirm_{N}
    conf_rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in archs}
    for arch in archs:
        for sd in seeds:
            rid = _run_id("m51conf", arch, sd)
            ckpt_p = cache_ckpt / f"{rid}.pt"
            ep = eval_dir / f"{rid}__{conf_key}.json"
            if ep.exists():
                ev = json.loads(ep.read_text(encoding="utf-8"))
            else:
                ev = evaluate_checkpoint_on_split(ckpt_p, conf_npz, dt=dt)
                ep.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
            conf_rows[arch].extend(ev["per_section"])

    # 4. Pre-registered Section 5 adjudication
    verdict = evaluate_m5_confirmation_verdicts(
        rows_g=conf_rows["M5_GlobalAttnUNet"],
        rows_m2=conf_rows["M2_MultiScaleUNet"],
        rows_l=conf_rows["M5_LocalAttnUNet"],
        cfg=cfg,
    )
    report = {
        "stage": "m51_confirm",
        "n_confirm": int(n_confirm),
        "confirm_split": conf_key,
        "leakage_check_with_confirm": manifest.get("leakage_check_with_confirm"),
        "adjudication": verdict,
        "train_summaries": [{k: v for k, v in s.items() if k != "history"} for s in summaries],
    }
    out_p = RESULTS_DIR / f"m51_confirm_{int(n_confirm)}_summary.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m51-confirm] Saved {out_p} | verdicts={verdict['verdicts']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="M5 Controlled Bottleneck Global Self-Attention Pipeline")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["prepare-data", "m50-repro", "m51-dev", "m51-confirm"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--n-confirm", type=int, default=480, help="Locked confirmation sample size (480, 720, or 960).")
    parser.add_argument("--force-data", action="store_true", help="Force regenerate pre-confirm splits.")
    args = parser.parse_args()

    cfg = load_m5_config()
    if args.stage == "prepare-data":
        stage_prepare_data(cfg, force=args.force_data)
    elif args.stage == "m50-repro":
        stage_m50_repro(cfg)
    elif args.stage == "m51-dev":
        stage_m51_dev(cfg)
    elif args.stage == "m51-confirm":
        stage_m51_confirm(cfg, n_confirm=args.n_confirm)


if __name__ == "__main__":
    main()
