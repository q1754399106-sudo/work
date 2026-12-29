"""Staged CLI Orchestrator for M5.2 Decoupled Bottleneck Attention Bypass Experiments.

Stages:
- prepare-refs : Verify shared Train/Val/OrigT1/Dev SHA-256, confirm_* untouched, sync M5.0/M5.1 ref evals.
- m52-dev      : Train M52_QOnly_G, M52_QOnly_L, M52_ZeroGate_G, M52_SharedParallel_G x 3 seeds (12 runs),
                 evaluate on dev_240, run pre-registered screening, stepwise marginal attribution & power sim.
- m52-confirm  : Train M2, winning M52_*_G, matched M52_*_L x 5 new seeds (15 runs), lock all 15 checkpoints,
                 ONLY THEN generate confirm_{N} (seed 2026122702), check 5-split leakage & adjudicate C1-C3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from m52_config import M52_ROOT, load_m52_config
from m52_datasets import generate_m52_confirm_dataset, verify_and_sync_m52_refs
from m52_stats import (
    count_seeds_simultaneously_improved,
    evaluate_m52_confirmation_verdicts,
    paired_mother_model_analysis,
    select_m52_dev_winner,
    simulate_confirm_sample_size_power,
)
from m52_train import evaluate_checkpoint_on_split, train_m52_single_run

RESULTS_DIR = M52_ROOT / "results"


def _run_id(stage: str, arch: str, seed: int) -> str:
    return f"{stage}__{arch}__S{seed}"


def _load_ref_rows(manifest: Dict[str, Any], arch: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in manifest["upstream_m51_refs"][arch]:
        ev = json.loads((M52_ROOT / item["eval_json"]).read_text(encoding="utf-8"))
        rows.extend(ev["per_section"])
    return rows


def stage_prepare_refs(cfg: Dict[str, Any]) -> None:
    manifest = verify_and_sync_m52_refs(cfg)
    print(
        f"[prepare-refs] Verified 4 shared splits (leakage passed={manifest['leakage_check']['passed']}), "
        f"confirm_untouched={manifest['confirm_untouched_verified']}, synced 4 upstream M5.0/M5.1 archs."
    )


def stage_m52_dev(cfg: Dict[str, Any]) -> None:
    ref_p = RESULTS_DIR / "m52_refs_manifest.json"
    manifest = json.loads(ref_p.read_text(encoding="utf-8")) if ref_p.exists() else verify_and_sync_m52_refs(cfg)

    cache_root = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m52_dev"
    runs_dir = RESULTS_DIR / "train_runs"
    eval_dir = RESULTS_DIR / "eval_runs"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_npz = Path(manifest["splits"]["train"])
    val_npz = Path(manifest["splits"]["val"])
    dev_npz = Path(manifest["splits"]["dev"])
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["dev_seeds"]]
    dev_archs = list(cfg["models"]["dev_architectures"])

    # 1. Train all 4 M5.2 architectures x 3 seeds (12 runs, resumable)
    dev_summaries: List[Dict[str, Any]] = []
    dev_rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in dev_archs}
    for arch in dev_archs:
        for sd in seeds:
            rid = _run_id("m52dev", arch, sd)
            ckpt_p = cache_root / f"{rid}.pt"
            log_p = runs_dir / f"{rid}.json"
            print(f"[m52-dev] Training {rid} ...", flush=True)
            s = train_m52_single_run(rid, arch, train_npz, val_npz, ckpt_p, log_p, cfg, seed=sd)
            dev_summaries.append(s)

            ep = eval_dir / f"{rid}__dev_240.json"
            if ep.exists():
                ev = json.loads(ep.read_text(encoding="utf-8"))
            else:
                ev = evaluate_checkpoint_on_split(ckpt_p, dev_npz, dt=dt)
                ep.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
            dev_rows[arch].extend(ev["per_section"])

    # 2. Load verified upstream M2, M4, M5-G, M5-L dev rows
    for ref_arch in cfg["models"]["reused_reference_architectures"]:
        dev_rows[ref_arch] = _load_ref_rows(manifest, ref_arch)

    st = cfg["stats"]
    n_boot = int(st["bootstrap_iters"])
    b_seed = int(st["bootstrap_seed"])
    min_sd = int(st["min_dev_seeds_each_metric"])

    def _pair(cand: str, ref: str, offset: int) -> Dict[str, Any]:
        an_b = paired_mother_model_analysis(dev_rows[cand], dev_rows[ref], "beta_rmse", False, n_boot=n_boot, seed=b_seed + offset)
        an_s = paired_mother_model_analysis(dev_rows[cand], dev_rows[ref], "snr_full", True, n_boot=n_boot, seed=b_seed + offset + 1)
        return {
            "beta_rmse": {k: v for k, v in an_b.items() if k != "per_mother_delta"},
            "snr_full": {k: v for k, v in an_s.items() if k != "per_mother_delta"},
            "simultaneous": count_seeds_simultaneously_improved(an_b, an_s),
        }

    # 3. Screen all 3 global M5.2 candidates vs frozen M2
    screen_records: Dict[str, Dict[str, Any]] = {}
    for idx, cand in enumerate(cfg["models"]["screening_candidates"]):
        p_m2 = _pair(cand, "M2_MultiScaleUNet", offset=10 * idx)
        p_m51 = _pair(cand, "M5_GlobalAttnUNet", offset=100 + 10 * idx)
        b_ok = (p_m2["beta_rmse"]["overall"]["mean_delta"] < 0.0) and (p_m2["beta_rmse"]["n_seeds_improved"] >= min_sd)
        s_ok = (p_m2["snr_full"]["overall"]["mean_delta"] > 0.0) and (p_m2["snr_full"]["n_seeds_improved"] >= min_sd)
        screen_records[cand] = {
            "beta_screen_ok": bool(b_ok),
            "snr_screen_ok": bool(s_ok),
            "screen_pass": bool(b_ok and s_ok),
            "vs_M2_beta": p_m2["beta_rmse"],
            "vs_M2_snr": p_m2["snr_full"],
            "vs_M2_simultaneous": p_m2["simultaneous"],
            "vs_M51G_beta": p_m51["beta_rmse"],
            "vs_M51G_snr": p_m51["snr_full"],
        }

    # 4. Pre-registered winner selection & stepwise marginal attribution pairs
    winner = select_m52_dev_winner(
        screen_records,
        primary_hypothesis=str(cfg["models"]["primary_hypothesis"]),
        rel_margin=float(st["primary_tiebreak_rel_margin"]),
    )

    stepwise_pairs = {
        "M52_QOnly_G_vs_M52_QOnly_L": _pair("M52_QOnly_G", "M52_QOnly_L", offset=200),
        "M52_QOnly_L_vs_M2": _pair("M52_QOnly_L", "M2_MultiScaleUNet", offset=210),
        "M52_QOnly_G_vs_M52_SharedParallel_G": _pair("M52_QOnly_G", "M52_SharedParallel_G", offset=220),
        "M52_ZeroGate_G_vs_M52_QOnly_G": _pair("M52_ZeroGate_G", "M52_QOnly_G", offset=230),
        "M52_ZeroGate_G_vs_M52_SharedParallel_G": _pair("M52_ZeroGate_G", "M52_SharedParallel_G", offset=240),
        "M52_SharedParallel_G_vs_M5_GlobalAttnUNet": _pair("M52_SharedParallel_G", "M5_GlobalAttnUNet", offset=250),
    }

    # 5. Power simulation for winner (or primary hypothesis as methodological record if stopped)
    power_arch = winner["selected_winner"] or str(cfg["models"]["primary_hypothesis"])
    power = simulate_confirm_sample_size_power(
        dev_rows[power_arch],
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
        "stage": "m52_dev",
        "winner_selection": winner,
        "screening_by_candidate": screen_records,
        "stepwise_attribution_pairs": stepwise_pairs,
        "power_simulation_arch": power_arch,
        "power_simulation": power,
        "train_summaries": [{k: v for k, v in s.items() if k != "history"} for s in dev_summaries],
    }
    out_p = RESULTS_DIR / "m52_dev_summary.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[m52-dev] Saved {out_p} | any_pass={winner['any_pass']} | "
        f"selected_winner={winner['selected_winner']} | power={power['decision']}"
    )


def stage_m52_confirm(cfg: Dict[str, Any], winner_arch: str, n_confirm: int) -> None:
    dev_p = RESULTS_DIR / "m52_dev_summary.json"
    if not dev_p.exists():
        raise FileNotFoundError("Run --stage m52-dev before --stage m52-confirm")
    dev_sum = json.loads(dev_p.read_text(encoding="utf-8"))
    if not dev_sum["winner_selection"]["any_pass"]:
        raise RuntimeError("Pre-registered stop-loss violated: m52-dev screening did not pass; confirm is forbidden!")

    local_ctrl = cfg["models"]["local_control_map"][winner_arch]
    archs = ["M2_MultiScaleUNet", winner_arch, local_ctrl]
    manifest = json.loads((RESULTS_DIR / "m52_refs_manifest.json").read_text(encoding="utf-8"))
    cache_ckpt = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m52_confirm"
    runs_dir = RESULTS_DIR / "train_runs"
    eval_dir = RESULTS_DIR / "eval_runs"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_npz = Path(manifest["splits"]["train"])
    val_npz = Path(manifest["splits"]["val"])
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["confirm_seeds"]]

    ckpt_list: List[Path] = []
    summaries: List[Dict[str, Any]] = []
    for arch in archs:
        for sd in seeds:
            rid = _run_id("m52conf", arch, sd)
            ckpt_p = cache_ckpt / f"{rid}.pt"
            log_p = runs_dir / f"{rid}.json"
            print(f"[m52-confirm] Training {rid} ...", flush=True)
            s = train_m52_single_run(rid, arch, train_npz, val_npz, ckpt_p, log_p, cfg, seed=sd)
            summaries.append(s)
            ckpt_list.append(ckpt_p)

    # Generate confirm_{N} ONLY AFTER all 15 checkpoints are locked on disk
    manifest = generate_m52_confirm_dataset(cfg, n_confirm=n_confirm, required_checkpoints=ckpt_list, force=False)
    conf_key = f"confirm_{int(n_confirm)}"
    conf_npz = Path(manifest["splits"][conf_key])

    conf_rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in archs}
    for arch in archs:
        for sd in seeds:
            rid = _run_id("m52conf", arch, sd)
            ckpt_p = cache_ckpt / f"{rid}.pt"
            ep = eval_dir / f"{rid}__{conf_key}.json"
            if ep.exists():
                ev = json.loads(ep.read_text(encoding="utf-8"))
            else:
                ev = evaluate_checkpoint_on_split(ckpt_p, conf_npz, dt=dt)
                ep.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
            conf_rows[arch].extend(ev["per_section"])

    verdict = evaluate_m52_confirmation_verdicts(
        rows_g=conf_rows[winner_arch],
        rows_m2=conf_rows["M2_MultiScaleUNet"],
        rows_l=conf_rows[local_ctrl],
        cfg=cfg,
    )
    report = {
        "stage": "m52_confirm",
        "winner_arch": winner_arch,
        "local_control_arch": local_ctrl,
        "n_confirm": int(n_confirm),
        "confirm_split": conf_key,
        "leakage_check_with_confirm": manifest.get("leakage_check_with_confirm"),
        "adjudication": verdict,
        "train_summaries": [{k: v for k, v in s.items() if k != "history"} for s in summaries],
    }
    out_p = RESULTS_DIR / f"m52_confirm_{winner_arch}_{int(n_confirm)}_summary.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m52-confirm] Saved {out_p} | verdicts={verdict['verdicts']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="M5.2 Decoupled Bottleneck Attention Pipeline")
    parser.add_argument("--stage", required=True, choices=["prepare-refs", "m52-dev", "m52-confirm"])
    parser.add_argument("--arch", type=str, default="M52_QOnly_G", help="Selected winning global candidate for confirm.")
    parser.add_argument("--n-confirm", type=int, default=480, help="Locked confirmation sample size (480, 720, or 960).")
    args = parser.parse_args()

    cfg = load_m52_config()
    if args.stage == "prepare-refs":
        stage_prepare_refs(cfg)
    elif args.stage == "m52-dev":
        stage_m52_dev(cfg)
    elif args.stage == "m52-confirm":
        stage_m52_confirm(cfg, winner_arch=args.arch, n_confirm=args.n_confirm)


if __name__ == "__main__":
    main()
