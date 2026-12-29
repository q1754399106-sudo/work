"""M5.3 Small-Scale Physical-Time Pilot Orchestrator (9 GPU Runs + Dev-240 + Time-OOD-72 + Learned Bias Audit)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from m53_config import M53_ROOT, load_m53_config
from m53_datasets import generate_time_ood_probe_72, verify_and_sync_m53_refs
from m53_models import build_2d_attn_mask, compute_phystime_multiband_features_torch
from m53_train import evaluate_checkpoint_on_split, load_any_checkpoint, train_m53_single_run

RESULTS_DIR = M53_ROOT / "results"


def _import_m52_stats(cfg: Dict[str, Any]):
    sdir = str(Path(str(cfg["resolved_m52_root_dir"])) / "scripts")
    if sdir not in sys.path:
        sys.path.append(sdir)
    import m52_stats  # type: ignore
    return m52_stats


def _agg_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = [
        "beta_rmse", "beta_mae", "q_mae", "q_mape_pct", "tstar_rmse_ms", "anom_iou",
        "snr_full", "snr_shallow", "snr_deep", "mean_l0", "mean_max_r",
        "abs_lag_ms_p95", "deep_spec_centroid_hz", "deep_spec_slope_db_hz", "deep_oob_ratio", "lat_coh_deep",
    ]
    by_seed: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    by_reg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append(r)
        by_reg[str(r["test_regime"])].append(r)
    ov, sd = {}, {}
    for m in metrics:
        vs = [float(r[m]) for r in rows if np.isfinite(float(r[m]))]
        ov[m] = float(np.mean(vs))
        sms = [float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))])) for rs in by_seed.values()]
        sd[m] = float(np.std(sms, ddof=1)) if len(sms) > 1 else 0.0
    ov["deep_oob_max"] = float(np.max([float(r["deep_oob_ratio"]) for r in rows]))
    by_r = {
        reg: {m: float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))])) for m in ["beta_rmse", "tstar_rmse_ms", "snr_full", "deep_oob_ratio"]}
        for reg, rs in sorted(by_reg.items())
    }
    return {"overall": ov, "seed_sd": sd, "by_regime": by_r}


@torch.no_grad()
def _audit_phystime_operators(cfg: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Audit attention activity + learned physical-time bias B_h(dt_sec, |dx|) across all 3 pilot models."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["pilot_seeds"]]
    dev_npz = Path(manifest["splits"]["dev"])
    z = np.load(dev_npz)
    D_obs = z["D_obs"]
    metas = json.loads(Path(manifest["meta_paths"]["dev"]).read_text(encoding="utf-8"))

    seen_st = set()
    attn_idx = []
    for i, m in enumerate(metas):
        st = f"{m['test_regime']}__{m['family']}"
        if st not in seen_st:
            seen_st.add(st)
            attn_idx.append(i)
    attn_idx.sort()
    yb_a = torch.from_numpy(D_obs[attn_idx]).to(device)
    xin_a = compute_phystime_multiband_features_torch(yb_a, dt=dt, t_start_s=0.0, include_spectral=True)

    H, W = 32, 16
    t_c = torch.arange(H, device=device, dtype=torch.float32).repeat_interleave(W)
    x_c = torch.arange(W, device=device, dtype=torch.float32).repeat(H)
    dt_mat_ms = torch.abs(t_c[:, None] - t_c[None, :]) * (dt * 8.0 * 1000.0)
    dx_mat = torch.abs(x_c[:, None] - x_c[None, :]) * 8.0
    dt_signed_ms = (t_c[None, :] - t_c[:, None]) * (dt * 8.0 * 1000.0)  # negative = upward to shallower
    outside_local = ~build_2d_attn_mask(H, W, scope="local", radius_t=2, radius_x=2, device=device)[0, 0]

    # Probe curve for B_h(dt_sec, dx=0) from -0.8 s to +0.8 s
    dt_grid = torch.linspace(-0.8, 0.8, 33, device=device, dtype=torch.float32)
    geom_1d = torch.stack([dt_grid, torch.abs(dt_grid), torch.zeros_like(dt_grid), torch.sqrt(dt_grid ** 2 + 1e-6)], dim=-1)
    dx_grid = torch.linspace(0.0, 0.8, 17, device=device, dtype=torch.float32)
    geom_dx = torch.stack([torch.zeros_like(dx_grid), torch.zeros_like(dx_grid), dx_grid, torch.sqrt(dx_grid ** 2 + 1e-6)], dim=-1)

    ckpt_dir = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m53_pilot"
    out: Dict[str, Any] = {"dt_grid_s": [round(float(x), 3) for x in dt_grid.cpu().tolist()], "dx_grid_rel": [round(float(x), 3) for x in dx_grid.cpu().tolist()], "by_arch": {}}

    for arch in cfg["models"]["pilot_architectures"]:
        ent_l, nent_l, ts_l, xs_l, nl_l, up_frac_l, db_l, ap_l, rb_max_l, wg_l = [], [], [], [], [], [], [], [], [], []
        b_dt_acc = np.zeros((4, len(dt_grid)), dtype=np.float64)
        b_dx_acc = np.zeros((4, len(dx_grid)), dtype=np.float64)

        for sd in seeds:
            ck = ckpt_dir / f"m53pilot__{arch}__S{sd}.pt"
            model, _, _ = load_any_checkpoint(ck, cfg, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                o = model(xin_a, t_start_s=0.0, return_attn=True)
            aw = o["attn_maps"][0].float()  # (24, 4, 512, 512)
            ent = -(aw * torch.log(aw.clamp_min(1e-12))).sum(dim=-1).mean().item()
            max_e = float(np.log(512.0)) if arch.endswith("_G") else float(np.log(25.0))
            ent_l.append(ent)
            nent_l.append(ent / max_e)
            ts_l.append(float((aw * dt_mat_ms[None, None]).sum(dim=-1).mean().item()))
            xs_l.append(float((aw * dx_mat[None, None]).sum(dim=-1).mean().item()))
            nl_l.append(float((aw * outside_local.float()[None, None]).sum(dim=-1).mean().item()))
            up_mask = (dt_signed_ms < 0.0).float()
            up_frac_l.append(float((aw * up_mask[None, None]).sum(dim=-1).mean().item()))
            db_l.append(float(o["delta_b_over_b_norm"]))
            ap_l.append(float(o["phystime_diag"]["abs_pos_over_tok_norm"]))
            rb_max_l.append(float(o["phystime_diag"]["rel_bias_abs_max"]))
            if "wave_gate_abs_mean" in o:
                wg_l.append(float(o["wave_gate_abs_mean"]))

            rb_mlp = model.attn_bypass.rel_bias_mlp
            b_dt_acc += rb_mlp(geom_1d.to(rb_mlp[0].weight.dtype)).float().cpu().numpy().T / len(seeds)
            b_dx_acc += rb_mlp(geom_dx.to(rb_mlp[0].weight.dtype)).float().cpu().numpy().T / len(seeds)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out["by_arch"][arch] = {
            "entropy_nats": float(np.mean(ent_l)),
            "normalized_entropy": float(np.mean(nent_l)),
            "mean_vertical_span_ms": float(np.mean(ts_l)),
            "mean_lateral_span_traces": float(np.mean(xs_l)),
            "mean_nonlocal_mass_outside_5x5": float(np.mean(nl_l)),
            "mean_upward_shallower_mass": float(np.mean(up_frac_l)),
            "delta_b_over_b_norm": float(np.mean(db_l)),
            "abs_pos_over_tok_norm": float(np.mean(ap_l)),
            "rel_bias_abs_max": float(np.mean(rb_max_l)),
            "wave_gate_abs_mean": float(np.mean(wg_l)) if wg_l else None,
            "learned_bias_vs_dt_per_head": [[round(float(v), 4) for v in row] for row in b_dt_acc],
            "learned_bias_vs_dx_per_head": [[round(float(v), 4) for v in row] for row in b_dx_acc],
        }
    return out


def run_pilot(cfg: Dict[str, Any]) -> None:
    m52_stats = _import_m52_stats(cfg)
    ref_p = RESULTS_DIR / "m53_refs_manifest.json"
    manifest = json.loads(ref_p.read_text(encoding="utf-8")) if ref_p.exists() else verify_and_sync_m53_refs(cfg)

    cache_ckpt = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m53_pilot"
    runs_dir = RESULTS_DIR / "train_runs"
    eval_dir = RESULTS_DIR / "eval_runs"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_npz = Path(manifest["splits"]["train"])
    val_npz = Path(manifest["splits"]["val"])
    dev_npz = Path(manifest["splits"]["dev"])
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["pilot_seeds"]]
    pilot_archs = list(cfg["models"]["pilot_architectures"])

    # 1. Train 3 pilot architectures x 3 seeds = 9 runs (resumable)
    train_summaries: List[Dict[str, Any]] = []
    dev_rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in pilot_archs}
    for arch in pilot_archs:
        for sd in seeds:
            rid = f"m53pilot__{arch}__S{sd}"
            ck = cache_ckpt / f"{rid}.pt"
            lp = runs_dir / f"{rid}.json"
            print(f"[m53-pilot] Training {rid} ...", flush=True)
            s = train_m53_single_run(rid, arch, train_npz, val_npz, ck, lp, cfg, seed=sd)
            train_summaries.append(s)

            ep = eval_dir / f"{rid}__dev_240.json"
            if ep.exists():
                ev = json.loads(ep.read_text(encoding="utf-8"))
            else:
                ev = evaluate_checkpoint_on_split(ck, dev_npz, cfg, dt=dt, t_start_s=0.0)
                ep.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
            dev_rows[arch].extend(ev["per_section"])

    # 2. Load verified upstream M2, M52_QOnly_G, M52_QOnly_L, M52_ZeroGate_G dev_240 evals
    for ref_a in cfg["models"]["reused_ref_architectures"]:
        dev_rows[ref_a] = []
        for item in manifest["upstream_refs"][ref_a]:
            ev = json.loads((M53_ROOT / item["eval_json"]).read_text(encoding="utf-8"))
            dev_rows[ref_a].extend(ev["per_section"])

    # 3. Full paired comparisons on dev_240
    st = cfg["stats"]
    nb, bs = int(st["bootstrap_iters"]), int(st["bootstrap_seed"])
    min_sd = int(st["min_pilot_seeds_each_metric"])

    def _pair(ca: str, rf: str, off: int) -> Dict[str, Any]:
        ab = m52_stats.paired_mother_model_analysis(dev_rows[ca], dev_rows[rf], "beta_rmse", False, n_boot=nb, seed=bs + off)
        as_ = m52_stats.paired_mother_model_analysis(dev_rows[ca], dev_rows[rf], "snr_full", True, n_boot=nb, seed=bs + off + 1)
        return {
            "beta_rmse": {k: v for k, v in ab.items() if k != "per_mother_delta"},
            "snr_full": {k: v for k, v in as_.items() if k != "per_mother_delta"},
            "simultaneous": m52_stats.count_seeds_simultaneously_improved(ab, as_),
        }

    pairs_dev = {
        "M53_QOnly_PhysTime_G_vs_M2": _pair("M53_QOnly_PhysTime_G", "M2_MultiScaleUNet", 0),
        "M53_ZeroGate_PhysTime_G_vs_M2": _pair("M53_ZeroGate_PhysTime_G", "M2_MultiScaleUNet", 10),
        "M53_ZeroGate_PhysTime_L_vs_M2": _pair("M53_ZeroGate_PhysTime_L", "M2_MultiScaleUNet", 20),
        "M53_QOnly_PhysTime_G_vs_M52_QOnly_G": _pair("M53_QOnly_PhysTime_G", "M52_QOnly_G", 30),
        "M53_ZeroGate_PhysTime_G_vs_M52_ZeroGate_G": _pair("M53_ZeroGate_PhysTime_G", "M52_ZeroGate_G", 40),
        "M53_ZeroGate_PhysTime_G_vs_M53_ZeroGate_PhysTime_L": _pair("M53_ZeroGate_PhysTime_G", "M53_ZeroGate_PhysTime_L", 50),
        "M53_QOnly_PhysTime_G_vs_M53_ZeroGate_PhysTime_G": _pair("M53_QOnly_PhysTime_G", "M53_ZeroGate_PhysTime_G", 60),
    }

    # Check pre-registered Go/No-Go gate
    gl_pair = pairs_dev["M53_ZeroGate_PhysTime_G_vs_M53_ZeroGate_PhysTime_L"]
    g_not_sig_worse_than_l = not (gl_pair["beta_rmse"]["overall"]["ci95_lo"] > 0.0 and gl_pair["beta_rmse"]["overall"]["p_wilcoxon"] < 0.05)

    go_checks = {}
    for cand, twin in [("M53_QOnly_PhysTime_G", "M52_QOnly_G"), ("M53_ZeroGate_PhysTime_G", "M52_ZeroGate_G")]:
        pm2 = pairs_dev[f"{cand}_vs_M2"]
        ptw = pairs_dev[f"{cand}_vs_{twin}"]
        b_ok = (pm2["beta_rmse"]["overall"]["mean_delta"] < 0.0) and (pm2["beta_rmse"]["n_seeds_improved"] >= min_sd)
        s_ok = (pm2["snr_full"]["overall"]["mean_delta"] > 0.0) and (pm2["snr_full"]["n_seeds_improved"] >= min_sd)
        db_tw = ptw["beta_rmse"]["overall"]["mean_delta"]
        ds_tw = ptw["snr_full"]["overall"]["mean_delta"]
        net_over_twin = bool((db_tw < 0.0 and ds_tw >= 0.0) or (ds_tw > 0.0 and db_tw <= 0.0))
        go_checks[cand] = {
            "beats_M2_beta": bool(b_ok),
            "beats_M2_snr": bool(s_ok),
            "net_gain_over_m52_twin": net_over_twin,
            "g_not_sig_worse_than_l": bool(g_not_sig_worse_than_l),
            "pilot_go": bool(b_ok and s_ok and net_over_twin and g_not_sig_worse_than_l),
        }
    overall_go = any(v["pilot_go"] for v in go_checks.values())

    # 4. Generate & evaluate dev_time_ood_72 across 6 models (3 refs + 3 M5.3 pilot) x 3 seeds
    print("[m53-pilot] Generating & evaluating dev_time_ood_72 (Short 0.64s, Long 1.41s, Shifted t0=0.256s) ...", flush=True)
    ood_man = generate_time_ood_probe_72(cfg, force=False)
    ood_archs = ["M2_MultiScaleUNet", "M52_QOnly_G", "M52_ZeroGate_G"] + pilot_archs
    ood_results: Dict[str, Dict[str, Any]] = {}

    for sname, sinfo in ood_man["scenarios"].items():
        s_npz = Path(sinfo["npz"])
        t0_s = float(sinfo["t_start_s"])
        ood_results[sname] = {"t_start_s": t0_s, "nt": sinfo["nt"], "by_arch": {}, "paired_vs_M2": {}}
        s_rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ood_archs}

        for arch in ood_archs:
            for sd in seeds:
                if arch in pilot_archs:
                    rid = f"m53pilot__{arch}__S{sd}"
                    ck = cache_ckpt / f"{rid}.pt"
                else:
                    ref_item = [x for x in manifest["upstream_refs"][arch] if int(x["seed"]) == sd][0]
                    rid = ref_item["run_id"]
                    ck = Path(ref_item["ckpt_path"])
                ep = eval_dir / f"{rid}__{sname}.json"
                if ep.exists():
                    ev = json.loads(ep.read_text(encoding="utf-8"))
                else:
                    ev = evaluate_checkpoint_on_split(ck, s_npz, cfg, dt=dt, t_start_s=t0_s)
                    ep.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
                s_rows[arch].extend(ev["per_section"])

            ood_results[sname]["by_arch"][arch] = _agg_metrics(s_rows[arch])

        for idx_a, arch in enumerate([a for a in ood_archs if a != "M2_MultiScaleUNet"]):
            ab = m52_stats.paired_mother_model_analysis(s_rows[arch], s_rows["M2_MultiScaleUNet"], "beta_rmse", False, n_boot=5000, seed=69000 + 10 * idx_a)
            as_ = m52_stats.paired_mother_model_analysis(s_rows[arch], s_rows["M2_MultiScaleUNet"], "snr_full", True, n_boot=5000, seed=69001 + 10 * idx_a)
            ood_results[sname]["paired_vs_M2"][arch] = {
                "beta_rmse": ab["overall"],
                "snr_full": as_["overall"],
                "beta_seeds_imp": ab["n_seeds_improved"],
                "snr_seeds_imp": as_["n_seeds_improved"],
            }

    # 5. Operator & learned physical-time bias audit
    print("[m53-pilot] Auditing learned physical-time bias B_h(dt, dx) & attention activity ...", flush=True)
    op_audit = _audit_phystime_operators(cfg, manifest)

    # 6. Aggregate full dev_240 table for all 7 models (4 refs + 3 M5.3)
    dev_table = {a: _agg_metrics(dev_rows[a]) for a in (list(cfg["models"]["reused_ref_architectures"]) + pilot_archs)}

    out = {
        "stage": "m53_pilot",
        "pilot_decision": "PILOT_GO" if overall_go else "PILOT_STOP",
        "go_checks": go_checks,
        "dev_240_summary_7_models": dev_table,
        "dev_240_paired_comparisons": pairs_dev,
        "time_ood_72_manifest": ood_man,
        "time_ood_72_results": ood_results,
        "operator_and_phystime_audit": op_audit,
        "train_summaries": [{k: v for k, v in s.items() if k != "history"} for s in train_summaries],
    }
    out_p = RESULTS_DIR / "m53_pilot_summary.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m53-pilot] DONE! Saved {out_p} | pilot_decision={out['pilot_decision']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="M5.3 Small-Scale Physical-Time Pilot")
    parser.add_argument("--stage", required=True, choices=["prepare-refs", "pilot"])
    args = parser.parse_args()
    cfg = load_m53_config()
    if args.stage == "prepare-refs":
        m = verify_and_sync_m53_refs(cfg)
        print(f"[prepare-refs] Verified {len(m['splits'])} splits & {len(m['upstream_refs'])} upstream ref archs.")
    elif args.stage == "pilot":
        run_pilot(cfg)


if __name__ == "__main__":
    main()
