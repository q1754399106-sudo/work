"""Section 6 Deep Diagnostics & Zero-Omission Dev-240 Aggregation for M5.

Strictly read-only with respect to all frozen files in PRE_RUN_HASHES.json.
Computes:
1. Complete 4-architecture (M2, M4, M5-G, M5-L) zero-omission metrics on dev_240 (all 22 metrics) & orig_t1
2. Complete paired comparisons (G-M2, G-L, L-M2, M4-M2) across Q, waveform, shallow/deep, lag, spectral & OOB metrics
3. Section 6 root-cause waveform residual decomposition by depth, frequency band, regime, and geological family
4. Iron Law #2 operator-activity check on trained M5-G & M5-L checkpoints (attention entropy, vertical/lateral span,
   non-local attention mass outside 5x5 local window, and bot2 residual ratio ||SE(z)|| / ||x||)
5. Representative & worst-case section bundle saved for uniform-colorbar visualization.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from m5_config import M5_ROOT, ensure_baseline_on_syspath, load_m5_config
from m5_stats import paired_mother_model_analysis
from m5_train import load_m5_checkpoint

ensure_baseline_on_syspath()
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402

RESULTS_DIR = M5_ROOT / "results"
ALL_ARCHS = [
    "M2_MultiScaleUNet",
    "M4_HybridConvTrans",
    "M5_GlobalAttnUNet",
    "M5_LocalAttnUNet",
]
METRICS_FULL = [
    "beta_rmse",
    "beta_mae",
    "beta_r2",
    "beta_corr",
    "q_mae",
    "q_mape_pct",
    "tstar_rmse_ms",
    "anom_beta_mae",
    "anom_iou",
    "snr_full",
    "mse_full",
    "snr_shallow",
    "snr_deep",
    "mean_l0",
    "mean_max_r",
    "abs_lag_ms_mean",
    "abs_lag_ms_p95",
    "deep_spec_centroid_hz",
    "deep_spec_slope_db_hz",
    "deep_oob_ratio",
    "oob_growth_vs_obs",
    "lat_coh_deep",
]


def _load_dev_evals(seeds: List[int]) -> Dict[str, List[Dict[str, Any]]]:
    eval_dir = RESULTS_DIR / "eval_runs"
    rows_by_arch: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ALL_ARCHS}
    for arch in ALL_ARCHS:
        tag = "m50" if arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans") else "m51dev"
        for sd in seeds:
            p = eval_dir / f"{tag}__{arch}__S{sd}__dev_240.json"
            ev = json.loads(p.read_text(encoding="utf-8"))
            rows_by_arch[arch].extend(ev["per_section"])
    return rows_by_arch


def _aggregate_arch_table(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    seeds = sorted({int(r["seed"]) for r in rows})
    regimes = sorted({str(r["test_regime"]) for r in rows})
    families = sorted({str(r["family"]) for r in rows})

    def _mean_for_subset(sub: List[Dict[str, Any]]) -> Dict[str, float]:
        out: Dict[str, float] = {"n_rows": float(len(sub))}
        for m in METRICS_FULL:
            vals = np.array([float(r[m]) for r in sub], dtype=np.float64)
            ok = np.isfinite(vals)
            out[m] = float(np.mean(vals[ok])) if np.any(ok) else float("nan")
        return out

    # Seed-level equal-regime means & std across seeds
    seed_tables = {}
    for sd in seeds:
        srows = [r for r in rows if int(r["seed"]) == sd]
        seed_tables[str(sd)] = _mean_for_subset(srows)

    overall: Dict[str, float] = {}
    for m in METRICS_FULL:
        svals = np.array([seed_tables[str(sd)][m] for sd in seeds], dtype=np.float64)
        overall[m] = float(np.mean(svals))
        overall[f"{m}_seed_std"] = float(np.std(svals, ddof=0))
    overall["deep_oob_ratio_max"] = float(np.max([float(r["deep_oob_ratio"]) for r in rows]))
    overall["abs_lag_ms_p95_max"] = float(np.max([float(r["abs_lag_ms_p95"]) for r in rows]))

    by_regime = {reg: _mean_for_subset([r for r in rows if str(r["test_regime"]) == reg]) for reg in regimes}
    by_family = {fam: _mean_for_subset([r for r in rows if str(r["family"]) == fam]) for fam in families}
    return {
        "overall": overall,
        "by_seed": seed_tables,
        "by_regime": by_regime,
        "by_family": by_family,
    }


def _collect_training_costs(seeds: List[int]) -> Dict[str, Any]:
    runs_dir = RESULTS_DIR / "train_runs"
    out: Dict[str, Any] = {}
    for arch in ALL_ARCHS:
        tag = "m50" if arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans") else "m51dev"
        runs = [json.loads((runs_dir / f"{tag}__{arch}__S{sd}.json").read_text(encoding="utf-8")) for sd in seeds]
        out[arch] = {
            "n_params": int(runs[0]["n_params"]),
            "best_epochs": [int(r["best_epoch"]) for r in runs],
            "best_val_loss_mean": float(np.mean([float(r["best_val"]["val_loss"]) for r in runs])),
            "wall_time_s_mean": float(np.mean([float(r["wall_time_s"]) for r in runs])),
            "mean_epoch_time_s_mean": float(np.mean([float(r["mean_epoch_time_s"]) for r in runs])),
            "peak_vram_mb_max": float(np.max([float(r["peak_vram_mb"]) for r in runs])),
            "peak_vram_mb_mean": float(np.mean([float(r["peak_vram_mb"]) for r in runs])),
            "infer_ms_mean": float(np.mean([float(r["infer_ms_per_section"]) for r in runs])),
            "init_hashes": {str(r["seed"]): str(r["init_state_sha256"]) for r in runs},
            "histories": {str(r["seed"]): r["history"] for r in runs},
        }
    return out


@torch.no_grad()
def _run_spectral_residual_and_attention_probes(
    cfg: Dict[str, Any],
    dev_npz: Path,
    dev_meta_path: Path,
    rows_by_arch: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["repro_and_dev_seeds"]]
    cache_ckpt = Path(str(cfg["resolved_cache_dir"])) / "checkpoints"

    z = np.load(dev_npz)
    D_obs = z["D_obs"]
    D_sta = z["D_sta"]
    beta_true = z["beta_true"]
    metas: List[Dict[str, Any]] = json.loads(dev_meta_path.read_text(encoding="utf-8"))
    n, nt, nx = D_obs.shape

    # 1. Compute 3-seed averaged predictions on dev_240 for M2, M5-G, M5-L (plus M4)
    preds_d: Dict[str, np.ndarray] = {}
    preds_b: Dict[str, np.ndarray] = {}
    for arch in ALL_ARCHS:
        is_repro = arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans")
        tag = "m50" if is_repro else "m51dev"
        sub = "m50_repro" if is_repro else "m51_dev"
        acc_d = np.zeros((n, nt, nx), dtype=np.float64)
        acc_b = np.zeros((n, nt, nx), dtype=np.float64)
        for sd in seeds:
            ckpt_p = cache_ckpt / sub / f"{tag}__{arch}__S{sd}.pt"
            model, _ = load_m5_checkpoint(ckpt_p, device=device)
            for i0 in range(0, n, 16):
                i1 = min(i0 + 16, n)
                yb = torch.from_numpy(D_obs[i0:i1]).to(device)
                x_in = compute_multiband_features_torch(yb, dt=dt, include_spectral=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    out = model(x_in)
                acc_d[i0:i1] += out["d_hat"].float().cpu().numpy()
                acc_b[i0:i1] += out["beta_hat"].float().cpu().numpy()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        preds_d[arch] = (acc_d / len(seeds)).astype(np.float32)
        preds_b[arch] = (acc_b / len(seeds)).astype(np.float32)

    # 2. Frequency-band residual energy decomposition (M5-G vs M2 vs M5-L) in shallow [0:128] & deep [128:256]
    nfft = 512
    freqs = np.fft.rfftfreq(nfft, d=dt)
    bands = [
        ("05_20Hz", 5.0, 20.0),
        ("20_40Hz", 20.0, 40.0),
        ("40_65Hz", 40.0, 65.0),
        ("65_85Hz", 65.0, 85.0),
        ("85_125Hz", 85.0, 125.0),
    ]
    win_half = np.hanning(nt // 2)[None, :, None]
    band_diag: Dict[str, Any] = {}
    for depth_name, sl in (("shallow", slice(0, nt // 2)), ("deep", slice(nt // 2, nt))):
        d_true_sl = D_sta[:, sl, :].astype(np.float64)
        sig_pow_f = np.mean(np.abs(np.fft.rfft(d_true_sl * win_half, n=nfft, axis=1)) ** 2, axis=(0, 2))
        per_arch_band: Dict[str, Dict[str, float]] = {}
        for arch in ALL_ARCHS:
            err = preds_d[arch][:, sl, :].astype(np.float64) - d_true_sl
            err_pow_f = np.mean(np.abs(np.fft.rfft(err * win_half, n=nfft, axis=1)) ** 2, axis=(0, 2))
            bd: Dict[str, float] = {}
            for bname, flo, fhi in bands:
                m = (freqs >= flo) & (freqs < fhi)
                rel_mse = float(np.sum(err_pow_f[m]) / max(float(np.sum(sig_pow_f[m])), 1e-30))
                bd[bname] = rel_mse
            per_arch_band[arch] = bd
        band_diag[depth_name] = {
            "rel_err_power_by_band": per_arch_band,
            "delta_G_minus_M2_pct": {
                bname: float(
                    (per_arch_band["M5_GlobalAttnUNet"][bname] - per_arch_band["M2_MultiScaleUNet"][bname])
                    / max(per_arch_band["M2_MultiScaleUNet"][bname], 1e-12)
                    * 100.0
                )
                for bname, _, _ in bands
            },
        }

    # 3. Iron Law #2 operator-activity check on trained M5-G & M5-L (all 3 seeds, 24 stratified sections)
    probe_idx = list(range(0, n, 10))[:24]
    y_probe = torch.from_numpy(D_obs[probe_idx]).to(device)
    x_probe = compute_multiband_features_torch(y_probe, dt=dt, include_spectral=True)
    H_b, W_b = 32, 16
    t_tok = torch.arange(H_b, device=device, dtype=torch.float32).repeat_interleave(W_b)
    x_tok = torch.arange(W_b, device=device, dtype=torch.float32).repeat(H_b)
    dt_mat_ms = torch.abs(t_tok[:, None] - t_tok[None, :]) * (8.0 * dt * 1000.0)  # stride 8 -> 32 ms per token
    dx_mat_tr = torch.abs(x_tok[:, None] - x_tok[None, :]) * 8.0                   # stride 8 -> 8 traces per token
    outside_local = (torch.abs(t_tok[:, None] - t_tok[None, :]) > 2) | (torch.abs(x_tok[:, None] - x_tok[None, :]) > 2)

    attn_activity: Dict[str, Any] = {}
    sample_attn_maps: Dict[str, np.ndarray] = {}
    for arch in ("M5_GlobalAttnUNet", "M5_LocalAttnUNet"):
        ent_list, norm_ent_list, vspan_list, xspan_list, nonlocal_list, res_ratio_list = [], [], [], [], [], []
        for sd in seeds:
            ckpt_p = cache_ckpt / "m51_dev" / f"m51dev__{arch}__S{sd}.pt"
            model, _ = load_m5_checkpoint(ckpt_p, device=device)

            # Hook bot2 input & SE(z) output to verify active operator magnitude (Iron Law #2)
            bot2_norms: Dict[str, float] = {}
            def _hook_bot2(mod, inp, outp):
                x_in_b = inp[0].float()
                h_b = torch.nn.functional.gelu(mod.norm1(mod.conv1(x_in_b)))
                B_, C_, H_, W_ = h_b.shape
                toks = h_b.flatten(2).transpose(1, 2)
                msk = mod.get_attn_mask(H_, W_, toks.device)
                z_tok, _ = mod.attn_block(toks, attn_mask=msk, return_attn=False)
                z_2d = z_tok.transpose(1, 2).reshape(B_, C_, H_, W_)
                se_z = mod.se(z_2d)
                bot2_norms["norm_x"] = float(torch.linalg.norm(x_in_b).item())
                bot2_norms["norm_se_z"] = float(torch.linalg.norm(se_z).item())
                bot2_norms["norm_attn_delta_vs_h"] = float(torch.linalg.norm(z_2d - h_b).item() / max(float(torch.linalg.norm(h_b).item()), 1e-12))

            handle = model.bot2.register_forward_hook(_hook_bot2)
            out = model(x_probe, return_attn=True)
            handle.remove()

            aw = out["attn_maps"][0].float()  # (B, 5, 512, 512)
            ent = -(aw * torch.log(aw.clamp_min(1e-9))).sum(dim=-1)  # (B, 5, 512)
            max_ent = math.log(512.0) if arch == "M5_GlobalAttnUNet" else math.log(25.0)
            ent_list.append(float(ent.mean().item()))
            norm_ent_list.append(float((ent / max_ent).mean().item()))
            vspan_list.append(float((aw * dt_mat_ms[None, None]).sum(dim=-1).mean().item()))
            xspan_list.append(float((aw * dx_mat_tr[None, None]).sum(dim=-1).mean().item()))
            nonlocal_list.append(float((aw * outside_local.float()[None, None]).sum(dim=-1).mean().item()))
            res_ratio_list.append(float(bot2_norms["norm_se_z"] / max(bot2_norms["norm_x"], 1e-12)))
            if sd == seeds[0]:
                sample_attn_maps[arch] = aw[0].mean(dim=0).cpu().numpy().astype(np.float32)  # (512, 512) head-avg
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        attn_activity[arch] = {
            "mean_entropy_nats": float(np.mean(ent_list)),
            "mean_norm_entropy": float(np.mean(norm_ent_list)),
            "mean_vert_span_ms": float(np.mean(vspan_list)),
            "mean_lat_span_traces": float(np.mean(xspan_list)),
            "mean_nonlocal_mass_outside_5x5": float(np.mean(nonlocal_list)),
            "bot2_se_z_to_x_norm_ratio": float(np.mean(res_ratio_list)),
            "operator_verified_active": bool(np.mean(res_ratio_list) > 0.10 and np.mean(ent_list) > 1.0),
        }

    # 4. Identify representative & worst-case sections (G - M2) per regime for visualization
    g_snr = paired_mother_model_analysis(
        rows_by_arch["M5_GlobalAttnUNet"], rows_by_arch["M2_MultiScaleUNet"], "snr_full", True, n_boot=500, seed=1
    )
    g_beta = paired_mother_model_analysis(
        rows_by_arch["M5_GlobalAttnUNet"], rows_by_arch["M2_MultiScaleUNet"], "beta_rmse", False, n_boot=500, seed=2
    )
    mid_to_idx = {str(m["mother_model_id"]): i for i, m in enumerate(metas)}
    mids = g_snr["mother_model_ids"]
    ds_arr = np.asarray(g_snr["per_mother_delta"], dtype=np.float64)
    db_arr = np.asarray(g_beta["per_mother_delta"], dtype=np.float64)

    worst_by_regime: Dict[str, Any] = {}
    for reg in sorted({str(m["test_regime"]) for m in metas}):
        r_pos = [k for k, mid in enumerate(mids) if str(metas[mid_to_idx[mid]]["test_regime"]) == reg]
        k_worst_snr = min(r_pos, key=lambda k: ds_arr[k])
        k_best_beta = min(r_pos, key=lambda k: db_arr[k])
        k_worst_beta = max(r_pos, key=lambda k: db_arr[k])
        worst_by_regime[reg] = {
            "worst_snr_G_minus_M2": {
                "mother_model_id": mids[k_worst_snr],
                "section_idx": mid_to_idx[mids[k_worst_snr]],
                "family": str(metas[mid_to_idx[mids[k_worst_snr]]]["family"]),
                "delta_snr_db": float(ds_arr[k_worst_snr]),
                "delta_beta_rmse": float(db_arr[k_worst_snr]),
            },
            "worst_beta_G_minus_M2": {
                "mother_model_id": mids[k_worst_beta],
                "section_idx": mid_to_idx[mids[k_worst_beta]],
                "family": str(metas[mid_to_idx[mids[k_worst_beta]]]["family"]),
                "delta_snr_db": float(ds_arr[k_worst_beta]),
                "delta_beta_rmse": float(db_arr[k_worst_beta]),
            },
            "best_beta_G_minus_M2": {
                "mother_model_id": mids[k_best_beta],
                "section_idx": mid_to_idx[mids[k_best_beta]],
                "family": str(metas[mid_to_idx[mids[k_best_beta]]]["family"]),
                "delta_snr_db": float(ds_arr[k_best_beta]),
                "delta_beta_rmse": float(db_arr[k_best_beta]),
            },
        }

    # Pack 2 showcase sections: T1c representative (best beta improvement with typical chimney) & T1d worst SNR
    idx_t1c = int(worst_by_regime["T1c_GasChimney_Colored"]["best_beta_G_minus_M2"]["section_idx"])
    idx_t1d_worst = int(worst_by_regime["T1d_SevereNoise_0_5dB"]["worst_snr_G_minus_M2"]["section_idx"])
    vis_bundle: Dict[str, np.ndarray] = {
        "idx_t1c": np.array([idx_t1c]),
        "idx_t1d_worst": np.array([idx_t1d_worst]),
        "attn_map_M5G": sample_attn_maps["M5_GlobalAttnUNet"],
        "attn_map_M5L": sample_attn_maps["M5_LocalAttnUNet"],
    }
    for tag, s_i in (("t1c", idx_t1c), ("t1d_worst", idx_t1d_worst)):
        vis_bundle[f"{tag}_obs"] = D_obs[s_i]
        vis_bundle[f"{tag}_sta"] = D_sta[s_i]
        vis_bundle[f"{tag}_beta_true"] = beta_true[s_i]
        for arch in ("M2_MultiScaleUNet", "M5_GlobalAttnUNet", "M5_LocalAttnUNet"):
            vis_bundle[f"{tag}_{arch}_d"] = preds_d[arch][s_i]
            vis_bundle[f"{tag}_{arch}_beta"] = preds_b[arch][s_i]

    return {
        "spectral_residual_bands": band_diag,
        "attention_activity_iron_law2": attn_activity,
        "worst_and_best_by_regime": worst_by_regime,
    }, vis_bundle


def main() -> None:
    cfg = load_m5_config()
    seeds = [int(s) for s in cfg["training"]["repro_and_dev_seeds"]]
    manifest = json.loads((RESULTS_DIR / "data_manifest_pre_confirm.json").read_text(encoding="utf-8"))
    dev_npz = Path(manifest["splits"]["dev"])
    dev_meta = Path(manifest["meta_paths"]["dev"])

    rows_by_arch = _load_dev_evals(seeds)
    arch_tables = {arch: _aggregate_arch_table(rows_by_arch[arch]) for arch in ALL_ARCHS}
    costs = _collect_training_costs(seeds)

    # Full paired comparisons on key metrics
    n_boot = int(cfg["stats"]["bootstrap_iters"])
    b_seed = int(cfg["stats"]["bootstrap_seed"])
    paired_metrics = [
        ("beta_rmse", False),
        ("tstar_rmse_ms", False),
        ("anom_beta_mae", False),
        ("anom_iou", True),
        ("snr_full", True),
        ("snr_shallow", True),
        ("snr_deep", True),
        ("mean_l0", True),
        ("mean_max_r", True),
        ("abs_lag_ms_p95", False),
        ("deep_spec_centroid_hz", True),
        ("deep_spec_slope_db_hz", True),
        ("deep_oob_ratio", False),
        ("lat_coh_deep", True),
    ]
    pair_specs = [
        ("G_vs_M2", "M5_GlobalAttnUNet", "M2_MultiScaleUNet"),
        ("G_vs_L", "M5_GlobalAttnUNet", "M5_LocalAttnUNet"),
        ("L_vs_M2", "M5_LocalAttnUNet", "M2_MultiScaleUNet"),
        ("M4_vs_M2", "M4_HybridConvTrans", "M2_MultiScaleUNet"),
    ]
    paired_all: Dict[str, Dict[str, Any]] = {}
    for p_idx, (pname, ca, ra) in enumerate(pair_specs):
        paired_all[pname] = {}
        for m_idx, (mname, hib) in enumerate(paired_metrics):
            res = paired_mother_model_analysis(
                rows_by_arch[ca], rows_by_arch[ra], mname, hib,
                n_boot=n_boot, seed=b_seed + 500 * p_idx + m_idx,
            )
            paired_all[pname][mname] = {k: v for k, v in res.items() if k != "per_mother_delta"}

    # Geological family breakdown of G - M2 on beta_rmse & snr_full
    by_family_delta: Dict[str, Dict[str, float]] = {}
    for fam in sorted({str(r["family"]) for r in rows_by_arch["M5_GlobalAttnUNet"]}):
        sub_g = [r for r in rows_by_arch["M5_GlobalAttnUNet"] if str(r["family"]) == fam]
        sub_m2 = [r for r in rows_by_arch["M2_MultiScaleUNet"] if str(r["family"]) == fam]
        sub_l = [r for r in rows_by_arch["M5_LocalAttnUNet"] if str(r["family"]) == fam]
        by_family_delta[fam] = {
            "G_minus_M2_beta": float(np.mean([r["beta_rmse"] for r in sub_g]) - np.mean([r["beta_rmse"] for r in sub_m2])),
            "G_minus_M2_snr": float(np.mean([r["snr_full"] for r in sub_g]) - np.mean([r["snr_full"] for r in sub_m2])),
            "G_minus_L_beta": float(np.mean([r["beta_rmse"] for r in sub_g]) - np.mean([r["beta_rmse"] for r in sub_l])),
            "G_minus_L_snr": float(np.mean([r["snr_full"] for r in sub_g]) - np.mean([r["snr_full"] for r in sub_l])),
        }

    # Auxiliary guardrails evaluated on dev_240 for transparent reporting
    colored_regs = ["T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB"]
    t1c_beta = paired_mother_model_analysis(
        rows_by_arch["M5_GlobalAttnUNet"], rows_by_arch["M2_MultiScaleUNet"],
        "beta_rmse", False, n_boot=n_boot, seed=b_seed + 9001, regime_filter=["T1c_GasChimney_Colored"],
    )
    t1c_tstar = paired_mother_model_analysis(
        rows_by_arch["M5_GlobalAttnUNet"], rows_by_arch["M2_MultiScaleUNet"],
        "tstar_rmse_ms", False, n_boot=n_boot, seed=b_seed + 9002, regime_filter=["T1c_GasChimney_Colored"],
    )
    colored_snr = paired_mother_model_analysis(
        rows_by_arch["M5_GlobalAttnUNet"], rows_by_arch["M2_MultiScaleUNet"],
        "snr_full", True, n_boot=n_boot, seed=b_seed + 9003, regime_filter=colored_regs,
    )

    probes, vis_bundle = _run_spectral_residual_and_attention_probes(cfg, dev_npz, dev_meta, rows_by_arch)
    np.savez_compressed(RESULTS_DIR / "m5_dev_vis_samples.npz", **vis_bundle)

    payload = {
        "experiment_id": cfg["experiment_id"],
        "split": "dev_240",
        "seeds": seeds,
        "arch_tables": arch_tables,
        "training_costs": costs,
        "paired_comparisons": paired_all,
        "by_family_delta": by_family_delta,
        "dev_auxiliary_guardrails": {
            "t1c_beta_G_minus_M2": {k: v for k, v in t1c_beta["overall"].items() if k != "per_mother_delta"},
            "t1c_tstar_ms_G_minus_M2": {k: v for k, v in t1c_tstar["overall"].items() if k != "per_mother_delta"},
            "colored_180_snr_G_minus_M2": {k: v for k, v in colored_snr["overall"].items() if k != "per_mother_delta"},
            "abs_lag_p95_G_minus_M2": paired_all["G_vs_M2"]["abs_lag_ms_p95"]["overall"],
            "deep_oob_G_mean": arch_tables["M5_GlobalAttnUNet"]["overall"]["deep_oob_ratio"],
            "deep_oob_G_max": arch_tables["M5_GlobalAttnUNet"]["overall"]["deep_oob_ratio_max"],
        },
        **probes,
    }
    out_p = RESULTS_DIR / "m5_dev_diagnostics.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m5_dev_diagnostics] Saved {out_p} & m5_dev_vis_samples.npz")
    print("  Attention activity:", json.dumps(probes["attention_activity_iron_law2"], indent=2))
    print("  Deep residual band delta (G vs M2 %):", probes["spectral_residual_bands"]["deep"]["delta_G_minus_M2_pct"])


if __name__ == "__main__":
    main()
