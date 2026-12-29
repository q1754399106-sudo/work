"""Comprehensive Post-Confirm Diagnostics for M5.2 on confirm_480 (5 seeds x 3 archs).

Computes without touching any frozen file:
1. Full 16-metric table & seed SD for M2_MultiScaleUNet, M52_ZeroGate_G, M52_ZeroGate_L on confirm_480.
2. Per-regime (4) and per-family (6) breakdowns + LOSO sensitivity summary.
3. Shallow/deep 5-band spectral residual error power changes vs M2 across all 480 sections x 5 seeds.
4. Bottleneck attention activity (entropy, vertical/lateral span, nonlocal mass, ||delta_b||/||b||)
   and wave_gate (|tanh(alpha)|) comparison between M52_ZeroGate_G and M52_ZeroGate_L.
5. Representative & worst-case section waveforms/Q-fields saved to results/m52_confirm_vis_samples.npz.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

M52_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M52_ROOT / "scripts"))

from m52_config import ensure_baseline_on_syspath, load_m52_config  # noqa: E402
from m52_models import build_2d_attn_mask  # noqa: E402
from m52_train import load_m52_checkpoint  # noqa: E402

ensure_baseline_on_syspath()
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402

CONFIRM_ARCHS = ["M2_MultiScaleUNet", "M52_ZeroGate_G", "M52_ZeroGate_L"]
BANDS_HZ = [
    ("5_20Hz", 5.0, 20.0),
    ("20_40Hz", 20.0, 40.0),
    ("40_65Hz", 40.0, 65.0),
    ("65_85Hz", 65.0, 85.0),
    ("85_125Hz_OOB", 85.0, 125.1),
]


def _band_error_powers(d_pred: np.ndarray, d_truth: np.ndarray, dt: float) -> Dict[str, Dict[str, float]]:
    nt = d_truth.shape[0]
    half = nt // 2
    out: Dict[str, Dict[str, float]] = {}
    for wname, sl in [("shallow", slice(0, half)), ("deep", slice(half, nt))]:
        err = d_pred[sl].astype(np.float64) - d_truth[sl].astype(np.float64)
        freqs = np.fft.rfftfreq(err.shape[0], d=dt)
        spec_e = np.mean(np.abs(np.fft.rfft(err, axis=0)) ** 2, axis=1)
        out[wname] = {bname: float(np.sum(spec_e[(freqs >= f0) & (freqs < f1)])) for bname, f0, f1 in BANDS_HZ}
    return out


def _agg_arch(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = [
        "beta_rmse", "beta_mae", "q_mae", "q_mape_pct", "tstar_rmse_ms", "anom_iou",
        "snr_full", "snr_shallow", "snr_deep", "mean_l0", "mean_max_r",
        "abs_lag_ms_p95", "deep_spec_centroid_hz", "deep_spec_slope_db_hz",
        "deep_oob_ratio", "lat_coh_deep",
    ]
    by_seed: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    by_reg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append(r)
        by_reg[str(r["test_regime"])].append(r)
        by_fam[str(r["family"])].append(r)

    overall: Dict[str, float] = {}
    seed_sd: Dict[str, float] = {}
    for m in metrics:
        vals = [float(r[m]) for r in rows if np.isfinite(float(r[m]))]
        overall[m] = float(np.mean(vals))
        s_means = [float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))])) for rs in by_seed.values()]
        seed_sd[m] = float(np.std(s_means, ddof=1)) if len(s_means) > 1 else 0.0
    overall["deep_oob_max"] = float(np.max([float(r["deep_oob_ratio"]) for r in rows]))

    reg_out = {
        reg: {m: float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))]))
              for m in ["beta_rmse", "tstar_rmse_ms", "snr_full", "deep_oob_ratio", "mean_l0", "abs_lag_ms_p95"]}
        for reg, rs in sorted(by_reg.items())
    }
    fam_out = {
        fam: {m: float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))]))
              for m in ["beta_rmse", "snr_full"]}
        for fam, rs in sorted(by_fam.items())
    }
    per_seed = {
        str(sd): {m: float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))]))
                  for m in ["beta_rmse", "snr_full", "tstar_rmse_ms", "deep_oob_ratio", "mean_l0"]}
        for sd, rs in sorted(by_seed.items())
    }
    return {"overall": overall, "seed_sd": seed_sd, "by_regime": reg_out, "by_family": fam_out, "per_seed": per_seed}


@torch.no_grad()
def main() -> None:
    cfg = load_m52_config()
    manifest = json.loads((M52_ROOT / "results" / "m52_refs_manifest.json").read_text(encoding="utf-8"))
    conf_sum = json.loads((M52_ROOT / "results" / "m52_confirm_M52_ZeroGate_G_480_summary.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in cfg["training"]["confirm_seeds"]]
    dt = float(cfg["grid"]["dt"])

    # 1. Load all 15 confirm eval JSONs
    rows_by_arch: Dict[str, List[Dict[str, Any]]] = {a: [] for a in CONFIRM_ARCHS}
    for arch in CONFIRM_ARCHS:
        for sd in seeds:
            ep = M52_ROOT / "results" / "eval_runs" / f"m52conf__{arch}__S{sd}__confirm_480.json"
            ev = json.loads(ep.read_text(encoding="utf-8"))
            rows_by_arch[arch].extend(ev["per_section"])

    arch_tables = {a: _agg_arch(rows_by_arch[a]) for a in CONFIRM_ARCHS}

    # 2. Spectral band residual power & attention activity on confirm_480
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conf_npz = Path(manifest["splits"]["confirm_480"])
    z = np.load(conf_npz)
    D_obs = z["D_obs"]
    D_sta = z["D_sta"]
    beta_true = z["beta_true"]
    metas = json.loads(Path(manifest["meta_paths"]["confirm_480"]).read_text(encoding="utf-8"))

    # Stratified 24-section subset (1 per stratum) for attention activity
    seen_st = set()
    attn_idx: List[int] = []
    for i, m in enumerate(metas):
        st = f"{m['test_regime']}__{m['family']}"
        if st not in seen_st:
            seen_st.add(st)
            attn_idx.append(i)
    attn_idx.sort()

    # Select 4 visualization samples: best G-vs-M2 SNR (T1a), T1c gas chimney median/win, worst G-vs-M2 beta (T1d), worst G-vs-L beta (T1c/T1d)
    mid_to_idx = {m["mother_model_id"]: i for i, m in enumerate(metas)}
    worst = conf_sum["adjudication"]["worst_case_by_regime"]
    vis_ids = [
        worst["T1c_GasChimney_Colored"]["worst_beta_delta"]["mother_model_id"],
        worst["T1d_SevereNoise_0_5dB"]["worst_snr_delta"]["mother_model_id"],
    ]
    # Also find best G-vs-M2 SNR section in T1a and best L-vs-G beta section in T1c
    by_mid_g = defaultdict(list)
    by_mid_m2 = defaultdict(list)
    by_mid_l = defaultdict(list)
    for r in rows_by_arch["M52_ZeroGate_G"]:
        by_mid_g[r["mother_model_id"]].append(r)
    for r in rows_by_arch["M2_MultiScaleUNet"]:
        by_mid_m2[r["mother_model_id"]].append(r)
    for r in rows_by_arch["M52_ZeroGate_L"]:
        by_mid_l[r["mother_model_id"]].append(r)

    best_t1a_mid = max(
        [m["mother_model_id"] for m in metas if m["test_regime"] == "T1a_White_5_15dB"],
        key=lambda mid: np.mean([r["snr_full"] for r in by_mid_g[mid]]) - np.mean([r["snr_full"] for r in by_mid_m2[mid]]),
    )
    best_l_t1c_mid = max(
        [m["mother_model_id"] for m in metas if m["test_regime"] == "T1c_GasChimney_Colored"],
        key=lambda mid: np.mean([r["beta_rmse"] for r in by_mid_g[mid]]) - np.mean([r["beta_rmse"] for r in by_mid_l[mid]]),
    )
    vis_mids = [best_t1a_mid, best_l_t1c_mid, vis_ids[0], vis_ids[1]]
    # Ensure unique
    vis_mids = list(dict.fromkeys(vis_mids))
    vis_indices = [mid_to_idx[mid] for mid in vis_mids]

    ckpt_dir = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m52_confirm"
    H, W = 32, 16
    t_coord = torch.arange(H, device=device, dtype=torch.float32).repeat_interleave(W)
    x_coord = torch.arange(W, device=device, dtype=torch.float32).repeat(H)
    dt_mat = torch.abs(t_coord[:, None] - t_coord[None, :]) * (dt * 8.0 * 1000.0)
    dx_mat = torch.abs(x_coord[:, None] - x_coord[None, :]) * 8.0
    outside_local = ~build_2d_attn_mask(H, W, scope="local", radius_t=2, radius_x=2, device=device)[0, 0]

    band_means: Dict[str, Dict[str, Dict[str, float]]] = {}
    attn_stats: Dict[str, Any] = {}
    vis_preds: Dict[str, Dict[str, np.ndarray]] = {a: {"d_hat": [], "beta_hat": []} for a in CONFIRM_ARCHS}

    for arch in CONFIRM_ARCHS:
        band_acc = {w: {b[0]: [] for b in BANDS_HZ} for w in ("shallow", "deep")}
        ent_l, nent_l, ts_l, xs_l, nl_l, r_l = [], [], [], [], [], []
        d_vis_acc = np.zeros((len(vis_indices), D_obs.shape[1], D_obs.shape[2]), dtype=np.float64)
        b_vis_acc = np.zeros((len(vis_indices), D_obs.shape[1], D_obs.shape[2]), dtype=np.float64)

        for sd in seeds:
            ck = ckpt_dir / f"m52conf__{arch}__S{sd}.pt"
            model, _ = load_m52_checkpoint(ck, device=device)
            preds = np.empty_like(D_obs)
            bpreds = np.empty_like(beta_true)
            for i0 in range(0, len(D_obs), 16):
                yb = torch.from_numpy(D_obs[i0 : i0 + 16]).to(device)
                xin = compute_multiband_features_torch(yb, dt=dt, include_spectral=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    out = model(xin)
                preds[i0 : i0 + 16] = out["d_hat"].float().cpu().numpy()
                bpreds[i0 : i0 + 16] = out["beta_hat"].float().cpu().numpy()

            d_vis_acc += preds[vis_indices] / float(len(seeds))
            b_vis_acc += bpreds[vis_indices] / float(len(seeds))

            for i in range(len(D_obs)):
                bp = _band_error_powers(preds[i], D_sta[i], dt=dt)
                for w in ("shallow", "deep"):
                    for bname, val in bp[w].items():
                        band_acc[w][bname].append(val)

            if arch != "M2_MultiScaleUNet":
                yb_a = torch.from_numpy(D_obs[attn_idx]).to(device)
                xin_a = compute_multiband_features_torch(yb_a, dt=dt, include_spectral=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    out_a = model(xin_a, return_attn=True)
                aw = out_a["attn_maps"][0].float()
                ent = -(aw * torch.log(aw.clamp_min(1e-12))).sum(dim=-1).mean().item()
                max_ent = float(np.log(512.0)) if arch.endswith("_G") else float(np.log(25.0))
                ent_l.append(ent)
                nent_l.append(ent / max_ent)
                ts_l.append(float((aw * dt_mat[None, None]).sum(dim=-1).mean().item()))
                xs_l.append(float((aw * dx_mat[None, None]).sum(dim=-1).mean().item()))
                nl_l.append(float((aw * outside_local.float()[None, None]).sum(dim=-1).mean().item()))
                r_l.append(float(out_a["delta_b_over_b_norm"]))

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        band_means[arch] = {w: {b: float(np.mean(vs)) for b, vs in bd.items()} for w, bd in band_acc.items()}
        vis_preds[arch]["d_hat"] = d_vis_acc.astype(np.float32)
        vis_preds[arch]["beta_hat"] = b_vis_acc.astype(np.float32)
        if arch != "M2_MultiScaleUNet":
            attn_stats[arch] = {
                "entropy_nats": float(np.mean(ent_l)),
                "normalized_entropy": float(np.mean(nent_l)),
                "mean_vertical_span_ms": float(np.mean(ts_l)),
                "mean_lateral_span_traces": float(np.mean(xs_l)),
                "mean_nonlocal_mass_outside_5x5": float(np.mean(nl_l)),
                "delta_b_over_b_norm": float(np.mean(r_l)),
            }

    rel_pct_vs_m2 = {
        arch: {
            w: {
                b: float(100.0 * (band_means[arch][w][b] - band_means["M2_MultiScaleUNet"][w][b]) / max(band_means["M2_MultiScaleUNet"][w][b], 1e-15))
                for b in band_means[arch][w]
            }
            for w in ("shallow", "deep")
        }
        for arch in ("M52_ZeroGate_G", "M52_ZeroGate_L")
    }

    # Save vis npz
    vis_npz_p = M52_ROOT / "results" / "m52_confirm_vis_samples.npz"
    np.savez(
        vis_npz_p,
        vis_indices=np.array(vis_indices, dtype=np.int32),
        D_obs=D_obs[vis_indices],
        D_sta=D_sta[vis_indices],
        beta_true=beta_true[vis_indices],
        M2_d=vis_preds["M2_MultiScaleUNet"]["d_hat"],
        M2_b=vis_preds["M2_MultiScaleUNet"]["beta_hat"],
        ZGG_d=vis_preds["M52_ZeroGate_G"]["d_hat"],
        ZGG_b=vis_preds["M52_ZeroGate_G"]["beta_hat"],
        ZGL_d=vis_preds["M52_ZeroGate_L"]["d_hat"],
        ZGL_b=vis_preds["M52_ZeroGate_L"]["beta_hat"],
    )

    vis_meta = []
    for mid, idx in zip(vis_mids, vis_indices):
        vis_meta.append({
            "mother_model_id": mid,
            "section_idx": int(idx),
            "test_regime": metas[idx]["test_regime"],
            "family": metas[idx]["family"],
            "snr_db": float(metas[idx]["snr_db"]),
            "M2_beta": float(np.mean([r["beta_rmse"] for r in by_mid_m2[mid]])),
            "ZGG_beta": float(np.mean([r["beta_rmse"] for r in by_mid_g[mid]])),
            "ZGL_beta": float(np.mean([r["beta_rmse"] for r in by_mid_l[mid]])),
            "M2_snr": float(np.mean([r["snr_full"] for r in by_mid_m2[mid]])),
            "ZGG_snr": float(np.mean([r["snr_full"] for r in by_mid_g[mid]])),
            "ZGL_snr": float(np.mean([r["snr_full"] for r in by_mid_l[mid]])),
        })

    # Compute train cost summary across the 15 confirm runs
    cost_by_arch: Dict[str, Any] = {}
    for arch in CONFIRM_ARCHS:
        rs = [t for t in conf_sum["train_summaries"] if t["arch_name"] == arch]
        wg_list = [t["best_wave_gate_stats"] for t in rs if t["best_wave_gate_stats"] is not None]
        cost_by_arch[arch] = {
            "n_params": int(rs[0]["n_params"]),
            "best_epochs": [int(t["best_epoch"]) for t in rs],
            "val_loss_mean": float(np.mean([t["best_val"]["val_loss"] for t in rs])),
            "mean_epoch_time_s": float(np.mean([t["mean_epoch_time_s"] for t in rs])),
            "mean_wall_min": float(np.mean([t["wall_time_s"] / 60.0 for t in rs])),
            "peak_vram_mean_mb": float(np.mean([t["peak_vram_mb"] for t in rs])),
            "peak_vram_max_mb": float(np.max([t["peak_vram_mb"] for t in rs])),
            "infer_ms_mean": float(np.mean([t["infer_ms_per_section"] for t in rs])),
            "wave_gate_abs_mean": float(np.mean([w["tanh_abs_mean"] for w in wg_list])) if wg_list else None,
            "wave_gate_abs_max_mean": float(np.mean([w["tanh_abs_max"] for w in wg_list])) if wg_list else None,
            "wave_gate_gt01_mean": float(np.mean([w["frac_channels_abs_gt_0_1"] for w in wg_list])) if wg_list else None,
        }

    out = {
        "confirm_arch_summary": arch_tables,
        "confirm_cost_and_gate": cost_by_arch,
        "band_error_power_mean": band_means,
        "band_error_rel_pct_vs_M2": rel_pct_vs_m2,
        "attention_activity": attn_stats,
        "vis_samples_meta": vis_meta,
    }
    out_p = M52_ROOT / "results" / "m52_confirm_diagnostics.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m52-confirm-diag] Saved {out_p} & {vis_npz_p}", flush=True)
    for arch in ("M52_ZeroGate_G", "M52_ZeroGate_L"):
        aa = attn_stats[arch]
        dp = rel_pct_vs_m2[arch]["deep"]
        sh = rel_pct_vs_m2[arch]["shallow"]
        cg = cost_by_arch[arch]
        print(
            f"  {arch:16s} | gate|tanh|={cg['wave_gate_abs_mean']:.4f} (max={cg['wave_gate_abs_max_mean']:.4f}) "
            f"| ent={aa['entropy_nats']:.3f} ({aa['normalized_entropy']:.3f}) tspan={aa['mean_vertical_span_ms']:.1f}ms nonloc={aa['mean_nonlocal_mass_outside_5x5']*100:.1f}% ||db||/||b||={aa['delta_b_over_b_norm']:.3f}"
        )
        print("    deep_err% vs M2   :", {k: round(v, 2) for k, v in dp.items()})
        print("    shallow_err% vs M2:", {k: round(v, 2) for k, v in sh.items()})


if __name__ == "__main__":
    main()
