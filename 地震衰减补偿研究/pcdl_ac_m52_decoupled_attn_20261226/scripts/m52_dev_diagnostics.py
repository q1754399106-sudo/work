"""Comprehensive M5.2-Dev Diagnostics (Spectral Bands, Attention Activity, WaveGate & Guardrails).

Does not alter any frozen file in PRE_RUN_HASHES.json and never touches confirm_*.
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
from m52_stats import paired_mother_model_analysis  # noqa: E402
from m52_train import load_m52_checkpoint  # noqa: E402

ensure_baseline_on_syspath()
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402


ALL_DEV_ARCHS = [
    "M2_MultiScaleUNet",
    "M4_HybridConvTrans",
    "M5_GlobalAttnUNet",
    "M5_LocalAttnUNet",
    "M52_QOnly_G",
    "M52_QOnly_L",
    "M52_ZeroGate_G",
    "M52_SharedParallel_G",
]

M52_NEW_ARCHS = [
    "M52_QOnly_G",
    "M52_QOnly_L",
    "M52_ZeroGate_G",
    "M52_SharedParallel_G",
]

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
        b_dict: Dict[str, float] = {}
        for bname, f0, f1 in BANDS_HZ:
            m = (freqs >= f0) & (freqs < f1)
            b_dict[bname] = float(np.sum(spec_e[m]))
        out[wname] = b_dict
    return out


def _load_all_dev_rows(manifest: Dict[str, Any], seeds: List[int]) -> Dict[str, List[Dict[str, Any]]]:
    rows: Dict[str, List[Dict[str, Any]]] = {}
    for arch in manifest["upstream_m51_refs"]:
        rows[arch] = []
        for item in manifest["upstream_m51_refs"][arch]:
            ev = json.loads((M52_ROOT / item["eval_json"]).read_text(encoding="utf-8"))
            rows[arch].extend(ev["per_section"])
    for arch in M52_NEW_ARCHS:
        rows[arch] = []
        for sd in seeds:
            ep = M52_ROOT / "results" / "eval_runs" / f"m52dev__{arch}__S{sd}__dev_240.json"
            ev = json.loads(ep.read_text(encoding="utf-8"))
            rows[arch].extend(ev["per_section"])
    return rows


def _aggregate_arch_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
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
        reg: {m: float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))])) for m in ["beta_rmse", "tstar_rmse_ms", "snr_full", "deep_oob_ratio", "mean_l0"]}
        for reg, rs in sorted(by_reg.items())
    }
    fam_out = {
        fam: {m: float(np.mean([float(r[m]) for r in rs if np.isfinite(float(r[m]))])) for m in ["beta_rmse", "snr_full"]}
        for fam, rs in sorted(by_fam.items())
    }
    return {"overall": overall, "seed_sd": seed_sd, "by_regime": reg_out, "by_family": fam_out}


@torch.no_grad()
def _run_spectral_and_attention_diagnostics(cfg: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = float(cfg["grid"]["dt"])
    seeds = [int(s) for s in cfg["training"]["dev_seeds"]]
    dev_npz = Path(manifest["splits"]["dev"])
    z = np.load(dev_npz)
    D_obs = z["D_obs"]
    D_sta = z["D_sta"]
    metas = json.loads(Path(manifest["meta_paths"]["dev"]).read_text(encoding="utf-8"))

    # Stratified 24-section subset (1 per stratum) for attention activity audit
    seen_st = set()
    attn_idx: List[int] = []
    for i, m in enumerate(metas):
        st = f"{m['test_regime']}__{m['family']}"
        if st not in seen_st:
            seen_st.add(st)
            attn_idx.append(i)
    attn_idx.sort()

    m2_cache = Path(str(cfg["resolved_m51_cache_dir"])) / "checkpoints" / "m50_repro"
    m52_cache = Path(str(cfg["resolved_cache_dir"])) / "checkpoints" / "m52_dev"

    # Compute M2 baseline band error power across all 240 sections x 3 seeds
    m2_band_acc = {w: {b[0]: [] for b in BANDS_HZ} for w in ("shallow", "deep")}
    for sd in seeds:
        ck = m2_cache / f"m50__M2_MultiScaleUNet__S{sd}.pt"
        model, _ = load_m52_checkpoint(ck, device=device)
        preds = np.empty_like(D_obs)
        for i0 in range(0, len(D_obs), 16):
            yb = torch.from_numpy(D_obs[i0 : i0 + 16]).to(device)
            xin = compute_multiband_features_torch(yb, dt=dt, include_spectral=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(xin)
            preds[i0 : i0 + 16] = out["d_hat"].float().cpu().numpy()
        for i in range(len(D_obs)):
            bp = _band_error_powers(preds[i], D_sta[i], dt=dt)
            for w in ("shallow", "deep"):
                for bname, val in bp[w].items():
                    m2_band_acc[w][bname].append(val)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    m2_band_mean = {w: {b: float(np.mean(vs)) for b, vs in bd.items()} for w, bd in m2_band_acc.items()}

    # Compute spectral band error changes + attention activity for all 4 M5.2 models
    H, W = 32, 16
    t_coord = torch.arange(H, device=device, dtype=torch.float32).repeat_interleave(W)
    x_coord = torch.arange(W, device=device, dtype=torch.float32).repeat(H)
    dt_mat = torch.abs(t_coord[:, None] - t_coord[None, :]) * (dt * 8.0 * 1000.0)  # ms
    dx_mat = torch.abs(x_coord[:, None] - x_coord[None, :]) * 8.0                  # traces
    outside_local = ~build_2d_attn_mask(H, W, scope="local", radius_t=2, radius_x=2, device=device)[0, 0]

    arch_diag: Dict[str, Any] = {}
    for arch in M52_NEW_ARCHS:
        band_acc = {w: {b[0]: [] for b in BANDS_HZ} for w in ("shallow", "deep")}
        ent_list, norm_ent_list, tspan_list, xspan_list, nonloc_list, ratio_list = [], [], [], [], [], []

        for sd in seeds:
            ck = m52_cache / f"m52dev__{arch}__S{sd}.pt"
            model, _ = load_m52_checkpoint(ck, device=device)
            # Full 240 spectral residual
            preds = np.empty_like(D_obs)
            for i0 in range(0, len(D_obs), 16):
                yb = torch.from_numpy(D_obs[i0 : i0 + 16]).to(device)
                xin = compute_multiband_features_torch(yb, dt=dt, include_spectral=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    out = model(xin)
                preds[i0 : i0 + 16] = out["d_hat"].float().cpu().numpy()
            for i in range(len(D_obs)):
                bp = _band_error_powers(preds[i], D_sta[i], dt=dt)
                for w in ("shallow", "deep"):
                    for bname, val in bp[w].items():
                        band_acc[w][bname].append(val)

            # 24-stratum attention activity
            yb_a = torch.from_numpy(D_obs[attn_idx]).to(device)
            xin_a = compute_multiband_features_torch(yb_a, dt=dt, include_spectral=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out_a = model(xin_a, return_attn=True)
            aw = out_a["attn_maps"][0].float()  # (24, 4, 512, 512)
            eps = 1e-12
            ent = -(aw * torch.log(aw.clamp_min(eps))).sum(dim=-1).mean().item()
            max_ent = float(np.log(512.0)) if arch.endswith("_G") else float(np.log(25.0))
            ent_list.append(ent)
            norm_ent_list.append(ent / max_ent)
            tspan_list.append(float((aw * dt_mat[None, None]).sum(dim=-1).mean().item()))
            xspan_list.append(float((aw * dx_mat[None, None]).sum(dim=-1).mean().item()))
            nonloc_list.append(float((aw * outside_local.float()[None, None]).sum(dim=-1).mean().item()))
            ratio_list.append(float(out_a["delta_b_over_b_norm"]))

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        band_mean = {w: {b: float(np.mean(vs)) for b, vs in bd.items()} for w, bd in band_acc.items()}
        rel_pct = {
            w: {b: float(100.0 * (band_mean[w][b] - m2_band_mean[w][b]) / max(m2_band_mean[w][b], 1e-15)) for b in band_mean[w]}
            for w in ("shallow", "deep")
        }
        arch_diag[arch] = {
            "band_error_rel_pct_vs_M2": rel_pct,
            "attention_activity": {
                "entropy_nats": float(np.mean(ent_list)),
                "normalized_entropy": float(np.mean(norm_ent_list)),
                "mean_vertical_span_ms": float(np.mean(tspan_list)),
                "mean_lateral_span_traces": float(np.mean(xspan_list)),
                "mean_nonlocal_mass_outside_5x5": float(np.mean(nonloc_list)),
                "delta_b_over_b_norm": float(np.mean(ratio_list)),
            },
        }
    return {"M2_band_power_mean": m2_band_mean, "by_arch": arch_diag}


def main() -> None:
    cfg = load_m52_config()
    manifest = json.loads((M52_ROOT / "results" / "m52_refs_manifest.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in cfg["training"]["dev_seeds"]]
    all_rows = _load_all_dev_rows(manifest, seeds)

    arch_tables = {arch: _aggregate_arch_metrics(all_rows[arch]) for arch in ALL_DEV_ARCHS}

    # Auxiliary guardrails (C3-style dev preview) for all 3 M5.2 global candidates vs M2
    guardrails: Dict[str, Any] = {}
    for idx, cand in enumerate(["M52_QOnly_G", "M52_ZeroGate_G", "M52_SharedParallel_G"]):
        t1c_b = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "beta_rmse", False, n_boot=5000, seed=67001 + 10 * idx, regime_filter=["T1c_GasChimney_Colored"])
        t1c_ts = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "tstar_rmse_ms", False, n_boot=5000, seed=67002 + 10 * idx, regime_filter=["T1c_GasChimney_Colored"])
        col_s = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "snr_full", True, n_boot=5000, seed=67003 + 10 * idx, regime_filter=["T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB"])
        lag95 = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "abs_lag_ms_p95", False, n_boot=5000, seed=67004 + 10 * idx)
        oob = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "deep_oob_ratio", False, n_boot=5000, seed=67005 + 10 * idx)
        l0 = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "mean_l0", True, n_boot=5000, seed=67006 + 10 * idx)
        maxr = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "mean_max_r", True, n_boot=5000, seed=67007 + 10 * idx)
        sh_s = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "snr_shallow", True, n_boot=5000, seed=67008 + 10 * idx)
        dp_s = paired_mother_model_analysis(all_rows[cand], all_rows["M2_MultiScaleUNet"], "snr_deep", True, n_boot=5000, seed=67009 + 10 * idx)
        guardrails[cand] = {
            "t1c_beta": t1c_b["overall"],
            "t1c_tstar": t1c_ts["overall"],
            "colored_pool_snr": col_s["overall"],
            "abs_lag_ms_p95": lag95["overall"],
            "deep_oob_ratio": oob["overall"],
            "deep_oob_max": float(np.max([float(r["deep_oob_ratio"]) for r in all_rows[cand]])),
            "mean_l0": l0["overall"],
            "mean_max_r": maxr["overall"],
            "snr_shallow": sh_s["overall"],
            "snr_deep": dp_s["overall"],
        }

    spec_attn = _run_spectral_and_attention_diagnostics(cfg, manifest)

    out = {
        "arch_summary_8_models": arch_tables,
        "dev_guardrails_vs_M2": guardrails,
        "spectral_and_attention": spec_attn,
    }
    out_p = M52_ROOT / "results" / "m52_dev_diagnostics.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[m52-dev-diag] Saved {out_p}", flush=True)

    # Print compact diagnostic summary
    for arch in M52_NEW_ARCHS:
        aa = spec_attn["by_arch"][arch]["attention_activity"]
        sp = spec_attn["by_arch"][arch]["band_error_rel_pct_vs_M2"]["deep"]
        print(
            f"  {arch:22s} | ent={aa['entropy_nats']:.3f} ({aa['normalized_entropy']:.3f}) "
            f"tspan={aa['mean_vertical_span_ms']:.1f}ms nonloc={aa['mean_nonlocal_mass_outside_5x5']*100:.1f}% "
            f"||db||/||b||={aa['delta_b_over_b_norm']:.3f} | deep_err%: "
            + ", ".join(f"{k}={v:+.2f}%" for k, v in sp.items())
        )
    print("=== C3-STYLE DEV GUARDRAILS vs M2 ===")
    for cand, g in guardrails.items():
        print(
            f"  {cand:22s} | T1c dB={g['t1c_beta']['mean_delta']:+.4f} dt*={g['t1c_tstar']['mean_delta']:+.4f} | "
            f"colSNR={g['colored_pool_snr']['mean_delta']:+.4f} | dL0={g['mean_l0']['mean_delta']:+.4f} | "
            f"dlag95={g['abs_lag_ms_p95']['mean_delta']:+.4f} | OOB={g['deep_oob_ratio']['cand_mean']:.5f} (d={g['deep_oob_ratio']['mean_delta']:+.5f}, max={g['deep_oob_max']:.5f}) | "
            f"sh={g['snr_shallow']['mean_delta']:+.4f} dp={g['snr_deep']['mean_delta']:+.4f}"
        )


if __name__ == "__main__":
    main()
