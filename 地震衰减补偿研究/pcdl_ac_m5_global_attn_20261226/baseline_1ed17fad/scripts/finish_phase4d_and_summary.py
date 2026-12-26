"""Standalone Phase 4D (ERF/Attention/Latency with fixed 2D broadcast) + Master Summary Completion.

Preserves 100% zero SHA-256 drift of all 10 frozen files in PRE_RUN_HASHES.json by importing
frozen `_compute_master_summary_and_gates` without modifying `run_all_experiments.py`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from baselines_jointq import aci_2d_varq_unsupervised, estimate_q_specratio_2d
from datasets_multisurvey import generate_all_datasets, load_config
from models_jointq import count_parameters
from physics_jointq import compute_multiband_features_torch
from run_all_experiments import (
    RESULTS_DIR,
    _compute_master_summary_and_gates,
    _infer_split,
    _load_split,
    _load_trained_model,
)


def main() -> None:
    cfg = load_config()
    manifest = generate_all_datasets(cfg, force=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = float(cfg["grid"]["dt"])  # type: ignore[index]
    f_ref = float(cfg["grid"]["f_ref_hz"])  # type: ignore[index]
    archs: List[str] = list(cfg["models"]["architectures"])  # type: ignore[index]
    seeds: List[int] = [int(s) for s in cfg["training"]["seeds"]]  # type: ignore[index]

    id_arrs, id_metas = _load_split(Path(manifest["test_id"]))
    marm_arrs, marm_metas = _load_split(Path(manifest["test_ood_marmousi2"]))
    gsls_arrs, _ = _load_split(Path(manifest["test_zic_gsls"]))

    # 1. Build sample_visualizations.npz (for Fig 2 & Fig 5)
    idx_chimney = next(i for i, m in enumerate(id_metas) if m.get("test_regime") == "T1c_GasChimney_Colored")
    idx_marm_col = next(i for i, m in enumerate(marm_metas) if m.get("test_regime") == "T2a_Marmousi2_ColoredCoh")
    idx_gsls = 0

    sample_vis: Dict[str, np.ndarray] = {
        "chimney_obs": id_arrs["D_obs"][idx_chimney],
        "chimney_sta": id_arrs["D_sta"][idx_chimney],
        "chimney_beta": id_arrs["beta_true"][idx_chimney],
        "marm_obs": marm_arrs["D_obs"][idx_marm_col],
        "marm_sta": marm_arrs["D_sta"][idx_marm_col],
        "marm_beta": marm_arrs["beta_true"][idx_marm_col],
        "gsls_obs": gsls_arrs["D_obs"][idx_gsls],
        "gsls_sta": gsls_arrs["D_sta"][idx_gsls],
        "gsls_beta": gsls_arrs["beta_true"][idx_gsls],
    }
    b_lsr_ch, _ = estimate_q_specratio_2d(sample_vis["chimney_obs"], dt=dt)
    d_lsr_ch, _ = aci_2d_varq_unsupervised(sample_vis["chimney_obs"], 100.0 / b_lsr_ch, dt=dt, f_ref=f_ref, n_blocks=8)
    sample_vis["chimney_lsr_beta"] = b_lsr_ch.astype(np.float32)
    sample_vis["chimney_lsr_d"] = d_lsr_ch.astype(np.float32)

    # 2. Phase 4D: ERF (properly 2D-broadcast!), Attention Stats, & Latency/VRAM
    t1c_idx = [i for i, m in enumerate(id_metas) if m.get("test_regime") == "T1c_GasChimney_Colored"][:10]
    interp_res: Dict[str, object] = {}

    for arch in archs:
        rid = f"{arch}__N1200__spec8__joint__S{seeds[0]}"
        ckpt_p = Path(str(cfg["cache_dir"])) / "checkpoints" / f"{rid}.pt"
        model, _ = _load_trained_model(ckpt_p, device)

        # Save visualization predictions for this architecture (seed 61001)
        dp_ch, bp_ch = _infer_split(model, id_arrs["D_obs"][idx_chimney : idx_chimney + 1], dt=dt, include_spectral=True, device=device)
        sample_vis[f"chimney_{arch}_d"] = dp_ch[0]
        sample_vis[f"chimney_{arch}_beta"] = bp_ch[0]
        dp_ma, bp_ma = _infer_split(model, marm_arrs["D_obs"][idx_marm_col : idx_marm_col + 1], dt=dt, include_spectral=True, device=device)
        sample_vis[f"marm_{arch}_d"] = dp_ma[0]
        sample_vis[f"marm_{arch}_beta"] = bp_ma[0]
        dp_gs, bp_gs = _infer_split(model, gsls_arrs["D_obs"][idx_gsls : idx_gsls + 1], dt=dt, include_spectral=True, device=device)
        sample_vis[f"gsls_{arch}_d"] = dp_gs[0]
        sample_vis[f"gsls_{arch}_beta"] = bp_gs[0]

        # Effective Receptive Field (ERF) for beta_hat at deep shadow center (t=180, x=64)
        erf_acc = np.zeros((256, 128), dtype=np.float64)
        for idx_s in t1c_idx:
            y = torch.from_numpy(id_arrs["D_obs"][idx_s : idx_s + 1]).to(device).requires_grad_(True)
            x_in = compute_multiband_features_torch(y, dt=dt, include_spectral=True)
            out = model(x_in)
            target_val = out["beta_hat"][0, 176:184, 60:68].mean()
            grad_y = torch.autograd.grad(target_val, y)[0][0].detach().abs().cpu().numpy()
            erf_acc += grad_y / max(float(np.sum(grad_y)), 1e-12)
        erf_map = erf_acc / len(t1c_idx)
        sample_vis[f"erf_{arch}"] = erf_map.astype(np.float32)

        # Properly broadcast 2D coordinate grids to (256, 128)
        t_grid, x_grid = np.meshgrid(np.arange(256, dtype=np.float64), np.arange(128, dtype=np.float64), indexing="ij")
        dt_abs = (np.abs(t_grid - 180.0) * (dt * 1000.0)).ravel()
        dx_abs = np.abs(x_grid - 64.0).ravel()
        w_flat = erf_map.ravel()
        w_flat = w_flat / max(float(np.sum(w_flat)), 1e-12)

        order_t = np.argsort(dt_abs)
        cdf_t = np.cumsum(w_flat[order_t])
        erf_t50_ms = float(dt_abs[order_t[min(int(np.searchsorted(cdf_t, 0.50)), len(dt_abs) - 1)]])
        erf_t90_ms = float(dt_abs[order_t[min(int(np.searchsorted(cdf_t, 0.90)), len(dt_abs) - 1)]])

        order_x = np.argsort(dx_abs)
        cdf_x = np.cumsum(w_flat[order_x])
        erf_x50_tr = float(dx_abs[order_x[min(int(np.searchsorted(cdf_x, 0.50)), len(dx_abs) - 1)]])
        erf_x90_tr = float(dx_abs[order_x[min(int(np.searchsorted(cdf_x, 0.90)), len(dx_abs) - 1)]])

        shallow_mass = float(np.sum(erf_map[:64, :]))
        far_flank_mass = float(np.sum(erf_map[:, :24]) + np.sum(erf_map[:, 104:]))

        # Transformer global attention stats (M3 & M4)
        attn_stats: Dict[str, object] = {}
        if arch in ("M3_PureGlobalViT", "M4_HybridConvTrans"):
            ent_layers: List[float] = []
            dt_span_layers: List[float] = []
            dx_span_layers: List[float] = []
            shallow_attn_layers: List[float] = []
            attn_vis_map = None
            with torch.no_grad():
                for k_i, idx_s in enumerate(t1c_idx):
                    y = torch.from_numpy(id_arrs["D_obs"][idx_s : idx_s + 1]).to(device)
                    x_in = compute_multiband_features_torch(y, dt=dt, include_spectral=True)
                    out = model(x_in, return_attn=True)
                    H, W = out["token_grid"]  # type: ignore[misc]
                    amaps = out["attn_maps"]
                    ty = torch.linspace(0.0, 1.0, H, device=device) * (256 * dt * 1000.0)
                    tx = torch.linspace(0.0, 1.0, W, device=device) * 128.0
                    gy, gx = torch.meshgrid(ty, tx, indexing="ij")
                    gy_f, gx_f = gy.reshape(-1), gx.reshape(-1)
                    dist_t = torch.abs(gy_f.unsqueeze(1) - gy_f.unsqueeze(0))
                    dist_x = torch.abs(gx_f.unsqueeze(1) - gx_f.unsqueeze(0))
                    shallow_toks = (gy_f <= 256.0).float()
                    deep_toks = gy_f >= 512.0

                    if k_i == 0:
                        ent_layers = [0.0] * len(amaps)
                        dt_span_layers = [0.0] * len(amaps)
                        dx_span_layers = [0.0] * len(amaps)
                        shallow_attn_layers = [0.0] * len(amaps)

                    for li, aw in enumerate(amaps):
                        aw_m = aw[0].mean(dim=0)
                        ent = -(aw_m * torch.log(aw_m.clamp_min(1e-9))).sum(dim=-1).mean().item()
                        ent_norm = ent / math.log(float(H * W))
                        ent_layers[li] += ent_norm / len(t1c_idx)
                        dt_span_layers[li] += float((aw_m * dist_t).sum(dim=-1).mean().item()) / len(t1c_idx)
                        dx_span_layers[li] += float((aw_m * dist_x).sum(dim=-1).mean().item()) / len(t1c_idx)
                        sh_mass = float((aw_m[deep_toks] * shallow_toks.unsqueeze(0)).sum(dim=-1).mean().item())
                        shallow_attn_layers[li] += sh_mass / len(t1c_idx)

                    if k_i == 0:
                        q_idx = int(0.70 * H) * W + (W // 2)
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

        # Latency & VRAM benchmarks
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
        print(f"[4D] {arch:20s}: t50/t90={erf_t50_ms:.0f}/{erf_t90_ms:.0f}ms, x50/x90={erf_x50_tr:.0f}/{erf_x90_tr:.0f}tr, top25%={100*shallow_mass:.1f}%", flush=True)

    (RESULTS_DIR / "interpretability_eval.json").write_text(json.dumps(interp_res, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(RESULTS_DIR / "sample_visualizations.npz", **sample_vis)

    # 3. Reload all 46 eval_runs JSONs and run frozen master summary + gate verifier
    all_run_evals = {}
    for p in sorted((RESULTS_DIR / "eval_runs").glob("*_eval.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        all_run_evals[str(d["run_id"])] = d
    print(f"[4E] Loaded {len(all_run_evals)} evaluated runs -> computing frozen master summary & gates...", flush=True)
    _compute_master_summary_and_gates(all_run_evals, cfg)


if __name__ == "__main__":
    main()
