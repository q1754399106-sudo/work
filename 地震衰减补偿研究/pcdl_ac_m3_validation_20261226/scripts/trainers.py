"""Fast-CUDA Unified Trainer & Diagnostic Engine for Round 6 M3 Validation (Stage 0 / Stage 1 / Stage 2).

Features:
- Fast CUDA mode (`cudnn.benchmark=True`, ~3-4x faster than Round 5 warn_only deterministic mode)
  with strict paired RNG seeding across arms; strict deterministic mode enforced on CPU unit tests.
- Supports all Stage 0/1/2 Factor C recipes (`off`, `fixed`, `learnable`, `sigma_adaptive`),
  placements (`after_lat`, `after_hqs`, `after_lat_2sub`, `post`, `post_2sub`),
  `lam_lat_mode` (`floor`, `nofloor`, `zero`), and causal dip-ablation (`c_flat_slope=True`).
- Records fixed-epoch predictions (`ep50` and `ep85`, both guaranteed reached before Morozov early stop),
  stage-by-stage physics & lateral dynamics (`stage_data_res`, `stage_lat_R`, `infer_stage_update_ratio`,
  `infer_stage_eta`, `stage_etas_final`), `tiled_vs_full_rel_diff`, wall-clock timings, and peak VRAM.
- Includes `infer_zero_shot` (D1), `train_multiwell_ss_model` (Volve 2-Fold SS with Factor C support),
  and `benchmark_scaling` (D2 latency & peak VRAM with Factor C support).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from baselines import aci_1d_tw_unsupervised
from models import (
    build_combo_model,
    compute_single_band_R_torch,
    compute_tile_c2_weights,
    dip_steered_lateral_loss,
    oob_nullspace_loss,
    precompute_hqs_context,
)
from physics_ops import estimate_noise_sigma


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int, device: Optional[torch.device] = None, fast_cuda: bool = True) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    dev = device or get_device()
    if dev.type == "cpu":
        torch.use_deterministic_algorithms(True, warn_only=False)
    elif fast_cuda:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def compute_lam_lat(
    sigma_est: float,
    lam_lat_mode: str = "nofloor",
    alpha: float = 0.20,
    sigma_floor: float = 0.10,
) -> float:
    m = str(lam_lat_mode)
    if m == "floor":
        return float(alpha) * max(float(sigma_est), float(sigma_floor))
    if m == "nofloor":
        return float(alpha) * float(sigma_est)
    if m == "zero":
        return 0.0
    raise ValueError(f"Unknown lam_lat_mode: {lam_lat_mode}")


def resolve_c_params(
    c_mode: str,
    sigma_est: float,
    eta_max: float = 0.01,
    rms_ratio_cap: float = 0.02,
    c_sigma_scale: float = 0.15,
    eta_init: float = 0.03,
    eta_max_cap: float = 0.10,
) -> Dict[str, object]:
    m = str(c_mode)
    if m == "off":
        return {
            "stage_update": False,
            "learn_stage_eta": False,
            "eta_max": 0.0,
            "rms_ratio_cap": float(rms_ratio_cap),
            "eta_init": float(eta_init),
            "eta_max_cap": float(eta_max_cap),
        }
    if m == "fixed":
        return {
            "stage_update": True,
            "learn_stage_eta": False,
            "eta_max": float(eta_max),
            "rms_ratio_cap": float(rms_ratio_cap),
            "eta_init": float(eta_init),
            "eta_max_cap": float(eta_max_cap),
        }
    if m == "learnable":
        return {
            "stage_update": True,
            "learn_stage_eta": True,
            "eta_max": float(eta_max_cap),
            "rms_ratio_cap": float(rms_ratio_cap),
            "eta_init": float(eta_init),
            "eta_max_cap": float(eta_max_cap),
        }
    if m == "sigma_adaptive":
        eff_eta = float(np.clip(float(c_sigma_scale) * float(sigma_est), 0.005, float(eta_max_cap)))
        return {
            "stage_update": True,
            "learn_stage_eta": False,
            "eta_max": eff_eta,
            "rms_ratio_cap": float(rms_ratio_cap),
            "eta_init": float(eta_init),
            "eta_max_cap": float(eta_max_cap),
        }
    raise ValueError(f"Unknown c_mode: {c_mode}")


def _build_interior_tiles(nx: int, chunk_nx: int = 128, margin: int = 16) -> List[Tuple[int, int, int, int]]:
    if nx <= chunk_nx:
        return [(0, nx, 0, nx)]
    core_w = chunk_nx - 2 * margin
    tiles = []
    c0 = 0
    while c0 < nx:
        c1 = min(c0 + core_w, nx)
        x0 = max(0, c0 - margin)
        x1 = min(nx, c1 + margin)
        tiles.append((x0, x1, c0 - x0, c1 - x0))
        c0 = c1
    return tiles


def _apply_forward_op(
    pred: torch.Tensor,
    L_Q: Optional[torch.Tensor],
    L_blocks: Optional[List[Tuple[int, int, torch.Tensor]]],
    x_offset: int,
) -> torch.Tensor:
    if L_blocks is None:
        assert L_Q is not None
        return L_Q @ pred
    x_end = x_offset + pred.shape[1]
    outs = []
    for j0, j1, Lb in L_blocks:
        o0, o1 = max(j0, x_offset), min(j1, x_end)
        if o1 > o0:
            outs.append(Lb @ pred[:, (o0 - x_offset) : (o1 - x_offset)])
    return torch.cat(outs, dim=1)


def _physics_loss_slice(
    pred: torch.Tensor,
    obs: torch.Tensor,
    Tw: torch.Tensor,
    lam_l1: float,
    mu_l2: float,
    L_Q: Optional[torch.Tensor],
    L_blocks: Optional[List[Tuple[int, int, torch.Tensor]]],
    x_offset: int,
) -> Tuple[torch.Tensor, float]:
    pred_att = _apply_forward_op(pred, L_Q, L_blocks, x_offset=x_offset)
    res = (obs - pred_att) * Tw.unsqueeze(1)
    data_term = torch.mean(torch.sum(res * res, dim=0))
    l1_term = torch.mean(torch.sum(torch.abs(pred), dim=0))
    l2_term = torch.mean(torch.sqrt(torch.sum(pred * pred, dim=0) + 1e-12))
    total = data_term + float(lam_l1) * l1_term + float(mu_l2) * l2_term
    return total, float(data_term.detach().cpu().item())


def estimate_unsupervised_mu_and_rho(
    Y_norm: np.ndarray,
    T_weight: np.ndarray,
    L_Q: Optional[np.ndarray],
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]],
) -> Tuple[float, float]:
    if L_Q is not None:
        _, mu = aci_1d_tw_unsupervised(Y_norm, L_Q, Tw=T_weight)
    else:
        assert L_blocks is not None
        mid_b = L_blocks[len(L_blocks) // 2]
        _, mu = aci_1d_tw_unsupervised(Y_norm[:, mid_b[0] : mid_b[1]], mid_b[2], Tw=T_weight)
    rho_init = float(max(min(3.0 * mu, 2.0), 1e-3))
    return float(mu), rho_init


def _build_stage_cfg_for_slice(
    c_slice: torch.Tensor,
    eta_max: float,
    rms_ratio_cap: float,
    placement: str,
    c_flat_slope: bool = False,
) -> Dict[str, object]:
    w, is_valid = compute_tile_c2_weights(c_slice, coherency_power=2.0)
    return {
        "w": w,
        "is_valid": is_valid,
        "eta_max": float(eta_max),
        "rms_ratio_cap": float(rms_ratio_cap),
        "eps_rms": 1e-8,
        "eps": 1e-2,
        "placement": str(placement),
        "c_flat_slope": bool(c_flat_slope),
    }


def _infer_with_policy(
    model: torch.nn.Module,
    Y_t: torch.Tensor,
    p_t: torch.Tensor,
    c_t: torch.Tensor,
    hqs_ctx: Optional[Dict[str, object]],
    tiles: Sequence[Tuple[int, int, int, int]],
    stage_update: bool,
    tile_stage_cfgs: Optional[List[Dict[str, object]]] = None,
    full_stage_cfg: Optional[Dict[str, object]] = None,
    also_full_comparison: bool = False,
    record_dynamics: bool = False,
    Tw_t: Optional[torch.Tensor] = None,
    Lq_t: Optional[torch.Tensor] = None,
    Lb_t: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    extra: Dict[str, object] = {}
    if not stage_update:
        if record_dynamics and hasattr(model, "needs_hqs") and getattr(model, "needs_hqs", False):
            pred = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0, record_stage_outputs=True)
            outs = getattr(model, "_last_stage_outputs", [])
            if outs and Tw_t is not None:
                w_f, ok_f = compute_tile_c2_weights(c_t)
                dres_list, r_list = [], []
                for dk in outs:
                    pa = _apply_forward_op(dk, Lq_t, Lb_t, x_offset=0)
                    res = (Y_t - pa) * Tw_t.unsqueeze(1)
                    dres_list.append(float(torch.mean(torch.sum(res * res, dim=0)).item()))
                    r_list.append(float(compute_single_band_R_torch(dk, p_t, w_f).item()) if ok_f else 0.0)
                extra["stage_data_res"] = dres_list
                extra["stage_lat_R"] = r_list
        else:
            pred = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
        return pred, extra

    assert tile_stage_cfgs is not None
    nt, nx = Y_t.shape
    pred_tiled = torch.empty((nt, nx), device=Y_t.device, dtype=Y_t.dtype)
    tile_stats = []
    for ti, (x0, x1, kl, kr) in enumerate(tiles):
        gx0, gx1 = x0 + kl, x0 + kr
        cfg_t = tile_stage_cfgs[ti]
        pt = model(Y_t[:, x0:x1], p_t[:, x0:x1], c_t[:, x0:x1], hqs_ctx=hqs_ctx, x_offset=x0, stage_lat_cfg=cfg_t)
        pred_tiled[:, gx0:gx1] = pt[:, kl:kr]
        tile_stats.append(cfg_t.get("last_stage_stats", []))

    n_stages = len(tile_stats[0]) if tile_stats and tile_stats[0] else 0
    extra["infer_stage_update_ratio"] = [
        float(np.mean([ts[k]["update_ratio"] for ts in tile_stats if len(ts) > k])) for k in range(n_stages)
    ]
    extra["infer_stage_eta"] = [
        float(np.mean([ts[k]["eta"] for ts in tile_stats if len(ts) > k])) for k in range(n_stages)
    ]

    if (also_full_comparison or record_dynamics) and full_stage_cfg is not None:
        pred_full = model(
            Y_t,
            p_t,
            c_t,
            hqs_ctx=hqs_ctx,
            x_offset=0,
            stage_lat_cfg=full_stage_cfg,
            record_stage_outputs=record_dynamics,
        )
        if also_full_comparison:
            diff = pred_tiled - pred_full
            extra["tiled_vs_full_rel_diff"] = float(
                torch.linalg.norm(diff).item() / max(float(torch.linalg.norm(pred_tiled).item()), 1e-12)
            )
            extra["tiled_vs_full_max_diff"] = float(torch.max(torch.abs(diff)).item())
        if record_dynamics and Tw_t is not None:
            outs = full_stage_cfg.get("last_stage_outputs", [])
            w_f: torch.Tensor = full_stage_cfg["w"]  # type: ignore[assignment]
            ok_f = bool(full_stage_cfg.get("is_valid", False))
            dres_list, r_list = [], []
            for dk in outs:  # type: ignore[union-attr]
                pa = _apply_forward_op(dk, Lq_t, Lb_t, x_offset=0)
                res = (Y_t - pa) * Tw_t.unsqueeze(1)
                dres_list.append(float(torch.mean(torch.sum(res * res, dim=0)).item()))
                r_list.append(float(compute_single_band_R_torch(dk, p_t, w_f).item()) if ok_f else 0.0)
            extra["stage_data_res"] = dres_list
            extra["stage_lat_R"] = r_list

    return pred_tiled, extra


def train_combo_model(
    t_key: str,
    x_key: str,
    D_obs: np.ndarray,
    L_Q: Optional[np.ndarray],
    T_weight: np.ndarray,
    dt: float,
    f_max_hz: float,
    slope: np.ndarray,
    coherency: np.ndarray,
    mode: str = "US",
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    hqs_ctx_cached: Optional[Dict[str, object]] = None,
    rho_init_cached: Optional[float] = None,
    mu_unsup_cached: Optional[float] = None,
    n_stages: int = 4,
    win_size: int = 42,
    epochs: int = 180,
    lr: float = 2.0e-3,
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    alpha_lat: float = 0.20,
    lam_lat_mode: str = "nofloor",
    sigma_floor: float = 0.10,
    mu_oob: float = 4.0,
    use_morozov_barrier: bool = True,
    post_barrier_patience: int = 35,
    c_mode: str = "off",
    stage_eta_max: float = 0.01,
    stage_rms_ratio_cap: float = 0.02,
    c_sigma_scale: float = 0.15,
    eta_init: float = 0.03,
    eta_max_cap: float = 0.10,
    stage_placement: str = "after_lat",
    c_flat_slope: bool = False,
    save_fixed_epochs: Tuple[int, ...] = (50, 85),
    fast_cuda: bool = True,
    return_state: bool = False,
    seed: int = 51001,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Train one model arm cleanly with full Round 6 diagnostics & fixed-epoch checkpoints."""
    dev = device or get_device()
    set_seed(seed, device=dev, fast_cuda=fast_cuda)
    rng_tile = np.random.default_rng(int(seed) + 9999)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    sigma_est = estimate_noise_sigma(Y_norm)
    lam_lat = compute_lam_lat(sigma_est, lam_lat_mode=lam_lat_mode, alpha=alpha_lat, sigma_floor=sigma_floor)
    c_params = resolve_c_params(
        c_mode=c_mode,
        sigma_est=sigma_est,
        eta_max=stage_eta_max,
        rms_ratio_cap=stage_rms_ratio_cap,
        c_sigma_scale=c_sigma_scale,
        eta_init=eta_init,
        eta_max_cap=eta_max_cap,
    )
    stage_update = bool(c_params["stage_update"])
    learn_stage_eta = bool(c_params["learn_stage_eta"])
    eff_eta_max = float(c_params["eta_max"])
    eff_rms_cap = float(c_params["rms_ratio_cap"])

    tw_pow = float(np.sum(T_weight ** 2))
    morozov_target = max((sigma_est ** 2) * tw_pow * 0.96, 1e-8)

    Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(T_weight, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev) if L_Q is not None else None
    Lb_t = [(j0, j1, torch.tensor(Lb, dtype=torch.float32, device=dev)) for j0, j1, Lb in L_blocks] if L_blocks is not None else None
    p_t = torch.tensor(slope, dtype=torch.float32, device=dev)
    c_t = torch.tensor(coherency, dtype=torch.float32, device=dev)

    hqs_ctx = None
    rho_init = 0.05
    mu_unsup = 0.01
    if t_key == "T4_UnrolledProx":
        if rho_init_cached is not None and mu_unsup_cached is not None:
            mu_unsup, rho_init = float(mu_unsup_cached), float(rho_init_cached)
        else:
            mu_unsup, rho_init = estimate_unsupervised_mu_and_rho(Y_norm, T_weight, L_Q, L_blocks)
        hqs_ctx = (
            hqs_ctx_cached
            if hqs_ctx_cached is not None
            else precompute_hqs_context(Y_norm, T_weight, L_Q=L_Q, L_blocks=L_blocks, device=dev)
        )

    model = build_combo_model(
        t_key=t_key,
        x_key=x_key,
        win_size=win_size,
        rho_init=rho_init,
        n_stages=n_stages,
        rho_min=1e-4,
        learn_stage_eta=learn_stage_eta,
        eta_init=float(c_params["eta_init"]),
        eta_max_cap=float(c_params["eta_max_cap"]),
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tiles = _build_interior_tiles(nx=nx, chunk_nx=128, margin=16)
    tile_stage_cfgs: Optional[List[Dict[str, object]]] = None
    full_stage_cfg: Optional[Dict[str, object]] = None
    if stage_update:
        tile_stage_cfgs = [
            _build_stage_cfg_for_slice(
                c_t[:, x0:x1], eff_eta_max, eff_rms_cap, placement=stage_placement, c_flat_slope=c_flat_slope
            )
            for (x0, x1, _, _) in tiles
        ]
        full_stage_cfg = _build_stage_cfg_for_slice(
            c_t, eff_eta_max, eff_rms_cap, placement=stage_placement, c_flat_slope=c_flat_slope
        )

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.12)

    best_score = float("inf")
    best_state = None
    best_epoch = epochs
    warmup_ep = max(20, epochs // 8)
    barrier_stall = 0
    epochs_run = epochs
    fixed_preds: Dict[int, np.ndarray] = {}
    fixed_set = set(int(e) for e in save_fixed_epochs if int(e) > 0)
    last_ep_metrics: Dict[str, float] = {}
    best_ep_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        order = rng_tile.permutation(len(tiles))
        ep_tot = ep_phys = ep_lat = ep_oob = ep_dres = 0.0
        n_core_tot = 0

        for ti in order:
            ti_int = int(ti)
            x0, x1, kl, kr = tiles[ti_int]
            gx0, gx1 = x0 + kl, x0 + kr
            n_core = gx1 - gx0
            opt.zero_grad(set_to_none=True)

            scfg = tile_stage_cfgs[ti_int] if (stage_update and tile_stage_cfgs is not None) else None
            if scfg is not None:
                pred_tile = model(
                    Y_t[:, x0:x1], p_t[:, x0:x1], c_t[:, x0:x1], hqs_ctx=hqs_ctx, x_offset=x0, stage_lat_cfg=scfg
                )
            else:
                pred_tile = model(Y_t[:, x0:x1], p_t[:, x0:x1], c_t[:, x0:x1], hqs_ctx=hqs_ctx, x_offset=x0)

            pred_core = pred_tile[:, kl:kr]
            obs_core = Y_t[:, gx0:gx1]

            phys_l, dres = _physics_loss_slice(
                pred_core, obs_core, Tw_t, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=Lb_t, x_offset=gx0
            )
            if lam_lat > 0.0:
                lat_l = float(lam_lat) * dip_steered_lateral_loss(pred_core, p_t[:, gx0:gx1], c_t[:, gx0:gx1])
            else:
                lat_l = torch.zeros((), device=dev, dtype=pred_core.dtype)
            oob_l = (
                float(mu_oob) * oob_nullspace_loss(pred_core, dt=dt, f_max_hz=f_max_hz)
                if mu_oob > 0.0
                else torch.zeros((), device=dev, dtype=pred_core.dtype)
            )
            loss = phys_l + lat_l + oob_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            ep_tot += float(loss.detach().cpu().item()) * n_core
            ep_phys += float(phys_l.detach().cpu().item()) * n_core
            ep_lat += float(lat_l.detach().cpu().item()) * n_core
            ep_oob += float(oob_l.detach().cpu().item()) * n_core
            ep_dres += dres * n_core
            n_core_tot += n_core

        sched.step()
        denom_c = max(n_core_tot, 1)
        mean_tot = ep_tot / denom_c
        mean_dres = ep_dres / denom_c
        cur_ep_metrics = {
            "epoch": float(ep),
            "total_loss": float(mean_tot),
            "phys_loss": float(ep_phys / denom_c),
            "lat_loss": float(ep_lat / denom_c),
            "oob_loss": float(ep_oob / denom_c),
            "mean_dres": float(mean_dres),
        }
        last_ep_metrics = cur_ep_metrics

        if ep in fixed_set:
            model.eval()
            with torch.no_grad():
                pf, _ = _infer_with_policy(
                    model, Y_t, p_t, c_t, hqs_ctx, tiles, stage_update, tile_stage_cfgs, None, False
                )
                fixed_preds[ep] = pf.cpu().numpy().astype(np.float64) * obs_scale
            model.train()

        if mode == "US" and ep >= warmup_ep:
            in_barrier = bool(use_morozov_barrier and sigma_est > 1e-4 and mean_dres < morozov_target)
            if in_barrier:
                score = mean_tot + 500.0 * (math.log(morozov_target) - math.log(max(mean_dres, 1e-12)))
            else:
                score = mean_tot
            if score < best_score:
                best_score, best_epoch = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ep_metrics = dict(cur_ep_metrics)
                barrier_stall = 0
            elif in_barrier and ep >= max(55, warmup_ep + 30):
                barrier_stall += 1
                if post_barrier_patience > 0 and barrier_stall >= post_barrier_patience:
                    epochs_run = ep
                    break
            else:
                barrier_stall = 0

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        pred_scaled, infer_extra = _infer_with_policy(
            model,
            Y_t,
            p_t,
            c_t,
            hqs_ctx,
            tiles,
            stage_update=stage_update,
            tile_stage_cfgs=tile_stage_cfgs,
            full_stage_cfg=full_stage_cfg,
            also_full_comparison=stage_update,
            record_dynamics=True,
            Tw_t=Tw_t,
            Lq_t=Lq_t,
            Lb_t=Lb_t,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        infer_s = time.perf_counter() - t_inf0
        pred_np = pred_scaled.cpu().numpy().astype(np.float64) * obs_scale
        rhos_final = (
            [round(float(x), 5) for x in model.get_rhos().detach().cpu().tolist()]
            if hasattr(model, "get_rhos")
            else []
        )
        etas_obj = model.get_stage_etas() if hasattr(model, "get_stage_etas") else None
        stage_etas_final = [round(float(x), 6) for x in etas_obj.detach().cpu().tolist()] if etas_obj is not None else []

    total_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0

    for ep_req in sorted(fixed_set):
        if ep_req not in fixed_preds:
            fixed_preds[ep_req] = pred_np.copy()

    saved_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if return_state else None
    saved_meta = {
        "t_key": t_key,
        "x_key": x_key,
        "win_size": win_size,
        "n_stages": n_stages,
        "rho_init": rho_init,
        "mu_unsup": mu_unsup,
        "c_mode": c_mode,
        "learn_stage_eta": learn_stage_eta,
        "eta_init": float(c_params["eta_init"]),
        "eta_max_cap": float(c_params["eta_max_cap"]),
        "stage_eta_max": float(stage_eta_max),
        "stage_rms_ratio_cap": float(eff_rms_cap),
        "c_sigma_scale": float(c_sigma_scale),
        "stage_placement": str(stage_placement),
        "c_flat_slope": bool(c_flat_slope),
    }

    if dev.type == "cuda":
        del model, opt, Y_t, Tw_t, p_t, c_t
        if hqs_ctx_cached is None and hqs_ctx is not None:
            del hqs_ctx
        torch.cuda.empty_cache()

    out: Dict[str, object] = {
        "pred": pred_np,
        "fixed_preds": fixed_preds,
        "train_s": float(total_s),
        "infer_s": float(infer_s),
        "peak_vram_mb": float(peak_vram_mb),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "morozov_target": float(morozov_target),
        "sigma_est": float(sigma_est),
        "lam_lat_mode": str(lam_lat_mode),
        "lam_lat_effective": float(lam_lat),
        "c_mode": str(c_mode),
        "stage_update": bool(stage_update),
        "stage_placement": str(stage_placement),
        "stage_eta_max_effective": float(eff_eta_max),
        "stage_rms_ratio_cap": float(eff_rms_cap),
        "c_flat_slope": bool(c_flat_slope),
        "rhos_final": rhos_final,
        "stage_etas_final": stage_etas_final,
        "best_epoch_metrics": best_ep_metrics,
        "final_epoch_metrics": last_ep_metrics,
        **infer_extra,
    }
    if return_state:
        out["state_dict"] = saved_state
        out["model_meta"] = saved_meta
    return out


def infer_zero_shot(
    state_dict: Dict[str, torch.Tensor],
    model_meta: Dict[str, object],
    D_obs: np.ndarray,
    L_Q: Optional[np.ndarray],
    T_weight: np.ndarray,
    slope: np.ndarray,
    coherency: np.ndarray,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    hqs_ctx_cached: Optional[Dict[str, object]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """True 0-gradient-step zero-shot inference of a frozen trained model (including Factor C)."""
    dev = device or get_device()
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    sigma_est = estimate_noise_sigma(Y_norm)

    Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
    p_t = torch.tensor(slope, dtype=torch.float32, device=dev)
    c_t = torch.tensor(coherency, dtype=torch.float32, device=dev)

    t_key = str(model_meta["t_key"])
    hqs_ctx = None
    if t_key == "T4_UnrolledProx":
        hqs_ctx = (
            hqs_ctx_cached
            if hqs_ctx_cached is not None
            else precompute_hqs_context(Y_norm, T_weight, L_Q=L_Q, L_blocks=L_blocks, device=dev)
        )

    model = build_combo_model(
        t_key=t_key,
        x_key=str(model_meta["x_key"]),
        win_size=int(model_meta.get("win_size", 42)),
        rho_init=float(model_meta.get("rho_init", 0.05)),
        n_stages=int(model_meta.get("n_stages", 4)),
        learn_stage_eta=bool(model_meta.get("learn_stage_eta", False)),
        eta_init=float(model_meta.get("eta_init", 0.03)),
        eta_max_cap=float(model_meta.get("eta_max_cap", 0.10)),
    ).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in state_dict.items()})
    model.eval()

    c_mode = str(model_meta.get("c_mode", "off"))
    c_params = resolve_c_params(
        c_mode=c_mode,
        sigma_est=sigma_est,
        eta_max=float(model_meta.get("stage_eta_max", 0.01)),
        rms_ratio_cap=float(model_meta.get("stage_rms_ratio_cap", 0.02)),
        c_sigma_scale=float(model_meta.get("c_sigma_scale", 0.15)),
        eta_init=float(model_meta.get("eta_init", 0.03)),
        eta_max_cap=float(model_meta.get("eta_max_cap", 0.10)),
    )
    stage_update = bool(c_params["stage_update"])
    tiles = _build_interior_tiles(nx=D_obs.shape[1], chunk_nx=128, margin=16)
    tile_stage_cfgs = None
    full_stage_cfg = None
    if stage_update:
        placement = str(model_meta.get("stage_placement", "after_lat"))
        c_flat = bool(model_meta.get("c_flat_slope", False))
        tile_stage_cfgs = [
            _build_stage_cfg_for_slice(
                c_t[:, x0:x1], float(c_params["eta_max"]), float(c_params["rms_ratio_cap"]), placement, c_flat
            )
            for (x0, x1, _, _) in tiles
        ]
        full_stage_cfg = _build_stage_cfg_for_slice(
            c_t, float(c_params["eta_max"]), float(c_params["rms_ratio_cap"]), placement, c_flat
        )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_s, extra = _infer_with_policy(
            model,
            Y_t,
            p_t,
            c_t,
            hqs_ctx,
            tiles,
            stage_update=stage_update,
            tile_stage_cfgs=tile_stage_cfgs,
            full_stage_cfg=full_stage_cfg,
            also_full_comparison=stage_update,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        infer_s = time.perf_counter() - t0
        pred_np = pred_s.cpu().numpy().astype(np.float64) * obs_scale

    if dev.type == "cuda":
        del model, Y_t, p_t, c_t
        if hqs_ctx_cached is None and hqs_ctx is not None:
            del hqs_ctx
        torch.cuda.empty_cache()

    return {"pred": pred_np, "infer_s": float(infer_s), **extra}


def _extract_well_trace_torch(pred: torch.Tensor, well_idx_t: torch.Tensor, half_avg: int = 1) -> torch.Tensor:
    nt, nx = pred.shape
    rows = torch.arange(nt, device=pred.device)
    acc = pred[rows, well_idx_t]
    cnt = torch.ones_like(acc)
    for d in range(1, half_avg + 1):
        c_l = torch.clamp(well_idx_t - d, 0, nx - 1)
        c_r = torch.clamp(well_idx_t + d, 0, nx - 1)
        acc = acc + pred[rows, c_l] + pred[rows, c_r]
        cnt = cnt + 2.0
    return acc / cnt


def train_multiwell_ss_model(
    t_key: str,
    x_key: str,
    train_curtains: Sequence[Dict[str, object]],
    test_curtains: Sequence[Dict[str, object]],
    epochs: int = 150,
    lr: float = 2.0e-3,
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    alpha_lat: float = 0.20,
    lam_lat_mode: str = "nofloor",
    sigma_floor: float = 0.10,
    mu_oob: float = 4.0,
    alpha_su: float = 2.0,
    c_mode: str = "off",
    stage_eta_max: float = 0.01,
    stage_rms_ratio_cap: float = 0.02,
    c_sigma_scale: float = 0.15,
    eta_init: float = 0.03,
    eta_max_cap: float = 0.10,
    stage_placement: str = "after_lat",
    seed: int = 51001,
    fast_cuda: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Volve 2-Fold Spatial-Cluster Cross-Well SS trainer -> 0-step blind zero-shot inference (Factor C aware)."""
    dev = device or get_device()
    set_seed(seed, device=dev, fast_cuda=fast_cuda)
    t0 = time.perf_counter()

    tr_items = []
    rho_inits = []
    learn_stage_eta = str(c_mode) == "learnable"
    stage_update = str(c_mode) != "off"

    for c in train_curtains:
        D_obs = np.asarray(c["D_obs"], dtype=np.float64)
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        Tw = np.asarray(c["T_weight"], dtype=np.float64)
        L_Q = np.asarray(c["L_Q"], dtype=np.float64)
        slope = np.asarray(c["slope"], dtype=np.float32)
        coh = np.asarray(c["coherency"], dtype=np.float32)
        sigma_est = estimate_noise_sigma(Y_norm)
        lam_lat = compute_lam_lat(sigma_est, lam_lat_mode=lam_lat_mode, alpha=alpha_lat, sigma_floor=sigma_floor)
        c_p = resolve_c_params(
            c_mode, sigma_est, stage_eta_max, stage_rms_ratio_cap, c_sigma_scale, eta_init, eta_max_cap
        )

        hqs_ctx = None
        if t_key == "T4_UnrolledProx":
            _, r0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
            rho_inits.append(r0)
            hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        ref = np.asarray(c["ref"], dtype=np.float64)
        mask = np.asarray(c["ref_mask"], dtype=bool)
        ref_m = ref[mask]
        ref_z = (ref_m - float(np.mean(ref_m))) / max(float(np.std(ref_m)), 1e-8)

        c_t = torch.tensor(coh, dtype=torch.float32, device=dev)
        scfg = (
            _build_stage_cfg_for_slice(c_t, float(c_p["eta_max"]), float(c_p["rms_ratio_cap"]), stage_placement)
            if stage_update
            else None
        )
        tr_items.append(
            {
                "name": str(c["name"]),
                "dt": float(c["dt"]),
                "f_max_hz": float(c["f_max_hz"]),
                "lam_lat": lam_lat,
                "Y_t": torch.tensor(Y_norm, dtype=torch.float32, device=dev),
                "Tw_t": torch.tensor(Tw, dtype=torch.float32, device=dev),
                "Lq_t": torch.tensor(L_Q, dtype=torch.float32, device=dev),
                "p_t": torch.tensor(slope, dtype=torch.float32, device=dev),
                "c_t": c_t,
                "hqs_ctx": hqs_ctx,
                "stage_cfg": scfg,
                "well_idx_t": torch.tensor(np.asarray(c["well_trace_idx"], dtype=np.int64), dtype=torch.long, device=dev),
                "mask_t": torch.tensor(mask, dtype=torch.bool, device=dev),
                "ref_z_t": torch.tensor(ref_z, dtype=torch.float32, device=dev),
            }
        )

    rho_shared = float(np.median(rho_inits)) if rho_inits else 0.05
    model = build_combo_model(
        t_key=t_key,
        x_key=x_key,
        win_size=42,
        rho_init=rho_shared,
        n_stages=4,
        learn_stage_eta=learn_stage_eta,
        eta_init=eta_init,
        eta_max_cap=eta_max_cap,
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.12)
    rng = np.random.default_rng(int(seed) + 777)

    best_loss = float("inf")
    best_state = None
    best_epoch = epochs
    warmup_ep = 20

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_items))
        ep_loss = 0.0
        for idx_i in order:
            it = tr_items[int(idx_i)]
            opt.zero_grad(set_to_none=True)
            if it["stage_cfg"] is not None:
                pred = model(it["Y_t"], it["p_t"], it["c_t"], hqs_ctx=it["hqs_ctx"], x_offset=0, stage_lat_cfg=it["stage_cfg"])
            else:
                pred = model(it["Y_t"], it["p_t"], it["c_t"], hqs_ctx=it["hqs_ctx"], x_offset=0)
            phys_l, _ = _physics_loss_slice(
                pred, it["Y_t"], it["Tw_t"], lam_l1, mu_l2, L_Q=it["Lq_t"], L_blocks=None, x_offset=0
            )
            oob_l = float(mu_oob) * oob_nullspace_loss(pred, dt=it["dt"], f_max_hz=it["f_max_hz"])
            lat_l = (
                float(it["lam_lat"]) * dip_steered_lateral_loss(pred, it["p_t"], it["c_t"])
                if it["lam_lat"] > 0.0
                else torch.zeros((), device=dev, dtype=pred.dtype)
            )
            w_tr = _extract_well_trace_torch(pred, it["well_idx_t"], half_avg=1)[it["mask_t"]]
            w_c = w_tr - torch.mean(w_tr)
            w_z = w_c / torch.sqrt(torch.mean(w_c * w_c) + 1e-8)
            corr_w = torch.mean(w_z * it["ref_z_t"])
            su_l = (1.0 - corr_w) + 0.25 * torch.mean((w_z - it["ref_z_t"]) ** 2)

            loss = phys_l + oob_l + lat_l + float(alpha_su) * su_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.detach().cpu().item())

        sched.step()
        mean_ep = ep_loss / max(len(tr_items), 1)
        if ep >= warmup_ep and mean_ep < best_loss:
            best_loss, best_epoch = mean_ep, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    rhos_final = [round(float(x), 5) for x in model.get_rhos().detach().cpu().tolist()] if hasattr(model, "get_rhos") else []
    etas_obj = model.get_stage_etas() if hasattr(model, "get_stage_etas") else None
    stage_etas_final = [round(float(x), 6) for x in etas_obj.detach().cpu().tolist()] if etas_obj is not None else []
    train_s = time.perf_counter() - t0

    preds_test: Dict[str, np.ndarray] = {}
    for c in test_curtains:
        D_obs = np.asarray(c["D_obs"], dtype=np.float64)
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        Tw = np.asarray(c["T_weight"], dtype=np.float64)
        L_Q = np.asarray(c["L_Q"], dtype=np.float64)
        sigma_est = estimate_noise_sigma(Y_norm)
        c_p = resolve_c_params(
            c_mode, sigma_est, stage_eta_max, stage_rms_ratio_cap, c_sigma_scale, eta_init, eta_max_cap
        )
        Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
        p_t = torch.tensor(np.asarray(c["slope"], dtype=np.float32), dtype=torch.float32, device=dev)
        c_t = torch.tensor(np.asarray(c["coherency"], dtype=np.float32), dtype=torch.float32, device=dev)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev) if t_key == "T4_UnrolledProx" else None
        scfg = (
            _build_stage_cfg_for_slice(c_t, float(c_p["eta_max"]), float(c_p["rms_ratio_cap"]), stage_placement)
            if stage_update
            else None
        )
        with torch.no_grad():
            pred_s = (
                model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0, stage_lat_cfg=scfg)
                if scfg is not None
                else model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
            )
            preds_test[str(c["name"])] = pred_s.cpu().numpy().astype(np.float64) * obs_scale
        del Y_t, p_t, c_t
        if hqs_ctx is not None:
            del hqs_ctx

    if dev.type == "cuda":
        del model, opt, tr_items
        torch.cuda.empty_cache()

    return {
        "preds_test": preds_test,
        "train_s": float(train_s),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "rhos_final": rhos_final,
        "stage_etas_final": stage_etas_final,
    }


def benchmark_scaling(
    t_key: str,
    x_key: str,
    c_mode: str = "off",
    stage_eta_max: float = 0.03,
    stage_rms_ratio_cap: float = 0.05,
    stage_placement: str = "after_lat",
    nt: int = 1200,
    nx_list: Sequence[int] = (128, 256, 512, 1024, 1360),
    n_repeats: int = 5,
    device: Optional[torch.device] = None,
) -> List[Dict[str, float]]:
    """Suite D2: Measure exact RTX 3070 Ti inference latency (ms) & peak GPU VRAM (MB) across section widths."""
    dev = device or get_device()
    rng = np.random.default_rng(51001)
    L_dummy = np.eye(nt, dtype=np.float64)
    Tw_dummy = np.ones(nt, dtype=np.float64)
    stage_update = str(c_mode) != "off"
    learn_stage_eta = str(c_mode) == "learnable"
    model = build_combo_model(
        t_key, x_key, win_size=42, rho_init=0.05, n_stages=4, learn_stage_eta=learn_stage_eta
    ).to(dev)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rows = []
    for nx in nx_list:
        Y_np = rng.normal(0.0, 1.0, size=(nt, int(nx))).astype(np.float64)
        p_t = torch.zeros((nt, int(nx)), dtype=torch.float32, device=dev)
        c_t = torch.ones((nt, int(nx)), dtype=torch.float32, device=dev)
        Y_t = torch.tensor(Y_np, dtype=torch.float32, device=dev)
        hqs_ctx = precompute_hqs_context(Y_np, Tw_dummy, L_Q=L_dummy, device=dev) if t_key == "T4_UnrolledProx" else None
        scfg = (
            _build_stage_cfg_for_slice(c_t, stage_eta_max, stage_rms_ratio_cap, stage_placement)
            if stage_update
            else None
        )

        with torch.no_grad():
            _ = (
                model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0, stage_lat_cfg=scfg)
                if scfg is not None
                else model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
            )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        times = []
        with torch.no_grad():
            for _ in range(n_repeats):
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                _ = (
                    model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0, stage_lat_cfg=scfg)
                    if scfg is not None
                    else model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
                )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                times.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0
        rows.append(
            {
                "nx": int(nx),
                "nt": int(nt),
                "n_params": int(n_params),
                "median_infer_ms": float(np.median(times)),
                "min_infer_ms": float(np.min(times)),
                "peak_vram_mb": peak_mb,
            }
        )
        del Y_t, p_t, c_t
        if hqs_ctx is not None:
            del hqs_ctx
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rows
