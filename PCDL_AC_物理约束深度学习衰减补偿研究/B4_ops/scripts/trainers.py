"""Unified Deterministic GPU Trainer for Round 5 PCDL-AC (F0-F4 Main + G0-G3 2x2x2 Factorial).

Features:
- Default path (`loss_mode="v4"`, `multiband=False`, `stage_update=False`) calls Round 4's exact
  `dip_steered_lateral_loss` and full-section inference without modifying a single operation.
- Supports all Round 5 main loss modes (`off`, `v4`, `v4_weighted`, `adaptive`, `similarity`, `slope`, `shifted`)
  with exact in-tile weight rebalancing `sum(w) == sum(b)` and inter-tile omitted pair logging.
- Supports Supplement Factor B (`multiband=True`, 4 complementary real rFFT masks with 64 ms mirror pad,
  frozen per-block calibration `kappa = R(Y)/U(Y)` with fallback tracking) and Factor C (`stage_update=True`,
  parameter-free explicit gradient step after each X1 with exact analytical adjoint, tile-stitched inference
  + full-section inference diff logging).
- Records epoch-50 fixed-epoch predictions, lateral gradient norms at epochs (1, 30, final), component losses,
  rebalancing / weight / kappa / stage-update diagnostics, wall-clock timings, and GPU peak VRAM.
"""

from __future__ import annotations

import math
import os
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from baselines import aci_1d_tw_unsupervised
from models import (
    build_combo_model,
    compute_multiband_kappa,
    compute_rebalanced_tile_weights,
    dip_steered_lateral_loss,
    multiband_lateral_loss,
    oob_nullspace_loss,
    precompute_hqs_context,
    weighted_dip_steered_lateral_loss,
)
from physics_ops import build_multiband_masks, estimate_noise_sigma


def set_deterministic_seed(seed: int, device: Optional[torch.device] = None, warn_only_cuda: bool = True) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = device or get_device()
    use_warn = bool(warn_only_cuda) if dev.type == "cuda" else False
    torch.use_deterministic_algorithms(True, warn_only=use_warn)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def get_omitted_inter_tile_pairs(tiles: Sequence[Tuple[int, int, int, int]]) -> List[int]:
    """Return 0-based pair indices (trace i, trace i+1) omitted across adjacent 96-trace core boundaries."""
    omitted: List[int] = []
    for ti in range(len(tiles) - 1):
        x0, _, _, kr = tiles[ti]
        gx1 = x0 + kr
        omitted.append(int(gx1 - 1))
    return omitted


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
    data_weight: float,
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
    total = data_weight * data_term + float(lam_l1) * l1_term + float(mu_l2) * l2_term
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


def build_edge_factor_g(
    loss_mode: str,
    edge_factors: Optional[Dict[str, object]],
    g_floor: float = 0.10,
) -> Optional[np.ndarray]:
    """Build full-section pair factor g (shape [nt, nx-1]) for the requested loss_mode."""
    if loss_mode in ("off", "v4"):
        return None
    if loss_mode == "v4_weighted":
        if edge_factors is None:
            return None
        S = np.asarray(edge_factors["S"], dtype=np.float32)
        return np.ones_like(S, dtype=np.float32)

    assert edge_factors is not None, f"loss_mode={loss_mode} requires precomputed edge_factors!"
    S = np.asarray(edge_factors["S"], dtype=np.float32)
    P = np.asarray(edge_factors["P"], dtype=np.float32)
    fl = float(g_floor)
    span = 1.0 - fl

    if loss_mode == "adaptive":
        return (fl + span * (S * P)).astype(np.float32)
    if loss_mode == "similarity":
        return (fl + span * S).astype(np.float32)
    if loss_mode == "slope":
        return (fl + span * P).astype(np.float32)
    if loss_mode == "shifted":
        g_raw = (fl + span * (S * P)).astype(np.float32)
        n_pairs = g_raw.shape[1]
        shift = n_pairs // 2  # floor((nx - 1) / 2)
        return np.roll(g_raw, shift=shift, axis=1).astype(np.float32)
    raise ValueError(f"Unknown loss_mode: {loss_mode}")


def _grad_norm_of_term(term: torch.Tensor, params: List[torch.nn.Parameter]) -> float:
    if not term.requires_grad:
        return 0.0
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    sq = 0.0
    for g in grads:
        if g is not None:
            sq += float(torch.sum(g.detach().double() ** 2).item())
    return math.sqrt(sq)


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
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Run inference: full-section when C=0; tile-stitched (matching training tiles) when C=1."""
    extra: Dict[str, object] = {}
    if not stage_update:
        out = torch.empty_like(Y_t)
        for x0,x1,a,b in tiles:
            out[:,x0+a:x0+b] = model(Y_t[:,x0:x1], p_t[:,x0:x1], c_t[:,x0:x1], hqs_ctx=hqs_ctx, x_offset=x0)[:,a:b]
        return out, extra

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

    # Aggregate mean actual update ratio per stage across tiles
    n_stages = len(tile_stats[0]) if tile_stats and tile_stats[0] else 0
    per_stage_ratio = []
    per_stage_eta = []
    for k in range(n_stages):
        per_stage_ratio.append(float(np.mean([ts[k]["update_ratio"] for ts in tile_stats if len(ts) > k])))
        per_stage_eta.append(float(np.mean([ts[k]["eta"] for ts in tile_stats if len(ts) > k])))
    extra["infer_stage_update_ratio"] = per_stage_ratio
    extra["infer_stage_eta"] = per_stage_eta

    if also_full_comparison and full_stage_cfg is not None:
        pred_full = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0, stage_lat_cfg=full_stage_cfg)
        diff = pred_tiled - pred_full
        rel_diff = float(torch.linalg.norm(diff).item() / max(float(torch.linalg.norm(pred_tiled).item()), 1e-12))
        max_diff = float(torch.max(torch.abs(diff)).item())
        extra["tiled_vs_full_rel_diff"] = rel_diff
        extra["tiled_vs_full_max_diff"] = max_diff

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
    D_labels: Optional[Dict[int, np.ndarray]] = None,
    val_labels: Optional[Dict[int, np.ndarray]] = None,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    hqs_ctx_cached: Optional[Dict[str, object]] = None,
    rho_init_cached: Optional[float] = None,
    mu_unsup_cached: Optional[float] = None,
    n_stages: int = 4,
    rho_min_frac: Optional[float] = None,
    win_size: int = 42,
    epochs: int = 180,
    lr: float = 2.0e-3,
    data_weight: float = 1.,
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    lam_lat: float = 0.0,
    mu_oob: float = 4.0,
    alpha_su: float = 0.15,
    use_morozov_barrier: bool = True,
    post_barrier_patience: int = 35,
    loss_mode: str = "v4",
    edge_factors: Optional[Dict[str, object]] = None,
    g_floor: float = 0.10,
    multiband: bool = False,
    band_weights: Tuple[float, float, float] = (0.5, 1.0, 1.5),
    multiband_pad_ms: float = 64.0,
    multiband_kappa_floor: float = 1e-8,
    stage_update: bool = False,
    stage_eta_max: float = 0.01,
    stage_rms_ratio_cap: float = 0.02,
    stage_eps_rms: float = 1e-8,
    stage_placement: str = "interleaved",
    save_fixed_epoch: int = 50,
    lat_grad_epochs: Tuple[int, ...] = (1, 30),
    deterministic_warn_only: bool = False,
    capture=None, bias_map=None, cut_loss=False,
    return_state: bool = False,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Train (t_key, x_key) with full Round 5 main + Supplement A/B/C support and diagnostics."""
    dev = device or get_device()
    set_deterministic_seed(seed, device=dev, warn_only_cuda=deterministic_warn_only)
    rng_tile = np.random.default_rng(int(seed) + 9999)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    sigma_est = estimate_noise_sigma(Y_norm)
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
    rho_min = 1e-4
    if t_key == "T4_UnrolledProx":
        if rho_init_cached is not None and mu_unsup_cached is not None:
            mu_unsup, rho_init = float(mu_unsup_cached), float(rho_init_cached)
        else:
            mu_unsup, rho_init = estimate_unsupervised_mu_and_rho(Y_norm, T_weight, L_Q, L_blocks)
        if rho_min_frac is not None:
            rho_min = max(float(rho_min_frac) * mu_unsup, 1e-4)
        hqs_ctx = (
            hqs_ctx_cached
            if hqs_ctx_cached is not None
            else precompute_hqs_context(Y_norm, T_weight, L_Q=L_Q, L_blocks=L_blocks, device=dev)
        )

    model = build_combo_model(
        t_key, x_key, win_size=win_size, rho_init=rho_init, n_stages=n_stages, rho_min=rho_min
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    from strict import replace_padding
    replace_padding(model)
    import hashlib
    init_hash = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    trace = []
    stop = None
    if bias_map is not None:
        for lat in model.lats:
            lat.bias_map = bias_map.to(dev)
    def snapshot(tag):
        if not capture: return
        model.eval()
        with torch.no_grad():
            def infer(ts, cfg):
                return _infer_with_policy(model,Y_t,p_t,c_t,hqs_ctx,ts,stage_update,cfg,None,False)[0].cpu().numpy().astype(np.float64)*obs_scale
            pred = infer(tiles,tile_stage_cfgs)
            if tag=='100' and nx==256:
                repeat = infer(tiles,tile_stage_cfgs)
                assert np.array_equal(repeat,pred), 'Fault inference not repeatable'
            if full_stage_cfg is not None:
                full_stage_cfg['residual'] = lambda v: float(torch.linalg.vector_norm((Lq_t@v-Y_t)*Tw_t[:,None]))
            full = model(Y_t,p_t,c_t,hqs_ctx=hqs_ctx,x_offset=0,stage_lat_cfg=full_stage_cfg).cpu().numpy().astype(np.float64)*obs_scale
            if full_stage_cfg is not None:
                full_stage_cfg.pop('residual')
            shifted = None
            if nx == 256 and tag == '100':
                ts = [(max(i-16,0),min(j+16,nx),i-max(i-16,0),j-max(i-16,0)) for i,j in [(0,15),(15,111),(111,207),(207,256)]]
                cfgs = [dict(full_stage_cfg,w=c_t[:,i:j-1].square()) for i,j,_,_ in ts] if stage_update else None
                shifted = infer(ts,cfgs)
            capture(tag, pred, full, shifted, model.state_dict(), model.lats)
        model.train()
    model_params = [p for p in model.parameters() if p.requires_grad]
    tiles = _build_interior_tiles(nx=nx, chunk_nx=128, margin=16)
    omitted_pairs = get_omitted_inter_tile_pairs(tiles)

    # Precompute full-section detached edge factor g (if needed)
    g_full_np = build_edge_factor_g(loss_mode=loss_mode, edge_factors=edge_factors, g_floor=g_floor)
    g_full_t = torch.tensor(g_full_np, dtype=torch.float32, device=dev) if g_full_np is not None else None

    # Precompute multiband rFFT masks once (if B is ON)
    pad_samples = min(int(round((float(multiband_pad_ms) / 1000.0) / float(dt))), max(nt - 2, 0))
    masks_3_t: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    if multiband:
        n_pad = nt + 2 * pad_samples
        md = build_multiband_masks(n_pad=n_pad, dt=dt, f_max_hz=f_max_hz)
        masks_3_t = (
            torch.tensor(md["low"], dtype=torch.float32, device=dev),
            torch.tensor(md["mid"], dtype=torch.float32, device=dev),
            torch.tensor(md["high"], dtype=torch.float32, device=dev),
        )

    # Precompute detached per-core weights + kappa AND per-tile weights + kappa (for Factor C)
    use_pure_v4_loss = (loss_mode == "v4") and (not multiband)
    core_w_list: List[Optional[torch.Tensor]] = []
    core_w_valid: List[bool] = []
    core_w_diags: List[Dict[str, float]] = []
    core_kappas: List[float] = []
    core_kappa_fallbacks: List[bool] = []

    tile_stage_cfgs: Optional[List[Dict[str, object]]] = [] if stage_update else None
    tile_kappa_fallbacks: List[bool] = []

    for ti, (x0, x1, kl, kr) in enumerate(tiles):
        gx0, gx1 = x0 + kl, x0 + kr
        n_core_pairs = max(gx1 - gx0 - 1, 0)
        if n_core_pairs >= 1:
            g_core = g_full_t[:, gx0 : gx1 - 1] if g_full_t is not None else None
            w_core, diag_c, valid_c = compute_rebalanced_tile_weights(
                coherency=c_t[:, gx0:gx1], edge_factor=g_core, coherency_power=2.0, rebalance=True
            )
        else:
            w_core = torch.zeros((nt, 0), dtype=torch.float32, device=dev)
            diag_c = {"sum_b": 0.0, "sum_w": 0.0, "rebal_scale": 1.0, "rebal_rel_err": 0.0, "n_eff": 0.0}
            valid_c = False
        diag_c["tile_idx"] = float(ti)
        diag_c["gx0"] = float(gx0)
        diag_c["gx1"] = float(gx1)
        core_w_list.append(w_core)
        core_w_valid.append(valid_c)
        core_w_diags.append(diag_c)

        if multiband and valid_c and masks_3_t is not None:
            kc, fbc = compute_multiband_kappa(
                Y_t[:, gx0:gx1], p_t[:, gx0:gx1], w_core, masks_3_t, band_weights, pad_samples, multiband_kappa_floor
            )
        else:
            kc, fbc = 1.0, False
        core_kappas.append(kc)
        core_kappa_fallbacks.append(fbc)

        if stage_update and tile_stage_cfgs is not None:
            n_tile_pairs = max(x1 - x0 - 1, 0)
            if n_tile_pairs >= 1:
                g_tile = g_full_t[:, x0 : x1 - 1] if g_full_t is not None else None
                w_tile, diag_t, valid_t = compute_rebalanced_tile_weights(
                    coherency=c_t[:, x0:x1], edge_factor=g_tile, coherency_power=2.0, rebalance=True
                )
            else:
                w_tile = torch.zeros((nt, 0), dtype=torch.float32, device=dev)
                diag_t = {"rebal_scale": 1.0, "rebal_rel_err": 0.0}
                valid_t = False
            if multiband and valid_t and masks_3_t is not None:
                kt, fbt = compute_multiband_kappa(
                    Y_t[:, x0:x1], p_t[:, x0:x1], w_tile, masks_3_t, band_weights, pad_samples, multiband_kappa_floor
                )
            else:
                kt, fbt = 1.0, False
            tile_kappa_fallbacks.append(fbt)
            tile_stage_cfgs.append(
                {
                    "w": w_tile,
                    "is_valid": valid_t,
                    "masks_3": masks_3_t,
                    "band_weights_3": tuple(float(v) for v in band_weights),
                    "kappa": kt,
                    "kappa_fallback": fbt,
                    "pad": pad_samples,
                    "use_multiband": bool(multiband),
                    "eta_max": float(stage_eta_max),
                    "rms_ratio_cap": float(stage_rms_ratio_cap),
                    "eps_rms": float(stage_eps_rms),
                    "placement": str(stage_placement),
                    "rebal_scale": float(diag_t.get("rebal_scale", 1.0)),
                }
            )

    full_stage_cfg: Optional[Dict[str, object]] = None
    if stage_update:
        if nx >= 2:
            w_full, _, valid_f = compute_rebalanced_tile_weights(
                coherency=c_t, edge_factor=g_full_t, coherency_power=2.0, rebalance=True
            )
            if multiband and valid_f and masks_3_t is not None:
                kf, fbf = compute_multiband_kappa(
                    Y_t, p_t, w_full, masks_3_t, band_weights, pad_samples, multiband_kappa_floor
                )
            else:
                kf, fbf = 1.0, False
        else:
            w_full, valid_f, kf, fbf = torch.zeros((nt, 0), dtype=torch.float32, device=dev), False, 1.0, False
        full_stage_cfg = {
            "w": w_full,
            "is_valid": valid_f,
            "masks_3": masks_3_t,
            "band_weights_3": tuple(float(v) for v in band_weights),
            "kappa": kf,
            "kappa_fallback": fbf,
            "pad": pad_samples,
            "use_multiband": bool(multiband),
            "eta_max": float(stage_eta_max),
            "rms_ratio_cap": float(stage_rms_ratio_cap),
            "eps_rms": float(stage_eps_rms),
            "placement": str(stage_placement),
        }

    lab_map_t: Dict[int, torch.Tensor] = {}
    if D_labels:
        for gi, arr in D_labels.items():
            lab_map_t[int(gi)] = torch.tensor(arr / obs_scale, dtype=torch.float32, device=dev)
    val_map_t: Dict[int, torch.Tensor] = {}
    if val_labels:
        for gi, arr in val_labels.items():
            val_map_t[int(gi)] = torch.tensor(arr / obs_scale, dtype=torch.float32, device=dev)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.12)

    best_score = float("inf")
    best_state = None
    best_epoch = epochs
    grad_norms: List[float] = []
    lat_grad_norms: Dict[str, float] = {}
    epoch_snapshots: Dict[str, Dict[str, float]] = {}
    pred_ep50_np: Optional[np.ndarray] = None
    last_stage_train_ratios: List[float] = []

    warmup_ep = max(20, epochs // 8)
    barrier_stall = 0
    epochs_run = epochs
    last_ep_metrics: Dict[str, float] = {}
    best_ep_metrics: Dict[str, float] = {}

    # Suppress repetitive PyTorch CUDA warn_only notices for native X1 reflection_pad2d_backward
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")

        for ep in range(1, epochs + 1):
            model.train()
            order = rng_tile.permutation(len(tiles))
            ep_tot = 0.0
            ep_phys = 0.0
            ep_lat = 0.0
            ep_oob = 0.0
            ep_dres = 0.0
            n_core_tot = 0
            ep_lat_gn_val: Optional[float] = None

            for step_i, ti in enumerate(order):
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
                    pred_core, obs_core, Tw_t, data_weight, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=Lb_t, x_offset=gx0
                )

                if lam_lat > 0.0 and loss_mode != "off":
                    if use_pure_v4_loss:
                        lc = c_t[:, gx0:gx1]
                        if cut_loss:
                            assert gx0==0 and gx1==48
                            lc = lc.clone()
                            lc[:,23]=0
                        raw_lat = dip_steered_lateral_loss(pred_core, p_t[:, gx0:gx1], lc)
                    elif not multiband:
                        if core_w_valid[ti_int]:
                            raw_lat, _ = weighted_dip_steered_lateral_loss(
                                pred_core,
                                p_t[:, gx0:gx1],
                                c_t[:, gx0:gx1],
                                precomputed_weight=core_w_list[ti_int],
                            )
                        else:
                            raw_lat = torch.zeros((), device=dev, dtype=pred_core.dtype)
                    else:
                        if core_w_valid[ti_int]:
                            raw_lat = multiband_lateral_loss(
                                pred_core,
                                p_t[:, gx0:gx1],
                                core_w_list[ti_int],  # type: ignore[arg-type]
                                masks_3=masks_3_t,
                                band_weights_3=band_weights,
                                kappa=core_kappas[ti_int],
                                pad=pad_samples,
                                use_multiband=True,
                                kappa_fallback=core_kappa_fallbacks[ti_int],
                            )
                        else:
                            raw_lat = torch.zeros((), device=dev, dtype=pred_core.dtype)
                    lat_l = float(lam_lat) * raw_lat
                else:
                    lat_l = torch.zeros((), device=dev, dtype=pred_core.dtype)

                oob_l = (
                    float(mu_oob) * oob_nullspace_loss(pred_core, dt=dt, f_max_hz=f_max_hz)
                    if mu_oob > 0.0
                    else torch.zeros((), device=dev, dtype=pred_core.dtype)
                )
                loss = phys_l + lat_l + oob_l

                if mode == "SS" and lab_map_t:
                    su_terms = [
                        torch.sum((pred_core[:, gi - gx0] - target_t) ** 2)
                        for gi, target_t in lab_map_t.items()
                        if gx0 <= gi < gx1
                    ]
                    if su_terms:
                        loss = loss + float(alpha_su) * torch.mean(torch.stack(su_terms))

                if step_i == 0 and (ep in lat_grad_epochs or ep == epochs):
                    ep_lat_gn_val = _grad_norm_of_term(lat_l, model_params)

                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
                if ep in (1, epochs // 2, epochs) and step_i == 0:
                    grad_norms.append(round(gn, 4))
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
            mean_phys = ep_phys / denom_c
            mean_lat = ep_lat / denom_c
            mean_oob = ep_oob / denom_c
            mean_dres = ep_dres / denom_c

            cur_ep_metrics = {
                "epoch": float(ep),
                "total_loss": float(mean_tot),
                "phys_loss": float(mean_phys),
                "lat_loss": float(mean_lat),
                "oob_loss": float(mean_oob),
                "mean_dres": float(mean_dres),
            }
            last_ep_metrics = cur_ep_metrics
            if ep_lat_gn_val is not None:
                lat_grad_norms[f"ep_{ep}"] = round(float(ep_lat_gn_val), 5)
            if ep in (1, 30, save_fixed_epoch, epochs):
                epoch_snapshots[f"ep_{ep}"] = dict(cur_ep_metrics)

            if stage_update and tile_stage_cfgs:
                st0 = tile_stage_cfgs[0].get("last_stage_stats", [])
                if st0:
                    last_stage_train_ratios = [float(s["update_ratio"]) for s in st0]  # type: ignore[index]

            trace.append(dict(cur_ep_metrics))
            if ep in (50,100,180,epochs): snapshot(str(ep))
            # Save fixed-epoch sensitivity prediction (epoch 50) without perturbing RNG or training
            if save_fixed_epoch > 0 and ep == save_fixed_epoch:
                model.eval()
                with torch.no_grad():
                    p50, _ = _infer_with_policy(
                        model, Y_t, p_t, c_t, hqs_ctx, tiles, stage_update, tile_stage_cfgs, None, False
                    )
                    pred_ep50_np = p50.cpu().numpy().astype(np.float64) * obs_scale
                model.train()

            if mode == "SS" and val_map_t and (ep % 5 == 0 or ep == epochs):
                model.eval()
                with torch.no_grad():
                    pe, _ = _infer_with_policy(
                        model, Y_t, p_t, c_t, hqs_ctx, tiles, stage_update, tile_stage_cfgs, None, False
                    )
                    v_mse = float(
                        np.mean([float(torch.mean((pe[:, gi] - vt) ** 2).cpu().item()) for gi, vt in val_map_t.items()])
                    )
                if v_mse < best_score:
                    best_score, best_epoch = v_mse, ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_ep_metrics = dict(cur_ep_metrics)
            elif mode == "US" and ep >= warmup_ep and stop is None:
                in_barrier = bool(use_morozov_barrier and sigma_est > 1e-4 and mean_dres < morozov_target)
                if in_barrier:
                    score = mean_tot + 500.0 * (math.log(morozov_target) - math.log(max(mean_dres, 1e-12)))
                else:
                    score = mean_tot
                trace[-1]['selection_score'] = float(score)
                if score < best_score:
                    best_score, best_epoch = score, ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_ep_metrics = dict(cur_ep_metrics)
                    barrier_stall = 0
                elif in_barrier and ep >= max(55, warmup_ep + 30):
                    barrier_stall += 1
                    if post_barrier_patience > 0 and barrier_stall >= post_barrier_patience:
                        stop = ep
                else:
                    barrier_stall = 0

        if "ep_final" not in lat_grad_norms and f"ep_{epochs_run}" in lat_grad_norms:
            lat_grad_norms["ep_final"] = lat_grad_norms[f"ep_{epochs_run}"]
        if "ep_final" not in epoch_snapshots:
            epoch_snapshots["ep_final"] = dict(last_ep_metrics)

        if best_state is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

        model.eval()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        snapshot("selected")
        model.eval()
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

    total_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0

    # Ensure pred_ep50 exists even if epochs < 50 (in unit tests)
    if save_fixed_epoch > 0 and pred_ep50_np is None:
        pred_ep50_np = pred_np.copy()

    saved_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if return_state else None
    saved_meta = {
        "t_key": t_key,
        "x_key": x_key,
        "win_size": win_size,
        "n_stages": n_stages,
        "rho_init": rho_init,
        "rho_min": rho_min,
        "mu_unsup": mu_unsup,
    }

    if dev.type == "cuda":
        del model, opt, Y_t, Tw_t, p_t, c_t
        if g_full_t is not None:
            del g_full_t
        if masks_3_t is not None:
            del masks_3_t
        if hqs_ctx_cached is None and hqs_ctx is not None:
            del hqs_ctx
        torch.cuda.empty_cache()

    rebal_scales = [float(d["rebal_scale"]) for d in core_w_diags if d.get("sum_b", 0.0) > 0.0]
    rebal_errs = [float(d["rebal_rel_err"]) for d in core_w_diags if d.get("sum_b", 0.0) > 0.0]

    out: Dict[str, object] = {
        "pred": pred_np, "init_hash": init_hash, "trace":trace, "sim_stop":stop or epochs,
        "pred_ep50": pred_ep50_np,
        "train_s": float(total_s),
        "infer_s": float(infer_s),
        "peak_vram_mb": float(peak_vram_mb),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "morozov_target": float(morozov_target),
        "sigma_est": float(sigma_est),
        "lam_lat_effective": float(lam_lat),
        "grad_norms": grad_norms,
        "lat_grad_norms": lat_grad_norms,
        "rhos_final": rhos_final,
        "rho_min": float(rho_min),
        "mu_unsup": float(mu_unsup),
        "loss_mode": str(loss_mode),
        "multiband": bool(multiband),
        "stage_update": bool(stage_update),
        "omitted_inter_tile_pairs": omitted_pairs,
        "n_tiles": len(tiles),
        "max_rebal_rel_err": float(max(rebal_errs)) if rebal_errs else 0.0,
        "mean_rebal_scale": float(np.mean(rebal_scales)) if rebal_scales else 1.0,
        "tile_weight_diagnostics": core_w_diags,
        "multiband_core_kappas": [round(float(k), 5) for k in core_kappas],
        "multiband_core_kappa_fallbacks": int(sum(core_kappa_fallbacks)),
        "multiband_tile_kappa_fallbacks": int(sum(tile_kappa_fallbacks)),
        "epoch_snapshots": epoch_snapshots,
        "best_epoch_metrics": best_ep_metrics,
        "final_epoch_metrics": last_ep_metrics,
        "train_last_stage_update_ratios": last_stage_train_ratios,
        **infer_extra,
    }
    if return_state:
        out["state_dict"] = saved_state
        out["model_meta"] = saved_meta
    return out
