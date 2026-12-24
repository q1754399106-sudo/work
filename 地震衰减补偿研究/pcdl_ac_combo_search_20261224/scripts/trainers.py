"""Unified Deterministic GPU Trainer for 4x4 Combo Search.

Key design guarantees:
1. Random interior-masked overlapping tiles (zero overlap double-counting, zero internal reflect
   padding gradient pollution, identical path for 1D & 2D, ConstQ & VarQ).
2. Discrepancy-Barrier Morozov Stopping:
   - Minimizes regularized total loss `mean_total` while staying above/near noise floor;
   - Applies steep barrier penalty ONLY when `mean_data_res < morozov_target` (blocks 5 dB white
     noise overfitting without prematurely freezing warm-started T4_UnrolledProx models!).
3. Strict zero-leakage HQS precomputation for T4_UnrolledProx (rho_init from unsupervised Morozov
   ACI_1D_Tw on D_obs, zero labels touched).
4. Balanced SS mode (every epoch updates full section + mild anchor on labeled trace + StratVal
   checkpointing + proper sched.step()).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from baselines import aci_1d_tw_unsupervised
from models import (
    build_combo_model,
    dip_steered_lateral_loss,
    oob_nullspace_loss,
    precompute_hqs_context,
)
from physics_ops import estimate_noise_sigma


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def estimate_unsupervised_rho_init(
    Y_norm: np.ndarray,
    T_weight: np.ndarray,
    L_Q: Optional[np.ndarray],
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]],
) -> float:
    """Strictly unsupervised initial damping rho0 for T4_UnrolledProx (3x Morozov mu_unsup)."""
    if L_Q is not None:
        _, mu = aci_1d_tw_unsupervised(Y_norm, L_Q, Tw=T_weight)
    else:
        assert L_blocks is not None
        mid_b = L_blocks[len(L_blocks) // 2]
        _, mu = aci_1d_tw_unsupervised(Y_norm[:, mid_b[0] : mid_b[1]], mid_b[2], Tw=T_weight)
    return float(max(min(3.0 * mu, 2.0), 1e-3))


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
    win_size: int = 42,
    epochs: int = 180,
    lr: float = 2.0e-3,
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    lam_lat: float = 0.0,
    mu_oob: float = 4.0,
    alpha_su: float = 0.15,
    use_morozov_barrier: bool = True,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Train any (t_key, x_key) combination with strictly zero blind-trace leakage."""
    set_deterministic_seed(seed)
    rng_tile = np.random.default_rng(seed + 9999)
    dev = device or get_device()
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
    if t_key == "T4_UnrolledProx":
        rho_init = (
            float(rho_init_cached)
            if rho_init_cached is not None
            else estimate_unsupervised_rho_init(Y_norm, T_weight, L_Q, L_blocks)
        )
        hqs_ctx = (
            hqs_ctx_cached
            if hqs_ctx_cached is not None
            else precompute_hqs_context(Y_norm, T_weight, L_Q=L_Q, L_blocks=L_blocks, device=dev)
        )

    model = build_combo_model(t_key, x_key, win_size=win_size, rho_init=rho_init).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tiles = _build_interior_tiles(nx=nx, chunk_nx=128, margin=16)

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
    warmup_ep = max(20, epochs // 8)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng_tile.permutation(len(tiles))
        ep_tot = 0.0
        ep_dres = 0.0
        n_core_tot = 0

        for step_i, ti in enumerate(order):
            x0, x1, kl, kr = tiles[int(ti)]
            gx0, gx1 = x0 + kl, x0 + kr
            n_core = gx1 - gx0
            opt.zero_grad(set_to_none=True)

            pred_tile = model(Y_t[:, x0:x1], p_t[:, x0:x1], c_t[:, x0:x1], hqs_ctx=hqs_ctx, x_offset=x0)
            pred_core = pred_tile[:, kl:kr]
            obs_core = Y_t[:, gx0:gx1]

            phys_l, dres = _physics_loss_slice(
                pred_core, obs_core, Tw_t, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=Lb_t, x_offset=gx0
            )
            lat_l = (
                float(lam_lat) * dip_steered_lateral_loss(pred_core, p_t[:, gx0:gx1], c_t[:, gx0:gx1])
                if lam_lat > 0.0
                else torch.zeros((), device=dev, dtype=pred_core.dtype)
            )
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

            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            if ep in (1, epochs // 2, epochs) and step_i == 0:
                grad_norms.append(round(gn, 2))
            opt.step()

            ep_tot += float(loss.detach().cpu().item()) * n_core
            ep_dres += dres * n_core
            n_core_tot += n_core

        sched.step()
        mean_tot = ep_tot / max(n_core_tot, 1)
        mean_dres = ep_dres / max(n_core_tot, 1)

        if mode == "SS" and val_map_t and (ep % 5 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                pe = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
                v_mse = float(np.mean([float(torch.mean((pe[:, gi] - vt) ** 2).cpu().item()) for gi, vt in val_map_t.items()]))
            if v_mse < best_score:
                best_score, best_epoch = v_mse, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif mode == "US" and ep >= warmup_ep:
            if use_morozov_barrier and sigma_est > 1e-4 and mean_dres < morozov_target:
                # Barrier ONLY when fitting below estimated noise floor (prevents 5 dB overfitting
                # while allowing T4_UnrolledProx & 15 dB models to optimize L1+OOB freely above floor)
                score = mean_tot + 500.0 * (math.log(morozov_target) - math.log(max(mean_dres, 1e-12)))
            else:
                score = mean_tot
            if score < best_score:
                best_score, best_epoch = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    model.eval()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        pred_scaled = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
        pred_np = pred_scaled.cpu().numpy().astype(np.float64) * obs_scale
        rhos_final = [round(float(x), 5) for x in model.get_rhos().detach().cpu().tolist()] if hasattr(model, "get_rhos") else []
    infer_s = time.perf_counter() - t_inf0
    total_s = time.perf_counter() - t0

    if dev.type == "cuda":
        del model, opt, Y_t, Tw_t, p_t, c_t
        if hqs_ctx_cached is None and hqs_ctx is not None:
            del hqs_ctx
        torch.cuda.empty_cache()

    return {
        "pred": pred_np,
        "train_s": float(total_s),
        "infer_s": float(infer_s),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "morozov_target": float(morozov_target),
        "grad_norms": grad_norms,
        "rhos_final": rhos_final,
    }
