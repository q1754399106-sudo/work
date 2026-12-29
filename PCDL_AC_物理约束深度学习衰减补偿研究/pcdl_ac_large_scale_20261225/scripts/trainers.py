"""Deterministic GPU Trainers for Large-Scale Flagship PCDL-AC Benchmark.

Capabilities:
1. `train_combo_model`: Single-section US/SS trainer with interior tiles, Morozov discrepancy barrier,
   safe post-barrier patience early exit (ONLY after ep>=55 and mean_dres < morozov_target),
   configurable n_stages=K and rho_min (for T4_SafeRho ablation), and optional `return_state=True`.
2. `infer_zero_shot`: True 0-gradient-step zero-shot inference of a frozen trained model onto an
   unseen seismic section (Suite D cross-section generalization & Suite B2 blind wells).
3. `train_multiwell_ss_model`: Group-stratified multi-well SS trainer for Suite B2 — trains ONE
   shared network across 5 real Volve training well curtains (unsupervised physics + OOB<=58Hz +
   lateral loss + scale-invariant well-tie anchor loss on the 5 training wells), then freezes
   weights for 0-gradient-step blind zero-shot inference on the 5 held-out spatial-group wells.
4. `benchmark_scaling`: Exact RTX 3070 Ti inference latency & peak GPU VRAM measurement (Suite D2).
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


def estimate_unsupervised_mu_and_rho(
    Y_norm: np.ndarray,
    T_weight: np.ndarray,
    L_Q: Optional[np.ndarray],
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]],
) -> Tuple[float, float]:
    """Return strictly unsupervised (mu_unsup, rho_init = clip(3*mu_unsup, 1e-3, 2.0))."""
    if L_Q is not None:
        _, mu = aci_1d_tw_unsupervised(Y_norm, L_Q, Tw=T_weight)
    else:
        assert L_blocks is not None
        mid_b = L_blocks[len(L_blocks) // 2]
        _, mu = aci_1d_tw_unsupervised(Y_norm[:, mid_b[0] : mid_b[1]], mid_b[2], Tw=T_weight)
    rho_init = float(max(min(3.0 * mu, 2.0), 1e-3))
    return float(mu), rho_init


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
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    lam_lat: float = 0.0,
    mu_oob: float = 4.0,
    alpha_su: float = 0.15,
    use_morozov_barrier: bool = True,
    post_barrier_patience: int = 35,
    return_state: bool = False,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Train (t_key, x_key) with zero blind-trace leakage and exact Round-3 continuity."""
    set_deterministic_seed(seed)
    rng_tile = np.random.default_rng(seed + 9999)
    dev = device or get_device()
    t0 = time.perf_counter()

    _, nx = D_obs.shape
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
    barrier_stall = 0
    epochs_run = epochs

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
            in_barrier = bool(use_morozov_barrier and sigma_est > 1e-4 and mean_dres < morozov_target)
            if in_barrier:
                score = mean_tot + 500.0 * (math.log(morozov_target) - math.log(max(mean_dres, 1e-12)))
            else:
                score = mean_tot
            if score < best_score:
                best_score, best_epoch = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        pred_scaled = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
        pred_np = pred_scaled.cpu().numpy().astype(np.float64) * obs_scale
        rhos_final = [round(float(x), 5) for x in model.get_rhos().detach().cpu().tolist()] if hasattr(model, "get_rhos") else []
    infer_s = time.perf_counter() - t_inf0
    total_s = time.perf_counter() - t0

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
        if hqs_ctx_cached is None and hqs_ctx is not None:
            del hqs_ctx
        torch.cuda.empty_cache()

    out: Dict[str, object] = {
        "pred": pred_np,
        "train_s": float(total_s),
        "infer_s": float(infer_s),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "morozov_target": float(morozov_target),
        "grad_norms": grad_norms,
        "rhos_final": rhos_final,
        "rho_min": float(rho_min),
        "mu_unsup": float(mu_unsup),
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
    """TRUE Zero-Shot Inference (ZERO gradient updates!) on a completely unseen section/well."""
    dev = device or get_device()
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale

    model = build_combo_model(
        t_key=str(model_meta["t_key"]),
        x_key=str(model_meta["x_key"]),
        win_size=int(model_meta.get("win_size", 42)),
        rho_init=float(model_meta.get("rho_init", 0.05)),
        n_stages=int(model_meta.get("n_stages", 4)),
        rho_min=float(model_meta.get("rho_min", 1e-4)),
    ).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in state_dict.items()})
    model.eval()

    Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
    p_t = torch.tensor(slope, dtype=torch.float32, device=dev)
    c_t = torch.tensor(coherency, dtype=torch.float32, device=dev)
    hqs_ctx = None
    if str(model_meta["t_key"]) == "T4_UnrolledProx":
        hqs_ctx = (
            hqs_ctx_cached
            if hqs_ctx_cached is not None
            else precompute_hqs_context(Y_norm, T_weight, L_Q=L_Q, L_blocks=L_blocks, device=dev)
        )

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_scaled = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        infer_s = time.perf_counter() - t0
        pred_np = pred_scaled.cpu().numpy().astype(np.float64) * obs_scale

    if dev.type == "cuda":
        del model, Y_t, p_t, c_t
        if hqs_ctx_cached is None and hqs_ctx is not None:
            del hqs_ctx
        torch.cuda.empty_cache()
    return {"pred": pred_np, "infer_s": float(infer_s)}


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
    lam_lat_scale: float = 0.0,
    mu_oob: float = 4.0,
    alpha_su: float = 2.0,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Suite B2: Group-stratified 2-Fold Cross-Well SS trainer -> 0-step blind zero-shot inference.

    Trains ONE shared network jointly across all `train_curtains` using:
      - Unsupervised physics loss (Tw * (L_Q d - y)) + L1/L2 + OOB(f_max<=58 Hz) + optional lateral loss
      - Scale-invariant well-tie anchor loss strictly on the training wells' anchored `[t0, t1]` spans:
            L_tie = (1 - PearsonCorr(pred_w, ref_w)) + 0.25 * MSE(zscore(pred_w), zscore(ref_w))
    Then freezes weights and performs 0-gradient-step ZERO-SHOT inference on every blind test curtain.
    """
    set_deterministic_seed(seed)
    dev = device or get_device()
    t0 = time.perf_counter()

    # Prepare GPU tensors for all training curtains
    tr_items = []
    rho_inits = []
    for c in train_curtains:
        D_obs = np.asarray(c["D_obs"], dtype=np.float64)
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        Tw = np.asarray(c["T_weight"], dtype=np.float64)
        L_Q = np.asarray(c["L_Q"], dtype=np.float64)
        slope = np.asarray(c["slope"], dtype=np.float32)
        coh = np.asarray(c["coherency"], dtype=np.float32)
        sigma_est = estimate_noise_sigma(Y_norm)
        lam_lat = float(lam_lat_scale) * max(sigma_est, 0.10) if lam_lat_scale > 0.0 else 0.0

        hqs_ctx = None
        if t_key == "T4_UnrolledProx":
            _, r0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
            rho_inits.append(r0)
            hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        ref = np.asarray(c["ref"], dtype=np.float64)
        mask = np.asarray(c["ref_mask"], dtype=bool)
        ref_m = ref[mask]
        ref_z = (ref_m - float(np.mean(ref_m))) / max(float(np.std(ref_m)), 1e-8)

        tr_items.append(
            {
                "name": str(c["name"]),
                "dt": float(c["dt"]),
                "f_max_hz": float(c["f_max_hz"]),
                "obs_scale": obs_scale,
                "lam_lat": lam_lat,
                "Y_t": torch.tensor(Y_norm, dtype=torch.float32, device=dev),
                "Tw_t": torch.tensor(Tw, dtype=torch.float32, device=dev),
                "Lq_t": torch.tensor(L_Q, dtype=torch.float32, device=dev),
                "p_t": torch.tensor(slope, dtype=torch.float32, device=dev),
                "c_t": torch.tensor(coh, dtype=torch.float32, device=dev),
                "hqs_ctx": hqs_ctx,
                "well_idx_t": torch.tensor(np.asarray(c["well_trace_idx"], dtype=np.int64), dtype=torch.long, device=dev),
                "mask_t": torch.tensor(mask, dtype=torch.bool, device=dev),
                "ref_z_t": torch.tensor(ref_z, dtype=torch.float32, device=dev),
            }
        )

    rho_shared = float(np.median(rho_inits)) if rho_inits else 0.05
    model = build_combo_model(t_key, x_key, win_size=42, rho_init=rho_shared, n_stages=4).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.12)
    rng = np.random.default_rng(seed + 777)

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
            # Scale-invariant zero-lag well-tie anchor loss ONLY on training wells
            w_tr = _extract_well_trace_torch(pred, it["well_idx_t"], half_avg=1)[it["mask_t"]]
            w_c = w_tr - torch.mean(w_tr)
            w_std = torch.sqrt(torch.mean(w_c * w_c) + 1e-8)
            w_z = w_c / w_std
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
    train_s = time.perf_counter() - t0

    # ZERO-SHOT blind inference on every held-out test curtain (0 gradient steps!)
    preds_test: Dict[str, np.ndarray] = {}
    for c in test_curtains:
        D_obs = np.asarray(c["D_obs"], dtype=np.float64)
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        Tw = np.asarray(c["T_weight"], dtype=np.float64)
        L_Q = np.asarray(c["L_Q"], dtype=np.float64)
        Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
        p_t = torch.tensor(np.asarray(c["slope"], dtype=np.float32), dtype=torch.float32, device=dev)
        c_t = torch.tensor(np.asarray(c["coherency"], dtype=np.float32), dtype=torch.float32, device=dev)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev) if t_key == "T4_UnrolledProx" else None
        with torch.no_grad():
            pred_s = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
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
    }


def benchmark_scaling(
    t_key: str,
    x_key: str,
    nt: int = 1200,
    nx_list: Sequence[int] = (128, 256, 512, 1024, 1360),
    n_repeats: int = 5,
    device: Optional[torch.device] = None,
) -> List[Dict[str, float]]:
    """Suite D2: Measure exact inference latency (ms) & peak GPU VRAM (MB) across section widths."""
    dev = device or get_device()
    rng = np.random.default_rng(20261225)
    L_dummy = np.eye(nt, dtype=np.float64)
    Tw_dummy = np.ones(nt, dtype=np.float64)
    model = build_combo_model(t_key, x_key, win_size=42, rho_init=0.05, n_stages=4).to(dev)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rows = []
    for nx in nx_list:
        Y_np = rng.normal(0.0, 1.0, size=(nt, int(nx))).astype(np.float64)
        p_t = torch.zeros((nt, int(nx)), dtype=torch.float32, device=dev)
        c_t = torch.ones((nt, int(nx)), dtype=torch.float32, device=dev)
        Y_t = torch.tensor(Y_np, dtype=torch.float32, device=dev)
        hqs_ctx = precompute_hqs_context(Y_np, Tw_dummy, L_Q=L_dummy, device=dev) if t_key == "T4_UnrolledProx" else None

        # Warmup
        with torch.no_grad():
            _ = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)

        times = []
        with torch.no_grad():
            for _ in range(n_repeats):
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(Y_t, p_t, c_t, hqs_ctx=hqs_ctx, x_offset=0)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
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
