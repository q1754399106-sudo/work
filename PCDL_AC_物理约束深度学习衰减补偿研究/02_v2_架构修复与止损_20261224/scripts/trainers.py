"""v2 Bug-fixed deterministic GPU trainers with:
1. Random spatial-tile shuffling + interior-only loss masking (zero boundary reflect artifacts,
   zero overlap double-counting).
2. Unsupervised Morozov discrepancy early stopping (prevents 5 dB noise overfitting from blind
   min(train_loss) selection!).
3. Fixed SS mode: calls sched.step() properly, balanced full-section unsupervised physics EVERY
   epoch + mild labeled anchor, validated strictly on 2-zone StratVal traces (zero blind leakage).
4. Data-driven coherence-band out-of-band null-space penalty (f > f_max only).
5. Optional 3-point Q-uncertainty marginalization loss for E3b/E3c +UQ ablation.
6. Consistent optimization path for 1D even under spatially varying block L_Q (no silent switch).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from models import (
    PCDL1DLSTM,
    PCDL1DMatchedResBiGRU,
    PCDL2DDipWarpNet,
    PCDL2DStructNetV2,
    compute_pcdl_physics_loss,
    dip_steered_lateral_loss,
    isotropic_lateral_loss,
    oob_nullspace_loss,
    uq_marginal_physics_loss,
)
from physics_ops import estimate_noise_sigma


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _apply_forward_op(
    pred: torch.Tensor,
    L_Q: Optional[torch.Tensor],
    L_blocks: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
    x_offset: int = 0,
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
    L_Q: Optional[torch.Tensor] = None,
    L_blocks: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
    L_uq: Optional[List[Tuple[float, torch.Tensor]]] = None,
    x_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Returns (total_phys_loss, pred_att, raw_weighted_data_mse_per_trace)."""
    if L_uq is not None:
        total, pred_att = uq_marginal_physics_loss(pred, obs, L_uq, Tw, lam_l1, mu_l2)
        with torch.no_grad():
            res = (obs - pred_att) * Tw.unsqueeze(1)
            data_per_tr = float(torch.mean(torch.sum(res * res, dim=0)).cpu().item())
        return total, pred_att, data_per_tr

    pred_att = _apply_forward_op(pred, L_Q, L_blocks, x_offset=x_offset)
    res = (obs - pred_att) * Tw.unsqueeze(1)
    data_term = torch.mean(torch.sum(res * res, dim=0))
    l1_term = torch.mean(torch.sum(torch.abs(pred), dim=0))
    l2_term = torch.mean(torch.sqrt(torch.sum(pred * pred, dim=0) + 1e-12))
    total = data_term + float(lam_l1) * l1_term + float(mu_l2) * l2_term
    return total, pred_att, float(data_term.detach().cpu().item())


def _build_interior_tiles(nx: int, chunk_nx: int = 128, margin: int = 16) -> List[Tuple[int, int, int, int]]:
    """Build overlapping tiles (x0, x1, keep_l, keep_r) such that interior slices
    [x0 + keep_l : x0 + keep_r] partition [0, nx) cleanly WITHOUT double-counting
    and WITHOUT computing loss on artificial internal reflect-padded tile edges!
    """
    if nx <= chunk_nx:
        return [(0, nx, 0, nx)]
    core_w = chunk_nx - 2 * margin
    tiles = []
    c0 = 0
    while c0 < nx:
        c1 = min(c0 + core_w, nx)
        x0 = max(0, c0 - margin)
        x1 = min(nx, c1 + margin)
        keep_l = c0 - x0
        keep_r = c1 - x0
        tiles.append((x0, x1, keep_l, keep_r))
        c0 = c1
    return tiles


def train_1d_single_trace_auto_us(
    d_obs: np.ndarray,
    L_Q: np.ndarray,
    T_weight: np.ndarray,
    dt: float,
    f_max_hz: float,
    is_noiseless: bool = False,
    win_size: int = 42,
    epochs: int = 800,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """v2 E1 single-trace unsupervised trainer with ZERO-LEAKAGE Morozov auto-selection of lam_l1.

    Replaces v1's mis-calibrated hardcoded lam_l1=0.25 with unsupervised discrepancy selection
    over {0.005, 0.02, 0.08, 0.25} (matching paper Section V-B's unsupervised selection philosophy
    without touching ground truth!).
    """
    dev = device or get_device()
    t0 = time.perf_counter()
    nt = len(d_obs)
    obs_scale = max(float(np.sqrt(np.mean(d_obs ** 2))), 1e-8)
    y_norm = d_obs / obs_scale
    sigma_est = estimate_noise_sigma(y_norm)
    tw_pow = float(np.sum(T_weight ** 2))
    target_res = (sigma_est ** 2) * tw_pow * 0.98

    y_t = torch.tensor(y_norm, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(T_weight, dtype=torch.float32, device=dev)

    lam_grid = [1e-4] if is_noiseless else [0.005, 0.02, 0.08, 0.20]
    mu_oob = 0.0 if is_noiseless else 1.5

    best_candidate = None
    best_gap = float("inf")
    cand_logs = []

    for lam_c in lam_grid:
        set_deterministic_seed(seed)
        model = PCDL1DLSTM(win_size=win_size, hidden_size=64, fc_hidden=32).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3 if is_noiseless else 2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

        best_ep_score = float("inf")
        best_state = None
        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            pred = model(y_t)
            phys_l, pred_att = compute_pcdl_physics_loss(pred, y_t, Lq_t, Tw_t, lam_l1=lam_c, mu_l2=0.5 * lam_c)
            loss = phys_l
            if mu_oob > 0.0:
                loss = loss + mu_oob * oob_nullspace_loss(pred, dt=dt, f_max_hz=f_max_hz)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

            if ep >= 80 or is_noiseless:
                with torch.no_grad():
                    res_w = float(torch.sum(((y_t - pred_att) * Tw_t) ** 2).cpu().item())
                score = float(loss.detach().cpu().item()) if is_noiseless else abs(math.log(max(res_w, 1e-12)) - math.log(max(target_res, 1e-12)))
                if score < best_ep_score:
                    best_ep_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            ps = model(y_t)
            pa = Lq_t @ ps
            res_final = float(torch.sum(((y_t - pa) * Tw_t) ** 2).cpu().item())
            # Unsupervised Morozov discrepancy criterion + mild preference against zero-collapse
            pred_energy = float(torch.mean(ps * ps).cpu().item())
            gap = (
                res_final
                if is_noiseless
                else abs(math.log(max(res_final, 1e-12)) - math.log(max(target_res, 1e-12))) + (10.0 if pred_energy < 0.05 else 0.0)
            )
            cand_logs.append({"lam": lam_c, "res_final": res_final, "target_res": target_res, "gap": gap})
            if gap < best_gap:
                best_gap = gap
                best_candidate = {
                    "pred": ps.cpu().numpy().astype(np.float64) * obs_scale,
                    "pred_att": pa.cpu().numpy().astype(np.float64) * obs_scale,
                    "selected_lam": lam_c,
                }
        del model, opt
        torch.cuda.empty_cache()

    assert best_candidate is not None
    best_candidate["elapsed_s"] = float(time.perf_counter() - t0)
    best_candidate["cand_logs"] = cand_logs
    return best_candidate


def train_section_v2(
    arch_name: str,
    D_obs: np.ndarray,
    L_Q: Optional[np.ndarray],
    T_weight: np.ndarray,
    dt: float,
    f_max_hz: float,
    mode: str = "US",
    D_labels: Optional[Dict[int, np.ndarray]] = None,
    val_labels: Optional[Dict[int, np.ndarray]] = None,
    slope: Optional[np.ndarray] = None,
    coherency: Optional[np.ndarray] = None,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    L_uq: Optional[List[Tuple[float, np.ndarray]]] = None,
    win_size: int = 42,
    epochs: int = 160,
    lr: float = 2.0e-3,
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    lam_lat: float = 0.0,
    lat_type: str = "none",
    mu_oob: float = 2.0,
    alpha_su: float = 0.15,
    use_morozov_stop: bool = True,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Unified bug-fixed v2 trainer for 1D and 2D PCDL models.

    Supported `arch_name`:
    - "pcdl_1d_lstm": Paper Fig. 1 1D LSTM
    - "pcdl_1d_matched": Strictly-1D matched ResNet+ChannelLN+BiGRU+ResidualSkip (zero lateral)
    - "pcdl_2d_iso_v2": Cleaned 2D StructNet (ChannelLN, no struct channels) + iso loss
    - "pcdl_2d_struct_v2": Cleaned 2D StructNet (ChannelLN, with struct channels) + dip loss
    - "pcdl_2d_dipwarp": Explicit Dip-Warped Coherency-Gated 2D Network + dip loss
    """
    set_deterministic_seed(seed)
    rng_tile = np.random.default_rng(seed + 9999)
    dev = device or get_device()
    t0 = time.perf_counter()

    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    sigma_est = estimate_noise_sigma(Y_norm)
    tw_pow = float(np.sum(T_weight ** 2))
    # Weighted Morozov discrepancy target per trace: sigma_est^2 * sum(Tw^2)
    morozov_target = max((sigma_est ** 2) * tw_pow * 0.98, 1e-8)

    Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(T_weight, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev) if L_Q is not None else None
    Lb_t = [(j0, j1, torch.tensor(Lb, dtype=torch.float32, device=dev)) for j0, j1, Lb in L_blocks] if L_blocks is not None else None
    Luq_t = [(w, torch.tensor(Lm, dtype=torch.float32, device=dev)) for w, Lm in L_uq] if L_uq is not None else None

    p_t = torch.tensor(slope, dtype=torch.float32, device=dev) if slope is not None else torch.zeros_like(Y_t)
    c_t = torch.tensor(coherency, dtype=torch.float32, device=dev) if coherency is not None else torch.ones_like(Y_t)

    if arch_name == "pcdl_1d_lstm":
        model: nn.Module = PCDL1DLSTM(win_size=win_size, hidden_size=64, fc_hidden=32).to(dev)
        is_lstm_1d = True
    elif arch_name == "pcdl_1d_matched":
        model = PCDL1DMatchedResBiGRU(base_ch=24, gru_hidden=24).to(dev)
        is_lstm_1d = False
    elif arch_name == "pcdl_2d_iso_v2":
        model = PCDL2DStructNetV2(base_ch=24, gru_hidden=24, use_struct_channels=False).to(dev)
        is_lstm_1d = False
    elif arch_name == "pcdl_2d_struct_v2":
        model = PCDL2DStructNetV2(base_ch=24, gru_hidden=24, use_struct_channels=True).to(dev)
        is_lstm_1d = False
    elif arch_name == "pcdl_2d_dipwarp":
        model = PCDL2DDipWarpNet(base_ch=24, gru_hidden=24).to(dev)
        is_lstm_1d = False
    else:
        raise ValueError(f"Unknown v2 arch_name: {arch_name}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def forward_slice(x0: int, x1: int) -> torch.Tensor:
        y_sub = Y_t[:, x0:x1]
        if is_lstm_1d:
            return model(y_sub.transpose(0, 1)).transpose(0, 1)
        return model(y_sub, p_t[:, x0:x1], c_t[:, x0:x1])

    def forward_full_eval() -> torch.Tensor:
        if is_lstm_1d:
            return torch.cat([model(Y_t[:, b : b + 128].transpose(0, 1)).transpose(0, 1) for b in range(0, nx, 128)], dim=1)
        # Because v2 uses ChannelLayerNorm (zero tile-width dependence!), full-section eval has ZERO domain shift!
        return model(Y_t, p_t, c_t)

    def compute_lat_reg(pred_core: torch.Tensor, gx0: int, gx1: int) -> torch.Tensor:
        if lam_lat <= 0.0 or lat_type == "none":
            return torch.zeros((), device=dev, dtype=pred_core.dtype)
        if lat_type == "dip":
            return lam_lat * dip_steered_lateral_loss(pred_core, p_t[:, gx0:gx1], c_t[:, gx0:gx1])
        if lat_type == "iso":
            return lam_lat * isotropic_lateral_loss(pred_core)
        raise ValueError(f"Unknown lat_type: {lat_type}")

    # Interior-masked overlapping tiles: EVERY method (1D & 2D, ConstQ & VarQ) uses the EXACT SAME
    # tile partitioning & random tile shuffling (eliminates silent path switching & boundary artifacts!)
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.15)

    best_score = float("inf")
    best_state = None
    best_epoch = epochs
    grad_norm_samples: List[float] = []
    warmup_ep = max(25, epochs // 6)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng_tile.permutation(len(tiles))
        ep_total = 0.0
        ep_data_res = 0.0
        ep_oob = 0.0
        n_core_tot = 0

        for step_i, ti in enumerate(order):
            x0, x1, kl, kr = tiles[int(ti)]
            gx0, gx1 = x0 + kl, x0 + kr
            n_core = gx1 - gx0
            opt.zero_grad(set_to_none=True)

            pred_full_tile = forward_slice(x0, x1)
            # Crop strictly to interior core [kl:kr] so internal reflect-padded tile edges NEVER pollute gradients!
            pred_core = pred_full_tile[:, kl:kr]
            obs_core = Y_t[:, gx0:gx1]

            phys_l, _, data_res_tr = _physics_loss_slice(
                pred_core, obs_core, Tw_t, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=Lb_t, L_uq=Luq_t, x_offset=gx0
            )
            lat_l = compute_lat_reg(pred_core, gx0, gx1)
            oob_l = (
                float(mu_oob) * oob_nullspace_loss(pred_core, dt=dt, f_max_hz=f_max_hz)
                if mu_oob > 0.0
                else torch.zeros((), device=dev, dtype=pred_core.dtype)
            )
            loss = phys_l + lat_l + oob_l

            # Balanced joint SS (every epoch updates full section + mild anchor on labeled traces in this core)
            if mode == "SS" and lab_map_t:
                su_terms = [torch.sum((pred_core[:, gi - gx0] - target_t) ** 2) for gi, target_t in lab_map_t.items() if gx0 <= gi < gx1]
                if su_terms:
                    loss = loss + float(alpha_su) * torch.mean(torch.stack(su_terms))

            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            if ep in (1, epochs // 2, epochs) and step_i == 0:
                grad_norm_samples.append(gn)
            opt.step()

            ep_total += float(loss.detach().cpu().item()) * n_core
            ep_data_res += data_res_tr * n_core
            ep_oob += float(oob_l.detach().cpu().item()) * n_core
            n_core_tot += n_core

        # Always step LR scheduler in BOTH US and SS modes (fixes v1 SS missing sched.step() bug!)
        sched.step()
        mean_total = ep_total / max(n_core_tot, 1)
        mean_data_res = ep_data_res / max(n_core_tot, 1)

        if mode == "SS" and val_map_t and (ep % 5 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                pe = forward_full_eval()
                v_mse = float(np.mean([float(torch.mean((pe[:, gi] - vt) ** 2).cpu().item()) for gi, vt in val_map_t.items()]))
            if v_mse < best_score:
                best_score, best_epoch = v_mse, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif mode == "US" and ep >= warmup_ep:
            if use_morozov_stop and sigma_est > 1e-4:
                # Morozov discrepancy stopping: prefer checkpoint closest to noise floor (prevents noise overfit!)
                # Slightly conservative target (1.02 * morozov_target) stops BEFORE fitting high-freq random noise
                score = abs(math.log(max(mean_data_res, 1e-12)) - math.log(1.02 * morozov_target))
            else:
                score = mean_total
            if score < best_score:
                best_score, best_epoch = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    model.eval()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        pred_scaled = forward_full_eval()
        if Luq_t is not None:
            pred_att_scaled = Luq_t[len(Luq_t) // 2][1] @ pred_scaled
        else:
            pred_att_scaled = _apply_forward_op(pred_scaled, Lq_t, Lb_t, x_offset=0)
        pred_np = pred_scaled.cpu().numpy().astype(np.float64) * obs_scale
        pred_att_np = pred_att_scaled.cpu().numpy().astype(np.float64) * obs_scale
    infer_s = time.perf_counter() - t_inf0
    total_s = time.perf_counter() - t0

    if dev.type == "cuda":
        del model, opt, Y_t, Tw_t, p_t, c_t
        torch.cuda.empty_cache()

    return {
        "pred": pred_np,
        "pred_att": pred_att_np,
        "train_s": float(total_s),
        "infer_s": float(infer_s),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "morozov_target": float(morozov_target),
        "grad_norm_samples": grad_norm_samples,
    }
