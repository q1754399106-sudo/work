"""Deterministic GPU/CPU training routines for 1D and 2D PCDL-AC models.

Strictly enforces zero test-set leakage:
- Unsupervised (US) mode uses ZERO stationary labels; early stopping / best checkpoint
  is selected solely by self-supervised physics objective (or fixed epoch budget).
- Semi-supervised (SS) mode uses ONLY `train_idx` as supervised labels (e.g. trace 100)
  and ONLY `val_idx` (e.g. trace 600) for validation checkpointing / alpha selection,
  NEVER touching held-out blind traces (e.g. trace 400 and all other 698 traces).
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from models import (
    PCDL1DLSTM,
    PCDL2DPatchLSTM,
    PCDL2DStructNet,
    compute_pcdl_physics_loss,
    dip_steered_lateral_loss,
    isotropic_lateral_loss,
)


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _apply_forward_operator(
    pred: torch.Tensor,
    L_Q: Optional[torch.Tensor],
    L_blocks: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
    x_offset: int = 0,
) -> torch.Tensor:
    """Apply either single L_Q (T, T) or spatially-varying lateral block operators L_blocks
    to a contiguous slice pred covering global trace indices [x_offset, x_offset + pred.shape[1]).
    """
    if L_blocks is None:
        assert L_Q is not None
        return L_Q @ pred
    nx_chunk = pred.shape[1]
    x_end = x_offset + nx_chunk
    outs = []
    for j0, j1, Lb in L_blocks:
        o0 = max(j0, x_offset)
        o1 = min(j1, x_end)
        if o1 > o0:
            outs.append(Lb @ pred[:, (o0 - x_offset) : (o1 - x_offset)])
    return torch.cat(outs, dim=1)


def _compute_physics_loss_general(
    pred: torch.Tensor,
    obs: torch.Tensor,
    T_weight: torch.Tensor,
    lam_l1: float,
    mu_l2: float,
    L_Q: Optional[torch.Tensor] = None,
    L_blocks: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
    x_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if pred.ndim == 1:
        assert L_Q is not None
        return compute_pcdl_physics_loss(pred, obs, L_Q, T_weight, lam_l1, mu_l2)
    pred_att = _apply_forward_operator(pred, L_Q, L_blocks, x_offset=x_offset)
    res = (obs - pred_att) * T_weight.unsqueeze(1)
    data_term = torch.mean(torch.sum(res * res, dim=0))
    l1_term = torch.mean(torch.sum(torch.abs(pred), dim=0))
    l2_term = torch.mean(torch.sqrt(torch.sum(pred * pred, dim=0) + 1e-12))
    total = data_term + float(lam_l1) * l1_term + float(mu_l2) * l2_term
    return total, pred_att


def train_1d_single_trace_us(
    d_obs: np.ndarray,
    L_Q: np.ndarray,
    T_weight: np.ndarray,
    win_size: int = 42,
    epochs: int = 1000,
    lr: float = 2e-3,
    lam_l1: float = 0.05,
    mu_l2: float = 0.01,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Faithful reproduction of Gao et al. Section III-A & III-B single-trace PCDL-AC-US."""
    set_deterministic_seed(seed)
    dev = device or get_device()
    t0 = time.perf_counter()

    obs_scale = max(float(np.sqrt(np.mean(d_obs ** 2))), 1e-8)
    y_t = torch.tensor(d_obs / obs_scale, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(T_weight, dtype=torch.float32, device=dev)

    model = PCDL1DLSTM(win_size=win_size, hidden_size=64, fc_hidden=32).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    loss_hist = []
    best_loss = float("inf")
    best_state = None

    model.train()
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        pred = model(y_t)
        loss, _ = compute_pcdl_physics_loss(pred, y_t, Lq_t, Tw_t, lam_l1=lam_l1, mu_l2=mu_l2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        val = float(loss.detach().cpu().item())
        loss_hist.append(val)
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        pred_scaled = model(y_t)
        pred_att_scaled = Lq_t @ pred_scaled
        pred_np = pred_scaled.cpu().numpy().astype(np.float64) * obs_scale
        pred_att_np = pred_att_scaled.cpu().numpy().astype(np.float64) * obs_scale

    elapsed = time.perf_counter() - t0
    return {
        "pred": pred_np,
        "pred_att": pred_att_np,
        "loss_hist": loss_hist,
        "elapsed_s": float(elapsed),
        "final_loss": float(best_loss),
    }


def train_section_model(
    arch_name: str,
    D_obs: np.ndarray,
    L_Q: Optional[np.ndarray],
    T_weight: np.ndarray,
    mode: str = "US",
    D_labels: Optional[Dict[int, np.ndarray]] = None,
    val_label: Optional[Tuple[int, np.ndarray]] = None,
    slope: Optional[np.ndarray] = None,
    coherency: Optional[np.ndarray] = None,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    win_size: int = 42,
    epochs: int = 350,
    lr_un: float = 1e-3,
    lr_su: float = 5e-3,
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    lam_lat: float = 0.0,
    lat_type: str = "none",
    alpha_su: float = 10.0,
    ss_period: int = 5,
    seed: int = 20261224,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Unified deterministic trainer for 1D and 2D PCDL-AC variants on 2D sections (nt, nx).

    Supported `arch_name`:
    - "dl_ac": pure supervised PCDL1DLSTM (no L_Q loss, trained only on D_labels)
    - "pcdl_1d": original 1D PCDL1DLSTM (with lat_type="none" or "dip" for +M1)
    - "pcdl_2d_patch_lstm": +M2 multi-trace patch + LSTM
    - "pcdl_2d_struct_net": +M3 2D structure-aware ResNet + vertical BiGRU
    - "pcdl_2d_iso_smooth": same capacity 2D ResNet + vertical BiGRU without struct channels + isotropic loss
    """
    set_deterministic_seed(seed)
    dev = device or get_device()
    t0 = time.perf_counter()

    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)

    Y_t = torch.tensor(D_obs / obs_scale, dtype=torch.float32, device=dev)  # (nt, nx)
    Tw_t = torch.tensor(T_weight, dtype=torch.float32, device=dev)  # (nt,)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev) if L_Q is not None else None
    Lb_t = (
        [(j0, j1, torch.tensor(Lb, dtype=torch.float32, device=dev)) for j0, j1, Lb in L_blocks]
        if L_blocks is not None
        else None
    )

    slope_t = (
        torch.tensor(slope, dtype=torch.float32, device=dev)
        if slope is not None
        else torch.zeros_like(Y_t)
    )
    coh_t = (
        torch.tensor(coherency, dtype=torch.float32, device=dev)
        if coherency is not None
        else torch.ones_like(Y_t)
    )

    if arch_name in ("dl_ac", "pcdl_1d"):
        model: nn.Module = PCDL1DLSTM(win_size=win_size, hidden_size=64, fc_hidden=32).to(dev)
        is_2d_arch = False
    elif arch_name == "pcdl_2d_patch_lstm":
        model = PCDL2DPatchLSTM(win_size=win_size, lateral_radius=3, hidden_size=64, fc_hidden=32).to(dev)
        is_2d_arch = True
    elif arch_name == "pcdl_2d_struct_net":
        model = PCDL2DStructNet(base_ch=24, gru_hidden=24, use_struct_channels=True).to(dev)
        is_2d_arch = True
    elif arch_name == "pcdl_2d_iso_smooth":
        model = PCDL2DStructNet(base_ch=24, gru_hidden=24, use_struct_channels=False).to(dev)
        is_2d_arch = True
    else:
        raise ValueError(f"Unknown arch_name: {arch_name}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def forward_slice(x0: int, x1: int) -> torch.Tensor:
        y_sub = Y_t[:, x0:x1]
        if not is_2d_arch:
            return model(y_sub.transpose(0, 1)).transpose(0, 1)
        return model(y_sub, slope_t[:, x0:x1], coh_t[:, x0:x1])

    def compute_lat_reg_slice(pred_sub: torch.Tensor, x0: int, x1: int) -> torch.Tensor:
        if lam_lat <= 0.0 or lat_type == "none":
            return torch.zeros((), device=dev, dtype=pred_sub.dtype)
        if lat_type == "dip":
            return lam_lat * dip_steered_lateral_loss(pred_sub, slope_t[:, x0:x1], coh_t[:, x0:x1])
        if lat_type == "iso":
            return lam_lat * isotropic_lateral_loss(pred_sub)
        raise ValueError(f"Unknown lat_type: {lat_type}")

    def forward_full_eval() -> torch.Tensor:
        """Full-section no-grad inference (uses single pass when small, smooth overlap-blend if huge)."""
        if not is_2d_arch:
            # 1D trace-by-trace chunks of 128 traces (exact zero boundary effect, tiny VRAM)
            outs = []
            for b0 in range(0, nx, 128):
                b1 = min(b0 + 128, nx)
                outs.append(model(Y_t[:, b0:b1].transpose(0, 1)).transpose(0, 1))
            return torch.cat(outs, dim=1)
        # 2D full-section no_grad pass fits easily in <600 MB VRAM (zero chunk seam artifacts!)
        return model(Y_t, slope_t, coh_t)

    # Prepare contiguous overlapping spatial tiles (width <= 128 traces -> <3.5 GB peak VRAM on RTX 3070 Ti)
    chunk_nx = 128
    if nx <= chunk_nx:
        spatial_tiles = [(0, nx)]
    else:
        stride = 112
        spatial_tiles = []
        pos = 0
        while pos < nx:
            end = min(pos + chunk_nx, nx)
            start = max(0, end - chunk_nx)
            spatial_tiles.append((start, end))
            if end == nx:
                break
            pos += stride

    # Prepare labeled indices and tensors if SS / DL_AC
    lab_indices: List[int] = []
    lab_targets_t: Optional[torch.Tensor] = None
    if D_labels:
        lab_indices = sorted(D_labels.keys())
        lab_arr = np.stack([D_labels[i] / obs_scale for i in lab_indices], axis=1)  # (nt, M)
        lab_targets_t = torch.tensor(lab_arr, dtype=torch.float32, device=dev)

    val_idx_i: Optional[int] = None
    val_target_t: Optional[torch.Tensor] = None
    if val_label is not None:
        val_idx_i = int(val_label[0])
        val_target_t = torch.tensor(val_label[1] / obs_scale, dtype=torch.float32, device=dev)

    opt = torch.optim.Adam(model.parameters(), lr=lr_su if arch_name == "dl_ac" else lr_un)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_un * 0.15)

    loss_un_hist: List[float] = []
    loss_su_hist: List[float] = []
    val_mse_hist: List[float] = []
    best_metric = float("inf")
    best_state = None
    grad_norm_samples: List[float] = []

    use_trace_minibatch = (not is_2d_arch) and (lat_type == "none") and (arch_name != "dl_ac") and (Lb_t is None)
    batch_size = 96

    # Local 2D tile containing the labeled trace(s) for SS updates
    if lab_indices:
        c_mid = int(round(float(np.mean(lab_indices))))
        lab_x0 = max(0, min(c_mid - chunk_nx // 2, max(0, nx - chunk_nx)))
        lab_x1 = min(nx, lab_x0 + chunk_nx)
        lab_local_cols = [i - lab_x0 for i in lab_indices if lab_x0 <= i < lab_x1]
    else:
        lab_x0, lab_x1, lab_local_cols = 0, min(nx, chunk_nx), []

    model.train()
    for ep in range(1, epochs + 1):
        if arch_name == "dl_ac":
            assert lab_targets_t is not None and len(lab_indices) > 0
            opt.zero_grad(set_to_none=True)
            y_lab = Y_t[:, lab_indices].transpose(0, 1)
            pred_lab = model(y_lab).transpose(0, 1)
            loss = torch.mean(torch.sum((pred_lab - lab_targets_t) ** 2, dim=0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            loss_su_hist.append(float(loss.detach().cpu().item()))

        elif mode == "US":
            if use_trace_minibatch and nx > batch_size:
                perm = torch.randperm(nx, device=dev)
                ep_loss = 0.0
                n_steps = 0
                for b0 in range(0, nx, batch_size):
                    idx_b = perm[b0 : b0 + batch_size]
                    opt.zero_grad(set_to_none=True)
                    y_b = Y_t[:, idx_b]
                    pred_b = model(y_b.transpose(0, 1)).transpose(0, 1)
                    loss_b, _ = _compute_physics_loss_general(
                        pred_b, y_b, Tw_t, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=None
                    )
                    loss_b.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
                    if ep in (1, epochs // 2, epochs) and n_steps == 0:
                        grad_norm_samples.append(gn)
                    opt.step()
                    ep_loss += float(loss_b.detach().cpu().item())
                    n_steps += 1
                sched.step()
                cur_loss = ep_loss / max(n_steps, 1)
            else:
                ep_loss = 0.0
                for t_i, (x0, x1) in enumerate(spatial_tiles):
                    opt.zero_grad(set_to_none=True)
                    pred_sub = forward_slice(x0, x1)
                    phys_loss, _ = _compute_physics_loss_general(
                        pred_sub, Y_t[:, x0:x1], Tw_t, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=Lb_t, x_offset=x0
                    )
                    lat_loss = compute_lat_reg_slice(pred_sub, x0, x1)
                    loss = phys_loss + lat_loss
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
                    if ep in (1, epochs // 2, epochs) and t_i == 0:
                        grad_norm_samples.append(gn)
                    opt.step()
                    ep_loss += float(loss.detach().cpu().item())
                sched.step()
                cur_loss = ep_loss / len(spatial_tiles)

            loss_un_hist.append(cur_loss)
            if cur_loss < best_metric:
                best_metric = cur_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        elif mode == "SS":
            assert lab_targets_t is not None and len(lab_indices) > 0
            is_full_step = (ep % ss_period == 0) or (ep == 1)

            if is_full_step:
                for pg in opt.param_groups:
                    pg["lr"] = lr_un
                ep_phys = 0.0
                for t_i, (x0, x1) in enumerate(spatial_tiles):
                    opt.zero_grad(set_to_none=True)
                    pred_sub = forward_slice(x0, x1)
                    phys_un, _ = _compute_physics_loss_general(
                        pred_sub, Y_t[:, x0:x1], Tw_t, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=Lb_t, x_offset=x0
                    )
                    lat_loss = compute_lat_reg_slice(pred_sub, x0, x1)
                    loss = phys_un + lat_loss
                    # Include labeled trace(s) falling inside this spatial tile
                    local_pairs = [(k_m, gi - x0) for k_m, gi in enumerate(lab_indices) if x0 <= gi < x1]
                    if local_pairs:
                        km_idx = [p[0] for p in local_pairs]
                        lc_idx = [p[1] for p in local_pairs]
                        su_fit = torch.mean(torch.sum((pred_sub[:, lc_idx] - lab_targets_t[:, km_idx]) ** 2, dim=0))
                        loss = loss + float(alpha_su) * su_fit
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
                    if ep in (1, epochs // 2, epochs) and t_i == 0:
                        grad_norm_samples.append(gn)
                    opt.step()
                    ep_phys += float(phys_un.detach().cpu().item())
                loss_un_hist.append(ep_phys / len(spatial_tiles))
            else:
                for pg in opt.param_groups:
                    pg["lr"] = lr_su
                opt.zero_grad(set_to_none=True)
                if not is_2d_arch and Lb_t is None:
                    y_lab = Y_t[:, lab_indices]
                    pred_lab = model(y_lab.transpose(0, 1)).transpose(0, 1)
                    phys_lab, _ = _compute_physics_loss_general(
                        pred_lab, y_lab, Tw_t, lam_l1, mu_l2, L_Q=Lq_t, L_blocks=None
                    )
                    su_fit = torch.mean(torch.sum((pred_lab - lab_targets_t) ** 2, dim=0))
                    loss = phys_lab + float(alpha_su) * su_fit
                else:
                    pred_sub = forward_slice(lab_x0, lab_x1)
                    su_fit = torch.mean(
                        torch.sum((pred_sub[:, lab_local_cols] - lab_targets_t) ** 2, dim=0)
                    )
                    phys_anchor, _ = _compute_physics_loss_general(
                        pred_sub,
                        Y_t[:, lab_x0:lab_x1],
                        Tw_t,
                        lam_l1,
                        mu_l2,
                        L_Q=Lq_t,
                        L_blocks=Lb_t,
                        x_offset=lab_x0,
                    )
                    lat_loss = compute_lat_reg_slice(pred_sub, lab_x0, lab_x1)
                    loss = 0.25 * (phys_anchor + lat_loss) + float(alpha_su) * su_fit
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                loss_su_hist.append(float(loss.detach().cpu().item()))

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Validation checkpointing ONLY for SS / DL_AC using strictly held-out val_idx (e.g. trace 600)
        if (mode == "SS" or arch_name == "dl_ac") and (val_target_t is not None) and (ep % 5 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                pred_eval = forward_full_eval()
                v_mse = float(torch.mean((pred_eval[:, val_idx_i] - val_target_t) ** 2).cpu().item())
            val_mse_hist.append(v_mse)
            if v_mse < best_metric:
                best_metric = v_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    model.eval()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        pred_scaled = forward_full_eval()
        pred_att_scaled = _apply_forward_operator(pred_scaled, Lq_t, Lb_t, x_offset=0)
        pred_np = pred_scaled.cpu().numpy().astype(np.float64) * obs_scale
        pred_att_np = pred_att_scaled.cpu().numpy().astype(np.float64) * obs_scale
    infer_s = time.perf_counter() - t_inf0
    total_s = time.perf_counter() - t0

    if dev.type == "cuda":
        del model, opt, Y_t, Tw_t, slope_t, coh_t
        torch.cuda.empty_cache()

    return {
        "pred": pred_np,
        "pred_att": pred_att_np,
        "train_s": float(total_s),
        "infer_s": float(infer_s),
        "n_params": int(n_params),
        "loss_un_hist": loss_un_hist,
        "loss_su_hist": loss_su_hist,
        "val_mse_hist": val_mse_hist,
        "grad_norm_samples": grad_norm_samples,
    }
