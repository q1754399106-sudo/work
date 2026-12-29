"""Unified Training Engine for Matched CNN vs Transformer Joint Q(t,x) & Compensation Benchmark.

Supports:
- Identical training recipe across M1_LocalCNN, M2_MultiScaleUNet, M3_PureGlobalViT, M4_HybridConvTrans
- Physics-preserving data augmentations (horizontal flip + waveform polarity flip)
- Data-scale subsets (N_train in {60, 240, 1200})
- Input ablation (8-ch multi-band analytic envelope vs 3-ch raw Y + coords)
- Task ablation (joint Q+D vs q_only vs d_only)
- Mixed-precision AMP fp16 on RTX 3070 Ti with compact VRAM footprint (<2.2 GB)
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models_jointq import build_model, count_parameters
from physics_jointq import compute_multiband_features_torch


def set_global_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


class SeismicJointDataset(Dataset):
    def __init__(self, npz_path: Path, n_limit: Optional[int] = None, augment: bool = False):
        data = np.load(npz_path)
        n_total = data["D_obs"].shape[0]
        n_use = n_total if n_limit is None else min(int(n_limit), n_total)
        self.D_obs = np.ascontiguousarray(data["D_obs"][:n_use], dtype=np.float32)
        self.D_sta = np.ascontiguousarray(data["D_sta"][:n_use], dtype=np.float32)
        self.beta_true = np.ascontiguousarray(data["beta_true"][:n_use], dtype=np.float32)
        self.tstar_true = np.ascontiguousarray(data["tstar_true"][:n_use], dtype=np.float32)
        self.anom_mask = np.ascontiguousarray(data["anom_mask"][:n_use], dtype=np.uint8)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return int(self.D_obs.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y = self.D_obs[idx].copy()
        d = self.D_sta[idx].copy()
        b = self.beta_true[idx].copy()
        ts = self.tstar_true[idx].copy()
        if self.augment:
            if np.random.random() < 0.5:
                y = y[:, ::-1].copy()
                d = d[:, ::-1].copy()
                b = b[:, ::-1].copy()
                ts = ts[:, ::-1].copy()
            if np.random.random() < 0.5:
                y = -y
                d = -d
        return (
            torch.from_numpy(y),
            torch.from_numpy(d),
            torch.from_numpy(b),
            torch.from_numpy(ts),
        )


def compute_joint_loss(
    out: Dict[str, torch.Tensor],
    d_true: torch.Tensor,
    beta_true: torch.Tensor,
    tstar_true: torch.Tensor,
    loss_weights: Dict[str, float],
    task_mode: str = "joint",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    d_hat = out["d_hat"].float()
    beta_hat = out["beta_hat"].float()
    tstar_hat = out["tstar_hat"].float()
    d_t = d_true.float()
    b_t = beta_true.float()
    ts_t = tstar_true.float()

    loss_wave_mse = F.mse_loss(d_hat, d_t)
    loss_wave_l1 = F.l1_loss(d_hat, d_t)
    # Multi-frequency log-amplitude spectral loss along time axis
    spec_p = torch.abs(torch.fft.rfft(d_hat, dim=1))
    spec_t = torch.abs(torch.fft.rfft(d_t, dim=1))
    loss_spec = F.l1_loss(torch.log(spec_p + 1e-3), torch.log(spec_t + 1e-3))

    loss_beta = F.smooth_l1_loss(beta_hat, b_t, beta=0.25)
    loss_tstar = F.smooth_l1_loss(100.0 * tstar_hat, 100.0 * ts_t, beta=0.25)
    tv_t = torch.mean(torch.abs(beta_hat[:, 1:, :] - beta_hat[:, :-1, :]))
    tv_x = torch.mean(torch.abs(beta_hat[:, :, 1:] - beta_hat[:, :, :-1]))
    loss_tv = tv_t + tv_x

    w_wave = (
        float(loss_weights["wave_mse"]) * loss_wave_mse
        + float(loss_weights["wave_l1"]) * loss_wave_l1
        + float(loss_weights["wave_spec"]) * loss_spec
    )
    w_q = (
        float(loss_weights["beta_l1"]) * loss_beta
        + float(loss_weights["tstar_l1"]) * loss_tstar
        + float(loss_weights["beta_tv"]) * loss_tv
    )

    if task_mode == "joint":
        total = w_wave + w_q
    elif task_mode == "q_only":
        total = w_q
    elif task_mode == "d_only":
        total = w_wave
    else:
        raise ValueError(f"Unknown task_mode: {task_mode}")

    comps = {
        "total": float(total.item()),
        "wave_mse": float(loss_wave_mse.item()),
        "wave_spec": float(loss_spec.item()),
        "beta_l1": float(loss_beta.item()),
        "tstar_l1": float(loss_tstar.item()),
        "tv": float(loss_tv.item()),
    }
    return total, comps


def train_single_run(
    run_id: str,
    arch_name: str,
    train_npz: Path,
    val_npz: Path,
    ckpt_path: Path,
    log_json_path: Path,
    config: Dict[str, object],
    seed: int,
    n_train: int = 1200,
    epochs: Optional[int] = None,
    include_spectral: bool = True,
    task_mode: str = "joint",
    device_str: str = "cuda",
) -> Dict[str, object]:
    """Train a single matched model run and save best-val checkpoint + training summary JSON."""
    if ckpt_path.exists() and log_json_path.exists():
        return json.loads(log_json_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    set_global_seed(seed)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    tr_cfg = config["training"]  # type: ignore[index]
    grid_cfg = config["grid"]  # type: ignore[index]
    dt = float(grid_cfg["dt"])
    batch_size = int(tr_cfg["batch_size"])
    if epochs is None:
        if n_train <= 60:
            epochs = int(tr_cfg["epochs_scale_60"])
        elif n_train <= 240:
            epochs = int(tr_cfg["epochs_scale_240"])
        else:
            epochs = int(tr_cfg["epochs_full"])
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    warmup_ep = int(tr_cfg["warmup_epochs"])
    grad_clip = float(tr_cfg["grad_clip"])
    use_amp = bool(tr_cfg["use_amp"]) and (device.type == "cuda")
    loss_weights: Dict[str, float] = tr_cfg["loss_weights"]  # type: ignore[assignment]

    in_ch = 8 if include_spectral else 3
    model = build_model(arch_name, in_ch=in_ch, dt=dt).to(device)
    n_params = count_parameters(model)

    ds_train = SeismicJointDataset(train_npz, n_limit=n_train, augment=True)
    ds_val = SeismicJointDataset(val_npz, n_limit=None, augment=False)
    # Precompute multi-band input features ONCE on GPU -> float16 in RAM (zero repeated FFT/Hilbert overhead!)
    def _precompute_features(y_np: np.ndarray) -> np.ndarray:
        n_s = y_np.shape[0]
        feats_list = []
        with torch.no_grad():
            for i0 in range(0, n_s, 64):
                yb = torch.from_numpy(y_np[i0 : i0 + 64]).to(device)
                xf = compute_multiband_features_torch(yb, dt=dt, include_spectral=include_spectral)
                feats_list.append(xf.half().cpu().numpy())
        return np.concatenate(feats_list, axis=0)

    x_train_pre = _precompute_features(ds_train.D_obs)
    x_val_pre = _precompute_features(ds_val.D_obs)

    class _FastPrecompDS(Dataset):
        def __init__(self, x_arr, d_arr, b_arr, ts_arr, augment: bool):
            self.x = x_arr
            self.d = d_arr
            self.b = b_arr
            self.ts = ts_arr
            self.augment = augment

        def __len__(self):
            return int(self.x.shape[0])

        def __getitem__(self, idx):
            x = self.x[idx].astype(np.float32)
            d = self.d[idx].copy()
            b = self.b[idx].copy()
            ts = self.ts[idx].copy()
            if self.augment:
                if np.random.random() < 0.5:
                    x = x[:, :, ::-1].copy()
                    x[-1] = -x[-1]
                    d = d[:, ::-1].copy()
                    b = b[:, ::-1].copy()
                    ts = ts[:, ::-1].copy()
                if np.random.random() < 0.5:
                    x[0] = -x[0]
                    d = -d
            return torch.from_numpy(x), torch.from_numpy(d), torch.from_numpy(b), torch.from_numpy(ts)

    gen = torch.Generator().manual_seed(int(seed))
    dl_train = DataLoader(
        _FastPrecompDS(x_train_pre, ds_train.D_sta, ds_train.beta_true, ds_train.tstar_true, augment=True),
        batch_size=min(batch_size, len(ds_train)), shuffle=True, drop_last=False, generator=gen,
    )
    dl_val = DataLoader(
        _FastPrecompDS(x_val_pre, ds_val.D_sta, ds_val.beta_true, ds_val.tstar_true, augment=False),
        batch_size=batch_size, shuffle=False, drop_last=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_ep:
            return float(ep + 1) / float(max(warmup_ep, 1))
        progress = float(ep - warmup_ep) / float(max(epochs - warmup_ep, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics: Dict[str, float] = {}
    history: List[Dict[str, float]] = []
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_json_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr_batches = 0
        for x_in, d_b, b_b, ts_b in dl_train:
            x_in = x_in.to(device, non_blocking=True)
            d_b = d_b.to(device, non_blocking=True)
            b_b = b_b.to(device, non_blocking=True)
            ts_b = ts_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x_in)
                loss, _ = compute_joint_loss(out, d_b, b_b, ts_b, loss_weights=loss_weights, task_mode=task_mode)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item())
            n_tr_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        va_loss_sum = 0.0
        va_snr_list, va_brmse_list = [], []
        n_va_batches = 0
        with torch.no_grad():
            for x_in, d_b, b_b, ts_b in dl_val:
                x_in = x_in.to(device, non_blocking=True)
                d_b = d_b.to(device, non_blocking=True)
                b_b = b_b.to(device, non_blocking=True)
                ts_b = ts_b.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(x_in)
                    vloss, _ = compute_joint_loss(out, d_b, b_b, ts_b, loss_weights=loss_weights, task_mode=task_mode)
                va_loss_sum += float(vloss.item())
                n_va_batches += 1

                dh = out["d_hat"].float()
                bh = out["beta_hat"].float()
                for k in range(dh.shape[0]):
                    sig_e = float(torch.sum(d_b[k].float() ** 2).item())
                    err_e = float(torch.sum((dh[k] - d_b[k].float()) ** 2).item())
                    va_snr_list.append(10.0 * math.log10(sig_e / max(err_e, 1e-30)))
                    va_brmse_list.append(math.sqrt(float(torch.mean((bh[k] - b_b[k].float()) ** 2).item())))

        tr_loss = tr_loss_sum / max(n_tr_batches, 1)
        va_loss = va_loss_sum / max(n_va_batches, 1)
        va_snr = float(np.mean(va_snr_list))
        va_brmse = float(np.mean(va_brmse_list))

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            history.append({
                "epoch": ep,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_snr_db": va_snr,
                "val_beta_rmse": va_brmse,
            })

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = ep
            best_val_metrics = {
                "val_loss": va_loss,
                "val_snr_db": va_snr,
                "val_beta_rmse": va_brmse,
            }
            torch.save(
                {
                    "run_id": run_id,
                    "arch_name": arch_name,
                    "in_ch": in_ch,
                    "include_spectral": include_spectral,
                    "task_mode": task_mode,
                    "n_train": n_train,
                    "seed": seed,
                    "dt": dt,
                    "n_params": n_params,
                    "best_epoch": best_epoch,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )

    wall_s = float(time.perf_counter() - t0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    summary = {
        "run_id": run_id,
        "arch_name": arch_name,
        "n_params": n_params,
        "in_ch": in_ch,
        "include_spectral": bool(include_spectral),
        "task_mode": task_mode,
        "n_train": int(n_train),
        "seed": int(seed),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val": best_val_metrics,
        "wall_time_s": wall_s,
        "peak_vram_mb": peak_vram_mb,
        "ckpt_path": str(ckpt_path),
        "history": history,
    }
    log_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    del model, optimizer, scheduler, scaler, x_train_pre, x_val_pre
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


@torch.no_grad()
def predict_section_sliding(
    model: nn.Module,
    y_norm: np.ndarray,
    dt: float = 0.004,
    include_spectral: bool = True,
    win_t: int = 256,
    win_x: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on ANY section shape (nt, nx).

    - If (nt, nx) == (win_t, win_x): single direct forward pass.
    - If larger (e.g. Volve nt=451, nx=132 or Marmousi nx=680): either direct full-section forward
      (when nt <= 512 and nx <= 256, preserving full global attention!) or Hann-blended sliding
      windows along x when nx > 256.
    """
    dev = device or next(model.parameters()).device
    Y = np.asarray(y_norm, dtype=np.float32)
    nt, nx = Y.shape
    model.eval()

    def _run_direct(sec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        yt = torch.from_numpy(sec).unsqueeze(0).to(dev)
        x_in = compute_multiband_features_torch(yt, dt=dt, include_spectral=include_spectral)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            out = model(x_in)
        d_hat = out["d_hat"][0].float().cpu().numpy()
        b_hat = out["beta_hat"][0].float().cpu().numpy()
        return d_hat, b_hat

    # For standard sections and Volve curtains (nt<=512, nx<=220), run single global forward pass
    # so global self-attention truly spans the entire section!
    if nt <= 512 and nx <= 220:
        return _run_direct(Y)

    # For very wide sections (e.g., full Marmousi m680), Hann-blended overlap-add along x
    stride_x = max(win_x // 2, 1)
    starts = list(range(0, max(1, nx - win_x + 1), stride_x))
    if starts[-1] + win_x < nx:
        starts.append(max(0, nx - win_x))
    w1d = np.hanning(win_x + 2)[1:-1].astype(np.float64)
    acc_d = np.zeros((nt, nx), dtype=np.float64)
    acc_b = np.zeros((nt, nx), dtype=np.float64)
    acc_w = np.zeros((1, nx), dtype=np.float64)
    for xs in starts:
        xe = min(xs + win_x, nx)
        dh, bh = _run_direct(Y[:, xs:xe])
        ww = w1d[: (xe - xs)][None, :]
        acc_d[:, xs:xe] += dh * ww
        acc_b[:, xs:xe] += bh * ww
        acc_w[:, xs:xe] += ww
    return (acc_d / np.maximum(acc_w, 1e-12)).astype(np.float32), (acc_b / np.maximum(acc_w, 1e-12)).astype(np.float32)
