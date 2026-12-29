"""M5.2 Training & Section-Level Evaluation Engine (100% Aligned With Baseline 1ed17fad & M5.1 Recipe)."""

from __future__ import annotations

import hashlib
import json
import math
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from m52_config import ensure_baseline_on_syspath
from m52_models import build_m52_model, canonical_arch_name, count_parameters, state_dict_sha256

ensure_baseline_on_syspath()
from metrics_jointq import evaluate_joint_section  # type: ignore  # noqa: E402
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402
from train_jointq import SeismicJointDataset, compute_joint_loss, set_global_seed  # type: ignore  # noqa: E402


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _FastPrecompDS(Dataset):
    def __init__(self, x_arr: np.ndarray, d_arr: np.ndarray, b_arr: np.ndarray, ts_arr: np.ndarray, augment: bool):
        self.x = x_arr
        self.d = d_arr
        self.b = b_arr
        self.ts = ts_arr
        self.augment = augment

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


@torch.no_grad()
def benchmark_single_section_inference_ms(
    model: torch.nn.Module,
    nt: int = 256,
    nx: int = 128,
    in_ch: int = 8,
    device: Optional[torch.device] = None,
    n_warmup: int = 10,
    n_iters: int = 50,
    use_amp: bool = True,
) -> float:
    dev = device or next(model.parameters()).device
    model.eval()
    x_dummy = torch.randn(1, in_ch, nt, nx, device=dev, dtype=torch.float32)
    amp_on = bool(use_amp) and (dev.type == "cuda")

    for _ in range(n_warmup):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            _ = model(x_dummy)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    times_ms: List[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            _ = model(x_dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms))


def _extract_wave_gate_stats(model: torch.nn.Module) -> Optional[Dict[str, Any]]:
    wg = getattr(model, "wave_gate", None)
    if wg is None:
        return None
    raw = wg.detach().float().cpu().view(-1)
    eff = torch.tanh(raw)
    return {
        "n_channels": int(raw.numel()),
        "raw_abs_mean": float(raw.abs().mean().item()),
        "raw_abs_max": float(raw.abs().max().item()),
        "tanh_mean": float(eff.mean().item()),
        "tanh_abs_mean": float(eff.abs().mean().item()),
        "tanh_abs_median": float(eff.abs().median().item()),
        "tanh_abs_max": float(eff.abs().max().item()),
        "frac_channels_abs_gt_0_1": float((eff.abs() > 0.1).float().mean().item()),
        "frac_channels_abs_gt_0_3": float((eff.abs() > 0.3).float().mean().item()),
        "tanh_per_channel": [round(float(x), 5) for x in eff.tolist()],
    }


def train_m52_single_run(
    run_id: str,
    arch_name: str,
    train_npz: Path,
    val_npz: Path,
    ckpt_path: Path,
    log_json_path: Path,
    cfg: Dict[str, Any],
    seed: int,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    cname = canonical_arch_name(arch_name)
    if ckpt_path.exists() and log_json_path.exists():
        return json.loads(log_json_path.read_text(encoding="utf-8"))

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_json_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    try:
        set_global_seed(seed)
        device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
        tr_cfg = cfg["training"]
        grid_cfg = cfg["grid"]
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = bool(tr_cfg.get("cudnn_benchmark", True))
            torch.cuda.reset_peak_memory_stats(device)

        dt = float(grid_cfg["dt"])
        nt = int(grid_cfg["nt"])
        nx = int(grid_cfg["nx"])
        batch_size = int(tr_cfg["batch_size"])
        epochs = int(tr_cfg["epochs"])
        lr = float(tr_cfg["lr"])
        wd = float(tr_cfg["weight_decay"])
        warmup_ep = int(tr_cfg["warmup_epochs"])
        grad_clip = float(tr_cfg["grad_clip"])
        use_amp = bool(tr_cfg["use_amp"]) and (device.type == "cuda")
        include_spectral = bool(tr_cfg["include_spectral"])
        task_mode = str(tr_cfg["task_mode"])
        loss_weights: Dict[str, float] = dict(tr_cfg["loss_weights"])
        in_ch = int(tr_cfg["in_ch"])

        model = build_m52_model(cname, in_ch=in_ch, dt=dt).to(device)
        n_params = count_parameters(model)
        init_sha = state_dict_sha256(model)
        shared_init_sha = state_dict_sha256(model, exclude_keys=("wave_gate",))

        expected_map = cfg["models"]["expected_params"]
        if cname in expected_map and n_params != int(expected_map[cname]):
            raise RuntimeError(f"Param count mismatch for {cname}: got {n_params}, expected {expected_map[cname]}")

        ds_train = SeismicJointDataset(train_npz, n_limit=None, augment=True)
        ds_val = SeismicJointDataset(val_npz, n_limit=None, augment=False)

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

        gen = torch.Generator().manual_seed(int(seed))
        dl_train = DataLoader(
            _FastPrecompDS(x_train_pre, ds_train.D_sta, ds_train.beta_true, ds_train.tstar_true, augment=True),
            batch_size=min(batch_size, len(ds_train)),
            shuffle=True,
            drop_last=False,
            generator=gen,
        )
        dl_val = DataLoader(
            _FastPrecompDS(x_val_pre, ds_val.D_sta, ds_val.beta_true, ds_val.tstar_true, augment=False),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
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
        best_gate_stats: Optional[Dict[str, Any]] = None
        history: List[Dict[str, Any]] = []

        for ep in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            cur_lr = float(optimizer.param_groups[0]["lr"])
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

            model.eval()
            va_loss_sum = 0.0
            va_snr_list: List[float] = []
            va_brmse_list: List[float] = []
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
            ep_time_s = float(time.perf_counter() - ep_t0)

            h_row: Dict[str, Any] = {
                "epoch": ep,
                "lr": cur_lr,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_snr_db": va_snr,
                "val_beta_rmse": va_brmse,
                "epoch_time_s": ep_time_s,
            }
            cur_gate = _extract_wave_gate_stats(model)
            if cur_gate is not None:
                h_row["wave_gate_tanh_abs_mean"] = cur_gate["tanh_abs_mean"]
                h_row["wave_gate_tanh_abs_max"] = cur_gate["tanh_abs_max"]
            history.append(h_row)

            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_epoch = ep
                best_val_metrics = {
                    "val_loss": va_loss,
                    "val_snr_db": va_snr,
                    "val_beta_rmse": va_brmse,
                }
                best_gate_stats = cur_gate
                torch.save(
                    {
                        "run_id": run_id,
                        "arch_name": cname,
                        "in_ch": in_ch,
                        "include_spectral": include_spectral,
                        "task_mode": task_mode,
                        "n_train": int(len(ds_train)),
                        "seed": int(seed),
                        "dt": dt,
                        "n_params": n_params,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "init_state_sha256": init_sha,
                        "shared_init_sha256": shared_init_sha,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    },
                    ckpt_path,
                )

        wall_s = float(time.perf_counter() - t0)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
        mean_ep_s = float(np.mean([h["epoch_time_s"] for h in history]))
        infer_ms = benchmark_single_section_inference_ms(
            model, nt=nt, nx=nx, in_ch=in_ch, device=device, use_amp=use_amp
        )
        ckpt_sha = file_sha256(ckpt_path)

        summary: Dict[str, Any] = {
            "run_id": run_id,
            "arch_name": cname,
            "n_params": n_params,
            "in_ch": in_ch,
            "include_spectral": include_spectral,
            "task_mode": task_mode,
            "n_train": int(len(ds_train)),
            "seed": int(seed),
            "epochs": epochs,
            "best_epoch": int(best_epoch),
            "best_val": best_val_metrics,
            "best_wave_gate_stats": best_gate_stats,
            "wall_time_s": wall_s,
            "mean_epoch_time_s": mean_ep_s,
            "peak_vram_mb": peak_vram_mb,
            "infer_ms_per_section": infer_ms,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "init_state_sha256": init_sha,
            "shared_init_sha256": shared_init_sha,
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": ckpt_sha,
            "status": "completed",
            "exception": None,
            "history": history,
        }
        log_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        del model, optimizer, scheduler, scaler, x_train_pre, x_val_pre
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return summary

    except Exception as exc:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fail_path = log_json_path.with_name(f"{log_json_path.stem}.failed_{ts}.json")
        fail_payload = {
            "run_id": run_id,
            "arch_name": cname,
            "seed": int(seed),
            "status": "failed",
            "failed_at": datetime.now().isoformat(timespec="seconds"),
            "wall_time_s": float(time.perf_counter() - t0),
            "error_type": type(exc).__name__,
            "error_msg": str(exc),
            "traceback": traceback.format_exc(),
        }
        fail_path.write_text(json.dumps(fail_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        raise


def load_m52_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_m52_model(str(ckpt["arch_name"]), in_ch=int(ckpt["in_ch"]), dt=float(ckpt["dt"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_checkpoint_on_split(
    ckpt_path: Path,
    npz_path: Path,
    dt: float = 0.004,
    batch_size: int = 16,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    model, ckpt = load_m52_checkpoint(ckpt_path, device=device)
    inc_spec = bool(ckpt.get("include_spectral", True))

    z = np.load(npz_path)
    D_obs = z["D_obs"]
    D_sta = z["D_sta"]
    beta_true = z["beta_true"]
    anom_mask = z["anom_mask"]
    meta_path = npz_path.with_name(npz_path.stem + "_meta.json")
    metas: List[Dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))

    n, nt, nx = D_obs.shape
    d_preds = np.empty((n, nt, nx), dtype=np.float32)
    b_preds = np.empty((n, nt, nx), dtype=np.float32)
    amp_on = device.type == "cuda"
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        yb = torch.from_numpy(D_obs[i0:i1]).to(device)
        x_in = compute_multiband_features_torch(yb, dt=dt, include_spectral=inc_spec)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            out = model(x_in)
        d_preds[i0:i1] = out["d_hat"].float().cpu().numpy()
        b_preds[i0:i1] = out["beta_hat"].float().cpu().numpy()

    per_section_rows: List[Dict[str, Any]] = []
    by_regime: Dict[str, List[Dict[str, float]]] = {}
    for i in range(n):
        m = evaluate_joint_section(
            d_pred=d_preds[i],
            beta_pred=b_preds[i],
            d_truth=D_sta[i],
            beta_truth=beta_true[i],
            d_obs=D_obs[i],
            dt=dt,
            anom_mask=anom_mask[i].astype(bool),
            trace_stride_lag=4,
        )
        reg = str(metas[i].get("test_regime", "all"))
        fam = str(metas[i].get("family", "unknown"))
        row: Dict[str, Any] = {
            "section_idx": i,
            "mother_model_id": str(metas[i].get("mother_model_id", f"sec_{i:04d}")),
            "test_regime": reg,
            "family": fam,
            "stratum": f"{reg}__{fam}",
            "q_archetype": str(metas[i].get("q_archetype", "")),
            "noise_regime": str(metas[i].get("noise_regime", "")),
            "snr_db": float(metas[i].get("snr_db", float("nan"))),
            "arch_name": str(ckpt["arch_name"]),
            "seed": int(ckpt["seed"]),
            "run_id": str(ckpt["run_id"]),
            **m,
        }
        per_section_rows.append(row)
        by_regime.setdefault(reg, []).append(m)

    def _agg(ms: List[Dict[str, float]]) -> Dict[str, float]:
        keys = list(ms[0].keys()) if ms else []
        out_a: Dict[str, float] = {"n_sections": float(len(ms))}
        for k in keys:
            vals = np.array([r[k] for r in ms], dtype=np.float64)
            ok = np.isfinite(vals)
            out_a[k] = float(np.mean(vals[ok])) if np.any(ok) else float("nan")
            out_a[f"{k}_std"] = float(np.std(vals[ok])) if np.any(ok) else float("nan")
        return out_a

    all_m = [{k: v for k, v in r.items() if isinstance(v, (int, float)) and k not in ("section_idx", "seed", "snr_db")} for r in per_section_rows]
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "run_id": str(ckpt["run_id"]),
        "arch_name": str(ckpt["arch_name"]),
        "seed": int(ckpt["seed"]),
        "n_params": int(ckpt["n_params"]),
        "split_file": str(npz_path),
        "overall": _agg(all_m),
        "by_regime": {reg: _agg(rs) for reg, rs in by_regime.items()},
        "per_section": per_section_rows,
    }
