"""M5.3 Physical-Time Pilot Training & Cross-Model Evaluation Engine."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from m53_config import ensure_baseline_on_syspath
from m53_models import (
    build_m53_model,
    compute_phystime_multiband_features_torch,
    count_parameters,
    state_dict_sha256,
)

ensure_baseline_on_syspath()
from metrics_jointq import evaluate_joint_section, compute_snr_mse
from baselines_jointq import aci_2d_varq_unsupervised
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402
from train_jointq import SeismicJointDataset, compute_joint_loss, set_global_seed  # type: ignore  # noqa: E402


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paced(items,device):
    """Single worker. Sync every batch and leave more time idle than active."""
    import os
    if os.environ.get("M55_FULL_SPEED")=="1":
        yield from items
        return
    for item in items:
        start=time.perf_counter()
        yield item
        if device.type=="cuda":
            torch.cuda.synchronize(device)
            time.sleep(max(.025,1.15*(time.perf_counter()-start)))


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
def benchmark_infer_ms(model: torch.nn.Module, nt: int = 256, nx: int = 128, in_ch: int = 8, device: Optional[torch.device] = None, use_amp: bool = True) -> float:
    dev = device or next(model.parameters()).device
    model.eval()
    x_dummy = torch.randn(1, in_ch, nt, nx, device=dev, dtype=torch.float32)
    amp_on = bool(use_amp) and (dev.type == "cuda")
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            _ = model(x_dummy)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    ts: List[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            _ = model(x_dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def _extract_gate_and_phystime_stats(model: torch.nn.Module) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    wg = getattr(model, "wave_gate", None)
    if wg is not None:
        eff = torch.tanh(wg.detach().float().cpu().view(-1))
        out["wave_gate"] = {
            "tanh_abs_mean": float(eff.abs().mean().item()),
            "tanh_abs_median": float(eff.abs().median().item()),
            "tanh_abs_max": float(eff.abs().max().item()),
            "frac_gt_0_1": float((eff.abs() > 0.1).float().mean().item()),
        }
    bp = getattr(model, "attn_bypass", None)
    if bp is not None and hasattr(bp, "abs_pos_proj"):
        ap_w = bp.abs_pos_proj.weight.detach().float().cpu()
        rb_w = bp.rel_bias_mlp[-1].weight.detach().float().cpu()
        out["phystime_weights"] = {
            "abs_pos_proj_frob": float(ap_w.norm().item()),
            "abs_pos_proj_abs_max": float(ap_w.abs().max().item()),
            "rel_bias_out_frob": float(rb_w.norm().item()),
            "rel_bias_out_abs_max": float(rb_w.abs().max().item()),
        }
    return out


def shared_gradient_cosine(model, out, d, beta, ts, weights):
    """First minibatch diagnostic. Do not accumulate into parameter.grad."""
    params = [p for name, p in model.named_parameters()
              if name.startswith(("stem.", "enc", "down", "bot")) and p.requires_grad]
    vectors = []
    for mode in ("d_only", "q_only"):
        value, _ = compute_joint_loss(out, d, beta, ts, weights, task_mode=mode)
        grads = torch.autograd.grad(value, params, retain_graph=True)
        vectors.append(torch.cat([g.detach().float().flatten() for g in grads]))
    a, b = vectors
    scale = a.norm() * b.norm()
    if not torch.isfinite(scale) or scale <= 0:
        return None
    return float(torch.dot(a, b) / scale)


def train_m53_single_run(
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
    if ckpt_path.exists() or log_json_path.exists():
        if ckpt_path.exists() and log_json_path.exists():
            cached = json.loads(log_json_path.read_text(encoding="utf-8"))
            if (cached.get("arch_name"), cached.get("seed"), cached.get("run_id")) == (arch_name, seed, run_id):
                return cached
        raise FileExistsError("Use a separate checkpoint and log for each diagnostic run")
    for path in (train_npz, val_npz):
        with np.load(path) as data:
            if "t_start_s" in data and np.any(data["t_start_s"] != 0):
                raise ValueError("Training supports zero-origin windows only")
        meta = path.with_name(path.stem + "_meta.json")
        if meta.exists() and any(float(m.get("t_start_s", 0)) != 0 for m in json.loads(meta.read_text(encoding="utf-8"))):
            raise ValueError("Shifted probes are evaluation-only")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_json_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    try:
        set_global_seed(seed)
        device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
        tr_cfg = cfg["training"]
        grid = cfg["grid"]
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = bool(tr_cfg.get("cudnn_benchmark", True))
            torch.cuda.reset_peak_memory_stats(device)

        dt = float(grid["dt"])
        nt, nx = int(grid["nt"]), int(grid["nx"])
        batch_size = int(tr_cfg["batch_size"])
        epochs = int(tr_cfg["epochs"])
        lr = float(tr_cfg["lr"])
        wd = float(tr_cfg["weight_decay"])
        warmup_ep = int(tr_cfg["warmup_epochs"])
        grad_clip = float(tr_cfg["grad_clip"])
        use_amp = bool(tr_cfg["use_amp"]) and (device.type == "cuda")
        inc_spec = bool(tr_cfg["include_spectral"])
        task_mode = str(tr_cfg["task_mode"])
        loss_weights = dict(tr_cfg["loss_weights"])
        in_ch = int(tr_cfg["in_ch"])

        model = build_m53_model(arch_name, in_ch=in_ch, dt=dt).to(device)
        n_params = count_parameters(model)
        init_sha = state_dict_sha256(model)
        shared_init_sha = state_dict_sha256(model, exclude_keys=("wave_gate",))

        exp_n = cfg["models"]["expected_params"].get(arch_name)
        if exp_n is not None and n_params != int(exp_n):
            raise RuntimeError(f"Param mismatch for {arch_name}: {n_params} != {exp_n}")

        ds_train = SeismicJointDataset(train_npz, n_limit=None, augment=True)
        ds_val = SeismicJointDataset(val_npz, n_limit=None, augment=False)

        def _precomp(y_np: np.ndarray) -> np.ndarray:
            features = np.empty((len(y_np), in_ch, *y_np.shape[1:]), dtype=np.float16)
            with torch.no_grad():
                for i0 in paced(range(0, y_np.shape[0], 64), device):
                    yb = torch.from_numpy(y_np[i0 : i0 + 64]).to(device)
                    if arch_name.startswith("M54_"):
                        xf = compute_multiband_features_torch(yb, dt=dt, include_spectral=inc_spec)
                    else:
                        xf = compute_phystime_multiband_features_torch(yb, dt=dt, t_start_s=0.0, include_spectral=inc_spec)
                    features[i0:i0+len(xf)] = xf.half().cpu().numpy()
            return features

        x_tr = _precomp(ds_train.D_obs)
        x_va = _precomp(ds_val.D_obs)

        gen = torch.Generator().manual_seed(int(seed))
        dl_tr = DataLoader(_FastPrecompDS(x_tr, ds_train.D_sta, ds_train.beta_true, ds_train.tstar_true, True), batch_size=min(batch_size, len(ds_train)), shuffle=True, generator=gen)
        dl_va = DataLoader(_FastPrecompDS(x_va, ds_val.D_sta, ds_val.beta_true, ds_val.tstar_true, False), batch_size=batch_size, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        def _lr_l(ep: int) -> float:
            if ep < warmup_ep:
                return float(ep + 1) / float(max(warmup_ep, 1))
            prog = float(ep - warmup_ep) / float(max(epochs - warmup_ep, 1))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_l)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_loss = float("inf")
        best_epoch = 0
        best_val_metrics: Dict[str, float] = {}
        best_extra: Dict[str, Any] = {}
        history: List[Dict[str, Any]] = []

        for ep in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            cur_lr = float(optimizer.param_groups[0]["lr"])
            model.train()
            tr_sum, n_tr = 0.0, 0
            cosine = None
            for x_in, d_b, b_b, ts_b in paced(dl_tr,device):
                x_in, d_b, b_b, ts_b = x_in.to(device, non_blocking=True), d_b.to(device, non_blocking=True), b_b.to(device, non_blocking=True), ts_b.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(x_in)
                    loss, _ = compute_joint_loss(out, d_b, b_b, ts_b, loss_weights=loss_weights, task_mode=task_mode)
                if n_tr == 0 and task_mode == "joint" and tr_cfg.get("diagnose_gradients", False):
                    cosine = shared_gradient_cosine(model, out, d_b, b_b, ts_b, loss_weights)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                tr_sum += float(loss.item())
                n_tr += 1
            scheduler.step()

            model.eval()
            va_sum, n_va = 0.0, 0
            va_snrs, va_brmses = [], []
            with torch.no_grad():
                for x_in, d_b, b_b, ts_b in paced(dl_va,device):
                    x_in, d_b, b_b, ts_b = x_in.to(device, non_blocking=True), d_b.to(device, non_blocking=True), b_b.to(device, non_blocking=True), ts_b.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out = model(x_in)
                        vloss, _ = compute_joint_loss(out, d_b, b_b, ts_b, loss_weights=loss_weights, task_mode=task_mode)
                    va_sum += float(vloss.item())
                    n_va += 1
                    dh, bh = out["d_hat"].float(), out["beta_hat"].float()
                    for k in range(dh.shape[0]):
                        se = float(torch.sum(d_b[k].float() ** 2).item())
                        ee = float(torch.sum((dh[k] - d_b[k].float()) ** 2).item())
                        va_snrs.append(10.0 * math.log10(se / max(ee, 1e-30)))
                        va_brmses.append(math.sqrt(float(torch.mean((bh[k] - b_b[k].float()) ** 2).item())))

            tr_l = tr_sum / max(n_tr, 1)
            va_l = va_sum / max(n_va, 1)
            va_s = float(np.mean(va_snrs))
            va_b = float(np.mean(va_brmses))
            history.append({
                "first_batch_shared_grad_cosine": cosine,
                "epoch": ep, "lr": cur_lr, "train_loss": tr_l, "val_loss": va_l,
                "val_snr_db": va_s, "val_beta_rmse": va_b, "epoch_time_s": float(time.perf_counter() - ep_t0),
            })
            print(run_id, ep, va_l, va_s, va_b, cosine, flush=True)
            if va_l < best_val_loss:
                best_val_loss = va_l
                best_epoch = ep
                best_val_metrics = {"val_loss": va_l, "val_snr_db": va_s, "val_beta_rmse": va_b}
                best_extra = _extract_gate_and_phystime_stats(model)
                torch.save({
                    "run_id": run_id, "arch_name": arch_name, "in_ch": in_ch, "include_spectral": inc_spec,
                    "task_mode": task_mode, "n_train": int(len(ds_train)), "seed": int(seed), "dt": dt,
                    "n_params": n_params, "best_epoch": best_epoch, "best_val_loss": best_val_loss,
                    "init_state_sha256": init_sha, "shared_init_sha256": shared_init_sha,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                }, ckpt_path)

        wall_s = float(time.perf_counter() - t0)
        peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
        infer_ms = None  # No continuous benchmarking during a paced run.
        summary = {
            "run_id": run_id, "arch_name": arch_name, "n_params": n_params, "seed": int(seed),
            "epochs": epochs, "best_epoch": int(best_epoch), "best_val": best_val_metrics,
            "best_extra_stats": best_extra, "wall_time_s": wall_s,
            "mean_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])),
            "peak_vram_mb": peak_vram, "infer_ms_per_section": infer_ms,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "init_state_sha256": init_sha, "shared_init_sha256": shared_init_sha,
            "ckpt_path": str(ckpt_path), "ckpt_sha256": file_sha256(ckpt_path),
            "status": "completed", "history": history,
        }
        log_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        del model, optimizer, scheduler, scaler, x_tr, x_va
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return summary
    except Exception as exc:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fail_p = log_json_path.with_name(f"{log_json_path.stem}.failed_{ts}.json")
        fail_p.write_text(json.dumps({"run_id": run_id, "error": str(exc), "tb": traceback.format_exc()}, indent=2), encoding="utf-8")
        raise


def load_any_checkpoint(ckpt_path: Path, cfg: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any], bool]:
    """Load M5.3, M5.2, or M2 checkpoint cleanly, returning (model, ckpt_dict, is_phystime_model)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = str(ckpt["arch_name"])
    in_ch = int(ckpt["in_ch"])
    dt = float(ckpt["dt"])
    if arch.startswith(("M53_", "M54_")):
        model = build_m53_model(arch, in_ch=in_ch, dt=dt).to(device)
        is_pt = True
    elif arch.startswith("M52_"):
        m52_scripts = str(Path(str(cfg["resolved_m52_root_dir"])) / "scripts")
        if m52_scripts not in sys.path:
            sys.path.append(m52_scripts)
        from m52_models import build_m52_model  # type: ignore
        model = build_m52_model(arch, in_ch=in_ch, dt=dt).to(device)
        is_pt = False
    else:
        model = build_m53_model(arch, in_ch=in_ch, dt=dt).to(device)
        is_pt = False
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, is_pt


@torch.no_grad()
def evaluate_checkpoint_on_split(
    ckpt_path: Path,
    npz_path: Path,
    cfg: Dict[str, Any],
    dt: float = 0.004,
    t_start_s: Optional[float] = None,
    batch_size: int = 16,
    device_str: str = "cuda",
    compare_aci: bool = False,
    relative_input: bool = False,
) -> Dict[str, Any]:
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    model, ckpt, is_pt = load_any_checkpoint(ckpt_path, cfg, device=device)
    inc_spec = bool(ckpt.get("include_spectral", True))

    if not math.isclose(float(ckpt["dt"]), dt, rel_tol=1e-6):
        raise ValueError("Checkpoint dt differs from evaluation dt")
    with np.load(npz_path) as z:
        D_obs, D_sta, beta_true, anom_mask = z["D_obs"], z["D_sta"], z["beta_true"], z["anom_mask"]
        offsets = [float(z["t_start_s"])] if "t_start_s" in z else []
    metas = json.loads(npz_path.with_name(npz_path.stem + "_meta.json").read_text(encoding="utf-8"))

    n, nt, nx = D_obs.shape
    if len(metas) != n or not n:
        raise ValueError("Metadata length mismatch or empty split")
    offsets.extend(float(m["t_start_s"]) for m in metas if "t_start_s" in m)
    if t_start_s is None:
        t_start_s = offsets[0] if offsets else 0.0
    if not math.isfinite(t_start_s) or t_start_s < 0 or any(not math.isclose(t_start_s, x, abs_tol=1e-7) for x in offsets):
        raise ValueError("Inconsistent window start times")
    if relative_input and not is_pt:
        raise ValueError("Relative-input ablation applies to M53 only")
    d_preds = np.empty((n, nt, nx), dtype=np.float32)
    b_preds = np.empty((n, nt, nx), dtype=np.float32)
    amp_on = device.type == "cuda"

    relative_input = relative_input or ckpt["arch_name"].startswith("M54_")
    for i0 in paced(range(0, n, batch_size), device):
        i1 = min(i0 + batch_size, n)
        yb = torch.from_numpy(D_obs[i0:i1]).to(device)
        if is_pt:
            if relative_input:
                x_in = compute_multiband_features_torch(yb, dt=dt, include_spectral=inc_spec)
            else:
                x_in = compute_phystime_multiband_features_torch(yb, dt=dt, t_start_s=t_start_s, include_spectral=inc_spec)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                out = model(x_in, t_start_s=t_start_s)
        else:
            x_in = compute_multiband_features_torch(yb, dt=dt, include_spectral=inc_spec)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                out = model(x_in)
        d_preds[i0:i1] = out["d_hat"].float().cpu().numpy()
        b_preds[i0:i1] = out["beta_hat"].float().cpu().numpy()

    rows: List[Dict[str, Any]] = []
    for i in range(n):
        m = evaluate_joint_section(
            d_pred=d_preds[i], beta_pred=b_preds[i], d_truth=D_sta[i], beta_truth=beta_true[i],
            d_obs=D_obs[i], dt=dt, anom_mask=anom_mask[i].astype(bool), trace_stride_lag=4, t_start_s=t_start_s,
        )
        if compare_aci:
            for label, beta in (("pred", b_preds[i]), ("oracle", beta_true[i])):
                if not np.isfinite(beta).all() or np.any(beta <= 0):
                    raise ValueError("Invalid beta for ACI2D")
                wave, details = aci_2d_varq_unsupervised(
                    D_obs[i], 100.0 / beta, dt=dt, t_offset=t_start_s,
                    f_ref=float(cfg["grid"]["f_ref_hz"]), maxiter=5000,
                )
                m[f"aci_{label}_snr_db"] = compute_snr_mse(wave, D_sta[i])[0]
                m[f"aci_{label}_mu"] = details["mu_1d"]
        reg = str(metas[i].get("test_regime", "all"))
        fam = str(metas[i].get("family", "unknown"))
        rows.append({
            "section_idx": i,
            "mother_model_id": str(metas[i].get("mother_model_id", f"sec_{i:04d}")),
            "test_regime": reg, "family": fam, "stratum": f"{reg}__{fam}",
            "scenario": str(metas[i].get("scenario", "dev_240")),
            "t_start_s": float(t_start_s),
            "arch_name": str(ckpt["arch_name"]), "seed": int(ckpt["seed"]), "run_id": str(ckpt["run_id"]),
            **m,
        })

    def _agg(ms: List[Dict[str, Any]]) -> Dict[str, float]:
        skip = {"section_idx", "seed", "t_start_s"}
        keys = [k for k, v in ms[0].items() if isinstance(v, (int, float)) and k not in skip] if ms else []
        out_a: Dict[str, float] = {"n_sections": float(len(ms))}
        for k in keys:
            vals = np.array([float(r[k]) for r in ms], dtype=np.float64)
            ok = np.isfinite(vals)
            out_a[k] = float(np.mean(vals[ok])) if np.any(ok) else float("nan")
        return out_a

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "run_id": str(ckpt["run_id"]), "arch_name": str(ckpt["arch_name"]), "seed": int(ckpt["seed"]),
        "n_params": int(ckpt["n_params"]), "split_file": str(npz_path), "t_start_s": float(t_start_s),
        "overall": _agg(rows), "per_section": rows, "relative_input": relative_input,
        "compare_aci": compare_aci, "tstar_definition": "absolute_first_Q_extension_v2",
    }
