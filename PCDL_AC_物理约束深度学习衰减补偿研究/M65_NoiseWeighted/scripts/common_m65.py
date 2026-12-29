"""Shared read-only M6.4 bridge, SHA-256 integrity verification, and zero-omission metrics for M6.5."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch as t

M65_ROOT = Path(__file__).resolve().parents[1]
M64_ROOT = M65_ROOT.parent / "M64_Q"
VOLVE_ROOT = Path(
    r"D:\ChatGPT\研究\地震衰减补偿研究\baselines_volve_20261029\cache\inputs\field_vsp_volve_f11_20261026"
)


def ensure_m64_on_syspath() -> None:
    for p in (M64_ROOT / "scripts", M64_ROOT / "baseline_1ed17fad" / "scripts"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


ensure_m64_on_syspath()

import wang as w  # type: ignore  # noqa: E402
from m53_models import build_m53_model  # type: ignore  # noqa: E402
from physics_jointq import compute_multiband_features_torch as feat  # type: ignore  # noqa: E402

t.set_num_threads(2)

MODEL_MAP = [
    ("B", "M54_QTime_G"),
    ("F52", "M55_F"),
    ("F75", "M56_F75"),
    ("F90", "M56_F90"),
]
SEEDS = [61001, 61002, 61003]


def verify_m64_frozen() -> Dict[str, str]:
    """Verify SHA-256 of all frozen M5.6 checkpoints and M6.4 baseline scripts (read-only)."""
    frozen_path = M64_ROOT / "frozen.json"
    manifest = json.loads(frozen_path.read_text(encoding="utf-8"))
    for rel_path, expected_sha in manifest.items():
        fp = M64_ROOT / rel_path
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected_sha, f"Frozen SHA-256 mismatch for {fp}: {actual} != {expected_sha}"
    return manifest


def load_frozen_models(seed: int, device: str = "cuda") -> Dict[str, t.nn.Module]:
    """Load the 4 frozen M5.6 component models for a given training seed."""
    out: Dict[str, t.nn.Module] = {}
    for tag, key in MODEL_MAP:
        ckpt = t.load(M64_ROOT / f"weights/{key}_{seed}.pt", map_location="cpu", weights_only=True)
        assert ckpt["seed"] == seed and ckpt["arch_name"] == key
        m = build_m53_model(key)
        m.load_state_dict(ckpt["state_dict"])
        out[tag] = m.eval().requires_grad_(False).to(device)
    return out


@t.no_grad()
def predict_E(ms: Dict[str, t.nn.Module], y: t.Tensor, s: int) -> Tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Exact reproduction of M64_Q/scripts/core.py:L16-L24 ensemble E prediction."""
    x = feat(y)
    pair = ["F52", "F75"] if s else ["B", "F90"]
    with t.autocast("cuda"):
        out = {k: ms[k](x, t_start_s=s * 0.004) for k in sorted(set(pair + ["F52"]))}
    d, b, u = [t.stack([out[k][a].float() for k in pair]).mean(0) for a in ("d_hat", "beta_hat", "tstar_hat")]
    return d, 100.0 / b, u[:, :1, :]


def rms(x: t.Tensor) -> t.Tensor:
    return x.square().mean((1, 2)).sqrt()


def phase_err_deg(a: t.Tensor, b: t.Tensor) -> t.Tensor:
    A, B = [t.fft.rfft(v, dim=1) for v in (a, b)]
    num = ((A * B.conj()).angle().abs() * B.abs().square()).sum((1, 2))
    den = B.abs().square().sum((1, 2)).clamp_min(1e-30)
    return num / den * (180.0 / math.pi)


def true_prefix(q_full: t.Tensor, s: int) -> t.Tensor | int:
    if not s:
        return 1
    parts = []
    for p in w.flat(q_full[:, : s + 1]).split(64):
        K = w.kernel(p, 0.004, 125.0, 0.0, 1024, 0)[0][:, -1:, :]
        shift = t.exp(-2j * math.pi * ((s * t.arange(513, device=q_full.device)) % 1024) / 1024.0)
        parts.append(K * shift)
    return t.cat(parts)


def const_prefix(q_init: t.Tensor, s: int) -> t.Tensor | int:
    return w.kernel(w.flat(q_init), 0.004, 125.0, s * 0.004, 1024, 0)[0] if s else 1


def build_wang_matrices(q: t.Tensor, prefix: t.Tensor | int, chunk: int = 64) -> t.Tensor:
    """Build exact (B*nx, nt, nt) Wang forward matrices for batch tensor q of shape (B, nt, nx)."""
    nt = q.size(1)
    As = []
    for j, a in enumerate(w.flat(q).split(chunk)):
        sl = slice(j * chunk, j * chunk + chunk)
        K, N = w.kernel(a, 0.004, 125.0, 0.0, 1024, 0)
        if t.is_tensor(prefix):
            K = K * prefix[sl]
        As.append(t.fft.irfft(K.conj().resolve_conj(), n=N)[..., :nt])
    return t.cat(As, dim=0)


def load_dataset(npz_path: Path) -> List[t.Tensor]:
    f = np.load(npz_path)
    return [t.from_numpy(f[k]).float() for k in ("D_obs", "D_sta", "D_clean_att", "beta_true", "tstar_true")]


def load_batch(
    ds: List[t.Tensor], i: int, s: int, n: int = 2, device: str = "cuda"
) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor | int, t.Tensor]:
    """Exact reproduction of M64_Q/scripts/core.py:L55-L62."""
    sl = slice(s, s + 256)
    y, d, c, b, u = [v[i : i + n].to(device) for v in ds]
    a = rms(y[:, sl])[:, None, None]
    y, d, c = y / a, d / a, c / a
    q = 100.0 / b
    h = true_prefix(q, s)
    other = d.clone()
    other[:, sl] = 0.0
    outside = w.forward_operator(other, q, nfft=1024, chunk=32)[:, sl]
    return y[:, sl], d[:, sl], c[:, sl], b[:, sl], u[:, s : s + 1], h, outside


@t.no_grad()
def batch_corr_lag_metrics(
    pred: t.Tensor, ref: t.Tensor, dt: float = 0.004, max_lag_ms: float = 20.0
) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
    """Vectorized per-section mean zero-lag corr L0, max_r, signed lag_ms, and abs_lag_ms across all traces.

    Matches metrics_jointq.zero_and_max_lag_corr lag convention:
      lag > 0 compares pred[lag:] with ref[:-lag]
      lag < 0 compares pred[:-k] with ref[k:]
    """
    B, nt, nx = pred.shape
    max_lag = max(1, int(round((max_lag_ms / 1000.0) / dt)))

    def _pcc(a: t.Tensor, b: t.Tensor) -> t.Tensor:
        a0 = a - a.mean(dim=1, keepdim=True)
        b0 = b - b.mean(dim=1, keepdim=True)
        den = (a0.square().sum(dim=1) * b0.square().sum(dim=1)).sqrt()
        num = (a0 * b0).sum(dim=1)
        return t.where(den > 1e-20, num / den.clamp_min(1e-20), t.zeros_like(num))

    l0 = _pcc(pred, ref)  # (B, nx)
    best_r = l0.clone()
    best_lag = t.zeros((B, nx), device=pred.device, dtype=t.float32)

    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            continue
        elif lag > 0:
            r = _pcc(pred[:, lag:, :], ref[:, :-lag, :])
        else:
            k = -lag
            r = _pcc(pred[:, :-k, :], ref[:, k:, :])
        better = r > best_r
        best_r = t.where(better, r, best_r)
        best_lag = t.where(better, t.full_like(best_lag, float(lag)), best_lag)

    lag_ms = best_lag * (dt * 1000.0)
    return l0.mean(dim=1), best_r.mean(dim=1), lag_ms.mean(dim=1), lag_ms.abs().mean(dim=1)


@t.no_grad()
def batch_spectral_metrics(
    data: t.Tensor,
    dt: float = 0.004,
    f_sig: Tuple[float, float] = (5.0, 80.0),
    f_oob: Tuple[float, float] = (88.0, 122.0),
) -> Tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Vectorized per-section spectral centroid (Hz), high-band slope (dB/Hz), and OOB power ratio."""
    B, nt, nx = data.shape
    win = t.hann_window(nt, periodic=False, device=data.device, dtype=t.float64).view(1, nt, 1)
    nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 512))))
    spec = t.fft.rfft(data.double() * win, n=nfft, dim=1).abs()  # (B, nf, nx)
    amp = spec.mean(dim=2)  # (B, nf)
    power = spec.square().mean(dim=2)  # (B, nf)
    freqs = t.fft.rfftfreq(nfft, d=dt, device=data.device, dtype=t.float64)

    m_sig = (freqs >= f_sig[0]) & (freqs <= f_sig[1])
    m_oob = (freqs >= f_oob[0]) & (freqs <= min(f_oob[1], float(freqs[-1])))
    centroid = (freqs[m_sig][None, :] * amp[:, m_sig]).sum(dim=1) / amp[:, m_sig].sum(dim=1).clamp_min(1e-30)

    f_mid = 0.5 * (f_sig[0] + f_sig[1])
    m_sl = (freqs >= f_mid) & (freqs <= f_sig[1])
    fx = freqs[m_sl]
    fx0 = fx - fx.mean()
    fx_var = fx0.square().sum().clamp_min(1e-30)
    floor = (1e-12 * amp.amax(dim=1, keepdim=True).clamp_min(1e-12))
    y_db = 20.0 * t.log10(t.maximum(amp[:, m_sl], floor))
    slope = ((y_db - y_db.mean(dim=1, keepdim=True)) * fx0[None, :]).sum(dim=1) / fx_var

    oob_ratio = power[:, m_oob].sum(dim=1) / power[:, m_sig].sum(dim=1).clamp_min(1e-30)
    return centroid.float(), slope.float(), oob_ratio.float()
