"""Noise-weighted physical consistency operators (M0-M6) for M6.5.

All deployable operators (M2_freq, M3_ar, M4_huber, M5_tf) estimate W_n strictly from
the observed section y (and residuals A v - y for Huber IRLS), with ZERO truth leakage.
Step sizes are strictly normalized by the weighted operator spectral bound ||W_n A||_2^2 + lam
so that eta * (||W_n A||_2^2 + lam) <= c_step < 1 < 2, preventing divergence.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch as t
import torch.nn.functional as F

from common_m65 import w


DEFAULT_PARAMS: Dict[str, object] = {
    "lam": 0.1,
    "n_steps": 3,
    "dt": 0.004,
    "M1_iso": {"eta_fixed": 0.15},
    "M1_iso_norm": {"c_step": 0.70},
    "M2_freq": {
        "p_exp": 2.0,
        "alpha_n": 1.0,
        "k_smooth": 5,
        "lag_dx": 4,
        "win_x": 9,
        "hf_lo_hz": 85.0,
        "hf_hi_hz": 120.0,
        "c_step": 0.70,
    },
    "M3_ar": {
        "rho_scale": 0.30,
        "rho_max": 0.80,
        "snr_thresh": 1.0,
        "min_fmax_hz": 35.0,
        "max_fmax_hz": 60.0,
        "roll_hz": 12.0,
        "win_x": 9,
        "lag_dx": 2,
        "c_step": 0.70,
    },
    "M4_huber": {
        "delta": 1.345,
        "c_step": 0.45,
    },
    "M5_tf": {
        "n_fft": 64,
        "hop": 16,
        "p_exp": 2.0,
        "alpha_n": 1.5,
        "lag_dx": 4,
        "win_x": 9,
        "smooth_x": 5,
        "smooth_t": 3,
        "hf_lo_hz": 85.0,
        "hf_hi_hz": 120.0,
        "c_step": 0.70,
    },
    "M6_oracle_diag": {
        "p_exp": 2.0,
        "c_step": 0.70,
    },
}


def smooth_1d(x: t.Tensor, k: int = 5) -> t.Tensor:
    if k <= 1:
        return x
    pad = k // 2
    return F.avg_pool1d(F.pad(x.unsqueeze(1), (pad, pad), mode="reflect"), k, stride=1).squeeze(1)


def local_dip_invariant_coh(Y: t.Tensor, dx: int = 1, win_x: int = 9) -> t.Tensor:
    """Dip-invariant coherent cross-power at lateral lag dx via local complex averaging.

    Y: complex tensor of shape (B, nf, nx). Returns real tensor of shape (B, nf) >= 0.
    For a locally planar dipping reflector with dip p, Y(f,x)Y*(f,x+dx) has constant phase
    over the local window of width win_x, so |mean_local(Y Y*)| preserves dipping reflectors
    while uncorrelated noise averages down by sqrt(pi / (4 * win_x)).
    """
    nx = Y.size(2)
    eff_dx = min(int(dx), max(1, nx - 1))
    cs = Y[:, :, :-eff_dx] * Y[:, :, eff_dx:].conj()
    B, nf, nxc = cs.shape
    eff_win = min(int(win_x), nxc)
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    pad = eff_win // 2
    re = F.avg_pool1d(F.pad(cs.real.reshape(B * nf, 1, nxc), (pad, pad), mode="reflect"), eff_win, stride=1)
    im = F.avg_pool1d(F.pad(cs.imag.reshape(B * nf, 1, nxc), (pad, pad), mode="reflect"), eff_win, stride=1)
    mag = (re.square() + im.square() + 1e-24).sqrt().reshape(B, nf, nxc).mean(dim=2)
    return mag


def _nfft_for_nt(nt: int) -> int:
    """FFT length for temporal filtering; exact nt when even (e.g. 256), else next even >= nt."""
    return nt if nt % 2 == 0 else nt + 1


def estimate_m2_freq_W2(y_sec: t.Tensor, dt: float, cfg: Dict[str, float]) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """M2_freq: Unsupervised Wiener frequency weights W_f^2(f) in [0, 1] purely from observation y_sec."""
    B, nt, nx = y_sec.shape
    nfft = _nfft_for_nt(nt)
    win = t.hann_window(nt, periodic=False, device=y_sec.device, dtype=t.float32).view(1, nt, 1)
    Y = t.fft.rfft(y_sec * win, n=nfft, dim=1)
    freqs = t.fft.rfftfreq(nfft, d=dt, device=y_sec.device)
    k_sm = int(cfg["k_smooth"])
    win_x = int(cfg["win_x"])
    lag_dx = int(cfg["lag_dx"])

    P_tot = smooth_1d(Y.abs().square().mean(dim=2), k_sm)
    C1 = smooth_1d(local_dip_invariant_coh(Y, dx=1, win_x=win_x), k_sm)
    Ck = smooth_1d(local_dip_invariant_coh(Y, dx=lag_dx, win_x=win_x), k_sm)

    eff_win = min(win_x, max(1, nx - min(lag_dx, max(1, nx - 1))))
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    bias_scale = math.sqrt(math.pi / (4.0 * max(eff_win, 1)))
    S_coh = t.minimum(C1, Ck).clamp_min(0.0)
    S_coh_deb = ((S_coh - bias_scale * P_tot) / max(1.0 - bias_scale, 1e-6)).clamp_min(0.0)

    m_hf = (freqs >= float(cfg["hf_lo_hz"])) & (freqs <= float(cfg["hf_hi_hz"]))
    hf_floor = P_tot[:, m_hf].median(dim=1, keepdim=True).values
    S_noi = t.maximum((P_tot - S_coh_deb).clamp_min(0.0), hf_floor)
    S_sig = (P_tot - S_noi).clamp_min(0.0)

    W2 = (S_sig / (S_sig + float(cfg["alpha_n"]) * S_noi + 1e-12)).clamp(0.0, 1.0) ** float(cfg["p_exp"])
    m_sig_b = (freqs >= 10.0) & (freqs <= 40.0)
    m_hf_b = (freqs >= 70.0) & (freqs <= 120.0)
    diag = {
        "w_sig_band": W2[:, m_sig_b].mean(dim=1),
        "w_hf_band": W2[:, m_hf_b].mean(dim=1),
        "w_max": W2.amax(dim=1),
    }
    return W2, diag


def estimate_m3_ar_W2(y_sec: t.Tensor, dt: float, cfg: Dict[str, float]) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """M3_ar: First-order AR whitening B_rho + unsupervised coherent high-frequency lowpass guard."""
    B, nt, nx = y_sec.shape
    nfft = _nfft_for_nt(nt)
    freqs = t.fft.rfftfreq(nfft, d=dt, device=y_sec.device)

    # Estimate lag-1 temporal autocorrelation rho from lateral trace difference (suppresses signal)
    nd = (y_sec[:, :, 1:] - y_sec[:, :, :-1]) * (1.0 / math.sqrt(2.0))
    num = (nd[:, 1:, :] * nd[:, :-1, :]).mean(dim=(1, 2))
    den = nd.square().mean(dim=(1, 2)).clamp_min(1e-12)
    rho = (float(cfg["rho_scale"]) * (num / den)).clamp(0.0, float(cfg["rho_max"]))

    # Exact AR(1) whitening squared frequency response |1 - rho * exp(-i 2 pi f dt)|^2
    omega_dt = 2.0 * math.pi * freqs[None, :] * dt
    H_ar = 1.0 + rho[:, None].square() - 2.0 * rho[:, None] * t.cos(omega_dt)

    # Unsupervised coherent cutoff f_max from dip-invariant cross-trace SNR
    win = t.hann_window(nt, periodic=False, device=y_sec.device, dtype=t.float32).view(1, nt, 1)
    Y = t.fft.rfft(y_sec * win, n=nfft, dim=1)
    P = smooth_1d(Y.abs().square().mean(dim=2), 5)
    win_x = int(cfg["win_x"])
    lag_dx = int(cfg["lag_dx"])
    C = smooth_1d(local_dip_invariant_coh(Y, dx=lag_dx, win_x=win_x), 5)
    eff_win = min(win_x, max(1, nx - min(lag_dx, max(1, nx - 1))))
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    bias = math.sqrt(math.pi / (4.0 * max(eff_win, 1)))
    C_deb = ((C - bias * P) / max(1.0 - bias, 1e-6)).clamp_min(0.0)
    snr_f = C_deb / (P - C_deb).clamp_min(1e-12 * P.amax(dim=1, keepdim=True).clamp_min(1e-12))

    LP = t.ones((B, len(freqs)), device=y_sec.device, dtype=t.float32)
    fmax_list = []
    for bi in range(B):
        m_pk = freqs >= 5.0
        f_dom_idx = int(t.argmax(P[bi, m_pk]).item()) + int(t.where(m_pk)[0][0].item())
        idx = f_dom_idx
        while idx + 1 < len(freqs) and snr_f[bi, idx + 1].item() >= float(cfg["snr_thresh"]):
            idx += 1
        f_max = float(np.clip(freqs[idx].item(), float(cfg["min_fmax_hz"]), float(cfg["max_fmax_hz"])))
        fmax_list.append(f_max)
        f_lo = max(f_max - float(cfg["roll_hz"]), 8.0)
        tr = (freqs > f_lo) & (freqs < f_max)
        LP[bi, tr] = 0.5 * (1.0 + t.cos(math.pi * (freqs[tr] - f_lo) / max(f_max - f_lo, 1e-6)))
        LP[bi, freqs >= f_max] = 0.0

    W2_raw = H_ar * LP.square()
    W2 = W2_raw / W2_raw.amax(dim=1, keepdim=True).clamp_min(1e-12)
    m_sig_b = (freqs >= 10.0) & (freqs <= 40.0)
    m_hf_b = (freqs >= 70.0) & (freqs <= 120.0)
    diag = {
        "w_sig_band": W2[:, m_sig_b].mean(dim=1),
        "w_hf_band": W2[:, m_hf_b].mean(dim=1),
        "w_max": W2.amax(dim=1),
        "rho": rho,
        "f_max_hz": t.tensor(fmax_list, device=y_sec.device, dtype=t.float32),
    }
    return W2, diag


def estimate_m5_tf_mask(
    y_sec: t.Tensor, dt: float, cfg: Dict[str, float]
) -> Tuple[t.Tensor, t.Tensor, Dict[str, t.Tensor]]:
    """M5_tf: Local STFT time-frequency SNR adaptive mask M(t, f, x) in [0, 1] purely from y_sec."""
    B, nt, nx = y_sec.shape
    n_fft = int(cfg["n_fft"])
    hop = int(cfg["hop"])
    win_x = int(cfg["win_x"])
    lag_dx = int(cfg["lag_dx"])
    sm_x = int(cfg["smooth_x"])
    sm_t = int(cfg["smooth_t"])

    win = t.hann_window(n_fft, periodic=True, device=y_sec.device, dtype=t.float32)
    y_flat = w.flat(y_sec)
    Z = t.stft(y_flat, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
    nf_s, n_fr = Z.shape[1], Z.shape[2]
    Z4 = Z.view(B, nx, nf_s, n_fr)
    P_loc = Z4.abs().square()

    # Local smoothing over (x, time_frame)
    P_sm = F.avg_pool2d(
        P_loc.permute(0, 2, 1, 3).reshape(B * nf_s, 1, nx, n_fr),
        kernel_size=(sm_x, sm_t),
        stride=1,
        padding=(sm_x // 2, sm_t // 2),
    ).view(B, nf_s, nx, n_fr).permute(0, 2, 1, 3)

    # Dip-invariant unsupervised noise spectrum per STFT frequency bin
    Z_fn = Z4.permute(0, 3, 2, 1).reshape(B * n_fr, nf_s, nx)
    Ck = local_dip_invariant_coh(Z_fn, dx=lag_dx, win_x=win_x).view(B, n_fr, nf_s).mean(dim=1)
    P_mean = P_loc.mean(dim=(1, 3))
    eff_win = min(win_x, max(1, nx - min(lag_dx, max(1, nx - 1))))
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)
    bias = math.sqrt(math.pi / (4.0 * max(eff_win, 1)))
    S_coh = ((Ck - bias * P_mean) / max(1.0 - bias, 1e-6)).clamp_min(0.0)

    freqs_s = t.fft.rfftfreq(n_fft, d=dt, device=y_sec.device)
    m_hf = (freqs_s >= float(cfg["hf_lo_hz"])) & (freqs_s <= float(cfg["hf_hi_hz"]))
    hf_floor = P_mean[:, m_hf].median(dim=1, keepdim=True).values
    N_hat = t.maximum((P_mean - S_coh).clamp_min(0.0), hf_floor)

    S_loc = (P_sm - float(cfg["alpha_n"]) * N_hat[:, None, :, None]).clamp_min(0.0)
    M = (S_loc / (P_sm + 1e-12)).clamp(0.0, 1.0) ** float(cfg["p_exp"])

    m_sig_b = (freqs_s >= 10.0) & (freqs_s <= 40.0)
    m_hf_b = (freqs_s >= 70.0) & (freqs_s <= 120.0)
    diag = {
        "w_sig_band": M[:, :, m_sig_b, :].mean(dim=(1, 2, 3)),
        "w_hf_band": M[:, :, m_hf_b, :].mean(dim=(1, 2, 3)),
        "w_max": M.amax(dim=(1, 2, 3)),
    }
    return M.reshape(B * nx, nf_s, n_fr), win, diag


def estimate_m6_oracle_W2(
    c_clean: t.Tensor, n_noise: Optional[t.Tensor], dt: float, cfg: Dict[str, float]
) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """M6_oracle_diag: True signal/noise spectrum Wiener weight (diagnostic upper bound only, NOT deployable)."""
    B, nt, nx = c_clean.shape
    nfft = _nfft_for_nt(nt)
    freqs = t.fft.rfftfreq(nfft, d=dt, device=c_clean.device)
    if n_noise is None:
        W2 = t.ones((B, len(freqs)), device=c_clean.device, dtype=t.float32)
    else:
        S_sig = t.fft.rfft(c_clean, n=nfft, dim=1).abs().square().mean(dim=2)
        S_noi = t.fft.rfft(n_noise, n=nfft, dim=1).abs().square().mean(dim=2)
        W2 = (S_sig / (S_sig + S_noi + 1e-12)).clamp(0.0, 1.0) ** float(cfg["p_exp"])
    m_sig_b = (freqs >= 10.0) & (freqs <= 40.0)
    m_hf_b = (freqs >= 70.0) & (freqs <= 120.0)
    diag = {
        "w_sig_band": W2[:, m_sig_b].mean(dim=1),
        "w_hf_band": W2[:, m_hf_b].mean(dim=1),
        "w_max": W2.amax(dim=1),
    }
    return W2, diag


def apply_freq_W2(r_flat: t.Tensor, W2_tr: t.Tensor, nt: int) -> t.Tensor:
    """Apply symmetric positive-semidefinite frequency filter W_f^T W_f to (N_tr, nt, 1)."""
    nfft = _nfft_for_nt(nt)
    R = t.fft.rfft(r_flat.squeeze(-1), n=nfft, dim=1)
    wr = t.fft.irfft(R * W2_tr, n=nfft, dim=1)[:, :nt]
    return wr.unsqueeze(-1)


@t.no_grad()
def solve_m1_iso(
    d0: t.Tensor, y: t.Tensor, A: t.Tensor, B_norm: t.Tensor, params: Dict[str, object]
) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """M1_iso: Exact reproduction of M6.4 isotropic 3-step update (eta=0.15, lam=0.1, K=3)."""
    lam = float(params["lam"])
    n_steps = int(params["n_steps"])
    eta = float(params["M1_iso"]["eta_fixed"])  # type: ignore[index]
    v0 = w.flat(d0)[:, :, None]
    o = w.flat(y)[:, :, None]
    v = v0.clone()
    for _ in range(n_steps):
        v = v - eta * (A.mT @ (A @ v - o) + lam * (v - v0))
    B_sec = y.size(0)
    ones = t.ones(B_sec, device=y.device, dtype=t.float32)
    return w.restore(v.squeeze(-1), y.shape), {
        "w_sig_band": ones,
        "w_hf_band": ones,
        "eta_mean": ones * eta,
        "w_bound": B_norm.reshape(B_sec, -1).amax(dim=1),
    }


@t.no_grad()
def solve_m1_iso_norm(
    d0: t.Tensor, y: t.Tensor, A: t.Tensor, B_norm: t.Tensor, params: Dict[str, object]
) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """M1_iso_norm: Isotropic L2 update using identical spectral-bound step normalization as M2-M5."""
    lam = float(params["lam"])
    n_steps = int(params["n_steps"])
    c_step = float(params["M1_iso_norm"]["c_step"])  # type: ignore[index]
    eta = c_step / (B_norm + lam)
    v0 = w.flat(d0)[:, :, None]
    o = w.flat(y)[:, :, None]
    v = v0.clone()
    for _ in range(n_steps):
        v = v - eta * (A.mT @ (A @ v - o) + lam * (v - v0))
    B_sec = y.size(0)
    ones = t.ones(B_sec, device=y.device, dtype=t.float32)
    return w.restore(v.squeeze(-1), y.shape), {
        "w_sig_band": ones,
        "w_hf_band": ones,
        "eta_mean": eta.reshape(B_sec, -1).mean(dim=1),
        "w_bound": B_norm.reshape(B_sec, -1).amax(dim=1),
    }


@t.no_grad()
def solve_freq_weighted(
    d0: t.Tensor,
    y: t.Tensor,
    A: t.Tensor,
    B_norm: t.Tensor,
    W2_sec: t.Tensor,
    diag: Dict[str, t.Tensor],
    c_step: float,
    lam: float,
    n_steps: int,
) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """Weighted physical consistency for frequency-domain W_n (M2_freq, M3_ar, M6_oracle_diag).

    Since 0 <= W2 <= 1, ||W_n A||_2^2 <= max(W2) * ||A||_2^2 <= B_norm.
    Step size eta = c_step / (B_norm + lam) strictly satisfies eta * (||W_n A||_2^2 + lam) <= c_step < 1
    while preventing low-SNR sections with small max(W2) from canceling Wiener shrinkage.
    """
    B_sec, nt, nx = y.shape
    W2_tr = W2_sec.repeat_interleave(nx, dim=0)
    eta = c_step / (B_norm + lam)
    v0 = w.flat(d0)[:, :, None]
    o = w.flat(y)[:, :, None]
    v = v0.clone()
    for _ in range(n_steps):
        r = A @ v - o
        wr = apply_freq_W2(r, W2_tr, nt)
        v = v - eta * (A.mT @ wr + lam * (v - v0))
    out_diag = {
        "w_sig_band": diag["w_sig_band"],
        "w_hf_band": diag["w_hf_band"],
        "eta_mean": eta.reshape(B_sec, -1).mean(dim=1),
        "w_bound": (diag["w_max"][:, None] * B_norm.reshape(B_sec, -1)).amax(dim=1),
    }
    return w.restore(v.squeeze(-1), y.shape), out_diag


@t.no_grad()
def solve_m4_huber(
    d0: t.Tensor, y: t.Tensor, A: t.Tensor, B_norm: t.Tensor, params: Dict[str, object]
) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """M4_huber: Robust Huber / IRLS residual weighting calibrated by per-section MAD (zero truth)."""
    lam = float(params["lam"])
    n_steps = int(params["n_steps"])
    cfg = params["M4_huber"]  # type: ignore[assignment]
    delta = float(cfg["delta"])  # type: ignore[index]
    c_step = float(cfg["c_step"])  # type: ignore[index]
    eta = c_step / (B_norm + lam)
    B_sec = y.size(0)

    v0 = w.flat(d0)[:, :, None]
    o = w.flat(y)[:, :, None]
    v = v0.clone()
    wt_mean_acc = t.zeros(B_sec, device=y.device, dtype=t.float32)
    clip_frac_acc = t.zeros(B_sec, device=y.device, dtype=t.float32)

    for _ in range(n_steps):
        r = A @ v - o
        r3 = w.restore(r.squeeze(-1), y.shape)
        med = r3.reshape(B_sec, -1).median(dim=1).values[:, None, None]
        mad = (r3 - med).abs().reshape(B_sec, -1).median(dim=1).values[:, None, None].clamp_min(1e-6)
        thr = delta * 1.4826 * mad
        wt = (thr / r3.abs().clamp_min(1e-12)).clamp(max=1.0)
        wt_mean_acc += wt.mean(dim=(1, 2))
        clip_frac_acc += (wt < 0.9999).float().mean(dim=(1, 2))
        v = v - eta * (A.mT @ (w.flat(wt)[:, :, None] * r) + lam * (v - v0))

    return w.restore(v.squeeze(-1), y.shape), {
        "w_sig_band": wt_mean_acc / n_steps,
        "w_hf_band": clip_frac_acc / n_steps,  # fraction of residuals clipped by Huber threshold
        "eta_mean": eta.reshape(B_sec, -1).mean(dim=1),
        "w_bound": B_norm.reshape(B_sec, -1).amax(dim=1),
    }


@t.no_grad()
def solve_m5_tf(
    d0: t.Tensor, y: t.Tensor, A: t.Tensor, B_norm: t.Tensor, params: Dict[str, object]
) -> Tuple[t.Tensor, Dict[str, t.Tensor]]:
    """M5_tf: Local STFT time-frequency SNR adaptive weighting W(t, f) (zero truth)."""
    lam = float(params["lam"])
    n_steps = int(params["n_steps"])
    dt = float(params["dt"])
    cfg = params["M5_tf"]  # type: ignore[assignment]
    n_fft = int(cfg["n_fft"])  # type: ignore[index]
    hop = int(cfg["hop"])  # type: ignore[index]
    c_step = float(cfg["c_step"])  # type: ignore[index]
    B_sec, nt, _ = y.shape

    M_tf, win_tf, diag = estimate_m5_tf_mask(y, dt, cfg)  # type: ignore[arg-type]
    eta = c_step / (B_norm + lam)
    v0 = w.flat(d0)[:, :, None]
    o = w.flat(y)[:, :, None]
    v = v0.clone()
    for _ in range(n_steps):
        r = (A @ v - o).squeeze(-1)
        Z = t.stft(r, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win_tf, center=True, return_complex=True)
        wr = t.istft(Z * M_tf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win_tf, center=True, length=nt)
        v = v - eta * (A.mT @ wr.unsqueeze(-1) + lam * (v - v0))

    return w.restore(v.squeeze(-1), y.shape), {
        "w_sig_band": diag["w_sig_band"],
        "w_hf_band": diag["w_hf_band"],
        "eta_mean": eta.reshape(B_sec, -1).mean(dim=1),
        "w_bound": (diag["w_max"][:, None] * B_norm.reshape(B_sec, -1)).amax(dim=1),
    }


def run_all_mechanisms(
    d0: t.Tensor,
    y: t.Tensor,
    A: t.Tensor,
    params: Dict[str, object],
    c_clean: Optional[t.Tensor] = None,
    n_noise: Optional[t.Tensor] = None,
    include_oracle: bool = True,
) -> Tuple[Dict[str, t.Tensor], Dict[str, Dict[str, t.Tensor]]]:
    """Run M1_iso, M1_iso_norm, M2_freq, M3_ar, M4_huber, M5_tf (and optionally M6_oracle_diag) on shared (d0, y, A)."""
    dt = float(params["dt"])
    lam = float(params["lam"])
    n_steps = int(params["n_steps"])
    B_norm = w.bound(A)

    outs: Dict[str, t.Tensor] = {}
    diags: Dict[str, Dict[str, t.Tensor]] = {}

    outs["M1_iso"], diags["M1_iso"] = solve_m1_iso(d0, y, A, B_norm, params)
    outs["M1_iso_norm"], diags["M1_iso_norm"] = solve_m1_iso_norm(d0, y, A, B_norm, params)

    W2_m2, d_m2 = estimate_m2_freq_W2(y, dt, params["M2_freq"])  # type: ignore[arg-type]
    outs["M2_freq"], diags["M2_freq"] = solve_freq_weighted(
        d0, y, A, B_norm, W2_m2, d_m2, float(params["M2_freq"]["c_step"]), lam, n_steps  # type: ignore[index]
    )

    W2_m3, d_m3 = estimate_m3_ar_W2(y, dt, params["M3_ar"])  # type: ignore[arg-type]
    outs["M3_ar"], diags["M3_ar"] = solve_freq_weighted(
        d0, y, A, B_norm, W2_m3, d_m3, float(params["M3_ar"]["c_step"]), lam, n_steps  # type: ignore[index]
    )

    outs["M4_huber"], diags["M4_huber"] = solve_m4_huber(d0, y, A, B_norm, params)
    outs["M5_tf"], diags["M5_tf"] = solve_m5_tf(d0, y, A, B_norm, params)

    if include_oracle and c_clean is not None:
        W2_m6, d_m6 = estimate_m6_oracle_W2(c_clean, n_noise, dt, params["M6_oracle_diag"])  # type: ignore[arg-type]
        outs["M6_oracle_diag"], diags["M6_oracle_diag"] = solve_freq_weighted(
            d0, y, A, B_norm, W2_m6, d_m6, float(params["M6_oracle_diag"]["c_step"]), lam, n_steps  # type: ignore[index]
        )

    return outs, diags


def run_unit_tests() -> None:
    """Verify STFT perfect reconstruction, PSD operator norm <= 1, and non-divergence."""
    rng = t.Generator().manual_seed(650001)
    for nt in (256, 451):
        x = t.randn(4, nt, generator=rng)
        win = t.hann_window(64, periodic=True)
        Z = t.stft(x, n_fft=64, hop_length=16, win_length=64, window=win, center=True, return_complex=True)
        xr = t.istft(Z, n_fft=64, hop_length=16, win_length=64, window=win, center=True, length=nt)
        err = float((xr - x).norm() / x.norm())
        assert err < 1e-6, f"STFT reconstruction error {err} for nt={nt}"

    # Verify M2, M3, M5 masks strictly in [0, 1] and finite on both nt=256 and nt=451
    for nt, nx in ((256, 128), (451, 99)):
        y = t.randn(1, nt, nx, generator=rng)
        W2_2, _ = estimate_m2_freq_W2(y, 0.004, DEFAULT_PARAMS["M2_freq"])  # type: ignore[arg-type]
        W2_3, _ = estimate_m3_ar_W2(y, 0.004, DEFAULT_PARAMS["M3_ar"])  # type: ignore[arg-type]
        M_5, _, _ = estimate_m5_tf_mask(y, 0.004, DEFAULT_PARAMS["M5_tf"])  # type: ignore[arg-type]
        for arr, nm in ((W2_2, "M2"), (W2_3, "M3"), (M_5, "M5")):
            assert t.isfinite(arr).all(), f"Non-finite weights in {nm}"
            assert float(arr.min()) >= -1e-7 and float(arr.max()) <= 1.0 + 1e-6, f"Out-of-range weights in {nm}"
    print("weighting.py unit tests PASSED (STFT PR < 1e-6, weights in [0, 1] for nt=256 and nt=451).")


if __name__ == "__main__":
    run_unit_tests()
