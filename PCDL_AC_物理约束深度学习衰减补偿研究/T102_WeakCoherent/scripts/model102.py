"""T10.2 Weak-Coherent Attenuation Compensation Model.

Implements:
1. PrunedInversion: physically prunes the redundant terminal HF residual branch
   (detail/rel channels of self.gates, hfscale, quality, high, ramp*high) proven
   redundant in T10_validation.
2. extract_coherent_features: multi-band (28/38/50 Hz) forward-propagated whitened
   complex analytic matched filter + dual-short-aperture (5 & 11 trace) dip-aligned
   symmetric and fault-one-sided complex coherence + curved-tolerant one-sided
   envelope consensus with deep-zone robust self-calibration (48 channels total:
   21 symmetric + 21 fault-one-sided asymmetric + 6 spectral/depth context).
3. CoherentGate: lightweight purely learnable 2D spatiotemporal gating CNN replacing
   T10.1's hardcoded coherent.py rescue & support/conf/ceiling inference heuristics.
4. T102Network: unified wrapper supporting all three trained ablations
   ('pruned', 'no_asym', 'full') plus inference mode 'no_hardguard'.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "baseline"
for _sub in ("T10_1", "T10", "T9_3", "T9_2", "T9_1", "T9_0", "T6_Parallel/scripts"):
    _p = str(BASE / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import joint as _joint_mod
import deep as _deep_mod
from joint import Noise, precision, wavelet, load10
from model import T90, prepare
from deep import Correction
from lateral import Refiner, context, protection, band
from refine import power, ramp, upstream, DT, SEEDS
from net101 import Adaptive, pooled, restore101

BANDS_HZ: Tuple[Tuple[float, float], ...] = ((28.0, 7.5), (38.0, 9.0), (50.0, 11.0))
SLOPES: Tuple[float, ...] = (-1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6)
APERTURES: Tuple[Tuple[int, int], ...] = ((5, 2), (11, 5))  # (L, half_sym)
EDGE_MARGIN: int = 24
CONSENSUS_W: int = 19  # one-sided curved-tolerant envelope lateral consensus width
COH_IN_CH: int = 48    # 21 symmetric + 21 fault-one-sided asymmetric + 6 spectral/depth context


@lru_cache(64)
def _inverse_cpu(nt: int, q0: float, q1: float):
    with torch.device("cpu"):
        return _deep_mod.inverse(nt, float(q0), float(q1))


@lru_cache(64)
def inverse_on(nt: int, q0: float, q1: float, device_str: str):
    ops = _inverse_cpu(nt, round(float(q0), 6), round(float(q1), 6))
    dev = torch.device(device_str)
    if dev.type == "cpu":
        return ops
    return tuple(t.to(dev) for t in ops)


@lru_cache(32)
def _matched_atoms_on(nt: int, q0: float, q1: float, device_str: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cached forward-propagated, edge-tapered RFFT atoms for 28/38/50 Hz bands."""
    dev = torch.device(device_str)
    a = inverse_on(nt, q0, q1, device_str)[0]
    t = torch.arange(nt, device=dev, dtype=torch.float32)
    ewin = torch.sin((torch.minimum(t, nt - 1 - t) / float(EDGE_MARGIN)).clamp(0.0, 1.0) * (torch.pi / 2.0)).square()
    neff = ewin.square().sum()
    dt_mat = (t[:, None] - t[None, :]) * DT
    atoms_list = []
    for f0, _ in BANDS_HZ:
        u = (torch.pi * f0 * dt_mat).square()
        g = (1.0 - 2.0 * u) * torch.exp(-u)
        ag = (a @ g) * ewin[:, None]
        atoms_list.append(torch.fft.rfft(ag, dim=0))
    return torch.stack(atoms_list, dim=0), neff


def _band_dev(x: torch.Tensor) -> torch.Tensor:
    with torch.device(x.device):
        return band(x)


def _power_dev(x: torch.Tensor, n: int = 21) -> torch.Tensor:
    with torch.device(x.device):
        return power(x, n)


def _psd_dev(y: torch.Tensor) -> torch.Tensor:
    win = torch.hann_window(len(y), periodic=False, device=y.device, dtype=y.dtype)
    return torch.fft.rfft(y * win[:, None], dim=0).abs().square().mean(1) / win.square().sum()


class PrunedInversion(nn.Module):
    """Physically pruned T10 Inversion backbone.

    Removed redundant terminal HF residual branch relative to baseline/T10/joint.py:
    - self.gates[-1] reduced from Conv1d(24, 4, 5) to Conv1d(24, 2, 5)
      (physically deletes `detail` and `rel` channels; saves 242 parameters).
    - Removes `hfscale`, `quality`, `high`, and `ramp(len(y)) * high` completely.
    """

    def __init__(self, init_seed: Optional[int] = None):
        super().__init__()
        if init_seed is None:
            self.encoder = T90("physics")
            self.dual = Correction()
            self.edge = Refiner("full")
            self.dip = Refiner("open")
        else:
            self.encoder, self.dual, self.edge, self.dip = upstream(init_seed)
        self.noise = Noise()
        self.gates = nn.Sequential(
            nn.Conv1d(14, 24, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=4, dilation=2),
            nn.SiLU(),
            nn.Conv1d(24, 2, 5, padding=2),
        )
        nn.init.normal_(self.gates[-1].weight, std=0.002)
        nn.init.zeros_(self.gates[-1].bias)
        self.steps = nn.Parameter(torch.tensor([-2.7, -2.7]))

    def forward(
        self,
        y: torch.Tensor,
        q: Tuple[float, float],
        ablate: str = "",
        global_stats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        dev_str = str(y.device)
        a, w, profile, fine = inverse_on(len(y), q[0], q[1], dev_str)
        with torch.device(y.device):
            sigma, rho = self.noise(y) if global_stats is None else global_stats[:2]
            if ablate == "white":
                rho = rho * 0
            pair, p = prepare(y, (a, w, profile))
            if global_stats is not None:
                p = torch.cat([p[:3], global_stats[2].expand_as(y)[None], p[4:]])
            weight = 1.0 / (1.0 + 12.0 * sigma.square())

            def dc(x: torch.Tensor, idx: int) -> torch.Tensor:
                r = a @ x - y
                grad = a.T @ precision(r, rho)
                return x - self.steps[idx].sigmoid() * weight * grad / (1.0 + rho).square()

            b = dc(self.encoder(pair, p), 0)
            feat = torch.stack([b, pair[1], fine @ (y - a @ b), y, p[2], p[3], p[5]])
            z = self.dual(feat)
            r = y - a @ z
            c = context(z, feat, fine @ r)
            e = self.edge(c["full"])
            d = self.dip(c["open"])
            g0 = protection(c)
            prior = torch.lerp(d, e, g0)
            raw = precision(y - a @ prior, rho) / (1.0 + rho).square()
            bp = fine @ raw
            local = power(prior).add(0.04).sqrt()
            hf = band(prior)
            matched = wavelet(a.T @ raw)
            reliability = power(band(y)) / (power(band(y)) + 0.17 * sigma.square() + 1e-6)
            inputs = torch.stack(
                [
                    prior / local,
                    hf / local,
                    bp / local,
                    band(bp) / local,
                    matched / local,
                    (e - d) / local,
                    g0,
                    c["full"][8],
                    c["full"][9],
                    p[2],
                    local.log1p(),
                    reliability,
                    sigma.expand_as(y) * 5.0,
                    rho.expand_as(y),
                ]
            )
            delta, gate = self.gates(inputs.permute(2, 0, 1)).permute(1, 2, 0)
            mixing = (g0 + 0.35 * gate.tanh()).clamp(0.0, 1.0)
            low = torch.lerp(d, e, mixing) + 0.3 * local * delta.tanh()
            pred = dc(low, 1)
        return pred, (sigma, rho, prior)


def _deep_robust_z(x: torch.Tensor, deep_start: int, deep_end: int, eps_mad: float = 0.05) -> torch.Tensor:
    """Self-calibrated z-score anchored to deep-zone robust median & MAD (avoids shallow-reflection bias)."""
    sub = x[:, deep_start:deep_end, :].flatten(1)  # [C, N]
    med_1d = sub.median(dim=1).values[:, None]     # [C, 1]
    mad_1d = (sub - med_1d).abs().median(dim=1).values[:, None] * 1.4826  # [C, 1]
    return (x - med_1d[:, :, None]) / (mad_1d[:, :, None] + eps_mad)


def extract_coherent_features(
    y: torch.Tensor,
    q: Tuple[float, float],
    p_global: torch.Tensor,
    pn: torch.Tensor,
    u_stft: torch.Tensor,
    noise_stft: torch.Tensor,
    f_stft: torch.Tensor,
) -> torch.Tensor:
    """Compute 48-channel multi-band dual-short-aperture fault-one-sided complex coherence features.

    Channel layout [48, nt, nx]:
      [0:21]  Symmetric complex coherence features (3 bands: 28, 38, 50 Hz):
              - A_sym5 (0:3), C_sym5 (3:6), A_sym11 (6:9), C_sym11 (9:12)
              - Curved-tolerant symmetric 19-trace envelope consensus E_sym11 (12:15),
                deep-calibrated z-score zE_sym11 (15:18), and coherence consensus CE_sym11 (18:21)
      [21:42] Fault-one-sided (max(left, right)) complex coherence features (strictly masked in no_asym):
              - A_asym5 (21:24), C_asym5 (24:27), A_asym11 (27:30), C_asym11 (30:33)
              - Curved-tolerant one-sided 19-trace envelope consensus E_asym11 (33:36),
                deep-calibrated z-score zE_asym11 (36:39), and one-sided coherence consensus CE_asym11 (39:42)
      [42:48] Spectral-floor & time-depth context (6 channels, strictly from observed y and pn):
              log_r_global_43_62, log_r_frame_30_54, log_r_frame_43_62,
              local_hf_snr, adj_coh_30_54, depth.
    """
    nt, nx = y.shape
    dev = y.device
    dev_str = str(dev)
    dtype = y.dtype
    f = torch.fft.rfftfreq(nt, DT, device=dev, dtype=dtype)
    t = torch.arange(nt, device=dev, dtype=dtype)
    ewin = torch.sin((torch.minimum(t, nt - 1 - t) / float(EDGE_MARGIN)).clamp(0.0, 1.0) * (torch.pi / 2.0)).square()

    B, neff = _matched_atoms_on(nt, q[0], q[1], dev_str)  # [3, nf, nt]
    yy = torch.fft.rfft(y * ewin[:, None], dim=0)
    sl = slice(1, len(f) - 1)
    f_in = f[sl]
    pn_in = pn[sl]
    yy_in = yy[sl]

    # Step 1: Multi-band (28/38/50 Hz) forward-propagated whitened analytic matched responses H [3, nt, nx]
    hs = []
    for bi, (f0, sig) in enumerate(BANDS_HZ):
        taper = torch.exp(-0.5 * ((f_in - f0) / sig).square()) * torch.sigmoid((f_in - 20.0) / 2.0)
        w = taper / (pn_in + 1e-7)
        Bb = B[bi, sl]
        Z = (Bb * w[:, None]).conj().T @ yy_in
        V = neff * (Bb.abs().square() * (w.square() * pn_in)[:, None]).sum(0)
        H = Z / V.clamp_min(1e-10).sqrt()[:, None]
        hs.append(H)
    H = torch.stack(hs, dim=0)
    H[:, :EDGE_MARGIN] = 0.0
    H[:, -EDGE_MARGIN:] = 0.0

    # Step 2: Dual-short-aperture (5 & 11 traces) dip-aligned symmetric & fault-one-sided complex stacking
    max_rad = 10
    max_shift = int(np.ceil(max_rad * max(abs(s) for s in SLOPES))) + 2
    pad_re = F.pad(H.real, (max_rad, max_rad, max_shift, max_shift))
    pad_im = F.pad(H.imag, (max_rad, max_rad, max_shift, max_shift))
    valid = F.pad(torch.ones((1, 1, nx), device=dev, dtype=dtype), (max_rad, max_rad))

    sym_stacks = []
    asym_stacks = []
    for slope in SLOPES:
        sh_re = {}
        sh_im = {}
        sh_abs = {}
        val_m = {}
        for m in range(-max_rad, max_rad + 1):
            sh = max_shift + m * slope
            i0 = int(np.floor(sh))
            frac = sh - i0
            x0 = max_rad + m
            r0 = pad_re[:, i0 : i0 + nt, x0 : x0 + nx]
            r1 = pad_re[:, i0 + 1 : i0 + 1 + nt, x0 : x0 + nx]
            im0 = pad_im[:, i0 : i0 + nt, x0 : x0 + nx]
            im1 = pad_im[:, i0 + 1 : i0 + 1 + nt, x0 : x0 + nx]
            rr = r0 + frac * (r1 - r0)
            ii = im0 + frac * (im1 - im0)
            sh_re[m] = rr
            sh_im[m] = ii
            sh_abs[m] = torch.sqrt(rr.square() + ii.square() + 1e-12)
            val_m[m] = valid[:, :, x0 : x0 + nx]

        s_feats = []
        a_feats = []
        for L, half in APERTURES:
            sr = sum(sh_re[m] for m in range(-half, half + 1))
            si = sum(sh_im[m] for m in range(-half, half + 1))
            sa = sum(sh_abs[m] for m in range(-half, half + 1))
            sc = sum(val_m[m] for m in range(-half, half + 1)).clamp_min(1.0)
            s_mag = torch.sqrt(sr.square() + si.square() + 1e-12)
            s_feats.extend([s_mag / sc.sqrt(), s_mag / (sa + 1e-5)])

            lr = sum(sh_re[m] for m in range(-(L - 1), 1))
            li = sum(sh_im[m] for m in range(-(L - 1), 1))
            la = sum(sh_abs[m] for m in range(-(L - 1), 1))
            lc = sum(val_m[m] for m in range(-(L - 1), 1)).clamp_min(1.0)
            l_mag = torch.sqrt(lr.square() + li.square() + 1e-12)

            rr_s = sum(sh_re[m] for m in range(0, L))
            ri_s = sum(sh_im[m] for m in range(0, L))
            ra_s = sum(sh_abs[m] for m in range(0, L))
            rc = sum(val_m[m] for m in range(0, L)).clamp_min(1.0)
            r_mag = torch.sqrt(rr_s.square() + ri_s.square() + 1e-12)

            a_feats.extend(
                [
                    torch.maximum(l_mag / lc.sqrt(), r_mag / rc.sqrt()),
                    torch.maximum(l_mag / (la + 1e-5), r_mag / (ra_s + 1e-5)),
                ]
            )

        sym_stacks.append(torch.cat(s_feats, dim=0))
        asym_stacks.append(torch.cat(a_feats, dim=0))

    sym_peak = torch.stack(sym_stacks, dim=0).amax(0)    # [12, nt, nx]
    asym_peak = torch.stack(asym_stacks, dim=0).amax(0)  # [12, nt, nx]

    # Step 3: Stage-2 curved-tolerant lateral envelope consensus (symmetric vs fault-one-sided)
    # Pool positive short-aperture envelopes vertically over +-10 ms (kernel 11) so curved/bending
    # reflectors accumulate without phase cancellation, then laterally over W traces (symmetric vs one-sided).
    w_lat = min(CONSENSUS_W, max(5, nx // 2))
    if w_lat % 2 == 0:
        w_lat += 1
    deep_lo = nt // 2
    deep_hi = nt - EDGE_MARGIN - 5

    # Symmetric consensus on A_sym11 (6:9) and C_sym11 (9:12)
    vs_a = F.max_pool2d(sym_peak[6:9][None], (11, 1), 1, (5, 0))
    e_sym = F.avg_pool2d(vs_a, (1, w_lat), 1, (0, w_lat // 2), count_include_pad=False)[0]
    ze_sym = _deep_robust_z(e_sym, deep_lo, deep_hi, eps_mad=0.05)

    vs_c = F.max_pool2d(sym_peak[9:12][None], (11, 1), 1, (5, 0))
    ce_sym = F.avg_pool2d(vs_c, (1, w_lat), 1, (0, w_lat // 2), count_include_pad=False)[0]

    # Fault-one-sided consensus on A_asym11 (6:9) and C_asym11 (9:12) — never averages across a fault step!
    va_a = F.max_pool2d(asym_peak[6:9][None], (11, 1), 1, (5, 0))
    ea_l = F.avg_pool2d(F.pad(va_a, (w_lat - 1, 0, 0, 0), mode="replicate"), (1, w_lat), 1)[0]
    ea_r = F.avg_pool2d(F.pad(va_a, (0, w_lat - 1, 0, 0), mode="replicate"), (1, w_lat), 1)[0]
    e_asym = torch.maximum(ea_l, ea_r)
    ze_asym = _deep_robust_z(e_asym, deep_lo, deep_hi, eps_mad=0.05)

    va_c = F.max_pool2d(asym_peak[9:12][None], (11, 1), 1, (5, 0))
    ca_l = F.avg_pool2d(F.pad(va_c, (w_lat - 1, 0, 0, 0), mode="replicate"), (1, w_lat), 1)[0]
    ca_r = F.avg_pool2d(F.pad(va_c, (0, w_lat - 1, 0, 0), mode="replicate"), (1, w_lat), 1)[0]
    ce_asym = torch.maximum(ca_l, ca_r)

    sym_block = torch.cat(
        [
            sym_peak[0:3] - 1.5,
            (sym_peak[3:6] - 0.55) * 4.0,
            sym_peak[6:9] - 1.6,
            (sym_peak[9:12] - 0.42) * 4.0,
            e_sym - 1.9,
            ze_sym,
            (ce_sym - 0.55) * 4.0,
        ],
        dim=0,
    )  # [21, nt, nx]

    asym_block = torch.cat(
        [
            asym_peak[0:3] - 1.7,
            (asym_peak[3:6] - 0.62) * 4.0,
            asym_peak[6:9] - 1.8,
            (asym_peak[9:12] - 0.48) * 4.0,
            e_asym - 2.1,
            ze_asym,
            (ce_asym - 0.62) * 4.0,
        ],
        dim=0,
    )  # [21, nt, nx]

    # Step 4: Strictly unsupervised, depth-invariant spectral-floor & coherence context (6 channels)
    # Note: deliberately excludes raw depth `t/T` so CoherentGate cannot shortcut on depth!
    sub_glob = (f >= 43.0) & (f <= 62.0)
    r_glob = (p_global[sub_glob].mean() / (pn[sub_glob].mean() + 1e-10)).clamp(1e-3, 1e4).log()
    ch_glob = r_glob.expand(1, nt, nx)

    def _sm1d(v: torch.Tensor) -> torch.Tensor:
        return F.avg_pool1d(v[None, None], 5, 1, 2, count_include_pad=False)[0, 0]

    def _to_nt(v_frame: torch.Tensor) -> torch.Tensor:
        return F.interpolate(v_frame[None, None], size=nt, mode="linear", align_corners=True)[0, 0]

    k30 = (f_stft >= 30.0) & (f_stft <= 54.0)
    k43 = (f_stft >= 43.0) & (f_stft <= 62.0)
    k_hf = (f_stft >= 30.0) & (f_stft <= 65.0)

    spec30 = u_stft[:, k30]
    e30 = _sm1d(spec30.abs().square().mean((0, 1)))
    r30 = (e30 / (noise_stft[:, k30].mean() + 1e-10)).clamp(1e-3, 1e4).log()
    ch_r30 = _to_nt(r30)[None, :, None].expand(1, nt, nx)

    spec43 = u_stft[:, k43]
    e43 = _sm1d(spec43.abs().square().mean((0, 1)))
    r43 = (e43 / (noise_stft[:, k43].mean() + 1e-10)).clamp(1e-3, 1e4).log()
    ch_r43 = _to_nt(r43)[None, :, None].expand(1, nt, nx)

    cross30 = _sm1d((spec30[1:] * spec30[:-1].conj()).real.mean((0, 1)))
    adj_coh30 = (cross30 / (e30 + 1e-7)).clamp(-1.0, 1.0)
    ch_adj30 = _to_nt(adj_coh30)[None, :, None].expand(1, nt, nx) * 4.0

    cross43 = _sm1d((spec43[1:] * spec43[:-1].conj()).real.mean((0, 1)))
    adj_coh43 = (cross43 / (e43 + 1e-7)).clamp(-1.0, 1.0)
    ch_adj43 = _to_nt(adj_coh43)[None, :, None].expand(1, nt, nx) * 4.0

    ey_hf = pooled(u_stft[:, k_hf].abs().square()).mean(1)
    loc_snr = (ey_hf / (noise_stft[:, k_hf].mean() + 1e-10)).clamp(1e-3, 1e4).log()
    ch_loc = F.interpolate(loc_snr.T[None, None], size=(nt, nx), mode="bilinear", align_corners=True)[0]

    ctx = torch.cat([ch_glob, ch_r30, ch_r43, ch_loc, ch_adj30, ch_adj43], dim=0)  # [6, nt, nx]
    feats = torch.cat([sym_block, asym_block, ctx], dim=0)  # [48, nt, nx]
    return feats.clamp(-6.0, 12.0)


class _DSResBlock(nn.Module):
    """Lightweight depthwise-separable 2D residual block for spatiotemporal consensus."""

    def __init__(self, ch: int, kernel: Tuple[int, int], dilation: Tuple[int, int] = (1, 1)):
        super().__init__()
        pad = ((kernel[0] - 1) * dilation[0] // 2, (kernel[1] - 1) * dilation[1] // 2)
        self.dw = nn.Conv2d(ch, ch, kernel, padding=pad, dilation=dilation, groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.silu(self.pw(F.silu(self.dw(x))))


class CoherentGate(nn.Module):
    """Purely learnable depth-invariant spatiotemporal weak-coherent gate.

    Outputs per-pixel high-frequency gate logits [nt, nx] directly controlling
    a reflect-padded complementary 21-32 Hz spectral split (2 ms temporal
    resolution, zero circular-FFT wrap-around, zero hardcoded thresholds).
    """

    def __init__(self, in_ch: int = COH_IN_CH, hidden: int = 24, asym: bool = True):
        super().__init__()
        self.asym = bool(asym)
        self.in_proj = nn.Sequential(nn.Conv2d(in_ch, hidden, 1), nn.SiLU())
        self.b1 = _DSResBlock(hidden, (7, 3), dilation=(1, 1))
        self.b2 = _DSResBlock(hidden, (5, 5), dilation=(2, 2))
        self.b3 = _DSResBlock(hidden, (5, 5), dilation=(1, 3))
        self.head = nn.Sequential(
            nn.Conv2d(hidden, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )
        nn.init.normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if not self.asym:
            feats = torch.cat([feats[:21], torch.zeros_like(feats[21:42]), feats[42:]], dim=0)
        x = self.in_proj(feats[None])
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        return self.head(x)[0, 0]


class T102Network(nn.Module):
    """T10.2 network supporting 'pruned', 'no_asym', and 'full' variants."""

    def __init__(self, variant: str = "full"):
        super().__init__()
        if variant not in ("pruned", "no_asym", "full"):
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        self.core = PrunedInversion()
        self.mask = nn.Sequential(
            nn.Linear(10, 24),
            nn.SiLU(),
            nn.Linear(24, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.constant_(self.mask[-1].bias, 1.6)
        if variant in ("no_asym", "full"):
            self.coherent_gate = CoherentGate(in_ch=COH_IN_CH, hidden=24, asym=(variant == "full"))

    def statistics(self, y: torch.Tensor):
        dev = y.device
        dtype = y.dtype
        with torch.device(dev):
            sigma, rho = self.core.noise(y)
        p = _psd_dev(y)
        f = torch.fft.rfftfreq(len(y), DT, device=dev, dtype=dtype)

        def avg(a_hz: float, b_hz: float) -> torch.Tensor:
            return p[(f >= a_hz) & (f < b_hz)].mean()

        mid = avg(88.0, 109.0)
        top = avg(156.0, 220.0)
        sampled = bool(top < mid * 0.025 and mid > 1e-5)
        scale = 5.0 * torch.diff(y, n=4, dim=0).abs().median() / (0.67449 * 70.0 ** 0.5)
        if sampled:
            sigma = (mid * 0.5).sqrt().clamp(0.005, 0.8)
            rho = sigma.new_tensor(0.30)
            scale = sigma * 5.0
        rs = torch.arange(0, 96, device=dev, dtype=dtype)[:, None] * 0.01
        shape = 1.0 / (1.0 + rs.square() - 2.0 * rs * torch.cos(2.0 * torch.pi * DT * f))
        shape = shape / shape[:, (f >= 88.0) & (f < 109.0)].mean(1, keepdim=True)
        j = (shape[:, (f >= 156.0) & (f < 220.0)].mean(1) - top / (mid + 1e-12)).abs().argmin()
        pn = mid * (torch.ones_like(f) if sampled else shape[j])
        return (sigma, rho, scale), p, pn

    def _run_core(self, y: torch.Tensor, q: Tuple[float, float], stats) -> torch.Tensor:
        blocks = []
        for i in range(0, y.size(1), 96):
            lo = max(0, i - 16)
            z, _ = self.core(y[:, lo : i + 112], q, "", stats)
            blocks.append(z[:, i - lo : i - lo + 96])
        return torch.cat(blocks, dim=1)

    @torch.no_grad()
    def precompute_frozen_inputs(self, y: torch.Tensor, q: Tuple[float, float]) -> Dict[str, torch.Tensor]:
        """Precompute frozen-core outputs & coherence features once per training sample."""
        dev = y.device
        dtype = y.dtype
        stats, p, pn = self.statistics(y)
        a = inverse_on(len(y), q[0], q[1], str(dev))[0]
        z_core = self._run_core(y, q, stats)
        n = 128
        win = torch.hann_window(n, device=dev, dtype=dtype)
        f = torch.fft.rfftfreq(n, DT, device=dev, dtype=dtype)
        index = torch.round(f * DT * len(y)).long().clamp_max(len(p) - 1)
        u = torch.stft(y.T.contiguous(), n, 16, window=win, return_complex=True)
        noise = pn[index][None, :, None] * win.square().sum() + 1e-7
        coh_feats = extract_coherent_features(y, q, p, pn, u, noise, f)
        return dict(stats=stats, p=p, pn=pn, z_core=z_core, coh_feats=coh_feats)

    def _stft_stage(self, y: torch.Tensor, z: torch.Tensor, a: torch.Tensor, p: torch.Tensor, pn: torch.Tensor):
        dev = y.device
        dtype = y.dtype
        n = 128
        win = torch.hann_window(n, device=dev, dtype=dtype)
        f = torch.fft.rfftfreq(n, DT, device=dev, dtype=dtype)
        index = torch.round(f * DT * len(y)).long().clamp_max(len(p) - 1)

        def st(x: torch.Tensor) -> torch.Tensor:
            return torch.stft(x.T.contiguous(), n, 16, window=win, return_complex=True)

        u, v, b = st(y), st(z), st(a @ z)
        noise = pn[index][None, :, None] * win.square().sum() + 1e-7
        ey = pooled(u.abs().square()) + 1e-7
        ez = pooled(v.abs().square()) + 1e-7
        eb = pooled(b.abs().square()) + 1e-7
        dot = pooled((u * b.conj()).real) / (ey * eb).sqrt()
        phase = pooled(torch.cat([(u[1:] * u[:-1].conj()).real, torch.zeros_like(u[-1:].real)], 0)) / ey

        def lg(x: torch.Tensor) -> torch.Tensor:
            return torch.log(x.clamp(1e-5, 1e5)) * 0.25

        depth = torch.linspace(0.0, 1.0, u.size(2), device=dev, dtype=dtype)[None, None, :]
        freq = f[None, :, None]
        gy = F.avg_pool1d(p[None, None], 9, 1, 4, count_include_pad=False).flatten()[index][None, :, None]
        feats = [
            lg(ey / noise),
            lg(ez / ey),
            lg(eb / noise),
            lg(gy * win.square().sum() / noise),
            dot,
            phase.clamp(-1.0, 1.0),
            freq / 60.0,
            depth,
            lg(ez / 48.0),
            lg(noise / 48.0),
        ]
        gain = 1.2 * torch.sigmoid(self.mask(torch.stack([x.expand_as(ey) for x in feats], -1)).squeeze(-1))
        high = ((freq - 24.0) / 15.0).clamp(0.0, 1.0)
        return n, win, f, freq, u, v, noise, ey, ez, gain, high

    def forward(
        self,
        y: torch.Tensor,
        q: Tuple[float, float],
        mode: str = "",
        cached: Optional[Dict[str, torch.Tensor]] = None,
    ):
        dev = y.device
        dtype = y.dtype
        a = inverse_on(len(y), q[0], q[1], str(dev))[0]
        if cached is not None:
            stats, p, pn, z = cached["stats"], cached["p"], cached["pn"], cached["z_core"]
        else:
            stats, p, pn = self.statistics(y)
            z = self._run_core(y, q, stats)

        n, win, f, freq, u, v, noise, ey, ez, gain, high = self._stft_stage(y, z, a, p, pn)
        ff = torch.fft.rfftfreq(len(y), DT, device=dev, dtype=dtype)
        sub = (ff >= 43.0) & (ff <= 62.0)
        support = ((p[sub].mean() / (pn[sub].mean() + 1e-10) - 1.08) / 0.95).clamp(0.0, 1.0)

        # Variant 'pruned': preserves T10.1 gating + rescue structure verbatim (isolates pruning + data).
        if self.variant == "pruned":
            g = 1.0 + high * (gain - 1.0)
            unrestricted = g
            recovered = None
            if mode not in ("raw", "no_guard"):
                if mode == "global" or self.training:
                    gain_reg = gain * (1.0 - (1.0 - support) * ((freq - 30.0) / 10.0).clamp(0.0, 1.0))
                    g = 1.0 + high * (gain_reg - 1.0)
                elif support < 1.0:
                    k = (f >= 30.0) & (f <= 54.0)
                    spec = u[:, k]

                    def sm(arr: torch.Tensor) -> torch.Tensor:
                        return F.avg_pool1d(arr[None, None], 5, 1, 2, count_include_pad=False)[0, 0]

                    energy = sm(spec.abs().square().mean((0, 1)))
                    base = noise[:, k].mean()
                    cross = sm((spec[1:] * spec[:-1].conj()).real.mean((0, 1)))
                    coh = cross / (energy + 1e-7)
                    margin = max(0.055, 2.5 / (6.0 * y.shape[1]) ** 0.5)
                    conf = torch.maximum((energy / base - 1.22) / 0.55, (coh - margin) / 0.13).clamp(0.0, 1.0)
                    upper = (f >= 43.0) & (f <= 62.0)
                    ratio = sm(u[:, upper].abs().square().mean((0, 1))) / noise[:, upper].mean()
                    ceiling = torch.maximum(support, ((ratio - 1.25) / 1.25).clamp(0.0, 1.0))
                    g = g * (1.0 - high * (1.0 - ceiling[None, None, :]))
                    stop = ((freq - 21.0) / 11.0).clamp(0.0, 1.0)
                    g = g * (1.0 - stop * (1.0 - conf[None, None, :]))
                    if mode != "no_rescue":
                        if cached is not None and "rescue_mask" in cached:
                            rmask = cached["rescue_mask"]
                        else:
                            from coherent import rescue as _t101_rescue

                            with torch.device("cpu"):
                                rmask = _t101_rescue(y.detach().cpu(), a.detach().cpu(), pn.detach().cpu()).to(dev)
                            if cached is not None:
                                cached["rescue_mask"] = rmask
                        valid = F.interpolate((1.0 - conf)[None, None], size=len(y), mode="linear", align_corners=True).view(-1, 1)
                        quiet = 1.0 - F.avg_pool1d(rmask.mean(1)[None, None], 129, 1, 64, count_include_pad=False).view(-1, 1)
                        recovered = rmask * torch.maximum(valid, ((quiet - 0.25) / 0.4).clamp(0.0, 1.0))
                if pn[sub].mean() < 1e-5:
                    cap = 3.0 * (ey / ez).sqrt()
                    g = torch.minimum(g, 1.0 + high * (cap - 1.0))
            pred = torch.istft(v * g, n, 16, window=win, length=len(y)).T
            if recovered is not None and recovered.max() > 0:
                missing = torch.istft(v * (unrestricted - g).clamp_min(0.0), n, 16, window=win, length=len(y)).T
                pred = pred + recovered * missing
            aux = dict(
                sigma=stats[0],
                rho=stats[1],
                support=support,
                gain=g[:, (f >= 40.0) & (f <= 70.0)].mean(),
                gate_mean=g[:, (f >= 40.0) & (f <= 70.0)].mean(),
                gate_deep_mean=g[:, (f >= 40.0) & (f <= 70.0)].mean(),
                logits=None,
                z_core=z,
            )
            return pred, aux

        # Variants 'no_asym' and 'full': purely learnable depth-invariant CoherentGate
        # with reflect-padded (pad=64) complementary 21-32 Hz split (zero wrap-around,
        # full 2 ms temporal precision for isolated weak packets, zero hardcoded rules).
        g_stft = 1.0 + high * (gain - 1.0)
        if mode != "no_hardguard" and pn[sub].mean() < 1e-5:
            cap = 3.0 * (ey / ez).sqrt()
            g_stft = torch.minimum(g_stft, 1.0 + high * (cap - 1.0))
        z_raw = torch.istft(v * g_stft, n, 16, window=win, length=len(y)).T

        coh_feats = cached["coh_feats"] if cached is not None else extract_coherent_features(y, q, p, pn, u, noise, f)
        logits = self.coherent_gate(coh_feats)  # [nt, nx]
        g_raw = torch.sigmoid(logits)
        # Smooth 9-sample (18 ms) moving average prevents temporal-modulation spectral sidebands
        g_coh = F.avg_pool1d(g_raw.T[:, None], 9, 1, 4, count_include_pad=False)[:, 0].T

        pad = 64
        zp = F.pad(z_raw.T, (pad, pad), mode="reflect").T
        ffp = torch.fft.rfftfreq(len(zp), DT, device=dev, dtype=dtype)
        win_hi = (0.5 - 0.5 * torch.cos(torch.pi * ((ffp - 21.0) / 11.0).clamp(0.0, 1.0)))[:, None]
        zs = torch.fft.rfft(zp, dim=0)
        z_low = torch.fft.irfft(zs * (1.0 - win_hi), n=len(zp), dim=0)[pad:-pad]
        z_high = torch.fft.irfft(zs * win_hi, n=len(zp), dim=0)[pad:-pad]
        pred = z_low + g_coh * z_high

        aux = dict(
            sigma=stats[0],
            rho=stats[1],
            support=support,
            gain=(g_stft[:, (f >= 40.0) & (f <= 70.0)].mean() * g_coh.mean()),
            gate_mean=g_coh.mean(),
            gate_deep_mean=g_coh[350:].mean() if len(y) > 350 else g_coh.mean(),
            logits=logits,
            g_coh=g_coh,
            z_core=z,
            z_raw=z_raw,
        )
        return pred, aux


def init_from_t101(seed: int, variant: str = "full", gate_seed: Optional[int] = None) -> T102Network:
    """Initialize T102Network from physically pruned T10.1 weights (identical backbone across variants)."""
    torch.manual_seed(seed if gate_seed is None else gate_seed)
    net = T102Network(variant=variant)
    src = restore101(seed).state_dict()
    for suffix in ("weight", "bias"):
        k = f"core.gates.4.{suffix}"
        src[k] = src[k][[0, 2]].clone()
    miss, extra = net.load_state_dict(src, strict=False)
    assert not extra, f"Unexpected keys: {extra}"
    assert all(k.startswith("coherent_gate.") for k in miss), f"Missing non-gate keys: {miss}"
    return net


def load_t102(seed: int, variant: str = "full", device: str = "cpu") -> T102Network:
    path = ROOT / "weights" / f"{variant}_{seed}.pt"
    ck = torch.load(path, map_location=device, weights_only=True)
    assert ck["seed"] == seed and ck["variant"] == variant
    net = T102Network(variant=variant).to(device)
    net.load_state_dict(ck["weights"], strict=True)
    return net.eval()


@torch.no_grad()
def predict102(
    net: T102Network,
    y: np.ndarray,
    q: Tuple[float, float] = (50.0, 50.0),
    mode: str = "",
    logit_bias: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Inference with exact lateral flip+sign two-view equivariance (matching T10/T10.1)."""
    if np.iscomplexobj(y):
        raise ValueError("Real amplitudes required")
    dev = next(net.parameters()).device
    obs = torch.as_tensor(np.ascontiguousarray(y), dtype=torch.float32, device=dev)
    if obs.ndim != 2 or len(obs) < 129 or obs.size(1) < 2 or not torch.isfinite(obs).all():
        raise ValueError("Expected finite [time, trace], >=129 samples, >=2 traces")
    if min(q) <= 0 or not np.isfinite(q).all():
        raise ValueError("Q must be positive finite")
    if not bool(obs.any()):
        return np.zeros_like(obs.cpu().numpy()), dict(sigma=0.0, rho=0.0, support=0.0, gain=0.0, gate_mean=0.0, gate_deep_mean=0.0)
    scale = obs.std().clamp_min(1e-9)
    yn = obs / scale

    orig_bias = None
    if logit_bias != 0.0 and hasattr(net, "coherent_gate"):
        orig_bias = net.coherent_gate.head[-1].bias.data.clone()
        net.coherent_gate.head[-1].bias.data.add_(float(logit_bias))
    try:
        x1, aux1 = net(yn, q, mode)
        x2, aux2 = net(-yn.flip(1), q, mode)
    finally:
        if orig_bias is not None:
            net.coherent_gate.head[-1].bias.data.copy_(orig_bias)

    out = ((x1 - x2.flip(1)) * 0.5 * scale).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Non-finite prediction")
    meta = dict(
        sigma=float(aux1["sigma"]),
        rho=float(aux1["rho"]),
        support=float(aux1["support"]),
        gain=float(aux1["gain"]),
        gate_mean=float(0.5 * (aux1["gate_mean"] + aux2["gate_mean"])),
        gate_deep_mean=float(0.5 * (aux1.get("gate_deep_mean", aux1["gate_mean"]) + aux2.get("gate_deep_mean", aux2["gate_mean"]))),
    )
    return out, meta


def parameter_summary() -> Dict[str, int]:
    t10_core = _joint_mod.Inversion()
    t101 = Adaptive()
    pruned_core = PrunedInversion()
    p_net = T102Network("pruned")
    na_net = T102Network("no_asym")
    f_net = T102Network("full")
    cnt = lambda m: int(sum(p.numel() for p in m.parameters()))
    return dict(
        T10_core_params=cnt(t10_core),
        T101_total_params=cnt(t101),
        Pruned_core_params=cnt(pruned_core),
        Pruned_removed_params=cnt(t10_core) - cnt(pruned_core),
        T102_pruned_params=cnt(p_net),
        T102_no_asym_params=cnt(na_net),
        T102_full_params=cnt(f_net),
        CoherentGate_params=cnt(f_net.coherent_gate),
    )


def run_cpu_unit_tests() -> None:
    torch.set_num_threads(4)
    print("[UnitTest] Parameter summary:", parameter_summary())

    t101 = restore101(91).eval()
    t102_p = init_from_t101(91, "pruned").eval()
    rng = np.random.default_rng(12345)
    y_np = rng.standard_normal((501, 64)).astype(np.float32)
    y = torch.from_numpy(y_np / y_np.std())
    stats, _, _ = t101.statistics(y)
    with torch.no_grad():
        z_old, _ = t101.core(y, (50.0, 50.0), "no_hf", stats)
        z_new, _ = t102_p.core(y, (50.0, 50.0), "", stats)
    max_diff = float((z_old - z_new).abs().max())
    print(f"[UnitTest] PrunedInversion vs Inversion('no_hf') max_abs_diff = {max_diff:.3e}")
    assert max_diff < 1e-5

    for variant in ("pruned", "no_asym", "full"):
        net = init_from_t101(91, variant).train()
        pred, aux = net(y, (50.0, 50.0))
        assert pred.shape == y.shape and torch.isfinite(pred).all()
        loss = pred.square().mean()
        if aux["logits"] is not None:
            loss = loss + 0.1 * aux["logits"].square().mean()
        loss.backward()
        n_total = sum(1 for p in net.parameters() if p.requires_grad)
        n_grad = sum(1 for p in net.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)
        print(f"[UnitTest] {variant:8s}: pred finite, {n_grad}/{n_total} param tensors have non-zero finite grad")
        assert n_grad == n_total

    net_na = init_from_t101(91, "no_asym").eval()
    net_full = init_from_t101(91, "full").eval()
    net_na.coherent_gate.load_state_dict(net_full.coherent_gate.state_dict())
    f_test = torch.randn(COH_IN_CH, 501, 64)
    f_pert = f_test.clone()
    f_pert[21:42] += 5.0
    with torch.no_grad():
        diff_na = float((net_na.coherent_gate(f_test) - net_na.coherent_gate(f_pert)).abs().max())
        diff_full = float((net_full.coherent_gate(f_test) - net_full.coherent_gate(f_pert)).abs().max())
    print(f"[UnitTest] Asym sensitivity: no_asym={diff_na:.3e} (must be 0), full={diff_full:.3e} (must be >0)")
    assert diff_na == 0.0 and diff_full > 1e-4

    with torch.no_grad():
        c1 = net_full.precompute_frozen_inputs(y, (50.0, 50.0))["coh_feats"]
        c2 = net_full.precompute_frozen_inputs(-y.flip(1), (50.0, 50.0))["coh_feats"]
        eq_err = float((c1 - c2.flip(2)).abs().max())
    print(f"[UnitTest] Coherent feature flip-sign equivariance max_abs_diff = {eq_err:.3e}")
    assert eq_err < 1e-4
    print("[UnitTest] ALL CPU UNIT TESTS PASSED.")


if __name__ == "__main__":
    run_cpu_unit_tests()
