"""v2 Neural Architectures and Physics/Null-Space/UQ Losses.

Key fixes over v1:
1. ChannelLayerNorm replaces 2D GroupNorm everywhere -> ZERO train/infer spatial-tile shift
   and ZERO cross-trace normalization leakage.
2. Strictly-1D matched control (`PCDL1DMatchedResBiGRU`) shares exact depth, ChannelLN, BiGRU,
   t_coord, and residual skip (`section + delta`), with 0.000000 lateral mixing.
3. New `PCDL2DDipWarpNet`: explicit multi-trace dip-aligned warping (x-2..x+2 along observed dip)
   with coherency^2-gated spatial mixing — mathematically guaranteed to shut off lateral mixing
   and fall back EXACTLY to 1D matched ResBiGRU when coherency == 0 (at faults/discontinuities).
4. Data-driven coherence-band out-of-band null-space loss (`oob_nullspace_loss`): penalizes ONLY
   frequencies above unsupervised f_max (leaving 0..f_max completely intact).
5. Optional 3-point log-normal Q-uncertainty marginalization loss (`uq_marginal_physics_loss`)
   for E3b/E3c +UQ ablation.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelLayerNorm2D(nn.Module):
    """Per-pixel LayerNorm over ONLY the channel dimension C for (B, C, T, X).

    Mathematically invariant to spatial width X and time length T:
    ZERO train-tile vs full-section inference shift and ZERO cross-trace statistics leakage.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, T, X) -> (B, T, X, C) -> LayerNorm(C) -> (B, C, T, X)
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class ChannelLayerNorm1D(nn.Module):
    """Per-sample LayerNorm over ONLY channel dim C for (B, C, T)."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2).contiguous()


class PCDL1DLSTM(nn.Module):
    """Paper Fig. 1 & Eq. (6) 1D sliding-window LSTM baseline."""

    def __init__(self, win_size: int = 42, hidden_size: int = 64, fc_hidden: int = 32):
        super().__init__()
        self.win_size = int(win_size)
        self.lstm = nn.LSTM(self.win_size, hidden_size, num_layers=1, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_1d = x.ndim == 1
        x_in = x.unsqueeze(0) if orig_1d else x  # (B, T)
        pad_l = self.win_size // 2
        pad_r = self.win_size - 1 - pad_l
        x_pad = F.pad(x_in.unsqueeze(1), (pad_l, pad_r), mode="reflect").squeeze(1)
        wins = x_pad.unfold(dimension=1, size=self.win_size, step=1)  # (B, T, W)
        h, _ = self.lstm(wins)
        out = self.fc2(F.relu(self.fc1(h))).squeeze(-1)
        return out.squeeze(0) if orig_1d else out


class ResBlock1DVertical(nn.Module):
    """Strictly 1D vertical residual block on (X, C, T) with per-sample ChannelLayerNorm."""

    def __init__(self, channels: int, dilation_t: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation_t, dilation=dilation_t, padding_mode="reflect")
        self.norm1 = ChannelLayerNorm1D(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect")
        self.norm2 = ChannelLayerNorm1D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class PCDL1DMatchedResBiGRU(nn.Module):
    """Strictly 1D matched-capacity control (ZERO lateral mixing, identical vertical capacity)."""

    def __init__(self, base_ch: int = 24, gru_hidden: int = 24):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, base_ch, kernel_size=5, padding=2, padding_mode="reflect"),
            ChannelLayerNorm1D(base_ch),
            nn.GELU(),
        )
        self.b1 = ResBlock1DVertical(base_ch, dilation_t=1)
        self.b2 = ResBlock1DVertical(base_ch, dilation_t=2)
        self.b3 = ResBlock1DVertical(base_ch, dilation_t=4)
        self.b4 = ResBlock1DVertical(base_ch, dilation_t=2)
        self.v_gru = nn.GRU(base_ch, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.fuse = nn.Sequential(
            nn.Conv1d(base_ch + 2 * gru_hidden, base_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            ChannelLayerNorm1D(base_ch),
            nn.GELU(),
            nn.Conv1d(base_ch, 1, kernel_size=1),
        )

    def forward(
        self,
        section: torch.Tensor,
        slope: Optional[torch.Tensor] = None,
        coherency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        nt, nx = section.shape
        t_coord = torch.linspace(0.0, 1.0, nt, device=section.device, dtype=section.dtype).unsqueeze(1).expand(nt, nx)
        inp = torch.stack([section.transpose(0, 1), t_coord.transpose(0, 1)], dim=1)  # (X, 2, T)
        h = self.b4(self.b3(self.b2(self.b1(self.stem(inp)))))
        g_seq, _ = self.v_gru(h.transpose(1, 2))
        delta = self.fuse(torch.cat([h, g_seq.transpose(1, 2)], dim=1)).squeeze(1).transpose(0, 1)
        return section + delta


class ResBlock2DV2(nn.Module):
    """2D dilated residual block using tile-invariant ChannelLayerNorm2D."""

    def __init__(self, channels: int, dilation: Tuple[int, int] = (1, 1)):
        super().__init__()
        pt, px = dilation
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=(pt, px), dilation=dilation, padding_mode="reflect")
        self.norm1 = ChannelLayerNorm2D(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=(1, 1), padding_mode="reflect")
        self.norm2 = ChannelLayerNorm2D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class PCDL2DStructNetV2(nn.Module):
    """Cleaned v2 StructNet: ChannelLayerNorm2D (zero tile shift) + vertical BiGRU + residual skip."""

    def __init__(self, base_ch: int = 24, gru_hidden: int = 24, use_struct_channels: bool = True):
        super().__init__()
        self.use_struct_channels = bool(use_struct_channels)
        in_ch = 4 if self.use_struct_channels else 2

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=(5, 3), padding=(2, 1), padding_mode="reflect"),
            ChannelLayerNorm2D(base_ch),
            nn.GELU(),
        )
        self.b1 = ResBlock2DV2(base_ch, dilation=(1, 1))
        self.b2 = ResBlock2DV2(base_ch, dilation=(2, 2))
        self.b3 = ResBlock2DV2(base_ch, dilation=(4, 2))
        self.b4 = ResBlock2DV2(base_ch, dilation=(2, 4))
        self.v_gru = nn.GRU(base_ch, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.fuse = nn.Sequential(
            nn.Conv2d(base_ch + 2 * gru_hidden, base_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            ChannelLayerNorm2D(base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, 1, kernel_size=1),
        )

    def forward(
        self,
        section: torch.Tensor,
        slope: Optional[torch.Tensor] = None,
        coherency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        nt, nx = section.shape
        t_coord = torch.linspace(0.0, 1.0, nt, device=section.device, dtype=section.dtype).unsqueeze(1).expand(nt, nx)
        if self.use_struct_channels:
            p = torch.zeros_like(section) if slope is None else slope
            c = torch.ones_like(section) if coherency is None else coherency
            inp = torch.stack([section, p / 3.0, c, t_coord], dim=0).unsqueeze(0)
        else:
            inp = torch.stack([section, t_coord], dim=0).unsqueeze(0)
        h = self.b4(self.b3(self.b2(self.b1(self.stem(inp)))))
        h_seq = h.squeeze(0).permute(2, 1, 0).contiguous()  # (X, T, C)
        g_seq, _ = self.v_gru(h_seq)
        g_map = g_seq.permute(2, 1, 0).unsqueeze(0).contiguous()
        delta = self.fuse(torch.cat([h, g_map], dim=1)).squeeze(0).squeeze(0)
        return section + delta


def _warp_along_dip(feat: torch.Tensor, slope: torch.Tensor, dx: int) -> torch.Tensor:
    """Shift feature map `feat` (1, C, T, X) from neighbor column `x + dx` to align with column `x`
    along local observed dip p(t, x):
        warped[:, :, t, x] = feat[:, :, t + dx * p(t, x), clip(x + dx, 0, X-1)]
    Uses differentiable linear interpolation along T. Zero boundary crash, tile-width invariant.
    """
    _, C, nt, nx = feat.shape
    device, dtype = feat.device, feat.dtype
    x_idx = torch.arange(nx, device=device)
    x_nbr = torch.clamp(x_idx + dx, 0, nx - 1)  # reflect/clamp neighbor column
    # Gather neighbor columns: (1, C, T, X)
    nbr = feat[:, :, :, x_nbr]
    if dx == 0:
        return nbr

    t_base = torch.arange(nt, device=device, dtype=dtype).unsqueeze(1)  # (T, 1)
    t_q = torch.clamp(t_base + float(dx) * slope, 0.0, float(nt - 1) - 1e-5)  # (T, X)
    i0 = torch.floor(t_q).long()
    i1 = torch.clamp(i0 + 1, max=nt - 1)
    a = (t_q - i0.to(dtype)).unsqueeze(0).unsqueeze(0)  # (1, 1, T, X)

    idx0 = i0.unsqueeze(0).unsqueeze(0).expand(1, C, nt, nx)
    idx1 = i1.unsqueeze(0).unsqueeze(0).expand(1, C, nt, nx)
    v0 = torch.gather(nbr, dim=2, index=idx0)
    v1 = torch.gather(nbr, dim=2, index=idx1)
    return (1.0 - a) * v0 + a * v1


class DipWarpedGatedBlock(nn.Module):
    """Explicit dip-aligned spatial fusion + coherency-gated vertical residual block.

    1. Vertical strictly-1D dilated conv branch (always active).
    2. Explicit dip-warped 5-trace neighborhood (dx in {-2, -1, +1, +2}) aggregated
       into symmetric lateral average & gradient features, then multiplied by
       `gate = coherency^2 * sigmoid(gate_net(...))`.
    MATHEMATICAL FAULT-SAFETY GUARANTEE:
       When `coherency == 0` (at faults/truncations), `gate == 0` identically,
       so neighbor traces contribute EXACTLY ZERO -> impossible to smear across faults!
    """

    def __init__(self, channels: int, dilation_t: int = 1):
        super().__init__()
        self.v_conv1 = nn.Conv2d(
            channels, channels, kernel_size=(3, 1), padding=(dilation_t, 0),
            dilation=(dilation_t, 1), padding_mode="reflect"
        )
        self.norm1 = ChannelLayerNorm2D(channels)
        self.v_conv2 = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), padding_mode="reflect")
        self.norm2 = ChannelLayerNorm2D(channels)

        # Dip-warped neighbor mixing projection: takes [mean_near(±1)-h, mean_far(±2)-h] -> 2C -> C
        self.lat_proj = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1),
            ChannelLayerNorm2D(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        # Adaptive spatial gate modulated by local coherency^2
        self.gate_proj = nn.Conv2d(2 * channels + 1, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, slope: torch.Tensor, coherency: torch.Tensor) -> torch.Tensor:
        # Strictly-1D vertical path
        h = F.gelu(self.norm1(self.v_conv1(x)))

        # Dip-warped neighbor alignment (dx = -2, -1, +1, +2)
        w_m1 = _warp_along_dip(h, slope, -1)
        w_p1 = _warp_along_dip(h, slope, +1)
        w_m2 = _warp_along_dip(h, slope, -2)
        w_p2 = _warp_along_dip(h, slope, +2)

        d_near = 0.5 * (w_m1 + w_p1) - h
        d_far = 0.5 * (w_m2 + w_p2) - h
        lat_delta = self.lat_proj(torch.cat([d_near, d_far], dim=1))

        # Coherency^2 hard-bounded gate: identically 0 when coherency == 0!
        c_map = torch.clamp(coherency, 0.0, 1.0).unsqueeze(0).unsqueeze(0)  # (1, 1, T, X)
        gate = (c_map * c_map) * torch.sigmoid(self.gate_proj(torch.cat([h, torch.abs(d_near), c_map], dim=1)))

        h_fused = h + gate * lat_delta
        h_out = self.norm2(self.v_conv2(h_fused))
        return F.gelu(x + h_out)


class PCDL2DDipWarpNet(nn.Module):
    """Explicit Dip-Warped Coherency-Gated 2D Physics-Constrained Network.

    Same vertical depth/BiGRU/ChannelLN/residual-skip skeleton as PCDL1DMatchedResBiGRU,
    upgraded with DipWarpedGatedBlocks that align neighbors along dips and smoothly shut off
    at faults (coherency -> 0). Zero train/infer tile shift.
    """

    def __init__(self, base_ch: int = 24, gru_hidden: int = 24):
        super().__init__()
        # Stem is strictly (5, 1) vertical so coherency==0 gives exact 1D fallback!
        self.stem = nn.Sequential(
            nn.Conv2d(2, base_ch, kernel_size=(5, 1), padding=(2, 0), padding_mode="reflect"),
            ChannelLayerNorm2D(base_ch),
            nn.GELU(),
        )
        self.b1 = DipWarpedGatedBlock(base_ch, dilation_t=1)
        self.b2 = DipWarpedGatedBlock(base_ch, dilation_t=2)
        self.b3 = DipWarpedGatedBlock(base_ch, dilation_t=4)
        self.b4 = DipWarpedGatedBlock(base_ch, dilation_t=2)

        self.v_gru = nn.GRU(base_ch, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        # Fuse is also (3, 1) vertical so fault fallback stays strictly 1D!
        self.fuse = nn.Sequential(
            nn.Conv2d(base_ch + 2 * gru_hidden, base_ch, kernel_size=(3, 1), padding=(1, 0), padding_mode="reflect"),
            ChannelLayerNorm2D(base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, 1, kernel_size=1),
        )

    def forward(
        self,
        section: torch.Tensor,
        slope: Optional[torch.Tensor] = None,
        coherency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        nt, nx = section.shape
        t_coord = torch.linspace(0.0, 1.0, nt, device=section.device, dtype=section.dtype).unsqueeze(1).expand(nt, nx)
        p = torch.zeros_like(section) if slope is None else slope
        c = torch.ones_like(section) if coherency is None else coherency

        inp = torch.stack([section, t_coord], dim=0).unsqueeze(0)  # (1, 2, T, X)
        h = self.stem(inp)
        h = self.b1(h, p, c)
        h = self.b2(h, p, c)
        h = self.b3(h, p, c)
        h = self.b4(h, p, c)

        h_seq = h.squeeze(0).permute(2, 1, 0).contiguous()  # (X, T, C)
        g_seq, _ = self.v_gru(h_seq)
        g_map = g_seq.permute(2, 1, 0).unsqueeze(0).contiguous()
        delta = self.fuse(torch.cat([h, g_map], dim=1)).squeeze(0).squeeze(0)
        return section + delta


# ============================================================================
# Physics, Lateral, Out-of-Band Null-Space, and UQ Marginalization Losses
# ============================================================================

def dip_steered_lateral_loss(
    pred: torch.Tensor,
    slope: torch.Tensor,
    coherency: torch.Tensor,
    eps: float = 1e-2,
    coherency_power: float = 2.0,
) -> torch.Tensor:
    """Coherency^2-weighted Charbonnier continuity along observed dip p(t,x), trace-summed."""
    nt, nx = pred.shape
    if nx < 2:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    p = slope[:, :-1]
    w = torch.clamp(coherency[:, :-1], 0.0, 1.0) ** coherency_power
    t_base = torch.arange(nt, device=pred.device, dtype=pred.dtype).unsqueeze(1)
    t_q = torch.clamp(t_base + p, 0.0, float(nt - 1) - 1e-5)
    i0 = torch.floor(t_q).long()
    i1 = torch.clamp(i0 + 1, max=nt - 1)
    a = t_q - i0.to(pred.dtype)
    nxt = pred[:, 1:]
    shifted = (1.0 - a) * torch.gather(nxt, 0, i0) + a * torch.gather(nxt, 0, i1)
    diff = shifted - pred[:, :-1]
    charb = torch.sqrt(diff * diff + eps * eps) - eps
    return torch.mean(torch.sum(w * charb, dim=0))


def isotropic_lateral_loss(pred: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    if pred.shape[1] < 2:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    diff = pred[:, 1:] - pred[:, :-1]
    return torch.mean(torch.sum(torch.sqrt(diff * diff + eps * eps) - eps, dim=0))


def oob_nullspace_loss(
    pred: torch.Tensor,
    dt: float,
    f_max_hz: float,
    transition_hz: float = 6.0,
) -> torch.Tensor:
    """Data-driven coherence-band out-of-band null-space quadratic penalty.

    Applies an RMS-normalized Hann window before rfft to eliminate rectangular edge-truncation
    sidelobes from valid in-band signals near t=0 / t=T. Leaves frequencies [0, f_max_hz]
    100% UNTOUCHED (mask == 0), ramps smoothly over [f_max_hz, f_max_hz + transition_hz],
    and penalizes f > f_max + transition with mask == 1 (Parseval trace-summed scale).
    """
    nt = pred.shape[0]
    nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))
    win = torch.hann_window(nt, device=pred.device, dtype=pred.dtype)
    win = win / torch.sqrt(torch.mean(win * win) + 1e-12)

    freqs = torch.fft.rfftfreq(nfft, d=dt, device=pred.device, dtype=pred.dtype)
    f0 = float(f_max_hz)
    f1 = f0 + float(transition_hz)
    mask = torch.zeros_like(freqs)
    in_trans = (freqs > f0) & (freqs < f1)
    mask[in_trans] = 0.5 * (1.0 - torch.cos(math.pi * (freqs[in_trans] - f0) / max(f1 - f0, 1e-6)))
    mask[freqs >= f1] = 1.0

    if pred.ndim == 1:
        spec = torch.fft.rfft(pred * win, n=nfft, dim=0)
        return (2.0 / nfft) * torch.sum(mask * (spec.real ** 2 + spec.imag ** 2))
    spec = torch.fft.rfft(pred * win.unsqueeze(1), n=nfft, dim=0)
    oob_e = (2.0 / nfft) * torch.sum(mask.unsqueeze(1) * (spec.real ** 2 + spec.imag ** 2), dim=0)
    return torch.mean(oob_e)


def compute_pcdl_physics_loss(
    pred: torch.Tensor,
    obs: torch.Tensor,
    L_Q: torch.Tensor,
    T_weight: torch.Tensor,
    lam_l1: float,
    mu_l2: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trace-summed Eq. (8) physics loss."""
    if pred.ndim == 1:
        pred_att = L_Q @ pred
        res = (obs - pred_att) * T_weight
        data_term = torch.sum(res * res)
        l1_term = torch.sum(torch.abs(pred))
        l2_term = torch.sqrt(torch.sum(pred * pred) + 1e-12)
    else:
        pred_att = L_Q @ pred
        res = (obs - pred_att) * T_weight.unsqueeze(1)
        data_term = torch.mean(torch.sum(res * res, dim=0))
        l1_term = torch.mean(torch.sum(torch.abs(pred), dim=0))
        l2_term = torch.mean(torch.sqrt(torch.sum(pred * pred, dim=0) + 1e-12))
    return data_term + float(lam_l1) * l1_term + float(mu_l2) * l2_term, pred_att


def uq_marginal_physics_loss(
    pred: torch.Tensor,
    obs: torch.Tensor,
    L_Q_ensemble: List[Tuple[float, torch.Tensor]],
    T_weight: torch.Tensor,
    lam_l1: float,
    mu_l2: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """3-point Q-uncertainty marginalized physics loss:
        sum_k w_k * ||(obs - L_{Q_k} pred) o T||_2^2 + lam ||pred||_1 + mu ||pred||_2
    Prevents tight overfitting to a single mis-specified Q operator (specifically mitigating
    -20% Q underestimate over-compensation).
    """
    data_term = torch.zeros((), device=pred.device, dtype=pred.dtype)
    center_att = None
    for idx_k, (wk, Lq_k) in enumerate(L_Q_ensemble):
        att_k = Lq_k @ pred
        if idx_k == len(L_Q_ensemble) // 2:
            center_att = att_k
        res_k = (obs - att_k) * T_weight.unsqueeze(1)
        data_term = data_term + float(wk) * torch.mean(torch.sum(res_k * res_k, dim=0))
    l1_term = torch.mean(torch.sum(torch.abs(pred), dim=0))
    l2_term = torch.mean(torch.sqrt(torch.sum(pred * pred, dim=0) + 1e-12))
    assert center_att is not None
    return data_term + float(lam_l1) * l1_term + float(mu_l2) * l2_term, center_att
