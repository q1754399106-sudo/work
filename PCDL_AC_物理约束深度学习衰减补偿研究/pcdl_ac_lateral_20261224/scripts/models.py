"""PyTorch architectures and physics/lateral losses for PCDL-AC reproduction and 2D lateral extensions.

Architecture ladder:
1. PCDL1DLSTM: Faithful reproduction of Gao et al. (2025, IEEE TGRS) Fig. 1 & Eq. (6).
   Sliding time window W -> LSTM(hidden=64) -> FC(64->32->ReLU->1).
   Used for: DL_AC, PCDL_1D (Base), and PCDL_1D_DipReg (+M1, zero extra params).
2. PCDL2DPatchLSTM (+M2): Multi-trace spatio-temporal local patch (W, 2K+1) encoder ->
   LSTM(hidden=64) -> FC(64->32->ReLU->1). Preserves the paper's depth-cumulative LSTM bias
   while granting each time step lateral multi-trace coherence awareness.
3. PCDL2DStructNet (+M3): Full 2D structure-aware multi-scale residual CNN + vertical BiGRU
   attenuation-context branch, conditioned on observed seismic section + observed structure-tensor
   dip & coherency channels [D_obs, p_obs, c_obs].
   Also used with isotropic horizontal loss for PCDL_2D_IsoSmooth ablation (identical capacity).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PCDL1DLSTM(nn.Module):
    """Exact reproduction of Gao et al. (2025) Fig. 1 & Eq. (6)."""

    def __init__(self, win_size: int = 42, hidden_size: int = 64, fc_hidden: int = 32):
        super().__init__()
        self.win_size = int(win_size)
        self.hidden_size = int(hidden_size)
        self.lstm = nn.LSTM(
            input_size=self.win_size,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.fc1 = nn.Linear(self.hidden_size, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, 1)

    def _extract_windows(self, x: torch.Tensor) -> torch.Tensor:
        """Convert (B, T) traces into (B, T, W) sliding time windows with reflect padding."""
        pad_left = self.win_size // 2
        pad_right = self.win_size - 1 - pad_left
        # F.pad reflect requires 3D (B, 1, T)
        x_pad = F.pad(x.unsqueeze(1), (pad_left, pad_right), mode="reflect").squeeze(1)
        # unfold along time dim -> (B, T, W)
        return x_pad.unfold(dimension=1, size=self.win_size, step=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Accepts either (B, T) traces or (1, T, X) / (T, X) sections (processed trace-by-trace).
        Returns same shape as input.
        """
        orig_ndim = x.ndim
        if orig_ndim == 1:
            x_in = x.unsqueeze(0)  # (1, T)
        elif orig_ndim == 2:
            # Convention: if called from section trainer, we always pass (B=nx, T=nt)
            x_in = x
        else:
            raise ValueError(f"PCDL1DLSTM expects 1D or 2D (B, T) tensor, got {x.shape}")

        wins = self._extract_windows(x_in)  # (B, T, W)
        h, _ = self.lstm(wins)  # (B, T, 64)
        out = self.fc2(F.relu(self.fc1(h))).squeeze(-1)  # (B, T)
        return out.squeeze(0) if orig_ndim == 1 else out


class PCDL2DPatchLSTM(nn.Module):
    """Step +M2: Multi-trace local spatial-temporal patch + original depth-cumulative LSTM.

    For a 2D seismic section (T, X), builds for every trace j a local (2K+1)-trace spatial
    neighborhood (reflect-padded at edges), applies lightweight 2D spatial-temporal residual
    filtering (kernel 5x3 -> 5x3) to distill laterally coherent signal across neighboring traces,
    then extracts sliding windows of length W across fused features and passes them into the
    exact same LSTM(hidden=64) -> FC(64->32->1) backbone.
    """

    def __init__(
        self,
        win_size: int = 42,
        lateral_radius: int = 3,
        hidden_size: int = 64,
        fc_hidden: int = 32,
        spatial_ch: int = 16,
    ):
        super().__init__()
        self.win_size = int(win_size)
        self.lateral_radius = int(lateral_radius)
        self.n_neighbors = 2 * self.lateral_radius + 1
        self.hidden_size = int(hidden_size)

        # Lightweight 2D spatial-temporal feature encoder operating on (1, C_in, T, X)
        # Input channels: [D_obs, local_dip, local_coherency] -> 3 channels (or 1 if no dip)
        self.spatial_stem = nn.Sequential(
            nn.Conv2d(3, spatial_ch, kernel_size=(5, 3), padding=(2, 1), padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(spatial_ch, spatial_ch, kernel_size=(5, 3), padding=(2, 1), padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(spatial_ch, 2, kernel_size=(3, 3), padding=(1, 1), padding_mode="reflect"),
        )
        # Residual skip mixes original trace with 2 learned laterally-filtered channels -> 3 ch
        # Sliding window over 3 channels is compressed by 1D temporal conv to win_size features
        self.win_proj = nn.Conv1d(
            in_channels=3 * self.n_neighbors,
            out_channels=self.win_size,
            kernel_size=self.win_size,
            padding=self.win_size // 2,
            padding_mode="reflect",
        )
        self.lstm = nn.LSTM(
            input_size=self.win_size,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.fc1 = nn.Linear(self.hidden_size, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, 1)

    def forward(
        self,
        section: torch.Tensor,
        slope: Optional[torch.Tensor] = None,
        coherency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass on a 2D section (T, X). Returns compensated section (T, X)."""
        nt, nx = section.shape
        if slope is None:
            slope = torch.zeros_like(section)
        if coherency is None:
            coherency = torch.ones_like(section)

        inp = torch.stack([section, slope, coherency], dim=0).unsqueeze(0)  # (1, 3, T, X)
        lat_feat = self.spatial_stem(inp).squeeze(0)  # (2, T, X)
        fused = torch.cat([section.unsqueeze(0), lat_feat], dim=0)  # (3, T, X)

        # Gather (2K+1) lateral neighbors for each trace: (3, T, X + 2K) -> unfold -> (X, 3*(2K+1), T)
        r = self.lateral_radius
        fused_pad = F.pad(fused, (r, r, 0, 0), mode="reflect")  # pad X dim
        # unfold along X dim (dim=2): shape (3, T, X, 2r+1)
        patches = fused_pad.unfold(dimension=2, size=self.n_neighbors, step=1)
        # Rearrange to (X, 3*(2r+1), T)
        patches = patches.permute(2, 0, 3, 1).contiguous().view(nx, 3 * self.n_neighbors, nt)

        # Temporal local window encoding matching exact time length T
        feat = F.gelu(self.win_proj(patches))[:, :, :nt]  # (X, W, T)
        seq = feat.transpose(1, 2)  # (X, T, W)

        h, _ = self.lstm(seq)  # (X, T, 64)
        out = self.fc2(F.relu(self.fc1(h))).squeeze(-1)  # (X, T)
        return out.transpose(0, 1).contiguous()  # (T, X)


class ResBlock2D(nn.Module):
    """Multi-scale / dilated 2D residual block with GroupNorm for stable small-batch training."""

    def __init__(self, channels: int, dilation: Tuple[int, int] = (1, 1)):
        super().__init__()
        pt, px = dilation
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=(pt, px),
            dilation=dilation,
            padding_mode="reflect",
        )
        self.gn1 = nn.GroupNorm(num_groups=4, num_channels=channels)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=(1, 1),
            padding_mode="reflect",
        )
        self.gn2 = nn.GroupNorm(num_groups=4, num_channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class PCDL2DStructNet(nn.Module):
    """Step +M3: 2D Structure-Aware Multi-Scale ResNet + Vertical BiGRU + Depth Conditioning.

    Architecture design principles:
    1. Multi-scale dilated 2D residual blocks capture dipping reflectors across +/- 10 traces
       without downsampling time resolution (zero checkerboard or aliasing artifacts).
    2. Explicit depth coordinate channel t_norm in [0, 1] + vertical BiGRU along each column
       models depth-cumulative Q attenuation (analogous to LSTM in Gao et al. 2025).
    3. Conditioned on observed structure-tensor dip & coherency [D_obs, p_obs, c_obs, t_norm]
       so the network can preserve faults where coherency drops while borrowing SNR along dips.
    4. Residual output formulation: D_comp = D_obs + Delta_comp(D_obs) accelerates convergence
       and guarantees clean shallow initialization while allowing full deep amplitude recovery.
    """

    def __init__(self, base_ch: int = 24, gru_hidden: int = 24, use_struct_channels: bool = True):
        super().__init__()
        self.use_struct_channels = bool(use_struct_channels)
        in_ch = 4 if self.use_struct_channels else 2

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=(5, 3), padding=(2, 1), padding_mode="reflect"),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
        )
        # Multi-scale anisotropic dilated receptive field (time x space)
        self.block1 = ResBlock2D(base_ch, dilation=(1, 1))
        self.block2 = ResBlock2D(base_ch, dilation=(2, 2))
        self.block3 = ResBlock2D(base_ch, dilation=(4, 2))
        self.block4 = ResBlock2D(base_ch, dilation=(2, 4))

        # Depth-cumulative vertical BiGRU operating along each trace column
        self.v_gru = nn.GRU(
            input_size=base_ch,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(base_ch + 2 * gru_hidden, base_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, 1, kernel_size=1),
        )

    def forward(
        self,
        section: torch.Tensor,
        slope: Optional[torch.Tensor] = None,
        coherency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass on a 2D section (T, X). Returns compensated section (T, X)."""
        nt, nx = section.shape
        device = section.device
        dtype = section.dtype

        t_coord = torch.linspace(0.0, 1.0, nt, device=device, dtype=dtype).unsqueeze(1).expand(nt, nx)
        if self.use_struct_channels:
            if slope is None:
                slope = torch.zeros_like(section)
            if coherency is None:
                coherency = torch.ones_like(section)
            # Normalize slope gently to O(1)
            inp = torch.stack([section, slope / 3.0, coherency, t_coord], dim=0).unsqueeze(0)
        else:
            inp = torch.stack([section, t_coord], dim=0).unsqueeze(0)

        h = self.stem(inp)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        h = self.block4(h)  # (1, C, T, X)

        # Vertical BiGRU along T for each trace X
        # (1, C, T, X) -> (X, T, C)
        h_seq = h.squeeze(0).permute(2, 1, 0).contiguous()
        g_seq, _ = self.v_gru(h_seq)  # (X, T, 2*gru_hidden)
        # -> (1, 2*gru_hidden, T, X)
        g_map = g_seq.permute(2, 1, 0).unsqueeze(0).contiguous()

        cat = torch.cat([h, g_map], dim=1)
        delta = self.fuse(cat).squeeze(0).squeeze(0)  # (T, X)
        return section + delta


def dip_steered_lateral_loss(
    pred: torch.Tensor,
    slope: torch.Tensor,
    coherency: torch.Tensor,
    eps: float = 1e-2,
    coherency_power: float = 2.0,
) -> torch.Tensor:
    """Differentiable dip-steered edge-preserving Charbonnier lateral continuity loss.

    Per-trace summed (averaged over trace pairs) to match trace-summed Eq. (8) scaling.
    For each sample (t, x), shifts trace x+1 along the observed dip p(t, x) using exact
    differentiable linear interpolation:
        diff(t, x) = pred(t + p(t, x), x + 1) - pred(t, x)
    weighted by coherency^2 so faults / low-coherency truncations are NOT smeared.
    """
    nt, nx = pred.shape
    if nx < 2:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)

    p = slope[:, :-1]  # (T, X-1)
    w = torch.clamp(coherency[:, :-1], 0.0, 1.0) ** coherency_power

    t_base = torch.arange(nt, device=pred.device, dtype=pred.dtype).unsqueeze(1)
    t_shifted = torch.clamp(t_base + p, 0.0, float(nt - 1) - 1e-5)
    idx0 = torch.floor(t_shifted).long()
    idx1 = torch.clamp(idx0 + 1, max=nt - 1)
    alpha = t_shifted - idx0.to(pred.dtype)

    next_traces = pred[:, 1:]  # (T, X-1)
    v0 = torch.gather(next_traces, dim=0, index=idx0)
    v1 = torch.gather(next_traces, dim=0, index=idx1)
    shifted_next = (1.0 - alpha) * v0 + alpha * v1

    diff = shifted_next - pred[:, :-1]
    charb = torch.sqrt(diff * diff + eps * eps) - eps
    # Sum over time, mean over trace pairs (matches per-trace norm scale of Eq. 8)
    return torch.mean(torch.sum(w * charb, dim=0))


def isotropic_lateral_loss(pred: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """Naive isotropic horizontal continuity penalty (control ablation for fault smearing)."""
    if pred.shape[1] < 2:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    diff = pred[:, 1:] - pred[:, :-1]
    charb = torch.sqrt(diff * diff + eps * eps) - eps
    return torch.mean(torch.sum(charb, dim=0))


def compute_pcdl_physics_loss(
    pred: torch.Tensor,
    obs: torch.Tensor,
    L_Q: torch.Tensor,
    T_weight: torch.Tensor,
    lam_l1: float,
    mu_l2: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Core unsupervised physics loss matching Gao et al. (2025) Eq. (8) literally:
        (1/N) sum_n [ ||(d_obs^n - L_Q d_pred^n) o T||_2^2 + lam ||d_pred^n||_1 + mu ||d_pred^n||_2 ]

    Supports both (T,) 1D trace and (T, X) 2D section.
    Returns (total_loss, pred_attenuated).
    """
    if pred.ndim == 1:
        pred_att = L_Q @ pred
        res = (obs - pred_att) * T_weight
        data_term = torch.sum(res * res)
        l1_term = torch.sum(torch.abs(pred))
        l2_term = torch.sqrt(torch.sum(pred * pred) + 1e-12)
    else:
        pred_att = L_Q @ pred  # (T, T) @ (T, X) -> (T, X)
        res = (obs - pred_att) * T_weight.unsqueeze(1)
        data_term = torch.mean(torch.sum(res * res, dim=0))
        l1_term = torch.mean(torch.sum(torch.abs(pred), dim=0))
        l2_term = torch.mean(torch.sqrt(torch.sum(pred * pred, dim=0) + 1e-12))

    total = data_term + float(lam_l1) * l1_term + float(mu_l2) * l2_term
    return total, pred_att
