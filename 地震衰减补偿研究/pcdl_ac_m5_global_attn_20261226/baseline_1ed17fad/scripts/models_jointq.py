"""Strictly Parameter-Matched (~265k +/- 2%) CNN vs Transformer Architectures for Joint Q(t,x) & Compensation.

All four neural models share:
- Identical input tensor X_in (B, C_in, nt, nx) computed by `compute_multiband_features_torch`
- Identical dual outputs:
  * `d_hat`: residual stationary waveform `Y_norm + delta_d` (tiny-init head)
  * `beta_hat`: bounded attenuation field `100 / Q_hat(t, x) in [0.4, 6.0]`
  * `tstar_hat`: exact trapezoidal cumulative absorption `integral_0^t (beta_hat / 100) dtau`
- Matched parameter count (~265k +/- 2%, verified by unit test in `tests/test_jointq_integrity.py`)
  AND balanced computational budget (< 1.7 GB peak VRAM at batch_size=16).
- Support for arbitrary `(nt, nx)` at inference via 2D sinusoidal positional encoding and
  size-aligned bilinear interpolation.

Architectures:
1. `M1_LocalCNN`: Pure local-RF 2D ResNet (stride-2 stem + 6 local 3x3 ResBlocks, dilation=1, strict local RF).
2. `M2_MultiScaleUNet`: Strong 4-level hierarchical ResUNet + dilated bottleneck (2,4) + SE channel attention.
3. `M3_PureGlobalViT`: Pure full-global 2D Vision Transformer (patch 8x8 -> 32x16=512 tokens, 4 global MHSA layers, no CNN skips).
4. `M4_HybridConvTrans`: High-res 3-level CNN encoder/skips + 4 full-global 2D Transformer blocks (32x16=512 tokens, >57% params in global MHSA) + cross-scale Q head.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


BETA_MIN = 0.4   # Q_max = 250
BETA_MAX = 6.0   # Q_min = 16.67


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Deterministic 2D sinusoidal positional encoding (1, h*w, dim) supporting arbitrary (h, w)."""
    assert dim % 4 == 0, f"dim must be divisible by 4, got {dim}"
    quarter = dim // 4
    omega = torch.exp(torch.arange(quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(quarter, 1)))
    y = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32) * 32.0
    x = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32) * 32.0
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    out_y = gy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = gx.reshape(-1, 1) * omega.unsqueeze(0)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return emb.unsqueeze(0).to(dtype)


def _gn(ch: int, max_groups: int = 8) -> nn.GroupNorm:
    g = min(max_groups, ch)
    while g > 1 and (ch % g != 0):
        g -= 1
    return nn.GroupNorm(g, ch)


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(w))))
        return x * w


class ConvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1, use_se: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = _gn(out_ch)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        h = self.se(h)
        return F.gelu(h + self.skip(x))


class GlobalTransformerBlock(nn.Module):
    """Pre-Norm Full-Global 2D Multi-Head Self-Attention block with QK-Norm & optional attention export."""

    def __init__(self, dim: int, n_heads: int = 4, mlp_ratio: float = 2.5):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.d_head = dim // n_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.LayerNorm(self.d_head)
        self.k_norm = nn.LayerNorm(self.d_head)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)

        attn_weights: Optional[torch.Tensor] = None
        if return_attn:
            scale = 1.0 / math.sqrt(float(self.d_head))
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            attn_weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn_weights.to(v.dtype), v)
        else:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        out = out.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class DualOutputHead(nn.Module):
    """Shared dual physics head producing residual D_hat, bounded beta_hat=100/Q_hat, and cumulative tstar_hat."""

    def __init__(self, feat_ch: int, dt: float = 0.004):
        super().__init__()
        self.dt = float(dt)
        self.wave_head = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_ch, 1, kernel_size=1),
        )
        nn.init.normal_(self.wave_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.wave_head[-1].bias)

        self.q_head = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_ch, 1, kernel_size=1),
        )
        p0 = (1.67 - BETA_MIN) / (BETA_MAX - BETA_MIN)
        nn.init.normal_(self.q_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.q_head[-1].bias, math.log(p0 / (1.0 - p0)))

    def forward(
        self, feat_wave: torch.Tensor, feat_q: torch.Tensor, y_norm: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        delta_d = self.wave_head(feat_wave)[:, 0]
        d_hat = y_norm + delta_d
        beta_logits = self.q_head(feat_q)[:, 0]
        beta_hat = BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(beta_logits)

        inv_q = beta_hat / 100.0
        tstar_hat = torch.zeros_like(inv_q)
        if inv_q.shape[1] > 1:
            tstar_hat[:, 1:, :] = torch.cumsum(0.5 * (inv_q[:, :-1, :] + inv_q[:, 1:, :]) * self.dt, dim=1)
        return {"d_hat": d_hat, "beta_hat": beta_hat, "tstar_hat": tstar_hat}


# ============================================================================
# Model 1: M1_LocalCNN (~265k params) — Strictly Local-RF 2D ResNet (No Global Path)
# ============================================================================

class M1LocalCNN(nn.Module):
    def __init__(self, in_ch: int = 8, c_stem: int = 16, c_mid: int = 47, n_blocks: int = 6, dt: float = 0.004):
        super().__init__()
        self.arch_name = "M1_LocalCNN"
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c_stem, kernel_size=3, padding=1),
            _gn(c_stem),
            nn.GELU(),
        )
        self.down = nn.Sequential(
            nn.Conv2d(c_stem, c_mid, kernel_size=3, stride=2, padding=1),
            _gn(c_mid),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ConvResBlock(c_mid, c_mid, dilation=1, use_se=False) for _ in range(n_blocks)])
        self.up = nn.ConvTranspose2d(c_mid, c_stem, kernel_size=2, stride=2)
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * c_stem, c_stem, kernel_size=3, padding=1),
            _gn(c_stem),
            nn.GELU(),
        )
        self.head = DualOutputHead(c_stem, dt=dt)

    def forward(self, x_in: torch.Tensor, return_attn: bool = False) -> Dict[str, object]:
        y_norm = x_in[:, 0]
        nt, nx = y_norm.shape[1], y_norm.shape[2]
        s = self.stem(x_in)
        h = self.down(s)
        for blk in self.blocks:
            h = blk(h)
        u = F.interpolate(self.up(h), size=(nt, nx), mode="bilinear", align_corners=False)
        f = self.fuse(torch.cat([u, s], dim=1))
        out = self.head(f, f, y_norm)
        if return_attn:
            out["attn_maps"] = []  # type: ignore[assignment]
        return out  # type: ignore[return-value]


# ============================================================================
# Model 2: M2_MultiScaleUNet (~265k params) — Strong 4-Level ResUNet + Dilated + SE
# ============================================================================

class M2MultiScaleUNet(nn.Module):
    def __init__(self, in_ch: int = 8, chs: Tuple[int, int, int, int] = (14, 24, 36, 50), dt: float = 0.004):
        super().__init__()
        self.arch_name = "M2_MultiScaleUNet"
        c0, c1, c2, c3 = chs
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c0, kernel_size=3, padding=1),
            _gn(c0),
            nn.GELU(),
        )
        self.enc0 = ConvResBlock(c0, c0, dilation=1, use_se=True)
        self.down1 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.enc1 = ConvResBlock(c1, c1, dilation=1, use_se=True)
        self.down2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = ConvResBlock(c2, c2, dilation=1, use_se=True)
        self.down3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc3 = ConvResBlock(c3, c3, dilation=1, use_se=True)

        self.bot1 = ConvResBlock(c3, c3, dilation=2, use_se=True)
        self.bot2 = ConvResBlock(c3, c3, dilation=4, use_se=True)

        self.up2 = nn.Conv2d(c3 + c2, c2, kernel_size=1)
        self.dec2 = ConvResBlock(c2, c2, dilation=1, use_se=True)
        self.up1 = nn.Conv2d(c2 + c1, c1, kernel_size=1)
        self.dec1 = ConvResBlock(c1, c1, dilation=1, use_se=True)
        self.up0 = nn.Conv2d(c1 + c0, c0, kernel_size=1)
        self.dec0 = ConvResBlock(c0, c0, dilation=1, use_se=True)

        self.q_fuse = nn.Sequential(
            nn.Conv2d(c3 + c0, c0, kernel_size=3, padding=1),
            _gn(c0),
            nn.GELU(),
        )
        self.head = DualOutputHead(c0, dt=dt)

    def forward(self, x_in: torch.Tensor, return_attn: bool = False) -> Dict[str, object]:
        y_norm = x_in[:, 0]
        nt, nx = y_norm.shape[1], y_norm.shape[2]
        e0 = self.enc0(self.stem(x_in))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.enc3(self.down3(e2))

        b = self.bot2(self.bot1(e3))

        d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([d2, e2], dim=1)))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([d1, e1], dim=1)))
        d0 = F.interpolate(d1, size=(nt, nx), mode="bilinear", align_corners=False)
        d0 = self.dec0(self.up0(torch.cat([d0, e0], dim=1)))

        b_up = F.interpolate(b, size=(nt, nx), mode="bilinear", align_corners=False)
        feat_q = self.q_fuse(torch.cat([d0, b_up], dim=1))
        out = self.head(d0, feat_q, y_norm)
        if return_attn:
            out["attn_maps"] = []  # type: ignore[assignment]
        return out  # type: ignore[return-value]


# ============================================================================
# Model 3: M3_PureGlobalViT (~265k params) — Pure Full-Global 2D ViT (No CNN Skips)
# ============================================================================

class M3PureGlobalViT(nn.Module):
    def __init__(
        self,
        in_ch: int = 8,
        dim: int = 68,
        depth: int = 4,
        n_heads: int = 4,
        mlp_ratio: float = 2.5,
        patch_t: int = 8,
        patch_x: int = 8,
        dt: float = 0.004,
    ):
        super().__init__()
        self.arch_name = "M3_PureGlobalViT"
        self.dim = dim
        self.patch_t = patch_t
        self.patch_x = patch_x

        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=(patch_t, patch_x), stride=(patch_t, patch_x))
        self.blocks = nn.ModuleList(
            [GlobalTransformerBlock(dim=dim, n_heads=n_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(dim)

        self.dec_wave = nn.Sequential(
            nn.ConvTranspose2d(dim, 32, kernel_size=(4, 4), stride=(4, 4)),
            _gn(32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=(2, 2), stride=(2, 2)),
            _gn(16),
            nn.GELU(),
        )
        self.dec_q = nn.Sequential(
            nn.Conv2d(dim, 24, kernel_size=3, padding=1),
            _gn(24),
            nn.GELU(),
            nn.Conv2d(24, 16, kernel_size=3, padding=1),
            _gn(16),
            nn.GELU(),
        )
        self.head = DualOutputHead(16, dt=dt)

    def forward(self, x_in: torch.Tensor, return_attn: bool = False) -> Dict[str, object]:
        y_norm = x_in[:, 0]
        B, _, nt, nx = x_in.shape
        pad_t = (self.patch_t - (nt % self.patch_t)) % self.patch_t
        pad_x = (self.patch_x - (nx % self.patch_x)) % self.patch_x
        x_pad = F.pad(x_in, (0, pad_x, 0, pad_t), mode="reflect") if (pad_t > 0 or pad_x > 0) else x_in

        tok_map = self.patch_embed(x_pad)
        H, W = tok_map.shape[2], tok_map.shape[3]
        tokens = tok_map.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(H, W, self.dim, tokens.device, tokens.dtype)
        tokens = tokens + pos

        attn_maps: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, aw = blk(tokens, return_attn=return_attn)
            if return_attn and aw is not None:
                attn_maps.append(aw)
        tokens = self.norm_out(tokens)
        grid = tokens.transpose(1, 2).reshape(B, self.dim, H, W)

        feat_wave = self.dec_wave(grid)[:, :, :nt, :nx]
        feat_q = F.interpolate(self.dec_q(grid), size=(nt, nx), mode="bilinear", align_corners=False)
        out = self.head(feat_wave, feat_q, y_norm)
        if return_attn:
            out["attn_maps"] = attn_maps  # type: ignore[assignment]
            out["token_grid"] = (H, W)  # type: ignore[assignment]
        return out  # type: ignore[return-value]


# ============================================================================
# Model 4: M4_HybridConvTrans (~265k params) — High-Res Conv Skips + Full-Global 2D Transformer
# ============================================================================

class M4HybridConvTrans(nn.Module):
    def __init__(
        self,
        in_ch: int = 8,
        chs: Tuple[int, int, int] = (14, 22, 32),
        dim: int = 64,
        depth: int = 4,
        n_heads: int = 4,
        mlp_ratio: float = 2.5,
        dt: float = 0.004,
    ):
        super().__init__()
        self.arch_name = "M4_HybridConvTrans"
        c0, c1, c2 = chs
        self.dim = dim

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c0, kernel_size=3, padding=1),
            _gn(c0),
            nn.GELU(),
        )
        self.enc0 = ConvResBlock(c0, c0, dilation=1, use_se=False)
        self.down1 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.enc1 = ConvResBlock(c1, c1, dilation=1, use_se=False)
        self.down2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = ConvResBlock(c2, c2, dilation=1, use_se=False)
        self.down3 = nn.Conv2d(c2, dim, kernel_size=3, stride=2, padding=1)

        # 4 Full-Global 2D Self-Attention Transformer blocks (57%+ of total parameters)
        self.blocks = nn.ModuleList(
            [GlobalTransformerBlock(dim=dim, n_heads=n_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(dim)

        self.up2 = nn.Conv2d(dim + c2, c2, kernel_size=1)
        self.dec2 = ConvResBlock(c2, c2, dilation=1, use_se=False)
        self.up1 = nn.Conv2d(c2 + c1, c1, kernel_size=1)
        self.dec1 = ConvResBlock(c1, c1, dilation=1, use_se=False)
        self.up0 = nn.Conv2d(c1 + c0, c0, kernel_size=1)
        self.dec0 = ConvResBlock(c0, c0, dilation=1, use_se=False)

        self.q_fuse = nn.Sequential(
            nn.Conv2d(dim + c1 + c0, c0, kernel_size=3, padding=1),
            _gn(c0),
            nn.GELU(),
        )
        self.head = DualOutputHead(c0, dt=dt)

    def forward(self, x_in: torch.Tensor, return_attn: bool = False) -> Dict[str, object]:
        y_norm = x_in[:, 0]
        B, _, nt, nx = x_in.shape

        e0 = self.enc0(self.stem(x_in))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.down3(e2)

        H, W = e3.shape[2], e3.shape[3]
        tokens = e3.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(H, W, self.dim, tokens.device, tokens.dtype)
        tokens = tokens + pos

        attn_maps: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, aw = blk(tokens, return_attn=return_attn)
            if return_attn and aw is not None:
                attn_maps.append(aw)
        tokens = self.norm_out(tokens)
        g = tokens.transpose(1, 2).reshape(B, self.dim, H, W)

        d2 = F.interpolate(g, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([d2, e2], dim=1)))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([d1, e1], dim=1)))
        d0 = F.interpolate(d1, size=(nt, nx), mode="bilinear", align_corners=False)
        d0 = self.dec0(self.up0(torch.cat([d0, e0], dim=1)))

        g_up = F.interpolate(g, size=(nt, nx), mode="bilinear", align_corners=False)
        d1_up = F.interpolate(d1, size=(nt, nx), mode="bilinear", align_corners=False)
        feat_q = self.q_fuse(torch.cat([d0, d1_up, g_up], dim=1))
        out = self.head(d0, feat_q, y_norm)
        if return_attn:
            out["attn_maps"] = attn_maps  # type: ignore[assignment]
            out["token_grid"] = (H, W)  # type: ignore[assignment]
        return out  # type: ignore[return-value]


def build_model(arch_name: str, in_ch: int = 8, dt: float = 0.004) -> nn.Module:
    if arch_name == "M1_LocalCNN":
        return M1LocalCNN(in_ch=in_ch, c_stem=16, c_mid=47, n_blocks=6, dt=dt)
    if arch_name == "M2_MultiScaleUNet":
        return M2MultiScaleUNet(in_ch=in_ch, chs=(14, 24, 36, 50), dt=dt)
    if arch_name == "M3_PureGlobalViT":
        return M3PureGlobalViT(in_ch=in_ch, dim=68, depth=4, n_heads=4, mlp_ratio=2.5, patch_t=8, patch_x=8, dt=dt)
    if arch_name == "M4_HybridConvTrans":
        return M4HybridConvTrans(in_ch=in_ch, chs=(14, 22, 32), dim=64, depth=4, n_heads=4, mlp_ratio=2.5, dt=dt)
    raise ValueError(f"Unknown architecture: {arch_name}")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
