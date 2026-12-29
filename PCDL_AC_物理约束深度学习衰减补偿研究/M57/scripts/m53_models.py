"""M5.3 Physical-Time & Signed Relative Delta-t Attention Bypass Models (~263.3k params).

Extends M5.2's full 6-conv-bottleneck ResUNet (chs=14,24,36,48) + 32-dim 4-head bypass with:
1. Physical traveltime channel calibration: channel 6 = (t_start + i*dt) / 1.020 s (identical to
   linspace(0,1,256) on standard 0..1.024 s window, physically calibrated on shifted/varied durations).
2. Absolute physical-time + lateral multi-scale Fourier token injection (`abs_pos_proj`, 512 params, zero-init).
3. Signed relative physical-time & lateral distance per-head attention bias (`rel_bias_mlp`, 148 params, zero-init):
   features = [dt_sec (signed!), |dt_sec|, |dx_rel|, sqrt(dt_sec^2 + dx_rel^2 + 1e-6)], strictly shift-invariant
   to t_start and supporting arbitrary (nt, nx, dt, t_start).

Total params:
- M53_QOnly_PhysTime_G     : 263,274 (+0.10% vs 263k)
- M53_ZeroGate_PhysTime_G  : 263,322 (+0.12% vs 263k)
- M53_ZeroGate_PhysTime_L  : 263,322 (+0.12% vs 263k, bitwise-identical init to ZeroGate_PhysTime_G)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from m53_config import ensure_baseline_on_syspath

ensure_baseline_on_syspath()
from models_jointq import (  # type: ignore  # noqa: E402
    BETA_MAX,
    BETA_MIN,
    ConvResBlock,
    DualOutputHead,
    M2MultiScaleUNet,
    _gn,
    count_parameters,
)
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402

TIME_FOURIER_FREQS_HZ: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
LAT_FOURIER_FREQS: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
T_REF_SCALE_S: float = 1.020


def compute_phystime_multiband_features_torch(
    y_norm: torch.Tensor,
    dt: float = 0.004,
    t_start_s: float = 0.0,
    include_spectral: bool = True,
    t_ref_scale_s: float = T_REF_SCALE_S,
) -> torch.Tensor:
    """Shared 8-ch input with channel 6 calibrated in physical seconds: (t_start_s + i*dt) / 1.020.

    On standard (nt=256, dt=0.004, t_start_s=0.0), channel 6 equals linspace(0, 1, 256) to < 1e-7.
    On shorter/longer/shifted windows, channel 6 preserves true physical two-way traveltime scale.
    """
    x_in = compute_multiband_features_torch(y_norm, dt=dt, include_spectral=include_spectral)
    B, _, nt, nx = x_in.shape
    t_phys = (float(t_start_s) + torch.arange(nt, device=x_in.device, dtype=torch.float32) * float(dt)) / float(t_ref_scale_s)
    x_out = x_in.clone()
    x_out[:, -2, :, :] = t_phys.to(x_in.dtype).view(1, nt, 1).expand(B, nt, nx)
    return x_out


def build_2d_attn_mask(
    h: int,
    w: int,
    scope: str = "global",
    radius_t: int = 2,
    radius_x: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    n = int(h) * int(w)
    if scope == "global":
        mask = torch.ones((n, n), dtype=torch.bool, device=device)
    elif scope == "local":
        t_idx = torch.arange(h, device=device).repeat_interleave(w)
        x_idx = torch.arange(w, device=device).repeat(h)
        dt_i = torch.abs(t_idx[:, None] - t_idx[None, :])
        dx_i = torch.abs(x_idx[:, None] - x_idx[None, :])
        mask = (dt_i <= int(radius_t)) & (dx_i <= int(radius_x))
    else:
        raise ValueError(f"Unknown attn_scope: {scope!r}")
    return mask.unsqueeze(0).unsqueeze(0)


def build_phystime_token_fourier(
    h: int,
    w: int,
    dt: float,
    t_start_s: float,
    stride_t: float = 8.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic (1, H*W, 16) physical-time & lateral Fourier embedding for bottleneck tokens."""
    t_row = float(t_start_s) + (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (float(stride_t) * float(dt))
    x_col = ((torch.arange(w, device=device, dtype=torch.float32) + 0.5) / max(float(w), 1.0)) * 2.0 - 1.0
    t_grid = t_row.repeat_interleave(w)  # (N,)
    x_grid = x_col.repeat(h)             # (N,)

    feats = []
    for f in TIME_FOURIER_FREQS_HZ:
        ang = 2.0 * math.pi * float(f) * t_grid
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))
    for fx in LAT_FOURIER_FREQS:
        ang = math.pi * float(fx) * x_grid
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))
    return torch.stack(feats, dim=-1).unsqueeze(0).to(dtype)  # (1, N, 16)


def build_phystime_rel_geom(
    h: int,
    w: int,
    dt: float,
    stride_t: float = 8.0,
    stride_x: float = 8.0,
    x_ref_traces: float = 128.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact shift-invariant (H*W, H*W, 4) relative physical-time & lateral geometry tensor.

    Features per (q, k): [dt_sec (k - q, signed!), |dt_sec|, |dx_rel|, sqrt(dt_sec^2 + dx_rel^2 + 1e-6)].
    Strictly invariant to t_start_s.
    """
    t_row = torch.arange(h, device=device, dtype=torch.float32) * (float(stride_t) * float(dt))
    x_col = torch.arange(w, device=device, dtype=torch.float32) * (float(stride_x) / float(x_ref_traces))
    t_tok = t_row.repeat_interleave(w)  # (N,)
    x_tok = x_col.repeat(h)             # (N,)

    dt_signed = t_tok[None, :] - t_tok[:, None]  # (N_q, N_k): negative = looking UP to shallower ref
    dt_abs = torch.abs(dt_signed)
    dx_abs = torch.abs(x_tok[None, :] - x_tok[:, None])
    r_dist = torch.sqrt(dt_signed * dt_signed + dx_abs * dx_abs + 1e-6)
    return torch.stack([dt_signed, dt_abs, dx_abs, r_dist], dim=-1)  # (N, N, 4)


class PhysTimeMaskedTransformerBlock(nn.Module):
    """Unified fp32 explicit-mask Transformer block accepting continuous physical relative attention bias."""

    def __init__(self, dim: int = 32, n_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.d_head = self.dim // self.n_heads

        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.q_norm = nn.LayerNorm(self.d_head)
        self.k_norm = nn.LayerNorm(self.d_head)
        self.proj = nn.Linear(self.dim, self.dim)

        self.norm2 = nn.LayerNorm(self.dim)
        hidden = int(round(self.dim * float(mlp_ratio)))
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rel_bias: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)

        scale = 1.0 / math.sqrt(float(self.d_head))
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        if rel_bias is not None:
            scores = scores + rel_bias.float()
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights.to(v.dtype), v)

        out = out.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x, (attn_weights if return_attn else None)


class PhysTimeBottleneckAttnBypass(nn.Module):
    """Projected pure-residual bypass augmented with zero-init physical time Fourier & signed Delta-t bias."""

    def __init__(
        self,
        c_in: int = 48,
        d_attn: int = 32,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        attn_scope: str = "global",
        local_radius_t: int = 2,
        local_radius_x: int = 2,
        dt: float = 0.004,
        rel_bias_hidden: int = 16,
        x_ref_traces: float = 128.0,
    ):
        super().__init__()
        if attn_scope not in ("global", "local"):
            raise ValueError(f"Unsupported attn_scope: {attn_scope}")
        self.c_in = int(c_in)
        self.d_attn = int(d_attn)
        self.n_heads = int(n_heads)
        self.attn_scope = attn_scope
        self.local_radius_t = int(local_radius_t)
        self.local_radius_x = int(local_radius_x)
        self.dt = float(dt)
        self.x_ref_traces = float(x_ref_traces)

        self.proj_in = nn.Conv2d(self.c_in, self.d_attn, kernel_size=1)
        self.attn_block = PhysTimeMaskedTransformerBlock(dim=self.d_attn, n_heads=n_heads, mlp_ratio=mlp_ratio)
        self.proj_out = nn.Conv2d(self.d_attn, self.c_in, kernel_size=1)

        # Physical-time encoding modules (registered AFTER core bypass; zero-init output layers => step-0 == M5.2)
        self.abs_pos_proj = nn.Linear(16, self.d_attn, bias=False)
        nn.init.zeros_(self.abs_pos_proj.weight)

        self.rel_bias_mlp = nn.Sequential(
            nn.Linear(4, int(rel_bias_hidden)),
            nn.GELU(),
            nn.Linear(int(rel_bias_hidden), self.n_heads),
        )
        nn.init.zeros_(self.rel_bias_mlp[-1].weight)
        nn.init.zeros_(self.rel_bias_mlp[-1].bias)

        self._mask_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}
        self._rel_geom_cache: Dict[Tuple[int, int, float, str], torch.Tensor] = {}
        self._abs_pos_cache: Dict[Tuple[int, int, float, float, str], torch.Tensor] = {}

    def get_attn_mask(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (int(h), int(w), str(device))
        cached = self._mask_cache.get(key)
        if cached is None:
            cached = build_2d_attn_mask(h, w, self.attn_scope, self.local_radius_t, self.local_radius_x, device=device)
            self._mask_cache[key] = cached
        return cached

    def get_rel_geom(self, h: int, w: int, stride_t: float, device: torch.device) -> torch.Tensor:
        key = (int(h), int(w), round(float(stride_t), 4), str(device))
        cached = self._rel_geom_cache.get(key)
        if cached is None:
            cached = build_phystime_rel_geom(
                h, w, dt=self.dt, stride_t=stride_t, stride_x=8.0, x_ref_traces=self.x_ref_traces, device=device
            )
            self._rel_geom_cache[key] = cached
        return cached

    def get_abs_pos(self, h: int, w: int, t_start_s: float, stride_t: float, device: torch.device) -> torch.Tensor:
        key = (int(h), int(w), round(float(t_start_s), 5), round(float(stride_t), 4), str(device))
        cached = self._abs_pos_cache.get(key)
        if cached is None:
            cached = build_phystime_token_fourier(h, w, dt=self.dt, t_start_s=t_start_s, stride_t=stride_t, device=device, dtype=torch.float32)
            self._abs_pos_cache[key] = cached
        return cached

    def forward(
        self,
        b: torch.Tensor,
        nt_in: int,
        t_start_s: float = 0.0,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[int, int], Dict[str, float]]:
        B, _, H, W = b.shape
        stride_t = float(nt_in) / max(float(H), 1.0)
        h = self.proj_in(b)
        tokens = h.flatten(2).transpose(1, 2)  # (B, N, d_attn)

        pos_f = self.get_abs_pos(H, W, t_start_s=t_start_s, stride_t=stride_t, device=tokens.device).to(tokens.dtype)
        pos_emb = self.abs_pos_proj(pos_f)
        tokens_pos = tokens + pos_emb

        rel_geom = self.get_rel_geom(H, W, stride_t=stride_t, device=tokens.device)  # (N, N, 4) fp32
        rel_bias = self.rel_bias_mlp(rel_geom.to(self.rel_bias_mlp[0].weight.dtype)).permute(2, 0, 1).unsqueeze(0)  # (1, H_heads, N, N)
        mask = self.get_attn_mask(H, W, tokens.device)

        z_tok, attn_weights = self.attn_block(tokens_pos, attn_mask=mask, rel_bias=rel_bias, return_attn=return_attn)
        delta_tok = z_tok - tokens_pos
        delta_map = delta_tok.transpose(1, 2).reshape(B, self.d_attn, H, W)
        delta_b = self.proj_out(delta_map)

        diag: Dict[str, float] = {}
        if return_attn:
            tok_norm = float(tokens.detach().float().norm().item())
            pos_norm = float(pos_emb.detach().float().norm().item()) * math.sqrt(float(B))
            rb_f = rel_bias.detach().float()
            diag = {
                "abs_pos_over_tok_norm": pos_norm / max(tok_norm, 1e-12),
                "rel_bias_abs_mean": float(rb_f.abs().mean().item()),
                "rel_bias_abs_max": float(rb_f.abs().max().item()),
                "rel_bias_std": float(rb_f.std().item()),
            }
        return delta_b, attn_weights, (H, W), diag


class M53PhysTimeAttnUNet(nn.Module):
    """M5.2 Decoupled Bottleneck Attention UNet augmented with Physical Traveltime & Signed Delta-t Bias."""

    def __init__(
        self,
        in_ch: int = 8,
        chs: Tuple[int, int, int, int] = (14, 24, 36, 48),
        dt: float = 0.004,
        routing_mode: str = "zero_gate",
        attn_scope: str = "global",
        d_attn: int = 32,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        local_radius_t: int = 2,
        local_radius_x: int = 2,
    ):
        super().__init__()
        if routing_mode not in ("q_only", "zero_gate"):
            raise ValueError(f"Unsupported routing_mode: {routing_mode}")
        if attn_scope not in ("global", "local"):
            raise ValueError(f"Unsupported attn_scope: {attn_scope}")

        self.routing_mode = routing_mode
        self.detach_q_decoder = False
        self.attn_scope = attn_scope
        self.dt = float(dt)
        mode_tag = "QOnly" if routing_mode == "q_only" else "ZeroGate"
        scope_tag = "G" if attn_scope == "global" else "L"
        self.arch_name = f"M53_{mode_tag}_PhysTime_{scope_tag}"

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

        self.attn_bypass = PhysTimeBottleneckAttnBypass(
            c_in=c3, d_attn=d_attn, n_heads=n_heads, mlp_ratio=mlp_ratio,
            attn_scope=attn_scope, local_radius_t=local_radius_t, local_radius_x=local_radius_x, dt=dt,
        )

        if self.routing_mode == "zero_gate":
            self.wave_gate = nn.Parameter(torch.zeros(1, c3, 1, 1))
        else:
            self.register_parameter("wave_gate", None)

    def forward(
        self,
        x_in: torch.Tensor,
        t_start_s: float = 0.0,
        return_attn: bool = False,
    ) -> Dict[str, object]:
        y_norm = x_in[:, 0]
        nt, nx = y_norm.shape[1], y_norm.shape[2]

        e0 = self.enc0(self.stem(x_in))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.enc3(self.down3(e2))

        b = self.bot2(self.bot1(e3))
        if hasattr(self,"grid_affine"):
            # One shared network; only 96 gain/bias coefficients per time grid.
            group = int(nt != 256 or t_start_s != 0.)
            gain, bias = self.grid_affine[group].to(b.dtype).unbind(0)
            b = b * (1 + gain) + bias
        delta_b, attn_w, token_grid, pt_diag = self.attn_bypass(
            b, nt_in=nt, t_start_s=t_start_s, return_attn=return_attn
        )

        if self.routing_mode == "q_only":
            b_wave = b
            b_q = b + delta_b
        else:
            assert self.wave_gate is not None
            b_wave = b + torch.tanh(self.wave_gate) * delta_b
            b_q = b + delta_b

        d2 = F.interpolate(b_wave, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([d2, e2], dim=1)))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([d1, e1], dim=1)))
        d0 = F.interpolate(d1, size=(nt, nx), mode="bilinear", align_corners=False)
        d0 = self.dec0(self.up0(torch.cat([d0, e0], dim=1)))

        b_q_up = F.interpolate(b_q, size=(nt, nx), mode="bilinear", align_corners=False)
        # Optional ablation cuts just the decoder path. The encoder stays shared.
        q_decoder = d0.detach() if self.detach_q_decoder else d0
        feat_q = self.q_fuse(torch.cat([q_decoder, b_q_up], dim=1))
        if hasattr(self, "wave_clock"):
            # Branch-specific time codes. Keep absolute time out of the shared stem.
            u = torch.linspace(0,1,nt,device=d0.device).view(1,1,nt,1)
            duration = (nt-1)*self.dt
            start = torch.full_like(u,float(t_start_s))
            wave_code = torch.cat([u,u*(1-u),torch.full_like(u,duration/1.020-1)],dim=1)
            q_code = torch.cat([(start+u*duration)/1.020,start/1.020,u],dim=1)
            d0 = d0 + self.wave_clock(wave_code)
            feat_q = feat_q + self.q_clock(q_code)
        out = self.head(d0, feat_q, y_norm)
        out["tstar_window_hat"] = out["tstar_hat"]
        if t_start_s:
            if hasattr(self,"prefix_head"):
                # Estimate the path-averaged beta before the first sample per trace.
                context = torch.cat([feat_q[:,:,:16].mean(2),feat_q.mean(2)],dim=1)
                prefix_beta = 0.4 + 5.6*torch.sigmoid(self.prefix_head(context).float())
            else:
                prefix_beta = out["beta_hat"][:, :1].float()
            out["tstar_hat"] = out["tstar_window_hat"] + float(t_start_s)*prefix_beta/100
        if return_attn:
            out["attn_maps"] = [attn_w] if attn_w is not None else []  # type: ignore[assignment]
            out["token_grid"] = token_grid  # type: ignore[assignment]
            b_norm = float(b.detach().float().norm().item())
            d_norm = float(delta_b.detach().float().norm().item())
            out["delta_b_over_b_norm"] = d_norm / max(b_norm, 1e-12)  # type: ignore[assignment]
            out["phystime_diag"] = pt_diag  # type: ignore[assignment]
            if self.wave_gate is not None:
                g = torch.tanh(self.wave_gate.detach().float()).view(-1)
                out["wave_gate_abs_mean"] = float(g.abs().mean().item())  # type: ignore[assignment]
                out["wave_gate_abs_max"] = float(g.abs().max().item())  # type: ignore[assignment]
        return out  # type: ignore[return-value]


def build_m53_model(arch_name: str, in_ch: int = 8, dt: float = 0.004) -> nn.Module:
    if arch_name == "M2_MultiScaleUNet":
        return M2MultiScaleUNet(in_ch=in_ch, chs=(14, 24, 36, 50), dt=dt)
    spec_map = {
        "M57": ("q_only", "global"),
        "M55_A": ("q_only", "global"),
        "M55_F": ("q_only", "global"),
        "M56_F75": ("q_only", "global"),
        "M56_F90": ("q_only", "global"),
        "M56_N75": ("q_only", "global"),
        "M54_QTime_G": ("q_only", "global"),
        "M54_QTime_L": ("q_only", "local"),
        "M53_QOnly_PhysTime_G": ("q_only", "global"),
        "M53_QOnly_PhysTime_G_StopDecoder": ("q_only", "global"),
        "M53_ZeroGate_PhysTime_G": ("zero_gate", "global"),
        "M53_ZeroGate_PhysTime_L": ("zero_gate", "local"),
    }
    if arch_name not in spec_map:
        raise ValueError(f"Unknown M5.3 architecture: {arch_name!r}")
    rm, sc = spec_map[arch_name]
    model = M53PhysTimeAttnUNet(
        in_ch=in_ch, chs=(14, 24, 36, 48), dt=dt, routing_mode=rm, attn_scope=sc,
        d_attn=32, n_heads=4, mlp_ratio=2.0, local_radius_t=2, local_radius_x=2,
    )
    model.detach_q_decoder = arch_name.endswith("_StopDecoder")
    model.arch_name = arch_name
    if arch_name in ("M57","M55_F","M56_F75","M56_F90","M56_N75"):
        def clock():
            m=nn.Sequential(nn.Conv2d(3,8,1),nn.GELU(),nn.Conv2d(8,14,1))
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
            return m
        model.wave_clock=clock()
        model.q_clock=clock()
        model.prefix_head=nn.Sequential(nn.Conv1d(28,12,3,padding=1),nn.GELU(),nn.Conv1d(12,1,1))
        nn.init.zeros_(model.prefix_head[-1].weight)
        nn.init.constant_(model.prefix_head[-1].bias, math.log(1.27/4.33))
        if arch_name=="M56_N75":
            del model.prefix_head
    if arch_name=="M57":
        model.grid_affine=nn.Parameter(torch.zeros(2,2,48,1,1))
    return model


def state_dict_sha256(model: nn.Module, exclude_keys: Optional[Tuple[str, ...]] = None) -> str:
    excl = set(exclude_keys or ())
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        if k in excl:
            continue
        h.update(k.encode("utf-8"))
        arr = v.detach().cpu().contiguous().numpy()
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def export_m53_param_tables(out_json: Path, out_csv: Path, in_ch: int = 8, dt: float = 0.004) -> Dict[str, object]:
    archs = ["M2_MultiScaleUNet", "M53_QOnly_PhysTime_G", "M53_ZeroGate_PhysTime_G", "M53_ZeroGate_PhysTime_L"]
    payload: Dict[str, object] = {"models": {}, "phystime_accounting": {}}
    rows_csv: List[Dict[str, object]] = []
    for a in archs:
        m = build_m53_model(a, in_ch=in_ch, dt=dt)
        layers, total = [], 0
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            n = int(p.numel())
            total += n
            layers.append({"name": name, "shape": list(p.shape), "numel": n})
            rows_csv.append({"arch_name": a, "layer_name": name, "shape": "x".join(str(x) for x in p.shape), "numel": n})
        payload["models"][a] = {"total_trainable_params": total, "layers": layers}  # type: ignore[index]

    mg = build_m53_model("M53_ZeroGate_PhysTime_G", in_ch=in_ch, dt=dt)
    abs_p = int(sum(p.numel() for p in mg.attn_bypass.abs_pos_proj.parameters()))
    rel_p = int(sum(p.numel() for p in mg.attn_bypass.rel_bias_mlp.parameters()))
    payload["phystime_accounting"] = {
        "m2_total": count_parameters(build_m53_model("M2_MultiScaleUNet", in_ch=in_ch, dt=dt)),
        "abs_pos_proj_params": abs_p,
        "rel_bias_mlp_params": rel_p,
        "phystime_added_total": abs_p + rel_p,
        "qonly_phystime_total": count_parameters(build_m53_model("M53_QOnly_PhysTime_G", in_ch=in_ch, dt=dt)),
        "zerogate_phystime_total": count_parameters(mg),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arch_name", "layer_name", "shape", "numel"])
        w.writeheader()
        w.writerows(rows_csv)
    return payload
