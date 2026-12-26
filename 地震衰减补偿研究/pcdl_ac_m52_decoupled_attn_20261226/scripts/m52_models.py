"""M5.2 Decoupled Bottleneck Attention Bypass Models (~263k +/- 1% Parameter Parity).

Preserves ALL 6 bottleneck 3x3 dilated/regular convolutions (`enc3`, `bot1(dilation=2)`, `bot2(dilation=4)`)
and all SE blocks from M2_MultiScaleUNet by slimming only `c3: 50 -> 48` (250,982 backbone params) and adding
a unified projected Transformer bypass (`48 -> 32 -> MaskedGlobalTransformerBlock(dim=32, heads=4, mlp=64) -> 48`,
11,632 params) operating on pure residual token increments (`delta_tok = z_tok - tokens`):

- M52_QOnly_G / M52_QOnly_L         (262,614 params, -0.15% vs 263k): b_wave = b (100% conv), b_q = b + delta_b
- M52_SharedParallel_G / _L         (262,614 params, -0.15% vs 263k): b_wave = b + delta_b,   b_q = b + delta_b
- M52_ZeroGate_G / M52_ZeroGate_L   (262,662 params, -0.13% vs 263k): b_wave = b + tanh(alpha)*delta_b (alpha_0=0),
                                                                       b_q = b + delta_b
- M2_MultiScaleUNet                 (262,726 params, -0.10% vs 263k): exact frozen baseline (chs=14,24,36,50)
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

from m52_config import ensure_baseline_on_syspath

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


def build_2d_attn_mask(
    h: int,
    w: int,
    scope: str = "global",
    radius_t: int = 2,
    radius_x: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Explicit (1, 1, H*W, H*W) boolean attention mask under time-major, trace-minor C-order."""
    n = int(h) * int(w)
    if scope == "global":
        mask = torch.ones((n, n), dtype=torch.bool, device=device)
    elif scope == "local":
        t_idx = torch.arange(h, device=device).repeat_interleave(w)
        x_idx = torch.arange(w, device=device).repeat(h)
        dt = torch.abs(t_idx[:, None] - t_idx[None, :])
        dx = torch.abs(x_idx[:, None] - x_idx[None, :])
        mask = (dt <= int(radius_t)) & (dx <= int(radius_x))
    else:
        raise ValueError(f"Unknown attn_scope: {scope!r} (expected 'global' or 'local')")
    return mask.unsqueeze(0).unsqueeze(0)


class MaskedGlobalTransformerBlock(nn.Module):
    """Unified fp32 explicit-mask Transformer block with QK-Norm & Pre-Norm residuals."""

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
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask.float()
        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights.to(v.dtype), v)

        out = out.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x, (attn_weights if return_attn else None)


class BottleneckAttnBypass(nn.Module):
    """Projected pure-residual Transformer bypass: c_in -> d_attn -> (Attn(h) - h) -> c_in."""

    def __init__(
        self,
        c_in: int = 48,
        d_attn: int = 32,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        attn_scope: str = "global",
        local_radius_t: int = 2,
        local_radius_x: int = 2,
    ):
        super().__init__()
        if attn_scope not in ("global", "local"):
            raise ValueError(f"Unsupported attn_scope: {attn_scope}")
        self.c_in = int(c_in)
        self.d_attn = int(d_attn)
        self.attn_scope = attn_scope
        self.local_radius_t = int(local_radius_t)
        self.local_radius_x = int(local_radius_x)

        self.proj_in = nn.Conv2d(self.c_in, self.d_attn, kernel_size=1)
        self.attn_block = MaskedGlobalTransformerBlock(
            dim=self.d_attn, n_heads=n_heads, mlp_ratio=mlp_ratio
        )
        self.proj_out = nn.Conv2d(self.d_attn, self.c_in, kernel_size=1)
        self._mask_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def get_attn_mask(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (int(h), int(w), str(device))
        cached = self._mask_cache.get(key)
        if cached is None:
            cached = build_2d_attn_mask(
                h=h,
                w=w,
                scope=self.attn_scope,
                radius_t=self.local_radius_t,
                radius_x=self.local_radius_x,
                device=device,
            )
            self._mask_cache[key] = cached
        return cached

    def forward(
        self, b: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[int, int]]:
        B, _, H, W = b.shape
        h = self.proj_in(b)
        tokens = h.flatten(2).transpose(1, 2)
        mask = self.get_attn_mask(H, W, tokens.device)
        z_tok, attn_weights = self.attn_block(tokens, attn_mask=mask, return_attn=return_attn)
        # Pure Transformer+MLP increment (strips redundant identity copy already carried by b)
        delta_tok = z_tok - tokens
        delta_map = delta_tok.transpose(1, 2).reshape(B, self.d_attn, H, W)
        delta_b = self.proj_out(delta_map)
        return delta_b, attn_weights, (H, W)


class M52DecoupledAttnUNet(nn.Module):
    """Full 6-conv-bottleneck ResUNet (chs=14,24,36,48) + Decoupled Bottleneck Attention Bypass."""

    def __init__(
        self,
        in_ch: int = 8,
        chs: Tuple[int, int, int, int] = (14, 24, 36, 48),
        dt: float = 0.004,
        routing_mode: str = "q_only",
        attn_scope: str = "global",
        d_attn: int = 32,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        local_radius_t: int = 2,
        local_radius_x: int = 2,
    ):
        super().__init__()
        if routing_mode not in ("q_only", "zero_gate", "shared_parallel"):
            raise ValueError(f"Unsupported routing_mode: {routing_mode}")
        if attn_scope not in ("global", "local"):
            raise ValueError(f"Unsupported attn_scope: {attn_scope}")

        self.routing_mode = routing_mode
        self.attn_scope = attn_scope
        mode_tag = {
            "q_only": "QOnly",
            "zero_gate": "ZeroGate",
            "shared_parallel": "SharedParallel",
        }[routing_mode]
        scope_tag = "G" if attn_scope == "global" else "L"
        self.arch_name = f"M52_{mode_tag}_{scope_tag}"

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

        # Preserve BOTH full dilated ConvResBlocks (zero conv layers deleted)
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

        # Unified bypass registered in identical order across all M5.2 variants
        self.attn_bypass = BottleneckAttnBypass(
            c_in=c3,
            d_attn=d_attn,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            attn_scope=attn_scope,
            local_radius_t=local_radius_t,
            local_radius_x=local_radius_x,
        )

        # Registered LAST with deterministic zero init (consumes zero RNG draws)
        if self.routing_mode == "zero_gate":
            self.wave_gate = nn.Parameter(torch.zeros(1, c3, 1, 1))
        else:
            self.register_parameter("wave_gate", None)

    def forward(self, x_in: torch.Tensor, return_attn: bool = False) -> Dict[str, object]:
        y_norm = x_in[:, 0]
        nt, nx = y_norm.shape[1], y_norm.shape[2]

        e0 = self.enc0(self.stem(x_in))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.enc3(self.down3(e2))

        b = self.bot2(self.bot1(e3))
        delta_b, attn_w, token_grid = self.attn_bypass(b, return_attn=return_attn)

        if self.routing_mode == "q_only":
            b_wave = b
            b_q = b + delta_b
        elif self.routing_mode == "zero_gate":
            assert self.wave_gate is not None
            b_wave = b + torch.tanh(self.wave_gate) * delta_b
            b_q = b + delta_b
        else:  # shared_parallel
            b_wave = b + delta_b
            b_q = b + delta_b

        d2 = F.interpolate(b_wave, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([d2, e2], dim=1)))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([d1, e1], dim=1)))
        d0 = F.interpolate(d1, size=(nt, nx), mode="bilinear", align_corners=False)
        d0 = self.dec0(self.up0(torch.cat([d0, e0], dim=1)))

        b_q_up = F.interpolate(b_q, size=(nt, nx), mode="bilinear", align_corners=False)
        feat_q = self.q_fuse(torch.cat([d0, b_q_up], dim=1))
        out = self.head(d0, feat_q, y_norm)
        if return_attn:
            out["attn_maps"] = [attn_w] if attn_w is not None else []  # type: ignore[assignment]
            out["token_grid"] = token_grid  # type: ignore[assignment]
            b_norm = float(b.detach().float().norm().item())
            d_norm = float(delta_b.detach().float().norm().item())
            out["delta_b_over_b_norm"] = d_norm / max(b_norm, 1e-12)  # type: ignore[assignment]
            if self.wave_gate is not None:
                g = torch.tanh(self.wave_gate.detach().float()).view(-1)
                out["wave_gate_abs_mean"] = float(g.abs().mean().item())  # type: ignore[assignment]
                out["wave_gate_abs_max"] = float(g.abs().max().item())  # type: ignore[assignment]
        return out  # type: ignore[return-value]


ARCH_ALIASES: Dict[str, str] = {
    "M2": "M2_MultiScaleUNet",
    "M2_MultiScaleUNet": "M2_MultiScaleUNet",
    "M52_QOnly_G": "M52_QOnly_G",
    "M52_QOnly_L": "M52_QOnly_L",
    "M52_ZeroGate_G": "M52_ZeroGate_G",
    "M52_ZeroGate_L": "M52_ZeroGate_L",
    "M52_SharedParallel_G": "M52_SharedParallel_G",
    "M52_SharedParallel_L": "M52_SharedParallel_L",
}


def canonical_arch_name(name: str) -> str:
    if name not in ARCH_ALIASES:
        raise ValueError(f"Unknown M5.2 architecture name: {name!r}")
    return ARCH_ALIASES[name]


def build_m52_model(arch_name: str, in_ch: int = 8, dt: float = 0.004) -> nn.Module:
    cname = canonical_arch_name(arch_name)
    if cname == "M2_MultiScaleUNet":
        return M2MultiScaleUNet(in_ch=in_ch, chs=(14, 24, 36, 50), dt=dt)

    spec_map = {
        "M52_QOnly_G": ("q_only", "global"),
        "M52_QOnly_L": ("q_only", "local"),
        "M52_ZeroGate_G": ("zero_gate", "global"),
        "M52_ZeroGate_L": ("zero_gate", "local"),
        "M52_SharedParallel_G": ("shared_parallel", "global"),
        "M52_SharedParallel_L": ("shared_parallel", "local"),
    }
    routing_mode, attn_scope = spec_map[cname]
    return M52DecoupledAttnUNet(
        in_ch=in_ch,
        chs=(14, 24, 36, 48),
        dt=dt,
        routing_mode=routing_mode,
        attn_scope=attn_scope,
        d_attn=32,
        n_heads=4,
        mlp_ratio=2.0,
        local_radius_t=2,
        local_radius_x=2,
    )


def state_dict_sha256(model: nn.Module, exclude_keys: Optional[Tuple[str, ...]] = None) -> str:
    """Deterministic SHA-256 fingerprint of a model's parameter names, shapes, and float32 bytes."""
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


def summarize_layer_parameters(model: nn.Module) -> Dict[str, object]:
    layers: List[Dict[str, object]] = []
    by_top_module: Dict[str, int] = {}
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = int(p.numel())
        total += n
        top = name.split(".")[0]
        by_top_module[top] = by_top_module.get(top, 0) + n
        layers.append({"name": name, "shape": list(p.shape), "numel": n})
    return {
        "arch_name": getattr(model, "arch_name", type(model).__name__),
        "total_trainable_params": total,
        "by_top_module": by_top_module,
        "layers": layers,
    }


def export_all_layer_param_tables(
    out_json: Path,
    out_csv: Path,
    in_ch: int = 8,
    dt: float = 0.004,
) -> Dict[str, object]:
    arch_list = [
        "M2_MultiScaleUNet",
        "M52_QOnly_G",
        "M52_QOnly_L",
        "M52_ZeroGate_G",
        "M52_ZeroGate_L",
        "M52_SharedParallel_G",
        "M52_SharedParallel_L",
    ]
    payload: Dict[str, object] = {"models": {}, "bypass_accounting": {}}
    rows_csv: List[Dict[str, object]] = []
    for arch in arch_list:
        m = build_m52_model(arch, in_ch=in_ch, dt=dt)
        info = summarize_layer_parameters(m)
        payload["models"][arch] = info  # type: ignore[index]
        for lyr in info["layers"]:  # type: ignore[index]
            rows_csv.append({
                "arch_name": arch,
                "layer_name": lyr["name"],
                "shape": "x".join(str(x) for x in lyr["shape"]),
                "numel": lyr["numel"],
            })

    m2 = build_m52_model("M2_MultiScaleUNet", in_ch=in_ch, dt=dt)
    q_g = build_m52_model("M52_QOnly_G", in_ch=in_ch, dt=dt)
    zg_g = build_m52_model("M52_ZeroGate_G", in_ch=in_ch, dt=dt)
    bp = q_g.attn_bypass
    bypass_breakdown = {
        "proj_in": int(sum(p.numel() for p in bp.proj_in.parameters())),
        "attn_block": int(sum(p.numel() for p in bp.attn_block.parameters())),
        "proj_out": int(sum(p.numel() for p in bp.proj_out.parameters())),
    }
    bypass_total = sum(bypass_breakdown.values())
    conv_backbone = count_parameters(q_g) - bypass_total
    payload["bypass_accounting"] = {
        "m2_total": count_parameters(m2),
        "m52_conv_backbone_c3_48": conv_backbone,
        "bypass_total": bypass_total,
        "bypass_breakdown": bypass_breakdown,
        "m52_qonly_and_shared_total": count_parameters(q_g),
        "m52_zerogate_total": count_parameters(zg_g),
        "delta_qonly_minus_m2": count_parameters(q_g) - count_parameters(m2),
        "delta_zerogate_minus_m2": count_parameters(zg_g) - count_parameters(m2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["arch_name", "layer_name", "shape", "numel"])
        writer.writeheader()
        writer.writerows(rows_csv)
    return payload


__all__ = [
    "BETA_MIN",
    "BETA_MAX",
    "MaskedGlobalTransformerBlock",
    "BottleneckAttnBypass",
    "M52DecoupledAttnUNet",
    "build_2d_attn_mask",
    "canonical_arch_name",
    "build_m52_model",
    "count_parameters",
    "state_dict_sha256",
    "summarize_layer_parameters",
    "export_all_layer_param_tables",
]
