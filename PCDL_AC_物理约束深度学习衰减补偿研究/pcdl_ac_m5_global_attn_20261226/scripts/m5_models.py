"""M5 Controlled Bottleneck Attention Models (M5-G Global vs M5-L Local) + Baseline Builders.

Exact architectural delta relative to frozen M2_MultiScaleUNet (commit 1ed17fad, 262,726 params):
- Preserves (14, 24, 36, 50) channel hierarchy, 3 downsamplings, skips, decoder, q_fuse, DualOutputHead
  (beta_hat in [0.4, 6.0] => Q_hat in [16.67, 250.0]), bot1 (dilation=2), and bot2.conv1 + bot2.norm1 (dilation=4).
- Replaces ONLY bot2.conv2 (22,550 params) and bot2.norm2 (100 params) [removed = 22,650] with a single
  MaskedGlobalTransformerBlock(dim=50, n_heads=5, mlp_ratio=2.4) [added = 22,460; hidden=120, QK-Norm, Pre-Norm].
- Total trainable parameters for BOTH M5_GlobalAttnUNet (M5-G) and M5_LocalAttnUNet (M5-L) = 262,536
  (-0.18% vs 263,000 target, strictly within +/- 1%).
- Both M5-G and M5-L execute the IDENTICAL explicit-mask attention computation path (fp32 masked_fill -inf
  before softmax) and share identical parameter registration order for bitwise-identical seed initialization.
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

from m5_config import ensure_baseline_on_syspath

ensure_baseline_on_syspath()
from models_jointq import (  # type: ignore  # noqa: E402
    BETA_MAX,
    BETA_MIN,
    ConvResBlock,
    DualOutputHead,
    GlobalTransformerBlock,
    M2MultiScaleUNet,
    M4HybridConvTrans,
    SEBlock,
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
    """Build explicit (1, 1, H*W, H*W) boolean attention mask under time-major, trace-minor order.

    Token index k = t * W + x, matching `feat.flatten(2).transpose(1, 2)` for (B, C, H, W).
    - scope == "global": all True (every token attends to all H*W tokens).
    - scope == "local": True iff |t_k - t_q| <= radius_t AND |x_k - x_q| <= radius_x.
      Strictly truncated at boundaries (no wrap-around) and always includes self (diagonal True).
    """
    n = int(h) * int(w)
    if scope == "global":
        mask = torch.ones((n, n), dtype=torch.bool, device=device)
    elif scope == "local":
        t_idx = torch.arange(h, device=device).repeat_interleave(w)  # (N,)
        x_idx = torch.arange(w, device=device).repeat(h)             # (N,)
        dt = torch.abs(t_idx[:, None] - t_idx[None, :])
        dx = torch.abs(x_idx[:, None] - x_idx[None, :])
        mask = (dt <= int(radius_t)) & (dx <= int(radius_x))
    else:
        raise ValueError(f"Unknown attn_scope: {scope!r} (expected 'global' or 'local')")
    return mask.unsqueeze(0).unsqueeze(0)


class MaskedGlobalTransformerBlock(nn.Module):
    """Parameter-identical drop-in extension of baseline GlobalTransformerBlock with explicit attention mask.

    Always runs a single unified fp32 score -> masked_fill(-inf) -> softmax -> matmul path so that:
    1. M5-G (all-True mask) and M5-L (local-window mask) execute the exact same computational path.
    2. return_attn=False and return_attn=True produce bitwise-identical activations.
    3. State dict keys and parameter shapes match baseline GlobalTransformerBlock(dim, n_heads, mlp_ratio) 1-to-1.
    """

    def __init__(self, dim: int = 50, n_heads: int = 5, mlp_ratio: float = 2.4):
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


class BottleneckAttentionResBlock(nn.Module):
    """M2 bot2 replacement: keeps conv1(dilation=4) + norm1 + SE + skip; replaces conv2 + norm2 with Transformer."""

    def __init__(
        self,
        in_ch: int = 50,
        out_ch: int = 50,
        dilation: int = 4,
        n_heads: int = 5,
        mlp_ratio: float = 2.4,
        attn_scope: str = "global",
        local_radius_t: int = 2,
        local_radius_x: int = 2,
        use_se: bool = True,
    ):
        super().__init__()
        if attn_scope not in ("global", "local"):
            raise ValueError(f"Unsupported attn_scope: {attn_scope}")
        self.attn_scope = attn_scope
        self.local_radius_t = int(local_radius_t)
        self.local_radius_x = int(local_radius_x)

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = _gn(out_ch)
        self.attn_block = MaskedGlobalTransformerBlock(dim=out_ch, n_heads=n_heads, mlp_ratio=mlp_ratio)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)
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
        self, x: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[int, int]]:
        B, _, H, W = x.shape
        h = F.gelu(self.norm1(self.conv1(x)))
        C = h.shape[1]
        # Time-major, trace-minor flatten: (B, C, H, W) -> (B, H*W, C)
        tokens = h.flatten(2).transpose(1, 2)
        mask = self.get_attn_mask(H, W, tokens.device)
        z_tok, attn_weights = self.attn_block(tokens, attn_mask=mask, return_attn=return_attn)
        z = z_tok.transpose(1, 2).reshape(B, C, H, W)
        out = F.gelu(self.skip(x) + self.se(z))
        return out, attn_weights, (H, W)


class M5BottleneckAttnUNet(nn.Module):
    """M2_MultiScaleUNet with ONLY bot2's second conv+GN replaced by a single-layer Transformer (G or L)."""

    def __init__(
        self,
        in_ch: int = 8,
        chs: Tuple[int, int, int, int] = (14, 24, 36, 50),
        dt: float = 0.004,
        attn_scope: str = "global",
        n_heads: int = 5,
        mlp_ratio: float = 2.4,
        local_radius_t: int = 2,
        local_radius_x: int = 2,
    ):
        super().__init__()
        if attn_scope not in ("global", "local"):
            raise ValueError(f"Unsupported attn_scope: {attn_scope}")
        self.attn_scope = attn_scope
        self.arch_name = "M5_GlobalAttnUNet" if attn_scope == "global" else "M5_LocalAttnUNet"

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
        self.bot2 = BottleneckAttentionResBlock(
            in_ch=c3,
            out_ch=c3,
            dilation=4,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            attn_scope=attn_scope,
            local_radius_t=local_radius_t,
            local_radius_x=local_radius_x,
            use_se=True,
        )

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

        b1 = self.bot1(e3)
        b, attn_w, token_grid = self.bot2(b1, return_attn=return_attn)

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
            out["attn_maps"] = [attn_w] if attn_w is not None else []  # type: ignore[assignment]
            out["token_grid"] = token_grid  # type: ignore[assignment]
        return out  # type: ignore[return-value]


ARCH_ALIASES: Dict[str, str] = {
    "M2": "M2_MultiScaleUNet",
    "M2_MultiScaleUNet": "M2_MultiScaleUNet",
    "M4": "M4_HybridConvTrans",
    "M4_HybridConvTrans": "M4_HybridConvTrans",
    "M5-G": "M5_GlobalAttnUNet",
    "M5_G": "M5_GlobalAttnUNet",
    "M5_GlobalAttnUNet": "M5_GlobalAttnUNet",
    "M5-L": "M5_LocalAttnUNet",
    "M5_L": "M5_LocalAttnUNet",
    "M5_LocalAttnUNet": "M5_LocalAttnUNet",
}


def canonical_arch_name(name: str) -> str:
    if name not in ARCH_ALIASES:
        raise ValueError(f"Unknown M5 architecture name: {name!r}")
    return ARCH_ALIASES[name]


def build_m5_model(arch_name: str, in_ch: int = 8, dt: float = 0.004) -> nn.Module:
    cname = canonical_arch_name(arch_name)
    if cname == "M2_MultiScaleUNet":
        return M2MultiScaleUNet(in_ch=in_ch, chs=(14, 24, 36, 50), dt=dt)
    if cname == "M4_HybridConvTrans":
        return M4HybridConvTrans(in_ch=in_ch, chs=(14, 22, 32), dim=64, depth=4, n_heads=4, mlp_ratio=2.5, dt=dt)
    if cname == "M5_GlobalAttnUNet":
        return M5BottleneckAttnUNet(
            in_ch=in_ch, chs=(14, 24, 36, 50), dt=dt, attn_scope="global",
            n_heads=5, mlp_ratio=2.4, local_radius_t=2, local_radius_x=2,
        )
    if cname == "M5_LocalAttnUNet":
        return M5BottleneckAttnUNet(
            in_ch=in_ch, chs=(14, 24, 36, 50), dt=dt, attn_scope="local",
            n_heads=5, mlp_ratio=2.4, local_radius_t=2, local_radius_x=2,
        )
    raise ValueError(f"Unhandled architecture: {cname}")


def state_dict_sha256(model: nn.Module) -> str:
    """Deterministic SHA-256 fingerprint of a model's parameter names, shapes, and float32 bytes."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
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
        "M4_HybridConvTrans",
        "M5_GlobalAttnUNet",
        "M5_LocalAttnUNet",
    ]
    payload: Dict[str, object] = {"models": {}, "bot2_accounting": {}}
    rows_csv: List[Dict[str, object]] = []
    for arch in arch_list:
        m = build_m5_model(arch, in_ch=in_ch, dt=dt)
        info = summarize_layer_parameters(m)
        payload["models"][arch] = info  # type: ignore[index]
        for lyr in info["layers"]:  # type: ignore[index]
            rows_csv.append({
                "arch_name": arch,
                "layer_name": lyr["name"],
                "shape": "x".join(str(x) for x in lyr["shape"]),
                "numel": lyr["numel"],
            })

    m2 = build_m5_model("M2_MultiScaleUNet", in_ch=in_ch, dt=dt)
    m5g = build_m5_model("M5_GlobalAttnUNet", in_ch=in_ch, dt=dt)
    removed = int(sum(p.numel() for p in m2.bot2.conv2.parameters()) + sum(p.numel() for p in m2.bot2.norm2.parameters()))
    ab = m5g.bot2.attn_block
    added_breakdown = {
        "qkv": int(sum(p.numel() for p in ab.qkv.parameters())),
        "proj": int(sum(p.numel() for p in ab.proj.parameters())),
        "norm1_plus_norm2": int(sum(p.numel() for p in ab.norm1.parameters()) + sum(p.numel() for p in ab.norm2.parameters())),
        "qk_norm": int(sum(p.numel() for p in ab.q_norm.parameters()) + sum(p.numel() for p in ab.k_norm.parameters())),
        "mlp": int(sum(p.numel() for p in ab.mlp.parameters())),
    }
    added_total = sum(added_breakdown.values())
    payload["bot2_accounting"] = {
        "m2_total": count_parameters(m2),
        "removed_conv2_plus_norm2": removed,
        "added_transformer_total": added_total,
        "added_breakdown": added_breakdown,
        "m5g_total": count_parameters(m5g),
        "net_delta_m5g_minus_m2": count_parameters(m5g) - count_parameters(m2),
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
    "GlobalTransformerBlock",
    "MaskedGlobalTransformerBlock",
    "BottleneckAttentionResBlock",
    "M5BottleneckAttnUNet",
    "build_2d_attn_mask",
    "canonical_arch_name",
    "build_m5_model",
    "count_parameters",
    "state_dict_sha256",
    "summarize_layer_parameters",
    "export_all_layer_param_tables",
]
