"""Neural architectures, analytical-adjoint Factor C variants, and lateral losses for Round 6 M3 Validation.

Extends Round 5 models.py with full parity when c_mode='off' or 'fixed' + 'after_lat', and adds:
- Backbones: X0_None_1D (7k params), X1_CNN_NoLN (27k params), X3_LocalAttn (12.8k params)
- Factor C step-size rules:
  * fixed (0 extra params): eta_k = min(eta_max, rms_cap * RMS(v)/RMS(G)).detach()
  * learnable (+4 scalar params): eta_k = min(eta_max_cap * sigmoid(raw_eta[k]), eta_cap.detach())
  * sigma_adaptive (0 extra params): eta_max = clip(c_eta * sigma_est, 0.005, 0.10)
- Factor C placement modes:
  * after_lat (interleaved: HQS -> Prox1D -> Lat -> C)
  * after_hqs (interleaved: HQS -> C -> Prox1D -> Lat)
  * after_lat_2sub (interleaved: HQS -> Prox1D -> Lat -> C(eta/2) -> C(eta/2))
  * post (all n_stages steps moved after the last stage, exact parameter & step-count parity)
  * post_2sub (all 2*n_stages half-steps moved after the last stage, exact parity with after_lat_2sub)
- Causal dip-ablation flag `c_flat_slope=True` (forces slope=0 ONLY inside Factor C).
- Optional per-stage output recording (`record_stage_outputs=True`) for stage-by-stage physics/lateral dynamics.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TEMPORAL_KEYS = ("T1_OrigLSTM", "T4_UnrolledProx")
LATERAL_KEYS = ("X0_None_1D", "X1_CNN_NoLN", "X2_Bilateral", "X3_LocalAttn")
VALID_PLACEMENTS = ("after_lat", "interleaved", "after_hqs", "after_lat_2sub", "post", "post_2sub")


def _compute_warp_indices(
    nt: int, nx: int, slope: torch.Tensor, dx: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device, dtype = slope.device, slope.dtype
    x_nbr = torch.clamp(torch.arange(nx, device=device) + dx, 0, nx - 1)
    t_base = torch.arange(nt, device=device, dtype=dtype).unsqueeze(1)
    t_q = torch.clamp(t_base + float(dx) * slope, 0.0, float(nt - 1) - 1e-5)
    i0 = torch.floor(t_q).long()
    i1 = torch.clamp(i0 + 1, max=nt - 1)
    a = t_q - i0.to(dtype)
    return x_nbr, i0, i1, a


def warp_section_along_dip(sec: torch.Tensor, slope: torch.Tensor, dx: int) -> torch.Tensor:
    if dx == 0:
        return sec
    nt, nx = sec.shape
    x_nbr, i0, i1, a = _compute_warp_indices(nt, nx, slope, dx)
    nbr = sec[:, x_nbr]
    return (1.0 - a) * torch.gather(nbr, dim=0, index=i0) + a * torch.gather(nbr, dim=0, index=i1)


def precompute_hqs_context(
    Y_norm: np.ndarray,
    T_weight: np.ndarray,
    L_Q: Optional[np.ndarray] = None,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Precompute exact symmetric eigendecompositions of L_Q^T diag(Tw^2) L_Q (zero label leakage)."""
    dev = device or torch.device("cpu")
    tw = np.asarray(T_weight, dtype=np.float64).ravel()
    tw2 = tw * tw

    if L_blocks is None:
        assert L_Q is not None
        Lt = L_Q * tw[:, None]
        A = Lt.T @ Lt
        eigvals, V = np.linalg.eigh(A)
        eigvals = np.maximum(eigvals, 0.0)
        rhs_eig = V.T @ (L_Q.T @ (tw2[:, None] * Y_norm))
        return {
            "mode": "single",
            "V": torch.tensor(V, dtype=torch.float32, device=dev),
            "Vt": torch.tensor(V.T.copy(), dtype=torch.float32, device=dev),
            "eigvals": torch.tensor(eigvals, dtype=torch.float32, device=dev),
            "rhs_eig": torch.tensor(rhs_eig, dtype=torch.float32, device=dev),
        }

    blocks_ctx = []
    for j0, j1, Lb in L_blocks:
        Lt = Lb * tw[:, None]
        A = Lt.T @ Lt
        eigvals, V = np.linalg.eigh(A)
        eigvals = np.maximum(eigvals, 0.0)
        rhs_eig_b = V.T @ (Lb.T @ (tw2[:, None] * Y_norm[:, j0:j1]))
        blocks_ctx.append(
            (
                int(j0),
                int(j1),
                torch.tensor(V, dtype=torch.float32, device=dev),
                torch.tensor(V.T.copy(), dtype=torch.float32, device=dev),
                torch.tensor(eigvals, dtype=torch.float32, device=dev),
                torch.tensor(rhs_eig_b, dtype=torch.float32, device=dev),
            )
        )
    return {"mode": "blocks", "blocks": blocks_ctx}


def hqs_exact_solve(
    d_prev: Optional[torch.Tensor],
    rho: torch.Tensor,
    hqs_ctx: Dict[str, object],
    x_offset: int,
    nx_slice: int,
) -> torch.Tensor:
    if hqs_ctx["mode"] == "single":
        V: torch.Tensor = hqs_ctx["V"]  # type: ignore[assignment]
        Vt: torch.Tensor = hqs_ctx["Vt"]  # type: ignore[assignment]
        eigvals: torch.Tensor = hqs_ctx["eigvals"]  # type: ignore[assignment]
        rhs_all: torch.Tensor = hqs_ctx["rhs_eig"]  # type: ignore[assignment]
        rhs = rhs_all[:, x_offset : x_offset + nx_slice]
        if d_prev is not None:
            rhs = rhs + rho * (Vt @ d_prev)
        return V @ (rhs / (eigvals.unsqueeze(1) + rho))

    x_end = x_offset + nx_slice
    outs = []
    for j0, j1, V, Vt, eigvals, rhs_b in hqs_ctx["blocks"]:  # type: ignore[attr-defined]
        o0, o1 = max(j0, x_offset), min(j1, x_end)
        if o1 > o0:
            rhs = rhs_b[:, (o0 - j0) : (o1 - j0)]
            if d_prev is not None:
                dp = d_prev[:, (o0 - x_offset) : (o1 - x_offset)]
                rhs = rhs + rho * (Vt @ dp)
            outs.append(V @ (rhs / (eigvals.unsqueeze(1) + rho)))
    return torch.cat(outs, dim=1)


class LateralNone1D(nn.Module):
    def forward(self, x: torch.Tensor, slope: torch.Tensor, coherency: torch.Tensor) -> torch.Tensor:
        return x


class LateralCNNNoLN(nn.Module):
    """X1_CNN_NoLN: Amplitude-preserving 3-layer 2D residual CNN with zero-init head x c^2 gate."""

    def __init__(self, hidden_ch: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=2, dilation=2, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GELU(),
        )
        self.head = nn.Conv2d(hidden_ch, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, slope: torch.Tensor, coherency: torch.Tensor) -> torch.Tensor:
        nt, nx = x.shape
        t_coord = torch.linspace(0.0, 1.0, nt, device=x.device, dtype=x.dtype).unsqueeze(1).expand(nt, nx)
        w_m1 = warp_section_along_dip(x, slope, -1)
        w_p1 = warp_section_along_dip(x, slope, +1)
        d_lat = 0.5 * (w_m1 + w_p1) - x
        inp = torch.stack([x, d_lat, t_coord], dim=0).unsqueeze(0)
        delta = self.head(self.net(inp)).squeeze(0).squeeze(0)
        c2 = torch.clamp(coherency, 0.0, 1.0) ** 2
        return x + c2 * delta


class LateralLocalAttnPreserveV(nn.Module):
    """X3_LocalAttn: Amplitude-preserving convex dip-steered multi-head local attention."""

    def __init__(self, radius: int = 3, d_model: int = 16, n_heads: int = 2):
        super().__init__()
        assert d_model % n_heads == 0
        self.radius = int(radius)
        self.n_nbr = 2 * self.radius + 1
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads

        self.shape_enc = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=5, padding=2, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GELU(),
        )
        self.qk_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, self.n_nbr))
        self.head_mix = nn.Parameter(torch.zeros(n_heads))
        self.raw_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor, slope: torch.Tensor, coherency: torch.Tensor) -> torch.Tensor:
        nt, nx = x.shape
        h = self.shape_enc(x.transpose(0, 1).unsqueeze(1)).transpose(1, 2)
        h_n = self.qk_norm(h)
        Q = self.q_proj(h_n).permute(2, 1, 0).contiguous()
        K = self.k_proj(h_n).permute(2, 1, 0).contiguous()
        KV = torch.cat([K, x.unsqueeze(0)], dim=0)
        C1 = self.d_model + 1

        Qh = Q.view(self.n_heads, self.d_head, nt, nx)
        scale = 1.0 / math.sqrt(float(self.d_head))

        score_list, val_list = [], []
        for idx, dx in enumerate(range(-self.radius, self.radius + 1)):
            if dx == 0:
                KV_dx = KV
            else:
                x_nbr, i0, i1, a = _compute_warp_indices(nt, nx, slope, dx)
                nbr = KV[:, :, x_nbr]
                idx0 = i0.unsqueeze(0).expand(C1, nt, nx)
                idx1 = i1.unsqueeze(0).expand(C1, nt, nx)
                a_c = a.unsqueeze(0)
                KV_dx = (1.0 - a_c) * torch.gather(nbr, dim=1, index=idx0) + a_c * torch.gather(nbr, dim=1, index=idx1)

            K_dx = KV_dx[: self.d_model].view(self.n_heads, self.d_head, nt, nx)
            V_dx = KV_dx[self.d_model]
            sc = torch.sum(Qh * K_dx, dim=1) * scale + self.rel_bias[:, idx].view(self.n_heads, 1, 1)
            score_list.append(sc)
            val_list.append(V_dx)

        scores = torch.stack(score_list, dim=1)
        attn = torch.softmax(scores, dim=1)
        vals = torch.stack(val_list, dim=0)
        head_out = torch.sum(attn * vals.unsqueeze(0), dim=1)
        hw = torch.softmax(self.head_mix, dim=0).view(self.n_heads, 1, 1)
        x_agg = torch.sum(hw * head_out, dim=0)

        c2 = torch.clamp(coherency, 0.0, 1.0) ** 2
        g = c2 * torch.sigmoid(4.0 * self.raw_gate - 3.0)
        return (1.0 - g) * x + g * x_agg


def build_lateral_module(x_key: str) -> nn.Module:
    if x_key == "X0_None_1D":
        return LateralNone1D()
    if x_key == "X1_CNN_NoLN":
        return LateralCNNNoLN(hidden_ch=16)
    if x_key == "X3_LocalAttn":
        return LateralLocalAttnPreserveV(radius=3, d_model=16, n_heads=2)
    raise ValueError(f"Unknown lateral key: {x_key}")


class T1OrigLSTM(nn.Module):
    def __init__(self, win_size: int = 42, hidden_size: int = 64, fc_hidden: int = 32):
        super().__init__()
        self.win_size = int(win_size)
        self.lstm = nn.LSTM(self.win_size, hidden_size, num_layers=1, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, 1)

    def forward(self, section: torch.Tensor) -> torch.Tensor:
        x_in = section.transpose(0, 1)
        pad_l = self.win_size // 2
        pad_r = self.win_size - 1 - pad_l
        x_pad = F.pad(x_in.unsqueeze(1), (pad_l, pad_r), mode="reflect").squeeze(1)
        wins = x_pad.unfold(dimension=1, size=self.win_size, step=1)
        h, _ = self.lstm(wins)
        out = self.fc2(F.relu(self.fc1(h))).squeeze(-1)
        return out.transpose(0, 1).contiguous()


class Prox1DNoLN(nn.Module):
    def __init__(self, hidden_ch: int = 16, dilation_t: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, hidden_ch, kernel_size=5, padding=2, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=dilation_t, dilation=dilation_t, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GELU(),
        )
        self.head = nn.Conv1d(hidden_ch, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        nt, nx = z.shape
        t_coord = torch.linspace(0.0, 1.0, nt, device=z.device, dtype=z.dtype).unsqueeze(1).expand(nt, nx)
        inp = torch.stack([z.transpose(0, 1), t_coord.transpose(0, 1)], dim=1)
        delta = self.head(self.net(inp)).squeeze(1).transpose(0, 1)
        return z + delta


class ComboPostResidualNet(nn.Module):
    def __init__(self, t_key: str, x_key: str, win_size: int = 42):
        super().__init__()
        self.t_key = t_key
        self.x_key = x_key
        self.needs_hqs = False
        if t_key == "T1_OrigLSTM":
            self.temporal: nn.Module = T1OrigLSTM(win_size=win_size, hidden_size=64, fc_hidden=32)
        else:
            raise ValueError(f"ComboPostResidualNet does not handle {t_key}")
        self.lateral = build_lateral_module(x_key)

    def forward(
        self,
        section: torch.Tensor,
        slope: torch.Tensor,
        coherency: torch.Tensor,
        hqs_ctx: Optional[Dict[str, object]] = None,
        x_offset: int = 0,
        stage_lat_cfg: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        return self.lateral(self.temporal(section), slope, coherency)


class T4UnrolledProxCombo(nn.Module):
    def __init__(
        self,
        x_key: str,
        n_stages: int = 4,
        rho_init: float = 0.05,
        rho_min: float = 1e-4,
        learn_stage_eta: bool = False,
        eta_init: float = 0.03,
        eta_max_cap: float = 0.10,
    ):
        super().__init__()
        self.t_key = "T4_UnrolledProx"
        self.x_key = x_key
        self.needs_hqs = True
        self.n_stages = int(n_stages)
        self.rho_min = float(max(rho_min, 1e-6))
        self.learn_stage_eta = bool(learn_stage_eta)
        self.eta_max_cap = float(eta_max_cap)

        rho0 = max(float(rho_init), self.rho_min + 1e-4)
        excess = max(rho0 - self.rho_min, 1e-4)
        raw_val = math.log(math.expm1(excess)) if excess < 20.0 else excess
        self.raw_rho = nn.Parameter(torch.full((self.n_stages,), raw_val, dtype=torch.float32))

        if self.learn_stage_eta:
            p0 = min(max(float(eta_init) / max(self.eta_max_cap, 1e-6), 1e-3), 1.0 - 1e-3)
            raw_e0 = math.log(p0 / (1.0 - p0))
            self.raw_stage_eta: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.n_stages,), raw_e0, dtype=torch.float32)
            )
        else:
            self.raw_stage_eta = None

        dils = (1, 2, 4, 2)
        self.prox1d = nn.ModuleList(
            [Prox1DNoLN(hidden_ch=16, dilation_t=dils[k % len(dils)]) for k in range(self.n_stages)]
        )
        self.lats = nn.ModuleList([build_lateral_module(x_key) for _ in range(self.n_stages)])

    def get_rhos(self) -> torch.Tensor:
        return F.softplus(self.raw_rho) + self.rho_min

    def get_stage_etas(self) -> Optional[torch.Tensor]:
        if self.raw_stage_eta is None:
            return None
        return float(self.eta_max_cap) * torch.sigmoid(self.raw_stage_eta)

    def forward(
        self,
        section: torch.Tensor,
        slope: torch.Tensor,
        coherency: torch.Tensor,
        hqs_ctx: Optional[Dict[str, object]] = None,
        x_offset: int = 0,
        stage_lat_cfg: Optional[Dict[str, object]] = None,
        record_stage_outputs: bool = False,
    ) -> torch.Tensor:
        assert hqs_ctx is not None, "T4_UnrolledProx requires precomputed hqs_ctx"
        nx_slice = section.shape[1]
        rhos = self.get_rhos()
        etas = self.get_stage_etas()
        d: Optional[torch.Tensor] = None
        stage_stats: List[Dict[str, float]] = []
        stage_outputs: List[torch.Tensor] = []

        raw_place = str(stage_lat_cfg.get("placement", "after_lat")) if stage_lat_cfg is not None else "after_lat"
        if raw_place == "interleaved":
            placement = "after_lat"
        else:
            placement = raw_place
        if stage_lat_cfg is not None and placement not in VALID_PLACEMENTS:
            raise ValueError(f"Unknown stage placement: {placement}")

        for k in range(self.n_stages):
            z = hqs_exact_solve(d, rhos[k], hqs_ctx, x_offset=x_offset, nx_slice=nx_slice)
            eta_k = etas[k] if etas is not None else None

            if stage_lat_cfg is not None and placement == "after_hqs":
                z, st = apply_explicit_stage_lateral_update(z, slope, stage_lat_cfg, eta_override=eta_k, substep_scale=1.0)
                st["stage"] = k
                stage_stats.append(st)
                u = self.prox1d[k](z)
                d = self.lats[k](u, slope, coherency)
            else:
                u = self.prox1d[k](z)
                v = self.lats[k](u, slope, coherency)
                if stage_lat_cfg is not None and placement == "after_lat":
                    d, st = apply_explicit_stage_lateral_update(
                        v, slope, stage_lat_cfg, eta_override=eta_k, substep_scale=1.0
                    )
                    st["stage"] = k
                    stage_stats.append(st)
                elif stage_lat_cfg is not None and placement == "after_lat_2sub":
                    v1, st1 = apply_explicit_stage_lateral_update(
                        v, slope, stage_lat_cfg, eta_override=eta_k, substep_scale=0.5
                    )
                    d, st2 = apply_explicit_stage_lateral_update(
                        v1, slope, stage_lat_cfg, eta_override=eta_k, substep_scale=0.5
                    )
                    stage_stats.append(
                        {
                            "stage": k,
                            "eta": float(st1["eta"] + st2["eta"]),
                            "rms_v": float(st1["rms_v"]),
                            "rms_g": float(0.5 * (st1["rms_g"] + st2["rms_g"])),
                            "update_ratio": float(st1["update_ratio"] + st2["update_ratio"]),
                        }
                    )
                else:
                    d = v

            if record_stage_outputs and d is not None:
                stage_outputs.append(d.detach())

        assert d is not None
        if stage_lat_cfg is not None and placement == "post":
            for k in range(self.n_stages):
                eta_k = etas[k] if etas is not None else None
                d, st = apply_explicit_stage_lateral_update(
                    d, slope, stage_lat_cfg, eta_override=eta_k, substep_scale=1.0
                )
                st["stage"] = k
                stage_stats.append(st)
            if record_stage_outputs:
                stage_outputs.append(d.detach())
        elif stage_lat_cfg is not None and placement == "post_2sub":
            for k in range(self.n_stages):
                eta_k = etas[k] if etas is not None else None
                d1, st1 = apply_explicit_stage_lateral_update(
                    d, slope, stage_lat_cfg, eta_override=eta_k, substep_scale=0.5
                )
                d, st2 = apply_explicit_stage_lateral_update(
                    d1, slope, stage_lat_cfg, eta_override=eta_k, substep_scale=0.5
                )
                stage_stats.append(
                    {
                        "stage": k,
                        "eta": float(st1["eta"] + st2["eta"]),
                        "rms_v": float(st1["rms_v"]),
                        "rms_g": float(0.5 * (st1["rms_g"] + st2["rms_g"])),
                        "update_ratio": float(st1["update_ratio"] + st2["update_ratio"]),
                    }
                )
            if record_stage_outputs:
                stage_outputs.append(d.detach())

        if stage_lat_cfg is not None:
            stage_lat_cfg["last_stage_stats"] = stage_stats
            if record_stage_outputs:
                stage_lat_cfg["last_stage_outputs"] = stage_outputs
        elif record_stage_outputs:
            self._last_stage_outputs = stage_outputs
        return d


def build_combo_model(
    t_key: str,
    x_key: str,
    win_size: int = 42,
    rho_init: float = 0.05,
    n_stages: int = 4,
    rho_min: float = 1e-4,
    learn_stage_eta: bool = False,
    eta_init: float = 0.03,
    eta_max_cap: float = 0.10,
) -> nn.Module:
    if t_key not in TEMPORAL_KEYS:
        raise ValueError(f"Unknown t_key: {t_key}")
    if x_key not in LATERAL_KEYS:
        raise ValueError(f"Unknown x_key: {x_key}")
    if t_key == "T4_UnrolledProx":
        return T4UnrolledProxCombo(
            x_key=x_key,
            n_stages=n_stages,
            rho_init=rho_init,
            rho_min=rho_min,
            learn_stage_eta=learn_stage_eta,
            eta_init=eta_init,
            eta_max_cap=eta_max_cap,
        )
    return ComboPostResidualNet(t_key=t_key, x_key=x_key, win_size=win_size)


# ============================================================================
# Lateral Losses, OOB Nullspace Loss, and Exact Analytical Adjoint (Factor C)
# ============================================================================

def dip_steered_lateral_loss(
    pred: torch.Tensor,
    slope: torch.Tensor,
    coherency: torch.Tensor,
    eps: float = 1e-2,
    coherency_power: float = 2.0,
) -> torch.Tensor:
    """Exact Round 4/5 dip-steered lateral Charbonnier loss."""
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


def compute_tile_c2_weights(
    coherency: torch.Tensor, coherency_power: float = 2.0
) -> Tuple[torch.Tensor, bool]:
    with torch.no_grad():
        if coherency.shape[1] < 2:
            return torch.zeros((coherency.shape[0], 0), device=coherency.device, dtype=coherency.dtype), False
        w = torch.clamp(coherency[:, :-1], 0.0, 1.0) ** coherency_power
        sum_w = float(w.double().sum().item())
        return w.detach(), bool(sum_w > 0.0 and math.isfinite(sum_w))


def compute_single_band_R_torch(
    x: torch.Tensor,
    slope: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-2,
) -> torch.Tensor:
    nt, nx = x.shape
    if nx < 2:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    p = slope[:, :-1]
    t_base = torch.arange(nt, device=x.device, dtype=x.dtype).unsqueeze(1)
    t_q = torch.clamp(t_base + p, 0.0, float(nt - 1) - 1e-5)
    i0 = torch.floor(t_q).long()
    i1 = torch.clamp(i0 + 1, max=nt - 1)
    a = t_q - i0.to(x.dtype)
    nxt = x[:, 1:]
    shifted = (1.0 - a) * torch.gather(nxt, 0, i0) + a * torch.gather(nxt, 0, i1)
    diff = shifted - x[:, :-1]
    charb = torch.sqrt(diff * diff + eps * eps) - eps
    return torch.mean(torch.sum(w * charb, dim=0))


def grad_single_band_lateral(
    u: torch.Tensor,
    slope: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-2,
) -> torch.Tensor:
    """Exact differentiable analytical gradient grad_u [ N_pair * R(u) ] w.r.t. u (no 2nd-order autograd)."""
    nt, nx = u.shape
    if nx < 2:
        return torch.zeros_like(u)
    p = slope[:, :-1]
    t_base = torch.arange(nt, device=u.device, dtype=u.dtype).unsqueeze(1)
    t_q = torch.clamp(t_base + p, 0.0, float(nt - 1) - 1e-5)
    i0 = torch.floor(t_q).long()
    i1 = torch.clamp(i0 + 1, max=nt - 1)
    a = t_q - i0.to(u.dtype)
    nxt = u[:, 1:]
    shifted = (1.0 - a) * torch.gather(nxt, 0, i0) + a * torch.gather(nxt, 0, i1)
    diff = shifted - u[:, :-1]
    q = w * (diff / torch.sqrt(diff * diff + eps * eps))

    zeros_col = torch.zeros((nt, 1), device=u.device, dtype=u.dtype)
    grad_left = torch.cat([-q, zeros_col], dim=1)
    g_right = torch.zeros((nt, nx - 1), device=u.device, dtype=u.dtype)
    g_right = g_right.scatter_add(0, i0, (1.0 - a) * q)
    g_right = g_right.scatter_add(0, i1, a * q)
    grad_right = torch.cat([zeros_col, g_right], dim=1)
    return grad_left + grad_right


def apply_explicit_stage_lateral_update(
    v: torch.Tensor,
    slope: torch.Tensor,
    stage_lat_cfg: Dict[str, object],
    eta_override: Optional[torch.Tensor] = None,
    substep_scale: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Factor C: one explicit analytical-adjoint dip-steered gradient step d = v - eta * G(v).

    - Supports fixed / sigma-adaptive detached eta (`eta_override is None`), OR
      learnable scalar `eta_override` (+4 params across 4 stages, bounded by detached `eta_cap`).
    - Supports causal dip-ablation (`c_flat_slope=True` forces slope=0 ONLY inside Factor C).
    """
    eta_max = float(stage_lat_cfg.get("eta_max", 0.01))
    rms_ratio_cap = float(stage_lat_cfg.get("rms_ratio_cap", 0.02))
    eps_rms = float(stage_lat_cfg.get("eps_rms", 1e-8))
    eps_charb = float(stage_lat_cfg.get("eps", 1e-2))
    c_flat_slope = bool(stage_lat_cfg.get("c_flat_slope", False))

    if (eta_override is None and eta_max <= 0.0) or v.shape[1] < 2 or not bool(stage_lat_cfg.get("is_valid", True)):
        return v, {
            "eta": 0.0,
            "rms_v": float(torch.sqrt(torch.mean(v * v)).detach().item()),
            "rms_g": 0.0,
            "update_ratio": 0.0,
        }

    w: torch.Tensor = stage_lat_cfg["w"]  # type: ignore[assignment]
    slope_eff = torch.zeros_like(slope) if c_flat_slope else slope
    G = grad_single_band_lateral(v, slope_eff, w, eps=eps_charb)

    with torch.no_grad():
        rms_v = torch.sqrt(torch.mean(v * v))
        rms_g = torch.sqrt(torch.mean(G * G))
        eta_cap = (float(rms_ratio_cap) * float(substep_scale) * rms_v) / (rms_g + eps_rms)

    if eta_override is not None:
        eta_cand = eta_override * float(substep_scale)
        eta = torch.minimum(eta_cand, eta_cap.detach())
    else:
        eta = torch.clamp(eta_cap, max=float(eta_max) * float(substep_scale)).detach()

    with torch.no_grad():
        upd_ratio = float(((eta.detach() * rms_g) / (rms_v + 1e-12)).item())
        stats = {
            "eta": float(eta.detach().item()),
            "rms_v": float(rms_v.item()),
            "rms_g": float(rms_g.item()),
            "update_ratio": upd_ratio,
        }

    d = v - eta * G
    return d, stats


def oob_nullspace_loss(
    pred: torch.Tensor,
    dt: float,
    f_max_hz: float,
    transition_hz: float = 6.0,
) -> torch.Tensor:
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

    spec = torch.fft.rfft(pred * win.unsqueeze(1), n=nfft, dim=0)
    oob_e = (2.0 / nfft) * torch.sum(mask.unsqueeze(1) * (spec.real ** 2 + spec.imag ** 2), dim=0)
    return torch.mean(oob_e)
