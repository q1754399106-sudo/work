"""Fast Dual-Track (A + B) First-Principles Feasibility Probe (pcdl_ac_champion_probe_20261227).

Strictly isolated from frozen Round 6 (pcdl_ac_m3_validation_20261226) and keeps m680 100% untouched!
- Part 1 (Volve 10 Real Wells, ALL 10 wells, ZERO well-tie labels used during optimization):
  * Track A (strictly SAME L_Q, f_ref=f_dom, Q=Q_VSP as ACI2D):
      - Classical: Uncomp, ACI_2D_Dip_Tw_Unsup, BS_ACI2D (Band-Selective Nullspace ACI2D)
      - Neural (7k params, ZERO 2D CNN):
        * A1_BS_ProxC_Light (BS-HQS + multi-substep dip-steered ProxC + light L1/L2)
        * A2_BS_MR_LowRho   (BS-HQS + multi-radius dx={1,2} ProxC + lower rho_init for 30-55 Hz recovery)
  * Track B (Unsupervised Joint Physics Calibration, ZERO well-tie labels):
      - B1_FrefMax_BS_ACI2D / B1_FrefMax_A2 (causal band-edge f_ref = f_max_hz)
      - B2_UnsupSRQ_B1_ACI2D / B2_UnsupSRQ_B1_A2 (unsupervised multi-window coherent spectral-ratio Q scale + f_ref=f_max)
      - B3_UnsupVarimaxPhase_B1 (unsupervised constant-phase Varimax/kurtosis optimization on B1)
- Part 2 (Synthetic m_left x=0..679, seed=49001 — 4 stress cells: Q50_SNR0, Q50_SNR5, Q50_SNR15, Q25_SNR15):
  * Compares ACI_2D_Dip_Tw_Unsup, M0, M3_star, X1_lat (27k) against:
      - A1_BS_ProxC_HingeLat (7k, BS-HQS + 4-substep C_prox + noise-hinged lam_lat + fixed Morozov warmup)
      - A2_BS_MR_HingeLat    (7k, BS-HQS + multi-radius dx={1,2} 6-substep C_prox + stronger 0dB noise-hinged lam_lat)
      - A3_BS_MR_Gate2D      (~11k, A2 + noise-gated lightweight 2D residual CNN active ONLY when sigma > 0.25)

Exploratory feasibility probe only (explicitly NOT pre-registered confirmation).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import dct

R6_SCRIPTS = Path(r"c:\Users\qq175\Downloads\研究\pcdl_ac_m3_validation_20261226\scripts")
sys.path.insert(0, str(R6_SCRIPTS))

from baselines import aci_1d_tw_unsupervised, aci_2d_dip_tw_solve, aci_2d_dip_tw_unsupervised
from datasets import VOLVE_10_WELLS, VOLVE_SPATIAL_GROUPS, load_config, load_volve_10well_curtains, make_marmousi2_benchmark
from metrics import evaluate_2d_synthetic, evaluate_volve_field, exact_cluster_sign_flip_pvalue
from models import (
    LateralCNNNoLN,
    Prox1DNoLN,
    _compute_warp_indices,
    compute_tile_c2_weights,
    dip_steered_lateral_loss,
    grad_single_band_lateral,
    hqs_exact_solve,
    oob_nullspace_loss,
    precompute_hqs_context,
)
from physics_ops import (
    build_attenuation_matrix,
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device, set_seed, train_combo_model

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "probe_results.json"


# ============================================================================
# 1. Exact Band-Selective Nullspace Projector (DCT-II, zero circular ringing)
# ============================================================================

def build_dct_oob_projector(nt: int, dt: float, f_max_hz: float, transition_hz: float = 6.0) -> np.ndarray:
    """Real symmetric PSD projector P_oob = C^T diag(m_oob) C in orthonormal DCT-II basis."""
    C = dct(np.eye(nt, dtype=np.float64), type=2, norm="ortho", axis=0)
    freqs = np.arange(nt, dtype=np.float64) / (2.0 * float(nt) * float(dt))
    f0 = float(f_max_hz)
    f1 = f0 + float(transition_hz)
    m = np.zeros(nt, dtype=np.float64)
    in_tr = (freqs > f0) & (freqs < f1)
    m[in_tr] = 0.5 * (1.0 - np.cos(np.pi * (freqs[in_tr] - f0) / max(f1 - f0, 1e-6)))
    m[freqs >= f1] = 1.0
    return (C.T * m[None, :]) @ C


def precompute_bs_hqs_context(
    Y_norm: np.ndarray,
    T_weight: np.ndarray,
    L_Q: np.ndarray,
    dt: float,
    f_max_hz: float,
    gamma_oob: float = 2.0,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Band-Selective Nullspace HQS eigendecomposition of (L_Q^T Tw^2 L_Q + gamma_oob * P_oob)."""
    dev = device or torch.device("cpu")
    tw = np.asarray(T_weight, dtype=np.float64).ravel()
    tw2 = tw * tw
    Lt = L_Q * tw[:, None]
    A = Lt.T @ Lt
    if gamma_oob > 0.0:
        P_oob = build_dct_oob_projector(L_Q.shape[0], dt=dt, f_max_hz=f_max_hz, transition_hz=6.0)
        A = A + float(gamma_oob) * P_oob
    A = 0.5 * (A + A.T)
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


def bs_aci2d_unsupervised(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: np.ndarray,
    dt: float,
    f_max_hz: float,
    slope: np.ndarray,
    coherency: np.ndarray,
    mu_scale: float = 0.25,
    gamma_oob: float = 2.0,
) -> np.ndarray:
    """Classical ACI_2D upgraded with Band-Selective Nullspace P_oob (fair Track-A classical comparator)."""
    from scipy.sparse.linalg import LinearOperator, cg

    Y = np.asarray(D_obs, dtype=np.float64)
    nt, nx = Y.shape
    _, mu_1d = aci_1d_tw_unsupervised(Y, L_Q, Tw=Tw)
    mu_t = max(float(mu_scale) * mu_1d, 1e-6)
    mu_dip = 1.5 * mu_t

    WY = Tw[:, None] * Y
    WL = Tw[:, None] * L_Q
    P_oob = build_dct_oob_projector(nt, dt=dt, f_max_hz=f_max_hz, transition_hz=6.0)
    G = WL.T @ WL + float(gamma_oob) * P_oob
    rhs = (WL.T @ WY).ravel()

    p = np.asarray(slope, dtype=np.float64)[:, :-1]
    w2 = (np.asarray(coherency, dtype=np.float64)[:, :-1]) ** 2
    t_base = np.arange(nt, dtype=np.float64)[:, None]
    t_shifted = np.clip(t_base + p, 0.0, nt - 1.000001)
    idx0 = np.floor(t_shifted).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, nt - 1)
    alpha = t_shifted - idx0
    col_idx = np.arange(nx - 1, dtype=np.int64)[None, :]

    def matvec(v: np.ndarray) -> np.ndarray:
        X = v.reshape(nt, nx)
        out = G @ X + mu_t * X
        if mu_dip > 0.0 and nx > 1:
            x_next = (1.0 - alpha) * X[idx0, col_idx + 1] + alpha * X[idx1, col_idx + 1]
            wdiff = mu_dip * w2 * (x_next - X[:, :-1])
            out[:, :-1] -= wdiff
            np.add.at(out, (idx0, col_idx + 1), (1.0 - alpha) * wdiff)
            np.add.at(out, (idx1, col_idx + 1), alpha * wdiff)
        return out.ravel()

    sol, _ = cg(LinearOperator((nt * nx, nt * nx), matvec=matvec, dtype=np.float64), rhs, rtol=1e-4, maxiter=80)
    return sol.reshape(nt, nx)


# ============================================================================
# 2. Multi-Radius (dx=1, 2) Exact Analytical Adjoint Proximal Step (ZERO CNN!)
# ============================================================================

def grad_dip_radius_k(
    u: torch.Tensor,
    slope: torch.Tensor,
    w: torch.Tensor,
    dx: int = 1,
    eps: float = 1e-2,
) -> torch.Tensor:
    """Exact analytical gradient of sum_{j=0}^{nx-1-dx} w_j * charb(warp(u_{j+dx}, dx*p) - u_j)."""
    nt, nx = u.shape
    if nx <= dx:
        return torch.zeros_like(u)
    # Use mean slope across the span for radius dx
    if dx == 1:
        p_span = slope[:, :-1]
    else:
        p_span = 0.5 * (slope[:, :-dx] + slope[:, 1 : nx - dx + 1]) * float(dx)
    t_base = torch.arange(nt, device=u.device, dtype=u.dtype).unsqueeze(1)
    t_q = torch.clamp(t_base + p_span, 0.0, float(nt - 1) - 1e-5)
    i0 = torch.floor(t_q).long()
    i1 = torch.clamp(i0 + 1, max=nt - 1)
    a = t_q - i0.to(u.dtype)

    nxt = u[:, dx:]
    shifted = (1.0 - a) * torch.gather(nxt, 0, i0) + a * torch.gather(nxt, 0, i1)
    diff = shifted - u[:, :-dx]
    q = w * (diff / torch.sqrt(diff * diff + eps * eps))

    zeros_pad = torch.zeros((nt, dx), device=u.device, dtype=u.dtype)
    grad_left = torch.cat([-q, zeros_pad], dim=1)
    g_right = torch.zeros((nt, nx - dx), device=u.device, dtype=u.dtype)
    g_right = g_right.scatter_add(0, i0, (1.0 - a) * q)
    g_right = g_right.scatter_add(0, i1, a * q)
    grad_right = torch.cat([zeros_pad, g_right], dim=1)
    return grad_left + grad_right


def apply_multistep_prox_c(
    z: torch.Tensor,
    slope: torch.Tensor,
    w1: torch.Tensor,
    w2: Optional[torch.Tensor],
    n_substeps: int,
    eta_step: float,
    rms_cap_step: float,
    mr_weight: float = 0.0,
) -> torch.Tensor:
    """Run n_substeps of dip-steered analytical-adjoint descent (dx=1 + optional dx=2)."""
    u = z
    for _ in range(int(n_substeps)):
        G = grad_dip_radius_k(u, slope, w1, dx=1, eps=1e-2)
        if mr_weight > 0.0 and w2 is not None and u.shape[1] > 2:
            G = G + float(mr_weight) * grad_dip_radius_k(u, slope, w2, dx=2, eps=1e-2)
        with torch.no_grad():
            rms_u = torch.sqrt(torch.mean(u * u))
            rms_g = torch.sqrt(torch.mean(G * G))
            eta_cap = (float(rms_cap_step) * rms_u) / (rms_g + 1e-8)
            eta = torch.clamp(eta_cap, max=float(eta_step)).detach()
        u = u - eta * G
    return u


class LightGate2D(nn.Module):
    """Tiny 2-layer 2D residual CNN (~3.6k params total across 4 stages), gated by noise excess."""

    def __init__(self, hidden_ch: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=2, dilation=2, padding_mode="reflect"),
            nn.GELU(),
        )
        self.head = nn.Conv2d(hidden_ch, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, slope: torch.Tensor, coherency: torch.Tensor, gate_scale: float) -> torch.Tensor:
        if gate_scale <= 0.0:
            return x
        nt, nx = x.shape
        t_coord = torch.linspace(0.0, 1.0, nt, device=x.device, dtype=x.dtype).unsqueeze(1).expand(nt, nx)
        x_m1 = x[:, torch.clamp(torch.arange(nx, device=x.device) - 1, 0, nx - 1)]
        x_p1 = x[:, torch.clamp(torch.arange(nx, device=x.device) + 1, 0, nx - 1)]
        d_lat = 0.5 * (x_m1 + x_p1) - x
        inp = torch.stack([x, d_lat, t_coord], dim=0).unsqueeze(0)
        delta = self.head(self.net(inp)).squeeze(0).squeeze(0)
        c2 = torch.clamp(coherency, 0.0, 1.0) ** 2
        return x + float(gate_scale) * c2 * delta


class ChampionUnrolledNet(nn.Module):
    """BS-HQS -> Multi-Substep/Multi-Radius Analytical ProxC -> Prox1D -> optional noise-gated Light2D."""

    def __init__(self, n_stages: int = 4, rho_init: float = 0.05, use_gate2d: bool = False):
        super().__init__()
        self.n_stages = int(n_stages)
        self.rho_min = 1e-5
        rho0 = max(float(rho_init), self.rho_min + 1e-4)
        excess = max(rho0 - self.rho_min, 1e-4)
        raw_val = math.log(math.expm1(excess)) if excess < 20.0 else excess
        self.raw_rho = nn.Parameter(torch.full((self.n_stages,), raw_val, dtype=torch.float32))

        dils = (1, 2, 4, 2)
        self.prox1d = nn.ModuleList([Prox1DNoLN(hidden_ch=16, dilation_t=dils[k % len(dils)]) for k in range(self.n_stages)])
        self.gate2d = nn.ModuleList([LightGate2D(hidden_ch=8) for _ in range(self.n_stages)]) if use_gate2d else None

    def get_rhos(self) -> torch.Tensor:
        return F.softplus(self.raw_rho) + self.rho_min

    def forward(
        self,
        Y_slice: torch.Tensor,
        slope: torch.Tensor,
        coherency: torch.Tensor,
        hqs_ctx: Dict[str, object],
        x_offset: int,
        w1: torch.Tensor,
        w2: Optional[torch.Tensor],
        n_substeps: int,
        eta_step: float,
        rms_cap_step: float,
        mr_weight: float,
        gate2d_scale: float = 0.0,
    ) -> torch.Tensor:
        nx_slice = Y_slice.shape[1]
        rhos = self.get_rhos()
        d: Optional[torch.Tensor] = None
        for k in range(self.n_stages):
            z = hqs_exact_solve(d, rhos[k], hqs_ctx, x_offset=x_offset, nx_slice=nx_slice)
            z = apply_multistep_prox_c(z, slope, w1, w2, n_substeps, eta_step, rms_cap_step, mr_weight)
            u = self.prox1d[k](z)
            if self.gate2d is not None and gate2d_scale > 0.0:
                d = self.gate2d[k](u, slope, coherency, gate2d_scale)
            else:
                d = u
        assert d is not None
        return d


def train_champion_probe(
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    T_weight: np.ndarray,
    dt: float,
    f_max_hz: float,
    slope: np.ndarray,
    coherency: np.ndarray,
    gamma_oob: float = 2.0,
    rho_mult: float = 1.5,
    n_substeps: int = 4,
    mr_weight: float = 0.0,
    use_gate2d: bool = False,
    hinge_sigma0: float = 0.22,
    hinge_alpha: float = 0.35,
    lam_l1: float = 0.001,
    mu_l2: float = 0.002,
    mu_oob: float = 4.0,
    warmup_ep: int = 45,
    epochs: int = 160,
    seed: int = 49001,
    dev=None,
) -> Dict[str, object]:
    dev = dev or get_device()
    set_seed(seed, device=dev, fast_cuda=True)
    rng_tile = np.random.default_rng(int(seed) + 9999)
    t0 = time.perf_counter()

    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    sigma_est = estimate_noise_sigma(Y_norm)

    # Noise-adaptive ProxC & noise-hinged outer lateral loss (0 at clean/Volve, strong at 0-5 dB!)
    excess_sig = max(sigma_est - float(hinge_sigma0), 0.0)
    lam_lat = float(hinge_alpha) * excess_sig
    # Per-substep adaptive step size & cap (bounded & stable)
    eta_step = float(np.clip(0.03 + 0.12 * excess_sig, 0.03, 0.10))
    rms_cap_step = float(np.clip(0.03 + 0.14 * excess_sig, 0.03, 0.11))
    gate2d_scale = float(np.clip(2.0 * excess_sig, 0.0, 1.0)) if use_gate2d else 0.0

    _, mu_unsup = aci_1d_tw_unsupervised(Y_norm, L_Q, Tw=T_weight)
    rho_init = float(max(min(float(rho_mult) * mu_unsup, 2.0), 5e-4))
    hqs_ctx = precompute_bs_hqs_context(Y_norm, T_weight, L_Q, dt=dt, f_max_hz=f_max_hz, gamma_oob=gamma_oob, device=dev)

    Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(T_weight, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev)
    p_t = torch.tensor(slope, dtype=torch.float32, device=dev)
    c_t = torch.tensor(coherency, dtype=torch.float32, device=dev)

    model = ChampionUnrolledNet(n_stages=4, rho_init=rho_init, use_gate2d=use_gate2d).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Interior tiles
    chunk_nx, margin = 128, 16
    if nx <= chunk_nx:
        tiles = [(0, nx, 0, nx)]
    else:
        core_w = chunk_nx - 2 * margin
        tiles, c0 = [], 0
        while c0 < nx:
            c1 = min(c0 + core_w, nx)
            x0, x1 = max(0, c0 - margin), min(nx, c1 + margin)
            tiles.append((x0, x1, c0 - x0, c1 - x0))
            c0 = c1

    tile_w = []
    for x0, x1, _, _ in tiles:
        cs = c_t[:, x0:x1]
        w1 = torch.clamp(cs[:, :-1], 0.0, 1.0) ** 2
        if cs.shape[1] > 2 and mr_weight > 0.0:
            # Fault-stopping radius-2 weight: product of coherencies across intermediate trace!
            w2 = (torch.minimum(torch.clamp(cs[:, :-2], 0.0, 1.0), torch.clamp(cs[:, 1:-1], 0.0, 1.0)) ** 2)
        else:
            w2 = None
        tile_w.append((w1, w2))

    opt = torch.optim.Adam(model.parameters(), lr=2.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2.4e-4)

    tw_pow = float(np.sum(T_weight ** 2))
    morozov_target = max((sigma_est ** 2) * tw_pow * 0.96, 1e-8)

    best_score = float("inf")
    best_state = None
    best_epoch = epochs
    stall = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng_tile.permutation(len(tiles))
        ep_tot = ep_dres = 0.0
        n_core_tot = 0
        for ti in order:
            ti_i = int(ti)
            x0, x1, kl, kr = tiles[ti_i]
            gx0, gx1 = x0 + kl, x0 + kr
            nc = gx1 - gx0
            w1, w2 = tile_w[ti_i]
            opt.zero_grad(set_to_none=True)
            pt = model(
                Y_t[:, x0:x1], p_t[:, x0:x1], c_t[:, x0:x1], hqs_ctx, x0,
                w1, w2, n_substeps, eta_step, rms_cap_step, mr_weight, gate2d_scale,
            )
            pc = pt[:, kl:kr]
            oc = Y_t[:, gx0:gx1]
            res = (oc - (Lq_t @ pc)) * Tw_t.unsqueeze(1)
            dres_t = torch.mean(torch.sum(res * res, dim=0))
            l1_t = torch.mean(torch.sum(torch.abs(pc), dim=0))
            l2_t = torch.mean(torch.sqrt(torch.sum(pc * pc, dim=0) + 1e-12))
            phys_l = dres_t + float(lam_l1) * l1_t + float(mu_l2) * l2_t
            oob_l = float(mu_oob) * oob_nullspace_loss(pc, dt=dt, f_max_hz=f_max_hz)
            if lam_lat > 0.0:
                lat_l = float(lam_lat) * dip_steered_lateral_loss(pc, p_t[:, gx0:gx1], c_t[:, gx0:gx1])
            else:
                lat_l = torch.zeros((), device=dev, dtype=pc.dtype)
            loss = phys_l + oob_l + lat_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            ep_tot += float(loss.detach().cpu().item()) * nc
            ep_dres += float(dres_t.detach().cpu().item()) * nc
            n_core_tot += nc

        sched.step()
        m_tot = ep_tot / max(n_core_tot, 1)
        m_dres = ep_dres / max(n_core_tot, 1)

        if ep >= int(warmup_ep):
            in_bar = bool(sigma_est > 1e-4 and m_dres < morozov_target)
            # Softened Morozov barrier after adequate warmup so Prox1D finishes converging!
            score = m_tot + (200.0 * (math.log(morozov_target) - math.log(max(m_dres, 1e-12))) if in_bar else 0.0)
            if score < best_score:
                best_score, best_epoch = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stall = 0
            elif in_bar and ep >= int(warmup_ep) + 30:
                stall += 1
                if stall >= 35:
                    break
            else:
                stall = 0

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        pred_s = torch.empty((nt, nx), device=dev, dtype=Y_t.dtype)
        for ti_i, (x0, x1, kl, kr) in enumerate(tiles):
            w1, w2 = tile_w[ti_i]
            pt = model(
                Y_t[:, x0:x1], p_t[:, x0:x1], c_t[:, x0:x1], hqs_ctx, x0,
                w1, w2, n_substeps, eta_step, rms_cap_step, mr_weight, gate2d_scale,
            )
            pred_s[:, x0 + kl : x0 + kr] = pt[:, kl:kr]
        pred_np = pred_s.cpu().numpy().astype(np.float64) * obs_scale
        rhos_f = [round(float(x), 5) for x in model.get_rhos().detach().cpu().tolist()]

    del model, opt, Y_t, Tw_t, Lq_t, p_t, c_t, hqs_ctx
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "pred": pred_np,
        "train_s": round(time.perf_counter() - t0, 1),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "sigma_est": round(float(sigma_est), 4),
        "lam_lat": round(float(lam_lat), 4),
        "rhos_final": rhos_f,
    }


# ============================================================================
# 3. Track B Unsupervised Physics Calibration Helpers (ZERO well labels!)
# ============================================================================

def estimate_unsupervised_sr_q_scale(D_obs: np.ndarray, tw: np.ndarray, q_profile: np.ndarray, dt: float) -> float:
    """Strictly unsupervised multi-window coherent spectral-ratio Q multiplier c_Q in [0.75, 1.25]."""
    nt, nx = D_obs.shape
    t_mid = 0.5 * (float(tw[0]) + float(tw[-1]))
    m_sh = tw <= t_mid
    m_dp = tw > t_mid
    if np.sum(m_sh) < 40 or np.sum(m_dp) < 40:
        return 1.0

    def _coh_spec(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w = np.hanning(X.shape[0])[:, None]
        nfft = 1024
        F_arr = np.fft.rfft(X * w, n=nfft, axis=0)
        freqs = np.fft.rfftfreq(nfft, d=dt)
        C = np.maximum(np.mean(np.real(F_arr[:, :-1] * np.conj(F_arr[:, 1:])), axis=1), 0.0)
        C = np.convolve(C, np.ones(5) / 5.0, mode="same")
        return freqs, np.sqrt(np.maximum(C, 1e-30))

    freqs, a_sh = _coh_spec(D_obs[m_sh])
    _, a_dp = _coh_spec(D_obs[m_dp])
    band = (freqs >= 12.0) & (freqs <= 48.0) & (a_sh > 0.1 * np.max(a_sh)) & (a_dp > 0.08 * np.max(a_dp))
    if np.sum(band) < 6:
        return 1.0
    # ln(A_dp / A_sh) = const - pi * delta_tstar * f
    y_ln = np.log(a_dp[band] / a_sh[band])
    slope_obs = float(np.polyfit(freqs[band], y_ln, 1)[0])
    dtstar_obs = max(-slope_obs / math.pi, 1e-5)

    # Model delta_tstar between deep and shallow window centers
    t_sh_c = float(np.mean(tw[m_sh]))
    t_dp_c = float(np.mean(tw[m_dp]))
    q_hm = float(1.0 / np.mean(1.0 / q_profile))
    dtstar_mod = max((t_dp_c - t_sh_c) / q_hm, 1e-5)
    # c_Q = Q_est / Q_mod = dtstar_mod / dtstar_obs, shrunk conservatively toward 1.0
    raw_c = dtstar_mod / dtstar_obs
    shrunk_c = float(np.clip(0.5 + 0.5 * raw_c, 0.75, 1.25))
    return shrunk_c


def apply_unsupervised_varimax_phase(section: np.ndarray, dt: float, max_deg: float = 45.0) -> Tuple[np.ndarray, float]:
    """Strictly unsupervised constant-phase rotation maximizing section Varimax kurtosis (0 well labels)."""
    nt, nx = section.shape
    nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 512))))
    spec = np.fft.rfft(section, n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=dt)
    pos = freqs > 0.0

    best_phi = 0.0
    best_kurt = -1.0
    best_sec = section
    for deg in np.linspace(-float(max_deg), float(max_deg), 37):
        phi = math.radians(float(deg))
        rot = np.ones_like(spec)
        rot[pos, :] = np.exp(-1j * phi)
        if nfft % 2 == 0:
            rot[-1, :] = 1.0
        cand = np.fft.irfft(spec * rot, n=nfft, axis=0)[:nt]
        e2 = float(np.mean(cand ** 2))
        kurt = float(np.mean(cand ** 4)) / max(e2 * e2, 1e-30)
        if kurt > best_kurt:
            best_kurt, best_phi, best_sec = kurt, float(deg), cand
    return best_sec, best_phi


# ============================================================================
# Main Dual-Track Probe
# ============================================================================

def main() -> None:
    t0_all = time.perf_counter()
    cfg = load_config()
    dev = get_device()
    results: Dict[str, object] = {"volve10": {}, "m_left_4cells": {}}

    # =========================================================================
    # PART 1: VOLVE 10 REAL WELLS (Track A + Track B, ZERO well labels!)
    # =========================================================================
    print("=== PART 1: Volve 10 Real Wells (Track A same-L_Q + Track B unsup physics calib) ===", flush=True)
    curtains = load_volve_10well_curtains(wells=VOLVE_10_WELLS, f_max_cap_hz=58.0, config=cfg)
    for w in VOLVE_10_WELLS:
        c = curtains[w]
        c["T_weight"] = build_time_weight(c["nt"], c["dt"], c["q_harm_mean"], c["f_ref_dom"], 4.0)
        c["slope"], c["coherency"] = estimate_structure_tensor_dip(c["D_obs"], sigma_grad=(2.0, 1.5), sigma_smooth=(6.0, 3.0))

    volve_per_well: Dict[str, Dict[str, Dict[str, float]]] = {w: {} for w in VOLVE_10_WELLS}
    for idx_w, w in enumerate(VOLVE_10_WELLS):
        c = curtains[w]
        D_obs = np.asarray(c["D_obs"], dtype=np.float64)
        L_Q = np.asarray(c["L_Q"], dtype=np.float64)
        Tw = np.asarray(c["T_weight"], dtype=np.float64)
        dt, tw, widx, ref, rmask = float(c["dt"]), c["tw"], c["well_trace_idx"], c["ref"], c["ref_mask"]
        sl, coh, fmax = c["slope"], c["coherency"], float(c["f_max_hz"])

        def _ev(p: np.ndarray) -> Dict[str, float]:
            return evaluate_volve_field(p, D_obs, dt, tw, widx, ref, rmask)

        # Track A baselines & new BS-HQS neural arms (EXACT same L_Q, f_ref=f_dom, Q=Q_VSP!)
        p_aci2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=sl, coherency=coh)
        p_bs_aci2 = bs_aci2d_unsupervised(D_obs, L_Q, Tw, dt, fmax, sl, coh, mu_scale=0.20, gamma_oob=2.0)
        r_a1 = train_champion_probe(
            D_obs, L_Q, Tw, dt, fmax, sl, coh,
            gamma_oob=2.0, rho_mult=1.0, n_substeps=4, mr_weight=0.0, use_gate2d=False,
            hinge_sigma0=0.22, hinge_alpha=0.35, lam_l1=0.001, mu_l2=0.002, warmup_ep=40, epochs=120,
            seed=20261227 + idx_w, dev=dev,
        )
        r_a2 = train_champion_probe(
            D_obs, L_Q, Tw, dt, fmax, sl, coh,
            gamma_oob=2.0, rho_mult=0.35, n_substeps=4, mr_weight=0.4, use_gate2d=False,
            hinge_sigma0=0.22, hinge_alpha=0.50, lam_l1=0.0005, mu_l2=0.001, warmup_ep=40, epochs=120,
            seed=20261227 + idx_w, dev=dev,
        )

        # Track B: Unsupervised physics calibration (0 well labels!)
        # B1: Causal band-edge reference frequency f_ref = f_max_hz (58 Hz)
        Lq_b1 = build_attenuation_matrix(c["nt"], dt, c["q_profile"], f_ref=fmax, t_offset=1.2)
        p_b1_aci2 = bs_aci2d_unsupervised(D_obs, Lq_b1, Tw, dt, fmax, sl, coh, mu_scale=0.20, gamma_oob=2.0)
        r_b1_a2 = train_champion_probe(
            D_obs, Lq_b1, Tw, dt, fmax, sl, coh,
            gamma_oob=2.0, rho_mult=0.35, n_substeps=4, mr_weight=0.4, use_gate2d=False,
            hinge_sigma0=0.22, hinge_alpha=0.50, lam_l1=0.0005, mu_l2=0.001, warmup_ep=40, epochs=120,
            seed=20261227 + idx_w, dev=dev,
        )

        # B2: Unsupervised multi-window spectral-ratio Q scaling c_Q + f_ref = f_max_hz
        c_q = estimate_unsupervised_sr_q_scale(D_obs, tw, c["q_profile"], dt)
        Lq_b2 = build_attenuation_matrix(c["nt"], dt, c["q_profile"] * c_q, f_ref=fmax, t_offset=1.2)
        Tw_b2 = build_time_weight(c["nt"], dt, c["q_harm_mean"] * c_q, c["f_ref_dom"], 4.0)
        p_b2_aci2 = bs_aci2d_unsupervised(D_obs, Lq_b2, Tw_b2, dt, fmax, sl, coh, mu_scale=0.20, gamma_oob=2.0)
        r_b2_a2 = train_champion_probe(
            D_obs, Lq_b2, Tw_b2, dt, fmax, sl, coh,
            gamma_oob=2.0, rho_mult=0.35, n_substeps=4, mr_weight=0.4, use_gate2d=False,
            hinge_sigma0=0.22, hinge_alpha=0.50, lam_l1=0.0005, mu_l2=0.001, warmup_ep=40, epochs=120,
            seed=20261227 + idx_w, dev=dev,
        )

        # B3: Unsupervised Varimax/kurtosis constant-phase rotation on B1_A2
        p_b3, phi_b3 = apply_unsupervised_varimax_phase(r_b1_a2["pred"], dt, max_deg=45.0)

        volve_per_well[w] = {
            "ACI2D_Orig": _ev(p_aci2),
            "A0_BS_ACI2D": _ev(p_bs_aci2),
            "A1_BS_ProxC": _ev(r_a1["pred"]),
            "A2_BS_MR_LowRho": _ev(r_a2["pred"]),
            "B1_Fref58_BS_ACI2D": _ev(p_b1_aci2),
            "B1_Fref58_A2": _ev(r_b1_a2["pred"]),
            "B2_SRQ_Fref58_BS_ACI2D": _ev(p_b2_aci2),
            "B2_SRQ_Fref58_A2": _ev(r_b2_a2["pred"]),
            "B3_Varimax_B1_A2": {**_ev(p_b3), "phi_deg": phi_b3, "c_q_sr": c_q},
        }
        v = volve_per_well[w]
        print(
            f"[Volve {idx_w+1:2d}/10 {w:7s}] (cQ_SR={c_q:.2f}, phi={phi_b3:+4.0f}d) | "
            f"ACI2D={v['ACI2D_Orig']['well_max_r']:.3f} | "
            f"A0_BS={v['A0_BS_ACI2D']['well_max_r']:.3f}({v['A0_BS_ACI2D']['oob_growth_vs_obs']:.2f}x) | "
            f"A2={v['A2_BS_MR_LowRho']['well_max_r']:.3f}({v['A2_BS_MR_LowRho']['oob_growth_vs_obs']:.2f}x) | "
            f"B1_A2={v['B1_Fref58_A2']['well_max_r']:.3f}(L0={v['B1_Fref58_A2']['well_L0']:+.3f}) | "
            f"B2_A2={v['B2_SRQ_Fref58_A2']['well_max_r']:.3f}(L0={v['B2_SRQ_Fref58_A2']['well_L0']:+.3f})",
            flush=True,
        )

    # Summarize Volve 10 wells + 8-cluster exact p vs ACI2D_Orig
    v_methods = list(volve_per_well[VOLVE_10_WELLS[0]].keys())
    v_sum = {}
    aci_cl = [
        float(np.mean([volve_per_well[w]["ACI2D_Orig"]["well_max_r"] for w in ms]))
        for _, ms in sorted(VOLVE_SPATIAL_GROUPS.items())
    ]
    print("\n--- VOLVE 10-WELL SUMMARY (Track A & Track B, 0 well labels) ---")
    for m in v_methods:
        rs = [volve_per_well[w][m]["well_max_r"] for w in VOLVE_10_WELLS]
        l0s = [volve_per_well[w][m]["well_L0"] for w in VOLVE_10_WELLS]
        oobs = [volve_per_well[w][m]["oob_growth_vs_obs"] for w in VOLVE_10_WELLS]
        slps = [volve_per_well[w][m]["deep_spec_slope_db_hz"] for w in VOLVE_10_WELLS]
        cl_r = [
            float(np.mean([volve_per_well[w][m]["well_max_r"] for w in ms]))
            for _, ms in sorted(VOLVE_SPATIAL_GROUPS.items())
        ]
        p8 = exact_cluster_sign_flip_pvalue(np.asarray(cl_r) - np.asarray(aci_cl))
        wins10 = sum(1 for w in VOLVE_10_WELLS if volve_per_well[w][m]["well_max_r"] > volve_per_well[w]["ACI2D_Orig"]["well_max_r"])
        v_sum[m] = {
            "mean_max_r": float(np.mean(rs)),
            "median_max_r": float(np.median(rs)),
            "mean_L0": float(np.mean(l0s)),
            "mean_oob": float(np.mean(oobs)),
            "max_oob": float(np.max(oobs)),
            "mean_slope": float(np.mean(slps)),
            "wins_vs_ACI2D_10": int(wins10),
            "n8_wins_vs_ACI2D": int(p8["n_pos"]),
            "p8_vs_ACI2D": float(p8["p_exact_twosided"]),
        }
        print(
            f"  {m:24s} | max_r={np.mean(rs):.4f} (med={np.median(rs):.4f}) | L0={np.mean(l0s):+.4f} | "
            f"oob={np.mean(oobs):4.2f}x (max={np.max(oobs):4.2f}x) | slope={np.mean(slps):5.2f} | "
            f"vs ACI2D: {wins10:2d}/10 ({p8['n_pos']}/8 cl, p8={p8['p_exact_twosided']:.4f})",
            flush=True,
        )
    results["volve10"] = {"summary": v_sum, "per_well": volve_per_well}
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # =========================================================================
    # PART 2: SYNTHETIC m_left (x=0..679, seed=49001) 4-CELL CRUCIBLE
    # =========================================================================
    print("\n=== PART 2: Synthetic m_left (S49001) 4-Cell Crucible (Q50/0dB, Q50/5dB, Q50/15dB, Q25/15dB) ===", flush=True)
    cells = [
        ("Q50_SNR0", 50.0, 0.0),
        ("Q50_SNR5", 50.0, 5.0),
        ("Q50_SNR15", 50.0, 15.0),
        ("Q25_SNR15", 25.0, 15.0),
    ]
    tr_cfg = cfg["training"]
    for cname, q, snr in cells:
        bm = make_marmousi2_benchmark(q_const=q, snr_db=snr, seed=49001, x_start=0, nx_target=680)
        D_obs = np.asarray(bm["D_obs"], dtype=np.float64)
        D_sta = np.asarray(bm["D_sta"], dtype=np.float64)
        L_Q = np.asarray(bm["L_Q"], dtype=np.float64)
        dt, nt = float(bm["dt"]), int(bm["nt"])
        Tw = build_time_weight(nt, dt, q_eff=q, f_dom=30.0)
        band = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=65.0)
        fmax = float(min(band["f_max_hz"], 85.0))
        sl, coh = estimate_structure_tensor_dip(D_obs)
        bmask, fmask, gmask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]

        def _evs(p: np.ndarray) -> Dict[str, float]:
            ev = evaluate_2d_synthetic(p, D_sta, D_obs, dt, bmask, fmask, gmask)
            return {k: ev[k] for k in ("snr_blind", "snr_fault", "snr_gentle", "mean_l0_blind", "abs_lag_ms_p95", "deep_oob_ratio")}

        cres: Dict[str, Dict[str, object]] = {}
        p_a2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=sl, coherency=coh)
        cres["ACI2D_Orig"] = _evs(p_a2)

        # Round 6 baselines on exact same m_left S49001
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
        hqs_orig = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        for nm, xk, lmode, alat, cm, emax, rcap, plc in (
            ("M0", "X0_None_1D", "zero", 0.0, "off", 0.0, 0.0, "off"),
            ("M3_star", "X0_None_1D", "zero", 0.0, "fixed", 0.10, 0.10, "after_hqs"),
            ("X1_lat", "X1_CNN_NoLN", "floor", 0.20, "off", 0.0, 0.0, "off"),
        ):
            r = train_combo_model(
                t_key="T4_UnrolledProx", x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt,
                f_max_hz=fmax, slope=sl, coherency=coh, mode="US",
                hqs_ctx_cached=hqs_orig, rho_init_cached=rho0, mu_unsup_cached=mu_u,
                epochs=160, alpha_lat=alat, lam_lat_mode=lmode, c_mode=cm,
                stage_eta_max=emax, stage_rms_ratio_cap=rcap, stage_placement=plc,
                fast_cuda=True, seed=49001, device=dev,
            )
            cres[nm] = {**_evs(r["pred"]), "n_params": r["n_params"], "bep": r["best_epoch"], "t_s": round(r["train_s"], 1)}
        del hqs_orig

        # New Track-A Champion Candidates
        for nm, kwargs in (
            ("A1_BS_ProxC_Hinge", dict(gamma_oob=2.0, rho_mult=1.5, n_substeps=4, mr_weight=0.0, use_gate2d=False, hinge_sigma0=0.22, hinge_alpha=0.35, lam_l1=0.001, mu_l2=0.002)),
            ("A2_BS_MR_Hinge",    dict(gamma_oob=2.0, rho_mult=1.5, n_substeps=6, mr_weight=0.5, use_gate2d=False, hinge_sigma0=0.20, hinge_alpha=0.55, lam_l1=0.001, mu_l2=0.002)),
            ("A3_BS_MR_Gate2D",   dict(gamma_oob=2.0, rho_mult=1.5, n_substeps=6, mr_weight=0.5, use_gate2d=True,  hinge_sigma0=0.20, hinge_alpha=0.55, lam_l1=0.001, mu_l2=0.002)),
        ):
            r = train_champion_probe(
                D_obs, L_Q, Tw, dt, fmax, sl, coh, warmup_ep=45, epochs=160, seed=49001, dev=dev, **kwargs
            )
            cres[nm] = {**_evs(r["pred"]), "n_params": r["n_params"], "bep": r["best_epoch"], "t_s": r["train_s"], "lam_lat": r["lam_lat"]}

        results["m_left_4cells"][cname] = cres
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n--- {cname} (m_left S49001) ---", flush=True)
        for nm, st in cres.items():
            print(
                f"  {nm:18s} | blind={st['snr_blind']:6.3f} | fault={st['snr_fault']:6.3f} | "
                f"gentle={st['snr_gentle']:6.3f} | L0={st['mean_l0_blind']:.4f} | lag95={st['abs_lag_ms_p95']:4.1f} | "
                f"oob={st['deep_oob_ratio']:.5f} | p={st.get('n_params','-')} bep={st.get('bep','-')}",
                flush=True,
            )

    results["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Dual-Track Probe A+B] COMPLETE in {results['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
