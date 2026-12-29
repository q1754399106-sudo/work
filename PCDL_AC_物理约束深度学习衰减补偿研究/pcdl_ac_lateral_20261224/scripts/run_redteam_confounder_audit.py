"""Ruthless Red-Team Confounder Audit (Anti-Optimism Verification).

Tests three severe confounders that could inflate claims about PCDL_2D_StructNet_US:
1. Architecture Confounder: Compare PCDL_2D_StructNet_US against a STRICTLY 1D matched-capacity
   control (`PCDL_1D_MatchedResBiGRU_US`: identical ResBlocks with kernel=(3,1), GroupNorm,
   vertical BiGRU, t_coord, residual skip `section + delta`, ZERO lateral kernels, ZERO lateral loss).
   Measures how much gain came from better 1D architecture vs genuine lateral information.
2. Classical Baseline Fairness Confounder:
   (a) Evaluate `ACI_2D_Dip_Oracle` (theoretical ceiling of classical dip-steered 2D linear inversion)
       so we are not comparing against a mis-validated flat-trace-600 strawman.
   (b) Evaluate `ACI_1D_TimeWeighted_Oracle` (giving 1D classical inversion the exact same T_weight
       shallow-deep balancing that PCDL received!).
3. Seed Variance Check: Run 3 independent seeds for `PCDL_2D_StructNet_US` and `PCDL_2D_IsoSmooth_US`
   at 15 dB and 5 dB to verify whether the fault-zone / overall margins exceed random seed noise.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_2d_dip_solve, aci_2d_exact_solve  # noqa: E402
from datasets import make_marmousi2_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic  # noqa: E402
from models import PCDL2DStructNet, dip_steered_lateral_loss, isotropic_lateral_loss  # noqa: E402
from physics_ops import build_time_weight, estimate_structure_tensor_dip  # noqa: E402
from trainers import _compute_physics_loss_general, get_device, set_deterministic_seed  # noqa: E402


class ResBlock1DVertical(nn.Module):
    """Strictly 1D vertical residual block operating on (B=X, C, T) — ZERO lateral mixing."""

    def __init__(self, channels: int, dilation_t: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation_t,
            dilation=dilation_t, padding_mode="reflect"
        )
        self.gn1 = nn.GroupNorm(4, channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=1, padding_mode="reflect"
        )
        self.gn2 = nn.GroupNorm(4, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class PCDL1DMatchedResBiGRU(nn.Module):
    """Matched-architecture strictly 1D control: identical depth/BiGRU/t_coord/residual skip,
    operating per-trace as (X, C, T) so ZERO lateral mixing (neither conv nor GroupNorm)."""

    def __init__(self, base_ch: int = 24, gru_hidden: int = 24):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, base_ch, kernel_size=5, padding=2, padding_mode="reflect"),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
        )
        self.b1 = ResBlock1DVertical(base_ch, dilation_t=1)
        self.b2 = ResBlock1DVertical(base_ch, dilation_t=2)
        self.b3 = ResBlock1DVertical(base_ch, dilation_t=4)
        self.b4 = ResBlock1DVertical(base_ch, dilation_t=2)
        self.v_gru = nn.GRU(base_ch, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.fuse = nn.Sequential(
            nn.Conv1d(base_ch + 2 * gru_hidden, base_ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
            nn.Conv1d(base_ch, 1, kernel_size=1),
        )

    def forward(self, section: torch.Tensor) -> torch.Tensor:
        nt, nx = section.shape
        t_coord = torch.linspace(0.0, 1.0, nt, device=section.device, dtype=section.dtype).unsqueeze(1).expand(nt, nx)
        # Transpose to (X, 2, T) so GroupNorm & Conv1d are 100% trace-independent
        inp = torch.stack([section.transpose(0, 1), t_coord.transpose(0, 1)], dim=1)  # (X, 2, T)
        h = self.b4(self.b3(self.b2(self.b1(self.stem(inp)))))  # (X, C, T)
        g_seq, _ = self.v_gru(h.transpose(1, 2))  # (X, T, 2*H)
        g_map = g_seq.transpose(1, 2)  # (X, 2*H, T)
        delta = self.fuse(torch.cat([h, g_map], dim=1)).squeeze(1).transpose(0, 1)  # (T, X)
        return section + delta


def _est_sigma(D_obs: np.ndarray) -> float:
    rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y = D_obs / rms
    d2 = Y[2:, :] - 2.0 * Y[1:-1, :] + Y[:-2, :]
    return float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))


def train_generic_us(model: nn.Module, is_1d_matched: bool, D_obs: np.ndarray, L_Q: np.ndarray,
                     Tw: np.ndarray, slope: np.ndarray, coh: np.ndarray,
                     lam_l1: float, mu_l2: float, lam_lat: float, lat_type: str,
                     epochs: int, lr: float, seed: int, dev) -> np.ndarray:
    set_deterministic_seed(seed)
    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_t = torch.tensor(D_obs / obs_scale, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(Tw, dtype=torch.float32, device=dev)
    p_t = torch.tensor(slope, dtype=torch.float32, device=dev)
    c_t = torch.tensor(coh, dtype=torch.float32, device=dev)

    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.15)

    chunk_nx, stride = 128, 112
    tiles = []
    pos = 0
    while pos < nx:
        end = min(pos + chunk_nx, nx)
        tiles.append((max(0, end - chunk_nx), end))
        if end == nx:
            break
        pos += stride

    best_l = float("inf")
    best_s = None
    for _ in range(epochs):
        model.train()
        ep_l = 0.0
        for x0, x1 in tiles:
            opt.zero_grad(set_to_none=True)
            y_sub = Y_t[:, x0:x1]
            pred_sub = model(y_sub) if is_1d_matched else model(y_sub, p_t[:, x0:x1], c_t[:, x0:x1])
            loss, _ = _compute_physics_loss_general(pred_sub, y_sub, Tw_t, lam_l1, mu_l2, L_Q=Lq_t)
            if lam_lat > 0.0 and lat_type == "dip":
                loss = loss + lam_lat * dip_steered_lateral_loss(pred_sub, p_t[:, x0:x1], c_t[:, x0:x1])
            elif lam_lat > 0.0 and lat_type == "iso":
                loss = loss + lam_lat * isotropic_lateral_loss(pred_sub)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_l += float(loss.detach().cpu().item())
        sched.step()
        cur = ep_l / len(tiles)
        if cur < best_l:
            best_l = cur
            best_s = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_s is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_s.items()})
    model.eval()
    with torch.no_grad():
        out_s = model(Y_t) if is_1d_matched else model(Y_t, p_t, c_t)
        pred_np = out_s.cpu().numpy().astype(np.float64) * obs_scale
    del model, opt
    torch.cuda.empty_cache()
    return pred_np


def solve_aci_1d_time_weighted_oracle(D_obs: np.ndarray, D_sta: np.ndarray, L_Q: np.ndarray,
                                      Tw: np.ndarray, blind_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Give classical 1D ACI the EXACT same time-balance weight Tw that PCDL received:
        min_d ||Tw * (L_Q d - y)||_2^2 + mu ||d||_2^2
    """
    WL = Tw[:, None] * L_Q
    WY = Tw[:, None] * D_obs
    eigvals, V = np.linalg.eigh(WL.T @ WL)
    eigvals = np.maximum(eigvals, 0.0)
    VtRHS = V.T @ (WL.T @ WY)
    best_mse, best_mu, best_x = float("inf"), 1e-2, D_obs
    for mu in np.logspace(-5, 1.5, 45):
        cand = V @ (VtRHS / (eigvals[:, None] + mu))
        mse = float(np.mean((cand[:, blind_mask] - D_sta[:, blind_mask]) ** 2))
        if mse < best_mse:
            best_mse, best_mu, best_x = mse, float(mu), cand
    return best_x, best_mu


def solve_aci_2d_dip_oracle(D_obs: np.ndarray, D_sta: np.ndarray, L_Q: np.ndarray,
                            slope: np.ndarray, coh: np.ndarray, blind_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Oracle ceiling of classical 2D dip-steered linear inversion (no flat-trace-600 selection bias)."""
    best_mse, best_cfg, best_x = float("inf"), {}, D_obs
    for mu_t in (0.002, 0.008, 0.025, 0.08):
        for mu_dip in (0.01, 0.05, 0.2, 0.6):
            cand = aci_2d_dip_solve(D_obs, L_Q, slope=slope, coherency=coh, mu_t=mu_t, mu_dip=mu_dip, maxiter=55)
            mse = float(np.mean((cand[:, blind_mask] - D_sta[:, blind_mask]) ** 2))
            if mse < best_mse:
                best_mse, best_cfg, best_x = mse, {"mu_t": mu_t, "mu_dip": mu_dip}, cand
    return best_x, best_cfg


def main():
    dev = get_device()
    t0 = time.perf_counter()
    report = {"device": str(dev)}

    for reg_key, snr_db, base_seed in [("15db", 15.0, 20261224), ("5db", 5.0, 20261225)]:
        print(f"\n=== RED-TEAM CONFOUNDER AUDIT: Marmousi-II {reg_key} ===", flush=True)
        bm = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=base_seed)
        nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
        D_sta, D_obs, L_Q = bm["D_sta"], bm["D_obs"], bm["L_Q"]
        blind_mask, fault_mask, gentle_mask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]

        sig_g = (3.5, 1.8) if snr_db >= 10.0 else (5.0, 2.5)
        sig_s = (12.0, 4.0) if snr_db >= 10.0 else (16.0, 6.0)
        slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=sig_g, sigma_smooth=sig_s, max_slope=3.5)
        sigma_est = _est_sigma(D_obs)
        Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0 if snr_db >= 10.0 else 3.0)
        lam_l1 = 0.005
        mu_l2 = 0.05 * max(sigma_est, 0.05)
        lam_lat = 0.45 * max(sigma_est, 0.10)

        def ev(pred):
            return evaluate_2d_synthetic(pred, D_sta, D_obs, dt, blind_mask, fault_mask, gentle_mask, 399)

        reg = {}

        # 1. Strictly 1D matched-architecture control (ZERO lateral mixing!)
        m1d_ctrl = PCDL1DMatchedResBiGRU(base_ch=24, gru_hidden=24)
        n_p1d = sum(p.numel() for p in m1d_ctrl.parameters())
        # Verify strictly 1D zero lateral leakage before training
        with torch.no_grad():
            xa = torch.randn(32, 8)
            xb = xa.clone(); xb[:, 3] += 2.0; xb[:, 5] -= 2.0
            assert float(torch.max(torch.abs(m1d_ctrl(xa)[:, 4] - m1d_ctrl(xb)[:, 4]))) < 1e-6
        p_1d_ctrl = train_generic_us(
            m1d_ctrl, True, D_obs, L_Q, Tw, slope_obs, coh_obs,
            lam_l1, mu_l2, 0.0, "none", 180, 2.0e-3, base_seed + 701, dev
        )
        reg["PCDL_1D_MatchedResBiGRU_US"] = {**ev(p_1d_ctrl), "n_params": int(n_p1d)}

        # 2. Time-weighted 1D classical ACI [Oracle] (same T_weight as PCDL!)
        p_aci_tw, mu_tw = solve_aci_1d_time_weighted_oracle(D_obs, D_sta, L_Q, Tw, blind_mask)
        reg["ACI_1D_TimeWeighted_Oracle"] = {**ev(p_aci_tw), "mu": mu_tw}

        # 3. Classical 2D dip-steered ACI_2D_Dip [Oracle] (no flat-trace-600 bias!)
        p_dip_or, cfg_dip = solve_aci_2d_dip_oracle(D_obs, D_sta, L_Q, slope_obs, coh_obs, blind_mask)
        reg["ACI_2D_Dip_Oracle"] = {**ev(p_dip_or), **cfg_dip}

        # 4. Multi-seed stability check (3 seeds) for StructNet vs IsoSmooth
        struct_seeds = []
        iso_seeds = []
        for s_off in (104, 801, 802):
            ps = train_generic_us(
                PCDL2DStructNet(24, 24, True), False, D_obs, L_Q, Tw, slope_obs, coh_obs,
                lam_l1, mu_l2, lam_lat, "dip", 180, 2.0e-3, base_seed + s_off, dev
            )
            struct_seeds.append(ev(ps))
            pi = train_generic_us(
                PCDL2DStructNet(24, 24, False), False, D_obs, L_Q, Tw, slope_obs, coh_obs,
                lam_l1, mu_l2, lam_lat, "iso", 180, 2.0e-3, base_seed + s_off, dev
            )
            iso_seeds.append(ev(pi))

        def summarize_seeds(lst):
            out_s = {}
            for k in ("snr_blind", "snr_shallow", "snr_deep", "snr_fault", "snr_gentle"):
                vals = [x[k] for x in lst]
                out_s[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "vals": [round(v, 3) for v in vals]}
            return out_s

        reg["StructNet_3seeds"] = summarize_seeds(struct_seeds)
        reg["IsoSmooth_3seeds"] = summarize_seeds(iso_seeds)

        for k in ("PCDL_1D_MatchedResBiGRU_US", "ACI_1D_TimeWeighted_Oracle", "ACI_2D_Dip_Oracle"):
            m = reg[k]
            print(
                f"  {k:30s} | blind={m['snr_blind']:6.2f} | shal={m['snr_shallow']:6.2f} | "
                f"deep={m['snr_deep']:6.2f} | fault={m['snr_fault']:6.2f} | gentle={m['snr_gentle']:6.2f}",
                flush=True,
            )
        for lbl, key in [("StructNet (3 seeds)", "StructNet_3seeds"), ("IsoSmooth (3 seeds)", "IsoSmooth_3seeds")]:
            s = reg[key]
            print(
                f"  {lbl:30s} | blind={s['snr_blind']['mean']:5.2f}±{s['snr_blind']['std']:.2f} | "
                f"deep={s['snr_deep']['mean']:5.2f}±{s['snr_deep']['std']:.2f} | "
                f"fault={s['snr_fault']['mean']:5.2f}±{s['snr_fault']['std']:.2f} | "
                f"gentle={s['snr_gentle']['mean']:5.2f}±{s['snr_gentle']['std']:.2f}",
                flush=True,
            )
        report[reg_key] = reg

    report["elapsed_s"] = float(time.perf_counter() - t0)
    out_p = ROOT / "results" / "redteam_confounder_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[REDTEAM] Saved {out_p} in {report['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
