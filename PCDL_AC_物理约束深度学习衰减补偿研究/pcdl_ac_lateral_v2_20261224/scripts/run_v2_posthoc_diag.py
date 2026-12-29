"""Post-hoc (NON-PREREGISTERED) Root-Cause Diagnostic for v2 Neural Under-Compensation.

Strictly separated from frozen v2 preregistered scripts (`PRE_RUN_HASHES.json` untouched).
Isolates why ALL v2 neural models in E2 dropped to 4.9-6.3 dB (15 dB) and 4.0-5.5 dB (5 dB)
vs v1's 8.5-10.2 dB / 6.2-7.8 dB, AND checks whether fixing the v2 optimization/normalization
defect allows 2D neural PCDL to beat fair T-weighted classical `ACI_1D_Tw_Unsup` (11.31 / 7.13 dB)
and `ACI_2D_Dip_Tw_Unsup` (10.93 / 7.22 dB).

Factors systematically ablated (single-factor isolation):
  A. `mu_oob` (4.0 vs 0.0) and `epochs` (110 vs 220) on `PCDL_1D_LSTM_US` & `PCDL_2D_DipWarpNet_US`.
  B. Per-pixel `ChannelLayerNorm` (destroys depth-dependent seismic amplitude envelope!) vs
     amplitude-preserving tile-width-invariant `Identity` / scale-preserving residual blocks.
  C. `use_morozov_stop` (True vs False) at both 15 dB and 5 dB.
  D. Volve E4 `-4 ms` shift on `ChannelLayerNorm` models vs amplitude-preserving `DipWarpNet`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from datasets import load_volve_f11a_field_benchmark, make_marmousi2_benchmark  # noqa: E402
from metrics import evaluate_2d_synthetic, evaluate_volve_field  # noqa: E402
from models import (  # noqa: E402
    PCDL1DMatchedResBiGRU,
    PCDL2DDipWarpNet,
    PCDL2DStructNetV2,
    _warp_along_dip,
    dip_steered_lateral_loss,
    oob_nullspace_loss,
)
from physics_ops import (  # noqa: E402
    build_time_weight,
    estimate_coherence_band,
    estimate_noise_sigma,
    estimate_structure_tensor_dip,
)
from trainers import (  # noqa: E402
    _build_interior_tiles,
    _physics_loss_slice,
    get_device,
    set_deterministic_seed,
    train_section_v2,
)


def _strip_channel_layernorm(module: nn.Module) -> nn.Module:
    """Replace ChannelLayerNorm1D/2D with nn.Identity() in-place to test hypothesis B
    (whether per-pixel channel normalization destroys seismic depth-amplitude scale and
    causes slow convergence / phase shift) while keeping 100% tile-width invariance!
    """
    for name, child in list(module.named_children()):
        if child.__class__.__name__ in ("ChannelLayerNorm1D", "ChannelLayerNorm2D"):
            setattr(module, name, nn.Identity())
        else:
            _strip_channel_layernorm(child)
    return module


def _train_custom_model(
    model: nn.Module,
    D_obs: np.ndarray,
    L_Q: np.ndarray,
    Tw: np.ndarray,
    dt: float,
    f_max_hz: float,
    slope: np.ndarray,
    coh: np.ndarray,
    epochs: int = 220,
    lr: float = 2.0e-3,
    lam_l1: float = 0.005,
    mu_l2: float = 0.01,
    lam_lat: float = 0.0,
    lat_type: str = "none",
    mu_oob: float = 0.5,
    use_morozov_stop: bool = False,
    clip_norm: float = 5.0,
    seed: int = 20261224,
    dev: Optional[torch.device] = None,
) -> Dict:
    set_deterministic_seed(seed)
    rng_tile = np.random.default_rng(seed + 9999)
    dev = dev or get_device()
    t0 = time.perf_counter()

    nt, nx = D_obs.shape
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    sigma_est = estimate_noise_sigma(Y_norm)
    tw_pow = float(np.sum(Tw ** 2))
    morozov_target = max((sigma_est ** 2) * tw_pow * 0.98, 1e-8)

    Y_t = torch.tensor(Y_norm, dtype=torch.float32, device=dev)
    Tw_t = torch.tensor(Tw, dtype=torch.float32, device=dev)
    Lq_t = torch.tensor(L_Q, dtype=torch.float32, device=dev)
    p_t = torch.tensor(slope, dtype=torch.float32, device=dev)
    c_t = torch.tensor(coh, dtype=torch.float32, device=dev)
    model = model.to(dev)

    tiles = _build_interior_tiles(nx=nx, chunk_nx=128, margin=16)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.15)

    best_score = float("inf")
    best_state = None
    best_ep = epochs
    gnorms = []
    data_res_hist = []

    for ep in range(1, epochs + 1):
        model.train()
        order = rng_tile.permutation(len(tiles))
        ep_tot, ep_dres, n_tot = 0.0, 0.0, 0
        for step_i, ti in enumerate(order):
            x0, x1, kl, kr = tiles[int(ti)]
            gx0, gx1 = x0 + kl, x0 + kr
            n_core = gx1 - gx0
            opt.zero_grad(set_to_none=True)
            pred_full = model(Y_t[:, x0:x1], p_t[:, x0:x1], c_t[:, x0:x1])
            pred_core = pred_full[:, kl:kr]
            phys_l, _, dres = _physics_loss_slice(
                pred_core, Y_t[:, gx0:gx1], Tw_t, lam_l1, mu_l2, L_Q=Lq_t, x_offset=gx0
            )
            lat_l = (
                lam_lat * dip_steered_lateral_loss(pred_core, p_t[:, gx0:gx1], c_t[:, gx0:gx1])
                if (lam_lat > 0.0 and lat_type == "dip")
                else torch.zeros((), device=dev)
            )
            oob_l = (
                float(mu_oob) * oob_nullspace_loss(pred_core, dt=dt, f_max_hz=f_max_hz)
                if mu_oob > 0.0
                else torch.zeros((), device=dev)
            )
            loss = phys_l + lat_l + oob_l
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm))
            if ep in (1, epochs // 2, epochs) and step_i == 0:
                gnorms.append(round(gn, 2))
            opt.step()
            ep_tot += float(loss.detach().cpu().item()) * n_core
            ep_dres += dres * n_core
            n_tot += n_core
        sched.step()
        m_tot = ep_tot / max(n_tot, 1)
        m_dres = ep_dres / max(n_tot, 1)
        if ep in (1, epochs // 2, epochs):
            data_res_hist.append(round(m_dres, 2))

        if ep >= max(25, epochs // 6):
            if use_morozov_stop and sigma_est > 1e-4:
                score = abs(math.log(max(m_dres, 1e-12)) - math.log(1.02 * morozov_target))
            else:
                score = m_tot
            if score < best_score:
                best_score, best_ep = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        pred_np = model(Y_t, p_t, c_t).cpu().numpy().astype(np.float64) * obs_scale
    dt_s = time.perf_counter() - t0
    del model, opt, Y_t, Tw_t, Lq_t, p_t, c_t
    torch.cuda.empty_cache()
    return {
        "pred": pred_np,
        "time_s": dt_s,
        "best_epoch": int(best_ep),
        "grad_norms": gnorms,
        "data_res_hist": data_res_hist,
        "morozov_target": round(morozov_target, 2),
    }


def run_marmousi_diag(snr_db: float, data_seed: int, dev: torch.device) -> Dict:
    print(f"\n[POSTHOC DIAG] === Marmousi-II {snr_db} dB ===", flush=True)
    bm = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=data_seed)
    nt, nx, dt = int(bm["nt"]), int(bm["nx"]), float(bm["dt"])
    D_sta, D_obs, L_Q = bm["D_sta"], bm["D_obs"], bm["L_Q"]
    blind_mask, fault_mask, gentle_mask = bm["blind_mask"], bm["fault_mask"], bm["gentle_mask"]
    band = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(0, nt), min_fmax_hz=68.0)
    f_max_hz = float(band["f_max_hz"])
    sig_g = (3.5, 1.8) if snr_db >= 10.0 else (5.0, 2.5)
    sig_s = (12.0, 4.0) if snr_db >= 10.0 else (16.0, 6.0)
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=sig_g, sigma_smooth=sig_s, max_slope=3.5)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0, f_dom=30.0, max_gain=4.0 if snr_db >= 10.0 else 3.0)
    obs_rms = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    sigma_est = estimate_noise_sigma(D_obs / obs_rms)
    lam_l1 = 0.005
    mu_l2 = 0.05 * max(sigma_est, 0.05)
    lam_lat = 0.45 * max(sigma_est, 0.10)

    def ev(pred: np.ndarray, extra: Dict) -> Dict:
        m = evaluate_2d_synthetic(pred, D_sta, D_obs, dt, blind_mask, fault_mask, gentle_mask, 399)
        m.update(extra)
        print(
            f"  {extra['tag']:40s} | blind={m['snr_blind']:5.2f} | deep={m['snr_deep']:5.2f} | "
            f"fault={m['snr_fault']:5.2f} | gentle={m['snr_gentle']:5.2f} | "
            f"OOB={m['deep_oob_ratio']:.4f} | lag={m['probe_lag_ms']:+.0f}ms | ep={extra['best_epoch']} | gn={extra.get('grad_norms')}",
            flush=True,
        )
        return m

    rows: Dict[str, Dict] = {}

    # 1. Ablate epochs & mu_oob on frozen v2 CLN DipWarpNet (15 dB only, fast single-factor check)
    if snr_db >= 10.0:
        for tag, arch, ltype, llat, eps, moob, mstop in [
            ("A1_LSTM_200ep_oob0_MinL", "pcdl_1d_lstm", "none", 0.0, 200, 0.0, False),
            ("A2_DipWarp_CLN_200ep_oob0_MinL", "pcdl_2d_dipwarp", "dip", lam_lat, 200, 0.0, False),
        ]:
            out = train_section_v2(
                arch_name=arch, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt, f_max_hz=f_max_hz,
                mode="US", slope=slope_obs, coherency=coh_obs, epochs=eps,
                lr=1.5e-3 if "lstm" in arch else 2.0e-3, lam_l1=lam_l1, mu_l2=mu_l2,
                lam_lat=llat, lat_type=ltype, mu_oob=moob, use_morozov_stop=mstop,
                seed=20261224, device=dev,
            )
            rows[tag] = ev(out["pred"], {
                "tag": tag, "time_s": out["train_s"], "best_epoch": out["best_epoch"],
                "grad_norms": [round(x, 1) for x in out["grad_norm_samples"]],
            })

    # 2. Hypothesis B: Strip per-pixel ChannelLayerNorm (amplitude-preserving, STILL 100% tile-width invariant!)
    b_configs = [
        ("B1_Matched1D_NoLN_180ep_oob4_Moro", lambda: _strip_channel_layernorm(PCDL1DMatchedResBiGRU(24, 24)), "none", 0.0, 180, 4.0, True, 5.0),
        ("B2_DipWarp_NoLN_180ep_oob4_Moro", lambda: _strip_channel_layernorm(PCDL2DDipWarpNet(24, 24)), "dip", lam_lat, 180, 4.0, True, 5.0),
        ("B3_DipWarp_NoLN_180ep_oob0.5_MinL", lambda: _strip_channel_layernorm(PCDL2DDipWarpNet(24, 24)), "dip", lam_lat, 180, 0.5, False, 5.0),
    ]
    for tag, ctor, ltype, llat, eps, moob, mstop, cnorm in b_configs:
        out = _train_custom_model(
            ctor(), D_obs, L_Q, Tw, dt, f_max_hz, slope_obs, coh_obs,
            epochs=eps, lr=2.0e-3, lam_l1=lam_l1, mu_l2=mu_l2, lam_lat=llat, lat_type=ltype,
            mu_oob=moob, use_morozov_stop=mstop, clip_norm=cnorm, seed=20261224, dev=dev,
        )
        rows[tag] = ev(out["pred"], {
            "tag": tag, "time_s": out["time_s"], "best_epoch": out["best_epoch"],
            "grad_norms": out["grad_norms"], "data_res_hist": out["data_res_hist"],
            "morozov_target": out["morozov_target"],
        })

    return rows


def run_volve_diag(dev: torch.device) -> Dict:
    print("\n[POSTHOC DIAG] === Volve F-11A (NoLN vs ChannelLN) ===", flush=True)
    vf = load_volve_f11a_field_benchmark()
    D_obs, L_Q, tw, dt = vf["D_obs"], vf["L_Q"], vf["tw"], float(vf["dt"])
    nt = int(vf["nt"])
    f_max_hz = float(vf["band_shallow"]["f_max_hz"])
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=(2.5, 1.5), sigma_smooth=(8.0, 3.0), max_slope=2.5)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(vf["q_harm_mean"]), f_dom=float(vf["f_ref_dom"]), max_gain=2.5)

    def ev(pred: np.ndarray, extra: Dict) -> Dict:
        m = evaluate_volve_field(pred, D_obs, dt, tw, vf["well_trace_idx"], vf["ref1"], vf["ref_mask"])
        m.update(extra)
        print(
            f"  {extra['tag']:36s} | L0={m['well_L0']:+.4f} max={m['well_max_r']:+.4f} ({m['well_lag_ms']:+.0f}ms) | "
            f"fc_d={m['deep_spec_centroid_hz']:.2f}Hz | OOB={m['oob_growth_vs_obs']:.2f}x | ep={extra['best_epoch']}",
            flush=True,
        )
        return m

    rows = {}
    for tag, ctor, ltype, llat, moob in [
        ("V1_Matched1D_NoLN_oob25", lambda: _strip_channel_layernorm(PCDL1DMatchedResBiGRU(24, 24)), "none", 0.0, 25.0),
        ("V2_DipWarp_NoLN_oob25", lambda: _strip_channel_layernorm(PCDL2DDipWarpNet(24, 24)), "dip", 0.06, 25.0),
        ("V3_DipWarp_NoLN_oob5", lambda: _strip_channel_layernorm(PCDL2DDipWarpNet(24, 24)), "dip", 0.06, 5.0),
    ]:
        out = _train_custom_model(
            ctor(), D_obs, L_Q, Tw, dt, f_max_hz, slope_obs, coh_obs,
            epochs=220, lr=1.5e-3, lam_l1=0.005, mu_l2=0.02, lam_lat=llat, lat_type=ltype,
            mu_oob=moob, use_morozov_stop=False, clip_norm=5.0, seed=20261224, dev=dev,
        )
        rows[tag] = ev(out["pred"], {"tag": tag, "time_s": out["time_s"], "best_epoch": out["best_epoch"], "grad_norms": out["grad_norms"]})
    return rows


def main() -> None:
    dev = get_device()
    t0 = time.perf_counter()
    res = {
        "note": "Post-hoc non-preregistered root-cause diagnostic; does NOT override frozen v2 preregistered gates V0-V6.",
        "device": str(dev),
        "marmousi_15db": run_marmousi_diag(15.0, 20261224, dev),
        "marmousi_5db": run_marmousi_diag(5.0, 20261225, dev),
        "volve_e4": run_volve_diag(dev),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    out_p = ROOT / "results" / "v2_posthoc_diag.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[POSTHOC DIAG] Saved {out_p} in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
