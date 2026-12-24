"""v2 Benchmark datasets with 2-zone stratified validation and field dominant-frequency datum."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter

from physics_ops import (
    add_gaussian_noise_snr,
    build_attenuation_matrix,
    estimate_coherence_band,
    ricker_wavelet,
)

MARMOUSI2_MAT = Path(r"D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2\marmousi2_vp_12p5m_full.mat")
VOLVE_CURTAIN_MAT = Path(
    r"D:\ChatGPT\研究\地震衰减补偿研究\specslope_q_volve_20261028\cache\inputs"
    r"\field_vsp_volve_f11_20261026\inputs\posthoc_curtain.mat"
)
VOLVE_META_JSON = Path(
    r"D:\ChatGPT\研究\地震衰减补偿研究\field_vsp_volve_f11_20261026\inputs\posthoc_curtain_meta.json"
)
VOLVE_REFS_MAT = Path(
    r"D:\ChatGPT\研究\地震衰减补偿研究\multiwell_tie_volve_20261028\cache\inputs"
    r"\field_vsp_volve_f11_20261026\analysis\posthoc_references.mat"
)


def make_sparse_1d_benchmark(
    q_values: Tuple[int, ...] = (400, 200, 100, 50, 25),
    snr_db: float | None = None,
    seed: int = 20261224,
) -> Dict[str, object]:
    dt, nt, f0 = 0.001, 1000, 30.0
    t = np.arange(nt, dtype=np.float64) * dt
    refl = np.zeros(nt, dtype=np.float64)
    for ti in (0.1, 0.3, 0.5, 0.7, 0.9):
        refl[int(round(ti / dt))] = 0.2
    wav = ricker_wavelet(f0=f0, dt=dt, duration=0.128)
    d_sta = np.convolve(refl, wav, mode="same")

    rng = np.random.default_rng(seed)
    cases = {}
    for q in q_values:
        L_Q = build_attenuation_matrix(nt=nt, dt=dt, q_profile=float(q))
        d_clean_att = L_Q @ d_sta
        d_obs = add_gaussian_noise_snr(d_clean_att, snr_db=snr_db, rng=rng) if snr_db is not None else d_clean_att.copy()
        cases[int(q)] = {"Q": float(q), "L_Q": L_Q, "d_sta": d_sta.copy(), "d_clean_att": d_clean_att, "d_obs": d_obs}
    return {"dt": dt, "nt": nt, "f0": f0, "t": t, "d_sta": d_sta, "snr_db": snr_db, "cases": cases}


def make_marmousi2_benchmark(
    q_const: float = 50.0,
    snr_db: float = 15.0,
    seed: int = 20261224,
    nx_target: int = 700,
    nt_target: int = 1200,
    dt: float = 0.001,
    f0: float = 30.0,
) -> Dict[str, object]:
    if not MARMOUSI2_MAT.exists():
        raise FileNotFoundError(f"Missing Marmousi-II file: {MARMOUSI2_MAT}")

    mat = sio.loadmat(str(MARMOUSI2_MAT))
    vp_full = np.asarray(mat["vp_12p5"], dtype=np.float64)
    dx_m = float(np.asarray(mat["dx_m"]).ravel()[0])

    vp_sub = vp_full[:, 330 : 330 + nx_target]
    nz, nx = vp_sub.shape
    twt_depth = np.zeros((nz, nx), dtype=np.float64)
    twt_depth[1:, :] = np.cumsum(2.0 * dx_m / (0.5 * (vp_sub[:-1, :] + vp_sub[1:, :])), axis=0)

    t_grid = np.arange(nt_target, dtype=np.float64) * dt
    t_query = 0.65 + t_grid
    vp_time = np.empty((nt_target, nx), dtype=np.float64)
    for j in range(nx):
        vp_time[:, j] = np.interp(t_query, twt_depth[:, j], vp_sub[:, j])

    imp = np.power(np.maximum(vp_time, 1000.0), 1.25)
    refl = np.zeros_like(imp)
    refl[1:, :] = np.clip((imp[1:, :] - imp[:-1, :]) / np.maximum(imp[1:, :] + imp[:-1, :], 1e-12), -0.35, 0.35)

    wav = ricker_wavelet(f0=f0, dt=dt, duration=0.128)
    D_sta = np.empty_like(refl)
    for j in range(nx):
        D_sta[:, j] = np.convolve(refl[:, j], wav, mode="same")
    D_sta *= 0.4 / max(float(np.percentile(np.abs(D_sta), 99.8)), 1e-12)

    L_Q = build_attenuation_matrix(nt=nt_target, dt=dt, q_profile=float(q_const))
    D_clean_att = L_Q @ D_sta
    rng = np.random.default_rng(seed)
    D_obs = add_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng)

    dvp_dx = np.abs(np.gradient(vp_time, axis=1))
    col_complexity = np.mean(dvp_dx, axis=0)
    fault_mask = col_complexity >= float(np.percentile(col_complexity, 65))
    gentle_mask = col_complexity <= float(np.percentile(col_complexity, 35))

    # v2 Fix: 2-zone stratified validation (1 fault-core trace + 1 gentle-flank trace)
    # Pick deterministic fault val trace near trace 300 (strictly inside fault_mask)
    fault_indices = np.where(fault_mask)[0]
    val_fault_idx = int(fault_indices[int(np.argmin(np.abs(fault_indices - 300)))])
    gentle_indices = np.where(gentle_mask)[0]
    val_gentle_idx = int(gentle_indices[int(np.argmin(np.abs(gentle_indices - 599)))])

    train_idx = [99]
    val_indices = sorted({val_fault_idx, val_gentle_idx})
    blind_mask = np.ones(nx, dtype=bool)
    blind_mask[train_idx] = False
    blind_mask[val_indices] = False

    return {
        "dt": dt,
        "nt": nt_target,
        "nx": nx,
        "f0": f0,
        "t": t_grid,
        "Q_true": float(q_const),
        "snr_db": float(snr_db),
        "D_sta": D_sta,
        "D_clean_att": D_clean_att,
        "D_obs": D_obs,
        "L_Q": L_Q,
        "train_idx": train_idx,
        "val_indices": val_indices,
        "blind_mask": blind_mask,
        "fault_mask": fault_mask,
        "gentle_mask": gentle_mask,
    }


def make_marmousi2_variable_q_benchmark(snr_db: float = 15.0, seed: int = 20261225) -> Dict[str, object]:
    base = make_marmousi2_benchmark(q_const=50.0, snr_db=snr_db, seed=seed)
    nt, nx, dt = int(base["nt"]), int(base["nx"]), float(base["dt"])
    D_sta = np.asarray(base["D_sta"], dtype=np.float64)
    t_norm = np.linspace(0.0, 1.0, nt)[:, None]
    x_norm = np.linspace(0.0, 1.0, nx)[None, :]

    Q_field = 45.0 + 40.0 * t_norm + 10.0 * np.sin(np.pi * x_norm)
    anomaly = np.exp(-(((t_norm - 0.45) / 0.16) ** 2 + ((x_norm - 0.50) / 0.14) ** 2))
    Q_field = gaussian_filter(np.clip(Q_field - 25.0 * anomaly, 30.0, 100.0), sigma=(15.0, 15.0))

    n_blocks = 25
    edges = np.linspace(0, nx, n_blocks + 1, dtype=int)
    D_clean_att = np.empty_like(D_sta)
    L_blocks = []
    for b in range(n_blocks):
        j0, j1 = int(edges[b]), int(edges[b + 1])
        q_prof = np.mean(Q_field[:, j0:j1], axis=1)
        Lb = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_prof)
        D_clean_att[:, j0:j1] = Lb @ D_sta[:, j0:j1]
        L_blocks.append((j0, j1, Lb))

    rng = np.random.default_rng(seed)
    D_obs = add_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng)
    q_hm = float(1.0 / np.mean(1.0 / Q_field))
    L_const = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_hm)

    base.update(
        {
            "Q_field": Q_field,
            "Q_harm_mean": q_hm,
            "D_clean_att": D_clean_att,
            "D_obs": D_obs,
            "L_Q_const_approx": L_const,
            "L_blocks": L_blocks,
        }
    )
    return base


def load_volve_f11a_field_benchmark() -> Dict[str, object]:
    """Load real Volve F-11A curtain with unsupervised dominant-frequency f_ref datum."""
    for p in (VOLVE_CURTAIN_MAT, VOLVE_META_JSON, VOLVE_REFS_MAT):
        if not p.exists():
            raise FileNotFoundError(f"Missing Volve field file: {p}")

    curtain = sio.loadmat(str(VOLVE_CURTAIN_MAT))
    meta = json.loads(VOLVE_META_JSON.read_text(encoding="utf-8"))
    refs = sio.loadmat(str(VOLVE_REFS_MAT))

    D_raw = np.asarray(curtain["D"], dtype=np.float64)
    tw = np.asarray(curtain["tw"], dtype=np.float64).ravel()
    dt = float(tw[1] - tw[0])
    nt, nx = D_raw.shape
    well_trace_idx = np.clip(np.asarray(curtain["idx"], dtype=np.int64).ravel() - 1, 0, nx - 1)
    amp_scale = float(np.std(D_raw))
    D_obs = D_raw / max(amp_scale, 1e-12)

    q_layers = np.asarray(meta["Q_VSP"], dtype=np.float64)
    vp_layers = np.asarray(meta["vp"], dtype=np.float64)
    h_layers = np.asarray(meta["h"], dtype=np.float64)
    bounds = np.r_[0.0, np.cumsum(2.0 * h_layers / vp_layers[: len(h_layers)]), np.inf]
    q_profile = np.array(
        [q_layers[min(max(int(np.searchsorted(bounds, ti, side="right") - 1), 0), len(q_layers) - 1)] for ti in tw],
        dtype=np.float64,
    )

    # v2 Fix: Estimate f_dom and effective coherence band f_max STRICTLY UNSUPERVISED from D_obs
    # Use full-window coherence for f_max and shallow-to-mid dominant spectral centroid/peak for f_ref
    band_shallow = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(0, int(np.searchsorted(tw, 2.0))), min_fmax_hz=45.0)
    band_deep = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(int(np.searchsorted(tw, 2.0)), nt), min_fmax_hz=42.0)
    # Use shallow dominant centroid (typically ~22 Hz on Volve) as phase reference datum
    # Compute amplitude-weighted centroid on 8-50 Hz shallow window for rock-solid datum alignment
    win_s = slice(0, int(np.searchsorted(tw, 2.0)))
    sp_s = np.mean(np.abs(np.fft.rfft(D_obs[win_s] * np.hanning(win_s.stop)[:, None], n=1024, axis=0)), axis=1)
    fr_s = np.fft.rfftfreq(1024, d=dt)
    ms = (fr_s >= 8.0) & (fr_s <= 50.0)
    f_ref_dom = float(np.sum(fr_s[ms] * sp_s[ms]) / max(float(np.sum(sp_s[ms])), 1e-30))

    L_Q_dom = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_profile, f_ref=f_ref_dom, t_offset=0.0)

    ref1 = np.asarray(refs["ref1"], dtype=np.float64).ravel()
    w1 = np.asarray(refs["w1"], dtype=np.float64).ravel()
    ref_mask = np.isfinite(ref1) & (w1 > 0.1)

    return {
        "dt": dt,
        "nt": nt,
        "nx": nx,
        "tw": tw,
        "D_raw": D_raw,
        "D_obs": D_obs,
        "amp_scale": amp_scale,
        "q_profile": q_profile,
        "q_harm_mean": float(1.0 / np.mean(1.0 / q_profile)),
        "f_ref_dom": f_ref_dom,
        "band_shallow": band_shallow,
        "band_deep": band_deep,
        "L_Q": L_Q_dom,
        "well_trace_idx": well_trace_idx,
        "ref1": ref1,
        "w1": w1,
        "ref_mask": ref_mask,
        "meta": meta,
    }
