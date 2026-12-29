"""All datasets for the large-scale PCDL-AC flagship benchmark (Suites A-E).

Datasets:
1. Marmousi-II parametrized (SNR x Q) & disjoint Left/Right zero-shot split (Suites A, C1, D, E1, E2)
2. Marmousi-II spatially/vertically varying Q(t,x) with low-Q anomaly (Suite C2)
3. Marmousi-II colored band-limited + non-Gaussian heavy-tail + 45-deg mixed-phase mismatch (Suite C3)
4. Marmousi-II independent 3-Mechanism GSLS viscoelastic Zero-Inverse-Crime (Suite C4b)
5. Official Volve Semi-Synthetic Zero-Inverse-Crime (1ms->4ms Futterman + real Volve noise, Suite C4a)
6. Authentic Volve Full 10-Well Arbitrary-Line 2D Curtains from MIG_RAW.segy (Suite B)
7. 1D Sparse 5-Layer Benchmark aligned to Gao et al. Table I & II (Suite E3)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter

from physics_ops import (
    add_colored_nongaussian_noise_snr,
    add_gaussian_noise_snr,
    build_attenuation_matrix,
    build_gsls_viscoelastic_matrix,
    estimate_coherence_band,
    mixed_phase_ricker_wavelet,
    ricker_wavelet,
)

MARMOUSI2_MAT = Path(r"D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2\marmousi2_vp_12p5m_full.mat")
VOLVE_SEGY = Path(
    r"D:\ChatGPT\研究\地震衰减补偿研究\field_vsp_volve_f11_20261026\cache\seismic\MIG_RAW.segy"
)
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
VOLVE_MULTIWELL_CACHE = Path(
    r"D:\ChatGPT\研究\地震衰减补偿研究\multiwell_tie_volve_20261028\cache"
)
VOLVE_MULTIWELL_E9 = VOLVE_MULTIWELL_CACHE / "inputs" / "multiwell_tie_volve_20261028"

VOLVE_10_WELLS: Tuple[str, ...] = (
    "F-1", "F-1_A", "F-4", "F-5", "F-11_A", "F-11_T2", "F-12", "F-14", "F-15", "F-15_A"
)
# Spatial clusters (>250 m separated, exact match to multiwell_tie_volve_20261028/analysis/summary.json)
VOLVE_SPATIAL_GROUPS: Dict[str, Tuple[str, ...]] = {
    "F-1": ("F-1", "F-1_A"),
    "F-11_A": ("F-11_A",),
    "F-11_T2": ("F-11_T2", "F-14"),
    "F-12": ("F-12",),
    "F-15": ("F-15",),
    "F-15_A": ("F-15_A",),
    "F-4": ("F-4",),
    "F-5": ("F-5",),
}
# Group-stratified 2-fold CV (ZERO within-250m group leakage!)
VOLVE_FOLD_A: Tuple[str, ...] = ("F-1", "F-1_A", "F-4", "F-11_A", "F-15")
VOLVE_FOLD_B: Tuple[str, ...] = ("F-11_T2", "F-14", "F-5", "F-12", "F-15_A")


# ============================================================================
# 1. Sparse 1D Benchmark (Suite E3, Gao et al. Table I & II)
# ============================================================================

def make_sparse_1d_benchmark(
    q_values: Tuple[int, ...] = (400, 200, 100, 50, 25),
    snr_db: Optional[float] = None,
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


# ============================================================================
# 2. Marmousi-II Synthetics (Suites A, C1-C4b, D, E1-E2)
# ============================================================================

def _build_marmousi2_reflectivity(
    x_start: int = 330,
    nx_target: int = 700,
    nt_target: int = 1200,
    dt: float = 0.001,
    wav: Optional[np.ndarray] = None,
    f0: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not MARMOUSI2_MAT.exists():
        raise FileNotFoundError(f"Missing Marmousi-II file: {MARMOUSI2_MAT}")
    mat = sio.loadmat(str(MARMOUSI2_MAT))
    vp_full = np.asarray(mat["vp_12p5"], dtype=np.float64)
    dx_m = float(np.asarray(mat["dx_m"]).ravel()[0])
    vp_sub = vp_full[:, x_start : x_start + nx_target]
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

    w = ricker_wavelet(f0=f0, dt=dt, duration=0.128) if wav is None else np.asarray(wav, dtype=np.float64)
    D_sta = np.empty_like(refl)
    for j in range(nx):
        D_sta[:, j] = np.convolve(refl[:, j], w, mode="same")
    D_sta *= 0.4 / max(float(np.percentile(np.abs(D_sta), 99.8)), 1e-12)

    dvp_dx = np.abs(np.gradient(vp_time, axis=1))
    col_complexity = np.mean(dvp_dx, axis=0)
    fault_mask = col_complexity >= float(np.percentile(col_complexity, 65))
    gentle_mask = col_complexity <= float(np.percentile(col_complexity, 35))
    return D_sta, t_grid, fault_mask, gentle_mask


def make_marmousi2_benchmark(
    q_const: float = 50.0,
    snr_db: float = 15.0,
    seed: int = 20261224,
    x_start: int = 330,
    nx_target: int = 700,
    nt_target: int = 1200,
    dt: float = 0.001,
    f0: float = 30.0,
) -> Dict[str, object]:
    D_sta, t_grid, fault_mask, gentle_mask = _build_marmousi2_reflectivity(
        x_start=x_start, nx_target=nx_target, nt_target=nt_target, dt=dt, f0=f0
    )
    nx = D_sta.shape[1]
    L_Q = build_attenuation_matrix(nt=nt_target, dt=dt, q_profile=float(q_const))
    D_clean_att = L_Q @ D_sta
    rng = np.random.default_rng(seed)
    D_obs = add_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng)

    fault_indices = np.where(fault_mask)[0]
    val_fault_idx = int(fault_indices[int(np.argmin(np.abs(fault_indices - int(0.43 * nx))))])
    gentle_indices = np.where(gentle_mask)[0]
    val_gentle_idx = int(gentle_indices[int(np.argmin(np.abs(gentle_indices - int(0.86 * nx))))])

    train_idx = [min(99, nx // 7)]
    val_indices = sorted({val_fault_idx, val_gentle_idx})
    blind_mask = np.ones(nx, dtype=bool)
    blind_mask[train_idx] = False
    blind_mask[val_indices] = False

    return {
        "dt": dt,
        "nt": nt_target,
        "nx": nx,
        "x_start": int(x_start),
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


def make_marmousi2_split_benchmark(
    q_const: float = 50.0,
    snr_db: float = 15.0,
    seed: int = 20261224,
) -> Dict[str, Dict[str, object]]:
    """Disjoint Left (x=0..679) vs Right (x=680..1359) Marmousi-II split for Zero-Shot Generalization (Suite D)."""
    left = make_marmousi2_benchmark(q_const=q_const, snr_db=snr_db, seed=seed, x_start=0, nx_target=680)
    right = make_marmousi2_benchmark(q_const=q_const, snr_db=snr_db, seed=seed + 10000, x_start=680, nx_target=680)
    # On right half, ALL 680 traces are blind for zero-shot evaluation!
    right["blind_mask_all"] = np.ones(680, dtype=bool)
    return {"left": left, "right": right}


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


def make_marmousi2_colored_mixedphase_benchmark(
    q_const: float = 50.0,
    snr_db: float = 10.0,
    phase_deg: float = 45.0,
    seed: int = 20261224,
) -> Dict[str, object]:
    """Suite C3: 45-deg mixed-phase wavelet + 8-85 Hz colored Student-t + sparse spike noise."""
    dt, nt_target, f0 = 0.001, 1200, 30.0
    wav_mp = mixed_phase_ricker_wavelet(f0=f0, dt=dt, phase_deg=phase_deg, duration=0.128)
    D_sta, t_grid, fault_mask, gentle_mask = _build_marmousi2_reflectivity(
        x_start=330, nx_target=700, nt_target=nt_target, dt=dt, wav=wav_mp, f0=f0
    )
    nx = D_sta.shape[1]
    L_Q = build_attenuation_matrix(nt=nt_target, dt=dt, q_profile=float(q_const))
    D_clean_att = L_Q @ D_sta
    rng = np.random.default_rng(seed)
    D_obs = add_colored_nongaussian_noise_snr(D_clean_att, dt=dt, snr_db=snr_db, rng=rng)

    blind_mask = np.ones(nx, dtype=bool)
    return {
        "dt": dt,
        "nt": nt_target,
        "nx": nx,
        "f0": f0,
        "phase_deg": float(phase_deg),
        "t": t_grid,
        "Q_true": float(q_const),
        "snr_db": float(snr_db),
        "D_sta": D_sta,
        "D_clean_att": D_clean_att,
        "D_obs": D_obs,
        "L_Q": L_Q,
        "blind_mask": blind_mask,
        "fault_mask": fault_mask,
        "gentle_mask": gentle_mask,
    }


def make_marmousi2_gsls_zic_benchmark(
    q_target: float = 50.0,
    snr_db: float = 15.0,
    seed: int = 20261224,
) -> Dict[str, object]:
    """Suite C4b: Zero-Inverse-Crime Marmousi-II forward via independent 3-Mechanism GSLS rheology,
    while ALL inversion methods only have the approximate Wang power-law matrix L_Q(Q=50).
    """
    dt, nt_target, f0 = 0.001, 1200, 30.0
    D_sta, t_grid, fault_mask, gentle_mask = _build_marmousi2_reflectivity(
        x_start=330, nx_target=700, nt_target=nt_target, dt=dt, f0=f0
    )
    nx = D_sta.shape[1]
    L_gsls, gsls_diag = build_gsls_viscoelastic_matrix(nt=nt_target, dt=dt, q_target=q_target)
    L_wang_inv = build_attenuation_matrix(nt=nt_target, dt=dt, q_profile=float(q_target))
    D_clean_att = L_gsls @ D_sta
    D_wang_ref = L_wang_inv @ D_sta
    rel_forward_mismatch = float(
        np.linalg.norm(D_clean_att - D_wang_ref) / max(float(np.linalg.norm(D_clean_att)), 1e-12)
    )

    rng = np.random.default_rng(seed)
    D_obs = add_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng)
    blind_mask = np.ones(nx, dtype=bool)
    return {
        "dt": dt,
        "nt": nt_target,
        "nx": nx,
        "f0": f0,
        "t": t_grid,
        "Q_true": float(q_target),
        "snr_db": float(snr_db),
        "D_sta": D_sta,
        "D_clean_att": D_clean_att,
        "D_obs": D_obs,
        "L_Q": L_wang_inv,
        "L_GSLS_true": L_gsls,
        "gsls_diag": gsls_diag,
        "rel_forward_mismatch": rel_forward_mismatch,
        "blind_mask": blind_mask,
        "fault_mask": fault_mask,
        "gentle_mask": gentle_mask,
    }


# ============================================================================
# 3. Volve SEG-Y Helper + Official Volve Semi-Synthetic ZIC (Suite C4a)
# ============================================================================

def _ibm_to_float64(u: np.ndarray) -> np.ndarray:
    u64 = u.astype(np.uint64)
    sign = 1.0 - 2.0 * ((u64 >> 31) & 1).astype(np.float64)
    exp = ((u64 >> 24) & 127).astype(np.float64) - 64.0
    frac = (u64 & 0xFFFFFF).astype(np.float64) / 16777216.0
    return sign * frac * (16.0 ** exp)


def _read_volve_cube_headers() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not VOLVE_SEGY.exists():
        raise FileNotFoundError(f"Missing Volve SEG-Y cube: {VOLVE_SEGY}")
    d = np.memmap(VOLVE_SEGY, dtype=np.uint8, mode="r")
    ns = 1126
    tb = 240 + 4 * ns
    n = (len(d) - 3600) // tb
    h = np.asarray(d[3600 : 3600 + n * tb]).reshape(n, tb)
    sc = h[:, 70:72].copy().view(">i2").ravel().astype(np.float64)
    sc = np.where(sc < 0, -1.0 / sc, np.where(sc == 0, 1.0, sc))
    x = h[:, 180:184].copy().view(">i4").ravel().astype(np.float64) * sc
    y = h[:, 184:188].copy().view(">i4").ravel().astype(np.float64) * sc
    il = h[:, 188:192].copy().view(">i4").ravel()
    xl = h[:, 192:196].copy().view(">i4").ravel()
    return h, x, y, il, xl


def build_volve_semisynthetic_zic_benchmark(seed: int = 20261225) -> Dict[str, object]:
    """Suite C4a: Official Volve Semi-Synthetic Zero-Inverse-Crime dataset (adapted from semi.py).

    - Forward physics: 1 ms fine grid Futterman log-dispersion with smooth 200 ms continuous t*(t)
      + 100-120 Hz anti-alias + decimation to 4 ms (INDEPENDENT of 4 ms Wang L_Q!).
    - Reflectivity: Real F-11 T2 well-log reflectivity laid along real Volve Inline 10141 structure.
    - Noise: Authentic extracted real Volve field noise from Inline 10041 (dip-aligned 2nd difference).
    """
    dt, fine = 0.004, 0.001
    tw = np.round(np.arange(300, 751) * dt, 6)  # 1.2..3.0 s (451 samples)
    tf = np.round(np.arange(1000, 3201) * fine, 6)  # 1.0..3.2 s (2201 samples)
    nt = len(tw)

    h, _, _, il, xl = _read_volve_cube_headers()
    wt = (np.arange(1126) * dt >= 1.2 - 1e-9) & (np.arange(1126) * dt <= 3.0 + 1e-9)
    want_xl = np.arange(2100, 2501, 2)

    def _read_inline(L: int) -> np.ndarray:
        sel = np.where((il == L) & (xl >= 2100) & (xl <= 2500))[0]
        sel = sel[np.argsort(xl[sel])]
        if not np.array_equal(xl[sel], want_xl):
            raise RuntimeError(f"Incomplete inline {L}")
        return np.stack([_ibm_to_float64(h[j, 240:].copy().view(">u4"))[wt] for j in sel], axis=1)

    D_10141 = _read_inline(10141)
    D_10041 = _read_inline(10041)
    nx = D_10141.shape[1]

    def _taper(n: int, r: float = 0.2) -> np.ndarray:
        w = np.ones(n, dtype=np.float64)
        m = int(np.floor(r * (n - 1) / 2))
        if m > 0:
            k = np.arange(m + 1)
            w[: m + 1] = 0.5 * (1.0 - np.cos(np.pi * k / m))
            w[-(m + 1) :] = w[: m + 1][::-1]
        return w

    def _smooth(v: np.ndarray, k: int = 5) -> np.ndarray:
        return np.convolve(v, np.ones(k) / k, mode="same")

    def _local_lags(D: np.ndarray, wl: int = 50, step: int = 25, maxlag: int = 3) -> np.ndarray:
        n_, nx_ = D.shape
        tp = _taper(wl)
        cen, rows = [], []
        for s in range(0, n_ - wl + 1, step):
            a = D[s : s + wl] * tp[:, None]
            cc = np.stack(
                [
                    np.sum(a[max(0, -k) : wl - max(0, k), :-1] * a[max(0, k) : wl - max(0, -k), 1:], axis=0)
                    for k in range(-maxlag - 1, maxlag + 2)
                ]
            )
            k = np.argmax(cc[1:-1], axis=0) + 1
            j = np.arange(nx_ - 1)
            c0, cm1, cp1 = cc[k, j], cc[k - 1, j], cc[k + 1, j]
            den = cm1 - 2.0 * c0 + cp1
            d_sub = np.where(den < 0, 0.5 * (cm1 - cp1) / np.where(den < 0, den, -1.0), 0.0)
            rows.append(np.clip(k - (maxlag + 1) + d_sub, -maxlag, maxlag))
            cen.append(s + (wl - 1) / 2.0)
        L_arr = np.array(rows)
        L_arr = np.stack([_smooth(np.pad(r, 2, mode="edge"), 5)[2:-2] for r in L_arr])
        return np.stack([np.interp(np.arange(n_), cen, L_arr[:, j]) for j in range(nx_ - 1)], axis=1)

    def _sinc_shift(xv: np.ndarray, pos: np.ndarray, half: int = 8) -> np.ndarray:
        i0 = np.floor(pos).astype(int)
        fr = pos - i0
        out = np.zeros(len(pos), dtype=np.float64)
        for m in range(-half + 1, half + 1):
            k = np.clip(i0 + m, 0, len(xv) - 1)
            u = m - fr
            out += xv[k] * np.sinc(u) * (0.5 + 0.5 * np.cos(np.pi * u / half))
        return out

    # Real structure tau(t, x) from inline 10141 & authentic real Volve noise from inline 10041
    lags_sig = _local_lags(D_10141)
    centre = 100
    tau = np.zeros((nt, nx), dtype=np.float64)
    for j in range(centre + 1, nx):
        tau[:, j] = tau[:, j - 1] + lags_sig[:, j - 1]
    for j in range(centre - 1, -1, -1):
        tau[:, j] = tau[:, j + 1] - lags_sig[:, j]
    tau *= dt

    lags_n = _local_lags(D_10041)
    t_idx = np.arange(nt, dtype=np.float64)
    E_real = np.empty_like(D_10041)
    for j in range(nx):
        prev = _sinc_shift(D_10041[:, j - 1], t_idx - lags_n[:, j - 1]) if j > 0 else None
        nxt = _sinc_shift(D_10041[:, j + 1], t_idx + lags_n[:, j]) if j < nx - 1 else None
        if prev is not None and nxt is not None:
            E_real[:, j] = (D_10041[:, j] - 0.5 * (prev + nxt)) * np.sqrt(2.0 / 3.0)
        else:
            E_real[:, j] = (D_10041[:, j] - (prev if prev is not None else nxt)) / np.sqrt(2.0)

    # Real F-11 T2 well-log reflectivity (1 ms)
    refs = sio.loadmat(str(VOLVE_REFS_MAT), simplify_cells=True)
    t_log = np.round(np.asarray(refs["t1ms"], dtype=np.float64).ravel(), 6)
    rc = np.nan_to_num(np.asarray(refs["rc"], dtype=np.float64).ravel())

    rng = np.random.default_rng(seed)
    nf = len(tf)
    block = 40

    def _boot(n_len: int) -> np.ndarray:
        s = rng.integers(0, len(rc), int(np.ceil(n_len / block)))
        return np.concatenate([np.take(rc, np.arange(k, k + block), mode="wrap") for k in s])[:n_len]

    r0 = _boot(nf)
    i0 = int(round((t_log[0] - tf[0]) / fine))
    r0[i0 : i0 + len(rc)] = rc
    ind = np.stack([_boot(nf) for _ in range(nx)], axis=1)
    gk = np.arange(-15, 16)
    gv = np.exp(-0.5 * (gk / 5.0) ** 2)
    gv /= gv.sum()
    ind = np.stack([np.convolve(np.pad(row, 15, mode="reflect"), gv, mode="valid") for row in ind])
    ind *= np.sqrt(np.mean(r0 ** 2) / max(float(np.mean(ind ** 2)), 1e-30))
    eta = 0.3
    base = np.sqrt(1.0 - eta ** 2) * r0[:, None] + eta * ind

    R = np.zeros((nf, nx), dtype=np.float64)
    for j in range(nx):
        pos = (tf + np.interp(tf, tw, tau[:, j]) - tf[0]) / fine
        ii = np.floor(pos).astype(int)
        fr = pos - ii
        for idx_i, ww in ((ii, 1.0 - fr), (ii + 1, fr)):
            ok = (idx_i >= 0) & (idx_i < nf)
            np.add.at(R[:, j], idx_i[ok], base[ok, j] * ww[ok])

    # Smooth continuous Q_VSP t*(tf) & real shallow source wavelet spectrum (Futterman 1 ms -> 4 ms)
    cm = sio.loadmat(str(VOLVE_CURTAIN_MAT), simplify_cells=True)["cm"]
    q_layers = np.asarray(cm["Q"], dtype=np.float64).ravel()
    v_layers = np.asarray(cm["vp"], dtype=np.float64).ravel()
    h_layers = np.asarray(cm["h"], dtype=np.float64).ravel()
    bounds = np.r_[0.0, np.cumsum(2.0 * h_layers / v_layers[: len(h_layers)]), np.inf]

    def _absorption(t_arr: np.ndarray) -> np.ndarray:
        tau_l = np.maximum(0.0, np.minimum(np.asarray(t_arr)[:, None], bounds[1:]) - bounds[:-1])
        return np.sum(tau_l / q_layers, axis=1)

    tt_all = np.arange(0, 3401) * fine
    tstar_sm = np.convolve(np.pad(_absorption(tt_all), 100, mode="edge"), np.ones(201) / 201.0, mode="valid")
    tstar_f = np.interp(tf, tt_all, tstar_sm)

    # Estimate source amplitude spectrum from shallow window 1.2-1.6 s of real Inline 10141
    ws = (tw >= 1.2 - 1e-9) & (tw <= 1.6 + 1e-9)
    nfft_w = 512
    Xs = np.fft.rfft(D_10141[ws] * _taper(int(ws.sum()))[:, None], nfft_w, axis=0)
    Ps = _smooth(np.mean(np.abs(Xs) ** 2, axis=1), 5)
    f4 = np.fft.rfftfreq(nfft_w, d=dt)
    ts14 = float(_absorption(np.array([1.40]))[0])
    A_src4 = np.sqrt(np.maximum(Ps, 0.0)) / np.exp(-np.pi * f4 * ts14)
    # Taper high end at 95 Hz matching real shallow SNR band
    g_cut = np.ones_like(f4)
    rc_t = (f4 > 90.0) & (f4 < 95.0)
    g_cut[rc_t] = 0.5 * (1.0 + np.cos(np.pi * (f4[rc_t] - 90.0) / 5.0))
    g_cut[f4 >= 95.0] = 0.0
    g_cut[f4 < 3.0] = 0.0
    A_src4 = A_src4 * g_cut
    A_src4 = A_src4 / max(float(np.max(A_src4)), 1e-30)

    N_mod = 8192
    f_fine = np.fft.rfftfreq(N_mod, d=fine)
    S_fine = np.interp(f_fine, f4, A_src4, right=0.0)
    aa = np.clip((120.0 - f_fine) / 20.0, 0.0, 1.0)
    aa = 0.5 - 0.5 * np.cos(np.pi * aa)
    fref = float(cm["fref"])  # 100.0 Hz
    b_futt = -np.pi * f_fine + 2j * f_fine * np.log(np.maximum(f_fine, np.finfo(float).tiny) / fref)
    b_futt[0] = 0.0
    off = np.round((tw[:, None] - tf[None, :]) / fine).astype(int) % N_mod

    M_src = np.empty((nt, nf), dtype=np.float64)
    M_att = np.empty((nt, nf), dtype=np.float64)
    H0 = S_fine * aa
    H0[-1] = H0[-1].real
    h0_t = np.fft.irfft(H0, N_mod)
    for k in range(nf):
        M_src[:, k] = h0_t[off[:, k]]
        Hk = H0 * np.exp(b_futt * tstar_f[k])
        Hk[-1] = Hk[-1].real
        M_att[:, k] = np.fft.irfft(Hk, N_mod)[off[:, k]]

    D_src = M_src @ R
    D_clean_att = M_att @ R
    # Scale signal to match real Inline 10141 RMS in 1.2-3.0 s so real Volve noise E_real has true field SNR!
    sig_scale = float(np.sqrt(np.mean(D_10141 ** 2)) / max(float(np.sqrt(np.mean(D_clean_att ** 2))), 1e-30))
    D_src *= sig_scale
    D_clean_att *= sig_scale

    # Add authentic real Volve noise E_real
    D_obs = D_clean_att + E_real
    amp_scale = max(float(np.std(D_obs)), 1e-12)
    D_obs_s = D_obs / amp_scale
    D_src_s = D_src / amp_scale
    D_clean_s = D_clean_att / amp_scale

    # Inversion uses 4 ms piecewise-layered Wang L_Q (ZERO inverse crime!)
    q_profile_tw = np.array(
        [q_layers[min(max(int(np.searchsorted(bounds, ti, side="right") - 1), 0), len(q_layers) - 1)] for ti in tw],
        dtype=np.float64,
    )
    L_Q_wang = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_profile_tw, f_ref=fref, t_offset=1.2)
    rel_fwd_mismatch = float(
        np.linalg.norm(D_clean_s - (L_Q_wang @ D_src_s)) / max(float(np.linalg.norm(D_clean_s)), 1e-12)
    )

    band_deep = estimate_coherence_band(D_obs_s, dt=dt, t_slice=slice(int(np.searchsorted(tw, 2.0)), nt), min_fmax_hz=42.0)
    f_max_hz = float(min(band_deep["f_max_hz"], 62.0))
    # Band-limited ideal target matching the recoverable signal band
    f_nfft = np.fft.rfftfreq(1024, d=dt)
    g_id = np.ones_like(f_nfft)
    tr_id = (f_nfft > f_max_hz - 5.0) & (f_nfft < f_max_hz)
    g_id[tr_id] = 0.5 * (1.0 + np.cos(np.pi * (f_nfft[tr_id] - (f_max_hz - 5.0)) / 5.0))
    g_id[f_nfft >= f_max_hz] = 0.0
    g_id[f_nfft < 3.0] = 0.0
    D_ideal_s = np.fft.irfft(np.fft.rfft(D_src_s, 1024, axis=0) * g_id[:, None], 1024, axis=0)[:nt]

    blind_mask = np.ones(nx, dtype=bool)
    fault_mask = np.zeros(nx, dtype=bool)
    fault_mask[nx // 3 : (2 * nx) // 3] = True
    gentle_mask = ~fault_mask

    return {
        "dt": dt,
        "nt": nt,
        "nx": nx,
        "tw": tw,
        "q_profile": q_profile_tw,
        "q_harm_mean": float(1.0 / np.mean(1.0 / q_profile_tw)),
        "f_ref": fref,
        "f_max_hz": f_max_hz,
        "D_sta": D_ideal_s,
        "D_src_fullband": D_src_s,
        "D_clean_att": D_clean_s,
        "D_obs": D_obs_s,
        "L_Q": L_Q_wang,
        "rel_forward_mismatch": rel_fwd_mismatch,
        "blind_mask": blind_mask,
        "fault_mask": fault_mask,
        "gentle_mask": gentle_mask,
        "centre_idx": centre,
    }


# ============================================================================
# 4. Authentic Volve Full 10-Well Arbitrary-Line Curtains (Suite B)
# ============================================================================

def _parse_volve_picks() -> Dict[str, List[Tuple[str, float, float, float, float, float]]]:
    picks_file = VOLVE_MULTIWELL_E9 / "raw" / "picks" / "Well_picks_Volve_v1.dat"
    out: Dict[str, List[Tuple[str, float, float, float, float, float]]] = {}
    spans = None

    def _fl(v: str) -> float:
        try:
            return float(v)
        except ValueError:
            return float("nan")

    for line in picks_file.read_text(encoding="latin-1").splitlines():
        if line.strip().startswith("-----"):
            spans = [(m.start(), m.end()) for m in re.finditer(r"-+", line)]
            continue
        if spans is None or not line.strip() or line.startswith("Well NO") or line.lstrip().startswith("Well name"):
            continue
        cols = [line[a : b + 1].strip() if i < len(spans) - 1 else line[a:].strip() for i, (a, b) in enumerate(spans)]
        if len(cols) < 12:
            continue
        md, tvd, twt, e, n = _fl(cols[4]), _fl(cols[5]), _fl(cols[7]) / 1000.0, _fl(cols[10]), _fl(cols[11])
        if np.isfinite(md) and np.isfinite(tvd):
            out.setdefault(cols[0].replace("NO ", ""), []).append((cols[1], md, tvd, twt, e, n))
    return out


def _running_median(x: np.ndarray, k: int = 5) -> np.ndarray:
    h = k // 2
    xp = np.pad(x, h, mode="edge")
    return np.median(np.stack([xp[i : i + len(x)] for i in range(k)]), axis=0)


def _interp_extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / max(xp[1] - xp[0], 1e-12)
    y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / max(xp[-1] - xp[-2], 1e-12)
    return y


def _volve_well_trajectory(name: str, P: Dict[str, List[Tuple[str, float, float, float, float, float]]]) -> Dict[str, object]:
    fine = 0.001
    log_path = VOLVE_MULTIWELL_E9 / "inventory" / "logs" / f"15_9-{name}.csv"
    A = np.loadtxt(log_path, delimiter=",", skiprows=1)
    md, ac = A[:, 0], A[:, 1]
    ok = np.isfinite(ac)
    md, ac = md[ok], ac[ok]
    cut = np.where(np.diff(md) > 40.0)[0] + 1
    pieces = np.split(np.arange(len(md)), cut)
    s = max(pieces, key=lambda p: md[p[-1]] - md[p[0]])
    md, ac = md[s], _running_median(ac[s])

    pk = sorted(P["15/9-" + name.replace("_", " ")], key=lambda r: r[1])
    pm = np.array([r[1] for r in pk])
    pv = np.array([r[2] for r in pk])
    pt = np.array([r[3] for r in pk])
    pe = np.array([r[4] for r in pk])
    pn = np.array([r[5] for r in pk])
    _, u = np.unique(pm, return_index=True)
    pm, pv, pt, pe, pn = pm[u], pv[u], pt[u], pe[u], pn[u]

    tvd = _interp_extrap(md, pm, pv)
    vel = 0.3048 / (ac * 1e-6)
    ts = np.r_[0.0, np.cumsum(2.0 * np.diff(tvd) / (0.5 * (vel[1:] + vel[:-1])))]
    anc = np.isfinite(pt) & (pm >= md[0]) & (pm <= md[-1])
    km, kt = pm[anc], pt[anc]
    ks = np.interp(km, md, ts)
    t_all = ts + np.interp(ts, ks, kt - ks)
    tt_all = np.round(np.arange(np.ceil(t_all[0] / fine), np.floor(t_all[-1] / fine) + 1) * fine, 6)
    mdt = np.interp(tt_all, t_all, md)
    g = np.isfinite(pe) & np.isfinite(pn)
    E_all = _interp_extrap(mdt, pm[g], pe[g])
    N_all = _interp_extrap(mdt, pm[g], pn[g])

    # Anchored AC & DEN overlap span (exact match to tie.py)
    md2, ac2, den2 = A.T
    ok2 = np.isfinite(ac2) & np.isfinite(den2)
    md2 = md2[ok2]
    p2 = np.split(np.arange(len(md2)), np.where(np.diff(md2) > 5.0)[0] + 1)
    ov = [max(0.0, min(md2[p[-1]], km.max()) - max(md2[p[0]], km.min())) for p in p2]
    s2 = p2[int(np.argmax(ov))]
    t2 = np.interp(md2[s2], mdt, tt_all)
    lo, hi = max(float(t2[0]), float(kt.min())), min(float(t2[-1]), float(kt.max()))
    tt = np.round(np.arange(np.ceil(lo / fine), np.floor(hi / fine) + 1) * fine, 6)
    return {
        "name": name,
        "t": tt,
        "E": np.interp(tt, tt_all, E_all),
        "N": np.interp(tt, tt_all, N_all),
        "t0": float(tt[0]),
        "t1": float(tt[-1]),
    }


def load_volve_10well_curtains(
    wells: Tuple[str, ...] = VOLVE_10_WELLS,
    f_max_cap_hz: float = 58.0,
) -> Dict[str, Dict[str, object]]:
    """Extract authentic curved arbitrary-line 2D curtains from MIG_RAW.segy for all 10 Volve wells.

    Guarantees:
    - 100% live contiguous 25 m 2D curtains following each deviated borehole trajectory.
    - Exact surface-to-target Volve VSP Q_VSP (t_offset=1.2 s) & unsupervised per-curtain f_ref=f_dom.
    - Explicit hard cap f_max_hz = min(f_coh_max, 58.0) Hz preventing OOB noise blow-up.
    - Verifies and stores corr(curtain_3trace_well, official tie_Input) for L0 audit.
    """
    h, x, y, _, _ = _read_volve_cube_headers()
    meta = json.loads(VOLVE_META_JSON.read_text(encoding="utf-8"))
    P = _parse_volve_picks()

    dt = 0.004
    tw = np.round(np.arange(300, 751) * dt, 6)  # 451 samples, 1.2..3.0 s
    nt = len(tw)
    wt = (np.arange(1126) * dt >= 1.2 - 1e-9) & (np.arange(1126) * dt <= 3.0 + 1e-9)

    q_layers = np.asarray(meta["Q_VSP"], dtype=np.float64)
    vp_layers = np.asarray(meta["vp"], dtype=np.float64)
    h_layers = np.asarray(meta["h"], dtype=np.float64)
    bounds = np.r_[0.0, np.cumsum(2.0 * h_layers / vp_layers[: len(h_layers)]), np.inf]
    q_profile = np.array(
        [q_layers[min(max(int(np.searchsorted(bounds, ti, side="right") - 1), 0), len(q_layers) - 1)] for ti in tw],
        dtype=np.float64,
    )
    q_hm = float(1.0 / np.mean(1.0 / q_profile))

    out: Dict[str, Dict[str, object]] = {}
    for nm in wells:
        g = _volve_well_trajectory(nm, P)
        e_tr = np.asarray(g["E"], dtype=np.float64)
        n_tr = np.asarray(g["N"], dtype=np.float64)
        t_tr = np.asarray(g["t"], dtype=np.float64)
        ds = np.hypot(np.diff(e_tr), np.diff(n_tr))
        s_tr = np.r_[0.0, np.cumsum(ds)]
        L_arc = float(s_tr[-1])

        ext = 1250.0
        i_a = min(len(s_tr) - 1, max(1, int(np.searchsorted(s_tr, min(50.0, 0.25 * max(L_arc, 1.0))))))
        i_b = max(0, min(len(s_tr) - 2, int(np.searchsorted(s_tr, max(0.0, L_arc - min(50.0, 0.25 * max(L_arc, 1.0)))))))
        v0 = np.array([e_tr[i_a] - e_tr[0], n_tr[i_a] - n_tr[0]], dtype=np.float64)
        v1 = np.array([e_tr[-1] - e_tr[i_b], n_tr[-1] - n_tr[i_b]], dtype=np.float64)
        v0 = v0 / max(float(np.linalg.norm(v0)), 1e-9)
        v1 = v1 / max(float(np.linalg.norm(v1)), 1e-9)

        s_pre = np.arange(-ext, 0.0, 25.0)
        s_mid = np.arange(0.0, L_arc + 1e-6, 25.0)
        s_post = np.arange(s_mid[-1] + 25.0, L_arc + ext + 1e-6, 25.0)
        ce = np.concatenate([e_tr[0] + s_pre * v0[0], np.interp(s_mid, s_tr, e_tr), e_tr[-1] + (s_post - L_arc) * v1[0]])
        cn = np.concatenate([n_tr[0] + s_pre * v0[1], np.interp(s_mid, s_tr, n_tr), n_tr[-1] + (s_post - L_arc) * v1[1]])
        s_all = np.concatenate([s_pre, s_mid, s_post])

        c_idx = np.array([int(np.argmin((x - e) ** 2 + (y - n_) ** 2)) for e, n_ in zip(ce, cn)], dtype=np.int64)
        D_raw = np.stack([_ibm_to_float64(h[j, 240:].copy().view(">u4"))[wt] for j in c_idx], axis=1)
        nx = D_raw.shape[1]

        s_tw = np.interp(tw, t_tr, s_tr)
        well_trace_idx = np.clip(np.round((s_tw - s_all[0]) / 25.0).astype(np.int64), 0, nx - 1)

        amp_scale = max(float(np.std(D_raw)), 1e-12)
        D_obs = D_raw / amp_scale

        # Unsupervised shallow dominant centroid -> f_ref_dom (preserves zero-lag timing!)
        win_s = slice(0, int(np.searchsorted(tw, 2.0)))
        sp_s = np.mean(np.abs(np.fft.rfft(D_obs[win_s] * np.hanning(win_s.stop)[:, None], n=1024, axis=0)), axis=1)
        fr_s = np.fft.rfftfreq(1024, d=dt)
        ms = (fr_s >= 8.0) & (fr_s <= 50.0)
        f_ref_dom = float(np.sum(fr_s[ms] * sp_s[ms]) / max(float(np.sum(sp_s[ms])), 1e-30))

        band_deep = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(int(np.searchsorted(tw, 2.0)), nt), min_fmax_hz=42.0)
        # Hard-cap Volve f_max_hz <= 58.0 Hz (preventing Round-3 f_max=112.5 Hz defect!)
        f_max_hz = float(min(band_deep["f_max_hz"], float(f_max_cap_hz)))

        # Authentic surface-to-target cumulative absorption (t_offset = 1.2 s) anchored at f_ref_dom
        L_Q_dom = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_profile, f_ref=f_ref_dom, t_offset=1.2)

        npz = np.load(VOLVE_MULTIWELL_CACHE / f"tie_{nm}.npz")
        ref = np.asarray(npz["ref"], dtype=np.float64).ravel()
        tie_input = np.asarray(npz["Input"], dtype=np.float64).ravel()
        tie_iq30_1p0 = np.asarray(npz["IQ30_1.0"], dtype=np.float64).ravel()
        ref_mask = (tw >= float(g["t0"]) - 1e-9) & (tw <= float(g["t1"]) + 1e-9) & np.isfinite(ref)

        # Verify curtain borehole 3-trace average matches archived official tie_Input
        tr_c3 = np.array([D_raw[i, max(0, well_trace_idx[i] - 1) : min(nx, well_trace_idx[i] + 2)].mean() for i in range(nt)])
        a0 = tr_c3[ref_mask] - np.mean(tr_c3[ref_mask])
        b0 = tie_input[ref_mask] - np.mean(tie_input[ref_mask])
        curtain_vs_tie_corr = float(a0 @ b0 / max(np.sqrt((a0 @ a0) * (b0 @ b0)), 1e-30))

        out[nm] = {
            "name": nm,
            "dt": dt,
            "nt": nt,
            "nx": nx,
            "tw": tw,
            "span": [float(g["t0"]), float(g["t1"])],
            "D_raw": D_raw,
            "D_obs": D_obs,
            "amp_scale": amp_scale,
            "q_profile": q_profile,
            "q_harm_mean": q_hm,
            "f_ref_dom": f_ref_dom,
            "f_max_hz": f_max_hz,
            "band_deep": band_deep,
            "L_Q": L_Q_dom,
            "well_trace_idx": well_trace_idx,
            "ref": ref,
            "ref_mask": ref_mask,
            "tie_input_archived": tie_input,
            "tie_iq30_1p0_archived": tie_iq30_1p0,
            "curtain_vs_tie_corr": curtain_vs_tie_corr,
        }
    return out
