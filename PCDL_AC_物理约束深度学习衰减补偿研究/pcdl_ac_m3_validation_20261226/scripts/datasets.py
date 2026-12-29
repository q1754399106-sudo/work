"""Unified Zero-Leakage Datasets for Round 6 M3 Large-Scale Validation (pcdl_ac_m3_validation_20261226).

Strictly enforces the Dev vs Test zero-leakage firewall:
- Stage 0 Dev:  m_left (x = 0..679, nx = 680), DEV_SEEDS = (49001, 49002, 49003)
- Stage 1/2 Test: m680 (x = 680..1359, nx = 680), TEST_SEEDS = (51001..51008),
  F3 controlled step-fault, Volve 10 real wells (f_max <= 58.0 Hz),
  Physics mismatch & Zero-Inverse-Crime C1-C4 (VarQ, colored+45deg, Volve semi-syn, GSLS),
  and Zero-Shot D1 (m_left -> m680).
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

ROOT = Path(__file__).resolve().parents[1]
CONFIG_JSON = ROOT / "config.json"

DEV_SEEDS: Tuple[int, ...] = (49001, 49002, 49003)
TEST_SEEDS: Tuple[int, ...] = (51001, 51002, 51003, 51004, 51005, 51006, 51007, 51008)

VOLVE_10_WELLS: Tuple[str, ...] = (
    "F-1", "F-1_A", "F-4", "F-5", "F-11_A", "F-11_T2", "F-12", "F-14", "F-15", "F-15_A"
)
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
VOLVE_2FOLD_SPLITS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "FoldA_train_FoldB_test": (
        ("F-1", "F-1_A", "F-4", "F-11_A", "F-15"),
        ("F-11_T2", "F-14", "F-5", "F-12", "F-15_A"),
    ),
    "FoldB_train_FoldA_test": (
        ("F-11_T2", "F-14", "F-5", "F-12", "F-15_A"),
        ("F-1", "F-1_A", "F-4", "F-11_A", "F-15"),
    ),
}


def load_config(config_path: Optional[Path] = None) -> Dict[str, object]:
    p = config_path or CONFIG_JSON
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_data_paths(config: Optional[Dict[str, object]] = None) -> Dict[str, Path]:
    cfg = config if config is not None else load_config()
    dp = cfg["data_paths"]  # type: ignore[index]
    env_map = {
        "marmousi2_mat": "PCDL_AC_MARMOUSI2_MAT",
        "volve_segy": "PCDL_AC_VOLVE_SEGY",
        "volve_curtain_mat": "PCDL_AC_VOLVE_CURTAIN_MAT",
        "volve_meta_json": "PCDL_AC_VOLVE_META_JSON",
        "volve_refs_mat": "PCDL_AC_VOLVE_REFS_MAT",
        "volve_multiwell_cache": "PCDL_AC_VOLVE_MULTIWELL_CACHE",
    }
    out: Dict[str, Path] = {}
    for k, env_name in env_map.items():
        val = os.environ.get(env_name, str(dp[k]))  # type: ignore[index]
        out[k] = Path(val)
    return out


# ============================================================================
# 1. Marmousi-II Benchmark (Dev m_left x=0..679, Test m680 x=680..1359)
# ============================================================================

def _build_marmousi2_reflectivity(
    x_start: int = 680,
    nx_target: int = 680,
    nt_target: int = 1200,
    dt: float = 0.001,
    wav: Optional[np.ndarray] = None,
    f0: float = 30.0,
    marmousi2_mat: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mat_path = marmousi2_mat if marmousi2_mat is not None else resolve_data_paths()["marmousi2_mat"]
    if not mat_path.exists():
        raise FileNotFoundError(f"Missing Marmousi-II file: {mat_path}")
    mat = sio.loadmat(str(mat_path))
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
    seed: int = 51001,
    x_start: int = 680,
    nx_target: int = 680,
    nt_target: int = 1200,
    dt: float = 0.001,
    f0: float = 30.0,
    marmousi2_mat: Optional[Path] = None,
) -> Dict[str, object]:
    D_sta, t_grid, fault_mask, gentle_mask = _build_marmousi2_reflectivity(
        x_start=x_start,
        nx_target=nx_target,
        nt_target=nt_target,
        dt=dt,
        f0=f0,
        marmousi2_mat=marmousi2_mat,
    )
    nx = D_sta.shape[1]
    L_Q = build_attenuation_matrix(nt=nt_target, dt=dt, q_profile=float(q_const))
    D_clean_att = L_Q @ D_sta
    rng = np.random.default_rng(int(seed))
    D_obs = add_gaussian_noise_snr(D_clean_att, snr_db=float(snr_db), rng=rng)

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
        "dt": float(dt),
        "nt": int(nt_target),
        "nx": int(nx),
        "x_start": int(x_start),
        "f0": float(f0),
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
    seed: int = 51001,
    marmousi2_mat: Optional[Path] = None,
) -> Dict[str, Dict[str, object]]:
    """Disjoint Left (x=0..679) vs Right (x=680..1359) Marmousi-II split for Zero-Shot Generalization (D1)."""
    left = make_marmousi2_benchmark(
        q_const=q_const, snr_db=snr_db, seed=seed, x_start=0, nx_target=680, marmousi2_mat=marmousi2_mat
    )
    right = make_marmousi2_benchmark(
        q_const=q_const, snr_db=snr_db, seed=seed + 10000, x_start=680, nx_target=680, marmousi2_mat=marmousi2_mat
    )
    right["blind_mask_all"] = np.ones(680, dtype=bool)
    return {"left": left, "right": right}


# ============================================================================
# 2. Physics Mismatch & Zero-Inverse-Crime Suites (C1-C4)
# ============================================================================

def make_marmousi2_variable_q_benchmark(
    snr_db: float = 15.0,
    seed: int = 51001,
    x_start: int = 680,
    nx_target: int = 680,
    marmousi2_mat: Optional[Path] = None,
) -> Dict[str, object]:
    """Suite C2: Spatially and temporally varying Q(t, x) in [30, 100] with low-Q anomaly on m680."""
    base = make_marmousi2_benchmark(
        q_const=50.0, snr_db=snr_db, seed=seed, x_start=x_start, nx_target=nx_target, marmousi2_mat=marmousi2_mat
    )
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

    rng = np.random.default_rng(int(seed))
    D_obs = add_gaussian_noise_snr(D_clean_att, snr_db=float(snr_db), rng=rng)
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
    seed: int = 51001,
    x_start: int = 680,
    nx_target: int = 680,
    marmousi2_mat: Optional[Path] = None,
) -> Dict[str, object]:
    """Suite C3: 45-deg mixed-phase wavelet + 8-85 Hz colored Student-t + sparse spike noise on m680."""
    dt, nt_target, f0 = 0.001, 1200, 30.0
    wav_mp = mixed_phase_ricker_wavelet(f0=f0, dt=dt, phase_deg=phase_deg, duration=0.128)
    D_sta, t_grid, fault_mask, gentle_mask = _build_marmousi2_reflectivity(
        x_start=x_start, nx_target=nx_target, nt_target=nt_target, dt=dt, wav=wav_mp, f0=f0, marmousi2_mat=marmousi2_mat
    )
    nx = D_sta.shape[1]
    L_Q = build_attenuation_matrix(nt=nt_target, dt=dt, q_profile=float(q_const))
    D_clean_att = L_Q @ D_sta
    rng = np.random.default_rng(int(seed))
    D_obs = add_colored_nongaussian_noise_snr(D_clean_att, dt=dt, snr_db=float(snr_db), rng=rng)
    blind_mask = np.ones(nx, dtype=bool)
    return {
        "dt": dt,
        "nt": nt_target,
        "nx": nx,
        "x_start": int(x_start),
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
    seed: int = 51001,
    x_start: int = 680,
    nx_target: int = 680,
    marmousi2_mat: Optional[Path] = None,
) -> Dict[str, object]:
    """Suite C4b: Zero-Inverse-Crime Marmousi-II via 3-Mechanism GSLS rheology on m680."""
    dt, nt_target, f0 = 0.001, 1200, 30.0
    D_sta, t_grid, fault_mask, gentle_mask = _build_marmousi2_reflectivity(
        x_start=x_start, nx_target=nx_target, nt_target=nt_target, dt=dt, f0=f0, marmousi2_mat=marmousi2_mat
    )
    nx = D_sta.shape[1]
    L_gsls, gsls_diag = build_gsls_viscoelastic_matrix(nt=nt_target, dt=dt, q_target=q_target)
    L_wang_inv = build_attenuation_matrix(nt=nt_target, dt=dt, q_profile=float(q_target))
    D_clean_att = L_gsls @ D_sta
    D_wang_ref = L_wang_inv @ D_sta
    rel_forward_mismatch = float(
        np.linalg.norm(D_clean_att - D_wang_ref) / max(float(np.linalg.norm(D_clean_att)), 1e-12)
    )
    rng = np.random.default_rng(int(seed))
    D_obs = add_gaussian_noise_snr(D_clean_att, snr_db=float(snr_db), rng=rng)
    blind_mask = np.ones(nx, dtype=bool)
    return {
        "dt": dt,
        "nt": nt_target,
        "nx": nx,
        "x_start": int(x_start),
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
# 3. F3 Controlled Known-Throw Step-Fault Benchmark
# ============================================================================

def make_step_fault_benchmark(
    throw_ms: float = 30.0,
    snr_db: Optional[float] = 15.0,
    q_const: float = 50.0,
    seed: int = 51001,
    nx: int = 256,
    nt: int = 1200,
    dt: float = 0.001,
    f0: float = 30.0,
    fault_left_idx: int = 110,
    dip_ms_per_trace: float = 0.3,
    events_ms_amp: Sequence[Tuple[float, float]] = ((300.0, 1.0), (600.0, -0.8), (900.0, 0.6)),
) -> Dict[str, object]:
    """256 x 1200 controlled step-fault section (dt=1 ms, fault between traces 110 and 111)."""
    t_ms = np.arange(int(nt), dtype=np.float64) * (float(dt) * 1000.0)
    D_sta = np.zeros((int(nt), int(nx)), dtype=np.float64)
    for i in range(int(nx)):
        shift = float(throw_ms) if i >= int(fault_left_idx) + 1 else 0.0
        for t0, amp in events_ms_amp:
            tc = float(t0) + float(dip_ms_per_trace) * (i - int(fault_left_idx)) + shift
            tau_s = (t_ms - tc) * 1e-3
            a = (np.pi * float(f0) * tau_s) ** 2
            D_sta[:, i] += float(amp) * (1.0 - 2.0 * a) * np.exp(-a)

    L_Q = build_attenuation_matrix(nt=int(nt), dt=float(dt), q_profile=float(q_const))
    D_clean_att = L_Q @ D_sta

    if snr_db is None:
        D_obs = D_clean_att.copy()
    else:
        rng = np.random.default_rng(int(seed))
        z_std = rng.normal(0.0, 1.0, size=D_clean_att.shape)
        sig_power = float(np.mean(D_clean_att.astype(np.float64) ** 2))
        noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))
        D_obs = D_clean_att + z_std * math.sqrt(noise_power)

    blind_mask = np.ones(int(nx), dtype=bool)
    fault_mask = np.zeros(int(nx), dtype=bool)
    fault_mask[max(0, int(fault_left_idx) - 3) : min(int(nx), int(fault_left_idx) + 5)] = True
    gentle_mask = ~fault_mask

    return {
        "dt": float(dt),
        "nt": int(nt),
        "nx": int(nx),
        "f0": float(f0),
        "Q_true": float(q_const),
        "snr_db": None if snr_db is None else float(snr_db),
        "throw_ms": float(throw_ms),
        "fault_left_idx": int(fault_left_idx),
        "dip_ms_per_trace": float(dip_ms_per_trace),
        "events_ms_amp": list(events_ms_amp),
        "D_sta": D_sta,
        "D_clean_att": D_clean_att,
        "D_obs": D_obs,
        "L_Q": L_Q,
        "blind_mask": blind_mask,
        "fault_mask": fault_mask,
        "gentle_mask": gentle_mask,
    }


# ============================================================================
# 4. Volve SEG-Y Helper, Volve Semi-Synthetic ZIC (C4a), & 10-Well Field (B)
# ============================================================================

def _ibm_to_float64(u: np.ndarray) -> np.ndarray:
    u64 = u.astype(np.uint64)
    sign = 1.0 - 2.0 * ((u64 >> 31) & 1).astype(np.float64)
    exp = ((u64 >> 24) & 127).astype(np.float64) - 64.0
    frac = (u64 & 0xFFFFFF).astype(np.float64) / 16777216.0
    return sign * frac * (16.0 ** exp)


def _read_volve_cube_headers(volve_segy: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not volve_segy.exists():
        raise FileNotFoundError(f"Missing Volve SEG-Y cube: {volve_segy}")
    d = np.memmap(volve_segy, dtype=np.uint8, mode="r")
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


def build_volve_semisynthetic_zic_benchmark(
    seed: int = 51001, config: Optional[Dict[str, object]] = None
) -> Dict[str, object]:
    """Suite C4a: Official Volve Semi-Synthetic Zero-Inverse-Crime dataset (1 ms Futterman -> 4 ms + real noise)."""
    paths = resolve_data_paths(config)
    dt, fine = 0.004, 0.001
    tw = np.round(np.arange(300, 751) * dt, 6)
    tf = np.round(np.arange(1000, 3201) * fine, 6)
    nt = len(tw)

    h, _, _, il, xl = _read_volve_cube_headers(paths["volve_segy"])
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

    refs = sio.loadmat(str(paths["volve_refs_mat"]), simplify_cells=True)
    t_log = np.round(np.asarray(refs["t1ms"], dtype=np.float64).ravel(), 6)
    rc = np.nan_to_num(np.asarray(refs["rc"], dtype=np.float64).ravel())

    rng = np.random.default_rng(int(seed))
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

    cm = sio.loadmat(str(paths["volve_curtain_mat"]), simplify_cells=True)["cm"]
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

    ws = (tw >= 1.2 - 1e-9) & (tw <= 1.6 + 1e-9)
    nfft_w = 512
    Xs = np.fft.rfft(D_10141[ws] * _taper(int(ws.sum()))[:, None], nfft_w, axis=0)
    Ps = _smooth(np.mean(np.abs(Xs) ** 2, axis=1), 5)
    f4 = np.fft.rfftfreq(nfft_w, d=dt)
    ts14 = float(_absorption(np.array([1.40]))[0])
    A_src4 = np.sqrt(np.maximum(Ps, 0.0)) / np.exp(-np.pi * f4 * ts14)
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
    fref = float(cm["fref"])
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
    sig_scale = float(np.sqrt(np.mean(D_10141 ** 2)) / max(float(np.sqrt(np.mean(D_clean_att ** 2))), 1e-30))
    D_src *= sig_scale
    D_clean_att *= sig_scale

    D_obs = D_clean_att + E_real
    amp_scale = max(float(np.std(D_obs)), 1e-12)
    D_obs_s = D_obs / amp_scale
    D_src_s = D_src / amp_scale
    D_clean_s = D_clean_att / amp_scale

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


def _parse_volve_picks(e9_dir: Path) -> Dict[str, List[Tuple[str, float, float, float, float, float]]]:
    picks_file = e9_dir / "raw" / "picks" / "Well_picks_Volve_v1.dat"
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


def _volve_well_trajectory(
    name: str, P: Dict[str, List[Tuple[str, float, float, float, float, float]]], e9_dir: Path
) -> Dict[str, object]:
    fine = 0.001
    log_path = e9_dir / "inventory" / "logs" / f"15_9-{name}.csv"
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
    config: Optional[Dict[str, object]] = None,
) -> Dict[str, Dict[str, object]]:
    paths = resolve_data_paths(config)
    volve_segy = paths["volve_segy"]
    volve_meta_json = paths["volve_meta_json"]
    mw_cache = paths["volve_multiwell_cache"]
    e9_dir = mw_cache / "inputs" / "multiwell_tie_volve_20261028"

    h, x, y, _, _ = _read_volve_cube_headers(volve_segy)
    meta = json.loads(volve_meta_json.read_text(encoding="utf-8"))
    P = _parse_volve_picks(e9_dir)

    dt = 0.004
    tw = np.round(np.arange(300, 751) * dt, 6)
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
        g = _volve_well_trajectory(nm, P, e9_dir)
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

        win_s = slice(0, int(np.searchsorted(tw, 2.0)))
        sp_s = np.mean(np.abs(np.fft.rfft(D_obs[win_s] * np.hanning(win_s.stop)[:, None], n=1024, axis=0)), axis=1)
        fr_s = np.fft.rfftfreq(1024, d=dt)
        ms = (fr_s >= 8.0) & (fr_s <= 50.0)
        f_ref_dom = float(np.sum(fr_s[ms] * sp_s[ms]) / max(float(np.sum(sp_s[ms])), 1e-30))

        band_deep = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(int(np.searchsorted(tw, 2.0)), nt), min_fmax_hz=42.0)
        f_max_hz = float(min(band_deep["f_max_hz"], float(f_max_cap_hz)))
        L_Q_dom = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_profile, f_ref=f_ref_dom, t_offset=1.2)

        npz = np.load(mw_cache / f"tie_{nm}.npz")
        ref = np.asarray(npz["ref"], dtype=np.float64).ravel()
        tie_input = np.asarray(npz["Input"], dtype=np.float64).ravel()
        tie_iq30_1p0 = np.asarray(npz["IQ30_1.0"], dtype=np.float64).ravel()
        ref_mask = (tw >= float(g["t0"]) - 1e-9) & (tw <= float(g["t1"]) + 1e-9) & np.isfinite(ref)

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
