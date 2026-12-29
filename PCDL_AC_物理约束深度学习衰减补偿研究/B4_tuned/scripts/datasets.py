"""Datasets for Round 5 PCDL-AC (pcdl_ac_adaptive_lat_20261225).

Replaces Round 4 hardcoded D-drive constants with config.json + environment variable overrides,
and adds `make_step_fault_benchmark` (F3 controlled step-fault with known throw 0/30/60 ms
and standardized noise reuse across throw values).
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

from physics_ops import (
    add_gaussian_noise_snr,
    build_attenuation_matrix,
    estimate_coherence_band,
    ricker_wavelet,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_JSON = ROOT / "config.json"


def load_round5_config(config_path: Optional[Path] = None) -> Dict[str, object]:
    p = config_path or CONFIG_JSON
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_data_paths(config: Optional[Dict[str, object]] = None) -> Dict[str, Path]:
    cfg = config if config is not None else load_round5_config()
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


# ============================================================================
# 1. Marmousi-II Benchmark (F0/F1 m330, F2 m680, calibration left m0)
# ============================================================================

def _build_marmousi2_reflectivity(
    x_start: int = 330,
    nx_target: int = 700,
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
    seed: int = 20261224,
    x_start: int = 330,
    nx_target: int = 700,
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


# ============================================================================
# 2. F3 Controlled Known-Throw Step-Fault Benchmark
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
    """Generate 256 x 1200 controlled step-fault section (dt=1 ms, fault between traces 110 and 111).

    - Unbroken arrivals: t0 + 0.3 * (i - 110) ms for t0 in {300, 600, 900}, amplitudes +1, -0.8, +0.6.
    - Right block (i >= 111) delayed uniformly by `throw_ms`.
    - Analytical 30 Hz Ricker evaluated at exact fractional arrival times (no integer rounding).
    - Forward attenuation via `build_attenuation_matrix(nt, dt, q_const)`.
    - Standardized noise draw z ~ N(0, 1) from `seed` is reused identically across `throw_ms`, scaled
      to match `add_gaussian_noise_snr` signal power / 10^(snr_db/10).
    - Training input (`D_obs`) and evaluation ground truth (`D_sta`) returned separately.
    """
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
        # Exact standardized noise reuse across throw_ms for identical (seed, snr_db)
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
# 3. Volve 10-Well Field Curtains (F4 / G3)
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
