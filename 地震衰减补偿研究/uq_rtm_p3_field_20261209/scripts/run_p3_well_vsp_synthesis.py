#!/usr/bin/env python3
"""
F-WP1: Cross-Basin Real Well-Log Blue-Reflectivity (beta_c) & 4-Well VSP Q Synthesis
Project: UQ-RTM P3 Multi-Field Validation (uq_rtm_p3_field_20261209)

Strictly READ-ONLY access to:
  1. Volve OBC well logs (Equinor ASA Open Data License):
     - 15/9-F-1A  (0.10 m LAS + survey CSV)
     - 15/9-F-1B  (0.10 m LAS + ACTUAL traj txt)
     - 15/9-F-11A (0.10 m LAS + survey CSV)
     - 15/9-F-5   (pre-binned 10 m TVDSS well_F-5.bin)
     - 15/9-F-14  (pre-binned 10 m TVDSS well_F-14.bin)
  2. Mobil AVO Viking Graben Line 12 well logs (Public Domain; Keys & Foster 1998,
     doi:10.1190/1.9781560802082.ch1, Zenodo 23481108):
     - Well 4 (well4.log, 0.1524 m continuous sonic+density, 1011.8-3114.4 m)
     - Well 5 (well5.log, 0.1524 m sonic 999.9-2675.4 & 3184.2-3762.1 m, density 2749.1-3762.1 m)
  3. Four independent real North Sea VSP Q datasets:
     - Volve 15/9-F-15A zero-offset VSP (vsp_q2.json, 187 levels, TVD 1005-3135 m, 5 bands)
     - Viking Graben Well 4 VSP Q (well4.Q, 100 levels, 1320-3120 m)
     - Viking Graben Well 5 VSP Q (well5.Q, 146 levels, 1160-3740 m)
     - Viking Graben Well 7 VSP Q (well7.Q,  80 levels,  960-2550 m)
  4. P2 Volve dline=5081 results JSONs (read-only) for exact closed-form reconciliation:
     1000/Q_corr(beta_c) = 1000/Q_eff + (1000 * beta_c) / (pi * dt_res_q0 * q0) * Cov(f, ln f) / Var(f)
     matching uq_rtm_p2_core.m::est_q_eff_spectral_ratio (lines 995-1002) verbatim.

Convention (Walden & Hosken 1985; matching uq_rtm_p2_core.m):
  Amplitude spectrum |R(f)| ~ f^{beta_c}  (i.e. power spectrum |R(f)|^2 ~ f^{2*beta_c}).
  White reflectivity: beta_c = 0. Blue reflectivity: beta_c > 0.
"""
import json
import math
import os
import re
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)

VOLVE_LAS_DIR = r"c:\Users\qq175\Downloads\研究\volve_avo_p0_redesign_20261202\data\raw\wells"
VOLVE_TRAJ_DIR = r"D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\volve_wells\traj"
VOLVE_FLD_DIR = r"D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld"
VOLVE_VSP_JSON = r"D:\ChatGPT\研究\地震衰减补偿研究\field_vsp_f15a_20261113\results\vsp_q2.json"
VIKING_WDIR = r"D:\tmp_uqrtm_p3_field_20261209\viking_line12\wells_extracted"
P2_RES_DIR = r"c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results"

SEED = 20261209
N_BOOT = 1000


def huber_fit(x: np.ndarray, y: np.ndarray, n_iter: int = 12):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return float("nan"), float("nan")
    b, a = np.polyfit(x, y, 1)
    w = np.ones_like(x)
    for _ in range(n_iter):
        sw = w.sum()
        if sw <= 0:
            break
        mx = (w * x).sum() / sw
        my = (w * y).sum() / sw
        denom = (w * (x - mx) ** 2).sum()
        if denom <= 1e-30:
            break
        b = (w * (x - mx) * (y - my)).sum() / denom
        a = my - b * mx
        r = y - (a + b * x)
        mad = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 1e-9)
        k = 1.345 * mad
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
    return float(b), float(a)


def ols_with_boot(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 4:
        return dict(n=int(n), slope_ols=None, slope_huber=None, r2_ols=None,
                    ci90=[None, None], ci95=[None, None], boot_se=None)
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = max(float(np.sum((y - y.mean()) ** 2)), 1e-30)
    r2 = 1.0 - ss_res / ss_tot
    bh, _ = huber_fit(x, y)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = x[idx]
    yb = y[idx]
    xbc = xb - xb.mean(axis=1, keepdims=True)
    ybc = yb - yb.mean(axis=1, keepdims=True)
    denom = np.sum(xbc * xbc, axis=1)
    ok = denom > 1e-24
    bs = np.sum(xbc[ok] * ybc[ok], axis=1) / denom[ok]
    return dict(
        n=int(n),
        slope_ols=float(b),
        slope_huber=float(bh),
        intercept_ols=float(a),
        r2_ols=float(r2),
        ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
        ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        boot_se=float(np.std(bs, ddof=1)),
    )


def backus_time_reflectivity(tvd: np.ndarray, vp: np.ndarray, rho: np.ndarray,
                             dt_s: float = 0.001, max_gap_m: float = 5.0):
    """Upscale fine (tvd, vp, rho) onto uniform 2-way vertical traveltime grid via
    Backus/harmonic slowness (1/vp) and arithmetic density averaging inside each dt_s bin."""
    o = np.argsort(tvd)
    tvd, vp, rho = tvd[o], vp[o], rho[o]
    # Remove duplicate/non-increasing depths
    keep = np.concatenate(([True], np.diff(tvd) > 1e-4))
    tvd, vp, rho = tvd[keep], vp[keep], rho[keep]
    # Pick longest contiguous segment with no gap > max_gap_m
    gaps = np.where(np.diff(tvd) > max_gap_m)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps + 1, [tvd.size]))
    best = int(np.argmax(ends - starts))
    sl = slice(starts[best], ends[best])
    z, v, d = tvd[sl], vp[sl], rho[sl]
    dz = np.diff(z)
    s_mid = 0.5 * (1.0 / v[:-1] + 1.0 / v[1:])
    t2w = np.concatenate(([0.0], np.cumsum(2.0 * dz * s_mid)))
    nt = int(math.floor(t2w[-1] / dt_s))
    if nt < 32:
        return None
    bin_idx = np.clip((t2w / dt_s).astype(np.int64), 0, nt - 1)
    cnt = np.bincount(bin_idx, minlength=nt).astype(np.float64)
    slow_sum = np.bincount(bin_idx, weights=1.0 / v, minlength=nt)
    rho_sum = np.bincount(bin_idx, weights=d, minlength=nt)
    valid = cnt > 0
    if not np.all(valid):
        ti = np.arange(nt)
        slow_avg = np.interp(ti, ti[valid], slow_sum[valid] / cnt[valid])
        rho_avg = np.interp(ti, ti[valid], rho_sum[valid] / cnt[valid])
    else:
        slow_avg = slow_sum / cnt
        rho_avg = rho_sum / cnt
    vp_avg = 1.0 / slow_avg
    imp = vp_avg * rho_avg
    r = (imp[1:] - imp[:-1]) / (imp[1:] + imp[:-1])
    return dict(
        z_range=[float(z[0]), float(z[-1])],
        n_raw=int(z.size),
        n_bins=int(nt),
        t2w_span_s=float(nt * dt_s),
        dt_s=float(dt_s),
        vp_mean=float(vp_avg.mean()),
        r=r,
        frac_interpolated_bins=float(1.0 - valid.mean()),
    )


def fit_beta_spectrum(r: np.ndarray, dx: float, bands, rng: np.random.Generator, scale_unit: float = 1.0):
    """Fit log |R(u)| = c + beta_c * log(u) over requested bands using Hann-windowed FFT.
    NOTE: E[log |R_k|] = log(sigma_k) - gamma_E/2 has constant additive shift, ZERO slope bias.
    Uses unpadded (n = len(r)) FFT so adjacent bins are maximally independent for bootstrap CI."""
    r = np.asarray(r, dtype=np.float64)
    r = r - r.mean()
    n = r.size
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(r * win, n=n))
    u = np.fft.rfftfreq(n, d=dx) * scale_unit
    out = {}
    for label, lo, hi in bands:
        m = (u >= lo) & (u <= hi) & (spec > 1e-30)
        res = ols_with_boot(np.log(u[m]), np.log(spec[m]), rng)
        res["band"] = [float(lo), float(hi)]
        res["df"] = float(u[1] - u[0]) if u.size > 1 else None
        out[label] = res
    return out


def backus_depth_reflectivity(tvd: np.ndarray, vp: np.ndarray, rho: np.ndarray,
                              dz_m: float = 10.0, max_gap_m: float = 15.0):
    """Upscale fine (tvd, vp, rho) to uniform TVDSS depth spacing dz_m (matching fld_well.py 10 m check)."""
    o = np.argsort(tvd)
    tvd, vp, rho = tvd[o], vp[o], rho[o]
    gaps = np.where(np.diff(tvd) > max_gap_m)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps + 1, [tvd.size]))
    best = int(np.argmax(ends - starts))
    sl = slice(starts[best], ends[best])
    z, v, d = tvd[sl], vp[sl], rho[sl]
    zg = np.arange(math.ceil(z[0] / dz_m) * dz_m, math.floor(z[-1] / dz_m) * dz_m + 1e-6, dz_m)
    if zg.size < 16:
        return None
    imp_fine = v * d
    zi = np.array([imp_fine[(z >= a - 0.5 * dz_m) & (z < a + 0.5 * dz_m)].mean()
                   if np.any((z >= a - 0.5 * dz_m) & (z < a + 0.5 * dz_m)) else np.nan for a in zg])
    good = np.isfinite(zi)
    zg, zi = zg[good], zi[good]
    r = (zi[1:] - zi[:-1]) / (zi[1:] + zi[:-1])
    return dict(z_range=[float(zg[0]), float(zg[-1])], n_bins=int(zg.size), dz_m=float(dz_m), r=r)


def load_volve_las(fn: str):
    lines = open(fn, encoding="latin-1", errors="ignore").read().splitlines()
    cols = []
    in_c = False
    data_start = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("~C"):
            in_c = True
            continue
        if s.startswith("~A"):
            data_start = i + 1
            break
        if s.startswith("~") and in_c:
            in_c = False
        if in_c and s and not s.startswith("#"):
            cols.append(s.split(".")[0].strip().upper())
    ci_z = cols.index("DEPTH")
    ci_dt = cols.index("DT")
    ci_rh = cols.index("RHOB")
    arr = np.loadtxt(lines[data_start:], usecols=(ci_z, ci_dt, ci_rh))
    ok = (arr[:, 1] > 30.0) & (arr[:, 1] < 220.0) & (arr[:, 2] > 1.3) & (arr[:, 2] < 3.4) & np.all(np.isfinite(arr), axis=1)
    md = arr[ok, 0]
    vp = 0.3048 / (arr[ok, 1] * 1e-6)
    rho = arr[ok, 2] * 1000.0
    return md, vp, rho


def load_volve_traj_txt(fn: str):
    txt = open(fn, encoding="latin-1").read()
    kb = float(re.search(r"KB-MSL:\s*([\d.]+)", txt).group(1))
    rows = []
    for ln in txt.splitlines():
        p = ln.split()
        if len(p) >= 8 and re.match(r"^\d", p[0]):
            try:
                rows.append([float(p[0]), float(p[1]), float(p[3]) - kb, float(p[6]), float(p[7])])
            except ValueError:
                pass
    return np.array(rows, dtype=np.float64), kb


def load_viking_log(fn: str, is_well4: bool):
    lines = open(fn, encoding="latin-1").read().splitlines()
    sep = [i for i, l in enumerate(lines) if "____" in l][-1]
    a = np.array([[float(x) for x in l.split()] for l in lines[sep + 1:] if len(l.split()) == 7], dtype=np.float64)
    dept = a[:, 0]
    rhob = a[:, 3]
    velc = a[:, 6] if is_well4 else a[:, 5]
    return dept, velc * 1000.0, rhob


def load_viking_q(fn: str):
    lines = open(fn, encoding="latin-1").read().splitlines()
    sep = [i for i, l in enumerate(lines) if "____" in l][-1]
    a = np.array([[float(x) for x in l.split()] for l in lines[sep + 1:] if len(l.split()) == 4], dtype=np.float64)
    a = a[np.argsort(a[:, 0])]
    return a  # cols: depth_m, t1w_s, t2w_ms, Q


def exact_q_blue_corr(q_eff: float, dt_res_q0_s: float, q0: float, f_vec: np.ndarray, beta_c: float,
                      q_bounds=(30.0, 600.0)):
    """Exact closed-form match to uq_rtm_p2_core.m::est_q_eff_spectral_ratio (lines 995-1002)."""
    f = np.asarray(f_vec, dtype=np.float64)
    lf = np.log(f)
    slope_lf = float(np.cov(f, lf, ddof=0)[0, 1] / np.var(f, ddof=0))
    invq_eff = 1.0 / float(q_eff)
    invq_corr = invq_eff + (float(beta_c) * slope_lf) / (math.pi * float(dt_res_q0_s) * float(q0))
    q_unclamped = (1.0 / invq_corr) if invq_corr > 1e-9 else float("inf")
    q_clamped = min(max(1.0 / max(invq_corr, 1e-6), q_bounds[0]), q_bounds[1])
    return dict(
        beta_c=float(beta_c),
        slope_lnf_vs_f=slope_lf,
        invq1000_eff=float(1000.0 * invq_eff),
        invq1000_corr=float(1000.0 * invq_corr),
        Q_corr_unclamped=float(q_unclamped) if math.isfinite(q_unclamped) else None,
        Q_corr_clamped=float(q_clamped),
    )


def beta_needed_for_target_q(q_eff: float, q_target: float, dt_res_q0_s: float, q0: float, f_vec: np.ndarray):
    f = np.asarray(f_vec, dtype=np.float64)
    slope_lf = float(np.cov(f, np.log(f), ddof=0)[0, 1] / np.var(f, ddof=0))
    d_invq = (1.0 / float(q_target)) - (1.0 / float(q_eff))
    return float(d_invq * (math.pi * float(dt_res_q0_s) * float(q0)) / slope_lf)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    f_bands = [
        ("6_25Hz", 6.0, 25.0),
        ("8_35Hz", 8.0, 35.0),
        ("6_45Hz", 6.0, 45.0),
        ("10_80Hz", 10.0, 80.0),
    ]
    k_bands = [
        ("2_10cyckm", 2.0, 10.0),
        ("3_18cyckm", 3.0, 18.0),
        ("4_30cyckm", 4.0, 30.0),
    ]

    wells_out = {}

    # ---- 1. Volve fine 0.10 m LAS wells (F-1A, F-1B, F-11A) ----
    las_specs = [
        ("Volve_F-1A", "15_9_F_1A_NPD7224.las", "csv", "15_9_F_1A_survey.csv"),
        ("Volve_F-11A", "15_9_F_11A_NPD7079.las", "csv", "15_9_F_11A_survey.csv"),
        ("Volve_F-1B", "15_9_F_1B_NPD7264.las", "txt", "Volve F_F-1_F-1 B_F-1 B_ACTUAL.txt"),
    ]
    for wname, lfn, tmode, tfn in las_specs:
        md, vp, rho = load_volve_las(os.path.join(VOLVE_LAS_DIR, lfn))
        if tmode == "csv":
            sv = np.loadtxt(os.path.join(VOLVE_LAS_DIR, tfn), delimiter=",", skiprows=1)
            tvd = np.interp(md, sv[:, 0], sv[:, 4])
            inc = np.interp(md, sv[:, 0], sv[:, 1])
            tsrc = tfn
        else:
            sv, kb = load_volve_traj_txt(os.path.join(VOLVE_TRAJ_DIR, tfn))
            tvd = np.interp(md, sv[:, 0], sv[:, 2])
            inc = np.interp(md, sv[:, 0], sv[:, 1])
            tsrc = f"{tfn} (KB={kb:.1f}m)"
        tr1 = backus_time_reflectivity(tvd, vp, rho, dt_s=0.001, max_gap_m=5.0)
        tr2 = backus_time_reflectivity(tvd, vp, rho, dt_s=0.002, max_gap_m=5.0)
        dz10 = backus_depth_reflectivity(tvd, vp, rho, dz_m=10.0, max_gap_m=15.0)
        entry = dict(
            basin="Volve_South_Viking_Graben",
            source=lfn,
            traj_source=tsrc,
            log_type="acoustic_impedance_DT_RHOB",
            raw_dz_m=0.10,
            n_valid_raw=int(md.size),
            md_range_m=[float(md.min()), float(md.max())],
            tvdss_range_m=[float(tvd.min()), float(tvd.max())],
            inc_deg_median=float(np.median(inc)),
            inc_deg_range=[float(inc.min()), float(inc.max())],
            time_1ms={k: v for k, v in tr1.items() if k != "r"},
            beta_time_1ms=fit_beta_spectrum(tr1["r"], 0.001, f_bands, rng, 1.0),
            beta_time_2ms=fit_beta_spectrum(tr2["r"], 0.002, f_bands, rng, 1.0),
            depth_10m={k: v for k, v in dz10.items() if k != "r"},
            beta_depth_10m=fit_beta_spectrum(dz10["r"], 10.0, k_bands, rng, 1000.0),
        )
        # Depth-converted MD fine dz=1 m wavenumber check for comparison
        dz1 = backus_depth_reflectivity(tvd, vp, rho, dz_m=1.0, max_gap_m=5.0)
        if dz1 is not None:
            entry["beta_depth_1m"] = fit_beta_spectrum(dz1["r"], 1.0, k_bands, rng, 1000.0)
        wells_out[wname] = entry

    # ---- 2. Volve pre-binned 10 m TVDSS wells (F-5, F-14) ----
    for wshort in ("F-5", "F-14"):
        bfn = os.path.join(VOLVE_FLD_DIR, f"well_{wshort}.bin")
        jfn = os.path.join(VOLVE_FLD_DIR, f"well_{wshort}.json")
        meta = json.load(open(jfn, encoding="utf-8"))
        a = np.fromfile(bfn, dtype=np.float32).reshape(-1, 4)
        zw, rw = a[:, 0].astype(np.float64), a[:, 3].astype(np.float64)
        dzw = float(np.median(np.diff(zw)))
        # Approximate average 2-way dt using midpoint of Vp range (documented approximation since raw DLIS needs dlisio)
        vp_approx = 0.5 * (meta["vp"][0] + meta["vp"][1])
        dt_approx = 2.0 * dzw / vp_approx
        wells_out[f"Volve_{wshort}"] = dict(
            basin="Volve_South_Viking_Graben",
            source=f"well_{wshort}.bin (pre-binned 10 m from composite DLIS/LIS)",
            log_type="acoustic_impedance_prebinned_10m",
            raw_dz_m=dzw,
            n_valid_raw=int(zw.size),
            tvdss_range_m=[float(zw.min()), float(zw.max())],
            vp_range_ms=meta["vp"],
            note="10 m TVDSS binning introduces slight sinc(k*dz) high-k roll-off near Nyquist (50 cyc/km); primary Volve beta_c relies on 0.10 m LAS wells.",
            beta_depth_10m=fit_beta_spectrum(rw[1:], dzw, k_bands, rng, 1000.0),
            beta_time_approx=fit_beta_spectrum(rw[1:], dt_approx, f_bands[:3], rng, 1.0),
        )

    # ---- 3. Viking Graben Well 4 (0.1524 m continuous 1011.8-3114.4 m) ----
    d4, vp4, rh4 = load_viking_log(os.path.join(VIKING_WDIR, "well4.log"), is_well4=True)
    ok4 = (vp4 > 1200.0) & (vp4 < 7000.0) & (rh4 > 1000.0) & (rh4 < 3500.0)
    d4, vp4, rh4 = d4[ok4], vp4[ok4], rh4[ok4]
    w4_segs = {}
    for sname, zlo, zhi in [
        ("full_1012_3114m", 1000.0, 3200.0),
        ("shallow_anc_1012_1650m", 1000.0, 1650.0),
        ("mid_ovb_1650_2200m", 1650.0, 2200.0),
        ("deep_res_2200_3114m", 2200.0, 3200.0),
    ]:
        m = (d4 >= zlo) & (d4 <= zhi)
        tr = backus_time_reflectivity(d4[m], vp4[m], rh4[m], dt_s=0.001, max_gap_m=5.0)
        dz10 = backus_depth_reflectivity(d4[m], vp4[m], rh4[m], dz_m=10.0, max_gap_m=15.0)
        w4_segs[sname] = dict(
            time_1ms={k: v for k, v in tr.items() if k != "r"},
            beta_time_1ms=fit_beta_spectrum(tr["r"], 0.001, f_bands, rng, 1.0),
            beta_depth_10m=fit_beta_spectrum(dz10["r"], 10.0, k_bands, rng, 1000.0) if dz10 else None,
        )
    # Differential delta_beta_c = beta_c(deep_res) - beta_c(shallow_anc)
    w4_dbeta = {}
    for lbl, _, _ in f_bands:
        bd = w4_segs["deep_res_2200_3114m"]["beta_time_1ms"][lbl]
        bs = w4_segs["shallow_anc_1012_1650m"]["beta_time_1ms"][lbl]
        if bd["slope_ols"] is not None and bs["slope_ols"] is not None:
            se = math.hypot(bd["boot_se"], bs["boot_se"])
            w4_dbeta[lbl] = dict(
                delta_beta_ols=float(bd["slope_ols"] - bs["slope_ols"]),
                se_approx=float(se),
                beta_deep=float(bd["slope_ols"]),
                beta_shallow=float(bs["slope_ols"]),
            )
    wells_out["Viking_Well4"] = dict(
        basin="North_Viking_Graben_Line12",
        source="well4.log (Keys & Foster 1998, Public Domain)",
        cmp=808,
        x_m=11706.0,
        log_type="acoustic_impedance_VELC_RHOB",
        raw_dz_m=0.1524,
        n_valid_raw=int(d4.size),
        depth_range_m=[float(d4.min()), float(d4.max())],
        segments=w4_segs,
        delta_beta_deep_minus_shallow=w4_dbeta,
    )

    # ---- 4. Viking Graben Well 5 (0.1524 m: full AI in 3184-3762 m + VELC-only in 1000-2675 & 3184-3762 m) ----
    d5, vp5, rh5 = load_viking_log(os.path.join(VIKING_WDIR, "well5.log"), is_well4=False)
    ok5_ai = (vp5 > 1200.0) & (vp5 < 7000.0) & (rh5 > 1000.0) & (rh5 < 3500.0)
    ok5_vp = (vp5 > 1200.0) & (vp5 < 7000.0)
    w5_segs = {}
    # Full AI deep segment
    tr_ai = backus_time_reflectivity(d5[ok5_ai], vp5[ok5_ai], rh5[ok5_ai], dt_s=0.001, max_gap_m=5.0)
    dz10_ai = backus_depth_reflectivity(d5[ok5_ai], vp5[ok5_ai], rh5[ok5_ai], dz_m=10.0, max_gap_m=15.0)
    w5_segs["deep_AI_3184_3762m"] = dict(
        log_type="VELC_plus_RHOB",
        time_1ms={k: v for k, v in tr_ai.items() if k != "r"},
        beta_time_1ms=fit_beta_spectrum(tr_ai["r"], 0.001, f_bands, rng, 1.0),
        beta_depth_10m=fit_beta_spectrum(dz10_ai["r"], 10.0, k_bands, rng, 1000.0) if dz10_ai else None,
    )
    # Velocity-only (and Gardner rho=310*vp^0.25) across shallow anchor, mid, deep
    for sname, zlo, zhi, use_gardner in [
        ("shallow_anc_VP_1000_1650m", 999.0, 1650.0, False),
        ("mid_ovb_VP_1650_2675m", 1650.0, 2680.0, False),
        ("upper_cont_VP_1000_2675m", 999.0, 2680.0, False),
        ("deep_VP_3184_3762m", 3180.0, 3770.0, False),
        ("deep_Gardner_3184_3762m", 3180.0, 3770.0, True),
    ]:
        m = ok5_vp & (d5 >= zlo) & (d5 <= zhi)
        rho_use = (310.0 * (vp5[m] ** 0.25)) if use_gardner else np.full(m.sum(), 2200.0)
        tr = backus_time_reflectivity(d5[m], vp5[m], rho_use, dt_s=0.001, max_gap_m=5.0)
        w5_segs[sname] = dict(
            log_type="Gardner_rho" if use_gardner else "VELC_const_rho",
            time_1ms={k: v for k, v in tr.items() if k != "r"},
            beta_time_1ms=fit_beta_spectrum(tr["r"], 0.001, f_bands, rng, 1.0),
        )
    w5_dbeta = {}
    for lbl, _, _ in f_bands:
        bd = w5_segs["deep_VP_3184_3762m"]["beta_time_1ms"][lbl]
        bs = w5_segs["shallow_anc_VP_1000_1650m"]["beta_time_1ms"][lbl]
        if bd["slope_ols"] is not None and bs["slope_ols"] is not None:
            w5_dbeta[lbl] = dict(
                delta_beta_ols=float(bd["slope_ols"] - bs["slope_ols"]),
                se_approx=float(math.hypot(bd["boot_se"], bs["boot_se"])),
                beta_deep=float(bd["slope_ols"]),
                beta_shallow=float(bs["slope_ols"]),
            )
    wells_out["Viking_Well5"] = dict(
        basin="North_Viking_Graben_Line12",
        source="well5.log (Keys & Foster 1998, Public Domain)",
        cmp=1572,
        x_m=21256.0,
        log_type="VELC_plus_deep_RHOB (VELC gap 2675.4-3184.2 m)",
        raw_dz_m=0.1524,
        n_valid_ai=int(ok5_ai.sum()),
        n_valid_vp=int(ok5_vp.sum()),
        segments=w5_segs,
        delta_beta_vp_deep_minus_shallow=w5_dbeta,
    )

    # Pooled summary of fine high-res beta_c across 5 fine AI wells (Volve F-1A/F-1B/F-11A + Viking W4 full/deep + Viking W5 deep AI)
    pooled_fine = {}
    for lbl, _, _ in f_bands:
        vals = [
            ("Volve_F-1A", wells_out["Volve_F-1A"]["beta_time_1ms"][lbl]["slope_ols"]),
            ("Volve_F-11A", wells_out["Volve_F-11A"]["beta_time_1ms"][lbl]["slope_ols"]),
            ("Volve_F-1B", wells_out["Volve_F-1B"]["beta_time_1ms"][lbl]["slope_ols"]),
            ("Viking_Well4_full", wells_out["Viking_Well4"]["segments"]["full_1012_3114m"]["beta_time_1ms"][lbl]["slope_ols"]),
            ("Viking_Well5_deepAI", wells_out["Viking_Well5"]["segments"]["deep_AI_3184_3762m"]["beta_time_1ms"][lbl]["slope_ols"]),
        ]
        vv = np.array([v for _, v in vals if v is not None], dtype=np.float64)
        pooled_fine[lbl] = dict(
            per_well={k: float(v) if v is not None else None for k, v in vals},
            n_wells=int(vv.size),
            mean=float(vv.mean()),
            median=float(np.median(vv)),
            std=float(vv.std(ddof=1)) if vv.size > 1 else 0.0,
            min=float(vv.min()),
            max=float(vv.max()),
        )

    # ---- 5. Four Independent Real North Sea VSP Q Wells ----
    vsp_out = {}
    vj = json.load(open(VOLVE_VSP_JSON, encoding="utf-8"))
    tvd_v = np.array(vj["tvd"], dtype=np.float64)
    t1_v = np.array(vj["t"], dtype=np.float64)
    f15_bands = {}
    for bname in ("10-60", "10-80", "15-100", "20-100", "30-100"):
        ts = np.array(vj[bname], dtype=np.float64)
        seg_res = {}
        for sname, mask in [
            ("all_1005_3135m", np.ones_like(tvd_v, dtype=bool)),
            ("overburden_1005_2600m", tvd_v < 2600.0),
            ("reservoir_2600_3135m", tvd_v >= 2600.0),
        ]:
            fit = ols_with_boot(t1_v[mask], ts[mask], rng)
            invq1000 = 1000.0 * fit["slope_ols"]
            seg_res[sname] = dict(
                n_levels=int(mask.sum()),
                dt_1w_s=float(t1_v[mask].max() - t1_v[mask].min()),
                invq1000_ols=float(invq1000),
                invq1000_huber=float(1000.0 * fit["slope_huber"]),
                invq1000_ci90=[float(1000.0 * x) for x in fit["ci90"]],
                invq1000_ci95=[float(1000.0 * x) for x in fit["ci95"]],
                r2_ols=fit["r2_ols"],
                Q_ols=float(1000.0 / invq1000) if invq1000 > 0 else None,
                Q_ci90=[float(1000.0 / (1000.0 * fit["ci90"][1])) if fit["ci90"][1] > 0 else None,
                        float(1000.0 / (1000.0 * fit["ci90"][0])) if fit["ci90"][0] > 0 else None],
            )
        f15_bands[bname] = seg_res
    vsp_out["Volve_F-15A_VSP"] = dict(
        basin="Volve_South_Viking_Graben",
        source="field_vsp_f15a_20261113/results/vsp_q2.json (VSPNI_COMPUTED_1.SEGY raw stack, 187 levels)",
        tvd_range_m=[float(tvd_v.min()), float(tvd_v.max())],
        t1w_range_s=[float(t1_v.min()), float(t1_v.max())],
        bands=f15_bands,
        note="Deviated well (MD 133-3995 m, TVD 131-3135 m); zero reflectivity-color bias (direct downgoing wave); reservoir <2600 m dt_1w=0.13s too short to resolve Q.",
    )

    for wname, qfn, cmp_val, interior_hi in [
        ("Viking_Well4_Q", "well4.Q", 808, 3050.0),
        ("Viking_Well5_Q", "well5.Q", 1572, 3600.0),
        ("Viking_Well7_Q", "well7.Q", None, 2500.0),
    ]:
        qa = load_viking_q(os.path.join(VIKING_WDIR, qfn))
        zq, t1q, qval = qa[:, 0], qa[:, 1], qa[:, 3]
        tstar = t1q / qval
        # Both direct tabulated Q stats AND cumulative->interval regression d(t1w/Q)/dt1w
        fit_all = ols_with_boot(t1q, tstar, rng)
        m_int = zq <= interior_hi
        fit_int = ols_with_boot(t1q[m_int], tstar[m_int], rng)
        vsp_out[wname] = dict(
            basin="North_Viking_Graben_Line12",
            source=f"{qfn} (Keys & Foster 1998, Public Domain)",
            cmp=cmp_val,
            n_levels=int(qa.shape[0]),
            depth_range_m=[float(zq.min()), float(zq.max())],
            t1w_range_s=[float(t1q.min()), float(t1q.max())],
            tabulated_Q_stats=dict(
                min=float(qval.min()), p25=float(np.percentile(qval, 25)),
                median=float(np.median(qval)), mean=float(qval.mean()),
                p75=float(np.percentile(qval, 75)), max=float(qval.max()),
                harmonic_mean=float(1.0 / np.mean(1.0 / qval)),
            ),
            interval_if_cumulative_all=dict(
                z_range_m=[float(zq.min()), float(zq.max())],
                dt_1w_s=float(t1q.max() - t1q.min()),
                invq1000_ols=float(1000.0 * fit_all["slope_ols"]),
                invq1000_huber=float(1000.0 * fit_all["slope_huber"]),
                invq1000_ci95=[float(1000.0 * x) for x in fit_all["ci95"]],
                r2_ols=fit_all["r2_ols"],
                Q_int_ols=float(1.0 / fit_all["slope_ols"]) if fit_all["slope_ols"] > 0 else None,
                Q_int_huber=float(1.0 / fit_all["slope_huber"]) if fit_all["slope_huber"] > 0 else None,
            ),
            interval_if_cumulative_excl_bot_edge=dict(
                z_range_m=[float(zq[m_int].min()), float(zq[m_int].max())],
                dt_1w_s=float(t1q[m_int].max() - t1q[m_int].min()),
                invq1000_ols=float(1000.0 * fit_int["slope_ols"]),
                invq1000_huber=float(1000.0 * fit_int["slope_huber"]),
                invq1000_ci95=[float(1000.0 * x) for x in fit_int["ci95"]],
                r2_ols=fit_int["r2_ols"],
                Q_int_ols=float(1.0 / fit_int["slope_ols"]) if fit_int["slope_ols"] > 0 else None,
                Q_int_huber=float(1.0 / fit_int["slope_huber"]) if fit_int["slope_huber"] > 0 else None,
            ),
            note="Both direct tabulated Q(z) statistics and cumulative-to-interval regression d(t1w/Q)/dt1w are reported (Keys & Foster 1998 bottom 2-3 levels show steep boundary uptick, so interior-only fit is shown alongside full range).",
        )

    # ---- 6. Exact Quantitative Reconciliation with P2 Volve dline=5081 Q_eff ----
    recon = {}
    p2_v25 = os.path.join(P2_RES_DIR, "volve25_p2_fulldepth.json")
    p2_v45 = os.path.join(P2_RES_DIR, "volve45_248_p2_fulldepth.json")
    vol_betas_25 = [wells_out[k]["beta_time_1ms"]["6_25Hz"]["slope_ols"] for k in ("Volve_F-1A", "Volve_F-11A", "Volve_F-1B")]
    vol_betas_25 = [v for v in vol_betas_25 if v is not None]
    vol_betas_45 = [wells_out[k]["beta_time_1ms"]["6_45Hz"]["slope_ols"] for k in ("Volve_F-1A", "Volve_F-11A", "Volve_F-1B")]
    vol_betas_45 = [v for v in vol_betas_45 if v is not None]
    vg_dbeta_25 = w4_dbeta.get("6_25Hz", {}).get("delta_beta_ols")
    vg_dbeta_45 = w4_dbeta.get("6_45Hz", {}).get("delta_beta_ols")
    if os.path.isfile(p2_v25):
        j25 = json.load(open(p2_v25, encoding="utf-8"))
        qe = j25["blind_q_eff_zero_well_leak"]
        f_fit = np.arange(6.0, 23.0 + 1e-9, 0.25)
        dt_s = float(qe["dt_res_q0_ms"]) * 1e-3
        q0 = float(qe["q0"])
        q_ols = float(qe["Q_eff_ols"])
        cand = [0.0, 0.15, 0.28, round(pooled_fine["6_25Hz"]["median"], 4)]
        if vol_betas_25:
            cand.extend([round(float(np.median(vol_betas_25)), 4), round(float(np.mean(vol_betas_25)), 4)])
        if vg_dbeta_25 is not None:
            cand.append(round(float(vg_dbeta_25), 4))
        test_betas = sorted(set(cand))
        recon["Volve_5081_4_25Hz"] = dict(
            Q_eff_ols=q_ols, r2_ols=float(qe["r2_ols"]), dt_res_q0_ms=float(qe["dt_res_q0_ms"]), q0=q0,
            f_fit_range=qe["f_fit_range"],
            p2_reported_blue_sens_0_015_028=qe["Q_eff_blue_sens"],
            formula_check_vs_p2=[exact_q_blue_corr(q_ols, dt_s, q0, f_fit, b)["Q_corr_clamped"] for b in (0.0, 0.15, 0.28)],
            reconciliation_curve=[exact_q_blue_corr(q_ols, dt_s, q0, f_fit, b) for b in test_betas],
            beta_needed_for_Q_120=beta_needed_for_target_q(q_ols, 120.0, dt_s, q0, f_fit),
            beta_needed_for_Q_88_vsp_hi=beta_needed_for_target_q(q_ols, 88.0, dt_s, q0, f_fit),
            beta_needed_for_Q_61_vsp_lo=beta_needed_for_target_q(q_ols, 61.0, dt_s, q0, f_fit),
        )
    if os.path.isfile(p2_v45):
        j45 = json.load(open(p2_v45, encoding="utf-8"))
        qe = j45["blind_q_eff_full"]
        f_fit = np.arange(6.0, 38.0 + 1e-9, 0.25)
        dt_s = float(qe["dt_res_q0_ms"]) * 1e-3
        q0 = float(qe["q0"])
        q_ols = float(qe["Q_eff_ols"])
        cand = [0.0, 0.15, 0.28, round(pooled_fine["6_45Hz"]["median"], 4)]
        if vol_betas_45:
            cand.extend([round(float(np.median(vol_betas_45)), 4), round(float(np.mean(vol_betas_45)), 4)])
        if vg_dbeta_45 is not None:
            cand.append(round(float(vg_dbeta_45), 4))
        test_betas = sorted(set(cand))
        recon["Volve_5081_4_45Hz"] = dict(
            Q_eff_ols=q_ols, r2_ols=float(qe["r2_ols"]), dt_res_q0_ms=float(qe["dt_res_q0_ms"]), q0=q0,
            f_fit_range=qe["f_fit_range"],
            p2_reported_blue_sens_0_015_028=qe["Q_eff_blue_sens"],
            formula_check_vs_p2=[exact_q_blue_corr(q_ols, dt_s, q0, f_fit, b)["Q_corr_clamped"] for b in (0.0, 0.15, 0.28)],
            reconciliation_curve=[exact_q_blue_corr(q_ols, dt_s, q0, f_fit, b) for b in test_betas],
            beta_needed_for_Q_120=beta_needed_for_target_q(q_ols, 120.0, dt_s, q0, f_fit),
            beta_needed_for_Q_88_vsp_hi=beta_needed_for_target_q(q_ols, 88.0, dt_s, q0, f_fit),
            beta_needed_for_Q_61_vsp_lo=beta_needed_for_target_q(q_ols, 61.0, dt_s, q0, f_fit),
        )

    out = dict(
        experiment="P3_FWP1_cross_basin_well_vsp_synthesis",
        seed=SEED,
        n_boot=N_BOOT,
        n_sonic_density_wells=7,
        n_vsp_q_wells=4,
        attribution=dict(
            volve="Equinor ASA Volve Data Village (Equinor Open Data License)",
            viking_graben="Keys & Foster (1998), SEG Open File Publications No. 4, 1-12, doi:10.1190/1.9781560802082.ch1 (Public Domain; Zenodo 23481108)",
        ),
        wells=wells_out,
        pooled_fine_ai_beta_c=pooled_fine,
        vsp_q_wells=vsp_out,
        p2_volve_reconciliation=recon,
        elapsed_s=float(time.time() - t0),
    )
    out_fn = os.path.join(RES_DIR, "p3_well_vsp_synthesis.json")
    with open(out_fn, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_fn} in {out['elapsed_s']:.2f}s")
    print("Pooled fine AI beta_c medians:")
    for lbl, st in pooled_fine.items():
        print(f"  {lbl:8s}: median={st['median']:+.3f}, mean={st['mean']:+.3f} (sd={st['std']:.3f}), range=[{st['min']:+.3f}, {st['max']:+.3f}]")
    def _fmt_db(db, k):
        v = db.get(k, {}).get("delta_beta_ols")
        return f"{v:+.3f}" if v is not None else "N/A"
    print(f"Viking Well 4 delta_beta (deep-shallow) [6-25, 8-35, 6-45]: "
          f"{_fmt_db(w4_dbeta,'6_25Hz')}, {_fmt_db(w4_dbeta,'8_35Hz')}, {_fmt_db(w4_dbeta,'6_45Hz')}")
    print(f"Viking Well 5 VP delta_beta (deep-shallow) [6-25, 8-35, 6-45]: "
          f"{_fmt_db(w5_dbeta,'6_25Hz')}, {_fmt_db(w5_dbeta,'8_35Hz')}, {_fmt_db(w5_dbeta,'6_45Hz')}")
    for wk in ("Viking_Well4_Q", "Viking_Well5_Q", "Viking_Well7_Q"):
        vd = vsp_out[wk]
        print(f"{wk}: tab_med={vd['tabulated_Q_stats']['median']:.1f}, Q_int_all={vd['interval_if_cumulative_all']['Q_int_ols']}, Q_int_inner={vd['interval_if_cumulative_excl_bot_edge']['Q_int_ols']}")


if __name__ == "__main__":
    main()
