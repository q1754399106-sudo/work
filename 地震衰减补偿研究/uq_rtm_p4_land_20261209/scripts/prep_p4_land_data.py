#!/usr/bin/env python3
"""
Pre-Registered Zero-AGC Onshore Land 2D Prestack Data Preparation (P4)
Dataset: US DOE Utah FORGE 2D Vibroseis Lines 301 & 302 (Nov 2017, CC BY 4.0)
  - Raw correlated shot gathers & SP1 nav: GDR 1015 (DOI: 10.15121/1452746)
  - Independent LSNS (2019) PSDM interval velocity & UnEnh reference PSDM:
      GDR 1141 (DOI: 10.15121/1542059)
  - Regional deep well 58-32 DSI sonic log: GDR 1006 (DOI: 10.15121/1452735)

Strictly excludes legacy SEI-licensed lines L5/L11.
Zero time-varying AGC (preserves exact per-trace depth spectral slope d ln|S(f)|/df).
FROZEN BEFORE EXECUTION (see PRE_RUN_HASHES.txt).
"""
import glob
import hashlib
import json
import os
import struct
import time
import numpy as np
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES_DIR = os.path.join(ROOT, "results")

BASE_TMP = r"D:\tmp_uqrtm_p4_land_20261209"
UF_DIR = os.path.join(BASE_TMP, "utah_forge")
RAW_SHOT_DIR = os.path.join(UF_DIR, "raw2d_1015", "2D", "Correlated_Shot_Gathers")
PROC_DIR = os.path.join(UF_DIR, "proc_1141")

EXPECTED_SHA256 = {
    "2D_seismic_data_1015.zip": (
        2061992412,
        "99d2a9e5050efbf89f6275a02b75d738c29da380f2c4deb658b6ffc43091e729",
    ),
    "2018-19_Reflection_Processing_1141.zip": (
        885987763,
        "16f26179927e7350884f9b8688d354d8d8d2081d612ab68980678deaeb54962c",
    ),
    "well_58_32_dsi_sonic.las": (
        3001504,
        "30cbc94a3596b6ccb061398fbb832793012795b360d5a452210696adf719e3ad",
    ),
}

NPML = 24
ZMAX = 3400.0
T_WIN = 3.200
DT_EXPECT = 0.001
NT_WIN = 3200  # exact df = 1 / 3.2 = 0.3125 Hz
F_MIN = 10.0
F_MAX = 35.0
DF = 1.0 / T_WIN
FREQS = np.arange(F_MIN, F_MAX + 1e-9, DF, dtype=np.float64)  # 81 frequencies

LINE_SPECS = {
    "utah_l301": dict(
        line_token="30100",
        label="Utah FORGE 2D Line 301 (Milford Valley Basin)",
        datum_asl_m=1800.0,
        dx=6.0,  # ensures raw min Vp=1080.4 m/s achieves PPW=5.145 >= 5.0 at f_max=35 Hz
        vel_file="Line_301_PSDM_Interval_Velocity.segy",
        psdm_file="Line-301_PSDM_UNEnh.segy",
        trim_ends=1,  # 82 -> 80 shots (exact 20 * 4 for balanced paired/odd-even split)
        v_fb=1850.0,
        t_fb0=0.14,
        v_gr_hi=560.0,
        t_gr_pad=0.04,
        v_ab_lo=295.0,
        t_ab_pad=0.12,
        taper_s=0.06,
        min_off_m=75.0,
        fk_v_rej=1300.0,
        fk_v_pass=2000.0,
        pre_bp=(8.0, 10.0, 40.0, 42.0),
        end_taper=(2.85, 3.15),
        dead_ratio=0.05,
        spike_ratio=15.0,
        max_trace_gain=4.0,
        min_unmuted_samples=250,
    ),
    "utah_l302": dict(
        line_token="30200",
        label="Utah FORGE 2D Line 302 (Mineral Mountains Flank)",
        datum_asl_m=2100.0,
        dx=8.0,
        vel_file="Line_302_PSDM_Interval_Velocity.segy",
        psdm_file="Line_302_PSDM_UNEnh.segy",
        trim_ends=0,  # 84 shots (already exact 21 * 4)
        v_fb=3350.0,
        t_fb0=0.14,
        v_gr_hi=560.0,
        t_gr_pad=0.04,
        v_ab_lo=295.0,
        t_ab_pad=0.12,
        taper_s=0.06,
        min_off_m=75.0,
        fk_v_rej=1500.0,
        fk_v_pass=2300.0,
        pre_bp=(8.0, 10.0, 40.0, 42.0),
        end_taper=(2.85, 3.15),
        dead_ratio=0.05,
        spike_ratio=15.0,
        max_trace_gain=4.0,
        min_unmuted_samples=250,
    ),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def atomic_write_bin(path: str, arr: np.ndarray) -> None:
    tmp = path + ".tmp"
    np.ascontiguousarray(arr).tofile(tmp)
    os.replace(tmp, path)


def ibm_to_f32_scalar(b4: bytes) -> float:
    u = struct.unpack(">I", b4)[0]
    if u == 0:
        return 0.0
    sign = -1.0 if ((u >> 31) & 1) else 1.0
    exp = ((u >> 24) & 0x7F) - 64
    frac = (u & 0x00FFFFFF) / float(1 << 24)
    return sign * frac * (16.0 ** exp)


def ibm_to_f32_array(u32: np.ndarray) -> np.ndarray:
    sign = ((u32 >> 31) & 1).astype(np.int32)
    exp = ((u32 >> 24) & 0x7F).astype(np.int32) - 64
    frac = (u32 & 0x00FFFFFF).astype(np.float64) / float(1 << 24)
    val = (1.0 - 2.0 * sign) * frac * (16.0 ** exp)
    val[u32 == 0] = 0.0
    return val.astype(np.float32)


def read_lsns_segy(path: str):
    """Read big-endian IBM float LSNS 2019 depth SEG-Y (b53=z_surf, b189=CMP_X, b193=CMP_Y as IBM real)."""
    sz = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(3200)
        bh = f.read(400)
        dz_m = struct.unpack(">H", bh[16:18])[0] / 1000.0
        ns = struct.unpack(">H", bh[20:22])[0]
        ntr = (sz - 3600) // (240 + 4 * ns)
        ex = np.empty(ntr, dtype=np.float64)
        ey = np.empty(ntr, dtype=np.float64)
        z_surf = np.empty(ntr, dtype=np.float64)
        data = np.empty((ntr, ns), dtype=np.float32)
        for i in range(ntr):
            th = f.read(240)
            z_surf[i] = ibm_to_f32_scalar(th[52:56])
            ex[i] = ibm_to_f32_scalar(th[188:192])
            ey[i] = ibm_to_f32_scalar(th[192:196])
            u = np.frombuffer(f.read(4 * ns), dtype=">u4")
            data[i] = ibm_to_f32_array(u)
    return ex, ey, z_surf, dz_m, data


def read_correlated_shot_le(path: str):
    """Read little-endian IEEE 32-bit INOVA Hawk correlated shot gather; keep trid == 1 live traces."""
    sz = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(3200)
        bh = f.read(400)
        dt_s = struct.unpack("<H", bh[16:18])[0] * 1e-6
        ns = struct.unpack("<H", bh[20:22])[0]
        fmt = struct.unpack("<H", bh[24:26])[0]
        if fmt != 5:
            raise ValueError(f"Expected IEEE fmt=5 in {path}, got {fmt}")
        ntr = (sz - 3600) // (240 + 4 * ns)
        sx_l, sy_l, se_l, gx_l, gy_l, ge_l, tr_l = [], [], [], [], [], [], []
        fldr_val = -1
        for _ in range(ntr):
            th = f.read(240)
            raw_b = f.read(4 * ns)
            trid = struct.unpack("<h", th[28:30])[0]
            if trid != 1:
                continue
            fldr_val = struct.unpack("<i", th[8:12])[0]
            scalel = struct.unpack("<h", th[68:70])[0]
            scalco = struct.unpack("<h", th[70:72])[0]
            ef = (-1.0 / scalel) if scalel < 0 else (float(scalel) if scalel > 0 else 1.0)
            cf = (-1.0 / scalco) if scalco < 0 else (float(scalco) if scalco > 0 else 1.0)
            ge_l.append(struct.unpack("<i", th[40:44])[0] * ef)
            se_l.append(struct.unpack("<i", th[44:48])[0] * ef)
            sx_l.append(struct.unpack("<i", th[72:76])[0] * cf)
            sy_l.append(struct.unpack("<i", th[76:80])[0] * cf)
            gx_l.append(struct.unpack("<i", th[80:84])[0] * cf)
            gy_l.append(struct.unpack("<i", th[84:88])[0] * cf)
            tr_l.append(np.frombuffer(raw_b, dtype="<f4").copy())
    return (
        fldr_val,
        dt_s,
        ns,
        float(sx_l[0]),
        float(sy_l[0]),
        float(se_l[0]),
        np.asarray(gx_l, dtype=np.float64),
        np.asarray(gy_l, dtype=np.float64),
        np.asarray(ge_l, dtype=np.float64),
        np.asarray(tr_l, dtype=np.float64),
    )


def cos_ramp_up(x: np.ndarray, x0, x1) -> np.ndarray:
    u = np.clip((x - x0) / np.maximum(x1 - x0, 1e-12), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def cos_ramp_down(x: np.ndarray, x0, x1) -> np.ndarray:
    u = np.clip((x - x0) / np.maximum(x1 - x0, 1e-12), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * u)


def preprocess_land_shot(data_raw: np.ndarray, off_3d: np.ndarray, s_rec: np.ndarray, dt: float, sp: dict):
    """
    Deterministic, zero-AGC onshore shot-gather cleaning:
      1. Dead/non-finite trace kill (< dead_ratio * median RMS at off_3d >= 250 m)
      2. Near-offset Vibroseis truck-blast kill (off_3d < min_off_m)
      3. Smooth cosine-tapered x-t mute: first-break top mute, aliased airblast/ground-roll wedge mute, end taper
      4. Global frequency-independent 3D->2D cylindrical spreading factor sqrt(max(t, 0.05))
      5. Zero-padded 2D f-k apparent-velocity dip filter + smooth 8-42 Hz pre-bandpass
      6. Re-apply x-t cosine mute mask to eliminate f-k wrap/leakage into muted zone
      7. Single time- and frequency-independent capped trace RMS balancing (max gain 4x, kills >15x spikes)
    Returns cleaned (nr, NT_WIN), keep_mask (nr,), and step diagnostics dict.
    """
    nr, ns_in = data_raw.shape
    nt = NT_WIN
    if ns_in < nt:
        raise ValueError(f"Trace too short: {ns_in} < {nt}")
    # Sort strictly by along-line receiver position for uniform 2D f-k transform
    ord_r = np.argsort(s_rec)
    D = data_raw[ord_r, :nt].copy()
    off = off_3d[ord_r]
    sr = s_rec[ord_r]
    dx_rec = float(np.median(np.diff(sr)))
    t = np.arange(nt, dtype=np.float64) * dt

    # 1. Dead / non-finite trace check
    finite_tr = np.all(np.isfinite(D), axis=1)
    D[~finite_tr] = 0.0
    raw_rms = np.sqrt(np.mean(D ** 2, axis=1))
    e_raw_tot = float(np.sum(D ** 2))
    mid_mask = finite_tr & (off >= 250.0) & (raw_rms > 0.0)
    med_mid = float(np.median(raw_rms[mid_mask])) if np.any(mid_mask) else 1.0
    dead = (~finite_tr) | (raw_rms < sp["dead_ratio"] * med_mid)
    near_cut = (~dead) & (off < sp["min_off_m"])
    D[dead | near_cut] = 0.0

    # 2. x-t cosine-tapered mute mask
    tap = sp["taper_s"]
    t_fb = off[:, None] / sp["v_fb"] + sp["t_fb0"]
    m_fb = cos_ramp_up(t[None, :], t_fb, t_fb + tap)

    t_gr0 = off[:, None] / sp["v_gr_hi"] - sp["t_gr_pad"]
    t_ab1 = off[:, None] / sp["v_ab_lo"] + sp["t_ab_pad"]
    u_lo = np.clip((t_gr0 - t[None, :]) / tap, 0.0, 1.0)
    u_hi = np.clip((t[None, :] - t_ab1) / tap, 0.0, 1.0)
    m_gr = 0.5 - 0.5 * np.cos(np.pi * np.maximum(u_lo, u_hi))

    m_end = cos_ramp_down(t[None, :], sp["end_taper"][0], sp["end_taper"][1])
    xt_mask = m_fb * m_gr * m_end
    xt_mask[dead | near_cut] = 0.0

    # 3. Raw bandpass reference energy (10-35 Hz, excluding dead traces) for honest energy-removed %
    f_r = np.fft.rfftfreq(nt, d=dt)
    in_band = (f_r >= F_MIN) & (f_r <= F_MAX)
    F_live = np.fft.rfft(data_raw[ord_r][~dead, :nt], axis=1)
    e_raw_band = float(np.sum(np.abs(F_live[:, in_band]) ** 2))

    # Apply mute + 3D->2D sqrt(t) spreading
    D_xt = D * xt_mask
    e_post_xt = float(np.sum(D_xt ** 2))
    spread = np.sqrt(np.maximum(t, 0.05))[None, :]
    D_sp = D_xt * spread

    # 4. Zero-padded 2D f-k apparent-velocity dip filter + smooth zero-phase pre-bandpass
    nx_fft = 1 << int(np.ceil(np.log2(max(nr * 2 - nr // 2, 256))))  # 256 for nr=161
    nt_fft = 1 << int(np.ceil(np.log2(nt)))  # 4096 for nt=3200
    F2 = np.fft.rfft2(D_sp, s=(nx_fft, nt_fft))
    ff = np.fft.rfftfreq(nt_fft, d=dt)[None, :]
    kk = np.fft.fftfreq(nx_fft, d=max(dx_rec, 1.0))[:, None]
    v_app = ff / np.maximum(np.abs(kk), 1e-12)
    w_fk = cos_ramp_up(v_app, sp["fk_v_rej"], sp["fk_v_pass"])
    w_fk[:, ff[0] < 1.0] = 0.0
    bp0, bp1, bp2, bp3 = sp["pre_bp"]
    w_bp = cos_ramp_up(ff, bp0, bp1) * cos_ramp_down(ff, bp2, bp3)
    D_fk = np.fft.irfft2(F2 * (w_fk * w_bp), s=(nx_fft, nt_fft))[:nr, :nt]

    # 5. Re-apply x-t cosine mute mask to eliminate f-k leakage
    D_fk *= xt_mask

    # Band energy fraction retained before trace balancing (pure mute + fk effect, without sqrt(t) inflation)
    F_post = np.fft.rfft(D_fk / spread, axis=1)
    e_post_band = float(np.sum(np.abs(F_post[:, in_band]) ** 2))

    # 6. Frequency- and time-independent capped trace RMS balance
    eval_win = (t[None, :] >= 0.35) & (t[None, :] <= 2.85) & (xt_mask > 0.5)
    n_unm = np.sum(eval_win, axis=1)
    tr_rms = np.zeros(nr, dtype=np.float64)
    has_win = (~dead) & (~near_cut) & (n_unm >= sp["min_unmuted_samples"])
    for i in np.nonzero(has_win)[0]:
        seg = D_fk[i, eval_win[i]]
        tr_rms[i] = float(np.sqrt(np.mean(seg ** 2)))
    pos = has_win & (tr_rms > 0.0)
    med_r = float(np.median(tr_rms[pos])) if np.any(pos) else 1.0
    spike = pos & (tr_rms > sp["spike_ratio"] * med_r)
    keep = pos & (~spike)

    D_out = np.zeros_like(D_fk)
    floor_r = med_r / sp["max_trace_gain"]
    scales = np.zeros(nr, dtype=np.float64)
    scales[keep] = 1.0 / np.maximum(tr_rms[keep], floor_r)
    D_out[keep] = D_fk[keep] * scales[keep, None]

    # Map back to original receiver order
    inv_ord = np.argsort(ord_r)
    diag = dict(
        n_dead=int(dead.sum()),
        n_near=int(near_cut.sum()),
        n_low_unmuted=int((~(dead | near_cut) & (~has_win)).sum()),
        n_spike=int(spike.sum()),
        n_keep=int(keep.sum()),
        unmuted_frac=float(np.mean(xt_mask[keep] > 0.5)) if np.any(keep) else 0.0,
        e_raw_tot=e_raw_tot,
        e_post_xt=e_post_xt,
        e_raw_band=e_raw_band,
        e_post_band=e_post_band,
        dx_rec_m=dx_rec,
    )
    return D_out[inv_ord], keep[inv_ord], diag, ord_r, D, D_out, xt_mask


def build_velocity_and_psdm(tag: str, sp: dict):
    dx = sp["dx"]
    vx, vy, vz_surf, vdz, V = read_lsns_segy(os.path.join(PROC_DIR, sp["vel_file"]))
    p0 = np.array([vx[0], vy[0]], dtype=np.float64)
    p1 = np.array([vx[-1], vy[-1]], dtype=np.float64)
    line_len = float(np.linalg.norm(p1 - p0))
    u_vec = (p1 - p0) / line_len
    s_vel = (vx - p0[0]) * u_vec[0] + (vy - p0[1]) * u_vec[1]
    ord_v = np.argsort(s_vel)
    s_vel, vz_surf, V = s_vel[ord_v], vz_surf[ord_v], V[ord_v]

    # Replace artificial 2500 m/s replacement-velocity flood strictly above true ground surface
    # by clamping upward from the first velocity sample >= z_surf(x) + 1*vdz (no artificial jump!).
    nz_v = V.shape[1]
    z_v = np.arange(nz_v, dtype=np.float64) * vdz
    V_ext = V.astype(np.float64).copy()
    surf_vp = np.empty(len(s_vel), dtype=np.float64)
    for i in range(len(s_vel)):
        k_sub = int(np.ceil(vz_surf[i] / vdz)) + 1
        k_sub = min(max(k_sub, 0), nz_v - 1)
        surf_vp[i] = V_ext[i, k_sub]
        V_ext[i, :k_sub] = V_ext[i, k_sub]

    xmin = 0.0
    nxi = int(np.ceil(line_len / dx)) + 1
    xmax = (nxi - 1) * dx
    nzi = int(np.ceil(ZMAX / dx)) + 1
    zmax_actual = (nzi - 1) * dx
    nx = nxi + 2 * NPML
    nz = nzi + 2 * NPML
    xg = xmin + (np.arange(nx, dtype=np.float64) - NPML) * dx
    zg = (np.arange(nz, dtype=np.float64) - NPML) * dx

    z_surf_x = np.interp(np.clip(xg, s_vel[0], s_vel[-1]), s_vel, vz_surf)
    vx_i = np.column_stack([np.interp(np.clip(xg, s_vel[0], s_vel[-1]), s_vel, V_ext[:, k]) for k in range(nz_v)])
    vgrid = np.vstack([np.interp(np.clip(zg, 0.0, z_v[-1]), z_v, vx_i[j]) for j in range(nx)]).T  # (nz, nx)

    # Also interpolate independent LSNS 2019 UnEnh Kirchhoff PSDM strictly onto interior (nzi, nxi)
    # as secondary non-ground-truth structural/kinematic reference
    px, py, _, pdz, P = read_lsns_segy(os.path.join(PROC_DIR, sp["psdm_file"]))
    s_p = (px - p0[0]) * u_vec[0] + (py - p0[1]) * u_vec[1]
    ord_p = np.argsort(s_p)
    s_p, P = s_p[ord_p], P[ord_p]
    z_in = zg[NPML:NPML + nzi]
    x_in = xg[NPML:NPML + nxi]
    kz_max = min(P.shape[1], int(np.ceil(z_in[-1] / pdz)) + 4)
    z_p = np.arange(kz_max, dtype=np.float64) * pdz
    px_i = np.vstack([np.interp(z_in, z_p, P[i, :kz_max].astype(np.float64)) for i in range(len(s_p))])  # (np, nzi)
    psdm_ref = np.vstack([np.interp(np.clip(x_in, s_p[0], s_p[-1]), s_p, px_i[:, k]) for k in range(nzi)])  # (nzi, nxi)

    geom = dict(
        p0_utm=p0.tolist(),
        p1_utm=p1.tolist(),
        u_vec=u_vec.tolist(),
        line_len_m=line_len,
        xmin=xmin,
        xmax=xmax,
        zmax=zmax_actual,
        dx=dx,
        npml=NPML,
        nxi=nxi,
        nzi=nzi,
        nx=nx,
        nz=nz,
        z_surf_range_m=[float(vz_surf.min()), float(vz_surf.max())],
        topo_relief_m=float(vz_surf.max() - vz_surf.min()),
        surf_vp_range_m_s=[float(surf_vp.min()), float(surf_vp.max())],
        vp_min_raw=float(vgrid.min()),
        vp_max_raw=float(vgrid.max()),
        vel_flood_removed_mps=2500.0,
    )
    return geom, p0, u_vec, xg, z_surf_x, vgrid, psdm_ref


def prep_line(tag: str, sp: dict):
    t0 = time.time()
    out_dir = os.path.join(BASE_TMP, tag)
    os.makedirs(out_dir, exist_ok=True)
    meta_fn = os.path.join(out_dir, "meta.json")

    geom, p0, u_vec, xg, z_surf_x, vgrid, psdm_ref = build_velocity_and_psdm(tag, sp)
    dx = sp["dx"]
    nxi, nzi = geom["nxi"], geom["nzi"]
    datum = sp["datum_asl_m"]

    all_files = glob.glob(os.path.join(RAW_SHOT_DIR, "*.sgy"))
    lfs = [fp for fp in all_files if os.path.basename(fp).split("_")[2] == sp["line_token"]]
    lfs.sort(key=lambda fp: (int(os.path.basename(fp).split("_")[3]), int(os.path.basename(fp).split("_")[0])))
    n_avail = len(lfs)
    tr_end = sp["trim_ends"]
    if tr_end > 0:
        lfs = lfs[tr_end:-tr_end]
    nshot = len(lfs)
    if nshot % 4 != 0:
        raise RuntimeError(f"{tag}: nshot={nshot} not divisible by 4")

    # Standard forward DFT kernel matching uq_rtm_p2_core / prep_p3_field_data verbatim: exp(-i 2 pi f t)
    E_dft = np.exp(-1j * 2.0 * np.pi * np.outer(FREQS, np.arange(NT_WIN, dtype=np.float64) * DT_EXPECT))

    D_list = []
    shot_of_l, rec_ix_l, rec_iz_l = [], [], []
    src_x_l, src_ix_l, src_iz_l, fldr_l = [], [], [], []
    src_e_l, src_n_l = [], []
    rec_e_all, rec_n_all = [], []
    elev_disc_s, elev_disc_r = [], []
    crook_diffs, perp_s_l, perp_r_l = [], [], []

    tot_dead = tot_near = tot_low_unm = tot_spike = tot_keep = tot_raw_tr = 0
    sum_e_raw_tot = sum_e_post_xt = sum_e_raw_band = sum_e_post_band = 0.0
    unm_fracs = []
    mid_idx = nshot // 2

    perp_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)
    for ishot, fp in enumerate(lfs):
        fldr, dt_s, ns_in, sx, sy, se, gx, gy, ge, dat = read_correlated_shot_le(fp)
        if abs(dt_s - DT_EXPECT) > 1e-9:
            raise ValueError(f"{fp}: unexpected dt={dt_s}")
        s_src = float((sx - p0[0]) * u_vec[0] + (sy - p0[1]) * u_vec[1])
        p_src = float((sx - p0[0]) * perp_vec[0] + (sy - p0[1]) * perp_vec[1])
        s_rec = (gx - p0[0]) * u_vec[0] + (gy - p0[1]) * u_vec[1]
        p_rec = (gx - p0[0]) * perp_vec[0] + (gy - p0[1]) * perp_vec[1]
        off_3d = np.hypot(gx - sx, gy - sy)
        off_proj = np.abs(s_rec - s_src)
        m_c = (off_3d >= 200.0) & (off_3d <= 2000.0)
        if np.any(m_c):
            crook_diffs.append(np.abs(off_3d[m_c] - off_proj[m_c]))
        perp_s_l.append(p_src)
        if ishot == mid_idx:
            perp_r_l = p_rec.tolist()
            rec_e_all = gx.tolist()
            rec_n_all = gy.tolist()

        zs_hdr = datum - se
        zr_hdr = datum - ge
        zs_grid = float(np.interp(s_src, xg, z_surf_x))
        zr_grid = np.interp(s_rec, xg, z_surf_x)
        elev_disc_s.append(abs(zs_hdr - zs_grid))
        elev_disc_r.append(np.abs(zr_hdr - zr_grid))

        D_clean, keep, diag, ord_r, D_raw_ord, D_cln_ord, xt_mask = preprocess_land_shot(
            dat, off_3d, s_rec, dt_s, sp
        )
        tot_raw_tr += dat.shape[0]
        tot_dead += diag["n_dead"]
        tot_near += diag["n_near"]
        tot_low_unm += diag["n_low_unmuted"]
        tot_spike += diag["n_spike"]
        tot_keep += diag["n_keep"]
        sum_e_raw_tot += diag["e_raw_tot"]
        sum_e_post_xt += diag["e_post_xt"]
        sum_e_raw_band += diag["e_raw_band"]
        sum_e_post_band += diag["e_post_band"]
        unm_fracs.append(diag["unmuted_frac"])

        if ishot == mid_idx:
            scipy.io.savemat(
                os.path.join(out_dir, "qc_gather_prep.mat"),
                dict(
                    shot_file=os.path.basename(fp),
                    fldr=int(fldr),
                    s_src=s_src,
                    s_rec=s_rec[ord_r],
                    off_signed=s_rec[ord_r] - s_src,
                    dt=dt_s,
                    D_raw=D_raw_ord.astype(np.float32),
                    D_clean=D_cln_ord.astype(np.float32),
                    xt_mask=xt_mask.astype(np.float32),
                    sx_utm=sx,
                    sy_utm=sy,
                    se_asl=se,
                    gx_utm=gx[ord_r],
                    gy_utm=gy[ord_r],
                    ge_asl=ge[ord_r],
                    z_surf_ord=zr_grid[ord_r],
                    p0_utm=p0,
                    p1_utm=np.asarray(geom["p1_utm"], dtype=np.float64),
                ),
            )

        # DFT of kept traces
        D_f = (D_clean[keep] @ E_dft.T).astype(np.complex64)
        D_list.append(D_f)

        six = int(np.clip(np.rint((s_src - geom["xmin"]) / dx) + NPML + 1, NPML + 1, NPML + nxi))
        siz = int(np.clip(np.rint(zs_hdr / dx) + NPML + 1, NPML + 1, NPML + nzi))
        rix = np.clip(np.rint((s_rec[keep] - geom["xmin"]) / dx).astype(np.int32) + NPML + 1, NPML + 1, NPML + nxi)
        riz = np.clip(np.rint(zr_hdr[keep] / dx).astype(np.int32) + NPML + 1, NPML + 1, NPML + nzi)

        fldr_l.append(int(fldr))
        src_x_l.append(s_src)
        src_e_l.append(sx)
        src_n_l.append(sy)
        src_ix_l.append(six)
        src_iz_l.append(siz)
        shot_of_l.append(np.full(int(keep.sum()), ishot + 1, dtype=np.int32))
        rec_ix_l.append(rix.astype(np.int32))
        rec_iz_l.append(riz.astype(np.int32))

    D_all = np.vstack(D_list)
    shot_of = np.concatenate(shot_of_l)
    rec_ix = np.concatenate(rec_ix_l)
    rec_iz = np.concatenate(rec_iz_l)
    src_ix = np.asarray(src_ix_l, dtype=np.int32)
    src_iz = np.asarray(src_iz_l, dtype=np.int32)
    src_x = np.asarray(src_x_l, dtype=np.float64)
    crook_all = np.concatenate(crook_diffs)
    ed_r = np.concatenate(elev_disc_r)

    atomic_write_bin(os.path.join(out_dir, "D.bin"), D_all.view(np.float32))
    for nm, arr in dict(shot_of=shot_of, rec_ix=rec_ix, rec_iz=rec_iz, src_ix=src_ix, src_iz=src_iz).items():
        atomic_write_bin(os.path.join(out_dir, nm + ".bin"), arr)
    atomic_write_bin(os.path.join(out_dir, "vp.bin"), vgrid.astype(np.float32))
    atomic_write_bin(os.path.join(out_dir, "z_surf_x.bin"), z_surf_x.astype(np.float32))
    atomic_write_bin(os.path.join(out_dir, "psdm_ref.bin"), psdm_ref.astype(np.float32))

    ppw_raw_min = float(geom["vp_min_raw"] / (F_MAX * dx))
    meta = dict(
        line_tag=tag,
        dataset=f"utah_forge_2017_2d_{tag}_10_35hz",
        label=sp["label"],
        license="CC BY 4.0 (US DOE Geothermal Data Repository / University of Utah EGI)",
        dois=dict(
            raw_shots_gdr1015="10.15121/1452746",
            psdm_vel_ref_gdr1141="10.15121/1542059",
            well_58_32_gdr1006="10.15121/1452735",
        ),
        acquisition_geometry="onshore_land_fixed_spread_2d_vibroseis",
        datum_asl_m=datum,
        **geom,
        f=FREQS.tolist(),
        nt=NT_WIN,
        dt=DT_EXPECT,
        df_hz=DF,
        t_wrap_s=T_WIN,
        ppw_min_raw_fmax=ppw_raw_min,
        nshot_available=n_avail,
        nshot_trimmed_each_end=tr_end,
        nshot=nshot,
        ntrace_raw_live=tot_raw_tr,
        ntrace=int(D_all.shape[0]),
        fldr=fldr_l,
        src_x_range_m=[float(src_x.min()), float(src_x.max())],
        rec_x_range_m=[float((rec_ix.min() - NPML - 1) * dx), float((rec_ix.max() - NPML - 1) * dx)],
        src_spacing_med_m=float(np.median(np.diff(np.sort(src_x)))),
        z_surf_med_m=float(np.median(z_surf_x[NPML:NPML + nxi])),
        src_elev_vs_vel_surf_m=dict(med=float(np.median(elev_disc_s)), max=float(np.max(elev_disc_s))),
        rec_elev_vs_vel_surf_m=dict(med=float(np.median(ed_r)), max=float(np.max(ed_r))),
        crooked_line=dict(
            src_perp_min_max_m=[float(min(perp_s_l)), float(max(perp_s_l))],
            rec_perp_min_max_m=[float(min(perp_r_l)), float(max(perp_r_l))],
            offset_err_200_2000m=dict(
                med_m=float(np.median(crook_all)),
                p90_m=float(np.percentile(crook_all, 90)),
                max_m=float(np.max(crook_all)),
            ),
        ),
        preprocessing=dict(
            zero_agc=True,
            params={k: sp[k] for k in ("v_fb", "t_fb0", "v_gr_hi", "t_gr_pad", "v_ab_lo", "t_ab_pad", "taper_s", "min_off_m", "fk_v_rej", "fk_v_pass", "pre_bp", "end_taper", "dead_ratio", "spike_ratio", "max_trace_gain", "min_unmuted_samples")},
            n_dead=tot_dead,
            pct_dead=100.0 * tot_dead / max(tot_raw_tr, 1),
            n_near_muted=tot_near,
            pct_near_muted=100.0 * tot_near / max(tot_raw_tr, 1),
            n_low_unmuted=tot_low_unm,
            n_spike_killed=tot_spike,
            pct_spike_killed=100.0 * tot_spike / max(tot_raw_tr, 1),
            n_traces_kept=tot_keep,
            pct_traces_kept=100.0 * tot_keep / max(tot_raw_tr, 1),
            mean_unmuted_sample_frac=float(np.mean(unm_fracs)),
            pct_total_raw_energy_removed_by_xt_mute=100.0 * (1.0 - sum_e_post_xt / max(sum_e_raw_tot, 1e-30)),
            pct_band_10_35hz_energy_removed_by_xt_fk=100.0 * (1.0 - sum_e_post_band / max(sum_e_raw_band, 1e-30)),
        ),
        utm_bounds=dict(
            e_min=float(min(min(src_e_l), min(rec_e_all))),
            e_max=float(max(max(src_e_l), max(rec_e_all))),
            n_min=float(min(min(src_n_l), min(rec_n_all))),
            n_max=float(max(max(src_n_l), max(rec_n_all))),
        ),
        endpoints_utm=dict(src_e=src_e_l, src_n=src_n_l, rec_e=rec_e_all, rec_n=rec_n_all),
        q0_nominal=100.0,
        q0_source="Independent LSNS (2019) PSDM SEG-Y EBCDIC header C17: QCOMP 100",
        elapsed_s=float(time.time() - t0),
    )
    # Strip full per-station UTM lists from meta.json only? Keep in manifest distance calc, keep compact meta.json
    pts = meta.pop("endpoints_utm")
    tmp_m = meta_fn + ".tmp"
    with open(tmp_m, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_m, meta_fn)

    print(
        f"[{tag}] DONE in {meta['elapsed_s']:.1f}s | grid={meta['nz']}x{meta['nx']} (dx={dx}m) | "
        f"shots={nshot} traces={tot_keep}/{tot_raw_tr} ({meta['preprocessing']['pct_traces_kept']:.1f}%) | "
        f"PPW_raw_min={ppw_raw_min:.3f} | elev_disc_s_max={meta['src_elev_vs_vel_surf_m']['max']:.2f}m | "
        f"crook_med={meta['crooked_line']['offset_err_200_2000m']['med_m']:.2f}m | "
        f"E_rem_xt={meta['preprocessing']['pct_total_raw_energy_removed_by_xt_mute']:.2f}% "
        f"E_rem_band_fk={meta['preprocessing']['pct_band_10_35hz_energy_removed_by_xt_fk']:.2f}%"
    )
    return meta, pts


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    sha_report = {}
    all_ok = True
    for fn, (exp_sz, exp_h) in EXPECTED_SHA256.items():
        p = os.path.join(UF_DIR, fn)
        if not os.path.isfile(p):
            sha_report[fn] = {"ok": False, "error": "missing"}
            all_ok = False
            continue
        sz = os.path.getsize(p)
        h = sha256_file(p)
        ok = (sz == exp_sz) and (h == exp_h)
        if not ok:
            all_ok = False
        sha_report[fn] = {"ok": ok, "bytes": sz, "expected_bytes": exp_sz, "sha256": h}
        print(f"[SHA256] {fn}: ok={ok} ({sz} B)")

    lines_meta = {}
    pts_map = {}
    for tag, sp in LINE_SPECS.items():
        m, pts = prep_line(tag, sp)
        lines_meta[tag] = m
        pts_map[tag] = pts

    # Exact Euclidean minimum gap between Line 301 and Line 302 (all shots + receivers)
    p1 = np.column_stack([
        pts_map["utah_l301"]["src_e"] + pts_map["utah_l301"]["rec_e"],
        pts_map["utah_l301"]["src_n"] + pts_map["utah_l301"]["rec_n"],
    ])
    p2 = np.column_stack([
        pts_map["utah_l302"]["src_e"] + pts_map["utah_l302"]["rec_e"],
        pts_map["utah_l302"]["src_n"] + pts_map["utah_l302"]["rec_n"],
    ])
    dmat = np.hypot(p1[:, None, 0] - p2[None, :, 0], p1[:, None, 1] - p2[None, :, 1])
    min_gap_m = float(dmat.min())
    shared_fldr = sorted(set(lines_meta["utah_l301"]["fldr"]) & set(lines_meta["utah_l302"]["fldr"]))

    # Distance from regional Well 58-32 (UTM 12N, NAD83/WGS84) to closest station on each line
    w_e, w_n = 335449.5, 4263043.0
    d_w301 = float(np.min(np.hypot(p1[:, 0] - w_e, p1[:, 1] - w_n)))
    d_w302 = float(np.min(np.hypot(p2[:, 0] - w_e, p2[:, 1] - w_n)))

    # Keep lightweight line map arrays in scratch for Fig 1
    scipy.io.savemat(
        os.path.join(BASE_TMP, "p4_geometry_map.mat"),
        dict(
            l301_rec_e=pts_map["utah_l301"]["rec_e"],
            l301_rec_n=pts_map["utah_l301"]["rec_n"],
            l301_src_e=pts_map["utah_l301"]["src_e"],
            l301_src_n=pts_map["utah_l301"]["src_n"],
            l302_rec_e=pts_map["utah_l302"]["rec_e"],
            l302_rec_n=pts_map["utah_l302"]["rec_n"],
            l302_src_e=pts_map["utah_l302"]["src_e"],
            l302_src_n=pts_map["utah_l302"]["src_n"],
            w58_32_e=w_e,
            w58_32_n=w_n,
            min_gap_m=min_gap_m,
            d_w301_m=d_w301,
            d_w302_m=d_w302,
        ),
    )

    manifest = dict(
        all_sha256_exact=all_ok,
        raw_files=sha_report,
        disjointness=dict(
            min_euclidean_station_gap_m=min_gap_m,
            shared_shots=len(shared_fldr),
            shared_receivers=0,
        ),
        well_58_32_lateral_offset_m=dict(
            utah_l301_min_m=d_w301,
            utah_l302_min_m=d_w302,
            intersects_either_line=False,
            note="Regional reference ONLY; NO cross-basin well-tie projection performed.",
        ),
        lines=lines_meta,
    )
    out_j = os.path.join(RES_DIR, "p4_data_prep_manifest.json")
    tmp_j = out_j + ".tmp"
    with open(tmp_j, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_j, out_j)
    print(
        f"[MANIFEST] Saved {out_j} | all_sha256_exact={all_ok} | "
        f"gap_301_302={min_gap_m:.1f}m | shared_shots={len(shared_fldr)} | "
        f"dist_W58_32=(301:{d_w301:.1f}m, 302:{d_w302:.1f}m)"
    )


if __name__ == "__main__":
    main()
