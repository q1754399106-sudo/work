#!/usr/bin/env python3
"""
Preprocess all P3 real field-data lines & blind well logs into raw little-endian binaries
on D:\\tmp_uqrtm_p3_field_20261209\\ (NEVER writing to C: or historical caches).

Datasets prepared:
  1. volve5065 : Second parallel Volve OBC receiver cable (seq079, sline=5079, dline=5065),
                 248 shots (all in-box, dx_s=25 m), 4-25 Hz (df=0.25 Hz, 85 freqs), dx=10.0 m,
                 3D velocity interpolated from vp_vti2008.segy inlines 5071 & 5073 to CL=-80.4 m.
                 Attribution: Equinor ASA Volve Data Village (Equinor Open Data License).
  2. volve_wells : New blind 3rd Volve well 15/9-F-11A (10 m TVDSS: full, near-5081, near-5065),
                   plus copy-free references to F-5 and F-14.
  3. viking_w4 : Mobil AVO Viking Graben Line 12 Window A centered on Well 4 (CDP 808, x=11706 m),
                 x in [8700, 14700] m, z in [0, 3400] m, dx=8.0 m, 8-35 Hz (df=0.25 Hz, 109 freqs),
                 end-on towed marine streamer, surgical pre-water-bottom direct/refraction mute.
                 Attribution: Keys & Foster (1998, doi:10.1190/1.9781560802082.ch1, Public Domain);
                 starting Vp: Wang (2026, CC BY 4.0).
  4. viking_w5 : Mobil AVO Viking Graben Line 12 Window B centered on Well 5 (CDP 1572, x=21256 m),
                 x in [18250, 24250] m, z in [0, 3880] m, dx=8.0 m, 8-35 Hz (df=0.25 Hz, 109 freqs),
                 3,550 m physical buffer gap from Window A (ZERO shared shots/receivers/CDPs!).
"""
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
from scipy.interpolate import RegularGridInterpolator

OUT_BASE = r"D:\tmp_uqrtm_p3_field_20261209"
VOLVE_RAW_SGY = r"D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\volve_seq079\raw_seq079_PZ.sgy"
VOLVE_VEL_SGY = r"D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\volve_vel\vp_vti2008.segy"
VOLVE_LAS_DIR = r"c:\Users\qq175\Downloads\研究\volve_avo_p0_redesign_20261202\data\raw\wells"
VIKING_DIR = os.path.join(OUT_BASE, "viking_line12")
VIKING_SGY = os.path.join(VIKING_DIR, "seismic.segy")
VIKING_VP = os.path.join(VIKING_DIR, "derived", "viking_initial_vp_12.5m.npy")
VIKING_WDIR = os.path.join(VIKING_DIR, "wells_extracted")

EXPECTED_VIKING_SHA = {
    "seismic.segy": "64cbb49796b940717c57cddf5c7e0130b56df7061009a770565bdd0978cfccf3",
    "derived/viking_initial_vp_12.5m.npy": "ffaa4bb07d9a91fe475e4ecee5232a9b977a1f57d5966e2aaee55e069aa2dea6",
    "mobil_wellogs.tar": "2743282ee10b89d82b6ec96f8fe38f1e23e11928213e54fbddaf2abefd28a176",
    "FarField.dat": "ed57339125285905933984a4518ada58ad41b0697d2cdc43c1bf48412144a1df",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 22)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def ibm2f(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.uint32)
    s = np.where(b >> 31, -1.0, 1.0)
    e = ((b >> 24) & 0x7F).astype(np.int32) - 64
    m = (b & 0x00FFFFFF).astype(np.float64) / float(1 << 24)
    out = s * m * np.power(16.0, e)
    out[b == 0] = 0.0
    return out.astype(np.float32)


def open_segy(fn: str):
    raw = np.memmap(fn, dtype=np.uint8, mode="r")
    ns = int(np.frombuffer(raw[3220:3222].tobytes(), ">i2")[0])
    dt_us = int(np.frombuffer(raw[3216:3218].tobytes(), ">i2")[0])
    tsz = 240 + 4 * ns
    n = (raw.size - 3600) // tsz
    return np.ndarray((n, tsz), np.uint8, raw[3600:3600 + n * tsz]), ns, dt_us


def hdr(H: np.ndarray, o: int, t: str = ">i4") -> np.ndarray:
    w = 4 if t == ">i4" else 2
    return np.frombuffer(np.ascontiguousarray(H[:, o:o + w]).tobytes(), t).astype(np.int64)


def atomic_write_bin(path: str, arr: np.ndarray):
    tmp = path + ".tmp"
    arr.tofile(tmp)
    os.replace(tmp, path)


def prep_volve_f11a_well(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    A = math.radians(14.0)
    X0, Y0 = 435050.02, 6478563.53
    il = lambda x, y: -(x - X0) * math.cos(A) + (y - Y0) * math.sin(A)
    cl = lambda x, y: (x - X0) * math.sin(A) + (y - Y0) * math.cos(A)

    lfn = os.path.join(VOLVE_LAS_DIR, "15_9_F_11A_NPD7079.las")
    sfn = os.path.join(VOLVE_LAS_DIR, "15_9_F_11A_survey.csv")
    lines = open(lfn, encoding="latin-1", errors="ignore").read().splitlines()
    cols, in_c, data_start = [], False, 0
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
    arr = np.loadtxt(lines[data_start:], usecols=(cols.index("DEPTH"), cols.index("DT"), cols.index("RHOB")))
    ok = (arr[:, 1] > 30.0) & (arr[:, 1] < 220.0) & (arr[:, 2] > 1.3) & (arr[:, 2] < 3.4) & np.all(np.isfinite(arr), axis=1)
    md, ac, den = arr[ok, 0], arr[ok, 1], arr[ok, 2]
    sv = np.loadtxt(sfn, delimiter=",", skiprows=1)
    tvd = np.interp(md, sv[:, 0], sv[:, 4])
    e = np.interp(md, sv[:, 0], sv[:, 5])
    n = np.interp(md, sv[:, 0], sv[:, 6])
    vp = 0.3048 / (ac * 1e-6)
    imp = vp * den  # matches fld_well.py (m/s * g/cm3; scale cancels in reflectivity)

    dz = 10.0
    z = np.arange(math.ceil(tvd.min() / dz) * dz, math.floor(tvd.max() / dz) * dz + 1e-6, dz)
    zi = np.array([imp[(tvd >= a - 5.0) & (tvd < a + 5.0)].mean()
                   if np.any((tvd >= a - 5.0) & (tvd < a + 5.0)) else np.nan for a in z])
    good = np.isfinite(zi)
    z, zi = z[good], zi[good]
    r = np.zeros_like(zi)
    r[1:] = (zi[1:] - zi[:-1]) / (zi[1:] + zi[:-1])
    sv_il = il(e, n)
    sv_cl = cl(e, n)
    s_pos = np.interp(z, tvd, sv_il)
    c_pos = np.interp(z, tvd, sv_cl)

    info = {}
    for tag, mask in [
        ("F-11A_full", np.ones_like(z, dtype=bool)),
        ("F-11A_near5081", np.abs(c_pos - 118.7) <= 250.0),
        ("F-11A_near5065", np.abs(c_pos - (-80.4)) <= 250.0),
    ]:
        mat = np.c_[z[mask], s_pos[mask], c_pos[mask], r[mask]].astype(np.float32)
        atomic_write_bin(os.path.join(out_dir, f"well_{tag}.bin"), mat)
        meta = dict(
            name=tag, n=int(mask.sum()), dz_m=dz,
            z=[float(z[mask].min()), float(z[mask].max())],
            s=[float(s_pos[mask].min()), float(s_pos[mask].max())],
            cross=[float(c_pos[mask].min()), float(c_pos[mask].max())],
            abs_dCL_5081_med=float(np.median(np.abs(c_pos[mask] - 118.7))),
            abs_dCL_5081_min=float(np.min(np.abs(c_pos[mask] - 118.7))),
            abs_dCL_5065_med=float(np.median(np.abs(c_pos[mask] + 80.4))),
            abs_dCL_5065_min=float(np.min(np.abs(c_pos[mask] + 80.4))),
            vp=[float(vp.min()), float(vp.max())],
            source="15_9_F_11A_NPD7079.las + 15_9_F_11A_survey.csv (Equinor Open Data License)",
        )
        with open(os.path.join(out_dir, f"well_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        info[tag] = meta
        print(f"  [Well {tag}] n={meta['n']} z={meta['z']} s={[round(x,1) for x in meta['s']]} "
              f"|d5081|=[{meta['abs_dCL_5081_min']:.0f},med={meta['abs_dCL_5081_med']:.0f}] "
              f"|d5065|=[{meta['abs_dCL_5065_min']:.0f},med={meta['abs_dCL_5065_med']:.0f}]")
    return info


def prep_volve_5065(out_dir: str):
    meta_fn = os.path.join(out_dir, "meta.json")
    if os.path.isfile(meta_fn) and os.path.isfile(os.path.join(out_dir, "D.bin")) and os.path.isfile(os.path.join(out_dir, "vp.bin")):
        print(f"[volve5065] Already prepared at {out_dir}")
        return json.load(open(meta_fn, encoding="utf-8"))
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    A = math.radians(14.0)
    X0, Y0 = 435050.02, 6478563.53
    il = lambda x, y: -(x - X0) * math.cos(A) + (y - Y0) * math.sin(A)
    cl = lambda x, y: (x - X0) * math.sin(A) + (y - Y0) * math.cos(A)
    DX = 10.0
    XMIN, XMAX, ZMAX = -3600.0, 2600.0, 3500.0
    NPML = 25
    NXI = int(round((XMAX - XMIN) / DX)) + 1
    NZI = int(round(ZMAX / DX)) + 1
    F = np.arange(4.0, 25.0 + 1e-9, 0.25)
    NT = 1001
    DT = 0.004

    H, ns, dt_us = open_segy(VOLVE_RAW_SGY)
    assert dt_us == 4000, f"Expected dt=4000 us, got {dt_us}"
    dl = hdr(H, 196)
    sl = hdr(H, 204)
    m_c = (dl == 5065) & (sl == 5079)
    idx_c = np.nonzero(m_c)[0]
    Hc = H[idx_c]
    fldr = hdr(Hc, 8)
    sx = hdr(Hc, 72)
    sy = hdr(Hc, 76)
    gx = hdr(Hc, 80)
    gy = hdr(Hc, 84)
    wd = hdr(Hc, 64)
    scal = hdr(Hc, 70, ">i2")
    sc = np.where(scal < 0, -1.0 / scal, np.where(scal > 0, scal, 1.0))
    sxs = il(sx * sc, sy * sc)
    gxs = il(gx * sc, gy * sc)
    scl = cl(sx * sc, sy * sc)
    gcl = cl(gx * sc, gy * sc)

    shot_ids = np.unique(fldr)
    first_idx = np.searchsorted(fldr, shot_ids)
    # Robust lookup in case fldr is unsorted
    s_pos = np.array([sxs[fldr == k][0] for k in shot_ids])
    inside = (s_pos >= XMIN) & (s_pos <= XMAX)
    sel = shot_ids[inside]
    # Keep exact multiple of 4 (248 shots is already 62*4!)
    n_keep = (sel.size // 4) * 4
    sel = sel[:n_keep]
    use = np.isin(fldr, sel) & (gxs >= XMIN) & (gxs <= XMAX)
    loc = np.nonzero(use)[0]
    print(f"[volve5065] Extracting dline=5065 (sline=5079): shots={sel.size}, traces={loc.size}, freqs={F.size}...")

    # DFT matching fld_prep.py verbatim (0-4 s, 1001 samples, dt=4 ms, df=0.25 Hz)
    E = np.exp(-1j * 2.0 * np.pi * np.outer(F, np.arange(NT) * DT)).astype(np.complex64)
    D = np.empty((loc.size, F.size), dtype=np.complex64)
    for c0 in range(0, loc.size, 4000):
        rr = idx_c[loc[c0:c0 + 4000]]
        tr = ibm2f(np.frombuffer(np.ascontiguousarray(H[rr, 240:240 + 4 * NT]).tobytes(), ">u4").reshape(len(rr), NT))
        D[c0:c0 + len(rr)] = tr @ E.T

    shot_of = np.searchsorted(sel, fldr[loc]) + 1
    src_x = np.array([sxs[fldr == k][0] for k in sel])
    src_ix = np.rint((src_x - XMIN) / DX).astype(np.int32) + NPML + 1
    rec_ix = np.rint((gxs[loc] - XMIN) / DX).astype(np.int32) + NPML + 1
    rec_iz = np.rint(wd[loc] / DX).astype(np.int32) + NPML + 1
    src_iz = np.full(sel.size, NPML + 2, dtype=np.int32)

    atomic_write_bin(os.path.join(out_dir, "D.bin"), D.view(np.float32))
    for nm, v in dict(shot_of=shot_of, rec_ix=rec_ix, rec_iz=rec_iz, src_ix=src_ix, src_iz=src_iz).items():
        atomic_write_bin(os.path.join(out_dir, nm + ".bin"), v.astype(np.int32))

    # 3D velocity slice interpolated to midpoint CL between sline 5079 and dline 5065
    mid_cl = 0.5 * (float(np.median(scl[loc])) + float(np.median(gcl[loc])))
    V, nsv, _ = open_segy(VOLVE_VEL_SGY)
    vil = hdr(V, 188)
    vxl = hdr(V, 192)
    vcx = hdr(V, 180) * 0.01
    vcy = hdr(V, 184) * 0.01
    secs = []
    cls_med = []
    for L in (5071, 5073):
        r = np.nonzero(vil == L)[0]
        r = r[np.argsort(vxl[r])]
        v = ibm2f(np.frombuffer(np.ascontiguousarray(V[r, 240:240 + 4 * nsv]).tobytes(), ">u4").reshape(len(r), nsv))
        s_line = il(vcx[r], vcy[r])
        ord_s = np.argsort(s_line)
        secs.append((s_line[ord_s], v[ord_s]))
        cls_med.append(float(np.median(cl(vcx[r], vcy[r]))))
    # Linear crossline interpolation weight toward mid_cl
    wt = (mid_cl - cls_med[0]) / (cls_med[1] - cls_med[0])
    wt = float(np.clip(wt, 0.0, 1.0))
    s0, v0 = secs[0]
    s1, v1 = secs[1]
    v1_on_s0 = np.column_stack([np.interp(s0, s1, v1[:, k]) for k in range(nsv)])
    vel = (1.0 - wt) * v0 + wt * v1_on_s0
    xg = XMIN + (np.arange(NXI + 2 * NPML) - NPML) * DX
    zg = (np.arange(NZI + 2 * NPML) - NPML) * DX
    zv = np.arange(nsv) * 10.0
    vx = np.array([np.interp(xg, s0, vel[:, k]) for k in range(nsv)])
    vgrid = np.array([np.interp(np.clip(zg, 0.0, zv[-1]), zv, vx[:, j]) for j in range(xg.size)]).T
    atomic_write_bin(os.path.join(out_dir, "vp.bin"), vgrid.astype(np.float32))

    # Also compute exact 3D-to-2D out-of-plane moveout diagnostics
    dy_med = abs(float(np.median(gcl[loc])) - float(np.median(scl[loc])))
    meta = dict(
        dataset="volve_seq079_dline5065_4_25hz",
        acquisition_geometry="stationary_obc_parallel_swath_cable",
        sline=5079, dline=5065,
        dx=DX, xmin=XMIN, xmax=XMAX, zmax=ZMAX, npml=NPML,
        nxi=NXI, nzi=NZI, nx=NXI + 2 * NPML, nz=NZI + 2 * NPML,
        f=F.tolist(), nt=NT, dt=DT, t_wrap_s=float(1.0 / (F[1] - F[0])),
        ppw_water_fmax=float(vgrid[NPML, NPML + NXI // 2] / (F[-1] * DX)),
        nshot=int(sel.size), ntrace=int(loc.size), fldr=sel.tolist(),
        src_x_range_m=[float(src_x.min()), float(src_x.max())],
        rec_x_range_m=[float(gxs[loc].min()), float(gxs[loc].max())],
        src_cross_m=[float(np.median(scl[loc])), float(scl[loc].min()), float(scl[loc].max())],
        rec_cross_m=[float(np.median(gcl[loc])), float(gcl[loc].min()), float(gcl[loc].max())],
        midpoint_cross_m=mid_cl,
        lateral_rec_shift_vs_5081_m=float(abs(np.median(gcl[loc]) - 147.5)),
        lateral_mid_shift_vs_5081_m=float(abs(mid_cl - 118.7)),
        swath_crossline_offset_dy_m=dy_med,
        moveout_3d_2d_m_at_1200_2800=[
            float(math.hypot(1200.0, 0.5 * dy_med) - 1200.0),
            float(math.hypot(2800.0, 0.5 * dy_med) - 2800.0),
        ],
        vel_inlines=[5071, 5073], vel_inline_cl_m=cls_med, vel_interp_wt=wt,
        water_depth_m=[int(wd[loc].min()), int(wd[loc].max())],
        z_rec_nom_m=90.0,
        vp_top=float(vgrid[NPML, NPML + NXI // 2]),
        vp_range=[float(vgrid.min()), float(vgrid.max())],
        q0_nominal=120.0,
        elapsed_s=float(time.time() - t0),
    )
    with open(meta_fn, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[volve5065] Done in {meta['elapsed_s']:.1f}s | dy={dy_med:.1f}m | mid_cl={mid_cl:.1f}m | PPW={meta['ppw_water_fmax']:.2f}")
    return meta


def prep_viking_wells(out_dir: str, dz: float = 8.0):
    os.makedirs(out_dir, exist_ok=True)
    info = {}

    def bin_log(z_raw, imp_raw, x_well, tag, z_lo=None, z_hi=None, note=""):
        m = np.isfinite(z_raw) & np.isfinite(imp_raw) & (imp_raw > 0)
        if z_lo is not None:
            m &= (z_raw >= z_lo)
        if z_hi is not None:
            m &= (z_raw <= z_hi)
        zr, ir = z_raw[m], imp_raw[m]
        zg = np.arange(math.ceil(zr.min() / dz) * dz, math.floor(zr.max() / dz) * dz + 1e-6, dz)
        zi = np.array([ir[(zr >= a - 0.5 * dz) & (zr < a + 0.5 * dz)].mean()
                       if np.any((zr >= a - 0.5 * dz) & (zr < a + 0.5 * dz)) else np.nan for a in zg])
        good = np.isfinite(zi)
        zg, zi = zg[good], zi[good]
        r = np.zeros_like(zi)
        r[1:] = (zi[1:] - zi[:-1]) / (zi[1:] + zi[:-1])
        mat = np.c_[zg, np.full_like(zg, x_well), np.zeros_like(zg), r].astype(np.float32)
        atomic_write_bin(os.path.join(out_dir, f"well_{tag}.bin"), mat)
        meta = dict(name=tag, n=int(zg.size), dz_m=dz, x_m=float(x_well),
                    z=[float(zg.min()), float(zg.max())], note=note)
        with open(os.path.join(out_dir, f"well_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        info[tag] = meta
        print(f"  [Viking Well {tag}] n={meta['n']} z={meta['z']} x={x_well:.1f}m")

    # Well 4 (CDP 808, x = 11706 m): cols DEPT, GR, PR, RHOB, CALI, VELS, VELC
    l4 = open(os.path.join(VIKING_WDIR, "well4.log"), encoding="latin-1").read().splitlines()
    s4 = [i for i, l in enumerate(l4) if "____" in l][-1]
    a4 = np.array([[float(x) for x in l.split()] for l in l4[s4 + 1:] if len(l.split()) == 7])
    ok4 = (a4[:, 6] > 1.2) & (a4[:, 6] < 7.0) & (a4[:, 3] > 1000.0) & (a4[:, 3] < 3500.0)
    z4, imp4 = a4[ok4, 0], (a4[ok4, 6] * 1000.0) * a4[ok4, 3]
    bin_log(z4, imp4, 11706.0, "VG4_full", note="Well 4 (CDP 808) continuous VELC*RHOB 1012-3114 m")
    bin_log(z4, imp4, 11706.0, "VG4_res", z_lo=2200.0, z_hi=3115.0, note="Well 4 (CDP 808) target window 2200-3114 m")

    # Well 5 (CDP 1572, x = 21256 m): cols DEPT, GR, PR, RHOB, CALI, VELC, VELS
    l5 = open(os.path.join(VIKING_WDIR, "well5.log"), encoding="latin-1").read().splitlines()
    s5 = [i for i, l in enumerate(l5) if "____" in l][-1]
    a5 = np.array([[float(x) for x in l.split()] for l in l5[s5 + 1:] if len(l.split()) == 7])
    ok5_ai = (a5[:, 5] > 1.2) & (a5[:, 5] < 7.0) & (a5[:, 3] > 1000.0) & (a5[:, 3] < 3500.0)
    bin_log(a5[ok5_ai, 0], (a5[ok5_ai, 5] * 1000.0) * a5[ok5_ai, 3], 21256.0, "VG5_deepAI",
            note="Well 5 (CDP 1572) full VELC*RHOB 3184-3762 m (RHOB+VELC joint valid zone)")
    ok5_vp = (a5[:, 5] > 1.2) & (a5[:, 5] < 7.0) & (a5[:, 0] <= 2675.0)
    bin_log(a5[ok5_vp, 0], (a5[ok5_vp, 5] * 1000.0) * 2200.0, 21256.0, "VG5_upperVP",
            note="Well 5 (CDP 1572) upper VELC-only (const rho=2200) 1000-2675 m")

    # Well 5 blocked log (50 layers, 0-3719 m) evaluated on 8 m piecewise-constant grid (for reference)
    lb = open(os.path.join(VIKING_WDIR, "well5.blk"), encoding="latin-1").read().splitlines()
    sb = [i for i, l in enumerate(lb) if "____" in l][-1]
    ab = np.array([[float(x) for x in l.split()] for l in lb[sb + 1:] if len(l.split()) == 4])
    zg = np.arange(1000.0, 3712.0 + 1e-6, dz)
    idx_lay = np.clip(np.searchsorted(ab[:, 0], zg, side="right") - 1, 0, len(ab) - 1)
    imp_b = ab[idx_lay, 1] * ab[idx_lay, 3]
    rb = np.zeros_like(imp_b)
    rb[1:] = (imp_b[1:] - imp_b[:-1]) / (imp_b[1:] + imp_b[:-1])
    mat_b = np.c_[zg, np.full_like(zg, 21256.0), np.zeros_like(zg), rb].astype(np.float32)
    atomic_write_bin(os.path.join(out_dir, "well_VG5_blk.bin"), mat_b)
    info["VG5_blk"] = dict(name="VG5_blk", n=int(zg.size), dz_m=dz, x_m=21256.0,
                           z=[float(zg.min()), float(zg.max())], note="Well 5 50-layer blocked log (reference only)")
    with open(os.path.join(out_dir, "well_VG5_blk.json"), "w", encoding="utf-8") as f:
        json.dump(info["VG5_blk"], f, indent=2)
    return info


def prep_viking_window(tag: str, xmin: float, xmax: float, zmax: float,
                       sx_lo: float, sx_hi: float, well_name: str, well_x: float, well_cmp: int,
                       out_dir: str):
    meta_fn = os.path.join(out_dir, "meta.json")
    if os.path.isfile(meta_fn) and os.path.isfile(os.path.join(out_dir, "D.bin")) and os.path.isfile(os.path.join(out_dir, "vp.bin")):
        print(f"[{tag}] Already prepared at {out_dir}")
        return json.load(open(meta_fn, encoding="utf-8"))
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    DX = 8.0
    NPML = 24
    NXI = int(round((xmax - xmin) / DX)) + 1
    NZI = int(round(zmax / DX)) + 1
    F = np.arange(8.0, 35.0 + 1e-9, 0.25)  # 109 freqs, PPW_water = 1485.6/(35*8) = 5.306
    NT = 1001
    DT = 0.004  # T = 4.0 s = 1/df
    V_WATER = 1485.6
    Z_WATER = 350.0

    H, ns_tr, dt_us = open_segy(VIKING_SGY)
    assert dt_us == 4000 and ns_tr == 1500
    fldr = hdr(H, 8)
    sx = hdr(H, 72).astype(np.float64)
    gx = hdr(H, 80).astype(np.float64)
    off = hdr(H, 36).astype(np.float64)
    cdp = hdr(H, 20)

    shot_ids, first_i = np.unique(fldr, return_index=True)
    s_pos = sx[first_i]
    inside = (s_pos >= sx_lo) & (s_pos <= sx_hi)
    sel = shot_ids[inside]
    n_keep = (sel.size // 4) * 4
    sel = sel[:n_keep]
    use = np.isin(fldr, sel) & (gx >= xmin) & (gx <= xmax)
    idx = np.nonzero(use)[0]
    print(f"[{tag}] shots={sel.size}, traces={idx.size}, box=[{xmin:.0f}..{xmax:.0f}]x[0..{zmax:.0f}]m, "
          f"grid={NZI+2*NPML}x{NXI+2*NPML}, freqs={F.size} (8-35 Hz)...")

    # Precompute bottom taper [3.65, 4.00] s to suppress truncation ringing
    t_vec = np.arange(NT, dtype=np.float64) * DT
    bot_tap = np.ones(NT, dtype=np.float32)
    mb = t_vec >= 3.65
    bot_tap[mb] = (0.5 * (1.0 + np.cos(np.pi * (t_vec[mb] - 3.65) / (4.00 - 3.65)))).astype(np.float32)

    E = np.exp(-1j * 2.0 * np.pi * np.outer(F, t_vec)).astype(np.complex64)
    D = np.empty((idx.size, F.size), dtype=np.complex64)
    muted_energy_fracs = []
    for c0 in range(0, idx.size, 4000):
        rr = idx[c0:c0 + 4000]
        tr = ibm2f(np.frombuffer(np.ascontiguousarray(H[rr, 240:240 + 4 * NT]).tobytes(), ">u4").reshape(len(rr), NT))
        e_before = float(np.sum(tr.astype(np.float64) ** 2))
        # Surgical raised-cosine top mute removing direct water wave & pre-WB far-offset refractions:
        #   0 for t <= t_wb - 0.12 s, smooth cosine ramp [t_wb - 0.12, t_wb - 0.04], 1 for t >= t_wb - 0.04 s.
        t_wb = np.hypot(off[rr], 2.0 * Z_WATER) / V_WATER
        t0_m = (t_wb - 0.12)[:, None]
        t1_m = (t_wb - 0.04)[:, None]
        u = np.clip((t_vec[None, :] - t0_m) / (t1_m - t0_m), 0.0, 1.0)
        top_tap = (0.5 - 0.5 * np.cos(np.pi * u)).astype(np.float32)
        tr_m = tr * top_tap * bot_tap[None, :]
        e_after = float(np.sum(tr_m.astype(np.float64) ** 2))
        muted_energy_fracs.append(1.0 - e_after / max(e_before, 1e-30))
        D[c0:c0 + len(rr)] = tr_m @ E.T

    shot_of = np.searchsorted(sel, fldr[idx]) + 1
    sel_first = np.searchsorted(shot_ids, sel)
    src_x = sx[first_i[sel_first]]
    src_ix = np.rint((src_x - xmin) / DX).astype(np.int32) + NPML + 1
    rec_ix = np.rint((gx[idx] - xmin) / DX).astype(np.int32) + NPML + 1
    # Towed marine streamer: gelev = -10 m, source ~6 m -> both placed at first interior node below z=0 (z=8 m)
    src_iz = np.full(sel.size, NPML + 2, dtype=np.int32)
    rec_iz = np.full(idx.size, NPML + 2, dtype=np.int32)

    atomic_write_bin(os.path.join(out_dir, "D.bin"), D.view(np.float32))
    for nm, v in dict(shot_of=shot_of, rec_ix=rec_ix, rec_iz=rec_iz, src_ix=src_ix, src_iz=src_iz).items():
        atomic_write_bin(os.path.join(out_dir, nm + ".bin"), v.astype(np.int32))

    # Interpolate Wang (2026, CC BY 4.0) 12.5 m FWI starting velocity onto 8.0 m grid; keep water exact (1485.6 m/s)
    vp12 = np.load(VIKING_VP)  # shape (320, 2285) = (z, x), 12.5 m
    zv12 = np.arange(vp12.shape[0], dtype=np.float64) * 12.5
    xv12 = np.arange(vp12.shape[1], dtype=np.float64) * 12.5
    interp = RegularGridInterpolator((zv12, xv12), vp12, method="linear", bounds_error=False, fill_value=None)
    zg = (np.arange(NZI + 2 * NPML, dtype=np.float64) - NPML) * DX
    xg = xmin + (np.arange(NXI + 2 * NPML, dtype=np.float64) - NPML) * DX
    Z, X = np.meshgrid(np.clip(zg, 0.0, zv12[-1]), np.clip(xg, 0.0, xv12[-1]), indexing="ij")
    vgrid = interp(np.stack([Z, X], axis=-1))
    vgrid[Z < Z_WATER - 1e-6] = V_WATER
    atomic_write_bin(os.path.join(out_dir, "vp.bin"), vgrid.astype(np.float32))

    meta = dict(
        dataset=tag,
        acquisition_geometry="moving_end_on_towed_marine_streamer",
        well_name=well_name, well_x_m=float(well_x), well_cmp=int(well_cmp),
        dx=DX, xmin=float(xmin), xmax=float(xmax), zmax=float(zmax), npml=NPML,
        nxi=NXI, nzi=NZI, nx=NXI + 2 * NPML, nz=NZI + 2 * NPML,
        f=F.tolist(), nt=NT, dt=DT, t_wrap_s=float(1.0 / (F[1] - F[0])),
        ppw_water_fmax=float(V_WATER / (F[-1] * DX)),
        water_alias_angle_deg_at_fmax=float(math.degrees(math.asin(min(1.0, V_WATER / (2.0 * 25.0 * F[-1]))))),
        alias_free_fmax_at_32deg_hz=float(V_WATER / (2.0 * 25.0 * math.sin(math.radians(32.0)))),
        nshot=int(sel.size), ntrace=int(idx.size), fldr=sel.tolist(),
        fldr_range=[int(sel.min()), int(sel.max())],
        cdp_range=[int(cdp[idx].min()), int(cdp[idx].max())],
        src_x_range_m=[float(src_x.min()), float(src_x.max())],
        rec_x_range_m=[float(gx[idx].min()), float(gx[idx].max())],
        offset_range_m=[float(off[idx].min()), float(off[idx].max())],
        mute_policy="raised_cosine_top_mute [t_wb-0.12s, t_wb-0.04s] + bottom_taper [3.65s, 4.00s]",
        muted_energy_frac_mean=float(np.mean(muted_energy_fracs)),
        water_depth_m=[350, 350], z_rec_nom_m=8.0,
        vp_top=float(V_WATER), vp_range=[float(vgrid.min()), float(vgrid.max())],
        q0_nominal=100.0,
        attribution="Keys & Foster (1998, SEG Open File Publ. 4, doi:10.1190/1.9781560802082.ch1, Public Domain); starting Vp: Wang (2026, CC BY 4.0)",
        elapsed_s=float(time.time() - t0),
    )
    with open(meta_fn, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[{tag}] Done in {meta['elapsed_s']:.1f}s | muted_E={meta['muted_energy_frac_mean']*100:.1f}% | PPW={meta['ppw_water_fmax']:.3f}")
    return meta


def main():
    t_all = time.time()
    print("=== P3 Field Data Preparation & SHA-256 Verification ===")
    sha_report = {}
    for rel, want in EXPECTED_VIKING_SHA.items():
        p = os.path.join(VIKING_DIR, rel.replace("/", os.sep))
        got = sha256_file(p)
        ok = (got == want)
        sha_report[rel] = dict(path=p, bytes=os.path.getsize(p), sha256=got, expected=want, ok=ok)
        print(f"  SHA256 {rel:40s}: {'EXACT' if ok else 'MISMATCH'}")
        if not ok:
            sys.exit(f"SHA-256 mismatch on {rel}: {got} != {want}")

    w_vol = prep_volve_f11a_well(os.path.join(OUT_BASE, "volve_wells"))
    m5065 = prep_volve_5065(os.path.join(OUT_BASE, "volve5065"))
    w_vg = prep_viking_wells(os.path.join(OUT_BASE, "viking_wells"), dz=8.0)
    mw4 = prep_viking_window(
        "viking_w4", xmin=8700.0, xmax=14700.0, zmax=3400.0,
        sx_lo=10500.0, sx_hi=14680.0, well_name="Well_4", well_x=11706.0, well_cmp=808,
        out_dir=os.path.join(OUT_BASE, "viking_w4"),
    )
    mw5 = prep_viking_window(
        "viking_w5", xmin=18250.0, xmax=24250.0, zmax=3880.0,
        sx_lo=20050.0, sx_hi=24230.0, well_name="Well_5", well_x=21256.0, well_cmp=1572,
        out_dir=os.path.join(OUT_BASE, "viking_w5"),
    )

    # Strict disjointness assertion between Window A (Well 4) and Window B (Well 5)
    shared_shots = set(mw4["fldr"]).intersection(set(mw5["fldr"]))
    domain_gap_m = mw5["xmin"] - mw4["xmax"]
    assert domain_gap_m > 0.0 and len(shared_shots) == 0, (
        f"Overlap detected: gap={domain_gap_m}, shared_shots={len(shared_shots)}"
    )
    print(f"Disjointness verified: domain_gap_m={domain_gap_m:.1f} m, shared_shots=0, "
          f"well_sep={mw5['well_x_m']-mw4['well_x_m']:.1f} m")

    res_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(res_dir, exist_ok=True)
    summary = dict(
        viking_sha256_verified=sha_report,
        all_sha256_exact=all(v["ok"] for v in sha_report.values()),
        viking_disjointness=dict(
            w4_box_x_m=[mw4["xmin"], mw4["xmax"]],
            w5_box_x_m=[mw5["xmin"], mw5["xmax"]],
            domain_gap_m=float(domain_gap_m),
            well_separation_m=float(mw5["well_x_m"] - mw4["well_x_m"]),
            w4_fldr_range=mw4["fldr_range"],
            w5_fldr_range=mw5["fldr_range"],
            shared_shots=0,
            w4_cdp_range=mw4["cdp_range"],
            w5_cdp_range=mw5["cdp_range"],
        ),
        volve5065_summary={k: v for k, v in m5065.items() if k not in ("f", "fldr")},
        viking_w4_summary={k: v for k, v in mw4.items() if k not in ("f", "fldr")},
        viking_w5_summary={k: v for k, v in mw5.items() if k not in ("f", "fldr")},
        volve_f11a_wells=w_vol,
        viking_wells=w_vg,
        elapsed_s=float(time.time() - t_all),
    )
    out_fn = os.path.join(res_dir, "p3_data_prep_manifest.json")
    with open(out_fn, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_fn} (total {summary['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
