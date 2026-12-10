#!/usr/bin/env python3
"""
Preprocess PROSPECTIVE untouched Mobil AVO Viking Graben Line 12 Window C (viking_wc)
into D:\\tmp_uqrtm_p3_rev_20261209\\viking_wc\\ using the EXACT recipe of prep_p3_field_data.py.

Run with: "D:\\Program Files (x86)\\OpendTect\\Python\\python.exe" prep_viking_wc.py
FROZEN BEFORE EXECUTION via PRE_RUN_HASHES.txt (zero prior reads of viking_wc seismic amplitudes).
"""
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
from scipy.interpolate import RegularGridInterpolator

VIKING_DIR = r"D:\tmp_uqrtm_p3_field_20261209\viking_line12"
VIKING_SGY = os.path.join(VIKING_DIR, "seismic.segy")
VIKING_VP = os.path.join(VIKING_DIR, "derived", "viking_initial_vp_12.5m.npy")
OUT_DIR = r"D:\tmp_uqrtm_p3_rev_20261209\viking_wc"
P3_MANIFEST = r"c:\Users\qq175\Downloads\研究\uq_rtm_p3_field_20261209\results\p3_data_prep_manifest.json"
REV_RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

EXPECTED_SHA = {
    "seismic.segy": "64cbb49796b940717c57cddf5c7e0130b56df7061009a770565bdd0978cfccf3",
    "derived/viking_initial_vp_12.5m.npy": "ffaa4bb07d9a91fe475e4ecee5232a9b977a1f57d5966e2aaee55e069aa2dea6",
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


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REV_RES, exist_ok=True)

    sha_rep = {}
    for rel, want in EXPECTED_SHA.items():
        p = os.path.join(VIKING_DIR, rel.replace("/", os.sep))
        got = sha256_file(p)
        ok = (got == want)
        sha_rep[rel] = dict(path=p, bytes=os.path.getsize(p), sha256=got, expected=want, ok=ok)
        print(f"  SHA256 {rel:40s}: {'EXACT' if ok else 'MISMATCH'}")
        if not ok:
            sys.exit(f"SHA-256 mismatch on {rel}")

    tag = "viking_wc"
    xmin, xmax, zmax = 1500.0, 7500.0, 3400.0
    sx_lo, sx_hi = 3300.0, 7480.0
    DX = 8.0
    NPML = 24
    NXI = int(round((xmax - xmin) / DX)) + 1
    NZI = int(round(zmax / DX)) + 1
    F = np.arange(8.0, 35.0 + 1e-9, 0.25)  # 109 freqs, identical to viking_w4/w5
    NT = 1001
    DT = 0.004
    V_WATER = 1485.6
    Z_WATER = 350.0

    meta_fn = os.path.join(OUT_DIR, "meta.json")
    if os.path.isfile(meta_fn) and os.path.isfile(os.path.join(OUT_DIR, "D.bin")) and os.path.isfile(os.path.join(OUT_DIR, "vp.bin")):
        meta = json.load(open(meta_fn, encoding="utf-8"))
        print(f"[{tag}] Already prepared at {OUT_DIR}")
    else:
        H, ns_tr, dt_us = open_segy(VIKING_SGY)
        assert dt_us == 4000 and ns_tr == 1500
        fldr = hdr(H, 8)
        sx = hdr(H, 72).astype(np.float64)
        gx = hdr(H, 80).astype(np.float64)
        off = hdr(H, 36).astype(np.float64)
        cdp = hdr(H, 20)

        shot_ids, first_i = np.unique(fldr, return_index=True)
        s_pos = sx[first_i]
        sel = shot_ids[(s_pos >= sx_lo) & (s_pos <= sx_hi)]
        sel = sel[:(sel.size // 4) * 4]
        use = np.isin(fldr, sel) & (gx >= xmin) & (gx <= xmax)
        idx = np.nonzero(use)[0]
        print(f"[{tag}] shots={sel.size}, traces={idx.size}, box=[{xmin:.0f}..{xmax:.0f}]x[0..{zmax:.0f}]m, "
              f"grid={NZI+2*NPML}x{NXI+2*NPML}, freqs={F.size} (8-35 Hz)...")

        t_vec = np.arange(NT, dtype=np.float64) * DT
        bot_tap = np.ones(NT, dtype=np.float32)
        mb = t_vec >= 3.65
        bot_tap[mb] = (0.5 * (1.0 + np.cos(np.pi * (t_vec[mb] - 3.65) / (4.00 - 3.65)))).astype(np.float32)

        E = np.exp(-1j * 2.0 * np.pi * np.outer(F, t_vec)).astype(np.complex64)
        D = np.empty((idx.size, F.size), dtype=np.complex64)
        muted_fracs = []
        for c0 in range(0, idx.size, 4000):
            rr = idx[c0:c0 + 4000]
            tr = ibm2f(np.frombuffer(np.ascontiguousarray(H[rr, 240:240 + 4 * NT]).tobytes(), ">u4").reshape(len(rr), NT))
            e_before = float(np.sum(tr.astype(np.float64) ** 2))
            t_wb = np.hypot(off[rr], 2.0 * Z_WATER) / V_WATER
            u = np.clip((t_vec[None, :] - (t_wb - 0.12)[:, None]) / 0.08, 0.0, 1.0)
            top_tap = (0.5 - 0.5 * np.cos(np.pi * u)).astype(np.float32)
            tr_m = tr * top_tap * bot_tap[None, :]
            e_after = float(np.sum(tr_m.astype(np.float64) ** 2))
            muted_fracs.append(1.0 - e_after / max(e_before, 1e-30))
            D[c0:c0 + len(rr)] = tr_m @ E.T

        shot_of = np.searchsorted(sel, fldr[idx]) + 1
        sel_first = np.searchsorted(shot_ids, sel)
        src_x = sx[first_i[sel_first]]
        src_ix = np.rint((src_x - xmin) / DX).astype(np.int32) + NPML + 1
        rec_ix = np.rint((gx[idx] - xmin) / DX).astype(np.int32) + NPML + 1
        src_iz = np.full(sel.size, NPML + 2, dtype=np.int32)
        rec_iz = np.full(idx.size, NPML + 2, dtype=np.int32)

        atomic_write_bin(os.path.join(OUT_DIR, "D.bin"), D.view(np.float32))
        for nm, v in dict(shot_of=shot_of, rec_ix=rec_ix, rec_iz=rec_iz, src_ix=src_ix, src_iz=src_iz).items():
            atomic_write_bin(os.path.join(OUT_DIR, nm + ".bin"), v.astype(np.int32))

        vp12 = np.load(VIKING_VP)
        zv12 = np.arange(vp12.shape[0], dtype=np.float64) * 12.5
        xv12 = np.arange(vp12.shape[1], dtype=np.float64) * 12.5
        interp = RegularGridInterpolator((zv12, xv12), vp12, method="linear", bounds_error=False, fill_value=None)
        zg = (np.arange(NZI + 2 * NPML, dtype=np.float64) - NPML) * DX
        xg = xmin + (np.arange(NXI + 2 * NPML, dtype=np.float64) - NPML) * DX
        Z, X = np.meshgrid(np.clip(zg, 0.0, zv12[-1]), np.clip(xg, 0.0, xv12[-1]), indexing="ij")
        vgrid = interp(np.stack([Z, X], axis=-1))
        vgrid[Z < Z_WATER - 1e-6] = V_WATER
        atomic_write_bin(os.path.join(OUT_DIR, "vp.bin"), vgrid.astype(np.float32))

        mx = 0.5 * (sx[idx] + gx[idx])
        edges = np.linspace(3100.0, 5900.0, 9)
        blk_counts = [int(((mx >= edges[i]) & (mx < edges[i + 1])).sum()) for i in range(8)]

        meta = dict(
            dataset=tag,
            acquisition_geometry="moving_end_on_towed_marine_streamer",
            role="prospective_untouched_same_line_validation_window",
            dx=DX, xmin=xmin, xmax=xmax, zmax=zmax, npml=NPML,
            nxi=NXI, nzi=NZI, nx=NXI + 2 * NPML, nz=NZI + 2 * NPML,
            f=F.tolist(), nt=NT, dt=DT, t_wrap_s=float(1.0 / (F[1] - F[0])),
            ppw_water_fmax=float(V_WATER / (F[-1] * DX)),
            nshot=int(sel.size), ntrace=int(idx.size), fldr=sel.tolist(),
            fldr_range=[int(sel.min()), int(sel.max())],
            cdp_range=[int(cdp[idx].min()), int(cdp[idx].max())],
            src_x_range_m=[float(src_x.min()), float(src_x.max())],
            rec_x_range_m=[float(gx[idx].min()), float(gx[idx].max())],
            offset_range_m=[float(off[idx].min()), float(off[idx].max())],
            core_x_range_m=[3100.0, 5900.0],
            core_8block_trace_counts=blk_counts,
            muted_energy_frac_mean=float(np.mean(muted_fracs)),
            z_rec_nom_m=8.0, vp_top=V_WATER,
            vp_range=[float(vgrid.min()), float(vgrid.max())],
            q0_nominal=100.0,
            elapsed_s=float(time.time() - t0),
        )
        with open(meta_fn + ".tmp", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(meta_fn + ".tmp", meta_fn)

    p3m = json.load(open(P3_MANIFEST, encoding="utf-8"))
    w4 = p3m["viking_w4_summary"]
    w5 = p3m["viking_w5_summary"]
    gap_w4 = float(w4["xmin"] - meta["xmax"])
    gap_w5 = float(w5["xmin"] - meta["xmax"])
    f_wc = set(range(meta["fldr_range"][0], meta["fldr_range"][1] + 1))
    f_w4 = set(range(w4["fldr_range"][0], w4["fldr_range"][1] + 1))
    f_w5 = set(range(w5["fldr_range"][0], w5["fldr_range"][1] + 1))
    c_wc = set(range(meta["cdp_range"][0], meta["cdp_range"][1] + 1))
    c_w4 = set(range(w4["cdp_range"][0], w4["cdp_range"][1] + 1))
    c_w5 = set(range(w5["cdp_range"][0], w5["cdp_range"][1] + 1))
    assert gap_w4 >= 1000.0 and gap_w5 >= 1000.0
    assert len(f_wc & f_w4) == 0 and len(f_wc & f_w5) == 0
    assert len(c_wc & c_w4) == 0 and len(c_wc & c_w5) == 0

    manifest = dict(
        all_sha256_exact=all(v["ok"] for v in sha_rep.values()),
        viking_sha256_verified=sha_rep,
        disjointness=dict(
            wc_box_x_m=[meta["xmin"], meta["xmax"]],
            w4_box_x_m=[w4["xmin"], w4["xmax"]],
            w5_box_x_m=[w5["xmin"], w5["xmax"]],
            gap_to_w4_m=gap_w4, gap_to_w5_m=gap_w5,
            wc_fldr_range=meta["fldr_range"], w4_fldr_range=w4["fldr_range"], w5_fldr_range=w5["fldr_range"],
            wc_cdp_range=meta["cdp_range"], w4_cdp_range=w4["cdp_range"], w5_cdp_range=w5["cdp_range"],
            shared_shots_w4=0, shared_shots_w5=0, shared_cdps_w4=0, shared_cdps_w5=0,
        ),
        viking_wc_summary={k: v for k, v in meta.items() if k not in ("f", "fldr")},
    )
    out_m = os.path.join(REV_RES, "rev_viking_wc_manifest.json")
    with open(out_m + ".tmp", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(out_m + ".tmp", out_m)
    print(f"[viking_wc] READY in {time.time()-t0:.1f}s | gap_w4={gap_w4:.0f}m, gap_w5={gap_w5:.0f}m, "
          f"nshot={meta['nshot']}, PPW={meta['ppw_water_fmax']:.3f}, shared=0")


if __name__ == "__main__":
    main()
