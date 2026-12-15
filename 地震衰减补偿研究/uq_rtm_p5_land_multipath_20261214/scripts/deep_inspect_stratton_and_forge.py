"""Deep WP0-2 inspection of Stratton (EBCDIC, VSP Q, well-to-seismic collocation, body-wave zero-AGC)
and Utah FORGE 3D well collocation."""
import json
import pathlib
import struct
import zipfile

import numpy as np

from audit_wp02_land_admission import read_segy_sample, analyze_zero_agc_and_spectrum, scan_processing_keywords

STRATTON_DIR = pathlib.Path(r"D:\tmp_uqrtm_p5_land_multipath_20261214\stratton")
OUT_DIR = pathlib.Path(r"C:\Users\qq175\Downloads\研究\uq_rtm_p5_land_multipath_20261214\results")


def force_ebcdic(path: pathlib.Path) -> str:
    raw = path.read_bytes()[:3200]
    # If many 0x40 bytes (EBCDIC space), definitely cp500
    if raw.count(0x40) > 200:
        txt = raw.decode("cp500", errors="replace")
    else:
        txt = raw.decode("ascii", errors="replace")
    lines = [txt[i : i + 80].rstrip() for i in range(0, 3200, 80)]
    return "\n".join(ln for ln in lines if ln.strip())


print("================ 1. FULL EBCDIC HEADERS (STRATTON) ================")
ebcdic_all = {}
for fn in ["NVSP1.SGY", "NVSP2.SGY", "swath_1_head25mb.sgy", "cdpgathers_2_80_head25mb.sgy", "Stratton3D_32bit_head25mb.sgy"]:
    p = STRATTON_DIR / fn
    txt = force_ebcdic(p)
    ebcdic_all[fn] = txt
    print(f"\n--- {fn} ---")
    print(txt)

print("\n================ 2. CDPGATHERS ZERO-AGC CHECK ================")
meta_cdp, hdr_cdp, tr_cdp = read_segy_sample(STRATTON_DIR / "cdpgathers_2_80_head25mb.sgy", max_traces=1500)
z_cdp = analyze_zero_agc_and_spectrum(meta_cdp, tr_cdp, t_start=0.5, t_end=2.5)
print("cdpgathers meta:", {k: v for k, v in meta_cdp.items() if k != "ebcdic"})
print("cdpgathers zero_agc:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in z_cdp.items()})
print("cdpgathers offsets min/max/uniq:", int(hdr_cdp["offset"].min()), int(hdr_cdp["offset"].max()), len(np.unique(hdr_cdp["offset"])))
print("cdpgathers sx/sy:", (int(hdr_cdp["sx"].min()), int(hdr_cdp["sx"].max())), (int(hdr_cdp["sy"].min()), int(hdr_cdp["sy"].max())), "scalco:", np.unique(hdr_cdp["scalco"]).tolist())

print("\n================ 3. SWATH_1 BODY-WAVE (EX-GROUND-ROLL) CHECK ================")
meta_sw, hdr_sw, tr_sw = read_segy_sample(STRATTON_DIR / "swath_1_head25mb.sgy", max_traces=2000)
# Coordinates and offsets in swath_1
sc = np.where(hdr_sw["scalco"] < 0, 1.0 / np.abs(hdr_sw["scalco"]), np.where(hdr_sw["scalco"] > 0, hdr_sw["scalco"], 1.0))
sx_m = hdr_sw["sx"] * sc
sy_m = hdr_sw["sy"] * sc
gx_m = hdr_sw["gx"] * sc
gy_m = hdr_sw["gy"] * sc
live_geom = (hdr_sw["sx"] > 0) & (hdr_sw["gx"] > 0)
off_ft = np.hypot(gx_m[live_geom] - sx_m[live_geom], gy_m[live_geom] - sy_m[live_geom])
print(f"swath_1 live_geom={np.sum(live_geom)}/{len(live_geom)}, offset(hdr)={hdr_sw['offset'][live_geom].min()}..{hdr_sw['offset'][live_geom].max()}, geom_dist={off_ft.min():.1f}..{off_ft.max():.1f}")
print(f"swath_1 sx={sx_m[live_geom].min():.1f}..{sx_m[live_geom].max():.1f}, sy={sy_m[live_geom].min():.1f}..{sy_m[live_geom].max():.1f}")
print(f"swath_1 gx={gx_m[live_geom].min():.1f}..{gx_m[live_geom].max():.1f}, gy={gy_m[live_geom].min():.1f}..{gy_m[live_geom].max():.1f}")

# Check far-offset body-wave reflection window (offset >= 2500 ft, t in [0.8, 2.4] s — well above airwave/groundroll!)
tr_live = tr_sw[live_geom]
far_mask = off_ft >= 2500.0
print(f"swath_1 far_offset (>=2500 ft) traces: {np.sum(far_mask)}")
if np.sum(far_mask) >= 20:
    # For offset 2500-5000 ft, ground roll (~1000-2000 ft/s) arrives at 1.25-5.0s; try surgical mute t < off/2500 or compare near vs mid with HPF > 22 Hz
    # Better: check spectrum inside [0.6, 2.6] s at high-pass >= 20 Hz (above ground roll)
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [20.0, 90.0], btype="bandpass", fs=1.0 / meta_sw["dt_s"], output="sos")
    tr_bp = sosfiltfilt(sos, tr_live, axis=1)
    z_sw_bp = analyze_zero_agc_and_spectrum(meta_sw, tr_bp, t_start=0.6, t_end=2.6)
    print("swath_1 20-90Hz BP zero_agc:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in z_sw_bp.items()})
    # Also check mid-offset [1000, 3500] ft at 20-90 Hz
    mid_m = (off_ft >= 1000.0) & (off_ft <= 3500.0)
    if np.sum(mid_m) >= 20:
        z_sw_mid = analyze_zero_agc_and_spectrum(meta_sw, tr_bp[mid_m], t_start=0.6, t_end=2.4)
        print("swath_1 mid-off 20-90Hz zero_agc:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in z_sw_mid.items()})

print("\n================ 4. DEEP VSP WAVEFORM INSPECTION (NVSP1 & NVSP2) ================")
vsp_details = {}
for vname in ["NVSP1.SGY", "NVSP2.SGY"]:
    meta_v, hdr_v, tr_v = read_segy_sample(STRATTON_DIR / vname, max_traces=500)
    dt = meta_v["dt_s"]
    gelev = hdr_v["gelev"]
    n_tr, ns = tr_v.shape
    t = np.arange(ns) * dt
    # Inspect trace-by-trace gelev, max abs, time of peak, first break (>15% peak)
    rows = []
    for i in range(n_tr):
        pk = float(np.max(np.abs(tr_v[i])))
        rms = float(np.sqrt(np.mean(tr_v[i] ** 2)))
        tpk = float(np.argmax(np.abs(tr_v[i])) * dt) if pk > 0 else np.nan
        fb_hits = np.where(np.abs(tr_v[i]) >= 0.15 * pk)[0] if pk > 0 else []
        tfb = float(fb_hits[0] * dt) if len(fb_hits) else np.nan
        rows.append((i, int(gelev[i]), pk, rms, tfb, tpk))
    print(f"\n--- {vname}: {n_tr} traces, dt={dt*1000:.1f} ms, ns={ns}, offset={hdr_v['offset'][0]} ---")
    for r in rows[:10] + [("...", "...", 0, 0, 0, 0)] + rows[-10:]:
        if r[0] == "...":
            print("  ...")
        else:
            print(f"  tr={r[0]:2d} gelev={r[1]:5d} pk={r[2]:10.3g} rms={r[3]:10.3g} tfb={r[4]:.3f}s tpk={r[5]:.3f}s")

    # Estimate spectral-ratio Q from NVSP1 / NVSP2 if monotonic depth & arrival time!
    # Check NVSP1: gelev goes 3870..6710 (40 ft step? 2840/71 = 40 ft!). Why was tfb ~0.23-0.31? Check if traces are flattened or short-windowed!
    gelev_diff = np.diff(gelev)
    print(f"  gelev step min/med/max: {gelev_diff.min()}/{np.median(gelev_diff)}/{gelev_diff.max()}")
    # For NVSP2: check direct wave spectral ratio vs tfb
    vsp_details[vname] = {
        "n_traces": n_tr,
        "dt_ms": dt * 1000.0,
        "ns": ns,
        "offset_hdr": int(hdr_v["offset"][0]),
        "gelev_range": [int(gelev.min()), int(gelev.max())],
        "gelev_step_med": float(np.median(gelev_diff)),
        "sample_rows_head": [list(r) for r in rows[:5]],
        "sample_rows_tail": [list(r) for r in rows[-5:]],
    }

    # Try spectral ratio Q estimate on NVSP2 (where fb_corr = 0.949) and NVSP1 (check peak_t vs gelev)
    tfbs = np.array([r[4] for r in rows])
    tpks = np.array([r[5] for r in rows])
    pks = np.array([r[2] for r in rows])
    valid = np.isfinite(tfbs) & (pks > 0)
    if np.sum(valid) >= 12 and (np.max(tpks[valid]) - np.min(tpks[valid])) > 0.2:
        # Extract 120 ms window around peak for each trace, compute log amplitude spectrum vs frequency
        win_len = int(round(0.12 / dt))
        nfft = 256
        freqs = np.fft.rfftfreq(nfft, d=dt)
        specs = []
        ts_arr = []
        gs_arr = []
        for i in np.where(valid)[0]:
            ic = int(round(tpks[i] / dt))
            i0 = max(0, ic - win_len // 3)
            i1 = min(ns, i0 + win_len)
            if i1 - i0 == win_len:
                seg = tr_v[i, i0:i1] * np.hanning(win_len)
                amp = np.abs(np.fft.rfft(seg, n=nfft))
                specs.append(amp)
                ts_arr.append(tpks[i])
                gs_arr.append(gelev[i])
        specs = np.array(specs)
        ts_arr = np.array(ts_arr)
        gs_arr = np.array(gs_arr)
        # Regress log(amp(f, z)) = a(z) + b(f) - pi * f * t(z) / Q  => for each depth, slope vs f minus shallow ref
        # Simple robust check: split into shallow 1/3 vs deep 1/3 traces
        n_s = len(ts_arr)
        sh_idx = np.arange(0, n_s // 3)
        dp_idx = np.arange(2 * n_s // 3, n_s)
        P_sh = np.mean(specs[sh_idx] ** 2, axis=0)
        P_dp = np.mean(specs[dp_idx] ** 2, axis=0)
        dt_1w = float(np.mean(ts_arr[dp_idx]) - np.mean(ts_arr[sh_idx]))
        fm = (freqs >= 15.0) & (freqs <= 65.0)
        lsr = 0.5 * np.log(np.maximum(P_dp[fm], 1e-30) / np.maximum(P_sh[fm], 1e-30))
        sl, icp = np.polyfit(freqs[fm], lsr, 1)
        r2 = 1.0 - float(np.sum((lsr - (sl * freqs[fm] + icp)) ** 2)) / max(float(np.sum((lsr - np.mean(lsr)) ** 2)), 1e-12)
        invq1000 = -sl / (np.pi * dt_1w) * 1000.0
        q_vsp = 1000.0 / invq1000 if invq1000 > 0 else np.inf
        print(f"  [VSP Q CHECK {vname}] dt_1w={dt_1w:.3f}s (t_sh={np.mean(ts_arr[sh_idx]):.3f}s -> t_dp={np.mean(ts_arr[dp_idx]):.3f}s), band=15-65Hz, slope={sl:+.5f}/Hz, R2={r2:.3f}, 1000/Q={invq1000:+.2f}, Q={q_vsp:.1f}")
        vsp_details[vname]["q_check_15_65hz"] = {
            "dt_1w_s": dt_1w, "slope": float(sl), "r2": float(r2),
            "invq1000": float(invq1000), "Q": float(q_vsp) if np.isfinite(q_vsp) else None,
        }

print("\n================ 5. UTAH FORGE 3D NAVIGATION vs WELL 58-32 ================")
nav_zip = pathlib.Path(r"D:\tmp_uqrtm_p4_land_20261209\utah_forge\Navigation_1015_3D.zip")
if nav_zip.exists():
    with zipfile.ZipFile(nav_zip) as zf:
        for nm in zf.namelist():
            lines = zf.read(nm).decode("ascii", errors="ignore").splitlines()
            print(f"  {nm}: {len(lines)} lines, sample:")
            for ln in lines[:5]:
                print("   ", ln)

out_deep = OUT_DIR / "wp02_deep_inspection.json"
out_deep.write_text(json.dumps({"ebcdic": ebcdic_all, "cdpgathers_zero_agc": z_cdp, "vsp_details": vsp_details}, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nSaved deep inspection JSON:", out_deep)
