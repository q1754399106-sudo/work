"""Day-0 WP0-2 Mechanical Zero-AGC, Spectral Whitening, and VSP Anchor Audit.

Strictly read-only on all historical directories; writes outputs only inside
uq_rtm_p5_land_multipath_20261214/results/.
"""
import hashlib
import json
import pathlib
import re
import struct
import sys

import numpy as np


OUT_DIR = pathlib.Path(r"C:\Users\qq175\Downloads\研究\uq_rtm_p5_land_multipath_20261214\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
STRATTON_DIR = pathlib.Path(r"D:\tmp_uqrtm_p5_land_multipath_20261214\stratton")
UTAH_DIR = pathlib.Path(r"D:\tmp_uqrtm_p4_land_20261209\utah_forge")


def ibm2ieee(u32: np.ndarray) -> np.ndarray:
    """Convert big-endian uint32 array of IBM 32-bit floats to IEEE float32."""
    sign = (u32 >> 31) & 0x1
    exp = ((u32 >> 24) & 0x7F).astype(np.int32) - 64
    frac = (u32 & 0x00FFFFFF).astype(np.float64) / float(1 << 24)
    val = np.where((u32 & 0x7FFFFFFF) == 0, 0.0, (1.0 - 2.0 * sign) * frac * (16.0 ** exp))
    return val.astype(np.float32)


def decode_ebcdic(raw3200: bytes) -> str:
    """Decode 3200-byte SEG-Y textual header (auto-detect ASCII vs EBCDIC)."""
    ascii_printable = sum(32 <= b <= 126 or b in (9, 10, 13) for b in raw3200)
    if ascii_printable > 2400:
        txt = raw3200.decode("ascii", errors="replace")
    else:
        txt = raw3200.decode("cp500", errors="replace")
    lines = [txt[i : i + 80].rstrip() for i in range(0, 3200, 80)]
    return "\n".join(line for line in lines if line.strip())


def read_segy_sample(path: pathlib.Path, max_traces: int = 2000, endian: str = ">"):
    """Read SEG-Y textual/binary header and up to max_traces complete traces."""
    raw = path.read_bytes()
    if len(raw) < 3600:
        raise ValueError(f"File too small for SEG-Y header: {path} ({len(raw)} bytes)")
    ebcdic = decode_ebcdic(raw[:3200])
    bh = raw[3200:3600]
    dt_us = struct.unpack(endian + "H", bh[16:18])[0]
    ns = struct.unpack(endian + "H", bh[20:22])[0]
    fmt = struct.unpack(endian + "H", bh[24:26])[0]
    # Fallback check for little-endian if big-endian looks bogus
    if fmt not in (1, 2, 3, 5, 8) or ns == 0 or ns > 65000:
        alt = "<" if endian == ">" else ">"
        dt_alt = struct.unpack(alt + "H", bh[16:18])[0]
        ns_alt = struct.unpack(alt + "H", bh[20:22])[0]
        fmt_alt = struct.unpack(alt + "H", bh[24:26])[0]
        if fmt_alt in (1, 2, 3, 5, 8) and 0 < ns_alt < 65000:
            endian, dt_us, ns, fmt = alt, dt_alt, ns_alt, fmt_alt

    bps = {1: 4, 2: 4, 3: 2, 5: 4, 8: 1}.get(fmt, 4)
    trace_bytes = 240 + ns * bps
    n_avail = (len(raw) - 3600) // trace_bytes
    n_read = min(n_avail, max_traces)

    traces = np.zeros((n_read, ns), dtype=np.float32)
    hdrs = {
        "tracl": np.zeros(n_read, dtype=np.int32),
        "fldr": np.zeros(n_read, dtype=np.int32),
        "tracf": np.zeros(n_read, dtype=np.int32),
        "cdp": np.zeros(n_read, dtype=np.int32),
        "trid": np.zeros(n_read, dtype=np.int16),
        "offset": np.zeros(n_read, dtype=np.int32),
        "gelev": np.zeros(n_read, dtype=np.int32),
        "selev": np.zeros(n_read, dtype=np.int32),
        "sdepth": np.zeros(n_read, dtype=np.int32),
        "scalel": np.zeros(n_read, dtype=np.int16),
        "scalco": np.zeros(n_read, dtype=np.int16),
        "sx": np.zeros(n_read, dtype=np.int32),
        "sy": np.zeros(n_read, dtype=np.int32),
        "gx": np.zeros(n_read, dtype=np.int32),
        "gy": np.zeros(n_read, dtype=np.int32),
        "tr_ns": np.zeros(n_read, dtype=np.uint16),
        "tr_dt": np.zeros(n_read, dtype=np.uint16),
        "inline": np.zeros(n_read, dtype=np.int32),
        "xline": np.zeros(n_read, dtype=np.int32),
    }

    pos = 3600
    for i in range(n_read):
        th = raw[pos : pos + 240]
        hdrs["tracl"][i] = struct.unpack(endian + "i", th[0:4])[0]
        hdrs["fldr"][i] = struct.unpack(endian + "i", th[8:12])[0]
        hdrs["tracf"][i] = struct.unpack(endian + "i", th[12:16])[0]
        hdrs["cdp"][i] = struct.unpack(endian + "i", th[20:24])[0]
        hdrs["trid"][i] = struct.unpack(endian + "h", th[28:30])[0]
        hdrs["offset"][i] = struct.unpack(endian + "i", th[36:40])[0]
        hdrs["gelev"][i] = struct.unpack(endian + "i", th[40:44])[0]
        hdrs["selev"][i] = struct.unpack(endian + "i", th[44:48])[0]
        hdrs["sdepth"][i] = struct.unpack(endian + "i", th[48:52])[0]
        hdrs["scalel"][i] = struct.unpack(endian + "h", th[68:70])[0]
        hdrs["scalco"][i] = struct.unpack(endian + "h", th[70:72])[0]
        hdrs["sx"][i] = struct.unpack(endian + "i", th[72:76])[0]
        hdrs["sy"][i] = struct.unpack(endian + "i", th[76:80])[0]
        hdrs["gx"][i] = struct.unpack(endian + "i", th[80:84])[0]
        hdrs["gy"][i] = struct.unpack(endian + "i", th[84:88])[0]
        hdrs["tr_ns"][i] = struct.unpack(endian + "H", th[114:116])[0]
        hdrs["tr_dt"][i] = struct.unpack(endian + "H", th[116:118])[0]
        hdrs["inline"][i] = struct.unpack(endian + "i", th[188:192])[0]
        hdrs["xline"][i] = struct.unpack(endian + "i", th[192:196])[0]

        payload = raw[pos + 240 : pos + trace_bytes]
        if fmt == 1:
            u32 = np.frombuffer(payload, dtype=endian + "u4")
            traces[i] = ibm2ieee(u32)
        elif fmt == 5:
            traces[i] = np.frombuffer(payload, dtype=endian + "f4")
        elif fmt == 2:
            traces[i] = np.frombuffer(payload, dtype=endian + "i4").astype(np.float32)
        elif fmt == 3:
            traces[i] = np.frombuffer(payload, dtype=endian + "i2").astype(np.float32)
        else:
            traces[i] = np.frombuffer(payload, dtype="i1").astype(np.float32)
        pos += trace_bytes

    meta = {
        "file": str(path),
        "bytes_read": len(raw),
        "endian": endian,
        "dt_us": int(dt_us),
        "dt_s": float(dt_us) * 1e-6,
        "ns": int(ns),
        "t_max_s": float((ns - 1) * dt_us * 1e-6),
        "fmt_code": int(fmt),
        "n_traces_avail_in_slice": int(n_avail),
        "n_traces_read": int(n_read),
        "ebcdic": ebcdic,
    }
    return meta, hdrs, traces


def scan_processing_keywords(ebcdic: str) -> dict:
    kws = ["AGC", "GAIN", "BALANC", "WHITEN", "DECON", "QCOMP", "Q-COMP", "TRUE AMP", "TAR", "SPHERICAL", "DIVERGENCE", "NORMALIZ", "SWEEP", "VIBROSEIS", "DYNAMITE"]
    hits = {}
    for kw in kws:
        found = [ln.strip() for ln in ebcdic.splitlines() if kw.lower() in ln.lower()]
        if found:
            hits[kw] = found[:6]
    return hits


def analyze_zero_agc_and_spectrum(meta: dict, traces: np.ndarray, t_start: float = 0.5, t_end: float = None):
    """Mechanical Zero-AGC envelope decay & shallow-vs-deep spectral slope check."""
    dt = meta["dt_s"]
    ns = meta["ns"]
    t = np.arange(ns) * dt
    if t_end is None:
        t_end = min(meta["t_max_s"] - 0.2, 2.5)
    # Exclude dead/zero/NaN traces
    finite_mask = np.all(np.isfinite(traces), axis=1)
    tr_rms = np.sqrt(np.mean(traces[finite_mask] ** 2, axis=1))
    valid = finite_mask.copy()
    valid_idx = np.where(finite_mask)[0]
    med_rms = float(np.median(tr_rms)) if len(tr_rms) else 0.0
    keep = valid_idx[tr_rms > 0.05 * med_rms] if med_rms > 0 else np.array([], dtype=int)
    X = traces[keep]
    if len(X) == 0:
        return {"error": "no_live_traces"}

    # Sliding-window (0.4 s, step 0.1 s) median trace RMS in dB across [t_start, t_end]
    win_s = 0.4
    step_s = 0.1
    centers = []
    db_med = []
    db_p90_p10_spread = []
    t0 = t_start
    while t0 + win_s <= t_end + 1e-9:
        i0 = int(round(t0 / dt))
        i1 = int(round((t0 + win_s) / dt))
        if i1 > i0 + 5 and i1 <= ns:
            w_rms = np.sqrt(np.mean(X[:, i0:i1] ** 2, axis=1))
            w_rms = w_rms[w_rms > 0]
            if len(w_rms) >= 5:
                w_db = 20.0 * np.log10(w_rms)
                centers.append(t0 + 0.5 * win_s)
                db_med.append(float(np.median(w_db)))
                db_p90_p10_spread.append(float(np.percentile(w_db, 90) - np.percentile(w_db, 10)))
        t0 += step_s

    centers = np.array(centers)
    db_med = np.array(db_med)
    if len(centers) >= 3:
        slope_db_per_s, intercept = np.polyfit(centers, db_med, 1)
        pred = slope_db_per_s * centers + intercept
        ss_res = float(np.sum((db_med - pred) ** 2))
        ss_tot = float(np.sum((db_med - np.mean(db_med)) ** 2))
        r2_amp = 1.0 - ss_res / max(ss_tot, 1e-12)
        total_drop_db = float(db_med[-1] - db_med[0])
        max_deviation_from_flat_db = float(np.max(db_med) - np.min(db_med))
    else:
        slope_db_per_s, r2_amp, total_drop_db, max_deviation_from_flat_db = np.nan, np.nan, np.nan, np.nan

    # Shallow vs Deep window spectrum (two equal 0.6 s windows inside [t_start, t_end])
    w_len_s = min(0.6, 0.4 * (t_end - t_start))
    s0, s1 = t_start, t_start + w_len_s
    d0, d1 = t_end - w_len_s, t_end
    is0, is1 = int(round(s0 / dt)), int(round(s1 / dt))
    id0, id1 = int(round(d0 / dt)), int(round(d1 / dt))
    nfft = 1 << int(np.ceil(np.log2(max(is1 - is0, id1 - id0, 512))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    win_sh = np.hanning(is1 - is0)[None, :]
    win_dp = np.hanning(id1 - id0)[None, :]
    Ps = np.mean(np.abs(np.fft.rfft(X[:, is0:is1] * win_sh, n=nfft, axis=1)) ** 2, axis=0)
    Pd = np.mean(np.abs(np.fft.rfft(X[:, id0:id1] * win_dp, n=nfft, axis=1)) ** 2, axis=0)

    # Effective passband where shallow power > -20 dB of peak (excluding < 6 Hz)
    f_mask_base = (freqs >= 6.0) & (freqs <= min(90.0, 0.45 / dt))
    ps_peak = float(np.max(Ps[f_mask_base]))
    pass_mask = f_mask_base & (Ps >= 0.01 * ps_peak)
    f_lo = float(freqs[pass_mask][0]) if np.any(pass_mask) else np.nan
    f_hi = float(freqs[pass_mask][-1]) if np.any(pass_mask) else np.nan

    # Log amplitude spectral ratio slope in [12, min(45, f_hi)] Hz
    fit_hi = min(45.0, f_hi if np.isfinite(f_hi) else 45.0)
    fit_lo = max(12.0, f_lo if np.isfinite(f_lo) else 12.0)
    f_fit = (freqs >= fit_lo) & (freqs <= fit_hi)
    if np.sum(f_fit) >= 5:
        lsr = 0.5 * np.log(np.maximum(Pd[f_fit], 1e-30) / np.maximum(Ps[f_fit], 1e-30))
        sr_slope, sr_int = np.polyfit(freqs[f_fit], lsr, 1)
        sr_pred = sr_slope * freqs[f_fit] + sr_int
        sr_r2 = 1.0 - float(np.sum((lsr - sr_pred) ** 2)) / max(float(np.sum((lsr - np.mean(lsr)) ** 2)), 1e-12)
        dt_win = (0.5 * (d0 + d1)) - (0.5 * (s0 + s1))
        invq1000_est = -sr_slope / (np.pi * dt_win) * 1000.0
        q_est = (1000.0 / invq1000_est) if invq1000_est > 1e-6 else np.inf
        # Also shallow & deep absolute log-amplitude slopes (whitening check!)
        sh_slope = float(np.polyfit(freqs[f_fit], 0.5 * np.log(np.maximum(Ps[f_fit], 1e-30)), 1)[0])
        dp_slope = float(np.polyfit(freqs[f_fit], 0.5 * np.log(np.maximum(Pd[f_fit], 1e-30)), 1)[0])
        # Centroid frequency shift
        fc_sh = float(np.sum(freqs[f_fit] * np.sqrt(Ps[f_fit])) / np.sum(np.sqrt(Ps[f_fit])))
        fc_dp = float(np.sum(freqs[f_fit] * np.sqrt(Pd[f_fit])) / np.sum(np.sqrt(Pd[f_fit])))
    else:
        sr_slope = sr_r2 = invq1000_est = q_est = sh_slope = dp_slope = fc_sh = fc_dp = np.nan
        dt_win = np.nan

    return {
        "n_live_traces": int(len(X)),
        "t_eval_window_s": [float(t_start), float(t_end)],
        "rms_slope_db_per_s": float(slope_db_per_s),
        "rms_decay_r2": float(r2_amp),
        "rms_total_drop_db": float(total_drop_db),
        "rms_range_db": float(max_deviation_from_flat_db),
        "rms_p90_p10_med_db": float(np.median(db_p90_p10_spread)) if db_p90_p10_spread else np.nan,
        "passband_20db_hz": [f_lo, f_hi],
        "spec_fit_band_hz": [float(fit_lo), float(fit_hi)],
        "shallow_win_s": [float(s0), float(s1)],
        "deep_win_s": [float(d0), float(d1)],
        "dt_win_s": float(dt_win),
        "lsr_slope_per_hz": float(sr_slope),
        "lsr_r2": float(sr_r2),
        "raw_invq1000_est": float(invq1000_est),
        "raw_q_est": float(q_est) if np.isfinite(q_est) else None,
        "shallow_abs_slope": float(sh_slope),
        "deep_abs_slope": float(dp_slope),
        "centroid_shallow_hz": float(fc_sh),
        "centroid_deep_hz": float(fc_dp),
        "pass_zero_agc_rms_slope": bool(np.isfinite(slope_db_per_s) and slope_db_per_s < -0.5),
    }


def analyze_vsp_segy(path: pathlib.Path):
    meta, hdrs, tr = read_segy_sample(path, max_traces=5000)
    dt = meta["dt_s"]
    n_tr, ns = tr.shape
    t = np.arange(ns) * dt
    # Inspect non-zero traces, peak times, depths/elevations, spectral bandwidth
    tr_max = np.max(np.abs(tr), axis=1)
    tr_rms = np.sqrt(np.mean(tr ** 2, axis=1))
    live = tr_max > 0
    peak_idx = np.argmax(np.abs(tr[live]), axis=1)
    peak_t = peak_idx * dt

    # Compute average power spectrum of live traces
    nfft = 1 << int(np.ceil(np.log2(max(ns, 512))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    P_all = np.mean(np.abs(np.fft.rfft(tr[live], n=nfft, axis=1)) ** 2, axis=0)
    f_m = (freqs >= 4.0) & (freqs <= min(120.0, 0.45 / dt))
    p_pk = float(np.max(P_all[f_m])) if np.any(f_m) else 0.0
    pb = f_m & (P_all >= 0.01 * p_pk)
    f_lo = float(freqs[pb][0]) if np.any(pb) else np.nan
    f_hi = float(freqs[pb][-1]) if np.any(pb) else np.nan

    # Check if traces look like multi-depth direct arrivals (monotonic peak_t across traces!)
    if np.sum(live) >= 10:
        idx_arr = np.arange(np.sum(live), dtype=float)
        # First-arrival estimate: first sample exceeding 20% of trace peak
        fb_t = []
        for row, pk in zip(tr[live], tr_max[live]):
            hits = np.where(np.abs(row) >= 0.2 * pk)[0]
            fb_t.append(hits[0] * dt if len(hits) else np.nan)
        fb_t = np.array(fb_t)
        fb_corr = float(np.corrcoef(idx_arr, fb_t)[0, 1]) if np.std(fb_t) > 0 else 0.0
        # Check amplitude trend along trace index (is VSP itself true-amplitude or normalized/AGC'd?)
        rms_ratio_p90_p10 = float(np.percentile(tr_rms[live], 90) / max(np.percentile(tr_rms[live], 10), 1e-30))
        pk_ratio_p90_p10 = float(np.percentile(tr_max[live], 90) / max(np.percentile(tr_max[live], 10), 1e-30))
        # Check direct-wave spectral centroid trend vs first-break time (Q transmission signal!)
        centroids = []
        valid_fb = []
        for row, t_fb in zip(tr[live], fb_t):
            if np.isfinite(t_fb):
                i0 = max(0, int(round((t_fb - 0.015) / dt)))
                i1 = min(ns, int(round((t_fb + 0.085) / dt)))
                if i1 - i0 >= 16:
                    seg = row[i0:i1] * np.hanning(i1 - i0)
                    nf_s = 256
                    fs = np.fft.rfftfreq(nf_s, d=dt)
                    amp = np.abs(np.fft.rfft(seg, n=nf_s))
                    fm = (fs >= 8.0) & (fs <= 70.0)
                    if np.sum(amp[fm]) > 0:
                        centroids.append(float(np.sum(fs[fm] * amp[fm]) / np.sum(amp[fm])))
                        valid_fb.append(float(t_fb))
        if len(valid_fb) >= 6 and np.std(valid_fb) > 0.02:
            fc_slope = float(np.polyfit(valid_fb, centroids, 1)[0])
            fc_corr = float(np.corrcoef(valid_fb, centroids)[0, 1])
        else:
            fc_slope, fc_corr = np.nan, np.nan
    else:
        fb_t = np.array([])
        fb_corr = rms_ratio_p90_p10 = pk_ratio_p90_p10 = fc_slope = fc_corr = np.nan

    # Header summaries (check non-zero header fields)
    hdr_summary = {}
    for k in ["tracl", "fldr", "tracf", "cdp", "trid", "offset", "gelev", "selev", "sdepth", "scalel", "scalco", "sx", "sy", "gx", "gy"]:
        v = hdrs[k]
        hdr_summary[k] = [int(np.min(v)), int(np.max(v)), int(len(np.unique(v)))]

    return {
        "meta": {k: v for k, v in meta.items() if k != "ebcdic"},
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "ebcdic": meta["ebcdic"],
        "kw_hits": scan_processing_keywords(meta["ebcdic"]),
        "n_live": int(np.sum(live)),
        "header_summary_min_max_uniq": hdr_summary,
        "peak_t_range_s": [float(np.min(peak_t)), float(np.max(peak_t))] if len(peak_t) else None,
        "fb_t_range_s": [float(np.nanmin(fb_t)), float(np.nanmax(fb_t))] if len(fb_t) else None,
        "fb_monotonic_corr_vs_trace": float(fb_corr),
        "rms_p90_p10_ratio": float(rms_ratio_p90_p10),
        "peak_p90_p10_ratio": float(pk_ratio_p90_p10),
        "passband_20db_hz": [f_lo, f_hi],
        "direct_wave_centroid_slope_hz_per_s": float(fc_slope),
        "direct_wave_centroid_corr_vs_t": float(fc_corr),
    }


def main():
    # Self-test IBM float conversion (1.0 = 0x41100000, -2.5 = 0xC1280000, 0.0 = 0x0)
    test_u = np.array([0x41100000, 0xC1280000, 0x00000000], dtype=np.uint32)
    test_f = ibm2ieee(test_u)
    assert np.allclose(test_f, [1.0, -2.5, 0.0], atol=1e-7), f"IBM self-test failed: {test_f}"
    print("[SELF-TEST] IBM2IEEE exact PASS:", test_f.tolist())

    report = {"stratton": {}, "controls_utah_forge": {}}

    # 1. Audit Stratton VSPs
    for vname in ["NVSP1.SGY", "NVSP2.SGY"]:
        p = STRATTON_DIR / vname
        if p.exists():
            res = analyze_vsp_segy(p)
            report["stratton"][vname] = res
            print(f"\n=== STRATTON VSP: {vname} ===")
            print("  meta:", res["meta"])
            print("  hdr_summary:", res["header_summary_min_max_uniq"])
            print("  fb_t_range:", res["fb_t_range_s"], "fb_corr:", round(res["fb_monotonic_corr_vs_trace"], 3))
            print("  rms_p90/p10:", round(res["rms_p90_p10_ratio"], 2), "pk_p90/p10:", round(res["peak_p90_p10_ratio"], 2))
            print("  passband_20db_hz:", res["passband_20db_hz"])
            print("  direct_wave_centroid_slope (Hz/s):", res["direct_wave_centroid_slope_hz_per_s"], "corr:", res["direct_wave_centroid_corr_vs_t"])
            print("  EBCDIC (first 12 lines):")
            for ln in res["ebcdic"].splitlines()[:12]:
                print("   |", ln)

    # 2. Audit Stratton 3D seismic sample slices (raw shots, CMP gathers, poststack)
    for sname, t0, t1 in [
        ("swath_1_head25mb.sgy", 0.6, 2.6),
        ("cdpgathers_2_80_head25mb.sgy", 0.5, 2.5),
        ("Stratton3D_32bit_head25mb.sgy", 0.4, 2.4),
    ]:
        p = STRATTON_DIR / sname
        if p.exists():
            meta, hdrs, tr = read_segy_sample(p, max_traces=1500)
            z = analyze_zero_agc_and_spectrum(meta, tr, t_start=t0, t_end=t1)
            kw = scan_processing_keywords(meta["ebcdic"])
            hdr_sum = {k: [int(np.min(hdrs[k])), int(np.max(hdrs[k])), int(len(np.unique(hdrs[k])))]
                       for k in ["fldr", "cdp", "offset", "sx", "sy", "gx", "gy", "inline", "xline", "scalco"]}
            report["stratton"][sname] = {
                "meta": {k: v for k, v in meta.items() if k != "ebcdic"},
                "ebcdic": meta["ebcdic"],
                "kw_hits": kw,
                "hdr_summary": hdr_sum,
                "zero_agc_audit": z,
            }
            print(f"\n=== STRATTON SEISMIC: {sname} ===")
            print("  meta:", {k: v for k, v in meta.items() if k != "ebcdic"})
            print("  hdr_summary:", hdr_sum)
            print("  kw_hits:", list(kw.keys()))
            print("  zero_agc_audit:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in z.items()})
            print("  EBCDIC (first 15 lines):")
            for ln in meta["ebcdic"].splitlines()[:15]:
                print("   |", ln)

    # 3. Reference controls from local read-only Utah FORGE (raw shots vs LSNS processed PSDM)
    utah_raw_dir = UTAH_DIR / "raw2d_1015" / "2D"
    utah_raw_files = sorted(utah_raw_dir.rglob("*.sgy")) + sorted(utah_raw_dir.rglob("*.segy")) if utah_raw_dir.exists() else []
    utah_controls = []
    if utah_raw_files:
        utah_controls.append(("utah_l301_raw_control", utah_raw_files[0], 0.5, 2.5))
    psdm_p = UTAH_DIR / "proc_1141" / "Line-301_PSDM_UNEnh.segy"
    if psdm_p.exists():
        utah_controls.append(("utah_l301_lsns_psdm_control", psdm_p, None, None))
    for tag, p, t0, t1 in utah_controls:
        try:
            meta, hdrs, tr = read_segy_sample(p, max_traces=1200)
            # Note PSDM is in depth (dm/m), only run time audit if dt_s <= 0.01
            if meta["dt_s"] <= 0.01 and t0 is not None:
                z = analyze_zero_agc_and_spectrum(meta, tr, t_start=t0, t_end=t1)
            else:
                z = {"note": "depth_domain_segy_skipped_time_envelope", "dt_us": meta["dt_us"]}
            report["controls_utah_forge"][tag] = {
                "meta": {k: v for k, v in meta.items() if k != "ebcdic"},
                "kw_hits": scan_processing_keywords(meta["ebcdic"]),
                "zero_agc_audit": z,
            }
            print(f"\n=== CONTROL: {tag} ({p.name}) ===")
            print("  meta:", {k: v for k, v in meta.items() if k != "ebcdic"})
            print("  zero_agc_audit:", z)
        except Exception as e:
            print(f"CONTROL {tag} ERR:", e)

    out_json = OUT_DIR / "wp02_land_admission_audit.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved audit JSON: {out_json}")


if __name__ == "__main__":
    main()
