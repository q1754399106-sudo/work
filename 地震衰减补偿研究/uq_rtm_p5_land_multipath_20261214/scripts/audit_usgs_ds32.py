"""Mechanical Day-0 WP0-2 Audit of USGS Data Series 32 (Powder River Basin, MT-WY, Public Domain).

Audits ALL 4 onshore Vibroseis lines (SUMXCOR.SGY raw correlated shots + FINALSTK.SGY AGC control)
and ALL 6 collocated raw borehole VSP surveys (RAWVSP / AIRVSP / EXPLVSP) with exact USGS
bytes 169-170 trace gain recovery (sample * 2**(-N)).
"""
import hashlib
import json
import pathlib
import re
import struct
import zipfile

import numpy as np

from audit_wp02_land_admission import analyze_zero_agc_and_spectrum, ibm2ieee

ZIP_PATH = pathlib.Path(r"D:\tmp_uqrtm_p5_land_multipath_20261214\usgs_ds32\application.zip")
EX_DIR = pathlib.Path(r"D:\tmp_uqrtm_p5_land_multipath_20261214\usgs_ds32\extracted")
OUT_JSON = pathlib.Path(r"C:\Users\qq175\Downloads\研究\uq_rtm_p5_land_multipath_20261214\results\wp02_usgs_ds32_audit.json")


def read_usgs_segy(path: pathlib.Path, max_traces: int = 2500):
    """Read USGS DS-32 SEG-Y (supports fmt=3 int16 + bytes 169-170 2^(-N) gain, fmt=1 IBM, fmt=5 IEEE)."""
    raw = path.read_bytes()
    eb_raw = raw[:3200]
    ebcdic = eb_raw.decode("cp500", errors="replace") if eb_raw.count(0x40) > 200 else eb_raw.decode("ascii", errors="replace")
    ebcdic_lines = [ebcdic[i : i + 80].rstrip() for i in range(0, 3200, 80)]
    ebcdic_clean = "\n".join(ln for ln in ebcdic_lines if ln.strip())

    bh = raw[3200:3600]
    endian = ">"
    dt_us = struct.unpack(endian + "H", bh[16:18])[0]
    ns = struct.unpack(endian + "H", bh[20:22])[0]
    fmt = struct.unpack(endian + "H", bh[24:26])[0]
    if fmt not in (1, 2, 3, 5, 8) or ns == 0 or ns > 65000:
        endian = "<"
        dt_us = struct.unpack(endian + "H", bh[16:18])[0]
        ns = struct.unpack(endian + "H", bh[20:22])[0]
        fmt = struct.unpack(endian + "H", bh[24:26])[0]

    bps = {1: 4, 2: 4, 3: 2, 5: 4, 8: 1}.get(fmt, 2)
    tb = 240 + ns * bps
    n_avail = (len(raw) - 3600) // tb
    n_read = min(n_avail, max_traces)

    traces = np.zeros((n_read, ns), dtype=np.float64)
    fldr = np.zeros(n_read, dtype=np.int32)
    tracf = np.zeros(n_read, dtype=np.int32)
    cdp = np.zeros(n_read, dtype=np.int32)
    offset = np.zeros(n_read, dtype=np.int32)
    gelev = np.zeros(n_read, dtype=np.int32)
    trid = np.zeros(n_read, dtype=np.int16)
    gain_n = np.zeros(n_read, dtype=np.int16)

    pos = 3600
    for i in range(n_read):
        th = raw[pos : pos + 240]
        fldr[i] = struct.unpack(endian + "i", th[8:12])[0]
        tracf[i] = struct.unpack(endian + "i", th[12:16])[0]
        cdp[i] = struct.unpack(endian + "i", th[20:24])[0]
        trid[i] = struct.unpack(endian + "h", th[28:30])[0]
        offset[i] = struct.unpack(endian + "i", th[36:40])[0]
        gelev[i] = struct.unpack(endian + "i", th[40:44])[0]
        # USGS DS-32 documented trace weighting factor N at bytes 169-170 (0-based 168:170)
        gain_n[i] = struct.unpack(endian + "h", th[168:170])[0]

        payload = raw[pos + 240 : pos + tb]
        if fmt == 3:
            s = np.frombuffer(payload, dtype=endian + "i2").astype(np.float64)
            # Apply 2^(-N) ONLY if |N| <= 30 (valid SEG-Y trace weighting factor)
            n_val = int(gain_n[i])
            scale = (2.0 ** (-n_val)) if (-30 <= n_val <= 30) else 1.0
            traces[i] = s * scale
        elif fmt == 1:
            traces[i] = ibm2ieee(np.frombuffer(payload, dtype=endian + "u4")).astype(np.float64)
        elif fmt == 5:
            traces[i] = np.frombuffer(payload, dtype=endian + "f4").astype(np.float64)
        elif fmt == 2:
            traces[i] = np.frombuffer(payload, dtype=endian + "i4").astype(np.float64)
        pos += tb

    meta = {
        "file": str(path.relative_to(EX_DIR)),
        "bytes": len(raw),
        "endian": endian,
        "dt_us": int(dt_us),
        "dt_s": float(dt_us) * 1e-6,
        "ns": int(ns),
        "t_max_s": float((ns - 1) * dt_us * 1e-6),
        "fmt_code": int(fmt),
        "n_traces_total": int(n_avail),
        "n_traces_read": int(n_read),
        "gain_n_min_max_uniq": [int(gain_n.min()), int(gain_n.max()), int(len(np.unique(gain_n)))],
        "fldr_min_max_uniq": [int(fldr.min()), int(fldr.max()), int(len(np.unique(fldr)))],
        "tracf_min_max_uniq": [int(tracf.min()), int(tracf.max()), int(len(np.unique(tracf)))],
        "gelev_min_max_uniq": [int(gelev.min()), int(gelev.max()), int(len(np.unique(gelev)))],
        "offset_min_max_uniq": [int(offset.min()), int(offset.max()), int(len(np.unique(offset)))],
        "trid_uniq": [int(x) for x in np.unique(trid)[:10]],
        "ebcdic_head": ebcdic_clean.splitlines()[:10],
    }
    return meta, {"fldr": fldr, "tracf": tracf, "cdp": cdp, "offset": offset, "gelev": gelev, "trid": trid, "gain_n": gain_n}, traces


def audit_raw_vsp(meta, hdr, traces, geom_txt: str = ""):
    """Audit raw borehole VSP: direct-arrival pick, depth/time monotonicity, amplitude decay, passband, Q_VSP."""
    dt = meta["dt_s"]
    n_tr, ns = traces.shape
    # Some raw VSPs record multiple channels per shot (e.g. downhole vertical + horizontal + surface monitor)
    # Inspect trace RMS & tracf distribution!
    tr_max = np.max(np.abs(traces), axis=1)
    tr_rms = np.sqrt(np.mean(traces ** 2, axis=1))
    live = tr_max > 0

    # Group by tracf (channel number) if multiple channels exist per file number
    uniq_ch = np.unique(hdr["tracf"][live])
    ch_stats = {}
    best_ch = None
    best_score = -1.0
    for ch in uniq_ch[:12]:
        m = live & (hdr["tracf"] == ch)
        if np.sum(m) < 8:
            continue
        sub = traces[m]
        pks = tr_max[m]
        fb = []
        for row, pk in zip(sub, pks):
            idx = np.where(np.abs(row) >= 0.20 * pk)[0]
            fb.append(idx[0] * dt if len(idx) else np.nan)
        fb = np.array(fb)
        # Check monotonic trend of fb vs sequence index
        v_fb = np.isfinite(fb)
        if np.sum(v_fb) >= 8 and np.std(fb[v_fb]) > 0.02:
            r_mono = abs(float(np.corrcoef(np.arange(np.sum(v_fb)), fb[v_fb])[0, 1]))
            span = float(np.percentile(fb[v_fb], 95) - np.percentile(fb[v_fb], 5))
        else:
            r_mono, span = 0.0, 0.0
        ch_stats[int(ch)] = {
            "n": int(np.sum(m)),
            "fb_p05_p95_s": [float(np.percentile(fb[v_fb], 5)), float(np.percentile(fb[v_fb], 95))] if np.sum(v_fb) else None,
            "fb_mono_abs_r": round(r_mono, 3),
            "pk_p90_p10_ratio": round(float(np.percentile(pks, 90) / max(np.percentile(pks, 10), 1e-30)), 2),
        }
        score = r_mono * span * min(np.sum(m), 100)
        if score > best_score:
            best_score = score
            best_ch = int(ch)

    # Analyze best channel (downhole vertical geophone) in detail
    detail = {"best_ch": best_ch, "channel_stats": ch_stats}
    if best_ch is not None:
        m = live & (hdr["tracf"] == best_ch)
        sub = traces[m]
        pks = tr_max[m]
        fb = np.array([np.where(np.abs(row) >= 0.20 * pk)[0][0] * dt for row, pk in zip(sub, pks)])
        # Sort by first-break arrival time (shallow -> deep)
        order = np.argsort(fb)
        sub_s = sub[order]
        fb_s = fb[order]
        pks_s = pks[order]
        # Keep physically reasonable direct arrivals (0.05 s .. 2.5 s)
        ok = (fb_s >= 0.05) & (fb_s <= min(2.5, meta["t_max_s"] - 0.15))
        sub_s, fb_s, pks_s = sub_s[ok], fb_s[ok], pks_s[ok]
        n_ok = len(fb_s)
        detail["n_valid_levels"] = int(n_ok)
        if n_ok >= 10:
            win_len = int(round(0.12 / dt))
            nfft = 1 << int(np.ceil(np.log2(max(win_len * 2, 256))))
            freqs = np.fft.rfftfreq(nfft, d=dt)
            specs = []
            ts_w = []
            pks_w = []
            for row, t_fb, pk in zip(sub_s, fb_s, pks_s):
                i0 = max(0, int(round((t_fb - 0.02) / dt)))
                i1 = min(ns, i0 + win_len)
                if i1 - i0 == win_len:
                    seg = row[i0:i1] * np.hanning(win_len)
                    specs.append(np.abs(np.fft.rfft(seg, n=nfft)))
                    ts_w.append(t_fb)
                    pks_w.append(pk)
            specs = np.array(specs)
            ts_w = np.array(ts_w)
            pks_w = np.array(pks_w)
            # Passband (20 dB below peak of mean direct-wave power)
            P_mean = np.mean(specs ** 2, axis=0)
            fm_all = (freqs >= 5.0) & (freqs <= min(120.0, 0.45 / dt))
            p_pk = float(np.max(P_mean[fm_all]))
            pb = fm_all & (P_mean >= 0.01 * p_pk)
            f_lo = float(freqs[pb][0]) if np.any(pb) else np.nan
            f_hi = float(freqs[pb][-1]) if np.any(pb) else np.nan
            # Amplitude decay vs traveltime (dB/s)
            amp_slope, _ = np.polyfit(ts_w, 20.0 * np.log10(np.maximum(pks_w, 1e-30)), 1)
            # Shallow 1/3 vs Deep 1/3 spectral ratio Q_VSP
            k = len(ts_w) // 3
            P_sh = np.mean(specs[:k] ** 2, axis=0)
            P_dp = np.mean(specs[-k:] ** 2, axis=0)
            dt_1w = float(np.mean(ts_w[-k:]) - np.mean(ts_w[:k]))
            fit_lo = max(12.0, f_lo if np.isfinite(f_lo) else 12.0)
            fit_hi = min(65.0, f_hi if np.isfinite(f_hi) else 65.0)
            ff = (freqs >= fit_lo) & (freqs <= fit_hi)
            if np.sum(ff) >= 5 and dt_1w > 0.05:
                lsr = 0.5 * np.log(np.maximum(P_dp[ff], 1e-30) / np.maximum(P_sh[ff], 1e-30))
                sl, ic = np.polyfit(freqs[ff], lsr, 1)
                r2 = 1.0 - float(np.sum((lsr - (sl * freqs[ff] + ic)) ** 2)) / max(float(np.sum((lsr - np.mean(lsr)) ** 2)), 1e-12)
                invq1000 = -sl / (np.pi * dt_1w) * 1000.0
                q_vsp = 1000.0 / invq1000 if invq1000 > 1e-6 else np.inf
                fc_sh = float(np.sum(freqs[ff] * np.sqrt(P_sh[ff])) / np.sum(np.sqrt(P_sh[ff])))
                fc_dp = float(np.sum(freqs[ff] * np.sqrt(P_dp[ff])) / np.sum(np.sqrt(P_dp[ff])))
            else:
                sl = r2 = invq1000 = q_vsp = fc_sh = fc_dp = np.nan
            detail.update({
                "t_1w_range_s": [float(ts_w[0]), float(ts_w[-1])],
                "dt_1w_mean_s": float(dt_1w),
                "direct_amp_slope_db_per_s": float(amp_slope),
                "passband_20db_hz": [f_lo, f_hi],
                "q_fit_band_hz": [float(fit_lo), float(fit_hi)],
                "lsr_slope_per_hz": float(sl),
                "lsr_r2": float(r2),
                "invq1000_vsp": float(invq1000),
                "Q_vsp": float(q_vsp) if np.isfinite(q_vsp) else None,
                "fc_shallow_hz": float(fc_sh),
                "fc_deep_hz": float(fc_dp),
            })
    return detail


def main():
    if not EX_DIR.exists():
        print("Extracting USGS DS-32 archive...")
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(EX_DIR)
    zip_sha = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    print(f"USGS DS-32 archive SHA-256: {zip_sha} ({ZIP_PATH.stat().st_size} bytes)")

    res = {"archive_sha256": zip_sha, "archive_bytes": ZIP_PATH.stat().st_size, "areas": {}}

    # Find all AREA_* directories
    for disk in ["Disk 1", "Disk 2"]:
        base = EX_DIR / "application" / disk
        if not base.exists():
            continue
        for area_dir in sorted(base.glob("AREA_*")):
            aname = area_dir.name
            res["areas"][aname] = {"surface": {}, "vsp": {}}
            print(f"\n==================== {aname} ({disk}) ====================")
            surf_dir = area_dir / "SURFACE"
            for sfn in ["SUMXCOR.SGY", "FINALSTK.SGY"]:
                sp = surf_dir / sfn
                if sp.exists():
                    meta, hdr, tr = read_usgs_segy(sp, max_traces=2000)
                    # Evaluate in [0.5, min(2.5, t_max-0.2)]
                    t_end = min(2.5, meta["t_max_s"] - 0.2)
                    z = analyze_zero_agc_and_spectrum(meta, tr, t_start=0.5, t_end=t_end)
                    res["areas"][aname]["surface"][sfn] = {"meta": meta, "zero_agc": z}
                    print(f"  [SURF {sfn}] n_tr={meta['n_traces_total']} dt={meta['dt_us']}us fmt={meta['fmt_code']} gainN={meta['gain_n_min_max_uniq']} | "
                          f"RMS_slope={z['rms_slope_db_per_s']:+.2f} dB/s (R2={z['rms_decay_r2']:.2f}, pass={z['pass_zero_agc_rms_slope']}) | "
                          f"PB={z['passband_20db_hz'][0]:.1f}-{z['passband_20db_hz'][1]:.1f}Hz | LSR={z['lsr_slope_per_hz']:+.4f} (R2={z['lsr_r2']:.2f})")

            # Audit VSPs (either directly in VSP/ or in subdirs COLLINS, ETSI, REDBIRD)
            vsp_root = area_dir / "VSP"
            vsp_sgys = sorted(vsp_root.rglob("*.SGY")) + sorted(vsp_root.rglob("*.sgy"))
            # Deduplicate case-insensitively on Windows
            seen_p = set()
            for vp in vsp_sgys:
                k_low = str(vp).lower()
                if k_low in seen_p:
                    continue
                seen_p.add(k_low)
                if vp.name.upper().startswith("FINAL"):
                    continue  # audit raw VSPs primarily, record FINAL separately
                rel = str(vp.relative_to(vsp_root))
                meta, hdr, tr = read_usgs_segy(vp, max_traces=2500)
                v_audit = audit_raw_vsp(meta, hdr, tr)
                res["areas"][aname]["vsp"][rel] = {"meta": meta, "vsp_audit": v_audit}
                print(f"  [VSP {rel}] n_tr={meta['n_traces_total']} dt={meta['dt_us']}us gainN={meta['gain_n_min_max_uniq']} | "
                      f"best_ch={v_audit.get('best_ch')} n_lvl={v_audit.get('n_valid_levels')} "
                      f"t1w={v_audit.get('t_1w_range_s')} amp_sl={v_audit.get('direct_amp_slope_db_per_s')} "
                      f"PB={v_audit.get('passband_20db_hz')} Q_vsp={v_audit.get('Q_vsp')} (R2={v_audit.get('lsr_r2')})")

    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved USGS DS-32 audit JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()
