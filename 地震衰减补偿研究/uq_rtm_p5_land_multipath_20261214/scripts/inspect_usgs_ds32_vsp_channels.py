"""Inspect USGS DS-32 VSP channel layout, GEOMETRY.TXT depths, PROCESS.TXT velocities, and per-channel VSP Q."""
import json
import pathlib
import struct
import numpy as np

from audit_usgs_ds32 import EX_DIR, read_usgs_segy, audit_raw_vsp
from audit_wp02_land_admission import analyze_zero_agc_and_spectrum

print("=== 1. CHECK TECHINFO & VSP GEOMETRY.TXT HEADERS ===")
for p in sorted((EX_DIR / "application").rglob("GEOMETRY.TXT")):
    rel = str(p.relative_to(EX_DIR / "application"))
    lines = p.read_text(encoding="ascii", errors="ignore").splitlines()
    print(f"\n--- {rel} ({len(lines)} lines) ---")
    for ln in lines[:22]:
        print(" ", ln)

print("\n=== 2. CHECK ALL CHANNELS (tracf 1..4) IN EACH RAW VSP & EXACT GAIN RECOVERY ===")
out_vsp = {}
vsp_list = [
    ("AREA_1", "Disk 1/AREA_1/VSP/RAWVSP.SGY"),
    ("AREA_2_AIR", "Disk 1/AREA_2/VSP/AIRVSP.SGY"),
    ("AREA_2_EXPL", "Disk 1/AREA_2/VSP/EXPLVSP.SGY"),
    ("AREA_3", "Disk 1/AREA_3/VSP/RAWVSP.SGY"),
    ("AREA_4_REDBIRD", "Disk 2/AREA_4/VSP/REDBIRD/RAWVSP.SGY"),
    ("AREA_4_ETSI_AIR", "Disk 2/AREA_4/VSP/ETSI/AIRVSP.SGY"),
    ("AREA_4_ETSI_EXPL2", "Disk 2/AREA_4/VSP/ETSI/EXPLVSP2.SGY"),
    ("AREA_4_COLLINS", "Disk 2/AREA_4/VSP/COLLINS/RAWVSP.SGY"),
]
for tag, rel in vsp_list:
    p = EX_DIR / "application" / rel
    meta, hdr, tr = read_usgs_segy(p, max_traces=3000)
    dt = meta["dt_s"]
    print(f"\n[{tag}] {rel}: n_tr={meta['n_traces_total']}, dt={meta['dt_us']}us, ns={meta['ns']}, fldr_uniq={meta['fldr_min_max_uniq']}, tracf_uniq={meta['tracf_min_max_uniq']}, gainN={meta['gain_n_min_max_uniq']}")
    # Inspect each tracf channel
    tr_max = np.max(np.abs(tr), axis=1)
    out_vsp[tag] = {"meta": meta, "channels": {}}
    for ch in np.unique(hdr["tracf"])[:8]:
        m = (hdr["tracf"] == ch) & (tr_max > 0)
        if np.sum(m) < 5:
            continue
        sub = tr[m]
        pks = tr_max[m]
        # Peak time and first break (20% peak)
        tpk = np.argmax(np.abs(sub), axis=1) * dt
        tfb = np.array([np.where(np.abs(row) >= 0.2 * pk)[0][0] * dt for row, pk in zip(sub, pks)])
        idx = np.arange(len(tfb), dtype=float)
        r_fb = float(np.corrcoef(idx, tfb)[0, 1]) if np.std(tfb) > 1e-4 else 0.0
        r_pk = float(np.corrcoef(idx, tpk)[0, 1]) if np.std(tpk) > 1e-4 else 0.0
        # Compute direct-wave spectral-ratio Q using tpk (sorted by tfb) if monotonic & span > 0.15 s
        span_fb = float(np.percentile(tfb, 95) - np.percentile(tfb, 5))
        q_info = None
        if abs(r_fb) > 0.5 and span_fb > 0.15:
            order = np.argsort(tfb)
            s_sub, s_fb, s_pk = sub[order], tfb[order], pks[order]
            ok = (s_fb >= 0.05) & (s_fb <= meta["t_max_s"] - 0.15)
            s_sub, s_fb, s_pk = s_sub[ok], s_fb[ok], s_pk[ok]
            if len(s_fb) >= 12:
                wlen = int(round(0.12 / dt))
                nfft = 1 << int(np.ceil(np.log2(max(wlen * 2, 256))))
                freqs = np.fft.rfftfreq(nfft, d=dt)
                specs, ts_w, pks_w = [], [], []
                for row, t0, pk in zip(s_sub, s_fb, s_pk):
                    i0 = max(0, int(round((t0 - 0.015) / dt)))
                    i1 = min(sub.shape[1], i0 + wlen)
                    if i1 - i0 == wlen:
                        specs.append(np.abs(np.fft.rfft(row[i0:i1] * np.hanning(wlen), n=nfft)))
                        ts_w.append(t0)
                        pks_w.append(pk)
                specs, ts_w, pks_w = np.array(specs), np.array(ts_w), np.array(pks_w)
                P_all = np.mean(specs ** 2, axis=0)
                fm_a = (freqs >= 5.0) & (freqs <= min(120.0, 0.45 / dt))
                pb = fm_a & (P_all >= 0.01 * np.max(P_all[fm_a]))
                f_lo, f_hi = float(freqs[pb][0]), float(freqs[pb][-1])
                k = len(ts_w) // 3
                dt_1w = float(np.mean(ts_w[-k:]) - np.mean(ts_w[:k]))
                P_sh, P_dp = np.mean(specs[:k] ** 2, axis=0), np.mean(specs[-k:] ** 2, axis=0)
                ff = (freqs >= max(12.0, f_lo)) & (freqs <= min(60.0, f_hi))
                lsr = 0.5 * np.log(np.maximum(P_dp[ff], 1e-30) / np.maximum(P_sh[ff], 1e-30))
                sl, ic = np.polyfit(freqs[ff], lsr, 1)
                r2 = 1.0 - float(np.sum((lsr - (sl * freqs[ff] + ic)) ** 2)) / max(float(np.sum((lsr - np.mean(lsr)) ** 2)), 1e-12)
                invq1000 = -sl / (np.pi * dt_1w) * 1000.0
                q_vsp = 1000.0 / invq1000 if invq1000 > 1e-6 else np.inf
                amp_sl = float(np.polyfit(ts_w, 20.0 * np.log10(np.maximum(pks_w, 1e-30)), 1)[0])
                q_info = {
                    "n": len(ts_w), "t1w_range": [round(float(ts_w[0]), 3), round(float(ts_w[-1]), 3)],
                    "dt_1w": round(dt_1w, 3), "pb_hz": [round(f_lo, 1), round(f_hi, 1)],
                    "amp_db_s": round(amp_sl, 2), "slope": round(float(sl), 5), "r2": round(r2, 3),
                    "invq1000": round(float(invq1000), 2), "Q": round(float(q_vsp), 1) if np.isfinite(q_vsp) else None,
                }
        out_vsp[tag]["channels"][int(ch)] = {
            "n": int(np.sum(m)), "fb_p05_p95": [round(float(np.percentile(tfb, 5)), 3), round(float(np.percentile(tfb, 95)), 3)],
            "r_fb": round(r_fb, 3), "r_pk": round(r_pk, 3), "q_info": q_info,
        }
        print(f"  ch={int(ch):2d} n={int(np.sum(m)):3d} fb=[{np.percentile(tfb,5):.3f},{np.percentile(tfb,95):.3f}]s r_fb={r_fb:+.3f} r_pk={r_pk:+.3f} | Q_info={q_info}")

# Also re-check SUMXCOR.SGY with unrestricted gainN (|N|<=60) for AREA 1-4
print("\n=== 3. RE-CHECK SUMXCOR.SGY WITH UNRESTRICTED 2^(-N) GAIN RECOVERY ===")
for area, rel in [
    ("AREA_1", "Disk 1/AREA_1/SURFACE/SUMXCOR.SGY"),
    ("AREA_2", "Disk 1/AREA_2/SURFACE/SUMXCOR.SGY"),
    ("AREA_3", "Disk 1/AREA_3/SURFACE/SUMXCOR.SGY"),
    ("AREA_4", "Disk 2/AREA_4/SURFACE/SUMXCOR.SGY"),
]:
    p = EX_DIR / "application" / rel
    raw = p.read_bytes()
    bh = raw[3200:3600]
    dt_us, ns, fmt = struct.unpack(">H", bh[16:18])[0], struct.unpack(">H", bh[20:22])[0], struct.unpack(">H", bh[24:26])[0]
    tb = 240 + ns * 2
    n_read = min((len(raw) - 3600) // tb, 2000)
    tr = np.zeros((n_read, ns), dtype=np.float64)
    ns_list = []
    pos = 3600
    for i in range(n_read):
        n_val = struct.unpack(">h", raw[pos + 168 : pos + 170])[0]
        ns_list.append(n_val)
        s = np.frombuffer(raw[pos + 240 : pos + tb], dtype=">i2").astype(np.float64)
        tr[i] = s * (2.0 ** (-int(n_val)))
        pos += tb
    meta_s = {"dt_s": dt_us * 1e-6, "ns": ns, "t_max_s": (ns - 1) * dt_us * 1e-6}
    z = analyze_zero_agc_and_spectrum(meta_s, tr, t_start=0.5, t_end=min(2.5, meta_s["t_max_s"] - 0.2))
    print(f"  [{area}] gainN={min(ns_list)}..{max(ns_list)} | RMS_slope={z['rms_slope_db_per_s']:+.2f} dB/s (R2={z['rms_decay_r2']:.3f}) | "
          f"PB={z['passband_20db_hz'][0]:.1f}-{z['passband_20db_hz'][1]:.1f}Hz | LSR={z['lsr_slope_per_hz']:+.4f} (R2={z['lsr_r2']:.3f}, Q_raw={z['raw_q_est']})")

out_p = pathlib.Path(r"C:\Users\qq175\Downloads\研究\uq_rtm_p5_land_multipath_20261214\results\wp02_usgs_ds32_vsp_channels.json")
out_p.write_text(json.dumps(out_vsp, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nSaved channel detail JSON:", out_p)
