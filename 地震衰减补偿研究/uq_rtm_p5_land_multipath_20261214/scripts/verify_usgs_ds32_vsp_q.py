"""Compute exact depth-indexed & monitor-normalized VSP transmission Q_VSP across USGS DS-32 Areas 1-4."""
import json
import pathlib
import numpy as np

from audit_usgs_ds32 import EX_DIR, read_usgs_segy

OUT_JSON = pathlib.Path(r"C:\Users\qq175\Downloads\研究\uq_rtm_p5_land_multipath_20261214\results\wp02_usgs_ds32_vsp_q_verified.json")

targets = [
    ("AREA_1_RAWVSP", "Disk 1/AREA_1/VSP/RAWVSP.SGY", 1, 3, [15.0, 55.0]),
    ("AREA_2_AIRVSP", "Disk 1/AREA_2/VSP/AIRVSP.SGY", 1, 2, [15.0, 55.0]),
    ("AREA_3_BELLCREEK_RAWVSP", "Disk 1/AREA_3/VSP/RAWVSP.SGY", 1, 3, [15.0, 55.0]),
    ("AREA_4_REDBIRD_RAWVSP", "Disk 2/AREA_4/VSP/REDBIRD/RAWVSP.SGY", 1, 2, [15.0, 45.0]),
    ("AREA_4_ETSI_AIRVSP", "Disk 2/AREA_4/VSP/ETSI/AIRVSP.SGY", 1, 2, [15.0, 45.0]),
]

results = {}
for tag, rel, ch_down, ch_mon, fband in targets:
    p = EX_DIR / "application" / rel
    meta, hdr, tr = read_usgs_segy(p, max_traces=4000)
    dt = meta["dt_s"]
    print(f"\n==================== {tag} ====================")
    print("  EBCDIC head:")
    for ln in meta["ebcdic_head"][:8]:
        print("   |", ln)

    # Extract ch_down and optional ch_mon aligned by sequential shot (every n_ch traces)
    n_ch = int(hdr["tracf"].max())
    m_d = hdr["tracf"] == ch_down
    tr_d = tr[m_d]
    depth_ft = hdr["offset"][m_d].astype(np.float64)
    # Check monitor channel aligned 1-to-1 with ch_down
    m_m = hdr["tracf"] == ch_mon
    has_mon = (np.sum(m_m) == np.sum(m_d))
    tr_m = tr[m_m] if has_mon else None

    # Sort by increasing depth_ft (filter depth > 100 ft and live trace)
    pks = np.max(np.abs(tr_d), axis=1)
    valid = (depth_ft > 100.0) & (depth_ft < 20000.0) & (pks > 0)
    if np.sum(valid) < 15:
        print(f"  [SKIP] valid depth traces={np.sum(valid)}, depth_ft range={depth_ft.min()}..{depth_ft.max()}")
        results[tag] = {"valid_levels": int(np.sum(valid)), "depth_ft_raw_range": [float(depth_ft.min()), float(depth_ft.max())]}
        continue

    tr_d = tr_d[valid]
    depth_ft = depth_ft[valid]
    if has_mon:
        tr_m = tr_m[valid]
    order = np.argsort(depth_ft)
    tr_d, depth_ft = tr_d[order], depth_ft[order]
    if has_mon:
        tr_m = tr_m[order]
    depth_m = depth_ft * 0.3048

    # First-break picking guided by physical velocity window: expected t_1w ~ depth_m / v_avg (1800..4500 m/s)
    # Use cumulative energy / 15% of max within plausible direct-arrival window [depth_m/5500, depth_m/1200 + 0.15]
    ns = tr_d.shape[1]
    t_arr = np.full(len(depth_m), np.nan)
    for i in range(len(depth_m)):
        t_lo = max(0.01, depth_m[i] / 5800.0 - 0.03)
        t_hi = min(meta["t_max_s"] - 0.12, depth_m[i] / 1100.0 + 0.15)
        i0, i1 = int(round(t_lo / dt)), int(round(t_hi / dt))
        if i1 <= i0 + 10:
            continue
        seg = np.abs(tr_d[i, i0:i1])
        pk = float(np.max(seg))
        if pk <= 0:
            continue
        hits = np.where(seg >= 0.25 * pk)[0]
        t_arr[i] = (i0 + hits[0]) * dt if len(hits) else np.nan

    # Robust median-filter outlier rejection on t_arr(z) via linear fit residual
    ok_t = np.isfinite(t_arr)
    sl_t, ic_t = np.polyfit(depth_m[ok_t], t_arr[ok_t], 1)
    resid = np.abs(t_arr - (sl_t * depth_m + ic_t))
    keep = ok_t & (resid <= 0.045)
    z_k = depth_m[keep]
    t_k = t_arr[keep]
    tr_k = tr_d[keep]
    tr_mk = tr_m[keep] if has_mon else None
    v_avg = float(1.0 / sl_t)
    r_zt = float(np.corrcoef(z_k, t_k)[0, 1])

    # Extract 100 ms direct-wavelet window around first arrival (t_k - 10 ms .. t_k + 90 ms)
    wlen = int(round(0.10 / dt))
    nfft = 1 << int(np.ceil(np.log2(max(wlen * 4, 512))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    specs_d = []
    specs_m = []
    pks_direct = []
    for i in range(len(z_k)):
        i0 = max(0, int(round((t_k[i] - 0.01) / dt)))
        i1 = i0 + wlen
        if i1 > ns:
            continue
        seg_d = tr_k[i, i0:i1] * np.hanning(wlen)
        specs_d.append(np.abs(np.fft.rfft(seg_d, n=nfft)))
        pks_direct.append(float(np.max(np.abs(tr_k[i, i0:i1]))))
        if has_mon:
            # Monitor direct wavelet: 100 ms around monitor peak
            mpk_i = int(np.argmax(np.abs(tr_mk[i, : min(ns, int(0.35 / dt))])))
            m0 = max(0, mpk_i - wlen // 3)
            m1 = min(ns, m0 + wlen)
            if m1 - m0 == wlen:
                specs_m.append(np.abs(np.fft.rfft(tr_mk[i, m0:m1] * np.hanning(wlen), n=nfft)))
            else:
                specs_m.append(np.ones(len(freqs)))
    specs_d = np.array(specs_d)
    pks_direct = np.array(pks_direct)
    z_w = z_k[: len(specs_d)]
    t_w = t_k[: len(specs_d)]

    # Passband 20 dB
    P_mean = np.mean(specs_d ** 2, axis=0)
    fm_all = (freqs >= 5.0) & (freqs <= min(120.0, 0.45 / dt))
    pb = fm_all & (P_mean >= 0.01 * np.max(P_mean[fm_all]))
    f_lo, f_hi = float(freqs[pb][0]), float(freqs[pb][-1])

    # Compute Q_VSP BOTH raw (downhole only) AND monitor-normalized (downhole / monitor)
    # Use multi-depth 2D regression across all depth levels in [z_p15, z_p95] (excluding shallowest weathering < 200 m)
    deep_sel = z_w >= max(200.0, float(np.percentile(z_w, 15)))
    ff = (freqs >= fband[0]) & (freqs <= fband[1])
    f_vec = freqs[ff]

    def fit_q_2d(spec_mat, t_vec):
        # Remove depth-mean amplitude at each depth and freq-mean spectrum across depths:
        # log|A(z, f)| - mean_f = c_z - pi * (t_z - mean_t) * f / Q + ref(f)
        # Centered twice (exact fixed-effects panel estimator eliminating source spectrum S(f) and geometric spreading G(z)!)
        L = np.log(np.maximum(spec_mat[:, ff], 1e-30))
        L_c = L - L.mean(axis=1, keepdims=True) - L.mean(axis=0, keepdims=True) + L.mean()
        t_c = t_vec - t_vec.mean()
        f_c = f_vec - f_vec.mean()
        X = -np.pi * np.outer(t_c, f_c)
        invq = float(np.sum(X * L_c) / np.sum(X ** 2))
        pred = invq * X
        r2_2d = 1.0 - float(np.sum((L_c - pred) ** 2)) / max(float(np.sum(L_c ** 2)), 1e-12)
        # Also shallow-third vs deep-third spectral ratio R2
        k = max(3, len(t_vec) // 3)
        P1 = np.mean(spec_mat[:k, ff] ** 2, axis=0)
        P2 = np.mean(spec_mat[-k:, ff] ** 2, axis=0)
        dt12 = float(np.mean(t_vec[-k:]) - np.mean(t_vec[:k]))
        lsr = 0.5 * np.log(np.maximum(P2, 1e-30) / np.maximum(P1, 1e-30))
        sl, ic = np.polyfit(f_vec, lsr, 1)
        r2_sr = 1.0 - float(np.sum((lsr - (sl * f_vec + ic)) ** 2)) / max(float(np.sum((lsr - np.mean(lsr)) ** 2)), 1e-12)
        invq_sr = -sl / (np.pi * dt12)
        # 8-block jackknife SE on invq*1000
        n_b = 8
        idx_blocks = np.array_split(np.arange(len(t_vec)), n_b)
        jk = []
        for b in range(n_b):
            keep_b = np.concatenate([idx_blocks[j] for j in range(n_b) if j != b])
            Lb = L[keep_b]
            Lb_c = Lb - Lb.mean(axis=1, keepdims=True) - Lb.mean(axis=0, keepdims=True) + Lb.mean()
            tb_c = t_vec[keep_b] - t_vec[keep_b].mean()
            Xb = -np.pi * np.outer(tb_c, f_c)
            jk.append(float(np.sum(Xb * Lb_c) / np.sum(Xb ** 2)) * 1000.0)
        jk = np.array(jk)
        se_jk = float(np.std(jk, ddof=0) * np.sqrt(n_b - 1))
        return {
            "invq1000_panel": round(invq * 1000.0, 3),
            "se_jk8_invq1000": round(se_jk, 3),
            "Q_panel": round(1.0 / invq, 1) if invq > 1e-6 else None,
            "r2_2d": round(r2_2d, 3),
            "invq1000_sr": round(invq_sr * 1000.0, 3),
            "Q_sr": round(1.0 / invq_sr, 1) if invq_sr > 1e-6 else None,
            "r2_sr": round(r2_sr, 3),
            "dt_1w_thirds_s": round(dt12, 3),
        }

    q_raw = fit_q_2d(specs_d[deep_sel], t_w[deep_sel])
    q_mon = None
    if has_mon:
        specs_m = np.array(specs_m)
        ratio_dm = specs_d / np.maximum(specs_m, 1e-12 * np.max(specs_m))
        q_mon = fit_q_2d(ratio_dm[deep_sel], t_w[deep_sel])

    amp_sl = float(np.polyfit(t_w[deep_sel], 20.0 * np.log10(np.maximum(pks_direct[deep_sel], 1e-30)), 1)[0])
    entry = {
        "n_valid_depth_levels": int(len(z_w)),
        "n_below_weathering": int(np.sum(deep_sel)),
        "depth_m_range": [round(float(z_w[0]), 1), round(float(z_w[-1]), 1)],
        "depth_m_eval_range": [round(float(z_w[deep_sel][0]), 1), round(float(z_w[deep_sel][-1]), 1)],
        "t_1w_range_s": [round(float(t_w[0]), 3), round(float(t_w[-1]), 3)],
        "v_avg_m_s": round(v_avg, 1),
        "r_depth_vs_t1w": round(r_zt, 4),
        "direct_amp_slope_db_s": round(amp_sl, 2),
        "passband_20db_hz": [round(f_lo, 1), round(f_hi, 1)],
        "fit_band_hz": fband,
        "q_downhole_only": q_raw,
        "q_monitor_normalized": q_mon,
    }
    results[tag] = entry
    print(f"  Depth={entry['depth_m_range']} m (eval {entry['depth_m_eval_range']} m, n={entry['n_below_weathering']}), "
          f"t1w={entry['t_1w_range_s']} s, Vavg={v_avg:.0f} m/s, r(z,t)={r_zt:.4f}, amp_sl={amp_sl:.1f} dB/s, PB={entry['passband_20db_hz']} Hz")
    print(f"  Q (downhole only, {fband} Hz): {q_raw}")
    if q_mon:
        print(f"  Q (monitor-norm,  {fband} Hz): {q_mon}")

OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nSaved verified VSP Q JSON:", OUT_JSON)
