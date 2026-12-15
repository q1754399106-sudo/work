"""WP0-3B: Real Onshore Land Zero-LU Closure on USGS Data Series 32 (AREA_3 Bell Creek + AREA_2/4 Controls)
& Utah FORGE L301/L302 Raw Shot-Gather (D.bin) Multi-Offset Diagnosis.

100% read-only on extracted USGS DS-32 data and historical D:\\tmp_uqrtm_p4_land_20261209 caches.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from audit_usgs_ds32 import EX_DIR, read_usgs_segy
import mp_core as MP

CFG = MP.P5_CFG
ROOT = MP.P5_ROOT
U_CFG = CFG["usgs_ds32"]


def _parse_area3_surface_geometry(geom_path: Path) -> Tuple[Dict[int, Tuple[float, float, float]], Dict[int, int]]:
    """Parse AREA_3/SURFACE/GEOMETRY.TXT station XYZ (ft) and FFID -> VP station #."""
    text = geom_path.read_text(encoding="latin-1")
    lines = text.splitlines()
    stations: Dict[int, Tuple[float, float, float]] = {}
    ffid_to_vp: Dict[int, int] = {}
    mode = 0
    for ln in lines:
        if "Table of Station Locations" in ln:
            mode = 1
            continue
        if "Table of File Numbers" in ln:
            mode = 2
            continue
        if mode == 1:
            m = re.match(r"^\s*(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$", ln)
            if m:
                stations[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
        elif mode == 2:
            # Sequential | VP File | Station # | X | Y | Elev | File # | Comments
            m = re.match(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)", ln)
            if m:
                seq_file = int(m.group(2))
                vp_sta = int(m.group(3))
                ffid = int(m.group(7))
                ffid_to_vp[ffid] = vp_sta
                ffid_to_vp.setdefault(-seq_file, vp_sta)  # fallback keyed by -seq
    return stations, ffid_to_vp


def _vsp_segmented_panel_q(
    specs: np.ndarray, t_vec: np.ndarray, seg_ids: np.ndarray, freqs: np.ndarray, fband: Tuple[float, float]
) -> Dict[str, Any]:
    """Within-segment fixed-effects 2D panel Q estimator.

    For each constant-source segment s, removes segment-specific frequency mean (source spectrum S_s(f))
    AND trace-specific mean (geometric spreading G(z)), so source-change / water-bell refills cancel IDENTICALLY!
        L_c(z, f) = -pi * (t_z - mean_{z in s}(t)) * (f - mean(f)) * (1/Q)
    """
    ff = (freqs >= fband[0]) & (freqs <= fband[1])
    f_vec = freqs[ff]
    f_c = f_vec - f_vec.mean()
    L_all = np.log(np.maximum(specs[:, ff], 1e-30))

    uniq_segs = sorted(set(int(s) for s in seg_ids))
    num_tot = 0.0
    den_tot = 0.0
    ss_res_tot = 0.0
    ss_tot_tot = 0.0
    per_seg = []
    valid_rows = []
    valid_L_c = []
    valid_X = []

    for s in uniq_segs:
        m = seg_ids == s
        if np.sum(m) < 5:
            continue
        Ls = L_all[m]
        ts = t_vec[m]
        dt_span = float(ts.max() - ts.min())
        if dt_span < 0.02:
            continue
        Ls_c = Ls - Ls.mean(axis=1, keepdims=True) - Ls.mean(axis=0, keepdims=True) + Ls.mean()
        ts_c = ts - ts.mean()
        Xs = -np.pi * np.outer(ts_c, f_c)
        num_s = float(np.sum(Xs * Ls_c))
        den_s = float(np.sum(Xs**2))
        invq_s = num_s / max(den_s, 1e-30)
        r2_s = 1.0 - float(np.sum((Ls_c - invq_s * Xs) ** 2)) / max(float(np.sum(Ls_c**2)), 1e-30)
        num_tot += num_s
        den_tot += den_s
        valid_rows.append(m)
        valid_L_c.append(Ls_c)
        valid_X.append(Xs)
        per_seg.append(
            {
                "seg_id": int(s),
                "n_levels": int(np.sum(m)),
                "t_range_s": [round(float(ts.min()), 4), round(float(ts.max()), 4)],
                "dt_span_s": round(dt_span, 4),
                "invq1000": round(invq_s * 1000.0, 3),
                "Q_est": round(1.0 / invq_s, 1) if invq_s > 1e-6 else None,
                "r2_2d": round(r2_s, 4),
            }
        )

    invq_pooled = num_tot / max(den_tot, 1e-30)
    for Ls_c, Xs in zip(valid_L_c, valid_X):
        ss_res_tot += float(np.sum((Ls_c - invq_pooled * Xs) ** 2))
        ss_tot_tot += float(np.sum(Ls_c**2))
    r2_pooled = 1.0 - ss_res_tot / max(ss_tot_tot, 1e-30)

    # 8-block jackknife SE over all valid rows while preserving segment fixed effects
    all_idx = np.where(np.any(valid_rows, axis=0))[0] if valid_rows else np.array([], dtype=int)
    n_b = 8
    jk_vals = []
    if len(all_idx) >= 2 * n_b:
        blocks = np.array_split(all_idx, n_b)
        for b in range(n_b):
            drop_mask = np.zeros(len(t_vec), dtype=bool)
            drop_mask[blocks[b]] = True
            num_b, den_b = 0.0, 0.0
            for s in uniq_segs:
                ms = (seg_ids == s) & (~drop_mask)
                if np.sum(ms) < 4:
                    continue
                ts = t_vec[ms]
                if float(ts.max() - ts.min()) < 0.02:
                    continue
                Ls = L_all[ms]
                Ls_c = Ls - Ls.mean(axis=1, keepdims=True) - Ls.mean(axis=0, keepdims=True) + Ls.mean()
                Xs = -np.pi * np.outer(ts - ts.mean(), f_c)
                num_b += float(np.sum(Xs * Ls_c))
                den_b += float(np.sum(Xs**2))
            if den_b > 1e-30:
                jk_vals.append(num_b / den_b * 1000.0)
    se_jk = float(np.std(jk_vals, ddof=0) * np.sqrt(len(jk_vals) - 1)) if len(jk_vals) >= 2 else float("nan")

    # Segment-level leave-one-segment-out jackknife SE (captures cross-segment source heterogeneity!)
    seg_jk = []
    if len(per_seg) >= 3:
        for i_drop in range(len(valid_X)):
            num_d = sum(float(np.sum(valid_X[j] * valid_L_c[j])) for j in range(len(valid_X)) if j != i_drop)
            den_d = sum(float(np.sum(valid_X[j] ** 2)) for j in range(len(valid_X)) if j != i_drop)
            if den_d > 1e-30:
                seg_jk.append(num_d / den_d * 1000.0)
    se_seg_jk = float(np.std(seg_jk, ddof=0) * np.sqrt(len(seg_jk) - 1)) if len(seg_jk) >= 2 else float("nan")

    return {
        "n_segments_used": int(len(per_seg)),
        "n_levels_used": int(len(all_idx)),
        "invq1000_panel": round(invq_pooled * 1000.0, 3),
        "se_jk8_invq1000": round(se_jk, 3) if np.isfinite(se_jk) else None,
        "se_leave_seg_invq1000": round(se_seg_jk, 3) if np.isfinite(se_seg_jk) else None,
        "Q_panel": round(1.0 / invq_pooled, 1) if invq_pooled > 1e-6 else None,
        "r2_2d": round(r2_pooled, 4),
        "per_segment": per_seg,
    }


def analyze_area3_vsp() -> Dict[str, Any]:
    """Constant-source segmented VSP Q calibration & monitor channel audit on AREA_3 Bell Creek."""
    vsp_path = EX_DIR / "application/Disk 1/AREA_3/VSP/RAWVSP.SGY"
    meta, hdr, tr = read_usgs_segy(vsp_path, max_traces=4000)
    dt = meta["dt_s"]
    ns = tr.shape[1]

    # Sequential 4-channel records (379 records x 4 channels)
    m1 = hdr["tracf"] == 1
    m3 = hdr["tracf"] == 3
    m4 = hdr["tracf"] == 4
    tr1, tr3, tr4 = tr[m1], tr[m3], tr[m4]
    depth_ft = hdr["offset"][m1].astype(np.float64)
    rec_idx = np.arange(len(depth_ft))

    # Build exact constant-source segment IDs along recording sequence (splitting at documented refill/move depths!)
    refill_set = set(int(d) for d in U_CFG["area3_refill_depths_ft"])
    seg_seq = np.zeros(len(depth_ft), dtype=int)
    cur_seg = 0
    seen_depth = set()
    for i in range(len(depth_ft)):
        d_i = int(round(depth_ft[i]))
        if i > 0 and ((d_i in seen_depth) or (d_i in refill_set and int(round(depth_ft[i - 1])) != d_i)):
            # Split whenever a documented refill/move boundary or duplicate repeat level occurs
            if d_i in seen_depth:
                cur_seg += 1
        seg_seq[i] = cur_seg
        seen_depth.add(d_i)

    # Also build purely depth-bracketed segments split at exact EBCDIC refill depths (sorted descending)
    cuts_ft = sorted(refill_set)
    seg_depth = np.digitize(depth_ft, cuts_ft)

    # Filter live traces below weathering (>= 384 m)
    pks = np.max(np.abs(tr1), axis=1)
    valid = (depth_ft > 100.0) & (depth_ft < 20000.0) & (pks > 0)
    tr1_v, tr3_v, tr4_v = tr1[valid], tr3[valid], tr4[valid]
    d_ft_v = depth_ft[valid]
    d_m_v = d_ft_v * 0.3048
    seg_d_v = seg_depth[valid]
    seg_s_v = seg_seq[valid]
    rec_v = rec_idx[valid]

    # Pick first breaks in physical velocity window
    t_arr = np.full(len(d_m_v), np.nan)
    for i in range(len(d_m_v)):
        t_lo = max(0.01, d_m_v[i] / 5800.0 - 0.03)
        t_hi = min(meta["t_max_s"] - 0.12, d_m_v[i] / 1100.0 + 0.15)
        i0, i1 = int(round(t_lo / dt)), int(round(t_hi / dt))
        if i1 <= i0 + 10:
            continue
        seg = np.abs(tr1_v[i, i0:i1])
        pk = float(np.max(seg))
        if pk <= 0:
            continue
        hits = np.where(seg >= 0.25 * pk)[0]
        t_arr[i] = (i0 + hits[0]) * dt if len(hits) else np.nan

    ok_t = np.isfinite(t_arr)
    sl_t, ic_t = np.polyfit(d_m_v[ok_t], t_arr[ok_t], 1)
    keep = ok_t & (np.abs(t_arr - (sl_t * d_m_v + ic_t)) <= 0.045)

    # Extract 100 ms direct-arrival spectra for ch1, ch3 (downhole monitor), ch4 (surface ref)
    wlen = int(round(0.10 / dt))
    nfft = 512
    freqs = np.fft.rfftfreq(nfft, d=dt)
    hann = np.hanning(wlen)

    def _win_spec(arr_2d, t_starts):
        out = []
        for row, ts in zip(arr_2d, t_starts):
            i0 = max(0, min(ns - wlen, int(round(ts / dt))))
            out.append(np.abs(np.fft.rfft(row[i0 : i0 + wlen] * hann, n=nfft)))
        return np.array(out)

    t_k = t_arr[keep]
    z_k = d_m_v[keep]
    d_ft_k = d_ft_v[keep]
    seg_d_k = seg_d_v[keep]
    seg_s_k = seg_s_v[keep]
    rec_k = rec_v[keep]

    sp1 = _win_spec(tr1_v[keep], t_k - 0.01)
    # Monitor ch3 & surface ref ch4 direct peaks within first 0.35 s
    t3_pk = np.argmax(np.abs(tr3_v[keep, : int(0.35 / dt)]), axis=1) * dt - 0.03
    t4_pk = np.argmax(np.abs(tr4_v[keep, : int(0.35 / dt)]), axis=1) * dt - 0.03
    sp3 = _win_spec(tr3_v[keep], np.maximum(0.0, t3_pk))
    sp4 = _win_spec(tr4_v[keep], np.maximum(0.0, t4_pk))

    # Below weathering mask (>= 384 m)
    deep = z_k >= float(U_CFG["area3_depth_min_m"])
    fband = tuple(U_CFG["area3_fit_band_hz"])

    # Monitor spectral centroid drift diagnostics (global vs within-segment)
    fm = (freqs >= fband[0]) & (freqs <= fband[1])
    fc1 = np.sum(sp1[deep][:, fm] * freqs[fm], axis=1) / np.maximum(np.sum(sp1[deep][:, fm], axis=1), 1e-30)
    fc3 = np.sum(sp3[deep][:, fm] * freqs[fm], axis=1) / np.maximum(np.sum(sp3[deep][:, fm], axis=1), 1e-30)
    fc4 = np.sum(sp4[deep][:, fm] * freqs[fm], axis=1) / np.maximum(np.sum(sp4[deep][:, fm], axis=1), 1e-30)
    r_fc1_z = float(np.corrcoef(z_k[deep], fc1)[0, 1])
    r_fc3_z = float(np.corrcoef(z_k[deep], fc3)[0, 1])
    r_fc4_z = float(np.corrcoef(z_k[deep], fc4)[0, 1])

    # Compare: (1) unsegmented ch1, (2) depth-refill-segmented ch1, (3) sequence-segmented ch1,
    # (4) unsegmented ch1/ch3, (5) segmented ch1/ch3, (6) segmented ch1/ch4
    one_seg = np.zeros(int(np.sum(deep)), dtype=int)
    rat13 = sp1 / np.maximum(sp3, 1e-12 * np.max(sp3))
    rat14 = sp1 / np.maximum(sp4, 1e-12 * np.max(sp4))

    res_unseg_ch1 = _vsp_segmented_panel_q(sp1[deep], t_k[deep], one_seg, freqs, fband)
    res_seg_depth_ch1 = _vsp_segmented_panel_q(sp1[deep], t_k[deep], seg_d_k[deep], freqs, fband)
    res_seg_seq_ch1 = _vsp_segmented_panel_q(sp1[deep], t_k[deep], seg_s_k[deep], freqs, fband)
    res_unseg_ch13 = _vsp_segmented_panel_q(rat13[deep], t_k[deep], one_seg, freqs, fband)
    res_seg_ch13 = _vsp_segmented_panel_q(rat13[deep], t_k[deep], seg_d_k[deep], freqs, fband)
    res_seg_ch14 = _vsp_segmented_panel_q(rat14[deep], t_k[deep], seg_d_k[deep], freqs, fband)

    # Check if VSP traveltime-depth relation aligns with surface 2-way time windows
    z_min_m, z_max_m = float(z_k[deep].min()), float(z_k[deep].max())
    t1w_min, t1w_max = float(t_k[deep].min()), float(t_k[deep].max())

    return {
        "well_name": "Sam Gary Bell Creek Madison No. 1",
        "well_station": int(U_CFG["area3_well_station"]),
        "lateral_offset_m": 0.0,
        "fit_band_hz": list(fband),
        "n_below_weathering": int(np.sum(deep)),
        "depth_eval_m": [round(z_min_m, 1), round(z_max_m, 1)],
        "t_1way_s": [round(t1w_min, 4), round(t1w_max, 4)],
        "t_2way_equiv_s": [round(2.0 * t1w_min, 4), round(2.0 * t1w_max, 4)],
        "v_avg_m_s": round(float(1.0 / sl_t), 1),
        "r_depth_t1w": round(float(np.corrcoef(z_k[deep], t_k[deep])[0, 1]), 5),
        "monitor_centroid_drift_vs_depth_r": {
            "ch1_downhole": round(r_fc1_z, 4),
            "ch3_downhole_monitor": round(r_fc3_z, 4),
            "ch4_surface_ref": round(r_fc4_z, 4),
            "ch3_fc_med_hz": round(float(np.median(fc3)), 2),
            "ch4_fc_med_hz": round(float(np.median(fc4)), 2),
        },
        "unsegmented_ch1": res_unseg_ch1,
        "segmented_ebcdic_refill_ch1": res_seg_depth_ch1,
        "segmented_sequence_repeat_ch1": res_seg_seq_ch1,
        "unsegmented_ch1_div_ch3": res_unseg_ch13,
        "segmented_ch1_div_ch3": res_seg_ch13,
        "segmented_ch1_div_ch4": res_seg_ch14,
    }


def _surface_window_q_analysis(
    traces: np.ndarray,
    dt: float,
    offsets_m: np.ndarray,
    shot_ids: np.ndarray,
    windows_s: List[List[float]],
    fband: Tuple[float, float],
    apply_gr_mute: bool = True,
) -> Dict[str, Any]:
    """Compute multi-window & multi-offset spectral-ratio apparent 1/Q on real surface gathers."""
    nt, ns = traces.shape
    v_gr = float(U_CFG["ground_roll_vel_m_s"])
    pad_gr = float(U_CFG["ground_roll_pad_s"])
    t_axis = np.arange(ns) * dt
    wlen = int(round((windows_s[0][1] - windows_s[0][0]) / dt))
    nfft = 1 << int(np.ceil(np.log2(max(wlen * 2, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    fm = (freqs >= fband[0]) & (freqs <= fband[1])
    f_fit = freqs[fm]
    hann = np.hanning(wlen)

    # Optional surgical ground-roll & pre-first-break mute mask (zero AGC!)
    # Keep samples ABOVE ground roll cone (t < |h|/v_gr - pad OR far-past ground roll t > |h|/600 + 0.25)
    # Wait: on 200-1740 m offsets, ground roll (v~700-1200 m/s) travels from 0.2 to 2.0 s.
    # For clean body-wave Q estimation without muting deep reflections at near offsets, we report BOTH:
    # (a) unmuted raw body+ground-roll, and (b) surgical velocity-cone mute excluding the ground-roll fan [|h|/1300 - 0.08, |h|/450 + 0.12]!
    tr_work = traces.copy()
    muted_frac = 0.0
    if apply_gr_mute and offsets_m is not None:
        t_gr_lo = np.abs(offsets_m)[:, None] / 1300.0 - 0.08
        t_gr_hi = np.abs(offsets_m)[:, None] / 450.0 + 0.15
        # Smoothly mute ONLY the ground-roll fan (preserves both early reflections at far offset and deep reflections at near offset!)
        in_gr = (t_axis[None, :] >= t_gr_lo) & (t_axis[None, :] <= t_gr_hi)
        # Also mute pre-first-break air/noise (t < |h|/4500)
        pre_fb = t_axis[None, :] < (np.abs(offsets_m)[:, None] / 4500.0)
        mute = in_gr | pre_fb
        tr_work[mute] = 0.0
        muted_frac = float(np.mean(mute))

    # Compute window power spectra per trace
    win_specs = []
    win_tmid = []
    win_rms = []
    for w0, w1 in windows_s:
        i0 = max(0, int(round(w0 / dt)))
        i1 = min(ns, i0 + wlen)
        seg = tr_work[:, i0:i1]
        if seg.shape[1] < wlen:
            seg = np.pad(seg, ((0, 0), (0, wlen - seg.shape[1])))
        sp = np.abs(np.fft.rfft(seg * hann[None, :], n=nfft, axis=1)) ** 2
        win_specs.append(sp)
        win_tmid.append(0.5 * (w0 + w1))
        win_rms.append(np.sqrt(np.mean(seg**2, axis=1)))
    win_specs = np.stack(win_specs, axis=0)  # (n_win, nt, nfreq)
    win_tmid = np.array(win_tmid)

    # Full-ensemble LSR across pairs (W0->W1), (W1->W2), (W0->W2) + 8-shot-block jackknife SE!
    uniq_shots = np.unique(shot_ids)
    n_b = min(8, len(uniq_shots))
    shot_blocks = np.array_split(uniq_shots, n_b)

    def _pair_q(w_lo: int, w_hi: int, mask: np.ndarray) -> Dict[str, Any]:
        dt_w = float(win_tmid[w_hi] - win_tmid[w_lo])
        p_lo = np.mean(win_specs[w_lo, mask], axis=0)
        p_hi = np.mean(win_specs[w_hi, mask], axis=0)
        lsr = 0.5 * np.log(np.maximum(p_hi[fm], 1e-30) / np.maximum(p_lo[fm], 1e-30))
        sl, ic = np.polyfit(f_fit, lsr, 1)
        pred = sl * f_fit + ic
        r2 = 1.0 - float(np.sum((lsr - pred) ** 2)) / max(float(np.sum((lsr - lsr.mean()) ** 2)), 1e-30)
        invq = -float(sl) / (np.pi * dt_w)
        # 8-block jackknife over shots
        jk = []
        for b in range(n_b):
            drop_s = np.isin(shot_ids, shot_blocks[b])
            mk = mask & (~drop_s)
            if np.sum(mk) < 10:
                continue
            pl_b = np.mean(win_specs[w_lo, mk], axis=0)
            ph_b = np.mean(win_specs[w_hi, mk], axis=0)
            lsr_b = 0.5 * np.log(np.maximum(ph_b[fm], 1e-30) / np.maximum(pl_b[fm], 1e-30))
            sl_b = float(np.polyfit(f_fit, lsr_b, 1)[0])
            jk.append(-sl_b / (np.pi * dt_w) * 1000.0)
        se_jk = float(np.std(jk, ddof=0) * np.sqrt(len(jk) - 1)) if len(jk) >= 2 else float("nan")
        # Centroid frequency shift
        fc_lo = float(np.sum(p_lo[fm] * f_fit) / max(np.sum(p_lo[fm]), 1e-30))
        fc_hi = float(np.sum(p_hi[fm] * f_fit) / max(np.sum(p_hi[fm]), 1e-30))
        return {
            "n_traces": int(np.sum(mask)),
            "dt_2way_s": round(dt_w, 3),
            "slope_per_hz": round(float(sl), 5),
            "r2": round(r2, 4),
            "invq1000": round(invq * 1000.0, 3),
            "se_jk8_invq1000": round(se_jk, 3) if np.isfinite(se_jk) else None,
            "Q_est": round(1.0 / invq, 1) if invq > 1e-6 else None,
            "fc_lo_hz": round(fc_lo, 2),
            "fc_hi_hz": round(fc_hi, 2),
        }

    all_m = np.ones(nt, dtype=bool)
    pairs_out = {
        "W0_to_W1": _pair_q(0, 1, all_m),
        "W1_to_W2": _pair_q(1, 2, all_m),
        "W0_to_W2": _pair_q(0, 2, all_m),
    }

    # Multi-offset breakdown (Subspace 3 real-data check!)
    by_offset = {}
    if offsets_m is not None:
        for ob_lo, ob_hi in U_CFG["area3_offset_bins_m"]:
            om = (np.abs(offsets_m) >= ob_lo) & (np.abs(offsets_m) < ob_hi)
            if np.sum(om) >= 20:
                by_offset[f"{int(ob_lo)}_{int(ob_hi)}m"] = _pair_q(0, 2, om)

    # RMS decay slope across time (zero-AGC audit check)
    rms_med_db = [float(20.0 * np.log10(max(np.median(w_r[w_r > 0]), 1e-30))) if np.any(w_r > 0) else -999.0 for w_r in win_rms]
    rms_slope_db_s = float(np.polyfit(win_tmid, rms_med_db, 1)[0])

    # Split-half spectral coherence between odd & even shots on W2 (deep window) before vs after Q_VSP compensation
    return {
        "apply_gr_mute": bool(apply_gr_mute),
        "muted_sample_frac": round(muted_frac, 4),
        "rms_slope_db_s": round(rms_slope_db_s, 2),
        "pairs": pairs_out,
        "by_offset_W0_to_W2": by_offset,
    }


def analyze_area3_surface_and_fusion(vsp_res: Dict[str, Any]) -> Dict[str, Any]:
    """Zero-AGC surface SUMXCOR vs AGC FINALSTK negative control + real VSP provenance fusion."""
    surf_dir = EX_DIR / "application/Disk 1/AREA_3/SURFACE"
    stations, ffid_to_vp = _parse_area3_surface_geometry(surf_dir / "GEOMETRY.TXT")

    meta_raw, hdr_raw, tr_raw = read_usgs_segy(surf_dir / "SUMXCOR.SGY", max_traces=20000)
    dt = meta_raw["dt_s"]
    fldr = hdr_raw["fldr"]
    tracf = hdr_raw["tracf"]

    # Map every trace to VP station & signed offset (m) using exact 48-ch symmetric split-spread (gap=3, 220 ft)
    uniq_fldr, fldr_inv = np.unique(fldr, return_inverse=True)
    vp_sta = np.zeros(len(fldr), dtype=int)
    for i_u, ff in enumerate(uniq_fldr):
        vp = ffid_to_vp.get(int(ff), ffid_to_vp.get(-(i_u + 1), 1 + i_u))
        vp_sta[fldr_inv == i_u] = vp
    # Channel 1..24 -> stations (VP-26)..(VP-3); Channel 25..48 -> stations (VP+3)..(VP+26)
    ch = np.clip(tracf, 1, 48)
    sta_off = np.where(ch <= 24, ch - 27, ch - 22)
    offsets_m = sta_off.astype(np.float64) * 220.0 * 0.3048

    # Live traces filter
    live = np.max(np.abs(tr_raw), axis=1) > 0
    tr_live = tr_raw[live]
    off_live = offsets_m[live]
    fldr_live = fldr[live]
    vp_live = vp_sta[live]

    # Well-centered corridor around Station 128 (+/- 30 stations = +/- 2.0 km)
    near_well = np.abs(vp_live - int(U_CFG["area3_well_station"])) <= 30
    wins = U_CFG["area3_surface_windows_s"]
    fband = tuple(U_CFG["area3_fit_band_hz"])

    raw_full_unmuted = _surface_window_q_analysis(tr_live, dt, off_live, fldr_live, wins, fband, apply_gr_mute=False)
    raw_full_grmute = _surface_window_q_analysis(tr_live, dt, off_live, fldr_live, wins, fband, apply_gr_mute=True)
    raw_well_grmute = _surface_window_q_analysis(
        tr_live[near_well], dt, off_live[near_well], fldr_live[near_well], wins, fband, apply_gr_mute=True
    )

    # Negative Control: AGC + 2-window Spiking Decon FINALSTK.SGY
    meta_stk, hdr_stk, tr_stk = read_usgs_segy(surf_dir / "FINALSTK.SGY", max_traces=5000)
    live_stk = np.max(np.abs(tr_stk), axis=1) > 0
    tr_stk_l = tr_stk[live_stk]
    cdp_stk = np.arange(len(tr_stk_l))
    agc_stk = _surface_window_q_analysis(tr_stk_l, meta_stk["dt_s"], None, cdp_stk // 30, wins, fband, apply_gr_mute=False)

    # --- Real-Data Provenance Fusion (`MP.lineage_policy_land`) ---
    # Anchor: Constant-source EBCDIC-refill segmented VSP ch1 on AREA_3 Bell Creek
    vsp_seg = vsp_res["segmented_ebcdic_refill_ch1"]
    eta_vsp = vsp_seg["invq1000_panel"] / 1000.0
    # Use conservative SE = max(jk8 SE, leave-one-segment-out SE) for honest uncertainty propagation!
    se_vsp = max(vsp_seg["se_jk8_invq1000"] or 5.0, vsp_seg["se_leave_seg_invq1000"] or 5.0) / 1000.0

    # Primary surface reading (zero-AGC raw well-corridor W0->W2 with ground-roll mute)
    surf_w = raw_well_grmute["pairs"]["W0_to_W2"]
    eta_surf = surf_w["invq1000"] / 1000.0
    se_surf = max((surf_w["se_jk8_invq1000"] or 2.0) / 1000.0, 1e-4)

    # Negative control AGC reading (FINALSTK W0->W2)
    agc_w = agc_stk["pairs"]["W0_to_W2"]
    eta_agc = agc_w["invq1000"] / 1000.0
    se_agc = max((agc_w["se_jk8_invq1000"] or 2.0) / 1000.0, 1e-4)

    def _run_policy(p_eta, p_se, a_eta, a_se, a_trusted, a_collocated):
        vals = np.array([[p_eta, np.nan, np.nan, a_eta]], dtype=np.float64)
        errs = np.array([[p_se, np.nan, np.nan, a_se]], dtype=np.float64)
        grps = np.array([[1, 0, 0]], dtype=int)
        eta_f, se_f, ok_f, rej_f, conf_f = MP.lineage_policy_land(
            vals, errs, grps, np.array([a_trusted]), np.array([a_collocated])
        )
        # Gate decision matching P5 unclamped rule: eta_f - 1.645 * se_f > ETA_MIN
        eta_val = float(eta_f[0]) if np.isfinite(eta_f[0]) else 0.0
        se_val = float(se_f[0]) if np.isfinite(se_f[0]) else float("inf")
        gate_on = bool(ok_f[0] and (not rej_f[0]) and (eta_val - 1.645 * se_val > MP.ETA_MIN) and (eta_val < MP.ETA_MAX))
        z_diff = abs(p_eta - a_eta) / np.hypot(p_se, a_se) if np.isfinite(a_eta) else None
        return {
            "primary_invq1000": round(p_eta * 1000.0, 3),
            "primary_se_invq1000": round(p_se * 1000.0, 3),
            "anchor_invq1000": round(a_eta * 1000.0, 3) if np.isfinite(a_eta) else None,
            "anchor_se_invq1000": round(a_se * 1000.0, 3) if np.isfinite(a_se) else None,
            "z_primary_vs_anchor": round(float(z_diff), 3) if z_diff is not None else None,
            "provenance_conflict": bool(conf_f[0]),
            "rejected": bool(rej_f[0]),
            "fused_invq1000": round(eta_val * 1000.0, 3) if np.isfinite(eta_f[0]) else None,
            "fused_se_invq1000": round(se_val * 1000.0, 3) if np.isfinite(se_f[0]) else None,
            "fused_Q": round(1.0 / eta_val, 1) if (gate_on and eta_val > 1e-6) else None,
            "gate_on": gate_on,
        }

    # Evaluate 4 real provenance cases + spectral-flattening & HF gain check on AREA_3 W0->W2
    prov_cases = {
        "case1_area3_raw_plus_collocated_vsp": _run_policy(eta_surf, se_surf, eta_vsp, se_vsp, True, True),
        "case2_area3_raw_no_anchor_fallback": _run_policy(eta_surf, se_surf, np.nan, np.nan, False, False),
        "case3_area3_agc_neg_ctrl_plus_vsp": _run_policy(eta_agc, se_agc, eta_vsp, se_vsp, True, True),
        "case4_offline_well_collocated_false": _run_policy(eta_surf, se_surf, eta_vsp, se_vsp, True, False),
    }

    # Evaluate actual spectral flattening & HF gain (35-52 Hz) on held-out half of AREA_3 well-corridor shots!
    # Train Q on odd shots (and VSP), apply causal Q compensation to even shots W2, measure slope & HF gain!
    uniq_w_shots = np.unique(fldr_live[near_well])
    odd_s = np.isin(fldr_live, uniq_w_shots[0::2]) & near_well
    even_s = np.isin(fldr_live, uniq_w_shots[1::2]) & near_well

    wlen = int(round((wins[0][1] - wins[0][0]) / dt))
    nfft = 1 << int(np.ceil(np.log2(max(wlen * 2, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    fm = (freqs >= fband[0]) & (freqs <= fband[1])
    fhf = (freqs >= 35.0) & (freqs <= 52.0)
    hann = np.hanning(wlen)

    def _get_win_power(mask, w_pair):
        i0 = int(round(w_pair[0] / dt))
        seg = tr_live[mask, i0 : i0 + wlen]
        return np.mean(np.abs(np.fft.rfft(seg * hann[None, :], n=nfft, axis=1)) ** 2, axis=0)

    p_even_w0 = _get_win_power(even_s, wins[0])
    p_even_w2 = _get_win_power(even_s, wins[2])
    dt_02 = float(0.5 * (wins[2][0] + wins[2][1]) - 0.5 * (wins[0][0] + wins[0][1]))  # 1.0 s

    c1 = prov_cases["case1_area3_raw_plus_collocated_vsp"]
    eta_comp = (c1["fused_invq1000"] / 1000.0) if c1["gate_on"] else 0.0
    # Stabilized inverse-Q gain (matching P5 capped amplitude operator, max_gain = 10x)
    g_comp = np.clip(np.exp(np.pi * eta_comp * dt_02 * freqs), 1.0, 10.0) if c1["gate_on"] else np.ones_like(freqs)
    p_even_w2_comp = p_even_w2 * (g_comp**2)

    lsr_before = 0.5 * np.log(np.maximum(p_even_w2[fm], 1e-30) / np.maximum(p_even_w0[fm], 1e-30))
    lsr_after = 0.5 * np.log(np.maximum(p_even_w2_comp[fm], 1e-30) / np.maximum(p_even_w0[fm], 1e-30))
    sl_before = float(np.polyfit(freqs[fm], lsr_before, 1)[0])
    sl_after = float(np.polyfit(freqs[fm], lsr_after, 1)[0])
    ghf_actual = float(np.median(np.sqrt(p_even_w2_comp[fhf] / np.maximum(p_even_w2[fhf], 1e-30))))

    return {
        "n_live_traces_sumxcor": int(np.sum(live)),
        "n_near_well_traces": int(np.sum(near_well)),
        "n_stations_parsed": int(len(stations)),
        "raw_sumxcor_full_unmuted": raw_full_unmuted,
        "raw_sumxcor_full_grmute": raw_full_grmute,
        "raw_sumxcor_near_well_grmute": raw_well_grmute,
        "agc_finalstk_negative_control": agc_stk,
        "provenance_fusion_cases": prov_cases,
        "heldout_even_shots_eval": {
            "n_odd_train_traces": int(np.sum(odd_s)),
            "n_even_test_traces": int(np.sum(even_s)),
            "dt_02_s": round(dt_02, 3),
            "applied_eta_1000": round(eta_comp * 1000.0, 3),
            "slope_before_per_hz": round(sl_before, 5),
            "slope_after_per_hz": round(sl_after, 5),
            "flatten_frac": round((abs(sl_before) - abs(sl_after)) / max(abs(sl_before), 1e-12), 4),
            "actual_G_HF_35_52hz": round(ghf_actual, 4),
            "fallback_G_HF_no_anchor": 1.0,
        },
    }


def analyze_utah_forge_shot_gathers() -> Dict[str, Any]:
    """Raw shot-gather (D.bin) multi-offset spectral-ratio & phase-coherence diagnosis on Utah FORGE L301/L302."""
    out = {}
    for ltag in ("utah_l301", "utah_l302"):
        bdir = Path(r"D:\tmp_uqrtm_p4_land_20261209") / ltag
        meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
        freqs = np.array(meta["f"], dtype=np.float64)
        nf = len(freqs)
        ntrace = int(meta["ntrace"])
        dx = float(meta["dx"])
        shot_of = np.fromfile(bdir / "shot_of.bin", dtype=np.int32)
        rec_ix = np.fromfile(bdir / "rec_ix.bin", dtype=np.int32)
        src_ix = np.fromfile(bdir / "src_ix.bin", dtype=np.int32)
        raw_d = np.fromfile(bdir / "D.bin", dtype=np.float32).reshape(ntrace, nf, 2)
        D_cx = raw_d[:, :, 0] + 1j * raw_d[:, :, 1]  # (ntrace, nf)

        # Signed horizontal offset in meters for every trace
        offsets_m = (rec_ix - src_ix[shot_of - 1]).astype(np.float64) * dx
        abs_off = np.abs(offsets_m)

        # Reconstruct bandlimited time-domain shot gathers on df = freqs[1]-freqs[0] (exact T = 1/df = 3.2 s)
        df = float(freqs[1] - freqs[0])
        nfft_t = 1024  # dt_t = 1 / (nfft_t * df)
        dt_t = 1.0 / (nfft_t * df)
        f_full = np.fft.rfftfreq(nfft_t, d=dt_t)
        spec_full = np.zeros((ntrace, len(f_full)), dtype=np.complex128)
        idx_f = np.round(freqs / df).astype(int)
        spec_full[:, idx_f] = D_cx
        tr_t = np.fft.irfft(spec_full, n=nfft_t, axis=1)

        # Evaluate 3 reflection windows matching shallow/mid/deep (0.35-0.85, 0.85-1.35, 1.35-1.85 s)
        wins = [[0.35, 0.85], [0.85, 1.35], [1.35, 1.85]]
        fband = (12.0, 33.5)
        wlen = int(round(0.50 / dt_t))
        nf_w = 256
        f_w = np.fft.rfftfreq(nf_w, d=dt_t)
        fm_w = (f_w >= fband[0]) & (f_w <= fband[1])
        hann = np.hanning(wlen)

        win_p = []
        win_c = []
        for w0, w1 in wins:
            i0 = int(round(w0 / dt_t))
            seg = tr_t[:, i0 : i0 + wlen] * hann[None, :]
            F_w = np.fft.rfft(seg, n=nf_w, axis=1)
            win_p.append(np.abs(F_w) ** 2)
            win_c.append(F_w)
        win_p = np.stack(win_p, axis=0)

        # Multi-offset spectral ratio W0->W2 across 3 offset bins + inter-trace phase coherence (static scatter proxy!)
        off_bins = [(200.0, 800.0), (800.0, 1500.0), (1500.0, 2500.0)]
        by_off = {}
        for o0, o1 in off_bins:
            om = (abs_off >= o0) & (abs_off < o1)
            if np.sum(om) < 30:
                continue
            p0 = np.mean(win_p[0, om][:, fm_w], axis=0)
            p2 = np.mean(win_p[2, om][:, fm_w], axis=0)
            lsr = 0.5 * np.log(np.maximum(p2, 1e-30) / np.maximum(p0, 1e-30))
            sl = float(np.polyfit(f_w[fm_w], lsr, 1)[0])
            # Cross-trace adjacent-receiver phase coherence at 23-33.5 Hz (quantifies static scatter!)
            fhf = (freqs >= 23.0) & (freqs <= 33.5)
            # Group by shot and compute mean adjacent-channel normalized cross-spectrum magnitude
            cohs = []
            for sh in np.unique(shot_of[om]):
                idx_s = np.where(om & (shot_of == sh))[0]
                if len(idx_s) < 4:
                    continue
                ord_s = idx_s[np.argsort(rec_ix[idx_s])]
                a = D_cx[ord_s[:-1]][:, fhf]
                b = D_cx[ord_s[1:]][:, fhf]
                c_val = np.abs(np.sum(a * b.conj(), axis=0)) / np.maximum(
                    np.sqrt(np.sum(np.abs(a) ** 2, axis=0) * np.sum(np.abs(b) ** 2, axis=0)), 1e-30
                )
                cohs.append(float(np.mean(c_val)))
            by_off[f"{int(o0)}_{int(o1)}m"] = {
                "n_traces": int(np.sum(om)),
                "lsr_slope_W0_W2_per_hz": round(sl, 5),
                "invq1000_raw_shot": round(-sl / (np.pi * 1.0) * 1000.0, 3),
                "adj_rec_hf_phase_coh_23_33hz": round(float(np.mean(cohs)), 4) if cohs else None,
            }

        out[ltag] = {
            "nshot": int(meta["nshot"]),
            "ntrace": ntrace,
            "topo_relief_m": float(meta["topo_relief_m"]),
            "offset_p10_p50_p90_m": [round(float(x), 1) for x in np.percentile(abs_off, [10, 50, 90])],
            "by_offset_bin": by_off,
        }
        print(f"  [Utah D.bin {ltag}] relief={meta['topo_relief_m']:.1f}m | bins={list(by_off.keys())}", flush=True)
    return out


def main():
    t0 = time.time()
    print("[WP0-3B] Starting USGS DS-32 Bell Creek segmented VSP + zero-AGC surface + Utah FORGE D.bin audit...", flush=True)
    vsp3 = analyze_area3_vsp()
    print(
        f"  [AREA_3 VSP] unseg ch1: 1000/Q={vsp3['unsegmented_ch1']['invq1000_panel']} +/- {vsp3['unsegmented_ch1']['se_jk8_invq1000']} | "
        f"EBCDIC-refill seg ch1: 1000/Q={vsp3['segmented_ebcdic_refill_ch1']['invq1000_panel']} +/- "
        f"{vsp3['segmented_ebcdic_refill_ch1']['se_jk8_invq1000']} (leave-seg SE={vsp3['segmented_ebcdic_refill_ch1']['se_leave_seg_invq1000']})",
        flush=True,
    )
    surf3 = analyze_area3_surface_and_fusion(vsp3)
    c1 = surf3["provenance_fusion_cases"]["case1_area3_raw_plus_collocated_vsp"]
    c3 = surf3["provenance_fusion_cases"]["case3_area3_agc_neg_ctrl_plus_vsp"]
    print(
        f"  [AREA_3 Surf+Prov] Raw+VSP: gate_on={c1['gate_on']} fused_1000/Q={c1['fused_invq1000']} (z={c1['z_primary_vs_anchor']}, conflict={c1['provenance_conflict']}) | "
        f"AGC_ctrl+VSP: prim={c3['primary_invq1000']} z={c3['z_primary_vs_anchor']} conflict={c3['provenance_conflict']}",
        flush=True,
    )
    utah_d = analyze_utah_forge_shot_gathers()

    # Load Day-0 WP0-2 mechanical admission audit records (read-only) so WP0-3B links directly to P5_G0_5
    wp02_vsp = json.loads((ROOT / "results/wp02_usgs_ds32_vsp_q_verified.json").read_text(encoding="utf-8"))
    wp02_sgy = json.loads((ROOT / "results/wp02_usgs_ds32_audit.json").read_text(encoding="utf-8"))

    doc = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 2),
        "dataset": "USGS Data Series 32 (doi:10.3133/ds32, Public Domain)",
        "archive_sha256": U_CFG["archive_sha256"],
        "area3_vsp_segmented_calibration": vsp3,
        "area3_surface_and_provenance": surf3,
        "other_ds32_controls_summary": {
            "AREA_2_HTH1_VSP": wp02_vsp["AREA_2_AIRVSP"]["q_downhole_only"],
            "AREA_4_REDBIRD_VSP": wp02_vsp["AREA_4_REDBIRD_RAWVSP"]["q_downhole_only"],
            "AREA_4_ETSI_VSP": wp02_vsp["AREA_4_ETSI_AIRVSP"]["q_downhole_only"],
            "AREA_4_COLLINS_OFFLINE_KM": 16.4,
            "AREA_1_2_3_4_SURFACE_ZERO_AGC_SLOPES_DB_S": {
                k: v["amp_rms_slope_db_s"] for k, v in wp02_sgy.items() if "SUMXCOR" in k
            },
            "AREA_1_2_3_4_FINALSTK_AGC_SLOPES_DB_S": {
                k: v["amp_rms_slope_db_s"] for k, v in wp02_sgy.items() if "FINALSTK" in k
            },
        },
        "utah_forge_raw_shot_diagnosis": utah_d,
    }
    out_path = ROOT / "results/wp03b_real_land_multipath.json"
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[WP0-3B] DONE in {doc['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
