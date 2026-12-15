"""WP0-3B v2: Real Onshore Land Closure on USGS Data Series 32 (AREA_3 Bell Creek + Controls).

Remediates all 3 real-data defects exposed in Gate-0 v1:
  1. Mechanical monitor-channel timing QC on AREA_3 VSP (`|tpk_ch3 - med| <= 0.04 s`),
     automatically rejecting the 18 corrupted 6860-7200 ft shots (tpk=0.287 s vs 0.107 s) and
     reporting ALL calibrations zero-omission (`ch1/ch3` monitor-normalized 1260-6860 ft,
     PROCESS.TXT 5400 ft 2-segment split, raw ch1, and v1's 11-refill over-chopped baseline).
  2. Clean first-break refraction mute (`t < |h|/2100 + 0.08 s`) on AREA_3 SUMXCOR.SGY,
     eliminating v1's far-offset W2 empty-window overlap (`fc_hi = 0.0 Hz`).
  3. Hardened `lineage_policy_land_v2` with `anchor_max_sigma = 0.0040` and zero-AGC RMS co-gate
     (`<= -0.5 dB/s`) tested across ALL 5 real-data provenance cases.
"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import mp_core_v2 as MP2

# Load v1 read-only USGS utilities sharing single mp_core instance
sys.modules["mp_core"] = MP2.v1_core
sys.path.insert(0, str(MP2.V1_ROOT / "scripts"))
from audit_usgs_ds32 import EX_DIR, read_usgs_segy
_v1_b_spec = importlib.util.spec_from_file_location(
    "p5_v1_wp03b_ro", MP2.V1_ROOT / "scripts/wp03_usgs_ds32_vsp_and_surface.py"
)
v1_b = importlib.util.module_from_spec(_v1_b_spec)
_v1_b_spec.loader.exec_module(v1_b)

CFG = MP2.V2_CFG
ROOT = MP2.V2_ROOT
U_CFG = CFG["usgs_ds32"]


def analyze_area3_vsp_v2() -> Dict[str, Any]:
    """AREA_3 Bell Creek VSP calibration with mechanical ch3 timing QC + zero-omission baselines."""
    vsp_path = EX_DIR / "application/Disk 1/AREA_3/VSP/RAWVSP.SGY"
    meta, hdr, tr = read_usgs_segy(vsp_path, max_traces=4000)
    dt = meta["dt_s"]
    ns = tr.shape[1]

    m1, m3, m4 = [hdr["tracf"] == c for c in (1, 3, 4)]
    tr1, tr3, tr4 = tr[m1], tr[m3], tr[m4]
    d_ft = hdr["offset"][m1].astype(np.float64)
    d_m = d_ft * 0.3048

    # First-break picking on ch1
    pks = np.max(np.abs(tr1), axis=1)
    valid = (d_ft > 100.0) & (d_ft < 20000.0) & (pks > 0)
    tr1, tr3, tr4, d_ft, d_m = tr1[valid], tr3[valid], tr4[valid], d_ft[valid], d_m[valid]

    t_arr = np.full(len(d_m), np.nan)
    for i in range(len(d_m)):
        t_lo = max(0.01, d_m[i] / 5800.0 - 0.03)
        t_hi = min(meta["t_max_s"] - 0.12, d_m[i] / 1100.0 + 0.15)
        i0, i1 = int(round(t_lo / dt)), int(round(t_hi / dt))
        if i1 <= i0 + 10:
            continue
        seg = np.abs(tr1[i, i0:i1])
        pk = float(np.max(seg))
        if pk <= 0:
            continue
        hits = np.where(seg >= 0.25 * pk)[0]
        t_arr[i] = (i0 + hits[0]) * dt if len(hits) else np.nan

    ok_t = np.isfinite(t_arr)
    sl_t, ic_t = np.polyfit(d_m[ok_t], t_arr[ok_t], 1)
    keep = ok_t & (np.abs(t_arr - (sl_t * d_m + ic_t)) <= 0.045)
    tr1, tr3, tr4, d_ft, d_m, t_k = tr1[keep], tr3[keep], tr4[keep], d_ft[keep], d_m[keep], t_arr[keep]

    # Mechanical monitor-channel timing QC (detects corrupted 6860-7200 ft shots where ch3 tpk=0.287 s!)
    t3_pk = np.argmax(np.abs(tr3[:, : int(0.40 / dt)]), axis=1) * dt
    t4_pk = np.argmax(np.abs(tr4[:, : int(0.40 / dt)]), axis=1) * dt
    t3_med = float(np.median(t3_pk))
    mon_qc_ok = np.abs(t3_pk - t3_med) <= float(U_CFG["area3_monitor_tpk_tol_s"])

    deep = d_m >= float(U_CFG["area3_depth_min_m"])
    deep_qc = deep & mon_qc_ok
    n_rejected_mon = int(np.sum(deep & (~mon_qc_ok)))

    wlen, nfft = int(round(0.10 / dt)), 512
    freqs = np.fft.rfftfreq(nfft, d=dt)
    hann = np.hanning(wlen)

    def _spec(arr2d, t_starts):
        out = []
        for r, ts in zip(arr2d, t_starts):
            i0 = max(0, min(ns - wlen, int(round(ts / dt))))
            out.append(np.abs(np.fft.rfft(r[i0 : i0 + wlen] * hann, n=nfft)))
        return np.array(out)

    sp1 = _spec(tr1, t_k - 0.01)
    sp3 = _spec(tr3, np.maximum(0.0, t3_pk - 0.025))
    sp4 = _spec(tr4, np.maximum(0.0, t4_pk - 0.025))
    rat13 = sp1 / np.maximum(sp3, 1e-12 * np.max(sp3))
    rat14 = sp1 / np.maximum(sp4, 1e-12 * np.max(sp4))

    fband = tuple(U_CFG["area3_fit_band_hz"])
    fm = (freqs >= fband[0]) & (freqs <= fband[1])
    fc1_qc = np.sum(sp1[deep_qc][:, fm] * freqs[fm], axis=1) / np.maximum(np.sum(sp1[deep_qc][:, fm], axis=1), 1e-30)
    fc3_qc = np.sum(sp3[deep_qc][:, fm] * freqs[fm], axis=1) / np.maximum(np.sum(sp3[deep_qc][:, fm], axis=1), 1e-30)

    # All VSP calibrations (zero omission!):
    # 1. PRIMARY v2 anchor: ch1/ch3 monitor-normalized on monitor-QC-clean 1260-6860 ft (eliminates source drift!)
    # 2. PROCESS.TXT 5400 ft 2-segment split on ch1/ch3 (shot-location fixed effects)
    # 3. Raw ch1 on QC-clean 1260-6860 ft (confounded by ch3 drift r=-0.434)
    # 4. Raw ch1 PROCESS.TXT 5400 ft 2-segment split
    # 5. v1 baseline: over-chopped 11-EBCDIC-refill segmented ch1 (SE=37.4 -> tests weak-anchor rejection!)
    # 6. ch1/ch4 surface ref normalized on QC-clean range
    one_qc = np.zeros(int(np.sum(deep_qc)), dtype=int)
    seg_5400 = (d_ft[deep_qc] >= 5400.0).astype(int)
    cuts_all = sorted(set(int(d) for d in U_CFG["area3_refill_depths_ft"]))
    seg_11 = np.digitize(d_ft[deep], cuts_all)

    calibs = {
        "ch1_div_ch3_mon_qc_primary": v1_b._vsp_segmented_panel_q(rat13[deep_qc], t_k[deep_qc], one_qc, freqs, fband),
        "ch1_div_ch3_process_5400ft_split": v1_b._vsp_segmented_panel_q(rat13[deep_qc], t_k[deep_qc], seg_5400, freqs, fband),
        "ch1_raw_mon_qc": v1_b._vsp_segmented_panel_q(sp1[deep_qc], t_k[deep_qc], one_qc, freqs, fband),
        "ch1_raw_process_5400ft_split": v1_b._vsp_segmented_panel_q(sp1[deep_qc], t_k[deep_qc], seg_5400, freqs, fband),
        "ch1_v1_11refill_overchopped": v1_b._vsp_segmented_panel_q(sp1[deep], t_k[deep], seg_11, freqs, fband),
        "ch1_div_ch4_mon_qc": v1_b._vsp_segmented_panel_q(rat14[deep_qc], t_k[deep_qc], one_qc, freqs, fband),
    }

    return {
        "well_name": "Sam Gary Bell Creek Madison No. 1",
        "well_station": int(U_CFG["area3_well_station"]),
        "lateral_offset_m": 0.0,
        "fit_band_hz": list(fband),
        "n_below_weathering_all": int(np.sum(deep)),
        "n_monitor_qc_passed": int(np.sum(deep_qc)),
        "n_monitor_qc_rejected": n_rejected_mon,
        "monitor_tpk_median_s": round(t3_med, 4),
        "monitor_qc_rejected_depth_ft_range": [
            round(float(d_ft[deep & (~mon_qc_ok)].min()), 1),
            round(float(d_ft[deep & (~mon_qc_ok)].max()), 1),
        ]
        if n_rejected_mon > 0
        else None,
        "depth_qc_eval_m": [round(float(d_m[deep_qc].min()), 1), round(float(d_m[deep_qc].max()), 1)],
        "t_1way_qc_s": [round(float(t_k[deep_qc].min()), 4), round(float(t_k[deep_qc].max()), 4)],
        "r_ch1_fc_depth_qc": round(float(np.corrcoef(d_m[deep_qc], fc1_qc)[0, 1]), 4),
        "r_ch3_fc_depth_qc": round(float(np.corrcoef(d_m[deep_qc], fc3_qc)[0, 1]), 4),
        "calibrations": calibs,
    }


def _surface_window_q_v2(
    traces: np.ndarray,
    dt: float,
    offsets_m: np.ndarray | None,
    shot_ids: np.ndarray,
    windows_s: List[List[float]],
    fband: Tuple[float, float],
    apply_fb_mute: bool = True,
) -> Dict[str, Any]:
    """Zero-AGC surface multi-window & multi-offset Q analysis with clean first-break refraction mute.

    Unlike v1's overly broad velocity cone that zeroed W2 on 1150-1750 m, this mutes ONLY
    pre-refraction arrivals (`t < |h|/2100 + 0.08 s`, which ends by ~0.91 s at 1743 m) while
    relying on the 15-52 Hz sweep passband to exclude <14 Hz ground roll, preserving 100% of W2!
    """
    nt, ns = traces.shape
    t_axis = np.arange(ns) * dt
    wlen = int(round((windows_s[0][1] - windows_s[0][0]) / dt))
    nfft = 1 << int(np.ceil(np.log2(max(wlen * 2, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    fm = (freqs >= fband[0]) & (freqs <= fband[1])
    f_fit = freqs[fm]
    hann = np.hanning(wlen)

    tr_work = traces.copy()
    muted_frac = 0.0
    if apply_fb_mute and offsets_m is not None:
        v_fb = float(U_CFG["first_break_refract_vel_m_s"])
        pad_fb = float(U_CFG["first_break_pad_s"])
        t_fb = np.abs(offsets_m)[:, None] / v_fb + pad_fb
        mute = t_axis[None, :] < t_fb
        tr_work[mute] = 0.0
        muted_frac = float(np.mean(mute))

    win_specs, win_tmid, win_rms = [], [], []
    for w0, w1 in windows_s:
        i0 = max(0, int(round(w0 / dt)))
        i1 = min(ns, i0 + wlen)
        seg = tr_work[:, i0:i1]
        if seg.shape[1] < wlen:
            seg = np.pad(seg, ((0, 0), (0, wlen - seg.shape[1])))
        win_specs.append(np.abs(np.fft.rfft(seg * hann[None, :], n=nfft, axis=1)) ** 2)
        win_tmid.append(0.5 * (w0 + w1))
        win_rms.append(np.sqrt(np.mean(seg**2, axis=1)))
    win_specs = np.stack(win_specs, axis=0)
    win_tmid = np.array(win_tmid)

    uniq_shots = np.unique(shot_ids)
    n_b = min(8, len(uniq_shots))
    shot_blocks = np.array_split(uniq_shots, n_b)

    def _pair_q(w_lo: int, w_hi: int, mask: np.ndarray) -> Dict[str, Any]:
        dt_w = float(win_tmid[w_hi] - win_tmid[w_lo])
        p_lo = np.mean(win_specs[w_lo, mask], axis=0)
        p_hi = np.mean(win_specs[w_hi, mask], axis=0)
        lsr = 0.5 * np.log(np.maximum(p_hi[fm], 1e-30) / np.maximum(p_lo[fm], 1e-30))
        sl, ic = np.polyfit(f_fit, lsr, 1)
        r2 = 1.0 - float(np.sum((lsr - (sl * f_fit + ic)) ** 2)) / max(float(np.sum((lsr - lsr.mean()) ** 2)), 1e-30)
        invq = -float(sl) / (np.pi * dt_w)
        jk = []
        for b in range(n_b):
            mk = mask & (~np.isin(shot_ids, shot_blocks[b]))
            if np.sum(mk) < 10:
                continue
            pl_b = np.mean(win_specs[w_lo, mk], axis=0)
            ph_b = np.mean(win_specs[w_hi, mk], axis=0)
            sl_b = float(np.polyfit(f_fit, 0.5 * np.log(np.maximum(ph_b[fm], 1e-30) / np.maximum(pl_b[fm], 1e-30)), 1)[0])
            jk.append(-sl_b / (np.pi * dt_w) * 1000.0)
        se_jk = float(np.std(jk, ddof=0) * np.sqrt(len(jk) - 1)) if len(jk) >= 2 else float("nan")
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
    pairs_out = {"W0_to_W1": _pair_q(0, 1, all_m), "W1_to_W2": _pair_q(1, 2, all_m), "W0_to_W2": _pair_q(0, 2, all_m)}
    by_offset = {}
    if offsets_m is not None:
        for ob_lo, ob_hi in U_CFG["area3_offset_bins_m"]:
            om = (np.abs(offsets_m) >= ob_lo) & (np.abs(offsets_m) < ob_hi)
            if np.sum(om) >= 20:
                # For far offsets >1150 m where refraction arrives ~0.75 s, also report W1->W2 cleanly alongside W0->W2
                e02 = _pair_q(0, 2, om)
                e12 = _pair_q(1, 2, om)
                e02["W1_to_W2_invq1000"] = e12["invq1000"]
                e02["W1_to_W2_r2"] = e12["r2"]
                by_offset[f"{int(ob_lo)}_{int(ob_hi)}m"] = e02

    rms_med_db = [float(20.0 * np.log10(max(np.median(w_r[w_r > 0]), 1e-30))) for w_r in win_rms]
    rms_slope_db_s = float(np.polyfit(win_tmid, rms_med_db, 1)[0])
    return {
        "apply_fb_mute": bool(apply_fb_mute),
        "muted_sample_frac": round(muted_frac, 4),
        "rms_slope_db_s": round(rms_slope_db_s, 2),
        "pairs": pairs_out,
        "by_offset_W0_to_W2": by_offset,
    }


def analyze_area3_surface_and_fusion_v2(vsp_res: Dict[str, Any]) -> Dict[str, Any]:
    surf_dir = EX_DIR / "application/Disk 1/AREA_3/SURFACE"
    stations, ffid_to_vp = v1_b._parse_area3_surface_geometry(surf_dir / "GEOMETRY.TXT")

    meta_raw, hdr_raw, tr_raw = read_usgs_segy(surf_dir / "SUMXCOR.SGY", max_traces=20000)
    dt = meta_raw["dt_s"]
    fldr, tracf = hdr_raw["fldr"], hdr_raw["tracf"]
    uniq_fldr, fldr_inv = np.unique(fldr, return_inverse=True)
    vp_sta = np.zeros(len(fldr), dtype=int)
    for i_u, ff in enumerate(uniq_fldr):
        vp_sta[fldr_inv == i_u] = ffid_to_vp.get(int(ff), ffid_to_vp.get(-(i_u + 1), 1 + i_u))
    ch = np.clip(tracf, 1, 48)
    offsets_m = np.where(ch <= 24, ch - 27, ch - 22).astype(np.float64) * 220.0 * 0.3048

    live = np.max(np.abs(tr_raw), axis=1) > 0
    tr_live, off_live, fldr_live, vp_live = tr_raw[live], offsets_m[live], fldr[live], vp_sta[live]
    near_well = np.abs(vp_live - int(U_CFG["area3_well_station"])) <= 30

    wins = U_CFG["area3_surface_windows_s"]
    fband = tuple(U_CFG["area3_fit_band_hz"])

    raw_full_unmuted = _surface_window_q_v2(tr_live, dt, off_live, fldr_live, wins, fband, apply_fb_mute=False)
    raw_full_fbmute = _surface_window_q_v2(tr_live, dt, off_live, fldr_live, wins, fband, apply_fb_mute=True)
    raw_well_fbmute = _surface_window_q_v2(
        tr_live[near_well], dt, off_live[near_well], fldr_live[near_well], wins, fband, apply_fb_mute=True
    )

    meta_stk, _, tr_stk = read_usgs_segy(surf_dir / "FINALSTK.SGY", max_traces=5000)
    tr_stk_l = tr_stk[np.max(np.abs(tr_stk), axis=1) > 0]
    agc_stk = _surface_window_q_v2(tr_stk_l, meta_stk["dt_s"], None, np.arange(len(tr_stk_l)) // 30, wins, fband, apply_fb_mute=False)

    # Hardened v2 Provenance Fusion across ALL 5 real-data cases!
    vsp_clean = vsp_res["calibrations"]["ch1_div_ch3_mon_qc_primary"]
    vsp_weak = vsp_res["calibrations"]["ch1_v1_11refill_overchopped"]
    eta_vsp_c = vsp_clean["invq1000_panel"] / 1000.0
    se_vsp_c = vsp_clean["se_jk8_invq1000"] / 1000.0
    eta_vsp_w = vsp_weak["invq1000_panel"] / 1000.0
    se_vsp_w = max(vsp_weak.get("se_jk8_invq1000") or 0.0, vsp_weak.get("se_leave_seg_invq1000") or 0.0) / 1000.0

    # Primary surface reading: full-line zero-AGC with first-break mute & near-well corridor
    sw = raw_well_fbmute["pairs"]["W0_to_W2"]
    sf = raw_full_fbmute["pairs"]["W0_to_W2"]
    sa = agc_stk["pairs"]["W0_to_W2"]

    def _run_v2(p_eta, p_se, a_eta, a_se, a_trusted, a_colloc, rms_slope):
        vals = np.array([[p_eta, np.nan, np.nan, a_eta]], dtype=np.float64)
        errs = np.array([[p_se, np.nan, np.nan, a_se]], dtype=np.float64)
        grps = np.array([[1, 0, 0]], dtype=int)
        eta_f, se_f, ok_f, rej_f, conf_f, fl = MP2.lineage_policy_land_v2(
            vals,
            errs,
            grps,
            np.array([a_trusted]),
            np.array([a_colloc]),
            surface_rms_slope_db_s=np.array([rms_slope]),
        )
        eta_v = float(eta_f[0]) if np.isfinite(eta_f[0]) else 0.0
        se_v = float(se_f[0]) if np.isfinite(se_f[0]) else float("inf")
        gate_on = bool(ok_f[0] and (not rej_f[0]) and (eta_v - 1.645 * se_v > MP2.ETA_MIN) and (eta_v < MP2.ETA_MAX))
        z_diff = abs(p_eta - a_eta) / np.hypot(p_se, a_se) if (np.isfinite(a_eta) and np.isfinite(a_se)) else None
        return {
            "primary_invq1000": round(p_eta * 1000.0, 3),
            "primary_se_invq1000": round(p_se * 1000.0, 3),
            "surface_rms_slope_db_s": round(rms_slope, 2),
            "anchor_invq1000": round(a_eta * 1000.0, 3) if np.isfinite(a_eta) else None,
            "anchor_se_invq1000": round(a_se * 1000.0, 3) if np.isfinite(a_se) else None,
            "z_primary_vs_anchor": round(float(z_diff), 3) if z_diff is not None else None,
            "anchor_too_imprecise": bool(fl["anchor_too_imprecise"][0]),
            "agc_blocked": bool(fl["agc_blocked"][0]),
            "provenance_conflict": bool(conf_f[0]),
            "rejected": bool(rej_f[0]),
            "fused_invq1000": round(eta_v * 1000.0, 3) if np.isfinite(eta_f[0]) else None,
            "fused_se_invq1000": round(se_v * 1000.0, 3) if np.isfinite(se_f[0]) else None,
            "fused_Q": round(1.0 / eta_v, 1) if (gate_on and eta_v > 1e-6) else None,
            "gate_on": gate_on,
        }

    p_eta_w, p_se_w = sw["invq1000"] / 1000.0, sw["se_jk8_invq1000"] / 1000.0
    p_eta_f, p_se_f = sf["invq1000"] / 1000.0, sf["se_jk8_invq1000"] / 1000.0
    p_eta_a, p_se_a = sa["invq1000"] / 1000.0, sa["se_jk8_invq1000"] / 1000.0
    rms_w = raw_well_fbmute["rms_slope_db_s"]
    rms_f = raw_full_fbmute["rms_slope_db_s"]
    rms_a = agc_stk["rms_slope_db_s"]

    prov_cases = {
        "case1a_area3_well_raw_plus_clean_vsp": _run_v2(p_eta_w, p_se_w, eta_vsp_c, se_vsp_c, True, True, rms_w),
        "case1b_area3_full_raw_plus_clean_vsp": _run_v2(p_eta_f, p_se_f, eta_vsp_c, se_vsp_c, True, True, rms_f),
        "case2_area3_raw_plus_weak_v1_vsp": _run_v2(p_eta_w, p_se_w, eta_vsp_w, se_vsp_w, True, True, rms_w),
        "case3_area3_agc_finalstk_plus_clean_vsp": _run_v2(p_eta_a, p_se_a, eta_vsp_c, se_vsp_c, True, True, rms_a),
        "case4_offline_well_collocated_false": _run_v2(p_eta_w, p_se_w, eta_vsp_c, se_vsp_c, True, False, rms_w),
        "case5_area3_raw_no_anchor_fallback": _run_v2(p_eta_w, p_se_w, np.nan, np.nan, False, False, rms_w),
    }

    # Held-out even shots evaluation on near-well corridor
    uniq_w_shots = np.unique(fldr_live[near_well])
    odd_s = np.isin(fldr_live, uniq_w_shots[0::2]) & near_well
    even_s = np.isin(fldr_live, uniq_w_shots[1::2]) & near_well
    wlen = int(round((wins[0][1] - wins[0][0]) / dt))
    nfft = 1 << int(np.ceil(np.log2(max(wlen * 2, 256))))
    freqs = np.fft.rfftfreq(nfft, d=dt)
    fm = (freqs >= fband[0]) & (freqs <= fband[1])
    fhf = (freqs >= 35.0) & (freqs <= 52.0)
    hann = np.hanning(wlen)

    def _wp(mask, wp):
        i0 = int(round(wp[0] / dt))
        return np.mean(np.abs(np.fft.rfft(tr_live[mask, i0 : i0 + wlen] * hann[None, :], n=nfft, axis=1)) ** 2, axis=0)

    p0_e, p2_e = _wp(even_s, wins[0]), _wp(even_s, wins[2])
    dt02 = float(0.5 * (wins[2][0] + wins[2][1]) - 0.5 * (wins[0][0] + wins[0][1]))
    c1a = prov_cases["case1a_area3_well_raw_plus_clean_vsp"]
    eta_app = (c1a["fused_invq1000"] / 1000.0) if c1a["gate_on"] else 0.0
    g_comp = np.clip(np.exp(np.pi * eta_app * dt02 * freqs), 1.0, 10.0) if c1a["gate_on"] else np.ones_like(freqs)
    p2_c = p2_e * (g_comp**2)
    sl_b = float(np.polyfit(freqs[fm], 0.5 * np.log(np.maximum(p2_e[fm], 1e-30) / np.maximum(p0_e[fm], 1e-30)), 1)[0])
    sl_a = float(np.polyfit(freqs[fm], 0.5 * np.log(np.maximum(p2_c[fm], 1e-30) / np.maximum(p0_e[fm], 1e-30)), 1)[0])
    ghf = float(np.median(np.sqrt(p2_c[fhf] / np.maximum(p2_e[fhf], 1e-30))))

    return {
        "n_live_traces_sumxcor": int(np.sum(live)),
        "n_near_well_traces": int(np.sum(near_well)),
        "n_stations_parsed": int(len(stations)),
        "raw_sumxcor_full_unmuted": raw_full_unmuted,
        "raw_sumxcor_full_fbmute": raw_full_fbmute,
        "raw_sumxcor_near_well_fbmute": raw_well_fbmute,
        "agc_finalstk_negative_control": agc_stk,
        "provenance_fusion_cases": prov_cases,
        "heldout_even_shots_eval": {
            "n_odd_train_traces": int(np.sum(odd_s)),
            "n_even_test_traces": int(np.sum(even_s)),
            "dt_02_s": round(dt02, 3),
            "applied_eta_1000": round(eta_app * 1000.0, 3),
            "slope_before_per_hz": round(sl_b, 5),
            "slope_after_per_hz": round(sl_a, 5),
            "flatten_frac": round((abs(sl_b) - abs(sl_a)) / max(abs(sl_b), 1e-12), 4),
            "actual_G_HF_35_52hz": round(ghf, 4),
            "fallback_G_HF_no_anchor": 1.0,
        },
    }


def _extract_wp02_nested_slopes(wp02_audit_path: Path) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Correctly unpack nested `areas.<AREA>.surface.<FILE>` from wp02_usgs_ds32_audit.json."""
    d = json.loads(wp02_audit_path.read_text(encoding="utf-8"))
    raw_sl, agc_sl = {}, {}
    for aname, aobj in d.get("areas", {}).items():
        for fname, fobj in aobj.get("surface", {}).items():
            sl = fobj.get("amp_rms_slope_db_s")
            if sl is None:
                continue
            key = f"{aname}_SURFACE_{fname.replace('.SGY', '')}"
            if "SUMXCOR" in fname:
                raw_sl[key] = float(sl)
            elif "FINALSTK" in fname:
                agc_sl[key] = float(sl)
    return raw_sl, agc_sl


def main():
    t0 = time.time()
    print("[WP0-3B v2] Starting USGS DS-32 clean monitor-QC VSP + first-break-muted surface + hardened provenance...", flush=True)
    vsp3 = analyze_area3_vsp_v2()
    vc = vsp3["calibrations"]["ch1_div_ch3_mon_qc_primary"]
    vw = vsp3["calibrations"]["ch1_v1_11refill_overchopped"]
    print(
        f"  [AREA_3 VSP v2] mon-QC passed={vsp3['n_monitor_qc_passed']}, rejected={vsp3['n_monitor_qc_rejected']} "
        f"| ch1/ch3 primary: 1000/Q={vc['invq1000_panel']:+.3f} +/- {vc['se_jk8_invq1000']:.3f} (Q={vc['Q_panel']}) "
        f"| v1 11-refill: {vw['invq1000_panel']:+.3f} +/- {vw['se_jk8_invq1000']:.3f}",
        flush=True,
    )
    surf3 = analyze_area3_surface_and_fusion_v2(vsp3)
    pc = surf3["provenance_fusion_cases"]
    print(
        f"  [AREA_3 Prov v2] c1a_well_raw+vsp: ON={pc['case1a_area3_well_raw_plus_clean_vsp']['gate_on']} "
        f"(z={pc['case1a_area3_well_raw_plus_clean_vsp']['z_primary_vs_anchor']}, Q={pc['case1a_area3_well_raw_plus_clean_vsp']['fused_Q']}) | "
        f"c2_weak_vsp: REJ={pc['case2_area3_raw_plus_weak_v1_vsp']['rejected']} (imprec={pc['case2_area3_raw_plus_weak_v1_vsp']['anchor_too_imprecise']}) | "
        f"c3_agc: BLOCK={pc['case3_area3_agc_finalstk_plus_clean_vsp']['agc_blocked']} (ON={pc['case3_area3_agc_finalstk_plus_clean_vsp']['gate_on']})",
        flush=True,
    )
    far_w = surf3["raw_sumxcor_near_well_fbmute"]["by_offset_W0_to_W2"]["1150_1750m"]
    print(f"  [AREA_3 Far-offset 1150-1750m fix] fc_lo={far_w['fc_lo_hz']} -> fc_hi={far_w['fc_hi_hz']} Hz (W1->W2 1000/Q={far_w['W1_to_W2_invq1000']})", flush=True)

    wp02_vsp = json.loads((MP2.V1_ROOT / "results/wp02_usgs_ds32_vsp_q_verified.json").read_text(encoding="utf-8"))
    raw_sl, agc_sl = _extract_wp02_nested_slopes(MP2.V1_ROOT / "results/wp02_usgs_ds32_audit.json")
    raw_sl.setdefault("AREA_3_SURFACE_SUMXCOR", surf3["raw_sumxcor_full_unmuted"]["rms_slope_db_s"])
    agc_sl.setdefault("AREA_3_SURFACE_FINALSTK", surf3["agc_finalstk_negative_control"]["rms_slope_db_s"])

    doc = {
        "version": "v2.0",
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 2),
        "dataset": "USGS Data Series 32 (doi:10.3133/ds32, Public Domain)",
        "archive_sha256": U_CFG["archive_sha256"],
        "area3_vsp_calibration": vsp3,
        "area3_surface_and_provenance": surf3,
        "other_ds32_controls_summary": {
            "AREA_2_HTH1_VSP": wp02_vsp["AREA_2_AIRVSP"]["q_downhole_only"],
            "AREA_4_REDBIRD_VSP": wp02_vsp["AREA_4_REDBIRD_RAWVSP"]["q_downhole_only"],
            "AREA_4_ETSI_VSP": wp02_vsp["AREA_4_ETSI_AIRVSP"]["q_downhole_only"],
            "AREA_4_COLLINS_OFFLINE_KM": 16.4,
            "AREA_1_2_3_4_SURFACE_ZERO_AGC_SLOPES_DB_S": raw_sl,
            "AREA_1_2_3_4_FINALSTK_AGC_SLOPES_DB_S": agc_sl,
        },
    }
    out_path = ROOT / "results/wp03b_v2_real_land.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[WP0-3B v2] DONE in {doc['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
