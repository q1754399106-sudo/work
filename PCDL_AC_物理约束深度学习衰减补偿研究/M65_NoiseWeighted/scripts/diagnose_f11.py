"""Part B: Volve F11 5-factor root-cause diagnosis (read-only analysis, NO raw waveforms/plots exported).

Factors isolated:
  1. Start-time extrapolation (1200 / 384 / 256 / 0 ms) + Factor 1b duration crop (nt=451 vs 256)
  2. Single-model branch breakdown (M54_QTime_G, M55_F, M56_F75, M56_F90 x 3 seeds + E_late + E_std)
  3. Polarity (-y), constant phase rotation (-180..+175 deg), lag scan (+/-20, +/-40 ms), and Wang f_ref=125 Hz delay theory
  4. Amplitude & 4-band spectral breakdown (5-20, 20-40, 40-60, 60-125 Hz)
  5. Physics updates M0-M5 paired with predQ and constant Q in {40, 60, 80, 100} (plus t_start=0ms control)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch as t
from scipy.io import loadmat

from common_m65 import (
    M65_ROOT,
    MODEL_MAP,
    SEEDS,
    VOLVE_ROOT,
    build_wang_matrices,
    const_prefix,
    ensure_m64_on_syspath,
    load_frozen_models,
    phase_err_deg,
    rms,
    verify_m64_frozen,
)
from weighting import run_all_mechanisms

ensure_m64_on_syspath()
from metrics_jointq import evaluate_volve_well, zero_and_max_lag_corr  # type: ignore  # noqa: E402
from physics_jointq import (  # type: ignore  # noqa: E402
    compute_multiband_features_torch as feat,
    estimate_noise_sigma,
    rotate_wavelet_phase,
)

BANDS: List[Tuple[float, float, str]] = [
    (5.0, 20.0, "5-20Hz"),
    (20.0, 40.0, "20-40Hz"),
    (40.0, 60.0, "40-60Hz"),
    (60.0, 125.0, "60-125Hz"),
]


def extract_well_trace(sec: np.ndarray, idx: np.ndarray) -> np.ndarray:
    nt, nx = sec.shape
    return np.array([
        float(np.mean(sec[i, max(0, int(idx[i]) - 1) : min(nx, int(idx[i]) + 2)]))
        for i in range(nt)
    ], dtype=np.float64)


def bandpass_1d(sig: np.ndarray, dt: float, f1: float, f2: float) -> np.ndarray:
    n = len(sig)
    nfft = 1 << int(math.ceil(math.log2(max(2 * n, 512))))
    F = np.fft.rfft(sig, n=nfft)
    fr = np.fft.rfftfreq(nfft, d=dt)
    m = (fr >= f1) & (fr <= f2)
    return np.fft.irfft(F * m, n=nfft)[:n]


def band_metrics_row(
    sec: np.ndarray, obs: np.ndarray, idx: np.ndarray, ref1: np.ndarray, w1: np.ndarray, dt: float
) -> Dict[str, float]:
    wt = extract_well_trace(sec, idx)
    nfft = 1 << int(math.ceil(math.log2(max(2 * sec.shape[0], 512))))
    fr = np.fft.rfftfreq(nfft, d=dt)
    psd_in = np.abs(np.fft.rfft(obs, n=nfft, axis=0)) ** 2
    psd_out = np.abs(np.fft.rfft(sec, n=nfft, axis=0)) ** 2
    out: Dict[str, float] = {}
    for f1, f2, tag in BANDS:
        m = (fr >= f1) & (fr <= f2)
        pr = float(psd_out[m].mean() / max(float(psd_in[m].mean()), 1e-30))
        c_bp = zero_and_max_lag_corr(bandpass_1d(wt, dt, f1, f2), bandpass_1d(ref1, dt, f1, f2), dt, 20.0, w1)
        c_raw = zero_and_max_lag_corr(bandpass_1d(wt, dt, f1, f2), ref1, dt, 20.0, w1)
        out[f"L0_{tag}"] = c_bp["L0"]
        out[f"max_r_{tag}"] = c_bp["max_r"]
        out[f"lag_{tag}"] = c_bp["lag_ms"]
        out[f"L0_vs_rawref_{tag}"] = c_raw["L0"]
        out[f"psd_ratio_{tag}"] = pr
    return out


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


@t.no_grad()
def main() -> None:
    verify_m64_frozen()
    frozen = json.loads((M65_ROOT / "frozen_params.json").read_text(encoding="utf-8"))
    actual_w_sha = hashlib.sha256((M65_ROOT / "scripts/weighting.py").read_bytes()).hexdigest()
    assert actual_w_sha == frozen["weighting_py_sha256"], "weighting.py mismatch vs frozen_params.json"
    params = frozen["params"]

    a = loadmat(VOLVE_ROOT / "inputs/posthoc_curtain.mat", squeeze_me=True)
    b = loadmat(VOLVE_ROOT / "analysis/posthoc_references.mat", squeeze_me=True)
    tw = a["tw"].astype(np.float64)
    dt = 0.004
    assert np.allclose(np.diff(tw), dt) and np.allclose(tw, b["tw"])
    idx = a["idx"].astype(int) - 1
    ref1 = b["ref1"].astype(np.float64)
    w1 = b["w1"].astype(bool)

    y = t.tensor(a["D"], device="cuda", dtype=t.float32)[None]
    y = y / rms(y)[:, None, None]
    obs = y[0].cpu().numpy()
    obs_sigma = estimate_noise_sigma(obs)
    x = feat(y)

    # Extract cm metadata (scalars only, no raw trace arrays)
    cm = a["cm"]
    cm_meta = {
        "nt": int(cm["nt"].item()),
        "nx": int(obs.shape[1]),
        "dt": float(cm["dt"].item()),
        "fref_hz": float(cm["fref"].item()),
        "fpeak_hz": float(cm["fpeak"].item()),
        "tw_start_s": float(tw[0]),
        "tw_end_s": float(tw[-1]),
        "w1_start_s": float(tw[w1][0]),
        "w1_end_s": float(tw[w1][-1]),
        "w1_n_samples": int(w1.sum()),
        "cm_Q_min": float(np.min(cm["Q"].item())),
        "cm_Q_max": float(np.max(cm["Q"].item())),
    }

    res_dir = M65_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def eval_sec(v_ten: t.Tensor, tw_arr: np.ndarray, idx_arr: np.ndarray, ref_arr: np.ndarray, w_mask: np.ndarray, obs_arr: np.ndarray, y_ten: t.Tensor) -> Dict[str, float]:
        arr = v_ten[0].cpu().numpy()
        m = evaluate_volve_well(arr, obs_arr, dt, tw_arr, idx_arr, ref_arr, w_mask, max_lag_ms=20.0)
        m["phase_vs_input"] = float(phase_err_deg(v_ten, y_ten)[0])
        m["noise_proxy"] = float(estimate_noise_sigma(arr) / estimate_noise_sigma(obs_arr))
        return m

    # ------------------------------------------------------------------
    # Factor 1 (Start-time isolation 1200/384/256/0 ms) + Factor 1b (256-sample crop)
    # & Factor 2 (4 single models x 3 seeds)
    # ------------------------------------------------------------------
    rows_f1: List[Dict[str, object]] = []
    rows_f2: List[Dict[str, object]] = []
    rows_f3: List[Dict[str, object]] = []
    rows_f4: List[Dict[str, object]] = []
    rows_f5: List[Dict[str, object]] = []

    # Input baseline row for Factor 2 and Factor 4
    in_m = eval_sec(y, tw, idx, ref1, w1, obs, y)
    in_bm = band_metrics_row(obs, obs, idx, ref1, w1, dt)
    rows_f2.append(dict(seed=0, model="input", arch="input", start_ms=1200, q_mean=float("nan"), q_median=float("nan"), **in_m))
    for f1_hz, f2_hz, tag in BANDS:
        rows_f4.append(dict(
            seed=0, model="input", band=tag,
            L0=in_bm[f"L0_{tag}"], max_r=in_bm[f"max_r_{tag}"], lag_ms=in_bm[f"lag_{tag}"],
            L0_vs_rawref=in_bm[f"L0_vs_rawref_{tag}"], psd_ratio=1.0
        ))

    # Input row for Factor 3 (polarity/phase/lag)
    def factor3_row(seed: int, model: str, sec: np.ndarray) -> Dict[str, object]:
        wt = extract_well_trace(sec, idx)
        c20 = zero_and_max_lag_corr(wt, ref1, dt, 20.0, w1)
        c40 = zero_and_max_lag_corr(wt, ref1, dt, 40.0, w1)
        c_neg = zero_and_max_lag_corr(-wt, ref1, dt, 20.0, w1)
        best_ph, best_ph_l0 = 0, -2.0
        ph_vals = {}
        for ph in range(-180, 180, 5):
            r0 = zero_and_max_lag_corr(rotate_wavelet_phase(wt, dt, ph), ref1, dt, 0.0, w1)["L0"]
            if ph in (-90, 0, 90, -180):
                ph_vals[ph] = r0
            if r0 > best_ph_l0:
                best_ph_l0, best_ph = r0, ph
        # Joint (const_phase, lag within +/-20 ms)
        best_j_r, best_j_ph, best_j_lag = -2.0, 0, 0.0
        for ph in range(-180, 180, 15):
            cj = zero_and_max_lag_corr(rotate_wavelet_phase(wt, dt, ph), ref1, dt, 20.0, w1)
            if cj["max_r"] > best_j_r:
                best_j_r, best_j_ph, best_j_lag = cj["max_r"], ph, cj["lag_ms"]
        return dict(
            seed=seed,
            model=model,
            L0=c20["L0"],
            max_r_20ms=c20["max_r"],
            lag_20ms=c20["lag_ms"],
            max_r_40ms=c40["max_r"],
            lag_40ms=c40["lag_ms"],
            neg_L0=c_neg["L0"],
            neg_max_r_20ms=c_neg["max_r"],
            neg_lag_20ms=c_neg["lag_ms"],
            best_const_phase_deg=best_ph,
            best_const_phase_L0=best_ph_l0,
            L0_rot_m90=ph_vals[-90],
            L0_rot_p90=ph_vals[90],
            L0_rot_180=ph_vals[-180],
            joint_best_phase_deg=best_j_ph,
            joint_best_lag_ms=best_j_lag,
            joint_best_r=best_j_r,
        )

    rows_f3.append(factor3_row(0, "input", obs))

    # Prepare 256-sample crop [195:451] (1980-3000 ms, duration=1.020 s matching training)
    i0 = max(0, int(np.where(w1)[0][0]) - 16)
    i1 = i0 + 256
    if i1 > len(tw):
        i1 = len(tw)
        i0 = i1 - 256
    y_crop = y[:, i0:i1, :]
    y_crop = y_crop / rms(y_crop)[:, None, None]
    obs_crop = y_crop[0].cpu().numpy()
    x_crop = feat(y_crop)
    tw_c, idx_c, ref1_c, w1_c = tw[i0:i1], idx[i0:i1], ref1[i0:i1], w1[i0:i1]

    # Store Factor 1 invariance max_abs_diff for d_hat across t_start_ms
    dhat_start_invariance_max_diff = 0.0
    qhat_start_sensitivity_max_diff = 0.0

    for seed in SEEDS:
        ms = load_frozen_models(seed)

        # --- Factor 1: start_ms in [1200, 384, 256, 0] ---
        dhat_ref_1200: Dict[str, t.Tensor] = {}
        qhat_ref_1200: Dict[str, t.Tensor] = {}
        packs_by_start: Dict[int, Tuple[t.Tensor, t.Tensor, t.Tensor]] = {}

        for s_ms in [1200, 384, 256, 0]:
            s_sec = s_ms / 1000.0
            with t.autocast("cuda"):
                raw_outs = {tag: ms[tag](x, t_start_s=s_sec) for tag, _ in MODEL_MAP}
            # Extract per-model d, q, u
            d_m = {tag: raw_outs[tag]["d_hat"].float() for tag, _ in MODEL_MAP}
            b_m = {tag: raw_outs[tag]["beta_hat"].float() for tag, _ in MODEL_MAP}
            u_m = {tag: raw_outs[tag]["tstar_hat"].float()[:, :1, :] for tag, _ in MODEL_MAP}

            if s_ms == 1200:
                for tag in d_m:
                    dhat_ref_1200[tag] = d_m[tag]
                    qhat_ref_1200[tag] = 100.0 / b_m[tag]
            else:
                for tag in d_m:
                    dhat_start_invariance_max_diff = max(
                        dhat_start_invariance_max_diff, float((d_m[tag] - dhat_ref_1200[tag]).abs().max())
                    )
                    qhat_start_sensitivity_max_diff = max(
                        qhat_start_sensitivity_max_diff, float((100.0 / b_m[tag] - qhat_ref_1200[tag]).abs().max())
                    )

            # Ensembles
            e_late_d = 0.5 * (d_m["F52"] + d_m["F75"])
            e_late_q = 100.0 / (0.5 * (b_m["F52"] + b_m["F75"]))
            e_late_u = 0.5 * (u_m["F52"] + u_m["F75"])
            e_std_d = 0.5 * (d_m["B"] + d_m["F90"])
            e_std_q = 100.0 / (0.5 * (b_m["B"] + b_m["F90"]))
            e_core_d = e_late_d if s_ms > 0 else e_std_d
            e_core_q = e_late_q if s_ms > 0 else e_std_q
            packs_by_start[s_ms] = (e_late_d, e_late_q, e_late_u)

            for nm, vd, vq in [
                ("E_late", e_late_d, e_late_q),
                ("E_std", e_std_d, e_std_q),
                ("E_core_route", e_core_d, e_core_q),
            ]:
                m = eval_sec(vd, tw, idx, ref1, w1, obs, y)
                rows_f1.append(dict(
                    seed=seed, window="full_451", start_ms=s_ms, model=nm,
                    q_mean=float(vq.mean()), q_median=float(vq.median()), **m
                ))

            # At s_ms == 1200, also save Factor 2 (4 single models), Factor 3, Factor 4
            if s_ms == 1200:
                for tag, arch in MODEL_MAP:
                    vq = 100.0 / b_m[tag]
                    m = eval_sec(d_m[tag], tw, idx, ref1, w1, obs, y)
                    rows_f2.append(dict(
                        seed=seed, model=tag, arch=arch, start_ms=1200,
                        q_mean=float(vq.mean()), q_median=float(vq.median()), **m
                    ))
                    rows_f3.append(factor3_row(seed, f"{tag}_{arch}", d_m[tag][0].cpu().numpy()))
                    bm = band_metrics_row(d_m[tag][0].cpu().numpy(), obs, idx, ref1, w1, dt)
                    for _, _, btag in BANDS:
                        rows_f4.append(dict(
                            seed=seed, model=f"{tag}_{arch}", band=btag,
                            L0=bm[f"L0_{btag}"], max_r=bm[f"max_r_{btag}"], lag_ms=bm[f"lag_{btag}"],
                            L0_vs_rawref=bm[f"L0_vs_rawref_{btag}"], psd_ratio=bm[f"psd_ratio_{btag}"]
                        ))
                for nm, vd, vq in [("E_late", e_late_d, e_late_q), ("E_std", e_std_d, e_std_q)]:
                    m = eval_sec(vd, tw, idx, ref1, w1, obs, y)
                    rows_f2.append(dict(
                        seed=seed, model=nm, arch=nm, start_ms=1200,
                        q_mean=float(vq.mean()), q_median=float(vq.median()), **m
                    ))
                    rows_f3.append(factor3_row(seed, nm, vd[0].cpu().numpy()))
                    bm = band_metrics_row(vd[0].cpu().numpy(), obs, idx, ref1, w1, dt)
                    for _, _, btag in BANDS:
                        rows_f4.append(dict(
                            seed=seed, model=nm, band=btag,
                            L0=bm[f"L0_{btag}"], max_r=bm[f"max_r_{btag}"], lag_ms=bm[f"lag_{btag}"],
                            L0_vs_rawref=bm[f"L0_vs_rawref_{btag}"], psd_ratio=bm[f"psd_ratio_{btag}"]
                        ))

        # --- Factor 1b: 256-sample crop [195:451] (duration = 1.020 s) ---
        crop_s_ms = int(round(tw[i0] * 1000))
        with t.autocast("cuda"):
            c_outs = {tag: ms[tag](x_crop, t_start_s=crop_s_ms / 1000.0) for tag, _ in MODEL_MAP}
        cd_m = {tag: c_outs[tag]["d_hat"].float() for tag, _ in MODEL_MAP}
        cb_m = {tag: c_outs[tag]["beta_hat"].float() for tag, _ in MODEL_MAP}
        ce_late_d = 0.5 * (cd_m["F52"] + cd_m["F75"])
        ce_late_q = 100.0 / (0.5 * (cb_m["F52"] + cb_m["F75"]))
        ce_std_d = 0.5 * (cd_m["B"] + cd_m["F90"])
        ce_std_q = 100.0 / (0.5 * (cb_m["B"] + cb_m["F90"]))
        for nm, vd, vq in [("E_late", ce_late_d, ce_late_q), ("E_std", ce_std_d, ce_std_q)] + [
            (tag, cd_m[tag], 100.0 / cb_m[tag]) for tag, _ in MODEL_MAP
        ]:
            m = eval_sec(vd, tw_c, idx_c, ref1_c, w1_c, obs_crop, y_crop)
            rows_f1.append(dict(
                seed=seed, window="crop_256", start_ms=crop_s_ms, model=nm,
                q_mean=float(vq.mean()), q_median=float(vq.median()), **m
            ))

        # --- Factor 5: Physics updates M0-M5 with predQ & constant Q in {40, 60, 80, 100} ---
        # Run at t_start=1200 ms (primary) AND t_start=0 ms (to isolate A(t_offset) effect)
        for s_ms in [1200, 0]:
            s_samp = round(s_ms / 4.0)
            d0, qp, up = packs_by_start[s_ms]
            # Input + M0_raw row
            if s_ms == 1200:
                rows_f5.append(dict(
                    seed=seed, start_ms=s_ms, mech="input", q_src="none", arm="input",
                    change_rms=0.0, w_sig_band=0.0, w_hf_band=0.0, eta_mean=0.0, **in_m
                ))
            m0_m = eval_sec(d0, tw, idx, ref1, w1, obs, y)
            rows_f5.append(dict(
                seed=seed, start_ms=s_ms, mech="M0_raw", q_src="none", arm="M0_raw",
                change_rms=0.0, w_sig_band=0.0, w_hf_band=0.0, eta_mean=0.0, **m0_m
            ))

            P_pred = const_prefix(s_samp * 0.004 / up.clamp_min(1e-9), s_samp)
            q_sources: List[Tuple[str, t.Tensor, t.Tensor | int]] = [("predQ", qp, P_pred)]
            if s_ms == 1200:
                for qv in (40.0, 60.0, 80.0, 100.0):
                    qc = t.full_like(qp, qv)
                    # Full constant Q (including prefix, matching physical constant-Q field assumption)
                    q_sources.append((f"constQ{int(qv)}", qc, const_prefix(qc[:, :1], s_samp)))
                    if int(qv) == 60:
                        # Also window-only q60 with pred prefix for exact M6.4 parity
                        q_sources.append(("winQ60_predPre", qc, P_pred))
            else:
                q_sources.append(("constQ60", t.full_like(qp, 60.0), 1))

            for q_tag, q_ten, pref in q_sources:
                A = build_wang_matrices(q_ten, pref, chunk=32)
                outs, diags = run_all_mechanisms(d0, y, A, params, c_clean=None, n_noise=None, include_oracle=False)
                for mech in ("M1_iso", "M1_iso_norm", "M2_freq", "M3_ar", "M4_huber", "M5_tf"):
                    v = outs[mech]
                    mm = eval_sec(v, tw, idx, ref1, w1, obs, y)
                    rows_f5.append(dict(
                        seed=seed,
                        start_ms=s_ms,
                        mech=mech,
                        q_src=q_tag,
                        arm=f"{mech}_{q_tag}",
                        change_rms=float(rms(v - d0)[0]),
                        w_sig_band=float(diags[mech]["w_sig_band"][0]),
                        w_hf_band=float(diags[mech]["w_hf_band"][0]),
                        eta_mean=float(diags[mech]["eta_mean"][0]),
                        **mm,
                    ))

        del ms
        t.cuda.empty_cache()
        print(f"F11 seed {seed} complete ({time.time()-t0:.1f}s)")

    write_csv(res_dir / "f11_factor1_start.csv", rows_f1)
    write_csv(res_dir / "f11_factor2_models.csv", rows_f2)
    write_csv(res_dir / "f11_factor3_phase_lag.csv", rows_f3)
    write_csv(res_dir / "f11_factor4_bands.csv", rows_f4)
    write_csv(res_dir / "f11_factor5_updates.csv", rows_f5)

    # Theoretical Wang causal dispersion advance at f=20 Hz, f_ref=125 Hz over w1 local time (0.876..1.748 s, mid=1.312 s)
    def wang_disp_ms(t_s: float, q_val: float, f_hz: float = 20.0, f_ref: float = 125.0) -> float:
        # Phase velocity dispersion delay: dt = -(t / (pi*Q)) * ln(f / f_ref) > 0; inverse shifts by -dt
        return float((t_s / (math.pi * q_val)) * math.log(f_hz / f_ref) * 1000.0)

    # Summary JSON (purely scalar diagnostics, zero raw waveform arrays)
    summary = {
        "volve_meta": cm_meta,
        "input_well_L0": in_m["well_L0"],
        "input_well_max_r": in_m["well_max_r"],
        "input_well_lag_ms": in_m["well_lag_ms"],
        "dhat_t_start_invariance_max_abs_diff": dhat_start_invariance_max_diff,
        "qhat_t_start_sensitivity_max_abs_diff": qhat_start_sensitivity_max_diff,
        "wang_theoretical_anti_disp_ms_at_20Hz_fref125": {
            "full451_mid_t1.312s_Q60": wang_disp_ms(1.312, 60.0),
            "full451_mid_t1.312s_Q50": wang_disp_ms(1.312, 50.0),
            "crop256_mid_t0.532s_Q60": wang_disp_ms(0.532, 60.0),
            "crop256_mid_t0.532s_Q50": wang_disp_ms(0.532, 50.0),
        },
        "row_counts": {
            "factor1_start": len(rows_f1),
            "factor2_models": len(rows_f2),
            "factor3_phase_lag": len(rows_f3),
            "factor4_bands": len(rows_f4),
            "factor5_updates": len(rows_f5),
        },
    }
    (res_dir / "f11_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    verify_m64_frozen()
    print("diagnose_f11.py COMPLETE:", summary["row_counts"], "dhat_start_diff=", dhat_start_invariance_max_diff)


if __name__ == "__main__":
    main()
