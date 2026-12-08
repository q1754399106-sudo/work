"""WP-2 Bridge & 2D Null-Control Monte Carlo for rnpe_bayesq_v3_closure_20261208.

1. Reads read-only well-masked seq079 background R0 spectra from:
     ../bayes_q_rtm_coupling_20261207/results/rtm_bg_spectra.json
   and asserts min_dist_F5_m >= 300 m and min_dist_F14_m >= 300 m (zero well leakage!).
2. Runs T_RTM_Null: 500 trials x 2 bandwidths (V25 9-band, V45 11-band) x 2 noise regimes
   (white spatially-correlated blocks + coherent stratigraphic spectral notches) under
   TRUE Q = Inf (eta = 0), comparing:
     - legacy v2 hardcoded se_floor = 0.15
     - naive uncalibrated se_floor = 0.0 (no EB inflation, demonstrating notch overconfidence!)
     - v3 calibrated se_floor = 0.0 + Empirical-Bayes MAD inflation + spatial JK t_{df} Hard95
3. Evaluates all WP-2 estimators on Volve 4-25 Hz (sb2, str) and Volve 4-45 Hz (dsa, sray),
   writing results/wp2_v3_manifest.json (and immutable archive copy).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from estimators_v3 import (
    BayesStudentTSRv3,
    compute_2d_calibrated_gate,
    predict_huber_quad_sr_v3,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core_v3 import (
    ETA_NULL_MIN_V2,
    eta_to_q_logstd,
)

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
V2_SPEC_JSON = WORKSPACE / "bayes_q_rtm_coupling_20261207" / "results" / "rtm_bg_spectra.json"
V3_T5_JSON = ROOT / "results" / "wp1_v3_t5_inputs.json"

N_NULL_TRIALS = 500
NULL_SEED = 20261208 + 7700


def pack_band_alpha_v3(
    freqs: np.ndarray,
    P_blk_win: np.ndarray,
    tau_win: np.ndarray,
    snr_win: np.ndarray,
    band_edges: list[tuple[float, float]],
    mode: str = "2win",
    apply_legacy_floor: bool = False,
) -> dict[str, Any]:
    """Compute band-averaged imaging attenuation rate alpha_b(f) [s^-1] & exact
    leave-one-block-out spatial jackknife SE across K_blk disjoint well-masked blocks.
    When apply_legacy_floor=False (v3 default), removes the arbitrary 0.08/0.15 1D floor
    and preserves true empirical spatial jackknife SE (tiny 1e-3 numerical guard only).
    """
    K_blk, _, _ = P_blk_win.shape
    nb = len(band_edges)
    fb = np.array([0.5 * (a + b) for a, b in band_edges], dtype=np.float64)
    P_bw = np.empty((K_blk, P_blk_win.shape[1], nb), dtype=np.float64)
    snr_bw = np.empty((P_blk_win.shape[1], nb), dtype=np.float64)
    for bi, (lo, hi) in enumerate(band_edges):
        m = (freqs >= lo) & (freqs < hi)
        if not np.any(m):
            m = np.argmin(np.abs(freqs - fb[bi]))
        P_bw[:, :, bi] = np.mean(P_blk_win[:, :, m], axis=-1)
        snr_bw[:, bi] = np.median(snr_win[:, m], axis=-1)

    P_pool = np.mean(P_bw, axis=0)

    def _slope_fn(P_w: np.ndarray) -> np.ndarray:
        L = np.log(np.maximum(P_w, 1e-30))
        if mode == "2win":
            dtau = float(tau_win[-1] - tau_win[0])
            return -0.5 * (L[-1] - L[0]) / max(dtau, 1e-6)
        t = tau_win[:, None]
        u = (snr_bw / (2.0 + snr_bw)) ** 2 + 1e-3
        sw = np.sum(u, axis=0, keepdims=True)
        tb = np.sum(u * t, axis=0, keepdims=True) / sw
        Lb = np.sum(u * L, axis=0, keepdims=True) / sw
        dt = t - tb
        return -0.5 * np.sum(u * dt * (L - Lb), axis=0) / (np.sum(u * dt * dt, axis=0) + 1e-6)

    alpha_pool = _slope_fn(P_pool)
    alpha_blk = np.vstack([_slope_fn(P_bw[k]) for k in range(K_blk)])
    alpha_jk = np.vstack([
        _slope_fn((K_blk * P_pool - P_bw[k]) / max(K_blk - 1, 1))
        for k in range(K_blk)
    ])
    se_jk = np.sqrt(
        ((K_blk - 1.0) / max(K_blk, 1)) * np.sum((alpha_jk - np.mean(alpha_jk, axis=0, keepdims=True)) ** 2, axis=0)
    )
    if apply_legacy_floor:
        snr_min_b = np.minimum(snr_bw[0], snr_bw[-1])
        se_b = np.maximum(se_jk, 0.08 * (1.0 + 1.0 / np.maximum(snr_min_b, 0.25)))
    else:
        # Pure empirical spatial block jackknife with tiny numerical guard (and low-SNR edge guard)
        snr_min_b = np.minimum(snr_bw[0], snr_bw[-1])
        low_snr_pen = np.where(snr_min_b < 1.0, 0.05 / np.maximum(snr_min_b, 0.1), 0.0)
        se_b = np.maximum(se_jk, 1e-3) + low_snr_pen

    return {
        "band_centers_hz": fb,
        "alpha_b": alpha_pool,
        "alpha_b_blocks": alpha_blk,
        "alpha_b_jk": alpha_jk,
        "se_alpha_b": se_b,
        "se_jk_raw": se_jk,
        "snr_wb": snr_bw,
        "K_blk": int(K_blk),
        "M": int(K_blk),
    }


def _eval_jackknife_se(model: BayesStudentTSRv3, feat: dict[str, Any]) -> float:
    a_jk = feat["alpha_b_jk"]
    K_blk = a_jk.shape[0]
    vals = np.empty(K_blk, dtype=np.float64)
    for k in range(K_blk):
        fk = dict(feat)
        fk["alpha_b"] = a_jk[k]
        vals[k] = float(model.predict(fk, None)["eta_hat"])
    return math.sqrt(((K_blk - 1.0) / K_blk) * float(np.sum((vals - np.mean(vals)) ** 2)))


def run_2d_null_monte_carlo(
    name: str,
    fb: np.ndarray,
    emp_se_jk: np.ndarray,
    K_blk: int,
    n_trials: int,
    seed: int,
) -> dict[str, Any]:
    """Synthetic 2D RTM null control (TRUE Q = Inf, eta = 0, random intercept a0 ~ N(0, 1.0^2)):
      - Scenario 'white_block': K_blk blocks with empirical per-band scatter (sigma_blk = sqrt(K)*se_jk)
      - Scenario 'strat_notch': same + horizontally-coherent across-frequency stratigraphic notches
                                (std = 0.06 /s shared identically across ALL K_blk blocks, stressing
                                 pure spatial jackknife & verifying EB dispersion protection!)
    """
    rng = np.random.default_rng(seed)
    nb = len(fb)
    sig_blk = np.maximum(emp_se_jk, 0.01) * math.sqrt(K_blk)

    m1_raw = BayesStudentTSRv3(91, 1, 3.0, "gaussian", sigma_a0=2.0, n_a0=31, a0_half_span=4.0,
                               band_centers_hz=fb, fixed_c2_zero=True, se_floor=0.0, eb_scale=False)
    m1_v3 = BayesStudentTSRv3(91, 1, 3.0, "gaussian", sigma_a0=2.0, n_a0=31, a0_half_span=4.0,
                              band_centers_hz=fb, fixed_c2_zero=True, se_floor=0.0, eb_scale=True)
    m2_raw = BayesStudentTSRv3(91, 41, 3.0, "gaussian", sigma_a0=2.0, n_a0=31, a0_half_span=4.0,
                               band_centers_hz=fb, fixed_c2_zero=False, se_floor=0.0, eb_scale=False)
    m2_v3 = BayesStudentTSRv3(91, 41, 3.0, "gaussian", sigma_a0=2.0, n_a0=31, a0_half_span=4.0,
                              band_centers_hz=fb, fixed_c2_zero=False, se_floor=0.0, eb_scale=True)

    # Mild adjacent-block spatial AR(1) correlation (rho=0.25) matching realistic RTM background
    rho = 0.25
    innov = math.sqrt(1.0 - rho ** 2)

    out_scen: dict[str, Any] = {}
    for scen, notch_std in [("white_block", 0.0), ("strat_notch", 0.06)]:
        fa_1p_raw = 0
        fa_1p_jk_only = 0
        fa_1p_v3 = 0
        fa_2p_raw = 0
        fa_2p_v3 = 0
        etas_1p, etas_2p, seb_1p, seb_2p = [], [], [], []
        for _ in range(n_trials):
            a0 = float(rng.normal(0.0, 1.0))
            notch = rng.normal(0.0, notch_std, size=nb) if notch_std > 0.0 else np.zeros(nb)
            z = np.empty((K_blk, nb), dtype=np.float64)
            z[0] = rng.normal(0.0, 1.0, size=nb)
            for k in range(1, K_blk):
                z[k] = rho * z[k - 1] + innov * rng.normal(0.0, 1.0, size=nb)
            a_blk = a0 + notch[None, :] + z * sig_blk[None, :]
            a_pool = np.mean(a_blk, axis=0)
            a_jk = (K_blk * a_pool[None, :] - a_blk) / (K_blk - 1.0)
            se_jk = np.maximum(
                np.sqrt(((K_blk - 1.0) / K_blk) * np.sum((a_jk - a_pool[None, :]) ** 2, axis=0)),
                1e-3,
            )
            ft = {"alpha_b": a_pool, "alpha_b_jk": a_jk, "se_alpha_b": se_jk, "band_centers_hz": fb, "K_blk": K_blk, "M": K_blk}

            p1r = m1_raw.predict(ft, None)
            p1v = m1_v3.predict(ft, None)
            jk1 = _eval_jackknife_se(m1_raw, ft)
            g1_jk = compute_2d_calibrated_gate(p1v["eta_hat"], 0.0, jk1, K_blk, nb, 2, ETA_NULL_MIN_V2)
            g1_v3 = compute_2d_calibrated_gate(p1v["eta_hat"], p1v["sigma_eta"], jk1, K_blk, nb, 2, ETA_NULL_MIN_V2)
            fa_1p_raw += int(p1r["p_act_1p5"] >= 0.95)
            fa_1p_jk_only += int(g1_jk["hard95_active_2d"])
            fa_1p_v3 += int(g1_v3["hard95_active_2d"])
            etas_1p.append(p1v["eta_hat"])
            seb_1p.append(p1v["scale_eb"])

            p2r = m2_raw.predict(ft, None)
            p2v = m2_v3.predict(ft, None)
            # Fast linearised jackknife proxy not needed — exact 10-block JK is super fast on 41 c2!
            jk2 = _eval_jackknife_se(m2_raw, ft)
            g2_v3 = compute_2d_calibrated_gate(p2v["eta_hat"], p2v["sigma_eta"], jk2, K_blk, nb, 3, ETA_NULL_MIN_V2)
            fa_2p_raw += int(p2r["p_act_1p5"] >= 0.95)
            fa_2p_v3 += int(g2_v3["hard95_active_2d"])
            etas_2p.append(p2v["eta_hat"])
            seb_2p.append(p2v["scale_eb"])

        out_scen[scen] = {
            "n_trials": n_trials,
            "notch_std_per_s": notch_std,
            "fa_hard95_1p_naive_raw": fa_1p_raw / n_trials,
            "fa_hard95_1p_jk_only": fa_1p_jk_only / n_trials,
            "fa_hard95_1p_v3_cal": fa_1p_v3 / n_trials,
            "fa_hard95_2p_naive_raw": fa_2p_raw / n_trials,
            "fa_hard95_2p_v3_cal": fa_2p_v3 / n_trials,
            "eta_hat_1p_mean": float(np.mean(etas_1p)),
            "eta_hat_2p_mean": float(np.mean(etas_2p)),
            "scale_eb_1p_med": float(np.median(seb_1p)),
            "scale_eb_2p_med": float(np.median(seb_2p)),
        }
        print(
            f"  [T_RTM_Null {name:7s} {scen:11s}] n={n_trials} | "
            f"1p FA(naive/jk_only/v3_cal)={fa_1p_raw/n_trials:.3f}/{fa_1p_jk_only/n_trials:.3f}/{fa_1p_v3/n_trials:.3f} "
            f"(s_eb={np.median(seb_1p):.2f}) | "
            f"2p FA(naive/v3_cal)={fa_2p_raw/n_trials:.3f}/{fa_2p_v3/n_trials:.3f} (s_eb={np.median(seb_2p):.2f})",
            flush=True,
        )
    return out_scen


def _run_rtm_estimators_v3(feat_v3: dict[str, Any], feat_leg: dict[str, Any]) -> dict[str, Any]:
    fb = feat_v3["band_centers_hz"]
    nb = len(fb)
    K_blk = int(feat_v3["K_blk"])

    # Legacy v2 comparator (with hardcoded se_floor=0.15 + legacy 0.08 floor)
    bay_2p_leg = BayesStudentTSRv3(91, 71, 3.0, "gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0,
                                   band_centers_hz=fb, se_floor=0.15, eb_scale=False)
    # v3 calibrated scale-aware models (se_floor=0.0 + Empirical-Bayes dispersion + spatial JK t_df!)
    bay_1p_v3 = BayesStudentTSRv3(91, 1, 3.0, "gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0,
                                  band_centers_hz=fb, fixed_c2_zero=True, se_floor=0.0, eb_scale=True)
    bay_2p_v3 = BayesStudentTSRv3(91, 71, 3.0, "gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0,
                                  band_centers_hz=fb, fixed_c2_zero=False, se_floor=0.0, eb_scale=True)
    bay_2p_v3_s035 = BayesStudentTSRv3(91, 71, 3.0, "gaussian", sigma_a0=0.35, n_a0=41, a0_half_span=4.0,
                                       band_centers_hz=fb, fixed_c2_zero=False, se_floor=0.0, eb_scale=True)
    bay_2p_v3_s100 = BayesStudentTSRv3(91, 71, 3.0, "gaussian", sigma_a0=1.00, n_a0=41, a0_half_span=4.0,
                                       band_centers_hz=fb, fixed_c2_zero=False, se_floor=0.0, eb_scale=True)

    specs = [
        ("BayesT_2p_v2_legacy_floor015", bay_2p_leg, feat_leg, 3, False),
        ("BayesT_1p_v3", bay_1p_v3, feat_v3, 2, True),
        ("BayesT_2p_v3", bay_2p_v3, feat_v3, 3, True),
        ("BayesT_2p_v3_sa0_0p35", bay_2p_v3_s035, feat_v3, 3, True),
        ("BayesT_2p_v3_sa0_1p00", bay_2p_v3_s100, feat_v3, 3, True),
    ]
    out: dict[str, Any] = {}
    for name, mod, ft, npars, use_2d_gate in specs:
        p = mod.predict(ft, None)
        jk_se = _eval_jackknife_se(mod, ft)
        eh = float(p["eta_hat"])
        se_post = float(p["sigma_eta"])
        c2h = float(p["c2_hat"])
        sc2 = float(p["sigma_c2"])
        c2g = max(c2h - 0.5 * sc2, 0.0)
        g2d = compute_2d_calibrated_gate(eh, se_post, jk_se, K_blk, nb, npars, ETA_NULL_MIN_V2)
        se_use = g2d["se_cal_eta"] if use_2d_gate else se_post
        qh, slq = eta_to_q_logstd(eh, se_use, eta_null_thr=0.5)
        p_act_use = g2d["p_act_2d_t"] if use_2d_gate else float(p["p_act_1p5"])
        out[name] = {
            "eta_hat": eh,
            "a0_hat": float(p["a0_hat"]),
            "sigma_eta_post": se_post,
            "spatial_jk_se_eta": float(jk_se),
            "se_cal_eta": float(g2d["se_cal_eta"]),
            "scale_eb": float(p["scale_eb"]),
            "df": int(g2d["df"]),
            "z_snr_vs_zero": float(g2d["z_snr_vs_zero"]),
            "t_stat_vs_1p5": float(g2d["t_stat_vs_eta_min"]),
            "p_act_post_1p5": float(p["p_act_1p5"]),
            "p_act_2d_t": float(g2d["p_act_2d_t"]),
            "p_act_used": float(p_act_use),
            "hard90_active": bool(p_act_use >= 0.90),
            "hard95_active": bool(p_act_use >= 0.95),
            "Q_hat": 1e9 if not np.isfinite(qh) else float(qh),
            "sigma_lnQ": float(slq),
            "c2_hat_1e3": c2h,
            "sigma_c2_1e3": sc2,
            "c2_guard_1e3": float(c2g),
            "ci90_cal_eta": g2d["ci90_cal_eta"],
        }

    # Classical comparators
    for cname, p in [
        ("OLS_SR", predict_ols_sr(feat_v3, None)),
        ("Repo_SR", predict_repo_sr(feat_v3, None)),
        ("Huber_Quad_SR_v3", predict_huber_quad_sr_v3(feat_v3, None, sig_a0_prior=10.0, a0_bound=6.0, se_floor=0.0)),
    ]:
        eh = float(p["eta_hat"])
        se = float(p["sigma_eta"])
        c2h = float(p.get("c2_hat", 0.0) or 0.0)
        sc2 = float(p.get("sigma_c2", 0.0) or 0.0)
        qh, slq = eta_to_q_logstd(eh, se, eta_null_thr=0.5)
        out[cname] = {
            "eta_hat": eh,
            "sigma_eta_post": se,
            "Q_hat": 1e9 if not np.isfinite(qh) else float(qh),
            "sigma_lnQ": float(slq),
            "c2_hat_1e3": c2h,
            "c2_guard_1e3": float(max(c2h - 0.5 * sc2, 0.0)),
            "p_act_used": float(p["p_act_1p5"]),
            "hard95_active": bool(p["p_act_1p5"] >= 0.95),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    res_dir = ROOT / "results"
    arc_dir = res_dir / "v1_prereg_archive"
    arc_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads(V2_SPEC_JSON.read_text(encoding="utf-8"))
    t5 = json.loads(V3_T5_JSON.read_text(encoding="utf-8")) if V3_T5_JSON.exists() else {}

    # Strict well-exclusion assertion (zero well leakage!)
    well_excl = {}
    for ds_key in ("volve25", "volve45"):
        wm = spec[ds_key]["well_exclusion"]
        assert wm["min_dist_F5_m"] >= 300.0 - 1e-6
        assert wm["min_dist_F14_m"] >= 300.0 - 1e-6
        well_excl[ds_key] = wm

    configs = [
        ("volve25", "sb2", [(6.0 + 2.0 * k, 8.0 + 2.0 * k) for k in range(9)]),
        ("volve25", "str", [(6.0 + 2.0 * k, 8.0 + 2.0 * k) for k in range(9)]),
        ("volve45", "dsa", [(6.0 + 3.0 * k, 9.0 + 3.0 * k) for k in range(11)]),
        ("volve45", "sray", [(6.0 + 3.0 * k, 9.0 + 3.0 * k) for k in range(11)]),
    ]

    print("=== [WP-2 Bridge 1/2] Evaluating scale-aware v3 estimators on seq079 background ===", flush=True)
    src2: dict[str, Any] = {}
    null_inputs: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for ds_key, gn, b_edges in configs:
        ds = spec[ds_key]
        freqs = np.asarray(ds["f"], dtype=np.float64)
        gd = ds["geoms"][gn]
        P_blk_win = np.asarray(gd["P_blk_4win"], dtype=np.float64)
        tau_win = np.asarray(gd["tau_4win_s"], dtype=np.float64)
        snr_win = np.asarray(gd["snr_4win"], dtype=np.float64)
        tag = f"{ds_key}_{gn}"
        src2[tag] = {}
        for wm in ("2win", "4win"):
            fv3 = pack_band_alpha_v3(freqs, P_blk_win, tau_win, snr_win, b_edges, mode=wm, apply_legacy_floor=False)
            fleg = pack_band_alpha_v3(freqs, P_blk_win, tau_win, snr_win, b_edges, mode=wm, apply_legacy_floor=True)
            est = _run_rtm_estimators_v3(fv3, fleg)
            src2[tag][wm] = {
                "band_centers_hz": fv3["band_centers_hz"].tolist(),
                "alpha_b": fv3["alpha_b"].tolist(),
                "se_jk_raw": fv3["se_jk_raw"].tolist(),
                "se_alpha_b_v3": fv3["se_alpha_b"].tolist(),
                "se_alpha_b_leg": fleg["se_alpha_b"].tolist(),
                "estimators": est,
            }
            b1 = est["BayesT_1p_v3"]
            b2 = est["BayesT_2p_v3"]
            bl = est["BayesT_2p_v2_legacy_floor015"]
            print(
                f"  [{tag:12s} {wm}] "
                f"leg2p: Q={bl['Q_hat']:.1f} sig={bl['sigma_eta_post']:.2f} p={bl['p_act_used']:.3f}({bl['hard95_active']}) | "
                f"v3_1p: Q={b1['Q_hat']:.1f} se_p={b1['sigma_eta_post']:.2f} jk={b1['spatial_jk_se_eta']:.2f} "
                f"s_eb={b1['scale_eb']:.2f} p2d={b1['p_act_2d_t']:.4f}({b1['hard95_active']}) | "
                f"v3_2p: Q={b2['Q_hat']:.1f} se_p={b2['sigma_eta_post']:.2f} jk={b2['spatial_jk_se_eta']:.2f} "
                f"s_eb={b2['scale_eb']:.2f} c2g={b2['c2_guard_1e3']:.2f} p2d={b2['p_act_2d_t']:.4f}({b2['hard95_active']})",
                flush=True,
            )
            if wm == "2win" and gn in ("sb2", "dsa"):
                null_inputs[ds_key] = (fv3["band_centers_hz"], fv3["se_jk_raw"], fv3["K_blk"])

    print(f"\n=== [WP-2 Bridge 2/2] Running T_RTM_Null ({N_NULL_TRIALS} trials x 2 datasets x 2 regimes) ===", flush=True)
    null_ctrl = {}
    for idx, ds_key in enumerate(("volve25", "volve45")):
        fb, se_jk, kb = null_inputs[ds_key]
        null_ctrl[ds_key] = run_2d_null_monte_carlo(ds_key, fb, se_jk, kb, N_NULL_TRIALS, NULL_SEED + idx * 100)

    manifest = {
        "meta": {
            "project": "rnpe_bayesq_v3_closure_20261208",
            "date": "2026-12-08",
            "source_spectra_json": str(V2_SPEC_JSON),
            "well_exclusion": well_excl,
            "eta_null_min": ETA_NULL_MIN_V2,
            "n_null_trials": N_NULL_TRIALS,
            "runtime_s": time.perf_counter() - t0,
        },
        "t_rtm_null_mc": null_ctrl,
        "source2_seq079_self": src2,
        "source1_external_t5_v3": t5,
    }
    out_p = res_dir / "wp2_v3_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy2(out_p, arc_dir / "wp2_v3_manifest.json")
    print(f"\nSaved {out_p} in {manifest['meta']['runtime_s']:.1f} s (and archived).", flush=True)


if __name__ == "__main__":
    main()
