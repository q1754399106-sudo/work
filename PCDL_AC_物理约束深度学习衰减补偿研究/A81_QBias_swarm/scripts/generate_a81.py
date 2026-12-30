"""Generate the A8.1 independent 30-profile multi-condition synthetic benchmark (CPU float64).

Seed: 81291201 (frozen per PLAN_ZH.md Section 3).
Dimensions: 501 time samples (dt = 2 ms, 0-1 s) x 128 traces (dx = 12.5 m).
Suites:
  - Suite-Q (Q00..Q09, 10 profiles): Q in {25, 35, 50, 75, 110} x 2 geological configs, 30 Hz zero-phase, 15 dB white.
  - Suite-N (N00..N09, 10 profiles): Q in {35, 65} x {white 5/10/20 dB, AR(1)=0.70 10/15 dB}, balanced +/-3 dB SNR mismatch.
  - Suite-W (W00..W09, 10 profiles): 26 Hz (Q=35,50,75), 34 Hz (Q=35,50,75), 30 Hz + 20 deg phase (Q=25,35,50,75), 15 dB white.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch as t
from scipy.signal import hilbert, lfilter

from solvers_a81 import A_mat, DEVICE, DT, N_TIME, ROOT, wmat

SEED = 81291201
N_TRACE = 128
DX = 0.0125  # km (12.5 m)
TIME_S = np.arange(N_TIME, dtype=np.float64) * DT
DIST_KM = np.arange(N_TRACE, dtype=np.float64) * DX


def _apply_constant_phase(section: np.ndarray, phase_deg: float) -> np.ndarray:
    """Apply exact constant phase shift along time axis with zero-padding to avoid wrap-around."""
    if abs(phase_deg) < 1e-12:
        return section.copy()
    pad = 64
    padded = np.pad(section, ((pad, pad), (0, 0)), mode="constant")
    analytic = hilbert(padded, axis=0)
    shifted = (analytic * np.exp(1j * math.radians(phase_deg))).real
    return shifted[pad:-pad, :].copy()


def _stationary_ar1_noise(rng: np.random.Generator, shape: tuple, rho: float) -> np.ndarray:
    """Generate temporally stationary white (rho=0) or AR(1) colored noise with 100-sample burn-in."""
    if abs(rho) < 1e-12:
        return rng.standard_normal(shape)
    burn = 100
    eps = rng.standard_normal((shape[0] + burn, shape[1]))
    colored = lfilter([1.0], [1.0, -float(rho)], eps, axis=0)
    return colored[burn:, :].copy()


def _synthesize_geology_section(
    rng: np.random.Generator,
    freq_hz: float,
    phase_deg: float,
    config_style: int,
) -> tuple[np.ndarray, Dict]:
    """Build a realistic 501x128 unattenuated 2D seismic section with stationary amplitude balance.

    Features:
      - 18 continuous/folded horizons spanning [0.045, 0.955] s with bounded stationary magnitudes U(0.45, 0.90)
        and balanced alternating/random polarities (prevents artificial shallow-vs-deep energy collapse).
      - 1 opposite-polarity thin-bed wedge doublet in [0.32, 0.62] s tapering from 0 to 26-34 ms.
      - 1 localized fault (random position in traces 36..92, random sign throw +/-14..26 ms below t_fault).
      - Sparse laterally-coherent background micro-reflectivity (~12% density, stationary sigma=0.14)
        convolved with exact Ricker W(freq_hz).
    """
    x_norm = np.linspace(-1.0, 1.0, N_TRACE)
    section = np.zeros((N_TIME, N_TRACE), dtype=np.float64)

    n_horizons = 18
    base_times = np.linspace(0.050, 0.945, n_horizons) + rng.uniform(-0.012, 0.012, size=n_horizons)
    base_times = np.sort(np.clip(base_times, 0.035, 0.960))

    # Localized fault parameters
    fault_idx = int(rng.integers(36, 92))
    fault_t0 = float(rng.uniform(0.24, 0.44))
    fault_sign = float(rng.choice([-1.0, 1.0]))
    fault_throw_s = fault_sign * float(rng.uniform(0.014, 0.026))
    fault_mask = (np.arange(N_TRACE) >= fault_idx).astype(np.float64)

    # Gentle anticline / syncline fold template depending on config_style
    fold_center = float(rng.uniform(-0.45, 0.45))
    fold_width = float(rng.uniform(0.42, 0.75))
    fold_shape = np.exp(-((x_norm - fold_center) / fold_width) ** 2)
    if config_style % 2 == 1:
        fold_shape = fold_shape - 0.55 * np.exp(-((x_norm + fold_center) / (0.85 * fold_width)) ** 2)

    global_dip = float(rng.uniform(-0.022, 0.022))
    polarity = float(rng.choice([-1.0, 1.0]))

    horizon_times = []
    for idx, t0 in enumerate(base_times):
        local_dip = global_dip + float(rng.uniform(-0.012, 0.012))
        fold_amp = float(rng.uniform(-0.016, 0.016)) * (0.4 + 0.6 * (idx / max(1, n_horizons - 1)))
        h = t0 + local_dip * x_norm + fold_amp * fold_shape
        if t0 >= fault_t0:
            h = h + fault_throw_s * fault_mask
        h = np.clip(h, 0.020, 0.980)
        horizon_times.append(h)

        # Stationary bounded magnitude + balanced polarity flips
        if rng.random() < 0.65:
            polarity = -polarity
        amp_base = polarity * float(rng.uniform(0.45, 0.90))
        lat_mod = 1.0 + 0.16 * np.sin(math.pi * (x_norm * float(rng.uniform(0.8, 1.8)) + float(rng.uniform(0, 2))))
        amp_tr = amp_base * lat_mod

        # Analytical continuous-time Ricker evaluation (exact spectrum, zero interpolation low-pass)
        u = (math.pi * freq_hz * (TIME_S[:, None] - h[None, :])) ** 2
        section += amp_tr[None, :] * (1.0 - 2.0 * u) * np.exp(-u)

    # Single thin-bed opposite-polarity wedge doublet (analogous to Section_v1/control)
    wedge_t0 = float(rng.uniform(0.34, 0.58))
    wedge_max_thick = float(rng.uniform(0.026, 0.034))
    wedge_dir = float(rng.choice([-1.0, 1.0]))
    wedge_frac = np.clip((0.5 * (1.0 + wedge_dir * x_norm)) / 0.70, 0.0, 1.0)
    wedge_top = np.clip(wedge_t0 + 0.5 * global_dip * x_norm + 0.012 * fold_shape, 0.15, 0.85)
    wedge_bot = np.clip(wedge_top + wedge_max_thick * wedge_frac, 0.15, 0.88)
    wedge_amp = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.65, 0.85))
    for h_w, sgn in ((wedge_top, 1.0), (wedge_bot, -1.0)):
        u = (math.pi * freq_hz * (TIME_S[:, None] - h_w[None, :])) ** 2
        section += (sgn * wedge_amp) * (1.0 - 2.0 * u) * np.exp(-u)

    # Sparse stationary background reflectivity (exact W(freq_hz) convolution)
    r_bg = np.zeros((N_TIME, N_TRACE), dtype=np.float64)
    mask_bg = rng.random((N_TIME - 30, N_TRACE)) < 0.12
    raw_bg = rng.normal(0.0, 0.14, size=(N_TIME - 30, N_TRACE)) * mask_bg
    # Mild 3-trace lateral correlation for geologic continuity
    r_bg[15:-15, :] = 0.25 * np.roll(raw_bg, 1, axis=1) + 0.50 * raw_bg + 0.25 * np.roll(raw_bg, -1, axis=1)
    W_np = wmat(freq_hz).cpu().numpy()
    section += W_np @ r_bg

    # Constant phase rotation if requested (Suite-W)
    section = _apply_constant_phase(section, phase_deg)

    # Diagnostics on unattenuated reference
    e_sh = float(np.mean(section[:150] ** 2))
    e_mid = float(np.mean(section[150:350] ** 2))
    e_dp = float(np.mean(section[350:] ** 2))
    f_sh = np.fft.rfftfreq(150, DT)
    f_dp = np.fft.rfftfreq(N_TIME - 350, DT)
    P_sh = np.abs(np.fft.rfft(section[:150], axis=0)) ** 2
    P_dp = np.abs(np.fft.rfft(section[350:], axis=0)) ** 2
    fc_sh = float((f_sh[:, None] * P_sh).sum() / P_sh.sum())
    fc_dp = float((f_dp[:, None] * P_dp).sum() / P_dp.sum())

    geo_meta = {
        "n_horizons": n_horizons,
        "fault_idx": fault_idx,
        "fault_t0_s": round(fault_t0, 4),
        "fault_throw_s": round(fault_throw_s, 4),
        "wedge_t0_s": round(wedge_t0, 4),
        "wedge_max_thick_s": round(wedge_max_thick, 4),
        "E_shallow": round(e_sh, 5),
        "E_middle": round(e_mid, 5),
        "E_deep": round(e_dp, 5),
        "E_deep_over_shallow": round(e_dp / max(e_sh, 1e-12), 4),
        "fc_shallow_hz": round(fc_sh, 2),
        "fc_deep_hz": round(fc_dp, 2),
    }
    return section, geo_meta


def build_specs() -> List[Dict]:
    """Pre-registered 30-profile test matrix (Suite-Q: 10, Suite-N: 10, Suite-W: 10)."""
    specs: List[Dict] = []

    # Suite-Q: Q in {25, 35, 50, 75, 110} x 2 geological configs, 30 Hz, 0 deg, 15 dB white
    q_scan = [25.0, 35.0, 50.0, 75.0, 110.0]
    for cfg in range(2):
        for j, q_val in enumerate(q_scan):
            idx = cfg * 5 + j
            specs.append(
                {
                    "tag": f"Q{idx:02d}",
                    "suite": "Q",
                    "subgroup": f"Q={int(q_val)}",
                    "true_q": q_val,
                    "actual_db": 15.0,
                    "db_err": 0.0,
                    "assumed_db": 15.0,
                    "ar1": 0.0,
                    "true_freq": 30.0,
                    "true_phase_deg": 0.0,
                    "config_style": cfg,
                }
            )

    # Suite-N: Q in {35, 65} x {white 5/10/20 dB, AR(1)=0.70 10/15 dB}, balanced +/-3 dB mismatch
    noise_conds = [
        ("white_5dB", 5.0, 0.0),
        ("white_10dB", 10.0, 0.0),
        ("white_20dB", 20.0, 0.0),
        ("ar1_10dB", 10.0, 0.70),
        ("ar1_15dB", 15.0, 0.70),
    ]
    db_errs_q35 = [3.0, -3.0, 3.0, -3.0, 3.0]
    db_errs_q65 = [-3.0, 3.0, -3.0, 3.0, -3.0]
    for qi, (q_val, errs) in enumerate([(35.0, db_errs_q35), (65.0, db_errs_q65)]):
        for ni, (sub_lbl, actual_db, ar1) in enumerate(noise_conds):
            idx = qi * 5 + ni
            err = errs[ni]
            specs.append(
                {
                    "tag": f"N{idx:02d}",
                    "suite": "N",
                    "subgroup": sub_lbl,
                    "true_q": q_val,
                    "actual_db": actual_db,
                    "db_err": err,
                    "assumed_db": actual_db + err,
                    "ar1": ar1,
                    "true_freq": 30.0,
                    "true_phase_deg": 0.0,
                    "config_style": idx % 2,
                }
            )

    # Suite-W: wavelet frequency (26 / 34 Hz) or constant 20 deg phase shift; solver assumes 30 Hz zero-phase
    w_defs = [
        ("freq_26Hz", 35.0, 26.0, 0.0),
        ("freq_26Hz", 50.0, 26.0, 0.0),
        ("freq_26Hz", 75.0, 26.0, 0.0),
        ("freq_34Hz", 35.0, 34.0, 0.0),
        ("freq_34Hz", 50.0, 34.0, 0.0),
        ("freq_34Hz", 75.0, 34.0, 0.0),
        ("phase_20deg", 25.0, 30.0, 20.0),
        ("phase_20deg", 35.0, 30.0, 20.0),
        ("phase_20deg", 50.0, 30.0, 20.0),
        ("phase_20deg", 75.0, 30.0, 20.0),
    ]
    for idx, (sub_lbl, q_val, f_val, ph_val) in enumerate(w_defs):
        specs.append(
            {
                "tag": f"W{idx:02d}",
                "suite": "W",
                "subgroup": sub_lbl,
                "true_q": q_val,
                "actual_db": 15.0,
                "db_err": 0.0,
                "assumed_db": 15.0,
                "ar1": 0.0,
                "true_freq": f_val,
                "true_phase_deg": ph_val,
                "config_style": idx % 2,
            }
        )

    assert len(specs) == 30
    return specs


@t.no_grad()
def main() -> None:
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    specs = build_specs()
    manifest: List[Dict] = []

    for sp in specs:
        ref, geo_meta = _synthesize_geology_section(
            rng=rng,
            freq_hz=sp["true_freq"],
            phase_deg=sp["true_phase_deg"],
            config_style=sp["config_style"],
        )
        A_np = A_mat(100.0 / sp["true_q"]).cpu().numpy()
        clean = A_np @ ref
        n_raw = _stationary_ar1_noise(rng, clean.shape, sp["ar1"])
        noise = n_raw * (np.linalg.norm(clean) / np.linalg.norm(n_raw)) * (10.0 ** (-sp["actual_db"] / 20.0))
        obs = clean + noise
        obs_snr_check = float(20.0 * np.log10(np.linalg.norm(clean) / np.linalg.norm(obs - clean)))
        assert abs(obs_snr_check - sp["actual_db"]) < 1e-10

        out_path = data_dir / f"{sp['tag']}.npz"
        np.savez(
            out_path,
            reference=ref,
            attenuated=clean,
            noise=noise,
            observed=obs,
            time_s=TIME_S,
            distance_km=DIST_KM,
            true_q=np.float64(sp["true_q"]),
            actual_db=np.float64(sp["actual_db"]),
            assumed_db=np.float64(sp["assumed_db"]),
            db_err=np.float64(sp["db_err"]),
            ar1=np.float64(sp["ar1"]),
            true_freq=np.float64(sp["true_freq"]),
            true_phase_deg=np.float64(sp["true_phase_deg"]),
            seed=np.int64(SEED),
        )
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        entry = {
            **sp,
            "shape": list(obs.shape),
            "dt_s": DT,
            "dx_km": DX,
            "seed": SEED,
            "obs_snr_check_db": round(obs_snr_check, 6),
            "sha256": sha,
            **geo_meta,
        }
        manifest.append(entry)
        print(
            f"{sp['tag']} [{sp['suite']}:{sp['subgroup']:11s}] Q={sp['true_q']:5.1f} "
            f"db={sp['actual_db']:4.1f}(assm={sp['assumed_db']:4.1f}) f0={sp['true_freq']:4.1f} ph={sp['true_phase_deg']:4.1f} | "
            f"dp/sh={geo_meta['E_deep_over_shallow']:.2f} fc={geo_meta['fc_shallow_hz']:.1f}/{geo_meta['fc_deep_hz']:.1f}Hz"
        )

    (data_dir / "manifest.json").write_text(
        json.dumps({"seed": SEED, "n_profiles": len(manifest), "profiles": manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Generated {len(manifest)} profiles in {data_dir} (seed={SEED}).")


if __name__ == "__main__":
    main()
