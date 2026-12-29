"""Multi-Survey Supervised Pretraining & Zero-Leakage OOD/ZIC/Volve Dataset Suite.

Strictly enforces survey-level zero leakage:
- Train / Val / Test_ID: 6 procedural geological survey families (disjoint master seeds),
  with per-section randomized unknown source wavelets (f0 in [20, 38] Hz, phase in [-40, +40] deg),
  5 spatially-varying Q(t,x) archetypes in [20, 150], and 3 noise regimes (white, colored spatially
  correlated heavy-tail, and conflicting-dip coherent + colored).
- OOD Real-Geology Surveys (100% unseen during training):
  * T2a: Marmousi-II (10 disjoint 128-trace sections x {VarQ+White, VarQ+Colored} + full m680 C2)
  * T2b: Viking Graben (16 disjoint 128-trace sections x {VarQ+White, VarQ+Colored})
- Zero-Inverse-Crime (ZIC) Suites:
  * T3a: 3-Mechanism GSLS viscoelastic spatially-varying Q(t, x) (15 procedural + 15 real-geology)
  * T3b: Volve semi-synthetic real noise C4a (1 ms Futterman -> 4 ms + real Volve inline 10041 noise)
- Field Transfer Suite:
  * T4: Volve 10 real deviated wells (all 10 wells including hard well F-14, native dt = 4 ms)
- Diagnostic Ambiguity Probe:
  * P1: Matched mid-depth frequency pairs (low-f0 high-Q vs high-f0 low-Q) to test global vs local cues.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter
from scipy.signal import resample_poly

from physics_jointq import (
    add_colored_correlated_noise_snr,
    add_white_gaussian_noise_snr,
    apply_gsls_2d,
    apply_wang_2d,
    build_attenuation_matrix,
    compute_cumulative_tstar,
    estimate_coherence_band,
    ricker_wavelet,
    sample_random_wavelet,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_JSON = ROOT / "config.json"

SURVEY_FAMILIES: Tuple[str, ...] = (
    "MarineLayeredFold",
    "FaultedGraben",
    "ChannelUnconformity",
    "SteepThrustSalt",
    "ThinBedTurbidite",
    "ComplexComposite",
)

Q_ARCHETYPES: Tuple[str, ...] = (
    "LayeredCompaction",
    "GasChimneyAnomaly",
    "FaultCompartmentQ",
    "Smooth2DRandomField",
    "QuasiConstantQ",
)

VOLVE_10_WELLS: Tuple[str, ...] = (
    "F-1", "F-1_A", "F-4", "F-5", "F-11_A", "F-11_T2", "F-12", "F-14", "F-15", "F-15_A"
)
VOLVE_SPATIAL_GROUPS: Dict[str, Tuple[str, ...]] = {
    "F-1": ("F-1", "F-1_A"),
    "F-11_A": ("F-11_A",),
    "F-11_T2": ("F-11_T2", "F-14"),
    "F-12": ("F-12",),
    "F-15": ("F-15",),
    "F-15_A": ("F-15_A",),
    "F-4": ("F-4",),
    "F-5": ("F-5",),
}


def load_config(path: Optional[Path] = None) -> Dict[str, object]:
    p = path or CONFIG_JSON
    return json.loads(p.read_text(encoding="utf-8"))


# ============================================================================
# 1. Procedural Multi-Survey Geological Reflectivity Generator (6 Families)
# ============================================================================

def _convolve_section_wavelet(refl: np.ndarray, wav: np.ndarray) -> np.ndarray:
    nt, nx = refl.shape
    D = np.empty((nt, nx), dtype=np.float64)
    for j in range(nx):
        D[:, j] = np.convolve(refl[:, j], wav, mode="same")
    # Standardize section RMS to ~0.35 (well-scaled, preserves relative shallow/deep contrast)
    rms = max(float(np.sqrt(np.mean(D ** 2))), 1e-12)
    return D * (0.35 / rms)


def _place_reflectors_on_horizon(
    refl: np.ndarray, t_hor: np.ndarray, amp: np.ndarray
) -> None:
    """Linearly splat sub-sample horizon reflection coefficients into 2D grid (nt, nx)."""
    nt, nx = refl.shape
    i0 = np.floor(t_hor).astype(np.int64)
    fr = t_hor - i0
    cols = np.arange(nx, dtype=np.int64)
    m0 = (i0 >= 0) & (i0 < nt)
    m1 = (i0 + 1 >= 0) & (i0 + 1 < nt)
    if np.any(m0):
        np.add.at(refl, (i0[m0], cols[m0]), amp[m0] * (1.0 - fr[m0]))
    if np.any(m1):
        np.add.at(refl, (i0[m1] + 1, cols[m1]), amp[m1] * fr[m1])


def generate_geological_reflectivity(
    family: str, nt: int, nx: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate realistic 2D reflectivity r(t, x) for one of 6 distinct geological survey families."""
    x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    t_grid = np.linspace(0.0, 1.0, nt, dtype=np.float64)[:, None]
    refl = np.zeros((nt, nx), dtype=np.float64)

    # Background folding warp field shared across strata
    n_harm = int(rng.integers(2, 5))
    fold = np.zeros(nx, dtype=np.float64)
    for _ in range(n_harm):
        k = float(rng.uniform(0.6, 3.2))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        amp_f = float(rng.uniform(2.0, 12.0))
        fold += amp_f * np.sin(2.0 * np.pi * k * x + ph)
    tilt = float(rng.uniform(-22.0, 22.0)) * (x - 0.5)

    def _add_strata(n_layers: int, dip_scale: float = 1.0, amp_scale: float = 1.0, t_lo: float = 0.03, t_hi: float = 0.97, fault_list=None):
        t0s = np.sort(rng.uniform(t_lo * nt, t_hi * nt, size=n_layers))
        for t0 in t0s:
            depth_frac = t0 / nt
            # Gently varying dip and lateral thickness pinch-out
            pinch = float(rng.uniform(-10.0, 10.0)) * depth_frac * (x - 0.5)
            local_warp = dip_scale * (0.4 + 0.8 * depth_frac) * fold + dip_scale * tilt + pinch
            t_hor = t0 + local_warp
            if fault_list:
                for fx, fslope, throw in fault_list:
                    # Fault plane: x_f(t) = fx + fslope * (t / nt - 0.5)
                    x_f = fx + fslope * (t0 / nt - 0.5)
                    t_hor = t_hor + np.where(x > x_f, throw, 0.0)
            base_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.28) * amp_scale)
            lat_mod = 1.0 + 0.25 * np.sin(2.0 * np.pi * float(rng.uniform(0.5, 2.5)) * x + float(rng.uniform(0, 6.28)))
            _place_reflectors_on_horizon(refl, t_hor, base_amp * lat_mod)

    if family == "MarineLayeredFold":
        _add_strata(int(rng.integers(32, 56)), dip_scale=0.85, amp_scale=1.0)
        # Mild background micro-reflectivity
        refl += gaussian_filter(rng.normal(0.0, 0.015, size=(nt, nx)), sigma=(0.0, 1.5))

    elif family == "FaultedGraben":
        n_faults = int(rng.integers(1, 5))
        faults = []
        fx_list = np.sort(rng.uniform(0.18, 0.82, size=n_faults))
        for fx in fx_list:
            fslope = float(rng.uniform(-0.22, 0.22))
            throw = float(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 16.0))
            faults.append((float(fx), fslope, throw))
        _add_strata(int(rng.integers(34, 58)), dip_scale=0.95, amp_scale=1.0, fault_list=faults)
        # Weak fault-plane reflection
        for fx, fslope, _ in faults:
            if rng.random() < 0.5:
                for ti in range(int(0.1 * nt), int(0.9 * nt)):
                    xf = int(round((fx + fslope * (ti / nt - 0.5)) * (nx - 1)))
                    if 0 <= xf < nx:
                        refl[ti, xf] += float(rng.uniform(-0.08, 0.08))

    elif family == "ChannelUnconformity":
        t_unc = float(rng.uniform(0.32, 0.62) * nt)
        unc_hor = t_unc + 6.0 * np.sin(2.0 * np.pi * float(rng.uniform(0.5, 1.8)) * x + float(rng.uniform(0, 6.28)))
        # Lower dipping sequence truncated by unconformity
        r_low = np.zeros((nt, nx), dtype=np.float64)
        low_tilt = float(rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 60.0)) * (x - 0.5)
        for t0 in rng.uniform(0.25 * nt, 1.15 * nt, size=int(rng.integers(22, 36))):
            _place_reflectors_on_horizon(r_low, t0 + low_tilt + 0.5 * fold, np.full(nx, float(rng.choice([-1, 1]) * rng.uniform(0.08, 0.26))))
        # Upper flat/gently folded sequence
        r_up = np.zeros((nt, nx), dtype=np.float64)
        for t0 in rng.uniform(0.03 * nt, 0.65 * nt, size=int(rng.integers(16, 28))):
            _place_reflectors_on_horizon(r_up, t0 + 0.45 * fold, np.full(nx, float(rng.choice([-1, 1]) * rng.uniform(0.07, 0.24))))
        ti_grid = np.arange(nt, dtype=np.float64)[:, None]
        refl = np.where(ti_grid > unc_hor[None, :], r_low, r_up)
        # Strong unconformity reflector itself
        _place_reflectors_on_horizon(refl, unc_hor, np.full(nx, float(rng.choice([-1, 1]) * rng.uniform(0.22, 0.35))))
        # 1-3 buried fluvial channels / bright spots
        for _ in range(int(rng.integers(1, 4))):
            xc = float(rng.uniform(0.18, 0.82))
            xw = float(rng.uniform(0.06, 0.16))
            tc = float(rng.uniform(0.18, 0.82) * nt)
            ch_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.24, 0.38))
            env = np.exp(-0.5 * ((x - xc) / xw) ** 2)
            thick = float(rng.uniform(3.0, 7.5)) * env
            _place_reflectors_on_horizon(refl, tc - 0.5 * thick, ch_amp * env)
            _place_reflectors_on_horizon(refl, tc + 0.5 * thick, -0.9 * ch_amp * env)

    elif family == "SteepThrustSalt":
        # Steeply dipping strata + high-impedance intrusive dome / salt body
        steep_tilt = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 80.0)) * (x - 0.5)
        for t0 in rng.uniform(-0.15 * nt, 1.15 * nt, size=int(rng.integers(32, 52))):
            t_hor = t0 + steep_tilt + 0.9 * fold
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.08, 0.26))
            _place_reflectors_on_horizon(refl, t_hor, np.full(nx, amp))
        # Salt/intrusion dome masking interior reflectors & adding crisp boundary reflections
        xc = float(rng.uniform(0.25, 0.75))
        xw = float(rng.uniform(0.14, 0.28))
        t_top = float(rng.uniform(0.35, 0.65) * nt)
        dome_top = t_top + (0.65 * nt) * ((x - xc) / max(xw, 0.08)) ** 2
        ti_grid = np.arange(nt, dtype=np.float64)[:, None]
        inside = ti_grid > dome_top[None, :]
        refl = np.where(inside, refl * 0.15, refl)
        valid_top = dome_top < nt - 2
        if np.any(valid_top):
            _place_reflectors_on_horizon(refl, np.where(valid_top, dome_top, -10.0), np.where(valid_top, 0.34, 0.0))

    elif family == "ThinBedTurbidite":
        # Dense thin-bedded intercalated reflectors (strong vertical tuning interference)
        n_thin = int(rng.integers(85, 145))
        _add_strata(n_thin, dip_scale=0.65, amp_scale=0.72)
        # Add a few strong marker beds
        _add_strata(int(rng.integers(5, 10)), dip_scale=0.65, amp_scale=1.35)

    elif family == "ComplexComposite":
        n_faults = int(rng.integers(1, 4))
        faults = [
            (float(fx), float(rng.uniform(-0.2, 0.2)), float(rng.choice([-1, 1]) * rng.uniform(5.0, 14.0)))
            for fx in np.sort(rng.uniform(0.2, 0.8, size=n_faults))
        ]
        _add_strata(int(rng.integers(40, 68)), dip_scale=1.15, amp_scale=1.0, fault_list=faults)
        # Bright spot reservoir
        xc = float(rng.uniform(0.25, 0.75))
        xw = float(rng.uniform(0.08, 0.18))
        tc = float(rng.uniform(0.25, 0.75) * nt)
        env = np.exp(-0.5 * ((x - xc) / xw) ** 2)
        _place_reflectors_on_horizon(refl, tc + 0.5 * fold, 0.30 * env)
        _place_reflectors_on_horizon(refl, tc + 0.5 * fold + 4.5, -0.28 * env)
    else:
        raise ValueError(f"Unknown survey family: {family}")

    # Subtle continuous background reflectivity so every depth window carries some spectral signal
    # (prevents mathematically ill-posed completely empty dead zones while remaining realistic)
    bg = gaussian_filter(rng.normal(0.0, 0.012, size=(nt, nx)), sigma=(0.0, 2.0))
    return np.clip(refl + bg, -0.45, 0.45)


# ============================================================================
# 2. Diverse Spatially & Temporally Varying Q(t, x) Generator (5 Archetypes)
# ============================================================================

def generate_q_field(
    archetype: str,
    nt: int,
    nx: int,
    rng: np.random.Generator,
    q_min: float = 20.0,
    q_max: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate physical Q(t, x) in [q_min, q_max] and binary low-Q anomaly mask (Q < 42 & below bg-15)."""
    t = np.linspace(0.0, 1.0, nt, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 1.0, nx, dtype=np.float64)[None, :]
    anomaly_mask = np.zeros((nt, nx), dtype=bool)

    if archetype == "LayeredCompaction":
        q_top = float(rng.uniform(25.0, 65.0))
        q_bot = float(rng.uniform(max(q_top + 15.0, 65.0), 145.0))
        lat_slope = float(rng.uniform(-22.0, 22.0))
        wave = float(rng.uniform(-12.0, 12.0)) * np.sin(np.pi * float(rng.uniform(0.8, 2.0)) * x + float(rng.uniform(0, 6.28)))
        # Work in smooth 1/Q space or Q space then smooth
        Q = q_top + (q_bot - q_top) * (t ** float(rng.uniform(0.7, 1.5))) + lat_slope * (x - 0.5) + wave
        Q = gaussian_filter(np.clip(Q, q_min, q_max), sigma=(8.0, 6.0))

    elif archetype == "GasChimneyAnomaly":
        q_bg_top = float(rng.uniform(65.0, 105.0))
        q_bg_bot = float(rng.uniform(max(q_bg_top + 5.0, 85.0), 145.0))
        Q_bg = q_bg_top + (q_bg_bot - q_bg_top) * t + float(rng.uniform(-10.0, 10.0)) * (x - 0.5)
        n_anom = int(rng.integers(1, 3))
        Q = Q_bg.copy()
        for _ in range(n_anom):
            tc = float(rng.uniform(0.22, 0.65))
            xc = float(rng.uniform(0.20, 0.80))
            st = float(rng.uniform(0.10, 0.22))
            sx = float(rng.uniform(0.10, 0.22))
            tilt_a = float(rng.uniform(-0.35, 0.35))
            dx_rot = (x - xc) - tilt_a * (t - tc)
            g = np.exp(-0.5 * (((t - tc) / st) ** 2 + (dx_rot / sx) ** 2))
            q_target = float(rng.uniform(20.0, 36.0))
            drop = np.maximum(Q_bg - q_target, 20.0)
            Q = Q - drop * g
            anomaly_mask |= (g >= 0.45)
        Q = gaussian_filter(np.clip(Q, q_min, q_max), sigma=(5.0, 4.0))

    elif archetype == "FaultCompartmentQ":
        xf0 = float(rng.uniform(0.28, 0.72))
        fslope = float(rng.uniform(-0.30, 0.30))
        width = float(rng.uniform(0.03, 0.08))
        q_left = float(rng.uniform(24.0, 58.0))
        q_right = float(rng.uniform(75.0, 145.0))
        if rng.random() < 0.5:
            q_left, q_right = q_right, q_left
        s = 1.0 / (1.0 + np.exp(-((x - (xf0 + fslope * (t - 0.5))) / width)))
        vert_grad = float(rng.uniform(5.0, 30.0)) * (t - 0.5)
        Q = (1.0 - s) * q_left + s * q_right + vert_grad
        Q = gaussian_filter(np.clip(Q, q_min, q_max), sigma=(5.0, 3.0))
        anomaly_mask = Q < 45.0

    elif archetype == "Smooth2DRandomField":
        # Generate smooth field in beta = 100/Q space so low-Q zones are well-represented
        raw = rng.normal(0.0, 1.0, size=(nt, nx))
        st = float(rng.uniform(18.0, 38.0))
        sx = float(rng.uniform(10.0, 24.0))
        sm = gaussian_filter(raw, sigma=(st, sx), mode="reflect")
        sm = (sm - np.mean(sm)) / max(float(np.std(sm)), 1e-8)
        beta_mean = float(rng.uniform(1.1, 2.8))
        beta_amp = float(rng.uniform(0.45, 1.25))
        beta = np.clip(beta_mean + beta_amp * sm, 100.0 / q_max, 100.0 / q_min)
        Q = 100.0 / beta
        anomaly_mask = Q < 42.0

    elif archetype == "QuasiConstantQ":
        q0 = float(np.exp(rng.uniform(math.log(24.0), math.log(135.0))))
        pert = gaussian_filter(rng.normal(0.0, 1.0, size=(nt, nx)), sigma=(28.0, 18.0))
        pert = pert / max(float(np.std(pert)), 1e-8) * (0.04 * q0)
        Q = np.clip(q0 + pert, q_min, q_max)
        anomaly_mask = Q < 40.0

    else:
        raise ValueError(f"Unknown Q archetype: {archetype}")

    return np.clip(Q, q_min, q_max).astype(np.float64), anomaly_mask


# ============================================================================
# 3. Single Section Synthesis & Multi-Survey Split Generators
# ============================================================================

def synthesize_section(
    family: str,
    q_archetype: str,
    noise_regime: str,
    snr_db: float,
    nt: int,
    nx: int,
    dt: float,
    f_ref_hz: float,
    rng: np.random.Generator,
    use_gsls: bool = False,
    custom_refl: Optional[np.ndarray] = None,
    custom_q: Optional[np.ndarray] = None,
    custom_anom: Optional[np.ndarray] = None,
    custom_wavelet: Optional[Tuple[np.ndarray, Dict[str, object]]] = None,
) -> Dict[str, object]:
    if custom_refl is not None:
        refl = np.asarray(custom_refl, dtype=np.float64)
    else:
        refl = generate_geological_reflectivity(family, nt=nt, nx=nx, rng=rng)

    if custom_wavelet is not None:
        wav, wmeta = custom_wavelet
    else:
        wav, wmeta = sample_random_wavelet(rng, dt=dt)

    D_sta = _convolve_section_wavelet(refl, wav)

    if custom_q is not None:
        Q_field = np.asarray(custom_q, dtype=np.float64)
        anom_mask = custom_anom if custom_anom is not None else (Q_field < 42.0)
    else:
        Q_field, anom_mask = generate_q_field(q_archetype, nt=nt, nx=nx, rng=rng)

    if use_gsls:
        D_clean_att, gsls_diag = apply_gsls_2d(D_sta, Q_field, dt=dt, relax_freqs_hz=(5.0, 22.0, 85.0), f_ref_hz=250.0)
        D_wang_ref = apply_wang_2d(D_sta, Q_field, dt=dt, f_ref=f_ref_hz)
        fwd_mismatch = float(np.linalg.norm(D_clean_att - D_wang_ref) / max(float(np.linalg.norm(D_clean_att)), 1e-12))
    else:
        D_clean_att = apply_wang_2d(D_sta, Q_field, dt=dt, f_ref=f_ref_hz)
        gsls_diag = {}
        fwd_mismatch = 0.0

    if noise_regime == "white":
        D_obs = add_white_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng)
    elif noise_regime == "colored_corr":
        D_obs = add_colored_correlated_noise_snr(
            D_clean_att,
            dt=dt,
            snr_db=snr_db,
            rng=rng,
            band_hz=(8.0, 85.0),
            sigma_x=float(rng.uniform(1.2, 3.2)),
            student_df=float(rng.uniform(3.0, 6.0)),
            spike_frac=0.002,
            add_coherent=False,
        )
    elif noise_regime == "colored_coherent":
        D_obs = add_colored_correlated_noise_snr(
            D_clean_att,
            dt=dt,
            snr_db=snr_db,
            rng=rng,
            band_hz=(8.0, 85.0),
            sigma_x=float(rng.uniform(1.2, 3.0)),
            student_df=float(rng.uniform(3.0, 6.0)),
            spike_frac=0.002,
            add_coherent=True,
            coherent_frac=float(rng.uniform(0.25, 0.50)),
        )
    else:
        raise ValueError(f"Unknown noise regime: {noise_regime}")

    # Normalize observation by its RMS so all networks see O(1) inputs without label leakage
    amp_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-12)
    D_obs_n = (D_obs / amp_scale).astype(np.float32)
    D_sta_n = (D_sta / amp_scale).astype(np.float32)
    D_clean_n = (D_clean_att / amp_scale).astype(np.float32)
    beta_true = (100.0 / Q_field).astype(np.float32)
    tstar_true = compute_cumulative_tstar(1.0 / Q_field, dt=dt).astype(np.float32)

    meta = {
        "family": family,
        "q_archetype": q_archetype,
        "noise_regime": noise_regime,
        "snr_db": float(snr_db),
        "use_gsls": bool(use_gsls),
        "rel_forward_mismatch": float(fwd_mismatch),
        "amp_scale": float(amp_scale),
        "q_min": float(np.min(Q_field)),
        "q_max": float(np.max(Q_field)),
        "q_harm_mean": float(1.0 / np.mean(1.0 / Q_field)),
        "has_anom": bool(np.any(anom_mask)),
        **wmeta,
    }
    if gsls_diag:
        meta["gsls_diag"] = gsls_diag

    return {
        "D_obs": D_obs_n,
        "D_sta": D_sta_n,
        "D_clean_att": D_clean_n,
        "beta_true": beta_true,
        "tstar_true": tstar_true,
        "anom_mask": anom_mask.astype(np.uint8),
        "meta": meta,
    }


def _pack_samples(samples: List[Dict[str, object]], out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{name}.npz"
    meta_path = out_dir / f"{name}_meta.json"
    np.savez(
        npz_path,
        D_obs=np.stack([s["D_obs"] for s in samples], axis=0),
        D_sta=np.stack([s["D_sta"] for s in samples], axis=0),
        D_clean_att=np.stack([s["D_clean_att"] for s in samples], axis=0),
        beta_true=np.stack([s["beta_true"] for s in samples], axis=0),
        tstar_true=np.stack([s["tstar_true"] for s in samples], axis=0),
        anom_mask=np.stack([s["anom_mask"] for s in samples], axis=0),
    )
    meta_path.write_text(json.dumps([s["meta"] for s in samples], indent=2, ensure_ascii=False), encoding="utf-8")
    return npz_path


def _extract_real_vp_reflectivity_patches(
    vp_full: np.ndarray,
    dx_m: float,
    nt: int = 256,
    nx_patch: int = 128,
    dt: float = 0.004,
    t_start_s: float = 0.45,
) -> List[np.ndarray]:
    """Convert a real 2D depth velocity model Vp(z, x) into disjoint time-domain reflectivity patches."""
    nz, nx_total = vp_full.shape
    twt_depth = np.zeros((nz, nx_total), dtype=np.float64)
    twt_depth[1:, :] = np.cumsum(2.0 * dx_m / (0.5 * (vp_full[:-1, :] + vp_full[1:, :])), axis=0)
    # Build at fine 1 ms grid first, then anti-aliased decimate to 4 ms to prevent aliasing
    dt_fine = 0.001
    nt_fine = nt * 4
    t_query = float(t_start_s) + np.arange(nt_fine, dtype=np.float64) * dt_fine
    vp_time = np.empty((nt_fine, nx_total), dtype=np.float64)
    for j in range(nx_total):
        vp_time[:, j] = np.interp(t_query, twt_depth[:, j], vp_full[:, j])
    imp = np.power(np.maximum(vp_time, 1000.0), 1.25)
    refl_fine = np.zeros_like(imp)
    refl_fine[1:, :] = np.clip((imp[1:, :] - imp[:-1, :]) / np.maximum(imp[1:, :] + imp[:-1, :], 1e-12), -0.35, 0.35)
    # Anti-aliased downsampling 4x (1 ms -> 4 ms)
    refl_4ms = resample_poly(refl_fine, up=1, down=4, axis=0)[:nt, :]

    patches: List[np.ndarray] = []
    n_patches = nx_total // nx_patch
    for p in range(n_patches):
        x0 = p * nx_patch
        patches.append(refl_4ms[:, x0 : x0 + nx_patch].copy())
    return patches


def generate_all_datasets(config: Optional[Dict[str, object]] = None, force: bool = False) -> Dict[str, str]:
    """Generate and cache all multi-survey Train/Val/Test_ID/OOD/ZIC/Probe datasets on D drive."""
    cfg = config if config is not None else load_config()
    cache_dir = Path(str(cfg["cache_dir"])) / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "dataset_manifest.json"
    if manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    grid = cfg["grid"]  # type: ignore[index]
    splits = cfg["dataset_splits"]  # type: ignore[index]
    dpaths = cfg["data_paths"]  # type: ignore[index]
    nt = int(grid["nt"])
    nx = int(grid["nx"])
    dt = float(grid["dt"])
    f_ref = float(grid["f_ref_hz"])

    def _sample_q_arch(rng: np.random.Generator) -> str:
        probs = [0.22, 0.28, 0.18, 0.17, 0.15]
        return str(rng.choice(Q_ARCHETYPES, p=probs))

    def _sample_noise_regime(rng: np.random.Generator) -> str:
        probs = [0.35, 0.45, 0.20]
        return str(rng.choice(["white", "colored_corr", "colored_coherent"], p=probs))

    manifest: Dict[str, str] = {}

    # 1. Train (N = 1200, balanced across 6 survey families, shuffled deterministically so prefixes 60/240 are balanced!)
    rng_tr = np.random.default_rng(int(splits["train_seed"]))
    n_train = int(splits["n_train_full"])
    tr_samples: List[Dict[str, object]] = []
    for idx in range(n_train):
        fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
        qa = _sample_q_arch(rng_tr)
        nr = _sample_noise_regime(rng_tr)
        snr = float(rng_tr.uniform(2.0, 20.0))
        tr_samples.append(synthesize_section(fam, qa, nr, snr, nt, nx, dt, f_ref, rng_tr))
        if (idx + 1) % 300 == 0 or (idx + 1) == n_train:
            print(f"   [DataGen] train {idx + 1}/{n_train}", flush=True)
    manifest["train"] = str(_pack_samples(tr_samples, cache_dir, "train_1200"))

    # 2. Val (N = 120, balanced across 6 survey families)
    rng_va = np.random.default_rng(int(splits["val_seed"]))
    n_val = int(splits["n_val"])
    va_samples: List[Dict[str, object]] = []
    for idx in range(n_val):
        fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
        qa = _sample_q_arch(rng_va)
        nr = _sample_noise_regime(rng_va)
        snr = float(rng_va.uniform(2.0, 18.0))
        va_samples.append(synthesize_section(fam, qa, nr, snr, nt, nx, dt, f_ref, rng_va))
    manifest["val"] = str(_pack_samples(va_samples, cache_dir, "val_120"))

    # 3. Test_ID (N = 120 = 4 structured regimes x 30 sections)
    rng_id = np.random.default_rng(int(splits["test_id_seed"]))
    n_per = int(splits["n_test_id_per_regime"])
    id_samples: List[Dict[str, object]] = []
    regime_specs = [
        ("T1a_White_5_15dB", "white", (5.0, 15.0), None),
        ("T1b_ColoredCorr_5_15dB", "colored_mix", (5.0, 15.0), None),
        ("T1c_GasChimney_Colored", "colored_mix", (5.0, 14.0), "GasChimneyAnomaly"),
        ("T1d_SevereNoise_0_5dB", "colored_mix", (0.0, 5.0), None),
    ]
    for rname, nmode, snr_rng, force_q in regime_specs:
        for idx in range(n_per):
            fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
            qa = force_q if force_q is not None else _sample_q_arch(rng_id)
            nr = "white" if nmode == "white" else ("colored_corr" if idx % 3 != 0 else "colored_coherent")
            snr = float(rng_id.uniform(snr_rng[0], snr_rng[1]))
            s = synthesize_section(fam, qa, nr, snr, nt, nx, dt, f_ref, rng_id)
            s["meta"]["test_regime"] = rname  # type: ignore[index]
            id_samples.append(s)
    manifest["test_id"] = str(_pack_samples(id_samples, cache_dir, "test_id_120"))

    # 4. OOD Real-Geology Surveys: Marmousi-II & Viking Graben (100% unseen during training!)
    rng_ood = np.random.default_rng(int(splits["test_ood_seed"]))
    marm_mat = sio.loadmat(str(dpaths["marmousi2_mat"]))
    vp_marm = np.asarray(marm_mat["vp_12p5"], dtype=np.float64)
    dx_marm = float(np.asarray(marm_mat["dx_m"]).ravel()[0])
    marm_patches = _extract_real_vp_reflectivity_patches(vp_marm, dx_marm, nt=nt, nx_patch=nx, dt=dt, t_start_s=0.65)
    marm_samples: List[Dict[str, object]] = []
    for nmode, rtag, snr_rng in [
        ("white", "T2a_Marmousi2_White", (8.0, 14.0)),
        ("colored_coherent", "T2a_Marmousi2_ColoredCoh", (6.0, 12.0)),
    ]:
        for pi, rpatch in enumerate(marm_patches):
            qa = "GasChimneyAnomaly" if (pi % 2 == 0) else "FaultCompartmentQ"
            snr = float(rng_ood.uniform(snr_rng[0], snr_rng[1]))
            s = synthesize_section("Marmousi2_OOD", qa, nmode, snr, nt, nx, dt, f_ref, rng_ood, custom_refl=rpatch)
            s["meta"]["test_regime"] = rtag  # type: ignore[index]
            s["meta"]["patch_idx"] = pi  # type: ignore[index]
            marm_samples.append(s)
    manifest["test_ood_marmousi2"] = str(_pack_samples(marm_samples, cache_dir, "test_ood_marmousi2"))

    vp_vik = np.asarray(np.load(str(dpaths["viking_vp_npy"])), dtype=np.float64)
    vik_patches = _extract_real_vp_reflectivity_patches(vp_vik, 12.5, nt=nt, nx_patch=nx, dt=dt, t_start_s=0.35)[:16]
    vik_samples: List[Dict[str, object]] = []
    for nmode, rtag, snr_rng in [
        ("white", "T2b_Viking_White", (8.0, 14.0)),
        ("colored_corr", "T2b_Viking_ColoredCorr", (6.0, 12.0)),
    ]:
        for pi, rpatch in enumerate(vik_patches):
            qa = Q_ARCHETYPES[pi % 4]
            snr = float(rng_ood.uniform(snr_rng[0], snr_rng[1]))
            s = synthesize_section("VikingGraben_OOD", qa, nmode, snr, nt, nx, dt, f_ref, rng_ood, custom_refl=rpatch)
            s["meta"]["test_regime"] = rtag  # type: ignore[index]
            s["meta"]["patch_idx"] = pi  # type: ignore[index]
            vik_samples.append(s)
    manifest["test_ood_viking"] = str(_pack_samples(vik_samples, cache_dir, "test_ood_viking"))

    # 5. Zero-Inverse-Crime T3a: 3-Mechanism GSLS Viscoelastic spatially varying Q(t,x) (30 sections)
    rng_zic = np.random.default_rng(int(splits["test_zic_seed"]))
    gsls_samples: List[Dict[str, object]] = []
    # 15 unseen procedural + 15 real-geology (10 Marmousi + 5 Viking)
    for idx in range(15):
        fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
        qa = "GasChimneyAnomaly" if idx % 2 == 0 else _sample_q_arch(rng_zic)
        nr = "colored_corr" if idx % 3 != 0 else "white"
        snr = float(rng_zic.uniform(6.0, 14.0))
        s = synthesize_section(fam, qa, nr, snr, nt, nx, dt, f_ref, rng_zic, use_gsls=True)
        s["meta"]["test_regime"] = "T3a_GSLS_Procedural"  # type: ignore[index]
        gsls_samples.append(s)
    real_pool = [(f"Marm2_p{i}", p) for i, p in enumerate(marm_patches)] + [
        (f"Viking_p{i}", p) for i, p in enumerate(vik_patches[:5])
    ]
    for idx, (tag, rpatch) in enumerate(real_pool):
        qa = "GasChimneyAnomaly" if idx % 2 == 0 else "LayeredCompaction"
        nr = "colored_corr" if idx % 3 != 0 else "white"
        snr = float(rng_zic.uniform(6.0, 14.0))
        s = synthesize_section(tag, qa, nr, snr, nt, nx, dt, f_ref, rng_zic, use_gsls=True, custom_refl=rpatch)
        s["meta"]["test_regime"] = "T3a_GSLS_RealGeo"  # type: ignore[index]
        gsls_samples.append(s)
    manifest["test_zic_gsls"] = str(_pack_samples(gsls_samples, cache_dir, "test_zic_gsls_30"))

    # 6. Ambiguity Probe P1: 20 paired (Low-f0 High-Q vs High-f0 Low-Q) with IDENTICAL reflectivity & ~equal mid-depth frequency!
    rng_p1 = np.random.default_rng(int(splits["test_zic_seed"]) + 999)
    p1_samples: List[Dict[str, object]] = []
    for pid in range(20):
        fam = SURVEY_FAMILIES[pid % len(SURVEY_FAMILIES)]
        refl = generate_geological_reflectivity(fam, nt=nt, nx=nx, rng=rng_p1)
        # Pair A: low f0 = 21 Hz, high constant Q = 120 (beta = 0.833)
        w_lo = ricker_wavelet(f0=21.0, dt=dt)
        q_hi = np.full((nt, nx), 120.0, dtype=np.float64)
        s_a = synthesize_section(
            fam, "Probe_LowF0_HighQ", "colored_corr", 10.0, nt, nx, dt, f_ref, rng_p1,
            custom_refl=refl, custom_q=q_hi, custom_anom=np.zeros((nt, nx), dtype=bool),
            custom_wavelet=(w_lo, {"wavelet_type": "ricker", "f0_hz": 21.0, "phase_deg": 0.0}),
        )
        s_a["meta"]["pair_id"] = pid  # type: ignore[index]
        s_a["meta"]["pair_arm"] = "LowF0_HighQ"  # type: ignore[index]
        # Pair B: high f0 = 36 Hz, low constant Q = 28 (beta = 3.571) -> similar mid-depth attenuated dominant freq!
        w_hi = ricker_wavelet(f0=36.0, dt=dt)
        q_lo = np.full((nt, nx), 28.0, dtype=np.float64)
        s_b = synthesize_section(
            fam, "Probe_HighF0_LowQ", "colored_corr", 10.0, nt, nx, dt, f_ref, rng_p1,
            custom_refl=refl, custom_q=q_lo, custom_anom=np.ones((nt, nx), dtype=bool),
            custom_wavelet=(w_hi, {"wavelet_type": "ricker", "f0_hz": 36.0, "phase_deg": 0.0}),
        )
        s_b["meta"]["pair_id"] = pid  # type: ignore[index]
        s_b["meta"]["pair_arm"] = "HighF0_LowQ"  # type: ignore[index]
        p1_samples.extend([s_a, s_b])
    manifest["probe_p1_ambiguity"] = str(_pack_samples(p1_samples, cache_dir, "probe_p1_ambiguity_40"))

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# ============================================================================
# 4. Volve Semi-Synthetic Real Noise (C4a) & Volve 10 Real Deviated Wells (T4)
# ============================================================================

def _ibm_to_float64(u: np.ndarray) -> np.ndarray:
    u64 = u.astype(np.uint64)
    sign = 1.0 - 2.0 * ((u64 >> 31) & 1).astype(np.float64)
    exp = ((u64 >> 24) & 127).astype(np.float64) - 64.0
    frac = (u64 & 0xFFFFFF).astype(np.float64) / 16777216.0
    return sign * frac * (16.0 ** exp)


def _read_volve_cube_headers(volve_segy: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = np.memmap(volve_segy, dtype=np.uint8, mode="r")
    ns = 1126
    tb = 240 + 4 * ns
    n = (len(d) - 3600) // tb
    h = np.asarray(d[3600 : 3600 + n * tb]).reshape(n, tb)
    sc = h[:, 70:72].copy().view(">i2").ravel().astype(np.float64)
    sc = np.where(sc < 0, -1.0 / sc, np.where(sc == 0, 1.0, sc))
    x = h[:, 180:184].copy().view(">i4").ravel().astype(np.float64) * sc
    y = h[:, 184:188].copy().view(">i4").ravel().astype(np.float64) * sc
    il = h[:, 188:192].copy().view(">i4").ravel()
    xl = h[:, 192:196].copy().view(">i4").ravel()
    return h, x, y, il, xl


def build_volve_c4a_zic(config: Optional[Dict[str, object]] = None, seed: int = 61001) -> Dict[str, object]:
    """Exact Round 4-6 Volve Semi-Synthetic Zero-Inverse-Crime dataset (1 ms Futterman -> 4 ms + real inline 10041 noise)."""
    cfg = config if config is not None else load_config()
    dp = cfg["data_paths"]  # type: ignore[index]
    dt, fine = 0.004, 0.001
    tw = np.round(np.arange(300, 751) * dt, 6)
    tf = np.round(np.arange(1000, 3201) * fine, 6)
    nt = len(tw)

    h, _, _, il, xl = _read_volve_cube_headers(Path(str(dp["volve_segy"])))
    wt = (np.arange(1126) * dt >= 1.2 - 1e-9) & (np.arange(1126) * dt <= 3.0 + 1e-9)
    want_xl = np.arange(2100, 2501, 2)

    def _read_inline(L: int) -> np.ndarray:
        sel = np.where((il == L) & (xl >= 2100) & (xl <= 2500))[0]
        sel = sel[np.argsort(xl[sel])]
        if not np.array_equal(xl[sel], want_xl):
            raise RuntimeError(f"Incomplete inline {L}")
        return np.stack([_ibm_to_float64(h[j, 240:].copy().view(">u4"))[wt] for j in sel], axis=1)

    D_10141 = _read_inline(10141)
    D_10041 = _read_inline(10041)
    nx = D_10141.shape[1]

    def _taper(n: int, r: float = 0.2) -> np.ndarray:
        w = np.ones(n, dtype=np.float64)
        m = int(np.floor(r * (n - 1) / 2))
        if m > 0:
            k = np.arange(m + 1)
            w[: m + 1] = 0.5 * (1.0 - np.cos(np.pi * k / m))
            w[-(m + 1) :] = w[: m + 1][::-1]
        return w

    def _smooth(v: np.ndarray, k: int = 5) -> np.ndarray:
        return np.convolve(v, np.ones(k) / k, mode="same")

    def _local_lags(D: np.ndarray, wl: int = 50, step: int = 25, maxlag: int = 3) -> np.ndarray:
        n_, nx_ = D.shape
        tp = _taper(wl)
        cen, rows = [], []
        for s in range(0, n_ - wl + 1, step):
            a = D[s : s + wl] * tp[:, None]
            cc = np.stack([
                np.sum(a[max(0, -k) : wl - max(0, k), :-1] * a[max(0, k) : wl - max(0, -k), 1:], axis=0)
                for k in range(-maxlag - 1, maxlag + 2)
            ])
            k = np.argmax(cc[1:-1], axis=0) + 1
            j = np.arange(nx_ - 1)
            c0, cm1, cp1 = cc[k, j], cc[k - 1, j], cc[k + 1, j]
            den = cm1 - 2.0 * c0 + cp1
            d_sub = np.where(den < 0, 0.5 * (cm1 - cp1) / np.where(den < 0, den, -1.0), 0.0)
            rows.append(np.clip(k - (maxlag + 1) + d_sub, -maxlag, maxlag))
            cen.append(s + (wl - 1) / 2.0)
        L_arr = np.array(rows)
        L_arr = np.stack([_smooth(np.pad(r, 2, mode="edge"), 5)[2:-2] for r in L_arr])
        return np.stack([np.interp(np.arange(n_), cen, L_arr[:, j]) for j in range(nx_ - 1)], axis=1)

    def _sinc_shift(xv: np.ndarray, pos: np.ndarray, half: int = 8) -> np.ndarray:
        i0 = np.floor(pos).astype(int)
        fr = pos - i0
        out = np.zeros(len(pos), dtype=np.float64)
        for m in range(-half + 1, half + 1):
            k = np.clip(i0 + m, 0, len(xv) - 1)
            u = m - fr
            out += xv[k] * np.sinc(u) * (0.5 + 0.5 * np.cos(np.pi * u / half))
        return out

    lags_sig = _local_lags(D_10141)
    centre = 100
    tau = np.zeros((nt, nx), dtype=np.float64)
    for j in range(centre + 1, nx):
        tau[:, j] = tau[:, j - 1] + lags_sig[:, j - 1]
    for j in range(centre - 1, -1, -1):
        tau[:, j] = tau[:, j + 1] - lags_sig[:, j]
    tau *= dt

    lags_n = _local_lags(D_10041)
    t_idx = np.arange(nt, dtype=np.float64)
    E_real = np.empty_like(D_10041)
    for j in range(nx):
        prev = _sinc_shift(D_10041[:, j - 1], t_idx - lags_n[:, j - 1]) if j > 0 else None
        nxt = _sinc_shift(D_10041[:, j + 1], t_idx + lags_n[:, j]) if j < nx - 1 else None
        if prev is not None and nxt is not None:
            E_real[:, j] = (D_10041[:, j] - 0.5 * (prev + nxt)) * np.sqrt(2.0 / 3.0)
        else:
            E_real[:, j] = (D_10041[:, j] - (prev if prev is not None else nxt)) / np.sqrt(2.0)

    refs = sio.loadmat(str(dp["volve_refs_mat"]), simplify_cells=True)
    t_log = np.round(np.asarray(refs["t1ms"], dtype=np.float64).ravel(), 6)
    rc = np.nan_to_num(np.asarray(refs["rc"], dtype=np.float64).ravel())

    rng = np.random.default_rng(int(seed))
    nf = len(tf)
    block = 40

    def _boot(n_len: int) -> np.ndarray:
        s = rng.integers(0, len(rc), int(np.ceil(n_len / block)))
        return np.concatenate([np.take(rc, np.arange(k, k + block), mode="wrap") for k in s])[:n_len]

    r0 = _boot(nf)
    i0 = int(round((t_log[0] - tf[0]) / fine))
    r0[i0 : i0 + len(rc)] = rc
    ind = np.stack([_boot(nf) for _ in range(nx)], axis=1)
    gk = np.arange(-15, 16)
    gv = np.exp(-0.5 * (gk / 5.0) ** 2)
    gv /= gv.sum()
    ind = np.stack([np.convolve(np.pad(row, 15, mode="reflect"), gv, mode="valid") for row in ind])
    ind *= np.sqrt(np.mean(r0 ** 2) / max(float(np.mean(ind ** 2)), 1e-30))
    eta = 0.3
    base = np.sqrt(1.0 - eta ** 2) * r0[:, None] + eta * ind

    R = np.zeros((nf, nx), dtype=np.float64)
    for j in range(nx):
        pos = (tf + np.interp(tf, tw, tau[:, j]) - tf[0]) / fine
        ii = np.floor(pos).astype(int)
        fr = pos - ii
        for idx_i, ww in ((ii, 1.0 - fr), (ii + 1, fr)):
            ok = (idx_i >= 0) & (idx_i < nf)
            np.add.at(R[:, j], idx_i[ok], base[ok, j] * ww[ok])

    cm = sio.loadmat(str(dp["volve_curtain_mat"]), simplify_cells=True)["cm"]
    q_layers = np.asarray(cm["Q"], dtype=np.float64).ravel()
    v_layers = np.asarray(cm["vp"], dtype=np.float64).ravel()
    h_layers = np.asarray(cm["h"], dtype=np.float64).ravel()
    bounds = np.r_[0.0, np.cumsum(2.0 * h_layers / v_layers[: len(h_layers)]), np.inf]

    def _absorption(t_arr: np.ndarray) -> np.ndarray:
        tau_l = np.maximum(0.0, np.minimum(np.asarray(t_arr)[:, None], bounds[1:]) - bounds[:-1])
        return np.sum(tau_l / q_layers, axis=1)

    tt_all = np.arange(0, 3401) * fine
    tstar_sm = np.convolve(np.pad(_absorption(tt_all), 100, mode="edge"), np.ones(201) / 201.0, mode="valid")
    tstar_f = np.interp(tf, tt_all, tstar_sm)

    ws = (tw >= 1.2 - 1e-9) & (tw <= 1.6 + 1e-9)
    nfft_w = 512
    Xs = np.fft.rfft(D_10141[ws] * _taper(int(ws.sum()))[:, None], nfft_w, axis=0)
    Ps = _smooth(np.mean(np.abs(Xs) ** 2, axis=1), 5)
    f4 = np.fft.rfftfreq(nfft_w, d=dt)
    ts14 = float(_absorption(np.array([1.40]))[0])
    A_src4 = np.sqrt(np.maximum(Ps, 0.0)) / np.exp(-np.pi * f4 * ts14)
    g_cut = np.ones_like(f4)
    rc_t = (f4 > 90.0) & (f4 < 95.0)
    g_cut[rc_t] = 0.5 * (1.0 + np.cos(np.pi * (f4[rc_t] - 90.0) / 5.0))
    g_cut[f4 >= 95.0] = 0.0
    g_cut[f4 < 3.0] = 0.0
    A_src4 = A_src4 * g_cut
    A_src4 = A_src4 / max(float(np.max(A_src4)), 1e-30)

    N_mod = 8192
    f_fine = np.fft.rfftfreq(N_mod, d=fine)
    S_fine = np.interp(f_fine, f4, A_src4, right=0.0)
    aa = np.clip((120.0 - f_fine) / 20.0, 0.0, 1.0)
    aa = 0.5 - 0.5 * np.cos(np.pi * aa)
    fref = float(cm["fref"])
    b_futt = -np.pi * f_fine + 2j * f_fine * np.log(np.maximum(f_fine, np.finfo(float).tiny) / fref)
    b_futt[0] = 0.0
    off = np.round((tw[:, None] - tf[None, :]) / fine).astype(int) % N_mod

    M_src = np.empty((nt, nf), dtype=np.float64)
    M_att = np.empty((nt, nf), dtype=np.float64)
    H0 = S_fine * aa
    H0[-1] = H0[-1].real
    h0_t = np.fft.irfft(H0, N_mod)
    for k in range(nf):
        M_src[:, k] = h0_t[off[:, k]]
        Hk = H0 * np.exp(b_futt * tstar_f[k])
        Hk[-1] = Hk[-1].real
        M_att[:, k] = np.fft.irfft(Hk, N_mod)[off[:, k]]

    D_src = M_src @ R
    D_clean_att = M_att @ R
    sig_scale = float(np.sqrt(np.mean(D_10141 ** 2)) / max(float(np.sqrt(np.mean(D_clean_att ** 2))), 1e-30))
    D_src *= sig_scale
    D_clean_att *= sig_scale
    D_obs = D_clean_att + E_real

    amp_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-12)
    D_obs_s = D_obs / amp_scale
    D_src_s = D_src / amp_scale
    D_clean_s = D_clean_att / amp_scale

    q_profile_tw = np.array(
        [q_layers[min(max(int(np.searchsorted(bounds, ti, side="right") - 1), 0), len(q_layers) - 1)] for ti in tw],
        dtype=np.float64,
    )
    Q_field_2d = np.repeat(q_profile_tw[:, None], nx, axis=1)
    L_Q_wang = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_profile_tw, f_ref=fref, t_offset=1.2)
    rel_fwd_mismatch = float(np.linalg.norm(D_clean_s - (L_Q_wang @ D_src_s)) / max(float(np.linalg.norm(D_clean_s)), 1e-12))

    band_deep = estimate_coherence_band(D_obs_s, dt=dt, t_slice=slice(int(np.searchsorted(tw, 2.0)), nt), min_fmax_hz=42.0)
    f_max_hz = float(min(band_deep["f_max_hz"], 62.0))
    f_nfft = np.fft.rfftfreq(1024, d=dt)
    g_id = np.ones_like(f_nfft)
    tr_id = (f_nfft > f_max_hz - 5.0) & (f_nfft < f_max_hz)
    g_id[tr_id] = 0.5 * (1.0 + np.cos(np.pi * (f_nfft[tr_id] - (f_max_hz - 5.0)) / 5.0))
    g_id[f_nfft >= f_max_hz] = 0.0
    g_id[f_nfft < 3.0] = 0.0
    D_ideal_s = np.fft.irfft(np.fft.rfft(D_src_s, 1024, axis=0) * g_id[:, None], 1024, axis=0)[:nt]

    return {
        "dt": dt,
        "nt": nt,
        "nx": nx,
        "tw": tw,
        "q_profile": q_profile_tw,
        "Q_field": Q_field_2d,
        "f_ref": fref,
        "f_max_hz": f_max_hz,
        "t_offset": 1.2,
        "D_sta": D_ideal_s,
        "D_clean_att": D_clean_s,
        "D_obs": D_obs_s,
        "L_Q": L_Q_wang,
        "rel_forward_mismatch": rel_fwd_mismatch,
    }


def _parse_volve_picks(e9_dir: Path) -> Dict[str, List[Tuple[str, float, float, float, float, float]]]:
    picks_file = e9_dir / "raw" / "picks" / "Well_picks_Volve_v1.dat"
    out: Dict[str, List[Tuple[str, float, float, float, float, float]]] = {}
    spans = None

    def _fl(v: str) -> float:
        try:
            return float(v)
        except ValueError:
            return float("nan")

    for line in picks_file.read_text(encoding="latin-1").splitlines():
        if line.strip().startswith("-----"):
            spans = [(m.start(), m.end()) for m in re.finditer(r"-+", line)]
            continue
        if spans is None or not line.strip() or line.startswith("Well NO") or line.lstrip().startswith("Well name"):
            continue
        cols = [line[a : b + 1].strip() if i < len(spans) - 1 else line[a:].strip() for i, (a, b) in enumerate(spans)]
        if len(cols) < 12:
            continue
        md, tvd, twt, e, n = _fl(cols[4]), _fl(cols[5]), _fl(cols[7]) / 1000.0, _fl(cols[10]), _fl(cols[11])
        if np.isfinite(md) and np.isfinite(tvd):
            out.setdefault(cols[0].replace("NO ", ""), []).append((cols[1], md, tvd, twt, e, n))
    return out


def _running_median(x: np.ndarray, k: int = 5) -> np.ndarray:
    h = k // 2
    xp = np.pad(x, h, mode="edge")
    return np.median(np.stack([xp[i : i + len(x)] for i in range(k)]), axis=0)


def _interp_extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / max(xp[1] - xp[0], 1e-12)
    y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / max(xp[-1] - xp[-2], 1e-12)
    return y


def _volve_well_trajectory(name: str, P: Dict[str, List[Tuple[str, float, float, float, float, float]]], e9_dir: Path) -> Dict[str, object]:
    fine = 0.001
    log_path = e9_dir / "inventory" / "logs" / f"15_9-{name}.csv"
    A = np.loadtxt(log_path, delimiter=",", skiprows=1)
    md, ac = A[:, 0], A[:, 1]
    ok = np.isfinite(ac)
    md, ac = md[ok], ac[ok]
    cut = np.where(np.diff(md) > 40.0)[0] + 1
    pieces = np.split(np.arange(len(md)), cut)
    s = max(pieces, key=lambda p: md[p[-1]] - md[p[0]])
    md, ac = md[s], _running_median(ac[s])

    pk = sorted(P["15/9-" + name.replace("_", " ")], key=lambda r: r[1])
    pm = np.array([r[1] for r in pk])
    pv = np.array([r[2] for r in pk])
    pt = np.array([r[3] for r in pk])
    pe = np.array([r[4] for r in pk])
    pn = np.array([r[5] for r in pk])
    _, u = np.unique(pm, return_index=True)
    pm, pv, pt, pe, pn = pm[u], pv[u], pt[u], pe[u], pn[u]

    tvd = _interp_extrap(md, pm, pv)
    vel = 0.3048 / (ac * 1e-6)
    ts = np.r_[0.0, np.cumsum(2.0 * np.diff(tvd) / (0.5 * (vel[1:] + vel[:-1])))]
    anc = np.isfinite(pt) & (pm >= md[0]) & (pm <= md[-1])
    km, kt = pm[anc], pt[anc]
    ks = np.interp(km, md, ts)
    t_all = ts + np.interp(ts, ks, kt - ks)
    tt_all = np.round(np.arange(np.ceil(t_all[0] / fine), np.floor(t_all[-1] / fine) + 1) * fine, 6)
    mdt = np.interp(tt_all, t_all, md)
    g = np.isfinite(pe) & np.isfinite(pn)
    E_all = _interp_extrap(mdt, pm[g], pe[g])
    N_all = _interp_extrap(mdt, pm[g], pn[g])

    md2, ac2, den2 = A.T
    ok2 = np.isfinite(ac2) & np.isfinite(den2)
    md2 = md2[ok2]
    p2 = np.split(np.arange(len(md2)), np.where(np.diff(md2) > 5.0)[0] + 1)
    ov = [max(0.0, min(md2[p[-1]], km.max()) - max(md2[p[0]], km.min())) for p in p2]
    s2 = p2[int(np.argmax(ov))]
    t2 = np.interp(md2[s2], mdt, tt_all)
    lo, hi = max(float(t2[0]), float(kt.min())), min(float(t2[-1]), float(kt.max()))
    tt = np.round(np.arange(np.ceil(lo / fine), np.floor(hi / fine) + 1) * fine, 6)
    return {"name": name, "t": tt, "E": np.interp(tt, tt_all, E_all), "N": np.interp(tt, tt_all, N_all), "t0": float(tt[0]), "t1": float(tt[-1])}


def load_volve_10wells(config: Optional[Dict[str, object]] = None, f_max_cap_hz: float = 58.0) -> Dict[str, Dict[str, object]]:
    """Load all 10 North Sea Volve deviated-well seismic curtains (exact Round 4-6 convention)."""
    cfg = config if config is not None else load_config()
    dp = cfg["data_paths"]  # type: ignore[index]
    volve_segy = Path(str(dp["volve_segy"]))
    volve_meta_json = Path(str(dp["volve_meta_json"]))
    mw_cache = Path(str(dp["volve_multiwell_cache"]))
    e9_dir = mw_cache / "inputs" / "multiwell_tie_volve_20261028"

    h, x, y, _, _ = _read_volve_cube_headers(volve_segy)
    meta = json.loads(volve_meta_json.read_text(encoding="utf-8"))
    P = _parse_volve_picks(e9_dir)

    dt = 0.004
    tw = np.round(np.arange(300, 751) * dt, 6)
    nt = len(tw)
    wt = (np.arange(1126) * dt >= 1.2 - 1e-9) & (np.arange(1126) * dt <= 3.0 + 1e-9)

    q_layers = np.asarray(meta["Q_VSP"], dtype=np.float64)
    vp_layers = np.asarray(meta["vp"], dtype=np.float64)
    h_layers = np.asarray(meta["h"], dtype=np.float64)
    bounds = np.r_[0.0, np.cumsum(2.0 * h_layers / vp_layers[: len(h_layers)]), np.inf]
    q_profile = np.array(
        [q_layers[min(max(int(np.searchsorted(bounds, ti, side="right") - 1), 0), len(q_layers) - 1)] for ti in tw],
        dtype=np.float64,
    )

    out: Dict[str, Dict[str, object]] = {}
    for nm in VOLVE_10_WELLS:
        g = _volve_well_trajectory(nm, P, e9_dir)
        e_tr = np.asarray(g["E"], dtype=np.float64)
        n_tr = np.asarray(g["N"], dtype=np.float64)
        t_tr = np.asarray(g["t"], dtype=np.float64)
        ds = np.hypot(np.diff(e_tr), np.diff(n_tr))
        s_tr = np.r_[0.0, np.cumsum(ds)]
        L_arc = float(s_tr[-1])

        ext = 1250.0
        i_a = min(len(s_tr) - 1, max(1, int(np.searchsorted(s_tr, min(50.0, 0.25 * max(L_arc, 1.0))))))
        i_b = max(0, min(len(s_tr) - 2, int(np.searchsorted(s_tr, max(0.0, L_arc - min(50.0, 0.25 * max(L_arc, 1.0)))))))
        v0 = np.array([e_tr[i_a] - e_tr[0], n_tr[i_a] - n_tr[0]], dtype=np.float64)
        v1 = np.array([e_tr[-1] - e_tr[i_b], n_tr[-1] - n_tr[i_b]], dtype=np.float64)
        v0 /= max(float(np.linalg.norm(v0)), 1e-9)
        v1 /= max(float(np.linalg.norm(v1)), 1e-9)

        s_pre = np.arange(-ext, 0.0, 25.0)
        s_mid = np.arange(0.0, L_arc + 1e-6, 25.0)
        s_post = np.arange(s_mid[-1] + 25.0, L_arc + ext + 1e-6, 25.0)
        ce = np.concatenate([e_tr[0] + s_pre * v0[0], np.interp(s_mid, s_tr, e_tr), e_tr[-1] + (s_post - L_arc) * v1[0]])
        cn = np.concatenate([n_tr[0] + s_pre * v0[1], np.interp(s_mid, s_tr, n_tr), n_tr[-1] + (s_post - L_arc) * v1[1]])
        s_all = np.concatenate([s_pre, s_mid, s_post])

        c_idx = np.array([int(np.argmin((x - e) ** 2 + (y - n_) ** 2)) for e, n_ in zip(ce, cn)], dtype=np.int64)
        D_raw = np.stack([_ibm_to_float64(h[j, 240:].copy().view(">u4"))[wt] for j in c_idx], axis=1)
        nx = D_raw.shape[1]

        s_tw = np.interp(tw, t_tr, s_tr)
        well_trace_idx = np.clip(np.round((s_tw - s_all[0]) / 25.0).astype(np.int64), 0, nx - 1)
        amp_scale = max(float(np.sqrt(np.mean(D_raw ** 2))), 1e-12)
        D_obs = D_raw / amp_scale

        win_s = slice(0, int(np.searchsorted(tw, 2.0)))
        sp_s = np.mean(np.abs(np.fft.rfft(D_obs[win_s] * np.hanning(win_s.stop)[:, None], n=1024, axis=0)), axis=1)
        fr_s = np.fft.rfftfreq(1024, d=dt)
        ms = (fr_s >= 8.0) & (fr_s <= 50.0)
        f_ref_dom = float(np.sum(fr_s[ms] * sp_s[ms]) / max(float(np.sum(sp_s[ms])), 1e-30))

        band_deep = estimate_coherence_band(D_obs, dt=dt, t_slice=slice(int(np.searchsorted(tw, 2.0)), nt), min_fmax_hz=42.0)
        f_max_hz = float(min(band_deep["f_max_hz"], float(f_max_cap_hz)))
        L_Q_vsp = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q_profile, f_ref=f_ref_dom, t_offset=1.2)

        npz = np.load(mw_cache / f"tie_{nm}.npz")
        ref = np.asarray(npz["ref"], dtype=np.float64).ravel()
        ref_mask = (tw >= float(g["t0"]) - 1e-9) & (tw <= float(g["t1"]) + 1e-9) & np.isfinite(ref)

        out[nm] = {
            "name": nm,
            "dt": dt,
            "nt": nt,
            "nx": nx,
            "tw": tw,
            "D_obs": D_obs,
            "q_profile_vsp": q_profile,
            "f_ref_dom": f_ref_dom,
            "f_max_hz": f_max_hz,
            "L_Q_vsp": L_Q_vsp,
            "well_trace_idx": well_trace_idx,
            "ref": ref,
            "ref_mask": ref_mask,
        }
    return out
