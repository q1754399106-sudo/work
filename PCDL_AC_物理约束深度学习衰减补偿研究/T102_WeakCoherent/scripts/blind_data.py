"""Frozen independent blind benchmark generator: BlindGeo_v1 (seed 10291201).

Strictly follows PLAN_ZH.md Section 3.2:
- Suite-BlindFault: 6 independent complex geological profiles (501 x 241, 2 ms)
  containing thrust faults, pinchout thin beds, curved anticlines with deep weak
  reflection layers, and non-zero phase wavelets (15-35 deg), each paired with
  15 dB white, AR(1)=0.75, and 4 ms->2 ms resampled noise.
- Suite-WeakInject-New: 12 independent low-HF backgrounds (501 x 128, 2 ms)
  calibrated to realistic Viking-like deep HF residual (~1.5%-2.5% of RMS) +
  12 diverse weak dipping/curved/fault-offset reflection events at amplitudes
  0.5x / 0.8x / 1.2x bg.std() under AR(1)=0.75, white, and 4 ms resampled noise.
- Suite-QMismatch: 6 Suite-BlindFault profiles under true Q=50 (for testing
  assumed Q in {35, 40, 50, 60, 65}, i.e., -30%/-20%/0%/+20%/+30%) and under
  true time-varying Q: 70->35 (for testing matched Q=(70,35) vs constant Q=50).

Freezes all arrays to data/BlindGeo_v1.npz and records SHA-256 digests in
data/BlindGeo_v1_manifest.json before any model training occurs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
from scipy.signal import hilbert, lfilter, resample_poly

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "baseline"
sys.path.insert(0, str(BASE / "T6_Parallel/scripts"))
sys.path.insert(0, str(BASE / "T9_2"))

from physics_ops import build_attenuation_matrix

SEED = 10291201
DT = 0.002
NT = 501
Q_CONST = 50.0
Q_TV = (70.0, 35.0)
DATA_DIR = ROOT / "data"


def spectrum_deep_hf(a: np.ndarray) -> np.ndarray:
    deep = a[350:]
    taper = np.hanning(len(deep))[:, None]
    f = np.fft.rfftfreq(len(deep), DT)
    return np.fft.rfft(deep * taper, axis=0)[(f >= 40.0) & (f <= 70.0)]


def l2norm(v: np.ndarray) -> float:
    return float(np.sqrt(np.sum(np.abs(v) ** 2)))


def rotated_ricker(delay: np.ndarray, f0: float, phase_deg: float) -> np.ndarray:
    """Analytic constant-phase-rotated Ricker wavelet evaluated at arbitrary delay array."""
    u = (np.pi * f0 * delay) ** 2
    base = (1.0 - 2.0 * u) * np.exp(-u)
    if abs(phase_deg) < 1e-6:
        return base
    return np.real(hilbert(base, axis=0) * np.exp(1j * np.deg2rad(phase_deg)))


def add_noise_15db(clean: np.ndarray, kind: str, rng_seed: int) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    n = rng.standard_normal(clean.shape)
    if kind == "ar":
        n = lfilter([1.0], [1.0, -0.75], n, axis=0)
    elif kind == "native":
        n = resample_poly(n[:251], 2, 1, axis=0)[:NT]
    elif kind != "white":
        raise ValueError(f"Unknown noise kind: {kind}")
    scale = l2norm(clean) / max(l2norm(n), 1e-12) * (10.0 ** (-15.0 / 20.0))
    return (clean + n * scale).astype(np.float64)


def make_blind_fault_profile(idx: int) -> Tuple[np.ndarray, Dict[str, object]]:
    """Generate one independent 501 x 241 complex geological profile (Suite-BlindFault)."""
    rng = np.random.default_rng(SEED + 100 + idx)
    nx = 241
    x = np.linspace(-1.0, 1.0, nx)[None, :]
    t = (np.arange(NT, dtype=np.float64) * DT)[:, None]

    # Geometry parameters
    anticline_x0 = float(rng.uniform(-0.28, 0.28))
    anticline_w = float(rng.uniform(0.32, 0.48))
    anticline_amp = float(rng.uniform(0.048, 0.080))
    thrust_x0 = float(rng.uniform(-0.18, 0.25))
    thrust_dip = float(rng.uniform(0.28, 0.52)) * float(rng.choice([-1.0, 1.0]))
    thrust_throw = float(rng.uniform(0.024, 0.048))  # reverse fault hanging wall UP
    normal_x0 = float(rng.uniform(-0.65, -0.35))
    normal_throw = float(rng.uniform(0.014, 0.028))
    phase_deg = float(rng.uniform(15.0, 35.0)) * float(rng.choice([-1.0, 1.0]))
    pinch_x0 = float(rng.uniform(-0.4, 0.4))
    pinch_dir = float(rng.choice([-1.0, 1.0]))

    ref = np.zeros((NT, nx), dtype=np.float64)
    n_horizons = 20
    weak_indices = {13, 15, 17, 18}
    pinch_idx = 11

    for j in range(n_horizons):
        t0 = 0.068 + 0.045 * j + float(rng.uniform(-0.008, 0.008))
        # Anticline bending + gentle regional dip + secondary undulation
        fold = -anticline_amp * np.exp(-((x - anticline_x0) / anticline_w) ** 2)
        undul = float(rng.uniform(0.012, 0.024)) * np.sin(float(rng.uniform(4.5, 6.5)) * x + 2.5 * t0)
        dip = float(rng.uniform(-0.018, 0.018)) * x
        horizon = t0 + fold + undul + dip

        # Thrust fault (hanging wall shifted UP -> smaller traveltime)
        fault_line = thrust_x0 + thrust_dip * (t0 - 0.5)
        hanging = (x > fault_line) if thrust_dip >= 0 else (x < fault_line)
        horizon = horizon - thrust_throw * hanging

        # Secondary fault in deeper section
        if j >= 6:
            horizon = horizon + normal_throw * (x < normal_x0 + 0.22 * t0)

        f0 = float(rng.uniform(26.0, 36.0))
        sign = float(rng.choice([-1.0, 1.0]))
        if j in weak_indices:
            amp = sign * float(rng.uniform(0.18, 0.34))  # Deep curved weak reflectors
        else:
            amp = sign * float(rng.uniform(0.55, 1.15))

        ref += amp * rotated_ricker(t - horizon, f0, phase_deg)

        # Pinchout thin-bed wedge (top & bottom converge smoothly to zero thickness)
        if j == pinch_idx:
            thick = np.clip(0.024 * (0.5 + 0.5 * pinch_dir * (x - pinch_x0)), 0.002, 0.030)
            wedge_mask = (pinch_dir * (x - pinch_x0) > -0.85).astype(np.float64)
            ref -= 0.92 * amp * wedge_mask * rotated_ricker(t - (horizon + thick), f0, phase_deg)

    ref = ref / max(float(ref.std()), 1e-12)
    meta = dict(
        profile=idx,
        phase_deg=round(phase_deg, 2),
        thrust_throw_ms=round(thrust_throw * 1000.0, 2),
        anticline_amp_ms=round(anticline_amp * 1000.0, 2),
        deep_hf_ratio_to_rms=round(l2norm(spectrum_deep_hf(ref)) / l2norm(ref), 5),
    )
    return ref, meta


def make_weak_inject_case(idx: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Generate one independent 501 x 128 low-HF background + curved/faulted weak event.

    Background deep 40-70 Hz spectrum is calibrated to realistic Viking-like level
    (~1.5%-2.5% of total RMS, matching Viking 0.0164 and heldout col 1940 0.0249),
    so `null_hf_ratio = ||spec(z0)|| / ||spec(bg)||` is well-conditioned and directly
    comparable across T10, T10.1, and T10.2.
    """
    rng = np.random.default_rng(SEED + 500 + idx)
    nx = 128
    x = np.arange(nx, dtype=np.float64)[None, :]
    t = (np.arange(NT, dtype=np.float64) * DT)[:, None]

    # Smooth low-frequency geological background + realistic shallow bandwidth tapering with depth
    bg = np.zeros((NT, nx), dtype=np.float64)
    for j in range(14):
        tc = 0.055 + 0.068 * j + float(rng.uniform(-0.012, 0.012))
        dip_bg = float(rng.uniform(-0.00025, 0.00025)) * (x - 64.0)
        bend_bg = float(rng.uniform(0.005, 0.012)) * np.sin(x / float(rng.uniform(18.0, 32.0)) + j)
        # Shallow horizons up to 16-20 Hz, deep horizons 9-14 Hz (mimicking real low-HF Viking background)
        f_bg = float(rng.uniform(14.0, 21.0)) if tc < 0.35 else float(rng.uniform(9.0, 14.5))
        bg += float(rng.normal(0.0, 1.0)) * rotated_ricker(t - (tc + dip_bg + bend_bg), f_bg, 0.0)
    # Add tiny realistic 30 Hz background tail in deep smooth impedance so deep HF residual ~0.018-0.022
    bg_rms = max(float(bg.std()), 1e-12)
    bg = bg / bg_rms
    # Calibrate tiny deep background HF component only if below 0.015 (realistic non-zero denominator)
    cur_hf = l2norm(spectrum_deep_hf(bg)) / l2norm(bg)
    if cur_hf < 0.016:
        # Smoothly buried tiny impedance variation at ~26 Hz to reach ~0.018-0.022 deep HF ratio
        tail = np.zeros_like(bg)
        for j in range(4):
            tc = 0.72 + 0.065 * j
            tail += float(rng.normal(0.0, 1.0)) * rotated_ricker(t - tc - 0.004 * np.sin(x / 25.0 + j), 26.0, 0.0)
        tail_hf = l2norm(spectrum_deep_hf(tail)) / max(l2norm(bg), 1e-12)
        if tail_hf > 1e-12:
            target_hf = float(rng.uniform(0.017, 0.023))
            bg = bg + tail * ((target_hf - cur_hf) / tail_hf)
            bg = bg / float(bg.std())

    # Diverse weak injected reflection event (curved + dipping + faulted on 8/12 cases)
    has_fault = (idx % 3 != 2)  # 8 of 12 have explicit fault offset; 4 are strongly curved/anticlinal
    t_center = float(rng.uniform(0.775, 0.895))
    dip_ev = float(rng.uniform(-0.00055, 0.00055)) * (x - 64.0)
    curv_amp = float(rng.uniform(0.010, 0.024))
    curv_period = float(rng.uniform(16.0, 32.0))
    curv_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    tau = t_center + dip_ev + curv_amp * np.sin(x / curv_period + curv_phase)
    fault_x = int(rng.integers(36, 92))
    fault_throw_s = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.010, 0.028)) if has_fault else 0.0
    if has_fault:
        tau = tau + fault_throw_s * (x >= fault_x)

    f_ev = float(rng.uniform(31.0, 42.0))
    phase_ev = float(rng.uniform(-35.0, 35.0))
    packet = rotated_ricker(t - tau, f_ev, phase_ev)
    # Normalize unit packet so peak amplitude == 1.0 * bg.std() (matching challenge.py convention!)
    packet = packet / max(float(np.abs(packet).max()), 1e-12) * float(bg.std())

    meta = dict(
        event=idx,
        has_fault=bool(has_fault),
        fault_x=int(fault_x) if has_fault else -1,
        fault_throw_ms=round(fault_throw_s * 1000.0, 2),
        t_center_s=round(t_center, 4),
        freq_hz=round(f_ev, 2),
        phase_deg=round(phase_ev, 2),
        bg_deep_hf_ratio=round(l2norm(spectrum_deep_hf(bg)) / l2norm(bg), 5),
    )
    return bg.astype(np.float64), packet.astype(np.float64), meta


def build_and_freeze() -> Dict[str, object]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    A_const = build_attenuation_matrix(NT, DT, Q_CONST)
    q_tv_arr = np.linspace(Q_TV[0], Q_TV[1], NT)
    A_tv = build_attenuation_matrix(NT, DT, q_tv_arr)

    arrays: Dict[str, np.ndarray] = {}
    manifest: Dict[str, object] = {
        "name": "BlindGeo_v1",
        "seed": SEED,
        "dt_s": DT,
        "nt": NT,
        "suite_blind_fault": [],
        "suite_weak_inject_new": [],
        "suite_q_mismatch": {
            "const_q_true": Q_CONST,
            "const_q_assumed": [35.0, 40.0, 50.0, 60.0, 65.0],
            "tv_q_true": list(Q_TV),
            "tv_q_assumed": [[70.0, 35.0], [50.0, 50.0]],
            "profiles": list(range(6)),
        },
        "sha256": {},
    }

    # 1. Suite-BlindFault (6 profiles x 3 noise regimes) + Suite-QMismatch observations
    for i in range(6):
        ref, meta = make_blind_fault_profile(i)
        arrays[f"fault_ref_{i}"] = ref
        clean_const = A_const @ ref
        for j, kind in enumerate(("white", "ar", "native")):
            obs = add_noise_15db(clean_const, kind, SEED + 2000 + 10 * i + j)
            arrays[f"fault_obs_{i}_{kind}"] = obs
        # Time-varying Q: 70->35 observation with AR(1)=0.75 15 dB noise
        clean_tv = A_tv @ ref
        obs_tv = add_noise_15db(clean_tv, "ar", SEED + 3000 + i)
        arrays[f"qmis_tv_obs_{i}"] = obs_tv
        manifest["suite_blind_fault"].append(meta)

    # 2. Suite-WeakInject-New (12 independent backgrounds + weak events, 3 noise kinds, amps 0.5/0.8/1.2)
    for i in range(12):
        bg, pkt, meta = make_weak_inject_case(i)
        arrays[f"weak_bg_{i}"] = bg
        arrays[f"weak_pkt_{i}"] = pkt
        clean_bg = A_const @ bg
        clean_pkt = A_const @ pkt
        arrays[f"weak_clean_pkt_{i}"] = clean_pkt
        for j, kind in enumerate(("ar", "white", "native")):
            obs_null = add_noise_15db(clean_bg, kind, SEED + 4000 + 10 * i + j)
            arrays[f"weak_obs_null_{i}_{kind}"] = obs_null
        manifest["suite_weak_inject_new"].append(meta)

    # Compute SHA-256 of every frozen array
    for k in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[k], dtype=np.float64)
        arrays[k] = arr
        assert np.isfinite(arr).all(), f"Non-finite array: {k}"
        manifest["sha256"][k] = hashlib.sha256(arr.tobytes()).hexdigest()

    npz_path = DATA_DIR / "BlindGeo_v1.npz"
    np.savez_compressed(npz_path, **arrays)
    manifest["npz_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()

    manifest_path = DATA_DIR / "BlindGeo_v1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[BlindGeo_v1] Frozen {len(arrays)} arrays -> {npz_path}")
    print(f"[BlindGeo_v1] npz_sha256 = {manifest['npz_sha256']}")
    bg_ratios = [m["bg_deep_hf_ratio"] for m in manifest["suite_weak_inject_new"]]
    print(f"[BlindGeo_v1] WeakInject bg_deep_hf_ratio range: [{min(bg_ratios):.5f}, {max(bg_ratios):.5f}]")
    return manifest


def load_blind_geo(verify: bool = True):
    npz_path = DATA_DIR / "BlindGeo_v1.npz"
    manifest_path = DATA_DIR / "BlindGeo_v1_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify:
        actual = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        if actual != manifest["npz_sha256"]:
            raise ValueError(f"BlindGeo_v1.npz checksum mismatch: {actual} != {manifest['npz_sha256']}")
    data = np.load(npz_path, allow_pickle=False)
    if verify:
        for k, expected in manifest["sha256"].items():
            got = hashlib.sha256(np.ascontiguousarray(data[k], dtype=np.float64).tobytes()).hexdigest()
            if got != expected:
                raise ValueError(f"Array {k} checksum mismatch")
    return data, manifest


if __name__ == "__main__":
    build_and_freeze()
    _, m = load_blind_geo(verify=True)
    print(f"[BlindGeo_v1] Integrity verification PASSED ({len(m['sha256'])} arrays).")
