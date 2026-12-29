from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from m53_config import ensure_baseline_on_syspath

ensure_baseline_on_syspath()
from datasets_multisurvey import (  # type: ignore  # noqa: E402
    Q_ARCHETYPES,
    SURVEY_FAMILIES,
    _convolve_section_wavelet,
    generate_geological_reflectivity,
    generate_q_field,
)
from physics_jointq import (  # type: ignore  # noqa: E402
    add_colored_correlated_noise_snr,
    add_white_gaussian_noise_snr,
    apply_wang_2d,
    compute_cumulative_tstar,
    sample_random_wavelet,
)

REGIME_SPECS: Tuple[Tuple[str, str, Tuple[float, float], Optional[str]], ...] = (
    ("T1a_White_5_15dB", "white", (5.0, 15.0), None),
    ("T1b_ColoredCorr_5_15dB", "colored_mix", (5.0, 15.0), None),
    ("T1c_GasChimney_Colored", "colored_mix", (5.0, 14.0), "GasChimneyAnomaly"),
    ("T1d_SevereNoise_0_5dB", "colored_mix", (0.0, 5.0), None),
)

Q_ARCH_PROBS: Tuple[float, ...] = (0.22, 0.28, 0.18, 0.17, 0.15)
NOISE_REGIME_PROBS: Tuple[float, ...] = (0.35, 0.45, 0.20)


def array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(str(a.dtype).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def _sample_q_arch(rng: np.random.Generator) -> str:
    return str(rng.choice(Q_ARCHETYPES, p=list(Q_ARCH_PROBS)))


def _sample_noise_regime(rng: np.random.Generator) -> str:
    return str(rng.choice(["white", "colored_corr", "colored_coherent"], p=list(NOISE_REGIME_PROBS)))


def _synthesize_from_components(
    family: str,
    q_archetype: str,
    noise_regime: str,
    snr_db: float,
    nt: int,
    nx: int,
    dt: float,
    f_ref_hz: float,
    rng_geo: np.random.Generator,
    rng_wav: np.random.Generator,
    rng_q: np.random.Generator,
    rng_noise: np.random.Generator,
    q_min: float = 20.0,
    q_max: float = 150.0,
    mother_model_id: str = "",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Synthesize a single section; passing the same rng for all 4 streams reproduces commit 1ed17fad bit-for-bit."""
    refl = generate_geological_reflectivity(family, nt=nt, nx=nx, rng=rng_geo)
    wav, wmeta = sample_random_wavelet(rng_wav, dt=dt)
    D_sta = _convolve_section_wavelet(refl, wav)
    Q_field, anom_mask = generate_q_field(q_archetype, nt=nt, nx=nx, rng=rng_q, q_min=q_min, q_max=q_max)
    D_clean_att = apply_wang_2d(D_sta, Q_field, dt=dt, f_ref=f_ref_hz)

    if noise_regime == "white":
        D_obs = add_white_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng_noise)
    elif noise_regime == "colored_corr":
        D_obs = add_colored_correlated_noise_snr(
            D_clean_att,
            dt=dt,
            snr_db=snr_db,
            rng=rng_noise,
            band_hz=(8.0, 85.0),
            sigma_x=float(rng_noise.uniform(1.2, 3.2)),
            student_df=float(rng_noise.uniform(3.0, 6.0)),
            spike_frac=0.002,
            add_coherent=False,
        )
    elif noise_regime == "colored_coherent":
        D_obs = add_colored_correlated_noise_snr(
            D_clean_att,
            dt=dt,
            snr_db=snr_db,
            rng=rng_noise,
            band_hz=(8.0, 85.0),
            sigma_x=float(rng_noise.uniform(1.2, 3.0)),
            student_df=float(rng_noise.uniform(3.0, 6.0)),
            spike_frac=0.002,
            add_coherent=True,
            coherent_frac=float(rng_noise.uniform(0.25, 0.50)),
        )
    else:
        raise ValueError(f"Unknown noise regime: {noise_regime}")

    amp_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-12)
    D_obs_n = (D_obs / amp_scale).astype(np.float32)
    D_sta_n = (D_sta / amp_scale).astype(np.float32)
    D_clean_n = (D_clean_att / amp_scale).astype(np.float32)
    beta_true = (100.0 / Q_field).astype(np.float32)
    tstar_true = compute_cumulative_tstar(1.0 / Q_field, dt=dt).astype(np.float32)

    meta: Dict[str, Any] = {
        "mother_model_id": mother_model_id,
        "family": family,
        "q_archetype": q_archetype,
        "noise_regime": noise_regime,
        "snr_db": float(snr_db),
        "amp_scale": float(amp_scale),
        "q_min": float(np.min(Q_field)),
        "q_max": float(np.max(Q_field)),
        "q_harm_mean": float(1.0 / np.mean(1.0 / Q_field)),
        "has_anom": bool(np.any(anom_mask)),
        "refl_sha256": array_sha256(refl.astype(np.float64)),
        "d_sta_sha256": array_sha256(D_sta_n),
        **wmeta,
    }
    if extra_meta:
        meta.update(extra_meta)

    return {
        "D_obs": D_obs_n,
        "D_sta": D_sta_n,
        "D_clean_att": D_clean_n,
        "beta_true": beta_true,
        "tstar_true": tstar_true,
        "anom_mask": anom_mask.astype(np.uint8),
        "meta": meta,
    }


def _pack_split(samples: List[Dict[str, Any]], out_dir: Path, name: str) -> Tuple[Path, Path]:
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
    return npz_path, meta_path


def generate_structured_independent_split(
    split_tag: str,
    split_seed: int,
    n_per_regime: int,
    nt: int,
    nx: int,
    dt: float,
    f_ref_hz: float,
    q_min: float = 20.0,
    q_max: float = 150.0,
) -> List[Dict[str, Any]]:
    """Generate a 4-regime x 6-family balanced split with explicit independent per-component sub-seeds."""
    if n_per_regime % len(SURVEY_FAMILIES) != 0:
        raise ValueError(
            f"n_per_regime ({n_per_regime}) must be divisible by {len(SURVEY_FAMILIES)} geological families"
        )
    samples: List[Dict[str, Any]] = []
    global_idx = 0
    for r_idx, (rname, nmode, snr_rng, force_q) in enumerate(REGIME_SPECS):
        for idx in range(n_per_regime):
            fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
            ss_root = np.random.SeedSequence([int(split_seed), int(r_idx), int(idx)])
            child_ss = ss_root.spawn(4)
            geo_seed = int(child_ss[0].generate_state(1, dtype=np.uint64)[0])
            q_seed = int(child_ss[1].generate_state(1, dtype=np.uint64)[0])
            wav_seed = int(child_ss[2].generate_state(1, dtype=np.uint64)[0])
            noise_seed = int(child_ss[3].generate_state(1, dtype=np.uint64)[0])

            rng_geo = np.random.default_rng(geo_seed)
            rng_q = np.random.default_rng(q_seed)
            rng_wav = np.random.default_rng(wav_seed)
            rng_noise = np.random.default_rng(noise_seed)

            qa = force_q if force_q is not None else _sample_q_arch(rng_q)
            nr = "white" if nmode == "white" else ("colored_corr" if idx % 3 != 0 else "colored_coherent")
            snr = float(rng_noise.uniform(snr_rng[0], snr_rng[1]))
            mid = f"{split_tag}_{split_seed}_{global_idx:04d}"

            s = _synthesize_from_components(
                family=fam,
                q_archetype=qa,
                noise_regime=nr,
                snr_db=snr,
                nt=nt,
                nx=nx,
                dt=dt,
                f_ref_hz=f_ref_hz,
                rng_geo=rng_geo,
                rng_wav=rng_wav,
                rng_q=rng_q,
                rng_noise=rng_noise,
                q_min=q_min,
                q_max=q_max,
                mother_model_id=mid,
                extra_meta={
                    "split_tag": split_tag,
                    "split_seed": int(split_seed),
                    "test_regime": rname,
                    "stratum": f"{rname}__{fam}",
                    "geo_seed": geo_seed,
                    "q_seed": q_seed,
                    "wavelet_seed": wav_seed,
                    "noise_seed": noise_seed,
                },
            )
            samples.append(s)
            global_idx += 1
    return samples



if __name__ == '__main__':
    import sys
    base=Path(sys.argv[1])
    arr=generate_structured_independent_split("DEV",2026122701,60,256,128,.004,125.)
    _pack_split(arr,base,"dev_240")
    files=list(base.glob("*_meta.json"))+list(base.glob("data/time*/*_meta.json"))
    hashes=[x["refl_sha256"] for file in files for x in json.loads(file.read_text(encoding='utf8'))]
    print(len(hashes),len(set(hashes)))
    assert len(set(hashes))==len(hashes)==1632
