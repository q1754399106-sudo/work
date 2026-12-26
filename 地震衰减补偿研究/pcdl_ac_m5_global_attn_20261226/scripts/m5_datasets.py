"""Zero-Leakage Multi-Split Dataset Builder & Cross-Split Deduplication Firewall for M5.

Key guarantees:
1. Train (1,200, seed 2026122601), Val (120, seed 2026122602), and Orig T1 (120, seed 2026122603)
   reproduce the EXACT RNG call sequence of commit 1ed17fad (`baseline_1ed17fad/scripts/datasets_multisurvey.py`)
   while also recording `mother_model_id` and `refl_sha256` without consuming any extra RNG draws.
2. New Dev (240, seed 2026122701) and New Confirm (480/720/960, seed 2026122702) use independent
   mother models with explicit per-component deterministic sub-seeds (`geo_seed`, `q_seed`,
   `wavelet_seed`, `noise_seed`) derived via `np.random.SeedSequence`, evenly balanced across all
   4 regimes x 6 geological families = 24 strata.
3. Confirm split generation is guarded so it cannot be created until confirmation checkpoints are fixed
   (unless explicitly overridden during unit tests).
4. Cross-split leakage verifier enforces 0 collisions on `mother_model_id`, `refl_sha256`, and `d_sta_sha256`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from m5_config import ensure_baseline_on_syspath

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


def verify_cross_split_leakage(split_meta_paths: Dict[str, Path], q_min: float = 20.0, q_max: float = 150.0) -> Dict[str, Any]:
    """Verify zero cross-split overlap in mother_model_id, refl_sha256, and d_sta_sha256 + Q range & stratum balance."""
    seen_mid: Dict[str, str] = {}
    seen_refl: Dict[str, str] = {}
    seen_dsta: Dict[str, str] = {}
    collisions: List[str] = []
    q_violations: List[str] = []
    split_counts: Dict[str, int] = {}
    stratum_checks: Dict[str, Dict[str, int]] = {}

    for sname, mpath in split_meta_paths.items():
        metas: List[Dict[str, Any]] = json.loads(mpath.read_text(encoding="utf-8"))
        split_counts[sname] = len(metas)
        sc: Dict[str, int] = {}
        for idx, m in enumerate(metas):
            mid = str(m["mother_model_id"])
            rhash = str(m["refl_sha256"])
            dhash = str(m["d_sta_sha256"])
            if mid in seen_mid:
                collisions.append(f"mother_model_id collision: {mid} in {seen_mid[mid]} and {sname}[{idx}]")
            else:
                seen_mid[mid] = f"{sname}[{idx}]"
            if rhash in seen_refl:
                collisions.append(f"refl_sha256 collision: {rhash[:12]} in {seen_refl[rhash]} and {sname}[{idx}]")
            else:
                seen_refl[rhash] = f"{sname}[{idx}]"
            if dhash in seen_dsta:
                collisions.append(f"d_sta_sha256 collision: {dhash[:12]} in {seen_dsta[dhash]} and {sname}[{idx}]")
            else:
                seen_dsta[dhash] = f"{sname}[{idx}]"

            q_lo = float(m["q_min"])
            q_hi = float(m["q_max"])
            if q_lo < q_min - 1e-6 or q_hi > q_max + 1e-6:
                q_violations.append(f"{sname}[{idx}] Q range [{q_lo:.3f}, {q_hi:.3f}] outside [{q_min}, {q_max}]")

            if "test_regime" in m:
                k = f"{m['test_regime']}__{m['family']}"
                sc[k] = sc.get(k, 0) + 1
        if sc:
            stratum_checks[sname] = sc

    # Verify balanced 24 strata on structured splits
    balance_errors: List[str] = []
    for sname, sc in stratum_checks.items():
        if len(sc) != len(REGIME_SPECS) * len(SURVEY_FAMILIES):
            balance_errors.append(f"{sname}: expected 24 strata, found {len(sc)}")
        counts_set = set(sc.values())
        if len(counts_set) != 1:
            balance_errors.append(f"{sname}: unbalanced strata counts {sorted(counts_set)}")

    report = {
        "n_splits_checked": len(split_meta_paths),
        "split_counts": split_counts,
        "n_unique_mother_models": len(seen_mid),
        "n_unique_refl_hashes": len(seen_refl),
        "n_collisions": len(collisions),
        "collisions": collisions,
        "n_q_violations": len(q_violations),
        "q_violations": q_violations,
        "n_balance_errors": len(balance_errors),
        "balance_errors": balance_errors,
        "passed": (len(collisions) == 0 and len(q_violations) == 0 and len(balance_errors) == 0),
    }
    return report


def generate_m5_pre_confirm_datasets(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Generate Train(1200), Val(120), OrigT1(120), and New Dev(240). Never generates Confirm prematurely."""
    data_dir = Path(str(cfg["resolved_cache_dir"])) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "m5_data_manifest.json"
    if manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    grid = cfg["grid"]
    splits = cfg["dataset_splits"]
    nt = int(grid["nt"])
    nx = int(grid["nx"])
    dt = float(grid["dt"])
    f_ref = float(grid["f_ref_hz"])
    q_min = float(grid["q_true_min"])
    q_max = float(grid["q_true_max"])

    manifest: Dict[str, Any] = {"splits": {}, "meta_paths": {}, "baseline_parity_check": {}}

    # 1. Train 1200 (bit-for-bit identical RNG sequence to commit 1ed17fad)
    rng_tr = np.random.default_rng(int(splits["train_seed"]))
    n_train = int(splits["n_train"])
    tr_samples: List[Dict[str, Any]] = []
    for idx in range(n_train):
        fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
        qa = _sample_q_arch(rng_tr)
        nr = _sample_noise_regime(rng_tr)
        snr = float(rng_tr.uniform(2.0, 20.0))
        mid = f"TRAIN_{splits['train_seed']}_{idx:04d}"
        s = _synthesize_from_components(
            fam, qa, nr, snr, nt, nx, dt, f_ref,
            rng_geo=rng_tr, rng_wav=rng_tr, rng_q=rng_tr, rng_noise=rng_tr,
            q_min=q_min, q_max=q_max, mother_model_id=mid,
            extra_meta={"split_tag": "train_1200", "split_seed": int(splits["train_seed"])},
        )
        tr_samples.append(s)
        if (idx + 1) % 300 == 0 or (idx + 1) == n_train:
            print(f"[M5 DataGen] train_1200: {idx + 1}/{n_train}", flush=True)
    p_tr, m_tr = _pack_split(tr_samples, data_dir, "train_1200")
    manifest["splits"]["train"] = str(p_tr)
    manifest["meta_paths"]["train"] = str(m_tr)

    # 2. Val 120 (bit-for-bit identical RNG sequence to commit 1ed17fad)
    rng_va = np.random.default_rng(int(splits["val_seed"]))
    n_val = int(splits["n_val"])
    va_samples: List[Dict[str, Any]] = []
    for idx in range(n_val):
        fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
        qa = _sample_q_arch(rng_va)
        nr = _sample_noise_regime(rng_va)
        snr = float(rng_va.uniform(2.0, 18.0))
        mid = f"VAL_{splits['val_seed']}_{idx:04d}"
        s = _synthesize_from_components(
            fam, qa, nr, snr, nt, nx, dt, f_ref,
            rng_geo=rng_va, rng_wav=rng_va, rng_q=rng_va, rng_noise=rng_va,
            q_min=q_min, q_max=q_max, mother_model_id=mid,
            extra_meta={"split_tag": "val_120", "split_seed": int(splits["val_seed"])},
        )
        va_samples.append(s)
    p_va, m_va = _pack_split(va_samples, data_dir, "val_120")
    manifest["splits"]["val"] = str(p_va)
    manifest["meta_paths"]["val"] = str(m_va)

    # 3. Orig T1 120 (bit-for-bit identical RNG sequence to commit 1ed17fad)
    rng_id = np.random.default_rng(int(splits["orig_t1_seed"]))
    n_per_t1 = int(splits["n_orig_t1_per_regime"])
    t1_samples: List[Dict[str, Any]] = []
    g_i = 0
    for rname, nmode, snr_rng, force_q in REGIME_SPECS:
        for idx in range(n_per_t1):
            fam = SURVEY_FAMILIES[idx % len(SURVEY_FAMILIES)]
            qa = force_q if force_q is not None else _sample_q_arch(rng_id)
            nr = "white" if nmode == "white" else ("colored_corr" if idx % 3 != 0 else "colored_coherent")
            snr = float(rng_id.uniform(snr_rng[0], snr_rng[1]))
            mid = f"ORIGT1_{splits['orig_t1_seed']}_{g_i:04d}"
            s = _synthesize_from_components(
                fam, qa, nr, snr, nt, nx, dt, f_ref,
                rng_geo=rng_id, rng_wav=rng_id, rng_q=rng_id, rng_noise=rng_id,
                q_min=q_min, q_max=q_max, mother_model_id=mid,
                extra_meta={
                    "split_tag": "orig_t1_120",
                    "split_seed": int(splits["orig_t1_seed"]),
                    "test_regime": rname,
                    "stratum": f"{rname}__{fam}",
                },
            )
            t1_samples.append(s)
            g_i += 1
    p_t1, m_t1 = _pack_split(t1_samples, data_dir, "orig_t1_120")
    manifest["splits"]["orig_t1"] = str(p_t1)
    manifest["meta_paths"]["orig_t1"] = str(m_t1)

    # 4. New Dev 240 (4 regimes x 60, independent mother-model sub-seeds)
    print("[M5 DataGen] Generating new dev_240 (seed=2026122701)...", flush=True)
    dev_samples = generate_structured_independent_split(
        split_tag="DEV",
        split_seed=int(splits["dev_seed"]),
        n_per_regime=int(splits["n_dev_per_regime"]),
        nt=nt, nx=nx, dt=dt, f_ref_hz=f_ref, q_min=q_min, q_max=q_max,
    )
    p_dev, m_dev = _pack_split(dev_samples, data_dir, "dev_240")
    manifest["splits"]["dev"] = str(p_dev)
    manifest["meta_paths"]["dev"] = str(m_dev)

    # 5. Optional bit-for-bit parity verification against original baseline cache (if present on disk)
    base_cache_str = str(cfg.get("resolved_baseline_cache_dir", "")).strip()
    if base_cache_str:
        bdir = Path(base_cache_str) / "data"
        pairs = [("train", p_tr, bdir / "train_1200.npz"), ("val", p_va, bdir / "val_120.npz"), ("orig_t1", p_t1, bdir / "test_id_120.npz")]
        for k, new_p, old_p in pairs:
            if old_p.exists():
                zn, zo = np.load(new_p), np.load(old_p)
                max_diffs = {arrk: float(np.max(np.abs(zn[arrk].astype(np.float64) - zo[arrk].astype(np.float64)))) for arrk in ("D_obs", "D_sta", "beta_true", "tstar_true")}
                manifest["baseline_parity_check"][k] = {
                    "baseline_file": str(old_p),
                    "exact_equal": all(v == 0.0 for v in max_diffs.values()),
                    "max_abs_diff": max_diffs,
                }

    # 6. Cross-split leakage verification across Train/Val/OrigT1/Dev
    leak = verify_cross_split_leakage(
        {k: Path(v) for k, v in manifest["meta_paths"].items()}, q_min=q_min, q_max=q_max
    )
    manifest["leakage_check"] = leak
    if not leak["passed"]:
        raise RuntimeError(f"Cross-split leakage or balance failure: {leak}")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def generate_m5_confirm_dataset(
    cfg: Dict[str, Any],
    n_confirm: int,
    required_checkpoints: Sequence[Path],
    force: bool = False,
) -> Dict[str, Any]:
    """Locked confirmation set generator: refuses to run unless all confirmation checkpoints are fixed on disk."""
    allowed_sizes = [int(x) for x in cfg["dataset_splits"]["confirm_candidate_sizes"]]
    if int(n_confirm) not in allowed_sizes:
        raise ValueError(f"n_confirm={n_confirm} not in allowed candidate sizes {allowed_sizes}")
    if int(n_confirm) % (len(REGIME_SPECS) * len(SURVEY_FAMILIES)) != 0:
        raise ValueError(f"n_confirm={n_confirm} must be divisible by 24 strata")

    missing = [str(p) for p in required_checkpoints if not Path(p).exists()]
    if missing:
        raise RuntimeError(
            f"Refusing to generate confirmation set before all checkpoints are locked! Missing {len(missing)} ckpts: {missing[:5]}"
        )

    data_dir = Path(str(cfg["resolved_cache_dir"])) / "data"
    manifest_path = data_dir / "m5_data_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run prepare-data first; missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    split_name = f"confirm_{int(n_confirm)}"
    npz_path = data_dir / f"{split_name}.npz"
    meta_path = data_dir / f"{split_name}_meta.json"
    if not (npz_path.exists() and meta_path.exists()) or force:
        grid = cfg["grid"]
        splits = cfg["dataset_splits"]
        print(f"[M5 DataGen] Generating locked confirmation set {split_name} (seed={splits['confirm_seed']})...", flush=True)
        conf_samples = generate_structured_independent_split(
            split_tag="CONFIRM",
            split_seed=int(splits["confirm_seed"]),
            n_per_regime=int(n_confirm) // len(REGIME_SPECS),
            nt=int(grid["nt"]),
            nx=int(grid["nx"]),
            dt=float(grid["dt"]),
            f_ref_hz=float(grid["f_ref_hz"]),
            q_min=float(grid["q_true_min"]),
            q_max=float(grid["q_true_max"]),
        )
        npz_path, meta_path = _pack_split(conf_samples, data_dir, split_name)

    manifest["splits"][split_name] = str(npz_path)
    manifest["meta_paths"][split_name] = str(meta_path)
    leak = verify_cross_split_leakage(
        {k: Path(v) for k, v in manifest["meta_paths"].items()},
        q_min=float(cfg["grid"]["q_true_min"]),
        q_max=float(cfg["grid"]["q_true_max"]),
    )
    manifest["leakage_check_with_confirm"] = leak
    if not leak["passed"]:
        raise RuntimeError(f"Cross-split leakage check failed with {split_name}: {leak}")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
