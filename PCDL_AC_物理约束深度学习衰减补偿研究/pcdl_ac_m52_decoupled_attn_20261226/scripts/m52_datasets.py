"""M5.2 Shared Dataset Verification, M5.1 Reference Sync & Locked Confirmation Generator.

Key guarantees:
1. Reuses exact verified Train(1200)/Val(120)/OrigT1(120)/Dev(240) splits from M5.0/M5.1 (read-only),
   checking SHA-256 integrity and cross-split zero leakage.
2. Refuses to proceed with prepare-refs if any confirm_*.npz already exists prematurely in either
   shared_data_dir or local cache_dir.
3. Copies & SHA-256 verifies M5.0/M5.1 reference dev_240 eval JSONs (M2, M4, M5-G, M5-L) into
   results/ref_m51_evals/ so M5.2 analysis and audits are 100% self-contained.
4. Locked confirmation set generator refuses to create confirm_{N} until all 15 confirmation checkpoints
   are saved on disk, then verifies zero leakage across all 5 splits (Train/Val/OrigT1/Dev/Confirm).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from m52_config import M52_ROOT, ensure_baseline_on_syspath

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


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(str(a.dtype).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def _sample_q_arch(rng: np.random.Generator) -> str:
    return str(rng.choice(Q_ARCHETYPES, p=list(Q_ARCH_PROBS)))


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
    refl = generate_geological_reflectivity(family, nt=nt, nx=nx, rng=rng_geo)
    wav, wmeta = sample_random_wavelet(rng_wav, dt=dt)
    D_sta = _convolve_section_wavelet(refl, wav)
    Q_field, anom_mask = generate_q_field(q_archetype, nt=nt, nx=nx, rng=rng_q, q_min=q_min, q_max=q_max)
    D_clean_att = apply_wang_2d(D_sta, Q_field, dt=dt, f_ref=f_ref_hz)

    if noise_regime == "white":
        D_obs = add_white_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng_noise)
    elif noise_regime == "colored_corr":
        D_obs = add_colored_correlated_noise_snr(
            D_clean_att, dt=dt, snr_db=snr_db, rng=rng_noise,
            band_hz=(8.0, 85.0), sigma_x=float(rng_noise.uniform(1.2, 3.2)),
            student_df=float(rng_noise.uniform(3.0, 6.0)), spike_frac=0.002, add_coherent=False,
        )
    elif noise_regime == "colored_coherent":
        D_obs = add_colored_correlated_noise_snr(
            D_clean_att, dt=dt, snr_db=snr_db, rng=rng_noise,
            band_hz=(8.0, 85.0), sigma_x=float(rng_noise.uniform(1.2, 3.0)),
            student_df=float(rng_noise.uniform(3.0, 6.0)), spike_frac=0.002, add_coherent=True,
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
    if n_per_regime % len(SURVEY_FAMILIES) != 0:
        raise ValueError(f"n_per_regime ({n_per_regime}) must be divisible by {len(SURVEY_FAMILIES)}")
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

            samples.append(
                _synthesize_from_components(
                    family=fam, q_archetype=qa, noise_regime=nr, snr_db=snr,
                    nt=nt, nx=nx, dt=dt, f_ref_hz=f_ref_hz,
                    rng_geo=rng_geo, rng_wav=rng_wav, rng_q=rng_q, rng_noise=rng_noise,
                    q_min=q_min, q_max=q_max, mother_model_id=mid,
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
            )
            global_idx += 1
    return samples


def verify_cross_split_leakage(
    split_meta_paths: Dict[str, Path], q_min: float = 20.0, q_max: float = 150.0
) -> Dict[str, Any]:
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

            q_lo, q_hi = float(m["q_min"]), float(m["q_max"])
            if q_lo < q_min - 1e-6 or q_hi > q_max + 1e-6:
                q_violations.append(f"{sname}[{idx}] Q range [{q_lo:.3f}, {q_hi:.3f}] outside [{q_min}, {q_max}]")
            if "test_regime" in m:
                k = f"{m['test_regime']}__{m['family']}"
                sc[k] = sc.get(k, 0) + 1
        if sc:
            stratum_checks[sname] = sc

    balance_errors: List[str] = []
    for sname, sc in stratum_checks.items():
        if len(sc) != len(REGIME_SPECS) * len(SURVEY_FAMILIES):
            balance_errors.append(f"{sname}: expected 24 strata, found {len(sc)}")
        if len(set(sc.values())) != 1:
            balance_errors.append(f"{sname}: unbalanced strata counts {sorted(set(sc.values()))}")

    return {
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


def verify_and_sync_m52_refs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify shared pre-confirm splits, assert confirm_* is untouched, and sync M5.0/M5.1 reference evals."""
    shared_dir = Path(str(cfg["resolved_shared_data_dir"]))
    cache_data = Path(str(cfg["resolved_cache_dir"])) / "data"
    m51_root = Path(str(cfg["resolved_m51_root_dir"]))
    m51_cache = Path(str(cfg["resolved_m51_cache_dir"]))

    # 1. Confirm untouched check across both shared and local data directories
    premature = []
    for d in (shared_dir, cache_data):
        if d.exists():
            for p in d.glob("confirm_*.npz"):
                premature.append(str(p))
    if premature:
        raise RuntimeError(f"Confirmation dataset already exists prematurely: {premature}")

    # 2. Verify required pre-confirm splits exist and pass leakage check
    split_names = {
        "train": "train_1200",
        "val": "val_120",
        "orig_t1": "orig_t1_120",
        "dev": "dev_240",
    }
    splits: Dict[str, str] = {}
    meta_paths: Dict[str, str] = {}
    split_hashes: Dict[str, str] = {}
    for k, stem in split_names.items():
        npz_p = shared_dir / f"{stem}.npz"
        meta_p = shared_dir / f"{stem}_meta.json"
        if not npz_p.exists() or not meta_p.exists():
            raise FileNotFoundError(f"Missing required shared split {stem} in {shared_dir}")
        splits[k] = str(npz_p)
        meta_paths[k] = str(meta_p)
        split_hashes[k] = file_sha256(npz_p)

    leak = verify_cross_split_leakage(
        {k: Path(v) for k, v in meta_paths.items()},
        q_min=float(cfg["grid"]["q_true_min"]),
        q_max=float(cfg["grid"]["q_true_max"]),
    )
    if not leak["passed"]:
        raise RuntimeError(f"Shared data leakage verification failed: {leak}")

    # 3. Copy & verify M5.0/M5.1 reference dev_240 evaluations and train summaries
    ref_eval_dst = M52_ROOT / "results" / "ref_m51_evals"
    ref_train_dst = M52_ROOT / "results" / "ref_m51_train"
    ref_eval_dst.mkdir(parents=True, exist_ok=True)
    ref_train_dst.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in cfg["training"]["dev_seeds"]]
    ref_archs = list(cfg["models"]["reused_reference_architectures"])
    ref_manifest: Dict[str, Any] = {}
    for arch in ref_archs:
        is_m50 = arch in ("M2_MultiScaleUNet", "M4_HybridConvTrans")
        tag = "m50" if is_m50 else "m51dev"
        ckpt_sub = "m50_repro" if is_m50 else "m51_dev"
        ref_manifest[arch] = []
        for sd in seeds:
            rid = f"{tag}__{arch}__S{sd}"
            src_ev = m51_root / "results" / "eval_runs" / f"{rid}__dev_240.json"
            src_tr = m51_root / "results" / "train_runs" / f"{rid}.json"
            src_ck = m51_cache / "checkpoints" / ckpt_sub / f"{rid}.pt"
            if not src_ev.exists() or not src_tr.exists():
                raise FileNotFoundError(f"Missing upstream M5.1 reference file: {src_ev} or {src_tr}")
            dst_ev = ref_eval_dst / src_ev.name
            dst_tr = ref_train_dst / src_tr.name
            shutil.copy2(src_ev, dst_ev)
            shutil.copy2(src_tr, dst_tr)

            tr_obj = json.loads(dst_tr.read_text(encoding="utf-8"))
            ck_ok = src_ck.exists() and (file_sha256(src_ck) == tr_obj.get("ckpt_sha256"))
            if not ck_ok:
                raise RuntimeError(f"Upstream checkpoint missing or SHA-256 mismatch: {src_ck}")
            ref_manifest[arch].append({
                "run_id": rid,
                "seed": sd,
                "eval_json": str(dst_ev.relative_to(M52_ROOT).as_posix()),
                "eval_sha256": file_sha256(dst_ev),
                "ckpt_sha256_verified": True,
                "ckpt_sha256": tr_obj["ckpt_sha256"],
            })

    manifest = {
        "confirm_untouched_verified": True,
        "splits": splits,
        "meta_paths": meta_paths,
        "split_npz_sha256": split_hashes,
        "leakage_check": leak,
        "upstream_m51_refs": ref_manifest,
    }
    out_p = M52_ROOT / "results" / "m52_refs_manifest.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def generate_m52_confirm_dataset(
    cfg: Dict[str, Any],
    n_confirm: int,
    required_checkpoints: Sequence[Path],
    force: bool = False,
) -> Dict[str, Any]:
    """Locked confirmation generator: refuses to create confirm_{N} until all confirmation ckpts are fixed."""
    allowed_sizes = [int(x) for x in cfg["dataset_splits"]["confirm_candidate_sizes"]]
    if int(n_confirm) not in allowed_sizes:
        raise ValueError(f"n_confirm={n_confirm} not in allowed candidate sizes {allowed_sizes}")
    if int(n_confirm) % (len(REGIME_SPECS) * len(SURVEY_FAMILIES)) != 0:
        raise ValueError(f"n_confirm={n_confirm} must be divisible by 24 strata")

    missing = [str(p) for p in required_checkpoints if not Path(p).exists()]
    if missing:
        raise RuntimeError(
            f"Refusing to generate confirmation set before all checkpoints are locked! Missing {len(missing)}: {missing[:5]}"
        )

    ref_p = M52_ROOT / "results" / "m52_refs_manifest.json"
    if not ref_p.exists():
        raise FileNotFoundError(f"Run prepare-refs first; missing {ref_p}")
    manifest = json.loads(ref_p.read_text(encoding="utf-8"))

    conf_dir = Path(str(cfg["resolved_cache_dir"])) / "data"
    conf_dir.mkdir(parents=True, exist_ok=True)
    split_name = f"confirm_{int(n_confirm)}"
    npz_path = conf_dir / f"{split_name}.npz"
    meta_path = conf_dir / f"{split_name}_meta.json"
    if not (npz_path.exists() and meta_path.exists()) or force:
        grid = cfg["grid"]
        splits = cfg["dataset_splits"]
        print(f"[M5.2 DataGen] Generating locked confirmation set {split_name} (seed={splits['confirm_seed']})...", flush=True)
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
        npz_path, meta_path = _pack_split(conf_samples, conf_dir, split_name)

    manifest["splits"][split_name] = str(npz_path)
    manifest["meta_paths"][split_name] = str(meta_path)
    manifest["split_npz_sha256"][split_name] = file_sha256(npz_path)
    leak = verify_cross_split_leakage(
        {k: Path(v) for k, v in manifest["meta_paths"].items()},
        q_min=float(cfg["grid"]["q_true_min"]),
        q_max=float(cfg["grid"]["q_true_max"]),
    )
    manifest["leakage_check_with_confirm"] = leak
    if not leak["passed"]:
        raise RuntimeError(f"Cross-split leakage check failed with {split_name}: {leak}")

    ref_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
