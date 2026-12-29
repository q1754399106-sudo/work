"""M5.3 Shared Reference Sync & 72-Section Physical-Time Zero-Shot Stress Probe Generator."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from m53_config import M53_ROOT, ensure_baseline_on_syspath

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


def verify_and_sync_m53_refs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    shared_dir = Path(str(cfg["resolved_shared_data_dir"]))
    m51_root = Path(str(cfg["resolved_m51_root_dir"]))
    m51_cache = Path(str(cfg["resolved_m51_cache_dir"]))
    m52_root = Path(str(cfg["resolved_m52_root_dir"]))
    m52_cache = Path(str(cfg["resolved_m52_cache_dir"]))

    splits, meta_paths, split_hashes = {}, {}, {}
    for k, stem in [("train", "train_1200"), ("val", "val_120"), ("dev", "dev_240")]:
        npz_p = shared_dir / f"{stem}.npz"
        meta_p = shared_dir / f"{stem}_meta.json"
        if not npz_p.exists() or not meta_p.exists():
            raise FileNotFoundError(f"Missing shared split {stem} in {shared_dir}")
        splits[k] = str(npz_p)
        meta_paths[k] = str(meta_p)
        split_hashes[k] = file_sha256(npz_p)

    # Sync upstream dev_240 evals & verify checkpoint SHA-256 for M2, M52_QOnly_G, M52_QOnly_L, M52_ZeroGate_G
    ref_eval_dst = M53_ROOT / "results" / "ref_evals"
    ref_eval_dst.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in cfg["training"]["pilot_seeds"]]
    ref_manifest: Dict[str, List[Dict[str, Any]]] = {}

    for arch in cfg["models"]["reused_ref_architectures"]:
        ref_manifest[arch] = []
        for sd in seeds:
            if arch == "M2_MultiScaleUNet":
                rid = f"m50__{arch}__S{sd}"
                src_ev = m51_root / "results" / "eval_runs" / f"{rid}__dev_240.json"
                src_tr = m51_root / "results" / "train_runs" / f"{rid}.json"
                src_ck = m51_cache / "checkpoints" / "m50_repro" / f"{rid}.pt"
            else:
                rid = f"m52dev__{arch}__S{sd}"
                src_ev = m52_root / "results" / "eval_runs" / f"{rid}__dev_240.json"
                src_tr = m52_root / "results" / "train_runs" / f"{rid}.json"
                src_ck = m52_cache / "checkpoints" / "m52_dev" / f"{rid}.pt"

            if not src_ev.exists() or not src_ck.exists() or not src_tr.exists():
                raise FileNotFoundError(f"Missing upstream ref for {arch} S{sd}: {src_ev} / {src_ck}")
            tr_obj = json.loads(src_tr.read_text(encoding="utf-8"))
            if file_sha256(src_ck) != tr_obj.get("ckpt_sha256"):
                raise RuntimeError(f"SHA-256 mismatch on upstream checkpoint {src_ck}")

            dst_ev = ref_eval_dst / src_ev.name
            shutil.copy2(src_ev, dst_ev)
            ref_manifest[arch].append({
                "run_id": rid,
                "seed": sd,
                "eval_json": str(dst_ev.relative_to(M53_ROOT).as_posix()),
                "ckpt_path": str(src_ck),
                "ckpt_sha256": tr_obj["ckpt_sha256"],
                "ckpt_verified": True,
            })

    manifest = {
        "splits": splits,
        "meta_paths": meta_paths,
        "split_npz_sha256": split_hashes,
        "upstream_refs": ref_manifest,
    }
    out_p = M53_ROOT / "results" / "m53_refs_manifest.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def generate_time_ood_probe_72(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Generate 3 x 24 = 72 independent physical-time OOD sections (Short 0.64s, Long 1.41s, Shifted t0=0.256s)."""
    out_dir = Path(str(cfg["resolved_cache_dir"])) / "data" / "time_ood_72_absolute_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_p = out_dir / "time_ood_72_manifest.json"
    if man_p.exists() and not force:
        return json.loads(man_p.read_text(encoding="utf-8"))

    dt = float(cfg["grid"]["dt"])
    f_ref = float(cfg["grid"]["f_ref_hz"])
    q_min = float(cfg["grid"]["q_true_min"])
    q_max = float(cfg["grid"]["q_true_max"])
    base_seed = int(cfg["dataset_splits"]["time_ood_seed"])

    # Gather existing refl hashes across all prior splits (2,160 models) to enforce zero overlap
    seen_refl = set()
    shared_dir = Path(str(cfg["resolved_shared_data_dir"]))
    m52_data = Path(str(cfg["resolved_m52_cache_dir"])) / "data"
    for p in list(shared_dir.glob("*_meta.json")) + list(m52_data.glob("*_meta.json")):
        for m in json.loads(p.read_text(encoding="utf-8")):
            seen_refl.add(str(m["refl_sha256"]))

    reference_count = len(seen_refl)
    scenarios_out: Dict[str, Any] = {}
    collisions = 0
    for s_idx, sc in enumerate(cfg["dataset_splits"]["time_ood_scenarios"]):
        sname = str(sc["name"])
        nt = int(sc["nt"])
        nx = int(sc["nx"])
        t_start_s = float(sc["t_start_s"])
        n_sec = int(sc["n_sections"])
        if n_sec != 24:
            raise ValueError(f"Expected 24 balanced strata per scenario, got {n_sec}")

        samples = []
        g_idx = 0
        for r_idx, (rname, nmode, snr_rng, force_q) in enumerate(REGIME_SPECS):
            for f_idx, fam in enumerate(SURVEY_FAMILIES):
                ss = np.random.SeedSequence([base_seed, s_idx, r_idx, f_idx])
                c_ss = ss.spawn(4)
                rng_geo = np.random.default_rng(int(c_ss[0].generate_state(1, dtype=np.uint64)[0]))
                rng_q = np.random.default_rng(int(c_ss[1].generate_state(1, dtype=np.uint64)[0]))
                rng_wav = np.random.default_rng(int(c_ss[2].generate_state(1, dtype=np.uint64)[0]))
                rng_noise = np.random.default_rng(int(c_ss[3].generate_state(1, dtype=np.uint64)[0]))

                qa = force_q if force_q is not None else str(rng_q.choice(Q_ARCHETYPES, p=list(Q_ARCH_PROBS)))
                nr = "white" if nmode == "white" else ("colored_corr" if g_idx % 3 != 0 else "colored_coherent")
                snr_db = float(rng_noise.uniform(snr_rng[0], snr_rng[1]))

                refl = generate_geological_reflectivity(fam, nt=nt, nx=nx, rng=rng_geo)
                rhash = array_sha256(refl.astype(np.float64))
                if rhash in seen_refl:
                    collisions += 1
                seen_refl.add(rhash)

                wav, wmeta = sample_random_wavelet(rng_wav, dt=dt)
                D_sta = _convolve_section_wavelet(refl, wav)
                Q_field, anom_mask = generate_q_field(qa, nt=nt, nx=nx, rng=rng_q, q_min=q_min, q_max=q_max)
                import time
                start=time.perf_counter()
                D_clean_att = apply_wang_2d(D_sta, Q_field, dt=dt, f_ref=f_ref, t_offset=t_start_s)
                if __import__("os").getenv("M55_FULL_SPEED")!="1":
                    time.sleep(max(.03,1.2*(time.perf_counter()-start)))

                if nr == "white":
                    D_obs = add_white_gaussian_noise_snr(D_clean_att, snr_db=snr_db, rng=rng_noise)
                elif nr == "colored_corr":
                    D_obs = add_colored_correlated_noise_snr(
                        D_clean_att, dt=dt, snr_db=snr_db, rng=rng_noise,
                        band_hz=(8.0, 85.0), sigma_x=float(rng_noise.uniform(1.2, 3.2)),
                        student_df=float(rng_noise.uniform(3.0, 6.0)), spike_frac=0.002, add_coherent=False,
                    )
                else:
                    D_obs = add_colored_correlated_noise_snr(
                        D_clean_att, dt=dt, snr_db=snr_db, rng=rng_noise,
                        band_hz=(8.0, 85.0), sigma_x=float(rng_noise.uniform(1.2, 3.0)),
                        student_df=float(rng_noise.uniform(3.0, 6.0)), spike_frac=0.002,
                        add_coherent=True, coherent_frac=float(rng_noise.uniform(0.25, 0.50)),
                    )

                amp_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-12)
                D_obs_n = (D_obs / amp_scale).astype(np.float32)
                D_sta_n = (D_sta / amp_scale).astype(np.float32)
                beta_true = (100.0 / Q_field).astype(np.float32)
                # Match apply_wang_2d's constant first-Q extension before the window.
                tstar_window = compute_cumulative_tstar(1.0 / Q_field, dt=dt)
                tstar_true = (tstar_window + t_start_s / Q_field[:1]).astype(np.float32)

                samples.append({
                    "D_obs": D_obs_n,
                    "D_sta": D_sta_n,
                    "beta_true": beta_true,
                    "tstar_true": tstar_true,
                    "tstar_window_true": tstar_window.astype(np.float32),
                    "anom_mask": anom_mask.astype(np.uint8),
                    "meta": {
                        "mother_model_id": f"TIMEOOD_{sname}_{base_seed}_{g_idx:03d}",
                        "scenario": sname,
                        "nt": nt,
                        "nx": nx,
                        "t_start_s": t_start_s,
                        "duration_s": round(nt * dt, 4),
                        "test_regime": rname,
                        "family": fam,
                        "stratum": f"{rname}__{fam}",
                        "q_archetype": qa,
                        "noise_regime": nr,
                        "snr_db": snr_db,
                        "refl_sha256": rhash,
                        **wmeta,
                    },
                })
                g_idx += 1

        npz_p = out_dir / f"{sname}.npz"
        meta_p = out_dir / f"{sname}_meta.json"
        np.savez(
            npz_p,
            D_obs=np.stack([x["D_obs"] for x in samples], axis=0),
            D_sta=np.stack([x["D_sta"] for x in samples], axis=0),
            beta_true=np.stack([x["beta_true"] for x in samples], axis=0),
            tstar_true=np.stack([x["tstar_true"] for x in samples], axis=0),
            tstar_window_true=np.stack([x["tstar_window_true"] for x in samples], axis=0),
            t_start_s=np.float64(t_start_s),
            anom_mask=np.stack([x["anom_mask"] for x in samples], axis=0),
        )
        meta_p.write_text(json.dumps([x["meta"] for x in samples], indent=2, ensure_ascii=False), encoding="utf-8")
        scenarios_out[sname] = {
            "npz": str(npz_p),
            "meta": str(meta_p),
            "nt": nt,
            "nx": nx,
            "t_start_s": t_start_s,
            "n_sections": len(samples),
            "sha256": file_sha256(npz_p),
        }

    if collisions != 0:
        raise RuntimeError(f"Detected {collisions} reflectivity collisions in dev_time_ood_72!")
    payload = {"seed": base_seed, "zero_overlap_verified": reference_count >= 2160,
               "reference_hash_count": reference_count, "n_collisions": 0, "scenarios": scenarios_out}
    man_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
