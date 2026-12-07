"""Main CLI entrypoint for Volve field AVO well-tie P0-5 redesign experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

# Ensure strictly local P0 redesign src/ is imported (never legacy volve_avo_well_tie_20261128)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import volve_avo
from volve_avo.config import load_config
from volve_avo.io_volve import (
    RegionalCmpPool,
    load_time_depth_csv,
    load_volve_las,
    load_volve_regional_cmp_pool,
    load_volve_segy_well_gather,
    load_vsp_q_csv,
)
from volve_avo.operators import load_callable_hook
from volve_avo.pipeline import run_pipeline

assert _SRC_DIR.resolve() in Path(volve_avo.__file__).resolve().parents, (
    f"Imported wrong volve_avo package: {volve_avo.__file__}"
)


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    alt = _PROJECT_ROOT / p
    return alt if alt.exists() else p


def _load_regional_pool_with_fallback(cfg_paths: Any, disable_regional: bool = False) -> RegionalCmpPool | None:
    if disable_regional:
        return None
    primary = _resolve_path(cfg_paths.regional_seismic_segy) if cfg_paths.regional_seismic_segy else None
    if primary is not None and primary.exists() and primary.stat().st_size > 10_000:
        pool = load_volve_regional_cmp_pool([primary], is_regional_transect=True)
        print(
            f"[REGIONAL] Loaded OSDU S3 regional transect: {len(pool.cmps)} CMPs, "
            f"aperture={pool.spatial_aperture_m:.1f} m ({primary})"
        )
        return pool
    fallback_paths = [_resolve_path(p) for p in cfg_paths.regional_fallback_segy_list]
    fallback_paths = [p for p in fallback_paths if p.exists()]
    if fallback_paths:
        pool = load_volve_regional_cmp_pool(fallback_paths, is_regional_transect=False)
        print(
            f"[REGIONAL FALLBACK] S3 transect unavailable; pooled {len(pool.cmps)} local 3D CDPs "
            f"across {len(fallback_paths)} files, aperture={pool.spatial_aperture_m:.1f} m (Fresnel-zone limited)."
        )
        return pool
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Volve field AVO well-tie P0-5 redesign experiment."
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory")
    parser.add_argument("--inline", type=int, default=None, help="Explicit well-adjacent inline")
    parser.add_argument("--xline", type=int, default=None, help="Explicit well-adjacent crossline")
    parser.add_argument("--q-estimator-hook", type=str, default=None, help="Custom Q estimator hook 'pkg.mod:fn'")
    parser.add_argument("--compensator-hook", type=str, default=None, help="Custom compensator hook 'pkg.mod:fn'")
    parser.add_argument("--disable-regional-pool", action="store_true", help="Ablation: disable regional multi-CMP pool")
    parser.add_argument("--force-local-50cdp", action="store_true", help="Ablation: use local 50-CDP fallback pool")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures")
    args = parser.parse_args()

    cfg = load_config(_resolve_path(str(args.config)))
    td_table = load_time_depth_csv(_resolve_path(cfg.paths.well_td_csv))
    vsp_q = load_vsp_q_csv(_resolve_path(cfg.paths.vsp_q_csv))

    target_tvdss_range = (
        float(td_table.twt_to_depth(cfg.windows.target_window_s[0])),
        float(td_table.twt_to_depth(cfg.windows.target_window_s[1])),
    )
    well = load_volve_las(
        _resolve_path(cfg.paths.well_las),
        survey_csv=_resolve_path(cfg.paths.well_survey_csv) if cfg.paths.well_survey_csv else None,
        target_tvdss_range_m=target_tvdss_range,
    )
    gather = load_volve_segy_well_gather(
        _resolve_path(cfg.paths.seismic_segy),
        target_inline=args.inline,
        target_xline=args.xline,
        target_xy_m=well.target_xy_m,
        half_width=cfg.conditioning.supergather_half_width,
    )
    print(
        f"[GATHER] IL={gather.inline}, XL={gather.crossline}, hw={cfg.conditioning.supergather_half_width}, "
        f"n_cdps={gather.metadata.get('n_cdps_supergather')}, n_traces={gather.metadata.get('n_traces_supergather')}"
    )

    if args.force_local_50cdp:
        fallback_paths = [_resolve_path(p) for p in cfg.paths.regional_fallback_segy_list]
        fallback_paths = [p for p in fallback_paths if p.exists()]
        regional_pool = load_volve_regional_cmp_pool(fallback_paths, is_regional_transect=False)
        print(
            f"[REGIONAL LOCAL-50CDP] Pooled {len(regional_pool.cmps)} local 3D CDPs, "
            f"aperture={regional_pool.spatial_aperture_m:.1f} m"
        )
    else:
        regional_pool = _load_regional_pool_with_fallback(cfg.paths, disable_regional=args.disable_regional_pool)

    q_hook = load_callable_hook(args.q_estimator_hook)
    comp_hook = load_callable_hook(args.compensator_hook)

    res = run_pipeline(
        gather_data=gather,
        well_data=well,
        td_table=td_table,
        vsp_q=vsp_q,
        cfg=cfg,
        q_estimator=q_hook,
        compensator=comp_hook,
        regional_cmp_pool=regional_pool,
        output_dir=args.output_dir,
        generate_plots=not args.no_plots,
    )

    print("\n=== GATE 0 AUDIT ===")
    for msg in res.gate0.messages:
        print(" ", msg)
    print(f"Gate 0 Passed: {res.gate0.passed} | Trigger Gate 2: {res.gate0.trigger_gate2}")

    print("\n=== C1-C5 ACCEPTANCE VERDICT ===")
    print(f"Overall Verdict: {'PASS' if res.verdict.passed else 'FAIL'}")
    for k, ok in res.verdict.checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    print("\nArtifacts written:")
    for k, v in res.output_files.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
