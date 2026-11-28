"""Main CLI entrypoint for running the Volve field self-calibrated Q-compensation & AVO well-tie pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from volve_avo.config import load_config
from volve_avo.io_volve import (
    load_time_depth_csv,
    load_volve_las,
    load_volve_segy_well_gather,
    load_vsp_q_csv,
)
from volve_avo.operators import load_callable_hook
from volve_avo.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Volve field self-calibrated Q-compensation & quantitative AVO well-tie closed loop."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/volve_default.yaml"), help="YAML config path")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory")
    parser.add_argument("--inline", type=int, default=None, help="Explicit well-adjacent inline (optional if survey XY exists)")
    parser.add_argument("--xline", type=int, default=None, help="Explicit well-adjacent crossline")
    parser.add_argument("--q-estimator-hook", type=str, default=None, help="Custom CW-BOSR hook 'pkg.mod:fn'")
    parser.add_argument("--compensator-hook", type=str, default=None, help="Custom A2-EB hook 'pkg.mod:fn'")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures")
    args = parser.parse_args()

    cfg = load_config(args.config)
    td_table = load_time_depth_csv(cfg.paths.well_td_csv)
    vsp_q = load_vsp_q_csv(cfg.paths.vsp_q_csv)

    target_tvdss_range = (
        float(td_table.twt_to_depth(cfg.windows.target_window_s[0])),
        float(td_table.twt_to_depth(cfg.windows.target_window_s[1])),
    )
    well = load_volve_las(
        cfg.paths.well_las,
        survey_csv=cfg.paths.well_survey_csv or None,
        target_tvdss_range_m=target_tvdss_range,
    )
    gather = load_volve_segy_well_gather(
        cfg.paths.seismic_segy,
        target_inline=args.inline,
        target_xline=args.xline,
        target_xy_m=well.target_xy_m,
        half_width=cfg.conditioning.supergather_half_width,
    )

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
        print(f"  [{ 'PASS' if ok else 'FAIL' }] {k}")
    print("\nArtifacts written:")
    for k, v in res.output_files.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
