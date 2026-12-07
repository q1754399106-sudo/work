"""Reproducible runner for all 8 pre-registered P0-5 AVO redesign experiments."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

COMMANDS: list[tuple[str, list[str]]] = [
    (
        "smoke_p0_blind",
        [
            PY, "-B", "scripts/run_synthetic_smoke.py",
            "--output-dir", "outputs/smoke_p0_blind",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_blind",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
    (
        "volve_f11a_measured_vspq_reg_blind",
        [
            PY, "-B", "scripts/run_volve_experiment.py",
            "--config", "configs/volve_f11a_measured_vspq.yaml",
            "--output-dir", "outputs/volve_f11a_measured_vspq_reg_blind",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_blind",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
    (
        "volve_f11a_measured_vspq_reg_a2eb",
        [
            PY, "-B", "scripts/run_volve_experiment.py",
            "--config", "configs/volve_f11a_measured_vspq.yaml",
            "--output-dir", "outputs/volve_f11a_measured_vspq_reg_a2eb",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_a2eb",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
    (
        "volve_f11a_provisional_vspq_reg_a2eb",
        [
            PY, "-B", "scripts/run_volve_experiment.py",
            "--config", "configs/volve_f11a_provisional_vspq.yaml",
            "--output-dir", "outputs/volve_f11a_provisional_vspq_reg_a2eb",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_a2eb",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
    (
        "volve_f1a_blind_reg_blind",
        [
            PY, "-B", "scripts/run_volve_experiment.py",
            "--config", "configs/volve_f1a_blind.yaml",
            "--output-dir", "outputs/volve_f1a_blind_reg_blind",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_blind",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
    (
        "volve_f1a_blind_reg_a2eb",
        [
            PY, "-B", "scripts/run_volve_experiment.py",
            "--config", "configs/volve_f1a_blind.yaml",
            "--output-dir", "outputs/volve_f1a_blind_reg_a2eb",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_a2eb",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
    (
        "volve_f11a_ablation_local50_a2eb",
        [
            PY, "-B", "scripts/run_volve_experiment.py",
            "--config", "configs/volve_f11a_measured_vspq.yaml",
            "--output-dir", "outputs/volve_f11a_ablation_local50_a2eb",
            "--force-local-50cdp",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_a2eb",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
    (
        "volve_f11a_ablation_single25_a2eb",
        [
            PY, "-B", "scripts/run_volve_experiment.py",
            "--config", "configs/volve_f11a_measured_vspq.yaml",
            "--output-dir", "outputs/volve_f11a_ablation_single25_a2eb",
            "--disable-regional-pool",
            "--q-estimator-hook", "volve_avo.production_hooks:estimate_q_cw_bosr_regional_a2eb",
            "--compensator-hook", "volve_avo.production_hooks:compensate_satdamp_wiener_p0",
        ],
    ),
]


def main() -> None:
    t0_all = time.perf_counter()
    for name, cmd in COMMANDS:
        print(f"\n==================== [{name}] ====================", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        dt = time.perf_counter() - t0
        print(f"[DONE {name}] exit={proc.returncode} elapsed={dt:.1f}s", flush=True)
        if proc.returncode != 0:
            sys.exit(proc.returncode)
    print(f"\nALL 8 PRE-REGISTERED RUNS COMPLETED in {time.perf_counter() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
