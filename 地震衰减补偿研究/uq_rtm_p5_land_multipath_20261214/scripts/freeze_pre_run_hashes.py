"""Generate frozen PRE_RUN_HASHES.txt before running Gate-0 confirmation experiments."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

P5_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = P5_ROOT.parent

FROZEN_REL_PATHS = [
    "PLAN_ZH.md",
    "config.json",
    "scripts/mp_core.py",
    "scripts/wp01_multipath_theory_and_synth.py",
    "scripts/build_dsa_bent_land.m",
    "scripts/wp03_utah_land_rays_and_cache.m",
    "scripts/wp03_usgs_ds32_vsp_and_surface.py",
    "scripts/render_and_audit_p5_gate0.py",
    "tests/test_p5_gate0.py",
    "tests/test_p5_land_rays.m",
]

READONLY_HISTORICAL_REFS = [
    "uq_rtm_p2_geophysics_20261207/scripts/uq_rtm_p2_core.m",
    "uq_rtm_p4_land_20261209/scripts/run_p4_land_line.m",
    "uq_rtm_p4_4_identifiability_20261212/config.json",
    "uq_rtm_p4_4_identifiability_20261212/scripts/experiment.py",
    "uq_rtm_p4_5_phase_calibration_20261212/config.json",
    "uq_rtm_p4_5_phase_calibration_20261212/scripts/model.py",
    "uq_rtm_p4_5_phase_calibration_20261212/scripts/experiment.py",
]


def _sha256(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest().lower()


def main():
    lines = [
        "# UQ-RTM P5 Gate-0 Pre-Run SHA-256 Freeze Manifest",
        f"# Frozen UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "# ZERO edits permitted to any listed file after this freeze; formal confirmation seeds untouched prior to freeze.",
        "",
        "# --- P5 Gate-0 Frozen Files ---",
    ]
    for rel in FROZEN_REL_PATHS:
        p = P5_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required Gate-0 file: {p}")
        lines.append(f"{_sha256(p)}  {rel}")

    lines.append("")
    lines.append("# --- Historical Read-Only Anchor Files (Zero-Modification Check) ---")
    for rel in READONLY_HISTORICAL_REFS:
        p = WORK_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing historical file: {p}")
        lines.append(f"{_sha256(p)}  {rel}")

    out_path = P5_ROOT / "PRE_RUN_HASHES.txt"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({len(FROZEN_REL_PATHS)} P5 files + {len(READONLY_HISTORICAL_REFS)} historical refs)")


if __name__ == "__main__":
    main()
