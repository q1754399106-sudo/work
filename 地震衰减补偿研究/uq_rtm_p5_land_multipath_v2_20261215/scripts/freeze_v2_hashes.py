"""Generate frozen PRE_RUN_HASHES.txt for P5 Gate-0 v2 before running confirmation seeds."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = V2_ROOT.parent

FROZEN_V2_FILES = [
    "PLAN_ZH.md",
    "config.json",
    "scripts/mp_core_v2.py",
    "scripts/wp01_v2_theory_and_synth.py",
    "scripts/build_dsa_bent_land_v2.m",
    "scripts/wp03a_v2_utah_zero_lu.m",
    "scripts/wp03b_v2_usgs_ds32_real_land.py",
    "scripts/render_and_audit_p5_v2.py",
    "tests/test_p5_v2.py",
    "tests/test_p5_v2_land_rays.m",
]

READONLY_REFS = [
    "uq_rtm_p5_land_multipath_20261214/PRE_RUN_HASHES.txt",
    "uq_rtm_p5_land_multipath_20261214/scripts/mp_core.py",
    "uq_rtm_p5_land_multipath_20261214/scripts/build_dsa_bent_land.m",
    "uq_rtm_p2_geophysics_20261207/scripts/uq_rtm_p2_core.m",
    "uq_rtm_p4_land_20261209/scripts/run_p4_land_line.m",
    "uq_rtm_p4_5_phase_calibration_20261212/scripts/model.py",
]


def _sha256(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest().lower()


def main():
    lines = [
        "# UQ-RTM P5 Gate-0 v2 Pre-Run SHA-256 Freeze Manifest",
        f"# Frozen UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "# ZERO edits permitted after freeze; v2 confirm/stress seeds untouched prior to freeze.",
        "",
        "# --- P5 Gate-0 v2 Frozen Files ---",
    ]
    for rel in FROZEN_V2_FILES:
        p = V2_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing v2 file: {p}")
        lines.append(f"{_sha256(p)}  {rel}")
    lines.append("")
    lines.append("# --- Read-Only Anchor Files (P5 v1 + Historical P2/P4/P4.5) ---")
    for rel in READONLY_REFS:
        p = WORK_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing ref file: {p}")
        lines.append(f"{_sha256(p)}  {rel}")
    out_p = V2_ROOT / "PRE_RUN_HASHES.txt"
    with out_p.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_p} ({len(FROZEN_V2_FILES)} v2 files + {len(READONLY_REFS)} readonly refs)")


if __name__ == "__main__":
    main()
