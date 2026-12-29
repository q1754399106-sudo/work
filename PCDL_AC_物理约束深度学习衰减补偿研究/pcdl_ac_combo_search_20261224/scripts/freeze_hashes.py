"""Compute and freeze SHA-256 hashes for all preregistered combo-search scripts & plan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_FILES = [
    "PLAN_ZH.md",
    "scripts/physics_ops.py",
    "scripts/baselines.py",
    "scripts/datasets.py",
    "scripts/metrics.py",
    "scripts/models.py",
    "scripts/trainers.py",
    "scripts/run_stage1_screen.py",
    "scripts/run_stage2_confirm.py",
    "tests/test_combo_integrity.py",
]


def main() -> None:
    hashes = {}
    for rel in FROZEN_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing file to freeze: {p}")
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    out = ROOT / "PRE_RUN_HASHES.json"
    out.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Froze {len(hashes)} files into {out}")


if __name__ == "__main__":
    main()
