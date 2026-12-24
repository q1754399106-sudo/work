"""Freeze SHA-256 hashes of v2 PLAN_ZH.md and all formal scripts/tests prior to formal runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGET_FILES = [
    "PLAN_ZH.md",
    "scripts/physics_ops.py",
    "scripts/baselines.py",
    "scripts/datasets.py",
    "scripts/models.py",
    "scripts/metrics.py",
    "scripts/trainers.py",
    "scripts/run_e1_v2.py",
    "scripts/run_e2_v2.py",
    "scripts/run_e3_v2.py",
    "scripts/run_e4_v2.py",
    "tests/test_v2_integrity.py",
]


def freeze() -> dict:
    hashes = {}
    for rel in TARGET_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing target file to freeze: {p}")
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    out = ROOT / "PRE_RUN_HASHES.json"
    out.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Frozen {len(hashes)} v2 files -> {out}")
    return hashes


if __name__ == "__main__":
    freeze()
