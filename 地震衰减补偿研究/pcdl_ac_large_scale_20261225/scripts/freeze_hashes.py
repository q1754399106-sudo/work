"""Freeze SHA-256 hashes of preregistered plan, scripts, and tests before running any experiment."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FROZEN_TARGETS = [
    "PLAN_ZH.md",
    "scripts/physics_ops.py",
    "scripts/baselines.py",
    "scripts/metrics.py",
    "scripts/datasets.py",
    "scripts/models.py",
    "scripts/trainers.py",
    "scripts/run_suite_b_volve10.py",
    "scripts/run_suite_d_generalization.py",
    "scripts/run_suite_e_ablations.py",
    "scripts/run_suite_c_stress_zic.py",
    "scripts/run_suite_a_phase_3seed.py",
    "tests/test_large_scale_integrity.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries = {}
    missing = []
    for rel in FROZEN_TARGETS:
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            continue
        entries[rel] = {
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
    if missing:
        raise FileNotFoundError(f"Cannot freeze hashes; missing files: {missing}")

    payload = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "n_files": len(entries),
        "files": entries,
    }
    out_path = ROOT / "PRE_RUN_HASHES.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(entries)} files -> {out_path}")


if __name__ == "__main__":
    main()
