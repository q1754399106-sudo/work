"""Freeze SHA-256 hashes of all Round 5 Main + Supplement plans, manifests, configs, scripts, and tests."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]

FROZEN_TARGETS = [
    "PLAN_ZH.md",
    "SUPPLEMENT_PLAN_ZH.md",
    "config.json",
    "runs.csv",
    "supplement_runs.csv",
    "scripts/physics_ops.py",
    "scripts/baselines.py",
    "scripts/metrics.py",
    "scripts/datasets.py",
    "scripts/models.py",
    "scripts/trainers.py",
    "scripts/run_suite_f_lateral.py",
    "scripts/run_suite_g_factorial.py",
    "tests/test_adaptive_lat_integrity.py",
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
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "n_files": len(entries),
        "files": entries,
    }
    out_path = ROOT / "PRE_RUN_HASHES.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(entries)} files -> {out_path}")


if __name__ == "__main__":
    main()
