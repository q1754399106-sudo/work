"""Freeze SHA-256 hashes of PLAN_ZH.md, config.json, and all core scripts/tests BEFORE running training."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES_TO_FREEZE = [
    "PLAN_ZH.md",
    "config.json",
    "scripts/physics_jointq.py",
    "scripts/models_jointq.py",
    "scripts/datasets_multisurvey.py",
    "scripts/baselines_jointq.py",
    "scripts/metrics_jointq.py",
    "scripts/train_jointq.py",
    "scripts/run_all_experiments.py",
    "tests/test_jointq_integrity.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    hashes = {}
    for rel in FILES_TO_FREEZE:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required file for freeze: {rel}")
        hashes[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    payload = {
        "experiment_id": "pcdl_ac_tf_jointq_20261226",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "n_files": len(hashes),
        "files": hashes,
    }
    out = ROOT / "PRE_RUN_HASHES.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FREEZE] Locked {len(hashes)} files into {out}")


if __name__ == "__main__":
    main()
