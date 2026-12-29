"""Freeze SHA-256 hashes of all pre-registered protocol, config, test, and script files into PRE_RUN_HASHES.json."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]

FROZEN_FILES = [
    "config.json",
    "PLAN_ZH.md",
    "FROZEN_PROTOCOL_ZH.md",
    "scripts/physics_ops.py",
    "scripts/baselines.py",
    "scripts/datasets.py",
    "scripts/metrics.py",
    "scripts/models.py",
    "scripts/trainers.py",
    "scripts/run_stage1_mechanism_gate.py",
    "scripts/audit_m3_integrity.py",
    "tests/test_m3_integrity.py",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hashes(hash_path: Path | None = None) -> tuple[bool, list[str]]:
    hp = hash_path or (ROOT / "PRE_RUN_HASHES.json")
    if not hp.exists():
        return False, [f"Missing {hp}"]
    data = json.loads(hp.read_text(encoding="utf-8"))
    errs: list[str] = []
    for rel, expected in data.get("files", {}).items():
        fp = ROOT / rel
        if not fp.exists():
            errs.append(f"MISSING_FILE: {rel}")
        else:
            actual = sha256_file(fp)
            if actual != expected:
                errs.append(f"HASH_DRIFT: {rel} expected={expected[:12]} actual={actual[:12]}")
    return len(errs) == 0, errs


def main() -> None:
    if "--verify" in sys.argv:
        ok, errs = verify_hashes()
        if ok:
            print("PRE_RUN_HASHES VERIFY: PASS (0 drift)")
            sys.exit(0)
        for e in errs:
            print("ERROR:", e)
        sys.exit(1)

    files_map = {}
    for rel in FROZEN_FILES:
        fp = ROOT / rel
        assert fp.exists(), f"Cannot freeze missing file: {fp}"
        files_map[rel] = sha256_file(fp)

    payload = {
        "experiment_id": "pcdl_ac_m3_validation_20261226",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_m3_star": {
            "name": "M3_star",
            "label": "T4_X0_C10_afterHQS",
            "x_key": "X0_None_1D",
            "lam_lat_mode": "zero",
            "alpha_lat": 0.0,
            "c_mode": "fixed",
            "stage_eta_max": 0.10,
            "stage_rms_ratio_cap": 0.10,
            "stage_placement": "after_hqs",
            "c_flat_slope": False,
        },
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "files": files_map,
    }
    out = ROOT / "PRE_RUN_HASHES.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Froze {len(files_map)} files -> {out}")


if __name__ == "__main__":
    main()
