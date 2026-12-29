"""Pre-Run Artifact Generator & SHA-256 Hash Freeze Script for M5.3 Pilot."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy
import torch

from m53_config import BASELINE_DIR, M53_ROOT, load_m53_config
from m53_models import export_m53_param_tables

FILES_TO_FREEZE: List[str] = [
    "PLAN_ZH.md",
    "config.json",
    "paths_local.example.json",
    "baseline_1ed17fad/BASELINE_SNAPSHOT_HASHES.json",
    "scripts/m53_config.py",
    "scripts/m53_models.py",
    "scripts/m53_datasets.py",
    "scripts/m53_train.py",
    "scripts/run_m53_pilot.py",
    "scripts/m53_freeze.py",
    "scripts/audit_m53_integrity.py",
    "tests/test_m53_pretrain.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def verify_and_hash_baseline_snapshot(cfg: Dict[str, Any]) -> Dict[str, Any]:
    orig_pre = json.loads((BASELINE_DIR / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    files_info: Dict[str, Dict[str, Any]] = {}
    for p in sorted(BASELINE_DIR.rglob("*")):
        if not p.is_file() or p.name == "BASELINE_SNAPSHOT_HASHES.json":
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = p.relative_to(BASELINE_DIR).as_posix()
        files_info[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    drift = [
        rel for rel, exp in orig_pre["files"].items()
        if (rel not in files_info or files_info[rel]["sha256"] != exp["sha256"])
    ]
    payload = {
        "baseline_commit_sha": cfg["baseline_reference"]["commit_sha"],
        "snapshot_verified_at": datetime.now().isoformat(timespec="seconds"),
        "n_files": len(files_info),
        "orig_pre_run_hashes_zero_drift": (len(drift) == 0),
        "drift_details": drift,
        "files": files_info,
    }
    (BASELINE_DIR / "BASELINE_SNAPSHOT_HASHES.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if drift:
        raise RuntimeError(f"Baseline snapshot drift: {drift}")
    return payload


def record_env(cfg: Dict[str, Any]) -> Dict[str, Any]:
    gpu: Dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu.update({
            "device_name": torch.cuda.get_device_name(0),
            "total_vram_mb": round(props.total_memory / (1024 ** 2), 1),
            "cuda_version": torch.version.cuda,
        })
    payload = {
        "experiment_id": cfg["experiment_id"],
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "gpu": gpu,
    }
    p = M53_ROOT / "results" / "env_and_hardware.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    cfg = load_m53_config()
    snap = verify_and_hash_baseline_snapshot(cfg)
    env = record_env(cfg)
    pt = export_m53_param_tables(
        M53_ROOT / "results" / "layer_param_table.json",
        M53_ROOT / "results" / "layer_param_table.csv",
        in_ch=int(cfg["training"]["in_ch"]),
        dt=float(cfg["grid"]["dt"]),
    )
    hashes = {rel: {"sha256": sha256_file(M53_ROOT / rel), "bytes": (M53_ROOT / rel).stat().st_size} for rel in FILES_TO_FREEZE}
    frozen = {
        "experiment_id": cfg["experiment_id"],
        "plan_version": cfg["plan_version"],
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "n_files": len(hashes),
        "files": hashes,
    }
    (M53_ROOT / "PRE_RUN_HASHES.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
    a = pt["phystime_accounting"]
    print(f"[M5.3 FREEZE] Baseline={snap['n_files']} zero_drift={snap['orig_pre_run_hashes_zero_drift']} | GPU={env['gpu'].get('device_name')}")
    print(f"[M5.3 FREEZE] Params: M2={a['m2_total']}, PhysTimeAdded={a['phystime_added_total']} (abs={a['abs_pos_proj_params']}, rel={a['rel_bias_mlp_params']}), QOnly={a['qonly_phystime_total']}, ZeroGate={a['zerogate_phystime_total']}")
    print(f"[M5.3 FREEZE] Locked {frozen['n_files']} files into PRE_RUN_HASHES.json")


if __name__ == "__main__":
    main()
