"""Pre-Run Artifact Generator & SHA-256 Hash Freeze Script for M5.2."""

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

from m52_config import BASELINE_DIR, M52_ROOT, load_m52_config
from m52_models import export_all_layer_param_tables

FILES_TO_FREEZE: List[str] = [
    "PLAN_ZH.md",
    "config.json",
    "paths_local.example.json",
    "baseline_1ed17fad/BASELINE_SNAPSHOT_HASHES.json",
    "scripts/m52_config.py",
    "scripts/m52_models.py",
    "scripts/m52_datasets.py",
    "scripts/m52_train.py",
    "scripts/m52_stats.py",
    "scripts/run_m52_pipeline.py",
    "scripts/m52_freeze.py",
    "scripts/audit_m52_integrity.py",
    "tests/test_m52_pretrain.py",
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

    drift: List[str] = []
    for rel, expected in orig_pre["files"].items():
        if rel not in files_info:
            drift.append(f"Missing original frozen file in snapshot: {rel}")
        elif files_info[rel]["sha256"] != expected["sha256"]:
            drift.append(f"SHA-256 mismatch for {rel}")

    payload = {
        "baseline_commit_sha": cfg["baseline_reference"]["commit_sha"],
        "baseline_experiment_id": cfg["baseline_reference"]["baseline_experiment_id"],
        "snapshot_verified_at": datetime.now().isoformat(timespec="seconds"),
        "n_files": len(files_info),
        "orig_pre_run_hashes_checked": len(orig_pre["files"]),
        "orig_pre_run_hashes_zero_drift": (len(drift) == 0),
        "drift_details": drift,
        "files": files_info,
    }
    out = BASELINE_DIR / "BASELINE_SNAPSHOT_HASHES.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if drift:
        raise RuntimeError(f"Baseline snapshot integrity check failed: {drift}")
    return payload


def record_env_and_hardware(cfg: Dict[str, Any]) -> Dict[str, Any]:
    gpu_info: Dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update({
            "device_count": int(torch.cuda.device_count()),
            "device_name": torch.cuda.get_device_name(0),
            "total_vram_mb": round(props.total_memory / (1024 ** 2), 1),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        })
    driver_ver = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        driver_ver = out.splitlines()[0] if out else None
    except Exception:
        pass
    gpu_info["nvidia_driver"] = driver_ver

    payload = {
        "experiment_id": cfg["experiment_id"],
        "plan_version": cfg["plan_version"],
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "baseline_commit_sha": cfg["baseline_reference"]["commit_sha"],
        "upstream_m51_commit_sha": cfg["baseline_reference"]["upstream_m51_commit_sha"],
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "gpu": gpu_info,
    }
    out_p = M52_ROOT / "results" / "env_and_hardware.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def freeze_m52_hashes(cfg: Dict[str, Any]) -> Dict[str, Any]:
    hashes: Dict[str, Dict[str, Any]] = {}
    for rel in FILES_TO_FREEZE:
        p = M52_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required file for pre-run freeze: {rel}")
        hashes[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    payload = {
        "experiment_id": cfg["experiment_id"],
        "plan_version": cfg["plan_version"],
        "baseline_commit_sha": cfg["baseline_reference"]["commit_sha"],
        "upstream_m51_commit_sha": cfg["baseline_reference"]["upstream_m51_commit_sha"],
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "n_files": len(hashes),
        "files": hashes,
    }
    out = M52_ROOT / "PRE_RUN_HASHES.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    cfg = load_m52_config()
    snap = verify_and_hash_baseline_snapshot(cfg)
    env = record_env_and_hardware(cfg)
    ptable = export_all_layer_param_tables(
        out_json=M52_ROOT / "results" / "layer_param_table.json",
        out_csv=M52_ROOT / "results" / "layer_param_table.csv",
        in_ch=int(cfg["training"]["in_ch"]),
        dt=float(cfg["grid"]["dt"]),
    )
    frozen = freeze_m52_hashes(cfg)
    acct = ptable["bypass_accounting"]
    print(f"[M5.2 FREEZE] Baseline snapshot: {snap['n_files']} files, orig_zero_drift={snap['orig_pre_run_hashes_zero_drift']}")
    print(f"[M5.2 FREEZE] Environment: Python {env['python_version'].split()[0]}, torch {env['packages']['torch']}, GPU={env['gpu'].get('device_name')}")
    print(
        f"[M5.2 FREEZE] Params: M2={acct['m2_total']}, c3=48 backbone={acct['m52_conv_backbone_c3_48']}, "
        f"bypass={acct['bypass_total']}, QOnly/Shared={acct['m52_qonly_and_shared_total']} (delta={acct['delta_qonly_minus_m2']}), "
        f"ZeroGate={acct['m52_zerogate_total']} (delta={acct['delta_zerogate_minus_m2']})"
    )
    print(f"[M5.2 FREEZE] Locked {frozen['n_files']} files into PRE_RUN_HASHES.json")


if __name__ == "__main__":
    main()
