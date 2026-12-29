"""Portable configuration loader & baseline snapshot import bridge for M5.3 Pilot."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

M53_ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = M53_ROOT / "baseline_1ed17fad"
BASELINE_SCRIPTS_DIR = BASELINE_DIR / "scripts"
DEFAULT_CONFIG_PATH = M53_ROOT / "config.json"


def ensure_baseline_on_syspath() -> Path:
    if not BASELINE_SCRIPTS_DIR.exists():
        raise FileNotFoundError(f"Missing frozen baseline scripts snapshot at {BASELINE_SCRIPTS_DIR}")
    s_str = str(BASELINE_SCRIPTS_DIR)
    if s_str not in sys.path:
        sys.path.append(s_str)
    return BASELINE_SCRIPTS_DIR


def load_m53_config(
    config_path: Optional[Path] = None,
    paths_config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg_p = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    cfg: Dict[str, Any] = json.loads(cfg_p.read_text(encoding="utf-8"))

    env_paths = os.environ.get("M53_PATHS_CONFIG", "").strip()
    if paths_config_path is not None:
        lp = Path(paths_config_path)
    elif env_paths:
        lp = Path(env_paths)
    else:
        lp = M53_ROOT / str(cfg.get("paths_config_file", "paths_local.json"))

    if not lp.exists():
        raise FileNotFoundError(f"Local path mapping file not found: {lp}")

    local_paths: Dict[str, Any] = json.loads(lp.read_text(encoding="utf-8"))
    cfg["local_paths"] = local_paths

    def _res(k: str) -> str:
        raw = str(local_paths.get(k, "")).strip()
        if not raw:
            return ""
        p = Path(raw)
        if not p.is_absolute():
            p = (M53_ROOT / p).resolve()
        return str(p)

    for k in ("cache_dir", "shared_data_dir", "m51_root_dir", "m51_cache_dir", "m52_root_dir", "m52_cache_dir"):
        cfg[f"resolved_{k}"] = _res(k)
    return cfg
