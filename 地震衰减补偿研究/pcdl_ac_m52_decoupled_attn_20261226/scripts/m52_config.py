"""Portable configuration loader & baseline snapshot import bridge for M5.2."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

M52_ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = M52_ROOT / "baseline_1ed17fad"
BASELINE_SCRIPTS_DIR = BASELINE_DIR / "scripts"
DEFAULT_CONFIG_PATH = M52_ROOT / "config.json"


def ensure_baseline_on_syspath() -> Path:
    """Expose frozen commit 1ed17fad baseline scripts on sys.path (read-only)."""
    if not BASELINE_SCRIPTS_DIR.exists():
        raise FileNotFoundError(
            f"Missing frozen baseline scripts snapshot at {BASELINE_SCRIPTS_DIR}"
        )
    s_str = str(BASELINE_SCRIPTS_DIR)
    if s_str not in sys.path:
        sys.path.append(s_str)
    return BASELINE_SCRIPTS_DIR


def load_m52_config(
    config_path: Optional[Path] = None,
    paths_config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load portable config.json merged with separate local machine path mapping."""
    cfg_p = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    cfg: Dict[str, Any] = json.loads(cfg_p.read_text(encoding="utf-8"))

    env_paths = os.environ.get("M52_PATHS_CONFIG", "").strip()
    if paths_config_path is not None:
        lp = Path(paths_config_path)
    elif env_paths:
        lp = Path(env_paths)
    else:
        lp = M52_ROOT / str(cfg.get("paths_config_file", "paths_local.json"))

    if not lp.exists():
        fallback = M52_ROOT / "paths_local.example.json"
        raise FileNotFoundError(
            f"Local path mapping file not found: {lp}. "
            f"Copy {fallback.name} to {lp.name} and configure local directories."
        )

    local_paths: Dict[str, Any] = json.loads(lp.read_text(encoding="utf-8"))
    cfg["local_paths"] = local_paths

    def _resolve(key: str) -> str:
        raw = str(local_paths.get(key, "")).strip()
        if not raw:
            return ""
        p = Path(raw)
        if not p.is_absolute():
            p = (M52_ROOT / p).resolve()
        return str(p)

    cfg["resolved_cache_dir"] = _resolve("cache_dir")
    cfg["resolved_shared_data_dir"] = _resolve("shared_data_dir")
    cfg["resolved_m51_root_dir"] = _resolve("m51_root_dir")
    cfg["resolved_m51_cache_dir"] = _resolve("m51_cache_dir")
    return cfg
