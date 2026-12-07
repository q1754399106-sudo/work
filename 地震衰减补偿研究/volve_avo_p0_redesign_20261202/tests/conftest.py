"""Ensure pytest always imports volve_avo from this P0 redesign directory, never from legacy directories."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import volve_avo

assert _SRC.resolve() in Path(volve_avo.__file__).resolve().parents, (
    f"pytest imported wrong volve_avo: {volve_avo.__file__}"
)
