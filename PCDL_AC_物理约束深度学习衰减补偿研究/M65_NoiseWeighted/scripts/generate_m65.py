"""Generate 144 brand-new confirmation parents for M6.5 (seed 65291201) with strict 0 overlap against 3,288 prior hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from common_m65 import M64_ROOT, M65_ROOT, ensure_m64_on_syspath, verify_m64_frozen

ensure_m64_on_syspath()
import datasets_multisurvey as ds  # type: ignore  # noqa: E402


def refl_hash(x: np.ndarray) -> str:
    return hashlib.sha256(str(x.shape).encode() + str(x.dtype).encode() + x.tobytes()).hexdigest()


def main() -> None:
    verify_m64_frozen()

    m64_hist = set(json.loads((M64_ROOT / "data/history.json").read_text(encoding="utf-8")))
    m64_meta = json.loads((M64_ROOT / "data/test_meta.json").read_text(encoding="utf-8"))
    m64_test = {r["refl_sha256"] for r in m64_meta}

    assert len(m64_hist) == 3144, f"Expected 3144 M64 history hashes, got {len(m64_hist)}"
    assert len(m64_test) == 144, f"Expected 144 M64 test hashes, got {len(m64_test)}"
    assert len(m64_hist & m64_test) == 0, "Overlap between M64 history and M64 test!"

    old = m64_hist | m64_test
    assert len(old) == 3288, f"Expected 3288 combined prior hashes, got {len(old)}"

    data_dir = M65_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "history.json").write_text(json.dumps(sorted(old)), encoding="utf-8")
    print("prior hashes", len(old))

    rng = np.random.default_rng(65291201)
    rows = []
    seen = set()
    for start in [0, 64, 96]:
        for regime in range(4):
            for j, fam in enumerate(ds.SURVEY_FAMILIES * 2):
                q = "GasChimneyAnomaly" if regime == 2 else str(
                    rng.choice(ds.Q_ARCHETYPES, p=[0.22, 0.28, 0.18, 0.17, 0.15])
                )
                noise = "white" if not regime else ("colored_coherent" if j % 3 == 0 else "colored_corr")
                snr = rng.uniform(*[(5, 15), (5, 15), (5, 14), (0, 5)][regime])
                ref = ds.generate_geological_reflectivity(fam, 416, 128, rng).astype(np.float64)
                key = refl_hash(ref)
                assert key not in old, f"Hash collision with 3288 prior hashes at parent {len(rows)}"
                assert key not in seen, f"Duplicate hash within M65 at parent {len(rows)}"
                seen.add(key)
                r = ds.synthesize_section(fam, q, noise, snr, 416, 128, 0.004, 125.0, rng, custom_refl=ref)
                r["meta"].update(start=start, regime=regime, parent=len(rows), refl_sha256=key)
                rows.append(r)
        print("offset", start, len(rows))

    assert len(rows) == 144 and len(seen) == 144 and len(seen & old) == 0
    ds._pack_samples(rows, data_dir, "test")

    # Verify written metadata
    meta_check = json.loads((data_dir / "test_meta.json").read_text(encoding="utf-8"))
    new_hashes = {r["refl_sha256"] for r in meta_check}
    assert len(meta_check) == 144 and len(new_hashes) == 144 and len(new_hashes & old) == 0
    print("M65 confirmation dataset generated and verified: 144 parents, 0 overlap with 3288 prior hashes.")


if __name__ == "__main__":
    main()
