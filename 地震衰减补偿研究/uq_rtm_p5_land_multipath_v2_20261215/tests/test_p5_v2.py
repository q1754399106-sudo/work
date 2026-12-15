"""Unit Tests for P5 Gate-0 v2 (P5_G0_0 verification).

Covers:
  T1-T5: All v1 symmetric multi-path, Theorem 5.1, statics, parity, and edge-case tests
  T7: Hardened `anchor_max_sigma = 0.0040` precision ceiling boundary checks
  T8: Hardened zero-AGC surface RMS slope co-gate (`<= -0.5 dB/s`) boundary checks
  T9: 100% read-only hash integrity of BOTH P5 v1 (17 files) AND historical P0-P4.5 (77 files)
"""
from __future__ import annotations

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

V2_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = V2_ROOT.parent
V1_ROOT = WORK_ROOT / "uq_rtm_p5_land_multipath_20261214"
sys.path.insert(0, str(V2_ROOT / "scripts"))

import mp_core_v2 as MP2

# Load v1 unit test suite READ-ONLY
_v1_t_spec = importlib.util.spec_from_file_location("p5_v1_tests_ro", V1_ROOT / "tests/test_p5_gate0.py")
v1_tests = importlib.util.module_from_spec(_v1_t_spec)
_v1_t_spec.loader.exec_module(v1_tests)


def _sha256(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest().lower()


def test_t7_anchor_precision_ceiling():
    # 5 trials with shared primaries (+0.005) and unbiased anchor at various sigmas
    sigmas = np.array([0.0007, 0.0035, 0.0040, 0.0041, 0.0374])
    n = len(sigmas)
    vals = np.tile([0.005, 0.005, 0.005, 0.000], (n, 1))
    errs = np.tile([0.001, 0.001, 0.001, 0.000], (n, 1))
    errs[:, 3] = sigmas
    grps = np.ones((n, 3), dtype=int)
    _, _, ok, rej, _, fl = MP2.lineage_policy_land_v2(
        vals, errs, grps, np.ones(n, dtype=bool), np.ones(n, dtype=bool)
    )
    # First 3 (<=0.0040) are effective policing anchors; last 2 (>0.0040) MUST be flagged & rejected!
    assert np.array_equal(fl["anchor_effective"], [True, True, True, False, False]), f"Bad eff: {fl['anchor_effective']}"
    assert np.array_equal(fl["anchor_too_imprecise"], [False, False, False, True, True]), f"Bad imprec: {fl['anchor_too_imprecise']}"
    assert np.array_equal(rej, [False, False, False, True, True]), f"Bad rej: {rej}"
    return {"effective_flags": fl["anchor_effective"].tolist(), "rejected_flags": rej.tolist()}


def test_t8_zero_agc_cogate():
    slopes = np.array([-6.96, -4.21, -0.50, -0.49, 0.00, +2.54, np.nan])
    n = len(slopes)
    vals = np.tile([0.010, np.nan, np.nan, 0.008], (n, 1))
    errs = np.tile([0.001, np.nan, np.nan, 0.002], (n, 1))
    grps = np.tile([1, 0, 0], (n, 1))
    _, _, ok, rej, _, fl = MP2.lineage_policy_land_v2(
        vals, errs, grps, np.ones(n, dtype=bool), np.ones(n, dtype=bool), surface_rms_slope_db_s=slopes
    )
    exp_blocked = [False, False, False, True, True, True, True]
    assert np.array_equal(fl["agc_blocked"], exp_blocked), f"Bad agc_blocked: {fl['agc_blocked']}"
    assert np.array_equal(rej, exp_blocked), f"Bad rej: {rej}"
    return {"agc_blocked": fl["agc_blocked"].tolist()}


def test_t9_v1_and_historical_readonly():
    # 1. Verify all 77 historical P0..P4.5 files
    hist = v1_tests.test_t6_historical_readonly_integrity()
    # 2. Verify all 17 files in P5 Gate-0 v1 PRE_RUN_HASHES.txt
    v1_mf = V1_ROOT / "PRE_RUN_HASHES.txt"
    v1_checked = 0
    v1_mis = []
    for raw_ln in v1_mf.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            p = V1_ROOT / parts[1].strip()
            if not p.exists():
                p = WORK_ROOT / parts[1].strip()
            v1_checked += 1
            if (not p.exists()) or (_sha256(p) != parts[0].lower()):
                v1_mis.append(parts[1].strip())
    assert v1_checked == 17 and len(v1_mis) == 0, f"v1 readonly violated: checked={v1_checked}, mis={v1_mis}"
    return {
        "historical_p0_p45_verified": hist["historical_files_verified"],
        "p5_v1_frozen_verified": v1_checked,
        "mismatches": [],
    }


def main():
    results = {}
    for name, fn in (
        ("T1_permutation_invariance", v1_tests.test_t1_permutation_invariance),
        ("T2_theorem_5_1_exact", v1_tests.test_t2_theorem_5_1_exact),
        ("T3_surface_statics_invariance", v1_tests.test_t3_surface_statics_invariance),
        ("T4_p45_parity_and_collocated", v1_tests.test_t4_p45_parity_and_collocated_anchor),
        ("T5_edge_cases", v1_tests.test_t5_edge_cases),
        ("T7_anchor_precision_ceiling", test_t7_anchor_precision_ceiling),
        ("T8_zero_agc_cogate", test_t8_zero_agc_cogate),
        ("T9_v1_and_historical_readonly", test_t9_v1_and_historical_readonly),
    ):
        res = fn()
        results[name] = {"status": "PASS", "detail": res}
        print(f"[PASS] {name}: {res}", flush=True)

    out_p = V2_ROOT / "results/unit_tests_v2_python.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"all_pass": True, "tests": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL 8 PYTHON v2 UNIT TESTS PASSED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
