#!/usr/bin/env python3
"""Pre-Registered Python Integrity & Static Tests for RTM P1 (uq_rtm_p1_geophysics_20261202)."""
import ast
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_python_syntax():
    for sub in ["scripts", "tests"]:
        d = os.path.join(ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                src = open(os.path.join(d, fn), encoding="utf-8").read()
                ast.parse(src, filename=fn)
    print("[PASS] test_python_syntax")


def test_zero_circshift_in_matlab():
    for fn in sorted(os.listdir(os.path.join(ROOT, "scripts"))):
        if fn.endswith(".m"):
            txt = open(os.path.join(ROOT, "scripts", fn), encoding="utf-8", errors="replace").read()
            assert not re.search(r"\bcircshift\b", txt), f"circshift found in {fn}"
    print("[PASS] test_zero_circshift_in_matlab")


def test_zero_s70_in_we_qrtm():
    txt = open(os.path.join(ROOT, "scripts", "run_synth_p1_gsls_multiseed.m"), encoding="utf-8").read()
    p4 = txt[txt.index("PHASE 4"):txt.index("PHASE 5")]
    assert "s70" not in p4 and "s_ray_floor" not in p4, "Dormant s70 leaked into Phase 4 WE-QRTM block!"
    print("[PASS] test_zero_s70_in_we_qrtm")


def test_volve45_z2200_fixed():
    txt = open(os.path.join(ROOT, "scripts", "run_volve45_248_p1_zerolu.m"), encoding="utf-8").read()
    assert "deep_shift_mask = (z_in_vec >= 2200.0)" in txt, "Volve 4-45 Hz deep_shift_mask not locked to >= 2200.0!"
    print("[PASS] test_volve45_z2200_fixed")


def main():
    test_python_syntax()
    test_zero_circshift_in_matlab()
    test_zero_s70_in_we_qrtm()
    test_volve45_z2200_fixed()
    print("=== P1 Python Static Integrity Tests: 4/4 PASS ===")


if __name__ == "__main__":
    main()
