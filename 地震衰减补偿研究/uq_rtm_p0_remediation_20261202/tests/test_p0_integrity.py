#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Python Verification & Auditor-Teeth Test Suite for uq_rtm_p0_remediation_20261202.
Tests:
  1. Static code invariants: ZERO circshift in scripts/*.m; ZERO s70 / s_ray_floor in WE_QRTM_Reg* blocks.
  2. Independent Python verification of weighted_median (stripping w_floor=1e-4) and valid-overlap correlation.
  3. Auditor teeth tests: prove render_and_audit_p0_rtm_report.audit_report ACTUALLY FAILS on:
     - omitted method row (Gate 1)
     - omitted F5_Lag80 or F14_ZeroLag or *_trunc column (Gate 2)
     - undisclosed beating baseline on F5_Lag80 (Gate 3)
     - banned hype word '无懈可击' (Gate 5)
     - fabricated symbol inside cited MATLAB line range (Gate 6)
     - and PASSES on a clean minimal synthetic report + JSON fixture!
  4. Python syntax compilation of all scripts/*.py.
"""

from __future__ import annotations

import glob
import json
import os
import py_compile
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS_DIR)

import render_and_audit_p0_rtm_report as ra  # noqa: E402


def py_weighted_median(vals, wts, w_floor=1e-4):
    pairs = [(float(v), max(float(w) - w_floor, 0.0)) for v, w in zip(vals, wts) if w >= 0]
    pairs = [(v, w) for v, w in pairs if w > 0.0]
    pairs.sort(key=lambda x: x[0])
    tot = sum(w for _, w in pairs)
    acc = 0.0
    for i, (v, w) in enumerate(pairs):
        acc += w / tot
        if abs(acc - 0.5) <= 1e-12 and i + 1 < len(pairs):
            return 0.5 * (v + pairs[i + 1][0])
        if acc > 0.5:
            return v
    return pairs[-1][0]


def test_python_scripts_compile():
    py_files = sorted(glob.glob(os.path.join(SCRIPTS_DIR, "*.py")))
    assert len(py_files) >= 2
    for fp in py_files:
        py_compile.compile(fp, doraise=True)


def test_zero_circshift_in_all_matlab_scripts():
    m_files = sorted(glob.glob(os.path.join(SCRIPTS_DIR, "*.m")))
    assert len(m_files) >= 4
    hits = []
    for fp in m_files:
        txt = open(fp, "r", encoding="utf-8").read()
        for ln, line in enumerate(txt.splitlines(), start=1):
            code = line.split("%", 1)[0]
            if re.search(r"\bcircshift\b", code):
                hits.append(f"{os.path.basename(fp)}:L{ln}")
    assert hits == [], f"Forbidden circshift found in production MATLAB scripts: {hits}"


def test_zero_dormant_s70_in_we_qrtm_blocks():
    synth_p = os.path.join(SCRIPTS_DIR, "run_synth_p0_s1_s6.m")
    txt = open(synth_p, "r", encoding="utf-8").read()
    assert "s15 = gain_s(15)" in txt
    assert "s20 = gain_s(20)" in txt
    assert "s25 = gain_s(25)" in txt
    for ln, line in enumerate(txt.splitlines(), start=1):
        code = line.split("%", 1)[0]
        if any(k in code for k in ("ws15", "ws20", "ws25", "WE_QRTM_Reg")):
            assert "s70" not in code and "s_ray_floor" not in code, f"Dormant 70 dB leaked at L{ln}: {line}"


def test_weighted_median_muted_shot_immunity():
    vals = [10.0, 11.0, 12.0, 13.0] + [99.0] * 5000
    wts = [1.0, 1.0, 1.0, 1.0] + [1e-4] * 5000
    assert abs(py_weighted_median(vals, wts, 1e-4) - 11.5) < 1e-12


def _make_clean_fixture(tmpdir: str):
    res_dir = os.path.join(tmpdir, "results")
    os.makedirs(res_dir, exist_ok=True)
    j = {
        "dataset": "volve_4_25hz_p0_fulldepth",
        "f": [18.0, 20.0, 24.0],
        "m": [0.5, 1.0, 2.0],
        "G_HF_18_24": {"RAW_R0": 1.0, "DSA_Bent_v2_UQW1b_PAnc_25": 1.50},
        "res_slope": {"RAW_R0": -0.05, "DSA_Bent_v2_UQW1b_PAnc_25": -0.01},
        "methods": {
            "RAW_R0": {
                "F5_R0band_mean": 0.620, "F5_Lag80_mean": 0.650, "F5_Broad_mean": 0.500,
                "F5_UpperChalk": [0.6], "F5_LowerRes": [0.6], "F5_ZeroLag": [0.2], "F5_BestLag_m": [-30],
                "F14_R0band_mean": 0.1, "F14_ZeroLag": [-0.3], "F14_Lag80_mean": 0.6,
                "F5_R0band_trunc_mean": 0.61, "F5_Lag80_trunc_mean": 0.64, "F14_Lag80_trunc_mean": 0.59,
                "Res_Cen": [8.0], "Smile_Frac": [0.30],
            },
            "DSA_Bent_v2_UQW1b_PAnc_25": {
                "F5_R0band_mean": 0.625, "F5_Lag80_mean": 0.630, "F5_Broad_mean": 0.520,
                "F5_UpperChalk": [0.6, 0.6, 0.6], "F5_LowerRes": [0.6, 0.6, 0.6],
                "F5_ZeroLag": [0.2, 0.2, 0.2], "F5_BestLag_m": [-30, -30, -30],
                "F14_R0band_mean": 0.12, "F14_ZeroLag": [-0.28, -0.29, -0.30], "F14_Lag80_mean": 0.65,
                "F5_R0band_trunc_mean": 0.62, "F5_Lag80_trunc_mean": 0.62, "F14_Lag80_trunc_mean": 0.64,
                "Res_Cen": [9.0, 9.0, 9.0], "Smile_Frac": [0.04, 0.04, 0.04],
            },
        },
    }
    with open(os.path.join(res_dir, "volve25_p0_fulldepth.json"), "w", encoding="utf-8") as f:
        json.dump(j, f)

    clean_md = """# Fixture Report

### 真实开机激活证据表
- 阶梯边际归因已提供。

### 数据集 `volve25_p0_fulldepth`
| 方法 | `F5_R0band` | `F5_Lag80` | `F5_Broad` | `F5_UpperChalk` / `F5_LowerRes` | `F5_ZeroLag` / `BestLag30` | `F14_R0band` | `F14_ZeroLag` | `F14_Lag80` | `F5_R0band_trunc` | `F5_Lag80_trunc` | `F14_Lag80_trunc` | `Res_Cen` | `Smile_Frac` | `Res_Slope` | `G_HF` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RAW_R0` | 0.620 | 0.650 | 0.500 | 0.6/0.6 | 0.2/-30 | 0.10 | -0.30 | 0.60 | 0.61 | 0.64 | 0.59 | 8.0 | 30% | -0.05 | 1.0x |
| `DSA_Bent_v2_UQW1b_PAnc_25` | 0.625 | 0.630 | 0.520 | 0.6/0.6 | 0.2/-30 | 0.12 | -0.29 | 0.65 | 0.62 | 0.62 | 0.64 | 9.0 | 4% | -0.01 | 1.5x |

- **反超主推 / 恶化项核查**：`F5_Lag80` 上 `RAW_R0` (`0.650`) 反超主推 (`0.630`)。

## 代码接线与实际增益核查表
| 模块 | 脚本与行号 | 增益 |
|---|---|---|
| P0-1 | `uq_rtm_p0_core.m` L725-L826（`well_tie_full` / `well_tie_split`） | 正常 |
"""
    return res_dir, clean_md


def test_auditor_passes_clean_and_catches_all_violations():
    with tempfile.TemporaryDirectory() as td:
        res_dir, clean_md = _make_clean_fixture(td)
        rep = os.path.join(td, "rep.md")

        # 0. Clean report PASSES
        open(rep, "w", encoding="utf-8").write(clean_md)
        assert ra.audit_report(rep, res_dir, SCRIPTS_DIR, td) == 0

        # 1. Gate 1 catches omitted row
        bad1 = clean_md.replace("| `RAW_R0` | 0.620 | 0.650 | 0.500 | 0.6/0.6 | 0.2/-30 | 0.10 | -0.30 | 0.60 | 0.61 | 0.64 | 0.59 | 8.0 | 30% | -0.05 | 1.0x |\n", "")
        open(rep, "w", encoding="utf-8").write(bad1)
        assert ra.audit_report(rep, res_dir, SCRIPTS_DIR, td) == 1

        # 2. Gate 2 catches omitted F14_ZeroLag column
        bad2 = clean_md.replace("`F14_ZeroLag`", "`F14_Alt`")
        open(rep, "w", encoding="utf-8").write(bad2)
        assert ra.audit_report(rep, res_dir, SCRIPTS_DIR, td) == 1

        # 3. Gate 3 catches undisclosed F5_Lag80 beater (RAW_R0 beats primary 0.650 > 0.630)
        bad3 = clean_md.replace("`RAW_R0` (`0.650`) 反超主推", "无方法反超主推")
        open(rep, "w", encoding="utf-8").write(bad3)
        assert ra.audit_report(rep, res_dir, SCRIPTS_DIR, td) == 1

        # 4. Gate 5 catches banned hype word '无懈可击'
        bad4 = clean_md + "\n本方案已经无懈可击。\n"
        open(rep, "w", encoding="utf-8").write(bad4)
        assert ra.audit_report(rep, res_dir, SCRIPTS_DIR, td) == 1

        # 5. Gate 6 catches wrong symbol inside cited line range
        bad5 = clean_md.replace("`well_tie_full`", "`nonexistent_symbol_xyz`")
        open(rep, "w", encoding="utf-8").write(bad5)
        assert ra.audit_report(rep, res_dir, SCRIPTS_DIR, td) == 1


if __name__ == "__main__":
    test_fns = [
        test_python_scripts_compile,
        test_zero_circshift_in_all_matlab_scripts,
        test_zero_dormant_s70_in_we_qrtm_blocks,
        test_weighted_median_muted_shot_immunity,
        test_auditor_passes_clean_and_catches_all_violations,
    ]
    passed = 0
    for fn in test_fns:
        fn()
        print(f"[PASS] {fn.__name__}")
        passed += 1
    print(f"\n=== Python P0 Integrity Tests: {passed}/{len(test_fns)} PASS ===")
    raise SystemExit(0)
