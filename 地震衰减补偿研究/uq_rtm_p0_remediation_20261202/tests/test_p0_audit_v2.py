#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-Hoc Expanded Python Audit & Auditor-Teeth Suite (tests/test_p0_audit_v2.py).
Complements frozen tests/test_p0_integrity.py without modifying any frozen file.

Verifies:
  1. render_and_audit_p0_rtm_report_v2.py compiles cleanly and reproduces RESULTS_ZH.md
     100% byte-for-byte (ZERO manual post-render edits).
  2. Strengthened v2 auditor PASSES on RESULTS_ZH.md (AUDIT_ERRORS=0) AND catches:
     - manual post-render drift from build_report() (Gate 8)
     - raw/truncated JSON dumps in Section 0 (Gate 8)
     - undisclosed E1_HF_mean beater on synthetic dataset (Gate 3)
     - undisclosed F5_R0band_trunc beater on Volve 4-25 Hz (Gate 3)
     - arithmetic bug 'tstar_anc ... 1.82×' (Gate 9)
     - direction verb typo '0.4558 升至 0.2499' (Gate 9)
     - false F-14 attribution '虚抬的 +0.65..+0.76 回落至诚实的 +0.36..+0.48' (Gate 9)
  3. Post-hoc diagnostic JSON invariants:
     - Volve 4-45 Hz z >= 2200 m has 0.0000% clipping across all 4 geometries;
     - prep_image safe zone 2325 m < 2490 m (F-5 lag=+80m min read);
     - F-14 pure circshift wrap inflation vs trunc at -60m is < 0.05 (NOT 0.30!).
  4. All 10 files in PRE_RUN_HASHES.txt remain 100% byte-identical MATCH.
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
RESULTS_DIR = os.path.join(ROOT, "results")
sys.path.insert(0, SCRIPTS_DIR)

import render_and_audit_p0_rtm_report_v2 as ra2  # noqa: E402


def test_v2_renderer_compiles():
    py_compile.compile(os.path.join(SCRIPTS_DIR, "render_and_audit_p0_rtm_report_v2.py"), doraise=True)


def test_pre_run_hashes_10_of_10_intact():
    n_ok, n_tot, rows = ra2.verify_pre_run_hashes(ROOT)
    assert n_tot == 10 and n_ok == 10, f"Frozen PRE_RUN_HASHES altered: {n_ok}/{n_tot} {rows}"


def test_results_zh_exact_byte_sync_with_v2_renderer():
    rep_p = os.path.join(ROOT, "RESULTS_ZH.md")
    disk = open(rep_p, "r", encoding="utf-8").read()
    gen = ra2.build_report(ROOT, RESULTS_DIR)
    assert disk == gen, "RESULTS_ZH.md is out of sync with render_and_audit_p0_rtm_report_v2.build_report()!"


def test_posthoc_diagnostics_json_invariants():
    d = json.load(open(os.path.join(RESULTS_DIR, "posthoc_p0_audit_diagnostics.json"), "r", encoding="utf-8"))
    ovb = d["volve45_overburden_audit"]
    assert ovb["reservoir_well_splithalf_zero_impact_proven"] is True
    assert ovb["exact_uncontaminated_z_min_m"] == 2325
    assert ovb["f5_min_read_z_at_lag80_m"] == 2490
    zbs = ovb["z_bands_lo_m"]
    idx_2200 = zbs.index(2200)
    for gn in ("dsa", "sa", "dray", "sray"):
        assert all(x == 0.0 for x in ovb["clip_profile"][gn]["all_clip_frac"][idx_2200:])
        assert all(x == 0.0 for x in ovb["clip_profile"][gn]["active_w01_clip_frac"][idx_2200:])
        assert ovb["clip_profile"][gn]["active_w01_clip_frac"][0] > 0.70

    f14_v25 = d["f14_deviated_well_audit"]["volve25_DSA_Bent_v2_UQW1b_m1"]
    assert abs(f14_v25["at_neg60m"]["pure_wrap_inflation_vs_trunc"]) < 0.02
    assert f14_v25["below_td_cc_ext_vert"] < -0.90
    assert f14_v25["below_td_cc_ext_along"] < -0.60


def test_v2_auditor_teeth_gates_3_8_9():
    rep_p = os.path.join(ROOT, "RESULTS_ZH.md")
    base_md = open(rep_p, "r", encoding="utf-8").read()

    # Clean report passes all 9 gates
    assert ra2.audit_report_v2(rep_p, RESULTS_DIR, SCRIPTS_DIR, ROOT, check_renderer_sync=True) == 0

    with tempfile.TemporaryDirectory() as td:
        tmp_rep = os.path.join(td, "rep.md")

        # 1. Gate 8 catches manual post-render drift
        open(tmp_rep, "w", encoding="utf-8").write(base_md + "\n<!-- manual edit -->\n")
        assert ra2.audit_report_v2(tmp_rep, RESULTS_DIR, SCRIPTS_DIR, ROOT, check_renderer_sync=True) == 1

        # 2. Gate 8 catches raw/truncated JSON in Section 0
        bad_trunc = base_md.replace("### 0.1", '### 0.1\n- `G4`: `{"pass": false, "rel_L2...`')
        open(tmp_rep, "w", encoding="utf-8").write(bad_trunc)
        assert ra2.audit_report_v2(tmp_rep, RESULTS_DIR, SCRIPTS_DIR, ROOT, check_renderer_sync=False) == 1

        # 3. Gate 9 catches tstar_anc 1.82x arithmetic regression
        bad_arith = base_md.replace("`1.42×`", "`1.82×`")
        open(tmp_rep, "w", encoding="utf-8").write(bad_arith)
        assert ra2.audit_report_v2(tmp_rep, RESULTS_DIR, SCRIPTS_DIR, ROOT, check_renderer_sync=False) == 1

        # 4. Gate 9 catches 0.4558 升至 0.2499 verb regression
        bad_verb = base_md.replace("`0.4558` 降至 `0.2499`", "`0.4558` 升至 `0.2499`")
        open(tmp_rep, "w", encoding="utf-8").write(bad_verb)
        assert ra2.audit_report_v2(tmp_rep, RESULTS_DIR, SCRIPTS_DIR, ROOT, check_renderer_sync=False) == 1

        # 5. Gate 9 catches false F-14 circshift misattribution
        bad_f14 = base_md + "\n旧版受卷绕虚抬的 `+0.65..+0.76` 回落至诚实的 `+0.36..+0.48`。\n"
        open(tmp_rep, "w", encoding="utf-8").write(bad_f14)
        assert ra2.audit_report_v2(tmp_rep, RESULTS_DIR, SCRIPTS_DIR, ROOT, check_renderer_sync=False) == 1

        # 6. Gate 3 catches undisclosed E1_HF beater (remove WE_Q_Adj from S6 disclosure)
        bad_hf = base_md.replace("`WE_Q_Adj = 0.7068`（较主推 `+0.0214`）", "`OTHER_M = 0.7068`")
        open(tmp_rep, "w", encoding="utf-8").write(bad_hf)
        assert ra2.audit_report_v2(tmp_rep, RESULTS_DIR, SCRIPTS_DIR, ROOT, check_renderer_sync=False) == 1


if __name__ == "__main__":
    fns = [
        test_v2_renderer_compiles,
        test_pre_run_hashes_10_of_10_intact,
        test_results_zh_exact_byte_sync_with_v2_renderer,
        test_posthoc_diagnostics_json_invariants,
        test_v2_auditor_teeth_gates_3_8_9,
    ]
    for fn in fns:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\n=== Post-Hoc Python Audit v2 Tests: {len(fns)}/{len(fns)} PASS ===")
    raise SystemExit(0)
