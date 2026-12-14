#!/usr/bin/env python3
"""
Pre-Freeze Static Code & Integrity Tests for UQ-RTM P4 Onshore Land Validation.
Pure stdlib Python 3.10.
"""
import ast
import os
import py_compile
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")

BANNED_HYPE = [
    "颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势",
    "彻底攻克", "全面击败", "完胜", "碾压", "绝对第一", "显著超越",
    "顶刊级闭环已完成",
]


def read_txt(rel: str) -> str:
    return open(os.path.join(ROOT, rel.replace("/", os.sep)), encoding="utf-8").read()


def main():
    failures = []

    def check(name: str, ok: bool, detail: str):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            failures.append(f"{name}: {detail}")

    print("=== P4 STATIC INTEGRITY TESTS ===")

    # S1: Python syntax check on all .py files (no bytecode emission via dfile + cfile in devnull? use ast.parse!)
    py_files = [
        "scripts/prep_p4_land_data.py",
        "scripts/run_p4_well58_32_ref.py",
        "scripts/judge_p4_land.py",
        "scripts/render_and_audit_p4_report.py",
        "tests/test_p4_integrity.py",
    ]
    syn_err = []
    for rel in py_files:
        try:
            ast.parse(read_txt(rel), filename=rel)
        except SyntaxError as e:
            syn_err.append(f"{rel}:{e.lineno}: {e.msg}")
    check("S1_Python310_AST_Syntax", len(syn_err) == 0, f"checked={len(py_files)}, errs={syn_err}")

    # S2: Zero literal float == 0.0 / != 0.0 comparisons in judge_p4_land.py
    tree = ast.parse(read_txt("scripts/judge_p4_land.py"), filename="judge_p4_land.py")
    bad_eq = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    if isinstance(comp, ast.Constant) and isinstance(comp.value, float) and comp.value == 0.0:
                        bad_eq.append(node.lineno)
                    if isinstance(node.left, ast.Constant) and isinstance(node.left.value, float) and node.left.value == 0.0:
                        bad_eq.append(node.lineno)
    check("S2_Judge_NoLiteralFloatEqZero", len(bad_eq) == 0, f"bad_lines={bad_eq}")

    # S3: Zero circshift calls in all P4 MATLAB files
    m_files = ["scripts/run_p4_land_line.m", "scripts/make_p4_figures.m", "tests/test_p4_selftests.m"]
    cs_hits = []
    for rel in m_files:
        for i, ln in enumerate(read_txt(rel).splitlines(), 1):
            code = ln.split("%", 1)[0]
            if re.search(r"\bcircshift\s*\(", code):
                cs_hits.append(f"{rel}:{i}")
    check("S3_MATLAB_ZeroCircshift", len(cs_hits) == 0, f"hits={cs_hits}")

    # S4: NO marine vp < 1500 lossless water mask in run_p4_land_line.m
    run_src = read_txt("scripts/run_p4_land_line.m")
    marine_bad = []
    for i, ln in enumerate(run_src.splitlines(), 1):
        code = ln.split("%", 1)[0]
        if re.search(r"Qm\s*\([^)]*vp\s*<\s*1500", code) or re.search(r"vmig\s*\([^)]*vp\s*<\s*1500", code):
            marine_bad.append(i)
    has_topo_qm = "Qm(~subsurf_mask) = Inf;" in run_src
    check("S4_NoMarineWaterMask_TopoQmActive", (len(marine_bad) == 0) and has_topo_qm, f"marine_bad={marine_bad}, has_topo_qm={has_topo_qm}")

    # S5: Blind Q_eff estimated strictly BEFORE secondary psdm_ref prep
    i_qe = run_src.find("core.est_q_eff_spectral_ratio(")
    i_ps = run_src.find("psdm_p = core.prep_image(psdm_ref")
    check("S5_BlindQ_Before_SecondaryPSDMRef", (i_qe > 0) and (i_ps > i_qe), f"pos_qeff={i_qe}, pos_psdm={i_ps}")

    # S6: Read-only reference to frozen uq_rtm_p2_core.m and zero writes to P1/P2/P3
    has_p2_core = "uq_rtm_p2_geophysics_20261207" in run_src and "core = uq_rtm_p2_core()" in run_src
    no_legacy_l = all(tok not in read_txt("scripts/prep_p4_land_data.py") for tok in ("Legacy Line 5", "Legacy Line 11", "Line_L5", "Line_L11"))
    check("S6_ReadOnlyP2Core_ExcludesSEILegacy", has_p2_core and no_legacy_l, f"p2_core={has_p2_core}, excl_sei={no_legacy_l}")

    # S7: CC BY 4.0 license and all 3 GDR DOIs cited in PLAN_ZH.md and prep_p4_land_data.py
    plan_txt = read_txt("PLAN_ZH.md")
    prep_txt = read_txt("scripts/prep_p4_land_data.py")
    dois = ("CC BY 4.0", "10.15121/1452746", "10.15121/1542059", "10.15121/1452735")
    ok7 = all(d in plan_txt for d in dois) and all(d in prep_txt for d in dois)
    check("S7_LicenseAndAllThreeDOIs", ok7, f"ok={ok7}")

    # S8: Zero banned marketing/hype terms in PLAN_ZH.md (excluding quoting rule descriptions if any)
    h_hits = [w for w in BANNED_HYPE if w in plan_txt]
    check("S8_Plan_NoBannedHype", len(h_hits) == 0, f"hits={h_hits}")

    # S9: Figure script has HandleVisibility off and W_taper masking
    fig_txt = read_txt("scripts/make_p4_figures.m")
    ok9 = ("'HandleVisibility', 'off'" in fig_txt) and ("wt > 0.05" in fig_txt)
    check("S9_Figures_LegendAndTaperHygiene", ok9, f"ok={ok9}")

    print(f"=== SUMMARY: {9 - len(failures)}/9 PASS, {len(failures)} FAIL ===")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
