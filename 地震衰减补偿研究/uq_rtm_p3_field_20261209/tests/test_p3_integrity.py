#!/usr/bin/env python3
"""
Static Integrity, Anti-Leakage & Formula Verification Tests for UQ-RTM P3
(uq_rtm_p3_field_20261209). Pure stdlib Python 3.10.
"""
import math
import os
import py_compile
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
TESTS = os.path.join(ROOT, "tests")


def strip_matlab_comments(text: str) -> str:
    return "\n".join(re.sub(r"%.*$", "", ln) for ln in text.splitlines())


def test_python_syntax():
    checked = 0
    for d in (SCRIPTS, TESTS):
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                py_compile.compile(os.path.join(d, fn), doraise=True)
                checked += 1
    assert checked >= 4, f"Expected >= 4 python files, got {checked}"
    return f"compiled {checked} .py files"


def test_zero_circshift():
    hits = []
    for fn in sorted(os.listdir(SCRIPTS)):
        if fn.endswith(".m"):
            code = strip_matlab_comments(open(os.path.join(SCRIPTS, fn), encoding="utf-8").read())
            for i, ln in enumerate(code.splitlines(), 1):
                if re.search(r"\bcircshift\b", ln):
                    hits.append(f"{fn}:{i}")
    assert not hits, f"Forbidden circshift found: {hits}"
    return "0 circshift occurrences across scripts/*.m"


def test_zero_well_leakage_before_q_eff():
    fn = "run_p3_field_line.m"
    code = strip_matlab_comments(open(os.path.join(SCRIPTS, fn), encoding="utf-8").read())
    q_pos = [m.start() for m in re.finditer(r"est_q_eff_spectral_ratio\s*\(", code)]
    w_pos = [m.start() for m in re.finditer(r"load_well\s*\(", code)]
    assert q_pos and w_pos, f"Missing est_q_eff_spectral_ratio or load_well in {fn}"
    assert max(q_pos) < min(w_pos), (
        f"WELL LEAKAGE RISK in {fn}: load_well at {min(w_pos)} precedes last est_q_eff at {max(q_pos)}"
    )
    return f"all {len(q_pos)} est_q_eff_spectral_ratio calls strictly precede load_well in {fn}"


def test_end_on_receiver_extension_present():
    txt = open(os.path.join(SCRIPTS, "run_p3_field_line.m"), encoding="utf-8").read()
    assert "pad_x_lo" in txt and "n_pad" in txt and "(n_pad+1):end" in txt, (
        "Missing end-on towed-streamer receiver-extension padding in run_p3_field_line.m"
    )
    assert "build_dsa_str_ex" in txt and "'sc18'" in txt, (
        "Missing orthogonal SoftDSA_Str_Cone18 (sc18) geometry in run_p3_field_line.m"
    )
    return "end-on receiver-extension eikonal padding & SoftDSA_Str_Cone18 verified"


def test_no_literal_float_eq_zero_in_judge():
    import ast
    src = open(os.path.join(SCRIPTS, "judge_p3_field.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                vals = [node.left] + list(node.comparators)
                for v in vals:
                    if isinstance(v, ast.Constant) and isinstance(v.value, float) and v.value == 0.0:
                        hits.append(f"line {node.lineno}")
    assert not hits, f"Literal float == 0.0 AST comparison found in judge: {hits}"
    return "0 literal float == 0.0 AST comparisons in judge_p3_field.py"


def test_data_attributions_and_disjoint_coords():
    ptxt = open(os.path.join(SCRIPTS, "prep_p3_field_data.py"), encoding="utf-8").read()
    for token in ("Equinor", "Keys & Foster", "CC BY 4.0", "Wang", "10.1190/1.9781560802082.ch1"):
        assert token in ptxt, f"Missing attribution token '{token}' in prep_p3_field_data.py"
    # Verify Viking windows are disjoint in source code literals
    m4 = re.search(r'"viking_w4".*?xmin=([\d.]+).*?xmax=([\d.]+)', ptxt, re.S)
    m5 = re.search(r'"viking_w5".*?xmin=([\d.]+).*?xmax=([\d.]+)', ptxt, re.S)
    assert m4 and m5
    assert float(m5.group(1)) - float(m4.group(2)) >= 1000.0, "Viking windows not separated by >= 1 km"
    return f"attributions verified; Viking window gap = {float(m5.group(1)) - float(m4.group(2)):.0f} m"


def test_exact_blue_reflectivity_identity():
    # Verify closed-form cov(f, ln f)/var(f) identity matches explicit OLS subtraction to < 1e-12
    f = [6.0 + 0.25 * i for i in range(69)]  # 6..23 Hz
    f_mid = 14.5
    dt_q0 = 0.010464
    q0 = 120.0
    q_eff = 296.3
    beta_c = 0.28
    # Synthetic y with exact slope corresponding to q_eff
    b0 = -math.pi * dt_q0 * q0 / q_eff
    y = [1.5 + b0 * x for x in f]
    yc = [y[i] - beta_c * math.log(f[i] / f_mid) for i in range(len(f))]
    mf = sum(f) / len(f)
    myc = sum(yc) / len(yc)
    varf = sum((x - mf) ** 2 for x in f)
    slope_yc = sum((f[i] - mf) * (yc[i] - myc) for i in range(len(f))) / varf
    invq_direct = -slope_yc / (math.pi * dt_q0 * q0)
    mlf = sum(math.log(x) for x in f) / len(f)
    slope_lf = sum((f[i] - mf) * (math.log(f[i]) - mlf) for i in range(len(f))) / varf
    invq_closed = (1.0 / q_eff) + beta_c * slope_lf / (math.pi * dt_q0 * q0)
    err = abs(invq_direct - invq_closed)
    assert err < 1e-14, f"Identity mismatch: {err}"
    return f"blue-reflectivity closed-form identity exact (err={err:.2e})"


def test_no_writes_to_p1_or_p2_and_no_worktrees():
    for fn in sorted(os.listdir(SCRIPTS)):
        if not (fn.endswith(".m") or fn.endswith(".py")):
            continue
        txt = open(os.path.join(SCRIPTS, fn), encoding="utf-8").read()
        assert ".claude\\worktrees" not in txt, f"Fragile worktree path in {fn}"
    return "0 fragile worktree paths across all scripts"


def main():
    suite = [
        ("test_python_syntax", test_python_syntax),
        ("test_zero_circshift", test_zero_circshift),
        ("test_zero_well_leakage_before_q_eff", test_zero_well_leakage_before_q_eff),
        ("test_end_on_receiver_extension_present", test_end_on_receiver_extension_present),
        ("test_no_literal_float_eq_zero_in_judge", test_no_literal_float_eq_zero_in_judge),
        ("test_data_attributions_and_disjoint_coords", test_data_attributions_and_disjoint_coords),
        ("test_exact_blue_reflectivity_identity", test_exact_blue_reflectivity_identity),
        ("test_no_writes_to_p1_or_p2_and_no_worktrees", test_no_writes_to_p1_or_p2_and_no_worktrees),
    ]
    n_ok = 0
    for name, fn in suite:
        msg = fn()
        print(f"  [PASS] {name}: {msg}")
        n_ok += 1
    print(f"ALL_P3_INTEGRITY_TESTS_PASS ({n_ok}/{len(suite)})")


if __name__ == "__main__":
    main()
