#!/usr/bin/env python3
"""
Pure-stdlib Python 3.10 Static Integrity & Anti-Leakage Test Suite for UQ-RTM P2
(uq_rtm_p2_geophysics_20261207). Run with: python -B tests/test_p2_integrity.py
"""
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
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                py_compile.compile(os.path.join(d, fn), doraise=True)
                checked += 1
    assert checked >= 3, f"Expected >= 3 python scripts, got {checked}"
    return f"compiled {checked} .py files"


def test_zero_circshift():
    hits = []
    for fn in sorted(os.listdir(SCRIPTS)):
        if fn.endswith(".m"):
            raw = open(os.path.join(SCRIPTS, fn), encoding="utf-8", errors="replace").read()
            code = strip_matlab_comments(raw)
            for i, ln in enumerate(code.splitlines(), 1):
                if re.search(r"\bcircshift\b", ln):
                    hits.append(f"{fn}:{i}")
    assert not hits, f"Forbidden circshift found in code: {hits}"
    return "0 circshift occurrences across scripts/*.m"


def test_zero_s70_in_we_qrtm():
    hits = []
    for fn in ("run_synth_p2_s1_s6.m", "run_marmousi2_p2.m"):
        p = os.path.join(SCRIPTS, fn)
        raw = open(p, encoding="utf-8", errors="replace").read()
        m_start = re.search(r"%%\s*PHASE 4:", raw)
        m_end = re.search(r"%%\s*PHASE 5:", raw)
        assert m_start and m_end, f"Could not locate PHASE 4..5 in {fn}"
        block = strip_matlab_comments(raw[m_start.start():m_end.start()])
        for pat in (r"\bs70\b", r"\bs_ray_floor\b", r"gain_s(?:_exact)?\s*\(\s*70"):
            if re.search(pat, block):
                hits.append(f"{fn}:{pat}")
    assert not hits, f"Dormant 70 dB floor referenced in WE-QRTM block: {hits}"
    return "0 s70/s_ray_floor references in PHASE 4 WE-QRTM blocks"


def test_zero_stale_3sls_labels():
    hits = []
    for d in (SCRIPTS, TESTS):
        for fn in sorted(os.listdir(d)):
            if not (fn.endswith(".m") or fn.endswith(".py")):
                continue
            if fn == "test_p2_integrity.py":
                continue
            raw = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
            for i, ln in enumerate(raw.splitlines(), 1):
                # Allow explanatory comment mentioning "P1 stale \"3-SLS\" label" ONLY on exact historical erratum lines
                if ("stale" in ln.lower() or "erratum" in ln.lower() or "勘误" in ln or "误标" in ln or "audit" in ln.lower()):
                    continue
                if re.search(r"3[-_]?SLS", ln, re.IGNORECASE):
                    hits.append(f"{fn}:{i}: {ln.strip()[:80]}")
    assert not hits, f"Stale 3-SLS label found: {hits}"
    return "0 stale 3-SLS labels across all code"


def test_zero_well_leakage_before_q_eff():
    for fn in ("run_volve25_p2.m", "run_volve45_248_p2_fulldepth.m"):
        p = os.path.join(SCRIPTS, fn)
        code = strip_matlab_comments(open(p, encoding="utf-8", errors="replace").read())
        q_pos = [m.start() for m in re.finditer(r"est_q_eff_spectral_ratio\s*\(", code)]
        w_pos = [m.start() for m in re.finditer(r"load_well\s*\(", code)]
        assert q_pos and w_pos, f"Missing est_q_eff_spectral_ratio or load_well in {fn}"
        assert max(q_pos) < min(w_pos), (
            f"WELL LEAKAGE RISK in {fn}: load_well at offset {min(w_pos)} precedes last est_q_eff at {max(q_pos)}"
        )
    return "all est_q_eff_spectral_ratio calls strictly precede load_well in Volve25 & Volve45"


def test_marmousi2_cc_by_attribution():
    for fn in ("build_synth_model_p2.m", "run_marmousi2_p2.m"):
        txt = open(os.path.join(SCRIPTS, fn), encoding="utf-8", errors="replace").read()
        assert "CC BY 4.0" in txt and "Martin" in txt and "2006" in txt, f"Missing CC BY 4.0 attribution in {fn}"
    return "CC BY 4.0 & Martin et al. (2006) attribution present"


def test_independent_nolap_dip_and_no_legacy_worktree_paths():
    for fn in sorted(os.listdir(SCRIPTS)):
        if fn.endswith(".m"):
            txt = open(os.path.join(SCRIPTS, fn), encoding="utf-8", errors="replace").read()
            assert ".claude\\worktrees" not in txt, f"Fragile worktree path in {fn}"
    s_txt = open(os.path.join(SCRIPTS, "run_synth_p2_s1_s6.m"), encoding="utf-8").read()
    assert len(re.findall(r"core\.blind_dip\s*\(", s_txt)) >= 2, "Expected separate Lap & NoLap blind_dip calls"
    m_txt = open(os.path.join(SCRIPTS, "run_marmousi2_p2.m"), encoding="utf-8").read()
    assert len(re.findall(r"core\.blind_dip\s*\(", m_txt)) >= 2, "Expected separate Lap & NoLap blind_dip calls"
    return "independent NoLap blind dip & zero fragile worktree paths verified"


def main():
    suite = [
        ("test_python_syntax", test_python_syntax),
        ("test_zero_circshift", test_zero_circshift),
        ("test_zero_s70_in_we_qrtm", test_zero_s70_in_we_qrtm),
        ("test_zero_stale_3sls_labels", test_zero_stale_3sls_labels),
        ("test_zero_well_leakage_before_q_eff", test_zero_well_leakage_before_q_eff),
        ("test_marmousi2_cc_by_attribution", test_marmousi2_cc_by_attribution),
        ("test_independent_nolap_dip_and_no_legacy_worktree_paths", test_independent_nolap_dip_and_no_legacy_worktree_paths),
    ]
    passed = 0
    print("=== UQ-RTM P2 Static Integrity Tests ===")
    for name, fn in suite:
        try:
            msg = fn()
            print(f"  PASS  {name}: {msg}")
            passed += 1
        except AssertionError as exc:
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:
            print(f"  ERROR {name}: {exc}")
    print(f"=== Static Integrity Summary: {passed}/{len(suite)} PASS ===")
    sys.exit(0 if passed == len(suite) else 1)


if __name__ == "__main__":
    main()
