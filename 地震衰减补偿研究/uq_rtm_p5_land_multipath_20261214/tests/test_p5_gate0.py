"""Unit Tests for P5 Gate-0 (P5_G0_0 verification).

Covers:
  T1: Exact 6-way path-permutation invariance of symmetric 3-pair `mp_kernel`
  T2: Exact Theorem 5.1 Subspaces 1-3 & Boundaries A, A', B (<= 1e-14)
  T3: Exact surface-consistent statics invariance across [-20 ms, +20 ms]
  T4: Exact parity with frozen P4.5 lineage_policy & non-collocated anchor downgrade
  T5: Numerical edge cases (NaN/Inf/zero-amp/unwrap-jump) -> clean reject, no crash
  T6: 100% read-only integrity of historical P0..P4.5 PRE_RUN_HASHES manifests
"""
from __future__ import annotations

from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

import numpy as np

P5_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = P5_ROOT.parent
sys.path.insert(0, str(P5_ROOT / "scripts"))

import mp_core as MP
import wp01_multipath_theory_and_synth as WP01


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest().lower()


def test_t1_permutation_invariance():
    grid = MP.p45.Grid()
    rng = np.random.default_rng(2026121599)
    n, b, traces, nf = 12, 8, 6, len(grid.f)
    times0 = np.array([1.0, 0.5, 0.75])
    eta = np.full((n, b), 1.0 / 120.0)
    # Put different localized shifts on paths 0, 1, 2 across trials
    tau = np.zeros((n, 3))
    tau[0:4, 0] = 0.003
    tau[4:8, 1] = -0.005
    tau[8:12, 2] = 0.004
    inc = MP.p44.complex_normal(rng, (n, b, traces, nf))
    tf = np.exp(-eta[:, :, None, None] * times0[None, None, :, None] * grid.gamma + 1j * tau[:, None, :, None] * grid.w)
    y0 = inc[:, :, None, :, :] * tf[:, :, :, None, :] + np.sqrt(0.05) * MP.p44.complex_normal(rng, (n, b, 3, traces, nf))
    x_amp = np.full((n, b), 1.0 / 120.0) + 0.0005 * rng.normal(size=(n, b))

    c3_ref = MP.compute_all_cross_spectra(y0)
    ref = MP.mp_kernel(x_amp, c3_ref, grid, times0)

    max_diffs = {"eta": 0.0, "se": 0.0, "gap": 0.0, "cv": 0.0, "rms": 0.0}
    for perm in itertools.permutations((0, 1, 2)):
        p_arr = list(perm)
        y_p = y0[:, :, p_arr, :, :]
        t_p = times0[p_arr]
        c3_p = MP.compute_all_cross_spectra(y_p)
        out = MP.mp_kernel(x_amp, c3_p, grid, t_p)
        max_diffs["eta"] = max(max_diffs["eta"], float(np.max(np.abs(out["eta_phase"] - ref["eta_phase"]))))
        max_diffs["se"] = max(max_diffs["se"], float(np.max(np.abs(out["se"] - ref["se"]))))
        max_diffs["gap"] = max(max_diffs["gap"], float(np.max(np.abs(out["gap"] - ref["gap"]))))
        max_diffs["cv"] = max(max_diffs["cv"], float(np.max(np.abs(out["cv"] - ref["cv"]))))
        max_diffs["rms"] = max(max_diffs["rms"], float(np.max(np.abs(out["rms"] - ref["rms"]))))
        assert np.array_equal(out["tier"], ref["tier"]), f"Tier mismatch under perm {perm}"
        assert np.array_equal(out["mp_guard"], ref["mp_guard"]), f"Guard mismatch under perm {perm}"
    for k_d, v_d in max_diffs.items():
        assert v_d <= 1e-11, f"Permutation diff {k_d}={v_d:.3e} > 1e-11"
    return max_diffs


def test_t2_theorem_5_1_exact():
    th = WP01.theorem_5_1_verification()
    assert th["subspace_1_surface_statics_max_err"] <= 1e-14
    for p_k, res in th["subspace_2_localized_delay"].items():
        assert res["selected_tier"] == 1, f"{p_k} tier={res['selected_tier']}"
        assert res["eta_abs_err"] <= 1e-14, f"{p_k} eta_err={res['eta_abs_err']}"
        assert res["tau_abs_err"] <= 1e-14, f"{p_k} tau_err={res['tau_abs_err']}"
    s3 = th["subspace_3_offset_nmo"]
    assert s3["selected_tier"] == 1 and s3["eta_abs_err"] <= 1e-14 and s3["c2_abs_err"] <= 1e-14
    assert th["summary_max_errors"]["boundary_A_max_r_diff"] <= 1e-14
    assert th["summary_max_errors"]["boundary_Ap_max_r_diff"] <= 1e-14
    assert th["summary_max_errors"]["boundary_B_max_obs_diff"] <= 1e-14
    assert th["boundary_B_minimax_l2_lower_bound"] >= 0.18766
    assert th["boundary_B_no_anchor_reject_rate"] == 1.0
    return th["summary_max_errors"]


def test_t3_surface_statics_invariance():
    grid = MP.p45.Grid()
    rng = np.random.default_rng(2026121588)
    n, b, traces, nf = 10, 8, 6, len(grid.f)
    times0 = MP.TIMES_DEFAULT
    inc = MP.p44.complex_normal(rng, (n, b, traces, nf))
    y_clean = inc[:, :, None, :, :] * np.exp(-(1.0 / 120.0) * times0[None, None, :, None, None] * grid.gamma)
    tau_surf = rng.uniform(-0.020, 0.020, size=(n, b, traces))
    y_stat = y_clean * np.exp(1j * tau_surf[:, :, None, :, None] * grid.w)
    c3_0 = MP.compute_all_cross_spectra(y_clean)
    c3_s = MP.compute_all_cross_spectra(y_stat)
    x = np.full((n, b), 1.0 / 120.0)
    d0 = MP.mp_kernel(x, c3_0, grid)
    ds = MP.mp_kernel(x, c3_s, grid)
    max_err = max(
        float(np.max(np.abs(c3_0 - c3_s))),
        float(np.max(np.abs(d0["eta_phase"] - ds["eta_phase"]))),
        float(np.max(np.abs(d0["se"] - ds["se"]))),
    )
    assert max_err <= 1e-12, f"Surface statics invariance failed: {max_err}"
    return {"max_err": max_err}


def test_t4_p45_parity_and_collocated_anchor():
    rng = np.random.default_rng(2026121577)
    n = 20
    vals = rng.normal(0.008, 0.001, size=(n, 4))
    errs = np.full((n, 4), 0.0007)
    grps = np.ones((n, 3), dtype=int)
    anc_tr = np.ones(n, dtype=bool)

    e_old, s_old, ok_old, r_old, c_old = MP.p45.lineage_policy(vals, errs, grps, anc_tr)
    e_new, s_new, ok_new, r_new, c_new = MP.lineage_policy_land(vals, errs, grps, anc_tr, np.ones(n, dtype=bool))
    assert np.allclose(e_old, e_new, atol=1e-15) and np.allclose(s_old, s_new, atol=1e-15)
    assert np.array_equal(ok_old, ok_new) and np.array_equal(r_old, r_new) and np.array_equal(c_old, c_new)

    # Non-collocated regional well (like Utah FORGE Well 58-32 at 2.4 km) MUST reject under shared primaries!
    _, _, ok_off, r_off, _ = MP.lineage_policy_land(vals, errs, grps, anc_tr, np.zeros(n, dtype=bool))
    assert not np.any(ok_off) and np.all(r_off), "Non-collocated well failed to trigger rejection!"
    return {"parity_max_diff": float(np.max(np.abs(e_old - e_new))), "offline_reject_rate": float(np.mean(r_off))}


def test_t5_edge_cases():
    grid = MP.p45.Grid()
    nf = len(grid.f)
    # 4 pathological trials: NaN, Inf, zero cross-spectrum, pi-jump unwrap warning
    c3 = np.ones((4, 8, 3, nf), dtype=np.complex128)
    x = np.full((4, 8), 0.008)
    c3[0, 0, 0, 0] = np.nan + 0j
    c3[1, 0, 0, 0] = np.inf + 0j
    c3[2, :, :, :] = 0.0
    # Phase jump of pi between consecutive bins -> unwrap_step >= 2.85
    c3[3, :, 0, nf // 2 :] *= -1.0
    out = MP.mp_kernel(x, c3, grid)
    assert np.all(out["reject"]), f"Expected all 4 edge cases rejected, got {out['reject']}"
    assert not np.any(out["mp_guard"]), f"Expected all 4 edge cases closed, got {out['mp_guard']}"
    return {"all_4_edge_cases_rejected": True}


def test_t6_historical_readonly_integrity():
    """Verify historical PRE_RUN_HASHES manifests in P0..P4.5 are 100% unmodified."""
    checked = 0
    mismatches = []
    # Check JSON manifests (P4.4, P4.5)
    for dname in ("uq_rtm_p4_4_identifiability_20261212", "uq_rtm_p4_5_phase_calibration_20261212"):
        mf = WORK_ROOT / dname / "PRE_RUN_HASHES.json"
        if not mf.exists():
            continue
        doc = json.loads(mf.read_text(encoding="utf-8"))
        sha_map = doc.get("sha256", doc)
        for rel, h_exp in sha_map.items():
            if not isinstance(h_exp, str) or len(h_exp) != 64:
                continue
            p = WORK_ROOT / rel
            if not p.exists():
                p = WORK_ROOT / dname / rel
            if p.exists():
                checked += 1
                h_act = _sha256_file(p)
                if h_act != h_exp.lower():
                    mismatches.append(f"{dname}/{rel}")
    # Check TXT manifests (P0, P1, P2, P3, P3_REV, P4_land)
    for dname in (
        "uq_rtm_p0_remediation_20261202",
        "uq_rtm_p1_geophysics_20261202",
        "uq_rtm_p2_geophysics_20261207",
        "uq_rtm_p3_field_20261209",
        "uq_rtm_p3_rev_20261209",
        "uq_rtm_p4_land_20261209",
    ):
        mf = WORK_ROOT / dname / "PRE_RUN_HASHES.txt"
        if not mf.exists():
            continue
        expected_map = {}
        for mfile in (mf, WORK_ROOT / dname / "PRE_RUN_HASHES_ADDENDUM.txt"):
            if not mfile.exists():
                continue
            for raw_ln in mfile.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = raw_ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                parts = ln.split()
                if len(parts) >= 2 and len(parts[0]) == 64 and all(c in "0123456789abcdefABCDEF" for c in parts[0]):
                    h_exp = parts[0].lower()
                    rel = " ".join(parts[1:]).lstrip("*").strip()
                    expected_map[rel] = h_exp
        for rel, h_exp in expected_map.items():
            cand = [Path(rel), WORK_ROOT / dname / rel, WORK_ROOT / rel]
            p = next((c for c in cand if c.exists() and c.is_file()), None)
            if p is not None:
                checked += 1
                if _sha256_file(p) != h_exp:
                    mismatches.append(f"{dname}:{rel}")
    assert checked >= 15, f"Expected >=15 historical files checked, got {checked}"
    assert len(mismatches) == 0, f"Historical files modified: {mismatches}"
    return {"historical_files_verified": checked, "mismatches": mismatches}


def main():
    results = {}
    for name, fn in (
        ("T1_permutation_invariance", test_t1_permutation_invariance),
        ("T2_theorem_5_1_exact", test_t2_theorem_5_1_exact),
        ("T3_surface_statics_invariance", test_t3_surface_statics_invariance),
        ("T4_p45_parity_and_collocated", test_t4_p45_parity_and_collocated_anchor),
        ("T5_edge_cases", test_t5_edge_cases),
        ("T6_historical_readonly", test_t6_historical_readonly_integrity),
    ):
        res = fn()
        results[name] = {"status": "PASS", "detail": res}
        print(f"[PASS] {name}: {res}", flush=True)

    out_p = P5_ROOT / "results/unit_tests_python.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"all_pass": True, "tests": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL 6 PYTHON UNIT TESTS PASSED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
