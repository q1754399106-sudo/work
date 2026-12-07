"""Automated Python integrity & zero-leakage tests for fk_diff_qcomp_gate0_20261202."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent


def test_volve_blind_reflectivity_unmirrored_and_colored() -> None:
    mat_path = ROOT / "data" / "volve_blind_well_reflectivity.mat"
    man_path = ROOT / "data" / "volve_blind_well_manifest.json"
    assert mat_path.exists() and man_path.exists()
    d = loadmat(mat_path)
    R = np.asarray(d["R_volve"], dtype=np.float64)
    assert R.shape == (256, 24)
    assert np.all(np.isfinite(R))
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["mirror_padded"] is False
    # Verify real Volve lines are dense and blue-colored (beta > 0.1, nz_frac > 0.85)
    for info in man["lines"].values():
        assert info["mean_beta_color_10_80hz"] > 0.10
        assert info["mean_nz_frac_gt_5pct_std"] > 0.85


def test_zero_volve_leakage_in_diffusion_training_code() -> None:
    core_txt = (ROOT / "scripts" / "fk_diff_core.m").read_text(encoding="utf-8")
    assert "volve_blind_well_reflectivity" not in core_txt
    assert "semisynth_fault" not in core_txt
    run_txt = (ROOT / "scripts" / "run_gate0_all.m").read_text(encoding="utf-8")
    # Ensure train_diff_prior is strictly called BEFORE loading volve_blind_well_reflectivity.mat
    idx_train = run_txt.rfind("train_diff_prior")
    idx_load_volve = run_txt.find("volve_blind_well_reflectivity.mat")
    assert 0 < idx_train < idx_load_volve, "Diffusion priors must be trained strictly before loading Volve test data!"


def test_pre_run_hashes_match() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import render_and_audit_gate0 as ra
    ok, errs = ra.verify_hashes()
    assert ok, f"Pre-run hash mismatch: {errs}"


def test_matlab_unit_tests_passed() -> None:
    ut = ROOT / "logs" / "matlab_unit_tests.json"
    assert ut.exists(), "MATLAB unit tests have not been executed yet"
    data = json.loads(ut.read_text(encoding="utf-8"))
    assert data["ALL_PASS"] is True
    for k in [
        "T1_kolsky_parity",
        "T2_uqw_sign_and_damping",
        "T3_gauss_hermite_moments",
        "T4_gpu_twist_dlgradient",
        "T5_samplers_e2e_smoke",
        "T6_sca_and_blue_synth",
    ]:
        assert data[k]["pass"] is True, f"Unit test {k} failed"
