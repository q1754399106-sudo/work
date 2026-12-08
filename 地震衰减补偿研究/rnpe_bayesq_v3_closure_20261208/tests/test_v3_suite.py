"""Unit & integrity test suite for rnpe_bayesq_v3_closure_20261208 (G0)."""

from __future__ import annotations

import ast
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
V2_SCRIPTS = ROOT.parent / "bayes_q_rtm_coupling_20261207" / "scripts"
for p in (str(SCRIPTS), str(V2_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from estimators_v2 import BayesStudentTSR as BayesV2Scalar  # noqa: E402
from estimators_v3 import BayesStudentTSRv3, compute_2d_calibrated_gate, predict_huber_quad_sr_v3  # noqa: E402
from physics_core_v3 import (  # noqa: E402
    DT_S,
    FP_DEFAULT_HZ,
    FREF_HZ,
    N_SAMPLES,
    SNR_CAP_V3,
    add_noise_snr,
    apply_highcut_filter,
    apply_null_gate_v3,
    atten_matrix,
    atten_rate_exact,
    extract_summary_stats_v2,
    extract_summary_stats_v3,
    make_reflectivity,
    ricker_wavelet,
    wavelet_matrix,
)


def test_01_ast_zero_leakage_and_unseen_ood():
    """Verify simulate_clean_v3 and simulate_dr_v3 NEVER load Volve/SEGY/VSP or call
    high-cut / unseen band-spike operators (zero leakage & strictly unseen OOD!).
    """
    src = (SCRIPTS / "run_wp1_v3.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_tokens = (
        "volve", "segy", "vsp", "loadmat", "np.load", "field_probe",
        "apply_highcut_filter", "add_unseen_band_spike",
    )
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("simulate_clean_v3", "simulate_dr_v3"):
            body_nodes = node.body[1:] if (
                node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ) else node.body
            for sub in body_nodes:
                for child in ast.walk(sub):
                    txt_c = ""
                    if isinstance(child, ast.Name):
                        txt_c = child.id.lower()
                    elif isinstance(child, ast.Attribute):
                        txt_c = child.attr.lower()
                    elif isinstance(child, ast.Constant) and isinstance(child.value, str):
                        txt_c = child.value.lower()
                    if txt_c and txt_c != "convolve":
                        for tok in forbidden_tokens:
                            assert tok not in txt_c, f"Forbidden AST token '{tok}' in '{txt_c}' inside {node.name}!"
            checked += 1
    assert checked == 2


def test_02_amplitude_scale_invariance():
    """Summary vector s(Y) must be invariant to arbitrary positive scaling (43.7x)."""
    rng = np.random.default_rng(11)
    W = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    X = W @ make_reflectivity(8, N_SAMPLES, "dense_blue_synth", rng)
    Y, _ = add_noise_snr(atten_matrix(60.0) @ X, 24.0, rng)
    f_a = extract_summary_stats_v3(Y, DT_S, True)
    f_b = extract_summary_stats_v3(43.7 * Y, DT_S, True)
    assert np.max(np.abs(f_a["s"] - f_b["s"])) < 1e-11
    assert abs(f_b["sigma_n_blind"] / f_a["sigma_n_blind"] - 43.7) < 1e-10


def test_03_noise_v3_fixes_highq_unattenuated_bias():
    """Fix-A: On unattenuated Q=Inf (25 dB & 35 dB), v3 recovers exact noise std (within +-20%),
    whereas legacy v2 massively overestimates signal as noise (>2.5x).
    """
    W = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    for snr_db in (25.0, 35.0):
        rng = np.random.default_rng(int(100 + snr_db))
        r_v2, r_v3, hc = [], [], []
        for _ in range(12):
            X = W @ make_reflectivity(8, N_SAMPLES, "dense_blue_synth", rng)
            Y, sn_true = add_noise_snr(X, snr_db, rng)
            f2 = extract_summary_stats_v2(Y, DT_S, True)
            f3 = extract_summary_stats_v3(Y, DT_S, True)
            r_v2.append(f2["sigma_n_blind"] / sn_true)
            r_v3.append(f3["sigma_n_blind"] / sn_true)
            hc.append(f3["noise_info"]["highcut_detected"])
        assert np.mean(hc) == 0.0, f"False high-cut trigger on raw {snr_db} dB white noise!"
        assert 0.85 <= float(np.median(r_v3)) <= 1.20, f"v3 ratio off: {np.median(r_v3)}"
        assert float(np.median(r_v2)) > 2.5, f"Expected v2 bias demo, got {np.median(r_v2)}"


def test_04_noise_v3_highcut_cliff_and_stopband_invariance():
    """Fix-A: Detects 60/70 Hz Butterworth high-cut, keeps logSNR bounded <= log1p(SNR_CAP_V3),
    and once cliffed is invariant to further zeroing of [80, 125] Hz.
    """
    rng = np.random.default_rng(202)
    W = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    X = W @ make_reflectivity(8, N_SAMPLES, "dense_blue_synth", rng)
    Y_raw, sn_true = add_noise_snr(atten_matrix(50.0) @ X, 25.0, rng)
    for fcut in (60.0, 70.0):
        Y_hc = apply_highcut_filter(Y_raw, f_cut_hz=fcut, dt=DT_S, order=4)
        f3 = extract_summary_stats_v3(Y_hc, DT_S, True)
        assert f3["noise_info"]["highcut_detected"] is True, f"Missed {fcut} Hz high-cut!"
        assert f3["s"][17] <= math.log1p(SNR_CAP_V3) + 1e-12
        assert f3["s"][18] <= math.log1p(SNR_CAP_V3) + 1e-12
        assert 0.45 <= f3["sigma_n_blind"] / sn_true <= 1.80

    # Zeroing [78, 125] Hz after 60 Hz high-cut leaves f_safe <= 56 Hz bit-stable on N0_w
    Y_60 = apply_highcut_filter(Y_raw, f_cut_hz=60.0, dt=DT_S, order=4)
    F = np.fft.rfft(Y_60, axis=0)
    fr = np.fft.rfftfreq(N_SAMPLES, DT_S)
    F[fr >= 78.0] = 0.0
    Y_60z = np.fft.irfft(F, n=N_SAMPLES, axis=0)
    fa = extract_summary_stats_v3(Y_60, DT_S, True)
    fb = extract_summary_stats_v3(Y_60z, DT_S, True)
    assert np.max(np.abs(fa["N0_w"] - fb["N0_w"])) / max(float(np.mean(fa["N0_w"])), 1e-18) < 1e-3


def test_05_noise_v3_highcut_plus_qinf_tail_fit():
    """Adversarial: Q=Inf (25 dB) + 60 Hz high-cut -> tail-fit avoids crushing signal as noise."""
    rng = np.random.default_rng(303)
    W = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
    rats_v2, rats_v3 = [], []
    for _ in range(10):
        X = W @ make_reflectivity(8, N_SAMPLES, "dense_blue_synth", rng)
        Y_raw, sn_true = add_noise_snr(X, 25.0, rng)
        Y_hc = apply_highcut_filter(Y_raw, f_cut_hz=60.0, dt=DT_S, order=4)
        rats_v2.append(extract_summary_stats_v2(Y_hc, DT_S, True)["sigma_n_blind"] / sn_true)
        rats_v3.append(extract_summary_stats_v3(Y_hc, DT_S, True)["sigma_n_blind"] / sn_true)
    assert float(np.median(rats_v3)) < 0.55 * float(np.median(rats_v2))
    assert float(np.median(rats_v3)) < 2.0


def test_06_dip_invariant_coherent_noise_branch():
    """Laterally coherent dipping reflections (2 ms/trace dip) with 60 Hz high-cut should keep
    high complex cross-spectral magnitude coherence |C_sm|/P_sm without dip deflation.
    """
    rng = np.random.default_rng(404)
    W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
    r0 = make_reflectivity(1, N_SAMPLES, "dense_blue_synth", rng)[:, 0]
    x0 = W @ r0
    X0f = np.fft.rfft(x0)
    fr = np.fft.rfftfreq(N_SAMPLES, DT_S)
    M = 8
    X_dip = np.column_stack([
        np.fft.irfft(X0f * np.exp(-2j * np.pi * fr * (m * 0.002)), n=N_SAMPLES) for m in range(M)
    ])
    Y, sn_true = add_noise_snr(X_dip, 22.0, rng)
    Y_hc = apply_highcut_filter(Y, 60.0, DT_S, order=4)
    f3 = extract_summary_stats_v3(Y_hc, DT_S, True)
    assert f3["noise_info"]["highcut_detected"] is True
    assert f3["mean_coh"] > 0.70, f"Dip-invariant coherence collapsed: {f3['mean_coh']}"
    assert f3["w_coh"] > 0.80


def test_07_vectorized_bayes_exact_parity_with_v2_scalar():
    """BayesStudentTSRv3 must match frozen estimators_v2.BayesStudentTSR to < 1e-13 across all modes."""
    rng = np.random.default_rng(505)
    fb = np.array([8.0 + 5.0 * k + 2.5 for k in range(11)], dtype=np.float64)
    alpha = -0.35 + atten_rate_exact(fb, 18.0, 0.7) + rng.normal(0.0, 0.25, size=len(fb))
    se_b = rng.uniform(0.12, 0.45, size=len(fb))
    feat = {"alpha_b": alpha, "se_alpha_b": se_b}

    for mode, sig, na, hsp in [
        ("gh_v1", 0.35, 7, 4.0),
        ("gaussian", 2.0, 31, 4.0),
        ("student_t", 0.35, 31, 4.0),
        ("profile", float("inf"), 25, 4.0),
    ]:
        m_old = BayesV2Scalar(51, 35, 3.0, mode, sig, na, hsp)
        m_new = BayesStudentTSRv3(51, 35, 3.0, mode, sig, na, hsp, se_floor=0.15, eb_scale=False)
        p_old = m_old.predict(feat, eta_true=18.0, return_posterior=True)
        p_new = m_new.predict(feat, eta_true=18.0, return_posterior=True)
        assert abs(p_old["eta_hat"] - p_new["eta_hat"]) < 1e-12, mode
        assert abs(p_old["sigma_eta"] - p_new["sigma_eta"]) < 1e-12, mode
        assert abs(p_old["c2_hat"] - p_new["c2_hat"]) < 1e-12, mode
        assert abs(p_old["p_act_1p5"] - p_new["p_act_1p5"]) < 1e-12, mode
        assert np.max(np.abs(p_old["p_eta"] - p_new["p_eta"])) < 1e-13, mode


def test_08_spike_slab_a0_handles_zero_and_large_shift():
    """Spike-and-slab intercept prior normalizes cleanly & recovers eta under large a0=-1.5/s shift."""
    fb = np.array([10.5 + 5.0 * k for k in range(11)], dtype=np.float64)
    mod = BayesStudentTSRv3(91, 41, 3.0, "spike_slab", ss_pi=0.15, ss_spike=0.25, ss_slab=1.50,
                            n_a0=41, a0_half_span=4.0, se_floor=0.15)
    f0 = {"alpha_b": atten_rate_exact(fb, 20.0, 0.0), "se_alpha_b": np.full(11, 0.15)}
    p0 = mod.predict(f0, 20.0, return_posterior=True)
    assert abs(float(np.sum(p0["p_eta"])) - 1.0) < 1e-12
    assert abs(p0["eta_hat"] - 20.0) < 1.5

    f_shift = {"alpha_b": -1.5 + atten_rate_exact(fb, 20.0, 0.0), "se_alpha_b": np.full(11, 0.15)}
    ps = mod.predict(f_shift, 20.0)
    assert abs(ps["a0_hat"] - (-1.5)) < 0.35
    assert abs(ps["eta_hat"] - 20.0) < 3.0


def test_09_ramp75_92_gate_and_2d_se_floor_scaling():
    """Ramp75_92 mutes <=0.75, full >=0.92, linear inside; 2D se_floor=0 respects small se_b & EB inflates notches."""
    base = {"eta_hat": 10.0, "sigma_eta": 2.0, "c2_hat": 0.6, "sigma_c2": 0.2}
    q0, _, _, a0, w0 = apply_null_gate_v3({**base, "p_act_1p5": 0.70}, "Ramp75_92")
    assert not math.isfinite(q0) and a0 is False and w0 == 0.0
    qm, _, _, am, wm = apply_null_gate_v3({**base, "p_act_1p5": 0.835}, "Ramp75_92")
    assert math.isfinite(qm) and abs(wm - 0.5) < 1e-9 and am is False
    q1, _, _, a1, w1 = apply_null_gate_v3({**base, "p_act_1p5": 0.95}, "Ramp75_92")
    assert abs(q1 - 100.0) < 1e-9 and a1 is True and w1 == 1.0

    # 2D RTM scale check: small se_b=0.02 should shrink sigma_eta vs hardcoded floor 0.15
    fb = np.linspace(7.0, 37.0, 11)
    y_clean = 0.2 + atten_rate_exact(fb, 5.0, 0.0)
    ft = {"alpha_b": y_clean, "se_alpha_b": np.full(11, 0.02), "band_centers_hz": fb, "M": 10}
    m_leg = BayesStudentTSRv3(91, 1, 3.0, "gaussian", 2.0, 31, 4.0, band_centers_hz=fb, fixed_c2_zero=True, se_floor=0.15)
    m_v3 = BayesStudentTSRv3(91, 1, 3.0, "gaussian", 2.0, 31, 4.0, band_centers_hz=fb, fixed_c2_zero=True, se_floor=0.0, eb_scale=True)
    assert m_v3.predict(ft)["sigma_eta"] < 0.25 * m_leg.predict(ft)["sigma_eta"]

    # Coherent notch must inflate scale_eb > 2.0 automatically!
    notch = np.array([0.08, -0.09, 0.07, -0.06, 0.10, -0.08, 0.05, -0.07, 0.09, -0.08, 0.06])
    p_notch = m_v3.predict({**ft, "alpha_b": y_clean + notch})
    assert p_notch["scale_eb"] > 2.5
    ph = predict_huber_quad_sr_v3(ft, None, sig_a0_prior=10.0, a0_bound=6.0, se_floor=0.0)
    assert ph["sigma_eta"] < 1.0
    g = compute_2d_calibrated_gate(5.0, 0.4, 0.5, 10, 11, 2, 1.5)
    assert g["se_cal_eta"] == 0.5 and g["df"] == 9 and g["hard95_active_2d"] is True


def test_10_prerun_hashes_match_if_locked():
    """Verify every SHA-256 entry in PRE_RUN_HASHES.txt matches disk byte-for-byte."""
    hf = ROOT / "PRE_RUN_HASHES.txt"
    if not hf.exists():
        pytest.skip("PRE_RUN_HASHES.txt not locked yet")
    lines = [ln.strip() for ln in hf.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 10
    for ln in lines:
        digest, rel = ln.split(None, 1)
        p = (ROOT / rel).resolve()
        assert p.exists(), f"Missing locked file: {rel}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == digest, f"SHA-256 mismatch for {rel}: {h} != {digest}"
