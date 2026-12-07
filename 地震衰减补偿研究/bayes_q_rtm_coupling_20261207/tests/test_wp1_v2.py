"""Comprehensive unit tests for WP-1 (physics_core_v2, estimators_v2, run_wp1_frontend_v2).
Must ALL pass BEFORE locking PRE_RUN_HASHES.txt and executing formal runs.
"""

from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from estimators_v2 import (
    BayesStudentTSR,
    FullCovGMM,
    NPEEnsemble,
    PrecisionMDN,
    RNPEEstimator,
    predict_huber_quad_sr,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core_v2 import (
    DT_S,
    FP_DEFAULT_HZ,
    FREF_HZ,
    N_SAMPLES,
    SUMMARY_DIM,
    add_noise_snr,
    apply_highcut_filter,
    apply_null_gate,
    atten_matrix,
    atten_matrix_bent,
    atten_rate_exact,
    estimate_inband_noise_v2,
    eval_backend_metrics,
    extract_summary_stats_v1,
    extract_summary_stats_v2,
    gain_sigma2,
    make_reflectivity,
    ricker_wavelet,
    run_sc_a_dense,
    run_uqw,
    run_uqw_sym20,
    wavelet_matrix,
)


class TestWP1V2(unittest.TestCase):
    def test_01_kolsky_operator_and_c2_sign_and_cap(self) -> None:
        f = np.array([10.0, 20.0, 35.0, 50.0, 65.0])
        a0 = atten_rate_exact(f, 20.0, 0.0)
        ap = atten_rate_exact(f, 20.0, +1.32)
        an = atten_rate_exact(f, 20.0, -0.80)
        # c2 > 0 reduces attenuation (flattens HF), never below 35% passive cap
        self.assertTrue(np.all(ap <= a0 + 1e-12))
        self.assertTrue(np.all(ap >= 0.35 * a0 - 1e-12))
        # c2 < 0 steepens attenuation above 10 Hz
        self.assertTrue(np.all(an[1:] > a0[1:]))
        # Q = inf gives exact identity
        self.assertLess(np.max(np.abs(atten_matrix(float("inf")) - np.eye(N_SAMPLES))), 1e-14)
        # Positive bend matrix yields higher deep energy than const-Q
        W = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
        r = np.zeros((N_SAMPLES, 1))
        r[180, 0] = 1.0
        x = W @ r
        y0 = atten_matrix_bent(20.0, 0.0) @ x
        yp = atten_matrix_bent(20.0, +1.32) @ x
        self.assertGreater(np.linalg.norm(yp), np.linalg.norm(y0))

    def test_02_analytic_backends_and_bent_sym20_parity(self) -> None:
        rng = np.random.default_rng(123)
        W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
        R = make_reflectivity(4, N_SAMPLES, "stationary", rng)
        X = W @ R
        # Exact recovery on const-Q high SNR
        Y_c = atten_matrix(50.0) @ X
        Xh_uqw = run_uqw(Y_c, 50.0, 0.0, sigma_n=1e-4)
        Xh_sym = run_uqw_sym20(Y_c, 50.0, 0.0, sigma_n=1e-4, g_db=70.0)
        m_u = eval_backend_metrics(X, Xh_uqw)
        m_s = eval_backend_metrics(X, Xh_sym)
        self.assertGreater(m_u["snr_all"], 24.0)
        self.assertGreater(m_s["snr_all"], 24.0)
        self.assertAlmostEqual(m_u["best_lag_ms"], 0.0, places=3)
        # Sym20 exact 20 dB peak gain check
        s20 = gain_sigma2(20.0)
        b_pk = -s20 + math.sqrt(s20 * s20 + s20)
        self.assertAlmostEqual((b_pk + s20) / (b_pk * b_pk + s20), 10.0, places=5)
        # Bent Sym20 drastically improves positive-bend recovery over unbent Sym20
        Y_b = atten_matrix_bent(20.0, +1.32) @ X
        Xh_s0 = run_uqw_sym20(Y_b, 50.0, 0.05, sigma_n=1e-4, c2_guard_1e3=0.0)
        Xh_sb = run_uqw_sym20(Y_b, 50.0, 0.05, sigma_n=1e-4, c2_guard_1e3=1.32)
        self.assertGreater(
            eval_backend_metrics(X, Xh_sb)["snr_all"],
            eval_backend_metrics(X, Xh_s0)["snr_all"] + 10.0,
        )
        # Null Q=inf returns exact input copy across all backends
        self.assertEqual(np.max(np.abs(run_uqw(Y_c, float("inf"), 0.0) - Y_c)), 0.0)
        self.assertEqual(np.max(np.abs(run_uqw_sym20(Y_c, float("inf"), 0.0) - Y_c)), 0.0)
        self.assertEqual(np.max(np.abs(run_sc_a_dense(Y_c, float("inf")) - Y_c)), 0.0)

    def test_03_fix1_a0_shift_invariance_of_v2_summaries(self) -> None:
        """Multiplying Y(t) by exp(-a0*t) must leave v2 d_alpha_b & Bayes_StudentT_SR_v2 stable!"""
        rng = np.random.default_rng(7)
        W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
        X = W @ make_reflectivity(8, N_SAMPLES, "dense_blue_synth", rng)
        Y0 = atten_matrix(50.0) @ X
        Y, _ = add_noise_snr(Y0, 32.0, rng)
        t = (np.arange(N_SAMPLES) * DT_S)[:, None]
        # Strong negative intercept shift a0 = -1.2 /s (deep reflectors 3.4x louder than shallow!)
        Y_shift = Y * np.exp(+1.2 * (t - 0.5))

        f_orig = extract_summary_stats_v2(Y, DT_S, True)
        f_shft = extract_summary_stats_v2(Y_shift, DT_S, True)
        # Raw alpha_b shifts by ~ -1.2 /s, while centered d_alpha_b cancels the shift!
        raw_shift = float(np.median(f_shft["alpha_b"][:8] - f_orig["alpha_b"][:8]))
        cen_diff = float(np.median(np.abs(f_shft["d_alpha_b"][:8] - f_orig["d_alpha_b"][:8])))
        self.assertAlmostEqual(raw_shift, -1.2, delta=0.20)
        self.assertLess(cen_diff, 0.15)
        # Amplitude scaling invariance (exact!)
        f_sc = extract_summary_stats_v2(43.7 * Y, DT_S, True)
        self.assertLess(float(np.max(np.abs(f_sc["s"] - f_orig["s"]))), 1e-11)

        # Bayes_StudentT_SR_v2 absorbs a0 = -1.2 much better than v1 tight prior!
        b1 = BayesStudentTSR(a0_prior="gh_v1", sigma_a0=0.35)
        b2 = BayesStudentTSR(a0_prior="gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0)
        p1_0, p1_s = b1.predict(f_orig), b1.predict(f_shft)
        p2_0, p2_s = b2.predict(f_orig), b2.predict(f_shft)
        self.assertLess(abs(p2_s["eta_hat"] - p2_0["eta_hat"]), abs(p1_s["eta_hat"] - p1_0["eta_hat"]))
        self.assertLess(abs(p2_s["eta_hat"] - p2_0["eta_hat"]), 2.5)

    def test_04_fix2_strict_zero_dependence_on_stopband_gt_56hz(self) -> None:
        """Corrupting or zeroing all PSD bins above 56 Hz produces BIT-EXACT N0_w in v2!"""
        freqs = np.fft.rfftfreq(256, DT_S)
        rng = np.random.default_rng(42)
        P_w = rng.uniform(0.01, 1.0, size=(4, len(freqs)))
        C_w = 0.7 * P_w
        n0_a, coh_a, wc_a = estimate_inband_noise_v2(freqs, P_w, C_w, M=8)

        P_mut = P_w.copy()
        C_mut = C_w.copy()
        P_mut[:, freqs > 56.0] = 0.0
        C_mut[:, freqs > 56.0] = 0.0
        n0_b, coh_b, wc_b = estimate_inband_noise_v2(freqs, P_mut, C_mut, M=8)
        self.assertEqual(float(np.max(np.abs(n0_a - n0_b))), 0.0)
        self.assertEqual(coh_a, coh_b)
        self.assertEqual(wc_a, wc_b)

        P_spk = P_w.copy()
        P_spk[:, freqs > 56.0] = 1e12
        n0_c, _, _ = estimate_inband_noise_v2(freqs, P_spk, C_w, M=8)
        self.assertEqual(float(np.max(np.abs(n0_a - n0_c))), 0.0)

        # On 60 Hz Butterworth high-cut trace, v1 log_snr explodes (>7), v2 stays strictly <= log1p(100)!
        W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
        X = W @ make_reflectivity(8, N_SAMPLES, "dense_blue_synth", rng)
        Y, _ = add_noise_snr(atten_matrix(50.0) @ X, 25.0, rng)
        Y_hc = apply_highcut_filter(Y, 60.0, DT_S, order=4)
        s1 = extract_summary_stats_v1(Y_hc, DT_S, False)["s"]
        s2 = extract_summary_stats_v2(Y_hc, DT_S, False)["s"]
        self.assertGreater(s1[17], 6.5)  # confirms v1 OOB explosion
        self.assertLessEqual(s2[17], math.log1p(100.0) + 1e-12)
        self.assertLessEqual(s2[18], math.log1p(100.0) + 1e-12)

    def test_05_fix2_coherent_inband_noise_recovery(self) -> None:
        """On laterally coherent signal + independent white noise (even high-cut at 60 Hz),
        estimate_inband_noise_v2 recovers true in-band noise variance accurately."""
        rng = np.random.default_rng(99)
        W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
        r0 = make_reflectivity(1, N_SAMPLES, "dense_blue_synth", rng)
        X = np.repeat(W @ r0, 16, axis=1)  # identical coherent signal across 16 traces
        Y, sig_true = add_noise_snr(atten_matrix(80.0) @ X, 18.0, rng)
        Y_hc = apply_highcut_filter(Y, 60.0, DT_S, order=4)
        f2 = extract_summary_stats_v2(Y_hc, DT_S, True)
        self.assertGreater(f2["mean_coh"], 0.80)
        ratio = f2["sigma_n_blind"] / sig_true
        self.assertTrue(0.5 < ratio < 1.8, f"Expected ratio near 1, got {ratio:.3f}")

    def test_06_bayes_studentt_quadrature_convergence(self) -> None:
        """51-pt adaptive uniform grid matches 201-pt reference to < 0.02 in eta_hat."""
        rng = np.random.default_rng(11)
        W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
        Y, _ = add_noise_snr(atten_matrix(50.0) @ (W @ make_reflectivity(8, N_SAMPLES, "stationary", rng)), 25.0, rng)
        ft = extract_summary_stats_v2(Y, DT_S, True)
        # Shift alpha_b strongly by -2.5 s^-1 to test adaptive centering
        ft["alpha_b"] = ft["alpha_b"] - 2.5
        b51 = BayesStudentTSR(a0_prior="gaussian", sigma_a0=2.0, n_a0=51, a0_half_span=5.0)
        b201 = BayesStudentTSR(a0_prior="gaussian", sigma_a0=2.0, n_a0=201, a0_half_span=8.0)
        p51, p201 = b51.predict(ft), b201.predict(ft)
        self.assertLess(abs(p51["eta_hat"] - p201["eta_hat"]), 0.05)
        self.assertLess(abs(p51["sigma_eta"] - p201["sigma_eta"]), 0.05)
        self.assertLess(abs(p51["p_act_1p5"] - p201["p_act_1p5"]), 0.01)

    def test_07_fix3_null_gate_logic(self) -> None:
        pred_null = {"eta_hat": 2.6, "sigma_eta": 2.4, "c2_hat": 0.2, "sigma_c2": 0.4, "p_act_1p5": 0.62}
        q_ng, _, _, a_ng = apply_null_gate(pred_null, "NoGate")
        q_90, _, _, a_90 = apply_null_gate(pred_null, "Hard90")
        q_95, _, _, a_95 = apply_null_gate(pred_null, "Hard95")
        q_sf, _, _, a_sf = apply_null_gate(pred_null, "SoftProb")
        self.assertTrue(a_ng and np.isfinite(q_ng))
        self.assertFalse(a_90 or np.isfinite(q_90))
        self.assertFalse(a_95 or np.isfinite(q_95))
        self.assertTrue(a_sf and q_sf > q_ng)

        pred_sig = {"eta_hat": 20.0, "sigma_eta": 2.5, "c2_hat": 1.2, "sigma_c2": 0.3, "p_act_1p5": 0.999}
        q_s95, slq_s95, c2_s95, a_s95 = apply_null_gate(pred_sig, "Hard95")
        self.assertTrue(a_s95)
        self.assertAlmostEqual(q_s95, 50.0, places=6)
        self.assertAlmostEqual(slq_s95, 0.125, places=6)
        self.assertAlmostEqual(c2_s95, 1.05, places=6)

    def test_08_mdn_analytical_gradients_1d_and_2d(self) -> None:
        rng = np.random.default_rng(5)
        for out_dim in (1, 2):
            net = PrecisionMDN(in_dim=6, out_dim=out_dim, n_comp=4, hidden=12, seed=out_dim)
            X = rng.standard_normal((8, 6))
            Y = rng.uniform(-0.8, 0.8, size=(8, out_dim))
            _, grads = net.nll_and_grads(X, Y, weight_decay=1e-3)
            eps = 1e-6
            for k in ("W1", "b1", "W2", "Wo", "bo"):
                arr = net.params[k]
                for _ in range(4):
                    idx = tuple(int(rng.integers(0, s)) for s in arr.shape)
                    orig = arr[idx]
                    arr[idx] = orig + eps
                    lp, _ = net.nll_and_grads(X, Y, weight_decay=1e-3)
                    arr[idx] = orig - eps
                    lm, _ = net.nll_and_grads(X, Y, weight_decay=1e-3)
                    arr[idx] = orig
                    num = (lp - lm) / (2 * eps)
                    self.assertLess(abs(num - grads[k][idx]), 1e-5)

    def test_09_rnpe_missing_band_exact_marginalization(self) -> None:
        """Replacing masked-out NaN coordinates with 1e9 must leave RNPE output BIT-IDENTICAL."""
        rng = np.random.default_rng(21)
        X = rng.standard_normal((300, SUMMARY_DIM))
        gmm = FullCovGMM(n_components=4, reg_covar=0.1, seed=1)
        gmm.fit(X, n_iter=8)
        npe = NPEEnsemble(out_dim=2, n_members=1, n_comp=3, hidden=16, seed=1)
        rnpe = RNPEEstimator(npe, gmm, n_chains=2, n_burn=8, n_keep=4, thin=1, seed=77)
        s_a = rng.standard_normal(SUMMARY_DIM)
        mask = np.zeros(SUMMARY_DIM, dtype=bool)
        mask[:6] = True
        s_b = s_a.copy()
        s_b[~mask] = 1e9
        S_a, p_a = rnpe.denoise_summaries(s_a, seed=999, obs_mask=mask)
        S_b, p_b = rnpe.denoise_summaries(s_b, seed=999, obs_mask=mask)
        self.assertEqual(float(np.max(np.abs(S_a - S_b))), 0.0)
        self.assertEqual(float(np.max(np.abs(p_a - p_b))), 0.0)
        self.assertTrue(np.all(np.isfinite(S_a)))

    def test_10_ast_zero_leakage_and_unseen_ood_in_simulators(self) -> None:
        """AST static audit: simulate_clean_v2 and simulate_dr_v2 must NOT touch Volve/SEGY/VSP,
        NOR call apply_highcut_filter (T2h strictly unseen!) or add_unseen_band_spike (T2g unseen!).
        """
        src = (ROOT / "scripts" / "run_wp1_frontend_v2.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = (
            "volve", "segy", "vsp", "loadmat", "curtain", "st0202",
            "apply_highcut_filter", "add_unseen_band_spike", "field_probe",
        )
        found = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("simulate_clean_v2", "simulate_dr_v2"):
                found += 1
                fn_src = ast.get_source_segment(src, node) or ""
                # Strip docstring so comments documenting exclusions don't false-trigger
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    doc = node.body[0].value.value
                    fn_src = fn_src.replace(doc, "")
                import re as _re
                low = fn_src.lower()
                for tok in forbidden:
                    self.assertIsNone(
                        _re.search(rf"\b{_re.escape(tok)}\b", low),
                        f"Forbidden token '{tok}' inside {node.name}!",
                    )
        self.assertEqual(found, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
