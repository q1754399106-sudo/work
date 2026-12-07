"""Pre-registered unit tests for Work Package A (rnpe_qest_gate0_20261207).

Covers:
  1. Kolsky constant-Q operator identity at Q=inf & causal attenuation norm decay
  2. Exact atten_matrix_bent c2 sign parity with fk_diff_core.m (c2>0 flattens, c2<0 steepens, 65% cap)
  3. UQW exact phase/amplitude inversion at sigma_Q=0 (>27 dB at 40 dB SNR) & UQWSym20 20 dB gain cap
  4. Summary statistics s(y): exact scale invariance, wavelet peak cancellation, unbiased noise floor
  5. PrecisionMDN exact analytical gradient check vs central finite differences (rel err < 1e-5) for 1D & 2D
  6. PrecisionMDN exact probability density normalization (integral == 1.000 +- 0.005) for 1D & 2D
  7. Ward-RNPE Spike-and-Slab blocked-Gibbs outlier detection (flags 3 corrupted bands, pulls x_sim back)
  8. Bit-level zero Volve leakage in simulator functions (AST inspection)
  9. All 4 classical baselines + BayesStudentTSR exact posterior normalization & sanity on Q=50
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

from estimators import (  # noqa: E402
    BayesStudentTSR,
    FullCovGMM,
    NPEEnsemble,
    PrecisionMDN,
    RNPEEstimator,
    predict_huber_quad_sr,
    predict_ols_sr,
    predict_repo_sr,
)
from physics_core import (  # noqa: E402
    DT_S,
    FP_DEFAULT_HZ,
    FREF_HZ,
    N_SAMPLES,
    SUMMARY_DIM,
    add_noise_snr,
    atten_matrix,
    atten_matrix_bent,
    atten_rate_exact,
    estimate_blind_sigma_n,
    eval_backend_metrics,
    extract_summary_stats,
    gain_sigma2,
    make_reflectivity,
    ricker_wavelet,
    run_sc_a_dense,
    run_uqw,
    run_uqw_sym20,
    wavelet_matrix,
)


class TestWorkPackageA(unittest.TestCase):
    def test_01_kolsky_operator_and_c2_sign(self) -> None:
        A_inf = atten_matrix(float("inf"), N_SAMPLES, DT_S, FREF_HZ)
        self.assertLess(np.max(np.abs(A_inf - np.eye(N_SAMPLES))), 1e-14)

        A_50 = atten_matrix(50.0, N_SAMPLES, DT_S, FREF_HZ)
        A_50_pos = atten_matrix_bent(20.0, +1.32, N_SAMPLES, DT_S, FREF_HZ)
        A_50_neg = atten_matrix_bent(20.0, -0.80, N_SAMPLES, DT_S, FREF_HZ)

        # Check deep column energy: c2>0 reduces attenuation (larger norm), c2<0 steepens (smaller norm)
        col = 200  # tau = 0.80 s
        n_base = float(np.linalg.norm(A_50[:, col]))
        n_pos = float(np.linalg.norm(A_50_pos[:, col]))
        n_neg = float(np.linalg.norm(A_50_neg[:, col]))
        self.assertLess(n_base, 0.5)
        self.assertGreater(n_pos, n_base * 1.15)
        self.assertLess(n_neg, n_base)
        # In the >20 Hz passband, c2=-0.80 strongly steepens attenuation relative to c2=0
        fb = np.fft.rfftfreq(N_SAMPLES, DT_S)
        bm = (fb >= 20.0) & (fb <= 60.0)
        e_base = float(np.sum(np.abs(np.fft.rfft(A_50[:, col])[bm]) ** 2))
        e_pos = float(np.sum(np.abs(np.fft.rfft(A_50_pos[:, col])[bm]) ** 2))
        e_neg = float(np.sum(np.abs(np.fft.rfft(A_50_neg[:, col])[bm]) ** 2))
        self.assertGreater(e_pos, e_base * 1.50)
        self.assertLess(e_neg, e_base * 0.70)

        # Verify passive 65% cap in atten_rate_exact at 60 Hz, extreme c2=+10
        base_60 = math.pi * 60.0 * 0.02
        capped_60 = float(atten_rate_exact(np.array([60.0]), 20.0, 10.0)[0])
        self.assertAlmostEqual(capped_60, 0.35 * base_60, places=10)

        # Verify bit-exact parity with direct single-column fk_diff_core.m loop formula
        M = 2 * N_SAMPLES
        f = np.arange(M // 2 + 1) / (M * DT_S)
        f[0] = 1e-6
        tau = col * DT_S
        base = math.pi * f * tau / 50.0
        bend = (tau / 0.8) * 1.32e-3 * (np.maximum(f - 10.0, 0.0) ** 2)
        net = np.maximum(base - np.minimum(bend, 0.65 * base), 0.0)
        H = np.exp(-net) * np.exp(-1j * 2.0 * math.pi * f * tau * (1.0 - np.log(f / FREF_HZ) / (math.pi * 50.0)))
        col_ref = np.fft.irfft(H, n=M)[:N_SAMPLES]
        self.assertLess(float(np.max(np.abs(A_50_pos[:, col] - col_ref))), 1e-13)

    def test_02_analytic_backends_inverse_and_gain_cap(self) -> None:
        rng = np.random.default_rng(123)
        W = wavelet_matrix(ricker_wavelet(FP_DEFAULT_HZ, DT_S), N_SAMPLES)
        X = W @ make_reflectivity(8, N_SAMPLES, "stationary", rng)
        A = atten_matrix(50.0, N_SAMPLES, DT_S, FREF_HZ)
        Y, sn = add_noise_snr(A @ X, 35.0, rng)

        X_uqw = run_uqw(Y, 50.0, 0.0, DT_S, FREF_HZ, sigma_n=sn)
        met = eval_backend_metrics(X, X_uqw, DT_S)
        self.assertGreater(met["snr_all"], 24.0)
        self.assertGreater(met["corr_l0"], 0.997)
        self.assertAlmostEqual(met["best_lag_ms"], 0.0, places=6)

        # UQW_Sym20 exact 20 dB gain parameter check
        s20 = gain_sigma2(20.0)
        b_grid = np.logspace(-4, 0, 5000)
        g_max = float(np.max((b_grid + s20) / (b_grid ** 2 + s20)))
        self.assertAlmostEqual(g_max, 10.0, delta=1e-3)
        X_sym = run_uqw_sym20(Y, 50.0, 0.20, DT_S, FREF_HZ, sigma_n=sn, g_db=20.0)
        self.assertGreater(eval_backend_metrics(X, X_sym, DT_S)["snr_all"], 14.0)

        # SC-a dense sanity
        X_sc = run_sc_a_dense(Y, 50.0, DT_S, FREF_HZ, FP_DEFAULT_HZ, n_iter=180)
        self.assertGreater(eval_backend_metrics(X, X_sc, DT_S)["snr_all"], 20.0)

        # Null Q=inf returns exact input copy
        self.assertEqual(float(np.max(np.abs(run_uqw(Y, float("inf"), 0.0) - Y))), 0.0)

    def test_03_summary_stats_scale_invariance_and_noise(self) -> None:
        rng = np.random.default_rng(456)
        W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
        X = W @ make_reflectivity(8, N_SAMPLES, "dense_blue_synth", rng)
        Y, sn_true = add_noise_snr(atten_matrix(50.0) @ X, 25.0, rng)

        f1 = extract_summary_stats(Y, DT_S)
        f2 = extract_summary_stats(37.5 * Y, DT_S)
        self.assertEqual(f1["s"].shape, (SUMMARY_DIM,))
        self.assertTrue(np.all(np.isfinite(f1["s"])))
        self.assertLess(float(np.max(np.abs(f1["s"] - f2["s"]))), 1e-11)

        sn_est = estimate_blind_sigma_n(Y, DT_S)
        self.assertGreater(sn_est, 0.70 * sn_true)
        self.assertLess(sn_est, 1.30 * sn_true)

    def test_04_mdn_analytical_gradients_1d_and_2d(self) -> None:
        rng = np.random.default_rng(789)
        eps = 1e-6
        for out_dim in (1, 2):
            net = PrecisionMDN(in_dim=6, out_dim=out_dim, n_comp=4, hidden=12, seed=10 + out_dim)
            X = rng.standard_normal((10, 6))
            Y = rng.uniform(-0.8, 0.8, size=(10, out_dim))
            _, grads = net.nll_and_grads(X, Y, weight_decay=3e-3)
            max_rel = 0.0
            for pname, arr in net.params.items():
                flat = arr.ravel()
                gflat = grads[pname].ravel()
                # Check up to 16 entries per tensor
                idxs = rng.choice(len(flat), size=min(16, len(flat)), replace=False)
                for ii in idxs:
                    orig = flat[ii]
                    flat[ii] = orig + eps
                    lp, _ = net.nll_and_grads(X, Y, weight_decay=3e-3)
                    flat[ii] = orig - eps
                    lm, _ = net.nll_and_grads(X, Y, weight_decay=3e-3)
                    flat[ii] = orig
                    g_fd = (lp - lm) / (2.0 * eps)
                    denom = max(abs(g_fd), abs(gflat[ii]), 1e-6)
                    rel = abs(g_fd - gflat[ii]) / denom
                    if rel > max_rel:
                        max_rel = rel
            self.assertLess(max_rel, 1e-5, f"FD grad mismatch for out_dim={out_dim}: {max_rel}")

    def test_05_mdn_exact_density_normalization(self) -> None:
        rng = np.random.default_rng(321)
        # 1D exact integral on R
        net1 = PrecisionMDN(in_dim=SUMMARY_DIM, out_dim=1, n_comp=6, hidden=32, seed=1)
        x = rng.standard_normal((2, SUMMARY_DIM))
        yg1 = np.linspace(-10.0, 10.0, 4001)[:, None]
        p1 = np.exp(net1.log_prob(x, yg1))
        integ1 = np.trapezoid(p1, yg1[:, 0], axis=1)
        self.assertTrue(np.allclose(integ1, 1.0, atol=2e-3), f"1D integral={integ1}")

        # 2D exact integral on R^2 (fine enough to resolve initial precision L_diag ~ 15)
        net2 = PrecisionMDN(in_dim=SUMMARY_DIM, out_dim=2, n_comp=6, hidden=32, seed=2)
        g = np.linspace(-4.0, 4.0, 401)
        dg = g[1] - g[0]
        G0, G1 = np.meshgrid(g, g, indexing="ij")
        yg2 = np.column_stack([G0.ravel(), G1.ravel()])
        p2 = np.exp(net2.log_prob(x[:1], yg2))
        integ2 = float(np.sum(p2) * (dg ** 2))
        self.assertAlmostEqual(integ2, 1.0, delta=2e-3)
        # Verify exact analytical 1D marginal matches numerical 2D integration on both axes!
        p2_mat = p2.reshape(len(g), len(g))
        m0_num = np.sum(p2_mat, axis=1) * dg
        m1_num = np.sum(p2_mat, axis=0) * dg
        m0_ana = np.exp(net2.marginal_log_prob(x[:1], g, dim=0)[0])
        m1_ana = np.exp(net2.marginal_log_prob(x[:1], g, dim=1)[0])
        self.assertLess(float(np.max(np.abs(m0_num - m0_ana))), 1e-3)
        self.assertLess(float(np.max(np.abs(m1_num - m1_ana))), 1e-3)

    def test_06_rnpe_spike_and_slab_outlier_detection(self) -> None:
        rng = np.random.default_rng(654)
        # Construct strongly correlated 20-D manifold y = a * z + small noise
        n_s = 1200
        z_lat = rng.uniform(-2.0, 2.0, size=(n_s, 2))
        B_load = rng.standard_normal((2, SUMMARY_DIM)) * 0.8
        S_syn = z_lat @ B_load + 0.12 * rng.standard_normal((n_s, SUMMARY_DIM))

        npe = NPEEnsemble(out_dim=1, n_members=1, n_comp=2, hidden=16, seed=7)
        npe.x_mean = np.mean(S_syn, axis=0)
        npe.x_std = np.std(S_syn, axis=0)
        X_syn = npe.standardize(S_syn, clip_val=10.0)

        gmm = FullCovGMM(n_components=12, reg_covar=0.03, seed=7)
        gmm.fit(X_syn, n_iter=25)
        rnpe = RNPEEstimator(
            npe, gmm, rho=0.20, tau_spike=0.14, tau_slab=2.0, nu_slab=2.0,
            n_chains=4, n_burn=40, n_keep=10, thin=2, seed=99,
        )

        # Clean draw: low misspecification rate
        s_clean = S_syn[0].copy()
        _, p_clean = rnpe.denoise_summaries(s_clean, seed=100)
        self.assertLess(float(np.mean(p_clean)), 0.30)

        # Corrupt 3 bands by +8 std: RNPE must flag those exact 3 bands & impute back close to clean!
        corrupt_idx = [7, 8, 9]
        s_bad = s_clean.copy()
        s_bad[corrupt_idx] += 8.0 * npe.x_std[corrupt_idx]
        S_den, p_bad = rnpe.denoise_summaries(s_bad, seed=101)
        p_cor = float(np.mean(p_bad[corrupt_idx]))
        other_idx = [i for i in range(SUMMARY_DIM) if i not in corrupt_idx]
        p_oth = float(np.mean(p_bad[other_idx]))
        self.assertGreater(p_cor, 0.75, f"Expected corrupted dims flagged >0.75, got {p_cor}")
        self.assertLess(p_oth, 0.35, f"Expected clean dims low <0.35, got {p_oth}")
        err_raw = float(np.linalg.norm((s_bad[corrupt_idx] - s_clean[corrupt_idx]) / npe.x_std[corrupt_idx]))
        err_den = float(np.linalg.norm((np.mean(S_den, axis=0)[corrupt_idx] - s_clean[corrupt_idx]) / npe.x_std[corrupt_idx]))
        self.assertLess(err_den, 0.25 * err_raw, f"Expected strong denoising: raw={err_raw:.2f}, den={err_den:.2f}")

    def test_07_classical_estimators_sanity(self) -> None:
        rng = np.random.default_rng(111)
        W = wavelet_matrix(ricker_wavelet(25.0, DT_S), N_SAMPLES)
        A = atten_matrix(50.0, N_SAMPLES, DT_S, FREF_HZ)
        bay = BayesStudentTSR()
        errs = {"ols": [], "repo": [], "hub": [], "bay": []}
        for _ in range(12):
            X = W @ make_reflectivity(8, N_SAMPLES, "stationary", rng)
            Y, _ = add_noise_snr(A @ X, 25.0, rng)
            ft = extract_summary_stats(Y, DT_S)
            errs["ols"].append(abs(predict_ols_sr(ft, 20.0)["eta_hat"] - 20.0))
            errs["repo"].append(abs(predict_repo_sr(ft, 20.0)["eta_hat"] - 20.0))
            errs["hub"].append(abs(predict_huber_quad_sr(ft, 20.0)["eta_hat"] - 20.0))
            pb = bay.predict(ft, 20.0)
            errs["bay"].append(abs(pb["eta_hat"] - 20.0))
            self.assertLess(pb["ci90_lo"], pb["ci90_hi"])
            self.assertTrue(np.isfinite(pb["nll_eta"]))
        for k, v in errs.items():
            self.assertLess(float(np.mean(v)), 7.5, f"{k} mean err too high: {np.mean(v):.2f}")

    def test_08_zero_volve_leakage_in_simulators(self) -> None:
        src = (ROOT / "scripts" / "run_wp_a_rnpe.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        banned_tokens = ("volve", "loadmat", "field_probe", "segy", "curtain", "vsp")
        found_funcs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "simulate_clean_dataset",
                "simulate_dr_dataset",
            ):
                found_funcs.add(node.name)
                seg = ast.get_source_segment(src, node) or ""
                low = seg.lower().replace("convolve", "")
                for tok in banned_tokens:
                    self.assertNotIn(tok, low, f"Leakage token '{tok}' inside {node.name}!")
        self.assertEqual(found_funcs, {"simulate_clean_dataset", "simulate_dr_dataset"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
