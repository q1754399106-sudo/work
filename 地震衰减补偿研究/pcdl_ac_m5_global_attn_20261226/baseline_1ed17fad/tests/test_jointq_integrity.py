"""G0 Pre-Run Integrity, Physics Accuracy, Parameter Parity, Zero-Leakage & Attention Unit Tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines_jointq import aci_2d_varq_unsupervised, estimate_q_specratio_2d
from datasets_multisurvey import Q_ARCHETYPES, SURVEY_FAMILIES, load_config, synthesize_section
from models_jointq import BETA_MAX, BETA_MIN, build_model, count_parameters
from physics_jointq import (
    apply_gsls_2d,
    apply_wang_2d,
    build_attenuation_matrix,
    compute_multiband_features_torch,
    ricker_wavelet,
)
from train_jointq import compute_joint_loss


def test_wang_2d_matches_exact_columnwise_matrix():
    """Verify vectorized apply_wang_2d matches explicit column-by-column build_attenuation_matrix (<1e-6)."""
    rng = np.random.default_rng(12345)
    nt, nx, dt = 128, 16, 0.004
    w = ricker_wavelet(28.0, dt)
    refl = rng.normal(0.0, 0.1, size=(nt, nx))
    D_sta = np.stack([np.convolve(refl[:, j], w, mode="same") for j in range(nx)], axis=1)

    t = np.linspace(0.0, 1.0, nt)[:, None]
    x = np.linspace(0.0, 1.0, nx)[None, :]
    Q_field = 35.0 + 60.0 * t + 15.0 * np.sin(np.pi * x)

    Y_fast = apply_wang_2d(D_sta, Q_field, dt=dt, f_ref=125.0)
    Y_ref = np.empty_like(D_sta)
    for j in range(nx):
        Lj = build_attenuation_matrix(nt=nt, dt=dt, q_profile=Q_field[:, j], f_ref=125.0)
        Y_ref[:, j] = Lj @ D_sta[:, j]

    max_err = float(np.max(np.abs(Y_fast - Y_ref)))
    assert max_err < 1e-6, f"apply_wang_2d mismatch: max_err={max_err}"


def test_gsls_zic_operator_diverges_from_wang():
    """Verify 3-mechanism GSLS viscoelastic ZIC forward model meaningfully differs from Wang power-law (>=12%)."""
    rng = np.random.default_rng(54321)
    nt, nx, dt = 256, 32, 0.004
    w = ricker_wavelet(30.0, dt)
    refl = rng.normal(0.0, 0.1, size=(nt, nx))
    D_sta = np.stack([np.convolve(refl[:, j], w, mode="same") for j in range(nx)], axis=1)
    Q_field = np.full((nt, nx), 40.0, dtype=np.float64)

    Y_wang = apply_wang_2d(D_sta, Q_field, dt=dt, f_ref=125.0)
    Y_gsls, diag = apply_gsls_2d(D_sta, Q_field, dt=dt, relax_freqs_hz=(5.0, 22.0, 85.0), f_ref_hz=250.0)
    rel_diff = float(np.linalg.norm(Y_gsls - Y_wang) / max(float(np.linalg.norm(Y_gsls)), 1e-12))
    assert rel_diff >= 0.12, f"GSLS vs Wang mismatch too small for ZIC: {rel_diff:.4f}"
    assert 20.0 <= diag["q_gsls_10_80_mean"] <= 80.0


def test_strict_parameter_parity_and_arbitrary_shapes():
    """Enforce all 4 neural architectures are within target_params +/- tol_frac and run on arbitrary (nt, nx)."""
    cfg = load_config()
    target = int(cfg["models"]["target_params"])  # type: ignore[index]
    tol = float(cfg["models"]["param_tol_frac"])  # type: ignore[index]
    archs = list(cfg["models"]["architectures"])  # type: ignore[index]

    param_counts = {}
    for name in archs:
        m = build_model(name, in_ch=8, dt=0.004)
        n = count_parameters(m)
        param_counts[name] = n
        rel = abs(n - target) / float(target)
        assert rel <= tol, f"{name} param count {n} deviates {rel*100:.2f}% from {target} (tol {tol*100:.1f}%)"

        # Forward pass on standard (256, 128) AND non-divisible Volve curtain shape (451, 132)
        for nt, nx in ((256, 128), (451, 132)):
            y = torch.randn(1, nt, nx)
            x_in = compute_multiband_features_torch(y, dt=0.004, include_spectral=True)
            assert x_in.shape == (1, 8, nt, nx)
            out = m(x_in, return_attn=True)
            assert out["d_hat"].shape == (1, nt, nx)
            assert out["beta_hat"].shape == (1, nt, nx)
            assert out["tstar_hat"].shape == (1, nt, nx)
            assert torch.isfinite(out["d_hat"]).all()
            assert float(out["beta_hat"].min()) >= BETA_MIN - 1e-5
            assert float(out["beta_hat"].max()) <= BETA_MAX + 1e-5

            # Transformer models must export finite, normalized global attention maps with non-trivial long-range mass
            if name in ("M3_PureGlobalViT", "M4_HybridConvTrans"):
                amaps = out["attn_maps"]
                assert len(amaps) == 4
                aw0 = amaps[0]  # (1, H, N, N)
                assert torch.isfinite(aw0).all()
                row_sums = aw0.sum(dim=-1)
                assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)
                # Non-collapsed entropy check
                ent = -(aw0 * torch.log(aw0.clamp_min(1e-9))).sum(dim=-1).mean().item()
                assert ent > 1.0, f"{name} attention collapsed (entropy={ent})"


def test_gradient_flow_and_balanced_multitask_loss():
    """Verify backward gradients flow cleanly to both heads and backbone parameters without NaNs."""
    cfg = load_config()
    lw = cfg["training"]["loss_weights"]  # type: ignore[index]
    for name in cfg["models"]["architectures"]:  # type: ignore[index]
        m = build_model(name, in_ch=8, dt=0.004)
        y = torch.randn(2, 64, 32)
        d = torch.randn(2, 64, 32)
        b = torch.full((2, 64, 32), 2.0)
        ts = torch.linspace(0.0, 0.02, 64).view(1, 64, 1).expand(2, 64, 32)
        x_in = compute_multiband_features_torch(y, dt=0.004, include_spectral=True)
        out = m(x_in)
        loss, comps = compute_joint_loss(out, d, b, ts, loss_weights=lw, task_mode="joint")
        assert np.isfinite(comps["total"])
        loss.backward()
        n_nonzero = sum(1 for p in m.parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0.0)
        assert n_nonzero >= 0.85 * len(list(m.parameters())), f"{name} has dead parameters in backward pass"


def test_disjoint_seeds_and_classical_baseline_sanity():
    """Verify split seeds are strictly distinct and classical SpecRatio + ACI2D executes cleanly."""
    cfg = load_config()
    sp = cfg["dataset_splits"]  # type: ignore[index]
    seeds = [sp["train_seed"], sp["val_seed"], sp["test_id_seed"], sp["test_ood_seed"], sp["test_zic_seed"]]
    assert len(seeds) == len(set(seeds)), f"Duplicate dataset split seeds detected: {seeds}"

    rng = np.random.default_rng(777)
    sample = synthesize_section(
        SURVEY_FAMILIES[0], Q_ARCHETYPES[1], "colored_corr", 10.0, 256, 128, 0.004, 125.0, rng
    )
    beta_lsr, tstar_lsr = estimate_q_specratio_2d(sample["D_obs"], dt=0.004)
    assert beta_lsr.shape == (256, 128) and np.all(np.isfinite(beta_lsr))
    pred_aci, diag = aci_2d_varq_unsupervised(sample["D_obs"], 100.0 / beta_lsr, dt=0.004, f_ref=125.0, n_blocks=4, maxiter=25)
    assert pred_aci.shape == (256, 128) and np.all(np.isfinite(pred_aci))
    assert diag["mu_1d"] > 0.0
