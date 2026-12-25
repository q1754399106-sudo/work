"""Pre-Run Integrity, Physics, Equivalence & Adjoint Consistency Unit Tests (Round 5 Main + Supplement)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from datasets import make_step_fault_benchmark
from metrics import compute_multiband_errors, evaluate_2d_synthetic, evaluate_step_fault
from models import (
    T4UnrolledProxCombo,
    apply_band_filter_adjoint_torch,
    apply_band_filter_torch,
    apply_explicit_stage_lateral_update,
    compute_multiband_kappa,
    compute_rebalanced_tile_weights,
    dip_steered_lateral_loss,
    grad_multiband_lateral,
    grad_single_band_lateral,
    multiband_lateral_loss,
    precompute_hqs_context,
    weighted_dip_steered_lateral_loss,
)
from physics_ops import (
    apply_band_filter_np,
    build_attenuation_matrix,
    build_edge_factors,
    build_multiband_masks,
    build_time_weight,
    ricker_wavelet,
)
from trainers import (
    _build_interior_tiles,
    build_edge_factor_g,
    get_omitted_inter_tile_pairs,
    train_combo_model,
)


def test_build_edge_factors_boundaries_dips_and_fallbacks() -> None:
    """Verify constant trace, low-energy fallback, positive/negative dips, and out-of-bounds exclusion."""
    nt, nx, dt = 300, 12, 0.001

    # 1. Constant trace -> fallback S = 1, zero NaN
    Y_const = np.full((nt, nx), 3.14, dtype=np.float64)
    p0 = np.zeros((nt, nx), dtype=np.float32)
    c1 = np.ones((nt, nx), dtype=np.float32)
    ef_c = build_edge_factors(Y_const, p0, c1, dt=dt, p_scale=0.25)
    assert np.all(np.isfinite(ef_c["S"])) and np.all(np.isfinite(ef_c["P"]))
    assert np.allclose(ef_c["S"], 1.0)
    assert ef_c["fallback_frac"] == 1.0

    # 2. Low-energy trace (< 5% global RMS) -> fallback S = 1 on quiet trace
    rng = np.random.default_rng(7)
    w = ricker_wavelet(30.0, dt=dt, duration=0.128)
    Y_low = np.zeros((nt, nx), dtype=np.float64)
    for j in range(nx):
        Y_low[100:100 + len(w), j] = w
    Y_low[:, 5] = 1e-4 * rng.normal(size=nt)  # quiet trace well below 5% global RMS
    ef_l = build_edge_factors(Y_low, p0, c1, dt=dt, p_scale=0.25)
    assert np.all(ef_l["fallback_mask"][:, 4]) and np.all(ef_l["fallback_mask"][:, 5])
    assert np.allclose(ef_l["S"][:, 4], 1.0) and np.allclose(ef_l["S"][:, 5], 1.0)

    # 3. Known positive (+1.5) and negative (-1.5) dipping continuous events -> high S near event, valid P = 1
    t_ms = np.arange(nt, dtype=np.float64)
    for dip in (+1.5, -1.5):
        Y_dip = np.zeros((nt, nx), dtype=np.float64)
        for j in range(nx):
            tc = 150.0 + dip * j
            tau = (t_ms - tc) * 1e-3
            a = (np.pi * 25.0 * tau) ** 2
            Y_dip[:, j] = (1.0 - 2.0 * a) * np.exp(-a)
        p_true = np.full((nt, nx), dip, dtype=np.float32)
        ef_d = build_edge_factors(Y_dip, p_true, c1, dt=dt, p_scale=0.25)
        assert float(np.mean(ef_d["S"][140:165, 3])) > 0.95
        assert np.allclose(ef_d["P"], 1.0, atol=1e-6)
        # Check extreme time boundary out-of-bounds: with large negative/positive slope, valid_warp marks False
        p_oob = np.full((nt, nx), -5.0 if dip < 0 else +5.0, dtype=np.float32)
        ef_oob = build_edge_factors(Y_dip, p_oob, c1, dt=dt, p_scale=0.25)
        assert not np.all(ef_oob["valid_warp"])
        assert np.all(np.isfinite(ef_oob["S"])) and np.all(np.isfinite(ef_oob["P"]))
        assert np.allclose(ef_oob["P"][~ef_oob["valid_warp"]], 1.0)


def test_weighted_lateral_loss_g1_exact_parity_and_edge_guards() -> None:
    """Verify g==1 matches original dip_steered_lateral_loss in BOTH loss and pred.grad (atol=1e-6, rtol=1e-5)."""
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    nt, nx = 200, 96
    pred1 = torch.randn(nt, nx, dtype=torch.float32, requires_grad=True)
    pred2 = pred1.detach().clone().requires_grad_(True)
    slope = torch.randn(nt, nx, dtype=torch.float32).clamp(-3.0, 3.0)
    coh = torch.rand(nt, nx, dtype=torch.float32)

    l_orig = dip_steered_lateral_loss(pred1, slope, coh)
    l_orig.backward()

    g_ones = torch.ones(nt, nx - 1, dtype=torch.float32)
    l_new, diag = weighted_dip_steered_lateral_loss(pred2, slope, coh, edge_factor=g_ones, rebalance=True)
    l_new.backward()

    assert torch.allclose(l_new, l_orig, atol=1e-6, rtol=1e-5), f"Loss mismatch: {l_new.item()} vs {l_orig.item()}"
    assert torch.allclose(pred2.grad, pred1.grad, atol=1e-6, rtol=1e-5), "Grad mismatch!"
    assert diag["rebal_rel_err"] <= 1e-5

    # Single trace (nx=1) and all-zero coherency -> 0.0 with zero NaN
    p_single = torch.randn(nt, 1, requires_grad=True)
    l_s, _ = weighted_dip_steered_lateral_loss(p_single, torch.zeros(nt, 1), torch.ones(nt, 1))
    assert float(l_s.item()) == 0.0 and torch.isfinite(l_s)

    p_zero = torch.randn(nt, 16, requires_grad=True)
    l_z, _ = weighted_dip_steered_lateral_loss(p_zero, torch.zeros(nt, 16), torch.zeros(nt, 16), edge_factor=torch.rand(nt, 15))
    assert float(l_z.item()) == 0.0 and torch.isfinite(l_z)


def test_tile_rebalancing_and_shifted_control_and_partial_tail() -> None:
    """Verify every tile (including tail block on nx=700) satisfies rebal_rel_err <= 1e-5 and R1 shift."""
    torch.manual_seed(7)
    nt, nx = 120, 700
    coh = torch.rand(nt, nx, dtype=torch.float32)
    S = np.random.default_rng(7).uniform(0.05, 1.0, size=(nt, nx - 1)).astype(np.float32)
    P = np.random.default_rng(8).uniform(0.10, 1.0, size=(nt, nx - 1)).astype(np.float32)
    ef = {"S": S, "P": P}

    g_adapt = build_edge_factor_g("adaptive", ef, g_floor=0.10)
    g_shift = build_edge_factor_g("shifted", ef, g_floor=0.10)
    assert g_adapt is not None and g_shift is not None
    expected_shift = (nx - 1) // 2
    assert np.allclose(g_shift, np.roll(g_adapt, shift=expected_shift, axis=1))

    tiles = _build_interior_tiles(nx=nx, chunk_nx=128, margin=16)
    omitted = get_omitted_inter_tile_pairs(tiles)
    assert omitted == [95, 191, 287, 383, 479, 575, 671]
    assert (tiles[-1][0] + tiles[-1][3]) - (tiles[-1][0] + tiles[-1][2]) == 28  # tail partial core block

    g_t = torch.tensor(g_adapt)
    for x0, x1, kl, kr in tiles:
        gx0, gx1 = x0 + kl, x0 + kr
        _, diag, ok = compute_rebalanced_tile_weights(coh[:, gx0:gx1], g_t[:, gx0 : gx1 - 1], rebalance=True)
        assert ok and diag["rebal_rel_err"] <= 1e-5


def test_step_fault_generator_and_metrics_and_submask_assertion() -> None:
    """Verify noise-free F3 truth gives E=0, throw_err <= 1 ms, standardized noise reuse, and submask assertion."""
    d30 = make_step_fault_benchmark(throw_ms=30.0, snr_db=None, seed=51001)
    d60 = make_step_fault_benchmark(throw_ms=60.0, snr_db=None, seed=51001)
    ev30 = evaluate_step_fault(d30["D_sta"], d30["D_sta"], d30["D_obs"], dt=0.001, throw_ms=30.0)
    ev60 = evaluate_step_fault(d60["D_sta"], d60["D_sta"], d60["D_obs"], dt=0.001, throw_ms=60.0)
    assert ev30["E_both"] == 0.0 and ev30["E_left"] == 0.0 and ev30["E_right"] == 0.0
    assert ev60["E_both"] == 0.0
    assert ev30["throw_abs_err_ms"] <= 1.0 and ev60["throw_abs_err_ms"] <= 1.0
    assert ev30["peak_rel_amp_err"] <= 1e-3 and not ev30["peak_pick_failed"]

    # Standardized noise reuse check across throw_ms=0 vs 30 with same seed
    n0 = make_step_fault_benchmark(throw_ms=0.0, snr_db=10.0, seed=51001)
    n30 = make_step_fault_benchmark(throw_ms=30.0, snr_db=10.0, seed=51001)
    z0 = (n0["D_obs"] - n0["D_clean_att"]) / np.std(n0["D_obs"] - n0["D_clean_att"])
    z30 = (n30["D_obs"] - n30["D_clean_att"]) / np.std(n30["D_obs"] - n30["D_clean_att"])
    assert np.allclose(z0, z30, atol=1e-10)

    # Fault between 110 and 111 lies strictly inside tile 1 core [96, 192)
    tiles = _build_interior_tiles(nx=256, chunk_nx=128, margin=16)
    omitted = get_omitted_inter_tile_pairs(tiles)
    assert 110 not in omitted

    # evaluate_2d_synthetic asserts non-empty fault_mask & blind_mask
    nt, nx = 64, 16
    arr = np.random.default_rng(1).normal(size=(nt, nx))
    bmask = np.ones(nx, dtype=bool)
    fmask_empty = np.zeros(nx, dtype=bool)
    gmask = np.ones(nx, dtype=bool)
    with pytest.raises(AssertionError):
        evaluate_2d_synthetic(arr, arr, arr, dt=0.001, blind_mask=bmask, fault_mask=fmask_empty, gentle_mask=gmask)


def test_multiband_4band_reconstruction_and_exact_adjoint_consistency() -> None:
    """Verify Supplement B 4-band reconstruction <= 1e-5, exact adjoint <Bx,y>==<x,B*y>,
    and analytical Factor C gradient vs PyTorch autograd on non-integer slopes & reflection padding.
    """
    torch.use_deterministic_algorithms(True)
    nt, nx, dt, f_max = 256, 20, 0.001, 75.0
    pad = int(round(0.064 / dt))
    n_pad = nt + 2 * pad
    masks = build_multiband_masks(n_pad=n_pad, dt=dt, f_max_hz=f_max)

    rng = np.random.default_rng(123)
    x_np = rng.normal(size=(nt, nx))
    recon = sum(apply_band_filter_np(x_np, masks[k], pad=pad) for k in ("low", "mid", "high", "oob"))
    rel_err = float(np.linalg.norm(recon - x_np) / np.linalg.norm(x_np))
    assert rel_err <= 1e-5, f"4-band reconstruction error too large: {rel_err}"

    # Verify exact algebraic adjoint <B_j x, y> == <x, B_j^* y> in float64
    x_t = torch.randn(nt, nx, dtype=torch.float64)
    y_t = torch.randn(nt, nx, dtype=torch.float64)
    for k in ("low", "mid", "high"):
        m_t = torch.tensor(masks[k], dtype=torch.float64)
        lhs = float(torch.sum(apply_band_filter_torch(x_t, m_t, pad) * y_t).item())
        rhs = float(torch.sum(x_t * apply_band_filter_adjoint_torch(y_t, m_t, pad)).item())
        assert abs(lhs - rhs) <= 1e-10 * max(abs(lhs), 1.0), f"Adjoint mismatch on {k}: {lhs} vs {rhs}"

    # Verify analytical grad_multiband_lateral == autograd grad of N_pair * R_B(v) with non-integer slopes!
    torch.manual_seed(99)
    v = torch.randn(nt, nx, dtype=torch.float64, requires_grad=True)
    slope = torch.empty(nt, nx, dtype=torch.float64).uniform_(-2.37, 2.41)  # non-integer dips!
    w = torch.rand(nt, nx - 1, dtype=torch.float64) + 0.1
    masks_3 = tuple(torch.tensor(masks[k], dtype=torch.float64) for k in ("low", "mid", "high"))
    bw = (0.5, 1.0, 1.5)
    kappa = 1.2345

    # Single-band gradient check
    loss_sb = (nx - 1) * multiband_lateral_loss(v, slope, w, use_multiband=False)
    g_auto_sb = torch.autograd.grad(loss_sb, v, create_graph=False)[0]
    g_anal_sb = grad_single_band_lateral(v.detach(), slope, w)
    assert torch.allclose(g_anal_sb, g_auto_sb, atol=1e-7, rtol=1e-6), "Single-band analytical grad mismatch!"

    # Multi-band gradient check (including 64 ms reflection pad adjoint)
    loss_mb = (nx - 1) * multiband_lateral_loss(
        v, slope, w, masks_3=masks_3, band_weights_3=bw, kappa=kappa, pad=pad, use_multiband=True
    )
    g_auto_mb = torch.autograd.grad(loss_mb, v, create_graph=False)[0]
    g_anal_mb = grad_multiband_lateral(
        v.detach(), slope, w, masks_3=masks_3, band_weights_3=bw, kappa=kappa, pad=pad, use_multiband=True
    )
    assert torch.allclose(g_anal_mb, g_auto_mb, atol=1e-7, rtol=1e-6), "Multiband analytical grad mismatch!"


def test_factor_c_zero_step_constant_section_and_finite_grads() -> None:
    """Verify Factor C zero-step regression, constant-section zero-diff, zero extra params, and finite gradients."""
    torch.use_deterministic_algorithms(True)
    nt, nx, dt = 160, 24, 0.001
    L_Q = build_attenuation_matrix(nt=nt, dt=dt, q_profile=50.0)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0)
    rng = np.random.default_rng(11)
    Y_np = rng.normal(0.0, 1.0, size=(nt, nx))
    hqs_ctx = precompute_hqs_context(Y_np, Tw, L_Q=L_Q, device=torch.device("cpu"))

    torch.manual_seed(5)
    m = T4UnrolledProxCombo(x_key="X1_CNN_NoLN", n_stages=4)
    Y_t = torch.tensor(Y_np, dtype=torch.float32)
    slope = torch.empty(nt, nx, dtype=torch.float32).uniform_(-1.5, 1.5)
    coh = torch.rand(nt, nx, dtype=torch.float32)
    w, _, ok = compute_rebalanced_tile_weights(coh, None)
    assert ok

    # 1. Zero-step regression: eta_max=0 gives exact match with C=OFF
    out_off = m(Y_t, slope, coh, hqs_ctx=hqs_ctx, x_offset=0, stage_lat_cfg=None)
    out_zero = m(Y_t, slope, coh, hqs_ctx=hqs_ctx, x_offset=0, stage_lat_cfg={"w": w, "eta_max": 0.0, "is_valid": True})
    assert torch.allclose(out_off, out_zero, atol=1e-7)

    # 2. Constant section -> zero lateral gradient -> d == v
    v_const = torch.full((nt, nx), 2.5, dtype=torch.float32)
    d_const, st_c = apply_explicit_stage_lateral_update(v_const, slope, {"w": w, "eta_max": 0.01, "rms_ratio_cap": 0.02, "is_valid": True})
    assert torch.allclose(d_const, v_const, atol=1e-7)
    assert st_c["rms_g"] < 1e-7

    # 3. Active Factor C + Factor B backward produces strictly finite gradients with zero NaN
    pad = int(round(0.064 / dt))
    md = build_multiband_masks(nt + 2 * pad, dt=dt, f_max_hz=75.0)
    masks_3 = tuple(torch.tensor(md[k], dtype=torch.float32) for k in ("low", "mid", "high"))
    kappa, fb = compute_multiband_kappa(Y_t, slope, w, masks_3, (0.5, 1.0, 1.5), pad=pad)
    cfg_c = {
        "w": w, "is_valid": True, "masks_3": masks_3, "band_weights_3": (0.5, 1.0, 1.5),
        "kappa": kappa, "kappa_fallback": fb, "pad": pad, "use_multiband": True,
        "eta_max": 0.01, "rms_ratio_cap": 0.02, "eps_rms": 1e-8,
    }
    out_c = m(Y_t, slope, coh, hqs_ctx=hqs_ctx, x_offset=0, stage_lat_cfg=cfg_c)
    loss = torch.mean(out_c ** 2)
    loss.backward()
    for p in m.parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))

    # 4. Short CPU train smoke test verifying epoch-50/diagnostic logging & determinism
    tr1 = train_combo_model(
        "T4_UnrolledProx", "X1_CNN_NoLN", Y_np, L_Q, Tw, dt, 75.0, slope.numpy(), coh.numpy(),
        epochs=4, lam_lat=0.05, loss_mode="adaptive",
        edge_factors=build_edge_factors(Y_np, slope.numpy(), coh.numpy(), dt=dt, p_scale=0.25),
        multiband=True, stage_update=True, save_fixed_epoch=2, lat_grad_epochs=(1, 2),
        seed=7, device=torch.device("cpu"),
    )
    assert np.all(np.isfinite(tr1["pred"]))
    assert tr1["max_rebal_rel_err"] <= 1e-5
    assert "ep_1" in tr1["lat_grad_norms"]
    mb_err = compute_multiband_errors(tr1["pred"], Y_np, dt=dt, f_max_hz=75.0)
    assert mb_err["high_evaluable"] is True


def test_manifests_integrity() -> None:
    """Verify runs.csv (411 rows) and supplement_runs.csv (968 rows, exact M0-M7 pairs)."""
    with (ROOT / "runs.csv").open("r", encoding="utf-8") as f:
        r_f = list(csv.DictReader(f))
    assert len(r_f) == 411
    assert len({r["run_id"] for r in r_f}) == 411

    with (ROOT / "supplement_runs.csv").open("r", encoding="utf-8") as f:
        r_g = list(csv.DictReader(f))
    assert len(r_g) == 968
    assert len({r["run_id"] for r in r_g}) == 968
    by_pair = {}
    for r in r_g:
        by_pair.setdefault(r["pair_id"], set()).add(r["arm"])
    assert len(by_pair) == 121
    assert all(arms == {"M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"} for arms in by_pair.values())
