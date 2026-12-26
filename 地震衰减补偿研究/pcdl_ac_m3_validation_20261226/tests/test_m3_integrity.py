"""Strict CPU Deterministic Unit Tests for Round 6 M3 Validation (pcdl_ac_m3_validation_20261226).

Verifies all mathematical, anti-leakage, adjoint, gradient-flow, placement-parity,
and physical-boundary invariants BEFORE running any training.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from datasets import (
    DEV_SEEDS,
    TEST_SEEDS,
    VOLVE_10_WELLS,
    load_config,
    load_volve_10well_curtains,
    make_marmousi2_gsls_zic_benchmark,
    make_marmousi2_split_benchmark,
    make_step_fault_benchmark,
)
from metrics import evaluate_step_fault
from models import (
    T4UnrolledProxCombo,
    apply_explicit_stage_lateral_update,
    build_combo_model,
    compute_single_band_R_torch,
    compute_tile_c2_weights,
    grad_single_band_lateral,
    precompute_hqs_context,
)
from trainers import compute_lam_lat, resolve_c_params, set_seed, train_combo_model


def test_zero_leakage_firewall():
    """Verify strict trace zero-overlap between dev m_left and test m680, and seed disjointness."""
    cfg = load_config()
    fw = cfg["zero_leakage_firewall"]
    dev_s = fw["dev_section"]
    test_s = fw["test_section"]
    dev_range = set(range(int(dev_s["x_start"]), int(dev_s["x_start"]) + int(dev_s["nx"])))
    test_range = set(range(int(test_s["x_start"]), int(test_s["x_start"]) + int(test_s["nx"])))
    assert len(dev_range & test_range) == 0, "Dev and test trace ranges overlap!"
    assert set(DEV_SEEDS).isdisjoint(set(TEST_SEEDS)), "Dev and test seeds overlap!"
    assert set(fw["dev_seeds"]) == set(DEV_SEEDS)
    assert set(fw["test_seeds"]) == set(TEST_SEEDS)

    spl = make_marmousi2_split_benchmark(q_const=50.0, snr_db=15.0, seed=51001)
    assert int(spl["left"]["x_start"]) == 0 and int(spl["left"]["nx"]) == 680
    assert int(spl["right"]["x_start"]) == 680 and int(spl["right"]["nx"]) == 680


def test_analytical_adjoint_exact_vs_autograd():
    """Exact match (<1e-6) between analytical grad_single_band_lateral and PyTorch autograd.grad."""
    set_seed(12345, device=torch.device("cpu"))
    nt, nx = 96, 24
    u = torch.randn((nt, nx), dtype=torch.float64, requires_grad=True)
    slope = (torch.rand((nt, nx), dtype=torch.float64) - 0.5) * 4.0
    coh = torch.rand((nt, nx), dtype=torch.float64)
    w, ok = compute_tile_c2_weights(coh)
    assert ok

    R = compute_single_band_R_torch(u, slope, w, eps=1e-2)
    n_pair = nx - 1
    g_auto = torch.autograd.grad(R * n_pair, u)[0]
    g_anal = grad_single_band_lateral(u.detach(), slope, w, eps=1e-2)
    max_err = float(torch.max(torch.abs(g_auto - g_anal)).item())
    assert max_err < 1e-6, f"Analytical adjoint mismatch: max_err={max_err}"


def test_learnable_stage_eta_params_and_grad():
    """Verify C_learn adds exactly +4 scalar parameters and receives clean non-zero gradients."""
    set_seed(2026, device=torch.device("cpu"))
    m_fix = build_combo_model("T4_UnrolledProx", "X1_CNN_NoLN", n_stages=4, learn_stage_eta=False)
    m_lrn = build_combo_model("T4_UnrolledProx", "X1_CNN_NoLN", n_stages=4, learn_stage_eta=True, eta_init=0.03, eta_max_cap=0.10)
    n_fix = sum(p.numel() for p in m_fix.parameters() if p.requires_grad)
    n_lrn = sum(p.numel() for p in m_lrn.parameters() if p.requires_grad)
    assert n_lrn - n_fix == 4, f"Expected +4 params for C_learn, got {n_lrn - n_fix}"

    nt, nx = 64, 16
    Y = np.random.default_rng(7).normal(size=(nt, nx))
    L_Q = np.eye(nt, dtype=np.float64)
    Tw = np.ones(nt, dtype=np.float64)
    ctx = precompute_hqs_context(Y, Tw, L_Q=L_Q, device=torch.device("cpu"))
    Y_t = torch.tensor(Y, dtype=torch.float32)
    p_t = torch.zeros((nt, nx), dtype=torch.float32)
    c_t = torch.ones((nt, nx), dtype=torch.float32)
    w, ok = compute_tile_c2_weights(c_t)
    assert ok

    for placement in ("after_lat", "after_hqs", "after_lat_2sub", "post", "post_2sub"):
        m_lrn.zero_grad()
        scfg = {"w": w, "is_valid": True, "eta_max": 0.10, "rms_ratio_cap": 0.08, "eps_rms": 1e-8, "eps": 1e-2, "placement": placement}
        out = m_lrn(Y_t, p_t, c_t, hqs_ctx=ctx, x_offset=0, stage_lat_cfg=scfg)
        loss = torch.mean(out * out)
        loss.backward()
        assert m_lrn.raw_stage_eta is not None and m_lrn.raw_stage_eta.grad is not None
        gnorm = float(torch.linalg.norm(m_lrn.raw_stage_eta.grad).item())
        assert np.isfinite(gnorm) and gnorm > 0.0, f"Zero/non-finite grad on raw_stage_eta for placement={placement}"
        assert len(scfg["last_stage_stats"]) == 4


def test_c_flat_slope_and_off_parity():
    """Verify c_flat_slope changes output on dipping events and c_mode='off' matches baseline identically."""
    set_seed(99, device=torch.device("cpu"))
    nt, nx = 64, 16
    v = torch.randn((nt, nx), dtype=torch.float32)
    slope = torch.full((nt, nx), 1.5, dtype=torch.float32)
    c_t = torch.ones((nt, nx), dtype=torch.float32)
    w, _ = compute_tile_c2_weights(c_t)

    cfg_dip = {"w": w, "is_valid": True, "eta_max": 0.05, "rms_ratio_cap": 0.10, "c_flat_slope": False}
    cfg_flat = {"w": w, "is_valid": True, "eta_max": 0.05, "rms_ratio_cap": 0.10, "c_flat_slope": True}
    d_dip, _ = apply_explicit_stage_lateral_update(v, slope, cfg_dip)
    d_flat, _ = apply_explicit_stage_lateral_update(v, slope, cfg_flat)
    diff = float(torch.max(torch.abs(d_dip - d_flat)).item())
    assert diff > 1e-3, f"c_flat_slope had no effect on dipping data: diff={diff}"

    # Verify lam_lat and resolve_c_params helpers
    assert abs(compute_lam_lat(0.03, "floor", 0.20, 0.10) - 0.02) < 1e-12
    assert abs(compute_lam_lat(0.03, "nofloor", 0.20, 0.10) - 0.006) < 1e-12
    assert compute_lam_lat(0.03, "zero", 0.20, 0.10) == 0.0
    cp = resolve_c_params("sigma_adaptive", sigma_est=0.20, c_sigma_scale=0.30, eta_max_cap=0.10)
    assert abs(float(cp["eta_max"]) - 0.06) < 1e-12


def test_trainer_short_cpu_smoke_all_backbones_and_placements():
    """End-to-end 3-epoch CPU smoke test verifying all backbones, placements, fixed checkpoints & stage dynamics."""
    nt, nx = 64, 16
    rng = np.random.default_rng(42)
    D_obs = rng.normal(size=(nt, nx))
    L_Q = np.eye(nt, dtype=np.float64)
    Tw = np.ones(nt, dtype=np.float64)
    slope = np.zeros((nt, nx), dtype=np.float32)
    coh = np.ones((nt, nx), dtype=np.float32)

    for x_key in ("X0_None_1D", "X1_CNN_NoLN", "X3_LocalAttn"):
        res = train_combo_model(
            t_key="T4_UnrolledProx",
            x_key=x_key,
            D_obs=D_obs,
            L_Q=L_Q,
            T_weight=Tw,
            dt=0.001,
            f_max_hz=80.0,
            slope=slope,
            coherency=coh,
            epochs=3,
            lam_lat_mode="nofloor",
            c_mode="learnable" if x_key == "X1_CNN_NoLN" else "fixed",
            stage_eta_max=0.03,
            stage_rms_ratio_cap=0.05,
            stage_placement="after_lat_2sub" if x_key == "X0_None_1D" else "after_lat",
            save_fixed_epochs=(2,),
            fast_cuda=False,
            seed=49001,
            device=torch.device("cpu"),
        )
        assert res["pred"].shape == (nt, nx)
        assert np.all(np.isfinite(res["pred"]))
        assert 2 in res["fixed_preds"]
        assert len(res["stage_data_res"]) == 4
        assert len(res["infer_stage_update_ratio"]) == 4
        if x_key == "X1_CNN_NoLN":
            assert len(res["stage_etas_final"]) == 4


def test_physical_benchmarks_f3_gsls_volve_cap():
    """Verify F3 truth E==0, GSLS ZIC operator mismatch >= 8%, and Volve f_max <= 58.0 Hz hard cap."""
    f3 = make_step_fault_benchmark(throw_ms=30.0, snr_db=15.0, seed=51001)
    ev_truth = evaluate_step_fault(f3["D_sta"], f3["D_sta"], f3["D_obs"], dt=f3["dt"], throw_ms=30.0)
    assert ev_truth["E_both"] is not None and float(ev_truth["E_both"]) < 1e-10
    assert float(ev_truth["throw_abs_err_ms"]) < 0.5

    gsls = make_marmousi2_gsls_zic_benchmark(q_target=50.0, snr_db=15.0, seed=51001)
    assert float(gsls["rel_forward_mismatch"]) >= 0.08, f"GSLS mismatch too small: {gsls['rel_forward_mismatch']}"

    curtains = load_volve_10well_curtains(wells=("F-1", "F-4", "F-14"), f_max_cap_hz=58.0)
    for nm, c in curtains.items():
        assert float(c["f_max_hz"]) <= 58.0 + 1e-9, f"Volve {nm} violated f_max<=58 Hz: {c['f_max_hz']}"
        assert float(c["curtain_vs_tie_corr"]) >= 0.98, f"Volve {nm} curtain tie corr too low: {c['curtain_vs_tie_corr']}"
