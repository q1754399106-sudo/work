"""Gate L0: Mandatory Pre-Run Integrity, Physics, Equivalence & Zero-Leakage Unit Tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from datasets import (
    VOLVE_10_WELLS,
    VOLVE_FOLD_A,
    VOLVE_FOLD_B,
    VOLVE_SPATIAL_GROUPS,
    load_volve_10well_curtains,
    make_marmousi2_gsls_zic_benchmark,
    make_marmousi2_split_benchmark,
)
from models import (
    LateralLocalAttnPreserveV,
    T4UnrolledProxCombo,
    build_combo_model,
    precompute_hqs_context,
    warp_feat_along_dip,
    warp_section_along_dip,
)
from physics_ops import build_attenuation_matrix, build_gsls_viscoelastic_matrix, build_time_weight
from trainers import infer_zero_shot, train_combo_model


def test_vectorized_x3_exact_equivalence() -> None:
    """Verify vectorized X3_LocalAttn (shared warp indices across K and V) matches reference to <1e-5."""
    torch.manual_seed(1234)
    mod = LateralLocalAttnPreserveV(radius=3, d_model=16, n_heads=2)
    mod.raw_gate.data.fill_(1.5)  # Open gate wide to stress-test full path!
    nt, nx = 64, 32
    x = torch.randn(nt, nx)
    slope = torch.randn(nt, nx).clamp(-2.0, 2.0)
    coh = torch.rand(nt, nx)

    out_vec = mod(x, slope, coh)

    # Unvectorized reference computation
    h = mod.shape_enc(x.transpose(0, 1).unsqueeze(1)).transpose(1, 2)
    h_n = mod.qk_norm(h)
    Q = mod.q_proj(h_n).permute(2, 1, 0).contiguous()
    K = mod.k_proj(h_n).permute(2, 1, 0).contiguous()
    Qh = Q.view(mod.n_heads, mod.d_head, nt, nx)
    scale = 1.0 / np.sqrt(float(mod.d_head))
    sc_l, v_l = [], []
    for idx, dx in enumerate(range(-mod.radius, mod.radius + 1)):
        K_dx = warp_feat_along_dip(K, slope, dx).view(mod.n_heads, mod.d_head, nt, nx)
        V_dx = warp_section_along_dip(x, slope, dx)
        sc_l.append(torch.sum(Qh * K_dx, dim=1) * scale + mod.rel_bias[:, idx].view(mod.n_heads, 1, 1))
        v_l.append(V_dx)
    attn = torch.softmax(torch.stack(sc_l, dim=1), dim=1)
    head_out = torch.sum(attn * torch.stack(v_l, dim=0).unsqueeze(0), dim=1)
    hw = torch.softmax(mod.head_mix, dim=0).view(mod.n_heads, 1, 1)
    g = torch.clamp(coh, 0.0, 1.0) ** 2 * torch.sigmoid(4.0 * mod.raw_gate - 3.0)
    out_ref = (1.0 - g) * x + g * torch.sum(hw * head_out, dim=0)

    max_err = float(torch.max(torch.abs(out_vec - out_ref)).item())
    assert max_err < 1e-5, f"Vectorized X3 mismatch: {max_err}"


def test_t4_saferho_lower_bound_and_depth_k() -> None:
    """Verify T4_SafeRho enforces rho_k >= rho_min even under extreme negative raw_rho, and K is configurable."""
    for K in (1, 2, 4, 6, 8):
        m = T4UnrolledProxCombo(x_key="X3_LocalAttn", n_stages=K, rho_init=0.08, rho_min=0.05)
        m.raw_rho.data.fill_(-50.0)
        rhos = m.get_rhos().detach().cpu().numpy()
        assert len(rhos) == K
        assert np.all(rhos >= 0.05 - 1e-7), f"SafeRho violated lower bound: {rhos}"


def test_zero_inverse_crime_gsls_operator_distinct_from_wang() -> None:
    """Verify 3-Mechanism GSLS viscoelastic operator genuinely differs from Wang power-law L_Q (>=8%)."""
    nt, dt = 400, 0.001
    L_gsls, diag = build_gsls_viscoelastic_matrix(nt=nt, dt=dt, q_target=50.0)
    L_wang = build_attenuation_matrix(nt=nt, dt=dt, q_profile=50.0)
    assert np.all(np.isfinite(L_gsls))
    # Verify genuine physical Q(f) ripple around 50 across 10-80 Hz
    assert 35.0 <= diag["q_gsls_10_80_mean"] <= 65.0
    # Verify non-trivial forward mismatch on Marmousi-II
    data = make_marmousi2_gsls_zic_benchmark(q_target=50.0, snr_db=15.0, seed=1)
    assert data["rel_forward_mismatch"] >= 0.08, f"GSLS mismatch too small ({data['rel_forward_mismatch']:.4f})!"


def test_marmousi2_split_zero_overlap_and_zero_shot() -> None:
    """Verify Left/Right Marmousi-II split has ZERO column overlap and zero-shot inference is deterministic."""
    sp = make_marmousi2_split_benchmark(q_const=50.0, snr_db=15.0, seed=7)
    L, R = sp["left"], sp["right"]
    assert L["x_start"] == 0 and L["nx"] == 680
    assert R["x_start"] == 680 and R["nx"] == 680
    assert not np.allclose(L["D_sta"], R["D_sta"])

    # Quick smoke test of train(return_state=True) -> infer_zero_shot (0 gradient steps!)
    nt, dt = 128, 0.001
    L_Q = build_attenuation_matrix(nt=nt, dt=dt, q_profile=50.0)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=50.0)
    rng = np.random.default_rng(42)
    D_L = rng.normal(0.0, 1.0, size=(nt, 32))
    D_R = rng.normal(0.0, 1.0, size=(nt, 40))
    sl_L, coh_L = np.zeros((nt, 32), dtype=np.float32), np.ones((nt, 32), dtype=np.float32)
    sl_R, coh_R = np.zeros((nt, 40), dtype=np.float32), np.ones((nt, 40), dtype=np.float32)

    tr = train_combo_model(
        "T4_UnrolledProx", "X3_LocalAttn", D_L, L_Q, Tw, dt, 85.0, sl_L, coh_L,
        epochs=5, return_state=True, seed=1, device=torch.device("cpu"),
    )
    zs1 = infer_zero_shot(tr["state_dict"], tr["model_meta"], D_R, L_Q, Tw, sl_R, coh_R, device=torch.device("cpu"))
    zs2 = infer_zero_shot(tr["state_dict"], tr["model_meta"], D_R, L_Q, Tw, sl_R, coh_R, device=torch.device("cpu"))
    assert zs1["pred"].shape == D_R.shape
    assert np.allclose(zs1["pred"], zs2["pred"], atol=1e-6)


def test_volve_10well_authentic_curtains_and_fmax_cap_and_folds() -> None:
    """Verify ALL 10 real Volve curtains match official ties >=0.98, enforce f_max<=58 Hz, and 2-fold CV has ZERO group leakage."""
    # Check 2-fold spatial group disjointness
    assert set(VOLVE_FOLD_A) | set(VOLVE_FOLD_B) == set(VOLVE_10_WELLS)
    assert len(set(VOLVE_FOLD_A) & set(VOLVE_FOLD_B)) == 0
    for grp, members in VOLVE_SPATIAL_GROUPS.items():
        in_a = [m in VOLVE_FOLD_A for m in members]
        assert all(in_a) or not any(in_a), f"Spatial cluster {grp} split across folds!"

    curtains = load_volve_10well_curtains(wells=VOLVE_10_WELLS, f_max_cap_hz=58.0)
    assert len(curtains) == 10
    for nm, c in curtains.items():
        assert c["f_max_hz"] <= 58.0 + 1e-9, f"{nm} exceeded 58 Hz cap: {c['f_max_hz']}"
        assert c["curtain_vs_tie_corr"] >= 0.98, f"{nm} curtain mismatch: {c['curtain_vs_tie_corr']}"
        assert np.all(np.isfinite(c["D_obs"]))
        assert np.all(np.sum(np.abs(c["D_raw"]), axis=0) > 0), f"{nm} contains dead trace!"
