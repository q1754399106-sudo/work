"""Unit & wiring tests verifying G0 (Physics & Implementation Integrity Gate).

Checks:
1. L_{Q -> inf} == I to < 1e-5.
2. Vectorized irfft construction matches brute-force complex matrix Re(A B) to < 1e-11.
3. Causal dispersion delay: attenuated Ricker peak arrives LATER than stationary peak (f < f_nyq)
   and amplitude decay matches theoretical exp(-pi * f * t / Q * (f/f0)^gamma).
4. Layered Q(tau) reduces identically to constant Q when Q(tau) == const.
5. Exact PyTorch autograd finite-difference check for physics loss and dip_steered_lateral_loss.
6. Code-to-claim wiring check: confirms lateral modules (PCDL2DPatchLSTM, PCDL2DStructNet,
   dip_steered_lateral_loss) carry non-zero active gradients and produce genuinely distinct
   lateral-aware outputs when neighboring traces change.
7. Classical 2D exact DCT-II solver matches direct dense normal equations to < 1e-10.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_2d_exact_solve, aci_2d_dip_solve, acs_inverse_q  # noqa: E402
from models import (  # noqa: E402
    PCDL1DLSTM,
    PCDL2DPatchLSTM,
    PCDL2DStructNet,
    compute_pcdl_physics_loss,
    dip_steered_lateral_loss,
)
from physics_ops import (  # noqa: E402
    build_attenuation_matrix,
    build_time_weight,
    estimate_structure_tensor_dip,
    ricker_wavelet,
)


def test_attenuation_operator_identity_at_inf_q():
    L_inf = build_attenuation_matrix(nt=128, dt=0.001, q_profile=np.inf)
    err = float(np.max(np.abs(L_inf - np.eye(128))))
    assert err < 1e-10, f"L_inf deviates from I by {err}"


def test_attenuation_operator_matches_explicit_complex_re_AB():
    nt, dt, q = 64, 0.002, 40.0
    nfft = 256
    L_fast = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q, nfft=nfft)

    # Brute-force Re(A B) directly from Eq. (3) line 4
    freqs = np.fft.rfftfreq(nfft, d=dt)
    nf = len(freqs)
    omega = 2.0 * np.pi * freqs
    f_ref = 1.0 / (2.0 * dt)
    gamma = 1.0 / (np.pi * q)
    ratio = np.maximum(freqs / f_ref, 1e-12)
    pow_w = ratio ** gamma
    pow_w[0] = 1.0

    t = np.arange(nt) * dt
    weights = np.full(nf, 2.0 / nfft)
    weights[0] = 1.0 / nfft
    weights[-1] = 1.0 / nfft

    # B[k, j] = exp(-i * omega_k * t_j)
    B = np.exp(-1j * np.outer(omega, t))  # (nf, nt)
    # A[m, k] = weights[k] * exp(-omega_k*t_m/(2Q)*pow_w + i*omega_k*t_m*pow_w)
    A = weights[None, :] * np.exp(
        -np.outer(t, (omega / (2.0 * q)) * pow_w) + 1j * np.outer(t, omega * pow_w)
    )
    L_brute = np.real(A @ B)
    max_diff = float(np.max(np.abs(L_fast - L_brute)))
    assert max_diff < 1e-11, f"Fast L_Q disagrees with brute-force Re(AB): {max_diff}"


def test_causal_dispersion_and_amplitude_decay():
    nt, dt, q = 1000, 0.001, 25.0
    refl = np.zeros(nt)
    refl[500] = 0.2
    wav = ricker_wavelet(30.0, dt)
    d_sta = np.convolve(refl, wav, mode="same")
    L_Q = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q)
    d_att = L_Q @ d_sta

    peak_sta_idx = int(np.argmax(d_sta))
    peak_att_idx = int(np.argmax(d_att))
    # Causal dispersion with f_dom=30 Hz < f_ref=500 Hz must delay the peak
    assert peak_att_idx > peak_sta_idx, f"Expected causal delay, got {peak_att_idx} <= {peak_sta_idx}"
    assert 5 <= (peak_att_idx - peak_sta_idx) <= 30
    # Amplitude strongly attenuated at t=0.5 s, Q=25: exp(-pi*30*0.5/25) ~ 0.15
    amp_ratio = float(np.max(d_att) / np.max(d_sta))
    assert 0.10 < amp_ratio < 0.28, f"Unexpected amplitude ratio: {amp_ratio}"


def test_layered_q_matches_constant_q():
    nt, dt = 120, 0.002
    L_const = build_attenuation_matrix(nt=nt, dt=dt, q_profile=65.0)
    L_layer = build_attenuation_matrix(nt=nt, dt=dt, q_profile=np.full(nt, 65.0))
    assert float(np.max(np.abs(L_const - L_layer))) < 1e-11


def test_acs_recovers_noiseless_signal_partially():
    nt, dt, q = 400, 0.001, 100.0
    refl = np.zeros(nt)
    refl[100] = 0.2
    refl[300] = 0.2
    d_sta = np.convolve(refl, ricker_wavelet(30.0, dt), mode="same")
    L_Q = build_attenuation_matrix(nt=nt, dt=dt, q_profile=q)
    d_att = L_Q @ d_sta
    d_comp = acs_inverse_q(d_att, dt=dt, q_profile=q, sigma2=1e-3)
    err_before = float(np.mean((d_att - d_sta) ** 2))
    err_after = float(np.mean((d_comp - d_sta) ** 2))
    assert err_after < 0.2 * err_before


def test_aci_2d_exact_matches_direct_dense_system():
    rng = np.random.default_rng(7)
    nt, nx = 24, 10
    L_Q = build_attenuation_matrix(nt=nt, dt=0.002, q_profile=50.0)
    Y = rng.normal(size=(nt, nx))
    mu_t, mu_x = 0.05, 0.2

    X_fast = aci_2d_exact_solve(Y, L_Q, mu_t=mu_t, mu_x=mu_x)

    # Brute-force Kronecker normal equations: (I_x kron (L^T L + mu_t I_t) + mu_x (C_x kron I_t)) vec(X)
    Dx = np.zeros((nx - 1, nx))
    for i in range(nx - 1):
        Dx[i, i] = -1.0
        Dx[i, i + 1] = 1.0
    Cx = Dx.T @ Dx
    # Vectorize column-major (Fortran) so X[:, j] is block j
    A_full = np.kron(np.eye(nx), L_Q.T @ L_Q + mu_t * np.eye(nt)) + mu_x * np.kron(Cx, np.eye(nt))
    rhs = (L_Q.T @ Y).reshape(-1, order="F")
    X_dense = np.linalg.solve(A_full, rhs).reshape((nt, nx), order="F")

    assert float(np.max(np.abs(X_fast - X_dense))) < 1e-10


def test_structure_tensor_recovers_synthetic_dip():
    nt, nx = 120, 40
    slope_true = 1.5  # shifts down by 1.5 samples per trace
    t = np.arange(nt)[:, None]
    x = np.arange(nx)[None, :]
    sec = np.sin(2.0 * np.pi * (t - slope_true * x) / 20.0)
    slope_est, coh = estimate_structure_tensor_dip(sec, sigma_grad=(1.5, 1.0), sigma_smooth=(6.0, 3.0))
    # Check interior region away from boundaries
    inner_slope = slope_est[25:-25, 10:-10]
    inner_coh = coh[25:-25, 10:-10]
    assert float(np.mean(inner_coh)) > 0.90
    assert abs(float(np.median(inner_slope)) - slope_true) < 0.15


def test_autograd_finite_difference_physics_and_dip_loss():
    torch.manual_seed(0)
    nt, nx = 20, 8
    L_np = build_attenuation_matrix(nt=nt, dt=0.002, q_profile=40.0)
    L_t = torch.tensor(L_np, dtype=torch.float64)
    T_t = torch.tensor(build_time_weight(nt=nt, dt=0.002, q_eff=40.0), dtype=torch.float64)
    obs = torch.randn(nt, nx, dtype=torch.float64)
    slope = torch.empty(nt, nx, dtype=torch.float64).uniform_(-1.5, 1.5)
    coh = torch.empty(nt, nx, dtype=torch.float64).uniform_(0.2, 1.0)
    pred = torch.randn(nt, nx, dtype=torch.float64, requires_grad=True)

    def func(x):
        phys, _ = compute_pcdl_physics_loss(x, obs, L_t, T_t, lam_l1=0.02, mu_l2=0.05)
        dip = dip_steered_lateral_loss(x, slope, coh, eps=1e-2)
        return phys + 0.3 * dip

    assert torch.autograd.gradcheck(func, (pred,), eps=1e-6, atol=1e-4)


def test_lateral_models_wiring_and_spatial_sensitivity():
    """Iron Law #2 wiring verification: lateral models must actively use neighbor traces & have non-zero grad."""
    torch.manual_seed(42)
    nt, nx = 64, 16
    x1 = torch.randn(nt, nx)
    x2 = x1.clone()
    # Perturb ONLY neighboring traces (exclude center trace j=8)
    x2[:, 7] += 1.5
    x2[:, 9] -= 1.5
    slope = torch.zeros(nt, nx)
    coh = torch.ones(nt, nx)

    # 1D LSTM must be invariant to neighbor perturbation on trace 8
    m1d = PCDL1DLSTM(win_size=15, hidden_size=16, fc_hidden=8)
    m1d.eval()
    o1d_a = m1d(x1.transpose(0, 1)).transpose(0, 1)[:, 8]
    o1d_b = m1d(x2.transpose(0, 1)).transpose(0, 1)[:, 8]
    assert float(torch.max(torch.abs(o1d_a - o1d_b))) < 1e-6

    # Both 2D models MUST respond measurably on trace 8 when neighbors change AND propagate gradients
    for cls in (PCDL2DPatchLSTM, PCDL2DStructNet):
        m = cls(win_size=15, lateral_radius=2, hidden_size=16, fc_hidden=8) if cls is PCDL2DPatchLSTM else cls(base_ch=8, gru_hidden=8)
        m.eval()
        oa = m(x1, slope, coh)
        ob = m(x2, slope, coh)
        diff_center = float(torch.mean(torch.abs(oa[:, 8] - ob[:, 8])))
        assert diff_center > 1e-4, f"{cls.__name__} center trace insensitive to lateral neighbors: {diff_center}"

        m.train()
        m.zero_grad()
        loss = torch.mean(m(x1, slope, coh) ** 2)
        loss.backward()
        grad_norms = [float(p.grad.norm()) for p in m.parameters() if p.grad is not None]
        assert len(grad_norms) == sum(1 for _ in m.parameters())
        assert all(g > 0.0 for g in grad_norms), f"{cls.__name__} has dead/zero gradient parameters"
