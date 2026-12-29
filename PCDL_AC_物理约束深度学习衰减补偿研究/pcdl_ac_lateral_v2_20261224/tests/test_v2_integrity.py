"""V0 Integrity & Wiring Unit Tests for PCDL-AC v2.

Verifies EVERY mathematical and engineering fix over v1:
1. L_{Q -> inf} == I (< 1e-10) and brute-force Re(A B) equivalence (< 1e-11).
2. ChannelLayerNorm2D exact spatial-width invariance (< 1e-5): ZERO train-tile vs full-section shift!
3. PCDL1DMatchedResBiGRU strictly 1D zero lateral leakage (< 1e-6 under neighbor perturbation).
4. PCDL2DDipWarpNet exact fault-safety fallback: when coherency == 0, neighbor perturbation causes
   EXACTLY ZERO change (< 1e-6) on center trace; when coherency == 1, center trace responds (> 1e-4)
   and all parameters carry non-zero gradients!
5. Exact autograd finite-difference check (`gradcheck`) on physics + dip + OOB null-space loss.
6. OOB null-space loss leaves in-band sine wave (< f_max) near-zero while strongly penalizing > f_max.
7. T-weighted classical 2D DCT-II exact solver matches direct Kronecker normal equations (< 1e-10).
8. Interior tile partition covers [0, nx) with exact multiplicity 1 (zero overlap double-counting).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_2d_tw_exact_solve  # noqa: E402
from models import (  # noqa: E402
    ChannelLayerNorm2D,
    PCDL1DMatchedResBiGRU,
    PCDL2DDipWarpNet,
    PCDL2DStructNetV2,
    compute_pcdl_physics_loss,
    dip_steered_lateral_loss,
    oob_nullspace_loss,
)
from physics_ops import build_attenuation_matrix, build_time_weight, estimate_coherence_band  # noqa: E402
from trainers import _build_interior_tiles  # noqa: E402


def test_attenuation_identity_and_exact_re_AB():
    L_inf = build_attenuation_matrix(64, 0.002, np.inf)
    assert float(np.max(np.abs(L_inf - np.eye(64)))) < 1e-10

    nt, dt, q, nfft = 48, 0.002, 45.0, 256
    L_fast = build_attenuation_matrix(nt, dt, q, f_ref=25.0, nfft=nfft)
    freqs = np.fft.rfftfreq(nfft, d=dt)
    omega = 2.0 * np.pi * freqs
    gamma = 1.0 / (np.pi * q)
    pow_w = np.maximum(freqs / 25.0, 1e-12) ** gamma
    pow_w[0] = 1.0
    t = np.arange(nt) * dt
    w = np.full(len(freqs), 2.0 / nfft)
    w[0] = w[-1] = 1.0 / nfft
    B = np.exp(-1j * np.outer(omega, t))
    A = w[None, :] * np.exp(-np.outer(t, (omega / (2.0 * q)) * pow_w) + 1j * np.outer(t, omega * pow_w))
    assert float(np.max(np.abs(L_fast - np.real(A @ B)))) < 1e-11


def test_channel_layernorm_zero_tile_width_shift():
    """Proves v2 completely eliminates v1's GroupNorm train-tile vs full-section shift!"""
    torch.manual_seed(0)
    nt, nx_full = 64, 120
    sec = torch.randn(nt, nx_full)
    slope = torch.empty(nt, nx_full).uniform_(-1.0, 1.0)
    coh = torch.empty(nt, nx_full).uniform_(0.2, 1.0)

    for model in (PCDL2DStructNetV2(16, 16, True), PCDL2DDipWarpNet(16, 16)):
        model.eval()
        with torch.no_grad():
            full_out = model(sec, slope, coh)
            # Extract wide tile [20:100] and check strictly interior traces [45:75] (away from conv receptive edge)
            tile_out = model(sec[:, 20:100], slope[:, 20:100], coh[:, 20:100])
            max_shift = float(torch.max(torch.abs(full_out[:, 45:75] - tile_out[:, 25:55])))
            assert max_shift < 1e-5, f"{type(model).__name__} tile-width shift detected: {max_shift}"


def test_matched_1d_strictly_zero_lateral_leakage():
    torch.manual_seed(1)
    m = PCDL1DMatchedResBiGRU(16, 16)
    m.eval()
    x1 = torch.randn(48, 12)
    x2 = x1.clone()
    x2[:, 5] += 3.0
    x2[:, 7] -= 3.0
    with torch.no_grad():
        diff = float(torch.max(torch.abs(m(x1)[:, 6] - m(x2)[:, 6])))
    assert diff < 1e-6, f"Matched 1D leaked lateral info: {diff}"


def test_dipwarpnet_exact_fault_fallback_and_active_coherent_mixing():
    """When coherency==0 (fault), DipWarpNet MUST shut off lateral mixing (<1e-6).
    When coherency==1 (coherent bed), it MUST respond to neighbors and backprop all gradients.
    """
    torch.manual_seed(2)
    m = PCDL2DDipWarpNet(16, 16)
    m.eval()
    x1 = torch.randn(48, 16)
    x2 = x1.clone()
    x2[:, 7] += 2.5
    x2[:, 9] -= 2.5
    slope = torch.full((48, 16), 0.75)

    # Case 1: coherency == 0 -> exact 1D fallback!
    coh_zero = torch.zeros(48, 16)
    with torch.no_grad():
        diff_fault = float(torch.max(torch.abs(m(x1, slope, coh_zero)[:, 8] - m(x2, slope, coh_zero)[:, 8])))
    assert diff_fault < 1e-6, f"DipWarpNet smeared across zero-coherency fault: {diff_fault}"

    # Case 2: coherency == 1 -> active lateral fusion & non-zero gradients on all params
    coh_one = torch.ones(48, 16)
    with torch.no_grad():
        diff_bed = float(torch.mean(torch.abs(m(x1, slope, coh_one)[:, 8] - m(x2, slope, coh_one)[:, 8])))
    assert diff_bed > 1e-4, f"DipWarpNet failed to mix coherent neighbors: {diff_bed}"

    m.train()
    m.zero_grad()
    loss = torch.mean(m(x1, slope, coh_one) ** 2)
    loss.backward()
    gns = [float(p.grad.norm()) for p in m.parameters() if p.grad is not None]
    assert len(gns) == sum(1 for _ in m.parameters())
    assert all(g > 0.0 for g in gns), "Dead parameter gradient in DipWarpNet"


def test_oob_nullspace_frequency_selectivity_and_gradcheck():
    dt = 0.004  # Nyquist = 125 Hz
    nt = 128
    t = torch.arange(nt, dtype=torch.float64) * dt
    sig_inband = torch.sin(2.0 * np.pi * 25.0 * t)   # 25 Hz < f_max=55 Hz
    sig_oob = torch.sin(2.0 * np.pi * 90.0 * t)      # 90 Hz > f_max=55 Hz
    e_in = float(oob_nullspace_loss(sig_inband, dt=dt, f_max_hz=55.0))
    e_out = float(oob_nullspace_loss(sig_oob, dt=dt, f_max_hz=55.0))
    assert e_in < 1e-3 * e_out, f"OOB loss not frequency selective: in={e_in}, out={e_out}"

    # Exact autograd gradcheck combining physics + dip + OOB losses
    torch.manual_seed(3)
    L_t = torch.tensor(build_attenuation_matrix(24, 0.004, 50.0), dtype=torch.float64)
    Tw_t = torch.tensor(build_time_weight(24, 0.004, 50.0), dtype=torch.float64)
    obs = torch.randn(24, 6, dtype=torch.float64)
    slope = torch.empty(24, 6, dtype=torch.float64).uniform_(-1.0, 1.0)
    coh = torch.empty(24, 6, dtype=torch.float64).uniform_(0.2, 1.0)
    pred = torch.randn(24, 6, dtype=torch.float64, requires_grad=True)

    def fn(x):
        p_l, _ = compute_pcdl_physics_loss(x, obs, L_t, Tw_t, 0.01, 0.02)
        return p_l + 0.2 * dip_steered_lateral_loss(x, slope, coh) + 1.5 * oob_nullspace_loss(x, 0.004, 55.0)

    assert torch.autograd.gradcheck(fn, (pred,), eps=1e-6, atol=1e-4)


def test_tweighted_aci_2d_exact_matches_kronecker():
    rng = np.random.default_rng(11)
    nt, nx = 20, 9
    L_Q = build_attenuation_matrix(nt, 0.002, 50.0)
    Tw = build_time_weight(nt, 0.002, 50.0, max_gain=3.0)
    Y = rng.normal(size=(nt, nx))
    mu_t, mu_x = 0.04, 0.15

    X_fast = aci_2d_tw_exact_solve(Y, L_Q, Tw, mu_t=mu_t, mu_x=mu_x)

    WL = Tw[:, None] * L_Q
    WY = Tw[:, None] * Y
    Dx = np.zeros((nx - 1, nx))
    for i in range(nx - 1):
        Dx[i, i], Dx[i, i + 1] = -1.0, 1.0
    Cx = Dx.T @ Dx
    A = np.kron(np.eye(nx), WL.T @ WL + mu_t * np.eye(nt)) + mu_x * np.kron(Cx, np.eye(nt))
    rhs = (WL.T @ WY).reshape(-1, order="F")
    X_dense = np.linalg.solve(A, rhs).reshape((nt, nx), order="F")
    assert float(np.max(np.abs(X_fast - X_dense))) < 1e-10


def test_interior_tile_partition_exact_coverage():
    for nx in (99, 128, 700):
        tiles = _build_interior_tiles(nx=nx, chunk_nx=128, margin=16)
        counts = np.zeros(nx, dtype=int)
        for x0, x1, kl, kr in tiles:
            assert 0 <= x0 < x1 <= nx
            assert 0 <= kl < kr <= (x1 - x0)
            counts[x0 + kl : x0 + kr] += 1
        assert np.all(counts == 1), f"Non-uniform coverage for nx={nx}: min={counts.min()}, max={counts.max()}"


def test_coherence_band_estimator_recovers_bandlimit():
    dt = 0.004
    nt, nx = 256, 30
    rng = np.random.default_rng(5)
    t = np.arange(nt) * dt
    # Coherent 25 Hz signal + uncorrelated white noise across traces
    sig = np.sin(2.0 * np.pi * 25.0 * t)[:, None] * np.ones((1, nx))
    obs = sig + 0.3 * rng.normal(size=(nt, nx))
    b = estimate_coherence_band(obs, dt=dt, min_fmax_hz=35.0)
    assert 18.0 <= b["f_dom_hz"] <= 32.0
    assert 35.0 <= b["f_max_hz"] <= 75.0
