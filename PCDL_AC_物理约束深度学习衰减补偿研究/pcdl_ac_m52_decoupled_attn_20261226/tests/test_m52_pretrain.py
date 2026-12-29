"""Hard Pre-Training Unit Tests for M5.2 Decoupled Bottleneck Attention Bypass.

All 10 tests MUST pass before any M5.2 training begins:
1. Parameter parity across all 7 models (within 263,000 +/- 1%) & bitwise-identical shared init hashes.
2. M52_QOnly_G & M52_QOnly_L mathematical forward isolation: perturbing attn_bypass changes d_hat by EXACT 0.0.
3. M52_QOnly_G & M52_QOnly_L mathematical backward isolation: d_hat.sum().backward() gives ZERO/None grad on attn_bypass.
4. M52_ZeroGate_G zero-init equivalence to M52_QOnly_G + non-zero step-1 gradient on wave_gate (no 0x0 deadlock).
5. M52_SharedParallel_G bidirectional coupling: perturbing attn_bypass changes BOTH d_hat and beta_hat.
6. Local mask zero-leakage (forbidden entries == 0.0, non-wrapping boundary truncation, row sums == 1.0).
7. Pure residual increment (delta_tok = z_tok - tokens) & arbitrary non-divisible input shape (243, 117).
8. Physical output bounds (beta_hat in [0.4, 6.0], tstar[:, 0] == 0, monotonic non-decreasing).
9. Single-step train, save, reload bitwise prediction identity across all 4 dev architectures.
10. Shared data/ref verification, confirm-untouched lock, and M5.2 pre-registered winner tie-break logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

M52_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M52_ROOT / "scripts"))

from m52_config import ensure_baseline_on_syspath, load_m52_config  # noqa: E402
from m52_datasets import verify_and_sync_m52_refs  # noqa: E402
from m52_models import (  # noqa: E402
    BETA_MAX,
    BETA_MIN,
    build_2d_attn_mask,
    build_m52_model,
    count_parameters,
    state_dict_sha256,
)
from m52_stats import select_m52_dev_winner  # noqa: E402

ensure_baseline_on_syspath()
from train_jointq import compute_joint_loss, set_global_seed  # type: ignore  # noqa: E402


def test_01_param_parity_and_shared_init_hashes():
    cfg = load_m52_config()
    expected = cfg["models"]["expected_params"]
    target = int(cfg["models"]["target_params"])
    tol = float(cfg["models"]["param_tol_frac"])

    for arch, exp_n in expected.items():
        m = build_m52_model(arch)
        got = count_parameters(m)
        assert got == int(exp_n), f"{arch}: got {got}, expected {exp_n}"
        assert abs(got - target) / float(target) <= tol

    # Same seed => bitwise-identical init_state_sha256 for QOnly_G, QOnly_L, SharedParallel_G
    # AND bitwise-identical shared_init_sha256 for ZeroGate_G + exact zero wave_gate!
    shas = {}
    shared_shas = {}
    for arch in ["M52_QOnly_G", "M52_QOnly_L", "M52_SharedParallel_G", "M52_ZeroGate_G"]:
        set_global_seed(61001)
        m = build_m52_model(arch)
        shas[arch] = state_dict_sha256(m)
        shared_shas[arch] = state_dict_sha256(m, exclude_keys=("wave_gate",))
        if arch == "M52_ZeroGate_G":
            assert torch.all(m.wave_gate == 0.0)
            assert m.wave_gate.shape == (1, 48, 1, 1)

    assert shas["M52_QOnly_G"] == shas["M52_QOnly_L"] == shas["M52_SharedParallel_G"]
    assert len(set(shared_shas.values())) == 1


@pytest.mark.parametrize("arch", ["M52_QOnly_G", "M52_QOnly_L"])
def test_02_qonly_forward_strict_waveform_isolation(arch):
    torch.manual_seed(7)
    m = build_m52_model(arch).eval()
    x = torch.randn(2, 8, 256, 128)
    with torch.no_grad():
        out1 = m(x)
        # Perturb every parameter in attn_bypass aggressively
        for p in m.attn_bypass.parameters():
            p.add_(torch.randn_like(p) * 2.0)
        out2 = m(x)

    wave_diff = float((out1["d_hat"] - out2["d_hat"]).abs().max().item())
    beta_diff = float((out1["beta_hat"] - out2["beta_hat"]).abs().max().item())
    assert wave_diff == 0.0, f"{arch}: expected exact 0.0 waveform diff, got {wave_diff}"
    assert beta_diff > 1e-4, f"{arch}: attn_bypass did not affect beta_hat ({beta_diff})"


@pytest.mark.parametrize("arch", ["M52_QOnly_G", "M52_QOnly_L"])
def test_03_qonly_backward_strict_gradient_isolation(arch):
    torch.manual_seed(11)
    m = build_m52_model(arch).train()
    x = torch.randn(2, 8, 128, 64)

    # 1. Waveform-only loss MUST give zero/None gradient on attn_bypass
    m.zero_grad()
    out = m(x)
    out["d_hat"].sum().backward()
    for name, p in m.attn_bypass.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"{arch}: leaked grad into {name}"

    # 2. Q-only loss MUST give finite non-zero gradients on attn_bypass
    m.zero_grad()
    out2 = m(x)
    (out2["beta_hat"].mean() + out2["tstar_hat"].mean()).backward()
    nonzero = sum(1 for p in m.attn_bypass.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
    assert nonzero == sum(1 for _ in m.attn_bypass.parameters())


def test_04_zerogate_init_equivalence_and_no_saddle_deadlock():
    set_global_seed(61001)
    m_q = build_m52_model("M52_QOnly_G").eval()
    set_global_seed(61001)
    m_z = build_m52_model("M52_ZeroGate_G").eval()
    x = torch.randn(2, 8, 128, 64)

    with torch.no_grad():
        oq = m_q(x)
        oz = m_z(x)
    for k in ("d_hat", "beta_hat", "tstar_hat"):
        assert torch.equal(oq[k], oz[k]), f"Init mismatch on {k} between ZeroGate_G and QOnly_G"

    # Backward through joint loss must give strictly non-zero finite gradient on wave_gate at step 1!
    m_z.train()
    m_z.zero_grad()
    out = m_z(x)
    d_t = torch.randn(2, 128, 64)
    b_t = torch.full((2, 128, 64), 2.0)
    ts_t = torch.linspace(0.0, 0.01, 128).view(1, 128, 1).expand(2, 128, 64)
    cfg = load_m52_config()
    loss, _ = compute_joint_loss(out, d_t, b_t, ts_t, loss_weights=cfg["training"]["loss_weights"])
    loss.backward()
    assert m_z.wave_gate.grad is not None
    assert torch.isfinite(m_z.wave_gate.grad).all()
    assert float(m_z.wave_gate.grad.abs().max().item()) > 1e-8


def test_05_shared_parallel_bidirectional_coupling():
    torch.manual_seed(17)
    m = build_m52_model("M52_SharedParallel_G").eval()
    x = torch.randn(2, 8, 128, 64)
    with torch.no_grad():
        o1 = m(x)
        for p in m.attn_bypass.parameters():
            p.add_(torch.randn_like(p) * 1.5)
        o2 = m(x)
    assert float((o1["d_hat"] - o2["d_hat"]).abs().max().item()) > 1e-4
    assert float((o1["beta_hat"] - o2["beta_hat"]).abs().max().item()) > 1e-4


def test_06_local_mask_zero_leakage_and_non_wrapping():
    H, W = 32, 16
    mask = build_2d_attn_mask(H, W, scope="local", radius_t=2, radius_x=2)[0, 0]
    assert int(mask[0].sum().item()) == 9          # corner (0,0): 3x3=9
    assert int(mask[5].sum().item()) == 15         # top edge (0,5): 3x5=15
    assert int(mask[5 * W + 5].sum().item()) == 25 # interior (5,5): 5x5=25
    assert bool(torch.all(torch.diag(mask)))

    m = build_m52_model("M52_QOnly_L").eval()
    x = torch.randn(1, 8, 256, 128)
    with torch.no_grad():
        out = m(x, return_attn=True)
    aw = out["attn_maps"][0]
    assert aw.shape == (1, 4, H * W, H * W)
    assert torch.isfinite(aw).all()
    assert float(aw[:, :, ~mask].abs().max().item()) == 0.0
    assert float((aw.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


def test_07_non_divisible_input_and_return_attn_invariance():
    m = build_m52_model("M52_QOnly_G").eval()
    x = torch.randn(1, 8, 243, 117)
    with torch.no_grad():
        o_no = m(x, return_attn=False)
        o_yes = m(x, return_attn=True)
    assert o_no["d_hat"].shape == (1, 243, 117)
    assert o_no["beta_hat"].shape == (1, 243, 117)
    assert torch.equal(o_no["d_hat"], o_yes["d_hat"])
    assert torch.equal(o_no["beta_hat"], o_yes["beta_hat"])
    assert o_yes["delta_b_over_b_norm"] > 0.0


@pytest.mark.parametrize("arch", ["M52_QOnly_G", "M52_ZeroGate_G", "M52_SharedParallel_G"])
def test_08_physical_output_bounds_and_tstar_monotonicity(arch):
    m = build_m52_model(arch).eval()
    x = torch.randn(2, 8, 256, 128) * 3.0
    with torch.no_grad():
        out = m(x)
    b = out["beta_hat"]
    ts = out["tstar_hat"]
    assert float(b.min().item()) >= BETA_MIN - 1e-6
    assert float(b.max().item()) <= BETA_MAX + 1e-6
    assert float(ts[:, 0, :].abs().max().item()) == 0.0
    assert float((ts[:, 1:, :] - ts[:, :-1, :]).min().item()) >= -1e-7


@pytest.mark.parametrize("arch", ["M52_QOnly_G", "M52_QOnly_L", "M52_ZeroGate_G", "M52_SharedParallel_G"])
def test_09_train_step_save_reload_exact_identity(arch, tmp_path):
    set_global_seed(123)
    m = build_m52_model(arch).train()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    x = torch.randn(2, 8, 128, 64)
    d_t = torch.randn(2, 128, 64)
    b_t = torch.full((2, 128, 64), 2.5)
    ts_t = torch.linspace(0.0, 0.02, 128).view(1, 128, 1).expand(2, 128, 64)

    opt.zero_grad()
    out = m(x)
    cfg = load_m52_config()
    loss, _ = compute_joint_loss(out, d_t, b_t, ts_t, loss_weights=cfg["training"]["loss_weights"])
    loss.backward()
    opt.step()

    m.eval()
    with torch.no_grad():
        before = m(x)
    ckpt_p = tmp_path / f"{arch}.pt"
    torch.save(m.state_dict(), ckpt_p)

    m2 = build_m52_model(arch).eval()
    m2.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
    with torch.no_grad():
        after = m2(x)
    for k in ("d_hat", "beta_hat", "tstar_hat"):
        assert torch.equal(before[k], after[k])


def test_10_refs_confirm_untouched_and_winner_selector():
    cfg = load_m52_config()
    manifest = verify_and_sync_m52_refs(cfg)
    assert manifest["confirm_untouched_verified"] is True
    assert manifest["leakage_check"]["passed"] is True
    assert manifest["leakage_check"]["n_unique_mother_models"] == 1680

    # Winner selector tie-break unit tests
    recs_none = {
        "M52_QOnly_G": {"screen_pass": False, "vs_M2_beta": {"overall": {"mean_delta": -0.01}}, "vs_M2_snr": {"overall": {"mean_delta": -0.02}}, "vs_M2_simultaneous": {"n_seeds_both_improved": 0}},
    }
    w0 = select_m52_dev_winner(recs_none)
    assert w0["any_pass"] is False and w0["selected_winner"] is None

    recs_tie = {
        "M52_QOnly_G": {"screen_pass": True, "vs_M2_beta": {"overall": {"mean_delta": -0.020}}, "vs_M2_snr": {"overall": {"mean_delta": 0.19}}, "vs_M2_simultaneous": {"n_seeds_both_improved": 3}},
        "M52_ZeroGate_G": {"screen_pass": True, "vs_M2_beta": {"overall": {"mean_delta": -0.020}}, "vs_M2_snr": {"overall": {"mean_delta": 0.20}}, "vs_M2_simultaneous": {"n_seeds_both_improved": 3}},
    }
    w1 = select_m52_dev_winner(recs_tie, primary_hypothesis="M52_QOnly_G", rel_margin=0.10)
    assert w1["any_pass"] is True and w1["selected_winner"] == "M52_QOnly_G"

    recs_clear_zg = {
        "M52_QOnly_G": {"screen_pass": True, "vs_M2_beta": {"overall": {"mean_delta": -0.010}}, "vs_M2_snr": {"overall": {"mean_delta": 0.05}}, "vs_M2_simultaneous": {"n_seeds_both_improved": 2}},
        "M52_ZeroGate_G": {"screen_pass": True, "vs_M2_beta": {"overall": {"mean_delta": -0.025}}, "vs_M2_snr": {"overall": {"mean_delta": 0.25}}, "vs_M2_simultaneous": {"n_seeds_both_improved": 3}},
    }
    w2 = select_m52_dev_winner(recs_clear_zg, primary_hypothesis="M52_QOnly_G", rel_margin=0.10)
    assert w2["any_pass"] is True and w2["selected_winner"] == "M52_ZeroGate_G"
