"""Hard Pre-Training Unit Tests for M5.3 Physical-Time Pilot."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

M53_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M53_ROOT / "scripts"))

from m53_config import ensure_baseline_on_syspath, load_m53_config  # noqa: E402
from m53_datasets import verify_and_sync_m53_refs  # noqa: E402
from m53_models import (  # noqa: E402
    BETA_MAX,
    BETA_MIN,
    build_2d_attn_mask,
    build_m53_model,
    build_phystime_rel_geom,
    compute_phystime_multiband_features_torch,
    count_parameters,
    state_dict_sha256,
)

ensure_baseline_on_syspath()
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402
from train_jointq import compute_joint_loss, set_global_seed  # type: ignore  # noqa: E402


def test_01_param_parity_and_init_hashes():
    cfg = load_m53_config()
    target, tol = int(cfg["models"]["target_params"]), float(cfg["models"]["param_tol_frac"])
    for arch, exp_n in cfg["models"]["expected_params"].items():
        m = build_m53_model(arch)
        got = count_parameters(m)
        assert got == int(exp_n), f"{arch}: got {got}, expected {exp_n}"
        assert abs(got - target) / float(target) <= tol

    set_global_seed(61001)
    mg = build_m53_model("M53_ZeroGate_PhysTime_G")
    set_global_seed(61001)
    ml = build_m53_model("M53_ZeroGate_PhysTime_L")
    set_global_seed(61001)
    mq = build_m53_model("M53_QOnly_PhysTime_G")
    assert state_dict_sha256(mg) == state_dict_sha256(ml)
    assert state_dict_sha256(mg, exclude_keys=("wave_gate",)) == state_dict_sha256(mq)


def test_02_phystime_channel6_exact_id_parity_and_ood_calibration():
    torch.manual_seed(3)
    y256 = torch.randn(2, 256, 128)
    x_base = compute_multiband_features_torch(y256, dt=0.004, include_spectral=True)
    x_pt = compute_phystime_multiband_features_torch(y256, dt=0.004, t_start_s=0.0, include_spectral=True)
    assert float((x_base - x_pt).abs().max().item()) < 1e-6

    # Short window (nt=160 -> 0.636 s / 1.020 = 0.6235, NOT 1.0)
    y160 = torch.randn(1, 160, 128)
    x160 = compute_phystime_multiband_features_torch(y160, dt=0.004, t_start_s=0.0)
    assert abs(float(x160[0, -2, -1, 0].item()) - (159 * 0.004 / 1.020)) < 1e-5

    # Shifted window (t_start=0.256 -> starts at 0.256/1.020, ends at (0.256+1.020)/1.020)
    x_sh = compute_phystime_multiband_features_torch(y256[:1], dt=0.004, t_start_s=0.256)
    assert abs(float(x_sh[0, -2, 0, 0].item()) - (0.256 / 1.020)) < 1e-5
    assert abs(float(x_sh[0, -2, -1, 0].item()) - ((0.256 + 1.020) / 1.020)) < 1e-5


def test_03_signed_relative_geom_antisymmetry_and_shift_invariance():
    g = build_phystime_rel_geom(32, 16, dt=0.004, stride_t=8.0, stride_x=8.0, x_ref_traces=128.0)
    dt_s = g[:, :, 0]
    assert float((dt_s + dt_s.T).abs().max().item()) == 0.0
    assert float(torch.diag(dt_s).abs().max().item()) == 0.0
    # Token at row 10 attending to shallower row 2 => negative dt_signed = -8 * 0.032 = -0.256 s
    assert abs(float(dt_s[10 * 16 + 3, 2 * 16 + 3].item()) - (-0.256)) < 1e-6


def test_04_zero_init_phystime_and_step1_nonzero_gradients():
    cfg = load_m53_config()
    set_global_seed(61001)
    m = build_m53_model("M53_ZeroGate_PhysTime_G").train()
    assert float(m.attn_bypass.abs_pos_proj.weight.abs().max().item()) == 0.0
    assert float(m.attn_bypass.rel_bias_mlp[-1].weight.abs().max().item()) == 0.0
    assert float(m.wave_gate.abs().max().item()) == 0.0

    x = torch.randn(2, 8, 128, 64)
    d_t = torch.randn(2, 128, 64)
    b_t = torch.full((2, 128, 64), 2.0)
    ts_t = torch.linspace(0.0, 0.01, 128).view(1, 128, 1).expand(2, 128, 64)
    m.zero_grad()
    out = m(x, t_start_s=0.0)
    loss, _ = compute_joint_loss(out, d_t, b_t, ts_t, loss_weights=cfg["training"]["loss_weights"])
    loss.backward()

    # Step 1 gradients MUST be finite & non-zero on all 3 new/zero-init components!
    assert float(m.attn_bypass.abs_pos_proj.weight.grad.abs().max().item()) > 1e-8
    assert float(m.attn_bypass.rel_bias_mlp[-1].weight.grad.abs().max().item()) > 1e-8
    assert float(m.wave_gate.grad.abs().max().item()) > 1e-8


def test_05_qonly_phystime_strict_forward_and_backward_isolation():
    torch.manual_seed(9)
    m = build_m53_model("M53_QOnly_PhysTime_G").train()
    x = torch.randn(2, 8, 128, 64)

    # Backward isolation: waveform loss gives ZERO/None grad on entire attn_bypass (including PhysTime)
    m.zero_grad()
    out = m(x, t_start_s=0.1)
    out["d_hat"].sum().backward()
    for name, p in m.attn_bypass.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Grad leak in {name}"

    # Forward isolation: perturbing attn_bypass changes d_hat by exact 0.0
    m.eval()
    with torch.no_grad():
        o1 = m(x, t_start_s=0.1)
        for p in m.attn_bypass.parameters():
            p.add_(torch.randn_like(p) * 1.5)
        o2 = m(x, t_start_s=0.1)
    assert float((o1["d_hat"] - o2["d_hat"]).abs().max().item()) == 0.0
    assert float((o1["beta_hat"] - o2["beta_hat"]).abs().max().item()) > 1e-4


def test_06_local_mask_zero_leakage_with_nonzero_rel_bias():
    m = build_m53_model("M53_ZeroGate_PhysTime_L").eval()
    with torch.no_grad():
        m.attn_bypass.rel_bias_mlp[-1].weight.normal_(0.0, 0.5)
        x = torch.randn(1, 8, 256, 128)
        out = m(x, t_start_s=0.0, return_attn=True)
    aw = out["attn_maps"][0]
    mask = build_2d_attn_mask(32, 16, scope="local", radius_t=2, radius_x=2)[0, 0]
    assert float(aw[:, :, ~mask].abs().max().item()) == 0.0
    assert float((aw.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


@pytest.mark.parametrize("shape_t0", [((160, 128), 0.0), ((352, 128), 0.0), ((256, 128), 0.256), ((243, 117), 0.12)])
def test_07_variable_duration_and_tstart_forward(shape_t0):
    (nt, nx), t0 = shape_t0
    m = build_m53_model("M53_ZeroGate_PhysTime_G").eval()
    with torch.no_grad():
        m.attn_bypass.abs_pos_proj.weight.normal_(0.0, 0.1)
        m.attn_bypass.rel_bias_mlp[-1].weight.normal_(0.0, 0.1)
        x = torch.randn(1, 8, nt, nx)
        o_no = m(x, t_start_s=t0, return_attn=False)
        o_yes = m(x, t_start_s=t0, return_attn=True)
    assert o_no["d_hat"].shape == (1, nt, nx)
    assert o_no["beta_hat"].shape == (1, nt, nx)
    assert torch.equal(o_no["d_hat"], o_yes["d_hat"])
    assert float(o_no["beta_hat"].min().item()) >= BETA_MIN - 1e-6
    assert float(o_no["beta_hat"].max().item()) <= BETA_MAX + 1e-6
    assert float(o_no["tstar_hat"][:, 0, :].abs().max().item()) == 0.0
    assert float((o_no["tstar_hat"][:, 1:, :] - o_no["tstar_hat"][:, :-1, :]).min().item()) >= -1e-7


def test_08_train_step_save_reload_and_refs_sync(tmp_path):
    cfg = load_m53_config()
    set_global_seed(77)
    m = build_m53_model("M53_ZeroGate_PhysTime_G").train()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    x = torch.randn(2, 8, 128, 64)
    d_t = torch.randn(2, 128, 64)
    b_t = torch.full((2, 128, 64), 2.2)
    ts_t = torch.linspace(0.0, 0.02, 128).view(1, 128, 1).expand(2, 128, 64)
    opt.zero_grad()
    loss, _ = compute_joint_loss(m(x), d_t, b_t, ts_t, loss_weights=cfg["training"]["loss_weights"])
    loss.backward()
    opt.step()

    m.eval()
    with torch.no_grad():
        before = m(x, t_start_s=0.256)
    p = tmp_path / "m53.pt"
    torch.save(m.state_dict(), p)
    m2 = build_m53_model("M53_ZeroGate_PhysTime_G").eval()
    m2.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    with torch.no_grad():
        after = m2(x, t_start_s=0.256)
    for k in ("d_hat", "beta_hat", "tstar_hat"):
        assert torch.equal(before[k], after[k])

    man = verify_and_sync_m53_refs(cfg)
    assert len(man["upstream_refs"]) == 4
