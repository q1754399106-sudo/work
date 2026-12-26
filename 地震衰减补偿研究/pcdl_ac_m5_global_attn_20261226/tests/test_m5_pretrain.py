"""Blocking Pre-Training Verification Test Suite for M5 (v1.1).

Must pass 100% before launching any batch training in M5.0 or M5.1:
1. Flatten / restore round-trip exactness (time-major, trace-minor) on standard & non-divisible grids
2. Exact parameter accounting (M2=262,726; M4=261,944; M5-G=M5-L=262,536 within 263k +/- 1%) & shared seed init
3. Global all-open mask parity against frozen commit 1ed17fad GlobalTransformerBlock (fp32 & fp16)
4. Local mask geometry (|dt|<=2, |dx|<=2, truncated boundaries, zero wrap-around, self kept, 0 forbidden weight, no empty rows)
5. Dual-head physics bounds (beta in [0.4, 6.0] => Q in [16.67, 250.0]), t* zero-start & non-decreasing, finite gradients
6. Mini-batch forward + backward + optimizer step + save + reload exact prediction parity (M5-G & M5-L)
7. Dataset Q_true in [20, 150], 24-stratum balance, cross-split deduplication firewall & confirm lock guard
8. Stratified paired bootstrap, all-zero Wilcoxon guard, LOSO sensitivity, power simulation & C1-C3 adjudication
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

M5_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = M5_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from m5_config import ensure_baseline_on_syspath, load_m5_config
from m5_datasets import (
    REGIME_SPECS,
    generate_m5_confirm_dataset,
    generate_structured_independent_split,
    verify_cross_split_leakage,
)
from m5_models import (
    BETA_MAX,
    BETA_MIN,
    GlobalTransformerBlock,
    MaskedGlobalTransformerBlock,
    build_2d_attn_mask,
    build_m5_model,
    count_parameters,
    state_dict_sha256,
)
from m5_stats import (
    evaluate_m5_confirmation_verdicts,
    paired_mother_model_analysis,
    simulate_confirm_sample_size_power,
)

ensure_baseline_on_syspath()
from datasets_multisurvey import SURVEY_FAMILIES  # type: ignore  # noqa: E402
from physics_jointq import compute_multiband_features_torch  # type: ignore  # noqa: E402
from train_jointq import compute_joint_loss, set_global_seed  # type: ignore  # noqa: E402


def test_flatten_and_restore_roundtrip():
    """Verify time-major, trace-minor flatten (B, C, H, W) -> (B, H*W, C) and exact 2D restoration."""
    torch.manual_seed(123)
    for B, C, H, W in ((2, 50, 32, 16), (1, 50, 57, 17)):
        x = torch.randn(B, C, H, W)
        tokens = x.flatten(2).transpose(1, 2)
        assert tokens.shape == (B, H * W, C)
        # Verify explicit index order: k = t * W + x (time outer, trace inner)
        for t in (0, H // 2, H - 1):
            for xi in (0, W // 2, W - 1):
                k = t * W + xi
                assert torch.equal(tokens[:, k, :], x[:, :, t, xi])
        restored = tokens.transpose(1, 2).reshape(B, C, H, W)
        assert torch.equal(restored, x)


def test_layerwise_parameter_counts_and_shared_seed_init():
    """Verify exact M2/M4/M5-G/M5-L parameter counts, bot2 diff, and bitwise-identical G/L initialization."""
    cfg = load_m5_config()
    target = int(cfg["models"]["target_params"])
    tol = float(cfg["models"]["param_tol_frac"])
    expected = cfg["models"]["expected_params"]

    for arch, exp_n in expected.items():
        m = build_m5_model(arch, in_ch=8, dt=0.004)
        got = count_parameters(m)
        assert got == int(exp_n), f"{arch}: got {got}, expected {exp_n}"
        rel = abs(got - target) / float(target)
        assert rel <= tol, f"{arch} param count {got} outside {target} +/- {tol*100:.1f}%"

    # Exact bot2 replacement arithmetic
    m2 = build_m5_model("M2_MultiScaleUNet", in_ch=8, dt=0.004)
    m5g = build_m5_model("M5_GlobalAttnUNet", in_ch=8, dt=0.004)
    removed = sum(p.numel() for p in m2.bot2.conv2.parameters()) + sum(p.numel() for p in m2.bot2.norm2.parameters())
    ab = m5g.bot2.attn_block
    added = sum(p.numel() for p in ab.parameters())
    assert removed == 22650
    assert sum(p.numel() for p in ab.qkv.parameters()) == 7500
    assert sum(p.numel() for p in ab.proj.parameters()) == 2550
    assert sum(p.numel() for p in ab.norm1.parameters()) + sum(p.numel() for p in ab.norm2.parameters()) == 200
    assert sum(p.numel() for p in ab.q_norm.parameters()) + sum(p.numel() for p in ab.k_norm.parameters()) == 40
    assert sum(p.numel() for p in ab.mlp.parameters()) == 12170
    assert added == 22460
    assert count_parameters(m5g) == count_parameters(m2) - removed + added == 262536

    # Bitwise-identical initialization under identical seed for M5-G and M5-L
    set_global_seed(61001)
    g0 = build_m5_model("M5_GlobalAttnUNet", in_ch=8, dt=0.004)
    set_global_seed(61001)
    l0 = build_m5_model("M5_LocalAttnUNet", in_ch=8, dt=0.004)
    assert list(g0.state_dict().keys()) == list(l0.state_dict().keys())
    assert state_dict_sha256(g0) == state_dict_sha256(l0)


def test_global_open_mask_matches_original_transformer_block():
    """Verify M5 MaskedGlobalTransformerBlock with all-open mask matches frozen baseline GlobalTransformerBlock."""
    torch.manual_seed(42)
    orig = GlobalTransformerBlock(dim=50, n_heads=5, mlp_ratio=2.4).eval()
    masked = MaskedGlobalTransformerBlock(dim=50, n_heads=5, mlp_ratio=2.4).eval()
    masked.load_state_dict(orig.state_dict(), strict=True)

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        orig_d = orig.to(dev)
        masked_d = masked.to(dev)
        x = torch.randn(2, 512, 50, device=dev, dtype=torch.float32)
        open_mask = build_2d_attn_mask(32, 16, scope="global", device=dev)
        with torch.no_grad():
            y_orig, _ = orig_d(x, return_attn=False)
            y_orig_attn, aw_orig = orig_d(x, return_attn=True)
            y_masked, _ = masked_d(x, attn_mask=open_mask, return_attn=False)
            y_masked_attn, aw_masked = masked_d(x, attn_mask=open_mask, return_attn=True)

        assert torch.allclose(y_masked, y_orig, atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_masked_attn, y_orig_attn, atol=1e-5, rtol=1e-5)
        assert aw_orig is not None and aw_masked is not None
        assert torch.allclose(aw_masked, aw_orig, atol=1e-5, rtol=1e-5)
        # return_attn=False and return_attn=True must execute the exact same forward path
        assert torch.equal(y_masked, y_masked_attn)

        if dev.type == "cuda":
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                y_orig_fp16, _ = orig_d(x, return_attn=False)
                y_mask_fp16, _ = masked_d(x, attn_mask=open_mask, return_attn=False)
            assert torch.allclose(y_mask_fp16.float(), y_orig_fp16.float(), atol=2e-3, rtol=2e-3)


def test_local_mask_geometry_forbidden_weights_and_no_wraparound():
    """Verify M5-L |dt|<=2 & |dx|<=2 mask: truncated edges, no wrap-around, self kept, 0 forbidden weight, no empty rows."""
    H, W = 32, 16
    mask = build_2d_attn_mask(H, W, scope="local", radius_t=2, radius_x=2)  # (1, 1, 512, 512)
    m2d = mask[0, 0]
    assert m2d.shape == (H * W, H * W)
    # Self always kept
    assert torch.all(torch.diag(m2d))
    # Symmetric & no empty rows
    assert torch.equal(m2d, m2d.T)
    row_counts = m2d.sum(dim=-1)
    assert int(row_counts.min().item()) == 9
    assert int(row_counts.max().item()) == 25

    # Corner (t=0, x=0) -> idx 0: ONLY {0,1,2} x {0,1,2} (9 tokens), zero wrap-around to t=31 or x=15
    c00 = m2d[0].reshape(H, W)
    expected_c00 = torch.zeros((H, W), dtype=torch.bool)
    expected_c00[0:3, 0:3] = True
    assert torch.equal(c00, expected_c00)
    assert not bool(c00[H - 1, 0]) and not bool(c00[0, W - 1])

    # Opposite corner (t=31, x=15) -> idx 511
    c_end = m2d[H * W - 1].reshape(H, W)
    expected_end = torch.zeros((H, W), dtype=torch.bool)
    expected_end[H - 3 : H, W - 3 : W] = True
    assert torch.equal(c_end, expected_end)
    assert not bool(c_end[0, W - 1]) and not bool(c_end[H - 1, 0])

    # Edge (t=0, x=8) -> 3 * 5 = 15; interior (t=15, x=8) -> 5 * 5 = 25
    assert int(m2d[0 * W + 8].sum().item()) == 15
    assert int(m2d[15 * W + 8].sum().item()) == 25

    # Forward attention weight checks for M5-L and M5-G
    torch.manual_seed(7)
    y = torch.randn(1, 256, 128)
    x_in = compute_multiband_features_torch(y, dt=0.004, include_spectral=True)

    m_l = build_m5_model("M5_LocalAttnUNet", in_ch=8, dt=0.004).eval()
    m_g = build_m5_model("M5_GlobalAttnUNet", in_ch=8, dt=0.004).eval()
    with torch.no_grad():
        out_l = m_l(x_in, return_attn=True)
        out_g = m_g(x_in, return_attn=True)

    aw_l = out_l["attn_maps"][0]  # (1, 5, 512, 512)
    aw_g = out_g["attn_maps"][0]
    assert aw_l.shape == (1, 5, 512, 512) and aw_g.shape == (1, 5, 512, 512)
    assert torch.isfinite(aw_l).all() and torch.isfinite(aw_g).all()
    assert torch.allclose(aw_l.sum(dim=-1), torch.ones_like(aw_l.sum(dim=-1)), atol=1e-5)
    assert torch.allclose(aw_g.sum(dim=-1), torch.ones_like(aw_g.sum(dim=-1)), atol=1e-5)

    # Forbidden region attention weights MUST be strictly zero in M5-L
    forbidden = ~mask.expand_as(aw_l)
    assert float(aw_l[forbidden].abs().max().item()) == 0.0
    # Global M5-G must place non-trivial attention mass outside the local 5x5 neighborhood
    assert float(aw_g[forbidden].mean().item()) > 0.0


def test_dual_head_physics_bounds_tstar_monotonicity_and_gradients():
    """Verify DualOutputHead bounds (beta in [0.4, 6.0] => Q in [16.67, 250.0]), t* monotonicity & dual-head gradients."""
    cfg = load_m5_config()
    lw = cfg["training"]["loss_weights"]

    for arch in ("M5_GlobalAttnUNet", "M5_LocalAttnUNet"):
        m = build_m5_model(arch, in_ch=8, dt=0.004)
        # 1. Standard (256, 128) + non-divisible (451, 132) shape & physics checks
        for nt, nx in ((256, 128), (451, 132)):
            y = torch.randn(1, nt, nx)
            x_in = compute_multiband_features_torch(y, dt=0.004, include_spectral=True)
            out = m(x_in)
            d_hat, b_hat, ts_hat = out["d_hat"], out["beta_hat"], out["tstar_hat"]
            assert d_hat.shape == (1, nt, nx)
            assert b_hat.shape == (1, nt, nx)
            assert ts_hat.shape == (1, nt, nx)
            assert torch.isfinite(d_hat).all() and torch.isfinite(b_hat).all() and torch.isfinite(ts_hat).all()

            # v1.1 locked unaltered DualOutputHead bounds: beta in [0.4, 6.0] => Q in [16.67, 250.0]
            assert float(b_hat.min().item()) >= BETA_MIN - 1e-6
            assert float(b_hat.max().item()) <= BETA_MAX + 1e-6
            q_hat = 100.0 / b_hat
            assert float(q_hat.min().item()) >= (100.0 / BETA_MAX) - 1e-4
            assert float(q_hat.max().item()) <= (100.0 / BETA_MIN) + 1e-4

            # t* first sample strictly zero and non-decreasing along time
            assert float(ts_hat[:, 0, :].abs().max().item()) == 0.0
            dts = ts_hat[:, 1:, :] - ts_hat[:, :-1, :]
            assert float(dts.min().item()) >= -1e-7

        # 2. Finite gradients on both heads & bottleneck attention block
        m.zero_grad(set_to_none=True)
        y = torch.randn(2, 256, 128)
        d = torch.randn(2, 256, 128)
        b = torch.full((2, 256, 128), 2.0)
        ts = torch.linspace(0.0, 0.02, 256).view(1, 256, 1).expand(2, 256, 128)
        x_in = compute_multiband_features_torch(y, dt=0.004, include_spectral=True)
        out = m(x_in)
        loss, comps = compute_joint_loss(out, d, b, ts, loss_weights=lw, task_mode="joint")
        assert np.isfinite(comps["total"])
        loss.backward()

        for pname, p in m.named_parameters():
            assert p.grad is not None, f"{arch} missing grad for {pname}"
            assert torch.isfinite(p.grad).all(), f"{arch} non-finite grad for {pname}"

        # Explicit gradient flow checks for wave head, q head, and bot2 attention block
        assert float(sum(p.grad.abs().sum().item() for p in m.head.wave_head.parameters())) > 0.0
        assert float(sum(p.grad.abs().sum().item() for p in m.head.q_head.parameters())) > 0.0
        assert float(sum(p.grad.abs().sum().item() for p in m.bot2.attn_block.parameters())) > 0.0
        nonzero_frac = sum(1 for p in m.parameters() if float(p.grad.abs().sum().item()) > 0.0) / len(list(m.parameters()))
        assert nonzero_frac >= 0.95, f"{arch} nonzero grad fraction too low: {nonzero_frac:.3f}"


def test_minibatch_train_step_save_and_reload_exact_parity(tmp_path: Path):
    """Run forward, backward, optimizer step, checkpoint save, fresh reload & verify exact prediction parity."""
    cfg = load_m5_config()
    lw = cfg["training"]["loss_weights"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(999)
    y = torch.randn(2, 256, 128, device=device)
    d = torch.randn(2, 256, 128, device=device)
    b = torch.full((2, 256, 128), 1.8, device=device)
    ts = torch.linspace(0.0, 0.018, 256, device=device).view(1, 256, 1).expand(2, 256, 128)
    x_in = compute_multiband_features_torch(y, dt=0.004, include_spectral=True)

    for arch in ("M5_GlobalAttnUNet", "M5_LocalAttnUNet"):
        set_global_seed(61001)
        m = build_m5_model(arch, in_ch=8, dt=0.004).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.0001)

        m.train()
        opt.zero_grad(set_to_none=True)
        out = m(x_in)
        loss, _ = compute_joint_loss(out, d, b, ts, loss_weights=lw, task_mode="joint")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        m.eval()
        with torch.no_grad():
            pred_before = m(x_in)

        ckpt_file = tmp_path / f"{arch}_test.pt"
        torch.save(
            {"arch_name": arch, "in_ch": 8, "dt": 0.004, "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()}},
            ckpt_file,
        )
        loaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        m2 = build_m5_model(str(loaded["arch_name"]), in_ch=int(loaded["in_ch"]), dt=float(loaded["dt"])).to(device)
        m2.load_state_dict(loaded["state_dict"])
        m2.eval()
        with torch.no_grad():
            pred_after = m2(x_in)

        for key in ("d_hat", "beta_hat", "tstar_hat"):
            assert torch.equal(pred_before[key], pred_after[key]), f"{arch} reload mismatch on {key}"


def test_dataset_q_bounds_deduplication_and_confirm_lock(tmp_path: Path):
    """Verify Q_true in [20, 150], balanced 24 strata, cross-split duplicate detection & confirm checkpoint lock."""
    s_a = generate_structured_independent_split(
        split_tag="DEVTEST", split_seed=2026122701, n_per_regime=6, nt=128, nx=32, dt=0.004, f_ref_hz=125.0
    )
    s_b = generate_structured_independent_split(
        split_tag="CONFTEST", split_seed=2026122702, n_per_regime=6, nt=128, nx=32, dt=0.004, f_ref_hz=125.0
    )
    assert len(s_a) == 24 and len(s_b) == 24

    for sample in s_a + s_b:
        q_true = 100.0 / sample["beta_true"].astype(np.float64)
        assert float(q_true.min()) >= 20.0 - 1e-4
        assert float(q_true.max()) <= 150.0 + 1e-4
        for req_k in ("mother_model_id", "geo_seed", "q_seed", "wavelet_seed", "noise_seed", "refl_sha256"):
            assert req_k in sample["meta"]

    ma = tmp_path / "split_a_meta.json"
    mb = tmp_path / "split_b_meta.json"
    ma.write_text(json.dumps([x["meta"] for x in s_a]), encoding="utf-8")
    mb.write_text(json.dumps([x["meta"] for x in s_b]), encoding="utf-8")

    clean_report = verify_cross_split_leakage({"a": ma, "b": mb})
    assert clean_report["passed"] is True
    assert clean_report["n_collisions"] == 0

    # Inject a duplicate reflectivity hash across splits -> MUST fail
    dup_metas = [dict(x["meta"]) for x in s_b]
    dup_metas[0]["refl_sha256"] = s_a[0]["meta"]["refl_sha256"]
    mb_dup = tmp_path / "split_b_dup_meta.json"
    mb_dup.write_text(json.dumps(dup_metas), encoding="utf-8")
    dup_report = verify_cross_split_leakage({"a": ma, "b_dup": mb_dup})
    assert dup_report["passed"] is False
    assert dup_report["n_collisions"] >= 1

    # Confirm lock MUST refuse when checkpoints are missing
    cfg = load_m5_config()
    with pytest.raises(RuntimeError, match="Refusing to generate confirmation set"):
        generate_m5_confirm_dataset(cfg, n_confirm=480, required_checkpoints=[tmp_path / "nonexistent.pt"])


def test_stats_engine_allzero_wilcoxon_stratified_boot_power_and_verdicts():
    """Verify Section 4 power sim & Section 5 adjudication logic on deterministic synthetic paired rows."""
    cfg = load_m5_config()
    regimes = [r[0] for r in REGIME_SPECS]
    fams = list(SURVEY_FAMILIES)
    seeds = [62001, 62002, 62003, 62004, 62005]
    rng = np.random.default_rng(777)

    def _make_rows(delta_b: float, delta_s: float, n_per_stratum: int = 2):
        rows_m2, rows_g, rows_l = [], [], []
        idx = 0
        for reg in regimes:
            for fam in fams:
                for _ in range(n_per_stratum):
                    mid = f"M_{idx:04d}"
                    idx += 1
                    base_b = 0.50 + float(rng.normal(0.0, 0.03))
                    base_s = 8.30 + float(rng.normal(0.0, 0.20))
                    for sd in seeds:
                        eb = float(rng.normal(0.0, 0.004))
                        es = float(rng.normal(0.0, 0.03))
                        base_row = {
                            "mother_model_id": mid,
                            "test_regime": reg,
                            "family": fam,
                            "seed": sd,
                            "tstar_rmse_ms": 1.80,
                            "abs_lag_ms_p95": 0.30,
                            "deep_oob_ratio": 0.0002,
                            "mean_l0": 0.91,
                            "mean_max_r": 0.912,
                        }
                        rows_m2.append({**base_row, "beta_rmse": base_b, "snr_full": base_s})
                        rows_g.append({
                            **base_row,
                            "beta_rmse": base_b + delta_b + eb,
                            "snr_full": base_s + delta_s + es,
                            "tstar_rmse_ms": 1.75 if delta_b < 0 else 1.80,
                            "abs_lag_ms_p95": 0.28 if delta_s > 0 else 0.30,
                        })
                        rows_l.append({
                            **base_row,
                            "beta_rmse": base_b + 0.5 * delta_b + eb,
                            "snr_full": base_s + 0.5 * delta_s + es,
                        })
        return rows_g, rows_m2, rows_l

    # 1. All-zero difference -> Wilcoxon p == 1.0, C1 FAIL
    rg0, rm0, _ = _make_rows(0.0, 0.0, n_per_stratum=1)
    # Exact identical values
    an0 = paired_mother_model_analysis(rm0, rm0, "beta_rmse", higher_is_better=False, n_boot=500, seed=1)
    assert an0["overall"]["all_zero"] is True
    assert an0["overall"]["p_wilcoxon"] == 1.0
    assert an0["overall"]["stat_pass_p05"] is False

    # 2. Clear dual improvement -> C1 PASS, C2 PASS, C3 PASS, LOSO has 5 entries
    rg, rm, rl = _make_rows(-0.04, 0.35, n_per_stratum=2)
    cfg_fast = json.loads(json.dumps(cfg))
    cfg_fast["stats"]["bootstrap_iters"] = 1000
    v = evaluate_m5_confirmation_verdicts(rg, rm, rl, cfg_fast)
    assert v["verdicts"]["C1_G_beats_M2_dual"] == "PASS"
    assert v["verdicts"]["C2_Global_scope_contribution"] == "PASS"
    assert v["verdicts"]["C3_Application_value_guard"] == "PASS"
    assert len(v["G_vs_M2"]["beta_rmse"]["loso_sensitivity"]) == 5
    assert v["section6_recommended_next_step"] == "M5.4_Q_Guidance_Ablation"

    # 3. Empirical power simulation sanity (fast trial count)
    pw = simulate_confirm_sample_size_power(
        rg, rm, candidate_sizes=(48, 72), target_delta_beta=-0.020, target_delta_snr=0.20,
        n_trials=40, n_inner_boot=200, min_joint_pass_rate=0.80, seed=42,
    )
    assert "48" in pw["by_size"] and "72" in pw["by_size"]
    assert 0.0 <= pw["by_size"]["48"]["joint_pass_rate"] <= 1.0
