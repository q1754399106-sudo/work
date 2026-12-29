"""Matched-budget 3-seed stratified training for T10.2 ablations.

Strictly per PLAN_ZH.md Sections 1.2 & 2:
- Physically pruned backbone (`self.core`) is frozen at its exact pruned T10.1
  weights (0.000e+00 equivalence, eliminating Section_v1 backbone drift and
  isolating the exact marginal effect of A/B/C training + CoherentGate).
- Trains all three ablation variants ('pruned', 'no_asym', 'full') with identical:
  * Random seeds (91, 92, 93)
  * Initial physically-pruned backbone + mask weights + CoherentGate init
  * Shared stratified A/B/C sample stream (55% A broadband/layered, 20% B
    low-HF negative controls including Viking-like shallow-broadband + deep
    15-26 Hz profiles with zero 38-65 Hz energy, 25% C curved/faulted weak
    reflection packets 0.4-1.0x amplitude with white/AR/4ms-resampled noise)
  * Stratified 4-sample gradient accumulation (eliminates A-vs-B oscillation)
  * Identical step budget, AdamW optimizer, cosine schedule, and disjoint validation set.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import hilbert, lfilter, resample_poly
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from model102 import (
    BASE,
    DT,
    SEEDS,
    T102Network,
    _band_dev,
    _power_dev,
    init_from_t101,
    inverse_on,
)

sys.path.insert(0, str(BASE / "T10"))
from fit10 import generate as generate_t10

WEIGHTS_DIR = ROOT / "weights"
RESULTS_DIR = ROOT / "results"
NX_TRAIN = 48
NT = 501


def _strata_wide(seed: int, nx: int = NX_TRAIN):
    rng = np.random.default_rng(seed)
    n = NT
    x = np.arange(nx) - nx / 2.0
    nz = 206
    z = np.arange(nz)[:, None]
    v0 = rng.uniform(1750.0, 2800.0)
    dip = rng.uniform(-1.05, 1.05)
    layers = np.zeros(nz + 160)
    levels = rng.normal(0.0, 1.0, len(layers))
    for i in range(1, len(layers)):
        layers[i] = rng.choice([levels[i], layers[i - 1]], p=[0.27, 0.73])
    layers *= rng.uniform(0.035, 0.115)
    layers *= 0.2 + 0.8 * (np.sin(np.arange(len(layers)) * 0.065 + rng.uniform(0.0, 6.28)) > -0.4)
    cut = rng.integers(14, nx - 14)
    offset = (np.arange(nx) >= cut) * rng.uniform(-7.0, 7.0) if rng.random() < 0.40 else 0.0
    geom = z + dip * x + offset + rng.uniform(-0.012, 0.012) * x * x + 0.15 * x * np.sin(z / 23.0)
    shift = np.clip(geom + 75.0, 0.0, len(layers) - 1.001)
    amp = layers[np.rint(shift).astype(int)]
    if rng.random() < 0.5:
        amp = np.interp(shift, np.arange(len(layers)), layers)
    v = (v0 + z * rng.uniform(2.0, 9.0)) * (1.0 + amp)
    v = np.clip(v, 1450.0, 5300.0)
    tau = np.zeros_like(v)
    tau[1:] = np.cumsum(50.0 / (v[1:] + v[:-1]), axis=0)
    query = np.arange(n) * DT + 0.15
    vt = np.stack([np.interp(query, tau[:, j], v[:, j]) for j in range(nx)], axis=1)
    imp = vt ** 1.25
    refl = np.zeros_like(imp)
    refl[1:] = np.diff(imp, axis=0) / (imp[1:] + imp[:-1])
    u = (np.pi * rng.uniform(26.0, 36.0) * DT * np.arange(-32, 33)) ** 2
    wav = (1.0 - 2.0 * u) * np.exp(-u)
    if rng.random() < 0.35:
        wav = np.real(hilbert(wav) * np.exp(1j * np.deg2rad(rng.uniform(-35.0, 35.0))))
    target = torch.tensor(
        np.stack([np.convolve(trace, wav, "same") for trace in refl.T], axis=1),
        dtype=torch.float32,
    )
    q_list = [(40.0, 40.0), (50.0, 50.0), (60.0, 60.0), (70.0, 40.0)]
    q = q_list[int(rng.integers(len(q_list)))]
    a = inverse_on(n, q[0], q[1], "cpu")[0]
    clean = a @ target
    rho = float(rng.choice([0.0, 0.0, 0.4, 0.75]))
    n_raw = rng.normal(size=target.shape)
    if rng.random() < 0.20:
        noise = torch.tensor(resample_poly(n_raw[:251], 2, 1, axis=0)[:n], dtype=torch.float32)
    else:
        noise = torch.tensor(lfilter([1.0], [1.0, -rho], n_raw, axis=0), dtype=torch.float32)
    y = clean + noise * (clean.norm() / noise.norm().clamp_min(1e-8)) * (10.0 ** (-rng.uniform(11.0, 21.0) / 20.0))
    return y / y.std().clamp_min(1e-8), target / y.std().clamp_min(1e-8), q


def make_sample(stream_id: int, idx: int, forced_kind: Optional[str] = None):
    """Unified A/B/C training sample generator (55% A, 20% B, 25% C when unforced).

    Returns (y, target, q, kind, ev, gate_target) where gate_target [nt, nx] is
    strictly anchored to true upper-band (>24 Hz) signal energy with randomized
    transition depth t_trans in [0.15, 0.72] s so CoherentGate cannot shortcut on depth.
    """
    sample_seed = 93000000 + stream_id * 100000 + idx
    rng = np.random.default_rng(sample_seed)
    if forced_kind is not None:
        kind = forced_kind
    else:
        slot = (idx * 7) % 20
        kind = "A" if slot < 11 else ("B" if slot < 15 else "C")

    if kind == "A":
        if rng.random() < 0.35:
            y, t, q, _, _ = generate_t10(sample_seed + 17, nx=NX_TRAIN)
        else:
            y, t, q = _strata_wide(sample_seed + 31, nx=NX_TRAIN)
        if rng.random() < 0.12:
            f = torch.fft.rfftfreq(NT, DT)
            env = torch.sigmoid((rng.uniform(22.0, 48.0) - f) / rng.uniform(1.8, 4.2))
            t = torch.fft.irfft(torch.fft.rfft(t, dim=0) * env[:, None], n=NT, dim=0)
            t = t / t.std().clamp_min(1e-5)
            a = inverse_on(NT, q[0], q[1], "cpu")[0]
            clean = a @ t
            noise = torch.tensor(rng.normal(size=y.shape), dtype=torch.float32)
            y = clean + noise * clean.std() * float(rng.uniform(0.08, 0.22))
            y, t = y / y.std().clamp_min(1e-8), t / y.std().clamp_min(1e-8)
        ref_rms = t.std().clamp_min(1e-4)
        hf_rms = _power_dev(_band_dev(t), 21).sqrt()
        gate_target = torch.sigmoid((hf_rms / ref_rms - 0.012) * 50.0)
        return y, t, q, "A", torch.zeros_like(t), gate_target

    # Classes B (negative control) & C (curved/faulted weak reflection packet)
    t_ax = np.arange(NT, dtype=np.float64)[:, None] * DT
    x_ax = np.arange(NX_TRAIN, dtype=np.float64)[None, :]
    f_np = np.fft.rfftfreq(NT, DT)

    # Low-HF geological background; 70% include coherent 22-35 Hz reflections down to a
    # RANDOM transition depth t_trans in [0.18, 0.68] s (mimicking Viking's shallow+mid
    # coherent zone extending to ~0.67 s, with zero 35-70 Hz below t_trans!).
    bg_1d = rng.normal(size=(NT, 1))
    f_cut = rng.uniform(8.5, 15.0)
    bg_lp = np.fft.irfft(np.fft.rfft(bg_1d, axis=0) * np.exp(-(f_np[:, None] / f_cut) ** 6), n=NT, axis=0)
    shift_x = rng.uniform(0.004, 0.012) * np.sin(x_ax[0] / rng.uniform(12.0, 26.0) + rng.uniform(0.0, 6.28))
    bg = np.stack([np.interp(t_ax[:, 0] + shift_x[j], t_ax[:, 0], bg_lp[:, 0]) for j in range(NX_TRAIN)], axis=1)

    t_trans = float(rng.uniform(0.18, 0.68))
    has_upper_zone = bool(rng.random() < 0.72)
    if has_upper_zone:
        sh = np.zeros((NT, NX_TRAIN), dtype=np.float64)
        n_lay = int(rng.integers(5, 12))
        for _ in range(n_lay):
            tc = rng.uniform(0.02, t_trans)
            dip_s = rng.uniform(-0.0006, 0.0006) * (x_ax - NX_TRAIN / 2.0)
            u_s = (np.pi * rng.uniform(22.0, 34.0) * (t_ax - tc - dip_s)) ** 2
            sh += rng.normal(0.0, 0.65) * (1.0 - 2.0 * u_s) * np.exp(-u_s)
        bg = bg / max(float(bg.std()), 1e-8) + 0.65 * sh / max(float(sh.std()), 1e-8)
    bg = bg / max(float(bg.std()), 1e-8)

    event = np.zeros_like(bg)
    if kind == "C":
        t_c_lo = max(0.62, t_trans + 0.12) if has_upper_zone else 0.58
        t_c_lo = min(t_c_lo, 0.80)
        t_c = rng.uniform(t_c_lo, 0.90)
        dip_c = rng.uniform(-0.0010, 0.0010) * (x_ax - NX_TRAIN / 2.0)
        curv_c = rng.uniform(0.007, 0.022) * np.sin(x_ax / rng.uniform(12.0, 28.0) + rng.uniform(0.0, 6.28))
        tau = t_c + dip_c + curv_c
        if rng.random() < 0.75:
            f_cut_x = int(rng.integers(14, NX_TRAIN - 14))
            tau = tau + rng.choice([-1.0, 1.0]) * rng.uniform(0.009, 0.028) * (x_ax >= f_cut_x)
        f_ev = rng.uniform(30.0, 44.0)
        u_ev = (np.pi * f_ev * (t_ax - tau)) ** 2
        wav_ev = (1.0 - 2.0 * u_ev) * np.exp(-u_ev)
        phi_ev = rng.uniform(-np.pi / 4.0, np.pi / 4.0)
        wav_ev = np.real(hilbert(wav_ev, axis=0) * np.exp(1j * phi_ev))
        amp_ev = rng.uniform(0.40, 0.95) * float(bg.std())
        event = wav_ev / max(float(np.abs(wav_ev).max()), 1e-8) * amp_ev

    target = torch.tensor(bg + event, dtype=torch.float32)
    ev_t = torch.tensor(event, dtype=torch.float32)
    q_opts = [(40.0, 40.0), (50.0, 50.0), (60.0, 60.0), (70.0, 40.0)]
    q = q_opts[int(rng.integers(len(q_opts)))] if rng.random() < 0.35 else (50.0, 50.0)
    a = inverse_on(NT, q[0], q[1], "cpu")[0]
    clean = a @ target

    n_raw = rng.normal(size=bg.shape)
    ngrp = int(rng.choice([0, 1, 1, 2]))
    if ngrp == 1:
        rho_n = float(rng.uniform(0.55, 0.85))
        n_raw = lfilter([1.0], [1.0, -rho_n], n_raw, axis=0)
    elif ngrp == 2:
        n_raw = resample_poly(n_raw[:251], 2, 1, axis=0)[:NT]
    snr_db = float(rng.uniform(13.0, 18.5))
    n_t = torch.tensor(n_raw, dtype=torch.float32)
    y = clean + n_t * (clean.norm() / n_t.norm().clamp_min(1e-8)) * (10.0 ** (-snr_db / 20.0))

    y_std = y.std().clamp_min(1e-8)
    y = y / y_std
    target = target / y_std
    ev_t = ev_t / y_std

    # Ground-truth gate target: 1 wherever true >21 Hz coherent background zone (<= t_trans)
    # OR weak event support exists; 0 strictly in the quiet deep zone (> t_trans without event)!
    t_sec = torch.arange(NT, dtype=torch.float32)[:, None] * DT
    if has_upper_zone:
        bg_zone = (1.0 - torch.sigmoid((t_sec - (t_trans + 0.03)) * 28.0)).expand(NT, NX_TRAIN)
    else:
        bg_zone = torch.zeros((NT, NX_TRAIN), dtype=torch.float32)

    if kind == "C":
        ev_env = F.max_pool1d(ev_t.abs().T[:, None], 25, 1, 12)[:, 0].T
        ev_thr = 0.14 * ev_t.abs().max().clamp_min(1e-6)
        ev_mask = (ev_env > ev_thr).float()
        gate_target = torch.maximum(bg_zone, ev_mask)
    else:
        gate_target = bg_zone

    return y, target, q, kind, ev_t, gate_target


def _margin_bce(logits: torch.Tensor, target: torch.Tensor, pos_margin: float = 1.5, neg_margin: float = 3.0) -> torch.Tensor:
    """Asymmetric margin-BCE so negative noise logits converge below -5 (g < 0.006)
    and positive coherent event logits converge above +2 (g > 0.88) purely via training."""
    pos_loss = F.softplus(-(logits - pos_margin))
    neg_loss = F.softplus(logits + neg_margin)
    return target * pos_loss + (1.0 - target) * neg_loss


def compute_loss(
    net: T102Network,
    sample_tuple,
    device: torch.device,
    cached: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    y, t, q, kind, ev, gate_target = sample_tuple
    y = y.to(device)
    t = t.to(device)
    ev = ev.to(device)
    gate_target = gate_target.to(device)  # [nt, nx]

    pred, aux = net(y, q, cached=cached)
    err = pred - t
    hf_err = _band_dev(err)
    hf_pred = _band_dev(pred)
    hf_t = _band_dev(t)

    r_depth = 0.6 + torch.linspace(0.0, 1.0, len(y), device=device)[:, None]
    base_loss = (r_depth * (err.square() + 1.45 * hf_err.square())).mean()
    base_loss = base_loss + 0.06 * torch.diff(err, dim=1).square().mean()

    if kind == "A":
        loss = base_loss + 0.03 * hf_err.square().mean() / (0.04 + hf_t.square().mean())
        if aux["logits"] is not None:
            w_a = 1.0 + 4.0 * gate_target
            loss = loss + 0.08 * (w_a * _margin_bce(aux["logits"], gate_target, pos_margin=2.0, neg_margin=1.5)).mean()
        return loss

    if kind == "B":
        empty_mask = (1.0 - gate_target).clamp(0.0, 1.0)
        deep_empty = empty_mask[300:]
        false_hf_mse = (empty_mask * hf_pred.square()).mean() + 2.0 * (deep_empty * hf_pred[300:].square()).mean()
        false_hf_rms = torch.sqrt((deep_empty * hf_pred[300:].square()).mean() + 1e-8)
        loss = base_loss + 2.2 * false_hf_mse + 0.9 * false_hf_rms
        if aux["logits"] is not None:
            w_bce = 1.0 + 6.0 * empty_mask + 2.5 * gate_target
            loss = loss + 0.24 * (w_bce * _margin_bce(aux["logits"], gate_target, pos_margin=1.8, neg_margin=3.3)).mean()
        return loss

    # Class C: weak curved/faulted reflection packet
    empty_mask = (1.0 - gate_target).clamp(0.0, 1.0)
    deep_empty = empty_mask[300:]
    false_hf_mse = (empty_mask * hf_pred.square()).mean() + 2.0 * (deep_empty * hf_pred[300:].square()).mean()
    false_hf_rms = torch.sqrt((deep_empty * hf_pred[300:].square()).mean() + 1e-8)

    # In-phase complex spectral projection fidelity loss on the weak event
    hf_ev = _band_dev(ev)
    ev_env = F.max_pool1d(ev.abs().T[:, None], 25, 1, 12)[:, 0].T
    ev_support = (ev_env > 0.14 * ev.abs().max().clamp_min(1e-6)).float()
    u_spec = torch.fft.rfft(ev_support * hf_ev, dim=0)
    v_spec = torch.fft.rfft(ev_support * hf_pred, dim=0)
    u_pow = u_spec.abs().square().sum(0) + 1e-5
    proj_re = (u_spec.conj() * v_spec).real.sum(0) / u_pow
    proj_im = (u_spec.conj() * v_spec).imag.sum(0) / u_pow
    orth_err = (v_spec - u_spec).abs().square().sum(0) / u_pow
    proj_loss = ((1.0 - proj_re).square() + proj_im.square() + 0.35 * orth_err).mean()

    a = inverse_on(len(y), q[0], q[1], str(device))[0]
    fwd_ref = a @ (ev_support * ev)
    fwd_err = a @ (ev_support * err)
    fwd_loss = fwd_err.square().mean() / (fwd_ref.square().mean() + 1e-4)

    loss = base_loss + 1.8 * false_hf_mse + 0.7 * false_hf_rms + 0.55 * proj_loss + 0.06 * fwd_loss
    if aux["logits"] is not None:
        w_bce = 2.4 * empty_mask + 38.0 * ev_support + 2.0 * (gate_target - ev_support).clamp(0.0, 1.0) + 1.0
        loss = loss + 0.22 * (w_bce * _margin_bce(aux["logits"], gate_target, pos_margin=2.2, neg_margin=3.1)).mean()
    return loss


def build_optimizer(net: T102Network):
    # Physically pruned core is frozen at exact pruned T10.1 weights; train mask & CoherentGate.
    net.core.requires_grad_(False)
    groups = [dict(params=net.mask.parameters(), lr=1e-4)]
    if hasattr(net, "coherent_gate"):
        groups.append(dict(params=net.coherent_gate.parameters(), lr=5e-3))
    return torch.optim.AdamW(groups, weight_decay=3e-4)


def train_seed(
    seed: int,
    updates: int,
    device_str: str,
    variants: Tuple[str, ...] = ("pruned", "no_asym", "full"),
):
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        torch.set_num_threads(4)

    # Disjoint validation set: 40 samples (22 A, 8 B, 10 C = exact 55%/20%/25%)
    val_kinds = ["A"] * 22 + ["B"] * 8 + ["C"] * 10
    val_set = [make_sample(stream_id=777, idx=i, forced_kind=k) for i, k in enumerate(val_kinds)]

    nets = {v: init_from_t101(seed, variant=v, gate_seed=seed + 1000).to(device) for v in variants}
    if "no_asym" in nets and "full" in nets:
        nets["no_asym"].coherent_gate.load_state_dict(nets["full"].coherent_gate.state_dict())

    ref_net = nets["full"] if "full" in nets else nets[variants[0]]
    ref_net.eval()
    # Precompute frozen-core outputs & coherence features for validation set once (shared identically across arms!)
    val_cached = [ref_net.precompute_frozen_inputs(vs[0].to(device), vs[2]) for vs in val_set]

    opts = {v: build_optimizer(nets[v]) for v in variants}
    scheds = {v: torch.optim.lr_scheduler.CosineAnnealingLR(opts[v], updates, eta_min=2e-5) for v in variants}
    best_val = {v: float("inf") for v in variants}
    best_step = {v: 0 for v in variants}

    # Exact 55% A / 20% B / 25% C stratified 20-sample cycle grouped into 5 updates of 4 samples:
    # Each 4-sample micro-batch always contains A + (B or C) so gradients never oscillate!
    batch_schedule = [
        ("A", "A", "B", "C"),  # 2A, 1B, 1C
        ("A", "A", "B", "C"),  # 2A, 1B, 1C
        ("A", "A", "B", "C"),  # 2A, 1B, 1C
        ("A", "A", "B", "C"),  # 2A, 1B, 1C
        ("A", "A", "A", "C"),  # 3A, 0B, 1C -> total per 20: 11A (55%), 4B (20%), 5C (25%)!
    ]

    log_path = RESULTS_DIR / f"train_curve_{seed}.csv"
    t0 = time.monotonic()
    eval_points = sorted(set([1, 25, updates] + list(range(50, updates + 1, 50))))
    sample_idx = 0

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "samples_seen", "seconds", "variant", "train_loss", "val_loss", "val_A", "val_B", "val_C"])
        for upd in range(1, updates + 1):
            kinds_batch = batch_schedule[(upd - 1) % len(batch_schedule)]
            batch_samples = []
            batch_cached = []
            for k in kinds_batch:
                sample_idx += 1
                s = make_sample(stream_id=seed, idx=sample_idx, forced_kind=k)
                ref_net.eval()
                c = ref_net.precompute_frozen_inputs(s[0].to(device), s[2])
                batch_samples.append(s)
                batch_cached.append(c)

            for v in variants:
                net = nets[v]
                opt = opts[v]
                net.train()
                net.core.eval()
                opt.zero_grad(set_to_none=True)
                acc_loss = 0.0
                for s, c in zip(batch_samples, batch_cached):
                    loss = compute_loss(net, s, device, cached=c) / float(len(batch_samples))
                    loss.backward()
                    acc_loss += float(loss.item())
                torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
                opt.step()
                scheds[v].step()

                if upd in eval_points:
                    net.eval()
                    with torch.no_grad():
                        by_k = {"A": [], "B": [], "C": []}
                        for vs, vc in zip(val_set, val_cached):
                            vl = float(compute_loss(net, vs, device, cached=vc).item())
                            by_k[vs[3]].append(vl)
                        v_all = float(np.mean(by_k["A"] + by_k["B"] + by_k["C"]))
                        vA, vB, vC = (float(np.mean(by_k[k])) for k in ("A", "B", "C"))
                    elapsed = round(time.monotonic() - t0, 1)
                    writer.writerow([upd, sample_idx, elapsed, v, round(acc_loss, 6), round(v_all, 6), round(vA, 6), round(vB, 6), round(vC, 6)])
                    f.flush()
                    if v_all < best_val[v]:
                        best_val[v] = v_all
                        best_step[v] = upd
                        ck = dict(
                            seed=seed,
                            variant=v,
                            update=upd,
                            samples_seen=sample_idx,
                            updates_total=updates,
                            val_loss=v_all,
                            weights={k: val.detach().cpu() for k, val in net.state_dict().items()},
                        )
                        torch.save(ck, WEIGHTS_DIR / f"{v}_{seed}.pt")
                    print(
                        f"[seed={seed} upd={upd:3d}/{updates} ({sample_idx:4d} samp) {elapsed:5.1f}s] {v:8s} "
                        f"train={acc_loss:.4f} val={v_all:.4f} (A={vA:.4f} B={vB:.4f} C={vC:.4f}) best={best_val[v]:.4f}@{best_step[v]}",
                        flush=True,
                    )

    meta_path = RESULTS_DIR / f"train_meta_{seed}.json"
    meta_path.write_text(
        json.dumps(
            dict(
                seed=seed,
                updates=updates,
                samples_total=sample_idx,
                device=device_str,
                seconds=round(time.monotonic() - t0, 2),
                best_val=best_val,
                best_step=best_step,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--updates", type=int, default=220, help="Stratified 4-sample optimizer updates (220 = 880 samples)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--variants", type=str, nargs="+", default=["pruned", "no_asym", "full"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        torch.set_num_threads(4)
        dev = torch.device("cpu")
        for v in args.variants:
            net = init_from_t101(91, v)
            opt = build_optimizer(net)
            for k in ("A", "B", "C"):
                s = make_sample(999, 1, forced_kind=k)
                net.eval()
                c = net.precompute_frozen_inputs(s[0].to(dev), s[2])
                net.train()
                net.core.eval()
                opt.zero_grad(set_to_none=True)
                l = compute_loss(net, s, dev, cached=c)
                l.backward()
                gn = float(torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True))
                opt.step()
                print(f"[Smoke] {v:8s} class={k} loss={l.item():.4f} grad_norm={gn:.4f}", flush=True)
        print("[Smoke] ALL TRAINING SMOKE CHECKS PASSED.")
        return

    for s in args.seeds:
        train_seed(s, args.updates, args.device, tuple(args.variants))


if __name__ == "__main__":
    main()
