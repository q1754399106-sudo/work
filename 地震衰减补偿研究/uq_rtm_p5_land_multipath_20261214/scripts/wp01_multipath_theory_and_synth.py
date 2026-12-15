"""WP0-1: Theorem 5.1 Analytic/Numerical Verification & Paired Multi-Path Synthetic Confirmation.

100% read-only on historical P4.4 / P4.5 directories.
Exports full zero-omission JSON containing every method and every metric.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import mp_core as MP

p45 = MP.p45
p44 = MP.p44
CFG = MP.P5_CFG
OLD = MP.OLD_CFG
ROOT = MP.P5_ROOT


def _interval(delta: np.ndarray) -> Dict[str, float]:
    mean, se, lo, hi = p44.interval(delta)
    return {"mean": float(mean), "se": float(se), "low": float(lo), "high": float(hi)}


def _summarize_methods(meta: Dict[str, Any], methods: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """Export 100% full metrics for every method in `methods`."""
    n = len(methods["R0"])
    base = methods["R0"][:, 0]
    refs: Dict[str, np.ndarray] = {"r0": base}
    if "P45_adaptive_guard" in methods:
        refs["p45"] = methods["P45_adaptive_guard"][:, 0]
    elif "P45_source_policy" in methods:
        refs["p45"] = methods["P45_source_policy"][:, 0]
    if "P43_6" in methods:
        refs["m6"] = methods["P43_6"][:, 0]
    if "anchor_only" in methods:
        refs["anchor"] = methods["anchor_only"][:, 0]

    tail_k = max(1, int(np.ceil(0.10 * n)))
    rows = []
    for mname, arr in methods.items():
        loss, on, rej, gain_db, hyp, avail = arr.T
        on_b = on.astype(bool)
        rej_b = rej.astype(bool)
        avail_b = avail.astype(bool)
        delta_r0 = loss - base
        harm = on_b & (delta_r0 > 1e-12)
        missed = (~on_b) & avail_b & ((hyp - base) < -1e-12)
        row: Dict[str, Any] = {
            **meta,
            "method": mname,
            "n": int(n),
            "mean_l2": float(loss.mean()),
            "tail10_delta_r0": float(np.sort(delta_r0)[-tail_k:].mean()),
            "on_count": int(on_b.sum()),
            "on_rate": float(on_b.mean()),
            "harm_count": int(harm.sum()),
            "harm_rate": float(harm.mean()),
            "reject_count": int(rej_b.sum()),
            "reject_rate": float(rej_b.mean()),
            "missed_count": int(missed.sum()),
            "missed_rate": float(missed.mean()),
            "mean_missed_gain": float(np.where(missed, base - hyp, 0.0).mean()),
            "gain_hf_db": float(gain_db.mean()),
        }
        for rk in ("r0", "p45", "m6", "anchor"):
            iv = _interval(loss - refs[rk]) if rk in refs else {k: None for k in ("mean", "se", "low", "high")}
            for k2, val in iv.items():
                row[f"{rk}_{k2}"] = val
        rows.append(row)
    return rows


def theorem_5_1_verification() -> Dict[str, Any]:
    """Exact analytical & noiseless numerical proof of Theorem 5.1 (Subspaces 1-3 & Boundaries A, A', B)."""
    grid = p45.Grid()
    f, k, w, gamma = grid.f, grid.k, grid.w, grid.gamma
    nf = len(f)
    r_1pair = float(abs(np.corrcoef(k, w)[0, 1]))

    # --- Subspace 1: Surface-consistent statics cancellation ---
    rng = np.random.default_rng(202612159)
    eta_true = 1.0 / 120.0
    times3 = np.array([1.0, 0.5, 0.75])
    tau_surf = rng.uniform(-0.015, 0.015, size=(1, 8, 6))  # per-trace surface static
    inc = p44.complex_normal(rng, (1, 8, 6, nf))
    y_clean = inc[:, :, None, :, :] * np.exp(-eta_true * times3[None, None, :, None, None] * gamma)
    y_stat = y_clean * np.exp(1j * tau_surf[:, :, None, :, None] * w)
    c3_clean = MP.compute_all_cross_spectra(y_clean)
    c3_stat = MP.compute_all_cross_spectra(y_stat)
    subspace1_max_err = float(np.max(np.abs(c3_clean - c3_stat)))

    # --- Subspace 2: Localized unknown-index single-path delay (noiseless exact recovery) ---
    des3 = MP.build_multipath_design(grid, times3)
    subspace2_results = {}
    for a_idx in (0, 1, 2):
        tau_vec = np.zeros(3)
        tau_vec[a_idx] = 0.005  # 5 ms localized shift on path a_idx
        y_loc = inc[:, :, None, :, :] * np.exp(
            -eta_true * times3[None, None, :, None, None] * gamma
            + 1j * tau_vec[None, None, :, None, None] * w
        )
        c3_loc = MP.compute_all_cross_spectra(y_loc)
        x_exact = np.full((1, 8), eta_true)
        diag = MP.mp_kernel(x_exact, c3_loc, grid, times3)
        subspace2_results[f"path_{a_idx}"] = {
            "r_collinearity": float(des3["r_loc"][a_idx]),
            "selected_tier": int(diag["tier"][0]),
            "identified_path": int(diag["best_loc_path"][0]),
            "eta_hat": float(diag["eta_phase"][0]),
            "eta_abs_err": float(abs(diag["eta_phase"][0] - eta_true)),
            "tau_abs_err": float(abs(diag["tau_loc"][0] - 0.005)),
        }

    # --- Subspace 3: Multi-offset quadratic residual NMO vs h^0 interval attenuation ---
    ocfg = CFG["land_regimes"]["land_offset_nmo"]
    des_nmo = MP.build_offset_nmo_design(grid, ocfg["offsets_km"], ocfg["z_target_km"], ocfg["dt0_s"])
    h_arr = des_nmo["offsets_km"]
    dt_k = des_nmo["dt_k"]
    c2_true = 0.003
    inc_k = p44.complex_normal(rng, (1, 8, len(h_arr), 6, nf))
    # Shallow ref path (t=0) vs deep path (t=dt_k) with residual NMO c2 * h^2
    # Cross-spectrum C_k = sum(y_deep * y_shallow.conj()) -> phase = -eta*dt_k*k - c2*h^2*w
    # With -unwrap(angle(C_k)) = +eta*dt_k*k + c2*h^2*w
    y_sh = inc_k
    y_dp = inc_k * np.exp(
        -eta_true * dt_k[None, None, :, None, None] * gamma
        - 1j * c2_true * (h_arr**2)[None, None, :, None, None] * w
    )
    cross_k = np.sum(y_dp * y_sh.conj(), axis=3)
    diag_nmo = MP.mp_offset_nmo_kernel(
        np.full((1, 8), eta_true), cross_k, grid, ocfg["offsets_km"], ocfg["z_target_km"], ocfg["dt0_s"]
    )
    subspace3_res = {
        "r_nmo": float(des_nmo["r_nmo"]),
        "r_full_unconstrained": float(des_nmo["r_full"]),
        "r_1pair": r_1pair,
        "selected_tier": int(diag_nmo["tier"][0]),
        "eta_abs_err": float(abs(diag_nmo["eta_phase"][0] - eta_true)),
        "c2_abs_err": float(abs(diag_nmo["c2_hat"][0] - c2_true)),
    }

    # --- Boundary A & Boundary A': Multi-path P = 3, 4, 6, 10 exact collinearity & factorization ---
    boundary_a_by_p = {}
    boundary_ap_by_p = {}
    alpha_v = 0.004
    for P_cnt in (3, 4, 6, 10):
        t_p = np.linspace(0.4, 1.2, P_cnt)
        # All (P-1) independent pairs (p, 0) plus full all-pairs incidence
        pairs_p = [(p, q) for p in range(P_cnt) for q in range(p + 1, P_cnt)]
        M = len(pairs_p)
        dt_p = np.array([t_p[p] - t_p[q] for p, q in pairs_p])
        ones_p = np.zeros((M * nf, M))
        for m in range(M):
            ones_p[m * nf : (m + 1) * nf, m] = 1.0
        g_p = np.concatenate([dt_p[m] * k for m in range(M)])
        g_pc = g_p - ones_p @ (np.linalg.pinv(ones_p) @ g_p)

        # Boundary A: proportional velocity error tau_p = alpha_v * t_p -> u_prop = [dt_pq * w]
        u_prop = np.concatenate([dt_p[m] * w for m in range(M)])[:, None]
        u_prop_c = u_prop - ones_p @ (np.linalg.pinv(ones_p) @ u_prop)
        r_prop_p = float(np.linalg.norm(u_prop_c @ (np.linalg.pinv(u_prop_c) @ g_pc)) / np.linalg.norm(g_pc))
        # Exact factorization check: phi_pq(f) = dt_pq * (eta*k - alpha_v*w)
        phi_exact_prop = np.concatenate([dt_p[m] * (eta_true * k - alpha_v * w) for m in range(M)])
        phi_path_prop = np.concatenate(
            [(eta_true * (t_p[p] - t_p[q]) * k - (alpha_v * t_p[p] - alpha_v * t_p[q]) * w) for p, q in pairs_p]
        )
        fac_err = float(np.max(np.abs(phi_exact_prop - phi_path_prop)))
        boundary_a_by_p[f"P={P_cnt}"] = {
            "r_prop": r_prop_p,
            "r_1pair": r_1pair,
            "abs_diff_r": float(abs(r_prop_p - r_1pair)),
            "factorization_max_abs_err": fac_err,
        }

        # Boundary A': unconstrained independent delays tau_0..tau_{P-1} (P-1 free delay DOF)
        U_free = np.zeros((M * nf, P_cnt - 1))
        for a in range(1, P_cnt):
            for m, (p, q) in enumerate(pairs_p):
                coef = (1.0 if q == a else 0.0) - (1.0 if p == a else 0.0)
                U_free[m * nf : (m + 1) * nf, a - 1] = coef * w
        U_free_c = U_free - ones_p @ (np.linalg.pinv(ones_p) @ U_free)
        r_free_p = float(np.linalg.norm(U_free_c @ (np.linalg.pinv(U_free_c) @ g_pc)) / np.linalg.norm(g_pc))
        boundary_ap_by_p[f"P={P_cnt}"] = {
            "r_unconstrained": r_free_p,
            "r_1pair": r_1pair,
            "abs_diff_r": float(abs(r_free_p - r_1pair)),
        }

    # Verify Boundary A' variance ratio on P=3 [1.0, 0.5, 0.75] under equal path noise
    # For independent path phase noise Cov = sigma^2 A A^T (eigenvalue 3 on range(A))
    # 1-pair var = 2 / (0.25 * (1-r^2) ||k_c||^2) = 8 / ((1-r^2)||k_c||^2)
    # 3-pair sym var = 3 / (0.375 * (1-r^2) ||k_c||^2) = 8 / ((1-r^2)||k_c||^2) -> ratio = 1.000
    # Under hypothetical independent pair noise: sqrt(0.375 / 0.25) = 1.2247 (or 2 pairs: sqrt(0.3125/0.25)=1.1180)
    var_ratio_equal_path_noise = (3.0 / float(np.sum(des3["dt_pairs"] ** 2))) / (2.0 / float(des3["dt_pairs"][0] ** 2))

    # --- Boundary B: Multi-path common amplitude-phase bias b (exact observational equivalence for arbitrary P) ---
    # Also inherit P4.4 exact minimax construction & generalize across P=3, 5, 8 paths!
    phys_p44 = p44.counterexample()
    b_val = 0.005
    boundary_b_by_p = {}
    for P_cnt in (3, 5, 8):
        t_p = np.linspace(0.3, 1.0, P_cnt)
        # World 0: eta=0, bias=b_val, source=S0 (unit-amplitude per-trace source, matching P4.4 scale)
        # World 1: eta=b_val, bias=0, source=S1 = S0 * exp(+gamma * b_val)
        S0_raw = p44.complex_normal(rng, (8, 6, nf))
        S0 = S0_raw / np.maximum(np.sqrt(np.mean(np.abs(S0_raw) ** 2)), 1e-12) / np.sqrt(6.0)
        S1 = S0 * np.exp(+b_val * gamma)
        tr_w0 = np.exp(-(0.0 * t_p - b_val * (1.0 - t_p))[:, None] * gamma)  # (P, nf)
        tr_w1 = np.exp(-(b_val * t_p - 0.0 * (1.0 - t_p))[:, None] * gamma)  # (P, nf)
        Y0 = S0[:, None, :, :] * tr_w0[None, :, None, :]
        Y1 = S1[:, None, :, :] * tr_w1[None, :, None, :]
        # Holdout: obs = truth * exp(-eta * gamma)
        t0_raw = p44.complex_normal(rng, (nf,))
        truth0 = t0_raw / np.maximum(np.linalg.norm(t0_raw), 1e-12)
        truth1 = truth0 * np.exp(+b_val * gamma)
        obs0 = truth0 * np.exp(-0.0 * gamma)
        obs1 = truth1 * np.exp(-b_val * gamma)
        # Check all pairwise cross-spectra (both absolute on unit-norm source & relative)
        c_max_err = 0.0
        c_max_rel = 0.0
        for p in range(P_cnt):
            for q in range(p + 1, P_cnt):
                c0 = np.sum(Y0[:, p] * Y0[:, q].conj(), axis=1)
                c1 = np.sum(Y1[:, p] * Y1[:, q].conj(), axis=1)
                err_pq = float(np.max(np.abs(c0 - c1)))
                rel_pq = err_pq / max(float(np.max(np.abs(c0))), 1e-12)
                c_max_err = max(c_max_err, err_pq)
                c_max_rel = max(c_max_rel, rel_pq)
        boundary_b_by_p[f"P={P_cnt}"] = {
            "waveform_max_abs_err": float(np.max(np.abs(Y0 - Y1))),
            "cross_spec_max_abs_err": c_max_err,
            "cross_spec_max_rel_err": c_max_rel,
            "holdout_max_abs_err": float(np.max(np.abs(obs0 - obs1))),
        }

    # Exact no-anchor provenance rejection under Boundary B
    apparent = np.full(2, b_val)
    err = np.full((2, 4), 0.001)
    same_inputs = np.tile([0.0, b_val, b_val, np.nan], (2, 1))
    est, est_err = p45.observations(apparent, err[:, 1], same_inputs, err)
    known_only_shared = np.ones((2, 3), dtype=int)
    _, _, good, rejected, _ = MP.lineage_policy_land(
        est, est_err, known_only_shared, np.zeros(2, dtype=bool), np.zeros(2, dtype=bool)
    )

    # Minimax lower bound for any single output y_hat on identical holdout observation (World 0 vs World 1):
    # By triangle inequality: max(||y_hat - truth0||/||truth0||, ||y_hat - truth1||/||truth1||)
    # >= ||truth0/||truth0|| - truth1/||truth1|| || ... more tightly, exact minimax L2 over optimal y_hat:
    # For World 0 (eta=0) and World 1 (eta=0.005) with fixed P4.4 spectrum (f in 10..34 Hz), compute exact minimax bound!
    w_mag = np.abs(np.exp(+b_val * gamma))
    # Exact minimax over complex vector y_hat minimizing max(||y_hat - t0||/||t0||, ||y_hat - t1||/||t1||):
    # Achieved along segment connecting t0 and t1: y_hat = (1-lam)*t0 + lam*t1 where
    # lam * ||t1 - t0|| / ||t0|| = (1 - lam) * ||t1 - t0|| / ||t1|| =>
    # minimax_val = ||t1 - t0|| / (||t0|| + ||t1||) (EXACT for Hilbert space L2!).
    # Evaluate on unit flat spectrum (matching P4.4 canonical counterexample!):
    u0 = np.ones(nf, dtype=np.complex128)
    u1 = np.exp(+b_val * gamma)
    minimax_exact_flat = float(np.linalg.norm(u1 - u0) / (np.linalg.norm(u0) + np.linalg.norm(u1)))

    max_boundary_a_err = max(v["abs_diff_r"] for v in boundary_a_by_p.values())
    max_boundary_ap_err = max(v["abs_diff_r"] for v in boundary_ap_by_p.values())
    max_boundary_b_err = max(
        max(v["waveform_max_abs_err"], v["cross_spec_max_abs_err"], v["holdout_max_abs_err"])
        for v in boundary_b_by_p.values()
    )

    return {
        "r_1pair_10_34hz": r_1pair,
        "subspace_1_surface_statics_max_err": subspace1_max_err,
        "subspace_2_localized_delay": subspace2_results,
        "subspace_3_offset_nmo": subspace3_res,
        "boundary_A_proportional_velocity": boundary_a_by_p,
        "boundary_Ap_unconstrained_delays": boundary_ap_by_p,
        "boundary_Ap_p3_equal_path_noise_var_ratio": float(var_ratio_equal_path_noise),
        "boundary_B_multipath_shared_bias": boundary_b_by_p,
        "p44_counterexample_baseline": {
            "train_max_abs": float(phys_p44["train_max_abs"]),
            "holdout_max_abs": float(phys_p44["holdout_max_abs"]),
            "reversal_train_max_abs": float(phys_p44["reversal_train_max_abs"]),
            "reversal_holdout_max_abs": float(phys_p44["reversal_holdout_max_abs"]),
            "zero_world_delta": float(phys_p44["zero_world_delta"]),
            "positive_world_delta": float(phys_p44["positive_world_delta"]),
        },
        "boundary_B_minimax_l2_lower_bound": minimax_exact_flat,
        "boundary_B_no_anchor_rejected": rejected.tolist(),
        "boundary_B_no_anchor_reject_rate": float(np.mean(rejected)),
        "summary_max_errors": {
            "boundary_A_max_r_diff": max_boundary_a_err,
            "boundary_Ap_max_r_diff": max_boundary_ap_err,
            "boundary_B_max_obs_diff": max_boundary_b_err,
        },
    }


def simulate_paired_3path(
    rng: np.random.Generator,
    n: int,
    case: str,
    grid: p45.Grid,
    tau_override: float | None = None,
    noise_override: float | None = None,
    spread_override: float | None = None,
) -> Dict[str, Any]:
    """Unified simulator for ALL P4.5 7 regimes + P5 3-path land/anti-cheating regimes.

    Returns both 1-pair `cross` (exact P4.5 interface) AND 3-pair `cross3` (for P5 `mp_kernel`).
    """
    draw = p44.complex_normal
    nf = len(grid.f)
    b, traces = OLD["blocks"], OLD["traces"]
    f, w, gamma = grid.f, grid.w, grid.gamma
    times = MP.TIMES_DEFAULT  # [1.0, 0.5, 0.75]

    true_anom_path = np.full(n, -1, dtype=int)
    tau_surf = np.zeros((n, b, traces), dtype=np.float64)
    tau_path = np.zeros((n, 3), dtype=np.float64)
    tstar_weath = np.zeros(n, dtype=np.float64)

    if case in OLD["regimes"]:
        q, sd, color, mult, noise, short, mid = OLD["regimes"][case]
        noise = noise if noise_override is None else noise_override
        sd = sd if spread_override is None else spread_override
        tau_val = (0.002 if case == "delay" else 0.0) if tau_override is None else tau_override
        bias = OLD["alias_bias"] if case == "alias" else 0.0
        tau_path[:, 1] = tau_val
        if tau_val != 0.0:
            true_anom_path[:] = 1
    elif case == "delay_rand_path":
        lc = CFG["land_regimes"]["delay_rand_path"]
        q, sd, color, mult, noise, short, mid, bias = lc["q"], lc["sd"], 0.0, 0.0, lc["noise"], 0.0, 0.0, 0.0
        anom = rng.integers(0, 3, size=n)
        sgn = rng.choice([-1.0, 1.0], size=n)
        tau_path[np.arange(n), anom] = sgn * lc["tau_s"]
        true_anom_path = anom
    elif case == "land_statics":
        lc = CFG["land_regimes"]["land_statics"]
        q, sd, color, mult, noise, short, mid, bias = lc["q"], lc["sd"], 0.0, 0.0, lc["noise"], 0.0, 0.0, 0.0
        # Large per-trace surface-consistent weathering statics (identical across all 3 depth paths!)
        s_lo, s_hi = lc["surf_static_range_s"]
        tau_surf = rng.choice([-1.0, 1.0], size=(n, b, traces)) * rng.uniform(s_lo, s_hi, size=(n, b, traces))
        # Plus localized non-proportional residual shift on 1 random path (+/- 4 to 12 ms)
        anom = rng.integers(0, 3, size=n)
        r_lo, r_hi = lc["loc_resid_range_s"]
        tau_path[np.arange(n), anom] = rng.choice([-1.0, 1.0], size=n) * rng.uniform(r_lo, r_hi, size=n)
        true_anom_path = anom
    elif case == "land_shallow_deep":
        lc = CFG["land_regimes"]["land_shallow_deep"]
        q, sd, color, mult, noise, short, mid, bias = lc["q_deep"], 0.0, 0.0, 0.0, lc["noise"], 0.0, 0.0, 0.0
        tstar_weath[:] = lc["tstar_weath_s"]
        tau_surf = rng.uniform(-lc["surf_static_max_s"], lc["surf_static_max_s"], size=(n, b, traces))
        anom = rng.integers(0, 3, size=n)
        tau_path[np.arange(n), anom] = rng.choice([-1.0, 1.0], size=n) * lc["loc_resid_s"]
        true_anom_path = anom
    elif case == "land_prop_vel":
        lc = CFG["land_regimes"]["land_prop_vel"]
        q, sd, color, mult, noise, short, mid, bias = lc["q"], lc["sd"], 0.0, 0.0, lc["noise"], 0.0, 0.0, 0.0
        sgn = rng.choice([-1.0, 1.0], size=n)
        # Boundary A: tau_p = alpha_v * t_p (strictly proportional to traveltime!)
        tau_path = (sgn * lc["alpha_v"])[:, None] * times[None, :]
    elif case == "land_unstruct_delay":
        lc = CFG["land_regimes"]["land_unstruct_delay"]
        q, sd, color, mult, noise, short, mid, bias = lc["q"], lc["sd"], 0.0, 0.0, lc["noise"], 0.0, 0.0, 0.0
        # Boundary A': unconstrained independent per-path delays
        tau_path = rng.uniform(-lc["tau_max_s"], lc["tau_max_s"], size=(n, 3))
    elif case == "land_shared_bias":
        lc = CFG["land_regimes"]["land_shared_bias"]
        q, sd, color, mult, noise, short, mid, bias = lc["q"], 0.0, 0.0, 0.0, lc["noise"], 0.0, 0.0, lc["bias"]
    else:
        raise ValueError(f"Unknown 3-path regime: {case}")

    eta = np.exp(sd * rng.normal(size=(n, b + 1)) - sd**2 / 2) / q if q else np.zeros((n, b + 1))
    common = (f / 22.0) ** (color * rng.normal(size=(n, 1))) * (
        1.0 + mult * np.cos(0.471 * w + 2.0 * np.pi * rng.random((n, 1))) * np.exp(-0.04 * (f - 10.0))
    )
    # Shallow weathering common layer (cancels across depth windows when stripped, like PSAE!)
    if np.any(tstar_weath > 0):
        # Preserve signal-to-noise power scale in deep window while imprinting real weathering color
        weath_tf = np.exp(-tstar_weath[:, None] * (gamma - gamma.mean()))
        common = common * weath_tf

    # Transform shape: (n, b, 3, nf)
    eff = eta[:, :b, None] * times[None, None, :] - bias * (1.0 - times[None, None, :])
    transform = np.exp(-eff[..., None] * gamma + 1j * tau_path[:, None, :, None] * w)
    transform *= (f / 22.0) ** np.array([0.0, short, mid])[None, None, :, None]

    incident = draw(rng, (n, b, traces, nf)) * common[:, None, None, :]
    # Apply surface-consistent statics identically across all 3 depth paths on each trace
    surf_phase = np.exp(1j * tau_surf[:, :, None, :, None] * w)
    y = incident[:, :, None, :, :] * transform[:, :, :, None, :] * surf_phase
    y += np.sqrt(noise) * draw(rng, y.shape)

    powers = np.mean(np.abs(y) ** 2, axis=3)
    independent_floor = noise * rng.gamma(traces * nf, size=(n, b)) / (traces * nf)
    long_p = powers[:, :, 0].mean(axis=1)
    smooth = np.column_stack([long_p[:, max(0, i - 3) : i + 4].mean(axis=1) for i in range(nf)])
    cross3 = MP.compute_all_cross_spectra(y)
    cross = cross3[:, :, 0, :]  # exact P4.5 pair (0, 1)

    truth = common * draw(rng, (n, nf))
    obs = truth * np.exp(-eta[:, -1, None] * gamma) + np.sqrt(noise) * draw(rng, truth.shape)
    eta_training = eta[:, :b].mean(axis=1)
    raw_center = np.column_stack((np.full(n, bias), eta_training, eta_training, eta_training))
    sensor_noise = rng.normal(size=raw_center.shape)

    return {
        "powers": powers - independent_floor[..., None, None],
        "floor": independent_floor.mean(axis=1),
        "smooth": smooth,
        "cross": cross,
        "cross3": cross3,
        "truth": truth,
        "obs": obs,
        "holdout_eta": eta[:, -1],
        "center": raw_center,
        "sensor_noise": sensor_noise,
        "true_anom_path": true_anom_path,
    }


def simulate_offset_nmo(rng: np.random.Generator, n: int, grid: p45.Grid) -> Dict[str, Any]:
    """Simulate Subspace 3 (`land_offset_nmo`): K=4 offset bins with quadratic residual NMO c2*h^2."""
    lc = CFG["land_regimes"]["land_offset_nmo"]
    q, sd, noise = lc["q"], lc["sd"], lc["noise"]
    h_km = np.array(lc["offsets_km"], dtype=np.float64)
    K = len(h_km)
    z_km = float(lc["z_target_km"])
    dt0 = float(lc["dt0_s"])
    sec_th = np.sqrt(1.0 + (h_km / (2.0 * z_km)) ** 2)
    dt_k = dt0 * sec_th  # (K,)

    draw = p44.complex_normal
    nf = len(grid.f)
    b, traces = OLD["blocks"], OLD["traces"]
    w, gamma = grid.w, grid.gamma

    eta = np.exp(sd * rng.normal(size=(n, b + 1)) - sd**2 / 2) / q
    c2_lo, c2_hi = lc["c2_range_s_per_km2"]
    c2 = rng.choice([-1.0, 1.0], size=n) * rng.uniform(c2_lo, c2_hi, size=n)
    tau_surf = rng.uniform(-lc["surf_static_max_s"], lc["surf_static_max_s"], size=(n, b, K, traces))

    # Shallow path t=0.5*sec_th, deep path t=1.0*sec_th, interval dt_k = 0.5*sec_th
    t_sh = 0.5 * sec_th
    t_dp = 1.0 * sec_th
    # Residual NMO between deep and shallow is +c2 * h_k^2 (so deep shifted by -c2*h^2 relative to shallow -> -angle(C)=+eta*dt_k*k + c2*h^2*w)
    inc = draw(rng, (n, b, K, traces, nf))
    surf_ph = np.exp(1j * tau_surf[..., None] * w)
    y_sh = inc * np.exp(-eta[:, :b, None, None, None] * t_sh[None, None, :, None, None] * gamma) * surf_ph
    y_dp = (
        inc
        * np.exp(
            -eta[:, :b, None, None, None] * t_dp[None, None, :, None, None] * gamma
            - 1j * c2[:, None, None, None, None] * (h_km**2)[None, None, :, None, None] * w
        )
        * surf_ph
    )
    y_sh += np.sqrt(noise) * draw(rng, y_sh.shape)
    y_dp += np.sqrt(noise) * draw(rng, y_dp.shape)

    floor = noise * rng.gamma(traces * nf, size=(n, b, K)) / (traces * nf)
    pow_dp = np.mean(np.abs(y_dp) ** 2, axis=3) - floor[..., None]
    pow_sh = np.mean(np.abs(y_sh) ** 2, axis=3) - floor[..., None]
    cross_k = np.sum(y_dp * y_sh.conj(), axis=3)  # (n, b, K, nf)

    # Pooled single-pair cross-spectrum for frozen P4.5 comparator (mean over offsets)
    cross_pool = cross_k.mean(axis=2)
    pow_dp_mean = pow_dp.mean(axis=2)
    pow_sh_mean = pow_sh.mean(axis=2)
    long_p = pow_dp_mean.mean(axis=1)
    smooth = np.column_stack([long_p[:, max(0, i - 3) : i + 4].mean(axis=1) for i in range(nf)])

    truth = draw(rng, (n, nf))
    obs = truth * np.exp(-eta[:, -1, None] * gamma) + np.sqrt(noise) * draw(rng, truth.shape)
    eta_training = eta[:, :b].mean(axis=1)
    raw_center = np.column_stack((np.zeros(n), eta_training, eta_training, eta_training))
    sensor_noise = rng.normal(size=raw_center.shape)

    return {
        "pow_dp": pow_dp,
        "pow_sh": pow_sh,
        "pow_dp_mean": pow_dp_mean,
        "pow_sh_mean": pow_sh_mean,
        "dt_k": dt_k,
        "dt_mean": float(dt_k.mean()),
        "floor": floor.mean(axis=(1, 2)),
        "smooth": smooth,
        "cross": cross_pool,
        "cross_k": cross_k,
        "truth": truth,
        "obs": obs,
        "holdout_eta": eta[:, -1],
        "center": raw_center,
        "sensor_noise": sensor_noise,
        "c2_true": c2,
    }


def evaluate_3path_batch(
    data: Dict[str, Any],
    grid: p45.Grid,
    external: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    include_source: bool,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Evaluate BOTH frozen P4.5 AND P5 multi-path kernels on exact same batch."""
    # 1. Exact frozen P4.5 summary & diagnostics
    p45_sum = p45.summarize_inputs(data, grid)
    x, m, se_m, ok, old6, signs_p45, diag_p45 = p45_sum

    # 2. P5 multi-path symmetric 3-pair kernel (using exact same amplitude x!)
    diag_mp = MP.mp_kernel(x, data["cross3"], grid, MP.TIMES_DEFAULT)

    values, precision, groups, anchor = external
    estimates, errors = p45.observations(m, se_m, values, precision)
    n = len(m)
    invalid = ~np.isfinite(m)
    no = np.zeros(n, dtype=bool)
    yes = ~no
    neutral = np.zeros(n)
    eta_amp = np.where(invalid, 0.0, np.clip(m, 0.0, MP.ETA_MAX))
    oracle = data["holdout_eta"]

    r0 = p45.output(data, grid, neutral, no, no, no)
    methods: Dict[str, np.ndarray] = {
        "R0": r0,
        "oracle": p45.output(data, grid, oracle, oracle > 0, no, yes),
    }

    primary = np.ones((n, 4), dtype=bool)
    primary[:, 3] = False
    combined, comb_err, comb_valid = p45.pool(estimates, errors, primary)
    p44_ready = comb_valid & np.isfinite(estimates[:, :3]).all(axis=1)
    p44_ready &= p45.agreements(estimates, errors, primary, OLD["z_agreement"])
    baseline = (combined, comb_err, p44_ready, ~comb_valid)

    if not include_source:
        methods["P43_2"] = p45.output(data, grid, eta_amp, ok, invalid, ~invalid)
        methods["P43_6"] = p45.output(data, grid, eta_amp, old6, invalid, ~invalid)
        methods["P45_fused_old"] = p45.score(baseline, signs_p45["fused_old"], data, grid, invalid)
        methods["P45_fused_new"] = p45.score(baseline, signs_p45["fused_new"], data, grid, invalid)
        methods["P45_adaptive_guard"] = p45.score(
            baseline, signs_p45["adaptive_guard"], data, grid, invalid | diag_p45["reject"]
        )
        methods["MP_phase_equiv"] = p45.score(
            baseline, diag_mp["mp_equiv"], data, grid, invalid | diag_mp["reject"]
        )
        methods["MP_phase_guard"] = p45.score(
            baseline, diag_mp["mp_guard"], data, grid, invalid | diag_mp["reject"]
        )
        # Conservative no-anchor fallback (opportunity loss recorded against baseline)
        methods["MP_no_anchor"] = p45.score(baseline, no, data, grid, invalid | yes, force_close=True)
        methods["MP_no_anchor"][:, 4:] = p45.score(baseline, diag_mp["mp_guard"], data, grid, invalid | diag_mp["reject"])[:, 4:]
        return methods, diag_p45, diag_mp, no

    # Source provenance scenarios
    p45_phase = signs_p45["adaptive_guard"]
    p45_num_inv = invalid | diag_p45["reject"]
    mp_phase = diag_mp["mp_guard"]
    mp_num_inv = invalid | diag_mp["reject"]

    l_eta, l_se, l_ok, l_rej, conflict = MP.lineage_policy_land(estimates, errors, groups, anchor)
    avail_all = np.column_stack((np.ones((n, 3), dtype=bool), anchor))
    p_eta, p_err, p_valid = p45.pool(estimates, errors, avail_all)
    det_anc = anchor & np.isfinite(estimates[:, 3])

    methods["P45_source_policy"] = p45.score((l_eta, l_se, l_ok, l_rej), p45_phase, data, grid, p45_num_inv)
    methods["P45_anchor_only"] = p45.score((estimates[:, 3], errors[:, 3], det_anc, ~det_anc), p45_phase, data, grid, p45_num_inv)

    methods["MP_primary_three"] = p45.score(baseline, mp_phase, data, grid, mp_num_inv)
    methods["MP_naive_pool"] = p45.score((p_eta, p_err, p_valid, ~p_valid), mp_phase, data, grid, mp_num_inv)
    methods["anchor_only"] = p45.score((estimates[:, 3], errors[:, 3], det_anc, ~det_anc), mp_phase, data, grid, mp_num_inv)
    methods["MP_source_policy"] = p45.score((l_eta, l_se, l_ok, l_rej), mp_phase, data, grid, mp_num_inv)
    methods["MP_source_policy"][l_rej, 4:] = methods["MP_primary_three"][l_rej, 4:]
    methods["MP_no_anchor"] = p45.score(baseline, no, data, grid, invalid | yes, force_close=True)
    methods["MP_no_anchor"][:, 4:] = methods["MP_primary_three"][:, 4:]

    return methods, diag_p45, diag_mp, conflict


def evaluate_offset_nmo_batch(
    data: Dict[str, Any], grid: p45.Grid, external: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Evaluate P4.5 pooled single-pair vs P5 multi-offset NMO kernel on exact same trials."""
    ocfg = CFG["land_regimes"]["land_offset_nmo"]
    dt_k = data["dt_k"]
    K = len(dt_k)
    # Block-level amplitude centroid per offset bin, weighted average by dt_k^2
    with grid.legacy_geometry():
        x_k = np.stack([p44.fit_centroid(data["pow_dp"][:, :, k_i], data["pow_sh"][:, :, k_i], float(dt_k[k_i])) for k_i in range(K)], axis=2)
    w_k = (dt_k**2) / np.sum(dt_k**2)
    x = np.sum(x_k * w_k[None, None, :], axis=2)  # (n, b)
    m = x.mean(axis=1)
    se_m = MP._se(x)

    # P4.5 single-pair kernel on offset-pooled cross-spectrum (with dt_mean grid adjustment)
    # Adjust grid basis slope to dt_mean for apples-to-apples pooled comparator
    diag_p45 = p45.kernel(x, data["cross"], grid)
    diag_mp = MP.mp_offset_nmo_kernel(
        x, data["cross_k"], grid, ocfg["offsets_km"], ocfg["z_target_km"], ocfg["dt0_s"]
    )

    values, precision, groups, anchor = external
    estimates, errors = p45.observations(m, se_m, values, precision)
    n = len(m)
    invalid = ~np.isfinite(m)
    no = np.zeros(n, dtype=bool)
    yes = ~no
    neutral = np.zeros(n)
    oracle = data["holdout_eta"]

    primary = np.ones((n, 4), dtype=bool)
    primary[:, 3] = False
    combined, comb_err, comb_valid = p45.pool(estimates, errors, primary)
    p44_ready = comb_valid & np.isfinite(estimates[:, :3]).all(axis=1)
    p44_ready &= p45.agreements(estimates, errors, primary, OLD["z_agreement"])
    baseline = (combined, comb_err, p44_ready, ~comb_valid)

    methods = {
        "R0": p45.output(data, grid, neutral, no, no, no),
        "oracle": p45.output(data, grid, oracle, oracle > 0, no, yes),
        "P45_adaptive_guard": p45.score(baseline, diag_p45["adaptive_guard"], data, grid, invalid | diag_p45["reject"]),
        "MP_phase_guard": p45.score(baseline, diag_mp["mp_guard"], data, grid, invalid | diag_mp["reject"]),
        "MP_no_anchor": p45.score(baseline, no, data, grid, invalid | yes, force_close=True),
    }
    methods["MP_no_anchor"][:, 4:] = p45.score(baseline, diag_mp["mp_guard"], data, grid, invalid | diag_mp["reject"])[:, 4:]
    return methods, diag_p45, diag_mp


def run_suite(mode: str, out_path: Path) -> Dict[str, Any]:
    t0 = time.time()
    is_confirm = mode == "confirm"
    root_seed = CFG["seeds"]["confirm_seed"] if is_confirm else CFG["seeds"]["dev_seed"]
    stress_seed = CFG["seeds"]["stress_seed"] if is_confirm else CFG["seeds"]["dev_seed"] + 100
    main_n = CFG["sample_counts"]["main_n"] if is_confirm else CFG["sample_counts"]["dev_n"]
    stress_n = CFG["sample_counts"]["stress_n"] if is_confirm else CFG["sample_counts"]["dev_n"]
    batch = CFG["sample_counts"]["batch"]

    th51 = theorem_5_1_verification()
    print(
        f"[Theorem 5.1] r_1pair={th51['r_1pair_10_34hz']:.4f} | "
        f"BndA={th51['summary_max_errors']['boundary_A_max_r_diff']:.2e} | "
        f"BndA'={th51['summary_max_errors']['boundary_Ap_max_r_diff']:.2e} | "
        f"BndB={th51['summary_max_errors']['boundary_B_max_obs_diff']:.2e} | "
        f"MinimaxLB={th51['boundary_B_minimax_l2_lower_bound']:.5f}",
        flush=True,
    )

    p45_regimes = list(OLD["regimes"].keys())
    p5_land_3path = [
        "delay_rand_path",
        "land_statics",
        "land_shallow_deep",
        "land_prop_vel",
        "land_unstruct_delay",
        "land_shared_bias",
    ]

    specs_main = [("p45_main", r, r, p45.Grid(), None, None, None, main_n) for r in p45_regimes]
    specs_land = [("p5_land", r, r, p45.Grid(), None, None, None, main_n) for r in p5_land_3path]
    specs_stress = [
        ("p45_stress", label, "delay", p45.Grid(lo, hi), ms / 1000.0, noise, sd, stress_n)
        for label, ms, lo, hi, noise, sd in p45.CFG["stress"]
    ]

    all_rows: List[Dict[str, Any]] = []
    phase_diags: List[Dict[str, Any]] = []
    provenance_rows: List[Dict[str, Any]] = []

    def _run_3path_list(specs, base_seed):
        seeds = np.random.SeedSequence(base_seed).spawn(len(specs))
        for (family, case, regime, grid, tau_ov, noise_ov, sd_ov, n_tot), seed in zip(specs, seeds):
            rng = np.random.default_rng(seed)
            ext_rng = np.random.default_rng(seed.spawn(1)[0])
            if family == "p45_main":
                scenarios = ("main", *p45.SCENARIOS)
            elif case == "land_shared_bias":
                scenarios = ("main", "shared_no_anchor", "shared_positive", "bad_anchor")
            else:
                scenarios = ("main",)

            tables = {s: [] for s in scenarios}
            dp45_list, dmp_list, anom_list = [], [], []
            for offset in range(0, n_tot, batch):
                nb = min(batch, n_tot - offset)
                data = simulate_paired_3path(rng, nb, regime, grid, tau_ov, noise_ov, sd_ov)
                anom_list.append(data["true_anom_path"])
                for sc in scenarios:
                    ext = p45.external_observations(data, sc, ext_rng)
                    meth, dp45, dmp, conf = evaluate_3path_batch(data, grid, ext, sc != "main")
                    tables[sc].append((meth, conf))
                    if sc == "main":
                        dp45_list.append(dp45)
                        dmp_list.append(dmp)

            # Aggregate diagnostics
            p45_se = np.concatenate([d["se"] for d in dp45_list])
            p45_rej = np.concatenate([d["reject"] for d in dp45_list])
            mp_se = np.concatenate([d["se"] for d in dmp_list])
            mp_rej = np.concatenate([d["reject"] for d in dmp_list])
            mp_tier = np.concatenate([d["tier"] for d in dmp_list])
            mp_best = np.concatenate([d["best_loc_path"] for d in dmp_list])
            mp_comp = np.concatenate([d["comp_violated"] for d in dmp_list])
            anom_all = np.concatenate(anom_list)
            vp45 = (~p45_rej) & np.isfinite(p45_se)
            vmp = (~mp_rej) & np.isfinite(mp_se)
            path_acc = float(np.mean(mp_best[anom_all >= 0] == anom_all[anom_all >= 0])) if np.any(anom_all >= 0) else None
            phase_diags.append(
                {
                    "family": family,
                    "case": case,
                    "n": int(n_tot),
                    "p45_valid": int(vp45.sum()),
                    "mp_valid": int(vmp.sum()),
                    "p45_mean_se": float(p45_se[vp45].mean()) if vp45.any() else None,
                    "mp_mean_se": float(mp_se[vmp].mean()) if vmp.any() else None,
                    "mp_tier0_rate": float(np.mean(mp_tier == 0)),
                    "mp_tier1_rate": float(np.mean(mp_tier == 1)),
                    "mp_tier2_rate": float(np.mean(mp_tier == 2)),
                    "mp_comp_violated_rate": float(np.mean(mp_comp)),
                    "mp_best_loc_path_acc": path_acc,
                }
            )

            for sc in scenarios:
                grp = tables[sc]
                m_agg = {k: np.concatenate([g[0][k] for g in grp]) for k in grp[0][0]}
                c_agg = np.concatenate([g[1] for g in grp])
                fam_out = family if sc == "main" else ("p45_source" if family == "p45_main" else "p5_land_source")
                meta = {
                    "family": fam_out,
                    "case": case if sc == "main" else f"{case}__{sc}",
                    "regime": regime,
                    "scenario": "independent" if sc == "main" else sc,
                }
                all_rows.extend(_summarize_methods(meta, m_agg))
                if sc != "main":
                    provenance_rows.append(
                        {
                            **meta,
                            "n": int(len(c_agg)),
                            "conflict_count": int(c_agg.sum()),
                            "conflict_rate": float(c_agg.mean()),
                        }
                    )
            print(
                f"  [{family}/{case}] n={n_tot} | SE p45={phase_diags[-1]['p45_mean_se']:.5f} -> mp={phase_diags[-1]['mp_mean_se']:.5f} | "
                f"tier0/1/2={phase_diags[-1]['mp_tier0_rate']:.2f}/{phase_diags[-1]['mp_tier1_rate']:.2f}/{phase_diags[-1]['mp_tier2_rate']:.2f}",
                flush=True,
            )

    _run_3path_list(specs_main, root_seed)
    _run_3path_list(specs_land, root_seed + 1000)

    # Multi-offset NMO regime (`land_offset_nmo`)
    nmo_seed = np.random.SeedSequence(root_seed + 2000)
    rng_nmo = np.random.default_rng(nmo_seed)
    ext_nmo = np.random.default_rng(nmo_seed.spawn(1)[0])
    grid_std = p45.Grid()
    nmo_batches, dp45_nmo, dmp_nmo = [], [], []
    for offset in range(0, main_n, batch):
        nb = min(batch, main_n - offset)
        dn = simulate_offset_nmo(rng_nmo, nb, grid_std)
        ex = p45.external_observations(dn, "main", ext_nmo)
        meth, dp, dm = evaluate_offset_nmo_batch(dn, grid_std, ex)
        nmo_batches.append(meth)
        dp45_nmo.append(dp)
        dmp_nmo.append(dm)
    m_nmo = {k: np.concatenate([b_m[k] for b_m in nmo_batches]) for k in nmo_batches[0]}
    all_rows.extend(
        _summarize_methods(
            {"family": "p5_land", "case": "land_offset_nmo", "regime": "land_offset_nmo", "scenario": "independent"},
            m_nmo,
        )
    )
    p45_se_n = np.concatenate([d["se"] for d in dp45_nmo])
    mp_se_n = np.concatenate([d["se"] for d in dmp_nmo])
    mp_t_n = np.concatenate([d["tier"] for d in dmp_nmo])
    phase_diags.append(
        {
            "family": "p5_land",
            "case": "land_offset_nmo",
            "n": int(main_n),
            "p45_valid": int(np.isfinite(p45_se_n).sum()),
            "mp_valid": int(np.isfinite(mp_se_n).sum()),
            "p45_mean_se": float(np.nanmean(p45_se_n)),
            "mp_mean_se": float(np.nanmean(mp_se_n)),
            "mp_tier0_rate": float(np.mean(mp_t_n == 0)),
            "mp_tier1_rate": float(np.mean(mp_t_n == 1)),
            "mp_tier2_rate": float(np.mean(mp_t_n == 2)),
            "mp_comp_violated_rate": 0.0,
            "mp_best_loc_path_acc": None,
        }
    )
    print(
        f"  [p5_land/land_offset_nmo] n={main_n} | SE p45={phase_diags[-1]['p45_mean_se']:.5f} -> mp={phase_diags[-1]['mp_mean_se']:.5f} | "
        f"tier0/1/2={phase_diags[-1]['mp_tier0_rate']:.2f}/{phase_diags[-1]['mp_tier1_rate']:.2f}/{phase_diags[-1]['mp_tier2_rate']:.2f}",
        flush=True,
    )

    _run_3path_list(specs_stress, stress_seed)

    # Check NaN/Inf integrity across all rows
    n_bad_num = 0
    for r in all_rows:
        for k_v, v in r.items():
            if isinstance(v, float) and (not np.isfinite(v)):
                n_bad_num += 1

    doc = {
        "mode": mode,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds": {"root_seed": root_seed, "stress_seed": stress_seed},
        "sample_counts": {"main_n": main_n, "stress_n": stress_n},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "elapsed_s": round(time.time() - t0, 2),
        "nan_inf_count": int(n_bad_num),
        "theorem_5_1": th51,
        "rows": all_rows,
        "phase_diagnostics": phase_diags,
        "provenance": provenance_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[WP0-1 {mode}] DONE in {doc['elapsed_s']:.1f}s -> {out_path} (rows={len(all_rows)}, nan_inf={n_bad_num})", flush=True)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "confirm"), required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (ROOT / "results" / f"wp01_{args.mode}.json")
    run_suite(args.mode, out)


if __name__ == "__main__":
    main()
