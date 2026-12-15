"""P5 Multi-Path 2D Amplitude-Phase Decoupling & Provenance Core (Read-Only on P4.4/P4.5).

Implements Theorem 5.1:
  - Symmetric 3-pair stacked phase closure [(0,1), (0,2), (2,1)] with exact Gauss-Markov BLUE
    projection across the nested delay subspaces:
      M_0 (0 delay DOF) < {M_loc,0, M_loc,1, M_loc,2} (1 unknown-index localized delay DOF)
      < M_full (2 unconstrained delay DOF, covering Boundaries A & A').
  - Multi-offset quadratic residual NMO vs zero-offset interval dispersion solver (Subspace 3):
      M_0 < M_nmo (c_2 * h^2) < M_full (K free per-offset delays).
  - Provenance-aware lineage policy inherited cleanly (read-only) from frozen P4.5.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

P5_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = P5_ROOT.parent
P45_ROOT = WORK_ROOT / "uq_rtm_p4_5_phase_calibration_20261212"
P44_ROOT = WORK_ROOT / "uq_rtm_p4_4_identifiability_20261212"

P5_CFG = json.loads((P5_ROOT / "config.json").read_text(encoding="utf-8"))
MPC = P5_CFG["mp_phase"]
SC = P5_CFG["source"]

# Load frozen P4.5 model module READ-ONLY (never modifies P4.5 files)
_p45_spec = importlib.util.spec_from_file_location("p45_model_ro", P45_ROOT / "scripts/model.py")
p45 = importlib.util.module_from_spec(_p45_spec)
_p45_spec.loader.exec_module(p45)
p44 = p45.previous

ETA_MIN = float(p45.ETA_MIN)
ETA_MAX = float(p45.ETA_MAX)
OLD_CFG = p45.OLD
TIMES_DEFAULT = np.array(p44.TIMES, dtype=np.float64)  # [1.0, 0.5, 0.75]
PAIR_DEFS = ((0, 1), (0, 2), (2, 1))  # 3 symmetric pairs covering all 3 paths


def _se(x: np.ndarray) -> np.ndarray:
    return np.std(x, axis=1, ddof=1) / np.sqrt(x.shape[1])


def _jack_se(leave: np.ndarray) -> np.ndarray:
    return leave.std(axis=1, ddof=0) * np.sqrt(leave.shape[1] - 1)


def build_multipath_design(grid: p45.Grid, times: Sequence[float] = TIMES_DEFAULT) -> Dict[str, np.ndarray]:
    """Build exact 3-pair stacked design matrices & projectors for M_0, M_loc,{0,1,2}, M_full.

    Pairs ordered as (0,1), (0,2), (2,1) with dt_pq = t_p - t_q.
    Phase convention matching P4.5:
        phi_pq(f) = -unwrap(angle(C_pq(f)))
                  = alpha_pq + eta * dt_pq * k(f) - (tau_p - tau_q) * w(f)
    """
    t = np.asarray(times, dtype=np.float64)
    if t.shape != (3,):
        raise ValueError("times must have length 3")
    nf = len(grid.f)
    k = grid.k
    w = grid.w

    dt_pairs = np.array([t[p] - t[q] for p, q in PAIR_DEFS], dtype=np.float64)  # (3,)

    # Pair-specific constant offsets: I_3 kron 1_nf -> (3*nf, 3)
    ones_blk = np.zeros((3 * nf, 3), dtype=np.float64)
    for m in range(3):
        ones_blk[m * nf : (m + 1) * nf, m] = 1.0

    # Dispersion column g_eta: [dt_01 * k; dt_02 * k; dt_21 * k] -> (3*nf, 1)
    g_eta = np.concatenate([dt_pairs[m] * k for m in range(3)])[:, None]

    # Single-path localized delay basis u_a for path a in {0, 1, 2}:
    # phi_pq has term -(tau_p - tau_q) * w(f) = (+tau_q - tau_p) * w(f).
    # So coefficient of tau_a in pair (p, q) is (+1 if q==a) - (+1 if p==a).
    u_loc = []
    comp_pair_idx = []  # unique pair (p, q) that does NOT touch path a
    for a in range(3):
        col = []
        c_idx = -1
        for m, (p, q) in enumerate(PAIR_DEFS):
            coef = (1.0 if q == a else 0.0) - (1.0 if p == a else 0.0)
            col.append(coef * w)
            if p != a and q != a:
                c_idx = m
        u_loc.append(np.concatenate(col)[:, None])
        comp_pair_idx.append(c_idx)

    # Full 2-DOF delay subspace: span(u_1, u_2) spans all (tau_0, tau_1, tau_2) mod shift
    u_full = np.hstack([u_loc[1], u_loc[2]])  # (3*nf, 2)

    # Full regression bases [offsets(3), g_eta(1), delay(0/1/2)]
    B_0 = np.hstack([ones_blk, g_eta])
    B_loc = [np.hstack([ones_blk, g_eta, u_loc[a]]) for a in range(3)]
    B_full = np.hstack([ones_blk, g_eta, u_full])

    # Pseudoinverses for free phase regression
    pinv_0 = np.linalg.pinv(B_0)
    pinv_loc = [np.linalg.pinv(B) for B in B_loc]
    pinv_full = np.linalg.pinv(B_full)

    # Nuisance-only projectors (for amplitude-constrained LOO-CV where eta is fixed)
    def _proj(N: np.ndarray) -> np.ndarray:
        return N @ np.linalg.pinv(N)

    P_nuis_0 = _proj(ones_blk)
    P_nuis_loc = [_proj(np.hstack([ones_blk, u_loc[a]])) for a in range(3)]
    P_nuis_full = _proj(np.hstack([ones_blk, u_full]))

    # Exact centered collinearities r(g_eta, delay_subspace | offsets)
    g_c = np.concatenate([dt_pairs[m] * (k - k.mean()) for m in range(3)])
    g_norm = np.linalg.norm(g_c)
    r_1pair = float(abs(np.corrcoef(k, w)[0, 1]))

    def _subspace_r(U: np.ndarray) -> float:
        Uc = U - ones_blk @ (np.linalg.pinv(ones_blk) @ U)
        proj_g = Uc @ (np.linalg.pinv(Uc) @ g_c)
        return float(np.linalg.norm(proj_g) / max(g_norm, 1e-30))

    r_loc = [_subspace_r(u_loc[a]) for a in range(3)]
    r_full = _subspace_r(u_full)
    # Proportional velocity error direction: tau_p = alpha_v * t_p -> u_prop = [dt_pq * w]
    u_prop = np.concatenate([dt_pairs[m] * w for m in range(3)])[:, None]
    r_prop = _subspace_r(u_prop)

    # Single-pair linear delay estimator on centered frequency (for complementary-pair zero-delay test)
    wc = w - w.mean()
    w_slope_vec = wc / np.dot(wc, wc)  # maps phase(f) -> d(phi)/d(w) = -delta_tau_pq

    return {
        "times": t,
        "dt_pairs": dt_pairs,
        "g_eta": g_eta[:, 0],
        "B_0": B_0,
        "B_loc": B_loc,
        "B_full": B_full,
        "pinv_0": pinv_0,
        "pinv_loc": pinv_loc,
        "pinv_full": pinv_full,
        "P_nuis_0": P_nuis_0,
        "P_nuis_loc": P_nuis_loc,
        "P_nuis_full": P_nuis_full,
        "comp_pair_idx": comp_pair_idx,
        "w_slope_vec": w_slope_vec,
        "r_1pair": r_1pair,
        "r_loc": r_loc,
        "r_full": r_full,
        "r_prop": r_prop,
    }


def compute_all_cross_spectra(y: np.ndarray) -> np.ndarray:
    """Compute all 3 symmetric pair cross-spectra C_pq from y of shape (n, b, 3, traces, nf).

    Returns array of shape (n, b, 3, nf) ordered by PAIR_DEFS = [(0,1), (0,2), (2,1)].
    """
    return np.stack([np.sum(y[:, :, p] * y[:, :, q].conj(), axis=2) for p, q in PAIR_DEFS], axis=2)


def mp_kernel(
    x: np.ndarray,
    cross3: np.ndarray,
    grid: p45.Grid,
    times: Sequence[float] = TIMES_DEFAULT,
    cfg: Dict[str, float] | None = None,
) -> Dict[str, np.ndarray]:
    """Symmetric 3-pair multi-path 2D amplitude-phase decoupling kernel.

    Args:
        x: (n, b) block-level apparent inverse-Q from amplitude centroid.
        cross3: (n, b, 3, nf) complex cross-spectra for pairs [(0,1), (0,2), (2,1)].
        grid: P4.5 frequency Grid.
        times: length-3 path traveltimes (default [1.0, 0.5, 0.75]).
        cfg: optional override dict for MPC thresholds.
    """
    pc = MPC if cfg is None else cfg
    des = build_multipath_design(grid, times)
    n, b, npairs, nf = cross3.shape
    if npairs != 3:
        raise ValueError("cross3 must have 3 pairs")

    with np.errstate(invalid="ignore", over="ignore"):
        pooled = cross3.sum(axis=1)  # (n, 3, nf)
        omit = pooled[:, None, :, :] - cross3  # (n, b, 3, nf)

        # Unwrap each pair independently along frequency axis
        full_phase_3 = -np.unwrap(np.angle(pooled), axis=-1)  # (n, 3, nf)
        loo_phase_3 = -np.unwrap(np.angle(omit), axis=-1)  # (n, b, 3, nf)

        # Wrap step warnings across all 3 pairs
        raw_step = np.angle(pooled[..., 1:] * pooled[..., :-1].conj())
        loo_step = np.angle(omit[..., 1:] * omit[..., :-1].conj())
        wrap_warning = (
            (np.max(np.abs(raw_step), axis=(1, 2)) >= pc["unwrap_step"])
            | (np.max(np.abs(loo_step), axis=(1, 2, 3)) >= pc["unwrap_step"])
        )

    # Numerical validity & design rank check
    design_valid = (
        np.linalg.matrix_rank(des["B_0"]) == des["B_0"].shape[1]
        and all(np.linalg.matrix_rank(B) == B.shape[1] for B in des["B_loc"])
        and np.linalg.matrix_rank(des["B_full"]) == des["B_full"].shape[1]
    )
    finite = np.isfinite(cross3).all(axis=(1, 2, 3)) & np.isfinite(x).all(axis=1)
    finite &= np.min(np.abs(pooled), axis=(1, 2)) > 1e-12
    finite &= np.min(np.abs(omit), axis=(1, 2, 3)) > 1e-12
    reject = ~finite | ~np.full(n, design_valid) | wrap_warning

    apparent = x.mean(axis=1)  # (n,)
    amplitude_loo = (x.sum(axis=1, keepdims=True) - x) / (b - 1)  # (n, b)

    # Flatten (3, nf) -> (3*nf,) for stacked linear algebra
    full_phi = full_phase_3.reshape(n, 3 * nf)
    loo_phi = loo_phase_3.reshape(n, b, 3 * nf)
    y_flat = np.where(np.isfinite(cross3), cross3, 0.0).reshape(n, b, 3 * nf)
    weight = np.abs(y_flat)
    total_weight = np.maximum(weight.sum(axis=2), 1e-60)  # (n, b)

    # Constrained LOO phase residuals: loo_phi - amplitude_loo * g_eta
    g_eta = des["g_eta"]  # (3*nf,)
    disp_loo = amplitude_loo[..., None] * g_eta[None, None, :]
    r_con = loo_phi - disp_loo  # (n, b, 3*nf)

    # Evaluate all 5 candidate models: [M_0, M_loc_0, M_loc_1, M_loc_2, M_full]
    bases = [des["B_0"], *des["B_loc"], des["B_full"]]
    pinvs = [des["pinv_0"], *des["pinv_loc"], des["pinv_full"]]
    pnuis = [des["P_nuis_0"], *des["P_nuis_loc"], des["P_nuis_full"]]

    fits = []
    eta_full_m = []
    eta_loo_m = []
    rms_m = []
    cv_m = []

    for B_mat, P_inv, P_n in zip(bases, pinvs, pnuis):
        fit = full_phi @ P_inv.T  # (n, p)
        fit_loo = loo_phi @ P_inv.T  # (n, b, p)
        fits.append(fit)
        eta_full_m.append(fit[:, 3])  # index 3 is always eta (after 3 pair offsets)
        eta_loo_m.append(fit_loo[:, :, 3])
        resid = full_phi - fit @ B_mat.T
        rms_m.append(np.sqrt(np.mean(resid**2, axis=1)))
        pred_con = disp_loo + r_con @ P_n.T
        cv_blk = (weight - (y_flat * np.exp(1j * pred_con)).real).sum(axis=2) / total_weight
        cv_m.append(cv_blk)

    # Stack localized models a in {0, 1, 2}
    cv_loc_stack = np.stack(cv_m[1:4], axis=1)  # (n, 3, b)
    cv_loc_mean = cv_loc_stack.mean(axis=2)  # (n, 3)
    best_a = np.argmin(cv_loc_mean, axis=1)  # (n,) in {0, 1, 2}
    idx_n = np.arange(n)

    cv_best_loc = cv_loc_stack[idx_n, best_a, :]  # (n, b)
    tau_loc_all = np.column_stack([fits[1][:, 4], fits[2][:, 4], fits[3][:, 4]])  # (n, 3)
    tau_best_loc = tau_loc_all[idx_n, best_a]  # (n,)

    # Full 2-DOF delay amplitudes: delta_1 = tau_1 - tau_0, delta_2 = tau_2 - tau_0
    d1_full = fits[4][:, 4]
    d2_full = fits[4][:, 5]
    tau_full_max = np.maximum.reduce([np.abs(d1_full), np.abs(d2_full), np.abs(d1_full - d2_full)])

    # Tier-1 decision: does ANY delay model beat M_0?
    imp_01 = cv_m[0] - cv_best_loc  # (n, b)
    imp_02 = cv_m[0] - cv_m[4]  # (n, b)
    need_delay = (
        (imp_01.mean(axis=1) > pc["cv_gain_01"] + pc["cv_se_factor"] * _se(imp_01))
        | (imp_02.mean(axis=1) > pc["cv_gain_01"] + pc["cv_se_factor"] * _se(imp_02))
    )

    # Tier-2 decision: does M_full beat M_loc,a* OR does the complementary pair have nonzero delay?
    imp_12 = cv_best_loc - cv_m[4]  # (n, b)
    cv_promotes_full = imp_12.mean(axis=1) > pc["cv_gain_12"] + pc["cv_se_factor"] * _se(imp_12)

    # Complementary-pair amplitude-constrained delay test (100% permutation-symmetric!)
    # Under M_loc,a*, the unique pair c(a*) not touching path a* has zero true delay.
    comp_idx_arr = np.array(des["comp_pair_idx"], dtype=int)[best_a]  # (n,)
    dt_comp = des["dt_pairs"][comp_idx_arr]  # (n,)
    full_phi_comp = full_phase_3[idx_n, comp_idx_arr, :]  # (n, nf)
    loo_phi_comp = loo_phase_3[idx_n, :, comp_idx_arr, :]  # (n, b, nf)
    # Constrained residual on complementary pair: phi_comp - apparent * dt_comp * k
    r_comp_full = full_phi_comp - (apparent * dt_comp)[:, None] * grid.k[None, :]
    r_comp_loo = loo_phi_comp - (amplitude_loo * dt_comp[:, None])[..., None] * grid.k[None, None, :]
    w_sl = des["w_slope_vec"]
    tau_comp = r_comp_full @ w_sl  # (n,)
    tau_comp_loo = r_comp_loo @ w_sl  # (n, b)
    se_tau_comp = _jack_se(tau_comp_loo)  # (n,)
    comp_violated = (np.abs(tau_comp) > pc["comp_tau_z"] * np.maximum(se_tau_comp, 1e-12)) & (
        np.abs(tau_comp) > pc["comp_tau_min_s"]
    )

    loc_clip_ok = np.abs(tau_best_loc) <= pc["clip_tau_loc_s"]
    full_clip_ok = tau_full_max <= pc["clip_tau_full_s"]

    # Selected tier: 0 = M_0, 1 = M_loc,a*, 2 = M_full
    # If need_delay & ~promote_full & loc_clip_ok -> tier 1
    # Else if need_delay & (promote_full | ~loc_clip_ok) & full_clip_ok -> tier 2
    # Else -> tier 0 (which will have large cv/rms if delay is huge and cleanly shut down!)
    promote_full = cv_promotes_full | comp_violated
    tier = np.zeros(n, dtype=int)
    tier[need_delay & ~promote_full & loc_clip_ok] = 1
    tier[need_delay & (promote_full | ~loc_clip_ok) & full_clip_ok] = 2

    # Gather chosen model quantities
    eta_loc_best = np.column_stack(eta_full_m[1:4])[idx_n, best_a]
    eta_loo_loc_best = np.stack(eta_loo_m[1:4], axis=1)[idx_n, best_a, :]
    rms_loc_best = np.column_stack(rms_m[1:4])[idx_n, best_a]

    eta_chosen = np.where(tier == 0, eta_full_m[0], np.where(tier == 1, eta_loc_best, eta_full_m[4]))
    eta_loo_chosen = np.where(
        (tier == 0)[:, None],
        eta_loo_m[0],
        np.where((tier == 1)[:, None], eta_loo_loc_best, eta_loo_m[4]),
    )
    chosen_rms = np.where(tier == 0, rms_m[0], np.where(tier == 1, rms_loc_best, rms_m[4]))
    chosen_cv_blk = np.where(
        (tier == 0)[:, None],
        cv_m[0],
        np.where((tier == 1)[:, None], cv_best_loc, cv_m[4]),
    )
    chosen_cv = chosen_cv_blk.mean(axis=1)

    gap_full = eta_full_m[4] - apparent
    gap = eta_chosen - apparent
    loo_gap_full = eta_loo_m[4] - amplitude_loo
    loo_gap = eta_loo_chosen - amplitude_loo
    se_full = _jack_se(loo_gap_full)
    se_chosen = _jack_se(loo_gap)

    cov = (b - 1) * np.mean(
        (eta_loo_chosen - eta_loo_chosen.mean(axis=1, keepdims=True))
        * (amplitude_loo - amplitude_loo.mean(axis=1, keepdims=True)),
        axis=1,
    )
    influence = np.max(np.abs(loo_gap - loo_gap.mean(axis=1, keepdims=True)), axis=1)
    leverage = influence / np.maximum(loo_gap.std(axis=1), 1e-14)

    info = (
        ~reject
        & (chosen_cv <= pc["cv_max_loss"])
        & (chosen_rms <= pc["rms_max"])
        & (leverage <= pc["leverage_limit"])
    )
    upper = np.abs(gap) + pc["t_90"] * se_chosen
    lower = np.maximum(0.0, np.abs(gap) - pc["t_90"] * se_chosen)

    mp_equiv = info & (se_chosen <= pc["equiv_max_se"]) & (upper <= pc["equiv_tol"])
    mp_guard = info & (se_chosen <= pc["guard_max_se"]) & (lower <= pc["guard_tol"])

    return {
        "mp_guard": mp_guard,
        "mp_equiv": mp_equiv,
        "reject": reject,
        "unwrap": wrap_warning,
        "high_leverage": leverage > pc["leverage_limit"],
        "tier": tier,
        "best_loc_path": best_a,
        "tau_loc": tau_best_loc,
        "tau_comp": tau_comp,
        "se_tau_comp": se_tau_comp,
        "comp_violated": comp_violated,
        "gap": gap,
        "gap_full": gap_full,
        "se": se_chosen,
        "se_full": se_full,
        "se_phase": _jack_se(eta_loo_chosen),
        "se_amplitude": _jack_se(amplitude_loo),
        "covariance": cov,
        "upper": upper,
        "lower": lower,
        "cv": chosen_cv,
        "rms": chosen_rms,
        "eta_phase": eta_chosen,
        "r_loc": np.array(des["r_loc"]),
        "r_full": float(des["r_full"]),
        "r_prop": float(des["r_prop"]),
        "r_1pair": float(des["r_1pair"]),
    }


def build_offset_nmo_design(
    grid: p45.Grid, offsets_km: Sequence[float], z_target_km: float, dt0_s: float
) -> Dict[str, np.ndarray]:
    """Build Subspace 3 (multi-offset quadratic residual NMO vs h^0 interval attenuation) design.

    For offset bin k = 0..K-1:
        dt_k = dt0_s * sqrt(1 + (h_k / (2 * z_target_km))^2)
        phi_k(f) = alpha_k + eta * dt_k * k(f) + c2 * h_k^2 * w(f)   (in M_nmo)
        phi_k(f) = alpha_k + eta * dt_k * k(f) + tau_k * w(f)       (in M_full, K free delays)
    """
    h = np.asarray(offsets_km, dtype=np.float64)
    K = len(h)
    nf = len(grid.f)
    k = grid.k
    w = grid.w

    sec_th = np.sqrt(1.0 + (h / (2.0 * z_target_km)) ** 2)
    dt_k = dt0_s * sec_th  # (K,)
    h2 = h**2

    ones_blk = np.zeros((K * nf, K), dtype=np.float64)
    for m in range(K):
        ones_blk[m * nf : (m + 1) * nf, m] = 1.0

    g_eta = np.concatenate([dt_k[m] * k for m in range(K)])[:, None]
    u_nmo = np.concatenate([h2[m] * w for m in range(K)])[:, None]
    u_full = np.zeros((K * nf, K), dtype=np.float64)
    for m in range(K):
        u_full[m * nf : (m + 1) * nf, m] = w

    B_0 = np.hstack([ones_blk, g_eta])
    B_nmo = np.hstack([ones_blk, g_eta, u_nmo])
    B_full = np.hstack([ones_blk, g_eta, u_full])

    def _proj(N: np.ndarray) -> np.ndarray:
        return N @ np.linalg.pinv(N)

    # Collinearities
    g_c = np.concatenate([dt_k[m] * (k - k.mean()) for m in range(K)])
    gn = np.linalg.norm(g_c)

    def _sr(U: np.ndarray) -> float:
        Uc = U - ones_blk @ (np.linalg.pinv(ones_blk) @ U)
        pg = Uc @ (np.linalg.pinv(Uc) @ g_c)
        return float(np.linalg.norm(pg) / max(gn, 1e-30))

    return {
        "offsets_km": h,
        "dt_k": dt_k,
        "g_eta": g_eta[:, 0],
        "B_0": B_0,
        "B_nmo": B_nmo,
        "B_full": B_full,
        "pinv_0": np.linalg.pinv(B_0),
        "pinv_nmo": np.linalg.pinv(B_nmo),
        "pinv_full": np.linalg.pinv(B_full),
        "P_nuis_0": _proj(ones_blk),
        "P_nuis_nmo": _proj(np.hstack([ones_blk, u_nmo])),
        "P_nuis_full": _proj(np.hstack([ones_blk, u_full])),
        "r_nmo": _sr(u_nmo),
        "r_full": _sr(u_full),
        "r_1pair": float(abs(np.corrcoef(k, w)[0, 1])),
    }


def mp_offset_nmo_kernel(
    x: np.ndarray,
    cross_k: np.ndarray,
    grid: p45.Grid,
    offsets_km: Sequence[float],
    z_target_km: float,
    dt0_s: float,
    cfg: Dict[str, float] | None = None,
) -> Dict[str, np.ndarray]:
    """Multi-offset NMO decoupling kernel (Subspace 3: M_0 < M_nmo(c2*h^2) < M_full).

    Args:
        x: (n, b) block-level apparent inverse-Q.
        cross_k: (n, b, K, nf) cross-spectra across K offset bins.
    """
    pc = MPC if cfg is None else cfg
    des = build_offset_nmo_design(grid, offsets_km, z_target_km, dt0_s)
    n, b, K, nf = cross_k.shape

    pooled = cross_k.sum(axis=1)  # (n, K, nf)
    omit = pooled[:, None, :, :] - cross_k  # (n, b, K, nf)

    full_phase = -np.unwrap(np.angle(pooled), axis=-1).reshape(n, K * nf)
    loo_phase = -np.unwrap(np.angle(omit), axis=-1).reshape(n, b, K * nf)

    raw_step = np.angle(pooled[..., 1:] * pooled[..., :-1].conj())
    loo_step = np.angle(omit[..., 1:] * omit[..., :-1].conj())
    wrap_warning = (
        (np.max(np.abs(raw_step), axis=(1, 2)) >= pc["unwrap_step"])
        | (np.max(np.abs(loo_step), axis=(1, 2, 3)) >= pc["unwrap_step"])
    )

    finite = np.isfinite(cross_k).all(axis=(1, 2, 3)) & np.isfinite(x).all(axis=1)
    finite &= np.min(np.abs(pooled), axis=(1, 2)) > 1e-12
    finite &= np.min(np.abs(omit), axis=(1, 2, 3)) > 1e-12
    reject = ~finite | wrap_warning

    apparent = x.mean(axis=1)
    amplitude_loo = (x.sum(axis=1, keepdims=True) - x) / (b - 1)
    y_flat = np.where(np.isfinite(cross_k), cross_k, 0.0).reshape(n, b, K * nf)
    weight = np.abs(y_flat)
    total_weight = np.maximum(weight.sum(axis=2), 1e-60)

    disp_loo = amplitude_loo[..., None] * des["g_eta"][None, None, :]
    r_con = loo_phase - disp_loo

    bases = [des["B_0"], des["B_nmo"], des["B_full"]]
    pinvs = [des["pinv_0"], des["pinv_nmo"], des["pinv_full"]]
    pnuis = [des["P_nuis_0"], des["P_nuis_nmo"], des["P_nuis_full"]]

    fits, eta_m, eta_loo_m, rms_m, cv_m = [], [], [], [], []
    for B_mat, P_inv, P_n in zip(bases, pinvs, pnuis):
        fit = full_phase @ P_inv.T
        fit_loo = loo_phase @ P_inv.T
        fits.append(fit)
        eta_m.append(fit[:, K])
        eta_loo_m.append(fit_loo[:, :, K])
        rms_m.append(np.sqrt(np.mean((full_phase - fit @ B_mat.T) ** 2, axis=1)))
        pred_con = disp_loo + r_con @ P_n.T
        cv_m.append((weight - (y_flat * np.exp(1j * pred_con)).real).sum(axis=2) / total_weight)

    c2_hat = fits[1][:, K + 1]
    tau_full_max = np.max(np.abs(fits[2][:, K + 1 :]), axis=1)

    imp_01 = cv_m[0] - cv_m[1]
    imp_02 = cv_m[0] - cv_m[2]
    imp_12 = cv_m[1] - cv_m[2]
    need_delay = (
        (imp_01.mean(axis=1) > pc["cv_gain_01"] + pc["cv_se_factor"] * _se(imp_01))
        | (imp_02.mean(axis=1) > pc["cv_gain_01"] + pc["cv_se_factor"] * _se(imp_02))
    )
    promote_full = imp_12.mean(axis=1) > pc["cv_gain_12"] + pc["cv_se_factor"] * _se(imp_12)
    nmo_ok = np.abs(c2_hat) <= pc["nmo_clip_c2"]
    full_ok = tau_full_max <= pc["clip_tau_loc_s"]

    tier = np.zeros(n, dtype=int)
    tier[need_delay & ~promote_full & nmo_ok] = 1
    tier[need_delay & (promote_full | ~nmo_ok) & full_ok] = 2

    eta_chosen = np.where(tier == 0, eta_m[0], np.where(tier == 1, eta_m[1], eta_m[2]))
    eta_loo_chosen = np.where(
        (tier == 0)[:, None],
        eta_loo_m[0],
        np.where((tier == 1)[:, None], eta_loo_m[1], eta_loo_m[2]),
    )
    chosen_rms = np.where(tier == 0, rms_m[0], np.where(tier == 1, rms_m[1], rms_m[2]))
    chosen_cv = np.where(
        (tier == 0)[:, None], cv_m[0], np.where((tier == 1)[:, None], cv_m[1], cv_m[2])
    ).mean(axis=1)

    gap = eta_chosen - apparent
    gap_full = eta_m[2] - apparent
    loo_gap = eta_loo_chosen - amplitude_loo
    se_chosen = _jack_se(loo_gap)
    se_full = _jack_se(eta_loo_m[2] - amplitude_loo)

    influence = np.max(np.abs(loo_gap - loo_gap.mean(axis=1, keepdims=True)), axis=1)
    leverage = influence / np.maximum(loo_gap.std(axis=1), 1e-14)
    info = (
        ~reject
        & (chosen_cv <= pc["cv_max_loss"])
        & (chosen_rms <= pc["rms_max"])
        & (leverage <= pc["leverage_limit"])
    )
    upper = np.abs(gap) + pc["t_90"] * se_chosen
    lower = np.maximum(0.0, np.abs(gap) - pc["t_90"] * se_chosen)
    mp_guard = info & (se_chosen <= pc["guard_max_se"]) & (lower <= pc["guard_tol"])

    return {
        "mp_guard": mp_guard,
        "reject": reject,
        "tier": tier,
        "c2_hat": c2_hat,
        "gap": gap,
        "gap_full": gap_full,
        "se": se_chosen,
        "se_full": se_full,
        "cv": chosen_cv,
        "rms": chosen_rms,
        "eta_phase": eta_chosen,
        "r_nmo": float(des["r_nmo"]),
        "r_full": float(des["r_full"]),
        "r_1pair": float(des["r_1pair"]),
    }


def lineage_policy_land(
    values: np.ndarray,
    err: np.ndarray,
    groups: np.ndarray,
    anchor_trusted: np.ndarray,
    anchor_collocated: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Land provenance lineage policy extending P4.5 lineage_policy cleanly.

    Adds explicit `anchor_collocated` check: a non-collocated regional well (e.g. Utah FORGE
    Well 58-32 at 2.4-2.7 km offset) is automatically downgraded to untrusted (`anchor_trusted=False`)
    so it cannot masquerade as a local collocated VSP anchor.
    """
    eff_trusted = np.asarray(anchor_trusted, dtype=bool).copy()
    if anchor_collocated is not None:
        eff_trusted &= np.asarray(anchor_collocated, dtype=bool)
    return p45.lineage_policy(values, err, groups, eff_trusted)
