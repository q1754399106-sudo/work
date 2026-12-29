"""Stratified Paired Bootstrap, Wilcoxon Signed-Rank, Power Simulation & Section 5 Verdict Engine for M5."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


def _wilcoxon_twosided_safe(d: np.ndarray) -> Tuple[float, bool]:
    """Two-sided Wilcoxon signed-rank p-value; all-zero vector explicitly returns (1.0, True)."""
    arr = np.asarray(d, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0, True
    nz = arr[np.abs(arr) > 1e-15]
    if nz.size == 0:
        return 1.0, True
    try:
        res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method="auto")
        p = float(res.pvalue)
        return (p if np.isfinite(p) else 1.0), False
    except ValueError:
        return 1.0, True


def _stratified_bootstrap_ci(
    d_by_stratum: Dict[Tuple[str, str], np.ndarray],
    n_boot: int = 10000,
    seed: int = 65001,
) -> Tuple[float, float, float]:
    """Equal-regime-weighted stratified paired bootstrap across (regime, family) strata.

    Returns (point_mean, ci95_lo, ci95_hi).
    """
    strata_keys = sorted(d_by_stratum.keys())
    regimes = sorted({k[0] for k in strata_keys})
    if not strata_keys:
        return float("nan"), float("nan"), float("nan")

    # Compute equal-weighted point estimate across regimes
    reg_vals: Dict[str, List[np.ndarray]] = defaultdict(list)
    for r, f in strata_keys:
        reg_vals[r].append(np.asarray(d_by_stratum[(r, f)], dtype=np.float64))
    point_mean = float(np.mean([np.mean(np.concatenate(reg_vals[r])) for r in regimes]))

    rng = np.random.default_rng(int(seed))
    reg_boot_sums = {r: np.zeros(int(n_boot), dtype=np.float64) for r in regimes}
    reg_counts = {r: 0 for r in regimes}

    # Chunk bootstrap iterations to keep memory modest even for large N
    chunk = 2000
    for r, f in strata_keys:
        vals = np.asarray(d_by_stratum[(r, f)], dtype=np.float64)
        nh = len(vals)
        if nh == 0:
            continue
        reg_counts[r] += nh
        pos = 0
        while pos < n_boot:
            b = min(chunk, n_boot - pos)
            idx = rng.integers(0, nh, size=(b, nh))
            reg_boot_sums[r][pos : pos + b] += np.sum(vals[idx], axis=1)
            pos += b

    boot_overall = np.zeros(int(n_boot), dtype=np.float64)
    for r in regimes:
        boot_overall += reg_boot_sums[r] / max(reg_counts[r], 1)
    boot_overall /= float(len(regimes))

    lo, hi = np.percentile(boot_overall, [2.5, 97.5])
    return point_mean, float(lo), float(hi)


def _index_rows(rows: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    idx: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for r in rows:
        key = (str(r["mother_model_id"]), int(r["seed"]))
        if key in idx:
            raise ValueError(f"Duplicate (mother_model_id, seed) key detected: {key}")
        idx[key] = r
    return idx


def paired_mother_model_analysis(
    rows_cand: Sequence[Dict[str, Any]],
    rows_ref: Sequence[Dict[str, Any]],
    metric: str,
    higher_is_better: bool,
    n_boot: int = 10000,
    seed: int = 65001,
    regime_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Section 5 exact paired analysis: same-seed diff per mother model -> seed mean -> stratified bootstrap + Wilcoxon + LOSO."""
    idx_c = _index_rows(rows_cand)
    idx_r = _index_rows(rows_ref)

    common_keys = sorted(set(idx_c.keys()) & set(idx_r.keys()))
    if len(common_keys) != len(idx_c) or len(common_keys) != len(idx_r):
        raise ValueError(
            f"Candidate/reference key mismatch: cand={len(idx_c)}, ref={len(idx_r)}, common={len(common_keys)}"
        )

    reg_allow = set(regime_filter) if regime_filter is not None else None
    seeds = sorted({k[1] for k in common_keys})
    mids = sorted({k[0] for k in common_keys if (reg_allow is None or str(idx_c[k]["test_regime"]) in reg_allow)})

    if not mids:
        raise ValueError(f"No mother models matched filter {regime_filter}")

    # Organize per mother model & per seed
    meta_by_mid: Dict[str, Tuple[str, str]] = {}
    diff_matrix = np.empty((len(mids), len(seeds)), dtype=np.float64)
    cand_matrix = np.empty((len(mids), len(seeds)), dtype=np.float64)
    ref_matrix = np.empty((len(mids), len(seeds)), dtype=np.float64)

    for i, mid in enumerate(mids):
        for j, sd in enumerate(seeds):
            rc = idx_c[(mid, sd)]
            rr = idx_r[(mid, sd)]
            if i == 0 or mid not in meta_by_mid:
                meta_by_mid[mid] = (str(rc["test_regime"]), str(rc["family"]))
            vc = float(rc[metric])
            vr = float(rr[metric])
            cand_matrix[i, j] = vc
            ref_matrix[i, j] = vr
            diff_matrix[i, j] = vc - vr

    def _compute_for_seed_cols(col_indices: Sequence[int], boot_seed: int) -> Dict[str, Any]:
        sub_d = diff_matrix[:, col_indices]
        sub_c = cand_matrix[:, col_indices]
        sub_r = ref_matrix[:, col_indices]
        d_bar = np.mean(sub_d, axis=1)
        c_bar = np.mean(sub_c, axis=1)
        r_bar = np.mean(sub_r, axis=1)

        d_by_stratum: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        c_by_reg: Dict[str, List[float]] = defaultdict(list)
        r_by_reg: Dict[str, List[float]] = defaultdict(list)
        for i, mid in enumerate(mids):
            reg, fam = meta_by_mid[mid]
            d_by_stratum[(reg, fam)].append(float(d_bar[i]))
            c_by_reg[reg].append(float(c_bar[i]))
            r_by_reg[reg].append(float(r_bar[i]))

        d_strata_np = {k: np.asarray(v, dtype=np.float64) for k, v in d_by_stratum.items()}
        mean_delta, ci_lo, ci_hi = _stratified_bootstrap_ci(d_strata_np, n_boot=n_boot, seed=boot_seed)
        p_w, all_zero = _wilcoxon_twosided_safe(d_bar)
        cand_mean = float(np.mean([np.mean(c_by_reg[r]) for r in sorted(c_by_reg.keys())]))
        ref_mean = float(np.mean([np.mean(r_by_reg[r]) for r in sorted(r_by_reg.keys())]))
        wins = int(np.sum(d_bar > 0.0)) if higher_is_better else int(np.sum(d_bar < 0.0))
        ci_pass = (ci_lo > 0.0) if higher_is_better else (ci_hi < 0.0)
        return {
            "n_mother_models": len(mids),
            "n_seeds": len(col_indices),
            "cand_mean": cand_mean,
            "ref_mean": ref_mean,
            "mean_delta": mean_delta,
            "median_delta": float(np.median(d_bar)),
            "std_delta": float(np.std(d_bar, ddof=1)) if len(d_bar) > 1 else 0.0,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "p_wilcoxon": p_w,
            "all_zero": all_zero,
            "wins": wins,
            "ci_strictly_favorable": bool(ci_pass),
            "ci_crosses_zero": bool(ci_lo <= 0.0 <= ci_hi),
            "stat_pass_p05": bool(ci_pass and (p_w < 0.05) and (not all_zero)),
            "per_mother_delta": d_bar.tolist(),
        }

    overall = _compute_for_seed_cols(list(range(len(seeds))), boot_seed=seed)

    # Per-seed individual breakdown
    per_seed: List[Dict[str, Any]] = []
    for j, sd in enumerate(seeds):
        reg_c: Dict[str, List[float]] = defaultdict(list)
        reg_r: Dict[str, List[float]] = defaultdict(list)
        reg_d: Dict[str, List[float]] = defaultdict(list)
        for i, mid in enumerate(mids):
            reg, _ = meta_by_mid[mid]
            reg_c[reg].append(float(cand_matrix[i, j]))
            reg_r[reg].append(float(ref_matrix[i, j]))
            reg_d[reg].append(float(diff_matrix[i, j]))
        regs = sorted(reg_d.keys())
        md = float(np.mean([np.mean(reg_d[r]) for r in regs]))
        improved = (md > 0.0) if higher_is_better else (md < 0.0)
        per_seed.append({
            "seed": sd,
            "cand_mean": float(np.mean([np.mean(reg_c[r]) for r in regs])),
            "ref_mean": float(np.mean([np.mean(reg_r[r]) for r in regs])),
            "mean_delta": md,
            "improved": bool(improved),
        })

    # Leave-One-Seed-Out (LOSO) sensitivity analysis
    loso: List[Dict[str, Any]] = []
    if len(seeds) >= 2:
        for drop_j, drop_sd in enumerate(seeds):
            keep = [k for k in range(len(seeds)) if k != drop_j]
            sub = _compute_for_seed_cols(keep, boot_seed=seed + 100 + drop_j)
            sub.pop("per_mother_delta", None)
            loso.append({"dropped_seed": drop_sd, **sub})

    # Per-regime breakdown
    by_regime: Dict[str, Dict[str, Any]] = {}
    all_regs = sorted({meta_by_mid[m][0] for m in mids})
    if len(all_regs) > 1:
        for r_idx, rname in enumerate(all_regs):
            r_mids = [i for i, m in enumerate(mids) if meta_by_mid[m][0] == rname]
            d_bar_r = np.mean(diff_matrix[r_mids, :], axis=1)
            c_bar_r = np.mean(cand_matrix[r_mids, :], axis=1)
            r_bar_r = np.mean(ref_matrix[r_mids, :], axis=1)
            d_strata_r: Dict[Tuple[str, str], List[float]] = defaultdict(list)
            for i in r_mids:
                d_strata_r[meta_by_mid[mids[i]]].append(float(np.mean(diff_matrix[i, :])))
            md_r, lo_r, hi_r = _stratified_bootstrap_ci(
                {k: np.asarray(v, dtype=np.float64) for k, v in d_strata_r.items()},
                n_boot=n_boot,
                seed=seed + 1000 + r_idx,
            )
            pw_r, az_r = _wilcoxon_twosided_safe(d_bar_r)
            by_regime[rname] = {
                "n_mother_models": len(r_mids),
                "cand_mean": float(np.mean(c_bar_r)),
                "ref_mean": float(np.mean(r_bar_r)),
                "mean_delta": md_r,
                "ci95_lo": lo_r,
                "ci95_hi": hi_r,
                "p_wilcoxon": pw_r,
                "all_zero": az_r,
            }

    return {
        "metric": metric,
        "higher_is_better": bool(higher_is_better),
        "seeds": seeds,
        "mother_model_ids": mids,
        "overall": {k: v for k, v in overall.items() if k != "per_mother_delta"},
        "per_mother_delta": overall["per_mother_delta"],
        "per_seed": per_seed,
        "n_seeds_improved": int(sum(1 for ps in per_seed if ps["improved"])),
        "loso_sensitivity": loso,
        "by_regime": by_regime,
    }


def count_seeds_simultaneously_improved(
    beta_analysis: Dict[str, Any],
    snr_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    """Count seeds that simultaneously achieve beta_delta < 0 AND snr_delta > 0."""
    b_map = {int(r["seed"]): r for r in beta_analysis["per_seed"]}
    s_map = {int(r["seed"]): r for r in snr_analysis["per_seed"]}
    seeds = sorted(set(b_map.keys()) & set(s_map.keys()))
    details = []
    n_both = 0
    for sd in seeds:
        b_ok = bool(b_map[sd]["improved"])
        s_ok = bool(s_map[sd]["improved"])
        both = b_ok and s_ok
        if both:
            n_both += 1
        details.append({
            "seed": sd,
            "delta_beta": float(b_map[sd]["mean_delta"]),
            "delta_snr": float(s_map[sd]["mean_delta"]),
            "beta_improved": b_ok,
            "snr_improved": s_ok,
            "both_improved": both,
        })
    return {"n_seeds_total": len(seeds), "n_seeds_both_improved": n_both, "per_seed": details}


def simulate_confirm_sample_size_power(
    dev_rows_g: Sequence[Dict[str, Any]],
    dev_rows_m2: Sequence[Dict[str, Any]],
    candidate_sizes: Sequence[int] = (480, 720, 960),
    target_delta_beta: float = -0.020,
    target_delta_snr: float = 0.20,
    n_trials: int = 2000,
    n_inner_boot: int = 1000,
    min_joint_pass_rate: float = 0.80,
    alpha: float = 0.05,
    seed: int = 65002,
) -> Dict[str, Any]:
    """Section 4 Step 3 empirical joint power simulation preserving cross-metric correlation within 24 strata."""
    an_b = paired_mother_model_analysis(dev_rows_g, dev_rows_m2, "beta_rmse", higher_is_better=False, n_boot=500, seed=seed)
    an_s = paired_mother_model_analysis(dev_rows_g, dev_rows_m2, "snr_full", higher_is_better=True, n_boot=500, seed=seed + 1)

    mids = an_b["mother_model_ids"]
    idx_g = _index_rows(dev_rows_g)
    sd0 = an_b["seeds"][0]
    d_b = np.asarray(an_b["per_mother_delta"], dtype=np.float64)
    d_s = np.asarray(an_s["per_mother_delta"], dtype=np.float64)

    # Group paired (d_b, d_s) by 24 (regime, family) strata and center within each stratum
    strata_indices: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, mid in enumerate(mids):
        r = idx_g[(mid, sd0)]
        strata_indices[(str(r["test_regime"]), str(r["family"]))].append(i)

    strata_keys = sorted(strata_indices.keys())
    n_strata = len(strata_keys)
    centered_b_list: List[np.ndarray] = []
    centered_s_list: List[np.ndarray] = []
    all_res_b: List[float] = []
    all_res_s: List[float] = []

    for sk in strata_keys:
        ii = strata_indices[sk]
        rb = d_b[ii] - float(np.mean(d_b[ii]))
        rs = d_s[ii] - float(np.mean(d_s[ii]))
        centered_b_list.append(rb + float(target_delta_beta))
        centered_s_list.append(rs + float(target_delta_snr))
        all_res_b.extend(rb.tolist())
        all_res_s.extend(rs.tolist())

    res_b_arr = np.asarray(all_res_b, dtype=np.float64)
    res_s_arr = np.asarray(all_res_s, dtype=np.float64)
    corr_bs = float(np.corrcoef(res_b_arr, res_s_arr)[0, 1]) if (np.std(res_b_arr) > 1e-12 and np.std(res_s_arr) > 1e-12) else 0.0

    # Stack strata pools into (n_strata, m_h) assuming balanced dev strata
    strata_lens = {len(x) for x in centered_b_list}
    uniform_pool = (len(strata_lens) == 1)
    if uniform_pool:
        pool_b = np.stack(centered_b_list, axis=0)  # (S, m_h)
        pool_s = np.stack(centered_s_list, axis=0)  # (S, m_h)
        m_h = pool_b.shape[1]
    else:
        pool_b = None
        pool_s = None
        m_h = 0

    rng = np.random.default_rng(int(seed))
    strata_ar = np.arange(n_strata)[:, None]
    results_by_size: Dict[str, Dict[str, Any]] = {}
    selected_n: Optional[int] = None

    for n_tot in [int(x) for x in candidate_sizes]:
        if n_tot % n_strata != 0:
            raise ValueError(f"Candidate confirm size {n_tot} not divisible by {n_strata} strata")
        nh = n_tot // n_strata
        pass_b = 0
        pass_s = 0
        pass_joint = 0

        for _ in range(int(n_trials)):
            if uniform_pool and pool_b is not None and pool_s is not None:
                draw_idx = rng.integers(0, m_h, size=(n_strata, nh))
                sb = pool_b[strata_ar, draw_idx]  # (S, nh)
                ss = pool_s[strata_ar, draw_idx]  # (S, nh)
            else:
                sb = np.empty((n_strata, nh), dtype=np.float64)
                ss = np.empty((n_strata, nh), dtype=np.float64)
                for h_i in range(n_strata):
                    di = rng.integers(0, len(centered_b_list[h_i]), size=nh)
                    sb[h_i] = centered_b_list[h_i][di]
                    ss[h_i] = centered_s_list[h_i][di]

            # Vectorized inner stratified bootstrap across all strata (same resampling preserves pairing)
            b_idx = rng.integers(0, nh, size=(int(n_inner_boot), n_strata, nh))
            s_idx = np.broadcast_to(np.arange(n_strata)[None, :, None], b_idx.shape)
            boot_b = sb[s_idx, b_idx].mean(axis=(1, 2))
            boot_s = ss[s_idx, b_idx].mean(axis=(1, 2))
            ci_b_hi = float(np.percentile(boot_b, 97.5))
            ci_s_lo = float(np.percentile(boot_s, 2.5))

            p_b, az_b = _wilcoxon_twosided_safe(sb.ravel())
            p_s, az_s = _wilcoxon_twosided_safe(ss.ravel())

            ok_b = (ci_b_hi < 0.0) and (p_b < alpha) and (not az_b)
            ok_s = (ci_s_lo > 0.0) and (p_s < alpha) and (not az_s)
            if ok_b:
                pass_b += 1
            if ok_s:
                pass_s += 1
            if ok_b and ok_s:
                pass_joint += 1

        rate_b = pass_b / float(n_trials)
        rate_s = pass_s / float(n_trials)
        rate_j = pass_joint / float(n_trials)
        results_by_size[str(n_tot)] = {
            "n_confirm": n_tot,
            "n_per_stratum": nh,
            "n_trials": int(n_trials),
            "n_inner_boot": int(n_inner_boot),
            "beta_pass_rate": rate_b,
            "snr_pass_rate": rate_s,
            "joint_pass_rate": rate_j,
            "meets_threshold": bool(rate_j >= min_joint_pass_rate),
        }
        if selected_n is None and rate_j >= min_joint_pass_rate:
            selected_n = n_tot

    return {
        "n_dev_mother_models": len(mids),
        "n_strata": n_strata,
        "target_delta_beta": float(target_delta_beta),
        "target_delta_snr_db": float(target_delta_snr),
        "empirical_residual_corr_beta_snr": corr_bs,
        "empirical_residual_std_beta": float(np.std(res_b_arr, ddof=1)),
        "empirical_residual_std_snr": float(np.std(res_s_arr, ddof=1)),
        "min_joint_pass_rate": float(min_joint_pass_rate),
        "by_size": results_by_size,
        "recommended_n_confirm": selected_n,
        "decision": f"PROCEED_N{selected_n}" if selected_n is not None else "PAUSE_CONFIRM",
    }


def evaluate_m5_confirmation_verdicts(
    rows_g: Sequence[Dict[str, Any]],
    rows_m2: Sequence[Dict[str, Any]],
    rows_l: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Full Section 5 pre-registered confirmation adjudication (C1, C2, C3) + Section 6 routing + worst cases."""
    st = cfg["stats"]
    n_boot = int(st["bootstrap_iters"])
    b_seed = int(st["bootstrap_seed"])
    alpha = float(st["alpha"])
    min_seeds_both = int(st["min_confirm_seeds_both_improved"])
    oob_cap = float(st["deep_oob_max_mean"])

    # Primary comparisons: G vs M2
    g_vs_m2_beta = paired_mother_model_analysis(rows_g, rows_m2, "beta_rmse", False, n_boot=n_boot, seed=b_seed)
    g_vs_m2_snr = paired_mother_model_analysis(rows_g, rows_m2, "snr_full", True, n_boot=n_boot, seed=b_seed + 1)
    g_vs_m2_seeds = count_seeds_simultaneously_improved(g_vs_m2_beta, g_vs_m2_snr)

    c1_pass = bool(
        (g_vs_m2_beta["overall"]["ci95_hi"] < 0.0)
        and (g_vs_m2_snr["overall"]["ci95_lo"] > 0.0)
        and (g_vs_m2_beta["overall"]["p_wilcoxon"] < alpha)
        and (g_vs_m2_snr["overall"]["p_wilcoxon"] < alpha)
        and (not g_vs_m2_beta["overall"]["all_zero"])
        and (not g_vs_m2_snr["overall"]["all_zero"])
        and (g_vs_m2_seeds["n_seeds_both_improved"] >= min_seeds_both)
    )

    # Secondary comparison: G vs L (global scope incremental contribution)
    g_vs_l_beta = paired_mother_model_analysis(rows_g, rows_l, "beta_rmse", False, n_boot=n_boot, seed=b_seed + 10)
    g_vs_l_snr = paired_mother_model_analysis(rows_g, rows_l, "snr_full", True, n_boot=n_boot, seed=b_seed + 11)
    g_vs_l_seeds = count_seeds_simultaneously_improved(g_vs_l_beta, g_vs_l_snr)

    g_beats_l_dual = bool(
        (g_vs_l_beta["overall"]["ci95_hi"] < 0.0)
        and (g_vs_l_snr["overall"]["ci95_lo"] > 0.0)
        and (g_vs_l_beta["overall"]["p_wilcoxon"] < alpha)
        and (g_vs_l_snr["overall"]["p_wilcoxon"] < alpha)
        and (not g_vs_l_beta["overall"]["all_zero"])
        and (not g_vs_l_snr["overall"]["all_zero"])
        and (g_vs_l_seeds["n_seeds_both_improved"] >= min_seeds_both)
    )
    c2_pass = bool(c1_pass and g_beats_l_dual)

    # Also evaluate L vs M2 for transparent Section 6 routing & anti-selective reporting
    l_vs_m2_beta = paired_mother_model_analysis(rows_l, rows_m2, "beta_rmse", False, n_boot=n_boot, seed=b_seed + 20)
    l_vs_m2_snr = paired_mother_model_analysis(rows_l, rows_m2, "snr_full", True, n_boot=n_boot, seed=b_seed + 21)

    # C3 Auxiliary guardrails (v1.1 locked confirmation section-mean definitions + worst-case tracking)
    t1c_beta = paired_mother_model_analysis(
        rows_g, rows_m2, "beta_rmse", False, n_boot=n_boot, seed=b_seed + 30, regime_filter=["T1c_GasChimney_Colored"]
    )
    t1c_tstar = paired_mother_model_analysis(
        rows_g, rows_m2, "tstar_rmse_ms", False, n_boot=n_boot, seed=b_seed + 31, regime_filter=["T1c_GasChimney_Colored"]
    )
    colored_snr = paired_mother_model_analysis(
        rows_g, rows_m2, "snr_full", True, n_boot=n_boot, seed=b_seed + 32,
        regime_filter=["T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB"],
    )
    lag_p95 = paired_mother_model_analysis(rows_g, rows_m2, "abs_lag_ms_p95", False, n_boot=n_boot, seed=b_seed + 33)
    deep_oob = paired_mother_model_analysis(rows_g, rows_m2, "deep_oob_ratio", False, n_boot=n_boot, seed=b_seed + 34)
    l0_corr = paired_mother_model_analysis(rows_g, rows_m2, "mean_l0", True, n_boot=n_boot, seed=b_seed + 35)
    maxr_corr = paired_mother_model_analysis(rows_g, rows_m2, "mean_max_r", True, n_boot=n_boot, seed=b_seed + 36)

    g_oob_vals = [float(r["deep_oob_ratio"]) for r in rows_g]
    c3_checks = {
        "t1c_beta_non_increasing": bool(t1c_beta["overall"]["mean_delta"] <= 0.0),
        "t1c_tstar_non_increasing": bool(t1c_tstar["overall"]["mean_delta"] <= 0.0),
        "colored_pool_snr_improved": bool(colored_snr["overall"]["mean_delta"] > 0.0),
        "abs_lag_p95_non_increasing": bool(lag_p95["overall"]["mean_delta"] <= 0.0),
        "deep_oob_mean_lt_0_05": bool(deep_oob["overall"]["cand_mean"] < oob_cap),
        "deep_oob_max_single_section": float(np.max(g_oob_vals)) if g_oob_vals else float("nan"),
    }
    c3_pass = bool(
        c1_pass
        and c3_checks["t1c_beta_non_increasing"]
        and c3_checks["t1c_tstar_non_increasing"]
        and c3_checks["colored_pool_snr_improved"]
        and c3_checks["abs_lag_p95_non_increasing"]
        and c3_checks["deep_oob_mean_lt_0_05"]
    )

    # Section 6 next-step decision router
    b_imp = bool(g_vs_m2_beta["overall"]["mean_delta"] < 0.0)
    s_imp = bool(g_vs_m2_snr["overall"]["mean_delta"] > 0.0)
    if c1_pass and c2_pass:
        route = "M5.4_Q_Guidance_Ablation"
    elif c1_pass and not c2_pass:
        route = "M5.1b_EqualBudgetConvControl_CheckResidualNorm"
    elif b_imp and not s_imp:
        route = "M5.2_QBranchOnly_GatedFusion"
    elif s_imp and not b_imp:
        route = "M5.3_ChimneyTstar_PhysicalTimeEncoding"
    elif (not b_imp) and (not s_imp):
        route = "STOP_RecordNegativeResult_VerifyImplementation"
    else:
        route = "INSUFFICIENT_EVIDENCE_CI_CROSSES_ZERO"

    # Worst-case per-regime sections for G vs M2
    mids = g_vs_m2_beta["mother_model_ids"]
    db = g_vs_m2_beta["per_mother_delta"]
    ds = g_vs_m2_snr["per_mother_delta"]
    idx_g = _index_rows(rows_g)
    sd0 = g_vs_m2_beta["seeds"][0]
    worst_by_regime: Dict[str, Dict[str, Any]] = {}
    for i, mid in enumerate(mids):
        reg = str(idx_g[(mid, sd0)]["test_regime"])
        cur = worst_by_regime.setdefault(reg, {"worst_beta_delta": None, "worst_snr_delta": None})
        item = {"mother_model_id": mid, "family": str(idx_g[(mid, sd0)]["family"]), "delta_beta": db[i], "delta_snr": ds[i]}
        if cur["worst_beta_delta"] is None or db[i] > cur["worst_beta_delta"]["delta_beta"]:
            cur["worst_beta_delta"] = item
        if cur["worst_snr_delta"] is None or ds[i] < cur["worst_snr_delta"]["delta_snr"]:
            cur["worst_snr_delta"] = item

    eng = st["engineering_targets_reference_only"]
    return {
        "verdicts": {
            "C1_G_beats_M2_dual": "PASS" if c1_pass else "FAIL",
            "C2_Global_scope_contribution": "PASS" if c2_pass else "FAIL",
            "C3_Application_value_guard": "PASS" if c3_pass else "FAIL",
        },
        "section6_recommended_next_step": route,
        "engineering_targets_reference_only": {
            "beta_target": float(eng["beta_rmse_max"]),
            "g_beta_mean": float(g_vs_m2_beta["overall"]["cand_mean"]),
            "g_meets_beta_target": bool(g_vs_m2_beta["overall"]["cand_mean"] <= float(eng["beta_rmse_max"])),
            "snr_target": float(eng["snr_full_db_min"]),
            "g_snr_mean": float(g_vs_m2_snr["overall"]["cand_mean"]),
            "g_meets_snr_target": bool(g_vs_m2_snr["overall"]["cand_mean"] >= float(eng["snr_full_db_min"])),
        },
        "G_vs_M2": {
            "beta_rmse": {k: v for k, v in g_vs_m2_beta.items() if k != "per_mother_delta"},
            "snr_full": {k: v for k, v in g_vs_m2_snr.items() if k != "per_mother_delta"},
            "simultaneous_seeds": g_vs_m2_seeds,
            "mean_l0": {k: v for k, v in l0_corr.items() if k != "per_mother_delta"},
            "mean_max_r": {k: v for k, v in maxr_corr.items() if k != "per_mother_delta"},
            "abs_lag_ms_p95": {k: v for k, v in lag_p95.items() if k != "per_mother_delta"},
            "deep_oob_ratio": {k: v for k, v in deep_oob.items() if k != "per_mother_delta"},
            "t1c_beta_rmse": {k: v for k, v in t1c_beta.items() if k != "per_mother_delta"},
            "t1c_tstar_rmse_ms": {k: v for k, v in t1c_tstar.items() if k != "per_mother_delta"},
            "colored_pool_snr_full": {k: v for k, v in colored_snr.items() if k != "per_mother_delta"},
        },
        "G_vs_L": {
            "beta_rmse": {k: v for k, v in g_vs_l_beta.items() if k != "per_mother_delta"},
            "snr_full": {k: v for k, v in g_vs_l_snr.items() if k != "per_mother_delta"},
            "simultaneous_seeds": g_vs_l_seeds,
        },
        "L_vs_M2": {
            "beta_rmse": {k: v for k, v in l_vs_m2_beta.items() if k != "per_mother_delta"},
            "snr_full": {k: v for k, v in l_vs_m2_snr.items() if k != "per_mother_delta"},
        },
        "c3_auxiliary_checks": c3_checks,
        "worst_case_by_regime": worst_by_regime,
    }
