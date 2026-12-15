"""WP0-1 v2: Theorem 5.1 Verification + Paired Multi-Path Synthetic Confirmation + Weak-Anchor Stress.

100% READ-ONLY on P4.4, P4.5, and P5 Gate-0 v1.
Uses fresh unused v2 seeds (dev=202612160, confirm=202612161, stress=202612162).
Adds `weak_anchor_shared_pos` adversarial provenance stress demonstrating that v1 (no sigma cap)
gets bypassed by wide-SE anchors (SE=15..35/1000) whereas v2 (`anchor_max_sigma=0.0040`) rejects 100%.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import mp_core_v2 as MP2

# Load v1 WP0-1 simulation helpers READ-ONLY while sharing the EXACT SAME mp_core/p45/p44 modules
sys.modules["mp_core"] = MP2.v1_core
_v1_wp01_spec = importlib.util.spec_from_file_location(
    "p5_v1_wp01_ro", MP2.V1_ROOT / "scripts/wp01_multipath_theory_and_synth.py"
)
v1_wp01 = importlib.util.module_from_spec(_v1_wp01_spec)
_v1_wp01_spec.loader.exec_module(v1_wp01)
assert v1_wp01.p45 is MP2.p45 and v1_wp01.p44 is MP2.p44

p45 = MP2.p45
p44 = MP2.p44
CFG = MP2.V2_CFG
OLD = MP2.OLD_CFG
ROOT = MP2.V2_ROOT


def _summarize(meta: Dict[str, Any], methods: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    return v1_wp01._summarize_methods(meta, methods)


def evaluate_weak_anchor_batch(
    data: Dict[str, Any],
    grid: p45.Grid,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Adversarial `weak_anchor_shared_pos` scenario:
    All 3 primary sensors share +0.005 common bias (group=1); independent trusted anchor is UNBIASED
    but imprecise (sigma_anchor ~ U(0.015, 0.035), mirroring v1's SE=37.4/1000 segmented VSP!).
    Compares v1 policy (no sigma cap) vs v2 policy (`anchor_max_sigma=0.0040`).
    """
    p45_sum = p45.summarize_inputs(data, grid)
    x, m, se_m, _, _, _, _ = p45_sum
    diag_mp = MP2.mp_kernel(x, data["cross3"], grid, MP2.TIMES_DEFAULT)

    n = len(m)
    # Build shared_positive external inputs, then inflate anchor sigma to weak_anchor_sigma_range!
    values, precision, groups, anchor = p45.external_observations(data, "shared_positive", rng)
    s_lo, s_hi = CFG["source"]["weak_anchor_sigma_range"]
    weak_sig = rng.uniform(s_lo, s_hi, size=n)
    # Replace anchor reading with unbiased reading at true eta_training with wide weak_sig noise
    values[:, 3] = data["center"][:, 3] + weak_sig * data["sensor_noise"][:, 3]
    precision[:, 3] = weak_sig

    estimates, errors = p45.observations(m, se_m, values, precision)
    invalid = ~np.isfinite(m)
    no = np.zeros(n, dtype=bool)
    yes = ~no
    neutral = np.zeros(n)
    oracle = data["holdout_eta"]
    mp_phase = diag_mp["mp_guard"]
    mp_num_inv = invalid | diag_mp["reject"]

    # v1 policy (no anchor_max_sigma ceiling!)
    v1_eta, v1_se, v1_ok, v1_rej, _ = p45.lineage_policy(estimates, errors, groups, anchor)
    # v2 policy (enforces anchor_max_sigma = 0.0040!)
    v2_eta, v2_se, v2_ok, v2_rej, _, _ = MP2.lineage_policy_land_v2(
        estimates, errors, groups, anchor, np.ones(n, dtype=bool)
    )
    # Naive pool & anchor_only
    avail = np.column_stack((np.ones((n, 3), dtype=bool), anchor))
    p_eta, p_err, p_valid = p45.pool(estimates, errors, avail)
    det_anc = anchor & np.isfinite(estimates[:, 3])

    methods = {
        "R0": p45.output(data, grid, neutral, no, no, no),
        "oracle": p45.output(data, grid, oracle, oracle > 0, no, yes),
        "P5_v1_no_sigcap": p45.score((v1_eta, v1_se, v1_ok, v1_rej), mp_phase, data, grid, mp_num_inv),
        "MP_naive_pool": p45.score((p_eta, p_err, p_valid, ~p_valid), mp_phase, data, grid, mp_num_inv),
        "anchor_only": p45.score((estimates[:, 3], errors[:, 3], det_anc, ~det_anc), mp_phase, data, grid, mp_num_inv),
        "MP_source_policy": p45.score((v2_eta, v2_se, v2_ok, v2_rej), mp_phase, data, grid, mp_num_inv),
    }
    return methods


def run_suite(mode: str, out_path: Path) -> Dict[str, Any]:
    t0 = time.time()
    is_confirm = mode == "confirm"
    root_seed = CFG["seeds"]["confirm_seed"] if is_confirm else CFG["seeds"]["dev_seed"]
    stress_seed = CFG["seeds"]["stress_seed"] if is_confirm else CFG["seeds"]["dev_seed"] + 100
    main_n = CFG["sample_counts"]["main_n"] if is_confirm else CFG["sample_counts"]["dev_n"]
    stress_n = CFG["sample_counts"]["stress_n"] if is_confirm else CFG["sample_counts"]["dev_n"]
    batch = CFG["sample_counts"]["batch"]

    th51 = v1_wp01.theorem_5_1_verification()
    # Also verify analytic weak-anchor rejection under Boundary B
    b_val = 0.005
    apparent = np.full(2, b_val)
    err = np.tile([0.001, 0.001, 0.001, 0.037], (2, 1))  # SE=37/1000 weak anchor
    same_in = np.tile([0.0, b_val, b_val, 0.0], (2, 1))
    est, est_err = p45.observations(apparent, np.full(2, 0.001), same_in, err)
    _, _, ok_wa, rej_wa, _, fl_wa = MP2.lineage_policy_land_v2(
        est, est_err, np.ones((2, 3), dtype=int), np.ones(2, dtype=bool), np.ones(2, dtype=bool)
    )
    th51["boundary_B_weak_anchor_rejected"] = rej_wa.tolist()
    th51["boundary_B_weak_anchor_reject_rate"] = float(np.mean(rej_wa))
    th51["boundary_B_weak_anchor_flagged_imprecise"] = fl_wa["anchor_too_imprecise"].tolist()

    print(
        f"[Theorem 5.1 v2] r_1pair={th51['r_1pair_10_34hz']:.4f} | BndA={th51['summary_max_errors']['boundary_A_max_r_diff']:.2e} | "
        f"BndA'={th51['summary_max_errors']['boundary_Ap_max_r_diff']:.2e} | BndB={th51['summary_max_errors']['boundary_B_max_obs_diff']:.2e} | "
        f"WeakAncRej={th51['boundary_B_weak_anchor_reject_rate']*100:.0f}%",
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

    def _run_3path(specs, base_seed):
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
            weak_batches = []
            do_weak = (family == "p45_main" and case in ("zero", "wide")) or (case == "land_shared_bias")
            dp45_list, dmp_list, anom_list = [], [], []

            for offset in range(0, n_tot, batch):
                nb = min(batch, n_tot - offset)
                data = v1_wp01.simulate_paired_3path(rng, nb, regime, grid, tau_ov, noise_ov, sd_ov)
                anom_list.append(data["true_anom_path"])
                for sc in scenarios:
                    ext = p45.external_observations(data, sc, ext_rng)
                    meth, dp45, dmp, conf = v1_wp01.evaluate_3path_batch(data, grid, ext, sc != "main")
                    tables[sc].append((meth, conf))
                    if sc == "main":
                        dp45_list.append(dp45)
                        dmp_list.append(dmp)
                if do_weak:
                    weak_batches.append(evaluate_weak_anchor_batch(data, grid, ext_rng))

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
                all_rows.extend(_summarize(meta, m_agg))
                if sc != "main":
                    provenance_rows.append(
                        {
                            **meta,
                            "n": int(len(c_agg)),
                            "conflict_count": int(c_agg.sum()),
                            "conflict_rate": float(c_agg.mean()),
                        }
                    )

            if do_weak:
                w_agg = {k: np.concatenate([wb[k] for wb in weak_batches]) for k in weak_batches[0]}
                w_meta = {
                    "family": "p5_v2_weak_anchor",
                    "case": f"{case}__weak_anchor_shared_pos",
                    "regime": regime,
                    "scenario": "weak_anchor_shared_pos",
                }
                all_rows.extend(_summarize(w_meta, w_agg))

            print(
                f"  [{family}/{case}] n={n_tot} | SE p45={phase_diags[-1]['p45_mean_se']:.5f} -> mp={phase_diags[-1]['mp_mean_se']:.5f} | "
                f"tier0/1/2={phase_diags[-1]['mp_tier0_rate']:.2f}/{phase_diags[-1]['mp_tier1_rate']:.2f}/{phase_diags[-1]['mp_tier2_rate']:.2f}",
                flush=True,
            )

    _run_3path(specs_main, root_seed)
    _run_3path(specs_land, root_seed + 1000)

    # Multi-offset NMO regime (`land_offset_nmo`)
    nmo_seed = np.random.SeedSequence(root_seed + 2000)
    rng_nmo = np.random.default_rng(nmo_seed)
    ext_nmo = np.random.default_rng(nmo_seed.spawn(1)[0])
    grid_std = p45.Grid()
    nmo_batches, dp45_nmo, dmp_nmo = [], [], []
    for offset in range(0, main_n, batch):
        nb = min(batch, main_n - offset)
        dn = v1_wp01.simulate_offset_nmo(rng_nmo, nb, grid_std)
        ex = p45.external_observations(dn, "main", ext_nmo)
        meth, dp, dm = v1_wp01.evaluate_offset_nmo_batch(dn, grid_std, ex)
        nmo_batches.append(meth)
        dp45_nmo.append(dp)
        dmp_nmo.append(dm)
    m_nmo = {k: np.concatenate([b_m[k] for b_m in nmo_batches]) for k in nmo_batches[0]}
    all_rows.extend(
        _summarize(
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

    _run_3path(specs_stress, stress_seed)

    n_bad_num = sum(
        1 for r in all_rows for v in r.values() if isinstance(v, float) and (not np.isfinite(v))
    )
    doc = {
        "mode": mode,
        "version": "v2.0",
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
    print(f"[WP0-1 v2 {mode}] DONE in {doc['elapsed_s']:.1f}s -> {out_path} (rows={len(all_rows)}, nan_inf={n_bad_num})", flush=True)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "confirm"), required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (ROOT / "results" / f"wp01_v2_{args.mode}.json")
    run_suite(args.mode, out)


if __name__ == "__main__":
    main()
