"""Suite B: Real Volve Full 10-Well Field Benchmark (B1: All-10 Pure US + B2: Spatial 2-Fold Cross-Well SS).

Zero omission: ALL 10 real wells (F-1, F-1_A, F-4, F-5, F-11_A, F-11_T2, F-12, F-14, F-15, F-15_A)
evaluated on authentic curved arbitrary-line 2D curtains from MIG_RAW.segy with:
- Exact VSP surface-to-target Q_VSP (t_offset=1.2 s) & unsupervised per-curtain f_ref=f_dom
- Hard-enforced f_max_hz = min(f_coh_max, 58.0) Hz preventing OOB noise blow-up
- Full N=10 paired stats (t-test + Wilcoxon + 95% bootstrap CI) & N=8 spatial-cluster stats
- Per-well atomic checkpointing to results/suite_b_volve10.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import aci_1d_tw_unsupervised, aci_2d_dip_tw_unsupervised, acs_inverse_q
from datasets import (
    VOLVE_10_WELLS,
    VOLVE_FOLD_A,
    VOLVE_FOLD_B,
    VOLVE_SPATIAL_GROUPS,
    load_volve_10well_curtains,
)
from metrics import evaluate_volve_field, paired_stats_summary, zero_and_max_lag_corr
from models import precompute_hqs_context
from physics_ops import build_time_weight, estimate_noise_sigma, estimate_structure_tensor_dip
from trainers import (
    estimate_unsupervised_mu_and_rho,
    get_device,
    train_combo_model,
    train_multiwell_ss_model,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "suite_b_volve10.json"
PLOT_NPZ = RESULTS_DIR / "suite_b_plot_data.npz"

US_METHODS = (
    "Uncomp",
    "IQ30_1.0_Arch_fref100",
    "ACS",
    "ACI_1D_Tw_Unsup",
    "ACI_2D_Dip_Tw_Unsup",
    "T1_OrigLSTM",
    "T4_X0_1D",
    "T4_X3_0lat",
    "T4_X1_lat",
    "T4_X3_lat",
)
SS_METHODS = (
    "T1_OrigLSTM_SS",
    "T4_X0_1D_SS",
    "T4_X3_0lat_SS",
    "T4_X1_lat_SS",
    "T4_X3_lat_SS",
)


def _save_atomic(path: Path, data: Dict[str, object]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _aggregate_stats(per_well: Dict[str, Dict[str, Dict[str, float]]], methods: List[str]) -> Dict[str, object]:
    summary: Dict[str, object] = {}
    uncomp_maxr = [per_well[w]["Uncomp"]["well_max_r"] for w in VOLVE_10_WELLS]
    uncomp_l0 = [per_well[w]["Uncomp"]["well_L0"] for w in VOLVE_10_WELLS]
    aci2d_maxr = [per_well[w]["ACI_2D_Dip_Tw_Unsup"]["well_max_r"] for w in VOLVE_10_WELLS]
    aci2d_l0 = [per_well[w]["ACI_2D_Dip_Tw_Unsup"]["well_L0"] for w in VOLVE_10_WELLS]

    def _cluster_vals(method: str, key: str) -> List[float]:
        return [
            float(np.mean([per_well[w][method][key] for w in members]))
            for _, members in sorted(VOLVE_SPATIAL_GROUPS.items())
        ]

    uncomp_cl_maxr = _cluster_vals("Uncomp", "well_max_r")
    aci2d_cl_maxr = _cluster_vals("ACI_2D_Dip_Tw_Unsup", "well_max_r")

    for m in methods:
        if any(m not in per_well[w] for w in VOLVE_10_WELLS):
            continue
        maxrs = [per_well[w][m]["well_max_r"] for w in VOLVE_10_WELLS]
        l0s = [per_well[w][m]["well_L0"] for w in VOLVE_10_WELLS]
        lags = [per_well[w][m]["well_lag_ms"] for w in VOLVE_10_WELLS]
        oobs = [per_well[w][m].get("oob_growth_vs_obs", 1.0) for w in VOLVE_10_WELLS]
        cents = [per_well[w][m].get("deep_spec_centroid_hz", float("nan")) for w in VOLVE_10_WELLS]
        slopes = [per_well[w][m].get("deep_spec_slope_db_hz", float("nan")) for w in VOLVE_10_WELLS]
        cohs = [per_well[w][m].get("lat_coh_deep", float("nan")) for w in VOLVE_10_WELLS]

        cl_maxr = _cluster_vals(m, "well_max_r")
        summary[m] = {
            "mean_max_r": float(np.mean(maxrs)),
            "median_max_r": float(np.median(maxrs)),
            "mean_L0": float(np.mean(l0s)),
            "median_L0": float(np.median(l0s)),
            "mean_abs_lag_ms": float(np.mean(np.abs(lags))),
            "mean_oob_growth": float(np.mean(oobs)),
            "max_oob_growth": float(np.max(oobs)),
            "mean_deep_centroid_hz": float(np.nanmean(cents)),
            "mean_deep_slope_db_hz": float(np.nanmean(slopes)),
            "mean_lat_coh_deep": float(np.nanmean(cohs)),
            "n10_maxr_vs_uncomp": paired_stats_summary(maxrs, uncomp_maxr),
            "n10_L0_vs_uncomp": paired_stats_summary(l0s, uncomp_l0),
            "n10_maxr_vs_aci2d": paired_stats_summary(maxrs, aci2d_maxr),
            "n10_L0_vs_aci2d": paired_stats_summary(l0s, aci2d_l0),
            "n8_cluster_maxr_vs_uncomp": paired_stats_summary(cl_maxr, uncomp_cl_maxr),
            "n8_cluster_maxr_vs_aci2d": paired_stats_summary(cl_maxr, aci2d_cl_maxr),
        }
    return summary


def main() -> None:
    t0_all = time.perf_counter()
    dev = get_device()
    print(f"[Suite B] Loading all 10 real Volve well curtains on {dev}...", flush=True)
    curtains = load_volve_10well_curtains(wells=VOLVE_10_WELLS, f_max_cap_hz=58.0)

    # Precompute strictly unsupervised T_weight, slope, coherency per curtain
    for nm in VOLVE_10_WELLS:
        c = curtains[nm]
        assert float(c["f_max_hz"]) <= 58.0 + 1e-9, f"{nm} violated f_max<=58 Hz cap!"
        assert float(c["curtain_vs_tie_corr"]) >= 0.98, f"{nm} curtain mismatch!"
        c["T_weight"] = build_time_weight(
            nt=int(c["nt"]), dt=float(c["dt"]), q_eff=float(c["q_harm_mean"]), f_dom=float(c["f_ref_dom"]), max_gain=4.0
        )
        sl, coh = estimate_structure_tensor_dip(np.asarray(c["D_obs"], dtype=np.float64), sigma_grad=(2.0, 1.5), sigma_smooth=(6.0, 3.0))
        c["slope"] = sl
        c["coherency"] = coh

    state: Dict[str, object] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists()
        else {
            "meta": {
                "wells": list(VOLVE_10_WELLS),
                "fold_a": list(VOLVE_FOLD_A),
                "fold_b": list(VOLVE_FOLD_B),
                "f_max_cap_hz": 58.0,
                "t_offset_s": 1.2,
                "f_ref_policy": "unsupervised shallow 1.2-2.0 s centroid f_dom per curtain",
            },
            "curtain_diagnostics": {},
            "us_per_well": {},
            "ss_per_well": {},
        }
    )

    plot_store: Dict[str, np.ndarray] = {}
    plot_wells = ("F-11_A", "F-14", "F-4")

    # =========================================================================
    # B1: Pure Unsupervised (US) across ALL 10 real Volve wells
    # =========================================================================
    for idx_w, nm in enumerate(VOLVE_10_WELLS):
        c = curtains[nm]
        state["curtain_diagnostics"][nm] = {  # type: ignore[index]
            "nx": int(c["nx"]),
            "nt": int(c["nt"]),
            "span": c["span"],
            "n_ref_samples": int(np.sum(c["ref_mask"])),
            "f_ref_dom_hz": round(float(c["f_ref_dom"]), 2),
            "f_max_hz": round(float(c["f_max_hz"]), 2),
            "f_coh_raw_hz": round(float(c["band_deep"]["f_max_hz"]), 2),
            "curtain_vs_tie_corr": round(float(c["curtain_vs_tie_corr"]), 4),
        }
        if nm in state["us_per_well"] and all(m in state["us_per_well"][nm] for m in US_METHODS):  # type: ignore[index]
            print(f"[Suite B1] {idx_w+1}/10 {nm}: already cached, skipping.", flush=True)
            continue

        D_obs = np.asarray(c["D_obs"], dtype=np.float64)
        L_Q = np.asarray(c["L_Q"], dtype=np.float64)
        Tw = np.asarray(c["T_weight"], dtype=np.float64)
        dt = float(c["dt"])
        tw = np.asarray(c["tw"], dtype=np.float64)
        widx = np.asarray(c["well_trace_idx"], dtype=np.int64)
        ref = np.asarray(c["ref"], dtype=np.float64)
        rmask = np.asarray(c["ref_mask"], dtype=bool)
        slope = np.asarray(c["slope"], dtype=np.float32)
        coh = np.asarray(c["coherency"], dtype=np.float32)
        f_max_hz = float(c["f_max_hz"])

        well_res: Dict[str, Dict[str, float]] = {}

        # 1. Uncomp
        well_res["Uncomp"] = evaluate_volve_field(D_obs, D_obs, dt, tw, widx, ref, rmask)
        # 2. Archived IQ30_1.0 (f_ref=100 Hz) historical tie reference
        iq_arch = np.asarray(c["tie_iq30_1p0_archived"], dtype=np.float64)
        c_arch = zero_and_max_lag_corr(iq_arch, ref, dt=dt, max_lag_ms=20.0, mask=rmask)
        well_res["IQ30_1.0_Arch_fref100"] = {
            "well_L0": c_arch["L0"],
            "well_max_r": c_arch["max_r"],
            "well_lag_ms": c_arch["lag_ms"],
            "oob_growth_vs_obs": 1.0,
        }
        # 3. ACS (Wang 2006)
        pred_acs = acs_inverse_q(
            D_obs, dt=dt, q_profile=np.asarray(c["q_profile"], dtype=np.float64),
            sigma2=0.02, f_ref=float(c["f_ref_dom"]), t_offset=1.2
        )
        well_res["ACS"] = evaluate_volve_field(pred_acs, D_obs, dt, tw, widx, ref, rmask)
        # 4. ACI_1D_Tw_Unsup
        pred_aci1, mu_1d = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
        well_res["ACI_1D_Tw_Unsup"] = evaluate_volve_field(pred_aci1, D_obs, dt, tw, widx, ref, rmask)
        well_res["ACI_1D_Tw_Unsup"]["mu_unsup"] = float(mu_1d)
        # 5. ACI_2D_Dip_Tw_Unsup
        pred_aci2, cfg_aci2 = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh)
        well_res["ACI_2D_Dip_Tw_Unsup"] = evaluate_volve_field(pred_aci2, D_obs, dt, tw, widx, ref, rmask)
        well_res["ACI_2D_Dip_Tw_Unsup"]["mu_t"] = float(cfg_aci2["mu_t"])
        well_res["ACI_2D_Dip_Tw_Unsup"]["mu_dip"] = float(cfg_aci2["mu_dip"])

        # Precompute HQS eigensolve once per curtain
        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        sigma_est = estimate_noise_sigma(Y_norm)
        lam_lat_val = 0.20 * max(sigma_est, 0.10)
        mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        neural_specs = [
            ("T1_OrigLSTM", "T1_OrigLSTM", "X0_None_1D", 0.0),
            ("T4_X0_1D", "T4_UnrolledProx", "X0_None_1D", 0.0),
            ("T4_X3_0lat", "T4_UnrolledProx", "X3_LocalAttn", 0.0),
            ("T4_X1_lat", "T4_UnrolledProx", "X1_CNN_NoLN", lam_lat_val),
            ("T4_X3_lat", "T4_UnrolledProx", "X3_LocalAttn", lam_lat_val),
        ]
        preds_for_plot = {"obs": D_obs, "aci2d": pred_aci2}
        for mname, tk, xk, llat in neural_specs:
            tr = train_combo_model(
                t_key=tk,
                x_key=xk,
                D_obs=D_obs,
                L_Q=L_Q,
                T_weight=Tw,
                dt=dt,
                f_max_hz=f_max_hz,
                slope=slope,
                coherency=coh,
                mode="US",
                hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                rho_init_cached=rho0 if tk == "T4_UnrolledProx" else None,
                mu_unsup_cached=mu_u if tk == "T4_UnrolledProx" else None,
                epochs=160,
                lam_lat=llat,
                mu_oob=4.0,
                seed=20261225 + idx_w,
                device=dev,
            )
            ev = evaluate_volve_field(np.asarray(tr["pred"]), D_obs, dt, tw, widx, ref, rmask)
            ev["train_s"] = float(tr["train_s"])
            ev["best_epoch"] = int(tr["best_epoch"])
            ev["n_params"] = int(tr["n_params"])
            well_res[mname] = ev
            if mname in ("T4_X3_0lat", "T4_X1_lat"):
                preds_for_plot[mname] = np.asarray(tr["pred"])

        del hqs_ctx
        state["us_per_well"][nm] = well_res  # type: ignore[index]
        _save_atomic(OUT_JSON, state)
        print(
            f"[Suite B1] {idx_w+1}/10 {nm:7s} (f_dom={c['f_ref_dom']:.1f}, f_max={f_max_hz:.1f}Hz) | "
            f"Uncomp={well_res['Uncomp']['well_max_r']:.3f}(L0={well_res['Uncomp']['well_L0']:+.3f}) | "
            f"ACI2D={well_res['ACI_2D_Dip_Tw_Unsup']['well_max_r']:.3f}(oob={well_res['ACI_2D_Dip_Tw_Unsup']['oob_growth_vs_obs']:.2f}x) | "
            f"T4_X3_0lat={well_res['T4_X3_0lat']['well_max_r']:.3f}(L0={well_res['T4_X3_0lat']['well_L0']:+.3f},oob={well_res['T4_X3_0lat']['oob_growth_vs_obs']:.2f}x) | "
            f"T4_X1_lat={well_res['T4_X1_lat']['well_max_r']:.3f}(oob={well_res['T4_X1_lat']['oob_growth_vs_obs']:.2f}x)",
            flush=True,
        )

        if nm in plot_wells:
            for pk, arr in preds_for_plot.items():
                plot_store[f"{nm}__{pk}"] = arr.astype(np.float32)
            plot_store[f"{nm}__tw"] = tw.astype(np.float32)
            plot_store[f"{nm}__widx"] = widx.astype(np.int32)
            plot_store[f"{nm}__ref"] = ref.astype(np.float32)
            plot_store[f"{nm}__rmask"] = rmask.astype(np.bool_)

    # =========================================================================
    # B2: Group-Stratified 2-Fold Cross-Well SS -> 0-Step Blind Zero-Shot Eval
    # =========================================================================
    ss_specs = [
        ("T1_OrigLSTM_SS", "T1_OrigLSTM", "X0_None_1D", 0.0),
        ("T4_X0_1D_SS", "T4_UnrolledProx", "X0_None_1D", 0.0),
        ("T4_X3_0lat_SS", "T4_UnrolledProx", "X3_LocalAttn", 0.0),
        ("T4_X1_lat_SS", "T4_UnrolledProx", "X1_CNN_NoLN", 0.20),
        ("T4_X3_lat_SS", "T4_UnrolledProx", "X3_LocalAttn", 0.20),
    ]
    for nm in VOLVE_10_WELLS:
        state["ss_per_well"].setdefault(nm, {})  # type: ignore[index]

    folds = [
        ("FoldA_to_B", [curtains[w] for w in VOLVE_FOLD_A], [curtains[w] for w in VOLVE_FOLD_B]),
        ("FoldB_to_A", [curtains[w] for w in VOLVE_FOLD_B], [curtains[w] for w in VOLVE_FOLD_A]),
    ]
    for mname, tk, xk, lscale in ss_specs:
        already = all(mname in state["ss_per_well"][w] for w in VOLVE_10_WELLS)  # type: ignore[index]
        if already:
            print(f"[Suite B2] {mname}: already cached, skipping.", flush=True)
            continue
        for fold_i, (fname, tr_list, te_list) in enumerate(folds):
            out_ss = train_multiwell_ss_model(
                t_key=tk,
                x_key=xk,
                train_curtains=tr_list,
                test_curtains=te_list,
                epochs=150,
                lam_lat_scale=lscale,
                mu_oob=4.0,
                alpha_su=2.0,
                seed=20261225 + 100 * fold_i,
                device=dev,
            )
            for c in te_list:
                w = str(c["name"])
                pred_te = out_ss["preds_test"][w]  # type: ignore[index]
                ev = evaluate_volve_field(
                    pred_te,
                    np.asarray(c["D_obs"], dtype=np.float64),
                    float(c["dt"]),
                    np.asarray(c["tw"], dtype=np.float64),
                    np.asarray(c["well_trace_idx"], dtype=np.int64),
                    np.asarray(c["ref"], dtype=np.float64),
                    np.asarray(c["ref_mask"], dtype=bool),
                )
                ev["fold"] = fname
                ev["train_s_fold"] = float(out_ss["train_s"])
                ev["best_epoch"] = int(out_ss["best_epoch"])
                state["ss_per_well"][w][mname] = ev  # type: ignore[index]
        _save_atomic(OUT_JSON, state)
        mean_r = float(np.mean([state["ss_per_well"][w][mname]["well_max_r"] for w in VOLVE_10_WELLS]))  # type: ignore[index]
        mean_l0 = float(np.mean([state["ss_per_well"][w][mname]["well_L0"] for w in VOLVE_10_WELLS]))  # type: ignore[index]
        mean_oob = float(np.mean([state["ss_per_well"][w][mname]["oob_growth_vs_obs"] for w in VOLVE_10_WELLS]))  # type: ignore[index]
        print(f"[Suite B2] {mname:16s} | 10-well blind mean max_r={mean_r:.4f} L0={mean_l0:+.4f} oob={mean_oob:.2f}x", flush=True)

    # Combine US + SS into unified view for paired statistics
    combined: Dict[str, Dict[str, Dict[str, float]]] = {}
    for w in VOLVE_10_WELLS:
        combined[w] = {}
        combined[w].update(state["us_per_well"][w])  # type: ignore[index]
        combined[w].update(state["ss_per_well"][w])  # type: ignore[index]

    state["summary"] = _aggregate_stats(combined, list(US_METHODS) + list(SS_METHODS))
    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    _save_atomic(OUT_JSON, state)
    if plot_store:
        np.savez_compressed(PLOT_NPZ, **plot_store)
    print(f"[Suite B] COMPLETE in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
