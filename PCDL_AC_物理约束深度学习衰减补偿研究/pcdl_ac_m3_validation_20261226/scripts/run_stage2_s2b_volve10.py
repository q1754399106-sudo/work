"""Stage 2 Suite S2-B: Real Volve 10-Well Deviated Field Benchmark (US + Spatial-Cluster 2-Fold SS).

Post-Hoc Extended Large-Scale Validation of M3* = T4_X0_C10_afterHQS.
Zero omission: ALL 10 real wells (F-1, F-1_A, F-4, F-5, F-11_A, F-11_T2, F-12, F-14, F-15, F-15_A)
with f_max <= 58.0 Hz, VSP surface-to-target Q (t_offset=1.2 s), per-curtain unsupervised f_ref=f_dom,
10-well paired stats (t/Wilcoxon/bootstrap CI) AND 8-spatial-cluster exact 256 sign-flip permutation p-value.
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
    VOLVE_2FOLD_SPLITS,
    VOLVE_SPATIAL_GROUPS,
    load_config,
    load_volve_10well_curtains,
)
from metrics import (
    evaluate_volve_field,
    exact_cluster_sign_flip_pvalue,
    paired_stats_summary,
    zero_and_max_lag_corr,
)
from models import precompute_hqs_context
from physics_ops import build_time_weight, estimate_structure_tensor_dip
from stage2_common import (
    ALL_5_NEURAL_ARMS,
    S2_ARM_SPECS,
    assert_frozen_hashes,
    get_arm_t_key,
    save_json_atomic,
)
from trainers import (
    estimate_unsupervised_mu_and_rho,
    get_device,
    train_combo_model,
    train_multiwell_ss_model,
)

OUT_JSON = ROOT / "results" / "s2b_volve10.json"
PLOT_NPZ = ROOT / "results" / "s2b_volve10_plot.npz"

US_METHODS = (
    "Uncomp",
    "IQ30_1.0_Arch_fref100",
    "ACS",
    "ACI_1D_Tw_Unsup",
    "ACI_2D_Dip_Tw_Unsup",
    "T1_OrigLSTM",
    "M0",
    "M3_star",
    "M3_post",
    "X1_lat",
)
SS_METHODS = (
    "T1_OrigLSTM_SS",
    "M0_SS",
    "M3_star_SS",
    "M3_post_SS",
    "X1_lat_SS",
)


def _aggregate_stats(per_well: Dict[str, Dict[str, Dict[str, object]]], methods: List[str]) -> Dict[str, object]:
    summary: Dict[str, object] = {}

    def _vals(method: str, key: str) -> List[float]:
        return [float(per_well[w][method][key]) for w in VOLVE_10_WELLS]

    def _cluster_vals(method: str, key: str) -> List[float]:
        return [
            float(np.mean([float(per_well[w][method][key]) for w in members]))
            for _, members in sorted(VOLVE_SPATIAL_GROUPS.items())
        ]

    refs_10 = {
        "uncomp": (_vals("Uncomp", "well_max_r"), _vals("Uncomp", "well_L0")),
        "aci2d": (_vals("ACI_2D_Dip_Tw_Unsup", "well_max_r"), _vals("ACI_2D_Dip_Tw_Unsup", "well_L0")),
        "m0": (_vals("M0", "well_max_r"), _vals("M0", "well_L0")),
        "post": (_vals("M3_post", "well_max_r"), _vals("M3_post", "well_L0")),
        "x1": (_vals("X1_lat", "well_max_r"), _vals("X1_lat", "well_L0")),
    }
    refs_cl = {
        "uncomp": (_cluster_vals("Uncomp", "well_max_r"), _cluster_vals("Uncomp", "well_L0")),
        "aci2d": (_cluster_vals("ACI_2D_Dip_Tw_Unsup", "well_max_r"), _cluster_vals("ACI_2D_Dip_Tw_Unsup", "well_L0")),
        "m0": (_cluster_vals("M0", "well_max_r"), _cluster_vals("M0", "well_L0")),
        "post": (_cluster_vals("M3_post", "well_max_r"), _cluster_vals("M3_post", "well_L0")),
    }

    for m in methods:
        if any(m not in per_well[w] for w in VOLVE_10_WELLS):
            continue
        maxrs = _vals(m, "well_max_r")
        l0s = _vals(m, "well_L0")
        lags = _vals(m, "well_lag_ms")
        oobs = [float(per_well[w][m].get("oob_growth_vs_obs", 1.0)) for w in VOLVE_10_WELLS]
        cents = [float(per_well[w][m].get("deep_spec_centroid_hz", float("nan"))) for w in VOLVE_10_WELLS]
        slopes = [float(per_well[w][m].get("deep_spec_slope_db_hz", float("nan"))) for w in VOLVE_10_WELLS]
        cohs = [float(per_well[w][m].get("lat_coh_deep", float("nan"))) for w in VOLVE_10_WELLS]
        ep50_rs = [
            float(per_well[w][m]["ep50_well_max_r"])
            for w in VOLVE_10_WELLS
            if per_well[w][m].get("ep50_well_max_r") is not None
        ]
        ep85_rs = [
            float(per_well[w][m]["ep85_well_max_r"])
            for w in VOLVE_10_WELLS
            if per_well[w][m].get("ep85_well_max_r") is not None
        ]
        upds = [
            float(per_well[w][m]["updR_pct"])
            for w in VOLVE_10_WELLS
            if per_well[w][m].get("updR_pct") is not None
        ]
        tfs = [
            float(per_well[w][m]["tfDiff"])
            for w in VOLVE_10_WELLS
            if per_well[w][m].get("tfDiff") is not None
        ]

        cl_maxr = _cluster_vals(m, "well_max_r")
        cl_l0 = _cluster_vals(m, "well_L0")

        entry: Dict[str, object] = {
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
            "ep50_mean_max_r": float(np.mean(ep50_rs)) if len(ep50_rs) == 10 else None,
            "ep85_mean_max_r": float(np.mean(ep85_rs)) if len(ep85_rs) == 10 else None,
            "mean_updR_pct": float(np.mean(upds)) if len(upds) == 10 else None,
            "max_tfDiff": float(np.max(tfs)) if len(tfs) == 10 else None,
        }
        for rname, (r_maxr, r_l0) in refs_10.items():
            entry[f"n10_maxr_vs_{rname}"] = paired_stats_summary(maxrs, r_maxr)
            entry[f"n10_L0_vs_{rname}"] = paired_stats_summary(l0s, r_l0)
        for rname, (rc_maxr, rc_l0) in refs_cl.items():
            entry[f"n8_exact_maxr_vs_{rname}"] = exact_cluster_sign_flip_pvalue(
                np.asarray(cl_maxr) - np.asarray(rc_maxr)
            )
            entry[f"n8_exact_L0_vs_{rname}"] = exact_cluster_sign_flip_pvalue(
                np.asarray(cl_l0) - np.asarray(rc_l0)
            )
        summary[m] = entry
    return summary


def main() -> None:
    assert_frozen_hashes()
    t0_all = time.perf_counter()
    cfg = load_config()
    dev = get_device()
    vb = cfg["volve_band"]  # type: ignore[index]
    tr_cfg = cfg["training"]  # type: ignore[index]
    f_cap = float(vb["fmax_cap_hz"])
    sig_g = tuple(float(v) for v in vb["sigma_grad"])
    sig_s = tuple(float(v) for v in vb["sigma_smooth"])

    print(f"[S2-B Volve10] Device={dev} | Loading 10 real Volve curtains (f_max<={f_cap} Hz)...", flush=True)
    curtains = load_volve_10well_curtains(wells=VOLVE_10_WELLS, f_max_cap_hz=f_cap, config=cfg)

    for nm in VOLVE_10_WELLS:
        c = curtains[nm]
        assert float(c["f_max_hz"]) <= f_cap + 1e-9, f"{nm} exceeded f_max_cap_hz={f_cap}"
        assert float(c["curtain_vs_tie_corr"]) >= 0.98, f"{nm} curtain tie corr too low"
        c["T_weight"] = build_time_weight(
            nt=int(c["nt"]), dt=float(c["dt"]), q_eff=float(c["q_harm_mean"]), f_dom=float(c["f_ref_dom"]), max_gain=4.0
        )
        sl, coh = estimate_structure_tensor_dip(
            np.asarray(c["D_obs"], dtype=np.float64), sigma_grad=sig_g, sigma_smooth=sig_s
        )
        c["slope"] = sl
        c["coherency"] = coh

    state: Dict[str, object] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists()
        else {
            "meta": {
                "suite": "S2-B_Volve10_PostHocExtended",
                "wells": list(VOLVE_10_WELLS),
                "spatial_groups": {k: list(v) for k, v in VOLVE_SPATIAL_GROUPS.items()},
                "two_fold_splits": {k: [list(v[0]), list(v[1])] for k, v in VOLVE_2FOLD_SPLITS.items()},
                "f_max_cap_hz": f_cap,
                "t_offset_s": 1.2,
                "us_epochs": int(tr_cfg["volve_epochs"]),
                "ss_epochs": 150,
            },
            "curtain_diagnostics": {},
            "us_per_well": {},
            "ss_per_well": {},
        }
    )

    plot_store: Dict[str, np.ndarray] = dict(np.load(PLOT_NPZ)) if PLOT_NPZ.exists() else {}
    plot_wells = ("F-11_A", "F-14", "F-4")

    # =========================================================================
    # B1: Pure Unsupervised (US) on ALL 10 Volve real wells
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
            print(f"[S2-B1] {idx_w+1:2d}/10 {nm:7s}: cached, skipping.", flush=True)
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

        well_res: Dict[str, Dict[str, object]] = {}

        # Classical & archived references
        well_res["Uncomp"] = evaluate_volve_field(D_obs, D_obs, dt, tw, widx, ref, rmask)
        iq_arch = np.asarray(c["tie_iq30_1p0_archived"], dtype=np.float64)
        c_arch = zero_and_max_lag_corr(iq_arch, ref, dt=dt, max_lag_ms=20.0, mask=rmask)
        well_res["IQ30_1.0_Arch_fref100"] = {
            "well_L0": c_arch["L0"],
            "well_max_r": c_arch["max_r"],
            "well_lag_ms": c_arch["lag_ms"],
            "oob_growth_vs_obs": 1.0,
        }
        pred_acs = acs_inverse_q(
            D_obs, dt=dt, q_profile=np.asarray(c["q_profile"], dtype=np.float64),
            sigma2=0.02, f_ref=float(c["f_ref_dom"]), t_offset=1.2,
        )
        well_res["ACS"] = evaluate_volve_field(pred_acs, D_obs, dt, tw, widx, ref, rmask)
        pred_aci1, mu_1d = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
        well_res["ACI_1D_Tw_Unsup"] = evaluate_volve_field(pred_aci1, D_obs, dt, tw, widx, ref, rmask)
        well_res["ACI_1D_Tw_Unsup"]["mu_unsup"] = float(mu_1d)
        pred_aci2, cfg_aci2 = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh)
        well_res["ACI_2D_Dip_Tw_Unsup"] = evaluate_volve_field(pred_aci2, D_obs, dt, tw, widx, ref, rmask)
        well_res["ACI_2D_Dip_Tw_Unsup"]["mu_t"] = float(cfg_aci2["mu_t"])
        well_res["ACI_2D_Dip_Tw_Unsup"]["mu_dip"] = float(cfg_aci2["mu_dip"])

        obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
        Y_norm = D_obs / obs_scale
        mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, None)
        hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

        preds_for_plot = {"obs": D_obs, "aci2d": pred_aci2}
        for arm in ALL_5_NEURAL_ARMS:
            spec = S2_ARM_SPECS[arm]
            t_key = get_arm_t_key(arm, cfg)
            tr = train_combo_model(
                t_key=t_key,
                x_key=str(spec["x_key"]),
                D_obs=D_obs,
                L_Q=L_Q,
                T_weight=Tw,
                dt=dt,
                f_max_hz=f_max_hz,
                slope=slope,
                coherency=coh,
                mode="US",
                hqs_ctx_cached=hqs_ctx if t_key == "T4_UnrolledProx" else None,
                rho_init_cached=rho0 if t_key == "T4_UnrolledProx" else None,
                mu_unsup_cached=mu_u if t_key == "T4_UnrolledProx" else None,
                n_stages=int(tr_cfg["n_stages"]),
                epochs=int(tr_cfg["volve_epochs"]),
                lr=float(tr_cfg["lr"]),
                lam_l1=float(tr_cfg["lam_l1"]),
                mu_l2=float(tr_cfg["mu_l2"]),
                alpha_lat=float(spec["alpha_lat"]),
                lam_lat_mode=str(spec["lam_lat_mode"]),
                sigma_floor=float(tr_cfg["sigma_floor"]),
                mu_oob=float(tr_cfg["mu_oob"]),
                post_barrier_patience=int(tr_cfg["post_barrier_patience"]),
                c_mode=str(spec["c_mode"]),
                stage_eta_max=float(spec["stage_eta_max"]),
                stage_rms_ratio_cap=float(spec["stage_rms_ratio_cap"]),
                stage_placement=str(spec["stage_placement"]),
                c_flat_slope=bool(spec["c_flat_slope"]),
                save_fixed_epochs=tuple(int(e) for e in tr_cfg["save_fixed_epochs"]),
                fast_cuda=bool(tr_cfg["fast_cuda"]),
                seed=20261226 + idx_w,
                device=dev,
            )
            ev: Dict[str, object] = evaluate_volve_field(np.asarray(tr["pred"]), D_obs, dt, tw, widx, ref, rmask)
            ev50 = evaluate_volve_field(np.asarray(tr["fixed_preds"][50]), D_obs, dt, tw, widx, ref, rmask)
            ev85 = evaluate_volve_field(np.asarray(tr["fixed_preds"][85]), D_obs, dt, tw, widx, ref, rmask)
            ur = tr.get("infer_stage_update_ratio", [])
            ev["ep50_well_max_r"] = float(ev50["well_max_r"])
            ev["ep50_well_L0"] = float(ev50["well_L0"])
            ev["ep85_well_max_r"] = float(ev85["well_max_r"])
            ev["ep85_well_L0"] = float(ev85["well_L0"])
            ev["train_s"] = float(tr["train_s"])
            ev["best_epoch"] = int(tr["best_epoch"])
            ev["epochs_run"] = int(tr["epochs_run"])
            ev["n_params"] = int(tr["n_params"])
            ev["updR_pct"] = 100.0 * float(np.mean(ur)) if ur else 0.0
            ev["tfDiff"] = float(tr.get("tiled_vs_full_rel_diff", 0.0))
            ev["rhos_final"] = tr["rhos_final"]
            well_res[arm] = ev
            if arm in ("M0", "M3_star", "M3_post", "X1_lat"):
                preds_for_plot[arm] = np.asarray(tr["pred"])

        del hqs_ctx
        state["us_per_well"][nm] = well_res  # type: ignore[index]
        save_json_atomic(OUT_JSON, state)
        print(
            f"[S2-B1] {idx_w+1:2d}/10 {nm:7s} (fmax={f_max_hz:.1f}Hz) | "
            f"Uncomp={well_res['Uncomp']['well_max_r']:.3f}(L0={well_res['Uncomp']['well_L0']:+.3f}) | "
            f"ACI2D={well_res['ACI_2D_Dip_Tw_Unsup']['well_max_r']:.3f} | "
            f"M0={well_res['M0']['well_max_r']:.3f} | "
            f"M3*={well_res['M3_star']['well_max_r']:.3f}(L0={well_res['M3_star']['well_L0']:+.3f},oob={well_res['M3_star']['oob_growth_vs_obs']:.2f}x,upd={well_res['M3_star']['updR_pct']:.1f}%) | "
            f"POST={well_res['M3_post']['well_max_r']:.3f} | X1={well_res['X1_lat']['well_max_r']:.3f}",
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
    # B2: Group-Stratified 2-Fold Spatial-Cluster Cross-Well SS (0-Step Blind)
    # =========================================================================
    for nm in VOLVE_10_WELLS:
        state["ss_per_well"].setdefault(nm, {})  # type: ignore[index]

    fold_items = [
        (fname, [curtains[w] for w in tr_ws], [curtains[w] for w in te_ws])
        for fname, (tr_ws, te_ws) in VOLVE_2FOLD_SPLITS.items()
    ]

    for arm in ALL_5_NEURAL_ARMS:
        ss_name = f"{arm}_SS"
        if all(ss_name in state["ss_per_well"][w] for w in VOLVE_10_WELLS):  # type: ignore[index]
            print(f"[S2-B2] {ss_name:16s}: cached, skipping.", flush=True)
            continue
        spec = S2_ARM_SPECS[arm]
        t_key = get_arm_t_key(arm, cfg)
        for fold_i, (fname, tr_list, te_list) in enumerate(fold_items):
            out_ss = train_multiwell_ss_model(
                t_key=t_key,
                x_key=str(spec["x_key"]),
                train_curtains=tr_list,
                test_curtains=te_list,
                epochs=150,
                lr=float(tr_cfg["lr"]),
                lam_l1=float(tr_cfg["lam_l1"]),
                mu_l2=float(tr_cfg["mu_l2"]),
                alpha_lat=float(spec["alpha_lat"]),
                lam_lat_mode=str(spec["lam_lat_mode"]),
                sigma_floor=float(tr_cfg["sigma_floor"]),
                mu_oob=float(tr_cfg["mu_oob"]),
                alpha_su=2.0,
                c_mode=str(spec["c_mode"]),
                stage_eta_max=float(spec["stage_eta_max"]),
                stage_rms_ratio_cap=float(spec["stage_rms_ratio_cap"]),
                stage_placement=str(spec["stage_placement"]),
                seed=20261226 + 100 * fold_i,
                fast_cuda=bool(tr_cfg["fast_cuda"]),
                device=dev,
            )
            for c in te_list:
                w = str(c["name"])
                pred_te = out_ss["preds_test"][w]  # type: ignore[index]
                ev: Dict[str, object] = evaluate_volve_field(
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
                ev["n_params"] = int(out_ss["n_params"])
                state["ss_per_well"][w][ss_name] = ev  # type: ignore[index]
        save_json_atomic(OUT_JSON, state)
        mean_r = float(np.mean([state["ss_per_well"][w][ss_name]["well_max_r"] for w in VOLVE_10_WELLS]))  # type: ignore[index]
        mean_l0 = float(np.mean([state["ss_per_well"][w][ss_name]["well_L0"] for w in VOLVE_10_WELLS]))  # type: ignore[index]
        mean_oob = float(np.mean([state["ss_per_well"][w][ss_name]["oob_growth_vs_obs"] for w in VOLVE_10_WELLS]))  # type: ignore[index]
        print(f"[S2-B2] {ss_name:16s} | 10-well blind mean max_r={mean_r:.4f} L0={mean_l0:+.4f} oob={mean_oob:.2f}x", flush=True)

    # Combine US + SS for unified zero-omission paired statistics (N=10 wells & N=8 exact cluster sign-flip)
    combined: Dict[str, Dict[str, Dict[str, object]]] = {}
    for w in VOLVE_10_WELLS:
        combined[w] = {}
        combined[w].update(state["us_per_well"][w])  # type: ignore[index]
        combined[w].update(state["ss_per_well"][w])  # type: ignore[index]

    state["summary"] = _aggregate_stats(combined, list(US_METHODS) + list(SS_METHODS))
    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    save_json_atomic(OUT_JSON, state)
    if plot_store:
        np.savez_compressed(PLOT_NPZ, **plot_store)
    print(f"[S2-B Volve10] COMPLETE in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
