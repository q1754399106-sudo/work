"""Stage 2 Suite S2-D: Cross-Geology Zero-Shot Generalization (D1) & GPU Scaling (D2).

Post-Hoc Extended Large-Scale Validation of M3* = T4_X0_C10_afterHQS.
- D1: Train fresh from scratch on m_left (x=0..679) with test seeds (51001, 51002, 51003) at
      Q=50, SNR in {15, 5} dB -> freeze weights -> 0-gradient-step ZERO-SHOT inference on
      disjoint m680 (x=680..1359, seed+10000), compared against DirectR trained directly on that
      exact m680 realization and deterministic classical baselines (Uncomp, ACS, ACI1D, ACI2D_Unsup, Oracle).
      (Explicit disclosure: m_left was used for Stage 0 hyperparam selection; m680 is 100% unseen.)
- D2: Exact RTX 3070 Ti inference latency (ms) and peak GPU VRAM (MB) across nx in {128, 256, 512, 1024, 1360}.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_oracle,
    aci_2d_dip_tw_unsupervised,
    acs_inverse_q,
)
from datasets import TEST_SEEDS, load_config, make_marmousi2_split_benchmark
from models import precompute_hqs_context
from physics_ops import build_time_weight, estimate_coherence_band, estimate_structure_tensor_dip
from stage2_common import (
    ALL_5_NEURAL_ARMS,
    CORE_4_ARMS,
    S2_ARM_SPECS,
    assert_frozen_hashes,
    eval_synthetic_full,
    get_arm_t_key,
    save_json_atomic,
)
from trainers import (
    benchmark_scaling,
    estimate_unsupervised_mu_and_rho,
    get_device,
    infer_zero_shot,
    train_combo_model,
)

OUT_JSON = ROOT / "results" / "s2d_zeroshot_scaling.json"
PLOT_NPZ = ROOT / "results" / "s2d_zeroshot_plot.npz"

D1_SEEDS = TEST_SEEDS[:3]  # (51001, 51002, 51003)
D1_SNRS = (15.0, 5.0)
Q_CONST = 50.0


def _mean_std_across_seeds(runs: List[Dict[str, object]]) -> Dict[str, float]:
    keys = [k for k in runs[0].keys() if isinstance(runs[0][k], (int, float))]
    out: Dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def main() -> None:
    assert_frozen_hashes()
    t0_all = time.perf_counter()
    cfg = load_config()
    dev = get_device()
    tr_cfg = cfg["training"]  # type: ignore[index]
    sb = cfg["synthetic_band"]  # type: ignore[index]

    state: Dict[str, object] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists()
        else {
            "meta": {
                "suite": "S2-D_ZeroShot_Scaling_PostHocExtended",
                "d1_seeds": list(D1_SEEDS),
                "d1_snrs_db": list(D1_SNRS),
                "Q": Q_CONST,
                "disclosure": "m_left (x=0..679) was used in Stage 0 hyperparam exploration; m680 (x=680..1359) is 100% unseen.",
            },
            "d1_zero_shot": {},
            "d2_scaling": {},
        }
    )
    plot_store: Dict[str, np.ndarray] = dict(np.load(PLOT_NPZ)) if PLOT_NPZ.exists() else {}

    # =========================================================================
    # D2 FIRST (takes ~15 s; verifies VRAM & latency before D1)
    # =========================================================================
    nx_list = (128, 256, 512, 1024, 1360)
    if not state["d2_scaling"] or any(m not in state["d2_scaling"] for m in ALL_5_NEURAL_ARMS):  # type: ignore[operator]
        print(f"[S2-D2] Running RTX 3070 Ti latency & peak VRAM scaling on {dev}...", flush=True)
        for arm in ALL_5_NEURAL_ARMS:
            if arm in state["d2_scaling"]:  # type: ignore[operator]
                continue
            spec = S2_ARM_SPECS[arm]
            t_key = get_arm_t_key(arm, cfg)
            rows = []
            for nx in nx_list:
                try:
                    r = benchmark_scaling(
                        t_key=t_key,
                        x_key=str(spec["x_key"]),
                        c_mode=str(spec["c_mode"]),
                        stage_eta_max=float(spec["stage_eta_max"]),
                        stage_rms_ratio_cap=float(spec["stage_rms_ratio_cap"]),
                        stage_placement=str(spec["stage_placement"]),
                        nt=1200,
                        nx_list=(nx,),
                        n_repeats=5,
                        device=dev,
                    )[0]
                    rows.append(r)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append({"nx": int(nx), "nt": 1200, "oom": True})
            state["d2_scaling"][arm] = rows  # type: ignore[index]
            last = rows[-1]
            if last.get("oom"):
                print(f"[S2-D2] {arm:12s} @ nx=1360: OOM", flush=True)
            else:
                print(
                    f"[S2-D2] {arm:12s} ({last['n_params']:5d}p) @ nx=1360: "
                    f"{last['median_infer_ms']:.2f} ms, peak VRAM={last['peak_vram_mb']:.1f} MB",
                    flush=True,
                )
        save_json_atomic(OUT_JSON, state)

    # =========================================================================
    # D1: Cross-Geology Zero-Shot Generalization (m_left -> m680, 0 grad steps)
    # =========================================================================
    for snr_db in D1_SNRS:
        skey = f"snr_{int(snr_db)}dB"
        state["d1_zero_shot"].setdefault(skey, {"per_seed": {}, "summary": {}})  # type: ignore[index]
        per_seed: Dict[str, Dict[str, Dict[str, object]]] = state["d1_zero_shot"][skey]["per_seed"]  # type: ignore[index]

        for si, seed in enumerate(D1_SEEDS):
            s_str = str(seed)
            expected_keys = (
                ["Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle"]
                + [f"{a}_ZS" for a in ALL_5_NEURAL_ARMS]
                + [f"{a}_DirectR" for a in CORE_4_ARMS]
            )
            if s_str in per_seed and all(k in per_seed[s_str] for k in expected_keys):
                print(f"[S2-D1] {skey} S{seed}: cached, skipping.", flush=True)
                continue

            split = make_marmousi2_split_benchmark(q_const=Q_CONST, snr_db=snr_db, seed=seed)
            L_sec, R_sec = split["left"], split["right"]
            dt, nt = float(L_sec["dt"]), int(L_sec["nt"])
            L_Q = np.asarray(L_sec["L_Q"], dtype=np.float64)
            Tw = build_time_weight(nt=nt, dt=dt, q_eff=Q_CONST, f_dom=30.0, max_gain=4.0)

            D_obs_L = np.asarray(L_sec["D_obs"], dtype=np.float64)
            D_obs_R = np.asarray(R_sec["D_obs"], dtype=np.float64)
            D_sta_R = np.asarray(R_sec["D_sta"], dtype=np.float64)
            bmask_R = np.asarray(R_sec["blind_mask_all"], dtype=bool)
            fmask_R = np.asarray(R_sec["fault_mask"], dtype=bool)
            gmask_R = np.asarray(R_sec["gentle_mask"], dtype=bool)

            slope_L, coh_L = estimate_structure_tensor_dip(D_obs_L)
            slope_R, coh_R = estimate_structure_tensor_dip(D_obs_R)

            band_L = estimate_coherence_band(D_obs_L, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=float(sb["min_fmax_hz"]))
            f_max_L = float(min(band_L["f_max_hz"], float(sb["fmax_cap_hz"])))
            band_R = estimate_coherence_band(D_obs_R, dt=dt, t_slice=slice(nt // 2, nt), min_fmax_hz=float(sb["min_fmax_hz"]))
            f_max_R = float(min(band_R["f_max_hz"], float(sb["fmax_cap_hz"])))

            sres: Dict[str, Dict[str, object]] = dict(per_seed.get(s_str, {}))

            def _ev_r(pred: np.ndarray) -> Dict[str, object]:
                return eval_synthetic_full(
                    pred, D_sta_R, D_obs_R, dt, f_max_R, bmask_R, fmask_R, gmask_R, probe_trace_idx=340
                )

            if "Uncomp" not in sres:
                sres["Uncomp"] = _ev_r(D_obs_R)
            if "ACS" not in sres:
                sres["ACS"] = _ev_r(acs_inverse_q(D_obs_R, dt=dt, q_profile=Q_CONST, sigma2=0.02))
            if "ACI_1D_Tw_Unsup" not in sres:
                p_a1, _ = aci_1d_tw_unsupervised(D_obs_R, L_Q, Tw=Tw)
                sres["ACI_1D_Tw_Unsup"] = _ev_r(p_a1)
            if "ACI_2D_Dip_Tw_Unsup" not in sres:
                p_a2, _ = aci_2d_dip_tw_unsupervised(D_obs_R, L_Q, Tw=Tw, slope=slope_R, coherency=coh_R)
                sres["ACI_2D_Dip_Tw_Unsup"] = _ev_r(p_a2)
                if si == 0:
                    plot_store[f"{skey}__aci2d_R"] = p_a2.astype(np.float32)
            if "ACI_2D_Dip_Tw_Oracle" not in sres:
                p_or, _ = aci_2d_dip_tw_oracle(D_obs_R, D_sta_R, L_Q, Tw=Tw, slope=slope_R, coherency=coh_R, eval_mask=bmask_R)
                sres["ACI_2D_Dip_Tw_Oracle"] = _ev_r(p_or)

            scale_L = max(float(np.sqrt(np.mean(D_obs_L ** 2))), 1e-8)
            Y_L = D_obs_L / scale_L
            mu_L, rho0_L = estimate_unsupervised_mu_and_rho(Y_L, Tw, L_Q, None)
            hqs_L = precompute_hqs_context(Y_L, Tw, L_Q=L_Q, device=dev)

            scale_R = max(float(np.sqrt(np.mean(D_obs_R ** 2))), 1e-8)
            Y_R = D_obs_R / scale_R
            mu_R, rho0_R = estimate_unsupervised_mu_and_rho(Y_R, Tw, L_Q, None)
            hqs_R = precompute_hqs_context(Y_R, Tw, L_Q=L_Q, device=dev)

            # 1. Zero-shot models (train Left -> 0-step infer Right)
            for arm in ALL_5_NEURAL_ARMS:
                zs_name = f"{arm}_ZS"
                if zs_name in sres:
                    continue
                spec = S2_ARM_SPECS[arm]
                t_key = get_arm_t_key(arm, cfg)
                tr_L = train_combo_model(
                    t_key=t_key,
                    x_key=str(spec["x_key"]),
                    D_obs=D_obs_L,
                    L_Q=L_Q,
                    T_weight=Tw,
                    dt=dt,
                    f_max_hz=f_max_L,
                    slope=slope_L,
                    coherency=coh_L,
                    mode="US",
                    hqs_ctx_cached=hqs_L if t_key == "T4_UnrolledProx" else None,
                    rho_init_cached=rho0_L if t_key == "T4_UnrolledProx" else None,
                    mu_unsup_cached=mu_L if t_key == "T4_UnrolledProx" else None,
                    n_stages=int(tr_cfg["n_stages"]),
                    epochs=int(tr_cfg["epochs"]),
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
                    return_state=True,
                    seed=int(seed),
                    device=dev,
                )
                zs = infer_zero_shot(
                    state_dict=tr_L["state_dict"],  # type: ignore[arg-type]
                    model_meta=tr_L["model_meta"],  # type: ignore[arg-type]
                    D_obs=D_obs_R,
                    L_Q=L_Q,
                    T_weight=Tw,
                    slope=slope_R,
                    coherency=coh_R,
                    hqs_ctx_cached=hqs_R if t_key == "T4_UnrolledProx" else None,
                    device=dev,
                )
                ev = _ev_r(np.asarray(zs["pred"]))
                ur = zs.get("infer_stage_update_ratio", [])
                ev["train_left_s"] = float(tr_L["train_s"])
                ev["best_epoch_left"] = int(tr_L["best_epoch"])
                ev["zs_infer_s"] = float(zs["infer_s"])
                ev["updR_pct"] = 100.0 * float(np.mean(ur)) if ur else 0.0
                ev["tfDiff"] = float(zs.get("tiled_vs_full_rel_diff", 0.0))
                sres[zs_name] = ev
                if si == 0 and arm in ("M0", "M3_star", "M3_post", "X1_lat"):
                    plot_store[f"{skey}__{zs_name}"] = np.asarray(zs["pred"]).astype(np.float32)
                per_seed[s_str] = sres
                save_json_atomic(OUT_JSON, state)

            # 2. DirectR references on exact same Right realization
            for arm in CORE_4_ARMS:
                dr_name = f"{arm}_DirectR"
                if dr_name in sres:
                    continue
                spec = S2_ARM_SPECS[arm]
                t_key = get_arm_t_key(arm, cfg)
                tr_R = train_combo_model(
                    t_key=t_key,
                    x_key=str(spec["x_key"]),
                    D_obs=D_obs_R,
                    L_Q=L_Q,
                    T_weight=Tw,
                    dt=dt,
                    f_max_hz=f_max_R,
                    slope=slope_R,
                    coherency=coh_R,
                    mode="US",
                    hqs_ctx_cached=hqs_R,
                    rho_init_cached=rho0_R,
                    mu_unsup_cached=mu_R,
                    n_stages=int(tr_cfg["n_stages"]),
                    epochs=int(tr_cfg["epochs"]),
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
                    seed=int(seed),
                    device=dev,
                )
                ev = _ev_r(np.asarray(tr_R["pred"]))
                ev["train_s"] = float(tr_R["train_s"])
                ev["best_epoch"] = int(tr_R["best_epoch"])
                sres[dr_name] = ev
                if si == 0 and arm == "M3_star":
                    plot_store[f"{skey}__{dr_name}"] = np.asarray(tr_R["pred"]).astype(np.float32)
                per_seed[s_str] = sres
                save_json_atomic(OUT_JSON, state)

            if si == 0:
                plot_store[f"{skey}__truth_R"] = D_sta_R.astype(np.float32)
                plot_store[f"{skey}__obs_R"] = D_obs_R.astype(np.float32)

            del hqs_L, hqs_R
            print(
                f"[S2-D1] {skey} S{seed} | ACI2D={sres['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} | "
                f"M0_ZS={sres['M0_ZS']['snr_blind']:.2f}(Dir={sres['M0_DirectR']['snr_blind']:.2f}) | "
                f"M3*_ZS={sres['M3_star_ZS']['snr_blind']:.2f}(Dir={sres['M3_star_DirectR']['snr_blind']:.2f}) | "
                f"POST_ZS={sres['M3_post_ZS']['snr_blind']:.2f} | "
                f"X1_ZS={sres['X1_lat_ZS']['snr_blind']:.2f}(Dir={sres['X1_lat_DirectR']['snr_blind']:.2f})",
                flush=True,
            )

        methods = list(per_seed[str(D1_SEEDS[0])].keys())
        agg = {m: _mean_std_across_seeds([per_seed[str(s)][m] for s in D1_SEEDS]) for m in methods}
        state["d1_zero_shot"][skey]["summary"] = agg  # type: ignore[index]
        save_json_atomic(OUT_JSON, state)

    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    save_json_atomic(OUT_JSON, state)
    if plot_store:
        np.savez_compressed(PLOT_NPZ, **plot_store)
    print(f"[S2-D] COMPLETE in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
