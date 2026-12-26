"""Stage 2 Suite S2-C: Physics Mismatch & Zero-Inverse-Crime Stress Tests (C1, C2, C3, C4a, C4b).

Post-Hoc Extended Large-Scale Validation of M3* = T4_X0_C10_afterHQS on untouched m680 (x=680..1359) + Volve ZIC:
- C1 (3 seeds 51001..51003): Q-error {-20%, -10%, 0%, +10%, +20%} at Q_true=50, SNR=15 dB (reuses Stage 1 for 0%!)
- C2 (3 seeds 51001..51003): Spatially & temporally varying Q(t,x) in [30, 100] with 25-block L_blocks parity
- C3 (3 seeds 51001..51003): Colored band-limited Student-t + spikes + 45-deg mixed-phase wavelet at Q=50, SNR=10 dB
- C4a (1 real-noise ZIC):    Official Volve Semi-Synthetic (1 ms Futterman -> 4 ms + real Inline 10041 noise)
- C4b (3 seeds 51001..51003): Marmousi-II Independent 3-Mechanism GSLS Viscoelastic ZIC (>=22% fwd mismatch)

Arms: Uncomp, ACS, ACI_1D_Tw_Unsup, ACI_2D_Dip_Tw_Unsup, ACI_2D_Dip_Tw_Oracle,
      T1_OrigLSTM, M0, M3_star, M3_post, X1_lat.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baselines import (
    aci_1d_tw_unsupervised,
    aci_2d_dip_tw_oracle,
    aci_2d_dip_tw_unsupervised,
    acs_inverse_q,
)
from datasets import (
    TEST_SEEDS,
    build_volve_semisynthetic_zic_benchmark,
    load_config,
    make_marmousi2_benchmark,
    make_marmousi2_colored_mixedphase_benchmark,
    make_marmousi2_gsls_zic_benchmark,
    make_marmousi2_variable_q_benchmark,
)
from models import precompute_hqs_context
from physics_ops import (
    build_attenuation_matrix,
    build_time_weight,
    estimate_coherence_band,
    estimate_structure_tensor_dip,
)
from stage2_common import (
    ALL_5_NEURAL_ARMS,
    S1_BASE_DIR,
    S2_BASE_DIR,
    arr_sha256,
    assert_frozen_hashes,
    eval_synthetic_full,
    mean_upd_pct,
    run_or_load_synthetic_arm,
    save_json_atomic,
)
from trainers import estimate_unsupervised_mu_and_rho, get_device

OUT_JSON = ROOT / "results" / "s2c_mismatch_zic.json"
C_SEEDS = TEST_SEEDS[:3]  # (51001, 51002, 51003)
Q_ERR_SCALES = (0.80, 0.90, 1.00, 1.10, 1.20)


def _summarize_seed_records(records_by_method: Dict[str, List[Dict[str, object]]]) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for m, recs in records_by_method.items():
        is_neural = "metrics" in recs[0]
        ms = [r["metrics"] if is_neural else r for r in recs]
        entry: Dict[str, object] = {"n": len(recs)}
        for k in (
            "snr_blind", "snr_fault", "snr_gentle", "snr_deep", "snr_full",
            "mean_l0_blind", "mean_maxr_blind", "abs_lag_ms_p95", "abs_lag_ms_mean",
            "deep_oob_ratio", "oob_growth_vs_obs", "deep_spec_centroid_hz", "deep_spec_slope_db_hz",
        ):
            vals = [float(x[k]) for x in ms if k in x]
            if vals:
                entry[f"{k}_mean"] = float(np.mean(vals))
                entry[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if is_neural:
            e50 = [float(r["metrics_ep50"]["snr_blind"]) for r in recs]
            e85 = [float(r["metrics_ep85"]["snr_blind"]) for r in recs]
            entry["ep50_blind_mean"] = float(np.mean(e50))
            entry["ep85_blind_mean"] = float(np.mean(e85))
            entry["best_epoch_mean"] = float(np.mean([float(r["diag"]["best_epoch"]) for r in recs]))
            entry["updR_pct_mean"] = float(np.mean([mean_upd_pct(r) for r in recs]))
            entry["tfDiff_max"] = float(np.max([float(r["diag"]["tiled_vs_full_rel_diff"]) for r in recs]))
        out[m] = entry
    return out


def _ensure_classical_c(
    run_key: str,
    D_obs: np.ndarray,
    D_sta: np.ndarray,
    L_Q: Optional[np.ndarray],
    Tw: np.ndarray,
    dt: float,
    q_for_acs: object,
    f_max_hz: float,
    slope: np.ndarray,
    coh: np.ndarray,
    bmask: np.ndarray,
    fmask: np.ndarray,
    gmask: np.ndarray,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    f_ref_acs: Optional[float] = None,
    t_offset_acs: float = 0.0,
    include_oracle: bool = True,
    probe_idx: int = 399,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (85.0, 200.0),
    stage1_reuse_key: Optional[str] = None,
) -> Dict[str, Dict[str, object]]:
    in_hash = arr_sha256(D_obs)
    if stage1_reuse_key is not None:
        s1_p = S1_BASE_DIR / f"{stage1_reuse_key}.json"
        if s1_p.exists():
            d = json.loads(s1_p.read_text(encoding="utf-8"))
            if d.get("input_sha256") == in_hash:
                return d["methods"]

    p = S2_BASE_DIR / f"{run_key}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("input_sha256") == in_hash:
            return d["methods"]

    def _ev(pred: np.ndarray) -> Dict[str, object]:
        return eval_synthetic_full(
            pred, D_sta, D_obs, dt, f_max_hz, bmask, fmask, gmask,
            probe_trace_idx=probe_idx, f_signal_band=f_signal_band, f_oob_band=f_oob_band,
        )

    methods: Dict[str, Dict[str, object]] = {}
    methods["Uncomp"] = _ev(D_obs)
    if L_blocks is None:
        p_acs = acs_inverse_q(D_obs, dt=dt, q_profile=q_for_acs, sigma2=0.02, f_ref=f_ref_acs, t_offset=t_offset_acs)
    else:
        p_acs = np.empty_like(D_obs)
        for j0, j1, _ in L_blocks:
            q_col = np.mean(np.asarray(q_for_acs)[:, j0:j1], axis=1)
            p_acs[:, j0:j1] = acs_inverse_q(D_obs[:, j0:j1], dt=dt, q_profile=q_col, sigma2=0.02)
    methods["ACS"] = _ev(p_acs)

    if L_blocks is None:
        assert L_Q is not None
        p_a1, _ = aci_1d_tw_unsupervised(D_obs, L_Q, Tw=Tw)
    else:
        p_a1 = np.empty_like(D_obs)
        for j0, j1, Lb in L_blocks:
            p_a1[:, j0:j1], _ = aci_1d_tw_unsupervised(D_obs[:, j0:j1], Lb, Tw=Tw)
    methods["ACI_1D_Tw_Unsup"] = _ev(p_a1)

    p_a2, _ = aci_2d_dip_tw_unsupervised(D_obs, L_Q, Tw=Tw, slope=slope, coherency=coh, L_blocks=L_blocks)
    methods["ACI_2D_Dip_Tw_Unsup"] = _ev(p_a2)

    if include_oracle:
        p_or, _ = aci_2d_dip_tw_oracle(
            D_obs, D_sta, L_Q, Tw=Tw, slope=slope, coherency=coh, eval_mask=bmask, L_blocks=L_blocks
        )
        methods["ACI_2D_Dip_Tw_Oracle"] = _ev(p_or)

    save_json_atomic(p, {"key": run_key, "input_sha256": in_hash, "methods": methods})
    return methods


def _run_case_all_arms(
    run_key: str,
    D_obs: np.ndarray,
    D_sta: np.ndarray,
    L_Q: Optional[np.ndarray],
    Tw: np.ndarray,
    dt: float,
    q_for_acs: object,
    f_max_hz: float,
    bmask: np.ndarray,
    fmask: np.ndarray,
    gmask: np.ndarray,
    seed: int,
    cfg: Dict[str, object],
    dev,
    L_blocks: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    f_ref_acs: Optional[float] = None,
    t_offset_acs: float = 0.0,
    include_oracle: bool = True,
    probe_idx: int = 399,
    f_signal_band: Tuple[float, float] = (5.0, 80.0),
    f_oob_band: Tuple[float, float] = (85.0, 200.0),
    stage1_reuse_key: Optional[str] = None,
    save_pred_npz: bool = False,
) -> Dict[str, Dict[str, object]]:
    slope, coh = estimate_structure_tensor_dip(D_obs)
    cls_res = _ensure_classical_c(
        run_key=run_key, D_obs=D_obs, D_sta=D_sta, L_Q=L_Q, Tw=Tw, dt=dt, q_for_acs=q_for_acs,
        f_max_hz=f_max_hz, slope=slope, coh=coh, bmask=bmask, fmask=fmask, gmask=gmask,
        L_blocks=L_blocks, f_ref_acs=f_ref_acs, t_offset_acs=t_offset_acs, include_oracle=include_oracle,
        probe_idx=probe_idx, f_signal_band=f_signal_band, f_oob_band=f_oob_band,
        stage1_reuse_key=stage1_reuse_key,
    )
    obs_scale = max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    Y_norm = D_obs / obs_scale
    mu_u, rho0 = estimate_unsupervised_mu_and_rho(Y_norm, Tw, L_Q, L_blocks)
    hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, L_blocks=L_blocks, device=dev)

    out: Dict[str, Dict[str, object]] = dict(cls_res)
    for arm in ALL_5_NEURAL_ARMS:
        rec = run_or_load_synthetic_arm(
            arm_name=arm,
            run_key=run_key,
            D_obs=D_obs,
            D_sta=D_sta,
            L_Q=L_Q,
            L_blocks=L_blocks,
            T_weight=Tw,
            dt=dt,
            f_max_hz=f_max_hz,
            slope=slope,
            coherency=coh,
            blind_mask=bmask,
            fault_mask=fmask,
            gentle_mask=gmask,
            seed=seed,
            cfg=cfg,
            dev=dev,
            hqs_ctx_cached=hqs_ctx,
            rho_init_cached=rho0,
            mu_unsup_cached=mu_u,
            probe_trace_idx=probe_idx,
            f_signal_band=f_signal_band,
            f_oob_band=f_oob_band,
            stage1_reuse_key=stage1_reuse_key,
            save_pred_npz=save_pred_npz,
        )
        out[arm] = rec
    del hqs_ctx
    return out


def main() -> None:
    assert_frozen_hashes()
    t0_all = time.perf_counter()
    cfg = load_config()
    dev = get_device()
    sb = cfg["synthetic_band"]  # type: ignore[index]

    state: Dict[str, object] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if OUT_JSON.exists()
        else {
            "meta": {
                "suite": "S2-C_Mismatch_ZIC_PostHocExtended",
                "seeds": list(C_SEEDS),
                "q_err_scales": list(Q_ERR_SCALES),
            },
            "c1_q_error": {},
            "c2_varq": {},
            "c3_colored_mixedphase": {},
            "c4a_volve_semisynth_zic": {},
            "c4b_gsls_zic": {},
        }
    )

    # =========================================================================
    # C1: Q-Error {-20%, -10%, 0%, +10%, +20%} on m680 Q_true=50, SNR=15 dB
    # =========================================================================
    for sc in Q_ERR_SCALES:
        q_est = 50.0 * sc
        pct = int(round((sc - 1.0) * 100))
        qkey = f"qerr_{pct:+d}pct"
        L_Q_est = build_attenuation_matrix(nt=1200, dt=0.001, q_profile=q_est)
        Tw_est = build_time_weight(nt=1200, dt=0.001, q_eff=q_est, f_dom=30.0, max_gain=4.0)
        by_method: Dict[str, List[Dict[str, object]]] = {}
        for seed in C_SEEDS:
            data = make_marmousi2_benchmark(q_const=50.0, snr_db=15.0, seed=seed, x_start=680, nx_target=680)
            D_obs = np.asarray(data["D_obs"], dtype=np.float64)
            D_sta = np.asarray(data["D_sta"], dtype=np.float64)
            band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=float(sb["min_fmax_hz"]))
            f_max = float(min(band["f_max_hz"], float(sb["fmax_cap_hz"])))
            s1_key = f"m680_Q50_SNR15_S{seed}" if pct == 0 else None
            rkey = f"s2c_C1_{qkey}_S{seed}"
            res = _run_case_all_arms(
                run_key=rkey, D_obs=D_obs, D_sta=D_sta, L_Q=L_Q_est, Tw=Tw_est, dt=0.001,
                q_for_acs=q_est, f_max_hz=f_max,
                bmask=np.asarray(data["blind_mask"], dtype=bool),
                fmask=np.asarray(data["fault_mask"], dtype=bool),
                gmask=np.asarray(data["gentle_mask"], dtype=bool),
                seed=seed, cfg=cfg, dev=dev, include_oracle=False, stage1_reuse_key=s1_key,
            )
            for m, rec in res.items():
                by_method.setdefault(m, []).append(rec)
            print(
                f"[S2-C1] {qkey:11s} S{seed} | ACI2D={res['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
                f"T1={res['T1_OrigLSTM']['metrics']['snr_blind']:.2f} "
                f"M0={res['M0']['metrics']['snr_blind']:.2f} "
                f"M3*={res['M3_star']['metrics']['snr_blind']:.2f}({res['M3_star']['reused_from']}) "
                f"POST={res['M3_post']['metrics']['snr_blind']:.2f} "
                f"X1={res['X1_lat']['metrics']['snr_blind']:.2f}",
                flush=True,
            )
        state["c1_q_error"][qkey] = {  # type: ignore[index]
            "q_true": 50.0,
            "q_est": q_est,
            "summary": _summarize_seed_records(by_method),
        }
        save_json_atomic(OUT_JSON, state)

    # =========================================================================
    # C2: Spatially & Temporally Varying Q(t,x) on m680 (25 L_blocks)
    # =========================================================================
    by_method_c2: Dict[str, List[Dict[str, object]]] = {}
    for seed in C_SEEDS:
        data = make_marmousi2_variable_q_benchmark(snr_db=15.0, seed=seed, x_start=680, nx_target=680)
        D_obs = np.asarray(data["D_obs"], dtype=np.float64)
        D_sta = np.asarray(data["D_sta"], dtype=np.float64)
        Tw = build_time_weight(nt=1200, dt=0.001, q_eff=float(data["Q_harm_mean"]), f_dom=30.0, max_gain=4.0)
        band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=float(sb["min_fmax_hz"]))
        f_max = float(min(band["f_max_hz"], float(sb["fmax_cap_hz"])))
        res = _run_case_all_arms(
            run_key=f"s2c_C2_VarQ_S{seed}", D_obs=D_obs, D_sta=D_sta, L_Q=None,
            L_blocks=data["L_blocks"], Tw=Tw, dt=0.001, q_for_acs=data["Q_field"], f_max_hz=f_max,  # type: ignore[arg-type]
            bmask=np.asarray(data["blind_mask"], dtype=bool),
            fmask=np.asarray(data["fault_mask"], dtype=bool),
            gmask=np.asarray(data["gentle_mask"], dtype=bool),
            seed=seed, cfg=cfg, dev=dev, include_oracle=True,
        )
        for m, rec in res.items():
            by_method_c2.setdefault(m, []).append(rec)
        print(
            f"[S2-C2] VarQ S{seed} | ACI2D={res['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
            f"Orac={res['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} "
            f"M0={res['M0']['metrics']['snr_blind']:.2f} M3*={res['M3_star']['metrics']['snr_blind']:.2f} "
            f"POST={res['M3_post']['metrics']['snr_blind']:.2f} X1={res['X1_lat']['metrics']['snr_blind']:.2f}",
            flush=True,
        )
    state["c2_varq"] = {"summary": _summarize_seed_records(by_method_c2)}
    save_json_atomic(OUT_JSON, state)

    # =========================================================================
    # C3: Colored Non-Gaussian + 45-deg Mixed-Phase Wavelet on m680 (10 dB)
    # =========================================================================
    by_method_c3: Dict[str, List[Dict[str, object]]] = {}
    for seed in C_SEEDS:
        data = make_marmousi2_colored_mixedphase_benchmark(
            q_const=50.0, snr_db=10.0, phase_deg=45.0, seed=seed, x_start=680, nx_target=680
        )
        D_obs = np.asarray(data["D_obs"], dtype=np.float64)
        D_sta = np.asarray(data["D_sta"], dtype=np.float64)
        L_Q = np.asarray(data["L_Q"], dtype=np.float64)
        Tw = build_time_weight(nt=1200, dt=0.001, q_eff=50.0, f_dom=30.0, max_gain=4.0)
        band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=float(sb["min_fmax_hz"]))
        f_max = float(min(band["f_max_hz"], float(sb["fmax_cap_hz"])))
        res = _run_case_all_arms(
            run_key=f"s2c_C3_Colored45_S{seed}", D_obs=D_obs, D_sta=D_sta, L_Q=L_Q,
            Tw=Tw, dt=0.001, q_for_acs=50.0, f_max_hz=f_max,
            bmask=np.asarray(data["blind_mask"], dtype=bool),
            fmask=np.asarray(data["fault_mask"], dtype=bool),
            gmask=np.asarray(data["gentle_mask"], dtype=bool),
            seed=seed, cfg=cfg, dev=dev, include_oracle=True,
        )
        for m, rec in res.items():
            by_method_c3.setdefault(m, []).append(rec)
        print(
            f"[S2-C3] Col45 S{seed} | ACI2D={res['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
            f"Orac={res['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} "
            f"M0={res['M0']['metrics']['snr_blind']:.2f} M3*={res['M3_star']['metrics']['snr_blind']:.2f} "
            f"POST={res['M3_post']['metrics']['snr_blind']:.2f} X1={res['X1_lat']['metrics']['snr_blind']:.2f}",
            flush=True,
        )
    state["c3_colored_mixedphase"] = {"summary": _summarize_seed_records(by_method_c3)}
    save_json_atomic(OUT_JSON, state)

    # =========================================================================
    # C4a: Official Volve Semi-Synthetic Zero-Inverse-Crime (1 ms Futterman + Real Noise)
    # =========================================================================
    vs = build_volve_semisynthetic_zic_benchmark(seed=int(C_SEEDS[0]), config=cfg)
    D_obs_v = np.asarray(vs["D_obs"], dtype=np.float64)
    D_sta_v = np.asarray(vs["D_sta"], dtype=np.float64)
    L_Q_v = np.asarray(vs["L_Q"], dtype=np.float64)
    dt_v = float(vs["dt"])
    Tw_v = build_time_weight(nt=int(vs["nt"]), dt=dt_v, q_eff=float(vs["q_harm_mean"]), f_dom=30.0, max_gain=4.0)
    res_c4a = _run_case_all_arms(
        run_key=f"s2c_C4a_VolveSemiZIC_S{C_SEEDS[0]}", D_obs=D_obs_v, D_sta=D_sta_v, L_Q=L_Q_v,
        Tw=Tw_v, dt=dt_v, q_for_acs=np.asarray(vs["q_profile"]), f_max_hz=float(vs["f_max_hz"]),
        bmask=np.asarray(vs["blind_mask"], dtype=bool),
        fmask=np.asarray(vs["fault_mask"], dtype=bool),
        gmask=np.asarray(vs["gentle_mask"], dtype=bool),
        seed=int(C_SEEDS[0]), cfg=cfg, dev=dev, f_ref_acs=float(vs["f_ref"]), t_offset_acs=1.2,
        include_oracle=True, probe_idx=int(vs["centre_idx"]),
        f_signal_band=(8.0, 55.0), f_oob_band=(65.0, 120.0), save_pred_npz=True,
    )
    by_method_c4a = {m: [r] for m, r in res_c4a.items()}
    state["c4a_volve_semisynth_zic"] = {
        "rel_forward_mismatch": float(vs["rel_forward_mismatch"]),
        "f_max_hz": float(vs["f_max_hz"]),
        "summary": _summarize_seed_records(by_method_c4a),
    }
    save_json_atomic(OUT_JSON, state)
    print(
        f"[S2-C4a] VolveSemiZIC (mismatch={vs['rel_forward_mismatch']*100:.1f}%) | "
        f"Uncomp={res_c4a['Uncomp']['snr_blind']:.2f} ACI2D={res_c4a['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
        f"M0={res_c4a['M0']['metrics']['snr_blind']:.2f} M3*={res_c4a['M3_star']['metrics']['snr_blind']:.2f} "
        f"POST={res_c4a['M3_post']['metrics']['snr_blind']:.2f} X1={res_c4a['X1_lat']['metrics']['snr_blind']:.2f}",
        flush=True,
    )

    # =========================================================================
    # C4b: Marmousi-II Independent 3-Mechanism GSLS Viscoelastic ZIC on m680
    # =========================================================================
    by_method_c4b: Dict[str, List[Dict[str, object]]] = {}
    gsls_meta: Dict[str, object] = {}
    for si, seed in enumerate(C_SEEDS):
        data = make_marmousi2_gsls_zic_benchmark(q_target=50.0, snr_db=15.0, seed=seed, x_start=680, nx_target=680)
        gsls_meta = {"rel_forward_mismatch": float(data["rel_forward_mismatch"]), "gsls_diag": data["gsls_diag"]}
        D_obs = np.asarray(data["D_obs"], dtype=np.float64)
        D_sta = np.asarray(data["D_sta"], dtype=np.float64)
        L_Q = np.asarray(data["L_Q"], dtype=np.float64)
        Tw = build_time_weight(nt=1200, dt=0.001, q_eff=50.0, f_dom=30.0, max_gain=4.0)
        band = estimate_coherence_band(D_obs, dt=0.001, t_slice=slice(600, 1200), min_fmax_hz=float(sb["min_fmax_hz"]))
        f_max = float(min(band["f_max_hz"], float(sb["fmax_cap_hz"])))
        res = _run_case_all_arms(
            run_key=f"s2c_C4b_GSLS_ZIC_S{seed}", D_obs=D_obs, D_sta=D_sta, L_Q=L_Q,
            Tw=Tw, dt=0.001, q_for_acs=50.0, f_max_hz=f_max,
            bmask=np.asarray(data["blind_mask"], dtype=bool),
            fmask=np.asarray(data["fault_mask"], dtype=bool),
            gmask=np.asarray(data["gentle_mask"], dtype=bool),
            seed=seed, cfg=cfg, dev=dev, include_oracle=True, save_pred_npz=(si == 0),
        )
        for m, rec in res.items():
            by_method_c4b.setdefault(m, []).append(rec)
        print(
            f"[S2-C4b] GSLS S{seed} (mismatch={gsls_meta['rel_forward_mismatch']*100:.1f}%) | "
            f"ACI2D={res['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} "
            f"Orac={res['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} "
            f"M0={res['M0']['metrics']['snr_blind']:.2f} M3*={res['M3_star']['metrics']['snr_blind']:.2f} "
            f"POST={res['M3_post']['metrics']['snr_blind']:.2f} X1={res['X1_lat']['metrics']['snr_blind']:.2f}",
            flush=True,
        )
    state["c4b_gsls_zic"] = {**gsls_meta, "summary": _summarize_seed_records(by_method_c4b)}

    state["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    save_json_atomic(OUT_JSON, state)
    print(f"[S2-C] COMPLETE in {state['elapsed_s']} s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
