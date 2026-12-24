"""Post-hoc (NON-PREREGISTERED) Volve F-11A f_max=58 Hz Verification (Iron Law #4).

In frozen Stage 1 & Stage 2, `f_max_hz = float(vf["band_shallow"]["f_max_hz"])` resolved to
`112.5 Hz` (0.90 * f_nyq), accidentally shutting OFF `oob_nullspace_loss` across the entire
65-112 Hz Volve OOB band (implementation / parameter-calibration defect).

This strictly separated post-hoc script re-evaluates all 16 combinations (1 seed) + the 4 Stage-2
T4_UnrolledProx finalists (3 seeds) on Volve F-11A with the v2-consistent `f_max_hz = 58.0 Hz`
cap (zero frozen files modified; NEVER overrides frozen C4 FAIL verdict!).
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

from datasets import load_volve_f11a_field_benchmark  # noqa: E402
from metrics import evaluate_volve_field  # noqa: E402
from models import LATERAL_KEYS, TEMPORAL_KEYS, precompute_hqs_context  # noqa: E402
from physics_ops import build_time_weight, estimate_structure_tensor_dip  # noqa: E402
from trainers import estimate_unsupervised_rho_init, get_device, train_combo_model  # noqa: E402

SEEDS_3 = (20261224, 20261225, 20261226)
VOLVE_KEYS = (
    "well_L0", "well_max_r", "well_lag_ms", "deep_spec_centroid_hz",
    "deep_spec_slope_db_hz", "deep_oob_ratio", "oob_growth_vs_obs",
    "lat_coh_deep", "lat_coh_full", "rms_delta_vs_obs",
)


def _summ(runs: List[Dict]) -> Dict:
    out: Dict[str, object] = {"n_seeds": len(runs), "per_seed": runs}
    for k in VOLVE_KEYS:
        vals = [float(r[k]) for r in runs]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    out["time_s"] = float(np.mean([float(r["time_s"]) for r in runs]))
    return out


def main() -> None:
    dev = get_device()
    t0 = time.perf_counter()
    vf = load_volve_f11a_field_benchmark()
    D_obs, L_Q, tw, dt = vf["D_obs"], vf["L_Q"], vf["tw"], float(vf["dt"])
    nt = int(vf["nt"])
    f_ref_dom = float(vf["f_ref_dom"])
    f_max_hz = float(min(vf["band_shallow"]["f_max_hz"], 58.0))
    slope_obs, coh_obs = estimate_structure_tensor_dip(D_obs, sigma_grad=(2.5, 1.5), sigma_smooth=(8.0, 3.0), max_slope=2.5)
    Tw = build_time_weight(nt=nt, dt=dt, q_eff=float(vf["q_harm_mean"]), f_dom=f_ref_dom, max_gain=2.5)
    Y_norm = D_obs / max(float(np.sqrt(np.mean(D_obs ** 2))), 1e-8)
    rho_init = estimate_unsupervised_rho_init(Y_norm, Tw, L_Q, None)
    hqs_ctx = precompute_hqs_context(Y_norm, Tw, L_Q=L_Q, device=dev)

    def ev(pred: np.ndarray) -> Dict[str, float]:
        return evaluate_volve_field(pred, D_obs, dt, tw, vf["well_trace_idx"], vf["ref1"], vf["ref_mask"])

    print(f"[POSTHOC VOLVE] f_ref={f_ref_dom:.2f}Hz, f_max_fixed={f_max_hz:.1f}Hz (was 112.5Hz in frozen run)", flush=True)
    all16: Dict[str, Dict] = {}
    idx = 0
    for tk in TEMPORAL_KEYS:
        for xk in LATERAL_KEYS:
            cid = f"{tk}__{xk}"
            idx += 1
            out = train_combo_model(
                t_key=tk, x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt, f_max_hz=f_max_hz,
                slope=slope_obs, coherency=coh_obs, mode="US",
                hqs_ctx_cached=hqs_ctx if tk == "T4_UnrolledProx" else None,
                rho_init_cached=rho_init if tk == "T4_UnrolledProx" else None,
                win_size=21, epochs=200, lr=1.5e-3, lam_l1=0.005, mu_l2=0.02, lam_lat=0.0, mu_oob=25.0,
                use_morozov_barrier=True, seed=20261224 + 17 * idx, device=dev,
            )
            m = ev(out["pred"])
            m.update({"time_s": out["train_s"], "best_epoch": out["best_epoch"], "rhos_final": out["rhos_final"]})
            all16[cid] = m
            print(
                f"  [16-screen] {cid:34s} | L0={m['well_L0']:+.4f} ({m['well_lag_ms']:+.0f}ms) | "
                f"fc_d={m['deep_spec_centroid_hz']:.2f}Hz | OOB={m['oob_growth_vs_obs']:.2f}x",
                flush=True,
            )

    t4_3seed: Dict[str, Dict] = {}
    for m_i, xk in enumerate(LATERAL_KEYS):
        cid = f"T4_UnrolledProx__{xk}"
        runs = []
        for sd in SEEDS_3:
            out = train_combo_model(
                t_key="T4_UnrolledProx", x_key=xk, D_obs=D_obs, L_Q=L_Q, T_weight=Tw, dt=dt, f_max_hz=f_max_hz,
                slope=slope_obs, coherency=coh_obs, mode="US",
                hqs_ctx_cached=hqs_ctx, rho_init_cached=rho_init,
                win_size=21, epochs=200, lr=1.5e-3, lam_l1=0.005, mu_l2=0.02, lam_lat=0.0, mu_oob=25.0,
                use_morozov_barrier=True, seed=sd + 100 * m_i, device=dev,
            )
            m = ev(out["pred"])
            m.update({"seed": sd + 100 * m_i, "time_s": out["train_s"], "best_epoch": out["best_epoch"]})
            runs.append(m)
        t4_3seed[cid] = _summ(runs)
        s = t4_3seed[cid]
        print(
            f"  [T4 3-seed] {cid:34s} | L0={s['well_L0']:+.4f}±{s['well_L0_std']:.4f} ({s['well_lag_ms']:+.1f}ms) | "
            f"fc_d={s['deep_spec_centroid_hz']:.2f}Hz | OOB={s['oob_growth_vs_obs']:.2f}±{s['oob_growth_vs_obs_std']:.2f}x",
            flush=True,
        )

    res = {
        "note": "Post-hoc non-preregistered Volve f_max=58.0 Hz fix; does NOT override frozen C4 verdict.",
        "f_ref_dom_hz": f_ref_dom,
        "f_max_fixed_hz": f_max_hz,
        "all16_1seed": all16,
        "t4_3seed": t4_3seed,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    (ROOT / "results" / "posthoc_volve_fmax58.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[POSTHOC VOLVE] Saved results/posthoc_volve_fmax58.json in {res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
