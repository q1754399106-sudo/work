"""Single-shot confirmation evaluation of M6.5 (M0-M6 paired predQ / q60 / trueQ) using locked frozen_params.json."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch as t

from common_m65 import (
    M65_ROOT,
    SEEDS,
    batch_corr_lag_metrics,
    batch_spectral_metrics,
    build_wang_matrices,
    const_prefix,
    load_batch,
    load_dataset,
    load_frozen_models,
    phase_err_deg,
    predict_E,
    rms,
    verify_m64_frozen,
    w,
)
from weighting import run_all_mechanisms, run_unit_tests

CSV_FIELDS = [
    "seed",
    "parent",
    "ms",
    "regime",
    "arm",
    "mech",
    "q_src",
    "snr",
    "phase",
    "noise",
    "change",
    "deep",
    "cleanSNR",
    "L0",
    "max_r",
    "lag_ms",
    "abs_lag_ms",
    "spec_centroid_hz",
    "spec_slope_db_hz",
    "oob_ratio",
    "beta",
    "misfit",
    "residual",
    "w_sig_band",
    "w_hf_band",
    "eta_mean",
    "w_bound",
]

ARM_SPECS: List[Tuple[str, str, str]] = [
    ("M0_raw", "M0_raw", "none"),
    ("M1_iso_predQ", "M1_iso", "predQ"),
    ("M1_iso_q60", "M1_iso", "q60"),
    ("M1_iso_norm_predQ", "M1_iso_norm", "predQ"),
    ("M1_iso_norm_q60", "M1_iso_norm", "q60"),
    ("M2_freq_predQ", "M2_freq", "predQ"),
    ("M2_freq_q60", "M2_freq", "q60"),
    ("M3_ar_predQ", "M3_ar", "predQ"),
    ("M3_ar_q60", "M3_ar", "q60"),
    ("M4_huber_predQ", "M4_huber", "predQ"),
    ("M4_huber_q60", "M4_huber", "q60"),
    ("M5_tf_predQ", "M5_tf", "predQ"),
    ("M5_tf_q60", "M5_tf", "q60"),
    ("M6_oracle_diag_predQ", "M6_oracle_diag", "predQ"),
    ("M6_oracle_diag_trueQ", "M6_oracle_diag", "trueQ"),
]


@t.no_grad()
def evaluate_batch_all_arms(
    d0: t.Tensor,
    qp: t.Tensor,
    up: t.Tensor,
    y: t.Tensor,
    s: int,
    params: Dict[str, object],
    q_true: t.Tensor,
    c_clean: t.Tensor,
    d_ref: t.Tensor,
    n_noise: t.Tensor | None,
) -> Tuple[Dict[str, t.Tensor], Dict[str, Dict[str, t.Tensor]], Dict[str, Tuple[t.Tensor, t.Tensor, t.Tensor]]]:
    """Evaluate all 15 arms on a batch (B, 256, 128). Returns waveforms, operator diagnostics, and physics stats."""
    P = const_prefix(s * 0.004 / up.clamp_min(1e-9), s)
    q60 = t.full_like(qp, 60.0)

    A_map = {
        "predQ": build_wang_matrices(qp, P),
        "q60": build_wang_matrices(q60, P),
        "trueQ": build_wang_matrices(q_true, P),
    }
    Q_map = {"predQ": qp, "q60": q60, "trueQ": q_true}

    # Precompute physics stats per Q source: beta_rmse, forward misfit, initial residual rms
    phys_stats: Dict[str, Tuple[t.Tensor, t.Tensor, t.Tensor]] = {}
    d_ref_f = w.flat(d_ref)[:, :, None]
    d0_f = w.flat(d0)[:, :, None]
    y_f = w.flat(y)[:, :, None]
    c_f = w.flat(c_clean)[:, :, None]
    for q_src, A in A_map.items():
        beta_err = rms(100.0 / Q_map[q_src] - 100.0 / q_true)
        misfit = rms(w.restore((A @ d_ref_f - c_f).squeeze(-1), y.shape))
        resid = rms(w.restore((A @ d0_f - y_f).squeeze(-1), y.shape))
        phys_stats[q_src] = (beta_err, misfit, resid)

    V: Dict[str, t.Tensor] = {"M0_raw": d0}
    zero = rms(d0) * 0.0
    D: Dict[str, Dict[str, t.Tensor]] = {
        "M0_raw": {"w_sig_band": zero, "w_hf_band": zero, "eta_mean": zero, "w_bound": zero}
    }
    S: Dict[str, Tuple[t.Tensor, t.Tensor, t.Tensor]] = {"M0_raw": (zero, zero, zero)}

    # predQ: all mechanisms including M6_oracle_diag
    vy_p, dy_p = run_all_mechanisms(d0, y, A_map["predQ"], params, c_clean=c_clean, n_noise=n_noise, include_oracle=True)
    for mech in ("M1_iso", "M1_iso_norm", "M2_freq", "M3_ar", "M4_huber", "M5_tf", "M6_oracle_diag"):
        arm = f"{mech}_predQ"
        V[arm] = vy_p[mech]
        D[arm] = dy_p[mech]
        S[arm] = phys_stats["predQ"]

    # q60: M1_iso, M1_iso_norm, M2_freq, M3_ar, M4_huber, M5_tf
    vy_60, dy_60 = run_all_mechanisms(d0, y, A_map["q60"], params, c_clean=None, n_noise=None, include_oracle=False)
    for mech in ("M1_iso", "M1_iso_norm", "M2_freq", "M3_ar", "M4_huber", "M5_tf"):
        arm = f"{mech}_q60"
        V[arm] = vy_60[mech]
        D[arm] = dy_60[mech]
        S[arm] = phys_stats["q60"]

    # trueQ: M6_oracle_diag_trueQ only (per PLAN_ZH.md)
    vy_t, dy_t = run_all_mechanisms(d0, y, A_map["trueQ"], params, c_clean=c_clean, n_noise=n_noise, include_oracle=True)
    V["M6_oracle_diag_trueQ"] = vy_t["M6_oracle_diag"]
    D["M6_oracle_diag_trueQ"] = dy_t["M6_oracle_diag"]
    S["M6_oracle_diag_trueQ"] = phys_stats["trueQ"]

    return V, D, S


@t.no_grad()
def main() -> None:
    verify_m64_frozen()
    run_unit_tests()

    fp_path = M65_ROOT / "frozen_params.json"
    frozen = json.loads(fp_path.read_text(encoding="utf-8"))
    actual_w_sha = hashlib.sha256((M65_ROOT / "scripts/weighting.py").read_bytes()).hexdigest()
    assert actual_w_sha == frozen["weighting_py_sha256"], "weighting.py modified after locking frozen_params.json!"
    params = frozen["params"]

    # Verify dataset hash isolation before inference
    hist = set(json.loads((M65_ROOT / "data/history.json").read_text(encoding="utf-8")))
    meta = json.loads((M65_ROOT / "data/test_meta.json").read_text(encoding="utf-8"))
    new_hashes = {r["refl_sha256"] for r in meta}
    assert len(hist) == 3288 and len(meta) == 144 and len(new_hashes) == 144 and len(new_hashes & hist) == 0

    ds = load_dataset(M65_ROOT / "data/test.npz")
    res_dir = M65_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for seed in SEEDS:
        ms = load_frozen_models(seed)
        rows = []
        for i in range(0, 144, 2):
            s = meta[i]["start"]
            y, d, c, b, u, _, _ = load_batch(ds, i, s, n=2)
            q_true = 100.0 / b

            d0, qp, up = predict_E(ms, y, s)
            d0c, qpc, upc = predict_E(ms, c, s)

            Vy, Dy, Sy = evaluate_batch_all_arms(d0, qp, up, y, s, params, q_true, c, d, n_noise=y - c)
            Vc, _, _ = evaluate_batch_all_arms(d0c, qpc, upc, c, s, params, q_true, c, d, n_noise=None)

            for arm, mech, q_src in ARM_SPECS:
                v = Vy[arm]
                vc = Vc[arm]
                l0, maxr, lag_m, alag_m = batch_corr_lag_metrics(v, d, dt=0.004, max_lag_ms=20.0)
                cent, slope, oob = batch_spectral_metrics(v, dt=0.004)
                beta_e, misfit_e, resid_e = Sy[arm]
                diag = Dy[arm]

                vals = t.stack(
                    [
                        20.0 * (rms(d) / rms(v - d)).log10(),
                        phase_err_deg(v, d),
                        rms(v - vc) / rms(y - c),
                        rms(v - d0),
                        20.0 * (rms(d[:, 128:]) / rms((v - d)[:, 128:])).log10(),
                        20.0 * (rms(d) / rms(vc - d)).log10(),
                        l0,
                        maxr,
                        lag_m,
                        alag_m,
                        cent,
                        slope,
                        oob,
                        beta_e,
                        misfit_e,
                        resid_e,
                        diag["w_sig_band"],
                        diag["w_hf_band"],
                        diag["eta_mean"],
                        diag["w_bound"],
                    ],
                    dim=1,
                )
                assert t.isfinite(vals).all(), f"Non-finite values at seed={seed}, i={i}, arm={arm}"
                for j, line in enumerate(vals.tolist()):
                    rows.append([seed, i + j, 4 * s, meta[i + j]["regime"], arm, mech, q_src, *line])

            if seed == 61001 and i % 48 in (0, 36):
                np.savez(
                    res_dir / f"case{i}.npz",
                    obs=y[0].cpu().numpy(),
                    truth=d[0].cpu().numpy(),
                    clean=c[0].cpu().numpy(),
                    Q_true=q_true[0].cpu().numpy(),
                    Q_pred=qp[0].cpu().numpy(),
                    tstar_pred=up[0].cpu().numpy(),
                    **{arm: Vy[arm][0].cpu().numpy() for arm, _, _ in ARM_SPECS},
                )
            if (i + 2) % 24 == 0:
                print(f"confirm seed {seed} {i+2}/144 ({time.time()-t0:.1f}s)", flush=True)

        out_csv = res_dir / f"{seed}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(CSV_FIELDS)
            wr.writerows(rows)
        del ms
        t.cuda.empty_cache()
        verify_m64_frozen()
    print(f"run_m65.py COMPLETE in {time.time()-t0:.1f}s ({len(SEEDS)*144*len(ARM_SPECS)} total rows).")


if __name__ == "__main__":
    main()
