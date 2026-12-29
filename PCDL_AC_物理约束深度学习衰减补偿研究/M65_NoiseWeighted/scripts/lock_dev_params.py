"""Lock M6.5 weighting hyperparameters strictly on the M6.4 dev set (M64_Q/data/test.npz) across all 3 seeds,
select the pre-registered primary deployable arm (M2-M5), and write frozen_params.json BEFORE generating or touching
the M6.5 independent confirmation set.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch as t

from common_m65 import (
    M64_ROOT,
    M65_ROOT,
    SEEDS,
    build_wang_matrices,
    const_prefix,
    load_dataset,
    load_frozen_models,
    phase_err_deg,
    predict_E,
    rms,
    verify_m64_frozen,
)
from weighting import DEFAULT_PARAMS, run_all_mechanisms, run_unit_tests


@t.no_grad()
def main() -> None:
    verify_m64_frozen()
    run_unit_tests()

    params = json.loads(json.dumps(DEFAULT_PARAMS))
    ds = load_dataset(M64_ROOT / "data/test.npz")
    meta = json.loads((M64_ROOT / "data/test_meta.json").read_text(encoding="utf-8"))
    groups = {
        "0": np.arange(48),
        "256": np.arange(48, 96),
        "384": np.arange(96, 144),
        "late": np.arange(48, 144),
        "strong": np.r_[84:96, 132:144],
    }

    arms = ["M0_raw", "M1_iso", "M1_iso_norm", "M2_freq", "M3_ar", "M4_huber", "M5_tf", "M6_oracle_diag"]
    snrs = {k: np.zeros((3, 144)) for k in arms}
    ngs = {k: np.zeros((3, 144)) for k in arms}
    phs = {k: np.zeros((3, 144)) for k in arms}
    wsig = {k: np.zeros((3, 144)) for k in arms}
    whf = {k: np.zeros((3, 144)) for k in arms}

    t0 = time.time()
    for si, seed in enumerate(SEEDS):
        ms = load_frozen_models(seed)
        for i in range(0, 144, 2):
            s = meta[i]["start"]
            sl = slice(s, s + 256)
            y, d, c, b, u = [v[i : i + 2].cuda() for v in ds]
            a = rms(y[:, sl])[:, None, None]
            y, d, c = y[:, sl] / a, d[:, sl] / a, c[:, sl] / a
            d0, qp, up = predict_E(ms, y, s)
            d0c, qpc, upc = predict_E(ms, c, s)

            P = const_prefix(s * 0.004 / up.clamp_min(1e-9), s)
            Pc = const_prefix(s * 0.004 / upc.clamp_min(1e-9), s)
            A = build_wang_matrices(qp, P)
            Ac = build_wang_matrices(qpc, Pc)

            Vy, Dy = run_all_mechanisms(d0, y, A, params, c_clean=c, n_noise=y - c, include_oracle=True)
            Vc, _ = run_all_mechanisms(d0c, c, Ac, params, c_clean=c, n_noise=None, include_oracle=True)
            Vy["M0_raw"] = d0
            Vc["M0_raw"] = d0c

            for k in arms:
                snrs[k][si, i : i + 2] = (20.0 * (rms(d) / rms(Vy[k] - d)).log10()).cpu().numpy()
                ngs[k][si, i : i + 2] = (rms(Vy[k] - Vc[k]) / rms(y - c)).cpu().numpy()
                phs[k][si, i : i + 2] = phase_err_deg(Vy[k], d).cpu().numpy()
                if k in Dy:
                    wsig[k][si, i : i + 2] = Dy[k]["w_sig_band"].cpu().numpy()
                    whf[k][si, i : i + 2] = Dy[k]["w_hf_band"].cpu().numpy()
        del ms
        t.cuda.empty_cache()
        print(f"dev seed {seed} done ({time.time()-t0:.1f}s)")

    # Verify M1_iso matches M64_Q/results/means.csv on dev set to < 1e-4!
    m64_late_pred = 5.354051415911979
    m1_late_dev = float(snrs["M1_iso"][:, groups["late"]].mean())
    assert abs(m1_late_dev - m64_late_pred) < 1e-4, f"M1_iso dev mismatch: {m1_late_dev} vs {m64_late_pred}"
    print(f"Verified exact M6.4 dev reproduction: M1_iso late SNR = {m1_late_dev:.6f} vs M64 {m64_late_pred:.6f}")

    dev_summary = {}
    print("\n=== DEV SET (M64_Q/data/test.npz, 3 seeds x 144 parents) ===")
    print(f"{'arm':16s} | {'0ms dRaw':>8s} {'0ms dPh':>7s} | {'late SNR':>8s} {'d_M1':>7s} | {'str SNR':>7s} {'d_M1':>7s} {'strNG':>7s} {'dNG':>7s} | {'wSig':>5s} {'wHF':>5s}")
    for k in arms:
        d0_raw = float((snrs[k][:, groups["0"]] - snrs["M0_raw"][:, groups["0"]]).mean())
        d0_ph = float((phs[k][:, groups["0"]] - phs["M1_iso"][:, groups["0"]]).mean())
        late_s = float(snrs[k][:, groups["late"]].mean())
        late_d = float((snrs[k][:, groups["late"]] - snrs["M1_iso"][:, groups["late"]]).mean())
        str_s = float(snrs[k][:, groups["strong"]].mean())
        str_d = float((snrs[k][:, groups["strong"]] - snrs["M1_iso"][:, groups["strong"]]).mean())
        str_ng = float(ngs[k][:, groups["strong"]].mean())
        str_dng = float((ngs[k][:, groups["strong"]] - ngs["M1_iso"][:, groups["strong"]]).mean())
        ws = float(wsig[k][:, groups["late"]].mean())
        wh = float(whf[k][:, groups["late"]].mean())
        print(
            f"{k:16s} | {d0_raw:+8.4f} {d0_ph:+7.3f} | {late_s:8.4f} {late_d:+7.4f} | "
            f"{str_s:7.4f} {str_d:+7.4f} {str_ng:7.4f} {str_dng:+7.4f} | {ws:5.3f} {wh:5.3f}"
        )
        dev_summary[k] = {
            "snr_0": float(snrs[k][:, groups["0"]].mean()),
            "d_snr_0_vs_raw": d0_raw,
            "d_phase_0_vs_M1": d0_ph,
            "snr_late": late_s,
            "d_snr_late_vs_M1": late_d,
            "d_snr_late_vs_raw": float((snrs[k][:, groups["late"]] - snrs["M0_raw"][:, groups["late"]]).mean()),
            "snr_strong": str_s,
            "d_snr_strong_vs_M1": str_d,
            "noise_strong": str_ng,
            "d_noise_strong_vs_M1": str_dng,
            "w_sig_band_late": ws,
            "w_hf_band_late": wh,
        }

    # Pre-register primary deployable arm strictly from dev set (deployable M2-M5 satisfying 0ms gate >= -0.01 dB, max late SNR)
    deployable = ["M2_freq", "M3_ar", "M4_huber", "M5_tf"]
    eligible = [k for k in deployable if dev_summary[k]["d_snr_0_vs_raw"] >= -0.01 and dev_summary[k]["d_phase_0_vs_M1"] <= 0.2]
    primary = max(eligible, key=lambda k: dev_summary[k]["snr_late"]) if eligible else max(deployable, key=lambda k: dev_summary[k]["snr_late"])
    print(f"\nDesignated primary deployable arm (locked on dev): {primary} (eligible 0ms-safe arms: {eligible})")

    payload = {
        "dev_dataset": "M64_Q/data/test.npz (144 parents x 3 seeds = 432 sections, read-only dev set)",
        "locked_before_confirm_generation": True,
        "designated_primary_arm": primary,
        "weighting_py_sha256": hashlib.sha256((M65_ROOT / "scripts/weighting.py").read_bytes()).hexdigest(),
        "params": params,
        "dev_summary_predQ": dev_summary,
    }
    out_path = M65_ROOT / "frozen_params.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
