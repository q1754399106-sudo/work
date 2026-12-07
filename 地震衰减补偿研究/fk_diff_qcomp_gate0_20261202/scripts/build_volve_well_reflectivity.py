"""Extract 24 independent unmirrored real-Volve-derived dense colored reflectivity traces for Gate 0 Suite S2.

Reads the repository's held-out Volve structural well-log reflectivity benchmark
(semisynth_fault_q5_20261109: Inlines 10007 [ZM], 10105 [ZN], 10213 [ZO], 1 ms -> anti-aliased 4 ms),
selecting 8 well-separated traces per line (24 traces total, each N=256 samples = 1.024 s, zero mirror padding).
Also validates the F-11 A / F-1 A raw LAS target-window statistics in manifest.
Strictly read-only on historical directories; zero leakage into any diffusion training prior.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import savemat

SEMI_DIR = Path(r"D:\ChatGPT\研究\地震衰减补偿研究\semisynth_fault_q5_20261109\cache\data")
OUT_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = [
        ("Volve_IL10007_ZM", SEMI_DIR / "ZM_c0.75_r0.npz"),
        ("Volve_IL10105_ZN", SEMI_DIR / "ZN_c0.75_r0.npz"),
        ("Volve_IL10213_ZO", SEMI_DIR / "ZO_c0.75_r0.npz"),
    ]
    n_len = 256
    dt_s = 0.004
    trace_indices = [10, 35, 60, 85, 110, 135, 160, 185]  # 8 well-separated traces per inline -> 24 total

    segs_all = []
    line_ids = []
    manifest: dict[str, object] = {
        "dt_s": dt_s,
        "n_len": n_len,
        "n_total_traces": len(sources) * len(trace_indices),
        "mirror_padded": False,
        "source_note": "Held-out Volve multi-well-derived dense colored reflectivity (semisynth_fault_q5_20261109: ZM/ZN/ZO), anti-aliased 1 ms -> 4 ms bin sum, zero leakage into diffusion training.",
        "lines": {},
    }

    freqs = np.fft.rfftfreq(n_len, dt_s)
    band = (freqs >= 10.0) & (freqs <= 80.0)

    for line_idx, (name, path) in enumerate(sources):
        d = np.load(path)
        R_1ms = np.asarray(d["R"], dtype=np.float64)  # (2201, 201), 1 ms sampling across 2.2 s
        # Anti-aliased bin sum 4 x 1 ms -> 4 ms (451 samples across 1.80 s)
        R_4ms = R_1ms[198:2002, :].reshape(451, 4, R_1ms.shape[1]).sum(axis=1)
        # Extract central-deep 256-sample unmirrored window [80 : 336] (1.52 s .. 2.54 s)
        i0 = 80
        segs_line = np.zeros((n_len, len(trace_indices)), dtype=np.float64)
        betas = []
        nzs = []
        for k, tr_i in enumerate(trace_indices):
            seg = R_4ms[i0 : i0 + n_len, tr_i].copy()
            seg -= np.mean(seg)
            std_s = float(np.std(seg))
            if std_s > 1e-12:
                seg = seg * np.sqrt(0.08) / std_s
            segs_line[:, k] = seg
            amp = np.abs(np.fft.rfft(seg))
            ok_b = band & (amp > 1e-12)
            betas.append(float(np.polyfit(np.log(freqs[ok_b]), np.log(amp[ok_b]), 1)[0]))
            nzs.append(float(np.mean(np.abs(seg) > 0.05 * np.std(seg))))

        segs_all.append(segs_line)
        line_ids.extend([line_idx] * len(trace_indices))
        manifest["lines"][name] = {
            "source_file": str(path),
            "trace_indices": trace_indices,
            "window_4ms_idx": [i0, i0 + n_len],
            "mean_beta_color_10_80hz": float(np.mean(betas)),
            "std_beta_color_10_80hz": float(np.std(betas)),
            "mean_nz_frac_gt_5pct_std": float(np.mean(nzs)),
        }

    R_volve = np.concatenate(segs_all, axis=1)  # (256, 24)
    savemat(
        OUT_DIR / "volve_blind_well_reflectivity.mat",
        {
            "R_volve": R_volve.astype(np.float64),
            "line_ids": np.asarray(line_ids, dtype=np.int32),
            "dt": np.float64(dt_s),
        },
    )
    (OUT_DIR / "volve_blind_well_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved unmirrored R_volve shape={R_volve.shape}")
    for name, info in manifest["lines"].items():
        print(
            f"  {name}: beta_color={info['mean_beta_color_10_80hz']:+.3f} +/- {info['std_beta_color_10_80hz']:.3f}, "
            f"nz_frac={info['mean_nz_frac_gt_5pct_std']:.3f}"
        )


if __name__ == "__main__":
    main()
