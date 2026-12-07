"""Read-only extraction of real Volve seismic probe windows for T5_Volve_Field_Probe.

Sources (100% read-only, zero modification):
  1. D:\\ChatGPT\\研究\\地震衰减补偿研究\\specslope_q_volve_20261028\\cache\\inputs\\
     field_vsp_volve_f11_20261026\\inputs\\posthoc_curtain.mat (99 post-stack traces along F-11, 1.2-3.0 s)
  2. c:\\Users\\qq175\\Downloads\\研究\\volve_avo_p0_redesign_20261202\\data\\raw\\seismic\\
     ST0202R08_regional_transect_64cmp.segy (64 CMPs, near-offset |offset|<=1000 m stack, 0-4.5 s)
  3. c:\\Users\\qq175\\Downloads\\研究\\volve_avo_p0_redesign_20261202\\data\\raw\\vsp\\
     15_9_F_11A_vsp_q_measured.csv (for reference harmonic effective Q comparison ONLY; zero fitting)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import segyio
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data"

CURTAIN_PATH = Path(
    r"D:\ChatGPT\研究\地震衰减补偿研究\specslope_q_volve_20261028\cache\inputs"
    r"\field_vsp_volve_f11_20261026\inputs\posthoc_curtain.mat"
)
SEGY_PATH = Path(
    r"c:\Users\qq175\Downloads\研究\volve_avo_p0_redesign_20261202\data\raw\seismic"
    r"\ST0202R08_regional_transect_64cmp.segy"
)
VSP_CSV_PATH = Path(
    r"c:\Users\qq175\Downloads\研究\volve_avo_p0_redesign_20261202\data\raw\vsp"
    r"\15_9_F_11A_vsp_q_measured.csv"
)

N_LEN = 256
DT_S = 0.004
M_BLOCK = 8


def harmonic_q_vsp(t0: float, t1: float, t_vsp: np.ndarray, q_vsp: np.ndarray) -> float:
    tg = np.linspace(t0, t1, 1001)
    qg = np.interp(tg, t_vsp, q_vsp)
    inv_q_mean = float(np.mean(1.0 / qg))
    return 1.0 / inv_q_mean


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load VSP measured Q profile strictly for exploratory cross-reference metadata
    tv, qv = [], []
    with VSP_CSV_PATH.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tv.append(float(row["twt_s"]))
            qv.append(float(row["q_vsp"]))
    t_vsp = np.asarray(tv, dtype=np.float64)
    q_vsp = np.asarray(qv, dtype=np.float64)

    # 1) F-11 post-stack curtain: (451, 99), tw = 1.20 .. 3.00 s, dt = 4 ms
    curt = loadmat(CURTAIN_PATH, simplify_cells=True)
    tw_c = np.asarray(curt["tw"], dtype=np.float64).ravel()
    D_c = np.asarray(curt["D"], dtype=np.float64)  # (451, 99)
    n_blk_c = D_c.shape[1] // M_BLOCK  # 12 non-overlapping blocks of 8 traces

    i_c1 = int(np.argmin(np.abs(tw_c - 1.20)))  # 1.200 .. 2.220 s
    i_c2 = int(np.argmin(np.abs(tw_c - 1.80)))  # 1.800 .. 2.820 s
    T5a = np.stack(
        [D_c[i_c1 : i_c1 + N_LEN, b * M_BLOCK : (b + 1) * M_BLOCK] for b in range(n_blk_c)],
        axis=0,
    )
    T5b = np.stack(
        [D_c[i_c2 : i_c2 + N_LEN, b * M_BLOCK : (b + 1) * M_BLOCK] for b in range(n_blk_c)],
        axis=0,
    )

    # 2) ST0202R08 64-CMP regional transect near-offset stack (|offset| <= 1000 m)
    with segyio.open(str(SEGY_PATH), ignore_geometry=True) as f:
        t_s = np.asarray(f.samples, dtype=np.float64) / 1000.0
        offs = np.array([f.header[i][segyio.TraceField.offset] for i in range(f.tracecount)])
        ils = np.array([f.header[i][segyio.TraceField.INLINE_3D] for i in range(f.tracecount)])
        xls = np.array([f.header[i][segyio.TraceField.CROSSLINE_3D] for i in range(f.tracecount)])
        cmps = sorted(set(zip(ils.tolist(), xls.tolist())))
        stk_cols = []
        for il, xl in cmps:
            idx = np.where((ils == il) & (xls == xl) & (np.abs(offs) <= 1000))[0]
            trs = np.stack([np.asarray(f.trace[int(k)], dtype=np.float64) for k in idx], axis=1)
            stk_cols.append(np.mean(trs, axis=1))
        S_near = np.stack(stk_cols, axis=1)  # (1126, 64)

    n_blk_s = S_near.shape[1] // M_BLOCK  # 8 non-overlapping blocks (2 per inline)
    i_s1 = int(np.argmin(np.abs(t_s - 1.20)))
    i_s2 = int(np.argmin(np.abs(t_s - 1.80)))
    T5c = np.stack(
        [S_near[i_s1 : i_s1 + N_LEN, b * M_BLOCK : (b + 1) * M_BLOCK] for b in range(n_blk_s)],
        axis=0,
    )
    T5d = np.stack(
        [S_near[i_s2 : i_s2 + N_LEN, b * M_BLOCK : (b + 1) * M_BLOCK] for b in range(n_blk_s)],
        axis=0,
    )

    out_npz = OUT_DIR / "volve_field_probe_cache.npz"
    np.savez_compressed(
        out_npz,
        T5a_Curtain_F11_1p2_2p22s=T5a,
        T5b_Curtain_F11_1p8_2p82s=T5b,
        T5c_ST0202_NearStack_1p2_2p22s=T5c,
        T5d_ST0202_NearStack_1p8_2p82s=T5d,
        dt_s=np.array(DT_S),
    )

    manifest = {
        "note": "Read-only exploratory real Volve seismic probe blocks (ZERO training leakage; NOT ground-truth scored).",
        "block_size_M": M_BLOCK,
        "n_samples": N_LEN,
        "dt_s": DT_S,
        "probes": {
            "T5a_Curtain_F11_1p2_2p22s": {
                "source": str(CURTAIN_PATH),
                "twt_range_s": [float(tw_c[i_c1]), float(tw_c[i_c1 + N_LEN - 1])],
                "n_blocks": int(n_blk_c),
                "vsp_harmonic_q_ref": harmonic_q_vsp(1.20, 2.22, t_vsp, q_vsp),
                "vsp_eta_ref": 1000.0 / harmonic_q_vsp(1.20, 2.22, t_vsp, q_vsp),
                "prior_ref_note": "VSP F-11A measured: 78.5 (0-2.03s), 135.2 (2.05-3.50s); provisional 42-45 (<2.3s)",
            },
            "T5b_Curtain_F11_1p8_2p82s": {
                "source": str(CURTAIN_PATH),
                "twt_range_s": [float(tw_c[i_c2]), float(tw_c[i_c2 + N_LEN - 1])],
                "n_blocks": int(n_blk_c),
                "vsp_harmonic_q_ref": harmonic_q_vsp(1.80, 2.82, t_vsp, q_vsp),
                "vsp_eta_ref": 1000.0 / harmonic_q_vsp(1.80, 2.82, t_vsp, q_vsp),
                "prior_ref_note": "VSP F-11A measured: 78.5 (<2.03s) / 135.2 (>2.05s); provisional 42/140/65",
            },
            "T5c_ST0202_NearStack_1p2_2p22s": {
                "source": str(SEGY_PATH),
                "offset_filter": "|offset| <= 1000 m",
                "twt_range_s": [float(t_s[i_s1]), float(t_s[i_s1 + N_LEN - 1])],
                "n_blocks": int(n_blk_s),
                "vsp_harmonic_q_ref": harmonic_q_vsp(1.20, 2.22, t_vsp, q_vsp),
                "vsp_eta_ref": 1000.0 / harmonic_q_vsp(1.20, 2.22, t_vsp, q_vsp),
                "prior_ref_note": "Compare also vs prior 64-CMP CW-BOSR Rev2: 64.6 (F-11A vel) / 90.1 (F-1A vel), A2-EB 79.2 / 120.0",
            },
            "T5d_ST0202_NearStack_1p8_2p82s": {
                "source": str(SEGY_PATH),
                "offset_filter": "|offset| <= 1000 m",
                "twt_range_s": [float(t_s[i_s2]), float(t_s[i_s2 + N_LEN - 1])],
                "n_blocks": int(n_blk_s),
                "vsp_harmonic_q_ref": harmonic_q_vsp(1.80, 2.82, t_vsp, q_vsp),
                "vsp_eta_ref": 1000.0 / harmonic_q_vsp(1.80, 2.82, t_vsp, q_vsp),
                "prior_ref_note": "PrSDM time gathers (residual 30-55 Hz migration stretch noted in prior report)",
            },
        },
    }
    (OUT_DIR / "volve_field_probe_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Prepared Volve field probe cache:")
    for k, v in manifest["probes"].items():
        print(f"  {k}: n_blocks={v['n_blocks']}, twt={v['twt_range_s']}, Q_vsp_harm={v['vsp_harmonic_q_ref']:.1f}")


if __name__ == "__main__":
    main()
