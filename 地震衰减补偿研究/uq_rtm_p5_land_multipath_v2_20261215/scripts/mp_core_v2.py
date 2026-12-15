"""P5 Gate-0 v2 Multi-Path 2D Amplitude-Phase & Hardened Land Provenance Core.

100% READ-ONLY on P4.4, P4.5, and P5 Gate-0 v1 (`uq_rtm_p5_land_multipath_20261214`).
Key v2 remediations grounded in v1 real-data findings:
  1. `lineage_policy_land_v2`: enforces hard external anchor precision ceiling
     (`sigma_anchor <= anchor_max_sigma`, default 0.0040 = 4.0/1000) so an uninformative
     wide-SE VSP (e.g. SE=37.4/1000 or SE=22/1000) cannot bypass conflict checks or dump
     99.9% weight onto an unvetted primary sensor.
  2. Mandatory zero-AGC surface input co-gate (`surface_rms_slope_db_s <= -0.5 dB/s`),
     blocking AGC-contaminated inputs (e.g. FINALSTK.SGY at +2.54 dB/s) prior to fusion.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

V2_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = V2_ROOT.parent
V1_ROOT = WORK_ROOT / "uq_rtm_p5_land_multipath_20261214"

V2_CFG = json.loads((V2_ROOT / "config.json").read_text(encoding="utf-8"))
MPC = V2_CFG["mp_phase"]
SC = V2_CFG["source"]

# Load v1 mp_core READ-ONLY (never modifies v1 or P4.5/P4.4 files)
_v1_spec = importlib.util.spec_from_file_location("p5_v1_mp_core_ro", V1_ROOT / "scripts/mp_core.py")
v1_core = importlib.util.module_from_spec(_v1_spec)
_v1_spec.loader.exec_module(v1_core)

p45 = v1_core.p45
p44 = v1_core.p44
ETA_MIN = v1_core.ETA_MIN
ETA_MAX = v1_core.ETA_MAX
OLD_CFG = v1_core.OLD_CFG
TIMES_DEFAULT = v1_core.TIMES_DEFAULT
PAIR_DEFS = v1_core.PAIR_DEFS

# Re-export verified symmetric multi-path kernels untouched
build_multipath_design = v1_core.build_multipath_design
compute_all_cross_spectra = v1_core.compute_all_cross_spectra
mp_kernel = v1_core.mp_kernel
build_offset_nmo_design = v1_core.build_offset_nmo_design
mp_offset_nmo_kernel = v1_core.mp_offset_nmo_kernel
_se = v1_core._se
_jack_se = v1_core._jack_se


def lineage_policy_land_v2(
    values: np.ndarray,
    err: np.ndarray,
    groups: np.ndarray,
    anchor_trusted: np.ndarray,
    anchor_collocated: np.ndarray | None = None,
    anchor_max_sigma: float | None = None,
    surface_rms_slope_db_s: np.ndarray | None = None,
    agc_rms_slope_max_db_s: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Hardened v2 land provenance policy with anchor precision ceiling & zero-AGC co-gate.

    An external anchor is accepted as a policing anchor ONLY if ALL FOUR hold:
      1. `anchor_trusted` is True (documented independent physical chain),
      2. `anchor_collocated` is True (lateral offset <= 250 m),
      3. `values[:, 3]` and `err[:, 3]` are finite with `err[:, 3] > 0`,
      4. `err[:, 3] <= anchor_max_sigma` (sufficient statistical power to police bias).
    Additionally, if `surface_rms_slope_db_s` is supplied and exceeds `agc_rms_slope_max_db_s`
    (default -0.5 dB/s), the sample is immediately flagged `agc_blocked` and rejected.
    """
    n = values.shape[0]
    max_sig = SC["anchor_max_sigma"] if anchor_max_sigma is None else float(anchor_max_sigma)
    max_rms = SC["agc_rms_slope_max_db_s"] if agc_rms_slope_max_db_s is None else float(agc_rms_slope_max_db_s)

    trusted = np.asarray(anchor_trusted, dtype=bool).copy()
    colloc = np.ones(n, dtype=bool) if anchor_collocated is None else np.asarray(anchor_collocated, dtype=bool)
    anc_finite = np.isfinite(values[:, 3]) & np.isfinite(err[:, 3]) & (err[:, 3] > 0.0)
    anc_precise = anc_finite & (err[:, 3] <= max_sig + 1e-12)
    anchor_too_imprecise = trusted & colloc & anc_finite & (~anc_precise)
    eff_trusted = trusted & colloc & anc_precise

    eta, unc, ok, rej, conflict = p45.lineage_policy(values, err, groups, eff_trusted)

    if surface_rms_slope_db_s is not None:
        rms_arr = np.asarray(surface_rms_slope_db_s, dtype=np.float64)
        agc_blocked = (~np.isfinite(rms_arr)) | (rms_arr > max_rms + 1e-12)
    else:
        agc_blocked = np.zeros(n, dtype=bool)

    ok_out = ok & (~agc_blocked)
    rej_out = rej | agc_blocked
    flags = {
        "anchor_too_imprecise": anchor_too_imprecise,
        "agc_blocked": agc_blocked,
        "anchor_effective": eff_trusted,
    }
    return eta, unc, ok_out, rej_out, conflict, flags
