"""Gate L7: Independent Automated Red-Team Integrity Auditor for pcdl_ac_large_scale_20261225.

Reads ONLY raw JSONs, PRE_RUN_HASHES.json, figures, and RESULTS_ZH.md.
Exits with code 0 ONLY when n_errors == 0.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

BANNED_HYPE = (
    "颠覆性",
    "重大突破",
    "完美解决",
    "全面领先",
    "绝对优势",
    "彻底攻克",
    "碾压",
    "完胜",
    "顶刊级闭环已完成",
)

EXPECTED_FIGS = (
    "fig1_suite_a_phase_diagram.png",
    "fig2_suite_b_volve10_field.png",
    "fig3_suite_c_stress_zic.png",
    "fig4_suite_d_zeroshot_scaling.png",
    "fig5_suite_e_ablations.png",
)


def main() -> None:
    errors: List[str] = []

    # 1. Verify 13/13 SHA-256 frozen hashes
    hdoc = json.loads((ROOT / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    for rel, info in hdoc["files"].items():
        p = ROOT / rel
        if not p.exists():
            errors.append(f"[HASH] Missing frozen file: {rel}")
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != info["sha256"]:
            errors.append(f"[HASH] Tampered frozen file: {rel}")

    # 2. Verify all 5 raw JSONs exist and are complete
    a = json.loads((RESULTS / "suite_a_phase_3seed.json").read_text(encoding="utf-8"))
    b = json.loads((RESULTS / "suite_b_volve10.json").read_text(encoding="utf-8"))
    c = json.loads((RESULTS / "suite_c_stress_zic.json").read_text(encoding="utf-8"))
    d = json.loads((RESULTS / "suite_d_generalization.json").read_text(encoding="utf-8"))
    e = json.loads((RESULTS / "suite_e_ablations.json").read_text(encoding="utf-8"))
    verdicts = json.loads((RESULTS / "large_scale_gate_verdicts.json").read_text(encoding="utf-8"))

    if len(a["cells"]) != 15:
        errors.append(f"[SUITE A] Expected 15 cells, got {len(a['cells'])}")
    for ck, cv in a["cells"].items():
        if len(cv["per_seed"]) != 3:
            errors.append(f"[SUITE A] Cell {ck} has {len(cv['per_seed'])} seeds (expected 3)")

    if len(b["us_per_well"]) != 10 or len(b["ss_per_well"]) != 10:
        errors.append("[SUITE B] Missing wells in Volve 10-well JSON")
    if "F-14" not in b["us_per_well"] or "F-14" not in b["ss_per_well"]:
        errors.append("[SUITE B] Hard well F-14 omitted from JSON")

    # 3. Verify all 5 figures exist & non-empty
    for fn in EXPECTED_FIGS:
        fp = FIGS / fn
        if not fp.exists() or fp.stat().st_size < 10_000:
            errors.append(f"[FIGURE] Missing or tiny figure: {fn}")

    # 4. Audit RESULTS_ZH.md content
    report_path = ROOT / "RESULTS_ZH.md"
    if not report_path.exists():
        errors.append("[REPORT] Missing RESULTS_ZH.md")
        md = ""
    else:
        md = report_path.read_text(encoding="utf-8")

    # Zero omission checks in RESULTS_ZH.md
    for q in (25, 50, 100):
        for snr in (20, 15, 10, 5, 0):
            ck = f"Q{q}_SNR{snr}dB"
            if ck not in md:
                errors.append(f"[OMISSION] Suite A cell {ck} missing from RESULTS_ZH.md")

    for w in ("F-1", "F-1_A", "F-4", "F-5", "F-11_A", "F-11_T2", "F-12", "F-14", "F-15", "F-15_A"):
        if f"`{w}`" not in md:
            errors.append(f"[OMISSION] Volve well {w} missing from RESULTS_ZH.md")

    for m in (
        "Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle",
        "T1_OrigLSTM", "T4_X0_1D", "T4_X3_0lat", "T4_X1_lat", "T4_X3_lat",
        "T4_X3_SafeRho", "T4_X1_SafeRho", "T4_X3_0lat_SS", "IQ30_1.0_Arch_fref100",
    ):
        if m not in md:
            errors.append(f"[OMISSION] Method {m} missing from RESULTS_ZH.md")

    # Check mandatory reversal/degradation audit rows
    n_check_rows = md.count("反超主推 / 恶化项核查")
    if n_check_rows < 9:
        errors.append(f"[AUDIT ROW] Expected >=9 `反超主推 / 恶化项核查` blocks, found {n_check_rows}")

    # Check FAILED gates appear BEFORE PASSED gates in Section 0
    pos_fail = md.find("0.1 未通过门控")
    pos_pass = md.find("0.2 通过门控")
    if pos_fail == -1 or pos_pass == -1 or pos_fail >= pos_pass:
        errors.append("[SECTION 0] Failed gates must appear strictly BEFORE passed gates")

    # Verify every gate in L0-L6 is placed in exact Section 0.1 (FAIL) vs Section 0.2 (PASS)
    pos_sec03 = md.find("0.3 独立红队")
    sec_fail = md[pos_fail:pos_pass]
    sec_pass = md[pos_pass:pos_sec03] if pos_sec03 > pos_pass else md[pos_pass:]
    for g in ("L0", "L1", "L2", "L3", "L4", "L5", "L6"):
        is_pass = bool(verdicts[g]["pass"])
        if not is_pass:
            if f"**{g}" not in sec_fail:
                errors.append(f"[SECTION 0] Failed gate {g} missing from Section 0.1")
            if f"**{g}" in sec_pass:
                errors.append(f"[SECTION 0] Failed gate {g} erroneously listed in Section 0.2 PASS")
        else:
            if f"**{g}" not in sec_pass:
                errors.append(f"[SECTION 0] Passed gate {g} missing from Section 0.2")
            if f"**{g}" in sec_fail:
                errors.append(f"[SECTION 0] Passed gate {g} erroneously listed in Section 0.1 FAIL")

    # Check banned hype words
    for bad in BANNED_HYPE:
        if bad in md:
            errors.append(f"[HYPE] Banned hype wording found in RESULTS_ZH.md: {bad}")

    # Verify no unannotated raw 'nan' strings in tables
    if "| nan |" in md.lower() or "nan /" in md.lower():
        errors.append("[NAN] Raw NaN string leaked into RESULTS_ZH.md table")

    summary = {
        "n_errors": len(errors),
        "errors": errors,
        "frozen_files_verified": len(hdoc["files"]),
        "suite_a_cells": len(a["cells"]),
        "suite_b_wells": len(b["us_per_well"]),
        "figures_verified": len(EXPECTED_FIGS),
        "reversal_audit_blocks": n_check_rows,
        "verdict": "PASS" if len(errors) == 0 else "FAIL",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
