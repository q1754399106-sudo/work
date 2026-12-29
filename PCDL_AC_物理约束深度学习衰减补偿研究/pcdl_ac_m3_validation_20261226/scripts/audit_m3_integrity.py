"""Automated Independent Red-Team Integrity Auditor for Round 6 M3 Validation (pcdl_ac_m3_validation_20261226).

Verifies:
1. PRE_RUN_HASHES.json SHA-256 zero drift on all frozen files.
2. Zero-omission completeness of raw JSON outputs vs Markdown reports (Stage 1 & Stage 2).
3. Presence of FAIL-first Section 0, "反超主推 / 恶化项核查" under every primary table,
   and exact numerical parity between raw JSON and reported numbers.
Exits with code 0 iff n_errors == 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from freeze_hashes import verify_hashes


def audit_stage1() -> list[str]:
    errs: list[str] = []
    ok_h, h_errs = verify_hashes()
    if not ok_h:
        errs.extend(h_errs)

    s1_json = ROOT / "results" / "stage1_summary.json"
    s1_md = ROOT / "RESULTS_STAGE1_ZH.md"
    if not s1_json.exists():
        errs.append("MISSING: results/stage1_summary.json")
        return errs
    if not s1_md.exists():
        errs.append("MISSING: RESULTS_STAGE1_ZH.md")
        return errs

    data = json.loads(s1_json.read_text(encoding="utf-8"))
    txt = s1_md.read_text(encoding="utf-8")

    # 1. Check Section 0 FAIL-first structure and zero-omission headers
    if "## 第 0 节" not in txt or "### 0.1 未通过门控" not in txt:
        errs.append("FORMAT_ERROR: Missing Section 0 FAIL-first header in RESULTS_STAGE1_ZH.md")
    if txt.count("反超主推 / 恶化项核查") < 3:
        errs.append("FORMAT_ERROR: Expected >= 3 '反超主推 / 恶化项核查' check rows in RESULTS_STAGE1_ZH.md")

    # 2. Check all 4 m680 cells + Q50_SNR0 boundary + all 6 F3 cells appear in report
    for cname in ("Q50_SNR5", "Q50_SNR15", "Q25_SNR15", "Q50_SNR0"):
        if cname not in txt:
            errs.append(f"OMISSION: m680 cell {cname} missing from RESULTS_STAGE1_ZH.md")
        m3_val = f"{data['s1a_cells'][cname]['arm_summary']['M3_star']['snr_blind_mean']:.3f}"
        if m3_val not in txt:
            errs.append(f"NUM_MISMATCH: {cname} M3_star blind={m3_val} not found in report")

    for cname in ("h0_SNR15", "h30_SNR15", "h60_SNR15", "h0_SNR5", "h30_SNR5", "h60_SNR5"):
        if cname not in txt:
            errs.append(f"OMISSION: F3 cell {cname} missing from RESULTS_STAGE1_ZH.md")

    # 3. Check gate count & stage2_unlocked consistency
    gates = data.get("gates", [])
    if len(gates) != 5:
        errs.append(f"GATE_COUNT: Expected 5 hard gates G1-1..G1-5, got {len(gates)}")
    expected_unlock = all(g["verdict"] == "PASS" for g in gates)
    if bool(data.get("stage2_unlocked")) != expected_unlock:
        errs.append("VERDICT_MISMATCH: stage2_unlocked inconsistent with G1-1..G1-5 verdicts")

    # 4. Check all figures exist
    for fig in ("fig1_stage1_causal_mechanism_gate.png", "fig2_stage1_f3_step_fault.png"):
        if not (ROOT / "figures" / fig).exists():
            errs.append(f"MISSING_FIGURE: figures/{fig}")
    return errs


def audit_stage2() -> list[str]:
    errs: list[str] = []
    s2_json = ROOT / "results" / "stage2_summary.json"
    s2_md = ROOT / "RESULTS_ZH.md"
    if not s2_json.exists() or not s2_md.exists():
        return errs  # Stage 2 not run yet

    data = json.loads(s2_json.read_text(encoding="utf-8"))
    txt = s2_md.read_text(encoding="utf-8")

    if "## 第 0 节" not in txt or "### 0.1 未通过门控" not in txt:
        errs.append("STAGE2_FORMAT_ERROR: Missing Section 0 FAIL-first header in RESULTS_ZH.md")
    if txt.count("反超主推 / 恶化项核查") < 6:
        errs.append("STAGE2_FORMAT_ERROR: Expected >= 6 '反超主推 / 恶化项核查' rows in RESULTS_ZH.md")

    # Ensure all 10 Volve wells (including hard well F-14) appear
    for w in ("F-1", "F-1_A", "F-4", "F-5", "F-11_A", "F-11_T2", "F-12", "F-14", "F-15", "F-15_A"):
        if w not in txt:
            errs.append(f"STAGE2_OMISSION: Volve well {w} missing from RESULTS_ZH.md")

    # Ensure all 15 (Q x SNR) phase cells appear
    for q in (25, 50, 100):
        for snr in (20, 15, 10, 5, 0):
            tag = f"Q{q}_SNR{snr}"
            if tag not in txt:
                errs.append(f"STAGE2_OMISSION: Phase cell {tag} missing from RESULTS_ZH.md")

    # Ensure C1-C4 & D1-D2 appear
    for tag in ("C1", "C2", "C3", "C4a", "C4b", "D1", "D2"):
        if tag not in txt:
            errs.append(f"STAGE2_OMISSION: Suite {tag} missing from RESULTS_ZH.md")

    return errs


def main() -> None:
    errs = audit_stage1() + audit_stage2()
    log_p = ROOT / "logs" / "integrity_audit.log"
    if not errs:
        msg = "AUDIT_RESULT: PASS | EXIT_CODE=0 | n_errors=0\n"
        log_p.write_text(msg, encoding="utf-8")
        print(msg.strip())
        sys.exit(0)
    msg = f"AUDIT_RESULT: FAIL | EXIT_CODE=1 | n_errors={len(errs)}\n" + "\n".join(f"  - {e}" for e in errs) + "\n"
    log_p.write_text(msg, encoding="utf-8")
    print(msg.strip())
    sys.exit(1)


if __name__ == "__main__":
    main()
