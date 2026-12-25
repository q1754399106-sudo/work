"""Independent Automated Red-Team Integrity Auditor for Round 5 (F0 + G0).

Reads ONLY raw JSONs (`batch_F0_summary.json`, `batch_G0_summary.json`, `PRE_RUN_HASHES.json`,
individual run JSONs), figures, and `RESULTS_ZH.md`.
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
    "全面击败",
    "绝对第一",
    "顶刊级闭环已完成",
)

EXPECTED_FIGS = (
    "fig1_f0_adaptive_vs_baseline.png",
    "fig2_g0_factorial_8arm_and_interactions.png",
    "fig3_g0_multiband_and_efficiency.png",
    "fig4_seismic_sections_f0_g0.png",
    "fig5_seismic_sections_15dB.png",
)


def main() -> None:
    errors: List[str] = []

    # 1. Verify ALL frozen SHA-256 hashes (zero drift)
    hpath = ROOT / "PRE_RUN_HASHES.json"
    if not hpath.exists():
        errors.append("[HASH] Missing PRE_RUN_HASHES.json")
        hdoc = {"files": {}}
    else:
        hdoc = json.loads(hpath.read_text(encoding="utf-8"))
        for rel, info in hdoc["files"].items():
            p = ROOT / rel
            if not p.exists():
                errors.append(f"[HASH] Missing frozen file: {rel}")
                continue
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != info["sha256"]:
                errors.append(f"[HASH] Tampered frozen file: {rel}")

    # 2. Verify F0 (18 runs) and G0 (48 entries = 12 reused + 36 trained) raw JSON completeness
    f0_path = RESULTS / "batch_F0_summary.json"
    g0_path = RESULTS / "batch_G0_summary.json"
    if not f0_path.exists():
        errors.append("[F0] Missing batch_F0_summary.json")
        f0 = {"runs": {}, "parity_checks": {}, "f0_progression_gate": {}}
    else:
        f0 = json.loads(f0_path.read_text(encoding="utf-8"))
        if len(f0.get("runs", {})) != 18:
            errors.append(f"[F0] Expected 18 runs, got {len(f0.get('runs', {}))}")
        for rid, rec in f0.get("runs", {}).items():
            if rec.get("status") != "ok":
                errors.append(f"[F0] Run {rid} failed status={rec.get('status')}")
            if float(rec.get("diagnostics", {}).get("max_rebal_rel_err", 1.0)) > 1e-5:
                errors.append(f"[F0] Run {rid} rebalancing relative error > 1e-5")

    if not g0_path.exists():
        errors.append("[G0] Missing batch_G0_summary.json")
        g0 = {"runs": {}, "parity_checks": {}, "g0_factorial": {}}
    else:
        g0 = json.loads(g0_path.read_text(encoding="utf-8"))
        if len(g0.get("runs", {})) != 48:
            errors.append(f"[G0] Expected 48 entries (6 pairs x 8 arms), got {len(g0.get('runs', {}))}")
        if int(g0.get("reused_count", 0)) != 12 or int(g0.get("trained_count", 0)) != 36:
            errors.append(
                f"[G0] Expected reused=12 & trained=36, got reused={g0.get('reused_count')}, trained={g0.get('trained_count')}"
            )
        for rid, rec in g0.get("runs", {}).items():
            if rec.get("status") != "ok":
                errors.append(f"[G0] Run {rid} failed status={rec.get('status')}")

    # 3. Verify all figures exist & non-empty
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

    # Zero-omission checks: all F0 & G0 arms, all 3 seeds, both SNRs, baselines
    for token in (
        "Uncomp",
        "ACI_2D_Dip_Tw_Unsup",
        "B1",
        "A1",
        "R1",
        "M0",
        "M1",
        "M2",
        "M3",
        "M4",
        "M5",
        "M6",
        "M7",
        "20261224",
        "20261225",
        "20261226",
        "15 dB",
        "5 dB",
        "未验证",
    ):
        if token not in md:
            errors.append(f"[OMISSION] Required token '{token}' missing from RESULTS_ZH.md")

    # Check Section 0 failure-first ordering
    pos_fail = md.find("0.1 未通过门控")
    pos_pass = md.find("0.2 通过门控")
    if pos_fail == -1 or pos_pass == -1 or pos_fail >= pos_pass:
        errors.append("[SECTION 0] Section '0.1 未通过门控' must appear strictly BEFORE '0.2 通过门控'")

    # Check mandatory reversal/degradation audit blocks
    n_check_rows = md.count("反超主推 / 恶化项核查")
    if n_check_rows < 5:
        errors.append(f"[AUDIT ROW] Expected >=5 `反超主推 / 恶化项核查` blocks, found {n_check_rows}")

    # Check banned hype words
    for bad in BANNED_HYPE:
        if bad in md:
            errors.append(f"[HYPE] Banned hype wording found in RESULTS_ZH.md: {bad}")

    # Check no raw unannotated NaN in tables
    if "| nan |" in md.lower() or "nan /" in md.lower():
        errors.append("[NAN] Raw NaN string leaked into RESULTS_ZH.md table")

    summary = {
        "n_errors": len(errors),
        "errors": errors,
        "frozen_files_verified": len(hdoc.get("files", {})),
        "f0_runs": len(f0.get("runs", {})),
        "g0_entries": len(g0.get("runs", {})),
        "figures_verified": len(EXPECTED_FIGS),
        "reversal_audit_blocks": n_check_rows,
        "verdict": "PASS" if len(errors) == 0 else "FAIL",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
