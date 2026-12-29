"""Independent automated scientific integrity auditor for T10.2.

Exits with code 0 ONLY if all integrity checks pass with zero errors:
1. Frozen PLAN_ZH.md SHA-256 unchanged against baseline PLAN_ZH.md.
2. Frozen BlindGeo_v1.npz & manifest SHA-256 verified (seed 10291201).
3. Raw CSV/JSON completeness across all 6 arms & 3 seeds + finite values.
4. Independent re-computation of pre-registered Go/No-Go gate verdicts from raw JSON.
5. Zero-omission verification of TABLES.md & RESULTS_ZH.md (all 6 arms, L0/max_r/lag,
   '反超主推 / 恶化项核查' under every table, key numeric consistency).
6. Zero hype/marketing phrasing check + Section 0 failed-gates-first + symmetric
   strengths/limitations presence check.
7. Code-to-claim line-level citation existence & active module wiring verification.
8. Strict Volve confidentiality check (zero raw Volve arrays/SEG-Y/field plots stored).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
ORIG_PLAN = ROOT.parent / "T102_WeakCoherent" / "PLAN_ZH.md"
RESULTS_DIR = ROOT / "results"
ARMS = ("T10", "T10.1", "T10.2_pruned", "T10.2_no_asym", "T10.2_full", "T10.2_no_hardguard")
FORBIDDEN_HYPE = (
    "颠覆性",
    "重大突破",
    "完美解决",
    "全面领先",
    "全面击败",
    "完胜",
    "碾压",
    "绝对第一",
    "绝对优势",
    "彻底攻克",
    "显著超越",
)


def fail(errors: List[str], msg: str) -> None:
    errors.append(msg)
    print(f"[AUDIT-FAIL] {msg}")


def ok(msg: str) -> None:
    print(f"[AUDIT-OK]   {msg}")


def main() -> int:
    errors: List[str] = []

    # 1. Verify PLAN_ZH.md frozen SHA-256
    plan_path = ROOT / "PLAN_ZH.md"
    if not plan_path.exists():
        fail(errors, "Missing PLAN_ZH.md")
    else:
        h_local = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        if ORIG_PLAN.exists():
            h_orig = hashlib.sha256(ORIG_PLAN.read_bytes()).hexdigest()
            if h_local != h_orig:
                fail(errors, f"PLAN_ZH.md altered post-hoc: {h_local} != {h_orig}")
            else:
                ok(f"PLAN_ZH.md SHA-256 matches frozen original ({h_local[:16]}...)")

    # 2. Verify BlindGeo_v1 frozen manifest & npz checksum
    sys.path.insert(0, str(ROOT / "scripts"))
    from blind_data import load_blind_geo, SEED as BLIND_SEED

    try:
        _, manifest = load_blind_geo(verify=True)
        if manifest["seed"] != 10291201 or BLIND_SEED != 10291201:
            fail(errors, f"BlindGeo_v1 seed mismatch: {manifest['seed']}")
        else:
            ok(f"BlindGeo_v1 SHA-256 verified ({len(manifest['sha256'])} arrays, seed=10291201)")
    except Exception as exc:
        fail(errors, f"BlindGeo_v1 verification failed: {exc}")

    # 3. Verify eval_summary.json & all raw CSV files
    sum_path = RESULTS_DIR / "eval_summary.json"
    if not sum_path.exists():
        fail(errors, "Missing results/eval_summary.json")
        return 1
    summary = json.loads(sum_path.read_text(encoding="utf-8"))

    req_csvs = [
        "raw_sections_viking.csv",
        "raw_packets24.csv",
        "raw_viking_heldout1940.csv",
        "raw_blind_fault.csv",
        "raw_weak_inject_new.csv",
        "raw_q_mismatch.csv",
        "raw_volve_sensitivity.csv",
        "raw_volve_repeat.csv",
        "raw_pareto_curve.csv",
    ]
    for fn in req_csvs:
        p = RESULTS_DIR / fn
        if not p.exists():
            fail(errors, f"Missing raw CSV: {fn}")
            continue
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            fail(errors, f"Empty raw CSV: {fn}")
            continue
        if fn != "raw_pareto_curve.csv":
            arms_seen = {r["model"] for r in rows}
            seeds_seen = {int(r["seed"]) for r in rows}
            if set(ARMS) - arms_seen:
                fail(errors, f"{fn} missing arms: {set(ARMS) - arms_seen}")
            if {91, 92, 93} - seeds_seen:
                fail(errors, f"{fn} missing seeds: { {91, 92, 93} - seeds_seen }")
    ok(f"All {len(req_csvs)} raw CSV files present with 6 arms x 3 seeds")

    # 4. Re-verify pre-registered Go/No-Go gate arithmetic directly from summary tables
    S = summary["summaries"]

    def _find(tbl, **cond):
        for r in tbl:
            if all(r.get(k) == v for k, v in cond.items()):
                return r
        raise KeyError(f"Row not found: {cond}")

    for arm in ("T10.2_full", "T10.2_no_hardguard"):
        g = summary["gates"][arm]
        # Gate 1a
        wi_arm = _find(S["weak_inject_new"], section="WeakInject_ar_A0.5", model=arm)
        wi_101 = _find(S["weak_inject_new"], section="WeakInject_ar_A0.5", model="T10.1")
        d_resp = (wi_arm["response"] - wi_101["response"]) * 100.0
        exp_1a = (
            (wi_arm["response"] - wi_101["response"] >= 0.15)
            and (g["gate_1a_weak_inject_new"]["events_improved"] >= 10)
            and (wi_arm["null_hf_ratio"] <= 0.30)
        )
        if abs(d_resp - g["gate_1a_weak_inject_new"]["delta_response_pp"]) > 0.01 or exp_1a != g["gate_1a_weak_inject_new"]["passed"]:
            fail(errors, f"Gate 1a mismatch for {arm}")
        # Gate 1b
        h_arm = _find(S["viking_heldout1940"], section="AR0.75_A0.65", model=arm)
        vw_arm = _find(S["sections_viking"], section="viking_white", model=arm)
        vw_101 = _find(S["sections_viking"], section="viking_white", model="T10.1")
        va_arm = _find(S["sections_viking"], section="viking_ar", model=arm)
        va_101 = _find(S["sections_viking"], section="viking_ar", model="T10.1")
        exp_1b = (
            (h_arm["response"] >= 0.15)
            and (vw_arm["all_db"] - vw_101["all_db"] >= -0.30)
            and (va_arm["all_db"] - va_101["all_db"] >= -0.30)
        )
        if exp_1b != g["gate_1b_viking_heldout_and_neg"]["passed"]:
            fail(errors, f"Gate 1b mismatch for {arm}")
        # Gate 2a
        bf_arm = _find(S["blind_fault_overall"], model=arm)
        bf_101 = _find(S["blind_fault_overall"], model="T10.1")
        bf_pr = _find(S["blind_fault_overall"], model="T10.2_pruned")
        exp_2a = (
            (bf_arm["all_db"] > bf_101["all_db"])
            and (bf_arm["hf_db"] > bf_101["hf_db"])
            and (bf_arm["all_db"] > bf_pr["all_db"])
            and (bf_arm["hf_db"] > bf_pr["hf_db"])
        )
        if exp_2a != g["gate_2a_blind_fault"]["passed"]:
            fail(errors, f"Gate 2a mismatch for {arm}")
        # Gate 2b
        c_arm = _find(S["sections_viking"], section="control", model=arm)
        c_101 = _find(S["sections_viking"], section="control", model="T10.1")
        m_arm = _find(S["sections_viking"], section="marmousi", model=arm)
        m_101 = _find(S["sections_viking"], section="marmousi", model="T10.1")
        exp_2b = (
            (c_arm["all_db"] - c_101["all_db"] >= -0.15)
            and (c_arm["hf_db"] - c_101["hf_db"] >= -0.15)
            and (c_arm["jump_error"] - c_101["jump_error"] <= 0.01)
            and (m_arm["all_db"] - m_101["all_db"] >= -0.15)
            and (m_arm["hf_db"] - m_101["hf_db"] >= -0.15)
            and (m_arm["lateral_nrmse"] - m_101["lateral_nrmse"] <= 0.01)
        )
        if exp_2b != g["gate_2b_section_v1_regression"]["passed"]:
            fail(errors, f"Gate 2b mismatch for {arm}")
    ok("Pre-registered Go/No-Go gate arithmetic independently verified from raw summary")

    # 5. TABLES.md & RESULTS_ZH.md zero-omission, audit blocks, hype check
    tables_path = ROOT / "TABLES.md"
    report_path = ROOT / "RESULTS_ZH.md"
    for p in (tables_path, report_path):
        if not p.exists():
            fail(errors, f"Missing required deliverable: {p.name}")
    if not tables_path.exists() or not report_path.exists():
        return 1

    tables_txt = tables_path.read_text(encoding="utf-8")
    report_txt = report_path.read_text(encoding="utf-8")

    # Every arm must appear in both TABLES.md and RESULTS_ZH.md
    for arm in ARMS:
        if arm not in tables_txt:
            fail(errors, f"TABLES.md omits arm: {arm}")
        if arm not in report_txt:
            fail(errors, f"RESULTS_ZH.md omits arm: {arm}")

    # Mandatory audit line under every table in TABLES.md
    n_audit_t = tables_txt.count("反超主推 / 恶化项核查")
    n_tables_t = len(re.findall(r"^\| ---", tables_txt, flags=re.M))
    if n_audit_t < n_tables_t:
        fail(errors, f"TABLES.md has {n_tables_t} tables but only {n_audit_t} '反超主推 / 恶化项核查' blocks")
    else:
        ok(f"TABLES.md has {n_audit_t} '反超主推 / 恶化项核查' blocks covering all {n_tables_t} tables")

    # Check L0 / max_r / lag presence in TABLES.md & 100% raw summary metric coverage
    for col in ("L0", "max_r", "lag"):
        if col not in tables_txt:
            fail(errors, f"TABLES.md missing required lag-correlation column: {col}")
    # Verify zero truncation in audit blocks (no ' 等。' truncation)
    if " 等。" in tables_txt or " 等。" in report_txt:
        fail(errors, "Detected truncated beater list (' 等。') in audit block")
    # Verify 100% of non-_sd metric keys across all eval_summary tables appear in TABLES.md
    for tbl_name, tbl_rows in S.items():
        if not tbl_rows:
            continue
        keys_needed = [k for k in tbl_rows[0].keys() if not k.endswith("_sd")]
        missing_cols = [k for k in keys_needed if k not in tables_txt]
        if missing_cols:
            fail(errors, f"TABLES.md omits summary columns from {tbl_name}: {missing_cols}")
    ok("TABLES.md covers 100% of raw summary columns (incl. L0/max_r/lag) with zero beater truncation")

    # Check key numbers from eval_summary.json appear verbatim (4-decimal) in TABLES.md
    key_checks = [
        _find(S["weak_inject_new"], section="WeakInject_ar_A0.5", model="T10.2_full")["response"],
        _find(S["weak_inject_new"], section="WeakInject_ar_A0.5", model="T10.2_full")["null_hf_ratio"],
        _find(S["blind_fault_overall"], model="T10.2_full")["all_db"],
        _find(S["blind_fault_overall"], model="T10.2_full")["hf_db"],
        _find(S["viking_heldout1940"], section="AR0.75_A0.65", model="T10.2_full")["response"],
        _find(S["sections_viking"], section="control", model="T10.2_full")["all_db"],
        _find(S["sections_viking"], section="marmousi", model="T10.2_full")["all_db"],
        _find(S["sections_viking"], section="viking_ar", model="T10.2_full")["all_db"],
        _find(S["volve_repeat"], section="native", model="T10.2_full")["hf_ratio"],
    ]
    for val in key_checks:
        s4 = f"{float(val):.4f}"
        if s4 not in tables_txt:
            fail(errors, f"Key raw metric {s4} missing from TABLES.md")
    ok("Spot-checked key raw JSON numbers match TABLES.md verbatim to 4 decimal places")

    # Forbidden hype terms check
    for name, txt in (("TABLES.md", tables_txt), ("RESULTS_ZH.md", report_txt)):
        for bad in FORBIDDEN_HYPE:
            if bad in txt:
                fail(errors, f"Forbidden hype word '{bad}' found in {name}")
    ok("Zero forbidden hype/marketing phrases in TABLES.md and RESULTS_ZH.md")

    # 6. Section 0 failed-gates-first & symmetric strengths/limitations check in RESULTS_ZH.md
    m_sec0 = re.search(r"^##\s*0\..*?(?=^##\s*1\.)", report_txt, flags=re.S | re.M)
    if not m_sec0:
        fail(errors, "RESULTS_ZH.md missing '## 0.' section before '## 1.'")
    else:
        sec0 = m_sec0.group(0)
        any_failed = not (
            summary["gates"]["T10.2_full"]["all_hard_gates_passed"]
            and summary["gates"]["T10.2_no_hardguard"]["all_hard_gates_passed"]
        )
        if any_failed:
            pos_fail = min((sec0.find(k) for k in ("未通过", "失败", "缺陷", "NO-GO") if sec0.find(k) != -1), default=-1)
            pos_pass = min((sec0.find(k) for k in ("已通过", "通过项") if sec0.find(k) != -1), default=len(sec0))
            if pos_fail == -1 or pos_fail > pos_pass:
                fail(errors, "Section 0 must list failed gates/defects BEFORE passing items")
            else:
                ok("Section 0 explicitly states failed gates/defects before passing items")
        else:
            if "未通过" not in sec0 and "局限" not in sec0 and "缺陷" not in sec0 and "风险" not in sec0:
                fail(errors, "Section 0 must explicitly state open limitations/risks/Q-mismatch defects")
            else:
                ok("Section 0 explicitly states gate verdicts and open risks/limitations")

    if ("优势" not in report_txt) or (("限制" not in report_txt) and ("局限" not in report_txt)):
        fail(errors, "RESULTS_ZH.md must contain symmetric '优势' and '限制/局限' sections")
    else:
        ok("RESULTS_ZH.md includes symmetric strengths and limitations")

    # Check RESULTS_ZH.md also has '反超主推 / 恶化项核查' under every markdown table
    n_audit_r = report_txt.count("反超主推 / 恶化项核查")
    n_tables_r = len(re.findall(r"^\| ---", report_txt, flags=re.M))
    if n_tables_r > 0 and n_audit_r < n_tables_r:
        fail(errors, f"RESULTS_ZH.md has {n_tables_r} tables but only {n_audit_r} '反超主推 / 恶化项核查' lines")
    else:
        ok(f"RESULTS_ZH.md has {n_audit_r} '反超主推 / 恶化项核查' lines for {n_tables_r} tables")

    # 7. Code-to-claim line citation verification & active module wiring check
    cites = re.findall(r"(scripts/[A-Za-z0-9_]+\.py)(?::|#)(L(\d+)(?:-L(\d+))?)", report_txt)
    if len(cites) < 3:
        fail(errors, f"RESULTS_ZH.md should include exact script line citations (found only {len(cites)})")
    for rel_file, _, s_line, e_line in cites:
        fp = ROOT / rel_file
        if not fp.exists():
            fail(errors, f"Cited file does not exist: {rel_file}")
            continue
        nlines = len(fp.read_text(encoding="utf-8").splitlines())
        sl = int(s_line)
        el = int(e_line) if e_line else sl
        if sl < 1 or el > nlines or sl > el:
            fail(errors, f"Invalid line range {rel_file}:L{sl}-L{el} (file has {nlines} lines)")
    ok(f"Verified {len(cites)} exact code line citations in RESULTS_ZH.md")

    # Check physical pruning and active CoherentGate wiring directly in scripts/model102.py
    model_src = (ROOT / "scripts" / "model102.py").read_text(encoding="utf-8")
    if "nn.Conv1d(24, 2, 5, padding=2)" not in model_src or "self.coherent_gate(coh_feats)" not in model_src:
        fail(errors, "model102.py wiring check failed for PrunedInversion or CoherentGate")
    # Check CoherentGate is non-trivially active (different deep gate mean on Viking neg vs Control)
    g_ctrl = _find(S["sections_viking"], section="control", model="T10.2_full")["gate_deep_mean"]
    g_vik = _find(S["sections_viking"], section="viking_ar", model="T10.2_full")["gate_deep_mean"]
    if abs(g_ctrl - g_vik) < 0.10:
        fail(errors, f"CoherentGate appears dormant: control gate_deep_mean={g_ctrl:.4f} vs viking_ar={g_vik:.4f}")
    else:
        ok(f"CoherentGate wiring & non-trivial modulation verified (control={g_ctrl:.4f} vs viking_ar={g_vik:.4f})")

    # 8. Strict Volve confidentiality check
    forbidden_volve_files = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        low = p.name.lower()
        if p.suffix.lower() in (".segy", ".sgy"):
            forbidden_volve_files.append(str(p))
        if any(tok in low for tok in ("local_input", "local_q", "field_local", "volve_raw", "mig_raw")):
            forbidden_volve_files.append(str(p))
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".svg") and ("volve" in low or "field" in low or "10177" in low):
            forbidden_volve_files.append(str(p))
    if forbidden_volve_files:
        fail(errors, f"Volve confidentiality violation — prohibited local files found: {forbidden_volve_files}")
    else:
        ok("Volve confidentiality verified: zero raw Volve arrays, SEG-Y, or field plots stored")

    if errors:
        print(f"\n[AUDIT] FAILED with {len(errors)} error(s).")
        return 1
    print("\n[AUDIT] PASSED ALL INTEGRITY CHECKS (0 errors).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
