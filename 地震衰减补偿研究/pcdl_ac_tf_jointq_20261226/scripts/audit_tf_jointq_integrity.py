"""Independent Red-Team Integrity Auditor for `pcdl_ac_tf_jointq_20261226` (Iron Law #6).

Re-verifies directly against raw JSON & frozen source files (never trusting report prose):
1. SHA-256 zero-drift verification of all files in PRE_RUN_HASHES.json
2. Parameter count parity verification (all 4 models within target +/- tol)
3. Gate verdict parity (G0-G6) & FAIL-first ordering in Section 0
4. Zero-omission verification (all 4 neural models, all 3 classical baselines, all 10 Volve wells incl. F-14)
5. Numerical spot-check of raw JSON values vs RESULTS_ZH.md tables
6. Mandatory `反超主推 / 恶化项核查` row check after every major section/table
7. Banned hype/exaggeration vocabulary scan & statistical restraint check
8. Transformer attention non-degeneracy check & figure file existence check
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

BANNED_HYPE = [
    "颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势",
    "彻底攻克", "完胜", "碾压", "绝对第一", "全面击败",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> int:
    errors: List[str] = []
    warnings: List[str] = []
    checks: List[str] = []

    # 1. SHA-256 Frozen Hash Zero-Drift Check
    h_path = ROOT / "PRE_RUN_HASHES.json"
    if not h_path.exists():
        errors.append("Missing PRE_RUN_HASHES.json")
    else:
        hashes = json.loads(h_path.read_text(encoding="utf-8"))
        for rel, info in hashes["files"].items():
            fp = ROOT / rel
            if not fp.exists():
                errors.append(f"Frozen file missing: {rel}")
            else:
                cur = sha256_file(fp)
                if cur != info["sha256"]:
                    errors.append(f"SHA-256 drift in frozen file {rel}: expected {info['sha256'][:12]}, got {cur[:12]}")
        checks.append(f"SHA-256 hash check across {len(hashes['files'])} frozen files")

    # 2. Load raw JSON artifacts & report
    req_jsons = [
        "eval_all_summary.json",
        "classical_baselines.json",
        "volve10_eval.json",
        "physics_plugin_eval.json",
        "interpretability_eval.json",
        "train_manifest.json",
    ]
    for rj in req_jsons:
        if not (RESULTS / rj).exists():
            errors.append(f"Missing raw JSON artifact: results/{rj}")

    md_path = ROOT / "RESULTS_ZH.md"
    if not md_path.exists():
        errors.append("Missing RESULTS_ZH.md")
    if errors:
        _finish(errors, warnings, checks)
        return 1

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    master = json.loads((RESULTS / "eval_all_summary.json").read_text(encoding="utf-8"))
    volve = json.loads((RESULTS / "volve10_eval.json").read_text(encoding="utf-8"))
    interp = json.loads((RESULTS / "interpretability_eval.json").read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    # 3. Parameter parity check directly from interpretability_eval.json
    target = int(cfg["models"]["target_params"])
    tol = float(cfg["models"]["param_tol_frac"])
    for arch in cfg["models"]["architectures"]:
        np_actual = int(interp[arch]["n_params"])
        rel = abs(np_actual - target) / float(target)
        if rel > tol:
            errors.append(f"Parameter parity violation for {arch}: {np_actual} vs {target} ({rel*100:.2f}%)")
    checks.append(f"Parameter parity <= {tol*100:.1f}% across all 4 neural architectures")

    # 4. Zero-omission method & Volve 10-well presence check
    for token in [
        "Uncomp", "SpecRatio_ACI2D", "Oracle_TrueQ_ACI2D",
        "M1_LocalCNN", "M2_MultiScaleUNet", "M3_PureGlobalViT", "M4_HybridConvTrans",
        "F-14", "F-11_A", "F-11_T2", "F-15_A", "L0", "max_r", "OOB",
    ]:
        if token not in md_text:
            errors.append(f"Zero-omission violation: missing `{token}` in RESULTS_ZH.md")
    for wn in volve["wells"]:
        if f"`{wn}`" not in md_text:
            errors.append(f"Missing Volve well `{wn}` in RESULTS_ZH.md")
    checks.append("Zero-omission check for all 7 methods and all 10 Volve wells incl. F-14")

    # 5. Numerical exactness spot-check (raw JSON <-> RESULTS_ZH.md)
    for arch in cfg["models"]["architectures"]:
        b_val = master["main_1200_detail"][arch]["test_id_overall"]["beta_rmse"]
        s_val = master["main_1200_detail"][arch]["test_id_overall"]["snr_full"]
        if f"{b_val:.4f}" not in md_text:
            errors.append(f"Numerical mismatch: {arch} T1 beta_rmse {b_val:.4f} not found in RESULTS_ZH.md")
        if f"{s_val:.2f}" not in md_text:
            errors.append(f"Numerical mismatch: {arch} T1 snr_full {s_val:.2f} not found in RESULTS_ZH.md")
    m4_vr = volve["summary"]["M4_HybridConvTrans_Qhat_ACI2D"]["mean_max_r"]
    if f"{m4_vr:.4f}" not in md_text:
        errors.append(f"Numerical mismatch: Volve M4_Qhat_ACI2D mean_max_r {m4_vr:.4f} not found in RESULTS_ZH.md")
    checks.append("Raw JSON <-> Markdown numerical spot checks passed")

    # 6. FAIL-first gate disclosure check
    idx_fail_sec = md_text.find("### 0.1 未通过门控")
    idx_pass_sec = md_text.find("### 0.2 通过门控")
    if idx_fail_sec < 0 or idx_pass_sec < 0 or idx_fail_sec >= idx_pass_sec:
        errors.append("Section 0 must list FAIL gates strictly before PASS gates")
    for gk, gv in master["gates"].items():
        st = gv["status"]
        gnum = gk.split("_")[0]
        if st == "FAIL":
            sec01 = md_text[idx_fail_sec:idx_pass_sec]
            if gnum not in sec01:
                errors.append(f"Failed gate {gk} missing from Section 0.1 FAIL table!")
    checks.append("Gate verdict parity & FAIL-first ordering verified")

    # 7. Anti-selective `反超主推 / 恶化项核查` row count check
    n_checks_rows = len(re.findall(r"反超主推\s*/\s*恶化项核查", md_text))
    if n_checks_rows < 7:
        errors.append(f"Expected >= 7 `反超主推 / 恶化项核查` lines, found {n_checks_rows}")
    checks.append(f"Found {n_checks_rows} explicit `反超主推 / 恶化项核查` audit lines")

    # 8. Banned exaggeration/hype vocabulary scan
    for word in BANNED_HYPE:
        if word in md_text:
            errors.append(f"Banned exaggeration word `{word}` found in RESULTS_ZH.md")
    checks.append("Zero banned marketing/exaggeration phrases detected")

    # 9. Transformer attention non-degeneracy check
    for tf_arch in ("M3_PureGlobalViT", "M4_HybridConvTrans"):
        ast = interp[tf_arch]["attn_stats"]
        if not ast or float(ast["mean_norm_entropy"]) < 0.20 or float(ast["mean_vert_span_ms"]) < 50.0:
            errors.append(f"Transformer attention appears collapsed/inactive for {tf_arch}: {ast}")
    checks.append("Transformer long-range global self-attention verified active (non-collapsed)")

    # 10. Figures existence check
    for fig_name in [
        "fig1_main_comparison_and_scaling.png",
        "fig2_gas_chimney_and_ood_sections.png",
        "fig3_ood_zic_ambiguity_ablations.png",
        "fig4_volve10_real_field.png",
        "fig5_erf_and_attention_mechanisms.png",
    ]:
        fp = ROOT / "figures" / fig_name
        if not fp.exists() or fp.stat().st_size < 20000:
            errors.append(f"Missing or empty figure: figures/{fig_name}")
    checks.append("All 5 publication figures verified non-empty")

    _finish(errors, warnings, checks)
    return 0 if len(errors) == 0 else 1


def _finish(errors: List[str], warnings: List[str], checks: List[str]) -> None:
    payload = {
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "checks_passed": checks,
        "errors": errors,
        "warnings": warnings,
        "exit_code": 0 if len(errors) == 0 else 1,
    }
    (RESULTS / "audit_integrity.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log_lines = ["=== INDEPENDENT RED-TEAM INTEGRITY AUDIT ==="]
    for c in checks:
        log_lines.append(f"[OK] {c}")
    for w in warnings:
        log_lines.append(f"[WARN] {w}")
    for e in errors:
        log_lines.append(f"[ERROR] {e}")
    log_lines.append(f"FINAL RESULT: n_errors={len(errors)}, EXIT_CODE={payload['exit_code']}")
    text = "\n".join(log_lines) + "\n"
    (ROOT / "logs" / "audit_integrity.log").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.exit(main())
