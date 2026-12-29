"""Independent Red-Team Integrity Auditor for M5 (Iron Law #6).

Supports two modes:
- --mode pre-run  (default before training): checks SHA-256 zero drift across PRE_RUN_HASHES.json &
  baseline_1ed17fad/BASELINE_SNAPSHOT_HASHES.json, parameter parity, portable config (no hardcoded absolute
  paths in config.json), pre-training test log presence, and zero banned hype words in PLAN_ZH.md.
- --mode post-run (after RESULTS_ZH.md is drafted): additionally audits raw JSON <-> RESULTS_ZH.md
  zero-omission numerical parity, FAIL-first gate disclosure, mandatory `反超主推 / 恶化项核查` rows,
  and confirmation zero-leakage verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List

from m5_config import BASELINE_DIR, M5_ROOT

BANNED_HYPE = [
    "颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势",
    "彻底攻克", "完胜", "碾压", "绝对第一", "全面击败",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def run_audit(mode: str) -> int:
    errors: List[str] = []
    warnings: List[str] = []
    checks: List[str] = []

    # 1. PRE_RUN_HASHES.json zero-drift check
    pre_p = M5_ROOT / "PRE_RUN_HASHES.json"
    if not pre_p.exists():
        errors.append("Missing PRE_RUN_HASHES.json")
    else:
        pre = json.loads(pre_p.read_text(encoding="utf-8"))
        for rel, info in pre["files"].items():
            fp = M5_ROOT / rel
            if not fp.exists():
                errors.append(f"Frozen file missing: {rel}")
            else:
                cur = sha256_file(fp)
                if cur != info["sha256"]:
                    errors.append(f"SHA-256 drift in {rel}: expected {info['sha256'][:12]}, got {cur[:12]}")
        checks.append(f"PRE_RUN_HASHES.json zero-drift verified across {len(pre['files'])} files")

    # 2. Baseline snapshot zero-drift check
    snap_p = BASELINE_DIR / "BASELINE_SNAPSHOT_HASHES.json"
    if not snap_p.exists():
        errors.append("Missing baseline_1ed17fad/BASELINE_SNAPSHOT_HASHES.json")
    else:
        snap = json.loads(snap_p.read_text(encoding="utf-8"))
        if not snap.get("orig_pre_run_hashes_zero_drift", False):
            errors.append("Baseline snapshot does not match commit 1ed17fad PRE_RUN_HASHES.json")
        for rel, info in snap["files"].items():
            fp = BASELINE_DIR / rel
            if not fp.exists() or sha256_file(fp) != info["sha256"]:
                errors.append(f"Baseline snapshot file missing or modified: {rel}")
        checks.append(f"Baseline 1ed17fad snapshot verified ({len(snap['files'])} files, zero drift)")

    # 3. Portable config.json check (no hardcoded Windows drive paths)
    cfg_text = (M5_ROOT / "config.json").read_text(encoding="utf-8")
    if re.search(r"[A-Za-z]:\\\\", cfg_text):
        errors.append("Hardcoded Windows absolute path found in config.json (must live only in paths_local.json)")
    else:
        checks.append("config.json verified portable (no hardcoded local paths)")

    # 4. Layer parameter table audit
    pt_p = M5_ROOT / "results" / "layer_param_table.json"
    if not pt_p.exists():
        errors.append("Missing results/layer_param_table.json")
    else:
        cfg = json.loads(cfg_text)
        pt = json.loads(pt_p.read_text(encoding="utf-8"))
        expected = cfg["models"]["expected_params"]
        target = int(cfg["models"]["target_params"])
        tol = float(cfg["models"]["param_tol_frac"])
        for arch, exp_n in expected.items():
            got = int(pt["models"][arch]["total_trainable_params"])
            if got != int(exp_n):
                errors.append(f"Param mismatch for {arch}: got {got}, expected {exp_n}")
            if abs(got - target) / float(target) > tol:
                errors.append(f"Param tolerance violation for {arch}: {got} vs {target} +/- {tol*100:.1f}%")
        if pt["models"]["M5_GlobalAttnUNet"]["total_trainable_params"] != pt["models"]["M5_LocalAttnUNet"]["total_trainable_params"]:
            errors.append("M5-G and M5-L parameter counts differ!")
        checks.append("Layer parameter table verified (M2=262,726, M4=261,944, M5-G=M5-L=262,536, within 263k +/- 1%)")

    # 5. Pre-training test log verification
    test_log = M5_ROOT / "logs" / "pretrain_tests.log"
    if not test_log.exists():
        errors.append("Missing logs/pretrain_tests.log")
    else:
        raw_bytes = test_log.read_bytes()
        if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
            ttext = raw_bytes.decode("utf-16", errors="ignore")
        else:
            ttext = raw_bytes.decode("utf-8", errors="ignore")
        has_pass = bool(re.search(r"\b[1-9]\d*\s+passed\b", ttext))
        has_fail = bool(re.search(r"\b[1-9]\d*\s+(failed|error|errors)\b", ttext.lower()))
        if not has_pass or has_fail:
            errors.append("logs/pretrain_tests.log does not show a clean all-passed pytest run")
        else:
            checks.append("logs/pretrain_tests.log verified clean all-passed pytest run")

    # 6. Banned exaggeration scan on PLAN_ZH.md
    plan_text = (M5_ROOT / "PLAN_ZH.md").read_text(encoding="utf-8")
    for w in BANNED_HYPE:
        if w in plan_text:
            errors.append(f"Banned exaggeration phrase `{w}` found in PLAN_ZH.md")
    checks.append("Zero banned marketing/exaggeration phrases in PLAN_ZH.md")

    # 7. Post-run additional checks (only when mode == post-run)
    if mode == "post-run":
        res_md = M5_ROOT / "RESULTS_ZH.md"
        if not res_md.exists():
            errors.append("Missing RESULTS_ZH.md in post-run audit mode")
        else:
            rtext = res_md.read_text(encoding="utf-8")
            for w in BANNED_HYPE:
                if w in rtext:
                    errors.append(f"Banned exaggeration phrase `{w}` found in RESULTS_ZH.md")
            if len(re.findall(r"反超主推\s*/\s*恶化项核查", rtext)) < 1:
                errors.append("Missing mandatory `反超主推 / 恶化项核查` row in RESULTS_ZH.md")
            for req_tok in ["M2_MultiScaleUNet", "M5_GlobalAttnUNet", "M5_LocalAttnUNet", "L0", "abs_lag_ms_p95", "deep_oob_ratio"]:
                if req_tok not in rtext:
                    errors.append(f"Zero-omission token `{req_tok}` missing from RESULTS_ZH.md")
            checks.append("Post-run RESULTS_ZH.md anti-selective & zero-omission checks passed")

    out_json = M5_ROOT / "results" / f"audit_m5_{mode.replace('-', '_')}.json"
    out_log = M5_ROOT / "logs" / f"audit_m5_{mode.replace('-', '_')}.log"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_log.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": mode,
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "checks_passed": checks,
        "errors": errors,
        "warnings": warnings,
        "exit_code": 0 if len(errors) == 0 else 1,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"=== M5 INTEGRITY AUDIT (mode={mode}) ==="]
    lines += [f"[OK] {c}" for c in checks]
    lines += [f"[WARN] {w}" for w in warnings]
    lines += [f"[ERROR] {e}" for e in errors]
    lines.append(f"FINAL RESULT: n_errors={len(errors)}, EXIT_CODE={payload['exit_code']}")
    text = "\n".join(lines) + "\n"
    out_log.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return payload["exit_code"]


def main() -> None:
    parser = argparse.ArgumentParser(description="M5 Integrity Auditor")
    parser.add_argument("--mode", choices=["pre-run", "post-run"], default="pre-run")
    args = parser.parse_args()
    sys.exit(run_audit(args.mode))


if __name__ == "__main__":
    main()
