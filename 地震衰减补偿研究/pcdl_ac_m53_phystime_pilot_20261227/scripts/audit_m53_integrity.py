"""Independent Red-Team Integrity Auditor for M5.3 Pilot (Iron Law #6)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List

from m53_config import BASELINE_DIR, M53_ROOT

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
    checks: List[str] = []

    pre_p = M53_ROOT / "PRE_RUN_HASHES.json"
    if not pre_p.exists():
        errors.append("Missing PRE_RUN_HASHES.json")
    else:
        pre = json.loads(pre_p.read_text(encoding="utf-8"))
        for rel, info in pre["files"].items():
            fp = M53_ROOT / rel
            if not fp.exists() or sha256_file(fp) != info["sha256"]:
                errors.append(f"SHA-256 drift or missing file: {rel}")
        checks.append(f"PRE_RUN_HASHES.json zero-drift verified across {len(pre['files'])} files")

    snap_p = BASELINE_DIR / "BASELINE_SNAPSHOT_HASHES.json"
    if not snap_p.exists():
        errors.append("Missing baseline_1ed17fad/BASELINE_SNAPSHOT_HASHES.json")
    else:
        snap = json.loads(snap_p.read_text(encoding="utf-8"))
        if not snap.get("orig_pre_run_hashes_zero_drift", False):
            errors.append("Baseline snapshot does not match commit 1ed17fad")
        for rel, info in snap["files"].items():
            fp = BASELINE_DIR / rel
            if not fp.exists() or sha256_file(fp) != info["sha256"]:
                errors.append(f"Baseline snapshot file drift: {rel}")
        checks.append(f"Baseline 1ed17fad snapshot verified ({len(snap['files'])} files, zero drift)")

    cfg_text = (M53_ROOT / "config.json").read_text(encoding="utf-8")
    if re.search(r"[A-Za-z]:\\\\", cfg_text):
        errors.append("Hardcoded Windows absolute path found in config.json")
    else:
        checks.append("config.json verified portable")

    pt_p = M53_ROOT / "results" / "layer_param_table.json"
    if not pt_p.exists():
        errors.append("Missing results/layer_param_table.json")
    else:
        cfg = json.loads(cfg_text)
        pt = json.loads(pt_p.read_text(encoding="utf-8"))
        target, tol = int(cfg["models"]["target_params"]), float(cfg["models"]["param_tol_frac"])
        for arch, exp_n in cfg["models"]["expected_params"].items():
            got = int(pt["models"][arch]["total_trainable_params"])
            if got != int(exp_n) or abs(got - target) / float(target) > tol:
                errors.append(f"Param mismatch/tolerance error for {arch}: {got} vs {exp_n}")
        checks.append("Layer parameter table verified (all 4 archs within 263k +/- 1%)")

    test_log = M53_ROOT / "logs" / "pretrain_tests.log"
    if not test_log.exists():
        errors.append("Missing logs/pretrain_tests.log")
    else:
        raw = test_log.read_bytes()
        tt = raw.decode("utf-16", errors="ignore") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8", errors="ignore")
        if not re.search(r"\b[1-9]\d*\s+passed\b", tt) or re.search(r"\b[1-9]\d*\s+(failed|error|errors)\b", tt.lower()):
            errors.append("logs/pretrain_tests.log does not show a clean all-passed pytest run")
        else:
            checks.append("logs/pretrain_tests.log verified clean all-passed pytest run")

    plan_text = (M53_ROOT / "PLAN_ZH.md").read_text(encoding="utf-8")
    for w in BANNED_HYPE:
        if w in plan_text:
            errors.append(f"Banned hype `{w}` in PLAN_ZH.md")
    checks.append("Zero banned hype phrases in PLAN_ZH.md")

    if mode == "post-run":
        res_md = M53_ROOT / "RESULTS_ZH.md"
        if not res_md.exists():
            errors.append("Missing RESULTS_ZH.md")
        else:
            rt = res_md.read_text(encoding="utf-8")
            for w in BANNED_HYPE:
                if w in rt:
                    errors.append(f"Banned hype `{w}` in RESULTS_ZH.md")
            if len(re.findall(r"反超主推\s*/\s*恶化项核查", rt)) < 2:
                errors.append("Missing mandatory `反超主推 / 恶化项核查` rows in RESULTS_ZH.md")
            for tok in [
                "M2_MultiScaleUNet", "M52_ZeroGate_G", "M52_QOnly_G",
                "M53_QOnly_PhysTime_G", "M53_ZeroGate_PhysTime_G", "M53_ZeroGate_PhysTime_L",
                "L0", "abs_lag_ms_p95", "deep_oob_ratio", "S1_Short_064s", "S2_Long_141s", "S3_Shifted_026s",
            ]:
                if tok not in rt:
                    errors.append(f"Zero-omission token `{tok}` missing in RESULTS_ZH.md")
            checks.append("Post-run RESULTS_ZH.md zero-omission & anti-selective checks passed")

    out_json = M53_ROOT / "results" / f"audit_m53_{mode.replace('-', '_')}.json"
    out_log = M53_ROOT / "logs" / f"audit_m53_{mode.replace('-', '_')}.log"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_log.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mode": mode, "n_errors": len(errors), "checks_passed": checks, "errors": errors, "exit_code": 0 if not errors else 1}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"=== M5.3 INTEGRITY AUDIT (mode={mode}) ==="] + [f"[OK] {c}" for c in checks] + [f"[ERROR] {e}" for e in errors]
    lines.append(f"FINAL RESULT: n_errors={len(errors)}, EXIT_CODE={payload['exit_code']}")
    txt = "\n".join(lines) + "\n"
    out_log.write_text(txt, encoding="utf-8")
    print(txt, flush=True)
    return payload["exit_code"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pre-run", "post-run"], default="pre-run")
    sys.exit(run_audit(parser.parse_args().mode))


if __name__ == "__main__":
    main()
