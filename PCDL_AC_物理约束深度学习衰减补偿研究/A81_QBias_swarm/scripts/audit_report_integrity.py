"""Independent automated red-team integrity audit for A8.1 (A81_QBias_swarm).

Verifies all 6 scientific integrity & pre-registration checks directly from raw scripts,
raw .npy/.npz arrays, raw CSV/JSON files, and exported TABLES.md / RESULTS_ZH.md.
Exits with code 0 ONLY if every check passes with zero errors.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch as t

from solvers_a81 import A7_DIR, ARM_NAMES, DEVICE, ROOT, SECTION_DIR, eval_tf

if str(A7_DIR) not in sys.path:
    sys.path.insert(0, str(A7_DIR))
import frozen_score as sc  # noqa: E402

sc.ROOT = SECTION_DIR

BANNED_HYPE_WORDS = [
    "颠覆性",
    "重大突破",
    "完美解决",
    "全面领先",
    "绝对优势",
    "彻底攻克",
    "全面击败",
    "完胜",
    "碾压",
    "绝对第一",
    "显著超越",
    "顶刊级闭环",
]

CANDIDATE_ARMS = ["A81_debiased_amp", "A81_phase_stat", "A81_conflict_gate", "A81_marg_mle"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_cpu_isolation() -> List[str]:
    errs: List[str] = []
    for name in ("solvers_a81.py", "generate_a81.py", "run_a81.py", "analyze_a81.py"):
        txt = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        if 'os.environ["CUDA_VISIBLE_DEVICES"] = ""' not in txt:
            errs.append(f"[CPU] {name} missing CUDA_VISIBLE_DEVICES=''")
        if re.search(r"from\s+(common|invert|init_q)\s+import|import\s+(common|invert|init_q)\b", txt):
            errs.append(f"[CPU] {name} imports CUDA-enabled A7_v1 module (common/invert/init_q)")
    s_txt = (ROOT / "scripts" / "solvers_a81.py").read_text(encoding="utf-8")
    if "t.set_default_dtype(t.float64)" not in s_txt or "t.set_num_threads(4)" not in s_txt:
        errs.append("[CPU] solvers_a81.py missing float64 or set_num_threads(4)")
    return errs


def check_plan_and_data() -> List[str]:
    errs: List[str] = []
    orig_plan = ROOT.parent / "A81_QBias" / "PLAN_ZH.md"
    copy_plan = ROOT / "PLAN_ZH.md"
    if not copy_plan.exists():
        return ["[PLAN] PLAN_ZH.md missing in A81_QBias_swarm"]
    if orig_plan.exists() and sha256_file(orig_plan) != sha256_file(copy_plan):
        errs.append("[PLAN] PLAN_ZH.md SHA-256 differs from frozen original A81_QBias/PLAN_ZH.md")

    manifest_path = ROOT / "data" / "manifest.json"
    if not manifest_path.exists():
        return errs + ["[DATA] data/manifest.json missing"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("seed") != 81291201 or manifest.get("n_profiles") != 30:
        errs.append(f"[DATA] Invalid seed/n_profiles: {manifest.get('seed')}/{manifest.get('n_profiles')}")
    expected_tags = [f"Q{i:02d}" for i in range(10)] + [f"N{i:02d}" for i in range(10)] + [f"W{i:02d}" for i in range(10)]
    actual_tags = [p["tag"] for p in manifest["profiles"]]
    if actual_tags != expected_tags:
        errs.append(f"[DATA] Profile tags mismatch: {actual_tags}")
    for p in manifest["profiles"]:
        fp = ROOT / "data" / f"{p['tag']}.npz"
        if not fp.exists():
            errs.append(f"[DATA] Missing {fp.name}")
            continue
        if sha256_file(fp) != p["sha256"]:
            errs.append(f"[DATA] SHA-256 mismatch on {fp.name}")
        if p["shape"] != [501, 128]:
            errs.append(f"[DATA] Unexpected shape on {p['tag']}: {p['shape']}")
    return errs


@t.no_grad()
def check_raw_csv_and_regression() -> List[str]:
    errs: List[str] = []
    with (ROOT / "summary.csv").open("r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))
    with (ROOT / "paths.csv").open("r", encoding="utf-8") as f:
        p_rows = list(csv.DictReader(f))

    if len(s_rows) != 224:
        errs.append(f"[RAW] summary.csv has {len(s_rows)} rows, expected 224")
    if len(p_rows) != 1344:
        errs.append(f"[RAW] paths.csv has {len(p_rows)} rows, expected 1344")
    if errs:
        return errs

    # Load A7_v1 read-only baselines for independent < 1e-6 regression check
    a7_sum = {}
    with (A7_DIR / "summary.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a7_sum[(r["case"], r["model"])] = r
    a7_deep = {}
    with (A7_DIR / "regions.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["region"] == "deep":
                a7_deep[(r["case"], r["model"])] = float(r["SNR"])
    alias = {"B0_CG_fixed": "CG_fixed", "B1_A7": "A7", "B2_CG_trueQ": "CG50"}

    ref_cache: Dict[str, np.ndarray] = {}
    bref_cache: Dict[str, t.Tensor] = {}

    for j, r in enumerate(s_rows):
        tag = r["case"]
        arm = r["model"]
        if arm != ARM_NAMES[j % 7]:
            errs.append(f"[RAW] Row {j} arm ordering mismatch: {arm}")
        # Check finiteness of all numeric fields
        for k, v in r.items():
            if k in ("case", "suite", "subgroup", "model"):
                continue
            fv = float(v)
            if not np.isfinite(fv):
                errs.append(f"[RAW] Non-finite {k} on {tag}/{arm}: {v}")

        # Check path consistency & monotonicity
        h_slice = p_rows[j * 6 : j * 6 + 6]
        for idx_step, hv in enumerate(h_slice):
            if hv["case"] != tag or hv["model"] != arm or int(hv["k"]) != 5 * (idx_step + 1):
                errs.append(f"[PATH] Mismatch at row {j} step {idx_step}")
            if float(hv["obj_after"]) > float(hv["obj_before"]) + 1e-10:
                errs.append(f"[PATH] Monotonicity violation on {tag}/{arm} k={hv['k']}")
        if abs(float(h_slice[-1]["Q_after"]) - float(r["Q_final"])) > 1e-10:
            errs.append(f"[PATH] Final Q mismatch on {tag}/{arm}")

        # Recompute metrics independently from saved .npy waveform
        if tag not in ref_cache:
            if tag in ("control", "marmousi"):
                ref_cache[tag] = sc.load_case(tag)["reference"].astype(np.float64)
            else:
                ref_cache[tag] = np.load(ROOT / "data" / f"{tag}.npz")["reference"].astype(np.float64)
            bref_cache[tag] = eval_tf(t.tensor(ref_cache[tag], dtype=t.float64, device=DEVICE))

        ref = ref_cache[tag]
        pred_path = ROOT / "out" / f"{tag}_{arm}.npy"
        if not pred_path.exists():
            errs.append(f"[OUT] Missing {pred_path.name}")
            continue
        pred = np.load(pred_path)
        if pred.shape != ref.shape or not np.isfinite(pred).all():
            errs.append(f"[OUT] Invalid array shape/values on {pred_path.name}")
            continue

        snr_all = float(20.0 * np.log10(np.linalg.norm(ref) / np.linalg.norm(ref - pred)))
        snr_deep = float(20.0 * np.log10(np.linalg.norm(ref[350:]) / np.linalg.norm(ref[350:] - pred[350:])))
        l0 = float(np.corrcoef(ref.ravel(), pred.ravel())[0, 1])
        q_t = float(r["Q_true"])
        q_f = float(r["Q_final"])
        if abs(snr_all - float(r["SNR"])) > 1e-7:
            errs.append(f"[RECOMP] SNR mismatch on {tag}/{arm}: {snr_all} vs {r['SNR']}")
        if abs(snr_deep - float(r["deep_SNR"])) > 1e-7:
            errs.append(f"[RECOMP] deep_SNR mismatch on {tag}/{arm}")
        if abs(l0 - float(r["L0"])) > 1e-7:
            errs.append(f"[RECOMP] L0 mismatch on {tag}/{arm}")
        if abs((q_f - q_t) - float(r["Q_signed_bias"])) > 1e-8:
            errs.append(f"[RECOMP] Q_signed_bias mismatch on {tag}/{arm}")
        if abs(abs(q_f - q_t) - float(r["Q_abs_err"])) > 1e-8:
            errs.append(f"[RECOMP] Q_abs_err mismatch on {tag}/{arm}")
        if abs(abs(100.0 / q_f - 100.0 / q_t) - float(r["beta_abs_err"])) > 1e-8:
            errs.append(f"[RECOMP] beta_abs_err mismatch on {tag}/{arm}")

        # Independent STFT phase & amp check on Section_v1 regression cases
        if tag in ("control", "marmousi") and arm in alias:
            B = bref_cache[tag]
            Z = eval_tf(t.tensor(pred, dtype=t.float64, device=DEVICE))
            B_pow = B.abs().square()
            ph = float((t.angle(Z * B.conj()).abs() * B_pow).sum() / B_pow.sum()) * (180.0 / np.pi)
            amp = float((Z.abs() - B.abs()).norm() / B.norm())
            old = a7_sum[(tag, alias[arm])]
            diffs = [
                abs(q_f - float(old["Q"])),
                abs(snr_all - float(old["SNR"])),
                abs(snr_deep - a7_deep[(tag, alias[arm])]),
                abs(ph - float(old["phase_deg"])),
                abs(amp - float(old["amplitude_NRMSE"])),
                abs(l0 - float(old["correlation"])),
            ]
            if max(diffs) >= 1e-6:
                errs.append(f"[REGR] Section_v1 {tag}/{arm} diff >= 1e-6: {max(diffs):.2e}")

    return errs


def check_gates_and_reports() -> List[str]:
    errs: List[str] = []
    analysis = json.loads((ROOT / "analysis.json").read_text(encoding="utf-8"))
    with (ROOT / "summary.csv").open("r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))

    # Recompute frozen gates directly from summary.csv
    def vec(suites: tuple, arm: str, col: str) -> np.ndarray:
        return np.array([float(r[col]) for r in s_rows if r["suite"] in suites and r["model"] == arm], dtype=np.float64)

    rng = np.random.default_rng(81291201)
    idx20 = rng.integers(0, 20, size=(20000, 20))
    b1_bias = abs(float(vec(("Q",), "B1_A7", "Q_signed_bias").mean()))
    b0_mae = vec(("Q",), "B0_CG_fixed", "Q_abs_err")
    b0_snr = vec(("Q", "N"), "B0_CG_fixed", "SNR")
    b0_deep = vec(("Q", "N"), "B0_CG_fixed", "deep_SNR")
    b0_ph = vec(("Q", "N"), "B0_CG_fixed", "phase_deg")

    for arm in CANDIDATE_ARMS:
        g_saved = analysis["gates"][arm]
        bias_red = 1.0 - abs(float(vec(("Q",), arm, "Q_signed_bias").mean())) / max(b1_bias, 1e-12)
        mae_red = 1.0 - float(vec(("Q",), arm, "Q_abs_err").mean()) / max(float(b0_mae.mean()), 1e-12)
        wins = int(np.sum(vec(("Q",), arm, "Q_abs_err") < b0_mae - 1e-12))
        d_snr = vec(("Q", "N"), arm, "SNR") - b0_snr
        lo, hi = np.percentile(d_snr[idx20].mean(axis=1), [2.5, 97.5])
        d_deep = float((vec(("Q", "N"), arm, "deep_SNR") - b0_deep).mean())
        d_ph = float((vec(("Q", "N"), arm, "phase_deg") - b0_ph).mean())

        if abs(bias_red - g_saved["bias_reduction_vs_A7"]) > 1e-9:
            errs.append(f"[GATE] bias_red mismatch on {arm}")
        if abs(mae_red - g_saved["mae_reduction_vs_B0"]) > 1e-9:
            errs.append(f"[GATE] mae_red mismatch on {arm}")
        if wins != g_saved["suite_q_wins_vs_B0"]:
            errs.append(f"[GATE] wins mismatch on {arm}")
        if abs(float(d_snr.mean()) - g_saved["suite_qn_delta_SNR"]) > 1e-9:
            errs.append(f"[GATE] d_snr mismatch on {arm}")
        if abs(float(lo) - g_saved["suite_qn_delta_SNR_ci95"][0]) > 1e-9:
            errs.append(f"[GATE] boot_lo mismatch on {arm}")
        recomp_pass = (
            bias_red >= 0.50
            and mae_red >= 0.15
            and wins >= 7
            and float(d_snr.mean()) >= 0.15
            and float(lo) > 0.0
            and d_deep >= 0.0
            and d_ph <= 0.0
        )
        if recomp_pass != g_saved["checks"]["ALL_NUMERIC_GATES_PASS"]:
            errs.append(f"[GATE] Pass verdict mismatch on {arm}")

    # Audit TABLES.md and RESULTS_ZH.md
    for fname in ("TABLES.md", "RESULTS_ZH.md"):
        fpath = ROOT / fname
        if not fpath.exists():
            errs.append(f"[REPORT] Missing {fname}")
            continue
        txt = fpath.read_text(encoding="utf-8")

        # All 7 arms present
        for arm in ARM_NAMES:
            if arm not in txt:
                errs.append(f"[OMISSION] {fname} missing arm {arm}")

        # Zero hype words check
        for hw in BANNED_HYPE_WORDS:
            if hw in txt:
                errs.append(f"[HYPE] Banned hype word '{hw}' found in {fname}")

        # Verify every markdown table block is followed by "反超主推 / 恶化项核查" before next heading/table
        lines = txt.splitlines()
        i = 0
        table_idx = 0
        while i < len(lines):
            if lines[i].startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("| ---"):
                table_idx += 1
                j = i + 2
                while j < len(lines) and lines[j].startswith("|"):
                    j += 1
                # Look ahead until next heading or next table (within 8 lines)
                window = "\n".join(lines[j : min(len(lines), j + 8)])
                # Exclude pure metadata/code-wiring tables in RESULTS_ZH only if explicitly tagged non-metric?
                # Strict rule: EVERY table in TABLES.md must have it; in RESULTS_ZH.md every results table must have it!
                if fname == "TABLES.md":
                    if "反超主推 / 恶化项核查" not in window:
                        errs.append(f"[AUDIT_LINE] TABLES.md table #{table_idx} (line {i + 1}) missing '反超主推 / 恶化项核查'")
                else:
                    # Check if table contains numeric metric columns (SNR / Q_abs_err / 偏置 / 回归)
                    hdr = lines[i]
                    is_result_table = any(k in hdr for k in ("SNR", "Q_abs_err", "偏置", "A7_Q", "ΔSNR", "grad_ap_agree", "Q_final"))
                    if is_result_table and "反超主推 / 恶化项核查" not in window:
                        errs.append(f"[AUDIT_LINE] RESULTS_ZH.md result table #{table_idx} (line {i + 1}) missing '反超主推 / 恶化项核查'")
                i = j
            else:
                i += 1

    # Zero-omission of all 32 cases in TABLES.md
    tbl_txt = (ROOT / "TABLES.md").read_text(encoding="utf-8")
    all_cases = ["control", "marmousi"] + [f"Q{i:02d}" for i in range(10)] + [f"N{i:02d}" for i in range(10)] + [f"W{i:02d}" for i in range(10)]
    for c in all_cases:
        if f"| {c} |" not in tbl_txt:
            errs.append(f"[OMISSION] TABLES.md missing per-case rows for {c}")

    # RESULTS_ZH.md structural, Section 0 ordering, symmetric strengths/limitations, & line citation checks
    res_path = ROOT / "RESULTS_ZH.md"
    if res_path.exists():
        res_txt = res_path.read_text(encoding="utf-8")
        p0 = res_txt.find("## 0.")
        p1 = res_txt.find("## 1.")
        if p0 < 0 or p1 < 0 or p0 > p1:
            errs.append("[STRUCT] RESULTS_ZH.md must contain '## 0.' before '## 1.'")
        else:
            sec0 = res_txt[p0:p1]
            if not any(tok in sec0 for tok in ("未通过", "FAIL", "失败", "止损")):
                errs.append("[STRUCT] RESULTS_ZH.md Section 0 must explicitly state failed gates / defects first")
            if "Suite-W" not in sec0 and "子波" not in sec0:
                errs.append("[STRUCT] RESULTS_ZH.md Section 0 must state Suite-W wavelet-mismatch failure boundary")

        if "优势" not in res_txt or "限制" not in res_txt:
            errs.append("[SYMMETRY] RESULTS_ZH.md must contain symmetric '优势' and '限制' analysis")

        # Validate every scripts/<file>.py:L<n>(-L<m>)? citation
        cites = re.findall(r"scripts/([a-zA-Z0-9_]+\.py):L(\d+)(?:-L?(\d+))?", res_txt)
        if len(cites) < 5:
            errs.append(f"[WIRING] RESULTS_ZH.md has too few exact code-line citations ({len(cites)}, expected >= 5)")
        for fname_c, s_ln, e_ln in cites:
            fp = ROOT / "scripts" / fname_c
            if not fp.exists():
                errs.append(f"[WIRING] Cited script missing: scripts/{fname_c}")
                continue
            src_lines = fp.read_text(encoding="utf-8").splitlines()
            s_i = int(s_ln)
            e_i = int(e_ln) if e_ln else s_i
            if s_i < 1 or e_i > len(src_lines) or s_i > e_i:
                errs.append(f"[WIRING] Invalid line range scripts/{fname_c}:L{s_i}-L{e_i} (file has {len(src_lines)} lines)")

        # Verify key numerical values from analysis.json appear verbatim in RESULTS_ZH.md
        best_arm = analysis["best_candidate_anchor"]
        g_best = analysis["gates"][best_arm]
        expected_snips = [
            f"{g_best['suite_qn_delta_SNR']:+.4f}",
            f"{analysis['group_stats']['QN']['B0_CG_fixed']['SNR']:.4f}",
            f"{analysis['group_stats']['Q']['B1_A7']['Q_signed_bias']:+.4f}",
        ]
        for sn in expected_snips:
            if sn not in res_txt:
                errs.append(f"[NUM_SYNC] Expected raw metric '{sn}' not found in RESULTS_ZH.md")

    return errs


def write_sha256_manifest() -> int:
    files = [
        f
        for f in sorted(ROOT.rglob("*"))
        if f.is_file()
        and f.name != "SHA256.txt"
        and "__pycache__" not in f.parts
        and f.suffix in (".py", ".csv", ".json", ".md", ".npy", ".npz", ".png")
    ]
    lines = [f"{sha256_file(f)}  {f.relative_to(ROOT).as_posix()}\n" for f in files]
    (ROOT / "SHA256.txt").write_text("".join(lines), encoding="utf-8")
    return len(files)


def main() -> None:
    all_errors: List[str] = []
    checks = [
        ("CPU isolation", check_cpu_isolation),
        ("Frozen PLAN & 30-profile data", check_plan_and_data),
        ("Raw CSV/JSON, 224-npy recomputation & Section_v1 <1e-6 regression", check_raw_csv_and_regression),
        ("Frozen gates, TABLES.md, RESULTS_ZH.md, code-line wiring & zero-hype", check_gates_and_reports),
    ]
    for label, fn in checks:
        errs = fn()
        status = "PASS" if not errs else f"FAIL ({len(errs)} errors)"
        print(f"[AUDIT] {label}: {status}")
        for e in errs:
            print(f"  - {e}")
        all_errors.extend(errs)

    if all_errors:
        print(f"\nAUDIT FAILED with {len(all_errors)} total error(s).")
        sys.exit(1)

    n_hashed = write_sha256_manifest()
    print(f"\nAUDIT PASSED (0 errors). Verified 224 waveforms, 1344 path steps, 6 regression checks, and hashed {n_hashed} files to SHA256.txt.")
    sys.exit(0)


if __name__ == "__main__":
    main()
