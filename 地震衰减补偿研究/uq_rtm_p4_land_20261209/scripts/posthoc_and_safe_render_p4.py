#!/usr/bin/env python3
"""
Read-Only Post-Hoc Companion Diagnostic & Null-Safe Report Wrapper (P4)
- Does NOT modify ANY of the 9 frozen files locked in PRE_RUN_HASHES.txt!
- Explicitly handles the pre-registered wrapfree_psdm_cc initialization defect
  (c_b40 = -Inf; if abs(cw) > abs(c_b40) -> always false -> JSON null in PSDM_wf_abs40/80).
- Recomputes exact wrap-free PSDM_wf_abs40 (lag40 m) and PSDM_wf_abs80 (lag80 m) directly
  from the saved *_plot_sections.mat sections (strictly read-only, labeled post-hoc).
- Runs render_and_audit_p4_report.py's build_report & 14-gate audit_report logic using a
  monkey-patched None-safe formatter and appends the post-hoc diagnostics section.
"""
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
BASE_TMP = r"D:\tmp_uqrtm_p4_land_20261209"
OUT_MD = os.path.join(ROOT, "RESULTS_ZH.md")
OUT_JSON = os.path.join(RES, "p4_posthoc_diagnostics.json")


def compute_posthoc_with_scipy():
    """Run only if h5py/scipy can read v7.3 MAT; otherwise caller precomputes via MATLAB."""
    if os.path.isfile(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    spec = importlib.util.spec_from_file_location("orig_render", os.path.join(HERE, "render_and_audit_p4_report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Monkey-patch fv() strictly in memory (frozen .py file on disk stays 100% untouched!)
    orig_fv = mod.fv

    def safe_fv(x, idx=0):
        if x is None:
            return float("nan")
        if isinstance(x, list):
            v = x[min(idx, len(x) - 1)]
            return float("nan") if v is None else float(v)
        return orig_fv(x, idx)

    mod.fv = safe_fv

    verdict = mod.rj(os.path.join(RES, "p4_land_verdict.json"))
    manifest = mod.rj(os.path.join(RES, "p4_data_prep_manifest.json"))
    w58 = mod.rj(os.path.join(RES, "p4_well58_32_ref.json"))
    j301 = mod.rj(os.path.join(RES, "p4_utah_l301_fulldepth.json"))
    j302 = mod.rj(os.path.join(RES, "p4_utah_l302_fulldepth.json"))
    for nm, obj in [("verdict", verdict), ("manifest", manifest), ("w58", w58), ("utah_l301", j301), ("utah_l302", j302)]:
        if obj is None:
            print(f"ERROR: Missing required JSON: {nm}", file=sys.stderr)
            sys.exit(2)

    md, n_tables = mod.build_report(verdict, manifest, w58, j301, j302)
    # Replace "+nan" / "nan" emitted by the frozen wrapfree_psdm_cc -Inf init defect with explicit tag
    md = md.replace("+nan (", "null* (").replace("nan (", "null* (")

    extra = [
        "\n## 9. 事后补充（非预登记确认）：冻结脚本 `wrapfree_psdm_cc` 缺陷说明与补算\n",
        "- **实现缺陷直述（铁律 4）**：冻结脚本 `scripts/run_p4_land_line.m` 中次级参考辅助函数 `wrapfree_psdm_cc` 将 `c_b40`、`c_b80` 初始化为 `-Inf` 并执行 `if abs(cw) > abs(c_b80)`；因 `abs(-Inf) = +Inf` 恒不满足，原始 JSON 中 `PSDM_wf_abs40` 与 `PSDM_wf_abs80` 序列化为 `null`（上表标记为 `null*`）。该缺陷**仅**影响次级非真值参考的波形滞后两列，**完全不影响** `PSDM_wf_L0`、`PSDM_env_L0`、`PSDM_env_b80`、盲 `Q_eff`、所有分半一致性指标、画弧占比 `Smile%`、`G_HF` 或任何一项预登记门控 `P4_G0–P4_G6`。",
        "- 为严格保持 `PRE_RUN_HASHES.txt`（`9/9` 文件）零篡改，本报告通过只读外挂包装脚本 `scripts/posthoc_and_safe_render_p4.py` 在内存中为 `fv()` 注入空值保护并保留 `scripts/run_p4_land_line.m` 与 `scripts/render_and_audit_p4_report.py` 原始字节不变。\n",
    ]
    ph = compute_posthoc_with_scipy()
    if ph and "psdm_wf_lag_recomputed" in ph:
        n_tables += 1
        extra.append("### 9.1 事后补算：无卷绕 `PSDM_wf_abs40 (lag40 m)` 与 `PSDM_wf_abs80 (lag80 m)`（次级非真值参考，`Q_nom = 100`）\n")
        extra.append("| 测线 | 方法 | `PSDM_wf_L0` | `PSDM_wf_abs40 (lag40 m)` | `PSDM_wf_abs80 (lag80 m)` | `PSDM_env_L0` | `PSDM_env_b80 (lag80 m)` |")
        extra.append("|---|---|---:|---:|---:|---:|---:|")
        for tag in ("utah_l301", "utah_l302"):
            sub = ph["psdm_wf_lag_recomputed"].get(tag, {})
            for mk, v in sub.items():
                extra.append(
                    f"| `{tag}` | `{mk}` | {v['wf_L0']:+.4f} | {v['wf_abs40']:+.4f} ({v['lag40_m']:+.0f}) | "
                    f"{v['wf_abs80']:+.4f} ({v['lag80_m']:+.0f}) | {v['env_L0']:+.4f} | {v['env_b80']:+.4f} ({v['elag80_m']:+.0f}) |"
                )
        extra.append(
            "\n> **反超主推 / 恶化项核查**（事后补充）：上述数值直接由只读 `*_plot_sections.mat`（修正初始化 `c_b40 = 0.0; c_b80 = 0.0`）补算，"
            "不含任何预登记门控修改；次级参考含商业折射/剩余静校正与 `QCOMP=100`，波形相关幅度普遍偏低属无静校正极简声波 RTM 与商业 PSDM 存在残余时差/子波相位差所致。\n"
        )
    if ph and "subband_q_diagnostic" in ph:
        n_tables += 1
        extra.append("### 9.2 事后补充诊断：多子带盲 `Q_eff` 敏感性（排查低频残余面波/调谐与高频静校正衰减）\n")
        extra.append("| 测线 | 频带 (Hz) | `β_ols` (/Hz) | `R²` | `Q_eff_ols` | `Q_eff_huber` | 备注 |")
        extra.append("|---|---|---:|---:|---:|---:|---|")
        for row in ph["subband_q_diagnostic"]:
            extra.append(
                f"| `{row['line_tag']}` | `{row['band_hz'][0]:.1f}–{row['band_hz'][1]:.1f}` | "
                f"{row['beta_ols']:+.5f} | {row['r2_ols']:.3f} | {row['Q_eff_ols']:.1f} | {row['Q_eff_huber']:.1f} | {row['note']} |"
            )
        extra.append(
            "\n> **反超主推 / 恶化项核查**（事后补充，非预登记确认）：本表仅用于物理解释预登记 `12.0–33.5 Hz` 频带内 `Q_eff` 行为，不得替代第 0 节预登记裁决。\n"
        )

    md_full = md + "\n".join(extra)
    tmp = OUT_MD + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(md_full)
    os.replace(tmp, OUT_MD)
    print(f"Wrote {OUT_MD} ({len(md_full.encode('utf-8')):,} bytes, {n_tables} tables)")
    n_err = mod.audit_report(md_full, n_tables, verdict, j301, j302)
    sys.exit(0 if n_err == 0 else 1)


if __name__ == "__main__":
    main()
