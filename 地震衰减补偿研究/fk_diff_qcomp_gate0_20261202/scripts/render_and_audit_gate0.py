"""Mechanical table export, figure rendering, SHA-256 hash freeze/verify, and 6-Iron-Rule integrity audit
for fk_diff_qcomp_gate0_20261202 (Route 2 Gate 0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
METHODS_ORDER = [
    "Uncomp",
    "Tikhonov_Oracle",
    "Tikhonov_Fair",
    "UQW_Wide",
    "UQW_Calib",
    "SC_a_Sparse",
    "SC_a_Dense",
    "DPS_FixedQ",
    "DPS_UQ_Marg",
    "FK_FixedQ",
    "FK_UQ_Diff",
    "FK_JointQ_Diff",
]
FREEZE_FILES = [
    "PLAN_ZH.md",
    "scripts/build_volve_well_reflectivity.py",
    "scripts/fk_diff_core.m",
    "scripts/run_gate0_all.m",
    "scripts/render_and_audit_gate0.py",
    "tests/test_gate0_math.m",
    "tests/test_gate0_integrity.py",
    "data/volve_blind_well_reflectivity.mat",
    "data/volve_blind_well_manifest.json",
]
BANNED_HYPE = ["颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势", "彻底攻克", "无懈可击", "全面击败", "完胜", "碾压", "绝对第一"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_hashes() -> None:
    lines = []
    for rel in FREEZE_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing freeze target: {p}")
        lines.append(f"{sha256_file(p)}  {rel}")
    out = ROOT / "PRE_RUN_HASHES.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Locked {len(lines)} files to {out}")


def verify_hashes() -> tuple[bool, list[str]]:
    hf = ROOT / "PRE_RUN_HASHES.txt"
    if not hf.exists():
        return False, ["Missing PRE_RUN_HASHES.txt"]
    errs: list[str] = []
    for line in hf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        p = ROOT / rel
        if not p.exists():
            errs.append(f"MISSING_FILE: {rel}")
            continue
        actual = sha256_file(p)
        if actual != expected:
            errs.append(f"HASH_MISMATCH: {rel} (expected {expected[:12]}, got {actual[:12]})")
    return len(errs) == 0, errs


def fmt_num(v: Any, spec: str = ".2f") -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        if not np.isfinite(fv):
            return "—"
        return format(fv, spec)
    except (TypeError, ValueError):
        return str(v)


def render_tier_table(suite_name: str, tier_name: str, tier_dict: dict[str, Any]) -> str:
    lines = [
        f"### `{suite_name}` / `{tier_name}`（全量 12 方法零省略）",
        "",
        "| 方法 | `SNR_all` (dB) | `SNR_deep` (dB) | `SNR_tr` (mean±SE) | `Corr_L0` | `Corr_BestLag` | `BestLag` (ms) | `HF_45_75` | `HF_40_70` | `CI90_Cov` | `ESS` | `Time` (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    fk_snr = float(tier_dict["FK_UQ_Diff"]["snr_all"])
    fk_l0 = float(tier_dict["FK_UQ_Diff"]["corr_l0"])
    beat_snr: list[str] = []
    beat_l0: list[str] = []
    for m in METHODS_ORDER:
        d = tier_dict[m]
        snr_a = float(d["snr_all"])
        l0 = float(d["corr_l0"])
        if m != "FK_UQ_Diff":
            if snr_a > fk_snr:
                beat_snr.append(f"`{m}`({snr_a:.2f})")
            if l0 > fk_l0:
                beat_l0.append(f"`{m}`({l0:.4f})")
        m_label = f"**`{m}`**" if m == "FK_UQ_Diff" else (f"`{m}` [Oracle]" if m == "Tikhonov_Oracle" else f"`{m}`")
        lines.append(
            f"| {m_label} | {fmt_num(d['snr_all'], '.2f')} | {fmt_num(d['snr_deep'], '.2f')} | "
            f"{fmt_num(d['snr_trace_mean'], '.2f')}±{fmt_num(d['snr_trace_se'], '.2f')} | "
            f"{fmt_num(d['corr_l0'], '.4f')} | {fmt_num(d['corr_best_lag'], '.4f')} | "
            f"{fmt_num(d['best_lag_ms'], '+.2f')} | {fmt_num(d['hf_ratio_45_75'], '.3f')} | "
            f"{fmt_num(d['hf_ratio_40_70'], '.3f')} | {fmt_num(d.get('ci90_cov'), '.3f')} | "
            f"{fmt_num(d.get('mean_ess'), '.2f')} | {fmt_num(d['runtime_s'], '.2f')} |"
        )
    # Extra diagnostic line for FK_JointQ_Diff Q recovery if present
    q_extra = ""
    jq = tier_dict.get("FK_JointQ_Diff", {})
    if "q_post_mean" in jq:
        q_extra = f"；`FK_JointQ_Diff` 后验 $\\hat{{Q}}_{{\\text{{post}}}} = {float(jq['q_post_mean']):.2f} \\pm {float(jq['q_post_std']):.2f}$"
    uncomp_snr = float(tier_dict["Uncomp"]["snr_all"])
    deg_note = f"相对 `Uncomp` 恶化（{fk_snr:.2f} < {uncomp_snr:.2f}）" if fk_snr < uncomp_snr else "优于 `Uncomp`"
    lines.append("")
    lines.append(
        f"- **反超主推 / 恶化项核查（`{suite_name}/{tier_name}`）**："
        f"`SNR_all` 高于 `FK_UQ_Diff`({fk_snr:.2f} dB) 的方法："
        f"{', '.join(beat_snr) if beat_snr else '无'}；"
        f"`Corr_L0` 高于 `FK_UQ_Diff`({fk_l0:.4f}) 的方法："
        f"{', '.join(beat_l0) if beat_l0 else '无'}；"
        f"相对未补偿：{deg_note}{q_extra}。"
    )
    lines.append("")
    return "\n".join(lines)


def export_mechanical_tables(res: dict[str, Any]) -> str:
    parts = [
        "# 机械导出全量零省略结果表（`results/gate0_all_results.json` 直接生成）",
        "",
    ]
    for suite_name, tiers in res["suites"].items():
        for tier_name, tier_dict in tiers.items():
            parts.append(render_tier_table(suite_name, tier_name, tier_dict))
    md = "\n".join(parts)
    out = ROOT / "results" / "MECHANICAL_TABLES_ALL.md"
    out.write_text(md, encoding="utf-8")
    return md


def make_figures(res: dict[str, Any]) -> None:
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: S1 (fref=25 Hz & 125 Hz) SNR vs Qerr comparing FK_UQ_Diff, UQW_Calib, SC_a, DPS, FK_FixedQ, and MC+EI ref
    q_labels = ["Qerr_m20", "Qerr_m10", "Qerr_p00", "Qerr_p10", "Qerr_p20"]
    q_vals = [-20, -10, 0, 10, 20]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    styles = [
        ("FK_UQ_Diff", "FK_UQ_Diff (Ours)", "#1b6ca8", "o-", 2.3),
        ("FK_JointQ_Diff", "FK_JointQ_Diff (Ours)", "#00a896", "s--", 1.8),
        ("UQW_Calib", "UQW_Calib (sig=0.20)", "#e07a5f", "^-", 2.0),
        ("SC_a_Dense", "SC_a_Dense (a=2^-13)", "#6a4c93", "d-.", 1.7),
        ("DPS_FixedQ", "DPS_FixedQ (K=1)", "#9e9e9e", "x:", 1.5),
        ("FK_FixedQ", "FK_FixedQ (K=16)", "#c1121f", "v--", 1.6),
    ]
    for ax, (skey, title) in zip(axes, [("S1_fref25", "Suite S1 (f_ref = 25 Hz)"), ("S1_fref125", "Suite S1 (f_ref = 125 Hz Nyquist)")]):
        sdict = res["suites"][skey]
        for m, lab, col, sty, lw in styles:
            ys = [float(sdict[q][m]["snr_all"]) for q in q_labels]
            ax.plot(q_vals, ys, sty, color=col, linewidth=lw, markersize=5, label=lab)
        # Overlay historical ei_qcomp_20261104 MC+EI exact reference points
        ref = res["ei_qcomp_historical_ref"]
        if skey == "S1_fref25":
            ax.plot([-10, 0, 10], [ref["fref25_Q45"], ref["fref25_Q50"], ref["fref25_Q55"]],
                    "k*--", markersize=9, linewidth=1.6, label="MC+EI (ei_qcomp_20261104 ref)")
        else:
            ax.plot([-20, -10, 0, 10, 20],
                    [ref["fref125_Q40"], ref["fref125_Q45"], ref["fref125_Q50"], ref["fref125_Q55"], ref["fref125_Q60"]],
                    "k*--", markersize=9, linewidth=1.6, label="MC+EI (ei_qcomp_20261104 ref)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Relative Q Error (%)")
        ax.set_ylabel("Full-Trace SNR (dB)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_s1_qerr_resilience.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Blind Volve S2b vs S2a (Prior Mismatch) + S3/S4 Stress Tests
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    s2b = res["suites"]["S2b_Volve_DenseCol"]
    for m, lab, col, sty, lw in styles:
        ys = [float(s2b[q][m]["snr_all"]) for q in q_labels]
        axes[0].plot(q_vals, ys, sty, color=col, linewidth=lw, markersize=5, label=lab)
    # Add S2a mismatch overlay for FK_UQ_Diff
    s2a = res["suites"]["S2a_Volve_PriorMismatch"]
    axes[0].plot([-10, 0, 10], [float(s2a[q]["FK_UQ_Diff"]["snr_all"]) for q in ["Qerr_m10", "Qerr_p00", "Qerr_p10"]],
                 "k^:", markersize=6, linewidth=1.5, label="FK_UQ_Diff (S2a Sparse Prior Mismatch)")
    axes[0].set_title("Suite S2b: Blind Volve Dense Colored Reflectivity", fontsize=11)
    axes[0].set_xlabel("Relative Q Error (%)")
    axes[0].set_ylabel("Full-Trace SNR (dB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5, frameon=False, loc="best")

    # Right panel: S3a (narrow2broad), S3b (Volve spectral bending), S4a (Null Q=inf)
    bar_scens = [
        ("S3a N2B\n(Qerr=0)", res["suites"]["S3a_Narrow2Broad"]["Qerr_p00"]),
        ("S3a N2B\n(Qerr=-10%)", res["suites"]["S3a_Narrow2Broad"]["Qerr_m10"]),
        ("S3b Bent\n(c2=+1.32e-3)", res["suites"]["S3b_SpectralBending"]["Qerr_p00"]),
        ("S4a Null\n(Q_true=inf)", res["suites"]["S4a_NullQinf"]["Qerr_Null_Qm50"]),
    ]
    bar_methods = [
        ("UQW_Calib", "#e07a5f"),
        ("SC_a_Dense", "#6a4c93"),
        ("FK_FixedQ", "#c1121f"),
        ("FK_UQ_Diff", "#1b6ca8"),
        ("FK_JointQ_Diff", "#00a896"),
    ]
    x = np.arange(len(bar_scens))
    w = 0.16
    for idx_m, (m, col) in enumerate(bar_methods):
        vals = [float(sc[1][m]["snr_all"]) for sc in bar_scens]
        axes[1].bar(x + (idx_m - 2) * w, vals, width=w, color=col, label=m)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([sc[0] for sc in bar_scens], fontsize=8.5)
    axes[1].set_ylabel("Full-Trace SNR (dB)")
    axes[1].set_title("Stress Suites S3a / S3b / S4a", fontsize=11)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_s2b_volve_and_stress.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Deep waveform & 90% CI envelope + deep spectrum on S1 (Qerr=-10%) and S2b (Qerr=-10%)
    pmat = ROOT / "results" / "gate0_plot_data.mat"
    if pmat.exists():
        d = loadmat(pmat, squeeze_me=True, struct_as_record=False)
        ps = d["plot_store"]
        t = np.arange(256) * 0.004
        deep = t > 0.6
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), dpi=200)
        for row_i, (pkey, label) in enumerate([("S1_fref25_Qerr_m10", "S1 Sparse (Qerr=-10%)"), ("S2b_Qerr_m10", "S2b Blind Volve (Qerr=-10%)")]):
            pk = getattr(ps, pkey)
            xt = np.asarray(pk.X_true)[:, 0]
            xf = np.asarray(pk.FK_UQ_Diff)[:, 0]
            xs = np.asarray(pk.FK_UQ_Std)[:, 0]
            xu = np.asarray(pk.UQW_Calib)[:, 0]
            # Left: deep trace zoom [0.60, 1.00] s with 90% CI band
            ax = axes[row_i, 0]
            ax.fill_between(t[deep], xf[deep] - 1.645 * xs[deep], xf[deep] + 1.645 * xs[deep],
                            color="#1b6ca8", alpha=0.22, label="FK_UQ_Diff 90% CI")
            ax.plot(t[deep], xt[deep], "k-", linewidth=1.6, label="Ground Truth")
            ax.plot(t[deep], xu[deep], "--", color="#e07a5f", linewidth=1.3, label="UQW_Calib")
            ax.plot(t[deep], xf[deep], "-", color="#1b6ca8", linewidth=1.3, label="FK_UQ_Diff")
            ax.set_title(f"{label} — Deep Trace [0.6–1.02 s]", fontsize=10)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7.5, frameon=False, loc="best")
            # Right: mean deep amplitude spectrum across saved 4 traces
            ax2 = axes[row_i, 1]
            nd = int(np.sum(deep))
            fz = np.fft.rfftfreq(nd, 0.004)
            spec = lambda arr: np.mean(np.abs(np.fft.rfft(np.asarray(arr)[deep, :], axis=0)), axis=1)
            ax2.plot(fz, spec(pk.X_true), "k-", linewidth=1.8, label="True")
            ax2.plot(fz, spec(pk.Y), color="#bdbdbd", linewidth=1.2, label="Attenuated")
            ax2.plot(fz, spec(pk.UQW_Calib), "--", color="#e07a5f", linewidth=1.4, label="UQW_Calib")
            ax2.plot(fz, spec(pk.FK_FixedQ), ":", color="#c1121f", linewidth=1.4, label="FK_FixedQ")
            ax2.plot(fz, spec(pk.FK_UQ_Diff), "-", color="#1b6ca8", linewidth=1.6, label="FK_UQ_Diff")
            ax2.axvspan(45, 75, color="#f4a261", alpha=0.12, label="45-75 Hz HF band")
            ax2.set_xlim([0, 90])
            ax2.set_title(f"{label} — Deep Amplitude Spectrum", fontsize=10)
            ax2.set_xlabel("Frequency (Hz)")
            ax2.set_ylabel("Mean Amplitude")
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=7.5, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_waveforms_spectra_ci90.png", bbox_inches="tight")
        plt.close(fig)


def audit_report(report_path: Path, res: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    txt = report_path.read_text(encoding="utf-8")

    # 1) Pre-run SHA-256 verification
    h_ok, h_errs = verify_hashes()
    if not h_ok:
        errs.extend(h_errs)

    # 2) Unit test JSON check
    ut_path = ROOT / "logs" / "matlab_unit_tests.json"
    if not ut_path.exists():
        errs.append("MISSING_MATLAB_UNIT_TEST_LOG")
    else:
        ut = json.loads(ut_path.read_text(encoding="utf-8"))
        if not ut.get("ALL_PASS", False):
            errs.append("MATLAB_UNIT_TESTS_NOT_ALL_PASS")

    # 3) Zero-omission check: every suite/tier and every method + SNR_all must appear in report
    for sname, tiers in res["suites"].items():
        for tname, tdict in tiers.items():
            anchor = f"`{sname}` / `{tname}`"
            if anchor not in txt:
                errs.append(f"MISSING_TABLE: {anchor}")
            check_line = f"反超主推 / 恶化项核查（`{sname}/{tname}`）"
            if check_line not in txt:
                errs.append(f"MISSING_BEAT_CHECK: {sname}/{tname}")
            for m in METHODS_ORDER:
                snr_str = f"{float(tdict[m]['snr_all']):.2f}"
                if snr_str not in txt:
                    errs.append(f"MISSING_METRIC_VALUE: {sname}/{tname}/{m} snr_all={snr_str}")

    # 4) Hype phrase check (strip code blocks/quotes about banned list)
    for bad in BANNED_HYPE:
        if bad in txt:
            errs.append(f"BANNED_HYPE_PHRASE: {bad}")

    # 5) Fail-first check: if any gate G1-G6 failed, title & Section 0 must explicitly mention FAIL / 未通过
    v = res["verdicts"]
    n_pass = int(v["PASS_COUNT_G1_G6"])
    n_tot = int(v["TOTAL_GATES_G1_G6"])
    if n_pass < n_tot:
        first_line = txt.splitlines()[0]
        if ("未通过" not in first_line) and ("FAIL" not in first_line) and ("待修复" not in first_line):
            errs.append("TITLE_MISSING_FAIL_DISCLOSURE")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock-hashes", action="store_true")
    ap.add_argument("--verify-hashes", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--audit", type=str, default=None)
    args = ap.parse_args()

    if args.lock_hashes:
        write_hashes()
    if args.verify_hashes:
        ok, errs = verify_hashes()
        print(f"HASH_VERIFY_OK={ok} ERRORS={len(errs)}")
        for e in errs:
            print(" ", e)
        if not ok:
            raise SystemExit(1)
    if args.export:
        res = json.loads((ROOT / "results" / "gate0_all_results.json").read_text(encoding="utf-8"))
        export_mechanical_tables(res)
        make_figures(res)
        print("Exported mechanical tables and diagnostic figures.")
    if args.audit:
        res = json.loads((ROOT / "results" / "gate0_all_results.json").read_text(encoding="utf-8"))
        errs = audit_report(Path(args.audit), res)
        log_out = ROOT / "logs" / "integrity_audit.log"
        log_out.parent.mkdir(parents=True, exist_ok=True)
        log_out.write_text(f"AUDIT_ERRORS={len(errs)}\n" + "\n".join(errs) + "\n", encoding="utf-8")
        print(f"AUDIT_ERRORS={len(errs)}")
        for e in errs:
            print(" ", e)
        if errs:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
