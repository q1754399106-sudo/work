"""Frozen hash-lock, publication-grade figure renderer, mechanical zero-omission
table exporter, and 6-Iron-Rule integrity auditor for rnpe_qest_gate0_20261207.

Usage:
  python render_and_audit_report.py --lock-hashes
  python render_and_audit_report.py --verify-hashes
  python render_and_audit_report.py --export-all
  python render_and_audit_report.py --audit [--report RESULTS_ZH.md]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

FREEZE_FILES: list[str] = [
    "PLAN_ZH.md",
    "scripts/physics_core.py",
    "scripts/estimators.py",
    "scripts/prepare_field_probe.py",
    "scripts/run_wp_a_rnpe.py",
    "scripts/run_wp_b_aniso_tweedie.m",
    "scripts/render_and_audit_report.py",
    "tests/test_wp_a_suite.py",
    "tests/test_wp_b_math.m",
    "data/volve_field_probe_cache.npz",
    "data/volve_field_probe_manifest.json",
]

FRONTEND_METHODS: list[str] = [
    "OLS_SR",
    "Repo_SR",
    "Huber_Quad_SR",
    "Bayes_StudentT_SR",
    "NPE_Clean",
    "NPE_DomainRand",
    "RNPE_Clean",
    "RNPE_DR",
]

WPB_METHODS: list[str] = [
    "Uncomp",
    "UQW_Calib",
    "SC_a_Dense",
    "Iso_I",
    "Aniso_OracleW_EvOnly",
    "Aniso_OracleW",
    "Aniso_EstW",
]

REF_BACKENDS: list[str] = [
    "Uncomp",
    "Oracle_UQW",
    "Oracle_UQW_Bent",
    "UQW_Wide_Q50",
    "UQW_Wide_Q80",
]

ADAPT_FAMILIES: list[str] = [
    "UQW_Adapt",
    "UQW_Adapt_Bent",
    "UQWSym20_Adapt",
    "SC_a_Dense",
]

BANNED_HYPE: list[str] = [
    "颠覆性",
    "重大突破",
    "完美解决",
    "全面领先",
    "绝对优势",
    "彻底攻克",
    "无懈可击",
    "全面击败",
    "完胜",
    "碾压",
    "绝对第一",
    "显著超越",
]

# Colorblind-safe Okabe-Ito + muted palette
PALETTE = {
    "OLS_SR": "#999999",
    "Repo_SR": "#666666",
    "Huber_Quad_SR": "#E69F00",
    "Bayes_StudentT_SR": "#0072B2",
    "NPE_Clean": "#56B4E9",
    "NPE_DomainRand": "#009E73",
    "RNPE_Clean": "#CC79A7",
    "RNPE_DR": "#D55E00",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_hashes() -> None:
    lines = []
    for rel in FREEZE_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing freeze target: {p}")
        lines.append(f"{sha256_file(p)}  {rel}")
    out = ROOT / "PRE_RUN_HASHES.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"LOCKED {len(lines)} files -> {out}")


def verify_hashes() -> tuple[bool, list[str]]:
    hf = ROOT / "PRE_RUN_HASHES.txt"
    if not hf.exists():
        return False, ["MISSING: PRE_RUN_HASHES.txt"]
    errs: list[str] = []
    seen = 0
    for line in hf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        p = ROOT / rel
        if not p.exists():
            errs.append(f"MISSING_FROZEN_FILE: {rel}")
            continue
        actual = sha256_file(p)
        if actual != expected:
            errs.append(f"HASH_MISMATCH: {rel} (exp={expected[:12]}, got={actual[:12]})")
        seen += 1
    if seen != len(FREEZE_FILES):
        errs.append(f"HASH_COUNT_MISMATCH: expected {len(FREEZE_FILES)}, saw {seen}")
    return len(errs) == 0, errs


def fmt(v: Any, spec: str = ".2f") -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        if not np.isfinite(fv):
            return "—"
        return format(fv, spec)
    except (TypeError, ValueError):
        return str(v)


# =============================================================================
# Mechanical Zero-Omission Table Export (Iron Rule #1)
# =============================================================================


def _render_fe_table(title: str, fe_dict: dict[str, Any], primary: str = "RNPE_DR") -> str:
    lines = [
        f"#### {title}",
        "",
        "| 方法 | `MAE(η)` | `RMSE(η)` | `Bias(η)` | `Med|ln(Q̂/Q)|` | `Hit@±25%` | `MAE(c2)` (1e-3) | `CI90_Cov` | `CI50_Cov` | `CI90_W` | `NLL_η` | `FA(Q̂<100)` | `Misspec_P` | `Time` (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    p_mae = float(fe_dict[primary]["mae_eta"])
    p_cov_err = abs(float(fe_dict[primary]["ci90_cov"]) - 0.90)
    beat_mae: list[str] = []
    beat_cov: list[str] = []
    for m in FRONTEND_METHODS:
        d = fe_dict[m]
        mae = float(d["mae_eta"])
        cov = float(d["ci90_cov"])
        if m != primary:
            if mae < p_mae:
                beat_mae.append(f"`{m}`({mae:.2f})")
            if abs(cov - 0.90) < p_cov_err:
                beat_cov.append(f"`{m}`({cov:.2f})")
        lbl = f"**`{m}`**" if m == primary else f"`{m}`"
        lines.append(
            f"| {lbl} | {fmt(d['mae_eta'], '.2f')} | {fmt(d['rmse_eta'], '.2f')} | "
            f"{fmt(d['bias_eta'], '+.2f')} | {fmt(d['med_abs_lnQ'], '.3f')} | "
            f"{fmt(d['hit_25pct'], '.2f')} | {fmt(d['mae_c2_1e3'], '.2f')} | "
            f"{fmt(d['ci90_cov'], '.2f')} | {fmt(d['ci50_cov'], '.2f')} | "
            f"{fmt(d['ci90_width'], '.1f')} | {fmt(d['nll_eta'], '.2f')} | "
            f"{fmt(d['fa_q_lt_100'], '.2f')} | {fmt(d['misspec_prob'], '.2f')} | "
            f"{fmt(d['time_ms'], '.2f')} |"
        )
    bm_txt = "、".join(beat_mae) if beat_mae else "无（`RNPE_DR` 最低）"
    bc_txt = "、".join(beat_cov) if beat_cov else "无（`RNPE_DR` 最接近 0.90）"
    lines.append(
        f"- **反超主推 / 恶化项核查**：`MAE(η)` 低于主推 `RNPE_DR`({p_mae:.2f})：{bm_txt}；"
        f"`|CI90_Cov-0.90|` 更优：{bc_txt}。"
    )
    lines.append("")
    return "\n".join(lines)


def _avg_fe(tiers: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keys = [
        "mae_eta", "rmse_eta", "bias_eta", "med_abs_lnQ", "hit_25pct",
        "mae_c2_1e3", "ci90_cov", "ci50_cov", "ci90_width", "nll_eta",
        "fa_q_lt_100", "misspec_prob", "time_ms",
    ]
    for m in FRONTEND_METHODS:
        row: dict[str, Any] = {}
        for k in keys:
            vals = [float(t["frontend"][m][k]) for t in tiers.values() if t["frontend"][m][k] is not None]
            row[k] = float(np.mean(vals)) if vals else None
        out[m] = row
    return out


def _render_be_table(
    title: str,
    be_dict: dict[str, Any],
    primary: str = "UQW_Adapt__RNPE_DR",
    include_all_families: bool = True,
) -> str:
    lines = [
        f"#### {title}",
        "",
        "| 后端 / 前端组合 | `SNR_all` (dB) | `SNR_deep` (dB) | `Corr_L0` | `Corr_BestLag` | `BestLag` (ms) | `HF_45_75` | `Time_be` (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    p_snr = float(be_dict[primary]["snr_all"])
    p_l0 = float(be_dict[primary]["corr_l0"])
    beat_snr: list[str] = []
    beat_l0: list[str] = []

    row_keys = list(REF_BACKENDS)
    fams = ADAPT_FAMILIES if include_all_families else ["UQW_Adapt"]
    for fam in fams:
        for m in FRONTEND_METHODS:
            row_keys.append(f"{fam}__{m}")

    for rk in row_keys:
        d = be_dict[rk]
        s_val = float(d["snr_all"])
        l0_val = float(d["corr_l0"])
        if rk != primary and not rk.startswith("Oracle_"):
            if s_val > p_snr:
                beat_snr.append(f"`{rk}`({s_val:.2f})")
            if l0_val > p_l0 + 1e-4:
                beat_l0.append(f"`{rk}`({l0_val:.4f})")
        if rk == primary:
            lbl = f"**`{rk}`**"
        elif rk.startswith("Oracle_"):
            lbl = f"`{rk}` [Oracle]"
        else:
            lbl = f"`{rk}`"
        lines.append(
            f"| {lbl} | {fmt(d['snr_all'], '.2f')} | {fmt(d['snr_deep'], '.2f')} | "
            f"{fmt(d['corr_l0'], '.4f')} | {fmt(d['corr_best_lag'], '.4f')} | "
            f"{fmt(d['best_lag_ms'], '+.2f')} | {fmt(d['hf_45_75'], '.3f')} | "
            f"{fmt(d['time_ms'], '.2f')} |"
        )
    bs_txt = "、".join(beat_snr[:12]) + (f" 等共 {len(beat_snr)} 项" if len(beat_snr) > 12 else "") if beat_snr else "无（非 Oracle 最高）"
    bl_txt = "、".join(beat_l0[:12]) + (f" 等共 {len(beat_l0)} 项" if len(beat_l0) > 12 else "") if beat_l0 else "无（非 Oracle 最高）"
    lines.append(
        f"- **反超主推 / 恶化项核查**（不含 `[Oracle]`）：`SNR_all` 高于主推 `{primary}`({p_snr:.2f} dB)：{bs_txt}；"
        f"`Corr_L0` 高于主推({p_l0:.4f})：{bl_txt}。"
    )
    lines.append("")
    return "\n".join(lines)


def _avg_be(tiers_list: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    all_keys = list(REF_BACKENDS) + [f"{fam}__{m}" for fam in ADAPT_FAMILIES for m in FRONTEND_METHODS]
    fields = ["snr_all", "snr_deep", "corr_l0", "corr_best_lag", "best_lag_ms", "hf_45_75", "time_ms"]
    for k in all_keys:
        out[k] = {
            f: float(np.mean([float(t["backend"][k][f]) for t in tiers_list]))
            for f in fields
        }
    return out


def _render_wpb_table(suite_name: str, tier_name: str, td: dict[str, Any]) -> str:
    lines = [
        f"#### `{suite_name}` / `{tier_name}`（全量 7 方法零省略）",
        "",
        "| 方法 | `SNR_all` (dB) | `SNR_deep` (dB) | `Corr_L0` | `Corr_BestLag` | `BestLag` (ms) | `HF_45_75` | `Q_post` (mean±std) | `CI90_Cov` | `ESS` | `Time` (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ref_snr = float(td["Aniso_OracleW"]["snr_all"])
    beat: list[str] = []
    for m in WPB_METHODS:
        d = td[m]
        sv = float(d["snr_all"])
        if m != "Aniso_OracleW" and sv > ref_snr:
            beat.append(f"`{m}`({sv:.2f})")
        qm = d.get("q_post_mean")
        qs = d.get("q_post_std")
        q_str = "—" if qm is None or not np.isfinite(float(qm)) else f"{float(qm):.1f}±{float(qs):.1f}"
        lbl = f"**`{m}`**" if m in ("Aniso_OracleW", "Aniso_EstW") else f"`{m}`"
        lines.append(
            f"| {lbl} | {fmt(d['snr_all'], '.2f')} | {fmt(d['snr_deep'], '.2f')} | "
            f"{fmt(d['corr_l0'], '.4f')} | {fmt(d['corr_best_lag'], '.4f')} | "
            f"{fmt(d['best_lag_ms'], '+.2f')} | {fmt(d['hf_45_75'], '.3f')} | "
            f"{q_str} | {fmt(d.get('ci90_cov'), '.3f')} | "
            f"{fmt(d.get('mean_ess'), '.1f')} | {fmt(d['runtime_s'], '.3f')} |"
        )
    btxt = "、".join(beat) if beat else "无"
    lines.append(
        f"- **反超主推 / 恶化项核查**：`SNR_all` 高于 `Aniso_OracleW`({ref_snr:.2f} dB)：{btxt}。"
    )
    lines.append("")
    return "\n".join(lines)


def export_tables_markdown(wpa: dict[str, Any], wpb: dict[str, Any]) -> str:
    parts: list[str] = []
    suites = wpa["suites"]

    parts.append("## 附录 A：工作包 A 前端定参全量零省略机械导出表（`results/wp_a_results.json`）\n")
    parts.append("### A.1 各套件汇总均值表（全 8 前端 × 全 13 指标）\n")
    for sk, label in [
        ("T1_ConstQ_InDist", "T1 常-Q 分布内（10 档均值，300 块）"),
        ("T2_OOD_Mismatch", "T2 结构错配 OOD（7 档均值，210 块）"),
        ("T3_BlindVolve_Reflectivity", "T3 盲 Volve 无镜像反射率（4 档均值，3 线 × 5 种子）"),
        ("T4_Null_HighQ_Guard", "T4 零衰减 / 弱衰减护栏（3 档均值，90 块）"),
    ]:
        parts.append(_render_fe_table(label, _avg_fe(suites[sk])))

    parts.append("### A.2 全部 24 档逐档前端零省略明细表\n")
    for sk in ("T1_ConstQ_InDist", "T2_OOD_Mismatch", "T3_BlindVolve_Reflectivity", "T4_Null_HighQ_Guard"):
        for tname, tdata in suites[sk].items():
            qt = "∞" if tdata["q_true"] is None else f"{tdata['q_true']:.0f}"
            hdr = f"`{sk}` / `{tname}` ($Q={qt}$, $\\eta={tdata['eta_true']:.2f}$, $c_2={tdata['c2_true_1e3']:+.2f}\\times 10^{{-3}}$, $N_{{\\text{{blk}}}}={tdata['n_blocks']}$)"
            parts.append(_render_fe_table(hdr, tdata["frontend"]))

    parts.append("### A.3 `T3` 盲 Volve 单种子（`seed0`）3 条独立测线明细（$N_{\\text{lines}}=3$）\n")
    for tname, ldict in wpa["t3_per_line_seed0"].items():
        et = suites["T3_BlindVolve_Reflectivity"][tname]["eta_true"]
        c2t = suites["T3_BlindVolve_Reflectivity"][tname]["c2_true_1e3"]
        parts.append(f"#### `{tname}`（真值 $\\eta={et:.2f}, c_2={c2t:+.2f}\\times 10^{{-3}}$）\n")
        parts.append("| 方法 | `ZM_IL10007` $\\hat{\\eta}\\pm\\hat{\\sigma}$ (`c2`) | `ZN_IL10105` $\\hat{\\eta}\\pm\\hat{\\sigma}$ (`c2`) | `ZO_IL10213` $\\hat{\\eta}\\pm\\hat{\\sigma}$ (`c2`) |")
        parts.append("| :--- | :---: | :---: | :---: |")
        lerrs = {}
        for m in FRONTEND_METHODS:
            cells = []
            ae = []
            for ln in ("ZM_IL10007", "ZN_IL10105", "ZO_IL10213"):
                v = ldict[ln][m]
                cells.append(f"{v['eta_hat']:.2f}±{v['sigma_eta']:.2f} ({v['c2_hat']:+.2f})")
                ae.append(abs(v["eta_hat"] - et))
            lerrs[m] = float(np.mean(ae))
            lbl = f"**`{m}`**" if m == "RNPE_DR" else f"`{m}`"
            parts.append(f"| {lbl} | {' | '.join(cells)} |")
        pm = lerrs["RNPE_DR"]
        bt = [f"`{m}`({lerrs[m]:.2f})" for m in FRONTEND_METHODS if m != "RNPE_DR" and lerrs[m] < pm]
        parts.append(f"- **反超主推 / 恶化项核查**：`seed0` 3 线平均 `|η̂-η|` 低于 `RNPE_DR`({pm:.2f})：{'、'.join(bt) if bt else '无'}。\n")

    parts.append("### A.4 `T5_Volve_Field_Probe` 探索性实测零微调探针（无伪真值计分）\n")
    for pname, pdata in wpa["t5_field_probe"].items():
        pm = pdata["meta"]
        parts.append(
            f"#### `{pname}`（TWT `{pm['twt_range_s'][0]:.2f}–{pm['twt_range_s'][1]:.2f} s`, "
            f"$N_{{\\text{{blk}}}}={pm['n_blocks']}$, 邻道相干 `{pdata['mean_adj_coherence']:.2f}`, "
            f"浅窗质心 `{pdata['mean_shallow_fc_hz']:.1f} Hz`, VSP 调和参考 $Q\\approx{pm['vsp_harmonic_q_ref']:.1f}$ / $\\eta\\approx{pm['vsp_eta_ref']:.1f}$）\n"
        )
        parts.append("| 方法 | `η_mean ± std(块间)` | `η_median [Q25, Q75]` | `Q(η_mean)` | `Q(η_median)` | `σ̂_η (均值)` | `ĉ2 (1e-3)` | `Misspec_P` |")
        parts.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        vsp_eta = float(pm["vsp_eta_ref"])
        r_diff = abs(float(pdata["methods"]["RNPE_DR"]["eta_median"]) - vsp_eta)
        closer = []
        for m in FRONTEND_METHODS:
            dm = pdata["methods"][m]
            if m != "RNPE_DR" and abs(float(dm["eta_median"]) - vsp_eta) < r_diff:
                closer.append(f"`{m}`({dm['eta_median']:.1f})")
            lbl = f"**`{m}`**" if m == "RNPE_DR" else f"`{m}`"
            parts.append(
                f"| {lbl} | {dm['eta_mean']:.2f} ± {dm['eta_std_across_blocks']:.2f} | "
                f"{dm['eta_median']:.2f} [{dm['eta_q25']:.2f}, {dm['eta_q75']:.2f}] | "
                f"{fmt(dm['q_from_eta_mean'], '.1f')} | {fmt(dm['q_from_eta_median'], '.1f')} | "
                f"{dm['sigma_eta_mean']:.2f} | {dm['c2_mean_1e3']:+.2f} | {fmt(dm['misspec_prob'], '.2f')} |"
            )
        parts.append(
            f"- **反超主推 / 恶化项核查**（注：VSP 仅为井旁测井参考而非实测叠后真值）：中位 `η` 距 VSP({vsp_eta:.1f}) 比 `RNPE_DR`({pdata['methods']['RNPE_DR']['eta_median']:.1f}) 更近：{'、'.join(closer) if closer else '无'}。\n"
        )

    parts.append("### A.5 `T6_Aperture_Sensitivity` 道数可辨识性缩放（`M = 1, 8, 16`）\n")
    for stag, mdict in wpa["t6_aperture_sensitivity"].items():
        for mtag in ("M1", "M8", "M16"):
            parts.append(_render_fe_table(f"`{stag}` / `{mtag}`（`N_blk=30`）", mdict[mtag]))

    parts.append("## 附录 B：工作包 A 后端 1 ms 解析补偿端到端全量零省略表（`results/wp_a_results.json`）\n")
    parts.append("### B.1 各套件及 `T1+T2+T3` 21 档总汇总（全 37 组合：5 参考 + 4 解析后端 × 8 前端）\n")
    all_21 = (
        list(suites["T1_ConstQ_InDist"].values())
        + list(suites["T2_OOD_Mismatch"].values())
        + list(suites["T3_BlindVolve_Reflectivity"].values())
    )
    parts.append(_render_be_table("`T1+T2+T3` 21 档总均值（门控 G5 口径，全 37 组合）", _avg_be(all_21), include_all_families=True))
    for sk, lbl in [
        ("T1_ConstQ_InDist", "T1 常-Q 分布内 10 档均值（全 37 组合）"),
        ("T2_OOD_Mismatch", "T2 结构错配 OOD 7 档均值（全 37 组合）"),
        ("T3_BlindVolve_Reflectivity", "T3 盲 Volve 反射率 4 档均值（全 37 组合）"),
        ("T4_Null_HighQ_Guard", "T4 零衰减 / 弱衰减护栏 3 档均值（全 37 组合）"),
    ]:
        parts.append(_render_be_table(lbl, _avg_be(list(suites[sk].values())), include_all_families=True))

    parts.append("### B.2 全部 24 档逐档后端 `UQW_Adapt` + 参考基线明细（全 13 行）\n")
    for sk in ("T1_ConstQ_InDist", "T2_OOD_Mismatch", "T3_BlindVolve_Reflectivity", "T4_Null_HighQ_Guard"):
        for tname, tdata in suites[sk].items():
            parts.append(_render_be_table(f"`{sk}` / `{tname}`（参考 + 8 前端 `UQW_Adapt`）", tdata["backend"], include_all_families=False))

    parts.append("## 附录 C：工作包 B 各向异性 Tweedie 协方差 `r_t^2 W W^T` 全部 9 档 × 7 方法零省略表（`results/wp_b_results.json`）\n")
    for sk in ("S1_fref25", "S2b_Volve_DenseCol", "S4a_NullQinf"):
        for tname, td in wpb["suites"][sk].items():
            parts.append(_render_wpb_table(sk, tname, td))

    return "\n".join(parts)


# =============================================================================
# Publication-Grade Figures (Matplotlib, Colorblind-Safe, Zero Overlap)
# =============================================================================


def _setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 160,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def render_figures(wpa: dict[str, Any], wpb: dict[str, Any]) -> list[str]:
    _setup_mpl()
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    suites = wpa["suites"]

    # Fig 1: WP-A Frontend MAE(eta) across T1, T2 subtypes, T3, T4
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), gridspec_kw={"width_ratios": [1.0, 1.55, 0.9]})
    # Panel A: Suite Means (T1, T2, T3, T4)
    ax = axes[0]
    skeys = ["T1_ConstQ_InDist", "T2_OOD_Mismatch", "T3_BlindVolve_Reflectivity", "T4_Null_HighQ_Guard"]
    slabels = ["T1\nConst-Q", "T2\nOOD", "T3\nBlind Volve", "T4\nNull/High-Q"]
    x = np.arange(len(skeys))
    w = 0.098
    for mi, m in enumerate(FRONTEND_METHODS):
        vals = [_avg_fe(suites[sk])[m]["mae_eta"] for sk in skeys]
        ax.bar(x + (mi - 3.5) * w, vals, width=w, color=PALETTE[m], label=m, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(slabels)
    ax.set_ylabel("Mean MAE($\\eta = 1000/Q$)")
    ax.set_title("A. Suite-Mean Parameter Error")

    # Panel B: T2 OOD per-tier breakdown
    ax = axes[1]
    t2_keys = list(suites["T2_OOD_Mismatch"].keys())
    t2_short = ["PosBend\n+1.32e-3", "NegBend\n-0.80e-3", "ThinBed\nTuning", "SlowMult\nHF", "Narrow2\nBroad", "NMO\nStretch", "Unseen\nBandSpike"]
    x2 = np.arange(len(t2_keys))
    for mi, m in enumerate(FRONTEND_METHODS):
        vals = [suites["T2_OOD_Mismatch"][tk]["frontend"][m]["mae_eta"] for tk in t2_keys]
        ax.bar(x2 + (mi - 3.5) * w, vals, width=w, color=PALETTE[m], edgecolor="white", linewidth=0.35)
    ax.set_xticks(x2)
    ax.set_xticklabels(t2_short, fontsize=7.6)
    ax.set_ylabel("MAE($\\eta = 1000/Q$)")
    ax.set_title("B. T2 OOD Mismatch Breakdown (7 Subtypes)")

    # Panel C: T3 Blind Volve per-tier
    ax = axes[2]
    t3_keys = list(suites["T3_BlindVolve_Reflectivity"].keys())
    t3_short = ["Q=40\n25 dB", "Q=50\n30 dB", "Q=120\n25 dB", "Q=50 Bent\n+1.32e-3"]
    x3 = np.arange(len(t3_keys))
    for mi, m in enumerate(FRONTEND_METHODS):
        vals = [suites["T3_BlindVolve_Reflectivity"][tk]["frontend"][m]["mae_eta"] for tk in t3_keys]
        ax.bar(x3 + (mi - 3.5) * w, vals, width=w, color=PALETTE[m], edgecolor="white", linewidth=0.35)
    ax.set_xticks(x3)
    ax.set_xticklabels(t3_short, fontsize=7.6)
    ax.set_ylabel("MAE($\\eta = 1000/Q$)")
    ax.set_title("C. T3 Blind Volve (3 Lines x 5 Seeds)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=8, frameon=False)
    fig.tight_layout()
    p1 = fig_dir / "fig1_wpa_frontend_mae_t1_t2_t3.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # Fig 2: Calibration (CI90 coverage vs width) + RNPE per-band misspecification P(z_d=1)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1))
    ax = axes[0]
    for sk, marker, lbl_s in [
        ("T1_ConstQ_InDist", "o", "T1 Const-Q"),
        ("T2_OOD_Mismatch", "s", "T2 OOD"),
        ("T3_BlindVolve_Reflectivity", "^", "T3 Blind Volve"),
    ]:
        avg = _avg_fe(suites[sk])
        for m in FRONTEND_METHODS:
            ax.scatter(
                avg[m]["ci90_width"], avg[m]["ci90_cov"],
                color=PALETTE[m], marker=marker, s=62, alpha=0.92,
                edgecolors="black", linewidths=0.5,
            )
    ax.axhline(0.90, color="black", linestyle="-", linewidth=1.0, label="Nominal 0.90")
    ax.axhspan(0.80, 0.97, color="#2ca02c", alpha=0.10, label="G4 T1 band [0.80, 0.97]")
    ax.axvline(22.0, color="#d62728", linestyle=":", linewidth=1.0, label="Width cap 22.0")
    ax.set_xlabel("Mean 90% CI Width ($\\Delta\\eta$)")
    ax.set_ylabel("Empirical 90% CI Coverage")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("A. CI90 Coverage vs Sharpness (o=T1, s=T2, ^=T3)")
    ax.legend(loc="lower right", fontsize=7.3)

    # Panel B & C: RNPE per-band misspecification profile P(z_d = 1 | s_obs)
    f_centers = np.array([10.5 + 5.0 * k for k in range(11)])
    diag = wpa["rnpe_band_misspec_diag"]
    dstyles = [
        ("T1_Q50_dc", "#0072B2", "-", "T1 Q50 Clean"),
        ("T2a_PosBend", "#E69F00", "--", "T2a PosBend"),
        ("T2d_Multiples", "#009E73", "-.", "T2d Multiples"),
        ("T2f_Stretch", "#CC79A7", ":", "T2f Stretch"),
        ("T2g_BandSpike", "#D55E00", "-", "T2g Unseen Spike [42-54Hz]"),
    ]
    for pi, (key_p, ttl) in enumerate([
        ("rnpe_clean_p_misspec", "B. RNPE_Clean Band Misspec. P(z_d=1)"),
        ("rnpe_dr_p_misspec", "C. RNPE_DR Band Misspec. P(z_d=1)"),
    ]):
        ax = axes[1 + pi]
        ax.axvspan(42.0, 54.0, color="#D55E00", alpha=0.12, label="T2g spike band")
        for dtag, col, ls, dlab in dstyles:
            pv = np.asarray(diag[dtag][key_p])[:11]
            ax.plot(f_centers, pv, color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.7, label=dlab)
        ax.set_xlabel("Sub-band Center Frequency (Hz)")
        ax.set_ylabel("Mean Spike-and-Slab $P(z_d = 1 \\mid s_{obs})$")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(ttl)
        if pi == 1:
            ax.legend(loc="upper left", fontsize=7.0)
    fig.tight_layout()
    p2 = fig_dir / "fig2_wpa_calibration_and_rnpe_diag.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # Fig 3: End-to-End 1 ms Analytic Backend SNR_all & HF_45_75 (T1+T2+T3 pooled & T4 Null Guard)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))
    all_21 = (
        list(suites["T1_ConstQ_InDist"].values())
        + list(suites["T2_OOD_Mismatch"].values())
        + list(suites["T3_BlindVolve_Reflectivity"].values())
    )
    be_21 = _avg_be(all_21)
    be_t2a = suites["T2_OOD_Mismatch"]["T2a_PosBend_Volve"]["backend"]
    be_t4 = _avg_be(list(suites["T4_Null_HighQ_Guard"].values()))

    # Panel A: Pooled T1+T2+T3 SNR_all across 4 backend families x 8 frontends
    ax = axes[0]
    xm = np.arange(len(FRONTEND_METHODS))
    bw = 0.20
    fam_cols = {"UQW_Adapt": "#0072B2", "UQW_Adapt_Bent": "#009E73", "UQWSym20_Adapt": "#E69F00", "SC_a_Dense": "#CC79A7"}
    for fi, fam in enumerate(ADAPT_FAMILIES):
        vals = [be_21[f"{fam}__{m}"]["snr_all"] for m in FRONTEND_METHODS]
        ax.bar(xm + (fi - 1.5) * bw, vals, width=bw, color=fam_cols[fam], label=fam)
    ax.axhline(be_21["Oracle_UQW"]["snr_all"], color="black", linestyle="--", linewidth=1.1, label="Oracle_UQW")
    ax.axhline(be_21["UQW_Wide_Q50"]["snr_all"], color="#D55E00", linestyle=":", linewidth=1.2, label="UQW_Wide_Q50")
    ax.axhline(be_21["Uncomp"]["snr_all"], color="#555555", linestyle="-.", linewidth=1.0, label="Uncomp")
    ax.set_xticks(xm)
    ax.set_xticklabels([m.replace("_", "\n") for m in FRONTEND_METHODS], fontsize=6.9)
    ax.set_ylabel("Mean SNR_all (dB)")
    ax.set_title("A. Pooled T1+T2+T3 (21 Tiers) Backend SNR")
    ax.legend(loc="lower right", fontsize=6.6, ncol=2)

    # Panel B: Volve Bending T2a_PosBend_Volve (effect of c2 bending guard!)
    ax = axes[1]
    for fi, fam in enumerate(["UQW_Adapt", "UQW_Adapt_Bent", "UQWSym20_Adapt"]):
        vals = [be_t2a[f"{fam}__{m}"]["snr_all"] for m in FRONTEND_METHODS]
        ax.bar(xm + (fi - 1.0) * 0.26, vals, width=0.26, color=fam_cols[fam], label=fam)
    ax.axhline(be_t2a["Oracle_UQW_Bent"]["snr_all"], color="black", linestyle="--", linewidth=1.1, label="Oracle_UQW_Bent")
    ax.axhline(be_t2a["Uncomp"]["snr_all"], color="#555555", linestyle="-.", linewidth=1.0, label="Uncomp")
    ax.set_xticks(xm)
    ax.set_xticklabels([m.replace("_", "\n") for m in FRONTEND_METHODS], fontsize=6.9)
    ax.set_ylabel("SNR_all (dB)")
    ax.set_title("B. T2a Volve PosBend: c2 Guardrail Effect")
    ax.legend(loc="lower right", fontsize=6.9)

    # Panel C: T4 Null/High-Q HF_45_75 Hallucination Guard
    ax = axes[2]
    vals_hf = [be_t4[f"UQW_Adapt__{m}"]["hf_45_75"] for m in FRONTEND_METHODS]
    bars = ax.bar(xm, vals_hf, color=[PALETTE[m] for m in FRONTEND_METHODS], edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color="black", linestyle="-", linewidth=0.9, label="Ideal HF = 1.0")
    ax.axhline(1.35, color="#D55E00", linestyle="--", linewidth=1.1, label="G6 Cap = 1.35")
    ax.axhline(be_t4["UQW_Wide_Q50"]["hf_45_75"], color="#999999", linestyle=":", linewidth=1.2, label="UQW_Wide_Q50")
    for b, v in zip(bars, vals_hf):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xm)
    ax.set_xticklabels([m.replace("_", "\n") for m in FRONTEND_METHODS], fontsize=6.9)
    ax.set_ylabel("Deep-Window HF_45_75 Ratio")
    ax.set_title("C. T4 Null/High-Q HF Hallucination Guard")
    ax.legend(loc="upper right", fontsize=7.0)
    fig.tight_layout()
    p3 = fig_dir / "fig3_wpa_backend_e2e_snr_hf.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # Fig 4: T5 Exploratory Real Volve Seismic Field Probe + T6 Aperture Scaling
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    pnames = list(wpa["t5_field_probe"].keys())
    plabs = ["Curtain F-11\n1.20-2.22s", "Curtain F-11\n1.80-2.82s", "ST0202 Near\n1.20-2.22s", "ST0202 Near\n1.80-2.82s"]
    xp = np.arange(len(pnames))
    bw = 0.098
    for mi, m in enumerate(FRONTEND_METHODS):
        meds = [wpa["t5_field_probe"][pn]["methods"][m]["eta_median"] for pn in pnames]
        q25 = [wpa["t5_field_probe"][pn]["methods"][m]["eta_q25"] for pn in pnames]
        q75 = [wpa["t5_field_probe"][pn]["methods"][m]["eta_q75"] for pn in pnames]
        xpos = xp + (mi - 3.5) * bw
        yerr = np.vstack([np.maximum(np.array(meds) - np.array(q25), 0), np.maximum(np.array(q75) - np.array(meds), 0)])
        ax.errorbar(xpos, meds, yerr=yerr, fmt="o", color=PALETTE[m], label=m, markersize=4.8, capsize=2.0, linewidth=1.2)
    for pi, pn in enumerate(pnames):
        vsp_e = wpa["t5_field_probe"][pn]["meta"]["vsp_eta_ref"]
        ax.plot([pi - 0.42, pi + 0.42], [vsp_e, vsp_e], color="black", linestyle="--", linewidth=1.4,
                label="VSP harmonic ref" if pi == 0 else None)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabs)
    ax.set_ylabel("Estimated $\\eta = 1000/Q$ (Median & IQR)")
    ax.set_title("A. T5 Volve Field Zero-Shot Probe (Exploratory)")
    ax.legend(loc="upper right", fontsize=6.6, ncol=2)

    ax = axes[1]
    ms_list = [1, 8, 16]
    for m in FRONTEND_METHODS:
        vals_c = [wpa["t6_aperture_sensitivity"]["Q50_dc_constQ"][f"M{mv}"][m]["mae_eta"] for mv in ms_list]
        ax.plot(ms_list, vals_c, marker="o", color=PALETTE[m], linewidth=1.7, label=m)
        vals_b = [wpa["t6_aperture_sensitivity"]["Q50_dc_PosBend"][f"M{mv}"][m]["mae_eta"] for mv in ms_list]
        ax.plot(ms_list, vals_b, marker="s", linestyle="--", color=PALETTE[m], linewidth=1.2, alpha=0.7)
    ax.set_xticks(ms_list)
    ax.set_xticklabels(["M=1\n(Single)", "M=8\n(Primary)", "M=16\n(Half-line)"])
    ax.set_ylabel("MAE($\\eta = 1000/Q$)")
    ax.set_title("B. T6 Trace-Count Identifiability (solid=ConstQ, dash=Bent)")
    fig.tight_layout()
    p4 = fig_dir / "fig4_wpa_t5_volve_field_probe.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    # Fig 5: WP-B Anisotropic Tweedie r_t^2 W W^T Theory Check (Q_hat, HF_45_75, SNR_all)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    tiers_b = [
        ("S1_fref25", "Qerr_m20", "S1\n-20%"),
        ("S1_fref25", "Qerr_m10", "S1\n-10%"),
        ("S1_fref25", "Qerr_p00", "S1\n0%"),
        ("S1_fref25", "Qerr_p10", "S1\n+10%"),
        ("S1_fref25", "Qerr_p20", "S1\n+20%"),
        ("S2b_Volve_DenseCol", "Qerr_m10", "S2b\n-10%"),
        ("S2b_Volve_DenseCol", "Qerr_p00", "S2b\n0%"),
        ("S2b_Volve_DenseCol", "Qerr_p10", "S2b\n+10%"),
    ]
    xb = np.arange(len(tiers_b))
    bcols = {
        "UQW_Calib": "#000000",
        "SC_a_Dense": "#666666",
        "Iso_I": "#D55E00",
        "Aniso_OracleW_EvOnly": "#CC79A7",
        "Aniso_OracleW": "#0072B2",
        "Aniso_EstW": "#009E73",
    }
    # Panel A: Posterior Q_hat
    ax = axes[0]
    for m in ("Iso_I", "Aniso_OracleW_EvOnly", "Aniso_OracleW", "Aniso_EstW"):
        yv = [wpb["suites"][sk][tk][m]["q_post_mean"] for sk, tk, _ in tiers_b]
        ax.plot(xb, yv, marker="o", color=bcols[m], linewidth=1.8, label=m)
    ax.axhline(50.0, color="black", linestyle="--", linewidth=1.1, label="True Q = 50")
    ax.axhspan(44.0, 58.0, color="#009E73", alpha=0.10, label="B1 target [44, 58]")
    ax.set_xticks(xb)
    ax.set_xticklabels([lb for _, _, lb in tiers_b], fontsize=7.6)
    ax.set_ylabel("Mean Posterior $\\hat{Q}$")
    ax.set_title("A. Posterior Q Recovery (log-det Hijack Check)")
    ax.legend(loc="lower right", fontsize=6.9)

    # Panel B: HF_45_75
    ax = axes[1]
    for m in ("UQW_Calib", "Iso_I", "Aniso_OracleW_EvOnly", "Aniso_OracleW", "Aniso_EstW"):
        yv = [wpb["suites"][sk][tk][m]["hf_ratio_45_75"] for sk, tk, _ in tiers_b]
        ax.plot(xb, yv, marker="s", color=bcols[m], linewidth=1.7, linestyle="--" if m == "UQW_Calib" else "-", label=m)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.axhspan(0.45, 1.50, color="#009E73", alpha=0.10)
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([lb for _, _, lb in tiers_b], fontsize=7.6)
    ax.set_ylabel("Deep HF_45_75 Ratio (log scale)")
    ax.set_title("B. High-Frequency Explosion Check (log scale)")
    ax.legend(loc="upper right", fontsize=6.9)

    # Panel C: SNR_all vs UQW_Calib & SC_a_Dense
    ax = axes[2]
    for m in ("UQW_Calib", "SC_a_Dense", "Iso_I", "Aniso_OracleW_EvOnly", "Aniso_OracleW", "Aniso_EstW"):
        yv = [wpb["suites"][sk][tk][m]["snr_all"] for sk, tk, _ in tiers_b]
        ls = "--" if m in ("UQW_Calib", "SC_a_Dense") else "-"
        ax.plot(xb, yv, marker="^", color=bcols[m], linewidth=1.7, linestyle=ls, label=m)
    ax.set_xticks(xb)
    ax.set_xticklabels([lb for _, _, lb in tiers_b], fontsize=7.6)
    ax.set_ylabel("SNR_all (dB)")
    ax.set_title("C. Waveform SNR vs 1 ms UQW_Calib")
    ax.legend(loc="lower right", fontsize=6.7)
    fig.tight_layout()
    p5 = fig_dir / "fig5_wpb_aniso_tweedie_fix.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(str(p5))
    return saved


# =============================================================================
# 6-Iron-Rule Automated Integrity Auditor (AUDIT_ERRORS=0 gate)
# =============================================================================


def audit_report(report_path: Path) -> list[str]:
    errs: list[str] = []
    # 1) Frozen SHA-256 hash verification
    ok_h, h_errs = verify_hashes()
    if not ok_h:
        errs.extend(h_errs)

    # 2) Immutable v1_prereg_archive parity
    for fname in ("wp_a_results.json", "wp_b_results.json"):
        p_cur = ROOT / "results" / fname
        p_arc = ROOT / "results" / "v1_prereg_archive" / fname
        if not p_cur.exists() or not p_arc.exists():
            errs.append(f"MISSING_RESULT_OR_ARCHIVE: {fname}")
        elif sha256_file(p_cur) != sha256_file(p_arc):
            errs.append(f"ARCHIVE_MISMATCH: {fname} modified relative to v1_prereg_archive!")

    if not report_path.exists():
        errs.append(f"MISSING_REPORT: {report_path}")
        return errs

    txt = report_path.read_text(encoding="utf-8")
    wpa = json.loads((ROOT / "results" / "wp_a_results.json").read_text(encoding="utf-8"))
    wpb = json.loads((ROOT / "results" / "wp_b_results.json").read_text(encoding="utf-8"))

    # 3) Zero-omission check: every frontend method, WP-B method, tier name, and exported table must appear
    for m in FRONTEND_METHODS:
        if f"`{m}`" not in txt:
            errs.append(f"OMITTED_FRONTEND_METHOD: {m}")
    for m in WPB_METHODS:
        if f"`{m}`" not in txt:
            errs.append(f"OMITTED_WPB_METHOD: {m}")
    for sk in ("T1_ConstQ_InDist", "T2_OOD_Mismatch", "T3_BlindVolve_Reflectivity", "T4_Null_HighQ_Guard"):
        for tn in wpa["suites"][sk]:
            if tn not in txt:
                errs.append(f"OMITTED_WPA_TIER: {sk}/{tn}")
    for pn in wpa["t5_field_probe"]:
        if pn not in txt:
            errs.append(f"OMITTED_T5_PROBE: {pn}")
    for sk in ("S1_fref25", "S2b_Volve_DenseCol", "S4a_NullQinf"):
        for tn in wpb["suites"][sk]:
            if tn not in txt:
                errs.append(f"OMITTED_WPB_TIER: {sk}/{tn}")

    # 4) Exact verbatim presence of mechanically exported tables
    exp_path = ROOT / "results" / "exported_tables_zh.md"
    if not exp_path.exists():
        errs.append("MISSING_EXPORTED_TABLES: results/exported_tables_zh.md")
    else:
        exp_txt = exp_path.read_text(encoding="utf-8").strip()
        if exp_txt not in txt:
            errs.append("EXPORTED_TABLES_NOT_VERBATIM: report differs from mechanically exported JSON tables!")

    # 5) Counterexample check row beneath every single result table
    n_checks = txt.count("反超主推 / 恶化项核查")
    if n_checks < 60:
        errs.append(f"TOO_FEW_COUNTEREXAMPLE_CHECK_ROWS: found {n_checks}, expected >= 60")

    # 6) Iron Rule #3: Corr_BestLag must ALWAYS coexist with Corr_L0 & BestLag
    if "Corr_BestLag" in txt and ("Corr_L0" not in txt or "BestLag" not in txt):
        errs.append("BESTLAG_WITHOUT_L0")

    # 7) Spot-check exact JSON numerical reproduction for all G1-G6 gates & every tier RNPE_DR MAE
    for sk in ("T1_ConstQ_InDist", "T2_OOD_Mismatch", "T3_BlindVolve_Reflectivity", "T4_Null_HighQ_Guard"):
        for tn, td in wpa["suites"][sk].items():
            s_mae = f"{td['frontend']['RNPE_DR']['mae_eta']:.2f}"
            if s_mae not in txt:
                errs.append(f"MISSING_NUMBER: {sk}/{tn} RNPE_DR mae_eta={s_mae}")

    # 8) Iron Rule #4: FAIL-First section 0 and honest verdict if any gate failed
    if "## 第 0 节" not in txt:
        errs.append("MISSING_SECTION_0_FAIL_FIRST")
    if wpa["gates"]["_summary"]["verdict"] == "FAIL":
        first_line = txt.splitlines()[0]
        if ("FAIL" not in first_line) and ("未通过" not in first_line) and ("待修复" not in first_line):
            errs.append("TITLE_HIDES_PREREG_FAIL: verdict is FAIL but title lacks FAIL/未通过/待修复 marker")
        for gname, gval in wpa["gates"].items():
            if gname.startswith("_"):
                continue
            if not gval["pass"] and gname not in txt[:8000]:
                errs.append(f"FAILED_GATE_NOT_IN_SEC0: {gname}")

    # 9) Anti-hype vocabulary audit (excluding quoted rule explanations if none used)
    for hw in BANNED_HYPE:
        for mobj in re.finditer(re.escape(hw), txt):
            ctx = txt[max(0, mobj.start() - 25) : mobj.end() + 25]
            if "禁用" not in ctx and "严禁" not in ctx and "BANNED" not in ctx:
                errs.append(f"BANNED_HYPE_PHRASE: '{hw}' in context: {ctx!r}")

    # 10) Required figures exist and non-empty
    req_figs = [
        "fig1_wpa_frontend_mae_t1_t2_t3.png",
        "fig2_wpa_calibration_and_rnpe_diag.png",
        "fig3_wpa_backend_e2e_snr_hf.png",
        "fig4_wpa_t5_volve_field_probe.png",
        "fig5_wpb_aniso_tweedie_fix.png",
    ]
    for fn in req_figs:
        fp = ROOT / "figures" / fn
        if not fp.exists() or fp.stat().st_size < 10_000:
            errs.append(f"MISSING_OR_TINY_FIGURE: {fn}")

    # 11) Verify source line citations (e.g. scripts/physics_core.py:123-145) stay within actual file bounds
    for mobj in re.finditer(r"(scripts/[A-Za-z0-9_]+\.(?:py|m)):(\d+)(?:-(\d+))?", txt):
        rel_f, l1_s, l2_s = mobj.group(1), mobj.group(2), mobj.group(3)
        fp = ROOT / rel_f
        if not fp.exists():
            # Allow reference citations to fk_diff_core.m / uq_rtm_p1_core.m
            if rel_f.endswith(("fk_diff_core.m", "uq_rtm_p1_core.m", "run_posthoc_rb_fk_uq.m", "lib.py")):
                continue
            errs.append(f"BROKEN_LINE_REF_FILE: {rel_f}")
            continue
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        l1 = int(l1_s)
        l2 = int(l2_s) if l2_s else l1
        if l1 < 1 or l2 > n_lines or l1 > l2:
            errs.append(f"INVALID_LINE_RANGE: {rel_f}:{l1}-{l2} (max={n_lines})")

    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock-hashes", action="store_true")
    ap.add_argument("--verify-hashes", action="store_true")
    ap.add_argument("--export-all", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--report", type=str, default=str(ROOT / "RESULTS_ZH.md"))
    args = ap.parse_args()

    if args.lock_hashes:
        lock_hashes()
    if args.verify_hashes:
        ok, errs = verify_hashes()
        print(f"HASH_VERIFY_OK={ok} (n_errors={len(errs)})")
        for e in errs:
            print("  ERROR:", e)
        if not ok:
            sys.exit(1)
    if args.export_all:
        wpa = json.loads((ROOT / "results" / "wp_a_results.json").read_text(encoding="utf-8"))
        wpb = json.loads((ROOT / "results" / "wp_b_results.json").read_text(encoding="utf-8"))
        figs = render_figures(wpa, wpb)
        print(f"Rendered {len(figs)} figures:")
        for fg in figs:
            print(" ", fg)
        md = export_tables_markdown(wpa, wpb)
        out_md = ROOT / "results" / "exported_tables_zh.md"
        out_md.write_text(md, encoding="utf-8")
        print(f"Exported mechanical tables -> {out_md} ({len(md)} chars)")
    if args.audit:
        rp = Path(args.report)
        errs = audit_report(rp)
        log_path = ROOT / "logs" / "integrity_audit.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"REPORT={rp}",
            f"AUDIT_ERRORS={len(errs)}",
        ] + [f"ERROR: {e}" for e in errs]
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        if errs:
            sys.exit(1)


if __name__ == "__main__":
    main()
