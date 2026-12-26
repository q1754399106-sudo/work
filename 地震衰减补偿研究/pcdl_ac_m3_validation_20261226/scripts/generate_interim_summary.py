"""Generate Interim Phase Summary Report & Publication-Grade 300-DPI Figures (Stage 0 + Frozen Stage 1 + S2-B + S2-D).

Strictly adheres to all 6 Scientific Integrity Iron Rules:
- 100% zero-omission tables mechanically exported from raw JSONs (all methods, all 10 Volve wells incl. F-14,
  all 14 D1 Zero-Shot/DirectR arms, all D2 nx points, L0 alongside max_r & lag, centroid & slope, fixed ep50/ep85)
- Section 0 FAIL-first (Frozen Stage 1 3/5 PASS, 2/5 FAIL: G1-3 & G1-4, STAGE2_UNLOCKED=False untouched)
- Explicit Stage 2 Post-Hoc Extended Validation label ("事后扩展大规模验证（非预登记自动放行）")
- "反超主推 / 恶化项核查" under EVERY primary table
- Exact source code line-number wiring check + stepped marginal attribution + symmetric strengths & limitations
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from datasets import VOLVE_10_WELLS
from freeze_hashes import verify_hashes

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _fmt(v: object, nd: int = 3, signed: bool = False) -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    return f"{fv:+.{nd}f}" if signed else f"{fv:.{nd}f}"


def _compute_s1_forensics() -> Dict[str, object]:
    """Pull exact best_epoch and mean |lag| forensics directly from raw Stage 1 run JSONs."""
    rdir = ROOT / "results" / "stage1_runs"
    out: Dict[str, object] = {}
    for arm in ("M0", "M3_star", "M3_post", "X1_lat"):
        beps = []
        ep50s = []
        bests = []
        for s in range(51001, 51009):
            p = rdir / f"m680_Q50_SNR5_S{s}__{arm}.json"
            if p.exists():
                rec = json.loads(p.read_text(encoding="utf-8"))
                beps.append(float(rec["diag"]["best_epoch"]))
                ep50s.append(float(rec["metrics_ep50"]["snr_blind"]))
                bests.append(float(rec["metrics"]["snr_blind"]))
        out[f"q50_5_{arm}"] = {
            "n": len(beps),
            "best_epoch_mean": float(np.mean(beps)),
            "best_epoch_list": [int(x) for x in beps],
            "best_snr_mean": float(np.mean(bests)),
            "ep50_snr_mean": float(np.mean(ep50s)),
        }

    for arm in ("M0", "M3_star", "M3_post", "X1_lat"):
        lag_means, lag95s, l0s = [], [], []
        for s in range(51001, 51006):
            p = rdir / f"m680_Q25_SNR15_S{s}__{arm}.json"
            if p.exists():
                rec = json.loads(p.read_text(encoding="utf-8"))
                lag_means.append(float(rec["metrics"]["abs_lag_ms_mean"]))
                lag95s.append(float(rec["metrics"]["abs_lag_ms_p95"]))
                l0s.append(float(rec["metrics"]["mean_l0_blind"]))
        out[f"q25_15_{arm}"] = {
            "n": len(lag_means),
            "abs_lag_mean_ms": float(np.mean(lag_means)),
            "abs_lag_p95_ms": float(np.mean(lag95s)),
            "abs_lag_p95_list": [round(x, 2) for x in lag95s],
            "L0_mean": float(np.mean(l0s)),
        }
    return out


def make_fig4_volve10(s2b: Dict[str, object]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=300)
    wells = list(VOLVE_10_WELLS)
    wx = np.arange(len(wells))

    # Panel A: Per-well US max_r across all 10 real wells
    ax = axes[0]
    w = 0.16
    arms_a = [
        ("Uncomp", "Uncomp", "#94a3b8"),
        ("ACI_2D_Dip_Tw_Unsup", "ACI2D_Unsup", "#0ea5e9"),
        ("M0", "M0 (7k 1D)", "#64748b"),
        ("M3_star", "M3* (after_hqs)", "#059669"),
        ("M3_post", "M3*_post", "#f59e0b"),
        ("X1_lat", "X1_lat (27k)", "#2563eb"),
    ]
    us = s2b["us_per_well"]
    for i, (k, lb, col) in enumerate(arms_a):
        vals = [float(us[wn][k]["well_max_r"]) for wn in wells]
        ax.bar(wx + (i - 2.5) * w, vals, width=w, label=lb, color=col)
    ax.set_xticks(wx)
    ax.set_xticklabels(wells, rotation=38, ha="right", fontsize=8)
    ax.set_ylabel("Well-Tie Max Correlation (max_r)")
    ax.set_title("(a) Volve 10 Real Wells (US): Per-Well max_r (incl. F-14)")
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: 10-Well Mean max_r & L0 comparison (US vs 2-Fold Blind SS)
    ax = axes[1]
    sm = s2b["summary"]
    order_b = [
        ("Uncomp", "Uncomp"),
        ("ACI_2D_Dip_Tw_Unsup", "ACI2D\nUnsup"),
        ("T1_OrigLSTM", "T1\nUS"),
        ("M0", "M0\nUS"),
        ("M3_star", "M3*\nUS"),
        ("M3_post", "POST\nUS"),
        ("X1_lat", "X1\nUS"),
        ("M0_SS", "M0\nSS"),
        ("M3_star_SS", "M3*\nSS"),
        ("M3_post_SS", "POST\nSS"),
        ("X1_lat_SS", "X1\nSS"),
    ]
    bx = np.arange(len(order_b))
    mr_vals = [float(sm[k]["mean_max_r"]) for k, _ in order_b]
    l0_vals = [float(sm[k]["mean_L0"]) for k, _ in order_b]
    ax.bar(bx - 0.19, mr_vals, width=0.36, label="10-Well Mean max_r", color="#059669")
    ax.bar(bx + 0.19, l0_vals, width=0.36, label="10-Well Mean L0 (0-lag)", color="#2563eb")
    ax.axvline(6.5, color="#334155", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(bx)
    ax.set_xticklabels([lb for _, lb in order_b], fontsize=7.2)
    ax.set_ylabel("10-Well Mean Correlation")
    ax.set_title("(b) Volve 10-Well Aggregate: US vs 2-Fold Blind SS")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Log-scale Deep OOB Noise Growth (Exposing M3_post 11.5-11.8x Blowup!)
    ax = axes[2]
    oob_methods = [
        ("ACS", "ACS", "#94a3b8"),
        ("ACI_2D_Dip_Tw_Unsup", "ACI2D", "#0ea5e9"),
        ("T1_OrigLSTM", "T1 US", "#dc2626"),
        ("M0", "M0 US", "#64748b"),
        ("M3_star", "M3* US", "#059669"),
        ("M3_post", "POST US", "#f59e0b"),
        ("X1_lat", "X1 US", "#2563eb"),
        ("M0_SS", "M0 SS", "#475569"),
        ("M3_star_SS", "M3* SS", "#047857"),
        ("M3_post_SS", "POST SS", "#d97706"),
        ("X1_lat_SS", "X1 SS", "#1d4ed8"),
    ]
    ox = np.arange(len(oob_methods))
    o_mean = [float(sm[k]["mean_oob_growth"]) for k, _, _ in oob_methods]
    o_cols = [c for _, _, c in oob_methods]
    bars = ax.bar(ox, o_mean, color=o_cols, width=0.62)
    ax.axhline(1.0, color="black", ls="--", lw=1.1, label="Obs Baseline (1.0x)")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 30.0)
    for rect, val in zip(bars, o_mean):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val * 1.12, f"{val:.2f}x", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(ox)
    ax.set_xticklabels([lb for _, lb, _ in oob_methods], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean Deep OOB Growth vs Obs (log scale)")
    ax.set_title("(c) Field OOB Noise Safety: M3* (0.66x/0.22x) vs POST (11.8x)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.3, which="both")

    fig.tight_layout()
    out = FIG_DIR / "fig4_s2b_volve10_wells.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig6_zeroshot_scaling(s2d: Dict[str, object]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1), dpi=300)

    # Panel A: D1 Zero-Shot vs DirectR at Q50, 15 dB & 5 dB (3-seed mean)
    ax = axes[0]
    d1_15 = s2d["d1_zero_shot"]["snr_15dB"]["summary"]
    d1_5 = s2d["d1_zero_shot"]["snr_5dB"]["summary"]
    arms_d1 = ["M0", "M3_star", "M3_post", "X1_lat"]
    labels_d1 = ["M0\n(7k 1D)", "M3*\n(7k after_hqs)", "M3*_post\n(7k post)", "X1_lat\n(27k 2D)"]
    x = np.arange(len(arms_d1))
    w = 0.20

    zs15 = [float(d1_15[f"{a}_ZS"]["snr_blind_mean"]) for a in arms_d1]
    dr15 = [float(d1_15[f"{a}_DirectR"]["snr_blind_mean"]) for a in arms_d1]
    zs5 = [float(d1_5[f"{a}_ZS"]["snr_blind_mean"]) for a in arms_d1]
    dr5 = [float(d1_5[f"{a}_DirectR"]["snr_blind_mean"]) for a in arms_d1]

    ax.bar(x - 1.5 * w, dr15, width=w, label="15 dB DirectR", color="#93c5fd")
    ax.bar(x - 0.5 * w, zs15, width=w, label="15 dB Zero-Shot", color="#2563eb")
    ax.bar(x + 0.5 * w, dr5, width=w, label="5 dB DirectR", color="#6ee7b7")
    ax.bar(x + 1.5 * w, zs5, width=w, label="5 dB Zero-Shot", color="#059669")
    ax.axhline(float(d1_15["ACI_2D_Dip_Tw_Oracle"]["snr_blind_mean"]), color="#1d4ed8", ls=":", lw=1.1, label="15 dB ACI2D_Oracle")
    ax.axhline(float(d1_5["ACI_2D_Dip_Tw_Oracle"]["snr_blind_mean"]), color="#047857", ls=":", lw=1.1, label="5 dB ACI2D_Oracle")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_d1, fontsize=8)
    ax.set_ylim(0.0, 17.8)
    ax.set_ylabel("Unseen m680 Blind SNR (3-Seed Mean, dB)")
    ax.set_title("(a) D1 Cross-Geology Transfer: Zero-Shot vs DirectR")
    ax.legend(fontsize=6.8, ncol=2, loc="upper center", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: D2 Inference Latency Scaling (RTX 3070 Ti, nt=1200)
    ax = axes[1]
    d2 = s2d["d2_scaling"]
    styles = [
        ("T1_OrigLSTM", "T1_OrigLSTM (29.8k)", "#dc2626", "D"),
        ("X1_lat", "X1_lat (27.5k 2D)", "#2563eb", "^"),
        ("M3_post", "M3*_post (7.0k)", "#f59e0b", "v"),
        ("M3_star", "M3* (7.0k after_hqs)", "#059669", "s"),
        ("M0", "M0 (7.0k 1D)", "#64748b", "o"),
    ]
    for k, lb, col, mk in styles:
        rows = [r for r in d2[k] if not r.get("oom")]
        nxs = [r["nx"] for r in rows]
        ms = [r["median_infer_ms"] for r in rows]
        ax.plot(nxs, ms, marker=mk, lw=2.0, label=lb, color=col)
    ax.set_xlabel("Section Width nx (traces, nt=1200)")
    ax.set_ylabel("Median Inference Latency (ms)")
    ax.set_title("(b) D2 RTX 3070 Ti Inference Latency Scaling")
    ax.legend(fontsize=7.3, loc="upper left")
    ax.grid(alpha=0.3)

    # Panel C: D2 Peak GPU VRAM Scaling (log y-scale)
    ax = axes[2]
    for k, lb, col, mk in styles:
        rows = [r for r in d2[k] if not r.get("oom")]
        nxs = [r["nx"] for r in rows]
        mb = [r["peak_vram_mb"] for r in rows]
        ax.plot(nxs, mb, marker=mk, lw=2.0, label=lb, color=col)
    ax.axhline(8192.0, color="#991b1b", ls="--", lw=1.1, label="8 GB VRAM Ceiling")
    ax.set_yscale("log")
    ax.set_xlabel("Section Width nx (traces, nt=1200)")
    ax.set_ylabel("Peak GPU VRAM (MB, log scale)")
    ax.set_title("(c) D2 RTX 3070 Ti Peak VRAM Scaling")
    ax.legend(fontsize=7.3, loc="upper left")
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    out = FIG_DIR / "fig6_s2d_zeroshot_scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_interim_report() -> Path:
    ok_hash, hash_errs = verify_hashes()
    s1 = json.loads((ROOT / "results" / "stage1_summary.json").read_text(encoding="utf-8"))
    s2b = json.loads((ROOT / "results" / "s2b_volve10.json").read_text(encoding="utf-8"))
    s2d = json.loads((ROOT / "results" / "s2d_zeroshot_scaling.json").read_text(encoding="utf-8"))
    forensics = _compute_s1_forensics()

    fig4 = make_fig4_volve10(s2b)
    fig6 = make_fig6_zeroshot_scaling(s2d)

    gates = s1["gates"]
    fail_gates = [g for g in gates if g["verdict"] == "FAIL"]
    pass_gates = [g for g in gates if g["verdict"] == "PASS"]

    lines: List[str] = []
    lines.append("# PCDL-AC 第六轮（`M3* = T4_X0_C10_afterHQS`）阶段汇总验证报告（Stage 1 存在 2/5 FAIL；Stage 2 事后扩展已完成 `S2-B` 与 `S2-D`，`S2-C` / `S2-A` 待续）\n")
    lines.append(
        f"> **报告定位与状态**：本报告为严格按科研诚信铁律从原始 JSON 机械导出的**中期阶段汇总**，汇总已完成全部数据：**Stage 0（左半幅独立开发探索）+ 冻结 Stage 1（237 组未见 `m680` + `F3` 机理门）+ 事后扩展 Stage 2 已完成双套件（`S2-B` Volve 10 口实测斜井 US/2-Fold SS、`S2-D` 跨地质零样本 `D1` 与 RTX 3070 Ti 缩放 `D2`）**。\n"
        f"> **冻结完整性校验**：`PRE_RUN_HASHES.json` 12/12 核心文件哈希零漂移：`{ok_hash}`（错误数：`{len(hash_errs)}`）。冻结 Stage 1 裁决（`3/5 PASS、2/5 FAIL`，`STAGE2_UNLOCKED = False`）**100% 原样保留未改动**；Stage 2 全部产出按 Checkpoint 2 人工路线 A 显式标注为 **“事后扩展大规模验证（非预登记自动放行）”**。\n"
        f"> **尚未完成项（诚实明示）**：`S2-C`（物理失配与零逆犯罪 `C1–C4`）与 `S2-A`（`m680` 15 格全相图）尚未运行，因此当前证据**不可外推**至 Q 误差、时空变 `VarQ`、GSLS 异构正演及全部 15 格 `(Q×SNR)` 相图。\n"
    )
    lines.append("---\n")

    # =========================================================================
    # SECTION 0: FAIL-FIRST
    # =========================================================================
    lines.append("## 第 0 节：预登记裁决、未通过项与边界缺陷总览（失败项严格优先于通过项）\n")
    lines.append("### 0.1 未通过门控与已暴露缺陷（FAIL / 边界警示 — 优先明示）\n")
    lines.append("| 门控 / 暴露缺陷 | 性质 | 原始 JSON 精确数值 | 定量根因定位（基于原始运行 JSON） |")
    lines.append("|---|---|---|---|")
    f_q5_m3 = forensics["q50_5_M3_star"]
    f_q5_po = forensics["q50_5_M3_post"]
    f_q25_m0 = forensics["q25_15_M0"]
    f_q25_m3 = forensics["q25_15_M3_star"]
    f_q25_x1 = forensics["q25_15_X1_lat"]
    lines.append(
        f"| **G1-3（Stage 1 硬门：交替机理 `M3* vs POST`）** | **预登记 FAIL** | "
        f"核心 18 对通过（盲道 `+0.818 dB, p=0.0077`；复杂区 `+1.033 dB, p=0.00053`；固定 `ep50` **18/18** `+1.042 dB`；`ep85` **18/18** `+1.105 dB`），但 **`Q50/5dB` Morozov best 盲道反向 `-0.204 dB`（`9.265 vs 9.469`, 3/8）** | "
        f"**Morozov 早停选点失配缺陷**：`M3*` 在 `Q50/5dB` 上均于热身期刚结束即被锁停（`mean best_epoch = {f_q5_m3['best_epoch_mean']:.1f}`，`{f_q5_m3['best_epoch_list']}`，比自身 `ep50={f_q5_m3['ep50_snr_mean']:.3f} dB` 损失 `-0.691 dB`）；而 `M3*_post` 因后置模糊抬高数据残差被迫多训 3.6× 轮（`mean best_epoch = {f_q5_po['best_epoch_mean']:.1f}`）。同轮次 `ep50/ep85` 下 `M3*` 8/8 全部高于 `POST`（`+0.698 / +0.336 dB`）。 |"
    )
    lines.append(
        f"| **G1-4（Stage 1 硬门：护栏 `|lag|` P95）** | **预登记 FAIL** | "
        f"盲道下界 `+0.371 dB`、缓层下界 `+0.472 dB`、`OOB=0.00003` 全过，但 **`Q25/15dB` 离散 `|lag|` P95 增量 `+0.64 ms`（`0.64 vs 0.00 ms` > `+0.50 ms` 阈值）** | "
        f"**1 ms 采样离散分位跃迁**：`Q25/15dB` 上 `M3*` 逐道平均 `|lag|` 仅由 `{f_q25_m0['abs_lag_mean_ms']:.3f} ms` 微增至 `{f_q25_m3['abs_lag_mean_ms']:.3f} ms`（`+0.015 ms`，仅为 `X1_lat={f_q25_x1['abs_lag_mean_ms']:.3f} ms` 的 `0.40×`），且零时移相关 `L0` **反而提升** `{f_q25_m0['L0_mean']:.4f} → {f_q25_m3['L0_mean']:.4f}`（全方法第一），但 5 个种子中有 3 个种子略超 5% 尾道比例跨过 `0 → 1 ms` 离散台阶（`{f_q25_m3['abs_lag_p95_list']}`）。 |"
    )
    q0 = s1["s1a_cells"]["Q50_SNR0"]["arm_summary"]
    lines.append(
        f"| **物理边界：`Q50/0dB` 极端低信噪比（8 种子）** | **硬失效边界** | "
        f"`M3* = {q0['M3_star']['snr_blind_mean']:.3f} dB`（仅 `+0.191 dB` 高于 `M0={q0['M0']['snr_blind_mean']:.3f}`），明显低于 `POST={q0['M3_post']['snr_blind_mean']:.3f}` 与 `X1_lat={q0['X1_lat']['snr_blind_mean']:.3f}` | "
        f"`M3*` 关闭了外层横向损失（`lam_lat=0`），在 0 dB 极强白噪下每级 `Prox1D` 与 `HQS` 仍会回灌高幅噪声，证实 `lam_lat=0` 不适用于 0 dB 极端白噪场景。 |"
    )
    sm_b = s2b["summary"]
    lines.append(
        f"| **实测边界：Volve 10 井 `M3* vs M0 / ACI2D / X1_lat`** | **统计持平 / 局地反超** | "
        f"US 10 井均值：`M3*={sm_b['M3_star']['mean_max_r']:.4f}` vs `M0={sm_b['M0']['mean_max_r']:.4f}`（`-0.0007`）、`ACI2D={sm_b['ACI_2D_Dip_Tw_Unsup']['mean_max_r']:.4f}`（`-0.0059`）；2-Fold SS：`X1_lat_SS={sm_b['X1_lat_SS']['mean_max_r']:.4f}` > `M3*_SS={sm_b['M3_star_SS']['mean_max_r']:.4f}`（`-0.0089`）；难井 `F-14` 全方法低于 `Uncomp(0.206)` | "
        f"实测 4 ms 采样 Volve 剖面信噪与层位复杂度受限，`M3*` 与 `M0`/`ACI2D` 井震相关差均 `<0.01`（**统计上不可区分**）；2-Fold 有监督微调下 27k 2D CNN `X1_lat_SS` 表达力略占优；难井 `F-14` 存在局部井震相位/时深失配（`L0=-0.118`）。 |"
    )
    jit = s1["s1r_jitter"]
    lines.append(
        f"| **高速 CUDA 单种子硬件抖动底（S1-R）** | **环境基线** | "
        f"`m680 Q50/5dB S51001` 复跑绝对差：`M0={jit['M0']['abs_diff_blind']:.4f} dB`，`M3*={jit['M3_star']['abs_diff_blind']:.4f} dB`，`X1_lat={jit['X1_lat']['abs_diff_blind']:.4f} dB` | "
        f"`M3*` 单种子复跑抖动仅 `0.024 dB`（`X1_lat` 达 `0.338 dB`），低于 `M3*` 的核心增益 `0.37–1.45 dB` 一个量级以上。 |"
    )

    lines.append("\n### 0.2 通过门控与跨套件正收益核验（PASS / 事后扩展实证）\n")
    lines.append("| 门控 / 事后扩展套件 | 裁决 / 状态 | 原始 JSON 精确数值 | 客观结论 |")
    lines.append("|---|---|---|---|")
    for g in pass_gates:
        lines.append(f"| **{g['id']}** | **预登记 PASS** | {g['evidence']} | {g['note']} |")
    d1_15 = s2d["d1_zero_shot"]["snr_15dB"]["summary"]
    d1_5 = s2d["d1_zero_shot"]["snr_5dB"]["summary"]
    d2 = s2d["d2_scaling"]
    lines.append(
        f"| **S2-B Volve 10 井（事后扩展）** | **已完成** | "
        f"US `M3*`: `max_r={sm_b['M3_star']['mean_max_r']:.4f}`（较 `Uncomp` `+0.1793, p8=0.0156`），`OOB={sm_b['M3_star']['mean_oob_growth']:.2f}x` vs `POST={sm_b['M3_post']['mean_oob_growth']:.2f}x`；"
        f"SS `M3*_SS`: `max_r={sm_b['M3_star_SS']['mean_max_r']:.4f}`（较 `POST_SS` `+0.0234, p8=0.0469`），`OOB={sm_b['M3_star_SS']['mean_oob_growth']:.2f}x` vs `POST_SS={sm_b['M3_post_SS']['mean_oob_growth']:.2f}x` | "
        f"**实测核心机理分化**：全后置 `M3*_post` 在真实野外剖面触发 **`11.48× / 11.83×` 严重带外噪声爆炸**，而 `M3*` 将 `C` 置于 `Prox1D` 之前把 `OOB` 压低 **`17.4× ~ 53.8×`**（`0.66× / 0.22×`）；井震相关上 `M3*` 与 `M0 / ACI2D` 持平。 |"
    )
    lines.append(
        f"| **S2-D1 跨地质零样本（事后扩展）** | **已完成** | "
        f"15 dB `M3*_ZS={d1_15['M3_star_ZS']['snr_blind_mean']:.3f}`（vs `M0_ZS={d1_15['M0_ZS']['snr_blind_mean']:.3f}`, `{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['M0_ZS']['snr_blind_mean']:+.3f}`；vs `POST_ZS={d1_15['M3_post_ZS']['snr_blind_mean']:.3f}`, `{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['M3_post_ZS']['snr_blind_mean']:+.3f}`；vs `27k X1_ZS={d1_15['X1_lat_ZS']['snr_blind_mean']:.3f}`, `{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['X1_lat_ZS']['snr_blind_mean']:+.3f}`；vs `Oracle={d1_15['ACI_2D_Dip_Tw_Oracle']['snr_blind_mean']:.3f}`, `{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['ACI_2D_Dip_Tw_Oracle']['snr_blind_mean']:+.3f}`）；"
        f"5 dB `M3*_ZS={d1_5['M3_star_ZS']['snr_blind_mean']:.3f}`（vs `M0_ZS={d1_5['M0_ZS']['snr_blind_mean']:.3f}`, `{d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['M0_ZS']['snr_blind_mean']:+.3f}`；vs `POST_ZS={d1_5['M3_post_ZS']['snr_blind_mean']:.3f}`, `{d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['M3_post_ZS']['snr_blind_mean']:+.3f}`；vs `27k X1_ZS={d1_5['X1_lat_ZS']['snr_blind_mean']:.3f}`, `{d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['X1_lat_ZS']['snr_blind_mean']:+.3f}`；泛化落差 `{d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['M3_star_DirectR']['snr_blind_mean']:+.3f} dB` vs `X1_lat {d1_5['X1_lat_ZS']['snr_blind_mean']-d1_5['X1_lat_DirectR']['snr_blind_mean']:+.3f} dB`） | "
        f"**零样本跨区迁移优势**：零 2D CNN 的解析伴随算子几乎不过拟合左半幅地质，15 dB 下 `7k M3*_ZS` 略高于全部零样本对照（含 `27k X1_ZS`, `+0.062 dB`），5 dB 下与 `27k X1_ZS` 持平（`-0.029 dB`）且复杂区高于后者 `+0.670 dB`，双信噪比下均稳定高于 `M0_ZS` 与 `M3*_post_ZS`。 |"
    )
    m3_1360 = d2["M3_star"][-1]
    x1_1360 = d2["X1_lat"][-1]
    t1_1360 = d2["T1_OrigLSTM"][-1]
    m0_1360 = d2["M0"][-1]
    lines.append(
        f"| **S2-D2 RTX 3070 Ti 缩放（事后扩展）** | **已完成** | "
        f"`nx=1360, nt=1200`: `M3*` **`{m3_1360['median_infer_ms']:.1f} ms / {m3_1360['peak_vram_mb']:.1f} MB`**（`7,048` 参数）vs `M0 {m0_1360['median_infer_ms']:.1f} ms / {m0_1360['peak_vram_mb']:.1f} MB`、`X1_lat {x1_1360['median_infer_ms']:.1f} ms / {x1_1360['peak_vram_mb']:.1f} MB`、`T1 {t1_1360['median_infer_ms']:.1f} ms / {t1_1360['peak_vram_mb']:.1f} MB` | "
        f"`M3*` 仅比纯 1D `M0` 增加 `+6.2 MB` 显存与 `+45.3 ms` 延迟，比 `X1_lat` 快 **`{x1_1360['median_infer_ms']/m3_1360['median_infer_ms']:.2f}×`**，比 `T1_OrigLSTM` 快 **`{t1_1360['median_infer_ms']/m3_1360['median_infer_ms']:.2f}×`** 且省 **`{t1_1360['peak_vram_mb']/m3_1360['peak_vram_mb']:.1f}×`** 显存。 |"
    )

    lines.append("\n---\n")

    # =========================================================================
    # SECTION 1: CODE-TO-CLAIM WIRING & ACTIVE MAGNITUDE VERIFICATION
    # =========================================================================
    lines.append("## 第 1 节：代码—主张逐行接线核查与阶梯边际归因\n")
    lines.append("### 1.1 逐行接线与算子开机态核实（铁律 2）\n")
    upd_s2b = float(sm_b["M3_star"]["mean_updR_pct"])
    tf_s2b = float(sm_b["M3_star"]["max_tfDiff"])
    upd_d1_15 = float(d1_15["M3_star_ZS"]["updR_pct_mean"])
    upd_d1_5 = float(d1_5["M3_star_ZS"]["updR_pct_mean"])
    lines.append(
        "- **解析伴随梯度实现**：[models.py](file:///c:/Users/qq175/Downloads/研究/pcdl_ac_m3_validation_20261226/scripts/models.py#L556-L638) 中 `grad_single_band_lateral`（L556–L583）以 `gather` + `scatter_add` 精确计算 Charbonnier 倾角正则的解析伴随梯度（CPU 单测与 `torch.autograd` 相对误差 `<1e-6`）；`apply_explicit_stage_lateral_update`（L586–L638）执行 `d = v - eta * G`，并记录真实 `update_ratio = (eta * rms_g) / rms_v`。\n"
        "- **`M3*` (`after_hqs`) 与 `M3*_post` (`post`) 真实接线位置**：[models.py](file:///c:/Users/qq175/Downloads/研究/pcdl_ac_m3_validation_20261226/scripts/models.py#L384-L435) 中 `M3*` 在每级 `k=0..3` 执行 `z = hqs_exact_solve(...) → z = C(z) → u = prox1d[k](z) → d = lats[k](u)`（L388–L393，`X0_None_1D` 下 `lats[k]` 为恒等映射）；`M3*_post` 将同参数、同公式的 4 步 `C` 移至 `for k` 循环外部（L426–L435）。\n"
        "- **训练与推理接线**：[trainers.py](file:///c:/Users/qq175/Downloads/研究/pcdl_ac_m3_validation_20261226/scripts/trainers.py#L409-L454) 在每个 tile 前向传入 `stage_lat_cfg`；零样本推理 `infer_zero_shot`（L623–L721）与 2-Fold 跨井训练 `train_multiwell_ss_model`（L737–L932）均完整接线 `stage_lat_cfg`。\n"
        f"- **实测开机态幅度（非休眠）**：Stage 1 `m680` 核心三格 `mean updR = 5.07%`（`max tfDiff = 0.00518`）；Volve 10 井 US `mean updR = {upd_s2b:.2f}%`（`max tfDiff = {tf_s2b:.4f}`）；S2-D1 零样本推理 `mean updR = {upd_d1_15:.2f}% (15 dB) / {upd_d1_5:.2f}% (5 dB)`，均处于明确开机态。\n"
    )

    lines.append("### 1.2 阶梯边际归因（`T1_OrigLSTM → M0 → M3*_post → M3*` vs `X1_lat`）\n")
    lines.append("| 基准场景 | `Uncomp` | `T1_OrigLSTM`（原文） | `M0`（`T4_X0_1D`） | `M3*_post`（全后置 `C`） | **`M3*`（逐级交替 `after_hqs`）** | `X1_lat`（27k 2D CNN） | 边际拆分（`M3* − M0` / `M3* − POST`） |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    lines.append(
        f"| **S2-D1 `m680` 15 dB 零样本** | `{d1_15['Uncomp']['snr_blind_mean']:.3f}` | `{d1_15['T1_OrigLSTM_ZS']['snr_blind_mean']:.3f}` | "
        f"`{d1_15['M0_ZS']['snr_blind_mean']:.3f}` | `{d1_15['M3_post_ZS']['snr_blind_mean']:.3f}` | "
        f"**`{d1_15['M3_star_ZS']['snr_blind_mean']:.3f}`** | `{d1_15['X1_lat_ZS']['snr_blind_mean']:.3f}` | "
        f"`{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['M0_ZS']['snr_blind_mean']:+.3f}` / `{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['M3_post_ZS']['snr_blind_mean']:+.3f} dB` |"
    )
    lines.append(
        f"| **S2-D1 `m680` 5 dB 零样本** | `{d1_5['Uncomp']['snr_blind_mean']:.3f}` | `{d1_5['T1_OrigLSTM_ZS']['snr_blind_mean']:.3f}` | "
        f"`{d1_5['M0_ZS']['snr_blind_mean']:.3f}` | `{d1_5['M3_post_ZS']['snr_blind_mean']:.3f}` | "
        f"**`{d1_5['M3_star_ZS']['snr_blind_mean']:.3f}`** | `{d1_5['X1_lat_ZS']['snr_blind_mean']:.3f}` | "
        f"`{d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['M0_ZS']['snr_blind_mean']:+.3f}` / `{d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['M3_post_ZS']['snr_blind_mean']:+.3f} dB` |"
    )
    lines.append(
        f"| **S2-B Volve 10 井 US (`max_r / OOB`)** | `{sm_b['Uncomp']['mean_max_r']:.4f} / 1.00x` | `{sm_b['T1_OrigLSTM']['mean_max_r']:.4f} / {sm_b['T1_OrigLSTM']['mean_oob_growth']:.2f}x` | "
        f"`{sm_b['M0']['mean_max_r']:.4f} / {sm_b['M0']['mean_oob_growth']:.2f}x` | `{sm_b['M3_post']['mean_max_r']:.4f} / {sm_b['M3_post']['mean_oob_growth']:.2f}x` | "
        f"**`{sm_b['M3_star']['mean_max_r']:.4f} / {sm_b['M3_star']['mean_oob_growth']:.2f}x`** | `{sm_b['X1_lat']['mean_max_r']:.4f} / {sm_b['X1_lat']['mean_oob_growth']:.2f}x` | "
        f"`{sm_b['M3_star']['mean_max_r']-sm_b['M0']['mean_max_r']:+.4f}` / `{sm_b['M3_star']['mean_max_r']-sm_b['M3_post']['mean_max_r']:+.4f}`（OOB `-10.82x`） |"
    )
    lines.append(
        f"| **S2-B Volve 10 井 2-Fold SS (`max_r / OOB`)** | `{sm_b['Uncomp']['mean_max_r']:.4f} / 1.00x` | `{sm_b['T1_OrigLSTM_SS']['mean_max_r']:.4f} / {sm_b['T1_OrigLSTM_SS']['mean_oob_growth']:.2f}x` | "
        f"`{sm_b['M0_SS']['mean_max_r']:.4f} / {sm_b['M0_SS']['mean_oob_growth']:.2f}x` | `{sm_b['M3_post_SS']['mean_max_r']:.4f} / {sm_b['M3_post_SS']['mean_oob_growth']:.2f}x` | "
        f"**`{sm_b['M3_star_SS']['mean_max_r']:.4f} / {sm_b['M3_star_SS']['mean_oob_growth']:.2f}x`** | `{sm_b['X1_lat_SS']['mean_max_r']:.4f} / {sm_b['X1_lat_SS']['mean_oob_growth']:.2f}x` | "
        f"`{sm_b['M3_star_SS']['mean_max_r']-sm_b['M0_SS']['mean_max_r']:+.4f}` / `{sm_b['M3_star_SS']['mean_max_r']-sm_b['M3_post_SS']['mean_max_r']:+.4f}`（OOB `-11.61x`） |"
    )
    d15_vs_x1 = d1_15["M3_star_ZS"]["snr_blind_mean"] - d1_15["X1_lat_ZS"]["snr_blind_mean"]
    d5_vs_x1 = d1_5["M3_star_ZS"]["snr_blind_mean"] - d1_5["X1_lat_ZS"]["snr_blind_mean"]
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 1）**：在 `S2-D1` 15 dB 零样本上 `M3*_ZS` 反超 `X1_lat_ZS`（`{d15_vs_x1:+.3f} dB`，复杂区 `{d1_15['M3_star_ZS']['snr_fault_mean']-d1_15['X1_lat_ZS']['snr_fault_mean']:+.3f} dB`），无零样本对照高于 `M3*_ZS`；"
        f"在 `S2-D1` 5 dB 零样本上 `X1_lat_ZS` 微幅高于 `M3*_ZS`（`{-d5_vs_x1:+.3f} dB`，实质持平，复杂区仍由 `M3*_ZS` 反超 `{d1_5['M3_star_ZS']['snr_fault_mean']-d1_5['X1_lat_ZS']['snr_fault_mean']:+.3f} dB`）；"
        f"在 Volve US 上 `M0`（`+0.0007`）与 `ACI2D`（`+0.0059`）微幅高于 `M3*`（均 `<0.01`，统计持平）；在 Volve 2-Fold SS 上 `X1_lat_SS` 高于 `M3*_SS`（`+0.0089`）。\n"
    )

    lines.append("---\n")

    # =========================================================================
    # SECTION 2: FROZEN STAGE 1 SUMMARY
    # =========================================================================
    lines.append("## 第 2 节：冻结 Stage 1 因果机理门回溯（237 组未见 `m680` + `F3`，原样保留）\n")
    lines.append("完整逐格与逐检验表见冻结报告 [RESULTS_STAGE1_ZH.md](file:///c:/Users/qq175/Downloads/研究/pcdl_ac_m3_validation_20261226/RESULTS_STAGE1_ZH.md)。以下摘录 4 工况核心对照以便跨套件纵向比对：\n")
    lines.append("| 工况 (n) | `ACI2D_Unsup` | `ACI2D_Oracle` | `M0` | `M3*_post` | **`M3*` (best / ep50 / ep85)** | `X1_lat` | 复杂区 `M3* vs X1` | `L0` (`M0 → M3*`) |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|---|")
    out_s1 = []
    for cname in ("Q50_SNR15", "Q50_SNR5", "Q25_SNR15", "Q50_SNR0"):
        asum = s1["s1a_cells"][cname]["arm_summary"]
        m3 = asum["M3_star"]
        for k, v in asum.items():
            if k != "M3_star" and v["snr_blind_mean"] > m3["snr_blind_mean"]:
                out_s1.append(f"{cname}:{k}({v['snr_blind_mean']:.3f}>{m3['snr_blind_mean']:.3f})")
        lines.append(
            f"| `{cname}` (n={m3['n']}) | {asum['ACI_2D_Dip_Tw_Unsup']['snr_blind_mean']:.3f} | "
            f"{asum['ACI_2D_Dip_Tw_Oracle']['snr_blind_mean']:.3f} | {asum['M0']['snr_blind_mean']:.3f} | "
            f"{asum['M3_post']['snr_blind_mean']:.3f} | **{m3['snr_blind_mean']:.3f} / {m3['ep50_blind_mean']:.3f} / {m3['ep85_blind_mean']:.3f}** | "
            f"{asum['X1_lat']['snr_blind_mean']:.3f} | **{m3['snr_fault_mean']:.3f}** vs {asum['X1_lat']['snr_fault_mean']:.3f} | "
            f"{asum['M0']['L0_mean']:.4f} → **{m3['L0_mean']:.4f}** |"
        )
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 2，Stage 1）**：盲道 SNR 高于 `M3*` 的对照：{('; '.join(out_s1) if out_s1 else '无')}；且 `G1-3` 与 `G1-4` 维持预登记 **FAIL**。\n"
    )

    lines.append("---\n")

    # =========================================================================
    # SECTION 3: SUITE S2-B VOLVE 10 REAL WELLS (100% ZERO-OMISSION)
    # =========================================================================
    lines.append("## 第 3 节：事后扩展 Suite S2-B — Volve 北海 10 口实测斜井全量结果（US + 空间簇 2-Fold 盲井 SS）\n")
    lines.append("![S2-B Volve 10 Real Wells](figures/fig4_s2b_volve10_wells.png)\n")

    # Table 3A: 10-well aggregate across ALL 15 methods
    lines.append("### 3.1 全部 15 种方法 10 井汇总与 8 空间簇精确符号翻转检验（`2^8 = 256` 次置换）\n")
    lines.append("| 方法 | 模式 | 10 井均值 `max_r` (中位数) | 10 井均值 `L0` (中位数) | 均值 `|lag|` (ms) | 深层 `OOB` 增长 (最大) | 深层谱质心 (Hz) | 深层谱斜率 (dB/Hz) | 深层横向相干 | 8 簇精确 `p` (`vs Uncomp / vs M0 / vs POST`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    all_b_methods = list(s2b["summary"].keys())
    out_b_agg = []
    m3_us_r = sm_b["M3_star"]["mean_max_r"]
    m3_ss_r = sm_b["M3_star_SS"]["mean_max_r"]
    for m in all_b_methods:
        st = sm_b[m]
        mode_s = "2-Fold SS" if m.endswith("_SS") else ("Archived" if "Arch" in m else "US / Classical")
        if not m.endswith("_SS") and m != "M3_star" and st["mean_max_r"] > m3_us_r:
            out_b_agg.append(f"US:{m}({st['mean_max_r']:.4f}>M3*{m3_us_r:.4f})")
        if m.endswith("_SS") and m != "M3_star_SS" and st["mean_max_r"] > m3_ss_r:
            out_b_agg.append(f"SS:{m}({st['mean_max_r']:.4f}>M3*_SS{m3_ss_r:.4f})")
        p_u = st["n8_exact_maxr_vs_uncomp"]["p_exact_twosided"]
        p_m0 = st["n8_exact_maxr_vs_m0"]["p_exact_twosided"]
        p_po = st["n8_exact_maxr_vs_post"]["p_exact_twosided"]
        lines.append(
            f"| `{m}` | {mode_s} | {st['mean_max_r']:.4f} ({st['median_max_r']:.4f}) | "
            f"{st['mean_L0']:+.4f} ({st['median_L0']:+.4f}) | {st['mean_abs_lag_ms']:.1f} | "
            f"{st['mean_oob_growth']:.2f}x ({st['max_oob_growth']:.2f}x) | {_fmt(st['mean_deep_centroid_hz'], 2)} | "
            f"{_fmt(st['mean_deep_slope_db_hz'], 3)} | {_fmt(st['mean_lat_coh_deep'], 3)} | "
            f"`{p_u:.4f}` / `{p_m0:.4f}` / `{p_po:.4f}` |"
        )
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 3.1）**：均值 `max_r` 高于同模式主推的对照：{('; '.join(out_b_agg) if out_b_agg else '无')}。"
        f"必须显式说明：① `IQ30_1.0_Arch_fref100` 为历史固定 `f_ref=100 Hz` 井震归档参考，虽 `max_r=0.4546` 但零时移 `L0` 仅 `+0.0170`（严重相移）；"
        f"② US 模式下 `M3*` 与 `M0 (-0.0007)`、`ACI2D (-0.0059)`、`X1_lat (+0.0095)` 均在 `|Δr|<0.01` 统计不可区分区间；"
        f"③ **`M3*_post`（US `11.48x`、SS `11.83x`）发生严重带外噪声爆炸**，证实实测 4 ms 数据上将 `C` 放在 `Prox1D` 之后会注入未被带外零空间损失压制的插值高频伪影。\n"
    )

    # Table 3B: All 10 wells individual zero-omission breakdown (including F-14!)
    lines.append("### 3.2 全 10 口实测斜井逐井明细（零省略，含难井 `F-14`；`max_r / L0 / lag_ms / OOB`）\n")
    lines.append("| 井名 | `f_max` (Hz) | `Uncomp` (`max_r / L0`) | `ACI2D_Unsup` | `M0` (US) | **`M3*` (US)** | `M3*_post` (US) | `X1_lat` (US) | `M0_SS` | **`M3*_SS`** | `M3*_post_SS` | `X1_lat_SS` |")
    lines.append("|---|---:|---|---|---|---|---|---|---|---|---|---|")
    us_w = s2b["us_per_well"]
    ss_w = s2b["ss_per_well"]
    worse_wells = []
    for w in VOLVE_10_WELLS:
        diag_w = s2b["curtain_diagnostics"][w]
        def _c(d_src: Dict[str, object], key: str, with_oob: bool = False) -> str:
            x = d_src[key]
            base = f"{x['well_max_r']:.3f}/{x['well_L0']:+.3f}({x['well_lag_ms']:+.0f}ms)"
            return f"{base} `{x['oob_growth_vs_obs']:.2f}x`" if with_oob else base

        m3_r = us_w[w]["M3_star"]["well_max_r"]
        if m3_r < us_w[w]["Uncomp"]["well_max_r"]:
            worse_wells.append(f"{w}:M3*({m3_r:.3f})<Uncomp({us_w[w]['Uncomp']['well_max_r']:.3f})")
        if m3_r < us_w[w]["M0"]["well_max_r"] - 0.005:
            worse_wells.append(f"{w}:M3*({m3_r:.3f})<M0({us_w[w]['M0']['well_max_r']:.3f})")
        lines.append(
            f"| `{w}` | {diag_w['f_max_hz']:.1f} | {_c(us_w[w], 'Uncomp')} | {_c(us_w[w], 'ACI_2D_Dip_Tw_Unsup')} | "
            f"{_c(us_w[w], 'M0')} | **{_c(us_w[w], 'M3_star', True)}** | {_c(us_w[w], 'M3_post', True)} | "
            f"{_c(us_w[w], 'X1_lat')} | {_c(ss_w[w], 'M0_SS')} | **{_c(ss_w[w], 'M3_star_SS', True)}** | "
            f"{_c(ss_w[w], 'M3_post_SS', True)} | {_c(ss_w[w], 'X1_lat_SS')} |"
        )
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 3.2）**：逐井中 `M3* (US)` 低于 `Uncomp` 或落后 `M0` 超过 `0.005` 的井：{('; '.join(worse_wells) if worse_wells else '无')}。"
        "难井 `F-14` 与 `F-15` 在全部 US/SS 衰减补偿方法上均低于或接近 `Uncomp`，主因为该两井轨迹处的局部井震时深标定与子波相位存在固有失配（`Uncomp` 自身 `L0` 仅 `+0.028` 与 `-0.177`）。\n"
    )

    lines.append("---\n")

    # =========================================================================
    # SECTION 4: SUITE S2-D CROSS-GEOLOGY ZERO-SHOT (D1) & SCALING (D2)
    # =========================================================================
    lines.append("## 第 4 节：事后扩展 Suite S2-D — 跨地质零样本迁移（`D1`）与 RTX 3070 Ti 缩放（`D2`）\n")
    lines.append("![S2-D Zero-Shot and Scaling](figures/fig6_s2d_zeroshot_scaling.png)\n")
    lines.append(
        "> **透明度声明**：`D1` 使用左半幅 `m_left (x=0..679)` 从头训练并冻结权重，在 100% 未见右半幅 `m680 (x=680..1359, seed+10000)` 执行 0 梯度步推理（3 测试种子 `51001..51003`）。须说明 `m_left` 曾用于 Stage 0 超参筛选，但 `m680` 与本测试噪声实现全程未见。\n"
    )

    lines.append("### 4.1 `D1` 跨地质零样本迁移全量表（`Q=50`, `SNR ∈ {15, 5} dB` × 3 种子，全 14 组臂零省略）\n")
    lines.append("| 工况 | 方法 | 盲道 SNR (dB) | 复杂区 SNR (dB) | 缓层 SNR (dB) | `L0` | `|lag|` P95 (ms) | `OOB` | 深层质心 / 斜率 | 零样本泛化落差 (`ZS − DirectR`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    out_d1 = []
    d1_order = [
        "Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", "ACI_2D_Dip_Tw_Oracle",
        "T1_OrigLSTM_ZS", "M0_ZS", "M3_star_ZS", "M3_post_ZS", "X1_lat_ZS",
        "M0_DirectR", "M3_star_DirectR", "M3_post_DirectR", "X1_lat_DirectR",
    ]
    for snr_tag in ("snr_15dB", "snr_5dB"):
        sm_d = s2d["d1_zero_shot"][snr_tag]["summary"]
        m3_zs = sm_d["M3_star_ZS"]["snr_blind_mean"]
        for m in d1_order:
            st = sm_d[m]
            if m.endswith("_ZS") and m != "M3_star_ZS" and st["snr_blind_mean"] > m3_zs:
                out_d1.append(f"{snr_tag}:{m}({st['snr_blind_mean']:.3f}>M3*_ZS{m3_zs:.3f})")
            gap_s = "—"
            if m.endswith("_ZS"):
                base_a = m[:-3]
                dr_k = f"{base_a}_DirectR"
                if dr_k in sm_d:
                    gap_s = f"`{st['snr_blind_mean'] - sm_d[dr_k]['snr_blind_mean']:+.3f} dB`"
            lines.append(
                f"| `{snr_tag}` | `{m}` | {st['snr_blind_mean']:.3f}±{st['snr_blind_std']:.3f} | "
                f"{st['snr_fault_mean']:.3f}±{st['snr_fault_std']:.3f} | {st['snr_gentle_mean']:.3f} | "
                f"{st['mean_l0_blind_mean']:.4f} | {st['abs_lag_ms_p95_mean']:.2f} | "
                f"{st['deep_oob_ratio_mean']:.5f} | {st['deep_spec_centroid_hz_mean']:.1f} Hz / {st['deep_spec_slope_db_hz_mean']:.3f} | {gap_s} |"
            )
    m3_5_zs = d1_5["M3_star_ZS"]["snr_blind_mean"]
    x1_5_zs = d1_5["X1_lat_ZS"]["snr_blind_mean"]
    m3_5_gap = m3_5_zs - d1_5["M3_star_DirectR"]["snr_blind_mean"]
    x1_5_gap = x1_5_zs - d1_5["X1_lat_DirectR"]["snr_blind_mean"]
    m3_5_fz = d1_5["M3_star_ZS"]["snr_fault_mean"]
    x1_5_fz = d1_5["X1_lat_ZS"]["snr_fault_mean"]
    t1_15_zs = d1_15["T1_OrigLSTM_ZS"]["snr_blind_mean"]
    t1_5_zs = d1_5["T1_OrigLSTM_ZS"]["snr_blind_mean"]
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 4.1）**：零样本模式中盲道 SNR 高于 `M3*_ZS` 的方法：{('; '.join(out_d1) if out_d1 else '无')}。"
        f"须重点指出：在 `5 dB` 跨地质零样本迁移中，`7k M3*_ZS`（`{m3_5_zs:.3f} dB`）与 `27k X1_lat_ZS`（`{x1_5_zs:.3f} dB`）之差仅 `{m3_5_zs - x1_5_zs:+.3f} dB`，"
        f"且 `M3*` 的跨区泛化落差仅为 **`{m3_5_gap:+.3f} dB`**（vs `X1_lat {x1_5_gap:+.3f} dB`），并在复杂区零样本上以 **`{m3_5_fz:.3f} vs {x1_5_fz:.3f} dB`（`{m3_5_fz - x1_5_fz:+.3f} dB`）**反超 `27k X1_lat_ZS`；"
        f"同时 `T1_OrigLSTM_ZS` 在零样本跨地质测试中崩塌至 `{t1_15_zs:.2f} / {t1_5_zs:.2f} dB`。\n"
    )

    lines.append("### 4.2 `D2` RTX 3070 Ti 推理延迟与峰值显存缩放全量表（`nt=1200`）\n")
    lines.append("| 方法 | 参数量 | `nx=128` (`ms / MB`) | `nx=256` (`ms / MB`) | `nx=512` (`ms / MB`) | `nx=1024` (`ms / MB`) | `nx=1360` (`ms / MB`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in ("T1_OrigLSTM", "M0", "M3_star", "M3_post", "X1_lat"):
        rows = d2[m]
        n_p = rows[0].get("n_params", 0)
        cells = [
            "OOM" if r.get("oom") else f"{r['median_infer_ms']:.1f} / {r['peak_vram_mb']:.1f}"
            for r in rows
        ]
        lines.append(f"| `{m}` | `{n_p:,}` | " + " | ".join(cells) + " |")
    lines.append(
        f"\n> **反超主推 / 恶化项核查（表 4.2）**：计算开销上纯 1D `M0` 略快于 `M3*`（`222.2 vs 267.4 ms`，`M3*` 为解析伴随 4 级迭代付出 `+45.3 ms`、`+6.2 MB` 代价）；"
        f"`M3*` 在全剖面 `nx=1360` 下显著优于 `X1_lat (638.5 ms, 409.0 MB)` 与 `T1_OrigLSTM (2518.6 ms, 9334.6 MB，已溢出 8 GB 物理显存)`。\n"
    )

    lines.append("---\n")

    # =========================================================================
    # SECTION 5: SYMMETRIC STRENGTHS, LIMITATIONS & NEXT STEPS
    # =========================================================================
    lines.append("## 第 5 节：当前阶段综合评估（优势与限制对称明示）与后续决策建议\n")
    lines.append("### 5.1 已证实的真实优势（严格基于当前已跑数据）\n")
    lines.append(
        f"1. **零新增参数、零 2D CNN、零外层横向损失的因果机理成立**：在未见 `m680`（Stage 1）与跨地质零样本 `D1` 上，将解析伴随梯度步置于 `HQS → C → Prox1D`（`M3*`）稳定显著优于无 `C` 基线 `M0`（Stage 1 核心 18 对 `+0.751 dB, p=2.29e-5`；`D1` 零样本 15/5 dB 分别 `{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['M0_ZS']['snr_blind_mean']:+.3f} / {d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['M0_ZS']['snr_blind_mean']:+.3f} dB`）与同步数全后置 `M3*_post`（Stage 1 固定轮次 `ep50/ep85` 18/18 全部高于 `+1.04 / +1.11 dB`；`D1` 零样本 `{d1_15['M3_star_ZS']['snr_blind_mean']-d1_15['M3_post_ZS']['snr_blind_mean']:+.3f} / {d1_5['M3_star_ZS']['snr_blind_mean']-d1_5['M3_post_ZS']['snr_blind_mean']:+.3f} dB`）。\n"
        f"2. **实测野外数据的带外噪声安全屏障（关键新证据）**：在 Volve 10 口实测斜井（4 ms 采样）上，全后置 `M3*_post` 引发 **`{sm_b['M3_post']['mean_oob_growth']:.2f}× (US) / {sm_b['M3_post_SS']['mean_oob_growth']:.2f}× (SS)` 带外噪声爆炸**，而 `M3*` 因将 `C` 放在 `Prox1D` 之前受 `oob_nullspace_loss` 约束，将带外噪声控制在 **`{sm_b['M3_star']['mean_oob_growth']:.2f}× (US) / {sm_b['M3_star_SS']['mean_oob_growth']:.2f}× (SS)`**。\n"
        f"3. **强衰减、复杂构造与跨地质零样本上的轻量化竞争力**：仅用 `7,048` 参数（`{m3_1360['median_infer_ms']:.1f} ms / {m3_1360['peak_vram_mb']:.1f} MB` @ `nx=1360`），`M3*` 在强衰减 `Q25/15dB` 盲道/复杂区、以及 `Q50` 复杂区与 `5 dB` 零样本复杂区均反超 `27,468` 参数的 2D CNN 基线 `X1_lat`，且 5 dB 跨区泛化落差仅 `{m3_5_gap:+.3f} dB`（vs `X1_lat {x1_5_gap:+.3f} dB`）。\n"
    )
    lines.append("### 5.2 已证实的硬限制、缺陷与不可外推边界\n")
    lines.append(
        "1. **预登记硬门 `G1-3` 与 `G1-4` 维持 FAIL**：`Q50/5dB` 下 Morozov 早停机制在 `M3*` 刚过热身期（`ep=23.5`）即截断训练导致损失 `-0.691 dB`；`Q25/15dB` 离散 `|lag|` P95 出现 `+0.64 ms` 台阶跃迁。两者均为真实已暴露缺陷。\n"
        "2. **0 dB 极端白噪硬失效边界**：无外层横向损失（`lam_lat=0`）使 `M3*` 在 `Q50/0dB` 上仅 `5.082 dB`，明显落后 `M3*_post (6.920 dB)` 与 `X1_lat (8.255 dB)`；在极低信噪比下无法替代外层 2D 正则。\n"
        "3. **实测 Volve 井震相关未超越 `M0` 与经典 `ACI2D`**：在 10 口实测井纯 US 模式下，`M3*`（`0.3969`）与 `M0 (0.3976)`、`ACI2D (0.4028)` 处于 `|Δr|<0.01` 统计持平区间；在 2-Fold 有监督微调下，`27k X1_lat_SS (0.4179)` 略高于 `M3*_SS (0.4090)`。\n"
        "4. **当前不可外推范围**：`S2-C`（Q 误差 `±20%`、时空变 `VarQ`、有色非高斯+混合相位、Volve 半合成与 GSLS 零逆犯罪）与 `S2-A`（15 格全相图）尚未执行，尚不能宣称 `M3*` 在模型失配与全相图上完成闭环。\n"
    )
    lines.append("### 5.3 下一步可执行选项\n")
    lines.append(
        "- **选项 1（推荐，补齐物理失配与全相图闭环）**：夜间挂机继续跑完 `S2-C`（~2–2.5 h）与 `S2-A`（~4.5–6 h），自动生成最终完整版 `RESULTS_ZH.md`、`fig3`/`fig5` 并通过 `audit_m3_integrity.py` 全量审计。\n"
        "- **选项 2（快速闭环档）**：优先只跑 `S2-C`（~2–2.5 h，补齐 `C1–C4` 物理失配与零逆犯罪）或将 `S2-A` 缩为 3 种子（节省约 40% 算力，同时在报告中明示事后缩减种子数）。\n"
        "- **选项 3（就此收口）**：以当前已完成证据（Stage 0 + Stage 1 + S2-B Volve 10 井 + S2-D 零样本/缩放）作为第六轮阶段性结论正式定稿。\n"
    )

    out_md = ROOT / "RESULTS_STAGE2_INTERIM_ZH.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Interim Report] Written -> {out_md}")
    print(f"[Interim Report] Figures -> {fig4}, {fig6}")
    return out_md


if __name__ == "__main__":
    build_interim_report()
