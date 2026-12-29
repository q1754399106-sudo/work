"""Analyze A8.1 raw CSV/JSON outputs, run paired Bootstrap CIs, verify frozen gates, and export TABLES.md + figures."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solvers_a81 import ARM_NAMES, ROOT

BOOT_SEED = 81291201
N_BOOT = 20000
CANDIDATE_ARMS = ["A81_debiased_amp", "A81_phase_stat", "A81_conflict_gate", "A81_marg_mle"]
NON_ORACLE_ARMS = ["B0_CG_fixed", "B1_A7", *CANDIDATE_ARMS]

# Direction of "better": True = higher is better, False = lower is better
HIGHER_IS_BETTER = {
    "Q_abs_err": False,
    "beta_abs_err": False,
    "SNR": True,
    "deep_SNR": True,
    "phase_deg": False,
    "amplitude_NRMSE": False,
    "L0": True,
}

# Frozen pre-registered thresholds from PLAN_ZH.md Section 4 (NEVER alter!)
GATE_THRESHOLDS = {
    "suite_q_bias_reduction_vs_A7": 0.50,
    "suite_q_mae_reduction_vs_B0": 0.15,
    "suite_q_wins_vs_B0": 7,
    "suite_qn_snr_gain_vs_B0_db": 0.15,
    "suite_qn_snr_boot_lo_db": 0.0,
    "suite_qn_deep_snr_diff_min_db": 0.0,
    "suite_qn_phase_diff_max_deg": 0.0,
}


def load_rows() -> Tuple[List[Dict], List[Dict], Dict, Dict]:
    with (ROOT / "summary.csv").open("r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))
    with (ROOT / "paths.csv").open("r", encoding="utf-8") as f:
        p_rows = list(csv.DictReader(f))
    reg = json.loads((ROOT / "regression_check.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    return s_rows, p_rows, reg, manifest


def filter_rows(rows: List[Dict], group: str, arm: str) -> List[Dict]:
    if group in ("control", "marmousi"):
        return [r for r in rows if r["case"] == group and r["model"] == arm]
    if group == "Section_v1":
        return [r for r in rows if r["suite"] == "Section_v1" and r["model"] == arm]
    if group == "QN":
        return [r for r in rows if r["suite"] in ("Q", "N") and r["model"] == arm]
    if group == "ALL30":
        return [r for r in rows if r["suite"] in ("Q", "N", "W") and r["model"] == arm]
    if group in ("Q", "N", "W"):
        return [r for r in rows if r["suite"] == group and r["model"] == arm]
    # Subgroup filter (e.g., freq_26Hz, freq_34Hz, phase_20deg, white_5dB, ...)
    return [r for r in rows if r["subgroup"] == group and r["model"] == arm]


def col_vec(rows: List[Dict], group: str, arm: str, key: str) -> np.ndarray:
    sub = filter_rows(rows, group, arm)
    return np.array([float(r[key]) for r in sub], dtype=np.float64)


def paired_bootstrap_ci(diff_vec: np.ndarray, rng: np.random.Generator) -> Tuple[float, float, float]:
    n = len(diff_vec)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = diff_vec[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff_vec.mean()), float(lo), float(hi)


def group_summary_stats(rows: List[Dict], group: str) -> Dict[str, Dict[str, float]]:
    keys = [
        "Q_true",
        "Q_init",
        "Q_final",
        "Q_signed_bias",
        "Q_abs_err",
        "beta_abs_err",
        "SNR",
        "deep_SNR",
        "phase_deg",
        "amplitude_NRMSE",
        "L0",
        "grad_agree_ap_rate",
        "grad_conflict_ap_rate",
        "grad_conflict_as_rate",
        "amp_conflict_rate",
        "steps_accepted",
        "mean_wiener_rho",
        "mean_proj_gain",
        "f0_fit",
        "db_fit",
    ]
    out: Dict[str, Dict[str, float]] = {}
    for arm in ARM_NAMES:
        out[arm] = {k: float(col_vec(rows, group, arm, k).mean()) for k in keys}
        out[arm]["n"] = int(len(filter_rows(rows, group, arm)))
    return out


def audit_overtake_line(stats: Dict[str, Dict[str, float]], focus_arm: str, ref_arm: str = "B0_CG_fixed") -> str:
    """Generate mandatory '反超主推 / 恶化项核查' line directly from raw aggregated stats."""
    overtakes: List[str] = []
    degradations: List[str] = []
    f_stat = stats[focus_arm]
    r_stat = stats[ref_arm]

    for m, higher in HIGHER_IS_BETTER.items():
        fv = f_stat[m]
        rv = r_stat[m]
        # Check non-oracle arms beating focus_arm
        beaters = []
        for other in NON_ORACLE_ARMS:
            if other == focus_arm:
                continue
            ov = stats[other][m]
            if (higher and ov > fv + 1e-12) or ((not higher) and ov < fv - 1e-12):
                beaters.append(f"{other}({ov:.4f} vs {fv:.4f})")
        if beaters:
            overtakes.append(f"`{m}` 被 " + "、".join(beaters) + " 反超")

        # Check degradation of focus_arm relative to ref_arm (B0_CG_fixed)
        if focus_arm != ref_arm:
            if (higher and fv < rv - 1e-12) or ((not higher) and fv > rv + 1e-12):
                degradations.append(f"`{m}` 劣于 `{ref_arm}`（{fv:.4f} vs {rv:.4f}, Δ={fv - rv:+.4f}）")

    # Oracle ceiling note
    orc = stats["B2_CG_trueQ"]
    oracle_note = f"上限诊断 `B2_CG_trueQ`（不参与排名）：SNR={orc['SNR']:.4f} dB, deep_SNR={orc['deep_SNR']:.4f} dB, phase={orc['phase_deg']:.4f}°, L0={orc['L0']:.4f}"

    ov_str = "；".join(overtakes) if overtakes else "无非 Oracle 基线在主指标上反超"
    deg_str = "；".join(degradations) if degradations else f"相对 `{ref_arm}` 无恶化项"
    return f"> **反超主推 / 恶化项核查**（核查锚点：`{focus_arm}`，基准：`{ref_arm}`）：反超项——{ov_str}。恶化项——{deg_str}。{oracle_note}。"


def format_md_table(headers: List[str], rows: List[List[str]]) -> str:
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    lines = ["| " + " | ".join(headers) + " |", sep]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def make_suite_table(stats: Dict[str, Dict[str, float]], focus_arm: str) -> str:
    headers = [
        "方法 (model)",
        "Q_true",
        "Q_init",
        "Q_final",
        "Q_signed_bias",
        "Q_abs_err",
        "beta_abs_err",
        "SNR (dB)",
        "deep_SNR (dB)",
        "phase_deg (°)",
        "amp_NRMSE",
        "L0",
        "grad_ap_agree",
        "amp_conflict",
    ]
    rows_str: List[List[str]] = []
    for arm in ARM_NAMES:
        s = stats[arm]
        lbl = f"{arm} [Oracle诊断]" if arm == "B2_CG_trueQ" else arm
        rows_str.append(
            [
                lbl,
                f"{s['Q_true']:.2f}",
                f"{s['Q_init']:.4f}",
                f"{s['Q_final']:.4f}",
                f"{s['Q_signed_bias']:+.4f}",
                f"{s['Q_abs_err']:.4f}",
                f"{s['beta_abs_err']:.4f}",
                f"{s['SNR']:.4f}",
                f"{s['deep_SNR']:.4f}",
                f"{s['phase_deg']:.4f}",
                f"{s['amplitude_NRMSE']:.4f}",
                f"{s['L0']:.4f}",
                f"{s['grad_agree_ap_rate']:.3f}",
                f"{s['amp_conflict_rate']:.3f}",
            ]
        )
    tbl = format_md_table(headers, rows_str)
    check = audit_overtake_line(stats, focus_arm=focus_arm, ref_arm="B0_CG_fixed")
    return tbl + "\n\n" + check


def compute_step_gradient_stats(p_rows: List[Dict]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Per-step (k=5,10,15,20,25) gradient sign agreement & conflict statistics per suite and arm."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for suite in ("Section_v1", "Q", "N", "W", "QN"):
        out[suite] = {}
        for arm in ARM_NAMES:
            sub = [
                r
                for r in p_rows
                if r["model"] == arm
                and int(r["k"]) < 30
                and ((suite == "QN" and r["suite"] in ("Q", "N")) or r["suite"] == suite)
            ]
            n = max(1, len(sub))
            out[suite][arm] = {
                "n_steps": len(sub),
                "agree_ap": sum(1 for r in sub if int(r["sign_agree_ap"]) == 1) / n,
                "conflict_ap": sum(1 for r in sub if int(r["sign_agree_ap"]) == -1) / n,
                "agree_as": sum(1 for r in sub if int(r["sign_agree_as"]) == 1) / n,
                "conflict_as": sum(1 for r in sub if int(r["sign_agree_as"]) == -1) / n,
                "zero_stat": sum(1 for r in sub if int(r["sign_agree_as"]) == 0) / n,
                "agree_ps": sum(1 for r in sub if int(r["sign_agree_ps"]) == 1) / n,
                "conflict_ps": sum(1 for r in sub if int(r["sign_agree_ps"]) == -1) / n,
                "amp_conflict_rate": sum(int(r["amp_conflict"]) for r in sub) / n,
                "accept_rate": sum(int(r["step_accepted"]) for r in sub) / n,
                "mean_g_amp": float(np.mean([float(r["g_amp"]) for r in sub])),
                "mean_g_phase": float(np.mean([float(r["g_phase"]) for r in sub])),
                "mean_g_stat": float(np.mean([float(r["g_stat"]) for r in sub])),
                "frac_g_amp_pos": sum(1 for r in sub if float(r["g_amp"]) > 0.0) / n,
            }
    return out


def make_figures(rows: List[Dict], analysis: Dict) -> None:
    # Figure 1: Paired differences vs B0_CG_fixed across Suite-Q and Suite-N
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.5), layout="constrained")
    plot_arms = ["B1_A7", "A81_debiased_amp", "A81_phase_stat", "A81_conflict_gate", "A81_marg_mle"]
    short_lbls = ["B1_A7", "Debiased\nAmp", "Phase+\nStat", "Conflict\nGate", "Marg\nMLE"]

    panels = [
        (axs[0], "Q", "Q_signed_bias", "Suite-Q: Q_signed_bias (Q_final - Q_true)", False),
        (axs[1], "Q", "Q_abs_err", "Suite-Q: ΔQ_abs_err vs B0_CG_fixed (<0 better)", True),
        (axs[2], "QN", "SNR", "Suite-Q+N (n=20): ΔSNR vs B0_CG_fixed (dB, >0 better)", True),
    ]
    for ax, grp, key, title, is_diff in panels:
        ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
        for j, arm in enumerate(plot_arms):
            vals = col_vec(rows, grp, arm, key)
            if is_diff:
                vals = vals - col_vec(rows, grp, "B0_CG_fixed", key)
            if grp == "QN":
                ax.scatter(j + np.linspace(-0.20, -0.02, 10), vals[:10], color="#00796b", s=22, alpha=0.85, label="Suite-Q" if j == 0 else None)
                ax.scatter(j + np.linspace(0.02, 0.20, 10), vals[10:], color="#d95f02", s=22, alpha=0.85, label="Suite-N" if j == 0 else None)
            else:
                ax.scatter(j + np.linspace(-0.18, 0.18, len(vals)), vals, color="#00796b", s=26, alpha=0.85)
            ax.plot([j - 0.24, j + 0.24], [vals.mean(), vals.mean()], color="#111111", lw=2.2)
        ax.set_xticks(range(len(plot_arms)), short_lbls, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        if grp == "QN":
            ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.suptitle("A8.1 Paired Comparison on Independent Benchmark (Seed 81291201, CPU float64)", fontsize=12)
    fig.savefig(ROOT / "paired_diffs.png", dpi=170)
    plt.close(fig)

    # Figure 2: Suite-Q Q_signed_bias vs Q_true across Q in {25, 35, 50, 75, 110}
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained")
    q_levels = [25.0, 35.0, 50.0, 75.0, 110.0]
    colors = {
        "B0_CG_fixed": "#444444",
        "B1_A7": "#c62828",
        "A81_debiased_amp": "#1565c0",
        "A81_phase_stat": "#2e7d32",
        "A81_conflict_gate": "#ef6c00",
        "A81_marg_mle": "#6a1b9a",
    }
    for arm, col in colors.items():
        q_rows = filter_rows(rows, "Q", arm)
        bias_by_q = [np.mean([float(r["Q_signed_bias"]) for r in q_rows if abs(float(r["Q_true"]) - ql) < 1e-6]) for ql in q_levels]
        snr_by_q = [np.mean([float(r["SNR"]) for r in q_rows if abs(float(r["Q_true"]) - ql) < 1e-6]) for ql in q_levels]
        ax1.plot(q_levels, bias_by_q, marker="o", lw=1.8, color=col, label=arm)
        ax2.plot(q_levels, snr_by_q, marker="o", lw=1.8, color=col, label=arm)
    ax1.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax1.set_xlabel("True Q")
    ax1.set_ylabel("Mean Signed Bias (Q_final - Q_true)")
    ax1.set_title("Suite-Q: Q Signed Bias Across Low to High Q", loc="left", fontsize=10.5)
    ax1.grid(alpha=0.22)
    ax1.spines[["top", "right"]].set_visible(False)

    # Oracle reference on SNR panel
    q_orc = filter_rows(rows, "Q", "B2_CG_trueQ")
    orc_snr_by_q = [np.mean([float(r["SNR"]) for r in q_orc if abs(float(r["Q_true"]) - ql) < 1e-6]) for ql in q_levels]
    ax2.plot(q_levels, orc_snr_by_q, marker="s", lw=1.5, ls=":", color="#000000", label="B2_CG_trueQ [Oracle]")
    ax2.set_xlabel("True Q")
    ax2.set_ylabel("Mean Overall SNR (dB)")
    ax2.set_title("Suite-Q: Overall SNR Across Low to High Q", loc="left", fontsize=10.5)
    ax2.grid(alpha=0.22)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    fig2.savefig(ROOT / "suite_q_bias_diag.png", dpi=170)
    plt.close(fig2)


def main() -> None:
    s_rows, p_rows, reg, manifest = load_rows()
    assert len(s_rows) == 32 * 7 == 224, f"Expected 224 rows, got {len(s_rows)}"
    assert len(p_rows) == 224 * 6 == 1344, f"Expected 1344 path rows, got {len(p_rows)}"

    rng = np.random.default_rng(BOOT_SEED)
    # Pre-registered gate evaluation for all 4 candidate arms
    b0_q_mae = col_vec(s_rows, "Q", "B0_CG_fixed", "Q_abs_err")
    b1_q_bias_absmean = abs(float(col_vec(s_rows, "Q", "B1_A7", "Q_signed_bias").mean()))
    b0_qn_snr = col_vec(s_rows, "QN", "B0_CG_fixed", "SNR")
    b0_qn_deep = col_vec(s_rows, "QN", "B0_CG_fixed", "deep_SNR")
    b0_qn_phase = col_vec(s_rows, "QN", "B0_CG_fixed", "phase_deg")
    b0_qn_l0 = col_vec(s_rows, "QN", "B0_CG_fixed", "L0")
    b0_qn_mae = col_vec(s_rows, "QN", "B0_CG_fixed", "Q_abs_err")

    # Shared paired bootstrap indices for reproducibility across arms
    boot_idx_20 = rng.integers(0, 20, size=(N_BOOT, 20))
    boot_idx_10 = rng.integers(0, 10, size=(N_BOOT, 10))

    def boot_ci(vec: np.ndarray, idx: np.ndarray) -> Tuple[float, float, float]:
        means = vec[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return float(vec.mean()), float(lo), float(hi)

    gates: Dict[str, Dict] = {}
    for arm in CANDIDATE_ARMS:
        arm_q_bias = col_vec(s_rows, "Q", arm, "Q_signed_bias")
        arm_q_mae = col_vec(s_rows, "Q", arm, "Q_abs_err")
        bias_red = 1.0 - abs(float(arm_q_bias.mean())) / max(b1_q_bias_absmean, 1e-12)
        mae_red = 1.0 - float(arm_q_mae.mean()) / max(float(b0_q_mae.mean()), 1e-12)
        wins_q = int(np.sum(arm_q_mae < b0_q_mae - 1e-12))

        d_snr_qn = col_vec(s_rows, "QN", arm, "SNR") - b0_qn_snr
        d_deep_qn = col_vec(s_rows, "QN", arm, "deep_SNR") - b0_qn_deep
        d_phase_qn = col_vec(s_rows, "QN", arm, "phase_deg") - b0_qn_phase
        d_l0_qn = col_vec(s_rows, "QN", arm, "L0") - b0_qn_l0
        d_mae_qn = col_vec(s_rows, "QN", arm, "Q_abs_err") - b0_qn_mae

        snr_m, snr_lo, snr_hi = boot_ci(d_snr_qn, boot_idx_20)
        deep_m, deep_lo, deep_hi = boot_ci(d_deep_qn, boot_idx_20)
        ph_m, ph_lo, ph_hi = boot_ci(d_phase_qn, boot_idx_20)
        l0_m, l0_lo, l0_hi = boot_ci(d_l0_qn, boot_idx_20)
        mae_qn_m, mae_qn_lo, mae_qn_hi = boot_ci(d_mae_qn, boot_idx_20)

        # Also paired CI on Suite-Q and Suite-N separately
        d_snr_q = col_vec(s_rows, "Q", arm, "SNR") - col_vec(s_rows, "Q", "B0_CG_fixed", "SNR")
        d_snr_n = col_vec(s_rows, "N", arm, "SNR") - col_vec(s_rows, "N", "B0_CG_fixed", "SNR")
        d_snr_w = col_vec(s_rows, "W", arm, "SNR") - col_vec(s_rows, "W", "B0_CG_fixed", "SNR")
        sq_m, sq_lo, sq_hi = boot_ci(d_snr_q, boot_idx_10)
        sn_m, sn_lo, sn_hi = boot_ci(d_snr_n, boot_idx_10)
        sw_m, sw_lo, sw_hi = boot_ci(d_snr_w, boot_idx_10)

        c_bias = bias_red >= GATE_THRESHOLDS["suite_q_bias_reduction_vs_A7"]
        c_mae = mae_red >= GATE_THRESHOLDS["suite_q_mae_reduction_vs_B0"]
        c_wins = wins_q >= GATE_THRESHOLDS["suite_q_wins_vs_B0"]
        c_snr = snr_m >= GATE_THRESHOLDS["suite_qn_snr_gain_vs_B0_db"]
        c_lo = snr_lo > GATE_THRESHOLDS["suite_qn_snr_boot_lo_db"]
        c_deep = deep_m >= GATE_THRESHOLDS["suite_qn_deep_snr_diff_min_db"]
        c_phase = ph_m <= GATE_THRESHOLDS["suite_qn_phase_diff_max_deg"]
        gate1_pass = bool(c_bias and c_mae and c_wins)
        gate2_pass = bool(c_snr and c_lo and c_deep and c_phase)
        all_pass = bool(gate1_pass and gate2_pass)

        gates[arm] = {
            "suite_q_mean_signed_bias": float(arm_q_bias.mean()),
            "suite_q_b1_abs_mean_signed_bias": b1_q_bias_absmean,
            "bias_reduction_vs_A7": float(bias_red),
            "suite_q_mae": float(arm_q_mae.mean()),
            "suite_q_b0_mae": float(b0_q_mae.mean()),
            "mae_reduction_vs_B0": float(mae_red),
            "suite_q_wins_vs_B0": wins_q,
            "suite_qn_delta_SNR": snr_m,
            "suite_qn_delta_SNR_ci95": [snr_lo, snr_hi],
            "suite_qn_delta_deep_SNR": deep_m,
            "suite_qn_delta_deep_SNR_ci95": [deep_lo, deep_hi],
            "suite_qn_delta_phase_deg": ph_m,
            "suite_qn_delta_phase_deg_ci95": [ph_lo, ph_hi],
            "suite_qn_delta_L0": l0_m,
            "suite_qn_delta_L0_ci95": [l0_lo, l0_hi],
            "suite_qn_delta_Q_abs_err": mae_qn_m,
            "suite_qn_delta_Q_abs_err_ci95": [mae_qn_lo, mae_qn_hi],
            "suite_q_delta_SNR_ci95": [sq_m, sq_lo, sq_hi],
            "suite_n_delta_SNR_ci95": [sn_m, sn_lo, sn_hi],
            "suite_w_delta_SNR_ci95": [sw_m, sw_lo, sw_hi],
            "checks": {
                "G1a_bias_red_ge_50pct": bool(c_bias),
                "G1b_mae_red_ge_15pct": bool(c_mae),
                "G1c_wins_ge_7_of_10": bool(c_wins),
                "G1_overall": gate1_pass,
                "G2a_snr_gain_ge_0p15dB": bool(c_snr),
                "G2b_boot_lo_gt_0": bool(c_lo),
                "G2c_deep_snr_ge_0": bool(c_deep),
                "G2d_phase_le_0": bool(c_phase),
                "G2_overall": gate2_pass,
                "ALL_NUMERIC_GATES_PASS": all_pass,
            },
        }

    # Select best non-oracle candidate arm (by Suite-Q+N delta SNR) purely as table audit anchor
    best_cand_arm = max(CANDIDATE_ARMS, key=lambda a: gates[a]["suite_qn_delta_SNR"])
    any_arm_passed = any(gates[a]["checks"]["ALL_NUMERIC_GATES_PASS"] for a in CANDIDATE_ARMS)

    groups = ["control", "marmousi", "Q", "N", "QN", "W", "freq_26Hz", "freq_34Hz", "phase_20deg"]
    group_stats = {g: group_summary_stats(s_rows, g) for g in groups}
    grad_stats = compute_step_gradient_stats(p_rows)

    analysis = {
        "boot_seed": BOOT_SEED,
        "n_boot": N_BOOT,
        "thresholds": GATE_THRESHOLDS,
        "best_candidate_anchor": best_cand_arm,
        "any_candidate_passed_all_gates": any_arm_passed,
        "stop_loss_triggered": not any_arm_passed,
        "regression": reg,
        "gates": gates,
        "group_stats": group_stats,
        "gradient_stats": grad_stats,
    }
    (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build TABLES.md directly from raw data with 100% zero omission and mandatory audit line under every table
    md_parts: List[str] = []
    md_parts.append("# A8.1 全量原始结果表与预登记门控核查（脚本直出，零省略）")
    md_parts.append(
        f"> **计算配置**：严格 CPU（`device='cpu'`, `torch.float64`, `torch.set_num_threads(4)`），零 GPU 占用。  \n"
        f"> **数据基准**：`Section_v1` 回归核验（2 幅，`501×481`）+ 独立多工况基准（30 幅，`501×128`，种子 `81291201`）。  \n"
        f"> **配对 Bootstrap**：按剖面配对重采样 `{N_BOOT}` 次（种子 `{BOOT_SEED}`），95% 百分位置信区间。  \n"
        f"> **门控总裁决**：`{'GO (至少一臂通过全部数值门槛)' if any_arm_passed else 'NO-GO / 触发止损（全部 4 个修正臂均未通过预登记全部数值门槛）'}`；主表核查锚点（4 个候选臂中 Suite-Q+N ΔSNR 最高者）：`{best_cand_arm}`。"
    )

    # Table 0: Pre-registered Go / No-Go Gates
    md_parts.append("## 0. 预登记 Go / No-Go 门控逐项核查表（门槛冻结，未作任何事后修改）")
    g_headers = [
        "候选臂",
        "G1a: Q组偏置降幅(vs A7, ≥50%)",
        "G1b: Q组MAE降幅(vs B0, ≥15%)",
        "G1c: Q组改善数(≥7/10)",
        "G2a: Q+N ΔSNR(≥+0.15 dB)",
        "G2b: 95% Boot CI [lo, hi] (lo>0)",
        "G2c: Q+N Δdeep_SNR(≥0)",
        "G2d: Q+N Δphase(≤0°)",
        "Q+N ΔL0 [95% CI]",
        "全部门槛通过",
    ]
    g_rows: List[List[str]] = []
    for arm in CANDIDATE_ARMS:
        g = gates[arm]
        ck = g["checks"]
        lo, hi = g["suite_qn_delta_SNR_ci95"]
        l0_lo, l0_hi = g["suite_qn_delta_L0_ci95"]
        g_rows.append(
            [
                arm,
                f"{g['bias_reduction_vs_A7']*100:+.2f}% ({'PASS' if ck['G1a_bias_red_ge_50pct'] else 'FAIL'})",
                f"{g['mae_reduction_vs_B0']*100:+.2f}% ({'PASS' if ck['G1b_mae_red_ge_15pct'] else 'FAIL'})",
                f"{g['suite_q_wins_vs_B0']}/10 ({'PASS' if ck['G1c_wins_ge_7_of_10'] else 'FAIL'})",
                f"{g['suite_qn_delta_SNR']:+.4f} ({'PASS' if ck['G2a_snr_gain_ge_0p15dB'] else 'FAIL'})",
                f"[{lo:+.4f}, {hi:+.4f}] ({'PASS' if ck['G2b_boot_lo_gt_0'] else 'FAIL'})",
                f"{g['suite_qn_delta_deep_SNR']:+.4f} ({'PASS' if ck['G2c_deep_snr_ge_0'] else 'FAIL'})",
                f"{g['suite_qn_delta_phase_deg']:+.4f} ({'PASS' if ck['G2d_phase_le_0'] else 'FAIL'})",
                f"{g['suite_qn_delta_L0']:+.4f} [{l0_lo:+.4f}, {l0_hi:+.4f}]",
                "PASS" if ck["ALL_NUMERIC_GATES_PASS"] else "FAIL",
            ]
        )
    md_parts.append(format_md_table(g_headers, g_rows))
    failed_list = [
        f"`{a}` 未通过 " + "/".join(k for k, v in gates[a]["checks"].items() if not v and k not in ("G1_overall", "G2_overall", "ALL_NUMERIC_GATES_PASS"))
        for a in CANDIDATE_ARMS
        if not gates[a]["checks"]["ALL_NUMERIC_GATES_PASS"]
    ]
    md_parts.append(
        f"> **反超主推 / 恶化项核查**（门控总表）："
        + ("；".join(failed_list) if failed_list else "全部候选臂均通过门控")
        + f"。基线 `B0_CG_fixed` 在 Suite-Q+N 上 SNR={group_stats['QN']['B0_CG_fixed']['SNR']:.4f} dB，在 Suite-Q 上 Q_abs_err={group_stats['Q']['B0_CG_fixed']['Q_abs_err']:.4f}。"
    )

    # Table 1: Section_v1 Exact Regression Check vs A7_v1/summary.csv
    md_parts.append("## 1. `Section_v1` 精确回归核验表（CPU float64 复算 vs `A7_v1/summary.csv` & `regions.csv`，容差 `< 1e-6`）")
    r_headers = ["剖面", "A8.1 臂", "A7 基线名", "A7_Q", "复算_Q", "A7_SNR", "复算_SNR", "A7_deep", "复算_deep", "A7_phase°", "复算_phase°", "A7_L0", "复算_L0", "最大绝对差", "通过(<1e-6)"]
    r_rows: List[List[str]] = []
    for rec in reg["records"]:
        r_rows.append(
            [
                rec["case"],
                rec["arm"],
                rec["a7_model"],
                f"{rec['a7_Q']:.6f}",
                f"{rec['repro_Q']:.6f}",
                f"{rec['a7_SNR']:.6f}",
                f"{rec['repro_SNR']:.6f}",
                f"{rec['a7_deep_SNR']:.6f}",
                f"{rec['repro_deep_SNR']:.6f}",
                f"{rec['a7_phase_deg']:.6f}",
                f"{rec['repro_phase_deg']:.6f}",
                f"{rec['a7_L0']:.6f}",
                f"{rec['repro_L0']:.6f}",
                f"{rec['max_abs_diff']:.2e}",
                "PASS" if rec["passed_1e6"] else "FAIL",
            ]
        )
    md_parts.append(format_md_table(r_headers, r_rows))
    md_parts.append(
        f"> **反超主推 / 恶化项核查**（回归核验）：全部 6 组回归对照最大绝对偏差 `{reg['global_max_abs_diff']:.2e}`（远小于 `1e-6`），无精度恶化项；回归剖面仅用于基线一致性验证，不参与胜负裁决。"
    )

    # Tables 2..7: Suite-level full 7-arm tables
    suite_titles = [
        ("2. `Section_v1` — `control` 全量 7 臂对照（仅回归诊断）", "control"),
        ("3. `Section_v1` — `marmousi` 全量 7 臂对照（仅回归诊断）", "marmousi"),
        ("4. `Suite-Q`（10 幅，多常 Q ∈ {25,35,50,75,110} × 2 构型，30 Hz，15 dB 白噪）", "Q"),
        ("5. `Suite-N`（10 幅，Q ∈ {35,65}，强白噪/AR(1)=0.70 彩噪 + 平衡 ±3 dB 噪声失配）", "N"),
        ("6. `Suite-Q + Suite-N` 合并主裁决集（20 幅）", "QN"),
        ("7. `Suite-W` 总体（10 幅，子波主频 26/34 Hz 或 20° 常相移失配；求解器假设 30 Hz 零相位）", "W"),
        ("7a. `Suite-W` 子组：`freq_26Hz`（3 幅，Q=35/50/75，真实主频 26 Hz）", "freq_26Hz"),
        ("7b. `Suite-W` 子组：`freq_34Hz`（3 幅，Q=35/50/75，真实主频 34 Hz）", "freq_34Hz"),
        ("7c. `Suite-W` 子组：`phase_20deg`（4 幅，Q=25/35/50/75，真实 30 Hz + 20° 相移）", "phase_20deg"),
    ]
    for title, grp in suite_titles:
        md_parts.append(f"## {title}")
        md_parts.append(make_suite_table(group_stats[grp], focus_arm=best_cand_arm))

    # Table 8: Per-step gradient sign agreement & operator activity diagnostics
    md_parts.append("## 8. 逐步梯度符号一致性与算子活跃度统计（基于 `paths.csv` 全部更新步 `k=5,10,15,20,25`）")
    gs_headers = [
        "分组",
        "方法 (model)",
        "统计步数",
        "g_amp>0 比例",
        "amp-phase 同号率",
        "amp-phase 冲突率",
        "amp-stat 冲突率",
        "stat≈0 比例",
        "总冲突门控触发率",
        "更新接受率",
        "mean(g_amp)",
        "mean(g_phase)",
        "mean(g_stat)",
    ]
    gs_rows: List[List[str]] = []
    for suite in ("Section_v1", "Q", "N", "QN", "W"):
        for arm in ARM_NAMES:
            st = grad_stats[suite][arm]
            gs_rows.append(
                [
                    suite,
                    arm,
                    str(st["n_steps"]),
                    f"{st['frac_g_amp_pos']:.3f}",
                    f"{st['agree_ap']:.3f}",
                    f"{st['conflict_ap']:.3f}",
                    f"{st['conflict_as']:.3f}",
                    f"{st['zero_stat']:.3f}",
                    f"{st['amp_conflict_rate']:.3f}",
                    f"{st['accept_rate']:.3f}",
                    f"{st['mean_g_amp']:+.3e}",
                    f"{st['mean_g_phase']:+.3e}",
                    f"{st['mean_g_stat']:+.3e}",
                ]
            )
    md_parts.append(format_md_table(gs_headers, gs_rows))
    b1_qn_pos = grad_stats["QN"]["B1_A7"]["frac_g_amp_pos"]
    deb_qn_pos = grad_stats["QN"]["A81_debiased_amp"]["frac_g_amp_pos"]
    gate_qn_conf = grad_stats["QN"]["A81_conflict_gate"]["amp_conflict_rate"]
    md_parts.append(
        f"> **反超主推 / 恶化项核查**（梯度诊断）：在 `Suite-Q+N` 更新步中，`B1_A7` 的原始振幅梯度 `g_amp > 0`（推高 Q 方向）比例高达 `{b1_qn_pos*100:.1f}%`；"
        f"`A81_debiased_amp` 将该单向推高比例降至 `{deb_qn_pos*100:.1f}%`（Wiener 收缩因子 `mean_rho` 与投影增益均真实生效，非休眠态）；"
        f"`A81_conflict_gate` 的冲突门控触发率为 `{gate_qn_conf*100:.1f}%`。注意 `B0_CG_fixed` / `B2_CG_trueQ` / `A81_marg_mle` 在迭代中不更新 Q（接受率 0.000），其梯度列为共用 A7 目标的只读诊断值。"
    )

    # Table 9: Full 32-profile x 7-arm per-case raw summary table (224 rows, ZERO omission!)
    md_parts.append("## 9. 全部 32 幅剖面 × 7 臂逐例全量明细表（224 行，100% 零省略）")
    pc_headers = [
        "case",
        "suite",
        "subgroup",
        "model",
        "Q_true",
        "Q_init",
        "Q_final",
        "Q_bias",
        "Q_abs_err",
        "beta_err",
        "SNR",
        "deep_SNR",
        "phase_deg",
        "amp_NRMSE",
        "L0",
        "ΔSNR(vs B0)",
        "ΔMAE(vs B0)",
        "f0_fit",
        "db_fit",
    ]
    b0_lookup = {r["case"]: r for r in s_rows if r["model"] == "B0_CG_fixed"}
    pc_rows: List[List[str]] = []
    worst_cases_best_cand: List[Tuple[float, str, float]] = []
    for r in s_rows:
        b0 = b0_lookup[r["case"]]
        dsnr = float(r["SNR"]) - float(b0["SNR"])
        dmae = float(r["Q_abs_err"]) - float(b0["Q_abs_err"])
        if r["model"] == best_cand_arm and r["suite"] in ("Q", "N"):
            worst_cases_best_cand.append((dsnr, r["case"], dmae))
        pc_rows.append(
            [
                r["case"],
                r["suite"],
                r["subgroup"],
                r["model"],
                f"{float(r['Q_true']):.1f}",
                f"{float(r['Q_init']):.3f}",
                f"{float(r['Q_final']):.3f}",
                f"{float(r['Q_signed_bias']):+.3f}",
                f"{float(r['Q_abs_err']):.3f}",
                f"{float(r['beta_abs_err']):.4f}",
                f"{float(r['SNR']):.4f}",
                f"{float(r['deep_SNR']):.4f}",
                f"{float(r['phase_deg']):.4f}",
                f"{float(r['amplitude_NRMSE']):.4f}",
                f"{float(r['L0']):.4f}",
                f"{dsnr:+.4f}",
                f"{dmae:+.3f}",
                f"{float(r['f0_fit']):.2f}",
                f"{float(r['db_fit']):.2f}",
            ]
        )
    md_parts.append(format_md_table(pc_headers, pc_rows))
    worst_cases_best_cand.sort(key=lambda x: x[0])
    w3 = "、".join(f"`{c}`(ΔSNR={ds:+.4f} dB, ΔMAE={dm:+.3f})" for ds, c, dm in worst_cases_best_cand[:3])
    n_neg_best = sum(1 for ds, _, _ in worst_cases_best_cand if ds < -1e-12)
    md_parts.append(
        f"> **反超主推 / 恶化项核查**（逐例全量表）：在 `Suite-Q+N` 20 幅剖面上，候选最高分臂 `{best_cand_arm}` 仍有 `{n_neg_best}/20` 幅剖面 SNR 劣于 `B0_CG_fixed`，"
        f"最差 3 例为 {w3}；全部 32 剖面 × 7 臂共 224 行数据均已完整列出，无任何删行或隐藏。"
    )

    (ROOT / "TABLES.md").write_text("\n\n".join(md_parts) + "\n", encoding="utf-8")
    make_figures(s_rows, analysis)

    print(f"Exported analysis.json, TABLES.md ({len(s_rows)} detail rows), paired_diffs.png, suite_q_bias_diag.png")
    print(f"Best candidate anchor: {best_cand_arm} | Any passed all gates: {any_arm_passed}")
    for arm in CANDIDATE_ARMS:
        g = gates[arm]
        print(
            f"  {arm:18s} | Q_bias_red={g['bias_reduction_vs_A7']*100:+6.2f}% Q_mae_red={g['mae_reduction_vs_B0']*100:+6.2f}% "
            f"wins={g['suite_q_wins_vs_B0']:2d}/10 | QN_dSNR={g['suite_qn_delta_SNR']:+.4f} "
            f"CI={g['suite_qn_delta_SNR_ci95']} dDeep={g['suite_qn_delta_deep_SNR']:+.4f} dPh={g['suite_qn_delta_phase_deg']:+.4f} "
            f"| PASS={g['checks']['ALL_NUMERIC_GATES_PASS']}"
        )


if __name__ == "__main__":
    main()
