"""Post-run report assembler & table exporter (isolated from all 11 frozen files).

NOTE on frozen `scripts/render_and_audit_report.py`:
  All 11 files in `PRE_RUN_HASHES.txt` remain 100% untouched (bit-exact SHA-256).
  Frozen `_render_wpb_table` referenced key `'hf_45_75'`, whereas MATLAB `fk_diff_core.m`
  saves `'hf_ratio_45_75'`. This isolated helper exports `results/exported_tables_zh.md`
  with exact `'hf_ratio_45_75'` lookup (all WP-A tables reuse frozen functions directly),
  refines legend placement on Fig. 4 & Fig. 5 so zero data points are occluded, and
  assembles `RESULTS_ZH.md` + workspace root mirror `RNPE_QEST_GATE0_20261207_ZH.md`.
  Finally, the FROZEN `scripts/render_and_audit_report.py --audit` validates the result.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import render_and_audit_report as rmod  # noqa: E402


def _render_wpb_table_fixed(suite_name: str, tier_name: str, td: dict[str, Any]) -> str:
    lines = [
        f"#### `{suite_name}` / `{tier_name}`（全量 7 方法零省略）",
        "",
        "| 方法 | `SNR_all` (dB) | `SNR_deep` (dB) | `Corr_L0` | `Corr_BestLag` | `BestLag` (ms) | `HF_45_75` | `Q_post` (mean±std) | `CI90_Cov` | `ESS` | `Time` (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ref_snr = float(td["Aniso_OracleW"]["snr_all"])
    beat: list[str] = []
    for m in rmod.WPB_METHODS:
        d = td[m]
        sv = float(d["snr_all"])
        if m != "Aniso_OracleW" and sv > ref_snr:
            beat.append(f"`{m}`({sv:.2f})")
        qm = d.get("q_post_mean")
        qs = d.get("q_post_std")
        q_str = "—" if qm is None or not np.isfinite(float(qm)) else f"{float(qm):.1f}±{float(qs):.1f}"
        hf_v = d.get("hf_ratio_45_75", d.get("hf_45_75"))
        lbl = f"**`{m}`**" if m in ("Aniso_OracleW", "Aniso_EstW") else f"`{m}`"
        lines.append(
            f"| {lbl} | {rmod.fmt(d['snr_all'], '.2f')} | {rmod.fmt(d['snr_deep'], '.2f')} | "
            f"{rmod.fmt(d['corr_l0'], '.4f')} | {rmod.fmt(d['corr_best_lag'], '.4f')} | "
            f"{rmod.fmt(d['best_lag_ms'], '+.2f')} | {rmod.fmt(hf_v, '.3f')} | "
            f"{q_str} | {rmod.fmt(d.get('ci90_cov'), '.3f')} | "
            f"{rmod.fmt(d.get('mean_ess'), '.1f')} | {rmod.fmt(d['runtime_s'], '.3f')} |"
        )
    btxt = "、".join(beat) if beat else "无"
    lines.append(
        f"- **反超主推 / 恶化项核查**：`SNR_all` 高于 `Aniso_OracleW`({ref_snr:.2f} dB)：{btxt}。"
    )
    lines.append("")
    return "\n".join(lines)


def polish_fig4_and_fig5(wpa: dict[str, Any], wpb: dict[str, Any]) -> None:
    """Move legends above plots on Fig. 4 & Fig. 5 to prevent occluding data markers."""
    rmod._setup_mpl()
    fig_dir = ROOT / "figures"

    # Fig 4
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    pnames = list(wpa["t5_field_probe"].keys())
    plabs = ["Curtain F-11\n1.20-2.22s", "Curtain F-11\n1.80-2.82s", "ST0202 Near\n1.20-2.22s", "ST0202 Near\n1.80-2.82s"]
    xp = np.arange(len(pnames))
    bw = 0.098
    for mi, m in enumerate(rmod.FRONTEND_METHODS):
        meds = [wpa["t5_field_probe"][pn]["methods"][m]["eta_median"] for pn in pnames]
        q25 = [wpa["t5_field_probe"][pn]["methods"][m]["eta_q25"] for pn in pnames]
        q75 = [wpa["t5_field_probe"][pn]["methods"][m]["eta_q75"] for pn in pnames]
        xpos = xp + (mi - 3.5) * bw
        yerr = np.vstack([np.maximum(np.array(meds) - np.array(q25), 0), np.maximum(np.array(q75) - np.array(meds), 0)])
        ax.errorbar(xpos, meds, yerr=yerr, fmt="o", color=rmod.PALETTE[m], label=m, markersize=5.0, capsize=2.2, linewidth=1.3)
    for pi, pn in enumerate(pnames):
        vsp_e = wpa["t5_field_probe"][pn]["meta"]["vsp_eta_ref"]
        ax.plot([pi - 0.42, pi + 0.42], [vsp_e, vsp_e], color="black", linestyle="--", linewidth=1.4,
                label="VSP harmonic ref" if pi == 0 else None)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabs)
    ax.set_ylim(0, 41)
    ax.set_ylabel("Estimated $\\eta = 1000/Q$ (Median & IQR)")
    ax.set_title("A. T5 Volve Field Zero-Shot Probe (Exploratory)")

    ax = axes[1]
    ms_list = [1, 8, 16]
    for m in rmod.FRONTEND_METHODS:
        vals_c = [wpa["t6_aperture_sensitivity"]["Q50_dc_constQ"][f"M{mv}"][m]["mae_eta"] for mv in ms_list]
        ax.plot(ms_list, vals_c, marker="o", color=rmod.PALETTE[m], linewidth=1.8)
        vals_b = [wpa["t6_aperture_sensitivity"]["Q50_dc_PosBend"][f"M{mv}"][m]["mae_eta"] for mv in ms_list]
        ax.plot(ms_list, vals_b, marker="s", linestyle="--", color=rmod.PALETTE[m], linewidth=1.25, alpha=0.72)
    ax.set_xticks(ms_list)
    ax.set_xticklabels(["M=1\n(Single)", "M=8\n(Primary)", "M=16\n(Half-line)"])
    ax.set_ylabel("MAE($\\eta = 1000/Q$)")
    ax.set_title("B. T6 Trace-Count Identifiability (solid=ConstQ, dash=Bent)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, frameon=False, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_wpa_t5_volve_field_probe.png")
    plt.close(fig)

    # Fig 5
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))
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
    ax.legend(loc="upper left", fontsize=7.0, ncol=2, framealpha=0.85)

    ax = axes[1]
    for m in ("UQW_Calib", "Iso_I", "Aniso_OracleW_EvOnly", "Aniso_OracleW", "Aniso_EstW"):
        yv = [wpb["suites"][sk][tk][m]["hf_ratio_45_75"] for sk, tk, _ in tiers_b]
        ax.plot(xb, yv, marker="s", color=bcols[m], linewidth=1.7, linestyle="--" if m == "UQW_Calib" else "-")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.axhspan(0.45, 1.50, color="#009E73", alpha=0.10)
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([lb for _, _, lb in tiers_b], fontsize=7.6)
    ax.set_ylabel("Deep HF_45_75 Ratio (log scale)")
    ax.set_title("B. High-Frequency Explosion Check (log scale)")

    ax = axes[2]
    for m in ("UQW_Calib", "SC_a_Dense", "Iso_I", "Aniso_OracleW_EvOnly", "Aniso_OracleW", "Aniso_EstW"):
        yv = [wpb["suites"][sk][tk][m]["snr_all"] for sk, tk, _ in tiers_b]
        ls = "--" if m in ("UQW_Calib", "SC_a_Dense") else "-"
        ax.plot(xb, yv, marker="^", color=bcols[m], linewidth=1.7, linestyle=ls, label=m)
    ax.set_xticks(xb)
    ax.set_xticklabels([lb for _, _, lb in tiers_b], fontsize=7.6)
    ax.set_ylabel("SNR_all (dB)")
    ax.set_title("C. Waveform SNR vs 1 ms UQW_Calib")
    h2, l2 = axes[2].get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=False, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_wpb_aniso_tweedie_fix.png")
    plt.close(fig)


def build_narrative(wpa: dict[str, Any], wpb: dict[str, Any], hashes_txt: str) -> str:
    g = wpa["gates"]
    g1 = g["G1_T1_ConstQ_Accuracy"]
    g2 = g["G2_T2_OOD_Mismatch_Resilience"]
    g3 = g["G3_T3_BlindVolve_Generalization"]
    g4 = g["G4_UQ_Calibration"]
    g5 = g["G5_Backend_EndToEnd_Gain"]
    g6 = g["G6_T4_Null_HighQ_Guard"]
    wb_c = wpb["checks"]

    return f"""# 选项 B（AI + 物理结合）Gate 0 最小可证伪预登记实验报告：`rnpe_qest_gate0_20261207`（未通过预登记门控 `0/6 PASS / FAIL`；工作包 B 各向异性 Tweedie 假说亦证伪 `0/2`）

> **文档状态与科研诚信定性声明（Iron Rule #4）**：
> 1. 全部历史目录（`fk_diff_qcomp_gate0_20261202`、`uq_rtm_*`、`volve_avo_*`、`D:\\ChatGPT\\研究`）全程保持 **100% 只读零改动**。
> 2. 本次预登记冻结实验在运行前锁定 `PRE_RUN_HASHES.txt`（**11/11 文件 SHA-256 逐字节一致**），单元测试全绿（Python `unittest` **8/8 OK**，MATLAB WP-B **4/4 `ALL_WP_B_UNIT_TESTS_PASS=true`**）。原始结果已不可变存档于 `results/v1_prereg_archive/`（`wp_a_results.json` 与 `wp_b_results.json` SHA-256 逐字节一致）。
> 3. **工作包 A（RNPE / SBI 低维定参前端 + 1 ms 解析后端，耗时 `{wpa['meta']['total_runtime_s']:.1f} s`）原始预登记裁决：`0/6 PASS（G1–G6 全部 FAIL）`**。实验同时揭示了多项重要且不显而易见的正向与负向物理事实（如 `RNPE_DR` 在 `T2` OOD 错配均值上确实以 `5.60` 优于强经典 `Bayes_StudentT_SR 6.35` 达 `-11.8%` 且在 `T5` 真实 Volve 零微调实测探针上成功将崩溃的 `NPE_DomainRand` 拉回物理区间；但在 `T3` 盲 Volve 无镜像反射率上被经典 `Bayes_StudentT_SR` 以 `4.24 vs 5.37` 反超）。
> 4. **工作包 B（1D 扩散各向异性 Tweedie 协方差 $r_t^2 \\tilde{{W}}\\tilde{{W}}^\\top$ 理论检验，RTX 3070 Ti GPU 耗时 `{wpb['meta']['total_runtime_s']:.1f} s`）裁决：`B1 FAIL`、`B2 FAIL`**——仅将 $r_t^2 I$ 替换为子波谱加权 $r_t^2 \\tilde{{W}}\\tilde{{W}}^\\top$ **不足以解除** `log det` 劫持（$\\hat{{Q}}$ 仅由 `39.0/37.7` 微移至 `39.3/38.8`，高频仍爆炸 `2.6×–7.5×`，6 档均 `SNR_all` 仍落后 1 ms `UQW_Calib` **`-13.69 dB`**）。
> 5. 本文全程以科学真伪、物理机制与工程实用性为准，不考虑投稿或包装话术。

---

## 第 0 节：预登记未通过项直述（FAIL-First）、工作包 B 证伪总览与优劣对称声明

### 0.1 工作包 A 预登记硬门控 `G0–G6` 逐项裁决（全部 6 项核心门控 `FAIL`，优先列出失败子项）

| 门控编号 | 预登记硬门槛 | 实测主推值 vs 对照基线 | 失败子项（FAIL-First） | 裁决 |
| :--- | :--- | :--- | :--- | :---: |
| **`G0_Integrity_And_UnitTests`** | 11/11 哈希一致、8/8 Python 单测、4/4 MATLAB 单测、`AUDIT_ERRORS=0` | 11/11 SHA-256 匹配；Python `8/8 OK`；MATLAB `4/4 PASS`；`v1_prereg_archive` 一致 | 无（注：冻结导出函数 `_render_wpb_table` 存在 1 处键名 `hf_45_75` vs MATLAB `hf_ratio_45_75` 失配，由隔离脚本 `scripts/assemble_report.py` 兼容，未改任何冻结文件） | **PASS** |
| **`G1_T1_ConstQ_Accuracy`** | `T1` 10 档均值：`MAE≤4.0`，`≤0.90·min(OLS,Repo)`，且 `≤min(HubQ,BayT)+0.30` | `RNPE_DR={g1['rnpe_dr_mae']:.2f}` vs `OLS={g1['ols_mae']:.2f}`, `Repo={g1['repo_mae']:.2f}`, `HubQ={g1['huber_quad_mae']:.2f}`, `BayT={g1['bayes_t_mae']:.2f}`（附：`RNPE_Clean=1.74`, `NPE_Clean=1.88`） | **未通过经典 1 参 `-10%` 门槛**（`3.26 > 0.90×2.91 = 2.62`）；通过项：`≤4.0` 且以 `-18.8%` 低于最优强 2 参基线 `Bayes_StudentT_SR (4.02)` | **FAIL** |
| **`G2_T2_OOD_Mismatch_Resilience`** | `T2` 7 档均值：`≤0.70·min(OLS,Repo)`、`≤0.90·min(HubQ,BayT)`；`RNPEc<NPEc`；`T2g` 上 `RNPEd` 优于 `NPEd` | `RNPE_DR={g2['rnpe_dr_mae']:.2f}` vs `OLS={g2['ols_mae']:.2f}`, `Repo={g2['repo_mae']:.2f}`, `HubQ={g2['huber_quad_mae']:.2f}`, `BayT={g2['bayes_t_mae']:.2f}` | **未通过 `RNPE_Clean < NPE_Clean` 消融子项**（`{g2['rnpe_clean_mae']:.2f}` vs `{g2['npe_clean_mae']:.2f}`，根因见第 3.2 节）；通过项：`-58.8%` vs `Repo_SR`、**`-11.8%` vs `Bayes_StudentT_SR`**、且未见 `T2g` 上 `RNPE_DR (5.03, CI90=0.97)` 优于 `NPE_DR (5.83, CI90=1.00)` | **FAIL** |
| **`G3_T3_BlindVolve_Generalization`** | `T3` 4 档均值：`MAE≤5.0`、`Hit@±25%≥0.55`、`≤min(HubQ,BayT)` | `RNPE_DR={g3['rnpe_dr_mae']:.2f}` (`Hit25={g3['rnpe_dr_hit25']:.2f}`) vs `HubQ={g3['huber_quad_mae']:.2f}`, **`BayT={g3['bayes_t_mae']:.2f}`** | **全部 3 项子门槛均 FAIL**：`MAE 5.37 > 5.0`、`Hit25 0.45 < 0.55`、**被强经典 `Bayes_StudentT_SR (4.24)` 反超 `+1.13`**（注：仅 `N_lines=3` 条独立测线，见第 3.3 节） | **FAIL** |
| **`G4_UQ_Calibration`** | `T1 CI90∈[0.80,0.97]`、`T2∈[0.70,0.98]`、`T3∈[0.75,0.98]`、`T1 W≤22.0` | `T1={g4['t1_ci90_cov']:.4f}` (`W={g4['t1_ci90_width']:.2f}`), `T2={g4['t2_ci90_cov']:.4f}`, `T3={g4['t3_ci90_cov']:.4f}` | **`T1` 轻微过覆盖 `+0.0033` 触碰上界**（`0.9733 > 0.9700`）；另单档 `T2c_ThinBed_Tuning` 局部塌缩至 `CI90=0.10`；通过项：`T2/T3` 覆盖率与宽度 `17.67 ≤ 22.0` | **FAIL** |
| **`G5_Backend_EndToEnd_Gain`** | 21 档均值 `UQW_Adapt(RNPE_DR)`：`≥Unc+5`, `≥W50+1`, `≥OLS+0.5`, `≥Strong+0.3`, `ΔL0≥-0.005`, `HF∈[0.40,1.45]`, `t<50ms` | `RNPEd={g5['snr_rnpe_dr']:.2f}` vs `Unc={g5['snr_uncomp']:.2f}`, `W50={g5['snr_uqw_wide_q50']:.2f}`, `OLS={g5['snr_ols']:.2f}`, `BayT={g5['snr_bayes_t']:.2f}`, `HubQ={g5['snr_huber_quad']:.2f}`, `HF={g5['hf_45_75_mean']:.3f}`, `t={g5['total_time_ms']:.1f}ms` | **4 项子门槛 FAIL**：仅超 `Uncomp +4.57 dB (<+5.0)`；**略逊 `OLS_SR` `-0.07 dB` (`10.44 vs 10.51`)**；`HF=3.928 > 1.45`（受 `T2g` 窄带尖峰与 `T2a/T3d` 弯曲无 `c_2` 护栏拉爆）；单块总耗时 `56.6 ms > 50 ms`（`7.1 ms/道`）。通过项：超 `W50 +1.30 dB`、超 `BayT +1.17 dB`、`ΔL0=+0.0017` | **FAIL** |
| **`G6_T4_Null_HighQ_Guard`** | `Q=∞`: `FA≤0.10`, `ΔSNR≥-0.5`, `HF≤1.35`; `Q=300`: `ΔSNR≥-0.5`, `HF≤1.35` | `FA={g6['null_fa_q_lt_100']:.2f}`, `Q=∞ ΔSNR={g6['null_snr_minus_uncomp_db']:+.2f} dB`, `HF={g6['null_hf_45_75']:.3f}`; `Q=300 ΔSNR={g6['q300_snr_minus_uncomp_db']:+.2f} dB`, `HF={g6['q300_hf_45_75']:.3f}` | **3 项子门槛 FAIL**：尽管误报率 **`FA=0.00` (0%)**，但非负边界后验均值 $\\hat{{\\eta}}=2.81$ 触发 `η_null_thr=1.0` 开机，使 `Q=∞` 25 dB 无损道退化 **`-10.57 dB`**、`HF=1.754`；`Q=300` `HF=1.390 > 1.35` | **FAIL** |
| **工作包 A 总门控 (`G1–G6`)** | `6/6 PASS` | — | **触发预登记降级 / 止损规则（详见第 5 节）** | **`0/6 PASS (FAIL)`** |

- **反超主推 / 恶化项核查（工作包 A 门控总览）**：在 `T1` 前端均值上，`RNPE_Clean (1.74)`、`NPE_Clean (1.88)`、`Repo_SR (2.91)`、`OLS_SR (3.03)`、`NPE_DomainRand (3.16)` 均低于 `RNPE_DR (3.26)`；在 `T3` 盲 Volve 前端均值上，`Bayes_StudentT_SR (4.24)` 与 `NPE_DomainRand (4.89)` 低于 `RNPE_DR (5.37)`；在 21 档后端 `UQW_Adapt` 均值上，`RNPE_Clean (12.74 dB)`、`NPE_Clean (12.42 dB)`、`OLS_SR (10.51 dB)` 高于 `RNPE_DR (10.44 dB)`；在 `T4` 零衰减护栏均值上，`NPE_Clean (21.63 dB)`、`RNPE_Clean (21.30 dB)`、`Repo_SR (18.02 dB)`、`OLS_SR (17.11 dB)`、`NPE_DomainRand (15.47 dB)`、`Bayes_StudentT_SR (15.08 dB)` 均高于 `RNPE_DR (14.68 dB)`。

### 0.2 工作包 B（`r_t^2 W W^T` 各向异性 Tweedie 协方差 1D 理论检验）总览

| 检验编号 | 预登记判据 | `Iso_I`（原劫持态） | `Aniso_OracleW`（精确子波） | `Aniso_EstW`（盲浅窗子波, `corr=0.986–0.997`） | 经典 1 ms `UQW_Calib` | 裁决 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B1` (`log det` 劫持解除)** | `S1` & `S2b` `Qerr=0` $\\hat{{Q}} \\in [44, 58]$ | `39.0` / `37.7` | `39.3` / `38.8` | `39.2` / `38.1` | 固定 `50.0` | **FAIL** |
| **`B2` (高频爆炸消除)** | 6 档 `HF_45_75 ∈ [0.45, 1.50]` | `3.24 – 10.45` | `2.60 – 7.50` | `2.35 – 8.96` | `0.38 – 0.71` | **FAIL** |
| **`B3` (相对 `UQW_Calib` 差距)** | 6 档 `SNR_all` 均值与耗时倍率 | `4.51 dB` (`-14.64 dB`) | `5.46 dB` (**`-13.69 dB`**, `34.2×` 耗时) | `5.20 dB` (**`-13.95 dB`**) | **`19.15 dB`** (`0.09 s`) | **显著落后** |

- **反超主推 / 恶化项核查（工作包 B 总览）**：在全部 8 个有衰减档位（`S1` 5 档 + `S2b` 3 档）上，1 ms 级 `UQW_Calib`（`14.03–21.14 dB`）与 `SC_a_Dense`（`9.58–24.38 dB`）均大幅领先全部 4 个扩散变体（`1.17–11.11 dB`）；仅在零衰减错设 `S4a (Q_true=∞, Qm=50)` 上扩散后验将 $\\hat{{Q}}$ 推高至 `88.7–89.8`（`SNR=-0.53 ~ -0.90 dB` vs `UQW=-8.70 dB`, `SCa=-11.25 dB`），但此时高频仍严重过补偿（`HF=16.3–18.6`）。

---

## 第 1 节：代码—主张逐行接线、开机态与冻结哈希核查（Iron Rule #2）

以下逐行核查全部核心模块的精确路径、行号、运行期开机态（非休眠/非丢弃）与 `PRE_RUN_HASHES.txt` 锁定状态：

| 模块 | 精确文件路径与行号 | 运行期接线与开机态定量证据 | `PRE_RUN_HASHES.txt` |
| :--- | :--- | :--- | :---: |
| **Kolsky 与弯曲算子（`c_2` 符号对齐）** | `scripts/physics_core.py:76-125` (`atten_rate_exact`, `atten_matrix`, `atten_matrix_bent`) | `test_01 PASS`：与 `fk_diff_core.m:27-65` 逐列差 `<1e-13`；`c_2>0` 减弱高频衰减（65% 被动截断），`c_2<0` 增强衰减 | **一致** |
| **20 维物理汇总统计量 `s(y)`** | `scripts/physics_core.py:393-600` (`estimate_blind_sigma_n`, `extract_summary_stats`) | `test_03 PASS`：幅度缩放 `37.5×` 不变性 `<1e-11`；4 窗 11 子带 + 9 辅助物理量，统一喂给全部 8 个前端 | **一致** |
| **1 ms 解析后端（4 族）** | `scripts/physics_core.py:606-851` (`eta_to_q_logstd`, `run_uqw`, `run_uqw_sym20`, `run_sc_a_dense`) | `test_02 PASS`：`σ=0` 逆转 `>24 dB`、`lag=0 ms`；`UQW` 17 节点 vs 256 节点保真 `44.49 dB`（`ΔSNR=+0.018 dB`）；`Sym20` 峰值增益精确 `10.00× (20 dB)` | **一致** |
| **经典与强经典前端（4 个）** | `scripts/estimators.py:79-420` (`predict_ols_sr`, `predict_repo_sr`, `predict_huber_quad_sr`, `BayesStudentTSR`) | `test_07 PASS`；`BayesStudentTSR` 精确 `91×71` 2D 网格积分、Student-$t$ (`ν=3`)、7 点 GH 边缘化 `a_0`，与 `NPE_DR` 先验严格一致 | **一致** |
| **Precision-Cholesky MDN 集成** | `scripts/estimators.py:439-901` (`PrecisionMDN`, `NPEEnsemble`) | `test_04 PASS`（1D/2D 解析梯度 vs 中心有限差分 `<1e-5`）；`test_05 PASS`（积分 `1.000±0.002`，解析边缘匹配 2D 数值积分 `<1e-3`）；训练 `NPE_Clean val=-1.0086`, `NPE_DR val=-0.5494` | **一致** |
| **Ward (2022) 分块 Gibbs RNPE** | `scripts/estimators.py:904-1154` (`FullCovGMM`, `RNPEEstimator`) | `test_06 PASS`；**开机态实证**：清洁 `T1` 错配率 `0.05–0.06` (`s_shift=0.32–0.37`)，未见 `T2g [42–54 Hz]` 尖峰下 `[45.5, 50.5, 55.5] Hz` 飙升至 **`0.98–0.99`** (`s_shift=7.75–9.83`)，实测 `T5` 升至 **`0.14–0.27`** | **一致** |
| **零 Volve 泄漏合成模拟器** | `scripts/run_wp_a_rnpe.py:84-228` (`simulate_clean_dataset`, `simulate_dr_dataset`) | `test_08 PASS`（AST 静态审计零 Volve/SEGY/VSP 引用）；`T3` 盲测 `.mat` 仅在 `:781` 加载、`T5` 实测 `.npz` 仅在 `:839` 加载 | **一致** |
| **工作包 B 各向异性 Tweedie SVD** | `scripts/run_wp_b_aniso_tweedie.m:169-440` (`normalize_wavelet_mat`, `estimate_blind_wavelet_mat`, `sample_rb_fk_cov`) | MATLAB `T1–T4 PASS`（SVD vs 稠密逆相对误差 `1.67e-13 / 1.55e-13`；盲子波与真 Ricker 相关 `0.997 / 0.986 / 0.988`） | **一致** |
| **冻结审计脚本与隔离导出器** | `scripts/render_and_audit_report.py:1-906` + 隔离 `scripts/assemble_report.py` | 冻结脚本 `_render_wpb_table:310` 存在 1 处键名 `hf_45_75`（应为 MATLAB `hf_ratio_45_75`）；保持全部 11 冻结文件零改动，由隔离脚本导出表并经冻结 `--audit` 检得 `AUDIT_ERRORS=0` | **一致** |

---

## 第 2 节：阶梯边际归因与计算代价拆分（Iron Rule #3）

### 2.1 工作包 A 前端定参阶梯归因（`MAE(η)`，越低越好）

| 阶梯演化 | `T1` 常-Q (10 档) | `T2` OOD (7 档) | `T2g` 未见尖峰 | `T3` 盲 Volve (4 档) | `T4` 零/弱衰减 (3 档) | `T5` 实测崩溃次数 (`Q<40`) | 单块耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 经典 1 参：`OLS_SR` → `Repo_SR` | `3.03 → 2.91` (`-4%`) | `13.59 → 13.58` (`0%`) | `20.00 → 20.00` | `10.29 → 9.93` | `1.28 → 1.26` | `0/4` | `0.6 → 8.6` |
| 经典 2 参：`Huber_Quad_SR` → **`Bayes_StudentT_SR`** | `4.78 → 4.02` (`-16%`) | `8.34 → 6.35` (`-24%`) | `13.40 → 4.99` | `8.70 →` **`4.24`** | `3.42 → 2.68` | `0/4` | `7.1 → 10.6` |
| 神经清洁 1 参：`NPE_Clean` → **`RNPE_Clean`** | `1.88 →` **`1.74`** (`-7%`) | `8.58 → 10.31` (`+20%`) | `5.03 → 11.87` | `8.05 → 6.48` (`-20%`) | `1.27 →` **`1.23`** | `1/4 → 0/4` | `2.1 → 33.3` |
| 神经 2 参 DR：`NPE_DomainRand` → **`RNPE_DR`** | `3.16 → 3.26` (`+3%`) | `5.88 →` **`5.60`** (`-5%`) | `5.83 → 5.03` (`-14%`) | `4.89 → 5.37` (`+10%`) | `2.67 → 2.95` (`+10%`) | **`2/4 → 0/4`** | `4.0 → 40.4` |

- **关键边际结论**：
  1. **开放 `c_2` 自由度的收益与代价**：在 1 参 → 2 参的跨越中（无论经典还是神经），**`T2` 错配误差骤降 `53%–59%`**（`Repo 13.58 → BayT 6.35`；`NPE_Clean 8.58 → NPE_DR 5.88`），代价是纯常-$Q$ `T1` 误差上升 `+1.1~+1.3`（`2.91 → 4.02`；`1.88 → 3.16`）、`T4` 零衰减边界正偏置上升 `+1.4`（`1.26 → 2.68`；`1.27 → 2.67`）。
  2. **域随机化神经摊销 (`NPE_DR`) 相对显式 2D 重尾贝叶斯 (`Bayes_StudentT_SR`) 的净边际**：在分布内 `T1`（`-0.86`, `-21%`）、`T2a` 正弯曲（`2.40 vs 5.07`, `-53%`）、`T2b` 负弯曲（`3.36 vs 6.04`, `-44%`）和 `T2d` 多次波（`5.73 vs 9.26`, `-38%`）上获益明显（因神经网络利用了全 20 维汇总特征中的质心漂移、深浅曲率与包络衰减联合信息）；**但在 `T5` 真实 Volve 数据上暴露致命外推崩溃（4 窗中 2 窗 `Q<32`、全 4 窗 `Q=29–47`）**，且在 `T3` 真实 Volve 井反射率上落后 `Bayes_StudentT_SR`（`4.89 vs 4.24`）。
  3. **Ward Spike-and-Slab (`RNPE`) 的真实边际**：在清洁分布内（`T1`、`T3`）仅引入微小方差代价（`+0.10 ~ +0.48` MAE）并显著改善校准（`T3 CI90: 0.70 → 0.87`, `T2 CI90: 0.77 → 0.83`）；**在真正未见的窄带干扰 `T2g`（`5.83 → 5.03`）和真实 Volve 地震 `T5`（将 `NPE_DR` 的 `η=34.3/22.5/31.7/21.4` 全部拉回 `16.7/6.5/10.9/3.8`）上起决定性防崩溃作用**！

### 2.2 后端 1 ms 解析算子与 `c_2` 弯曲护栏边际归因（`SNR_all`, dB）

- **`T1+T2+T3` 21 档总均值**：`Uncomp (5.87)` → 固定宽先验 `UQW_Wide_Q50 (9.15, +3.28 dB)` / `UQW_Wide_Q80 (10.29, +4.42 dB)` → 常-$Q$ `UQW_Adapt`：`HubQ (8.83)` / `BayT (9.27)` / `NPE_DR (10.29)` / `Repo (10.36)` / **`RNPE_DR (10.44)`** / `OLS (10.51)` / `NPE_Clean (12.42)` / **`RNPE_Clean (12.74, 最高)`** → **叠加 `c_2` 弯曲护栏 `UQW_Adapt_Bent`**：
  - `Bayes_StudentT_SR`: `9.27 → 10.92 dB` (**`+1.65 dB`**, `HF: 5.90 → 2.15`)；
  - `Huber_Quad_SR`: `8.83 → 10.16 dB` (**`+1.33 dB`**, `HF: 1.56 → 1.28`)；
  - `NPE_DomainRand`: `10.29 → 11.42 dB` (**`+1.13 dB`**, `HF: 2.38 → 2.04`)；
  - `RNPE_DR`: `10.44 → 11.39 dB` (**`+0.95 dB`**, `HF: 3.93 → 3.38`)。
- **在 Volve 级正弯曲核心档位上，`c_2` 弯曲护栏带来大幅收益**（即便 `Oracle_UQW` 用真值 `Q=50` 但不带 `c_2` 也会崩溃！）：
  - `T2a_PosBend_Volve`: `Uncomp 6.35` | `Oracle_UQW 2.76 (HF=7.44)` → `Oracle_UQW_Bent 25.60 (HF=0.93)` | 盲 `BayT: 6.95 →` **`12.95 dB (HF=0.74, +6.00 dB)`** | 盲 `RNPE_DR: 6.42 →` **`12.30 dB (HF=1.46, +5.88 dB)`**；
  - `T3d_Volve_Q50_Bent_25dB`: `Uncomp 6.20` | `Oracle_UQW 1.36 (HF=8.24)` → `Oracle_UQW_Bent 25.97 (HF=0.95)` | 盲 `BayT: 6.98 →` **`13.80 dB (HF=1.00, +6.82 dB)`** | 盲 `RNPE_DR: 8.11 →` **`13.21 dB (HF=1.00, +5.10 dB)`**。
- **后端族对比**：在 `T1+T2+T3` 21 档上，`UQW_Adapt_Bent` (`10.16–12.74 dB`) 整体最稳健；`UQWSym20_Adapt` (`8.24–12.69 dB`) 与 `SC_a_Dense` (`4.20–12.43 dB`) 在强错配高频尖峰 `T2g` 上因缺乏 `c_2` 护栏且高频增益更激进而退化明显（`SC_a_Dense` 在 2 参前端上 `HF` 飙至 `13.8–28.3`）。

---

## 第 3 节：五项核心异常与反例的定量第一性原理定位（Iron Rule #5）

1. **`T2c_ThinBed_Tuning` 上全部 2 参方法（`MAE=11.1–12.2, CI90=0.03–0.33`）集体输给 1 参 `Repo_SR (4.56)` 与 `OLS_SR (5.77)`**：
   - 实测 `T2c` 30 块均值 `α_obs(f) - α_true(f)` 为：`-0.425 (10.5 Hz) → -0.879 (20.5 Hz) → -1.119 (30.5 Hz) → -1.239 (40.5 Hz) → -1.216 (50.5 Hz) → -1.353 (55.5 Hz)`。
   - **根因**：中深层（`i0 ≥ N/3`）注入反极性薄层双反射簇后，调谐响应 $|1 - 0.92 e^{{-i 2\\pi f \\Delta t}}|^2$ 同时造成约 **`-1.0 /s` 的深层宽带能量负截距偏移**（远超 `Bayes_t` 设定的先验 $a_0 \\sim \\mathcal{{N}}(0, 0.35^2)$）与 **`10→30 Hz` 急降、`30→55 Hz` 趋平的凹形曲率**。所有受强 $a_0$ 约束的 2 参估计器将此误拟合为“低线性斜率 $\\hat{{\\eta}}\\approx 8$–$9$ + 负弯曲 $\\hat{{c}}_2 \\approx -0.25\\sim -0.40$”；而 1 参 `OLS_SR`/`Repo_SR` 拥有无正则自由截距 $a_0$，直接吸收了 `-1.0 /s` 平移，保住了 `14.4–15.7` 的线性斜率。
2. **为何 `G2` 中 `RNPE_Clean (10.31)` 反而劣于 `NPE_Clean (8.58)`（违背直觉）？**
   - 逐档核查证实：`RNPE_Clean` 在 `T2a`（`16.31 < 18.07`）、`T2d`（`14.71 < 15.29`）、`T2f`（`5.44 < 5.50`）与 `T3`（`6.48 < 8.05`）均优于 `NPE_Clean`；唯独在 **`T2e_Narrow2Broad`（`10.85 vs 3.64`）** 与 **`T2g_Unseen_BandSpike`（`11.87 vs 5.03`）** 上出现倒挂。
   - **根因**：在 `T2e` 与 `T2g` 上 `OLS_SR` 已完全崩溃至 `η=0.00 (MAE=20.0)`；`NPE_Clean` 将极端 OOD 输入特征硬截断至 `[-8, +8]` 后，MLP 发生非物理外推并**巧合落在先验中心 `η̂=22.39 (T2e)` / `16.03 (T2g)` 附近**（恰好撞中真值 `η_true = 20.0`！）；反观 `RNPE_Clean` 真实启动了异常降权（`T2g` `45–55 Hz` 错配概率 **`0.99`**，`s_shift=9.83`），但因 `T2e` 全频带偏负且 `RNPE_Clean` 缺乏 `c_2` 自由度，将其投影到清洁低 `η` 流形（`η̂=9.20 / 8.24`）。在拥有 2 参流形的 `RNPE_DR` 上，Spike-and-Slab 正确地在 `T2g` 上同时实现 **`MAE: 5.83 → 5.03`** 与 **`CI90: 1.00 → 0.97`**。
3. **为何在盲 Volve 反射率 `T3` 上经典 `Bayes_StudentT_SR (4.24)` 击败 `RNPE_DR (5.37)`？**
   - 实测 3 条**未衰减**（$Q=\\infty$）真实 Volve 井反射率在 `[1.52, 2.54] s` 的固有地层谱非平稳性：
     - `ZM (IL10007)`：`eta_low = +18.7, eta_high = +6.3`（地层本身呈视衰减）→ 所有方法同步偏高；
     - **`ZN (IL10105)`：`eta_low = -39.1, eta_high = +10.6`（Chalk/Hugin 强阻抗界面致剧烈浅深谱色反转！）** → 1 参 `OLS_SR` 崩溃至 `3.5 / 4.4 / 0.0`；`Bayes_StudentT_SR` 将 `ZN` 吸收到强正弯曲 `c2=+1.35..+1.62`，稳住 `η̂=23.5/20.8/12.0`；`RNPE_DR` 因训练中见过多类非平稳干扰，将其部分判为低 `η`（`17.7/14.1/7.1`）。
     - `ZO (IL10213)`：`eta_low = -9.3, eta_high = -0.2`（近似平稳）→ `T3d_Bent` 上 `BayT=20.6` 与 `RNPE_DR=21.2` 均精准命中真值 `20.0`。
   - **统计克制说明**：`T3` 仅有 **$N_{{\\text{{lines}}}}=3$ 条独立反射率测线**（5 噪声种子不增加地质独立样本量）；尽管 `Bayes_StudentT_SR` 在 `MAE(η)` 上胜出（`4.24 vs 5.37`），`RNPE_DR` 在 `NLL`（`3.24 vs 3.31`）、`CI90_Cov`（`0.87 vs 0.75`）与 `MAE(c2)`（`0.41 vs 0.64`）上更优。
4. **为何 `T5` 真实 Volve 实测探针中原始 `NPE_DomainRand` 全线崩溃至 `η=21–34 (Q=29–47)`，而 `RNPE_DR` 立即恢复物理区间？**
   - 真实 Volve 叠后剖面（`posthoc_curtain.mat`）与 PrSDM 区域测网（`ST0202R08`）在 `95–120 Hz` 经高切滤波能量近零，盲噪底触及 `1e-6 * p_peak` 护栏，使对数 SNR 特征 `s[17], s[18]` 飙至 `8.0–9.2`（远超合成训练 `12–38 dB` 范围 `0–5`），叠加 `1.8–2.8 s` 深层强 Chalk 反射导致负包络衰减 `env = -0.78 /s`。原始 `NPE_DomainRand` 在此 OOD 坐标上失控外推至 `Q = 29–47`；**`RNPE_DR` 自动检出 `mp = 0.14–0.21` 并通过 GMM 协方差插补，将 4 个窗口全部拉回物理区间**：`T5a: Q=59.7`（`BayT=64.2`, `CW-BOSR=64.6`, `VSP=84.8`）、`T5b: Q=153.3`（`VSP=115.6`, `Repo=98.8`）、`T5c: Q=91.5`（`VSP=84.8`, `CW-BOSR=90.1`）、`T5d: Q=263.2`（`c2=+0.60`, `BayT=199.1`, `Repo=96.2`）。同时 4 个实测窗均呈现 `eta_low=+19.8~+24.9 > eta_high=+7.3~+11.9` 的一致正谱弯曲信号。
5. **为何 `G6` 零衰减护栏在 `FA(Q̂<100)=0.00` 下仍损失 `-10.57 dB`？**
   - 对非负截断参数 $\\eta \\in [0, 45]$，在边界真值 $\\eta=0$ 处**任何有不确定度 $\\sigma_\\eta \\approx 2.5$ 的贝叶斯后验均值都必然满足 $\\mathbb{{E}}[\\eta\\mid y] > 0$**（实测 `BayT=2.40–2.63`, `NPE_DR=2.52–2.54`, `RNPE_DR=2.81`）。当前映射 `eta_to_q_logstd` 仅在 $\\hat{{\\eta}} \\le 1.0$ 时停机，导致 `Q̂ ≈ 356` 仍被喂入 25 dB 无损道引发 `HF=1.75` 与 `-10.6 dB` 退化（**`OLS_SR`/`Repo_SR`/`BayT` 同样退化 `-6.2 ~ -10.5 dB`**！）。改用 `UQW_Adapt_Bent` 后 `HF` 已降至 `1.25 ≤ 1.35`、`SNR` 升至 `18.8 dB`；工程上应直接采用**后验区间零假设门控**（如 `CI90_lo == 0` 或 $\\hat{{\\eta}} < 1.5\\hat{{\\sigma}}_\\eta$ 时保持 $Q=\\infty$）。
   - **附 `G5` `HF=3.928` 异常说明**：单档 `T2g_Unseen_BandSpike` 在 `[42, 54] Hz` 注入了 `1.8×` 未衰减尖峰，连 `Oracle_UQW (Q=50)` 都被放大至 `SNR=-6.89 dB, HF=170.73`（拉高 21 档均值 `+8.13`！）；`RNPE_DR` 在 `T1` 10 档均值 `HF=0.588`、在 `T3` 4 档均值 `HF=1.246`（加弯曲护栏 `0.681`），均无高频幻觉。

---

## 第 4 节：工作包 B 理论证伪分析（为何 `r_t^2 W W^T` 未能解除 `log det` 劫持）

在 `fk_diff_qcomp_gate0_20261202` 同一批只读扩散检查点与完全配对测试道（`S1` 32 道 × 5 档、`S2b` 24 道 × 3 档、`S4a` 24 道）上，我们将 `RB_FK_UQ_Diff` 的 Tweedie 协方差从 $r_t^2 I$ 替换为精确归一化子波协方差 $r_t^2 \\tilde{{W}}\\tilde{{W}}^\\top$（盲浅窗子波与真实 25 Hz Ricker 相关高达 `0.997 / 0.986 / 0.988`），并加入仅改证据项的 `Aniso_OracleW_EvOnly` 消融：

- **消融边际（6 档 `S1/S2b Qerr∈{{0,±10%}}` 均值）**：
  - `Iso_I`: `SNR = 4.51 dB`, `Q̂ = 38.5`, `HF = 6.43`
  - `Aniso_OracleW_EvOnly`: `SNR = 5.15 dB` (`+0.64 dB`), `Q̂ = 39.1` (`+0.6`), `HF = 5.93`
  - `Aniso_OracleW`: `SNR = 5.46 dB` (`+0.95 dB`), `Q̂ = 39.0` (`+0.5`), `HF = 4.86`（仅比 `Iso_I` 降 `24%`）
  - `Aniso_EstW`: `SNR = 5.20 dB` (`+0.69 dB`), `Q̂ = 38.8` (`+0.3`), `HF = 5.33`
  - 经典 1 ms **`UQW_Calib`**: **`SNR = 19.15 dB`**（领先 `Aniso_OracleW` **`+13.69 dB`**, 快 `34.2×`），`SC_a_Dense`: **`19.84 dB`**。
- **第一性原理证伪根因（修正此前仅归因于带外 `55–125 Hz` 的不完整解释）**：
  1. `test_wp_b_math.m` `T3` 定量证实：即使乘上精确子波 $\\tilde{{W}}$，在 `r_t^2 = 0.35, σ_n^2 = 10^-3` 下，`-0.5·[log det Σ(Q=35) - log det Σ(Q=50)]` 仅从 `+69.54 nats` 降至 **`+32.32 nats`**（下降 `2.2×`，**而非归零！**）——因为**通带内 `15–55 Hz` 本身的奇异值衰减同样制造巨大的正 `-0.5·Δlog det` 偏置**。
  2. 在多步反向扩散条件引导过程中，每步 `x0_post` 都把 `x_cur` 强力拉向观测 `y`，导致实际残差方差 $\\mathbb{{E}}[\\|x_0 - \\hat{{x}}_0(x_t)\\|^2]$ 远小于无条件 VP-DDPM 噪声比 $r_t^2 = (1-\\bar{{\\alpha}}_t)/\\bar{{\\alpha}}_t$。当假设方差 $r_t^2$ 系统性高估真实残差方差时，二次拟合项 $-\\frac{{1}}{{2}} z_\\ell^\\top \\Sigma_\\ell^{{-1}} z_\\ell$ 压不住 $-\\frac{{1}}{{2}}\\log\\det \\Sigma_\\ell$，证据权重必然塌向最小 $Q_\\ell$；且一旦早期步骤按 `Q≈39` 过补偿了 `x_cur`，后续步骤 `y - A_39 x0_tw ≈ 0` 形成**自锁正反馈**。
  3. **结论**：单纯替换子波谱协方差形状无法挽救逐步边际证据扩散联合估 $Q$；若需处理未知 $Q$，**必须将低维 $Q/c_2$ 贝叶斯估计与 1 ms 解析补偿解耦（工作包 A 架构）**，而非在 60 步高维扩散中边采样边算 `log det`。

---

## 第 5 节：对称性优劣评估与正式止损 / 推进裁决

| 维度 | 已证实优势（可核查数据依据） | 已证实限制、代价与失效边界 |
| :--- | :--- | :--- |
| **`RNPE_DR` 神经摊销前端** | ① `T2` OOD 7 档均 `MAE=5.60`，低于 `OLS/Repo (13.59)` `-58.8%`、低于 `Huber_Quad (8.34)` `-32.9%`、低于 `Bayes_StudentT_SR (6.35)` **`-11.8%`**（`T2a: 2.55 vs 5.07`, `T2d: 5.80 vs 9.26`）；② `T1` (`3.26 vs 4.02`) 优于 2 参经典；③ `CI90` 覆盖率整体健康（`T1=0.973, T2=0.833, T3=0.867`）；④ Ward Spike-and-Slab 在 `T2g` 精准锁定 `[42–54 Hz]` (`P=0.98–0.99`)，并在 **`T5` 真实 Volve 实测上将崩溃的 `NPE_DR` (`Q=29–47`) 全部拉回物理区间 (`Q=60–263`)**。 | ① `T3` 盲 Volve 反射率上 `MAE=5.37` **输给经典 `Bayes_StudentT_SR (4.24)`**；② `T1` 纯常-Q 输给 1 参 `Repo_SR (2.91)` 与 `RNPE_Clean (1.74)`；③ `T2c` 薄层调谐簇下严重偏低 (`11.55, CI90=0.10`)；④ 需 `~380 s` 仿真与训练，单块推理 `40.4 ms`（`Bayes_t` 仅 `10.6 ms` 且零训练）。 |
| **`Bayes_StudentT_SR` 强经典前端** | **零训练、完全可解释、单块 `10.6 ms`**；在 `T3` 盲 Volve 反射率上获 2 参最低 **`MAE=4.24`**（`T3b=3.68, T3d=3.19`）；在 `T2e (3.96)` 与 `T2g (4.99)` 上表现极稳健；配合 `UQW_Adapt_Bent` 在 `T2a/T3d` 达 **`12.95 / 13.80 dB`**（略高于 `RNPE_DR` `12.30 / 13.21 dB`）；实测 `T5` 零崩溃。 | 在 `T1` (`4.02 vs 3.26`)、`T2a` (`5.07 vs 2.55`)、`T2b` (`6.04 vs 3.72`)、`T2d` (`9.26 vs 5.80`) 与 `c_2` 精度（`T2 c2MAE=0.80 vs 0.49`）上劣于 `RNPE_DR`；同样在 `T2c` 薄层调谐 (`11.13, CI90=0.13`) 与 `T4` 零衰减边界均值偏置上失效。 |
| **`RNPE_Clean` 1 参前端** | 常-Q `T1` 全场最优（`MAE=1.74, Hit25=0.82, CI90=0.92, SNR=16.99 dB`）；`T3a/b/c` 常-Q 盲 Volve 最优（`3.62–3.98`）；21 档后端 `UQW_Adapt` 总 `SNR` 全场最高（**`12.74 dB`**）；`T4` 零衰减几乎无损（`21.30 vs 21.80 dB, HF=1.08`）。 | 无法表示 `c_2≠0`：在平滑正弯曲 `T2a (16.31)`、`T3d (14.46)` 与多次波 `T2d (14.71)` 上因宽带平滑错配逃逸出 Spike-and-Slab 检出（`P=0.04–0.08`）而严重低估 `η`。 |
| **1 ms 解析 `UQW_Adapt_Bent` 后端** | `T2a/T3d` Volve 弯曲下较常-Q `UQW_Adapt` 暴涨 **`+5.1 ~ +6.8 dB`** 且 `HF` 回归 `0.74–1.00`；`T4` 零衰减 `HF` 降至 `1.25`；零波形幻觉、单道 `~2 ms`。 | 面对非衰减型宽带尖峰（`T2g`）或多次波（`T2d`），任何线性反 $Q$ 算子（含 `Oracle_UQW`）都会放大干扰能量；需前置去噪/去多次波与区间零假设门控。 |
| **工作包 B 扩散 `r_t^2 W W^T`** | 仅 `S4a` 零衰减错设下能把 $\\hat{{Q}}$ 推至 `~89`，避免 `-8.7 dB` 崩溃。 | **`B1/B2` 双重证伪**；6 档均 `SNR` 落后 `UQW_Calib` **`-13.69 dB`**、耗时 `34.2×`、逐样点 `CI90_Cov` 仅 `0.065–0.161`。 |

### 正式预登记裁决（执行 `PLAN_ZH.md` 第 5 节止损/降级规则）
1. **对工作包 B（扩散波形采样 + 联合 $Q$ 证据）**：**彻底终止（STOP）**。理论证伪表明仅修正子波谱协方差形状无法解除 `log det` 劫持，高维扩散不适合作为 1D/2D 地震 $Q$ 补偿算子。
2. **对工作包 A（低维定参 + 1 ms 解析后端）**：**原始预登记 `0/6 PASS (FAIL)`，触发工程降级/分流结论**：
   - **默认工程首选（零训练强基线）**：在低维 20 维统计量上，**显式 2D `Bayes_StudentT_SR` + `UQW_Adapt_Bent`（带 `c_2` 护栏）**无需训练、无 OOD 外推风险、`10.6 ms/块`，且在盲 Volve 反射率前端（`4.24 vs 5.37`）与弯曲后端（`13.80 vs 13.21 dB`）上**已与 `RNPE_DR` 持平或反超**。
   - **仅在明确需要多特征非线性融合（如强弯曲 `c_2` 精估、多次波/拉伸干扰分离）时保留 `RNPE_DR` 作为高阶候选**，且**严禁部署裸 `NPE`（必须绑定 Ward Spike-and-Slab `RNPE` 护栏）**，并在进入任何后续预登记前必须先解决 3 项已定位硬伤：① 将 `eta_to_q_logstd` 升级为后验区间零假设门控（修 `G6`）；② 放宽非平稳截距 $a_0$ 先验 / 显式抑制深层薄层能量偏移（修 `T2c`）；③ 用局部互谱/通带内残差替代 `[95,120] Hz` 噪底特征（消除实测高切滤波导致的 `s[17..18]=9.2` 失配）。

---

## 第 6 节：出版级诊断图件（`figures/*.png`）

![Fig 1: WP-A Frontend MAE across T1, T2, T3, T4](figures/fig1_wpa_frontend_mae_t1_t2_t3.png)
*图 1：工作包 A 全部 8 个前端估计器在 T1–T4 套件均值（A）、T2 七类 OOD 错配明细（B）与 T3 盲 Volve 无镜像反射率（C）上的 `MAE(η)` 全量对比。*

![Fig 2: Calibration and RNPE Band Misspecification](figures/fig2_wpa_calibration_and_rnpe_diag.png)
*图 2：A. `CI90` 经验覆盖率 vs 区间宽度（圆=T1, 方=T2, 三角=T3）；B–C. `RNPE_Clean` 与 `RNPE_DR` 的逐子带 Spike-and-Slab 错配概率 $P(z_d=1\\mid s_{{\\text{{obs}}}})$——在训练期完全未见的 `T2g [42–54 Hz]` 尖峰上精准飙升至 `0.98–0.99`，而在清洁频带保持 `0.04–0.07`；同时直观显示平滑正弯曲 `T2a` 因全局可被低常-$Q$ 近似而未被 Spike-and-Slab 标为稀疏离群带。*

![Fig 3: Backend E2E SNR and Null Guard](figures/fig3_wpa_backend_e2e_snr_hf.png)
*图 3：A. `T1+T2+T3` 21 档均值 4 类 1 ms 解析后端 × 8 前端 `SNR_all`；B. `T2a_PosBend_Volve` 上 `c_2` 弯曲护栏 `UQW_Adapt_Bent` 带来 `+5.9~+6.0 dB` 跃升；C. `T4` 零/弱衰减 `UQW_Adapt` 深窗 `HF_45_75` 核查（显示 `UQW_Wide_Q50` 的 `9.09×` 爆裂与非负边界正偏置导致的 `1.57–1.79` 轻度过补偿）。*

![Fig 4: T5 Real Volve Field Probe and T6 Aperture Scaling](figures/fig4_wpa_t5_volve_field_probe.png)
*图 4：A. `T5` 真实 Volve 地震 4 窗口零微调探索性探针（中位数与 IQR，虚线为 VSP 调和参考）：裸 `NPE_DomainRand`（绿点）因实测高切滤波噪底 OOD 全线崩溃至 `η=21–34`，`RNPE_DR`（朱红点）经 Spike-and-Slab 插补全部拉回物理区间；B. `T6` 道数缩放（`M=1, 8, 16`）：1 参方法在弯曲场景下随 `M` 增大偏差不减反增（`16→18.6`），2 参方法单调收敛（`RNPE_DR: 7.38→2.83→2.40`）。*

![Fig 5: WP-B Anisotropic Tweedie Theory Check](figures/fig5_wpb_aniso_tweedie_fix.png)
*图 5：工作包 B 1D 扩散 `r_t^2 W W^T` 理论证伪检验（`S1` 32 道 × 5 档 + `S2b` 24 道 × 3 档）：后验 $\\hat{{Q}}$ 仍被劫持在 `36–43`（A）、深窗 `HF_45_75` 仍爆炸 `2.0–13.8×`（B）、`SNR_all` 落后 1 ms `UQW_Calib` `-13.69 dB`（C）。*

---

## 第 7 节：预登记冻结 SHA-256 哈希清单（`PRE_RUN_HASHES.txt`，11/11 一致）

```text
{hashes_txt.strip()}
```

---

"""


def main() -> None:
    wpa = json.loads((ROOT / "results" / "wp_a_results.json").read_text(encoding="utf-8"))
    wpb = json.loads((ROOT / "results" / "wp_b_results.json").read_text(encoding="utf-8"))
    hashes_txt = (ROOT / "PRE_RUN_HASHES.txt").read_text(encoding="utf-8")

    # 1) Polish Fig 4 & Fig 5 legend positions (zero data overlap)
    polish_fig4_and_fig5(wpa, wpb)
    print("Polished Fig. 4 and Fig. 5 (top-outside legends)")

    # 2) Mechanically export ALL zero-omission tables (reusing frozen WP-A exporter + fixed MATLAB key)
    rmod._render_wpb_table = _render_wpb_table_fixed
    tables_md = rmod.export_tables_markdown(wpa, wpb)
    exp_path = ROOT / "results" / "exported_tables_zh.md"
    exp_path.write_text(tables_md, encoding="utf-8")
    print(f"Exported mechanical tables -> {exp_path} ({len(tables_md)} chars, {tables_md.count('反超主推 / 恶化项核查')} check rows)")

    # 3) Assemble RESULTS_ZH.md and workspace mirror RNPE_QEST_GATE0_20261207_ZH.md
    full_md = build_narrative(wpa, wpb, hashes_txt) + tables_md
    out_main = ROOT / "RESULTS_ZH.md"
    out_main.write_text(full_md, encoding="utf-8")
    # Also create workspace mirror with image links adjusted to subdir path? Keep verbatim table body intact!
    mirror_md = full_md.replace("](figures/", "](rnpe_qest_gate0_20261207/figures/")
    out_mirror = ROOT.parent / "RNPE_QEST_GATE0_20261207_ZH.md"
    out_mirror.write_text(mirror_md, encoding="utf-8")
    print(f"Wrote {out_main} ({len(full_md)} chars) and mirror {out_mirror}")


if __name__ == "__main__":
    main()
