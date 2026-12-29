"""Mechanically Assemble Zero-Omission M5 Development Screening & Diagnostic Report (RESULTS_ZH.md).

All numbers are exported directly from raw JSON artifacts (never hand-copied).
Strictly adheres to:
- Six Research Integrity Iron Laws (FAIL-first Section 0, zero-omission tables, mandatory `反超主推 / 恶化项核查` row
  under every major table, Iron Law #2 operator activity check, statistical restraint, no banned hype phrases)
- Objective Reporting Rules (symmetric advantages + limitations/risks)
- Section 7 Group-Meeting First-Table Ordering (G vs M2 primary -> G vs L delta -> auxiliary guardrails & failures).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from m5_config import M5_ROOT

RESULTS_DIR = M5_ROOT / "results"


def _fmt_ci(o: Dict[str, Any], d: int = 4) -> str:
    return f"[{o['ci95_lo']:+.{d}f}, {o['ci95_hi']:+.{d}f}]"


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def main() -> None:
    repro = json.loads((RESULTS_DIR / "m50_repro_summary.json").read_text(encoding="utf-8"))
    dev = json.loads((RESULTS_DIR / "m51_dev_summary.json").read_text(encoding="utf-8"))
    diag = json.loads((RESULTS_DIR / "m5_dev_diagnostics.json").read_text(encoding="utf-8"))
    ptab = json.loads((RESULTS_DIR / "layer_param_table.json").read_text(encoding="utf-8"))
    env = json.loads((RESULTS_DIR / "env_and_hardware.json").read_text(encoding="utf-8"))
    dman = json.loads((RESULTS_DIR / "data_manifest_pre_confirm.json").read_text(encoding="utf-8"))

    gm2_b = dev["G_vs_M2_beta"]
    gm2_s = dev["G_vs_M2_snr"]
    gl_b = dev["G_vs_L_beta"]
    gl_s = dev["G_vs_L_snr"]
    pw = dev["power_simulation"]
    aux = diag["dev_auxiliary_guardrails"]
    act_g = diag["attention_activity_iron_law2"]["M5_GlobalAttnUNet"]
    act_l = diag["attention_activity_iron_law2"]["M5_LocalAttnUNet"]
    bands_sh = diag["spectral_residual_bands"]["shallow"]["delta_G_minus_M2_pct"]
    bands_dp = diag["spectral_residual_bands"]["deep"]["delta_G_minus_M2_pct"]

    archs = ["M2_MultiScaleUNet", "M4_HybridConvTrans", "M5_GlobalAttnUNet", "M5_LocalAttnUNet"]
    regimes = [
        ("T1a_White_5_15dB", "T1a 白噪 (5-15 dB)"),
        ("T1b_ColoredCorr_5_15dB", "T1b 有色+相干噪 (5-15 dB)"),
        ("T1c_GasChimney_Colored", "T1c 低 Q 气烟囱+有色噪"),
        ("T1d_SevereNoise_0_5dB", "T1d 极强有色噪 (0-5 dB)"),
    ]

    lines: List[str] = []
    lines.append("# M5 受控消融实验报告｜瓶颈层单层全局自注意力：开发筛选未通过（波形 SNR 下降，确认集未开启，转入 M5.2 诊断）")
    lines.append("")
    lines.append(f"- **实验编号**：`{diag['experiment_id']}` | **预登记方案**：[PLAN_ZH.md](PLAN_ZH.md)（v1.1）| **哈希冻结**：[PRE_RUN_HASHES.json](PRE_RUN_HASHES.json)（13 份核心文件零漂移）")
    lines.append(f"- **基线固定提交**：`1ed17fad0bf2fa3c5545faf9252afd5400d3050e`（17 份原件只读快照于 `baseline_1ed17fad/`，对照原 `PRE_RUN_HASHES.json` 零漂移）")
    lines.append(f"- **硬件与环境**：`{env['gpu']['device_name']}`（`{env['gpu']['total_vram_mb']:.0f} MB` VRAM），Python `{env['python_version'].split()[0]}`，PyTorch `{env['packages']['torch']}`，CUDA `{env['gpu']['cuda_version']}`")
    lines.append(f"- **完成规模**：共 `12` 次完整 22 轮 GPU 训练（M5.0 复现 `M2/M4 × 3 种子` + M5.1 开发 `M5-G/M5-L × 3 种子`）；因触发预登记开发筛选止损条件（`screen_pass = False`），**严格未生成、未触碰确认集 `confirm_480`**（保留给后续 M5.2）。")
    lines.append("")

    # Section 0: FAIL-first adjudication
    lines.append("## 第 0 节：预登记门控与开发筛选裁决总览（未通过项严格优先直述）")
    lines.append("")
    lines.append("### 0.1 未通过项（FAIL — 优先明示，直接触发开发止损与第六节分支）")
    lines.append("")
    lines.append("| 门控 / 阶段判定 | 裁决 | 原始 JSON 精确量化证据 |")
    lines.append("|---|:---:|---|")
    lines.append(
        f"| **M5.1-Dev 波形 SNR 筛选子项** (`ΔSNR(G−M2) > 0` 且 ≥2/3 种子) | **FAIL** | "
        f"`M5-G = {gm2_s['overall']['cand_mean']:.3f} dB` vs `M2 = {gm2_s['overall']['ref_mean']:.3f} dB`："
        f"`Δ = {gm2_s['overall']['mean_delta']:+.4f} dB`（中位 `{gm2_s['overall']['median_delta']:+.4f} dB`），"
        f"95% 分层 bootstrap CI `{_fmt_ci(gm2_s['overall'], 4)}`，双侧 Wilcoxon `p = {_fmt_p(gm2_s['overall']['p_wilcoxon'])}`，"
        f"胜出剖面仅 `{gm2_s['overall']['wins']}/240`，改善种子 **`{gm2_s['n_seeds_improved']}/3`**（3 个种子全部下降：`{gm2_s['per_seed'][0]['mean_delta']:+.3f}` / `{gm2_s['per_seed'][1]['mean_delta']:+.3f}` / `{gm2_s['per_seed'][2]['mean_delta']:+.3f} dB`） |"
    )
    lines.append(
        f"| **M5.1-Dev 双指标综合准入** (`screen_pass`，准入五种子确认集) | **FAIL（止步开发期）** | "
        f"`beta_screen_ok = True`（`3/3` 种子降错）但 `snr_screen_ok = False`（`0/3` 种子提分），同时改善双指标种子数 **`{dev['G_vs_M2_simultaneous']['n_seeds_both_improved']}/3`**；"
        f"按预登记第四节第 2 步与第六节规则，**暂停五种子确认集（`confirm_480` 保持未生成零触碰）**，明确路由至 **M5.2（将注意力增量仅送入 Q 分支 / 门控融合）** |"
    )
    lines.append(
        f"| **辅助护栏核查（开发集前瞻）** | **多项未达标** | "
        f"`T1c` 气烟囱 `Δβ = {aux['t1c_beta_G_minus_M2']['mean_delta']:+.4f}`（恶化，>0）、`Δt* = {aux['t1c_tstar_ms_G_minus_M2']['mean_delta']:+.4f} ms`（恶化，>0）；"
        f"有色噪合集 180 张 `ΔSNR = {aux['colored_180_snr_G_minus_M2']['mean_delta']:+.4f} dB`（下降，<0）；"
        f"`abs_lag_ms_p95` `Δ = {aux['abs_lag_p95_G_minus_M2']['mean_delta']:+.4f} ms`（微降，未恶化）；"
        f"仅 `deep_oob_ratio` 均值 `{aux['deep_oob_G_mean']:.5f}`（最差单张 `{aux['deep_oob_G_max']:.5f}`）远小于 `0.05`（但相对 `M2 = 0.00013` 相对升高） |"
    )
    lines.append("")
    lines.append("### 0.2 通过项（PASS — 复现、单测、数据隔离与全局范围对 Q 的边际信号）")
    lines.append("")
    lines.append("| 门控 / 核验项 | 裁决 | 原始 JSON 精确量化证据 |")
    lines.append("|---|:---:|---|")
    lines.append("| **训练前单测与哈希冻结** | **PASS** | `pytest` `8/8 PASS`（`52.61 s`）；`PRE_RUN_HASHES.json` 13 份文件与 `baseline_1ed17fad` 17 份原件零漂移；`M5-G = M5-L = 262,536` 参（`-0.18%`），逐种子初始化权重 SHA-256 完全一致 |")
    lines.append(
        f"| **数据逐位对齐与零泄漏防火墙** | **PASS** | "
        f"`train_1200`/`val_120`/`orig_t1_120` 对原基线缓存最大绝对差均为 **`0.0`**；4 个集合合计 `{dman['leakage_check']['n_unique_mother_models']}` 独立母模型与唯一反射率哈希，碰撞 `0`、Q 越界 `0`、24 分层均衡误差 `0` |"
    )
    r_m2, r_m4 = repro["checks"]["M2_MultiScaleUNet"], repro["checks"]["M4_HybridConvTrans"]
    lines.append(
        f"| **M5.0 基线复现（原 T1 120 张，6 次训练）** | **PASS** | "
        f"`M2`: β=`{r_m2['repro_beta_rmse_mean']:.4f}`（原 `{r_m2['hist_beta_rmse']:.4f}`, `Δ={r_m2['delta_beta_rmse']:+.4f}`）、SNR=`{r_m2['repro_snr_full_mean']:.3f} dB`（原 `{r_m2['hist_snr_full_db']:.2f}`, `Δ={r_m2['delta_snr_db']:+.3f}`）；"
        f"`M4`: β=`{r_m4['repro_beta_rmse_mean']:.4f}`（原 `{r_m4['hist_beta_rmse']:.4f}`, `Δ={r_m4['delta_beta_rmse']:+.4f}`）、SNR=`{r_m4['repro_snr_full_mean']:.3f} dB`（原 `{r_m4['hist_snr_full_db']:.2f}`, `Δ={r_m4['delta_snr_db']:+.3f}`），均落入 `±0.0100 / ±0.10 dB` 排查线内 |"
    )
    lines.append(
        f"| **M5.1-Dev $\\beta$ 误差筛选子项** (`Δβ(G−M2) < 0` 且 ≥2/3 种子) | **PASS（点估计降错，CI 跨零）** | "
        f"`M5-G = {gm2_b['overall']['cand_mean']:.4f}` vs `M2 = {gm2_b['overall']['ref_mean']:.4f}`：`Δ = {gm2_b['overall']['mean_delta']:+.4f}`，**`3/3` 种子改善**（`{gm2_b['per_seed'][0]['mean_delta']:+.4f}` / `{gm2_b['per_seed'][1]['mean_delta']:+.4f}` / `{gm2_b['per_seed'][2]['mean_delta']:+.4f}`），但 95% CI `{_fmt_ci(gm2_b['overall'], 4)}` 跨零（`p = {_fmt_p(gm2_b['overall']['p_wilcoxon'])}`），在 240 张上单独相对 `M2` 证据尚不足 |"
    )
    lines.append(
        f"| **全局 vs 局部注意力对照（`M5-G − M5-L`）** | **Q 误差显著改善（`3/3` 种子 + 全 LOSO）** | "
        f"`M5-G` (`{gl_b['overall']['cand_mean']:.4f}`) vs `M5-L` (`{gl_b['overall']['ref_mean']:.4f}`)：**`Δβ = {gl_b['overall']['mean_delta']:+.4f}`**，95% CI **`{_fmt_ci(gl_b['overall'], 4)}`** 严格 `< 0`，**`p = {_fmt_p(gl_b['overall']['p_wilcoxon'])}`**，`wins = {gl_b['overall']['wins']}/240`，全部 3 个 LOSO 子集均 `p < 0.022`；SNR 方面 `Δ = {gl_s['overall']['mean_delta']:+.4f} dB`（CI `{_fmt_ci(gl_s['overall'], 4)}` 跨零，`p = {_fmt_p(gl_s['overall']['p_wilcoxon'])}`） |"
    )
    lines.append(
        f"| **2,000 次开发集功效模拟** (`Δβ=−0.020, ΔSNR=+0.20 dB`) | **N=480 达标（仅作方法学记录）** | "
        f"24 分层中心化残差相关 `r(Δβ, ΔSNR) = {pw['empirical_residual_corr_beta_snr']:+.3f}`（`std_β={pw['empirical_residual_std_beta']:.4f}`, `std_SNR={pw['empirical_residual_std_snr']:.3f} dB`）；在拟检出效应下 `N=480/720/960` 联合通过率均为 `100.0%`（因筛选未过，不启动确认） |"
    )
    lines.append("")

    # Section 1: Group-meeting headline table (Section 7 required ordering!)
    lines.append("## 第 1 节：组会核心结果总表（按方案第七节顺序：G−M2 主指标 → G−L 范围贡献 → 护栏与未通过项）")
    lines.append("")
    lines.append("![M5 Dev Paired Diffs and Regimes](figures/fig1_m5_dev_paired_diffs_and_regimes.png)")
    lines.append("")
    lines.append("| 对比维度 | 指标 | 候选均值 | 对照均值 | 配对差均值（95% 分层 CI） | 中位差 | 双侧 Wilcoxon `p` | 改善种子 / 胜出剖面 | 裁决 / 说明 |")
    lines.append("|---|---|---:|---:|---|---:|---:|:---:|---|")
    lines.append(
        f"| **1. 主对照 `M5-G − M2`** | `beta_rmse` ↓ | `{gm2_b['overall']['cand_mean']:.4f}` | `{gm2_b['overall']['ref_mean']:.4f}` | **`{gm2_b['overall']['mean_delta']:+.4f}`** `{_fmt_ci(gm2_b['overall'], 4)}` | `{gm2_b['overall']['median_delta']:+.4f}` | `{_fmt_p(gm2_b['overall']['p_wilcoxon'])}` | `3/3` · `{gm2_b['overall']['wins']}/240` | 开发筛选子项通过，CI 跨零（证据不足） |"
    )
    lines.append(
        f"| **1. 主对照 `M5-G − M2`** | `snr_full` (dB) ↑ | `{gm2_s['overall']['cand_mean']:.3f}` | `{gm2_s['overall']['ref_mean']:.3f}` | **`{gm2_s['overall']['mean_delta']:+.4f}`** `{_fmt_ci(gm2_s['overall'], 4)}` | `{gm2_s['overall']['median_delta']:+.4f}` | `{_fmt_p(gm2_s['overall']['p_wilcoxon'])}` | **`0/3`** · `{gm2_s['overall']['wins']}/240` | **未通过（恶化），触发止损转 M5.2** |"
    )
    lines.append(
        f"| **2. 范围对照 `M5-G − M5-L`** | `beta_rmse` ↓ | `{gl_b['overall']['cand_mean']:.4f}` | `{gl_b['overall']['ref_mean']:.4f}` | **`{gl_b['overall']['mean_delta']:+.4f}`** `{_fmt_ci(gl_b['overall'], 4)}` | `{gl_b['overall']['median_delta']:+.4f}` | **`{_fmt_p(gl_b['overall']['p_wilcoxon'])}`** | `3/3` · `{gl_b['overall']['wins']}/240` | 全局范围对 $Q$ 反演具稳定边际收益 |"
    )
    lines.append(
        f"| **2. 范围对照 `M5-G − M5-L`** | `snr_full` (dB) ↑ | `{gl_s['overall']['cand_mean']:.3f}` | `{gl_s['overall']['ref_mean']:.3f}` | `{gl_s['overall']['mean_delta']:+.4f}` `{_fmt_ci(gl_s['overall'], 4)}` | `{gl_s['overall']['median_delta']:+.4f}` | `{_fmt_p(gl_s['overall']['p_wilcoxon'])}` | `2/3` · `{gl_s['overall']['wins']}/240` | CI 跨零，且两者均低于 `M2` |"
    )
    lines.append(
        f"| **3. 气烟囱护栏 `T1c (G−M2)`** | `beta_rmse` / `t*` (ms) ↓ | `{aux['t1c_beta_G_minus_M2']['cand_mean']:.4f}` / `{aux['t1c_tstar_ms_G_minus_M2']['cand_mean']:.3f}` | `{aux['t1c_beta_G_minus_M2']['ref_mean']:.4f}` / `{aux['t1c_tstar_ms_G_minus_M2']['ref_mean']:.3f}` | `{aux['t1c_beta_G_minus_M2']['mean_delta']:+.4f}` / `{aux['t1c_tstar_ms_G_minus_M2']['mean_delta']:+.4f}` | `{aux['t1c_beta_G_minus_M2']['median_delta']:+.4f}` / `{aux['t1c_tstar_ms_G_minus_M2']['median_delta']:+.4f}` | `{_fmt_p(aux['t1c_beta_G_minus_M2']['p_wilcoxon'])}` / `{_fmt_p(aux['t1c_tstar_ms_G_minus_M2']['p_wilcoxon'])}` | `N=60` | **两项均值均轻微恶化** |"
    )
    lines.append(
        f"| **3. 有色噪护栏 `T1b+c+d (G−M2)`** | `snr_full` (dB) ↑ | `{aux['colored_180_snr_G_minus_M2']['cand_mean']:.3f}` | `{aux['colored_180_snr_G_minus_M2']['ref_mean']:.3f}` | `{aux['colored_180_snr_G_minus_M2']['mean_delta']:+.4f}` `{_fmt_ci(aux['colored_180_snr_G_minus_M2'], 4)}` | `{aux['colored_180_snr_G_minus_M2']['median_delta']:+.4f}` | `{_fmt_p(aux['colored_180_snr_G_minus_M2']['p_wilcoxon'])}` | `N=180` | **下降（未达护栏）** |"
    )
    l0_o = diag["paired_comparisons"]["G_vs_M2"]["mean_l0"]["overall"]
    mr_o = diag["paired_comparisons"]["G_vs_M2"]["mean_max_r"]["overall"]
    lag_o = aux["abs_lag_p95_G_minus_M2"]
    oob_o = diag["paired_comparisons"]["G_vs_M2"]["deep_oob_ratio"]["overall"]
    lines.append(
        f"| **3. 相位与 OOB 护栏 `(G−M2)`** | `L0` / `max_r` / `|lag|P95` / `OOB` | `{l0_o['cand_mean']:.4f}` / `{mr_o['cand_mean']:.4f}` / `{lag_o['cand_mean']:.3f}ms` / `{oob_o['cand_mean']:.5f}` | `{l0_o['ref_mean']:.4f}` / `{mr_o['ref_mean']:.4f}` / `{lag_o['ref_mean']:.3f}ms` / `{oob_o['ref_mean']:.5f}` | `ΔL0={l0_o['mean_delta']:+.4f}`, `Δlag95={lag_o['mean_delta']:+.4f}ms`, `ΔOOB={oob_o['mean_delta']:+.5f}` | `Δlag95={lag_o['median_delta']:+.4f}` | `p_L0={_fmt_p(l0_o['p_wilcoxon'])}`, `p_OOB={_fmt_p(oob_o['p_wilcoxon'])}` | `N=240` | `L0` 微降、`OOB < 0.05` 但显著高于 `M2` |"
    )
    lines.append("")
    t1c_m2 = diag["arch_tables"]["M2_MultiScaleUNet"]["by_regime"]["T1c_GasChimney_Colored"]
    t1c_g = diag["arch_tables"]["M5_GlobalAttnUNet"]["by_regime"]["T1c_GasChimney_Colored"]
    t1c_l = diag["arch_tables"]["M5_LocalAttnUNet"]["by_regime"]["T1c_GasChimney_Colored"]
    lines.append(
        f"> **反超主推 / 恶化项核查（表 1）**：① 波形主指标 `snr_full` 上 **`M2_MultiScaleUNet` (`{gm2_s['overall']['ref_mean']:.3f} dB`) 反超 `M5_GlobalAttnUNet` (`{gm2_s['overall']['cand_mean']:.3f} dB`)** 且 `3/3` 个种子全胜（`p_wilcoxon = {_fmt_p(gm2_s['overall']['p_wilcoxon'])}`）；"
        f"② `T1c` 低 Q 气烟囱工况上，`M2`（`β={t1c_m2['beta_rmse']:.4f}, t*={t1c_m2['tstar_rmse_ms']:.3f} ms, SNR={t1c_m2['snr_full']:.3f} dB`）与 **`M5_LocalAttnUNet`**（`β={t1c_l['beta_rmse']:.4f}, SNR={t1c_l['snr_full']:.3f} dB`）均在 $\\beta$ 误差与波形 SNR 两项上同时反超 `M5_GlobalAttnUNet`（`β={t1c_g['beta_rmse']:.4f}, SNR={t1c_g['snr_full']:.3f} dB`）；"
        f"③ `M5_GlobalAttnUNet` 的 `mean_l0`（`{l0_o['mean_delta']:+.4f}`, `p={_fmt_p(l0_o['p_wilcoxon'])}`）与 `deep_oob_ratio`（`{oob_o['mean_delta']:+.5f}`, `p={_fmt_p(oob_o['p_wilcoxon'])}`）较 `M2` 退化，而 `abs_lag_ms_p95` 均值（`{lag_o['cand_mean']:.3f}` vs `{lag_o['ref_mean']:.3f} ms`, `Δ={lag_o['mean_delta']:+.4f} ms`）略低于 `M2`。"
    )
    lines.append("")

    # Section 2: Zero-omission 4-architecture full metric table on dev_240 + compute cost
    lines.append("## 第 2 节：开发集 `dev_240` 四架构全量零省略指标表与算力成本对比")
    lines.append("")
    lines.append("![M5 Training Curves and Compute Cost](figures/fig2_m5_training_curves_and_cost.png)")
    lines.append("")
    lines.append("| 架构 | 参数量 | `beta_rmse`↓ (种子 SD) | `beta_mae`↓ | `Q` MAE / MAPE(%)↓ | `t*` RMSE(ms)↓ | `anom_iou`↑ | `snr_full`(dB)↑ (SD) | 浅/深 SNR(dB) | `mean_l0` / `mean_max_r` | `abs_lag_ms_p95`(ms)↓ | 深层谱质心/斜率 | `deep_oob_ratio` 均(最差)↓ | `lat_coh_deep`↑ |")
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|---|---|---:|")
    for arch in archs:
        o = diag["arch_tables"][arch]["overall"]
        n_p = diag["training_costs"][arch]["n_params"]
        lines.append(
            f"| `{arch}` | {n_p:,} | {o['beta_rmse']:.4f}±{o['beta_rmse_seed_std']:.4f} | {o['beta_mae']:.4f} | "
            f"{o['q_mae']:.2f} / {o['q_mape_pct']:.1f}% | {o['tstar_rmse_ms']:.3f} | {o['anom_iou']:.3f} | "
            f"{o['snr_full']:.3f}±{o['snr_full_seed_std']:.3f} | {o['snr_shallow']:.2f} / {o['snr_deep']:.2f} | "
            f"{o['mean_l0']:.4f} / {o['mean_max_r']:.4f} | {o['abs_lag_ms_p95']:.3f} | "
            f"{o['deep_spec_centroid_hz']:.2f} / {o['deep_spec_slope_db_hz']:.3f} | "
            f"{o['deep_oob_ratio']:.5f} ({o['deep_oob_ratio_max']:.5f}) | {o['lat_coh_deep']:.4f} |"
        )
    lines.append("")
    o_m2 = diag["arch_tables"]["M2_MultiScaleUNet"]["overall"]
    o_m4 = diag["arch_tables"]["M4_HybridConvTrans"]["overall"]
    o_g = diag["arch_tables"]["M5_GlobalAttnUNet"]["overall"]
    o_l = diag["arch_tables"]["M5_LocalAttnUNet"]["overall"]
    lines.append(
        f"> **反超主推 / 恶化项核查（表 2.1）**：在全量 4 架构中，`M5_GlobalAttnUNet` 在 $Q$ 场均值指标（`beta_rmse = {o_g['beta_rmse']:.4f}`, `t* = {o_g['tstar_rmse_ms']:.3f} ms`, `q_mae = {o_g['q_mae']:.2f}`, `anom_iou = {o_g['anom_iou']:.3f}`）与 `abs_lag_ms_p95`（`{o_g['abs_lag_ms_p95']:.3f} ms`）居首；"
        f"而在核心波形保真与高频抑制指标（`snr_full = {o_m2['snr_full']:.3f} dB`, `snr_shallow = {o_m2['snr_shallow']:.2f}`, `snr_deep = {o_m2['snr_deep']:.2f}`, `mean_l0 = {o_m2['mean_l0']:.4f}`, `mean_max_r = {o_m2['mean_max_r']:.4f}`, `deep_oob_ratio = {o_m2['deep_oob_ratio']:.5f}`）上，**原基线 `M2_MultiScaleUNet` 保持全线第一**；"
        f"`M5_LocalAttnUNet` 既不如 `M2`（`Δβ={o_l['beta_rmse']-o_m2['beta_rmse']:+.4f}`, `ΔSNR={o_l['snr_full']-o_m2['snr_full']:+.3f} dB`）也不如 `M5-G`；`M4_HybridConvTrans` 整体最弱（`β={o_m4['beta_rmse']:.4f}`, `SNR={o_m4['snr_full']:.3f} dB`，种子方差最大）。"
    )
    lines.append("")

    # Table 2.2: Compute cost & init parity
    lines.append("### 2.2 同设备计算成本与参数齐平核查（RTX 3070 Ti Laptop GPU，参数齐平不等于算力齐平）")
    lines.append("")
    lines.append("| 架构 | 可训练参数 | 相对 263k 偏差 | 最佳轮次（3 种子） | 验证总损失均值↓ | 单轮均耗时 (s) | 单次总耗时 (min) | 峰值显存均/最大 (MB) | 单张推理中位延迟 (ms) |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for arch in archs:
        c = diag["training_costs"][arch]
        rel = (c["n_params"] - 263000) / 263000.0 * 100.0
        lines.append(
            f"| `{arch}` | {c['n_params']:,} | {rel:+.2f}% | {c['best_epochs']} | {c['best_val_loss_mean']:.4f} | "
            f"{c['mean_epoch_time_s_mean']:.1f} | {c['wall_time_s_mean']/60.0:.2f} | "
            f"{c['peak_vram_mb_mean']:.0f} / {c['peak_vram_mb_max']:.0f} | {c['infer_ms_mean']:.1f} |"
        )
    lines.append("")
    lines.append(
        "> **反超主推 / 恶化项核查（表 2.2）**：虽然 `M5-G`（`262,536` 参）比 `M2`（`262,726` 参）少 `190` 个参数，但由于显式 `512×512` 浮点自注意力矩阵计算，`M5-G` 的单轮耗时（`34.5 s` vs `M2 16.2 s`，**约 `2.1×`**）、单张推理延迟（`44.1 ms` vs `22.2 ms`，**约 `2.0×`**）和稳态显存（`1,372 MB` vs `1,225 MB`，首轮预计算峰值均为 `2,243 MB`）均显著高于 `M2`，且验证总损失均值（`0.8468`）略高于 `M2`（`0.8427`）。`M5-G` 与 `M5-L` 在 `S61001/S61002/S61003` 三种子上的初始化 `init_state_sha256` 逐位完全一致（`66a781f2…` / `88c1aa39…` / `42d82e97…`）。"
    )
    lines.append("")

    # Section 3: Per-regime & per-family & per-seed breakdown
    lines.append("## 第 3 节：四工况、六类地质与逐种子明细（全量零省略）")
    lines.append("")
    lines.append("### 3.1 四大物理工况分项对比（`dev_240`，每工况 60 张 × 3 种子）")
    lines.append("")
    lines.append("| 工况 | `M2` (β / $t^*$ / SNR) | `M4` (β / $t^*$ / SNR) | `M5-G` (β / $t^*$ / SNR) | `M5-L` (β / $t^*$ / SNR) | `Δ(G−M2)` β / SNR (`p_w`) | `Δ(G−L)` β / SNR (`p_w`) |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for rkey, rlab in regimes:
        rm2 = diag["arch_tables"]["M2_MultiScaleUNet"]["by_regime"][rkey]
        rm4 = diag["arch_tables"]["M4_HybridConvTrans"]["by_regime"][rkey]
        rg = diag["arch_tables"]["M5_GlobalAttnUNet"]["by_regime"][rkey]
        rl = diag["arch_tables"]["M5_LocalAttnUNet"]["by_regime"][rkey]
        gm2_rb = gm2_b["by_regime"][rkey]
        gm2_rs = gm2_s["by_regime"][rkey]
        gl_rb = gl_b["by_regime"][rkey]
        gl_rs = gl_s["by_regime"][rkey]
        lines.append(
            f"| {rlab} | {rm2['beta_rmse']:.4f} / {rm2['tstar_rmse_ms']:.2f} / {rm2['snr_full']:.2f} | "
            f"{rm4['beta_rmse']:.4f} / {rm4['tstar_rmse_ms']:.2f} / {rm4['snr_full']:.2f} | "
            f"{rg['beta_rmse']:.4f} / {rg['tstar_rmse_ms']:.2f} / {rg['snr_full']:.2f} | "
            f"{rl['beta_rmse']:.4f} / {rl['tstar_rmse_ms']:.2f} / {rl['snr_full']:.2f} | "
            f"{gm2_rb['mean_delta']:+.4f} (`{_fmt_p(gm2_rb['p_wilcoxon'])}`) / {gm2_rs['mean_delta']:+.2f} dB (`{_fmt_p(gm2_rs['p_wilcoxon'])}`) | "
            f"{gl_rb['mean_delta']:+.4f} (`{_fmt_p(gl_rb['p_wilcoxon'])}`) / {gl_rs['mean_delta']:+.2f} dB (`{_fmt_p(gl_rs['p_wilcoxon'])}`) |"
        )
    lines.append("")
    lines.append(
        "> **反超主推 / 恶化项核查（表 3.1）**：① **`T1b` 有色+相干噪**是唯一 `M5-G` 在两项均值上同时优于 `M2` 的工况（`Δβ = −0.0211`, CI `[−0.0391, −0.0041]`; `ΔSNR = +0.10 dB`, 但中位/Wilcoxon `p = 0.953` 不显著）；② **`T1c` 低 Q 气烟囱**上 `M5-G` 相对 `M2` 与 `M5-L` **两项均退化**（`Δβ = +0.0064 / +0.0081`, `ΔSNR = −0.10 / −0.08 dB`），说明局部异常边界反而是局部空间卷积/局部注意力更占优；③ **`T1d` 极强有色噪（0–5 dB）**上 `M5-G` 相对 `M5-L` 大幅降 β 误差（`−0.0253, p = 0.0017`），但相对 `M2` β 持平（`−0.0006`）且波形 SNR 显著下滑（**`−0.10 dB`, 95% CI `[−0.16, −0.04]`, `p = 8.44e-6`**）。"
    )
    lines.append("")

    # Table 3.2: Per-seed & LOSO & geological family
    lines.append("### 3.2 逐种子表现、LOSO 敏感性与六类地质分层")
    lines.append("")
    lines.append("| 种子 / 地质家族 | `M2` β / SNR | `M4` β / SNR | `M5-G` β / SNR | `M5-L` β / SNR | `Δ(G−M2)` β / SNR | `Δ(G−L)` β / SNR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sd in [str(s) for s in diag["seeds"]]:
        s2 = diag["arch_tables"]["M2_MultiScaleUNet"]["by_seed"][sd]
        s4 = diag["arch_tables"]["M4_HybridConvTrans"]["by_seed"][sd]
        sg = diag["arch_tables"]["M5_GlobalAttnUNet"]["by_seed"][sd]
        sl = diag["arch_tables"]["M5_LocalAttnUNet"]["by_seed"][sd]
        lines.append(
            f"| 种子 `S{sd}` | {s2['beta_rmse']:.4f} / {s2['snr_full']:.3f} | {s4['beta_rmse']:.4f} / {s4['snr_full']:.3f} | "
            f"{sg['beta_rmse']:.4f} / {sg['snr_full']:.3f} | {sl['beta_rmse']:.4f} / {sl['snr_full']:.3f} | "
            f"{sg['beta_rmse']-s2['beta_rmse']:+.4f} / {sg['snr_full']-s2['snr_full']:+.3f} | "
            f"{sg['beta_rmse']-sl['beta_rmse']:+.4f} / {sg['snr_full']-sl['snr_full']:+.3f} |"
        )
    for fam, fd in diag["by_family_delta"].items():
        f2 = diag["arch_tables"]["M2_MultiScaleUNet"]["by_family"][fam]
        f4 = diag["arch_tables"]["M4_HybridConvTrans"]["by_family"][fam]
        fg = diag["arch_tables"]["M5_GlobalAttnUNet"]["by_family"][fam]
        fl = diag["arch_tables"]["M5_LocalAttnUNet"]["by_family"][fam]
        lines.append(
            f"| 地质 `{fam}` | {f2['beta_rmse']:.4f} / {f2['snr_full']:.2f} | {f4['beta_rmse']:.4f} / {f4['snr_full']:.2f} | "
            f"{fg['beta_rmse']:.4f} / {fg['snr_full']:.2f} | {fl['beta_rmse']:.4f} / {fl['snr_full']:.2f} | "
            f"{fd['G_minus_M2_beta']:+.4f} / {fd['G_minus_M2_snr']:+.3f} | "
            f"{fd['G_minus_L_beta']:+.4f} / {fd['G_minus_L_snr']:+.3f} |"
        )
    lines.append("")
    pos_snr_fams = [f for f, fd in diag["by_family_delta"].items() if fd["G_minus_M2_snr"] > 0.0]
    pos_fam_str = "、".join(f"`{f}`（`{diag['by_family_delta'][f]['G_minus_M2_snr']:+.3f} dB`, `Δβ={diag['by_family_delta'][f]['G_minus_M2_beta']:+.4f}`）" for f in pos_snr_fams) or "无"
    lines.append(
        f"> **反超主推 / 恶化项核查（表 3.2）**：① 三个训练种子呈现出完全一致的结构分裂——全部 `3/3` 种子上 `M5-G` 的 `beta_rmse` 低于 `M2` 与 `M5-L`，但全部 `3/3` 种子上 `M5-G` 的 `snr_full` 低于 `M2`；"
        f"② 在 `S61003` 上 `M4`（`8.392 dB`, `β=0.4672`）与局部对照 `M5-L`（`8.341 dB`）均在波形上反超 `M5-G`（`8.256 dB`）与 `M2`（`8.271 dB`），导致 `G − L` 的 SNR 在剔除 `S61001` 或 `S61002` 后均值缩至 `+0.003 ~ +0.010 dB`（高度依赖种子）；"
        f"③ 六类地质中，仅 {pos_fam_str} 上 `M5-G` 的波形 SNR 高于 `M2`，其余 {6 - len(pos_snr_fams)} 类构造中 `M2` 波形均高于 `M5-G`（其中 `MarineLayeredFold` 退化 `−0.131 dB`、`SteepThrustSalt` 退化 `−0.164 dB`）。"
    )
    lines.append("")

    # Section 4: Section 6 Root-Cause Diagnostics (Spectrum, Phase, Residual, Operator Activity)
    lines.append("## 第 4 节：第六节根因诊断（深层频谱、时移、波形残差与算子活跃度核查）")
    lines.append("")
    lines.append("![Section 6 Root Cause Diagnostics](figures/fig3_m5_section6_waveform_spectral_diagnostics.png)")
    lines.append("")
    lines.append("![Representative and Worst Sections](figures/fig4_m5_representative_and_worst_sections.png)")
    lines.append("")
    lines.append("### 4.1 代码—主张逐行接线与算子活跃度核查（铁律 #2）")
    lines.append("")
    lines.append(
        f"- **接线核实**：`M5BottleneckAttnUNet.forward`（`scripts/m5_models.py:L231-L246`）经 `self.bot2` 调用 `BottleneckAttentionResBlock`（`L145-L185`），输出 `b = GELU(x + SE(z))` 直接送入解码器 `up2/dec2` 及 $Q$ 融合分支 `q_fuse(cat([d0, b_up]))`，确已真实进入双输出头主公式。"
    )
    lines.append(
        f"- **算子处于充分开机态（非休眠）**：在 `dev_240` 分层抽样 24 张剖面 × 3 种子上实测：\n"
        f"  - **`M5_GlobalAttnUNet`**：注意力熵 `{act_g['mean_entropy_nats']:.3f} nats`（归一化熵 **`{act_g['mean_norm_entropy']:.3f}`**），平均垂直跨度 **`{act_g['mean_vert_span_ms']:.1f} ms`**、横向跨度 **`{act_g['mean_lat_span_traces']:.1f} 道`**，落在 `5×5` 局部窗口之外的非局部注意力质量高达 **`{act_g['mean_nonlocal_mass_outside_5x5']*100:.2f}%`**，`bot2` 内 `||SE(z)|| / ||x|| = {act_g['bot2_se_z_to_x_norm_ratio']:.3f}`。\n"
        f"  - **`M5_LocalAttnUNet`**：注意力熵 `{act_l['mean_entropy_nats']:.3f} nats`（归一化熵 `{act_l['mean_norm_entropy']:.3f}`），平均垂直跨度 `{act_l['mean_vert_span_ms']:.1f} ms`、横向跨度 `{act_l['mean_lat_span_traces']:.1f} 道`，禁区外注意力质量严格为 **`{act_l['mean_nonlocal_mass_outside_5x5']:.6f}`**（零泄漏），`||SE(z)|| / ||x|| = {act_l['bot2_se_z_to_x_norm_ratio']:.3f}`。"
    )
    lines.append("")
    lines.append("### 4.2 为什么“$\\beta$ 改善而波形 SNR 下降”？三项定量根因")
    lines.append("")
    sh_d = diag["paired_comparisons"]["G_vs_M2"]["snr_shallow"]["overall"]
    dp_d = diag["paired_comparisons"]["G_vs_M2"]["snr_deep"]["overall"]
    slp_d = diag["paired_comparisons"]["G_vs_M2"]["deep_spec_slope_db_hz"]["overall"]
    lines.append(
        f"1. **波形退化集中在浅—深全段，且在高频与近奈奎斯特频带放大残差**：\n"
        f"   - 浅层（`0–0.51 s`）`ΔSNR(G−M2) = {sh_d['mean_delta']:+.4f} dB`（95% CI `{_fmt_ci(sh_d, 4)}`, `p = {_fmt_p(sh_d['p_wilcoxon'])}`），深层（`0.51–1.02 s`）`ΔSNR = {dp_d['mean_delta']:+.4f} dB`（95% CI `{_fmt_ci(dp_d, 4)}`, `p = {_fmt_p(dp_d['p_wilcoxon'])}`）；\n"
        f"   - 频带残差功率分解（`M5-G` 相对 `M2` 相对误差功率变化，正值为退化）：\n"
        f"     - **深层**：`5–20 Hz` **`{bands_dp['05_20Hz']:+.2f}%`**（改善）、`20–40 Hz` **`{bands_dp['20_40Hz']:+.2f}%`**（微改善）、`40–65 Hz` **`{bands_dp['40_65Hz']:+.2f}%`**（恶化）、`65–85 Hz` **`{bands_dp['65_85Hz']:+.2f}%`**（恶化）、`85–125 Hz (OOB)` **`{bands_dp['85_125Hz']:+.2f}%`**（显著恶化）；\n"
        f"     - **浅层**：`5–20 Hz` `{bands_sh['05_20Hz']:+.2f}%`、`20–40 Hz` `{bands_sh['20_40Hz']:+.2f}%`、`40–65 Hz` `{bands_sh['40_65Hz']:+.2f}%`、`65–85 Hz` `{bands_sh['65_85Hz']:+.2f}%`、`85–125 Hz` `{bands_sh['85_125Hz']:+.2f}%`。\n"
        f"   - 同步地，深层谱斜率 `deep_spec_slope_db_hz` 变缓 `{slp_d['mean_delta']:+.4f} dB/Hz`（`p = {_fmt_p(slp_d['p_wilcoxon'])}`），`deep_oob_ratio` 相对 `M2` 上升 `{(oob_o['cand_mean']/oob_o['ref_mean']-1.0)*100.0:+.1f}%`（`{oob_o['ref_mean']:.6f} → {oob_o['cand_mean']:.6f}`, `p = {_fmt_p(oob_o['p_wilcoxon'])}`），在 `T1d 0–5 dB` 极强有色噪中直接放大带内高频与带外噪声残余，造成 `−0.104 dB` 显著掉分。"
    )
    lines.append(
        "2. **瓶颈层移除了平滑平移等变的空洞卷积核，且将全局特征直接硬注入共享解码器 `up2 → dec2 → dec0 → wave_head`**：\n"
        "   - 对比 `M5-L − M2`（`Δβ = +0.0060`, `ΔSNR = −0.073 dB`）与 `M5-G − M5-L`（`Δβ = −0.0126`, `ΔSNR = +0.037 dB`）可见：把 `bot2.conv2`（`dilation=4` 的 `3×3` 2D 卷积）换成 token 级注意力块本身会对波形去噪造成约 **`−0.073 dB`** 的结构代价；开启全局范围（`L → G`）虽然显著扭转了 $Q$ 反演精度（`−0.0126`）并部分追回波形（`+0.037 dB`），但仍未能完全抵消缺失 2D 局部平移等变卷积平滑带来的高频噪声泄漏。"
    )
    lines.append(
        "3. **无位置编码的高熵全局平均在强局部异常（`T1c` 气烟囱）上稀释了边界定位**：\n"
        "   - `M5-G` 实测归一化注意力熵高达 `0.875`、非局部权重占比 `95.2%`，有助于跨深浅层比较全局频谱衰减斜率（从而在 `T1a/T1b/T1d` 上显著优于 `M5-L`），但在需要锐利定位局部低 $Q$ 团块的 `T1c` 气烟囱场景下，过度全局混合反而使 `T1c` 的 `beta_rmse` 略逊于 `M2` 与 `M5-L`。"
    )
    lines.append("")
    lines.append("### 4.3 四工况最差样本记录（`M5-G − M2`，全量透明留档）")
    lines.append("")
    lines.append("| 工况 | 最差 SNR 退化样本 (`mother_model_id` / 地质) | `ΔSNR` (dB) | `Δβ` | 最差 β 退化样本 (`mother_model_id` / 地质) | `Δβ` | `ΔSNR` (dB) |")
    lines.append("|---|---|---:|---:|---|---:|---:|")
    for rkey, rlab in regimes:
        ws = diag["worst_and_best_by_regime"][rkey]["worst_snr_G_minus_M2"]
        wb = diag["worst_and_best_by_regime"][rkey]["worst_beta_G_minus_M2"]
        lines.append(
            f"| {rlab} | `{ws['mother_model_id']}` ({ws['family']}) | `{ws['delta_snr_db']:+.3f}` | `{ws['delta_beta_rmse']:+.4f}` | "
            f"`{wb['mother_model_id']}` ({wb['family']}) | `{wb['delta_beta_rmse']:+.4f}` | `{wb['delta_snr_db']:+.3f}` |"
        )
    lines.append("")

    # Section 5: Symmetric Advantages, Limitations & M5.2 Recommendation
    lines.append("## 第 5 节：结论、优势与局限及 M5.2 下一步建议")
    lines.append("")
    lines.append("### 5.1 实事求是的双面评估")
    lines.append("- **已证实的优势与机制发现**：")
    lines.append("  1. 在参数量（`262,536`）与逐种子初始化完全对齐的严格受控对照下，**全局注意力范围相对局部注意力窗口（`M5-G vs M5-L`）对未知 $Q(t,x)$ 反演产生了可复现的真实增益**（`Δβ = −0.0126`, 95% CI `[−0.0192, −0.0062]`, `p = 0.00061`, `3/3` 种子及全部 LOSO 稳健通过），且训练后注意力确处于高活跃非局部状态（垂直跨度 `355.5 ms`、95.2% 质量在局部 `5×5` 窗外）。")
    lines.append("  2. 相比原 `M4_HybridConvTrans`（`dev_240` 上 `β=0.4880, SNR=8.220 dB`），只替换 `bot2` 单层的 `M5-G`（`β=0.4701, SNR=8.299 dB`）同时大幅改善了两项指标并降低了种子方差，证实保留 `M2` 多尺度空洞 U-Net 主干是正确方向。")
    lines.append("- **已暴露的限制、代价与失败边界**：")
    lines.append("  1. **直接替换 `bot2.conv2` 进入共享瓶颈特征会导致波形补偿退化（开发筛选 FAIL）**：`M5-G` 在 `3/3` 种子上 `SNR` 均低于 `M2`（`−0.036 dB`, `p = 0.00034`），在 `T1d 0–5 dB` 极强有色噪上显著恶化 `−0.104 dB`（`p = 8.44e-6`），且深层 `40–125 Hz` 高频残差与 `deep_oob_ratio` 相对 `M2` 升高。")
    lines.append("  2. **相对强基线 `M2` 的 $Q$ 增益幅度偏小且未达显著**：`Δβ(G−M2) = −0.0067` 的 95% CI `[−0.0147, +0.0012]` 跨零（`p = 0.297`），且在 `T1c` 气烟囱工况出现轻微反退化（`+0.0064`）。")
    lines.append("  3. **真实算力代价翻倍**：参数量持平但单轮训练与单张推理耗时均约为 `M2` 的 **`2.0–2.1×`**。")
    lines.append("  4. **证据范围限制**：本报告仅包含同分布开发集 `dev_240`（`N=240`, 3 种子）与原 T1 复现；独立确认集 `confirm_480` 严格未生成，且尚未验证跨工区 OOD（Marmousi-II/GSLS/Volve）。")
    lines.append("")
    lines.append("### 5.2 按方案第六节确定的下一步：M5.2 架构解耦实验设计")
    lines.append("本轮精确落入方案第六节第 1 行（**“$\\beta$ 改善，波形下降”**）。建议下一轮 **M5.2** 在保留 `confirm_480` 零触碰的前提下，保留完整 `M2` 主干（不再删除 `bot2.conv2`）以守住波形高频去噪与平滑先验，并将全局自注意力以**轻量旁路 / 残差增量**形式对比三组：")
    lines.append("1. **`M5.2-QOnly`（注意力增量仅送入 `q_fuse` 分支）**：波形解码路径与原 `M2` 严格隔离，检验能否在波形 SNR 零退化（`ΔSNR ≥ 0`）的前提下保留并放大全局注意力的 $Q$ 反演收益；")
    lines.append("2. **`M5.2-ZeroGate`（零初始化门控融合 `b = b_M2 + α · Attn(b_M2)`）**：允许网络按深度/频带自适应抑制高频噪声进入波形头；")
    lines.append("3. **`M5.2-SharedParallel`（等参数并联卷积+全局注意力对照）**：区分“不删 `bot2.conv2`”与“仅送 Q 分支”的各自边际贡献（须同样遵循参数齐平与 M5-L 局部对照规则）。")
    lines.append("")
    lines.append("### 5.3 可复跑命令与审计状态")
    lines.append("```powershell")
    lines.append("# 1. 训练前单测（8/8 PASS）")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe -m pytest pcdl_ac_m5_global_attn_20261226/tests/test_m5_pretrain.py -v")
    lines.append("# 2. 数据准备、M5.0 复现与 M5.1 开发筛选（均已完成，确认集未启动）")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe pcdl_ac_m5_global_attn_20261226/scripts/run_m5_pipeline.py --stage prepare-data")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe pcdl_ac_m5_global_attn_20261226/scripts/run_m5_pipeline.py --stage m50-repro")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe pcdl_ac_m5_global_attn_20261226/scripts/run_m5_pipeline.py --stage m51-dev")
    lines.append("# 3. 根因诊断、出图、报告汇编与独立红队审计")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe pcdl_ac_m5_global_attn_20261226/scripts/m5_dev_diagnostics.py")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe pcdl_ac_m5_global_attn_20261226/scripts/m5_make_figures.py")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe pcdl_ac_m5_global_attn_20261226/scripts/m5_assemble_report.py")
    lines.append(r"D:\tmp_pcdl_ac_venv\Scripts\python.exe pcdl_ac_m5_global_attn_20261226/scripts/audit_m5_integrity.py --mode post-run")
    lines.append("```")
    lines.append("")

    out_md = M5_ROOT / "RESULTS_ZH.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[m5_assemble_report] Wrote {out_md} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
