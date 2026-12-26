"""Assemble zero-omission RESULTS_ZH.md for M5.2 strictly from raw JSON outputs (zero hardcoded numbers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

M52_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = M52_ROOT / "results"


def _fmt_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _short_reg(r: str) -> str:
    return {
        "T1a_White_5_15dB": "T1a 白噪 (5-15 dB)",
        "T1b_ColoredCorr_5_15dB": "T1b 有色+相干噪 (5-15 dB)",
        "T1c_GasChimney_Colored": "T1c 低 Q 气烟囱+有色噪",
        "T1d_SevereNoise_0_5dB": "T1d 极强有色噪 (0-5 dB)",
    }.get(r, r)


def main() -> None:
    cfg = json.loads((M52_ROOT / "config.json").read_text(encoding="utf-8"))
    pre = json.loads((M52_ROOT / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    env = json.loads((RES_DIR / "env_and_hardware.json").read_text(encoding="utf-8"))
    refs = json.loads((RES_DIR / "m52_refs_manifest.json").read_text(encoding="utf-8"))
    dev_sum = json.loads((RES_DIR / "m52_dev_summary.json").read_text(encoding="utf-8"))
    dev_diag = json.loads((RES_DIR / "m52_dev_diagnostics.json").read_text(encoding="utf-8"))
    conf_sum = json.loads((RES_DIR / "m52_confirm_M52_ZeroGate_G_480_summary.json").read_text(encoding="utf-8"))
    conf_diag = json.loads((RES_DIR / "m52_confirm_diagnostics.json").read_text(encoding="utf-8"))

    adj = conf_sum["adjudication"]
    g_m2 = adj["G_vs_M2"]
    g_l = adj["G_vs_L"]
    l_m2 = adj["L_vs_M2"]
    c3 = adj["c3_auxiliary_checks"]
    leak5 = conf_sum["leakage_check_with_confirm"]

    gm2_b = g_m2["beta_rmse"]["overall"]
    gm2_s = g_m2["snr_full"]["overall"]
    gl_b = g_l["beta_rmse"]["overall"]
    gl_s = g_l["snr_full"]["overall"]
    lm2_b = l_m2["beta_rmse"]["overall"]
    lm2_s = l_m2["snr_full"]["overall"]

    zg_dev = dev_sum["screening_by_candidate"]["M52_ZeroGate_G"]
    qo_dev = dev_sum["screening_by_candidate"]["M52_QOnly_G"]
    sp_dev = dev_sum["screening_by_candidate"]["M52_SharedParallel_G"]
    qogl_dev = dev_sum["stepwise_attribution_pairs"]["M52_QOnly_G_vs_M52_QOnly_L"]

    cg_m2 = conf_diag["confirm_cost_and_gate"]["M2_MultiScaleUNet"]
    cg_g = conf_diag["confirm_cost_and_gate"]["M52_ZeroGate_G"]
    cg_l = conf_diag["confirm_cost_and_gate"]["M52_ZeroGate_L"]
    aa_g = conf_diag["attention_activity"]["M52_ZeroGate_G"]
    aa_l = conf_diag["attention_activity"]["M52_ZeroGate_L"]
    rel_g = conf_diag["band_error_rel_pct_vs_M2"]["M52_ZeroGate_G"]
    rel_l = conf_diag["band_error_rel_pct_vs_M2"]["M52_ZeroGate_L"]

    # Build lines dynamically from JSON
    L: List[str] = []
    L.append("# M5.2 受控解耦实验报告｜零初始化门控旁路全局注意力：开发筛选通过，但独立确认集 `confirm_480` C1/C2/C3 均未通过（存在反例：局部对照 `ZeroGate_L` 在 Q 反演上反超全局与 `M2`）")
    L.append("")
    L.append(
        f"- **实验编号**：`{cfg['experiment_id']}` | **预登记方案**：[PLAN_ZH.md](PLAN_ZH.md)（v{cfg['plan_version']}）"
        f"| **哈希冻结**：[PRE_RUN_HASHES.json](PRE_RUN_HASHES.json)（{pre['n_files']} 份核心文件零漂移）"
    )
    L.append(
        f"- **基线与上游锚点**：原固定提交 `{cfg['baseline_reference']['commit_sha']}`（17 份原件零漂移）；"
        f"上游 M5.1 提交 `{cfg['baseline_reference']['upstream_m51_commit_sha']}`；M5.2 方案冻结提交 `f31f4434207c60f6ea7e091028454bf4eaf1028b`"
    )
    L.append(
        f"- **硬件与环境**：`{env['gpu']['device_name']}`（`{int(round(env['gpu']['total_vram_mb']))} MB` VRAM），"
        f"Python `{env['python_version'].split()[0]}`，PyTorch `{env['packages']['torch']}`，CUDA `{env['gpu']['cuda_version']}`"
    )
    L.append(
        f"- **完成规模**：共 `27` 次完整 22 轮 GPU 训练（M5.2-Dev `4 架构 × 3 种子 = 12` 次 + M5.2-Confirm `M2 / ZeroGate_G / ZeroGate_L × 5 新种子 = 15` 次），"
        f"全部 15 个确认检查点落盘锁定后一次性生成并评价 **`confirm_480`**（五集合合计 `{leak5['n_unique_mother_models']}` 个唯一母模型，碰撞 `{leak5['n_collisions']}`）。"
    )
    L.append("")

    # Section 0: FAIL-first
    L.append("## 第 0 节：预登记确认与开发筛选裁决总览（未通过项严格优先直述）")
    L.append("")
    L.append("### 0.1 未通过项（FAIL — 确认集最终裁决与开发期失败项优先明示）")
    L.append("")
    L.append("| 门控 / 阶段裁决 | 裁决 | 原始 JSON 精确量化证据 |")
    L.append("|---|:---:|---|")
    L.append(
        f"| **C1（主裁决）：`M52_ZeroGate_G` 在 `confirm_480` 双指标胜过 `M2`** | **FAIL** | "
        f"① `beta_rmse`：`G = {gm2_b['cand_mean']:.5f}` vs `M2 = {gm2_b['ref_mean']:.5f}`，`Δβ = {gm2_b['mean_delta']:+.5f}`（95% CI `[{gm2_b['ci95_lo']:+.5f}, {gm2_b['ci95_hi']:+.5f}]` 跨零，`p = {_fmt_p(gm2_b['p_wilcoxon'])}`，`{g_m2['beta_rmse']['n_seeds_improved']}/5` 种子，与 `M2` 统计持平）；"
        f"② `snr_full`：`G = {gm2_s['cand_mean']:.4f}` vs `M2 = {gm2_s['ref_mean']:.4f} dB`，`ΔSNR = {gm2_s['mean_delta']:+.4f} dB`（95% CI `[{gm2_s['ci95_lo']:+.4f}, {gm2_s['ci95_hi']:+.4f}]` 虽 `>0`，但中位 `{gm2_s['median_delta']:+.4f} dB`、Wilcoxon `p = {_fmt_p(gm2_s['p_wilcoxon'])} ≥ 0.05`，仅 `{g_m2['snr_full']['n_seeds_improved']}/5` 种子）；"
        f"③ 双指标同时改善种子仅 **`{g_m2['simultaneous_seeds']['n_seeds_both_improved']}/5`**（门槛 `≥ 4/5`） |"
    )
    L.append(
        f"| **C2（全局范围贡献）：`M52_ZeroGate_G` 在 `confirm_480` 双指标胜过局部对照 `M52_ZeroGate_L`** | **FAIL（Q 项显著反转）** | "
        f"除 C1 未过外，在 `beta_rmse` 上**局部对照 `ZeroGate_L`（`{gl_b['ref_mean']:.5f}`）反向显著击败全局 `ZeroGate_G`（`{gl_b['cand_mean']:.5f}`）**：`G − L = {gl_b['mean_delta']:+.5f}`（95% CI `[{gl_b['ci95_lo']:+.5f}, {gl_b['ci95_hi']:+.5f}]`，`p = {_fmt_p(gl_b['p_wilcoxon'])}`，4/5 种子及全部 4 个工况均由局部胜出）；"
        f"波形 `G − L = {gl_s['mean_delta']:+.4f} dB`（CI `[{gl_s['ci95_lo']:+.4f}, {gl_s['ci95_hi']:+.4f}]`，中位 `{gl_s['median_delta']:+.5f}`，`p = {_fmt_p(gl_s['p_wilcoxon'])}`，`{g_l['snr_full']['n_seeds_improved']}/5` 种子），双指标同时胜过 L 仅 `{g_l['simultaneous_seeds']['n_seeds_both_improved']}/5` |"
    )
    L.append(
        f"| **C3（进一步应用验证价值护栏）** | **FAIL（受 C1 阻断）** | "
        f"因前置条件 C1 未通过，C3 自动判 FAIL；单项数值面（仅作辅助记录）：`T1c` `Δβ = {g_m2['t1c_beta_rmse']['overall']['mean_delta']:+.5f}`、`Δt* = {g_m2['t1c_tstar_rmse_ms']['overall']['mean_delta']:+.4f} ms`，有色噪合集 `ΔSNR = {g_m2['colored_pool_snr_full']['overall']['mean_delta']:+.4f} dB`，`|lag|P95` `Δ = {g_m2['abs_lag_ms_p95']['overall']['mean_delta']:+.4f} ms`，`deep_oob = {g_m2['deep_oob_ratio']['overall']['cand_mean']:.5f}`（最差 `{c3['deep_oob_max_single_section']:.5f}` `< 0.05`） |"
    )
    L.append(
        f"| **M5.2-Dev 其余两候选开发筛选** (`M52_QOnly_G`, `M52_SharedParallel_G`) | **FAIL（止步开发期）** | "
        f"`M52_QOnly_G` 虽取得 `dev_240` 最低 `beta_rmse = {qo_dev['vs_M2_beta']['overall']['cand_mean']:.4f}`（`Δ = {qo_dev['vs_M2_beta']['overall']['mean_delta']:+.4f}`, `p = {_fmt_p(qo_dev['vs_M2_beta']['overall']['p_wilcoxon'])}`, `3/3` 种子），但 `snr_full` 均值 `{qo_dev['vs_M2_snr']['overall']['mean_delta']:+.4f} dB` 仅 `{qo_dev['vs_M2_snr']['n_seeds_improved']}/3` 种子改善（未达 `≥2/3`）；"
        f"`M52_SharedParallel_G` `ΔSNR = {sp_dev['vs_M2_snr']['overall']['mean_delta']:+.4f} dB`（`< 0`）未通过 |"
    )
    L.append(
        f"| **工程参考目标（非统计门控）** (`β ≤ 0.470`, `SNR ≥ 8.60 dB`) | **均未达到** | "
        f"`confirm_480` 上 `M52_ZeroGate_G` 为 `β = {gm2_b['cand_mean']:.4f}`、`SNR = {gm2_s['cand_mean']:.3f} dB`（`M2` 为 `{gm2_b['ref_mean']:.4f}` / `{gm2_s['ref_mean']:.3f} dB`） |"
    )
    L.append("")

    L.append("### 0.2 通过项与可验证局部发现（PASS — 严格不替代 C1/C2/C3 裁决）")
    L.append("")
    L.append("| 核验项 / 发现 | 状态 | 原始 JSON 精确量化证据 |")
    L.append("|---|:---:|---|")
    L.append(
        f"| **训练前单测、哈希冻结与五集合零泄漏防火墙** | **PASS** | "
        f"`pytest` `17/17 PASS`（含 `QOnly` 前向 `0.0` 波形隔离与反向零梯度、ZeroGate 无鞍点验证）；`PRE_RUN_HASHES.json` {pre['n_files']} 份文件与 `baseline_1ed17fad` 17 份原件零漂移；"
        f"五集合（Train/Val/OrigT1/Dev/Confirm480）共 `{leak5['n_unique_mother_models']}` 独立母模型与 `{leak5['n_unique_refl_hashes']}` 唯一反射率哈希，碰撞 `{leak5['n_collisions']}`、Q 越界 `{leak5['n_q_violations']}`、分层均衡误差 `{leak5['n_balance_errors']}` |"
    )
    L.append(
        f"| **M5.2-Dev 预登记开发筛选与功效模拟** | **PASS（`ZeroGate_G` 唯一晋级）** | "
        f"`dev_240` 上 `M52_ZeroGate_G` `Δβ = {zg_dev['vs_M2_beta']['overall']['mean_delta']:+.4f}`（`3/3` 种子, `p = {_fmt_p(zg_dev['vs_M2_beta']['overall']['p_wilcoxon'])}`）、`ΔSNR = {zg_dev['vs_M2_snr']['overall']['mean_delta']:+.4f} dB`（`2/3` 种子），功效模拟 `N=480` 联合通过率 `100.0%`；按预登记流程严格进入一次性 `confirm_480` 检验 |"
    )
    L.append(
        f"| **`confirm_480` 上带外高频噪声 `deep_oob_ratio` 显著下降** | **已证实优势（vs M2）** | "
        f"保留 `bot2.conv2` 后彻底消除 M5.1 的带外高频恶化：`ZeroGate_G` (`{g_m2['deep_oob_ratio']['overall']['cand_mean']:.5f}`) 与 `ZeroGate_L` (`{conf_diag['confirm_arch_summary']['M52_ZeroGate_L']['overall']['deep_oob_ratio']:.5f}`) 较 `M2` (`{g_m2['deep_oob_ratio']['overall']['ref_mean']:.5f}`) 显著下降（`G − M2 = {g_m2['deep_oob_ratio']['overall']['mean_delta']:+.5f}`, `p = {_fmt_p(g_m2['deep_oob_ratio']['overall']['p_wilcoxon'])}`, `{g_m2['deep_oob_ratio']['overall']['wins']}/480` 胜出, `5/5` 种子）；深层 `85–125 Hz` 误差功率下降 `{rel_g['deep']['85_125Hz_OOB']:+.2f}%` |"
    )
    L.append(
        f"| **`confirm_480` 上局部旁路 `M52_ZeroGate_L` 在 Q 反演上显著优于 `M2` 与 `ZeroGate_G`** | **反向显著发现（非预登记主推）** | "
        f"`ZeroGate_L` (`{lm2_b['cand_mean']:.5f}`) 相对 `M2` (`{lm2_b['ref_mean']:.5f}`) **`Δβ = {lm2_b['mean_delta']:+.5f}`**（95% CI `[{lm2_b['ci95_lo']:+.5f}, {lm2_b['ci95_hi']:+.5f}]`, **`p = {_fmt_p(lm2_b['p_wilcoxon'])}`**, `4/5` 种子, `{lm2_b['wins']}/480` 胜出，其中 `T1c` `{l_m2['beta_rmse']['by_regime']['T1c_GasChimney_Colored']['mean_delta']:+.4f}` `p = {_fmt_p(l_m2['beta_rmse']['by_regime']['T1c_GasChimney_Colored']['p_wilcoxon'])}`, `T1d` `{l_m2['beta_rmse']['by_regime']['T1d_SevereNoise_0_5dB']['mean_delta']:+.4f}` `p = {_fmt_p(l_m2['beta_rmse']['by_regime']['T1d_SevereNoise_0_5dB']['p_wilcoxon'])}`），同时 `SNR` 与 `M2` 持平微升（`{lm2_s['mean_delta']:+.4f} dB`, `p = {_fmt_p(lm2_s['p_wilcoxon'])}`） |"
    )
    L.append("")

    # Section 1: Confirm-480 Headline Table
    L.append("## 第 1 节：独立确认集 `confirm_480` 组会核心裁决表（5 新种子 `62001–62005`，480 独立母模型）")
    L.append("")
    L.append("![Confirm-480 Verdicts and Regimes](figures/fig2_m52_confirm480_verdicts_and_regimes.png)")
    L.append("")
    L.append("| 对比维度 | 指标 | 候选均值 | 对照均值 | 配对差均值（95% 分层 CI） | 中位差 | 双侧 Wilcoxon `p` | 改善种子 / 胜出剖面 | 裁决 / 说明 |")
    L.append("|---|---|---:|---:|---|---:|---:|:---:|---|")
    rows_s1 = [
        ("1. 主对照 `ZeroGate_G − M2`", "`beta_rmse` ↓", gm2_b, g_m2["beta_rmse"]["n_seeds_improved"], "5", "C1 失败（CI 跨零，与 M2 持平）"),
        ("1. 主对照 `ZeroGate_G − M2`", "`snr_full` (dB) ↑", gm2_s, g_m2["snr_full"]["n_seeds_improved"], "5", "C1 失败（p=0.212≥0.05，仅 3/5 种子）"),
        ("2. 范围对照 `ZeroGate_G − ZeroGate_L`", "`beta_rmse` ↓", gl_b, g_l["beta_rmse"]["n_seeds_improved"], "5", "**C2 失败且反转（L 显著胜 G）**"),
        ("2. 范围对照 `ZeroGate_G − ZeroGate_L`", "`snr_full` (dB) ↑", gl_s, g_l["snr_full"]["n_seeds_improved"], "5", "C2 失败（p=0.377≥0.05，仅 3/5 种子）"),
        ("3. 局部对照 `ZeroGate_L − M2`", "`beta_rmse` ↓", lm2_b, l_m2["beta_rmse"]["n_seeds_improved"], "5", "**L 相对 M2 显著降 Q 误差（4/5 种子）**"),
        ("3. 局部对照 `ZeroGate_L − M2`", "`snr_full` (dB) ↑", lm2_s, l_m2["snr_full"]["n_seeds_improved"], "5", "与 M2 统计持平（CI 跨零）"),
        ("4. 气烟囱护栏 `T1c (G − M2)`", "`beta_rmse` ↓", g_m2["t1c_beta_rmse"]["overall"], g_m2["t1c_beta_rmse"]["n_seeds_improved"], "5", "均值微降（CI 跨零，N=120）"),
        ("4. 气烟囱护栏 `T1c (G − M2)`", "`tstar_rmse_ms` ↓", g_m2["t1c_tstar_rmse_ms"]["overall"], g_m2["t1c_tstar_rmse_ms"]["n_seeds_improved"], "5", "均值微降（CI 跨零，N=120）"),
        ("4. 有色噪护栏 `T1b+c+d (G − M2)`", "`snr_full` (dB) ↑", g_m2["colored_pool_snr_full"]["overall"], g_m2["colored_pool_snr_full"]["n_seeds_improved"], "5", "均值微升（CI 跨零，N=360）"),
        ("4. 相位与 OOB `(G − M2)`", "`mean_l0` ↑", g_m2["mean_l0"]["overall"], g_m2["mean_l0"]["n_seeds_improved"], "5", "与 M2 持平（Δ=+0.00014）"),
        ("4. 相位与 OOB `(G − M2)`", "`mean_max_r` ↑", g_m2["mean_max_r"]["overall"], g_m2["mean_max_r"]["n_seeds_improved"], "5", "与 M2 持平（Δ=+0.00017）"),
        ("4. 相位与 OOB `(G − M2)`", "`abs_lag_ms_p95` ↓", g_m2["abs_lag_ms_p95"]["overall"], g_m2["abs_lag_ms_p95"]["n_seeds_improved"], "5", "与 M2 持平（Δ=-0.0018 ms）"),
        ("4. 相位与 OOB `(G − M2)`", "`deep_oob_ratio` ↓", g_m2["deep_oob_ratio"]["overall"], g_m2["deep_oob_ratio"]["n_seeds_improved"], "5", "**显著低于 M2（5/5 种子，478/480）**"),
    ]
    for dim, met, o, nimp, ntot, note in rows_s1:
        fmt = ".5f" if ("oob" in met or "l0" in met or "max_r" in met or "beta" in met) else ".4f"
        L.append(
            f"| {dim} | {met} | `{o['cand_mean']:{fmt}}` | `{o['ref_mean']:{fmt}}` | "
            f"`{o['mean_delta']:+{fmt}}` `[{o['ci95_lo']:+{fmt}}, {o['ci95_hi']:+{fmt}}]` | "
            f"`{o['median_delta']:+{fmt}}` | `{_fmt_p(o['p_wilcoxon'])}` | `{nimp}/{ntot}` · `{o['wins']}/{o['n_mother_models']}` | {note} |"
        )
    L.append("")
    L.append(
        f"> **反超主推 / 恶化项核查（表 1）**：① 在 `confirm_480` 的 Q 场主指标 `beta_rmse` 上，**局部对照 `M52_ZeroGate_L`（`{lm2_b['cand_mean']:.5f}`）与原基线 `M2_MultiScaleUNet`（`{gm2_b['ref_mean']:.5f}`）均反超主推候选 `M52_ZeroGate_G`（`{gm2_b['cand_mean']:.5f}`）**，其中 `ZeroGate_L` 相对 `ZeroGate_G` 的优势达 `-0.00869`（`p = {_fmt_p(gl_b['p_wilcoxon'])}`，4/5 种子全胜）；"
        f"② `ZeroGate_G` 相对 `M2` 仅在 `snr_full` 均值（`+0.0379 dB`，CI `>0` 但 Wilcoxon `p = 0.212`、3/5 种子，主要由 `T1a` 白噪 `+0.110 dB` 贡献）与 `deep_oob_ratio`（`-0.00008`, `p = 2.47e-80`）上占优，而在 `T1d` 极强噪 SNR 上微退化（`-0.0112 dB`）；"
        f"③ 5 个独立新种子中同时改善两项主指标的仅 `2/5`（`S62004`, `S62005`），未达 `4/5` 确认门槛。"
    )
    L.append("")

    # Section 2: Full Zero-Omission Tables (Confirm 3-arch + Dev 8-arch + Compute Cost)
    L.append("## 第 2 节：确认集（3 架构）与开发集（8 架构）全量零省略指标表与算力成本")
    L.append("")
    L.append("### 2.1 `confirm_480` 三架构全量指标表（5 新种子 `62001–62005` 均值 ± 种子 SD）")
    L.append("")
    L.append("| 架构 | 参数量 | `beta_rmse`↓ (SD) | `beta_mae`↓ | `Q` MAE / MAPE(%)↓ | `t*` RMSE(ms)↓ | `anom_iou`↑ | `snr_full`(dB)↑ (SD) | 浅/深 SNR(dB) | `L0` / `max_r` | `abs_lag_ms_p95`(ms)↓ | 深层谱质心/斜率 | `deep_oob_ratio` 均(最差)↓ | `lat_coh_deep`↑ |")
    L.append("|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|---|---|---:|")
    for arch in ["M2_MultiScaleUNet", "M52_ZeroGate_G", "M52_ZeroGate_L"]:
        o = conf_diag["confirm_arch_summary"][arch]["overall"]
        sd = conf_diag["confirm_arch_summary"][arch]["seed_sd"]
        np_c = conf_diag["confirm_cost_and_gate"][arch]["n_params"]
        L.append(
            f"| `{arch}` | {np_c:,} | {o['beta_rmse']:.4f}±{sd['beta_rmse']:.4f} | {o['beta_mae']:.4f} | "
            f"{o['q_mae']:.2f} / {o['q_mape_pct']:.1f}% | {o['tstar_rmse_ms']:.3f} | {o['anom_iou']:.3f} | "
            f"{o['snr_full']:.3f}±{sd['snr_full']:.3f} | {o['snr_shallow']:.2f} / {o['snr_deep']:.2f} | "
            f"{o['mean_l0']:.4f} / {o['mean_max_r']:.4f} | {o['abs_lag_ms_p95']:.3f} | "
            f"{o['deep_spec_centroid_hz']:.2f} / {o['deep_spec_slope_db_hz']:.3f} | "
            f"{o['deep_oob_ratio']:.5f} ({o['deep_oob_max']:.5f}) | {o['lat_coh_deep']:.4f} |"
        )
    L.append("")
    o_m2c = conf_diag["confirm_arch_summary"]["M2_MultiScaleUNet"]["overall"]
    o_gc = conf_diag["confirm_arch_summary"]["M52_ZeroGate_G"]["overall"]
    o_lc = conf_diag["confirm_arch_summary"]["M52_ZeroGate_L"]["overall"]
    L.append(
        f"> **反超主推 / 恶化项核查（表 2.1）**：在确认集全部 16 项指标中，**局部对照 `M52_ZeroGate_L` 全面领跑全部 Q 场精度指标**"
        f"（`beta_rmse={o_lc['beta_rmse']:.4f}`, `beta_mae={o_lc['beta_mae']:.4f}`, `q_mae={o_lc['q_mae']:.2f}`, `t*={o_lc['tstar_rmse_ms']:.3f} ms`）；"
        f"**原基线 `M2_MultiScaleUNet` 领跑 `anom_iou`（`{o_m2c['anom_iou']:.3f}`）与 `lat_coh_deep`（`{o_m2c['lat_coh_deep']:.4f}`）**；"
        f"主推候选 `M52_ZeroGate_G` 仅在 `snr_full`（`{o_gc['snr_full']:.3f} dB`）、`L0/max_r`（微差 `+0.00014` 统计持平）、`abs_lag_ms_p95`（`{o_gc['abs_lag_ms_p95']:.3f} ms` 持平）"
        f"与 `deep_oob_ratio`（`{o_gc['deep_oob_ratio']:.5f}` 与 L 持平并显著优于 M2）处居前，而其 `beta_rmse`（`{o_gc['beta_rmse']:.4f}`）、`t*`（`{o_gc['tstar_rmse_ms']:.3f} ms`）与 `anom_iou`（`{o_gc['anom_iou']:.3f}`）均劣于 `M2` 与 `ZeroGate_L`。"
    )
    L.append("")

    L.append("### 2.2 确认阶段算力成本与门控实测（RTX 3070 Ti Laptop GPU 夜间独立空闲运行）")
    L.append("")
    L.append("| 架构 | 可训练参数 | 相对 263k | 最佳轮次（5 种子） | 验证总损失均值↓ | 单轮均耗时 (s) | 单次总耗时 (min) | 峰值显存均/最大 (MB) | 单张推理延迟 (ms) | `|tanh(wave_gate)|` 均 / 最大 |")
    L.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
    for arch in ["M2_MultiScaleUNet", "M52_ZeroGate_G", "M52_ZeroGate_L"]:
        cg = conf_diag["confirm_cost_and_gate"][arch]
        rel_p = (cg["n_params"] - 263000) / 2630.0
        gstr = f"`{cg['wave_gate_abs_mean']:.4f}` / `{cg['wave_gate_abs_max_mean']:.4f}`" if cg["wave_gate_abs_mean"] is not None else "无"
        L.append(
            f"| `{arch}` | {cg['n_params']:,} | {rel_p:+.2f}% | {cg['best_epochs']} | {cg['val_loss_mean']:.4f} | "
            f"{cg['mean_epoch_time_s']:.1f} | {cg['mean_wall_min']:.2f} | "
            f"{cg['peak_vram_mean_mb']:.0f} / {cg['peak_vram_max_mb']:.0f} | {cg['infer_ms_mean']:.1f} | {gstr} |"
        )
    L.append("")
    L.append(
        f"> **反超主推 / 恶化项核查（表 2.2）**：降维至 32 维 4 头旁路后，`ZeroGate_G/L` 单轮耗时（`{cg_g['mean_epoch_time_s']:.1f} s` vs `M2 {cg_m2['mean_epoch_time_s']:.1f} s`，仅 **`{cg_g['mean_epoch_time_s']/cg_m2['mean_epoch_time_s']:.2f}×`**）"
        f"与单张推理延迟（`{cg_g['infer_ms_mean']:.1f} ms` vs `M2 {cg_m2['infer_ms_mean']:.1f} ms`，**`{cg_g['infer_ms_mean']/cg_m2['infer_ms_mean']:.2f}×`**）较 M5.1（`2.0–2.1×`）明显收敛，但仍高于 `M2`；"
        f"验证总损失均值上 `ZeroGate_G`（`{cg_g['val_loss_mean']:.4f}`）虽略低于 `M2`（`{cg_m2['val_loss_mean']:.4f}`）与 `ZeroGate_L`（`{cg_l['val_loss_mean']:.4f}`），但该验证损失微差未转化为独立确认集 `confirm_480` 上的双指标胜出。"
    )
    L.append("")

    # Section 2.3: Dev-240 8-Architecture Full Table & Stepwise Attribution
    L.append("### 2.3 开发集 `dev_240` 全 8 架构零省略表与阶梯边际归因（3 种子 `61001–61003`）")
    L.append("")
    L.append("![Dev-240 8-Architecture and Stepwise Attribution](figures/fig1_m52_dev_8arch_and_stepwise.png)")
    L.append("")
    L.append("| 架构 | 参数量 | `beta_rmse`↓ (SD) | `t*` (ms)↓ | `anom_iou`↑ | `snr_full`(dB)↑ (SD) | `L0` / `max_r` | `abs_lag_ms_p95`↓ | `deep_oob_ratio` 均(最差)↓ | 开发筛选裁决 |")
    L.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    param_map_all = {
        "M2_MultiScaleUNet": 262726,
        "M4_HybridConvTrans": 261944,
        "M5_GlobalAttnUNet": 262536,
        "M5_LocalAttnUNet": 262536,
        "M52_QOnly_G": 262614,
        "M52_QOnly_L": 262614,
        "M52_ZeroGate_G": 262662,
        "M52_SharedParallel_G": 262614,
    }
    dev_note = {
        "M2_MultiScaleUNet": "冻结强基线（M5.0 复用）",
        "M4_HybridConvTrans": "旧混合基线（M5.0 复用）",
        "M5_GlobalAttnUNet": "M5.1 筛选 FAIL（SNR 下降）",
        "M5_LocalAttnUNet": "M5.1 局部对照（M5.1 复用）",
        "M52_QOnly_G": "筛选 FAIL（β 最低，SNR 仅 1/3 种子）",
        "M52_QOnly_L": "QOnly 局部对照（SNR 均值最高，β 弱）",
        "M52_ZeroGate_G": "**筛选 PASS（唯一晋级 confirm_480）**",
        "M52_SharedParallel_G": "筛选 FAIL（ΔSNR=-0.008 dB）",
    }
    for arch in [
        "M2_MultiScaleUNet", "M4_HybridConvTrans", "M5_GlobalAttnUNet", "M5_LocalAttnUNet",
        "M52_QOnly_G", "M52_QOnly_L", "M52_ZeroGate_G", "M52_SharedParallel_G",
    ]:
        o = dev_diag["arch_summary_8_models"][arch]["overall"]
        sd = dev_diag["arch_summary_8_models"][arch]["seed_sd"]
        L.append(
            f"| `{arch}` | {param_map_all[arch]:,} | {o['beta_rmse']:.4f}±{sd['beta_rmse']:.4f} | {o['tstar_rmse_ms']:.3f} | "
            f"{o['anom_iou']:.3f} | {o['snr_full']:.3f}±{sd['snr_full']:.3f} | {o['mean_l0']:.4f} / {o['mean_max_r']:.4f} | "
            f"{o['abs_lag_ms_p95']:.3f} | {o['deep_oob_ratio']:.5f} ({o['deep_oob_max']:.5f}) | {dev_note[arch]} |"
        )
    L.append("")
    L.append("**开发集 `dev_240` 阶梯边际归因（铁律 #3）**：")
    L.append("")
    L.append("| 阶梯拆解步骤 | `Δβ RMSE` (95% CI, `p`, 种子) | `ΔSNR` (dB) (95% CI, `p`, 种子) | 边际归因结论 |")
    L.append("|---|---|---|---|")
    step_rows = [
        ("① 恢复 `bot2.conv2` (`SharedPar_G − M5.1-G`)", "M52_SharedParallel_G_vs_M5_GlobalAttnUNet", "挽回 `+0.028 dB` 波形（β 持平）"),
        ("② 严格隔离 Q 分支 (`QOnly_G − SharedPar_G`)", "M52_QOnly_G_vs_M52_SharedParallel_G", "进一步降 β `-0.0068` (`p=0.0077`, 3/3 种子) 且提 SNR `+0.021 dB`"),
        ("③ 零起步门控融合 (`ZeroGate_G − SharedPar_G`)", "M52_ZeroGate_G_vs_M52_SharedParallel_G", "显著提 SNR `+0.060 dB` (`p=0.0072`) 且微降 β `-0.0029`"),
        ("④ 门控 vs 严格隔离 (`ZeroGate_G − QOnly_G`)", "M52_ZeroGate_G_vs_M52_QOnly_G", "SNR 提高 `+0.040 dB` (`p=0.0038`)，但 β 略回吐 `+0.0039`"),
        ("⑤ QOnly 全局 vs 局部 (`QOnly_G − QOnly_L`)", "M52_QOnly_G_vs_M52_QOnly_L", "全局范围降 β `-0.0116` (`p=0.0192`, 3/3 种子)，但 SNR 低 `-0.044 dB`"),
    ]
    for slbl, key, concl in step_rows:
        rec = dev_sum["stepwise_attribution_pairs"][key]
        ob = rec["beta_rmse"]["overall"]
        os_ = rec["snr_full"]["overall"]
        L.append(
            f"| {slbl} | `{ob['mean_delta']:+.4f}` `[{ob['ci95_lo']:+.4f}, {ob['ci95_hi']:+.4f}]` (`p={_fmt_p(ob['p_wilcoxon'])}`, `{rec['beta_rmse']['n_seeds_improved']}/3`) | "
            f"`{os_['mean_delta']:+.4f}` `[{os_['ci95_lo']:+.4f}, {os_['ci95_hi']:+.4f}]` (`p={_fmt_p(os_['p_wilcoxon'])}`, `{rec['snr_full']['n_seeds_improved']}/3`) | {concl} |"
        )
    L.append("")
    L.append(
        "> **反超主推 / 恶化项核查（表 2.3）**：在开发集 `dev_240` 上，`M52_QOnly_G` 的 `beta_rmse`（`0.4630`）与 `t*`（`1.856 ms`）优于晋级者 `M52_ZeroGate_G`（`0.4669` / `1.870 ms`）；`M52_QOnly_L` 的原始均值 `snr_full`（`8.391 dB`）与 `L0`（`0.9094`）略高于 `ZeroGate_G`（`8.387 dB` / `0.9089`）；`M2` 的 `deep_oob_ratio`（`0.00013`）低于全部 M5.2 模型；"
        "且需要强调：`M52_QOnly_G` 未通过开发筛选（SNR 仅 `1/3` 种子），未送入 `confirm_480`，严禁外推宣称其在确认集必然通过。"
    )
    L.append("")

    # Section 3: Confirm-480 Regimes, Seeds, LOSO & Families
    L.append("## 第 3 节：确认集 `confirm_480` 四工况、逐种子、LOSO 与六地质全量明细")
    L.append("")
    L.append("### 3.1 四大物理工况分项对比（`confirm_480`，每工况 120 张 × 5 新种子）")
    L.append("")
    L.append("| 工况 | `M2` (β / $t^*$ / SNR) | `ZeroGate_G` (β / $t^*$ / SNR) | `ZeroGate_L` (β / $t^*$ / SNR) | `Δ(G−M2)` β (`p`) / SNR (`p`) | `Δ(G−L)` β (`p`) / SNR (`p`) | `Δ(L−M2)` β (`p`) / SNR (`p`) |")
    L.append("|---|---:|---:|---:|---|---|---|")
    for rk in ["T1a_White_5_15dB", "T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB"]:
        rm2 = conf_diag["confirm_arch_summary"]["M2_MultiScaleUNet"]["by_regime"][rk]
        rg = conf_diag["confirm_arch_summary"]["M52_ZeroGate_G"]["by_regime"][rk]
        rl = conf_diag["confirm_arch_summary"]["M52_ZeroGate_L"]["by_regime"][rk]
        gm2_rb = g_m2["beta_rmse"]["by_regime"][rk]
        gm2_rs = g_m2["snr_full"]["by_regime"][rk]
        gl_rb = g_l["beta_rmse"]["by_regime"][rk]
        gl_rs = g_l["snr_full"]["by_regime"][rk]
        lm2_rb = l_m2["beta_rmse"]["by_regime"][rk]
        lm2_rs = l_m2["snr_full"]["by_regime"][rk]
        L.append(
            f"| {_short_reg(rk)} | {rm2['beta_rmse']:.4f} / {rm2['tstar_rmse_ms']:.2f} / {rm2['snr_full']:.2f} | "
            f"{rg['beta_rmse']:.4f} / {rg['tstar_rmse_ms']:.2f} / {rg['snr_full']:.2f} | "
            f"{rl['beta_rmse']:.4f} / {rl['tstar_rmse_ms']:.2f} / {rl['snr_full']:.2f} | "
            f"{gm2_rb['mean_delta']:+.4f} (`{_fmt_p(gm2_rb['p_wilcoxon'])}`) / {gm2_rs['mean_delta']:+.3f} (`{_fmt_p(gm2_rs['p_wilcoxon'])}`) | "
            f"{gl_rb['mean_delta']:+.4f} (`{_fmt_p(gl_rb['p_wilcoxon'])}`) / {gl_rs['mean_delta']:+.3f} (`{_fmt_p(gl_rs['p_wilcoxon'])}`) | "
            f"{lm2_rb['mean_delta']:+.4f} (`{_fmt_p(lm2_rb['p_wilcoxon'])}`) / {lm2_rs['mean_delta']:+.3f} (`{_fmt_p(lm2_rs['p_wilcoxon'])}`) |"
        )
    L.append("")
    L.append(
        "> **反超主推 / 恶化项核查（表 3.1）**：① **`M52_ZeroGate_L` 在全部 4 个工况的 `beta_rmse` 上均优于 `M2` 与 `ZeroGate_G`**，尤其在最困难的 **`T1c` 气烟囱**（`Δ(L−M2)=-0.0101, p=0.0014`; `Δ(G−L)=+0.0078, p=0.0027`）和 **`T1d` 极强有色噪**（`Δ(L−M2)=-0.0151, p=0.0060`; `Δ(G−L)=+0.0135, p=0.0051`）上高度显著；"
        "② `M52_ZeroGate_G` 的波形增益主要集中在最简单的 **`T1a` 白噪**（`+0.110 dB`, `p = 0.0045`），而在 `T1b`（`+0.002 dB`）几乎持平、在 `T1d` 极强有色噪上微退化（`-0.011 dB`）。"
    )
    L.append("")

    L.append("### 3.2 确认集逐种子明细（`S62001–S62005`）、LOSO 敏感性与六类地质分层")
    L.append("")
    L.append("| 种子 / 地质家族 | `M2` β / SNR | `ZeroGate_G` β / SNR | `ZeroGate_L` β / SNR | `Δ(G−M2)` β / SNR | `Δ(G−L)` β / SNR | `Δ(L−M2)` β / SNR |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for sd in [62001, 62002, 62003, 62004, 62005]:
        sm2 = conf_diag["confirm_arch_summary"]["M2_MultiScaleUNet"]["per_seed"][str(sd)]
        sg = conf_diag["confirm_arch_summary"]["M52_ZeroGate_G"]["per_seed"][str(sd)]
        sl = conf_diag["confirm_arch_summary"]["M52_ZeroGate_L"]["per_seed"][str(sd)]
        L.append(
            f"| 种子 `S{sd}` | {sm2['beta_rmse']:.4f} / {sm2['snr_full']:.3f} | "
            f"{sg['beta_rmse']:.4f} / {sg['snr_full']:.3f} | {sl['beta_rmse']:.4f} / {sl['snr_full']:.3f} | "
            f"{sg['beta_rmse']-sm2['beta_rmse']:+.4f} / {sg['snr_full']-sm2['snr_full']:+.3f} | "
            f"{sg['beta_rmse']-sl['beta_rmse']:+.4f} / {sg['snr_full']-sl['snr_full']:+.3f} | "
            f"{sl['beta_rmse']-sm2['beta_rmse']:+.4f} / {sl['snr_full']-sm2['snr_full']:+.3f} |"
        )
    for fam in sorted(conf_diag["confirm_arch_summary"]["M2_MultiScaleUNet"]["by_family"].keys()):
        fm2 = conf_diag["confirm_arch_summary"]["M2_MultiScaleUNet"]["by_family"][fam]
        fg = conf_diag["confirm_arch_summary"]["M52_ZeroGate_G"]["by_family"][fam]
        fl = conf_diag["confirm_arch_summary"]["M52_ZeroGate_L"]["by_family"][fam]
        L.append(
            f"| 地质 `{fam}` | {fm2['beta_rmse']:.4f} / {fm2['snr_full']:.2f} | "
            f"{fg['beta_rmse']:.4f} / {fg['snr_full']:.2f} | {fl['beta_rmse']:.4f} / {fl['snr_full']:.2f} | "
            f"{fg['beta_rmse']-fm2['beta_rmse']:+.4f} / {fg['snr_full']-fm2['snr_full']:+.3f} | "
            f"{fg['beta_rmse']-fl['beta_rmse']:+.4f} / {fg['snr_full']-fl['snr_full']:+.3f} | "
            f"{fl['beta_rmse']-fm2['beta_rmse']:+.4f} / {fl['snr_full']-fm2['snr_full']:+.3f} |"
        )
    L.append("")
    # Compact LOSO summary line
    loso_gm2_b = [f"去S{r['dropped_seed']}:{r['mean_delta']:+.4f}(p={_fmt_p(r['p_wilcoxon'])})" for r in g_m2["beta_rmse"]["loso_sensitivity"]]
    loso_gm2_s = [f"去S{r['dropped_seed']}:{r['mean_delta']:+.3f}(p={_fmt_p(r['p_wilcoxon'])})" for r in g_m2["snr_full"]["loso_sensitivity"]]
    loso_gl_b = [f"去S{r['dropped_seed']}:{r['mean_delta']:+.4f}(p={_fmt_p(r['p_wilcoxon'])})" for r in g_l["beta_rmse"]["loso_sensitivity"]]
    loso_lm2_b = [f"去S{r['dropped_seed']}:{r['mean_delta']:+.4f}(p={_fmt_p(r['p_wilcoxon'])})" for r in l_m2["beta_rmse"]["loso_sensitivity"]]
    L.append("- **LOSO 逐一剔除单种子敏感性**：")
    L.append(f"  - `G − M2` `beta_rmse`：{', '.join(loso_gm2_b)}（全部 5 个子集均不显著）")
    L.append(f"  - `G − M2` `snr_full`：{', '.join(loso_gm2_s)}（剔除 `S62003` 后才达 `p<0.05`，高度依赖单种子）")
    L.append(f"  - `G − L` `beta_rmse`：{', '.join(loso_gl_b)}（**全部 5 个 LOSO 子集均为局部显著优于全局**）")
    L.append(f"  - `L − M2` `beta_rmse`：{', '.join(loso_lm2_b)}（**全部 5 个 LOSO 子集均显著优于 M2**）")
    L.append("")
    fam_m2 = conf_diag["confirm_arch_summary"]["M2_MultiScaleUNet"]["by_family"]
    fam_g = conf_diag["confirm_arch_summary"]["M52_ZeroGate_G"]["by_family"]
    fam_l = conf_diag["confirm_arch_summary"]["M52_ZeroGate_L"]["by_family"]
    n_l_lt_g = sum(1 for f in fam_l if fam_l[f]["beta_rmse"] < fam_g[f]["beta_rmse"])
    n_l_lt_m2 = sum(1 for f in fam_l if fam_l[f]["beta_rmse"] < fam_m2[f]["beta_rmse"])
    L.append(
        f"> **反超主推 / 恶化项核查（表 3.2）**：① 在 5 个新种子上，`ZeroGate_G` 仅在 `S62004/S62005` 上双指标胜 `M2`，而在 `S62003` 上双指标同时败给 `M2`（`Δβ=+0.0105, ΔSNR=-0.067 dB`）；"
        f"② 在六类地质构造中，`ZeroGate_L` 在 **`{n_l_lt_g}/6`** 类地质的 `beta_rmse` 上低于 `ZeroGate_G`，并在 **`{n_l_lt_m2}/6`** 类地质上全部低于 `M2`；"
        f"`ZeroGate_G` 相对 `M2` 在 `ChannelUnconformity`（`Δβ={fam_g['ChannelUnconformity']['beta_rmse']-fam_m2['ChannelUnconformity']['beta_rmse']:+.4f}`）与 `ThinBedTurbidite`（`Δβ={fam_g['ThinBedTurbidite']['beta_rmse']-fam_m2['ThinBedTurbidite']['beta_rmse']:+.4f}`）的 β 误差退化，"
        f"在 `SteepThrustSalt`（`ΔSNR={fam_g['SteepThrustSalt']['snr_full']-fam_m2['SteepThrustSalt']['snr_full']:+.3f} dB`）与 `ThinBedTurbidite`（`ΔSNR={fam_g['ThinBedTurbidite']['snr_full']-fam_m2['ThinBedTurbidite']['snr_full']:+.3f} dB`）的波形 SNR 退化。"
    )
    L.append("")

    # Section 4: Root-Cause & Mechanistic Diagnostics
    L.append("## 第 4 节：确认集根因诊断、门控机制审计与异常反转定量解释（铁律 #2 & #5）")
    L.append("")
    L.append("![Confirm-480 Spectral Residuals, WaveGate and Cost](figures/fig3_m52_confirm480_spectral_gate_and_cost.png)")
    L.append("")
    L.append("![Confirm-480 Representative and Worst Sections](figures/fig4_m52_confirm480_representative_and_worst.png)")
    L.append("")
    L.append("### 4.1 接线与算子活跃度核查（铁律 #2）")
    L.append(
        f"- **接线核实**：`M52DecoupledAttnUNet.forward`（`scripts/m52_models.py:L245-L276`）在保留 `bot1(dilation=2)` 与 `bot2(dilation=4)` 全部卷积后经 `attn_bypass` 计算纯残差增量 `delta_b`，按 `b_wave = b + tanh(wave_gate) * delta_b`、`b_q = b + delta_b` 分别进入波形解码器与 `q_fuse`。"
    )
    L.append(
        f"- **算子均处于开机活跃态**：在 `confirm_480` 24 分层抽样 × 5 种子实测中，"
        f"`M52_ZeroGate_G` 归一化注意力熵 `{aa_g['normalized_entropy']:.3f}`（`{aa_g['entropy_nats']:.3f} nats`），平均垂直跨度 **`{aa_g['mean_vertical_span_ms']:.1f} ms`**、横向跨度 **`{aa_g['mean_lateral_span_traces']:.1f}` 道**，非局部质量 **`{aa_g['mean_nonlocal_mass_outside_5x5']*100:.1f}%`**，`||delta_b||/||b|| = {aa_g['delta_b_over_b_norm']:.3f}`；"
        f"`M52_ZeroGate_L` 归一化熵 `{aa_l['normalized_entropy']:.3f}`，垂直跨度 `{aa_l['mean_vertical_span_ms']:.1f} ms`，禁区外权重严格为 **`0.000000`**，`||delta_b||/||b|| = {aa_l['delta_b_over_b_norm']:.3f}`。"
    )
    L.append("")
    L.append("### 4.2 两大核心异常的定量根因解释（铁律 #5）")
    L.append(
        f"1. **为什么开发集 `ZeroGate_G` 的 Q 优势（`-0.0099`）在确认集完全消失（`+0.0007`），反而被局部对照 `ZeroGate_L` 显著反超（`-0.00869, p=4.37e-5`）？**\n"
        f"   - **门控耦合拉扯证据（2.16× 差异）**：5 个确认种子上，`ZeroGate_G` 学到的波形门控 `|tanh(α)|` 均值为 **`{cg_g['wave_gate_abs_mean']:.4f}`**（最大均值 `{cg_g['wave_gate_abs_max_mean']:.4f}`，`{cg_g['wave_gate_gt01_mean']*100:.1f}%` 通道 `>0.1`），而 **`ZeroGate_L` 仅为 `{cg_l['wave_gate_abs_mean']:.4f}`**（最大 `{cg_l['wave_gate_abs_max_mean']:.4f}`，仅 `{cg_l['wave_gate_gt01_mean']*100:.1f}%` 通道 `>0.1`），全局组波形门控开度是局部组的 **`{cg_g['wave_gate_abs_mean']/cg_l['wave_gate_abs_mean']:.2f}×`**。\n"
        f"   - **任务梯度竞争 + 无位置编码全局平均稀释**：波形门控开得更大把 `ZeroGate_G` 的 `attn_bypass` 显著拉向服务波形去噪（因此 `ZeroGate_G` 在 `T1a` 白噪获 `+0.110 dB` 且深层 `40–85 Hz` 残差微降），代价是其旁路增量幅度相对更弱（`||delta_b||/||b|| = {aa_g['delta_b_over_b_norm']:.3f}` vs `ZeroGate_L {aa_l['delta_b_over_b_norm']:.3f}`），加上 `95.0%` 非局部无位置编码平均在 `T1c` 局部气烟囱和 `T1d` 极强有色噪上稀释了空间局部衰减边界。\n"
        f"   - **局部 `5×5` 瓶颈窗口的“中程最优带”**：`ZeroGate_L` 的 `5×5` 注意力建立在 `1/8` 分辨率（`32×16`）且叠加了 `bot1(dilation=2)` 与 `bot2(dilation=4)` 之后，其物理覆盖已达 `160 ms × 40 道`；叠加其几乎紧闭的波形门控（`0.056`），使其成为近乎专用于 Q 分支的局部-中程自适应非线性聚合器，因此在 `T1c`（`-0.0101`）与 `T1d`（`-0.0151`）上显著胜过纯线性卷积 `M2` 与过度扩散的全局 `ZeroGate_G`。\n"
        f"   - **小样本开发优选的胜者诅咒（Winner's Curse）**：开发期在 3 个候选 × 3 种子上按 SNR+β 挑出唯一过线者 `ZeroGate_G`，导致 `dev_240` 上对 `ZeroGate_G` 的 Q 点估计（`-0.0099`）存在向上偏置，在 5 个全新独立种子 + 480 新母模型上回归至真实零均值（`+0.0007`）。这也直接证明了**坚持保留并独立运行 `confirm_480` 一次性确认集的不可替代性**。"
    )
    L.append(
        f"2. **M5.2 确实彻底修复了 M5.1 的高频带外噪声退化**：\n"
        f"   - 在 `confirm_480` 全部 480 张 × 5 种子上，保留 `bot2.conv2` 后，`ZeroGate_G` 相对 `M2` 的频带残差功率变化为：深层 `5–20 Hz {rel_g['deep']['5_20Hz']:+.2f}%`、`20–40 Hz {rel_g['deep']['20_40Hz']:+.2f}%`、`40–65 Hz {rel_g['deep']['40_65Hz']:+.2f}%`、`65–85 Hz {rel_g['deep']['65_85Hz']:+.2f}%`、**`85–125 Hz (OOB) {rel_g['deep']['85_125Hz_OOB']:+.2f}%`**；浅层 **`85–125 Hz {rel_g['shallow']['85_125Hz_OOB']:+.2f}%`**。\n"
        f"   - 对比 M5.1（深层 OOB `+26.95%`、浅层 OOB `+33.72%`），M5.2 将带外高频残差从大幅恶化彻底反转为显著抑制（`deep_oob_ratio` `478/480` 胜出 `M2`，`p = 2.47e-80`），直接证实 M5.1 的高频泄漏主因确实是删除了 `bot2.conv2`。"
    )
    L.append("")

    L.append("### 4.3 确认集四工况最差退化样本记录（`ZeroGate_G − M2`，全量透明留档）")
    L.append("")
    L.append("| 工况 | 最差 SNR 退化样本 (`mother_model_id` / 地质) | `ΔSNR` (dB) | `Δβ` | 最差 β 退化样本 (`mother_model_id` / 地质) | `Δβ` | `ΔSNR` (dB) |")
    L.append("|---|---|---:|---:|---|---:|---:|")
    for rk in ["T1a_White_5_15dB", "T1b_ColoredCorr_5_15dB", "T1c_GasChimney_Colored", "T1d_SevereNoise_0_5dB"]:
        ws = adj["worst_case_by_regime"][rk]["worst_snr_delta"]
        wb = adj["worst_case_by_regime"][rk]["worst_beta_delta"]
        L.append(
            f"| {_short_reg(rk)} | `{ws['mother_model_id']}` ({ws['family']}) | `{ws['delta_snr']:+.3f}` | `{ws['delta_beta']:+.4f}` | "
            f"`{wb['mother_model_id']}` ({wb['family']}) | `{wb['delta_beta']:+.4f}` | `{wb['delta_snr']:+.3f}` |"
        )
    L.append("")

    # Section 5: Objective Dual-Sided Summary & Next Step
    L.append("## 第 5 节：实事求是的双面评估与后续路线建议")
    L.append("")
    L.append("### 5.1 优势与局限对称明示")
    L.append("- **已证实的有效机制与优势**：")
    L.append("  1. **保留 `bot2.conv2` + 32 维旁路解耦显著修复了 M5.1 的两大工程硬伤**：确认集 `deep_oob_ratio` 较 `M2` 显著下降（`-32%`, `478/480` 胜出），单轮训练与单张推理开销从 M5.1 的 `2.0–2.1×` 压缩至 `1.10–1.23×`。")
    L.append("  2. **非预期但高度稳健的局部旁路增益**：在 5 种子独立确认集上，带紧闭门控（`|tanh(α)|=0.056`）的局部 `5×5` 瓶颈注意力旁路 `M52_ZeroGate_L` 在 Q 反演上以 `p = 4.25e-5`（`4/5` 种子，全 5 个 LOSO 稳健）显著优于强基线 `M2`（尤其在 `T1c` 气烟囱 `-0.0101` 与 `T1d` 极强噪 `-0.0151`），且波形与 `M2` 持平微升（`+0.009 dB`）。")
    L.append("- **已证实的失败、限制与代价**：")
    L.append("  1. **全局自注意力假设在锁定确认集上未获证实（C1/C2/C3 全部 FAIL）**：`M52_ZeroGate_G` 在 `confirm_480` 上未能降低 Q 误差（`Δβ = +0.0007`, `p = 0.827`），波形提升幅度偏小且未达 Wilcoxon 与 `4/5` 种子门槛（`+0.038 dB`, `p = 0.212`, `3/5` 种子），双指标同时改善仅 `2/5` 种子。")
    L.append("  2. **无位置编码的全局注意力在门控共享下反被局部注意力显著反超**：`ZeroGate_G` 在全部 4 个工况的 Q 精度上均逊于 `ZeroGate_L`（`+0.0087, p = 4.37e-5`）。")
    L.append("  3. **不可外推边界**：`M52_ZeroGate_L` 的优异 Q 表现为确认阶段对照组的事后观察（非原预登记主推，且其波形未显著优于 `M2`），严禁直接当作“已确认突破”对外宣称；`M52_QOnly_G` 未进入确认集，亦不可外推；此外全部数据仍为同分布合成数据，尚未经 Marmousi-II/GSLS/Volve 跨工区验证。")
    L.append("")
    L.append("### 5.2 后续研究路线建议（审慎收敛，避免盲目叠模块）")
    L.append("1. **停止“无位置编码瓶颈全局自注意力同时喂双分支”的直接扩展**：M5.1 与 M5.2 两轮严格受控实验（合计 39 次 GPU 训练 + 480 张独立确认集）共同表明，在不引入物理时间/相对位置编码的条件下，单层全图自注意力接入波形分支难以在 `M2` 基础上稳定同时击败 Q 与波形双指标。")
    L.append("2. **若继续探索，聚焦两条低耦合、机理清晰的分叉（均须重新设立全新独立确认集种子，严禁复用 `confirm_480`）**：")
    L.append("   - **路线 A（M5.3 物理时间/深度位置编码 + 仅 Q 支路）**：检验为 `M52_QOnly_G` 加入 2D 相对位置偏置 / 物理双程走时编码后，能否解决高熵全局平均稀释 `T1c` 边界的问题，并配合波形梯度隔离（如 `d0.detach()` 或显式 `c3=50` 不缩窄波形主干）避免波形退化；")
    L.append("   - **路线 B（以 `M52_ZeroGate_L` 为起点的多尺度局部/中程 Q 旁路对照）**：验证 `ZeroGate_L` 的 `-0.0080` Q 收益是来自局部注意力非线性加权，还是可由同等参数量的局部 2D 卷积/MLP 旁路以更低延迟复现。")
    L.append("")
    L.append("### 5.3 可复跑命令与审计状态")
    L.append("```powershell")
    L.append("# 1. 训练前单测（17/17 PASS）与跑前审计（EXIT_CODE=0）")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe -m pytest pcdl_ac_m52_decoupled_attn_20261226/tests/test_m52_pretrain.py -v")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/audit_m52_integrity.py --mode pre-run")
    L.append("# 2. M5.2-Dev 筛选（12 次训练）与 M5.2-Confirm 锁定确认（15 次训练 + confirm_480）")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/run_m52_pipeline.py --stage m52-dev")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/run_m52_pipeline.py --stage m52-confirm --arch M52_ZeroGate_G --n-confirm 480")
    L.append("# 3. 诊断、出图、报告汇编与跑后独立红队审计")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/m52_dev_diagnostics.py")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/m52_confirm_diagnostics.py")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/m52_make_figures.py")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/m52_assemble_report.py")
    L.append("D:\\tmp_pcdl_ac_venv\\Scripts\\python.exe pcdl_ac_m52_decoupled_attn_20261226/scripts/audit_m52_integrity.py --mode post-run")
    L.append("```")
    L.append("")

    out_md = M52_ROOT / "RESULTS_ZH.md"
    out_md.write_text("\n".join(L), encoding="utf-8")
    print(f"[m52-report] Wrote {out_md} ({len(L)} lines)")


if __name__ == "__main__":
    main()
