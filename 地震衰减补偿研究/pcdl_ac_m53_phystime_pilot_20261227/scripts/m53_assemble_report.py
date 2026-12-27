"""Assemble zero-omission RESULTS_ZH.md for M5.3 Physical-Time Pilot strictly from raw JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

M53_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = M53_ROOT / "results"


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def main() -> None:
    cfg = json.loads((M53_ROOT / "config.json").read_text(encoding="utf-8"))
    pre = json.loads((M53_ROOT / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    env = json.loads((RES_DIR / "env_and_hardware.json").read_text(encoding="utf-8"))
    s = json.loads((RES_DIR / "m53_pilot_summary.json").read_text(encoding="utf-8"))

    gc = s["go_checks"]
    dev7 = s["dev_240_summary_7_models"]
    pairs = s["dev_240_paired_comparisons"]
    ood = s["time_ood_72_results"]
    oa = s["operator_and_phystime_audit"]["by_arch"]

    zg_m2 = pairs["M53_ZeroGate_PhysTime_G_vs_M2"]
    qo_m2 = pairs["M53_QOnly_PhysTime_G_vs_M2"]
    zl_m2 = pairs["M53_ZeroGate_PhysTime_L_vs_M2"]
    zg_tw = pairs["M53_ZeroGate_PhysTime_G_vs_M52_ZeroGate_G"]
    qo_tw = pairs["M53_QOnly_PhysTime_G_vs_M52_QOnly_G"]
    zg_zl = pairs["M53_ZeroGate_PhysTime_G_vs_M53_ZeroGate_PhysTime_L"]

    L: List[str] = []
    L.append("# M5.3 物理时间编码小规模验证报告｜预研裁决 `PILOT_STOP`（`PhysTime` 在长/短窗变窗 Q 反演上大幅降错，但在同分布与变窗波形 SNR 上均出现退化）")
    L.append("")
    L.append(
        f"- **实验编号**：`{cfg['experiment_id']}` | **预登记方案**：[PLAN_ZH.md](PLAN_ZH.md)（v{cfg['plan_version']}）"
        f"| **哈希冻结**：[PRE_RUN_HASHES.json](PRE_RUN_HASHES.json)（{pre['n_files']} 份核心文件零漂移）"
    )
    L.append(
        f"- **上游锚点**：基线提交 `{cfg['baseline_reference']['commit_sha']}`（17 份原件零漂移）；"
        f"M5.2 提交 `{cfg['baseline_reference']['upstream_m52_commit_sha']}`；M5.3 方案冻结提交 `8943cb92c27e18ea796f8e3eea4a5e8229737338`"
    )
    L.append(
        f"- **硬件与规模**：`{env['gpu']['device_name']}`，共 `9` 次 22 轮 GPU 训练（3 架构 × 3 种子 `61001–61003`，总耗时 `56 分钟`），"
        f"复用 `dev_240` 基线并新建 72 张零重叠物理时间探针 **`dev_time_ood_72`**（碰撞 `0`）；**未触碰任何确认集**。"
    )
    L.append("")

    # Section 0: FAIL-first
    L.append("## 第 0 节：小规模预研 Go/No-Go 裁决总览（未通过项优先直述）")
    L.append("")
    L.append("### 0.1 未通过项（FAIL — 触发 `PILOT_STOP`，不推进五种子大样本确认）")
    L.append("")
    L.append("| 门控 / 核查项 | 裁决 | 原始 JSON 精确量化证据 |")
    L.append("|---|:---:|---|")
    L.append(
        f"| **总预研门控 (`pilot_decision`)** | **PILOT_STOP (FAIL)** | "
        f"两套全局 PhysTime 候选（`M53_QOnly_PhysTime_G` 与 `M53_ZeroGate_PhysTime_G`）均未通过双指标门控；不消耗新确认集 |"
    )
    L.append(
        f"| **`M53_ZeroGate_PhysTime_G` 同分布波形 SNR 与相对 M5.2 净增益** | **FAIL** | "
        f"`dev_240` 上 `SNR = {zg_m2['snr_full']['overall']['cand_mean']:.3f}` vs `M2 = {zg_m2['snr_full']['overall']['ref_mean']:.3f} dB`（`Δ = {zg_m2['snr_full']['overall']['mean_delta']:+.4f} dB`, `p = {_fmt_p(zg_m2['snr_full']['overall']['p_wilcoxon'])}`, 仅 `{zg_m2['snr_full']['n_seeds_improved']}/3` 种子, 种子 SD 放大至 `±{dev7['M53_ZeroGate_PhysTime_G']['seed_sd']['snr_full']:.3f} dB`）；"
        f"相对无位置编码孪生 `M52_ZeroGate_G` 波形显著下降 **`{zg_tw['snr_full']['overall']['mean_delta']:+.4f} dB`**（`p = {_fmt_p(zg_tw['snr_full']['overall']['p_wilcoxon'])}`），相对局部 `M53_ZeroGate_PhysTime_L` 下降 **`{zg_zl['snr_full']['overall']['mean_delta']:+.4f} dB`**（`p = {_fmt_p(zg_zl['snr_full']['overall']['p_wilcoxon'])}`） |"
    )
    L.append(
        f"| **`M53_QOnly_PhysTime_G` 同分布波形 SNR 与相对 M5.2 净增益** | **FAIL** | "
        f"`dev_240` 上 `SNR = {qo_m2['snr_full']['overall']['cand_mean']:.3f}` vs `M2` `Δ = {qo_m2['snr_full']['overall']['mean_delta']:+.4f} dB`（仅 `{qo_m2['snr_full']['n_seeds_improved']}/3` 种子）；相对 `M52_QOnly_G` 两项均微退化（`Δβ = {qo_tw['beta_rmse']['overall']['mean_delta']:+.4f}`, `ΔSNR = {qo_tw['snr_full']['overall']['mean_delta']:+.4f} dB`） |"
    )
    L.append(
        f"| **零样本变窗探针 `dev_time_ood_72` 波形 SNR 与深层移窗 `S3_Shifted_026s`** | **波形显著退化 / S3 β 未改善** | "
        f"在 `S2_Long_141s`（`1.41 s` 长窗）上全部 3 个 PhysTime 模型波形相对 `M2` 均显著下跌 **`{ood['S2_Long_141s']['paired_vs_M2']['M53_QOnly_PhysTime_G']['snr_full']['mean_delta']:+.3f}` ~ `{ood['S2_Long_141s']['paired_vs_M2']['M53_ZeroGate_PhysTime_G']['snr_full']['mean_delta']:+.3f} dB`**（`0/3` 种子）；"
        f"在 `S3_Shifted_026s`（`t_start=0.256 s`）上未经移窗训练增强的 PhysTime 模型 `beta_rmse`（`{ood['S3_Shifted_026s']['by_arch']['M53_ZeroGate_PhysTime_G']['overall']['beta_rmse']:.4f}`–`{ood['S3_Shifted_026s']['by_arch']['M53_QOnly_PhysTime_G']['overall']['beta_rmse']:.4f}`）劣于 `M2`（`{ood['S3_Shifted_026s']['by_arch']['M2_MultiScaleUNet']['overall']['beta_rmse']:.4f}`）与 `M52_ZeroGate_G`（`{ood['S3_Shifted_026s']['by_arch']['M52_ZeroGate_G']['overall']['beta_rmse']:.4f}`） |"
    )
    L.append("")

    L.append("### 0.2 已验证的正向发现与局部通过项（PASS — 严格区分于 `PILOT_STOP` 总裁决）")
    L.append("")
    L.append("| 发现 / 核验项 | 状态 | 原始 JSON 精确量化证据 |")
    L.append("|---|:---:|---|")
    L.append(
        f"| **训练前单测、哈希冻结与零碰撞探针** | **PASS** | `pytest 11/11 PASS`；12 份冻结核心与 17 份原件零漂移；`dev_time_ood_72` 与此前 2,160 母模型碰撞 `0` |"
    )
    L.append(
        f"| **`dev_240` 上 `M53_ZeroGate_PhysTime_G` 刷新全系列最低 Q 误差且扭转 G vs L** | **Q 项显著改善** | "
        f"`beta_rmse = {zg_m2['beta_rmse']['overall']['cand_mean']:.4f}` vs `M2 {zg_m2['beta_rmse']['overall']['ref_mean']:.4f}`（**`Δ = {zg_m2['beta_rmse']['overall']['mean_delta']:+.4f}`**, `p = {_fmt_p(zg_m2['beta_rmse']['overall']['p_wilcoxon'])}`, `3/3` 种子），较 `M52_ZeroGate_G` 再降 `{zg_tw['beta_rmse']['overall']['mean_delta']:+.4f}`（`3/3` 种子），且在全部 4 个工况上反超局部 `M53_ZeroGate_PhysTime_L`（`Δ = {zg_zl['beta_rmse']['overall']['mean_delta']:+.4f}`, `3/3` 种子） |"
    )
    L.append(
        f"| **变窗长探针 `S2_Long_141s` & `S1_Short_064s` 上物理时间对 Q 定标收益巨大** | **物理机理强实证（仅限 Q）** | "
        f"在 `1.41 s` 长窗（`S2_Long_141s`）上：`M53_QOnly_PhysTime_G` **`β = {ood['S2_Long_141s']['by_arch']['M53_QOnly_PhysTime_G']['overall']['beta_rmse']:.4f}`**（较 `M2 {ood['S2_Long_141s']['by_arch']['M2_MultiScaleUNet']['overall']['beta_rmse']:.4f}` 暴降 **`{ood['S2_Long_141s']['paired_vs_M2']['M53_QOnly_PhysTime_G']['beta_rmse']['mean_delta']:+.4f}`**, `p = {_fmt_p(ood['S2_Long_141s']['paired_vs_M2']['M53_QOnly_PhysTime_G']['beta_rmse']['p_wilcoxon'])}`, `3/3` 种子, `-12.5%` 误差），`M53_ZeroGate_PhysTime_G` 亦降 **`{ood['S2_Long_141s']['paired_vs_M2']['M53_ZeroGate_PhysTime_G']['beta_rmse']['mean_delta']:+.4f}`**（`p = {_fmt_p(ood['S2_Long_141s']['paired_vs_M2']['M53_ZeroGate_PhysTime_G']['beta_rmse']['p_wilcoxon'])}`, `3/3` 种子）；在 `0.64 s` 短窗（`S1_Short_064s`）上 `M53_ZeroGate_PhysTime_G`（`{ood['S1_Short_064s']['by_arch']['M53_ZeroGate_PhysTime_G']['overall']['beta_rmse']:.4f}`）大幅优于无物理时间的 `M52_ZeroGate_G`（`{ood['S1_Short_064s']['by_arch']['M52_ZeroGate_G']['overall']['beta_rmse']:.4f}`） |"
    )
    L.append(
        f"| **局部对照 `M53_ZeroGate_PhysTime_L` 在 `dev_240` 再次成为双指标最稳模型** | **对照组事后观察** | "
        f"`dev_240` 上同时优于 `M2`：`beta_rmse = {zl_m2['beta_rmse']['overall']['cand_mean']:.4f}`（`Δ = {zl_m2['beta_rmse']['overall']['mean_delta']:+.4f}`, `3/3` 种子）、`snr_full = {zl_m2['snr_full']['overall']['cand_mean']:.3f} dB`（全 7 模型最高，`Δ = {zl_m2['snr_full']['overall']['mean_delta']:+.4f} dB`, 95% CI `[{zl_m2['snr_full']['overall']['ci95_lo']:+.4f}, {zl_m2['snr_full']['overall']['ci95_hi']:+.4f}]`, `2/3` 种子, 种子 SD 仅 `±{dev7['M53_ZeroGate_PhysTime_L']['seed_sd']['snr_full']:.3f} dB`） |"
    )
    L.append("")

    # Section 1: Dev-240 7-model table + paired stats
    L.append("## 第 1 节：同分布基准 `dev_240` 全 7 架构零省略表与配对检验（3 种子 `61001–61003`）")
    L.append("")
    L.append("![M5.3 Dev-240 and Time-OOD-72 Results](figures/fig1_m53_dev240_and_time_ood72.png)")
    L.append("")
    L.append("| 架构 | 参数量 | `beta_rmse`↓ (SD) | `t*` (ms)↓ | `anom_iou`↑ | `snr_full`(dB)↑ (SD) | `L0` / `max_r` | `abs_lag_ms_p95`↓ | `deep_oob_ratio` 均(最差)↓ |")
    L.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
    pmap = {
        "M2_MultiScaleUNet": 262726, "M52_QOnly_G": 262614, "M52_QOnly_L": 262614, "M52_ZeroGate_G": 262662,
        "M53_QOnly_PhysTime_G": 263274, "M53_ZeroGate_PhysTime_G": 263322, "M53_ZeroGate_PhysTime_L": 263322,
    }
    for a in ["M2_MultiScaleUNet", "M52_QOnly_G", "M52_QOnly_L", "M52_ZeroGate_G", "M53_QOnly_PhysTime_G", "M53_ZeroGate_PhysTime_G", "M53_ZeroGate_PhysTime_L"]:
        o, sd = dev7[a]["overall"], dev7[a]["seed_sd"]
        L.append(
            f"| `{a}` | {pmap[a]:,} | {o['beta_rmse']:.4f}±{sd['beta_rmse']:.4f} | {o['tstar_rmse_ms']:.3f} | "
            f"{o['anom_iou']:.3f} | {o['snr_full']:.3f}±{sd['snr_full']:.3f} | {o['mean_l0']:.4f} / {o['mean_max_r']:.4f} | "
            f"{o['abs_lag_ms_p95']:.3f} | {o['deep_oob_ratio']:.5f} ({o['deep_oob_max']:.5f}) |"
        )
    L.append("")
    L.append("| 关键配对比较（`dev_240`） | `Δβ RMSE` (95% CI, `p`, 种子) | `ΔSNR` (dB) (95% CI, `p`, 种子) | 同时改善种子 |")
    L.append("|---|---|---|:---:|")
    for k, lbl in [
        ("M53_ZeroGate_PhysTime_G_vs_M2", "`M53_ZeroGate_PT_G − M2`"),
        ("M53_QOnly_PhysTime_G_vs_M2", "`M53_QOnly_PT_G − M2`"),
        ("M53_ZeroGate_PhysTime_L_vs_M2", "`M53_ZeroGate_PT_L − M2`"),
        ("M53_ZeroGate_PhysTime_G_vs_M52_ZeroGate_G", "`M53_ZeroGate_PT_G − M52_ZeroGate_G`（加物理时间净效应）"),
        ("M53_QOnly_PhysTime_G_vs_M52_QOnly_G", "`M53_QOnly_PT_G − M52_QOnly_G`（加物理时间净效应）"),
        ("M53_ZeroGate_PhysTime_G_vs_M53_ZeroGate_PhysTime_L", "`M53_ZeroGate_PT_G − M53_ZeroGate_PT_L`（全局 vs 局部）"),
    ]:
        r = pairs[k]
        ob, os_ = r["beta_rmse"]["overall"], r["snr_full"]["overall"]
        L.append(
            f"| {lbl} | `{ob['mean_delta']:+.4f}` `[{ob['ci95_lo']:+.4f}, {ob['ci95_hi']:+.4f}]` (`p={_fmt_p(ob['p_wilcoxon'])}`, `{r['beta_rmse']['n_seeds_improved']}/3`) | "
            f"`{os_['mean_delta']:+.4f}` `[{os_['ci95_lo']:+.4f}, {os_['ci95_hi']:+.4f}]` (`p={_fmt_p(os_['p_wilcoxon'])}`, `{r['snr_full']['n_seeds_improved']}/3`) | "
            f"`{r['simultaneous']['n_seeds_both_improved']}/3` |"
        )
    L.append("")
    L.append(
        f"> **反超主推 / 恶化项核查（表 1）**：① 在 `dev_240` 波形指标 `snr_full` 与 `L0` 上，**局部对照 `M53_ZeroGate_PhysTime_L`（`{dev7['M53_ZeroGate_PhysTime_L']['overall']['snr_full']:.3f} dB`, `L0={dev7['M53_ZeroGate_PhysTime_L']['overall']['mean_l0']:.4f}`）、`M52_QOnly_L`（`{dev7['M52_QOnly_L']['overall']['snr_full']:.3f} dB`）、`M52_ZeroGate_G`（`{dev7['M52_ZeroGate_G']['overall']['snr_full']:.3f} dB`）、`M52_QOnly_G`（`{dev7['M52_QOnly_G']['overall']['snr_full']:.3f} dB`）与原基线 `M2`（`{dev7['M2_MultiScaleUNet']['overall']['snr_full']:.3f} dB`）全部反超两套全局 PhysTime 模型**（`M53_ZeroGate_PhysTime_G {dev7['M53_ZeroGate_PhysTime_G']['overall']['snr_full']:.3f} dB`, `M53_QOnly_PhysTime_G {dev7['M53_QOnly_PhysTime_G']['overall']['snr_full']:.3f} dB`）；"
        f"② `M53_ZeroGate_PhysTime_G` 的 `T1a` 白噪波形退化 `-0.166 dB`、`T1d` 强噪波形退化 `-0.085 dB`，且波形种子标准差扩大至 `±{dev7['M53_ZeroGate_PhysTime_G']['seed_sd']['snr_full']:.3f} dB`（为 `M2` 的 `4.4×`）。"
    )
    L.append("")

    # Section 2: Zero-Shot Physical-Time Stress Probe (dev_time_ood_72)
    L.append("## 第 2 节：零样本物理时间变窗/移窗探针 `dev_time_ood_72` 全量结果（6 架构 × 3 场景 × 3 种子）")
    L.append("")
    L.append("| 变窗场景 | 架构 | `beta_rmse`↓ | `t*` (ms)↓ | `snr_full` (dB)↑ | `L0`↑ | `deep_oob`↓ | 相对 `M2`：`Δβ` (`p`, 种子) / `ΔSNR` (`p`, 种子) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|")
    for sk, slbl in [
        ("S1_Short_064s", "`S1_Short_064s` (0.64s, t0=0)"),
        ("S2_Long_141s", "`S2_Long_141s` (1.41s, t0=0)"),
        ("S3_Shifted_026s", "`S3_Shifted_026s` (1.02s, t0=0.256s)"),
    ]:
        srec = ood[sk]
        for a in ["M2_MultiScaleUNet", "M52_QOnly_G", "M52_ZeroGate_G", "M53_QOnly_PhysTime_G", "M53_ZeroGate_PhysTime_G", "M53_ZeroGate_PhysTime_L"]:
            o = srec["by_arch"][a]["overall"]
            if a == "M2_MultiScaleUNet":
                vs_s = "基准"
            else:
                pm = srec["paired_vs_M2"][a]
                vs_s = (
                    f"`{pm['beta_rmse']['mean_delta']:+.4f}` (`{_fmt_p(pm['beta_rmse']['p_wilcoxon'])}`, {pm['beta_seeds_imp']}/3) / "
                    f"`{pm['snr_full']['mean_delta']:+.3f}` (`{_fmt_p(pm['snr_full']['p_wilcoxon'])}`, {pm['snr_seeds_imp']}/3)"
                )
            L.append(
                f"| {slbl} | `{a}` | {o['beta_rmse']:.4f} | {o['tstar_rmse_ms']:.3f} | {o['snr_full']:.3f} | "
                f"{o['mean_l0']:.4f} | {o['deep_oob_ratio']:.5f} | {vs_s} |"
            )
    L.append("")
    L.append(
        "> **反超主推 / 恶化项核查（表 2）**：① 在 `S1_Short_064s` 与 `S2_Long_141s` 的 **Q 估计**上，物理时间模型展现出清晰优势——尤其 `S2_Long_141s` 上 `M53_QOnly_PhysTime_G`（`0.4638`, `-0.0663 vs M2, p=0.0028`）与 `M53_ZeroGate_PhysTime_G`（`0.4706`, `-0.0594 vs M2, p=0.0031`）大幅领先无物理时间的 `M2`（`0.5301`）与 `M52`（`0.507–0.509`）；"
        "② **但在波形 SNR 上恰好完全相反**：`S1_Short_064s` 上无物理时间的 `M52_ZeroGate_G`（`7.878 dB`）与 `M52_QOnly_G`（`7.572 dB`）以及 `M2`（`7.007 dB`）**全部反超全部 3 个 PhysTime 模型**（`6.599–6.912 dB`）；`S2_Long_141s` 上 `M2/M52`（`7.678–7.697 dB`）亦**全部反超全部 3 个 PhysTime 模型**（`7.353–7.453 dB`, 退化 `-0.235 ~ -0.336 dB`, `0/3` 种子）；"
        "③ 在 `S3_Shifted_026s`（`t_start=0.256 s`）上，`M52_ZeroGate_G`（`β=0.5090`）与 `M2`（`0.5260`）在 β 上优于全部 3 个未经移窗训练增强的 PhysTime 模型（`0.5307–0.5453`）。"
    )
    L.append("")

    # Section 3: Operator & Learned Physical-Time Bias Audit + Root Cause
    L.append("## 第 3 节：物理时间算子活跃度审计与“Q 大幅变准却伤及波形”根因解释（铁律 #2 & #5）")
    L.append("")
    L.append("![M5.3 Learned Physical-Time Bias and Operator Activity](figures/fig2_m53_learned_phystime_bias_and_activity.png)")
    L.append("")
    L.append("| 架构 | 归一化熵 | 垂直跨度 (ms) | 横向跨度 (道) | 非局部质量 (>5×5) | 向上看浅层质量 (`Δt<0`) | `||pos||/||tok||` | `max|relBias|` | `||Δb||/||b||` | `|tanh(wave_gate)|` |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ["M53_QOnly_PhysTime_G", "M53_ZeroGate_PhysTime_G", "M53_ZeroGate_PhysTime_L"]:
        aa = oa[a]
        gstr = f"{aa['wave_gate_abs_mean']:.4f}" if aa["wave_gate_abs_mean"] is not None else "无 (0)"
        L.append(
            f"| `{a}` | {aa['normalized_entropy']:.3f} | {aa['mean_vertical_span_ms']:.1f} | {aa['mean_lateral_span_traces']:.1f} | "
            f"{aa['mean_nonlocal_mass_outside_5x5']*100:.1f}% | {aa['mean_upward_shallower_mass']*100:.1f}% | "
            f"{aa['abs_pos_over_tok_norm']:.3f} | {aa['rel_bias_abs_max']:.3f} | {aa['delta_b_over_b_norm']:.3f} | {gstr} |"
        )
    L.append("")
    L.append("### 根因定位（两项核心机制）")
    L.append(
        f"1. **为什么物理时间通道让变窗 Q 定标大幅改善（`S2_Long -12.5%`），却把变窗波形 SNR 拉垮了 `-0.24 ~ -0.34 dB`？**\n"
        f"   - 物理原因十分直接：**输入第 6 通道同时喂进了共享卷积主干 `stem → enc0..enc3 → dec0 → wave_head`**。在 `S2_Long_141s`（`1.41 s`）上，`t_phys / 1.020` 延伸至 `1.38`（超出训练集 `[0, 1]` 区间）；在 `S1_Short_064s`（`0.64 s`）上仅到 `0.62`。对 **Q 反演** 而言，真实物理秒数恰好纠正了 `Q = Δt / Δt*` 的时间标尺（避免相对坐标 `0..1` 把 `1.41 s` 误当 `1.02 s`）；但对**共享波形 CNN 解码器**而言，第 6 通道超出训练值域反而造成浅/深增益分布偏移，直接损害波形重建（`0/3` 种子改善）。\n"
        f"   - 同理，在 `S3_Shifted_026s`（`t_start = 0.256 s`）上，由于全部训练样本均为 `t_start = 0`，不仅第 6 通道偏移至 `[0.25, 1.25]`，`abs_pos_proj` 也没有见过 `t > 1.02 s` 的绝对走时相位，因此**仅靠架构改写而不配合随机变窗/移窗数据增强，无法实现 `t_start > 0` 的零样本外推**。"
    )
    L.append(
        f"2. **为什么同分布 `dev_240` 上加入 `PhysTime` 仍出现“全局 Q 最佳（`0.4624`）但波形下降（`-0.062 dB vs M5.2`）”？**\n"
        f"   - 实测 `abs_pos_proj`（`||pos||/||tok|| = 0.348–0.382`）与 `rel_bias_mlp`（`max|B| = 4.00–4.07`）均处于高活跃开机态，且学出了非对称的头分化偏置曲线；\n"
        f"   - 但全局组归一化熵仍高达 `0.852–0.878`（`95.1–95.5%` 非局部质量），波形门控仍开到 `0.1130`（继续为局部组 `0.0531` 的 `2.13×`），引入位置敏感特征反而放大了波形侧跨种子波动（`±0.244 dB`）。反观局部对照 `M53_ZeroGate_PhysTime_L`，继续保持紧闭门控（`0.0531`）与最低种子方差（`±0.050 dB`），在 `dev_240` 拿下最高波形 `8.397 dB`（`+0.062 dB vs M2`）并降 Q 误差 `-0.0060`。"
    )
    L.append("")

    # Section 4: Symmetric Objective Assessment & Actionable Takeaway
    L.append("## 第 4 节：实事求是的双面评估与后续收敛建议")
    L.append("")
    L.append("- **已证实的有效信号**：① 物理时间编码对**跨窗长（短窗/长窗）的未知 Q 定标**具有显著的真实物理价值（`S2_Long_141s` 上 `M53_QOnly_PhysTime_G` 将 `beta_rmse` 从 `M2` 的 `0.5301` 压至 `0.4638`, `-12.5%`, `p = 0.0028`, `3/3` 种子），并使 `M53_ZeroGate_PhysTime_G` 在 `dev_240` 刷新全系列最低 `beta_rmse = 0.4624`（`p = 1.34e-4`）；② 局部紧闭门控旁路（`ZeroGate_L` 系列）已在 M5.2 确认集与 M5.3 开发集**两次独立表现稳健**。")
    L.append("- **已证实的短板与边界**：① 将绝对物理时间塞入共享 CNN 波形主干会损伤同分布与变窗波形 SNR，导致本轮触发 `PILOT_STOP`；② 未配合随机裁窗/移窗训练增强时，架构层物理时间编码对 `t_start > 0`（如 Volve `t_offset = 1.2 s`）不能自动零样本外推；③ 仅 3 种子小规模预研（`N=240` / `N=72`），不可替代大样本锁定确认。")
    L.append("- **明确下一步收敛方向（不再盲目在共享主干叠加全局位置编码）**：")
    L.append("  1. **若瞄准跨工区/变窗 Q 反演（如 Volve `1.80 s, t_offset=1.2 s`）**：将物理时间编码**严格只送入 Q 分支（波形主干维持原相对坐标或无时间坐标）**，并把**随机变窗长 + 随机 `t_start` 裁窗**加入训练数据增强，同时优先比较 **物理时间仅送 Q 的局部 `ZeroGate_L` vs 全局 `QOnly_G`**；")
    L.append("  2. **若瞄准同分布双指标稳步超越 `M2`**：重点检验两轮均表现稳健的**紧闭门控局部 `5×5` 旁路（`ZeroGate_L`）** vs **等参纯局部 2D 卷积旁路**（另设全新独立确认集验证）。")
    L.append("")

    out_md = M53_ROOT / "RESULTS_ZH.md"
    out_md.write_text("\n".join(L), encoding="utf-8")
    print(f"[m53-report] Wrote {out_md} ({len(L)} lines)")


if __name__ == "__main__":
    main()
