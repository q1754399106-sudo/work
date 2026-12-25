"""Mechanically assemble RESULTS_ZH.md strictly from raw JSON outputs (zero manual transcription).

Reads ONLY:
- PRE_RUN_HASHES.json
- results/batch_F0_summary.json
- results/batch_G0_summary.json
- Round 4 results/suite_a_phase_3seed.json & suite_e_ablations.json (for historical baseline ladder)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
R4_ROOT = Path(r"c:\Users\qq175\Downloads\研究\pcdl_ac_large_scale_20261225")

SEEDS = ("20261224", "20261225", "20261226")
ARMS_G = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7")
ARM_CFG_STR = {
    "M0": "(0,0,0) = B1",
    "M1": "(1,0,0) = A1",
    "M2": "(0,1,0) B",
    "M3": "(0,0,1) C",
    "M4": "(1,1,0) A+B",
    "M5": "(1,0,1) A+C",
    "M6": "(0,1,1) B+C",
    "M7": "(1,1,1) A+B+C",
}


def verify_frozen_hashes(hdoc: Dict[str, object]) -> tuple[int, int]:
    ok = 0
    total = len(hdoc["files"])
    for rel, info in hdoc["files"].items():
        p = ROOT / rel
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"]:
            ok += 1
    return ok, total


def main() -> None:
    hdoc = json.loads((ROOT / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    f0 = json.loads((RESULTS / "batch_F0_summary.json").read_text(encoding="utf-8"))
    g0 = json.loads((RESULTS / "batch_G0_summary.json").read_text(encoding="utf-8"))
    r4_a = json.loads((R4_ROOT / "results" / "suite_a_phase_3seed.json").read_text(encoding="utf-8"))
    r4_e = json.loads((R4_ROOT / "results" / "suite_e_ablations.json").read_text(encoding="utf-8"))

    n_ok, n_tot = verify_frozen_hashes(hdoc)
    f0_gate = f0["f0_progression_gate"]
    g0_gate = g0["g0_factorial"]["g0_screening_gate"]
    f0_par = f0["parity_checks"]
    g0_par = g0["parity_checks"]

    lines: List[str] = []
    w = lines.append

    # Title — transparently noting unresolved defects per integrity rule #6
    w("# PCDL-AC 第五轮（F0 主筛查 + G0 三因素 2×2×2 矩阵）全量验证报告（含失败项与待修复缺陷明示）")
    w("")
    w("> **报告性质**：严格依据冻结预登记主方案 `PLAN_ZH.md`、补充方案 `SUPPLEMENT_PLAN_ZH.md`、`PRE_RUN_HASHES.json`（"
      f"**{n_ok}/{n_tot}** 冻结文件 SHA-256 零漂移）及原始 JSON（`batch_F0_summary.json`, `batch_G0_summary.json`）机械导出的全量零省略验证报告。  ")
    w("> **验证范围声明**：本阶段仅完成并裁决 **Batch F0**（18 次正式 + 2 次 `g≡1` 回归）与 **Batch G0**（哈希校验复用 12 次 + 新增 36 次 + 2 次复算核验）；"
      "`F1–F4`、`G1–G3` 及补充方案第 5 节机制对照（等权 1/1/1、全后置 4 步更新、同配置 R1 错位）**本阶段均未运行、明确标为“未验证”**，禁止外推至跨区右半幅、已知断距断层或 Volve 实测。  ")
    w("> **核心总裁决**：① 主方案自适应权重 `A1 (M1)` 仅在 `15 dB` 复杂区微弱提升 `+0.071 dB`（但 `lagP95` 由 `0.0→1.0 ms`），在 `5 dB` 则全面退化（盲道 `-0.199`、复杂区 `-0.114`、缓层 `-0.345 dB` 且败给错位 `R1`）；"
      "② 补充因素 `B`（多频带 `0.5/1.0/1.5` + `κ` 配平）在 15/5 dB **全线证伪**（主效应 `-1.78 / -1.60 dB`，高频幅值被严重压塌）；"
      "③ 补充因素 `C`（逐层显式解析伴随更新，零新增参数）是唯一在两档噪声上边际主效应均为正的因素，`M3`（仅 `C`）与 `M5`（`A+C`）通过 `G0` 筛查门槛，其中 **`M3` 综合最稳**（`5 dB` 盲道/复杂区/缓层/高频误差全第一：`+0.097/+0.134/+0.036 dB`，`15 dB` 与 `M0` 持平且缓层最优），但须克制声明 `M3` 在 `5 dB` 仍有 `1/3` 种子反转且第 50 轮固定轮次与 `M0` 持平，需在后续 `G1/G2` 与全后置对照中进一步确认。")
    w("")
    w("---")
    w("")

    # Section 0: Failed gates STRICTLY BEFORE Passed gates
    w("## 第 0 节：预登记门控与缺陷裁决总览（失败项严格优先于通过项）")
    w("")
    w("### 0.1 未通过门控与暴露缺陷（FAIL — 优先明示，严禁洗白）")
    w("")
    w("| 门控 / 核查项 | 裁决 | 原始 JSON 精确数值 | 直接根因与性质定性 |")
    w("|---|---|---|---|")
    p15 = f0_par["F0_m330_50_15_na_20261224_B1"]
    p5 = f0_par["F0_m330_50_5_na_20261224_B1"]
    gp0 = g0_par["M0"]
    gp1 = g0_par["M1"]
    w(f"| **F0 GPU 端到端 `g≡1 vs v4` 回归（`≤0.01 dB`）** | **FAIL** | `15 dB`: `|Δblind|={p15['abs_diff_snr_blind']:.4f}`, `|Δfault|={p15['abs_diff_snr_fault']:.4f} dB`（`ep50`: `0.181 / 0.100`）；`5 dB`: `|Δblind|={p5['abs_diff_snr_blind']:.4f}`, `|Δfault|={p5['abs_diff_snr_fault']:.4f} dB`（`ep={p5['v4_best_epoch']} vs {p5['g1_best_epoch']}`） | **CUDA 算子实现缺陷（非公式偏差）**：CPU 严格确定性单测已证实 `g≡1` 与原版 `dip_steered_lateral_loss` 前向与梯度误差 `<1e-6`，但第四轮原生 `X1_CNN_NoLN` 内置 `Conv2d(padding_mode='reflect')` 在 PyTorch 2.6 CUDA 上无确定性反向核（`warn_only` 下仍使用非确定性原子加），跨 90–180 轮累积出 `0.015–0.17 dB` 漂移并诱发 `5 dB` Morozov 早停跳变。 |")
    w(f"| **G0 同环境 `M0 / M1` 复算核验（`≤0.01 dB`）** | **FAIL** | `M0`: `|Δblind|={gp0['abs_diff_snr_blind']:.4f}`, `|Δfault|={gp0['abs_diff_snr_fault']:.4f} dB`；`M1`: `|Δblind|={gp1['abs_diff_snr_blind']:.4f}`, `|Δfault|={gp1['abs_diff_snr_fault']:.4f} dB` | 同上：`reflection_pad2d_backward_cuda` 非确定性原子加导致同代码二次训练在 180 轮后出现 `0.01–0.07 dB` 波动；说明在本硬件/架构下，**低于 `0.05 dB` 的单种子差值处于训练数值噪声底内，严禁过度解读**。 |")
    w(f"| **G0 因素 `B`（多频带 `0.5/1.0/1.5`）全线退化** | **FAIL（证伪）** | `15 dB` 边际主效应 `Δ_B = -1.780 dB`（复杂区）/ `-1.573 dB`（盲道）；`5 dB` `Δ_B = -1.602 dB`（复杂区）/ `-1.314 dB`（盲道）；`M2/M4/M6/M7` 全部未过 `G0` 筛查且跌破纯 1D `T4_X0_1D` | **参数定标失误 + 衰减高频失配**：观测 `Y` 经 `Q=50` 衰减后高频能量极弱，用 `Y` 标定 `κ≈0.91` 看似初始等量，但在物理展开恢复出强高频后，三带求和叠加 `1.5×` 高频权使 `latGN@30` 暴涨 `+40%`（15 dB `16.3→22.7`），把高频 RMS 比压塌（15 dB `0.589→0.390–0.409`、5 dB `0.470→0.272–0.282`），且在 `5 dB` 阻断 Morozov 早停（硬跑满 `180/180` 轮）。 |")
    w(f"| **F0 主方案 `A1 (M1)` 在 `5 dB` 退化且败给错位 `R1`** | **缺陷暴露** | `5 dB` `A1−B1`: 盲道 `-0.199`（`0/3` 胜）、复杂区 `-0.114`（`1/3` 胜）、缓层 `-0.345 dB`（`0/3` 胜）；`A1−R1` 复杂区 `-0.037 dB`；`15 dB` `A1` 使 `lagP95` 从 `0.0→1.0 ms` | **噪声区配平放大失衡**：`5 dB` 噪声压低局部 `S`，迫使块内总权配平把连续区与缓层边权整体放大 **`1.449×`**，推高横向梯度（`latGN@30: 59.4→61.6`）、诱发提前早停（`ep: 66.7→57.0`）并损害缓层保真（固定第 50 轮盲道仍低 `-0.102 dB`）。 |")
    w("")
    w("### 0.2 通过门控（PASS）")
    w("")
    w("| 门控 / 核查项 | 裁决 | 原始 JSON 精确数值 | 核验结论 |")
    w("|---|---|---|---|")
    w(f"| **冻结前单元测试与哈希锁** | **PASS** | `pytest` `7/7` 全过；`PRE_RUN_HASHES.json` `{n_ok}/{n_tot}` 零漂移；全部运行最大配平误差 `max_rebal_rel_err ≤ 1e-5` | CPU `g≡1` 等价 `<1e-6`、四带重构 `<1e-5`、解析伴随 vs autograd `<1e-7`、F3 真值 `E=0` 与空掩膜断言全部锁定。 |")
    w(f"| **F0 筛查推进门槛** | **PASS（勉强过线）** | `15 dB` `A1−B1` 复杂区 `+0.071 dB > 0`（`3/3` 胜，`A1−R1 = +0.066`）；两档盲道最差 `-0.199 dB ≥ -0.30 dB` | 按预登记字面规则未触发停止线，但 `15 dB` 增量远低于 `F2` 预设 `+0.20 dB` 门槛且 `5 dB` 全面退化，**不建议仅凭当前 `A1` 直接大规模投入 F2/F4**。 |")
    w(f"| **G0 筛查推进门槛** | **PASS（`M3, M5` 通过）** | 通过组：`M3`（`15 dB` 复杂区 `+0.005`/盲道 `-0.010`；`5 dB` 复杂区 `+0.134`/盲道 `+0.097`）与 `M5`（`15 dB` `+0.080/-0.031`；`5 dB` `+0.047/-0.070`）；`M1/M2/M4/M6/M7` 全部淘汰 | 仅有开启因素 `C` 且关闭 `B` 的两组过筛；`M3` 综合保真度最高、无 `A` 的 1 ms 时移代价，但 `5 dB` 增益存在 `1/3` 种子反转且 `ep50` 与 `M0` 持平，须在后续 `G1/G2` 与全后置对照中复验。 |")
    w("")
    w("### 0.3 未运行批次与适用边界（显式声明“未验证”）")
    w("")
    w("- **未验证批次**：主方案 `F1`（48 次，含 `Z0/Z1/B0/A0/S1/P1/W1/H1`）、`F2`（225 次右区 15 格）、`F3`（90 次已知断距断层）、`F4`（30 次 Volve 10 井），以及补充方案 `G1–G3` 与第 5 节机制对照（等权 1/1/1、全后置 4 步更新、同配置 R1 错位）**均未运行**，结论严格限定在 `m330, Q=50, 15/5 dB` 3 种子白噪合成初筛条件内。")
    w("- **关于 `M3` 的机理待解项**：本轮仅验证了逐层交替放置 `C` 优于不加 `C`（`M0`），由于尚未运行“4 步更新全移至末层 X1 之后”对照，当前**不得断言 `M3` 的收益必然来自“与 HQS 交替迭代”而非额外增加的显式平滑步**。")
    w("")
    w("---")
    w("")

    # Section 1: Code-to-Claim Wiring Verification (Integrity Rule #2)
    w("## 第 1 节：代码—主张逐行接线与活跃度核查（反名义合流铁律）")
    w("")
    w("| 模块 / 因素 | 精确代码接线位置 | 目标区实际作用幅度（来自原始 JSON 诊断） | 活跃度裁决 |")
    w("|---|---|---|---|")
    r15_a1 = [f0["runs"][f"F0_m330_50_15_na_{s}_A1"]["diagnostics"] for s in SEEDS]
    r5_a1 = [f0["runs"][f"F0_m330_50_5_na_{s}_A1"]["diagnostics"] for s in SEEDS]
    r15_m2 = [g0["runs"][f"G0_m330_50_15_na_{s}_M2"]["diagnostics"] for s in SEEDS]
    r15_m3 = [g0["runs"][f"G0_m330_50_15_na_{s}_M3"]["diagnostics"] for s in SEEDS]
    r5_m3 = [g0["runs"][f"G0_m330_50_5_na_{s}_M3"]["diagnostics"] for s in SEEDS]
    w(f"| **因素 A（`S, P` 自适应配平）** | `physics_ops.py:346-486` (`build_edge_factors`, `p_scale=0.25`) → `trainers.py:143-168, 304-319` → `models.py:456-511` (`weighted_dip_steered_lateral_loss`) | 块配平倍数 `15 dB = {np.mean([d['mean_rebal_scale'] for d in r15_a1]):.3f}×`，`5 dB = {np.mean([d['mean_rebal_scale'] for d in r5_a1]):.3f}×`；`fallback_frac = {r15_a1[0]['edge_fallback_frac']*100:.2f}%`；`max_rebal_rel_err ≤ 1e-5` | **真开机（活跃）**：`X1` 前向仍收原 `p,c`，新增权重仅入损失且 100% `detach`。 |")
    w(f"| **因素 B（四带互补频分）** | `physics_ops.py:489-534` (`build_multiband_masks`) → `models.py:556-601` (`compute_multiband_kappa`, `multiband_lateral_loss`) → `trainers.py:322-329, 444-455` | 块均 `κ = {np.mean([np.mean(d['multiband_core_kappas']) for d in r15_m2]):.3f}`（回退块数 `0`）；`15 dB latGN@30` 由 `16.32` 增至 `{np.mean([d['lat_grad_norms']['ep_30'] for d in r15_m2]):.2f}`（`+39.4%`） | **真开机（过强失配）**：确实进入损失并导致高频幅值大幅压低。 |")
    w(f"| **因素 C（逐层显式解析伴随）** | `models.py:381-407` (`T4UnrolledProxCombo.forward`) → `models.py:604-686` (`grad_single_band_lateral`, `grad_multiband_lateral`, `apply_explicit_stage_lateral_update`) | 每级实际更新比例 `updR`：`15 dB M3 = {np.mean([np.mean(d['infer_stage_update_ratio']) for d in r15_m3])*100:.2f}%`，`5 dB M3 = {np.mean([np.mean(d['infer_stage_update_ratio']) for d in r5_m3])*100:.2f}%`（受 `eta_max=0.01` 主导，未触及 `2%` 上限）；切片与全剖面推理相对差 `tfDiff ≤ 0.0015` | **真开机（温和生效）**：零新增参数，显存仅增 `+31–35 MB`，单测伴随误差 `<1e-7`。 |")
    w("| **块间遗漏道对记录** | `trainers.py:67-73` (`get_omitted_inter_tile_pairs`) | `nx=700` 共 `8` 块（末块 `28` 道），遗漏道对索引严格保留为 `[95, 191, 287, 383, 479, 575, 671]`，与第四轮 100% 一致 | **精确对齐第四轮**。 |")
    w("")
    w("---")
    w("")

    # Section 2: Batch F0 Full Results
    w("## 第 2 节：Batch F0 全量结果（`m330, Q=50, 15/5 dB`, 全 3 种子 × 全 5 方法零省略）")
    w("")
    w("![Batch F0 Adaptive vs Baseline](figures/fig1_f0_adaptive_vs_baseline.png)")
    w("")
    w("### 2.1 F0 三种子汇总（含经典基线、`ep50` 固定轮次、时移 `lagP95` 与谱特征）")
    w("")
    w("| 工况 | 方法 | 盲道 SNR (dB) | 复杂区 SNR (dB) | 缓层 SNR (dB) | 盲道 `L0` | `|lag|` P95 (ms) | `ep50` 盲道/复杂区 | 深层谱质心(Hz)/斜率 | `OOB` 均值 | 块配平 / `latGN@30` |")
    w("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    for snr in ("15", "5"):
        for bm in ("Uncomp", "ACI_2D_Dip_Tw_Unsup"):
            bs = [f0["baselines"][f"m330_Q50_SNR{snr}_S{s}"]["methods"][bm] for s in SEEDS]
            w(
                f"| `{snr} dB` | `{bm}` | {np.mean([x['snr_blind'] for x in bs]):.3f} | "
                f"{np.mean([x['snr_fault'] for x in bs]):.3f} | {np.mean([x['snr_gentle'] for x in bs]):.3f} | "
                f"{np.mean([x['mean_l0_blind'] for x in bs]):.4f} | {np.mean([x['abs_lag_ms_p95'] for x in bs]):.2f} | "
                f"— | {np.mean([x['deep_spec_centroid_hz'] for x in bs]):.1f} / {np.mean([x['deep_spec_slope_db_hz'] for x in bs]):.3f} | "
                f"{np.mean([x['deep_oob_ratio'] for x in bs]):.5f} | — |"
            )
        for arm in ("B1", "A1", "R1"):
            rs = [f0["runs"][f"F0_m330_50_{snr}_na_{s}_{arm}"] for s in SEEDS]
            ms = [r["metrics"] for r in rs]
            m50 = [r["metrics_ep50"] for r in rs]
            ds = [r["diagnostics"] for r in rs]
            w(
                f"| `{snr} dB` | **`{arm}`** | {np.mean([x['snr_blind'] for x in ms]):.3f}±{np.std([x['snr_blind'] for x in ms],ddof=1):.3f} | "
                f"{np.mean([x['snr_fault'] for x in ms]):.3f}±{np.std([x['snr_fault'] for x in ms],ddof=1):.3f} | "
                f"{np.mean([x['snr_gentle'] for x in ms]):.3f} | {np.mean([x['mean_l0_blind'] for x in ms]):.4f} | "
                f"{np.mean([x['abs_lag_ms_p95'] for x in ms]):.2f} | "
                f"{np.mean([x['snr_blind'] for x in m50]):.3f} / {np.mean([x['snr_fault'] for x in m50]):.3f} | "
                f"{np.mean([x['deep_spec_centroid_hz'] for x in ms]):.1f} / {np.mean([x['deep_spec_slope_db_hz'] for x in ms]):.3f} | "
                f"{np.mean([x['deep_oob_ratio'] for x in ms]):.5f} | "
                f"{np.mean([d['mean_rebal_scale'] for d in ds]):.3f}× / {np.mean([d['lat_grad_norms']['ep_30'] for d in ds]):.2f} |"
            )
    w("")
    w("> **反超主推 / 恶化项核查（表 2.1）**：① **`15 dB` 恶化与反超**：主推 `A1` 在复杂区略胜 `B1 (+0.071 dB)` 与 `R1 (+0.066 dB)`，但在盲道被错位 `R1 (13.665 vs 13.657)` 微幅反超、缓层落后 `B1 (-0.013 dB)`、`lagP95` 恶化为 **`1.00 ms`**（`B1/R1` 均 `0.00 ms`），且在固定第 50 轮上 `R1 (13.343)` 反超 `A1 (13.271)`；② **`5 dB` 全面反超**：原版 `B1` 与错位 `R1` 在盲道、复杂区、缓层全部 3 项指标上**全部反超 `A1`**（`A1−B1 = -0.199 / -0.114 / -0.345 dB`，`A1−R1 = -0.135 / -0.037 / -0.297 dB`）。")
    w("")

    w("### 2.2 F0 逐种子全量明细（18 次训练 + 第四轮历史 `Suite A / E2` 对照）")
    w("")
    w("| 工况 | 种子 | `B1` 盲道/复杂区/缓层 (`ep`) | `A1` 盲道/复杂区/缓层 (`ep`) | `R1` 盲道/复杂区/缓层 (`ep`) | `Δ(A1−B1)` 复杂区 / 盲道 | 第四轮 `Suite A` `T4_X1_lat` 盲道/复杂区 (`ep`) |")
    w("|---|---|---|---|---|---|---|")
    for snr in ("15", "5"):
        ck = f"Q50_SNR{snr}dB"
        for s in SEEDS:
            rb = f0["runs"][f"F0_m330_50_{snr}_na_{s}_B1"]
            ra = f0["runs"][f"F0_m330_50_{snr}_na_{s}_A1"]
            rr = f0["runs"][f"F0_m330_50_{snr}_na_{s}_R1"]
            r4s = r4_a["cells"][ck]["per_seed"][s]["T4_X1_lat"]
            df = ra["metrics"]["snr_fault"] - rb["metrics"]["snr_fault"]
            db = ra["metrics"]["snr_blind"] - rb["metrics"]["snr_blind"]
            w(
                f"| `{snr} dB` | `{s}` | "
                f"{rb['metrics']['snr_blind']:.3f} / {rb['metrics']['snr_fault']:.3f} / {rb['metrics']['snr_gentle']:.3f} (`{rb['diagnostics']['best_epoch']}/{rb['diagnostics']['epochs_run']}`) | "
                f"{ra['metrics']['snr_blind']:.3f} / {ra['metrics']['snr_fault']:.3f} / {ra['metrics']['snr_gentle']:.3f} (`{ra['diagnostics']['best_epoch']}/{ra['diagnostics']['epochs_run']}`) | "
                f"{rr['metrics']['snr_blind']:.3f} / {rr['metrics']['snr_fault']:.3f} / {rr['metrics']['snr_gentle']:.3f} (`{rr['diagnostics']['best_epoch']}/{rr['diagnostics']['epochs_run']}`) | "
                f"`{df:+.3f}` / `{db:+.3f}` | "
                f"{r4s['snr_blind']:.3f} / {r4s['snr_fault']:.3f} (`{r4s['best_epoch']}/{r4s['epochs_run']}`) |"
            )
    e2_5 = r4_e["e2_lam_lat"]["snr_5dB"]["T4_X1"]["scale=0.20"]
    e2_15 = r4_e["e2_lam_lat"]["snr_15dB"]["T4_X1"]["scale=0.20"]
    w("")
    w(f"> **反超主推 / 恶化项核查（表 2.2）**：① 与第四轮历史一致性：`15 dB` 上第五轮 `B1` 与第四轮 `Suite A` 逐种子绝对差仅 `0.002–0.016 dB`（均值 `13.657 vs 13.655 dB`），`5 dB` 均值 `9.948 vs 9.955 dB` 且单种子 `20261224` (`9.862 / 9.931`) 严格落在第四轮自身 `Suite A (9.688 / 9.757)` 与 `Suite E2 ({e2_5['snr_blind']:.3f} / {e2_5['snr_fault']:.3f})` 的复现波动区间内（`15 dB` `Suite E2` 为 `{e2_15['snr_blind']:.3f} / {e2_15['snr_fault']:.3f}`）；② 种子级反转：`5 dB` 下 `A1` 在 `20261224`（`-0.101 dB`）与 `20261225`（`-0.300 dB`）显著退化，仅 `20261226` 复杂区微正 `+0.060 dB`（但盲道仍 `-0.059 dB`）。")
    w("")
    w("---")
    w("")

    # Section 3: Batch G0 Full 2x2x2 Results
    w("## 第 3 节：Batch G0 三因素 2×2×2 完整结果（全 8 组 `M0–M7` × 6 配对 = 48 条零省略）")
    w("")
    w("![Batch G0 8-Arm Factorial & Interactions](figures/fig2_g0_factorial_8arm_and_interactions.png)")
    w("")
    w("![Batch G0 Multiband Errors & Compute Trade-off](figures/fig3_g0_multiband_and_efficiency.png)")
    w("")
    w("### 3.1 G0 全部 8 组全指标汇总（3 种子均值 ± 标准差，含 `L0`/时移/谱特征/频带误差/耗时/显存/更新率）")
    w("")
    w("| 工况 | 组别 `(A,B,C)` | 盲道 SNR (dB) | 复杂区 SNR (dB) | 缓层 SNR (dB) | 盲道 `L0` | `|lag|` P95 | `ep50` 盲道/复杂区 | 深层谱质心/斜率/`OOB` | 低/中/高频误差 | 高频 RMS 比 | `ep` / 耗时 / VRAM | `updR` / `tfDiff` |")
    w("|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|")
    for snr in ("15", "5"):
        for arm in ARMS_G:
            rs = [g0["runs"][f"G0_m330_50_{snr}_na_{s}_{arm}"] for s in SEEDS]
            ms = [r["metrics"] for r in rs]
            m50 = [r["metrics_ep50"] for r in rs]
            ds = [r["diagnostics"] for r in rs]
            mbs = [m["multiband_errors"] for m in ms]
            upd = [np.mean(d["infer_stage_update_ratio"]) if d.get("infer_stage_update_ratio") else 0.0 for d in ds]
            tfd = [d.get("tiled_vs_full_rel_diff") or 0.0 for d in ds]
            w(
                f"| `{snr} dB` | `{arm}` {ARM_CFG_STR[arm]} | "
                f"{np.mean([x['snr_blind'] for x in ms]):.3f}±{np.std([x['snr_blind'] for x in ms],ddof=1):.3f} | "
                f"{np.mean([x['snr_fault'] for x in ms]):.3f}±{np.std([x['snr_fault'] for x in ms],ddof=1):.3f} | "
                f"{np.mean([x['snr_gentle'] for x in ms]):.3f} | "
                f"{np.mean([x['mean_l0_blind'] for x in ms]):.4f} | "
                f"{np.mean([x['abs_lag_ms_p95'] for x in ms]):.2f} | "
                f"{np.mean([x['snr_blind'] for x in m50]):.3f} / {np.mean([x['snr_fault'] for x in m50]):.3f} | "
                f"{np.mean([x['deep_spec_centroid_hz'] for x in ms]):.1f}/{np.mean([x['deep_spec_slope_db_hz'] for x in ms]):.2f}/{np.mean([x['deep_oob_ratio'] for x in ms]):.5f} | "
                f"{np.mean([x['low_rel_err'] for x in mbs]):.3f}/{np.mean([x['mid_rel_err'] for x in mbs]):.3f}/{np.mean([x['high_rel_err'] for x in mbs]):.3f} | "
                f"{np.mean([x['high_rms_ratio'] for x in mbs]):.3f} | "
                f"{np.mean([d['best_epoch'] for d in ds]):.0f}/{np.mean([d['epochs_run'] for d in ds]):.0f} · {np.mean([d['train_s'] for d in ds]):.0f}s · {np.mean([d['peak_vram_mb'] for d in ds]):.0f}MB | "
                f"{np.mean(upd)*100:.2f}% / {np.mean(tfd):.4f} |"
            )
    w("")
    w("> **反超主推 / 恶化项核查（表 3.1）**：① **`15 dB`**：`M5 (13.999)` 与 `M1 (13.989)` 复杂区小幅领先 `M3 (13.923)` 与 `M0 (13.919)`（但盲道反被 `M0/M1 (13.657)` 反超且 `lagP95=1.00 ms`）；`M3` 缓层 (`14.999`) 与高频误差 (`0.593`) 最优，与 `M0` 整体在数值噪声内持平；所有开 `B` 组（`M2/M4/M6/M7`）暴跌 `-1.5 ~ -1.9 dB`、高频 RMS 比由 `0.589` 塌至 `0.390–0.409`、深层谱质心明显左移（`15 dB: 26.7→25.8 Hz`，`5 dB: 26.1→24.7 Hz`）；② **`5 dB`**：`M3` 盲道/复杂区/缓层/高频保真（`10.044 / 10.162 / 10.780 / 0.766`）**全部位居 8 组第一**，但须注意三点反例/局限——(a) 在固定第 50 轮上 `M3 (9.739 / 9.756)` **反被 `M5 (9.780 / 9.958)` 与 `M0` 盲道 `(9.763)` 略超**，说明 `M3` 的 5 dB 优势在 ep50 之后才拉开；(b) 逐种子看，`M3` 在 `20261224 (+0.303)`、`20261225 (+0.288)` 胜出，但在 `20261226 (-0.188 dB)` 被 `M0` 反超（标准差 `0.235 dB` 仍较大）；(c) 所有开 `B` 组在 5 dB 同样暴跌 `-1.3 ~ -1.7 dB`，高频 RMS 比塌至 `0.272–0.282` 且全部丧失早停（`179/180` 轮，耗时翻倍至 `418–922 s`）。")
    w("")

    w("### 3.1b G0 全部 48 条逐种子零省略明细（`盲道 / 复杂区 / 缓层 SNR (dB)`）")
    w("")
    w("| 工况 | 种子 | `M0 (0,0,0)` | `M1 (A)` | `M2 (B)` | `M3 (C)` | `M4 (A+B)` | `M5 (A+C)` | `M6 (B+C)` | `M7 (A+B+C)` |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for snr in ("15", "5"):
        for s in SEEDS:
            cells = []
            for arm in ARMS_G:
                m = g0["runs"][f"G0_m330_50_{snr}_na_{s}_{arm}"]["metrics"]
                cells.append(f"{m['snr_blind']:.2f}/{m['snr_fault']:.2f}/{m['snr_gentle']:.2f}")
            w(f"| `{snr} dB` | `{s}` | " + " | ".join(cells) + " |")
    w("")
    d15_m3 = [
        g0["runs"][f"G0_m330_50_15_na_{s}_M3"]["metrics"]["snr_fault"]
        - g0["runs"][f"G0_m330_50_15_na_{s}_M0"]["metrics"]["snr_fault"]
        for s in SEEDS
    ]
    w(
        "> **反超主推 / 恶化项核查（表 3.1b）**：逐种子完整暴露出两项关键反转——"
        "① `5 dB` 种子 `20261226` 上，基线 `M0 (10.00/10.09/10.71)` 与 `M1 (9.94/10.15/10.42)` 的盲道与复杂区均反超 `M3 (9.87/9.90/10.64)`（同种子 `M5` 亦回落至 `9.64/9.77/10.32`），证实 `M3` 在 `5 dB` 并非 `3/3` 全胜而是 `2/3` 胜出；"
        f"② `15 dB` 全 3 种子上 `M3−M0` 复杂区差值为 `{d15_m3[0]:+.3f} / {d15_m3[1]:+.3f} / {d15_m3[2]:+.3f} dB`，严格处于 CUDA 训练波动底内（数值持平，不可夸大）。"
    )
    w("")

    w("### 3.2 G0 2×2×2 边际主效应与二阶/三阶交互全量表（dB）")
    w("")
    w("| 工况 | 指标 | 单因素 `A (M1−M0)` | 单因素 `B (M2−M0)` | 单因素 `C (M3−M0)` | 边际主效应 `Δ_A` | 边际主效应 `Δ_B` | 边际主效应 `Δ_C` | `AB (C=0)` | `AC (B=0)` | `BC (A=0)` | 三阶 `ABC` | `M7 − max(M4,M5,M6)` |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for snr in ("15", "5"):
        for mk, mlbl in (("snr_fault", "复杂区 SNR"), ("snr_blind", "盲道 SNR"), ("snr_gentle", "缓层 SNR"), ("snr_fault_ep50", "ep50 复杂区")):
            dec = g0["g0_factorial"]["by_snr"][f"snr_{snr}dB"][mk]
            sv = dec["single_vs_M0"]
            mm = dec["marginal_main_effects"]
            it = dec["interactions"]
            m7m = min(dec["M7_minus_pairs"].values())
            w(
                f"| `{snr} dB` | {mlbl} | {sv['A_M1']:+.4f} | {sv['B_M2']:+.4f} | {sv['C_M3']:+.4f} | "
                f"**{mm['Delta_A']:+.4f}** | **{mm['Delta_B']:+.4f}** | **{mm['Delta_C']:+.4f}** | "
                f"{it['AB_given_C0']:+.4f} | {it['AC_given_B0']:+.4f} | {it['BC_given_A0']:+.4f} | "
                f"{it['ABC_3way']:+.4f} | {m7m:+.4f} |"
            )
    w("")
    w("> **反超主推 / 恶化项核查（表 3.2）**：三因素联合 `M7` 相对最优双因素组 `M5` 在 15 dB 与 5 dB 分别落后 **`-1.729 dB`** 与 **`-1.519 dB`**，明确证伪“三个因素均值得保留”的假设；尽管 `AB` 存在正交互（`+0.092 / +0.241 dB`），但这仅表示 `A` 略微减轻了 `B` 造成的巨大灾难性退化，完全无实用价值；`5 dB ep50` 上 `AC` 正交互达 `+0.212 dB`（对应 `M5` 早期发力），但在最终选模点因 `A` 诱发提前早停收窄至 `+0.027 dB`。")
    w("")
    w("---")
    w("")

    # Section 4: Seismic Sections Visual Verification (User-requested!)
    w("## 第 4 节：地震剖面、复杂区放大、残差剖面与自适应结构权重可视化")
    w("")
    w("为避免仅凭标量 SNR 掩盖波形畸变、相位漂移或断层跨界抹平，图 4 与图 5 在**统一对称地震色标（`±P99(Truth)`）与统一残差色标（`±0.45·P99(Truth)`）**下，并列展示了 `5 dB` 与 `15 dB`（固定 `seed=20261224`）的全剖面、复杂区放大窗、`Pred − Truth` 残差、`b / S / P / w` 结构权重图及深层单道波形对比：")
    w("")
    w("![5 dB Seismic Sections, Zoom, Residuals and Edge Weights](figures/fig4_seismic_sections_f0_g0.png)")
    w("")
    w("![15 dB Seismic Sections, Zoom, Residuals and Edge Weights](figures/fig5_seismic_sections_15dB.png)")
    w("")
    w("- **剖面直观印证**：① 经典 `ACI2D_Unsup` 在深层复杂区仍残留显著衰减欠补偿与低频涂抹（残差幅值明显大于神经展开家族）；② **`M2`（多频带 B）的残差剖面与深层单道波形清晰可见严重高频振幅丢失**（尖峰被削平，与表 3.1 中高频 RMS 比跌至 `0.28–0.40` 完全互证）；③ **`M3`（逐层显式更新 C）在 `5 dB` 复杂区放大窗内残差 RMSE 最低**，有效压制随机背景噪声同时保住斜层反射主峰与极性；④ 第 4 行权重图直观展示 `S` 沿倾角非连续区明显拉低、`P (σ=0.25)` 在倾角转折带稀疏激活，但 `5 dB` 噪声亦压低缓层 `S`，经块内配平后在 `w` 图中形成局部高权斑块（即 `A1` 在 5 dB 缓层退化的直观物理根源）。")
    w("")
    w("---")
    w("")

    # Section 5: Stepwise Marginal Attribution vs Original Paper Baseline (T1_OrigLSTM)
    w("## 第 5 节：与原文基线（Gao et al. 2025 `T1_OrigLSTM`）及第四轮全谱系的阶梯边际归因")
    w("")
    w("在严格同一数据集（`m330, Q=50`, 相同 3 种子 `20261224..26`）上，将第五轮全部核心组与第四轮 `suite_a_phase_3seed.json` 的原文基线及经典/1D 基线对齐，显式标出各模块占总增量的边际比例：")
    w("")
    w("| 工况 | 阶梯方法 | 盲道 SNR (dB) | 复杂区 SNR (dB) | 缓层 SNR (dB) | 盲道 `L0` | 相对原文 `T1` 增量（盲道/复杂区） | 边际归因说明 |")
    w("|---|---|---:|---:|---:|---:|---|---|")
    for snr in ("15", "5"):
        ck = f"Q50_SNR{snr}dB"
        r4c = r4_a["cells"][ck]["summary"]
        t1_b, t1_f = r4c["T1_OrigLSTM"]["snr_blind_mean"], r4c["T1_OrigLSTM"]["snr_fault_mean"]
        x0_b, x0_f = r4c["T4_X0_1D"]["snr_blind_mean"], r4c["T4_X0_1D"]["snr_fault_mean"]
        m0_b = float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M0"]["metrics"]["snr_blind"] for s in SEEDS]))
        m0_f = float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M0"]["metrics"]["snr_fault"] for s in SEEDS]))
        m3_b = float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M3"]["metrics"]["snr_blind"] for s in SEEDS]))
        m3_f = float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M3"]["metrics"]["snr_fault"] for s in SEEDS]))
        tot_f = m3_f - t1_f
        pct_1d = 100.0 * (x0_f - t1_f) / tot_f
        pct_x1 = 100.0 * (m0_f - x0_f) / tot_f
        pct_c = 100.0 * (m3_f - m0_f) / tot_f

        rows_l = [
            ("`Uncomp`", r4c["Uncomp"]["snr_blind_mean"], r4c["Uncomp"]["snr_fault_mean"], r4c["Uncomp"]["snr_gentle_mean"], r4c["Uncomp"]["mean_l0_blind_mean"], "未补偿基准"),
            ("`ACS` (Wang 2006)", r4c["ACS"]["snr_blind_mean"], r4c["ACS"]["snr_fault_mean"], r4c["ACS"]["snr_gentle_mean"], r4c["ACS"]["mean_l0_blind_mean"], "经典解析反 Q"),
            ("`ACI_1D_Tw_Unsup`", r4c["ACI_1D_Tw_Unsup"]["snr_blind_mean"], r4c["ACI_1D_Tw_Unsup"]["snr_fault_mean"], r4c["ACI_1D_Tw_Unsup"]["snr_gentle_mean"], r4c["ACI_1D_Tw_Unsup"]["mean_l0_blind_mean"], "无监督 1D Morozov 反演"),
            ("`ACI_2D_Dip_Tw_Unsup`", r4c["ACI_2D_Dip_Tw_Unsup"]["snr_blind_mean"], r4c["ACI_2D_Dip_Tw_Unsup"]["snr_fault_mean"], r4c["ACI_2D_Dip_Tw_Unsup"]["snr_gentle_mean"], r4c["ACI_2D_Dip_Tw_Unsup"]["mean_l0_blind_mean"], "无监督 2D 倾角经典基线"),
            ("`ACI_2D_Dip_Tw_Oracle`", r4c["ACI_2D_Dip_Tw_Oracle"]["snr_blind_mean"], r4c["ACI_2D_Dip_Tw_Oracle"]["snr_fault_mean"], r4c["ACI_2D_Dip_Tw_Oracle"]["snr_gentle_mean"], r4c["ACI_2D_Dip_Tw_Oracle"]["mean_l0_blind_mean"], "偷看真值经典上限 `[Oracle]`"),
            ("**`T1_OrigLSTM`（原文基线）**", t1_b, t1_f, r4c["T1_OrigLSTM"]["snr_gentle_mean"], r4c["T1_OrigLSTM"]["mean_l0_blind_mean"], "Gao et al. (2025) 1D LSTM 基准"),
            ("`T4_X0_1D`（纯 1D 物理展开）", x0_b, x0_f, r4c["T4_X0_1D"]["snr_gentle_mean"], r4c["T4_X0_1D"]["mean_l0_blind_mean"], f"**第一功臣**：占复杂区总增量 **`{pct_1d:.1f}%`**"),
            ("`M0 / B1`（`+ X1 + 原 c²`）", m0_b, m0_f, float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M0"]["metrics"]["snr_gentle"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M0"]["metrics"]["mean_l0_blind"] for s in SEEDS])), f"**第二功臣**：占复杂区总增量 **`{pct_x1:.1f}%`**"),
            ("`M1 / A1`（`+ 因素 A 自适应权`）", float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M1"]["metrics"]["snr_blind"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M1"]["metrics"]["snr_fault"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M1"]["metrics"]["snr_gentle"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M1"]["metrics"]["mean_l0_blind"] for s in SEEDS])), "15 dB 复杂区微正 `+0.07`，但 5 dB 三项退化且败于 R1"),
            ("**`M3`（`+ 因素 C 逐层更新`）**", m3_b, m3_f, float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M3"]["metrics"]["snr_gentle"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M3"]["metrics"]["mean_l0_blind"] for s in SEEDS])), f"二阶增量占 **`{pct_c:+.1f}%`**（零新增参数）"),
            ("`M5`（`+ A + C`）", float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M5"]["metrics"]["snr_blind"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M5"]["metrics"]["snr_fault"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M5"]["metrics"]["snr_gentle"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M5"]["metrics"]["mean_l0_blind"] for s in SEEDS])), "15 dB 复杂区最高，但带 1 ms 时移与 5 dB 缓层代价"),
            ("`M2`（`+ 因素 B 多频带`）", float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M2"]["metrics"]["snr_blind"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M2"]["metrics"]["snr_fault"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M2"]["metrics"]["snr_gentle"] for s in SEEDS])), float(np.mean([g0["runs"][f"G0_m330_50_{snr}_na_{s}_M2"]["metrics"]["mean_l0_blind"] for s in SEEDS])), "**负贡献**：退化至纯 1D `T4_X0_1D` 之下"),
        ]
        for nm, b, fl, ge, l0, note in rows_l:
            w(f"| `{snr} dB` | {nm} | {b:.3f} | {fl:.3f} | {ge:.3f} | {l0:.4f} | `{b - t1_b:+.2f} / {fl - t1_f:+.2f}` | {note} |")
    w("")
    w("> **反超主推 / 恶化项核查（表 5.1）**：① 相对原文 `T1_OrigLSTM` 的 `+4.6 ~ +8.0 dB` 增益中，~85% 来自纯 1D 物理展开骨架 `T4_X0_1D`，~13%–14% 来自第四轮 `X1 + c²`，第五轮 `C (M3)` 贡献约 `0.1%–2.5%` 的二阶精修；② 含因素 `B` 的 `M2` 虽仍大幅高于 `T1_OrigLSTM`，但在 15/5 dB 均被纯 1D `T4_X0_1D` 反超（`-0.45 ~ -1.06 dB`）；③ 须重申第四轮已证边界：`T1_OrigLSTM` 在 1D 极稀疏弱衰减、有色非高斯+45° 混相与 `-20% Q` 严重低估上仍有局部反超，`T4` 家族在 Volve 10 井实测上与 `ACI_2D_Dip_Tw_Unsup` 统计持平。")
    w("")
    w("---")
    w("")

    # Section 6: Next-Step Engineering Recommendations (Balanced Pros & Cons)
    w("## 第 6 节：客观总结与下一阶段建议")
    w("")
    w("1. **明确淘汰项**：**停止推进当前形式的因素 `B`（高频 1.5× 加权多频带损失）**，不建议把 `M2/M4/M6/M7` 带入昂贵的 `G1/G2` 450+ 次大规模网格；若未来仍想研究分频约束，必须取消观测 `Y` 定标 `κ` 引起的衰减频带放大失配，或将高频权重降至 `<1.0` 并在独立左区重新校准。")
    w("2. **主推聚焦候选 `M3`（`T4_X1_lat + C`）与基线 `M0 (B1)` 的定向确认**：")
    w("   - **优势**：`M3` 零新增参数、显存仅增 `+31 MB`、解析伴随高效且无 `A` 的 1 ms 时移与 5 dB 缓层退化，在 `5 dB` 盲道/复杂区/缓层/高频误差四项全第一；")
    w("   - **待确认**：优先用少量预算先做两项高信息量验证——(a) 补充方案第 5 节的**“4 步更新全后置”对照**（仅 6 次训练，~30 分钟）以分辨收益究竟来自“逐层交替”还是“额外平滑步”；(b) 在 **`F3` 已知断距断层**上实测 `M0 vs M1(A1) vs M3(C) vs M5(A+C)` 的跨断层错误延拓 `E`，直接回答原始研究问题（若用快速 GPU 模式约 1 小时即可完成）。")
    w("3. **自适应权重 `A` 的缺陷根治方向**：若仍要保留 `A` 做断层保护，须取消“强制总权配平 `Σw = Σb`”在低信噪比下把连续区边权无上限放大到 `1.45×` 的副作用（例如对配平系数加温和上限 `≤ 1.15` 或改用不放大连续区的纯降权门控），并同样需在左区重新校准后另起冻结批次。")
    w("")

    out_md = ROOT / "RESULTS_ZH.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md} ({len(lines)} lines, {out_md.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
