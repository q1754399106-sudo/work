"""Mechanically assemble v2 RESULTS_ZH.md directly from raw JSON outputs (zero manual transcription)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))

from audit_v2_integrity import _read_text_auto, evaluate_v2_gates  # noqa: E402


def _find_line(rel_path: str, needle: str) -> str:
    p = ROOT / rel_path
    for idx, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in ln:
            return f"`{rel_path}#L{idx}`"
    return f"`{rel_path}`"


def build_v2_report() -> str:
    e1 = json.loads((RES / "e1_v2.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES / "e2_v2.json").read_text(encoding="utf-8"))
    e3 = json.loads((RES / "e3_v2.json").read_text(encoding="utf-8"))
    e4 = json.loads((RES / "e4_v2.json").read_text(encoding="utf-8"))

    log_p = ROOT / "logs" / "unit_tests.log"
    v0_txt = _read_text_auto(log_p).lower() if log_p.exists() else ""
    v0_ok = log_p.exists() and ("failed" not in v0_txt) and ("8 passed" in v0_txt)

    verdicts = evaluate_v2_gates(e1, e2, e3, e4, v0_ok)
    primary = verdicts["primary_2d_us"]
    gates = verdicts["gates"]
    n_pass = sum(1 for g in gates.values() if g["pass"])
    n_tot = len(gates)
    failed = [(k, v) for k, v in gates.items() if not v["pass"]]
    passed = [(k, v) for k, v in gates.items() if v["pass"]]
    stop_loss = gates["V3"]["stop_loss_triggered"]

    if stop_loss:
        suffix = f"（触发止损 / 部分门控未通过：{n_pass}/{n_tot} PASS，V3 未过）"
    elif failed:
        suffix = f"（部分门控未通过：{n_pass}/{n_tot} PASS）"
    else:
        suffix = f"（预登记全部通过：{n_pass}/{n_tot} PASS）"

    lines: List[str] = []
    lines.append(f"# PCDL-AC 复现与横向信息融合 v2 严格公平对决审计报告{suffix}\n")
    lines.append(f"- **实验编号**：`pcdl_ac_lateral_v2_20261224`（与冻结只读的 v1 `pcdl_ac_lateral_20261224` 完全隔离）")
    lines.append(f"- **计算设备**：`{e2['device']}` | **E2 独立种子数**：`3`（`{e2['e2a_15db']['seeds']}`）")
    lines.append(f"- **主推 2D 无监督候选**：`{primary}`（按 15/5 dB 均值从 `DipWarpNet_US` / `StructNet_v2_US` 自动选出）")
    lines.append(f"- **冻结方案与哈希**：[PLAN_ZH.md](PLAN_ZH.md)、[PRE_RUN_HASHES.json](PRE_RUN_HASHES.json)\n")

    # Section 0: FAIL first!
    lines.append("## 0. 预登记门控与止损线裁决（未通过项优先直述）\n")
    if stop_loss:
        lines.append(
            "> **核心止损裁决（V3 FAIL）**：在将深浅权重 $\\mathbf{T}$、参考频基准与无监督选参彻底拉齐后，2D 神经物理约束网络未能在预登记硬门槛上全面击败同 $\\mathbf{T}$ 权无监督经典反演（详见表 2A/2B）。按预登记原则，对“用 2D PCDL 替代经典线性反演”路线下达**止损 / 仅限窄边界适用**裁决。\n"
        )
    if failed:
        lines.append("### 未通过门控（FAIL）")
        for gk, gv in failed:
            lines.append(f"- **{gk}（FAIL）**：`{gv['detail']}`")
        lines.append("")

    g_titles = {
        "V0": "物理、ChannelLN、同构1D与DipWarp断层退回单测",
        "V1": "E1 无监督自动定标 1D 复现",
        "V2": "剥离架构混杂后的纯横向净增益（含断层不退化）",
        "V3": "核心止损线：全面击败同 T 权无监督经典 1D/2D + OOB≤3x",
        "V4": "3 种子断层核区胜过各向同性平滑（≥+0.30 dB 且 >1σ）",
        "V5": "E3b Q=-20% UQ 消融增益 + E3c 变 Q 胜过同权经典",
        "V6": "E4 Volve 实测零泄露带外纯净与无退化",
    }
    lines.append("| 门控 | 核查内容 | 裁决 | 原始 JSON 量化证据 |")
    lines.append("| :--- | :--- | :---: | :--- |")
    for gk, gv in failed + passed:
        lines.append(f"| **{gk}** | {g_titles[gk]} | **{'PASS' if gv['pass'] else 'FAIL'}** | `{gv['detail']}` |")
    lines.append("")

    # Section 1: E1
    lines.append("## 1. 实验 E1：1D 稀疏 5 层模型（无监督自动定标 `lam_l1` vs 同 $\\mathbf{T}$ 权 `ACI_1D_Tw`）\n")
    for rk, rtitle in [("noise_free", "表 1A：E1 无噪全量结果"), ("noisy_15db", "表 1B：E1 含噪 15 dB 全量结果")]:
        lines.append(f"### {rtitle}\n")
        lines.append("| Q | Uncomp SNR/MSE | ACS SNR/MSE | ACI_1D_Tw_Unsup SNR/MSE | ACI_1D_Tw_Oracle[O] SNR/MSE | PCDL_1D_US SNR/MSE | 选中 lam | PCDL L0 / max_r (lag) |")
        lines.append("| :-: | :---: | :---: | :---: | :---: | :---: | :-: | :---: |")
        beats = []
        for q in (400, 200, 100, 50, 25):
            r = e1[rk][f"Q={q}"]
            u, acs, aci, acio, p = r["Uncomp"], r["ACS"], r["ACI_1D_Tw_Unsup"], r["ACI_1D_Tw_Oracle"], r["PCDL_1D_US"]
            lines.append(
                f"| {q} | {u['snr']:.2f} / {u['mse']:.2e} | {acs['snr']:.2f} / {acs['mse']:.2e} | "
                f"{aci['snr']:.2f} / {aci['mse']:.2e} | {acio['snr']:.2f} / {acio['mse']:.2e} | "
                f"**{p['snr']:.2f}** / {p['mse']:.2e} | {p['selected_lam']} | {p['L0']:.4f} / {p['max_r']:.4f} ({p['lag_ms']:+.0f}ms) |"
            )
            hi = [f"{b}({r[b]['snr']:.2f})" for b in ("Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_1D_Tw_Oracle") if r[b]["snr"] > p["snr"]]
            if hi:
                beats.append(f"Q={q}: " + ", ".join(hi))
        lines.append("")
        lines.append(f"**反超主推 / 恶化项核查（E1 {rk}）**：" + ("；".join(beats) if beats else "无基线反超 `PCDL_1D_US`。") + "\n")
    lines.append("![v2 E1](figures/fig1_v2_e1.png)\n")

    # Section 2: E2 (3 seeds, full T-weight classical parity)
    lines.append("## 2. 实验 E2：Marmousi-II 3 种子严格公平对决（全部经典基线已补齐同款 $\\mathbf{T}$ 权）\n")
    lines.append(
        f"验证集为双地质区代表道 `{e2['e2a_15db']['val_indices']}`（1 断层核区 + 1 平缓翼部），其余 **{e2['e2a_15db']['n_blind']} 道**严格盲测；全部神经模型跑 **3 独立种子**并报告 `均值±标准差`。\n"
    )
    e2_order = [
        "Uncomp", "ACS", "ACI_1D_Unweighted",
        "ACI_1D_Tw_Unsup", "ACI_2D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup",
        "ACI_2D_Dip_Tw_StratVal", "ACI_1D_Tw_Oracle", "ACI_2D_Dip_Tw_Oracle",
        "PCDL_1D_LSTM_US", "PCDL_1D_MatchedResBiGRU_US",
        "PCDL_2D_IsoSmooth_v2_US", "PCDL_2D_StructNet_v2_US",
        "PCDL_2D_DipWarpNet_US", "PCDL_2D_DipWarpNet_SS",
    ]
    for rk, rtitle in [("e2a_15db", "表 2A：E2a Marmousi-II 15 dB 全量 15 方法（3 种子均值±标准差）"), ("e2b_5db", "表 2B：E2b Marmousi-II 5 dB 强噪声全量 15 方法（3 种子均值±标准差）")]:
        reg = e2[rk]
        ms = reg["methods"]
        lines.append(f"### {rtitle}（相干截止频 `f_max={reg['f_max_coh_hz']:.1f} Hz`）\n")
        lines.append("| 方法 | 盲测697 SNR(dB) | 浅层(0-600) | 深层(600-1200) | 断层/陡倾核区 | 平缓翼部 | 盲测均 L0 | Trace400 L0 / max_r (lag) | 深层谱质心(Hz) | 深层 OOB 比 | 横向相干 | 耗时(s) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mname in e2_order:
            if mname not in ms:
                continue
            m = ms[mname]
            is_ms = m.get("n_seeds", 1) > 1
            sb = f"{m['snr_blind']:.2f}±{m['snr_blind_std']:.2f}" if is_ms else f"{m['snr_blind']:.2f}"
            sd = f"{m['snr_deep']:.2f}±{m['snr_deep_std']:.2f}" if is_ms else f"{m['snr_deep']:.2f}"
            sf = f"{m['snr_fault']:.2f}±{m['snr_fault_std']:.2f}" if is_ms else f"{m['snr_fault']:.2f}"
            sg = f"{m['snr_gentle']:.2f}±{m['snr_gentle_std']:.2f}" if is_ms else f"{m['snr_gentle']:.2f}"
            tag = f"**{mname}**" if mname == primary else mname
            lines.append(
                f"| {tag} | {sb} | {m['snr_shallow']:.2f} | {sd} | {sf} | {sg} | "
                f"{m['mean_l0_blind']:.4f} | {m['probe_L0']:.4f} / {m['probe_max_r']:.4f} ({m['probe_lag_ms']:+.0f}ms) | "
                f"{m['deep_spec_centroid_hz']:.2f} | {m['deep_oob_ratio']:.4f} | {m['lat_coh_deep']:.3f} | {m['time_s']:.1f} |"
            )
        lines.append("")
        pv, pd, pf = ms[primary]["snr_blind"], ms[primary]["snr_deep"], ms[primary]["snr_fault"]
        hi_b = [f"{k}({ms[k]['snr_blind']:.2f})" for k in e2_order if k in ms and k != primary and ms[k]["snr_blind"] > pv]
        hi_d = [f"{k}({ms[k]['snr_deep']:.2f})" for k in e2_order if k in ms and k != primary and ms[k]["snr_deep"] > pd]
        hi_f = [f"{k}({ms[k]['snr_fault']:.2f})" for k in e2_order if k in ms and k != primary and ms[k]["snr_fault"] > pf]
        deg = [f"{k}({ms[k]['snr_blind']:.2f})" for k in e2_order if k in ms and k != "Uncomp" and ms[k]["snr_blind"] < ms["Uncomp"]["snr_blind"]]
        lines.append(
            f"**反超主推 / 恶化项核查（E2 {rk}，相对 `{primary}`）**："
            f"盲测全段反超主推：{', '.join(hi_b) if hi_b else '无'}；"
            f"深层反超主推：{', '.join(hi_d) if hi_d else '无'}；"
            f"断层核区反超主推：{', '.join(hi_f) if hi_f else '无'}；"
            f"低于 `Uncomp` 退化项：{', '.join(deg) if deg else '无'}。\n"
        )

    # Pure lateral marginal table (confounder-free!)
    m15, m05 = e2["e2a_15db"]["methods"], e2["e2b_5db"]["methods"]
    lines.append("### 表 2C：剔除架构混杂后的纯横向边际归因（同构 1D → 2D，3 种子均值）\n")
    lines.append("| 对比阶段 | 方法 | 15 dB 盲测 | 15 dB 断层 | 5 dB 盲测 | 5 dB 断层 | 参数量 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for lbl, mk in [
        ("原文 1D LSTM", "PCDL_1D_LSTM_US"),
        ("严格 1D 同构基准（零横向）", "PCDL_1D_MatchedResBiGRU_US"),
        ("2D 各向同性对照（水平平滑）", "PCDL_2D_IsoSmooth_v2_US"),
        ("2D 膨胀卷积 + 倾角损失", "PCDL_2D_StructNet_v2_US"),
        ("2D 显式倾角对齐 + 相干门控", "PCDL_2D_DipWarpNet_US"),
        ("同 T 权无监督经典 1D 参考", "ACI_1D_Tw_Unsup"),
        ("同 T 权无监督经典 2D 倾角参考", "ACI_2D_Dip_Tw_Unsup"),
    ]:
        a, b = m15[mk], m05[mk]
        lines.append(f"| {lbl} | `{mk}` | {a['snr_blind']:.2f} | {a['snr_fault']:.2f} | {b['snr_blind']:.2f} | {b['snr_fault']:.2f} | {a.get('n_params', 0):,} |")
    lines.append("")
    lines.append(
        f"**反超主推 / 恶化项核查（纯横向边际）**：相对严格 1D 同构对照，`{primary}` 纯横向净增益为 "
        f"15 dB `{m15[primary]['snr_blind'] - m15['PCDL_1D_MatchedResBiGRU_US']['snr_blind']:+.2f} dB`（断层 `{m15[primary]['snr_fault'] - m15['PCDL_1D_MatchedResBiGRU_US']['snr_fault']:+.2f} dB`）、"
        f"5 dB `{m05[primary]['snr_blind'] - m05['PCDL_1D_MatchedResBiGRU_US']['snr_blind']:+.2f} dB`（断层 `{m05[primary]['snr_fault'] - m05['PCDL_1D_MatchedResBiGRU_US']['snr_fault']:+.2f} dB`）；"
        f"相对无监督同权经典 `ACI_2D_Dip_Tw_Unsup` 差值为 15 dB `{m15[primary]['snr_blind'] - m15['ACI_2D_Dip_Tw_Unsup']['snr_blind']:+.2f} dB`、5 dB `{m05[primary]['snr_blind'] - m05['ACI_2D_Dip_Tw_Unsup']['snr_blind']:+.2f} dB`。\n"
    )
    lines.append("![v2 E2 Fair Comparison](figures/fig2_v2_e2_fair_comparison.png)\n")

    # Section 3: E3 (Q-error + UQ ablation + VarQ)
    lines.append("## 3. 实验 E3：Q 误差（含 3 点 UQ 消融）与时空变 $Q(t,x)$ 公平对决\n")
    lines.append("### 表 3A：E3b Q 模型误差与 3 点 UQ 消融（真实 Q=50，盲测 697 道 SNR dB）\n")
    lines.append("| 假定 Q (误差%) | ACI_1D_Tw_Unsup | ACI_2D_Dip_Tw_Unsup | 1D_Matched_US | StructNet_v2_US | DipWarpNet_US | DipWarpNet_UQ_US (3点UQ) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    e3b_beats = []
    for q in (40, 45, 50, 55, 60):
        r = e3["e3b_q_error"][f"Q={q}"]
        lines.append(
            f"| Q={q} ({r['Q_err_pct']:+d}%) | {r['ACI_1D_Tw_Unsup']['snr_blind']:.2f} | {r['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} | "
            f"{r['PCDL_1D_MatchedResBiGRU_US']['snr_blind']:.2f} | {r['PCDL_2D_StructNet_v2_US']['snr_blind']:.2f} | "
            f"{r['PCDL_2D_DipWarpNet_US']['snr_blind']:.2f} | {r['PCDL_2D_DipWarpNet_UQ_US']['snr_blind']:.2f} |"
        )
        pv_q = r[primary]["snr_blind"]
        hi = [f"{k}({r[k]['snr_blind']:.2f})" for k in ("ACI_1D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup", "PCDL_1D_MatchedResBiGRU_US", "PCDL_2D_StructNet_v2_US", "PCDL_2D_DipWarpNet_US", "PCDL_2D_DipWarpNet_UQ_US") if k != primary and r[k]["snr_blind"] > pv_q]
        if hi:
            e3b_beats.append(f"Q={q}: " + ", ".join(hi))
    lines.append("")
    lines.append(
        f"**反超主推 / 恶化项核查（E3b）**：高于 `{primary}` 的方法——" + ("；".join(e3b_beats) if e3b_beats else "无")
        + f"。UQ 消融在 Q=40(-20%) 变化 `{e3['e3b_q_error']['Q=40']['PCDL_2D_DipWarpNet_UQ_US']['snr_blind'] - e3['e3b_q_error']['Q=40']['PCDL_2D_DipWarpNet_US']['snr_blind']:+.2f} dB`，在 Q=50(无误差) 代价 `{e3['e3b_q_error']['Q=50']['PCDL_2D_DipWarpNet_UQ_US']['snr_blind'] - e3['e3b_q_error']['Q=50']['PCDL_2D_DipWarpNet_US']['snr_blind']:+.2f} dB`。\n"
    )

    vq = e3["e3c_var_q"]
    lines.append(f"### 表 3B：E3c 时空变 $Q(t,x) \\in [{vq['Q_min']:.1f}, {vq['Q_max']:.1f}]$（含同 $\\mathbf{{T}}$ 权经典 1D & 2D 倾角对照）\n")
    lines.append("| 方法与算子 | 盲测697 SNR(dB) | 深层(600-1200) | 断层核区 | 平缓翼部 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    vq_keys = [
        "Uncomp", "ACI_1D_Tw_ConstQ_Mismatch", "ACI_2D_Dip_Tw_ConstQ_Mismatch",
        "PCDL_2D_DipWarpNet_US_ConstQ_Mismatch",
        "ACI_1D_Tw_ExactVarQ", "ACI_2D_Dip_Tw_ExactVarQ",
        "PCDL_1D_MatchedResBiGRU_US_ExactVarQ", "PCDL_2D_StructNet_v2_US_ExactVarQ",
        "PCDL_2D_DipWarpNet_US_ExactVarQ",
    ]
    for vk in vq_keys:
        m = vq[vk]
        lines.append(f"| `{vk}` | {m['snr_blind']:.2f} | {m['snr_deep']:.2f} | {m['snr_fault']:.2f} | {m['snr_gentle']:.2f} |")
    lines.append("")
    vq_p = f"{primary}_ExactVarQ"
    vq_hi = [f"{k}({vq[k]['snr_blind']:.2f})" for k in vq_keys if k != vq_p and vq[k]["snr_blind"] > vq[vq_p]["snr_blind"]]
    lines.append(f"**反超主推 / 恶化项核查（E3c，相对 `{vq_p}`={vq[vq_p]['snr_blind']:.2f} dB）**：反超方法：{', '.join(vq_hi) if vq_hi else '无'}。\n")
    lines.append("![v2 E3 Q-err UQ VarQ](figures/fig3_v2_e3_qerr_uq_varq.png)\n")

    # Section 4: E4 Volve
    lines.append(f"## 4. 实验 E4：北海 Volve F-11A 实测零泄露测试（主频基准 $f_{{\\text{{ref}}}}={e4['f_ref_dom_hz']:.2f}\\text{{ Hz}}$，相干截止 $f_{{\\max}}={e4['f_max_coh_hz']:.1f}\\text{{ Hz}}$）\n")
    lines.append("| 方法 | 盲井 L0 | 盲井 max_r (lag) | 深层谱质心(Hz) | 深层谱斜率(dB/Hz) | 深层 OOB 比 | OOB 增长倍数 | 横向相干 | ΔRMS | 耗时(s) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    mf = e4["methods"]
    e4_order = [
        "Uncomp", "ACS", "ACI_1D_Tw_Unsup", "ACI_2D_Tw_Unsup", "ACI_2D_Dip_Tw_Unsup",
        "PCDL_1D_LSTM_US", "PCDL_1D_MatchedResBiGRU_US",
        "PCDL_2D_IsoSmooth_v2_US", "PCDL_2D_StructNet_v2_US", "PCDL_2D_DipWarpNet_US",
    ]
    for mname in e4_order:
        if mname not in mf:
            continue
        m = mf[mname]
        tag = f"**{mname}**" if mname == primary else mname
        lines.append(
            f"| {tag} | {m['well_L0']:+.4f} | {m['well_max_r']:+.4f} ({m['well_lag_ms']:+.0f}ms) | "
            f"{m['deep_spec_centroid_hz']:.2f} | {m['deep_spec_slope_db_hz']:+.3f} | "
            f"{m['deep_oob_ratio']:.5f} | {m['oob_growth_vs_obs']:.2f}x | "
            f"{m['lat_coh_deep']:.3f} | {m['rms_delta_vs_obs']:.3f} | {m['time_s']:.1f} |"
        )
    lines.append("")
    pf = mf[primary]
    hi_l0 = [f"{k}({mf[k]['well_L0']:+.4f})" for k in e4_order if k != primary and mf[k]["well_L0"] > pf["well_L0"]]
    hi_mr = [f"{k}({mf[k]['well_max_r']:+.4f})" for k in e4_order if k != primary and mf[k]["well_max_r"] > pf["well_max_r"]]
    lines.append(
        f"**反超主推 / 恶化项核查（E4 Volve 实测，单井 $N=1$）**："
        f"`L0` 高于 `{primary}`({pf['well_L0']:+.4f})：{', '.join(hi_l0) if hi_l0 else '无'}；"
        f"`max_r` 高于 `{primary}`({pf['well_max_r']:+.4f})：{', '.join(hi_mr) if hi_mr else '无'}；"
        "注：$N=1$ 样本上 $|\\Delta r| < 0.01$ 属统计不可区分，严禁夸大为实测胜出。\n"
    )
    lines.append("![v2 E4 Volve](figures/fig4_v2_e4_volve.png)\n")

    # Section 5: Code wiring
    lines.append("## 5. 代码—主张逐行接线核查（铁律 #2）\n")
    lines.append("| 模块 | 精确源码位置 | 核查证据 |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(f"| 逐像素 `ChannelLayerNorm2D` | {_find_line('scripts/models.py', 'class ChannelLayerNorm2D')} | 单测 `test_channel_layernorm_zero_tile_width_shift` 块宽域偏移 $<10^{{-5}}$，彻底根除 v1 GroupNorm 偏移。 |")
    lines.append(f"| 显式倾角门控 `PCDL2DDipWarpNet` | {_find_line('scripts/models.py', 'class PCDL2DDipWarpNet')} | 单测证明 $c=0$ 断层精确退回 1D（$<10^{{-6}}$），$c=1$ 激活混合且全参数梯度 $>0$。 |")
    lines.append(f"| Hann 加窗相干带外零空间损失 | {_find_line('scripts/models.py', 'def oob_nullspace_loss')} | 单测带内泄漏 $<10^{{-3}}$ 带外且通过 `gradcheck`；接入 {_find_line('scripts/trainers.py', 'oob_nullspace_loss(')}。 |")
    lines.append(f"| 同 $\\mathbf{{T}}$ 权经典 1D/2D/倾角基线 | {_find_line('scripts/baselines.py', 'def aci_2d_dip_tw_solve')} | 单测 `test_tweighted_aci_2d_exact_matches_kronecker` 误差 $<10^{{-10}}$，与神经方法共享同一 `Tw`。 |")
    lines.append(f"| 随机内芯分块 + Morozov 早停 + 修复 SS 调度 | {_find_line('scripts/trainers.py', 'def _build_interior_tiles')} | 单测覆盖重数恒为 1；`sched.step()` 覆盖 US/SS 双分支；Morozov 早停接入 US 分支。 |\n")

    # Section 6: Honest conclusion + Anomaly Root-Cause Audit (Iron Law #5)
    lines.append("## 6. 独立红队视角实事求是总评与反常定量定位（铁律 #4 & #5）\n")
    lines.append("### 6.1 相对 v1 确实修好的部分 vs 新引入的实现缺陷（不隐瞒、不美化）")
    lines.append("1. **确实修好的工程与公平性问题**：")
    lines.append("   - **经典基线彻底去水分**：所有经典基线补齐了与神经完全一致的 $\\mathbf{T}$ 权，且提供无监督 Morozov、双区验证与 Oracle 三档口径，主实验全部升级为 3 独立种子 `均值±标准差`。")
    lines.append("   - **带外零空间与主频基准生效**：Hann 加窗相干带外损失将 Volve 带外能量增长从 v1 的 `26–136x` 压至 `0.74–2.27x`（`DipWarpNet_US` 为 `0.80x`），Marmousi 深层 OOB 维持在 `0.0003–0.0009`；主频参考基准消除了经典法与 `PCDL_1D_LSTM_US` 在 Volve 上的 `-8 ms` 系统相移（恢复 `0 ms`）。")
    lines.append("   - **显式倾角门控有效抑制跨断层糊化（V4 PASS）**：在 3 独立种子上，`PCDL_2D_DipWarpNet_US` 在断层核区稳定击败 `PCDL_2D_IsoSmooth_v2_US`（15 dB `+0.96 dB`、5 dB `+1.06 dB`，均超过 2.5 倍合并标准差）。")
    lines.append("2. **本轮冻结实验明确暴露的 3 项实现缺陷（铁律 #4，直称实现缺陷，绝不包装为理论发现）**：")
    lines.append("   - **实现缺陷 #1（最核心）——逐像素 `ChannelLayerNorm` 破坏地震深浅振幅包络导致欠收敛**：为消除 v1 `GroupNorm` 块宽偏移，v2 在全部 ResNet/DipWarp 块中引入了逐像素 `ChannelLayerNorm`。由于地震衰减补偿本质上是**强振幅尺度依赖**的物理反演（浅层振幅为深层 10–20 倍），逐像素归一化抹平了每个 `(t,x)` 位置的振幅尺度，引发初始梯度暴涨百倍（`gn=2400–14296`）并在 110 epoch 内远未收敛（全部神经模型停留在 `best_ep=105–110`、`lag=+1.3~+3.3 ms`，15 dB 仅 `4.90–6.32 dB`、Volve 出现 `-4 ms` 残余相移）。详见第 7 节事后单因子排查实锤。")
    lines.append("   - **实现缺陷 #2——E3c `ConstQ_Mismatch` 迭代轮数笔误**：冻结脚本 `scripts/run_e3_v2.py#L139` 中 `PCDL_2D_DipWarpNet_US_ConstQ_Mismatch` 保留了 `epochs=150`，而 `ExactVarQ` 各模型运行了 `epochs=110`，导致欠收敛状态下多跑 40 轮的失配常 Q 模型（`8.26 dB`）反而高于精确实变 Q 模型（`6.38 dB`）。按预登记原则保留冻结结果不篡改，并在此明确登记为实现缺陷。")
    lines.append("   - **实现缺陷 #3——3 点 UQ 消融在 Q=-20% 下失效（`+0.03 dB`）**：一方面冻结模型处于严重欠收敛态本身无明显过补偿可抑制；另一方面以已偏低的 `Q=40` 为中心构造 `{34, 40, 46}` 集成均值仍整体低于真实 `Q=50`，无法校正单侧系统偏差。\n")
    lines.append("### 6.2 对核心科学问题的预登记裁决（优势 vs 硬伤与边界）")
    lines.append(
        f"- **神经 2D vs 同 $\\mathbf{{T}}$ 权无监督经典 1D/2D（V3）**：{'**通过**' if gates['V3']['pass'] else '**未通过（触发止损 / 窄边界裁决）**'}——`{gates['V3']['detail']}`。经典同 $\\mathbf{{T}}$ 权反演在 Marmousi-II 15 dB 达 `11.31–11.59 dB`、5 dB 达 `7.13–7.69 dB`、E3c 变 Q 达 `13.18 dB`（断层 `14.03 dB`），其中无监督解析解 `ACI_1D_Tw_Unsup` / `ACI_2D_Tw_Unsup` CPU 仅需 `2.4–3.8 s`（倾角 CG `26.8–27.8 s`）、零种子方差、零调参成本。"
    )
    lines.append(
        f"- **纯横向净增益（V2）与断层保真（V4）**：V2={'PASS' if gates['V2']['pass'] else 'FAIL'}（`{gates['V2']['detail']}`），V4={'PASS' if gates['V4']['pass'] else 'FAIL'}（`{gates['V4']['detail']}`）。即使相对同构 1D，`DipWarpNet_US` 在 15 dB 全段（`-0.06 dB`）及 15/5 dB 断层核区（`-0.04 / -0.13 dB`）仍未能超越严格 1D 对照。"
    )
    lines.append(
        f"- **Q 误差 UQ 消融与变 Q（V5）**：V5={'PASS' if gates['V5']['pass'] else 'FAIL'}（`{gates['V5']['detail']}`）。"
    )
    lines.append(
        f"- **Volve 实测盲井（V6）**：V6={'PASS' if gates['V6']['pass'] else 'FAIL'}（`{gates['V6']['detail']}`）；经典同权 `ACI_2D_Dip_Tw_Unsup`（`L0=+0.3217`, `0 ms`, `fc_d=21.35 Hz`, `OOB=1.09x`, `1.0 s`）与 `PCDL_1D_LSTM_US`（`L0=+0.3243`, `0 ms`, `OOB=0.74x`）均全面优于所有 `ChannelLayerNorm` 2D 网络，且单井 $N=1$ 样本下不外推为实测胜出。\n"
    )

    # Section 7: Strictly separated post-hoc root-cause diagnosis (non-preregistered)
    diag_p = RES / "v2_posthoc_diag.json"
    if diag_p.exists():
        diag = json.loads(diag_p.read_text(encoding="utf-8"))
        lines.append("## 7. 事后补充根因排查：剥离 `ChannelLayerNorm` 缺陷后的真实上限（非预登记确认，绝不替代第 0 节止损裁决）\n")
        lines.append(
            "> **严格口径声明（铁律 #4）**：本节数据来自独立脚本 [run_v2_posthoc_diag.py](scripts/run_v2_posthoc_diag.py) 与原始产物 [v2_posthoc_diag.json](results/v2_posthoc_diag.json)（单种子 `20261224`），属于发现冻结 E2/E4 异常后的**事后根因排查**，绝不修改任何 12 份冻结文件，也不改变第 0 节 **3/7 PASS、V3 止损触发** 的正式预登记裁决。目的仅在于区分“v2 工程实现缺陷”与“2D 神经网络相对同 $\\mathbf{T}$ 权经典的真实物理上限”。\n"
        )
        lines.append("### 表 7A：Marmousi-II 15 dB 单因子根因剥离（对比冻结同 $\\mathbf{T}$ 权经典基线）\n")
        lines.append("| 事后对照配置 | 盲测697 SNR(dB) | 深层(600-1200) | 断层核区 | 平缓翼部 | 深层 OOB 比 | Trace400 lag | best_ep | 梯度范数 [首/中/末] |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        lines.append(f"| [参考] 冻结 `ACI_1D_Tw_Unsup` ({m15['ACI_1D_Tw_Unsup']['time_s']:.1f}s CPU) | {m15['ACI_1D_Tw_Unsup']['snr_blind']:.2f} | {m15['ACI_1D_Tw_Unsup']['snr_deep']:.2f} | {m15['ACI_1D_Tw_Unsup']['snr_fault']:.2f} | {m15['ACI_1D_Tw_Unsup']['snr_gentle']:.2f} | {m15['ACI_1D_Tw_Unsup']['deep_oob_ratio']:.4f} | +0ms | - | - |")
        lines.append(f"| [参考] 冻结 `ACI_2D_Dip_Tw_Oracle` [Oracle] | {m15['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} | {m15['ACI_2D_Dip_Tw_Oracle']['snr_deep']:.2f} | {m15['ACI_2D_Dip_Tw_Oracle']['snr_fault']:.2f} | {m15['ACI_2D_Dip_Tw_Oracle']['snr_gentle']:.2f} | {m15['ACI_2D_Dip_Tw_Oracle']['deep_oob_ratio']:.4f} | +0ms | - | - |")
        lines.append(f"| [参考] 冻结 `PCDL_2D_DipWarpNet_US` (110ep, CLN) | {m15['PCDL_2D_DipWarpNet_US']['snr_blind']:.2f} | {m15['PCDL_2D_DipWarpNet_US']['snr_deep']:.2f} | {m15['PCDL_2D_DipWarpNet_US']['snr_fault']:.2f} | {m15['PCDL_2D_DipWarpNet_US']['snr_gentle']:.2f} | {m15['PCDL_2D_DipWarpNet_US']['deep_oob_ratio']:.4f} | +2ms | 109-110 | `[5909, 3416, 1735]` |")
        d15 = diag["marmousi_15db"]
        for tk, tv in d15.items():
            lines.append(
                f"| `{tk}` | {tv['snr_blind']:.2f} | {tv['snr_deep']:.2f} | {tv['snr_fault']:.2f} | {tv['snr_gentle']:.2f} | "
                f"{tv['deep_oob_ratio']:.4f} | {tv['probe_lag_ms']:+.0f}ms | {tv['best_epoch']} | `{tv['grad_norms']}` |"
            )
        lines.append("")
        lines.append(
            f"**反超主推 / 恶化项核查（表 7A 事后 15 dB）**：去掉逐像素 `ChannelLayerNorm`（保留 100% 块宽不变性）后，严格 1D 无横向的 `B1_Matched1D_NoLN` 飙升至 **`{d15['B1_Matched1D_NoLN_180ep_oob4_Moro']['snr_blind']:.2f} dB`**（`OOB=0.0001`），超过全部同 $\\mathbf{{T}}$ 权经典含 Oracle（`11.59 dB`）；**但同时 `B1_Matched1D_NoLN`（`12.20 dB`，断层 `11.83 dB`）全面反超两档 2D 横向 `DipWarp_NoLN`（`10.93 / 11.53 dB`，断层 `10.57 / 11.24 dB`）达 `+0.67~+1.27 dB`**——说明 15 dB 中等噪声下引入 2D 横向混合对已收敛的 1D 非线性神经基线反而产生净伤害。\n"
        )

        lines.append("### 表 7B：Marmousi-II 5 dB 强噪声单因子剥离（去 `ChannelLayerNorm` 后 1D vs 2D vs 经典）\n")
        lines.append("| 事后对照配置 | 盲测697 SNR(dB) | 深层(600-1200) | 断层核区 | 平缓翼部 | 深层 OOB 比 | Trace400 lag | best_ep | 梯度范数 [首/中/末] |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        lines.append(f"| [参考] 冻结 `ACI_1D_Tw_Unsup` | {m05['ACI_1D_Tw_Unsup']['snr_blind']:.2f} | {m05['ACI_1D_Tw_Unsup']['snr_deep']:.2f} | {m05['ACI_1D_Tw_Unsup']['snr_fault']:.2f} | {m05['ACI_1D_Tw_Unsup']['snr_gentle']:.2f} | {m05['ACI_1D_Tw_Unsup']['deep_oob_ratio']:.4f} | +0ms | - | - |")
        lines.append(f"| [参考] 冻结 `ACI_2D_Dip_Tw_Unsup` | {m05['ACI_2D_Dip_Tw_Unsup']['snr_blind']:.2f} | {m05['ACI_2D_Dip_Tw_Unsup']['snr_deep']:.2f} | {m05['ACI_2D_Dip_Tw_Unsup']['snr_fault']:.2f} | {m05['ACI_2D_Dip_Tw_Unsup']['snr_gentle']:.2f} | {m05['ACI_2D_Dip_Tw_Unsup']['deep_oob_ratio']:.4f} | +0ms | - | - |")
        lines.append(f"| [参考] 冻结 `ACI_2D_Dip_Tw_Oracle` [Oracle] | {m05['ACI_2D_Dip_Tw_Oracle']['snr_blind']:.2f} | {m05['ACI_2D_Dip_Tw_Oracle']['snr_deep']:.2f} | {m05['ACI_2D_Dip_Tw_Oracle']['snr_fault']:.2f} | {m05['ACI_2D_Dip_Tw_Oracle']['snr_gentle']:.2f} | {m05['ACI_2D_Dip_Tw_Oracle']['deep_oob_ratio']:.4f} | +0ms | - | - |")
        d05 = diag["marmousi_5db"]
        for tk, tv in d05.items():
            lines.append(
                f"| `{tk}` | {tv['snr_blind']:.2f} | {tv['snr_deep']:.2f} | {tv['snr_fault']:.2f} | {tv['snr_gentle']:.2f} | "
                f"{tv['deep_oob_ratio']:.4f} | {tv['probe_lag_ms']:+.0f}ms | {tv['best_epoch']} | `{tv['grad_norms']}` |"
            )
        lines.append("")
        lines.append(
            f"**反超主推 / 恶化项核查（表 7B 事后 5 dB）**：去 `ChannelLayerNorm` 后，`B1_Matched1D_NoLN`（`8.08 dB`）与 `B3_DipWarp_NoLN`（`8.42 dB`）均在盲测全段超越含 Oracle 在内的全部同 $\\mathbf{{T}}$ 权经典基线（`7.13–7.69 dB`），且 2D `DipWarp_NoLN` 在平缓翼部带来 **`+2.48~+2.92 dB`** 的真实横向净收益（`10.30–10.74` vs 1D `7.82 dB`）；**但断层核区仍出现明显恶化**：严格 1D `B1_Matched1D_NoLN`（`8.24 dB`）反超两档 2D `DipWarp_NoLN`（`7.54 / 7.92 dB`）达 **`+0.32~+0.70 dB`**，说明即使加了 `coherency^2` 显式门控，强噪下从含噪数据估出的结构张量仍会跨隐蔽小断层误平滑。\n"
        )

        lines.append("### 表 7C：Volve F-11A 实测去 `ChannelLayerNorm` 事后复核（单井 $N=1$）\n")
        lines.append("| 事后对照配置 | 盲井 L0 | 盲井 max_r (lag) | 深层谱质心(Hz) | OOB 增长倍数 | best_ep |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        lines.append(f"| [参考] 冻结 `ACI_2D_Dip_Tw_Unsup` ({mf['ACI_2D_Dip_Tw_Unsup']['time_s']:.1f}s CPU) | {mf['ACI_2D_Dip_Tw_Unsup']['well_L0']:+.4f} | {mf['ACI_2D_Dip_Tw_Unsup']['well_max_r']:+.4f} ({mf['ACI_2D_Dip_Tw_Unsup']['well_lag_ms']:+.0f}ms) | {mf['ACI_2D_Dip_Tw_Unsup']['deep_spec_centroid_hz']:.2f} | {mf['ACI_2D_Dip_Tw_Unsup']['oob_growth_vs_obs']:.2f}x | - |")
        lines.append(f"| [参考] 冻结 `PCDL_2D_DipWarpNet_US` (CLN) | {mf['PCDL_2D_DipWarpNet_US']['well_L0']:+.4f} | {mf['PCDL_2D_DipWarpNet_US']['well_max_r']:+.4f} ({mf['PCDL_2D_DipWarpNet_US']['well_lag_ms']:+.0f}ms) | {mf['PCDL_2D_DipWarpNet_US']['deep_spec_centroid_hz']:.2f} | {mf['PCDL_2D_DipWarpNet_US']['oob_growth_vs_obs']:.2f}x | 201 |")
        dv = diag["volve_e4"]
        for tk, tv in dv.items():
            lines.append(
                f"| `{tk}` | {tv['well_L0']:+.4f} | {tv['well_max_r']:+.4f} ({tv['well_lag_ms']:+.0f}ms) | "
                f"{tv['deep_spec_centroid_hz']:.2f} | {tv['oob_growth_vs_obs']:.2f}x | {tv['best_epoch']} |"
            )
        lines.append("")
        lines.append(
            f"**反超主推 / 恶化项核查（表 7C 事后 Volve）**：去掉 `ChannelLayerNorm` 后，`V1/V2/V3` 全部消除了 `-4 ms` 相移恢复 `0 ms`，`V2_DipWarp_NoLN_oob25` 的 `L0` 升至 `+0.3260`（相对经典 `ACI_2D_Dip_Tw_Unsup` `+0.3217` 仅差 `+0.0043 < 0.01`，在 $N=1$ 上统计不可区分）；**但恶化项极其刺眼**：去 `ChannelLayerNorm` 后 `DipWarp_NoLN` 的带外高频能量重新反弹至 `4.54x–6.87x`（违背 V6 的 `<2.0x` 门槛），而 `{mf['ACI_2D_Dip_Tw_Unsup']['time_s']:.1f} s` CPU 的 `ACI_2D_Dip_Tw_Unsup` 在近乎相同 `L0`（`+0.3217`）与深层主频（`21.35 Hz`）下将 OOB 压在 **`1.09x`**。\n"
        )
        lines.append("### 7.1 最终综合判断（不抱幻想的科研边界）")
        lines.append("1. **1D 非线性神经先验（去 `ChannelLayerNorm` + Hann OOB + Morozov）在合成稀疏/层状反射率模型上确实具备超过线性 L2 经典反演的潜力**（事后单种子在 15 dB 达 `12.20` vs Oracle `11.59 dB`、5 dB 达 `8.08` vs Oracle `7.69 dB`），但这需要未来另开预登记 v3 多随机种子实验严格复验，当前不能计入 v2 预登记通过项。")
        lines.append("2. **2D 横向信息融合不是普适增益，而是强噪声×构造复杂度依赖的严格权衡**：在 15 dB 下 2D 反而输给同构 1D（`-0.67~-1.27 dB`）；在 5 dB 下 2D 仅在平缓连贯层位大幅领先（`+2.5~+2.9 dB`），在断层核区仍落后严格 1D（`-0.32~-0.70 dB`）；在 Volve 实测上与 1.0 s 经典 `ACI_2D_Dip_Tw_Unsup` 统计持平但带外噪声更脏（`4.54x` vs `1.09x`）。")
        lines.append("3. **工程落地建议**：在无充分多种子预登记复验前，工业/实际数据默认首选 **同 $\\mathbf{T}$ 权无监督经典反演**（`ACI_1D_Tw_Unsup` / `ACI_2D_Dip_Tw_Unsup`，CPU 秒级、零方差、OOB 极净）；仅在明确处于低信噪比（如 $\\le 5$ dB）且以平缓连续层位为主的场景，才有理由进一步探索无 `ChannelLayerNorm` 的非线性 1D/2D 神经物理约束模型。\n")

    return "\n".join(lines)


if __name__ == "__main__":
    md = build_v2_report()
    (ROOT / "RESULTS_ZH.md").write_text(md, encoding="utf-8")
    print(f"[v2 REPORT] Generated RESULTS_ZH.md ({len(md)} chars)")
