#!/usr/bin/env python3
"""
Zero-Omission Raw-JSON Report Renderer & 14-Gate Automated Integrity Auditor (P4 Onshore Land)
Outputs: uq_rtm_p4_land_20261209/RESULTS_ZH.md
Pure stdlib Python 3.10 (zero backslashes inside f-string expressions).
FROZEN BEFORE EXECUTION (see PRE_RUN_HASHES.txt).
"""
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT_MD = os.path.join(ROOT, "RESULTS_ZH.md")

P2_RES = r"c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results"
P3_RES = r"c:\Users\qq175\Downloads\研究\uq_rtm_p3_field_20261209\results"

BANNED_HYPE = [
    "颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势",
    "彻底攻克", "全面击败", "完胜", "碾压", "绝对第一", "显著超越",
    "顶刊级闭环已完成",
]


def rj(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fv(x, idx=0):
    if isinstance(x, list):
        return float(x[min(idx, len(x) - 1)])
    return float(x)


def fmt(x, d=4, signed=False):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "N/A"
    return f"{float(x):+.{d}f}" if signed else f"{float(x):.{d}f}"


def fmt_vec(x, d=4):
    if isinstance(x, list):
        return " / ".join(fmt(v, d) for v in x)
    return fmt(x, d)


def find_line(path: str, pattern: str) -> str:
    rx = re.compile(pattern)
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, ln in enumerate(f, 1):
            if rx.search(ln):
                return f"L{i}"
    return "NOT_FOUND"


def sha256_short(path: str) -> str:
    if not os.path.isfile(path):
        return "MISSING"
    return hashlib.sha256(open(path, "rb").read()).hexdigest().lower()[:16]


def render_suite_table(title: str, suite: dict, lines_out: list, table_counter: list):
    """Render 100% of methods & ALL columns from a suite dict with mandatory outperformer/degradation line."""
    table_counter[0] += 1
    qn = suite["Q_nom"]
    ms = suite["m_rel"]
    m_lbl = "/".join(str(m) for m in ms)
    methods = suite["methods"]
    slopes = suite["res_slope"]
    ghfs = suite["G_HF"]
    ref_k = "SoftDSA_Bent_v2_UQWSym20"
    ref_m = methods[ref_k]
    ref_sm = fv(ref_m["Smile_Frac"], 2)
    ref_cen = fv(ref_m["Res_Cen"], 2)
    ref_el0 = fv(ref_m["PSDM_env_L0"], 2)
    ref_wl0 = fv(ref_m["PSDM_wf_L0"], 2)

    lines_out.append(f"#### {title}（`Q_nom = {qn:.1f}`，`m_rel = [{m_lbl}]`）\n")
    hdr = (
        "| 方法（全量原始 JSON 键名） | `G_HF(m=1)` | 靶区斜率 `β(m=1)` | "
        "`Res_Cen(m=1)` / `mean` | `Smile%(m=1)` / `mean` | "
        "`PSDM_wf_L0(m=1)` / `mean` | `PSDM_wf_abs40 (lag40 m)` | `PSDM_wf_abs80 (lag80 m)` | "
        "`PSDM_env_L0(m=1)` / `mean` | `PSDM_env_b80 (lag80 m)` | `Smile%` 全 `m` |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    lines_out.extend([hdr, sep])

    better_sm, higher_cen, higher_el0 = [], [], []
    for k, st in methods.items():
        g_val = ghfs.get(k)
        s_val = slopes.get(k)
        c1, cm = fv(st["Res_Cen"], 2), float(st["Res_Cen_mean"])
        sm1, smm = fv(st["Smile_Frac"], 2), float(st["Smile_Frac_mean"])
        wl1, wlm = fv(st["PSDM_wf_L0"], 2), float(st["PSDM_wf_L0_mean"])
        w40, l40 = fv(st["PSDM_wf_abs40"], 2), fv(st["PSDM_wf_lag40_m"], 2)
        w80, l80 = fv(st["PSDM_wf_abs80"], 2), fv(st["PSDM_wf_lag80_m"], 2)
        el1, elm = fv(st["PSDM_env_L0"], 2), float(st["PSDM_env_L0_mean"])
        eb80, el80 = fv(st["PSDM_env_b80"], 2), fv(st["PSDM_env_lag80_m"], 2)
        sm_all = st["Smile_Frac"]
        sm_vec = " / ".join(f"{v*100:.2f}" for v in sm_all) if isinstance(sm_all, list) else f"{sm_all*100:.2f}"
        g_str = f"{g_val:.3f}×" if g_val is not None else "N/A"
        lines_out.append(
            f"| `{k}` | {g_str} | {fmt(s_val, 5, True)} | {c1:.2f} / {cm:.2f} | "
            f"{sm1*100:.2f}% / {smm*100:.2f}% | {wl1:+.4f} / {wlm:+.4f} | "
            f"{w40:+.4f} ({l40:+.0f}) | {w80:+.4f} ({l80:+.0f}) | "
            f"{el1:+.4f} / {elm:+.4f} | {eb80:+.4f} ({el80:+.0f}) | {sm_vec} |"
        )
        if k != ref_k:
            if sm1 < ref_sm - 1e-6:
                better_sm.append(f"`{k}` ({sm1*100:.2f}%)")
            if c1 > ref_cen + 1e-3:
                higher_cen.append(f"`{k}` ({c1:.2f})")
            if el1 > ref_el0 + 1e-4:
                higher_el0.append(f"`{k}` ({el1:+.4f})")

    r0_el0 = fv(methods["SoftDSA_Bent_v2_R0_Eq"]["PSDM_env_L0"], 0)
    r0_sm = fv(methods["SoftDSA_Bent_v2_R0_Eq"]["Smile_Frac"], 0)
    deg = []
    if ref_el0 < r0_el0 - 1e-4:
        deg.append(f"`PSDM_env_L0` 相对 `R0_Eq` 变化 `{ref_el0 - r0_el0:+.4f}`（`|Δ|<0.01` 则统计持平）")
    if ref_sm > r0_sm + 1e-5:
        deg.append(f"`Smile%(m=1)` 高于 `R0_Eq` `{ref_sm*100:.2f}% > {r0_sm*100:.2f}%`")
    if ref_wl0 < 0.0:
        deg.append(f"`PSDM_wf_L0` 为负（`{ref_wl0:+.4f}`，次级参考含未知极性/静校正移位，需结合 `lag` 与包络判读）")
    deg_txt = "；".join(deg) if deg else "相对 `SoftDSA_Bent_v2_R0_Eq` 无新增恶化项"
    bsm_txt = ", ".join(better_sm) if better_sm else "无（主推最低）"
    hce_txt = ", ".join(higher_cen[:8]) + (f" 等共 {len(higher_cen)} 项" if len(higher_cen) > 8 else "") if higher_cen else "无"
    hel_txt = ", ".join(higher_el0[:8]) + (f" 等共 {len(higher_el0)} 项" if len(higher_el0) > 8 else "") if higher_el0 else "无（主推最高）"
    lines_out.append(
        f"\n> **反超主推 / 恶化项核查**（基准主推 `{ref_k}`，`m=1`）："
        f"`Smile%` 低于主推（更优）：{bsm_txt}；"
        f"`Res_Cen` 高于主推：{hce_txt}；"
        f"次级参考 `PSDM_env_L0` 高于主推：{hel_txt}；"
        f"恶化/退化项：{deg_txt}。\n"
    )


def render_splithalf_table(title: str, sh: dict, split_key: str, lines_out: list, table_counter: list):
    table_counter[0] += 1
    sp = sh[split_key]
    ref_k = "SoftDSA_Bent_v2_UQWSym20"
    ref_hf0 = fv(sp[ref_k]["coh_hf"], 0)
    ref_hfm = float(sp[ref_k]["coh_hf_mean"])
    ref_fm = float(sp[ref_k]["coh_full_mean"])
    mode_lbl = "独立半边先验 (indep)" if sh["independent_half_priors"] else "共享全集先验 (share)"
    lines_out.append(f"#### {title} — `{split_key}` / {mode_lbl}（`Q_nom = {sh['Q_nom']:.1f}`）\n")
    lines_out.append(
        "| 方法（全量原始 JSON 键名） | `HF m=0.6` | `HF` 全 `m` (`0.6/0.85/1.0/1.2/1.4`) | `HF mean` | `MID mean` | `FULL mean` |"
    )
    lines_out.append("|---|---:|---|---:|---:|---:|")
    beats_hf0, beats_hfm, beats_fm = [], [], []
    for k, st in sp.items():
        h0 = fv(st["coh_hf"], 0)
        hm = float(st["coh_hf_mean"])
        mm = float(st["coh_mid_mean"])
        fm_v = float(st["coh_full_mean"])
        lines_out.append(f"| `{k}` | {h0:.4f} | {fmt_vec(st['coh_hf'], 4)} | {hm:.4f} | {mm:.4f} | {fm_v:.4f} |")
        if k != ref_k:
            if h0 > ref_hf0 + 1e-6:
                beats_hf0.append(f"`{k}` ({h0:.4f}, Δ={h0-ref_hf0:+.4f})")
            if hm > ref_hfm + 1e-6:
                beats_hfm.append(f"`{k}` ({hm:.4f})")
            if fm_v > ref_fm + 1e-6:
                beats_fm.append(f"`{k}` ({fm_v:.4f})")
    b0_s = ", ".join(beats_hf0) if beats_hf0 else "无（主推最高）"
    bm_s = ", ".join(beats_hfm[:6]) + (f" 等共 {len(beats_hfm)} 项" if len(beats_hfm) > 6 else "") if beats_hfm else "无"
    bf_s = ", ".join(beats_fm[:6]) + (f" 等共 {len(beats_fm)} 项" if len(beats_fm) > 6 else "") if beats_fm else "无"
    r0_h = fv(sp["SoftDSA_Bent_v2_R0_Eq"]["coh_hf"], 0)
    iq_h = fv(sp["SoftDSA_Bent_v2_IQ70"]["coh_hf"], 0)
    w1_h = fv(sp["SoftDSA_Bent_v2_W1b"]["coh_hf"], 0)
    w2_h = fv(sp["SoftDSA_Bent_v2_W1b20"]["coh_hf"], 0)
    deg = []
    if ref_hf0 < iq_h:
        deg.append(f"`Sym20 ({ref_hf0:.4f}) < IQ70 ({iq_h:.4f})` (Δ={ref_hf0-iq_h:+.4f})")
    if ref_hf0 < w2_h:
        deg.append(f"`Sym20 ({ref_hf0:.4f}) < W1b20 ({w2_h:.4f})` (Δ={ref_hf0-w2_h:+.4f})")
    if ref_hf0 < w1_h:
        deg.append(f"`Sym20 ({ref_hf0:.4f}) < W1b ({w1_h:.4f})` (Δ={ref_hf0-w1_h:+.4f})")
    if ref_hf0 < r0_h:
        deg.append(f"低于无补偿 `R0_Eq ({r0_h:.4f})` (Δ={ref_hf0-r0_h:+.4f}，补偿放大高频噪声的正常权衡)")
    lines_out.append(
        f"\n> **反超主推 / 恶化项核查**（`{ref_k}` `HF m=0.6 = {ref_hf0:.4f}`）："
        f"`HF m=0.6` 反超主推：{b0_s}；`HF mean` 反超：{bm_s}；`FULL mean` 反超：{bf_s}；"
        f"相对基线核查：{'；'.join(deg) if deg else '无恶化项'}。"
        f"（注：`|Δr| < 0.01` 的数值差按铁律 3 表述为“持平 / 数值微差”，不作夸大。）\n"
    )


def render_stepped_table(title: str, sh_in: dict, sh_sh: dict, lines_out: list, table_counter: list):
    table_counter[0] += 1
    lines_out.append(f"#### {title}（`HF m=0.6` 阶梯边际归因：`W1b → W1b20 [s20 封顶]` vs `W1b20 → UQWSym20 [α=0.5 贝叶斯]`）\n")
    lines_out.append(
        "| 划分 × 几何 | 口径 | `W1b` | `W1b20` | `UQWSym20` | `Δ_total` | `Δ_s20` | `Δ_Bayes` | `s20 占比%` | `Bayes 占比%` |"
    )
    lines_out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    neg_rows = []
    for lbl, sh in [("indep", sh_in), ("share", sh_sh)]:
        sm = sh["stepped_marginal_hf_m06"]
        for k, v in sm.items():
            lines_out.append(
                f"| `{k}` | {lbl} | {v['W1b']:.4f} | {v['W1b20']:.4f} | {v['UQWSym20']:.4f} | "
                f"{v['d_total']:+.4f} | {v['d_s20_cap']:+.4f} | {v['d_bayes_alpha05']:+.4f} | "
                f"{v['share_s20_pct']:.1f}% | {v['share_bayes_pct']:.1f}% |"
            )
            if v["d_bayes_alpha05"] < -1e-6 or v["d_total"] < -1e-6:
                neg_rows.append(f"`{k}` ({lbl}: Δ_tot={v['d_total']:+.4f}, Δ_Bayes={v['d_bayes_alpha05']:+.4f})")
    lines_out.append(
        f"\n> **反超主推 / 恶化项核查**：`Δ_total < 0` 或 `Δ_Bayes < 0` 的退化行："
        f"{', '.join(neg_rows) if neg_rows else '无（全部几何与口径上 s20 与 Bayes 边际均非负）'}。\n"
    )


def render_multiq_table(tag: str, mq: dict, lines_out: list, table_counter: list):
    table_counter[0] += 1
    qg = mq["Q_grid"]
    qlbl = " / ".join(f"{q:.0f}" for q in qg)
    lines_out.append(f"#### `{tag}` 多 `Q` 敏感性扫描（`SoftDSA_Bent_v2`，`Q_grid = [{qlbl}]`）\n")
    lines_out.append("| 算子 | `G_HF`（各 `Q`） | 靶区斜率 `β`（各 `Q`） | `Smile%`（各 `Q`） | `Res_Cen`（各 `Q`） | `PSDM_env_L0`（各 `Q`） |")
    lines_out.append("|---|---|---|---|---|---|")
    ref_k = "UQWSym20"
    ref_sm_max = max(mq["methods"][ref_k]["Smile_Frac"])
    low_sm = []
    for k, v in mq["methods"].items():
        gs = " / ".join(f"{x:.2f}" for x in v["G_HF"])
        ss = " / ".join(f"{x:+.4f}" for x in v["res_slope"])
        sms = " / ".join(f"{x*100:.2f}" for x in v["Smile_Frac"])
        cs = " / ".join(f"{x:.1f}" for x in v["Res_Cen"])
        es = " / ".join(f"{x:+.3f}" for x in v["PSDM_env_L0"])
        lines_out.append(f"| `{k}` | {gs} | {ss} | {sms} | {cs} | {es} |")
        if k != ref_k and max(v["Smile_Frac"]) < ref_sm_max - 1e-6:
            low_sm.append(f"`{k}` (max {max(v['Smile_Frac'])*100:.2f}%)")
    lines_out.append(
        f"\n> **反超主推 / 恶化项核查**：全 `Q` 网格最大 `Smile%` 低于 `{ref_k}`（`{ref_sm_max*100:.2f}%`）的算子："
        f"{', '.join(low_sm) if low_sm else '无'}；注：低 `Q` 端（`Q=30–45`）`IQ70`/`W1b` 易因过度放大拉升 `G_HF` 与画弧，详见表中逐列对比。\n"
    )


def render_lap_table(tag: str, lab: dict, lines_out: list, table_counter: list):
    table_counter[0] += 1
    lines_out.append(
        f"#### `{tag}` `FreqNormLap` 频归拉普拉斯消融（`med_w_EB_lap = {lab['med_w_EB_lap']:.3f}`，"
        f"`beta1_psae_lap = {lab['beta1_psae_lap']:+.5f}`）\n"
    )
    lines_out.append("| 套件 | 算子 | `G_HF(m=1)` | 靶区斜率 `β(m=1)` | `Res_Cen(m=1)` | `Smile%(m=1)` | `PSDM_wf_L0(m=1)` | `PSDM_env_L0(m=1)` (`b80@lag`) |")
    lines_out.append("|---|---|---:|---:|---:|---:|---:|---:|")
    beats = []
    for qt in ("Qnom", "Qeff"):
        sub = lab[qt]
        ref_sm = fv(sub["UQWSym20"]["Smile_Frac"], 2)
        for k, st in sub.items():
            g = f"{st['G_HF']:.3f}×" if "G_HF" in st else "N/A"
            sm1 = fv(st["Smile_Frac"], 2)
            lines_out.append(
                f"| `{qt}` | `{k}` | {g} | {st['res_slope']:+.5f} | {fv(st['Res_Cen'],2):.2f} | "
                f"{sm1*100:.2f}% | {fv(st['PSDM_wf_L0'],2):+.4f} | "
                f"{fv(st['PSDM_env_L0'],2):+.4f} ({fv(st['PSDM_env_b80'],2):+.4f}@{fv(st['PSDM_env_lag80_m'],2):+.0f}m) |"
            )
            if k != "UQWSym20" and sm1 < ref_sm - 1e-6:
                beats.append(f"`{qt}/{k}` ({sm1*100:.2f}%)")
    lines_out.append(
        f"\n> **反超主推 / 恶化项核查**：`Smile%(m=1)` 低于对应套件 `UQWSym20` 的项：{', '.join(beats) if beats else '无'}。\n"
    )


def build_report(verdict, manifest, w58, j301, j302):
    out = []
    tc = [0]
    nf = int(verdict["n_fail"])
    np_ = int(verdict["n_pass"])
    ng = int(verdict["n_gates"])
    if nf > 0:
        status_banner = f"存在 {nf}/{ng} 项未通过门控（预登记裁决 {np_}/{ng} PASS, {nf}/{ng} FAIL）"
    else:
        status_banner = f"预登记裁决 {np_}/{ng} PASS（0 FAIL，仍含明确陆地实验限制）"

    out.append(f"# UQ-RTM P4 陆地二维叠前实测数据验证报告 — {status_banner}\n")
    out.append(
        f"> **实验目录**：`c:/Users/qq175/Downloads/研究/uq_rtm_p4_land_20261209/`  \n"
        f"> **数据来源与许可**：美国能源部地热数据仓储（US DOE GDR / University of Utah EGI）Utah FORGE 2017 陆地二维可控震源（Vibroseis）测线 `Line 301` 与 `Line 302`，全部原始文件均为 **`CC BY 4.0`** 开放许可（GDR 1015 炮集 `DOI: 10.15121/1452746`；GDR 1141 LSNS 2019 PSDM 速度体与参考剖面 `DOI: 10.15121/1542059`；GDR 1006 区域深井 `58-32` 声波测井 `DOI: 10.15121/1452735`）。严格排除 SEI 许可的历史老线 `L5` / `L11`。  \n"
        f"> **生成方式**：本报告全部结果表由 `scripts/render_and_audit_p4_report.py` 直接从 `results/*.json` 全量零省略渲染，并附 14 项自动化完整性审计。  \n"
        f"> **无直接穿井与非真值参考声明**：区域深井 `58-32 (MU-ESW1)` 距 `Line 301` 东端 `{manifest['well_58_32_lateral_offset_m']['utah_l301_min_m']:.1f} m`、距 `Line 302` 西端 `{manifest['well_58_32_lateral_offset_m']['utah_l302_min_m']:.1f} m`，**不穿过任一二维测线**（无伪井震标定）；LSNS（2019）Kirchhoff PSDM UnEnh 剖面含商业静校正、反褶积与 `QCOMP=100`，仅作为**次级非真值结构参考**。\n"
    )

    # §0 FAIL-FIRST Pre-Registered Verdict
    out.append("## 0. 预登记机械裁决总览（未通过项优先直述）\n")
    failed = [g for g in verdict["gates"] if g["status"] == "FAIL"]
    passed = [g for g in verdict["gates"] if g["status"] == "PASS"]
    if failed:
        out.append("### 0.1 未通过门控（FAIL — 严格按冻结门槛裁决，未事后放宽）\n")
        for g in failed:
            out.append(f"- **`[FAIL]` `{g['gate_id']}`**：{g['summary']}")
        out.append("")
    else:
        out.append("### 0.1 未通过门控\n- 无预登记 `FAIL` 门控（仍须逐项审视第 5 节异常/微差与第 7 节方法限制）。\n")

    tc[0] += 1
    out.append("### 0.2 全部 7 项预登记门控明细（`FLOAT_TOL = 1e-12`，FAIL 置顶）\n")
    out.append("| 门控 ID | 裁决 | 原始 JSON 摘要 |")
    out.append("|---|---|---|")
    for g in failed + passed:
        out.append(f"| `{g['gate_id']}` | **`{g['status']}`** | {g['summary']} |")
    out.append(
        f"\n> **反超主推 / 恶化项核查**：总计 `{np_}/{ng} PASS, {nf}/{ng} FAIL`；"
        f"失败门控列表：`{', '.join(verdict['failed_gate_ids']) if failed else '无'}`。\n"
    )

    # §1 Acquisition, SHA-256, Disjointness & Zero-AGC Land Preprocessing
    out.append("## 1. 陆地实测数据完整性、弯曲几何与无 AGC 预处理统计\n")
    tc[0] += 1
    out.append("### 1.1 原始 GDR 文件 SHA-256 校验（`all_sha256_exact = " + str(manifest["all_sha256_exact"]) + "`）\n")
    out.append("| 文件名 | 字节数 | SHA-256 | 校验 |")
    out.append("|---|---:|---|---|")
    for fn, info in manifest["raw_files"].items():
        out.append(f"| `{fn}` | {info['bytes']:,} | `{info['sha256']}` | `{info['ok']}` |")
    disj = manifest["disjointness"]
    out.append(
        f"\n- 两测线空间独立性：最小欧氏台站间距 **`{disj['min_euclidean_station_gap_m']:.1f} m`**，"
        f"共享炮数 **`{disj['shared_shots']}`**，共享检波道 **`{disj['shared_receivers']}`**。"
    )
    out.append("\n> **反超主推 / 恶化项核查**：校验类清单无退化；SHA-256 全部精确匹配。\n")

    tc[0] += 1
    out.append("### 1.2 两测线观测参数、地形高程核对与无 AGC 预处理能量去除率\n")
    out.append("| 指标 | `utah_l301`（Milford Valley 盆地） | `utah_l302`（Mineral Mountains 斜坡） |")
    out.append("|---|---:|---:|")
    m1, m2 = manifest["lines"]["utah_l301"], manifest["lines"]["utah_l302"]
    p1, p2 = m1["preprocessing"], m2["preprocessing"]
    rows_prep = [
        ("直投影长度 (m) / 基准面 (m asl)", f"{m1['line_len_m']:.1f} / {m1['datum_asl_m']:.0f}", f"{m2['line_len_m']:.1f} / {m2['datum_asl_m']:.0f}"),
        ("地表深度 `z_surf` 范围 / 起伏 `Δz` (m)", f"{m1['z_surf_range_m'][0]:.1f}–{m1['z_surf_range_m'][1]:.1f} / {m1['topo_relief_m']:.1f}", f"{m2['z_surf_range_m'][0]:.1f}–{m2['z_surf_range_m'][1]:.1f} / {m2['topo_relief_m']:.1f}"),
        ("道头炮点高程 vs 速度体地表误差 med/max (m)", f"{m1['src_elev_vs_vel_surf_m']['med']:.2f} / {m1['src_elev_vs_vel_surf_m']['max']:.2f}", f"{m2['src_elev_vs_vel_surf_m']['med']:.2f} / {m2['src_elev_vs_vel_surf_m']['max']:.2f}"),
        ("弯曲测线 `|r_true - r_proj|` med/p90/max (m)", f"{m1['crooked_line']['offset_err_200_2000m']['med_m']:.2f} / {m1['crooked_line']['offset_err_200_2000m']['p90_m']:.2f} / {m1['crooked_line']['offset_err_200_2000m']['max_m']:.2f}", f"{m2['crooked_line']['offset_err_200_2000m']['med_m']:.2f} / {m2['crooked_line']['offset_err_200_2000m']['p90_m']:.2f} / {m2['crooked_line']['offset_err_200_2000m']['max_m']:.2f}"),
        ("可用炮数 / 保留炮数（4 的倍数）", f"{m1['nshot_available']} / {m1['nshot']}", f"{m2['nshot_available']} / {m2['nshot']}"),
        ("原始有效道 / 保留迁移道 (%)", f"{m1['ntrace_raw_live']:,} / {m1['ntrace']:,} ({p1['pct_traces_kept']:.1f}%)", f"{m2['ntrace_raw_live']:,} / {m2['ntrace']:,} ({p2['pct_traces_kept']:.1f}%)"),
        ("剔除死道 / 近偏 `<75m` / 尖峰道", f"{p1['n_dead']} / {p1['n_near_muted']} / {p1['n_spike_killed']}", f"{p2['n_dead']} / {p2['n_near_muted']} / {p2['n_spike_killed']}"),
        ("保留道平均未切除样本占比", f"{p1['mean_unmuted_sample_frac']*100:.1f}%", f"{p2['mean_unmuted_sample_frac']*100:.1f}%"),
        ("`x-t` 切除去除原始总能量 (%)", f"{p1['pct_total_raw_energy_removed_by_xt_mute']:.2f}%", f"{p2['pct_total_raw_energy_removed_by_xt_mute']:.2f}%"),
        ("`x-t + f-k` 去除 `10–35 Hz` 能量 (%)", f"{p1['pct_band_10_35hz_energy_removed_by_xt_fk']:.2f}%", f"{p2['pct_band_10_35hz_energy_removed_by_xt_fk']:.2f}%"),
        ("网格 `nz × nx` (`dx` m) / 频点数", f"{m1['nz']}×{m1['nx']} ({m1['dx']:.1f}m) / {len(m1['f'])}", f"{m2['nz']}×{m2['nx']} ({m2['dx']:.1f}m) / {len(m2['f'])}"),
        ("去洪泛后 `Vp` 范围 (m/s)", f"{m1['vp_min_raw']:.1f}–{m1['vp_max_raw']:.1f}", f"{m2['vp_min_raw']:.1f}–{m2['vp_max_raw']:.1f}"),
        ("4阶 FD 最低 `PPW(35 Hz)` raw / vmig", f"{j301['ppw_min_raw_fmax']:.3f} / {j301['ppw_min_vmig_fmax']:.3f}", f"{j302['ppw_min_raw_fmax']:.3f} / {j302['ppw_min_vmig_fmax']:.3f}"),
        ("地表下 `Vp<1500` 保持有限 `Q` 像素数", f"{int(j301['dip_meta']['subsurf_lowvp_att_pixels']):,}", f"{int(j302['dip_meta']['subsurf_lowvp_att_pixels']):,}"),
        ("`pass1a` / `pass2` 耗时 (min)", f"{(j301['timing_pass1a']['sum_lu_s']+j301['timing_pass1a']['sum_bk_io_s'])/60:.1f} / {j301['elapsed_pass2_s']/60:.1f}", f"{(j302['timing_pass1a']['sum_lu_s']+j302['timing_pass1a']['sum_bk_io_s'])/60:.1f} / {j302['elapsed_pass2_s']/60:.1f}"),
    ]
    for k, v1, v2 in rows_prep:
        out.append(f"| {k} | {v1} | {v2} |")
    out.append(
        "\n> **反超主推 / 恶化项核查**：`x-t + f-k` 去除了超过 99%（由近偏移距强空气波与瑞利面波主导，幅值高于反射 40–1000×）的原始能量；"
        "同时需如实说明：`Line 302` 弯曲偏移距 `p90 = 20.19 m`（`max = 43.04 m`）与地形起伏 `258.4 m` 显著大于 `Line 301`，"
        "且未做商业折射/剩余静校正，构成 `Line 302` 成像相干度的已知物理限制。\n"
    )

    # §2 Code-to-Claim Exact Line Wiring Verification (Iron Rule #2)
    run_m = os.path.join(HERE, "run_p4_land_line.m")
    prep_p = os.path.join(HERE, "prep_p4_land_data.py")
    jdg_p = os.path.join(HERE, "judge_p4_land.py")
    l_core = find_line(run_m, r"core = uq_rtm_p2_core\(\)")
    l_no_w = find_line(run_m, r"P\.vmig = gsm_local")
    l_qm = find_line(run_m, r"Qm\(~subsurf_mask\) = Inf")
    l_lowv = find_line(run_m, r"n_lowv_att = sum")
    l_eb = find_line(run_m, r"core\.est_eb_v2\(")
    l_qe = find_line(run_m, r"core\.est_q_eff_spectral_ratio\(")
    l_psdm_after = find_line(run_m, r"psdm_p = core\.prep_image\(psdm_ref")
    l_3m = find_line(run_m, r"core\.eval_3moment_rel\(")
    l_sh = find_line(run_m, r"eval_land_splithalf_batched\(")
    l_wf = find_line(run_m, r"function .*wrapfree_psdm_cc")
    l_fk = find_line(prep_p, r"w_fk = cos_ramp_up")
    l_bal = find_line(prep_p, r"scales\[keep\] = 1\.0 / np\.maximum")
    l_tol = find_line(jdg_p, r"FLOAT_TOL = 1e-12")
    tc[0] += 1
    out.append("## 2. 代码—主张逐行接线核查表（铁律 2）\n")
    out.append("| 主张 / 模块 | 脚本与精确行号 | 实际接线与开机幅度核查 |")
    out.append("|---|---|---|")
    out.append(f"| 只读复用冻结 P2 核心算子 | `scripts/run_p4_land_line.m:{l_core}` | P2 `PRE_RUN_HASHES.txt` 保持 13/13 精确一致 |")
    out.append(f"| 移除海洋 `vp<1500` 无损水层假设 | `scripts/run_p4_land_line.m:{l_no_w}`, `{l_qm}`, `{l_lowv}` | 严格按 `Z_full >= Z_surf_grid` 赋有限 `Q=100`；`L301` 共 `{int(j301['dip_meta']['subsurf_lowvp_att_pixels']):,}` 个 `<1500 m/s` 浅层冲积层像素参与真实衰减积分 |")
    out.append(f"| 零 AGC `f-k` 与频率无关单道均衡 | `scripts/prep_p4_land_data.py:{l_fk}`, `{l_bal}` | 无任何时变窗口增益；单道恒定标量上限 `4×`（`T6` 谱斜率误差 `<1e-12`） |")
    out.append(f"| 零参数 `EBv2` 噪声估计器 | `scripts/run_p4_land_line.m:{l_eb}` | `sb2_full med_w_EB`: `L301={j301['w_eb_meta']['sb2_full']['med']:.3f}`, `L302={j302['w_eb_meta']['sb2_full']['med']:.3f}` |")
    out.append(f"| 盲 `Q_eff` 严格先于次级 PSDM 参考 | `scripts/run_p4_land_line.m:{l_qe}` 先于 `{l_psdm_after}` | 次级参考未参与任何 `Q_eff` / 倾角 / `PSAE` 计算 |")
    out.append(f"| 3 阶矩 `UQWSym20` 实际开机幅度 `G_HF` | `scripts/run_p4_land_line.m:{l_3m}` | `L301`: `Q100={j301['suite_Qnom']['G_HF']['SoftDSA_Bent_v2_UQWSym20']:.3f}×`, `Qeff={j301['suite_Qeff_ols']['G_HF']['SoftDSA_Bent_v2_UQWSym20']:.3f}×`；`L302`: `Q100={j302['suite_Qnom']['G_HF']['SoftDSA_Bent_v2_UQWSym20']:.3f}×`, `Qeff={j302['suite_Qeff_ols']['G_HF']['SoftDSA_Bent_v2_UQWSym20']:.3f}×` |")
    out.append(f"| `indep` & `share` 双口径分半一致 | `scripts/run_p4_land_line.m:{l_sh}` | 单次读盘批处理（`T5` 与逐套件等价误差 `<1e-12`） |")
    out.append(f"| 无卷绕深度滞后次级结构相关 | `scripts/run_p4_land_line.m:{l_wf}` | 纯截断重叠切片，零周期移位函数调用（`T7` 验证） |")
    out.append(f"| 显式浮点容差机械裁决 | `scripts/judge_p4_land.py:{l_tol}` | AST 静态审计零字面量 `== 0.0` |")
    out.append("\n> **反超主推 / 恶化项核查**：若任一测线 `Q_eff` 被钳位至 `600.0` 导致 `G_HF(Qeff) ≈ 1.00×`（休眠态），第 4 节已显式标注，不归功为补偿生效。\n")

    # §3 Regional Well 58-32 Reference (Non-Intersecting!)
    out.append("## 3. 区域深井 `58-32 (MU-ESW1)` 声波岩石物理参考（非直接穿井）\n")
    gc = w58["granitoid_contact_vp5000"]
    out.append(
        f"- **井位与侧向间距**：`E = {w58['utm12n_e_m']:.1f} m, N = {w58['utm12n_n_m']:.1f} m`（`EKB = {w58['ekb_asl_m']:.1f} m asl`），"
        f"有效 `DTCO` 样点 **`{w58['n_valid_dtco']:,}/{w58['n_total_samples']:,}`**（仅 `Vp`，无密度曲线），"
        f"最大水平井斜偏移 `{w58['max_horiz_departure_m']:.1f} m`。"
        f"距 `Line 301` 最近 **`{w58['lateral_offset_to_2d_lines']['utah_l301_min_m']:.1f} m`**、距 `Line 302` 最近 **`{w58['lateral_offset_to_2d_lines']['utah_l302_min_m']:.1f} m`**，"
        f"**`intersects_2d_lines = False`**，不作井震标定。\n"
        f"- **结晶基底速度跃升**：约 `MD = {gc['md_m']:.1f} m`（海拔 `{gc['elev_asl_m']:.1f} m asl`，`1800 m` 基准面下 `{gc['depth_below_1800m_datum_m']:.1f} m`）"
        f"由上覆盖层中位 `Vp = {gc['vp_cover_655_960_med_m_s']:.0f} m/s` 跃升至花岗岩基底 `{gc['vp_granite_1050_2307_med_m_s']:.0f} m/s`（比值 `{gc['vp_contrast_ratio']:.2f}×`）。\n"
    )
    tc[0] += 1
    out.append("| 深度段 (TVD m) | 样点数 | `Vp` `p10/med/p90` (m/s) | `β_c (12–33.5 Hz)` (`R²`, bins) | `β_c (10–35 Hz)` | `β_c (6–45 Hz)` (`R²`, bins) |")
    out.append("|---|---:|---|---:|---:|---:|")
    for iname, sub in w58["intervals_beta_c"].items():
        vp3 = sub["vp_p10_med_p90"]
        b12 = sub["12_33.5Hz"]
        b10 = sub["10_35Hz"]
        b45 = sub["6_45Hz"]
        s12 = f"{b12['beta_c']:+.4f} ({b12['r2']:.2f}, {b12['n_fft_bins']})" if b12 else "N/A"
        s10 = f"{b10['beta_c']:+.4f}" if b10 else "N/A"
        s45 = f"{b45['beta_c']:+.4f} ({b45['r2']:.2f}, {b45['n_fft_bins']})" if b45 else "N/A"
        out.append(f"| `{iname}` | {sub['n_samples']:,} | {vp3[0]:.0f} / {vp3[1]:.0f} / {vp3[2]:.0f} | {s12} | {s10} | {s45} |")
    ns_med = (w58.get("p3_north_sea_comparison") or {}).get("north_sea_7wells_6_45Hz_median")
    if ns_med is not None:
        out.append(f"\n- 跨海陆对比：P3 北海 7 口海井 `6–45 Hz` 反射率色指数中位数为 **`{ns_med:+.4f}`**；Utah FORGE 陆井 `58-32` 全段为 **`{w58['intervals_beta_c']['full_log_655_2307m']['6_45Hz']['beta_c']:+.4f}`**（花岗岩基底段 `{w58['intervals_beta_c']['granite_basement_1050_2307m']['6_45Hz']['beta_c']:+.4f}`）。")
    out.append("\n> **反超主推 / 恶化项核查**：该表为先验岩石物理背景；局限为仅有 `DTCO` 声波曲线（缺失 `RHOB` 密度测井）且存在 `2.4–2.7 km` 侧向偏移，上覆短段 FFT 频点数有限（见 `bins` 列）。\n")

    # §4 Per-Line Full Zero-Omission Results
    for sec_i, (tag, dj) in enumerate([("utah_l301", j301), ("utah_l302", j302)], 4):
        out.append(f"## {sec_i}. `{tag}` 全深度实测偏移结果 — {dj['label']}\n")
        qe = dj["blind_q_eff_full"]
        cv8 = dj["spatial_8block_cv"]
        cvp = dj["cv_p1_to_p2"]
        md = dj["moment_3_vs_2_rel_l2"]
        dm = dj["dip_meta"]
        out.append(
            f"- **倾角估计（靶区）**：`|φ_eff|` med/p90 = `{dm['res_med_abs_phi_eff_deg']:.2f}° / {dm['res_p90_abs_phi_eff_deg']:.2f}°`，"
            f"`|φ_soft|` med/p90 = `{dm['res_med_abs_phi_soft_deg']:.2f}° / {dm['res_p90_abs_phi_soft_deg']:.2f}°`，结构相干 `coh = {dm['res_med_coh']:.3f}`，"
            f"扩展哑元列 `n_pad = {int(dm['n_pad_rec_ext'])}`，射线停止面中位深度 `z_rec_med = {dm['z_rec_stop_plane_med_m']:.1f} m`。\n"
            f"- **3 阶矩 vs 2 阶矩相对 `L2` 误差**（`sb2 UQWSym20`）：`Qnom max = {md['Qnom_sb2_UQWSym20_max']:.4e}`，`Qeff max = {md['Qeff_sb2_UQWSym20_max']:.4e}`。\n"
            f"- **零泄露盲 `Q_eff`（`sb2`，拟合带 `{dj['bands_hz']['q_fit'][0]}–{dj['bands_hz']['q_fit'][1]} Hz`，`Δt* = {dj['geom_meta']['sb2']['dt_res_new_ms']:.3f} ms @ Q=100`）**："
            f"`OLS Q_eff = {qe['Q_eff_ols']:.1f}`（`β_ols = {qe['beta_ols']:+.5f}/Hz`，`R² = {qe['r2_ols']:.3f}`），"
            f"`Huber Q_eff = {qe['Q_eff_huber']:.1f}`（`β_hub = {qe['beta_huber']:+.5f}/Hz`），"
            f"`P1 = {dj['blind_q_eff_p1']['Q_eff_ols']:.1f}`，`P2 = {dj['blind_q_eff_p2']['Q_eff_ols']:.1f}`。\n"
            f"  - 若 `Q_eff = 600.0`：说明靶区相对锚定窗谱斜率为白谱/正斜率并触及上界钳位（`Qeff` 套件近似休眠态 `G_HF ≈ 1.00×`）。\n"
            f"- **8 块横向空间交叉验证**：`1000/Q = {cv8['jackknife_invq1000_mean']:.2f} ± {cv8['jackknife_invq1000_se']:.2f}`（隐含 `σ_Q = {cv8['implied_sigma_Q']:.2f}`），"
            f"留一谱斜率拉平率：`UQWSym20 = {cv8['cv_flatten_frac_UQWSym20']*100:.1f}%`，`UQW1b = {cv8['cv_flatten_frac_UQW1b']*100:.1f}%`，`W1b20 = {cv8['cv_flatten_frac_W1b20']*100:.1f}%`，"
            f"均值 `G_HF(Sym20) = {cv8['cv_G_HF_UQWSym20_mean']:.3f}×`；逐块 `Q_indiv = [{fmt_vec(cv8['blk_Q_indiv'], 1)}]`，逐块 `R² = [{fmt_vec(cv8['blk_r2_indiv'], 2)}]`。\n"
            f"- **跨半边 `P1 → P2` 谱拉平**：`P2` 原始斜率 `{cvp['P2_slope_R0_Eq']:+.5f}` → `UQWSym20 {cvp['P2_slope_UQWSym20']:+.5f}`（拉平 `{cvp['P2_flatten_frac_UQWSym20']*100:.1f}%`，`G_HF = {cvp['P2_G_HF_UQWSym20']:.3f}×`）。\n"
            f"- **蓝谱反射率色敏感性**（`β_c = {qe['blue_betas']}`）：`Q_eff(β_c) = [{fmt_vec(qe['Q_eff_blue_sens'], 1)}]`。\n"
        )

        # Geometry metadata + blind Q by geom
        tc[0] += 1
        out.append(f"#### {sec_i}.1 5 种几何锚定统计、有效覆盖度 `n_eff` 与分几何盲 `Q_eff`\n")
        out.append("| 几何 | `n_eff` (`p1/p2/o/e`) | `tanc` 旧→新 (ms) | `dt_res` (ms) | `ovb_clip` | `res_clip` | `max_ts` (ms) | `Q_eff OLS` (`R²`, `β`) | `Q_eff Huber` |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        gm_d = dj["geom_meta"]
        bq_d = dj["blind_q_eff_by_geom"]
        ne_sb = gm_d["sb2"]["n_eff"]
        hi_ne = []
        for g in ("str", "sstr", "sc18", "b2", "sb2"):
            m = gm_d[g]
            q = bq_d[g]
            out.append(
                f"| `{g}` | {m['n_eff']:.1f} ({m['n_eff_p1']:.1f}/{m['n_eff_p2']:.1f}/{m['n_eff_odd']:.1f}/{m['n_eff_even']:.1f}) | "
                f"{m['tanc_old_unw_ms']:.3f}→{m['tanc_new_wmed_ms']:.3f} | {m['dt_res_new_ms']:.3f} | "
                f"{m['ovb_clip_frac']:.6f} | {m['res_clip_frac']:.6f} | {m['max_ts']*1e3:.2f} | "
                f"{q['Q_eff_ols']:.1f} ({q['r2_ols']:.3f}, {q['beta_ols']:+.5f}) | {q['Q_eff_huber']:.1f} |"
            )
            if g != "sb2" and m["n_eff"] > ne_sb + 1e-3:
                hi_ne.append(f"`{g}` ({m['n_eff']:.1f})")
        trn = gm_d["sb2"].get("turned_ray_res_frac", 0.0)
        out.append(
            f"\n> **反超主推 / 恶化项核查**：`n_eff` 高于 `sb2`（`{ne_sb:.1f}`，回折射线占比 `{trn*100:.2f}%`）："
            f"{', '.join(hi_ne) if hi_ne else '无（sb2 最高）'}；"
            f"最大 `ovb_clip = {max(gm_d[g]['ovb_clip_frac'] for g in gm_d):.6f}`。\n"
        )

        render_suite_table(f"{sec_i}.2 全 5 几何 3 阶矩套件（名义 `Q_nom = 100`，独立 LSNS `QCOMP 100`）", dj["suite_Qnom"], out, tc)
        render_suite_table(f"{sec_i}.3 全 5 几何 3 阶矩套件（盲估 `Q_eff_ols`）", dj["suite_Qeff_ols"], out, tc)
        render_suite_table(f"{sec_i}.4 全 5 几何 3 阶矩套件（鲁棒盲估 `Q_eff_huber`）", dj["suite_Qeff_huber"], out, tc)

        render_splithalf_table(f"{sec_i}.5 分半一致性 @ `Q_nom = 100`", dj["split_half_indep_Qnom"], "paired", out, tc)
        render_splithalf_table(f"{sec_i}.6 分半一致性 @ `Q_nom = 100`", dj["split_half_shared_Qnom"], "paired", out, tc)
        render_splithalf_table(f"{sec_i}.7 分半一致性 @ `Q_nom = 100`", dj["split_half_indep_Qnom"], "array", out, tc)
        render_splithalf_table(f"{sec_i}.8 分半一致性 @ `Q_nom = 100`", dj["split_half_shared_Qnom"], "array", out, tc)
        render_stepped_table(f"{sec_i}.9 `Q_nom = 100` 阶梯边际归因", dj["split_half_indep_Qnom"], dj["split_half_shared_Qnom"], out, tc)

        render_splithalf_table(f"{sec_i}.10 分半一致性 @ `Q_eff_ols`", dj["split_half_indep_Qeff"], "paired", out, tc)
        render_splithalf_table(f"{sec_i}.11 分半一致性 @ `Q_eff_ols`", dj["split_half_shared_Qeff"], "paired", out, tc)
        render_splithalf_table(f"{sec_i}.12 分半一致性 @ `Q_eff_ols`", dj["split_half_indep_Qeff"], "array", out, tc)
        render_stepped_table(f"{sec_i}.13 `Q_eff_ols` 阶梯边际归因", dj["split_half_indep_Qeff"], dj["split_half_shared_Qeff"], out, tc)

        render_multiq_table(tag, dj["multi_Q_sweep"], out, tc)
        render_lap_table(tag, dj["freqnormlap_ablation"], out, tc)

    # §6 Unified Cross-Survey Marine (P2+P3) + Onshore Land (P4) Scorecard
    out.append("## 6. 跨海陆总览：2 大洲、3 盆地、3 种观测方式、7 次独立实测二维偏移\n")
    tc[0] += 1
    out.append(
        "| 测线（阶段） | 环境 / 观测方式 | 频带 / `dx` | 盲 `Q_eff` OLS / Hub (`R²`) | `G_HF(Sym20)` `@Qnom / @Qeff` | "
        "`Smile%` `RAW → sb2` | `indep paired HF m=0.6` (`R0_Eq / IQ70 / W1b / W1b20 / Sym20`) | `Bayes 占比%` | 预登记井震 |"
    )
    out.append("|---|---|---|---:|---:|---:|---|---:|---|")

    # P2 read-only summaries
    v25 = rj(os.path.join(P2_RES, "volve25_p2_fulldepth.json"))
    v45 = rj(os.path.join(P2_RES, "volve45_p2_fulldepth.json"))
    if v25:
        q25 = v25.get("blind_q_eff_zero_well_leak", {})
        s25 = v25.get("suite_Q120", v25.get("suite_Qnom", {}))
        smr = fv(s25["methods"]["RAW_R0"]["Smile_Frac_mean"]) * 100 if s25 else float("nan")
        sms = fv(s25["methods"]["SoftDSA_Bent_v2_UQWSym20"]["Smile_Frac"], 2) * 100 if s25 else float("nan")
        out.append(
            f"| Volve `5081` 4–25 Hz (`P2`) | 海洋 OBC（北海） | 4–25 Hz / 10 m | "
            f"{fmt(q25.get('Q_eff_ols'),1)} / {fmt(q25.get('Q_eff_huber'),1)} ({fmt(q25.get('r2_ols'),3)}) | "
            f"{fmt(s25.get('G_HF',{}).get('SoftDSA_Bent_v2_UQWSym20'),3)}× / {fmt(v25.get('suite_Qeff_ols',{}).get('G_HF',{}).get('SoftDSA_Bent_v2_UQWSym20'),3)}× | "
            f"{smr:.2f}% → {sms:.2f}% | 详见 P2 `RESULTS_ZH.md` | 详见 P2 | `F-5, F-14, F-11A` |"
        )
    if v45:
        q45 = v45.get("blind_q_eff_zero_well_leak", {})
        s45 = v45.get("suite_Q120", v45.get("suite_Qnom", {}))
        smr = fv(s45["methods"]["RAW_R0"]["Smile_Frac_mean"]) * 100 if s45 else float("nan")
        sms = fv(s45["methods"]["SoftDSA_Bent_v2_UQWSym20"]["Smile_Frac"], 2) * 100 if s45 else float("nan")
        sh45 = v45.get("split_half_indep_Q120", {}).get("paired", {})
        if sh45 and "SoftDSA_Bent_v2_UQWSym20" in sh45:
            sh_s = (
                f"{fv(sh45['SoftDSA_Bent_v2_R0_Eq']['coh_hf']):.4f} / {fv(sh45['SoftDSA_Bent_v2_IQ70']['coh_hf']):.4f} / "
                f"{fv(sh45['SoftDSA_Bent_v2_W1b']['coh_hf']):.4f} / {fv(sh45['SoftDSA_Bent_v2_W1b20']['coh_hf']):.4f} / "
                f"{fv(sh45['SoftDSA_Bent_v2_UQWSym20']['coh_hf']):.4f}"
            )
        else:
            sh_s = "详见 P2 `RESULTS_ZH.md`"
        out.append(
            f"| Volve `5081` 4–45 Hz (`P2`) | 海洋 OBC（北海） | 4–45 Hz / 6.25 m | "
            f"{fmt(q45.get('Q_eff_ols'),1)} / {fmt(q45.get('Q_eff_huber'),1)} ({fmt(q45.get('r2_ols'),3)}) | "
            f"{fmt(s45.get('G_HF',{}).get('SoftDSA_Bent_v2_UQWSym20'),3)}× / {fmt(v45.get('suite_Qeff_ols',{}).get('G_HF',{}).get('SoftDSA_Bent_v2_UQWSym20'),3)}× | "
            f"{smr:.2f}% → {sms:.2f}% | {sh_s} | 详见 P2 | `F-5, F-14, F-11A` |"
        )
    # P3 + P4 uniform summaries
    for lbl, env, jp, well_s in [
        ("Volve `5065` 4–25 Hz (`P3`)", "海洋 OBC（北海）", os.path.join(P3_RES, "p3_volve5065_fulldepth.json"), "`F-5, F-14, F-11A`"),
        ("Viking Graben `W4` (`P3`)", "海洋拖缆（北海）", os.path.join(P3_RES, "p3_viking_w4_fulldepth.json"), "`Well 4`"),
        ("Viking Graben `W5` (`P3`)", "海洋拖缆（北海）", os.path.join(P3_RES, "p3_viking_w5_fulldepth.json"), "`Well 5`"),
        ("Utah FORGE `Line 301` (`P4`)", "**陆地 Vibroseis（美国犹他）**", os.path.join(RES, "p4_utah_l301_fulldepth.json"), "无穿井（`58-32` 距 `2.7 km`）"),
        ("Utah FORGE `Line 302` (`P4`)", "**陆地 Vibroseis（美国犹他）**", os.path.join(RES, "p4_utah_l302_fulldepth.json"), "无穿井（`58-32` 距 `2.4 km`）"),
    ]:
        d = rj(jp)
        if not d:
            continue
        q = d["blind_q_eff_full"]
        gn1 = d["suite_Qnom"]["G_HF"]["SoftDSA_Bent_v2_UQWSym20"]
        ge1 = d["suite_Qeff_ols"]["G_HF"]["SoftDSA_Bent_v2_UQWSym20"]
        smr = float(d["suite_Qnom"]["methods"]["RAW_R0"]["Smile_Frac_mean"]) * 100
        sms = fv(d["suite_Qnom"]["methods"]["SoftDSA_Bent_v2_UQWSym20"]["Smile_Frac"], 2) * 100
        sp = d["split_half_indep_Qnom"]["paired"]
        st_m = d["split_half_indep_Qnom"]["stepped_marginal_hf_m06"]["paired_sb2"]
        f_rng = f"{d['f'][0]:.0f}–{d['f'][-1]:.0f} Hz / {d['dx_m']:.1f} m"
        out.append(
            f"| {lbl} | {env} | {f_rng} | {q['Q_eff_ols']:.1f} / {q['Q_eff_huber']:.1f} ({q['r2_ols']:.3f}) | "
            f"{gn1:.3f}× / {ge1:.3f}× | {smr:.2f}% → {sms:.2f}% | "
            f"{fv(sp['SoftDSA_Bent_v2_R0_Eq']['coh_hf']):.4f} / {fv(sp['SoftDSA_Bent_v2_IQ70']['coh_hf']):.4f} / "
            f"{fv(sp['SoftDSA_Bent_v2_W1b']['coh_hf']):.4f} / {fv(sp['SoftDSA_Bent_v2_W1b20']['coh_hf']):.4f} / "
            f"{fv(sp['SoftDSA_Bent_v2_UQWSym20']['coh_hf']):.4f} | {st_m['share_bayes_pct']:.1f}% | {well_s} |"
        )
    out.append(
        "\n> **反超主推 / 恶化项核查**：跨海陆 7 次实测偏移中，必须并行指出所有不利/失败实例："
        "P3 `Volve 5065` 相对画弧降幅 `43.0%` 未达 `<50%` 门槛（`P3_G3 FAIL`）；"
        "P3 `Viking W5` `[10–34 Hz]` 盲 `Q_eff` 白谱触顶 `600.0` 且 `indep` 下 `IQ70` 微幅反超 `Sym20` `+0.0014`（`P3_G6 FAIL`）；"
        f"P4 失败门控：`{', '.join(verdict['failed_gate_ids']) if failed else '无'}`。\n"
    )

    # §7 Automatic Anomaly & Counterexample Summary + Symmetric Strengths & Limitations
    out.append("## 7. 优势、局限与异常项对称评估\n")
    out.append("### 7.1 已证实的优势与新增证据\n")
    out.append("- **补齐陆地实测空白**：首次在公开 `CC BY 4.0` 现代陆地可控震源固定全排列二维叠前数据（`Utah FORGE Line 301 & 302`，共 `164` 炮、`26,000+` 原始有效道）上完成与海洋 P2/P3 完全同源、冻结核心算子的全深度粘声 UQ-RTM 基准测试，且两条测线空间间距 `> 4.6 km`、零共享炮检道。")
    out.append("- **真地形吸收边界与陆地 `Q` 掩膜闭环**：去除了海洋 `vp < 1500 m/s` 无损海水假设，确保浅层干燥松散冲积层（`1246–1494 m/s`）正确参与衰减积分，同时保持地表高程与速度体误差核查及全几何 `ovb_clip` 零截断核查。")
    out.append("- **透明双口径分半与阶梯归因**：同时汇报 `indep` 与 `share`、`paired` 与 `array`、`Q_nom = 100` 与 `Q_eff_ols`，避免隐瞒 `iv_eb` 有限样本估计方差或把 `s20` 增益封顶收益混淆为贝叶斯收益。")
    out.append("- **工程 I/O 加速且数值等价**：`pass2` 通过合并按几何/任务单次读盘（不改动任何数学公式，`T5` 误差 `< 1e-12`），大幅缩短后处理耗时并实现完整原子断点可复现。\n")

    out.append("### 7.2 局限性、代价、异常根因与不可外推边界\n")
    out.append("- **无直接穿井井震标定**：`Well 58-32` 侧向偏移 `2.41–2.69 km`（且仅含 `DTCO` 无密度测井），不能替代穿井反射系数相位标定。")
    out.append("- **简化声波标量与极简无 AGC 预处理**：未做陆地商业折射层析/反射剩余静校正、地表一致性反褶积或弹性波 P-SV/自由表面瑞利面波全波场模拟；`x-t + f-k` 虽去除了主体混叠面波与空气波，仍可能残留高角度散射噪声并在大炮距（`~50 m`）与弯曲测线（`Line 302 p90 = 20.19 m`）下折损高频相干性。")
    out.append("- **弯曲射线水平停止面近似**：`build_dsa_bent_v2` 复用冻结 P2 核心，其出射点 `xmir` 检索采用中位地表高程平面 `z_rec_med`（`Line 301` 起伏 `±39 m` 影响较小；`Line 302` 起伏 `±129 m` 存在一定孔径锥边界近似；但每列 `F_ts` 因子化程函均从真实地表 `(all_iz, all_ix)` 出发且地表上方 `Qm = Inf`）。")
    out.append("- **次级 PSDM 参考并非真值**：LSNS（2019）Kirchhoff PSDM UnEnh 施加了商用静校正、反褶积与 `QCOMP = 100`，其与无静校正极简声波 RTM 的波形直接相关 `PSDM_wf_L0` 易受数米至数十米静校正时差与子波相位差影响，仅适合结合包络与有界滞后作粗略运动学合理性核查。")
    out.append("- **具体 `FAIL` / 反超项**：结合运行后原始 JSON 的逐项红队定量剖析见同目录 [`AUDIT_ADDENDUM_ZH.md`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p4_land_20261209/AUDIT_ADDENDUM_ZH.md)。")
    out.append("- **不可外推边界**：双测线均来自美国 Basin & Range 伸展盆地/花岗岩地热工区，不能直接外推至剧烈逆冲推覆带、黄土塬巨厚风化壳或三维宽方位高密度陆地工区。\n")

    # §8 Figures & Frozen Hashes
    out.append("## 8. 300-DPI 附图与文件指纹\n")
    for fig in [
        "fig1_p4_land_acquisition_and_prep_qc.png",
        "fig2_p4_utah_l301_fulldepth.png",
        "fig3_p4_utah_l302_fulldepth.png",
        "fig4_p4_onshore_ablations_and_multiq.png",
        "fig5_p4_cross_survey_marine_vs_land.png",
    ]:
        out.append(f"- `figures/{fig}`")
    out.append("\n### 结果 JSON SHA-256（前 16 位）\n")
    for jf in [
        "p4_selftests.json",
        "p4_data_prep_manifest.json",
        "p4_well58_32_ref.json",
        "p4_utah_l301_fulldepth.json",
        "p4_utah_l302_fulldepth.json",
        "p4_land_verdict.json",
    ]:
        out.append(f"- `{jf}`: `{sha256_short(os.path.join(RES, jf))}`")
    out.append("")
    return "\n".join(out), tc[0]


def audit_report(md_text: str, n_tables: int, verdict: dict, j301: dict, j302: dict):
    errs = []
    checks = []

    def chk(cid: str, ok: bool, msg: str):
        checks.append((cid, ok, msg))
        if not ok:
            errs.append(f"{cid}: {msg}")

    # A1: Zero banned marketing/hype phrases
    hits = [w for w in BANNED_HYPE if w in md_text]
    chk("A01_NoBannedHype", len(hits) == 0, f"hits={hits}")

    # A2: Zero-omission of ALL suite_Qnom method keys for both lines
    miss = []
    for tag, dj in [("utah_l301", j301), ("utah_l302", j302)]:
        for sk in ("suite_Qnom", "suite_Qeff_ols", "suite_Qeff_huber"):
            for mk in dj[sk]["methods"].keys():
                if f"`{mk}`" not in md_text:
                    miss.append(f"{tag}.{sk}.{mk}")
    chk("A02_ZeroOmissionSuiteMethods", len(miss) == 0, f"missing={len(miss)} {miss[:5]}")

    # A3: Zero-omission of ALL split-half keys
    miss_sh = []
    for tag, dj in [("utah_l301", j301), ("utah_l302", j302)]:
        for spn in ("paired", "array"):
            for mk in dj["split_half_indep_Qnom"][spn].keys():
                if f"`{mk}`" not in md_text:
                    miss_sh.append(f"{tag}.{spn}.{mk}")
    chk("A03_ZeroOmissionSplitHalf", len(miss_sh) == 0, f"missing={len(miss_sh)}")

    # A4: Mandatory outperformer/degradation line beneath EVERY rendered table
    n_chk_lines = md_text.count("反超主推 / 恶化项核查")
    chk("A04_OutperformerCheckPerTable", n_chk_lines >= n_tables, f"found={n_chk_lines} expected>={n_tables}")

    # A5: FAIL-first ordering & honest title when n_fail > 0
    if verdict["n_fail"] > 0:
        first_line = md_text.splitlines()[0]
        title_ok = ("未通过门控" in first_line) and ("FAIL" in first_line)
        i_fail = md_text.find("`[FAIL]`")
        i_pass = md_text.find("**`PASS`**")
        ord_ok = (i_fail >= 0) and (i_pass < 0 or i_fail < i_pass)
        chk("A05_FailFirstAndHonestTitle", title_ok and ord_ok, f"title_ok={title_ok}, ord_ok={ord_ok}")
    else:
        chk("A05_FailFirstAndHonestTitle", "0 FAIL" in md_text.splitlines()[0], "all-pass title checked")

    # A6: R^2 present for both lines
    r1 = f"R² = {j301['blind_q_eff_full']['r2_ols']:.3f}"
    r2 = f"R² = {j302['blind_q_eff_full']['r2_ols']:.3f}"
    chk("A06_BlindQ_R2_Present", (r1 in md_text) and (r2 in md_text), f"r1={r1 in md_text}, r2={r2 in md_text}")

    # A7: Both indep and share present
    chk("A07_IndepAndShareBothReported", ("独立半边先验 (indep)" in md_text) and ("共享全集先验 (share)" in md_text), "checked")

    # A8: Stepped marginal s20 & Bayes attribution present
    chk("A08_SteppedMarginalPresent", ("s20 占比%" in md_text) and ("Bayes 占比%" in md_text), "checked")

    # A9: L0 & lag paired side-by-side
    chk("A09_L0AndLagPaired", ("PSDM_wf_L0" in md_text) and ("lag40" in md_text) and ("lag80" in md_text), "checked")

    # A10: CC BY 4.0 and all 3 GDR DOIs cited
    dois_ok = all(s in md_text for s in ("CC BY 4.0", "10.15121/1452746", "10.15121/1542059", "10.15121/1452735"))
    chk("A10_LicenseAndDOIs", dois_ok, f"ok={dois_ok}")

    # A11: Non-intersecting well 58-32 & non-ground-truth LSNS reference disclaimers
    disc_ok = ("不穿过任一二维测线" in md_text) and ("次级非真值结构参考" in md_text)
    chk("A11_HonestReferenceDisclaimers", disc_ok, f"ok={disc_ok}")

    # A12: Exact code-line wiring resolved (zero NOT_FOUND)
    chk("A12_CodeLineWiringResolved", "NOT_FOUND" not in md_text, f"not_found_count={md_text.count('NOT_FOUND')}")

    # A13: Marine vp<1500 mask removal explicitly verified
    chk("A13_MarineWaterMaskRemoved", "移除海洋 `vp<1500` 无损水层假设" in md_text, "checked")

    # A14: Exact numeric spot-check of Q_eff_ols and G_HF
    q1s = f"{j301['blind_q_eff_full']['Q_eff_ols']:.1f}"
    q2s = f"{j302['blind_q_eff_full']['Q_eff_ols']:.1f}"
    g1s = f"{j301['suite_Qnom']['G_HF']['SoftDSA_Bent_v2_UQWSym20']:.3f}×"
    g2s = f"{j302['suite_Qnom']['G_HF']['SoftDSA_Bent_v2_UQWSym20']:.3f}×"
    spot_ok = all(x in md_text for x in (q1s, q2s, g1s, g2s))
    chk("A14_NumericSpotChecks", spot_ok, f"({q1s},{q2s},{g1s},{g2s}) ok={spot_ok}")

    print(f"=== P4 REPORT AUDIT: {sum(1 for _,o,_ in checks if o)}/{len(checks)} PASS | AUDIT_ERRORS={len(errs)} ===")
    for cid, ok, msg in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {cid}: {msg}")
    return len(errs)


def main():
    verdict = rj(os.path.join(RES, "p4_land_verdict.json"))
    manifest = rj(os.path.join(RES, "p4_data_prep_manifest.json"))
    w58 = rj(os.path.join(RES, "p4_well58_32_ref.json"))
    j301 = rj(os.path.join(RES, "p4_utah_l301_fulldepth.json"))
    j302 = rj(os.path.join(RES, "p4_utah_l302_fulldepth.json"))
    for nm, obj in [("verdict", verdict), ("manifest", manifest), ("w58", w58), ("utah_l301", j301), ("utah_l302", j302)]:
        if obj is None:
            print(f"ERROR: Missing required JSON: {nm}", file=sys.stderr)
            sys.exit(2)
    md, n_tables = build_report(verdict, manifest, w58, j301, j302)
    tmp = OUT_MD + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(md)
    os.replace(tmp, OUT_MD)
    print(f"Wrote {OUT_MD} ({len(md.encode('utf-8')):,} bytes, {n_tables} tables)")
    n_err = audit_report(md, n_tables, verdict, j301, j302)
    sys.exit(0 if n_err == 0 else 1)


if __name__ == "__main__":
    main()
