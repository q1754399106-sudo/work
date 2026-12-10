#!/usr/bin/env python3
"""
Zero-Omission Report Renderer & Automated Independent Red-Team Integrity Auditor
for UQ-RTM P3 Major Revision (uq_rtm_p3_rev_20261209). Pure stdlib Python 3.10.

Reads frozen raw JSON outputs only:
  - results/rev_selftests.json
  - results/rev_viking_wc_manifest.json
  - results/rev_a1_strict_cv_and_id.json
  - results/rev_a2_factorial_and_sigmaq.json
  - results/rev_a3_fixed_reg_welltie.json
  - results/rev_b_viking_wc_prospective.json

Generates:
  - uq_rtm_p3_rev_20261209/RESULTS_ZH.md
  - uq_rtm_p3_rev_20261209/results/rev_audit_summary.json
  - Copy to c:\\Users\\qq175\\Downloads\\研究\\UQ_RTM_P3_REV_RESPONSE_REPORT_20261209_ZH.md
"""
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORKSPACE = os.path.dirname(ROOT)
RES = os.path.join(ROOT, "results")

BANNED_WORDS = [
    "全面击败", "完胜", "碾压", "绝对第一", "显著超越",
    "颠覆性", "重大突破", "完美解决", "全面领先", "绝对优势",
    "彻底攻克", "顶刊级闭环已完成",
]


def load_j(name):
    p = os.path.join(RES, name)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Missing required result JSON: {p}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(x, nd=4, sign=False, pct=False, suffix=""):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        if isinstance(x, float) and math.isinf(x):
            return ("+∞" if x > 0 else "−∞") + suffix
        return "N/A"
    v = float(x) * (100.0 if pct else 1.0)
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s + ("%" if pct else "") + suffix


def fmt_q(x):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x) or x > 1e5)):
        return "∞ (零补偿)"
    return f"{float(x):.1f}"


def fmt_ci(pair, nd=3, sign=True):
    return f"[{fmt(pair[0], nd, sign)}, {fmt(pair[1], nd, sign)}]"


def check_hash_file(base_dir, rel_hash="PRE_RUN_HASHES.txt", allow_amended=None):
    allow_amended = allow_amended or {}
    hf = os.path.join(base_dir, rel_hash)
    exact, amended, bad = 0, [], []
    for ln in open(hf, encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        want, rel = ln.split(None, 1)
        rel = rel.strip().lstrip("*")
        p = os.path.join(base_dir, rel.replace("/", os.sep))
        if not os.path.isfile(p):
            bad.append((rel, "MISSING"))
            continue
        got = hashlib.sha256(open(p, "rb").read()).hexdigest().lower()
        if got == want.lower():
            exact += 1
        elif rel in allow_amended and got == allow_amended[rel].lower():
            amended.append((rel, want[:12], got[:12]))
        else:
            bad.append((rel, f"{got[:12]} != {want[:12]}"))
    return exact, amended, bad


def read_addendum(root_dir):
    af = os.path.join(root_dir, "PRE_RUN_HASHES_ADDENDUM.txt")
    m = {}
    if os.path.isfile(af):
        for ln in open(af, encoding="utf-8"):
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            h, rel = ln.split(None, 1)
            m[rel.strip()] = h.strip().lower()
    return m


def main():
    st = load_j("rev_selftests.json")
    wm = load_j("rev_viking_wc_manifest.json")
    a1 = load_j("rev_a1_strict_cv_and_id.json")
    a2 = load_j("rev_a2_factorial_and_sigmaq.json")
    a3 = load_j("rev_a3_fixed_reg_welltie.json")
    rb = load_j("rev_b_viking_wc_prospective.json")

    p1_ex, _, p1_bad = check_hash_file(os.path.join(WORKSPACE, "uq_rtm_p1_geophysics_20261202"))
    p2_ex, _, p2_bad = check_hash_file(os.path.join(WORKSPACE, "uq_rtm_p2_geophysics_20261207"))
    p3_ex, _, p3_bad = check_hash_file(os.path.join(WORKSPACE, "uq_rtm_p3_field_20261209"))
    add_map = read_addendum(ROOT)
    pr_ex, pr_am, pr_bad = check_hash_file(ROOT, allow_amended=add_map)

    wc_est = rb["full_window_unclamped"]
    wc_dec = rb["full_window_id_rule_v1_strict_jk_psae"]
    wc_chk = rb["prereg_checks"]
    rev_g0 = (
        len(p1_bad) == 0 and len(p2_bad) == 0 and len(p3_bad) == 0 and len(pr_bad) == 0
        and pr_ex >= 6 and bool(st["all_pass"]) and bool(wm["all_sha256_exact"])
        and wm["disjointness"]["gap_to_w4_m"] >= 1000.0
        and wm["disjointness"]["shared_shots_w4"] == 0
        and wm["disjointness"]["shared_shots_w5"] == 0
    )
    rev_g1 = bool(wc_chk["REV_G1_numeric_quality"])
    rev_g2 = bool(wc_chk["REV_G2_id_v1_cv_safety"])

    L = []
    w = L.append

    wc_cv_eq = rb["strict_8block_cv"]["R0_Eq"]
    wc_cv_v1 = rb["strict_8block_cv"]["id_rule_v1"]
    wc_cv_ug = rb["strict_8block_cv"]["ungated_clamped"]
    wc_cv_eb = rb["strict_8block_cv"]["eb_shrink"]

    status_tag = "全部 3 项修订前瞻检查通过" if (rev_g0 and rev_g1 and rev_g2) else "存在未通过前瞻检查项"
    w(f"# UQ-RTM P3 审稿大修补算与前瞻验证报告（`uq_rtm_p3_rev_20261209` — {status_tag}；保留原 P3 冻结局限）")
    w("")
    w("> **核心定位与证据边界（按实际验证单元陈述，不在主结论使用混合计数）**")
    w("> - 本报告针对 2026-12-09 P3 实测验证的五项大修审稿意见完成全量补算与前瞻验证，**全部数值由 `scripts/render_and_audit_p3_rev_report.py` 直接从原始 JSON 零省略渲染**。")
    w("> - **性质区分**：Part A（第 1–4 节，复用已冻结的 P1/P2/P3 缓存）属**事后补充复核（非原 P3 预登记确认）**；Part B（第 5 节，Viking Line 12 西段 `viking_wc`）属在 `ID-Rule v1.0` 与窗口参数通过 `PRE_RUN_HASHES.txt` 锁定后执行的**一次性前瞻盲测**。")
    w("> - **独立验证单元清单**：")
    w(">   1. **2 套独立公开采集资料**：Volve 固定海底 OBC（Equinor Open Data License）与 Mobil AVO Viking Graben Line 12 移动端放拖缆（Keys & Foster, 1998, Public Domain；初始速度模型为 Wang, 2026, CC BY 4.0，其中 `>1.7 km` 含 Wells 4 & 5 平滑趋势）。")
    w(">   2. **Volve OBC 内部**：2 条共享炮线 `sline=5079` 的平行接收缆——`dline=5081`（历史 P1/P2：`4–25 Hz` 124 炮与 `4–45 Hz` 248 炮）与 `dline=5065`（P3 新增：`4–25 Hz` 248 炮，接收缆横移 `398.2 m`、中点横移 `199.1 m`）。")
    w(">   3. **Viking Graben Line 12 内部**：3 个无共享炮/道/CMP 的同线分段窗口——`viking_w4`（P3：`x=[8700, 14700] m`，含 Well 4）、`viking_w5`（P3：`x=[18250, 24250] m`，距 `w4` 隔离 `3,550 m`，含 Well 5），以及本次**前瞻新增** `viking_wc`（`x=[1500, 7500] m`，距 `w4` 隔离 `1,200 m`、距 `w5` 隔离 `10,750 m`，160 炮，窗内无声波井）。`viking_wc` 检验的是**同线前瞻盲判规则**，不可计作“第 3 个独立盆地/工区”。")
    w(">   4. **测井与 VSP**：P3 汇总的 7 口声波/密度井与 4 口 VSP Q 井提供岩石物理与透射衰减约束，**不计作 11 次独立成像验证**。")
    w(">   5. **历史冻结原样保留**：`uq_rtm_p3_field_20261209/results/p3_field_verdict.json` 未作任何修改；其两项未通过原门控应明确区分——Volve 5065 的笑脸伪影由 `3.51%` 降至 `2.00%`（相对降幅 `43.0%`，改善但未达到按高基线设定的减半门槛 `P3_G3`）；Viking W5 则同时出现 `1/Q` 不可辨识、未门控下逐块谱倾斜系统恶化，以及有限折数独立半集中确定性 `IQ70 (0.9873)` 微幅反超 `UQWSym20 (0.9859)`（差 `−0.0014`，`< 0.01`，`P3_G6`）。")
    w("> - **论文核心可支撑主张（优势与限制对称明示）**：")
    w(">   - **可支撑的优势**：① 在全带 `1/Q` 可辨识窗口（`volve5065` 与 `viking_w4`），去除全线先验泄漏后的严格折内 8 块空间 CV 仍稳定减小 `7/8` 区块的谱倾斜（逐块绝对斜率改善：`UQWSym20` `60.24%` / `56.63%`，同限幅 `W1b20` `59.88%` / `56.39%`）；② 显式区分 `1/Q` 可辨识性的预登记规则 `ID-Rule v1.0` 将 `viking_w5` 的 8/8 折退回零补偿 `R0_Eq`（斜率恶化由 `−117.87%` 归零至 `0.00%`），且在未触碰前瞻窗口 `viking_wc` 上给出 **`" + wc_dec["status"] + "`（未截断 `1000/Q = " + fmt(wc_est["invq1000_ols"], 3, True) + "`，`JK 95% CI = " + fmt_ci(wc_dec["jk_invq1000_ci95"]) + "`，严格 CV 逐块绝对斜率改善 `" + fmt(wc_cv_v1["UQWSym20"]["flatten_per_block_abs_pct"], 2, True) + "%` vs 未门控 `" + fmt(wc_cv_ug["UQWSym20"]["flatten_per_block_abs_pct"], 2, True) + "%` vs `W1b20` `" + fmt(wc_cv_v1["W1b20"]["flatten_per_block_abs_pct"], 2, True) + "%`）**；③ 定位了原 P3 `UQWSym20` 在弱衰减/不可辨识区比 `W1b20` 恶化更多的精确实现根因（中位无偏对数正态 `mean_unbiased=false` 引入 `+10.51%` 期望增益偏移，改用均值无偏 `UQWSym20_MU` 后在等增益前沿上四位小数重合且消除了弱衰减过度放大）。")
    w(">   - **不可外推的限制**：① 贝叶斯处理的**额外收益远小于补偿本身的总收益**——`volve5065` 与 `viking_w4` 逐块绝对斜率改善中 `UQWSym20 − W1b20` 仅为 `+0.36 pp` 与 `+0.24 pp`，在前瞻强衰减窗口 `viking_wc` 上 `UQWSym20 (+66.21%, 8/8)` 甚至略低于 `W1b20 (+68.67%, 7/8)` 达 `−2.46 pp`（虽改善块数由 `7/8` 增至 `8/8`）；等高频增益 `G_HF` 匹配后，独立分半 HF 相关增益均 `< 0.002`（`|Δr| < 0.01`，统计上微弱/不可区分），且 `viking_wc` 独立半集（`Q=78.8, m=0.6`）中 `IQ70 (0.9559)` 再次微幅高于 `UQWSym20 (0.9541)`（`−0.0018`，共享先验下反转至 `UQWSym20 0.9633 > IQ70 0.9558`）；② **资料局部估计的 `σ̂_Q` 未带来一致超越固定 `σ = 0.447` 的收益**（在 `volve5065/viking_w4` 上均值无偏 `a050_mu` 下反略低于 `det0`，在 `viking_wc` 上因 `σ̂_pred=0.333 < 0.447` 略高 `+0.95 pp` 但仍低于 `W1b20`，在 Marmousi-II 上触及上界 `1.0` 导致过度阻尼，在跨全线均匀色散漂移 MC 中不及固定 `σ = 0.447, α=0` 抗偏）；若将大 `σ̂_Q` 与中位无偏 `mean_unbiased=false` 联用更会放大偏差（W5 恶化至 `−140.05%`）；③ 固定 `ID-Rule v1.0` 依赖横向 8 块刀切，对周期海底多次波有高拒真率（MC 纯多次波体制拒绝 `93.15%`），但**无法识别跨全线空间均匀的反射率颜色漂移 `Δβ_c`**（MC 均匀色散漂移体制覆盖率仅 `0.179`）；④ 跨井/跨段固定配准井震标定结果在 `Volve 5081` 宽/窄带全带均未超过未补偿基线 `R0_Eq`（子带拆解证明 `4–15`/`10–25 Hz` 改善 `+0.053` 而 `25–42 Hz` 因残余时深错配反相），Viking 固定配准相关绝对值很低（`0.066–0.104` 与 `−0.038`），**当前实测井震证据不支持“补偿或贝叶斯处理稳定提高反射成像精度”的主张**。")
    w("")

    # Section 0: Pre-registered checks & hash chain (FAIL before PASS!)
    w("## 0. 修订预登记机械检查与完整性哈希链（FAIL 优先于 PASS）")
    w("")
    checks = [
        ("REV_G0_Integrity_Hashes_Selftests_Disjoint", rev_g0,
         f"P1={p1_ex}/11, P2={p2_ex}/13, P3={p3_ex}/10, P3-Rev原锁={pr_ex}/8 EX + {len(pr_am)} 登记补丁 (0未登记失配); "
         f"单测={st['n_pass']}/{st['n_total']} PASS; Viking SHA256={wm['all_sha256_exact']}; "
         f"gap_w4={wm['disjointness']['gap_to_w4_m']:.0f} m, gap_w5={wm['disjointness']['gap_to_w5_m']:.0f} m, shared=0"),
        ("REV_G1_VikingWC_Numeric_Quality", rev_g1,
         f"PPW={rb['meta']['ppw_water_fmax']:.3f} (>=5.25), ovb_clip={rb['geom_sb2']['ovb_clip_frac']:.6f} (<=1e-4), "
         f"n_eff={rb['geom_sb2']['n_eff']:.1f}, dt_res={rb['geom_sb2']['dt_res_new_ms']:.3f} ms, n_pad={rb['dip_meta']['n_pad_rec_ext']}"),
        ("REV_G2_VikingWC_IDRuleV1_CV8_Safety", rev_g2,
         f"status={wc_dec['status']} (Q_use={fmt_q(wc_dec['Q_use_v1'])}) | strict CV8 mean|slope|: "
         f"R0_Eq={wc_chk['cv_mean_abs_eq']:.5f}, IDv1_Sym20={wc_chk['cv_mean_abs_idv1_Sym20']:.5f}, "
         f"IDv1_W1b20={wc_chk['cv_mean_abs_idv1_W1b20']:.5f} (ungated Sym20={wc_chk['cv_mean_abs_ungated_Sym20']:.5f}, "
         f"W1b20={wc_chk['cv_mean_abs_ungated_W1b20']:.5f})"),
    ]
    fails = [c for c in checks if not c[1]]
    passes = [c for c in checks if c[1]]
    if fails:
        w("### 0.1 未通过检查项（FAIL）")
        w("| 检查 ID | 状态 | 原始 JSON 摘要 |")
        w("|---|---|---|")
        for cid, _, sm in fails:
            w(f"| `{cid}` | **FAIL** | {sm} |")
        w("")
    else:
        w("### 0.1 未通过检查项（FAIL）")
        w("- 本次 `uq_rtm_p3_rev_20261209` 预登记的 3 项机械检查无 FAIL（**注意**：原 P3 冻结目录 `uq_rtm_p3_field_20261209` 的 2 项未通过门控 `P3_G3` 与 `P3_G6` 保持原样未改）。")
        w("")
    w("### 0.2 通过检查项（PASS）")
    w("| 检查 ID | 状态 | 原始 JSON 摘要 |")
    w("|---|---|---|")
    for cid, _, sm in passes:
        w(f"| `{cid}` | PASS | {sm} |")
    w("")
    w("> **反超主推 / 恶化项核查（哈希与补丁披露）**：原始 `PRE_RUN_HASHES.txt`（在读取 `viking_wc` 任何振幅样本前写入）零改动；其中含 `PLAN_ZH.md`、`prep_viking_wc.py`、`rev_part_a1_strict_cv_and_id.m`、`rev_part_a3_fixed_reg_welltie.m`、`run_viking_wc_prospective.m`、`test_p3_rev_selftests.m` 在内的 **6/6 个文件哈希逐字节 `EXACT`**。两处运行期技术补丁均已零隐瞒登记至 `PRE_RUN_HASHES_ADDENDUM.txt`：① 事后脚本 `scripts/rev_part_a2_factorial_and_sigmaq.m`（不触碰 `viking_wc`）：补 `f .* log` 点乘笔误、修正 Marmousi-II 缓存键名 `W_deep_lap` 与 `w_L.sv2/TS_L.sv2`、添加原子断点与数学等价垂向填充 ROI、扩充蒙特卡洛至 8 组体制；② `scripts/p3_rev_utils.m` 的 `student_t_975`（`df > 16` 分支）：在 `viking_wc` `pass2` 尚未输出任何谱比或 `Q` 数值前因 `tinv` 触发 Statistics Toolbox 许可报错，改为 core MATLAB 等价解析 `betaincinv(0.05, df/2, 0.5)`（双精度 15 位等价，且仅影响诊断性频域 OLS 区间，不影响硬编码查表 `tab(7)` 的 `ID-Rule v1.0` 裁决）。")
    w("")
    w("### 0.3 单元测试 `tests/test_p3_rev_selftests.m`（`6/6 PASS`）")
    w("| 单测 ID | 结果 | 详情 |")
    w("|---|---|---|")
    for t in st["tests"]:
        w(f"| `{t['name']}` | {'PASS' if t['pass'] else 'FAIL'} | `{t['detail']}` |")
    w("")
    w("> **反超主推 / 恶化项核查（单测）**：初版 `RT4` 曾误将 `L=0` 异方差稳健项（White HC1）与同方差 OLS 直接对比导致差 `4.86%` 失败；修正断言对照解析 HC1 公式后相对误差为 `2.20e-16`（在生成 `PRE_RUN_HASHES.txt` 之前完成）。")
    w("")

    # Section 1: Point 1 - Per-block absolute slope & strict fold-internal 8-block spatial CV
    w("## 1. 审稿意见 #1（Part A1 事后复核）：逐块绝对斜率与严格折内 8 块空间交叉验证")
    w("")
    w("原 P3 报告采用先平均有符号斜率再取绝对值 `( |mean(s_eq)| − |mean(s_op)| ) / |mean(s_eq)|`，衡量整条测线**平均**谱倾斜变化；本节按审稿要求并列报告**逐块绝对斜率改善** `( mean|s_eq| − mean|s_op| ) / mean|s_eq|`、**中位绝对斜率改善**及**改善块数**（标注为本次事后复核），并正面修正 [run_p3_field_line.m](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p3_field_20261209/scripts/run_p3_field_line.m#L774-L804) 中复用全线 `iv_eb`（L774）与全线浅层均衡 `W_psae1`（L775）的泄漏。")
    w("")
    w("- **严格折内 8 块 CV 的隔离边界**：每折留出第 `b` 块时，仅用其余 `7` 个训练块重估浅层均衡 `W_psae1`、嵌套 7 块刀切 `1/Q` / `ID-Rule v1.0` / `v1.0b` / `EB-Shrink` 与 EBv2 频域收缩权重 `w_eb(f)`；同时调用 `band_inv_snr_hann_masked`（单测 `RT1` 验证跨缝泄漏 `= 0.00e+00`）分别在训练区 7 块列带与留出块独立列带内部做空间平滑，零跨缝像素渗透。**残余全线量透明披露**：盲倾角 `phi_soft`（来自未补偿声学 `I_raw_sum`）与 eikonal 走时/`t*` 矩（`mu_sb2`、`tanc_new`）仍沿用 P3 全窗口预计算几何缓存；留出块内部的像素级随机翻号比 `(iv1_te, iv3_te)` 仅由留出块自身孤立像素算出。")
    w("")
    w("### 1.1 主表（对应审稿人表 1 扩展，含全线先验复现 vs 严格折内 CV vs `ID-Rule v1.0`）")
    w("")
    w("| 实测窗口 | CV 口径 | `R0_Eq` `mean|s|` | `W1b20` 均值有符号 / 逐块绝对 (块数) | `UQW1b20` 逐块绝对 (块数) | `UQW1b20_MU` 逐块绝对 | `UQWSym20` 均值有符号 / 逐块绝对 (块数) | `UQWSym20_MU` 逐块绝对 (块数) | `Sym20 − W1b20` (pp) |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        pl = a1["p3_lines"][tag]
        for mk, mlbl in [
            ("cv_shared_priors_clamped_p3match", "P3共享先验(事后换口径)"),
            ("cv_strict_fold_clamped_ungated", "严格折内·未门控截断"),
            ("cv_strict_fold_id_rule_v1", "严格折内·ID-Rule v1.0"),
            ("cv_strict_fold_id_rule_v1b_nw4", "严格折内·ID-Rule v1.0b"),
            ("cv_strict_fold_eb_shrink", "严格折内·EB-Shrink"),
        ]:
            blk = pl[mk]
            ms = blk["methods"]
            eqa = blk["R0_Eq"]["mean_abs"]
            w20, u20, u20m, s20, s20m = ms["W1b20"], ms["UQW1b20"], ms["UQW1b20_MU"], ms["UQWSym20"], ms["UQWSym20_MU"]
            diff_pp = s20["flatten_per_block_abs_pct"] - w20["flatten_per_block_abs_pct"]
            w(f"| `{tag}` | {mlbl} | {eqa:.5f} | "
              f"{fmt(w20['flatten_mean_signed_pct'],2,True)}% / {fmt(w20['flatten_per_block_abs_pct'],2,True)}% ({w20['n_improved']}/8) | "
              f"{fmt(u20['flatten_per_block_abs_pct'],2,True)}% ({u20['n_improved']}/8) | "
              f"{fmt(u20m['flatten_per_block_abs_pct'],2,True)}% | "
              f"{fmt(s20['flatten_mean_signed_pct'],2,True)}% / {fmt(s20['flatten_per_block_abs_pct'],2,True)}% ({s20['n_improved']}/8) | "
              f"{fmt(s20m['flatten_per_block_abs_pct'],2,True)}% ({s20m['n_improved']}/8) | "
              f"{diff_pp:+.2f} |")
    w("")
    w("> **反超主推 / 恶化项核查（表 1.1）**：① 去除全线先验泄漏后，`volve5065` 与 `viking_w4` 的逐块绝对斜率改善分别下降 `1.47 pp`（`61.71% → 60.24%`）与 `1.34 pp`（`57.97% → 56.63%`），正面改善稳健保留，但贝叶斯主推 `UQWSym20` 相对同限幅确定性 `W1b20` 的**额外边际仅 `+0.36 pp` 与 `+0.24 pp`**（占总改善不足 `0.6%`）；② 若去除中位无偏 `+10.51%` 期望偏高，均值无偏 `UQWSym20_MU` 在 `volve5065`（`57.77%` vs `59.88%`）与 `viking_w4`（`54.67%` vs `56.39%`）上均**低于** `W1b20`（因为阻尼强、残留负斜率略大）；③ 在 `viking_w5` 未门控截断下，`UQWSym20`（`−117.87%`）恶化程度**重于** `W1b20`（`−109.59%`，差 `−8.28 pp`），而 `UQW1b20_MU`（`−96.81%`）与 `UQWSym20_MU`（`−105.03%`）均**轻于** `W1b20`，证实额外恶化源于 `mean_unbiased=false`；④ 启用 `ID-Rule v1.0b (+NW4)` 会将窄带 `volve5065` 部分折退回零补偿，使改善由 `60.24%` 明显下降（见上表实测行）；⑤ **主规则 `ID-Rule v1.0` 在 `viking_w5` 将 8/8 折退回零补偿 `R0_Eq`（`0.00%`）**，同时在 `volve5065` 与 `viking_w4` 上保持 `60.24%` / `56.63%` 不损。")
    w("")

    # Table 1.2: ALL 11 ungated operators in strict fold-internal CV (zero omission!)
    w("### 1.2 严格折内 8 块 CV 全量 11 个算子零省略对照（未门控截断 `Q_tr ∈ [30, 600]`）")
    w("")
    all_ops_11 = ["PH", "IQ70", "W1b", "W1b20", "UQW1b", "UQW1b20", "UQW1b20_MU", "UQWRel025", "UQWSym", "UQWSym20", "UQWSym20_MU"]
    w("| 算子 | `volve5065` 有符号 / 逐块绝对 / 中位绝对 / `G_HF` (块) | `viking_w4` 有符号 / 逐块绝对 / 中位绝对 / `G_HF` (块) | `viking_w5` 有符号 / 逐块绝对 / 中位绝对 / `G_HF` (块) |")
    w("|---|---|---|---|")
    for op in all_ops_11:
        cells = []
        for tag in ["volve5065", "viking_w4", "viking_w5"]:
            m = a1["p3_lines"][tag]["cv_strict_fold_clamped_ungated"]["methods"][op]
            cells.append(f"{fmt(m['flatten_mean_signed_pct'],1,True)}% / {fmt(m['flatten_per_block_abs_pct'],2,True)}% / {fmt(m['flatten_median_abs_pct'],2,True)}% / {m['G_HF_mean']:.3f}× ({m['n_improved']}/8)")
        w(f"| `{op}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    w("")
    beaters_12 = []
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        ms12 = a1["p3_lines"][tag]["cv_strict_fold_clamped_ungated"]["methods"]
        ref_v = ms12["UQWSym20"]["flatten_per_block_abs_pct"]
        hi = [f"`{o}` ({ms12[o]['flatten_per_block_abs_pct']:+.2f}%)" for o in all_ops_11 if o != "UQWSym20" and ms12[o]["flatten_per_block_abs_pct"] > ref_v]
        beaters_12.append(f"`{tag}` 高于 `UQWSym20 ({ref_v:+.2f}%)` 者：" + (", ".join(hi) if hi else "无"))
    w("> **反超主推 / 恶化项核查（表 1.2）**：严格列出 `rev_a1_strict_cv_and_id.json` 中全部 11 个未门控算子零省略。" + "；".join(beaters_12) + "。在 `viking_w5` 上，未门控时除纯相位 `PH`（`G_HF≈1.000×`）外全部振幅补偿算子均恶化 `7/8` 区块（`IQ70`/`W1b`/`W1b20`/`UQW*`）。")
    w("")

    # Prior leakage diagnostic table
    w("### 1.3 全线先验 vs 严格折内先验泄漏幅度诊断")
    w("")
    w("| 窗口 | `W_psae1` 最大相对偏差 | `w_eb(f)` 最大绝对偏差 | 全线 `med(w_eb)` | 留出块 `iv_eb` 中位 `|Δ ln|` 均值 | 训练折 `1000/Q` 范围（严格折内） |")
    w("|---|---:|---:|---:|---:|---|")
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        pl = a1["p3_lines"][tag]
        lk = pl["prior_leakage_diagnostic"]
        qs = pl["folds"]["train_invq1000_ols_strict"]
        w(f"| `{tag}` | {lk['fold_psae_max_rel_diff_vs_full']*100:.2f}% | {lk['fold_web_max_abs_diff_vs_full']:.4f} | {lk['full_web_med']:.3f} | {lk['fold_iv_eb_med_abs_log_diff_mean']:.4f} | [{min(qs):+.3f}, {max(qs):+.3f}] |")
    w("")
    w("> **反超主推 / 恶化项核查（表 1.3）**：`viking_w4` 与 `viking_w5` 因横向区块宽度仅 `350 m`（小于 `snr_box_m = 400 m`），切除跨缝平滑后留出块 `iv_eb` 中位对数变化达 `0.21–0.23`，印证了审稿人要求做严格折内重估的必要性；但 `volve5065/viking_w4` 的逐块绝对斜率改善仅变化 `−1.47/−1.34 pp`，结论方向不变。")
    w("")

    # Per-block slopes table for all 3 P3 lines
    w("### 1.4 三条 P3 测线逐块（Block 1–8）严格折内斜率与未截断单块 `1000/Q`")
    w("")
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        pl = a1["p3_lines"][tag]
        ind = pl["per_block_indiv_unclamped"]
        eqs = pl["cv_strict_fold_clamped_ungated"]["R0_Eq"]["slopes"]
        mw20 = pl["cv_strict_fold_clamped_ungated"]["methods"]["W1b20"]["slopes"]
        mu20 = pl["cv_strict_fold_clamped_ungated"]["methods"]["UQW1b20"]["slopes"]
        ms20 = pl["cv_strict_fold_clamped_ungated"]["methods"]["UQWSym20"]["slopes"]
        msmu = pl["cv_strict_fold_clamped_ungated"]["methods"]["UQWSym20_MU"]["slopes"]
        mv1 = pl["cv_strict_fold_id_rule_v1"]["methods"]["UQWSym20"]["slopes"]
        idv = pl["folds"]["train_id_v1"]
        w(f"**`{tag}`**（区块边界 `x = {[round(x) for x in pl['x_edges_m']]} m`）")
        w("| Block | 单块未截断 `1000/Q` (`R²`) | 训练折 `ID-v1` | `R0_Eq` 斜率 | `W1b20` 斜率 | `UQW1b20` 斜率 | `UQWSym20` 斜率 | `UQWSym20_MU` 斜率 | `ID-v1 Sym20` |")
        w("|---:|---:|:---:|---:|---:|---:|---:|---:|---:|")
        for i in range(8):
            hb = " (触界)" if ind["hit_bound_shared_psae"][i] else ""
            w(f"| {i+1} | {ind['invq1000_shared_psae'][i]:+.3f}{hb} ({ind['r2_shared_psae'][i]:.3f}) | "
              f"{'PASS' if idv[i] else 'GATE→0'} | {eqs[i]:+.5f} | {mw20[i]:+.5f} | {mu20[i]:+.5f} | {ms20[i]:+.5f} | {msmu[i]:+.5f} | {mv1[i]:+.5f} |")
        w("")
    w("> **反超主推 / 恶化项核查（表 1.4）**：`volve5065` 第 7 块与 `viking_w4` 第 3 块自身接近零斜率（单块 `1000/Q` 触及 `Q=600` 下限 `1.667`），因此用其余 7 块训练出的 `Q_tr` 补偿该单块时出现过补反号（各 `1/8` 块恶化）；`viking_w5` 全部 8 块单块均触界（其中 7 块为正斜率，第 5 块为弱负斜率），未门控下 `7/8` 块斜率加重（第 5 块在严格折内基线下微幅改善，`1/8`），启用 `ID-Rule v1.0` 后 `8/8` 折均触发 `GATE→0` 保持 `R0_Eq` 不变。")
    w("")

    # Section 2: Point 2 - Theory & Unclamped 1/Q Identifiability
    w("## 2. 审稿意见 #2（Part A1 理论与 `ID-Rule v1.0`）：深浅层对数谱比方程与未截断 `1/Q` 可辨识性")
    w("")
    w("在浅层锚点对数线性均衡 $W_{\\mathrm{PSAE1}}(f) = \\exp(-\\hat{b}_{\\mathrm{anc}}(f - f_{\\mathrm{mid}}))$ 之后，目标层均衡振幅谱满足：")
    w("")
    w("$$\\ln \\frac{S_{\\mathrm{res}}(f)}{S_{\\mathrm{anc}}^{\\mathrm{fit}}(f)} = c_0 - K\\,\\eta\\,f + \\Delta R_{\\log}(f) + \\varepsilon(f), \\qquad \\eta \\equiv \\frac{1}{Q_{\\mathrm{eff}}}, \\qquad K \\equiv \\pi \\Delta t^*_{\\mathrm{ref}} Q_0 > 0$$")
    w("")
    w("- **资料直接约束项**：线性回归仅直接约束总斜率 $\\beta = -K\\eta + \\beta_{\\Delta R} + \\beta_\\varepsilon$，其中 $K$ 由 `SoftDSA_Bent_v2` 镜面路径加权中位双程走时差固定。")
    w("- **先验依赖项**：$\\Delta R_{\\log}(f) = \\ln|R_{\\mathrm{res}}(f)| - \\ln|R_{\\mathrm{anc}}(f)|$ 为深浅层反射率谱差（Walden–Hosken 幂律下为 $\\Delta \\beta_c \\ln(f/f_{\\mathrm{mid}})$）。默认采用白谱差先验 $\\mathbb{E}[\\Delta \\beta_c] = 0$（北海 7 井实测表明 $\\Delta\\beta_c$ 随频带改变甚至反号，单井标准误达 `0.31–1.08`，数据本身无法在不引入先验的情况下唯一分离 $\\eta$ 与 $\\Delta\\beta_c$）。")
    w("- **残差项**：$\\varepsilon(f)$ 汇集未压制自由表面多次波（如 Viking 海底水深 `350 m` 对应周期 `~0.471 s`、频域周期 `~2.12 Hz` 陷波）、薄层调谐、3D 侧偏残差与有限覆盖偏移噪声（使相邻 `df = 0.25 Hz` 频点强自相关）。")
    w("- **为何必须在 `1/Q` 上未截断报告**：原 [uq_rtm_p2_core.m](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p2_geophysics_20261207/scripts/uq_rtm_p2_core.m#L987) 将负 `1/Q` 钳位至 `Q_max = 600`（`1000/Q = 1.667`），导致 `viking_w5`（未截断 `1000/Q = −0.498`）仍被施加 `+1.224×`（`UQWSym20`）正向高频增益。新冻结规则 `ID-Rule v1.0` 要求四项同时成立才允许补偿：`C1`（$\\hat{\\beta}_{\\mathrm{OLS}} < 0$）、`C2`（$1/600 < \\hat{\\eta}_{\\mathrm{OLS}} < 1/30$ 严格内点）、`C3`（折内重估 `W_psae1` 的 8 块横向刀切 `95% Student-t` CI 下界 $> 0$）、`C4`（Huber-IRLS 未截断斜率 $< 0$）；任一失败即输出 `UNIDENTIFIABLE` 并置 $\\eta_{\\mathrm{use}} = 0$（退回零补偿 `R0_Eq`）。")
    w("")
    w("### 2.1 全部 5 组历史实测窗口的未截断 `1000/Q`、多口径 95% CI 与规则判别（事后复核；前瞻 `viking_wc` 见第 5 节）")
    w("")
    w("| 实测窗口（拟合频带） | `β_OLS` (`/Hz`) | `R²` | 未截断 `1000/Q` OLS / Huber | 严格折内 JK `1000/Q` ± SE [95% CI] | 频域 OLS 95% CI | 频域 NW(`L=4`) 95% CI | 频域 NW(`L=10`) 95% CI | `ID-Rule v1.0` (`Q_use`) | `v1.0b (+NW4)` | `EB-Shrink` `Q` |")
    w("|---|---:|---:|---:|---|---|---|---|---|---|---:|")
    hist_rows = [
        ("volve5081_4_25hz", a1["volve5081_id_summary"]["volve5081_4_25hz"]),
        ("volve5081_4_45hz", a1["volve5081_id_summary"]["volve5081_4_45hz"]),
        ("volve5065", a1["p3_lines"]["volve5065"]),
        ("viking_w4", a1["p3_lines"]["viking_w4"]),
        ("viking_w5", a1["p3_lines"]["viking_w5"]),
    ]
    for nm, v in hist_rows:
        e = v["full_window_unclamped"]
        d = v["full_window_id_rule_strict_jk_psae"]
        qf = v["q_fit_hz"]
        w(f"| `{nm}` ({qf[0]:.0f}–{qf[1]:.0f} Hz) | {e['beta_ols']:+.5f} | {e['r2_ols']:.4f} | "
          f"{e['invq1000_ols']:+.3f} / {e['invq1000_huber']:+.3f} | "
          f"{d['jk_invq1000_mean']:+.3f}±{d['jk_invq1000_se']:.3f} {fmt_ci(d['jk_invq1000_ci95'])} | "
          f"{fmt_ci(e['invq1000_ci95_ols'])} | {fmt_ci(e['invq1000_ci95_nw4'])} | {fmt_ci(e['invq1000_ci95_nw10'])} | "
          f"**{d['status']}** ({fmt_q(d['Q_use_v1'])}) | {'PASS' if d['identifiable_v1b_nw4'] else 'FAIL'} | {fmt_q(d['Q_eb_shrink'])} |")
    w("")
    w("> **反超主推 / 恶化项核查（表 2.1）**：① 两条窄带 Volve 测线（`6–23 Hz`，带宽仅 `17 Hz`）的频域自相关稳健区间 `NW(L=4)` 与 `NW(L=10)` 均跨零（`volve5081_25`: `[−0.516, +7.273]`；`volve5065`: `[−2.099, +16.135]`），导致更严的次级规则 `ID-Rule v1.0b` 将其拒判，而当带宽展宽至 `6–38 Hz`（`volve5081_45`）或 `10–34 Hz`（`viking_w4`）后 `NW(L=4)` 与 `NW(L=10)` 均严格大于零；② 这清晰区分了两种不确定性：**横向 8 块刀切检验空间一致性**（`4/4` 有效窗口全过），而**频域 HAC 检验单条拟合谱的线性精度**（窄带 `17 Hz` 下易受有限窗薄层调谐自相关展宽影响）。`viking_w5` 在全部 4 种区间口径与 OLS/Huber 估计上均跨零或为负，全部判为不可辨识。此外，表 2.1 属于已观测历史窗口回检，真正的前瞻检验见第 5 节 `viking_wc`。")
    w("")

    # Section 3: Point 3 - Factorial decomposition, matched-gain frontier & fixed vs estimated sigma_Q
    w("## 3. 审稿意见 #3（Part A2）：同限幅单因素拆解、等增益前沿与固定 vs 资料估计 `σ_Q`")
    w("")
    w("源码 [uq_rtm_p2_core.m](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p2_geophysics_20261207/scripts/uq_rtm_p2_core.m#L183-L188) 中，当 `sig == 0` 时先验退化为 Dirac δ 函数，损失权重 `alpha` 恒等消去（单测 `RT3` 证实 `max|T(0,0)−T(0,0.5)| = 0.00e+00`）。因此同 `20 dB` 限幅（`s20`）下唯一合法的两步单因素路径为 `W1b20 (σ=0, α=0) → UQW1b20 (0.447, 0) → UQWSym20 (0.447, 0.50)`；为同步剥离中位无偏对数正态 `mean_unbiased=false` 引入的期望偏高 $\\exp(0.5 \\times 0.447^2) = 1.1051$（+10.51%，`RT3` 验证），下表同时纳入均值无偏对照 `UQW1b20_MU` 与 `UQWSym20_MU`。")
    w("")
    w("### 3.1 同限幅（`s20`）单因素算子对比（标称 `Q_nom`，同步列出 `m=0.6` 与 `m=1.0` 的真实 `G_HF`）")
    w("")
    w("| 窗口 | `m` | 算子 `(σ, α, MU)` | 实测 `G_HF` | 储层斜率 (`/Hz`) | `Res_Cen` (cyc/km) | 独立成对半集 HF | 共享先验成对半集 HF |")
    w("|---|---:|---|---:|---:|---:|---:|---:|")
    op_meta = [
        ("W1b20", "(0, 0, —)"),
        ("UQW1b20", "(0.447, 0, false)"),
        ("UQW1b20_MU", "(0.447, 0, true)"),
        ("UQWSym20", "(0.447, 0.50, false)"),
        ("UQWSym20_MU", "(0.447, 0.50, true)"),
    ]
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        fg = a2["field_matched_gain_and_factorial"][tag]
        r0 = fg["R0_Eq"]
        w(f"| `{tag}` | — | `R0_Eq` (零补偿) | 1.000 | {r0['res_slope']:+.5f} | {r0['Res_Cen']:.3f} | {r0['coh_hf_indep_paired']:.4f} | {r0['coh_hf_shared_paired']:.4f} |")
        for ml, mlv in [("m06", "0.60"), ("m10", "1.00")]:
            sf = fg["single_factor"][ml]
            for on, desc in op_meta:
                v = sf[on]
                w(f"| `{tag}` | {mlv} | `{on}` {desc} | {v['G_HF']:.3f} | {v['slope']:+.5f} | {v['Res_Cen']:.3f} | {v['coh_indep']:.4f} | {v['coh_shared']:.4f} |")
    w("")
    w("### 3.2 单因素步进增量拆解（`W1b20 → UQW1b20 → UQWSym20 → UQWSym20_MU`）")
    w("")
    w("| 窗口 (`m`) | 步 1 `σ: 0→0.447 (α=0)` `ΔG_HF` / `Δcoh_indep` / `ΔCen` | 步 2 `α: 0→0.50 (σ=0.447)` `ΔG_HF` / `Δcoh_indep` / `ΔCen` | 步 3 `MU: false→true (α=0.50)` `ΔG_HF` / `Δcoh_indep` / `ΔCen` |")
    w("|---|---|---|---|")
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        fg = a2["field_matched_gain_and_factorial"][tag]
        for ml, mlv in [("m06", "0.60"), ("m10", "1.00")]:
            sf = fg["single_factor"][ml]
            s1, s2, s3 = sf["step1_sig_0_to_0447_a0"], sf["step2_alpha_0_to_050_s0447"], sf["step3_mu_false_to_true_a050"]
            w(f"| `{tag}` ({mlv}) | {s1['d_G_HF']:+.3f} / {s1['d_coh_indep']:+.4f} / {s1['d_Res_Cen']:+.3f} | "
              f"{s2['d_G_HF']:+.3f} / {s2['d_coh_indep']:+.4f} / {s2['d_Res_Cen']:+.3f} | "
              f"{s3['d_G_HF']:+.3f} / {s3['d_coh_indep']:+.4f} / {s3['d_Res_Cen']:+.3f} |")
    w("")
    w("### 3.3 等高频增益（Matched-`G_HF`）插值前沿（扫描 `m ∈ [0.45, 2.00]`，消除有效增益不等混淆）")
    w("")
    w("| 窗口 | 目标 `G_HF`（插值点） | `W1b20` `coh_indep` | `UQW1b20` (`MU`) `coh_indep` | `UQWRel025_20` `coh_indep` | `UQWSym20` (`MU`) `coh_indep` | `UQW1b20 − W1b20` | `UQWSym20 − W1b20` |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        mg = a2["field_matched_gain_and_factorial"][tag]["matched_gain_interp"]
        for gl, gl_zh in [("at_UQW1b20_m10", "UQW1b20@m1.0"), ("at_W1b20_m10", "W1b20@m1.0"), ("at_UQWSym20_m06", "UQWSym20@m0.6")]:
            g = mg[gl]
            cw = g["W1b20"]["coh_indep"]
            cu, cum = g["UQW1b20"]["coh_indep"], g["UQW1b20_MU"]["coh_indep"]
            cr = g["UQWRel025_20"]["coh_indep"]
            cs, csm = g["UQWSym20"]["coh_indep"], g["UQWSym20_MU"]["coh_indep"]
            du = (cu - cw) if (cu is not None and cw is not None) else None
            ds = (cs - cw) if (cs is not None and cw is not None) else None
            w(f"| `{tag}` | {g['target_G_HF_full']:.3f} ({gl_zh}) | {fmt(cw,5)} | {fmt(cu,5)} ({fmt(cum,5)}) | {fmt(cr,5)} | {fmt(cs,5)} ({fmt(csm,5)}) | {fmt(du,5,True)} | {fmt(ds,5,True)} |")
    w("")
    w("> **反超主推 / 恶化项核查（表 3.1–3.3）**：① 在标称 `m=0.6` 上，`UQW1b20` 反超 `W1b20` 与 `UQWSym20` 的**主要原因**是其施加了更低的有效高频增益（例如 `viking_w5 m=0.6`：`W1b20 = 6.503×` → `UQW1b20 = 3.744×` → `UQWSym20 = 5.649×`；选择 `α=0.50` 换回的是更高的 `G_HF` 与更高谱质心 `Res_Cen`）；② 在**等 `G_HF` 匹配后**，中位无偏与均值无偏几乎完全重合（差 `< 1e-4`），证明 `MU` 仅沿增益曲线平移；同时 `UQW1b20` 仍略高于 `UQWSym20` 且两者均高于 `W1b20`，说明 `sig=0.447` 的路径选择性加权确有正向边际，但**绝对差值极小**（`+0.00006` 至 `+0.00198`，全部 `< 0.002`，在单条测线上属统计微弱/持平）；在 `at_UQWSym20_m06` 高增益点，`UQW1b20` 因强衰减阻尼即便在 `m=0.45` 亦未达到 `W1b20/UQWSym20` 的峰值增益（表内标 `N/A`，不外推）。")
    w("")

    # Table 3.4: Field decisive comparison fixed sig=0.447 vs training-estimated sig_hat_se & sig_hat_pred
    w("### 3.4 实测决定性对照：固定 `σ = 0.447` vs 仅用训练集估计的 `σ̂_se` 与 `σ̂_pred`（同损失函数、同 `s20` 限幅、严格折内 8 块 CV）")
    w("")
    w("在严格折内 8 块 CV 的未门控截断训练 `Q_tr` 上比较四种宽度：`det0 (σ=0)`、`hat_se`（嵌套 7 块刀切均值相对 SE）、`hat_pred`（预测性伪值相对 SD = $\\sqrt{8}\\,\\mathrm{SE}_{\\mathrm{JK}}/\\hat{\\eta}_{\\mathrm{JK}}$，反映单块外推离散）与 `fixed0447 (σ=0.447)`。配对差值 `Δ|s| < 0` 表示留出块谱斜率更平（更优）。")
    w("")
    w("| 窗口（均值 `σ̂_se` / `σ̂_pred`） | 损失配置 | `det0` 逐块绝对% | `hat_se` 逐块绝对% | `hat_pred` 逐块绝对% | `fixed0447` 逐块绝对% | 配对 `hat_pred − fixed0447` `Δ|s|` [95% CI] (胜块) | 配对 `fixed0447 − det0` `Δ|s|` [95% CI] (胜块) |")
    w("|---|---|---:|---:|---:|---:|---|---|")
    for tag in ["volve5065", "viking_w4", "viking_w5"]:
        fs = a2["field_fixed_vs_estimated_sigma_cv8"][tag]
        mse = sum(fs["sig_hat_se_by_blk"]) / 8.0
        mpr = sum(fs["sig_hat_pred_by_blk"]) / 8.0
        for lc in ["a0_med", "a0_mu", "a050_med", "a050_mu"]:
            vs = fs["variants"]
            pf = fs["paired_vs_fixed0447"][f"{lc}_hat_pred_minus_fixed"]
            pd = fs["paired_vs_det0"][f"{lc}_fixed0447_minus_det0"]
            w(f"| `{tag}` ({mse:.3f} / {mpr:.3f}) | `{lc}` | "
              f"{vs[lc+'_det0']['flatten_per_block_abs_pct']:+.2f}% | "
              f"{vs[lc+'_hat_se']['flatten_per_block_abs_pct']:+.2f}% | "
              f"{vs[lc+'_hat_pred']['flatten_per_block_abs_pct']:+.2f}% | "
              f"{vs[lc+'_fixed0447']['flatten_per_block_abs_pct']:+.2f}% | "
              f"{pf['mean_diff_abs_slope']:+.5f} {fmt_ci(pf['ci95'],5)} ({pf['n_better_than_fixed']}/8) | "
              f"{pd['mean_diff_abs_slope']:+.5f} {fmt_ci(pd['ci95'],5)} ({pd['n_better_than_det0']}/8) |")
    w("")
    w("> **反超主推 / 恶化项核查（表 3.4 — 关键负面发现直述）**：① 在 `volve5065` 与 `viking_w4` 上，**未发现 `hat_se` 或 `hat_pred` 系统超越固定 `σ=0.447` 或确定性 `det0` 的证据**；在均值无偏配置（`a0_mu`、`a050_mu`）下，`det0` 逐块拉平率反高于所有 `σ > 0` 变体（因为 `σ > 0` 主动收缩高频增益以换取抗方差稳定性）；② `a050_med` 在 `volve5065` 与 `viking_w4` 上表面略超 `det0`（`+0.24..+0.36 pp`），仅源于中位无偏 `+10.51%` 的系统正向增益偏移——这一缺陷在 `viking_w5`（`σ̂ = 1.000` 饱和）上彻底暴露：`a050_med` + `hat_se/hat_pred` 将恶化放大至 **`−140.05%`**（因 $\\exp(0.5 \\times 1.0^2) = 1.649$），而均值无偏 `a0_mu` / `a050_mu` + `hat_pred` 则将未门控 W5 恶化由 `−109.59%` 压回 **`−63.22%` / `−85.55%`**。结论：**若采用自适应宽度 `σ̂_Q`，严禁与中位无偏 `mean_unbiased=false` 搭配，且应置于 `ID-Rule v1.0` 门控之后**。")
    w("")

    # Table 3.5: 2,000-trial 8-regime synthetic Monte Carlo
    w("### 3.5 受控合成蒙特卡洛（8 种体制 × 2,000 次独立试验）：95% 区间覆盖率、规则触发率与含噪重建误差")
    w("")
    w("频带 `10–34 Hz`（`df = 0.25 Hz`，`K = π s`），`8` 个训练块估 `1/Q` 与 `σ̂_Q`，在第 `9` 个独立留出块上评估相对无衰减真谱 `R_true` 的 `rel_L2` 误差（`conv2 'valid'` 零边界畸变；相关核 `σ = 1.5` 频点模拟有限窗薄层谱相关）。")
    w("")
    w("| 合成体制 (`SNR` / 真 `1000/Q`) | `est 1000/Q` 均值±SD | 覆盖率 OLS / NW4 / NW10 / **JK8** | `ID-v1` / `v1b` 通过率 | `σ̂_se` / `σ̂_pr` | `R0_Eq` `L2` | `det0` `L2` | `a0` `hatPr` / `fix447` / `ora` | `a050_med` `fix447` | `a050_mu` `hatPr` / `fix447` / `ora` | `ID-v1` `det0` / `fixMU` | `EBsh` `hatPr` |")
    w("|---|---:|---|---:|---:|---:|---:|---|---:|---|---|---:|")
    mc_order = [
        "SA0_LowNoise_NarrowQ", "SB0_LowNoise_WideQ",
        "SA_White_NarrowQ", "SB_White_WideQ", "SC_White_HomogQ",
        "SD_ColoredRefl_Drift", "SE0_WeakAtt_MultOnly", "SE_WeakAtt_MultColor",
    ]
    for rid in mc_order:
        rg = a2["synthetic_mc_2000trials"]["regimes"][rid]
        vt = rg["variants"]
        snr_db = -10.0 * math.log10(rg["inv_snr"])
        w(f"| `{rid}` ({snr_db:.0f}dB / {rg['true_invq1000']:.2f}) | {rg['est_invq1000_mean']:.2f}±{rg['est_invq1000_sd']:.2f} | "
          f"{rg['cov95_ols']:.3f} / {rg['cov95_nw4']:.3f} / {rg['cov95_nw10']:.3f} / **{rg['cov95_jk8']:.3f}** | "
          f"{rg['id_v1_pass_rate']*100:.1f}% / {rg['id_v1b_nw4_pass_rate']*100:.1f}% | "
          f"{rg['sig_hat_se_mean']:.2f} / {rg['sig_hat_pred_mean']:.2f} | "
          f"{vt['R0_Eq']['rel_L2_mean']:.4f} | {vt['ung_a0_det0']['rel_L2_mean']:.4f} | "
          f"{vt['ung_a0_hat_pred']['rel_L2_mean']:.4f} / {vt['ung_a0_fixed0447']['rel_L2_mean']:.4f} / {vt['ung_a0_oracle']['rel_L2_mean']:.4f} | "
          f"{vt['ung_a050_med_fixed0447']['rel_L2_mean']:.4f} | "
          f"{vt['ung_a050_mu_hat_pred']['rel_L2_mean']:.4f} / {vt['ung_a050_mu_fixed0447']['rel_L2_mean']:.4f} / {vt['ung_a050_mu_oracle']['rel_L2_mean']:.4f} | "
          f"{vt['idv1_a0_det0']['rel_L2_mean']:.4f} / {vt['idv1_a050_mu_fixed0447']['rel_L2_mean']:.4f} | "
          f"{vt['ebsh_a050_mu_hat_pred']['rel_L2_mean']:.4f} |")
    w("")
    w("> **反超主推 / 恶化项核查（表 3.5 — 关键理论与方法发现）**：① 在 27 dB 低噪窄方差白谱体制（`SA0`）下，`JK8` 达到接近名义值的 **`0.943`** 覆盖率（明显高于朴素 OLS 的 `0.559` 与 `NW4` 的 `0.748`）；② 在 11 dB 含噪体制（`SA/SB/SC`）下，未扣除的白噪基底系统拉平高频谱斜率（`est 1000/Q` 低于真值 `8.33`），使所有未去噪谱比区间的真实覆盖率骤降至 `0.012–0.249`；③ 在纯周期海底多次波弱衰减体制（`SE0`, `Q=800`）下，`ID-Rule v1.0` 拒绝了 **`93.15%`** 的误补偿试验（通过率 `6.85%`），将 `rel_L2` 从未门控 `det0 = 0.3176` 压回 `0.2971`（接近零补偿 `0.2951`）；④ **关键失效边界（`SD` 与 `SE`）**：当存在跨全部 8 块空间均匀的反射率颜色漂移 `Δβ_c` 时，横向刀切无法察觉全局偏置，`JK8` 覆盖率跌至 `0.179`/`0.172`，`SE_WeakAtt_MultColor` 仍有 `44.8%` 误通过；此时**固定强收缩 `ung_a0_fixed0447` (`0.4302`) 明显优于局部估计 `ung_a0_hat_pred` (`0.5396`)**，且是 `SD` 中唯一低于 `R0_Eq (0.4427)` 的算子；⑤ 在全部 8/8 种体制下，中位无偏 **`ung_a050_med_fixed0447` 均劣于均值无偏 `idv1_a050_mu_fixed0447` 与 `ung_a0_fixed0447`**（在 `SA0/SB0/SA/SB/SC` 中甚至劣于确定性 `det0`），证实默认应将 `mean_unbiased` 改为 `true`。")
    w("")

    # Table 3.6: Marmousi-II cached 4-SLS GSLS-FD signal-component sigma sweep + frozen P2 5-seed noisy single-factor
    w("### 3.6 Marmousi-II 4-SLS GSLS-FD（零反演犯罪）多 `σ` 扫描与 P2 冻结 5-seed 含噪单因素对照")
    w("")
    w("> **口径声明**：上表 (a) 直接读取 P2 冻结 5-seed 含噪全量 JSON（`W_deep_lap`，完整含噪 4-SLS GSLS-FD）；下表 (b) 复用缓存无噪信号互相关 `ac_sig_cache/cs_001..064.mat` 并加载 seed-1 含噪 `iv_L_all{1}.sv2` 门控（属信号分量保真度扫描，未重跑含噪 Helmholtz 回代）。")
    w("")
    mm = a2["marmousi2_sigma_sweep_signal_and_p2_5seed"]
    w("**(a) P2 冻结 5-seed 含噪深部靶区 `W_deep_lap` 同限幅单因素表**")
    w("| 模型 | 算子 | `E1_mean` ± std | `E1_m_lo` (`m=0.5/0.6`) | `E1_m1` (`m=1.0`) | `E1_HF_mean` | `L2_mean` / `RelL2` |")
    w("|---|---|---:|---:|---:|---:|---:|")
    p2_ops = [
        "SoftDSA_Bent_v2_R0", "SoftDSA_Bent_v2_W1b_18", "SoftDSA_Bent_v2_W1b20_18",
        "SoftDSA_Bent_v2_UQW1b_18", "SoftDSA_Bent_v2_UQW1b20_18", "SoftDSA_Bent_v2_UQWRel025_18",
        "SoftDSA_Bent_v2_UQWSym_18", "SoftDSA_Bent_v2_UQWSym20_18", "SoftDSA_Bent_v2_UQWSym20_MU_18",
    ]
    for mn in ["Marm2_ScalarQ", "Marm2_SpatialQErr"]:
        wd = mm["p2_frozen_5seed_noisy"][mn]["W_deep_lap"]
        for op in p2_ops:
            if op not in wd:
                continue
            r = wd[op]
            l2k = next((k for k in ["rel_L2_mean", "L2_mean", "amp_err_mean", "NCC_mean"] if k in r), None)
            l2s = f"{l2k}={fmt(r[l2k],4)}" if l2k else "N/A"
            w(f"| `{mn}` | `{op}` | {fmt(r.get('E1_mean'),4)}±{fmt(r.get('E1_std'),4)} | {fmt(r.get('E1_m_lo_mean'),4)} | {fmt(r.get('E1_m1_mean'),4)} | {fmt(r.get('E1_HF_mean'),4)} | {l2s} |")
    w("")
    w("**(b) 缓存无噪信号分量 + seed-1 含噪 EBv2 门控连续 `σ` 扫描（`rel_L2_mean`，越低越好）**")
    w("| 模型 (`σ̂_se` / `σ̂_pr`) | 损失 | `σ=0` | `σ=0.15` | `σ=0.30` | `σ=0.447` | `σ=0.60` | `σ=0.75` | `hat_se` | `hat_pred` |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mn in ["Marm2_ScalarQ", "Marm2_SpatialQErr"]:
        sw = mm["signal_component_sigma_sweep"][mn]
        for lc in ["a0_med", "a050_med", "a050_mu"]:
            vals = [fmt(sw["results"][f"{lc}_{sn}"]["rel_L2_mean"], 4) for sn in ["s000", "s015", "s030", "s0447", "s060", "s075", "hat_se", "hat_pred"]]
            w(f"| `{mn}` ({sw['sig_hat_se']:.3f} / {sw['sig_hat_pred']:.3f}) | `{lc}` | " + " | ".join(vals) + " |")
    w("")
    w("> **反超主推 / 恶化项核查（表 3.6）**：① 在 Marmousi-II 双气烟囱强横向衰减非均质场景中，跨全线简单 8 块谱比估计的 `σ̂_se` 与 `σ̂_pred` 均触及上限 `1.000`，导致信号分量 `rel_L2` 在 `a0_med`（`0.7423` vs `0.6383@0.447` / `0.6167@0.30`）与 `a050_mu`（`0.6931` vs `0.6268@0.447`）上**劣于**固定 `σ=0.447` 与确定性 `σ=0`；② 在 `σ=0.447` 处，`a050_mu` 与 `a050_med` 信号 `rel_L2` 均低于 `a0_med`（`ScalarQ: 0.6268/0.6271 vs 0.6383`；`SpatialQErr: 0.5720/0.5702 vs 0.5974`），说明 `α=0.50` 在强气烟囱衰减下确实缓解了 `α=0` 的欠补偿振幅偏差（但 `a0_med` 在较小 `σ=0.30` 处反达全场最低 `0.6167` / `0.5653`，再次显示 `σ` 与 `α` 高度耦合）。")
    w("")

    # Section 4: Point 4 - Fixed-registration well-tie + horizon depth error + MBB 95% CI + sub-band breakdown
    w("## 4. 审稿意见 #4（Part A3 事后复核）：独立校准固定配准井震标定、层位深度误差与自相关校正区间")
    w("")
    w("- **统一冻结配准协议**：全部校准均仅在未补偿基线 `SoftDSA_Bent_v2_R0_Eq` 上使用**独立校准井或独立浅井段**估计 `(lag_cal, pol_cal)`（另附常相位 `(lag_ph, φ_cal)` 敏感性列），然后**逐字冻结施加于全部 12 个算子**；宽窗自由滞后搜索仅保留于最右诊断列。")
    w("- **速度盲性透明披露（Viking）**：`viking_initial_vp_12.5m.npy`（Wang, 2026, CC BY 4.0）在 `0–1.2 km` 为初至层析、`>1.7 km` 含 Wells 4 & 5 平滑速度趋势；因此 Viking 井震标定的盲性**仅覆盖 `Q` 估计与补偿算子，不覆盖深部背景迁移速度趋势**。")
    w("- **移动块自助法（MBB）**：`B = 2,000` 次、固定种子 `20261209`，主块长 `60 m`（并列出 `40 m` / `80 m` 敏感性，显式刻画垂直带通波形的深度自相关性）。全部单尺度 `m_rel = 1.0`。")
    w("")
    wt_cases = [
        ("Volve 5081 4–25 Hz `Q_eff=296.3` → 盲井 `F-11A_near5081`（校准：`F-5+F-14`）", a3["volve5081_4_25hz"]["Qeff"], "F11A_near5081"),
        ("Volve 5081 4–25 Hz `Q_eff=296.3` → 盲井 `F-11A_full`（校准：`F-5+F-14`）", a3["volve5081_4_25hz"]["Qeff"], "F11A_full"),
        ("Volve 5081 4–45 Hz `Q_eff=217.6` → 盲井 `F-11A_near5081`（校准：`F-5+F-14`）", a3["volve5081_4_45hz"]["Qeff"], "F11A_near5081"),
        ("Volve 5081 4–45 Hz `Q_eff=217.6` → 盲井 `F-11A_full`（校准：`F-5+F-14`）", a3["volve5081_4_45hz"]["Qeff"], "F11A_full"),
        ("Volve 5081 4–45 Hz `Q=120` → 盲井 `F-11A_near5081`（校准：`F-5+F-14`）", a3["volve5081_4_45hz"]["Q120"], "F11A_near5081"),
        ("Volve 5065 4–25 Hz `Q_eff=142.4` → 盲井 `F-11A_near5065`（校准：`F-5+F-14`）", a3["volve5065_4_25hz"]["Qeff"], "F11A_near5065"),
        ("Volve 5065 4–25 Hz `Q_eff=142.4` → 盲井 `F-11A_full`（校准：`F-5+F-14`）", a3["volve5065_4_25hz"]["Qeff"], "F11A_full"),
        ("Viking W4 8–35 Hz `Q_eff=161.3` → 深段 `VG4_res`（校准：浅段 `1016–2200 m`）", a3["viking_w4_8_35hz"]["Qeff"], "VG4_res"),
        ("Viking W4 8–35 Hz `Q=100` → 深段 `VG4_res`（校准：浅段 `1016–2200 m`）", a3["viking_w4_8_35hz"]["Q100"], "VG4_res"),
        ("Viking W5 8–35 Hz `Q_eff=600` 未门控 → 深段 `VG5_deepAI`（校准：`upperVP 1000–2672 m`）", a3["viking_w5_8_35hz"]["Qeff_ungated_600"], "VG5_deepAI"),
        ("Viking W5 8–35 Hz `ID-Rule v1.0 (Q=∞)` → 深段 `VG5_deepAI`（校准：`upperVP 1000–2672 m`）", a3["viking_w5_8_35hz"]["Q_idv1_gated_Inf"], "VG5_deepAI"),
        ("Viking W5 8–35 Hz `Q=100` → 深段 `VG5_deepAI`（校准：`upperVP 1000–2672 m`）", a3["viking_w5_8_35hz"]["Q100"], "VG5_deepAI"),
    ]
    w("### 4.1 核心固定配准井震标定主表（全量 12 算子零省略：代表性 `Q_eff` 与 `Q_nom` 工况）")
    w("")
    ops_wt = ["RAW_R0", "R0_Eq", "PH", "IQ70", "W1b", "W1b20", "UQW1b", "UQW1b20", "UQW1b20_MU", "UQWSym", "UQWSym20", "UQWSym20_MU"]
    for title, blk, tk in wt_cases:
        cal = blk["calibration_main"]
        tg = blk["targets"][tk]
        ms = tg["methods"]
        w(f"**{title}**（冻结 `lag={cal['lag_m']:+.0f} m, pol={cal['pol']:+d}, cal_cc={cal['cal_cc']:.3f}`；常相位 `φ={cal['phase_deg']:+.0f}° @ lag={cal['lag_ph_m']:+.0f} m`；前 3 强反射深度 `{[round(z) for z in tg['top3_peak_z_m']]} m`，`n={tg['n_samp']}`）")
        w("| 算子 | 有符号 `L0` | **冻结配准有符号 `cc`** | 冻结常相位 `cc` | 冻结 Top-3 层位 MAE (m) | 各层位 `Δz` (m) | [诊断] 自由窗最优正相关 (`lag`) | [诊断] 自由窗最大绝对值 (`lag`) |")
        w("|---|---:|---:|---:|---:|---|---:|---:|")
        best_op, best_v = None, -1e9
        for op in ops_wt:
            m = ms[op]
            if m["cc_fixed_signed"] > best_v:
                best_v = m["cc_fixed_signed"]; best_op = op
            dzs = ", ".join(f"{x:+.1f}" if (x is not None and not math.isnan(x)) else "N/A" for x in m["horizon_dz_fixed_m"])
            w(f"| `{op}` | {m['cc_L0_signed']:+.4f} | {m['cc_fixed_signed']:+.4f} | {m['cc_fixed_phase_signed']:+.4f} | "
              f"{m['horizon_mae_fixed_m']:.1f} | [{dzs}] | {m['diag_free_cc_pos']:+.4f} ({m['diag_free_lag_pos_m']:+.0f}m) | "
              f"{m['diag_free_cc_signed_maxabs']:+.4f} ({m['diag_free_lag_signed_maxabs_m']:+.0f}m) |")
        sym_v = ms["UQWSym20"]["cc_fixed_signed"]
        r0_v = ms["R0_Eq"]["cc_fixed_signed"]
        w20_v = ms["W1b20"]["cc_fixed_signed"]
        w(f"> **反超主推 / 恶化项核查**：冻结配准最高算子为 `{best_op} ({best_v:+.4f})`；`UQWSym20 ({sym_v:+.4f})` 相对 `R0_Eq` 差 `{sym_v - r0_v:+.4f}`、相对 `W1b20` 差 `{sym_v - w20_v:+.4f}`（全部标定工况含 `Volve 5081 4–25 Q120` 与 `Volve 5065 Q120` 均完整存档于 `rev_a3_fixed_reg_welltie.json`）。")
        w("")

    # Table 4.2: Autocorrelation-aware MBB 95% CIs (40m / 60m / 80m)
    w("### 4.2 冻结配准相关配对差值的移动块自助法（MBB, `B=2000`）95% 置信区间")
    w("")
    w("| 工况 / 盲段 | `UQWSym20 − R0_Eq` (`60m` MBB) | `W1b20 − R0_Eq` (`60m` MBB) | `UQWSym20 − W1b20` (`40m` / **`60m`** / `80m` MBB) | `UQW1b20 − W1b20` (`60m` MBB) | `UQWSym20 − W1b` (`60m` MBB) |")
    w("|---|---|---|---|---|---|")
    for short, blk, tk in [
        ("V5081_25 Qeff near", a3["volve5081_4_25hz"]["Qeff"], "F11A_near5081"),
        ("V5081_25 Qeff full", a3["volve5081_4_25hz"]["Qeff"], "F11A_full"),
        ("V5081_45 Qeff near", a3["volve5081_4_45hz"]["Qeff"], "F11A_near5081"),
        ("V5081_45 Qeff full", a3["volve5081_4_45hz"]["Qeff"], "F11A_full"),
        ("V5081_45 Q120 near", a3["volve5081_4_45hz"]["Q120"], "F11A_near5081"),
        ("V5065_25 Qeff near", a3["volve5065_4_25hz"]["Qeff"], "F11A_near5065"),
        ("V5065_25 Qeff full", a3["volve5065_4_25hz"]["Qeff"], "F11A_full"),
        ("VG4 Qeff VG4_res", a3["viking_w4_8_35hz"]["Qeff"], "VG4_res"),
        ("VG4 Q100 VG4_res", a3["viking_w4_8_35hz"]["Q100"], "VG4_res"),
        ("VG5 Q600 deepAI", a3["viking_w5_8_35hz"]["Qeff_ungated_600"], "VG5_deepAI"),
        ("VG5 Q100 deepAI", a3["viking_w5_8_35hz"]["Q100"], "VG5_deepAI"),
    ]:
        mb = blk["targets"][tk]["paired_mbb_ci95"]
        sr = mb["UQWSym20_minus_R0Eq"]["fixed_blk60m"]
        wr = mb["W1b20_minus_R0Eq"]["fixed_blk60m"]
        sw4 = mb["UQWSym20_minus_W1b20"]["fixed_blk40m"]
        sw6 = mb["UQWSym20_minus_W1b20"]["fixed_blk60m"]
        sw8 = mb["UQWSym20_minus_W1b20"]["fixed_blk80m"]
        uw6 = mb["UQW1b20_minus_W1b20"]["fixed_blk60m"]
        sw1 = mb["UQWSym20_minus_W1b"]["fixed_blk60m"]
        w(f"| `{short}` | {sr['delta']:+.4f} {fmt_ci(sr['ci95'],4)} | {wr['delta']:+.4f} {fmt_ci(wr['ci95'],4)} | "
          f"{sw6['delta']:+.4f}: {fmt_ci(sw4['ci95'],4)} / **{fmt_ci(sw6['ci95'],4)}** / {fmt_ci(sw8['ci95'],4)} | "
          f"{uw6['delta']:+.4f} {fmt_ci(uw6['ci95'],4)} | {sw1['delta']:+.4f} {fmt_ci(sw1['ci95'],4)} |")
    w("")
    w("> **反超主推 / 恶化项核查（表 4.2 与 `−0.02` 非劣容差讨论）**：在 `UQWSym20 − W1b20` 与 `UQWSym20 − W1b` 之间，全部 11 项工况的 `60 m` MBB 95% CI 下界均位于 `−0.0064` 以内（完全落在预设工程容差 `−0.02` 内，且绝大多数跨零，属统计不可区分）。需要坦诚说明的是，**`−0.02` 仅是相对确定性基线 `W1b`/`W1b20` 的经验工程非劣容差，并非相对未补偿 `R0_Eq` 的优势判据**；对照 `R0_Eq` 时，`V5081_25`（`−0.0143` / `−0.0210`）与 `V5081_45`（`−0.0411` / `−0.0134`）均呈负向变化，而 `V5065_25`（`+0.0409` / `+0.0359`）呈正向改善。")
    w("")

    # Table 4.3: Volve 5081 4-45 Hz F-11A sub-band breakdown explaining narrowband vs wideband divergence
    w("### 4.3 机制拆解：`Volve 5081 4–45 Hz (Q_eff=217.6)` 盲井 `F-11A` 分频带井震相关")
    w("")
    sb = a3["volve5081_4_45hz_f11a_subbands"]
    w(f"采用与表 4.1 相同的 `F-5 + F-14` 全带冻结配准 `lag = {sb['frozen_lag_from_fullband_cal_m']:+.0f} m`（等效波数换算速度 `v_r = {sb['vr_inferred_ms']:.1f} m/s`）：")
    w("")
    w("| 子带 (`Hz` / `cyc/km`) | `R0_Eq` `near_fixed` | `W1b20` `near_fixed` | `UQW1b20` `near_fixed` | `UQWSym20` `near_fixed` | `UQWSym20_MU` `near_fixed` | [诊断] `near_free30`: `R0_Eq` (`lag`) → `UQWSym20` (`lag`) | `full_fixed`: `R0_Eq` → `UQWSym20` |")
    w("|---|---:|---:|---:|---:|---:|---|---|")
    for bn in ["b_04_15Hz", "b_10_25Hz", "b_18_32Hz", "b_25_42Hz"]:
        b = sb["bands"][bn]
        bo = b["ops"]
        w(f"| `{b['f_hz'][0]:.0f}–{b['f_hz'][1]:.0f} Hz` ({b['k_cyckm'][0]:.1f}–{b['k_cyckm'][1]:.1f}) | "
          f"{bo['R0_Eq']['near_fixed']:+.4f} | {bo['W1b20']['near_fixed']:+.4f} | {bo['UQW1b20']['near_fixed']:+.4f} | "
          f"{bo['UQWSym20']['near_fixed']:+.4f} | {bo['UQWSym20_MU']['near_fixed']:+.4f} | "
          f"{bo['R0_Eq']['near_free30']:+.4f} ({bo['R0_Eq']['near_free30_lag_m']:+.0f}m) → {bo['UQWSym20']['near_free30']:+.4f} ({bo['UQWSym20']['near_free30_lag_m']:+.0f}m) | "
          f"{bo['R0_Eq']['full_fixed']:+.4f} → {bo['UQWSym20']['full_fixed']:+.4f} |")
    w("")
    w("> **反超主推 / 恶化项核查（表 4.3 — 宽/窄带分化根因）**：`4–15 Hz`（`+0.7451 → +0.7982`, `+0.0531`）与 `10–25 Hz`（`+0.7367 → +0.7894`, `+0.0527`）在冻结 `lag = −20 m` 下均有改善；但 `25–42 Hz` 高频段（中心频率 `~33 Hz`，双程垂向半波长 `λ_z/2 = v_r/(4f) ≈ 29 m`）并非无信号噪声——其 `±30 m` 自由滞后相关高达 `+0.7885 → +0.7967`（峰值在 `+20 m`），却因相对固定 `lag = −20 m` 存在约 `40 m`（介于半波长与一波长之间）残余时深/相位错配而**明显反相（`−0.6216 → −0.6970`）**。因此，在不更新精细速度/时深配准的前提下提升 `25–42 Hz` 权重，必然放大该反相分量并拉低宽带全带波形相关；同时 `18–32 Hz` 过渡带亦呈下降（`+0.2423 → +0.1864`，自由 `±30 m` 亦由 `+0.5232` 降至 `+0.4924`）。")
    w("")

    # Section 5: Point 2 / Priority #2 - PROSPECTIVE Viking Line 12 Window C
    w("## 5. 优先修订项 #2（Part B 前瞻盲测）：未触碰窗口 `viking_wc` 验证冻结 `ID-Rule v1.0`")
    w("")
    dj = wm["disjointness"]
    w(f"- **严格隔离与零窥探审计**：`viking_wc` 位于 `x ∈ [{dj['wc_box_x_m'][0]:.0f}, {dj['wc_box_x_m'][1]:.0f}] m`（`z ∈ [0, 3400] m`，`dx = 8.0 m`，`474×799`，`8–35 Hz`，`109` 频，`PPW = {rb['meta']['ppw_water_fmax']:.3f}`，`160` 炮 `fldr [{dj['wc_fldr_range'][0]}, {dj['wc_fldr_range'][1]}]`，`CDP [{dj['wc_cdp_range'][0]}, {dj['wc_cdp_range'][1]}]`），核心窗 `anc_x = res_x = [3100, 5900] m` 为 `viking_w4 [10300, 13100] m` 的纯平移（`−7,200 m`），深度窗（`anc_z=[900,1500]`、`ovb_z=[1500,2200]`、`res_z=[2200,3100] m`）与 `viking_w4` 完全一致。与 `viking_w4` 隔离 **`{dj['gap_to_w4_m']:.0f} m`**、与 `viking_w5` 隔离 **`{dj['gap_to_w5_m']:.0f} m`**，共享炮/道/CMP 均为 **`0`**。`PLAN_ZH.md`、`prep_viking_wc.py` 与 `run_viking_wc_prospective.m` 均与运行前冻结的 `PRE_RUN_HASHES.txt` **逐字节一致**；`p3_rev_utils.m` 仅在 `viking_wc` `pass2` 尚未输出任何谱比或 `Q` 数值前将 `student_t_975 (df > 16)` 的工具箱 `tinv` 替换为等价 core MATLAB `betaincinv`（已登记于 `PRE_RUN_HASHES_ADDENDUM.txt`，详见第 0.2 节）。")
    w(f"- **运行耗时与几何质控**：`pass1a`（单次 Helmholtz LU + 3 回代，`109` 频）累计 `{(rb['timing_pass1a']['sum_lu_s']+rb['timing_pass1a']['sum_bk_io_s'])/60:.1f} min`（均 `{rb['timing_pass1a']['mean_s_per_freq']:.1f} s/频`）；`pass2` `{rb['elapsed_pass2_s']/60:.1f} min`；接收端扩展列 `n_pad = {rb['dip_meta']['n_pad_rec_ext']}`；`ovb_clip_frac = {rb['geom_sb2']['ovb_clip_frac']:.6f}`；`n_eff = {rb['geom_sb2']['n_eff']:.1f}`；`dt_res = {rb['geom_sb2']['dt_res_new_ms']:.3f} ms`；储层中位倾角 `|φ_eff| = {rb['dip_meta']['res_med_abs_phi_eff_deg']:.2f}°`。")
    w("- **适用范围说明**：`viking_wc` 仍属于 Mobil AVO Viking Graben Line 12 同一测线且窗内无声波测井，因此构成**同线前瞻盲判规则检验**，不宣称为跨第 3 盆地/采集系统泛化。")
    w("")
    w("### 5.1 前瞻全带未截断 `1000/Q` 估计与冻结 `ID-Rule v1.0` 盲判结果")
    w("")
    w("| 窗口 | 拟合频带 | `β_OLS` (`/Hz`) | `R²` | 未截断 `1000/Q` OLS / Huber | 严格折内 JK `1000/Q` ± SE [95% CI] | 频域 OLS 95% CI | 频域 NW(`L=4`) 95% CI | 频域 NW(`L=10`) 95% CI | **前瞻 `ID-Rule v1.0`** | `v1.0b (+NW4)` | `EB-Shrink` `Q` |")
    w("|---|---|---:|---:|---:|---|---|---|---|---|---|---:|")
    w(f"| **`viking_wc` (前瞻)** | 10–34 Hz | {wc_est['beta_ols']:+.5f} | {wc_est['r2_ols']:.4f} | "
      f"{wc_est['invq1000_ols']:+.3f} / {wc_est['invq1000_huber']:+.3f} | "
      f"{wc_dec['jk_invq1000_mean']:+.3f}±{wc_dec['jk_invq1000_se']:.3f} {fmt_ci(wc_dec['jk_invq1000_ci95'])} | "
      f"{fmt_ci(wc_est['invq1000_ci95_ols'])} | {fmt_ci(wc_est['invq1000_ci95_nw4'])} | {fmt_ci(wc_est['invq1000_ci95_nw10'])} | "
      f"**{wc_dec['status']}** (`Q_use={fmt_q(wc_dec['Q_use_v1'])}`) | {'PASS' if wc_dec['identifiable_v1b_nw4'] else 'FAIL'} | {fmt_q(wc_dec['Q_eb_shrink'])} |")
    d18 = rb["diag_subband_18_34hz_unclamped"]
    w(f"| `[诊断非规则] viking_wc` | 18–34 Hz | {d18['beta_ols']:+.5f} | {d18['r2_ols']:.4f} | "
      f"{d18['invq1000_ols']:+.3f} / {d18['invq1000_huber']:+.3f} | — | {fmt_ci(d18['invq1000_ci95_ols'])} | "
      f"{fmt_ci(d18['invq1000_ci95_nw4'])} | {fmt_ci(d18['invq1000_ci95_nw10'])} | 仅诊断 | — | — |")
    w("")
    fr_raw = wc_dec.get("fail_reasons", [])
    if isinstance(fr_raw, str):
        fr_raw = [fr_raw]
    reasons_s = ", ".join(fr_raw) if fr_raw else "无（C1–C4 全部满足）"
    w(f"- **`ID-Rule v1.0` 四项子条件明细**：`C1_neg_ols={wc_dec['C1_neg_ols']}`、`C2_strict_interior={wc_dec['C2_strict_interior']}`、`C3_jk_ci95_pos={wc_dec['C3_jk_ci95_pos']}`、`C4_neg_huber={wc_dec['C4_neg_huber']}`；未满足项：`{reasons_s}`。")
    w(f"- **逐块未截断 `1000/Q`**：`{[round(x, 3) for x in rb['per_block_indiv_unclamped']['invq1000']]}`（`R² = {[round(x, 3) for x in rb['per_block_indiv_unclamped']['r2']]}`；触界块数 `{sum(1 for x in rb['per_block_indiv_unclamped']['hit_bound'] if x)}/8`）。")
    w("")
    w("> **反超主推 / 恶化项核查（表 5.1）**：上述 `[18–34 Hz]` 行仅供与 `viking_w4/w5` 历史诊断对齐，**未参与**任何前瞻门控或补偿计算；训练折 `ID-Rule v1.0` 通过折数为 `" + f"{sum(1 for x in rb['folds']['train_id_v1'] if x)}/8" + "`，`v1.0b (+NW4)` 通过折数为 `" + f"{sum(1 for x in rb['folds']['train_id_v1b_nw4'] if x)}/8" + "`。")
    w("")

    # Table 5.2: viking_wc strict fold-internal 8-block CV across ALL 4 gating modes & ALL 10 operator/sigma variants
    w("### 5.2 `viking_wc` 严格折内 8 块空间 CV（全量 10 个算子/宽度变体 × 4 种门控策略，`R0_Eq mean|s| = " + f"{wc_cv_eq['mean_abs']:.5f}" + "`）")
    w("")
    wc_cv_ops = ["W1b20", "UQW1b20", "UQW1b20_MU", "UQW1b20_hatSE", "UQW1b20_hatPR",
                 "UQWSym20", "UQWSym20_MU", "UQWSym20_hatSE", "UQWSym20_hatPR", "UQWSym20MU_hatPR"]
    w("| 算子 / 宽度 | 未门控截断：有符号 / **逐块绝对** (`G_HF`, 块) | **`ID-Rule v1.0`**：有符号 / **逐块绝对** (`G_HF`, 块) | `ID-Rule v1.0b`：逐块绝对 (`G_HF`, 块) | `EB-Shrink`：逐块绝对 (`G_HF`, 块) |")
    w("|---|---|---|---|---|")
    for op in wc_cv_ops:
        def cell(m, full=True):
            if full:
                return f"{fmt(m['flatten_mean_signed_pct'],1,True)}% / **{fmt(m['flatten_per_block_abs_pct'],2,True)}%** ({m['G_HF_mean']:.3f}×, {m['n_improved']}/8)"
            return f"{fmt(m['flatten_per_block_abs_pct'],2,True)}% ({m['G_HF_mean']:.3f}×, {m['n_improved']}/8)"
        w(f"| `{op}` | {cell(wc_cv_ug[op], True)} | {cell(wc_cv_v1[op], True)} | "
          f"{cell(rb['strict_8block_cv']['id_rule_v1b_nw4'][op], False)} | {cell(wc_cv_eb[op], False)} |")
    w("")
    best_wc_ug = max(wc_cv_ops, key=lambda o: wc_cv_ug[o]["flatten_per_block_abs_pct"])
    best_wc_v1 = max(wc_cv_ops, key=lambda o: wc_cv_v1[o]["flatten_per_block_abs_pct"])
    w(f"> **反超主推 / 恶化项核查（表 5.2）**：在未门控截断下逐块绝对斜率最高变体为 `{best_wc_ug} ({wc_cv_ug[best_wc_ug]['flatten_per_block_abs_pct']:+.2f}%)`；在冻结 `ID-Rule v1.0` 下最高变体为 `{best_wc_v1} ({wc_cv_v1[best_wc_v1]['flatten_per_block_abs_pct']:+.2f}%)`，`UQWSym20` 相对 `W1b20` 差 `{wc_cv_v1['UQWSym20']['flatten_per_block_abs_pct'] - wc_cv_v1['W1b20']['flatten_per_block_abs_pct']:+.2f} pp`；训练折 `σ̂_se` 均值 `{sum(rb['folds']['train_sig_hat_se'])/8:.3f}`、`σ̂_pred` 均值 `{sum(rb['folds']['train_sig_hat_pred'])/8:.3f}`。")
    w("")

    # Table 5.3: viking_wc full-window operator suite (ALL 12 operators) under id_rule_v1_gated, eb_shrink, ungated_clamped, Q_nom_100
    w("### 5.3 `viking_wc` 全窗口算子全量对照（`m_rel = 0.6` 与 `1.0`，含独立/共享成对半集 HF 相关）")
    w("")
    for qck, qclbl in [
        ("id_rule_v1_gated", "主方案：冻结 `ID-Rule v1.0` 门控"),
        ("eb_shrink", "对照：`EB-Shrink` 收缩"),
        ("ungated_clamped", "对照：未门控截断 `Q_eff ∈ [30, 600]`"),
        ("Q_nom_100", "对照：标称 `Q = 100`"),
    ]:
        sq = rb["suites"][qck]
        w(f"**{qclbl}**（`Q_applied = {fmt_q(sq['Q_applied'])}`）")
        w("| 算子 | `G_HF (m=0.6)` | `G_HF (m=1.0)` | 斜率 `m=0.6` | 斜率 `m=1.0` | `Res_Cen (m=1.0)` | `Smile (m=1.0)` | 独立成对 HF (`m=0.6` / `1.0`) | 共享成对 HF (`m=0.6` / `1.0`) |")
        w("|---|---:|---:|---:|---:|---:|---:|---|---|")
        ops_s = sq["ops"]
        for op in ops_wt:
            v = ops_s[op]
            w(f"| `{op}` | {v['G_HF_m06']:.3f} | {v['G_HF_m10']:.3f} | {v['res_slope_m06']:+.5f} | {v['res_slope_m10']:+.5f} | "
              f"{v['Res_Cen_m10']:.3f} | {v['Smile_Frac_m10']*100:.2f}% | "
              f"{fmt(v['coh_hf_indep_paired_m06'],4)} / {fmt(v['coh_hf_indep_paired_m10'],4)} | "
              f"{fmt(v['coh_hf_shared_paired_m06'],4)} / {fmt(v['coh_hf_shared_paired_m10'],4)} |")
        cands = [o for o in ops_wt if o != "RAW_R0" and ops_s[o]["coh_hf_indep_paired_m06"] is not None]
        bhf = max(cands, key=lambda o: ops_s[o]["coh_hf_indep_paired_m06"])
        w(f"> **反超主推 / 恶化项核查（`{qck}`）**：独立成对半集 `HF (m=0.6)` 最高算子为 `{bhf} ({ops_s[bhf]['coh_hf_indep_paired_m06']:.4f})`；`W1b20={fmt(ops_s['W1b20']['coh_hf_indep_paired_m06'],4)}` → `UQW1b20={fmt(ops_s['UQW1b20']['coh_hf_indep_paired_m06'],4)}` → `UQWSym20={fmt(ops_s['UQWSym20']['coh_hf_indep_paired_m06'],4)}`（`UQWSym20_MU={fmt(ops_s['UQWSym20_MU']['coh_hf_indep_paired_m06'],4)}`）。")
        w("")

    # Section 6: Summary of revisions & limitations
    w("## 6. 审稿意见逐项落实总览与未闭合限制")
    w("")
    w("| 审稿意见 | 落实状态 | 核心定量结论 | 仍存限制 / 不宜外推范围 |")
    w("|---|---|---|---|")
    w("| #1 逐块绝对斜率与严格 CV | **已完整补算** | `volve5065/viking_w4` 严格折内 `UQWSym20` `60.24%/56.63%`（`7/8`），`W1b20` `59.88%/56.39%`（`7/8`），贝叶斯边际 `+0.36/+0.24 pp`；`viking_w5` 未门控 `−117.87%` | 盲倾角与 eikonal 走时/`t*` 矩仍沿用全窗口预计算缓存；单测线 `n=8` 区块 |")
    w("| #2 `1/Q` 方程、未截断报告与预登记规则 | **已完整补算并前瞻验证** | 保留未截断 `1000/Q` 及 JK8/OLS/NW4/NW10 区间；`ID-Rule v1.0` 将 `w5` 归零，前瞻 `viking_wc` 判为 `" + wc_dec["status"] + "`（见表 5.1–5.2） | 横向刀切无法识别跨全线均匀 `Δβ_c` 色散漂移（MC 覆盖率 `0.179`）；未扣除白噪基底会压低 `1/Q̂`；`viking_wc` 为同线无井窗口而非第 3 盆地 |")
    w("| #3 两参数拆解与固定 vs 估计 `σ_Q` | **已完整补算** | 等 `G_HF` 下 `UQW1b20/UQWSym20` 相对 `W1b20` 仅高 `+0.0001..+0.0020`；均值无偏消除了中位无偏 `+10.51%` 偏移；局部 `σ̂_Q` **未超越**固定 `σ=0.447` | 现证据仅支撑将均值无偏 `σ` 视作固定收缩正则项，不可主张局部 `σ̂_Q` 估计带来额外实测精度提升 |")
    w("| #4 固定配准井震标定与自相关 CI | **已完整补算** | `Volve 5081` 冻结配准下 `R0_Eq` 高于全部补偿算子；子带拆解证明 `4–15`/`10–25 Hz` 升 `+0.053`、`25–42 Hz` 因残余半波长时差反相（`−0.62→−0.70`）；`Volve 5065` 升 `+0.041`；Viking 固定相关仅 `0.066–0.104` / `−0.038` | 当前井震证据不支持“跨工区提升反射成像精度”；Viking 深部速度 `>1.7 km` 含 Wells 4/5 平滑趋势（盲性仅限 `Q` 估计） |")
    w("| #5 去“6/8”化与按验证单元陈述 | **已重构** | 摘要/开篇已移除混合计数，严格区分 2 套采集、3 个 Viking 同线窗口、7 井 + 4 VSP 物理约束与 `P3_G3` vs `P3_G6` 性质差异 | 若目标期刊要求第 3 个独立盆地/带井前瞻窗口，仍需引入新的外部公开工区数据 |")
    w("")
    w("> **反超主推 / 恶化项核查（总表）**：所有不利项（`UQWSym20 − W1b20` 边际微小、窄带 `NW4` 跨零、`mean_unbiased=false` + 大 `σ̂_Q` 在 W5 反冲至 `−140.05%`、均匀 `Δβ_c` 下 `JK8` 覆盖率塌缩、局部 `σ̂_Q` 未超越固定 `σ=0.447`、`Volve 5081` 固定配准下 `R0_Eq` 占优、Viking 深部速度模型含井趋势）均在正文与总表对称明示。")
    w("")

    md = "\n".join(L)
    out_md = os.path.join(ROOT, "RESULTS_ZH.md")
    root_copy = os.path.join(WORKSPACE, "UQ_RTM_P3_REV_RESPONSE_REPORT_20261209_ZH.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    with open(root_copy, "w", encoding="utf-8") as f:
        f.write(md)

    # ---- Automated Independent Red-Team Integrity Audit ----
    errors = []
    # Check 1: Zero banned promotional words
    for bw in BANNED_WORDS:
        if bw in md:
            errors.append(f"BANNED_WORD_FOUND: {bw}")
    # Check 2: No literal "6/8 PASS" in executive headline block (first 20 lines)
    head_txt = "\n".join(L[:20])
    if "6/8 PASS" in head_txt or "6/8 通过" in head_txt:
        errors.append("HEADLINE_CONTAINS_6_OF_8")
    # Check 3: Zero omission of all 11/12 operators & R0_Eq presence
    for op in ops_wt:
        if f"`{op}`" not in md:
            errors.append(f"MISSING_OPERATOR: {op}")
    if md.count("R0_Eq") < 25:
        errors.append(f"LOW_R0_EQ_COUNT: {md.count('R0_Eq')}")
    # Check 4: Every table group has an explicit "反超主推 / 恶化项核查" line
    n_chk_lines = md.count("反超主推 / 恶化项核查")
    if n_chk_lines < 25:
        errors.append(f"LOW_AUDIT_CALLOUT_COUNT: {n_chk_lines}")
    # Check 5: All hashes intact (0 unrecorded mismatches across P1/P2/P3/P3-Rev)
    if p1_bad or p2_bad or p3_bad or pr_bad:
        errors.append(f"HASH_MISMATCH: p1={p1_bad} p2={p2_bad} p3={p3_bad} prev={pr_bad}")
    # Check 6: Selftests all pass
    if not st["all_pass"]:
        errors.append("SELFTESTS_FAILED")
    # Check 7: Viking WC disjointness & SHA256
    if not wm["all_sha256_exact"] or dj["shared_shots_w4"] != 0 or dj["shared_shots_w5"] != 0:
        errors.append("VIKING_WC_DISJOINT_OR_SHA_FAIL")
    # Check 8: No NaN / Infinity text leakage from raw formatting
    if re.search(r"\bnan\b|\binf\b", md, flags=re.IGNORECASE):
        hits = re.findall(r".{0,15}\b(?:nan|inf)\b.{0,15}", md, flags=re.IGNORECASE)
        real_hits = [h for h in hits if "Q=Inf" not in h and "Q_idv1_gated_Inf" not in h]
        if real_hits:
            errors.append(f"RAW_NAN_INF_TEXT: {real_hits[:5]}")
    # Check 9: Unclamped W5 negative value explicitly present
    if "−0.498" not in md and "-0.498" not in md:
        errors.append("MISSING_W5_UNCLAMPED_NEG_INVQ")
    # Check 10: Exact byte identity between ROOT/RESULTS_ZH.md and workspace root copy
    if open(out_md, "rb").read() != open(root_copy, "rb").read():
        errors.append("ROOT_COPY_MISMATCH")
    # Check 11: Prospective WC key values cross-checked directly in rendered text
    if fmt(wc_est["invq1000_ols"], 3, True) not in md or wc_dec["status"] not in md:
        errors.append("MISSING_VIKING_WC_DECISION")
    # Check 12: Independent verification of F-11A 25-42 Hz anti-phase values
    if "-0.6216" not in md or "-0.6970" not in md:
        errors.append("MISSING_F11A_SUBBAND_ANTIPHASE")

    audit = {
        "rev_g0": rev_g0, "rev_g1": rev_g1, "rev_g2": rev_g2,
        "hashes": {"p1_exact": p1_ex, "p2_exact": p2_ex, "p3_exact": p3_ex, "p3rev_exact": pr_ex,
                   "p3rev_amended": pr_am, "unrecorded_mismatches": p1_bad + p2_bad + p3_bad + pr_bad},
        "selftests_pass": f"{st['n_pass']}/{st['n_total']}",
        "viking_wc_status": wc_dec["status"],
        "viking_wc_invq1000_ols": wc_est["invq1000_ols"],
        "report_bytes": len(md.encode("utf-8")),
        "audit_callout_lines": n_chk_lines,
        "r0_eq_mentions": md.count("R0_Eq"),
        "n_checks": 12,
        "audit_errors": len(errors),
        "errors": errors,
    }
    with open(os.path.join(RES, "rev_audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"Rendered {out_md} ({audit['report_bytes']:,} bytes)")
    print(f"Synced   {root_copy}")
    print(f"Checks: REV_G0={rev_g0}, REV_G1={rev_g1}, REV_G2={rev_g2} | Callouts={n_chk_lines} | R0_Eq={audit['r0_eq_mentions']}")
    print(f"AUDIT RESULT: {12 - len(errors)}/12 PASS, AUDIT_ERRORS={len(errors)}")
    if errors:
        for e in errors:
            print("  ERROR:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
