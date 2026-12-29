"""Independent Red-Team Integrity Auditor for M6.5 (verifies raw CSV/JSON, hashes, waveforms, CIs, gates, F11, and MD reports)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch as t

from common_m65 import (
    M64_ROOT,
    M65_ROOT,
    SEEDS,
    batch_corr_lag_metrics,
    const_prefix,
    verify_m64_frozen,
    w,
)

R = M65_ROOT / "results"
HYPE_WORDS = ["颠覆性", "完胜", "碾压", "绝对第一", "显著超越", "完美解决", "全面领先", "彻底攻克", "重大突破", "全面击败"]


def read_csv(name: str) -> List[Dict[str, str]]:
    with (R / f"{name}.csv").open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_table_audit_blocks(md_text: str, filename: str) -> int:
    """Assert that every markdown table in md_text has a '**反超主推 / 恶化项核查**' block before the next table/section."""
    lines = md_text.splitlines()
    table_ends: List[int] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|(\s*:?---+:?\s*\|)+$", lines[i + 1]):
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            table_ends.append(j)
            i = j
        else:
            i += 1
    assert len(table_ends) > 0, f"No tables found in {filename}"
    for idx_t, end_line in enumerate(table_ends):
        next_limit = table_ends[idx_t + 1] if idx_t + 1 < len(table_ends) else len(lines)
        window_text = "\n".join(lines[end_line:next_limit])
        assert "**反超主推 / 恶化项核查**" in window_text, (
            f"{filename}: table #{idx_t+1} (ending at line {end_line}) is missing '**反超主推 / 恶化项核查**'!"
        )
    return len(table_ends)


def main() -> None:
    # 1. Verify frozen M6.4 weights/scripts & frozen_params.json hash
    verify_m64_frozen()
    frozen = json.loads((M65_ROOT / "frozen_params.json").read_text(encoding="utf-8"))
    actual_w_sha = hashlib.sha256((M65_ROOT / "scripts/weighting.py").read_bytes()).hexdigest()
    assert actual_w_sha == frozen["weighting_py_sha256"], "weighting.py SHA-256 mismatch vs frozen_params.json"
    primary_mech = str(frozen["designated_primary_arm"])
    primary_arm = f"{primary_mech}_predQ"

    # 2. Verify dataset hash isolation (3,288 prior hashes, 144 brand-new, 0 overlap)
    m64_hist = set(json.loads((M64_ROOT / "data/history.json").read_text(encoding="utf-8")))
    m64_test = {r["refl_sha256"] for r in json.loads((M64_ROOT / "data/test_meta.json").read_text(encoding="utf-8"))}
    m65_hist = set(json.loads((M65_ROOT / "data/history.json").read_text(encoding="utf-8")))
    m65_meta = json.loads((M65_ROOT / "data/test_meta.json").read_text(encoding="utf-8"))
    m65_test = {r["refl_sha256"] for r in m65_meta}
    assert len(m64_hist) == 3144 and len(m64_test) == 144
    assert m65_hist == (m64_hist | m64_test) and len(m65_hist) == 3288
    assert len(m65_meta) == 144 and len(m65_test) == 144 and len(m65_test & m65_hist) == 0
    print("PASS [1/7] Frozen SHA-256 & 3,288-hash zero-overlap isolation verified.")

    # 3. Verify all 6,480 confirmation rows and active wiring invariants
    D: Dict[tuple, Dict[str, float]] = {}
    arms_seen = []
    for seed in SEEDS:
        for r in read_csv(str(seed)):
            p = int(r["parent"])
            arm = r["arm"]
            if arm not in arms_seen:
                arms_seen.append(arm)
            assert int(r["seed"]) == seed
            assert int(r["ms"]) == m65_meta[p]["start"] * 4 == [0, 256, 384][p // 48]
            assert int(r["regime"]) == m65_meta[p]["regime"] == (p % 48) // 12
            assert (seed, p, arm) not in D
            v = {k: float(val) for k, val in r.items() if k not in ("arm", "mech", "q_src")}
            assert np.isfinite(list(v.values())).all(), f"Non-finite in {(seed, p, arm)}"
            D[(seed, p, arm)] = v

    assert len(arms_seen) == 15 and len(D) == 3 * 144 * 15 == 6480
    for seed in SEEDS:
        for p in range(144):
            assert D[(seed, p, "M0_raw")]["change"] == 0.0
            for arm in arms_seen:
                if arm != "M0_raw":
                    assert D[(seed, p, arm)]["change"] > 0.0, f"Dormant arm {arm} at {(seed, p)}"
                    assert D[(seed, p, arm)]["eta_mean"] > 0.0
                    assert D[(seed, p, arm)]["w_sig_band"] > 0.0, f"Zero signal-band weight for {arm} at {(seed, p)}"
                    assert D[(seed, p, arm)]["eta_mean"] * (D[(seed, p, arm)]["w_bound"] + 0.1) < 1.0, (
                        f"Step bound exceeded 1.0 for {arm} at {(seed, p)}"
                    )
    print("PASS [2/7] 6,480 raw confirmation rows finite, metadata-matched, and active-wired (non-dormant, contractive).")

    # 4. Waveform-level independent re-verification on all 6 saved cases (including double-precision M1_iso polynomial)
    case_files = sorted(R.glob("case*.npz"))
    assert len(case_files) == 6, f"Expected 6 case npz files, found {len(case_files)}"
    for cf in case_files:
        p = int(cf.stem[4:])
        s = m65_meta[p]["start"]
        z = np.load(cf)
        truth = z["truth"]
        d0 = z["M0_raw"]
        obs = z["obs"]
        qp = z["Q_pred"]
        up = z["tstar_pred"]
        for arm in arms_seen:
            arr = z[arm]
            snr_chk = 20.0 * np.log10(np.linalg.norm(truth) / np.linalg.norm(arr - truth))
            assert abs(snr_chk - D[(61001, p, arm)]["snr"]) < 1e-4, (cf.name, arm, snr_chk, D[(61001, p, arm)]["snr"])
            l0, maxr, lag_m, alag_m = batch_corr_lag_metrics(
                t.from_numpy(arr)[None].float(), t.from_numpy(truth)[None].float(), dt=0.004, max_lag_ms=20.0
            )
            assert abs(float(l0[0]) - D[(61001, p, arm)]["L0"]) < 1e-4
            assert abs(float(maxr[0]) - D[(61001, p, arm)]["max_r"]) < 1e-4
            assert abs(float(alag_m[0]) - D[(61001, p, arm)]["abs_lag_ms"]) < 1e-4
        # Exact double-precision matrix polynomial verification for M1_iso_predQ and M1_iso_q60 on CPU
        up_t = t.from_numpy(up)[None].float()
        pref = const_prefix(s * 0.004 / up_t.clamp_min(1e-9), s)
        for arm_chk, q_np in [("M1_iso_predQ", qp), ("M1_iso_q60", np.full_like(qp, 60.0))]:
            a_t = w.flat(t.from_numpy(q_np)[None].float())
            K, N = w.kernel(a_t, 0.004, 125.0, 0.0, 1024, 0)
            if s:
                K = K * pref
            M = t.fft.irfft(K.conj().resolve_conj(), n=N)[..., :256].double()
            v0_d = w.flat(t.from_numpy(d0)[None]).double()[:, :, None]
            o_d = w.flat(t.from_numpy(obs)[None]).double()[:, :, None]
            Bmat = M.mT @ M + 0.1 * t.eye(256, dtype=t.double)
            g = M.mT @ (o_d - M @ v0_d)
            delta = 0.45 * g - 3.0 * (0.15 ** 2) * (Bmat @ g) + (0.15 ** 3) * (Bmat @ (Bmat @ g))
            expected = (v0_d + delta).squeeze(-1).T.numpy()
            rel_err = float(np.linalg.norm(z[arm_chk] - expected) / np.linalg.norm(expected))
            assert rel_err < 1e-5, f"Polynomial mismatch on {cf.name} {arm_chk}: {rel_err}"
    print("PASS [3/7] 6 x 15 case waveforms & double-precision M1_iso polynomial checks verified (<1e-5).")

    # 5. Independently recompute means, 10,000-iter stratified cluster Bootstrap CIs (seed 65291202), and gate.json
    rng = np.random.default_rng(65291202)
    groups = [
        ("0", list(range(48))),
        ("256", list(range(48, 96))),
        ("384", list(range(96, 144))),
        ("late", list(range(48, 144))),
        ("strong", list(range(84, 96)) + list(range(132, 144))),
    ]
    means_csv = read_csv("means")
    paired_csv = read_csv("paired")
    recomp: Dict[tuple, tuple] = {}

    for g, ids in groups:
        ix = np.hstack([rng.integers(i, i + 6, (10000, 6)) for i in range(0, len(ids) // 2, 6)])
        for mk in ("snr", "phase", "noise", "change", "deep", "cleanSNR", "L0", "max_r", "lag_ms", "abs_lag_ms"):
            A = {
                arm: np.array([[D[(s, p, arm)][mk] for p in ids] for s in SEEDS], dtype=np.float64)
                for arm in arms_seen
            }
            for r in means_csv:
                if r["group"] == g:
                    assert np.isclose(float(r[mk]), A[r["arm"]].mean(), atol=1e-9), (g, r["arm"], mk)
            for r in paired_csv:
                if r["group"] != g or r["metric"] != mk:
                    continue
                a_name, b_name = r["contrast"].split("-")
                x = A[a_name] - A[b_name]
                assert np.allclose(x.mean(1), [float(r[k]) for k in ("s1", "s2", "s3")], atol=1e-9)
                cl = x.reshape(3, -1, 2).mean((0, 2))
                lo, hi = np.quantile(cl[ix].mean(1), [0.025, 0.975])
                val = (float(x.mean()), float(lo), float(hi))
                assert np.allclose(val, [float(r[k]) for k in ("mean", "lo", "hi")], atol=1e-9), (g, r["contrast"], mk)
                recomp[(g, r["contrast"], mk)] = val

    gate = json.loads((R / "gate.json").read_text(encoding="utf-8"))
    for mech in ("M2_freq", "M3_ar", "M4_huber", "M5_tf", "M6_oracle_diag"):
        arm = f"{mech}_predQ"
        gobj = gate["oracle_diag_upper_bound_verdict"] if mech == "M6_oracle_diag" else gate["deployable_verdicts"][mech]
        m_lm1, lo_lm1, _ = recomp[("late", f"{arm}-M1_iso_predQ", "snr")]
        m_lm0, lo_lm0, _ = recomp[("late", f"{arm}-M0_raw", "snr")]
        _, lo_sm0, _ = recomp[("strong", f"{arm}-M0_raw", "snr")]
        m_sng, _, hi_sng = recomp[("strong", f"{arm}-M1_iso_predQ", "noise")]
        m_0m0, _, _ = recomp[("0", f"{arm}-M0_raw", "snr")]
        m_0ph, _, _ = recomp[("0", f"{arm}-M1_iso_predQ", "phase")]
        expected_checks = {
            "gate1_late_vs_M1_mean_ge_0.05": m_lm1 >= 0.05,
            "gate1_late_vs_M1_ci_lo_gt_0": lo_lm1 > 0.0,
            "gate1_late_vs_M0_mean_ge_0.25": m_lm0 >= 0.25,
            "gate1_late_vs_M0_ci_lo_gt_0": lo_lm0 > 0.0,
            "gate2_strong_vs_M0_ci_lo_ge_0": lo_sm0 >= 0.0,
            "gate2_strong_noise_drop_ge_0.02": m_sng <= -0.02,
            "gate2_strong_noise_ci_hi_lt_0": hi_sng < 0.0,
            "gate3_0ms_vs_M0_mean_ge_neg0.01": m_0m0 >= -0.01,
            "gate3_0ms_phase_vs_M1_mean_le_0.2": m_0ph <= 0.2,
        }
        assert gobj["checks"] == expected_checks, f"Gate mismatch for {mech}: {gobj['checks']} vs {expected_checks}"
        assert gobj["all_hard_gates_pass"] == all(expected_checks.values())
    assert gate["designated_primary_arm"] == primary_arm
    assert gate["primary_all_hard_gates_pass"] == gate["deployable_verdicts"][primary_mech]["all_hard_gates_pass"]
    print("PASS [4/7] Independent 10,000-iter Bootstrap CIs & pre-registered Go/No-Go gates exact match (atol=1e-9).")

    # 6. Verify Part B Volve F11 completeness and ZERO raw Volve waveforms/plots in M65_NoiseWeighted
    f11_sum = json.loads((R / "f11_summary.json").read_text(encoding="utf-8"))
    for key, fname in [
        ("factor1_start", "f11_factor1_start"),
        ("factor2_models", "f11_factor2_models"),
        ("factor3_phase_lag", "f11_factor3_phase_lag"),
        ("factor4_bands", "f11_factor4_bands"),
        ("factor5_updates", "f11_factor5_updates"),
    ]:
        rows = read_csv(fname)
        assert len(rows) == f11_sum["row_counts"][key] and len(rows) > 0
        for r in rows:
            for k, val in r.items():
                if k in ("seed", "window", "start_ms", "model", "arch", "band", "mech", "q_src", "arm"):
                    continue
                if val in ("nan", "NaN"):
                    assert r.get("model") == "input" and k in ("q_mean", "q_median")
                else:
                    assert np.isfinite(float(val)), (fname, k, val)
    # Confidentiality check: NO .mat, .segy, .sgy, or volve/f11 image/npz files inside M65_NoiseWeighted!
    for p in M65_ROOT.rglob("*"):
        if not p.is_file():
            continue
        low = p.name.lower()
        assert p.suffix.lower() not in (".mat", ".segy", ".sgy"), f"Forbidden raw field file found: {p}"
        if "volve" in low or "f11" in low:
            assert p.suffix.lower() not in (".png", ".pdf", ".svg", ".jpg", ".npz", ".npy"), (
                f"Forbidden Volve waveform/plot artifact found: {p}"
            )
    print("PASS [5/7] Part B Volve F11 tables verified & ZERO raw Volve waveforms/plots in archive.")

    # 7. Audit TABLES.md and RESULTS_ZH.md against raw data & anti-hype / zero-omission rules
    tables_md = (M65_ROOT / "TABLES.md").read_text(encoding="utf-8")
    results_md = (M65_ROOT / "RESULTS_ZH.md").read_text(encoding="utf-8")

    # Zero-omission arm & metric presence + exact raw CSV column coverage in TABLES.md
    for arm in arms_seen:
        assert arm in tables_md, f"Missing arm {arm} in TABLES.md"
    for col in ("snr", "phase", "noise", "L0", "max_r", "lag_ms", "abs_lag_ms", "spec_centroid_hz", "spec_slope_db_hz", "oob_ratio", "w_sig_band", "w_hf_band"):
        assert col in tables_md, f"Missing column {col} in TABLES.md"

    # Parse every table's header column set in TABLES.md by section heading
    def table_cols_after(md_text: str, heading_prefix: str) -> set:
        lines_md = md_text.splitlines()
        idx_h = next(i for i, ln in enumerate(lines_md) if ln.startswith(heading_prefix))
        for j in range(idx_h + 1, len(lines_md)):
            if lines_md[j].startswith("|"):
                return {c.strip() for c in lines_md[j].strip("|").split("|")}
        raise AssertionError(f"No table found after {heading_prefix}")

    for heading, csv_name, exclude in [
        ("## 表 1：", "means", {"group"}),
        ("## 表 2：", "means", {"group"}),
        ("## 表 3：", "means", {"group"}),
        ("## 表 4：", "means", {"group"}),
        ("## 表 5：", "means", {"group"}),
        ("## 表 7：", "regime", set()),
        ("## 表 8：", "f11_factor1_start", set()),
        ("## 表 9：", "f11_factor2_models", set()),
        ("## 表 10：", "f11_factor3_phase_lag", set()),
        ("## 表 11：", "f11_factor4_bands", set()),
        ("## 表 12：", "f11_factor5_updates", {"seed"}),
        ("### 表 12b：", "f11_factor5_updates", set()),
    ]:
        raw_cols = set(csv.DictReader((R / f"{csv_name}.csv").open("r", encoding="utf-8")).fieldnames or [])
        got_cols = table_cols_after(tables_md, heading)
        missing = (raw_cols - exclude) - got_cols
        assert not missing, f"TABLES.md section {heading} missing raw CSV cols from {csv_name}.csv: {missing}"
    assert " 等。" not in tables_md, "Truncated beater list (' 等。') found in TABLES.md!"

    n_tbl_tables = check_table_audit_blocks(tables_md, "TABLES.md")
    n_res_tables = check_table_audit_blocks(results_md, "RESULTS_ZH.md")
    print(f"PASS [6/7] Zero-omission tables & 100% raw CSV column coverage verified: TABLES.md ({n_tbl_tables} tables) & RESULTS_ZH.md ({n_res_tables} tables).")

    # Anti-hype, Section 0 failed-gates-first, code-line citations, symmetric strengths & limitations in RESULTS_ZH.md
    for hw in HYPE_WORDS:
        assert hw not in results_md, f"Hype word {hw!r} found in RESULTS_ZH.md"
        assert hw not in tables_md, f"Hype word {hw!r} found in TABLES.md"
    assert "## 0" in results_md, "Missing Section 0 in RESULTS_ZH.md"
    sec0 = results_md.split("## 1")[0]
    assert ("未通过" in sec0 or "失败" in sec0 or "止损" in sec0), "Section 0 must foreground failed gates / stop-loss!"
    assert ("优势" in results_md and ("限制" in results_md or "局限" in results_md)), "RESULTS_ZH.md must state symmetric strengths and limitations!"
    for req_cite in ("scripts/weighting.py", "scripts/run_m65.py", "scripts/diagnose_f11.py"):
        assert req_cite in results_md, f"Missing code citation {req_cite} in RESULTS_ZH.md"
    # Verify exact raw numbers appear in RESULTS_ZH.md
    m_lm1 = recomp[("late", f"{primary_arm}-M1_iso_predQ", "snr")][0]
    m_sng = recomp[("strong", f"{primary_arm}-M1_iso_predQ", "noise")][0]
    assert f"{m_lm1:+.5f}" in results_md or f"{m_lm1:.5f}" in results_md or f"{m_lm1:+.4f}" in results_md, (
        f"Primary late vs M1 SNR ({m_lm1:+.5f}) not accurately reported in RESULTS_ZH.md"
    )
    assert f"{abs(m_sng):.5f}" in results_md or f"{abs(m_sng):.4f}" in results_md, (
        f"Primary strong noise delta ({m_sng:+.5f}) not accurately reported in RESULTS_ZH.md"
    )
    assert f"{f11_sum['input_well_L0']:.5f}" in results_md, "Volve F11 input well_L0 missing from RESULTS_ZH.md"
    f5_s2 = [r for r in read_csv("f11_factor5_updates") if int(r["start_ms"]) == 1200 and int(r["seed"]) == 61002 and r["arm"] != "input"]
    neg_s2 = sum(1 for r in f5_s2 if float(r["well_L0"]) < 0)
    assert f"{neg_s2}/{len(f5_s2)}" in results_md and f"{neg_s2}/{len(f5_s2)}" in tables_md, (
        f"Seed 61002 negative count {neg_s2}/{len(f5_s2)} mismatch in reports!"
    )
    print("PASS [7/7] RESULTS_ZH.md anti-hype, Section 0 failed-gates-first, code-line citations, and raw-number fidelity verified.")
    print("ALL M6.5 RED-TEAM INTEGRITY AUDITS PASSED (exit 0).")


if __name__ == "__main__":
    main()
