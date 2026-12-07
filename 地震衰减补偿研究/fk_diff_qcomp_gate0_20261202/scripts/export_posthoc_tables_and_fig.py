"""Mechanically export 100% zero-omission Post-hoc RB-FK-UQ-Diff tables and diagnostic figure.

Strictly reads results/gate0_all_results.json and results/posthoc_rb_fk_uq_results.json without
touching any frozen v1 file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PH_METHODS = ["RB_DPS_FixedQ", "RB_FK_FixedQ", "RB_FK_UQ_Diff", "RB_FK_JointQ_Diff"]


def fmt(v: Any, spec: str = ".2f") -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        return format(fv, spec) if np.isfinite(fv) else "—"
    except (TypeError, ValueError):
        return str(v)


def main() -> None:
    v1 = json.loads((ROOT / "results" / "gate0_all_results.json").read_text(encoding="utf-8"))
    ph = json.loads((ROOT / "results" / "posthoc_rb_fk_uq_results.json").read_text(encoding="utf-8"))

    # 1) Full mechanical post-hoc markdown tables (all 22 tiers, side-by-side with v1 UQW_Calib & SC_a_Dense)
    lines = [
        "### 事后补充（非预登记确认）：SVD 精确证据预条件诊断全量 22 档零省略对照表",
        "",
        "| Suite / Tier | `UQW_Calib` (v1) | `SC_a_Dense` (v1) | `FK_UQ_Diff` (v1) | `RB_DPS_FixedQ` | `RB_FK_FixedQ` | `RB_FK_UQ_Diff` (`Q̂` / `HF` / `CI90`) | `RB_FK_JointQ_Diff` (`Q̂` / `HF` / `CI90` / `L0`) | 反超 `RB_FK_UQ` / 退化核查 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for sname, tiers in ph["suites"].items():
        for tname, pd in tiers.items():
            vd = v1["suites"][sname][tname]
            uc = float(vd["UQW_Calib"]["snr_all"])
            sd = float(vd["SC_a_Dense"]["snr_all"])
            v1fk = float(vd["FK_UQ_Diff"]["snr_all"])
            rd = pd["RB_DPS_FixedQ"]
            rf = pd["RB_FK_FixedQ"]
            ru = pd["RB_FK_UQ_Diff"]
            rj = pd["RB_FK_JointQ_Diff"]

            # Identify top method among v1 fair baselines + post-hoc methods
            cands = {
                "UQW_Calib": uc,
                "SC_a_Dense": sd,
                "SC_a_Sparse": float(vd["SC_a_Sparse"]["snr_all"]),
                "UQW_Wide": float(vd["UQW_Wide"]["snr_all"]),
                "FK_UQ(v1)": v1fk,
                "RB_DPS_FixedQ": float(rd["snr_all"]),
                "RB_FK_FixedQ": float(rf["snr_all"]),
                "RB_FK_JointQ": float(rj["snr_all"]),
            }
            best_k = max(cands, key=cands.get)
            ru_snr = float(ru["snr_all"])
            beats = [k for k, val in cands.items() if val > ru_snr]
            note = f"最优 `{best_k}`({cands[best_k]:.2f}); 高于 `RB_FK_UQ`({ru_snr:.2f}) 共 {len(beats)} 项"

            lines.append(
                f"| `{sname}/{tname}` | {uc:.2f} | {sd:.2f} | {v1fk:.2f} | "
                f"{fmt(rd['snr_all'])} | {fmt(rf['snr_all'])} | "
                f"{fmt(ru['snr_all'])} (`{fmt(ru.get('q_post_mean'), '.1f')}` / `{fmt(ru['hf_ratio_45_75'], '.2f')}` / `{fmt(ru.get('ci90_cov'), '.2f')}`) | "
                f"{fmt(rj['snr_all'])} (`{fmt(rj.get('q_post_mean'), '.1f')}` / `{fmt(rj['hf_ratio_45_75'], '.2f')}` / `{fmt(rj.get('ci90_cov'), '.2f')}` / `{fmt(rj['corr_l0'], '.4f')}`) | "
                f"{note} |"
            )

    out_md = ROOT / "results" / "MECHANICAL_TABLES_POSTHOC.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")

    # 2) Fig 4: Post-hoc SVD-Preconditioned Diagnosis (S1, S2b, and Qhat log-det hijacking vs JointQ recovery)
    q_labels = ["Qerr_m20", "Qerr_m10", "Qerr_p00", "Qerr_p10", "Qerr_p20"]
    q_vals = [-20, -10, 0, 10, 20]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)

    # Panel A: S1 fref=25 Hz
    ax = axes[0]
    s1v = v1["suites"]["S1_fref25"]
    s1p = ph["suites"]["S1_fref25"]
    ax.plot(q_vals, [s1v[q]["SC_a_Sparse"]["snr_all"] for q in q_labels], "d-.", color="#6a4c93", lw=1.8, label="SC_a_Sparse")
    ax.plot(q_vals, [s1v[q]["UQW_Calib"]["snr_all"] for q in q_labels], "^-", color="#e07a5f", lw=2.0, label="UQW_Calib (sig=0.20)")
    ax.plot(q_vals, [s1p[q]["RB_FK_FixedQ"]["snr_all"] for q in q_labels], "v--", color="#c1121f", lw=1.8, label="RB_FK_FixedQ (Posthoc)")
    ax.plot(q_vals, [s1p[q]["RB_FK_JointQ_Diff"]["snr_all"] for q in q_labels], "s-", color="#00a896", lw=2.0, label="RB_FK_JointQ (Posthoc)")
    ax.plot(q_vals, [s1p[q]["RB_FK_UQ_Diff"]["snr_all"] for q in q_labels], "o:", color="#1b6ca8", lw=1.8, label="RB_FK_UQ (logdet hijack)")
    ax.plot(q_vals, [s1v[q]["FK_UQ_Diff"]["snr_all"] for q in q_labels], "x:", color="#888888", lw=1.4, label="FK_UQ_Diff (v1 PreReg)")
    ref = v1["ei_qcomp_historical_ref"]
    ax.plot([-10, 0, 10], [ref["fref25_Q45"], ref["fref25_Q50"], ref["fref25_Q55"]], "k*--", ms=8, lw=1.4, label="MC+EI (ei_qcomp ref)")
    ax.set_title("S1 Sparse (f_ref=25 Hz): PreReg vs Posthoc SVD")
    ax.set_xlabel("Relative Q Error (%)")
    ax.set_ylabel("Full-Trace SNR (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, frameon=False, loc="best")

    # Panel B: S2b Blind Volve Dense Colored
    ax = axes[1]
    s2v = v1["suites"]["S2b_Volve_DenseCol"]
    s2p = ph["suites"]["S2b_Volve_DenseCol"]
    ax.plot(q_vals, [s2v[q]["SC_a_Dense"]["snr_all"] for q in q_labels], "d-.", color="#6a4c93", lw=1.8, label="SC_a_Dense (a=2^-13)")
    ax.plot(q_vals, [s2v[q]["UQW_Calib"]["snr_all"] for q in q_labels], "^-", color="#e07a5f", lw=2.0, label="UQW_Calib (sig=0.20)")
    ax.plot(q_vals, [s2p[q]["RB_FK_FixedQ"]["snr_all"] for q in q_labels], "v--", color="#c1121f", lw=1.8, label="RB_FK_FixedQ (Posthoc)")
    ax.plot(q_vals, [s2p[q]["RB_FK_JointQ_Diff"]["snr_all"] for q in q_labels], "s-", color="#00a896", lw=2.0, label="RB_FK_JointQ (Posthoc)")
    ax.plot(q_vals, [s2p[q]["RB_FK_UQ_Diff"]["snr_all"] for q in q_labels], "o:", color="#1b6ca8", lw=1.8, label="RB_FK_UQ (logdet hijack)")
    ax.plot(q_vals, [s2v[q]["FK_UQ_Diff"]["snr_all"] for q in q_labels], "x:", color="#888888", lw=1.4, label="FK_UQ_Diff (v1 PreReg)")
    ax.set_title("S2b Blind Volve Dense Colored (f_ref=25 Hz)")
    ax.set_xlabel("Relative Q Error (%)")
    ax.set_ylabel("Full-Trace SNR (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, frameon=False, loc="best")

    # Panel C: Posterior Q_hat recovery (RB_FK_UQ logdet hijacking vs RB_FK_JointQ recovery)
    ax = axes[2]
    qm_vals = [40, 45, 50, 55, 60]
    ax.axhline(50.0, color="k", linestyle="--", lw=1.4, label="True Q = 50")
    ax.plot(qm_vals, qm_vals, ":", color="#888888", lw=1.2, label="Input Assumed Q_m")
    ax.plot(qm_vals, [s1p[q]["RB_FK_UQ_Diff"]["q_post_mean"] for q in q_labels], "o-", color="#1b6ca8", lw=1.8, label="RB_FK_UQ Q_hat (S1: logdet hijack)")
    ax.plot(qm_vals, [s1p[q]["RB_FK_JointQ_Diff"]["q_post_mean"] for q in q_labels], "s-", color="#00a896", lw=2.0, label="RB_FK_JointQ Q_hat (S1)")
    ax.plot(qm_vals, [s2p[q]["RB_FK_JointQ_Diff"]["q_post_mean"] for q in q_labels], "s--", color="#2a9d8f", lw=1.6, label="RB_FK_JointQ Q_hat (S2b Volve)")
    ax.set_title("Implicit Q_hat Recovery vs Log-Det Hijacking")
    ax.set_xlabel("Assumed Model Q_m")
    ax.set_ylabel("Posterior Mean Q_hat")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig4_posthoc_rb_fk_diagnosis.png", bbox_inches="tight")
    plt.close(fig)
    print("Wrote figures/fig4_posthoc_rb_fk_diagnosis.png")


if __name__ == "__main__":
    main()
