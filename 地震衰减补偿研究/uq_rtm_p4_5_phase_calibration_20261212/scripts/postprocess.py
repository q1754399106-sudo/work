"""Derive the complete report index and sample-level phase attribution."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
Z = P / "results"
summary = json.loads((Z / "summary.json").read_text(encoding="utf-8"))
config = json.loads((P / "config.json").read_text(encoding="utf-8"))
with gzip.open(Z / "trials.json.gz", "rt", encoding="utf-8") as handle:
    raw = json.load(handle)
groups = {}
for r in summary["rows"]:
    groups.setdefault((r["family"], r["case"]), []).append(r)

lines = ["# 全条件反超与恶化索引", "",
         "最低值只在非真值对照中比较。组内均值差小于 1e−12 视为同值。完整列及真值对照见 [全方法 CSV](results/summary.csv)。", ""]
for family,title in (("main","主试验"),("stress","压力试验"),("source","来源试验")):
    lines.extend([f"## {title}", "",
                  "| 条件 | 最低非真值方法 | 最低 L2 | 低于主方案的方法 | 高于 R0 的方法 |",
                  "|---|---|---:|---|---|"])
    for (family_name, case), rows in groups.items():
        if family_name != family:
            continue
        primary = "source_policy" if family == "source" else summary["primary"]
        candidates = [r for r in rows if r["method"] != "oracle"]
        best = min(r["mean_l2"] for r in candidates)
        minima = [r["method"] for r in candidates if abs(r["mean_l2"] - best) <= 1e-12]
        m = next(r for r in rows if r["method"] == primary)
        beat = [r["method"] for r in rows if r["mean_l2"] < m["mean_l2"]-1e-12]
        bad = [r["method"] for r in rows if r["r0_mean"] > 1e-12]
        lines.append(f"| {case} | {', '.join(minima)} | {best:.5f} | "
                     f"{', '.join(beat) or '无'} | {', '.join(bad) or '无'} |")
    lines.extend(["", "反超主推与恶化核查。末两列均保留全部反超或劣于 R0 的方法。", ""])
(P/"RESULTS_INDEX_ZH.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")

thresholds = config["phase"]
records = []
for key, group in raw["groups"].items():
    if not key.startswith("main/"):
        continue
    m = {key:np.asarray(values) for key,values in group["methods"].items()}
    diagnostics = group["phase"]
    a = m["fused_old"]
    b = m["fused_new"]
    c = m[summary["primary"]]
    for j, (v0,v1,v2) in enumerate(zip(a,b,c)):
        d = {k: values[j] for k,values in diagnostics.items()}
        def larger(name, limit):
            return d[name] is not None and d[name] > thresholds[limit]
        records.append(dict(
            regime=group["meta"]["regime"], trial=j+1, old_open=int(v0[1]), new_open=int(v1[1]),
            p45_open=int(v2[1]), r0_l2=m["R0"][j,0], old_l2=v0[0], new_l2=v1[0], p45_l2=v2[0],
            p45_minus_old=v2[0]-v0[0], p45_minus_new=v2[0]-v1[0],
            delay_selected=d["choose_delay"], fit_rejected=d["reject"], uncertainty_ceiling=larger("se","guard_max_se"),
            discrepancy_floor=larger("lower","guard_tol"), high_leverage=d["high_leverage"],
            poor_cv=larger("cv","cv_max_loss"), poor_rms=larger("rms","rms_max"),
            jackknife_gap=d["gap"], jackknife_se=d["se"],
        ))
assert len(records) == config["main_n"]*7
dominant = [r for r in records if r["regime"]=="delay" and r["new_open"] and not r["p45_open"]]
print(f"Delay cases closed only by P4.5: {len(dominant)}; above SE ceiling: "
      f"{sum(r['uncertainty_ceiling'] for r in dominant)}")
with (Z/"phase_cases.csv").open("w",encoding="utf-8",newline="") as out:
    writer=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
print(f"{len(groups)} conditions indexed, {len(records)} sample-level phase rows verified")
