"""Export complete development interaction and failure indices, plus budget curves."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

import budget as B
import develop as D

S, E, C = B.S, B.E, B.C


def read_csv(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def derived(root, output):
    chosen = json.loads((root / "development/selection.json").read_text(encoding="utf-8"))["selected"]
    seed = np.random.SeedSequence(C["seeds"]["selection_bootstrap"])
    stages = ("development", "precision")
    intervals, curve, outrank = [], [], []
    with (output / "budget_interaction_by_batch.csv").open("x", newline="", encoding="utf-8") as out, gzip.open(
            output / "failure_index.csv.gz", "xt", newline="", encoding="utf-8") as failure:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("stage", "group", "batch_id", "budget", "budget_delta_l2_lambda0",
                         "budget_delta_l2_lambda025", "difference_in_differences_l2"))
        index = csv.writer(failure, lineterminator="\n")
        index.writerow(("stage", "group", "trial_id", "batch_id", "method", "l2", "r0_delta",
                        "chosen_delta", "worse_than_r0", "severe", "beats_chosen"))
        for stage, phase_seed in zip(stages, seed.spawn(len(stages))):
            folder = root / stage
            match = {(r["group"], r["method"]): r for r in read_csv(folder / "matching.csv")}
            rows = {(r["group"], r["method"]): r for r in read_csv(folder / "methods.csv")}
            jobs = list(D.jobs("selection" if stage == "development" else "precision"))
            for (key, count, n, _), s in zip(jobs, phase_seed.spawn(len(jobs))):
                prefix = folder / key.replace("/", "_")
                with np.load(prefix.with_suffix(".npz")) as f:
                    begin = f["R0"][..., 0]
                    primary = f[f"{chosen}_allocated"][..., 0]
                    sampled = np.random.default_rng(s).integers(count, size=(C["bootstrap_new"], count))
                    r_chosen = rows[key, f"{chosen}_allocated"]
                    for name in f.files:
                        if name in ("trial_id", "batch_id", "columns"):
                            continue
                        values = f[name][..., 0]
                        d0, dc = values - begin, values - primary
                        bad = d0 > 1e-12
                        severe = d0 > S.K["severe_loss"]
                        wins = dc < -1e-12
                        for batch, trial in zip(*np.where(bad | wins)):
                            index.writerow((stage, key, batch * n + trial + 1, batch + 1, name,
                                values[batch, trial], d0[batch, trial], dc[batch, trial],
                                bool(bad[batch, trial]), bool(severe[batch, trial]), bool(wins[batch, trial])))
                        r = rows[key, name]
                        outrank.append(dict(stage=stage, group=key, method=name, against=f"{chosen}_allocated",
                            n=n*count, sample_wins=int(wins.sum()), worsen_count=int(bad.sum()),
                            severe_count=int(severe.sum()), l2_difference=float(r["mean_l2"])-float(r_chosen["mean_l2"]),
                            tail_difference=float(r["tail10"])-float(r_chosen["tail10"]),
                            severe_difference=float(r["severe_rate"])-float(r_chosen["severe_rate"])))
                    with prefix.with_suffix(".decisions.jsonl").open(encoding="utf-8") as trace:
                        weights = [json.loads(line)["decision"]["w"] for line in trace]
                    for candidate in B.CANDIDATES:
                        u = f[f"{candidate}_uniform"][..., 0].mean(axis=1) - f["E_uniform"][..., 0].mean(axis=1)
                        a = f[f"{candidate}_allocated"][..., 0].mean(axis=1) - f["E_allocated"][..., 0].mean(axis=1)
                        interaction = a - u
                        for i, (x, y, d) in enumerate(zip(u, a, interaction), 1):
                            writer.writerow((stage, key, i, candidate, x, y, d))
                        for metric, vector in (("budget_at_lambda0", u), ("budget_at_lambda025", a),
                                               ("difference_in_differences", interaction)):
                            lo, hi = np.quantile(vector[sampled].mean(axis=1), [.025, .975])
                            intervals.append(dict(stage=stage, group=key, budget=candidate, metric=metric, n=n*count,
                                mean_delta=float(vector.mean()), low=lo, high=hi, bootstrap=C["bootstrap_new"]))
                        if key in ("main/delay", "stress/wide_spread", D.MIX):
                            actual_w = [v[candidate] for v in weights]
                            for arm in ("uniform", "allocated"):
                                name = f"{candidate}_{arm}"
                                r, m = rows[key, name], match[key, name]
                                curve.append(dict(stage=stage, group=key, budget=candidate,
                                    w_mean=float(np.mean(actual_w)), w_min=min(actual_w), w_max=max(actual_w),
                                    arm=arm, gain_hf=float(r["gain_hf"]), reachable=int(m["reachable"]),
                                    batches=count, trials=n*count, mean_l2=float(r["mean_l2"]),
                                    tail=float(r["tail10"]), severe=int(r["severe_count"]),
                                    fallback=int(m["dynamic_fallback"]) if candidate == "F" else 0))
        for r in read_csv(root / "source_development" / "methods.csv"):
            group, method = r["group"], r["method"]
            scenario = group.replace("/", "_")
            if method != "R0":
                continue
            with gzip.open(root / "source_development" / (scenario + ".json.gz"), "rt", encoding="utf-8") as f:
                raw = json.load(f)
            base = np.asarray(raw["methods"]["R0"])[..., 0]
            ref = np.asarray(raw["methods"]["P47_allocated"])[..., 0]
            n = base.shape[1]
            for name, cells in raw["methods"].items():
                values = np.asarray(cells)[..., 0]
                bad, wins = values - base > 1e-12, values - ref < -1e-12
                severe = values - base > S.K["severe_loss"]
                for b, i in zip(*np.where(bad | wins)):
                    index.writerow(("source_development", group, b*n + i + 1, b + 1, name,
                        values[b, i], values[b, i]-base[b, i], values[b, i]-ref[b, i],
                        bool(bad[b, i]), bool(severe[b, i]), bool(wins[b, i])))
    E.csv_report(output / "budget_interactions.csv", intervals)
    E.csv_report(output / "budget_curves.csv", curve)
    E.csv_report(output / "all_method_contrasts.csv", outrank)
    return curve


def chart(curve, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import MaxNLocator

    font = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.9), layout="constrained")
    fig.suptitle("P4.8 独立开发筛选 · 固定预算权重与补偿结果", fontproperties=font, fontsize=18)
    groups = [("main/delay", "delay / 平均 L2", "mean_l2"),
              ("stress/wide_spread", "大块间差异 / 尾部损失", "tail"),
              (D.MIX, "主混合 / 尾部损失", "tail")]
    for ax, (group, title, metric) in zip(axs, groups):
        fixed = [r for r in curve if r["stage"] == "development" and r["group"] == group and r["budget"] in B.FIXED]
        u, a = ([v for v in fixed if v["arm"] == arm] for arm in ("uniform", "allocated"))
        x = [v["w_mean"] for v in u]
        ax.axvspan(.478, .522, color="#e0efe9", zorder=0)
        for rows, color, marker, label in ((u, "#606f82", "s", "统一 λ=0"), (a, "#087456", "o", "缩减 λ=0.25")):
            ax.plot(x, [v[metric] for v in rows], color=color, marker=marker, linewidth=2, label=label)
        ax.set_title(f"{title}\n{u[0]['batches']} 批 · {u[0]['trials']:,} 例", fontproperties=font, fontsize=12)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xticks(x, [f"{w:.2f}\n{r['gain_hf']:.2f} / {s['gain_hf']:.2f}\n{r['reachable']/r['batches']:.0%} / {s['reachable']/s['batches']:.0%}"
                         for w, r, s in zip(x, u, a)], fontsize=8)
        ax.set_xlabel("w · 实际增益 dB · 可达批率\n各行按统一 / 缩减展示", fontproperties=font, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", prop=font, frameon=False)
    fig.savefig(output / "budget_curves.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--matplotlib-dir", type=Path)
    a = parser.parse_args()
    if a.matplotlib_dir:
        import sys
        sys.path.append(str(a.matplotlib_dir))
    where = a.root.resolve()
    output = where / "exports"
    output.mkdir()
    chart(derived(where, output), output)
