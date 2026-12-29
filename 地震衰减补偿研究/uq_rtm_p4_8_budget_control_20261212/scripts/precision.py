"""Plan confirmation size on independent clusters after locking the selected budget."""
import argparse
import csv
import json
from math import ceil, comb
from pathlib import Path

import numpy as np

import budget as B
import develop as D

C, E, S, M = B.C, B.E, B.S, B.M
P = C["precision"]


def load_selection(folder):
    fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    select = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    if select["state"] != "development_passed" or not select["selected"]:
        raise SystemExit("Precision stage closed by independent selection")
    return fit, select


def collect(development, folder):
    fit, selected = load_selection(development)
    folder.mkdir()
    E.js(folder / "PRECISION_LOCK.json", dict(stage="precision", primary=selected["selected"],
         best_fixed=selected["best_qualified_fixed"], input_sha256={
             name: D.digest(development / name) for name in ("DEVELOPMENT_LOCK.json", "fit.json", "selection.json")},
         config_sha256=D.digest(B.ROOT / "config.json"), code_sha256=D.digest(Path(__file__))))
    D.collect(folder, "precision", fit)


def tests(key, primary):
    a, u = f"{primary}_allocated", f"{primary}_uniform"
    rows = []

    def add(criterion, reference, metric, limit, alternative, lower=None):
        rows.append(dict(criterion=criterion, method=a, reference=reference, metric=metric,
                         upper=limit, lower=lower, alternative=alternative))

    inside = P["noninferiority_fraction_inside"]
    if key in S.E1:
        add("E1", u, "gain", S.K["gain_db"], 0, -S.K["gain_db"])
    if key == "main/delay":
        for ref in ("P46", u):
            add("E2", ref, "l2", S.K["delay"], S.K["delay"] * inside)
        add("budget_repair", "E_allocated", "l2", 0, -P["favorable_superiority_l2"])
    if key in S.E3:
        for ref in ("P46", u):
            for metric, limit in (("tail", S.K["tail"]), ("severe", S.K["severe_rate"])):
                add("E3", ref, metric, limit, limit * inside)
    if key == "stress/wide_spread":
        add("budget_repair", "E_allocated", "tail", 0, -P["favorable_superiority_tail"])
    if key == D.MIX:
        for metric, limit in C["f1"].items():
            add("F1", "E_allocated", metric, limit, limit * inside)
        add("E4", u, "l2", 0, -P["favorable_superiority_l2"])
    return rows


def values(array, r0, metric):
    if metric == "gain":
        return array[..., 3].mean(axis=1), float(array[..., 3].mean())
    if metric == "l2":
        return array[..., 0].mean(axis=1), float(array[..., 0].mean())
    delta = array[..., 0] - r0
    if metric == "severe":
        severe = delta > S.K["severe_loss"]
        return severe.mean(axis=1), float(severe.mean())
    # Expected shortfall influence function. Empirical ties at the cutoff
    # contribute zero excess but still enter the batch denominator.
    flat = np.sort(delta, axis=None)
    m = ceil(.1 * flat.size)
    cutoff = flat[-m]
    excess = cutoff + np.maximum(delta - cutoff, 0).mean(axis=1) / (m / flat.size)
    return excess, float(flat[-m:].mean())


def event_upper(events, total):
    if events == total:
        return 1.
    lo, hi = 0., 1.
    for _ in range(50):
        p = (lo + hi) * .5
        cdf = sum(comb(total, k) * p**k * (1 - p)**(total-k) for k in range(events + 1))
        if cdf > .05:
            lo = p
        else:
            hi = p
    return (lo + hi) * .5


def plan(development, folder):
    _, selected = load_selection(development)
    lock = json.loads((folder / "PRECISION_LOCK.json").read_text(encoding="utf-8"))
    if (lock["primary"] != selected["selected"] or
        any(D.digest(development / name) != expected for name, expected in lock["input_sha256"].items()) or
        D.digest(B.ROOT / "config.json") != lock["config_sha256"] or
        D.digest(Path(__file__)) != lock["code_sha256"]):
        raise ValueError("Precision lock differs from current inputs")
    primary = selected["selected"]
    specs = list(D.jobs("formal"))
    data = {}
    rare = []
    for key, _, _, _ in D.jobs("precision"):
        with np.load(folder / (key.replace("/", "_") + ".npz")) as trial:
            r0 = trial["R0"][..., 0]
            descriptors = tests(key, primary)
            methods = {x[s] for x in descriptors for s in ("method", "reference")}
            methods_by_name = {a: trial[a] for a in methods}
            vectors = []
            for spec in descriptors:
                a, mean = values(methods_by_name[spec["method"]], r0, spec["metric"])
                b, ref = values(methods_by_name[spec["reference"]], r0, spec["metric"])
                d = a - b
                vectors.append(d - d.mean())
                spec["precision_point"] = mean - ref
                spec["batch_sd"] = float(d.std(ddof=1))
                spec["degenerate"] = bool(spec["metric"] == "severe" and np.all(d == 0))
            r0_present = len(r0)
            for name, outcomes in methods_by_name.items():
                severe = outcomes[..., 0] - r0 > S.K["severe_loss"]
                events = int(severe.any(axis=1).sum())
                if events <= 3:
                    rare.append(dict(group=key, method=name, event_batches=events, batches=r0_present,
                                     samples=severe.size, events=int(severe.sum()),
                                     upper_batch_probability=event_upper(events, r0_present)))
            data[key] = (np.stack(vectors, axis=1), descriptors)
    candidates, detail, covariance = [], [], []
    dims = P["simulations"]
    project_seed = np.random.SeedSequence(C["seeds"]["power_simulation"])
    for factor, seed in zip(P["planning_factors"], project_seed.spawn(len(P["planning_factors"]))):
        plans = {key: min(P["max_batches_per_key_condition"], ceil(count * factor))
                 if key in data else count for key, count, n, _ in specs}
        total = sum(plans.values())
        observations = sum(plans[key] * n for key, count, n, _ in specs)
        if total > P["max_total_formal_batches"]:
            candidates.append(dict(factor=factor, trials=observations, batches=total, joint=None,
                                   repair_joint=None, status="resource_cap", plan=plans))
            continue
        passes = np.ones(dims, dtype=bool)
        repair = np.ones(dims, dtype=bool)
        for (key, (vectors, desc)), local_seed in zip(data.items(), seed.spawn(len(data))):
            count = plans[key]
            n_dev = len(vectors)
            rng = np.random.default_rng(local_seed)
            # Shared whole-cluster resampling across every metric and method for each replicate.
            batch_counts = rng.multinomial(count, np.ones(n_dev) / n_dev, size=dims)
            shift = (batch_counts @ vectors) / count
            sd = np.array([s["batch_sd"] for s in desc])
            radius = 1.959963984540054 * sd / np.sqrt(count)
            estimate = np.array([s["alternative"] for s in desc]) + shift
            test = np.ones_like(estimate, dtype=bool)
            for j, spec in enumerate(desc):
                high, limit = estimate[:, j] + radius[j], spec["upper"]
                test[:, j] = high < limit if spec["criterion"] in ("E4", "budget_repair") else high <= limit
                if spec["lower"] is not None:
                    test[:, j] &= estimate[:, j] - radius[j] >= spec["lower"]
                if spec["degenerate"]:
                    # Empirical zero variance cannot establish precision at a positive alternative.
                    # Use the one-sided exact independent batch-event upper bound in this case.
                    test[:, j] = spec["alternative"] + event_upper(0, count) <= limit
            group_joint = float(test.all(axis=1).mean())
            passes &= test.all(axis=1)
            repair &= test[:, [j for j, s in enumerate(desc) if s["criterion"] != "E4"]].all(axis=1)
            for j, spec in enumerate(desc):
                detail.append(dict(factor=factor, group=key, batches=count, precision_batches=n_dev,
                                   marginal_power=float(test[:, j].mean()), condition_joint=group_joint, **spec))
            if factor == P["planning_factors"][0]:
                covariance.append(dict(group=key, tests=desc, covariance=np.cov(vectors, rowvar=False).tolist()))
        joint = float(passes.mean())
        candidates.append(dict(factor=factor, trials=observations, batches=total, joint=joint,
                               repair_joint=float(repair.mean()),
                               status="adequate" if joint >= P["joint_target"] else "precision_below_target",
                               plan=plans))
    chosen = next((p for p in candidates if p["status"] == "adequate"), None)
    E.csv_report(folder / "power_by_criterion.csv", detail)
    E.csv_report(folder / "rare_events.csv", rare)
    E.js(folder / "precision_covariance.json", covariance)
    E.js(folder / "power_plan.json", dict(primary=primary, target=P["joint_target"], selected=chosen,
        plans=candidates, state="precision_passed" if chosen else "precision_failed", method=(
            "Empirical paired whole-batch resampling with linearized expected shortfall, normal 95% "
            "CI planning radius, exact batch-any-event bound for degenerate severe comparisons."
    )))
    for row in candidates:
        print(row["factor"], row["batches"], row["joint"], row["repair_joint"], row["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "plan"))
    parser.add_argument("development", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    {"collect": collect, "plan": plan}[a.mode](a.development.resolve(), a.folder.resolve())
