"""Recompute decision receipts, paired tables, screening and source contrasts."""
import argparse
import csv
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np

import budget as B
import develop as D
import precision as P
import source_check as Q

M, S, E, C = B.M, B.S, B.E, B.C


def require(ok, label):
    if not ok:
        raise ValueError(label)


def same_csv(file, rows):
    with file.open(encoding="utf-8", newline="") as f:
        actual = list(csv.DictReader(f))
    expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
    require(actual == expected, f"Incomplete or changed export: {file}")


def receipt_audit(row, arrays, i, distribution):
    powers = np.asarray(row["hf_train"])
    full = np.asarray(row["hf_full_loggain"])
    alpha = np.asarray(row["base_dose"])
    on = np.asarray(row["eligible"])
    require(np.array_equal(alpha > 0, on), "P4.6 eligibility")
    fit = B.ARCHIVED_FIT
    z = (np.asarray(row["features"]) - fit["center"]) / fit["scale"]
    prediction = np.clip(np.r_[1, np.clip(z, -4, 4)] @ fit["coef"], .08, 1.)

    def measured(a):
        raw = powers.sum(axis=1)
        db = np.zeros(len(powers))
        positive = raw > 0
        response = (powers[positive] * np.exp(2 * (full[positive] * a[positive, None]))).sum(axis=1)
        db[positive] = (10 / np.log(10)) * np.log(response / raw[positive])
        return db

    base, predicted = measured(alpha).mean(), measured(prediction * on).mean()
    np.testing.assert_allclose([base, predicted, prediction], [row["b46"], row["b47"], row["prediction"]],
                               atol=1e-12, rtol=0)
    w = row["w"]
    source = np.array([row["raw_dynamic_features"][s] for s in B.SIGNALS], dtype=float)
    if source.shape[1] < 8 or not np.isfinite(source).all():
        require(w["F"] == .5 and row["dynamic_fallback"] is not None, "Dynamic fallback mismatch")
    else:
        iqr = np.subtract(*np.percentile(source, [75, 25], axis=1))
        p = (distribution <= iqr).sum(axis=0) / len(distribution)
        np.testing.assert_allclose([w["F"], *row["ablation_w"].values()], [
            np.clip(2 * np.mean(v) - .5, 0, 1) for v in (p, np.delete(p, 0), np.delete(p, 1), np.delete(p, 2))
        ], atol=1e-14, rtol=0)

    def centered(v):
        offset = np.zeros(len(v))
        if on.any():
            offset[on] = v[on] - v[on].mean()
        return offset

    offsets = {
        "uniform": np.zeros(len(on)),
        "allocated": C["lambda"] * centered(alpha),
        "shuffle_matched": C["lambda"] * centered(np.asarray(row["shuffled_a46"])),
        "noise_only": C["lambda"] * centered(-np.clip(np.nan_to_num(source[0], posinf=0, neginf=0) / .3, 0, 1)),
        "spread_only": C["lambda"] * centered(-np.clip(np.nan_to_num(source[1], posinf=0, neginf=0) / .005, 0, 1))
    }
    for name, expected in row["doses"].items():
        score = arrays[name][i]
        a = np.asarray(expected)
        require(np.array_equal(a, score[:, 6]), (name, "unsealed dose"))
        np.testing.assert_allclose(measured(a), score[:, 7], atol=2e-12, rtol=0)
        if name not in row["receipts"]:
            continue
        r = row["receipts"][name]
        kind, arm = name.split("_", 1)
        if name == "B46_lambda1":
            offset, target = centered(alpha), base
            np.testing.assert_allclose(a, alpha, atol=1e-8, rtol=0)
        elif arm in B.ABLATIONS:
            offset = offsets["allocated"]
            target = base + row["ablation_w"][arm] * (predicted - base)
        else:
            offset = offsets[arm]
            target = base + w[kind] * (predicted - base)
        reconstructed = np.clip(r["center"] + offset, 0, 1) * on
        actual = measured(a).mean()
        np.testing.assert_allclose(a, reconstructed, atol=1e-12, rtol=0)
        np.testing.assert_allclose([target, actual], [r["target"], r["actual"]], atol=2e-12, rtol=0)
        require(r["matched"] == (r["reachable"] and
            (r["plateau"] or abs(target - actual) <= C["match_tolerance_db"])), (name, "matched flag"))
        require((r["zero_clip"], r["one_clip"]) == (int((on & (a == 0)).sum()),
                    int((on & (a == 1)).sum())), (name, "clipping count"))


def stage_audit(root, stage, fitted):
    folder = root / ("development" if stage == "selection" else stage)
    tables, methods = {}, []
    with (folder / "matching.csv").open(encoding="utf-8", newline="") as f:
        matching = list(csv.DictReader(f))
    gain = {(r["group"], r["method"]): r for r in matching}
    normalized = []
    tests = json.loads((folder / "blind_audit.json").read_text(encoding="utf-8"))
    require(all(all(row.values()) for row in tests.values()), "blind tests")
    for key, count, n, _ in D.jobs(stage):
        prefix = folder / key.replace("/", "_")
        with np.load(prefix.with_suffix(".npz")) as fh:
            require(np.array_equal(fh["trial_id"], np.arange(1, count*n + 1).reshape(count, n)), "trial IDs")
            require(np.array_equal(fh["batch_id"], np.arange(1, count + 1)), "batch IDs")
            require(tuple(fh["columns"]) == M.COLS, "sample columns")
            arrays = {a: fh[a] for a in fh.files if a not in ("trial_id", "batch_id", "columns")}
        require(all(a.shape == (count, n, len(M.COLS)) for a in arrays.values()), "paired data shape")
        for name, a in arrays.items():
            require(np.all((a[..., 6] > 0) == (a[..., 1] == 1)), (name, "dose and switch"))
            require(np.all(a[..., 0][a[..., 1] == 0] == arrays["R0"][..., 0][a[..., 1] == 0]),
                    (name, "R0 fallback"))
        traces = []
        with prefix.with_suffix(".decisions.jsonl").open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                seal = json.loads(line)
                row = seal["decision"]
                payload = json.dumps(row, allow_nan=False, separators=(",", ":")).encode()
                require(row["batch_id"] == i + 1 and sha256(payload).hexdigest() == seal["sha256"],
                        (key, i, "decision seal"))
                receipt_audit(row, arrays, i, np.asarray(fitted["distribution"]))
                traces.append(row)
        require(len(traces) == count, "decision count")
        for name in traces[0]["receipts"]:
            saved = gain[key, name]
            states = [r["receipts"][name] for r in traces]
            require(int(saved["matched"]) == sum(r["matched"] for r in states), "matching export")
            require(int(saved["batches"]) == count, "matching export batch count")
            normalized.append(dict(saved, matched=int(saved["matched"]), batches=count))
        methods.extend(S.summarize(key, arrays))
        tables[key] = arrays
        print("audited", stage, key, count, len(arrays), flush=True)
    same_csv(folder / "methods.csv", methods)
    return tables, normalized


def source_audit(folder):
    table = []
    for case in ("zero", "delay"):
        for scenario in Q.SOURCES:
            group = f"source/{case}__{scenario}"
            with gzip.open(folder / (group.replace("/", "_") + ".json.gz"), "rt", encoding="utf-8") as f:
                raw = json.load(f)
            arrays = {k: np.asarray(v, dtype=float) for k, v in raw["methods"].items()}
            for i, r in enumerate(raw["records"]):
                obs = tuple(np.asarray(v, dtype=t) for v, t in zip(r["observed"], (float, float, int, bool)))
                old, chain, conflict = Q.guards(obs, np.asarray(r["verification"], dtype=float),
                    np.asarray(r["required"]), np.asarray(r["nominal_sigma"]),
                    np.asarray(r["anchor_root"]), np.asarray(r["repeat_root"]))
                require(np.array_equal(old, r["three_sigma_refused"]) and
                        np.array_equal(chain, r["lineage_refused"]) and np.array_equal(conflict, r["conflict"]),
                        (group, i, "source guard records"))
                original = arrays["P47_allocated"][i, :, 6]
                for arm, refusal in (("three_sigma", old), ("verified_lineage", chain)):
                    require(np.array_equal(arrays[arm][i, :, 6], np.where(refusal, 0, original)),
                            (group, i, "source guard not connected"))
            table.extend(S.summarize(group, arrays))
    same_csv(folder / "methods.csv", table)
    print("audited 38 source groups and four methods per group", flush=True)


def run(root):
    archived = importlib.util.spec_from_file_location("p47_audit", B.P47 / "scripts" / "audit_report_integrity.py")
    module = importlib.util.module_from_spec(archived)
    archived.loader.exec_module(module)
    module.code_audit()
    choice_dir = root / "development"
    lock = json.loads((choice_dir / "DEVELOPMENT_LOCK.json").read_text(encoding="utf-8"))
    require(lock["baseline_sha256"] == D.verified_baseline(), "archived dependency seal")
    require(lock["seeds"] == D.registered_seeds(), "random stream register")
    for name, fingerprint in lock["development_sha256"].items():
        require(D.digest(root / name) == fingerprint, (name, "development code seal"))
    fit, selected = P.load_selection(choice_dir)
    require(len(fit["batches"]) == C["fit_batches"] and len(fit["models"]) == C["fit_resamples"], "fit counts")
    table, matches = stage_audit(root, "selection", fit)
    draws = D.intervals(table)
    same_csv(choice_dir / "intervals.csv", draws)
    require(D.adjudicate(table, matches, draws) == selected, "screening decision")
    if (root / "precision" / "power_plan.json").exists():
        stage_audit(root, "precision", fit)
    source_audit(root / "source_development")
    for tag, expected in (("p47", 387), ("p48", 738)):
        native = json.loads((root / "fixed_inputs" / tag / "matlab_comparison.json").read_text(encoding="utf-8"))
        require(native["passes"] and native["n"] == expected and native["max_abs"] <= 1e-10, (tag, "MATLAB"))
    print("Baseline, sealed dose replay, candidate screening, full method exports and fixed inputs verified.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
