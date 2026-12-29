"""Run and preserve the independent P4.8 fit and selection streams."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np

import budget as B

C, E, M, S = B.C, B.E, B.M, B.S
ROOT = B.ROOT
MIX = "mix/mixed_primary"
KEYS = tuple(dict.fromkeys((*S.E1, *S.E3)))


def digest(path):
    with path.open("rb") as f:
        return __import__("hashlib").file_digest(f, "sha256").hexdigest()


def verified_baseline():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=B.P47, text=True).strip()
    if head != C["baseline"]:
        raise ValueError(f"Unexpected P4.7 HEAD {head}")
    manifest = B.P47 / "SHA256SUMS.txt"
    sources = {manifest: digest(manifest)}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        sources[B.P47 / name] = expected
    pre_run = json.loads((B.P47 / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    for name, expected in pre_run["sha256"].items():
        sources[B.P47.parent / name] = expected
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError(f"Archived hash mismatch {path}")
    changed = subprocess.check_output(["git", "status", "--porcelain", "--", ".",
                                       str(M.P46), str(M.V.P45), str(M.V.old.P44)], cwd=B.P47)
    if changed:
        raise ValueError(f"Archived model input directories have local changes {changed!r}")
    return {p.relative_to(ROOT.parent).as_posix(): h for p, h in sources.items()}


def registered_seeds():
    historical = {}
    # P4.4 through P4.7 have archived configurations. The historical P4 baseline
    # uses 20261212 plus its regime index. The same-name exploratory archive is auxiliary.
    old_paths = [M.V.old.P44, M.V.P45, M.P46, B.P47]
    for place in old_paths:
        data = json.loads((place / "config.json").read_text(encoding="utf-8"))
        entries = data.get("seeds", {k: v for k, v in data.items() if k.endswith("_seed")})
        historical[place.name] = list(entries.values())
    historical["P4_bias_with_regime_offsets"] = list(range(20261212, 20261232))
    exploratory = Path(r"C:/Users/DELL/Documents/ChatGPT/研究") / B.P47.name / "run.py"
    if exploratory.is_file():
        historical["exploratory_run_constants"] = [
            int(value.replace("_", "")) for value in
            re.findall(r"(?<!\w)\d[\d_]{4,}(?!\w)", exploratory.read_text(encoding="utf-8"))
        ]
    seeds = C["seeds"]
    used = {s for values in historical.values() for s in values}
    if len(set(seeds.values())) != len(seeds) or used.intersection(seeds.values()):
        raise ValueError("Random stream seed collision")
    return dict(current=seeds, historical=historical)


def lock(folder):
    files = [ROOT / "config.json", ROOT / "DEVELOPMENT_PROTOCOL_ZH.md", ROOT / "Codex_P4_8_Handoff.md",
             ROOT / "scripts" / "budget.py", Path(__file__).resolve()]
    registered = dict(utc=datetime.now(timezone.utc).isoformat(), baseline=C["baseline"],
                      baseline_sha256=verified_baseline(), seeds=registered_seeds(),
                      python=platform.python_version(), numpy=np.__version__,
                      development_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    E.js(folder / "DEVELOPMENT_LOCK.json", registered)


def jobs(stage):
    if stage not in ("selection", "precision", "formal"):
        raise ValueError(stage)
    for key, count, n, spec in E.specs():
        if stage == "formal":
            count = C["initial_formal_batches"].get(key, count)
        else:
            if key not in KEYS:
                continue
            count = C[f"{stage}_batches"]
        yield key, count, n, spec


def write_trace(fp, batch_id, batch, external, doses, state, uncertainty):
    row = E.trace(batch_id, external, batch, state["receipts"])
    row.update(state, doses={k: E.serial(v) for k, v in doses.items()},
               raw_dynamic_features={k: E.serial(batch.prepared.features[k]) for k in B.SIGNALS},
               uncertainty=uncertainty)
    payload = json.dumps(row, allow_nan=False, separators=(",", ":"))
    fingerprint = sha256(payload.encode("utf-8")).hexdigest()
    fp.write(json.dumps(dict(sha256=fingerprint, decision=row), allow_nan=False,
                        separators=(",", ":")) + "\n")
    fp.flush()


def blind_audit(data, batch, external, fitted):
    def decisions(d, ext):
        rebuilt = E.observe(d, batch.prepared.grid, ext, False)
        return B.assignments(rebuilt, fitted, np.random.default_rng(72))

    original, state = decisions(data, external)
    changed = dict(data, obs=np.full_like(data["obs"], 511 + 95j),
                   truth=np.full_like(data["truth"], -.24 + 6j), holdout_eta=data["holdout_eta"] + .01,
                   center=data["center"] + .4, sensor_noise=data["sensor_noise"] - 5,
                   regime="RENAMED_REGIME", scenario="RENAMED_SCENARIO")
    alt, alt_state = decisions(changed, external)
    ix = np.arange(len(batch.a46))[::-1]
    flipped, flip_state = decisions({k: v[ix] for k, v in data.items()}, tuple(v[ix] for v in external))
    deterministic = [a for a in original if not a.endswith("shuffle_matched")]
    return dict(holdout_truth_and_label_blind=state == alt_state and
                all(np.array_equal(original[k], alt[k]) for k in original),
                permutation_equivariant=all(np.array_equal(original[k] > 0, flipped[k][ix] > 0) and
                    np.allclose(original[k], flipped[k][ix], atol=1e-10, rtol=0) for k in deterministic),
                dynamic_permutation_equivariant=state["w"] == flip_state["w"])


def collect(folder, stage, fitted):
    specs = list(jobs(stage))
    streams = np.random.SeedSequence(C["seeds"][stage]).spawn(len(specs))
    shuffle = np.random.SeedSequence(C["seeds"][stage + "_permutation"]).spawn(len(specs))
    rows, matching, diagnostics, tests, tables = [], [], [], {}, {}
    for (key, count, n, spec), data_seed, perm_seed in zip(specs, streams, shuffle):
        data_rng, ext_rng = (np.random.default_rng(s) for s in data_seed.spawn(2))
        perm = np.random.default_rng(perm_seed)
        prefix = folder / key.replace("/", "_")
        arms, states, spans = {}, [], []
        with prefix.with_suffix(".decisions.jsonl").open("x", encoding="utf-8", newline="\n") as trace:
            for i in range(count):
                grid, data, _ = E.generate(key, n, spec, data_rng, i, count)
                external, _ = M.V.external(data, "main", ext_rng)
                batch = E.observe(data, grid, external, False)
                doses, state = B.assignments(batch, fitted, perm)
                uncertainty = B.uncertainty(batch, fitted)
                write_trace(trace, i, batch, external, doses, state, uncertainty)
                result = B.score(batch, data, external, doses, state)
                if i == 0:
                    tests[key] = blind_audit(data, batch, external, fitted)
                for name, values in result.items():
                    arms.setdefault(name, []).append(values)
                states.append(state)
                spans.append(uncertainty)
        arrays = {k: np.stack(v) for k, v in arms.items()}
        with prefix.with_suffix(".npz").open("xb") as f:
            np.savez_compressed(f, trial_id=np.arange(1, count * n + 1).reshape(count, n),
                                batch_id=np.arange(1, count + 1), columns=M.COLS, **arrays)
        tables[key] = arrays
        rows.extend(S.summarize(key, arrays))
        buckets = np.array_split(np.argsort([u["span"] for u in spans], kind="stable"), 4)
        for j, indices in enumerate(buckets, 1):
            for arm in ("E_allocated", *(name + "_allocated" for name in B.CANDIDATES if name != "E")):
                value = arrays[arm][indices, :, 0]
                delta = value - arrays["R0"][indices, :, 0]
                diagnostics.append(dict(group=key, arm=arm, quartile=j, batches=len(indices), n=delta.size,
                    mean_span_db=float(np.mean([spans[i]["span"] for i in indices])),
                    outside_batches=sum(spans[i]["out_of_range"] > 0 for i in indices),
                    out_of_range_features=sum(spans[i]["out_of_range"] for i in indices),
                    l2=float(value.mean()), tail=S.tail(delta),
                    severe_count=int(np.sum(delta > S.K["severe_loss"])),
                    severe_rate=float(np.mean(delta > S.K["severe_loss"]))))
        for name in states[0]["receipts"]:
            arm = [v["receipts"][name] for v in states]
            errors = [abs(v["target"] - v["actual"]) for v in arm if v["target"] is not None]
            matching.append(dict(group=key, method=name, batches=count, trials=count*n,
                reachable=sum(v["reachable"] for v in arm), matched=sum(v["matched"] for v in arm),
                all_closed=sum(v["all_closed"] for v in arm), plateau=sum(v["plateau"] for v in arm),
                zero_energy=sum(v["zero_energy"] for v in arm), endpoint=sum(v["endpoint"] for v in arm),
                zero_clip=sum(v["zero_clip"] for v in arm), one_clip=sum(v["one_clip"] for v in arm),
                invalid=sum(v["invalid"] for v in arm), max_error_db=max(errors) if errors else None,
                dynamic_fallback=sum(v["dynamic_fallback"] is not None for v in states)))
        print(stage, key, count, n, flush=True)
    E.csv_report(folder / "methods.csv", rows)
    E.csv_report(folder / "matching.csv", matching)
    E.csv_report(folder / "uncertainty.csv", diagnostics)
    E.js(folder / "blind_audit.json", tests)
    if not all(all(test.values()) for test in tests.values()):
        raise ValueError("Decision-boundary invariance check failed")
    return tables, matching


def intervals(tables):
    result = []
    seeds = np.random.SeedSequence(C["seeds"]["selection_bootstrap"]).spawn(len(tables))
    for (key, arrays), seed in zip(tables.items(), seeds):
        by_candidate = [(f"{a}_allocated", ref) for a in B.CANDIDATES for ref in (f"{a}_uniform", "P46")]
        result.extend(S.bootstrap_pairs(key, arrays, seed, C["bootstrap_legacy"], by_candidate))
        comparisons = [(f"{a}_allocated", "E_allocated") for a in B.CANDIDATES]
        comparisons.extend((f"{a}_allocated", f"{a}_{arm}") for a in B.CANDIDATES
                           for arm in ("noise_only", "spread_only", "shuffle_matched"))
        comparisons.extend((f"{a}_uniform", "E_uniform") for a in B.CANDIDATES)
        result.extend(S.bootstrap_pairs(key, arrays, seed, C["bootstrap_new"], comparisons))
    return result


def adjudicate(tables, matching, intervals):
    checks = []
    m = {(v["group"], v["method"]): v for v in matching}
    v = {(r["group"], r["method"], r["reference"], r["replicates"]): r for r in intervals}
    old, new = C["bootstrap_legacy"], C["bootstrap_new"]
    for name in B.CANDIDATES:
        a, u = f"{name}_allocated", f"{name}_uniform"

        def check(criterion, key, reference, metric, value, operator, bound):
            passed = value >= bound if operator == ">=" else value <= bound
            checks.append(dict(candidate=name, criterion=criterion, group=key, reference=reference,
                               statistic=metric, value=value, operator=operator, bound=bound, passed=passed))

        for key in S.E1:
            r = v[key, a, u, old]
            check("E1", key, u, "gain_low", r["gain_low"], ">=", -S.K["gain_db"])
            check("E1", key, u, "gain_high", r["gain_high"], "<=", S.K["gain_db"])
            check("E1", key, u, "matching", all(m[key, z]["matched"] == m[key, z]["batches"]
                                               for z in (a, u)), ">=", True)
            check("E1", key, u, "mask_disagreement", r["mask_disagreement"], "<=", 0)
        for ref in (u, "P46"):
            check("E2", "main/delay", ref, "l2_high", v["main/delay", a, ref, old]["l2_high"], "<=", S.K["delay"])
            for key in S.E3:
                for metric, bound in (("tail", S.K["tail"]), ("severe", S.K["severe_rate"])):
                    check("E3", key, ref, metric + "_high", v[key, a, ref, old][metric + "_high"], "<=", bound)
        for metric, bound in C["f1"].items():
            check("F1", MIX, "E_allocated", metric + "_high", v[MIX, a, "E_allocated", new][metric + "_high"], "<=", bound)

    candidates = []
    for name in B.CANDIDATES:
        outcome = {k: all(c["passed"] for c in checks if c["candidate"] == name and c["criterion"] == k)
                   for k in ("E1", "E2", "E3", "F1")}
        candidates.append(dict(candidate=name, weight=B.FIXED.get(name), mixed_l2=float(
                          tables[MIX][f"{name}_allocated"][..., 0].mean()),
                          **outcome, eligible=all(outcome.values())))

    def select(values):
        if not values:
            return None
        low = min(v["mixed_l2"] for v in values)
        ties = [v for v in values if v["mixed_l2"] <= low + C["tie_l2"]]
        return min(ties, key=lambda v: (v["weight"] is None,
                   abs(v["weight"] - .5) if v["weight"] is not None else 0,
                   v["weight"] if v["weight"] is not None else 0))["candidate"]

    eligible = [v for v in candidates if v["eligible"]]
    winner = select(eligible)
    return dict(state="development_passed" if winner else "development_failed",
                selected=winner, best_qualified_fixed=select([v for v in eligible if v["weight"] is not None]),
                candidates=candidates, checks=checks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    folder = p.parse_args().output.resolve()
    folder.mkdir()
    lock(folder)
    fitted = B.fit_stream()
    E.js(folder / "fit.json", fitted)
    print("fit", len(fitted["batches"]), "batches", len(fitted["models"]), "models", flush=True)
    tables, matching = collect(folder, "selection", fitted)
    draws = intervals(tables)
    E.csv_report(folder / "intervals.csv", draws)
    outcome = adjudicate(tables, matching, draws)
    E.csv_report(folder / "screen_checks.csv", outcome["checks"])
    E.csv_report(folder / "candidates.csv", outcome["candidates"])
    E.js(folder / "selection.json", outcome)
    print(outcome["state"], outcome["selected"], flush=True)


if __name__ == "__main__":
    main()
