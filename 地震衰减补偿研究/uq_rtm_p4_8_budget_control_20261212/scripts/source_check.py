"""Separate calibration record checks on paired development observations."""
import argparse
from pathlib import Path

import numpy as np

import budget as B

M, E, S, C = B.M, B.E, B.S, B.C
NEW = ("same_origin_agreement", "independent_understated_error")
SOURCES = (*E.SOURCES, *NEW)


def record_inputs(data, scenario, rng):
    if scenario not in NEW:
        obs, injected, verification, required, se = M.ext_source(data, scenario, rng)
        n = len(required)
        anchor_root = np.ones(n, dtype=int)
        repeat_root = np.where(np.isfinite(verification), 2, 0)
        precision_actual = se.copy()
    else:
        obs, injected = M.V.external(data, "bad_anchor" if scenario == NEW[0] else "independent_anchor", rng)
        n = len(injected)
        required = np.ones(n, dtype=bool)
        anchor_root = np.ones(n, dtype=int)
        if scenario == NEW[0]:
            verification = obs[0][:, 3].copy()
            repeat_root = anchor_root.copy()
            se = precision_actual = np.full(n, .0007)
        else:
            repeat_root = np.full(n, 2, dtype=int)
            se = np.full(n, .00012)
            precision_actual = np.full(n, .003)
            verification = data["center"][:, 3] + precision_actual * rng.normal(size=n)
    return obs, verification, required, se, anchor_root, repeat_root, injected, precision_actual


def guards(obs, verification, required, se, anchor_root, repeat_root):
    old, conflict = M.record_guard(obs, verification, required, se)
    distinct = (anchor_root > 0) & (repeat_root > 0) & (anchor_root != repeat_root)
    precision_valid = np.isfinite(se) & (se > 0) & np.isfinite(obs[1][:, 3]) & (obs[1][:, 3] > 0)
    return old, old | (required & (~distinct | ~precision_valid)), conflict


def source_stream(folder):
    rows, provenance = [], []
    plans = [job for job in E.specs() if job[0] in ("main/zero", "main/delay")]
    seeds = np.random.SeedSequence(C["seeds"]["source_development"]).spawn(len(plans))
    for (key, _, n, spec), seed in zip(plans, seeds):
        count = C["selection_batches"]
        generators = [np.random.default_rng(s) for s in seed.spawn(1 + len(SOURCES))]
        per_source = {s: {} for s in SOURCES}
        register = {s: [] for s in SOURCES}
        for i in range(count):
            grid, data, _ = E.generate(key, n, spec, generators[0], i, count)
            p = M.V.prepare(data["powers"], data["cross"], data["floor"], data["smooth"], grid)
            for scenario, rng in zip(SOURCES, generators[1:]):
                obs, z, required, se, root1, root2, injected, actual_se = record_inputs(data, scenario, rng)
                batch = M.acquire(p, obs, True)
                a, _ = M.plan(batch, B.ARCHIVED_FIT, C["lambda"], np.random.default_rng(0))
                original = a["allocated"]
                old, chain, conflict = guards(obs, z, required, se, root1, root2)
                outcomes = {"R0": M.loss(data, batch, np.zeros(n)),
                            "P47_allocated": M.loss(data, batch, original),
                            "three_sigma": M.loss(data, batch, np.where(old, 0, original), old),
                            "verified_lineage": M.loss(data, batch, np.where(chain, 0, original), chain)}
                for arm, result in outcomes.items():
                    per_source[scenario].setdefault(arm, []).append(result)
                register[scenario].append(dict(batch_id=i + 1, trial_ids=list(range(i*n + 1, (i+1)*n + 1)),
                    observed=[E.serial(x) for x in obs], verification=E.serial(z), required=required.tolist(),
                    nominal_sigma=se.tolist(), anchor_root=root1.tolist(), repeat_root=root2.tolist(),
                    scoring_only=dict(injected=injected.tolist(), actual_sigma=actual_se.tolist()),
                    conflict=conflict.tolist(), three_sigma_refused=old.tolist(), lineage_refused=chain.tolist()))
        for scenario in SOURCES:
            group = f"source/{key.split('/')[1]}__{scenario}"
            arrays = {m: np.stack(t) for m, t in per_source[scenario].items()}
            rows.extend(S.summarize(group, arrays))
            traces = register[scenario]
            provenance.append(dict(group=group, trials=count*n, batches=count,
                required=sum(sum(t["required"]) for t in traces),
                repeated_root=sum(sum(a == b and a != 0 for a, b in zip(t["anchor_root"], t["repeat_root"]))
                                  for t in traces),
                conflict=sum(sum(t["conflict"]) for t in traces),
                three_sigma_refused=sum(sum(t["three_sigma_refused"]) for t in traces),
                lineage_refused=sum(sum(t["lineage_refused"]) for t in traces)))
            group_file = folder / group.replace("/", "_")
            E.compressed(group_file.with_suffix(".json.gz"), dict(group=group, columns=M.COLS,
                           methods=E.package(arrays), records=traces))
        print("source development", key, count, n, len(SOURCES), flush=True)
    E.csv_report(folder / "methods.csv", rows)
    E.csv_report(folder / "provenance.csv", provenance)
    equal_inputs = M.V.old.previous.counterexample()
    E.js(folder / "equal_observation_counterexample.json", equal_inputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    d = p.parse_args().output.resolve()
    d.mkdir()
    source_stream(d)
