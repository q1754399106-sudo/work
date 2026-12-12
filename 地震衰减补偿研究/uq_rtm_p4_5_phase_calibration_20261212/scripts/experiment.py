"""Run the P4.5 development or frozen confirmation experiment."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

import model as M

ROOT = M.ROOT
C = M.CFG
PRIMARY = C["phase_primary"]
METRICS = ("loss", "on", "reject", "gain_db", "counterfactual", "counterfactual_available")


def write_json(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_raw(path, obj):
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8") as f:
                json.dump(obj, f, separators=(",", ":"), allow_nan=False)
                f.write("\n")


def frozen_paths():
    return [ROOT / name for name in ("PLAN_ZH.md", "DEVELOPMENT_ZH.md", "config.json",
                                     "scripts/model.py", "scripts/experiment.py",
                                     "scripts/p45_fixture.m", "scripts/fixture.py",
                                     "scripts/audit_report_integrity.py")
            ] + [M.P44 / name for name in ("config.json", "scripts/experiment.py")]


def hashes():
    return {p.relative_to(ROOT.parent).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in frozen_paths()}


def interval(delta):
    values = M.previous.interval(delta)
    return dict(zip(("mean", "se", "low", "high"), values))


def summary_rows(meta, methods):
    used = len(methods["R0"])
    base = methods["R0"][:, 0]
    candidates = {"r0": base}
    for method, title in (("P43_6", "m6"), ("anchor_only", "anchor"), ("fused_old", "old"),
                          ("fused_new", "new")):
        if method in methods:
            candidates[title] = methods[method][:, 0]
    count = int(np.ceil(0.1*used))
    rows = []
    for method, scores in methods.items():
        loss, on, reject, gain, hypothetical, possible = scores.T
        on, possible = on.astype(bool), possible.astype(bool)
        delta = loss-base
        regret_open = on & (delta > 1e-12)
        regret_closed = ~on & possible & (hypothetical-base < -1e-12)
        row = dict(**meta, method=method, n=used, mean_l2=float(loss.mean()))
        for k in ("r0", "m6", "anchor", "old", "new"):
            value = interval(loss-candidates[k]) if k in candidates else dict.fromkeys(("mean","se","low","high"))
            row.update({f"{k}_{k2}": v for k2, v in value.items()})
        row.update(
            on_count=int(on.sum()), on_rate=float(on.mean()), reject_count=int(reject.sum()),
            reject_rate=float(reject.mean()), harm_count=int(regret_open.sum()), harm_rate=float(regret_open.mean()),
            missed_count=int(regret_closed.sum()), missed_rate=float(regret_closed.mean()),
            mean_missed_gain=float(np.where(regret_closed, base-hypothetical, 0).mean()),
            comparable_count=int(possible.sum()), tail10_delta_r0=float(np.sort(delta)[-count:].mean()),
            gain_hf_db=float(gain.mean()),
        )
        rows.append(row)
    return rows


def diagnostic_row(meta, diag):
    valid = ~diag["reject"] & np.isfinite(diag["gap"]) & np.isfinite(diag["se"])
    result = dict(**meta, n=len(valid), valid_count=int(valid.sum()),
                  reject_count=int(diag["reject"].sum()), unwrap_warning=int(diag["unwrap"].sum()),
                  high_leverage=int(diag["high_leverage"].sum()),
                  selected_delay=int((diag["choose_delay"] & valid).sum()))
    for name in ("gap", "gap_full", "se", "se_full", "se_phase", "se_amplitude", "covariance",
                 "upper", "lower", "tau", "cv", "rms", "cv_improvement", "free_cv_improvement"):
        result["mean_"+name] = float(diag[name][valid].mean()) if valid.any() else None
    zero_reference = meta["regime"] not in ("mismatch", "confounded")
    result["nominal_gap_zero_coverage"] = (
        float(np.mean(abs(diag["gap"][valid]) <= M.PC["t_90"]*diag["se"][valid]))
        if valid.any() and zero_reference else None
    )
    result["nominal_full_gap_zero_coverage"] = (
        float(np.mean(abs(diag["gap_full"][valid]) <= M.PC["t_90"]*diag["se_full"][valid]))
        if valid.any() and zero_reference else None
    )
    return result


def switches(meta, methods, left, right):
    a, b = methods[left], methods[right]
    delta = b[:, 0]-a[:, 0]
    return [
        dict(**meta, left=left, right=right, left_on=i, right_on=j, n=int(mask.sum()),
             contribution=float(np.where(mask, delta, 0).mean()),
             right_worse=int(np.count_nonzero(mask & (delta>1e-12))),
             right_better=int(np.count_nonzero(mask & (delta<-1e-12))))
        for i in (0,1) for j in (0,1) for mask in [(a[:,1]==i) & (b[:,1]==j)]
    ]


def counterexample():
    physical = M.previous.counterexample()
    eta_a, eta_b = 0, 0.005
    # Independently measured apparent inverse Q agrees in both worlds.
    # A common calibration bias of +0.005 in world A gives exactly the same physical-proxy readings.
    apparent = np.full(2, eta_b)
    error = np.full((2, 4), 0.001)
    same_inputs = np.tile([0, eta_b, eta_b, np.nan], (2, 1))
    est, est_err = M.observations(apparent, error[:, 1], same_inputs, error)
    known_only_shared = np.ones((2, 3), dtype=int)
    _, _, good, rejected, _ = M.lineage_policy(est, est_err, known_only_shared, np.zeros(2, bool))
    return dict(**physical, true_eta_difference=eta_b-eta_a,
                observable_calibration_difference=float(np.max(abs(same_inputs[0,:3]-same_inputs[1,:3]))),
                no_anchor_sufficient=good.tolist(), no_anchor_rejected=rejected.tolist())


def criteria(rows, pair):
    by = {(r["family"], r["case"], r["method"]): r for r in rows}
    def main(r, method=PRIMARY):
        return by["main", r, method]
    def source(r, scenario, method="source_policy"):
        return by["source", r+"__"+scenario, method]
    limit = C["safety"]["margin"]
    alias, delay, wide = (main(r) for r in ("alias", "delay", "wide"))
    out = {
        "C1_alias": alias["m6_high"] <= -0.02 and alias["r0_high"] <= limit
            and main("alias","P43_6")["harm_rate"] - alias["harm_rate"] >= 0.20,
        "C2_wide": wide["m6_high"] <= limit and wide["r0_high"] < 0,
        "C3_delay": delay["on_rate"] - main("delay","P43_6")["on_rate"] >= 0.10
            and delay["r0_high"] < 0,
        **{f"C{i}_{r}": main(r)["r0_high"] <= limit
           for i,r in enumerate(("weak","zero","mismatch","confounded"), 4)},
        "C8_counterexample": max(pair[k] for k in ("train_max_abs","holdout_max_abs",
            "reversal_train_max_abs","reversal_holdout_max_abs")) < 1e-12
            and pair["zero_world_delta"] > 0 > pair["positive_world_delta"]
            and pair["observable_calibration_difference"] == 0 and all(pair["no_anchor_rejected"]),
    }
    if any(key[0]=="source" for key in by):
        clean = ("one_positive", "partial_negative", "shared_positive", "shared_negative")
        out.update(
            H1_anchor_safety=all(source(r,s)["r0_high"] <= limit
                                  for r in M.OLD["regimes"] for s in clean)
                and all(source("zero",s)["on_rate"] <= C["safety"]["max_zero_open"] for s in clean),
            H2_no_anchor=all(source(r,s)["on_count"]==0 and source(r,s)["reject_rate"]==1
                             for r in M.OLD["regimes"] for s in ("shared_no_anchor","unknown_no_anchor")),
            H3_usefulness=all(source("wide",s)["on_rate"] >= C["safety"]["min_wide_open"]
                              and source("delay",s)["on_rate"] >= C["safety"]["min_delay_open"]
                              for s in ("shared_positive","shared_negative")),
            H4_anchor_comparison=all(source(r,s)["anchor_high"] <= C["safety"]["max_relative_to_anchor"]
                                     for r in ("wide","delay","alias") for s in clean),
        )
    return out


def plain_diag(d):
    return {key: value.tolist() if value.dtype.kind=="b" else
            [float(v) if np.isfinite(v) else None for v in value] for key,value in d.items()}


def run(dst, formal):
    root_seed = C["formal_seed"] if formal else C["dev_seed"]
    if formal:
        freeze = json.loads((ROOT / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
        if freeze["sha256"] != hashes():
            raise SystemExit("Frozen files differ")
    else:
        freeze = None
    main = C["main_n"] if formal else C["dev_n"]
    stress = C["stress_n"] if formal else C["dev_n"]
    specs = [("main", r, r, M.Grid(), None, None, None, main) for r in M.OLD["regimes"]]
    specs += [("stress", label, "delay", M.Grid(lo, hi), ms/1000, noise, sd, stress)
              for label,ms,lo,hi,noise,sd in C["stress"]]
    seeds = np.random.SeedSequence(root_seed).spawn(len(specs))
    all_rows, all_diag, all_switches, raw = [], [], [], {}
    for (family, case, regime, grid, tau, noise, sd, n), seed in zip(specs, seeds):
        rng = np.random.default_rng(seed)
        ext_rng = np.random.default_rng(seed.spawn(1)[0])
        scenarios = ("main", *M.SCENARIOS) if family=="main" else ("main",)
        tables = {s: [] for s in scenarios}
        diagnostics = []
        for offset in range(0,n,C["batch"]):
            data = M.simulate(rng, min(C["batch"], n-offset), regime, grid, tau, noise, sd)
            prepared = M.summarize_inputs(data, grid)
            diagnostics.append(prepared[-1])
            for scenario in scenarios:
                external = M.external_observations(data, scenario, ext_rng)
                results, conflict = M.evaluate(data, grid, prepared, external, scenario != "main")
                tables[scenario].append((results, conflict, external))
        end_diag = {k: np.concatenate([d[k] for d in diagnostics]) for k in diagnostics[0]}
        for scenario in scenarios:
            groups = tables[scenario]
            methods = {k: np.concatenate([methods[k] for methods,_,_ in groups])
                       for k in groups[0][0]}
            conflict = np.concatenate([conflict for _,conflict,_ in groups])
            meta = dict(family=family if scenario=="main" else "source",
                        case=case if scenario=="main" else case+"__"+scenario,
                        regime=regime, scenario="independent" if scenario=="main" else scenario)
            key = f"{meta['family']}/{meta['case']}"
            rows = summary_rows(meta, methods)
            all_rows.extend(rows)
            if scenario=="main":
                all_diag.append(diagnostic_row(meta, end_diag))
                for right in ("fused_new","union","paired_equiv","adaptive_equiv","adaptive_guard"):
                    all_switches.extend(switches(meta, methods, "fused_old", right))
            else:
                all_switches.extend(switches(meta, methods, "anchor_only", "source_policy"))
            evidence = {}
            if scenario != "main":
                for i, name in enumerate(("values", "reported_sigma", "primary_lineage", "anchor_attested")):
                    array = np.concatenate([item[i] for _,_,item in groups])
                    evidence[name] = np.where(np.isfinite(array),array.astype(object),None).tolist()
            raw[key] = {"evidence": evidence, "meta": meta, "methods": {m: v.tolist() for m,v in methods.items()},
                        "phase": plain_diag(end_diag) if scenario=="main" else {},
                        "conflict": conflict.tolist() if scenario!="main" else []}
        print(f"{family}/{case}: {n} paired trials across {len(scenarios)} observation conditions", flush=True)
    pair = counterexample()
    verdict = criteria(all_rows, pair)
    source_rows = [
        dict(**g["meta"], n=len(g["conflict"]), conflict_count=sum(g["conflict"]),
             conflict_rate=sum(g["conflict"])/len(g["conflict"]))
        for g in raw.values() if g["conflict"]
    ]
    doc = dict(mode="formal" if formal else "development", seed=root_seed,
               primary=PRIMARY, python=sys.version.split()[0], numpy=np.__version__,
               freeze=freeze, checks=verdict, counterexample=pair, rows=all_rows,
               diagnostics=all_diag, conversions=all_switches, provenance=source_rows)
    write_json(dst/"summary.json", doc)
    for name,data in (("summary",all_rows),("phase_diagnostics",all_diag),
                      ("gate_conversions",all_switches),("provenance",source_rows)):
        write_csv(dst/(name+".csv"), data)
    write_raw(dst/"trials.json.gz", {"columns": METRICS,"groups":raw})
    print(json.dumps(verdict))


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--dev", type=Path)
    action.add_argument("--formal", type=Path)
    args = parser.parse_args()
    if args.freeze:
        write_json(ROOT/"PRE_RUN_HASHES.json", {
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sha256": hashes()
        })
    else:
        dst = args.formal or args.dev
        dst.mkdir(parents=True, exist_ok=True)
        if any(dst.iterdir()):
            raise SystemExit("Use an empty results directory")
        run(dst, bool(args.formal))


if __name__=="__main__":
    main()
