"""Repeat the archived fixed inputs and new budget fixtures in the existing MATLAB."""
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

import budget as B
import fixture as P47
import source_check as Q

M, E, C = B.M, B.E, B.C


def fixture(folder):
    rng = np.random.default_rng(C["seeds"]["fixture"])
    distribution = np.array([[.02, .0002, .002], [.06, .0006, .006], [.10, .001, .01],
                             [.16, .0016, .016], [.20, .002, .020], [.24, .0024, .024]])
    cases = []
    for name in ("ordinary", "missing", "singleton", "out_of_range", "unreachable",
                 "all_closed", "zero_energy", "upper_endpoint"):
        n = 1 if name == "singleton" else 8
        train = rng.uniform(.25, 2, (n, 3))
        lg = rng.uniform(.05, .3, (n, 3))
        a46 = np.linspace(.35, 1, n)
        if name == "all_closed":
            a46[:] = 0
        if name == "zero_energy":
            train[:] = 0
        if name == "upper_endpoint":
            a46[:] = 1
        mask = a46 > 0
        raw = np.linspace([.05, .001, .003], [.25, .004, .018], n)
        if name == "missing":
            raw[0, 2] = np.nan
        features = np.array([.27, .004, .034, 28, 26, .17, .5])
        if name == "out_of_range":
            raw *= 30
            features[0] = 5.
        batch = SimpleNamespace(prepared=SimpleNamespace(features=dict(zip(B.SIGNALS, raw.T))),
            a46=a46, eligible=mask, hf_log=lg, hf_weights=train, features=features)
        doses, state = B.assignments(batch, {"distribution": distribution}, rng)
        offset = C["lambda"] * M.centered(a46, mask)
        fixed_target = B.gain(batch, mask.astype(float)) + 1 if name == "unreachable" else state["b46"]
        fixed_alpha, fixed = M.matched(train, lg, mask, offset, fixed_target, state["prediction"])
        anchor = np.full(n, .004)
        verification = np.full(n, .004)
        root1, root2 = np.ones(n, dtype=int), np.full(n, 2, dtype=int)
        root2[0] = 1
        verification[-1] += .01 if n > 1 else 0
        required, se = np.ones(n, dtype=bool), np.full(n, .0007)
        report = (np.tile(anchor[:, None], (1, 4)), np.tile(se[:, None], (1, 4)),
                  None, np.ones(n, dtype=bool))
        old, chain, conflict = Q.guards(report, verification, required, se, root1, root2)
        position = B.CANDIDATES
        expected = dict(pred=state["prediction"], b46=state["b46"], b47=state["b47"],
            weights=[state["w"][k] for k in position], fallback=state["dynamic_fallback"] is not None,
            targets=[state["receipts"][k + "_allocated"]["target"] for k in position],
            alpha=np.concatenate([doses[k + "_allocated"] for k in position]).tolist(),
            fixed_alpha=fixed_alpha.tolist(), fixed_reachable=fixed["reachable"],
            fixed_plateau=fixed["plateau"], fixed_actual=fixed["actual"], fixed_zero=fixed["zero_clip"],
            fixed_one=fixed["one_clip"], old_refused=old.tolist(), chain_refused=chain.tolist(),
            source_conflict=conflict.tolist())
        x = dict(n=n, train=E.serial(train.ravel()), lg=E.serial(lg.ravel()), dose=a46.tolist(),
            raw=E.serial(raw.ravel()), features=features.tolist(), target=fixed_target,
            anchor=anchor.tolist(), verification=verification.tolist(), se=se.tolist(),
            root1=root1.tolist(), root2=root2.tolist(), required=required.tolist())
        cases.append(dict(name=name, inputs=x, expected=expected))
    E.js(folder / "fixture.json", dict(cases=cases, distribution=distribution.ravel().tolist(),
                                      fit=B.ARCHIVED_FIT, steps=M.C["solve_steps"], shrink=C["lambda"]))


def compare(folder):
    expected = json.loads((folder / "fixture.json").read_text(encoding="utf-8"))
    output = json.loads((folder / "matlab_fixture.json").read_text(encoding="utf-8"))
    checks = []

    def compare_value(case, key, a, b):
        if isinstance(a, list):
            actual = b if isinstance(b, list) else [b]
            if len(a) != len(actual):
                raise ValueError(f"{case} {key} shape differs")
            for j, pair in enumerate(zip(a, actual)):
                compare_value(case, f"{key}[{j}]", *pair)
            return
        error = None if isinstance(a, bool) else abs(a - b)
        checks.append(dict(case=case, key=key, python=a, matlab=b, error=error,
                           passed=type(b) is bool and a == b if error is None else error <= 1e-10))

    for x, y in zip(expected["cases"], output["cases"], strict=True):
        if x["name"] != y["name"] or x["expected"].keys() != y["values"].keys():
            raise ValueError("Fixture schema differs")
        for key, a in x["expected"].items():
            compare_value(x["name"], key, a, y["values"][key])
    result = dict(version=output["version"], n=len(checks), checks=checks,
                  max_abs=max(check["error"] or 0 for check in checks),
                  passes=all(check["passed"] for check in checks))
    E.js(folder / "matlab_comparison.json", result)
    return result


def native(folder, session):
    import matlab.engine

    names = matlab.engine.find_matlab()
    if session not in names:
        print(f"C9 unverified. Shared MATLAB sessions: {names}", flush=True)
        return
    engine = matlab.engine.connect_matlab(session, background=True).result(timeout=30)
    prior = engine.path()
    try:
        for path in (B.P47 / "scripts", B.ROOT / "scripts"):
            engine.addpath(str(path), "-begin", nargout=0)
        for kind, function in (("p47", "p47_fixture"), ("p48", "p48_fixture")):
            files = folder / kind
            engine.feval(function, str(files / "fixture.json"), str(files / "matlab_fixture.json"),
                         nargout=0, background=True).result(timeout=90)
    finally:
        engine.path(prior, nargout=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    for tag in ("p47", "p48"):
        (output / tag).mkdir(parents=True)
    shutil.copyfile(B.P47 / "results" / "fixture.json", output / "p47" / "fixture.json")
    fixture(output / "p48")
    native(output, "P4Research")
    if not (output / "p48" / "matlab_fixture.json").exists():
        raise SystemExit(2)
    for tag, result in (("p47", P47.comparison(output / "p47")), ("p48", compare(output / "p48"))):
        print(tag, result["version"], result["n"], "max abs", result["max_abs"],
              "pass", result["passes"], flush=True)
        if not result["passes"]:
            raise SystemExit(1)
