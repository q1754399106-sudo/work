"""Build and compare fixed P4.5 Python/MATLAB inputs, or run a shared session."""
import argparse
import json
from pathlib import Path

import numpy as np

import experiment as E
import model as M

FIELDS = ("paired_equiv", "adaptive_equiv", "adaptive_guard", "reject", "unwrap",
          "high_leverage", "choose_delay", "tau", "gap", "gap_full", "se", "se_full",
          "se_phase", "se_amplitude", "covariance", "upper", "lower", "cv", "rms",
          "cv_improvement", "free_cv_improvement")


def scalar(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return float(value) if np.isfinite(value) else None


def pack(array):
    array = np.asarray(array)
    return [scalar(v) for v in array.ravel()]


def fixture(dst):
    rng = np.random.default_rng(M.CFG["fixture_seed"])
    results = []
    specs = (
        ("wide", "independent_anchor", 0, 10, 34, ""),
        ("delay", "shared_negative", .002, 10, 34, ""),
        ("delay", "independent_anchor", -.004, 8, 46, ""),
        ("alias", "shared_positive", 0, 10, 34, ""),
        ("zero", "shared_no_anchor", 0, 10, 34, ""),
        ("zero", "bad_anchor", 0, 10, 34, ""),
        ("wide", "missing_precision", 0, 14, 34, "invalid_centroid"),
        ("wide", "one_positive", 0, 10, 34, "zero_cross"),
    )
    for i, (regime, scenario, delay, lo, hi, broken) in enumerate(specs):
        grid = M.Grid(lo, hi)
        data = M.simulate(rng, 1, regime, grid, delay)
        x, *_ = M.summarize_inputs(data, grid)
        if broken == "invalid_centroid":
            x[0, 0] = np.nan
        if broken == "zero_cross":
            data["cross"][:] = 0
        diag = M.kernel(x, data["cross"], grid)
        values, form_se, groups, anchor = M.external_observations(data, scenario, rng)
        m, uncertainty = x.mean(axis=1), M.se(x)
        estimates, errors = M.observations(m, uncertainty, values, form_se)
        eta, eta_se, support, rejected, conflict = M.lineage_policy(estimates, errors, groups, anchor)
        numeric = ~np.isfinite(m) | diag["reject"]
        result = M.score((eta, eta_se, support, rejected),diag[M.CFG["phase_primary"]],data,grid,numeric)[0]
        observations = dict(
            f=pack(grid.f), x=pack(x), cross_re=pack(data["cross"].real),
            cross_im=pack(data["cross"].imag), observed_re=pack(data["obs"].real),
            observed_im=pack(data["obs"].imag), truth_re=pack(data["truth"].real),
            truth_im=pack(data["truth"].imag), smooth=pack(data["smooth"]),
            floor=scalar(data["floor"][0]), values=pack(values), sigma=pack(form_se),
            groups=pack(groups), anchor=bool(anchor[0]),
        )
        expected = {k: scalar(diag[k][0]) for k in FIELDS}
        expected.update(eta=scalar(eta[0]), eta_se=scalar(eta_se[0]), support=bool(support[0]),
                        source_reject=bool(rejected[0]), conflict=bool(conflict[0]),
                        loss=float(result[0]), on=bool(result[1]), rejected=bool(result[2]),
                        gain_db=float(result[3]))
        results.append(dict(id=f"{i+1}_{regime}_{scenario}_{broken or 'regular'}",
                            observations=observations, expected=expected))
    p = M.PC
    # Exact and neighboring floating-point thresholds for a bounded disagreement gate.
    edges = [[p["guard_tol"],0,True], [p["guard_tol"]+1e-9,0,True],
             [0,p["guard_max_se"],True], [0,p["guard_max_se"]+1e-9,True],
             [0,0,False]]
    cases = [dict(gap=g, se=s, info=ok,
                  expected=bool(ok and s <= p["guard_max_se"]
                                and max(0, abs(g)-p["t_90"]*s) <= p["guard_tol"]))
             for g,s,ok in edges]
    E.write_json(dst/"fixture.json", dict(phase=M.PC, source=M.SC, q=M.OLD["q_range"],
        critical=M.OLD["critical_one_sided"], max_gain=M.OLD["max_gain"],
        samples=results, boundaries=cases))


def compare(dst):
    inp = json.loads((dst/"fixture.json").read_text(encoding="utf-8"))
    got = json.loads((dst/"matlab_fixture.json").read_text(encoding="utf-8"))
    checks = []
    if len(inp["samples"]) != len(got["samples"]):
        raise ValueError("Missing fixture samples")
    for case, actual in zip(inp["samples"], got["samples"]):
        if case["id"] != actual["id"] or case["expected"].keys() != actual["computed"].keys():
            raise ValueError("Different input identities or output columns")
        for k,a in case["expected"].items():
            b = actual["computed"][k]
            delta = (b-a) if a is not None and b is not None else None
            passed = ((type(a) is type(b) and a==b) if a is None or isinstance(a,bool) else
                      (delta is not None and abs(delta)<=1e-10))
            checks.append(dict(id=case["id"], field=k, python=a, matlab=b, delta=delta, passed=passed))
    if len(inp["boundaries"]) != len(got["boundaries"]):
        raise ValueError("Missing thresholds")
    for i,(case,b) in enumerate(zip(inp["boundaries"], got["boundaries"])):
        a=case["expected"]
        checks.append(dict(id=f"boundary_{i+1}", field="adaptive_guard", python=a, matlab=b,
                           delta=int(b)-int(a), passed=type(a) is type(b) and a==b))
    result = dict(version=got["version"], checks=checks, passed=all(c["passed"] for c in checks))
    E.write_json(dst/"matlab_comparison.json",result)
    maximum=max(abs(c["delta"] or 0) for c in checks)
    print(result["version"], len(checks), "comparisons, max abs difference", maximum,
          "failures", sum(not c["passed"] for c in checks))
    if not result["passed"]:
        raise SystemExit("MATLAB comparison failed")


def run_native(dst, session):
    import matlab.engine
    if session not in matlab.engine.find_matlab():
        raise SystemExit("Named MATLAB session unavailable")
    eng = matlab.engine.connect_matlab(session, background=True).result(timeout=30)
    assert eng.sqrt(4.0) == 2
    old = eng.path()
    try:
        eng.addpath(str(M.ROOT/"scripts"),"-begin",nargout=0)
        eng.p45_fixture(str(dst/"fixture.json"),str(dst/"matlab_fixture.json"),
                        nargout=0,background=True).result()
    finally:
        eng.path(old,nargout=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("destination",type=Path)
    parser.add_argument("--session",default="P4Research")
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    dst=args.destination.resolve()
    dst.mkdir(exist_ok=True,parents=True)
    fixture(dst)
    if not args.prepare_only:
        run_native(dst,args.session)
        compare(dst)


if __name__=="__main__":
    main()
