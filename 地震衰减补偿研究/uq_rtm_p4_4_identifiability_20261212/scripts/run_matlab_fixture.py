"""Run only the fixed P4.4 check in a named MATLAB session."""
import argparse
import json
from pathlib import Path

import matlab.engine
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compare(input_file, output_file):
    python = json.loads(input_file.read_text(encoding="utf-8"))
    native = json.loads(output_file.read_text(encoding="utf-8"))
    comparisons = []
    for group, ref, result in (
        ("metrics", python["expected"], native["metrics"]),
        ("diagnostics", {"fit": python["diagnostics"]}, {"fit": native["diagnostics"]}),
    ):
        if ref.keys() != result.keys():
            raise ValueError(f"Mismatched {group} keys")
        for method, expected in ref.items():
            if expected.keys() != result[method].keys():
                raise ValueError(f"Mismatched {group} fields for {method}")
            for name, values in expected.items():
                a = np.asarray(values)
                b = np.asarray(result[method][name])
                if a.shape != b.shape or not np.isfinite(b).all():
                    raise ValueError(f"Invalid MATLAB response for {method}.{name}")
                delta = b.astype(float) - a.astype(float)
                tolerance = 0 if a.dtype.kind == "b" else python["config"]["fixture_tol"]
                comparisons.append({
                    "group": group, "method": method, "metric": name,
                    "delta_matlab_minus_python": delta.tolist(),
                    "max_abs": float(np.max(np.abs(delta))), "tolerance": tolerance,
                    "passed": bool(np.max(np.abs(delta)) <= tolerance),
                })
    return {"version": native["version"], "checks": comparisons,
            "passed": all(row["passed"] for row in comparisons)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--session", default="P4Research")
    args = parser.parse_args()
    folder = args.directory.resolve(strict=True)
    inp, out = folder / "fixture.json", folder / "matlab_fixture.json"
    report = folder / "matlab_comparison.json"
    if out.exists() or report.exists():
        raise SystemExit("Use a fresh fixture output directory")
    if args.session not in matlab.engine.find_matlab():
        raise SystemExit("Named MATLAB session unavailable")
    eng = matlab.engine.connect_matlab(args.session, background=True).result(timeout=30)
    assert eng.sqrt(4.0) == 2 and eng.version()
    prior_path = eng.path()
    try:
        eng.addpath(str(ROOT / "scripts"), "-begin", nargout=0)
        eng.p44_fixture(str(inp), str(out), nargout=0, background=True).result()
    finally:
        eng.path(prior_path, nargout=0)
    result = compare(inp, out)
    with report.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(result["version"], len(result["checks"]), "cross-language checks, maximum absolute difference",
          max(row["max_abs"] for row in result["checks"]))
    if not result["passed"]:
        raise SystemExit("MATLAB differs from Python")


if __name__ == "__main__":
    main()
