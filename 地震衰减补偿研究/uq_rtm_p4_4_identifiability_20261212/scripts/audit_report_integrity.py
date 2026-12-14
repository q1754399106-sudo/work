"""Recompute all published columns from raw paired trial results."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STANDARDS = ("R0", "always", "positive", *(f"P43_{j}" for j in range(1, 7)),
             "no_calibration", "oracle")
SENSORS = ("instrument", "reference", "vsp", "fused")
STEPS = ("old_check", "gate_only", "matched_gain")
STATES = ("accurate", "biased", "shared")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def interval(values, critical):
    center = float(np.mean(values))
    se = float(np.sqrt(np.sum((values - center)**2) / (len(values) * (len(values) - 1))))
    return (center, se, center - critical * se, center + critical * se)


def verify_row(row, sample, r0, p43_6, config):
    n = config["trials"]
    require(set(sample) == {"l2", "on", "reject", "gain_db"}, "raw fields")
    require(all(len(v) == n for v in sample.values()), "per-trial coverage")
    loss = np.asarray(sample["l2"])
    on = np.asarray(sample["on"])
    reject = np.asarray(sample["reject"])
    gain = np.asarray(sample["gain_db"])
    require(on.dtype.kind == reject.dtype.kind == "b", "boolean gate fields")
    require(np.all(np.isfinite(loss) & (loss >= 0)) and np.isfinite(gain).all(), "finite metrics")
    delta = loss - r0
    require(np.all(delta[~on] == 0), "closed or rejected sample diverges from R0")
    require(np.max(np.abs(gain[~on]), initial=0) < 1e-12 and not np.any(reject & on),
            "closed gain or rejection")
    worse = np.count_nonzero(delta > config["worse_tol"])
    count = math.ceil(config["tail_fraction"] * n)
    columns = {
        "n": n, "mean_l2": np.mean(loss),
        **dict(zip(("delta_r0", "delta_r0_se", "r0_ci_low", "r0_ci_high"),
                   interval(delta, config["ci_normal"]))),
        **dict(zip(("delta_m6", "delta_m6_se", "m6_ci_low", "m6_ci_high"),
                   interval(loss - p43_6, config["ci_normal"]))),
        "on_count": np.sum(on), "on_rate": np.mean(on),
        "worse_count": worse, "worse_rate": worse / n,
        "tail10_delta_r0": np.mean(np.partition(delta, -count)[-count:]),
        "gain_hf_db": np.mean(gain), "reject_count": np.sum(reject), "reject_rate": np.mean(reject),
    }
    require(set(row) == set(columns) | {"regime", "method"}, "all summary columns")
    for field, expected in columns.items():
        require(math.isclose(row[field], expected, abs_tol=2e-13),
                f"{row['regime']}/{row['method']}/{field}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-pending-matlab", action="store_true")
    dst = parser.parse_args()
    root = dst.directory
    conf = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    freeze = json.loads((ROOT / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    require(summary["seed"] == conf["formal_seed"] and summary["mode"] == "formal", "formal run")
    require(summary["source_hashes"] == freeze, "formal input hashes")
    for path, digest in freeze.items():
        require(sha256((ROOT / path).read_bytes()).hexdigest() == digest, path)
    with gzip.open(root / "trials.json.gz", "rt", encoding="utf-8") as handle:
        raw = json.load(handle)
    with (root / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows_csv = list(csv.DictReader(handle))
    methods = set(STANDARDS) | {f"{state}_{sensor}" for state in STATES for sensor in SENSORS}
    methods |= {f"{state}_fused_{step}" for state in STATES for step in STEPS}
    rows = summary["rows"]
    expected = {(r, m) for r in conf["regimes"] for m in methods}
    require(len(rows) == len(rows_csv) == len(expected), "summary coverage")
    require({(r["regime"], r["method"]) for r in rows} == expected, "unique summary rows")
    require(set(raw) == set(conf["regimes"]), "regime coverage")
    for regime, scores in raw.items():
        require(set(scores) == methods, regime)
        for state in STATES:
            gate = scores[state + "_fused"]
            for step in ("gate_only", "matched_gain"):
                ablation = scores[state + "_fused_" + step]
                require(gate["on"] == ablation["on"] and gate["reject"] == ablation["reject"],
                        f"{regime}/{state} matched gate")
            require(np.allclose(scores[state + "_fused_matched_gain"]["gain_db"],
                                scores[state + "_fused_gate_only"]["gain_db"], atol=1e-12, rtol=0),
                    f"{regime}/{state} matched gain")
        require(not any(scores["no_calibration"]["on"]) and all(scores["no_calibration"]["reject"]),
                f"{regime} missing calibration fallback")
    for row, csv_row in zip(rows, rows_csv):
        require({k: str(v) for k, v in row.items()} == csv_row, "JSON/CSV exact export")
        regime = raw[row["regime"]]
        verify_row(row, regime[row["method"]], np.asarray(regime["R0"]["l2"]),
                   np.asarray(regime["P43_6"]["l2"]), conf)
    p = summary["counterexample"]
    require(all(math.isfinite(v) for v in p.values()) and p["minimax_relative_lower_bound"] > 0,
            "finite counterexample")
    totals = len(rows) * conf["trials"]
    print(f"{len(rows)} summary rows, {totals} method-trials, all columns and matched gains verified")
    print("Frozen file hashes, primary summary and complete CSV agree")
    result = root / "matlab_comparison.json"
    if not result.is_file() and dst.allow_pending_matlab:
        print("MATLAB fixture verification pending")
        return
    matlab = json.loads(result.read_text(encoding="utf-8"))
    require(len(matlab["checks"]) == 30, "complete MATLAB coverage")
    fixture = json.loads((root / "fixture.json").read_text(encoding="utf-8"))
    native = json.loads((root / "matlab_fixture.json").read_text(encoding="utf-8"))
    maximum = 0
    for check in matlab["checks"]:
        k, m = check["metric"], check["method"]
        if check["group"] == "metrics":
            a, b = fixture["expected"][m][k], native["metrics"][m][k]
        else:
            a, b = fixture["diagnostics"][k], native["diagnostics"][k]
        dtype = np.asarray(a).dtype
        diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        tolerance = 0 if dtype.kind == "b" else conf["fixture_tol"]
        require(np.array_equal(np.asarray(check["delta_matlab_minus_python"]), diff), "MATLAB residuals")
        max_delta = np.max(np.abs(diff))
        maximum = max(maximum, max_delta)
        require(check["passed"] and check["tolerance"] == tolerance and max_delta <= tolerance,
                "MATLAB tolerance")
    require(matlab["passed"] and matlab["version"] == native["version"], "MATLAB fixture verdict")
    print(f"MATLAB {matlab['version']}, 30 metrics/diagnostics, maximum absolute difference {maximum:.3g}")


if __name__ == "__main__":
    main()
