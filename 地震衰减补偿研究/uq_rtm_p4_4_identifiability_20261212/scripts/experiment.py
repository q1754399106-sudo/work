"""Paired P4.4 mechanism experiment. Requires NumPy."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
F = np.arange(CFG["f_min"], CFG["f_max"] + CFG["df"] / 2, CFG["df"])
K = 2 * F * np.log(F / CFG["reference_frequency"])
GAMMA = np.pi * F + 1j * K
W = 2 * np.pi * F
TIMES = np.array(CFG["times"])
BASES = np.column_stack((np.ones(len(F)), K * (TIMES[0] - TIMES[1]), W))
PHASE_FIT = np.linalg.pinv(BASES)
ETA_MIN, ETA_MAX = 1 / np.array(CFG["q_range"][::-1])
SIG = np.array(CFG["external_sigma"])
SENSORS = ("instrument", "reference", "vsp", "fused")
SCENARIOS = {
    "accurate": np.zeros(3),
    "biased": np.array(CFG["biased_shift"]),
    "shared": np.array(CFG["shared_shift"]),
}
METRICS = ("l2", "on", "reject", "gain_db")


def complex_normal(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def simulate(rng, n, regime):
    q, sd, color, mult, noise, short, mid = CFG["regimes"][regime]
    b, j = CFG["blocks"], CFG["traces"]
    group = rng.standard_normal((n, b + 1))
    eta = np.exp(sd * group - sd**2 / 2) / q if q else np.zeros_like(group)
    beta = color * rng.standard_normal((n, 1))
    angle = 2 * np.pi * rng.random((n, 1))
    common = (F / 22)**beta * (
        1 + mult * np.cos(W * 0.471 + angle) * np.exp(-0.04 * (F - 10))
    )
    bias = CFG["alias_bias"] if regime == "alias" else 0
    delay = CFG["delay_s"] if regime == "delay" else 0
    effective = eta[:, :b, None] * TIMES - bias * (1 - TIMES)
    spectrum = common[:, None, None, :] * complex_normal(rng, (n, b, j, len(F)))
    delay_phase = np.array([0, delay, 0])[:, None] * W
    transfer = np.exp(-effective[..., None] * GAMMA + 1j * delay_phase)
    transfer *= (F / 22) ** np.array([0, short, mid])[:, None]
    y = spectrum[:, :, None, :, :] * transfer[:, :, :, None, :]
    y += np.sqrt(noise) * complex_normal(rng, y.shape)
    floor = noise * rng.gamma(j * len(F), size=(n, b)) / (j * len(F))
    powers = np.mean(np.abs(y)**2, axis=3)
    long_power = powers[:, :, 0].mean(axis=1)
    cross = np.sum(y[:, :, 0] * y[:, :, 1].conj(), axis=2)
    truth = common * complex_normal(rng, (n, len(F)))
    observed = truth * np.exp(-eta[:, -1, None] * GAMMA)
    observed += np.sqrt(noise) * complex_normal(rng, truth.shape)
    external = np.column_stack((np.full(n, bias), eta[:, :b].mean(axis=1),
                                eta[:, :b].mean(axis=1)))
    external += SIG * rng.standard_normal(external.shape)
    return {
        "powers": powers - floor[..., None, None], "floor": floor.mean(axis=1),
        "long": long_power, "cross": cross, "truth": truth, "observed": observed,
        "external": external, "holdout_eta": eta[:, -1],
    }


def fit_centroid(long, short, dt):
    centered = F - 22
    x = np.zeros(long.shape[:-1])
    answer = np.full_like(x, np.nan)
    active = np.ones_like(x, dtype=bool)
    for _ in range(8):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            h = np.exp(np.pi * dt * centered * x[..., None])
            a, b = long * h, short / h
            a0, b0 = a.sum(axis=-1), b.sum(axis=-1)
            ac, bc = (a * centered).sum(axis=-1) / a0, (b * centered).sum(axis=-1) / b0
            v = ((a * centered**2).sum(axis=-1) / a0 - ac**2
                 + (b * centered**2).sum(axis=-1) / b0 - bc**2)
            residual = ac - bc
            active &= (a0 > 0) & (b0 > 0) & (v > 0)
            converged = active & (np.abs(residual) < 1e-7)
            answer[converged] = x[converged]
            active &= ~converged
            x = np.where(active, x - residual / (np.pi * dt * v), 0)
            active &= np.abs(x) <= 0.08
    return answer


def sample_se(x):
    return np.std(x, axis=1, ddof=1) / np.sqrt(x.shape[1])


def ordinary_checks(x, mid, cross):
    m = x.mean(axis=1)
    se = sample_se(x)
    lo = m - CFG["t7"] * se
    ok = (m > ETA_MIN) & (m < ETA_MAX) & (lo > 0)
    strong = ok & (lo > ETA_MIN)
    diff = x - mid
    consistent = np.abs(diff.mean(axis=1)) <= CFG["t7"] * sample_se(diff)
    dt = TIMES[0] - TIMES[1]
    rotated = cross * np.exp(1j * K * dt * x[..., None])
    cxx = np.sum(K**2 * rotated.real, axis=-1)
    cxy = -2 * np.sum(K * rotated.imag, axis=-1)
    dp = np.divide(cxy, cxx, out=np.full_like(cxx, np.nan), where=cxx > 0)
    phase = np.abs(dp.mean(axis=1)) <= CFG["t7"] * sample_se(dp)
    return m, se, ok, strong, consistent, phase


def adjusted_phase(cross, m, se):
    summed = np.sum(cross, axis=1)
    phase = -np.unwrap(np.angle(summed), axis=1)
    fit = phase @ PHASE_FIT.T
    residual = phase - fit @ BASES.T
    rms = np.sqrt(np.mean(residual**2, axis=1))
    valid = np.isfinite(fit).all(axis=1) & (rms <= 0.5)
    agrees = np.abs(fit[:, 1] - m) <= CFG["phase_eta_tolerance"] + 2 * se
    return fit, rms, valid & agrees


def calibration(apparent, apparent_se, external, sensor):
    estimates = np.column_stack((apparent - external[:, 0], external[:, 1:]))
    se = np.column_stack((np.hypot(apparent_se, SIG[0]),
                          np.broadcast_to(SIG[1:], (len(apparent), 2))))
    if sensor != "fused":
        i = SENSORS.index(sensor)
        return estimates[:, i], se[:, i], np.isfinite(estimates[:, i])
    weight = 1 / se**2
    total = weight.sum(axis=1)
    calibrated = (weight * estimates).sum(axis=1) / total
    max_z = np.maximum.reduce([
        np.abs(estimates[:, i] - estimates[:, j]) / np.hypot(se[:, i], se[:, j])
        for i, j in ((0, 1), (0, 2), (1, 2))
    ])
    return calibrated, np.sqrt(1 / total), max_z <= CFG["z_agreement"]


def score(amplitude_eta, phase_eta, gate, reject, inputs, legacy=False):
    obs, truth = inputs["observed"], inputs["truth"]
    # Compute nonidentity transfer only for open samples.
    amp_eta = np.where(gate, amplitude_eta, 0)
    ph_eta = np.where(gate, phase_eta, 0)
    uncapped = np.exp(np.pi * F * amp_eta[:, None])
    floor = inputs["floor"][:, None]
    if legacy:
        d = uncapped**2 / CFG["legacy_gain_constant"] + floor
        magnitude = (uncapped + d) / (1 + d)
    else:
        magnitude = np.clip(uncapped * (1 - floor / np.maximum(inputs["smooth"], 1e-12)),
                            1, CFG["max_gain"])
    magnitude = np.where(gate[:, None], magnitude, 1)
    prediction = magnitude * np.exp(1j * K * ph_eta[:, None]) * obs
    loss = np.linalg.norm(prediction - truth, axis=1) / np.linalg.norm(truth, axis=1)
    hf = F >= 30
    gain_db = 20 * np.log10(
        np.linalg.norm(prediction[:, hf], axis=1) / np.linalg.norm(obs[:, hf], axis=1)
    )
    return dict(zip(METRICS, (loss, gate, reject, gain_db)))


def estimate(inputs):
    dt_short, dt_mid = TIMES[0] - TIMES[1:]
    inputs["smooth"] = np.column_stack([
        inputs["long"][:, max(0, i - 3):i + 4].mean(axis=1) for i in range(len(F))
    ])
    pow_long, pow_short, pow_mid = inputs["powers"].transpose(2, 0, 1, 3)
    x = fit_centroid(pow_long, pow_short, dt_short)
    mid = fit_centroid(pow_long, pow_mid, dt_mid)
    m, se, ok, strong, consistent, old_phase = ordinary_checks(x, mid, inputs["cross"])
    phase_fit, phase_rms, delay_phase = adjusted_phase(inputs["cross"], m, se)
    invalid = ~np.isfinite(m)
    never = np.zeros_like(ok)
    positive = (m > 0) & ~invalid
    clipped = np.clip(m, ETA_MIN, ETA_MAX)
    bounded = np.clip(m, 0, ETA_MAX)
    out = {
        "R0": score(m, m, never, never, inputs),
        "always": score(clipped, clipped, ~invalid, invalid, inputs),
        "positive": score(bounded, bounded, positive, invalid, inputs),
        "P43_1": score(m, m, ok, invalid, inputs, legacy=True),
        "P43_2": score(m, m, ok, invalid, inputs),
        "P43_3": score(m, m, strong, invalid, inputs),
        "P43_4": score(m, m, strong & consistent, invalid, inputs),
        "P43_5": score(m, m, strong & old_phase, invalid, inputs),
        "P43_6": score(m, m, strong & consistent & old_phase, invalid, inputs),
        "no_calibration": score(m, m, never, np.ones_like(never), inputs),
    }
    # Only this oracle call receives the holdout parameter.
    eta = inputs["holdout_eta"]
    out["oracle"] = score(eta, eta, eta > 0, never, inputs)
    for condition, shift in SCENARIOS.items():
        external = inputs["external"] + shift
        for sensor in SENSORS:
            eta_cal, sigma, agree = calibration(m, se, external, sensor)
            reject = invalid | ~np.isfinite(eta_cal) | ~np.isfinite(sigma)
            floor_gate = (eta_cal - CFG["critical_one_sided"] * sigma > ETA_MIN)
            ready = ~reject & agree & floor_gate & (eta_cal < ETA_MAX)
            on = ready & delay_phase
            prefix = condition + "_" + sensor
            out[prefix] = score(eta_cal, eta_cal, on, reject, inputs)
            if sensor == "fused":
                out[prefix + "_old_check"] = score(eta_cal, eta_cal, ready & old_phase, reject, inputs)
                out[prefix + "_gate_only"] = score(bounded, bounded, on, reject, inputs)
                out[prefix + "_matched_gain"] = score(bounded, eta_cal, on, reject, inputs)
    diagnostic = {"x": x, "mid": mid, "m": m, "se": se, "phase_fit": phase_fit,
                  "phase_rms": phase_rms, "old_phase": old_phase, "delay_phase": delay_phase}
    return out, diagnostic


def counterexample():
    # Model A carries instrumental bias in training. Model B uses larger true
    # attenuation with a different incident spectrum. Long-path holdout stays identical.
    eta = 1 / 120
    bias = CFG["alias_bias"]
    source = (1 + 0.2 * np.cos(F)) * np.exp(0.035j * F)
    train_a = source * np.exp(-GAMMA * (TIMES[:, None] * eta - bias * (1 - TIMES[:, None])))
    target_a = np.exp(0.017j * F)
    holdout_a = target_a * np.exp(-GAMMA * eta)
    target_b = target_a * np.exp(GAMMA * bias)
    train_b = source * np.exp(GAMMA * bias) * np.exp(-GAMMA * (TIMES[:, None] * (eta + bias)))
    holdout_b = target_b * np.exp(-GAMMA * (eta + bias))
    # Test an ambiguous weak/zero pair for reversal in correction benefit.
    # A half-strength shared amplitude/phase inverse lies between the two ideal actions.
    weak = 0.0
    train_zero = source * np.exp(GAMMA * bias * (1 - TIMES[:, None]))
    train_b_weak = source * np.exp(GAMMA * bias) * np.exp(-GAMMA * TIMES[:, None] * bias)
    holdout_zero = target_a * np.exp(-GAMMA * weak)
    target_b_weak = target_a * np.exp(GAMMA * bias)
    holdout_b_weak = target_b_weak * np.exp(-GAMMA * bias)
    ambiguous_output = holdout_zero * np.exp(GAMMA * bias / 2)
    def relative(output, target):
        return np.linalg.norm(output - target) / np.linalg.norm(target)
    return {
        "train_max_abs": float(np.max(np.abs(train_a - train_b))),
        "holdout_max_abs": float(np.max(np.abs(holdout_a - holdout_b))),
        "reversal_train_max_abs": float(np.max(np.abs(train_zero - train_b_weak))),
        "reversal_holdout_max_abs": float(np.max(np.abs(holdout_zero - holdout_b_weak))),
        "target_rel_gap_A": float(relative(target_b, target_a)),
        "minimax_relative_lower_bound": float(
            np.linalg.norm(target_b - target_a) / (np.linalg.norm(target_a) + np.linalg.norm(target_b))
        ),
        "zero_world_delta": float(relative(ambiguous_output, target_a) - relative(holdout_zero, target_a)),
        "positive_world_delta": float(
            relative(ambiguous_output, target_b_weak) - relative(holdout_zero, target_b_weak)
        ),
    }


def interval(delta):
    n = len(delta)
    center = np.mean(delta)
    se = np.std(delta, ddof=1) / np.sqrt(n)
    radius = CFG["ci_normal"] * se
    return [float(x) for x in (center, se, center - radius, center + radius)]


def summarize(regime, methods):
    base, m6 = methods["R0"]["l2"], methods["P43_6"]["l2"]
    n = len(base)
    count = int(np.ceil(CFG["tail_fraction"] * n))
    rows = []
    for name, metrics in methods.items():
        loss = metrics["l2"]
        delta = loss - base
        center, se, low, high = interval(delta)
        m6_center, m6_se, m6_low, m6_high = interval(loss - m6)
        worse = int(np.count_nonzero(delta > CFG["worse_tol"]))
        rows.append(dict(
            regime=regime, method=name, n=n, mean_l2=float(loss.mean()),
            delta_r0=center, delta_r0_se=se, r0_ci_low=low, r0_ci_high=high,
            delta_m6=m6_center, delta_m6_se=m6_se, m6_ci_low=m6_low, m6_ci_high=m6_high,
            on_count=int(metrics["on"].sum()), on_rate=float(metrics["on"].mean()),
            worse_count=worse, worse_rate=worse / n,
            tail10_delta_r0=float(np.sort(delta)[-count:].mean()),
            gain_hf_db=float(metrics["gain_db"].mean()),
            reject_count=int(metrics["reject"].sum()), reject_rate=float(metrics["reject"].mean()),
        ))
    return rows


def criteria(rows, pair):
    by_key = {(r["regime"], r["method"]): r for r in rows}
    def get(regime):
        return by_key[regime, "accurate_fused"], by_key[regime, "P43_6"]
    margin = CFG["noninferiority_margin"]
    alias, old_alias = get("alias")
    wide, _ = get("wide")
    delay, old_delay = get("delay")
    return {
        "C1_alias": alias["m6_ci_high"] <= CFG["alias_margin"]
        and alias["r0_ci_high"] <= margin
        and old_alias["worse_rate"] - alias["worse_rate"] >= CFG["alias_worse_reduction"],
        "C2_wide": wide["m6_ci_high"] <= margin and wide["r0_ci_high"] < 0,
        "C3_delay": delay["on_rate"] - old_delay["on_rate"] >= CFG["delay_open_increase"]
        and delay["r0_ci_high"] < 0,
        **{f"C{i}_{r}": get(r)[0]["r0_ci_high"] <= margin
           for i, r in enumerate(("weak", "zero", "mismatch", "confounded"), start=4)},
        "C8_pair": max(pair[k] for k in ("train_max_abs", "holdout_max_abs",
                                        "reversal_train_max_abs", "reversal_holdout_max_abs")) < 1e-12
        and pair["zero_world_delta"] > 0 > pair["positive_world_delta"],
    }


def export_fixture(destination):
    rng = np.random.default_rng(CFG["fixture_seed"])
    # A single trial per regime ensures the fixture carries distinct nuisance mechanisms.
    chunks = [simulate(rng, 1, r) for r in ("wide", "delay", "alias")[:CFG["fixture_trials"]]]
    inputs = {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    metrics, diagnostics = estimate(inputs)
    keys = ("R0", "P43_6", "accurate_fused", "accurate_fused_old_check",
            "accurate_fused_gate_only", "accurate_fused_matched_gain")
    payload = {"config": {k: v for k, v in CFG.items() if k != "regimes"}, "f": F.tolist()}
    def tensor(array):
        return {"shape": list(array.shape), "values": array.ravel().tolist()}
    for k, v in inputs.items():
        if np.iscomplexobj(v):
            payload[k + "_real"], payload[k + "_imag"] = tensor(v.real), tensor(v.imag)
        else:
            payload[k] = tensor(v)
    payload["expected"] = {m: {k: v.tolist() for k, v in metrics[m].items()} for m in keys}
    payload["diagnostics"] = {k: v.tolist() for k, v in diagnostics.items()
                              if k in ("m", "se", "phase_fit", "phase_rms", "old_phase", "delay_phase")}
    (destination / "fixture.json").write_text(
        json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


def frozen_hashes():
    return {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "PLAN_ZH.md", ROOT / "config.json", Path(__file__).resolve(),
                  ROOT / "scripts" / "p44_fixture.m", ROOT / "scripts" / "audit_report_integrity.py",
                  ROOT / "scripts" / "run_matlab_fixture.py")
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_raw(path, raw):
    with path.open("xb") as file:
        with gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8") as handle:
                json.dump(raw, handle, allow_nan=False, separators=(",", ":"))
                handle.write("\n")


def run(destination, formal):
    if any(destination.iterdir()):
        raise SystemExit("Use an empty result directory")
    hashes = frozen_hashes()
    if formal:
        frozen = json.loads((ROOT / "PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
        if hashes != frozen:
            raise SystemExit("Frozen file hashes disagree")
    n = CFG["trials"] if formal else CFG["smoke_trials"]
    seed = CFG["formal_seed"] if formal else CFG["smoke_seed"]
    seeds = np.random.SeedSequence(seed).spawn(len(CFG["regimes"]))
    rows, trials = [], {}
    for regime, sub_seed in zip(CFG["regimes"], seeds):
        rng = np.random.default_rng(sub_seed)
        batches = []
        for offset in range(0, n, CFG["batch"]):
            count = min(CFG["batch"], n - offset)
            batch, _ = estimate(simulate(rng, count, regime))
            batches.append(batch)
        methods = {m: {k: np.concatenate([batch[m][k] for batch in batches]) for k in METRICS}
                   for m in batches[0]}
        rows.extend(summarize(regime, methods))
        trials[regime] = {m: {k: values.tolist() for k, values in scores.items()}
                          for m, scores in methods.items()}
        print(regime, "complete", n, "paired trials", len(methods), "methods", flush=True)
    pair = counterexample()
    summary = {"mode": "formal" if formal else "smoke", "seed": seed,
               "python": sys.version.split()[0], "numpy": np.__version__,
               "source_hashes": hashes, "checks": criteria(rows, pair), "counterexample": pair, "rows": rows}
    with (destination / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    write_csv(destination / "summary.csv", rows)
    write_raw(destination / "trials.json.gz", trials)
    export_fixture(destination)
    print("checks", json.dumps(summary["checks"]))


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--smoke", type=Path, metavar="EMPTY_DIR")
    action.add_argument("--formal", type=Path, metavar="EMPTY_DIR")
    args = parser.parse_args()
    if args.freeze:
        with (ROOT / "PRE_RUN_HASHES.json").open("x", encoding="utf-8") as handle:
            json.dump(frozen_hashes(), handle, indent=2)
            handle.write("\n")
    else:
        dst = args.formal or args.smoke
        dst.mkdir(parents=True, exist_ok=True)
        run(dst, args.formal is not None)


if __name__ == "__main__":
    main()
