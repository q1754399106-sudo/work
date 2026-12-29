"""Observed-data-only budgets and matched allocations derived from the P4.7 archive."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P47 = ROOT.parent / "uq_rtm_p4_7_gain_allocation_20261212"
sys.path.insert(0, str(P47 / "scripts"))
import model as M
import experiment as E
import statistics as S

C = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
ARCHIVED_FIT = M.C["decision"]["fit"]
FIXED = dict(zip("ABCDE", (0., .25, .5, .75, 1.)))
CANDIDATES = (*FIXED, "F")
SIGNALS = ("noise_ratio", "spread", "cv")
ABLATIONS = ("no_noise", "no_spread", "no_cv")


def heterogeneity(batch):
    raw = batch.prepared.features
    if len(batch.a46) < 8:
        return None, "batch_lt_8"
    if any(k not in raw or not np.isfinite(raw[k]).all() for k in SIGNALS):
        return None, "missing_feature"
    return np.array([np.diff(np.quantile(raw[k], [.25, .75]))[0] for k in SIGNALS]), None


def dynamic(batch, distribution):
    raw, fallback = heterogeneity(batch)
    if fallback:
        return .5, dict.fromkeys(ABLATIONS, .5), raw, fallback
    p = np.mean(distribution <= raw, axis=0)
    w = lambda v: float(np.clip((np.mean(v) - .25) / .5, 0, 1))
    return w(p), {k: w(np.delete(p, i)) for i, k in enumerate(ABLATIONS)}, raw, None


def gain(batch, a):
    return float(M.hz_gain(batch.hf_weights, batch.hf_log, a).mean())


def fit_dose(features, targets, objectives):
    fit = M.C["fit"]
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-12)
    x = np.column_stack((np.ones(len(features)), np.clip((features - center) / scale, -4, 4)))
    penalty = np.diag([0, *([fit["ridge"]] * features.shape[1])])
    coef = np.linalg.solve(x.T @ x + penalty, x.T @ targets)
    return dict(center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                global_dose=fit["dose_grid"][int(np.argmin(objectives.mean(axis=0)))])


def fit_stream():
    data_rng, ext_rng = (np.random.default_rng(s) for s in
                        np.random.SeedSequence(C["seeds"]["fit"]).spawn(2))
    bootstrap = np.random.default_rng(C["seeds"]["fit_resample"])
    trials = M.C["fit"]["dose_grid"]
    n = M.C["dev"]["batch_size"]
    count = C["fit_batches"]
    rows = []
    for i in range(count):
        mode = ("mixed_primary", "imbalanced", "new_band", "drift", "change_point")[i % 5]
        grid, data, _ = M.simulation(data_rng, n, mode, i, count)
        obs, _ = M.V.external(data, "main", ext_rng)
        batch = E.observe(data, grid, obs, False)
        iqr, fallback = heterogeneity(batch)
        r0 = M.loss(data, batch, np.zeros(n))[:, 0]
        metrics = []
        for dose in trials:
            y = M.loss(data, batch, dose * batch.eligible)[:, 0]
            tail = S.tail(y - r0)
            severe = float(np.mean(y - r0 > S.K["severe_loss"]))
            mean = float(y.mean())
            objective = mean + M.C["fit"]["tail_weight"] * tail + M.C["fit"]["severe_weight"] * severe
            metrics.append([mean, tail, severe, objective])
        best = trials[int(np.argmin(np.array(metrics)[:, 3]))]
        rows.append(dict(batch_id=i + 1, mode=mode, features=batch.features.tolist(),
                         iqr=None if iqr is None else iqr.tolist(), dynamic_fallback=fallback,
                         eligible=int(batch.eligible.sum()),
                         target=best, metrics=metrics))
    usable = [r for r in rows if r["eligible"]]
    x = np.array([r["features"] for r in usable])
    target = np.array([r["target"] for r in usable])
    objective = np.array([r["metrics"] for r in usable])[:, :, 3]
    indices = bootstrap.integers(len(x), size=(C["fit_resamples"], len(x)))
    models = [fit_dose(x[ix], target[ix], objective[ix]) for ix in indices]
    distribution = [r["iqr"] for r in rows if r["iqr"] is not None]
    if not distribution:
        raise ValueError("Fitting stream cannot establish the archived training feature map")
    return dict(batches=rows, trials=trials, metrics=("l2", "tail10", "severe", "objective"),
                all_fit=fit_dose(x, target, objective), models=models,
                resampled_batch_ids=np.array([r["batch_id"] for r in usable])[indices].tolist(),
                distribution=distribution, incomplete_dynamic_batches=count - len(distribution),
                feature_min=x.min(axis=0).tolist(), feature_max=x.max(axis=0).tolist())


def uncertainty(batch, fitted):
    x = batch.features
    outside = (x < fitted["feature_min"]) | (x > fitted["feature_max"])
    models = fitted["models"]
    center = np.array([m["center"] for m in models])
    scale = np.array([m["scale"] for m in models])
    coef = np.array([m["coef"] for m in models])
    z = np.clip((x - center) / scale, -4, 4)
    doses = np.clip(coef[:, 0] + np.sum(z * coef[:, 1:], axis=1), .08, 1)
    predicted_gain = np.fromiter((gain(batch, batch.eligible * a) for a in doses), dtype=float)
    lo, hi = np.quantile(predicted_gain, [.05, .95])
    return dict(p05=float(lo), p95=float(hi), span=float(hi - lo),
                out_of_range=int(outside.sum()), out_of_range_features=outside.tolist())


def assignments(batch, fitted, rng):
    mask = batch.eligible
    a46 = batch.a46
    pred = M.predictor(ARCHIVED_FIT, batch.features)
    a47 = pred * mask
    b46, b47 = gain(batch, a46), gain(batch, a47)
    w_dynamic, ablations, raw, fallback = dynamic(batch, np.asarray(fitted["distribution"]))
    weights = {**FIXED, "F": w_dynamic}
    orig_mean = float(a46[mask].mean()) if mask.any() else 0.
    zero_energy = (batch.hf_weights.sum(axis=1) <= 0) & mask
    valid = np.isfinite(batch.hf_weights).all() and np.isfinite(batch.hf_log).all()
    valid = valid and np.isfinite([b46, b47, pred]).all()
    doses = {"R0": np.zeros(len(mask)), "P46": a46,
             "global_constant": ARCHIVED_FIT["global"] * mask}
    receipts = {}

    def match(name, offset, target, preferred, exact=None):
        if not valid:
            doses[name] = np.zeros(len(mask))
            receipts[name] = dict(target=None, actual=0., center=0., reachable=False,
                                  plateau=False, zero_clip=int(mask.sum()), one_clip=0,
                                  zero_energy=int(zero_energy.sum()), endpoint=False,
                                  all_closed=not bool(mask.any()), invalid=True, matched=False)
            return
        alpha, receipt = M.matched(batch.hf_weights, batch.hf_log, mask, offset, target, preferred)
        if exact is not None:
            np.testing.assert_allclose(alpha, exact, atol=1e-8, rtol=0)
            alpha = exact.copy()
            receipt["actual"] = gain(batch, alpha)
            receipt["center"] = preferred if mask.any() else 0.
        endpoint = mask.any() and (receipt["center"] <= -float(offset[mask].max()) or
                                   receipt["center"] >= 1 - float(offset[mask].min()))
        doses[name] = alpha
        receipts[name] = dict(**receipt, zero_energy=int(zero_energy.sum()), endpoint=bool(endpoint),
                              all_closed=not bool(mask.any()), invalid=False,
                              matched=bool(receipt["reachable"] and
                                  (receipt["plateau"] or abs(receipt["actual"] - target) <= C["match_tolerance_db"])))

    shuffled = a46.copy()
    shuffled[mask] = rng.permutation(shuffled[mask])
    offsets = {"uniform": np.zeros(len(mask)), "allocated": C["lambda"] * M.centered(a46, mask)}
    for arm, key, scale in (("noise_only", "noise_ratio", .3), ("spread_only", "spread", .005)):
        signal = batch.prepared.features.get(key, np.zeros(len(mask)))
        x = np.where(np.isfinite(signal), signal, 0)
        offsets[arm] = C["lambda"] * M.centered(-np.clip(x / scale, 0, 1), mask)
    offsets["shuffle_matched"] = C["lambda"] * M.centered(shuffled, mask)

    for candidate, w in weights.items():
        target = b46 + w * (b47 - b46)
        preferred = orig_mean + w * (pred - orig_mean)
        for arm, offset in offsets.items():
            match(f"{candidate}_{arm}", offset, target, preferred,
                  exact=a47 if candidate == "E" and arm == "uniform" else None)
    for arm, w in ablations.items():
        match(f"F_{arm}", offsets["allocated"], b46 + w * (b47 - b46), orig_mean + w * (pred - orig_mean))
    match("B46_lambda1", M.centered(a46, mask), b46, orig_mean)
    return doses, dict(b46=b46 if valid else None, b47=b47 if valid else None, prediction=pred,
                       w=weights, ablation_w=ablations, dynamic_fallback=fallback,
                       iqr=None if raw is None else raw.tolist(), shuffled_a46=shuffled.tolist(),
                       receipts=receipts)


def score(batch, data, external, doses, state):
    rows = M.archived(data, batch, external, False)
    for name, a in doses.items():
        invalid = state["receipts"].get(name, {}).get("invalid", False)
        extra = batch.eligible if invalid else None
        rows[name] = M.loss(data, batch, a, extra)
    rows["uniform_batch"] = rows["E_uniform"]
    return rows
