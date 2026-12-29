"""Historical P4.5 replay extracted from the P4.6 handoff. Run inside P4.5."""
import gzip
import json
import sys
import numpy as np

sys.path.insert(0, "scripts")
import model as M

cfg = M.CFG
with gzip.open("results/trials.json.gz", "rt", encoding="utf-8") as f:
    archive = json.load(f)["groups"]
specs = [("main", r, r, M.Grid(), None, None, None, cfg["main_n"])
         for r in M.OLD["regimes"]]
specs += [("stress", label, "delay", M.Grid(lo, hi), ms / 1000, noise,
           spread, cfg["stress_n"])
          for label, ms, lo, hi, noise, spread in cfg["stress"]]

def describe(z, r0):
    delta = z[:, 0] - r0
    worst = np.sort(delta)[-(len(delta) // 10):].mean()
    return (int(z[:, 1].sum()), int((delta > 0).sum()),
            round(float(z[:, 0].mean()), 6), round(float(worst), 6))

maxdiff = 0.
seeds = np.random.SeedSequence(cfg["formal_seed"]).spawn(len(specs))
for (family, case, regime, grid, tau, noise, spread, n), seed in zip(specs, seeds):
    rng = np.random.default_rng(seed)
    ext_rng = np.random.default_rng(seed.spawn(1)[0])
    base, ablation = [], []
    for offset in range(0, n, cfg["batch"]):
        size = min(n - offset, cfg["batch"])
        data = M.simulate(rng, size, regime, grid, tau, noise, spread)
        prepared = M.summarize_inputs(data, grid)
        external = M.external_observations(data, "main", ext_rng)
        def score(p):
            return M.evaluate(data, grid, p, external, False)[0]["adaptive_guard"]
        base.append(score(prepared))
        diag, pc = prepared[-1], M.PC
        relaxed = (~diag["reject"] & (diag["cv"] <= pc["cv_max_loss"])
                   & (diag["rms"] <= pc["rms_max"]) & ~diag["high_leverage"]
                   & (diag["lower"] <= pc["guard_tol"]))
        gates = dict(prepared[-2], adaptive_guard=relaxed)
        ablation.append(score((*prepared[:-2], gates, diag)))
        if family == "main":
            for scenario in M.SCENARIOS:
                M.external_observations(data, scenario, ext_rng)
    a, b = np.vstack(base), np.vstack(ablation)
    methods = archive[family + "/" + case]["methods"]
    saved = np.array(methods["adaptive_guard"])
    np.testing.assert_allclose(a, saved, rtol=0, atol=1e-12)
    maxdiff = max(maxdiff, float(np.max(np.abs(a - saved))))
    r0 = np.array(methods["R0"])[:, 0]
    print(case, describe(a, r0), describe(b, r0))
print("maxdiff", maxdiff)
