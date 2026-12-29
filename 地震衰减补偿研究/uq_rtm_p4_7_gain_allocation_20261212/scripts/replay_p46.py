"""Read-only historical P4.6 appendix, run from the P4.6 directory."""
import gzip, json, sys
import numpy as np
sys.path.insert(0, "scripts")
import experiment as E
import model as M

cfg = M.CFG
specs = E.spec_rows(False)
seeds = np.random.SeedSequence(cfg["formal_seed"]).spawn(len(specs))
chosen = {"delay", "alias", "wide", "narrow", "high_noise", "wide_spread", "narrow_high_noise"}
archives = {}
for family in ("main", "stress"):
    with gzip.open("results/" + family + ".json.gz", "rt", encoding="utf8") as file:
        archives.update(json.load(file)["groups"])

for (family, case, regime, grid, tau, noise, sd, n), seed in zip(specs, seeds):
    if case not in chosen:
        continue
    rng = np.random.default_rng(seed)
    ext_rng = np.random.default_rng(seed.spawn(1)[0])
    parts = []
    for off in range(0, n, cfg["batch"]):
        d = M.old.simulate(rng, min(n-off, cfg["batch"]), regime, grid, tau, noise, sd)
        p = M.prepare(d["powers"], d["cross"], d["floor"], d["smooth"], grid)
        ext, _ = M.external(d, "main", ext_rng)
        eta, doses, *_ = M.decide(p, ext, False, cfg["profiles"][cfg["primary"]], cfg["uniform_alpha"])
        parts.append((eta, doses["risk_partial"], p.floor, p.smooth, d["obs"], d["truth"]))
    eta, a, floor, smooth, obs, truth = map(np.concatenate, zip(*parts))
    active = a > 0
    hf = (grid.f >= 30) & (grid.f <= 34)
    def gain(y, x):
        return 20*np.log10(np.linalg.norm(y[:, hf], axis=1) / np.linalg.norm(x[:, hf], axis=1))
    def op(alpha):
        return M.transfer(eta, alpha, floor, smooth, grid)
    def training(alpha):
        x = np.sqrt(smooth)
        return gain(op(alpha)*x, x)
    target = training(a).mean()
    lo, hi = 0., 1.
    for _ in range(32):
        mid = (lo+hi)/2
        if training(mid*active).mean() < target:
            lo = mid
        else:
            hi = mid
    u = ((lo+hi)/2)*active
    assert abs(training(u).mean()-target) < 1e-8
    def loss(y):
        return np.linalg.norm(y-truth, axis=1)/np.linalg.norm(truth, axis=1)
    r0 = loss(obs)
    def score(alpha):
        y = op(alpha)*obs
        l = loss(y)
        t = np.sort(l-r0)[-int(n/10):].mean()
        return [l.mean(), t, gain(y, obs).mean(), int(sum(l>r0)), int(sum(l-r0>0.1))]
    methods = archives[family+"/"+case]["methods"]
    saved = np.array(methods["risk_partial"])
    ref = np.array(methods["uniform_gain"])
    np.testing.assert_array_equal(active, ref[:, 1].astype(bool))
    for z, dosage in [(saved, a), (ref, active*cfg["uniform_alpha"])]:
        y = op(dosage)*obs
        np.testing.assert_allclose(z[:, [0, 3, 6, 7]], np.column_stack(
            (loss(y), gain(y, obs), dosage, training(dosage))), rtol=0, atol=1e-12)
    print(case, round(float(u.max()), 6), np.round(score(a), 6), np.round(score(u), 6), flush=True)
    rand = np.random.default_rng(7121200 + [row[1] for row in specs].index(case))
    base = np.log(np.abs(op(np.ones(n)))) + 1j*eta[:, None]*grid.k
    vals = []
    for _ in range(200):
        ap = a.copy()
        ap[active] = rand.permutation(a[active])
        y = np.exp(ap[:, None]*base)*obs
        l = loss(y)
        vals.append([l.mean(), np.sort(l-r0)[-int(n/10):].mean(), gain(y, obs).mean()])
    print("shuffle", np.round(np.mean(vals, axis=0), 6), flush=True)
