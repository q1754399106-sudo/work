"""P4.5 shared spectral simulation and decision kernels."""
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P44 = ROOT.parent / "uq_rtm_p4_4_identifiability_20261212"
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("p44_experiment", P44 / "scripts/experiment.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
OLD = previous.CFG
PC = CFG["phase"]
SC = CFG["source"]
ETA_MIN, ETA_MAX = previous.ETA_MIN, previous.ETA_MAX
SENSORS = ("instrument", "reference", "vsp")
SCENARIOS = (
    "independent_anchor", "one_positive", "partial_negative", "shared_positive",
    "shared_negative", "shared_no_anchor", "unknown_no_anchor", "missing_precision",
    "bad_anchor", "hidden_shared",
)
PHASE_METHODS = ("fused_old", "fused_new", "union", "paired_equiv",
                 "adaptive_equiv", "adaptive_guard")
BASE_METHODS = ("R0", "P43_2", "P43_6", "oracle", "no_calibration", *SENSORS, *PHASE_METHODS)
SOURCE_METHODS = ("R0", "no_calibration", "union", "primary_three", "naive_pool", "anchor_only",
                  "source_policy", "oracle")


@dataclass
class Grid:
    fmin: float = 10
    fmax: float = 34

    def __post_init__(self):
        self.f = np.arange(self.fmin, self.fmax + 0.25, 0.5)
        self.k = 2 * self.f * np.log(self.f / 25)
        self.w = 2 * np.pi * self.f
        self.gamma = np.pi * self.f + 1j * self.k
        self.basis = np.column_stack((np.ones(len(self.f)), 0.5 * self.k, self.w))
        self.inv = tuple(np.linalg.pinv(self.basis[:, :width]) for width in (2, 3))

    @contextmanager
    def legacy_geometry(self):
        # Bind the archived estimator's fixed-grid constants only around numerical calls.
        names = ("F", "K", "W", "GAMMA", "BASES", "PHASE_FIT")
        old = [getattr(previous, name) for name in names]
        try:
            for name, value in zip(names, (self.f, self.k, self.w, self.gamma, self.basis, self.inv[1])):
                setattr(previous, name, value)
            yield
        finally:
            for name, value in zip(names, old):
                setattr(previous, name, value)


def simulate(rng, n, case, grid, tau=None, noise_override=None, spread=None):
    q, sd, color, mult, noise, short, mid = OLD["regimes"][case]
    noise = noise if noise_override is None else noise_override
    sd = sd if spread is None else spread
    tau = (0.002 if case == "delay" else 0) if tau is None else tau
    draw = previous.complex_normal
    nf = len(grid.f)
    b, traces = OLD["blocks"], OLD["traces"]
    f, w, gamma = grid.f, grid.w, grid.gamma
    eta = np.exp(sd * rng.normal(size=(n, b+1)) - sd**2/2) / q if q else np.zeros((n, b+1))
    common = (f/22)**(color*rng.normal(size=(n, 1))) * (
        1 + mult*np.cos(0.471*w + 2*np.pi*rng.random((n, 1)))*np.exp(-0.04*(f-10))
    )
    bias = OLD["alias_bias"] if case == "alias" else 0
    times = previous.TIMES
    transform = np.exp(-(eta[:, :b, None]*times - bias*(1-times))[..., None]*gamma
                       + 1j*np.array([0, tau, 0])[:, None]*w)
    transform *= (f/22)**np.array([0, short, mid])[:, None]
    incident = draw(rng, (n, b, traces, nf)) * common[:, None, None, :]
    y = incident[:, :, None] * transform[:, :, :, None]
    y += np.sqrt(noise) * draw(rng, y.shape)
    powers = np.mean(np.abs(y)**2, axis=3)
    independent_floor = noise*rng.gamma(traces*nf, size=(n, b))/(traces*nf)
    long = powers[:, :, 0].mean(axis=1)
    smooth = np.column_stack([long[:, max(0,i-3):i+4].mean(axis=1) for i in range(nf)])
    cross = np.sum(y[:, :, 0]*y[:, :, 1].conj(), axis=2)
    truth = common*draw(rng, (n, nf))
    obs = truth*np.exp(-eta[:, -1, None]*gamma) + np.sqrt(noise)*draw(rng, truth.shape)
    eta_training = eta[:, :b].mean(axis=1)
    raw_center = np.column_stack((np.full(n, bias), eta_training, eta_training, eta_training))
    # Calibration errors are independent across simulated sources and also independent of seismic noise.
    sensor_noise = rng.normal(size=raw_center.shape)
    return {"powers": powers-independent_floor[..., None, None],
            "floor": independent_floor.mean(axis=1), "smooth": smooth, "cross": cross,
            "truth": truth, "obs": obs, "holdout_eta": eta[:, -1],
            "center": raw_center, "sensor_noise": sensor_noise}


def external_observations(inputs, scenario, rng):
    center = inputs["center"]
    n = len(center)
    sigma = np.broadcast_to(np.r_[previous.SIG, SC["anchor_sigma"]], center.shape).copy()
    shift = np.zeros_like(center)
    groups = np.broadcast_to([1, 2, 3], (n, 3)).copy()
    anchor = np.ones(n, dtype=bool)
    if scenario == "one_positive":
        shift[:, 1] = SC["shared_eta"]
    if scenario == "partial_negative":
        shift[:, :2] = [0.004, -0.004]
        groups[:, 1] = 1
    if scenario.startswith("shared") or scenario in ("bad_anchor", "unknown_no_anchor", "hidden_shared"):
        common = -SC["shared_eta"] if scenario == "shared_negative" else SC["shared_eta"]
        if scenario == "unknown_no_anchor":
            common = rng.choice([-1, 1], n)*rng.uniform(0.002, 0.008, n)
            groups[:] = 0
        elif scenario != "hidden_shared":
            groups[:] = 1
        shift[:, 0], shift[:, 1], shift[:, 2] = -common, common, common
        if scenario == "bad_anchor":
            shift[:, 3] = common
    if scenario in ("main", "shared_no_anchor", "unknown_no_anchor", "hidden_shared"):
        anchor[:] = False
    if scenario == "missing_precision":
        sigma *= np.array([3, 1, 2, 2])
        missing = rng.random(center.shape) < 0.30
    else:
        missing = np.zeros_like(center, dtype=bool)
    values = center + sigma*inputs["sensor_noise"] + shift
    values[missing] = np.nan
    return values, sigma, groups, anchor


def se(x):
    return np.std(x, axis=1, ddof=1)/np.sqrt(x.shape[1])


def jack_se(leave):
    return (leave.std(axis=1, ddof=0) * np.sqrt(leave.shape[1]-1))


def kernel(x, cross, grid):
    n, b, nf = cross.shape
    pooled = cross.sum(axis=1)
    omit = pooled[:, None] - cross
    full_phase = -np.unwrap(np.angle(pooled), axis=-1)
    loo_phase = -np.unwrap(np.angle(omit), axis=-1)
    raw_step = np.angle(pooled[:, 1:]*pooled[:, :-1].conj())
    loo_step = np.angle(omit[..., 1:]*omit[..., :-1].conj())
    wrap_warning = (np.max(np.abs(raw_step), axis=1) >= PC["unwrap_step"]
                    ) | (np.max(np.abs(loo_step), axis=(1, 2)) >= PC["unwrap_step"])
    design_valid = all(np.linalg.matrix_rank(grid.basis[:, :w]) == w for w in (2, 3))
    finite = np.isfinite(cross).all(axis=(1, 2)) & np.isfinite(x).all(axis=1)
    finite &= np.min(np.abs(pooled), axis=1) > 1e-12
    finite &= np.min(np.abs(omit), axis=(1, 2)) > 1e-12
    reject = ~finite | ~np.full(n, design_valid) | wrap_warning
    apparent = x.mean(axis=1)
    amplitude_loo = (x.sum(axis=1, keepdims=True)-x)/(b-1)
    y = np.where(np.isfinite(cross), cross, 0)
    weight = np.abs(y)
    total_weight = np.maximum(weight.sum(axis=2), 1e-60)
    fits, loo, residual, cv, free_cv = [], [], [], [], []
    constrained = loo_phase - amplitude_loo[..., None]*grid.basis[:, 1]
    for w, inverse in zip((2, 3), grid.inv):
        fit = full_phase @ inverse.T
        fit_omit = loo_phase @ inverse.T
        basis = grid.basis[:, :w]
        free_prediction = fit_omit @ basis.T
        nuisance = grid.basis[:, [0]] if w == 2 else grid.basis[:, [0, 2]]
        free_cv.append((weight - (y*np.exp(1j*free_prediction)).real).sum(axis=2)/total_weight)
        constrained_prediction = (amplitude_loo[..., None]*grid.basis[:, 1]
                                  + constrained @ np.linalg.pinv(nuisance).T @ nuisance.T)
        cv.append((weight - (y*np.exp(1j*constrained_prediction)).real).sum(axis=2)/total_weight)
        fits.append(fit)
        loo.append(fit_omit[:, :, 1])
        residual.append(np.sqrt(np.mean((full_phase - fit @ basis.T)**2, axis=1)))
    improvement = cv[0]-cv[1]
    free_improvement = (free_cv[0]-free_cv[1]).mean(axis=1)
    tau = fits[1][:, 2]
    choose_delay = ((improvement.mean(axis=1)
                     > PC["cv_gain"] + PC["cv_se_factor"]*se(improvement))
                    & (np.abs(tau) <= PC["clip_tau_s"]))
    chosen_cv = np.where(choose_delay[:, None], cv[1], cv[0]).mean(axis=1)
    chosen_rms = np.where(choose_delay, residual[1], residual[0])
    gap_full = fits[1][:, 1]-apparent
    gap_restricted = fits[0][:, 1]-apparent
    gap = np.where(choose_delay, gap_full, gap_restricted)
    loo_gap_full = loo[1] - amplitude_loo
    loo_gap = np.where(choose_delay[:, None], loo_gap_full, loo[0]-amplitude_loo)
    error_full, error = jack_se(loo_gap_full), jack_se(loo_gap)
    phase_loo = np.where(choose_delay[:, None], loo[1], loo[0])
    cov = (b-1)*np.mean((phase_loo-phase_loo.mean(axis=1, keepdims=True))
                        * (amplitude_loo-amplitude_loo.mean(axis=1, keepdims=True)), axis=1)
    influence = np.max(np.abs(loo_gap-loo_gap.mean(axis=1, keepdims=True)), axis=1)
    leverage = influence / np.maximum(loo_gap.std(axis=1), 1e-14)
    info = (~reject & (chosen_cv <= PC["cv_max_loss"]) & (chosen_rms <= PC["rms_max"])
            & (leverage <= PC["leverage_limit"]))
    upper = np.abs(gap) + PC["t_90"] * error
    lower = np.maximum(0, np.abs(gap) - PC["t_90"] * error)
    paired_equiv = (~reject & (residual[1] <= PC["rms_max"])
                    & (np.abs(tau) <= PC["clip_tau_s"]) & (error_full <= PC["equiv_max_se"])
                    & (np.abs(gap_full)+PC["t_90"]*error_full <= PC["equiv_tol"]))
    adaptive_equiv = info & (error <= PC["equiv_max_se"]) & (upper <= PC["equiv_tol"])
    adaptive_guard = info & (error <= PC["guard_max_se"]) & (lower <= PC["guard_tol"])
    return {
        "paired_equiv": paired_equiv, "adaptive_equiv": adaptive_equiv,
        "adaptive_guard": adaptive_guard, "reject": reject, "unwrap": wrap_warning,
        "high_leverage": leverage > PC["leverage_limit"], "choose_delay": choose_delay,
        "tau": tau, "gap": gap, "gap_full": gap_full, "se": error, "se_full": error_full,
        "se_phase": jack_se(phase_loo), "se_amplitude": jack_se(amplitude_loo),
        "covariance": cov, "upper": upper, "lower": lower, "cv": chosen_cv,
        "rms": chosen_rms, "cv_improvement": improvement.mean(axis=1),
        "free_cv_improvement": free_improvement,
    }


def summarize_inputs(data, grid):
    p = data["powers"]
    with grid.legacy_geometry():
        x = previous.fit_centroid(p[:, :, 0], p[:, :, 1], 0.5)
        third = previous.fit_centroid(p[:, :, 0], p[:, :, 2], 0.25)
        m, sigma, ok, strong, consistent, old = previous.ordinary_checks(x, third, data["cross"])
        _, _, new = previous.adjusted_phase(data["cross"], m, sigma)
    signs = {"fused_old": old, "fused_new": new, "union": old | new}
    diag = kernel(x, data["cross"], grid)
    for name in ("paired_equiv", "adaptive_equiv", "adaptive_guard"):
        signs[name] = diag[name]
    return x, m, sigma, ok, strong & consistent & old, signs, diag


def observations(m, dispersion, raw, sigma):
    values = raw.copy()
    values[:, 0] = m-raw[:, 0]
    err = sigma.copy()
    err[:, 0] = np.hypot(dispersion, sigma[:, 0])
    return values, err


def pool(values, errors, included):
    included = included & np.isfinite(values) & np.isfinite(errors) & (errors > 0)
    weight = np.divide(1, errors**2, out=np.zeros_like(values), where=included)
    total = weight.sum(axis=1)
    estimate = np.divide((np.where(included, values, 0)*weight).sum(axis=1), total,
                         out=np.full(len(total), np.nan), where=total>0)
    uncertainty = np.divide(1, np.sqrt(total), out=np.full(len(total), np.nan), where=total>0)
    return estimate, uncertainty, total>0


def agreements(values, err, included, z):
    consistent = np.ones(len(values), dtype=bool)
    for a in range(values.shape[1]):
        for b in range(a+1, values.shape[1]):
            inconsistent = (np.abs(values[:, a]-values[:, b]) > z*np.hypot(err[:, a], err[:, b]))
            consistent &= ~(included[:, a] & included[:, b] & inconsistent)
    return consistent


def lineage_policy(values, err, groups, anchor_trusted):
    finite = np.isfinite(values) & np.isfinite(err) & (err > 0)
    anchor = anchor_trusted & finite[:, 3]
    primary = finite[:, :3] & (groups > 0)
    # Limit each documented lineage to one calibrated estimate. Prefer lower reported error.
    choices = primary.copy()
    for i in range(3):
        for j in range(3):
            if i != j:
                dominates = (err[:, j] < err[:, i]) | ((err[:, j] == err[:, i]) & (j < i))
                choices[:, i] &= ~(primary[:, j] & (groups[:, j] == groups[:, i]) & dominates)
    count = choices.sum(axis=1)
    residual = values[:, :3] - values[:, 3, None]
    centered = np.abs(residual) <= SC["anchor_z"]*np.hypot(err[:, :3], err[:, 3, None])
    conflict = anchor & np.any(choices & ~centered, axis=1)
    accepted = choices & np.where(anchor[:, None], centered, True)
    linked = np.column_stack((accepted, anchor))
    enough = anchor | (count >= SC["min_independent_primary"])
    agreement = agreements(values[:, :3], err[:, :3], choices, SC["anchor_z"])
    # With a trusted anchor, conflicting primary lineages are individually excluded.
    eta, uncertainty, valid = pool(values, err, linked)
    return eta, uncertainty, enough & valid & (anchor | agreement), ~enough | ~valid, conflict


def score(info, phase, data, grid, numerical_invalid, force_close=False):
    eta, error, support, rejected = info
    available = np.isfinite(eta) & ~numerical_invalid
    tentative = np.where(available, np.clip(eta, 0, ETA_MAX), 0)
    on = (available & phase & support & (eta-OLD["critical_one_sided"]*error > ETA_MIN)
          & (eta < ETA_MAX) & ~rejected)
    if force_close:
        on[:] = False
    return output(data, grid, tentative, on, rejected | numerical_invalid, available)


def output(data, grid, eta, on, rejected, attainable):
    obs, truth = data["obs"], data["truth"]
    gain = np.clip(np.exp(np.pi*eta[:, None]*grid.f) *
                   (1-data["floor"][:, None]/np.maximum(data["smooth"], 1e-12)), 1, OLD["max_gain"])
    implied = gain * np.exp(1j*eta[:, None]*grid.k) * obs
    original = np.linalg.norm(obs-truth, axis=1)/np.linalg.norm(truth, axis=1)
    hypothetical = np.linalg.norm(implied-truth, axis=1)/np.linalg.norm(truth, axis=1)
    selected = np.where(on, hypothetical, original)
    bands = (grid.f >= 30) & (grid.f <= 34)
    hfg = 20*np.log10(np.linalg.norm(implied[:, bands], axis=1)/np.linalg.norm(obs[:, bands], axis=1))
    return np.column_stack((selected, on, rejected, np.where(on, hfg, 0),
                            np.where(attainable, hypothetical, original), attainable))


def evaluate(data, grid, summary, external, include_source):
    x, m, se_m, ok, old6, signs, diag = summary
    values, precision, groups, anchor = external
    estimates, errors = observations(m, se_m, values, precision)
    n = len(m)
    invalid = ~np.isfinite(m)
    no = np.zeros(n, dtype=bool)
    yes = ~no
    neutral = np.zeros(n)
    eta = np.where(invalid, 0, np.clip(m, 0, ETA_MAX))
    oracle = data["holdout_eta"]
    r0 = output(data, grid, neutral, no, no, no)
    methods = {"R0": r0, "oracle": output(data, grid, oracle, oracle>0, no, yes)}
    methods["P43_2"] = output(data, grid, eta, ok, invalid, ~invalid)
    methods["P43_6"] = output(data, grid, eta, old6, invalid, ~invalid)
    primary = np.ones((n, 4), dtype=bool)
    primary[:, 3] = False
    # The P4.4 comparator requires three finite, mutually consistent primary readings.
    combined, error, valid = pool(estimates, errors, primary)
    p44_ready = valid & np.isfinite(estimates[:, :3]).all(axis=1)
    p44_ready &= agreements(estimates, errors, primary, OLD["z_agreement"])
    baseline = combined, error, p44_ready, ~valid
    methods["no_calibration"] = score(baseline, no, data, grid, invalid | yes, force_close=True)
    # Opportunity loss of full fallback uses the policy's feasible substitute estimate if available.
    methods["no_calibration"][:, 4:] = score(baseline, yes, data, grid, invalid)[:, 4:]
    for i, source in enumerate(SENSORS):
        valid_one = np.isfinite(estimates[:, i])
        methods[source] = score((estimates[:, i], errors[:, i], yes, ~valid_one),
                                signs["fused_new"], data, grid, invalid)
    for name, gates in signs.items():
        numerics = invalid | (diag["reject"] if name not in ("fused_old","fused_new","union") else no)
        methods[name] = score(baseline, gates, data, grid, numerics)
    if not include_source:
        return {m: methods[m] for m in BASE_METHODS}, no
    new_phase = signs[CFG["phase_primary"]]
    numerical_invalid = invalid | diag["reject"]
    methods["primary_three"] = score(baseline, new_phase, data, grid, numerical_invalid)
    available = np.column_stack((np.ones((n, 3), dtype=bool), anchor))
    p_eta, p_err, p_valid = pool(estimates, errors, available)
    methods["naive_pool"] = score((p_eta, p_err, p_valid, ~p_valid),
                                  new_phase, data, grid, numerical_invalid)
    detected_anchor = anchor & np.isfinite(estimates[:, 3])
    methods["anchor_only"] = score((estimates[:, 3], errors[:, 3], detected_anchor, ~detected_anchor),
                                    new_phase, data, grid, numerical_invalid)
    l_eta, l_se, l_ok, l_reject, conflict = lineage_policy(estimates, errors, groups, anchor)
    methods["source_policy"] = score((l_eta, l_se, l_ok, l_reject),
                                       new_phase, data, grid, numerical_invalid)
    # Quantify forgone benefit of unsupported evidence against the unvetted primary estimate.
    methods["source_policy"][l_reject, 4:] = methods["primary_three"][l_reject, 4:]
    return {m: methods[m] for m in SOURCE_METHODS}, conflict
