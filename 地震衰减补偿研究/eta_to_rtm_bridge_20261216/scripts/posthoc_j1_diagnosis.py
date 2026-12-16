"""POST HOC (not pre-registered): why does the `loc` tilt of J1 fall below K*eta_hat, and why most for seed main_b, res2?

Measured images (eta = 0, gate OFF) are multiplied by exact, known gains, so wave propagation cannot be the cause:
  const : exp(pi f a0 eta_hat), a0 = the window value used in K           -> only the window smearing is left
  pixel : exp(gamma f a(x) eta_hat) with the pixelwise a(x)               -> adds the depth dependence of a
  prod  : the recorded ON images of the production operator family (ideal) -> what J1 measured
Surrogate: white random spectra with the same lateral smoothing, window, band and fit, constant gain, 400 realisations.
Usage: python -I posthoc_j1_diagnosis.py <out_json> <name>=<stem prefix> ...    (stems <prefix>1 .. <prefix>4)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse_bridge as AB  # noqa: E402
import bridge_theory as BT  # noqa: E402

out = {'real': [], 'surrogate': []}
for arg in sys.argv[2:]:
    name, pre = arg.split('=', 1)
    D, anc, res, _ = AB.load([pre + str(i) for i in (1, 2, 3, 4)])
    f, Q0, eh = D['freqs'], D['geom']['Q0'], np.array(D['eta_hat'], float)
    sets, etas = np.array(D['sets'], int), np.array(D['eta_true'], float)
    d0 = next(j for j, s in enumerate(sets) if s[0] == 1 and s[1] == 1)
    m = (f >= 14.0) & (f <= 30.0)
    kf = 2 * f * np.log(f / BT.FREF)
    for iw, r in enumerate(AB.RES):
        R0 = res[iw][:, 0, 0, d0]
        W = 1.0 / np.sqrt(np.mean(np.abs(R0) ** 2, axis=1))
        w = AB.Window(D['geom'][r], f, 1)
        a0 = Q0 * D['geom'][r]['ts_rel_wmed_s']
        ap = Q0 * np.array(D['geom'][r]['mu_s'])
        X0 = w.spec(np.einsum('f,fp->p', W, R0))
        nz = w.zs.size
        ag = w.grid(ap)                                     # (nx, nz)
        en = np.abs(w.grid(np.einsum('f,fp->p', W, R0))) ** 2 * (w.h2 ** 2)[None, :]

        def ratio(M, e):
            X = w.spec(np.einsum('f,fp->p', W, M))
            b = np.sum(np.conj(X0) * X, axis=1) / np.sum(np.abs(X0) ** 2, axis=1)
            return BT.ols_slope(f[m], np.log(np.abs(b))[m]) / (math.pi * a0 * e)
        for ih in (1, 4, 7):
            e = eh[ih]
            gp = np.exp((math.pi * f[:, None] - 1j * kf[:, None]) * ap[None, :] * e)
            # same conjugation convention as the recorded images: pick the sign that reproduces them
            err = [np.mean(np.abs(R0 * g - res[iw][:, 0, ih, d0]) ** 2) / np.mean(np.abs(res[iw][:, 0, ih, d0]) ** 2) for g in (gp, np.conj(gp))]
            gp = gp if err[0] < err[1] else np.conj(gp)
            out['real'].append({'data': name, 'window': r, 'eta_hat_1000': 1e3 * e,
                                'const': ratio(R0 * np.exp(math.pi * f * a0 * e)[:, None], e), 'pixel': ratio(R0 * gp, e),
                                'prod': ratio(res[iw][:, 0, ih, d0], e), 'pixel_image_rel_err': float(min(err)),
                                'a_energy_weighted_over_a0': float(np.sum(en * ag) / np.sum(en) / a0),
                                'a_window_min_over_a0': float(ag.min() / a0), 'a_window_max_over_a0': float(ag.max() / a0)})
        if name == sys.argv[2].split('=', 1)[0]:
            rng = np.random.default_rng(20261216)
            t = 4.0 * np.log((1800 + 0.5 * w.zs) / 1800)
            G = np.exp(-0.5 * ((w.xs[:, None] - w.xs[None, :]) / 150.0) ** 2)
            G /= np.sqrt((G ** 2).sum(1, keepdims=True))
            P = np.exp(2j * np.pi * np.outer(f, t))          # (nf, nz)
            A = np.einsum('fz,gz->fg', w.E, P)               # frequency smearing matrix of the window
            e, q = eh[1], []
            g = np.exp(math.pi * f * a0 * e)
            for _ in range(400):
                Z = (rng.standard_normal((len(f), w.xs.size)) + 1j * rng.standard_normal((len(f), w.xs.size))) @ G.T
                x0, x1 = A @ Z, A @ (g[:, None] * Z)
                b = np.sum(np.conj(x0) * x1, axis=1) / np.sum(np.abs(x0) ** 2, axis=1)
                q.append(BT.ols_slope(f[m], np.log(np.abs(b))[m]) / (math.pi * a0 * e))
            q = np.array(q)
            out['surrogate'].append({'window': r, 'eta_hat_1000': 1e3 * e, 'n': 400, 'window_twt_s': float(t[-1] - t[0]),
                                     'window_x_m': float(w.xs[-1] - w.xs[0]), 'mean': float(q.mean()), 'sd': float(q.std(ddof=1)),
                                     'p2.5': float(np.quantile(q, .025)), 'p97.5': float(np.quantile(q, .975)),
                                     'frac_outside_J1': float(np.mean((q < .85) | (q > 1.15)))})
json.dump(out, open(sys.argv[1], 'w', encoding='utf-8'), indent=1)
for k in out:
    for x in out[k]:
        print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in x.items()})
