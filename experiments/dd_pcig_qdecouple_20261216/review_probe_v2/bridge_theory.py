"""From a local 1/Q decision to the RTM image: transfer function, break-even point, gated risk (THEORY_ZH.md).

Conventions (uq_rtm_p2_core.m L171-L285): k(f) = 2 f ln(f/fref), gamma(f) = pi f - i k(f), applied exponent
u = Q0 * ts_rel * eta_hat, operator H = (A + d P)/(1 + d), d = s_floor*C + iv.  a = Q0*ts_rel is a time (s).
"""
import math

import numpy as np

FREF = 25.0
NU = 7
T975_7 = 2.3646242510102993
L_FLOOR, U_CEIL = 1.0 / 600.0, 1.0 / 30.0


def gain_s_exact(g_db):
    target = 10.0 ** (g_db / 20.0)
    lo, hi = -40.0, 0.0
    for _ in range(200):
        s = math.exp(0.5 * (lo + hi))
        b = -s + math.sqrt(s * s + s)
        g = (b + s) / (b * b + s)
        if g > target:
            lo = 0.5 * (lo + hi)
        else:
            hi = 0.5 * (lo + hi)
    return math.exp(0.5 * (lo + hi))


_E, _W = np.polynomial.hermite_e.hermegauss(41)
_LW = np.log(_W / _W.sum())
OPS = {'ideal': (0.0, 0.0, 0.0), 'W1b20': (0.0, 0.0, gain_s_exact(20)), 'UQWSym20': (0.447, 0.5, gain_s_exact(20))}


def H_op(u, f, op, iv=0.0, fref=FREF):
    """Complex operator H(u; f), port of uq_tab_rel + (A + dP)/(1 + d)."""
    sig, alpha, s = OPS[op]
    u = np.asarray(u, float)
    k = 2.0 * f * math.log(f / fref)
    if sig == 0.0:
        A = np.exp((math.pi * f - 1j * k) * u)
        C = np.exp(2.0 * math.pi * f * u)
        P = np.exp(-1j * k * u)
    else:
        xs = u[..., None] * np.exp(sig * _E)
        ld = -2.0 * (1.0 - alpha) * math.pi * f * xs + _LW
        mx = ld.max(axis=-1, keepdims=True)
        Ld = (mx + np.log(np.exp(ld - mx).sum(axis=-1, keepdims=True)))
        A = np.exp(-(1.0 - 2.0 * alpha) * math.pi * f * xs - 1j * k * xs + _LW - Ld).sum(axis=-1)
        C = np.exp(-Ld[..., 0] / (1.0 - alpha))
        P = np.exp(-1j * k * xs + _LW).sum(axis=-1)
    d = s * C + iv
    return (A + d * P) / (1.0 + d)


def decay(u, f, fref=FREF):
    """True earth factor exp(-gamma u)."""
    return np.exp(-(math.pi * f - 1j * 2.0 * f * math.log(f / fref)) * np.asarray(u, float))


def B_scalar(a, eta, eta_hat, f, op):
    """Single-exponent image transfer H(a eta_hat) exp(-gamma a eta)."""
    return H_op(a * eta_hat, f, op) * decay(a * eta, f)


def loss_band(a, eta, eta_hat, freqs, op, nu=0.0, dbc=0.0):
    """Mean over freqs of |B-1|^2 + nu |H|^2, reference power spectrum f^(2 dbc) (flat by default); eta_hat array -> array."""
    eh = np.atleast_1d(np.asarray(eta_hat, float))
    out = np.zeros(eh.shape)
    wt = np.asarray(freqs, float) ** (2.0 * dbc)
    for f, w in zip(freqs, wt / wt.sum()):
        H = H_op(a * eh, f, op)
        out += w * (np.abs(H * decay(a * eta, f) - 1.0) ** 2 + nu * np.abs(H) ** 2)
    return out


def eta_star_closed(a, eta_hat, f):
    """Amplitude-only break-even for the ideal operator: ln[(1+exp(pi f a eta_hat))/2]/(pi f a)."""
    z = math.pi * f * a
    return math.log(0.5 * (1.0 + math.exp(z * eta_hat))) / z


def eta_star_general(a, eta_hat, f, op):
    """Amplitude-only break-even for any operator with gain G = |H| > 1: ln[(1+G)/2]/(pi f a)."""
    G = float(np.abs(H_op(a * eta_hat, f, op)))
    return math.log(0.5 * (1.0 + G)) / (math.pi * f * a)


def breakeven_eta_hat(a, eta, freqs, op, hi=0.2, loss=None):
    """eta_hat > 0 at which L_on = L_off for true eta (bisection on the band loss); NaN if none below hi."""
    if loss is None:
        loss = lambda h: loss_band(a, eta, h, freqs, op)  # noqa: E731
    off = float(loss(0.0)[0])
    g = np.linspace(eta, hi, 400)
    d = np.array([float(loss(x)[0]) for x in g]) - off
    idx = np.where(d > 0)[0]
    if len(idx) == 0:
        return float('nan')
    i = idx[0]
    if i == 0:
        return float(g[0])
    lo, up = g[i - 1], g[i]
    for _ in range(50):
        m = 0.5 * (lo + up)
        if float(loss(m)[0]) > off:
            up = m
        else:
            lo = m
    return 0.5 * (lo + up)


def chi2_cdf7(v):
    """Closed form of the chi-square CDF with 7 degrees of freedom."""
    v = np.maximum(np.asarray(v, float), 0.0)
    q = np.sqrt(v)
    erf = np.vectorize(math.erf)
    return erf(q / math.sqrt(2.0)) - math.sqrt(2.0 / math.pi) * np.exp(-v / 2.0) * (q + q ** 3 / 3.0 + q ** 5 / 15.0)


def on_density(h, eta, delta, tau, rho=0.0):
    """Joint density of eta_hat = h and ON (Proposition 4): phi((h-eta-delta)/tau)/tau * F_chi2_7(7 c^2 h^2/(t*^2 tau^2))."""
    c2 = (1.0 + 7.0 * rho) / (1.0 - rho)
    h = np.asarray(h, float)
    z = (h - eta - delta) / tau
    return np.exp(-0.5 * z * z) / (math.sqrt(2 * math.pi) * tau) * chi2_cdf7(NU * c2 * h * h / (T975_7 * tau) ** 2)


def gated_risk(a, eta, delta, tau, freqs, op, rho=0.0, nu=0.0, n=801):
    """Return dict: L_off, risk of gated image, risk of always-on (eta_hat clamped to [L,U]), P_ON."""
    h = np.linspace(L_FLOOR, U_CEIL, n)
    w = np.full(n, 2.0)
    w[1::2] = 4.0
    w[0] = w[-1] = 1.0
    w *= (h[1] - h[0]) / 3.0
    Lh = loss_band(a, eta, h, freqs, op, nu)
    Loff = float(loss_band(a, eta, 0.0, freqs, op, nu)[0])
    q = on_density(h, eta, delta, tau, rho)
    pdf = np.exp(-0.5 * ((h - eta - delta) / tau) ** 2) / (math.sqrt(2 * math.pi) * tau)
    Phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))  # noqa: E731
    plo = Phi((L_FLOOR - eta - delta) / tau)
    phi_ = 1.0 - Phi((U_CEIL - eta - delta) / tau)
    return {'L_off': Loff, 'R_gate': Loff + float(np.sum(w * q * (Lh - Loff))),
            'R_always': float(np.sum(w * pdf * Lh)) + plo * float(Lh[0]) + phi_ * float(Lh[-1]),
            'P_on': float(np.sum(w * q))}


def ols_slope(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc = x - x.mean()
    return float(np.sum(xc * (y - y.mean())) / np.sum(xc * xc))
