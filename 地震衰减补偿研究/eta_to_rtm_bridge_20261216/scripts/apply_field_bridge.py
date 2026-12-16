"""Plug the six frozen P3-revision field windows into the bridge theory (analytic; no new field computation).

Usage: python -I apply_field_bridge.py <rev_a1_strict_cv_and_id.json> <rev_b_viking_wc_prospective.json> <out_json>
Assumptions: single exponent a = K/pi per window, fref = 25 Hz, blind noise term iv = 0, flat reference spectrum over the
Q-fit band, error model M of id_rule_error_rates_20261216 with tau = jk_se (rho = 0) or c(0.2)*jk_se (rho = 0.2).
"""
import hashlib
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge_theory as BT  # noqa: E402

SDS = [0.0, 0.3, 0.6, 1.0]
ETAS = [0.0, 1.0 / 300.0, 1.0 / 120.0]


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def t7_cdf(t):
    th = math.atan(t / math.sqrt(7.0))
    c, s = math.cos(th), math.sin(th)
    return 0.5 + (th + s * (c + 2.0 / 3.0 * c ** 3 + 8.0 / 15.0 * c ** 5)) / math.pi


def windows(a1, b):
    for tag, v in list(a1['p3_lines'].items()) + list(a1['volve5081_id_summary'].items()):
        yield tag, v['q_fit_hz'], v['full_window_unclamped'], v['full_window_id_rule_strict_jk_psae']
    yield 'viking_wc', [10, 34], b['full_window_unclamped'], b['full_window_id_rule_v1_strict_jk_psae']


def eta_break(a, h, freqs, op):
    """Smallest true eta for which switching ON with eta_hat = h does not increase the band loss."""
    d = lambda e: float(BT.loss_band(a, e, h, freqs, op)[0] - BT.loss_band(a, e, 0.0, freqs, op)[0])  # noqa: E731
    lo, hi = 0.0, h
    if d(hi) > 0:
        return float('nan')
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if d(m) > 0:
            lo = m
        else:
            hi = m
    return hi


def main():
    pa, pb, out = sys.argv[1:4]
    a1, b = json.load(open(pa, encoding='utf-8')), json.load(open(pb, encoding='utf-8'))
    res = {'inputs': {os.path.basename(pa): sha(pa), os.path.basename(pb): sha(pb)}, 'windows': [], 'risk': []}
    z = np.linspace(-5, 5, 201)
    pz = np.exp(-0.5 * z * z)
    pz /= pz.sum()
    n = 401
    h = np.linspace(BT.L_FLOOR, BT.U_CEIL, n)
    sw = np.full(n, 2.0)
    sw[1::2] = 4.0
    sw[0] = sw[-1] = 1.0
    sw *= (h[1] - h[0]) / 3.0
    for tag, qb, fw, dec in windows(a1, b):
        K = fw['K_s']
        a = K / math.pi
        freqs = np.arange(qb[0], qb[1] + 1e-9, 0.25)
        g = BT.ols_slope(freqs, np.log(freqs))
        jm, se = dec['jk_invq1000_mean'] / 1e3, dec['jk_invq1000_se'] / 1e3
        on = dec['status'] == 'IDENTIFIABLE'
        for op in BT.OPS:
            row = {'window': tag, 'q_fit_hz': qb, 'K_s': K, 'status_v1': dec['status'], 'op': op,
                   'eta_hat_1000': 1e3 * jm, 'jk_se_1000': 1e3 * se}
            if on:
                e = eta_break(a, jm, freqs, op)
                row.update({'eta_break_1000': 1e3 * e, 'break_ratio': e / jm, 'Q_break': 1.0 / e,
                            'conf_eta_gt_0_rho0': t7_cdf(jm / se), 'conf_benefit_rho0': t7_cdf((jm - e) / se),
                            'conf_benefit_rho02': t7_cdf((jm - e) / se / math.sqrt(2.4 / 0.8)),
                            'dbc_turns_harmful': -K * (jm - e) / g,
                            'loss_if_eta0': float(BT.loss_band(a, 0.0, jm, freqs, op)[0]),
                            'loss_off_if_eta_hat_true': float(BT.loss_band(a, jm, 0.0, freqs, op)[0])})
            res['windows'].append(row)
            for eta in ETAS:
                Lh = BT.loss_band(a, eta, h, freqs, op)
                Lo = float(BT.loss_band(a, eta, 0.0, freqs, op)[0])
                for sd in SDS:
                    for rho in (0.0, 0.2):
                        tau = se * math.sqrt((1 + 7 * rho) / (1 - rho))
                        rg = ra = po = 0.0
                        nodes = [(0.0, 1.0)] if sd == 0 else list(zip(-g * sd * z / K, pz))
                        for dl, w in nodes:
                            q = BT.on_density(h, eta, dl, tau, rho)
                            pdf = np.exp(-0.5 * ((h - eta - dl) / tau) ** 2) / (math.sqrt(2 * math.pi) * tau)
                            Phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))  # noqa: E731
                            rg += w * (Lo + float(np.sum(sw * q * (Lh - Lo))))
                            ra += w * (float(np.sum(sw * pdf * Lh)) + Phi((h[0] - eta - dl) / tau) * float(Lh[0])
                                       + (1 - Phi((h[-1] - eta - dl) / tau)) * float(Lh[-1]))
                            po += w * float(np.sum(sw * q))
                        res['risk'].append({'window': tag, 'op': op, 'eta_1000': 1e3 * eta, 'dbc_sd': sd, 'rho': rho,
                                            'P_on': po, 'loss_off': Lo, 'risk_gate': rg, 'risk_always_on': ra})
    json.dump(res, open(out, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
