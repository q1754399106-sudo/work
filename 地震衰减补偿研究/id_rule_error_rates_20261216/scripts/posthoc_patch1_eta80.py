"""POST-HOC PATCH 1 (not pre-registered): fix the eta80 bisection defect.

Defect in frozen id_rule_theory.mde: the bracket upper end hi = 0.05 exceeds the C2 ceiling U = 1/30, where
P_ON = 0, so the bracket check always failed and every eta80 came out NaN. P_ON(eta) rises from 0 and falls to 0
above U, so the bisection must stay below U. This patch searches on [0, 0.999*U] and leaves the frozen modules
untouched.

Usage: python -I posthoc_patch1_eta80.py <field_windows_analytic.json> <out_json>
"""
import json
import sys

sys.path.insert(0, __file__.rsplit('\\', 1)[0] if '\\' in __file__ else __file__.rsplit('/', 1)[0])
import id_rule_theory as T  # noqa: E402


def mde_fixed(tau, rho=0.0, power=0.8, delta=0.0):
    # patch 1 v2: near U the estimate exceeds 1/30 half of the time, so P_ON(0.999 U) ~ 0.5; bracket instead at
    # the grid argmax of P_ON on (0, U) and bisect on its left side.
    grid = [T.U_DEFAULT * k / 60.0 for k in range(1, 60)]
    vals = [T.p_on(g, delta, tau, rho, n=1000) for g in grid]
    hi = grid[max(range(len(grid)), key=lambda i: vals[i])]
    lo = 0.0
    if T.p_on(hi, delta, tau, rho) < power:
        return float('nan')
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if T.p_on(mid, delta, tau, rho) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    src, out = sys.argv[1], sys.argv[2]
    d = json.load(open(src, encoding='utf-8'))
    rows = []
    for w in d['windows']:
        rho_sens = d['rho_sensitivity']
        tau0 = w['tau_1000_rho0'] / 1e3
        tau2 = w['tau_1000_rho02'] / 1e3
        rows.append({'window': w['window'],
                     'eta80_1000_white_rho0': 1e3 * mde_fixed(tau0, 0.0),
                     'eta80_1000_white_rho02': 1e3 * mde_fixed(tau2, rho_sens),
                     'Q80_white_rho0': 1.0 / mde_fixed(tau0, 0.0),
                     'p_on_true_Q120_white_rho0': T.p_on(1 / 120, 0.0, tau0, 0.0),
                     'p_on_true_Q300_white_rho0': T.p_on(1 / 300, 0.0, tau0, 0.0),
                     'p_on_true_Q500_white_rho0': T.p_on(1 / 500, 0.0, tau0, 0.0)})
    json.dump({'label': 'POST_HOC_PATCH_1_NOT_PREREGISTERED', 'source': src.replace('\\', '/').rsplit('/', 1)[-1],
               'windows': rows}, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
