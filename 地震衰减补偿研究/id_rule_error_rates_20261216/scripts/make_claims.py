"""List the numbers quoted in the prose of RESULTS_ZH.md, formatted from the raw JSONs (used by the audit).

Usage: python -I make_claims.py  -> results/claims.json (and prints key -> string)
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(p):
    return json.load(open(os.path.join(ROOT, p), encoding='utf-8'))


def f(x, nd):
    return ('%.' + str(nd) + 'f') % x


def main():
    pilot = load('results/mc_pilot.json')['cells']
    main_ = load('results/mc_main.json')['cells']
    field = load('results/field_windows_analytic.json')['windows']
    patch = {r['window']: r for r in load('results/posthoc_patch1_eta80.json')['windows']}
    v = load('results/verdict.json')
    c = {}
    c['v3_max'] = f(v['V3']['max_abs_diff'], 4)
    c['c1c4_max'] = f(max(x['frac_c1_or_c4_binding'] for x in main_), 4)
    p02 = [x['p_on_mc'] for x in pilot if x['rho'] == 0.2]
    c['pilot_rho02_min'], c['pilot_rho02_max'] = f(min(p02), 4), f(max(p02), 4)
    ce = [x['c_eff'] for x in pilot if x['rho'] == 0.2]
    c['ceff02_min'], c['ceff02_max'] = f(min(ce), 3), f(max(ce), 3)
    for x in main_:
        if x['eta_1000'] == 0 and x['rho'] == 0.0 and x['dbc'] == -0.15:
            c['m_eta0_dbcm015_%s_%.2f' % (x['config'], x['sigma'])] = f(x['p_on_mc'], 4)
    ce0 = [x['c_eff'] for x in pilot if x['rho'] == 0.0]
    c['ceff0_min'], c['ceff0_max'] = f(min(ce0), 3), f(max(ce0), 3)
    for d in (0.0, 0.1):
        vals = [x['p_on_mc'] for x in main_ if x['eta_1000'] == 2 and x['dbc'] == d]
        c['eta2_dbc%.1f_min' % d], c['eta2_dbc%.1f_max' % d] = f(min(vals), 4), f(max(vals), 4)
    q500 = [r['p_on_true_Q500_white_rho0'] for r in patch.values()]
    c['q500_min'], c['q500_max'] = f(min(q500), 4), f(max(q500), 4)
    for w in field:
        n = w['window']
        c['crit_' + n] = f(w['critical_dbc_floor'], 3)
        c['expl_' + n] = f(w['dbc_explaining_jk_mean'], 3)
        c['perunit_' + n] = f(w['bias_1000_per_unit_dbc'], 3)
        c['Q80_' + n] = f(patch[n]['Q80_white_rho0'], 1)
    for key in ['p_on_eta0_white_rho0', 'p_on_eta0_white_rho02', 'p_on_eta0_prior_sd0.3_rho0',
                'p_on_eta0_prior_sd1.0_rho0']:
        vals = [w[key] for w in field]
        c[key + '_min'], c[key + '_max'] = f(min(vals), 4), f(max(vals), 4)
    for k, s in c.items():
        print(k, s)
    json.dump(sorted(set(c.values())), open(os.path.join(ROOT, 'results/claims.json'), 'w', encoding='utf-8'),
              indent=1)


if __name__ == '__main__':
    main()
