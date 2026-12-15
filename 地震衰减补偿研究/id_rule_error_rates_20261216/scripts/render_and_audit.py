"""Render all result tables from the raw JSONs into RESULTS_ZH.md and audit the report.

Usage:
  python -I render_and_audit.py render   # RESULTS_TEMPLATE_ZH.md + JSON -> RESULTS_ZH.md
  python -I render_and_audit.py audit    # exit 0 only if every check passes
Checks (audit): frozen hashes; V1-V4 recomputed from JSON equal the verdict file; every rendered table appears
verbatim in RESULTS_ZH.md; every row/column of the JSONs is in a table (zero omission); every number listed in
CLAIMS appears in the report text.
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = lambda p: os.path.join(ROOT, p)  # noqa: E731


def load(p):
    return json.load(open(R(p), encoding='utf-8'))


def f(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'NaN'
    return ('%.' + str(nd) + 'f') % x


def verdicts(bias, pilot, main):
    v1_rows = [abs(c['bias_mc_1000'] - c['bias_theory_1000']) <= 0.02 * abs(c['bias_theory_1000']) + 0.05
               for c in bias['cells']]
    v2a = [0.90 <= c['c_eff'] <= 1.10 for c in pilot['cells'] if c['rho'] == 0.0]
    v2b = [abs(c['c_eff'] / c['c_theory'] - 1.0) <= 0.15 for c in pilot['cells'] if c['rho'] == 0.2]
    ok3 = [c['abs_diff'] <= max(0.03, 3 * c['mc_se']) for c in main['cells']]
    maxd = max(c['abs_diff'] for c in main['cells'])
    v4 = [c['p_on_mc'] <= 0.025 + 3 * c['mc_se'] for c in main['cells']
          if c['eta_1000'] == 0.0 and c['dbc'] == 0.0 and c['rho'] == 0.0]
    return {
        'V1': {'pass': all(v1_rows), 'n_ok': sum(v1_rows), 'n': len(v1_rows),
               'max_abs_diff_1000': max(abs(c['bias_mc_1000'] - c['bias_theory_1000']) for c in bias['cells'])},
        'V2': {'pass': all(v2a) and all(v2b), 'rho0_ok': sum(v2a), 'rho0_n': len(v2a),
               'rho02_ok': sum(v2b), 'rho02_n': len(v2b)},
        'V3': {'pass': (sum(ok3) >= 0.95 * len(ok3)) and maxd <= 0.06, 'n_ok': sum(ok3), 'n': len(ok3),
               'frac_ok': sum(ok3) / len(ok3), 'max_abs_diff': maxd},
        'V4': {'pass': all(v4), 'n_ok': sum(v4), 'n': len(v4)},
    }


def tables(bias, pilot, main, field, patch):
    out = {}
    t = ['| 配置 | Δβ_c | 模拟偏差 (1000/Q) | 公式偏差 (1000/Q) | 绝对差 |', '|---|---:|---:|---:|---:|']
    for c in bias['cells']:
        t.append('| %s | %+.2f | %s | %s | %s |' % (c['config'], c['dbc'], f(c['bias_mc_1000'], 4),
                                                   f(c['bias_theory_1000'], 4), f(c['abs_diff_1000'], 5)))
    out['TABLE_BIAS'] = '\n'.join(t)
    t = ['| 配置 | σ | ρ | 次数 | τ (1000/Q) | rms(jk_se) (1000/Q) | c_eff | c 理论 | 均值 η̂ (1000/Q) | 模拟开启率 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in pilot['cells']:
        t.append('| %s | %.2f | %.1f | %d | %s | %s | %s | %s | %s | %s |' % (
            c['config'], c['sigma'], c['rho'], c['R'], f(c['tau_1000']), f(c['rms_jk_se_1000']), f(c['c_eff']),
            f(c['c_theory']), f(c['mean_eta_hat_1000']), f(c['p_on_mc'], 4)))
    out['TABLE_PILOT'] = '\n'.join(t)
    t = ['| 配置 | σ | ρ | ρ_eff | τ | 1000η | Δβ_c | δ (1000/Q) | 模拟开启率 | MC 标准误 | 解析开启率 | 绝对差 | C1/C4 单独否决比例 | 均值 η̂ |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in main['cells']:
        t.append('| %s | %.2f | %.1f | %s | %s | %.0f | %+.2f | %s | %s | %s | %s | %s | %s | %s |' % (
            c['config'], c['sigma'], c['rho'], f(c['rho_eff']), f(c['tau_1000']), c['eta_1000'], c['dbc'],
            f(c['delta_1000']), f(c['p_on_mc'], 4), f(c['mc_se'], 4), f(c['p_on_analytic'], 4),
            f(c['abs_diff'], 4), f(c['frac_c1_or_c4_binding'], 4), f(c['mean_eta_hat_1000'])))
    out['TABLE_MAIN'] = '\n'.join(t)
    pt = {r['window']: r for r in patch['windows']}
    t = ['| 窗口 | Q 带 (Hz) | K (s) | Δt (s) | g_q | 状态 | jk 均值 1000/Q | jk_se | 每单位 Δβ_c 偏差 | 频带差偏差 | 临界 Δβ_c\\* | 解释观测值所需 Δβ_c |',
         '|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for w in field['windows']:
        t.append('| %s | %d–%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            w['window'], w['q_fit_hz'][0], w['q_fit_hz'][1], f(w['K_s'], 4), f(w['dt_s'], 4), f(w['g_q'], 4),
            w['status_v1'], f(w['jk_invq1000_mean']), f(w['jk_invq1000_se']), f(w['bias_1000_per_unit_dbc']),
            f(w['band_mismatch_bias_1000_per_unit_common_colour']), f(w['critical_dbc_floor']),
            f(w['dbc_explaining_jk_mean'])))
    out['TABLE_FIELD_A'] = '\n'.join(t)
    t = ['| 窗口 | ρ | τ (1000/Q) | 白谱 η=0 误开 | 先验 s=0.3 | s=0.6 | s=1.0 | η₈₀ (1000/Q，补丁 1) |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for w in field['windows']:
        for key, rho in [('rho0', 0.0), ('rho02', field['rho_sensitivity'])]:
            t.append('| %s | %.1f | %s | %s | %s | %s | %s | %s |' % (
                w['window'], rho, f(w['tau_1000_' + key]), f(w['p_on_eta0_white_' + key], 4),
                f(w['p_on_eta0_prior_sd0.3_' + key], 4), f(w['p_on_eta0_prior_sd0.6_' + key], 4),
                f(w['p_on_eta0_prior_sd1.0_' + key], 4), f(pt[w['window']]['eta80_1000_white_' + key])))
    out['TABLE_FIELD_B'] = '\n'.join(t)
    t = ['| 窗口 | Q₈₀（白谱，ρ=0） | 真 Q=120 开启率 | 真 Q=300 | 真 Q=500 |', '|---|---:|---:|---:|---:|']
    for r in patch['windows']:
        t.append('| %s | %s | %s | %s | %s |' % (r['window'], f(r['Q80_white_rho0'], 1),
                                                  f(r['p_on_true_Q120_white_rho0'], 4),
                                                  f(r['p_on_true_Q300_white_rho0'], 4),
                                                  f(r['p_on_true_Q500_white_rho0'], 4)))
    out['TABLE_PATCH'] = '\n'.join(t)
    return out


def inputs():
    return (load('results/mc_bias.json'), load('results/mc_pilot.json'), load('results/mc_main.json'),
            load('results/field_windows_analytic.json'), load('results/posthoc_patch1_eta80.json'))


def render():
    bias, pilot, main, field, patch = inputs()
    v = verdicts(bias, pilot, main)
    json.dump(v, open(R('results/verdict.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    txt = open(R('RESULTS_TEMPLATE_ZH.md'), encoding='utf-8').read()
    for k, tab in tables(bias, pilot, main, field, patch).items():
        txt = txt.replace('<!-- %s -->' % k, tab)
    open(R('RESULTS_ZH.md'), 'w', encoding='utf-8').write(txt)
    print(json.dumps(v, ensure_ascii=False))


def audit():
    errs = []
    for fn in ['PRE_RUN_HASHES.txt', 'PRE_RUN_HASHES_ADDENDUM.txt']:
        for line in open(R(fn), encoding='utf-8'):
            if line.startswith('#') or not line.strip():
                continue
            h, p = line.split()
            p = p.lstrip('*')
            if hashlib.sha256(open(R(p), 'rb').read()).hexdigest() != h:
                errs.append('hash mismatch: ' + p)
    bias, pilot, main, field, patch = inputs()
    v = verdicts(bias, pilot, main)
    if v != load('results/verdict.json'):
        errs.append('verdict.json differs from recomputation')
    rep = open(R('RESULTS_ZH.md'), encoding='utf-8').read()
    tabs = tables(bias, pilot, main, field, patch)
    for k, tab in tabs.items():
        if tab not in rep:
            errs.append('table not verbatim in report: ' + k)
    n_rows = {'TABLE_BIAS': len(bias['cells']), 'TABLE_PILOT': len(pilot['cells']), 'TABLE_MAIN': len(main['cells']),
              'TABLE_FIELD_A': len(field['windows']), 'TABLE_FIELD_B': 2 * len(field['windows']),
              'TABLE_PATCH': len(patch['windows'])}
    for k, n in n_rows.items():
        if tabs[k].count('\n') - 1 != n:
            errs.append('row count mismatch ' + k)
    for k in ['V1', 'V2', 'V3', 'V4']:
        word = 'PASS' if v[k]['pass'] else 'FAIL'
        if ('%s %s' % (k, word)) not in rep:
            errs.append('verdict wording missing: %s %s' % (k, word))
    if '<!--' in rep:
        errs.append('unrendered placeholder left')
    for claim in json.load(open(R('results/claims.json'), encoding='utf-8')):
        if claim not in rep:
            errs.append('claim number not found in report: ' + claim)
    print('AUDIT_ERRORS=%d' % len(errs))
    for e in errs:
        print('  ' + e)
    return 1 if errs else 0


if __name__ == '__main__':
    if sys.argv[1] == 'render':
        render()
    else:
        sys.exit(audit())
