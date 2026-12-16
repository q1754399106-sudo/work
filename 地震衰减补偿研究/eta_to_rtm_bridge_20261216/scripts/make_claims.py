"""Numbers quoted in the prose of RESULTS_ZH.md, recomputed from the JSONs (audit fails if one is not in the report)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_and_audit as R  # noqa: E402

D, F, V, _ = R.build()
X = {n: R.load(p) for n, p, _ in R.EXTRA}
r3 = lambda v, f='%.3f': (f + '–' + f) % (min(v), max(v))  # noqa: E731
to = lambda v, f='%.3f': (f + ' 到 ' + f).replace('-', '-') % (min(v), max(v))  # noqa: E731
C = {}
tl = {rd: [x['tilt_' + rd] / x['tilt_pred'] for s in D.values() for x in s['transfer'] if x['eta_1000'] == 0 and x['eta_hat_1000'] > 0] for rd in ('mono', 'loc')}
ok = {rd: sum(.85 <= v <= 1.15 for v in tl[rd]) for rd in tl}
C['J count'] = '预登记核验 %d/7' % sum(v['pass'] for v in V.values())
C['J1 rows'] = '%d/%d 行在 [0.85, 1.15] 内' % (V['J1']['n_ok'], V['J1']['n'])
C['J1 mono'] = '%d/%d 行合格（%s）' % (ok['mono'], len(tl['mono']), r3(tl['mono']))
C['J1 loc'] = '`loc` 为 %d/%d（%s）' % (ok['loc'], len(tl['loc']), r3(tl['loc']))
assert max(tl['mono'] + tl['loc']) < 1
bad = {(n, x['window']) for n, s in D.items() for x in s['transfer'] if x['eta_1000'] == 0 and x['eta_hat_1000'] > 0 and not .85 <= x['tilt_loc'] / x['tilt_pred'] <= 1.15}
assert bad == {('main_b', 'res2')}
C['dev J1'] = '%.3f，离 0.85' % min(x['tilt_' + rd] / x['tilt_pred'] for rd in tl for x in X['dev']['transfer'] if x['eta_1000'] == 0 and x['eta_hat_1000'] > 0)
for nm, c in (('算子', lambda x: x['eta_1000'] == 0 and x['eta_hat_1000'] > 0), ('衰减', lambda x: x['eta_1000'] > 0 and x['eta_hat_1000'] == 0)):
    for rd in ('mono', 'loc'):
        C['phase %s %s' % (nm, rd)] = r3([x['phase_coef_' + rd] / x['phase_coef_pred_s'] for s in D.values() for x in s['transfer'] if c(x)])
ab = lambda S, rd, e: [x['eta_hat_1000'] for s in S for x in s['decisions'] if x['reading'] == rd and x['eta_1000'] == e and x['dbc'] == 0 and x['op'] == 'ideal']  # noqa: E731
S3 = list(D.values()) + [X['dev']]
C['abs loc'] = to(ab(S3, 'loc', 0), '%.2f').replace('-', '−')
C['abs mono'] = to(ab(S3, 'mono', 0), '%.2f')
C['abs mono 10'] = r3(ab(S3, 'mono', 10), '%.2f')
assert sum(v > 1000 / 600 for v in ab(S3, 'mono', 0)) == 4 and min(ab(S3, 'mono', 0)) > 0
ls = [x['L_meas'] / x['L_pred_pixel'] for s in D.values() for x in s['loss'] if x['L_pred_pixel'] >= .05]
C['loss'] = '%d 行，实测 ÷ 预测为 %s' % (len(ls), r3(ls))
C['loss rows'] = '%d/%d 行在门槛内' % (V['J2']['n_ok'], V['J2']['n'])
C['loss max'] = '%.3f 出现' % max(abs(x['L_meas'] - x['L_pred_pixel']) for s in D.values() for x in s['loss'])
be = {e: [x['breakeven_meas_1000'] / x['breakeven_pred_1000'] for s in D.values() for x in s['breakeven'] if x['eta_1000'] == e] for e in (4, 10)}
C['be all'] = '（比值 %s）' % r3(be[4] + be[10])
C['be4'] = '%d 行实测都比理论高 %.1f%%–%.1f%%' % (len(be[4]), 100 * (min(be[4]) - 1), 100 * (max(be[4]) - 1))
C['be10'] = '%d 行在 %s' % (len(be[10]), r3(be[10]))
C['J4'] = '%d/%d 行一致' % (V['J4']['n_ok'], V['J4']['n'])
dc = [x for s in D.values() for x in s['decisions']]
C['out of range'] = '%d 行 η̂ 超出' % sum(x['L_on_pred'] is None for x in dc)
ties = [x for x in dc if x['L_on_pred'] is not None and x['eta_1000'] > 0 and abs(x['L_on_pred'] / x['L_off_pred'] - 1) < .2]
C['ties'] = '%d 行因预测' % len(ties)
assert all(x['on_better_meas'] == x['on_better_pred'] for x in ties)
q = lambda S, k, rd, w=None: [x['response_ratio'] for s in S for x in s[k] if x['reading'] == rd and w in (None, x['window'])]  # noqa: E731
C['mono att'] = r3(q(D.values(), 'attenuation_response', 'mono'))
C['mono col'] = r3(q(D.values(), 'colour', 'mono'))
C['loc b res2'] = r3(q([D['main_b']], 'attenuation_response', 'loc', 'res2'))
C['leak mono'] = r3(q([X['leak']], 'attenuation_response', 'mono') + q([X['leak']], 'colour', 'mono'))
C['leak loc res1'] = r3(q([X['leak']], 'attenuation_response', 'loc', 'res1'))
P = R.load('results/posthoc_j1.json')
p = next(x for x in P['real'] if x['data'] == 'main_b' and x['window'] == 'res2' and abs(x['eta_hat_1000'] - 4) < 1e-6)
C['posthoc steps'] = '%.3f（短窗展宽）、%.3f（加 a 随深度变化）、%.3f（实际图像）' % (p['const'], p['pixel'], p['prod'])
g = next(x for x in P['surrogate'] if x['window'] == 'res2')
C['posthoc ci'] = '%.3f–%.3f 内' % (g['p2.5'], g['p97.5'])
C['posthoc frac'] = '%.2f%% 的样本超出' % (100 * g['frac_outside_J1'])
dd = [x['prod'] - x['pixel'] for x in P['real']]
C['posthoc diff'] = ('%d 行全部为负（%.3f 到 %.3f）' % (len(dd), min(dd), max(dd))).replace('-', '−')
on = [x for x in F['windows'] if x.get('break_ratio') is not None]
C['field be'] = '%s 倍' % r3([x['break_ratio'] for x in on])
C['field dbc'] = to([x['dbc_turns_harmful'] for x in on]).replace('-', '−')
C['field conf'] = r3([x['conf_benefit_rho02'] for x in on if x['window'] in ('volve5065', 'volve5081_4_25hz')])
cnt = lambda e, sd, k: sum(x['risk_gate'] < x[k] for x in F['risk'] if abs(x['eta_1000'] - e) < .01 and x['dbc_sd'] == sd)  # noqa: E731
assert [cnt(1000 / 300, s, 'loss_off') for s in (.3, .6, 1.)] == [0, 0, 0] and [cnt(1000 / 120, s, 'loss_off') for s in (.3, .6, 1.)] == [28, 0, 0]
assert all(cnt(0, s, 'loss_off') == 0 and cnt(0, s, 'risk_always_on') == 36 for s in (0., .3, .6, 1.))
assert cnt(1000 / 300, 0., 'risk_always_on') == cnt(1000 / 120, 0., 'risk_always_on') == 0
assert all(min(x['risk_gate'], x['risk_always_on']) > x['loss_off'] for x in F['risk'] if x['dbc_sd'] >= .6)
C['Q120'] = '28/36，标准差到 0.6'
json.dump(C, open(R.R('results/claims.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
for k, v in C.items():
    print(k, '=', v)
