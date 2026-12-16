"""Render every table of the report from the raw JSONs and audit the report.

  python -I render_and_audit.py render   # RESULTS_TEMPLATE_ZH.md -> RESULTS_ZH.md ; all long tables -> TABLES_ZH.md
  python -I render_and_audit.py audit    # exit 0 only if every check passes
Audit: frozen hashes; verdicts recomputed from JSON equal results/verdict.json; every JSON row and every column is in a
table (zero omission); tables verbatim in the files; verdict wording; every number in results/claims.json is in the report.
"""
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import judge  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: os.path.join(ROOT, p)  # noqa: E731
SEEDS = ['main_a', 'main_b']
EXTRA = [('dev', 'results/wave_dev.json', '开发种子 1，非确认'), ('leak', 'results/leak_dev.json', '开发种子 1，去掉 950 m 以上反射率，描述性')]
LISTS = [('anchor', '锚点窗衰减（门控前，均衡用）'), ('transfer', '图像传递函数：谱倾斜、平均对数振幅、色散相位系数'),
         ('loss', '最终图像归一化损失'), ('breakeven', '损益平衡点 η̂'), ('colour', '颜色差引起的 η̂ 偏移与图像附加倾斜'),
         ('attenuation_response', 'η̂ 对真实衰减的响应'), ('decisions', '按实测 η̂ 开或关的损失'), ('moments', '生产三阶矩求值误差')]


def load(p):
    return json.load(open(R(p), encoding='utf-8'))


def cell(v):
    if v is None:
        return '—'
    if isinstance(v, bool):
        return '是' if v else '否'
    if isinstance(v, float):
        if math.isnan(v):
            return 'NaN'
        return '0' if v == 0 else ('%.4g' % v if abs(v) < 1e4 else '%.3e' % v)
    if isinstance(v, list):
        return '–'.join(cell(x) for x in v)
    return str(v).replace('|', '\\|')


def table(rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    t = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    t += ['| ' + ' | '.join(cell(r.get(k)) for k in keys) + ' |' for r in rows]
    return '\n'.join(t)


def rng(v, f='%.3f'):
    return (f + ' – ' + f) % (min(v), max(v)) if v else '—'


def key_tables(D, X, F):
    """Short tables for the report, every number computed from the JSONs."""
    lab = [(s, D[s]) for s in SEEDS] + [(n + '（' + t + '）', X[n]) for n, _, t in EXTRA]
    t = {}
    t['key_response'] = table([dict({'数据': n, '窗口': w}, **{
        '%s·%s' % (kn, rd): rng([x['response_ratio'] for x in d[k] if x['window'] == w and x['reading'] == rd])
        for k, kn in (('attenuation_response', '衰减'), ('colour', '颜色')) for rd in ('mono', 'loc')})
        for n, d in lab for w in ('res1', 'res2')])
    z = []
    for n, d in lab:
        for w in ('res1', 'res2'):
            row = {'数据': n, '窗口': w}
            for rd in ('mono', 'loc'):
                for e in (0, 4, 10):
                    q = {x['eta_hat_1000'] for x in d['decisions'] if x['window'] == w and x['reading'] == rd and x['dbc'] == 0 and x['eta_1000'] == e}
                    assert len(q) == 1
                    row['%s，真值 %d' % (rd, e)] = '%.2f' % q.pop()
            z.append(row)
    t['key_abs'] = table(z)
    t['key_breakeven'] = table([dict({'种子': s}, **x, ratio=x['breakeven_meas_1000'] / x['breakeven_pred_1000']) for s in SEEDS for x in D[s]['breakeven']])
    t['key_loss'] = table([{'种子': s, '窗口': w, '算子': o, '行数': len(q), '预测 ≥ 0.05 的行数': len(h), '实测÷预测（预测 ≥ 0.05）': rng(h),
                            '最大绝对差': '%.3f' % max(abs(x['L_meas'] - x['L_pred_pixel']) for x in q)}
                           for s in SEEDS for w in ('res1', 'res2') for o in ('ideal', 'W1b20', 'UQWSym20')
                           for q in [[x for x in D[s]['loss'] if x['window'] == w and x['op'] == o]]
                           for h in [[x['L_meas'] / x['L_pred_pixel'] for x in q if x['L_pred_pixel'] >= 0.05]]])
    t['key_tilt'] = table([{'种子': s, '窗口': w, '读法': rd, '行数': len(q), '倾斜 实测÷预测': rng(q), '在 [0.85, 1.15] 内': '%d/%d' % (sum(.85 <= v <= 1.15 for v in q), len(q))}
                           for s in SEEDS for w in ('res1', 'res2') for rd in ('mono', 'loc')
                           for q in [[x['tilt_' + rd] / x['tilt_pred'] for x in D[s]['transfer'] if x['window'] == w and x['eta_1000'] == 0 and x['eta_hat_1000'] > 0]]])
    ph = lambda s, w, rd, c: [x['phase_coef_' + rd] / x['phase_coef_pred_s'] for x in D[s]['transfer'] if x['window'] == w and c(x)]  # noqa: E731
    t['key_phase'] = table([{'种子': s, '窗口': w, '读法': rd, '只有算子（η = 0）：实测÷预测': rng(ph(s, w, rd, lambda x: x['eta_1000'] == 0 and x['eta_hat_1000'] > 0)),
                             '只有真实衰减（η̂ = 0）：实测÷预测': rng(ph(s, w, rd, lambda x: x['eta_1000'] > 0 and x['eta_hat_1000'] == 0)),
                             '全部行最大绝对差 (ms)': '%.2f' % max(1e3 * abs(x['phase_coef_' + rd] - x['phase_coef_pred_s']) for x in D[s]['transfer'] if x['window'] == w)}
                            for s in SEEDS for w in ('res1', 'res2') for rd in ('mono', 'loc')])
    PJ = load('results/posthoc_j1.json')
    t['key_posthoc_real'] = table(PJ['real'])
    t['key_posthoc_surrogate'] = table(PJ['surrogate'])
    fw = []
    for w in dict.fromkeys(x['window'] for x in F['windows']):
        q = [x for x in F['windows'] if x['window'] == w]
        r = {'窗口': w, '判定': q[0]['status_v1'], 'η̂ (1000/Q)': '%.2f' % q[0]['eta_hat_1000'], 'jk_se': '%.2f' % q[0]['jk_se_1000']}
        for k, name, f in (('break_ratio', '平衡点 η\\*/η̂', '%.3f'), ('Q_break', '真实 Q 须低于', '%.0f'), ('conf_benefit_rho0', '有益置信度 ρ=0', '%.3f'),
                           ('conf_benefit_rho02', '有益置信度 ρ=0.2', '%.3f'), ('dbc_turns_harmful', '使“开”变有害的 Δβ_c', '%.3f')):
            v = [x[k] for x in q if x.get(k) is not None]
            r[name] = rng(v, f)
        fw.append(r)
    t['key_field'] = table(fw)
    kr = []
    for e in sorted({x['eta_1000'] for x in F['risk']}):
        for sd in sorted({x['dbc_sd'] for x in F['risk']}):
            q = [x for x in F['risk'] if x['eta_1000'] == e and x['dbc_sd'] == sd]
            kr.append({'真实 1000/Q': '%.2f' % e, '颜色先验标准差': sd, '门控优于始终关': '%d/%d' % (sum(x['risk_gate'] < x['loss_off'] for x in q), len(q)),
                       '门控优于始终开': '%d/%d' % (sum(x['risk_gate'] < x['risk_always_on'] for x in q), len(q)),
                       '始终关损失': rng([x['loss_off'] for x in q]), '门控期望损失': rng([x['risk_gate'] for x in q]),
                       '始终开期望损失': rng([x['risk_always_on'] for x in q])})
    t['key_risk'] = table(kr)
    return t


def build():
    X = {n: load(p) for n, p, _ in EXTRA}
    D = {s: load('results/wave_%s.json' % s) for s in SEEDS}
    F = load('results/field_bridge.json')
    tabs = {}
    for s in SEEDS:
        for k, _ in LISTS:
            tabs['%s_%s' % (k, s)] = table(D[s][k])
    tabs['field_windows'] = table(F['windows'])
    tabs['field_risk'] = table(F['risk'])
    for n, _, _ in EXTRA:
        for k, _ in LISTS:
            tabs['%s_%s' % (k, n)] = table(X[n][k])
    tabs.update(key_tables(D, X, F))
    V = judge(D)
    tabs['verdict'] = table([{'判据': k, '结果': 'PASS' if v['pass'] else 'FAIL', '内容': v['text'], '最不利值': v['worst'],
                              '门槛': v['limit'], '满足/总数': '%d/%d' % (v['n_ok'], v['n'])} for k, v in V.items()])
    return D, F, V, tabs


def render():
    D, F, V, tabs = build()
    json.dump(V, open(R('results/verdict.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    app = ['# 全量结果表', '', '由 `scripts/render_and_audit.py` 从 `results/*.json` 直接导出，未删任何行列。列名为 JSON 键名：'
           '`_1000` 表示 1000/Q 单位；`mono` 为逐频图像读谱（生产 ID-Rule 的读法），`loc` 为频率求和后按深度加窗读谱；'
           '`L_` 为归一化图像损失；`meas` 为波动方程实测，`pred` 为理论预测。', '']
    for s in SEEDS:
        app += ['## %s（种子 %d，%d 个频点）' % (s, D[s]['seed'], D[s]['n_freq']), '']
        for k, title in LISTS:
            app += ['### %s：%s' % (s, title), '', tabs['%s_%s' % (k, s)], '']
    for n, _, t in EXTRA:
        for k, title in LISTS:
            app += ['### %s：%s（%s）' % (n, title, t), '', tabs['%s_%s' % (k, n)], '']
    app += ['## 实测窗口代入：逐窗平衡点', '', tabs['field_windows'], '', '## 实测窗口代入：门控期望损失', '', tabs['field_risk'], '']
    open(R('TABLES_ZH.md'), 'w', encoding='utf-8', newline='\n').write('\n'.join(app))
    txt = open(R('RESULTS_TEMPLATE_ZH.md'), encoding='utf-8').read()
    for k, t in tabs.items():
        txt = txt.replace('<!-- %s -->' % k, t)
    open(R('RESULTS_ZH.md'), 'w', encoding='utf-8', newline='\n').write(txt)
    print(json.dumps(V, ensure_ascii=False, indent=1))


def audit():
    errs = []
    for fn in ['PRE_RUN_HASHES.txt', 'PRE_RUN_HASHES_ADDENDUM.txt']:
        if not os.path.exists(R(fn)):
            continue
        for line in open(R(fn), encoding='utf-8'):
            if line.startswith('#') or not line.strip():
                continue
            h, p = line.split()
            if hashlib.sha256(open(R(p.lstrip('*')), 'rb').read()).hexdigest() != h:
                errs.append('hash mismatch: ' + p)
    D, F, V, tabs = build()
    if json.loads(json.dumps(V)) != load('results/verdict.json'):
        errs.append('verdict.json differs from recomputation')
    rep, app = open(R('RESULTS_ZH.md'), encoding='utf-8').read(), open(R('TABLES_ZH.md'), encoding='utf-8').read()
    for k, t in tabs.items():
        if t not in (rep if k == 'verdict' or k.startswith('key_') else app):
            errs.append('table not verbatim: ' + k)
    for s in SEEDS:
        for k, _ in LISTS:
            rows, t = D[s][k], tabs['%s_%s' % (k, s)].split('\n')
            if len(t) - 2 != len(rows) or any((' %s ' % c) not in t[0] for r in rows for c in r):
                errs.append('row/column omission: %s %s' % (k, s))
    for k, v in V.items():
        if '%s %s' % (k, 'PASS' if v['pass'] else 'FAIL') not in rep:
            errs.append('verdict wording missing: ' + k)
    if '<!--' in rep:
        errs.append('unrendered placeholder left')
    for name, claim in load('results/claims.json').items():
        if claim not in rep:
            errs.append('claim not found: %s = %s' % (name, claim))
    print('AUDIT_ERRORS=%d' % len(errs))
    for e in errs:
        print('  ' + e)
    return 1 if errs else 0


if __name__ == '__main__':
    if sys.argv[1] == 'render':
        render()
    else:
        sys.exit(audit())
