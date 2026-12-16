"""Pre-registered criteria J1-J7 (PLAN_ZH.md section 4), computed from results/wave_<seed>.json of every confirmation seed."""
import math

TIE = 0.2          # J4: rows whose predicted |L_on/L_off - 1| is below this are ties and are only listed
FLOOR = 0.01       # J2: absolute loss tolerance


def _c(text, limit, flags, worst):
    return {'pass': bool(flags) and all(flags), 'n_ok': int(sum(flags)), 'n': len(flags), 'text': text, 'limit': limit, 'worst': worst}


def judge(D):
    V = {}
    # J1: operator side (eta = 0 data, ideal operator): measured tilt / K*eta_hat, both readings
    r = [x['tilt_' + rd] / x['tilt_pred'] for s in D.values() for x in s['transfer']
         if x['eta_1000'] == 0 and x['eta_hat_1000'] > 0 for rd in ('mono', 'loc')]
    V['J1'] = _c('η = 0 时算子造成的图像谱倾斜等于 K·η̂', '比值在 [0.85, 1.15]', [0.85 <= v <= 1.15 for v in r],
                 '%.3f' % max(r, key=lambda v: abs(v - 1)))
    # J2: final-image loss, all colour-free rows
    rows = [x for s in D.values() for x in s['loss']]
    e = [abs(x['L_meas'] - x['L_pred_pixel']) / max(0.25 * x['L_pred_pixel'], FLOOR) for x in rows]
    V['J2'] = _c('无颜色差时最终图像损失与传递函数预测一致', '|差| ≤ max(0.25·预测, 0.01)', [v <= 1 for v in e], '%.3f × 门槛' % max(e))
    # J3: break-even
    r = [x['breakeven_meas_1000'] / x['breakeven_pred_1000'] for s in D.values() for x in s['breakeven']]
    V['J3'] = _c('损益平衡点 η̂ 与理论一致', '比值在 [0.85, 1.15]', [0.85 <= v <= 1.15 for v in r],
                 'NaN' if any(math.isnan(v) for v in r) else '%.3f' % max(r, key=lambda v: abs(v - 1)))
    # J4: which of ON / OFF is better, with the eta_hat measured from the image itself
    fl, n_tie = [], 0
    for s in D.values():
        for x in s['decisions']:
            if x['L_on_pred'] is None:
                continue
            if x['eta_1000'] > 0 and abs(x['L_on_pred'] / x['L_off_pred'] - 1) < TIE:
                n_tie += 1
                continue
            fl.append(x['on_better_meas'] == x['on_better_pred'])
    V['J4'] = _c('用图像自身估出的 η̂ 开或关，优劣方向与理论一致', '非平局行全部一致', fl, '平局 %d 行不计' % n_tie)
    # J5: depth-localised reading responds correctly to attenuation and colour
    r = {rd: [x['response_ratio'] for s in D.values() for k in ('attenuation_response', 'colour') for x in s[k] if x['reading'] == rd]
         for rd in ('mono', 'loc')}
    V['J5'] = _c('局部读法对衰减与颜色的响应接近 1', '响应比在 [0.80, 1.20]', [0.8 <= v <= 1.2 for v in r['loc']],
                 '%.3f' % max(r['loc'], key=lambda v: abs(v - 1)))
    # J6: single-frequency reading (production ID-Rule) is compressed
    V['J6'] = _c('逐频读法（生产 ID-Rule）的响应被压缩', '逐频响应比 ≤ 0.80', [v <= 0.8 for v in r['mono']], '%.3f' % max(r['mono']))
    # J7: production three-moment evaluation
    e = [x['rel_err_max_over_f'] for s in D.values() for x in s['moments']]
    V['J7'] = _c('生产三阶矩求值与逐炮精确求和一致', '最大相对误差 ≤ 0.01', [v <= 0.01 for v in e], '%.2e' % max(e))
    return V
