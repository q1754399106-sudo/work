"""Plug the six P3-revision field windows into the analytic ID-Rule error rates (no new field computation).

Usage: python -I apply_field_windows.py <rev_a1_strict_cv_and_id.json> <rev_b_viking_wc_prospective.json> <out_json>
Inputs are the frozen JSONs of uq_rtm_p3_rev_20261209/results/ (their SHA-256 are written to the output).
"""
import hashlib
import json
import sys

sys.path.insert(0, __file__.rsplit('\\', 1)[0] if '\\' in __file__ else __file__.rsplit('/', 1)[0])
import id_rule_theory as T  # noqa: E402

PRIOR_SDS = [0.3, 0.6, 1.0]
RHO_SENS = 0.2


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def window_rows(a1, b):
    rows = []
    for tag, v in a1['p3_lines'].items():
        rows.append((tag, v['q_fit_hz'], v['psae_fit_hz'], v['full_window_unclamped'],
                     v['full_window_id_rule_strict_jk_psae'], 'rev_a1.p3_lines.' + tag))
    for tag, v in a1['volve5081_id_summary'].items():
        rows.append((tag, v['q_fit_hz'], v['psae_fit_hz'], v['full_window_unclamped'],
                     v['full_window_id_rule_strict_jk_psae'], 'rev_a1.volve5081_id_summary.' + tag))
    # viking_wc: q_fit 10-34 Hz (nf_fit = 97 at 0.25 Hz); PSAE band not stored in the JSON -> Viking setting 10-32 Hz assumed
    rows.append(('viking_wc', [10, 34], [10, 32], b['full_window_unclamped'],
                 b['full_window_id_rule_v1_strict_jk_psae'], 'rev_b (psae band assumed 10-32 Hz)'))
    return rows


def main():
    p_a1, p_b, out = sys.argv[1], sys.argv[2], sys.argv[3]
    a1 = json.load(open(p_a1, encoding='utf-8'))
    b = json.load(open(p_b, encoding='utf-8'))
    res = {'inputs': {'rev_a1_strict_cv_and_id.json': sha(p_a1), 'rev_b_viking_wc_prospective.json': sha(p_b)},
           'prior_sds': PRIOR_SDS, 'rho_sensitivity': RHO_SENS, 'windows': []}
    for tag, qb, pb, fw, dec, src in window_rows(a1, b):
        K = fw['K_s']
        gq = T.ols_slope_lnf(qb[0], qb[1])
        gp = T.ols_slope_lnf(pb[0], pb[1])
        jk_mean = dec['jk_invq1000_mean'] / 1e3
        jk_se = dec['jk_invq1000_se'] / 1e3
        row = {
            'window': tag, 'source': src, 'q_fit_hz': qb, 'psae_fit_hz': pb, 'K_s': K,
            'dt_s': K / 3.141592653589793, 'g_q': gq, 'g_psae': gp,
            'status_v1': dec['status'], 'jk_invq1000_mean': 1e3 * jk_mean, 'jk_invq1000_se': 1e3 * jk_se,
            'bias_1000_per_unit_dbc': 1e3 * T.colour_bias(1.0, 0.0, qb, pb, K),
            'band_mismatch_bias_1000_per_unit_common_colour': 1e3 * T.colour_bias(1.0, 1.0, qb, pb, K),
            'critical_dbc_floor': T.critical_dbc(K, gq),
            'dbc_explaining_jk_mean': -K * jk_mean / gq,
            'tau_1000_rho0': 1e3 * jk_se,
            'tau_1000_rho02': 1e3 * jk_se * T.c_factor(RHO_SENS),
        }
        for rho, tau in [(0.0, jk_se), (RHO_SENS, jk_se * T.c_factor(RHO_SENS))]:
            key = 'rho0' if rho == 0.0 else 'rho02'
            row['p_on_eta0_white_' + key] = T.p_on(0.0, 0.0, tau, rho)
            row['eta80_1000_white_' + key] = 1e3 * T.mde(tau, rho, 0.8)
            for s in PRIOR_SDS:
                row['p_on_eta0_prior_sd%.1f_%s' % (s, key)] = T.p_on_prior(0.0, tau, 0.0, s, gq, K, rho)
        res['windows'].append(row)
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
