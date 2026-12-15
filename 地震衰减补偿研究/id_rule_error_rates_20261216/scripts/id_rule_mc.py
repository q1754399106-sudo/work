"""Monte Carlo check of the ID-Rule v1.0 analytic misjudgement rates.

Faithful numpy port of uq_rtm_p3_rev_20261209/scripts/p3_rev_utils.m:
  unclamped_invq_ols_huber (OLS slope, 12-step Huber-IRLS, eta = -beta/K, q bounds 30/600)
  eval_id_rule            (delete-one jackknife SE, t_{B-1,0.975}, C1-C4)
  eval_id_rule_from_blocks (RMS pooling over blocks, PSAE anchor fit, refit PSAE inside jackknife)
Block spectra are simulated; see PLAN_ZH.md for the design and the pre-registered checks.

Usage: python -I id_rule_mc.py <mode> <seed> <out_json>
  mode = pilot | main | bias
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit('\\', 1)[0] if '\\' in __file__ else __file__.rsplit('/', 1)[0])
import id_rule_theory as T  # noqa: E402

DF = 0.25
B = 8
CONFIGS = {
    # name: q_fit band, psae band, K (from rev_a1_strict_cv_and_id.json full_window_unclamped.K_s)
    'volve_like': {'q_fit': (6.0, 23.0), 'psae': (6.0, 22.0), 'K': 3.9966573165908703},
    'viking_like': {'q_fit': (10.0, 34.0), 'psae': (10.0, 32.0), 'K': 3.2221434860667175},
}
AR_PHI = 0.6        # AR(1) correlation of log-spectral noise along frequency (df = 0.25 Hz)
WAVELET_SLOPE = -0.05  # ln W(f) = WAVELET_SLOPE * f (linear, so PSAE removes it exactly)


def freq_grid(cfg):
    lo = min(cfg['q_fit'][0], cfg['psae'][0])
    hi = max(cfg['q_fit'][1], cfg['psae'][1])
    m = int(round((hi - lo) / DF)) + 1
    return lo + DF * np.arange(m)


def ar1_noise(rng, shape):
    """Unit-variance AR(1) along the last axis."""
    z = rng.standard_normal(shape)
    out = np.empty(shape)
    out[..., 0] = z[..., 0]
    a = math.sqrt(1.0 - AR_PHI ** 2)
    for k in range(1, shape[-1]):
        out[..., k] = AR_PHI * out[..., k - 1] + a * z[..., k]
    return out


def block_noise(rng, R, F, sigma, rho):
    common = ar1_noise(rng, (R, 1, F))
    indiv = ar1_noise(rng, (R, B, F))
    return sigma * (math.sqrt(rho) * common + math.sqrt(1.0 - rho) * indiv)


def ols_slope(x, Y):
    """Slope of each row of Y (..., n) against x (n,)."""
    xc = x - x.mean()
    return (Y - Y.mean(axis=-1, keepdims=True)) @ xc / np.sum(xc ** 2)


def huber_slope(x, Y):
    """12-step Huber-IRLS, verbatim logic of p3_rev_utils.m L92-L103 (vectorised over rows)."""
    b = ols_slope(x, Y)
    w = np.ones_like(Y)
    for _ in range(12):
        sw = w.sum(axis=-1)
        mx = (w * x).sum(axis=-1) / sw
        my = (w * Y).sum(axis=-1) / sw
        num = (w * (x - mx[..., None]) * (Y - my[..., None])).sum(axis=-1)
        den = np.maximum((w * (x - mx[..., None]) ** 2).sum(axis=-1), 1e-30)
        b = num / den
        a = my - b * mx
        r = Y - (a[..., None] + b[..., None] * x)
        med = np.median(r, axis=-1, keepdims=True)
        mad = np.maximum(1.4826 * np.median(np.abs(r - med), axis=-1), 1e-6)
        w = np.minimum(1.0, (1.345 * mad[..., None]) / np.maximum(np.abs(r), 1e-12))
    return b


def simulate(rng, cfg, R, eta, dbc, sigma, rho):
    """Return dict of per-replicate arrays: eta_full, beta_ols, beta_huber, jack (R,B)."""
    f = freq_grid(cfg)
    F = f.size
    K = cfg['K']
    dt = K / math.pi
    lnW = WAVELET_SLOPE * f
    ln_anc = lnW[None, None, :] + block_noise(rng, R, F, sigma, rho)
    ln_res = (lnW - math.pi * dt * eta * f + dbc * np.log(f))[None, None, :] + block_noise(rng, R, F, sigma, rho)
    s2_anc = np.exp(2.0 * ln_anc)
    s2_res = np.exp(2.0 * ln_res)
    mp = (f >= cfg['psae'][0] - 1e-9) & (f <= cfg['psae'][1] + 1e-9)
    mq = (f >= cfg['q_fit'][0] - 1e-9) & (f <= cfg['q_fit'][1] + 1e-9)

    def estimate(sum_anc, sum_res, nb):
        la = 0.5 * np.log(np.maximum(sum_anc / nb, 1e-300))
        lr = 0.5 * np.log(np.maximum(sum_res / nb, 1e-300))
        b_anc = ols_slope(f[mp], la[..., mp])
        y = lr[..., mq] - b_anc[..., None] * f[mq]  # ln(w_psae * S_res); constant f_mid term irrelevant to slope
        return y

    tot_a = s2_anc.sum(axis=1)
    tot_r = s2_res.sum(axis=1)
    y_full = estimate(tot_a, tot_r, B)
    fq = f[mq]
    beta = ols_slope(fq, y_full)
    beta_h = huber_slope(fq, y_full)
    jack = np.empty((R, B))
    for j in range(B):
        yj = estimate(tot_a - s2_anc[:, j, :], tot_r - s2_res[:, j, :], B - 1)
        jack[:, j] = -ols_slope(fq, yj) / K
    return {'eta_full': -beta / K, 'beta_ols': beta, 'beta_huber': beta_h, 'jack': jack}


def rule(sim):
    jack = sim['jack']
    jm = jack.mean(axis=1)
    jse = np.sqrt((B - 1.0) / B * ((jack - jm[:, None]) ** 2).sum(axis=1))
    ts = T.t975(B - 1)
    c1 = sim['beta_ols'] < 0
    c2 = (sim['eta_full'] > T.L_DEFAULT) & (sim['eta_full'] < T.U_DEFAULT)
    c3 = (jm - ts * jse) > 0
    c4 = sim['beta_huber'] < 0
    on = c1 & c2 & c3 & c4
    return {'on': on, 'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4, 'jm': jm, 'jse': jse}


SIGMAS = [0.15, 0.30, 0.60]
RHOS = [0.0, 0.2]
ETAS_1000 = [0.0, 2.0, 4.0, 8.0]
DBCS = [-0.15, -0.05, 0.0, 0.10]


def run_pilot(seed, R=20000):
    """eta = dbc = 0: calibrate tau = sd(eta_hat) and c_eff = tau / rms(jk_se) per (config, sigma, rho)."""
    rng = np.random.default_rng(seed)
    out = []
    for name, cfg in CONFIGS.items():
        for sg in SIGMAS:
            for rho in RHOS:
                sim = simulate(rng, cfg, R, 0.0, 0.0, sg, rho)
                r = rule(sim)
                tau = float(np.std(sim['eta_full'], ddof=1))
                rms_se = float(np.sqrt(np.mean(r['jse'] ** 2)))
                out.append({'config': name, 'sigma': sg, 'rho': rho, 'R': R, 'tau': tau,
                            'tau_1000': 1e3 * tau, 'rms_jk_se_1000': 1e3 * rms_se,
                            'c_eff': tau / rms_se, 'c_theory': T.c_factor(rho),
                            'mean_eta_hat_1000': 1e3 * float(np.mean(sim['eta_full'])),
                            'p_on_mc': float(r['on'].mean())})
    return out


def run_bias(seed):
    """Near noise-free (sigma = 1e-4) colour-bias check against the analytic formula."""
    rng = np.random.default_rng(seed)
    out = []
    for name, cfg in CONFIGS.items():
        for dbc in [-1.0, -0.5, -0.15, 0.1, 0.5, 1.0]:
            sim = simulate(rng, cfg, 200, 0.0, dbc, 1e-4, 0.0)
            mc = 1e3 * float(np.mean(sim['eta_full']))
            th = 1e3 * T.colour_bias(dbc, 0.0, cfg['q_fit'], cfg['psae'], cfg['K'])
            out.append({'config': name, 'dbc': dbc, 'bias_mc_1000': mc, 'bias_theory_1000': th,
                        'abs_diff_1000': abs(mc - th)})
    return out


def run_main(seed, pilot, R=4000):
    rng = np.random.default_rng(seed)
    cal = {(p['config'], p['sigma'], p['rho']): p for p in pilot}
    out = []
    for name, cfg in CONFIGS.items():
        for sg in SIGMAS:
            for rho in RHOS:
                p = cal[(name, sg, rho)]
                tau = p['tau']
                rho_eff = (p['c_eff'] ** 2 - 1.0) / (p['c_eff'] ** 2 + B - 1.0)  # invert c^2 = (1+(B-1)rho)/(1-rho)
                rho_eff = min(max(rho_eff, 0.0), 0.95)
                for e1000 in ETAS_1000:
                    for dbc in DBCS:
                        eta = e1000 / 1e3
                        sim = simulate(rng, cfg, R, eta, dbc, sg, rho)
                        r = rule(sim)
                        delta = T.colour_bias(dbc, 0.0, cfg['q_fit'], cfg['psae'], cfg['K'])
                        pa = T.p_on(eta, delta, tau, rho_eff)
                        pm = float(r['on'].mean())
                        se = math.sqrt(max(pm * (1 - pm), 1e-12) / R)
                        c3_only = r['c2'] & r['c3']
                        out.append({'config': name, 'sigma': sg, 'rho': rho, 'rho_eff': rho_eff,
                                    'tau_1000': 1e3 * tau, 'eta_1000': e1000, 'dbc': dbc,
                                    'delta_1000': 1e3 * delta, 'R': R,
                                    'p_on_mc': pm, 'mc_se': se, 'p_on_analytic': pa,
                                    'abs_diff': abs(pm - pa),
                                    'frac_c1_or_c4_binding': float((c3_only & ~(r['c1'] & r['c4'])).mean()),
                                    'mean_eta_hat_1000': 1e3 * float(np.mean(sim['eta_full']))})
    return out


def main():
    mode, seed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    t0 = time.time()
    if mode == 'pilot':
        res = {'mode': mode, 'seed': seed, 'cells': run_pilot(seed)}
    elif mode == 'bias':
        res = {'mode': mode, 'seed': seed, 'cells': run_bias(seed)}
    elif mode == 'main':
        pilot_path = sys.argv[4]
        pilot = json.load(open(pilot_path, encoding='utf-8'))['cells']
        res = {'mode': mode, 'seed': seed, 'pilot_file': pilot_path.replace('\\', '/').rsplit('/', 1)[-1],
               'cells': run_main(seed, pilot)}
    else:
        raise SystemExit('unknown mode')
    res['elapsed_s'] = time.time() - t0
    res['numpy'] = np.__version__
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
