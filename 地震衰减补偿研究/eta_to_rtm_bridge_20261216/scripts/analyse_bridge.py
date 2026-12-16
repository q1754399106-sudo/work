"""Compare the wave-equation image measurements (wave_bridge.m) with the bridge theory.

Two spectral readings of the same images are reported side by side:
  mono : per-frequency image RMS / inner products inside a depth window (what the production ID-Rule uses);
  loc  : frequencies are summed first (the actual RTM image), the image is depth-windowed, and its spectrum is
         taken in two-way vertical time (so energy belonging to other depths is excluded).
Usage: python -I analyse_bridge.py <out_json> <stem1> [<stem2> ...]     (each stem has .json and .bin)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge_theory as BT  # noqa: E402

RES = ['res1', 'res2']


def load(stems):
    metas = [json.load(open(s + '.json', encoding='utf-8')) for s in stems]
    m = metas[0]
    nd, no, ne, npx = len(m['sets']), len(m['ops']), len(m['eta_hat']), m['n_pix']
    f_all, anc, res, mom = [], [], [[], []], []
    for s, me in zip(stems, metas):
        z = np.fromfile(s + '.bin', dtype=np.complex64)
        fs = np.atleast_1d(me['freqs'])
        per = nd * (npx[0] + no * ne * (npx[1] + npx[2]))
        z = z.reshape(len(fs), per)
        anc.append(z[:, :nd * npx[0]].reshape(len(fs), nd, npx[0]))
        r = z[:, nd * npx[0]:].reshape(len(fs), no, ne, nd * (npx[1] + npx[2]))
        res[0].append(r[..., :nd * npx[1]].reshape(len(fs), no, ne, nd, npx[1]))
        res[1].append(r[..., nd * npx[1]:].reshape(len(fs), no, ne, nd, npx[2]))
        mom.append(np.array(me['mom_err'], float).reshape(len(fs), 2, no - 1, 3))
        f_all.append(fs)
    f = np.concatenate(f_all)
    o = np.argsort(f)
    m['freqs'] = f[o]
    return m, np.concatenate(anc)[o], [np.concatenate(r)[o] for r in res], np.concatenate(mom)[o]


class Window:
    """Depth window with Hann-tapered two-way-time transform (v = 1800 + 0.5 z, vertical)."""

    def __init__(self, geo, f, sign):
        z, x = np.array(geo['z_m'], float), np.array(geo['x_m'], float)
        self.zs, self.xs = np.unique(z), np.unique(x)
        assert z.size == self.zs.size * self.xs.size and z[1] != z[0]
        t = 4.0 * np.log((1800 + 0.5 * self.zs) / 1800)
        h = 0.5 - 0.5 * np.cos(2 * np.pi * (t - t[0]) / (t[-1] - t[0]))
        dt = np.gradient(t)
        self.E = np.exp(-sign * 2j * np.pi * f[:, None] * t[None, :]) * (h * dt)[None, :]
        self.h2 = h

    def grid(self, M):
        """(..., npix) column-major pixels -> (..., nx, nz)."""
        return M.reshape(M.shape[:-1] + (self.xs.size, self.zs.size))

    def spec(self, I):
        """Broadband image (..., npix) -> local spectrum (..., nf, nx)."""
        return np.einsum('fz,...xz->...fx', self.E, self.grid(I))


def pixel_loss(mu, var, Q0, eta, eta_hat, freqs, op):
    """Pixelwise prediction: B_pix from mean and variance of a over shots (second-order), averaged over pixels."""
    a, va, tot, h = Q0 * mu, Q0 * Q0 * var, 0.0, 2e-3
    for f in freqs:
        g = lambda x: BT.H_op(np.maximum(x, 0) * eta_hat, f, op) * BT.decay(x * eta, f)  # noqa: E731,B023
        b0, bp, bm = g(a), g(a + h), g(a - h)
        tot += float(np.mean(np.abs(b0 + 0.5 * va * (bp - 2 * b0 + bm) / h ** 2 - 1.0) ** 2))
    return tot / len(freqs)


def lag4(eh, x):
    """Indices and cubic Lagrange weights for interpolation at x on the grid eh."""
    i = int(np.clip(np.searchsorted(eh, x) - 2, 0, len(eh) - 4))
    xs = eh[i:i + 4]
    return i, [float(np.prod([(x - xs[m]) / (xs[j] - xs[m]) for m in range(4) if m != j])) for j in range(4)]


def main():
    out_fn, stems = sys.argv[1], sys.argv[2:]
    D, anc, res, mom = load(stems)
    f = D['freqs']
    Q0 = D['geom']['Q0']
    eh = np.array(D['eta_hat'], float)
    sets = np.array(D['sets'], int)
    etas, dbcs, ops = np.array(D['eta_true'], float), np.array(D['dbcs'], float), D['ops']
    nd = len(sets)
    kf = 2 * f * np.log(f / BT.FREF)
    a_res = [Q0 * D['geom'][r]['ts_rel_wmed_s'] for r in RES]
    K = [math.pi * a for a in a_res]
    pix = [(np.array(D['geom'][r]['mu_s']), np.array(D['geom'][r]['var_s2'])) for r in RES]
    # the finite depth window smears the local spectrum near the band edges: 'loc' slopes use the interior band only
    BAND = {'mono': np.ones(len(f), bool), 'loc': (f >= 14.0) & (f <= 30.0)}
    sl = lambda y, rd: BT.ols_slope(f[BAND[rd]], np.asarray(y)[BAND[rd]])  # noqa: E731
    gb = {rd: BT.ols_slope(f[m], np.log(f[m])) for rd, m in BAND.items()}

    # common per-frequency weight: whiten the colour-free elastic reservoir image (identical for every data set)
    Wf = [1.0 / np.sqrt(np.mean(np.abs(r[:, 0, 0, 0]) ** 2, axis=1)) for r in res]
    # sign of the image phase exp(sign * i 2 pi f tau): decided on the reference image energy
    en = []
    for sg in (1, -1):
        w = Window(D['geom']['res1'], f, sg)
        en.append(float(np.sum(np.abs(w.spec(np.einsum('f,fp->p', Wf[0], res[0][:, 0, 0, 0]))) ** 2)))
    sign = 1 if en[0] > en[1] else -1
    wa = Window(D['geom']['anc'], f, sign)
    wr = [Window(D['geom'][r], f, sign) for r in RES]

    out = {'seed': D['seed'], 'leak_test': bool(D['leak_test']), 'n_freq': int(len(f)), 'g': gb, 'K_s': dict(zip(RES, K)),
           'a_s': dict(zip(RES, a_res)), 'clip_frac': {r: D['geom'][r]['clip_frac'] for r in RES},
           'tanc_ms': 1e3 * D['geom']['tanc_s'], 'phase_sign': sign, 'phase_energy_ratio': max(en) / min(en)}

    # anchor normalisation: complex factor c(f) of the gate-OFF anchor image relative to its elastic reference
    iref = [next(j for j, s in enumerate(sets) if s[0] == 1 and s[1] == sets[d][1]) for d in range(nd)]
    c = {'mono': np.ones((nd, len(f)), complex), 'loc': np.ones((nd, len(f)), complex)}
    wAn = 1.0 / np.sqrt(np.mean(np.abs(anc[:, 0]) ** 2, axis=1)) if not D['leak_test'] else np.ones(len(f))
    XA = [wa.spec(np.einsum('f,fp->p', wAn, anc[:, d])) for d in range(nd)]
    a_anc = Q0 * D['geom']['tanc_s']
    for d in range(nd):
        if D['leak_test']:                                # no anchor reflectivity: use the ray value
            c['mono'][d] = c['loc'][d] = np.array(
                [complex(BT.decay(a_anc * etas[sets[d][0] - 1], x)) for x in f])
            continue
        r_, m_ = anc[:, iref[d]], anc[:, d]
        c['mono'][d] = np.sum(np.conj(r_) * m_, axis=1) / np.sum(np.abs(r_) ** 2, axis=1)
        c['loc'][d] = np.sum(np.conj(XA[iref[d]]) * XA[d], axis=1) / np.sum(np.abs(XA[iref[d]]) ** 2, axis=1)
    out['anchor'] = [{'eta_1000': 1e3 * etas[sets[d][0] - 1], 'reading': rd, 'tilt_meas': sl(np.log(np.abs(c[rd][d])), rd),
                      'level_meas': float(np.mean(np.log(np.abs(c[rd][d])))),
                      'tilt_pred': -math.pi * a_anc * etas[sets[d][0] - 1],
                      'level_pred': float(-math.pi * a_anc * etas[sets[d][0] - 1] * f.mean())}
                     for d in range(nd) if sets[d][1] == 1 for rd in c]

    # localised spectra of every reservoir image (sum over f first), divided by the anchor factor per frequency
    XR, L_img = [], []
    for iw in range(2):
        no, ne = len(ops), len(eh)
        W = Wf[iw]
        # final real image error: anchor-normalised, frequency-summed, Hann-windowed
        Iref = [np.einsum('f,fp->p', W, res[iw][:, 0, 0, iref[d]]) for d in range(nd)]
        hh = np.tile(wr[iw].h2, wr[iw].xs.size)
        X = np.zeros((nd, no, ne, len(f), wr[iw].xs.size), complex)
        L = np.zeros((nd, no, ne))
        for d in range(nd):
            for io in range(no):
                for ih in range(ne):
                    M = res[iw][:, io, ih, d]
                    X[d, io, ih] = wr[iw].spec(np.einsum('f,fp->p', W, M))
                    I = np.einsum('f,fp->p', W / c['loc'][d], M)
                    L[d, io, ih] = np.sum((hh * (I.real - Iref[d].real)) ** 2) / np.sum((hh * Iref[d].real) ** 2)
        XR.append(X)
        L_img.append(L)

    def B_of(rd, iw, d, io, ih):
        if rd == 'mono':
            r_ = res[iw][:, 0, 0, iref[d]]
            b = np.sum(np.conj(r_) * res[iw][:, io, ih, d], axis=1) / np.sum(np.abs(r_) ** 2, axis=1)
        else:
            r_ = XR[iw][iref[d], 0, 0]
            b = np.sum(np.conj(r_) * XR[iw][d, io, ih], axis=1) / np.sum(np.abs(r_) ** 2, axis=1)
        return b / c[rd][d]

    # W1 amplitude tilt / W2 dispersive phase of the transfer function, ideal operator, colour-free sets
    rows = []
    for d, (ie, ic) in enumerate(sets):
        if ic != 1:
            continue
        for iw, r in enumerate(RES):
            for ih in range(len(eh)):
                dEta = eh[ih] - etas[ie - 1]
                row = {'window': r, 'eta_1000': 1e3 * etas[ie - 1], 'eta_hat_1000': 1e3 * eh[ih], 'tilt_pred': K[iw] * dEta,
                       'level_pred': K[iw] * dEta * float(f.mean()), 'phase_coef_pred_s': -a_res[iw] * dEta}
                for rd in ('mono', 'loc'):
                    b = B_of(rd, iw, d, 0, ih)
                    row.update({'tilt_' + rd: sl(np.log(np.abs(b)), rd), 'level_' + rd: float(np.mean(np.log(np.abs(b)))),
                                'phase_coef_' + rd: sign * BT.ols_slope(kf[BAND[rd]], np.unwrap(np.angle(b))[BAND[rd]])})
                rows.append(row)
    out['transfer'] = rows

    # W3 final-image loss, colour-free sets, and break-even eta_hat
    rows, be = [], []
    fine = np.linspace(eh[0], eh[-1], 2801)
    for d, (ie, ic) in enumerate(sets):
        if ic != 1:
            continue
        eta = etas[ie - 1]
        for iw, r in enumerate(RES):
            for io, op in enumerate(ops):
                Lm = L_img[iw][d, io]
                for ih in range(len(eh)):
                    rows.append({'window': r, 'eta_1000': 1e3 * eta, 'op': op, 'eta_hat_1000': 1e3 * eh[ih], 'L_meas': float(Lm[ih]),
                                 'L_pred_pixel': pixel_loss(*pix[iw], Q0, eta, eh[ih], f, op),
                                 'L_pred_scalar': float(BT.loss_band(a_res[iw], eta, eh[ih], f, op)[0])})
                if eta > 0:
                    y = np.array([sum(w * np.log(Lm[i + j]) for j, w in enumerate(ws)) for i, ws in (lag4(eh, x) for x in fine)])
                    ok = np.where((fine > eta) & (y > math.log(Lm[0])))[0]
                    m = float(fine[ok[0]]) if len(ok) else float('nan')
                    be.append({'window': r, 'eta_1000': 1e3 * eta, 'op': op, 'breakeven_meas_1000': 1e3 * m,
                               'breakeven_pred_1000': 1e3 * BT.breakeven_eta_hat(a_res[iw], eta, f, op),
                               'small_error_2eta_1000': 2e3 * eta})
    out['loss'] = rows
    out['breakeven'] = be

    # W4 spectral-ratio eta_hat (production RMS on mono images, and the depth-localised reading), colour response, decisions
    est = {'mono': np.zeros((nd, 2)), 'loc': np.zeros((nd, 2))}
    for d in range(nd):
        sa = {'mono': np.sqrt(np.mean(anc[:, d].real ** 2, axis=1)), 'loc': np.sqrt(np.mean(np.abs(XA[d]) ** 2, axis=1)) / wAn}
        for iw in range(2):
            sr = {'mono': np.sqrt(np.mean(res[iw][:, 0, 0, d].real ** 2, axis=1)),
                  'loc': np.sqrt(np.mean(np.abs(XR[iw][d, 0, 0]) ** 2, axis=1)) / Wf[iw]}
            for rd in est:
                est[rd][d, iw] = -(sl(np.log(sr[rd]), rd) - (0.0 if D['leak_test'] else sl(np.log(sa[rd]), rd))) / K[iw]
    col, att, dec = [], [], []
    for d, (ie, ic) in enumerate(sets):
        id0 = next(j for j, s in enumerate(sets) if s[0] == ie and s[1] == 1)
        idc = next(j for j, s in enumerate(sets) if s[0] == 1 and s[1] == ic)
        eta = etas[ie - 1]
        for iw, r in enumerate(RES):
            tilt_per_eta = np.polyfit(eh, [sl(np.log(np.abs(B_of('loc', iw, d, 0, ih))), 'loc') for ih in range(len(eh))], 1)[0]
            for rd in est:
                sh = est[rd][d, iw] - est[rd][id0, iw]
                if ic != 1:
                    col.append({'window': r, 'eta_1000': 1e3 * eta, 'dbc': float(dbcs[ic - 1]), 'reading': rd,
                                'eta_hat_shift_meas_1000': 1e3 * sh, 'eta_hat_shift_pred_1000': -1e3 * gb[rd] * dbcs[ic - 1] / K[iw],
                                'response_ratio': float(sh / (-gb[rd] * dbcs[ic - 1] / K[iw])),
                                'image_tilt_shift_meas': float(tilt_per_eta * sh), 'image_tilt_shift_pred': float(-gb[rd] * dbcs[ic - 1])})
                if ie != 1:
                    extra = a_anc * math.pi / K[iw] * eta if D['leak_test'] else 0.0
                    att.append({'window': r, 'eta_1000': 1e3 * eta, 'dbc': float(dbcs[ic - 1]), 'reading': rd,
                                'eta_hat_response_1000': 1e3 * (est[rd][d, iw] - est[rd][idc, iw] - extra),
                                'response_ratio': float((est[rd][d, iw] - est[rd][idc, iw] - extra) / eta)})
                h = est[rd][d, iw]
                on = bool(BT.L_FLOOR < h < BT.U_CEIL)
                for io, op in enumerate(ops):
                    Lm = L_img[iw][d, io]
                    row = {'window': r, 'eta_1000': 1e3 * eta, 'dbc': float(dbcs[ic - 1]), 'reading': rd, 'op': op,
                           'eta_hat_1000': 1e3 * h, 'in_C2_range': on, 'L_off_meas': float(Lm[0]),
                           'L_off_pred': float(BT.loss_band(a_res[iw], eta, 0.0, f, op, dbc=float(dbcs[ic - 1]))[0]),
                           'L_on_meas': None, 'L_on_pred': None, 'on_better_meas': None, 'on_better_pred': None}
                    if on and h <= eh[-1]:
                        i, ws = lag4(eh, h)
                        row['L_on_meas'] = float(sum(w * Lm[i + j] for j, w in enumerate(ws)))
                        row['L_on_pred'] = float(BT.loss_band(a_res[iw], eta, h, f, op, dbc=float(dbcs[ic - 1]))[0])
                        row['on_better_meas'] = row['L_on_meas'] < row['L_off_meas']
                        row['on_better_pred'] = row['L_on_pred'] < row['L_off_pred']
                    dec.append(row)
    out['colour'] = col
    out['attenuation_response'] = att
    out['decisions'] = dec
    out['moments'] = [{'window': RES[a], 'op': ops[b + 1], 'eta_hat_1000': [4, 12, 20][q],
                       'rel_err_max_over_f': float(mom[:, a, b, q].max()), 'rel_err_median_over_f': float(np.median(mom[:, a, b, q]))}
                      for a in range(2) for b in range(len(ops) - 1) for q in range(3) if mom[:, a, b, q].max() > 0]
    json.dump(out, open(out_fn, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
