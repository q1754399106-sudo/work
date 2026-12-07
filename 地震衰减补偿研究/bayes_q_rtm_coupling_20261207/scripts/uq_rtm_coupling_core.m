function api = uq_rtm_coupling_core()
% UQ_RTM_COUPLING_CORE
% Exact zero-LU coupling operators for bayes_q_rtm_coupling_20261207 (WP-2):
%   - uq_tab_rel_bent       : Exact alpha-weighted relative-risk Bayes table with passive-capped
%                             positive quadratic spectral bending guardrail c2_1e3 >= 0,
%                             strictly matching physics_core_v2.py & fk_diff_core.m sign/cap.
%   - eval_2moment_rel_bent : Exact 2-moment zero-LU evaluator for arbitrary Q_res (m_eff = Q_res/120),
%                             sigma_lnQ, alpha in [0, 0.5], and c2_guard_1e3 >= 0 (handles Q=Inf -> R0!).
%   - eval_3moment_rel_bent : Exact 3-moment zero-LU evaluator for Volve 4-25 Hz full-depth cache.
%   - make_extended_xg      : Preserves exact legacy dxg_old on nodes 1..1201 and extends rightward
%                             for zero legacy overburden Smile_Frac drift (eliminates P1_G6 tail drift).
%   - eval_2mom_legacy_fwd  : Exact replica of legacy Nov-26 forward-FD evaluator for Layer C decomposition.
%   - well_exclusion_mask   : Strict >= buffer_m lateral exclusion mask around F-5 and F-14 trajectories.

api.uq_tab_rel_bent       = @uq_tab_rel_bent;
api.eval_2moment_rel_bent = @eval_2moment_rel_bent;
api.eval_3moment_rel_bent = @eval_3moment_rel_bent;
api.make_extended_xg      = @make_extended_xg;
api.eval_2mom_legacy_fwd  = @eval_2mom_legacy_fwd;
api.well_exclusion_mask   = @well_exclusion_mask;
api.gh41_local            = @gh41_local;
api.gain_s_local          = @gain_s_local;
end

function T = uq_tab_rel_bent(f, xg, sig, alpha, fref, c2_guard_1e3, Q_nom)
% Exact alpha-weighted relative-risk lognormal Bayesian table with positive c2 guardrail.
%   x = t*_rel(Q_nom) along sediment path => physical differential traveltime tau = Q_nom * x.
%   For constant sediment baseline Q_base = 120, Q_nom = 120 * m_eff, so
%     tau = (120 * m_eff) * (t*_rel(120) / m_eff) = 120 * t*_rel(120)  (independent of Q_nom!).
%   Forward attenuation under lognormal 1/Q fluctuation u = exp(sig * e), e ~ N(0, 1):
%     base_att = pi * f * (x * u)
%     bend_att = (tau / 0.8) * (c2_pos) * max(f - 10, 0)^2,  c2_pos = clip(c2_guard_1e3, 0, 2) * 1e-3
%     att      = max(base_att - min(bend_att, 0.65 * base_att), 0)
%   Causal Kolsky dispersion phase:
%     k = 2 * f * log(f / fref),  phase = -1i * k * (x * u)
%   Special exact limits:
%     - c2_guard_1e3 == 0 : bit-identical to uq_rtm_p1_core.uq_tab_rel
%     - alpha == 0.0      : exact L2 Wiener MMSE (matches physics_core_v2.run_uqw)
%     - alpha == 0.5      : exact symmetric geometric-mean Bayes (matches physics_core_v2.run_uqw_sym20)
%     - sig == 0.0        : deterministic inverse exp(+att - 1i*k*x)
if nargin < 6 || isempty(c2_guard_1e3), c2_guard_1e3 = 0.0; end
if nargin < 7 || isempty(Q_nom),        Q_nom = 120.0; end
if alpha < 0.0 || alpha > 0.5 + 1e-12
    error('uq_tab_rel_bent: alpha must be in [0, 0.5] (got %.4f)', alpha);
end
alpha = min(max(double(alpha), 0.0), 0.5);
f_d   = max(double(f), 1e-6);
k     = 2.0 * f_d * log(f_d / double(fref));
xg    = double(xg(:)');
c2_pos = min(max(double(c2_guard_1e3), 0.0), 2.0) * 1e-3;
bend_rate = (c2_pos / 0.8) * (max(f_d - 10.0, 0.0)^2);

if c2_pos > 0.0 && isfinite(Q_nom)
    bend_att_1 = bend_rate * (double(Q_nom) * xg); % (1 x n)
else
    bend_att_1 = zeros(size(xg));
end

if sig <= 0.0
    if c2_pos > 0.0
        base_att = pi * f_d * xg;
        att = max(base_att - min(bend_att_1, 0.65 * base_att), 0.0);
        T.A = exp(att - 1i * k * xg);
        T.C = exp(2.0 * att);
    else
        T.A = exp((pi * f_d - 1i * k) * xg);
        T.C = exp(2.0 * pi * f_d * xg);
    end
    T.P = exp(-1i * k * xg);
    return;
end

[e, w] = gh41_local();
lw = log(w / sum(w));
xs = xg .* exp(double(sig) * e); % (41 x n)
if c2_pos > 0.0
    base_att = pi * f_d * xs;
    att = max(base_att - min(bend_att_1, 0.65 * base_att), 0.0);
    ld = -2.0 * (1.0 - alpha) * att + lw;
    mx = max(ld, [], 1);
    Ld = mx + log(sum(exp(ld - mx), 1));
    T.A = sum(exp(-(1.0 - 2.0 * alpha) * att - 1i * k * xs + lw - Ld), 1);
else
    ld = -2.0 * (1.0 - alpha) * pi * f_d * xs + lw;
    mx = max(ld, [], 1);
    Ld = mx + log(sum(exp(ld - mx), 1));
    T.A = sum(exp(-(1.0 - 2.0 * alpha) * pi * f_d * xs - 1i * k * xs + lw - Ld), 1);
end
T.C = exp(-Ld / (1.0 - alpha));
T.P = sum(exp(-1i * k * xs + lw), 1);
end

function Img_f = eval_2moment_rel_bent(J0, J1, mu_tr, iv_f, f, ms, sig, alpha, fref, xg, s_floor, c2_guard_1e3, Q_base)
% 2-Moment zero-LU evaluator with exact m_eff = Q_res / Q_base scaling and optional c2 guardrail.
% If ms(im) is Inf or > 1e6 (null attenuation Q_res = Inf), returns exact real(J0) (R0_Eq).
if nargin < 12 || isempty(c2_guard_1e3), c2_guard_1e3 = 0.0; end
if nargin < 13 || isempty(Q_base),       Q_base = 120.0; end
nm    = numel(ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = single(xg(2) - xg(1));
ntab  = single(numel(xg));
sf    = single(s_floor);
is_ph = isscalar(iv_f) && isinf(iv_f);
if ~is_ph, ivs = single(iv_f(:)); end
j0v   = J0(:);
j1v   = J1(:);
muv   = single(mu_tr(:));
has_bend = (double(c2_guard_1e3) > 1e-12);
if ~has_bend
    T_shared = uq_tab_rel_bent(f, xg, sig, alpha, fref, 0.0, Q_base);
end

for im = 1:nm
    mv = double(ms(im));
    if ~isfinite(mv) || mv > 1e6
        Img_f(:, im) = real(j0v);
        continue;
    end
    if has_bend
        T1 = uq_tab_rel_bent(f, xg, sig, alpha, fref, c2_guard_1e3, Q_base * mv);
    else
        T1 = T_shared;
    end
    inv_m = single(1.0 / mv);
    u0 = min(max((muv * inv_m) / dxg, single(0.0)), ntab - single(1.001));
    um = max(u0 - single(1.0), single(0.0));
    up = min(u0 + single(1.0), ntab - single(1.001));
    [A0, C0, P0] = interp_1d_tab(T1, u0, ntab);
    [Am, Cm, Pm] = interp_1d_tab(T1, um, ntab);
    [Ap, Cp, Pp] = interp_1d_tab(T1, up, ntab);
    if is_ph
        H0 = P0; Hm = Pm; Hp = Pp;
    else
        H0 = (A0 + (sf * C0 + ivs) .* P0) ./ (single(1.0) + sf * C0 + ivs);
        Hm = (Am + (sf * Cm + ivs) .* Pm) ./ (single(1.0) + sf * Cm + ivs);
        Hp = (Ap + (sf * Cp + ivs) .* Pp) ./ (single(1.0) + sf * Cp + ivs);
    end
    du = max(up - um, single(1e-6));
    dH = (Hp - Hm) ./ (du * dxg);
    Img_f(:, im) = real(H0 .* j0v + inv_m * dH .* j1v);
end
end

function Img_f = eval_3moment_rel_bent(J0, J1, J2, mu_tr, iv_f, f, ms, sig, alpha, fref, xg, s_floor, c2_guard_1e3, Q_base)
% 3-Moment zero-LU evaluator with exact m_eff = Q_res / Q_base scaling and optional c2 guardrail.
if nargin < 13 || isempty(c2_guard_1e3), c2_guard_1e3 = 0.0; end
if nargin < 14 || isempty(Q_base),       Q_base = 120.0; end
nm    = numel(ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = single(xg(2) - xg(1));
ntab  = single(numel(xg));
sf    = single(s_floor);
is_ph = isscalar(iv_f) && isinf(iv_f);
if ~is_ph, ivs = single(iv_f(:)); end
j0v   = J0(:); j1v = J1(:); j2v = J2(:);
muv   = single(mu_tr(:));
has_bend = (double(c2_guard_1e3) > 1e-12);
if ~has_bend
    T_shared = uq_tab_rel_bent(f, xg, sig, alpha, fref, 0.0, Q_base);
end

for im = 1:nm
    mv = double(ms(im));
    if ~isfinite(mv) || mv > 1e6
        Img_f(:, im) = real(j0v);
        continue;
    end
    if has_bend
        T1 = uq_tab_rel_bent(f, xg, sig, alpha, fref, c2_guard_1e3, Q_base * mv);
    else
        T1 = T_shared;
    end
    inv_m = single(1.0 / mv);
    u0 = min(max((muv * inv_m) / dxg, single(0.0)), ntab - single(1.001));
    um = max(u0 - single(1.0), single(0.0));
    up = min(u0 + single(1.0), ntab - single(1.001));
    mid_ok = single((u0 >= single(1.0)) & (u0 <= ntab - single(2.001)));
    [A0, C0, P0] = interp_1d_tab(T1, u0, ntab);
    [Am, Cm, Pm] = interp_1d_tab(T1, um, ntab);
    [Ap, Cp, Pp] = interp_1d_tab(T1, up, ntab);
    if is_ph
        H0 = P0; Hm = Pm; Hp = Pp;
    else
        H0 = (A0 + (sf * C0 + ivs) .* P0) ./ (single(1.0) + sf * C0 + ivs);
        Hm = (Am + (sf * Cm + ivs) .* Pm) ./ (single(1.0) + sf * Cm + ivs);
        Hp = (Ap + (sf * Cp + ivs) .* Pp) ./ (single(1.0) + sf * Cp + ivs);
    end
    du  = max(up - um, single(1e-6));
    dH  = (Hp - Hm) ./ (du * dxg);
    d2H = mid_ok .* ((Hp - single(2.0) * H0 + Hm) / (dxg * dxg));
    Img_f(:, im) = real(H0 .* j0v + inv_m * dH .* j1v + single(0.5) * (inv_m^2) * d2H .* j2v);
end
end

function [xg_ext, xg_old, dxg_old] = make_extended_xg(xmax_old, xmax_needed, n_base)
% Build lookup grid xg_ext whose first n_base nodes are BIT-IDENTICAL to
% single(linspace(0, xmax_old, n_base)), extended rightward at constant step dxg_old
% to cover xmax_needed without stretching or altering legacy node interpolation!
if nargin < 3 || isempty(n_base), n_base = 1201; end
base_d  = linspace(0.0, double(xmax_old), n_base);
dxg_old = base_d(2) - base_d(1);
xg_old  = single(base_d);
if double(xmax_needed) <= double(xmax_old)
    xg_ext = xg_old;
else
    n_extra = ceil((double(xmax_needed) - double(xmax_old)) / dxg_old) + 4;
    ext_d   = base_d(end) + dxg_old * (1:n_extra);
    xg_ext  = single([base_d, ext_d]);
end
end

function Img_f = eval_2mom_legacy_fwd(J0, J1, mu_tr, iv_f, f, ms, sig, fref, xg, s70, mode)
% Exact reproduction of legacy Nov-26 run_goal_volve45_248shot_v3.m forward-FD evaluators
% (used strictly in Layer C P1_G6 drift decomposition to verify <1e-12 vs goal_volve45_248shot_v3.json).
nm = numel(ms); nin = numel(J0);
if strcmp(mode, 'UQW1B_SINGLE')
    Img_f = zeros(nin, nm, 'single');
    dxg   = single(xg(2) - xg(1));
    ntab  = single(numel(xg));
    T1    = uq_tab_rel_bent(f, double(xg), sig, 0.0, fref, 0.0, 120.0);
    s70s  = single(s70);
    ivs   = single(iv_f(:));
    for im = 1:nm
        u0 = (single(mu_tr(:)) / single(ms(im))) / dxg;
        up = min(u0 + single(1.0), ntab - single(1.001));
        [A0, C0, P0] = interp_1d_tab(T1, u0, ntab);
        [Ap, Cp, Pp] = interp_1d_tab(T1, up, ntab);
        H0 = (A0 + s70s*P0.*C0 + P0.*ivs) ./ (single(1.0) + s70s*C0 + ivs);
        Hp = (Ap + s70s*Pp.*Cp + Pp.*ivs) ./ (single(1.0) + s70s*Cp + ivs);
        dH = (Hp - H0) / dxg;
        Img_f(:, im) = real(H0 .* J0(:) + (single(1.0)/single(ms(im))) * dH .* J1(:));
    end
    Img_f = double(Img_f);
else
    Img_f = zeros(nin, nm);
    dxg   = double(xg(2) - xg(1));
    ntab  = numel(xg);
    T     = uq_tab_rel_bent(f, double(xg), sig, 0.0, fref, 0.0, 120.0);
    ta = T.A(:); tc = T.C(:); tp = T.P(:);
    ivs = double(iv_f(:)); s70d = double(s70);
    for im = 1:nm
        u0 = (double(mu_tr(:)) / ms(im)) / dxg;
        up = min(u0 + 1.0, ntab - 1.001);
        H0 = eval_H_double(ta, tc, tp, u0, ivs, s70d, mode);
        Hp = eval_H_double(ta, tc, tp, up, ivs, s70d, mode);
        dH = (Hp - H0) / dxg;
        Img_f(:, im) = real(H0 .* double(J0(:)) + (1.0 / ms(im)) * dH .* double(J1(:)));
    end
end
end

function H = eval_H_double(ta, tc, tp, u, ivs, s70, mode)
u = u(:); i0 = min(max(floor(u), 0), numel(ta) - 2); ww = u - i0; idx = i0 + 1;
A = ta(idx).*(1-ww) + ta(idx+1).*ww;
C = tc(idx).*(1-ww) + tc(idx+1).*ww;
P = tp(idx).*(1-ww) + tp(idx+1).*ww;
switch mode
    case 'PH',     H = P;
    case 'IQ70',   H = (A + s70*P.*C) ./ (1 + s70*C);
    case 'WIENER', H = (A + s70*P.*C + P.*ivs) ./ (1 + s70*C + ivs);
    otherwise, error('Unknown legacy mode: %s', mode);
end
end

function [bg_x_mask, info] = well_exclusion_mask(x_vec, x_range, w5_sw, w14_sw, buffer_m)
% Returns logical vector over x_vec keeping ONLY columns inside x_range whose lateral
% distance to EVERY sample of BOTH F-5 and F-14 deviated trajectories is >= buffer_m.
if nargin < 5 || isempty(buffer_m), buffer_m = 300.0; end
xv = double(x_vec(:));
d5  = min(abs(xv - double(w5_sw(:)')),  [], 2);
d14 = min(abs(xv - double(w14_sw(:)')), [], 2);
in_xr = (xv >= double(x_range(1))) & (xv <= double(x_range(2)));
bg_x_mask = in_xr & (d5 >= double(buffer_m)) & (d14 >= double(buffer_m));
info = struct( ...
    'buffer_m', double(buffer_m), ...
    'x_range_m', double(x_range(:)'), ...
    'F5_s_range_m', [min(double(w5_sw)), max(double(w5_sw))], ...
    'F14_s_range_m', [min(double(w14_sw)), max(double(w14_sw))], ...
    'n_cols_total_in_range', nnz(in_xr), ...
    'n_cols_kept_bg', nnz(bg_x_mask), ...
    'n_cols_masked_out', nnz(in_xr & ~bg_x_mask), ...
    'min_dist_F5_m', min(d5(bg_x_mask)), ...
    'min_dist_F14_m', min(d14(bg_x_mask)));
end

function [A, C, P_] = interp_1d_tab(T, u, ntab)
i0  = min(max(floor(u), single(0)), ntab - single(2));
ww  = u - i0;
idx = double(i0) + 1;
ta  = single(T.A(:)); tc = single(T.C(:)); tp = single(T.P(:));
A   = ta(idx) .* (1 - ww) + ta(idx + 1) .* ww;
C   = tc(idx) .* (1 - ww) + tc(idx + 1) .* ww;
P_  = tp(idx) .* (1 - ww) + tp(idx + 1) .* ww;
end

function [x, w] = gh41_local()
n = 41; b = sqrt(1:n-1); J = diag(b, 1) + diag(b, -1);
[V, D] = eig(J); x = diag(D); w = sqrt(2 * pi) * V(1, :)'.^2;
[x, i] = sort(x); w = w(i);
end

function s = gain_s_local(g_db)
target = 10^(g_db / 20.0);
lo = -40.0; hi = 0.0;
for it = 1:120
    mid = 0.5 * (lo + hi);
    sv = exp(mid);
    bv = -sv + sqrt(sv*sv + sv);
    gv = (bv + sv) / (bv*bv + sv);
    if gv > target, lo = mid; else, hi = mid; end
end
s = exp(0.5 * (lo + hi));
end
