function api = uq_rtm_v3_fast()
% UQ_RTM_V3_FAST
% Single-frequency cached lookup table wrappers around read-only uq_rtm_coupling_core.m.
% Bit-identical (max abs diff == 0.0 in single precision) to eval_2moment_rel_bent /
% eval_3moment_rel_bent, avoiding 6x redundant 41-pt GH table rebuilds per job per frequency.

api.build_tab_bundle     = @build_tab_bundle;
api.eval_2moment_cached  = @eval_2moment_cached;
api.eval_3moment_cached  = @eval_3moment_cached;
end

function B = build_tab_bundle(ccore, f, xg, ms, sig, alpha, fref, c2_guard_1e3, Q_base)
if nargin < 8 || isempty(c2_guard_1e3), c2_guard_1e3 = 0.0; end
if nargin < 9 || isempty(Q_base),       Q_base = 120.0; end
nm = numel(ms);
has_bend = (double(c2_guard_1e3) > 1e-12);
B.has_bend = has_bend;
B.dxg  = single(xg(2) - xg(1));
B.ntab = single(numel(xg));
B.ms   = double(ms(:)');
if ~has_bend
    T0 = ccore.uq_tab_rel_bent(f, xg, sig, alpha, fref, 0.0, Q_base);
    B.T_shared = pack_single_tab(T0);
    B.T_list = {};
else
    B.T_shared = [];
    B.T_list = cell(1, nm);
    for im = 1:nm
        mv = B.ms(im);
        if isfinite(mv) && mv <= 1e6
            Ti = ccore.uq_tab_rel_bent(f, xg, sig, alpha, fref, c2_guard_1e3, Q_base * mv);
            B.T_list{im} = pack_single_tab(Ti);
        end
    end
end
end

function Ts = pack_single_tab(T)
Ts.A = single(T.A(:));
Ts.C = single(T.C(:));
Ts.P = single(T.P(:));
end

function [A, C, P] = interp_1d_packed(Ts, u, ntab)
i0 = min(max(floor(u), single(0)), ntab - single(2));
ww = u - i0;
idx = double(i0) + 1;
A = Ts.A(idx) .* (1 - ww) + Ts.A(idx + 1) .* ww;
C = Ts.C(idx) .* (1 - ww) + Ts.C(idx + 1) .* ww;
P = Ts.P(idx) .* (1 - ww) + Ts.P(idx + 1) .* ww;
end

function Img_f = eval_2moment_cached(J0, J1, mu_tr, iv_f, B, s_floor)
nm    = numel(B.ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = B.dxg;
ntab  = B.ntab;
sf    = single(s_floor);
is_ph = isscalar(iv_f) && isinf(iv_f);
if ~is_ph, ivs = single(iv_f(:)); end
j0v = J0(:); j1v = J1(:); muv = single(mu_tr(:));
for im = 1:nm
    mv = B.ms(im);
    if ~isfinite(mv) || mv > 1e6
        Img_f(:, im) = real(j0v);
        continue;
    end
    if B.has_bend, Ts = B.T_list{im}; else, Ts = B.T_shared; end
    inv_m = single(1.0 / mv);
    u0 = min(max((muv * inv_m) / dxg, single(0.0)), ntab - single(1.001));
    um = max(u0 - single(1.0), single(0.0));
    up = min(u0 + single(1.0), ntab - single(1.001));
    [A0, C0, P0] = interp_1d_packed(Ts, u0, ntab);
    [Am, Cm, Pm] = interp_1d_packed(Ts, um, ntab);
    [Ap, Cp, Pp] = interp_1d_packed(Ts, up, ntab);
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

function Img_f = eval_3moment_cached(J0, J1, J2, mu_tr, iv_f, B, s_floor)
nm    = numel(B.ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = B.dxg;
ntab  = B.ntab;
sf    = single(s_floor);
is_ph = isscalar(iv_f) && isinf(iv_f);
if ~is_ph, ivs = single(iv_f(:)); end
j0v = J0(:); j1v = J1(:); j2v = J2(:); muv = single(mu_tr(:));
for im = 1:nm
    mv = B.ms(im);
    if ~isfinite(mv) || mv > 1e6
        Img_f(:, im) = real(j0v);
        continue;
    end
    if B.has_bend, Ts = B.T_list{im}; else, Ts = B.T_shared; end
    inv_m = single(1.0 / mv);
    u0 = min(max((muv * inv_m) / dxg, single(0.0)), ntab - single(1.001));
    um = max(u0 - single(1.0), single(0.0));
    up = min(u0 + single(1.0), ntab - single(1.001));
    mid_ok = single((u0 >= single(1.0)) & (u0 <= ntab - single(2.001)));
    [A0, C0, P0] = interp_1d_packed(Ts, u0, ntab);
    [Am, Cm, Pm] = interp_1d_packed(Ts, um, ntab);
    [Ap, Cp, Pp] = interp_1d_packed(Ts, up, ntab);
    if is_ph
        H0 = P0; Hm = Pm; Hp = Pp;
    else
        H0 = (A0 + (sf * C0 + ivs) .* P0) ./ (single(1.0) + sf * C0 + ivs);
        Hm = (Am + (sf * Cm + ivs) .* Pm) ./ (single(1.0) + sf * Cm + ivs);
        Hp = (Ap + (sf * Cp + ivs) .* Pp) ./ (single(1.0) + sf * Cp + ivs);
    end
    du = max(up - um, single(1e-6));
    dH  = (Hp - Hm) ./ (du * dxg);
    d2H = mid_ok .* ((Hp - single(2.0) * H0 + Hm) / (dxg * dxg));
    Img_f(:, im) = real(H0 .* j0v + inv_m * dH .* j1v + single(0.5) * (inv_m^2) * d2H .* j2v);
end
end
