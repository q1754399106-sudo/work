function core = uq_rtm_p1_core()
% UQ_RTM_P1_CORE
% Geophysics P1 Core Operators (uq_rtm_p1_geophysics_20261202)
% Built on P0-verified eb9b961 foundation (zero circular wraparound shift, w-weighted median tstar_anc,
% additive-factored eikonal, RK2 upward ray tracing, est_eb_v2) with all 4 P1 upgrades:
%   - P1-1: Independent 8th-order time-domain 3-SLS GSLS-FD multi-seed (N=5) support
%   - P1-2: Dimensionless frequency-normalized velocity-weighted RTM Laplacian L_f[I_f]:
%           (v_mig^2 / (4 f^2)) * F^{-1}[k_cyc^2 * W_evan(k_cyc; f) * F[I_f]] = cos^2(theta) * I_f
%           (annihilates 180-deg Chalk diving-wave backscattering with zero omega^2 tilt and
%            zero 1/v^2 depth bias; strictly linear and commutes with B=1/B=300 flipping)
%   - P1-3: True 2D Factored-Eikonal Soft-DSA-Bent-v2 (soft_dip_shrinkage + decoupled
%           surf_max_deg / inc_max_deg) + symmetric Soft-DSA-Str baseline
%   - P1-4: Closed-form alpha-weighted relative-risk Bayesian operator uq_tab_rel(f,xg,sig,alpha,fref)
%           for alpha in [0, 0.5] (alpha=0 reproduces UQW1b; alpha=0.5 gives exact symmetric
%           geometric-mean amplitude-phase decoupling A_{1/2} = P_1 / E[exp(-pi f x)]), plus
%           exact 2-moment and 3-moment evaluators compatible with single-pass ring buffers.

core.default_cfg          = @default_cfg;
core.uq_tab_rel           = @uq_tab_rel;
core.eval_2moment_rel     = @eval_2moment_rel;
core.eval_3moment_rel     = @eval_3moment_rel;
core.laplacian_norm_2d    = @laplacian_norm_2d;
core.eikonal_factored     = @eikonal_factored;
core.blind_dip            = @blind_dip;
core.soft_dip_shrinkage   = @soft_dip_shrinkage;
core.build_dsa_str        = @build_dsa_str;
core.build_dsa_bent_v1    = @build_dsa_bent_v1;
core.build_dsa_bent_v2    = @build_dsa_bent_v2;
core.trace_upward_rk2     = @trace_upward_rk2;
core.make_visco_vel       = @make_visco_vel;
core.helm_op_visco        = @helm_op_visco;
core.solve_helm_shot      = @solve_helm_shot;
core.solve_helm_adj       = @solve_helm_adj;
core.make_block_signs     = @make_block_signs;
core.band_inv_snr         = @band_inv_snr;
core.band_inv_snr_hann    = @band_inv_snr_hann;
core.est_eb_v2            = @est_eb_v2;
core.true_inv_snr         = @true_inv_snr;
core.fit_psae             = @fit_psae;
core.weighted_median      = @weighted_median;
core.tab_idx              = @tab_idx;
core.prep_image           = @prep_image;
core.steep_smile_frac     = @steep_smile_frac;
core.res_band             = @res_band;
core.bp_z                 = @bp_z;
core.load_well            = @load_well;
core.well_tie_full        = @well_tie_full;
core.well_tie_split       = @well_tie_split;
core.cos_taper            = @cos_taper;
core.smooth2d             = @smooth2d;
core.highpass_kz          = @highpass_kz;
core.score_e1             = @score_e1;
core.cc                   = @cc;
end

function cfg = default_cfg(preset)
if nargin < 1, preset = 'synth_10m'; end
cfg = struct();
cfg.B             = 300;
cfg.sig           = 0.447;
cfg.gamma         = 1.0;
cfg.fref          = 25.0;
cfg.dip_cap_deg   = 35.0;
cfg.dip_cone_deg  = 18.0;
cfg.soft_phi0_deg = 8.0;
cfg.snr_band_hz   = 5.0;
cfg.snr_cap       = 1e3;
cfg.eb_eps_min    = 1e-3;
cfg.w_floor       = 1e-4;
cfg.flip_seed     = 20261626;
switch preset
    case 'field_obc'
        cfg.anchor_mode   = 'psae';
        cfg.bg_sigma_m    = 40.0;
        cfg.z_mute_m      = 150.0;
        cfg.dip_sigma_m   = 60.0;
        cfg.arr_taper_m   = [-150.0, 250.0];
        cfg.theta_max_deg = 50.0;
        cfg.theta_tap_deg = 10.0;
        cfg.surf_max_deg  = 32.0;
        cfg.surf_tap_deg  = 6.0;
        cfg.inc_max_deg   = 85.0;
        cfg.snr_box_m     = 400.0;
        cfg.anc_z_m       = [1000.0, 1600.0];
        cfg.anc_x_m       = [-2500.0, 1500.0];
        cfg.res_z_m       = [2600.0, 3200.0];
        cfg.res_x_m       = [-2500.0, 1500.0];
        cfg.ovb_z_m       = [1600.0, 2400.0];
    case 'synth_10m'
        cfg.anchor_mode   = 'none';
        cfg.bg_sigma_m    = 50.0;
        cfg.z_mute_m      = 160.0;
        cfg.dip_sigma_m   = 40.0;
        cfg.arr_taper_m   = [-80.0, 120.0];
        cfg.theta_max_deg = 75.0;
        cfg.theta_tap_deg = 10.0;
        cfg.surf_max_deg  = 70.0;
        cfg.surf_tap_deg  = 10.0;
        cfg.inc_max_deg   = 82.0;
        cfg.snr_box_m     = 160.0;
        cfg.anc_z_m       = [190.0, 320.0];
        cfg.anc_x_m       = [240.0, 1360.0];
        cfg.res_z_m       = [560.0, 950.0];
        cfg.res_x_m       = [180.0, 1420.0];
    case 'synth_volve_twin'
        cfg.anchor_mode   = 'none';
        cfg.bg_sigma_m    = 50.0;
        cfg.z_mute_m      = 160.0;
        cfg.dip_sigma_m   = 40.0;
        cfg.arr_taper_m   = [-80.0, 120.0];
        cfg.theta_max_deg = 50.0;
        cfg.theta_tap_deg = 10.0;
        cfg.surf_max_deg  = 32.0;
        cfg.surf_tap_deg  = 6.0;
        cfg.inc_max_deg   = 85.0;
        cfg.snr_box_m     = 160.0;
        cfg.anc_z_m       = [190.0, 320.0];
        cfg.anc_x_m       = [240.0, 1360.0];
        cfg.res_z_m       = [560.0, 950.0];
        cfg.res_x_m       = [180.0, 1420.0];
    otherwise
        error('Unknown preset: %s', preset);
end
end

%% ========================================================================
%  P1-4: Closed-Form alpha-Weighted Relative-Risk Bayesian Operator
%  ========================================================================
function T = uq_tab_rel(f, xg, sig, alpha, fref)
% Exact alpha-weighted relative-risk Bayesian table for alpha in [0, 0.5]:
%   x = x_hat * exp(sig * e), e ~ N(0, 1), 41-point probabilists' Gauss-Hermite quadrature.
%   Forward operator G(x) = exp((-pi*f + 1i*k)*x), k = 2*f*ln(f/fref).
%   Minimizes E[ |G(x)|^{-2*alpha} |H * G(x) - 1|^2 ]:
%     T.A = E[ |G|^{-2*alpha} G* ] / E[ |G|^{2-2*alpha} ]
%     T.C = ( E[ |G|^{2-2*alpha} ] )^{-1 / (1 - alpha)}  (equals exp(2*pi*f*x) at sig=0 for all alpha)
%     T.P = E[ exp(-1i * k * x) ]
%   Special cases:
%     - alpha = 0.0 : bit-identical to legacy uq_tab (L2 linear-amplitude MMSE)
%     - alpha = 0.5 : exact symmetric geometric-mean Bayes operator (UQW-Sym):
%                     T.A = T.P ./ E[exp(-pi*f*x)] (natural amplitude-phase decoupling!)
%   Stabilized operator: H = (A + (s_floor*C + iv)*P) ./ (1 + s_floor*C + iv).
if alpha < 0.0 || alpha > 0.5 + 1e-12
    error('uq_tab_rel: alpha must lie in [0, 0.5] to guarantee finite log-normal MGFs (got %.4f)', alpha);
end
alpha = min(max(double(alpha), 0.0), 0.5);
k  = 2.0 * f * log(f / fref);
xg = double(xg(:)');
if sig == 0
    T.A = exp((pi * f - 1i * k) * xg);
    T.C = exp(2.0 * pi * f * xg);
    T.P = exp(-1i * k * xg);
    return;
end
[e, w] = gh41_local();
lw = log(w / sum(w));
xs = xg .* exp(sig * e);  % (41 x n)
ld = -2.0 * (1.0 - alpha) * pi * f * xs + lw;
mx = max(ld, [], 1);
Ld = mx + log(sum(exp(ld - mx), 1)); % log E[|G|^{2-2*alpha}]
T.A = sum(exp(-(1.0 - 2.0 * alpha) * pi * f * xs - 1i * k * xs + lw - Ld), 1);
T.C = exp(-Ld / (1.0 - alpha));
T.P = sum(exp(-1i * k * xs + lw), 1);
end

function [x, w] = gh41_local()
n = 41; b = sqrt(1:n-1); J = diag(b, 1) + diag(b, -1);
[V, D] = eig(J); x = diag(D); w = sqrt(2 * pi) * V(1, :)'.^2;
[x, i] = sort(x); w = w(i);
end

function Img_f = eval_2moment_rel(J0, J1, mu_tr, iv_f, f, ms, sig, alpha, fref, xg, s_floor)
% 2-Moment (J0, J1) ring-buffer evaluator for uq_tab_rel using central finite difference dH
% Special convention: if all(isinf(iv_f)), evaluates exact phase-only operator H = P (zero amplitude gain).
nm    = numel(ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = single(xg(2) - xg(1));
ntab  = single(numel(xg));
T1    = uq_tab_rel(f, xg, sig, alpha, fref);
sf    = single(s_floor);
is_ph = isscalar(iv_f) && isinf(iv_f);
if ~is_ph, ivs = single(iv_f(:)); end
j0v   = J0(:);
j1v   = J1(:);
muv   = single(mu_tr(:));
for im = 1:nm
    inv_m = single(1.0 / ms(im));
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

function Img_f = eval_3moment_rel(J0, J1, J2, mu_tr, iv_f, f, ms, sig, alpha, fref, xg, s_floor)
% 3-Moment (J0, J1, J2) high-precision evaluator for uq_tab_rel (exact at x=0 and exact PH if iv_f=Inf)
nm    = numel(ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = single(xg(2) - xg(1));
ntab  = single(numel(xg));
T1    = uq_tab_rel(f, xg, sig, alpha, fref);
sf    = single(s_floor);
is_ph = isscalar(iv_f) && isinf(iv_f);
if ~is_ph, ivs = single(iv_f(:)); end
j0v   = J0(:); j1v = J1(:); j2v = J2(:);
muv   = single(mu_tr(:));
for im = 1:nm
    inv_m = single(1.0 / ms(im));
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

function [A, C, P_] = interp_1d_tab(T, u, ntab)
i0  = min(max(floor(u), single(0)), ntab - single(2));
ww  = u - i0;
idx = double(i0) + 1;
ta  = single(T.A(:)); tc = single(T.C(:)); tp = single(T.P(:));
A   = ta(idx) .* (1 - ww) + ta(idx + 1) .* ww;
C   = tc(idx) .* (1 - ww) + tc(idx + 1) .* ww;
P_  = tp(idx) .* (1 - ww) + tp(idx + 1) .* ww;
end

%% ========================================================================
%  P1-2: Dimensionless Frequency-Normalized Velocity-Weighted RTM Laplacian
%  ========================================================================
function I_lap = laplacian_norm_2d(I_2d, v_in_2d, dx, f)
% Dimensionless frequency-normalized velocity-weighted RTM Laplacian:
%   L_f[I_f](x) = (v_mig(x)^2 / (4 f^2)) * F^{-1}[ k_cyc^2 * W_evan(k_cyc; f) * F[I_f] ]
%               = cos^2(theta) * I_f(x)
%   - Exact cos^2(theta) null at 180-deg diving-wave backscattering (theta = 90 deg)
%   - Exact 1.000 gain at normal incidence (theta = 0 deg) independent of f and v(x)
%   - Smooth cosine evanescent roll-off above k_max = 2*f / v_min prevents grid-Nyquist noise blowup
%   - Strictly linear in I_2d (commutes with I_sig + I_noise and B=1/B=300 flipping)
[nz, nx] = size(I_2d);
pad = 16;
% Mirror-reflect padding avoids artificial boundary steps
rz = [pad:-1:1, 1:nz, nz:-1:(nz-pad+1)];
rx = [pad:-1:1, 1:nx, nx:-1:(nx-pad+1)];
Ap = double(I_2d(rz, rx));
[nzp, nxp] = size(Ap);
kz = [0:floor(nzp/2), -(ceil(nzp/2)-1):-1]' / (nzp * dx);
kx = [0:floor(nxp/2), -(ceil(nxp/2)-1):-1]  / (nxp * dx);
[KZ, KX] = ndgrid(kz, kx);
k2 = KX.^2 + KZ.^2;
kmag = sqrt(k2);
vmin = min(double(v_in_2d(:)));
kmax = 2.0 * max(double(f), 1.0) / max(vmin, 100.0);
w_evan = 1.0 - cos_taper(kmag, 1.05 * kmax, 1.25 * kmax);
F_out = fft2(Ap) .* (k2 .* w_evan);
lap_p = real(ifft2(F_out));
lap_c = lap_p((pad+1):(pad+nz), (pad+1):(pad+nx));
I_lap = (double(v_in_2d).^2 / (4.0 * max(double(f), 1.0)^2)) .* lap_c;
end

%% ========================================================================
%  P1-3: Factored Eikonal, Soft Dip Shrinkage & Bent-Ray Geometry
%  ========================================================================
function T = eikonal_factored(s, h, iz, ix, max_it)
if nargin < 5 || isempty(max_it), max_it = 6; end
[nz, nx] = size(s);
[Z, X] = ndgrid(((1:nz)' - iz) * h, ((1:nx) - ix) * h);
r  = hypot(X, Z);
s0 = double(s(iz, ix));
T0 = r * s0;
gz0 = zeros(nz, nx); gx0 = zeros(nz, nx);
m = r > 0;
gz0(m) = s0 * Z(m) ./ r(m);
gx0(m) = s0 * X(m) ./ r(m);

T = double(eikonal_fs(double(s), h, iz, ix));
tau = T - T0;
tau(iz, ix) = 0.0;

ord = {{1:nz, 1:nx}, {nz:-1:1, 1:nx}, {1:nz, nx:-1:1}, {nz:-1:1, nx:-1:1}};
invh = 1.0 / h;
s_d = double(s);

for it = 1:max_it
    dmax = 0.0;
    for o = 1:4
        zz = ord{o}{1}; xx = ord{o}{2};
        for j = xx
            for i = zz
                if i == iz && j == ix, continue; end
                si = s_d(i, j); gz = gz0(i, j); gx = gx0(i, j);

                tz_m = inf; tz_p = inf;
                if i > 1,  tz_m = T0(i-1, j) + tau(i-1, j); end
                if i < nz, tz_p = T0(i+1, j) + tau(i+1, j); end
                if tz_m <= tz_p, inb = i - 1; sz = +1.0; else, inb = i + 1; sz = -1.0; end
                ta_z = tau(inb, j);

                tx_m = inf; tx_p = inf;
                if j > 1,  tx_m = T0(i, j-1) + tau(i, j-1); end
                if j < nx, tx_p = T0(i, j+1) + tau(i, j+1); end
                if tx_m <= tx_p, jnb = j - 1; sx = +1.0; else, jnb = j + 1; sx = -1.0; end
                ta_x = tau(i, jnb);

                bz = gz - sz * invh * ta_z;
                bx = gx - sx * invh * ta_x;
                A = 2.0 * invh^2;
                B = 2.0 * invh * (sz * bz + sx * bx);
                C = bz^2 + bx^2 - si^2;
                disc = B^2 - 4.0 * A * C;
                cand = inf;
                if disc >= 0.0
                    u2 = (-B + sqrt(disc)) / (2.0 * A);
                    pz = sz * invh * u2 + bz;
                    px = sx * invh * u2 + bx;
                    if sz * pz >= 0.0 && sx * px >= 0.0
                        cand = u2;
                    end
                end
                if ~isfinite(cand)
                    cz = (T0(inb, j) + ta_z + si * h) - T0(i, j);
                    cx = (T0(i, jnb) + ta_x + si * h) - T0(i, j);
                    cand = min(cz, cx);
                end
                d = abs(tau(i, j) - cand);
                if d > dmax, dmax = d; end
                tau(i, j) = cand;
            end
        end
    end
    if dmax < 1e-7 && it > 1, break; end
end
T = T0 + tau;
end

function [phi_eff, c_st, phi_raw] = blind_dip(R0_2d, dx, sig_m, cap_deg)
if nargin < 4, cap_deg = 35.0; end
sig_px = max(sig_m / dx, 1.0);
[gx, gz] = gradient(double(R0_2d), dx);
Jxx = smooth2d(gx.^2, sig_px);
Jzz = smooth2d(gz.^2, sig_px);
Jxz = smooth2d(gx.*gz, sig_px);
phi_raw = max(min(-0.5 * atan2(2*Jxz, Jzz - Jxx), deg2rad(cap_deg)), -deg2rad(cap_deg));
c_st    = sqrt((Jzz - Jxx).^2 + 4*Jxz.^2) ./ max(Jzz + Jxx, 1e-30);
phi_eff = c_st .* phi_raw;
end

function phi_soft = soft_dip_shrinkage(phi_raw, c_st, phi0_deg)
if nargin < 3 || isempty(phi0_deg), phi0_deg = 8.0; end
phi0 = deg2rad(phi0_deg);
w_dip = (phi_raw.^2) ./ (phi_raw.^2 + phi0^2);
phi_soft = (c_st.^2) .* w_dip .* phi_raw;
end

function [w_dsa, TS_dsa, xmir_all, th_s_all, th_r_all] = build_dsa_str(xv, zv, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_v, F_ts_full, zi_v, xi_v, nz, nx, cfg)
nin = numel(xv); ns = numel(xs);
if numel(z_src_vec) == 1, z_src_vec = repmat(z_src_vec, ns, 1); end
[xs_sort, ord] = sort(xs(:));
w_dsa    = zeros(nin, ns, 'single');
TS_dsa   = zeros(nin, ns, 'single');
xmir_all = zeros(nin, ns, 'single');
th_s_all = zeros(nin, ns, 'single');
th_r_all = zeros(nin, ns, 'single');
dz_r     = max(zv(:) - z_rec_val, 10.0);
xv = xv(:); zv = zv(:); phi_v = phi_v(:);
zi_v = zi_v(:); xi_v = xi_v(:);
for k = 1:ns
    dz_s = max(zv - z_src_vec(k), 10.0);
    th_s = atan2(xv - xs(k), dz_s);
    th_r = max(min(th_s + 2*phi_v, deg2rad(78)), -deg2rad(78));
    xmir = xv + dz_r .* tan(th_r);
    d_in = min(xmir - xr_lo(k), xr_hi(k) - xmir);
    t_arr = cos_taper(d_in, cfg.arr_taper_m(1), cfg.arr_taper_m(2));
    t_gs  = cos_taper(cfg.theta_max_deg - abs(rad2deg(th_s)), 0.0, cfg.theta_tap_deg);
    t_gr  = cos_taper(cfg.theta_max_deg - abs(rad2deg(th_r)), 0.0, cfg.theta_tap_deg);
    w_dsa(:, k)    = single(max(t_arr .* t_gs .* t_gr, cfg.w_floor));
    xmir_all(:, k) = single(xmir);
    th_s_all(:, k) = single(rad2deg(th_s));
    th_r_all(:, k) = single(rad2deg(th_r));

    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(nin, 1));
    if ns == 1
        TS_dsa(:, k) = 2.0 * single(F_ts_full(s0));
    else
        q  = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
        k0 = min(floor(q), ns - 1); ww = single(q - k0);
        a  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0));
        b  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
        TS_dsa(:, k) = single(F_ts_full(s0)) + (1 - ww).*single(F_ts_full(a)) + ww.*single(F_ts_full(b));
    end
end
end

function [w_bent, TS_bent, diag_info] = build_dsa_bent_v1(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_2d, F_T_full, F_ts_full, cfg)
cfg1 = cfg;
cfg1.dip_cone_deg = 0.0;
cfg1.inc_max_deg  = 55.0;
cfg1.surf_max_deg = 40.0;
cfg1.surf_tap_deg = 10.0;
[w_bent, TS_bent, diag_info] = build_dsa_bent_v2(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_2d, ones(size(phi_2d)), F_T_full, F_ts_full, cfg1);
end

function [w_bent, TS_bent, diag_info] = build_dsa_bent_v2(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_2d, c_st_2d, F_T_full, F_ts_full, cfg)
nzi = P.nzi; nxi = P.nxi; nin = nzi * nxi; ns = numel(xs);
nz  = P.nz;  nx  = P.nx;  dx  = P.dx;
if numel(z_src_vec) == 1, z_src_vec = repmat(z_src_vec, ns, 1); end
if isempty(c_st_2d), c_st_2d = ones(nzi, nxi); end

z_in = P.z(P.in{1}); z_in = z_in(:);
x_in = P.x(P.in{2}); x_in = x_in(:)';
[Zin, Xin] = ndgrid(z_in, x_in);
[Zi_full, Xi_full] = ndgrid(P.in{1}, P.in{2});
zi_v = Zi_full(:); xi_v = Xi_full(:);

s_full = 1.0 ./ double(v_mig);
[sx_full, ~] = gradient(s_full, dx);
[~, iz_rec] = min(abs(P.z(:) - z_rec_val));
v_surf_row = double(v_mig(iz_rec, :));
x_full = P.x(:)';
v_in = double(v_mig(P.in{1}, P.in{2}));
[xs_sort, ord] = sort(xs(:));

w_bent     = zeros(nin, ns, 'single');
TS_bent    = zeros(nin, ns, 'single');
xmir_all   = zeros(nin, ns, 'single');
ths_all    = zeros(nin, ns, 'single');
thr_all    = zeros(nin, ns, 'single');
thrs_all   = zeros(nin, ns, 'single');
turned_all = false(nin, ns);

use_cone = isfield(cfg, 'dip_cone_deg') && (cfg.dip_cone_deg > 0.0);
if use_cone
    cap_r = deg2rad(cfg.dip_cap_deg);
    dphi  = (1.0 - double(c_st_2d)) * deg2rad(cfg.dip_cone_deg);
    phi_branches = {phi_2d, min(phi_2d + dphi, cap_r), max(phi_2d - dphi, -cap_r)};
else
    phi_branches = {phi_2d};
end
n_br = numel(phi_branches);

use_table = (double(nin) * double(ns) > 2.0e6);
if use_table
    sub = 2;
    iz_c = P.in{1}(1:sub:end); if iz_c(end) ~= P.in{1}(end), iz_c(end+1) = P.in{1}(end); end
    ix_c = P.in{2}(1:sub:end); if ix_c(end) ~= P.in{2}(end), ix_c(end+1) = P.in{2}(end); end
    th_grid = deg2rad(-82.5:2.5:82.5); n_th = numel(th_grid);
    nzc = numel(iz_c); nxc = numel(ix_c);
    vc_in = double(v_mig(iz_c, ix_c));
    VX_tab  = zeros(nzc, nxc, n_th, 'single');
    VPX_tab = zeros(nzc, nxc, n_th, 'single');
    V_tab   = zeros(nzc, nxc, n_th, 'single');
    for it = 1:n_th
        [xm_t, px_t, tr_t] = trace_upward_rk2( ...
            s_full, sx_full, iz_c, ix_c, iz_rec, x_full, dx, repmat(th_grid(it), nzc, nxc), vc_in);
        val_t = single(~tr_t);
        V_tab(:, :, it)   = val_t;
        VX_tab(:, :, it)  = val_t .* single(xm_t);
        VPX_tab(:, :, it) = val_t .* single(px_t);
    end
    zc_vec = P.z(iz_c); xc_vec = P.x(ix_c);
    dth = th_grid(2) - th_grid(1); th0 = th_grid(1);
    rz_q = min(max(interp1(zc_vec, 1:nzc, z_in, 'linear', 'extrap'), 1), nzc - 1e-6);
    rx_q = min(max(interp1(xc_vec, 1:nxc, x_in, 'linear', 'extrap'), 1), nxc - 1e-6);
    iz0 = floor(rz_q(:)); wz = rz_q(:) - iz0; iz1 = min(iz0 + 1, nzc);
    ix0 = floor(rx_q(:)'); wx = rx_q(:)' - ix0; ix1 = min(ix0 + 1, nxc);
    [IZ0_m, IX0_m] = ndgrid(iz0, ix0); [IZ1_m, IX1_m] = ndgrid(iz1, ix1);
    [WZ_m,  WX_m ] = ndgrid(wz,  wx );
    w00 = single((1 - WZ_m) .* (1 - WX_m)); w10 = single(WZ_m .* (1 - WX_m));
    w01 = single((1 - WZ_m) .* WX_m);       w11 = single(WZ_m .* WX_m);
    b00 = sub2ind([nzc nxc], IZ0_m(:), IX0_m(:));
    b10 = sub2ind([nzc nxc], IZ1_m(:), IX0_m(:));
    b01 = sub2ind([nzc nxc], IZ0_m(:), IX1_m(:));
    b11 = sub2ind([nzc nxc], IZ1_m(:), IX1_m(:));
    stride_th = nzc * nxc;
end

surf_tap = cfg.theta_tap_deg;
if isfield(cfg, 'surf_tap_deg'), surf_tap = cfg.surf_tap_deg; end

for k = 1:ns
    Tk = double(F_T_full(:, :, k));
    [dTdx_f, dTdz_f] = gradient(Tk, dx);
    gx_T = dTdx_f(P.in{1}, P.in{2});
    gz_T = dTdz_f(P.in{1}, P.in{2});
    th_eik = atan2(gx_T, gz_T);

    dz_s = Zin - z_src_vec(k);
    dx_s = Xin - xs(k);
    r_s  = hypot(dx_s, dz_s);
    th_chord = atan2(dx_s, max(dz_s, 1.0));
    bl = cos_taper(r_s, 2.0*dx, 4.5*dx);
    th_s = bl .* th_eik + (1.0 - bl) .* th_chord;

    [~, ix_sk] = min(abs(x_full - xs(k)));
    v_at_src = double(v_mig(min(max(round((z_src_vec(k) - P.z(1))/dx) + 1, 1), nz), ix_sk));
    px_s_loc = sin(th_s) ./ v_in;
    th_s_surf = asin(min(max(px_s_loc * v_at_src, -1.0), 1.0));
    t_s_srf = cos_taper(cfg.surf_max_deg - abs(rad2deg(th_s_surf)), 0.0, surf_tap);

    wk_best    = zeros(nzi, nxi);
    xmir_best  = Xin;
    thr_best   = th_s + 2.0 * phi_2d;
    thrs_best  = zeros(nzi, nxi);
    turned_best = false(nzi, nxi);

    for ib = 1:n_br
        phi_b  = phi_branches{ib};
        th_inc = th_s + phi_b;
        th_r   = th_s + 2.0 * phi_b;

        if ~use_table
            [xmir_b, px_s_b, tr_b] = trace_upward_rk2( ...
                s_full, sx_full, P.in{1}, P.in{2}, iz_rec, x_full, dx, th_r, v_in);
            w_val_b = double(~tr_b);
        else
            tr_ang = abs(th_r(:)) >= deg2rad(82.5);
            th_cl  = min(max(th_r(:), th0), th_grid(end) - 1e-6);
            u_th   = (th_cl - th0) / dth + 1.0;
            it0    = min(max(floor(u_th), 1), n_th - 1);
            wt     = single(u_th - it0); owt = single(1.0) - wt;
            off0   = (it0 - 1) * stride_th;
            off1   = it0 * stride_th;
            i3 = @(T) owt .* (w00(:).*T(b00+off0) + w10(:).*T(b10+off0) + w01(:).*T(b01+off0) + w11(:).*T(b11+off0)) + ...
                      wt  .* (w00(:).*T(b00+off1) + w10(:).*T(b10+off1) + w01(:).*T(b01+off1) + w11(:).*T(b11+off1));
            wv_v   = double(i3(V_tab));
            wv_v(tr_ang) = 0.0;
            inv_wv = 1.0 ./ max(wv_v, 1e-6);
            xmir_b = reshape(double(i3(VX_tab))  .* inv_wv, nzi, nxi);
            px_s_b = reshape(double(i3(VPX_tab)) .* inv_wv, nzi, nxi);
            w_val_b = reshape(wv_v, nzi, nxi);
            tr_b   = (w_val_b < 0.25);
        end

        xmir_cl  = min(max(xmir_b, x_full(1)), x_full(end));
        v_at_mir = interp1(x_full, v_surf_row, xmir_cl, 'linear', 'extrap');
        th_r_srf = asin(min(max(px_s_b .* v_at_mir, -1.0), 1.0));

        d_in    = min(xmir_b - xr_lo(k), xr_hi(k) - xmir_b);
        t_val   = cos_taper(w_val_b, 0.25, 0.85);
        t_arr   = cos_taper(d_in, cfg.arr_taper_m(1), cfg.arr_taper_m(2));
        t_inc   = cos_taper(cfg.inc_max_deg - abs(rad2deg(th_inc)), 0.0, cfg.theta_tap_deg);
        t_up    = cos_taper(84.0 - abs(rad2deg(th_r)), 0.0, 8.0);
        t_r_srf = cos_taper(cfg.surf_max_deg - abs(rad2deg(th_r_srf)), 0.0, surf_tap);

        wb = t_val .* t_arr .* t_inc .* t_up .* t_s_srf .* t_r_srf;
        if ib == 1
            wk_best     = wb;
            xmir_best   = xmir_b;
            thr_best    = th_r;
            thrs_best   = th_r_srf;
            turned_best = tr_b;
        else
            better = wb > wk_best;
            wk_best(better)     = wb(better);
            xmir_best(better)   = xmir_b(better);
            thr_best(better)    = th_r(better);
            thrs_best(better)   = th_r_srf(better);
            turned_best(better) = tr_b(better);
        end
    end

    wk = max(wk_best, cfg.w_floor);
    w_bent(:, k)     = single(wk(:));
    xmir_all(:, k)   = single(xmir_best(:));
    ths_all(:, k)    = single(rad2deg(th_s(:)));
    thr_all(:, k)    = single(rad2deg(thr_best(:)));
    thrs_all(:, k)   = single(rad2deg(thrs_best(:)));
    turned_all(:, k) = turned_best(:);

    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(nin, 1));
    if ns == 1
        TS_bent(:, k) = 2.0 * single(F_ts_full(s0));
    else
        xm_v = xmir_best(:);
        bad_v = (wk_best(:) <= cfg.w_floor) | ~isfinite(xm_v);
        xm_v(bad_v) = xs(k);
        q  = interp1(xs_sort, 1:ns, min(max(xm_v, xs_sort(1)), xs_sort(end)));
        k0 = min(floor(q), ns - 1); ww = single(q - k0);
        a  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0));
        b  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
        TS_bent(:, k) = single(F_ts_full(s0)) + (1 - ww).*single(F_ts_full(a)) + ww.*single(F_ts_full(b));
    end
end

diag_info = struct('xmir', xmir_all, 'th_s_deg', ths_all, 'th_r_deg', thr_all, ...
                   'th_r_surf_deg', thrs_all, 'turned', turned_all);
end

function [xmir_2d, px_surf_2d, turned_2d] = trace_upward_rk2(s_full, sx_full, iz_in, ix_in, iz_rec, x_full, dx, th_r_2d, v_in)
nzi = numel(iz_in); nxi = numel(ix_in);
x0_full = x_full(1); nx_full = numel(x_full); inv_dx = 1.0 / dx;
x_init  = repmat(x_full(ix_in), nzi, 1);
px_init = sin(th_r_2d) ./ v_in;
bad0    = abs(th_r_2d) >= deg2rad(85.0);
x_cur = x_init; px_cur = px_init; trn_cur = bad0;
cos_min = cosd(86.5);
iz_bot = iz_in(end);

for iz_f = iz_bot:-1:(iz_rec + 1)
    r_start = find(iz_in >= iz_f, 1, 'first');
    if isempty(r_start), continue; end
    rows = r_start:nzi;
    xc = x_cur(rows, :); pxc = px_cur(rows, :); tr = trn_cur(rows, :);
    s_r0 = s_full(iz_f, :); sx_r0 = sx_full(iz_f, :);
    s_rm = 0.5 * (s_full(iz_f, :) + s_full(iz_f - 1, :));
    sx_rm = 0.5 * (sx_full(iz_f, :) + sx_full(iz_f - 1, :));

    u1 = min(max((xc - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    i1 = floor(u1); w1 = u1 - i1;
    s1 = s_r0(i1).*(1.0 - w1) + s_r0(i1 + 1).*w1;
    sx1 = sx_r0(i1).*(1.0 - w1) + sx_r0(i1 + 1).*w1;
    pz2_1 = s1.^2 - pxc.^2;
    tr = tr | (pz2_1 <= (s1 * cos_min).^2);
    pz1 = sqrt(max(pz2_1, (s1 * cos_min).^2));
    x_mid  = xc  + (0.5 * dx) * (pxc ./ pz1);
    px_mid = pxc + (0.5 * dx) * ((s1 .* sx1) ./ pz1);

    u2 = min(max((x_mid - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    i2 = floor(u2); w2 = u2 - i2;
    s2 = s_rm(i2).*(1.0 - w2) + s_rm(i2 + 1).*w2;
    sx2 = sx_rm(i2).*(1.0 - w2) + sx_rm(i2 + 1).*w2;
    pz2_2 = s2.^2 - px_mid.^2;
    tr = tr | (pz2_2 <= (s2 * cos_min).^2);
    pz2 = sqrt(max(pz2_2, (s2 * cos_min).^2));
    xn  = xc  + dx * (px_mid ./ pz2);
    pxn = pxc + dx * ((s2 .* sx2) ./ pz2);

    xn(tr) = xc(tr); pxn(tr) = pxc(tr);
    x_cur(rows, :) = xn; px_cur(rows, :) = pxn; trn_cur(rows, :) = tr;
end

above = (iz_in <= iz_rec);
if any(above)
    x_cur(above, :) = x_init(above, :); px_cur(above, :) = px_init(above, :); trn_cur(above, :) = false;
end
xmir_2d = x_cur; px_surf_2d = px_cur; turned_2d = trn_cur;
end

%% ========================================================================
%  Helmholtz Solvers, Noise Estimation, Anchor & Wrap-Free Scoring
%  ========================================================================
function vc = make_visco_vel(v_real, Q_est, f, fref, npml, mode, w_amp)
if nargin < 7 || isempty(w_amp), w_amp = 1.0; end
[nz, nx] = size(v_real);
in_mask = false(nz, nx);
in_mask((npml+1):(nz-npml), (npml+1):(nx-npml)) = true;
invQ = zeros(nz, nx);
finQ = isfinite(Q_est) & (Q_est > 0);
invQ(finQ) = 1.0 ./ double(Q_est(finQ));
ds_disp = -(invQ / pi) * log(max(f, 1e-6) / fref);
re_fac  = min(max(1.0 + ds_disp, 0.5), 2.0);
ds_att  = (0.5 * w_amp) * invQ;
ds_att(~in_mask) = 0.0;
switch mode
    case 'acoustic', vc = double(v_real);
    case 'disp',     vc = double(v_real) ./ re_fac;
    case 'att',      vc = double(v_real) ./ (re_fac - 1i * ds_att);
    case 'comp',     vc = double(v_real) ./ (re_fac + 1i * ds_att);
    otherwise,       error('Unknown viscoacoustic mode: %s', mode);
end
end

function A = helm_op_visco(vc, v_real, f, P)
[nz, nx] = size(vc); h = P.dx; w = 2*pi*f; np = P.npml; L = np*h;
s0 = 3.0 * max(double(v_real(:))) * log(1e4) / (2.0 * L);
Az = lap1_visco(nz, np, h, w, s0, L);
Bx = lap1_visco(nx, np, h, w, s0, L);
A  = kron(speye(nx), Az) + kron(Bx, speye(nz)) + spdiags((w ./ vc(:)).^2, 0, nz*nx, nz*nx);
end

function D = lap1_visco(n, np, h, w, s0, L)
d = @(y) min(max(max(np+1-y, y-(n-np)), 0), np) * h;
s = @(y) 1.0 - 1i * s0 * (d(y)/L).^2 / w;
i = (1:n)'; si = s(i); sp = s(i+0.5); sm = s(i-0.5);
pml = d(i)>0 | d(i-1)>0 | d(i+1)>0 | d(i-2)>0 | d(i+2)>0;
c_m = 1.0 ./ (si .* sm) / h^2;
c_p = 1.0 ./ (si .* sp) / h^2;
c_0 = -(c_m + c_p);
e = ones(n, 1);
q = [-e/12, 4*e/3, -5*e/2, 4*e/3, -e/12] / h^2;
B = zeros(n, 5);
B(pml, 2) = c_m(pml); B(pml, 3) = c_0(pml); B(pml, 4) = c_p(pml);
B(~pml, :) = q(~pml, :);
r = []; c = []; vals = []; off = -2:2;
for k = 1:5
    j = i + off(k); ok = j >= 1 & j <= n & B(:, k) ~= 0;
    r = [r; i(ok)]; c = [c; j(ok)]; vals = [vals; B(ok, k)]; %#ok<AGROW>
end
D = sparse(r, c, vals, n, n);
end

function U = solve_helm_shot(L, Uf, Pp, Qq, R, b)
U = Qq * (Uf \ (L \ (Pp * (R \ b))));
end

function V = solve_helm_adj(L, Uf, Pp, Qq, R, b, dx)
V = -(R \ (Pp' * (L' \ (Uf' \ (Qq' * b))))) / dx^2;
end

function [EPS_tr, shot_sgn] = make_block_signs(shot_of, rec_ix, ns, B, flip_seed)
ntrace = numel(shot_of);
if B == 1
    rng(flip_seed, 'twister');
    EPS_tr = single(2*(rand(ntrace, 1) > 0.5) - 1);
    shot_sgn = [];
elseif B >= 300
    rng(flip_seed + B, 'twister');
    shot_sgn = single(2*(rand(ns, 1) > 0.5) - 1);
    EPS_tr = shot_sgn(shot_of(:));
else
    nper = accumarray(shot_of(:), 1, [ns 1]);
    nb = ceil(max(nper) / B);
    rng(flip_seed + B, 'twister');
    s = single(2*(rand(nb, ns) > 0.5) - 1);
    blk = zeros(ntrace, 1);
    for k = 1:ns
        t = find(shot_of == k); [~, o] = sort(rec_ix(t));
        r = zeros(numel(t), 1); r(o) = 1:numel(t); blk(t) = ceil(r / B);
    end
    EPS_tr = s(sub2ind([nb ns], blk, shot_of(:)));
    shot_sgn = [];
end
end

function iv = band_inv_snr(I_mat, If_mat, freqs, nzi, nxi, dx, band_hz, box_m, cap)
if nargin < 9, cap = 1e3; end
[nin, nf] = size(I_mat); bw = max(1, round(box_m / dx));
iv = zeros(nin, nf, 'single');
for j = 1:nf
    bnd = abs(freqs - freqs(j)) <= band_hz + 1e-9;
    p  = box_pow(sum(double(I_mat(:, bnd)), 2),  nzi, nxi, bw);
    pf = box_pow(sum(double(If_mat(:, bnd)), 2), nzi, nxi, bw);
    iv(:, j) = single(min(pf ./ max(p - pf, realmin('single')), cap));
end
end

function [iv1, iv3] = band_inv_snr_hann(I, If1, If3, freqs, nzi, nxi, dx, band_hz, box_m, snr_min)
if nargin < 8 || isempty(band_hz), band_hz = 5.0; end
if nargin < 9 || isempty(box_m),   box_m   = 400.0; end
if nargin < 10 || isempty(snr_min), snr_min = 1e-3; end
bw  = max(1, round(box_m / dx));
nf  = numel(freqs);
nin = size(I, 1);
iv1 = zeros(nin, nf, 'single');
iv3 = zeros(nin, nf, 'single');
df_tap = band_hz + 0.5;
for jf = 1:nf
    bnd = abs(freqs - freqs(jf)) <= band_hz + 1e-9;
    wh  = (0.5 * (1.0 + cos(pi * (freqs(bnd) - freqs(jf)) / df_tap)))';
    p   = box_pow(double(I(:, bnd))   * wh, nzi, nxi, bw);
    pf1 = box_pow(double(If1(:, bnd)) * wh, nzi, nxi, bw);
    pf3 = box_pow(double(If3(:, bnd)) * wh, nzi, nxi, bw);
    iv1(:, jf) = single(min(max(pf1 ./ max(p - pf1, 1e-12), snr_min), 1.0/snr_min));
    iv3(:, jf) = single(min(max(pf3 ./ max(p - pf3, 1e-12), snr_min), 1.0/snr_min));
end
end

function [iv_eb, w_eb, iv3_deb] = est_eb_v2(iv1, iv300, n_eff, eps_min)
if nargin < 4 || isempty(eps_min), eps_min = 1e-3; end
eps_r    = eps_min / (1.0 + eps_min);
lambda_g = 1.0 / double(max(n_eff, 2.0));
sigma2_g = 2.0 / double(max(n_eff, 2.0));
iv1_d   = max(double(iv1), eps_min);
iv3_deb = max((1.0 - lambda_g) * double(iv300) - lambda_g, eps_min);
r1 = iv1_d   ./ (1.0 + iv1_d);
r3 = iv3_deb ./ (1.0 + iv3_deb);
Delta_r = max(0.0, median(log(r3 ./ max(r1, eps_r)), 1));
w_eb    = max(0.0, 1.0 - sigma2_g ./ (Delta_r.^2 + 1e-12));
iv_eb   = single((iv1_d .^ (1.0 - w_eb)) .* (iv3_deb .^ w_eb));
iv3_deb = single(iv3_deb);
end

function iv = true_inv_snr(Is_mat, In_mat, freqs, nzi, nxi, dx, band_hz, box_m, cap)
if nargin < 9, cap = 1e3; end
[nin, nf] = size(Is_mat); bw = max(1, round(box_m / dx));
iv = zeros(nin, nf, 'single');
for j = 1:nf
    bnd = abs(freqs - freqs(j)) <= band_hz + 1e-9;
    ps = box_pow(sum(double(Is_mat(:, bnd)), 2), nzi, nxi, bw);
    pn = box_pow(sum(double(In_mat(:, bnd)), 2), nzi, nxi, bw);
    iv(:, j) = single(min(pn ./ max(ps, realmin('single')), cap));
end
end

function y = box_pow(v, nzi, nxi, bw)
y = reshape(v, nzi, nxi).^2;
y = movmean(movmean(y, bw, 1), bw, 2);
y = y(:);
end

function [W_eq, beta_anc, eff_tstar_ms] = fit_psae(freqs, S_anc, f_fit_range, f_mid)
fm = (freqs >= f_fit_range(1)) & (freqs <= f_fit_range(2));
p = polyfit(freqs(fm), log(max(S_anc(fm), 1e-30)), 1);
beta_anc = p(1);
eff_tstar_ms = -beta_anc / pi * 1e3;
W_eq = exp(-beta_anc * (freqs - f_mid));
end

function m = weighted_median(vals, wts, w_floor)
if nargin < 3 || isempty(w_floor), w_floor = 1e-4; end
v = double(vals(:));
w = double(wts(:));
if numel(v) ~= numel(w)
    error('weighted_median: size mismatch (%d vs %d)', numel(v), numel(w));
end
fin = isfinite(v) & isfinite(w) & (w >= 0.0);
v = v(fin); w = w(fin);
if isempty(v), m = NaN; return; end
w_eff = max(w - double(w_floor), 0.0);
if sum(w_eff) <= 0.0
    if sum(w) > 0.0, w_eff = w; else, w_eff = ones(size(v)); end
end
pos = w_eff > 0.0;
v = v(pos); w_eff = w_eff(pos);
[vs, ord] = sort(v);
ws = w_eff(ord);
cw = cumsum(ws) / sum(ws);
idx_half = find(abs(cw - 0.5) <= 1e-12, 1, 'first');
if ~isempty(idx_half) && idx_half < numel(vs)
    m = 0.5 * (vs(idx_half) + vs(idx_half + 1));
else
    idx = find(cw > 0.5, 1, 'first');
    if isempty(idx), idx = numel(vs); end
    m = vs(idx);
end
end

function [idx, ww] = tab_idx(ts_m, dxg, ntab_m2)
u = ts_m / dxg; i0 = min(max(floor(u), 0), ntab_m2); ww = u - i0; idx = int32(i0) + 1;
end

function y = prep_image(v, nzi, nxi, z_in, dx, bg_sigma_m, z_mute_m)
y = reshape(double(v), nzi, nxi);
s = bg_sigma_m / dx; m = ceil(3 * s);
h = exp(-0.5 * ((-m:m) / s).^2); h = h / sum(h);
yp = [repmat(y(1,:), m, 1); y; repmat(y(end,:), m, 1)];
y = y - conv2(h', 1, yp, 'valid');
y(z_in < z_mute_m, :) = 0;
end

function fr = steep_smile_frac(A_mid, dx, deg_cut, k_lo_cyckm, k_hi_cyckm)
if nargin < 3, deg_cut = 25.0; end
if nargin < 4, k_lo_cyckm = 3.0; end
if nargin < 5, k_hi_cyckm = 25.0; end
[nz, nx] = size(A_mid);
win = hann(nz) * hann(nx)';
F2 = abs(fftshift(fft2(A_mid .* win))).^2;
kz = ((-floor(nz/2)):(ceil(nz/2)-1))' / (nz * dx);
kx = ((-floor(nx/2)):(ceil(nx/2)-1))  / (nx * dx);
[KZ, KX] = ndgrid(kz, kx); k_mag = sqrt(KX.^2 + KZ.^2);
in_band = (k_mag >= k_lo_cyckm / 1000) & (k_mag <= k_hi_cyckm / 1000);
steep = in_band & (abs(KX) > tand(deg_cut) * max(abs(KZ), 1e-9));
fr = sum(F2(steep), 'all') / max(sum(F2(in_band), 'all'), 1e-30);
end

function [bw10, cen] = res_band(A_res, dx, nfft)
if nargin < 3, nfft = 256; end
kz = (0:nfft/2) / (nfft * dx) * 1000;
s = mean(abs(fft(A_res .* hann(size(A_res, 1)), nfft, 1)), 2);
s = s(1:nfft/2+1)';
[mx, i] = max(s); t = mx * 10^(-10/20);
l = find(s(1:i) < t, 1, 'last'); if isempty(l), l = 1; end
h = i - 1 + find(s(i:end) < t, 1); if isempty(h), h = numel(s); end
bw10 = [kz(l), kz(h)];
cen = sum(kz .* (s.^2)) / max(sum(s.^2), 1e-30);
end

function y = bp_z(r, dz, lo, hi)
n = 2^nextpow2(4 * numel(r));
R = fft(r, n); k = abs([0:n/2, -n/2+1:-1]') / (n * dz) * 1000;
y = real(ifft(R .* (k >= lo & k <= hi))); y = y(1:numel(r));
end

function w = load_well(fn, z, x)
fid = fopen(fn); a = fread(fid, Inf, 'single'); fclose(fid);
a = reshape(a, 4, [])';
w.zw = double(a(:, 1)); w.sw = double(a(:, 2)); w.rw = double(a(:, 4));
w.dzw = median(diff(w.zw));
w.z_grid = double(z(:));
w.x_grid = double(x(:)');
[~, w.iz] = min(abs(w.z_grid - w.zw'), [], 1);
w.ix = arrayfun(@(xv) find(abs(w.x_grid - xv) == min(abs(w.x_grid - xv)), 1), w.sw);
end

function [best_cc, best_lag_m, zero_cc, tr_best_b, trunc_info] = well_tie_full(A, w, rb, dx_grid, lo, hi, half_avg_m, max_lag_m)
if nargin < 7 || isempty(half_avg_m), half_avg_m = 20.0; end
if nargin < 8 || isempty(max_lag_m),  max_lag_m  = 30.0; end
[nz_a, nx_a] = size(A);
nw = numel(w.zw);
rb = double(rb(:));
if nw == 0 || numel(rb) ~= nw
    error('well_tie_full: invalid well/reflectivity length (%d vs %d)', nw, numel(rb));
end
if isfield(w, 'z_grid') && ~isempty(w.z_grid)
    z_grid = double(w.z_grid(:));
else
    z_grid = ((1:nz_a)' - 1) * double(dx_grid);
end
dz_g = median(diff(z_grid));
na = round(half_avg_m / dx_grid);

A_col = zeros(nz_a, nw);
for i = 1:nw
    ix0 = max(w.ix(i) - na, 1);
    ix1 = min(w.ix(i) + na, nx_a);
    A_col(:, i) = mean(double(A(:, ix0:ix1)), 2);
end

ns_ = round(max_lag_m / w.dzw);
col_idx = (1:nw)';
best_cc = -Inf; best_lag_m = 0.0; zero_cc = NaN;
tr_best_b = zeros(nw, 1); tr0_b = zeros(nw, 1);

for L = -ns_:ns_
    lag_m = L * w.dzw;
    zq = w.zw(:) - lag_m;
    if any(zq < z_grid(1) - 1e-6) || any(zq > z_grid(end) + 1e-6)
        continue;
    end
    fz  = (zq - z_grid(1)) / dz_g + 1.0;
    iz0 = min(max(floor(fz), 1), nz_a - 1);
    wz  = min(max(fz - iz0, 0.0), 1.0);
    iz1 = iz0 + 1;
    lin0 = sub2ind([nz_a, nw], iz0, col_idx);
    lin1 = sub2ind([nz_a, nw], iz1, col_idx);
    tr_L = A_col(lin0) .* (1.0 - wz) + A_col(lin1) .* wz;
    tr_L_b = bp_z(tr_L, w.dzw, lo, hi);
    c = cc(tr_L_b, rb);
    if L == 0
        zero_cc = c;
        tr0_b = tr_L_b;
    end
    if c > best_cc
        best_cc = c;
        best_lag_m = lag_m;
        tr_best_b = tr_L_b;
    end
end

trunc_best_cc = -Inf; trunc_best_lag_m = 0.0; trunc_best_n = nw; trunc_min_n = nw;
min_ov_req = min(5, nw);
for L = -ns_:ns_
    if L == 0
        tr_sub = tr0_b; rb_sub = rb;
    elseif L > 0
        if nw - L < min_ov_req, continue; end
        tr_sub = tr0_b(1:(nw - L));
        rb_sub = rb((1 + L):nw);
    else
        k_sh = -L;
        if nw - k_sh < min_ov_req, continue; end
        tr_sub = tr0_b((1 + k_sh):nw);
        rb_sub = rb(1:(nw - k_sh));
    end
    n_ov = numel(tr_sub);
    if n_ov < trunc_min_n, trunc_min_n = n_ov; end
    ct = cc(tr_sub, rb_sub);
    if ct > trunc_best_cc
        trunc_best_cc = ct;
        trunc_best_lag_m = L * w.dzw;
        trunc_best_n = n_ov;
    end
end
trunc_info = struct('best_cc', trunc_best_cc, 'best_lag_m', trunc_best_lag_m, ...
                    'zero_cc', zero_cc, 'best_overlap_n', trunc_best_n, 'min_overlap_n', trunc_min_n);
end

function [cc_up, cc_lo] = well_tie_split(tr_aligned_b, w, rb, z_split_m)
tr_aligned_b = double(tr_aligned_b(:));
rb = double(rb(:));
up = w.zw(:) < z_split_m;
lo = w.zw(:) >= z_split_m;
cc_up = cc(tr_aligned_b(up), rb(up));
cc_lo = cc(tr_aligned_b(lo), rb(lo));
end

function t = cos_taper(x, x0, x1)
u = min(max((x - x0) / max(x1 - x0, 1e-12), 0), 1);
t = 0.5 - 0.5 * cos(pi * u);
end

function B = smooth2d(A, sig)
r = max(1, ceil(3 * sig));
g = exp(-0.5 * ((-r:r) / sig).^2); g = g / sum(g);
Ap = [repmat(A(1,:), r, 1); A; repmat(A(end,:), r, 1)];
B1 = conv2(g', 1, Ap, 'valid');
B1p = [repmat(B1(:,1), 1, r), B1, repmat(B1(:,end), 1, r)];
B = conv2(1, g, B1p, 'valid');
end

function yh = highpass_kz(y, dx, kz_cut)
n = 2^nextpow2(2 * size(y, 1));
Y = fft(y, n, 1); kz = abs([0:n/2, -n/2+1:-1]') / (n * dx) * 1000;
g = 0.5 - 0.5 * cos(pi * min(max((kz - (kz_cut - 2)) / 4, 0), 1));
yh = real(ifft(Y .* g, n, 1)); yh = yh(1:size(y, 1), :);
end

function s = score_e1(a, r, iz, ix)
rr = r(iz, ix); c0 = cc(a(iz, ix), rr); cl = c0; nz = size(a, 1);
for L = [-2 -1 1 2]
    cl = max(cl, cc(a(min(max(iz + L, 1), nz), ix), rr));
end
s = 0.5 * (c0 + cl);
end

function c = cc(a, b)
a = a(:) - mean(a(:)); b = b(:) - mean(b(:));
c = (a' * b) / max(sqrt((a' * a) * (b' * b)), 1e-30);
end
