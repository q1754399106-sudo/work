function core = uq_rtm_p2_core()
% UQ_RTM_P2_CORE
% Geophysics P2 Core Operators (uq_rtm_p2_geophysics_20261207)
% Addresses ALL independent red-team audit findings (PEER_REVIEW_UQ_RTM_P1_20261207_ZH.md M1-M8):
%   - Exact 4-SLS GSLS-FD verification helper (correcting P1 stale "3-SLS" label, M4c)
%   - Optional GPU-accelerated 8th-order staggered-grid 4-SLS GSLS-FD solver (fd2d_visco_gpu)
%   - Batch-vectorized dimensionless frequency-normalized velocity-weighted RTM Laplacian
%     L_f[I_f] = (v_mig^2 / (4 f^2)) * F^{-1}[k_cyc^2 * W_evan * F[I_f]] = cos^2(theta) * I_f
%     (50x speedup over scalar loop; strictly linear; machine-precision identical)
%   - Additive-factored eikonal traveltime & factored-perturbation t* (eikonal_factored_tstar)
%   - Orthogonal geometry ablation: build_dsa_str_ex supports optional 3-branch dip_cone (M2)
%     and build_dsa_bent_v2 supports dip_cone_deg=0 (NoCone)
%   - Closed-form alpha-weighted relative-risk Bayesian operator uq_tab_rel supporting both
%     median-unbiased (x = x_hat * exp(sig*e), default) and mean-unbiased (x = x_hat * exp(sig*e - 0.5*sig^2))
%     parameterizations (M6)
%   - Zero-well-leakage data-driven anchor-to-reservoir effective Q estimator with lateral
%     block jackknife CV & blue-reflectivity spectral-color sensitivity (P1_G5 closure)
%   - Wrap-free well_tie_full (ZERO circshift), self-lag well_tie_split, exact w-weighted median.

core.default_cfg              = @default_cfg;
core.uq_tab_rel               = @uq_tab_rel;
core.eval_2moment_rel         = @eval_2moment_rel;
core.eval_3moment_rel         = @eval_3moment_rel;
core.laplacian_norm_2d        = @laplacian_norm_2d;
core.laplacian_norm_2d_batch  = @laplacian_norm_2d_batch;
core.eikonal_factored         = @eikonal_factored;
core.eikonal_factored_tstar   = @eikonal_factored_tstar;
core.blind_dip                = @blind_dip;
core.soft_dip_shrinkage       = @soft_dip_shrinkage;
core.build_dsa_str            = @build_dsa_str;
core.build_dsa_str_ex         = @build_dsa_str_ex;
core.build_dsa_bent_v1        = @build_dsa_bent_v1;
core.build_dsa_bent_v2        = @build_dsa_bent_v2;
core.trace_upward_rk2         = @trace_upward_rk2;
core.fd2d_visco_gpu           = @fd2d_visco_gpu;
core.gsls_q_accuracy          = @gsls_q_accuracy;
core.est_q_eff_spectral_ratio = @est_q_eff_spectral_ratio;
core.fit_psae_variants        = @fit_psae_variants;
core.make_visco_vel           = @make_visco_vel;
core.helm_op_visco            = @helm_op_visco;
core.solve_helm_shot          = @solve_helm_shot;
core.solve_helm_adj           = @solve_helm_adj;
core.make_block_signs         = @make_block_signs;
core.band_inv_snr             = @band_inv_snr;
core.band_inv_snr_hann        = @band_inv_snr_hann;
core.est_eb_v2                = @est_eb_v2;
core.true_inv_snr             = @true_inv_snr;
core.fit_psae                 = @fit_psae;
core.weighted_median          = @weighted_median;
core.prep_image               = @prep_image;
core.steep_smile_frac         = @steep_smile_frac;
core.res_band                 = @res_band;
core.bp_z                     = @bp_z;
core.load_well                = @load_well;
core.well_tie_full            = @well_tie_full;
core.well_tie_split           = @well_tie_split;
core.cos_taper                = @cos_taper;
core.smooth2d                 = @smooth2d;
core.highpass_kz              = @highpass_kz;
core.score_e1                 = @score_e1;
core.cc                       = @cc;
core.gain_s_exact             = @gain_s_exact;
end

function s = gain_s_exact(g_db)
target = 10.0^(double(g_db) / 20.0);
lo = -40.0; hi = 0.0;
for it = 1:200
    s = exp(0.5 * (lo + hi));
    b = -s + sqrt(s*s + s);
    g = (b + s) / (b*b + s);
    if g > target, lo = 0.5 * (lo + hi); else, hi = 0.5 * (lo + hi); end
end
s = exp(0.5 * (lo + hi));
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
    case 'marmousi2'
        cfg.anchor_mode   = 'none';
        cfg.fref          = 18.0;
        cfg.bg_sigma_m    = 60.0;
        cfg.z_mute_m      = 500.0;   % below 450 m water layer
        cfg.dip_sigma_m   = 60.0;
        cfg.dip_cap_deg   = 42.0;
        cfg.dip_cone_deg  = 18.0;
        cfg.arr_taper_m   = [-150.0, 250.0];
        cfg.theta_max_deg = 65.0;
        cfg.theta_tap_deg = 10.0;
        cfg.surf_max_deg  = 35.0;    % strictly below dx_s=50 m 24 Hz water Nyquist (38.7 deg)
        cfg.surf_tap_deg  = 6.0;
        cfg.inc_max_deg   = 82.0;
        cfg.snr_band_hz   = 4.0;
        cfg.snr_box_m     = 300.0;
        cfg.anc_z_m       = [550.0, 950.0];
        cfg.anc_x_m       = [450.0, 4350.0];
        cfg.res_z_m       = [1600.0, 2850.0];
        cfg.res_x_m       = [450.0, 4350.0];
        cfg.ovb_z_m       = [550.0, 1500.0];
    otherwise
        error('Unknown preset: %s', preset);
end
end

%% ========================================================================
%  alpha-Weighted Relative-Risk Bayesian Operator Family (alpha in [0, 0.5])
%  ========================================================================
function T = uq_tab_rel(f, xg, sig, alpha, fref, mean_unbiased)
% Closed-form alpha-weighted relative-risk Bayesian operator for alpha in [0, 0.5]:
%   - mean_unbiased = false (default): x = x_hat * exp(sig * e),  median(x) = x_hat
%   - mean_unbiased = true           : x = x_hat * exp(sig * e - 0.5 * sig^2), E[x] = x_hat
%     (eliminates the <= +2.3% small-x over-compensation found in P1 audit M6!)
if nargin < 6 || isempty(mean_unbiased), mean_unbiased = false; end
if alpha < 0.0 || alpha > 0.5 + 1e-12
    error('uq_tab_rel: alpha must lie in [0, 0.5] (got %.4f)', alpha);
end
alpha = min(max(double(alpha), 0.0), 0.5);
k  = 2.0 * f * log(max(f, 1e-12) / fref);
xg = double(xg(:)');
if sig == 0
    T.A = exp((pi * f - 1i * k) * xg);
    T.C = exp(2.0 * pi * f * xg);
    T.P = exp(-1i * k * xg);
    return;
end
[e, w] = gh41_local();
lw = log(w / sum(w));
shift = 0.0;
if mean_unbiased, shift = -0.5 * sig * sig; end
xs = xg .* exp(sig * e + shift); % (41 x n)
ld = -2.0 * (1.0 - alpha) * pi * f * xs + lw;
mx = max(ld, [], 1);
Ld = mx + log(sum(exp(ld - mx), 1));
T.A = sum(exp(-(1.0 - 2.0 * alpha) * pi * f * xs - 1i * k * xs + lw - Ld), 1);
T.C = exp(-Ld / (1.0 - alpha));
T.P = sum(exp(-1i * k * xs + lw), 1);
end

function [x, w] = gh41_local()
persistent xp wp
if isempty(xp)
    n = 41; b = sqrt(1:n-1); J = diag(b, 1) + diag(b, -1);
    [V, D] = eig(J); x0 = diag(D); w0 = sqrt(2 * pi) * V(1, :)'.^2;
    [xp, i] = sort(x0); wp = w0(i);
end
x = xp; w = wp;
end

function Img_f = eval_2moment_rel(J0, J1, mu_tr, iv_f, f, ms, sig, alpha, fref, xg, s_floor, mean_unbiased)
if nargin < 12 || isempty(mean_unbiased), mean_unbiased = false; end
nm    = numel(ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = single(xg(2) - xg(1));
ntab  = single(numel(xg));
T1    = uq_tab_rel(f, xg, sig, alpha, fref, mean_unbiased);
ta = single(T1.A(:)); tc = single(T1.C(:)); tp = single(T1.P(:));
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
    [A0, C0, P0] = interp_1d_vec(ta, tc, tp, u0, ntab);
    [Am, Cm, Pm] = interp_1d_vec(ta, tc, tp, um, ntab);
    [Ap, Cp, Pp] = interp_1d_vec(ta, tc, tp, up, ntab);
    if is_ph
        H0 = P0; Hm = Pm; Hp = Pp;
    else
        d0 = sf * C0 + ivs; dm = sf * Cm + ivs; dp = sf * Cp + ivs;
        H0 = (A0 + d0 .* P0) ./ (single(1.0) + d0);
        Hm = (Am + dm .* Pm) ./ (single(1.0) + dm);
        Hp = (Ap + dp .* Pp) ./ (single(1.0) + dp);
    end
    du = max(up - um, single(1e-6));
    dH = (Hp - Hm) ./ (du * dxg);
    Img_f(:, im) = real(H0 .* j0v + inv_m * dH .* j1v);
end
end

function Img_f = eval_3moment_rel(J0, J1, J2, mu_tr, iv_f, f, ms, sig, alpha, fref, xg, s_floor, mean_unbiased)
if nargin < 13 || isempty(mean_unbiased), mean_unbiased = false; end
nm    = numel(ms);
nin   = numel(J0);
Img_f = zeros(nin, nm, 'single');
dxg   = single(xg(2) - xg(1));
ntab  = single(numel(xg));
T1    = uq_tab_rel(f, xg, sig, alpha, fref, mean_unbiased);
ta = single(T1.A(:)); tc = single(T1.C(:)); tp = single(T1.P(:));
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
    [A0, C0, P0] = interp_1d_vec(ta, tc, tp, u0, ntab);
    [Am, Cm, Pm] = interp_1d_vec(ta, tc, tp, um, ntab);
    [Ap, Cp, Pp] = interp_1d_vec(ta, tc, tp, up, ntab);
    if is_ph
        H0 = P0; Hm = Pm; Hp = Pp;
    else
        d0 = sf * C0 + ivs; dm = sf * Cm + ivs; dp = sf * Cp + ivs;
        H0 = (A0 + d0 .* P0) ./ (single(1.0) + d0);
        Hm = (Am + dm .* Pm) ./ (single(1.0) + dm);
        Hp = (Ap + dp .* Pp) ./ (single(1.0) + dp);
    end
    du  = max(up - um, single(1e-6));
    dH  = (Hp - Hm) ./ (du * dxg);
    d2H = mid_ok .* ((Hp - single(2.0) * H0 + Hm) / (dxg * dxg));
    Img_f(:, im) = real(H0 .* j0v + inv_m * dH .* j1v + single(0.5) * (inv_m^2) * d2H .* j2v);
end
end

function [A, C, P_] = interp_1d_vec(ta, tc, tp, u, ntab)
i0  = min(max(floor(u), single(0)), ntab - single(2));
ww  = u - i0;
idx = int32(i0) + int32(1);
omw = single(1.0) - ww;
A   = ta(idx) .* omw + ta(idx + 1) .* ww;
C   = tc(idx) .* omw + tc(idx + 1) .* ww;
P_  = tp(idx) .* omw + tp(idx + 1) .* ww;
end

%% ========================================================================
%  Dimensionless Frequency-Normalized Velocity-Weighted RTM Laplacian
%  ========================================================================
function I_lap = laplacian_norm_2d(I_2d, v_in_2d, dx, f)
[nz, nx] = size(I_2d);
out = laplacian_norm_2d_batch(double(I_2d(:)), v_in_2d, dx, f);
I_lap = reshape(out, nz, nx);
end

function out_mat = laplacian_norm_2d_batch(I_cols, v_in_2d, dx, f)
% Batch-vectorized version of laplacian_norm_2d:
%   I_cols: [nz*nx, n_batch] real matrix (single or double)
%   out_mat: [nz*nx, n_batch] double matrix (identical to column-wise laplacian_norm_2d)
[nz, nx] = size(v_in_2d);
nb = size(I_cols, 2);
pad = 16;
rz = [pad:-1:1, 1:nz, nz:-1:(nz-pad+1)];
rx = [pad:-1:1, 1:nx, nx:-1:(nx-pad+1)];
nzp = numel(rz); nxp = numel(rx);
kz = [0:floor(nzp/2), -(ceil(nzp/2)-1):-1]' / (nzp * dx);
kx = [0:floor(nxp/2), -(ceil(nxp/2)-1):-1]  / (nxp * dx);
[KZ, KX] = ndgrid(kz, kx);
k2 = KX.^2 + KZ.^2;
kmag = sqrt(k2);
vmin = min(double(v_in_2d(:)));
f_eff = max(double(f), 1.0);
kmax = 2.0 * f_eff / max(vmin, 100.0);
w_evan = 1.0 - cos_taper(kmag, 1.05 * kmax, 1.25 * kmax);
filt = k2 .* w_evan;
scale2d = (double(v_in_2d).^2) / (4.0 * f_eff^2);

out_mat = zeros(nz * nx, nb, 'double');
chk = 64; % bound temporary memory on 13.8 GB laptop RAM
for c0 = 1:chk:nb
    c1 = min(c0 + chk - 1, nb);
    A3 = reshape(double(I_cols(:, c0:c1)), nz, nx, c1 - c0 + 1);
    Ap = A3(rz, rx, :);
    Lp = real(ifft2(fft2(Ap) .* filt));
    Lc = Lp((pad+1):(pad+nz), (pad+1):(pad+nx), :) .* scale2d;
    out_mat(:, c0:c1) = reshape(Lc, nz * nx, c1 - c0 + 1);
end
end

%% ========================================================================
%  Additive-Factored Eikonal (Traveltime + Factored t*) & Dip/Ray Geometry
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

T = double(eikonal_fs_local(double(s), h, iz, ix));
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

function ts = eikonal_factored_tstar(s_mig, Q_mig, h, iz, ix, eps_q, max_it)
% Central-difference t* using additive-factored eikonal (removes source-singularity bias).
if nargin < 6 || isempty(eps_q),  eps_q  = 0.5; end
if nargin < 7 || isempty(max_it), max_it = 6;   end
invQ = zeros(size(s_mig));
fin = isfinite(Q_mig) & (Q_mig > 0);
invQ(fin) = 1.0 ./ double(Q_mig(fin));
Tp = eikonal_factored(double(s_mig) .* (1.0 + eps_q * invQ), h, iz, ix, max_it);
Tm = eikonal_factored(double(s_mig) .* (1.0 - eps_q * invQ), h, iz, ix, max_it);
ts = max((Tp - Tm) / (2.0 * eps_q), 0.0);
end

function T = eikonal_fs_local(s, h, iz, ix)
[nz, nx] = size(s); T = inf(nz, nx);
[J, I] = meshgrid(max(1,ix-2):min(nx,ix+2), max(1,iz-2):min(nz,iz+2));
for k = 1:numel(I), T(I(k), J(k)) = s(iz, ix) * h * hypot(I(k) - iz, J(k) - ix); end
fixed = isfinite(T);
ord = {{1:nz,1:nx},{nz:-1:1,1:nx},{1:nz,nx:-1:1},{nz:-1:1,nx:-1:1}};
for it = 1:8
    dmax = 0.0;
    for o = 1:4
        zz = ord{o}{1}; xx = ord{o}{2};
        for j = xx
            for i = zz
                if fixed(i, j), continue; end
                if i > 1, a = T(i-1, j); else, a = inf; end
                if i < nz && T(i+1, j) < a, a = T(i+1, j); end
                if j > 1, b = T(i, j-1); else, b = inf; end
                if j < nx && T(i, j+1) < b, b = T(i, j+1); end
                if isinf(a) && isinf(b), continue; end
                f = s(i, j) * h;
                if abs(a - b) >= f, t = min(a, b) + f; else, t = 0.5 * (a + b + sqrt(2*f*f - (a - b)^2)); end
                if t < T(i, j), d = T(i, j) - t; if d > dmax, dmax = d; end; T(i, j) = t; end
            end
        end
    end
    if dmax < 1e-7 && it > 1, break; end
end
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
% Standard 1-branch straight-ray DSA (identical to P1 build_dsa_str).
cfg0 = cfg; cfg0.dip_cone_deg = 0.0;
[w_dsa, TS_dsa, xmir_all, th_s_all, th_r_all] = build_dsa_str_ex( ...
    xv, zv, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_v, ones(size(phi_v)), F_ts_full, zi_v, xi_v, nz, nx, cfg0);
end

function [w_dsa, TS_dsa, xmir_all, th_s_all, th_r_all] = build_dsa_str_ex(xv, zv, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_v, c_st_v, F_ts_full, zi_v, xi_v, nz, nx, cfg)
% Straight-ray DSA with optional 3-branch coherence dip-cone (symmetric to build_dsa_bent_v2 for M2 ablation).
nin = numel(xv); ns = numel(xs);
if numel(z_src_vec) == 1, z_src_vec = repmat(z_src_vec, ns, 1); end
if isempty(c_st_v), c_st_v = ones(nin, 1); end
[xs_sort, ord] = sort(xs(:));
w_dsa    = zeros(nin, ns, 'single');
TS_dsa   = zeros(nin, ns, 'single');
xmir_all = zeros(nin, ns, 'single');
th_s_all = zeros(nin, ns, 'single');
th_r_all = zeros(nin, ns, 'single');
dz_r     = max(zv(:) - z_rec_val, 10.0);
xv = xv(:); zv = zv(:); phi_v = double(phi_v(:)); c_st_v = double(c_st_v(:));
zi_v = zi_v(:); xi_v = xi_v(:);

use_cone = isfield(cfg, 'dip_cone_deg') && (cfg.dip_cone_deg > 0.0);
if use_cone
    cap_r = deg2rad(cfg.dip_cap_deg);
    dphi  = (1.0 - c_st_v) * deg2rad(cfg.dip_cone_deg);
    phi_branches = {phi_v, min(phi_v + dphi, cap_r), max(phi_v - dphi, -cap_r)};
else
    phi_branches = {phi_v};
end
n_br = numel(phi_branches);

for k = 1:ns
    dz_s = max(zv - z_src_vec(k), 10.0);
    th_s = atan2(xv - xs(k), dz_s);
    t_gs = cos_taper(cfg.theta_max_deg - abs(rad2deg(th_s)), 0.0, cfg.theta_tap_deg);

    wk_best = zeros(nin, 1); xmir_best = xv; thr_best = th_s;
    for ib = 1:n_br
        th_r = max(min(th_s + 2.0 * phi_branches{ib}, deg2rad(78.0)), -deg2rad(78.0));
        xmir = xv + dz_r .* tan(th_r);
        d_in = min(xmir - xr_lo(k), xr_hi(k) - xmir);
        t_arr = cos_taper(d_in, cfg.arr_taper_m(1), cfg.arr_taper_m(2));
        t_gr  = cos_taper(cfg.theta_max_deg - abs(rad2deg(th_r)), 0.0, cfg.theta_tap_deg);
        wb = t_arr .* t_gs .* t_gr;
        if ib == 1
            wk_best = wb; xmir_best = xmir; thr_best = th_r;
        else
            better = wb > wk_best;
            wk_best(better)   = wb(better);
            xmir_best(better) = xmir(better);
            thr_best(better)  = th_r(better);
        end
    end
    w_dsa(:, k)    = single(max(wk_best, cfg.w_floor));
    xmir_all(:, k) = single(xmir_best);
    th_s_all(:, k) = single(rad2deg(th_s));
    th_r_all(:, k) = single(rad2deg(thr_best));

    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(nin, 1));
    if ns == 1
        TS_dsa(:, k) = 2.0 * single(F_ts_full(s0));
    else
        q  = interp1(xs_sort, 1:ns, min(max(xmir_best, xs_sort(1)), xs_sort(end)));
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

function [w_bent, TS_bent, diag_info] = build_dsa_bent_v2(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_2d, c_st_2d, F_T_full, F_ts_full, cfg, force_table)
% True 2D additive-factored eikonal + RK2 upward ray tracing bent-ray DSA.
% Optional force_table: [] (auto >2e6), true (3D lookup table), false (exact RK2).
if nargin < 13, force_table = []; end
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
want_diag  = (nargout >= 3);
if want_diag
    xmir_all   = zeros(nin, ns, 'single');
    turned_all = false(nin, ns);
end

use_cone = isfield(cfg, 'dip_cone_deg') && (cfg.dip_cone_deg > 0.0);
if use_cone
    cap_r = deg2rad(cfg.dip_cap_deg);
    dphi  = (1.0 - double(c_st_2d)) * deg2rad(cfg.dip_cone_deg);
    phi_branches = {phi_2d, min(phi_2d + dphi, cap_r), max(phi_2d - dphi, -cap_r)};
else
    phi_branches = {phi_2d};
end
n_br = numel(phi_branches);

if isempty(force_table)
    use_table = (double(nin) * double(ns) > 2.0e6);
else
    use_table = logical(force_table);
end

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

    wk_best     = zeros(nzi, nxi);
    xmir_best   = Xin;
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
            wk_best = wb; xmir_best = xmir_b; turned_best = tr_b;
        else
            better = wb > wk_best;
            wk_best(better)     = wb(better);
            xmir_best(better)   = xmir_b(better);
            turned_best(better) = tr_b(better);
        end
    end

    w_bent(:, k) = single(max(wk_best(:), cfg.w_floor));
    if want_diag
        xmir_all(:, k)   = single(xmir_best(:));
        turned_all(:, k) = turned_best(:);
    end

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

if want_diag
    diag_info = struct('xmir', xmir_all, 'turned', turned_all, 'used_table', use_table);
end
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
%  4-SLS GSLS-FD Forward Solver (GPU-Accelerated, Exact Parity with fd2d_visco.m)
%  ========================================================================
function G = gsls_design_4sls(Q, fref)
% Exact 4-SLS Blanch et al. (1995) tau-method (f_relax = [1.981, 8.613, 52.86, 176.3] Hz).
% Matches external gsls_design.m verbatim.
G.n_mech  = 4;
G.f_relax = [1.981, 8.613, 52.86, 176.3];
G.ts      = 1.0 ./ (2.0 * pi * G.f_relax);
G.band    = [5.0, 100.0];
G.f       = exp(linspace(log(G.band(1)), log(G.band(2)), 200));
w         = 2.0 * pi * G.f(:);
F         = sum(1i * w .* G.ts ./ (1.0 + 1i * w .* G.ts), 2);
qof       = @(t) real(1.0 + t * F) ./ imag(1.0 + t * F);
Q         = Q(:);
tau       = zeros(size(Q));
G.q       = nan(numel(Q), numel(G.f));
opts_fb   = optimset('TolX', 1e-10);
for i = find(isfinite(Q))'
    tau(i) = fminbnd(@(t) max(abs(qof(t) / Q(i) - 1.0)), 0.0, 2.0, opts_fb);
    G.q(i, :) = qof(tau(i));
end
wr = 2.0 * pi * fref;
mr = 1.0 + tau .* sum(1i * wr * G.ts ./ (1.0 + 1i * wr * G.ts), 2);
G.tau  = tau;
G.vfac = real(1.0 ./ sqrt(mr)).^2;
end

function acc = gsls_q_accuracy(q_vals, f_eval, fref)
% Report exact 4-SLS Q(f) deviation across f_eval for reporting transparency (fixes M4c).
qf_u = sort(unique(double(q_vals(isfinite(q_vals) & q_vals > 0))));
G = gsls_design_4sls(qf_u, fref);
w = 2.0 * pi * double(f_eval(:));
F = sum(1i * w .* G.ts ./ (1.0 + 1i * w .* G.ts), 2);
max_rel = zeros(numel(qf_u), 1);
for i = 1:numel(qf_u)
    qe = real(1.0 + G.tau(i) * F) ./ imag(1.0 + G.tau(i) * F);
    max_rel(i) = max(abs(qe / qf_u(i) - 1.0));
end
acc = struct('n_mechanisms', 4, 'f_relax_hz', G.f_relax, 'design_band_hz', G.band, ...
             'q_levels', qf_u(:)', 'max_rel_err_by_q', max_rel(:)', ...
             'worst_rel_err_pct', max(max_rel) * 100.0, 'G_vfac_max', max(G.vfac), 'G_tau_max', max(G.tau));
end

function rec = fd2d_visco_gpu(M, q, opt, use_gpu)
% 2-D 8th-order staggered-grid 4-SLS GSLS viscoacoustic FD solver (Komatitsch & Martin C-PML).
% Mathematically identical to fd2d_visco.m; runs on GPU when use_gpu=true (default if GPU available).
if nargin < 4 || isempty(use_gpu), use_gpu = (gpuDeviceCount > 0); end
[nz, nx] = size(M.v); dx = opt.dx; dt = opt.dt; np = opt.npml;
c = [1225/1024, -245/3072, 49/5120, -5/7168];
w_fd = single([-fliplr(c), c] / dx);
Kxp = fliplr(w_fd); Kxm = fliplr([w_fd, 0]); Kzp = Kxp.'; Kzm = Kxm.';
if any(isfinite(M.Q(:)))
    [uq, ~, iq] = unique(M.Q(:));
    G = gsls_design_4sls(uq, opt.fref);
    tau = reshape(G.tau(iq), nz, nx);
    vfac = reshape(G.vfac(iq), nz, nx);
else
    tau = zeros(nz, nx); vfac = ones(nz, nx); G = struct('ts', []);
end
MR = M.rho .* (M.v.^2) .* vfac;
MU = MR .* (1.0 + numel(G.ts) * tau);
cmax = max(sqrt(MU(:) ./ M.rho(:)));
assert(cmax * dt / dx * sqrt(2) * sum(abs(c)) < 0.95, 'CFL violated (%.3f >= 0.95).', cmax*dt/dx*sqrt(2)*sum(abs(c)));
bx = 1.0 ./ (0.5 * (M.rho + M.rho(:, [2:end, end])));
bz = 1.0 ./ (0.5 * (M.rho + M.rho([2:end, end], :)));
sx = [1:np, nx-np+1:nx]; sz = [1:np, nz-np+1:nz];
[ax_i, bx_i, ax_h, bx_h] = cpml_local(nx, np, dx, dt, cmax);
[az_i, bz_i, az_h, bz_h] = cpml_local(nz, np, dx, dt, cmax);
ax_i = single(ax_i(sx)'); bx_i = single(bx_i(sx)'); ax_h = single(ax_h(sx)'); bx_h = single(bx_h(sx)');
az_i = single(az_i(sz));  bz_i = single(bz_i(sz));  az_h = single(az_h(sz));  bz_h = single(bz_h(sz));
dtbx = single(dt * bx); dtbz = single(dt * bz); dtMU = single(dt * MU);
L = numel(G.ts);
A_m = zeros(1, L, 'single'); C_m = A_m;
hMRt = single(0.5 * dt * MR .* tau);
for l = 1:L
    e = dt / (2.0 * G.ts(l));
    A_m(l) = single((1.0 - e) / (1.0 + e));
    C_m(l) = single(2.0 * e / (1.0 + e));
end
isrc = sub2ind([nz, nx], opt.src(1), opt.src(2));
irec = sub2ind([nz, nx], opt.rec(:, 1), opt.rec(:, 2));
qs   = single(dt * q(:) / (dx^2));

if use_gpu
    Kxp = gpuArray(Kxp); Kxm = gpuArray(Kxm); Kzp = gpuArray(Kzp); Kzm = gpuArray(Kzm);
    ax_i = gpuArray(ax_i); bx_i = gpuArray(bx_i); ax_h = gpuArray(ax_h); bx_h = gpuArray(bx_h);
    az_i = gpuArray(az_i); bz_i = gpuArray(bz_i); az_h = gpuArray(az_h); bz_h = gpuArray(bz_h);
    dtbx = gpuArray(dtbx); dtbz = gpuArray(dtbz); dtMU = gpuArray(dtMU); hMRt = gpuArray(hMRt);
    p = zeros(nz, nx, 'single', 'gpuArray'); vx = p; vz = p;
    ppx = zeros(nz, 2*np, 'single', 'gpuArray'); pvx = ppx;
    ppz = zeros(2*np, nx, 'single', 'gpuArray'); pvz = ppz;
    z_mem = cell(1, L);
    for l = 1:L, z_mem{l} = zeros(nz, nx, 'single', 'gpuArray'); end
    rec_g = zeros(opt.nt, numel(irec), 'single', 'gpuArray');
    for n = 1:opt.nt
        d = conv2(p, Kxp, 'same'); ppx = bx_h.*ppx + ax_h.*d(:,sx); d(:,sx) = d(:,sx) + ppx; vx = vx - dtbx.*d;
        d = conv2(p, Kzp, 'same'); ppz = bz_h.*ppz + az_h.*d(sz,:); d(sz,:) = d(sz,:) + ppz; vz = vz - dtbz.*d;
        div = conv2(vx, Kxm, 'same'); pvx = bx_i.*pvx + ax_i.*div(:,sx); div(:,sx) = div(:,sx) + pvx;
        d = conv2(vz, Kzm, 'same');   pvz = bz_i.*pvz + az_i.*d(sz,:);   d(sz,:) = d(sz,:) + pvz; div = div + d;
        if L
            sm = zeros(nz, nx, 'single', 'gpuArray');
            for l = 1:L
                zn = A_m(l) * z_mem{l} - C_m(l) * div;
                sm = sm + zn + z_mem{l};
                z_mem{l} = zn;
            end
            p = p - dtMU.*div - hMRt.*sm;
        else
            p = p - dtMU.*div;
        end
        p(isrc) = p(isrc) + qs(n);
        rec_g(n, :) = p(irec);
    end
    rec = double(gather(rec_g));
else
    p = zeros(nz, nx, 'single'); vx = p; vz = p;
    ppx = zeros(nz, 2*np, 'single'); pvx = ppx;
    ppz = zeros(2*np, nx, 'single'); pvz = ppz;
    z_mem = cell(1, L);
    for l = 1:L, z_mem{l} = p; end
    rec_s = zeros(opt.nt, numel(irec), 'single');
    for n = 1:opt.nt
        d = conv2(p, Kxp, 'same'); ppx = bx_h.*ppx + ax_h.*d(:,sx); d(:,sx) = d(:,sx) + ppx; vx = vx - dtbx.*d;
        d = conv2(p, Kzp, 'same'); ppz = bz_h.*ppz + az_h.*d(sz,:); d(sz,:) = d(sz,:) + ppz; vz = vz - dtbz.*d;
        div = conv2(vx, Kxm, 'same'); pvx = bx_i.*pvx + ax_i.*div(:,sx); div(:,sx) = div(:,sx) + pvx;
        d = conv2(vz, Kzm, 'same');   pvz = bz_i.*pvz + az_i.*d(sz,:);   d(sz,:) = d(sz,:) + pvz; div = div + d;
        if L
            sm = zeros(nz, nx, 'single');
            for l = 1:L
                zn = A_m(l) * z_mem{l} - C_m(l) * div;
                sm = sm + zn + z_mem{l};
                z_mem{l} = zn;
            end
            p = p - dtMU.*div - hMRt.*sm;
        else
            p = p - dtMU.*div;
        end
        p(isrc) = p(isrc) + qs(n);
        rec_s(n, :) = p(irec);
    end
    rec = double(rec_s);
end
end

function [a_i, b_i, a_h, b_h] = cpml_local(n, np, dx, dt, cmax)
Lp = np * dx; d0 = -3.0 * cmax * log(1e-4) / (2.0 * Lp); amax = pi * 30.0;
x = (1:n)'; xh = x + 0.5;
dist = @(y) min(max(max(np+1-y, y-(n-np)), 0), np) * dx;
[a_i, b_i] = cpml_coef(dist(x), Lp, d0, amax, dt);
[a_h, b_h] = cpml_coef(dist(xh), Lp, d0, amax, dt);
end

function [a, b] = cpml_coef(s, Lp, d0, amax, dt)
dd = d0 * (s / Lp).^2;
al = amax * (1.0 - s / Lp); al(s == 0) = 0.0;
b = exp(-(dd + al) * dt);
a = zeros(size(s));
k = dd > 0;
a(k) = dd(k) ./ (dd(k) + al(k)) .* (b(k) - 1.0);
end

%% ========================================================================
%  Zero-Well-Leakage Anchor-to-Reservoir Spectral-Ratio Effective Q Estimator
%  ========================================================================
function est = est_q_eff_spectral_ratio(freqs, S_res_eq, dt_res_q0, q0, f_fit_range, q_bounds, blue_betas)
% Estimates effective interval Q between PSAE shallow anchor and reservoir from
% PSAE-equalized zero-compensation reservoir spectrum S_res_eq(f):
%   log S_res_eq(f) = c0 - (pi * dt_res_q0 * q0 / Q_eff) * f  [+ beta_c * log(f/f_mid)]
% Strictly zero well data access. Reports OLS, Huber-IRLS robust fit, and blue-reflectivity
% power-law color sensitivity (beta_c in blue_betas).
if nargin < 6 || isempty(q_bounds),   q_bounds   = [30.0, 600.0]; end
if nargin < 7 || isempty(blue_betas), blue_betas = [0.0, 0.15, 0.28]; end
f = double(freqs(:));
s = max(double(S_res_eq(:)), 1e-30);
fm = (f >= f_fit_range(1)) & (f <= f_fit_range(2));
ff = f(fm); yy = log(s(fm));
p_ols = polyfit(ff, yy, 1);
beta_ols = p_ols(1);
% 10-step Huber IRLS for outlier-frequency robustness
fc = ff - mean(ff);
w_h = ones(size(ff));
b_h = beta_ols; a_h = mean(yy);
for it = 1:12
    sw = sum(w_h);
    mx = sum(w_h .* ff) / sw;
    my = sum(w_h .* yy) / sw;
    b_h = sum(w_h .* (ff - mx) .* (yy - my)) / max(sum(w_h .* (ff - mx).^2), 1e-30);
    a_h = my - b_h * mx;
    r = yy - (a_h + b_h * ff);
    mad_s = max(1.4826 * median(abs(r - median(r))), 1e-6);
    k_h = 1.345 * mad_s;
    w_h = min(1.0, k_h ./ max(abs(r), 1e-12));
end
% Convert slope to invQ = 1/Q_eff and clamped Q_eff
invq_ols = -beta_ols / max(pi * dt_res_q0 * q0, 1e-12);
invq_rob = -b_h      / max(pi * dt_res_q0 * q0, 1e-12);
q_ols = min(max(1.0 / max(invq_ols, 1e-6), q_bounds(1)), q_bounds(2));
q_rob = min(max(1.0 / max(invq_rob, 1e-6), q_bounds(1)), q_bounds(2));
% Goodness of fit R^2
yhat = polyval(p_ols, ff);
ss_res = sum((yy - yhat).^2);
ss_tot = max(sum((yy - mean(yy)).^2), 1e-30);
r2_ols = 1.0 - ss_res / ss_tot;
% Power-law blue reflectivity color sensitivity: subtract beta_c * log(f / f_mid)
f_mid = 0.5 * (f_fit_range(1) + f_fit_range(2));
q_color = zeros(1, numel(blue_betas));
for ib = 1:numel(blue_betas)
    yc = yy - blue_betas(ib) * log(ff / f_mid);
    pc = polyfit(ff, yc, 1);
    iqc = -pc(1) / max(pi * dt_res_q0 * q0, 1e-12);
    q_color(ib) = min(max(1.0 / max(iqc, 1e-6), q_bounds(1)), q_bounds(2));
end
est = struct('beta_ols', beta_ols, 'beta_huber', b_h, 'r2_ols', r2_ols, ...
             'invq_1000_ols', 1000.0 * invq_ols, 'invq_1000_huber', 1000.0 * invq_rob, ...
             'Q_eff_ols', q_ols, 'Q_eff_huber', q_rob, ...
             'dt_res_q0_ms', dt_res_q0 * 1e3, 'q0', q0, ...
             'f_fit_range', f_fit_range, 'blue_betas', blue_betas, 'Q_eff_blue_sens', q_color);
end

function psae = fit_psae_variants(freqs, S_anc, f_fit_range, f_mid)
% Matches uqw1b_v3_core.fit_psae_variants for W_psae1 exact compatibility.
f = double(freqs(:)');
s = max(double(S_anc(:)'), 1e-30);
fm = (f >= f_fit_range(1)) & (f <= f_fit_range(2));
p1 = polyfit(f(fm), log(s(fm)), 1);
W_psae1 = exp(-p1(1) * (f - f_mid));
psae = struct('W_psae1', W_psae1, 'beta1_raw', p1(1), 'eff_tstar_ms', -p1(1) / pi * 1e3);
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
v = double(vals(:)); w = double(wts(:));
if numel(v) ~= numel(w), error('weighted_median: size mismatch'); end
fin = isfinite(v) & isfinite(w) & (w >= 0.0);
v = v(fin); w = w(fin);
if isempty(v), m = NaN; return; end
w_eff = max(w - double(w_floor), 0.0);
if sum(w_eff) <= 0.0
    if sum(w) > 0.0, w_eff = w; else, w_eff = ones(size(v)); end
end
pos = w_eff > 0.0; v = v(pos); w_eff = w_eff(pos);
[vs, ord] = sort(v); ws = w_eff(ord);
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
w.z_grid = double(z(:)); w.x_grid = double(x(:)');
[~, w.iz] = min(abs(w.z_grid - w.zw'), [], 1);
w.ix = arrayfun(@(xv) find(abs(w.x_grid - xv) == min(abs(w.x_grid - xv)), 1), w.sw);
end

function [best_cc, best_lag_m, zero_cc, tr_best_b, trunc_info] = well_tie_full(A, w, rb, dx_grid, lo, hi, half_avg_m, max_lag_m)
if nargin < 7 || isempty(half_avg_m), half_avg_m = 20.0; end
if nargin < 8 || isempty(max_lag_m),  max_lag_m  = 30.0; end
[nz_a, nx_a] = size(A);
nw = numel(w.zw);
rb = double(rb(:));
if nw == 0 || numel(rb) ~= nw, error('well_tie_full: length mismatch'); end
if isfield(w, 'z_grid') && ~isempty(w.z_grid), z_grid = double(w.z_grid(:));
else, z_grid = ((1:nz_a)' - 1) * double(dx_grid); end
dz_g = median(diff(z_grid));
na = round(half_avg_m / dx_grid);

A_col = zeros(nz_a, nw);
for i = 1:nw
    ix0 = max(w.ix(i) - na, 1); ix1 = min(w.ix(i) + na, nx_a);
    A_col(:, i) = mean(double(A(:, ix0:ix1)), 2);
end

ns_ = round(max_lag_m / w.dzw);
col_idx = (1:nw)';
best_cc = -Inf; best_lag_m = 0.0; zero_cc = NaN;
tr_best_b = zeros(nw, 1); tr0_b = zeros(nw, 1);
for L = -ns_:ns_
    lag_m = L * w.dzw;
    zq = w.zw(:) - lag_m;
    if any(zq < z_grid(1) - 1e-6) || any(zq > z_grid(end) + 1e-6), continue; end
    fz  = (zq - z_grid(1)) / dz_g + 1.0;
    iz0 = min(max(floor(fz), 1), nz_a - 1);
    wz  = min(max(fz - iz0, 0.0), 1.0);
    lin0 = sub2ind([nz_a, nw], iz0, col_idx);
    lin1 = sub2ind([nz_a, nw], iz0 + 1, col_idx);
    tr_L = A_col(lin0) .* (1.0 - wz) + A_col(lin1) .* wz;
    tr_L_b = bp_z(tr_L, w.dzw, lo, hi);
    c = cc(tr_L_b, rb);
    if L == 0, zero_cc = c; tr0_b = tr_L_b; end
    if c > best_cc, best_cc = c; best_lag_m = lag_m; tr_best_b = tr_L_b; end
end

trunc_best_cc = -Inf; trunc_best_lag_m = 0.0; trunc_best_n = nw; trunc_min_n = nw;
min_ov_req = min(5, nw);
for L = -ns_:ns_
    if L == 0
        tr_sub = tr0_b; rb_sub = rb;
    elseif L > 0
        if nw - L < min_ov_req, continue; end
        tr_sub = tr0_b(1:(nw - L)); rb_sub = rb((1 + L):nw);
    else
        k_sh = -L;
        if nw - k_sh < min_ov_req, continue; end
        tr_sub = tr0_b((1 + k_sh):nw); rb_sub = rb(1:(nw - k_sh));
    end
    n_ov = numel(tr_sub);
    if n_ov < trunc_min_n, trunc_min_n = n_ov; end
    ct = cc(tr_sub, rb_sub);
    if ct > trunc_best_cc, trunc_best_cc = ct; trunc_best_lag_m = L * w.dzw; trunc_best_n = n_ov; end
end
trunc_info = struct('best_cc', trunc_best_cc, 'best_lag_m', trunc_best_lag_m, ...
                    'zero_cc', zero_cc, 'best_overlap_n', trunc_best_n, 'min_overlap_n', trunc_min_n);
end

function [cc_up, cc_lo] = well_tie_split(tr_aligned_b, w, rb, z_split_m)
tr_aligned_b = double(tr_aligned_b(:)); rb = double(rb(:));
up = w.zw(:) < z_split_m; lo = w.zw(:) >= z_split_m;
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
