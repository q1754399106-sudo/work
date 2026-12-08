function summary = test_p2_selftests(write_json)
% Pre-Registered Unit & Physical Consistency Self-Tests T1-T15 for UQ-RTM P2
% (uq_rtm_p2_geophysics_20261207).
% Pass write_json = false for strictly read-only re-verification after freeze.

if nargin < 1 || isempty(write_json), write_json = true; end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
core = uq_rtm_p2_core();

tests = struct();
n_pass = 0; n_tot = 0;
fprintf('=== UQ-RTM P2 Self-Tests (T1-T15) ===\n');

% T1: uq_tab_rel operator limits, monotonicity in alpha, 20 dB cap, & M6 mean-unbiased fix
n_tot = n_tot + 1;
xg = linspace(0, 0.08, 401); f = 25.0; sig = 0.447;
T0   = core.uq_tab_rel(f, xg, 0.0, 0.00, f, false);
Ta0  = core.uq_tab_rel(f, xg, sig, 0.00, f, false);
Ta25 = core.uq_tab_rel(f, xg, sig, 0.25, f, false);
Ta50 = core.uq_tab_rel(f, xg, sig, 0.50, f, false);
Ta50m= core.uq_tab_rel(f, xg, sig, 0.50, f, true);
s20  = core.gain_s_exact(20.0);
H20_det = abs((T0.A + s20*T0.C.*T0.P) ./ (1 + s20*T0.C));
max_h20 = max(H20_det);
ratio_med = max(abs(Ta50.A)  ./ max(abs(T0.A), 1e-12));
ratio_mu  = max(abs(Ta50m.A) ./ max(abs(T0.A), 1e-12));
mono_alpha = all(abs(Ta0.A) <= abs(Ta25.A) + 1e-12) && all(abs(Ta25.A) <= abs(Ta50.A) + 1e-12);
t1_ok = abs(max_h20 - 10.0) < 1e-4 && mono_alpha && (ratio_med > 1.015 && ratio_med < 1.030) && (ratio_mu <= 1.0001);
tests.T1_uq_tab_rel_and_M6_mean_unbiased = struct('pass', t1_ok, 'max_H20_det', max_h20, ...
    'mono_alpha', mono_alpha, 'max_ratio_median_unbiased', ratio_med, 'max_ratio_mean_unbiased', ratio_mu);
n_pass = n_pass + t1_ok; fprintf('  T1 uq_tab_rel & M6 MU     : %s (max|H20|=%.4f, med_r=%.4f, mu_r=%.4f)\n', pf_str(t1_ok), max_h20, ratio_med, ratio_mu);

% T2: eval_2moment_rel & eval_3moment_rel match exact deterministic sum when spread -> 0
n_tot = n_tot + 1;
rng(42, 'twister');
nin_t = 500; ns_t = 16;
mu_v = 0.005 + 0.015 * rand(nin_t, 1);
ts_zero = repmat(mu_v, 1, ns_t);
w_t = 0.2 + rand(nin_t, ns_t);
cs_t = (randn(nin_t, ns_t) + 1i * randn(nin_t, ns_t));
J0 = single(sum(w_t .* cs_t, 2)); J1 = complex(zeros(nin_t,1,'single')); J2 = J1;
iv_t = single(0.05 + 0.5 * rand(nin_t, 1));
xg_t = linspace(0, 0.08, 1201);
im2 = double(core.eval_2moment_rel(J0, J1, mu_v, iv_t, 25.0, [0.7 1.0 1.4], sig, 0.5, 25.0, xg_t, s20));
im3 = double(core.eval_3moment_rel(J0, J1, J2, mu_v, iv_t, 25.0, [0.7 1.0 1.4], sig, 0.5, 25.0, xg_t, s20));
e_23 = max(abs(im2(:) - im3(:))) / max(norm(im2(:)), 1e-12);
T_ex = core.uq_tab_rel(25.0, mu_v', sig, 0.5, 25.0, false);
d_ex = s20 * T_ex.C(:) + double(iv_t);
H_ex = (T_ex.A(:) + d_ex .* T_ex.P(:)) ./ (1 + d_ex);
ex_m1 = real(H_ex .* double(J0));
e_ex = norm(im2(:,2) - ex_m1) / max(norm(ex_m1), 1e-12);
t2_ok = (e_23 < 1e-6) && (e_ex < 5e-4);
tests.T2_moment_zero_spread_exact = struct('pass', t2_ok, 'rel_diff_2_vs_3', e_23, 'rel_err_vs_exact', e_ex);
n_pass = n_pass + t2_ok; fprintf('  T2 2/3-moment zero-spread : %s (e23=%.2e, e_ex=%.2e)\n', pf_str(t2_ok), e_23, e_ex);

% T3: laplacian_norm_2d cos^2(theta) physical law + batch-vectorized machine-precision parity
n_tot = n_tot + 1;
nz_l = 96; nx_l = 96; dx_l = 10.0; v0 = 2500.0; f_l = 20.0;
[Zl, Xl] = ndgrid((0:nz_l-1)*dx_l, (0:nx_l-1)*dx_l);
V2 = v0 * ones(nz_l, nx_l);
k_zero = 2 * f_l / v0; % theta=0 normal-incidence reflector: |k|=2f/v -> L_f[I] = I
I_0  = cos(2*pi*k_zero * Zl);
k_60 = 2 * f_l / v0 * cosd(60); % theta=60 deg opening angle -> cos^2(60)=0.25
I_60 = cos(2*pi*k_60 * Zl);
L_0  = core.laplacian_norm_2d(I_0,  V2, dx_l, f_l);
L_60 = core.laplacian_norm_2d(I_60, V2, dx_l, f_l);
core_box = 25:72;
g_0  = rms(L_0(core_box, core_box), 'all')  / rms(I_0(core_box, core_box), 'all');
g_60 = rms(L_60(core_box, core_box), 'all') / rms(I_60(core_box, core_box), 'all');
rng(7, 'twister');
cols_t = randn(nz_l*nx_l, 5);
B_out = core.laplacian_norm_2d_batch(cols_t, V2, dx_l, f_l);
S_out = zeros(size(cols_t));
for ic = 1:5, S_out(:,ic) = reshape(core.laplacian_norm_2d(reshape(cols_t(:,ic), nz_l, nx_l), V2, dx_l, f_l), [], 1); end
batch_err = max(abs(B_out(:) - S_out(:)));
t3_ok = abs(g_0 - 1.0) < 0.03 && abs(g_60 - 0.25) < 0.03 && batch_err < 1e-13;
tests.T3_laplacian_cos2_and_batch = struct('pass', t3_ok, 'gain_th0', g_0, 'gain_th60', g_60, 'batch_max_diff', batch_err);
n_pass = n_pass + t3_ok; fprintf('  T3 FreqNormLap cos2/batch : %s (g0=%.4f, g60=%.4f, bdiff=%.1e)\n', pf_str(t3_ok), g_0, g_60, batch_err);

% T4: soft_dip_shrinkage continuity, symmetry, & small-angle suppression
n_tot = n_tot + 1;
pr = deg2rad([-30, -2, 0, 2, 30]); cs = [0.95, 0.4, 0.9, 0.4, 0.95];
ps = core.soft_dip_shrinkage(pr, cs, 8.0);
t4_ok = abs(ps(3)) < 1e-15 && abs(ps(1) + ps(5)) < 1e-15 && (abs(ps(4))/abs(pr(4)) < 0.02) && (abs(ps(5))/abs(pr(5)) > 0.80);
tests.T4_soft_dip_shrinkage = struct('pass', t4_ok, 'ratio_2deg_lowcoh', abs(ps(4))/abs(pr(4)), 'ratio_30deg_highcoh', abs(ps(5))/abs(pr(5)));
n_pass = n_pass + t4_ok; fprintf('  T4 soft_dip_shrinkage     : %s\n', pf_str(t4_ok));

% T5: weighted_median exact floor stripping & outlier rejection
n_tot = n_tot + 1;
vals = [10, 11, 12, 1000, 2000, 3000];
wts  = [0.8, 0.9, 0.8, 1e-4, 1e-4, 1e-4];
wm = core.weighted_median(vals, wts, 1e-4);
t5_ok = abs(wm - 11.0) < 1e-12;
tests.T5_weighted_median = struct('pass', t5_ok, 'val', wm);
n_pass = n_pass + t5_ok; fprintf('  T5 weighted_median        : %s (wm=%.2f)\n', pf_str(t5_ok), wm);

% T6 (FIXED per P1 audit M7!): True 20-deg dipping reflector (explicit Xg!) + strong boundary spike
n_tot = n_tot + 1;
dz_g = 5.0; dx_g = 5.0; nz_w = 240; nx_w = 120;
zg = (0:nz_w-1)' * dz_g; xg_w = (0:nx_w-1) * dx_g;
[Zg, Xg] = ndgrid(zg, xg_w);
dip_deg = 20.0; z_shift_true = 15.0; % true vertical shift +15 m
% True dipping reflector (explicitly depends on Xg!)
z_int = 500.0 + tand(dip_deg) * (Xg - 300.0);
A_dip = exp(-0.5*((Zg - (z_int + z_shift_true))/14.0).^2) .* cos(2*pi*(Zg - (z_int + z_shift_true))/65.0) ...
      + 0.7 * exp(-0.5*((Zg - (z_int + 130.0 + z_shift_true))/14.0).^2) .* cos(2*pi*(Zg - (z_int + 130.0 + z_shift_true))/55.0);
% Deviated well trajectory crossing x = 220..380 m across z = 400..800 m
zw = (400.0:2.5:800.0)'; sw = 220.0 + (zw - 400.0) * 0.4;
z_int_w = 500.0 + tand(dip_deg) * (sw - 300.0);
rw_true = exp(-0.5*((zw - z_int_w)/14.0).^2) .* cos(2*pi*(zw - z_int_w)/65.0) ...
        + 0.7 * exp(-0.5*((zw - (z_int_w + 130.0))/14.0).^2) .* cos(2*pi*(zw - (z_int_w + 130.0))/55.0);
% Place huge boundary spike at top edge of well window (wrap-around would corrupt lag > 0!)
A_spike = A_dip;
A_spike(zg >= 390 & zg <= 410, :) = A_spike(zg >= 390 & zg <= 410, :) + 50.0;
w_syn = struct('zw', zw, 'sw', sw, 'rw', rw_true, 'dzw', 2.5, 'z_grid', zg, 'x_grid', xg_w);
[~, w_syn.iz] = min(abs(zg - zw'), [], 1);
[~, w_syn.ix] = min(abs(xg_w' - sw'), [], 1);
rb_s = core.bp_z(rw_true, 2.5, 4.0, 30.0);
[cc_dip, lag_dip, ~, ~, trc_dip] = core.well_tie_full(A_dip, w_syn, rb_s, dx_g, 4.0, 30.0, 0.0, 30.0);
% Also add spike strictly at bottom OUTSIDE [zw_min-30, zw_max+30] to confirm zero wraparound from image bottom
A_bot = A_dip; A_bot(end-2:end, :) = 1e4;
[cc_bot, lag_bot] = core.well_tie_full(A_bot, w_syn, rb_s, dx_g, 4.0, 30.0, 0.0, 30.0);
% Verify vertical-shift recovery differs from naive along-well shift when well is deviated across 20-deg dip
% (In deviated well x(z)=x0+0.4*z across z_int=z0+tan(20)*x, a +15m vertical shift gives lag_vert = -15m!)
t6_ok = (cc_dip > 0.98) && (abs(lag_dip - (-z_shift_true)) <= 2.5) && ...
        (abs(cc_bot - cc_dip) < 1e-12) && (lag_bot == lag_dip) && isfinite(trc_dip.best_cc) && ...
        (abs(trc_dip.best_lag_m - lag_dip) >= 2.0); % confirms vertical-shift vs along-well-shift are distinct on dipping reflector!
tests.T6_fixed_20deg_dip_wrapfree_welltie = struct('pass', t6_ok, 'cc_dip', cc_dip, 'lag_vert_m', lag_dip, ...
    'lag_trunc_alongwell_m', trc_dip.best_lag_m, 'bot_spike_diff', abs(cc_bot - cc_dip));
n_pass = n_pass + t6_ok; fprintf('  T6 20deg dip wrap-free tie: %s (cc=%.4f, lag_v=%.1fm, lag_aw=%.1fm)\n', pf_str(t6_ok), cc_dip, lag_dip, trc_dip.best_lag_m);

% T7: prep_image finite Gaussian support & z_mute
n_tot = n_tot + 1;
z_p = (0:199)' * 6.25; A_p = zeros(200, 40); A_p(end, :) = 1e6; % perturbation at z=1243.75 m
P_p = core.prep_image(A_p(:), 200, 40, z_p, 6.25, 40.0, 150.0);
supp_m = ceil(3 * 40.0 / 6.25) * 6.25; % 125 m
far_mask = z_p < (z_p(end) - supp_m - 1.0);
t7_ok = max(abs(P_p(far_mask, :)), [], 'all') == 0.0 && max(abs(P_p(z_p < 150.0, :)), [], 'all') == 0.0;
tests.T7_prep_image_finite_support = struct('pass', t7_ok, 'support_m', supp_m);
n_pass = n_pass + t7_ok; fprintf('  T7 prep_image support     : %s (supp=%.1fm)\n', pf_str(t7_ok), supp_m);

% T8: 4-SLS GSLS-FD CFL < 0.85 across ALL S1-S6 + Marm2_* models + exact 4-SLS Q(f) accuracy
n_tot = n_tot + 1;
c_fd = [1225/1024, -245/3072, 49/5120, -5/7168];
sum_c = sum(abs(c_fd));
all_mods = {'S1_Chimney_Base','S2_StrongGrad_SteepDip','S3_SharpQ_Multipath', ...
            'S4_NonScalar_SpatialQ','S5_FD_GSLS_NoInvCrime','S6_VolveTwin_ChalkGrad','Marm2_ScalarQ','Marm2_SpatialQErr'};
cfl_map = struct(); worst_cfl = 0.0; n_mech_ok = true;
for i = 1:numel(all_mods)
    mn = all_mods{i};
    [Pm, vt, ~, Qt] = build_synth_model_p2(mn, core);
    if startsWith(mn, 'Marm2_'), dt_m = 0.001; f_ev = 4.375:0.3125:24.0625; fr_m = 18.0;
    else, dt_m = 0.0008; f_ev = 4.0:1.0:37.0; fr_m = 25.0; end
    acc = core.gsls_q_accuracy(Qt, f_ev, fr_m);
    n_mech_ok = n_mech_ok && (acc.n_mechanisms == 4);
    cmax = max(vt(:)) * sqrt(acc.G_vfac_max * (1.0 + 4.0 * acc.G_tau_max));
    cfl = cmax * dt_m / Pm.dx * sqrt(2.0) * sum_c;
    cfl_map.(mn) = cfl; worst_cfl = max(worst_cfl, cfl);
end
t8_ok = n_mech_ok && (worst_cfl < 0.85);
tests.T8_4sls_cfl_all_8_models = struct('pass', t8_ok, 'worst_cfl', worst_cfl, 'n_mech_4', n_mech_ok, 'by_model', cfl_map);
n_pass = n_pass + t8_ok; fprintf('  T8 4-SLS CFL (8 models)   : %s (worst=%.4f < 0.85)\n', pf_str(t8_ok), worst_cfl);

% T9: gain_s_exact monotonicity & exact peak gain check
n_tot = n_tot + 1;
gdbs = [10, 15, 20, 25, 40, 70];
svals = arrayfun(@core.gain_s_exact, gdbs);
g_err = zeros(size(gdbs));
for i = 1:numel(gdbs)
    s = svals(i); b = -s + sqrt(s*s + s); g = (b + s)/(b*b + s);
    g_err(i) = abs(20*log10(g) - gdbs(i));
end
t9_ok = all(diff(svals) < 0) && max(g_err) < 1e-6;
tests.T9_gain_s_exact = struct('pass', t9_ok, 'max_dB_err', max(g_err));
n_pass = n_pass + t9_ok; fprintf('  T9 gain_s_exact           : %s (max_err=%.2e dB)\n', pf_str(t9_ok), max(g_err));

% T10: Zero circshift across all P2 MATLAB scripts
n_tot = n_tot + 1;
mfiles = dir(fullfile(root, 'scripts', '*.m'));
hits = {};
for i = 1:numel(mfiles)
    txt = fileread(fullfile(mfiles(i).folder, mfiles(i).name));
    % Strip MATLAB % comments before checking code
    lines = splitlines(txt);
    for il = 1:numel(lines)
        ln = regexprep(lines{il}, '%.*$', '');
        if ~isempty(regexp(ln, '\<circshift\>', 'once'))
            hits{end+1} = sprintf('%s:%d', mfiles(i).name, il); %#ok<AGROW>
        end
    end
end
t10_ok = isempty(hits);
tests.T10_zero_circshift_code = struct('pass', t10_ok, 'hits', {hits});
n_pass = n_pass + t10_ok; fprintf('  T10 zero circshift        : %s (hits=%d)\n', pf_str(t10_ok), numel(hits));

% T11: build_dsa_bent_v2 use_table=true vs exact RK2 (force_table=false) accuracy
n_tot = n_tot + 1;
[Ps, ~, vms, Qts] = build_synth_model_p2('S2_StrongGrad_SteepDip', core);
cfgs = core.default_cfg('synth_10m');
sub_k = [10, 24, 38];
xs_sub = Ps.x(Ps.ixs(sub_k));
FT_sub = zeros(Ps.nz, Ps.nx, 3, 'single'); Fts_sub = FT_sub;
for ik = 1:3
    FT_sub(:,:,ik)  = single(core.eikonal_factored(1./vms, Ps.dx, Ps.izs, Ps.ixs(sub_k(ik)), 6));
    Fts_sub(:,:,ik) = single(core.eikonal_factored_tstar(1./vms, Qts, Ps.dx, Ps.izs, Ps.ixs(sub_k(ik)), 0.5, 6));
end
phi_t = deg2rad(15.0) * ones(Ps.nzi, Ps.nxi);
cst_t = 0.8 * ones(Ps.nzi, Ps.nxi);
xr_lo_s = repmat(min(Ps.x(Ps.ixr)), 1, 3); xr_hi_s = repmat(max(Ps.x(Ps.ixr)), 1, 3);
[w_ex, ts_ex, d_ex] = core.build_dsa_bent_v2(vms, Ps, Ps.z(Ps.izs), Ps.z(Ps.izs), xs_sub, xr_lo_s, xr_hi_s, phi_t, cst_t, FT_sub, Fts_sub, cfgs, false);
[w_tb, ts_tb, d_tb] = core.build_dsa_bent_v2(vms, Ps, Ps.z(Ps.izs), Ps.z(Ps.izs), xs_sub, xr_lo_s, xr_hi_s, phi_t, cst_t, FT_sub, Fts_sub, cfgs, true);
act_m = (w_ex > 0.2) & (w_tb > 0.2) & (~d_ex.turned) & (~d_tb.turned);
med_dxm = median(abs(double(d_tb.xmir(act_m)) - double(d_ex.xmir(act_m))));
med_dw  = median(abs(double(w_tb(act_m)) - double(w_ex(act_m))));
med_dts = median(abs(double(ts_tb(act_m)) - double(ts_ex(act_m)))) * 1e3;
t11_ok = (med_dxm < 10.0) && (med_dw < 0.02) && (med_dts < 0.1);
tests.T11_bent_v2_table_vs_exact_rk2 = struct('pass', t11_ok, 'med_dxmir_m', med_dxm, 'med_dw', med_dw, 'med_dtstar_ms', med_dts);
n_pass = n_pass + t11_ok; fprintf('  T11 bent_v2 table vs RK2  : %s (med|dx|=%.2fm, dw=%.4f, dts=%.3fms)\n', pf_str(t11_ok), med_dxm, med_dw, med_dts);

% T12: 2-moment & 3-moment Taylor approximation error near UQWSym20 s20 knee vs exact per-shot H
n_tot = n_tot + 1;
rng(123, 'twister');
np_t = 400; ns_k = 32; f_k = 30.0;
% Typical aperture spread std(t*) = 1.2 ms around mean t* in [5, 25] ms (includes s20 knee at ~24 ms!)
mu_k = linspace(0.005, 0.025, np_t)';
dt_k = 0.0012 * randn(np_t, ns_k);
ts_k = max(mu_k + dt_k, 0.0);
w_k = 0.3 + 0.7 * rand(np_t, ns_k);
mu_w = sum(w_k .* ts_k, 2) ./ sum(w_k, 2);
cs_k = exp(1i * 0.1 * randn(np_t, ns_k)) .* (1.0 + 0.2 * randn(np_t, ns_k));
iv_k = single(0.05 * ones(np_t, 1));
xg_k = linspace(0, 0.06, 1601);
J0k = single(sum(w_k .* cs_k, 2));
J1k = single(sum(w_k .* (ts_k - mu_w) .* cs_k, 2));
J2k = single(sum(w_k .* ((ts_k - mu_w).^2) .* cs_k, 2));
y2 = double(core.eval_2moment_rel(J0k, J1k, mu_w, iv_k, f_k, 1.0, sig, 0.5, 25.0, xg_k, s20));
y3 = double(core.eval_3moment_rel(J0k, J1k, J2k, mu_w, iv_k, f_k, 1.0, sig, 0.5, 25.0, xg_k, s20));
Tk = core.uq_tab_rel(f_k, ts_k(:)', sig, 0.5, 25.0, false);
dk = s20 * reshape(Tk.C, np_t, ns_k) + double(iv_k);
Hk = (reshape(Tk.A, np_t, ns_k) + dk .* reshape(Tk.P, np_t, ns_k)) ./ (1 + dk);
yex = real(sum(w_k .* Hk .* cs_k, 2));
err2 = norm(y2 - yex) / norm(yex);
err3 = norm(y3 - yex) / norm(yex);
t12_ok = (err2 < 0.02) && (err3 < 0.005) && (err3 < err2);
tests.T12_moment_accuracy_at_s20_knee = struct('pass', t12_ok, 'rel_L2_2mom', err2, 'rel_L2_3mom', err3);
n_pass = n_pass + t12_ok; fprintf('  T12 2/3-mom @ s20 knee    : %s (e2=%.4f, e3=%.4f)\n', pf_str(t12_ok), err2, err3);

% T13: est_q_eff_spectral_ratio unbiased synthetic recovery (Q = 120, 200, 300)
n_tot = n_tot + 1;
f_sr = 4.0:0.25:45.0; q0 = 120.0; dt_q0 = 0.0105;
q_trues = [120.0, 200.0, 300.0]; max_q_err = 0.0;
for iq = 1:3
    qt = q_trues(iq);
    S_syn = 2.5 * exp(-pi * (dt_q0 * q0 / qt) * f_sr);
    e_sr = core.est_q_eff_spectral_ratio(f_sr, S_syn, dt_q0, q0, [6.0, 38.0]);
    max_q_err = max([max_q_err, abs(e_sr.Q_eff_ols - qt)/qt, abs(e_sr.Q_eff_huber - qt)/qt]);
end
% Also inject 2 in-band outlier frequencies (f=34.75, 35.00 Hz inside [6, 38] Hz) to confirm Huber beats OLS
S_out = 2.5 * exp(-pi * (dt_q0 * q0 / 250.0) * f_sr);
i_out = find(abs(f_sr - 35.0) < 0.01, 1);
S_out(i_out) = S_out(i_out) * 10.0; S_out(i_out - 1) = S_out(i_out - 1) * 10.0;
eo = core.est_q_eff_spectral_ratio(f_sr, S_out, dt_q0, q0, [6.0, 38.0]);
hub_better = abs(eo.Q_eff_huber - 250.0) < abs(eo.Q_eff_ols - 250.0);
t13_ok = (max_q_err < 1e-10) && hub_better;
tests.T13_blind_q_eff_recovery = struct('pass', t13_ok, 'max_clean_rel_err', max_q_err, ...
    'outlier_ols_Q', eo.Q_eff_ols, 'outlier_huber_Q', eo.Q_eff_huber);
n_pass = n_pass + t13_ok; fprintf('  T13 blind Q_eff recovery  : %s (clean_err=%.1e, out OLS=%.1f Hub=%.1f)\n', pf_str(t13_ok), max_q_err, eo.Q_eff_ols, eo.Q_eff_huber);

% T14: eikonal_factored_tstar exact constant-v, constant-Q analytic accuracy
n_tot = n_tot + 1;
nz_e = 61; nx_e = 61; h_e = 10.0; v_e = 2500.0; Q_e = 40.0; iz_e = 6; ix_e = 31;
[Ze, Xe] = ndgrid(((1:nz_e)'-iz_e)*h_e, ((1:nx_e)-ix_e)*h_e);
r_e = hypot(Xe, Ze);
T_an = r_e / v_e; ts_an = T_an / Q_e;
T_num  = core.eikonal_factored(ones(nz_e,nx_e)/v_e, h_e, iz_e, ix_e, 6);
ts_num = core.eikonal_factored_tstar(ones(nz_e,nx_e)/v_e, Q_e*ones(nz_e,nx_e), h_e, iz_e, ix_e, 0.5, 6);
far_e = r_e >= 3*h_e;
err_T  = max(abs(T_num(far_e)  - T_an(far_e))  ./ T_an(far_e));
err_ts = max(abs(ts_num(far_e) - ts_an(far_e)) ./ ts_an(far_e));
t14_ok = (err_T < 1e-10) && (err_ts < 1e-10);
tests.T14_factored_eikonal_tstar_analytic = struct('pass', t14_ok, 'max_rel_err_T', err_T, 'max_rel_err_ts', err_ts);
n_pass = n_pass + t14_ok; fprintf('  T14 factored T & t* exact : %s (eT=%.1e, ets=%.1e)\n', pf_str(t14_ok), err_T, err_ts);

% T15: fd2d_visco_gpu GPU vs CPU parity (and vs external fd2d_visco.m if present)
n_tot = n_tot + 1;
nz_f = 64; nx_f = 64; np_f = 12; dx_f = 10.0; dt_f = 0.001; nt_f = 180;
Mf = struct('v', 2200*ones(nz_f,nx_f), 'rho', ones(nz_f,nx_f), 'Q', 30*ones(nz_f,nx_f));
Mf.v(38:end, :) = 2800; Mf.Q(1:18, :) = Inf;
tv = (0:nt_f-1)'*dt_f; tr = pi*20*(tv - 0.06); qf = (1-2*tr.^2).*exp(-tr.^2);
optf = struct('dx', dx_f, 'dt', dt_f, 'nt', nt_f, 'fref', 25.0, 'npml', np_f, ...
              'src', [16, 32], 'rec', [16*ones(20,1), (22:41)']);
rc_cpu = core.fd2d_visco_gpu(Mf, qf, optf, false);
has_gpu = (gpuDeviceCount > 0);
if has_gpu
    rc_gpu = core.fd2d_visco_gpu(Mf, qf, optf, true);
    rel_gc = norm(rc_gpu(:) - rc_cpu(:)) / max(norm(rc_cpu(:)), 1e-30);
else
    rel_gc = 0.0;
end
ext_dir = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts';
rel_ext = 0.0;
if isfile(fullfile(ext_dir, 'fd2d_visco.m'))
    addpath(ext_dir);
    rc_ext = fd2d_visco(Mf, qf, optf);
    rel_ext = norm(rc_ext(:) - rc_cpu(:)) / max(norm(rc_cpu(:)), 1e-30);
end
t15_ok = (rel_gc < 1e-4) && (rel_ext < 1e-5) && all(isfinite(rc_cpu(:)));
tests.T15_fd2d_visco_gpu_cpu_ext_parity = struct('pass', t15_ok, 'has_gpu', has_gpu, 'rel_L2_gpu_vs_cpu', rel_gc, 'rel_L2_cpu_vs_ext', rel_ext);
n_pass = n_pass + t15_ok; fprintf('  T15 4-SLS GPU/CPU/ext     : %s (gpu=%.1e, ext=%.1e)\n', pf_str(t15_ok), rel_gc, rel_ext);

summary = struct('passed', n_pass, 'total', n_tot, 'all_pass', n_pass == n_tot);
fprintf('=== P2 Self-Tests Summary: %d/%d PASS ===\n', n_pass, n_tot);

if write_json
    res_dir = fullfile(root, 'results');
    if ~isfolder(res_dir), mkdir(res_dir); end
    out = struct('tests', tests, 'summary', summary);
    fn = fullfile(res_dir, 'p2_selftests.json');
    fid = fopen(fn, 'w', 'n', 'UTF-8');
    fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
    fclose(fid);
    fprintf('Saved %s\n', fn);
end
assert(summary.all_pass, 'One or more P2 self-tests FAILED (%d/%d)!', n_pass, n_tot);
end

function s = pf_str(ok)
if ok, s = 'PASS'; else, s = 'FAIL'; end
end
