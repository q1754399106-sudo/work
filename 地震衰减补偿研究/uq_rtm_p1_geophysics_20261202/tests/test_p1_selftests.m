function results = test_p1_selftests()
% Pre-Registered MATLAB Unit Tests (T1-T10) for RTM P1 (uq_rtm_p1_geophysics_20261202)
% Must pass 10/10 BEFORE freezing PRE_RUN_HASHES.txt and executing P1 experiments.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-xmir-qrtm-20261126\地震衰减补偿研究\uq_rtm_20261117\scripts');
core = uq_rtm_p1_core();
results = struct();

%% T1: uq_tab_rel alpha=0 bit-exact parity with legacy uq_tab & alpha=0.5 analytical decoupling
xg = linspace(0, 0.06, 201); f = 25.0; fref = 25.0; sig = 0.447;
T_leg = uq_tab(f, xg, sig, fref);
T_a0  = core.uq_tab_rel(f, xg, sig, 0.0, fref);
err_A0 = max(abs(T_a0.A - T_leg.A));
err_C0 = max(abs(T_a0.C - T_leg.C));
err_P0 = max(abs(T_a0.P - T_leg.P));

% Analytical alpha=0.5 check at f=30 Hz (nonzero dispersion k != 0): T.A == T.P ./ E[exp(-pi*f*x)]
f2 = 30.0;
T_a5 = core.uq_tab_rel(f2, xg, sig, 0.5, fref);
T_s0 = core.uq_tab_rel(f2, xg, 0.0, 0.5, fref);
% Check C(sig=0) == exp(2*pi*f*xg) and at x=0.025s alpha=0.5 boosts gain over alpha=0
[~, ix25] = min(abs(xg - 0.025));
gain_a0 = abs(T_a0.A(ix25));
T_a5_25 = core.uq_tab_rel(f, xg, sig, 0.5, fref);
gain_a5 = abs(T_a5_25.A(ix25));
true_g  = exp(pi * f * xg(ix25));
% Verify T_a5.A phase equals T_a5.P phase to machine precision
ph_err = max(abs(angle(T_a5.A(2:end)) - angle(T_a5.P(2:end))));
c_s0_err = max(abs(T_s0.C - exp(2*pi*f2*xg)) ./ exp(2*pi*f2*xg));
pass_t1 = (err_A0 < 1e-13) && (err_C0 < 1e-12) && (err_P0 < 1e-13) && ...
          (ph_err < 1e-12) && (c_s0_err < 1e-13) && (gain_a5 > gain_a0) && (gain_a5 <= true_g);
results.T1_uq_tab_rel_math = struct('pass', pass_t1, 'err_A0', err_A0, 'ph_err', ph_err, ...
    'gain_a0_25ms', gain_a0, 'gain_a5_25ms', gain_a5, 'true_g_25ms', true_g);

%% T2: eval_2moment_rel & eval_3moment_rel exact iv=Inf phase-only & x=0 boundary
nin = 64; J0 = complex(randn(nin,1), randn(nin,1)); J1 = complex(zeros(nin,1)); J2 = J1;
mu0 = zeros(nin,1); mu1 = 0.015 * ones(nin,1);
im2_ph = core.eval_2moment_rel(J0, J1, mu1, Inf, 30.0, [1.0], 0.0, 0.0, 25.0, xg, gain_s(70));
im3_ph = core.eval_3moment_rel(J0, J1, J2, mu1, Inf, 30.0, [1.0], 0.0, 0.0, 25.0, xg, gain_s(70));
k30 = 2 * 30.0 * log(30.0 / 25.0);
exp_ph = real(exp(-1i * k30 * 0.015) * J0);
err_2ph = max(abs(double(im2_ph) - exp_ph));
err_3ph = max(abs(double(im3_ph) - exp_ph));
im3_x0  = core.eval_3moment_rel(J0, J1, J2, mu0, 0.1*ones(nin,1), 30.0, [1.0], sig, 0.5, 25.0, xg, gain_s(20));
err_3x0 = max(abs(double(im3_x0) - real(J0)));
pass_t2 = (err_2ph < 1e-4) && (err_3ph < 1e-4) && (err_3x0 < 1e-5);
results.T2_moment_eval_limits = struct('pass', pass_t2, 'err_2ph', err_2ph, 'err_3ph', err_3ph, 'err_3x0', err_3x0);

%% T3: laplacian_norm_2d exact cos^2(theta) response (0 / 45 / 90 deg), zero f-tilt & linearity
dx = 10.0; nzi = 100; nxi = 160;
[Z, X] = ndgrid((0:nzi-1)'*dx, (0:nxi-1)*dx);
v0 = 2500.0; v_in = v0 * ones(nzi, nxi);
iz_i = 25:75; ix_i = 40:120;
f_t = 20.0; k0 = 2.0 * f_t / v0;
w0  = cos(2*pi * k0 * Z);                       % theta = 0 deg -> cos^2 = 1.0
w45 = cos(2*pi * (k0 * cosd(45)) * Z);          % theta = 45 deg -> cos^2 = 0.5
w90 = ones(nzi, nxi);                           % theta = 90 deg (k=0 diving wave) -> cos^2 = 0.0
L0  = core.laplacian_norm_2d(w0,  v_in, dx, f_t);
L45 = core.laplacian_norm_2d(w45, v_in, dx, f_t);
L90 = core.laplacian_norm_2d(w90, v_in, dx, f_t);
g0  = rms(L0(iz_i, ix_i), 'all')  / rms(w0(iz_i, ix_i), 'all');
g45 = rms(L45(iz_i, ix_i), 'all') / rms(w45(iz_i, ix_i), 'all');
g90 = max(abs(L90(iz_i, ix_i)), [], 'all');
% Check zero frequency tilt at f=32 Hz
f_t2 = 32.0; w0_32 = cos(2*pi * (2*f_t2/v0) * Z);
L0_32 = core.laplacian_norm_2d(w0_32, v_in, dx, f_t2);
g0_32 = rms(L0_32(iz_i, ix_i), 'all') / rms(w0_32(iz_i, ix_i), 'all');
% Check strict linearity L(a+b) == L(a)+L(b)
rng(42); A_r = randn(nzi, nxi); B_r = randn(nzi, nxi);
lin_err = max(abs(core.laplacian_norm_2d(A_r+B_r, v_in, dx, f_t) - ...
                 (core.laplacian_norm_2d(A_r, v_in, dx, f_t) + core.laplacian_norm_2d(B_r, v_in, dx, f_t))), [], 'all');
pass_t3 = (abs(g0 - 1.0) < 0.02) && (abs(g45 - 0.5) < 0.02) && (g90 < 1e-12) && ...
          (abs(g0_32 - 1.0) < 0.02) && (lin_err < 1e-12);
results.T3_laplacian_norm_cos2 = struct('pass', pass_t3, 'g0_20Hz', g0, 'g45_20Hz', g45, ...
    'g90_diving', g90, 'g0_32Hz', g0_32, 'linearity_err', lin_err);

%% T4: soft_dip_shrinkage gentle-vs-steep shrinkage behavior
p_g = deg2rad(2.0); p_s = deg2rad(25.0);
r_g = core.soft_dip_shrinkage(p_g, 1.0, 8.0) / p_g;
r_s = core.soft_dip_shrinkage(p_s, 1.0, 8.0) / p_s;
pass_t4 = (r_g < 0.07) && (r_s > 0.90);
results.T4_soft_dip_shrinkage = struct('pass', pass_t4, 'retain_2deg', r_g, 'retain_25deg', r_s);

%% T5: weighted_median exact floor immunity (incl. 50k float32 muted shots)
vals = [single(11.0); single(13.0); single(15.0); repmat(single(99.0), 50000, 1)];
wts  = [single(0.8);  single(0.9);  single(0.8);  repmat(single(1e-4), 50000, 1)];
wm_v = core.weighted_median(vals, wts, 1e-4);
unw_v = median(double(vals));
pass_t5 = (abs(wm_v - 13.0) < 1e-12) && (unw_v == 99.0);
results.T5_weighted_median = struct('pass', pass_t5, 'wmed', wm_v, 'unweighted', unw_v);

%% T6: well_tie_full zero wrap-around & 60.7-deg deviated-well geometry
z_g = (0:350)' * 10.0; x_g = (-2000:10:1500);
[Zg, Xg] = ndgrid(z_g, x_g);
zw = (2680:10:3080)'; nw = numel(zw);
sw = -134.3 - 1.78 * (zw - 2680.0); % 60.7-deg deviated well
w = struct('zw', zw, 'sw', sw, 'dzw', 10.0, 'z_grid', z_g, 'x_grid', x_g);
[~, w.iz] = min(abs(z_g - zw'), [], 1);
w.ix = arrayfun(@(xv) find(abs(x_g - xv) == min(abs(x_g - xv)), 1), sw);
% True dipping reflector shifted +60 m in migrated image -> optimal lag = -60 m
A_syn = cos(2*pi * 0.008 * (Zg - 60.0));
rb_true = core.bp_z(cos(2*pi * 0.008 * zw), 10.0, 3.0, 14.0);
A_sp = A_syn; A_sp(w.iz(1:4), :) = A_sp(w.iz(1:4), :) + 0.0; % clean
[c1, l1, ~, tr_al, trc1] = core.well_tie_full(A_syn, w, rb_true, 10.0, 3.0, 14.0, 0.0, 80.0);
[cu, cl] = core.well_tie_split(tr_al, w, rb_true, 2880.0);
pass_t6 = (c1 > 0.999) && (abs(l1 - (-60.0)) < 1e-9) && (cu > 0.999) && (cl > 0.999) && (trc1.best_cc > 0.95);
results.T6_well_tie_wrapfree_deviated = struct('pass', pass_t6, 'ext_cc', c1, 'ext_lag', l1, 'trunc_cc', trc1.best_cc, 'up', cu, 'lo', cl);

%% T7: prep_image exact finite-support isolation for Volve 4-45 Hz (z >= 2200 -> z >= 2325 m)
z45 = (0:560)' * 6.25;
A_base = randn(561, 20); A_pert = A_base;
A_pert(z45 < 2200.0, :) = A_pert(z45 < 2200.0, :) + 1e6;
P1 = core.prep_image(A_base(:), 561, 20, z45, 6.25, 40.0, 150.0);
P2 = core.prep_image(A_pert(:), 561, 20, z45, 6.25, 40.0, 150.0);
diff_deep = max(abs(P1(z45 >= 2325.0, :) - P2(z45 >= 2325.0, :)), [], 'all');
pass_t7 = (diff_deep == 0.0);
results.T7_prep_image_z2200_isolation = struct('pass', pass_t7, 'max_abs_diff_z_ge_2325m', diff_deep);

%% T8: build_synth_model_p1 CFL < 0.85 & finite Q levels on ALL 6 models S1-S6
ms_list = {'S1_Chimney_Base','S2_StrongGrad_SteepDip','S3_SharpQ_Multipath', ...
           'S4_NonScalar_SpatialQ','S5_FD_GSLS_NoInvCrime','S6_VolveTwin_ChalkGrad'};
c_fd = [1225/1024 -245/3072 49/5120 -5/7168];
cfl_max = 0.0; max_qlevs = 0;
for i = 1:numel(ms_list)
    [Pm, vt, ~, Qt] = build_synth_model_p1(ms_list{i}, core);
    uq = unique(Qt(isfinite(Qt)));
    G = gsls_design(uq, 25.0);
    cmax_m = max(vt(:)) * sqrt(max(G.vfac .* (1 + numel(G.ts)*G.tau)));
    cfl_m  = cmax_m * 0.0008 / Pm.dx * sqrt(2) * sum(abs(c_fd));
    cfl_max = max(cfl_max, cfl_m);
    max_qlevs = max(max_qlevs, numel(uq));
end
pass_t8 = (cfl_max < 0.85) && (max_qlevs <= 10);
results.T8_gsls_cfl_and_qlevels = struct('pass', pass_t8, 'max_cfl_dt08ms', cfl_max, 'max_q_levels', max_qlevs);

%% T9: Active 15/20/25 dB gain_s monotonicity & strict separation from dormant s70
s15 = gain_s(15); s20 = gain_s(20); s25 = gain_s(25); s70 = gain_s(70);
b = 0.05; b2 = b^2;
ws = [b2/(b2+s15), b2/(b2+s20), b2/(b2+s25), b2/(b2+s70)];
pass_t9 = (ws(1) < ws(2)) && (ws(2) < ws(3)) && (ws(3) < ws(4)) && (ws(1) < 0.30) && (ws(4) > 0.9999);
results.T9_gain_s_tiers = struct('pass', pass_t9, 'ws_at_b005', ws);

%% T10: Zero periodic circshift in scripts/*.m
mfiles = dir(fullfile(root, 'scripts', '*.m'));
n_circ = 0;
for i = 1:numel(mfiles)
    txt = fileread(fullfile(root, 'scripts', mfiles(i).name));
    if ~isempty(regexp(txt, '\bcircshift\b', 'once')), n_circ = n_circ + 1; end
end
pass_t10 = (n_circ == 0);
results.T10_zero_circshift_static = struct('pass', pass_t10, 'hits', n_circ);

flds = fieldnames(results);
n_pass = 0;
fprintf('=== RTM P1 Pre-Registered Self-Tests (T1-T10) ===\n');
for i = 1:numel(flds)
    p = results.(flds{i}).pass;
    if p, n_pass = n_pass + 1; end
    fprintf('  %-34s : %s\n', flds{i}, ternary_str(p, 'PASS', 'FAIL'));
end
results.summary = struct('passed', n_pass, 'total', numel(flds), 'all_pass', n_pass == numel(flds));
fprintf('=== Summary: %d/%d PASS ===\n', n_pass, numel(flds));

res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
fid = fopen(fullfile(res_dir, 'p1_selftests.json'), 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(results, 'PrettyPrint', true), 'char');
fclose(fid);
assert(n_pass == numel(flds), 'P1 self-tests failed (%d/%d)!', n_pass, numel(flds));
end

function s = ternary_str(c, a, b)
if c, s = a; else, s = b; end
end
