function summary = test_p0_audit_v2()
% Post-Hoc Expanded MATLAB Unit & Edge-Case Verification Suite (T8-T10)
% Complements frozen tests/test_p0_remediation.m (T1-T7) without touching any frozen file.
% Verifies:
%   T8 : 60.7-deg deviated well (dx/dz = -1.78, matching Volve F-14) on a dipping reflector:
%        proves ExtGrid_Vert recovers exact pure-vertical depth shifts (cc = 1.0, lag = -60 m)
%        while quantifying how Trunc_AlongWell shifts to a DIFFERENT apparent lag when dip != 0,
%        and proves below-TD opposite-polarity events reduce ExtGrid while Trunc hides them.
%   T9 : weighted_median single(1e-4) float32 precision immunity, tied-weight exact midpoint,
%        NaN/Inf/negative-weight rejection, and all-NaN -> NaN return.
%   T10: Exact finite support of prep_image on Volve 4-45 Hz grid (dx=6.25 m, bg_sigma_m=40 m ->
%        exact half-width 20 px = 125.0 m): proves arbitrary perturbations in z < 2200 m produce
%        0.000000e+00 (bit-exact zero) difference everywhere at z >= 2325 m (covering all of rm,
%        F-5 +-80m, F-14 +-80m, and split-half!).

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
core = uq_rtm_p0_core();

tests = struct();
n_pass = 0; n_fail = 0;

%% T8: 60.7-deg deviated well (dx/dz = -1.78) on a 12-deg dipping reflector with +60m pure vertical shift
dx = 10.0;
z_grid = (0:dx:3500)'; x_grid = (-1500:dx:500);
[Z, X] = ndgrid(z_grid, x_grid);
zw = (2680:10.0:3080)'; nw = numel(zw);
sw = -134.0 - 1.78 * (zw - 2680.0);  % 60.7-deg deviated wellbore matching Volve F-14
% True dipping reflector (dip = 12 deg): z_eff(z, x) = z - tand(12) * x
dip_tan = tand(12.0);
sig_fn = @(ze) sin(2*pi*0.008*ze) + 0.6*cos(2*pi*0.013*ze + 0.4);
% Migrated image has PURE VERTICAL shift +60 m: A(z, x) = sig_fn((z - 60) - dip_tan * x)
A_vert60 = sig_fn((Z - 60.0) - dip_tan * X);
[~, iz_w] = min(abs(z_grid - zw'), [], 1);
ix_w = arrayfun(@(xv) find(abs(x_grid - xv) == min(abs(x_grid - xv)), 1), sw);
% Evaluate well reflectivity at exact discrete lateral well columns x_grid(ix_w) for exact test
rw_true = sig_fn(zw - dip_tan * x_grid(ix_w)');
rb_true = core.bp_z(rw_true, 10.0, 3.0, 20.0);
w_dev = struct('zw', zw, 'sw', x_grid(ix_w)', 'dzw', 10.0, 'z_grid', z_grid, 'x_grid', x_grid, 'iz', iz_w, 'ix', ix_w);

% Pure vertical shift recovery by ExtGrid_Vert (half_avg_m=0 for exact point sampling)
[cc_ext, lag_ext, ~, ~, trc_dev] = core.well_tie_full(A_vert60, w_dev, rb_true, dx, 3.0, 20.0, 0.0, 80.0);
% Expected apparent along-well lag for Trunc_AlongWell:
%   On dipping reflector, shifting along well by d_z shifts z_eff by d_z*(1 + 1.78*tand(12)) = 1.378*d_z,
%   so matching a 60m vertical shift requires d_z_along ~ 60 / 1.378 = 43.5m -> lag ~ -40 m (NOT -60 m)!
ok8_dip = (lag_ext == -60.0) && (cc_ext > 0.999999) && (abs(trc_dev.best_lag_m - (-40.0)) <= 10.0) && (trc_dev.best_lag_m ~= lag_ext);

% Also verify below-TD opposite-polarity sensitivity: flip sign below z=3085m -> Trunc is blind, ExtGrid drops!
A_td_flip = A_vert60;
A_td_flip(Z > 3085.0) = -3.0 * A_td_flip(Z > 3085.0);
[cc_ext_f, ~, ~, ~, trc_f] = core.well_tie_full(A_td_flip, w_dev, rb_true, dx, 3.0, 20.0, 0.0, 80.0);
ok8_td = (abs(trc_f.best_cc - trc_dev.best_cc) < 1e-12) && (cc_ext_f < cc_ext - 0.10);
ok8 = ok8_dip && ok8_td;
tests.T8_deviated_well_geometry = struct('pass', ok8, ...
    'ext_vert_cc', cc_ext, 'ext_vert_lag_m', lag_ext, ...
    'trunc_along_cc', trc_dev.best_cc, 'trunc_along_lag_m', trc_dev.best_lag_m, ...
    'below_td_flip_ext_cc', cc_ext_f, 'below_td_flip_trunc_delta', abs(trc_f.best_cc - trc_dev.best_cc));
if ok8, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T8 Deviated well (60.7 deg, 12 deg dip): ext=(%.6f, %+.0fm) vs trunc=(%.4f, %+.0fm) | below-TD ext=%.4f trunc_d=%.1e\n', ...
    tf_str(ok8), cc_ext, lag_ext, trc_dev.best_cc, trc_dev.best_lag_m, cc_ext_f, abs(trc_f.best_cc - trc_dev.best_cc));

%% T9: weighted_median float32 single(1e-4) immunity + ties + NaN/Inf/negative rejection
v_s = single([10.0, 12.0, 14.0, 16.0, repmat(99.0, 1, 50000)]);
w_s = single([1.0,  1.0,  1.0,  1.0,  repmat(1e-4, 1, 50000)]);
m_f32 = core.weighted_median(v_s, w_s, 1e-4);
m_tie = core.weighted_median([10.0, 10.0, 20.0, 20.0], [0.25, 0.25, 0.25, 0.25], 0.0);
m_neg = core.weighted_median([1.0, 5.0, 9.0, 999.0, NaN, Inf], [1.0, 1.0, 1.0, -5.0, 1.0, 1.0], 0.0);
m_nan = core.weighted_median([NaN, Inf], [1.0, 1.0], 0.0);
ok9 = (abs(m_f32 - 13.0) < 1e-12) && (abs(m_tie - 15.0) < 1e-12) && (abs(m_neg - 5.0) < 1e-12) && isnan(m_nan);
tests.T9_weighted_median_float32_and_edges = struct('pass', ok9, ...
    'float32_50k_muted', m_f32, 'exact_tie', m_tie, 'neg_nan_inf_filtered', m_neg, 'all_nan_is_nan', isnan(m_nan));
if ok9, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T9 weighted_median f32/edges: f32_50k=%.2f tie=%.1f filt=%.1f allnan=%d\n', ...
    tf_str(ok9), m_f32, m_tie, m_neg, isnan(m_nan));

%% T10: Exact finite-support isolation of prep_image on Volve 4-45 Hz 6.25 m grid
dx45 = 6.25; nzi45 = 561; nxi45 = 16;
z45 = ((1:nzi45)' - 1) * dx45;
rng(20261202, 'twister');
img_base = randn(nzi45, nxi45);
img_pert = img_base;
% Inject massive 1e6 perturbation everywhere in z < 2200 m (simulating clipped overburden shift)
img_pert(z45 < 2200.0, :) = img_pert(z45 < 2200.0, :) + 1e6;
A_base = core.prep_image(img_base(:), nzi45, nxi45, z45, dx45, 40.0, 150.0);
A_pert = core.prep_image(img_pert(:), nzi45, nxi45, z45, dx45, 40.0, 150.0);
safe_mask = (z45 >= 2325.0); % 2200 + ceil(3*40/6.25)*6.25 = 2200 + 125 = 2325 m (<< 2490 m F-5 min read!)
max_diff_safe = max(abs(A_pert(safe_mask, :) - A_base(safe_mask, :)), [], 'all');
max_diff_ovb  = max(abs(A_pert(z45 >= 1600.0 & z45 <= 2400.0, :) - A_base(z45 >= 1600.0 & z45 <= 2400.0, :)), [], 'all');
ok10 = (max_diff_safe == 0.0) && (max_diff_ovb > 1e5);
tests.T10_prep_image_finite_support_isolation = struct('pass', ok10, ...
    'max_abs_diff_z_ge_2325m', max_diff_safe, 'max_abs_diff_ovb_1600_2400m', max_diff_ovb);
if ok10, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T10 prep_image support isolation: z>=2325m diff=%.2e (bit-exact zero!), ovb diff=%.2e\n', ...
    tf_str(ok10), max_diff_safe, max_diff_ovb);

summary = struct('suite', 'posthoc_audit_v2', 'passed', n_pass, 'failed', n_fail, ...
                 'total', n_pass + n_fail, 'all_pass', (n_fail == 0), 'tests', tests);
fn_out = fullfile(root, 'results', 'p0_audit_v2_selftests.json');
fid = fopen(fn_out, 'w'); fwrite(fid, jsonencode(summary, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\n=== MATLAB Post-Hoc Audit Self-Tests (T8-T10): %d/%d PASS -> %s ===\n', n_pass, n_pass + n_fail, fn_out);
if n_fail > 0
    error('MATLAB post-hoc audit self-tests FAILED (%d failures)!', n_fail);
end
end

function s = tf_str(flag)
if flag, s = 'PASS'; else, s = 'FAIL'; end
end
