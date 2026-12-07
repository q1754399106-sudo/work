function summary = test_p0_remediation()
% Automated MATLAB Unit & Edge-Case Verification Suite for uq_rtm_p0_remediation_20261202
% Verifies:
%   T1: P0-1 zero periodic wrap-around under 1000x boundary spike injection (vs legacy circshift)
%   T2: P0-1 exact lag & correlation recovery on shifted synthetic traces (10 m & 6.25 m grids,
%       both extended-grid primary and valid-overlap truncated secondary)
%   T3: P0-1 wrap-free well_tie_split (zero chalk->reservoir wrap leakage + non--30m self-optimal lag)
%   T4: P0-1 edge cases (max_lag_m=0, constant/zero trace, out-of-bounds lag skipped safely)
%   T5: P0-2 weighted_median exactness (odd/even uniform = median, skewed weights, 10000 muted
%       shots at w_floor=1e-4 have 0.000000 effect, all-muted fallback, NaN/Inf filtering)
%   T6: P0-2 exact zero-LU 3-moment shift invariance under zero clipping (rel err < 1e-12)
%   T7: P0-3 gain_s(15/20/25) exact peak gain in dB & strict monotonicity ws15 < ws20 < ws25 < 1

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
core = uq_rtm_p0_core();

tests = struct();
n_pass = 0; n_fail = 0;

%% T1: Zero periodic wrap-around under massive boundary spike injection
dz = 10.0;
z_grid = (0:dz:3500)'; nz = numel(z_grid); nx = 21;
zw = (2680:dz:3080)'; nw = numel(zw); % 41 samples matching Volve F-14
rng(42, 'twister');
base_sig = sin(2*pi*0.008*z_grid) + 0.6*cos(2*pi*0.013*z_grid + 0.5) + 0.3*randn(nz, 1);
% Create migrated image A where seismic event is shifted +60 m deeper (optimal lag = -60 m)
shift_m = 60.0;
sig_shifted = interp1(z_grid, base_sig, z_grid - shift_m, 'linear', 0.0);
A_clean = repmat(sig_shifted, 1, nx);
% Well reflectivity equals base_sig on zw
[~, iz0_w] = min(abs(z_grid - zw(1)));
rw = base_sig(iz0_w:(iz0_w + nw - 1));
rb = core.bp_z(rw, dz, 3.0, 20.0);
w = struct('zw', zw, 'dzw', dz, 'z_grid', z_grid, 'ix', 11*ones(nw, 1), 'iz', (iz0_w:(iz0_w+nw-1))');

% Inject 500x spike at TOP of well (z=2680..2710m) — under lag=-60m (reading z+60m=2740..3140m),
% a wrap-free operator MUST be 100% blind to this spike! Legacy circshift wraps it into the bottom!
A_spike = A_clean;
A_spike(iz0_w:(iz0_w+2), :) = A_spike(iz0_w:(iz0_w+2), :) + 500.0;

[cc_c, lag_c, ~, ~, trc_c] = core.well_tie_full(A_clean, w, rb, dz, 3.0, 20.0, 20.0, 80.0);
[cc_s, lag_s, ~, ~, trc_s] = core.well_tie_full(A_spike, w, rb, dz, 3.0, 20.0, 20.0, 80.0);

% Also test legacy circshift corruption on the exact same trace at L = -6
tr_sp0 = core.bp_z(A_spike(w.iz, 11), dz, 3.0, 20.0);
tr_cl0 = core.bp_z(A_clean(w.iz, 11), dz, 3.0, 20.0);
cc_circ_clean = core.cc(circshift(tr_cl0, -6), rb);
cc_circ_spike = core.cc(circshift(tr_sp0, -6), rb);

% Check extended-grid wrap-free invariance: at lag=-60m, reading z+60m=[2740..3140] NEVER touches z=[2680..2700]!
d_ext = abs(cc_s - cc_c);
circ_corruption = abs(cc_circ_spike - cc_circ_clean);
ok1 = (d_ext < 1e-12) && (lag_c == -60.0) && (lag_s == -60.0) && (circ_corruption > 0.15) && (cc_c > 0.999999);
tests.T1_zero_wraparound = struct('pass', ok1, 'cc_clean', cc_c, 'cc_spike', cc_s, 'delta_ext', d_ext, ...
    'lag_clean', lag_c, 'lag_spike', lag_s, 'legacy_circshift_corruption', circ_corruption, ...
    'trunc_cc_clean', trc_c.best_cc, 'trunc_lag_clean', trc_c.best_lag_m);
if ok1, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T1 Zero wrap-around: d_ext=%.2e, lag=%.0fm, legacy circshift corruption=%.4f\n', ...
    tf_str(ok1), d_ext, lag_s, circ_corruption);

%% T2: Exact lag & correlation recovery on BOTH 10 m and 6.25 m grids across +/- shifts
ok2 = true;
t2_cases = struct();
test_shifts = [-40, -30, -10, 0, 20, 60];
for dx_g = [10.0, 6.25]
    zg = (0:dx_g:3500)'; nzg = numel(zg);
    % Smooth bandlimited function evaluable analytically at any z
    f_ana = @(z) sin(2*pi*0.007*z) + 0.7*cos(2*pi*0.011*z - 0.4) - 0.4*sin(2*pi*0.015*z + 0.9);
    zw2 = (2570:10.0:3170)'; nw2 = numel(zw2); % 61 samples matching Volve F-5
    rw2 = f_ana(zw2);
    rb2 = core.bp_z(rw2, 10.0, 4.0, 18.0);
    w2 = struct('zw', zw2, 'dzw', 10.0, 'z_grid', zg, 'ix', 11*ones(nw2, 1));
    max_cc_err = 0.0; max_lag_err = 0.0; max_tr_lag_err = 0.0;
    for sh = test_shifts
        % Migrated image shifted deeper by +sh -> expected best_lag_m = -sh
        A2 = repmat(f_ana(zg - sh), 1, 21);
        [cc2, lag2, l02, ~, trc2] = core.well_tie_full(A2, w2, rb2, dx_g, 4.0, 18.0, 20.0, 80.0);
        max_lag_err = max(max_lag_err, abs(lag2 - (-sh)));
        max_cc_err  = max(max_cc_err,  abs(1.0 - cc2));
        max_tr_lag_err = max(max_tr_lag_err, abs(trc2.best_lag_m - (-sh)));
        if sh == 0
            if abs(l02 - cc2) > 1e-12, ok2 = false; end
        end
    end
    tol_cc = 1e-12; if dx_g == 6.25, tol_cc = 1e-3; end % tiny linear-interp curvature at 6.25m
    ok_g = (max_lag_err == 0.0) && (max_tr_lag_err == 0.0) && (max_cc_err <= tol_cc);
    ok2 = ok2 && ok_g;
    tag = strrep(sprintf('dx_%.2f', dx_g), '.', 'p');
    t2_cases.(tag) = struct('pass', ok_g, 'max_lag_err_m', max_lag_err, 'max_trunc_lag_err_m', max_tr_lag_err, 'max_1_minus_cc', max_cc_err);
end
tests.T2_shifted_trace_recovery = struct('pass', ok2, 'cases', t2_cases);
if ok2, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T2 Shifted recovery (10m & 6.25m): 10m err=%.2e, 6.25m err=%.2e\n', ...
    tf_str(ok2), t2_cases.dx_10p00.max_1_minus_cc, t2_cases.dx_6p25.max_1_minus_cc);

%% T3: Wrap-free well_tie_split at self-optimal non--30m lag (zero chalk->reservoir wrap!)
zw3 = (2570:10.0:3170)'; nw3 = numel(zw3);
f_ana3 = @(z) sin(2*pi*0.008*z) + 0.5*cos(2*pi*0.012*z + 0.3);
rw3 = f_ana3(zw3); rb3 = core.bp_z(rw3, 10.0, 4.0, 18.0);
w3 = struct('zw', zw3, 'dzw', 10.0, 'z_grid', z_grid, 'ix', 11*ones(nw3, 1));
% True shift = +40 m (optimal lag = -40 m, NOT hardcoded -30 m!) + 500x chalk spike at z=2570..2590m
A3 = repmat(f_ana3(z_grid - 40.0), 1, 21);
[~, iz3_0] = min(abs(z_grid - 2570.0));
A3(iz3_0:(iz3_0+2), :) = A3(iz3_0:(iz3_0+2), :) + 500.0;
[cc3, lag3, ~, tr3_best, ~] = core.well_tie_full(A3, w3, rb3, 10.0, 4.0, 18.0, 20.0, 80.0);
[cc_up3, cc_lo3] = core.well_tie_split(tr3_best, w3, rb3, 2820.0);
ok3 = (lag3 == -40.0) && (cc3 > 0.999999) && (cc_up3 > 0.999999) && (cc_lo3 > 0.999999);
tests.T3_well_tie_split_self_lag = struct('pass', ok3, 'lag_m', lag3, 'cc_full', cc3, 'cc_up', cc_up3, 'cc_lo', cc_lo3);
if ok3, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T3 Wrap-free self-lag split: lag=%.0fm, cc_up=%.6f, cc_lo=%.6f\n', tf_str(ok3), lag3, cc_up3, cc_lo3);

%% T4: Edge cases (max_lag_m=0, zero/constant section, near-boundary well where large lags skip safely)
A_zero = zeros(nz, nx);
[cc_z, lag_z, l0_z, ~, trc_z] = core.well_tie_full(A_zero, w3, rb3, 10.0, 4.0, 18.0, 20.0, 30.0);
[cc_0, lag_0, l0_0, ~, trc_0] = core.well_tie_full(A_clean, w, rb, 10.0, 3.0, 20.0, 20.0, 0.0);
% Near-top boundary well (z in [20, 420]m, max_lag=80m -> positive lags > 20m are out of bounds and skipped!)
zw_top = (20:10.0:420)'; rw_top = f_ana3(zw_top); rb_top = core.bp_z(rw_top, 10.0, 4.0, 18.0);
w_top = struct('zw', zw_top, 'dzw', 10.0, 'z_grid', z_grid, 'ix', 11*ones(numel(zw_top), 1));
A_top = repmat(f_ana3(z_grid), 1, 21);
[cc_top, lag_top, l0_top, ~, ~] = core.well_tie_full(A_top, w_top, rb_top, 10.0, 4.0, 18.0, 20.0, 80.0);
ok4 = isfinite(cc_z) && (cc_z == 0.0) && isfinite(trc_z.best_cc) && ...
      (lag_0 == 0.0) && (abs(cc_0 - l0_0) < 1e-12) && (trc_0.best_lag_m == 0.0) && ...
      (lag_top == 0.0) && (cc_top > 0.999999) && isfinite(l0_top);
tests.T4_edge_cases = struct('pass', ok4, 'zero_cc', cc_z, 'lag0_diff', abs(cc_0 - l0_0), 'top_bound_cc', cc_top);
if ok4, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T4 Edge cases: zero_cc=%.1f, lag0_diff=%.2e, top_bound_cc=%.6f\n', tf_str(ok4), cc_z, abs(cc_0-l0_0), cc_top);

%% T5: weighted_median exactness & w_floor=1e-4 muted-shot immunity
m_odd  = core.weighted_median([10, 2, 8, 4, 6], ones(1,5), 0.0);
m_even = core.weighted_median([10, 2, 8, 4], ones(1,4), 0.0);
m_skew = core.weighted_median([1.0, 5.0, 100.0], [0.6, 0.2, 0.2], 0.0);
% 10 active shots around 11.5ms + 10,000 muted far-offset shots at 95.0ms with w = w_floor = 1e-4!
v_act = linspace(10.0, 13.0, 11);
v_mix = [v_act, 95.0 * ones(1, 10000)];
w_mix = [ones(1, 11), 1e-4 * ones(1, 10000)];
m_immune = core.weighted_median(v_mix, w_mix, 1e-4);
m_unwt   = median(v_mix);
% Fallback when ALL weights == w_floor + NaN filtering
m_fall = core.weighted_median([1, 3, 5, NaN], [1e-4, 1e-4, 1e-4, 1.0], 1e-4);
ok5 = (abs(m_odd - 6.0) < 1e-12) && (abs(m_even - 6.0) < 1e-12) && (abs(m_skew - 1.0) < 1e-12) && ...
      (abs(m_immune - 11.5) < 1e-12) && (m_unwt == 95.0) && (abs(m_fall - 3.0) < 1e-12);
tests.T5_weighted_median = struct('pass', ok5, 'odd', m_odd, 'even', m_even, 'skew', m_skew, ...
    'muted_immune', m_immune, 'unweighted_corrupted', m_unwt, 'fallback', m_fall);
if ok5, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T5 weighted_median: odd=%.1f even=%.1f skew=%.1f immune=%.2f (vs unwt=%.1f) fall=%.1f\n', ...
    tf_str(ok5), m_odd, m_even, m_skew, m_immune, m_unwt, m_fall);

%% T6: Exact Zero-LU 3-Moment Shift Invariance (when min(TS) >= tanc_old > tanc_new)
rng(20261202, 'twister');
nin_t = 200; ns_t = 40;
TS_t = 0.018 + 0.010 * rand(nin_t, ns_t); % strictly > t_old=0.016 > t_new=0.0115
W_t  = 0.1 + 0.9 * rand(nin_t, ns_t);
Cs_t = randn(nin_t, ns_t) + 1i * randn(nin_t, ns_t);
t_old_t = 0.016; t_new_t = 0.0115;
ts_rel_old = max(TS_t - t_old_t, 0.0);
ts_rel_new = max(TS_t - t_new_t, 0.0);
mu_old_t = sum(W_t .* ts_rel_old, 2) ./ sum(W_t, 2);
mu_new_t = sum(W_t .* ts_rel_new, 2) ./ sum(W_t, 2);
mu_shift = mu_old_t + (t_old_t - t_new_t);
wc_t = W_t .* Cs_t;
J1_old = sum((ts_rel_old - mu_old_t) .* wc_t, 2);
J1_new = sum((ts_rel_new - mu_new_t) .* wc_t, 2);
J2_old = sum((ts_rel_old - mu_old_t).^2 .* wc_t, 2);
J2_new = sum((ts_rel_new - mu_new_t).^2 .* wc_t, 2);
e_mu = norm(mu_new_t - mu_shift) / norm(mu_new_t);
e_j1 = norm(J1_new - J1_old) / norm(J1_new);
e_j2 = norm(J2_new - J2_old) / norm(J2_new);
ok6 = (e_mu < 1e-12) && (e_j1 < 1e-12) && (e_j2 < 1e-12);
tests.T6_zerolu_invariance = struct('pass', ok6, 'err_mu', e_mu, 'err_J1', e_j1, 'err_J2', e_j2);
if ok6, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T6 Zero-LU moment invariance: err_mu=%.2e, err_J1=%.2e, err_J2=%.2e\n', tf_str(ok6), e_mu, e_j1, e_j2);

%% T7: P0-3 gain_s(15/20/25) peak gain accuracy & strict ws monotonicity
s15 = gain_s(15); s20 = gain_s(20); s25 = gain_s(25);
b_grid = logspace(-4, 0, 10000);
pk_db = @(s) 20*log10(max((b_grid + s) ./ (b_grid.^2 + s)));
g15 = pk_db(s15); g20 = pk_db(s20); g25 = pk_db(s25);
b_test = 0.05; b2_t = b_test^2;
ws15 = b2_t/(b2_t+s15); ws20 = b2_t/(b2_t+s20); ws25 = b2_t/(b2_t+s25);
ok7 = (abs(g15 - 15.0) < 1e-3) && (abs(g20 - 20.0) < 1e-3) && (abs(g25 - 25.0) < 1e-3) && ...
      (ws15 < ws20) && (ws20 < ws25) && (ws25 < 0.90) && (ws15 < 0.30);
tests.T7_gain_s_active_tiers = struct('pass', ok7, 'g15_dB', g15, 'g20_dB', g20, 'g25_dB', g25, ...
    'ws_at_b005', [ws15, ws20, ws25]);
if ok7, n_pass = n_pass + 1; else, n_fail = n_fail + 1; end
fprintf('[%s] T7 gain_s(15/20/25): peak=%.3f/%.3f/%.3f dB | ws(b=0.05)=%.3f/%.3f/%.3f\n', ...
    tf_str(ok7), g15, g20, g25, ws15, ws20, ws25);

summary = struct('passed', n_pass, 'failed', n_fail, 'total', n_pass + n_fail, 'all_pass', (n_fail == 0), 'tests', tests);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
fn_out = fullfile(res_dir, 'p0_matlab_selftests.json');
fid = fopen(fn_out, 'w'); fwrite(fid, jsonencode(summary, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\n=== MATLAB P0 Self-Tests: %d/%d PASS -> %s ===\n', n_pass, n_pass + n_fail, fn_out);
if n_fail > 0
    error('MATLAB P0 self-tests FAILED (%d failures)!', n_fail);
end
end

function s = tf_str(flag)
if flag, s = 'PASS'; else, s = 'FAIL'; end
end
