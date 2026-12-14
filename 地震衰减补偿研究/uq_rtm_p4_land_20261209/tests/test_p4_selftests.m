function test_p4_selftests()
% Numerical Pre-Run Unit Self-Tests for UQ-RTM P4 Onshore Land Validation (7 tests)
% Reuses frozen uq_rtm_p2_core.m READ-ONLY. Outputs results/p4_selftests.json.
fprintf('STARTED test_p4_selftests\n'); drawnow;
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
cfg  = core.default_cfg('field_obc');
tests = {};

% T1: Topographic land Q mask preserves finite Q in dry alluvium (Vp=1250 m/s < 1500) and Inf strictly above z_surf
nx = 40; nz = 50; dx = 10.0;
z = (0:nz-1)' * dx; x = (0:nx-1) * dx;
z_surf = 100.0 + 0.05 * x; % gentle slope
vp = 1250.0 + 4.0 * max(z - z_surf, 0.0);
sub_mask = (z >= z_surf - dx);
Qm = 100.0 * ones(nz, nx);
Qm(~sub_mask) = Inf;
Qm_marine = Qm; Qm_marine(vp < 1500.0) = Inf;
s_mig = 1.0 ./ vp;
iz_s = round(z_surf(20) / dx) + 1;
ts = core.eikonal_factored_tstar(s_mig, Qm, dx, iz_s, 20, 0.5, 6);
ts_mar = core.eikonal_factored_tstar(s_mig, Qm_marine, dx, iz_s, 20, 0.5, 6);
sub_lowv = (z >= z_surf) & (vp < 1500.0);
ts_below = ts(iz_s + 10, 20);
ts_expect = trapz(z(iz_s:(iz_s+10)), 1.0 ./ (vp(iz_s:(iz_s+10), 20) * 100.0));
rel_err_t1 = abs(ts_below - ts_expect) / ts_expect;
ok1 = all(isfinite(Qm(sub_lowv))) && all(isinf(Qm(~sub_mask))) && (sum(sub_lowv(:)) > 100) && (rel_err_t1 < 0.02) && (ts_mar(iz_s + 10, 20) < 0.5 * ts_below);
tests{end+1} = struct('id', 'T1_TopographicLandQ_LowVpFinite', 'pass', ok1, ...
    'detail', sprintf('lowv_subsurf=%d, ts_land=%.5fs vs exact=%.5fs (rel_err=%.4f), marine_bug=%.5fs', sum(sub_lowv(:)), ts_below, ts_expect, rel_err_t1, ts_mar(iz_s + 10, 20)));

% T2: Receiver-extension dummy eikonal column avoids asymmetric xmir clamping on slanted topography
nx2 = 81; nz2 = 61; dx2 = 20.0;
x2 = (0:nx2-1) * dx2; z2 = (0:nz2-1)' * dx2;
v2 = 2500.0 * ones(nz2, nx2); s2 = 1.0 ./ v2;
zs_line = 200.0 + 0.05 * x2;
Q2 = 100.0 * ones(nz2, nx2); Q2(z2 < zs_line) = Inf;
xs_real = 800:100:1400; pad_x = 0:100:700;
all_x = [pad_x, xs_real];
all_ix = round(all_x / dx2) + 1;
all_iz = round(interp1(x2, zs_line, all_x) / dx2) + 1;
F_ext = zeros(nz2, nx2, numel(all_x), 'single');
for k = 1:numel(all_x)
    F_ext(:,:,k) = single(core.eikonal_factored_tstar(s2, Q2, dx2, all_iz(k), all_ix(k), 0.5, 6));
end
npad = numel(pad_x);
xq = 660.0; zq = 760.0; xi_q = round(xq/dx2)+1; zi_q = round(zq/dx2)+1;
[~, ts_ext] = core.build_dsa_str(xq, zq, z2(all_iz), median(zs_line), all_x, zeros(size(all_x)), 1600*ones(size(all_x)), 0.0, F_ext, zi_q, xi_q, nz2, nx2, cfg);
[~, ts_no]  = core.build_dsa_str(xq, zq, z2(all_iz(npad+1:end)), median(zs_line), xs_real, zeros(size(xs_real)), 1600*ones(size(xs_real)), 0.0, F_ext(:,:,npad+1:end), zi_q, xi_q, nz2, nx2, cfg);
k_test = 3; % xs=1000 -> xmir=320 (< xs_real(1)=800)
zr_mir = interp1(x2, zs_line, 320.0);
ts_true = (hypot(xq - 1000.0, zq - z2(all_iz(npad+k_test))) + hypot(xq - 320.0, zq - zr_mir)) / (2500.0 * 100.0);
e_ext = abs(double(ts_ext(1, npad+k_test)) - ts_true) / ts_true;
e_no  = abs(double(ts_no(1, k_test)) - ts_true) / ts_true;
ok2 = (e_ext < 0.02) && (e_no > 2.0 * e_ext);
tests{end+1} = struct('id', 'T2_TopographicRecExt_NoClamp', 'pass', ok2, ...
    'detail', sprintf('err_ext=%.4f vs err_unext=%.4f', e_ext, e_no));

% T3: Weighted median anchor prevents overburden clipping under low-weight boundary outlier t*
rng(42);
ts_anc = [0.008 + 0.0005*randn(1, 500), 0.045 * ones(1, 600)];
w_anc  = [ones(1, 500), 1e-4 * ones(1, 600)];
t_unw = median(ts_anc);
t_wm  = core.weighted_median(ts_anc, w_anc, 1e-4);
ok3 = (abs(t_wm - 0.008) < 0.0005) && (t_unw > 0.04);
tests{end+1} = struct('id', 'T3_WeightedMedianAnchor_ZeroBias', 'pass', ok3, ...
    'detail', sprintf('t_unw=%.4fs, t_wmed=%.4fs (expect ~0.0080s)', t_unw, t_wm));

% T4: 3-moment Taylor evaluation on low-Q land regime (Q=40, m=0.6 -> m_eff=0.24) with 3201-node dynamic xg
max_ts = 0.015; m_low = 0.24;
xg = single(linspace(0, 1.05 * max_ts / m_low + 1e-6, 3201));
s20 = single(core.gain_s_exact(20));
mu = single(0.010); dts = single(linspace(-0.0015, 0.0015, 41));
cs = complex(single(cos(2*pi*25*dts)), single(sin(2*pi*25*dts)));
J0 = sum(cs); J1 = sum(dts .* cs); J2 = sum((dts.^2) .* cs);
iv = single(0.15); f_t = 30.0;
v3 = double(core.eval_3moment_rel(J0, J1, J2, mu, iv, f_t, m_low, 0.447, 0.50, 25.0, xg, s20));
v_exact = 0.0;
for k = 1:numel(dts)
    v_exact = v_exact + double(core.eval_3moment_rel(cs(k), single(0), single(0), mu + dts(k), iv, f_t, m_low, 0.447, 0.50, 25.0, xg, s20));
end
rel_t4 = abs(v3 - v_exact) / max(abs(v_exact), 1e-12);
ok4 = (rel_t4 < 0.01) && (max_ts / m_low < double(xg(end)));
tests{end+1} = struct('id', 'T4_ThreeMoment_LowQLand_Accuracy', 'pass', ok4, ...
    'detail', sprintf('Q_eff_m=%.2f, v3=%.6f vs exact=%.6f (rel_err=%.2e)', m_low, v3, v_exact, rel_t4));

% T5: Concatenated multi-Q batched eval_3moment_rel equals sequential per-Q evaluation to <1e-12
rng(7); np = 200;
j0 = complex(single(randn(np,1)), single(randn(np,1)));
j1 = complex(single(1e-3*randn(np,1)), single(1e-3*randn(np,1)));
j2 = complex(single(1e-6*randn(np,1)), single(1e-6*randn(np,1)));
muv = single(0.004 + 0.008*rand(np,1));
ivv = single(0.05 + 0.5*rand(np,1));
m_a = [0.6, 1.0, 1.4]; m_b = [0.42, 0.70, 0.98];
vc = core.eval_3moment_rel(j0, j1, j2, muv, ivv, 28.0, [m_a, m_b], 0.447, 0.50, 25.0, xg, s20);
va = core.eval_3moment_rel(j0, j1, j2, muv, ivv, 28.0, m_a, 0.447, 0.50, 25.0, xg, s20);
vb = core.eval_3moment_rel(j0, j1, j2, muv, ivv, 28.0, m_b, 0.447, 0.50, 25.0, xg, s20);
diff_t5 = max(abs(double(vc) - double([va, vb])), [], 'all');
ok5 = (diff_t5 < 1e-12);
tests{end+1} = struct('id', 'T5_BatchedPass2_ExactParity', 'pass', ok5, ...
    'detail', sprintf('max_abs_diff=%.2e (<1e-12)', diff_t5));

% T6: Frequency-independent scalar trace scaling preserves exact spectral log-amplitude slope
dt = 0.001; nt = 3200; t = (0:nt-1)*dt;
ff = (0:nt/2)/(nt*dt);
S0 = exp(-pi * ff * 0.012);
tr = irfft_local(S0, nt);
scale = 3.71928;
F1 = abs(fft(tr)); F1 = F1(1:nt/2+1);
F2 = abs(fft(scale * tr)); F2 = F2(1:nt/2+1);
fm = (ff >= 12.0) & (ff <= 33.5);
p1 = polyfit(ff(fm), log(F1(fm)), 1);
p2 = polyfit(ff(fm), log(F2(fm)), 1);
ds = abs(p1(1) - p2(1));
ok6 = (ds < 1e-12);
tests{end+1} = struct('id', 'T6_ScalarTraceBalance_SlopeInvariant', 'pass', ok6, ...
    'detail', sprintf('slope1=%.8f slope2=%.8f diff=%.2e', p1(1), p2(1), ds));

% T7: Wrap-free vertical lag recovery (no circular wrap!) recovers exact +28 m shift
nz7 = 160; nx7 = 20; dx7 = 7.0;
zz = (0:nz7-1)' * dx7;
sig0 = exp(-0.5*((zz - 520)/18).^2) .* cos(2*pi*(zz - 520)/70);
R7 = repmat(sig0, 1, nx7);
L_true = 4; % +28 m
A7 = zeros(nz7, nx7);
A7((1+L_true):end, :) = R7(1:(end-L_true), :);
wz = 30:130; wx = 1:nx7;
best_c = -Inf; best_l = 0;
for L = -10:10
    wza = wz + L; ok = (wza >= 1) & (wza <= nz7);
    cw = core.cc(A7(wza(ok), wx), R7(wz(ok), wx));
    if cw > best_c, best_c = cw; best_l = L * dx7; end
end
% Also check boundary impulse does NOT wrap from bottom to top
R_edge = zeros(nz7, 1); R_edge(32) = 1.0;
A_edge = zeros(nz7, 1); A_edge(end-2) = 1.0;
wza = wz - 5; ok = (wza >= 1) & (wza <= nz7);
c_edge = core.cc(A_edge(wza(ok)), R_edge(wz(ok)));
ok7 = (abs(best_l - 28.0) < 1e-9) && (best_c > 0.9999) && (abs(c_edge) < 1e-12);
tests{end+1} = struct('id', 'T7_WrapFreeLagCC_ExactNoWrap', 'pass', ok7, ...
    'detail', sprintf('best_lag=%.1fm (expect 28.0m), cc=%.6f, edge_wrap_cc=%.2e', best_l, best_c, c_edge));

n_pass = sum(cellfun(@(s) s.pass, tests));
n_fail = numel(tests) - n_pass;
out = struct('suite', 'p4_selftests', 'n_total', numel(tests), 'n_pass', n_pass, 'n_fail', n_fail, ...
    'n_failed', n_fail, 'all_pass', (n_fail == 0), 'tests', {tests});
out_p = fullfile(res_dir, 'p4_selftests.json');
fid = fopen(out_p, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('=== P4 SELFTESTS: %d/%d PASS, %d FAIL ===\n', n_pass, numel(tests), n_fail);
for i = 1:numel(tests)
    tag = 'PASS'; if ~tests{i}.pass, tag = 'FAIL'; end
    fprintf('  [%s] %s: %s\n', tag, tests{i}.id, tests{i}.detail);
end
if n_fail > 0, error('P4 selftests failed!'); end
end

function x = irfft_local(S_pos, n)
S_full = [S_pos, conj(S_pos(end-1:-1:2))];
x = real(ifft(S_full, n));
end
