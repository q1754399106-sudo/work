function test_wp2_rtm_math()
% Comprehensive MATLAB unit tests for WP-2 zero-LU coupling operators
% (bayes_q_rtm_coupling_20261207). All tests MUST pass before PRE_RUN_HASHES lock!

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p1_geophysics_20261202\scripts');
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');

core  = uq_rtm_p1_core();
ccore = uq_rtm_coupling_core();

n_pass = 0; n_tot = 8;

%% T1: uq_tab_rel_bent exact parity with uq_rtm_p1_core.uq_tab_rel when c2 == 0
xg = linspace(0, 0.06, 601);
max_err_t1 = 0;
for f = [8.0, 25.0, 40.0]
    for sig = [0.0, 0.25, 0.447]
        for alp = [0.0, 0.25, 0.50]
            T0 = core.uq_tab_rel(f, xg, sig, alp, 25.0);
            T1 = ccore.uq_tab_rel_bent(f, xg, sig, alp, 25.0, 0.0, 120.0);
            max_err_t1 = max([max_err_t1, ...
                max(abs(T1.A - T0.A) ./ max(abs(T0.A), 1.0)), ...
                max(abs(T1.C - T0.C) ./ max(abs(T0.C), 1.0)), ...
                max(abs(T1.P - T0.P) ./ max(abs(T0.P), 1.0))]);
        end
    end
end
assert(max_err_t1 < 1e-14, 'T1 FAILED: err=%.3e', max_err_t1);
fprintf('T1 PASS: uq_tab_rel_bent(c2=0) vs uq_tab_rel max_err = %.3e\n', max_err_t1);
n_pass = n_pass + 1;

%% T2: uq_tab_rel_bent c2 > 0 monotonicity, 65% passive cap, and causal dispersion sign
f = 38.0; sig = 0.0; Q_nom = 120.0;
T_c0  = ccore.uq_tab_rel_bent(f, xg, sig, 0.5, 25.0, 0.0, Q_nom);
T_c05 = ccore.uq_tab_rel_bent(f, xg, sig, 0.5, 25.0, 0.5, Q_nom);
T_c15 = ccore.uq_tab_rel_bent(f, xg, sig, 0.5, 25.0, 1.5, Q_nom);
T_c20 = ccore.uq_tab_rel_bent(f, xg, sig, 0.5, 25.0, 2.0, Q_nom);
% Positive c2 flattens attenuation => |T.A| decreases monotonically & stays >= exp(0.35 * pi * f * xg)
assert(all(abs(T_c05.A) <= abs(T_c0.A) + 1e-12), 'T2 mono 0.5 failed');
assert(all(abs(T_c15.A) <= abs(T_c05.A) + 1e-12), 'T2 mono 1.5 failed');
assert(all(abs(T_c20.A) >= exp(0.35 * pi * f * xg) - 1e-12), 'T2 65%% cap violated');
assert(max(abs(angle(T_c15.P) - angle(T_c0.P))) < 1e-14, 'T2 phase altered by c2');
% Exact dispersion phase sign: f > fref => angle(P) < 0, f < fref => angle(P) > 0
T_hi = ccore.uq_tab_rel_bent(35.0, [0.01], 0.0, 0.0, 25.0, 0.0, 120.0);
T_lo = ccore.uq_tab_rel_bent(12.0, [0.01], 0.0, 0.0, 25.0, 0.0, 120.0);
assert(angle(T_hi.P) < 0 && angle(T_lo.P) > 0, 'T2 dispersion sign wrong');
% Check Q_nom invariance of physical tau = Q_nom * (t*_120 / (Q_nom/120))
x_120 = 0.010; Q_alt = 240.0; m_eff = Q_alt / 120.0;
T_qalt = ccore.uq_tab_rel_bent(35.0, x_120 / m_eff, 0.0, 0.0, 25.0, 0.8, Q_alt);
tau_phys = 120.0 * x_120;
att_exp = max(pi*35*(tau_phys/Q_alt) - min((tau_phys/0.8)*0.8e-3*(35-10)^2, 0.65*pi*35*(tau_phys/Q_alt)), 0);
assert(abs(log(abs(T_qalt.A)) - att_exp) < 1e-13, 'T2 tau_phys scaling mismatch');
fprintf('T2 PASS: bent monotonicity, 65%% cap, dispersion sign, and tau=120*t*(120) exact\n');
n_pass = n_pass + 1;

%% T3: Exact m_eff = Q_res / 120 scaling in 2-moment & 3-moment vs direct per-shot summation
rng(20261207, 'twister');
nin = 64; ns = 20; f_t = 22.0; Q_res = 240.0; m_eff = Q_res / 120.0;
mu_120 = single(0.008 + 0.004 * rand(nin, 1));
d_ts   = single(0.0005 * randn(nin, ns)); % realistic small aperture t* spread (~0.5 ms)
d_ts   = d_ts - mean(d_ts, 2);
ts_120 = max(mu_120 + d_ts, single(0.0005));
w_s    = single(0.5 + rand(nin, ns));
mu_120 = sum(w_s .* ts_120, 2) ./ sum(w_s, 2);
Cs     = single(randn(nin, ns) + 1i * randn(nin, ns));
wc     = w_s .* Cs;
dd     = ts_120 - mu_120;
J0 = sum(wc, 2); J1 = sum(dd .* wc, 2); J2 = sum((dd.^2) .* wc, 2);
iv = single(0.05 + 0.1 * rand(nin, 1));
s20 = ccore.gain_s_local(20.0);
xg_t = single(linspace(0, 0.05, 1201));

% Direct exact per-shot evaluation with t*(Q_res) = ts_120 * (120 / Q_res)
ts_true = double(ts_120) * (120.0 / Q_res);
img_exact = zeros(nin, 1);
for s = 1:ns
    Ts = ccore.uq_tab_rel_bent(f_t, ts_true(:, s)', 0.35, 0.50, 25.0, 0.6, Q_res);
    reg = s20 * Ts.C(:) + double(iv);
    Hs = (Ts.A(:) + reg .* Ts.P(:)) ./ (1.0 + reg);
    img_exact = img_exact + real(Hs .* double(wc(:, s)));
end
img_2m = double(ccore.eval_2moment_rel_bent(J0, J1, mu_120, iv, f_t, m_eff, 0.35, 0.50, 25.0, xg_t, s20, 0.6, 120.0));
img_3m = double(ccore.eval_3moment_rel_bent(J0, J1, J2, mu_120, iv, f_t, m_eff, 0.35, 0.50, 25.0, xg_t, s20, 0.6, 120.0));
rel_2m = norm(img_2m - img_exact) / norm(img_exact);
rel_3m = norm(img_3m - img_exact) / norm(img_exact);
assert(rel_2m < 2e-3 && rel_3m < 2e-4, 'T3 FAILED: rel2=%.3e, rel3=%.3e', rel_2m, rel_3m);
fprintf('T3 PASS: m_eff=Q_res/120 exact scaling vs direct sum: rel_2m=%.3e, rel_3m=%.3e\n', rel_2m, rel_3m);
n_pass = n_pass + 1;

%% T4: Null attenuation Q_res = Inf returns exact real(J0)
im2_inf = ccore.eval_2moment_rel_bent(J0, J1, mu_120, iv, f_t, Inf, 0.447, 0.5, 25.0, xg_t, s20, 0.5, 120.0);
im3_inf = ccore.eval_3moment_rel_bent(J0, J1, J2, mu_120, iv, f_t, Inf, 0.447, 0.5, 25.0, xg_t, s20, 0.5, 120.0);
assert(max(abs(im2_inf - real(J0))) == 0 && max(abs(im3_inf - real(J0))) == 0, 'T4 Inf limit failed');
fprintf('T4 PASS: Q_res = Inf returns bit-exact real(J0)\n');
n_pass = n_pass + 1;

%% T5: make_extended_xg preserves bit-identical first 1201 nodes & zero drift on mu_old
[xg_ext, xg_old, dxg_old] = ccore.make_extended_xg(0.042, 0.115, 1201);
assert(isequal(xg_ext(1:1201), xg_old), 'T5 prefix not bit-exact');
assert(xg_ext(end) >= 0.115, 'T5 tail too short');
assert(abs(double(xg_ext(2) - xg_ext(1)) - double(single(dxg_old))) == 0, 'T5 step drift');
im_old = ccore.eval_2moment_rel_bent(J0, J1, mu_120, iv, 35.0, 0.6, 0.447, 0.0, 25.0, xg_old, 1e-7, 0.0, 120.0);
im_ext = ccore.eval_2moment_rel_bent(J0, J1, mu_120, iv, 35.0, 0.6, 0.447, 0.0, 25.0, xg_ext, 1e-7, 0.0, 120.0);
assert(max(abs(double(im_old) - double(im_ext))) == 0.0, 'T5 drift nonzero: %.3e', max(abs(double(im_old)-double(im_ext))));
fprintf('T5 PASS: make_extended_xg bit-exact prefix (n=%d -> %d), eval drift = 0.0\n', numel(xg_old), numel(xg_ext));
n_pass = n_pass + 1;

%% T6: Sub-window prep_image is BIT-EXACT inside [2600, 3200] m and [1600, 2400] m
dx = 6.25; z_full = (0:575)' * dx; nxi = 24;
rng(9, 'twister'); V_full = randn(numel(z_full), nxi);
A_full = core.prep_image(V_full(:), numel(z_full), nxi, z_full, dx, 40.0, 150.0);
iz_rs = find(z_full >= 2400.0 & z_full <= 3400.0);
A_rsub = core.prep_image(reshape(V_full(iz_rs, :), [], 1), numel(iz_rs), nxi, z_full(iz_rs), dx, 40.0, 150.0);
m_f = (z_full >= 2600.0 & z_full <= 3200.0);
m_s = (z_full(iz_rs) >= 2600.0 & z_full(iz_rs) <= 3200.0);
err_rsub = max(abs(A_full(m_f, :) - A_rsub(m_s, :)), [], 'all');
iz_os = find(z_full >= 1420.0 & z_full <= 2580.0);
A_osub = core.prep_image(reshape(V_full(iz_os, :), [], 1), numel(iz_os), nxi, z_full(iz_os), dx, 40.0, 150.0);
mo_f = (z_full >= 1600.0 & z_full <= 2400.0);
mo_s = (z_full(iz_os) >= 1600.0 & z_full(iz_os) <= 2400.0);
err_osub = max(abs(A_full(mo_f, :) - A_osub(mo_s, :)), [], 'all');
assert(err_rsub < 1e-14 && err_osub < 1e-14, 'T6 subwindow prep_image drift: %.3e / %.3e', err_rsub, err_osub);
fprintf('T6 PASS: sub-window prep_image bit-exact (res err=%.3e, ovb err=%.3e)\n', err_rsub, err_osub);
n_pass = n_pass + 1;

%% T7: Strict >= 300 m well exclusion on actual F-5 & F-14 trajectories
well_dir = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
x_test = -3000:6.25:2000; z_test = 0:6.25:3600;
w5  = core.load_well(fullfile(well_dir, 'well_F-5.bin'),  z_test, x_test);
w14 = core.load_well(fullfile(well_dir, 'well_F-14.bin'), z_test, x_test);
[bgm, wi] = ccore.well_exclusion_mask(x_test, [-2500, 1500], w5.sw, w14.sw, 300.0);
assert(wi.min_dist_F5_m >= 300.0 && wi.min_dist_F14_m >= 300.0 && nnz(bgm) > 300, 'T7 well exclusion failed');
fprintf('T7 PASS: well_exclusion_mask min_d(F5)=%.2fm, min_d(F14)=%.2fm, kept=%d/%d cols\n', ...
    wi.min_dist_F5_m, wi.min_dist_F14_m, wi.n_cols_kept_bg, wi.n_cols_total_in_range);
n_pass = n_pass + 1;

%% T8: Zero circshift across all .m scripts in project
mfiles = dir(fullfile(root, 'scripts', '*.m'));
hits = {};
for k = 1:numel(mfiles)
    txt = fileread(fullfile(mfiles(k).folder, mfiles(k).name));
    if ~isempty(regexp(txt, '\<circshift\>', 'once'))
        hits{end+1} = mfiles(k).name; %#ok<AGROW>
    end
end
assert(isempty(hits), 'T8 circshift found in: %s', strjoin(hits, ', '));
fprintf('T8 PASS: zero circshift across %d .m scripts\n', numel(mfiles));
n_pass = n_pass + 1;

fprintf('ALL_WP2_UNIT_TESTS_PASS=%d (%d/%d)\n', n_pass == n_tot, n_pass, n_tot);
end
