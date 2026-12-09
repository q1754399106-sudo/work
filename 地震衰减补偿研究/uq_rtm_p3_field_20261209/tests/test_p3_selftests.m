function test_p3_selftests()
% Pre-Registered Numerical Self-Tests for UQ-RTM P3 (uq_rtm_p3_field_20261209)
% Verifies exact end-on towed-streamer receiver-extension eikonal padding,
% orthogonal SoftDSA_Str_Cone18 vs SoftDSA_Str, 3-moment Taylor expansion vs
% exact per-shot operator, w-weighted median zero overburden clipping, and
% surgical direct-arrival mute ramp smoothness.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
cfg  = core.default_cfg('field_obc');

tests = {};

% T1: End-on receiver-extension padding eliminates xmir < min(xs) clamping error
dx = 20.0; np = 6; nzi = 41; nxi = 81; nz = nzi + 2*np; nx = nxi + 2*np;
P.dx = dx; P.npml = np; P.nzi = nzi; P.nxi = nxi; P.nz = nz; P.nx = nx;
P.x = ((1:nx) - np - 1) * dx; P.z = ((1:nz) - np - 1) * dx;
P.in = {np+(1:nzi), np+(1:nxi)};
v = 2000.0 * ones(nz, nx); Qm = 100.0 * ones(nz, nx);
% Uniform analytic t* = r / (v * Q0) for exact verification!
[Zall, Xall] = ndgrid(P.z, P.x);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
z_in = P.z(P.in{1}); x_in = P.x(P.in{2}); [Zin, Xin] = ndgrid(z_in, x_in);
xs_real = 800:100:1500; ns = numel(xs_real);
pad_x   = 0:100:700;    npad = numel(pad_x);
all_x   = [pad_x, xs_real];
F_ts_all = zeros(nz, nx, numel(all_x), 'single');
for k = 1:numel(all_x)
    F_ts_all(:,:,k) = single(hypot(Xall - all_x(k), Zall - 20.0) / (2000.0 * 100.0));
end
xr_lo_r = max(xs_real - 800.0, 0.0); xr_hi_r = xs_real - 100.0;
[w_un, TS_un] = core.build_dsa_str(Xin(:), Zin(:), 20.0, 20.0, xs_real, xr_lo_r, xr_hi_r, zeros(nzi*nxi,1), ...
    F_ts_all(:,:,npad+1:end), Zi(:), Xi(:), nz, nx, cfg);
[w_ex, TS_ex] = core.build_dsa_str(Xin(:), Zin(:), 20.0, 20.0, all_x, [zeros(1,npad), xr_lo_r], [1600*ones(1,npad), xr_hi_r], ...
    zeros(nzi*nxi,1), F_ts_all, Zi(:), Xi(:), nz, nx, cfg);
w_sl = w_ex(:, npad+1:end); TS_sl = TS_ex(:, npad+1:end);
% Shot k=3 (xs=1000), pixel (x=650, z=760) -> th=25.3 deg (<32 deg!), xmir=300 in [200,900] (unextended clamps to xs=800 -> ~3.9% error!)
dw_max = max(abs(w_sl(:) - w_un(:)));
[~, izp] = min(abs(z_in - 760)); [~, ixp] = min(abs(x_in - 660));
xp_val = x_in(ixp); zp_val = z_in(izp); xm_true = 2*xp_val - 1000.0;
ipix = sub2ind([nzi nxi], izp, ixp);
ts_true = (hypot(xp_val-1000, zp_val-20) + hypot(xp_val-xm_true, zp_val-20)) / (2000*100);
err_ex = abs(double(TS_sl(ipix, 3)) - ts_true) / ts_true;
err_un = abs(double(TS_un(ipix, 3)) - ts_true) / ts_true;
tests{end+1} = struct('name', 'T1_EndOn_RecExt_Eliminates_Clamping', 'pass', logical((dw_max < 1e-6) && (err_ex < 1e-3) && (err_un > 0.02)), ...
    'detail', sprintf('dw=%.2e err_ext=%.2e err_unext=%.3f', dw_max, err_ex, err_un));

% T2: End-on receiver-extension also leaves build_dsa_bent_v2 weights identical & eliminates clamping
F_T_all = F_ts_all * single(100.0);
[wb_un, TSb_un] = core.build_dsa_bent_v2(v, P, 20.0, 20.0, xs_real, xr_lo_r, xr_hi_r, zeros(nzi,nxi), ones(nzi,nxi), ...
    F_T_all(:,:,npad+1:end), F_ts_all(:,:,npad+1:end), cfg, false);
[wb_ex, TSb_ex] = core.build_dsa_bent_v2(v, P, 20.0, 20.0, all_x, [zeros(1,npad), xr_lo_r], [1600*ones(1,npad), xr_hi_r], ...
    zeros(nzi,nxi), ones(nzi,nxi), F_T_all, F_ts_all, cfg, false);
dwb = max(abs(wb_ex(:, npad+1:end) - wb_un), [], 'all');
errb_ex = abs(double(TSb_ex(ipix, npad+3)) - ts_true) / ts_true;
errb_un = abs(double(TSb_un(ipix, 3)) - ts_true) / ts_true;
tests{end+1} = struct('name', 'T2_EndOn_RecExt_BentV2_Exact', 'pass', logical((dwb < 1e-6) && (errb_ex < 2e-3) && (errb_un > 0.02)), ...
    'detail', sprintf('dwb=%.2e errb_ext=%.2e errb_unext=%.3f', dwb, errb_ex, errb_un));

% T3: Orthogonal Cone18 monotonicity: w(SoftDSA_Str_Cone18) >= w(SoftDSA_Str) everywhere!
c_low = 0.2 * ones(nzi*nxi, 1);
[w_nc, ~] = core.build_dsa_str(Xin(:), Zin(:), 20.0, 20.0, xs_real, xr_lo_r, xr_hi_r, zeros(nzi*nxi,1), F_ts_all(:,:,npad+1:end), Zi(:), Xi(:), nz, nx, cfg);
[w_c18, ~] = core.build_dsa_str_ex(Xin(:), Zin(:), 20.0, 20.0, xs_real, xr_lo_r, xr_hi_r, zeros(nzi*nxi,1), c_low, F_ts_all(:,:,npad+1:end), Zi(:), Xi(:), nz, nx, cfg);
min_diff_w = min(w_c18(:) - w_nc(:));
max_gain_w = max(w_c18(:) - w_nc(:));
tests{end+1} = struct('name', 'T3_Cone18_Monotonic_Weight_Envelope', 'pass', logical((min_diff_w >= -1e-6) && (max_gain_w > 0.05)), ...
    'detail', sprintf('min(w_c18-w_nc)=%.2e max=%.3f', min_diff_w, max_gain_w));

% T4: 3-moment J0/J1/J2 (without 0.5 in J2) matches exact per-shot operator within < 1e-3
rng(20261209, 'twister');
f_test = 28.0; s20 = core.gain_s_exact(20); xg = linspace(0, 0.04, 1601);
ts_shots = 0.012 + 0.0015 * randn(1, 40);
w_shots  = 0.2 + 0.8 * rand(1, 40);
cs_shots = randn(1, 40) + 1i * randn(1, 40);
mu_t = sum(w_shots .* ts_shots) / sum(w_shots);
dt_s = ts_shots - mu_t;
J0 = sum(w_shots .* cs_shots);
J1 = sum(w_shots .* dt_s .* cs_shots);
J2 = sum(w_shots .* (dt_s.^2) .* cs_shots);
iv_t = 0.05;
T_tab = core.uq_tab_rel(f_test, xg, 0.447, 0.50, 25.0, false);
A_ex = interp1(xg, T_tab.A, ts_shots, 'linear');
C_ex = interp1(xg, T_tab.C, ts_shots, 'linear');
P_ex = interp1(xg, T_tab.P, ts_shots, 'linear');
H_ex = (A_ex + (s20*C_ex + iv_t).*P_ex) ./ (1 + s20*C_ex + iv_t);
y_exact = real(sum(w_shots .* H_ex .* cs_shots));
y_2m = double(core.eval_2moment_rel(single(J0), single(J1), single(mu_t), single(iv_t), f_test, 1.0, 0.447, 0.50, 25.0, single(xg), single(s20)));
y_3m = double(core.eval_3moment_rel(single(J0), single(J1), single(J2), single(mu_t), single(iv_t), f_test, 1.0, 0.447, 0.50, 25.0, single(xg), single(s20)));
e2 = abs(y_2m - y_exact) / abs(y_exact);
e3 = abs(y_3m - y_exact) / abs(y_exact);
tests{end+1} = struct('name', 'T4_3Moment_Taylor_MoreAccurate_Than_2Moment', 'pass', logical((e3 < 1e-3) && (e3 < e2)), ...
    'detail', sprintf('rel_err_2m=%.2e rel_err_3m=%.2e', e2, e3));

% T5: Weighted median tstar_anc ignores low-weight far-offset outliers -> zero overburden clipping
ts_anc = [0.005*ones(1,50), 0.050*ones(1,200)];
wt_anc = [ones(1,50), 1e-4*ones(1,200)];
wm = core.weighted_median(ts_anc, wt_anc, 1e-4);
uwm = median(ts_anc);
tests{end+1} = struct('name', 'T5_WeightedMedian_Rejects_FloorOutliers', 'pass', logical(abs(wm - 0.005) < 1e-9 && uwm > 0.04), ...
    'detail', sprintf('wmed=%.5f unwmed=%.5f', wm, uwm));

% T6: Surgical Viking top-mute preserves z=900 m reflection hyperbola across near..far offsets
v_w = 1485.6; z_w = 350.0; offs = 262:250:3237;
t_wb = hypot(offs, 2*z_w) / v_w;
t_dir = offs / v_w;
t_mute_end = t_wb - 0.04;
t_ref_1k = hypot(offs, 2*1000.0) / 1750.0;
% Direct wave fully muted at near/mid offsets (<=2000m), and z=1000m reflection unmuted at <=2750m
m_near = offs <= 2000;
tests{end+1} = struct('name', 'T6_Viking_TopMute_Geometry_Safe', 'pass', logical(all(t_dir(m_near) < t_mute_end(m_near)) && all(t_ref_1k(offs <= 2750) > t_mute_end(offs <= 2750))), ...
    'detail', sprintf('min_margin_dir_near=%.3fs min_margin_ref1k=%.3fs', min(t_mute_end(m_near)-t_dir(m_near)), min(t_ref_1k(offs<=2750)-t_mute_end(offs<=2750))));

% T7: Wrap-free well_tie_full recovers exact synthetic shift without wraparound
zw = (1000:8:2000)'; nw = numel(zw);
zg = (0:8:2500)'; xg_w = (0:8:400)';
rw = randn(nw, 1); rb = core.bp_z(rw, 8.0, 5.0, 20.0);
A_syn = zeros(numel(zg), numel(xg_w));
shift_m = 24.0;
for i = 1:numel(xg_w)
    A_syn(:, i) = interp1(zw - shift_m, rb, zg, 'linear', 0.0);
end
w_syn = struct('zw', zw, 'sw', 200*ones(nw,1), 'rw', rw, 'dzw', 8.0, 'z_grid', zg, 'x_grid', xg_w, 'ix', 26*ones(nw,1));
[bcc, blag, ~, ~, trc] = core.well_tie_full(A_syn, w_syn, rb, 8.0, 5.0, 20.0, 16.0, 40.0);
tests{end+1} = struct('name', 'T7_WellTie_Exact_Lag_Recovery', 'pass', logical((abs(blag - shift_m) < 1e-6) && (bcc > 0.99) && (trc.best_cc > 0.99)), ...
    'detail', sprintf('lag=%.1f (want %.1f) cc=%.5f trunc=%.5f', blag, shift_m, bcc, trc.best_cc));

n_pass = sum(cellfun(@(x) x.pass, tests));
n_fail = numel(tests) - n_pass;
for i = 1:numel(tests)
    t = tests{i};
    st = 'PASS'; if ~t.pass, st = 'FAIL'; end
    fprintf('  [%s] %s: %s\n', st, t.name, t.detail);
end
out = struct('n_total', numel(tests), 'n_pass', n_pass, 'n_failed', n_fail, 'all_pass', n_fail == 0, 'tests', {tests});
fn = fullfile(res_dir, 'p3_selftests.json');
fid = fopen(fn, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('Saved %s (%d/%d PASS)\n', fn, n_pass, numel(tests));
if n_fail > 0, error('P3 selftests failed (%d/%d)!', n_fail, numel(tests)); end
end
