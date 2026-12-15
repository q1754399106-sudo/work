function test_p5_land_rays()
% MATLAB Unit Tests for P5 Gate-0 build_dsa_bent_land (P5_G0_0 verification).
%   M1: Exact parity with frozen P2 build_dsa_bent_v2 when flat z_rec_0 & inc_max_deg=85
%   M2: Exact 0.000 m topographic stop error on REAL Utah FORGE L302 258.4 m steep relief
%   M3: Exact zero excess weight for steep rays |theta_i| >= 50 deg under inc_max_deg=50
%   M4: Zero NaN/Inf across all outputs

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
cfg  = core.default_cfg('field_obc');

res = struct('all_pass', false);

%% ---- M1: Exact Parity with Frozen P2 build_dsa_bent_v2 (Flat + inc_max=85) ----
nz = 90; nx = 110; npml = 15; dx = 20.0;
nzi = nz - 2*npml; nxi = nx - 2*npml;
P = struct('nz', nz, 'nx', nx, 'nzi', nzi, 'nxi', nxi, 'npml', npml, 'dx', dx);
P.x = ((1:nx) - npml - 1) * dx;
P.z = ((1:nz) - npml - 1) * dx;
P.in = {npml + (1:nzi), npml + (1:nxi)};
[Z, X] = ndgrid(P.z, P.x);
v_mig = 1800.0 + 1.5 * max(Z, 0.0) + 0.15 * X;
s_mig = 1.0 ./ v_mig;
Qm    = 100.0 * ones(nz, nx);
src_x = [300.0, 700.0, 1100.0];
src_ix = round((src_x - P.x(1)) / dx) + 1;
z_rec_0 = 100.0;
iz_rec = round((z_rec_0 - P.z(1)) / dx) + 1;
ns = numel(src_x);
F_T  = zeros(nz, nx, ns, 'single');
F_ts = zeros(nz, nx, ns, 'single');
for k = 1:ns
    F_T(:,:,k)  = single(core.eikonal_factored(s_mig, dx, iz_rec, src_ix(k), 4));
    F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Qm, dx, iz_rec, src_ix(k), 0.5, 4));
end
phi_map = deg2rad(8.0) * ones(nzi, nxi);
coh_map = 0.8 * ones(nzi, nxi);
xr_lo = zeros(1, ns); xr_hi = repmat(P.x(P.in{2}(end)), 1, ns);
z_surf_flat = repmat(z_rec_0, 1, nx);

[w_p2, ts_p2] = core.build_dsa_bent_v2(v_mig, P, z_rec_0, z_rec_0, src_x, xr_lo, xr_hi, phi_map, coh_map, F_T, F_ts, cfg);
opt_p2 = struct('inc_max_deg', 85.0, 'surf_max_deg', cfg.surf_max_deg, 'use_true_terrain', false, 'z_rec_flat_m', z_rec_0);
[w_ln, ts_ln] = build_dsa_bent_land(v_mig, P, z_rec_0, z_surf_flat, src_x, xr_lo, xr_hi, phi_map, coh_map, F_T, F_ts, cfg, opt_p2);

max_w_diff  = double(max(abs(w_p2(:) - w_ln(:))));
max_ts_diff = double(max(abs(ts_p2(:) - ts_ln(:))));
assert(max_w_diff <= 1e-6 && max_ts_diff <= 1e-6, 'M1 parity failed: w=%.3e ts=%.3e', max_w_diff, max_ts_diff);
res.M1_p2_parity = struct('status', 'PASS', 'max_w_diff', max_w_diff, 'max_ts_diff', max_ts_diff);
fprintf('[PASS] M1_p2_parity: max_w_diff=%.3e max_ts_diff=%.3e\n', max_w_diff, max_ts_diff);

%% ---- M2 & M3 & M4: Real Utah FORGE L302 258.4 m Steep Topography Stop Error & Steep Cap ----
bdir = 'D:\tmp_uqrtm_p4_land_20261209\utah_l302';
M = jsondecode(fileread(fullfile(bdir, 'meta.json')));
P2 = struct('dx', double(M.dx), 'npml', double(M.npml), 'nzi', double(M.nzi), 'nxi', double(M.nxi), 'nz', double(M.nz), 'nx', double(M.nx));
P2.x = double(M.xmin) + ((1:P2.nx) - P2.npml - 1) * P2.dx;
P2.z = ((1:P2.nz) - P2.npml - 1) * P2.dx;
P2.in = {P2.npml + (1:P2.nzi), P2.npml + (1:P2.nxi)};
fid = fopen(fullfile(bdir, 'z_surf_x.bin'), 'r'); z_surf_l302 = double(fread(fid, Inf, '*single')).'; fclose(fid);
fid = fopen(fullfile(bdir, 'vp.bin'), 'r'); vp_l302 = double(reshape(fread(fid, Inf, '*single'), P2.nx, P2.nz).'); fclose(fid);
fid = fopen(fullfile(bdir, 'src_ix.bin'), 'r'); src_ix2 = double(fread(fid, Inf, '*int32')); fclose(fid);
fid = fopen(fullfile(bdir, 'src_iz.bin'), 'r'); src_iz2 = double(fread(fid, Inf, '*int32')); fclose(fid);
ST = load(fullfile(bdir, 'F_T_factored.mat'), 'F_T', 'n_pad');
SQ = load(fullfile(bdir, 'F_ts_factored.mat'), 'F_ts');
SM = load(fullfile(bdir, 'mu_info.mat'), 'phi_soft_s', 'c_st_s');

% Test 4 representative shots spanning left mountain slope to right valley
npd = double(ST.n_pad);
sub_k = [1, 28, 56, 84];
F_T_sub  = ST.F_T(:, :, npd + sub_k);
F_ts_sub = SQ.F_ts(:, :, npd + sub_k);
src_x2   = P2.x(src_ix2(sub_k));
z_src2   = P2.z(src_iz2(sub_k));
xr_lo2   = repmat(P2.x(P2.in{2}(1)), 1, numel(sub_k));
xr_hi2   = repmat(P2.x(P2.in{2}(end)), 1, numel(sub_k));

opt_l50 = struct('inc_max_deg', 50.0, 'surf_max_deg', 32.0, 'use_true_terrain', true, 'snell_adapt', false);
[w50, ts50, d50] = build_dsa_bent_land(vp_l302, P2, z_src2, z_surf_l302, src_x2, xr_lo2, xr_hi2, ...
    deg2rad(double(SM.phi_soft_s)), double(SM.c_st_s), F_T_sub, F_ts_sub, cfg, opt_l50);

% M2: Exact 0 m terrain stop error (vs >100 m error on flat median stop!)
err_topo_m = double(d50.max_terrain_stop_err_m);
z_med_err_m = double(max(abs(z_surf_l302(P2.in{2}) - median(z_surf_l302(P2.in{2})))));
assert(err_topo_m <= 1e-9, 'M2 true terrain stop error %.3e m > 1e-9', err_topo_m);
res.M2_l302_true_terrain_stop = struct('status', 'PASS', 'max_terrain_stop_err_m', err_topo_m, ...
    'l302_flat_median_max_err_m', z_med_err_m, 'l302_relief_m', double(max(z_surf_l302(P2.in{2})) - min(z_surf_l302(P2.in{2}))));
fprintf('[PASS] M2_l302_true_terrain_stop: max_err=%.3e m (vs flat median err=%.1f m)\n', err_topo_m, z_med_err_m);

% M3: Zero excess weight above inc_max_deg = 50 deg
steep_m = d50.th_i_deg >= 50.0;
max_w_steep = double(max(w50(steep_m)));
assert(max_w_steep <= cfg.w_floor + 1e-7, 'M3 steep cap leaked weight: %.6f', max_w_steep);
res.M3_inc50_steep_cap = struct('status', 'PASS', 'n_steep_rays_tested', double(sum(steep_m(:))), ...
    'max_w_above_50deg', max_w_steep, 'w_floor', cfg.w_floor);
fprintf('[PASS] M3_inc50_steep_cap: max_w(|th|>=50)=%.6e (w_floor=%.6e)\n', max_w_steep, cfg.w_floor);

% M4: Zero NaN/Inf
n_bad = sum(~isfinite(w50(:))) + sum(~isfinite(ts50(:))) + sum(~isfinite(d50.xmir(:))) + sum(~isfinite(d50.z_stop(:)));
assert(n_bad == 0, 'M4 found %d NaN/Inf entries', n_bad);
res.M4_zero_nan_inf = struct('status', 'PASS', 'bad_entries', double(n_bad));
fprintf('[PASS] M4_zero_nan_inf: 0 bad entries\n');

res.all_pass = true;
out_j = fullfile(root, 'results', 'unit_tests_matlab.json');
fid = fopen(out_j, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('\nALL 4 MATLAB UNIT TESTS PASSED -> %s\n', out_j);
end
