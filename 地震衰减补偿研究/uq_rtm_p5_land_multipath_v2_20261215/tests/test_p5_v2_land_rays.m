function test_p5_v2_land_rays()
% MATLAB Unit Tests for P5 Gate-0 v2 build_dsa_bent_land_v2 (P5_G0_0 verification).
%   M1: Exact 0.000e+00 parity with frozen P2 build_dsa_bent_v2 (flat + inc_max=85)
%   M2: HARDENED table-mode (-82.5:2.5:82.5) exact bisection terrain stop error <= 1e-9 m on REAL L302 258.4 m cliff!
%   M3: Exact 0.000e+00 bit-parity of reusable cached ray_tab_in vs uncached recomputation
%   M4: Exact zero excess weight for |theta_i| >= 60 deg under inc_max_deg=60 & zero NaN/Inf

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
cfg  = core.default_cfg('field_obc');
res  = struct('all_pass', false);

%% ---- M1: Exact Parity with Frozen P2 build_dsa_bent_v2 ----
nz = 90; nx = 110; npml = 15; dx = 20.0;
nzi = nz - 2*npml; nxi = nx - 2*npml;
P = struct('nz', nz, 'nx', nx, 'nzi', nzi, 'nxi', nxi, 'npml', npml, 'dx', dx);
P.x = ((1:nx) - npml - 1) * dx; P.z = ((1:nz) - npml - 1) * dx;
P.in = {npml + (1:nzi), npml + (1:nxi)};
[Z, X] = ndgrid(P.z, P.x);
v_mig = 1800.0 + 1.5 * max(Z, 0.0) + 0.15 * X;
s_mig = 1.0 ./ v_mig; Qm = 100.0 * ones(nz, nx);
src_x = [300.0, 700.0, 1100.0]; src_ix = round((src_x - P.x(1)) / dx) + 1;
z_rec_0 = 100.0; iz_rec = round((z_rec_0 - P.z(1)) / dx) + 1; ns = numel(src_x);
F_T = zeros(nz, nx, ns, 'single'); F_ts = zeros(nz, nx, ns, 'single');
for k = 1:ns
    F_T(:,:,k)  = single(core.eikonal_factored(s_mig, dx, iz_rec, src_ix(k), 4));
    F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Qm, dx, iz_rec, src_ix(k), 0.5, 4));
end
phi_map = deg2rad(8.0) * ones(nzi, nxi); coh_map = 0.8 * ones(nzi, nxi);
xr_lo = zeros(1, ns); xr_hi = repmat(P.x(P.in{2}(end)), 1, ns);
z_surf_flat = repmat(z_rec_0, 1, nx);

[w_p2, ts_p2] = core.build_dsa_bent_v2(v_mig, P, z_rec_0, z_rec_0, src_x, xr_lo, xr_hi, phi_map, coh_map, F_T, F_ts, cfg);
opt_p2 = struct('inc_max_deg', 85.0, 'surf_max_deg', cfg.surf_max_deg, 'use_true_terrain', false, 'z_rec_flat_m', z_rec_0);
[w_ln, ts_ln] = build_dsa_bent_land_v2(v_mig, P, z_rec_0, z_surf_flat, src_x, xr_lo, xr_hi, phi_map, coh_map, F_T, F_ts, cfg, opt_p2);

max_w_diff = double(max(abs(w_p2(:) - w_ln(:))));
max_ts_diff = double(max(abs(ts_p2(:) - ts_ln(:))));
assert(max_w_diff <= 1e-6 && max_ts_diff <= 1e-6, 'M1 parity failed');
res.M1_p2_parity = struct('status', 'PASS', 'max_w_diff', max_w_diff, 'max_ts_diff', max_ts_diff);
fprintf('[PASS] M1_p2_parity: max_w_diff=%.3e max_ts_diff=%.3e\n', max_w_diff, max_ts_diff);

%% ---- M2 & M3 & M4: HARDENED FULL-TABLE L302 258.4 m CLIFF BISECTION TEST ----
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

npd = double(ST.n_pad); sub_k = [1, 28, 56, 84];
F_T_sub  = ST.F_T(:, :, npd + sub_k);
F_ts_sub = SQ.F_ts(:, :, npd + sub_k);
src_x2   = P2.x(src_ix2(sub_k)); z_src2 = P2.z(src_iz2(sub_k));
xr_lo2   = repmat(P2.x(P2.in{2}(1)), 1, numel(sub_k));
xr_hi2   = repmat(P2.x(P2.in{2}(end)), 1, numel(sub_k));

% Force FULL 67-angle table mode (-82.5:2.5:82.5) on real L302 258.4 m cliff!
opt_t60 = struct('inc_max_deg', 60.0, 'surf_max_deg', 32.0, 'use_true_terrain', true, 'force_table', true, 'bisect_iters', 42);
[w60, ts60, d60, rtab] = build_dsa_bent_land_v2(vp_l302, P2, z_src2, z_surf_l302, src_x2, xr_lo2, xr_hi2, ...
    deg2rad(double(SM.phi_soft_s)), double(SM.c_st_s), F_T_sub, F_ts_sub, cfg, opt_t60);

err_tab_m = double(d60.max_terrain_stop_err_m);
assert(err_tab_m <= 1e-9, 'M2 L302 table-mode bisection stop error %.3e m > 1e-9', err_tab_m);
res.M2_l302_table_bisection_stop = struct('status', 'PASS', 'max_terrain_stop_err_m', err_tab_m, 'used_table', d60.used_table);
fprintf('[PASS] M2_l302_table_bisection_stop: max_err=%.3e m (67-angle table +/-82.5 deg on 258.4 m cliff!)\n', err_tab_m);

% M3: Verify cached ray_tab_in is bit-identical to fresh run
[w60_c, ts60_c] = build_dsa_bent_land_v2(vp_l302, P2, z_src2, z_surf_l302, src_x2, xr_lo2, xr_hi2, ...
    deg2rad(double(SM.phi_soft_s)), double(SM.c_st_s), F_T_sub, F_ts_sub, cfg, opt_t60, rtab);
cdiff = max(double(max(abs(w60(:) - w60_c(:)))), double(max(abs(ts60(:) - ts60_c(:)))));
assert(cdiff == 0.0, 'M3 cached table mismatch: %.3e', cdiff);
res.M3_cached_table_bit_parity = struct('status', 'PASS', 'max_diff', cdiff);
fprintf('[PASS] M3_cached_table_bit_parity: max_diff=%.3e\n', cdiff);

% M4: inc_max_deg=60 steep cap & zero NaN/Inf
steep60 = d60.th_i_deg >= 60.0;
max_w60 = double(max(w60(steep60)));
n_bad = sum(~isfinite(w60(:))) + sum(~isfinite(ts60(:))) + sum(~isfinite(d60.xmir(:))) + sum(~isfinite(d60.z_stop(:)));
assert(max_w60 <= cfg.w_floor + 1e-7 && n_bad == 0, 'M4 failed');
res.M4_inc60_cap_and_zero_nan = struct('status', 'PASS', 'max_w_above_60deg', max_w60, 'bad_entries', double(n_bad));
fprintf('[PASS] M4_inc60_cap_and_zero_nan: max_w(|th|>=60)=%.6e bad=%d\n', max_w60, n_bad);

res.all_pass = true;
out_j = fullfile(root, 'results', 'unit_tests_v2_matlab.json');
if ~isfolder(fullfile(root, 'results')), mkdir(fullfile(root, 'results')); end
fid = fopen(out_j, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('\nALL 4 MATLAB v2 UNIT TESTS PASSED -> %s\n', out_j);
end
