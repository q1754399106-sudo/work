function prep_volve45_248_eikonal()
% Stage B Step 2: Compute full-grid Eikonal traveltime T_eik & attenuation F_eik
% for ALL 248 shots on Volve 4-45 Hz (6.25 m grid), plus 3 geometry sets saved
% in fast uncompressed -v6 files for <4.5 GB peak RAM during 165-freq Helmholtz solve:
%   1) geom_dsa.mat   (legacy straight-ray DSA, exact match to closure_20261125)
%   2) geom_sa.mat    (flat-layer SA control)
%   3) geom_sray.mat  (Improve-2 + Improve-4: Eikonal Snell-bent + Continuous Soft-DSA)

maxNumCompThreads(12);
t0 = tic;

here = fileparts(mfilename('fullpath'));
addpath('c:\Users\qq175\Downloads\研究'); % uqw1b_v2_core.m
addpath(here);                            % uqw1b_v3_core.m
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_closure_20261125\scripts');
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_20261117\scripts');

core = uq_rtm_unified_core();
v2   = uqw1b_v2_core();
v3   = uqw1b_v3_core();
cfg  = core.default_cfg('field_obc');

cache248  = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
fld45_ref = 'D:\ChatGPT\研究\.claude\worktrees\study-research-docs-plan-c4d4c6\地震衰减补偿研究\uq_rtm_20261117\cache\fld45';

P = load_fld_ro(cache248);
ns = P.nshot;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
vmig_in_2d = P.vmig(P.in{1}, P.in{2});
anc_mask = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
res_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));

% 1) Eikonal T_eik & F_eik for all 248 shots (resumable cache)
tf_file = fullfile(cache248, 'tfields_248.mat');
if ~isfile(tf_file)
    fprintf('=== Computing 248-shot Eikonal T & t* fields on 6.25 m grid (%dx%dx%d) ===\n', P.nz, P.nx, ns);
    s = 1.0 ./ P.vmig;
    Qm = 120.0 * ones(P.nz, P.nx); Qm(P.vp < 1500) = Inf;
    eps_q = 0.5;
    T_eik = zeros(P.nz, P.nx, ns, 'single');
    F_eik = zeros(P.nz, P.nx, ns, 'single');
    for k = 1:ns
        T_eik(:,:,k) = single(eikonal_fs(s, P.dx, P.src_iz(k), P.src_ix(k)));
        F_eik(:,:,k) = single((eikonal_fs(s.*(1 + eps_q./Qm), P.dx, P.src_iz(k), P.src_ix(k)) - ...
                               eikonal_fs(s.*(1 - eps_q./Qm), P.dx, P.src_iz(k), P.src_ix(k))) / (2*eps_q));
        if mod(k, 40) == 0 || k == ns
            fprintf('  Eikonal shot %3d/%d (%.1fs)\n', k, ns, toc(t0));
        end
    end
    save(tf_file, 'T_eik', 'F_eik', '-v7.3');
    fprintf('Saved %s (%.1fs)\n', tf_file, toc(t0));
else
    fprintf('Loading cached %s\n', tf_file);
    S = load(tf_file, 'T_eik', 'F_eik');
    T_eik = S.T_eik; F_eik = S.F_eik; clear S
end

% 2) Blind dip from Stage-4H R0 (identical grid, zero circularity)
S_im = load(fullfile(fld45_ref, 'images.mat'), 'R0');
R0_2d = core.prep_image(double(S_im.R0), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
clear S_im
[phi_eff, c_st, phi_raw] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
phi_soft = v3.soft_dip_shrinkage(phi_raw, c_st, 8.0);
fprintf('Volve 6.25m Dip (Reservoir): phi_eff med=%.2f/p90=%.2f deg | phi_soft med=%.2f/p90=%.2f deg\n', ...
    median(abs(rad2deg(phi_eff(res_mask)))), prctile(abs(rad2deg(phi_eff(res_mask))), 90), ...
    median(abs(rad2deg(phi_soft(res_mask)))), prctile(abs(rad2deg(phi_soft(res_mask))), 90));

rx = P.x(P.rec_ix);
xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);

% 3) Build & save 3 compact geometry files (-v6 for <0.3s read in Pass 1!)
% (a) Legacy straight-ray DSA (exact match to closure_20261125)
g_dsa = fullfile(cache248, 'geom_dsa.mat');
if ~isfile(g_dsa)
    fprintf('Building geom_dsa.mat...\n');
    [w_dsa, TS_dsa] = core.build_dsa_full(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, ...
        xr_lo, xr_hi, phi_eff(:), F_eik, Zi(:), Xi(:), P.nz, P.nx, cfg);
    tanc_dsa = median(double(TS_dsa(anc_mask(:), :)), 'all');
    TS_rel = max(TS_dsa - single(tanc_dsa), single(0));
    w = w_dsa; tanc = tanc_dsa;
    save(g_dsa, 'w', 'TS_rel', 'tanc', 'phi_eff', 'c_st', '-v6');
    clear w_dsa TS_dsa w TS_rel
end

% (b) Flat-layer SA control (phi = 0, exact taper)
g_sa = fullfile(cache248, 'geom_sa.mat');
if ~isfile(g_sa)
    fprintf('Building geom_sa.mat...\n');
    [w_sa, TS_sa] = core.build_dsa_full(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, ...
        xr_lo, xr_hi, zeros(nin,1), F_eik, Zi(:), Xi(:), P.nz, P.nx, cfg);
    tanc_sa = median(double(TS_sa(anc_mask(:), :)), 'all');
    TS_rel = max(TS_sa - single(tanc_sa), single(0));
    w = w_sa; tanc = tanc_sa;
    save(g_sa, 'w', 'TS_rel', 'tanc', '-v6');
    clear w_sa TS_sa w TS_rel
end

% (c) Improved Eikonal Snell-bent + Continuous Soft-DSA (Soft-DSA-Ray, exact taper th_cap=50, tap=10)
g_sray = fullfile(cache248, 'geom_sray.mat');
if ~isfile(g_sray)
    fprintf('Building geom_sray.mat (Eikonal Snell-bent + Soft-DSA)...\n');
    [ths, thr, tarr, TS_sray] = v3.precomp_dsa_ray_geom(Xin(:), Zin(:), z_in, x_in, vmig_in_2d, ...
        P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_soft(:), T_eik, F_eik, Zi(:), Xi(:), P.nz, P.nx, P.dx, cfg.arr_taper_m);
    w = v3.dsa_nyquist_weights_exact(ths, thr, tarr, 1e9*ones(nin,1,'single'), 1.0, 1.0, cfg.theta_max_deg, cfg.theta_tap_deg);
    tanc = median(double(TS_sray(anc_mask(:), :)), 'all');
    TS_rel = max(TS_sray - single(tanc), single(0));
    save(g_sray, 'w', 'TS_rel', 'tanc', 'phi_soft', '-v6');
    clear ths thr tarr TS_sray w TS_rel
end

% (d) Also Eikonal Snell-bent + legacy phi_eff (DSA-Ray pure ablation!)
g_dray = fullfile(cache248, 'geom_dray.mat');
if ~isfile(g_dray)
    fprintf('Building geom_dray.mat (Eikonal Snell-bent + phi_eff)...\n');
    [ths, thr, tarr, TS_dray] = v3.precomp_dsa_ray_geom(Xin(:), Zin(:), z_in, x_in, vmig_in_2d, ...
        P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_eff(:), T_eik, F_eik, Zi(:), Xi(:), P.nz, P.nx, P.dx, cfg.arr_taper_m);
    w = v3.dsa_nyquist_weights_exact(ths, thr, tarr, 1e9*ones(nin,1,'single'), 1.0, 1.0, cfg.theta_max_deg, cfg.theta_tap_deg);
    tanc = median(double(TS_dray(anc_mask(:), :)), 'all');
    TS_rel = max(TS_dray - single(tanc), single(0));
    save(g_dray, 'w', 'TS_rel', 'tanc', '-v6');
    clear ths thr tarr TS_dray w TS_rel
end

fprintf('All 248-shot geometries built & cached cleanly in %.1fs!\n', toc(t0));
end

function P = load_fld_ro(cdir)
M = jsondecode(fileread(fullfile(cdir, 'meta.json')));
P.dx = M.dx; P.npml = M.npml; P.nzi = M.nzi; P.nxi = M.nxi; P.nz = M.nz; P.nx = M.nx;
P.x = M.xmin + ((1:P.nx) - P.npml - 1) * P.dx;
P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
P.f = M.f(:)'; P.nshot = M.nshot; P.ntrace = M.ntrace;
P.shot_of = double(rdc_bin(cdir, 'shot_of.bin', 'int32'));
P.rec_ix  = double(rdc_bin(cdir, 'rec_ix.bin',  'int32'));
P.rec_iz  = double(rdc_bin(cdir, 'rec_iz.bin',  'int32'));
P.src_ix  = double(rdc_bin(cdir, 'src_ix.bin',  'int32'));
P.src_iz  = double(rdc_bin(cdir, 'src_iz.bin',  'int32'));
v = rdc_bin(cdir, 'vp.bin', 'single'); P.vp = double(reshape(v, P.nx, P.nz).');
s = 50 / P.dx; h = exp(-0.5*((-ceil(3*s):ceil(3*s))/s).^2); h = h/sum(h); m = (numel(h)-1)/2;
xp = [repmat(P.vp(1,:), m, 1); P.vp; repmat(P.vp(end,:), m, 1)];
xp = [repmat(xp(:,1), 1, m), xp, repmat(xp(:,end), 1, m)];
P.vmig = conv2(h, h, xp, 'valid');
P.vmig(P.vp < 1500) = P.vp(P.vp < 1500);
P.src_x = P.x(P.src_ix);
end

function v = rdc_bin(cdir, n, t)
fid = fopen(fullfile(cdir, n)); v = fread(fid, Inf, ['*' t]); fclose(fid);
end
