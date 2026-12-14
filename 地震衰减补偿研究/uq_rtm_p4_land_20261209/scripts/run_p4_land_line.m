function run_p4_land_line(line_tag, mode, nthreads)
% Unified Full-Depth 5-Geometry 3-Moment Onshore Land 2D Field-Data UQ-RTM Driver (P4)
% Dataset: US DOE Utah FORGE 2017 Onshore 2D Vibroseis Survey (CC BY 4.0)
%   - Raw correlated shot gathers: GDR 1015 (DOI: 10.15121/1452746)
%   - Independent LSNS (2019) PSDM interval velocity & UnEnh PSDM ref: GDR 1141 (DOI: 10.15121/1542059)
%
% Supports:
%   'utah_l301' : Line 301 (Milford Valley stratified basin fill, 80 shots, dx=7.0 m, 10-35 Hz, dZ=78.3 m)
%   'utah_l302' : Line 302 (Mineral Mountains crystalline flank, 84 shots, dx=8.0 m, 10-35 Hz, dZ=258.4 m)
%
% Key onshore physics adaptations vs marine P3 (while reusing FROZEN uq_rtm_p2_core.m READ-ONLY):
%   1. NO marine velocity-threshold lossless water mask (shallow dry desert alluvium has Vp < 1500 m/s
%      and IS strongly attenuating!). Lossless top buffer is set strictly ABOVE true topography:
%      Qm(Z < z_surf_x) = Inf; Qm(Z >= z_surf_x) = lcfg.q0 (100.0, matching LSNS C17 QCOMP 100).
%   2. Sources, receivers, and any receiver-extension eikonal columns sit directly on true topography z_surf(x).
%   3. Generous land blind Q_eff clamp q_bounds = [15.0, 600.0] and dynamic 3201-node xg table (zero clipping).
%   4. Batched single-load Pass 2 disk I/O (mathematically identical to P3 reference loops; verified in T5 <1e-12).
%   5. Both independent-half (indep) and shared-prior (share) split-half coherence at BOTH Q_nom=100 and Q_eff_ols.
%   6. Secondary non-ground-truth kinematic/structural cross-correlation (waveform + Hilbert envelope, L0 & +-40/80 m
%      bounded wrap-free depth shifts) against independent LSNS (2019) Kirchhoff PSDM UnEnh section.
%
% FROZEN BEFORE EXECUTION (see PRE_RUN_HASHES.txt).

if nargin < 1 || isempty(line_tag), error('Specify line_tag: utah_l301 | utah_l302'); end
if nargin < 2 || isempty(mode),     mode = 'all'; end
if nargin < 3 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);

fprintf('STARTED run_p4_land_line(%s, %s, threads=%d) at %s\n', line_tag, mode, nthreads, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
drawnow;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

p2_scripts = 'c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts';
addpath(p2_scripts);
core = uq_rtm_p2_core();
[cfg, lcfg] = get_land_config(line_tag, core);

base_dir = fullfile('D:\tmp_uqrtm_p4_land_20261209', line_tag);
wf_dir   = fullfile(base_dir, 'wf_tmp');
p1_dir   = fullfile(base_dir, 'p1_moments');
pr_dir   = fullfile(base_dir, 'priors');
for dd = {wf_dir, p1_dir, pr_dir}
    if ~isfolder(dd{1}), mkdir(dd{1}); end
end

fprintf('=================================================================\n');
fprintf('P4 ONSHORE LAND LINE [%s] mode=%s threads=%d\n', line_tag, mode, nthreads);
fprintf('=================================================================\n');
drawnow;

if strcmp(mode, 'pass1a') || strcmp(mode, 'all')
    do_pass1a(base_dir, wf_dir, p1_dir, core, cfg, lcfg);
end
if strcmp(mode, 'geom') || strcmp(mode, 'all')
    do_prep_geom(base_dir, core, cfg, lcfg);
end
if strcmp(mode, 'pass1b') || strcmp(mode, 'all')
    do_pass1b(base_dir, wf_dir, p1_dir, core, cfg, lcfg);
end
if strcmp(mode, 'pass2') || strcmp(mode, 'all')
    do_pass2(line_tag, base_dir, p1_dir, pr_dir, res_dir, core, cfg, lcfg);
end
fprintf('FINISHED run_p4_land_line(%s, %s) at %s\n', line_tag, mode, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
drawnow;
end

%% ========================================================================
%  Pre-Registered Onshore Line Physical Configuration
%  ========================================================================
function [cfg, lcfg] = get_land_config(line_tag, core)
cfg = core.default_cfg('field_obc'); % same acoustic/Bayesian hyperparameters (sig=0.447, dip_cap=35, cone=18, phi0=8)
lcfg = struct( ...
    'tag', line_tag, 'fref', 25.0, 'q0', 100.0, 'q_bounds', [15.0, 600.0], ...
    'smooth_m', 40.0, 'pad_step_m', 100.0, 'n_blk', 8, ...
    'taper_lo', [10.0, 12.0], 'taper_hi', [33.0, 35.0], ...
    'psae_fit', [12.0, 32.0], 'q_fit', [12.0, 33.5], 'f_mid', 22.0, ...
    'band_mid', [14.0, 23.0], 'band_hf', [23.0, 33.5], ...
    'ms_base', [0.6, 0.85, 1.0, 1.2, 1.4], ...
    'blue_betas', [0.0, 0.15, 0.28, 0.45, 0.60], ...
    'q_sweep_base', [30, 45, 60, 80, 100, 130, 170, 230, 320]);
switch line_tag
    case 'utah_l301'
        cfg.z_mute_m = 450.0; % ~163-241 m below ground surface z_surf = 209-287 m
        cfg.anc_x_m  = [700.0, 3250.0];
        cfg.res_x_m  = [700.0, 3250.0];
        cfg.anc_z_m  = [650.0, 1250.0];  % upper stratified Milford Valley basin fill
        cfg.ovb_z_m  = [1250.0, 1950.0]; % lower basin-fill overburden
        cfg.res_z_m  = [1950.0, 2950.0]; % dipping basin-to-granitoid basement transition & upper basement
        lcfg.chk = 20; % 4 * 20 = 80 exact
    case 'utah_l302'
        cfg.z_mute_m = 460.0; % ~147-405 m below ground surface z_surf = 55-313 m
        cfg.anc_x_m  = [700.0, 3150.0];
        cfg.res_x_m  = [700.0, 3150.0];
        cfg.anc_z_m  = [550.0, 1150.0];  % shallow alluvial fan / upper basement reflection zone
        cfg.ovb_z_m  = [1150.0, 1850.0]; % overburden
        cfg.res_z_m  = [1850.0, 2950.0]; % deep Mineral Mountains flank basement reflection zone
        lcfg.chk = 21; % 4 * 21 = 84 exact
    otherwise
        error('Unknown line_tag: %s', line_tag);
end
end

function P = load_line_data(base_dir, lcfg, load_D)
M = jsondecode(fileread(fullfile(base_dir, 'meta.json')));
P.meta = M;
P.dx = double(M.dx); P.npml = double(M.npml);
P.nzi = double(M.nzi); P.nxi = double(M.nxi);
P.nz = double(M.nz); P.nx = double(M.nx);
P.x = double(M.xmin) + ((1:P.nx) - P.npml - 1) * P.dx;
P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
P.f = double(M.f(:)'); P.nshot = double(M.nshot); P.ntrace = double(M.ntrace);
P.shot_of  = double(rdb(base_dir, 'shot_of.bin',  'int32'));
P.rec_ix   = double(rdb(base_dir, 'rec_ix.bin',   'int32'));
P.rec_iz   = double(rdb(base_dir, 'rec_iz.bin',   'int32'));
P.src_ix   = double(rdb(base_dir, 'src_ix.bin',   'int32'));
P.src_iz   = double(rdb(base_dir, 'src_iz.bin',   'int32'));
P.z_surf_x = double(rdb(base_dir, 'z_surf_x.bin', 'single')).'; % 1 x nx
P.src_x    = P.x(P.src_ix);
v = rdb(base_dir, 'vp.bin', 'single');
P.vp = double(reshape(v, P.nx, P.nz).');
% Uniform land smoothing (NO marine seawater replacement override!)
P.vmig = gsm_local(P.vp, lcfg.smooth_m / P.dx);
ps = rdb(base_dir, 'psdm_ref.bin', 'single');
P.psdm_ref = double(reshape(ps, P.nxi, P.nzi).');
f = P.f; w = ones(size(f));
al = f < lcfg.taper_lo(2);
if any(al)
    w(al) = 0.5 * (1.0 - cos(pi * max(f(al) - lcfg.taper_lo(1), 0.0) / max(lcfg.taper_lo(2) - lcfg.taper_lo(1), 1e-9)));
end
ah = f > lcfg.taper_hi(1);
if any(ah)
    w(ah) = 0.5 * (1.0 + cos(pi * min(f(ah) - lcfg.taper_hi(1), lcfg.taper_hi(2) - lcfg.taper_hi(1)) / max(lcfg.taper_hi(2) - lcfg.taper_hi(1), 1e-9)));
end
P.W = w;
if load_D
    d = rdb(base_dir, 'D.bin', 'single');
    d = reshape(d, 2, numel(P.f), P.ntrace);
    P.D = single(squeeze(complex(d(1,:,:), d(2,:,:))).'); % ntrace x nf
end
end

function v = rdb(dirp, fn, tp)
fid = fopen(fullfile(dirp, fn), 'r');
if fid < 0, error('Cannot open %s', fullfile(dirp, fn)); end
v = fread(fid, Inf, ['*' tp]);
fclose(fid);
end

function y = gsm_local(x, s)
r = max(1, ceil(3 * s));
h = exp(-0.5 * ((-r:r) / s).^2); h = h / sum(h);
xp = [repmat(x(1,:), r, 1); x; repmat(x(end,:), r, 1)];
xp = [repmat(xp(:,1), 1, r), xp, repmat(xp(:,end), 1, r)];
y = conv2(h, h, xp, 'valid');
end

%% ========================================================================
%  STAGE 1A: Single-Pass Helmholtz LU + 3 Backsolves -> I_raw_f & temp wf/
%  ========================================================================
function do_pass1a(base_dir, wf_dir, p1_dir, core, cfg, lcfg)
P = load_line_data(base_dir, lcfg, false);
nf = numel(P.f);
n_p1 = sum(arrayfun(@(j) isfile(fullfile(p1_dir, sprintf('f_%03d.mat', j))), 1:nf));
if n_p1 == nf && isfile(fullfile(base_dir, 'I_raw_all.mat'))
    fprintf('[%s pass1a] All %d p1 moment files already complete; skipping.\n', lcfg.tag, nf);
    return;
end
P = load_line_data(base_dir, lcfg, true);
ns = P.nshot; N = P.nz * P.nx; chk = lcfg.chk;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin  = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
irec = sub2ind([P.nz P.nx], P.rec_iz, P.rec_ix);
isrc = sub2ind([P.nz P.nx], P.src_iz, P.src_ix);

[sgn_b1, ~] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 1, cfg.flip_seed);
sgn_b1 = single(sgn_b1(:));

iraw_dir = fullfile(base_dir, 'iraw_f');
if ~isfolder(iraw_dir), mkdir(iraw_dir); end

n_done = sum(arrayfun(@(j) (isfile(fullfile(wf_dir, sprintf('wf_%03d.bin', j))) || isfile(fullfile(p1_dir, sprintf('f_%03d.mat', j)))) && isfile(fullfile(iraw_dir, sprintf('ir_%03d.mat', j))), 1:nf));
ppw_vmig = min(P.vmig(:)) / (max(P.f) * P.dx);
fprintf('[%s pass1a] %d/%d freqs cached | grid=%dx%d (N=%d, dx=%.1fm, PPW_vmig=%.3f) | ns=%d | ntr=%d | chk=%d\n', ...
    lcfg.tag, n_done, nf, P.nz, P.nx, N, P.dx, ppw_vmig, ns, P.ntrace, chk);
drawnow;
t_all = tic;
n_ran = 0;

for jf = 1:nf
    wff = fullfile(wf_dir, sprintf('wf_%03d.bin', jf));
    irf = fullfile(iraw_dir, sprintf('ir_%03d.mat', jf));
    p1f = fullfile(p1_dir, sprintf('f_%03d.mat', jf));
    if (isfile(wff) && isfile(irf)) || (isfile(p1f) && isfile(irf))
        continue;
    end
    f = P.f(jf);
    t0 = tic;
    [L, U, Pp, Qq, R] = lu(core.helm_op_visco(P.vmig, P.vmig, f, P));
    t_lu = toc(t0);

    w_src_fac = -P.W(jf) / P.dx^2;
    w2_fac    = single((2 * pi * f)^2);
    inv_dx2   = 1.0 / P.dx^2;
    D_jf      = P.D(:, jf);
    D_jf_b1   = D_jf .* sgn_b1;

    I_raw_f = zeros(nin, 1, 'single');
    tmp_wf = [wff '.tmp'];
    fwf = fopen(tmp_wf, 'w');
    if fwf < 0, error('Cannot open %s for writing', tmp_wf); end

    tb0 = tic;
    for c0 = 1:chk:ns
        sh = c0:min(c0 + chk - 1, ns); nc_s = numel(sh);
        bs = zeros(N, nc_s);
        bs(sub2ind([N nc_s], isrc(sh), (1:nc_s)')) = w_src_fac;
        u_c = Qq * (U \ (L \ (Pp * (R \ bs))));
        Us_c = conj(single(u_c(lin, :))) * w2_fac;
        clear bs u_c

        tr_m = (P.shot_of >= sh(1)) & (P.shot_of <= sh(end));
        loc_col = sub2ind([N nc_s], irec(tr_m), P.shot_of(tr_m) - sh(1) + 1);
        br = zeros(N, nc_s); br(loc_col) = double(D_jf(tr_m));
        v_c = -(R \ (Pp' * (L' \ (U' \ (Qq' * br))))) * inv_dx2;
        V_c = single(v_c(lin, :));
        clear br v_c

        bf = zeros(N, nc_s); bf(loc_col) = double(D_jf_b1(tr_m));
        vf_c = -(R \ (Pp' * (L' \ (U' \ (Qq' * bf))))) * inv_dx2;
        Vf1_c = single(vf_c(lin, :));
        clear bf vf_c

        Cs_c  = Us_c .* V_c;
        Cf1_c = real(Us_c .* Vf1_c);
        clear Us_c V_c Vf1_c

        I_raw_f = I_raw_f + real(sum(Cs_c, 2));
        fwrite(fwf, real(Cs_c), 'single');
        fwrite(fwf, imag(Cs_c), 'single');
        fwrite(fwf, Cf1_c,      'single');
        clear Cs_c Cf1_c
    end
    fclose(fwf);
    clear L U Pp Qq R
    t_bk = toc(tb0);
    movefile(tmp_wf, wff, 'f');
    tmp_ir = [irf '.tmp'];
    save(tmp_ir, 'I_raw_f', 'f', 't_lu', 't_bk', '-v6', '-mat');
    movefile(tmp_ir, irf, 'f');

    n_ran = n_ran + 1;
    if jf == 1 || mod(jf, 5) == 0 || jf == nf
        rem_f = nf - jf;
        rate = toc(t_all) / max(n_ran, 1);
        fprintf('  [%s pass1a] f_%03d/%03d (%.2f Hz) lu=%.1fs bk+io=%.1fs | avg=%.1fs/f | ETA=%.1f min\n', ...
            lcfg.tag, jf, nf, f, t_lu, t_bk, rate, rem_f * rate / 60.0);
        drawnow;
    end
end

ir_all_fn = fullfile(base_dir, 'I_raw_all.mat');
I_raw_sum = zeros(nin, 1, 'double');
t_lu_vec = zeros(1, nf); t_bk_vec = zeros(1, nf);
for jf = 1:nf
    S = load(fullfile(iraw_dir, sprintf('ir_%03d.mat', jf)), 'I_raw_f', 't_lu', 't_bk');
    I_raw_sum = I_raw_sum + double(S.I_raw_f);
    t_lu_vec(jf) = S.t_lu; t_bk_vec(jf) = S.t_bk;
end
tmpa = [ir_all_fn '.tmp'];
save(tmpa, 'I_raw_sum', 't_lu_vec', 't_bk_vec', 'chk', '-v6', '-mat');
movefile(tmpa, ir_all_fn, 'f');
fprintf('[%s pass1a] DONE in %.1f min (sum lu=%.1f min, bk+io=%.1f min).\n', ...
    lcfg.tag, toc(t_all)/60, sum(t_lu_vec)/60, sum(t_bk_vec)/60);
drawnow;
end

%% ========================================================================
%  STAGE 1B: Topographic Additive-Factored Eikonal + 5 Geometries
%  ========================================================================
function do_prep_geom(base_dir, core, cfg, lcfg)
gnames = {'str', 'sstr', 'sc18', 'b2', 'sb2'};
mu_file = fullfile(base_dir, 'mu_info.mat');
all_ok = isfile(mu_file) && all(cellfun(@(g) isfile(fullfile(base_dir, ['w_' g '.bin'])) && isfile(fullfile(base_dir, ['ts_' g '.bin'])), gnames));
if all_ok
    fprintf('[%s geom] All 5 geometry binaries & mu_info already exist.\n', lcfg.tag);
    return;
end
t0 = tic;
P = load_line_data(base_dir, lcfg, false);
ns = P.nshot;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);

anc_mask = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
res_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
ovb_mask = (Zin >= cfg.ovb_z_m(1) & Zin <= cfg.ovb_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
am = anc_mask(:); rm = res_mask(:); om_z = ovb_mask(:);

% Receiver-extension dummy eikonal columns placed strictly ON true topography z_surf(x)
rx = P.x(P.rec_ix);
r_min = min(rx); r_max = max(rx);
s_min = min(P.src_x); s_max = max(P.src_x);
pad_x_lo = []; pad_x_hi = [];
if r_min < s_min - 1.5 * P.dx
    pad_x_lo = r_min : lcfg.pad_step_m : (s_min - 0.5 * lcfg.pad_step_m);
    if isempty(pad_x_lo) || pad_x_lo(1) > r_min, pad_x_lo = [r_min, pad_x_lo]; end
end
if r_max > s_max + 1.5 * P.dx
    pad_x_hi = (s_max + 0.5 * lcfg.pad_step_m) : lcfg.pad_step_m : r_max;
    if isempty(pad_x_hi) || pad_x_hi(end) < r_max, pad_x_hi = [pad_x_hi, r_max]; end
end
pad_x = [pad_x_lo, pad_x_hi];
n_pad = numel(pad_x);
all_x  = [pad_x(:)', P.src_x(:)'];
all_ix = min(max(round((all_x - P.x(1)) / P.dx) + 1, P.npml + 1), P.nx - P.npml);
if n_pad > 0
    pad_z  = interp1(P.x, P.z_surf_x, pad_x, 'linear', 'extrap');
    pad_iz = min(max(round((pad_z - P.z(1)) / P.dx) + 1, P.npml + 1), P.nz - P.npml);
else
    pad_iz = [];
end
all_iz = [pad_iz(:)', P.src_iz(:)'];
ns_tot = ns + n_pad;

% Topographic land Q mask: lossless strictly ABOVE ground surface z_surf_x; finite q0 everywhere BELOW!
s_mig = 1.0 ./ P.vmig;
Z_full = repmat(P.z(:), 1, P.nx);
Z_surf_grid = repmat(P.z_surf_x(:)', P.nz, 1);
subsurf_mask = (Z_full >= Z_surf_grid - P.dx); % ensures rounded topographic src/rec row is strictly inside finite-Q rock
Qm = lcfg.q0 * ones(P.nz, P.nx);
Qm(~subsurf_mask) = Inf;
n_lowv_att = sum(subsurf_mask(:) & (P.vp(:) < 1500.0));
fprintf('[%s geom] Topographic Qm (q0=%.0f): n_pad=%d (ns_tot=%d) | subsurf low-Vp (<1500m/s) pixels WITH finite Q = %d\n', ...
    lcfg.tag, lcfg.q0, n_pad, ns_tot, n_lowv_att);
drawnow;

ft_file = fullfile(base_dir, 'F_T_factored.mat');
fq_file = fullfile(base_dir, 'F_ts_factored.mat');
if isfile(ft_file)
    ST = load(ft_file, 'F_T'); F_T = ST.F_T; clear ST
else
    te = tic;
    fprintf('[%s geom] Computing %d additive-factored eikonal F_T (%dx%d)...\n', lcfg.tag, ns_tot, P.nz, P.nx);
    F_T = zeros(P.nz, P.nx, ns_tot, 'single');
    for k = 1:ns_tot
        F_T(:,:,k) = single(core.eikonal_factored(s_mig, P.dx, all_iz(k), all_ix(k), 6));
        if mod(k, 30) == 0 || k == ns_tot
            fprintf('  F_T %d/%d (%.1fs)\n', k, ns_tot, toc(te)); drawnow;
        end
    end
    tmpf = [ft_file '.tmp']; save(tmpf, 'F_T', 'n_pad', 'pad_x', '-v7.3', '-mat'); movefile(tmpf, ft_file, 'f');
end
if isfile(fq_file)
    SQ = load(fq_file, 'F_ts'); F_ts = SQ.F_ts; clear SQ
else
    te = tic;
    fprintf('[%s geom] Computing %d additive-factored eikonal F_ts (Q0=%.0f, air_pad=Inf)...\n', lcfg.tag, ns_tot, lcfg.q0);
    F_ts = zeros(P.nz, P.nx, ns_tot, 'single');
    for k = 1:ns_tot
        F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Qm, P.dx, all_iz(k), all_ix(k), 0.5, 6));
        if mod(k, 30) == 0 || k == ns_tot
            fprintf('  F_ts %d/%d (%.1fs)\n', k, ns_tot, toc(te)); drawnow;
        end
    end
    tmpf = [fq_file '.tmp']; save(tmpf, 'F_ts', 'n_pad', 'pad_x', '-v7.3', '-mat'); movefile(tmpf, fq_file, 'f');
end

% Blind dip strictly from full-band acoustic R0 (ZERO Q/reference circularity!)
SR = load(fullfile(base_dir, 'I_raw_all.mat'), 'I_raw_sum');
R0_2d = core.prep_image(SR.I_raw_sum, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
clear SR
[phi_eff, c_st, phi_raw] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
phi_soft = core.soft_dip_shrinkage(phi_raw, c_st, cfg.soft_phi0_deg);
if isempty(pad_x), pad_rng = [NaN, NaN]; else, pad_rng = [double(min(pad_x)), double(max(pad_x))]; end
z_rec_0 = double(median(P.z_surf_x(P.in{2})));
dip_meta = struct( ...
    'res_med_abs_phi_eff_deg',  double(median(abs(rad2deg(phi_eff(res_mask))))), ...
    'res_p90_abs_phi_eff_deg',  double(prctile(abs(rad2deg(phi_eff(res_mask))), 90)), ...
    'res_med_abs_phi_soft_deg', double(median(abs(rad2deg(phi_soft(res_mask))))), ...
    'res_p90_abs_phi_soft_deg', double(prctile(abs(rad2deg(phi_soft(res_mask))), 90)), ...
    'res_med_coh',              double(median(c_st(res_mask))), ...
    'n_pad_rec_ext',            n_pad, ...
    'pad_x_range_m',            pad_rng, ...
    'z_rec_stop_plane_med_m',   z_rec_0, ...
    'subsurf_lowvp_att_pixels', double(n_lowv_att));
fprintf('  Dip (Target): phi_eff med=%.2f/p90=%.2f | phi_soft med=%.2f/p90=%.2f | coh=%.3f | z_rec_med=%.1fm\n', ...
    dip_meta.res_med_abs_phi_eff_deg, dip_meta.res_p90_abs_phi_eff_deg, ...
    dip_meta.res_med_abs_phi_soft_deg, dip_meta.res_p90_abs_phi_soft_deg, dip_meta.res_med_coh, z_rec_0);

% Balanced split-half masks sorted by along-line src_x
[~, shot_ord] = sort(P.src_x(:)');
shot_ord = shot_ord(:)';
odd_mask   = false(1, ns); odd_mask(shot_ord(1:2:ns))  = true;
even_mask  = false(1, ns); even_mask(shot_ord(2:2:ns)) = true;
pair1_mask = false(1, ns); pair1_mask([shot_ord(1:4:ns), shot_ord(2:4:ns)]) = true;
pair2_mask = false(1, ns); pair2_mask([shot_ord(3:4:ns), shot_ord(4:4:ns)]) = true;

xr_lo_real = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
xr_hi_real = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
xr_lo_ext  = [repmat(r_min, 1, n_pad), xr_lo_real(:)'];
xr_hi_ext  = [repmat(r_max, 1, n_pad), xr_hi_real(:)'];
z_src_ext  = P.z(all_iz);

mu_info = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig}; tg = tic;
    switch gn
        case 'str'
            [w_ext, TS_ext] = core.build_dsa_str(Xin(:), Zin(:), z_src_ext, z_rec_0, all_x, xr_lo_ext, xr_hi_ext, phi_eff(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
        case 'sstr'
            [w_ext, TS_ext] = core.build_dsa_str(Xin(:), Zin(:), z_src_ext, z_rec_0, all_x, xr_lo_ext, xr_hi_ext, phi_soft(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
        case 'sc18'
            [w_ext, TS_ext] = core.build_dsa_str_ex(Xin(:), Zin(:), z_src_ext, z_rec_0, all_x, xr_lo_ext, xr_hi_ext, phi_soft(:), c_st(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
        case 'b2'
            [w_ext, TS_ext] = core.build_dsa_bent_v2(P.vmig, P, z_src_ext, z_rec_0, all_x, xr_lo_ext, xr_hi_ext, phi_eff, c_st, F_T, F_ts, cfg);
        case 'sb2'
            [w_ext, TS_ext, d_sb2] = core.build_dsa_bent_v2(P.vmig, P, z_src_ext, z_rec_0, all_x, xr_lo_ext, xr_hi_ext, phi_soft, c_st, F_T, F_ts, cfg);
    end
    w  = w_ext(:,  (n_pad+1):end);
    TS = TS_ext(:, (n_pad+1):end);
    clear w_ext TS_ext

    tanc_old = median(double(TS(am, :)), 'all');
    tanc_new = core.weighted_median(TS(am, :), w(am, :), cfg.w_floor);
    tres_wm  = core.weighted_median(TS(rm, :), w(rm, :), cfg.w_floor);
    TS_rel   = max(TS - single(tanc_new), single(0.0));
    clear TS

    ovb_clip = mean(TS_rel(om_z, :) <= 0.0, 'all');
    res_clip = mean(TS_rel(rm, :)   <= 0.0, 'all');
    ne_fn = @(W) double(median(sum(double(W(rm,:)), 2).^2 ./ max(sum(double(W(rm,:)).^2, 2), 1e-12)));
    ws_full = max(sum(w, 2), single(1e-12));
    ws_p1   = max(sum(w(:, pair1_mask), 2), single(1e-12));
    ws_p2   = max(sum(w(:, pair2_mask), 2), single(1e-12));
    ws_o    = max(sum(w(:, odd_mask),   2), single(1e-12));
    ws_e    = max(sum(w(:, even_mask),  2), single(1e-12));

    st_g = struct( ...
        'mu',         sum(w .* TS_rel, 2) ./ ws_full, ...
        'mu_p1',      sum(w(:, pair1_mask) .* TS_rel(:, pair1_mask), 2) ./ ws_p1, ...
        'mu_p2',      sum(w(:, pair2_mask) .* TS_rel(:, pair2_mask), 2) ./ ws_p2, ...
        'mu_odd',     sum(w(:, odd_mask)   .* TS_rel(:, odd_mask),   2) ./ ws_o, ...
        'mu_even',    sum(w(:, even_mask)  .* TS_rel(:, even_mask),  2) ./ ws_e, ...
        'n_eff',      ne_fn(w), ...
        'n_eff_p1',   ne_fn(w(:, pair1_mask)), ...
        'n_eff_p2',   ne_fn(w(:, pair2_mask)), ...
        'n_eff_odd',  ne_fn(w(:, odd_mask)), ...
        'n_eff_even', ne_fn(w(:, even_mask)), ...
        'tanc_old_unw_ms',  double(tanc_old * 1e3), ...
        'tanc_new_wmed_ms', double(tanc_new * 1e3), ...
        'tres_wmed_ms',     double(tres_wm  * 1e3), ...
        'dt_res_new_ms',    double((tres_wm - tanc_new) * 1e3), ...
        'ovb_clip_frac',    double(ovb_clip), ...
        'res_clip_frac',    double(res_clip), ...
        'max_ts',           double(max(TS_rel(:))));
    if strcmp(gn, 'sb2')
        tr_sub = d_sb2.turned(rm, (n_pad+1):end);
        st_g.turned_ray_res_frac = double(mean(tr_sub(:)));
        clear d_sb2 tr_sub
    end
    mu_info.(gn) = st_g;

    wb = fullfile(base_dir, ['w_'  gn '.bin']); tb = fullfile(base_dir, ['ts_' gn '.bin']);
    fid = fopen([wb '.tmp'], 'w'); fwrite(fid, w, 'single'); fclose(fid); movefile([wb '.tmp'], wb, 'f');
    fid = fopen([tb '.tmp'], 'w'); fwrite(fid, TS_rel, 'single'); fclose(fid); movefile([tb '.tmp'], tb, 'f');
    clear w TS_rel
    fprintf('  [%4s] %.1fs | n_eff=%.1f (p1=%.1f p2=%.1f) | tanc:%.3f->%.3f ms | dt_res=%.3f ms | ovb_clip=%.6f\n', ...
        gn, toc(tg), st_g.n_eff, st_g.n_eff_p1, st_g.n_eff_p2, st_g.tanc_old_unw_ms, st_g.tanc_new_wmed_ms, st_g.dt_res_new_ms, st_g.ovb_clip_frac);
    drawnow;
end
clear F_T F_ts
phi_soft_s = single(rad2deg(phi_soft)); c_st_s = single(c_st);
tmpf = [mu_file '.tmp'];
save(tmpf, 'mu_info', 'dip_meta', 'odd_mask', 'even_mask', 'pair1_mask', 'pair2_mask', 'phi_soft_s', 'c_st_s', '-v7.3', '-mat');
movefile(tmpf, mu_file, 'f');
fprintf('[%s geom] DONE in %.1f min.\n', lcfg.tag, toc(t0)/60);
drawnow;
end

%% ========================================================================
%  STAGE 1C: Stream wf/f_XXX.bin -> Atomic p1/f_XXX.mat (3-mom full + 2-mom SH)
%  ========================================================================
function do_pass1b(base_dir, wf_dir, p1_dir, core, cfg, lcfg)
P = load_line_data(base_dir, lcfg, false);
nf = numel(P.f); ns = P.nshot; nin = P.nzi * P.nxi; chk = lcfg.chk;
n_done = sum(arrayfun(@(j) isfile(fullfile(p1_dir, sprintf('f_%03d.mat', j))), 1:nf));
if n_done == nf
    fprintf('[%s pass1b] All %d p1 moment files already exist.\n', lcfg.tag, nf);
    cleanup_wf_if_complete(wf_dir, p1_dir, nf, lcfg.tag);
    return;
end
SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info', 'odd_mask', 'even_mask', 'pair1_mask', 'pair2_mask');
mu_info = SM.mu_info; odd_mask = SM.odd_mask; even_mask = SM.even_mask;
pair1_mask = SM.pair1_mask; pair2_mask = SM.pair2_mask; clear SM

[~, sgn_b300] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b300 = single(sgn_b300(:).');

gnames  = {'str', 'sstr', 'sc18', 'b2', 'sb2'};
sh_gset = {'str', 'sstr', 'sc18', 'sb2'};
iraw_dir = fullfile(base_dir, 'iraw_f');
t0 = tic;
fprintf('[%s pass1b] Streaming %d/%d pending freqs into 5-geom 3-moment + 4-geom split-half caches...\n', lcfg.tag, nf - n_done, nf);
drawnow;

for jf = 1:nf
    p1f = fullfile(p1_dir, sprintf('f_%03d.mat', jf));
    if isfile(p1f), continue; end
    wff = fullfile(wf_dir, sprintf('wf_%03d.bin', jf));
    if ~isfile(wff), error('Missing %s; re-run pass1a.', wff); end
    SR = load(fullfile(iraw_dir, sprintf('ir_%03d.mat', jf)), 'I_raw_f');
    S_out = struct('f', P.f(jf), 'I_raw_f', SR.I_raw_f); clear SR

    fids_w = zeros(1, numel(gnames)); fids_t = zeros(1, numel(gnames));
    for ig = 1:numel(gnames)
        gn = gnames{ig};
        S_out.(['J0_'  gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J1_'  gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J2_'  gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['If1_' gn]) = zeros(nin, 1, 'single');
        S_out.(['If3_' gn]) = zeros(nin, 1, 'single');
        if ismember(gn, sh_gset)
            for suf = {'p1','p2','o','e'}
                sf = suf{1};
                S_out.(['J0'  sf '_' gn]) = complex(zeros(nin, 1, 'single'));
                S_out.(['J1'  sf '_' gn]) = complex(zeros(nin, 1, 'single'));
                S_out.(['If1' sf '_' gn]) = zeros(nin, 1, 'single');
                S_out.(['If3' sf '_' gn]) = zeros(nin, 1, 'single');
            end
        end
        fids_w(ig) = fopen(fullfile(base_dir, ['w_'  gn '.bin']), 'r');
        fids_t(ig) = fopen(fullfile(base_dir, ['ts_' gn '.bin']), 'r');
    end

    fwf = fopen(wff, 'r');
    for c0 = 1:chk:ns
        sh = c0:min(c0 + chk - 1, ns); nc_s = numel(sh);
        cr  = fread(fwf, [nin, nc_s], '*single');
        ci  = fread(fwf, [nin, nc_s], '*single');
        cf1 = fread(fwf, [nin, nc_s], '*single');
        Cs_c = complex(cr, ci); clear cr ci
        om = odd_mask(sh); em = even_mask(sh); p1m = pair1_mask(sh); p2m = pair2_mask(sh);
        s3_c = sgn_b300(sh);

        for ig = 1:numel(gnames)
            gn = gnames{ig};
            w_c  = fread(fids_w(ig), [nin, nc_s], '*single');
            ts_c = fread(fids_t(ig), [nin, nc_s], '*single');
            wc   = w_c .* Cs_c;
            dt_f = ts_c - mu_info.(gn).mu;
            S_out.(['J0_'  gn]) = S_out.(['J0_'  gn]) + sum(wc, 2);
            S_out.(['J1_'  gn]) = S_out.(['J1_'  gn]) + sum(dt_f .* wc, 2);
            S_out.(['J2_'  gn]) = S_out.(['J2_'  gn]) + sum((dt_f .* dt_f) .* wc, 2);
            S_out.(['If1_' gn]) = S_out.(['If1_' gn]) + sum(w_c .* cf1, 2);
            S_out.(['If3_' gn]) = S_out.(['If3_' gn]) + sum(real(wc) .* s3_c, 2);
            clear dt_f
            if ismember(gn, sh_gset)
                wf1 = w_c .* cf1; wf3 = real(wc) .* s3_c;
                if any(p1m)
                    S_out.(['J0p1_'  gn]) = S_out.(['J0p1_'  gn]) + sum(wc(:, p1m), 2);
                    S_out.(['J1p1_'  gn]) = S_out.(['J1p1_'  gn]) + sum((ts_c(:, p1m) - mu_info.(gn).mu_p1) .* wc(:, p1m), 2);
                    S_out.(['If1p1_' gn]) = S_out.(['If1p1_' gn]) + sum(wf1(:, p1m), 2);
                    S_out.(['If3p1_' gn]) = S_out.(['If3p1_' gn]) + sum(wf3(:, p1m), 2);
                end
                if any(p2m)
                    S_out.(['J0p2_'  gn]) = S_out.(['J0p2_'  gn]) + sum(wc(:, p2m), 2);
                    S_out.(['J1p2_'  gn]) = S_out.(['J1p2_'  gn]) + sum((ts_c(:, p2m) - mu_info.(gn).mu_p2) .* wc(:, p2m), 2);
                    S_out.(['If1p2_' gn]) = S_out.(['If1p2_' gn]) + sum(wf1(:, p2m), 2);
                    S_out.(['If3p2_' gn]) = S_out.(['If3p2_' gn]) + sum(wf3(:, p2m), 2);
                end
                if any(om)
                    S_out.(['J0o_'  gn]) = S_out.(['J0o_'  gn]) + sum(wc(:, om), 2);
                    S_out.(['J1o_'  gn]) = S_out.(['J1o_'  gn]) + sum((ts_c(:, om) - mu_info.(gn).mu_odd) .* wc(:, om), 2);
                    S_out.(['If1o_' gn]) = S_out.(['If1o_' gn]) + sum(wf1(:, om), 2);
                    S_out.(['If3o_' gn]) = S_out.(['If3o_' gn]) + sum(wf3(:, om), 2);
                end
                if any(em)
                    S_out.(['J0e_'  gn]) = S_out.(['J0e_'  gn]) + sum(wc(:, em), 2);
                    S_out.(['J1e_'  gn]) = S_out.(['J1e_'  gn]) + sum((ts_c(:, em) - mu_info.(gn).mu_even) .* wc(:, em), 2);
                    S_out.(['If1e_' gn]) = S_out.(['If1e_' gn]) + sum(wf1(:, em), 2);
                    S_out.(['If3e_' gn]) = S_out.(['If3e_' gn]) + sum(wf3(:, em), 2);
                end
                clear wf1 wf3
            end
            clear w_c ts_c wc
        end
        clear Cs_c cf1
    end
    fclose(fwf);
    for ig = 1:numel(gnames), fclose(fids_w(ig)); fclose(fids_t(ig)); end
    tmpp = [p1f '.tmp'];
    save(tmpp, '-struct', 'S_out', '-v6', '-mat');
    movefile(tmpp, p1f, 'f');
    clear S_out
    if jf == 1 || mod(jf, 15) == 0 || jf == nf
        fprintf('  [%s pass1b] f_%03d/%03d (%.1f min elapsed)\n', lcfg.tag, jf, nf, toc(t0)/60);
        drawnow;
    end
end
cleanup_wf_if_complete(wf_dir, p1_dir, nf, lcfg.tag);
fprintf('[%s pass1b] DONE in %.1f min.\n', lcfg.tag, toc(t0)/60);
drawnow;
end

function cleanup_wf_if_complete(wf_dir, p1_dir, nf, tag)
ok_all = true;
for jf = 1:nf
    d = dir(fullfile(p1_dir, sprintf('f_%03d.mat', jf)));
    if isempty(d) || d.bytes < 1000, ok_all = false; break; end
end
if ok_all && isfolder(wf_dir)
    fl = dir(fullfile(wf_dir, 'wf_*.bin'));
    if ~isempty(fl)
        gb = sum([fl.bytes]) / 1e9;
        for k = 1:numel(fl), delete(fullfile(wf_dir, fl(k).name)); end
        fprintf('[%s pass1b] Verified %d/%d p1 files; deleted %d temp wf_*.bin (freed %.2f GB on D:).\n', ...
            tag, nf, nf, numel(fl), gb);
    end
end
end

%% ========================================================================
%  STAGE 2: Batched Single-Load Pass 2 (Zero Leakage Blind Q -> All Suites)
%  ========================================================================
function do_pass2(line_tag, base_dir, p1_dir, pr_dir, res_dir, core, cfg, lcfg)
t_all = tic;
P = load_line_data(base_dir, lcfg, false);
f_run = P.f; nf = numel(f_run); nin = P.nzi * P.nxi; q0 = lcfg.q0;
qb = lcfg.q_bounds;
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
vmig_in_2d = double(P.vmig(P.in{1}, P.in{2}));
psdm_ref   = double(P.psdm_ref);

anc_mask = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
res_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
am = anc_mask(:); rm = res_mask(:);
wz_res = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_ovb = find(z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));

SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info', 'dip_meta', 'phi_soft_s', 'c_st_s');
mu_info = SM.mu_info; dip_meta = SM.dip_meta; phi_soft_s = SM.phi_soft_s; c_st_s = SM.c_st_s; clear SM
SR = load(fullfile(base_dir, 'I_raw_all.mat'), 't_lu_vec', 't_bk_vec');
timing_p1a = struct('sum_lu_s', sum(SR.t_lu_vec), 'sum_bk_io_s', sum(SR.t_bk_vec), ...
    'mean_s_per_freq', mean(SR.t_lu_vec + SR.t_bk_vec)); clear SR

gnames  = {'str', 'sstr', 'sc18', 'b2', 'sb2'};
sh_gset = {'str', 'sstr', 'sc18', 'sb2'};

% ---- 2A: Independent EBv2 & PSAE Priors (batched: 1 disk pass per geometry!) ----
psae_map = struct(); w_eb_meta = struct();
t2a = tic;
for ig = 1:numel(gnames)
    gn = gnames{ig};
    if ismember(gn, sh_gset)
        sfs = {'', 'p1', 'p2', 'o', 'e'};
        nes = [mu_info.(gn).n_eff, mu_info.(gn).n_eff_p1, mu_info.(gn).n_eff_p2, mu_info.(gn).n_eff_odd, mu_info.(gn).n_eff_even];
    else
        sfs = {''};
        nes = mu_info.(gn).n_eff;
    end
    todo = [];
    for k = 1:numel(sfs)
        sf = sfs{k}; tag = [gn '_' sf]; if isempty(sf), tag = [gn '_full']; end
        pf = fullfile(pr_dir, ['pr_' tag '.mat']);
        if isfile(pf)
            SP = load(pf, 'psae', 'med_w_eb', 'mean_w_eb');
            psae_map.(tag) = SP.psae; w_eb_meta.(tag) = struct('med', SP.med_w_eb, 'mean', SP.mean_w_eb);
        else
            todo(end+1) = k; %#ok<AGROW>
        end
    end
    if isempty(todo), continue; end
    ntd = numel(todo);
    vars = {};
    for ii = 1:ntd
        sf = sfs{todo(ii)};
        vars = [vars, {['J0' sf '_' gn], ['If1' sf '_' gn], ['If3' sf '_' gn]}]; %#ok<AGROW>
    end
    Ia_c = cell(1, ntd); F1_c = cell(1, ntd); F3_c = cell(1, ntd); Sa_c = zeros(ntd, nf);
    for ii = 1:ntd
        Ia_c{ii} = zeros(nin, nf, 'single'); F1_c{ii} = zeros(nin, nf, 'single'); F3_c{ii} = zeros(nin, nf, 'single');
    end
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), vars{:});
        for ii = 1:ntd
            sf = sfs{todo(ii)};
            Ir = real(D.(['J0' sf '_' gn]));
            Ia_c{ii}(:, jf) = Ir;
            F1_c{ii}(:, jf) = D.(['If1' sf '_' gn]);
            F3_c{ii}(:, jf) = D.(['If3' sf '_' gn]);
            Sa_c(ii, jf)    = rms(double(Ir(am)));
        end
    end
    for ii = 1:ntd
        k = todo(ii); sf = sfs{k}; ne = nes(k);
        tag = [gn '_' sf]; if isempty(sf), tag = [gn '_full']; end
        pf = fullfile(pr_dir, ['pr_' tag '.mat']);
        [iv1, iv3] = core.band_inv_snr_hann(Ia_c{ii}, F1_c{ii}, F3_c{ii}, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
        Ia_c{ii} = []; F1_c{ii} = []; F3_c{ii} = [];
        [iv_eb, w_eb, ~] = core.est_eb_v2(iv1, iv3, ne, 1e-3);
        S_anc = Sa_c(ii, :);
        psae = core.fit_psae_variants(f_run, S_anc, lcfg.psae_fit, lcfg.f_mid);
        med_w_eb = double(median(w_eb)); mean_w_eb = double(mean(w_eb));
        clear iv1 iv3
        tmpf = [pf '.tmp'];
        save(tmpf, 'iv_eb', 'w_eb', 'psae', 'med_w_eb', 'mean_w_eb', 'S_anc', '-v6', '-mat');
        movefile(tmpf, pf, 'f');
        clear iv_eb
        psae_map.(tag) = psae; w_eb_meta.(tag) = struct('med', med_w_eb, 'mean', mean_w_eb);
        if isempty(sf)
            fprintf('  [Prior %-10s] n_eff=%5.1f | med_w_EB=%.3f | beta1=%+.5f (eff_ts=%.2f ms)\n', ...
                tag, ne, med_w_eb, psae.beta1_raw, psae.eff_tstar_ms);
        end
    end
    clear Ia_c F1_c F3_c
end
fprintf('  [%s 2A priors] done in %.1fs\n', line_tag, toc(t2a));
drawnow;

% ---- 2B: Zero-Leakage Blind Q_eff & 8-Block Spatial CV (single disk read!) ----
n_blk = lcfg.n_blk;
x_edges = linspace(cfg.res_x_m(1), cfg.res_x_m(2), n_blk + 1);
blk_masks = cell(1, n_blk);
for ib = 1:n_blk
    if ib < n_blk
        bm = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= x_edges(ib) & Xin < x_edges(ib+1));
    else
        bm = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= x_edges(ib) & Xin <= x_edges(ib+1));
    end
    blk_masks{ib} = bm(:);
end
sr_all = zeros(numel(gnames), nf);
S_res_sb2_p1 = zeros(1, nf); S_res_sb2_p2 = zeros(1, nf);
blk_spec = zeros(n_blk, nf);
j0_vars = [cellfun(@(g) ['J0_' g], gnames, 'UniformOutput', false), {'J0p1_sb2', 'J0p2_sb2'}];
we_sb = psae_map.sb2_full.W_psae1;
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), j0_vars{:});
    for ig = 1:numel(gnames)
        gn = gnames{ig};
        v = psae_map.([gn '_full']).W_psae1(jf) * double(real(D.(['J0_' gn])));
        sr_all(ig, jf) = rms(v(rm));
        if strcmp(gn, 'sb2')
            for ib = 1:n_blk, blk_spec(ib, jf) = rms(v(blk_masks{ib})); end
        end
    end
    S_res_sb2_p1(jf) = rms(psae_map.sb2_p1.W_psae1(jf) * double(real(D.J0p1_sb2(rm))));
    S_res_sb2_p2(jf) = rms(psae_map.sb2_p2.W_psae1(jf) * double(real(D.J0p2_sb2(rm))));
end

blind_q_by_geom = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig};
    dt_g = mu_info.(gn).dt_res_new_ms * 1e-3;
    blind_q_by_geom.(gn) = core.est_q_eff_spectral_ratio(f_run, sr_all(ig, :), dt_g, q0, lcfg.q_fit, qb, lcfg.blue_betas);
    if strcmp(gn, 'sb2'), S_res_sb2_full = sr_all(ig, :); end
end
dt_sb2 = mu_info.sb2.dt_res_new_ms * 1e-3;
q_est_full = blind_q_by_geom.sb2;
q_est_p1   = core.est_q_eff_spectral_ratio(f_run, S_res_sb2_p1, dt_sb2, q0, lcfg.q_fit, qb, lcfg.blue_betas);
q_est_p2   = core.est_q_eff_spectral_ratio(f_run, S_res_sb2_p2, dt_sb2, q0, lcfg.q_fit, qb, lcfg.blue_betas);
q_eff_ols  = q_est_full.Q_eff_ols;
q_eff_hub  = q_est_full.Q_eff_huber;
fprintf('  [Blind Q_eff %s sb2] OLS=%.1f (beta=%+.5f, R2=%.3f) | Huber=%.1f | P1=%.1f P2=%.1f\n', ...
    line_tag, q_eff_ols, q_est_full.beta_ols, q_est_full.r2_ols, q_eff_hub, q_est_p1.Q_eff_ols, q_est_p2.Q_eff_ols);

blk_q_indiv = zeros(1, n_blk); cv_q_train = zeros(1, n_blk); jack_invq1000 = zeros(1, n_blk);
blk_beta_indiv = zeros(1, n_blk); blk_r2_indiv = zeros(1, n_blk);
for ib = 1:n_blk
    ei = core.est_q_eff_spectral_ratio(f_run, blk_spec(ib, :), dt_sb2, q0, lcfg.q_fit, qb, lcfg.blue_betas);
    blk_q_indiv(ib) = ei.Q_eff_ols; blk_beta_indiv(ib) = ei.beta_ols; blk_r2_indiv(ib) = ei.r2_ols;
    tr_idx = setdiff(1:n_blk, ib);
    s_tr = sqrt(mean(blk_spec(tr_idx, :).^2, 1));
    et = core.est_q_eff_spectral_ratio(f_run, s_tr, dt_sb2, q0, lcfg.q_fit, qb, lcfg.blue_betas);
    cv_q_train(ib) = et.Q_eff_ols; jack_invq1000(ib) = et.invq_1000_ols;
end

ms_base = lcfg.ms_base;
s70 = single(core.gain_s_exact(70)); s20 = single(core.gain_s_exact(20));
q_grid = unique(round([lcfg.q_sweep_base, q_eff_ols, q_eff_hub], 2));
max_ts_all = max(cellfun(@(g) mu_info.(g).max_ts, gnames));
min_q_eval = min([q0 * min(ms_base), q_eff_ols * min(ms_base), q_eff_hub * min(ms_base), min(q_grid), min(cv_q_train), q_est_p1.Q_eff_ols]);
min_m_all  = max(min_q_eval / q0, 0.05);
xg = single(linspace(0, 1.05 * max_ts_all / min_m_all + 1e-6, 3201));
fm = (f_run >= lcfg.q_fit(1) & f_run <= lcfg.q_fit(2));
f_hf = (f_run >= lcfg.band_hf(1) & f_run <= lcfg.band_hf(2));

% 8-block CV & P1->P2 CV in one single pass over p1_moments
SP_sb = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'iv_eb'); iv_sb2_full = SP_sb.iv_eb; clear SP_sb
SP2   = load(fullfile(pr_dir, 'pr_sb2_p2.mat'),   'iv_eb'); iv_p2       = SP2.iv_eb;   clear SP2
m_p12 = q_est_p1.Q_eff_ols / q0;
s_cv_s20 = zeros(n_blk, nf); s_cv_uq1 = zeros(n_blk, nf); s_cv_w20 = zeros(n_blk, nf);
sp2_s20 = zeros(1, nf); sp2_uq1 = zeros(1, nf); sp2_w20 = zeros(1, nf);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2', 'J2_sb2', 'J0p2_sb2', 'J1p2_sb2');
    f = f_run(jf); wp = we_sb(jf);
    for ib = 1:n_blk
        bm = blk_masks{ib}; m_tr = cv_q_train(ib) / q0;
        j0b = D.J0_sb2(bm); j1b = D.J1_sb2(bm); j2b = D.J2_sb2(bm);
        mub = mu_info.sb2.mu(bm); ivb = iv_sb2_full(bm, jf);
        s_cv_s20(ib, jf) = rms(wp * double(core.eval_3moment_rel(j0b, j1b, j2b, mub, ivb, f, m_tr, cfg.sig, 0.50, lcfg.fref, xg, s20)));
        s_cv_uq1(ib, jf) = rms(wp * double(core.eval_3moment_rel(j0b, j1b, j2b, mub, ivb, f, m_tr, cfg.sig, 0.00, lcfg.fref, xg, s70)));
        s_cv_w20(ib, jf) = rms(wp * double(core.eval_3moment_rel(j0b, j1b, j2b, mub, ivb, f, m_tr, 0.0,     0.00, lcfg.fref, xg, s20)));
    end
    wp2 = psae_map.sb2_p2.W_psae1(jf);
    j0 = D.J0p2_sb2(rm); j1 = D.J1p2_sb2(rm); mr = mu_info.sb2.mu_p2(rm); iv = iv_p2(rm, jf);
    sp2_s20(jf) = rms(wp2 * double(core.eval_2moment_rel(j0, j1, mr, iv, f, m_p12, cfg.sig, 0.50, lcfg.fref, xg, s20)));
    sp2_uq1(jf) = rms(wp2 * double(core.eval_2moment_rel(j0, j1, mr, iv, f, m_p12, cfg.sig, 0.00, lcfg.fref, xg, s70)));
    sp2_w20(jf) = rms(wp2 * double(core.eval_2moment_rel(j0, j1, mr, iv, f, m_p12, 0.0,     0.00, lcfg.fref, xg, s20)));
end
clear iv_sb2_full iv_p2

cv_sl_eq = zeros(1, n_blk); cv_sl_s20 = cv_sl_eq; cv_sl_uq1 = cv_sl_eq; cv_sl_w20 = cv_sl_eq;
cv_ghf_s20 = cv_sl_eq; cv_ghf_uq1 = cv_sl_eq;
for ib = 1:n_blk
    cv_sl_eq(ib)   = polyval_slope(f_run(fm), log(max(blk_spec(ib, fm), 1e-30)));
    cv_sl_s20(ib)  = polyval_slope(f_run(fm), log(max(s_cv_s20(ib, fm), 1e-30)));
    cv_sl_uq1(ib)  = polyval_slope(f_run(fm), log(max(s_cv_uq1(ib, fm), 1e-30)));
    cv_sl_w20(ib)  = polyval_slope(f_run(fm), log(max(s_cv_w20(ib, fm), 1e-30)));
    cv_ghf_s20(ib) = median(s_cv_s20(ib, f_hf) ./ max(blk_spec(ib, f_hf), 1e-30));
    cv_ghf_uq1(ib) = median(s_cv_uq1(ib, f_hf) ./ max(blk_spec(ib, f_hf), 1e-30));
end
jk_mean = mean(jack_invq1000);
jk_se   = sqrt((n_blk - 1.0) / n_blk * sum((jack_invq1000 - jk_mean).^2));
cv_8blk = struct('n_blocks', n_blk, 'x_edges_m', x_edges, ...
    'blk_Q_indiv', blk_q_indiv, 'blk_beta_indiv', blk_beta_indiv, 'blk_r2_indiv', blk_r2_indiv, ...
    'cv_Q_train', cv_q_train, 'jackknife_invq1000_mean', jk_mean, 'jackknife_invq1000_se', jk_se, ...
    'implied_sigma_Q', jk_se / max(abs(jk_mean), 1e-6), ...
    'cv_slope_eq', cv_sl_eq, 'cv_slope_UQWSym20', cv_sl_s20, 'cv_slope_UQW1b', cv_sl_uq1, 'cv_slope_W1b20', cv_sl_w20, ...
    'cv_mean_slope_eq', mean(cv_sl_eq), 'cv_mean_slope_UQWSym20', mean(cv_sl_s20), ...
    'cv_mean_slope_UQW1b', mean(cv_sl_uq1), 'cv_mean_slope_W1b20', mean(cv_sl_w20), ...
    'cv_flatten_frac_UQWSym20', (abs(mean(cv_sl_eq)) - abs(mean(cv_sl_s20))) / max(abs(mean(cv_sl_eq)), 1e-12), ...
    'cv_flatten_frac_UQW1b',    (abs(mean(cv_sl_eq)) - abs(mean(cv_sl_uq1))) / max(abs(mean(cv_sl_eq)), 1e-12), ...
    'cv_flatten_frac_W1b20',    (abs(mean(cv_sl_eq)) - abs(mean(cv_sl_w20))) / max(abs(mean(cv_sl_eq)), 1e-12), ...
    'cv_G_HF_UQWSym20_mean', mean(cv_ghf_s20), 'cv_G_HF_UQW1b_mean', mean(cv_ghf_uq1));

peq = polyval_slope(f_run(fm), log(max(S_res_sb2_p2(fm), 1e-30)));
ps2 = polyval_slope(f_run(fm), log(max(sp2_s20(fm), 1e-30)));
pu1 = polyval_slope(f_run(fm), log(max(sp2_uq1(fm), 1e-30)));
pw2 = polyval_slope(f_run(fm), log(max(sp2_w20(fm), 1e-30)));
cv_p1_p2 = struct('Q_train_P1_ols', q_est_p1.Q_eff_ols, 'Q_test_P2_ols', q_est_p2.Q_eff_ols, ...
    'P2_slope_R0_Eq', peq, 'P2_slope_UQWSym20', ps2, 'P2_slope_UQW1b', pu1, 'P2_slope_W1b20', pw2, ...
    'P2_flatten_frac_UQWSym20', (abs(peq) - abs(ps2)) / max(abs(peq), 1e-12), ...
    'P2_flatten_frac_UQW1b',    (abs(peq) - abs(pu1)) / max(abs(peq), 1e-12), ...
    'P2_G_HF_UQWSym20', median(sp2_s20(f_hf) ./ max(S_res_sb2_p2(f_hf), 1e-30)), ...
    'P2_G_HF_UQW1b',    median(sp2_uq1(f_hf) ./ max(S_res_sb2_p2(f_hf), 1e-30)));
fprintf('  [8-Blk CV] 1000/Q=%.2f+/-%.2f | flat(Sym20)=%.1f%% | [P1->P2] flat=%.1f%% G_HF=%.3fx\n', ...
    jk_mean, jk_se, cv_8blk.cv_flatten_frac_UQWSym20*100, cv_p1_p2.P2_flatten_frac_UQWSym20*100, cv_p1_p2.P2_G_HF_UQWSym20);
drawnow;

% Prepare secondary non-ground-truth LSNS PSDM reference (STRICTLY AFTER blind Q_eff!)
vr = median(vmig_in_2d(wz_res, wx_res), 'all');
kfix = 2.0 * lcfg.q_fit / vr * 1000.0;
psdm_p = core.prep_image(psdm_ref(:), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
psdm_env = col_envelope(psdm_p);

% ---- 2D: Batched Full 5-Geometry 3-Moment Suites at Q_nom, Q_eff_ols, Q_eff_huber ----
t2d = tic;
fprintf('  [%s 2D] Evaluating batched 5-geom suites (Q_nom=%.0f, Q_ols=%.1f, Q_hub=%.1f)...\n', line_tag, q0, q_eff_ols, q_eff_hub);
[suites_3, pimgs_3, mom_diff] = eval_land_suites_batched([q0, q_eff_ols, q_eff_hub], [true, true, false], q0, ms_base, ...
    p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, lcfg, rm, wz_res, wx_res, wz_ovb, fm, f_hf, psdm_p, psdm_env, xg, s70, s20, core);
suite_qnom = suites_3{1}; suite_qeff = suites_3{2}; suite_qhub = suites_3{3};
pimgs_qnom = pimgs_3{1};  pimgs_qeff = pimgs_3{2};
clear suites_3 pimgs_3
fprintf('  [%s 2D] done in %.1fs (3-vs-2 mom max rel L2 at Qnom=%.4e, Qeff=%.4e)\n', ...
    line_tag, toc(t2d), mom_diff.Qnom_sb2_UQWSym20_max, mom_diff.Qeff_sb2_UQWSym20_max);
drawnow;

% ---- 2E: Batched Split-Half Coherence (indep & share x Q_nom & Q_eff_ols!) ----
t2e = tic;
fprintf('  [%s 2E] Evaluating batched split-half coherence (indep & share at Q_nom & Q_eff)...\n', line_tag);
[sh_indep_qnom, sh_share_qnom, sh_indep_qeff, sh_share_qeff] = eval_land_splithalf_batched( ...
    q0, q_eff_ols, q0, ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, lcfg, wz_res, wx_res, xg, s70, s20, core);
fprintf('  [%s 2E] done in %.1fs\n', line_tag, toc(t2e));
drawnow;

% ---- 2F: Single-Load Multi-Q Sensitivity Sweep (SoftDSA_Bent_v2) ----
t2f = tic;
multi_q = eval_land_multiq(q_grid, q0, p1_dir, pr_dir, psae_map.sb2_full.W_psae1, mu_info.sb2.mu, S_res_sb2_full, ...
    f_run, P, z_in, cfg, lcfg, rm, wz_res, wx_res, wz_ovb, fm, f_hf, psdm_p, psdm_env, xg, s70, s20, core);
fprintf('  [%s 2F multi-Q] done in %.1fs\n', line_tag, toc(t2f));

% ---- 2G: Single-Load FreqNormLap Ablation (SoftDSA_Bent_v2 at Q_nom & Q_eff_ols) ----
t2g = tic;
lap_ab = eval_land_lap_ablation(q0, q_eff_ols, p1_dir, mu_info.sb2, f_run, P, z_in, vmig_in_2d, cfg, lcfg, ...
    am, rm, wz_res, wx_res, wz_ovb, fm, f_hf, psdm_p, psdm_env, xg, s70, s20, core);
fprintf('  [%s 2G FreqNormLap] done in %.1fs\n', line_tag, toc(t2g));
drawnow;

% Save compact plot sections for 300-DPI figure generation
vmig_plot = single(vmig_in_2d);
vp_plot   = single(P.vp(P.in{1}, P.in{2}));
z_surf_in = single(P.z_surf_x(P.in{2}));
psdm_plot = single(psdm_p);
w_taper   = P.W;
save(fullfile(base_dir, [line_tag '_plot_sections.mat']), 'z_in', 'x_in', 'z_surf_in', 'vp_plot', 'vmig_plot', ...
    'psdm_plot', 'phi_soft_s', 'c_st_s', 'pimgs_qnom', 'pimgs_qeff', 'q_grid', 'multi_q', 'q_est_full', ...
    'cv_8blk', 'cv_p1_p2', 'f_run', 'w_taper', 'S_res_sb2_full', '-v7.3', '-mat');

gmeta = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig}; m = mu_info.(gn);
    gm = struct('n_eff', m.n_eff, 'n_eff_p1', m.n_eff_p1, 'n_eff_p2', m.n_eff_p2, ...
        'n_eff_odd', m.n_eff_odd, 'n_eff_even', m.n_eff_even, ...
        'tanc_old_unw_ms', m.tanc_old_unw_ms, 'tanc_new_wmed_ms', m.tanc_new_wmed_ms, ...
        'tres_wmed_ms', m.tres_wmed_ms, 'dt_res_new_ms', m.dt_res_new_ms, ...
        'ovb_clip_frac', m.ovb_clip_frac, 'res_clip_frac', m.res_clip_frac, 'max_ts', m.max_ts);
    if isfield(m, 'turned_ray_res_frac'), gm.turned_ray_res_frac = m.turned_ray_res_frac; end
    gmeta.(gn) = gm;
end
psae_meta = struct();
pfn = fieldnames(psae_map);
for i = 1:numel(pfn)
    psae_meta.(pfn{i}) = struct('beta1_raw', psae_map.(pfn{i}).beta1_raw, 'eff_tstar_ms', psae_map.(pfn{i}).eff_tstar_ms);
end

ppw_raw  = min(P.vp(:)) / (max(f_run) * P.dx);
ppw_vmig = min(P.vmig(:)) / (max(f_run) * P.dx);
out = struct( ...
    'line_tag', line_tag, 'dataset', P.meta.dataset, 'label', P.meta.label, ...
    'license', P.meta.license, 'dois', P.meta.dois, ...
    'acquisition_geometry', P.meta.acquisition_geometry, ...
    'datum_asl_m', P.meta.datum_asl_m, 'topo_relief_m', P.meta.topo_relief_m, ...
    'z_surf_range_m', P.meta.z_surf_range_m, 'crooked_line', P.meta.crooked_line, ...
    'preprocessing_summary', P.meta.preprocessing, ...
    'dx_m', P.dx, 'nzi', P.nzi, 'nxi', P.nxi, 'nz', P.nz, 'nx', P.nx, ...
    'nshot', P.nshot, 'ntrace', P.ntrace, 'n_freq', nf, 'f', f_run, 'W_taper', P.W, ...
    'ppw_min_raw_fmax', ppw_raw, 'ppw_min_vmig_fmax', ppw_vmig, ...
    'q0_nominal', q0, 'q0_source', P.meta.q0_source, 'q_bounds', qb, 'fref_hz', lcfg.fref, ...
    'm_rel', ms_base, 'windows', struct('anc_z', cfg.anc_z_m, 'anc_x', cfg.anc_x_m, ...
        'ovb_z', cfg.ovb_z_m, 'res_z', cfg.res_z_m, 'res_x', cfg.res_x_m, 'z_mute', cfg.z_mute_m), ...
    'bands_hz', struct('psae_fit', lcfg.psae_fit, 'q_fit', lcfg.q_fit, 'mid', lcfg.band_mid, 'hf', lcfg.band_hf), ...
    'v_r', vr, 'kfix_cyckm', kfix, 'direct_well_intersection', false, ...
    'secondary_ref_note', 'LSNS (2019) Kirchhoff PSDM UnEnh (processed with refraction/residual statics, decon & QCOMP=100); secondary non-ground-truth structural reference ONLY.', ...
    'dip_meta', dip_meta, 'geom_meta', gmeta, 'w_eb_meta', w_eb_meta, 'psae_meta', psae_meta, ...
    'moment_3_vs_2_rel_l2', mom_diff, 'timing_pass1a', timing_p1a, ...
    'blind_q_eff_full', q_est_full, 'blind_q_eff_by_geom', blind_q_by_geom, ...
    'blind_q_eff_p1', q_est_p1, 'blind_q_eff_p2', q_est_p2, ...
    'spatial_8block_cv', cv_8blk, 'cv_p1_to_p2', cv_p1_p2, ...
    'suite_Qnom', suite_qnom, 'suite_Qeff_ols', suite_qeff, 'suite_Qeff_huber', suite_qhub, ...
    'split_half_indep_Qnom', sh_indep_qnom, 'split_half_shared_Qnom', sh_share_qnom, ...
    'split_half_indep_Qeff', sh_indep_qeff, 'split_half_shared_Qeff', sh_share_qeff, ...
    'multi_Q_sweep', multi_q, 'freqnormlap_ablation', lap_ab, ...
    'elapsed_pass2_s', toc(t_all));

fn_out = fullfile(res_dir, ['p4_' line_tag '_fulldepth.json']);
tmp_j = [fn_out '.tmp'];
fid = fopen(tmp_j, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
fclose(fid);
movefile(tmp_j, fn_out, 'f');
fprintf('=== [%s] Saved %s (pass2 %.1f min) ===\n', line_tag, fn_out, out.elapsed_pass2_s/60);
drawnow;
end

%% ========================================================================
%  Helper Routines (Pass 2 — Single-Load Batched, Zero Toolbox Deps)
%  ========================================================================
function s = polyval_slope(x, y)
p = polyfit(x(:), y(:), 1); s = double(p(1));
end

function E = col_envelope(X)
% Analytic-signal envelope along axis 1 via FFT (no Signal Processing Toolbox required).
n = size(X, 1);
h = zeros(n, 1);
if mod(n, 2) == 0
    h([1, n/2 + 1]) = 1.0;
    h(2:n/2) = 2.0;
else
    h(1) = 1.0;
    h(2:(n+1)/2) = 2.0;
end
E = abs(ifft(fft(double(X), [], 1) .* h, [], 1));
end

function [c_l0, c_b40, lag40, c_b80, lag80, e_l0, e_b80, elag80] = wrapfree_psdm_cc(A, psdm_p, psdm_env, wz, wx, dx, core)
% Strictly wrap-free (truncated overlapping slice) vertical depth-lag cross-correlation.
nzi = size(A, 1);
Ae = col_envelope(A);
R_w = psdm_p(wz, wx);
R_e = psdm_env(wz, wx);
c_l0 = core.cc(A(wz, wx), R_w);
e_l0 = core.cc(Ae(wz, wx), R_e);
L40 = floor(40.0 / dx);
L80 = floor(80.0 / dx);
c_b40 = -Inf; lag40 = 0.0;
c_b80 = -Inf; lag80 = 0.0;
e_b80 = -Inf; elag80 = 0.0;
for L = -L80:L80
    wz_a = wz + L;
    ok = (wz_a >= 1) & (wz_a <= nzi);
    if sum(ok) < max(10, floor(0.7 * numel(wz))), continue; end
    cw = core.cc(A(wz_a(ok), wx), R_w(ok, :));
    ce = core.cc(Ae(wz_a(ok), wx), R_e(ok, :));
    if abs(cw) > abs(c_b80), c_b80 = cw; lag80 = L * dx; end
    if abs(L) <= L40 && abs(cw) > abs(c_b40), c_b40 = cw; lag40 = L * dx; end
    if ce > e_b80, e_b80 = ce; elag80 = L * dx; end
end
end

function st = score_land_cols(M, P, z_in, cfg, wz_res, wx_res, wz_ovb, psdm_p, psdm_env, core)
nc = size(M, 2);
cen = zeros(1, nc); smf = zeros(1, nc);
cl0 = zeros(1, nc); cb40 = zeros(1, nc); l40 = zeros(1, nc); cb80 = zeros(1, nc); l80 = zeros(1, nc);
el0 = zeros(1, nc); eb80 = zeros(1, nc); el80 = zeros(1, nc);
for c = 1:nc
    A = core.prep_image(M(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [~, cen(c)] = core.res_band(A(wz_res, wx_res), P.dx, 256);
    smf(c) = core.steep_smile_frac(A(wz_ovb, wx_res), P.dx, 25.0, 3.0, 25.0);
    [cl0(c), cb40(c), l40(c), cb80(c), l80(c), el0(c), eb80(c), el80(c)] = ...
        wrapfree_psdm_cc(A, psdm_p, psdm_env, wz_res, wx_res, P.dx, core);
end
st = struct( ...
    'Res_Cen', cen, 'Res_Cen_mean', mean(cen), ...
    'Smile_Frac', smf, 'Smile_Frac_mean', mean(smf), ...
    'PSDM_wf_L0', cl0, 'PSDM_wf_L0_mean', mean(cl0), ...
    'PSDM_wf_abs40', cb40, 'PSDM_wf_lag40_m', l40, ...
    'PSDM_wf_abs80', cb80, 'PSDM_wf_lag80_m', l80, ...
    'PSDM_env_L0', el0, 'PSDM_env_L0_mean', mean(el0), ...
    'PSDM_env_b80', eb80, 'PSDM_env_lag80_m', el80);
end

function [suites, pimgs_all, mom_diff] = eval_land_suites_batched(q_vals, save_flags, q0, ms_base, p1_dir, pr_dir, ...
    psae_map, mu_info, f_run, P, z_in, cfg, lcfg, rm, wz_res, wx_res, wz_ovb, fm, f_hf, psdm_p, psdm_env, xg, s70, s20, core)
nqv = numel(q_vals); nf = numel(f_run); nin = P.nzi * P.nxi;
nm = numel(ms_base); m1_idx = find(abs(ms_base - 1.0) < 1e-9, 1);
z_iv = zeros(nin, 1, 'single');
q_tags = {'Qnom', 'Qeff', 'Qhub'};

suites = cell(1, nqv); pimgs_all = cell(1, nqv);
for iq = 1:nqv
    suites{iq} = struct('Q_nom', q_vals(iq), 'm_rel', ms_base, 'methods', struct(), 'res_slope', struct(), 'res_slope_by_m', struct(), 'G_HF', struct(), 'spec_res', struct());
    pimgs_all{iq} = struct();
end
mom_diff = struct();

% RAW_R0 (read once, identical across all Q suites)
Img_raw = zeros(nin, 1); sp_raw = zeros(1, nf);
for jf = 1:nf
    Dr = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f');
    v = double(Dr.I_raw_f); Img_raw = Img_raw + v; sp_raw(jf) = rms(v(rm));
end
sc_raw = score_land_cols(Img_raw, P, z_in, cfg, wz_res, wx_res, wz_ovb, psdm_p, psdm_env, core);
sl_raw = polyval_slope(f_run(fm), log(max(sp_raw(fm), 1e-30)));
raw_img_s = single(core.prep_image(Img_raw, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
for iq = 1:nqv
    suites{iq}.methods.RAW_R0 = sc_raw;
    suites{iq}.res_slope.RAW_R0 = sl_raw;
    suites{iq}.res_slope_by_m.RAW_R0 = sl_raw;
    suites{iq}.spec_res.RAW_R0 = sp_raw;
    if save_flags(iq), pimgs_all{iq}.RAW_R0 = raw_img_s; end
end
clear Img_raw raw_img_s

ops_all = { ...
    {'R0',         'r0', 0,       0,    s70, false}, ...
    {'R0_Eq',      'eq', 0,       0,    s70, false}, ...
    {'PH',         'ph', 0,       0,    s70, false}, ...
    {'IQ70',       'iq', 0,       0,    s70, false}, ...
    {'W1b',        'op', 0,       0,    s70, false}, ...
    {'W1b20',      'op', 0,       0,    s20, false}, ...
    {'UQW1b',      'op', cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',    'op', cfg.sig, 0.00, s20, false}, ...
    {'UQW1b_MU',   'op', cfg.sig, 0.00, s70, true},  ...
    {'UQWRel025',  'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',     'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',   'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU','op', cfg.sig, 0.50, s20, true}};
g_specs = { ...
    {'sb2',  'SoftDSA_Bent_v2',    ops_all}, ...
    {'sc18', 'SoftDSA_Str_Cone18', ops_all([2 4 5 6 7 8 12])}, ...
    {'sstr', 'SoftDSA_Str',        ops_all([2 4 5 6 7 8 12])}, ...
    {'b2',   'DSA_Bent_v2',        ops_all([2 6 7 12])}, ...
    {'str',  'DSA_Str',            ops_all([1 2 5 6 7 12])}};

% Concatenate all distinct ms values across the 3 suites to evaluate each (geom, jf, op) in ONE disk pass!
ms_concat = zeros(1, nqv * nm);
for iq = 1:nqv
    ms_concat((iq-1)*nm + (1:nm)) = ms_base * (q_vals(iq) / q0);
end

s_eq_ref = [];
for ig = 1:numel(g_specs)
    gn = g_specs{ig}{1}; pref = g_specs{ig}{2}; ops = g_specs{ig}{3};
    SP = load(fullfile(pr_dir, ['pr_' gn '_full.mat']), 'iv_eb'); ivm = SP.iv_eb; clear SP
    weq = psae_map.([gn '_full']).W_psae1; muv = mu_info.(gn).mu;
    Img = struct(); spm = struct();
    for io = 1:numel(ops)
        on = ops{io}{1}; kd = ops{io}{2};
        nc = 1 + (nqv * nm - 1) * ~ismember(kd, {'r0','eq'});
        Img.(on) = zeros(nin, nc, 'double');
        spm.(on) = zeros(nc, nf);
    end
    chk_2m = strcmp(gn, 'sb2');
    if chk_2m, img_2m_s20 = zeros(nin, nqv * nm, 'double'); end
    k0 = ['J0_' gn]; k1 = ['J1_' gn]; k2 = ['J2_' gn];
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), k0, k1, k2);
        f = f_run(jf); wp = weq(jf);
        for io = 1:numel(ops)
            op = ops{io}; on = op{1}; kd = op{2};
            if strcmp(kd, 'r0')
                vf = double(real(D.(k0)));
            elseif strcmp(kd, 'eq')
                vf = wp * double(real(D.(k0)));
            else
                if strcmp(kd, 'ph'), ivv = Inf; elseif strcmp(kd, 'iq'), ivv = z_iv; else, ivv = ivm(:,jf); end
                vf = wp * double(core.eval_3moment_rel(D.(k0), D.(k1), D.(k2), muv, ivv, f, ms_concat, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6}));
                if chk_2m && strcmp(on, 'UQWSym20')
                    img_2m_s20 = img_2m_s20 + wp * double(core.eval_2moment_rel(D.(k0), D.(k1), muv, ivv, f, ms_concat, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6}));
                end
            end
            Img.(on) = Img.(on) + vf;
            spm.(on)(:, jf) = sqrt(mean(vf(rm, :).^2, 1))';
        end
    end
    clear ivm
    if chk_2m
        for iq = 1:nqv
            cols = (iq-1)*nm + (1:nm);
            rel_m = zeros(1, nm);
            for c = 1:nm
                a3 = Img.UQWSym20(rm, cols(c)); a2 = img_2m_s20(rm, cols(c));
                rel_m(c) = norm(a3 - a2) / max(norm(a3), 1e-30);
            end
            mom_diff.([q_tags{iq} '_sb2_UQWSym20_by_m']) = rel_m;
            mom_diff.([q_tags{iq} '_sb2_UQWSym20_max'])  = max(rel_m);
        end
        clear img_2m_s20
    end
    if strcmp(gn, 'sb2'), s_eq_ref = spm.R0_Eq(1, :); end
    for io = 1:numel(ops)
        on = ops{io}{1}; kd = ops{io}{2}; kn = [pref '_' on];
        if ismember(kd, {'r0','eq'})
            sc0 = score_land_cols(Img.(on), P, z_in, cfg, wz_res, wx_res, wz_ovb, psdm_p, psdm_env, core);
            sl0 = polyval_slope(f_run(fm), log(max(spm.(on)(1, fm), 1e-30)));
            gh0 = median(spm.(on)(1, f_hf) ./ max(s_eq_ref(f_hf), 1e-30));
            for iq = 1:nqv
                suites{iq}.methods.(kn) = sc0;
                suites{iq}.res_slope.(kn) = sl0;
                suites{iq}.res_slope_by_m.(kn) = sl0;
                suites{iq}.G_HF.(kn) = gh0;
                suites{iq}.spec_res.(kn) = spm.(on)(1, :);
                if save_flags(iq) && strcmp(gn, 'sb2') && strcmp(on, 'R0_Eq')
                    pimgs_all{iq}.(kn) = single(core.prep_image(Img.(on)(:,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
                end
            end
        else
            for iq = 1:nqv
                cols = (iq-1)*nm + (1:nm);
                M = Img.(on)(:, cols); sm = spm.(on)(cols, :);
                suites{iq}.methods.(kn) = score_land_cols(M, P, z_in, cfg, wz_res, wx_res, wz_ovb, psdm_p, psdm_env, core);
                sl_m = zeros(1, nm);
                for c = 1:nm, sl_m(c) = polyval_slope(f_run(fm), log(max(sm(c, fm), 1e-30))); end
                suites{iq}.res_slope.(kn) = sl_m(m1_idx);
                suites{iq}.res_slope_by_m.(kn) = sl_m;
                suites{iq}.G_HF.(kn) = median(sm(m1_idx, f_hf) ./ max(s_eq_ref(f_hf), 1e-30));
                suites{iq}.spec_res.(kn) = sm(m1_idx, :);
                if save_flags(iq) && strcmp(gn, 'sb2') && ismember(on, {'PH','IQ70','W1b','W1b20','UQW1b','UQWSym20'})
                    pimgs_all{iq}.(kn) = single(core.prep_image(M(:, m1_idx), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
                    if ismember(on, {'W1b','W1b20','UQWSym20'})
                        pimgs_all{iq}.([kn '_m06']) = single(core.prep_image(M(:, 1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
                    end
                end
                if save_flags(iq) && ismember(gn, {'sstr','sc18'}) && strcmp(on, 'UQWSym20')
                    pimgs_all{iq}.(kn) = single(core.prep_image(M(:, m1_idx), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
                end
            end
        end
    end
    clear Img spm
end

keep_sp = {'RAW_R0','SoftDSA_Bent_v2_R0_Eq','SoftDSA_Bent_v2_W1b','SoftDSA_Bent_v2_W1b20', ...
    'SoftDSA_Bent_v2_UQW1b','SoftDSA_Bent_v2_UQWSym20','SoftDSA_Bent_v2_UQWSym20_MU'};
for iq = 1:nqv
    suites{iq}.G_HF.RAW_R0 = median(suites{iq}.spec_res.RAW_R0(f_hf) ./ max(s_eq_ref(f_hf), 1e-30));
    sp_min = struct();
    for k = 1:numel(keep_sp)
        if isfield(suites{iq}.spec_res, keep_sp{k}), sp_min.(keep_sp{k}) = suites{iq}.spec_res.(keep_sp{k}); end
    end
    suites{iq}.spec_res = sp_min;
end
end

function [sh_in_nom, sh_sh_nom, sh_in_eff, sh_sh_eff] = eval_land_splithalf_batched(q_nom, q_eff, q0, ms_base, ...
    p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, lcfg, wz_res, wx_res, xg, s70, s20, core)
nf = numel(f_run); nin = P.nzi * P.nxi; nm = numel(ms_base);
ms_cat = [ms_base * (q_nom / q0), ms_base * (q_eff / q0)];
z_iv = zeros(nin, 1, 'single');
bands = {'full', 'mid', 'hf'};
mk = @(qv, ind) struct('Q_nom', qv, 'm_rel', ms_base, 'paired', struct(), 'array', struct(), ...
    'independent_half_priors', ind, 'stepped_marginal_hf_m06', struct());
sh_in_nom = mk(q_nom, true);  sh_sh_nom = mk(q_nom, false);
sh_in_eff = mk(q_eff, true);  sh_sh_eff = mk(q_eff, false);
outs = {sh_in_nom, sh_sh_nom, sh_in_eff, sh_sh_eff}; % 1=ind_nom, 2=shr_nom, 3=ind_eff, 4=shr_eff

splits = {{'paired', 'p1', 'p2', 'mu_p1', 'mu_p2'}, {'array', 'o', 'e', 'mu_odd', 'mu_even'}};
ops_base = { ...
    {'R0_Eq',       'eq', 0,       0,    s70, false}, ...
    {'PH',          'ph', 0,       0,    s70, false}, ...
    {'IQ70',        'iq', 0,       0,    s70, false}, ...
    {'W1b',         'op', 0,       0,    s70, false}, ...
    {'W1b20',       'op', 0,       0,    s20, false}, ...
    {'UQW1b',       'op', cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',     'op', cfg.sig, 0.00, s20, false}, ...
    {'UQWRel025',   'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',      'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op', cfg.sig, 0.50, s20, true}};
g_list = { ...
    {'sb2',  'SoftDSA_Bent_v2',    ops_base}, ...
    {'sc18', 'SoftDSA_Str_Cone18', ops_base([1 3 4 5 6 7 10])}, ...
    {'sstr', 'SoftDSA_Str',        ops_base([1 3 4 5 6 7 10])}, ...
    {'str',  'DSA_Str',            ops_base([1 4 5 6 10])}};

for ig = 1:numel(g_list)
    gn = g_list{ig}{1}; pref = g_list{ig}{2}; ops = g_list{ig}{3};
    Sf = load(fullfile(pr_dir, ['pr_' gn '_full.mat']), 'iv_eb'); iv_f = Sf.iv_eb; clear Sf
    wf = psae_map.([gn '_full']).W_psae1;
    for isp = 1:2
        spn = splits{isp}{1}; s1 = splits{isp}{2}; s2 = splits{isp}{3}; m1k = splits{isp}{4}; m2k = splits{isp}{5};
        t1 = [gn '_' s1]; t2 = [gn '_' s2];
        S1 = load(fullfile(pr_dir, ['pr_' t1 '.mat']), 'iv_eb'); iv1_i = S1.iv_eb; clear S1
        S2 = load(fullfile(pr_dir, ['pr_' t2 '.mat']), 'iv_eb'); iv2_i = S2.iv_eb; clear S2
        w1_i = psae_map.(t1).W_psae1; w2_i = psae_map.(t2).W_psae1;
        mu1 = mu_info.(gn).(m1k); mu2 = mu_info.(gn).(m2k);

        H1 = cell(1, 2); H2 = cell(1, 2); % 1=indep, 2=share
        for im = 1:2
            H1{im} = struct(); H2{im} = struct();
            for ib = 1:3
                bn = bands{ib};
                for io = 1:numel(ops)
                    on = ops{io}{1}; nc = 1 + (2*nm - 1) * ~strcmp(ops{io}{2}, 'eq');
                    H1{im}.(bn).(on) = zeros(nin, nc, 'single');
                    H2{im}.(bn).(on) = zeros(nin, nc, 'single');
                end
            end
        end
        k01 = ['J0' s1 '_' gn]; k11 = ['J1' s1 '_' gn]; k02 = ['J0' s2 '_' gn]; k12 = ['J1' s2 '_' gn];
        for jf = 1:nf
            f = f_run(jf);
            bf = [true, (f >= lcfg.band_mid(1) && f <= lcfg.band_mid(2)), (f >= lcfg.band_hf(1) && f <= lcfg.band_hf(2))];
            D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), k01, k11, k02, k12);
            for im = 1:2
                if im == 1
                    wp1 = single(w1_i(jf)); wp2 = single(w2_i(jf)); u1m = iv1_i(:,jf); u2m = iv2_i(:,jf);
                else
                    wp1 = single(wf(jf));   wp2 = single(wf(jf));   u1m = iv_f(:,jf);  u2m = iv_f(:,jf);
                end
                for io = 1:numel(ops)
                    op = ops{io}; on = op{1}; kd = op{2};
                    if strcmp(kd, 'eq')
                        v1 = wp1 * real(D.(k01)); v2 = wp2 * real(D.(k02));
                    else
                        if strcmp(kd, 'ph'), u1 = Inf; u2 = Inf;
                        elseif strcmp(kd, 'iq'), u1 = z_iv; u2 = z_iv;
                        else, u1 = u1m; u2 = u2m; end
                        v1 = wp1 * core.eval_2moment_rel(D.(k01), D.(k11), mu1, u1, f, ms_cat, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6});
                        v2 = wp2 * core.eval_2moment_rel(D.(k02), D.(k12), mu2, u2, f, ms_cat, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6});
                    end
                    for ib = 1:3
                        if bf(ib)
                            bn = bands{ib};
                            H1{im}.(bn).(on) = H1{im}.(bn).(on) + v1;
                            H2{im}.(bn).(on) = H2{im}.(bn).(on) + v2;
                        end
                    end
                end
            end
        end
        clear iv1_i iv2_i
        for im = 1:2
            for iq = 1:2
                oidx = (iq - 1) * 2 + im;
                cols_op = (iq - 1) * nm + (1:nm);
                for io = 1:numel(ops)
                    on = ops{io}{1}; kn = [pref '_' on]; is_eq = strcmp(ops{io}{2}, 'eq');
                    cols = 1; if ~is_eq, cols = cols_op; end
                    st = struct();
                    for ib = 1:3
                        bn = bands{ib}; coh = zeros(1, numel(cols));
                        for c = 1:numel(cols)
                            A1 = core.prep_image(H1{im}.(bn).(on)(:, cols(c)), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
                            A2 = core.prep_image(H2{im}.(bn).(on)(:, cols(c)), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
                            coh(c) = core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res));
                        end
                        st.(['coh_' bn]) = coh; st.(['coh_' bn '_mean']) = mean(coh);
                    end
                    outs{oidx}.(spn).(kn) = st;
                end
                c_w1  = outs{oidx}.(spn).([pref '_W1b']).coh_hf(1);
                c_w20 = outs{oidx}.(spn).([pref '_W1b20']).coh_hf(1);
                c_s20 = outs{oidx}.(spn).([pref '_UQWSym20']).coh_hf(1);
                d_tot = c_s20 - c_w1; d_cap = c_w20 - c_w1; d_bay = c_s20 - c_w20;
                outs{oidx}.stepped_marginal_hf_m06.([spn '_' gn]) = struct( ...
                    'W1b', c_w1, 'W1b20', c_w20, 'UQWSym20', c_s20, ...
                    'd_total', d_tot, 'd_s20_cap', d_cap, 'd_bayes_alpha05', d_bay, ...
                    'share_s20_pct', 100.0 * d_cap / sign_safe_denom(d_tot), ...
                    'share_bayes_pct', 100.0 * d_bay / sign_safe_denom(d_tot));
            end
        end
        clear H1 H2
    end
    clear iv_f
end
sh_in_nom = outs{1}; sh_sh_nom = outs{2}; sh_in_eff = outs{3}; sh_sh_eff = outs{4};
end

function d = sign_safe_denom(x)
if abs(x) < 1e-12, d = 1e-12; else, d = x; end
end

function mq = eval_land_multiq(q_grid, q0, p1_dir, pr_dir, weq, muv, s_eq_ref, f_run, P, z_in, cfg, lcfg, rm, wz_res, wx_res, wz_ovb, fm, f_hf, psdm_p, psdm_env, xg, s70, s20, core)
nf = numel(f_run); nin = P.nzi * P.nxi; nq = numel(q_grid); ms_q = q_grid / q0;
z_iv = zeros(nin, 1, 'single');
SP = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'iv_eb'); ivm = SP.iv_eb; clear SP
sw_defs = { ...
    {'R0_Eq',       'eq', 0,       0,    s70, false}, ...
    {'PH',          'ph', 0,       0,    s70, false}, ...
    {'IQ70',        'iq', 0,       0,    s70, false}, ...
    {'W1b',         'op', 0,       0,    s70, false}, ...
    {'W1b20',       'op', 0,       0,    s20, false}, ...
    {'UQW1b',       'op', cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',     'op', cfg.sig, 0.00, s20, false}, ...
    {'UQWRel025',   'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',      'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op', cfg.sig, 0.50, s20, true}};
nd = numel(sw_defs);
M_c = cell(1, nd); sp_c = cell(1, nd);
for id = 1:nd
    nc = 1 + (nq - 1) * ~strcmp(sw_defs{id}{2}, 'eq');
    M_c{id} = zeros(nin, nc, 'double'); sp_c{id} = zeros(nc, nf);
end
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2', 'J2_sb2');
    f = f_run(jf); wp = weq(jf);
    for id = 1:nd
        sd = sw_defs{id}; kd = sd{2};
        if strcmp(kd, 'eq')
            imf = wp * double(real(D.J0_sb2));
        else
            if strcmp(kd, 'ph'), ivv = Inf; elseif strcmp(kd, 'iq'), ivv = z_iv; else, ivv = ivm(:,jf); end
            imf = wp * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, muv, ivv, f, ms_q, sd{3}, sd{4}, lcfg.fref, xg, sd{5}, sd{6}));
        end
        M_c{id} = M_c{id} + imf;
        sp_c{id}(:, jf) = sqrt(mean(imf(rm, :).^2, 1))';
    end
end
clear ivm
mq = struct('Q_grid', q_grid, 'methods', struct());
for id = 1:nd
    kn = sw_defs{id}{1}; M = M_c{id}; spm = sp_c{id}; nc = size(M, 2);
    sl_v = zeros(1, nc); ghf_v = zeros(1, nc);
    for c = 1:nc
        sl_v(c)  = polyval_slope(f_run(fm), log(max(spm(c, fm), 1e-30)));
        ghf_v(c) = median(spm(c, f_hf) ./ max(s_eq_ref(f_hf), 1e-30));
    end
    sc = score_land_cols(M, P, z_in, cfg, wz_res, wx_res, wz_ovb, psdm_p, psdm_env, core);
    if nc == 1
        sl_v = repmat(sl_v, 1, nq); ghf_v = repmat(ghf_v, 1, nq);
        sm_v = repmat(sc.Smile_Frac, 1, nq); cen_v = repmat(sc.Res_Cen, 1, nq);
        el0_v = repmat(sc.PSDM_env_L0, 1, nq);
    else
        sm_v = sc.Smile_Frac; cen_v = sc.Res_Cen; el0_v = sc.PSDM_env_L0;
    end
    mq.methods.(kn) = struct('res_slope', sl_v, 'G_HF', ghf_v, 'Res_Cen', cen_v, 'Smile_Frac', sm_v, 'PSDM_env_L0', el0_v);
    M_c{id} = [];
end
end

function lab = eval_land_lap_ablation(q0, q_eff, p1_dir, mu_sb2, f_run, P, z_in, vmig_2d, cfg, lcfg, ...
    am, rm, wz_res, wx_res, wz_ovb, fm, f_hf, psdm_p, psdm_env, xg, s70, s20, core)
nf = numel(f_run); nin = P.nzi * P.nxi; nm = numel(lcfg.ms_base);
m1_idx = find(abs(lcfg.ms_base - 1.0) < 1e-9, 1);
Ia = zeros(nin, nf, 'single'); F1 = Ia; F3 = Ia; S_anc_L = zeros(1, nf);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'If1_sb2', 'If3_sb2');
    L3 = core.laplacian_norm_2d_batch([real(D.J0_sb2), D.If1_sb2, D.If3_sb2], vmig_2d, P.dx, f_run(jf));
    Ia(:,jf) = single(L3(:,1)); F1(:,jf) = single(L3(:,2)); F3(:,jf) = single(L3(:,3));
    S_anc_L(jf) = rms(L3(am, 1));
end
[iv1, iv3] = core.band_inv_snr_hann(Ia, F1, F3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
[iv_L, web_L, ~] = core.est_eb_v2(iv1, iv3, mu_sb2.n_eff, 1e-3);
psae_L = core.fit_psae_variants(f_run, S_anc_L, lcfg.psae_fit, lcfg.f_mid);
weq_L = psae_L.W_psae1;
clear Ia F1 F3 iv1 iv3

ops = { ...
    {'RAW_R0',   'raw', 0,       0,    s70}, ...
    {'R0_Eq',    'eq',  0,       0,    s70}, ...
    {'PH',       'ph',  0,       0,    s70}, ...
    {'W1b',      'op',  0,       0,    s70}, ...
    {'W1b20',    'op',  0,       0,    s20}, ...
    {'UQW1b',    'op',  cfg.sig, 0,    s70}, ...
    {'UQWSym20', 'op',  cfg.sig, 0.50, s20}};
no = numel(ops);
ms_cat = [lcfg.ms_base, lcfg.ms_base * (q_eff / q0)];
ML_c = cell(1, no); sp_c = cell(1, no);
for io = 1:no
    nc = 1 + (2*nm - 1) * ~ismember(ops{io}{2}, {'raw','eq'});
    ML_c{io} = zeros(nin, nc, 'double'); sp_c{io} = zeros(nc, nf);
end
for jf = 1:nf
    f = f_run(jf); wp = weq_L(jf);
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f', 'J0_sb2', 'J1_sb2', 'J2_sb2');
    for io = 1:no
        op = ops{io}; kd = op{2};
        if strcmp(kd, 'raw')
            raw_c = double(D.I_raw_f);
        elseif strcmp(kd, 'eq')
            raw_c = wp * double(real(D.J0_sb2));
        else
            if strcmp(kd, 'ph'), ivv = Inf; else, ivv = iv_L(:,jf); end
            raw_c = wp * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu_sb2.mu, ivv, f, ms_cat, op{3}, op{4}, lcfg.fref, xg, op{5}));
        end
        lf = core.laplacian_norm_2d_batch(raw_c, vmig_2d, P.dx, f);
        ML_c{io} = ML_c{io} + lf;
        sp_c{io}(:, jf) = sqrt(mean(lf(rm, :).^2, 1))';
    end
end
clear iv_L

lab = struct('med_w_EB_lap', double(median(web_L)), 'beta1_psae_lap', psae_L.beta1_raw, 'Qnom', struct(), 'Qeff', struct());
s_eq_L = sp_c{2}(1, :);
for qt = 1:2
    if qt == 1, qtag = 'Qnom'; else, qtag = 'Qeff'; end
    cols_op = (qt - 1) * nm + (1:nm);
    for io = 1:no
        kn = ops{io}{1}; kd = ops{io}{2};
        if ismember(kd, {'raw','eq'})
            M = ML_c{io}; sp1 = sp_c{io}(1, :);
        else
            M = ML_c{io}(:, cols_op); sp1 = sp_c{io}(cols_op(m1_idx), :);
        end
        sc = score_land_cols(M, P, z_in, cfg, wz_res, wx_res, wz_ovb, psdm_p, psdm_env, core);
        sc.res_slope = polyval_slope(f_run(fm), log(max(sp1(fm), 1e-30)));
        if ~strcmp(kd, 'raw'), sc.G_HF = median(sp1(f_hf) ./ max(s_eq_L(f_hf), 1e-30)); end
        lab.(qtag).(kn) = sc;
    end
end
end
