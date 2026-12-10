function run_viking_wc_prospective(mode, nthreads)
% R-WP4 (Part B): PROSPECTIVE Untouched Field Window Validation on Mobil AVO Viking Graben Line 12
% Window C (viking_wc: x in [1500, 7500] m, z in [0, 3400] m, dx=8.0 m, 8-35 Hz, df=0.25 Hz, 160 shots,
% fldr [6, 165], 1,200 m buffer gap to viking_w4, 10,750 m to viking_w5, ZERO shared shots/CDPs).
%
% FROZEN BEFORE READING ANY SEISMIC AMPLITUDE SAMPLES (see PRE_RUN_HASHES.txt).
% Uses identical depth windows, grid, frequency band, taper, mute, and SoftDSA_Bent_v2 (sb2) operator
% recipe as viking_w4 (run_p3_field_line.m), shifted laterally by -7,200 m to core [3100, 5900] m.
% Single geometry (sb2 only) to keep post-pass1a runtime under ~10 minutes.
%
% Modes: 'pass1a' | 'geom' | 'pass1b' | 'pass2' | 'all'
% Output: results/rev_b_viking_wc_prospective.json

if nargin < 1 || isempty(mode), mode = 'all'; end
if nargin < 2 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
addpath(here);
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
U    = p3_rev_utils();

cfg = core.default_cfg('field_obc');
cfg.z_mute_m = 400.0;
cfg.anc_z_m  = [900.0, 1500.0];
cfg.anc_x_m  = [3100.0, 5900.0]; % exact -7200 m lateral shift of viking_w4 [10300, 13100] m
cfg.res_z_m  = [2200.0, 3100.0]; % identical depth window to viking_w4
cfg.res_x_m  = [3100.0, 5900.0];
cfg.ovb_z_m  = [1500.0, 2200.0];

lcfg = struct('tag','viking_wc', 'q0',100.0, 'fref',25.0, 'z_rec_nom',8.0, 'smooth_m',40.0, ...
    'taper_lo',[8.0, 9.5], 'taper_hi',[33.5, 35.0], 'psae_fit',[10.0, 32.0], 'q_fit',[10.0, 34.0], ...
    'f_mid',21.5, 'band_mid',[14.0, 24.0], 'band_hf',[24.0, 34.0], 'ms_base',[0.6, 0.85, 1.0, 1.2, 1.4], ...
    'n_blk',8, 'chk',32, 'pad_step_m',100.0, 'q_bounds',[30.0, 600.0]);

base_dir = 'D:\tmp_uqrtm_p3_rev_20261209\viking_wc';
wf_dir   = fullfile(base_dir, 'wf_tmp');
p1_dir   = fullfile(base_dir, 'p1_moments');
pr_dir   = fullfile(base_dir, 'priors');
for dd = {wf_dir, p1_dir, pr_dir}
    if ~isfolder(dd{1}), mkdir(dd{1}); end
end

fprintf('=================================================================\n');
fprintf('PROSPECTIVE FIELD WINDOW [viking_wc] mode=%s threads=%d\n', mode, nthreads);
fprintf('=================================================================\n');
drawnow;

if strcmp(mode, 'pass1a') || strcmp(mode, 'all'), do_pass1a(base_dir, wf_dir, p1_dir, core, cfg, lcfg); end
if strcmp(mode, 'geom')   || strcmp(mode, 'all'), do_geom_sb2(base_dir, core, cfg, lcfg); end
if strcmp(mode, 'pass1b') || strcmp(mode, 'all'), do_pass1b_sb2(base_dir, wf_dir, p1_dir, core, cfg, lcfg); end
if strcmp(mode, 'pass2')  || strcmp(mode, 'all'), do_pass2_sb2(base_dir, p1_dir, pr_dir, res_dir, core, U, cfg, lcfg); end
end

function P = load_line(base_dir, lcfg, load_D)
M = jsondecode(fileread(fullfile(base_dir, 'meta.json')));
P.meta = M;
P.dx = double(M.dx); P.npml = double(M.npml);
P.nzi = double(M.nzi); P.nxi = double(M.nxi);
P.nz = double(M.nz); P.nx = double(M.nx);
P.x = double(M.xmin) + ((1:P.nx) - P.npml - 1) * P.dx;
P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
P.f = double(M.f(:)'); P.nshot = double(M.nshot); P.ntrace = double(M.ntrace);
P.shot_of = double(rdb(base_dir, 'shot_of.bin', 'int32'));
P.rec_ix  = double(rdb(base_dir, 'rec_ix.bin',  'int32'));
P.rec_iz  = double(rdb(base_dir, 'rec_iz.bin',  'int32'));
P.src_ix  = double(rdb(base_dir, 'src_ix.bin',  'int32'));
P.src_iz  = double(rdb(base_dir, 'src_iz.bin',  'int32'));
P.src_x   = P.x(P.src_ix);
v = rdb(base_dir, 'vp.bin', 'single');
P.vp = double(reshape(v, P.nx, P.nz).');
s = lcfg.smooth_m / P.dx; r = max(1, ceil(3 * s));
h = exp(-0.5 * ((-r:r) / s).^2); h = h / sum(h);
xp = [repmat(P.vp(1,:), r, 1); P.vp; repmat(P.vp(end,:), r, 1)];
xp = [repmat(xp(:,1), 1, r), xp, repmat(xp(:,end), 1, r)];
P.vmig = conv2(h, h, xp, 'valid');
P.vmig(P.vp < 1500.0) = P.vp(P.vp < 1500.0);
f = P.f; w = ones(size(f));
al = f < lcfg.taper_lo(2);
if any(al), w(al) = 0.5 * (1.0 - cos(pi * max(f(al) - lcfg.taper_lo(1), 0.0) / (lcfg.taper_lo(2) - lcfg.taper_lo(1)))); end
ah = f > lcfg.taper_hi(1);
if any(ah), w(ah) = 0.5 * (1.0 + cos(pi * min(f(ah) - lcfg.taper_hi(1), lcfg.taper_hi(2) - lcfg.taper_hi(1)) / (lcfg.taper_hi(2) - lcfg.taper_hi(1)))); end
P.W = w;
if load_D
    d = rdb(base_dir, 'D.bin', 'single');
    d = reshape(d, 2, numel(P.f), P.ntrace);
    P.D = single(squeeze(complex(d(1,:,:), d(2,:,:))).');
end
end

function v = rdb(dirp, fn, tp)
fid = fopen(fullfile(dirp, fn), 'r');
if fid < 0, error('Cannot open %s', fullfile(dirp, fn)); end
v = fread(fid, Inf, ['*' tp]); fclose(fid);
end

function do_pass1a(base_dir, wf_dir, p1_dir, core, cfg, lcfg)
P = load_line(base_dir, lcfg, false);
nf = numel(P.f);
if sum(arrayfun(@(j) isfile(fullfile(p1_dir, sprintf('f_%03d.mat', j))), 1:nf)) == nf && isfile(fullfile(base_dir, 'I_raw_all.mat'))
    fprintf('[viking_wc pass1a] Complete; skipping.\n'); return;
end
P = load_line(base_dir, lcfg, true);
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
fprintf('[viking_wc pass1a] %d/%d cached | grid=%dx%d | ns=%d | chk=%d\n', n_done, nf, P.nz, P.nx, ns, chk);
drawnow;
t_all = tic; n_ran = 0;
for jf = 1:nf
    wff = fullfile(wf_dir, sprintf('wf_%03d.bin', jf));
    irf = fullfile(iraw_dir, sprintf('ir_%03d.mat', jf));
    p1f = fullfile(p1_dir, sprintf('f_%03d.mat', jf));
    if (isfile(wff) || isfile(p1f)) && isfile(irf), continue; end
    f = P.f(jf);
    t0 = tic;
    [L, Uf, Pp, Qq, R] = lu(core.helm_op_visco(P.vmig, P.vmig, f, P));
    t_lu = toc(t0);
    w_src_fac = -P.W(jf) / P.dx^2;
    w2_fac = single((2 * pi * f)^2);
    inv_dx2 = 1.0 / P.dx^2;
    D_jf = P.D(:, jf); D_jf_b1 = D_jf .* sgn_b1;
    I_raw_f = zeros(nin, 1, 'single');
    tmp_wf = [wff '.tmp']; fwf = fopen(tmp_wf, 'w');
    tb0 = tic;
    for c0 = 1:chk:ns
        sh = c0:min(c0 + chk - 1, ns); nc_s = numel(sh);
        bs = zeros(N, nc_s); bs(sub2ind([N nc_s], isrc(sh), (1:nc_s)')) = w_src_fac;
        u_c = Qq * (Uf \ (L \ (Pp * (R \ bs))));
        Us_c = conj(single(u_c(lin, :))) * w2_fac; clear bs u_c
        tr_m = (P.shot_of >= sh(1)) & (P.shot_of <= sh(end));
        loc_col = sub2ind([N nc_s], irec(tr_m), P.shot_of(tr_m) - sh(1) + 1);
        br = zeros(N, nc_s); br(loc_col) = double(D_jf(tr_m));
        v_c = -(R \ (Pp' * (L' \ (Uf' \ (Qq' * br))))) * inv_dx2;
        V_c = single(v_c(lin, :)); clear br v_c
        bf = zeros(N, nc_s); bf(loc_col) = double(D_jf_b1(tr_m));
        vf_c = -(R \ (Pp' * (L' \ (Uf' \ (Qq' * bf))))) * inv_dx2;
        Vf1_c = single(vf_c(lin, :)); clear bf vf_c
        Cs_c = Us_c .* V_c; Cf1_c = real(Us_c .* Vf1_c); clear Us_c V_c Vf1_c
        I_raw_f = I_raw_f + real(sum(Cs_c, 2));
        fwrite(fwf, real(Cs_c), 'single'); fwrite(fwf, imag(Cs_c), 'single'); fwrite(fwf, Cf1_c, 'single');
        clear Cs_c Cf1_c
    end
    fclose(fwf); clear L Uf Pp Qq R
    t_bk = toc(tb0);
    movefile(tmp_wf, wff, 'f');
    tmp_ir = [irf '.tmp']; save(tmp_ir, 'I_raw_f', 'f', 't_lu', 't_bk', '-v6', '-mat'); movefile(tmp_ir, irf, 'f');
    n_ran = n_ran + 1;
    if jf == 1 || mod(jf, 5) == 0 || jf == nf
        rate = toc(t_all) / n_ran;
        fprintf('  [viking_wc pass1a] f_%03d/%03d (%.2f Hz) lu=%.1fs bk+io=%.1fs | avg=%.1fs/f | ETA=%.1f min\n', ...
            jf, nf, f, t_lu, t_bk, rate, (nf - jf) * rate / 60.0);
        drawnow;
    end
end
I_raw_sum = zeros(nin, 1, 'double'); t_lu_vec = zeros(1, nf); t_bk_vec = zeros(1, nf);
for jf = 1:nf
    S = load(fullfile(iraw_dir, sprintf('ir_%03d.mat', jf)), 'I_raw_f', 't_lu', 't_bk');
    I_raw_sum = I_raw_sum + double(S.I_raw_f); t_lu_vec(jf) = S.t_lu; t_bk_vec(jf) = S.t_bk;
end
ir_all = fullfile(base_dir, 'I_raw_all.mat');
tmpa = [ir_all '.tmp']; save(tmpa, 'I_raw_sum', 't_lu_vec', 't_bk_vec', 'chk', '-v6', '-mat'); movefile(tmpa, ir_all, 'f');
fprintf('[viking_wc pass1a] DONE in %.1f min.\n', toc(t_all)/60.0); drawnow;
end

function do_geom_sb2(base_dir, core, cfg, lcfg)
mu_file = fullfile(base_dir, 'mu_info.mat');
wb = fullfile(base_dir, 'w_sb2.bin'); tb = fullfile(base_dir, 'ts_sb2.bin');
if isfile(mu_file) && isfile(wb) && isfile(tb)
    fprintf('[viking_wc geom] Already complete.\n'); return;
end
t0 = tic;
P = load_line(base_dir, lcfg, false);
ns = P.nshot; z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
am = ((Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2))); am = am(:);
res_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2)); rm = res_mask(:);
om_z = ((Zin >= cfg.ovb_z_m(1) & Zin <= cfg.ovb_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2))); om_z = om_z(:);

rx = P.x(P.rec_ix); r_min = min(rx); r_max = max(rx); s_min = min(P.src_x); s_max = max(P.src_x);
pad_x_lo = []; pad_x_hi = [];
if r_min < s_min - 1.5 * P.dx
    pad_x_lo = r_min : lcfg.pad_step_m : (s_min - 0.5 * lcfg.pad_step_m);
    if isempty(pad_x_lo) || pad_x_lo(1) > r_min, pad_x_lo = [r_min, pad_x_lo]; end
end
if r_max > s_max + 1.5 * P.dx
    pad_x_hi = (s_max + 0.5 * lcfg.pad_step_m) : lcfg.pad_step_m : r_max;
    if isempty(pad_x_hi) || pad_x_hi(end) < r_max, pad_x_hi = [pad_x_hi, r_max]; end
end
pad_x = [pad_x_lo, pad_x_hi]; n_pad = numel(pad_x);
all_x = [pad_x(:)', P.src_x(:)'];
all_ix = min(max(round((all_x - P.x(1)) / P.dx) + 1, P.npml + 1), P.nx - P.npml);
iz_rec_pad = min(max(round((lcfg.z_rec_nom - P.z(1)) / P.dx) + 1, P.npml + 1), P.nz - P.npml);
all_iz = [repmat(iz_rec_pad, 1, n_pad), P.src_iz(:)'];
ns_tot = ns + n_pad;

s_mig = 1.0 ./ P.vmig; Qm = lcfg.q0 * ones(P.nz, P.nx); Qm(P.vp < 1500.0) = Inf;
F_T = zeros(P.nz, P.nx, ns_tot, 'single'); F_ts = F_T;
fprintf('[viking_wc geom] Factored eikonal F_T & F_ts (%d cols, n_pad=%d)...\n', ns_tot, n_pad); drawnow;
for k = 1:ns_tot
    F_T(:,:,k)  = single(core.eikonal_factored(s_mig, P.dx, all_iz(k), all_ix(k), 6));
    F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Qm, P.dx, all_iz(k), all_ix(k), 0.5, 6));
end
SR = load(fullfile(base_dir, 'I_raw_all.mat'), 'I_raw_sum');
R0_2d = core.prep_image(SR.I_raw_sum, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m); clear SR
[phi_eff, c_st, phi_raw] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
phi_soft = core.soft_dip_shrinkage(phi_raw, c_st, cfg.soft_phi0_deg);
dip_meta = struct('res_med_abs_phi_eff_deg', double(median(abs(rad2deg(phi_eff(res_mask))))), ...
    'res_p90_abs_phi_eff_deg', double(prctile(abs(rad2deg(phi_eff(res_mask))), 90)), ...
    'res_med_abs_phi_soft_deg', double(median(abs(rad2deg(phi_soft(res_mask))))), ...
    'res_med_coh', double(median(c_st(res_mask))), 'n_pad_rec_ext', n_pad);

[~, shot_ord] = sort(P.src_x(:)'); shot_ord = shot_ord(:)';
odd_mask = false(1, ns); odd_mask(shot_ord(1:2:ns)) = true;
even_mask = false(1, ns); even_mask(shot_ord(2:2:ns)) = true;
pair1_mask = false(1, ns); pair1_mask([shot_ord(1:4:ns), shot_ord(2:4:ns)]) = true;
pair2_mask = false(1, ns); pair2_mask([shot_ord(3:4:ns), shot_ord(4:4:ns)]) = true;

xr_lo_ext = [repmat(r_min, 1, n_pad), arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns)];
xr_hi_ext = [repmat(r_max, 1, n_pad), arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns)];
[w_ext, TS_ext, d_sb2] = core.build_dsa_bent_v2(P.vmig, P, P.z(all_iz), lcfg.z_rec_nom, all_x, xr_lo_ext, xr_hi_ext, phi_soft, c_st, F_T, F_ts, cfg);
w = w_ext(:, (n_pad+1):end); TS = TS_ext(:, (n_pad+1):end); clear w_ext TS_ext F_T F_ts

tanc_old = median(double(TS(am, :)), 'all');
tanc_new = core.weighted_median(TS(am, :), w(am, :), cfg.w_floor);
tres_wm  = core.weighted_median(TS(rm, :), w(rm, :), cfg.w_floor);
TS_rel   = max(TS - single(tanc_new), single(0.0)); clear TS
ne_fn = @(W) double(median(sum(double(W(rm,:)), 2).^2 ./ max(sum(double(W(rm,:)).^2, 2), 1e-12)));
st_g = struct( ...
    'mu', sum(w .* TS_rel, 2) ./ max(sum(w, 2), single(1e-12)), ...
    'mu_p1', sum(w(:, pair1_mask) .* TS_rel(:, pair1_mask), 2) ./ max(sum(w(:, pair1_mask), 2), single(1e-12)), ...
    'mu_p2', sum(w(:, pair2_mask) .* TS_rel(:, pair2_mask), 2) ./ max(sum(w(:, pair2_mask), 2), single(1e-12)), ...
    'mu_odd', sum(w(:, odd_mask) .* TS_rel(:, odd_mask), 2) ./ max(sum(w(:, odd_mask), 2), single(1e-12)), ...
    'mu_even', sum(w(:, even_mask) .* TS_rel(:, even_mask), 2) ./ max(sum(w(:, even_mask), 2), single(1e-12)), ...
    'n_eff', ne_fn(w), 'n_eff_p1', ne_fn(w(:, pair1_mask)), 'n_eff_p2', ne_fn(w(:, pair2_mask)), ...
    'n_eff_odd', ne_fn(w(:, odd_mask)), 'n_eff_even', ne_fn(w(:, even_mask)), ...
    'tanc_old_unw_ms', double(tanc_old*1e3), 'tanc_new_wmed_ms', double(tanc_new*1e3), ...
    'tres_wmed_ms', double(tres_wm*1e3), 'dt_res_new_ms', double((tres_wm - tanc_new)*1e3), ...
    'ovb_clip_frac', double(mean(TS_rel(om_z, :) <= 0.0, 'all')), ...
    'res_clip_frac', double(mean(TS_rel(rm, :) <= 0.0, 'all')), ...
    'max_ts', double(max(TS_rel(:))), ...
    'turned_ray_res_frac', double(mean(d_sb2.turned(rm, (n_pad+1):end), 'all')));
clear d_sb2
mu_info = struct('sb2', st_g);
fid = fopen([wb '.tmp'], 'w'); fwrite(fid, w, 'single'); fclose(fid); movefile([wb '.tmp'], wb, 'f');
fid = fopen([tb '.tmp'], 'w'); fwrite(fid, TS_rel, 'single'); fclose(fid); movefile([tb '.tmp'], tb, 'f');
clear w TS_rel
tmpf = [mu_file '.tmp'];
save(tmpf, 'mu_info', 'dip_meta', 'odd_mask', 'even_mask', 'pair1_mask', 'pair2_mask', '-v7.3', '-mat');
movefile(tmpf, mu_file, 'f');
fprintf('[viking_wc geom] DONE in %.1f min | n_eff=%.1f | dt_res=%.3f ms | ovb_clip=%.6f\n', toc(t0)/60, st_g.n_eff, st_g.dt_res_new_ms, st_g.ovb_clip_frac);
drawnow;
end

function do_pass1b_sb2(base_dir, wf_dir, p1_dir, core, cfg, lcfg)
P = load_line(base_dir, lcfg, false);
nf = numel(P.f); ns = P.nshot; nin = P.nzi * P.nxi; chk = lcfg.chk;
if sum(arrayfun(@(j) isfile(fullfile(p1_dir, sprintf('f_%03d.mat', j))), 1:nf)) == nf
    cleanup_wf(wf_dir, p1_dir, nf); return;
end
SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info', 'odd_mask', 'even_mask', 'pair1_mask', 'pair2_mask');
mu = SM.mu_info.sb2; om_all = SM.odd_mask; em_all = SM.even_mask; p1_all = SM.pair1_mask; p2_all = SM.pair2_mask; clear SM
[~, sgn_b300] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b300 = single(sgn_b300(:).');
iraw_dir = fullfile(base_dir, 'iraw_f');
t0 = tic;
for jf = 1:nf
    p1f = fullfile(p1_dir, sprintf('f_%03d.mat', jf));
    if isfile(p1f), continue; end
    SR = load(fullfile(iraw_dir, sprintf('ir_%03d.mat', jf)), 'I_raw_f');
    S = struct('f', P.f(jf), 'I_raw_f', SR.I_raw_f, ...
        'J0_sb2', complex(zeros(nin,1,'single')), 'J1_sb2', complex(zeros(nin,1,'single')), 'J2_sb2', complex(zeros(nin,1,'single')), ...
        'If1_sb2', zeros(nin,1,'single'), 'If3_sb2', zeros(nin,1,'single'));
    for suf = {'p1','p2','o','e'}
        sf = suf{1};
        S.(['J0' sf '_sb2']) = complex(zeros(nin,1,'single')); S.(['J1' sf '_sb2']) = complex(zeros(nin,1,'single'));
        S.(['If1' sf '_sb2']) = zeros(nin,1,'single'); S.(['If3' sf '_sb2']) = zeros(nin,1,'single');
    end
    fw = fopen(fullfile(base_dir, 'w_sb2.bin'), 'r');
    ft = fopen(fullfile(base_dir, 'ts_sb2.bin'), 'r');
    fwf = fopen(fullfile(wf_dir, sprintf('wf_%03d.bin', jf)), 'r');
    for c0 = 1:chk:ns
        sh = c0:min(c0 + chk - 1, ns); nc_s = numel(sh);
        cr = fread(fwf, [nin, nc_s], '*single'); ci = fread(fwf, [nin, nc_s], '*single'); cf1 = fread(fwf, [nin, nc_s], '*single');
        wc_w = fread(fw, [nin, nc_s], '*single'); ts_c = fread(ft, [nin, nc_s], '*single');
        wc = wc_w .* complex(cr, ci); clear cr ci
        dtf = ts_c - mu.mu; s3c = sgn_b300(sh);
        S.J0_sb2 = S.J0_sb2 + sum(wc, 2);
        S.J1_sb2 = S.J1_sb2 + sum(dtf .* wc, 2);
        S.J2_sb2 = S.J2_sb2 + sum((dtf .* dtf) .* wc, 2);
        wf1 = wc_w .* cf1; wf3 = real(wc) .* s3c; clear wc_w cf1 dtf
        S.If1_sb2 = S.If1_sb2 + sum(wf1, 2); S.If3_sb2 = S.If3_sb2 + sum(wf3, 2);
        for spec = {{'p1',p1_all(sh),mu.mu_p1}, {'p2',p2_all(sh),mu.mu_p2}, {'o',om_all(sh),mu.mu_odd}, {'e',em_all(sh),mu.mu_even}}
            sf = spec{1}{1}; mk = spec{1}{2}; mref = spec{1}{3};
            if any(mk)
                S.(['J0' sf '_sb2']) = S.(['J0' sf '_sb2']) + sum(wc(:, mk), 2);
                S.(['J1' sf '_sb2']) = S.(['J1' sf '_sb2']) + sum((ts_c(:, mk) - mref) .* wc(:, mk), 2);
                S.(['If1' sf '_sb2']) = S.(['If1' sf '_sb2']) + sum(wf1(:, mk), 2);
                S.(['If3' sf '_sb2']) = S.(['If3' sf '_sb2']) + sum(wf3(:, mk), 2);
            end
        end
        clear wc ts_c wf1 wf3
    end
    fclose(fw); fclose(ft); fclose(fwf);
    tmpp = [p1f '.tmp']; save(tmpp, '-struct', 'S', '-v6', '-mat'); movefile(tmpp, p1f, 'f');
    if jf == 1 || mod(jf, 25) == 0 || jf == nf
        fprintf('  [viking_wc pass1b] f_%03d/%03d (%.1f min)\n', jf, nf, toc(t0)/60); drawnow;
    end
end
cleanup_wf(wf_dir, p1_dir, nf);
fprintf('[viking_wc pass1b] DONE in %.1f min.\n', toc(t0)/60); drawnow;
end

function cleanup_wf(wf_dir, p1_dir, nf)
for j = 1:nf
    d = dir(fullfile(p1_dir, sprintf('f_%03d.mat', j)));
    if isempty(d) || d.bytes < 1000, return; end
end
fl = dir(fullfile(wf_dir, 'wf_*.bin'));
for k = 1:numel(fl), delete(fullfile(wf_dir, fl(k).name)); end
if ~isempty(fl), fprintf('[viking_wc] Cleaned %d temp wf_*.bin files (%.2f GB freed).\n', numel(fl), sum([fl.bytes])/1e9); end
end

function do_pass2_sb2(base_dir, p1_dir, pr_dir, res_dir, core, U, cfg, lcfg)
t0 = tic;
P = load_line(base_dir, lcfg, false);
f_run = P.f; nf = numel(f_run); nin = P.nzi * P.nxi; q0 = lcfg.q0;
z_in = P.z(P.in{1}); x_in = P.x(P.in{2}); [Zin, Xin] = ndgrid(z_in, x_in);
am = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
rm = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
wz_res = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_ovb = find(z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
fm = (f_run >= lcfg.q_fit(1) - 1e-9) & (f_run <= lcfg.q_fit(2) + 1e-9);
f_hf = (f_run >= lcfg.band_hf(1) - 1e-9) & (f_run <= lcfg.band_hf(2) + 1e-9);
s70 = single(core.gain_s_exact(70)); s20 = single(core.gain_s_exact(20));

SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info', 'dip_meta');
mu = SM.mu_info.sb2; dip_meta = SM.dip_meta; clear SM
SR = load(fullfile(base_dir, 'I_raw_all.mat'), 't_lu_vec', 't_bk_vec');
timing_p1a = struct('sum_lu_s', sum(SR.t_lu_vec), 'sum_bk_io_s', sum(SR.t_bk_vec), 'mean_s_per_freq', mean(SR.t_lu_vec + SR.t_bk_vec)); clear SR
dt_sb2 = double(mu.dt_res_new_ms) * 1e-3;
xg = single(linspace(0, 1.05 * double(mu.max_ts) / (0.45 * 30.0 / q0) + 1e-6, 1601));

% Full + 4 independent half priors
psae_map = struct(); web_meta = struct();
for spec = {{'',mu.n_eff,'full'}, {'p1',mu.n_eff_p1,'p1'}, {'p2',mu.n_eff_p2,'p2'}, {'o',mu.n_eff_odd,'o'}, {'e',mu.n_eff_even,'e'}}
    sf = spec{1}{1}; ne = spec{1}{2}; tag = spec{1}{3};
    Ia = zeros(nin, nf, 'single'); F1 = Ia; F3 = Ia; sa = zeros(1, nf);
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), ['J0' sf '_sb2'], ['If1' sf '_sb2'], ['If3' sf '_sb2']);
        Ir = real(D.(['J0' sf '_sb2'])); Ia(:,jf) = Ir; F1(:,jf) = D.(['If1' sf '_sb2']); F3(:,jf) = D.(['If3' sf '_sb2']);
        sa(jf) = sqrt(mean(double(Ir(am(:))).^2));
    end
    [iv1, iv3] = core.band_inv_snr_hann(Ia, F1, F3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [iv_eb, w_eb] = core.est_eb_v2(iv1, iv3, ne, 1e-3);
    psae = core.fit_psae_variants(f_run, sa, lcfg.psae_fit, lcfg.f_mid);
    save(fullfile(pr_dir, ['pr_sb2_' tag '.mat']), 'iv_eb', 'w_eb', 'psae', 'sa', '-v6', '-mat');
    psae_map.(tag) = psae; web_meta.(tag) = struct('med', double(median(w_eb)), 'mean', double(mean(w_eb)));
    clear iv1 iv3 iv_eb
    if strcmp(tag, 'full'), Ia_f = Ia; F1_f = F1; F3_f = F3; else, clear Ia F1 F3; end
end

% 8-block raw spectra & PROSPECTIVE ID-Rule v1.0 evaluation (zero peeking!)
B = lcfg.n_blk; x_edges = linspace(cfg.res_x_m(1), cfg.res_x_m(2), B + 1);
in_anc_z = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2));
in_res_z = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2));
core_x_2d = (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_lin = cell(1, B); res_lin = cell(1, B); blk_col = cell(1, B);
s_anc_blk = zeros(B, nf); s_res_blk = zeros(B, nf);
for ib = 1:B
    if ib < B, bx = (Xin >= x_edges(ib) & Xin < x_edges(ib+1)); else, bx = (Xin >= x_edges(ib) & Xin <= x_edges(ib+1)); end
    blk_col{ib} = bx; anc_lin{ib} = find(in_anc_z & bx); res_lin{ib} = find(in_res_z & bx);
    s_anc_blk(ib, :) = sqrt(mean(double(Ia_f(anc_lin{ib}, :)).^2, 1));
    s_res_blk(ib, :) = sqrt(mean(double(Ia_f(res_lin{ib}, :)).^2, 1));
end
[full_est, full_dec, ~, s_res_eq_full] = U.eval_id_rule_from_blocks( ...
    f_run, s_anc_blk, s_res_blk, dt_sb2, q0, lcfg.psae_fit, lcfg.f_mid, lcfg.q_fit, lcfg.q_bounds, true);
[~, full_dec_fixpsae] = U.eval_id_rule_from_blocks( ...
    f_run, s_anc_blk, s_res_blk, dt_sb2, q0, lcfg.psae_fit, lcfg.f_mid, lcfg.q_fit, lcfg.q_bounds, false);

% Per-block individual unclamped 1000/Q
blk_invq = zeros(1, B); blk_beta = zeros(1, B); blk_r2 = zeros(1, B); blk_hit = false(1, B);
we_f = double(psae_map.full.W_psae1);
for ib = 1:B
    ei = U.unclamped_invq_ols_huber(f_run, we_f .* s_res_blk(ib, :), dt_sb2, q0, lcfg.q_fit, lcfg.q_bounds);
    blk_invq(ib) = ei.invq1000_ols; blk_beta(ib) = ei.beta_ols; blk_r2(ib) = ei.r2_ols; blk_hit(ib) = ei.hit_bound;
end

% Diagnostic post-spec sub-band [18, 34] Hz (matching W4/W5 report diagnostic, NOT used by ID-Rule v1.0!)
diag_18_34 = U.unclamped_invq_ols_huber(f_run, we_f .* sqrt(mean(s_res_blk.^2, 1)), dt_sb2, q0, [18.0, 34.0], lcfg.q_bounds);

fprintf('*** [PROSPECTIVE viking_wc] 1000/Q=%+.3f (R2=%.4f, beta=%+.5f, Huber=%+.5f) | JK=%+.3f+/-%.3f CI=[%+.3f,%+.3f] | NW4 CI=[%+.3f,%+.3f] -> ID-Rule v1.0 = %s (Q_use=%.1f) | v1b = %s ***\n', ...
    full_est.invq1000_ols, full_est.r2_ols, full_est.beta_ols, full_est.beta_huber, ...
    full_dec.jk_invq1000_mean, full_dec.jk_invq1000_se, full_dec.jk_invq1000_ci95(1), full_dec.jk_invq1000_ci95(2), ...
    full_est.invq1000_ci95_nw4(1), full_est.invq1000_ci95_nw4(2), full_dec.status, full_dec.Q_use_v1, string(full_dec.identifiable_v1b_nw4));
drawnow;

% Strict fold-internal 8-block spatial CV (with & without ID-Rule v1.0 / v1.0b / EB-Shrink + sigma_hat_se / sigma_hat_pred)
iv_te = cell(1, B); we_tr = zeros(B, nf);
fold_est = cell(1, B); fold_dec = cell(1, B);
for ib = 1:B
    tr = [1:(ib-1), (ib+1):B];
    [fe, fd, wpt] = U.eval_id_rule_from_blocks(f_run, s_anc_blk(tr,:), s_res_blk(tr,:), dt_sb2, q0, lcfg.psae_fit, lcfg.f_mid, lcfg.q_fit, lcfg.q_bounds, true);
    fold_est{ib} = fe; fold_dec{ib} = fd; we_tr(ib, :) = wpt;
    mt = blk_col{ib}; mtr = core_x_2d & (~mt);
    [i1r, i3r] = U.band_inv_snr_hann_masked(Ia_f, F1_f, F3_f, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3, mtr);
    [i1e, i3e] = U.band_inv_snr_hann_masked(Ia_f, F1_f, F3_f, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3, mt);
    [iv_te{ib}, ~] = U.est_eb_v2_train_apply(i1r, i3r, find(mtr), i1e, i3e, res_lin{ib}, double(mu.n_eff), 1e-3);
    clear i1r i3r i1e i3e
end
clear Ia_f F1_f F3_f

cv_ops = { ...
    {'W1b20',          0.0,     0.00, s20, false, 'fixed'}, ...
    {'UQW1b20',        cfg.sig, 0.00, s20, false, 'fixed'}, ...
    {'UQW1b20_MU',     cfg.sig, 0.00, s20, true,  'fixed'}, ...
    {'UQW1b20_hatSE',  0.0,     0.00, s20, false, 'se'},    ...
    {'UQW1b20_hatPR',  0.0,     0.00, s20, false, 'pred'},  ...
    {'UQWSym20',       cfg.sig, 0.50, s20, false, 'fixed'}, ...
    {'UQWSym20_MU',    cfg.sig, 0.50, s20, true,  'fixed'}, ...
    {'UQWSym20_hatSE', 0.0,     0.50, s20, false, 'se'},    ...
    {'UQWSym20_hatPR', 0.0,     0.50, s20, false, 'pred'},  ...
    {'UQWSym20MU_hatPR',0.0,    0.50, s20, true,  'pred'}};
sp_eq_b = zeros(B, nf);
modes_cv = {'ungated_clamped', 'id_rule_v1', 'id_rule_v1b_nw4', 'eb_shrink'};
sp_cv = struct();
for im = 1:4
    for io = 1:numel(cv_ops), sp_cv.(modes_cv{im}).(cv_ops{io}{1}) = zeros(B, nf); end
end
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2', 'J2_sb2');
    f = f_run(jf);
    for ib = 1:B
        bm = res_lin{ib}; j0 = D.J0_sb2(bm); j1 = D.J1_sb2(bm); j2 = D.J2_sb2(bm);
        mub = mu.mu(bm); ivb = iv_te{ib}(:, jf); wp = we_tr(ib, jf);
        eq_r = wp * sqrt(mean(double(real(j0)).^2));
        sp_eq_b(ib, jf) = eq_r;
        fd = fold_dec{ib};
        q_list = [fold_est{ib}.Q_clamped, fd.Q_use_v1, fd.Q_use_v1b, fd.Q_eb_shrink];
        for io = 1:numel(cv_ops)
            op = cv_ops{io}; on = op{1};
            if strcmp(op{6}, 'fixed'), sg = op{2};
            elseif strcmp(op{6}, 'se'), sg = fd.sig_hat_se;
            else, sg = fd.sig_hat_pred; end
            for im = 1:4
                qv = q_list(im);
                if isinf(qv)
                    sp_cv.(modes_cv{im}).(on)(ib, jf) = eq_r;
                else
                    vv = core.eval_3moment_rel(j0, j1, j2, mub, ivb, f, qv / q0, sg, op{3}, lcfg.fref, xg, op{4}, op{5});
                    sp_cv.(modes_cv{im}).(on)(ib, jf) = wp * sqrt(mean(double(vv).^2));
                end
            end
        end
    end
end
clear iv_te

sl_eq_b = arrayfun(@(ib) U.polyval_slope(f_run(fm), log(max(sp_eq_b(ib, fm), 1e-30))), 1:B);
cv_summary = struct('R0_Eq', struct('slopes', sl_eq_b, 'mean_signed', mean(sl_eq_b), 'mean_abs', mean(abs(sl_eq_b))));
for im = 1:4
    mn = modes_cv{im}; st_m = struct();
    for io = 1:numel(cv_ops)
        on = cv_ops{io}{1}; sp = sp_cv.(mn).(on);
        sl = arrayfun(@(ib) U.polyval_slope(f_run(fm), log(max(sp(ib, fm), 1e-30))), 1:B);
        gh = arrayfun(@(ib) median(sp(ib, f_hf) ./ max(sp_eq_b(ib, f_hf), 1e-30)), 1:B);
        sm = U.slope_metrics_blocks(sl_eq_b, sl); sm.G_HF_mean = mean(gh);
        st_m.(on) = sm;
    end
    cv_summary.(mn) = st_m;
end

% Full-window operator suites (m_rel = 1.0) + independent/shared paired split-half HF at m=0.6 & m=1.0
SPf = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'iv_eb'); iv_f = SPf.iv_eb; clear SPf
SP1 = load(fullfile(pr_dir, 'pr_sb2_p1.mat'), 'iv_eb'); iv_1 = SP1.iv_eb; we_1 = double(psae_map.p1.W_psae1); clear SP1
SP2 = load(fullfile(pr_dir, 'pr_sb2_p2.mat'), 'iv_eb'); iv_2 = SP2.iv_eb; we_2 = double(psae_map.p2.W_psae1); clear SP2
ops_suite = { ...
    {'RAW_R0','raw',0,0,s70,false}, {'R0_Eq','eq',0,0,s70,false}, {'PH','ph',0,0,s70,false}, {'IQ70','iq',0,0,s70,false}, ...
    {'W1b','op',0,0,s70,false}, {'W1b20','op',0,0,s20,false}, ...
    {'UQW1b','op',cfg.sig,0,s70,false}, {'UQW1b20','op',cfg.sig,0,s20,false}, {'UQW1b20_MU','op',cfg.sig,0,s20,true}, ...
    {'UQWSym','op',cfg.sig,0.50,s70,false}, {'UQWSym20','op',cfg.sig,0.50,s20,false}, {'UQWSym20_MU','op',cfg.sig,0.50,s20,true}};
q_cases = { ...
    {'id_rule_v1_gated', full_dec.Q_use_v1}, ...
    {'eb_shrink',        full_dec.Q_eb_shrink}, ...
    {'ungated_clamped',  full_est.Q_clamped}, ...
    {'Q_nom_100',        100.0}};
suites = struct();
z_iv = zeros(nin, 1, 'single'); rml = find(rm(:));
for iqc = 1:numel(q_cases)
    qcn = q_cases{iqc}{1}; qv = q_cases{iqc}{2};
    ms_ev = [0.6, 1.0] * (qv / q0);
    is_inf = isinf(qv);
    st_q = struct('Q_applied', qv, 'is_zero_comp_fallback', is_inf, 'ops', struct());
    If = struct(); spm = struct(); H1i = struct(); H2i = struct(); H1s = struct(); H2s = struct();
    for io = 1:numel(ops_suite)
        on = ops_suite{io}{1};
        If.(on) = zeros(nin, 2, 'single'); spm.(on) = zeros(2, nf);
        H1i.(on) = zeros(nin, 2, 'single'); H2i.(on) = zeros(nin, 2, 'single');
        H1s.(on) = zeros(nin, 2, 'single'); H2s.(on) = zeros(nin, 2, 'single');
    end
    for jf = 1:nf
        f = f_run(jf); ihf = f_hf(jf);
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f','J0_sb2','J1_sb2','J2_sb2','J0p1_sb2','J1p1_sb2','J0p2_sb2','J1p2_sb2');
        for io = 1:numel(ops_suite)
            op = ops_suite{io}; on = op{1}; kd = op{2};
            if strcmp(kd, 'raw')
                vf = repmat(D.I_raw_f, 1, 2);
            elseif strcmp(kd, 'eq') || is_inf
                vf = single(we_f(jf)) * repmat(real(D.J0_sb2), 1, 2);
            else
                if strcmp(kd, 'ph'), u = Inf; elseif strcmp(kd, 'iq'), u = z_iv; else, u = iv_f(:, jf); end
                vf = single(we_f(jf)) * core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu.mu, u, f, ms_ev, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6});
            end
            If.(on) = If.(on) + vf;
            spm.(on)(:, jf) = sqrt(mean(double(vf(rml, :)).^2, 1))';
            if ihf && ~strcmp(kd, 'raw')
                if strcmp(kd, 'eq') || is_inf
                    u1i = single(we_1(jf)) * repmat(real(D.J0p1_sb2), 1, 2);
                    u2i = single(we_2(jf)) * repmat(real(D.J0p2_sb2), 1, 2);
                    u1s = single(we_f(jf)) * repmat(real(D.J0p1_sb2), 1, 2);
                    u2s = single(we_f(jf)) * repmat(real(D.J0p2_sb2), 1, 2);
                else
                    if strcmp(kd, 'ph'), a1=Inf; a2=Inf; af=Inf;
                    elseif strcmp(kd, 'iq'), a1=z_iv; a2=z_iv; af=z_iv;
                    else, a1=iv_1(:,jf); a2=iv_2(:,jf); af=iv_f(:,jf); end
                    u1i = single(we_1(jf)) * core.eval_2moment_rel(D.J0p1_sb2, D.J1p1_sb2, mu.mu_p1, a1, f, ms_ev, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6});
                    u2i = single(we_2(jf)) * core.eval_2moment_rel(D.J0p2_sb2, D.J1p2_sb2, mu.mu_p2, a2, f, ms_ev, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6});
                    u1s = single(we_f(jf)) * core.eval_2moment_rel(D.J0p1_sb2, D.J1p1_sb2, mu.mu_p1, af, f, ms_ev, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6});
                    u2s = single(we_f(jf)) * core.eval_2moment_rel(D.J0p2_sb2, D.J1p2_sb2, mu.mu_p2, af, f, ms_ev, op{3}, op{4}, lcfg.fref, xg, op{5}, op{6});
                end
                H1i.(on) = H1i.(on) + u1i; H2i.(on) = H2i.(on) + u2i;
                H1s.(on) = H1s.(on) + u1s; H2s.(on) = H2s.(on) + u2s;
            end
        end
    end
    seq_ref = spm.R0_Eq(2, :);
    for io = 1:numel(ops_suite)
        on = ops_suite{io}{1}; kd = ops_suite{io}{2};
        Af06 = core.prep_image(If.(on)(:, 1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        Af10 = core.prep_image(If.(on)(:, 2), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        [~, cen10] = core.res_band(Af10(wz_res, wx_res), P.dx, 256);
        sm10 = core.steep_smile_frac(Af10(wz_ovb, wx_res), P.dx, 25.0, 3.0, 25.0);
        ci06 = NaN; ci10 = NaN; cs06 = NaN; cs10 = NaN;
        if ~strcmp(kd, 'raw')
            A1 = core.prep_image(H1i.(on)(:,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            A2 = core.prep_image(H2i.(on)(:,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            ci06 = core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res));
            A1 = core.prep_image(H1i.(on)(:,2), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            A2 = core.prep_image(H2i.(on)(:,2), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            ci10 = core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res));
            A1 = core.prep_image(H1s.(on)(:,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            A2 = core.prep_image(H2s.(on)(:,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            cs06 = core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res));
            A1 = core.prep_image(H1s.(on)(:,2), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            A2 = core.prep_image(H2s.(on)(:,2), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            cs10 = core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res));
        end
        [~, cen06] = core.res_band(Af06(wz_res, wx_res), P.dx, 256);
        st_q.ops.(on) = struct( ...
            'G_HF_m06', median(spm.(on)(1, f_hf) ./ max(seq_ref(f_hf), 1e-30)), ...
            'G_HF_m10', median(spm.(on)(2, f_hf) ./ max(seq_ref(f_hf), 1e-30)), ...
            'res_slope_m06', U.polyval_slope(f_run(fm), log(max(spm.(on)(1, fm), 1e-30))), ...
            'res_slope_m10', U.polyval_slope(f_run(fm), log(max(spm.(on)(2, fm), 1e-30))), ...
            'Res_Cen_m06', cen06, 'Res_Cen_m10', cen10, 'Smile_Frac_m10', sm10, ...
            'coh_hf_indep_paired_m06', ci06, 'coh_hf_indep_paired_m10', ci10, ...
            'coh_hf_shared_paired_m06', cs06, 'coh_hf_shared_paired_m10', cs10);
    end
    suites.(qcn) = st_q;
end
clear iv_f iv_1 iv_2

% Mechanical check REV_G1 & REV_G2 (pre-registered in PLAN_ZH.md Section 3)
rev_g1 = (P.meta.ppw_water_fmax >= 5.25) && (mu.ovb_clip_frac <= 1e-4 + 1e-12);
ma_eq  = cv_summary.R0_Eq.mean_abs;
ma_sym = cv_summary.id_rule_v1.UQWSym20.mean_abs;
ma_w20 = cv_summary.id_rule_v1.W1b20.mean_abs;
rev_g2 = (ma_sym <= ma_eq + 1e-4) && (ma_w20 <= ma_eq + 1e-4);

folds_c = struct('blk_idx', 1:B, ...
    'train_invq1000_ols', cellfun(@(s) s.invq1000_ols, fold_est), ...
    'train_Q_clamped', cellfun(@(s) s.Q_clamped, fold_est), ...
    'train_id_v1', cellfun(@(s) s.identifiable_v1, fold_dec), ...
    'train_id_v1b_nw4', cellfun(@(s) s.identifiable_v1b_nw4, fold_dec), ...
    'train_Q_use_v1', cellfun(@(s) s.Q_use_v1, fold_dec), ...
    'train_Q_eb_shrink', cellfun(@(s) s.Q_eb_shrink, fold_dec), ...
    'train_sig_hat_se', cellfun(@(s) s.sig_hat_se, fold_dec), ...
    'train_sig_hat_pred', cellfun(@(s) s.sig_hat_pred, fold_dec));

out = struct( ...
    'experiment', 'uq_rtm_p3_rev_20261209_part_b_viking_wc_prospective', ...
    'status_label', 'PRE_REGISTERED_PROSPECTIVE_SAME_LINE_FIELD_TEST', ...
    'scope_boundary', 'Same towed-streamer survey (Mobil AVO Viking Graben Line 12), spatially disjoint (+1,200 m gap to W4, +10,750 m to W5, 0 shared shots/CDPs), no logged well inside window.', ...
    'meta', rmfield(P.meta, 'fldr'), ...
    'windows', struct('anc_z', cfg.anc_z_m, 'anc_x', cfg.anc_x_m, 'ovb_z', cfg.ovb_z_m, 'res_z', cfg.res_z_m, 'res_x', cfg.res_x_m, 'z_mute', cfg.z_mute_m), ...
    'dip_meta', dip_meta, 'geom_sb2', rmfield(mu, {'mu','mu_p1','mu_p2','mu_odd','mu_even'}), ...
    'web_meta', web_meta, 'psae_full_beta_anc', psae_map.full.beta1_raw, ...
    'timing_pass1a', timing_p1a, ...
    'full_window_unclamped', full_est, ...
    'full_window_id_rule_v1_strict_jk_psae', full_dec, ...
    'full_window_id_rule_v1_fixed_jk_psae', full_dec_fixpsae, ...
    's_res_eq_full', s_res_eq_full, ...
    'per_block_indiv_unclamped', struct('x_edges_m', x_edges, 'invq1000', blk_invq, 'beta', blk_beta, 'r2', blk_r2, 'hit_bound', blk_hit), ...
    'diag_subband_18_34hz_unclamped', diag_18_34, ...
    'folds', folds_c, ...
    'strict_8block_cv', cv_summary, ...
    'suites', suites, ...
    'prereg_checks', struct('REV_G1_numeric_quality', rev_g1, 'REV_G2_id_v1_cv_safety', rev_g2, ...
        'cv_mean_abs_eq', ma_eq, 'cv_mean_abs_idv1_Sym20', ma_sym, 'cv_mean_abs_idv1_W1b20', ma_w20, ...
        'cv_mean_abs_ungated_Sym20', cv_summary.ungated_clamped.UQWSym20.mean_abs, ...
        'cv_mean_abs_ungated_W1b20', cv_summary.ungated_clamped.W1b20.mean_abs), ...
    'elapsed_pass2_s', toc(t0));

fn_out = fullfile(res_dir, 'rev_b_viking_wc_prospective.json');
U.write_json_atomic(fn_out, out);
fprintf('[viking_wc pass2] DONE in %.1f min | Saved %s | REV_G1=%d REV_G2=%d\n', toc(t0)/60, fn_out, rev_g1, rev_g2);
drawnow;
end
