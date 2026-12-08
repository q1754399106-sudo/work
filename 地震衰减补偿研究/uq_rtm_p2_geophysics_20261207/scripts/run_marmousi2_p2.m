function run_marmousi2_p2(mode, mnames, n_seeds, nthreads)
% WP-4: Official AGL/SEG Marmousi-II Independent 8th-Order 4-SLS GSLS-FD Benchmark
%   Model source: Martin, Wiley, & Marfurt (2006), The Leading Edge, 25(2), 156-161,
%                 doi:10.1190/1.2172306 (CC BY 4.0 license; see D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2\LICENSE).
%   Window: central fault/anticline core x in [7000, 11800) m, z in [0, 3000) m at dx=12.5 m
%           (240 x 384 interior + 20 PML = 280 x 424), 88 shots at dx_s=50 m (Nyquist angle 38.7 deg
%           at 24 Hz > surf_max=35 deg), twin low-Q gas chimneys (Q_min=18) over velocity-correlated
%           background Q_bg (65..140), quantized to 8 discrete 4-SLS levels (Inf in 450 m water layer).
%   Forward time step: dt=0.001 s, nt=3200 (3.2 s > ~2.5 s two-way -> ZERO time wraparound),
%           nfft=3200 -> df=0.3125 Hz, freqs = 4.375:0.3125:24.0625 Hz (64 exact FFT bins),
%           with EXACT viscoacoustic background subtraction r_vi = fd(M_vi) - fd(M_bg(Q_true)) (fixes M5c!).
%
%   Usage:
%     run_marmousi2_p2('gen_fd')
%     run_marmousi2_p2('run')
%     run_marmousi2_p2('all')
%     run_marmousi2_p2('run', {'Marm2_ScalarQ'}, 5, 8)

if nargin < 1 || isempty(mode),     mode = 'all'; end
if nargin < 2 || isempty(mnames),   mnames = {'Marm2_ScalarQ', 'Marm2_SpatialQErr'}; end
if ischar(mnames) || isstring(mnames), mnames = {char(mnames)}; end
if nargin < 3 || isempty(n_seeds),  n_seeds  = 5; end
if nargin < 4 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
marm_dir = 'D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2';
if ~isfolder(marm_dir), mkdir(marm_dir); end

addpath(here);
core = uq_rtm_p2_core();

fd_file = fullfile(marm_dir, 'gsls_fd_marm2.mat');
if strcmp(mode, 'gen_fd') || strcmp(mode, 'all')
    gen_marmousi2_fd(fd_file, marm_dir, core);
end

if strcmp(mode, 'run') || strcmp(mode, 'all')
    assert(isfile(fd_file), 'Missing %s. Run run_marmousi2_p2(''gen_fd'') first.', fd_file);
    for im = 1:numel(mnames)
        mn = mnames{im};
        fn_out = fullfile(res_dir, ['synth_' mn '.json']);
        if isfile(fn_out)
            fprintf('[Marmousi-II] Skipping %s (already exists)\n', mn);
            continue;
        end
        out = run_one_marmousi2(mn, fd_file, marm_dir, n_seeds, core);
        fid = fopen(fn_out, 'w', 'n', 'UTF-8');
        fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
        fclose(fid);
        fprintf('[Marmousi-II] Saved %s (%.1fs)\n\n', fn_out, out.elapsed_s);
    end
end
end

%% ========================================================================
%  Resumable GPU-Accelerated 8th-Order 4-SLS GSLS-FD Forward Generator
%  ========================================================================
function gen_marmousi2_fd(fd_file, marm_dir, core)
if isfile(fd_file)
    fprintf('[Marm2 FD] Already exists: %s\n', fd_file);
    return;
end
shot_dir = fullfile(marm_dir, 'fd_shots_88');
if ~isfolder(shot_dir), mkdir(shot_dir); end

[P, v_true, v_mig, Q_true] = build_synth_model_p2('Marm2_ScalarQ', core);
ns = numel(P.ixs); nr = numel(P.ixr);
dt = 0.001; nt = 3200; nfft = 3200; df = 1.0 / (nfft * dt); % 0.3125 Hz
idx_f = 15:78; % 64 exact FFT bins: 4.375:0.3125:24.0625 Hz
freqs = (idx_f - 1) * df;
nf = numel(freqs);
fref = 18.0; fpeak = 14.0; t0_w = 0.12;
t_vec = (0:nt-1)' * dt;
tau_r = pi * fpeak * (t_vec - t0_w);
q_rik = (1.0 - 2.0 * tau_r.^2) .* exp(-tau_r.^2);
Q_fft = fft(q_rik, nfft);
sh_fac = exp(1i * 2.0 * pi * freqs(:) * t0_w);
v_src0 = v_mig(P.izs, P.ixs(round(ns/2)));
W_src_vec = (1i * 2.0 * pi * freqs(:) .* Q_fft(idx_f) .* sh_fac) / (v_src0^2);

gsls_acc = core.gsls_q_accuracy(Q_true, freqs, fref);
use_gpu = (gpuDeviceCount > 0);
fprintf('=== Generating Marmousi-II 4-SLS GSLS-FD (%d shots, %dx%d, nt=%d, nf=%d [%.3f-%.3f Hz], GPU=%d) ===\n', ...
    ns, P.nz, P.nx, nt, nf, freqs(1), freqs(end), use_gpu);
fprintf('  4-SLS Q(f) worst rel err on [%.3f, %.3f] Hz = %.2f%% (f_ref=%.1f Hz)\n', ...
    freqs(1), freqs(end), gsls_acc.worst_rel_err_pct, fref);

M_el = struct('v', v_true, 'rho', ones(P.nz, P.nx), 'Q', inf(P.nz, P.nx));
M_be = struct('v', v_mig,  'rho', ones(P.nz, P.nx), 'Q', inf(P.nz, P.nx));
M_vi = struct('v', v_true, 'rho', ones(P.nz, P.nx), 'Q', Q_true);
M_bv = struct('v', v_mig,  'rho', ones(P.nz, P.nx), 'Q', Q_true); % exact viscoacoustic bg subtraction (M5c!)
opt = struct('dx', P.dx, 'dt', dt, 'nt', nt, 'fref', fref, 'npml', P.npml, ...
             'rec', [P.izs * ones(nr, 1), P.ixr(:)]);

t_gen = tic;
for k = 1:ns
    sf = fullfile(shot_dir, sprintf('shot_%03d.mat', k));
    if isfile(sf), continue; end
    ts0 = tic;
    opt.src = [P.izs, P.ixs(k)];
    r_el = core.fd2d_visco_gpu(M_el, q_rik, opt, use_gpu) - core.fd2d_visco_gpu(M_be, q_rik, opt, use_gpu);
    r_vi = core.fd2d_visco_gpu(M_vi, q_rik, opt, use_gpu) - core.fd2d_visco_gpu(M_bv, q_rik, opt, use_gpu);
    Fe = fft(r_el, nfft, 1);
    Fv = fft(r_vi, nfft, 1);
    de_k = complex(zeros(nr, nf, 'single'));
    dv_k = complex(zeros(nr, nf, 'single'));
    for jf = 1:nf
        de_k(:, jf) = single(Fe(idx_f(jf), :).' * sh_fac(jf));
        dv_k(:, jf) = single(Fv(idx_f(jf), :).' * sh_fac(jf));
    end
    t_shot = toc(ts0);
    tmpf = [sf '.tmp'];
    save(tmpf, 'de_k', 'dv_k', 't_shot', '-v6', '-mat');
    movefile(tmpf, sf, 'f');
    if mod(k, 8) == 0 || k == 1 || k == ns
        fprintf('  [Marm2 FD] shot %2d/%d (%.1fs, elapsed=%.1f min)\n', k, ns, t_shot, toc(t_gen)/60);
    end
end

D_el_all = complex(zeros(nr, ns, nf, 'single'));
D_vi_all = complex(zeros(nr, ns, nf, 'single'));
total_shot_s = 0.0;
for k = 1:ns
    S = load(fullfile(shot_dir, sprintf('shot_%03d.mat', k)));
    D_el_all(:, k, :) = reshape(S.de_k, nr, 1, nf);
    D_vi_all(:, k, :) = reshape(S.dv_k, nr, 1, nf);
    total_shot_s = total_shot_s + S.t_shot;
end
time_fd_gen = total_shot_s;
tmp_all = [fd_file '.tmp'];
save(tmp_all, 'D_el_all', 'D_vi_all', 'W_src_vec', 'freqs', 'fref', 'fpeak', 'dt', 'nt', 'nfft', ...
     'gsls_acc', 'time_fd_gen', '-v7.3', '-mat');
movefile(tmp_all, fd_file, 'f');
fprintf('[Marm2 FD] Assembled %s (sum shot time = %.1fs = %.1f min)\n', fd_file, time_fd_gen, time_fd_gen/60);
end

%% ========================================================================
%  Memory-Lean Resumable Multi-Seed Marmousi-II Benchmark (< 4.5 GB RAM)
%  ========================================================================
function out = run_one_marmousi2(mname, fd_file, marm_dir, n_seeds, core)
t_all = tic;
[P, v_true, v_mig, Q_true, Q_mig_base, rec_mask, W_targ, W_flank, ms, seed0, target_snr_dB, q_desc, cfg_preset] = ...
    build_synth_model_p2(mname, core);
cfg = core.default_cfg(cfg_preset);
S_fd = load(fd_file);
D_el_all = S_fd.D_el_all; D_vi_all = S_fd.D_vi_all;
W_src_vec = double(S_fd.W_src_vec); freqs = double(S_fd.freqs);
fref = double(S_fd.fref); time_fd_gen = double(S_fd.time_fd_gen);
gsls_acc = S_fd.gsls_acc; clear S_fd

nf = numel(freqs); nm = numel(ms); m1_idx = find(abs(ms - 1.0) < 1e-9, 1);
ns = numel(P.ixs); nr = numel(P.ixr); N = P.nz * P.nx;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
isrc = sub2ind([P.nz P.nx], P.izs * ones(1, ns), P.ixs);
irec = sub2ind([P.nz P.nx], P.izs * ones(1, nr), P.ixr);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
v_in_2d = double(v_mig(P.in{1}, P.in{2}));
xs = P.x(P.ixs); xr = P.x(P.ixr);
xr_lo = repmat(min(xr), 1, ns); xr_hi = repmat(max(xr), 1, ns);

iz_w = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
ix_w = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
w_deep_mask = (Zin(:) >= cfg.res_z_m(1) & Zin(:) <= cfg.res_z_m(2)) & ...
              (Xin(:) >= cfg.res_x_m(1) & Xin(:) <= cfg.res_x_m(2));
ovb_z = find(z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
ovb_x = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));

sig = cfg.sig;
s15 = core.gain_s_exact(15); s20 = core.gain_s_exact(20); s25 = core.gain_s_exact(25);
s_ray_floor = core.gain_s_exact(70);

chk_dir = fullfile(marm_dir, ['chk_' mname]);
if ~isfolder(chk_dir), mkdir(chk_dir); end

%% PHASE 1: Additive-Factored Eikonal T (shared) & Factored t* (per model)
t_eik = tic;
s_mig = 1.0 ./ v_mig;
tf_T_file = fullfile(marm_dir, 'marm2_factored_T.mat');
if isfile(tf_T_file)
    ST = load(tf_T_file, 'F_T'); F_T = ST.F_T; clear ST
else
    fprintf('[%s] Computing additive-factored eikonal T (%d shots, %dx%d)...\n', mname, ns, P.nz, P.nx);
    F_T = zeros(P.nz, P.nx, ns, 'single');
    for k = 1:ns
        F_T(:,:,k) = single(core.eikonal_factored(s_mig, P.dx, P.izs, P.ixs(k), 6));
    end
    tmpf = [tf_T_file '.tmp']; save(tmpf, 'F_T', '-v6', '-mat'); movefile(tmpf, tf_T_file, 'f');
end
tf_ts_file = fullfile(chk_dir, 'factored_ts.mat');
if isfile(tf_ts_file)
    SQ = load(tf_ts_file, 'F_ts'); F_ts = SQ.F_ts; clear SQ
else
    fprintf('[%s] Computing additive-factored eikonal t* (%d shots)...\n', mname, ns);
    F_ts = zeros(P.nz, P.nx, ns, 'single');
    for k = 1:ns
        F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Q_mig_base, P.dx, P.izs, P.ixs(k), 0.5, 6));
    end
    tmpf = [tf_ts_file '.tmp']; save(tmpf, 'F_ts', '-v6', '-mat'); movefile(tmpf, tf_ts_file, 'f');
end
time_eik = toc(t_eik);

%% Generate Independent Calibration Seed + N Evaluation Noise Seeds
corr_sig = 5.0; rc = ceil(3 * corr_sig);
g_nc = exp(-0.5 * ((-rc:rc)' / corr_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));
eval_seeds = seed0 + 100 * (0:(n_seeds - 1));
cal_seed   = seed0 - 1;

N_cal_unit = complex(zeros(nr, ns, nf, 'single'));
rng(cal_seed, 'twister');
for jf = 1:nf
    N_cal_unit(:,:,jf) = single(conv2(g_nc, 1, (1/sqrt(2))*(randn(nr,ns)+1i*randn(nr,ns)), 'same'));
end
N_unit_all = complex(zeros(nr, ns, nf, n_seeds, 'single'));
EPS_B1_all = zeros(nr, ns, n_seeds, 'single');
sgn_B300_all = zeros(1, ns, n_seeds, 'single');
for is = 1:n_seeds
    sd = eval_seeds(is);
    rng(sd + 1,   'twister'); EPS_B1_all(:,:,is)   = single(2*(rand(nr, ns) > 0.5) - 1);
    rng(sd + 300, 'twister'); sgn_B300_all(:,:,is) = single(2*(rand(1, ns)  > 0.5) - 1);
    rng(sd,       'twister');
    for jf = 1:nf
        N_unit_all(:,:,jf,is) = single(conv2(g_nc, 1, (1/sqrt(2))*(randn(nr,ns)+1i*randn(nr,ns)), 'same'));
    end
end

%% PHASE 2: Acoustic R0 + Shared Clean Signal Wavefield Cache (1 LU/freq; reused across ScalarQ & SpatialQErr!)
ac_sig_dir = fullfile(marm_dir, 'ac_sig_cache');
if ~isfolder(ac_sig_dir), mkdir(ac_sig_dir); end
r0_file = fullfile(chk_dir, 'r0_cal.mat');
t_ac = tic;
if isfile(r0_file)
    SR0 = load(r0_file);
    I_ref_lap = SR0.I_ref_lap; I_ref_raw = SR0.I_ref_raw;
    I_raw_s_lap = SR0.I_raw_s_lap; I_raw_s_raw = SR0.I_raw_s_raw;
    I_raw_ncal_lap = SR0.I_raw_ncal_lap;
    I_R0_n_lap = SR0.I_R0_n_lap; I_R0_n_raw = SR0.I_R0_n_raw;
    sig_n = SR0.sig_n; eff_data_snr_db = SR0.eff_data_snr_db;
    clear SR0
else
    fprintf('[%s] Phase 2A: Acoustic R0 & SNR calibration (%d freqs)...\n', mname, nf);
    I_ref_lap = zeros(nin, 1); I_ref_raw = zeros(nin, 1);
    I_raw_s_lap = zeros(nin, 1); I_raw_s_raw = zeros(nin, 1);
    I_raw_ncal_lap = zeros(nin, 1);
    I_R0_n_lap = zeros(nin, n_seeds); I_R0_n_raw = zeros(nin, n_seeds);
    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
        [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
        U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src);
        Us_c = single(conj(U_bg(lin,:)) * w^2); clear U_bg b_src

        asf = fullfile(ac_sig_dir, sprintf('cs_%03d.mat', jf));
        if isfile(asf)
            SC = load(asf, 'col_ref', 'col_sig');
            cols_raw = zeros(nin, 3 + n_seeds);
            cols_raw(:,1) = double(SC.col_ref);
            cols_raw(:,2) = double(SC.col_sig);
            clear SC
        else
            b2 = zeros(N, 2*ns);
            b2(irec, 1:ns) = double(D_el_all(:,:,jf));
            b2(irec, (ns+1):(2*ns)) = double(D_vi_all(:,:,jf));
            V2 = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b2, P.dx); clear b2
            col_ref = single(real(sum(double(Us_c) .* V2(lin, 1:ns), 2)));
            Cs_sig  = single(double(Us_c) .* V2(lin, (ns+1):(2*ns)));
            col_sig = real(sum(Cs_sig, 2));
            clear V2
            tmpf = [asf '.tmp']; save(tmpf, 'Cs_sig', 'col_ref', 'col_sig', '-v6', '-mat'); movefile(tmpf, asf, 'f');
            cols_raw = zeros(nin, 3 + n_seeds);
            cols_raw(:,1) = double(col_ref);
            cols_raw(:,2) = double(col_sig);
            clear Cs_sig
        end
        bc = zeros(N, ns); bc(irec, :) = double(N_cal_unit(:,:,jf));
        Vc = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, bc, P.dx); clear bc
        cols_raw(:,3) = real(sum(double(Us_c) .* Vc(lin,:), 2)); clear Vc
        for is = 1:n_seeds
            bn = zeros(N, ns); bn(irec, :) = double(N_unit_all(:,:,jf,is));
            Vn = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, bn, P.dx); clear bn
            cols_raw(:, 3+is) = real(sum(double(Us_c) .* Vn(lin,:), 2)); clear Vn
        end
        clear Lm Um Pm Qm Rm Us_c
        cols_lap = core.laplacian_norm_2d_batch(cols_raw, v_in_2d, P.dx, f);
        I_ref_raw      = I_ref_raw      + cols_raw(:,1);
        I_ref_lap      = I_ref_lap      + cols_lap(:,1);
        I_raw_s_raw    = I_raw_s_raw    + cols_raw(:,2);
        I_raw_s_lap    = I_raw_s_lap    + cols_lap(:,2);
        I_raw_ncal_lap = I_raw_ncal_lap + cols_lap(:,3);
        I_R0_n_raw     = I_R0_n_raw     + cols_raw(:,4:end);
        I_R0_n_lap     = I_R0_n_lap     + cols_lap(:,4:end);
        if mod(jf, 16) == 0 || jf == nf
            fprintf('  [%s] R0 freq %2d/%d (%.2f Hz)\n', mname, jf, nf, f);
        end
    end
    S_cal_2d = core.prep_image(I_raw_s_lap,    P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    N_cal_2d = core.prep_image(I_raw_ncal_lap, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    snr_unit_lin = sum(S_cal_2d(iz_w, ix_w).^2, 'all') / max(sum(N_cal_2d(iz_w, ix_w).^2, 'all'), 1e-30);
    sig_n = sqrt(snr_unit_lin / (10^(target_snr_dB / 10.0)));
    [~, jf16] = min(abs(freqs - 16.0));
    eff_data_snr_db = 20.0 * log10(sqrt(mean(abs(double(D_vi_all(:,:,jf16))).^2, 'all')) / max(sig_n, 1e-30));
    tmpf = [r0_file '.tmp'];
    save(tmpf, 'I_ref_lap','I_ref_raw','I_raw_s_lap','I_raw_s_raw','I_raw_ncal_lap', ...
         'I_R0_n_lap','I_R0_n_raw','sig_n','eff_data_snr_db', '-v6', '-mat');
    movefile(tmpf, r0_file, 'f');
end

%% Build Per-Seed Geometries on Disk (keeps RAM < 1.5 GB!)
gkeys = {'str','sstr','sstr_c18','v1','v2','sv2','sv2_nc'};
ng = numel(gkeys);
cfg_nc = cfg; cfg_nc.dip_cone_deg = 0.0;
cfg_c18 = cfg; cfg_c18.dip_cone_deg = 18.0;

gdir = fullfile(chk_dir, 'geoms');
if ~isfolder(gdir), mkdir(gdir); end
dip_stats_L = cell(1, n_seeds); dip_stats_R = cell(1, n_seeds); xmir_stats_L = cell(1, n_seeds);
neff_L_all = cell(1, n_seeds); neff_R_sv2 = zeros(1, n_seeds);
xmax_all = 0.0;

for is = 1:n_seeds
    gf = fullfile(gdir, sprintf('geom_s%d.mat', is));
    if isfile(gf)
        SG = load(gf, 'dip_L', 'dip_R', 'xst_L', 'neff_L', 'neff_R_s', 'max_ts');
        dip_stats_L{is} = SG.dip_L; dip_stats_R{is} = SG.dip_R; xmir_stats_L{is} = SG.xst_L;
        neff_L_all{is} = SG.neff_L; neff_R_sv2(is) = SG.neff_R_s; xmax_all = max(xmax_all, SG.max_ts);
        clear SG
    else
        fprintf('[%s] Building 7 FreqNormLap geoms + independent NoLap sv2 geom for seed %d/%d...\n', mname, is, n_seeds);
        R0_L = core.prep_image(I_raw_s_lap + sig_n * I_R0_n_lap(:,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        [peL, csL, prL] = core.blind_dip(R0_L, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
        psL = core.soft_dip_shrinkage(prL, csL, cfg.soft_phi0_deg);

        [w_str,  TS_str, xm_str] = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, peL(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
        [w_sstr, TS_sstr]        = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, psL(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
        [w_sc18, TS_sc18]        = core.build_dsa_str_ex(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, psL(:), csL(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg_c18);
        [w_v1,   TS_v1]          = core.build_dsa_bent_v1(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, peL, F_T, F_ts, cfg);
        [w_v2,   TS_v2]          = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, peL, csL, F_T, F_ts, cfg);
        [w_sv2,  TS_sv2, db_sv2] = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, psL, csL, F_T, F_ts, cfg);
        [w_svnc, TS_svnc]        = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, psL, csL, F_T, F_ts, cfg_nc);

        % Independent NoLap blind dip for sv2 (fixes M5b)
        R0_R = core.prep_image(I_raw_s_raw + sig_n * I_R0_n_raw(:,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        [peR, csR, prR] = core.blind_dip(R0_R, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
        psR = core.soft_dip_shrinkage(prR, csR, cfg.soft_phi0_deg);
        [w_sv2_R, TS_sv2_R] = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, psR, csR, F_T, F_ts, cfg);

        ne = @(w) median(sum(double(w(w_deep_mask,:)),2).^2 ./ max(sum(double(w(w_deep_mask,:)).^2,2), 1e-12));
        neff_L = struct('str',ne(w_str),'sstr',ne(w_sstr),'sstr_c18',ne(w_sc18),'v1',ne(w_v1),'v2',ne(w_v2),'sv2',ne(w_sv2),'sv2_nc',ne(w_svnc));
        neff_R_s = ne(w_sv2_R);
        wd_mat = repmat(w_deep_mask, 1, ns);
        act_wd = wd_mat & ((w_str > 0.1) | (w_sv2 > 0.1)) & (~db_sv2.turned);
        xst_L = struct('n_eff_str',neff_L.str,'n_eff_sstr',neff_L.sstr,'n_eff_sstr_c18',neff_L.sstr_c18, ...
            'n_eff_v1',neff_L.v1,'n_eff_v2',neff_L.v2,'n_eff_sv2',neff_L.sv2,'n_eff_sv2_nc',neff_L.sv2_nc, ...
            'W_deep_med_dxmir_m', median(abs(double(db_sv2.xmir(act_wd)) - double(xm_str(act_wd)))), ...
            'W_deep_turned_pct', mean(db_sv2.turned(wd_mat))*100, 'used_table', double(db_sv2.used_table));
        dip_L = struct('med_abs_phi_eff_deg', median(abs(rad2deg(peL(w_deep_mask)))), ...
            'med_abs_phi_soft_deg', median(abs(rad2deg(psL(w_deep_mask)))), 'med_coh', median(csL(w_deep_mask)));
        dip_R = struct('med_abs_phi_eff_deg', median(abs(rad2deg(peR(w_deep_mask)))), ...
            'med_abs_phi_soft_deg', median(abs(rad2deg(psR(w_deep_mask)))), 'med_coh', median(csR(w_deep_mask)));
        w_L = struct('str',w_str,'sstr',w_sstr,'sstr_c18',w_sc18,'v1',w_v1,'v2',w_v2,'sv2',w_sv2,'sv2_nc',w_svnc);
        TS_L = struct('str',TS_str,'sstr',TS_sstr,'sstr_c18',TS_sc18,'v1',TS_v1,'v2',TS_v2,'sv2',TS_sv2,'sv2_nc',TS_svnc);
        max_ts = max([double(max(TS_str(:))), double(max(TS_sstr(:))), double(max(TS_sc18(:))), ...
                      double(max(TS_v1(:))), double(max(TS_v2(:))), double(max(TS_sv2(:))), ...
                      double(max(TS_svnc(:))), double(max(TS_sv2_R(:)))]);
        tmpf = [gf '.tmp'];
        save(tmpf, 'w_L','TS_L','w_sv2_R','TS_sv2_R','dip_L','dip_R','xst_L','neff_L','neff_R_s','max_ts', '-v6', '-mat');
        movefile(tmpf, gf, 'f');
        dip_stats_L{is} = dip_L; dip_stats_R{is} = dip_R; xmir_stats_L{is} = xst_L;
        neff_L_all{is} = neff_L; neff_R_sv2(is) = neff_R_s; xmax_all = max(xmax_all, max_ts);
        clear w_str TS_str xm_str w_sstr TS_sstr w_sc18 TS_sc18 w_v1 TS_v1 w_v2 TS_v2 w_sv2 TS_sv2 db_sv2 w_svnc TS_svnc w_sv2_R TS_sv2_R w_L TS_L
    end
end
clear F_T F_ts

%% PHASE 2B: Streaming Noise Prior Estimation (est_eb_v2) + Acoustic Ray-Method Stacking (1 LU/freq!)
% First estimate EBv2 priors (cached per model)
eb_file = fullfile(chk_dir, 'eb_priors.mat');
if isfile(eb_file)
    SEB = load(eb_file);
    iv_L_all = SEB.iv_L_all; iv_R_sv2 = SEB.iv_R_sv2;
    noise_acc_L = SEB.noise_acc_L; noise_acc_R = SEB.noise_acc_R;
    clear SEB
else
    fprintf('[%s] Phase 2B: Acoustic block-flip noise priors (%d freqs)...\n', mname, nf);
    % Store compact real slices [nin, nf] per geom for one seed? Better: save per-freq raw slices or loop freq saving tiny files.
    fl_dir = fullfile(chk_dir, 'flip_f');
    if ~isfolder(fl_dir), mkdir(fl_dir); end
    for jf = 1:nf
        ff = fullfile(fl_dir, sprintf('fl_%03d.mat', jf));
        if isfile(ff), continue; end
        f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
        [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
        U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src);
        Us_c = single(conj(U_bg(lin,:)) * w^2); clear U_bg b_src
        SC = load(fullfile(ac_sig_dir, sprintf('cs_%03d.mat', jf)), 'Cs_sig');
        cs = SC.Cs_sig; clear SC
        D_vi = double(D_vi_all(:,:,jf));

        Sl = struct();
        for is = 1:n_seeds
            nu_is = sig_n * double(N_unit_all(:,:,jf,is));
            e1_is = double(EPS_B1_all(:,:,is));
            sgn3  = single(sgn_B300_all(:,:,is));
            b2 = zeros(N, 2*ns);
            b2(irec, 1:ns) = nu_is;
            b2(irec, (ns+1):(2*ns)) = (D_vi + nu_is) .* e1_is;
            V2 = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b2, P.dx); clear b2
            cn = single(double(Us_c) .* V2(lin, 1:ns));
            cb = single(double(Us_c) .* V2(lin, (ns+1):(2*ns))); clear V2
            ct = cs + cn;
            SG = load(fullfile(gdir, sprintf('geom_s%d.mat', is)), 'w_L', 'w_sv2_R');
            B_in = zeros(nin, 3*ng + 2); cp = 0;
            for ig = 1:ng
                gk = gkeys{ig}; wL = SG.w_L.(gk);
                B_in(:, cp+1) = double(real(sum(wL .* ct, 2)));
                B_in(:, cp+2) = double(real(sum(wL .* cb, 2)));
                B_in(:, cp+3) = double(real(sum((wL .* ct) .* sgn3, 2)));
                cp = cp + 3;
            end
            B_in(:, cp+1) = double(real(sum(SG.w_L.sv2 .* cs, 2)));
            B_in(:, cp+2) = double(real(sum(SG.w_L.sv2 .* cn, 2)));
            Bo = single(core.laplacian_norm_2d_batch(B_in, v_in_2d, P.dx, f));
            Sl.(sprintf('s%d_L', is)) = Bo;
            wR = SG.w_sv2_R;
            Sl.(sprintf('s%d_R', is)) = [real(sum(wR.*ct,2)), real(sum(wR.*cb,2)), real(sum((wR.*ct).*sgn3,2)), ...
                                         real(sum(wR.*cs,2)), real(sum(wR.*cn,2))];
            clear SG cn cb ct B_in Bo
        end
        clear Lm Um Pm Qm Rm Us_c cs
        tmpf = [ff '.tmp']; save(tmpf, '-struct', 'Sl', '-v6', '-mat'); movefile(tmpf, ff, 'f');
        clear Sl
        if mod(jf, 16) == 0 || jf == nf
            fprintf('  [%s] Flip freq %2d/%d (%.2f Hz)\n', mname, jf, nf, f);
        end
    end

    fa = (freqs >= 8.0 & freqs <= 22.0);
    l2e = @(e, t) median(arrayfun(@(j) median(log2(max(double(e(w_deep_mask,j)),1e-6)./max(double(t(w_deep_mask,j)),1e-6))), find(fa)));
    iv_L_all = cell(1, n_seeds); iv_R_sv2 = zeros(nin, nf, n_seeds, 'single');
    noise_acc_L = cell(1, n_seeds); noise_acc_R = cell(1, n_seeds);
    for is = 1:n_seeds
        fn_L = sprintf('s%d_L', is); fn_R = sprintf('s%d_R', is);
        It_g = zeros(nin, nf, ng, 'single'); If1_g = It_g; If3_g = It_g;
        IsL = zeros(nin, nf, 'single'); InL = IsL;
        ItR = IsL; If1R = IsL; If3R = IsL; IsR = IsL; InR = IsL;
        for jf = 1:nf
            S = load(fullfile(fl_dir, sprintf('fl_%03d.mat', jf)), fn_L, fn_R);
            BL = S.(fn_L); BR = S.(fn_R);
            for ig = 1:ng
                It_g(:,jf,ig)  = BL(:, 3*(ig-1)+1);
                If1_g(:,jf,ig) = BL(:, 3*(ig-1)+2);
                If3_g(:,jf,ig) = BL(:, 3*(ig-1)+3);
            end
            IsL(:,jf) = BL(:, 3*ng+1); InL(:,jf) = BL(:, 3*ng+2);
            ItR(:,jf) = BR(:,1); If1R(:,jf) = BR(:,2); If3R(:,jf) = BR(:,3);
            IsR(:,jf) = BR(:,4); InR(:,jf)  = BR(:,5);
        end
        ivs = struct();
        for ig = 1:ng
            gk = gkeys{ig};
            b1 = core.band_inv_snr(It_g(:,:,ig), If1_g(:,:,ig), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
            b3 = core.band_inv_snr(It_g(:,:,ig), If3_g(:,:,ig), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
            [eb, web, deb] = core.est_eb_v2(b1, b3, neff_L_all{is}.(gk), cfg.eb_eps_min);
            ivs.(gk) = eb;
            if strcmp(gk, 'sv2')
                trL = core.true_inv_snr(IsL, InL, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
                noise_acc_L{is} = struct('n_eff_sv2', neff_L_all{is}.sv2, 'med_w_EB', double(median(web)), ...
                    'B1_log2err', l2e(b1, trL), 'B300_raw_log2err', l2e(b3, trL), 'B300_deb_log2err', l2e(deb, trL), 'EBv2_log2err', l2e(eb, trL));
            end
        end
        iv_L_all{is} = ivs;
        b1R = core.band_inv_snr(ItR, If1R, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        b3R = core.band_inv_snr(ItR, If3R, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        [ebR, webR, debR] = core.est_eb_v2(b1R, b3R, neff_R_sv2(is), cfg.eb_eps_min);
        iv_R_sv2(:,:,is) = ebR;
        trR = core.true_inv_snr(IsR, InR, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        noise_acc_R{is} = struct('n_eff_sv2', neff_R_sv2(is), 'med_w_EB', double(median(webR)), ...
            'B1_log2err', l2e(b1R, trR), 'B300_raw_log2err', l2e(b3R, trR), 'B300_deb_log2err', l2e(debR, trR), 'EBv2_log2err', l2e(ebR, trR));
        clear It_g If1_g If3_g IsL InL ItR If1R If3R IsR InR
    end
    tmpf = [eb_file '.tmp'];
    save(tmpf, 'iv_L_all', 'iv_R_sv2', 'noise_acc_L', 'noise_acc_R', '-v7.3', '-mat');
    movefile(tmpf, eb_file, 'f');
    % Clean up large temporary per-freq flip files after priors saved
    rmdir(fl_dir, 's');
end
time_ac = toc(t_ac);
fprintf('=== %s (N=%d, eff_snr=%+.2f dB) | EBv2 NoLap=%+.3f -> Lap=%+.3f ===\n', ...
    mname, n_seeds, eff_data_snr_db, ...
    mean(cellfun(@(s) s.EBv2_log2err, noise_acc_R)), mean(cellfun(@(s) s.EBv2_log2err, noise_acc_L)));

%% Method list (42 methods, exact symmetry with S1-S6!)
mnames = { ...
    'RAW_R0', 'DSA_Str_R0', 'SoftDSA_Str_R0', 'SoftDSA_Str_Cone18_R0', ...
    'DSA_Bent_v1_R0', 'DSA_Bent_v2_R0', 'SoftDSA_Bent_v2_NoCone_R0', 'SoftDSA_Bent_v2_R0', ...
    'WE_Q_Adj', 'WE_Q_DispOnly', 'SoftDSA_WE_DispOnly', ...
    'WE_QRTM_Unreg', 'WE_QRTM_ZhuLP', ...
    'WE_QRTM_Reg15', 'WE_QRTM_Reg20', 'WE_QRTM_Reg25', 'WE_QRTM_Reg15_Blind', ...
    'SoftDSA_WE_QRTM_Reg15', 'SoftDSA_WE_QRTM_Reg20', 'SoftDSA_WE_QRTM_Reg25', ...
    'SoftDSA_WE_QRTM_Reg15_W1b', 'SoftDSA_WE_QRTM_Reg20_W1b', 'SoftDSA_WE_QRTM_Reg25_W1b', ...
    'SoftDSA_WE_QRTM_Reg15_W1b_Blind', 'SoftDSA_WE_QRTM_Reg20_W1b_Blind', ...
    'SoftDSA_Str_IQ70_18', 'SoftDSA_Str_W1b20_18', 'SoftDSA_Str_UQW1b_18', 'SoftDSA_Str_UQWSym20_18', ...
    'SoftDSA_Str_Cone18_UQWSym20_18', ...
    'DSA_Bent_v1_UQW1b_18', 'DSA_Bent_v2_UQW1b_18', 'SoftDSA_Bent_v2_NoCone_UQWSym20_18', ...
    'SoftDSA_Bent_v2_W1b_18', 'SoftDSA_Bent_v2_W1b20_18', ...
    'SoftDSA_Bent_v2_UQW1b_18', 'SoftDSA_Bent_v2_UQW1b20_18', ...
    'SoftDSA_Bent_v2_UQWRel025_18', 'SoftDSA_Bent_v2_UQWSym_18', ...
    'SoftDSA_Bent_v2_UQWSym20_18', 'SoftDSA_Bent_v2_UQWSym20_MU_18', 'WE_Disp_UQWSym20_18'};
r0_list = {'RAW_R0','DSA_Str_R0','SoftDSA_Str_R0','SoftDSA_Str_Cone18_R0', ...
           'DSA_Bent_v1_R0','DSA_Bent_v2_R0','SoftDSA_Bent_v2_NoCone_R0','SoftDSA_Bent_v2_R0'};
nolap_keys = {'RAW_R0','SoftDSA_Bent_v2_R0','SoftDSA_Bent_v2_W1b20_18','SoftDSA_Bent_v2_UQW1b_18','SoftDSA_Bent_v2_UQWSym20_18'};

ray_defs = { ...
    {'SoftDSA_Str_IQ70_18',               'sstr',     'T0',     s_ray_floor, true}, ...
    {'SoftDSA_Str_W1b20_18',              'sstr',     'T0',     s20,         false}, ...
    {'SoftDSA_Str_UQW1b_18',              'sstr',     'Ta0',    s_ray_floor, false}, ...
    {'SoftDSA_Str_UQWSym20_18',           'sstr',     'Ta050',  s20,         false}, ...
    {'SoftDSA_Str_Cone18_UQWSym20_18',    'sstr_c18', 'Ta050',  s20,         false}, ...
    {'DSA_Bent_v1_UQW1b_18',              'v1',       'Ta0',    s_ray_floor, false}, ...
    {'DSA_Bent_v2_UQW1b_18',              'v2',       'Ta0',    s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_NoCone_UQWSym20_18','sv2_nc',   'Ta050',  s20,         false}, ...
    {'SoftDSA_Bent_v2_W1b_18',            'sv2',      'T0',     s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_W1b20_18',          'sv2',      'T0',     s20,         false}, ...
    {'SoftDSA_Bent_v2_UQW1b_18',          'sv2',      'Ta0',    s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_UQW1b20_18',        'sv2',      'Ta0',    s20,         false}, ...
    {'SoftDSA_Bent_v2_UQWRel025_18',      'sv2',      'Ta025',  s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_UQWSym_18',         'sv2',      'Ta050',  s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_UQWSym20_18',       'sv2',      'Ta050',  s20,         false}, ...
    {'SoftDSA_Bent_v2_UQWSym20_MU_18',    'sv2',      'Ta050mu',s20,         false}};
r0_pairs = {{'DSA_Str_R0','str'}, {'SoftDSA_Str_R0','sstr'}, {'SoftDSA_Str_Cone18_R0','sstr_c18'}, ...
            {'DSA_Bent_v1_R0','v1'}, {'DSA_Bent_v2_R0','v2'}, {'SoftDSA_Bent_v2_NoCone_R0','sv2_nc'}, {'SoftDSA_Bent_v2_R0','sv2'}};

%% PHASE 3: Acoustic Exact Per-Shot UQ-RTM & Ray Baselines (resumable checkpoint!)
ray_chk = fullfile(chk_dir, 'ray_stacks.mat');
t_uq = tic;
if isfile(ray_chk)
    SR = load(ray_chk);
    IS_L = SR.IS_L; IN_L = SR.IN_L; IS_nf0_L = SR.IS_nf0_L;
    IS_R = SR.IS_R; IN_R = SR.IN_R; time_uq = SR.time_uq;
    clear SR
else
    fprintf('[%s] Phase 3: Stacking 24 ray/UQ methods (%d freqs, exact per-shot H)...\n', mname, nf);
    IS_L = struct(); IN_L = struct(); IS_nf0_L = struct();
    for k = 1:numel(r0_list)
        kn = r0_list{k}; IS_L.(kn) = zeros(nin, 1, n_seeds, 'single'); IN_L.(kn) = zeros(nin, 1, n_seeds, 'single');
    end
    for id = 1:numel(ray_defs)
        kn = ray_defs{id}{1};
        IS_L.(kn) = zeros(nin, nm, n_seeds, 'single'); IN_L.(kn) = zeros(nin, nm, n_seeds, 'single');
        IS_nf0_L.(kn) = zeros(nin, 1, 'double');
    end
    IS_R = struct(); IN_R = struct();
    for k = 1:numel(nolap_keys)
        kn = nolap_keys{k}; nc = 1 + (nm - 1) * ~ismember(kn, r0_list);
        IS_R.(kn) = zeros(nin, nc, n_seeds, 'single'); IN_R.(kn) = zeros(nin, nc, n_seeds, 'single');
    end
    xmax = 1.05 * xmax_all / min(ms) + 1e-6;
    xg = linspace(0, xmax, 1201); dxg = xg(2);

    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
        tabs = struct();
        tabs.T0      = core.uq_tab_rel(f, xg, 0.0, 0.00, fref, false);
        tabs.Ta0     = core.uq_tab_rel(f, xg, sig, 0.00, fref, false);
        tabs.Ta025   = core.uq_tab_rel(f, xg, sig, 0.25, fref, false);
        tabs.Ta050   = core.uq_tab_rel(f, xg, sig, 0.50, fref, false);
        tabs.Ta050mu = core.uq_tab_rel(f, xg, sig, 0.50, fref, true);

        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
        [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
        U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src);
        Us_c = single(conj(U_bg(lin,:)) * w^2); clear U_bg b_src
        SC = load(fullfile(ac_sig_dir, sprintf('cs_%03d.mat', jf)), 'Cs_sig');
        Cs_s = SC.Cs_sig; clear SC
        raw_s_r = double(real(sum(Cs_s, 2)));
        raw_s_l = single(core.laplacian_norm_2d_batch(raw_s_r, v_in_2d, P.dx, f));

        for is = 1:n_seeds
            bn = zeros(N, ns); bn(irec, :) = sig_n * double(N_unit_all(:,:,jf,is));
            Vn = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, bn, P.dx); clear bn
            Cs_n = single(double(Us_c) .* Vn(lin,:)); clear Vn
            SG = load(fullfile(gdir, sprintf('geom_s%d.mat', is)), 'w_L', 'TS_L', 'w_sv2_R', 'TS_sv2_R');

            n_rdef = numel(ray_defs);
            B_in = zeros(nin, 1 + 2*numel(r0_pairs) + 2*n_rdef*nm + n_rdef); cp = 0;
            raw_n_r = double(real(sum(Cs_n, 2)));
            IS_L.RAW_R0(:,1,is) = IS_L.RAW_R0(:,1,is) + raw_s_l;
            IS_R.RAW_R0(:,1,is) = IS_R.RAW_R0(:,1,is) + single(raw_s_r);
            IN_R.RAW_R0(:,1,is) = IN_R.RAW_R0(:,1,is) + single(raw_n_r);
            cp = cp + 1; B_in(:,cp) = raw_n_r;

            for ip = 1:numel(r0_pairs)
                gk = r0_pairs{ip}{2}; wL = SG.w_L.(gk);
                B_in(:, cp+1) = double(real(sum(wL .* Cs_s, 2)));
                B_in(:, cp+2) = double(real(sum(wL .* Cs_n, 2)));
                cp = cp + 2;
            end

            icache = struct();
            for id = 1:n_rdef
                rd = ray_defs{id}; gk = rd{2}; tn = rd{3}; sf_v = single(rd{4}); is_iq = rd{5};
                wL = SG.w_L.(gk); ivL = iv_L_all{is}.(gk)(:, jf);
                for im = 1:nm
                    ck = sprintf('%s_%s_%d', gk, tn, im);
                    if ~isfield(icache, ck)
                        [aL,cL,pL] = interp_tab_s(tabs.(tn), SG.TS_L.(gk) / single(ms(im)), single(dxg), numel(xg));
                        icache.(ck) = {aL,cL,pL};
                    end
                    tL = icache.(ck);
                    if is_iq
                        HL = (tL{1} + sf_v*tL{2}.*tL{3}) ./ (single(1) + sf_v*tL{2});
                    else
                        HL = (tL{1} + (sf_v*tL{2} + ivL).*tL{3}) ./ (single(1) + sf_v*tL{2} + ivL);
                    end
                    wh = wL .* HL;
                    B_in(:, cp+1) = double(real(sum(wh .* Cs_s, 2)));
                    B_in(:, cp+2) = double(real(sum(wh .* Cs_n, 2)));
                    cp = cp + 2;
                    if is == 1 && im == m1_idx
                        H0 = (tL{1} + sf_v*tL{2}.*tL{3}) ./ (single(1) + sf_v*tL{2});
                        cp = cp + 1; B_in(:, cp) = double(real(sum((wL .* H0) .* Cs_s, 2)));
                    end
                end
            end
            clear icache
            Bo = single(core.laplacian_norm_2d_batch(B_in(:, 1:cp), v_in_2d, P.dx, f));
            clear B_in
            cp = 1; IN_L.RAW_R0(:,1,is) = IN_L.RAW_R0(:,1,is) + Bo(:,1);
            for ip = 1:numel(r0_pairs)
                nm_p = r0_pairs{ip}{1};
                IS_L.(nm_p)(:,1,is) = IS_L.(nm_p)(:,1,is) + Bo(:, cp+1);
                IN_L.(nm_p)(:,1,is) = IN_L.(nm_p)(:,1,is) + Bo(:, cp+2);
                cp = cp + 2;
            end
            for id = 1:n_rdef
                ok = ray_defs{id}{1};
                for im = 1:nm
                    IS_L.(ok)(:,im,is) = IS_L.(ok)(:,im,is) + Bo(:, cp+1);
                    IN_L.(ok)(:,im,is) = IN_L.(ok)(:,im,is) + Bo(:, cp+2);
                    cp = cp + 2;
                    if is == 1 && im == m1_idx
                        cp = cp + 1; IS_nf0_L.(ok) = IS_nf0_L.(ok) + double(Bo(:, cp));
                    end
                end
            end
            clear Bo

            % Focused NoLap companion ablation (strictly independent NoLap blind dip!)
            wR = SG.w_sv2_R; tsR = SG.TS_sv2_R; ivR = iv_R_sv2(:, jf, is);
            IS_R.SoftDSA_Bent_v2_R0(:,1,is) = IS_R.SoftDSA_Bent_v2_R0(:,1,is) + real(sum(wR .* Cs_s, 2));
            IN_R.SoftDSA_Bent_v2_R0(:,1,is) = IN_R.SoftDSA_Bent_v2_R0(:,1,is) + real(sum(wR .* Cs_n, 2));
            nl_ops = {{'SoftDSA_Bent_v2_W1b20_18','T0',single(s20)}, ...
                      {'SoftDSA_Bent_v2_UQW1b_18','Ta0',single(s_ray_floor)}, ...
                      {'SoftDSA_Bent_v2_UQWSym20_18','Ta050',single(s20)}};
            for inl = 1:3
                kn = nl_ops{inl}{1}; tn = nl_ops{inl}{2}; sf_v = nl_ops{inl}{3};
                for im = 1:nm
                    [aR,cR,pR] = interp_tab_s(tabs.(tn), tsR / single(ms(im)), single(dxg), numel(xg));
                    HR = (aR + (sf_v*cR + ivR).*pR) ./ (single(1) + sf_v*cR + ivR);
                    whR = wR .* HR;
                    IS_R.(kn)(:,im,is) = IS_R.(kn)(:,im,is) + real(sum(whR .* Cs_s, 2));
                    IN_R.(kn)(:,im,is) = IN_R.(kn)(:,im,is) + real(sum(whR .* Cs_n, 2));
                end
            end
            clear SG Cs_n
        end
        clear Lm Um Pm Qm Rm Us_c Cs_s
        if mod(jf, 8) == 0 || jf == 1 || jf == nf
            fprintf('  [%s] Ray freq %2d/%d (%.2f Hz, %.1f min)\n', mname, jf, nf, f, toc(t_uq)/60);
        end
    end
    time_uq = toc(t_uq);
    tmpf = [ray_chk '.tmp'];
    save(tmpf, 'IS_L', 'IN_L', 'IS_nf0_L', 'IS_R', 'IN_R', 'time_uq', '-v7.3', '-mat');
    movefile(tmpf, ray_chk, 'f');
end

%% PHASE 4: Active 15/20/25 dB Wave-Equation Q-RTM (ZERO dormant s70 floor! Resumable per m!)
we_keys = {'WE_Q_Adj','WE_Q_DispOnly','SoftDSA_WE_DispOnly','WE_QRTM_Unreg','WE_QRTM_ZhuLP', ...
           'WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25','WE_QRTM_Reg15_Blind', ...
           'SoftDSA_WE_QRTM_Reg15','SoftDSA_WE_QRTM_Reg20','SoftDSA_WE_QRTM_Reg25', ...
           'SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b', ...
           'SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind','WE_Disp_UQWSym20_18'};
unw_keys = {'WE_Q_Adj','WE_Q_DispOnly','WE_QRTM_Unreg','WE_QRTM_ZhuLP','WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25'};
for k = 1:numel(we_keys)
    IS_L.(we_keys{k}) = zeros(nin, nm, n_seeds, 'single');
    IN_L.(we_keys{k}) = zeros(nin, nm, n_seeds, 'single');
end
xg_we = linspace(0, 0.35, 1201); dxg_we = xg_we(2);
ws_diag = struct();
time_we = 0.0;

% Preload ONLY sv2 weights for all 5 seeds (5 * 32 MB = 160 MB) for fast WE-QRTM gating!
w_sv2_L = cell(1, n_seeds);
for is = 1:n_seeds
    SG = load(fullfile(gdir, sprintf('geom_s%d.mat', is)), 'w_L');
    w_sv2_L{is} = SG.w_L.sv2; clear SG
end

for im = 1:nm
    m_tag = sprintf('m_%03d', round(ms(im) * 100));
    wmf = fullfile(chk_dir, ['we_' m_tag '.mat']);
    if isfile(wmf)
        SW = load(wmf);
        for k = 1:numel(we_keys)
            kn = we_keys{k};
            IS_L.(kn)(:, im, :) = SW.IS_m.(kn);
            IN_L.(kn)(:, im, :) = SW.IN_m.(kn);
        end
        if im == m1_idx
            fn_nf = fieldnames(SW.nf0_m);
            for k = 1:numel(fn_nf), IS_nf0_L.(fn_nf{k}) = SW.nf0_m.(fn_nf{k}); end
        end
        ws_diag.(m_tag) = SW.ws_m;
        time_we = time_we + SW.t_m;
        clear SW
        fprintf('  [%s] Loaded cached WE-QRTM %s\n', mname, m_tag);
        continue;
    end

    t_m0 = tic;
    Q_est = ms(im) * Q_mig_base;
    fprintf('[%s] Phase 4: Active 15/20/25 dB WE-QRTM %s (m=%.2f, %d freqs)...\n', mname, m_tag, ms(im), nf);
    IS_m = struct(); IN_m = struct(); nf0_m = struct();
    for k = 1:numel(we_keys)
        IS_m.(we_keys{k}) = zeros(nin, 1, n_seeds, 'single');
        IN_m.(we_keys{k}) = zeros(nin, 1, n_seeds, 'single');
    end
    nf_we_names = {'SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b', ...
                   'SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind','WE_Disp_UQWSym20_18'};
    for k = 1:numel(nf_we_names), nf0_m.(nf_we_names{k}) = zeros(nin, 1, 'double'); end
    ws15_med_f = []; ws20_med_f = []; ws25_med_f = []; ws15b_med_f = [];

    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
        D_vi = double(D_vi_all(:,:,jf));

        % Solve disp, comp, att with chunked adjoint solves (<= 2*88 cols -> low RAM!)
        [Us_d, V_ds, V_dn_all] = solve_mode_chunked(core, v_mig, Q_est, f, fref, P, 'disp', 0.0, b_src, irec, D_vi, N_unit_all(:,:,jf,:), sig_n, lin, w);
        [Us_c, V_cs, V_cn_all] = solve_mode_chunked(core, v_mig, Q_est, f, fref, P, 'comp', 1.0, b_src, irec, D_vi, N_unit_all(:,:,jf,:), sig_n, lin, w);
        [Us_a, V_as, V_an_all] = solve_mode_chunked(core, v_mig, Q_est, f, fref, P, 'att',  1.0, b_src, irec, D_vi, N_unit_all(:,:,jf,:), sig_n, lin, w);

        % Clean b_WE2 ([Oracle-b], M5a)
        r_src = abs(Us_d) ./ max(abs(Us_c), single(1e-30));
        r_rec = abs(V_ds) ./ max(abs(V_cs), single(1e-30));
        b_WE2 = min(max(r_src .* r_rec, single(1e-6)), single(1.0));
        b2 = b_WE2.^2;
        s15s = single(s15); s20s = single(s20); s25s = single(s25);
        ws15 = b2 ./ (b2 + s15s); ws20 = b2 ./ (b2 + s20s); ws25 = b2 ./ (b2 + s25s);
        if f >= 14.0 && f <= 23.0
            ws15_med_f(end+1) = double(median(ws15(w_deep_mask, :), 'all')); %#ok<AGROW>
            ws20_med_f(end+1) = double(median(ws20(w_deep_mask, :), 'all')); %#ok<AGROW>
            ws25_med_f(end+1) = double(median(ws25(w_deep_mask, :), 'all')); %#ok<AGROW>
        end
        if f <= 17.0, wz_lp = single(1.0); elseif f >= 22.0, wz_lp = single(0.0);
        else, wz_lp = single(0.5 * (1.0 + cos(pi * (f - 17.0) / 5.0))); end

        cds = real(Us_d .* V_ds); ccs = real(Us_c .* V_cs); cas = real(Us_a .* V_as);
        ts_we = min(max(-log(b_WE2) / single(pi * f), single(0.0)), single(xg_we(end) - 1e-6));
        T5_amp = core.uq_tab_rel(f, xg_we, sig, 0.50, f, false);
        [A5a, C5a, ~] = interp_tab_s(T5_amp, ts_we, single(dxg_we), numel(xg_we));
        A5a = real(A5a); C5a = real(C5a);

        sig_unw = double([sum(cas,2), sum(cds,2), sum(ccs,2), sum(wz_lp*ccs+(1-wz_lp)*cds,2), ...
                          sum(ws15.*ccs+(1-ws15).*cds,2), sum(ws20.*ccs+(1-ws20).*cds,2), sum(ws25.*ccs+(1-ws25).*cds,2)]);
        sig_unw_L = single(core.laplacian_norm_2d_batch(sig_unw, v_in_2d, P.dx, f));
        clear sig_unw

        for is = 1:n_seeds
            wL = w_sv2_L{is}; ivL = iv_L_all{is}.sv2(:, jf);
            V_dn = V_dn_all(:,:,is); V_cn = V_cn_all(:,:,is); V_an = V_an_all(:,:,is);
            cdn = real(Us_d .* V_dn); ccn = real(Us_c .* V_cn); can = real(Us_a .* V_an);

            % Blind smoothed noisy-receiver b_WE2 (box 62.5 m = 5 px, fixes M5a!)
            p_dt = movmean(movmean(reshape(abs(V_ds + V_dn).^2, P.nzi, P.nxi, ns), 5, 1), 5, 2);
            p_ct = movmean(movmean(reshape(abs(V_cs + V_cn).^2, P.nzi, P.nxi, ns), 5, 1), 5, 2);
            r_rec_b = sqrt(reshape(p_dt, nin, ns) ./ max(reshape(p_ct, nin, ns), single(1e-30)));
            clear p_dt p_ct
            b_blind = min(max(r_src .* r_rec_b, single(1e-6)), single(1.0));
            b2b = b_blind.^2; ws15b = b2b ./ (b2b + s15s);
            if is == 1 && f >= 14.0 && f <= 23.0
                ws15b_med_f(end+1) = double(median(ws15b(w_deep_mask, :), 'all')); %#ok<AGROW>
            end

            ws_w15 = b2  ./ (b2  + s15s + b2  .* ivL);
            ws_w20 = b2  ./ (b2  + s20s + b2  .* ivL);
            ws_w25 = b2  ./ (b2  + s25s + b2  .* ivL);
            ws_b15 = b2b ./ (b2b + s15s + b2b .* ivL);
            ws_b20 = b2b ./ (b2b + s20s + b2b .* ivL);
            HhL = (A5a + s20s * C5a + ivL) ./ (single(1) + s20s * C5a + ivL);

            for iu = 1:7
                IS_m.(unw_keys{iu})(:,1,is) = IS_m.(unw_keys{iu})(:,1,is) + sig_unw_L(:,iu);
            end
            has_nf = (is == 1 && im == m1_idx);
            W_in = zeros(nin, 29 + 6*has_nf);
            W_in(:,1) = double(sum(can,2)); W_in(:,2) = double(sum(cdn,2)); W_in(:,3) = double(sum(ccn,2));
            W_in(:,4) = double(sum(wz_lp*ccn+(1-wz_lp)*cdn,2));
            W_in(:,5) = double(sum(ws15.*ccn+(1-ws15).*cdn,2));
            W_in(:,6) = double(sum(ws20.*ccn+(1-ws20).*cdn,2));
            W_in(:,7) = double(sum(ws25.*ccn+(1-ws25).*cdn,2));
            W_in(:,8) = double(sum(ws15b.*ccs+(1-ws15b).*cds,2));
            W_in(:,9) = double(sum(ws15b.*ccn+(1-ws15b).*cdn,2));
            g_defs = { ...
                {'SoftDSA_WE_DispOnly',             cds, cdn}, ...
                {'SoftDSA_WE_QRTM_Reg15',           ws15.*ccs+(1-ws15).*cds, ws15.*ccn+(1-ws15).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg20',           ws20.*ccs+(1-ws20).*cds, ws20.*ccn+(1-ws20).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg25',           ws25.*ccs+(1-ws25).*cds, ws25.*ccn+(1-ws25).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg15_W1b',       ws_w15.*ccs+(1-ws_w15).*cds, ws_w15.*ccn+(1-ws_w15).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg20_W1b',       ws_w20.*ccs+(1-ws_w20).*cds, ws_w20.*ccn+(1-ws_w20).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg25_W1b',       ws_w25.*ccs+(1-ws_w25).*cds, ws_w25.*ccn+(1-ws_w25).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg15_W1b_Blind', ws_b15.*ccs+(1-ws_b15).*cds, ws_b15.*ccn+(1-ws_b15).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg20_W1b_Blind', ws_b20.*ccs+(1-ws_b20).*cds, ws_b20.*ccn+(1-ws_b20).*cdn}, ...
                {'WE_Disp_UQWSym20_18',             HhL.*cds, HhL.*cdn}};
            cp = 9;
            for igd = 1:10
                W_in(:,cp+1) = double(sum(wL .* g_defs{igd}{2}, 2));
                W_in(:,cp+2) = double(sum(wL .* g_defs{igd}{3}, 2));
                cp = cp + 2;
            end
            if has_nf
                Hh0 = (A5a + s20s * C5a) ./ (single(1) + s20s * C5a);
                nf_mats = {ws15.*ccs+(1-ws15).*cds, ws20.*ccs+(1-ws20).*cds, ws25.*ccs+(1-ws25).*cds, ...
                           ws15.*ccs+(1-ws15).*cds, ws20.*ccs+(1-ws20).*cds, Hh0.*cds};
                for infd = 1:6
                    cp = cp + 1; W_in(:,cp) = double(sum(wL .* nf_mats{infd}, 2));
                end
            end
            Wo = single(core.laplacian_norm_2d_batch(W_in, v_in_2d, P.dx, f)); clear W_in
            for iu = 1:7, IN_m.(unw_keys{iu})(:,1,is) = IN_m.(unw_keys{iu})(:,1,is) + Wo(:,iu); end
            IS_m.WE_QRTM_Reg15_Blind(:,1,is) = IS_m.WE_QRTM_Reg15_Blind(:,1,is) + Wo(:,8);
            IN_m.WE_QRTM_Reg15_Blind(:,1,is) = IN_m.WE_QRTM_Reg15_Blind(:,1,is) + Wo(:,9);
            cp = 9;
            for igd = 1:10
                kn = g_defs{igd}{1};
                IS_m.(kn)(:,1,is) = IS_m.(kn)(:,1,is) + Wo(:,cp+1);
                IN_m.(kn)(:,1,is) = IN_m.(kn)(:,1,is) + Wo(:,cp+2);
                cp = cp + 2;
            end
            if has_nf
                for infd = 1:6
                    cp = cp + 1; nf0_m.(nf_we_names{infd}) = nf0_m.(nf_we_names{infd}) + double(Wo(:,cp));
                end
            end
            clear Wo g_defs
        end
        clear Us_d V_ds V_dn_all Us_c V_cs V_cn_all Us_a V_as V_an_all cds ccs cas
        if mod(jf, 16) == 0 || jf == 1 || jf == nf
            fprintf('  [%s %s] WE freq %2d/%d (%.2f Hz, %.1f min)\n', mname, m_tag, jf, nf, f, toc(t_m0)/60);
        end
    end
    t_m = toc(t_m0);
    ws_m = struct('ws15_med', median(ws15_med_f), 'ws20_med', median(ws20_med_f), ...
                  'ws25_med', median(ws25_med_f), 'ws15_blind_med', median(ws15b_med_f));
    tmpf = [wmf '.tmp'];
    save(tmpf, 'IS_m', 'IN_m', 'nf0_m', 'ws_m', 't_m', '-v7.3', '-mat');
    movefile(tmpf, wmf, 'f');
    for k = 1:numel(we_keys)
        kn = we_keys{k};
        IS_L.(kn)(:, im, :) = IS_m.(kn);
        IN_L.(kn)(:, im, :) = IN_m.(kn);
    end
    if im == m1_idx
        for k = 1:numel(nf_we_names), IS_nf0_L.(nf_we_names{k}) = nf0_m.(nf_we_names{k}); end
    end
    ws_diag.(m_tag) = ws_m;
    time_we = time_we + t_m;
    clear IS_m IN_m nf0_m
end

%% PHASE 5: Multi-Seed Scoring (with TRIPLE E_amp: noisy T2, noise-unbiased S2, NF0!)
ref_L = core.prep_image(I_ref_lap, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_R = core.prep_image(I_ref_raw, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_L_hf = core.highpass_kz(ref_L, P.dx, 7.0); % scaled for 4.4-24 Hz Marmousi-II band
ref_R_hf = core.highpass_kz(ref_R, P.dx, 7.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf_L = log10(rms_w(ref_L, W_targ) / max(rms_w(ref_L, W_flank), 1e-30));
ref_rcf_R = log10(rms_w(ref_R, W_targ) / max(rms_w(ref_R, W_flank), 1e-30));

nf0_keys = [cellfun(@(c) c{1}, ray_defs, 'UniformOutput', false), ...
    {'SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b', ...
     'SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind','WE_Disp_UQWSym20_18'}];
reg_keys = {'WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25','WE_QRTM_Reg15_Blind', ...
            'SoftDSA_WE_QRTM_Reg15','SoftDSA_WE_QRTM_Reg20','SoftDSA_WE_QRTM_Reg25', ...
            'SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b', ...
            'SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind'};

[res_L, nf_L, act_L] = score_marm_branch(IS_L, IN_L, IS_nf0_L, ref_L, ref_L_hf, ref_rcf_L, ...
    mnames, nf0_keys, reg_keys, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core, true);
[res_R, ~, ~] = score_marm_branch(IS_R, IN_R, struct(), ref_R, ref_R_hf, ref_rcf_R, ...
    nolap_keys, {}, {}, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core, false);

hero = 'SoftDSA_Bent_v2_UQWSym20_18';
paired = struct();
comp_list = {'SoftDSA_Bent_v2_UQW1b_18', 'SoftDSA_Bent_v2_UQW1b20_18', 'SoftDSA_Bent_v2_W1b_18', ...
             'SoftDSA_Bent_v2_W1b20_18', 'SoftDSA_Bent_v2_UQWSym_18', 'SoftDSA_Bent_v2_UQWSym20_MU_18', ...
             'SoftDSA_Str_UQWSym20_18', 'SoftDSA_Str_Cone18_UQWSym20_18', 'SoftDSA_Bent_v2_NoCone_UQWSym20_18', ...
             'SoftDSA_WE_QRTM_Reg15_W1b', 'SoftDSA_WE_QRTM_Reg15_W1b_Blind', 'DSA_Bent_v1_UQW1b_18'};
for ic = 1:numel(comp_list)
    ck = comp_list{ic};
    paired.(['vs_' ck]) = struct( ...
        'E1_mean',      paired_stats(res_L.(hero).E1_seed_mean,      res_L.(ck).E1_seed_mean,      true), ...
        'E1_m_lo',      paired_stats(res_L.(hero).E1_seed_m_lo,      res_L.(ck).E1_seed_m_lo,      true), ...
        'E1_m1',        paired_stats(res_L.(hero).E1_seed_m1,        res_L.(ck).E1_seed_m1,        true), ...
        'E_amp_m1',     paired_stats(res_L.(hero).Eamp_seed_m1,      res_L.(ck).Eamp_seed_m1,      false), ...
        'E_amp_all',    paired_stats(res_L.(hero).Eamp_seed_mean,    res_L.(ck).Eamp_seed_mean,    false), ...
        'E_amp_sig_m1', paired_stats(res_L.(hero).Eamp_sig_seed_m1,  res_L.(ck).Eamp_sig_seed_m1,  false), ...
        'E_amp_sig_all',paired_stats(res_L.(hero).Eamp_sig_seed_mean,res_L.(ck).Eamp_sig_seed_mean,false));
end

% Save seed-1 2D image sections for publication figures
sec_fn = fullfile(marm_dir, ['plot_sec_' mname '.mat']);
img_ref_L       = single(ref_L);
img_raw_L       = single(core.prep_image(IS_L.RAW_R0(:,1,1)+IN_L.RAW_R0(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_sym20_m1    = single(core.prep_image(IS_L.(hero)(:,m1_idx,1)+IN_L.(hero)(:,m1_idx,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_sym20_mlo   = single(core.prep_image(IS_L.(hero)(:,1,1)+IN_L.(hero)(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_uq1_m1      = single(core.prep_image(IS_L.SoftDSA_Bent_v2_UQW1b_18(:,m1_idx,1)+IN_L.SoftDSA_Bent_v2_UQW1b_18(:,m1_idx,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_uq1_mlo     = single(core.prep_image(IS_L.SoftDSA_Bent_v2_UQW1b_18(:,1,1)+IN_L.SoftDSA_Bent_v2_UQW1b_18(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_w1b20_mlo   = single(core.prep_image(IS_L.SoftDSA_Bent_v2_W1b20_18(:,1,1)+IN_L.SoftDSA_Bent_v2_W1b20_18(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_we15_m1     = single(core.prep_image(IS_L.SoftDSA_WE_QRTM_Reg15_W1b(:,m1_idx,1)+IN_L.SoftDSA_WE_QRTM_Reg15_W1b(:,m1_idx,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_we15_mlo    = single(core.prep_image(IS_L.SoftDSA_WE_QRTM_Reg15_W1b(:,1,1)+IN_L.SoftDSA_WE_QRTM_Reg15_W1b(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
img_we_unreg_mlo= single(core.prep_image(IS_L.WE_QRTM_Unreg(:,1,1)+IN_L.WE_QRTM_Unreg(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
vp_in = single(v_true(P.in{1}, P.in{2})); qt_in = single(Q_true(P.in{1}, P.in{2})); qm_in = single(Q_mig_base(P.in{1}, P.in{2}));
save(sec_fn, 'z_in','x_in','vp_in','qt_in','qm_in','img_ref_L','img_raw_L','img_sym20_m1','img_sym20_mlo', ...
     'img_uq1_m1','img_uq1_mlo','img_w1b20_mlo','img_we15_m1','img_we15_mlo','img_we_unreg_mlo', '-v7');

out = struct( ...
    'model', mname, 'q_err_desc', q_desc, 'cfg_preset', cfg_preset, ...
    'license_attribution', 'Official AGL/SEG Elastic Marmousi-II (Martin, Wiley & Marfurt, 2006, TLE, doi:10.1190/1.2172306), CC BY 4.0', ...
    'archive_sha256', 'b6fe8d10ce6a6dfadf203a8d0e1a040ce9f2c6cb52c1366193d35113d61797fe', ...
    'grid', struct('nzi', P.nzi, 'nxi', P.nxi, 'dx_m', P.dx, 'npml', P.npml, 'nshot', ns, 'dx_shot_m', 50.0, 'nrec', nr, 'f_range_hz', [freqs(1), freqs(end)], 'df_hz', freqs(2)-freqs(1), 'n_freq', nf, 'fref_hz', fref), ...
    'bg_sub_mode', 'viscoacoustic_bg_Qtrue_exact_diving_cancel', ...
    'forward_solver', 'independent_8th_order_4SLS_GSLS_FD', 'gsls_4sls_accuracy', gsls_acc, ...
    'tstar_solver', 'additive_factored_eikonal_central_fd', ...
    'nolap_blind_dip_independent', true, 'n_methods', numel(mnames), ...
    'n_seeds', n_seeds, 'eval_seeds', eval_seeds, 'cal_seed', cal_seed, ...
    'target_raw_snr_dB', target_snr_dB, 'eff_data_snr_db', eff_data_snr_db, 'm', ms, ...
    'we_reg_params', struct('s15', s15, 's20', s20, 's25', s25, 'dormant_s70_removed_from_we_qrtm', true, ...
        'oracle_b_methods', {{'WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25','SoftDSA_WE_QRTM_Reg15','SoftDSA_WE_QRTM_Reg20','SoftDSA_WE_QRTM_Reg25','SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b'}}, ...
        'blind_b_methods',  {{'WE_QRTM_Reg15_Blind','SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind'}}), ...
    'dip_stats_lap', aggregate_struct_cells(dip_stats_L), 'dip_stats_nolap', aggregate_struct_cells(dip_stats_R), ...
    'xmir_stats_lap', aggregate_struct_cells(xmir_stats_L), ...
    'noise_acc_lap', aggregate_struct_cells(noise_acc_L), 'noise_acc_nolap', aggregate_struct_cells(noise_acc_R), ...
    'compute_cost', struct('time_fd_gsls_gen_s', time_fd_gen, 'time_eik_s', time_eik, ...
        'time_acoustic_s', time_ac, 'time_uq_eval_s', time_uq, 'time_we_qrtm_s', time_we, ...
        'acoustic_LU_total', nf, 'we_qrtm_LU_per_m', 3*nf, 'we_qrtm_LU_total_all_m', 3*nf*nm, ...
        'lu_speedup_ratio_all_m', 3.0*nm), ...
    'we_reg_activation_lap', struct('ws_quantiles', ws_diag, 'deltas', act_L), ...
    'NoiseFree_m1_lap', nf_L, 'W_deep_lap', res_L, 'W_deep_nolap_subset', res_R, ...
    'paired_stats_lap', paired, 'elapsed_s', toc(t_all));

fprintf('  [%s DONE] Hero E1=%.4f m_lo=%.4f (vs W1b20 %+.4f, vs W1b %+.4f, vs WE15_W1b %+.4f) | Eamp_sig(m1)=%.4f (UQW1b=%.4f)\n', ...
    mname, res_L.(hero).E1_mean, res_L.(hero).E1_m_lo_mean, ...
    res_L.(hero).E1_m_lo_mean - res_L.SoftDSA_Bent_v2_W1b20_18.E1_m_lo_mean, ...
    res_L.(hero).E1_m_lo_mean - res_L.SoftDSA_Bent_v2_W1b_18.E1_m_lo_mean, ...
    res_L.(hero).E1_m_lo_mean - res_L.SoftDSA_WE_QRTM_Reg15_W1b.E1_m_lo_mean, ...
    res_L.(hero).E_amp_sig_m1_mean, res_L.SoftDSA_Bent_v2_UQW1b_18.E_amp_sig_m1_mean);
end

function [Us, Vs, Vn_all] = solve_mode_chunked(core, v_mig, Q_est, f, fref, P, mode, w_amp, b_src, irec, D_vi, N_unit_jf, sig_n, lin, w)
ns = size(D_vi, 2); n_seeds = size(N_unit_jf, 4); nin = numel(lin); N = P.nz * P.nx;
vc = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, mode, w_amp);
[L, U, Pp, Qq, R] = lu(core.helm_op_visco(vc, v_mig, f, P));
Ub = core.solve_helm_shot(L, U, Pp, Qq, R, b_src);
Us = single(conj(Ub(lin, :)) * w^2); clear Ub
bs = zeros(N, ns); bs(irec, :) = D_vi;
Vt = core.solve_helm_adj(L, U, Pp, Qq, R, bs, P.dx); clear bs
Vs = single(Vt(lin, :)); clear Vt
Vn_all = complex(zeros(nin, ns, n_seeds, 'single'));
for is = 1:n_seeds
    bn = zeros(N, ns); bn(irec, :) = sig_n * double(N_unit_jf(:, :, 1, is));
    Vt = core.solve_helm_adj(L, U, Pp, Qq, R, bn, P.dx); clear bn
    Vn_all(:, :, is) = single(Vt(lin, :)); clear Vt
end
clear L U Pp Qq R
end

function [A, C, P_] = interp_tab_s(T, ts_mat, dxg, ntab)
ta = single(T.A(:)); tc = single(T.C(:)); tp = single(T.P(:));
u = min(max(ts_mat / dxg, single(0.0)), single(ntab - 2.0001));
i0 = floor(u); ww = u - i0; omw = single(1.0) - ww;
idx = int32(i0) + int32(1);
A  = ta(idx) .* omw + ta(idx + 1) .* ww;
C  = tc(idx) .* omw + tc(idx + 1) .* ww;
P_ = tp(idx) .* omw + tp(idx + 1) .* ww;
end

function [W_res, NF_res, act_out] = score_marm_branch(IS, IN, IS_nf0, ref_2d, ref_hf, ref_rcf, ...
    mnames, nf0_keys, reg_keys, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core, do_act)
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
if do_act
    nm_u = size(IS.WE_QRTM_Unreg, 2);
    T_unreg = zeros(numel(iz_w), numel(ix_w), nm_u, n_seeds, 'single');
    for is = 1:n_seeds
        for c = 1:nm_u
            Tu = core.prep_image(IS.WE_QRTM_Unreg(:,c,is)+IN.WE_QRTM_Unreg(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            T_unreg(:,:,c,is) = single(Tu(iz_w, ix_w));
        end
    end
end
W_res = struct(); NF_res = struct(); rl2_map = struct();
for k = 1:numel(mnames)
    key = mnames{k}; Sm = IS.(key); Nm = IN.(key); nc = size(Sm, 2); c_m1 = min(m1_idx, nc);
    if do_act
        if ismember(key, nf0_keys)
            S_m1 = core.prep_image(IS_nf0.(key), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        else
            S_m1 = core.prep_image(Sm(:, c_m1, 1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        end
        S_m1_hf = core.highpass_kz(S_m1, P.dx, 7.0);
        NF_res.(key) = struct('E1', core.score_e1(S_m1, ref_2d, iz_w, ix_w), ...
            'E1_HF', core.score_e1(S_m1_hf, ref_hf, iz_w, ix_w), ...
            'E_amp', abs(log10(rms_w(S_m1, W_targ)/max(rms_w(S_m1, W_flank),1e-30)) - ref_rcf));
    end
    e1_m = zeros(n_seeds, nc); e1h_m = e1_m; eamp_m = e1_m; eamp_s = e1_m; snr_m = e1_m; smf_m = e1_m; rl2_m = e1_m;
    for is = 1:n_seeds
        for c = 1:nc
            S2 = core.prep_image(Sm(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            N2 = core.prep_image(Nm(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            T2 = S2 + N2; Th = core.highpass_kz(T2, P.dx, 7.0);
            e1_m(is,c)   = core.score_e1(T2, ref_2d, iz_w, ix_w);
            e1h_m(is,c)  = core.score_e1(Th, ref_hf, iz_w, ix_w);
            snr_m(is,c)  = 10*log10(sum(S2(iz_w,ix_w).^2,'all') / max(sum(N2(iz_w,ix_w).^2,'all'), 1e-30));
            eamp_m(is,c) = abs(log10(rms_w(T2, W_targ)/max(rms_w(T2, W_flank),1e-30)) - ref_rcf);
            eamp_s(is,c) = abs(log10(rms_w(S2, W_targ)/max(rms_w(S2, W_flank),1e-30)) - ref_rcf);
            smf_m(is,c)  = core.steep_smile_frac(T2(ovb_z, ovb_x), P.dx, 35.0, 3.0, 25.0);
            if do_act && ismember(key, reg_keys)
                Tw = T2(iz_w, ix_w); Tu = double(T_unreg(:,:,c,is));
                rl2_m(is,c) = norm(Tw(:) - Tu(:)) / max(norm(Tu(:)), 1e-30);
            end
        end
    end
    if do_act && ismember(key, reg_keys), rl2_map.(key) = rl2_m; end
    e1_sm = mean(e1_m, 2); e1h_sm = mean(e1h_m, 2);
    ea_sm = mean(eamp_m, 2); eas_sm = mean(eamp_s, 2); snr_sm = mean(snr_m, 2); smf_sm = mean(smf_m, 2);
    W_res.(key) = struct( ...
        'E1_by_m_mean', mean(e1_m, 1), 'E1_by_m_std', std(e1_m, 0, 1), ...
        'E1_seed_mean', e1_sm', 'E1_seed_m_lo', e1_m(:,1)', 'E1_seed_m1', e1_m(:,c_m1)', ...
        'E1_mean', mean(e1_sm), 'E1_std', std(e1_sm, 0), ...
        'E1_m_lo_mean', mean(e1_m(:,1)), 'E1_m_lo_std', std(e1_m(:,1), 0), ...
        'E1_m1_mean', mean(e1_m(:,c_m1)), 'E1_m1_std', std(e1_m(:,c_m1), 0), ...
        'E1_HF_mean', mean(e1h_sm), 'E1_HF_std', std(e1h_sm, 0), ...
        'E_amp_by_m_mean', mean(eamp_m, 1), 'Eamp_seed_mean', ea_sm', 'Eamp_seed_m1', eamp_m(:,c_m1)', ...
        'E_amp_mean', mean(ea_sm), 'E_amp_std', std(ea_sm, 0), ...
        'E_amp_m1_mean', mean(eamp_m(:,c_m1)), 'E_amp_m1_std', std(eamp_m(:,c_m1), 0), ...
        'E_amp_sig_by_m_mean', mean(eamp_s, 1), 'Eamp_sig_seed_mean', eas_sm', 'Eamp_sig_seed_m1', eamp_s(:,c_m1)', ...
        'E_amp_sig_mean', mean(eas_sm), 'E_amp_sig_std', std(eas_sm, 0), ...
        'E_amp_sig_m1_mean', mean(eamp_s(:,c_m1)), 'E_amp_sig_m1_std', std(eamp_s(:,c_m1), 0), ...
        'SNR_img_dB_mean', mean(snr_sm), 'SNR_img_dB_std', std(snr_sm, 0), ...
        'Smile_Frac_mean', mean(smf_sm), 'Smile_Frac_std', std(smf_sm, 0));
end
act_out = struct();
if do_act
    e1_unr_m = W_res.WE_QRTM_Unreg.E1_by_m_mean;
    for ik = 1:numel(reg_keys)
        rk = reg_keys{ik}; d_e1 = W_res.(rk).E1_by_m_mean - e1_unr_m; rl2_mean = mean(rl2_map.(rk), 1);
        act_out.(rk) = struct('delta_E1_by_m', d_e1, 'abs_delta_E1_m_lo', abs(d_e1(1)), 'abs_delta_E1_m1', abs(d_e1(m1_idx)), ...
            'rel_L2_by_m_mean', rl2_mean, 'rel_L2_m_lo_mean', rl2_mean(1), 'rel_L2_m1_mean', rl2_mean(m1_idx));
    end
end
end

function ps = paired_stats(a, b, higher_is_better)
d = double(a(:)) - double(b(:)); n = numel(d); md = mean(d); sd = std(d, 0); se = sd / sqrt(max(n, 1));
if se > 1e-15, tval = md / se; elseif abs(md) <= 1e-15, tval = 0.0; else, tval = sign(md) * 1e6; end
if higher_is_better, wins = sum(d > 0); else, wins = sum(d < 0); end
ps = struct('mean_diff', md, 'std_diff', sd, 'se_diff', se, 't_stat', tval, 'wins', wins, 'n', n);
end

function agg = aggregate_struct_cells(sc)
flds = fieldnames(sc{1}); agg = struct();
for i = 1:numel(flds)
    fn = flds{i}; vals = cellfun(@(s) double(s.(fn)), sc);
    agg.([fn '_mean']) = mean(vals); agg.([fn '_std']) = std(vals, 0); agg.([fn '_seeds']) = vals;
end
end
