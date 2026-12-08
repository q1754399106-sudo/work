function run_wp2_volve45_248_v3(nthreads)
% WP-2 Volve 4-45 Hz 248-Shot (165 freqs, z >= 2200 m zero-clip) Zero-LU Coupling — Route 1 v3
% Uses single-frequency cached lookup tables (uq_rtm_v3_fast.m, bit-exact 0.0 vs
% uq_rtm_coupling_core.m) and selective MAT variable loading for ~8-10x speedup.
% Evaluates 24 focused zero-omission methods with BOTH Balanced Paired Split-Half (PSH)
% and Independent Source-Array Split-Half (ASH) + 5-pt m_rel=[0.6,0.85,1.0,1.2,1.4] on core chains,
% plus exact same_eval (xg_old vs xg_ext) drift verification.

if nargin < 1 || isempty(nthreads), nthreads = 10; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
arc_dir = fullfile(res_dir, 'v1_prereg_archive');
if ~isfolder(arc_dir), mkdir(arc_dir); end

addpath('c:\Users\qq175\Downloads\研究\uq_rtm_geophysics_20261126\scripts');
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p1_geophysics_20261202\scripts');
addpath('c:\Users\qq175\Downloads\研究\bayes_q_rtm_coupling_20261207\scripts');
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);

core  = uq_rtm_p1_core();
ccore = uq_rtm_coupling_core();
fcore = uq_rtm_v3_fast();
v3    = uqw1b_v3_core();
cfg   = core.default_cfg('field_obc');

cache248 = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
p1_dir   = 'D:\tmp_uqrtm_geophys_20261126\p1_248';
well_dir = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';

man = jsondecode(fileread(fullfile(res_dir, 'wp2_v3_manifest.json')));

P = load_fld_ro_light(cache248);
ns = P.nshot; nf = numel(P.f); f_run = P.f;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2}); nin = numel(Zi);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
vmig_in_2d = P.vmig(P.in{1}, P.in{2});

wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
rm = wres_mask(:); am = anc_mask(:);
z_vec = Zin(:);
deep_shift_mask = (z_vec >= 2200.0);

iz_res_sub = find(z_in >= 2400.0 & z_in <= 3400.0);
z_res_sub  = z_in(iz_res_sub); nzi_rsub = numel(iz_res_sub);
rsub_2d    = false(P.nzi, P.nxi); rsub_2d(iz_res_sub, :) = true;
rsub_mask  = rsub_2d(:); nrsub = nnz(rsub_mask);
wz_res_sub = (z_res_sub >= cfg.res_z_m(1) & z_res_sub <= cfg.res_z_m(2));
wx_res     = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));

iz_ovb_sub = find(z_in >= 1420.0 & z_in <= 2580.0);
z_ovb_sub  = z_in(iz_ovb_sub); nzi_osub = numel(iz_ovb_sub);
osub_2d    = false(P.nzi, P.nxi); osub_2d(iz_ovb_sub, :) = true;
osub_mask  = osub_2d(:); nosub = nnz(osub_mask);
wz_ovb_sub = (z_ovb_sub >= cfg.ovb_z_m(1) & z_ovb_sub <= cfg.ovb_z_m(2));

%% 1) Anchor shift & zero-clip audit across dsa & sray (preserving exact max_ts_old_all!)
mu_S = load(fullfile(cache248, 'mu_info_248.mat'), 'mu_info');
mu_info = mu_S.mu_info; clear mu_S
max_ts_old_all = max([mu_info.dsa.max_ts, mu_info.sa.max_ts, mu_info.dray.max_ts, mu_info.sray.max_ts]);

G_dsa_m  = load(fullfile(cache248, 'geom_dsa.mat'),  'phi_eff');
G_sray_m = load(fullfile(cache248, 'geom_sray.mat'), 'phi_soft');
phi_eff = G_dsa_m.phi_eff; phi_soft = G_sray_m.phi_soft; clear G_dsa_m G_sray_m
tf_file = fullfile(cache248, 'tfields_248.mat');
Sf = load(tf_file, 'F_eik'); F_eik = Sf.F_eik; clear Sf
am_idx = find(am);
TS_am = struct();
TS_am.dsa  = compute_ts_am_str(Xin(am_idx), Zin(am_idx), P.z(P.src_iz), 90.0, P.src_x, phi_eff(am_idx), F_eik, Zi(am_idx), Xi(am_idx), P.nz, P.nx);
St = load(tf_file, 'T_eik'); T_eik = St.T_eik; clear St
TS_am.sray = compute_ts_am_ray(Xin(am_idx), Zin(am_idx), z_in, vmig_in_2d, P.z(P.src_iz), 90.0, P.src_x, phi_soft(am_idx), T_eik, F_eik, P.in{1}, P.in{2}, Zi(am_idx), Xi(am_idx), P.nz, P.nx, P.dx, am_idx);
clear T_eik F_eik phi_eff phi_soft

mu_old = struct(); tanc_diag = struct();
g_active = {'dsa', 'sray'};
for ig = 1:2
    gn = g_active{ig};
    mu_old.(gn) = mu_info.(gn).mu;
    G = load(fullfile(cache248, ['geom_' gn '.mat']), 'w', 'TS_rel', 'tanc');
    t_old = double(G.tanc);
    t_new = core.weighted_median(TS_am.(gn), G.w(am_idx, :), cfg.w_floor);
    dt_shift = t_old - t_new;
    z2200_clip = mean(G.TS_rel(deep_shift_mask, :) <= 0, 'all');
    tres_wmed = core.weighted_median(double(G.TS_rel(rm, :)) + t_old, G.w(rm, :), cfg.w_floor);
    clear G
    tanc_diag.(gn) = struct('tanc_old_ms', t_old*1e3, 'tanc_new_wmed_ms', t_new*1e3, ...
        'dt_res_new_ms', (tres_wmed - t_new)*1e3, 'z2200_zero_clip_frac', z2200_clip);
    fprintf('  [V45 %4s] tanc: %.3f->%.3f ms | dt_res=%.3f ms | clip(z>=2200)=%.6f\n', ...
        gn, t_old*1e3, t_new*1e3, (tres_wmed-t_new)*1e3, z2200_clip);
    ds_s = single(dt_shift);
    mu_info.(gn).mu(deep_shift_mask)      = mu_info.(gn).mu(deep_shift_mask)      + ds_s;
    mu_info.(gn).mu_odd(deep_shift_mask)  = mu_info.(gn).mu_odd(deep_shift_mask)  + ds_s;
    mu_info.(gn).mu_even(deep_shift_mask) = mu_info.(gn).mu_even(deep_shift_mask) + ds_s;
    mu_info.(gn).mu_p1(deep_shift_mask)   = mu_info.(gn).mu_p1(deep_shift_mask)   + ds_s;
    mu_info.(gn).mu_p2(deep_shift_mask)   = mu_info.(gn).mu_p2(deep_shift_mask)   + ds_s;
    mu_info.(gn).max_ts = mu_info.(gn).max_ts + dt_shift;
end
clear TS_am

ms_5 = [0.6, 0.85, 1.0, 1.2, 1.4];
xmax_old = 1.05 * max_ts_old_all / min(ms_5) + 1e-6;
max_ts_new_all = max([mu_info.dsa.max_ts, mu_info.sray.max_ts, max_ts_old_all * 1.15]);
xmax_needed = 1.05 * max_ts_new_all / 0.25 + 1e-6;
[xg_ext, xg_old, dxg_old] = ccore.make_extended_xg(xmax_old, xmax_needed, 1201);
xg_bit_exact = isequal(xg_ext(1:numel(xg_old)), xg_old);
fprintf('  xg_ext: n_old=%d, n_ext=%d, dxg=%.9e, bit_exact=%d\n', numel(xg_old), numel(xg_ext), dxg_old, xg_bit_exact);

%% 2) Pass 2A: EB-v2 priors & PSAE for dsa and sray (single read of J0/If1/If3)
priors = struct();
for ig = 1:2
    gn = g_active{ig};
    I_all = zeros(nin, nf, 'single'); If1_all = I_all; If3_all = I_all; S_anc = zeros(1, nf);
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), ['J0_' gn], ['If1_' gn], ['If3_' gn]);
        If = real(D.(['J0_' gn])); I_all(:,jf) = If; If1_all(:,jf) = D.(['If1_' gn]); If3_all(:,jf) = D.(['If3_' gn]);
        S_anc(jf) = rms(double(If(am)));
    end
    [iv1, iv3] = core.band_inv_snr_hann(I_all, If1_all, If3_all, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [iv_eb, w_eb, ~] = core.est_eb_v2(iv1, iv3, mu_info.(gn).n_eff, 1e-3);
    psae = v3.fit_psae_variants(f_run, S_anc, [6.0, 38.0], 25.0);
    priors.(gn) = struct('iv_eb', iv_eb, 'w_eb', w_eb, 'psae', psae);
    clear I_all If1_all If3_all iv1 iv3
end
fprintf('  Pass 2A EB-v2 priors done in %.1fs\n', toc(t_all));

%% 3) Define 24 focused zero-omission jobs
s70 = single(ccore.gain_s_local(70.0));
s20 = single(ccore.gain_s_local(20.0));

s2_d  = man.source2_seq079_self.volve45_dsa.x2win.estimators;
s2_d4 = man.source2_seq079_self.volve45_dsa.x4win.estimators;
s2_s  = man.source2_seq079_self.volve45_sray.x2win.estimators;
b1_d = s2_d.BayesT_1p_v3;  b2_d = s2_d.BayesT_2p_v3;  bl_d = s2_d.BayesT_2p_v2_legacy_floor015;
b1_s = s2_s.BayesT_1p_v3;  b2_s = s2_s.BayesT_2p_v3;
qg = @(st) ternary_inf(logical(st.hard95_active), double(st.Q_hat));
t5 = man.source1_external_t5_v3;

jobs = { ...
    {'dsa_R0_Eq',                        'dsa',  Inf,          0.0,              0.00, s70, 0.0,                'r0',   false, 'baseline_R0_Eq'}; ...
    {'sray_R0_Eq',                       'sray', Inf,          0.0,              0.00, s70, 0.0,                'r0',   false, 'baseline_R0_Eq'}; ...
    {'dsa_PH_Q120',                      'dsa',  120.0,        0.0,              0.00, s70, 0.0,                'ph',   false, 'baseline_Q120'}; ...
    {'dsa_W1b_Q120',                     'dsa',  120.0,        0.0,              0.00, s70, 0.0,                'eb',   true,  'baseline_Q120'}; ...
    {'dsa_UQW1b_Q120',                   'dsa',  120.0,        cfg.sig,          0.00, s70, 0.0,                'eb',   true,  'baseline_Q120'}; ...
    {'dsa_UQWSym20_Q120',                'dsa',  120.0,        cfg.sig,          0.50, s20, 0.0,                'eb',   true,  'baseline_Q120'}; ...
    {'sray_UQWSym20_Q120',               'sray', 120.0,        cfg.sig,          0.50, s20, 0.0,                'eb',   true,  'baseline_Q120'}; ...
    % Legacy v2 false-shutdown comparator
    {'S2_dsa_v2_Legacy_Hard95_Gated',    'dsa',  qg(bl_d),     bl_d.sigma_lnQ,   0.50, s20, bl_d.c2_guard_1e3,  'eb',   false, 'legacy_v2_floor015_hard95'}; ...
    % v3 1-param BayesT_1p_v3 chain (5-pt m_rel!)
    {'S2_dsa_v3_1p_IQ70_Qhat',           'dsa',  b1_d.Q_hat,   0.0,              0.00, s70, 0.0,                'zero', true,  'src2_v3_1p_2w'}; ...
    {'S2_dsa_v3_1p_W1b_Qhat',            'dsa',  b1_d.Q_hat,   0.0,              0.00, s70, 0.0,                'eb',   true,  'src2_v3_1p_2w'}; ...
    {'S2_dsa_v3_1p_UQW_Adapt',           'dsa',  b1_d.Q_hat,   b1_d.sigma_lnQ,   0.00, s70, 0.0,                'eb',   true,  'src2_v3_1p_2w'}; ...
    {'S2_dsa_v3_1p_Sym20_sig0447',       'dsa',  b1_d.Q_hat,   cfg.sig,          0.50, s20, 0.0,                'eb',   true,  'src2_v3_1p_2w'}; ...
    {'S2_dsa_v3_1p_Sym20_Gated',         'dsa',  qg(b1_d),     b1_d.sigma_lnQ,   0.50, s20, 0.0,                'eb',   true,  'src2_v3_1p_2w_hard95_HERO'}; ...
    % v3 2-param BayesT_2p_v3 stepwise chain (5-pt m_rel!)
    {'S2_dsa_v3_2p_IQ70_Qhat',           'dsa',  b2_d.Q_hat,   0.0,              0.00, s70, 0.0,                'zero', true,  'src2_v3_2p_2w'}; ...
    {'S2_dsa_v3_2p_W1b_Qhat',            'dsa',  b2_d.Q_hat,   0.0,              0.00, s70, 0.0,                'eb',   true,  'src2_v3_2p_2w'}; ...
    {'S2_dsa_v3_2p_UQW_Adapt_Bent',      'dsa',  b2_d.Q_hat,   b2_d.sigma_lnQ,   0.00, s70, b2_d.c2_guard_1e3,  'eb',   true,  'src2_v3_2p_2w'}; ...
    {'S2_dsa_v3_2p_Sym20_sig0447',       'dsa',  b2_d.Q_hat,   cfg.sig,          0.50, s20, 0.0,                'eb',   true,  'src2_v3_2p_2w'}; ...
    {'S2_dsa_v3_2p_Sym20_Adapt_NoGate',  'dsa',  b2_d.Q_hat,   b2_d.sigma_lnQ,   0.50, s20, b2_d.c2_guard_1e3,  'eb',   true,  'src2_v3_2p_2w_nogate'}; ...
    {'S2_dsa_v3_2p_Sym20_Bent_Gated',    'dsa',  qg(b2_d),     b2_d.sigma_lnQ,   0.50, s20, b2_d.c2_guard_1e3,  'eb',   true,  'src2_v3_2p_2w_hard95_HERO'}; ...
    % Secondary geometry (sray, 5-pt m_rel!)
    {'S2_sray_v3_1p_Sym20_Gated',        'sray', qg(b1_s),     b1_s.sigma_lnQ,   0.50, s20, 0.0,                'eb',   true,  'src2_v3_1p_sray_hard95'}; ...
    {'S2_sray_v3_2p_Sym20_Bent_Gated',   'sray', qg(b2_s),     b2_s.sigma_lnQ,   0.50, s20, b2_s.c2_guard_1e3,  'eb',   true,  'src2_v3_2p_sray_hard95'}; ...
    {'S2_sray_v3_2p_W1b_Qhat',           'sray', b2_s.Q_hat,   0.0,              0.00, s70, 0.0,                'eb',   true,  'src2_v3_2p_sray'}; ...
    % Alternative estimators + 4-win + external Source 1 (T5b/T5d v3)
    {'S2_dsa_v3_OLS_Sym20',              'dsa',  s2_d.OLS_SR.Q_hat, s2_d.OLS_SR.sigma_lnQ, 0.50, s20, 0.0, 'eb', false, 'src2_v3_ols'}; ...
    {'S2_dsa_v3_Repo_Sym20',             'dsa',  s2_d.Repo_SR.Q_hat, s2_d.Repo_SR.sigma_lnQ, 0.50, s20, 0.0, 'eb', false, 'src2_v3_repo'}; ...
    {'S2_dsa_v3_Huber_Sym20_Bent',       'dsa',  s2_d.Huber_Quad_SR_v3.Q_hat, s2_d.Huber_Quad_SR_v3.sigma_lnQ, 0.50, s20, s2_d.Huber_Quad_SR_v3.c2_guard_1e3, 'eb', false, 'src2_v3_huber'}; ...
    {'S2_dsa_v3_2p_4win_Sym20_Bent',     'dsa',  s2_d4.BayesT_2p_v3.Q_hat, s2_d4.BayesT_2p_v3.sigma_lnQ, 0.50, s20, s2_d4.BayesT_2p_v3.c2_guard_1e3, 'eb', false, 'src2_v3_2p_4w'}; ...
    {'S1_T5b_BayT_v3t_Sym20_Bent',       'dsa',  t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v3_tight.Q_hat, t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v3_tight.sigma_lnQ, 0.50, s20, t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v3_tight.c2_guard_1e3, 'eb', false, 'src1_T5b_BayT_v3t'}; ...
    {'S1_T5b_RNPE_v3_Sym20_Bent',        'dsa',  t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v3.Q_hat,                 t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v3.sigma_lnQ,                 0.50, s20, t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v3.c2_guard_1e3,                 'eb', false, 'src1_T5b_RNPE_v3'}; ...
    {'S1_T5d_BayT_v3t_Sym20_Bent',       'dsa',  t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v3_tight.Q_hat, t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v3_tight.sigma_lnQ, 0.50, s20, t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v3_tight.c2_guard_1e3, 'eb', false, 'src1_T5d_BayT_v3t'}; ...
    {'S1_T5d_RNPE_v3_Sym20_Bent',        'dsa',  t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v3.Q_hat,                 t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v3.sigma_lnQ,                 0.50, s20, t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v3.c2_guard_1e3,                 'eb', false, 'src1_T5d_RNPE_v3'}};

rm_in_rsub = wres_mask(iz_res_sub, :); rm_in_rsub = rm_in_rsub(:);
RAW_R0_rsub = zeros(nrsub, 1);

bands = {'full', 'mid', 'hf'};
nj = numel(jobs);
Jr = cell(nj, 1); Jo = cell(nj, 1); Jspec = zeros(nj, nf);
JP1 = cell(nj, 3); JP2 = cell(nj, 3); JSo = cell(nj, 3); JSe = cell(nj, 3);
for ij = 1:nj
    nc = 1 + 4 * jobs{ij}{9};
    Jr{ij} = zeros(nrsub, nc); Jo{ij} = zeros(nosub, nc);
    for ib = 1:3
        JP1{ij, ib} = zeros(nrsub, nc); JP2{ij, ib} = zeros(nrsub, nc);
        JSo{ij, ib} = zeros(nrsub, nc); JSe{ij, ib} = zeros(nrsub, nc);
    end
end
% Quick same_eval parity accumulator for xg_old vs xg_ext on DSA_UQW1b_Q120 overburden
LC_old_uqw = zeros(nosub, 5);
LC_ext_uqw = zeros(nosub, 5);
cache_max_diff = 0.0;

zr_iv = zeros(nrsub, 1, 'single'); zo_iv = zeros(nosub, 1, 'single'); ph_iv = Inf;
need_vars = {'I_raw_f', ...
    'J0_dsa','J1_dsa','J0p1_dsa','J1p1_dsa','J0p2_dsa','J1p2_dsa','J0o_dsa','J1o_dsa','J0e_dsa','J1e_dsa', ...
    'J0_sray','J1_sray','J0p1_sray','J1p1_sray','J0p2_sray','J1p2_sray','J0o_sray','J1o_sray','J0e_sray','J1e_sray'};

fprintf('\n=== Single-Pass Fast Cached Stacking 165 Freqs (%d Methods) ===\n', nj);
for jf = 1:nf
    f = f_run(jf);
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), need_vars{:});
    RAW_R0_rsub = RAW_R0_rsub + double(D.I_raw_f(rsub_mask));
    b_flags = [true, (f >= 15.0 && f <= 28.0), (f >= 28.0 && f <= 40.0)];

    sl = struct();
    for ig = 1:2
        gn = g_active{ig};
        sl.(gn).w    = double(priors.(gn).psae.W_psae1(jf));
        sl.(gn).j0r  = D.(['J0_' gn])(rsub_mask);   sl.(gn).j1r  = D.(['J1_' gn])(rsub_mask);
        sl.(gn).j0o  = D.(['J0_' gn])(osub_mask);   sl.(gn).j1o  = D.(['J1_' gn])(osub_mask);
        sl.(gn).p10  = D.(['J0p1_' gn])(rsub_mask); sl.(gn).p11  = D.(['J1p1_' gn])(rsub_mask);
        sl.(gn).p20  = D.(['J0p2_' gn])(rsub_mask); sl.(gn).p21  = D.(['J1p2_' gn])(rsub_mask);
        sl.(gn).o0   = D.(['J0o_' gn])(rsub_mask);  sl.(gn).o1   = D.(['J1o_' gn])(rsub_mask);
        sl.(gn).e0   = D.(['J0e_' gn])(rsub_mask);  sl.(gn).e1   = D.(['J1e_' gn])(rsub_mask);
        sl.(gn).ivr  = priors.(gn).iv_eb(rsub_mask, jf);
        sl.(gn).ivo  = priors.(gn).iv_eb(osub_mask, jf);
        sl.(gn).mur  = mu_info.(gn).mu(rsub_mask);
        sl.(gn).muo  = mu_old.(gn)(osub_mask);
        sl.(gn).mp1  = mu_info.(gn).mu_p1(rsub_mask);
        sl.(gn).mp2  = mu_info.(gn).mu_p2(rsub_mask);
        sl.(gn).modd = mu_info.(gn).mu_odd(rsub_mask);
        sl.(gn).mevn = mu_info.(gn).mu_even(rsub_mask);
    end
    clear D

    % Build each distinct (sig, alpha, c2) table ONCE per frequency!
    tab_cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    for ij = 1:nj
        jb = jobs{ij};
        gn = jb{2}; qv = jb{3}; sgv = jb{4}; alpv = jb{5}; sfv = jb{6}; c2v = jb{7}; ivm = jb{8}; do5 = jb{9};
        sg = sl.(gn); wp = sg.w;
        if strcmp(ivm, 'r0') || ~isfinite(qv) || qv > 1e6
            vr  = wp * double(real(sg.j0r)); vo = wp * double(real(sg.j0o));
            vp1 = wp * double(real(sg.p10)); vp2 = wp * double(real(sg.p20));
            vso = wp * double(real(sg.o0));  vse = wp * double(real(sg.e0));
            c_mid = 1;
        else
            if do5, m_vec = ms_5 * (qv / 120.0); c_mid = 3;
            else,   m_vec = qv / 120.0;          c_mid = 1; end
            if strcmp(ivm, 'ph'), ivr = ph_iv; ivo = ph_iv;
            elseif strcmp(ivm, 'zero'), ivr = zr_iv; ivo = zo_iv;
            else, ivr = sg.ivr; ivo = sg.ivo; end
            if abs(c2v) <= 1e-12
                tkey = sprintf('nb_%.6f_%.4f', sgv, alpv);
                if isKey(tab_cache, tkey)
                    B = tab_cache(tkey); B.ms = m_vec;
                else
                    B = fcore.build_tab_bundle(ccore, f, xg_ext, m_vec, sgv, alpv, 25.0, 0.0, 120.0);
                    tab_cache(tkey) = B;
                end
            else
                B = fcore.build_tab_bundle(ccore, f, xg_ext, m_vec, sgv, alpv, 25.0, c2v, 120.0);
            end
            vr_s = fcore.eval_2moment_cached(sg.j0r, sg.j1r, sg.mur, ivr, B, sfv);
            if jf == 82 && strcmp(jb{1}, 'S2_dsa_v3_2p_Sym20_Adapt_NoGate')
                vr_ref = ccore.eval_2moment_rel_bent(sg.j0r, sg.j1r, sg.mur, ivr, f, m_vec, sgv, alpv, 25.0, xg_ext, sfv, c2v, 120.0);
                cache_max_diff = max(cache_max_diff, double(max(abs(vr_s(:) - vr_ref(:)))));
            end
            vr  = wp * double(vr_s);
            vo  = wp * double(fcore.eval_2moment_cached(sg.j0o, sg.j1o, sg.muo,  ivo, B, sfv));
            vp1 = wp * double(fcore.eval_2moment_cached(sg.p10, sg.p11, sg.mp1,  ivr, B, sfv));
            vp2 = wp * double(fcore.eval_2moment_cached(sg.p20, sg.p21, sg.mp2,  ivr, B, sfv));
            vso = wp * double(fcore.eval_2moment_cached(sg.o0,  sg.o1,  sg.modd, ivr, B, sfv));
            vse = wp * double(fcore.eval_2moment_cached(sg.e0,  sg.e1,  sg.mevn, ivr, B, sfv));
        end
        Jr{ij} = Jr{ij} + vr; Jo{ij} = Jo{ij} + vo;
        Jspec(ij, jf) = rms(vr(rm_in_rsub, c_mid));
        for ib = 1:3
            if ~b_flags(ib), continue; end
            JP1{ij, ib} = JP1{ij, ib} + vp1; JP2{ij, ib} = JP2{ij, ib} + vp2;
            JSo{ij, ib} = JSo{ij, ib} + vso; JSe{ij, ib} = JSe{ij, ib} + vse;
        end
    end

    % Verify same_eval (xg_old vs xg_ext) zero drift on DSA_UQW1b_Q120 overburden
    sd = sl.dsa;
    B_old = fcore.build_tab_bundle(ccore, f, xg_old, ms_5, cfg.sig, 0.0, 25.0, 0.0, 120.0);
    B_ext = tab_cache(sprintf('nb_%.6f_%.4f', cfg.sig, 0.0)); B_ext.ms = ms_5;
    LC_old_uqw = LC_old_uqw + sd.w * double(fcore.eval_2moment_cached(sd.j0o, sd.j1o, sd.muo, sd.ivo, B_old, s70));
    LC_ext_uqw = LC_ext_uqw + sd.w * double(fcore.eval_2moment_cached(sd.j0o, sd.j1o, sd.muo, sd.ivo, B_ext, s70));

    if mod(jf, 33) == 0 || jf == nf
        fprintf('  Stacked f=%5.2f Hz (%3d/%d, elapsed %.1fs)\n', f, jf, nf, toc(t_all));
    end
end

%% 4) Score all methods (exact parity with bayes_q_rtm_coupling_20261207)
vr_med = median(vmig_in_2d(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2), wx_res), 'all');
kfix = 2.0 * [8.0, 40.0] / vr_med * 1000.0;
A_raw_sub = core.prep_image(RAW_R0_rsub, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[kr0, ~] = core.res_band(A_raw_sub(wz_res_sub, wx_res), P.dx, 512);

w5  = core.load_well(fullfile(well_dir, 'well_F-5.bin'),  z_res_sub, x_in);
w14 = core.load_well(fullfile(well_dir, 'well_F-14.bin'), z_res_sub, x_in);
rb5_fix  = core.bp_z(w5.rw,  w5.dzw,  kfix(1), kfix(2));
rb5_r0   = core.bp_z(w5.rw,  w5.dzw,  kr0(1),  kr0(2));
rb14_fix = core.bp_z(w14.rw, w14.dzw, kfix(1), kfix(2));

fm_sl = (f_run >= 6.0 & f_run <= 38.0);
fb_hf = (f_run >= 28.0 & f_run <= 40.0);
sv_ref_dsa = Jspec(1, :);
dtau_dsa  = 120.0 * tanc_diag.dsa.dt_res_new_ms * 1e-3;
dtau_sray = 120.0 * tanc_diag.sray.dt_res_new_ms * 1e-3;

fprintf('\n=== VOLVE 4-45 Hz 248-SHOT v3 BLIND COUPLING (%d Methods) ===\n', nj);
methods = struct(); psh_all = struct(); ash_all = struct(); spec_saved = struct();
for ij = 1:nj
    jb = jobs{ij}; kn = jb{1}; gn = jb{2}; qv = jb{3}; sgv = jb{4}; c2v = jb{7}; do5 = jb{9}; tag = jb{10};
    dt_g = dtau_dsa; if strcmp(gn, 'sray'), dt_g = dtau_sray; end
    sv = Jspec(ij, :);
    st = score_v45_sub(Jr{ij}, Jo{ij}, sv, sv_ref_dsa, f_run, fm_sl, fb_hf, core, P, ...
        nzi_rsub, z_res_sub, wz_res_sub, nzi_osub, z_ovb_sub, wz_ovb_sub, wx_res, cfg, ...
        w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, qv, sgv, c2v, tag, dt_g);
    methods.(kn) = st;
    psh = score_sh_sub(JP1(ij, :), JP2(ij, :), bands, core, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg, wz_res_sub, wx_res);
    ash = score_sh_sub(JSo(ij, :), JSe(ij, :), bands, core, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg, wz_res_sub, wx_res);
    psh_all.(kn) = psh; ash_all.(kn) = ash;
    if ismember(kn, {'dsa_R0_Eq','dsa_UQWSym20_Q120','S2_dsa_v3_1p_Sym20_Gated','S2_dsa_v3_2p_Sym20_Bent_Gated','S2_dsa_v2_Legacy_Hard95_Gated','S1_T5b_RNPE_v3_Sym20_Bent','S1_T5d_BayT_v3t_Sym20_Bent'})
        spec_saved.(kn) = sv;
    end
    c_mid = 1 + 2 * do5;
    qtxt = 'Inf'; if isfinite(qv) && qv <= 1e6, qtxt = sprintf('%5.1f', qv); end
    fprintf('  %-34s | Q=%5s sl=%+.5f G=%.3fx | F5=%.4f(L0=%+.3f,%+.0fm) F14(60)=%+.3f | PSH_hf=%.4f(m0.6=%.4f) ASH_hf(m0.6)=%.4f\n', ...
        kn, qtxt, st.Res_Slope, st.G_HF_28_40, st.F5_fix(c_mid), st.F5_ZeroLag(c_mid), st.F5_BestLag_m(c_mid), ...
        st.F14_60m(c_mid), psh.coh_hf(c_mid), psh.coh_hf(1), ash.coh_hf(1));
end

sm_old = smile_vec_sub(LC_old_uqw, core, nzi_osub, P.nxi, z_ovb_sub, P.dx, cfg, wz_ovb_sub, wx_res);
sm_ext = smile_vec_sub(LC_ext_uqw, core, nzi_osub, P.nxi, z_ovb_sub, P.dx, cfg, wz_ovb_sub, wx_res);
same_eval_drift = max(abs(sm_ext - sm_old));
fprintf('  Parity: cache_max_diff=%.3e | same_eval(xg_old vs xg_ext)=%.3e\n', cache_max_diff, same_eval_drift);

out = struct( ...
    'dataset', 'volve_4_45hz_248shot_wp2_v3_closure_zerolu', ...
    'nshot', ns, 'n_freq', nf, 'deep_shift_mask_z_min_m', 2200.0, ...
    'f', f_run, 'm_rel_5', ms_5, 'v_r', vr_med, 'kfix', kfix, 'kr0', kr0, ...
    'tstar_anc_p1', tanc_diag, 'dtau_dsa_s', dtau_dsa, 'dtau_sray_s', dtau_sray, ...
    'cache_max_diff', cache_max_diff, 'same_eval_smile_drift', same_eval_drift, ...
    'xg_prefix_bit_exact', logical(xg_bit_exact), ...
    'gate_status', struct( ...
        'legacy_v2_dsa_active', logical(bl_d.hard95_active), 'legacy_v2_dsa_p', double(bl_d.p_act_used), ...
        'v3_1p_dsa_active', logical(b1_d.hard95_active), 'v3_1p_dsa_p2d', double(b1_d.p_act_2d_t), ...
        'v3_2p_dsa_active', logical(b2_d.hard95_active), 'v3_2p_dsa_p2d', double(b2_d.p_act_2d_t), ...
        'v3_1p_sray_active', logical(b1_s.hard95_active), 'v3_1p_sray_p2d', double(b1_s.p_act_2d_t), ...
        'v3_2p_sray_active', logical(b2_s.hard95_active), 'v3_2p_sray_p2d', double(b2_s.p_act_2d_t)), ...
    'methods', methods, 'paired_split_half', psh_all, 'array_split_half', ash_all, ...
    'spec_res_key', spec_saved, 'elapsed_s', toc(t_all));

fn_out = fullfile(res_dir, 'wp2_volve45_248_v3.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
copyfile(fn_out, fullfile(arc_dir, 'wp2_volve45_248_v3.json'));
fprintf('\nSaved %s in %.1fs\n', fn_out, out.elapsed_s);
end

function q = ternary_inf(flag, q_val)
if flag, q = q_val; else, q = Inf; end
end

function c = single_cc_sub(v1, v2, core, nzi_s, nxi, z_s, dx, cfg, wz_s, wx)
A1 = core.prep_image(v1, nzi_s, nxi, z_s, dx, cfg.bg_sigma_m, cfg.z_mute_m);
A2 = core.prep_image(v2, nzi_s, nxi, z_s, dx, cfg.bg_sigma_m, cfg.z_mute_m);
c = double(core.cc(A1(wz_s, wx), A2(wz_s, wx)));
end

function st = score_sh_sub(H1c, H2c, bands, core, nzi_s, nxi, z_s, dx, cfg, wz_s, wx)
nc = size(H1c{1}, 2); st = struct();
for ib = 1:3
    bn = bands{ib}; coh = zeros(1, nc);
    for c = 1:nc
        coh(c) = single_cc_sub(H1c{ib}(:, c), H2c{ib}(:, c), core, nzi_s, nxi, z_s, dx, cfg, wz_s, wx);
    end
    st.(['coh_' bn]) = coh; st.(['coh_' bn '_mean']) = mean(coh);
end
end

function smv = smile_vec_sub(Mo, core, nzi_o, nxi, z_o, dx, cfg, wz_o, wx)
nc = size(Mo, 2); smv = zeros(1, nc);
for c = 1:nc
    Ao = core.prep_image(Mo(:, c), nzi_o, nxi, z_o, dx, cfg.bg_sigma_m, cfg.z_mute_m);
    smv(c) = core.steep_smile_frac(Ao(wz_o, wx), dx, 25.0, 3.0, 40.0);
end
end

function st = score_v45_sub(Mr, Mo, sv, sv_ref, f_run, fm_sl, fb_hf, core, P, nzi_r, z_r, wz_r, nzi_o, z_o, wz_o, wx, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, qv, sgv, c2v, tag, dtau_s)
nc = size(Mr, 2);
f5_fix=zeros(1,nc); f5_fix_tr=f5_fix; f5_r0=f5_fix; f5_l0=f5_fix; f5_lag=f5_fix;
f5_80=f5_fix; f5_lag80=f5_fix; f5_80_tr=f5_fix; f5_up=f5_fix; f5_lo=f5_fix;
f14_30=f5_fix; f14_l0=f5_fix; f14_lag30=f5_fix; f14_60=f5_fix; f14_lag60=f5_fix; f14_60_tr=f5_fix;
f14_80=f5_fix; f14_80_tr=f5_fix; cen=f5_fix; smf=f5_fix;
for c = 1:nc
    A  = core.prep_image(Mr(:,c), nzi_r, P.nxi, z_r, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    Ao = core.prep_image(Mo(:,c), nzi_o, P.nxi, z_o, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5_fix(c), f5_lag(c), f5_l0(c), tr5_30, trc5] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    f5_fix_tr(c) = trc5.best_cc;
    [f5_up(c), f5_lo(c)] = core.well_tie_split(tr5_30, w5, rb5_fix, 2820.0);
    [f5_r0(c), ~, ~, ~, ~] = core.well_tie_full(A, w5, rb5_r0, P.dx, kr0(1), kr0(2), 20.0, 30.0);
    [f5_80(c), f5_lag80(c), ~, ~, trc80] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f5_80_tr(c) = trc80.best_cc;
    [f14_30(c), f14_lag30(c), f14_l0(c), ~, ~] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    [f14_60(c), f14_lag60(c), ~, ~, trc14_60] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 60.0);
    f14_60_tr(c) = trc14_60.best_cc;
    [f14_80(c), ~, ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f14_80_tr(c) = trc14_80.best_cc;
    [~, cen(c)] = core.res_band(A(wz_r, wx), P.dx, 512);
    smf(c) = core.steep_smile_frac(Ao(wz_o, wx), P.dx, 25.0, 3.0, 40.0);
end
fs = f_run(fm_sl); ls = log(max(sv(fm_sl), 1e-30));
p1 = polyfit(fs, ls, 1);
phi2 = (max(fs - 10.0, 0.0).^2) * (dtau_s / 0.8);
b2 = [ones(numel(fs),1), fs(:), phi2(:)] \ ls(:);
ghf = median(sv(fb_hf) ./ max(sv_ref(fb_hf), 1e-30));
q_rec = qv; if ~isfinite(qv) || qv > 1e6, q_rec = -1.0; end
st = struct('source_tag', tag, 'Q_use', q_rec, 'is_null_uncomp', logical(~isfinite(qv) || qv > 1e6), ...
    'sigma_lnQ', double(sgv), 'c2_guard_1e3', double(c2v), ...
    'Res_Slope', double(p1(1)), 'Res_Curv_c2_1e3', double(b2(3)*1e3), 'G_HF_28_40', double(ghf), ...
    'F5_fix', f5_fix, 'F5_fix_mean', mean(f5_fix), 'F5_fix_trunc', f5_fix_tr, 'F5_fix_trunc_mean', mean(f5_fix_tr), ...
    'F5_r0_mean', mean(f5_r0), 'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
    'F5_Lag80', f5_80, 'F5_Lag80_mean', mean(f5_80), 'F5_BestLag80_m', f5_lag80, 'F5_Lag80_trunc_mean', mean(f5_80_tr), ...
    'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
    'F14_30m', f14_30, 'F14_30m_mean', mean(f14_30), 'F14_ZeroLag', f14_l0, 'F14_BestLag30_m', f14_lag30, ...
    'F14_60m', f14_60, 'F14_60m_mean', mean(f14_60), 'F14_BestLag60_m', f14_lag60, 'F14_60m_trunc_mean', mean(f14_60_tr), ...
    'F14_80m', f14_80, 'F14_80m_mean', mean(f14_80), 'F14_80m_trunc_mean', mean(f14_80_tr), ...
    'Res_Cen', cen, 'Smile_Frac', smf);
end

function TS_am = compute_ts_am_str(xv, zv, z_src_vec, z_rec_val, xs, phi_v, F_eik, zi_v, xi_v, nz, nx)
n_am = numel(xv); ns = numel(xs); [xs_sort, ord] = sort(xs(:));
TS_am = zeros(n_am, ns, 'single'); dz_r = max(zv(:) - z_rec_val, 10.0);
xv = xv(:); zv = zv(:); phi_v = phi_v(:); zi_v = zi_v(:); xi_v = xi_v(:);
for k = 1:ns
    dz_s = max(zv - z_src_vec(k), 10.0); th_s = atan2(xv - xs(k), dz_s);
    th_r = max(min(th_s + 2.0*phi_v, deg2rad(78.0)), -deg2rad(78.0));
    xmir = xv + dz_r .* tan(th_r);
    q = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
    k0 = min(floor(q), ns - 1); ww = single(q - k0);
    a = sub2ind([nz nx ns], zi_v, xi_v, ord(k0)); b = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(n_am, 1));
    TS_am(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
end
end

function TS_am = compute_ts_am_ray(xv, zv, z_in, vmig_2d, src_z, rec_z0, src_x, phi_v, T_eik, F_eik, in1, in2, zi_v, xi_v, nz, nx, dx, am_idx)
n_am = numel(xv); ns = numel(src_x); [nzi, nxi] = size(vmig_2d); [xs_sort, ord] = sort(src_x(:));
TS_am = zeros(n_am, ns, 'single');
beta = 0.5 ./ sqrt(1 - (2*(1:7)).^(-2)); Tgl = diag(beta, 1) + diag(beta, -1);
[Vgl, Dgl] = eig(Tgl); [xgl, ogl] = sort(diag(Dgl));
gl_xi = 0.5 * (xgl + 1.0); gl_w = 0.5 * (2 * (Vgl(1, ogl)').^2);
z_col_idx = double(zi_v(:)) - double(in1(1)) + 1; x_col_idx = double(xi_v(:)) - double(in2(1)) + 1;
vmig_am = vmig_2d(sub2ind([nzi, nxi], z_col_idx, x_col_idx)); dz_r = max(double(zv(:)) - rec_z0, 10.0);
V_gl = zeros(n_am, 8, 'single'); z0_grid = z_in(1);
for q = 1:8
    zq = rec_z0 + gl_xi(q) * dz_r; fz = min(max((zq - z0_grid) / dx + 1.0, 1.0), nzi - 1e-6);
    iz0 = floor(fz); wz = fz - iz0;
    idx0 = sub2ind([nzi, nxi], iz0, x_col_idx); idx1 = sub2ind([nzi, nxi], min(iz0 + 1, nzi), x_col_idx);
    V_gl(:, q) = single(vmig_2d(idx0).*(1 - wz) + vmig_2d(idx1).*wz);
end
phi_d = double(phi_v(:)); xv_d = double(xv(:)); zv_d = double(zv(:)); zi_v = zi_v(:); xi_v = xi_v(:);
for k = 1:ns
    Tk = double(T_eik(in1, in2, k)); [dTx, dTz] = gradient(Tk, dx);
    px = dTx(am_idx); pz = max(dTz(am_idx), 1e-9); th_s = atan2(px, pz);
    near_s = hypot(xv_d - src_x(k), zv_d - src_z(k)) < 4*dx;
    if any(near_s), th_s(near_s) = atan2(xv_d(near_s) - src_x(k), max(zv_d(near_s) - src_z(k), 10.0)); end
    th_r = max(min(th_s + 2.0 * phi_d, deg2rad(76.0)), -deg2rad(76.0));
    p_ray = sin(th_r) ./ max(vmig_am, 300.0); dx_mir = zeros(n_am, 1);
    for q = 1:8
        vq = double(V_gl(:, q)); pv = max(min(p_ray .* vq, 0.965), -0.965);
        dx_mir = dx_mir + gl_w(q) * (pv ./ sqrt(1.0 - pv.^2));
    end
    xmir = xv_d + dz_r .* dx_mir;
    q_idx = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
    k0 = min(floor(q_idx), ns - 1); ww = single(q_idx - k0);
    a = sub2ind([nz nx ns], zi_v, xi_v, ord(k0)); b = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(n_am, 1));
    TS_am(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
end
end

function P = load_fld_ro_light(cdir)
M = jsondecode(fileread(fullfile(cdir, 'meta.json')));
P.dx = M.dx; P.npml = M.npml; P.nzi = M.nzi; P.nxi = M.nxi; P.nz = M.nz; P.nx = M.nx;
P.x = M.xmin + ((1:P.nx) - P.npml - 1) * P.dx; P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)}; P.f = M.f(:)'; P.nshot = M.nshot; P.ntrace = M.ntrace;
P.shot_of = double(rdc_bin(cdir, 'shot_of.bin', 'int32')); P.rec_ix = double(rdc_bin(cdir, 'rec_ix.bin', 'int32'));
P.rec_iz  = double(rdc_bin(cdir, 'rec_iz.bin',  'int32')); P.src_ix = double(rdc_bin(cdir, 'src_ix.bin', 'int32'));
P.src_iz  = double(rdc_bin(cdir, 'src_iz.bin',  'int32'));
v = rdc_bin(cdir, 'vp.bin', 'single'); P.vp = double(reshape(v, P.nx, P.nz).');
s = 50 / P.dx; h = exp(-0.5*((-ceil(3*s):ceil(3*s))/s).^2); h = h/sum(h); m = (numel(h)-1)/2;
xp = [repmat(P.vp(1,:), m, 1); P.vp; repmat(P.vp(end,:), m, 1)];
xp = [repmat(xp(:,1), 1, m), xp, repmat(xp(:,end), 1, m)];
P.vmig = conv2(h, h, xp, 'valid'); P.vmig(P.vp < 1500) = P.vp(P.vp < 1500);
P.src_x = P.x(P.src_ix);
end

function v = rdc_bin(cdir, n, t)
fid = fopen(fullfile(cdir, n)); v = fread(fid, Inf, ['*' t]); fclose(fid);
end
