function run_wp2_volve45_248_coupling(nthreads)
% WP-2 Volve 4-45 Hz 248-Shot (165 freqs, z >= 2200 m zero-clip) Zero-LU Exact Coupling
% Single-pass over f_001.mat .. f_165.mat executing:
%   - Layer A [Diagnostic Sweep]: Q_res in {80,100,120,160,200,250,300,400,Inf} + (Q_res, c2) grid
%   - Layer B [Zero-Well-Leakage Blind Coupling]: Baselines (Q=120) + Source 2 (seq079 +-300m masked)
%     stepwise chain & all 6 estimators + Source 1 (external 3D Volve T5a-T5d + historical refs)
%     with BOTH Balanced Paired Split-Half & Independent Source-Array Split-Half (m_rel = [0.6..1.4]
%     for core methods + m_rel = 1.0 for every sweep/secondary method -> 100% zero omission!).
%   - Layer C [P1_G6 Drift Elimination]: Rightward-extended legacy lookup grid xg_ext (fixed dxg_old),
%     measuring (1) same-evaluator extended-grid drift (<1e-12), (2) legacy forward-FD reproduction
%     vs goal_volve45_248shot_v3.json (<1e-12), and (3) central-FD vs legacy forward-FD difference.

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
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);

core  = uq_rtm_p1_core();
ccore = uq_rtm_coupling_core();
v3    = uqw1b_v3_core();
cfg   = core.default_cfg('field_obc');

cache248 = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
p1_dir   = 'D:\tmp_uqrtm_geophys_20261126\p1_248';
well_dir = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
leg_json = 'c:\Users\qq175\Downloads\研究\uq_rtm_geophysics_20261126\results\goal_volve45_248shot_v3.json';

man = jsondecode(fileread(fullfile(res_dir, 'wp2_coupling_manifest.json')));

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

% Sub-row windows with >= 150 m margin (> 3*bg_sigma_m = 120 m) for BIT-EXACT fast prep_image!
iz_res_sub = find(z_in >= 2400.0 & z_in <= 3400.0);
z_res_sub  = z_in(iz_res_sub);
nzi_rsub   = numel(iz_res_sub);
rsub_2d    = false(P.nzi, P.nxi); rsub_2d(iz_res_sub, :) = true;
rsub_mask  = rsub_2d(:);
nrsub      = nnz(rsub_mask);
wz_res_sub = (z_res_sub >= cfg.res_z_m(1) & z_res_sub <= cfg.res_z_m(2));
wx_res     = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));

iz_ovb_sub = find(z_in >= 1420.0 & z_in <= 2580.0);
z_ovb_sub  = z_in(iz_ovb_sub);
nzi_osub   = numel(iz_ovb_sub);
osub_2d    = false(P.nzi, P.nxi); osub_2d(iz_ovb_sub, :) = true;
osub_mask  = osub_2d(:);
nosub      = nnz(osub_mask);
wz_ovb_sub = (z_ovb_sub >= cfg.ovb_z_m(1) & z_ovb_sub <= cfg.ovb_z_m(2));

%% 1) Anchor shift & zero-clip audit across all 4 geometries (exact P1 parity)
gnames_all = {'dsa', 'sa', 'dray', 'sray'};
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
TS_am.dsa = compute_ts_am_str(Xin(am_idx), Zin(am_idx), P.z(P.src_iz), 90.0, P.src_x, phi_eff(am_idx), F_eik, Zi(am_idx), Xi(am_idx), P.nz, P.nx);
TS_am.sa  = compute_ts_am_str(Xin(am_idx), Zin(am_idx), P.z(P.src_iz), 90.0, P.src_x, zeros(numel(am_idx),1), F_eik, Zi(am_idx), Xi(am_idx), P.nz, P.nx);
St = load(tf_file, 'T_eik'); T_eik = St.T_eik; clear St
TS_am.dray = compute_ts_am_ray(Xin(am_idx), Zin(am_idx), z_in, vmig_in_2d, P.z(P.src_iz), 90.0, P.src_x, phi_eff(am_idx), T_eik, F_eik, P.in{1}, P.in{2}, Zi(am_idx), Xi(am_idx), P.nz, P.nx, P.dx, am_idx);
TS_am.sray = compute_ts_am_ray(Xin(am_idx), Zin(am_idx), z_in, vmig_in_2d, P.z(P.src_iz), 90.0, P.src_x, phi_soft(am_idx), T_eik, F_eik, P.in{1}, P.in{2}, Zi(am_idx), Xi(am_idx), P.nz, P.nx, P.dx, am_idx);
clear T_eik F_eik phi_eff phi_soft

mu_old = struct(); tanc_diag = struct();
for ig = 1:4
    gn = gnames_all{ig};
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
    if isfield(mu_info.(gn), 'mu_p1')
        mu_info.(gn).mu_p1(deep_shift_mask) = mu_info.(gn).mu_p1(deep_shift_mask) + ds_s;
        mu_info.(gn).mu_p2(deep_shift_mask) = mu_info.(gn).mu_p2(deep_shift_mask) + ds_s;
    end
    mu_info.(gn).max_ts = mu_info.(gn).max_ts + dt_shift;
end
clear TS_am

% Rightward-extended legacy lookup grid xg_ext (EXACT legacy dxg_old on nodes 1..1201!)
ms_5 = [0.6, 0.85, 1.0, 1.2, 1.4];
xmax_old = 1.05 * max_ts_old_all / min(ms_5) + 1e-6;
max_ts_new_all = max([mu_info.dsa.max_ts, mu_info.sa.max_ts, mu_info.dray.max_ts, mu_info.sray.max_ts]);
xmax_needed = 1.05 * max_ts_new_all / 0.25 + 1e-6; % covers down to Q_eff = 30 without clamping!
[xg_ext, xg_old, dxg_old] = ccore.make_extended_xg(xmax_old, xmax_needed, 1201);
fprintf('  xg_ext: n_old=%d (xmax=%.6f), n_ext=%d (xmax=%.6f), dxg=%.9e, bit_exact_prefix=%d\n', ...
    numel(xg_old), double(xg_old(end)), numel(xg_ext), double(xg_ext(end)), dxg_old, ...
    isequal(xg_ext(1:numel(xg_old)), xg_old));

%% 2) Pass 2A: EB-v2 priors & PSAE for dsa and sray (exact Nov-26 & P1 parity)
g_active = {'dsa', 'sray'};
priors = struct();
for ig = 1:numel(g_active)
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

%% 3) Define ALL Layer A + Layer B + Layer C jobs for SINGLE pass over 165 freqs
s70 = single(ccore.gain_s_local(70.0));
s20 = single(ccore.gain_s_local(20.0));

s2_d_2w = man.source2_seq079_self.volve45_dsa.x2win.estimators;
s2_d_4w = man.source2_seq079_self.volve45_dsa.x4win.estimators;
s2_s_2w = man.source2_seq079_self.volve45_sray.x2win.estimators;
bd = s2_d_2w.Bayes_StudentT_SR_v2;
bs = s2_s_2w.Bayes_StudentT_SR_v2;
q_g_d = bd.Q_hat; if ~bd.hard95_active, q_g_d = Inf; end
q_g_s = bs.Q_hat; if ~bs.hard95_active, q_g_s = Inf; end

% Job tuple: {key, gn, Q_nom, sig, alpha, s_floor, c2_guard, iv_mode, do_5m, source_tag}
jobs = { ...
    % Baselines Q=120 (5-point m_rel sweep matching P1)
    {'dsa_R0_Eq',                      'dsa',  Inf,         0.0,          0.00, s70, 0.0,             'r0',   false, 'baseline_R0_Eq'}; ...
    {'sray_R0_Eq',                     'sray', Inf,         0.0,          0.00, s70, 0.0,             'r0',   false, 'baseline_R0_Eq'}; ...
    {'dsa_PH_Q120',                    'dsa',  120.0,       0.0,          0.00, s70, 0.0,             'ph',   true,  'baseline_Q120'}; ...
    {'dsa_IQ70_Q120',                  'dsa',  120.0,       0.0,          0.00, s70, 0.0,             'zero', true,  'baseline_Q120'}; ...
    {'dsa_W1b_Q120',                   'dsa',  120.0,       0.0,          0.00, s70, 0.0,             'eb',   true,  'baseline_Q120'}; ...
    {'dsa_UQW1b_Q120',                 'dsa',  120.0,       cfg.sig,      0.00, s70, 0.0,             'eb',   true,  'baseline_Q120'}; ...
    {'dsa_UQWSym20_Q120',              'dsa',  120.0,       cfg.sig,      0.50, s20, 0.0,             'eb',   true,  'baseline_Q120'}; ...
    {'sray_UQW1b_Q120',                'sray', 120.0,       cfg.sig,      0.00, s70, 0.0,             'eb',   true,  'baseline_Q120'}; ...
    {'sray_UQWSym20_Q120',             'sray', 120.0,       cfg.sig,      0.50, s20, 0.0,             'eb',   true,  'baseline_Q120'}; ...
    % Source 2 (seq079 well-masked +-300m, 2-win Bayes_StudentT_SR_v2) full stepwise chain (5-pt m_rel!)
    {'S2_dsa_PH_Qhat',                 'dsa',  bd.Q_hat,    0.0,          0.00, s70, 0.0,             'ph',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_IQ70_Qhat',               'dsa',  bd.Q_hat,    0.0,          0.00, s70, 0.0,             'zero', true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_W1b_Qhat',                'dsa',  bd.Q_hat,    0.0,          0.00, s70, 0.0,             'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_UQW1b_Qhat_sig0447',      'dsa',  bd.Q_hat,    cfg.sig,      0.00, s70, 0.0,             'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_UQWSym20_Qhat_sig0447',   'dsa',  bd.Q_hat,    cfg.sig,      0.50, s20, 0.0,             'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_UQW_Adapt',               'dsa',  bd.Q_hat,    bd.sigma_lnQ, 0.00, s70, 0.0,             'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_UQWSym20_Adapt',          'dsa',  bd.Q_hat,    bd.sigma_lnQ, 0.50, s20, 0.0,             'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_UQW_Adapt_Bent',          'dsa',  bd.Q_hat,    bd.sigma_lnQ, 0.00, s70, bd.c2_guard_1e3, 'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_dsa_UQWSym20_Adapt_Bent',     'dsa',  bd.Q_hat,    bd.sigma_lnQ, 0.50, s20, bd.c2_guard_1e3, 'eb',   true,  'src2_BayT_v2_2w_HERO'}; ...
    {'S2_dsa_UQW_Adapt_Bent_Gated',    'dsa',  q_g_d,       bd.sigma_lnQ, 0.00, s70, bd.c2_guard_1e3, 'eb',   false, 'src2_BayT_v2_2w_hard95'}; ...
    {'S2_dsa_UQWSym20_Adapt_Bent_Gated','dsa', q_g_d,       bd.sigma_lnQ, 0.50, s20, bd.c2_guard_1e3, 'eb',   false, 'src2_BayT_v2_2w_hard95'}; ...
    % SoftDSARay mirror chain (5-pt m_rel!)
    {'S2_sray_W1b_Qhat',               'sray', bs.Q_hat,    0.0,          0.00, s70, 0.0,             'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_sray_UQW_Adapt_Bent',         'sray', bs.Q_hat,    bs.sigma_lnQ, 0.00, s70, bs.c2_guard_1e3, 'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_sray_UQWSym20_Adapt_Bent',    'sray', bs.Q_hat,    bs.sigma_lnQ, 0.50, s20, bs.c2_guard_1e3, 'eb',   true,  'src2_BayT_v2_2w'}; ...
    {'S2_sray_UQWSym20_Adapt_Bent_Gated','sray',q_g_s,      bs.sigma_lnQ, 0.50, s20, bs.c2_guard_1e3, 'eb',   false, 'src2_BayT_v2_2w_hard95'}; ...
    % Other Source 2 estimators (zero omission) + 4-win check
    {'S2_dsa_OLS_SR_Sym20',            'dsa',  s2_d_2w.OLS_SR.Q_hat,               s2_d_2w.OLS_SR.sigma_lnQ,               0.50, s20, 0.0, 'eb', false, 'src2_OLS_2w'}; ...
    {'S2_dsa_Repo_SR_Sym20',           'dsa',  s2_d_2w.Repo_SR.Q_hat,              s2_d_2w.Repo_SR.sigma_lnQ,              0.50, s20, 0.0, 'eb', false, 'src2_Repo_2w'}; ...
    {'S2_dsa_Huber_v2_Sym20_Bent',     'dsa',  s2_d_2w.Huber_Quad_SR_v2.Q_hat,     s2_d_2w.Huber_Quad_SR_v2.sigma_lnQ,     0.50, s20, s2_d_2w.Huber_Quad_SR_v2.c2_guard_1e3, 'eb', false, 'src2_Huber_v2_2w'}; ...
    {'S2_dsa_BayesT_1p_Sym20',         'dsa',  s2_d_2w.Bayes_StudentT_SR_1p.Q_hat, s2_d_2w.Bayes_StudentT_SR_1p.sigma_lnQ, 0.50, s20, 0.0, 'eb', false, 'src2_BayT_1p_2w'}; ...
    {'S2_dsa_RNPE_v2_Sym20_Bent',      'dsa',  s2_d_2w.RNPE_DR_v2_masked.Q_hat,    s2_d_2w.RNPE_DR_v2_masked.sigma_lnQ,    0.50, s20, s2_d_2w.RNPE_DR_v2_masked.c2_guard_1e3, 'eb', false, 'src2_RNPE_v2_2w'}; ...
    {'S2_dsa_BayesT_v2_4win_Sym20_Bent','dsa', s2_d_4w.Bayes_StudentT_SR_v2.Q_hat, s2_d_4w.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, s2_d_4w.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', false, 'src2_BayT_v2_4w'}; ...
    % Source 1: External 3D Volve T5a-T5d (zero seq079 leakage!)
    {'S1_T5b_BayT_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', false, 'src1_T5b_BayT_v2'}; ...
    {'S1_T5b_RNPE_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v2.c2_guard_1e3,           'eb', false, 'src1_T5b_RNPE_v2'}; ...
    {'S1_T5b_Repo_SR_Sym20',           'dsa',  man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Repo_SR.Q_hat,              man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Repo_SR.sigma_lnQ,              0.50, s20, 0.0, 'eb', false, 'src1_T5b_Repo'}; ...
    {'S1_T5b_Huber_v2_Sym20_Bent',     'dsa',  man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Huber_Quad_SR_v2.Q_hat,     man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Huber_Quad_SR_v2.sigma_lnQ,     0.50, s20, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Huber_Quad_SR_v2.c2_guard_1e3,     'eb', false, 'src1_T5b_Huber_v2'}; ...
    {'S1_T5d_BayT_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', false, 'src1_T5d_BayT_v2'}; ...
    {'S1_T5d_RNPE_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v2.c2_guard_1e3,           'eb', false, 'src1_T5d_RNPE_v2'}; ...
    {'S1_T5d_Repo_SR_Sym20',           'dsa',  man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Repo_SR.Q_hat,              man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Repo_SR.sigma_lnQ,              0.50, s20, 0.0, 'eb', false, 'src1_T5d_Repo'}; ...
    {'S1_T5d_Huber_v2_Sym20_Bent',     'dsa',  man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Huber_Quad_SR_v2.Q_hat,     man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Huber_Quad_SR_v2.sigma_lnQ,     0.50, s20, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Huber_Quad_SR_v2.c2_guard_1e3,     'eb', false, 'src1_T5d_Huber_v2'}; ...
    {'S1_T5a_BayT_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', false, 'src1_T5a_shallow'}; ...
    {'S1_T5a_RNPE_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.RNPE_DR_v2.c2_guard_1e3,           'eb', false, 'src1_T5a_shallow'}; ...
    {'S1_T5c_BayT_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', false, 'src1_T5c_shallow'}; ...
    {'S1_T5c_RNPE_v2_Sym20_Bent',      'dsa',  man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.RNPE_DR_v2.c2_guard_1e3,           'eb', false, 'src1_T5c_shallow'}; ...
    {'Hist_CWBOSR_64p6_Sym20',         'dsa',  64.6,        cfg.sig,      0.50, s20, 0.0, 'eb', false, 'hist_cwbosr_f11a'}; ...
    {'Hist_CWBOSR_90p1_Sym20',         'dsa',  90.1,        cfg.sig,      0.50, s20, 0.0, 'eb', false, 'hist_cwbosr_f1a'}; ...
    {'Hist_VSP_115p6_Sym20',           'dsa',  115.6,       0.30,         0.50, s20, 0.0, 'eb', false, 'hist_vsp_f11a'}};

% Layer A Q_res sweep (vectorized ms = Q / 120!)
q_grid = [80, 100, 120, 160, 200, 250, 300, 400, Inf];
nq = numel(q_grid); ms_q = q_grid / 120.0;
q_c2_vals = [100, 120, 160, 200, 250]; c2_vals = [0.0, 0.4, 0.8, 1.32];
qc2_list = {};
for iq = 1:numel(q_c2_vals)
    for ic = 1:numel(c2_vals)
        qc2_list{end+1} = {sprintf('Q%d_c2_%03d', q_c2_vals(iq), round(c2_vals(ic)*100)), q_c2_vals(iq), c2_vals(ic)}; %#ok<AGROW>
    end
end

% Allocate compact sub-window accumulators (BIT-EXACT inside [2600,3200] & [1600,2400]!)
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

% Layer A sweep accumulators
SW_sym_r = zeros(nrsub, nq); SW_sym_o = zeros(nosub, nq); SW_sym_sp = zeros(nq, nf);
SW_uqw_r = zeros(nrsub, nq); SW_uqw_o = zeros(nosub, nq); SW_uqw_sp = zeros(nq, nf);
SW_w1b_r = zeros(nrsub, nq); SW_w1b_o = zeros(nosub, nq); SW_w1b_sp = zeros(nq, nf);
SW_sr_r  = zeros(nrsub, nq); SW_sr_o  = zeros(nosub, nq); SW_sr_sp  = zeros(nq, nf);
SW_sym_p1 = zeros(nrsub, nq); SW_sym_p2 = zeros(nrsub, nq); % HF [28-40 Hz] paired split-half
SW_sym_so = zeros(nrsub, nq); SW_sym_se = zeros(nrsub, nq); % HF [28-40 Hz] array split-half
SW_w1b_p1 = zeros(nrsub, nq); SW_w1b_p2 = zeros(nrsub, nq);
SW_qc2_r  = zeros(nrsub, numel(qc2_list)); SW_qc2_sp = zeros(numel(qc2_list), nf);

% Layer C P1_G6 drift accumulators on osub (6 legacy methods, 5 cols)
leg_keys = {'DSA_R0_Eq_248','DSA_PH_25_248','DSA_IQ70_25_248','DSA_W1b_25_248','DSA_UQW1b_v2_25_248','SoftDSARay_UQW1b_v2_25_248'};
LC_cent_old = struct(); LC_cent_ext = struct(); LC_fwd_ext = struct();
for ik = 1:numel(leg_keys)
    lk = leg_keys{ik}; nc = 1 + 4 * ~strcmp(lk, 'DSA_R0_Eq_248');
    LC_cent_old.(lk) = zeros(nosub, nc);
    LC_cent_ext.(lk) = zeros(nosub, nc);
    LC_fwd_ext.(lk)  = zeros(nosub, nc);
end

zr_iv = zeros(nrsub, 1, 'single'); zo_iv = zeros(nosub, 1, 'single'); ph_iv = Inf;

fprintf('\n=== Single-Pass Stacking 165 Freqs (Layer A + Layer B + Layer C) ===\n');
for jf = 1:nf
    f = f_run(jf);
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)));
    RAW_R0_rsub = RAW_R0_rsub + double(D.I_raw_f(rsub_mask));
    b_flags = [true, (f >= 15.0 && f <= 28.0), (f >= 28.0 && f <= 40.0)];

    % Pre-slice dsa and sray sub-windows once per frequency
    sl = struct();
    for ig = 1:2
        gn = g_active{ig};
        sl.(gn).w   = double(priors.(gn).psae.W_psae1(jf));
        sl.(gn).j0r = D.(['J0_' gn])(rsub_mask);  sl.(gn).j1r = D.(['J1_' gn])(rsub_mask);
        sl.(gn).j0o = D.(['J0_' gn])(osub_mask);  sl.(gn).j1o = D.(['J1_' gn])(osub_mask);
        sl.(gn).p10 = D.(['J0p1_' gn])(rsub_mask); sl.(gn).p11 = D.(['J1p1_' gn])(rsub_mask);
        sl.(gn).p20 = D.(['J0p2_' gn])(rsub_mask); sl.(gn).p21 = D.(['J1p2_' gn])(rsub_mask);
        sl.(gn).o0  = D.(['J0o_' gn])(rsub_mask);  sl.(gn).o1  = D.(['J1o_' gn])(rsub_mask);
        sl.(gn).e0  = D.(['J0e_' gn])(rsub_mask);  sl.(gn).e1  = D.(['J1e_' gn])(rsub_mask);
        sl.(gn).ivr = priors.(gn).iv_eb(rsub_mask, jf);
        sl.(gn).ivo = priors.(gn).iv_eb(osub_mask, jf);
        sl.(gn).mur = mu_info.(gn).mu(rsub_mask);
        sl.(gn).muo = mu_old.(gn)(osub_mask); % unshifted legacy mu_old for step-free overburden Smile_Frac
        sl.(gn).mp1 = mu_info.(gn).mu_p1(rsub_mask);
        sl.(gn).mp2 = mu_info.(gn).mu_p2(rsub_mask);
        sl.(gn).modd= mu_info.(gn).mu_odd(rsub_mask);
        sl.(gn).mevn= mu_info.(gn).mu_even(rsub_mask);
    end
    clear D

    % --- Layer B jobs ---
    for ij = 1:nj
        jb = jobs{ij};
        gn = jb{2}; qv = jb{3}; sgv = jb{4}; alpv = jb{5}; sfv = jb{6}; c2v = jb{7}; ivm = jb{8}; do5 = jb{9};
        sg = sl.(gn); wp = sg.w;
        if strcmp(ivm, 'r0') || ~isfinite(qv) || qv > 1e6
            vr  = wp * double(real(sg.j0r));
            vo  = wp * double(real(sg.j0o));
            vp1 = wp * double(real(sg.p10)); vp2 = wp * double(real(sg.p20));
            vso = wp * double(real(sg.o0));  vse = wp * double(real(sg.e0));
            c_mid = 1;
        else
            if do5, m_vec = ms_5 * (qv / 120.0); c_mid = 3;
            else,   m_vec = qv / 120.0;          c_mid = 1; end
            if strcmp(ivm, 'ph'), ivr = ph_iv; ivo = ph_iv;
            elseif strcmp(ivm, 'zero'), ivr = zr_iv; ivo = zo_iv;
            else, ivr = sg.ivr; ivo = sg.ivo; end
            vr  = wp * double(ccore.eval_2moment_rel_bent(sg.j0r, sg.j1r, sg.mur,  ivr, f, m_vec, sgv, alpv, 25.0, xg_ext, sfv, c2v, 120.0));
            vo  = wp * double(ccore.eval_2moment_rel_bent(sg.j0o, sg.j1o, sg.muo,  ivo, f, m_vec, sgv, alpv, 25.0, xg_ext, sfv, c2v, 120.0));
            vp1 = wp * double(ccore.eval_2moment_rel_bent(sg.p10, sg.p11, sg.mp1,  ivr, f, m_vec, sgv, alpv, 25.0, xg_ext, sfv, c2v, 120.0));
            vp2 = wp * double(ccore.eval_2moment_rel_bent(sg.p20, sg.p21, sg.mp2,  ivr, f, m_vec, sgv, alpv, 25.0, xg_ext, sfv, c2v, 120.0));
            vso = wp * double(ccore.eval_2moment_rel_bent(sg.o0,  sg.o1,  sg.modd, ivr, f, m_vec, sgv, alpv, 25.0, xg_ext, sfv, c2v, 120.0));
            vse = wp * double(ccore.eval_2moment_rel_bent(sg.e0,  sg.e1,  sg.mevn, ivr, f, m_vec, sgv, alpv, 25.0, xg_ext, sfv, c2v, 120.0));
        end
        Jr{ij} = Jr{ij} + vr; Jo{ij} = Jo{ij} + vo;
        Jspec(ij, jf) = rms(vr(rm_in_rsub, c_mid));
        for ib = 1:3
            if ~b_flags(ib), continue; end
            JP1{ij, ib} = JP1{ij, ib} + vp1; JP2{ij, ib} = JP2{ij, ib} + vp2;
            JSo{ij, ib} = JSo{ij, ib} + vso; JSe{ij, ib} = JSe{ij, ib} + vse;
        end
    end

    % --- Layer A Q_res sweep ---
    sd = sl.dsa; ss = sl.sray;
    vs  = sd.w * double(ccore.eval_2moment_rel_bent(sd.j0r, sd.j1r, sd.mur, sd.ivr, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
    vu  = sd.w * double(ccore.eval_2moment_rel_bent(sd.j0r, sd.j1r, sd.mur, sd.ivr, f, ms_q, cfg.sig, 0.00, 25.0, xg_ext, s70, 0.0, 120.0));
    vw  = sd.w * double(ccore.eval_2moment_rel_bent(sd.j0r, sd.j1r, sd.mur, sd.ivr, f, ms_q, 0.0,     0.00, 25.0, xg_ext, s70, 0.0, 120.0));
    vsr = ss.w * double(ccore.eval_2moment_rel_bent(ss.j0r, ss.j1r, ss.mur, ss.ivr, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
    SW_sym_r = SW_sym_r + vs; SW_uqw_r = SW_uqw_r + vu; SW_w1b_r = SW_w1b_r + vw; SW_sr_r = SW_sr_r + vsr;
    SW_sym_sp(:, jf) = sqrt(mean(vs(rm_in_rsub, :).^2, 1))';
    SW_uqw_sp(:, jf) = sqrt(mean(vu(rm_in_rsub, :).^2, 1))';
    SW_w1b_sp(:, jf) = sqrt(mean(vw(rm_in_rsub, :).^2, 1))';
    SW_sr_sp(:, jf)  = sqrt(mean(vsr(rm_in_rsub, :).^2, 1))';
    SW_sym_o = SW_sym_o + sd.w * double(ccore.eval_2moment_rel_bent(sd.j0o, sd.j1o, sd.muo, sd.ivo, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
    SW_uqw_o = SW_uqw_o + sd.w * double(ccore.eval_2moment_rel_bent(sd.j0o, sd.j1o, sd.muo, sd.ivo, f, ms_q, cfg.sig, 0.00, 25.0, xg_ext, s70, 0.0, 120.0));
    SW_w1b_o = SW_w1b_o + sd.w * double(ccore.eval_2moment_rel_bent(sd.j0o, sd.j1o, sd.muo, sd.ivo, f, ms_q, 0.0,     0.00, 25.0, xg_ext, s70, 0.0, 120.0));
    SW_sr_o  = SW_sr_o  + ss.w * double(ccore.eval_2moment_rel_bent(ss.j0o, ss.j1o, ss.muo, ss.ivo, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
    if b_flags(3) % HF [28-40 Hz]
        SW_sym_p1 = SW_sym_p1 + sd.w * double(ccore.eval_2moment_rel_bent(sd.p10, sd.p11, sd.mp1,  sd.ivr, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
        SW_sym_p2 = SW_sym_p2 + sd.w * double(ccore.eval_2moment_rel_bent(sd.p20, sd.p21, sd.mp2,  sd.ivr, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
        SW_sym_so = SW_sym_so + sd.w * double(ccore.eval_2moment_rel_bent(sd.o0,  sd.o1,  sd.modd, sd.ivr, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
        SW_sym_se = SW_sym_se + sd.w * double(ccore.eval_2moment_rel_bent(sd.e0,  sd.e1,  sd.mevn, sd.ivr, f, ms_q, cfg.sig, 0.50, 25.0, xg_ext, s20, 0.0, 120.0));
        SW_w1b_p1 = SW_w1b_p1 + sd.w * double(ccore.eval_2moment_rel_bent(sd.p10, sd.p11, sd.mp1,  sd.ivr, f, ms_q, 0.0,     0.00, 25.0, xg_ext, s70, 0.0, 120.0));
        SW_w1b_p2 = SW_w1b_p2 + sd.w * double(ccore.eval_2moment_rel_bent(sd.p20, sd.p21, sd.mp2,  sd.ivr, f, ms_q, 0.0,     0.00, 25.0, xg_ext, s70, 0.0, 120.0));
    end
    for iq = 1:numel(qc2_list)
        qv_c = qc2_list{iq}{2}; cv_c = qc2_list{iq}{3};
        vq = sd.w * double(ccore.eval_2moment_rel_bent(sd.j0r, sd.j1r, sd.mur, sd.ivr, f, qv_c/120.0, cfg.sig, 0.50, 25.0, xg_ext, s20, cv_c, 120.0));
        SW_qc2_r(:, iq) = SW_qc2_r(:, iq) + vq;
        SW_qc2_sp(iq, jf) = rms(vq(rm_in_rsub));
    end

    % --- Layer C P1_G6 Drift Verification (xg_old vs xg_ext, central vs legacy fwd FD) ---
    LC_cent_old.DSA_R0_Eq_248 = LC_cent_old.DSA_R0_Eq_248 + sd.w * double(real(sd.j0o));
    LC_cent_ext.DSA_R0_Eq_248 = LC_cent_ext.DSA_R0_Eq_248 + sd.w * double(real(sd.j0o));
    LC_fwd_ext.DSA_R0_Eq_248  = LC_fwd_ext.DSA_R0_Eq_248  + sd.w * double(real(sd.j0o));

    lc_defs = { ...
        {'DSA_PH_25_248',              sd, ph_iv,  0.0,     'PH'}; ...
        {'DSA_IQ70_25_248',            sd, zo_iv,  0.0,     'IQ70'}; ...
        {'DSA_W1b_25_248',             sd, sd.ivo, 0.0,     'WIENER'}; ...
        {'DSA_UQW1b_v2_25_248',        sd, sd.ivo, cfg.sig, 'UQW1B_SINGLE'}; ...
        {'SoftDSARay_UQW1b_v2_25_248', ss, ss.ivo, cfg.sig, 'UQW1B_SINGLE'}};
    for il = 1:numel(lc_defs)
        ld = lc_defs{il}; lk = ld{1}; s_ = ld{2}; iv_ = ld{3}; sg_ = ld{4}; fm_ = ld{5};
        LC_cent_old.(lk) = LC_cent_old.(lk) + s_.w * double(ccore.eval_2moment_rel_bent(s_.j0o, s_.j1o, s_.muo, iv_, f, ms_5, sg_, 0.0, 25.0, xg_old, s70, 0.0, 120.0));
        LC_cent_ext.(lk) = LC_cent_ext.(lk) + s_.w * double(ccore.eval_2moment_rel_bent(s_.j0o, s_.j1o, s_.muo, iv_, f, ms_5, sg_, 0.0, 25.0, xg_ext, s70, 0.0, 120.0));
        if strcmp(fm_, 'PH') || strcmp(fm_, 'IQ70')
            iv_leg = s_.ivo;
        else
            iv_leg = iv_;
        end
        LC_fwd_ext.(lk) = LC_fwd_ext.(lk) + s_.w * ccore.eval_2mom_legacy_fwd(s_.j0o, s_.j1o, s_.muo, iv_leg, f, ms_5, sg_, 25.0, xg_ext, s70, fm_);
    end

    if mod(jf, 33) == 0 || jf == nf
        fprintf('  Stacked f=%5.2f Hz (%3d/%d, elapsed %.1fs)\n', f, jf, nf, toc(t_all));
    end
end

%% 4) Score All Layer B, Layer A, and Layer C results (100% Zero Omission)
vr = median(vmig_in_2d(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2), wx_res), 'all');
kfix = 2.0 * [8.0, 40.0] / vr * 1000.0;
A_raw_sub = core.prep_image(RAW_R0_rsub, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[kr0, ~] = core.res_band(A_raw_sub(wz_res_sub, wx_res), P.dx, 512);

w5  = core.load_well(fullfile(well_dir, 'well_F-5.bin'),  z_res_sub, x_in);
w14 = core.load_well(fullfile(well_dir, 'well_F-14.bin'), z_res_sub, x_in);
rb5_fix  = core.bp_z(w5.rw,  w5.dzw,  kfix(1), kfix(2));
rb5_r0   = core.bp_z(w5.rw,  w5.dzw,  kr0(1),  kr0(2));
rb14_fix = core.bp_z(w14.rw, w14.dzw, kfix(1), kfix(2));

fm_sl = (f_run >= 6.0 & f_run <= 38.0);
fb_hf = (f_run >= 28.0 & f_run <= 40.0);
sv_ref_dsa = Jspec(1, :); % dsa_R0_Eq
dtau_dsa  = 120.0 * tanc_diag.dsa.dt_res_new_ms * 1e-3;
dtau_sray = 120.0 * tanc_diag.sray.dt_res_new_ms * 1e-3;

fprintf('\n=== LAYER B: VOLVE 4-45 Hz 248-SHOT BLIND COUPLING (%d Methods) ===\n', nj);
layerB = struct(); psh_all = struct(); ash_all = struct(); spec_saved = struct();
for ij = 1:nj
    jb = jobs{ij}; kn = jb{1}; gn = jb{2}; qv = jb{3}; sgv = jb{4}; c2v = jb{7}; do5 = jb{9}; tag = jb{10};
    dt_g = dtau_dsa; if strcmp(gn, 'sray'), dt_g = dtau_sray; end
    sv = Jspec(ij, :);
    st = score_v45_sub(Jr{ij}, Jo{ij}, sv, sv_ref_dsa, f_run, fm_sl, fb_hf, core, P, ...
        nzi_rsub, z_res_sub, wz_res_sub, nzi_osub, z_ovb_sub, wz_ovb_sub, wx_res, cfg, ...
        w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, qv, sgv, c2v, tag, dt_g);
    layerB.(kn) = st;
    psh = score_sh_sub(JP1(ij, :), JP2(ij, :), bands, core, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg, wz_res_sub, wx_res);
    ash = score_sh_sub(JSo(ij, :), JSe(ij, :), bands, core, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg, wz_res_sub, wx_res);
    psh_all.(kn) = psh; ash_all.(kn) = ash;
    if ismember(kn, {'dsa_R0_Eq','dsa_UQWSym20_Q120','dsa_UQW1b_Q120','S2_dsa_UQWSym20_Adapt_Bent','S2_dsa_UQW_Adapt_Bent','S1_T5b_BayT_v2_Sym20_Bent','S1_T5d_BayT_v2_Sym20_Bent'})
        spec_saved.(kn) = sv;
    end
    c_mid = 1 + 2 * do5;
    qtxt = 'Inf'; if isfinite(qv) && qv <= 1e6, qtxt = sprintf('%5.1f', qv); end
    fprintf('  %-34s | Q=%5s sl=%+.5f G=%.2fx | F5=%.4f(L0=%+.3f,%+.0fm) F14(60)=%+.3f | PSH_hf=%.4f(m0.6=%.4f)\n', ...
        kn, qtxt, st.Res_Slope, st.G_HF_28_40, st.F5_fix(c_mid), st.F5_ZeroLag(c_mid), st.F5_BestLag_m(c_mid), ...
        st.F14_60m(c_mid), psh.coh_hf(c_mid), psh.coh_hf(1));
end

fprintf('\n=== LAYER A [Diagnostic Sweep]: Volve 4-45 Hz Q_res ===\n');
sweep_q = struct();
for iq = 1:nq
    qv = q_grid(iq);
    if isinf(qv), qlbl = 'Q_inf'; else, qlbl = sprintf('Q_%d', qv); end
    st_s  = score_v45_sub(SW_sym_r(:,iq), SW_sym_o(:,iq), SW_sym_sp(iq,:), sv_ref_dsa, f_run, fm_sl, fb_hf, core, P, nzi_rsub, z_res_sub, wz_res_sub, nzi_osub, z_ovb_sub, wz_ovb_sub, wx_res, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, qv, cfg.sig, 0.0, 'diag_sweep', dtau_dsa);
    st_u  = score_v45_sub(SW_uqw_r(:,iq), SW_uqw_o(:,iq), SW_uqw_sp(iq,:), sv_ref_dsa, f_run, fm_sl, fb_hf, core, P, nzi_rsub, z_res_sub, wz_res_sub, nzi_osub, z_ovb_sub, wz_ovb_sub, wx_res, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, qv, cfg.sig, 0.0, 'diag_sweep', dtau_dsa);
    st_w  = score_v45_sub(SW_w1b_r(:,iq), SW_w1b_o(:,iq), SW_w1b_sp(iq,:), sv_ref_dsa, f_run, fm_sl, fb_hf, core, P, nzi_rsub, z_res_sub, wz_res_sub, nzi_osub, z_ovb_sub, wz_ovb_sub, wx_res, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, qv, 0.0,     0.0, 'diag_sweep', dtau_dsa);
    st_sr = score_v45_sub(SW_sr_r(:,iq),  SW_sr_o(:,iq),  SW_sr_sp(iq,:),  sv_ref_dsa, f_run, fm_sl, fb_hf, core, P, nzi_rsub, z_res_sub, wz_res_sub, nzi_osub, z_ovb_sub, wz_ovb_sub, wx_res, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, qv, cfg.sig, 0.0, 'diag_sweep', dtau_sray);
    st_s.psh_hf = single_cc_sub(SW_sym_p1(:,iq), SW_sym_p2(:,iq), core, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg, wz_res_sub, wx_res);
    st_s.ash_hf = single_cc_sub(SW_sym_so(:,iq), SW_sym_se(:,iq), core, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg, wz_res_sub, wx_res);
    st_w.psh_hf = single_cc_sub(SW_w1b_p1(:,iq), SW_w1b_p2(:,iq), core, nzi_rsub, P.nxi, z_res_sub, P.dx, cfg, wz_res_sub, wx_res);
    sweep_q.(qlbl) = struct('dsa_UQWSym20', st_s, 'dsa_UQW1b', st_u, 'dsa_W1b', st_w, 'sray_UQWSym20', st_sr);
    fprintf('  [Diag %5s] dsa_Sym20: sl=%+.5f G=%.3fx | F5=%.4f(L0=%+.3f,%+.0fm) F14(60)=%+.3f | PSH_hf=%.4f (W1b=%.4f) | ASH_hf=%.4f\n', ...
        qlbl, st_s.Res_Slope, st_s.G_HF_28_40, st_s.F5_fix, st_s.F5_ZeroLag, st_s.F5_BestLag_m, st_s.F14_60m, st_s.psh_hf, st_w.psh_hf, st_s.ash_hf);
end

sweep_qc2 = struct();
for iq = 1:numel(qc2_list)
    kn = qc2_list{iq}{1}; qv = qc2_list{iq}{2}; cv = qc2_list{iq}{3};
    sv = SW_qc2_sp(iq, :);
    pf = polyfit(f_run(fm_sl), log(max(sv(fm_sl), 1e-30)), 1);
    ghf = median(sv(fb_hf) ./ max(sv_ref_dsa(fb_hf), 1e-30));
    A = core.prep_image(SW_qc2_r(:,iq), nzi_rsub, P.nxi, z_res_sub, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5c, f5lag, f5l0, ~, ~] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    [f14c, ~, f14l0, ~, ~]   = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 60.0);
    [~, cen] = core.res_band(A(wz_res_sub, wx_res), P.dx, 512);
    sweep_qc2.(kn) = struct('Q_use', qv, 'c2_guard_1e3', cv, 'Res_Slope', double(pf(1)), ...
        'G_HF_28_40', double(ghf), 'Res_Cen', double(cen), 'F5_fix', double(f5c), ...
        'F5_ZeroLag', double(f5l0), 'F5_BestLag_m', double(f5lag), 'F14_60m', double(f14c), 'F14_ZeroLag', double(f14l0));
end

%% 5) Layer C: Exact P1_G6 Drift Decomposition vs Archived goal_volve45_248shot_v3.json
leg_ref = jsondecode(fileread(leg_json));
lc_detail = struct();
max_same_eval = 0.0; max_fwd_vs_leg = 0.0; max_cent_vs_leg = 0.0;
fprintf('\n=== LAYER C: P1_G6 EXTENDED-GRID SMILE_FRAC DRIFT VERIFICATION ===\n');
for ik = 1:numel(leg_keys)
    lk = leg_keys{ik};
    sm_co = smile_vec_sub(LC_cent_old.(lk), core, nzi_osub, P.nxi, z_ovb_sub, P.dx, cfg, wz_ovb_sub, wx_res);
    sm_ce = smile_vec_sub(LC_cent_ext.(lk), core, nzi_osub, P.nxi, z_ovb_sub, P.dx, cfg, wz_ovb_sub, wx_res);
    sm_fe = smile_vec_sub(LC_fwd_ext.(lk),  core, nzi_osub, P.nxi, z_ovb_sub, P.dx, cfg, wz_ovb_sub, wx_res);
    sm_lg = double(leg_ref.methods.(lk).Smile_Frac(:)');
    d_same = max(abs(sm_ce - sm_co));
    d_fwd  = max(abs(sm_fe - sm_lg));
    d_cent = max(abs(sm_ce - sm_lg));
    max_same_eval   = max(max_same_eval, d_same);
    max_fwd_vs_leg  = max(max_fwd_vs_leg, d_fwd);
    max_cent_vs_leg = max(max_cent_vs_leg, d_cent);
    lc_detail.(lk) = struct('same_eval_xg_old_vs_ext', d_same, 'fwd_ext_vs_legacy_json', d_fwd, ...
        'cent_ext_vs_legacy_json', d_cent, 'smile_fwd_ext', sm_fe, 'smile_legacy_json', sm_lg);
    fprintf('  %-28s | same_eval=%.3e | fwd_vs_leg=%.3e | cent_vs_leg=%.3e\n', lk, d_same, d_fwd, d_cent);
end
layerC = struct( ...
    'n_xg_old', numel(xg_old), 'n_xg_ext', numel(xg_ext), 'dxg_old', dxg_old, ...
    'xg_prefix_bit_exact', logical(isequal(xg_ext(1:numel(xg_old)), xg_old)), ...
    'max_same_eval_smile_drift', max_same_eval, ...
    'max_legacy_json_smile_drift_fwd', max_fwd_vs_leg, ...
    'max_legacy_json_smile_drift_central', max_cent_vs_leg, ...
    'prior_p1_stretched_grid_drift', 6.932033086701206e-06, ...
    'per_method', lc_detail);
fprintf('  SUMMARY: max_same_eval=%.3e | max_fwd_vs_leg=%.3e | max_cent_vs_leg=%.3e\n', ...
    max_same_eval, max_fwd_vs_leg, max_cent_vs_leg);

out = struct( ...
    'dataset', 'volve_4_45hz_248shot_wp2_coupling_zerolu', ...
    'nshot', ns, 'n_freq', nf, 'deep_shift_mask_z_min_m', 2200.0, ...
    'f', f_run, 'm_rel_5', ms_5, 'v_r', vr, 'kfix', kfix, 'kr0', kr0, ...
    'tstar_anc_p1', tanc_diag, 'dtau_dsa_s', dtau_dsa, 'dtau_sray_s', dtau_sray, ...
    'src2_dsa_hard95_active', logical(bd.hard95_active), 'src2_dsa_p_act_1p5', double(bd.p_act_1p5), ...
    'src2_sray_hard95_active', logical(bs.hard95_active), 'src2_sray_p_act_1p5', double(bs.p_act_1p5), ...
    'layerA_q_sweep', sweep_q, 'layerA_qc2_grid', sweep_qc2, ...
    'layerB_methods', layerB, 'paired_split_half', psh_all, 'array_split_half', ash_all, ...
    'layerC_p1_g6_drift', layerC, 'spec_res_key', spec_saved, 'elapsed_s', toc(t_all));

fn_out = fullfile(res_dir, 'wp2_volve45_248_coupling.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
copyfile(fn_out, fullfile(arc_dir, 'wp2_volve45_248_coupling.json'));
fprintf('\nSaved %s in %.1fs\n', fn_out, out.elapsed_s);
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
