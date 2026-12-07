function run_wp2_volve25_coupling(nthreads)
% WP-2 Volve 4-25 Hz (85 freqs, full depth) Zero-LU Exact Coupling Benchmark
%   - Layer A [Diagnostic Sweep] (non-blind): Q_res in {80,100,120,160,200,250,300,400,Inf}
%     and (Q_res, c2_1e3) grid on SoftDSA_Bent_v2 (plus Q_res sweep on DSA_Bent_v2 & DSA_Str).
%   - Layer B (Zero-Well-Leakage Blind Coupling):
%     * Source 2 (same-line seq079 R0 background, F-5/F-14 +-300 m masked) stepwise chain &
%       all 6 estimators (OLS, Repo, Huber_v2, BayesT_v2, BayesT_1p, RNPE_DR_v2_masked) + 4-win check.
%     * Source 1 (external 3D Volve T5a-T5d + historical CW-BOSR 64.6/90.1 & VSP 115.6).
%   - Verifies RAW_R0 exact reproduction vs state1.mat (rel_L2 < 1e-6).

if nargin < 1 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
arc_dir = fullfile(res_dir, 'v1_prereg_archive');
if ~isfolder(arc_dir), mkdir(arc_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p1_geophysics_20261202\scripts');
addpath(here);

core  = uq_rtm_p1_core();
ccore = uq_rtm_coupling_core();
cfg   = core.default_cfg('field_obc');

fld_cache = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
p1_dir    = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';

man = jsondecode(fileread(fullfile(res_dir, 'wp2_coupling_manifest.json')));

P = fld_setup();
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
nin = numel(Zin); nf = numel(P.f);
wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
rm = wres_mask(:); am = anc_mask(:);
iz_res = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
ix_res = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
iz_ovb = find(z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
f_mid = 14.5;

glist = {'sb2', 'b2', 'str'};
G = load(fullfile(p1_dir, 'volve25_p1_geom.mat'), ...
    'w_sb2','TS_sb2','w_b2','TS_b2','w_str','TS_str','tanc_new','tres_wmed','neff_res');
mu_map = struct(); max_ts_rel = 0.0;
for i = 1:numel(glist)
    gn = glist{i};
    wg = G.(['w_' gn]); tg = G.(['TS_' gn]);
    tr = max(tg - single(G.tanc_new.(gn)), single(0));
    mu_map.(gn) = sum(wg .* tr, 2) ./ max(sum(wg, 2), single(1e-12));
    max_ts_rel = max(max_ts_rel, double(max(tr(:))));
end
neff_res = G.neff_res; tanc_new = G.tanc_new; tres_wmed = G.tres_wmed;
clear G

I_raw = zeros(nin, nf, 'single');
D_all = struct();
for i = 1:numel(glist)
    gn = glist{i};
    for pf = {'I_','If1_','If3_'}
        D_all.([pf{1} gn]) = zeros(nin, nf, 'single');
    end
    for pf = {'J0_','J1_','J2_'}
        D_all.([pf{1} gn]) = complex(zeros(nin, nf, 'single'));
    end
end
for w = 1:3
    S = load(fullfile(p1_dir, sprintf('ac_worker_%dof3.mat', w)));
    jf = S.jf_list; I_raw(:, jf) = S.I_raw;
    for i = 1:numel(glist)
        gn = glist{i};
        for pf = {'I_','If1_','If3_','J0_','J1_','J2_'}
            fn = [pf{1} gn]; D_all.(fn)(:, jf) = S.(fn);
        end
    end
    clear S
end

S1 = load(fullfile(fld_cache, 'state1.mat'), 'I');
R0_cached = double(sum(S1.I, 2)); clear S1
r0_rel_err = norm(double(sum(I_raw, 2)) - R0_cached) / max(norm(R0_cached), 1e-30);
fprintf('[WP-2 Volve25] RAW_R0 repro rel_L2 = %.3e\n', r0_rel_err);

INV = struct(); W_eq = struct(); beta_psae = struct();
for i = 1:numel(glist)
    gn = glist{i};
    iv1 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If1_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv3 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If3_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [INV.(gn), ~, ~] = core.est_eb_v2(iv1, iv3, neff_res.(gn), cfg.eb_eps_min);
    S_anc = arrayfun(@(q) rms(double(D_all.(['I_' gn])(am, q))), 1:nf);
    [W_eq.(gn), beta_psae.(gn), ~] = core.fit_psae(P.f, S_anc, [6.0, 22.0], f_mid);
end

s70 = ccore.gain_s_local(70.0);
s20 = ccore.gain_s_local(20.0);
% Keep P1 exact grid spacing on first 1201 nodes and extend to cover down to Q_eff = 30 (m_eff = 0.25)
xmax_p1  = 1.05 * max_ts_rel / 0.5 + 1e-6;
xmax_ext = 1.05 * max_ts_rel / 0.25 + 1e-6;
[xg_ext, ~, ~] = ccore.make_extended_xg(xmax_p1, xmax_ext, 1201);

w5  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z_in, x_in);
w14 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z_in, x_in);
R0_img = core.prep_image(sum(double(I_raw), 2), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[bw_r0, ~] = core.res_band(R0_img(iz_res, ix_res), P.dx, 256);
rb5_r0  = core.bp_z(w5.rw,  w5.dzw,  bw_r0(1), bw_r0(2));
rb5_br  = core.bp_z(w5.rw,  w5.dzw,  bw_r0(1), 16.0);
rb14_r0 = core.bp_z(w14.rw, w14.dzw, bw_r0(1), bw_r0(2));

fm_sl = (P.f >= 6.0 & P.f <= 23.0);
fb_hf = (P.f >= 18.0 & P.f <= 24.0);
z_iv = zeros(nin, 1, 'single'); ph_iv = Inf;

% Compute R0_Eq reference spectra first
spec_sb2_eq = zeros(1, nf);
Img_r0_sb2 = zeros(nin, 1); Img_r0_b2 = zeros(nin, 1); Img_r0_str = zeros(nin, 1);
spec_b2_eq = zeros(1, nf); spec_str_eq = zeros(1, nf);
for jf = 1:nf
    v1 = W_eq.sb2(jf) * double(D_all.I_sb2(:, jf)); Img_r0_sb2 = Img_r0_sb2 + v1; spec_sb2_eq(jf) = rms(v1(rm));
    v2 = W_eq.b2(jf)  * double(D_all.I_b2(:, jf));  Img_r0_b2  = Img_r0_b2  + v2; spec_b2_eq(jf)  = rms(v2(rm));
    v3 = W_eq.str(jf) * double(D_all.I_str(:, jf)); Img_r0_str = Img_r0_str + v3; spec_str_eq(jf) = rms(v3(rm));
end

eval_one = @(gn, q_val, sig_v, alp_v, sf_v, c2_v, iv_mode) ...
    stack_v25_one(D_all, mu_map, INV, W_eq, P.f, gn, q_val, sig_v, alp_v, sf_v, c2_v, iv_mode, xg_ext, rm, z_iv, ph_iv, ccore);

score_fn = @(img_v, sv, qv, sgv, c2v, note_s, dtau_s) ...
    score_v25_full(img_v, sv, spec_sb2_eq, P, z_in, cfg, core, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb, fm_sl, fb_hf, qv, sgv, c2v, note_s, dtau_s);

dtau_sb2 = 120.0 * (double(tres_wmed.sb2) - double(tanc_new.sb2));
dtau_b2  = 120.0 * (double(tres_wmed.b2)  - double(tanc_new.b2));
dtau_str = 120.0 * (double(tres_wmed.str) - double(tanc_new.str));

%% ========================================================================
%  LAYER A [Diagnostic Sweep] (Non-Blind): Q_res sweep & (Q_res, c2) grid
%  ========================================================================
fprintf('\n--- Layer A [Diagnostic Sweep]: Volve 4-25 Hz Q_res & (Q_res, c2) ---\n');
q_grid = [80, 100, 120, 160, 200, 250, 300, 400, Inf];
sweep_q = struct();
for i = 1:numel(q_grid)
    qv = q_grid(i);
    if isinf(qv), qlbl = 'Q_inf'; else, qlbl = sprintf('Q_%d', qv); end
    [im_sym, sv_sym] = eval_one('sb2', qv, cfg.sig, 0.50, s20, 0.0, 'eb');
    [im_uqw, sv_uqw] = eval_one('sb2', qv, cfg.sig, 0.00, s70, 0.0, 'eb');
    [im_w1b, sv_w1b] = eval_one('sb2', qv, 0.0,     0.00, s70, 0.0, 'eb');
    [im_iq,  sv_iq ] = eval_one('sb2', qv, 0.0,     0.00, s70, 0.0, 'zero');
    [im_b2s, sv_b2s] = eval_one('b2',  qv, cfg.sig, 0.50, s20, 0.0, 'eb');
    [im_sts, sv_sts] = eval_one('str', qv, cfg.sig, 0.50, s20, 0.0, 'eb');
    sweep_q.(qlbl) = struct( ...
        'sb2_UQWSym20', score_fn(im_sym, sv_sym, qv, cfg.sig, 0.0, 'diag_sweep', dtau_sb2), ...
        'sb2_UQW1b',    score_fn(im_uqw, sv_uqw, qv, cfg.sig, 0.0, 'diag_sweep', dtau_sb2), ...
        'sb2_W1b',      score_fn(im_w1b, sv_w1b, qv, 0.0,     0.0, 'diag_sweep', dtau_sb2), ...
        'sb2_IQ70',     score_fn(im_iq,  sv_iq,  qv, 0.0,     0.0, 'diag_sweep', dtau_sb2), ...
        'b2_UQWSym20',  score_fn(im_b2s, sv_b2s, qv, cfg.sig, 0.0, 'diag_sweep', dtau_b2), ...
        'str_UQWSym20', score_fn(im_sts, sv_sts, qv, cfg.sig, 0.0, 'diag_sweep', dtau_str));
    st = sweep_q.(qlbl).sb2_UQWSym20;
    fprintf('  [Diag %5s] sb2_Sym20: sl=%+.5f | G=%.3fx | F5(30)=%.4f(L0=%+.3f,%+.0fm) | F14(80)=%+.3f | Sm=%.2f%%\n', ...
        qlbl, st.Res_Slope, st.G_HF_18_24, st.F5_R0band, st.F5_ZeroLag, st.F5_BestLag_m, st.F14_Lag80, st.Smile_Frac*100);
end

q_c2_vals = [100, 120, 160, 200, 250];
c2_vals   = [0.0, 0.4, 0.8, 1.32];
sweep_qc2 = struct();
for iq = 1:numel(q_c2_vals)
    for ic = 1:numel(c2_vals)
        qv = q_c2_vals(iq); cv = c2_vals(ic);
        key = sprintf('Q%d_c2_%03d', qv, round(cv*100));
        [im_b, sv_b] = eval_one('sb2', qv, cfg.sig, 0.50, s20, cv, 'eb');
        sweep_qc2.(key) = score_fn(im_b, sv_b, qv, cfg.sig, cv, 'diag_qc2_grid', dtau_sb2);
    end
end

%% ========================================================================
%  LAYER B (Zero-Well-Leakage Blind Coupling): Baselines + Source 2 + Source 1
%  ========================================================================
fprintf('\n--- Layer B [Blind Coupling]: Volve 4-25 Hz (Baselines + Source 2 + Source 1) ---\n');
s2_sb2_2w = man.source2_seq079_self.volve25_sb2.x2win.estimators;
s2_sb2_4w = man.source2_seq079_self.volve25_sb2.x4win.estimators;
s2_str_2w = man.source2_seq079_self.volve25_str.x2win.estimators;
b2_sb = s2_sb2_2w.Bayes_StudentT_SR_v2;
b2_st = s2_str_2w.Bayes_StudentT_SR_v2;

q_use_gated_sb = b2_sb.Q_hat; if ~b2_sb.hard95_active, q_use_gated_sb = Inf; end
q_use_gated_st = b2_st.Q_hat; if ~b2_st.hard95_active, q_use_gated_st = Inf; end

methods = struct();
methods.sb2_R0_Eq = score_fn(Img_r0_sb2, spec_sb2_eq, Inf, 0.0, 0.0, 'baseline_R0_Eq', dtau_sb2);
methods.b2_R0_Eq  = score_fn(Img_r0_b2,  spec_b2_eq,  Inf, 0.0, 0.0, 'baseline_R0_Eq', dtau_b2);
methods.str_R0_Eq = score_fn(Img_r0_str, spec_str_eq, Inf, 0.0, 0.0, 'baseline_R0_Eq', dtau_str);

% Spec list: {key, geom, Q, sig, alpha, s_floor, c2_guard, iv_mode, source_tag}
job_list = { ...
    % Constant Q=120 baselines
    {'sb2_PH_Q120',                    'sb2', 120.0,       0.0,             0.00, s70, 0.0,                'ph',   'baseline_Q120'}; ...
    {'sb2_IQ70_Q120',                  'sb2', 120.0,       0.0,             0.00, s70, 0.0,                'zero', 'baseline_Q120'}; ...
    {'sb2_W1b_Q120',                   'sb2', 120.0,       0.0,             0.00, s70, 0.0,                'eb',   'baseline_Q120'}; ...
    {'sb2_UQW1b_Q120',                 'sb2', 120.0,       cfg.sig,         0.00, s70, 0.0,                'eb',   'baseline_Q120'}; ...
    {'sb2_UQWSym20_Q120',              'sb2', 120.0,       cfg.sig,         0.50, s20, 0.0,                'eb',   'baseline_Q120'}; ...
    {'b2_UQWSym20_Q120',               'b2',  120.0,       cfg.sig,         0.50, s20, 0.0,                'eb',   'baseline_Q120'}; ...
    {'str_UQW1b_Q120',                 'str', 120.0,       cfg.sig,         0.00, s70, 0.0,                'eb',   'baseline_Q120'}; ...
    {'str_UQWSym20_Q120',              'str', 120.0,       cfg.sig,         0.50, s20, 0.0,                'eb',   'baseline_Q120'}; ...
    % Source 2 (seq079 well-masked +-300m, 2-win Bayes_StudentT_SR_v2) full stepwise chain on SoftDSA_Bent_v2
    {'S2_sb2_PH_Qhat',                 'sb2', b2_sb.Q_hat, 0.0,             0.00, s70, 0.0,                'ph',   'src2_BayT_v2_2w'}; ...
    {'S2_sb2_IQ70_Qhat',               'sb2', b2_sb.Q_hat, 0.0,             0.00, s70, 0.0,                'zero', 'src2_BayT_v2_2w'}; ...
    {'S2_sb2_W1b_Qhat',                'sb2', b2_sb.Q_hat, 0.0,             0.00, s70, 0.0,                'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_sb2_UQW1b_Qhat_sig0447',      'sb2', b2_sb.Q_hat, cfg.sig,         0.00, s70, 0.0,                'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_sb2_UQWSym20_Qhat_sig0447',   'sb2', b2_sb.Q_hat, cfg.sig,         0.50, s20, 0.0,                'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_sb2_UQW_Adapt',               'sb2', b2_sb.Q_hat, b2_sb.sigma_lnQ, 0.00, s70, 0.0,                'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_sb2_UQWSym20_Adapt',          'sb2', b2_sb.Q_hat, b2_sb.sigma_lnQ, 0.50, s20, 0.0,                'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_sb2_UQW_Adapt_Bent',          'sb2', b2_sb.Q_hat, b2_sb.sigma_lnQ, 0.00, s70, b2_sb.c2_guard_1e3, 'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_sb2_UQWSym20_Adapt_Bent',     'sb2', b2_sb.Q_hat, b2_sb.sigma_lnQ, 0.50, s20, b2_sb.c2_guard_1e3, 'eb',   'src2_BayT_v2_2w_HERO'}; ...
    {'S2_sb2_UQW_Adapt_Bent_Gated',    'sb2', q_use_gated_sb, b2_sb.sigma_lnQ, 0.00, s70, b2_sb.c2_guard_1e3, 'eb', 'src2_BayT_v2_2w_hard95'}; ...
    {'S2_sb2_UQWSym20_Adapt_Bent_Gated','sb2',q_use_gated_sb, b2_sb.sigma_lnQ, 0.50, s20, b2_sb.c2_guard_1e3, 'eb', 'src2_BayT_v2_2w_hard95'}; ...
    % DSA_Bent_v2 & DSA_Str cross-geometry verification
    {'S2_b2_UQWSym20_Adapt_Bent',      'b2',  b2_sb.Q_hat, b2_sb.sigma_lnQ, 0.50, s20, b2_sb.c2_guard_1e3, 'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_str_UQWSym20_Adapt_Bent',     'str', b2_st.Q_hat, b2_st.sigma_lnQ, 0.50, s20, b2_st.c2_guard_1e3, 'eb',   'src2_BayT_v2_2w'}; ...
    {'S2_str_UQWSym20_Adapt_Bent_Gated','str',q_use_gated_st, b2_st.sigma_lnQ, 0.50, s20, b2_st.c2_guard_1e3, 'eb', 'src2_BayT_v2_2w_hard95'}; ...
    % Other Source 2 estimators (zero omission!) + 4-window check
    {'S2_sb2_OLS_SR_Sym20',            'sb2', s2_sb2_2w.OLS_SR.Q_hat,             s2_sb2_2w.OLS_SR.sigma_lnQ,             0.50, s20, 0.0, 'eb', 'src2_OLS_2w'}; ...
    {'S2_sb2_Repo_SR_Sym20',           'sb2', s2_sb2_2w.Repo_SR.Q_hat,            s2_sb2_2w.Repo_SR.sigma_lnQ,            0.50, s20, 0.0, 'eb', 'src2_Repo_2w'}; ...
    {'S2_sb2_Huber_v2_Sym20_Bent',     'sb2', s2_sb2_2w.Huber_Quad_SR_v2.Q_hat,   s2_sb2_2w.Huber_Quad_SR_v2.sigma_lnQ,   0.50, s20, s2_sb2_2w.Huber_Quad_SR_v2.c2_guard_1e3, 'eb', 'src2_Huber_v2_2w'}; ...
    {'S2_sb2_BayesT_1p_Sym20',         'sb2', s2_sb2_2w.Bayes_StudentT_SR_1p.Q_hat, s2_sb2_2w.Bayes_StudentT_SR_1p.sigma_lnQ, 0.50, s20, 0.0, 'eb', 'src2_BayT_1p_2w'}; ...
    {'S2_sb2_RNPE_v2_Sym20_Bent',      'sb2', s2_sb2_2w.RNPE_DR_v2_masked.Q_hat,  s2_sb2_2w.RNPE_DR_v2_masked.sigma_lnQ,  0.50, s20, s2_sb2_2w.RNPE_DR_v2_masked.c2_guard_1e3, 'eb', 'src2_RNPE_v2_2w'}; ...
    {'S2_sb2_BayesT_v2_4win_Sym20_Bent','sb2',s2_sb2_4w.Bayes_StudentT_SR_v2.Q_hat, s2_sb2_4w.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, s2_sb2_4w.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', 'src2_BayT_v2_4w'}; ...
    % Source 1: External 3D Volve T5a-T5d (zero seq079 leakage!)
    {'S1_T5b_BayT_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', 'src1_T5b_BayT_v2'}; ...
    {'S1_T5b_RNPE_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v2.c2_guard_1e3,           'eb', 'src1_T5b_RNPE_v2'}; ...
    {'S1_T5b_Repo_SR_Sym20',           'sb2', man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Repo_SR.Q_hat,              man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Repo_SR.sigma_lnQ,              0.50, s20, 0.0, 'eb', 'src1_T5b_Repo'}; ...
    {'S1_T5b_Huber_v2_Sym20_Bent',     'sb2', man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Huber_Quad_SR_v2.Q_hat,     man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Huber_Quad_SR_v2.sigma_lnQ,     0.50, s20, man.source1_external_t5.T5b_Curtain_F11_1p8_2p82s.Huber_Quad_SR_v2.c2_guard_1e3,     'eb', 'src1_T5b_Huber_v2'}; ...
    {'S1_T5d_BayT_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', 'src1_T5d_BayT_v2'}; ...
    {'S1_T5d_RNPE_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v2.c2_guard_1e3,           'eb', 'src1_T5d_RNPE_v2'}; ...
    {'S1_T5d_Repo_SR_Sym20',           'sb2', man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Repo_SR.Q_hat,              man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Repo_SR.sigma_lnQ,              0.50, s20, 0.0, 'eb', 'src1_T5d_Repo'}; ...
    {'S1_T5d_Huber_v2_Sym20_Bent',     'sb2', man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Huber_Quad_SR_v2.Q_hat,     man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Huber_Quad_SR_v2.sigma_lnQ,     0.50, s20, man.source1_external_t5.T5d_ST0202_NearStack_1p8_2p82s.Huber_Quad_SR_v2.c2_guard_1e3,     'eb', 'src1_T5d_Huber_v2'}; ...
    {'S1_T5a_BayT_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', 'src1_T5a_shallow'}; ...
    {'S1_T5a_RNPE_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5a_Curtain_F11_1p2_2p22s.RNPE_DR_v2.c2_guard_1e3,           'eb', 'src1_T5a_shallow'}; ...
    {'S1_T5c_BayT_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.Bayes_StudentT_SR_v2.Q_hat, man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.Bayes_StudentT_SR_v2.sigma_lnQ, 0.50, s20, man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.Bayes_StudentT_SR_v2.c2_guard_1e3, 'eb', 'src1_T5c_shallow'}; ...
    {'S1_T5c_RNPE_v2_Sym20_Bent',      'sb2', man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.RNPE_DR_v2.Q_hat,           man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.RNPE_DR_v2.sigma_lnQ,           0.50, s20, man.source1_external_t5.T5c_ST0202_NearStack_1p2_2p22s.RNPE_DR_v2.c2_guard_1e3,           'eb', 'src1_T5c_shallow'}; ...
    % Historical external references
    {'Hist_CWBOSR_64p6_Sym20',         'sb2', 64.6,  cfg.sig, 0.50, s20, 0.0, 'eb', 'hist_cwbosr_f11a'}; ...
    {'Hist_CWBOSR_90p1_Sym20',         'sb2', 90.1,  cfg.sig, 0.50, s20, 0.0, 'eb', 'hist_cwbosr_f1a'}; ...
    {'Hist_VSP_115p6_Sym20',           'sb2', 115.6, 0.30,    0.50, s20, 0.0, 'eb', 'hist_vsp_f11a'}};

spec_saved = struct('sb2_R0_Eq', spec_sb2_eq, 'str_R0_Eq', spec_str_eq);
dt_map = struct('sb2', dtau_sb2, 'b2', dtau_b2, 'str', dtau_str);
for ij = 1:numel(job_list)
    jb = job_list{ij};
    kn = jb{1}; gn = jb{2}; qv = jb{3}; sgv = jb{4}; alpv = jb{5}; sfv = jb{6}; c2v = jb{7}; ivm = jb{8}; tag = jb{9};
    if qv > 1e6, qv = Inf; end
    [im_v, sv_v] = eval_one(gn, qv, sgv, alpv, sfv, c2v, ivm);
    st = score_fn(im_v, sv_v, qv, sgv, c2v, tag, dt_map.(gn));
    methods.(kn) = st;
    if ismember(kn, {'sb2_UQWSym20_Q120','sb2_UQW1b_Q120','S2_sb2_UQWSym20_Adapt_Bent','S2_sb2_UQW_Adapt_Bent','S1_T5b_BayT_v2_Sym20_Bent','S1_T5d_BayT_v2_Sym20_Bent'})
        spec_saved.(kn) = sv_v;
    end
    qtxt = 'Inf'; if isfinite(qv), qtxt = sprintf('%5.1f', qv); end
    fprintf('  %-34s | Q=%5s sig=%.2f c2=%.2f | sl=%+.5f G=%.2fx | F5(30)=%.4f(L0=%+.3f,%+.0fm) F14(80)=%+.3f | Sm=%.2f%%\n', ...
        kn, qtxt, sgv, c2v, st.Res_Slope, st.G_HF_18_24, st.F5_R0band, st.F5_ZeroLag, st.F5_BestLag_m, st.F14_Lag80, st.Smile_Frac*100);
end

out = struct( ...
    'dataset', 'volve_4_25hz_wp2_coupling_zerolu', ...
    'f', P.f, 'bw_r0_cyckm', bw_r0, 'r0_repro_rel_l2', r0_rel_err, ...
    'psae_beta1', beta_psae, 'dtau_sb2_s', dtau_sb2, 'dtau_str_s', dtau_str, ...
    'src2_sb2_hard95_active', logical(b2_sb.hard95_active), ...
    'src2_sb2_p_act_1p5', double(b2_sb.p_act_1p5), ...
    'src2_str_hard95_active', logical(b2_st.hard95_active), ...
    'src2_str_p_act_1p5', double(b2_st.p_act_1p5), ...
    'layerA_q_sweep', sweep_q, ...
    'layerA_qc2_grid', sweep_qc2, ...
    'layerB_methods', methods, ...
    'spec_res_key', spec_saved, ...
    'elapsed_s', toc(t_all));

fn_out = fullfile(res_dir, 'wp2_volve25_coupling.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
copyfile(fn_out, fullfile(arc_dir, 'wp2_volve25_coupling.json'));
fprintf('\nSaved %s in %.1fs\n', fn_out, out.elapsed_s);
end

function [img, spec_v] = stack_v25_one(D_all, mu_map, INV, W_eq, freqs, gn, q_val, sig_v, alp_v, sf_v, c2_v, iv_mode, xg_ext, rm, z_iv, ph_iv, ccore)
nf = numel(freqs); nin = size(D_all.(['I_' gn]), 1);
img = zeros(nin, 1); spec_v = zeros(1, nf);
if ~isfinite(q_val) || q_val > 1e6
    for jf = 1:nf
        v = W_eq.(gn)(jf) * double(D_all.(['I_' gn])(:, jf));
        img = img + v; spec_v(jf) = rms(v(rm));
    end
    return;
end
m_eff = double(q_val) / 120.0;
j0m = D_all.(['J0_' gn]); j1m = D_all.(['J1_' gn]); j2m = D_all.(['J2_' gn]);
muv = mu_map.(gn); weq = W_eq.(gn);
for jf = 1:nf
    if strcmp(iv_mode, 'ph'), ivv = ph_iv;
    elseif strcmp(iv_mode, 'zero'), ivv = z_iv;
    else, ivv = INV.(gn)(:, jf); end
    vf = weq(jf) * double(ccore.eval_3moment_rel_bent( ...
        j0m(:, jf), j1m(:, jf), j2m(:, jf), muv, ivv, freqs(jf), m_eff, sig_v, alp_v, 25.0, xg_ext, sf_v, c2_v, 120.0));
    img = img + vf;
    spec_v(jf) = rms(vf(rm));
end
end

function st = score_v25_full(img_v, sv, sv_ref, P, z_in, cfg, core, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb, fm_sl, fb_hf, qv, sgv, c2v, tag, dtau_s)
A = core.prep_image(img_v, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[f5_30, f5_lag30, f5_l0, tr5_30, trc5_30] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
[f5_up, f5_lo] = core.well_tie_split(tr5_30, w5, rb5_r0, 2820.0);
[f5_80, f5_lag80, ~, ~, trc5_80] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
[f5_br, ~, ~, ~, ~] = core.well_tie_full(A, w5, rb5_br, P.dx, bw_r0(1), 16.0, 20.0, 30.0);
[f14_30, f14_lag30, f14_l0, ~, trc14_30] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
[f14_80, f14_lag80, ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
[~, cen] = core.res_band(A(iz_res, ix_res), P.dx, 256);
smf = core.steep_smile_frac(A(iz_ovb, ix_res), P.dx, 25.0, 3.0, 25.0);

fs = P.f(fm_sl); ls = log(max(sv(fm_sl), 1e-30));
p1 = polyfit(fs, ls, 1);
% Residual quadratic curvature in exact 1e-3 / Hz^2 units: ln S ~ b0 + b1*f + (dtau/0.8)*c2*max(f-10,0)^2
phi2 = (max(fs - 10.0, 0.0).^2) * (dtau_s / 0.8);
X2 = [ones(numel(fs), 1), fs(:), phi2(:)];
b2 = X2 \ ls(:);
ghf = median(sv(fb_hf) ./ max(sv_ref(fb_hf), 1e-30));

q_rec = qv; if ~isfinite(qv), q_rec = -1.0; end
st = struct( ...
    'source_tag', tag, 'Q_use', q_rec, 'is_null_uncomp', logical(~isfinite(qv)), ...
    'sigma_lnQ', double(sgv), 'c2_guard_1e3', double(c2v), ...
    'Res_Slope', double(p1(1)), 'Res_Curv_c2_1e3', double(b2(3) * 1e3), ...
    'Res_Cen', double(cen), 'G_HF_18_24', double(ghf), 'Smile_Frac', double(smf), ...
    'F5_R0band', double(f5_30), 'F5_R0band_trunc', double(trc5_30.best_cc), ...
    'F5_Broad', double(f5_br), 'F5_ZeroLag', double(f5_l0), 'F5_BestLag_m', double(f5_lag30), ...
    'F5_Lag80', double(f5_80), 'F5_Lag80_trunc', double(trc5_80.best_cc), 'F5_BestLag80_m', double(f5_lag80), ...
    'F5_UpperChalk', double(f5_up), 'F5_LowerRes', double(f5_lo), ...
    'F14_R0band', double(f14_30), 'F14_R0band_trunc', double(trc14_30.best_cc), ...
    'F14_ZeroLag', double(f14_l0), 'F14_BestLag_m', double(f14_lag30), ...
    'F14_Lag80', double(f14_80), 'F14_Lag80_trunc', double(trc14_80.best_cc), 'F14_BestLag80_m', double(f14_lag80));
end
