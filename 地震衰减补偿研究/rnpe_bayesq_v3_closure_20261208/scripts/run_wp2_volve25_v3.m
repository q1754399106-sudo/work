function run_wp2_volve25_v3(nthreads)
% WP-2 Volve 4-25 Hz (85 freqs, full depth) Zero-LU Exact Coupling — Route 1 v3 Closure
% Reuses read-only caches in D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1 and
% D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld (ZERO LU recomputation!).
% Evaluates 22 focused zero-omission methods comparing legacy v2 (false shutdown),
% v3 1-param & 2-param scale-aware active Hard95-gated chains, same-Qhat W1b/IQ70/UQW,
% cross-geometry str, OLS/Repo/Huber_v3/4-win, and external S1 T5b/T5d v3 controls.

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
addpath('c:\Users\qq175\Downloads\研究\bayes_q_rtm_coupling_20261207\scripts');
addpath(here);

core  = uq_rtm_p1_core();
ccore = uq_rtm_coupling_core();
fcore = uq_rtm_v3_fast();
cfg   = core.default_cfg('field_obc');

fld_cache = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
p1_dir    = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';

man = jsondecode(fileread(fullfile(res_dir, 'wp2_v3_manifest.json')));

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

glist = {'sb2', 'str'};
G = load(fullfile(p1_dir, 'volve25_p1_geom.mat'), ...
    'w_sb2','TS_sb2','w_str','TS_str','w_b2','TS_b2','tanc_new','tres_wmed','neff_res');
mu_map = struct(); max_ts_rel = 0.0;
for gn_c = {'sb2','b2','str'}
    gn = gn_c{1};
    wg = G.(['w_' gn]); tg = G.(['TS_' gn]);
    tr = max(tg - single(G.tanc_new.(gn)), single(0));
    if ismember(gn, glist)
        mu_map.(gn) = sum(wg .* tr, 2) ./ max(sum(wg, 2), single(1e-12));
    end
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
fprintf('[WP-2 v3 Volve25] RAW_R0 repro rel_L2 = %.3e\n', r0_rel_err);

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
xmax_p1  = 1.05 * max_ts_rel / 0.5 + 1e-6;
xmax_ext = 1.05 * max_ts_rel / 0.25 + 1e-6;
[xg_ext, xg_old, ~] = ccore.make_extended_xg(xmax_p1, xmax_ext, 1201);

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

spec_sb2_eq = zeros(1, nf); Img_r0_sb2 = zeros(nin, 1);
spec_str_eq = zeros(1, nf); Img_r0_str = zeros(nin, 1);
for jf = 1:nf
    v1 = W_eq.sb2(jf) * double(D_all.I_sb2(:, jf)); Img_r0_sb2 = Img_r0_sb2 + v1; spec_sb2_eq(jf) = rms(v1(rm));
    v3 = W_eq.str(jf) * double(D_all.I_str(:, jf)); Img_r0_str = Img_r0_str + v3; spec_str_eq(jf) = rms(v3(rm));
end
dtau_sb2 = 120.0 * (double(tres_wmed.sb2) - double(tanc_new.sb2));
dtau_str = 120.0 * (double(tres_wmed.str) - double(tanc_new.str));

s2_sb = man.source2_seq079_self.volve25_sb2.x2win.estimators;
s2_sb4 = man.source2_seq079_self.volve25_sb2.x4win.estimators;
s2_st = man.source2_seq079_self.volve25_str.x2win.estimators;
b1_sb = s2_sb.BayesT_1p_v3;
b2_sb = s2_sb.BayesT_2p_v3;
bl_sb = s2_sb.BayesT_2p_v2_legacy_floor015;
b1_st = s2_st.BayesT_1p_v3;
b2_st = s2_st.BayesT_2p_v3;

qg = @(st) ternary_inf(logical(st.hard95_active), double(st.Q_hat));
t5 = man.source1_external_t5_v3;

% Check exact cached vs uncached parity on one frequency
jf_chk = round(nf / 2);
B_chk = fcore.build_tab_bundle(ccore, P.f(jf_chk), xg_ext, b2_sb.Q_hat/120.0, b2_sb.sigma_lnQ, 0.50, 25.0, b2_sb.c2_guard_1e3, 120.0);
v_c = fcore.eval_3moment_cached(D_all.J0_sb2(:,jf_chk), D_all.J1_sb2(:,jf_chk), D_all.J2_sb2(:,jf_chk), mu_map.sb2, INV.sb2(:,jf_chk), B_chk, s20);
v_u = ccore.eval_3moment_rel_bent(D_all.J0_sb2(:,jf_chk), D_all.J1_sb2(:,jf_chk), D_all.J2_sb2(:,jf_chk), mu_map.sb2, INV.sb2(:,jf_chk), P.f(jf_chk), b2_sb.Q_hat/120.0, b2_sb.sigma_lnQ, 0.50, 25.0, xg_ext, s20, b2_sb.c2_guard_1e3, 120.0);
cache_max_diff = double(max(abs(v_c(:) - v_u(:))));
fprintf('[WP-2 v3 Volve25] Cached vs uncached 3-moment max_diff = %.3e\n', cache_max_diff);

job_list = { ...
    {'sb2_PH_Q120',                       'sb2', 120.0,         0.0,              0.00, s70, 0.0,                 'ph',   'baseline_Q120'}; ...
    {'sb2_W1b_Q120',                      'sb2', 120.0,         0.0,              0.00, s70, 0.0,                 'eb',   'baseline_Q120'}; ...
    {'sb2_UQW1b_Q120',                    'sb2', 120.0,         cfg.sig,          0.00, s70, 0.0,                 'eb',   'baseline_Q120'}; ...
    {'sb2_UQWSym20_Q120',                 'sb2', 120.0,         cfg.sig,          0.50, s20, 0.0,                 'eb',   'baseline_Q120'}; ...
    {'str_UQWSym20_Q120',                 'str', 120.0,         cfg.sig,          0.50, s20, 0.0,                 'eb',   'baseline_Q120'}; ...
    % Legacy v2 comparator showing false shutdown under hardcoded se_floor=0.15
    {'S2_sb2_v2_Legacy_Hard95_Gated',     'sb2', qg(bl_sb),     bl_sb.sigma_lnQ,  0.50, s20, bl_sb.c2_guard_1e3,  'eb',   'legacy_v2_floor015_hard95'}; ...
    % v3 1-param BayesT_1p_v3 chain (active Hard95!)
    {'S2_sb2_v3_1p_W1b_Qhat',             'sb2', b1_sb.Q_hat,   0.0,              0.00, s70, 0.0,                 'eb',   'src2_v3_1p_2w'}; ...
    {'S2_sb2_v3_1p_IQ70_Qhat',            'sb2', b1_sb.Q_hat,   0.0,              0.00, s70, 0.0,                 'zero', 'src2_v3_1p_2w'}; ...
    {'S2_sb2_v3_1p_UQW_Adapt',            'sb2', b1_sb.Q_hat,   b1_sb.sigma_lnQ,  0.00, s70, 0.0,                 'eb',   'src2_v3_1p_2w'}; ...
    {'S2_sb2_v3_1p_Sym20_sig0447',        'sb2', b1_sb.Q_hat,   cfg.sig,          0.50, s20, 0.0,                 'eb',   'src2_v3_1p_2w'}; ...
    {'S2_sb2_v3_1p_Sym20_Gated',          'sb2', qg(b1_sb),     b1_sb.sigma_lnQ,  0.50, s20, 0.0,                 'eb',   'src2_v3_1p_2w_hard95_HERO'}; ...
    % v3 2-param BayesT_2p_v3 stepwise chain (Q120 -> +Qhat -> +sig -> +c2 -> +Hard95!)
    {'S2_sb2_v3_2p_W1b_Qhat',             'sb2', b2_sb.Q_hat,   0.0,              0.00, s70, 0.0,                 'eb',   'src2_v3_2p_2w'}; ...
    {'S2_sb2_v3_2p_IQ70_Qhat',            'sb2', b2_sb.Q_hat,   0.0,              0.00, s70, 0.0,                 'zero', 'src2_v3_2p_2w'}; ...
    {'S2_sb2_v3_2p_UQW_Adapt_Bent',       'sb2', b2_sb.Q_hat,   b2_sb.sigma_lnQ,  0.00, s70, b2_sb.c2_guard_1e3,  'eb',   'src2_v3_2p_2w'}; ...
    {'S2_sb2_v3_2p_Sym20_sig0447',        'sb2', b2_sb.Q_hat,   cfg.sig,          0.50, s20, 0.0,                 'eb',   'src2_v3_2p_2w'}; ...
    {'S2_sb2_v3_2p_Sym20_Adapt_NoGate',   'sb2', b2_sb.Q_hat,   b2_sb.sigma_lnQ,  0.50, s20, b2_sb.c2_guard_1e3,  'eb',   'src2_v3_2p_2w_nogate'}; ...
    {'S2_sb2_v3_2p_Sym20_Bent_Gated',     'sb2', qg(b2_sb),     b2_sb.sigma_lnQ,  0.50, s20, b2_sb.c2_guard_1e3,  'eb',   'src2_v3_2p_2w_hard95_HERO'}; ...
    % Secondary geometry (str) & alternative estimators + 4-win check
    {'S2_str_v3_1p_Sym20_Gated',          'str', qg(b1_st),     b1_st.sigma_lnQ,  0.50, s20, 0.0,                 'eb',   'src2_v3_1p_str_hard95'}; ...
    {'S2_str_v3_2p_Sym20_Bent_Gated',     'str', qg(b2_st),     b2_st.sigma_lnQ,  0.50, s20, b2_st.c2_guard_1e3,  'eb',   'src2_v3_2p_str_hard95'}; ...
    {'S2_sb2_v3_OLS_Sym20',               'sb2', s2_sb.OLS_SR.Q_hat, s2_sb.OLS_SR.sigma_lnQ, 0.50, s20, 0.0, 'eb', 'src2_v3_ols'}; ...
    {'S2_sb2_v3_Repo_Sym20',              'sb2', s2_sb.Repo_SR.Q_hat, s2_sb.Repo_SR.sigma_lnQ, 0.50, s20, 0.0, 'eb', 'src2_v3_repo'}; ...
    {'S2_sb2_v3_Huber_Sym20_Bent',        'sb2', s2_sb.Huber_Quad_SR_v3.Q_hat, s2_sb.Huber_Quad_SR_v3.sigma_lnQ, 0.50, s20, s2_sb.Huber_Quad_SR_v3.c2_guard_1e3, 'eb', 'src2_v3_huber'}; ...
    {'S2_sb2_v3_2p_4win_Sym20_Bent',      'sb2', s2_sb4.BayesT_2p_v3.Q_hat, s2_sb4.BayesT_2p_v3.sigma_lnQ, 0.50, s20, s2_sb4.BayesT_2p_v3.c2_guard_1e3, 'eb', 'src2_v3_2p_4w'}; ...
    % External Source 1 (3D Volve T5b/T5d v3, zero seq079 leakage — cross-domain contrast!)
    {'S1_T5b_BayT_v3t_Sym20_Bent',        'sb2', t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v3_tight.Q_hat, t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v3_tight.sigma_lnQ, 0.50, s20, t5.T5b_Curtain_F11_1p8_2p82s.Bayes_StudentT_SR_v3_tight.c2_guard_1e3, 'eb', 'src1_T5b_BayT_v3t'}; ...
    {'S1_T5b_RNPE_v3_Sym20_Bent',         'sb2', t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v3.Q_hat,                 t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v3.sigma_lnQ,                 0.50, s20, t5.T5b_Curtain_F11_1p8_2p82s.RNPE_DR_v3.c2_guard_1e3,                 'eb', 'src1_T5b_RNPE_v3'}; ...
    {'S1_T5d_BayT_v3t_Sym20_Bent',        'sb2', t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v3_tight.Q_hat, t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v3_tight.sigma_lnQ, 0.50, s20, t5.T5d_ST0202_NearStack_1p8_2p82s.Bayes_StudentT_SR_v3_tight.c2_guard_1e3, 'eb', 'src1_T5d_BayT_v3t'}; ...
    {'S1_T5d_RNPE_v3_Sym20_Bent',         'sb2', t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v3.Q_hat,                 t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v3.sigma_lnQ,                 0.50, s20, t5.T5d_ST0202_NearStack_1p8_2p82s.RNPE_DR_v3.c2_guard_1e3,                 'eb', 'src1_T5d_RNPE_v3'}};

methods = struct();
score_fn = @(img_v, sv, qv, sgv, c2v, note_s, dtau_s) ...
    score_v25_full(img_v, sv, spec_sb2_eq, P, z_in, cfg, core, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb, fm_sl, fb_hf, qv, sgv, c2v, note_s, dtau_s);
methods.sb2_R0_Eq = score_fn(Img_r0_sb2, spec_sb2_eq, Inf, 0.0, 0.0, 'baseline_R0_Eq', dtau_sb2);
methods.str_R0_Eq = score_fn(Img_r0_str, spec_str_eq, Inf, 0.0, 0.0, 'baseline_R0_Eq', dtau_str);

spec_saved = struct('sb2_R0_Eq', spec_sb2_eq, 'str_R0_Eq', spec_str_eq);
dt_map = struct('sb2', dtau_sb2, 'str', dtau_str);

nj = numel(job_list);
for ij = 1:nj
    jb = job_list{ij};
    kn = jb{1}; gn = jb{2}; qv = jb{3}; sgv = jb{4}; alpv = jb{5}; sfv = jb{6}; c2v = jb{7}; ivm = jb{8}; tag = jb{9};
    if qv > 1e6, qv = Inf; end
    img = zeros(nin, 1); sv = zeros(1, nf);
    if ~isfinite(qv)
        for jf = 1:nf
            v = W_eq.(gn)(jf) * double(D_all.(['I_' gn])(:, jf));
            img = img + v; sv(jf) = rms(v(rm));
        end
    else
        m_eff = double(qv) / 120.0;
        j0m = D_all.(['J0_' gn]); j1m = D_all.(['J1_' gn]); j2m = D_all.(['J2_' gn]);
        muv = mu_map.(gn); weq = W_eq.(gn);
        for jf = 1:nf
            if strcmp(ivm, 'ph'), ivv = ph_iv;
            elseif strcmp(ivm, 'zero'), ivv = z_iv;
            else, ivv = INV.(gn)(:, jf); end
            B = fcore.build_tab_bundle(ccore, P.f(jf), xg_ext, m_eff, sgv, alpv, 25.0, c2v, 120.0);
            vf = weq(jf) * double(fcore.eval_3moment_cached(j0m(:,jf), j1m(:,jf), j2m(:,jf), muv, ivv, B, sfv));
            img = img + vf; sv(jf) = rms(vf(rm));
        end
    end
    st = score_fn(img, sv, qv, sgv, c2v, tag, dt_map.(gn));
    methods.(kn) = st;
    if ismember(kn, {'sb2_UQWSym20_Q120','S2_sb2_v3_1p_Sym20_Gated','S2_sb2_v3_2p_Sym20_Bent_Gated','S2_sb2_v2_Legacy_Hard95_Gated','S1_T5b_RNPE_v3_Sym20_Bent','S1_T5d_BayT_v3t_Sym20_Bent'})
        spec_saved.(kn) = sv;
    end
    qtxt = 'Inf'; if isfinite(qv), qtxt = sprintf('%5.1f', qv); end
    fprintf('  %-34s | Q=%5s sig=%.2f c2=%.2f | sl=%+.5f G=%.3fx | F5(30)=%.4f(L0=%+.3f,%+.0fm) F14(80)=%+.3f | Sm=%.2f%%\n', ...
        kn, qtxt, sgv, c2v, st.Res_Slope, st.G_HF_18_24, st.F5_R0band, st.F5_ZeroLag, st.F5_BestLag_m, st.F14_Lag80, st.Smile_Frac*100);
end

out = struct( ...
    'dataset', 'volve_4_25hz_wp2_v3_closure_zerolu', ...
    'f', P.f, 'bw_r0_cyckm', bw_r0, 'r0_repro_rel_l2', r0_rel_err, ...
    'cache_max_diff', cache_max_diff, ...
    'xg_prefix_bit_exact', logical(isequal(xg_ext(1:numel(xg_old)), xg_old)), ...
    'dtau_sb2_s', dtau_sb2, 'dtau_str_s', dtau_str, ...
    'gate_status', struct( ...
        'legacy_v2_sb2_active', logical(bl_sb.hard95_active), 'legacy_v2_sb2_p', double(bl_sb.p_act_used), ...
        'v3_1p_sb2_active', logical(b1_sb.hard95_active), 'v3_1p_sb2_p2d', double(b1_sb.p_act_2d_t), ...
        'v3_2p_sb2_active', logical(b2_sb.hard95_active), 'v3_2p_sb2_p2d', double(b2_sb.p_act_2d_t), ...
        'v3_1p_str_active', logical(b1_st.hard95_active), 'v3_1p_str_p2d', double(b1_st.p_act_2d_t), ...
        'v3_2p_str_active', logical(b2_st.hard95_active), 'v3_2p_str_p2d', double(b2_st.p_act_2d_t)), ...
    'methods', methods, ...
    'spec_res_key', spec_saved, ...
    'elapsed_s', toc(t_all));

fn_out = fullfile(res_dir, 'wp2_volve25_v3.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
copyfile(fn_out, fullfile(arc_dir, 'wp2_volve25_v3.json'));
fprintf('\nSaved %s in %.1fs\n', fn_out, out.elapsed_s);
end

function q = ternary_inf(flag, q_val)
if flag, q = q_val; else, q = Inf; end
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
phi2 = (max(fs - 10.0, 0.0).^2) * (dtau_s / 0.8);
b2 = [ones(numel(fs), 1), fs(:), phi2(:)] \ ls(:);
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
