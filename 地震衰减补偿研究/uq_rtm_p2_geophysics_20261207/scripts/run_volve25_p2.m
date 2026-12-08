function run_volve25_p2(nthreads)
% WP-2: Volve 4-25 Hz (85 freqs, df=0.25 Hz) Zero-LU P2 Full-Depth Verification
%   Reuses 100% read-only P1 85-freq full-depth 3-moment caches (ac_worker_1..3of3.mat)
%   with exact w-weighted median tstar_anc (0.00% overburden clipping) — ZERO new LU solves!
%   Addresses P1_G5 FAIL & independent peer-review findings M1, M3, M6, M7:
%     1. Fair 20 dB soft-cap deterministic baselines W1b20 + UQW1b20 + mean-unbiased MU (28 methods)
%     2. Zero-well-leakage data-driven anchor-to-reservoir effective Q estimation (OLS, Huber-IRLS,
%        8-block lateral leave-one-block-out spatial CV + jackknife SE + blue-reflectivity color sens.)
%     3. Full 28-method evaluation at BOTH nominal Q=120 (over-comp stress test) AND blind Q_eff_huber
%     4. Dense multi-Q sensitivity sweep Q in {80, 100, 120, 160, 200, 250, 300, 350, Q_ols, Q_huber}
%     5. Real-data FreqNormLap ablation (NoLap vs FreqNormLap on Volve 4-25 Hz, closing M3!)
%     6. Saves med_w_EB (all 5 geoms), F14_BestLag80_m, F5_Broad, per-m arrays & res_slope_by_m (M7!)

if nargin < 1 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts'); % fld_setup
addpath(here);
core = uq_rtm_p2_core();
cfg  = core.default_cfg('field_obc');

fld_cache  = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
p1_scratch = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';
p2_scratch = 'D:\tmp_uqrtm_p2_geophysics_20261207\volve25_p2';
if ~isfolder(p2_scratch), mkdir(p2_scratch); end

P = fld_setup();
nf_all = numel(P.f);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
nin = P.nzi * P.nxi;
vmig_in_2d = double(P.vmig(P.in{1}, P.in{2}));

wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
rm = wres_mask(:); am = anc_mask(:);
iz_res = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
ix_res = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
iz_ovb = find(z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));

glist = {'str','sstr','b1','b2','sb2'};
fprintf('=== WP-2: Volve 4-25 Hz P2 Full-Depth Zero-LU Evaluation ===\n');
G = load(fullfile(p1_scratch, 'volve25_p1_geom.mat'), ...
    'w_str','TS_str','w_sstr','TS_sstr','w_b1','TS_b1','w_b2','TS_b2','w_sb2','TS_sb2', ...
    'tanc_old','tanc_new','tres_wmed','neff_res','ovb_clip_new','dip_meta');
mu_map = struct(); max_ts_rel = 0.0;
for i = 1:numel(glist)
    gn = glist{i};
    wg = G.(['w_' gn]);
    tr = max(G.(['TS_' gn]) - single(G.tanc_new.(gn)), single(0));
    mu_map.(gn) = sum(wg .* tr, 2) ./ max(sum(wg, 2), single(1e-12));
    max_ts_rel = max(max_ts_rel, double(max(tr(:))));
end
tanc_old = G.tanc_old; tanc_new = G.tanc_new; tres_wmed = G.tres_wmed;
neff_res = G.neff_res; ovb_clip_new = G.ovb_clip_new; dip_meta = G.dip_meta;
clear G

% Load P1 85-freq full-depth 3-moment caches (read-only)
I_raw = zeros(nin, nf_all, 'single');
D_all = struct();
for i = 1:numel(glist)
    gn = glist{i};
    D_all.(['I_'   gn]) = zeros(nin, nf_all, 'single');
    D_all.(['If1_' gn]) = zeros(nin, nf_all, 'single');
    D_all.(['If3_' gn]) = zeros(nin, nf_all, 'single');
    D_all.(['J0_'  gn]) = complex(zeros(nin, nf_all, 'single'));
    D_all.(['J1_'  gn]) = complex(zeros(nin, nf_all, 'single'));
    D_all.(['J2_'  gn]) = complex(zeros(nin, nf_all, 'single'));
end
for w = 1:3
    S = load(fullfile(p1_scratch, sprintf('ac_worker_%dof3.mat', w)));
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
fprintf('  RAW_R0 repro vs state1.mat: rel_L2 = %.2e\n', r0_rel_err);

% Symmetric zero-parameter est_eb_v2 & PSAE for ALL 5 geometries (save w_eb stats!)
f_mid = 14.5;
INV = struct(); W_eq = struct(); beta_psae = struct(); med_w_eb = struct(); mean_w_eb = struct();
for i = 1:numel(glist)
    gn = glist{i};
    iv1 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If1_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv3 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If3_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [INV.(gn), web, ~] = core.est_eb_v2(iv1, iv3, neff_res.(gn), cfg.eb_eps_min);
    med_w_eb.(gn) = double(median(web));
    mean_w_eb.(gn) = double(mean(web));
    S_anc = arrayfun(@(q) rms(double(D_all.(['I_' gn])(am, q))), 1:nf_all);
    [W_eq.(gn), beta_psae.(gn), ~] = core.fit_psae(P.f, S_anc, [6.0, 22.0], f_mid);
end
fprintf('  med_w_EB: str=%.3f sstr=%.3f b1=%.3f b2=%.3f sb2=%.3f\n', ...
    med_w_eb.str, med_w_eb.sstr, med_w_eb.b1, med_w_eb.b2, med_w_eb.sb2);

%% STEP 1: Zero-Well-Leakage Anchor-to-Reservoir Data-Driven Effective Q + 8-Block Spatial CV
% NOTE: Well files (well_F-5.bin, well_F-14.bin) are NOT even loaded until AFTER Q_eff is finalized!
fm_sl = (P.f >= 6.0 & P.f <= 23.0);
fb_hf = (P.f >= 18.0 & P.f <= 24.0);
q0 = 120.0;
dt_res_sb2 = tres_wmed.sb2 - tanc_new.sb2; % seconds (10.464 ms at Q0=120)

S_res_sb2_eq = zeros(1, nf_all);
for jf = 1:nf_all
    ve = W_eq.sb2(jf) * double(D_all.I_sb2(:, jf));
    S_res_sb2_eq(jf) = rms(ve(rm));
end
q_est_full = core.est_q_eff_spectral_ratio(P.f, S_res_sb2_eq, dt_res_sb2, q0, [6.0, 23.0], [30.0, 600.0], [0.0, 0.15, 0.28]);
q_eff_huber = q_est_full.Q_eff_huber;
q_eff_ols   = q_est_full.Q_eff_ols;
fprintf('  [Zero-Well-Leakage Blind Q_eff] OLS=%.1f (beta=%+.5f, R2=%.3f) | Huber=%.1f (beta=%+.5f) | blue_sens[0,0.15,0.28]=[%.1f, %.1f, %.1f]\n', ...
    q_eff_ols, q_est_full.beta_ols, q_est_full.r2_ols, q_eff_huber, q_est_full.beta_huber, ...
    q_est_full.Q_eff_blue_sens(1), q_est_full.Q_eff_blue_sens(2), q_est_full.Q_eff_blue_sens(3));

% 8-block lateral leave-one-block-out cross-validation across x in [-2500, 1500] m (500 m blocks)
n_blk = 8;
x_edges = linspace(cfg.res_x_m(1), cfg.res_x_m(2), n_blk + 1);
blk_masks = cell(1, n_blk);
blk_spec_eq = zeros(n_blk, nf_all);
for ib = 1:n_blk
    if ib < n_blk
        bm = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= x_edges(ib) & Xin < x_edges(ib+1));
    else
        bm = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= x_edges(ib) & Xin <= x_edges(ib+1));
    end
    blk_masks{ib} = bm(:);
    for jf = 1:nf_all
        ve = W_eq.sb2(jf) * double(D_all.I_sb2(:, jf));
        blk_spec_eq(ib, jf) = rms(ve(blk_masks{ib}));
    end
end

s70 = core.gain_s_exact(70);
s20 = core.gain_s_exact(20);
min_m_global = min(0.5, 0.5 * (80.0 / q0));
xmax_rel = 1.05 * max_ts_rel / min_m_global + 1e-6;
xg_rel = linspace(0, xmax_rel, 1601); % finer table covering down to Q=40 without clipping

jack_invq_1000 = zeros(1, n_blk);
blk_q_indiv = zeros(1, n_blk);
cv_q_train = zeros(1, n_blk);
cv_sl_eq = zeros(1, n_blk);
cv_sl_sym20 = zeros(1, n_blk);
cv_sl_uq1 = zeros(1, n_blk);
cv_sl_w1b20 = zeros(1, n_blk);
cv_ghf_sym20 = zeros(1, n_blk);
cv_ghf_uq1 = zeros(1, n_blk);
for ib = 1:n_blk
    e_ind = core.est_q_eff_spectral_ratio(P.f, blk_spec_eq(ib, :), dt_res_sb2, q0, [6.0, 23.0]);
    blk_q_indiv(ib) = e_ind.Q_eff_ols;
    tr_idx = setdiff(1:n_blk, ib);
    s_tr = sqrt(mean(blk_spec_eq(tr_idx, :).^2, 1)); % RMS power-averaged across 7 training blocks
    e_tr = core.est_q_eff_spectral_ratio(P.f, s_tr, dt_res_sb2, q0, [6.0, 23.0]);
    jack_invq_1000(ib) = e_tr.invq_1000_ols;
    cv_q_train(ib) = e_tr.Q_eff_ols;
    m_tr = e_tr.Q_eff_ols / q0;
    bm = blk_masks{ib};
    s_eq_b = blk_spec_eq(ib, :);
    s_s20_b = zeros(1, nf_all); s_uq1_b = s_s20_b; s_w20_b = s_s20_b;
    for jf = 1:nf_all
        f = P.f(jf); wp = W_eq.sb2(jf);
        iv_b = INV.sb2(bm, jf); mu_b = mu_map.sb2(bm);
        j0b = D_all.J0_sb2(bm, jf); j1b = D_all.J1_sb2(bm, jf); j2b = D_all.J2_sb2(bm, jf);
        s_s20_b(jf) = rms(wp * double(core.eval_3moment_rel(j0b, j1b, j2b, mu_b, iv_b, f, m_tr, cfg.sig, 0.50, 25.0, xg_rel, s20)));
        s_uq1_b(jf) = rms(wp * double(core.eval_3moment_rel(j0b, j1b, j2b, mu_b, iv_b, f, m_tr, cfg.sig, 0.00, 25.0, xg_rel, s70)));
        s_w20_b(jf) = rms(wp * double(core.eval_3moment_rel(j0b, j1b, j2b, mu_b, iv_b, f, m_tr, 0.0,     0.00, 25.0, xg_rel, s20)));
    end
    pe = polyfit(P.f(fm_sl), log(max(s_eq_b(fm_sl), 1e-30)), 1);
    ps = polyfit(P.f(fm_sl), log(max(s_s20_b(fm_sl), 1e-30)), 1);
    pu = polyfit(P.f(fm_sl), log(max(s_uq1_b(fm_sl), 1e-30)), 1);
    pw = polyfit(P.f(fm_sl), log(max(s_w20_b(fm_sl), 1e-30)), 1);
    cv_sl_eq(ib) = pe(1); cv_sl_sym20(ib) = ps(1); cv_sl_uq1(ib) = pu(1); cv_sl_w1b20(ib) = pw(1);
    cv_ghf_sym20(ib) = median(s_s20_b(fb_hf) ./ max(s_eq_b(fb_hf), 1e-30));
    cv_ghf_uq1(ib)   = median(s_uq1_b(fb_hf) ./ max(s_eq_b(fb_hf), 1e-30));
end
jk_mean = mean(jack_invq_1000);
jk_se   = sqrt((n_blk - 1.0) / n_blk * sum((jack_invq_1000 - jk_mean).^2));
cv_flat_sym20 = (abs(mean(cv_sl_eq)) - abs(mean(cv_sl_sym20))) / max(abs(mean(cv_sl_eq)), 1e-12);
cv_flat_uq1   = (abs(mean(cv_sl_eq)) - abs(mean(cv_sl_uq1)))   / max(abs(mean(cv_sl_eq)), 1e-12);
cv_info = struct('n_blocks', n_blk, 'x_edges_m', x_edges, ...
    'blk_Q_indiv', blk_q_indiv, 'cv_Q_train', cv_q_train, ...
    'jackknife_invq1000_mean', jk_mean, 'jackknife_invq1000_se', jk_se, ...
    'implied_sigma_Q', jk_se / max(abs(jk_mean), 1e-6), ...
    'cv_slope_eq', cv_sl_eq, 'cv_slope_UQWSym20', cv_sl_sym20, 'cv_slope_UQW1b', cv_sl_uq1, 'cv_slope_W1b20', cv_sl_w1b20, ...
    'cv_mean_slope_eq', mean(cv_sl_eq), 'cv_mean_slope_UQWSym20', mean(cv_sl_sym20), ...
    'cv_mean_slope_UQW1b', mean(cv_sl_uq1), 'cv_mean_slope_W1b20', mean(cv_sl_w1b20), ...
    'cv_flatten_frac_UQWSym20', cv_flat_sym20, 'cv_flatten_frac_UQW1b', cv_flat_uq1, ...
    'cv_G_HF_UQWSym20_mean', mean(cv_ghf_sym20), 'cv_G_HF_UQW1b_mean', mean(cv_ghf_uq1));
fprintf('  [8-Block Spatial CV] 1000/Q=%.2f +/- %.2f (sigma_Q=%.2f) | slope_eq=%+.5f -> Sym20=%+.5f (flat=%.1f%%, G_HF=%.3fx)\n', ...
    jk_mean, jk_se, cv_info.implied_sigma_Q, mean(cv_sl_eq), mean(cv_sl_sym20), cv_flat_sym20*100, mean(cv_ghf_sym20));

%% Now load well logs strictly for POST-ESTIMATION scoring (zero leak into Q_eff)
w5  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z_in, x_in);
w14 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z_in, x_in);
R0_img = core.prep_image(double(sum(I_raw, 2)), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[bw_r0, ~] = core.res_band(R0_img(iz_res, ix_res), P.dx, 256);
rb5_r0  = core.bp_z(w5.rw,  w5.dzw,  bw_r0(1), bw_r0(2));
rb5_br  = core.bp_z(w5.rw,  w5.dzw,  bw_r0(1), 16.0);
rb14_r0 = core.bp_z(w14.rw, w14.dzw, bw_r0(1), bw_r0(2));

%% STEP 2: Full 28-Method Benchmark at (a) Nominal Q=120 and (b) Blind Q_eff_ols (primary data-driven)
ms_base = [0.5, 1.0, 2.0];
suite_q120 = eval_full_suite_v25(120.0, ms_base, I_raw, D_all, mu_map, INV, W_eq, P, z_in, cfg, ...
    rm, iz_res, ix_res, iz_ovb, fm_sl, fb_hf, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, xg_rel, s70, s20, core, false);
suite_qeff = eval_full_suite_v25(q_eff_ols, ms_base, I_raw, D_all, mu_map, INV, W_eq, P, z_in, cfg, ...
    rm, iz_res, ix_res, iz_ovb, fm_sl, fb_hf, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, xg_rel, s70, s20, core, false);
suite_qhub = eval_full_suite_v25(q_eff_huber, ms_base, I_raw, D_all, mu_map, INV, W_eq, P, z_in, cfg, ...
    rm, iz_res, ix_res, iz_ovb, fm_sl, fb_hf, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, xg_rel, s70, s20, core, false);

fprintf('  [Q=120  Hero] F5(30)=%.4f sl=%+.5f G_HF=%.3fx | W1b20 F5(30)=%.4f sl=%+.5f G_HF=%.3fx\n', ...
    suite_q120.methods.SoftDSA_Bent_v2_UQWSym20_PAnc_25.F5_R0band_mean, suite_q120.res_slope.SoftDSA_Bent_v2_UQWSym20_PAnc_25, ...
    suite_q120.G_HF_18_24.SoftDSA_Bent_v2_UQWSym20_PAnc_25, ...
    suite_q120.methods.SoftDSA_Bent_v2_W1b20_PAnc_25.F5_R0band_mean, suite_q120.res_slope.SoftDSA_Bent_v2_W1b20_PAnc_25, ...
    suite_q120.G_HF_18_24.SoftDSA_Bent_v2_W1b20_PAnc_25);
fprintf('  [Q=%.0f Hero] F5(30)=%.4f sl=%+.5f (flat=%.1f%%) G_HF=%.3fx | MU sl=%+.5f G_HF=%.3fx\n', ...
    q_eff_ols, suite_qeff.methods.SoftDSA_Bent_v2_UQWSym20_PAnc_25.F5_R0band_mean, ...
    suite_qeff.res_slope.SoftDSA_Bent_v2_UQWSym20_PAnc_25, ...
    (abs(suite_qeff.res_slope.SoftDSA_Bent_v2_R0_Eq) - abs(suite_qeff.res_slope.SoftDSA_Bent_v2_UQWSym20_PAnc_25))/abs(suite_qeff.res_slope.SoftDSA_Bent_v2_R0_Eq)*100, ...
    suite_qeff.G_HF_18_24.SoftDSA_Bent_v2_UQWSym20_PAnc_25, ...
    suite_qeff.res_slope.SoftDSA_Bent_v2_UQWSym20_MU_PAnc_25, suite_qeff.G_HF_18_24.SoftDSA_Bent_v2_UQWSym20_MU_PAnc_25);

%% STEP 3: Multi-Q Sensitivity Sweep (SoftDSA_Bent_v2, m=1 at each Q_nom)
q_grid = unique(round([80, 100, 120, 160, 200, 250, 300, 350, q_eff_ols, q_eff_huber], 2));
ms_q = q_grid / q0;
nq = numel(q_grid);
sw_defs = { ...
    {'R0_Eq',       'r0', 0.0,     0.00, s70, false}, ...
    {'PH',          'ph', 0.0,     0.00, s70, false}, ...
    {'IQ70',        'iq', 0.0,     0.00, s70, false}, ...
    {'W1b',         'op', 0.0,     0.00, s70, false}, ...
    {'W1b20',       'op', 0.0,     0.00, s20, false}, ...
    {'UQW1b',       'op', cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',     'op', cfg.sig, 0.00, s20, false}, ...
    {'UQWRel025',   'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',      'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op', cfg.sig, 0.50, s20, true}};
multi_q = struct('Q_grid', q_grid, 'methods', struct());
z_iv = zeros(nin, 1, 'single');
s_eq_ref = S_res_sb2_eq;
for id = 1:numel(sw_defs)
    sd = sw_defs{id}; kn = sd{1}; kind = sd{2};
    if strcmp(kind, 'r0')
        M_img = zeros(nin, 1); sp_m = zeros(1, nf_all);
        for jf = 1:nf_all
            ve = W_eq.sb2(jf) * double(D_all.I_sb2(:, jf));
            M_img = M_img + ve; sp_m(jf) = rms(ve(rm));
        end
        p_sl = polyfit(P.f(fm_sl), log(max(sp_m(fm_sl), 1e-30)), 1);
        st_q = score_v25(M_img, core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb);
        multi_q.methods.(kn) = struct('res_slope', repmat(p_sl(1), 1, nq), 'G_HF', ones(1, nq), ...
            'F5_30', repmat(st_q.F5_R0band, 1, nq), 'F5_30_trunc', repmat(st_q.F5_R0band_trunc, 1, nq), ...
            'F5_L0', repmat(st_q.F5_ZeroLag, 1, nq), 'F14_80', repmat(st_q.F14_Lag80, 1, nq), ...
            'Smile_Frac', repmat(st_q.Smile_Frac, 1, nq));
    else
        M_img = zeros(nin, nq); sp_m = zeros(nq, nf_all);
        for jf = 1:nf_all
            f = P.f(jf); wp = W_eq.sb2(jf);
            if strcmp(kind, 'ph'), ivv = Inf;
            elseif strcmp(kind, 'iq'), ivv = z_iv;
            else, ivv = INV.sb2(:, jf); end
            imf = wp * double(core.eval_3moment_rel(D_all.J0_sb2(:,jf), D_all.J1_sb2(:,jf), D_all.J2_sb2(:,jf), ...
                mu_map.sb2, ivv, f, ms_q, sd{3}, sd{4}, 25.0, xg_rel, sd{5}, sd{6}));
            M_img = M_img + imf;
            sp_m(:, jf) = sqrt(mean(imf(rm, :).^2, 1))';
        end
        sl_v = zeros(1, nq); ghf_v = zeros(1, nq);
        for iq = 1:nq
            p_sl = polyfit(P.f(fm_sl), log(max(sp_m(iq, fm_sl), 1e-30)), 1);
            sl_v(iq) = p_sl(1);
            ghf_v(iq) = median(sp_m(iq, fb_hf) ./ max(s_eq_ref(fb_hf), 1e-30));
        end
        st_q = score_v25(M_img, core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb);
        multi_q.methods.(kn) = struct('res_slope', sl_v, 'G_HF', ghf_v, ...
            'F5_30', st_q.F5_R0band, 'F5_30_trunc', st_q.F5_R0band_trunc, ...
            'F5_L0', st_q.F5_ZeroLag, 'F14_80', st_q.F14_Lag80, 'Smile_Frac', st_q.Smile_Frac);
    end
end

%% STEP 4: Real-Data FreqNormLap Ablation on Volve 4-25 Hz (closing M3!)
fprintf('  Running real-data FreqNormLap ablation on Volve 4-25 Hz...\n');
I_sb2_L = zeros(nin, nf_all, 'single'); If1_sb2_L = I_sb2_L; If3_sb2_L = I_sb2_L;
S_anc_L = zeros(1, nf_all);
for jf = 1:nf_all
    f = P.f(jf);
    L3 = core.laplacian_norm_2d_batch([D_all.I_sb2(:,jf), D_all.If1_sb2(:,jf), D_all.If3_sb2(:,jf)], vmig_in_2d, P.dx, f);
    I_sb2_L(:,jf)   = single(L3(:,1));
    If1_sb2_L(:,jf) = single(L3(:,2));
    If3_sb2_L(:,jf) = single(L3(:,3));
    S_anc_L(jf) = rms(L3(am, 1));
end
iv1_L = core.band_inv_snr(I_sb2_L, If1_sb2_L, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv3_L = core.band_inv_snr(I_sb2_L, If3_sb2_L, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[inv_sb2_L, web_L, ~] = core.est_eb_v2(iv1_L, iv3_L, neff_res.sb2, cfg.eb_eps_min);
[weq_sb2_L, beta_L, ~] = core.fit_psae(P.f, S_anc_L, [6.0, 22.0], f_mid);
clear I_sb2_L If1_sb2_L If3_sb2_L iv1_L iv3_L

lap_ablation = struct('med_w_EB_lap', double(median(web_L)), 'beta_psae_lap', beta_L, 'Q120', struct(), 'Qeff', struct());
lap_ops = { ...
    {'R0_Eq',       'eq',  0,       0,    s70}, ...
    {'RAW_R0',      'raw', 0,       0,    s70}, ...
    {'PH',          'ph',  0,       0,    s70}, ...
    {'W1b',         'op',  0,       0,    s70}, ...
    {'W1b20',       'op',  0,       0,    s20}, ...
    {'UQW1b',       'op',  cfg.sig, 0,    s70}, ...
    {'UQWSym20',    'op',  cfg.sig, 0.50, s20}};
for qt = 1:2
    if qt == 1, qtag = 'Q120'; qval = 120.0; else, qtag = 'Qeff'; qval = q_eff_ols; end
    ms_t = ms_base * (qval / q0);
    s_eq_L = zeros(1, nf_all);
    for io = 1:numel(lap_ops)
        lo = lap_ops{io}; kn = lo{1}; kind = lo{2};
        nc = 1 + (numel(ms_t) - 1) * ~ismember(kind, {'raw','eq'});
        M_L = zeros(nin, nc); sp_L = zeros(1, nf_all);
        for jf = 1:nf_all
            f = P.f(jf);
            if strcmp(kind, 'raw')
                raw_c = double(I_raw(:, jf));
            elseif strcmp(kind, 'eq')
                raw_c = weq_sb2_L(jf) * double(D_all.I_sb2(:, jf));
            else
                if strcmp(kind, 'ph'), ivv = Inf; else, ivv = inv_sb2_L(:, jf); end
                raw_c = weq_sb2_L(jf) * double(core.eval_3moment_rel(D_all.J0_sb2(:,jf), D_all.J1_sb2(:,jf), D_all.J2_sb2(:,jf), ...
                    mu_map.sb2, ivv, f, ms_t, lo{3}, lo{4}, 25.0, xg_rel, lo{5}));
            end
            lf = core.laplacian_norm_2d_batch(raw_c, vmig_in_2d, P.dx, f);
            M_L = M_L + lf;
            sp_L(jf) = rms(lf(rm, min(2, nc)));
        end
        if strcmp(kind, 'eq'), s_eq_L = sp_L; end
        psl = polyfit(P.f(fm_sl), log(max(sp_L(fm_sl), 1e-30)), 1);
        ghf = median(sp_L(fb_hf) ./ max(s_eq_L(fb_hf), 1e-30));
        stl = score_v25(M_L, core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb);
        stl.res_slope = psl(1); stl.G_HF_18_24 = ghf;
        lap_ablation.(qtag).(kn) = stl;
    end
end
fprintf('  [FreqNormLap Q=120] R0_Eq F5=%.4f sl=%+.4f | UQWSym20 F5=%.4f sl=%+.4f G=%.2fx\n', ...
    lap_ablation.Q120.R0_Eq.F5_R0band_mean, lap_ablation.Q120.R0_Eq.res_slope, ...
    lap_ablation.Q120.UQWSym20.F5_R0band_mean, lap_ablation.Q120.UQWSym20.res_slope, lap_ablation.Q120.UQWSym20.G_HF_18_24);

% Save compact figure sections for later publication plotting
save(fullfile(p2_scratch, 'volve25_p2_plot_sections.mat'), 'z_in', 'x_in', 'q_grid', 'multi_q', 'q_est_full', 'cv_info', '-v7');

tanc_meta = struct('tanc_old_ms', scale_fields(tanc_old, 1e3), 'tanc_new_wmed_ms', scale_fields(tanc_new, 1e3), ...
                   'tres_wmed_ms', scale_fields(tres_wmed, 1e3), 'ovb_clip_new', ovb_clip_new);
out = struct( ...
    'dataset', 'volve_4_25hz_p2_fulldepth_zerolu', 'f', P.f, 'm_rel', ms_base, ...
    'r0_repro_rel_l2', r0_rel_err, 'bw_r0_cyckm', bw_r0, 'dip_meta', dip_meta, ...
    'n_eff', neff_res, 'med_w_EB', med_w_eb, 'mean_w_EB', mean_w_eb, 'psae', beta_psae, ...
    'tstar_anc_p2', tanc_meta, ...
    'blind_q_eff_zero_well_leak', q_est_full, 'spatial_8block_cv', cv_info, ...
    'suite_Q120_nominal', suite_q120, 'suite_Qeff_ols', suite_qeff, 'suite_Qeff_huber', suite_qhub, ...
    'multi_Q_sweep', multi_q, 'freqnormlap_ablation', lap_ablation, ...
    'elapsed_s', toc(t_all));

fn_out = fullfile(res_dir, 'volve25_p2_fulldepth.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('=== Saved %s in %.1fs ===\n', fn_out, out.elapsed_s);
end

function suite = eval_full_suite_v25(q_nom, ms_base, I_raw, D_all, mu_map, INV, W_eq, P, z_in, cfg, ...
    rm, iz_res, ix_res, iz_ovb, fm_sl, fb_hf, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, xg_rel, s70, s20, core, ~)
nf_all = numel(P.f); nin = size(I_raw, 1);
ms_eval = ms_base * (q_nom / 120.0);
nm = numel(ms_eval); m1_idx = 2;

mkeys = { ...
    'RAW_R0', 'DSA_Str_R0', 'DSA_Str_R0_Eq', 'SoftDSA_Str_R0_Eq', ...
    'DSA_Bent_v1_R0_Eq', 'DSA_Bent_v2_R0_Eq', 'SoftDSA_Bent_v2_R0', 'SoftDSA_Bent_v2_R0_Eq', ...
    'DSA_Str_UQW1b_PAnc_25', 'SoftDSA_Str_IQ70_PAnc_25', 'SoftDSA_Str_W1b_PAnc_25', 'SoftDSA_Str_W1b20_PAnc_25', ...
    'SoftDSA_Str_UQW1b_PAnc_25', 'SoftDSA_Str_UQWSym20_PAnc_25', ...
    'DSA_Bent_v1_UQW1b_PAnc_25', 'DSA_Bent_v2_UQW1b_PAnc_25', 'DSA_Bent_v2_UQWSym20_PAnc_25', ...
    'SoftDSA_Bent_v2_PH_PAnc_25', 'SoftDSA_Bent_v2_IQ70_PAnc_25', 'SoftDSA_Bent_v2_W1b_PAnc_25', ...
    'SoftDSA_Bent_v2_W1b20_PAnc_25', 'SoftDSA_Bent_v2_UQW1b_PAnc_25', 'SoftDSA_Bent_v2_UQW1b20_PAnc_25', ...
    'SoftDSA_Bent_v2_UQW1b_MU_PAnc_25', 'SoftDSA_Bent_v2_UQWRel025_PAnc_25', ...
    'SoftDSA_Bent_v2_UQWSym_PAnc_25', 'SoftDSA_Bent_v2_UQWSym20_PAnc_25', 'SoftDSA_Bent_v2_UQWSym20_MU_PAnc_25'};
r0_set = {'RAW_R0','DSA_Str_R0','DSA_Str_R0_Eq','SoftDSA_Str_R0_Eq', ...
          'DSA_Bent_v1_R0_Eq','DSA_Bent_v2_R0_Eq','SoftDSA_Bent_v2_R0','SoftDSA_Bent_v2_R0_Eq'};

Img = struct(); spec_res = struct(); spec_by_m = struct();
for ik = 1:numel(mkeys)
    nc = 1 + (nm - 1) * ~ismember(mkeys{ik}, r0_set);
    Img.(mkeys{ik}) = zeros(nin, nc);
    spec_res.(mkeys{ik}) = zeros(1, nf_all);
    spec_by_m.(mkeys{ik}) = zeros(nc, nf_all);
end
z_iv = zeros(nin, 1, 'single');

for jf = 1:nf_all
    f = P.f(jf);
    v_r0 = double(I_raw(:,jf));       Img.RAW_R0 = Img.RAW_R0 + v_r0;             spec_res.RAW_R0(jf) = rms(v_r0(rm)); spec_by_m.RAW_R0(1,jf)=spec_res.RAW_R0(jf);
    v_s0 = double(D_all.I_str(:,jf)); Img.DSA_Str_R0 = Img.DSA_Str_R0 + v_s0;     spec_res.DSA_Str_R0(jf) = rms(v_s0(rm)); spec_by_m.DSA_Str_R0(1,jf)=spec_res.DSA_Str_R0(jf);
    v_sb0= double(D_all.I_sb2(:,jf)); Img.SoftDSA_Bent_v2_R0 = Img.SoftDSA_Bent_v2_R0 + v_sb0; spec_res.SoftDSA_Bent_v2_R0(jf) = rms(v_sb0(rm)); spec_by_m.SoftDSA_Bent_v2_R0(1,jf)=spec_res.SoftDSA_Bent_v2_R0(jf);

    r0_eq_pairs = {{'DSA_Str_R0_Eq','str'}, {'SoftDSA_Str_R0_Eq','sstr'}, {'DSA_Bent_v1_R0_Eq','b1'}, ...
                   {'DSA_Bent_v2_R0_Eq','b2'}, {'SoftDSA_Bent_v2_R0_Eq','sb2'}};
    for ip = 1:numel(r0_eq_pairs)
        kn = r0_eq_pairs{ip}{1}; gn = r0_eq_pairs{ip}{2};
        ve = W_eq.(gn)(jf) * double(D_all.(['I_' gn])(:,jf));
        Img.(kn) = Img.(kn) + ve;
        spec_res.(kn)(jf) = rms(ve(rm)); spec_by_m.(kn)(1,jf) = spec_res.(kn)(jf);
    end

    op_specs = { ...
        {'DSA_Str_UQW1b_PAnc_25',             'str',  cfg.sig, 0.00, s70, INV.str(:,jf),  false}, ...
        {'SoftDSA_Str_IQ70_PAnc_25',          'sstr', 0.0,     0.00, s70, z_iv,           false}, ...
        {'SoftDSA_Str_W1b_PAnc_25',           'sstr', 0.0,     0.00, s70, INV.sstr(:,jf), false}, ...
        {'SoftDSA_Str_W1b20_PAnc_25',         'sstr', 0.0,     0.00, s20, INV.sstr(:,jf), false}, ...
        {'SoftDSA_Str_UQW1b_PAnc_25',         'sstr', cfg.sig, 0.00, s70, INV.sstr(:,jf), false}, ...
        {'SoftDSA_Str_UQWSym20_PAnc_25',      'sstr', cfg.sig, 0.50, s20, INV.sstr(:,jf), false}, ...
        {'DSA_Bent_v1_UQW1b_PAnc_25',         'b1',   cfg.sig, 0.00, s70, INV.b1(:,jf),   false}, ...
        {'DSA_Bent_v2_UQW1b_PAnc_25',         'b2',   cfg.sig, 0.00, s70, INV.b2(:,jf),   false}, ...
        {'DSA_Bent_v2_UQWSym20_PAnc_25',      'b2',   cfg.sig, 0.50, s20, INV.b2(:,jf),   false}, ...
        {'SoftDSA_Bent_v2_PH_PAnc_25',        'sb2',  0.0,     0.00, s70, Inf,            false}, ...
        {'SoftDSA_Bent_v2_IQ70_PAnc_25',      'sb2',  0.0,     0.00, s70, z_iv,           false}, ...
        {'SoftDSA_Bent_v2_W1b_PAnc_25',       'sb2',  0.0,     0.00, s70, INV.sb2(:,jf),  false}, ...
        {'SoftDSA_Bent_v2_W1b20_PAnc_25',     'sb2',  0.0,     0.00, s20, INV.sb2(:,jf),  false}, ...
        {'SoftDSA_Bent_v2_UQW1b_PAnc_25',     'sb2',  cfg.sig, 0.00, s70, INV.sb2(:,jf),  false}, ...
        {'SoftDSA_Bent_v2_UQW1b20_PAnc_25',   'sb2',  cfg.sig, 0.00, s20, INV.sb2(:,jf),  false}, ...
        {'SoftDSA_Bent_v2_UQW1b_MU_PAnc_25',  'sb2',  cfg.sig, 0.00, s70, INV.sb2(:,jf),  true},  ...
        {'SoftDSA_Bent_v2_UQWRel025_PAnc_25', 'sb2',  cfg.sig, 0.25, s70, INV.sb2(:,jf),  false}, ...
        {'SoftDSA_Bent_v2_UQWSym_PAnc_25',    'sb2',  cfg.sig, 0.50, s70, INV.sb2(:,jf),  false}, ...
        {'SoftDSA_Bent_v2_UQWSym20_PAnc_25',  'sb2',  cfg.sig, 0.50, s20, INV.sb2(:,jf),  false}, ...
        {'SoftDSA_Bent_v2_UQWSym20_MU_PAnc_25','sb2', cfg.sig, 0.50, s20, INV.sb2(:,jf),  true}};
    for io = 1:numel(op_specs)
        sp = op_specs{io}; kn = sp{1}; gn = sp{2};
        im_f = W_eq.(gn)(jf) * double(core.eval_3moment_rel( ...
            D_all.(['J0_' gn])(:,jf), D_all.(['J1_' gn])(:,jf), D_all.(['J2_' gn])(:,jf), ...
            mu_map.(gn), sp{6}, f, ms_eval, sp{3}, sp{4}, 25.0, xg_rel, sp{5}, sp{7}));
        Img.(kn) = Img.(kn) + im_f;
        spec_res.(kn)(jf) = rms(im_f(rm, m1_idx));
        spec_by_m.(kn)(:, jf) = sqrt(mean(im_f(rm, :).^2, 1))';
    end
end

sb_eq = spec_res.SoftDSA_Bent_v2_R0_Eq;
suite = struct('Q_nom', q_nom, 'm_rel', ms_base, 'methods', struct(), 'res_slope', struct(), 'res_slope_by_m', struct(), 'G_HF_18_24', struct());
for ik = 1:numel(mkeys)
    key = mkeys{ik};
    suite.methods.(key) = score_v25(Img.(key), core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb);
    p_sl = polyfit(P.f(fm_sl), log(max(spec_res.(key)(fm_sl), 1e-30)), 1);
    suite.res_slope.(key) = p_sl(1);
    nc = size(spec_by_m.(key), 1);
    sl_m = zeros(1, nc);
    for c = 1:nc
        pm = polyfit(P.f(fm_sl), log(max(spec_by_m.(key)(c, fm_sl), 1e-30)), 1);
        sl_m(c) = pm(1);
    end
    suite.res_slope_by_m.(key) = sl_m;
    suite.G_HF_18_24.(key) = median(spec_res.(key)(fb_hf) ./ max(sb_eq(fb_hf), 1e-30));
end
end

function s = scale_fields(st, fac)
f = fieldnames(st); s = struct();
for i = 1:numel(f), s.(f{i}) = st.(f{i}) * fac; end
end

function st = score_v25(M, core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb)
nc = size(M, 2);
f5_r0=zeros(1,nc); f5_l0=f5_r0; f5_lag=f5_r0; f5_r0_tr=f5_r0; f5_br=f5_r0;
f5_80=f5_r0; f5_lag80=f5_r0; f5_80_tr=f5_r0; f5_up=f5_r0; f5_lo=f5_r0;
f14_r0=f5_r0; f14_l0=f5_r0; f14_lag=f5_r0; f14_80=f5_r0; f14_lag80=f5_r0; f14_80_tr=f5_r0;
cen=f5_r0; smf=f5_r0;
for c = 1:nc
    A = core.prep_image(M(:, c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5_r0(c), f5_lag(c), f5_l0(c), tr5_30, trc5_30] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
    f5_r0_tr(c) = trc5_30.best_cc;
    [f5_up(c), f5_lo(c)] = core.well_tie_split(tr5_30, w5, rb5_r0, 2820.0);
    [f5_80(c), f5_lag80(c), ~, ~, trc5_80] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
    f5_80_tr(c) = trc5_80.best_cc;
    [f5_br(c), ~, ~, ~, ~] = core.well_tie_full(A, w5, rb5_br, P.dx, bw_r0(1), 16.0, 20.0, 30.0);
    [f14_r0(c), f14_lag(c), f14_l0(c), ~, ~] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
    [f14_80(c), f14_lag80(c), ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
    f14_80_tr(c) = trc14_80.best_cc;
    [~, cen(c)] = core.res_band(A(iz_res, ix_res), P.dx, 256);
    smf(c) = core.steep_smile_frac(A(iz_ovb, ix_res), P.dx, 25.0, 3.0, 25.0);
end
st = struct('F5_R0band', f5_r0, 'F5_R0band_mean', mean(f5_r0), 'F5_R0band_trunc', f5_r0_tr, 'F5_R0band_trunc_mean', mean(f5_r0_tr), ...
    'F5_Broad', f5_br, 'F5_Broad_mean', mean(f5_br), 'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
    'F5_Lag80', f5_80, 'F5_Lag80_mean', mean(f5_80), 'F5_BestLag80_m', f5_lag80, 'F5_Lag80_trunc_mean', mean(f5_80_tr), ...
    'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
    'F14_R0band', f14_r0, 'F14_R0band_mean', mean(f14_r0), 'F14_ZeroLag', f14_l0, 'F14_BestLag_m', f14_lag, ...
    'F14_Lag80', f14_80, 'F14_Lag80_mean', mean(f14_80), 'F14_BestLag80_m', f14_lag80, 'F14_Lag80_trunc_mean', mean(f14_80_tr), ...
    'Res_Cen', cen, 'Smile_Frac', smf);
end
