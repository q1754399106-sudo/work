function rev_part_a1_strict_cv_and_id(nthreads)
% R-WP1 (Part A1): Strict Fold-Internal 8-Block Spatial CV & Unclamped 1/Q Identifiability Audit
% (uq_rtm_p3_rev_20261209). Strictly read-only on P1/P2/P3 historical caches.
%
% Outputs:
%   results/rev_a1_strict_cv_and_id.json
%
% Covers:
%   1. Exact reproduction of P3 shared-prior 8-block CV (mean-signed & per-block abs slopes,
%      plus same-cap UQW1b20, UQW1b20_MU, UQWSym20_MU) on volve5065, viking_w4, viking_w5.
%   2. Strict fold-internal 8-block spatial CV on volve5065, viking_w4, viking_w5:
%      - Per fold b=1..8, W_psae1 is refit strictly on the 7 training blocks' shallow anchor.
%      - Per fold b=1..8, band_inv_snr_hann_masked computes local smoothed signal/flip powers
%        strictly inside the training mask (excluding held-out block x-strip) and strictly
%        inside the held-out block x-strip separately (ZERO cross-seam smoothing bleed).
%      - Per fold b=1..8, EBv2 shrinkage weights w_eb(f) are fit strictly on training pixels
%        and applied to the held-out block's isolated (iv1_te, iv3_te).
%      - Nested 7-block leave-one-block-out jackknife inside training blocks drives:
%        (i) unclamped / clamped Q_tr [30, 600], (ii) ID-Rule v1.0 (zero-comp fallback),
%        (iii) ID-Rule v1.0b (+ NW L=4 fallback), (iv) EB-Shrink continuous fallback.
%      - Transparently logs remaining full-line quantities: dip/mu (from full-line acoustic R0 & eikonal).
%   3. Unclamped 1000/Q, OLS/NW(L=4,L=10)/Huber, and strict fold-internal 8-block jackknife 95% CI
%      + ID-Rule v1.0/v1.0b/EB-Shrink across ALL 5 historical field datasets:
%        volve5081_25, volve5081_45, volve5065, viking_w4, viking_w5.

if nargin < 1 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath(here);
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
core = uq_rtm_p2_core();
U    = p3_rev_utils();
cfg  = core.default_cfg('field_obc');
s70  = single(core.gain_s_exact(70));
s20  = single(core.gain_s_exact(20));

out = struct( ...
    'experiment', 'uq_rtm_p3_rev_20261209_part_a1_strict_cv_and_id', ...
    'status_label', 'POST_HOC_REVISION_ANALYSIS_ON_FROZEN_P1_P2_P3_CACHES', ...
    'remaining_full_line_quantities_note', ['In strict fold-internal 8-block CV, shallow anchor PSAE (W_psae1), ' ...
        'EBv2 frequency shrinkage weights (w_eb), inverse-SNR box smoothing support (zero cross-seam bleed), ' ...
        'Q_eff, ID-Rule v1.0/v1.0b, EB-Shrink, and sigma_hat are all computed strictly per fold without the held-out block. ' ...
        'Blind structural dip (from uncompensated acoustic R0) and eikonal traveltime/t* moments (mu_sb2, weighted-median tanc_new) ' ...
        'remain taken from the full-window P3 precomputed geometry cache; within the held-out block, pixelwise random-flip ratios ' ...
        '(iv1_te, iv3_te) are computed strictly from the held-out block''s own isolated pixels.'], ...
    'q_bounds', [30.0, 600.0], ...
    'p3_lines', struct(), ...
    'volve5081_id_summary', struct());

line_specs = { ...
    struct('tag','volve5065', 'q0',120.0, 'fref',25.0, 'anc_z',[1000,1600], 'res_z',[2600,3200], 'x_rng',[-2500,1500], ...
           'psae_fit',[6,22], 'f_mid',14.5, 'q_fit',[6,23], 'band_hf',[18,24], 'n_blk',8), ...
    struct('tag','viking_w4', 'q0',100.0, 'fref',25.0, 'anc_z',[900,1500],  'res_z',[2200,3100], 'x_rng',[10300,13100], ...
           'psae_fit',[10,32], 'f_mid',21.5, 'q_fit',[10,34], 'band_hf',[24,34], 'n_blk',8), ...
    struct('tag','viking_w5', 'q0',100.0, 'fref',25.0, 'anc_z',[900,1500],  'res_z',[2500,3700], 'x_rng',[19850,22650], ...
           'psae_fit',[10,32], 'f_mid',21.5, 'q_fit',[10,34], 'band_hf',[24,34], 'n_blk',8)};

for il = 1:numel(line_specs)
    ls = line_specs{il};
    fprintf('=== [Part A1] Processing %s ===\n', ls.tag);
    drawnow;
    out.p3_lines.(ls.tag) = analyze_p3_line_cv(ls, cfg, s70, s20, core, U);
end

% Also evaluate unclamped 1000/Q & strict fold-internal 8-block ID-Rule v1.0 on historical Volve 5081 (4-25 & 4-45 Hz)
fprintf('=== [Part A1] Evaluating unclamped 1/Q & ID-Rule on Volve 5081 (4-25 & 4-45 Hz) ===\n');
drawnow;
out.volve5081_id_summary.volve5081_4_25hz = analyze_volve5081_25_id(cfg, core, U);
out.volve5081_id_summary.volve5081_4_45hz = analyze_volve5081_45_id(cfg, U);

out.elapsed_s = toc(t_all);
fn_out = fullfile(res_dir, 'rev_a1_strict_cv_and_id.json');
U.write_json_atomic(fn_out, out);
fprintf('=== [Part A1] Saved %s in %.1f s ===\n', fn_out, out.elapsed_s);
end

function R = analyze_p3_line_cv(ls, cfg, s70, s20, core, U)
t0 = tic;
base_dir = fullfile('D:\tmp_uqrtm_p3_field_20261209', ls.tag);
p1_dir   = fullfile(base_dir, 'p1_moments');
pr_dir   = fullfile(base_dir, 'priors');
M = jsondecode(fileread(fullfile(base_dir, 'meta.json')));
dx = double(M.dx); npml = double(M.npml);
nzi = double(M.nzi); nxi = double(M.nxi); nin = nzi * nxi;
x_all = double(M.xmin) + ((1:double(M.nx)) - npml - 1) * dx;
z_all = ((1:double(M.nz)) - npml - 1) * dx;
x_in = x_all(npml + (1:nxi));
z_in = z_all(npml + (1:nzi));
[Zin, Xin] = ndgrid(z_in, x_in);
f_run = double(M.f(:)'); nf = numel(f_run);

SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info');
mu_sb2 = SM.mu_info.sb2; clear SM
dt_sb2 = double(mu_sb2.dt_res_new_ms) * 1e-3;
neff   = double(mu_sb2.n_eff);
xg     = single(linspace(0, 1.05 * double(mu_sb2.max_ts) / (0.45 * 30.0 / ls.q0) + 1e-6, 1601));

fm   = (f_run >= ls.q_fit(1) - 1e-9) & (f_run <= ls.q_fit(2) + 1e-9);
f_hf = (f_run >= ls.band_hf(1) - 1e-9) & (f_run <= ls.band_hf(2) + 1e-9);

B = ls.n_blk;
x_edges = linspace(ls.x_rng(1), ls.x_rng(2), B + 1);
in_anc_z = (Zin >= ls.anc_z(1) & Zin <= ls.anc_z(2));
in_res_z = (Zin >= ls.res_z(1) & Zin <= ls.res_z(2));
core_x_2d = (Xin >= ls.x_rng(1) & Xin <= ls.x_rng(2));

anc_blk_lin = cell(1, B); res_blk_lin = cell(1, B); blk_col_2d = cell(1, B);
for ib = 1:B
    if ib < B
        bx = (Xin >= x_edges(ib) & Xin < x_edges(ib + 1));
    else
        bx = (Xin >= x_edges(ib) & Xin <= x_edges(ib + 1));
    end
    blk_col_2d{ib}  = bx;
    anc_blk_lin{ib} = find(in_anc_z & bx);
    res_blk_lin{ib} = find(in_res_z & bx);
end
res_all_lin = find(in_res_z & core_x_2d);
anc_all_lin = find(in_anc_z & core_x_2d);

% Load full-line J0, If1, If3 (sb2 only: ~159 MB each)
Ia = zeros(nin, nf, 'single'); F1 = Ia; F3 = Ia;
s_anc_raw_blk = zeros(B, nf);
s_res_raw_blk = zeros(B, nf);
s_anc_raw_all = zeros(1, nf);
s_res_raw_all = zeros(1, nf);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'If1_sb2', 'If3_sb2');
    Ir = real(D.J0_sb2);
    Ia(:, jf) = Ir; F1(:, jf) = D.If1_sb2; F3(:, jf) = D.If3_sb2;
    Ird = double(Ir);
    s_anc_raw_all(jf) = sqrt(mean(Ird(anc_all_lin).^2));
    s_res_raw_all(jf) = sqrt(mean(Ird(res_all_lin).^2));
    for ib = 1:B
        s_anc_raw_blk(ib, jf) = sqrt(mean(Ird(anc_blk_lin{ib}).^2));
        s_res_raw_blk(ib, jf) = sqrt(mean(Ird(res_blk_lin{ib}).^2));
    end
end

% Full-window unclamped 1/Q & ID-Rule (both refitting PSAE inside jackknife and holding PSAE fixed as P3 did)
[full_est_strict, full_dec_strict, we_full_chk, ~] = U.eval_id_rule_from_blocks( ...
    f_run, s_anc_raw_blk, s_res_raw_blk, dt_sb2, ls.q0, ls.psae_fit, ls.f_mid, ls.q_fit, [30.0, 600.0], true);
[~, full_dec_fixpsae] = U.eval_id_rule_from_blocks( ...
    f_run, s_anc_raw_blk, s_res_raw_blk, dt_sb2, ls.q0, ls.psae_fit, ls.f_mid, ls.q_fit, [30.0, 600.0], false);

% Exact P3 full-line priors for apples-to-apples leakage comparison
SP = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'iv_eb', 'w_eb', 'psae');
iv_full = SP.iv_eb; w_eb_full = double(SP.w_eb(:)'); we_p3 = double(SP.psae.W_psae1(:)'); clear SP

% Individual block unclamped 1000/Q (using both full-line PSAE and block-own PSAE)
blk_invq_shared = zeros(1, B); blk_beta_shared = zeros(1, B); blk_r2_shared = zeros(1, B); blk_hit_shared = false(1, B);
blk_invq_own    = zeros(1, B); blk_beta_own    = zeros(1, B); blk_r2_own    = zeros(1, B);
fm_p = (f_run >= ls.psae_fit(1) - 1e-9) & (f_run <= ls.psae_fit(2) + 1e-9);
for ib = 1:B
    es = U.unclamped_invq_ols_huber(f_run, we_p3 .* s_res_raw_blk(ib, :), dt_sb2, ls.q0, ls.q_fit, [30.0, 600.0]);
    blk_invq_shared(ib) = es.invq1000_ols; blk_beta_shared(ib) = es.beta_ols; blk_r2_shared(ib) = es.r2_ols; blk_hit_shared(ib) = es.hit_bound;
    ba = U.polyval_slope(f_run(fm_p), log(max(s_anc_raw_blk(ib, fm_p), 1e-30)));
    wo = exp(-ba * (f_run - ls.f_mid));
    eo = U.unclamped_invq_ols_huber(f_run, wo .* s_res_raw_blk(ib, :), dt_sb2, ls.q0, ls.q_fit, [30.0, 600.0]);
    blk_invq_own(ib) = eo.invq1000_ols; blk_beta_own(ib) = eo.beta_ols; blk_r2_own(ib) = eo.r2_ols;
end

% Compute strictly fold-internal iv_eb for each held-out block ib (zero bleed across block boundary!)
iv_te_strict = cell(1, B);
we_tr_strict = zeros(B, nf);
w_eb_tr_mat  = zeros(B, nf);
fold_beta_anc_tr = zeros(1, B);
fold_est_tr = cell(1, B);
fold_dec_tr = cell(1, B);
fold_q_clamped_shared = zeros(1, B);
fold_invq_shared      = zeros(1, B);

for ib = 1:B
    tr_idx = [1:(ib-1), (ib+1):B];
    [fe, fd, wp_tr] = U.eval_id_rule_from_blocks( ...
        f_run, s_anc_raw_blk(tr_idx, :), s_res_raw_blk(tr_idx, :), dt_sb2, ls.q0, ls.psae_fit, ls.f_mid, ls.q_fit, [30.0, 600.0], true);
    fold_est_tr{ib} = fe;
    fold_dec_tr{ib} = fd;
    we_tr_strict(ib, :) = wp_tr;
    fold_beta_anc_tr(ib) = fe.psae_beta_anc;

    % Shared-PSAE training Q (matching P3 run_p3_field_line.m L788-790)
    s_tr_sh = we_p3 .* sqrt(mean(s_res_raw_blk(tr_idx, :).^2, 1));
    esh = U.unclamped_invq_ols_huber(f_run, s_tr_sh, dt_sb2, ls.q0, ls.q_fit, [30.0, 600.0]);
    fold_q_clamped_shared(ib) = esh.Q_clamped;
    fold_invq_shared(ib)      = esh.invq1000_ols;

    % Strictly isolated spatial inverse-SNR smoothing (zero cross-seam bleed)
    mask_te = blk_col_2d{ib};
    mask_tr = core_x_2d & (~mask_te);
    [iv1_tr, iv3_tr] = U.band_inv_snr_hann_masked(Ia, F1, F3, f_run, nzi, nxi, dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3, mask_tr);
    [iv1_te, iv3_te] = U.band_inv_snr_hann_masked(Ia, F1, F3, f_run, nzi, nxi, dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3, mask_te);
    tr_lin = find(mask_tr);
    [iv_b, web_b] = U.est_eb_v2_train_apply(iv1_tr, iv3_tr, tr_lin, iv1_te, iv3_te, res_blk_lin{ib}, neff, 1e-3);
    iv_te_strict{ib} = iv_b;
    w_eb_tr_mat(ib, :) = web_b;
    clear iv1_tr iv3_tr iv1_te iv3_te
end
clear Ia F1 F3

% Diagnostic comparing strict fold-internal priors vs full-line priors
iv_log_diff_med = zeros(1, B);
for ib = 1:B
    ref_b = double(iv_full(res_blk_lin{ib}, :));
    str_b = double(iv_te_strict{ib});
    iv_log_diff_med(ib) = median(abs(log(max(str_b, 1e-6) ./ max(ref_b, 1e-6))), 'all');
end
psae_rel_diff_max = max(abs(we_tr_strict ./ we_p3 - 1.0), [], 'all');
web_abs_diff_max  = max(abs(w_eb_tr_mat - w_eb_full), [], 'all');

ops_ungated = { ...
    {'PH',          'ph', 0.0,     0.00, s70, false}, ...
    {'IQ70',        'iq', 0.0,     0.00, s70, false}, ...
    {'W1b',         'op', 0.0,     0.00, s70, false}, ...
    {'W1b20',       'op', 0.0,     0.00, s20, false}, ...
    {'UQW1b',       'op', cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',     'op', cfg.sig, 0.00, s20, false}, ...
    {'UQW1b20_MU',  'op', cfg.sig, 0.00, s20, true},  ...
    {'UQWRel025',   'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',      'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op', cfg.sig, 0.50, s20, true}};
ops_gated_idx = [4, 6, 7, 10, 11]; % W1b20, UQW1b20, UQW1b20_MU, UQWSym20, UQWSym20_MU

% Allocate spectra (B x nf)
sp_sh_eq = zeros(B, nf); sp_st_eq = zeros(B, nf);
sp_sh = struct(); sp_st_cl = struct(); sp_st_v1 = struct(); sp_st_v1b = struct(); sp_st_eb = struct();
for io = 1:numel(ops_ungated)
    on = ops_ungated{io}{1};
    sp_sh.(on) = zeros(B, nf);
    sp_st_cl.(on) = zeros(B, nf);
end
for io = ops_gated_idx
    on = ops_ungated{io}{1};
    sp_st_v1.(on)  = zeros(B, nf);
    sp_st_v1b.(on) = zeros(B, nf);
    sp_st_eb.(on)  = zeros(B, nf);
end

for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2', 'J2_sb2');
    f = f_run(jf);
    wp_s = we_p3(jf);
    for ib = 1:B
        bm = res_blk_lin{ib};
        j0 = D.J0_sb2(bm); j1 = D.J1_sb2(bm); j2 = D.J2_sb2(bm);
        mub = mu_sb2.mu(bm);
        ivs = iv_full(bm, jf);
        ivt = iv_te_strict{ib}(:, jf);
        zv  = zeros(numel(bm), 1, 'single');
        wp_t = we_tr_strict(ib, jf);

        r0_rms_raw = sqrt(mean(double(real(j0)).^2));
        sp_sh_eq(ib, jf) = wp_s * r0_rms_raw;
        sp_st_eq(ib, jf) = wp_t * r0_rms_raw;

        m_sh  = fold_q_clamped_shared(ib) / ls.q0;
        m_cl  = fold_est_tr{ib}.Q_clamped / ls.q0;
        fd    = fold_dec_tr{ib};
        has_v1  = fd.identifiable_v1;
        has_v1b = fd.identifiable_v1b_nw4;
        has_eb  = isfinite(fd.Q_eb_shrink);

        for io = 1:numel(ops_ungated)
            op = ops_ungated{io}; on = op{1}; kd = op{2};
            if strcmp(kd, 'ph'), u_s = Inf; u_t = Inf;
            elseif strcmp(kd, 'iq'), u_s = zv; u_t = zv;
            else, u_s = ivs; u_t = ivt; end
            vs = core.eval_3moment_rel(j0, j1, j2, mub, u_s, f, m_sh, op{3}, op{4}, ls.fref, xg, op{5}, op{6});
            vt = core.eval_3moment_rel(j0, j1, j2, mub, u_t, f, m_cl, op{3}, op{4}, ls.fref, xg, op{5}, op{6});
            sp_sh.(on)(ib, jf)    = wp_s * sqrt(mean(double(vs).^2));
            sp_st_cl.(on)(ib, jf) = wp_t * sqrt(mean(double(vt).^2));
        end
        for io = ops_gated_idx
            op = ops_ungated{io}; on = op{1};
            if has_v1
                vv1 = core.eval_3moment_rel(j0, j1, j2, mub, ivt, f, fd.Q_use_v1 / ls.q0, op{3}, op{4}, ls.fref, xg, op{5}, op{6});
                sp_st_v1.(on)(ib, jf) = wp_t * sqrt(mean(double(vv1).^2));
            else
                sp_st_v1.(on)(ib, jf) = sp_st_eq(ib, jf);
            end
            if has_v1b
                vv1b = core.eval_3moment_rel(j0, j1, j2, mub, ivt, f, fd.Q_use_v1b / ls.q0, op{3}, op{4}, ls.fref, xg, op{5}, op{6});
                sp_st_v1b.(on)(ib, jf) = wp_t * sqrt(mean(double(vv1b).^2));
            else
                sp_st_v1b.(on)(ib, jf) = sp_st_eq(ib, jf);
            end
            if has_eb
                veb = core.eval_3moment_rel(j0, j1, j2, mub, ivt, f, fd.Q_eb_shrink / ls.q0, op{3}, op{4}, ls.fref, xg, op{5}, op{6});
                sp_st_eb.(on)(ib, jf) = wp_t * sqrt(mean(double(veb).^2));
            else
                sp_st_eb.(on)(ib, jf) = sp_st_eq(ib, jf);
            end
        end
    end
end
clear iv_full iv_te_strict

% Summarize all modes with BOTH mean-signed & per-block abs slope flattening
sum_sh    = summarize_cv_struct(sp_sh_eq, sp_sh,    f_run, fm, f_hf, U);
sum_st_cl = summarize_cv_struct(sp_st_eq, sp_st_cl, f_run, fm, f_hf, U);
sum_st_v1 = summarize_cv_struct(sp_st_eq, sp_st_v1, f_run, fm, f_hf, U);
sum_st_v1b= summarize_cv_struct(sp_st_eq, sp_st_v1b,f_run, fm, f_hf, U);
sum_st_eb = summarize_cv_struct(sp_st_eq, sp_st_eb, f_run, fm, f_hf, U);

folds_compact = struct('blk_idx', 1:B, ...
    'train_invq1000_ols_strict', cellfun(@(s) s.invq1000_ols, fold_est_tr), ...
    'train_Q_clamped_strict',    cellfun(@(s) s.Q_clamped,    fold_est_tr), ...
    'train_jk_invq1000_mean',    cellfun(@(s) s.jk_invq1000_mean, fold_dec_tr), ...
    'train_jk_invq1000_se',      cellfun(@(s) s.jk_invq1000_se,   fold_dec_tr), ...
    'train_id_v1',               cellfun(@(s) s.identifiable_v1,  fold_dec_tr), ...
    'train_id_v1b_nw4',          cellfun(@(s) s.identifiable_v1b_nw4, fold_dec_tr), ...
    'train_invq1000_use_v1',     cellfun(@(s) s.invq1000_use_v1,  fold_dec_tr), ...
    'train_invq1000_eb_shrink',  cellfun(@(s) s.invq1000_eb_shrink, fold_dec_tr), ...
    'train_sig_hat_se',          cellfun(@(s) s.sig_hat_se,       fold_dec_tr), ...
    'train_sig_hat_pred',        cellfun(@(s) s.sig_hat_pred,     fold_dec_tr), ...
    'train_beta_anc_psae',       fold_beta_anc_tr, ...
    'train_w_eb_med',            median(w_eb_tr_mat, 2).', ...
    'train_invq1000_shared_p3',  fold_invq_shared, ...
    'train_Q_clamped_shared_p3', fold_q_clamped_shared);

R = struct( ...
    'line_tag', ls.tag, 'q0', ls.q0, 'dt_res_new_ms', dt_sb2 * 1e3, 'n_eff', neff, ...
    'x_edges_m', x_edges, 'q_fit_hz', ls.q_fit, 'psae_fit_hz', ls.psae_fit, 'band_hf_hz', ls.band_hf, ...
    'full_window_unclamped', full_est_strict, ...
    'full_window_id_rule_strict_jk_psae', full_dec_strict, ...
    'full_window_id_rule_fixed_jk_psae',  full_dec_fixpsae, ...
    'per_block_indiv_unclamped', struct( ...
        'invq1000_shared_psae', blk_invq_shared, 'beta_shared_psae', blk_beta_shared, ...
        'r2_shared_psae', blk_r2_shared, 'hit_bound_shared_psae', blk_hit_shared, ...
        'invq1000_own_psae', blk_invq_own, 'beta_own_psae', blk_beta_own, 'r2_own_psae', blk_r2_own), ...
    'prior_leakage_diagnostic', struct( ...
        'full_psae_beta_anc_p3', U.polyval_slope(f_run(fm_p), log(max(s_anc_raw_all(fm_p), 1e-30))), ...
        'full_psae_max_rel_diff_pooled_vs_p3', max(abs(we_full_chk ./ we_p3 - 1.0)), ...
        'fold_psae_max_rel_diff_vs_full', psae_rel_diff_max, ...
        'fold_web_max_abs_diff_vs_full',  web_abs_diff_max, ...
        'full_web_med', median(w_eb_full), ...
        'fold_iv_eb_med_abs_log_diff_by_blk', iv_log_diff_med, ...
        'fold_iv_eb_med_abs_log_diff_mean', mean(iv_log_diff_med)), ...
    'folds', folds_compact, ...
    'cv_shared_priors_clamped_p3match', sum_sh, ...
    'cv_strict_fold_clamped_ungated',   sum_st_cl, ...
    'cv_strict_fold_id_rule_v1',        sum_st_v1, ...
    'cv_strict_fold_id_rule_v1b_nw4',   sum_st_v1b, ...
    'cv_strict_fold_eb_shrink',         sum_st_eb, ...
    'elapsed_s', toc(t0));

fprintf('  [%s] 1000/Q=%+.3f (JK %+.3f+/-%.3f, CI=[%+.3f,%+.3f], NW4 CI=[%+.3f,%+.3f]) -> v1=%s | v1b=%s\n', ...
    ls.tag, full_est_strict.invq1000_ols, full_dec_strict.jk_invq1000_mean, full_dec_strict.jk_invq1000_se, ...
    full_dec_strict.jk_invq1000_ci95(1), full_dec_strict.jk_invq1000_ci95(2), ...
    full_est_strict.invq1000_ci95_nw4(1), full_est_strict.invq1000_ci95_nw4(2), ...
    full_dec_strict.status, string(full_dec_strict.identifiable_v1b_nw4));
fprintf('  [%s] Per-blk abs flat: P3-shared Sym20=%.2f%% (W1b20=%.2f%%) | Strict-clamped Sym20=%.2f%% (W1b20=%.2f%%, UQW1b20=%.2f%%) | Strict-IDv1 Sym20=%.2f%%\n', ...
    ls.tag, sum_sh.methods.UQWSym20.flatten_per_block_abs_pct, sum_sh.methods.W1b20.flatten_per_block_abs_pct, ...
    sum_st_cl.methods.UQWSym20.flatten_per_block_abs_pct, sum_st_cl.methods.W1b20.flatten_per_block_abs_pct, ...
    sum_st_cl.methods.UQW1b20.flatten_per_block_abs_pct, sum_st_v1.methods.UQWSym20.flatten_per_block_abs_pct);
drawnow;
end

function S = summarize_cv_struct(sp_eq, sp_map, f_run, fm, f_hf, U)
B = size(sp_eq, 1);
sl_eq = zeros(1, B);
for ib = 1:B
    sl_eq(ib) = U.polyval_slope(f_run(fm), log(max(sp_eq(ib, fm), 1e-30)));
end
S = struct('R0_Eq', struct('slopes', sl_eq, 'mean_signed', mean(sl_eq), 'mean_abs', mean(abs(sl_eq)), 'median_abs', median(abs(sl_eq))), ...
           'methods', struct());
fns = fieldnames(sp_map);
for i = 1:numel(fns)
    fn = fns{i};
    sp = sp_map.(fn);
    sl = zeros(1, B); ghf = zeros(1, B);
    for ib = 1:B
        sl(ib) = U.polyval_slope(f_run(fm), log(max(sp(ib, fm), 1e-30)));
        ghf(ib) = median(sp(ib, f_hf) ./ max(sp_eq(ib, f_hf), 1e-30));
    end
    sm = U.slope_metrics_blocks(sl_eq, sl);
    sm.G_HF_by_blk = ghf;
    sm.G_HF_mean   = mean(ghf);
    S.methods.(fn) = sm;
end
end

function R = analyze_volve5081_25_id(cfg, core, U)
p1_sc = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';
P = fld_setup();
f_run = double(P.f(:)'); nf = numel(f_run);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
nin = P.nzi * P.nxi;
G = load(fullfile(p1_sc, 'volve25_p1_geom.mat'), 'w_sb2', 'TS_sb2', 'tanc_new');
anc_m = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
res_m = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
tanc = double(G.tanc_new.sb2);
tres = core.weighted_median(G.TS_sb2(res_m(:), :), G.w_sb2(res_m(:), :), cfg.w_floor);
j25 = jsondecode(fileread('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results\volve25_p2_fulldepth.json'));
dt_p2 = double(j25.blind_q_eff_zero_well_leak.dt_res_q0_ms) * 1e-3;
clear G

I81 = zeros(nin, nf, 'single');
for w = 1:3
    S = load(fullfile(p1_sc, sprintf('ac_worker_%dof3.mat', w)), 'jf_list', 'I_sb2');
    I81(:, S.jf_list) = S.I_sb2; clear S
end
B = 8; x_edges = linspace(cfg.res_x_m(1), cfg.res_x_m(2), B + 1);
sa = zeros(B, nf); sr = zeros(B, nf);
for ib = 1:B
    if ib < B, bx = (Xin >= x_edges(ib) & Xin < x_edges(ib+1));
    else, bx = (Xin >= x_edges(ib) & Xin <= x_edges(ib+1)); end
    al = find((Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & bx);
    rl = find((Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & bx);
    sa(ib, :) = sqrt(mean(double(I81(al, :)).^2, 1));
    sr(ib, :) = sqrt(mean(double(I81(rl, :)).^2, 1));
end
clear I81
[est, dec] = U.eval_id_rule_from_blocks(f_run, sa, sr, dt_p2, 120.0, [6.0, 22.0], 14.5, [6.0, 23.0], [30.0, 600.0], true);
R = struct('dataset','volve5081_4_25hz', 'dt_res_q0_ms', dt_p2*1e3, 'dt_chk_ms', (tres-tanc)*1e3, ...
    'q0', 120.0, 'q_fit_hz', [6.0, 23.0], 'psae_fit_hz', [6.0, 22.0], ...
    'p2_reported_Q_ols', double(j25.blind_q_eff_zero_well_leak.Q_eff_ols), ...
    'full_window_unclamped', est, 'full_window_id_rule_strict_jk_psae', dec);
fprintf('  [volve5081_4_25hz] 1000/Q=%+.3f (JK %+.3f+/-%.3f, CI=[%+.3f,%+.3f], NW4 CI=[%+.3f,%+.3f]) -> v1=%s | v1b=%s\n', ...
    est.invq1000_ols, dec.jk_invq1000_mean, dec.jk_invq1000_se, dec.jk_invq1000_ci95(1), dec.jk_invq1000_ci95(2), ...
    est.invq1000_ci95_nw4(1), est.invq1000_ci95_nw4(2), dec.status, string(dec.identifiable_v1b_nw4));
end

function R = analyze_volve5081_45_id(cfg, U)
j45 = jsondecode(fileread('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results\volve45_248_p2_fulldepth.json'));
dt_p2 = double(j45.blind_q_eff_full.dt_res_q0_ms) * 1e-3;
qf = double(j45.blind_q_eff_full.f_fit_range(:)');
M45 = jsondecode(fileread('D:\tmp_uqrtm_geophys_20261126\fld45_248\meta.json'));
dx = double(M45.dx); np = double(M45.npml); nzi = double(M45.nzi); nxi = double(M45.nxi);
z_in = (((1:double(M45.nz)) - np - 1) * dx); z_in = z_in(np + (1:nzi));
x_in = double(M45.xmin) + (((1:double(M45.nx)) - np - 1) * dx); x_in = x_in(np + (1:nxi));
[Zin, Xin] = ndgrid(z_in, x_in);
f_run = double(M45.f(:)'); nf = numel(f_run);
p1_dir = 'D:\tmp_uqrtm_p2_geophysics_20261207\volve45_248\p1_165';
B = 8; x_edges = linspace(cfg.res_x_m(1), cfg.res_x_m(2), B + 1);
al_c = cell(1, B); rl_c = cell(1, B);
for ib = 1:B
    if ib < B, bx = (Xin >= x_edges(ib) & Xin < x_edges(ib+1));
    else, bx = (Xin >= x_edges(ib) & Xin <= x_edges(ib+1)); end
    al_c{ib} = find((Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & bx);
    rl_c{ib} = find((Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & bx);
end
sa = zeros(B, nf); sr = zeros(B, nf);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2');
    Ir = double(real(D.J0_sb2));
    for ib = 1:B
        sa(ib, jf) = sqrt(mean(Ir(al_c{ib}).^2));
        sr(ib, jf) = sqrt(mean(Ir(rl_c{ib}).^2));
    end
end
[est, dec] = U.eval_id_rule_from_blocks(f_run, sa, sr, dt_p2, 120.0, [6.0, 38.0], 25.0, qf, [30.0, 600.0], true);
R = struct('dataset','volve5081_4_45hz', 'dt_res_q0_ms', dt_p2*1e3, ...
    'q0', 120.0, 'q_fit_hz', qf, 'psae_fit_hz', [6.0, 38.0], ...
    'p2_reported_Q_ols', double(j45.blind_q_eff_full.Q_eff_ols), ...
    'full_window_unclamped', est, 'full_window_id_rule_strict_jk_psae', dec);
fprintf('  [volve5081_4_45hz] 1000/Q=%+.3f (JK %+.3f+/-%.3f, CI=[%+.3f,%+.3f], NW4 CI=[%+.3f,%+.3f]) -> v1=%s | v1b=%s\n', ...
    est.invq1000_ols, dec.jk_invq1000_mean, dec.jk_invq1000_se, dec.jk_invq1000_ci95(1), dec.jk_invq1000_ci95(2), ...
    est.invq1000_ci95_nw4(1), est.invq1000_ci95_nw4(2), dec.status, string(dec.identifiable_v1b_nw4));
end
