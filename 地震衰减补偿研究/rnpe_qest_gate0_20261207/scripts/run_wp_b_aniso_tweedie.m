function run_wp_b_aniso_tweedie()
% Work Package B: Lightweight 1D Theoretical Verification of Anisotropic Tweedie
% Covariance (r_t^2 * W * W^T vs r_t^2 * I) in Rao-Blackwellized Feynman-Kac Diffusion.
%
% Strictly READ-ONLY reuse of:
%   - fk_diff_qcomp_gate0_20261202/scripts/fk_diff_core.m
%   - fk_diff_qcomp_gate0_20261202/checkpoints/prior_sparse.mat
%   - fk_diff_qcomp_gate0_20261202/checkpoints/prior_dense_col.mat
%   - fk_diff_qcomp_gate0_20261202/data/volve_blind_well_reflectivity.mat
%
% Exact math for B_l = A_l * W_tilde = U_l * diag(s_l) * V_l^T where (1/N)||W_tilde||_F^2 = 1:
%   Sigma_{l,t} = r_t^2 * B_l * B_l^T + sig_n^2 * I = U_l * diag(r_t^2 * s_l^2 + sig_n^2) * U_l^T
%   log p_t(y | x0, q_l) = -0.5 * sum(z_l.^2 ./ D_l) - 0.5 * sum(log(D_l)), z_l = U_l^T (y - A_l x0)
%   dx_l = (W_tilde * V_l) * ((r_t^2 * s_l ./ D_l) .* z_l)

t_global = tic;
wp_root = fileparts(fileparts(mfilename('fullpath')));
fk_root = 'c:\Users\qq175\Downloads\研究\fk_diff_qcomp_gate0_20261202';
addpath(fullfile(fk_root, 'scripts'));
F = fk_diff_core();

res_dir = fullfile(wp_root, 'results');
arc_dir = fullfile(res_dir, 'v1_prereg_archive');
if ~exist(res_dir, 'dir'), mkdir(res_dir); end
if ~exist(arc_dir, 'dir'), mkdir(arc_dir); end

v1 = jsondecode(fileread(fullfile(fk_root, 'results', 'gate0_all_results.json')));
P = v1.meta.params;

sp_chk = load(fullfile(fk_root, 'checkpoints', 'prior_sparse.mat'));
dn_chk = load(fullfile(fk_root, 'checkpoints', 'prior_dense_col.mat'));
ema_sp = sp_chk.ema_sp; info_sp = sp_chk.info_sp;
ema_dn = dn_chk.ema_dn; info_dn = dn_chk.info_dn;
useGPU = canUseGPU;
if useGPU
    ema_sp = dlupdate(@gpuArray, ema_sp);
    ema_dn = dlupdate(@gpuArray, ema_dn);
end

w_rick = F.ricker_wavelet(P.fp, P.dt);
W_raw  = F.wavelet_matrix(w_rick, P.N);
W_oracle = normalize_wavelet_mat(W_raw);

opt.K        = 16;
opt.M_steps  = 60;
opt.L_quad   = 21;
opt.eta_ddim = 0.5;
opt.beta_fk  = 0.15;
opt.r_scale  = 1.0;
opt.seed     = 20261202;

OUT = struct();
OUT.meta = struct( ...
    'project', 'rnpe_qest_gate0_20261207_WP_B', ...
    'date', '2026-12-07', ...
    'status', 'V1_PREREGISTERED_THEORY_CHECK', ...
    'use_gpu', useGPU, ...
    'params', P, ...
    'opt', opt, ...
    'trace_counts', struct('S1_fref25', 32, 'S2b_Volve_DenseCol', 24, 'S4a_NullQinf', 24), ...
    'methods', {{'Uncomp','UQW_Calib','SC_a_Dense','Iso_I','Aniso_OracleW_EvOnly','Aniso_OracleW','Aniso_EstW'}} ...
);
OUT.suites = struct();

%% 1) S1_fref25 (full 32 traces, all 5 Qerr tiers, exact seeds matching fk_diff_qcomp)
r_te_s1 = F.make_reflectivity(32, P.N, 'stationary', 5001);
X_s1 = W_raw * r_te_s1;
A_true_25 = F.atten_matrix(P.Q_true, P.N, P.dt, 25.0);
[Y_s1, sig_n_s1] = add_noise_snr(A_true_25 * X_s1, P.snr_db, 5125);
[W_est_s1, w_est_corr_s1] = estimate_blind_wavelet_mat(F, Y_s1, P.N, P.dt, w_rick);
OUT.meta.w_est_corr_s1 = w_est_corr_s1;

qerrs_5 = [0.0, +0.10, -0.10, +0.20, -0.20];
OUT.suites.S1_fref25 = struct();
for qi = 1:numel(qerrs_5)
    qe = qerrs_5(qi); Qm = P.Q_true * (1.0 + qe); qtag = qerr_tag(qe);
    fprintf('[WP-B S1_fref25 | %s | Qm=%.1f]\n', qtag, Qm);
    OUT.suites.S1_fref25.(qtag) = eval_tier_wpb( ...
        F, ema_sp, info_sp, X_s1, Y_s1, Qm, P, 25.0, sig_n_s1, W_raw, W_oracle, W_est_s1, opt, qi);
end

%% 2) S2b_Volve_DenseCol (full 24 unmirrored blind Volve traces, Qerr in {0, +-10%})
vdata = load(fullfile(fk_root, 'data', 'volve_blind_well_reflectivity.mat'));
X_volve = W_raw * double(vdata.R_volve);
[Y_volve, sig_n_v] = add_noise_snr(A_true_25 * X_volve, P.snr_db, 6100);
[W_est_v, w_est_corr_v] = estimate_blind_wavelet_mat(F, Y_volve, P.N, P.dt, w_rick);
OUT.meta.w_est_corr_s2b = w_est_corr_v;

qerrs_3 = [0.0, +0.10, -0.10];
OUT.suites.S2b_Volve_DenseCol = struct();
for qi = 1:numel(qerrs_3)
    qe = qerrs_3(qi); Qm = P.Q_true * (1.0 + qe); qtag = qerr_tag(qe);
    fprintf('[WP-B S2b_Volve_DenseCol | %s | Qm=%.1f]\n', qtag, Qm);
    OUT.suites.S2b_Volve_DenseCol.(qtag) = eval_tier_wpb( ...
        F, ema_dn, info_dn, X_volve, Y_volve, Qm, P, 25.0, sig_n_v, W_raw, W_oracle, W_est_v, opt, 30 + qi);
end

%% 3) S4a_NullQinf (full 24 blind Volve traces, true Q=inf, assumed Qm=50)
[Y_null, sig_n_null] = add_noise_snr(X_volve, P.snr_db, 8100);
[W_est_n, w_est_corr_n] = estimate_blind_wavelet_mat(F, Y_null, P.N, P.dt, w_rick);
OUT.meta.w_est_corr_s4a = w_est_corr_n;
fprintf('[WP-B S4a_NullQinf | True Q=inf, Assumed Qm=50.0]\n');
OUT.suites.S4a_NullQinf.Qerr_Null_Qm50 = eval_tier_wpb( ...
    F, ema_dn, info_dn, X_volve, Y_null, P.Q_true, P, 25.0, sig_n_null, W_raw, W_oracle, W_est_n, opt, 60);

%% Theoretical verification checks B1, B2, B3 (pre-registered in PLAN_ZH.md Sec 6)
q_s1_iso = OUT.suites.S1_fref25.Qerr_p00.Iso_I.q_post_mean;
q_s1_ao  = OUT.suites.S1_fref25.Qerr_p00.Aniso_OracleW.q_post_mean;
q_s1_ae  = OUT.suites.S1_fref25.Qerr_p00.Aniso_EstW.q_post_mean;
q_s2_iso = OUT.suites.S2b_Volve_DenseCol.Qerr_p00.Iso_I.q_post_mean;
q_s2_ao  = OUT.suites.S2b_Volve_DenseCol.Qerr_p00.Aniso_OracleW.q_post_mean;
q_s2_ae  = OUT.suites.S2b_Volve_DenseCol.Qerr_p00.Aniso_EstW.q_post_mean;

b1_oracle = (q_s1_ao >= 44 && q_s1_ao <= 58) && (q_s2_ao >= 44 && q_s2_ao <= 58);
b1_est    = (q_s1_ae >= 44 && q_s1_ae <= 58) && (q_s2_ae >= 44 && q_s2_ae <= 58);

hf_ao = []; hf_ae = []; hf_iso = [];
snr_uqw = []; snr_ao = []; snr_ae = []; snr_iso = [];
t_uqw = []; t_ao = [];
for qt = {'Qerr_p00','Qerr_p10','Qerr_m10'}
    qname = qt{1};
    for sk = {'S1_fref25','S2b_Volve_DenseCol'}
        sname = sk{1};
        d = OUT.suites.(sname).(qname);
        hf_iso(end+1) = d.Iso_I.hf_ratio_45_75; %#ok<AGROW>
        hf_ao(end+1)  = d.Aniso_OracleW.hf_ratio_45_75; %#ok<AGROW>
        hf_ae(end+1)  = d.Aniso_EstW.hf_ratio_45_75; %#ok<AGROW>
        snr_uqw(end+1) = d.UQW_Calib.snr_all; %#ok<AGROW>
        snr_iso(end+1) = d.Iso_I.snr_all; %#ok<AGROW>
        snr_ao(end+1)  = d.Aniso_OracleW.snr_all; %#ok<AGROW>
        snr_ae(end+1)  = d.Aniso_EstW.snr_all; %#ok<AGROW>
        t_uqw(end+1)   = d.UQW_Calib.runtime_s; %#ok<AGROW>
        t_ao(end+1)    = d.Aniso_OracleW.runtime_s; %#ok<AGROW>
    end
end
b2_oracle = all(hf_ao >= 0.45 & hf_ao <= 1.50);
b2_est    = all(hf_ae >= 0.45 & hf_ae <= 1.50);

OUT.checks = struct( ...
    'B1_logdet_hijack_resolved_oracle', b1_oracle, ...
    'B1_logdet_hijack_resolved_est', b1_est, ...
    'B1_Qhat_S1_p00', struct('Iso_I', q_s1_iso, 'Aniso_OracleW', q_s1_ao, 'Aniso_EstW', q_s1_ae), ...
    'B1_Qhat_S2b_p00', struct('Iso_I', q_s2_iso, 'Aniso_OracleW', q_s2_ao, 'Aniso_EstW', q_s2_ae), ...
    'B2_hf_explosion_resolved_oracle', b2_oracle, ...
    'B2_hf_explosion_resolved_est', b2_est, ...
    'B2_hf_range_Iso_I', [min(hf_iso), max(hf_iso)], ...
    'B2_hf_range_Aniso_OracleW', [min(hf_ao), max(hf_ao)], ...
    'B2_hf_range_Aniso_EstW', [min(hf_ae), max(hf_ae)], ...
    'B3_mean6_snr_UQW_Calib', mean(snr_uqw), ...
    'B3_mean6_snr_Iso_I', mean(snr_iso), ...
    'B3_mean6_snr_Aniso_OracleW', mean(snr_ao), ...
    'B3_mean6_snr_Aniso_EstW', mean(snr_ae), ...
    'B3_delta_OracleW_vs_UQW_db', mean(snr_ao) - mean(snr_uqw), ...
    'B3_delta_EstW_vs_UQW_db', mean(snr_ae) - mean(snr_uqw), ...
    'B3_runtime_ratio_OracleW_vs_UQW', mean(t_ao) / max(mean(t_uqw), 1e-6) ...
);
OUT.meta.total_runtime_s = toc(t_global);

txt = jsonencode(OUT, 'PrettyPrint', true);
p_main = fullfile(res_dir, 'wp_b_results.json');
p_arc  = fullfile(arc_dir, 'wp_b_results.json');
fid = fopen(p_main, 'w'); fwrite(fid, txt, 'char'); fclose(fid);
fid = fopen(p_arc, 'w');  fwrite(fid, txt, 'char'); fclose(fid);

fprintf('\n=== WP-B DONE in %.1f s ===\n', OUT.meta.total_runtime_s);
disp(jsonencode(OUT.checks, 'PrettyPrint', true));
end

function Wt = normalize_wavelet_mat(W)
% Normalize so (1/N) * trace(Wt * Wt') = (1/N) * ||Wt||_F^2 = 1.0
N = size(W, 1);
frob_rms = sqrt(sum(W(:).^2) / N);
Wt = W / max(frob_rms, 1e-12);
end

function [W_est_norm, corr_w] = estimate_blind_wavelet_mat(F, Y, N, dt, w_ref)
% Blind zero-phase wavelet estimated strictly from shallow window t <= 0.35 s
% (out-of-band [95, 120] Hz noise subtraction + 5-pt smoothing, zero ground-truth leakage).
n_sh = min(88, floor(N * 0.35));
seg = Y(1:n_sh, :);
hw = hann(n_sh);
nfft = 256;
Xf = fft(seg .* hw, nfft, 1);
P = mean(abs(Xf(1:nfft/2+1, :)).^2, 2) / sum(hw.^2);
f = (0:nfft/2)' / (nfft * dt);
oob = (f >= 95.0) & (f <= 120.0);
n0 = median(P(oob));
P_sig = max(P - 1.0 * n0, 0.0);
P_sm = conv(P_sig, ones(5, 1) / 5.0, 'same');
% Soft cosine mute where smoothed SNR < 0.25 to avoid fitting residual white noise
snr_f = P_sm / max(n0, 1e-18);
gate = (snr_f ./ (1.0 + snr_f)).^2;
gate(f < 3.0 | f > 90.0) = 0.0;
amp = sqrt(max(P_sm .* gate, 0.0));
amp_full = [amp; conj(amp(end-1:-1:2))];
w_full = ifft(amp_full, 'symmetric');
half = 40;
w_est = [w_full(end-half+1:end); w_full(1:half+1)];
w_est = w_est .* tukeywin(numel(w_est), 0.25);
w_est = w_est / max(max(abs(w_est)), 1e-12);
corr_w = sum(w_est .* w_ref) / max(sqrt(sum(w_est.^2) * sum(w_ref.^2)), 1e-12);
W_est_norm = normalize_wavelet_mat(F.wavelet_matrix(w_est, N));
end

function M = eval_tier_wpb(F, ema_p, info_p, X_true, Y, Qm, P, fref, sig_n, W_raw, W_oracle, W_est, opt, seed_off)
M = struct();
M.Uncomp = F.eval_metrics(X_true, Y, [], P.dt, 0.0, struct('q_post_mean', NaN, 'q_post_std', NaN, 'mean_ess', NaN));

t0 = tic;
X_uqw = F.run_uqw(Y, Qm, P.sig_Q, P.dt, fref, P.fp, sig_n);
M.UQW_Calib = F.eval_metrics(X_true, X_uqw, [], P.dt, toc(t0), struct('q_post_mean', Qm, 'q_post_std', 0.0, 'mean_ess', NaN));

t0 = tic;
A_m = F.atten_matrix(Qm, P.N, P.dt, fref);
X_sc = F.run_sc_a(A_m, W_raw, Y, P.a_dense, 300);
M.SC_a_Dense = F.eval_metrics(X_true, X_sc, [], P.dt, toc(t0), struct('q_post_mean', Qm, 'q_post_std', 0.0, 'mean_ess', NaN));

specs = {
    'Iso_I',                'iso',          [];
    'Aniso_OracleW_EvOnly', 'aniso_evonly', W_oracle;
    'Aniso_OracleW',        'aniso_full',   W_oracle;
    'Aniso_EstW',           'aniso_full',   W_est;
};
for k = 1:size(specs, 1)
    mname = specs{k, 1};
    cov_mode = specs{k, 2};
    Wm = specs{k, 3};
    ok = opt;
    ok.seed = opt.seed + 500 + 100 * seed_off + 3; % paired noise stream across cov variants!
    r = sample_rb_fk_cov(F, ema_p, info_p, Y, Qm, P.sig_Q, P.dt, fref, sig_n, cov_mode, Wm, ok);
    extra = struct('mean_ess', r.mean_ess, 'q_post_mean', mean(r.Q_post), 'q_post_std', std(r.Q_post));
    M.(mname) = F.eval_metrics(X_true, r.X_hat, r.X_std, P.dt, r.runtime_s, extra);
end
fprintf('  UQW=%.2f | SCa=%.2f | Iso=%.2f(Q=%.1f,HF=%.2f) | EvOnly=%.2f(Q=%.1f,HF=%.2f) | OraW=%.2f(Q=%.1f,HF=%.2f) | EstW=%.2f(Q=%.1f,HF=%.2f)\n', ...
    M.UQW_Calib.snr_all, M.SC_a_Dense.snr_all, ...
    M.Iso_I.snr_all, M.Iso_I.q_post_mean, M.Iso_I.hf_ratio_45_75, ...
    M.Aniso_OracleW_EvOnly.snr_all, M.Aniso_OracleW_EvOnly.q_post_mean, M.Aniso_OracleW_EvOnly.hf_ratio_45_75, ...
    M.Aniso_OracleW.snr_all, M.Aniso_OracleW.q_post_mean, M.Aniso_OracleW.hf_ratio_45_75, ...
    M.Aniso_EstW.snr_all, M.Aniso_EstW.q_post_mean, M.Aniso_EstW.hf_ratio_45_75);
end

function res = sample_rb_fk_cov(F, ema_net, prior_info, Y, Q_m, sig_Q, dt, fref, sigma_n, cov_mode, W_tilde, opt)
% Exact SVD Rao-Blackwellized Feynman-Kac diffusion with selectable Tweedie covariance:
%   'iso'          : Cov(x0|xt) = r_t^2 * I          (exact run_posthoc_rb_fk_uq RB_FK_UQ_Diff)
%   'aniso_evonly' : evidence uses r_t^2 * W W^T, proximal update uses r_t^2 * I
%   'aniso_full'   : both evidence and proximal update use r_t^2 * W W^T
t0 = tic;
useGPU = canUseGPU;
[N, B] = size(Y);
x_scale = prior_info.x_scale;
Yn = single(Y / x_scale);
sig_n2 = single((sigma_n / x_scale)^2);
sched = prior_info.sched;
dilations = prior_info.dilations;

K = opt.K;
step_grid = unique(round(linspace(1, sched.T, opt.M_steps)), 'sorted');
M_steps = numel(step_grid);

L = opt.L_quad;
z_grid = linspace(-3.0, 3.0, L);
q_grid = Q_m ./ exp(sig_Q * z_grid);
prior_p = exp(-0.5 * z_grid.^2);
prior_p = prior_p / sum(prior_p);
log_w_q = log(prior_p(:));

% Precompute SVD banks once per tier
A_bank  = zeros(N, N, L, 'single');
Ue_bank = zeros(N, N, L, 'single');
Se_bank = zeros(N, L, 'single');
Pu_bank = zeros(N, N, L, 'single'); % left multiplier for dx update
Uu_bank = zeros(N, N, L, 'single');
Su_bank = zeros(N, L, 'single');

for l = 1:L
    Al = F.atten_matrix(q_grid(l), N, dt, fref);
    A_bank(:, :, l) = single(Al);
    if strcmp(cov_mode, 'iso')
        [Ul, Sl, Vl] = svd(Al, 'econ');
        Ue_bank(:, :, l) = single(Ul);
        Se_bank(:, l)    = single(diag(Sl));
        Uu_bank(:, :, l) = single(Ul);
        Su_bank(:, l)    = single(diag(Sl));
        Pu_bank(:, :, l) = single(Vl);
    elseif strcmp(cov_mode, 'aniso_full')
        Bl = Al * W_tilde;
        [Ub, Sb, Vb] = svd(Bl, 'econ');
        Ue_bank(:, :, l) = single(Ub);
        Se_bank(:, l)    = single(diag(Sb));
        Uu_bank(:, :, l) = single(Ub);
        Su_bank(:, l)    = single(diag(Sb));
        Pu_bank(:, :, l) = single(W_tilde * Vb);
    elseif strcmp(cov_mode, 'aniso_evonly')
        Bl = Al * W_tilde;
        [Ub, Sb, ~] = svd(Bl, 'econ');
        [Ul, Sl, Vl] = svd(Al, 'econ');
        Ue_bank(:, :, l) = single(Ub);
        Se_bank(:, l)    = single(diag(Sb));
        Uu_bank(:, :, l) = single(Ul);
        Su_bank(:, l)    = single(diag(Sl));
        Pu_bank(:, :, l) = single(Vl);
    else
        error('Unknown cov_mode: %s', cov_mode);
    end
end

if useGPU
    A_g  = gpuArray(A_bank);
    Ue_g = gpuArray(Ue_bank); Se_g = gpuArray(Se_bank);
    Uu_g = gpuArray(Uu_bank); Su_g = gpuArray(Su_bank); Pu_g = gpuArray(Pu_bank);
    lw_g = gpuArray(single(log_w_q(:)));
else
    A_g  = A_bank;
    Ue_g = Ue_bank; Se_g = Se_bank;
    Uu_g = Uu_bank; Su_g = Su_bank; Pu_g = Pu_bank;
    lw_g = single(log_w_q(:));
end

rng(opt.seed, 'twister');
bs_tr = max(1, min(B, floor(512 / K)));
X_hat = zeros(N, B);
X_std = zeros(N, B);
Q_post = nan(1, B);
ess_acc = [];

for b0 = 1:bs_tr:B
    b1 = min(B, b0 + bs_tr - 1);
    nb = b1 - b0 + 1;
    Yb_rep = repelem(Yn(:, b0:b1), 1, K);
    if useGPU, Yb_g = gpuArray(Yb_rep); else, Yb_g = Yb_rep; end

    x_cur = randn(N, K * nb, 'single');
    if useGPU, x_cur = gpuArray(x_cur); end

    logW = zeros(K, nb, 'double');
    log_ev_prev = zeros(1, K * nb, 'double');
    q_weights_last = [];

    for m = M_steps:-1:1
        t_cur = step_grid(m);
        abar_cur = sched.abar(t_cur);
        sa = single(sqrt(abar_cur));
        s1 = single(sqrt(1 - abar_cur));
        r_t2 = single(opt.r_scale * (1 - abar_cur) / max(abar_cur, 1e-4));

        t_norm = repmat(single((t_cur - 1) / max(sched.T - 1, 1)), 1, K * nb);
        if useGPU, t_norm = gpuArray(t_norm); end
        eps_hat = extractdata(F.diff_eps(ema_net, dlarray(x_cur), t_norm, dilations, useGPU));
        x0_tw = 8.0 * tanh(((x_cur - s1 * eps_hat) / max(sa, single(1e-4))) / 8.0);

        % Residual R_all = y - A_l * x0_tw  (N x B_tot x L)
        Ax0 = pagemtimes(A_g, x0_tw);
        R_all = Yb_g - Ax0;

        % Evidence in Ue_l basis
        Ze = pagemtimes(Ue_g, 'transpose', R_all, 'none');
        Se3 = reshape(Se_g, N, 1, L);
        De = r_t2 * (Se3.^2) + sig_n2;
        log_ev_l = -0.5 * sum((Ze.^2) ./ De, 1) - 0.5 * sum(log(De), 1);

        % Proximal posterior mean update dx_l
        if strcmp(cov_mode, 'aniso_evonly')
            Zu = pagemtimes(Uu_g, 'transpose', R_all, 'none');
            Su3 = reshape(Su_g, N, 1, L);
            Du = r_t2 * (Su3.^2) + sig_n2;
            gain_u = (r_t2 * Su3) ./ Du;
            dx_all = pagemtimes(Pu_g, gain_u .* Zu);
        else
            gain_e = (r_t2 * Se3) ./ De;
            dx_all = pagemtimes(Pu_g, gain_e .* Ze);
        end

        lw3 = reshape(lw_g, 1, 1, L);
        log_post_l = lw3 + log_ev_l;
        mx = max(log_post_l, [], 3);
        log_marg = mx + log(sum(exp(log_post_l - mx), 3));
        w_post_l = exp(log_post_l - log_marg);
        x0_post = x0_tw + sum(w_post_l .* dx_all, 3);
        log_ev_cur = double(gather(reshape(log_marg, 1, [])));
        q_weights_last = double(gather(reshape(w_post_l, K * nb, L)))';

        if K > 1 && m < M_steps
            inc = opt.beta_fk * (log_ev_cur - log_ev_prev);
            inc = reshape(max(min(inc, 50.0), -50.0), K, nb);
            logW = logW + inc;
            logW_norm = logW - logsumexp_col(logW);
            W_norm = exp(logW_norm);
            ess = 1.0 ./ sum(W_norm.^2, 1);
            ess_acc = [ess_acc, ess]; %#ok<AGROW>
            for j = 1:nb
                if ess(j) < 0.5 * K
                    anc = systematic_resample(W_norm(:, j));
                    cols_j = (j - 1) * K + (1:K);
                    cols_anc = (j - 1) * K + anc;
                    x_cur(:, cols_j)   = x_cur(:, cols_anc);
                    x0_post(:, cols_j) = x0_post(:, cols_anc);
                    log_ev_cur(cols_j) = log_ev_cur(cols_anc);
                    q_weights_last(:, cols_j) = q_weights_last(:, cols_anc);
                    logW(:, j) = 0.0;
                end
            end
        end
        log_ev_prev = log_ev_cur;

        if m > 1
            t_prev = step_grid(m - 1);
            abar_prev = sched.abar(t_prev);
            eps_eff = (x_cur - sa * x0_post) / max(s1, single(1e-4));
            post_var = ((1 - abar_prev) / max(1 - abar_cur, 1e-6)) * (1 - abar_cur / max(abar_prev, 1e-6));
            sig_step = single(opt.eta_ddim * sqrt(max(post_var, 0.0)));
            c_dir = single(sqrt(max(1 - abar_prev - double(sig_step)^2, 0.0)));
            noise = randn(N, K * nb, 'single');
            if useGPU, noise = gpuArray(noise); end
            x_cur = single(sqrt(abar_prev)) * x0_post + c_dir * eps_eff + sig_step * noise;
        else
            x_cur = x0_post;
        end
    end

    X_part = double(gather(x_cur)) * x_scale;
    logW_norm = logW - logsumexp_col(logW);
    W_norm = exp(logW_norm);
    for j = 1:nb
        cols_j = (j - 1) * K + (1:K);
        Xp = X_part(:, cols_j);
        wj = W_norm(:, j);
        mu_j = Xp * wj;
        var_j = ((Xp - mu_j).^2) * wj;
        X_hat(:, b0 + j - 1) = mu_j;
        X_std(:, b0 + j - 1) = sqrt(max(var_j, 0.0));
        q_per_p = q_grid * q_weights_last(:, cols_j);
        Q_post(b0 + j - 1) = q_per_p * wj;
    end
end

res.X_hat = X_hat;
res.X_std = X_std;
res.Q_post = Q_post;
res.runtime_s = toc(t0);
res.mean_ess = mean(ess_acc);
end

function [Y, sig_n] = add_noise_snr(Y0, snr_db, seed)
rng(seed, 'twister');
sig_n = sqrt(mean(Y0(:).^2)) * 10^(-snr_db / 20.0);
Y = Y0 + sig_n * randn(size(Y0));
end

function tag = qerr_tag(qe)
if qe == 0, tag = 'Qerr_p00';
elseif qe > 0, tag = sprintf('Qerr_p%02d', round(qe * 100));
else, tag = sprintf('Qerr_m%02d', round(abs(qe) * 100)); end
end

function lse = logsumexp_col(M)
mx = max(M, [], 1);
lse = mx + log(sum(exp(M - mx), 1));
end

function anc = systematic_resample(w)
K = numel(w);
cdf = cumsum(w(:)); cdf(end) = 1.0;
u = (rand() + (0:K-1)') / K;
anc = zeros(K, 1); j = 1;
for i = 1:K
    while j < K && u(i) > cdf(j), j = j + 1; end
    anc(i) = j;
end
end
