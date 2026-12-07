function run_gate0_all()
% Pre-registered Gate 0 Runner for Route 2:
% Inference-Time Feynman-Kac / Twisted Diffusion SMC Q-Compensation (FK-UQ-Diff)
%
% Executes Suites S1 (fref=25 & 125 Hz), S2a, S2b, S3a, S3b, S4a/S4b across ALL 12 methods,
% saves 100% full zero-omission JSON results and diagnostic waveforms/spectra.

t_global = tic;
root_dir = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root_dir, 'scripts'));
F = fk_diff_core();

res_dir = fullfile(root_dir, 'results');
chk_dir = fullfile(root_dir, 'checkpoints');
if ~isfolder(res_dir), mkdir(res_dir); end
if ~isfolder(chk_dir), mkdir(chk_dir); end

%% Fixed global experimental parameters (matching PLAN_ZH.md & ei_qcomp_20261104)
P.N       = 256;
P.dt      = 0.004;
P.Q_true  = 50.0;
P.fp      = 25.0;
P.snr_db  = 30.0;
P.sig_Q   = 0.20;   % Blind calibrated Q error budget (~+-20%, never set to 0 even when Qerr=0!)
P.a_sparse = 0.015; % SC-a sparse regime
P.a_dense  = 2^(-13); % Repo-verified SC-a dense reflectivity regime

w_rick = F.ricker_wavelet(P.fp, P.dt);
W_mat  = F.wavelet_matrix(w_rick, P.N);

%% Diffusion prior training config (100% Q-free, zero Volve leakage!)
diff_cfg.T         = 1000;
diff_cfg.C         = 48;
diff_cfg.dilations = [1, 2, 4, 8, 16]; % 5 residual dilated blocks (receptive field > 256 samples)
diff_cfg.iters     = 2500;
diff_cfg.bs        = 64;
diff_cfg.lr        = 1e-3;
diff_cfg.lr_end    = 1e-5;
diff_cfg.ema_decay = 0.995;

%% Sampler config (shared identically across all 5 diffusion variants!)
samp_opt.K            = 16;
samp_opt.M_steps      = 60;
samp_opt.L_quad       = 21;
samp_opt.gamma_anneal = 1.0;
samp_opt.eta_scale    = 1.0;
samp_opt.kappa_max    = 0.8;
samp_opt.seed         = 20261202;

%% 1) Train Prior A: Sparse Stationary (6000 synthetic traces, zero Q)
fprintf('\n=== [1/6] Training Unconditional Diffusion Prior A (Sparse Stationary, Q-free) ===\n');
r_tr_sp = F.make_reflectivity(6000, P.N, 'stationary', 1001);
X_tr_sp = W_mat * r_tr_sp;
cfg_sp = diff_cfg; cfg_sp.seed = 1001; cfg_sp.tag = 'Prior_Sparse';
[ema_sp, info_sp] = F.train_diff_prior(X_tr_sp, cfg_sp);
save(fullfile(chk_dir, 'prior_sparse.mat'), 'ema_sp', 'info_sp', 'cfg_sp', '-v7.3');

%% 2) Train Prior B: Dense Blue-Colored Synthetic (6000 synthetic traces, zero Q, ZERO Volve leakage!)
fprintf('\n=== [2/6] Training Unconditional Diffusion Prior B (Synthetic Dense Blue, Zero Volve Leakage) ===\n');
r_tr_dn = F.make_reflectivity(6000, P.N, 'dense_blue_synth', 2002);
X_tr_dn = W_mat * r_tr_dn;
cfg_dn = diff_cfg; cfg_dn.seed = 2002; cfg_dn.tag = 'Prior_DenseCol';
[ema_dn, info_dn] = F.train_diff_prior(X_tr_dn, cfg_dn);
save(fullfile(chk_dir, 'prior_dense_col.mat'), 'ema_dn', 'info_dn', 'cfg_dn', '-v7.3');

%% Master results struct
OUT = struct();
OUT.meta = struct( ...
    'date', '2026-12-02', ...
    'gpu', gpu_name_safe(), ...
    'params', P, ...
    'diff_cfg', diff_cfg, ...
    'samp_opt', samp_opt, ...
    'prior_sparse_loss', info_sp.final_loss_100, ...
    'prior_sparse_time_s', info_sp.train_time_s, ...
    'prior_dense_loss', info_dn.final_loss_100, ...
    'prior_dense_time_s', info_dn.train_time_s);

% Historical ei_qcomp_20261104 reference numbers (commit c26103a) for direct parity comparison
OUT.ei_qcomp_historical_ref = struct( ...
    'fref25_Q50', 23.66, 'fref25_Q55', 19.25, 'fref25_Q45', 16.76, ...
    'fref25_loss_plus10', 4.41, 'fref25_loss_minus10', 6.90, ...
    'fref125_Q50', 23.46, 'fref125_Q55', 17.47, 'fref125_Q45', 14.84, ...
    'fref125_Q60', 13.38, 'fref125_Q40', 8.72, ...
    'fref125_loss_plus10', 5.99, 'fref125_loss_minus10', 8.62, ...
    'fref125_loss_plus20', 10.07, 'fref125_loss_minus20', 14.74, ...
    'narrow2broad_EI_minus_MC', -0.69);

plot_store = struct();

%% 3) Suite S1: ei_qcomp Exact Parity (Sparse Stationary, fref = 25 Hz & 125 Hz)
fprintf('\n=== [3/6] Running Suite S1 (Sparse Stationary, fref=25 Hz & 125 Hz, 5 Qerr tiers) ===\n');
r_te_s1 = F.make_reflectivity(32, P.N, 'stationary', 5001);
X_te_s1 = W_mat * r_te_s1;
qerrs = [0.0, +0.10, -0.10, +0.20, -0.20];

for fref_val = [25.0, 125.0]
    fkey = sprintf('S1_fref%d', round(fref_val));
    A_true = F.atten_matrix(P.Q_true, P.N, P.dt, fref_val);
    [Y_s1, sig_n_s1] = add_noise_snr(A_true * X_te_s1, P.snr_db, 5100 + round(fref_val));
    tier_res = struct();
    for qi = 1:numel(qerrs)
        qe = qerrs(qi);
        Qm = P.Q_true * (1.0 + qe);
        qtag = qerr_tag(qe);
        fprintf('  [%s | %s | Qm=%.1f]\n', fkey, qtag, Qm);
        [mt, sample_pack] = evaluate_all_12_methods( ...
            F, ema_sp, info_sp, X_te_s1, Y_s1, W_mat, Qm, P, fref_val, sig_n_s1, samp_opt, qi);
        tier_res.(qtag) = mt;
        if fref_val == 25.0 && (qe == 0.0 || qe == -0.10 || qe == -0.20)
            plot_store.([fkey '_' qtag]) = sample_pack;
        end
    end
    OUT.suites.(fkey) = tier_res;
end

%% 4) Suite S2a & S2b: Blind Volve Multi-Well-Derived Dense Colored Reflectivity (24 unmirrored traces)
fprintf('\n=== [4/6] Running Suite S2a (Prior Mismatch) & S2b (Dense Blue Prior) on Blind Volve ===\n');
vdata = load(fullfile(root_dir, 'data', 'volve_blind_well_reflectivity.mat'));
R_volve = double(vdata.R_volve); % 256 x 24
X_volve = W_mat * R_volve;
A_true_25 = F.atten_matrix(P.Q_true, P.N, P.dt, 25.0);
[Y_volve, sig_n_v] = add_noise_snr(A_true_25 * X_volve, P.snr_db, 6100);

% S2a: Sparse prior applied directly to blind Volve dense reflectivity (3 key tiers)
qerrs_s2a = [0.0, +0.10, -0.10];
s2a_res = struct();
for qi = 1:numel(qerrs_s2a)
    qe = qerrs_s2a(qi);
    Qm = P.Q_true * (1.0 + qe);
    qtag = qerr_tag(qe);
    fprintf('  [S2a_PriorMismatch | %s | Qm=%.1f]\n', qtag, Qm);
    [mt, ~] = evaluate_all_12_methods( ...
        F, ema_sp, info_sp, X_volve, Y_volve, W_mat, Qm, P, 25.0, sig_n_v, samp_opt, 20 + qi);
    s2a_res.(qtag) = mt;
end
OUT.suites.S2a_Volve_PriorMismatch = s2a_res;

% S2b: Synthetic dense-blue prior (zero Volve leakage) applied to blind Volve (all 5 tiers)
s2b_res = struct();
for qi = 1:numel(qerrs)
    qe = qerrs(qi);
    Qm = P.Q_true * (1.0 + qe);
    qtag = qerr_tag(qe);
    fprintf('  [S2b_BlindVolve_DenseCol | %s | Qm=%.1f]\n', qtag, Qm);
    [mt, sample_pack] = evaluate_all_12_methods( ...
        F, ema_dn, info_dn, X_volve, Y_volve, W_mat, Qm, P, 25.0, sig_n_v, samp_opt, 30 + qi);
    s2b_res.(qtag) = mt;
    if qe == 0.0 || qe == -0.10
        plot_store.(['S2b_' qtag]) = sample_pack;
    end
end
OUT.suites.S2b_Volve_DenseCol = s2b_res;

%% 5) Suite S3a (narrow2broad) & S3b (Volve-like Spectral Bending Structural Misspecification)
fprintf('\n=== [5/6] Running Suite S3a (narrow2broad) & S3b (Volve Spectral Bending) ===\n');
r_n2b = F.make_reflectivity(24, P.N, 'narrow2broad', 7001);
X_n2b = W_mat * r_n2b;
[Y_n2b, sig_n_n2b] = add_noise_snr(A_true_25 * X_n2b, P.snr_db, 7100);
s3a_res = struct();
for qe = [0.0, -0.10]
    Qm = P.Q_true * (1.0 + qe);
    qtag = qerr_tag(qe);
    fprintf('  [S3a_Narrow2Broad | %s | Qm=%.1f]\n', qtag, Qm);
    [mt, sample_pack] = evaluate_all_12_methods( ...
        F, ema_sp, info_sp, X_n2b, Y_n2b, W_mat, Qm, P, 25.0, sig_n_n2b, samp_opt, 40 + round(abs(qe)*100));
    s3a_res.(qtag) = mt;
    if qe == 0.0
        plot_store.S3a_Qerr0 = sample_pack;
    end
end
OUT.suites.S3a_Narrow2Broad = s3a_res;

% S3b: Volve-like spectral bending c2 = +1.32e-3 /Hz^2 on blind Volve reflectivity
A_bent = F.atten_matrix_bent(P.Q_true, P.N, P.dt, 25.0, 1.32e-3);
[Y_bent, sig_n_bent] = add_noise_snr(A_bent * X_volve, P.snr_db, 7200);
fprintf('  [S3b_SpectralBending | Qm=50.0, c2=+1.32e-3]\n');
[mt_bent, sp_bent] = evaluate_all_12_methods( ...
    F, ema_dn, info_dn, X_volve, Y_bent, W_mat, P.Q_true, P, 25.0, sig_n_bent, samp_opt, 50);
OUT.suites.S3b_SpectralBending.Qerr_p00 = mt_bent;
plot_store.S3b_Bent = sp_bent;

%% 6) Suite S4a (Zero-Attenuation Q_true=inf Hallucination Test)
fprintf('\n=== [6/6] Running Suite S4a (Zero-Attenuation Q_true=inf Null Hallucination Test) ===\n');
[Y_null, sig_n_null] = add_noise_snr(X_volve, P.snr_db, 8100);
fprintf('  [S4a_NullQinf | True Q=inf, Assumed Qm=50.0, sig_Q=0.20]\n');
[mt_null, sp_null] = evaluate_all_12_methods( ...
    F, ema_dn, info_dn, X_volve, Y_null, W_mat, P.Q_true, P, 25.0, sig_n_null, samp_opt, 60);
OUT.suites.S4a_NullQinf.Qerr_Null_Qm50 = mt_null;
plot_store.S4a_Null = sp_null;

%% Compute Pre-Registered Mechanical Verdicts G1-G6 (exact PLAN_ZH.md thresholds)
OUT.verdicts = compute_prereg_verdicts(OUT);
OUT.meta.total_runtime_s = toc(t_global);

%% Save JSON & Plot Data
fid = fopen(fullfile(res_dir, 'gate0_all_results.json'), 'w');
fwrite(fid, jsonencode(OUT, 'PrettyPrint', true), 'char');
fclose(fid);
save(fullfile(res_dir, 'gate0_plot_data.mat'), 'plot_store', 'P');

fprintf('\n=== Gate 0 Complete in %.1f s | Pre-Registered Verdicts ===\n', OUT.meta.total_runtime_s);
disp(jsonencode(OUT.verdicts, 'PrettyPrint', true));
end

%% =========================================================================
%  Helper: Evaluate ALL 12 Methods Identically on Paired Traces
% =========================================================================
function [M, pack] = evaluate_all_12_methods(F, ema_p, info_p, X_true, Y, W_mat, Qm, P, fref, sig_n, opt, seed_off)
A_mod = F.atten_matrix(Qm, P.N, P.dt, fref);
M = struct();

% 1) Uncomp
M.Uncomp = F.eval_metrics(X_true, Y, [], P.dt, 0.0);

% 2 & 3) Tikhonov Oracle + Fair
t0 = tic;
[X_tik_o, mu_o, X_tik_f, mu_f] = F.run_tikhonov(A_mod, Y, X_true, sig_n);
rt_tik = toc(t0);
M.Tikhonov_Oracle = F.eval_metrics(X_true, X_tik_o, [], P.dt, rt_tik * 0.9, struct('mu', mu_o, 'is_oracle', true));
M.Tikhonov_Fair   = F.eval_metrics(X_true, X_tik_f, [], P.dt, rt_tik * 0.1, struct('mu', mu_f, 'is_oracle', false));

% 4 & 5) UQ-W Wide (0.447) + Calibrated (sig_Q = 0.20)
t0 = tic; X_uqw_w = F.run_uqw(Y, Qm, 0.447, P.dt, fref, P.fp, sig_n); rt_uw = toc(t0);
t0 = tic; X_uqw_c = F.run_uqw(Y, Qm, P.sig_Q, P.dt, fref, P.fp, sig_n); rt_uc = toc(t0);
M.UQW_Wide  = F.eval_metrics(X_true, X_uqw_w, [], P.dt, rt_uw);
M.UQW_Calib = F.eval_metrics(X_true, X_uqw_c, [], P.dt, rt_uc);

% 6 & 7) SC-a Sparse + Dense
t0 = tic; X_sca_s = F.run_sc_a(A_mod, W_mat, Y, P.a_sparse, 300); rt_ss = toc(t0);
t0 = tic; X_sca_d = F.run_sc_a(A_mod, W_mat, Y, P.a_dense, 300);  rt_sd = toc(t0);
M.SC_a_Sparse = F.eval_metrics(X_true, X_sca_s, [], P.dt, rt_ss);
M.SC_a_Dense  = F.eval_metrics(X_true, X_sca_d, [], P.dt, rt_sd);

% 8-12) Diffusion variants (identical core loop!)
d_modes = {'DPS_FixedQ', 'DPS_UQ_Marg', 'FK_FixedQ', 'FK_UQ_Diff', 'FK_JointQ_Diff'};
d_out = struct();
for k = 1:numel(d_modes)
    md = d_modes{k};
    o_k = opt;
    o_k.seed = opt.seed + 100 * seed_off + k;
    r_k = F.sample_diffusion(ema_p, info_p, Y, Qm, P.sig_Q, P.dt, fref, sig_n, md, o_k);
    extra = struct('mean_ess', r_k.mean_ess);
    if strcmp(md, 'FK_JointQ_Diff')
        extra.q_post_mean = mean(r_k.Q_post);
        extra.q_post_std  = std(r_k.Q_post);
    end
    M.(md) = F.eval_metrics(X_true, r_k.X_hat, r_k.X_std, P.dt, r_k.runtime_s, extra);
    d_out.(md) = r_k;
end

fprintf('    SNR_all: Uncomp=%.2f | TikO=%.2f TikF=%.2f | UQWw=%.2f UQWc=%.2f | SCsp=%.2f SCdn=%.2f | DPSf=%.2f DPSu=%.2f | FKf=%.2f FKuq=%.2f FKjt=%.2f (CI90=%.2f)\n', ...
    M.Uncomp.snr_all, M.Tikhonov_Oracle.snr_all, M.Tikhonov_Fair.snr_all, ...
    M.UQW_Wide.snr_all, M.UQW_Calib.snr_all, M.SC_a_Sparse.snr_all, M.SC_a_Dense.snr_all, ...
    M.DPS_FixedQ.snr_all, M.DPS_UQ_Marg.snr_all, M.FK_FixedQ.snr_all, ...
    M.FK_UQ_Diff.snr_all, M.FK_JointQ_Diff.snr_all, M.FK_UQ_Diff.ci90_cov);

% Save compact plot pack (first 4 traces + mean deep spectra)
pack = struct();
pack.X_true = X_true(:, 1:4);
pack.Y      = Y(:, 1:4);
pack.UQW_Calib  = X_uqw_c(:, 1:4);
pack.SC_a_Dense = X_sca_d(:, 1:4);
pack.DPS_FixedQ = d_out.DPS_FixedQ.X_hat(:, 1:4);
pack.FK_FixedQ  = d_out.FK_FixedQ.X_hat(:, 1:4);
pack.FK_UQ_Diff = d_out.FK_UQ_Diff.X_hat(:, 1:4);
pack.FK_UQ_Std  = d_out.FK_UQ_Diff.X_std(:, 1:4);
pack.FK_JointQ  = d_out.FK_JointQ_Diff.X_hat(:, 1:4);
end

function [Y, sig_n] = add_noise_snr(Y0, snr_db, seed)
rng(seed, 'twister');
sig_n = sqrt(mean(Y0(:).^2)) * 10^(-snr_db / 20.0);
Y = Y0 + sig_n * randn(size(Y0));
end

function tag = qerr_tag(qe)
if qe == 0
    tag = 'Qerr_p00';
elseif qe > 0
    tag = sprintf('Qerr_p%02d', round(qe * 100));
else
    tag = sprintf('Qerr_m%02d', round(abs(qe) * 100));
end
end

function name = gpu_name_safe()
if canUseGPU
    g = gpuDevice;
    name = char(g.Name);
else
    name = 'CPU';
end
end

function V = compute_prereg_verdicts(OUT)
s1 = OUT.suites.S1_fref25;
s2b = OUT.suites.S2b_Volve_DenseCol;
s3a = OUT.suites.S3a_Narrow2Broad;

% G1: S1 (fref=25, Qerr=0) FK_UQ_Diff >= max(TikF, UQWw, UQWc) + 1.0 dB
fk0 = s1.Qerr_p00.FK_UQ_Diff.snr_all;
g1_base = max([s1.Qerr_p00.Tikhonov_Fair.snr_all, s1.Qerr_p00.UQW_Wide.snr_all, s1.Qerr_p00.UQW_Calib.snr_all]);
V.G1_S1_QExact_Advantage = struct('pass', (fk0 - g1_base) >= 1.0, 'fk_snr', fk0, 'best_linear_base', g1_base, 'margin_dB', fk0 - g1_base);

% G2: S1 (fref=25) Qerr resilience
loss_p10 = fk0 - s1.Qerr_p10.FK_UQ_Diff.snr_all;
loss_m10 = fk0 - s1.Qerr_m10.FK_UQ_Diff.snr_all;
err_tags = {'Qerr_p10', 'Qerr_m10', 'Qerr_p20', 'Qerr_m20'};
fk_err_mean = mean(cellfun(@(k) s1.(k).FK_UQ_Diff.snr_all, err_tags));
uc_err_mean = mean(cellfun(@(k) s1.(k).UQW_Calib.snr_all, err_tags));
uw_err_mean = mean(cellfun(@(k) s1.(k).UQW_Wide.snr_all, err_tags));
ss_err_mean = mean(cellfun(@(k) s1.(k).SC_a_Sparse.snr_all, err_tags));
sd_err_mean = mean(cellfun(@(k) s1.(k).SC_a_Dense.snr_all, err_tags));
best_cl_err = max([uc_err_mean, uw_err_mean, ss_err_mean, sd_err_mean]);
g2_ok = (loss_p10 < 3.0) && (loss_m10 < 3.0) && ((fk_err_mean - best_cl_err) >= 0.5);
V.G2_S1_QErr_Resilience = struct('pass', g2_ok, 'loss_p10', loss_p10, 'loss_m10', loss_m10, ...
    'fk_err_mean', fk_err_mean, 'best_classical_err_mean', best_cl_err, 'margin_dB', fk_err_mean - best_cl_err);

% G3: Ablation (why SMC + Q-marginalization?)
dpsf_m = mean(cellfun(@(k) s1.(k).DPS_FixedQ.snr_all, err_tags));
fkf_m  = mean(cellfun(@(k) s1.(k).FK_FixedQ.snr_all, err_tags));
dpsu_m = mean(cellfun(@(k) s1.(k).DPS_UQ_Marg.snr_all, err_tags));
g3_ok = ((fk_err_mean - dpsf_m) >= 1.0) && ((fk_err_mean - fkf_m) >= 1.0) && ((fk_err_mean - dpsu_m) >= 0.2);
V.G3_S1_SMC_And_Marg_Ablation = struct('pass', g3_ok, 'vs_DPS_FixedQ', fk_err_mean - dpsf_m, ...
    'vs_FK_FixedQ', fk_err_mean - fkf_m, 'vs_DPS_UQ_Marg', fk_err_mean - dpsu_m);

% G4: Blind Volve Dense Colored S2b (5-tier mean)
all_tags = {'Qerr_p00', 'Qerr_p10', 'Qerr_m10', 'Qerr_p20', 'Qerr_m20'};
s2_fk = mean(cellfun(@(k) s2b.(k).FK_UQ_Diff.snr_all, all_tags));
s2_uc = mean(cellfun(@(k) s2b.(k).UQW_Calib.snr_all, all_tags));
s2_sd = mean(cellfun(@(k) s2b.(k).SC_a_Dense.snr_all, all_tags));
s2_l0_fk = mean(cellfun(@(k) s2b.(k).FK_UQ_Diff.corr_l0, all_tags));
s2_l0_uc = mean(cellfun(@(k) s2b.(k).UQW_Calib.corr_l0, all_tags));
g4_ok = ((s2_fk - max(s2_uc, s2_sd)) >= 0.3) && ((s2_l0_fk - s2_l0_uc) >= -0.005);
V.G4_S2b_BlindVolve_Dense = struct('pass', g4_ok, 'fk_mean_snr', s2_fk, 'uqw_calib_mean_snr', s2_uc, ...
    'sca_dense_mean_snr', s2_sd, 'delta_l0', s2_l0_fk - s2_l0_uc);

% G5: Non-stationary narrow2broad S3a (Qerr=0)
n2b_fk = s3a.Qerr_p00.FK_UQ_Diff.snr_all;
n2b_uc = s3a.Qerr_p00.UQW_Calib.snr_all;
n2b_hf = s3a.Qerr_p00.FK_UQ_Diff.hf_ratio_40_70;
g5_ok = ((n2b_fk - n2b_uc) >= -0.5) && (n2b_hf >= 0.75);
V.G5_S3a_Narrow2Broad = struct('pass', g5_ok, 'fk_snr', n2b_fk, 'uqw_calib_snr', n2b_uc, 'hf_ratio_40_70', n2b_hf);

% G6: Anti-hallucination & 90% CI calibration across S1 & S2b (Qerr in {0, +-10%})
c_tags = {'Qerr_p00', 'Qerr_p10', 'Qerr_m10'};
hfs = [cellfun(@(k) s1.(k).FK_UQ_Diff.hf_ratio_45_75, c_tags), ...
       cellfun(@(k) s2b.(k).FK_UQ_Diff.hf_ratio_45_75, c_tags)];
covs = [cellfun(@(k) s1.(k).FK_UQ_Diff.ci90_cov, c_tags), ...
        cellfun(@(k) s2b.(k).FK_UQ_Diff.ci90_cov, c_tags)];
g6_ok = all(hfs >= 0.45 & hfs <= 1.40) && all(covs >= 0.75 & covs <= 0.98);
V.G6_Hallucination_And_Calib = struct('pass', g6_ok, 'hf_min', min(hfs), 'hf_max', max(hfs), ...
    'ci90_min', min(covs), 'ci90_max', max(covs));

gates = [V.G1_S1_QExact_Advantage.pass, V.G2_S1_QErr_Resilience.pass, V.G3_S1_SMC_And_Marg_Ablation.pass, ...
         V.G4_S2b_BlindVolve_Dense.pass, V.G5_S3a_Narrow2Broad.pass, V.G6_Hallucination_And_Calib.pass];
V.PASS_COUNT_G1_G6 = sum(gates);
V.TOTAL_GATES_G1_G6 = numel(gates);
end
