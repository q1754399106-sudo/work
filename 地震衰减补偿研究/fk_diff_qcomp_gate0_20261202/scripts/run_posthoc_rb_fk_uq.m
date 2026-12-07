function run_posthoc_rb_fk_uq()
% POST-HOC ALGORITHMIC REMEDIATION DIAGNOSTIC (NOT PRE-REGISTERED CONFIRMATION!)
%
% Strictly isolated from all 9 frozen v1 files (PRE_RUN_HASHES.txt remains 9/9 bit-exact).
% Reuses the EXACT trained v1 diffusion checkpoints (checkpoints/prior_sparse.mat &
% checkpoints/prior_dense_col.mat) and EXACT same paired test traces/noise seeds as
% run_gate0_all.m, replacing unpreconditioned first-order gradient guidance (which stalled
% at ~7-11 dB due to kappa(A^T A) ~ 1e4) with Exact-Evidence SVD-Preconditioned
% Rao-Blackwellized Feynman-Kac Diffusion (RB-FK-UQ-Diff / DiffPIR-FK-UQ).

t_global = tic;
root_dir = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root_dir, 'scripts'));
F = fk_diff_core();

res_dir = fullfile(root_dir, 'results');
chk_dir = fullfile(root_dir, 'checkpoints');

% Load v1 results & frozen trained diffusion checkpoints (zero retraining!)
v1 = jsondecode(fileread(fullfile(res_dir, 'gate0_all_results.json')));
P = v1.meta.params;
sp_chk = load(fullfile(chk_dir, 'prior_sparse.mat'));
dn_chk = load(fullfile(chk_dir, 'prior_dense_col.mat'));
ema_sp = sp_chk.ema_sp; info_sp = sp_chk.info_sp;
ema_dn = dn_chk.ema_dn; info_dn = dn_chk.info_dn;
if canUseGPU
    ema_sp = dlupdate(@gpuArray, ema_sp);
    ema_dn = dlupdate(@gpuArray, ema_dn);
end

w_rick = F.ricker_wavelet(P.fp, P.dt);
W_mat  = F.wavelet_matrix(w_rick, P.N);

opt.K        = 16;
opt.M_steps  = 60;
opt.L_quad   = 21;
opt.eta_ddim = 0.5;   % stochastic DDIM mixing for particle diversity
opt.beta_fk  = 0.15;  % tempered FK evidence temperature preventing single-particle ESS=1 collapse
opt.r_scale  = 1.0;   % exact Tweedie variance r_t^2 = (1-abar)/abar
opt.seed     = 20261202;

OUT = struct();
OUT.status = 'POSTHOC_DIAGNOSTIC_NOT_PREREGISTERED';
OUT.opt = opt;
OUT.suites = struct();

qerrs = [0.0, +0.10, -0.10, +0.20, -0.20];

%% 1) Suite S1 (fref = 25 Hz & 125 Hz, exact same test traces & noise seeds as v1!)
r_te_s1 = F.make_reflectivity(32, P.N, 'stationary', 5001);
X_te_s1 = W_mat * r_te_s1;
for fref_val = [25.0, 125.0]
    fkey = sprintf('S1_fref%d', round(fref_val));
    A_true = F.atten_matrix(P.Q_true, P.N, P.dt, fref_val);
    [Y_s1, sig_n_s1] = add_noise_snr(A_true * X_te_s1, P.snr_db, 5100 + round(fref_val));
    tier_res = struct();
    for qi = 1:numel(qerrs)
        qe = qerrs(qi); Qm = P.Q_true * (1.0 + qe); qtag = qerr_tag(qe);
        fprintf('  [Posthoc %s | %s | Qm=%.1f]\n', fkey, qtag, Qm);
        tier_res.(qtag) = eval_rb_variants(F, ema_sp, info_sp, X_te_s1, Y_s1, Qm, P, fref_val, sig_n_s1, opt, qi);
    end
    OUT.suites.(fkey) = tier_res;
end

%% 2) Suite S2a & S2b (exact same blind Volve 24 traces & noise seed as v1!)
vdata = load(fullfile(root_dir, 'data', 'volve_blind_well_reflectivity.mat'));
X_volve = W_mat * double(vdata.R_volve);
A_true_25 = F.atten_matrix(P.Q_true, P.N, P.dt, 25.0);
[Y_volve, sig_n_v] = add_noise_snr(A_true_25 * X_volve, P.snr_db, 6100);

s2a_res = struct();
for qi = 1:3
    qe = [0.0, +0.10, -0.10]; qe = qe(qi);
    Qm = P.Q_true * (1.0 + qe); qtag = qerr_tag(qe);
    fprintf('  [Posthoc S2a_PriorMismatch | %s | Qm=%.1f]\n', qtag, Qm);
    s2a_res.(qtag) = eval_rb_variants(F, ema_sp, info_sp, X_volve, Y_volve, Qm, P, 25.0, sig_n_v, opt, 20 + qi);
end
OUT.suites.S2a_Volve_PriorMismatch = s2a_res;

s2b_res = struct();
for qi = 1:numel(qerrs)
    qe = qerrs(qi); Qm = P.Q_true * (1.0 + qe); qtag = qerr_tag(qe);
    fprintf('  [Posthoc S2b_BlindVolve_DenseCol | %s | Qm=%.1f]\n', qtag, Qm);
    s2b_res.(qtag) = eval_rb_variants(F, ema_dn, info_dn, X_volve, Y_volve, Qm, P, 25.0, sig_n_v, opt, 30 + qi);
end
OUT.suites.S2b_Volve_DenseCol = s2b_res;

%% 3) Suite S3a (narrow2broad) & S3b (Volve Spectral Bending)
r_n2b = F.make_reflectivity(24, P.N, 'narrow2broad', 7001);
X_n2b = W_mat * r_n2b;
[Y_n2b, sig_n_n2b] = add_noise_snr(A_true_25 * X_n2b, P.snr_db, 7100);
for qe = [0.0, -0.10]
    Qm = P.Q_true * (1.0 + qe); qtag = qerr_tag(qe);
    fprintf('  [Posthoc S3a_Narrow2Broad | %s | Qm=%.1f]\n', qtag, Qm);
    OUT.suites.S3a_Narrow2Broad.(qtag) = eval_rb_variants(F, ema_sp, info_sp, X_n2b, Y_n2b, Qm, P, 25.0, sig_n_n2b, opt, 40 + round(abs(qe)*100));
end

A_bent = F.atten_matrix_bent(P.Q_true, P.N, P.dt, 25.0, 1.32e-3);
[Y_bent, sig_n_bent] = add_noise_snr(A_bent * X_volve, P.snr_db, 7200);
fprintf('  [Posthoc S3b_SpectralBending | Qm=50.0, c2=+1.32e-3]\n');
OUT.suites.S3b_SpectralBending.Qerr_p00 = eval_rb_variants(F, ema_dn, info_dn, X_volve, Y_bent, P.Q_true, P, 25.0, sig_n_bent, opt, 50);

%% 4) Suite S4a (Null Q=inf)
[Y_null, sig_n_null] = add_noise_snr(X_volve, P.snr_db, 8100);
fprintf('  [Posthoc S4a_NullQinf | True Q=inf, Assumed Qm=50.0]\n');
OUT.suites.S4a_NullQinf.Qerr_Null_Qm50 = eval_rb_variants(F, ema_dn, info_dn, X_volve, Y_null, P.Q_true, P, 25.0, sig_n_null, opt, 60);

%% Evaluate exact same PLAN_ZH.md G1-G6 thresholds on Post-hoc RB_FK_UQ_Diff (explicitly marked post-hoc!)
OUT.posthoc_gate_eval = eval_posthoc_gates(v1, OUT);
OUT.total_runtime_s = toc(t_global);

fid = fopen(fullfile(res_dir, 'posthoc_rb_fk_uq_results.json'), 'w');
fwrite(fid, jsonencode(OUT, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('\n=== Post-hoc RB-FK-UQ-Diff Diagnostic Done in %.1f s ===\n', OUT.total_runtime_s);
disp(jsonencode(OUT.posthoc_gate_eval, 'PrettyPrint', true));
end

function M = eval_rb_variants(F, ema_p, info_p, X_true, Y, Qm, P, fref, sig_n, opt, seed_off)
modes = {'RB_DPS_FixedQ', 'RB_FK_FixedQ', 'RB_FK_UQ_Diff', 'RB_FK_JointQ_Diff'};
M = struct();
for k = 1:numel(modes)
    md = modes{k};
    ok = opt; ok.seed = opt.seed + 500 + 100 * seed_off + k;
    r = sample_rb_fk_svd(F, ema_p, info_p, Y, Qm, P.sig_Q, P.dt, fref, sig_n, md, ok);
    extra = struct('mean_ess', r.mean_ess);
    if ~isempty(r.Q_post) && all(isfinite(r.Q_post))
        extra.q_post_mean = mean(r.Q_post);
        extra.q_post_std  = std(r.Q_post);
    end
    M.(md) = F.eval_metrics(X_true, r.X_hat, r.X_std, P.dt, r.runtime_s, extra);
end
fprintf('    Posthoc SNR: RB_DPSf=%.2f | RB_FKf=%.2f | RB_FKuq=%.2f (Qhat=%.1f, CI90=%.2f, HF=%.2f) | RB_FKjt=%.2f (Qhat=%.1f, CI90=%.2f)\n', ...
    M.RB_DPS_FixedQ.snr_all, M.RB_FK_FixedQ.snr_all, ...
    M.RB_FK_UQ_Diff.snr_all, M.RB_FK_UQ_Diff.q_post_mean, M.RB_FK_UQ_Diff.ci90_cov, M.RB_FK_UQ_Diff.hf_ratio_45_75, ...
    M.RB_FK_JointQ_Diff.snr_all, M.RB_FK_JointQ_Diff.q_post_mean, M.RB_FK_JointQ_Diff.ci90_cov);
end

function res = sample_rb_fk_svd(F, ema_net, prior_info, Y, Q_m, sig_Q, dt, fref, sigma_n, mode, opt)
% Exact-Evidence SVD-Preconditioned Rao-Blackwellized Feynman-Kac Diffusion Sampler.
% Zero backprop through denoiser -> 10x faster and solves kappa(A^T A) ~ 1e4 in 1 closed-form SVD step!
t0 = tic;
useGPU = canUseGPU;
[N, B] = size(Y);
x_scale = prior_info.x_scale;
Yn = single(Y / x_scale);
sig_n2 = double((sigma_n / x_scale)^2);
sched = prior_info.sched;
dilations = prior_info.dilations;

if strcmp(mode, 'RB_DPS_FixedQ')
    K = 1;
else
    K = opt.K;
end
step_grid = unique(round(linspace(1, sched.T, opt.M_steps)), 'sorted');
M_steps = numel(step_grid);

if strcmp(mode, 'RB_DPS_FixedQ') || strcmp(mode, 'RB_FK_FixedQ')
    L = 1;
    q_grid = Q_m;
    log_w_q = 0.0;
else
    L = opt.L_quad;
    z_grid = linspace(-3.0, 3.0, L);
    q_grid = Q_m ./ exp(sig_Q * z_grid);
    prior_p = exp(-0.5 * z_grid.^2);
    prior_p = prior_p / sum(prior_p);
    log_w_q = log(prior_p(:));
end

% Precompute exact SVD A_l = U_l * diag(s_l) * V_l^T once per Q tier (<0.1s)
U_bank = zeros(N, N, L, 'single');
V_bank = zeros(N, N, L, 'single');
S_bank = zeros(N, L, 'single');
for l = 1:L
    Al = F.atten_matrix(q_grid(l), N, dt, fref);
    [Ul, Sl, Vl] = svd(Al, 'econ');
    U_bank(:, :, l) = single(Ul);
    V_bank(:, :, l) = single(Vl);
    S_bank(:, l)    = single(diag(Sl));
end

if useGPU
    U_g = gpuArray(U_bank);
    V_g = gpuArray(V_bank);
    S_g = gpuArray(S_bank);
    lw_g = gpuArray(single(log_w_q(:)));
else
    U_g = U_bank; V_g = V_bank; S_g = S_bank; lw_g = single(log_w_q(:));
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
    Yb_rep = repelem(Yn(:, b0:b1), 1, K); % N x (K*nb)
    if useGPU, Yb_g = gpuArray(Yb_rep); else, Yb_g = Yb_rep; end
    % Pre-project Y into left singular basis for all L nodes: Uy = U_l^T Y  (N x (K*nb) x L)
    Uy_g = pagemtimes(U_g, 'transpose', Yb_g, 'none');

    x_cur = randn(N, K * nb, 'single');
    if useGPU, x_cur = gpuArray(x_cur); end

    logW = zeros(K, nb, 'double');
    log_ev_prev = zeros(1, K * nb, 'double');
    q_weights_last = [];

    if strcmp(mode, 'RB_FK_JointQ_Diff')
        cdf_q = cumsum(exp(double(log_w_q)));
        u_strat = ((0:K-1)' + 0.5) / K;
        q_idx_base = zeros(K, 1);
        for kk = 1:K
            q_idx_base(kk) = find(cdf_q >= u_strat(kk), 1, 'first');
        end
        q_idx = repmat(q_idx_base, 1, nb); % K x nb
    else
        q_idx = [];
    end

    for m = M_steps:-1:1
        t_cur = step_grid(m);
        abar_cur = sched.abar(t_cur);
        sa = single(sqrt(abar_cur));
        s1 = single(sqrt(1 - abar_cur));
        r_t2 = single(opt.r_scale * (1 - abar_cur) / max(abar_cur, 1e-4));

        % Forward-only denoiser evaluation (zero backprop!)
        t_norm = repmat(single((t_cur - 1) / max(sched.T - 1, 1)), 1, K * nb);
        if useGPU, t_norm = gpuArray(t_norm); end
        eps_hat = extractdata(F.diff_eps(ema_net, dlarray(x_cur), t_norm, dilations, useGPU));
        x0_tweedie = 8.0 * tanh(((x_cur - s1 * eps_hat) / max(sa, single(1e-4))) / 8.0);

        % Exact SVD projection of x0_tweedie across all L nodes: Vx0 = V_l^T x0_tweedie (N x B_tot x L)
        Vx0 = pagemtimes(V_g, 'transpose', x0_tweedie, 'none');
        S3  = reshape(S_g, N, 1, L);
        Z_res = Uy_g - S3 .* Vx0;                   % U_l^T (y - A_l x0_tweedie), N x B_tot x L
        D_eig = r_t2 * (S3.^2) + single(sig_n2);    % exact eigenvalues of r_t^2 A_l A_l^T + sig_n^2 I

        % Exact per-node Gaussian predictive log-evidence (including exact -0.5 * log det!)
        quad_term = -0.5 * sum((Z_res.^2) ./ D_eig, 1);     % 1 x B_tot x L
        logdet_term = -0.5 * sum(log(D_eig), 1);            % 1 x 1 x L
        log_ev_l = quad_term + logdet_term;                 % 1 x B_tot x L

        % Exact closed-form per-node proximal posterior mean in V basis:
        % dx_V = (r_t^2 * s_l ./ D_eig) .* Z_res
        gain_sv = (r_t2 * S3) ./ D_eig;
        dx_all  = pagemtimes(V_g, gain_sv .* Z_res);        % N x B_tot x L

        if strcmp(mode, 'RB_FK_JointQ_Diff')
            q_flat = q_idx(:)';
            dx_sel = zeros(N, K * nb, 'like', x0_tweedie);
            log_ev_cur = zeros(1, K * nb, 'double');
            for l = 1:L
                mask = (q_flat == l);
                if any(mask)
                    dx_sel(:, mask) = dx_all(:, mask, l);
                    log_ev_cur(mask) = double(gather(reshape(log_ev_l(1, mask, l), 1, [])));
                end
            end
            x0_post = x0_tweedie + dx_sel;
        elseif L == 1
            x0_post = x0_tweedie + dx_all(:, :, 1);
            log_ev_cur = double(gather(reshape(log_ev_l, 1, [])));
            q_weights_last = ones(1, K * nb);
        else
            % Exact Rao-Blackwellized posterior responsibilities over L Q-nodes!
            lw3 = reshape(lw_g, 1, 1, L);
            log_post_l = lw3 + log_ev_l;                    % 1 x B_tot x L
            mx = max(log_post_l, [], 3);
            log_marg = mx + log(sum(exp(log_post_l - mx), 3));
            w_post_l = exp(log_post_l - log_marg);          % 1 x B_tot x L
            % Mixture posterior mean x0_post = x0_tweedie + sum_l w_l * dx_l
            x0_post = x0_tweedie + sum(w_post_l .* dx_all, 3);
            log_ev_cur = double(gather(reshape(log_marg, 1, [])));
            q_weights_last = double(gather(reshape(w_post_l, K * nb, L)))'; % L x (K*nb)
        end

        % Feynman-Kac SMC incremental evidence weighting + adaptive systematic resampling
        if K > 1 && m < M_steps
            % Tempered marginal evidence increment guiding particle survival toward high-evidence modes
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
                    if ~isempty(q_weights_last)
                        q_weights_last(:, cols_j) = q_weights_last(:, cols_anc);
                    end
                    logW(:, j) = 0.0;
                    if strcmp(mode, 'RB_FK_JointQ_Diff')
                        q_j = q_idx(anc, j);
                        for kk = 1:K
                            if rand() < 0.30
                                prop_idx = q_j(kk) + (2 * (rand() > 0.5) - 1);
                                if prop_idx >= 1 && prop_idx <= L
                                    if log(rand()) < double(log_w_q(prop_idx) - log_w_q(q_j(kk)))
                                        q_j(kk) = prop_idx;
                                    end
                                end
                            end
                        end
                        q_idx(:, j) = q_j;
                    end
                end
            end
        end
        log_ev_prev = log_ev_cur;

        % Stochastic DDIM / DiffPIR reverse transition to t_{m-1}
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

    % Weighted posterior mean, posterior std, and implicit Q posterior
    X_part = double(gather(x_cur)) * x_scale;
    if K > 1
        logW_norm = logW - logsumexp_col(logW);
        W_norm = exp(logW_norm);
    else
        W_norm = ones(1, nb);
    end
    for j = 1:nb
        cols_j = (j - 1) * K + (1:K);
        Xp = X_part(:, cols_j);
        wj = W_norm(:, j);
        mu_j = Xp * wj;
        var_j = ((Xp - mu_j).^2) * wj;
        X_hat(:, b0 + j - 1) = mu_j;
        X_std(:, b0 + j - 1) = sqrt(max(var_j, 0.0));
        if strcmp(mode, 'RB_FK_JointQ_Diff')
            Q_post(b0 + j - 1) = sum(q_grid(q_idx(:, j))' .* wj);
        elseif L > 1
            % Rao-Blackwellized posterior Q estimate across L nodes & K particles!
            q_per_p = q_grid * q_weights_last(:, cols_j); % 1 x K
            Q_post(b0 + j - 1) = q_per_p * wj;
        else
            Q_post(b0 + j - 1) = Q_m;
        end
    end
end

res.X_hat = X_hat;
res.X_std = X_std;
res.Q_post = Q_post;
res.runtime_s = toc(t0);
res.mean_ess = isempty(ess_acc) * 1.0 + (~isempty(ess_acc)) * mean(ess_acc);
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

function V = eval_posthoc_gates(v1, PH)
s1_v = v1.suites.S1_fref25;
s1_p = PH.suites.S1_fref25;
s2_v = v1.suites.S2b_Volve_DenseCol;
s2_p = PH.suites.S2b_Volve_DenseCol;
s3_v = v1.suites.S3a_Narrow2Broad;
s3_p = PH.suites.S3a_Narrow2Broad;

fk0 = s1_p.Qerr_p00.RB_FK_UQ_Diff.snr_all;
g1_base = max([s1_v.Qerr_p00.Tikhonov_Fair.snr_all, s1_v.Qerr_p00.UQW_Wide.snr_all, s1_v.Qerr_p00.UQW_Calib.snr_all]);
V.G1_S1_QExact_Advantage = struct('pass', (fk0 - g1_base) >= 1.0, 'rb_fk_snr', fk0, 'best_linear_base', g1_base, 'margin_dB', fk0 - g1_base);

loss_p10 = fk0 - s1_p.Qerr_p10.RB_FK_UQ_Diff.snr_all;
loss_m10 = fk0 - s1_p.Qerr_m10.RB_FK_UQ_Diff.snr_all;
err_tags = {'Qerr_p10', 'Qerr_m10', 'Qerr_p20', 'Qerr_m20'};
fk_err_m = mean(cellfun(@(k) s1_p.(k).RB_FK_UQ_Diff.snr_all, err_tags));
uc_err_m = mean(cellfun(@(k) s1_v.(k).UQW_Calib.snr_all, err_tags));
uw_err_m = mean(cellfun(@(k) s1_v.(k).UQW_Wide.snr_all, err_tags));
ss_err_m = mean(cellfun(@(k) s1_v.(k).SC_a_Sparse.snr_all, err_tags));
sd_err_m = mean(cellfun(@(k) s1_v.(k).SC_a_Dense.snr_all, err_tags));
best_cl  = max([uc_err_m, uw_err_m, ss_err_m, sd_err_m]);
V.G2_S1_QErr_Resilience = struct('pass', (loss_p10 < 3.0) && (loss_m10 < 3.0) && ((fk_err_m - best_cl) >= 0.5), ...
    'loss_p10', loss_p10, 'loss_m10', loss_m10, 'rb_fk_err_mean', fk_err_m, 'best_classical_err_mean', best_cl, 'margin_dB', fk_err_m - best_cl);

dpsf_m = mean(cellfun(@(k) s1_p.(k).RB_DPS_FixedQ.snr_all, err_tags));
fkf_m  = mean(cellfun(@(k) s1_p.(k).RB_FK_FixedQ.snr_all, err_tags));
V.G3_S1_Ablation = struct('pass', ((fk_err_m - dpsf_m) >= 1.0) && ((fk_err_m - fkf_m) >= 1.0), ...
    'vs_RB_DPS_FixedQ', fk_err_m - dpsf_m, 'vs_RB_FK_FixedQ', fk_err_m - fkf_m);

all_tags = {'Qerr_p00', 'Qerr_p10', 'Qerr_m10', 'Qerr_p20', 'Qerr_m20'};
s2_fk = mean(cellfun(@(k) s2_p.(k).RB_FK_UQ_Diff.snr_all, all_tags));
s2_uc = mean(cellfun(@(k) s2_v.(k).UQW_Calib.snr_all, all_tags));
s2_sd = mean(cellfun(@(k) s2_v.(k).SC_a_Dense.snr_all, all_tags));
s2_l0_fk = mean(cellfun(@(k) s2_p.(k).RB_FK_UQ_Diff.corr_l0, all_tags));
s2_l0_uc = mean(cellfun(@(k) s2_v.(k).UQW_Calib.corr_l0, all_tags));
V.G4_S2b_BlindVolve_Dense = struct('pass', ((s2_fk - max(s2_uc, s2_sd)) >= 0.3) && ((s2_l0_fk - s2_l0_uc) >= -0.005), ...
    'rb_fk_mean_snr', s2_fk, 'uqw_calib_mean_snr', s2_uc, 'sca_dense_mean_snr', s2_sd, 'delta_l0', s2_l0_fk - s2_l0_uc);

n2b_fk = s3_p.Qerr_p00.RB_FK_UQ_Diff.snr_all;
n2b_uc = s3_v.Qerr_p00.UQW_Calib.snr_all;
n2b_hf = s3_p.Qerr_p00.RB_FK_UQ_Diff.hf_ratio_40_70;
V.G5_S3a_Narrow2Broad = struct('pass', ((n2b_fk - n2b_uc) >= -0.5) && (n2b_hf >= 0.75), ...
    'rb_fk_snr', n2b_fk, 'uqw_calib_snr', n2b_uc, 'hf_ratio_40_70', n2b_hf);

c_tags = {'Qerr_p00', 'Qerr_p10', 'Qerr_m10'};
hfs = [cellfun(@(k) s1_p.(k).RB_FK_UQ_Diff.hf_ratio_45_75, c_tags), ...
       cellfun(@(k) s2_p.(k).RB_FK_UQ_Diff.hf_ratio_45_75, c_tags)];
covs = [cellfun(@(k) s1_p.(k).RB_FK_UQ_Diff.ci90_cov, c_tags), ...
        cellfun(@(k) s2_p.(k).RB_FK_UQ_Diff.ci90_cov, c_tags)];
V.G6_Hallucination_And_Calib = struct('pass', all(hfs >= 0.45 & hfs <= 1.40) && all(covs >= 0.75 & covs <= 0.98), ...
    'hf_min', min(hfs), 'hf_max', max(hfs), 'ci90_min', min(covs), 'ci90_max', max(covs));

gates = [V.G1_S1_QExact_Advantage.pass, V.G2_S1_QErr_Resilience.pass, V.G3_S1_Ablation.pass, ...
         V.G4_S2b_BlindVolve_Dense.pass, V.G5_S3a_Narrow2Broad.pass, V.G6_Hallucination_And_Calib.pass];
V.POSTHOC_PASS_COUNT = sum(gates);
V.TOTAL_GATES = numel(gates);
end
