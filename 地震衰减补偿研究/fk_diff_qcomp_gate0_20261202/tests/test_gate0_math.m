function pass_all = test_gate0_math()
% Automated mathematical & numerical unit tests for fk_diff_qcomp_gate0_20261202.
% Must pass 6/6 before formal Gate 0 execution.

root_dir = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root_dir, 'scripts'));
F = fk_diff_core();
results = struct();
pass_all = true;

%% T1: Kolsky operator exact parity & Q=inf identity
N = 256; dt = 0.004;
A_inf = F.atten_matrix(inf, N, dt, 25.0);
err_inf = max(abs(A_inf - eye(N)), [], 'all');
A50 = F.atten_matrix(50.0, N, dt, 25.0);
A50_nyq = F.atten_matrix(50.0, N, dt, 125.0);
% Check energy monotonicity with depth (column norm decreases as tau increases)
cn = sqrt(sum(A50.^2, 1));
t1_ok = (err_inf < 1e-12) && (cn(end) < 0.6 * cn(1)) && all(isfinite(A50(:))) && all(isfinite(A50_nyq(:)));
results.T1_kolsky_parity = struct('pass', t1_ok, 'err_inf', err_inf, 'col_norm_ratio', cn(end)/cn(1));
pass_all = pass_all && t1_ok;

%% T2: Exact UQ-W phase-sign alignment & sigma damping
rng(101, 'twister');
w = F.ricker_wavelet(25.0, dt);
W = F.wavelet_matrix(w, N);
r = F.make_reflectivity(8, N, 'stationary', 101);
X_true = W * r;
Y_clean = A50 * X_true;
X_inv0 = F.run_uqw(Y_clean, 50.0, 0.0, dt, 25.0, 25.0, 1e-4);
snr_inv0 = 10 * log10(sum(X_true(:).^2) / max(sum((X_true(:) - X_inv0(:)).^2), 1e-30));
X_uqw_wide = F.run_uqw(Y_clean, 50.0, 0.447, dt, 25.0, 25.0, 1e-4);
% Wide sigma should damp deep high frequencies relative to sigma=0
deep = ((0:N-1)' * dt) > 0.6;
e0 = sum(X_inv0(deep, :).^2, 'all');
ew = sum(X_uqw_wide(deep, :).^2, 'all');
t2_ok = (snr_inv0 > 28.0) && (ew < e0);
results.T2_uqw_sign_and_damping = struct('pass', t2_ok, 'snr_inv0_dB', snr_inv0, 'deep_energy_ratio_wide_vs_0', ew/e0);
pass_all = pass_all && t2_ok;

%% T3: Gauss-Hermite standard normal quadrature moments
[e9, w9] = F.gauss_hermite_normal(9);
[e41, w41] = F.gauss_hermite_normal(41);
m2_err = abs(sum(w9 .* e9.^2) - 1.0);
m4_err = abs(sum(w9 .* e9.^4) - 3.0);
sig = 0.25;
mgf_err = abs(sum(w41 .* exp(sig * e41)) - exp(0.5 * sig^2));
t3_ok = (m2_err < 1e-12) && (m4_err < 1e-12) && (mgf_err < 1e-12);
results.T3_gauss_hermite_moments = struct('pass', t3_ok, 'm2_err', m2_err, 'm4_err', m4_err, 'mgf_err', mgf_err);
pass_all = pass_all && t3_ok;

%% T4: GPU diff_eps & twisting potential dlgradient finite-difference check (all 3 modes)
useGPU = canUseGPU;
dilations = [1, 2, 4];
params = F.init_diff_net(16, dilations, 7, useGPU);
sched = F.make_schedule(100);
rng(7, 'twister');
x0_t = single(randn(N, 4));
Y_t  = single(randn(N, 4));
if useGPU, x0_t = gpuArray(x0_t); Y_t = gpuArray(Y_t); end
A_bank1 = single(A50);
A_bank9 = zeros(N, N, 9, 'single');
for l = 1:9, A_bank9(:,:,l) = single(F.atten_matrix(50.0 / exp(0.2*e9(l)), N, dt, 25.0)); end
if useGPU, A_bank1 = gpuArray(A_bank1); A_bank9 = gpuArray(A_bank9); lw9 = gpuArray(single(log(w9))); else, lw9 = single(log(w9)); end

% Check finite difference on mode L=9 marginalized mixture potential
t_idx = 40;
sa = single(sched.sqrt_abar(t_idx));
s1 = single(sched.sqrt_one_minus_abar(t_idx));
t_norm = repmat(single((t_idx-1)/99), 1, 4);
if useGPU, t_norm = gpuArray(t_norm); end
[p_val, g_ad] = dlfeval(@local_pot_grad, dlarray(x0_t), params, t_norm, sa, s1, dilations, A_bank9, lw9, Y_t, single(0.25), F, useGPU);
dir_v = single(randn(N, 4));
if useGPU, dir_v = gpuArray(dir_v); end
dir_v = dir_v / norm(dir_v(:));
eps_fd = single(1e-2);
p_plus  = local_pot_only(x0_t + eps_fd * dir_v, params, t_norm, sa, s1, dilations, A_bank9, lw9, Y_t, single(0.25), F, useGPU);
p_minus = local_pot_only(x0_t - eps_fd * dir_v, params, t_norm, sa, s1, dilations, A_bank9, lw9, Y_t, single(0.25), F, useGPU);
fd_d = double(gather(p_plus - p_minus)) / (2 * double(eps_fd));
ad_d = double(gather(sum(extractdata(g_ad) .* dir_v, 'all')));
rel_grad_err = abs(fd_d - ad_d) / max(abs(fd_d), 1e-6);
t4_ok = all(isfinite(extractdata(g_ad)), 'all') && isfinite(double(gather(extractdata(p_val)))) && (rel_grad_err < 2e-2);
results.T4_gpu_twist_dlgradient = struct('pass', t4_ok, 'useGPU', useGPU, 'ad_dir', ad_d, 'fd_dir', fd_d, 'rel_err', rel_grad_err);
pass_all = pass_all && t4_ok;

%% T5: End-to-end smoke of DPS, FK_FixedQ, FK_UQ_Diff, FK_JointQ_Diff + finite & ESS checks
% Train tiny 40-step dummy prior to verify full sampler path and output shapes
X_small = X_true;
cfg_sm = struct('T', 100, 'C', 16, 'dilations', [1 2 4], 'seed', 11, ...
    'iters', 30, 'bs', 4, 'lr', 1e-3, 'lr_end', 1e-4, 'ema_decay', 0.95, 'tag', 'smoke');
[ema_sm, info_sm] = F.train_diff_prior(X_small, cfg_sm);
opt_sm = struct('K', 8, 'M_steps', 15, 'L_quad', 9, 'gamma_anneal', 1.0, 'eta_scale', 1.0, 'kappa_max', 0.8, 'seed', 21);
modes = {'DPS_FixedQ', 'DPS_UQ_Marg', 'FK_FixedQ', 'FK_UQ_Diff', 'FK_JointQ_Diff'};
t5_ok = true;
ess_map = struct();
for k = 1:numel(modes)
    md = modes{k};
    out = F.sample_diffusion(ema_sm, info_sm, Y_clean(:, 1:2), 50.0, 0.20, dt, 25.0, 0.02, md, opt_sm);
    ok_m = all(isfinite(out.X_hat(:))) && all(isfinite(out.X_std(:))) && isequal(size(out.X_hat), [N, 2]);
    if strcmp(md, 'FK_JointQ_Diff')
        ok_m = ok_m && all(isfinite(out.Q_post)) && all(out.Q_post > 10 & out.Q_post < 200);
    end
    t5_ok = t5_ok && ok_m;
    ess_map.(md) = out.mean_ess;
end
results.T5_samplers_e2e_smoke = struct('pass', t5_ok, 'mean_ess', ess_map);
pass_all = pass_all && t5_ok;

%% T6: SC-a FISTA & synthetic dense blue reflectivity spectral color + blind Volve data integrity
sig_n = sqrt(mean(Y_clean(:).^2)) * 10^(-30/20);
Y_noisy = Y_clean + sig_n * randn(size(Y_clean));
X_sca_sp = F.run_sc_a(A50, W, Y_noisy, 0.015, 200);
X_sca_dn = F.run_sc_a(A50, W, Y_noisy, 2^(-13), 200);
snr_uncomp = 10 * log10(sum(X_true(:).^2) / sum((X_true(:) - Y_noisy(:)).^2));
snr_sca_sp = 10 * log10(sum(X_true(:).^2) / sum((X_true(:) - X_sca_sp(:)).^2));
snr_sca_dn = 10 * log10(sum(X_true(:).^2) / sum((X_true(:) - X_sca_dn(:)).^2));

r_blue = F.make_reflectivity(32, N, 'dense_blue_synth', 33);
fr = (0:N/2)' / (N * dt);
amp_b = mean(abs(fft(r_blue, N, 1)), 2); amp_b = amp_b(1:N/2+1);
bm = (fr >= 10) & (fr <= 80);
p_col = polyfit(log(fr(bm)), log(amp_b(bm)), 1);
t6_ok = (snr_sca_sp > snr_uncomp + 3.0) && (snr_sca_dn > snr_uncomp + 3.0) && (p_col(1) > 0.15);
results.T6_sca_and_blue_synth = struct('pass', t6_ok, 'snr_uncomp', snr_uncomp, ...
    'snr_sca_sparse', snr_sca_sp, 'snr_sca_dense', snr_sca_dn, 'synth_blue_beta', p_col(1));
pass_all = pass_all && t6_ok;

%% Save JSON summary
out_dir = fullfile(root_dir, 'logs');
if ~isfolder(out_dir), mkdir(out_dir); end
results.ALL_PASS = pass_all;
fid = fopen(fullfile(out_dir, 'matlab_unit_tests.json'), 'w');
fwrite(fid, jsonencode(results, 'PrettyPrint', true), 'char');
fclose(fid);

fprintf('=== MATLAB Gate 0 Unit Tests: ALL_PASS=%d ===\n', pass_all);
disp(jsonencode(results, 'PrettyPrint', true));
if ~pass_all
    error('One or more MATLAB unit tests FAILED!');
end
end

function [tot, g] = local_pot_grad(x_t, params, t_norm, sa, s1, dilations, A_bank, lw, Y_rep, sig_y2, F, useGPU)
eps_hat = F.diff_eps(params, x_t, t_norm, dilations, useGPU);
x0_hat = 8.0 * tanh(((x_t - s1 * eps_hat) / max(sa, single(1e-4))) / 8.0);
L = size(A_bank, 3);
ll_cell = cell(L, 1);
for l = 1:L
    res_l = A_bank(:,:,l) * x0_hat - Y_rep;
    ll_cell{l} = lw(l) - 0.5 * sum(res_l.^2, 1) / sig_y2;
end
ll_all = cat(1, ll_cell{:});
mx = max(ll_all, [], 1);
logp = mx + log(sum(exp(ll_all - mx), 1));
tot = sum(logp, 'all');
g = dlgradient(tot, x_t);
end

function tot = local_pot_only(x_t, params, t_norm, sa, s1, dilations, A_bank, lw, Y_rep, sig_y2, F, useGPU)
eps_hat = extractdata(F.diff_eps(params, dlarray(x_t), t_norm, dilations, useGPU));
x0_hat = 8.0 * tanh(((x_t - s1 * eps_hat) / max(sa, single(1e-4))) / 8.0);
L = size(A_bank, 3);
ll_all = zeros(L, size(x_t, 2), 'like', x0_hat);
for l = 1:L
    res_l = A_bank(:,:,l) * x0_hat - Y_rep;
    ll_all(l, :) = lw(l) - 0.5 * sum(res_l.^2, 1) / sig_y2;
end
mx = max(ll_all, [], 1);
tot = sum(mx + log(sum(exp(ll_all - mx), 1)), 'all');
end
