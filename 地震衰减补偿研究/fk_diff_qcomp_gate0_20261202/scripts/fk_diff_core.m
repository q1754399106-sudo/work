function F = fk_diff_core()
% fk_diff_core  Core physics, classical baselines, 1D diffusion prior, and
% Feynman-Kac / Twisted Diffusion SMC Q-compensation (Route 2 Gate 0).
%
% Strictly follows PLAN_ZH.md (frozen before formal execution).

F.atten_matrix         = @atten_matrix;
F.atten_matrix_bent    = @atten_matrix_bent;
F.ricker_wavelet       = @ricker_wavelet;
F.wavelet_matrix       = @wavelet_matrix;
F.make_reflectivity    = @make_reflectivity;
F.gauss_hermite_normal = @gauss_hermite_normal;
F.run_tikhonov         = @run_tikhonov;
F.run_uqw              = @run_uqw;
F.run_sc_a             = @run_sc_a;
F.make_schedule        = @make_schedule;
F.init_diff_net        = @init_diff_net;
F.diff_eps             = @diff_eps;
F.train_diff_prior     = @train_diff_prior;
F.sample_diffusion     = @sample_diffusion;
F.eval_metrics         = @eval_metrics;
end

%% =========================================================================
%  1. Physical Attenuation Operators & Synthetic Data Generators
% =========================================================================
function A = atten_matrix(Q, N, dt, fref)
% Exact Kolsky constant-Q operator matching ei_qcomp_net.m:173-186.
M = 2 * N;
f = (0:M/2)' / (M * dt);
f(1) = 1e-6;
A = zeros(N, N);
if isinf(Q) || Q > 1e8
    A = eye(N);
    return;
end
for j = 1:N
    tau = (j - 1) * dt;
    H = exp(-pi * f * tau / Q) .* exp(-1i * 2 * pi * f * tau .* (1 - log(f / fref) / (pi * Q)));
    Hfull = [H; conj(H(end-1:-1:2))];
    col = ifft(Hfull, 'symmetric');
    A(:, j) = col(1:N);
end
end

function A = atten_matrix_bent(Q, N, dt, fref, c2)
% Non-constant-Q operator with Volve-like positive quadratic spectral bending
% (c2 = +1.32e-3 /Hz^2 flattening high-frequency attenuation above ~30 Hz).
M = 2 * N;
f = (0:M/2)' / (M * dt);
f(1) = 1e-6;
A = zeros(N, N);
tau_ref = 0.8; % reference depth time (s) for Volve-scale bending calibration
for j = 1:N
    tau = (j - 1) * dt;
    base_atten = pi * f * tau / Q;
    bend = (tau / tau_ref) * c2 * max(f - 10.0, 0).^2;
    % Passive cap: spectral flattening reduces attenuation up to 65%, never amplifying > 1
    net_atten = max(base_atten - min(bend, 0.65 * base_atten), 0.0);
    H = exp(-net_atten) .* exp(-1i * 2 * pi * f * tau .* (1 - log(f / fref) / (pi * Q)));
    Hfull = [H; conj(H(end-1:-1:2))];
    col = ifft(Hfull, 'symmetric');
    A(:, j) = col(1:N);
end
end

function w = ricker_wavelet(fp, dt)
tw = (-40:40)' * dt;
w = (1 - 2 * (pi * fp * tw).^2) .* exp(-(pi * fp * tw).^2);
end

function W = wavelet_matrix(w, N)
% Exact Toeplitz convolution matrix matching conv2(r, w, 'same').
L = numel(w);
half = floor(L / 2);
W = zeros(N, N);
for j = 1:N
    i_start = max(1, j - half);
    i_end   = min(N, j + half);
    k_start = i_start - j + half + 1;
    k_end   = i_end - j + half + 1;
    W(i_start:i_end, j) = w(k_start:k_end);
end
end

function r = make_reflectivity(n, N, scen, seed)
rng(seed, 'twister');
u = (0:N-1)' / (N - 1);
switch scen
    case 'stationary'
        r = (rand(N, n) < 0.08) .* randn(N, n);
        return;
    case 'dense_blue_synth'
        % 100% synthetic dense blue-colored reflectivity (zero Volve leakage):
        % heavy-tailed innovations filtered by (1 - rho z^-1) with textbook Walden-Hosken
        % rho in [0.15, 0.55] yielding blue spectral slope beta in ~[0.15, 0.45].
        r = zeros(N, n);
        for k = 1:n
            rho = 0.15 + 0.40 * rand();
            % Heavy-tailed Laplace/Gaussian mixture mimicking sedimentary impedance jumps
            g1 = randn(N + 1, 1);
            g2 = (rand(N + 1, 1) < 0.15) .* (2.5 * randn(N + 1, 1));
            e = 0.55 * g1 + g2;
            rk = e(2:end) - rho * e(1:end-1);
            rk = rk - mean(rk);
            rk = rk * sqrt(0.08) / max(std(rk), 1e-12);
            r(:, k) = rk;
        end
        return;
    case 'narrow2broad'
        a = min(1, max(0, (u - 0.2) / 0.4));
        a = 1 - a;
        rw = (rand(N, n) < 0.08) .* randn(N, n);
        rc = (rand(N, n) < 0.08) .* randn(N, n);
        kk = (-6:6)';
        g = exp(-kk.^2 / (2 * 2^2));
        rc = conv2(rc, g, 'same');
        rc = rc * sqrt(0.08) / sqrt(mean(rc(:).^2));
        r = sqrt(1 - a) .* rw + sqrt(a) .* rc;
        r = r * sqrt(0.08) / sqrt(mean(r(:).^2));
    otherwise
        error('Unknown reflectivity scenario: %s', scen);
end
end

function [nodes, weights] = gauss_hermite_normal(n_pts)
% Exact Golub-Welsch nodes and weights for standard normal N(0, 1).
if n_pts == 1
    nodes = 0.0;
    weights = 1.0;
    return;
end
i = (1:n_pts-1)';
a = sqrt(i / 2.0);
J = diag(a, 1) + diag(a, -1);
[V, D] = eig(J);
[x_gh, ord] = sort(diag(D));
V = V(:, ord);
% Transform physicist's Hermite (exp(-x^2)) to standard normal (exp(-e^2/2)/sqrt(2*pi))
nodes = sqrt(2.0) * x_gh;
weights = (V(1, :)'.^2);
weights = weights / sum(weights);
end

%% =========================================================================
%  2. Classical & Repository Baselines (Fair + Oracle)
% =========================================================================
function [X_oracle, mu_oracle, X_fair, mu_fair] = run_tikhonov(A_mod, Y, X_true, sigma_n)
N = size(A_mod, 1);
AtA = A_mod' * A_mod;
AtY = A_mod' * Y;

% 1) Oracle-tuned mu (exact ei_qcomp_20261104 parity, explicitly labeled [Oracle])
best_s = -inf;
mu_oracle = 1e-3;
X_oracle = Y;
for mu = logspace(-6, 0, 25)
    Xh = (AtA + mu * eye(N)) \ AtY;
    s = 10 * log10(sum(X_true(:).^2) / max(sum((X_true(:) - Xh(:)).^2), 1e-30));
    if s > best_s
        best_s = s;
        mu_oracle = mu;
        X_oracle = Xh;
    end
end

% 2) Fair noise-matched Tikhonov (zero ground-truth leakage):
% Estimate unattenuated trace variance blindly from shallow quarter t < 0.25*T
n_sh = max(16, floor(N / 4));
var_x_est = max(mean(Y(1:n_sh, :).^2, 'all') - sigma_n^2, 1e-6);
mu_fair = (sigma_n^2) / var_x_est;
X_fair = (AtA + mu_fair * eye(N)) \ AtY;
end

function X_uqw = run_uqw(Y, Q_m, sig_Q, dt, fref, fp, sigma_n)
% Exact 41-point Gauss-Hermite lognormal UQ-W operator (gamma = 0 MMSE Wiener)
% matching qunknown_comp_20261109/scripts/uqw.py, sign-aligned to atten_matrix.
[N, ~] = size(Y);
nfft = 2 * N;
f = (0:nfft/2)' / (nfft * dt);
f(1) = 1e-6;
lf = log(f / fref);
t = (0:N-1)' * dt;

% Source wavelet PSD (blindly scaled from shallow trace energy, zero truth leakage)
w = ricker_wavelet(fp, dt);
W_f = abs(fft(w, nfft)).^2;
W_f = W_f(1:nfft/2+1);
W_f = W_f / max(mean(W_f), 1e-12);
n_sh = max(16, floor(N / 4));
var_x_est = max(mean(Y(1:n_sh, :).^2, 'all') - sigma_n^2, 1e-6);
S_sig_f = var_x_est * W_f;             % unattenuated signal PSD per frequency bin
S_n_f   = (sigma_n^2) * ones(size(f)); % white noise PSD per frequency bin

[e_gh, w_gh] = gauss_hermite_normal(41);
lw = log(w_gh(:)'); % 1 x 41
s70 = 1e-7;         % 70 dB floor matching uqw.py

M_op = zeros(N, N);
lag = 0:N-1;
for i = 1:N
    tau = t(i);
    if isinf(Q_m) || Q_m > 1e8 || tau == 0
        M_op(i, i) = 1.0;
        continue;
    end
    tstar_0 = tau / Q_m;
    if sig_Q <= 1e-9
        u_vec = 1.0;
        lw_u = 0.0;
    else
        u_vec = exp(sig_Q * e_gh(:)'); % 1 x 41
        lw_u = lw;
    end
    xs = tstar_0 * u_vec; % 1 x L
    % Forward transfer relative to tau: G(f,u) = exp(-pi*f*xs + 1i*2*f*lf*xs)
    % E[|G|^2] in log domain for numerical stability:
    l2 = -2 * pi * f * xs + lw_u; % nf x L
    mx = max(l2, [], 2);
    lG2 = mx + log(sum(exp(l2 - mx), 2));
    EG2 = exp(lG2); % nf x 1

    % A1 = E[G*] / E[|G|^2], where G* has -1i*2*f*lf*xs
    A1 = sum(exp((-pi * f - 1i * 2 * f .* lf) * xs + lw_u - lG2), 2);
    C1 = exp(-lG2);

    % Exact Wiener noise-to-signal ratio at (tau, f): inv_snr = N / (E|G|^2 * S_sig)
    inv_snr = S_n_f ./ max(EG2 .* S_sig_f, 1e-30);
    H = A1 ./ (1.0 + s70 * C1 + inv_snr);
    H(1) = real(H(1));
    H(end) = real(H(end));
    Hfull = [H; conj(H(end-1:-1:2))];
    row_ir = ifft(Hfull, 'symmetric');
    idx = mod((i - 1) - lag, nfft) + 1;
    M_op(i, :) = row_ir(idx);
end
X_uqw = M_op * Y;
end

function X_sc = run_sc_a(A_mod, W_mat, Y, a_val, n_iter)
% Fast Nesterov-accelerated FISTA solving min_r 0.5*||B*r - y||_2^2 + lam*||r||_1,
% returning X_sc = W_mat * r_hat. Matches SC-a L1 scaling lam = a * median(||B_k||_2).
if nargin < 5, n_iter = 300; end
B = A_mod * W_mat;
col_norms = sqrt(sum(B.^2, 1));
med_norm = median(col_norms(col_norms > 0));
L_lip = norm(B, 2)^2;
if L_lip < 1e-12
    X_sc = Y;
    return;
end
step = 1.0 / L_lip;

% Normalize traces to unit std for scale-invariant a_val matching repo SC-a convention
y_rms = sqrt(mean(Y.^2, 1));
y_rms = max(y_rms, 1e-12);
Yn = Y ./ y_rms;

lam = a_val * med_norm;
thr = lam * step;
Bt = B';
BtB = Bt * B;
BtY = Bt * Yn;

R = zeros(size(Y));
Z = R;
tk = 1.0;
for it = 1:n_iter
    grad = BtB * Z - BtY;
    U = Z - step * grad;
    R_new = sign(U) .* max(abs(U) - thr, 0.0);
    tk_new = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk^2));
    Z = R_new + ((tk - 1.0) / tk_new) * (R_new - R);
    R = R_new;
    tk = tk_new;
end
X_sc = (W_mat * R) .* y_rms;
end

%% =========================================================================
%  3. Unconditional 1D VP-DDPM Diffusion Prior (Zero Q Dependency)
% =========================================================================
function sched = make_schedule(T)
% Cosine variance schedule (Nichol & Dhariwal 2021)
s = 0.008;
steps = (0:T)';
f = cos(((steps / T) + s) / (1 + s) * (pi / 2)).^2;
abar_full = f / f(1);
betas = min(1 - abar_full(2:end) ./ abar_full(1:end-1), 0.999);
betas = max(betas, 1e-5);
alphas = 1 - betas;
abar = cumprod(alphas);
abar_prev = [1.0; abar(1:end-1)];
sched.T = T;
sched.betas = betas;
sched.alphas = alphas;
sched.abar = abar;
sched.abar_prev = abar_prev;
sched.sqrt_abar = sqrt(abar);
sched.sqrt_one_minus_abar = sqrt(1 - abar);
end

function net = init_diff_net(C, dilations, seed, useGPU)
% Native cuDNN dlnetwork 1D Dilated ResNet with sinusoidal timestep channels
% injected at input and midpoint (15x-25x faster than interpreted dlconv loops).
rng(seed, 'twister');
n_t = 16; % 8 sin + 8 cos sinusoidal timestep channels
lgraph = layerGraph();
lgraph = addLayers(lgraph, [
    sequenceInputLayer(1 + n_t, 'MinLength', 256, 'Normalization', 'none', 'Name', 'in')
    convolution1dLayer(7, C, 'Padding', 'same', 'Name', 'stem')
]);
prev = 'stem';
for i = 1:numel(dilations)
    d = dilations(i);
    b1 = sprintf('b%d_act1', i);
    c1 = sprintf('b%d_conv1', i);
    b2 = sprintf('b%d_act2', i);
    c2 = sprintf('b%d_conv2', i);
    ad = sprintf('b%d_add', i);
    blk = [
        swishLayer('Name', b1)
        convolution1dLayer(9, C, 'Padding', 'same', 'DilationFactor', d, 'Name', c1)
        swishLayer('Name', b2)
        convolution1dLayer(5, C, 'Padding', 'same', 'Name', c2)
    ];
    lgraph = addLayers(lgraph, blk);
    lgraph = addLayers(lgraph, additionLayer(2, 'Name', ad));
    lgraph = connectLayers(lgraph, prev, b1);
    lgraph = connectLayers(lgraph, c2, [ad '/in1']);
    lgraph = connectLayers(lgraph, prev, [ad '/in2']);
    prev = ad;
end
head = [
    swishLayer('Name', 'out_act')
    convolution1dLayer(3, 1, 'Padding', 'same', 'Name', 'out_conv')
];
lgraph = addLayers(lgraph, head);
lgraph = connectLayers(lgraph, prev, 'out_act');
net = dlnetwork(lgraph);
if useGPU
    net = dlupdate(@gpuArray, net);
end
end

function emb = time_embedding_16(t_norm, N, useGPU)
% t_norm: 1 x B in [0, 1]. Returns 16 x B x N sinusoidal channels ('CBT').
half = 8;
freqs = exp(-log(1000.0) * single((0:half-1)' / max(half - 1, 1)));
if useGPU, freqs = gpuArray(freqs); end
ang = freqs * (single(t_norm) * 100.0); % 8 x B
e16 = [sin(ang); cos(ang)];             % 16 x B
emb = repmat(reshape(e16, 16, [], 1), 1, 1, N); % 16 x B x N
end

function eps_hat = diff_eps(net, X_bt, t_norm, ~, useGPU)
% X_bt: N x B (unformatted dlarray or numeric). Returns N x B predicted noise.
[N, B] = size(X_bt);
x_cbt = reshape(permute(X_bt, [2, 1]), 1, B, N); % 1 x B x N
temb  = time_embedding_16(t_norm, N, useGPU);    % 16 x B x N
inp   = dlarray(cat(1, x_cbt, temb), 'CBT');     % 17 x B x N
out   = forward(net, inp);                       % 1 x B x N ('CBT')
eps_hat = permute(reshape(stripdims(out), B, N), [2, 1]); % N x B
end

function [ema_net, info] = train_diff_prior(X_clean, cfg)
% Train unconditional 1D VP-DDPM prior (zero Q dependency) using cuDNN dlnetwork.
useGPU = canUseGPU;
[N, n_tr] = size(X_clean);
x_scale = std(X_clean(:));
Xn = single(X_clean / x_scale);
sched = make_schedule(cfg.T);
net = init_diff_net(cfg.C, cfg.dilations, cfg.seed, useGPU);
ema_net = net;

avg = [];
avgSq = [];
t0 = tic;
loss_hist = zeros(cfg.iters, 1);

for it = 1:cfg.iters
    idx = randi(n_tr, 1, cfg.bs);
    x0 = Xn(:, idx);
    t_idx = randi(cfg.T, 1, cfg.bs);
    eps = randn(N, cfg.bs, 'single');
    sa = single(sched.sqrt_abar(t_idx))';
    s1 = single(sched.sqrt_one_minus_abar(t_idx))';
    xt = sa .* x0 + s1 .* eps;
    t_norm = single((t_idx - 1) / max(cfg.T - 1, 1));

    if useGPU
        xt = gpuArray(xt);
        eps = gpuArray(eps);
        t_norm = gpuArray(t_norm);
    end
    xt = dlarray(xt);
    eps = dlarray(eps);

    [loss, grads] = dlfeval(@diff_train_loss, net, xt, eps, t_norm, cfg.dilations, useGPU);
    lr = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1 + cos(pi * (it - 1) / max(cfg.iters - 1, 1)));
    [net, avg, avgSq] = adamupdate(net, grads, avg, avgSq, it, lr);

    % EMA update every 4 steps on Learnables table
    if mod(it, 4) == 0 || it == cfg.iters
        d4 = single(cfg.ema_decay^4);
        ema_net.Learnables = dlupdate(@(e, p) d4 * e + (1 - d4) * p, ema_net.Learnables, net.Learnables);
    end
    loss_hist(it) = double(gather(extractdata(loss)));
    if mod(it, 500) == 0 || it == cfg.iters
        fprintf('  [DiffPrior %s] it %4d/%d  mse=%.4f  lr=%.2e  (%.1fs)\n', ...
            cfg.tag, it, cfg.iters, mean(loss_hist(max(1,it-99):it)), lr, toc(t0));
    end
end
info.x_scale = double(x_scale);
info.sched = sched;
info.dilations = cfg.dilations;
info.C = cfg.C;
info.final_loss_100 = mean(loss_hist(max(1,end-99):end));
info.train_time_s = toc(t0);
end

function [loss, grads] = diff_train_loss(net, xt, eps, t_norm, dilations, useGPU)
eps_hat = diff_eps(net, xt, t_norm, dilations, useGPU);
loss = mean((eps_hat - eps).^2, 'all');
grads = dlgradient(loss, net.Learnables);
end

%% =========================================================================
%  4. Inference-Time Diffusion Samplers: DPS & Feynman-Kac / TDS SMC
% =========================================================================
function res = sample_diffusion(ema_params, prior_info, Y, Q_m, sig_Q, dt, fref, sigma_n, mode, opt)
% Modes: 'DPS_FixedQ', 'DPS_UQ_Marg', 'FK_FixedQ', 'FK_UQ_Diff', 'FK_JointQ_Diff'
% Returns struct with X_hat (N x B), X_std (N x B), Q_post (1 x B or []), runtime_s, mean_ess.
t0 = tic;
useGPU = canUseGPU;
[N, B] = size(Y);
x_scale = prior_info.x_scale;
Yn = single(Y / x_scale);
sig_n_norm = double(sigma_n / x_scale);
sched = prior_info.sched;
dilations = prior_info.dilations;

if startsWith(mode, 'DPS')
    K = 1;
else
    K = opt.K;
end
M_steps = opt.M_steps;
step_grid = round(linspace(1, sched.T, M_steps));
step_grid = unique(step_grid, 'sorted');
M_steps = numel(step_grid);

% Build precomputed operator bank(s)
A_center = atten_matrix(Q_m, N, dt, fref);
a_bar_sq = mean(sum(A_center.^2, 2)); % average row squared norm for isotropic Tweedie variance

switch mode
    case {'DPS_FixedQ', 'FK_FixedQ'}
        L = 1;
        A_bank = single(A_center); % N x N x 1
        log_w_q = single(0.0);
        q_grid = Q_m;
    case {'DPS_UQ_Marg', 'FK_UQ_Diff', 'FK_JointQ_Diff'}
        % Fine L-node uniform log-Q midpoint quadrature on [-3*sig_Q, +3*sig_Q]
        % with exact normal prior weights (L=21 gives max half-grid gap <= 3% in Q!).
        L = opt.L_quad;
        z_grid = linspace(-3.0, 3.0, L);
        u_grid = exp(sig_Q * z_grid);
        q_grid = Q_m ./ u_grid;
        A_bank = zeros(N, N, L, 'single');
        for l = 1:L
            A_bank(:, :, l) = single(atten_matrix(q_grid(l), N, dt, fref));
        end
        prior_p = exp(-0.5 * z_grid.^2);
        prior_p = prior_p / sum(prior_p);
        log_w_q = single(log(prior_p(:)));
    otherwise
        error('Unknown diffusion sampling mode: %s', mode);
end

if useGPU
    A_bank_g = gpuArray(A_bank);
    log_w_q_g = gpuArray(log_w_q);
else
    A_bank_g = A_bank;
    log_w_q_g = log_w_q;
end

rng(opt.seed, 'twister');

% Process traces in mini-batches so K*bs fits comfortably in GPU memory
bs_tr = max(1, min(B, floor(512 / K)));
X_hat = zeros(N, B);
X_std = zeros(N, B);
Q_post = nan(1, B);
ess_acc = [];

% Use native cuDNN dlnetwork forward/backward directly (no dlaccelerate re-trace overhead!)
acc_twist_mix   = @twist_potential_mix;
acc_twist_joint = @twist_potential_joint;

for b0 = 1:bs_tr:B
    b1 = min(B, b0 + bs_tr - 1);
    nb = b1 - b0 + 1;
    Yb = Yn(:, b0:b1);                  % N x nb
    Yb_rep = repelem(Yb, 1, K);         % N x (K*nb), trace major: [tr1_p1..pK, tr2_p1..pK, ...]
    if useGPU, Yb_rep_g = gpuArray(Yb_rep); else, Yb_rep_g = Yb_rep; end

    % Initialize particles x_T ~ N(0, I)
    x_cur = randn(N, K * nb, 'single');
    if useGPU, x_cur = gpuArray(x_cur); end

    logW = zeros(K, nb, 'double'); % log importance weights per trace
    if strcmp(mode, 'FK_JointQ_Diff')
        % Stratified initial Q indices across the 17-node prior CDF for each trace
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

    % Initial twisting potential at t_M
    t_cur = step_grid(M_steps);
    abar_cur = sched.abar(t_cur);
    sig_y2_cur = sig_n_norm^2 + opt.gamma_anneal * ((1 - abar_cur) / max(abar_cur, 1e-6)) * a_bar_sq;
    [logp_cur, grad_cur, x0_cur, eps_cur] = eval_twist_and_grad( ...
        acc_twist_mix, acc_twist_joint, ema_params, x_cur, t_cur, sched, dilations, A_bank_g, log_w_q_g, Yb_rep_g, sig_y2_cur, mode, q_idx, useGPU);

    for m = M_steps:-1:1
        t_cur = step_grid(m);
        abar_cur = sched.abar(t_cur);
        if m > 1
            t_prev = step_grid(m - 1);
            abar_prev = sched.abar(t_prev);
            alpha_step = abar_cur / abar_prev;
            beta_step = max(1 - alpha_step, 1e-6);
            post_var = beta_step * (1 - abar_prev) / max(1 - abar_cur, 1e-6);
            sig_t = sqrt(max(post_var, 1e-8));
            c1 = sqrt(abar_prev) * beta_step / max(1 - abar_cur, 1e-6);
            c2 = sqrt(alpha_step) * (1 - abar_prev) / max(1 - abar_cur, 1e-6);
            mu_prior = c1 * x0_cur + c2 * x_cur;
        else
            sig_t = 0.0;
            mu_prior = x0_cur;
        end

        % TDS / FK-Steering twisted proposal with per-particle stabilized step size eta_t
        if m > 1
            g_rms = sqrt(mean(grad_cur.^2, 1)); % 1 x (K*nb)
            eta_t = min(single(opt.eta_scale), single(opt.kappa_max) ./ max(single(sig_t) * g_rms, single(1e-8)));
            shift = eta_t .* (single(sig_t^2) * grad_cur);
            mu_prop = mu_prior + shift;
            noise = randn(N, K * nb, 'single');
            if useGPU, noise = gpuArray(noise); end
            x_next = mu_prop + single(sig_t) * noise;

            % Evaluate next twisting potential & gradient at t_prev
            sig_y2_next = sig_n_norm^2 + opt.gamma_anneal * ((1 - abar_prev) / max(abar_prev, 1e-6)) * a_bar_sq;
            [logp_next, grad_next, x0_next, eps_next] = eval_twist_and_grad( ...
                acc_twist_mix, acc_twist_joint, ema_params, x_next, t_prev, sched, dilations, A_bank_g, log_w_q_g, Yb_rep_g, sig_y2_next, mode, q_idx, useGPU);

            if K > 1
                % Exact TDS / Feynman-Kac incremental log importance weight:
                % log p_theta(x_{t-1}|x_t) - log p_tilde(x_{t-1}|x_t, y)
                %   = -eta_t * g_t^T (x_{t-1} - mu_prior) + 0.5 * eta_t^2 * sig_t^2 * ||g_t||^2
                dx = x_next - mu_prior;
                dot_gd = sum(grad_cur .* dx, 1);
                norm_g2 = sum(grad_cur.^2, 1);
                log_radon = -eta_t .* dot_gd + 0.5 * (eta_t.^2) * single(sig_t^2) .* norm_g2;
                inc_w = double(gather(logp_next - logp_cur + log_radon));
                inc_w = reshape(inc_w, K, nb);
                % Guard against extreme numerical overflow while keeping exact relative ranking
                inc_w = max(min(inc_w, 500.0), -500.0);
                logW = logW + inc_w;

                % Normalize and check ESS for adaptive systematic resampling
                logW_norm = logW - logsumexp_col(logW);
                W_norm = exp(logW_norm);
                ess = 1.0 ./ sum(W_norm.^2, 1);
                ess_acc = [ess_acc, ess]; %#ok<AGROW>

                for j = 1:nb
                    if ess(j) < 0.5 * K
                        anc = systematic_resample(W_norm(:, j));
                        cols_j = (j - 1) * K + (1:K);
                        cols_anc = (j - 1) * K + anc;
                        x_next(:, cols_j) = x_next(:, cols_anc);
                        x0_next(:, cols_j) = x0_next(:, cols_anc);
                        grad_next(:, cols_j) = grad_next(:, cols_anc);
                        logp_next(cols_j) = logp_next(cols_anc);
                        logW(:, j) = 0.0;
                        if strcmp(mode, 'FK_JointQ_Diff')
                            q_j = q_idx(anc, j);
                            % Mild prior-preserving MH +-1 rejuvenation to maintain Q diversity
                            for kk = 1:K
                                if rand() < 0.25
                                    prop_idx = q_j(kk) + (2 * (rand() > 0.5) - 1);
                                    if prop_idx >= 1 && prop_idx <= L
                                        log_acc = double(log_w_q(prop_idx) - log_w_q(q_j(kk)));
                                        if log(rand()) < log_acc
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
            x_cur = x_next;
            x0_cur = x0_next;
            grad_cur = grad_next;
            logp_cur = logp_next;
            eps_cur = eps_next; %#ok<NASGU>
        else
            % Final step m == 1: deterministic landing x0_final = x0_cur, exact terminal weight
            x_final = x0_cur;
            if K > 1
                logp_final = eval_exact_terminal_loglik(x_final, A_bank_g, log_w_q_g, Yb_rep_g, sig_n_norm^2, mode, q_idx);
                inc_w = reshape(double(gather(logp_final - logp_cur)), K, nb);
                inc_w = max(min(inc_w, 500.0), -500.0);
                logW = logW + inc_w;
            end
            x_cur = x_final;
        end
    end

    % Compute weighted posterior mean and posterior std per trace
    X_particles = double(gather(x_cur)) * x_scale; % N x (K*nb)
    if K > 1
        logW_norm = logW - logsumexp_col(logW);
        W_norm = exp(logW_norm); % K x nb
    else
        W_norm = ones(1, nb);
    end
    for j = 1:nb
        cols_j = (j - 1) * K + (1:K);
        Xp = X_particles(:, cols_j); % N x K
        wj = W_norm(:, j);           % K x 1
        mu_j = Xp * wj;
        var_j = ((Xp - mu_j).^2) * wj;
        X_hat(:, b0 + j - 1) = mu_j;
        X_std(:, b0 + j - 1) = sqrt(max(var_j, 0.0));
        if strcmp(mode, 'FK_JointQ_Diff')
            Q_post(b0 + j - 1) = sum(q_grid(q_idx(:, j))' .* wj);
        end
    end
end

res.X_hat = X_hat;
res.X_std = X_std;
res.Q_post = Q_post;
res.runtime_s = toc(t0);
if isempty(ess_acc)
    res.mean_ess = 1.0;
else
    res.mean_ess = mean(ess_acc);
end
end

function [logp, grad_x, x0_hat, eps_hat] = eval_twist_and_grad( ...
    acc_mix, acc_joint, params, x_t, t_idx, sched, dilations, A_bank, log_w_q, Y_rep, sig_y2, mode, q_idx, useGPU)
% Compute log twisting potential log p_tilde(y|x_t) and exact gradient d/dx_t via accelerated dlfeval.
x_dl = dlarray(x_t);
B_tot = size(x_t, 2);
t_norm = repmat(single((t_idx - 1) / max(sched.T - 1, 1)), 1, B_tot);
if useGPU, t_norm = gpuArray(t_norm); end
sa = single(sched.sqrt_abar(t_idx));
s1 = single(sched.sqrt_one_minus_abar(t_idx));

if strcmp(mode, 'FK_JointQ_Diff')
    L = size(A_bank, 3);
    q_flat = q_idx(:)';
    q_mask = zeros(1, B_tot, L, 'single');
    for l = 1:L
        q_mask(1, q_flat == l, l) = 1.0;
    end
    if useGPU, q_mask = gpuArray(q_mask); end
    [logp_dl, grad_dl, x0_dl, eps_dl] = dlfeval(acc_joint, ...
        x_dl, params, t_norm, sa, s1, dilations, A_bank, q_mask, Y_rep, single(sig_y2), useGPU);
else
    [logp_dl, grad_dl, x0_dl, eps_dl] = dlfeval(acc_mix, ...
        x_dl, params, t_norm, sa, s1, dilations, A_bank, log_w_q, Y_rep, single(sig_y2), useGPU);
end

logp = extractdata(logp_dl);
grad_x = extractdata(grad_dl);
x0_hat = extractdata(x0_dl);
eps_hat = extractdata(eps_dl);
end

function [logp_vec, grad_x, x0_hat, eps_hat] = twist_potential_mix( ...
    x_t, params, t_norm, sa, s1, dilations, A_bank, log_w_q, Y_rep, sig_y2, useGPU)
eps_hat = diff_eps(params, x_t, t_norm, dilations, useGPU);
x0_raw = (x_t - s1 * eps_hat) / max(sa, single(1e-4));
x0_hat = 8.0 * tanh(x0_raw / 8.0);

% Single batched cuBLAS pagemtimes across all L quadrature operators (zero MATLAB loop!)
L = size(A_bank, 3);
B_tot = size(x_t, 2);
res_all = pagemtimes(A_bank, x0_hat) - Y_rep; % N x B_tot x L
lw3 = reshape(log_w_q, 1, 1, L);
ll_all = lw3 - 0.5 * sum(res_all.^2, 1) / sig_y2; % 1 x B_tot x L
if L == 1
    logp_vec = reshape(ll_all, 1, B_tot);
else
    mx = max(ll_all, [], 3);
    logp_vec = reshape(mx + log(sum(exp(ll_all - mx), 3)), 1, B_tot);
end
total_pot = sum(logp_vec, 'all');
grad_x = dlgradient(total_pot, x_t);
end

function [logp_vec, grad_x, x0_hat, eps_hat] = twist_potential_joint( ...
    x_t, params, t_norm, sa, s1, dilations, A_bank, q_mask, Y_rep, sig_y2, useGPU)
eps_hat = diff_eps(params, x_t, t_norm, dilations, useGPU);
x0_raw = (x_t - s1 * eps_hat) / max(sa, single(1e-4));
x0_hat = 8.0 * tanh(x0_raw / 8.0);

B_tot = size(x_t, 2);
res_all = pagemtimes(A_bank, x0_hat) - Y_rep; % N x B_tot x L
sq_all = -0.5 * sum(res_all.^2, 1) / sig_y2;  % 1 x B_tot x L
logp_vec = reshape(sum(q_mask .* sq_all, 3), 1, B_tot);
total_pot = sum(logp_vec, 'all');
grad_x = dlgradient(total_pot, x_t);
end

function logp_vec = eval_exact_terminal_loglik(x0, A_bank, log_w_q, Y_rep, sig_n2, mode, q_idx)
L = size(A_bank, 3);
B_tot = size(x0, 2);
res_all = pagemtimes(A_bank, x0) - Y_rep; % N x B_tot x L
sq_all = -0.5 * sum(res_all.^2, 1) / single(sig_n2); % 1 x B_tot x L
if strcmp(mode, 'FK_JointQ_Diff')
    q_flat = q_idx(:)';
    logp_vec = zeros(1, B_tot, 'like', x0);
    for l = 1:L
        mask = (q_flat == l);
        if any(mask)
            logp_vec(mask) = reshape(sq_all(1, mask, l), 1, []);
        end
    end
elseif L == 1
    logp_vec = reshape(sq_all, 1, B_tot);
else
    ll_all = reshape(log_w_q, 1, 1, L) + sq_all;
    mx = max(ll_all, [], 3);
    logp_vec = reshape(mx + log(sum(exp(ll_all - mx), 3)), 1, B_tot);
end
end

function lse = logsumexp_col(M)
mx = max(M, [], 1);
lse = mx + log(sum(exp(M - mx), 1));
end

function anc = systematic_resample(w)
K = numel(w);
cdf = cumsum(w(:));
cdf(end) = 1.0;
u = (rand() + (0:K-1)') / K;
anc = zeros(K, 1);
j = 1;
for i = 1:K
    while j < K && u(i) > cdf(j)
        j = j + 1;
    end
    anc(i) = j;
end
end

%% =========================================================================
%  5. Full Zero-Omission Metrics (Iron Rules #1 & #3)
% =========================================================================
function m = eval_metrics(X_true, X_hat, X_std, dt, runtime_s, extra)
[N, B] = size(X_true);
t = (0:N-1)' * dt;
deep = t > 0.6;

% Pooled SNR (matching ei_qcomp_net.m:376) + per-trace mean/SE
m.snr_all  = 10 * log10(sum(X_true(:).^2) / max(sum((X_true(:) - X_hat(:)).^2), 1e-30));
m.snr_deep = 10 * log10(sum(X_true(deep, :).^2, 'all') / max(sum((X_true(deep, :) - X_hat(deep, :)).^2, 'all'), 1e-30));

per_tr_snr = zeros(1, B);
corr_l0 = zeros(1, B);
corr_best = zeros(1, B);
best_lag_ms = zeros(1, B);
max_lag = 5; % +-20 ms wrap-free sliding correlation
for j = 1:B
    xt = X_true(:, j);
    xh = X_hat(:, j);
    per_tr_snr(j) = 10 * log10(sum(xt.^2) / max(sum((xt - xh).^2), 1e-30));
    denom0 = sqrt(sum(xt.^2) * sum(xh.^2));
    corr_l0(j) = sum(xt .* xh) / max(denom0, 1e-30);
    best_c = -inf;
    best_l = 0;
    for lag = -max_lag:max_lag
        if lag >= 0
            a = xt(1+lag:end);
            b = xh(1:end-lag);
        else
            a = xt(1:end+lag);
            b = xh(1-lag:end);
        end
        c = sum(a .* b) / max(sqrt(sum(a.^2) * sum(b.^2)), 1e-30);
        if c > best_c
            best_c = c;
            best_l = lag;
        end
    end
    corr_best(j) = best_c;
    best_lag_ms(j) = best_l * dt * 1000.0;
end
m.snr_trace_mean = mean(per_tr_snr);
m.snr_trace_se   = std(per_tr_snr) / sqrt(max(B, 1));
m.corr_l0        = mean(corr_l0);
m.corr_best_lag  = mean(corr_best);
m.best_lag_ms    = mean(best_lag_ms);

% Deep-window spectral ratios: [45, 75] Hz hallucination band + [40, 70] Hz ei_qcomp band
nd = nnz(deep);
fz = (0:floor(nd/2))' / (nd * dt);
Ft = fft(X_true(deep, :), nd, 1); Ft = Ft(1:floor(nd/2)+1, :);
Fh = fft(X_hat(deep, :),  nd, 1); Fh = Fh(1:floor(nd/2)+1, :);

b45 = (fz >= 45.0) & (fz <= 75.0);
m.hf_ratio_45_75 = sum(abs(Fh(b45, :)).^2, 'all') / max(sum(abs(Ft(b45, :)).^2, 'all'), 1e-30);
b40 = (fz >= 40.0) & (fz <= 70.0);
m.hf_ratio_40_70 = sum(abs(Fh(b40, :)).^2, 'all') / max(sum(abs(Ft(b40, :)).^2, 'all'), 1e-30);
m.snr_hf_40_70   = 10 * log10(sum(abs(Ft(b40, :)).^2, 'all') / max(sum(abs(Ft(b40, :) - Fh(b40, :)).^2, 'all'), 1e-30));

% Empirical 90% credible interval coverage (only meaningful when X_std > 0)
if ~isempty(X_std) && any(X_std(:) > 0)
    err = abs(X_true - X_hat);
    m.ci90_cov = mean(err(:) <= 1.6448536 * X_std(:));
    m.mean_post_std = mean(X_std(:));
else
    m.ci90_cov = NaN;
    m.mean_post_std = NaN;
end
m.runtime_s = runtime_s;
if nargin >= 6 && isstruct(extra)
    fns = fieldnames(extra);
    for k = 1:numel(fns)
        m.(fns{k}) = extra.(fns{k});
    end
end
end
