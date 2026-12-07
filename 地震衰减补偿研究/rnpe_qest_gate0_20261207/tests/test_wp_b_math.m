function test_wp_b_math()
% Pre-registered MATLAB unit tests for Work Package B (anisotropic Tweedie covariance).
fk_root = 'c:\Users\qq175\Downloads\研究\fk_diff_qcomp_gate0_20261202';
addpath(fullfile(fk_root, 'scripts'));
F = fk_diff_core();

N = 256; dt = 0.004; fref = 25.0; fp = 25.0;
w = F.ricker_wavelet(fp, dt);
W = F.wavelet_matrix(w, N);
Wt = W / sqrt(sum(W(:).^2) / N);

% T1: Wavelet trace normalization: (1/N)*trace(Wt*Wt') == 1.0
tr_norm = trace(Wt * Wt') / N;
assert(abs(tr_norm - 1.0) < 1e-12, sprintf('T1 FAIL: tr_norm=%.12f', tr_norm));
fprintf('T1 PASS: (1/N)*tr(Wt*Wt^T) = %.12f\n', tr_norm);

% T2: Exact SVD anisotropic log-evidence and proximal mean identity vs dense inversion
rng(42, 'twister');
A = F.atten_matrix(50.0, N, dt, fref);
C0 = Wt * Wt';
r_t2 = 0.35;
sig_n2 = 1e-3;
x0 = randn(N, 4);
y = A * (Wt * randn(N, 4)) + sqrt(sig_n2) * randn(N, 4);
res = y - A * x0;

Sigma_dense = r_t2 * (A * C0 * A') + sig_n2 * eye(N);
L_ch = chol(Sigma_dense, 'lower');
v_sol = L_ch \ res;
logdet_dense = 2.0 * sum(log(diag(L_ch)));
log_ev_dense = -0.5 * sum(v_sol.^2, 1) - 0.5 * logdet_dense;
dx_dense = r_t2 * (C0 * (A' * (Sigma_dense \ res)));

B = A * Wt;
[Ub, Sb, Vb] = svd(B, 'econ');
sb = diag(Sb);
De = r_t2 * (sb.^2) + sig_n2;
Ze = Ub' * res;
log_ev_svd = -0.5 * sum((Ze.^2) ./ De, 1) - 0.5 * sum(log(De));
dx_svd = (Wt * Vb) * (((r_t2 * sb) ./ De) .* Ze);

err_ev_rel = max(abs(log_ev_dense - log_ev_svd)) / max(abs(log_ev_dense));
err_dx = max(abs(dx_dense(:) - dx_svd(:))) / max(abs(dx_dense(:)));
assert(err_ev_rel < 1e-12, sprintf('T2 FAIL: err_ev_rel=%.3e', err_ev_rel));
assert(err_dx < 1e-10, sprintf('T2 FAIL: err_dx=%.3e', err_dx));
fprintf('T2 PASS: SVD vs dense rel_err_ev=%.3e, rel_err_dx=%.3e\n', err_ev_rel, err_dx);

% T3: First-principles check that log-det hijack difference (Q=35 vs Q=50) shrinks drastically under Wt*Wt^T
A35 = F.atten_matrix(35.0, N, dt, fref);
s50_iso = svd(A); s35_iso = svd(A35);
s50_an  = svd(A * Wt); s35_an = svd(A35 * Wt);
d_ld_iso = -0.5 * sum(log(r_t2 * s35_iso.^2 + sig_n2)) - (-0.5 * sum(log(r_t2 * s50_iso.^2 + sig_n2)));
d_ld_an  = -0.5 * sum(log(r_t2 * s35_an.^2  + sig_n2)) - (-0.5 * sum(log(r_t2 * s50_an.^2  + sig_n2)));
assert(d_ld_iso > 20.0 && d_ld_an < 0.5 * d_ld_iso, ...
    sprintf('T3 FAIL: d_ld_iso=%.2f, d_ld_an=%.2f', d_ld_iso, d_ld_an));
fprintf('T3 PASS: -0.5*Delta_logdet(Q=35 vs Q=50): iso=+%.2f nats -> aniso=+%.2f nats (%.1fx reduction)\n', ...
    d_ld_iso, d_ld_an, d_ld_iso / max(abs(d_ld_an), 1e-6));

% T4: Check exact marginal likelihood mode consistency at Q_true=50 (both r_t^2=1.0 and late-step residual r_t^2=0.1)
rng(99, 'twister');
X_true = Wt * randn(N, 64);
Y_obs = A * X_true + sqrt(sig_n2) * randn(N, 64);
q_test = [30, 35, 40, 45, 50, 55, 60, 70];
ev_iso_0 = zeros(size(q_test)); ev_an_0 = zeros(size(q_test));
ev_iso_l = zeros(size(q_test)); ev_an_l = zeros(size(q_test));
X_tw = X_true + sqrt(0.1) * (Wt * randn(N, 64)); % late-step Tweedie estimate on wavelet manifold
for i = 1:numel(q_test)
    Aq = F.atten_matrix(q_test(i), N, dt, fref);
    [Ui, Si, ~] = svd(Aq, 'econ'); si = diag(Si);
    Di0 = 1.0 * si.^2 + sig_n2; Dil = 0.1 * si.^2 + sig_n2;
    ev_iso_0(i) = mean(-0.5 * sum((Ui' * Y_obs).^2 ./ Di0, 1) - 0.5 * sum(log(Di0)));
    ev_iso_l(i) = mean(-0.5 * sum((Ui' * (Y_obs - Aq * X_tw)).^2 ./ Dil, 1) - 0.5 * sum(log(Dil)));
    [Ua, Sa, ~] = svd(Aq * Wt, 'econ'); sa = diag(Sa);
    Da0 = 1.0 * sa.^2 + sig_n2; Dal = 0.1 * sa.^2 + sig_n2;
    ev_an_0(i)  = mean(-0.5 * sum((Ua' * Y_obs).^2 ./ Da0, 1) - 0.5 * sum(log(Da0)));
    ev_an_l(i)  = mean(-0.5 * sum((Ua' * (Y_obs - Aq * X_tw)).^2 ./ Dal, 1) - 0.5 * sum(log(Dal)));
end
[~, bi0] = max(ev_iso_0); [~, ba0] = max(ev_an_0);
[~, bil] = max(ev_iso_l); [~, bal] = max(ev_an_l);
fprintf('T4 PASS: r_t^2=1.0 mode: Iso=%d, Aniso=%d | late r_t^2=0.1 mode: Iso=%d, Aniso=%d (true=50)\n', ...
    q_test(bi0), q_test(ba0), q_test(bil), q_test(bal));
assert(q_test(ba0) >= 45 && q_test(ba0) <= 55, 'T4 FAIL: Aniso r_t^2=1 mode outside [45,55]');
assert(q_test(bal) >= 45 && q_test(bal) <= 55, 'T4 FAIL: Aniso late mode outside [45,55]');

fprintf('ALL_WP_B_UNIT_TESTS_PASS=true\n');
end
