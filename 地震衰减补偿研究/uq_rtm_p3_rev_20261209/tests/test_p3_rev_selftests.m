function test_p3_rev_selftests()
% Unit self-tests RT1-RT6 for uq_rtm_p3_rev_20261209 (must ALL pass before freezing PRE_RUN_HASHES.txt).
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
U    = p3_rev_utils();
tests = {};

% RT1: Strict masked box_pow has exact ZERO cross-boundary leakage
rng(1, 'twister');
nz = 40; nx = 60;
v = randn(nz, nx);
m_te = false(nz, nx); m_te(:, 21:30) = true;
m_tr = ~m_te;
y_te_1 = U.box_pow_masked(v(:), nz, nx, 11, m_te);
v_pert = v; v_pert(m_tr) = v_pert(m_tr) + 1e6;
y_te_2 = U.box_pow_masked(v_pert(:), nz, nx, 11, m_te);
err_tr2te = max(abs(y_te_1(m_te(:)) - y_te_2(m_te(:))));
y_tr_1 = U.box_pow_masked(v(:), nz, nx, 11, m_tr);
v_pert2 = v; v_pert2(m_te) = v_pert2(m_te) + 1e6;
y_tr_2 = U.box_pow_masked(v_pert2(:), nz, nx, 11, m_tr);
err_te2tr = max(abs(y_tr_1(m_tr(:)) - y_tr_2(m_tr(:))));
tests{end+1} = struct('name','RT1_MaskedBoxPow_ZeroCrossBoundaryLeak', ...
    'pass', (err_tr2te == 0.0 && err_te2tr == 0.0), ...
    'detail', sprintf('err_tr2te=%.2e err_te2tr=%.2e', err_tr2te, err_te2tr));

% RT2: Unclamped 1/Q exact recovery & ID-Rule v1.0 logic across all 4 gate failure conditions
f = (10:0.25:34)'; dt = 0.01; q0 = 100.0; K = pi * dt * q0;
eta_cases = [-0.004, 0.0, 0.001, 0.010, 0.050];
max_err_eta = 0.0;
for et = eta_cases
    s = exp(-K * et * f);
    est = U.unclamped_invq_ols_huber(f, s, dt, q0, [10, 34], [30, 600]);
    max_err_eta = max(max_err_eta, abs(est.eta_ols - et));
end
e_good = U.unclamped_invq_ols_huber(f, exp(-K * 0.010 * f), dt, q0, [10, 34], [30, 600]);
d_good = U.eval_id_rule(e_good, 0.010 + 0.0002 * [-1 1 -1 1 -1 1 -1 1]);
d_zero = U.eval_id_rule(e_good, 0.002 + 0.004  * [-1 1 -1 1 -1 1 -1 1]);
e_neg  = U.unclamped_invq_ols_huber(f, exp(-K * (-0.003) * f), dt, q0, [10, 34], [30, 600]);
d_neg  = U.eval_id_rule(e_neg, -0.003 + 0.0001 * [-1 1 -1 1 -1 1 -1 1]);
e_bnd  = U.unclamped_invq_ols_huber(f, exp(-K * 0.001 * f), dt, q0, [10, 34], [30, 600]);
d_bnd  = U.eval_id_rule(e_bnd, 0.001 + 0.00001 * [-1 1 -1 1 -1 1 -1 1]);
rt2_ok = (max_err_eta < 1e-14) && d_good.identifiable_v1 && (~d_zero.identifiable_v1) && ...
         (~d_neg.identifiable_v1) && isinf(d_neg.Q_use_v1) && (~d_bnd.identifiable_v1) && isinf(d_bnd.Q_use_v1);
tests{end+1} = struct('name','RT2_UnclampedInvQ_And_IDRule_v1', 'pass', rt2_ok, ...
    'detail', sprintf('max_eta_err=%.2e good=%d zeroCI=%d neg=%d bnd=%d', max_err_eta, d_good.identifiable_v1, d_zero.identifiable_v1, d_neg.identifiable_v1, d_bnd.identifiable_v1));

% RT3: uq_tab_rel alpha-invariance at sig=0 and lognormal mean shift verification
xg = linspace(0, 0.05, 101);
T00 = core.uq_tab_rel(20.0, xg, 0.0, 0.00, 25.0, false);
T05 = core.uq_tab_rel(20.0, xg, 0.0, 0.50, 25.0, false);
da = max(abs(T00.A - T05.A));
sig = 0.447;
n = 41; b = sqrt(1:n-1); [V, D] = eig(diag(b,1) + diag(b,-1)); e = diag(D); w = V(1,:)'.^2;
m_med = sum(w .* exp(sig * e));
m_mu  = sum(w .* exp(sig * e - 0.5 * sig^2));
rt3_ok = (da == 0.0) && (abs(m_med - exp(0.5*sig^2)) < 1e-12) && (abs(m_mu - 1.0) < 1e-12);
tests{end+1} = struct('name','RT3_AlphaDegeneracyAtSig0_And_LognormMean', 'pass', rt3_ok, ...
    'detail', sprintf('max_dA=%.2e E_med=%.6f E_mu=%.6f', da, m_med, m_mu));

% RT4: Newey-West HAC reduces exactly to White HC1 at L=0 and inflates under AR(0.75) autocorrelation
rng(42, 'twister');
x = (1:120)'; ar = zeros(120, 1);
for i = 2:120, ar(i) = 0.75 * ar(i-1) + randn(); end
y4 = 0.01*x + ar;
[nw0, ols0] = U.newey_west_slope_se(x, y4, 0);
[nw6, ~]    = U.newey_west_slope_se(x, y4, 6);
xc = x - mean(x); b4 = (xc' * (y4 - mean(y4))) / (xc' * xc); e4 = y4 - mean(y4) - b4 * xc;
hc1 = sqrt((120 / 118) * sum((xc .* e4).^2)) / (xc' * xc);
rt4_ok = (abs(nw0 - hc1) / hc1 < 1e-14) && (nw6 > 1.3 * ols0);
tests{end+1} = struct('name','RT4_NeweyWest_HC1Parity_And_ARInflation', 'pass', rt4_ok, ...
    'detail', sprintf('rel_diff_HC1_L0=%.2e ratio_L6_over_OLS=%.3f', abs(nw0-hc1)/hc1, nw6/ols0));

% RT5: Moving-block bootstrap deterministic reproducibility & widening under serial correlation
rng(7, 'twister');
u = conv(randn(120, 1), ones(6,1)/sqrt(6), 'valid');
v1 = u + 0.5 * conv(randn(120, 1), ones(6,1)/sqrt(6), 'valid');
v2 = u + 0.8 * conv(randn(120, 1), ones(6,1)/sqrt(6), 'valid');
c1a = U.mbb_paired_cc_ci(v1, v2, u, 6, 800, 99);
c1b = U.mbb_paired_cc_ci(v1, v2, u, 6, 800, 99);
ciid = U.mbb_paired_cc_ci(v1, v2, u, 1, 800, 99);
rt5_ok = (c1a.se == c1b.se) && (c1a.ci95(1) == c1b.ci95(1)) && (c1a.se > ciid.se);
tests{end+1} = struct('name','RT5_MBB_Reproducible_And_AutocorrWidening', 'pass', rt5_ok, ...
    'detail', sprintf('se_blk6=%.4f se_iid=%.4f', c1a.se, ciid.se));

% RT6: Horizon depth error exact sub-sample recovery
z = (0:8:800)'; dz = 8.0;
rb = exp(-0.5 * ((z - 240)/18).^2) - exp(-0.5 * ((z - 520)/18).^2);
tr_sh = exp(-0.5 * ((z - 252)/18).^2) - exp(-0.5 * ((z - 532)/18).^2); % +12 m shift
pk = U.pick_top_peaks(rb, 2, 5);
hd = U.horizon_depth_errors(tr_sh, rb, dz, pk, 40.0);
rt6_ok = (numel(pk) == 2) && (max(abs(hd.dz_m - 12.0)) < 0.8);
tests{end+1} = struct('name','RT6_HorizonDepthError_SubsampleRecovery', 'pass', rt6_ok, ...
    'detail', sprintf('dz=[%.2f, %.2f] m (want +12.0)', hd.dz_m(1), hd.dz_m(2)));

n_pass = sum(cellfun(@(t) t.pass, tests));
n_tot  = numel(tests);
res = struct('n_total', n_tot, 'n_pass', n_pass, 'n_failed', n_tot - n_pass, 'all_pass', (n_pass == n_tot), 'tests', {tests});
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
U.write_json_atomic(fullfile(res_dir, 'rev_selftests.json'), res);
for i = 1:n_tot
    fprintf('  [%s] %s: %s\n', string(ternary(tests{i}.pass,'PASS','FAIL')), tests{i}.name, tests{i}.detail);
end
assert(res.all_pass, 'One or more P3-Rev unit self-tests FAILED.');
fprintf('=== ALL %d/%d P3-REV SELFTESTS PASSED ===\n', n_pass, n_tot);
end

function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end
