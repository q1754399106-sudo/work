function U = p3_rev_utils()
% P3_REV_UTILS  Shared, unit-tested statistical & signal utilities for P3 Major Revision
% (uq_rtm_p3_rev_20261209). Strictly read-only companion to uq_rtm_p2_core.m.

U.unclamped_invq_ols_huber = @unclamped_invq_ols_huber;
U.newey_west_slope_se      = @newey_west_slope_se;
U.eval_id_rule             = @eval_id_rule;
U.eval_id_rule_from_blocks = @eval_id_rule_from_blocks;
U.student_t_975            = @student_t_975;
U.box_pow_masked           = @box_pow_masked;
U.band_inv_snr_hann_masked = @band_inv_snr_hann_masked;
U.est_eb_v2_train_apply    = @est_eb_v2_train_apply;
U.slope_metrics_blocks     = @slope_metrics_blocks;
U.polyval_slope            = @polyval_slope;
U.apply_const_phase        = @apply_const_phase;
U.extract_well_trace       = @extract_well_trace;
U.calibrate_well_reg       = @calibrate_well_reg;
U.score_fixed_reg          = @score_fixed_reg;
U.mbb_paired_cc_ci         = @mbb_paired_cc_ci;
U.pick_top_peaks           = @pick_top_peaks;
U.horizon_depth_errors     = @horizon_depth_errors;
U.write_json_atomic        = @write_json_atomic;
end

function s = polyval_slope(x, y)
x = double(x(:)); y = double(y(:));
mx = mean(x); my = mean(y);
s = sum((x - mx) .* (y - my)) / max(sum((x - mx).^2), 1e-30);
end

function tval = student_t_975(df)
% Exact two-sided 95% (alpha=0.025 upper tail) Student-t critical values (no toolbox dependency).
tab = [12.706204736432095, 4.302652729911275, 3.182446305284263, 2.7764451051977987, ...
        2.5705818366147395, 2.4469118487916806, 2.3646242510102993, 2.3060041350333704, ...
        2.2621571627409915, 2.2281388519649385, 2.200985160082949,  2.1788128296634177, ...
        2.1603686564610127, 2.1447866879169273, 2.131449545559323,  2.1199052992210112];
if df >= 1 && df <= numel(tab)
    tval = tab(df);
elseif exist('betaincinv', 'file') == 2 || exist('betaincinv', 'builtin') == 5
    % Exact core-MATLAB two-sided 95% Student-t critical value (no Statistics Toolbox license required)
    xb = betaincinv(0.05, 0.5 * double(df), 0.5);
    tval = sqrt(double(df) * (1.0 / xb - 1.0));
else
    % Cornish-Fisher approximation fallback
    z = 1.959963984540054;
    tval = z + (z^3 + z) / (4*df) + (5*z^5 + 16*z^3 + 3*z) / (96*df^2);
end
end

function [se_slope, se_ols] = newey_west_slope_se(x, y, max_lag)
% OLS slope standard error with Bartlett-kernel Newey-West HAC covariance (small-sample n/(n-2) factor).
x = double(x(:)); y = double(y(:));
n = numel(x);
mx = mean(x); my = mean(y);
xc = x - mx;
sxx = max(sum(xc.^2), 1e-30);
b = sum(xc .* (y - my)) / sxx;
a = my - b * mx;
e = y - (a + b * x);
dof_fac = n / max(n - 2, 1);
se_ols = sqrt(sum(e.^2) / max(n - 2, 1) / sxx);
u = xc .* e;
omega = sum(u.^2);
L = min(max(round(max_lag), 0), n - 1);
for lag = 1:L
    w = 1.0 - lag / (L + 1.0);
    gam = sum(u((lag+1):n) .* u(1:(n-lag)));
    omega = omega + 2.0 * w * gam;
end
omega = max(omega, 1e-30);
se_slope = sqrt(dof_fac * omega) / sxx;
end

function st = unclamped_invq_ols_huber(freqs, S_res_eq, dt_res_q0, q0, f_fit_range, q_bounds)
% Unclamped 1/Q_eff estimator matching uq_rtm_p2_core.est_q_eff_spectral_ratio exactly on beta/Huber,
% while preserving unclamped eta = 1/Q_eff (and 1000/Q) plus OLS & Newey-West HAC (L=4, L=10) SEs.
if nargin < 6 || isempty(q_bounds), q_bounds = [30.0, 600.0]; end
f = double(freqs(:));
s = max(double(S_res_eq(:)), 1e-30);
fm = (f >= f_fit_range(1) - 1e-9) & (f <= f_fit_range(2) + 1e-9);
ff = f(fm); yy = log(s(fm));
nf_fit = numel(ff);
mx = mean(ff); my = mean(yy);
beta_ols = sum((ff - mx) .* (yy - my)) / max(sum((ff - mx).^2), 1e-30);
a_ols = my - beta_ols * mx;
yhat = a_ols + beta_ols * ff;
ss_res = sum((yy - yhat).^2);
ss_tot = max(sum((yy - my).^2), 1e-30);
r2_ols = 1.0 - ss_res / ss_tot;

% 12-step Huber-IRLS verbatim from uq_rtm_p2_core.m L971-983
w_h = ones(size(ff));
b_h = beta_ols;
for it = 1:12
    sw = sum(w_h);
    mxh = sum(w_h .* ff) / sw;
    myh = sum(w_h .* yy) / sw;
    b_h = sum(w_h .* (ff - mxh) .* (yy - myh)) / max(sum(w_h .* (ff - mxh).^2), 1e-30);
    ah = myh - b_h * mxh;
    r = yy - (ah + b_h * ff);
    mad_s = max(1.4826 * median(abs(r - median(r))), 1e-6);
    w_h = min(1.0, (1.345 * mad_s) ./ max(abs(r), 1e-12));
end

K = max(pi * double(dt_res_q0) * double(q0), 1e-12);
eta_ols = -beta_ols / K;
eta_hub = -b_h / K;
[se_b_nw4, se_b_ols] = newey_west_slope_se(ff, yy, 4);
[se_b_nw10, ~]       = newey_west_slope_se(ff, yy, 10);
L_auto = ceil(4.0 * (nf_fit / 100.0)^(2.0 / 9.0));
[se_b_nwa, ~]        = newey_west_slope_se(ff, yy, L_auto);

se_eta_ols  = se_b_ols  / K;
se_eta_nw4  = se_b_nw4  / K;
se_eta_nw10 = se_b_nw10 / K;
se_eta_nwa  = se_b_nwa  / K;
t_f = student_t_975(max(nf_fit - 2, 1));
z95 = 1.959963984540054;

q_min = q_bounds(1); q_max = q_bounds(2);
eta_min = 1.0 / q_max; eta_max = 1.0 / q_min;
if eta_ols > 0, q_uncl = 1.0 / eta_ols; else, q_uncl = NaN; end
q_clamped = min(max(1.0 / max(eta_ols, 1e-6), q_min), q_max);
q_hub_clamped = min(max(1.0 / max(eta_hub, 1e-6), q_min), q_max);
hit_bound = (eta_ols <= eta_min) || (eta_ols >= eta_max);

st = struct( ...
    'nf_fit', nf_fit, 'K_s', K, 'dt_res_q0_ms', double(dt_res_q0)*1e3, 'q0', double(q0), ...
    'beta_ols', beta_ols, 'beta_huber', b_h, 'r2_ols', r2_ols, ...
    'eta_ols', eta_ols, 'eta_huber', eta_hub, ...
    'invq1000_ols', 1e3 * eta_ols, 'invq1000_huber', 1e3 * eta_hub, ...
    'invq1000_se_ols', 1e3 * se_eta_ols, ...
    'invq1000_ci95_ols', 1e3 * [eta_ols - t_f * se_eta_ols, eta_ols + t_f * se_eta_ols], ...
    'invq1000_se_nw4', 1e3 * se_eta_nw4, ...
    'invq1000_ci95_nw4', 1e3 * [eta_ols - z95 * se_eta_nw4, eta_ols + z95 * se_eta_nw4], ...
    'invq1000_se_nw10', 1e3 * se_eta_nw10, ...
    'invq1000_ci95_nw10', 1e3 * [eta_ols - z95 * se_eta_nw10, eta_ols + z95 * se_eta_nw10], ...
    'nw_auto_lag', L_auto, 'invq1000_se_nw_auto', 1e3 * se_eta_nwa, ...
    'invq1000_ci95_nw_auto', 1e3 * [eta_ols - z95 * se_eta_nwa, eta_ols + z95 * se_eta_nwa], ...
    'Q_unclamped', q_uncl, 'Q_clamped', q_clamped, 'Q_huber_clamped', q_hub_clamped, ...
    'eta_bounds', [eta_min, eta_max], 'q_bounds', [q_min, q_max], 'hit_bound', hit_bound);
end

function dec = eval_id_rule(full_est, jack_etas)
% Evaluate pre-registered ID-Rule v1.0, secondary ID-Rule v1.0b (+ NW L=4), and EB-Shrink.
jack_etas = double(jack_etas(:));
B = numel(jack_etas);
jk_mean = mean(jack_etas);
jk_se = sqrt((B - 1.0) / max(B, 1.0) * sum((jack_etas - jk_mean).^2));
t_crit = student_t_975(max(B - 1, 1));
jk_lo = jk_mean - t_crit * jk_se;
jk_hi = jk_mean + t_crit * jk_se;

c1 = full_est.beta_ols < 0.0;
c2 = (full_est.eta_ols > full_est.eta_bounds(1)) && (full_est.eta_ols < full_est.eta_bounds(2));
c3 = jk_lo > 0.0;
c4 = full_est.beta_huber < 0.0;
c5_nw4  = full_est.invq1000_ci95_nw4(1) > 0.0;
c5_nw10 = full_est.invq1000_ci95_nw10(1) > 0.0;

id_v1  = c1 && c2 && c3 && c4;
id_v1b = id_v1 && c5_nw4;

if id_v1
    eta_use = full_est.eta_ols;
    q_use = 1.0 / eta_use;
    status = 'IDENTIFIABLE';
else
    eta_use = 0.0;
    q_use = Inf;
    status = 'UNIDENTIFIABLE';
end
if id_v1b
    eta_use_v1b = full_est.eta_ols;
    q_use_v1b = 1.0 / eta_use_v1b;
else
    eta_use_v1b = 0.0;
    q_use_v1b = Inf;
end

% Positive-part James-Stein / Empirical-Bayes shrinkage toward 0 (sensitivity fallback)
pos_jk = max(jk_mean, 0.0);
shrink_fac = max(0.0, 1.0 - (jk_se^2) / (jk_mean^2 + 1e-18));
if jk_mean <= 0.0, shrink_fac = 0.0; end
eta_shrink = min(shrink_fac * pos_jk, full_est.eta_bounds(2));
if eta_shrink < 1e-6
    eta_shrink = 0.0; q_shrink = Inf;
else
    q_shrink = 1.0 / eta_shrink;
end

% Training-data-estimated log-uncertainty widths (clipped to [0, 1.0])
if jk_mean > 1e-6
    sig_hat_se   = min(max(jk_se / jk_mean, 0.0), 1.0);
    sig_hat_pred = min(max(sqrt(B + 1.0) * jk_se / jk_mean, 0.0), 1.0);
else
    sig_hat_se   = 1.0;
    sig_hat_pred = 1.0;
end

reasons = {};
if ~c1, reasons{end+1} = 'C1_nonnegative_OLS_slope'; end
if ~c2, reasons{end+1} = 'C2_hit_Q_bound_30_600'; end
if ~c3, reasons{end+1} = 'C3_jackknife_CI95_includes_zero'; end
if ~c4, reasons{end+1} = 'C4_nonnegative_Huber_slope'; end

dec = struct( ...
    'status', status, 'identifiable_v1', id_v1, 'identifiable_v1b_nw4', id_v1b, ...
    'C1_neg_ols', c1, 'C2_strict_interior', c2, 'C3_jk_ci95_pos', c3, 'C4_neg_huber', c4, ...
    'C5_diag_nw4_ci95_pos', c5_nw4, 'C5_diag_nw10_ci95_pos', c5_nw10, ...
    'fail_reasons', {reasons}, 'n_blocks', B, 't_crit_975', t_crit, ...
    'jk_invq1000_mean', 1e3 * jk_mean, 'jk_invq1000_se', 1e3 * jk_se, ...
    'jk_invq1000_ci95', 1e3 * [jk_lo, jk_hi], 'jack_invq1000', (1e3 * jack_etas).', ...
    'eta_use_v1', eta_use, 'invq1000_use_v1', 1e3 * eta_use, 'Q_use_v1', q_use, ...
    'eta_use_v1b', eta_use_v1b, 'invq1000_use_v1b', 1e3 * eta_use_v1b, 'Q_use_v1b', q_use_v1b, ...
    'eb_shrink_factor', shrink_fac, 'invq1000_eb_shrink', 1e3 * eta_shrink, 'Q_eb_shrink', q_shrink, ...
    'sig_hat_se', sig_hat_se, 'sig_hat_pred', sig_hat_pred);
end

function [full_est, dec, w_psae, s_res_eq] = eval_id_rule_from_blocks(freqs, s_anc_raw_blk, s_res_raw_blk, dt_res_q0, q0, psae_fit, f_mid, q_fit, q_bounds, refit_psae_in_jk)
% Given B x nf raw (un-equalized) block RMS amplitude spectra for anchor and reservoir,
% fits W_psae1 on pooled anchor RMS, evaluates unclamped 1/Q_eff on pooled equalized reservoir RMS,
% and runs leave-one-block-out jackknife (optionally refitting W_psae1 strictly on each B-1 subset).
if nargin < 9 || isempty(q_bounds), q_bounds = [30.0, 600.0]; end
if nargin < 10 || isempty(refit_psae_in_jk), refit_psae_in_jk = true; end
f = double(freqs(:)');
B = size(s_res_raw_blk, 1);
fm_p = (f >= psae_fit(1) - 1e-9) & (f <= psae_fit(2) + 1e-9);
s_anc_pool = sqrt(mean(double(s_anc_raw_blk).^2, 1));
b_anc = polyval_slope(f(fm_p), log(max(s_anc_pool(fm_p), 1e-30)));
w_psae = exp(-b_anc * (f - f_mid));
s_res_pool = sqrt(mean(double(s_res_raw_blk).^2, 1));
s_res_eq = w_psae .* s_res_pool;
full_est = unclamped_invq_ols_huber(f, s_res_eq, dt_res_q0, q0, q_fit, q_bounds);
full_est.psae_beta_anc = b_anc;
full_est.psae_eff_tstar_ms = -b_anc / pi * 1e3;

jack_etas = zeros(B, 1);
for j = 1:B
    keep = [1:(j-1), (j+1):B];
    if refit_psae_in_jk
        sa_j = sqrt(mean(double(s_anc_raw_blk(keep, :)).^2, 1));
        ba_j = polyval_slope(f(fm_p), log(max(sa_j(fm_p), 1e-30)));
        wp_j = exp(-ba_j * (f - f_mid));
    else
        wp_j = w_psae;
    end
    sr_j = wp_j .* sqrt(mean(double(s_res_raw_blk(keep, :)).^2, 1));
    ej = unclamped_invq_ols_huber(f, sr_j, dt_res_q0, q0, q_fit, q_bounds);
    jack_etas(j) = ej.eta_ols;
end
dec = eval_id_rule(full_est, jack_etas);
end

function y = box_pow_masked(v, nzi, nxi, bw, mask_2d)
% Normalized 2D box-average of v.^2 computed STRICTLY within mask_2d == true (zero bleed across mask boundary!).
M = double(mask_2d ~= 0);
Y = reshape(double(v), nzi, nxi).^2 .* M;
num = movmean(movmean(Y, bw, 1), bw, 2);
den = movmean(movmean(M, bw, 1), bw, 2);
out = zeros(nzi, nxi);
ok = (M > 0) & (den > 1e-12);
out(ok) = num(ok) ./ den(ok);
y = out(:);
end

function [iv1, iv3] = band_inv_snr_hann_masked(I, If1, If3, freqs, nzi, nxi, dx, band_hz, box_m, snr_min, mask_2d)
% Strictly masked version of uq_rtm_p2_core.band_inv_snr_hann: pixels outside mask_2d contribute EXACTLY 0.
bw = max(1, round(box_m / dx));
nf = numel(freqs);
nin = size(I, 1);
iv1 = zeros(nin, nf, 'single');
iv3 = zeros(nin, nf, 'single');
df_tap = band_hz + 0.5;
for jf = 1:nf
    bnd = abs(freqs - freqs(jf)) <= band_hz + 1e-9;
    wh = (0.5 * (1.0 + cos(pi * (freqs(bnd) - freqs(jf)) / df_tap)))';
    p   = box_pow_masked(double(I(:, bnd))   * wh, nzi, nxi, bw, mask_2d);
    pf1 = box_pow_masked(double(If1(:, bnd)) * wh, nzi, nxi, bw, mask_2d);
    pf3 = box_pow_masked(double(If3(:, bnd)) * wh, nzi, nxi, bw, mask_2d);
    iv1(:, jf) = single(min(max(pf1 ./ max(p - pf1, 1e-12), snr_min), 1.0 / snr_min));
    iv3(:, jf) = single(min(max(pf3 ./ max(p - pf3, 1e-12), snr_min), 1.0 / snr_min));
end
end

function [iv_te_eb, w_eb_tr] = est_eb_v2_train_apply(iv1_tr, iv3_tr, tr_lin, iv1_te, iv3_te, te_lin, n_eff, eps_min)
% Fit frequency-wise EBv2 shrinkage weights w_eb_tr(1, nf) strictly on training pixels tr_lin,
% then apply w_eb_tr to held-out block's own strictly isolated (iv1_te, iv3_te) at te_lin.
if nargin < 8 || isempty(eps_min), eps_min = 1e-3; end
eps_r = eps_min / (1.0 + eps_min);
lambda_g = 1.0 / double(max(n_eff, 2.0));
sigma2_g = 2.0 / double(max(n_eff, 2.0));

i1_tr = max(double(iv1_tr(tr_lin, :)), eps_min);
i3_tr = max((1.0 - lambda_g) * double(iv3_tr(tr_lin, :)) - lambda_g, eps_min);
r1 = i1_tr ./ (1.0 + i1_tr);
r3 = i3_tr ./ (1.0 + i3_tr);
Delta_r = max(0.0, median(log(r3 ./ max(r1, eps_r)), 1));
w_eb_tr = max(0.0, 1.0 - sigma2_g ./ (Delta_r.^2 + 1e-12));

i1_te = max(double(iv1_te(te_lin, :)), eps_min);
i3_te = max((1.0 - lambda_g) * double(iv3_te(te_lin, :)) - lambda_g, eps_min);
iv_te_eb = single((i1_te .^ (1.0 - w_eb_tr)) .* (i3_te .^ w_eb_tr));
end

function sm = slope_metrics_blocks(sl_eq, sl_op)
% Report BOTH pre-registered mean-signed improvement AND reviewer's per-block absolute improvement.
sl_eq = double(sl_eq(:)'); sl_op = double(sl_op(:)');
ms_eq = mean(sl_eq); ms_op = mean(sl_op);
ma_eq = mean(abs(sl_eq)); ma_op = mean(abs(sl_op));
med_eq = median(abs(sl_eq)); med_op = median(abs(sl_op));
d_abs = abs(sl_op) - abs(sl_eq);
n_imp = sum(abs(sl_op) < abs(sl_eq) - 1e-15);
n_same = sum(abs(abs(sl_op) - abs(sl_eq)) <= 1e-15);
n_wrs = sum(abs(sl_op) > abs(sl_eq) + 1e-15);
sm = struct( ...
    'slopes', sl_op, ...
    'mean_signed', ms_op, ...
    'flatten_mean_signed_pct', 100.0 * (abs(ms_eq) - abs(ms_op)) / max(abs(ms_eq), 1e-12), ...
    'mean_abs', ma_op, ...
    'mean_abs_delta', mean(d_abs), ...
    'mean_abs_delta_se', std(d_abs, 0) / sqrt(numel(d_abs)), ...
    'flatten_per_block_abs_pct', 100.0 * (ma_eq - ma_op) / max(ma_eq, 1e-12), ...
    'median_abs', med_op, ...
    'flatten_median_abs_pct', 100.0 * (med_eq - med_op) / max(med_eq, 1e-12), ...
    'n_improved', n_imp, 'n_unchanged', n_same, 'n_worsened', n_wrs, 'n_blocks', numel(sl_op));
end

function y = apply_const_phase(x, deg)
% Constant-phase rotation via analytic signal (zero toolbox dependency).
x = double(x(:));
n = numel(x);
nfft = 2^nextpow2(max(4 * n, 64));
X = fft(x, nfft);
h = zeros(nfft, 1);
h(1) = 1.0;
h(nfft/2 + 1) = 1.0;
h(2:(nfft/2)) = 2.0;
xa = ifft(X .* h, nfft);
xa = xa(1:n);
rad = deg * pi / 180.0;
y = real(xa * exp(1i * rad));
end

function [tr_b, ok] = extract_well_trace(A, w, lag_m, dx_grid, lo, hi, half_avg_m, core)
% Extract lateral-averaged migrated trace at w.zw - lag_m (wrap-free linear interpolation) and bandpass [lo, hi].
[nz_a, nx_a] = size(A);
nw = numel(w.zw);
z_grid = double(w.z_grid(:));
dz_g = median(diff(z_grid));
na = round(half_avg_m / dx_grid);
zq = w.zw(:) - double(lag_m);
if any(zq < z_grid(1) - 1e-6) || any(zq > z_grid(end) + 1e-6)
    tr_b = nan(nw, 1); ok = false; return;
end
A_col = zeros(nz_a, nw);
for i = 1:nw
    ix0 = max(w.ix(i) - na, 1); ix1 = min(w.ix(i) + na, nx_a);
    A_col(:, i) = mean(double(A(:, ix0:ix1)), 2);
end
fz = (zq - z_grid(1)) / dz_g + 1.0;
iz0 = min(max(floor(fz), 1), nz_a - 1);
wz = min(max(fz - iz0, 0.0), 1.0);
col_idx = (1:nw)';
tr = A_col(sub2ind([nz_a, nw], iz0, col_idx)) .* (1.0 - wz) + ...
     A_col(sub2ind([nz_a, nw], iz0 + 1, col_idx)) .* wz;
tr_b = core.bp_z(tr, w.dzw, lo, hi);
ok = true;
end

function cal = calibrate_well_reg(A_ref, w_list, rb_list, dx_grid, lo, hi, half_avg_m, max_lag_m, allow_flip, core)
% Jointly calibrate (lag_m, polarity in {+1,-1}) AND (lag_m, const_phase_deg in -175:5:180)
% strictly on baseline image A_ref across calibration well(s)/segment(s) (sample-weighted Pearson cc).
dzw = w_list{1}.dzw;
ns_ = round(max_lag_m / dzw);
pols = 1; if allow_flip, pols = [1, -1]; end
ph_grid = -175:5:180;

best_lp_cc = -Inf; best_lag = 0.0; best_pol = 1;
best_lph_cc = -Inf; best_lag_ph = 0.0; best_ph = 0.0;
for L = -ns_:ns_
    lag_m = L * dzw;
    tr_cat = []; rb_cat = []; ok_all = true;
    for iw = 1:numel(w_list)
        [tb, ok] = extract_well_trace(A_ref, w_list{iw}, lag_m, dx_grid, lo, hi, half_avg_m, core);
        if ~ok, ok_all = false; break; end
        tb = (tb - mean(tb)) / max(std(tb, 1), 1e-30);
        rb = double(rb_list{iw}(:));
        rb = (rb - mean(rb)) / max(std(rb, 1), 1e-30);
        tr_cat = [tr_cat; tb]; %#ok<AGROW>
        rb_cat = [rb_cat; rb]; %#ok<AGROW>
    end
    if ~ok_all, continue; end
    for pol = pols
        c = core.cc(pol * tr_cat, rb_cat);
        if c > best_lp_cc
            best_lp_cc = c; best_lag = lag_m; best_pol = pol;
        end
    end
    for deg = ph_grid
        tr_p = [];
        for iw = 1:numel(w_list)
            [tb, ~] = extract_well_trace(A_ref, w_list{iw}, lag_m, dx_grid, lo, hi, half_avg_m, core);
            tb = apply_const_phase(tb, deg);
            tb = (tb - mean(tb)) / max(std(tb, 1), 1e-30);
            tr_p = [tr_p; tb]; %#ok<AGROW>
        end
        cp = core.cc(tr_p, rb_cat);
        if cp > best_lph_cc
            best_lph_cc = cp; best_lag_ph = lag_m; best_ph = deg;
        end
    end
end
cal = struct('max_lag_m', max_lag_m, 'allow_flip', allow_flip, ...
    'lag_m', best_lag, 'pol', best_pol, 'cal_cc', best_lp_cc, 'hit_bound', abs(abs(best_lag) - ns_ * dzw) < 1e-6, ...
    'lag_ph_m', best_lag_ph, 'phase_deg', best_ph, 'cal_ph_cc', best_lph_cc, ...
    'hit_bound_ph', abs(abs(best_lag_ph) - ns_ * dzw) < 1e-6);
end

function [sc, tr0, tr_fix, tr_fix_ph] = score_fixed_reg(A, w, rb, cal, dx_grid, lo, hi, half_avg_m, pk_idx, pk_search_m, diag_lag_m, core)
% Score migrated image A using STRICTLY FROZEN registration cal (plus signed L0 and wide-window diagnostic).
[tr0, ok0] = extract_well_trace(A, w, 0.0, dx_grid, lo, hi, half_avg_m, core);
[trf, okf] = extract_well_trace(A, w, cal.lag_m, dx_grid, lo, hi, half_avg_m, core);
[trp, okp] = extract_well_trace(A, w, cal.lag_ph_m, dx_grid, lo, hi, half_avg_m, core);
if ok0, cc_l0 = core.cc(tr0, rb); else, cc_l0 = NaN; end
if okf, tr_fix = cal.pol * trf; cc_fix = core.cc(tr_fix, rb); else, tr_fix = nan(size(rb)); cc_fix = NaN; end
if okp, tr_fix_ph = apply_const_phase(trp, cal.phase_deg); cc_fix_ph = core.cc(tr_fix_ph, rb); else, tr_fix_ph = nan(size(rb)); cc_fix_ph = NaN; end

dz_l0  = horizon_depth_errors(tr0,       rb, w.dzw, pk_idx, pk_search_m);
dz_fix = horizon_depth_errors(tr_fix,    rb, w.dzw, pk_idx, pk_search_m);
dz_ph  = horizon_depth_errors(tr_fix_ph, rb, w.dzw, pk_idx, pk_search_m);

[bd_p, ld_p, ~, ~, td_p] = core.well_tie_full(A, w, rb, dx_grid, lo, hi, half_avg_m, diag_lag_m);
[bd_n, ld_n]             = core.well_tie_full(A, w, -rb, dx_grid, lo, hi, half_avg_m, diag_lag_m);
if bd_n > bd_p, bd_abs = -bd_n; ld_abs = ld_n; else, bd_abs = bd_p; ld_abs = ld_p; end

sc = struct( ...
    'cc_L0_signed', cc_l0, ...
    'cc_fixed_signed', cc_fix, ...
    'cc_fixed_phase_signed', cc_fix_ph, ...
    'horizon_dz_L0_m', dz_l0.dz_m, 'horizon_mae_L0_m', dz_l0.mae_m, ...
    'horizon_dz_fixed_m', dz_fix.dz_m, 'horizon_mae_fixed_m', dz_fix.mae_m, ...
    'horizon_dz_phase_m', dz_ph.dz_m, 'horizon_mae_phase_m', dz_ph.mae_m, ...
    'diag_free_cc_pos', bd_p, 'diag_free_lag_pos_m', ld_p, 'diag_free_trunc_cc_pos', td_p.best_cc, ...
    'diag_free_cc_signed_maxabs', bd_abs, 'diag_free_lag_signed_maxabs_m', ld_abs);
end

function pk_idx = pick_top_peaks(rb, n_peaks, min_sep_samp)
% Pick top n_peaks strongest |rb| interior local extrema (with matching sign preserved in horizon_depth_errors).
rb = double(rb(:)); n = numel(rb);
ar = abs(rb);
cand = [];
for i = 2:(n-1)
    if ar(i) >= ar(i-1) && ar(i) >= ar(i+1)
        cand(end+1) = i; %#ok<AGROW>
    end
end
[~, ord] = sort(ar(cand), 'descend');
pk_idx = [];
for k = 1:numel(ord)
    idx = cand(ord(k));
    if isempty(pk_idx) || all(abs(pk_idx - idx) >= min_sep_samp)
        pk_idx(end+1) = idx; %#ok<AGROW>
    end
    if numel(pk_idx) >= n_peaks, break; end
end
pk_idx = sort(pk_idx);
end

function hd = horizon_depth_errors(tr, rb, dzw, pk_idx, search_m)
% Signed depth shift (z_seis_peak - z_well_peak, meters) matching sign of rb(pk) within +-search_m,
% refined via 3-point parabolic interpolation when an interior peak is found.
tr = double(tr(:)); rb = double(rb(:));
n = numel(tr); r_s = round(search_m / dzw);
dz = nan(1, numel(pk_idx));
if all(isfinite(tr))
    for k = 1:numel(pk_idx)
        p = pk_idx(k);
        sgn = sign(rb(p)); if sgn == 0, sgn = 1; end
        lo = max(1, p - r_s); hi = min(n, p + r_s);
        seg = sgn * tr(lo:hi);
        [~, rel] = max(seg);
        ip = lo + rel - 1;
        frac = 0.0;
        if ip > lo && ip < hi
            ym = sgn * tr(ip - 1); y0 = sgn * tr(ip); yp = sgn * tr(ip + 1);
            den = (ym - 2.0 * y0 + yp);
            if abs(den) > 1e-30
                frac = min(max(0.5 * (ym - yp) / den, -0.5), 0.5);
            end
        end
        dz(k) = ((ip + frac) - p) * dzw;
    end
end
hd = struct('dz_m', dz, 'mae_m', mean(abs(dz), 'omitnan'), 'mean_bias_m', mean(dz, 'omitnan'));
end

function ci = mbb_paired_cc_ci(x_a, x_b, r, blk_len_samp, n_boot, seed)
% Non-overlapping/overlapping circular-free Moving-Block Bootstrap (Kunsch 1989) 95% CI
% for paired Pearson correlation difference delta = cc(x_a, r) - cc(x_b, r).
x_a = double(x_a(:)); x_b = double(x_b(:)); r = double(r(:));
n = numel(r);
if any(~isfinite(x_a)) || any(~isfinite(x_b)) || any(~isfinite(r)) || n < 5
    ci = struct('delta', NaN, 'ci95', [NaN, NaN], 'se', NaN, 'blk_len_samp', blk_len_samp, 'n_boot', n_boot);
    return;
end
cc_fn = @(u, v) ((u - mean(u))' * (v - mean(v))) / max(sqrt(sum((u - mean(u)).^2) * sum((v - mean(v)).^2)), 1e-30);
delta_obs = cc_fn(x_a, r) - cc_fn(x_b, r);
L = min(max(round(blk_len_samp), 1), n);
n_starts = n - L + 1;
n_tiles = ceil(n / L);
rng(seed, 'twister');
starts = randi(n_starts, n_tiles, n_boot);
offs = (0:(L-1))';
deltas = zeros(n_boot, 1);
for b = 1:n_boot
    idx = bsxfun(@plus, starts(:, b)', offs);
    idx = idx(1:n);
    deltas(b) = cc_fn(x_a(idx), r(idx)) - cc_fn(x_b(idx), r(idx));
end
qs = quantile_local(deltas, [0.025, 0.975]);
ci = struct('delta', delta_obs, 'ci95', qs, 'se', std(deltas, 0), ...
    'p_two_sided_zero', 2.0 * min(mean(deltas <= 0.0), mean(deltas >= 0.0)), ...
    'blk_len_samp', L, 'n_samp', n, 'n_boot', n_boot);
end

function q = quantile_local(x, probs)
xs = sort(double(x(:)));
n = numel(xs);
q = zeros(1, numel(probs));
for i = 1:numel(probs)
    pos = 1.0 + probs(i) * (n - 1.0);
    lo = floor(pos); hi = ceil(pos);
    w = pos - lo;
    q(i) = xs(lo) * (1.0 - w) + xs(hi) * w;
end
end

function write_json_atomic(path_out, S)
tmp = [path_out '.tmp'];
fid = fopen(tmp, 'w', 'n', 'UTF-8');
if fid < 0, error('Cannot open %s for writing', tmp); end
fwrite(fid, jsonencode(S, 'PrettyPrint', true), 'char');
fclose(fid);
movefile(tmp, path_out, 'f');
end
