% P4 historical paired replay. run(fullfile(...,'p4_native.m')).
% Local workspace only, restore RNG on failure and normal return.
p4_run_pair(fileparts(mfilename('fullpath')));

function p4_run_pair(folder)
saved_rng = rng;
restore = onCleanup(@()rng(saved_rng));
out=fullfile(folder,'results');
if ~isfolder(out), mkdir(out); end
file=fullfile(out,'p4_native_pair.json');
if isfile(file)
    fprintf('P4 native pair already saved. Use a fresh directory for another run.\n');
    return
end
logfile=fullfile(out,'native.log');
fid=fopen(logfile,'w');
assert(fid>0);
fprintf(fid,'START MATLAB %s %s\n',version,datestr(now,31));
fclose(fid);
try
    f=(10:0.25:34)'; k=2*f.*log(f/25); x=1./[30 80 120 600];
    Y=exp((-pi*f-1i*k)*x);
    H0=exp((pi*f-1i*k)*x);
    old=max(abs(Y.*H0-1),[],'all');
    fixed=max(abs(Y.*conj(H0)-1),[],'all');
    assert(fixed<1e-12 && old>0.1);
    U.student_t_975=@student_t_975;
    U.newey_west_slope_se=@newey_west_slope_se;
    s20=double(single(gain_s_exact(20)));
    t=tic;
    a=run_synthetic_mc(2000,20261209,0.447,s20,[],U,false,logfile);
    b=run_synthetic_mc(2000,20261209,0.447,s20,[],U,true,logfile);
    assert(abs(a.regimes.SC_White_HomogQ.variants.ung_a0_det0.rel_L2_mean-0.50307)<1e-5);
    assert(abs(a.regimes.SC_White_HomogQ.est_invq1000_mean-b.regimes.SC_White_HomogQ.est_invq1000_mean)<1e-12);
    write_json_atomic(file, struct('version',version,'seconds',toc(t),'legacy_closure',old,'fixed_closure',fixed,'legacy',a,'fixed',b));
    fid=fopen(logfile,'a'); fprintf(fid,'DONE %.2f s\n',toc(t)); fclose(fid);
    fprintf('P4 native paired replay done. Results in %s\n',out);
catch ex
    fid=fopen(logfile,'a'); fprintf(fid,'ERROR %s\n',getReport(ex,'extended','hyperlinks','off')); fclose(fid);
    rethrow(ex);
end
end


function MC = run_synthetic_mc(n_trials, seed, sig_fixed, s20, core, U, fixphase, logfile)
% Controlled 2,000-trial 8-block viscoacoustic spectral-ratio & compensation benchmark with KNOWN truth.
% Mimics Viking/Volve spectral grid: f = 10:0.25:34 Hz (97 bins), dt_2w = 1.0 s (K = pi s), fref = 25 Hz.
f = (10.0:0.25:34.0)';
nf = numel(f); f_mid = 22.0; fref = 25.0;
dt_2w = 1.0; K = pi * dt_2w; % eta = 1/Q_eff => exp(-pi * f * dt_2w * eta)
B = 8; t7 = U.student_t_975(B - 1); t_f = U.student_t_975(nf - 2); z95 = 1.959963984540054;
k_disp = 2.0 * f .* log(f / fref);
% Correlated spectral reflectivity smoothing kernel (sigma = 1.5 bins = 0.375 Hz -> finite-window thin-bed corr)
kg = exp(-0.5 * ((-5:5)' / 1.5).^2); kg = kg / sqrt(sum(kg.^2));
q_bounds = [30.0, 600.0]; eta_min = 1/600; eta_max = 1/30;
inv_snr = 0.08; % moderate additive frequency-domain noise (SNR ~ 11 dB)
sig_n = sqrt(inv_snr);

regimes = { ...
    struct('id','SA0_LowNoise_NarrowQ', 'eta0',1/120, 'sig_blk',0.15, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.002, 'desc','Low-noise (27 dB) white refl, Q~120, block log-SD=0.15'), ...
    struct('id','SB0_LowNoise_WideQ',   'eta0',1/120, 'sig_blk',0.45, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.002, 'desc','Low-noise (27 dB) white refl, Q~120, block log-SD=0.45'), ...
    struct('id','SA_White_NarrowQ',     'eta0',1/120, 'sig_blk',0.15, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.08,  'desc','Noisy (11 dB, unsubtracted floor) white refl, Q~120, block log-SD=0.15'), ...
    struct('id','SB_White_WideQ',       'eta0',1/120, 'sig_blk',0.45, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.08,  'desc','Noisy (11 dB, unsubtracted floor) white refl, Q~120, block log-SD=0.45'), ...
    struct('id','SC_White_HomogQ',      'eta0',1/120, 'sig_blk',0.00, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.08,  'desc','Noisy (11 dB, unsubtracted floor) white refl, exact homog Q=120'), ...
    struct('id','SD_ColoredRefl_Drift', 'eta0',1/120, 'sig_blk',0.20, 'sig_dbeta',0.60,'mult_amp',0.0, 'inv_snr',0.002, 'desc','Low-noise + basin-shared colored refl drift dBeta~N(0,0.6^2), Q~120'), ...
    struct('id','SE0_WeakAtt_MultOnly', 'eta0',1/800, 'sig_blk',0.20, 'sig_dbeta',0.0, 'mult_amp',0.42,'inv_snr',0.08,  'desc','Near-zero att (Q=800) + 0.471s periodic multiple (no color drift)'), ...
    struct('id','SE_WeakAtt_MultColor', 'eta0',1/800, 'sig_blk',0.20, 'sig_dbeta',0.40,'mult_amp',0.42,'inv_snr',0.08,  'desc','Near-zero att (Q=800) + 0.471s multiple + color drift (W5-like)')};

rng(seed, 'twister');
MC = struct('n_trials', n_trials, 'n_blocks', B, 'f_range_hz', [f(1), f(end)], 'df_hz', 0.25, ...
    'dt_2w_s', dt_2w, 'inv_snr', inv_snr, 'regimes', struct());

% Precompute quadrature nodes for fast exact uq_tab_rel on scalar x_hat
[eg, wg] = gh41_m(); lw = log(wg / sum(wg));

for ir = 1:numel(regimes)
    rg = regimes{ir};
    inv_snr = rg.inv_snr; sig_n = sqrt(inv_snr);
    cov_ols = 0; cov_nw4 = 0; cov_nw10 = 0; cov_jk = 0;
    id_v1_cnt = 0; id_v1b_cnt = 0;
    eta_hat_all = zeros(n_trials, 1);
    sig_se_all  = zeros(n_trials, 1);
    sig_pr_all  = zeros(n_trials, 1);

    % 20 variants evaluated on held-out test block (9th independent block drawn from same distribution!)
    vnames = {'R0_Eq', ...
        'ung_a0_det0','ung_a0_hat_se','ung_a0_hat_pred','ung_a0_fixed0447','ung_a0_oracle', ...
        'ung_a050_med_hat_se','ung_a050_med_hat_pred','ung_a050_med_fixed0447','ung_a050_med_oracle', ...
        'ung_a050_mu_hat_se','ung_a050_mu_hat_pred','ung_a050_mu_fixed0447','ung_a050_mu_oracle', ...
        'idv1_a0_det0','idv1_a0_hat_pred','idv1_a0_fixed0447','idv1_a050_med_fixed0447','idv1_a050_mu_fixed0447', ...
        'ebsh_a050_mu_hat_pred'};
    nv = numel(vnames);
    l2_mat = zeros(n_trials, nv);
    sl_mat = zeros(n_trials, nv);
    cc_mat = zeros(n_trials, nv);

    xc = f - mean(f); sxx = sum(xc.^2);
    logf = log(f / f_mid);
    for it = 1:n_trials
        eta_tr = rg.eta0 * exp(rg.sig_blk * randn(1, B) - 0.5 * rg.sig_blk^2);
        eta_te = rg.eta0 * exp(rg.sig_blk * randn(1)    - 0.5 * rg.sig_blk^2);
        dbeta_line = rg.sig_dbeta * randn(1); % shared basin stratigraphic color bias across blocks
        ph_m = 2 * pi * rand(1);
        mult_fac = 1.0 + rg.mult_amp * cos(2 * pi * f * 0.471 + ph_m) .* exp(-0.04 * (f - 10.0));
        color_fac = exp(dbeta_line * logf);

        % 8 training blocks + 1 held-out block complex reflectivity spectra (unit RMS white underlying)
        Zr = (randn(nf + 10, B + 1) + 1i * randn(nf + 10, B + 1)) / sqrt(2);
        R_blk = zeros(nf, B + 1);
        for b = 1:(B + 1)
            R_blk(:, b) = conv(Zr(:, b), kg, 'valid');
        end
        R_blk = R_blk .* (color_fac .* mult_fac);
        att_tr = exp((-pi * f * dt_2w - 1i * k_disp * dt_2w) * eta_tr);
        N_tr   = sig_n * (randn(nf, B) + 1i * randn(nf, B)) / sqrt(2);
        % Equalized observed amplitude spectra per training block (average over 6 sub-traces per block for realistic scatter)
        S_tr = zeros(nf, B);
        for b = 1:B
            sub = (randn(nf + 10, 6) + 1i * randn(nf + 10, 6)) / sqrt(2);
            sub = conv2(sub, kg, 'valid') .* (color_fac .* mult_fac);
            y_b = sub .* att_tr(:, b) + sig_n * (randn(nf, 6) + 1i * randn(nf, 6)) / sqrt(2);
            S_tr(:, b) = sqrt(mean(abs(y_b).^2, 2));
        end
        s_pool = sqrt(mean(S_tr.^2, 2));
        yy = log(max(s_pool, 1e-30));
        b_ols = sum(xc .* (yy - mean(yy))) / sxx;
        eta_hat = -b_ols / K;
        eta_hat_all(it) = eta_hat;
        % Huber check
        wh = ones(nf, 1); bh = b_ols;
        for ih = 1:8
            sw = sum(wh); mxh = sum(wh .* f)/sw; myh = sum(wh .* yy)/sw;
            bh = sum(wh .* (f - mxh) .* (yy - myh)) / max(sum(wh .* (f - mxh).^2), 1e-30);
            rv = yy - (myh - bh*mxh + bh*f);
            ms = max(1.4826 * median(abs(rv - median(rv))), 1e-6);
            wh = min(1.0, (1.345 * ms) ./ max(abs(rv), 1e-12));
        end
        [se_nw4, se_ols] = U.newey_west_slope_se(f, yy, 4);
        [se_nw10, ~]     = U.newey_west_slope_se(f, yy, 10);
        jk = zeros(B, 1);
        s2_sum = sum(S_tr.^2, 2);
        for b = 1:B
            yb = 0.5 * log(max((s2_sum - S_tr(:, b).^2) / (B - 1), 1e-30));
            jk(b) = -(sum(xc .* (yb - mean(yb))) / sxx) / K;
        end
        jkm = mean(jk); jkse = sqrt((B - 1)/B * sum((jk - jkm).^2));

        eta_true_target = rg.eta0;
        if abs(eta_hat - eta_true_target) <= t_f * (se_ols / K),   cov_ols  = cov_ols + 1; end
        if abs(eta_hat - eta_true_target) <= z95 * (se_nw4 / K),   cov_nw4  = cov_nw4 + 1; end
        if abs(eta_hat - eta_true_target) <= z95 * (se_nw10 / K),  cov_nw10 = cov_nw10 + 1; end
        if abs(jkm     - eta_true_target) <= t7  * jkse,           cov_jk   = cov_jk + 1; end

        is_v1  = (b_ols < 0) && (eta_hat > eta_min) && (eta_hat < eta_max) && (jkm - t7 * jkse > 0) && (bh < 0);
        is_v1b = is_v1 && (eta_hat - z95 * (se_nw4 / K) > 0);
        id_v1_cnt  = id_v1_cnt  + is_v1;
        id_v1b_cnt = id_v1b_cnt + is_v1b;

        if jkm > 1e-6
            sh_se = min(max(jkse / jkm, 0.0), 1.0);
            sh_pr = min(max(sqrt(B + 1.0) * jkse / jkm, 0.0), 1.0);
        else
            sh_se = 1.0; sh_pr = 1.0;
        end
        sig_se_all(it) = sh_se; sig_pr_all(it) = sh_pr;

        eta_cl = min(max(eta_hat, eta_min), eta_max);
        if is_v1, eta_v1 = eta_hat; else, eta_v1 = 0.0; end
        sfac = 0.0; if jkm > 0, sfac = max(0.0, 1.0 - jkse^2 / (jkm^2 + 1e-18)); end
        eta_eb = min(sfac * max(jkm, 0.0), eta_max);
        if eta_eb < 1e-6, eta_eb = 0.0; end

        % Held-out block clean unattenuated target spectrum R_true vs observed attenuated + noisy y_te
        R_true = R_blk(:, B + 1);
        y_te = R_true .* exp((-pi * f * dt_2w - 1i * k_disp * dt_2w) * eta_te) + ...
               sig_n * (randn(nf, 1) + 1i * randn(nf, 1)) / sqrt(2);
        r_norm = max(norm(R_true), 1e-30);
        sl_true = sum(xc .* (log(max(abs(R_true), 1e-30)) - mean(log(max(abs(R_true), 1e-30))))) / sxx;

        % Oracle predictive log-SD combines true block SD and estimation SD
        sig_ora = min(sqrt(rg.sig_blk^2 + (jkse / max(rg.eta0, 1e-6))^2), 1.0);

        specs_v = [ ...
            0.0,    0.0,       0.0,  0; ...
            eta_cl, 0.0,       0.0,  0; ...
            eta_cl, sh_se,     0.0,  0; ...
            eta_cl, sh_pr,     0.0,  0; ...
            eta_cl, sig_fixed, 0.0,  0; ...
            eta_cl, sig_ora,   0.0,  0; ...
            eta_cl, sh_se,     0.50, 0; ...
            eta_cl, sh_pr,     0.50, 0; ...
            eta_cl, sig_fixed, 0.50, 0; ...
            eta_cl, sig_ora,   0.50, 0; ...
            eta_cl, sh_se,     0.50, 1; ...
            eta_cl, sh_pr,     0.50, 1; ...
            eta_cl, sig_fixed, 0.50, 1; ...
            eta_cl, sig_ora,   0.50, 1; ...
            eta_v1, 0.0,       0.0,  0; ...
            eta_v1, sh_pr,     0.0,  0; ...
            eta_v1, sig_fixed, 0.0,  0; ...
            eta_v1, sig_fixed, 0.50, 0; ...
            eta_v1, sig_fixed, 0.50, 1; ...
            eta_eb, sh_pr,     0.50, 1];

        for iv = 1:nv
            et = specs_v(iv, 1); sg = specs_v(iv, 2); al = specs_v(iv, 3); muf = specs_v(iv, 4);
            if et <= 0.0
                r_hat = y_te;
            else
                H = fast_uq_op(f, k_disp, dt_2w * et, sg, al, muf > 0, s20, inv_snr, eg, lw, fixphase);
                r_hat = H .* y_te;
            end
            l2_mat(it, iv) = norm(r_hat - R_true) / r_norm;
            ly = log(max(abs(r_hat), 1e-30));
            sl_hat = sum(xc .* (ly - mean(ly))) / sxx;
            sl_mat(it, iv) = abs(sl_hat - sl_true);
            cc_mat(it, iv) = real(r_hat' * R_true) / max(norm(r_hat) * r_norm, 1e-30);
        end
    end

    vt = struct();
    for iv = 1:nv
        vt.(vnames{iv}) = struct( ...
            'rel_L2_mean', mean(l2_mat(:, iv)), 'rel_L2_se', std(l2_mat(:, iv), 0) / sqrt(n_trials), ...
            'slope_mae_mean', mean(sl_mat(:, iv)), 'cc_mean', mean(cc_mat(:, iv)));
    end
    MC.regimes.(rg.id) = struct( ...
        'description', rg.desc, 'inv_snr', rg.inv_snr, 'true_invq1000', 1e3 * rg.eta0, 'true_sig_blk', rg.sig_blk, ...
        'sig_dbeta', rg.sig_dbeta, 'mult_amp', rg.mult_amp, ...
        'est_invq1000_mean', 1e3 * mean(eta_hat_all), 'est_invq1000_sd', 1e3 * std(eta_hat_all, 0), ...
        'cov95_ols', cov_ols / n_trials, 'cov95_nw4', cov_nw4 / n_trials, ...
        'cov95_nw10', cov_nw10 / n_trials, 'cov95_jk8', cov_jk / n_trials, ...
        'id_v1_pass_rate', id_v1_cnt / n_trials, 'id_v1b_nw4_pass_rate', id_v1b_cnt / n_trials, ...
        'sig_hat_se_mean', mean(sig_se_all), 'sig_hat_pred_mean', mean(sig_pr_all), ...
        'variants', vt);
    fid=fopen(logfile,'a'); fprintf(fid,'phaseFix=%d %s complete\n',fixphase,rg.id); fclose(fid);
    fprintf('  [MC %-20s] cov95: OLS=%.3f NW4=%.3f NW10=%.3f JK8=%.3f | IDv1=%.1f%% | L2: R0=%.4f det0=%.4f hatPr(a0)=%.4f fix(a0)=%.4f fix(a050)=%.4f IDv1_fixMU=%.4f\n', ...
        rg.id, cov_ols/n_trials, cov_nw4/n_trials, cov_nw10/n_trials, cov_jk/n_trials, 100*id_v1_cnt/n_trials, ...
        vt.R0_Eq.rel_L2_mean, vt.ung_a0_det0.rel_L2_mean, vt.ung_a0_hat_pred.rel_L2_mean, ...
        vt.ung_a0_fixed0447.rel_L2_mean, vt.ung_a050_med_fixed0447.rel_L2_mean, vt.idv1_a050_mu_fixed0447.rel_L2_mean);
end
end

function [x, w] = gh41_m()
n = 41; b = sqrt(1:n-1); J = diag(b, 1) + diag(b, -1);
[V, D] = eig(J); x0 = diag(D); w0 = sqrt(2 * pi) * V(1, :)'.^2;
[x, i] = sort(x0); w = w0(i);
end

function H = fast_uq_op(f, k_disp, x_hat, sig, alpha, mean_unbiased, s_floor, inv_snr, e, lw, fixphase)
if sig <= 0.0
    A = exp((pi * f - 1i * k_disp) * x_hat);
    C = exp(2.0 * pi * f * x_hat);
    P = exp(-1i * k_disp * x_hat);
else
    sh = 0.0; if mean_unbiased, sh = -0.5 * sig * sig; end
    xs = x_hat * exp(sig * e' + sh); % 1 x 41
    ld = -2.0 * (1.0 - alpha) * pi * (f * xs) + lw'; % nf x 41
    mx = max(ld, [], 2);
    Ld = mx + log(sum(exp(ld - mx), 2));
    A = sum(exp(-(1.0 - 2.0 * alpha) * pi * (f * xs) - 1i * (k_disp * xs) + lw' - Ld), 2);
    C = exp(-Ld / (1.0 - alpha));
    P = sum(exp(-1i * (k_disp * xs) + lw'), 2);
end
d = s_floor * C + inv_snr;
H = (A + d .* P) ./ (1.0 + d);
if fixphase, H=conj(H); end
end


function s = gain_s_exact(g_db)
target = 10.0^(double(g_db) / 20.0);
lo = -40.0; hi = 0.0;
for it = 1:200
    s = exp(0.5 * (lo + hi));
    b = -s + sqrt(s*s + s);
    g = (b + s) / (b*b + s);
    if g > target, lo = 0.5 * (lo + hi); else, hi = 0.5 * (lo + hi); end
end
s = exp(0.5 * (lo + hi));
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

function write_json_atomic(path_out, S)
tmp = [path_out '.tmp'];
fid = fopen(tmp, 'w', 'n', 'UTF-8');
if fid < 0, error('Cannot open %s for writing', tmp); end
fwrite(fid, jsonencode(S, 'PrettyPrint', true), 'char');
fclose(fid);
movefile(tmp, path_out, 'f');
end
