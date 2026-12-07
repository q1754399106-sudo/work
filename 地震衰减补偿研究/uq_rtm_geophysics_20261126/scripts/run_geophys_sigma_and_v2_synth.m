function run_geophys_sigma_and_v2_synth()
% Geophysics Remediation Exp 1:
%   1) Prior sensitivity scan: sigma in {0.0, 0.20, 0.35, 0.447, 0.60, 0.80} on U6-U9
%   2) Unified UQW1b-v2 (est_eb_v2 + J0/J1 2-moment + f_ref=25 Hz) vs exact per-shot
%      including exact 2-moment L2 error inside sharp gas chimneys (U6, U8) & opposite Q (U9).
%
% Outputs: results/geophys_synth_sigma_v2.json (100% zero-omission).

maxNumCompThreads(10);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('c:\Users\qq175\Downloads\研究'); % uqw1b_v2_core.m
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_closure_20261125\scripts');
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_20261117\scripts');

core = uq_rtm_unified_core();
v2   = uqw1b_v2_core();
cfg  = core.default_cfg('synth_10m');

snr_cfg = struct('U6', 0.5, 'U7', -3.0, 'U8', 0.5, 'U9', 0.5);
models  = {'U6', 'U7', 'U8', 'U9'};
sigs    = [0.0, 0.20, 0.35, 0.447, 0.60, 0.80];

out_all = struct('experiment', 'geophys_remediation_exp1_sigma_and_v2_synth', ...
                 'sigs', sigs, 'models', struct(), 'elapsed_s', 0);

for im = 1:numel(models)
    mname = models{im};
    fprintf('\n================ Running %s ================\n', mname);
    out_all.models.(mname) = run_one_model(mname, snr_cfg.(mname), sigs, core, v2, cfg);
end

out_all.elapsed_s = toc(t_all);
fn = fullfile(res_dir, 'geophys_synth_sigma_v2.json');
fid = fopen(fn, 'w');
fwrite(fid, jsonencode(out_all, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('\nSaved %s (total %.1fs)\n', fn, out_all.elapsed_s);
end

function out = run_one_model(mname, snr_db, sigs, core, v2, cfg)
t0_all = tic;
P.dx = 10.0; P.npml = 18; P.nzi = 100; P.nxi = 160;
P.nz = P.nzi + 2*P.npml; P.nx = P.nxi + 2*P.npml;
P.z = ((1:P.nz)' - P.npml - 1) * P.dx; P.x = ((1:P.nx) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)}; P.izs = P.npml + 3;
P.ixs = P.npml + 1 + (8:3:152); P.ixr = P.npml + 1 + (0:1:P.nxi-1);
ns = numel(P.ixs); nr = numel(P.ixr); N = P.nz * P.nx;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2}); lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
isrc = sub2ind([P.nz P.nx], P.izs*ones(1,ns), P.ixs);
irec = sub2ind([P.nz P.nx], P.izs*ones(1,nr), P.ixr);
[Zfull, Xfull] = ndgrid(P.z, P.x);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2}); [Zin, Xin] = ndgrid(z_in, x_in);
xs = P.x(P.ixs); xr = P.x(P.ixr);

rec_mask = true(nr, ns);
corr_noise_sig = 5.0; % l30 laterally correlated noise (50 m)
ms = [0.5, 0.7, 1.0, 1.4, 2.0];

switch mname
    case 'U6'
        seed = 20261401;
        z1 = 230.0 - 14.0 * exp(-((Xfull - 770.0)/330.0).^2);
        z2 = 625.0 - 36.0 * exp(-((Xfull - 790.0)/300.0).^2) + 0.08*(Xfull - 800.0);
        z3 = 760.0 - 26.0 * exp(-((Xfull - 790.0)/330.0).^2) + 0.06*(Xfull - 800.0);
        z4 = 890.0 - 14.0 * exp(-((Xfull - 800.0)/370.0).^2);
        v_true = 1850.0 * ones(P.nz, P.nx); v_true(Zfull>=z1)=2160; v_true(Zfull>=z2)=2580; v_true(Zfull>=z3)=2940; v_true(Zfull>=z4)=3320;
        invQ_t = (1/90)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/14 - 1/90)*exp(-(((Xfull - 790)/210).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_true = 1./invQ_t; Q_mig_base = Q_true;
        W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};
        q_err_desc = 'scalar_m';
    case 'U7'
        seed = 20261402;
        Zg = Zfull;
        hw = (Xfull < 820.0 - (Zfull - 200.0) / tand(63.0)) & (Zfull > 200.0); Zg(hw) = Zg(hw) + 32.0;
        z1 = 235.0 - 0.05*(Xfull-800); z2 = 655.0 + 0.40*(Xfull-800); z3 = 785.0 - 0.29*(Xfull-800); z4 = 900.0 - 0.10*(Xfull-800);
        v_true = 1860.0 * ones(P.nz, P.nx); v_true(Zg>=z1)=2170; v_true(Zg>=z2)=2630; v_true(Zg>=z3)=2990; v_true(Zg>=z4)=3360;
        invQ_t = (1/85)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/15 - 1/85)*exp(-(((Xfull - 960)/250).^2 + ((Zfull - 365)/100).^2).^1.5);
        Q_true = 1./invQ_t; Q_mig_base = Q_true;
        W_targ = {[780 1200], [560 950]}; W_flank = {[220 560], [560 950]};
        q_err_desc = 'scalar_m';
    case 'U8'
        seed = 20261403;
        ms = [0.6, 1.0, 1.4];
        z1 = 230.0 - 14.0 * exp(-((Xfull - 770.0)/330.0).^2);
        z2 = 625.0 - 36.0 * exp(-((Xfull - 790.0)/300.0).^2) + 0.08*(Xfull - 800.0);
        z3 = 760.0 - 26.0 * exp(-((Xfull - 790.0)/330.0).^2) + 0.06*(Xfull - 800.0);
        z4 = 890.0 - 14.0 * exp(-((Xfull - 800.0)/370.0).^2);
        v_true = 1850.0 * ones(P.nz, P.nx); v_true(Zfull>=z1)=2160; v_true(Zfull>=z2)=2580; v_true(Zfull>=z3)=2940; v_true(Zfull>=z4)=3320;
        invQ_t = (1/90)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/14 - 1/90)*exp(-(((Xfull - 790)/210).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_true = 1./invQ_t;
        invQ_m = (1/90)*ones(P.nz, P.nx); invQ_m(Zfull < 80) = 1/1000;
        invQ_m = invQ_m + (1/14 - 1/90)*exp(-(((Xfull - 970)/(210*1.4)).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_mig_base = 1./invQ_m;
        W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};
        q_err_desc = 'nonscalar_shifted_chimney_x970_rx294_plus_m';
    case 'U9'
        seed = 20261404;
        z1 = 230.0 - 14.0 * exp(-((Xfull - 770.0)/330.0).^2);
        z2 = 625.0 - 36.0 * exp(-((Xfull - 790.0)/300.0).^2) + 0.08*(Xfull - 800.0);
        z3 = 760.0 - 26.0 * exp(-((Xfull - 790.0)/330.0).^2) + 0.06*(Xfull - 800.0);
        z4 = 890.0 - 14.0 * exp(-((Xfull - 800.0)/370.0).^2);
        v_true = 1850.0 * ones(P.nz, P.nx); v_true(Zfull>=z1)=2160; v_true(Zfull>=z2)=2580; v_true(Zfull>=z3)=2940; v_true(Zfull>=z4)=3320;
        invQ_t = (1/90)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/14 - 1/90)*exp(-(((Xfull - 790)/210).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_true = 1./invQ_t;
        Q_mig_base = Q_true;
        Q_mig_base(Zfull <  480.0 & Zfull >= 80.0) = 1.5 * Q_true(Zfull <  480.0 & Zfull >= 80.0);
        Q_mig_base(Zfull >= 480.0)                 = 0.6 * Q_true(Zfull >= 480.0);
        W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};
        q_err_desc = 'nonscalar_opposite_shallow1.5_deep0.6';
end

nm = numel(ms);
rng(seed, 'twister');
v_mig = core.smooth2d(v_true, 2.5);
freqs = 4.0:1.0:37.0; nf = numel(freqs);
fref_phys = 25.0; fpeak = 22.0; s70 = gain_s(70);

% Calibrate noise at 22 Hz (identical to run_closure_synth_u6_u9.m)
W22 = (22/fpeak)^2 * exp(-(22/fpeak)^2);
b22 = zeros(N, ns); b22(sub2ind([N ns], isrc, 1:ns)) = -W22 / P.dx^2;
[Lm,Um,Pm,Qm,Rm] = lu(helm_op(v_mig, 22, P)); Ub = Qm*(Um\(Lm\(Pm*(Rm\b22)))); Dbg22 = Ub(irec,:); clear Ub Lm Um Pm Qm Rm
vc22 = v_true ./ (1 - (1./(pi*Q_true))*log(22/fref_phys) - 1i./(2*Q_true));
[Lv,Uv,Pv,Qv,Rv] = lu(helm_op(vc22, 22, P)); Uv22 = Qv*(Uv\(Lv\(Pv*(Rv\b22)))); Dcal = (Uv22(irec,:) - Dbg22) .* rec_mask; clear Uv22 Lv Uv Pv Qv Rv
sig_n = sqrt(mean(abs(Dcal(rec_mask)).^2)) * 10^(-snr_db/20);
rc = ceil(3 * corr_noise_sig); g_nc = exp(-0.5 * ((-rc:rc)' / corr_noise_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));

iz_w = find(z_in>=560 & z_in<=950); ix_w = find(x_in>=180 & x_in<=1420);
w_deep_mask = (Zin(:) >= 560 & Zin(:) <= 950) & (Xin(:) >= 180 & Xin(:) <= 1420);
w_targ_mask = (Zin(:) >= W_targ{2}(1) & Zin(:) <= W_targ{2}(2)) & (Xin(:) >= W_targ{1}(1) & Xin(:) <= W_targ{1}(2));

% Eikonal t*
s_mig = 1.0 ./ v_mig; eps_q = 0.5;
F.T = zeros(P.nz, P.nx, ns, 'single'); F.ts = F.T;
for k = 1:ns
    F.T(:,:,k)  = eikonal_fs(s_mig, P.dx, P.izs, P.ixs(k));
    F.ts(:,:,k) = (eikonal_fs(s_mig.*(1+eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k)) - ...
                   eikonal_fs(s_mig.*(1-eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k))) / (2*eps_q);
end
Fts_in = zeros(nin, ns);
for k = 1:ns
    tk = F.ts(:,:,k); Fts_in(:, k) = double(tk(lin));
end
clear F
xr_lo = arrayfun(@(k) min(xr(rec_mask(:,k))), 1:ns);
xr_hi = arrayfun(@(k) max(xr(rec_mask(:,k))), 1:ns);

rng(seed + 1, 'twister');   EPS_B1   = 2*(rand(nr, ns) > 0.5) - 1;
rng(seed + 300, 'twister'); sgn_B300 = 2*(rand(1, ns)  > 0.5) - 1;

Cs_sig_all = zeros(nin, ns, nf, 'single'); Cs_nu_all = Cs_sig_all; Cs_b1_all = Cs_sig_all;
I_ref = zeros(nin, 1); I_R0_tot = zeros(nin, 1);
for jf = 1:nf
    f = freqs(jf); w = 2*pi*f;
    W_src = (f/fpeak)^2 * exp(-(f/fpeak)^2);
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(helm_op(v_mig, f, P));
    U_bg = Qm*(Um\(Lm\(Pm*(Rm\b_src)))); D_bg = U_bg(irec,:); Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg
    [Le,Ue,Pe,Qe,Re] = lu(helm_op(v_true, f, P));
    U_el = Qe*(Ue\(Le\(Pe*(Re\b_src)))); D_el = (U_el(irec,:) - D_bg) .* rec_mask; clear U_el Le Ue Pe Qe Re
    vc = v_true ./ (1 - (1./(pi*Q_true))*log(max(f,1e-6)/fref_phys) - 1i./(2*Q_true));
    [Lv,Uv,Pv,Qv,Rv] = lu(helm_op(vc, f, P));
    U_vi = Qv*(Uv\(Lv\(Pv*(Rv\b_src)))); D_vi = (U_vi(irec,:) - D_bg) .* rec_mask; clear U_vi Lv Uv Pv Qv Rv b_src
    N_f = conv2(g_nc, 1, sig_n * (1/sqrt(2)) * (randn(nr, ns) + 1i*randn(nr, ns)), 'same') .* rec_mask;
    V_el = extract_bp(D_el, Lm, Um, Pm, Qm, Rm, irec, lin, N, ns, P.dx);
    V_vi = extract_bp(D_vi, Lm, Um, Pm, Qm, Rm, irec, lin, N, ns, P.dx);
    V_nu = extract_bp(N_f,  Lm, Um, Pm, Qm, Rm, irec, lin, N, ns, P.dx);
    V_b1 = extract_bp((D_vi + N_f) .* EPS_B1, Lm, Um, Pm, Qm, Rm, irec, lin, N, ns, P.dx);
    clear Lm Um Pm Qm Rm
    I_ref = I_ref + real(sum(Us_c .* V_el, 2)); clear V_el
    cs = Us_c .* V_vi; cn = Us_c .* V_nu; cb = Us_c .* V_b1;
    Cs_sig_all(:,:,jf) = single(cs); Cs_nu_all(:,:,jf) = single(cn); Cs_b1_all(:,:,jf) = single(cb);
    I_R0_tot = I_R0_tot + real(sum(cs + cn, 2));
end

R0_2d = core.prep_image(I_R0_tot, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[phi_eff, c_st] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
[w_dsa, TS_dsa] = core.build_dsa_in(Xin(:), Zin(:), 20.0, xs, xr_lo, xr_hi, phi_eff(:), Fts_in, cfg);
n_eff_dsa = median((sum(w_dsa, 2).^2) ./ max(sum(w_dsa.^2, 2), 1e-12));

I_dsa_s = zeros(nin, nf, 'single'); I_dsa_n = I_dsa_s; I_dsa_t = I_dsa_s; I_dsa_f1 = I_dsa_s; I_dsa_f3 = I_dsa_s;
for jf = 1:nf
    cs = double(Cs_sig_all(:,:,jf)); cn = double(Cs_nu_all(:,:,jf)); ct = cs + cn; cb = double(Cs_b1_all(:,:,jf));
    I_dsa_s(:,jf)=single(real(sum(w_dsa.*cs,2))); I_dsa_n(:,jf)=single(real(sum(w_dsa.*cn,2)));
    I_dsa_t(:,jf)=single(real(sum(w_dsa.*ct,2))); I_dsa_f1(:,jf)=single(real(sum(w_dsa.*cb,2))); I_dsa_f3(:,jf)=single(real(sum((w_dsa.*ct).*sgn_B300,2)));
end
clear Cs_b1_all

% Hann-windowed inverse SNR + zero-param Empirical Bayes est_eb_v2
[iv_dsa_b1, iv_dsa_b3] = v2.band_inv_snr_hann(I_dsa_t, I_dsa_f1, I_dsa_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
[iv_dsa_eb, w_eb, iv_dsa_deb] = v2.est_eb_v2(iv_dsa_b1, iv_dsa_b3, n_eff_dsa, 1e-3);
iv_tr_dsa = true_inv_snr(I_dsa_s, I_dsa_n, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);

fa = (freqs >= 10.0 & freqs <= 35.0);
l2e = @(e, t) median(arrayfun(@(j) median(log2(max(double(e(w_deep_mask,j)),1e-6)./max(double(t(w_deep_mask,j)),1e-6))), find(fa)));
noise_acc = struct('n_eff_dsa', n_eff_dsa, 'w_EB_med', median(w_eb(fa)), ...
    'DSA_B1_log2err', l2e(iv_dsa_b1, iv_tr_dsa), ...
    'DSA_B300_log2err', l2e(iv_dsa_b3, iv_tr_dsa), ...
    'DSA_B300_deb_log2err', l2e(iv_dsa_deb, iv_tr_dsa), ...
    'DSA_EBv2_log2err', l2e(iv_dsa_eb, iv_tr_dsa));
fprintf('  [%s] Noise log2err: B1=%+.2f | B300=%+.2f | EBv2=%+.2f (w_EB=%.2f, n_eff=%.1f)\n', ...
    mname, noise_acc.DSA_B1_log2err, noise_acc.DSA_B300_log2err, noise_acc.DSA_EBv2_log2err, noise_acc.w_EB_med, n_eff_dsa);

% Prepare methods:
%   Baselines: DSA_R0, DSA_PH_25, DSA_IQ70_25
%   Sigma scan (exact per-shot with iv_dsa_eb): SIG_000, SIG_020, SIG_035, SIG_0447, SIG_060, SIG_080
%   2-Moment accuracy check at sig=0.447 with iv_dsa_eb: V2_0MOM (J0 only), V2_2MOM (J0+J1) vs SIG_0447 (exact per-shot)
sig_keys = arrayfun(@(s) sprintf('SIG_%03d', round(s*1000)), sigs, 'UniformOutput', false);
mnames = [{'DSA_R0', 'DSA_PH_25', 'DSA_IQ70_25'}, sig_keys, {'V2_0MOM_0447', 'V2_2MOM_0447'}];

IS = struct(); IN = struct();
for k = 1:numel(mnames)
    nc = 1 + (nm-1)*~strcmp(mnames{k}, 'DSA_R0');
    IS.(mnames{k}) = zeros(nin, nc);
    IN.(mnames{k}) = zeros(nin, nc);
end

xmax = 1.05 * max(TS_dsa(:)) / min(ms); xg = linspace(0, xmax, 1201); dxg = xg(2);
w_sum = max(sum(w_dsa, 2), 1e-12);
mu_ts = sum(w_dsa .* TS_dsa, 2) ./ w_sum;
dts   = TS_dsa - mu_ts;

for jf = 1:nf
    f = freqs(jf);
    Cs_s = double(Cs_sig_all(:,:,jf)); Cs_n = double(Cs_nu_all(:,:,jf));
    wCs_s = w_dsa .* Cs_s; wCs_n = w_dsa .* Cs_n;
    IS.DSA_R0 = IS.DSA_R0 + real(sum(wCs_s, 2));
    IN.DSA_R0 = IN.DSA_R0 + real(sum(wCs_n, 2));

    iveb = double(iv_dsa_eb(:, jf));
    T0 = uq_tab(f, xg, 0, 25);

    % Exact per-shot for PH, IQ70, and all sigmas
    T_sig = cell(1, numel(sigs));
    for is = 1:numel(sigs)
        T_sig{is} = uq_tab(f, xg, sigs(is), 25);
    end

    % 2-Moment J0, J1 for signal & noise
    J0_s = sum(wCs_s, 2);       J1_s = sum(dts .* wCs_s, 2);
    J0_n = sum(wCs_n, 2);       J1_n = sum(dts .* wCs_n, 2);

    for im = 1:nm
        u = (TS_dsa / ms(im)) / dxg; i0 = min(floor(u), numel(xg)-2); ww = u - i0; i0 = i0 + 1;
        it = @(tb) tb(i0).*(1-ww) + tb(i0+1).*ww;
        A0 = it(T0.A); C0 = it(T0.C); P0 = it(T0.P);
        Hiq = (A0 + s70*P0.*C0) ./ (1 + s70*C0);
        IS.DSA_PH_25(:,im)   = IS.DSA_PH_25(:,im)   + real(sum(P0  .* wCs_s, 2));
        IN.DSA_PH_25(:,im)   = IN.DSA_PH_25(:,im)   + real(sum(P0  .* wCs_n, 2));
        IS.DSA_IQ70_25(:,im) = IS.DSA_IQ70_25(:,im) + real(sum(Hiq .* wCs_s, 2));
        IN.DSA_IQ70_25(:,im) = IN.DSA_IQ70_25(:,im) + real(sum(Hiq .* wCs_n, 2));

        for is = 1:numel(sigs)
            Ts = T_sig{is};
            As = it(Ts.A); Cs_t = it(Ts.C); Ps = it(Ts.P);
            Hs = (As + s70*Ps.*Cs_t + Ps.*iveb) ./ (1 + s70*Cs_t + iveb);
            sk = sig_keys{is};
            IS.(sk)(:,im) = IS.(sk)(:,im) + real(sum(Hs .* wCs_s, 2));
            IN.(sk)(:,im) = IN.(sk)(:,im) + real(sum(Hs .* wCs_n, 2));
        end

        % 0-moment & 2-moment evaluation at sig=0.447
        [~, i447] = min(abs(sigs - 0.447));
        T447 = T_sig{i447};
        u0 = (mu_ts / ms(im)) / dxg;
        up = min(u0 + 1.0, numel(xg) - 1.001);
        it1 = @(tb, uu) interp_vec(tb, uu);
        H0 = (it1(T447.A, u0) + s70*it1(T447.P, u0).*it1(T447.C, u0) + it1(T447.P, u0).*iveb) ./ (1 + s70*it1(T447.C, u0) + iveb);
        Hp = (it1(T447.A, up) + s70*it1(T447.P, up).*it1(T447.C, up) + it1(T447.P, up).*iveb) ./ (1 + s70*it1(T447.C, up) + iveb);
        dH = (Hp - H0) / dxg;
        IS.V2_0MOM_0447(:,im) = IS.V2_0MOM_0447(:,im) + real(H0 .* J0_s);
        IN.V2_0MOM_0447(:,im) = IN.V2_0MOM_0447(:,im) + real(H0 .* J0_n);
        IS.V2_2MOM_0447(:,im) = IS.V2_2MOM_0447(:,im) + real(H0 .* J0_s + (1.0/ms(im)) * dH .* J1_s);
        IN.V2_2MOM_0447(:,im) = IN.V2_2MOM_0447(:,im) + real(H0 .* J0_n + (1.0/ms(im)) * dH .* J1_n);
    end
end

ref_2d = core.prep_image(I_ref, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_hf = core.highpass_kz(ref_2d, P.dx, 10.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf = log10(rms_w(ref_2d, W_targ) / max(rms_w(ref_2d, W_flank), 1e-30));

% 2-Moment exact L2 error vs SIG_447 in W_deep and W_targ (under sharp chimney!)
T_exact = IS.SIG_447 + IN.SIG_447;
T_0mom  = IS.V2_0MOM_0447 + IN.V2_0MOM_0447;
T_2mom  = IS.V2_2MOM_0447 + IN.V2_2MOM_0447;
err0_deep = zeros(1,nm); err2_deep = zeros(1,nm); err0_targ = zeros(1,nm); err2_targ = zeros(1,nm);
for im = 1:nm
    err0_deep(im) = norm(T_0mom(w_deep_mask,im) - T_exact(w_deep_mask,im)) / max(norm(T_exact(w_deep_mask,im)), 1e-30);
    err2_deep(im) = norm(T_2mom(w_deep_mask,im) - T_exact(w_deep_mask,im)) / max(norm(T_exact(w_deep_mask,im)), 1e-30);
    err0_targ(im) = norm(T_0mom(w_targ_mask,im) - T_exact(w_targ_mask,im)) / max(norm(T_exact(w_targ_mask,im)), 1e-30);
    err2_targ(im) = norm(T_2mom(w_targ_mask,im) - T_exact(w_targ_mask,im)) / max(norm(T_exact(w_targ_mask,im)), 1e-30);
end
mom_err = struct('relL2_0mom_deep', err0_deep, 'relL2_2mom_deep', err2_deep, ...
                 'relL2_0mom_targ', err0_targ, 'relL2_2mom_targ', err2_targ, ...
                 'max_0mom_targ', max(err0_targ), 'max_2mom_targ', max(err2_targ));
fprintf('  [%s] Chimney W_targ L2 err: 0-mom max=%.3f%% | 2-mom (J0+J1) max=%.3f%% (m=1: %.3f%%)\n', ...
    mname, 100*mom_err.max_0mom_targ, 100*mom_err.max_2mom_targ, 100*err2_targ(ceil(nm/2)));

out = struct('model', mname, 'q_err_desc', q_err_desc, 'm', ms, ...
             'noise_acc', noise_acc, 'moment_approx_err', mom_err, 'methods', struct(), 'elapsed_s', 0);

for k = 1:numel(mnames)
    key = mnames{k}; Sm = IS.(key); Nm = IN.(key); nc = size(Sm,2);
    e1=zeros(1,nc); e1h=e1; eamp=e1; snr=e1;
    for c = 1:nc
        S2=core.prep_image(Sm(:,c),P.nzi,P.nxi,z_in,P.dx,cfg.bg_sigma_m,cfg.z_mute_m);
        N2=core.prep_image(Nm(:,c),P.nzi,P.nxi,z_in,P.dx,cfg.bg_sigma_m,cfg.z_mute_m);
        T2=S2+N2; Th=core.highpass_kz(T2,P.dx,10.0);
        e1(c)=core.score_e1(T2,ref_2d,iz_w,ix_w); e1h(c)=core.score_e1(Th,ref_hf,iz_w,ix_w);
        snr(c)=10*log10(sum(S2(iz_w,ix_w).^2,'all')/max(sum(N2(iz_w,ix_w).^2,'all'),1e-30));
        eamp(c)=abs(log10(rms_w(T2,W_targ)/max(rms_w(T2,W_flank),1e-30))-ref_rcf);
    end
    out.methods.(key) = struct('E1',e1,'E1_mean',mean(e1),'E1_min',min(e1), ...
        'E1_HF',e1h,'E1_HF_mean',mean(e1h),'E_amp',eamp,'E_amp_mean',mean(eamp), ...
        'SNR_img_dB',snr,'SNR_img_dB_mean',mean(snr));
    fprintf('  %-14s | E1=%.4f (min=%.3f) | HF=%.4f | Eamp=%.4f | SNR=%+.2f dB\n', ...
        key, mean(e1), min(e1), mean(e1h), mean(eamp), mean(snr));
end
out.elapsed_s = toc(t0_all);
end

function v = interp_vec(tb, u)
tb = tb(:); u = u(:);
i0 = min(max(floor(u), 0), numel(tb) - 2);
ww = u - i0; idx = i0 + 1;
v = tb(idx).*(1 - ww) + tb(idx + 1).*ww;
end

function iv = true_inv_snr(Is_mat, In_mat, freqs, nzi, nxi, dx, band_hz, box_m, cap)
[nin, nf] = size(Is_mat); bw = max(1, round(box_m / dx)); iv = zeros(nin, nf, 'single');
for j = 1:nf
    bnd = abs(freqs - freqs(j)) <= band_hz + 1e-9;
    ps = movmean(movmean(reshape(sum(double(Is_mat(:,bnd)),2),nzi,nxi).^2,bw,1),bw,2);
    pn = movmean(movmean(reshape(sum(double(In_mat(:,bnd)),2),nzi,nxi).^2,bw,1),bw,2);
    iv(:, j) = single(min(pn(:) ./ max(ps(:), realmin('single')), cap));
end
end

function V = extract_bp(Dmat, L, U, Pp, Qq, R, irec, lin, N, ns, dx)
b = zeros(N, ns); b(irec, :) = Dmat;
Vf = -(R \ (Pp' * (L' \ (U' \ (Qq' * b))))) / dx^2; V = Vf(lin, :);
end
