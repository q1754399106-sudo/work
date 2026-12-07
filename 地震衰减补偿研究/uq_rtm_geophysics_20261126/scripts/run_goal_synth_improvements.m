function run_goal_synth_improvements()
% Goal Stage A: Head-to-Head Synthetic Validation of First-Principles Limitation Improvements
% Models: U6 (gentle chimney), U7 (22 deg steep reverse fault), U8 (shifted chimney), U9 (opposite shallow/deep Q)
% Compares on IDENTICAL wavefields & seeds (20261401-20261404):
%   Baselines: RAW_R0, SA_R0, DSA_R0, SA_UQW1b_25, DSA_UQW1b_25 (straight-ray, raw dip, fixed sig=0.447)
%   Improve-2 (DSA-Ray):        Eikonal-gradient Snell-bent specular x_mir
%   Improve-4 (Soft-DSA):       Continuous shrinkage dip gate phi_soft (no binary SA/DSA switch!)
%   Improve-2+4 (Soft-DSA-Ray): Eikonal Snell-bent + Continuous Soft-DSA
%   Improve-5 (Spatial-UQW1b):  Exact 1st-order lateral Q-boundary error propagation sigma_eff(x)
%   Unified v3 (Soft-DSA-Ray + Spatial-UQW1b + est_eb_v2 + J0/J1)
%
% Outputs: results/goal_synth_improvements_u6_u9.json (100% zero-omission).

maxNumCompThreads(10);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('c:\Users\qq175\Downloads\研究'); % uqw1b_v2_core.m
addpath(here);                            % uqw1b_v3_core.m
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_closure_20261125\scripts');
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_20261117\scripts');

core = uq_rtm_unified_core();
v2   = uqw1b_v2_core();
v3   = uqw1b_v3_core();
cfg  = core.default_cfg('synth_10m');

snr_cfg = struct('U6', 0.5, 'U7', -3.0, 'U8', 0.5, 'U9', 0.5);
models  = {'U6', 'U7', 'U8', 'U9'};

out_all = struct('experiment', 'goal_stageA_synth_improvements_u6_u9', 'models', struct(), 'elapsed_s', 0);
for im = 1:numel(models)
    mname = models{im};
    fprintf('\n================ Stage A: %s ================\n', mname);
    out_all.models.(mname) = run_one_model(mname, snr_cfg.(mname), core, v2, v3, cfg);
end

out_all.elapsed_s = toc(t_all);
fn = fullfile(res_dir, 'goal_synth_improvements_u6_u9.json');
fid = fopen(fn, 'w'); fwrite(fid, jsonencode(out_all, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s (total %.1fs)\n', fn, out_all.elapsed_s);
end

function out = run_one_model(mname, snr_db, core, v2, v3, cfg)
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

rec_mask = true(nr, ns); corr_noise_sig = 5.0; ms = [0.5, 0.7, 1.0, 1.4, 2.0];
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
        seed = 20261402; Zg = Zfull;
        hw = (Xfull < 820.0 - (Zfull - 200.0) / tand(63.0)) & (Zfull > 200.0); Zg(hw) = Zg(hw) + 32.0;
        z1 = 235.0 - 0.05*(Xfull-800); z2 = 655.0 + 0.40*(Xfull-800); z3 = 785.0 - 0.29*(Xfull-800); z4 = 900.0 - 0.10*(Xfull-800);
        v_true = 1860.0 * ones(P.nz, P.nx); v_true(Zg>=z1)=2170; v_true(Zg>=z2)=2630; v_true(Zg>=z3)=2990; v_true(Zg>=z4)=3360;
        invQ_t = (1/85)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/15 - 1/85)*exp(-(((Xfull - 960)/250).^2 + ((Zfull - 365)/100).^2).^1.5);
        Q_true = 1./invQ_t; Q_mig_base = Q_true;
        W_targ = {[780 1200], [560 950]}; W_flank = {[220 560], [560 950]};
        q_err_desc = 'scalar_m';
    case 'U8'
        seed = 20261403; ms = [0.6, 1.0, 1.4];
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
        q_err_desc = 'nonscalar_shifted_chimney';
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

nm = numel(ms); rng(seed, 'twister');
v_mig = core.smooth2d(v_true, 2.5);
vmig_in_2d = v_mig(P.in{1}, P.in{2});
freqs = 4.0:1.0:37.0; nf = numel(freqs);
fref_phys = 25.0; fpeak = 22.0; s70 = gain_s(70);

% Calibrate noise
W22 = (22/fpeak)^2 * exp(-(22/fpeak)^2);
b22 = zeros(N, ns); b22(sub2ind([N ns], isrc, 1:ns)) = -W22 / P.dx^2;
[Lm,Um,Pm,Qm,Rm] = lu(helm_op(v_mig, 22, P)); Ub = Qm*(Um\(Lm\(Pm*(Rm\b22)))); Dbg22 = Ub(irec,:); clear Ub Lm Um Pm Qm Rm
vc22 = v_true ./ (1 - (1./(pi*Q_true))*log(22/fref_phys) - 1i./(2*Q_true));
[Lv,Uv,Pv,Qv,Rv] = lu(helm_op(vc22, 22, P)); Uv22 = Qv*(Uv\(Lv\(Pv*(Rv\b22)))); Dcal = (Uv22(irec,:) - Dbg22) .* rec_mask; clear Uv22 Lv Uv Pv Qv Rv
sig_n = sqrt(mean(abs(Dcal(rec_mask)).^2)) * 10^(-snr_db/20);
rc = ceil(3 * corr_noise_sig); g_nc = exp(-0.5 * ((-rc:rc)' / corr_noise_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));

iz_w = find(z_in>=560 & z_in<=950); ix_w = find(x_in>=180 & x_in<=1420);
w_deep_mask = (Zin(:) >= 560 & Zin(:) <= 950) & (Xin(:) >= 180 & Xin(:) <= 1420);

% Eikonal T & t*
s_mig = 1.0 ./ v_mig; eps_q = 0.5;
F.T = zeros(P.nz, P.nx, ns, 'single'); F.ts = F.T;
for k = 1:ns
    F.T(:,:,k)  = eikonal_fs(s_mig, P.dx, P.izs, P.ixs(k));
    F.ts(:,:,k) = (eikonal_fs(s_mig.*(1+eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k)) - ...
                   eikonal_fs(s_mig.*(1-eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k))) / (2*eps_q);
end
Fts_in = zeros(nin, ns);
for k = 1:ns, tk = F.ts(:,:,k); Fts_in(:, k) = double(tk(lin)); end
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

% Blind dip: legacy phi_eff vs Improve-4 continuous soft-shrinkage phi_soft!
R0_2d = core.prep_image(I_R0_tot, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[phi_eff, c_st, phi_raw] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
phi_soft = v3.soft_dip_shrinkage(phi_raw, c_st, 8.0);
fprintf('  Dip med/p90: raw_eff=%.2f/%.2f deg | soft_shrink=%.2f/%.2f deg\n', ...
    median(abs(rad2deg(phi_eff(w_deep_mask)))), prctile(abs(rad2deg(phi_eff(w_deep_mask))), 90), ...
    median(abs(rad2deg(phi_soft(w_deep_mask)))), prctile(abs(rad2deg(phi_soft(w_deep_mask))), 90));

% Build 5 geometry variants:
%   1) SA (flat straight-ray)
%   2) DSA (legacy straight-ray, phi_eff)
%   3) SoftDSA (straight-ray, phi_soft)
%   4) DSARay (eikonal Snell-bent, phi_eff)
%   5) SoftDSARay (eikonal Snell-bent, phi_soft)
[w_sa,   TS_sa]   = core.build_dsa_in(Xin(:), Zin(:), 20.0, xs, xr_lo, xr_hi, zeros(nin,1), Fts_in, cfg);
[w_dsa,  TS_dsa]  = core.build_dsa_in(Xin(:), Zin(:), 20.0, xs, xr_lo, xr_hi, phi_eff(:),   Fts_in, cfg);
[w_sdsa, TS_sdsa] = core.build_dsa_in(Xin(:), Zin(:), 20.0, xs, xr_lo, xr_hi, phi_soft(:),  Fts_in, cfg);

src_z_vec = 20.0 * ones(1, ns);
[ths_dr, thr_dr, tarr_dr, TS_dray] = v3.precomp_dsa_ray_geom(Xin(:), Zin(:), z_in, x_in, vmig_in_2d, src_z_vec, 20.0, ...
    xs, xr_lo, xr_hi, phi_eff(:), F.T, F.ts, Zi(:), Xi(:), P.nz, P.nx, P.dx, cfg.arr_taper_m);
w_dray = double(v3.dsa_nyquist_weights_exact(ths_dr, thr_dr, tarr_dr, 1e9*ones(nin,1,'single'), 1.0, 1.0, cfg.theta_max_deg, cfg.theta_tap_deg));

[ths_sr, thr_sr, tarr_sr, TS_sray] = v3.precomp_dsa_ray_geom(Xin(:), Zin(:), z_in, x_in, vmig_in_2d, src_z_vec, 20.0, ...
    xs, xr_lo, xr_hi, phi_soft(:), F.T, F.ts, Zi(:), Xi(:), P.nz, P.nx, P.dx, cfg.arr_taper_m);
w_sray = double(v3.dsa_nyquist_weights_exact(ths_sr, thr_sr, tarr_sr, 1e9*ones(nin,1,'single'), 1.0, 1.0, cfg.theta_max_deg, cfg.theta_tap_deg));
clear F

% Helper to compute est_eb_v2 inverse SNR in each geometry domain
geoms = struct( ...
    'SA',         struct('w', w_sa,   'TS', double(TS_sa)), ...
    'DSA',        struct('w', w_dsa,  'TS', double(TS_dsa)), ...
    'SoftDSA',    struct('w', w_sdsa, 'TS', double(TS_sdsa)), ...
    'DSARay',     struct('w', w_dray, 'TS', double(TS_dray)), ...
    'SoftDSARay', struct('w', w_sray, 'TS', double(TS_sray)));
gnames = fieldnames(geoms);

for ig = 1:numel(gnames)
    gn = gnames{ig}; wg = geoms.(gn).w;
    It = zeros(nin, nf, 'single'); If1 = It; If3 = It;
    for jf = 1:nf
        ct = double(Cs_sig_all(:,:,jf)) + double(Cs_nu_all(:,:,jf));
        cb = double(Cs_b1_all(:,:,jf));
        It(:,jf)  = single(real(sum(wg .* ct, 2)));
        If1(:,jf) = single(real(sum(wg .* cb, 2)));
        If3(:,jf) = single(real(sum((wg .* ct) .* sgn_B300, 2)));
    end
    n_eff = median((sum(wg, 2).^2) ./ max(sum(wg.^2, 2), 1e-12));
    [iv1, iv3] = v2.band_inv_snr_hann(It, If1, If3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [iv_eb, ~, ~] = v2.est_eb_v2(iv1, iv3, n_eff, 1e-3);
    geoms.(gn).iv_eb = iv_eb;
    w_sum = max(sum(wg, 2), 1e-12);
    geoms.(gn).mu_ts = sum(wg .* geoms.(gn).TS, 2) ./ w_sum;
    geoms.(gn).dts   = geoms.(gn).TS - geoms.(gn).mu_ts;
    % Improve-5: Spatial-gradient Q-boundary sigma prior (sig0=0.447, sig_x=150m, cap=0.80)
    geoms.(gn).sig_sp = v3.spatial_sigma_prior(geoms.(gn).mu_ts, P.nzi, P.nxi, P.dx, 0.447, 150.0, 0.80);
end
clear Cs_b1_all
fprintf('  Spatial sigma_eff (SoftDSARay) in W_deep: med=%.3f, p90=%.3f, max=%.3f\n', ...
    median(geoms.SoftDSARay.sig_sp(w_deep_mask)), prctile(geoms.SoftDSARay.sig_sp(w_deep_mask), 90), max(geoms.SoftDSARay.sig_sp(w_deep_mask)));

% Evaluate all 11 methods (2-moment architecture, unified f_ref=25 Hz, est_eb_v2)
mnames = {'RAW_R0', 'DSA_R0', 'SoftDSARay_R0', ...
          'DSA_W1b_25', 'DSA_PH_25', ...
          'SA_UQW1b_v2', 'DSA_UQW1b_v2', 'SoftDSA_UQW1b_v2', 'DSARay_UQW1b_v2', 'SoftDSARay_UQW1b_v2', ...
          'DSA_SpatialUQ_v3', 'SoftDSARay_SpatialUQ_v3'};
r0_only = {'RAW_R0', 'DSA_R0', 'SoftDSARay_R0'};

IS = struct(); IN = struct();
for k = 1:numel(mnames)
    nc = 1 + (nm-1)*~ismember(mnames{k}, r0_only);
    IS.(mnames{k}) = zeros(nin, nc); IN.(mnames{k}) = zeros(nin, nc);
end

xmax = 1.05 * max(max(TS_sa(:)), max(double(TS_sray(:)))) / min(ms) + 1e-6;
xg = single(linspace(0, xmax, 1201));

for jf = 1:nf
    f = freqs(jf);
    Cs_s = double(Cs_sig_all(:,:,jf)); Cs_n = double(Cs_nu_all(:,:,jf));
    IS.RAW_R0 = IS.RAW_R0 + real(sum(Cs_s, 2));
    IN.RAW_R0 = IN.RAW_R0 + real(sum(Cs_n, 2));

    % DSA R0, PH, W1b
    gd = geoms.DSA;
    J0ds = sum(gd.w .* Cs_s, 2); J1ds = sum(gd.dts .* gd.w .* Cs_s, 2);
    J0dn = sum(gd.w .* Cs_n, 2); J1dn = sum(gd.dts .* gd.w .* Cs_n, 2);
    IS.DSA_R0 = IS.DSA_R0 + real(J0ds); IN.DSA_R0 = IN.DSA_R0 + real(J0dn);
    IS.DSA_PH_25  = IS.DSA_PH_25  + eval_2mom_mode(J0ds, J1ds, gd.mu_ts, gd.iv_eb(:,jf), f, ms, 0, 25, xg, s70, 'PH');
    IN.DSA_PH_25  = IN.DSA_PH_25  + eval_2mom_mode(J0dn, J1dn, gd.mu_ts, gd.iv_eb(:,jf), f, ms, 0, 25, xg, s70, 'PH');
    IS.DSA_W1b_25 = IS.DSA_W1b_25 + eval_2mom_mode(J0ds, J1ds, gd.mu_ts, gd.iv_eb(:,jf), f, ms, 0, 25, xg, s70, 'WIENER');
    IN.DSA_W1b_25 = IN.DSA_W1b_25 + eval_2mom_mode(J0dn, J1dn, gd.mu_ts, gd.iv_eb(:,jf), f, ms, 0, 25, xg, s70, 'WIENER');

    % Fixed sig=0.447 across all 5 geometries
    pairs_g = {'SA', 'SA_UQW1b_v2'; 'DSA', 'DSA_UQW1b_v2'; 'SoftDSA', 'SoftDSA_UQW1b_v2'; ...
               'DSARay', 'DSARay_UQW1b_v2'; 'SoftDSARay', 'SoftDSARay_UQW1b_v2'};
    for ip = 1:size(pairs_g, 1)
        gn = pairs_g{ip,1}; mk = pairs_g{ip,2}; g = geoms.(gn);
        J0s = sum(g.w .* Cs_s, 2); J1s = sum(g.dts .* g.w .* Cs_s, 2);
        J0n = sum(g.w .* Cs_n, 2); J1n = sum(g.dts .* g.w .* Cs_n, 2);
        if strcmp(gn, 'SoftDSARay')
            IS.SoftDSARay_R0 = IS.SoftDSARay_R0 + real(J0s);
            IN.SoftDSARay_R0 = IN.SoftDSARay_R0 + real(J0n);
        end
        IS.(mk) = IS.(mk) + double(v2.eval_2moment_uqw1b(J0s, J1s, g.mu_ts, g.iv_eb(:,jf), f, ms, 0.447, 25.0, xg, s70));
        IN.(mk) = IN.(mk) + double(v2.eval_2moment_uqw1b(J0n, J1n, g.mu_ts, g.iv_eb(:,jf), f, ms, 0.447, 25.0, xg, s70));
    end

    % Improve-5: Spatial-UQW1b (on DSA and SoftDSARay)
    IS.DSA_SpatialUQ_v3 = IS.DSA_SpatialUQ_v3 + double(v3.eval_2moment_spatial_sig(J0ds, J1ds, gd.mu_ts, gd.iv_eb(:,jf), f, ms, gd.sig_sp, 25.0, xg, s70));
    IN.DSA_SpatialUQ_v3 = IN.DSA_SpatialUQ_v3 + double(v3.eval_2moment_spatial_sig(J0dn, J1dn, gd.mu_ts, gd.iv_eb(:,jf), f, ms, gd.sig_sp, 25.0, xg, s70));

    gsr = geoms.SoftDSARay;
    J0ss = sum(gsr.w .* Cs_s, 2); J1ss = sum(gsr.dts .* gsr.w .* Cs_s, 2);
    J0sn = sum(gsr.w .* Cs_n, 2); J1sn = sum(gsr.dts .* gsr.w .* Cs_n, 2);
    IS.SoftDSARay_SpatialUQ_v3 = IS.SoftDSARay_SpatialUQ_v3 + double(v3.eval_2moment_spatial_sig(J0ss, J1ss, gsr.mu_ts, gsr.iv_eb(:,jf), f, ms, gsr.sig_sp, 25.0, xg, s70));
    IN.SoftDSARay_SpatialUQ_v3 = IN.SoftDSARay_SpatialUQ_v3 + double(v3.eval_2moment_spatial_sig(J0sn, J1sn, gsr.mu_ts, gsr.iv_eb(:,jf), f, ms, gsr.sig_sp, 25.0, xg, s70));
end

ref_2d = core.prep_image(I_ref, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_hf = core.highpass_kz(ref_2d, P.dx, 10.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf = log10(rms_w(ref_2d, W_targ) / max(rms_w(ref_2d, W_flank), 1e-30));

out = struct('model', mname, 'q_err_desc', q_err_desc, 'm', ms, 'methods', struct(), 'elapsed_s', 0);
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
    fprintf('  %-24s | E1=%.4f (min=%.3f) | HF=%.4f | Eamp=%.4f | SNR=%+.2f dB\n', ...
        key, mean(e1), min(e1), mean(e1h), mean(eamp), mean(snr));
end
out.elapsed_s = toc(t0_all);
end

function Img_f = eval_2mom_mode(J0, J1, mu_tr, iv_f, f, ms, sig, fref, xg, s70, mode)
nm = numel(ms); nin = numel(J0); Img_f = zeros(nin, nm);
dxg = double(xg(2) - xg(1)); ntab = numel(xg);
T = uq_tab(f, double(xg), sig, fref); ivs = double(iv_f(:)); s70d = double(s70);
ta = T.A(:); tc = T.C(:); tp = T.P(:);
for im = 1:nm
    u0 = (double(mu_tr(:)) / ms(im)) / dxg; up = min(u0 + 1.0, ntab - 1.001);
    H0 = eval_h(ta, tc, tp, u0, ivs, s70d, mode);
    Hp = eval_h(ta, tc, tp, up, ivs, s70d, mode);
    dH = (Hp - H0) / dxg;
    Img_f(:, im) = real(H0 .* double(J0(:)) + (1.0/ms(im)) * dH .* double(J1(:)));
end
end

function H = eval_h(ta, tc, tp, u, ivs, s70, mode)
u = u(:); i0 = min(max(floor(u), 0), numel(ta) - 2); ww = u - i0; idx = i0 + 1;
A = ta(idx).*(1-ww) + ta(idx+1).*ww;
C = tc(idx).*(1-ww) + tc(idx+1).*ww;
P = tp(idx).*(1-ww) + tp(idx+1).*ww;
if strcmp(mode, 'PH'), H = P; else, H = (A + s70*P.*C + P.*ivs) ./ (1 + s70*C + ivs); end
end

function V = extract_bp(Dmat, L, U, Pp, Qq, R, irec, lin, N, ns, dx)
b = zeros(N, ns); b(irec, :) = Dmat;
Vf = -(R \ (Pp' * (L' \ (U' \ (Qq' * b))))) / dx^2; V = Vf(lin, :);
end
