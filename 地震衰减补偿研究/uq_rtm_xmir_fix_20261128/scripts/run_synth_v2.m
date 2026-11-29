function run_synth_v2(model_filter)
% WP2 & WP3 (Round-2 Pre-Registered): S1-S6 Head-to-Head Showdown (18 Methods)
%   - Exact pre-freeze 34-freq smoke-calibrated snr_db (cal_seed=20261699, target +4.0 dB)
%   - Brand-new unseen evaluation seeds 20261601-20261606
%   - Evaluates ALL 18 methods for BOTH Noise-Free (m=1) Oracle AND Noisy All-m W_deep:
%       Acoustic R0 (4)          : RAW_R0, DSA_Str_R0, DSA_Bent_v1_R0, SoftDSABent_v2_R0
%       True Wave-Eq Q-RTM (8)   : WE_Q_Adj, WE_Q_DispOnly, DSA_WE_DispOnly, WE_QRTM_Unreg,
%                                  WE_QRTM_ZhuLP, WE_QRTM_Reg, DSA_WE_QRTM_Reg, DSA_WE_QRTM_W1b
%       Acoustic Ray UQ/Det (5)  : DSA_Str_IQ70_25, DSA_Str_UQW1b_25, DSA_Bent_v1_UQW1b_25,
%                                  SoftDSABent_v2_W1b_25, SoftDSABent_v2_UQW1b_25
%       Wave-Eq + UQ Hybrid (1)  : WE_Disp_UQW1b_25

if nargin < 1, model_filter = {}; end
if ischar(model_filter) || isstring(model_filter), model_filter = {char(model_filter)}; end
maxNumCompThreads(16);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'deps'));
addpath(here);
res_dir = fullfile(root, 'results');
img_dir = fullfile(root, 'cache', 'imgs');
if ~isfolder(res_dir), mkdir(res_dir); end
if ~isfolder(img_dir), mkdir(img_dir); end

core = uq_rtm_xmir_qrtm_v2_core();

all_models = {'S1_Chimney_Base', 'S2_StrongGrad_SteepDip', 'S3_SharpQ_Multipath', ...
              'S4_NonScalar_SpatialQ', 'S5_FD_GSLS_NoInvCrime', 'S6_VolveTwin_ChalkGrad'};
% Pre-freeze 34-freq smoke-calibrated snr_db (target +4.0 dB, cal_seed=20261699)
snr_map = struct( ...
    'S1_Chimney_Base',        0.0, ...
    'S2_StrongGrad_SteepDip', 14.0, ...
    'S3_SharpQ_Multipath',    0.0, ...
    'S4_NonScalar_SpatialQ',  0.0, ...
    'S5_FD_GSLS_NoInvCrime',  3.5, ...
    'S6_VolveTwin_ChalkGrad', 3.5);

if isempty(model_filter), run_list = all_models; else, run_list = model_filter; end

for im = 1:numel(run_list)
    mname = run_list{im};
    fn = fullfile(res_dir, ['synth_' mname '.json']);
    if isfile(fn)
        fprintf('Skipping %s (already exists: %s)\n', mname, fn);
        continue;
    end
    res = run_one_model(mname, snr_map.(mname), core, root, img_dir);
    fid = fopen(fn, 'w'); fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char'); fclose(fid);
    fprintf('Saved %s (total %.1fs)\n\n', fn, res.elapsed_s);
end
end

function out = run_one_model(mname, snr_db, core, root, img_dir)
t_all = tic;
[P, v_true, v_mig, Q_true, Q_mig_base, rec_mask, W_targ, W_flank, ms, seed, q_desc, cfg_preset] = build_synth_model_v2(mname, core);
cfg = core.default_cfg(cfg_preset);

ns = numel(P.ixs); nr = numel(P.ixr); N = P.nz * P.nx; nm = numel(ms);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2}); lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
isrc = sub2ind([P.nz P.nx], P.izs*ones(1,ns), P.ixs);
irec = sub2ind([P.nz P.nx], P.izs*ones(1,nr), P.ixr);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
xs = P.x(P.ixs); xr = P.x(P.ixr);
xr_lo = arrayfun(@(k) min(xr(rec_mask(:,k))), 1:ns);
xr_hi = arrayfun(@(k) max(xr(rec_mask(:,k))), 1:ns);

iz_w = find(z_in >= 560 & z_in <= 950);
ix_w = find(x_in >= 180 & x_in <= 1420);
w_deep_mask = (Zin(:) >= 560 & Zin(:) <= 950) & (Xin(:) >= 180 & Xin(:) <= 1420);
ovb_z = find(z_in >= 180 & z_in <= 520);
ovb_x = find(x_in >= 180 & x_in <= 1420);

freqs = 4.0:1.0:37.0; nf = numel(freqs);
fref = 25.0; fpeak = 22.0; sig = cfg.sig; s70 = gain_s(70);
m1_idx = find(abs(ms - 1.0) < 1e-9, 1);

rng(seed, 'twister');
corr_sig = 5.0; rc = ceil(3*corr_sig); g_nc = exp(-0.5*((-rc:rc)'/corr_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));
is_fd_s5 = strcmp(mname, 'S5_FD_GSLS_NoInvCrime');

if is_fd_s5
    S_fd = load(fullfile(root, 'cache', 's5_fd_gsls_gathers.mat'));
    D_el_all  = S_fd.D_el_all;
    D_vi_all  = S_fd.D_vi_all;
    W_src_vec = S_fd.W_src_vec;
    [~, jf22] = min(abs(freqs - 22.0));
    sig_n = sqrt(mean(abs(double(D_vi_all(:,:,jf22))).^2, 'all')) * 10^(-snr_db/20);
else
    W_src_vec = (freqs(:)/fpeak).^2 .* exp(-(freqs(:)/fpeak).^2);
    W22 = exp(-1.0); b22 = zeros(N, ns); b22(sub2ind([N ns], isrc, 1:ns)) = -W22 / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, 22, P));
    Ub = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b22); Dbg22 = Ub(irec,:); clear Ub Lm Um Pm Qm Rm
    vc22 = core.make_visco_vel(v_true, Q_true, 22, fref, P.npml, 'att', 1.0);
    [Lv,Uv,Pv,Qv,Rv] = lu(core.helm_op_visco(vc22, v_true, 22, P));
    Uv22 = core.solve_helm_shot(Lv,Uv,Pv,Qv,Rv, b22); Dcal = (Uv22(irec,:) - Dbg22) .* rec_mask; clear Uv22 Lv Uv Pv Qv Rv
    sig_n = sqrt(mean(abs(Dcal(rec_mask)).^2)) * 10^(-snr_db/20);
    D_vi_all = zeros(nr, ns, nf, 'single');
end
N_f_all = zeros(nr, ns, nf, 'single');

% Eikonal traveltime F_T and single-leg attenuation F_ts (using Q_mig_base)
s_mig = 1.0 ./ v_mig; eps_q = 0.5;
F_T = zeros(P.nz, P.nx, ns, 'single'); F_ts = F_T;
for k = 1:ns
    F_T(:,:,k)  = single(eikonal_fs(s_mig, P.dx, P.izs, P.ixs(k)));
    F_ts(:,:,k) = single((eikonal_fs(s_mig.*(1+eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k)) - ...
                          eikonal_fs(s_mig.*(1-eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k))) / (2*eps_q));
end

rng(seed + 1,   'twister'); EPS_B1   = 2*(rand(nr, ns) > 0.5) - 1;
rng(seed + 300, 'twister'); sgn_B300 = 2*(rand(1, ns)  > 0.5) - 1;

%% PHASE 1: Data Generation & Acoustic RTM Wavefields (1 LU / freq!)
t_ac = tic;
Cs_sig_all = zeros(nin, ns, nf, 'single');
Cs_nu_all  = zeros(nin, ns, nf, 'single');
Cs_b1_all  = zeros(nin, ns, nf, 'single');
I_ref = zeros(nin, 1); I_R0_tot = zeros(nin, 1);

for jf = 1:nf
    f = freqs(jf); w = 2*pi*f;
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src_vec(jf) / P.dx^2;

    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src); D_bg = U_bg(irec,:);
    Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg

    if is_fd_s5
        D_el = double(D_el_all(:,:,jf));
        D_vi = double(D_vi_all(:,:,jf));
    else
        [Le,Ue,Pe,Qe,Re] = lu(core.helm_op_visco(v_true, v_true, f, P));
        U_el = core.solve_helm_shot(Le,Ue,Pe,Qe,Re, b_src); D_el = (U_el(irec,:) - D_bg) .* rec_mask; clear U_el Le Ue Pe Qe Re
        vc_t = core.make_visco_vel(v_true, Q_true, f, fref, P.npml, 'att', 1.0);
        [Lv,Uv,Pv,Qv,Rv] = lu(core.helm_op_visco(vc_t, v_true, f, P));
        U_vi = core.solve_helm_shot(Lv,Uv,Pv,Qv,Rv, b_src); D_vi = (U_vi(irec,:) - D_bg) .* rec_mask; clear U_vi Lv Uv Pv Qv Rv
        D_vi_all(:,:,jf) = single(D_vi);
    end

    N_f = conv2(g_nc, 1, sig_n * (1/sqrt(2)) * (randn(nr, ns) + 1i*randn(nr, ns)), 'same') .* rec_mask;
    N_f_all(:,:,jf) = single(N_f);

    b_el = zeros(N,ns); b_el(irec,:) = D_el;               V_el = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_el, P.dx);
    b_vi = zeros(N,ns); b_vi(irec,:) = D_vi;               V_vi = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_vi, P.dx);
    b_nu = zeros(N,ns); b_nu(irec,:) = N_f;                V_nu = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_nu, P.dx);
    b_b1 = zeros(N,ns); b_b1(irec,:) = (D_vi + N_f).*EPS_B1; V_b1 = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_b1, P.dx);
    clear Lm Um Pm Qm Rm b_el b_vi b_nu b_b1

    I_ref = I_ref + real(sum(Us_c .* V_el(lin,:), 2)); clear V_el
    cs = Us_c .* V_vi(lin,:); cn = Us_c .* V_nu(lin,:); cb = Us_c .* V_b1(lin,:);
    Cs_sig_all(:,:,jf) = single(cs); Cs_nu_all(:,:,jf) = single(cn); Cs_b1_all(:,:,jf) = single(cb);
    I_R0_tot = I_R0_tot + real(sum(cs + cn, 2));
end
time_acoustic_mig = toc(t_ac);

%% PHASE 2: Blind Dip + Straight-Ray vs v1 Bent-Ray vs Upgraded v2 Soft-DSA-Bent
R0_2d = core.prep_image(I_R0_tot, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[phi_eff, c_st] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);

[w_str, TS_str, xm_str] = core.build_dsa_str( ...
    Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff(:), ...
    F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);

cfg_v1 = cfg;
if strcmp(cfg_preset, 'synth_volve_twin'), cfg_v1.inc_max_v1_override = true; end
[w_v1, TS_v1, db_v1] = core.build_dsa_bent_v1( ...
    v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, F_T, F_ts, cfg_v1);

[w_v2, TS_v2, db_v2] = core.build_dsa_bent_v2( ...
    v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, c_st, F_T, F_ts, cfg);

wd_mat = repmat(w_deep_mask, 1, ns);
act_wd = wd_mat & ((w_str > 0.1) | (w_v2 > 0.1)) & (~db_v2.turned);
dxmir_wd = abs(double(db_v2.xmir(act_wd)) - double(xm_str(act_wd)));
dts_wd   = abs(double(TS_v2(act_wd)) - double(TS_str(act_wd))) * 1e3;
neff_str = (sum(double(w_str), 2).^2) ./ max(sum(double(w_str).^2, 2), 1e-12);
neff_v1  = (sum(double(w_v1),  2).^2) ./ max(sum(double(w_v1).^2,  2), 1e-12);
neff_v2  = (sum(double(w_v2),  2).^2) ./ max(sum(double(w_v2).^2,  2), 1e-12);

xmir_stats = struct( ...
    'W_deep_med_dxmir_m', median(dxmir_wd), 'W_deep_p90_dxmir_m', prctile(dxmir_wd, 90), ...
    'W_deep_gate_flip_pct', mean((w_str(wd_mat) > 0.5) ~= (w_v2(wd_mat) > 0.5)) * 100, ...
    'W_deep_med_dts_ms', median(dts_wd), 'W_deep_p90_dts_ms', prctile(dts_wd, 90), ...
    'W_deep_turned_pct', mean(db_v2.turned(wd_mat)) * 100, ...
    'W_deep_med_neff_str', median(neff_str(w_deep_mask)), ...
    'W_deep_med_neff_v1',  median(neff_v1(w_deep_mask)), ...
    'W_deep_med_neff_v2',  median(neff_v2(w_deep_mask)));
dip_stats = struct('med_abs_phi_deg', median(abs(rad2deg(phi_eff(w_deep_mask)))), ...
                   'p90_abs_phi_deg', prctile(abs(rad2deg(phi_eff(w_deep_mask))), 90), ...
                   'med_coh', median(c_st(w_deep_mask)));

% Blind noise priors: B1, legacy v1 raw B300, and upgraded est_eb_v2 (finite-fold debiased EB)
I_str_t = zeros(nin,nf,'single'); I_str_f1 = I_str_t; I_str_f3 = I_str_t;
I_v1_s  = I_str_t; I_v1_n = I_str_t; I_v1_t = I_str_t; I_v1_f3 = I_str_t;
I_v2_s  = I_str_t; I_v2_n = I_str_t; I_v2_t = I_str_t; I_v2_f1 = I_str_t; I_v2_f3 = I_str_t;
w_str_d = double(w_str); w_v1_d = double(w_v1); w_v2_d = double(w_v2);

for jf = 1:nf
    cs = double(Cs_sig_all(:,:,jf)); cn = double(Cs_nu_all(:,:,jf)); ct = cs + cn; cb = double(Cs_b1_all(:,:,jf));
    I_str_t(:,jf)  = single(real(sum(w_str_d.*ct, 2)));
    I_str_f1(:,jf) = single(real(sum(w_str_d.*cb, 2)));
    I_str_f3(:,jf) = single(real(sum((w_str_d.*ct).*sgn_B300, 2)));

    I_v1_s(:,jf)   = single(real(sum(w_v1_d.*cs, 2)));
    I_v1_n(:,jf)   = single(real(sum(w_v1_d.*cn, 2)));
    I_v1_t(:,jf)   = single(real(sum(w_v1_d.*ct, 2)));
    I_v1_f3(:,jf)  = single(real(sum((w_v1_d.*ct).*sgn_B300, 2)));

    I_v2_s(:,jf)   = single(real(sum(w_v2_d.*cs, 2)));
    I_v2_n(:,jf)   = single(real(sum(w_v2_d.*cn, 2)));
    I_v2_t(:,jf)   = single(real(sum(w_v2_d.*ct, 2)));
    I_v2_f1(:,jf)  = single(real(sum(w_v2_d.*cb, 2)));
    I_v2_f3(:,jf)  = single(real(sum((w_v2_d.*ct).*sgn_B300, 2)));
end
clear Cs_b1_all

[iv_str_eb, ~]       = core.band_inv_snr_eb_v2(I_str_t, I_str_f1, I_str_f3, neff_str, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_v1_b3             = core.band_inv_snr(I_v1_t, I_v1_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_tr_v1             = core.true_inv_snr(I_v1_s, I_v1_n,  freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_v2_b1             = core.band_inv_snr(I_v2_t, I_v2_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_v2_b3             = core.band_inv_snr(I_v2_t, I_v2_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[iv_v2_eb, w_eb_med] = core.band_inv_snr_eb_v2(I_v2_t, I_v2_f1, I_v2_f3, neff_v2, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_tr_v2             = core.true_inv_snr(I_v2_s, I_v2_n,  freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);

fa = (freqs >= 10.0 & freqs <= 35.0);
l2e = @(e, t) median(arrayfun(@(j) median(log2(max(double(e(w_deep_mask,j)),1e-6)./max(double(t(w_deep_mask,j)),1e-6))), find(fa)));
noise_acc = struct( ...
    'DSA_B1_log2err',      l2e(iv_v2_b1, iv_tr_v2), ...
    'DSA_v1_B300_log2err', l2e(iv_v1_b3, iv_tr_v1), ...
    'DSA_v2_B300_log2err', l2e(iv_v2_b3, iv_tr_v2), ...
    'DSA_EBv2_log2err',    l2e(iv_v2_eb, iv_tr_v2), ...
    'w_eb_med',            w_eb_med);

fprintf('=== Round-2 %s (%s, snr_db=%+.1f dB, seed=%d) ===\n', mname, q_desc, snr_db, seed);
fprintf('  n_eff (W_deep): Str=%.1f | v1=%.1f | v2=%.1f | Noise log2err: B1=%+.2f | v1_B300=%+.2f | EBv2=%+.2f (w_EB=%.2f)\n', ...
    xmir_stats.W_deep_med_neff_str, xmir_stats.W_deep_med_neff_v1, xmir_stats.W_deep_med_neff_v2, ...
    noise_acc.DSA_B1_log2err, noise_acc.DSA_v1_B300_log2err, noise_acc.DSA_EBv2_log2err, w_eb_med);

%% PHASE 3: Evaluate All 18 Methods (Acoustic Ray Ladder first)
mnames = { ...
    'RAW_R0', 'DSA_Str_R0', 'DSA_Bent_v1_R0', 'SoftDSABent_v2_R0', ...
    'WE_Q_Adj', 'WE_Q_DispOnly', 'DSA_WE_DispOnly', ...
    'WE_QRTM_Unreg', 'WE_QRTM_ZhuLP', 'WE_QRTM_Reg', ...
    'DSA_WE_QRTM_Reg', 'DSA_WE_QRTM_W1b', ...
    'DSA_Str_IQ70_25', 'DSA_Str_UQW1b_25', 'DSA_Bent_v1_UQW1b_25', ...
    'SoftDSABent_v2_W1b_25', 'SoftDSABent_v2_UQW1b_25', 'WE_Disp_UQW1b_25'};
r0_list = {'RAW_R0', 'DSA_Str_R0', 'DSA_Bent_v1_R0', 'SoftDSABent_v2_R0'};

IS = struct(); IN = struct(); IS_nf0 = struct();
for k = 1:numel(mnames)
    nc = 1 + (nm - 1) * ~ismember(mnames{k}, r0_list);
    IS.(mnames{k}) = zeros(nin, nc);
    IN.(mnames{k}) = zeros(nin, nc);
    IS_nf0.(mnames{k}) = zeros(nin, 1);
end

t_uq_eval = tic;
xmax = 1.05 * max([max(double(TS_str(:))), max(double(TS_v1(:))), max(double(TS_v2(:)))]) / min(ms);
xg = linspace(0, xmax, 1201); dxg = xg(2);
TS_str_d = double(TS_str); TS_v1_d = double(TS_v1); TS_v2_d = double(TS_v2);

for jf = 1:nf
    f = freqs(jf);
    Cs_s = double(Cs_sig_all(:,:,jf)); Cs_n = double(Cs_nu_all(:,:,jf));
    T0_25 = uq_tab(f, xg, 0, fref);
    T1_25 = uq_tab(f, xg, sig, fref);

    IS.RAW_R0            = IS.RAW_R0            + real(sum(Cs_s, 2));           IN.RAW_R0            = IN.RAW_R0            + real(sum(Cs_n, 2));
    IS.DSA_Str_R0        = IS.DSA_Str_R0        + real(sum(w_str_d .* Cs_s, 2)); IN.DSA_Str_R0        = IN.DSA_Str_R0        + real(sum(w_str_d .* Cs_n, 2));
    IS.DSA_Bent_v1_R0    = IS.DSA_Bent_v1_R0    + real(sum(w_v1_d  .* Cs_s, 2)); IN.DSA_Bent_v1_R0    = IN.DSA_Bent_v1_R0    + real(sum(w_v1_d  .* Cs_n, 2));
    IS.SoftDSABent_v2_R0 = IS.SoftDSABent_v2_R0 + real(sum(w_v2_d  .* Cs_s, 2)); IN.SoftDSABent_v2_R0 = IN.SoftDSABent_v2_R0 + real(sum(w_v2_d  .* Cs_n, 2));

    ivs = double(iv_str_eb(:, jf));
    iv1 = double(iv_v1_b3(:, jf));
    iv2 = double(iv_v2_eb(:, jf));

    for im = 1:nm
        % Straight-Ray
        u = (TS_str_d / ms(im)) / dxg; i0 = min(floor(u), numel(xg)-2); ww = u - i0; i0 = i0 + 1;
        it = @(tb) tb(i0).*(1-ww) + tb(i0+1).*ww;
        A0 = it(T0_25.A); C0 = it(T0_25.C); P0 = it(T0_25.P);
        A1 = it(T1_25.A); C1 = it(T1_25.C); P1 = it(T1_25.P);
        Hiq_s = (A0 + s70*P0.*C0) ./ (1 + s70*C0);
        Huq_s = (A1 + s70*P1.*C1 + P1.*ivs) ./ (1 + s70*C1 + ivs);
        IS.DSA_Str_IQ70_25(:,im)  = IS.DSA_Str_IQ70_25(:,im)  + real(sum((w_str_d .* Hiq_s) .* Cs_s, 2));
        IN.DSA_Str_IQ70_25(:,im)  = IN.DSA_Str_IQ70_25(:,im)  + real(sum((w_str_d .* Hiq_s) .* Cs_n, 2));
        IS.DSA_Str_UQW1b_25(:,im) = IS.DSA_Str_UQW1b_25(:,im) + real(sum((w_str_d .* Huq_s) .* Cs_s, 2));
        IN.DSA_Str_UQW1b_25(:,im) = IN.DSA_Str_UQW1b_25(:,im) + real(sum((w_str_d .* Huq_s) .* Cs_n, 2));
        if im == m1_idx
            IS_nf0.DSA_Str_UQW1b_25 = IS_nf0.DSA_Str_UQW1b_25 + real(sum((w_str_d .* ((A1 + s70*P1.*C1)./(1 + s70*C1))) .* Cs_s, 2));
        end

        % Legacy v1 Bent-Ray (exact 2026-11-26 baseline: v1 geom + raw B300)
        u = (TS_v1_d / ms(im)) / dxg; i0 = min(floor(u), numel(xg)-2); ww = u - i0; i0 = i0 + 1;
        it = @(tb) tb(i0).*(1-ww) + tb(i0+1).*ww;
        A1 = it(T1_25.A); C1 = it(T1_25.C); P1 = it(T1_25.P);
        Huq_v1 = (A1 + s70*P1.*C1 + P1.*iv1) ./ (1 + s70*C1 + iv1);
        IS.DSA_Bent_v1_UQW1b_25(:,im) = IS.DSA_Bent_v1_UQW1b_25(:,im) + real(sum((w_v1_d .* Huq_v1) .* Cs_s, 2));
        IN.DSA_Bent_v1_UQW1b_25(:,im) = IN.DSA_Bent_v1_UQW1b_25(:,im) + real(sum((w_v1_d .* Huq_v1) .* Cs_n, 2));
        if im == m1_idx
            IS_nf0.DSA_Bent_v1_UQW1b_25 = IS_nf0.DSA_Bent_v1_UQW1b_25 + real(sum((w_v1_d .* ((A1 + s70*P1.*C1)./(1 + s70*C1))) .* Cs_s, 2));
        end

        % Upgraded v2 Soft-DSA-Bent + est_eb_v2
        u = (TS_v2_d / ms(im)) / dxg; i0 = min(floor(u), numel(xg)-2); ww = u - i0; i0 = i0 + 1;
        it = @(tb) tb(i0).*(1-ww) + tb(i0+1).*ww;
        A0 = it(T0_25.A); C0 = it(T0_25.C); P0 = it(T0_25.P);
        A1 = it(T1_25.A); C1 = it(T1_25.C); P1 = it(T1_25.P);
        Hw1_v2 = (A0 + s70*P0.*C0 + P0.*iv2) ./ (1 + s70*C0 + iv2);
        Huq_v2 = (A1 + s70*P1.*C1 + P1.*iv2) ./ (1 + s70*C1 + iv2);
        IS.SoftDSABent_v2_W1b_25(:,im)   = IS.SoftDSABent_v2_W1b_25(:,im)   + real(sum((w_v2_d .* Hw1_v2) .* Cs_s, 2));
        IN.SoftDSABent_v2_W1b_25(:,im)   = IN.SoftDSABent_v2_W1b_25(:,im)   + real(sum((w_v2_d .* Hw1_v2) .* Cs_n, 2));
        IS.SoftDSABent_v2_UQW1b_25(:,im) = IS.SoftDSABent_v2_UQW1b_25(:,im) + real(sum((w_v2_d .* Huq_v2) .* Cs_s, 2));
        IN.SoftDSABent_v2_UQW1b_25(:,im) = IN.SoftDSABent_v2_UQW1b_25(:,im) + real(sum((w_v2_d .* Huq_v2) .* Cs_n, 2));
        if im == m1_idx
            IS_nf0.SoftDSABent_v2_W1b_25   = IS_nf0.SoftDSABent_v2_W1b_25   + real(sum((w_v2_d .* ((A0 + s70*P0.*C0)./(1 + s70*C0))) .* Cs_s, 2));
            IS_nf0.SoftDSABent_v2_UQW1b_25 = IS_nf0.SoftDSABent_v2_UQW1b_25 + real(sum((w_v2_d .* ((A1 + s70*P1.*C1)./(1 + s70*C1))) .* Cs_s, 2));
        end
    end
end
clear Cs_sig_all Cs_nu_all
time_uq_eval = toc(t_uq_eval);

%% PHASE 4: True Viscoacoustic Wave-Equation Q-RTM Showdown (9 WE methods, fair v2+EBv2!)
[xs_sort, ord_xs] = sort(xs(:));
xm_v2_cl = min(max(double(db_v2.xmir), xs_sort(1)), xs_sort(end));
q_rec = interp1(xs_sort, 1:ns, xm_v2_cl);
k0_rec = min(floor(q_rec), ns - 1); ww_rec = q_rec - k0_rec;
row_v = repmat((1:nin)', 1, ns);
idx_r0 = sub2ind([nin ns], row_v, ord_xs(k0_rec));
idx_r1 = sub2ind([nin ns], row_v, ord_xs(k0_rec + 1));

w_lp_vec = core.cos_taper(28.0 - freqs, 0.0, 10.0);
xg_we = linspace(0, 0.35, 1401); dxg_we = xg_we(2);
t_we = tic;
we_lu_counts = struct('WE_Q_Adj', 0, 'WE_Q_DispOnly', 0, 'WE_QRTM_Unreg', 0, 'WE_QRTM_ZhuLP_extra', 0);

for im = 1:nm
    Q_est = ms(im) * Q_mig_base;
    t_m = tic;
    I_wed_t = zeros(nin, nf, 'single'); I_wed_f1 = I_wed_t; I_wed_f3 = I_wed_t;
    Cs_ds_all = zeros(nin, ns, nf, 'single'); Cs_dn_all = Cs_ds_all;
    Cs_cs_all = zeros(nin, ns, nf, 'single'); Cs_cn_all = Cs_cs_all;
    bWE2_all  = zeros(nin, ns, nf, 'single');

    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f;
        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src_vec(jf) / P.dx^2;
        D_vi = double(D_vi_all(:,:,jf)); N_f = double(N_f_all(:,:,jf));
        b_vi = zeros(N, ns); b_vi(irec,:) = D_vi;
        b_nu = zeros(N, ns); b_nu(irec,:) = N_f;
        b_b1 = zeros(N, ns); b_b1(irec,:) = (D_vi + N_f) .* EPS_B1;

        % 1) Dispersive-only Viscoacoustic Wave Equation A_disp
        vc_d = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'disp', 0.0);
        [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_d, v_mig, f, P));
        we_lu_counts.WE_Q_DispOnly = we_lu_counts.WE_Q_DispOnly + 1;
        Us_d_in = core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd, b_src); Us_d_in = Us_d_in(lin, :);
        Us_d = conj(Us_d_in) * w^2;
        Vd_s  = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_vi, P.dx);
        Vd_n  = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_nu, P.dx);
        Vd_b1 = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_b1, P.dx);
        clear Ld Ud Pd Qd Rd

        cds = Us_d .* Vd_s(lin,:); cdn = Us_d .* Vd_n(lin,:); cdb1 = Us_d .* Vd_b1(lin,:);
        clear Vd_s Vd_n Vd_b1 Us_d
        IS.WE_Q_DispOnly(:,im)   = IS.WE_Q_DispOnly(:,im)   + real(sum(cds, 2));
        IN.WE_Q_DispOnly(:,im)   = IN.WE_Q_DispOnly(:,im)   + real(sum(cdn, 2));
        IS.DSA_WE_DispOnly(:,im) = IS.DSA_WE_DispOnly(:,im) + real(sum(w_v2_d .* cds, 2));
        IN.DSA_WE_DispOnly(:,im) = IN.DSA_WE_DispOnly(:,im) + real(sum(w_v2_d .* cdn, 2));
        cdt_b = w_v2_d .* (cds + cdn);
        I_wed_t(:,jf)  = single(real(sum(cdt_b, 2)));
        I_wed_f1(:,jf) = single(real(sum(w_v2_d .* cdb1, 2)));
        I_wed_f3(:,jf) = single(real(sum(cdt_b .* sgn_B300, 2))); clear cdt_b cdb1
        Cs_ds_all(:,:,jf) = single(real(cds)); Cs_dn_all(:,:,jf) = single(real(cdn));

        % 2) Attenuating Adjoint A_att (also yields exact finite-freq wave-eq envelope b_WE2)
        vc_a = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'att', 1.0);
        [La,Ua,Pa,Qa,Ra] = lu(core.helm_op_visco(vc_a, v_mig, f, P));
        we_lu_counts.WE_Q_Adj = we_lu_counts.WE_Q_Adj + 1;
        Us_a_in = core.solve_helm_shot(La,Ua,Pa,Qa,Ra, b_src); Us_a_in = Us_a_in(lin, :);
        Us_a = conj(Us_a_in) * w^2;
        Va_s = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_vi, P.dx);
        Va_n = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_nu, P.dx);
        clear La Ua Pa Qa Ra
        IS.WE_Q_Adj(:,im) = IS.WE_Q_Adj(:,im) + real(sum(Us_a .* Va_s(lin,:), 2));
        IN.WE_Q_Adj(:,im) = IN.WE_Q_Adj(:,im) + real(sum(Us_a .* Va_n(lin,:), 2));
        clear Us_a Va_s Va_n

        b_S = zeros(nin, ns);
        for ks = 1:ns
            pa = movmean(movmean(reshape(abs(Us_a_in(:,ks)).^2, P.nzi, P.nxi), 3, 1), 3, 2);
            pd = movmean(movmean(reshape(abs(Us_d_in(:,ks)).^2, P.nzi, P.nxi), 3, 1), 3, 2);
            b_S(:,ks) = min(max(sqrt(pa(:) ./ max(pd(:), 1e-30)), 1e-4), 1.0);
        end
        clear Us_a_in Us_d_in
        b_R = (1 - ww_rec) .* b_S(idx_r0) + ww_rec .* b_S(idx_r1);
        b_WE2 = min(max(b_S .* b_R, 1e-5), 1.0);
        bWE2_all(:,:,jf) = single(b_WE2);

        % 3) Compensated True Viscoacoustic Q-RTM A_comp
        vc_c = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'comp', 1.0);
        [Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_c, v_mig, f, P));
        we_lu_counts.WE_QRTM_Unreg = we_lu_counts.WE_QRTM_Unreg + 1;
        Us_c = conj(core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src)); Us_c = Us_c(lin,:) * w^2;
        Vc_s = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_vi, P.dx);
        Vc_n = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_nu, P.dx);
        clear Lc Uc Pc Qc Rc
        ccs = Us_c .* Vc_s(lin,:); ccn = Us_c .* Vc_n(lin,:); clear Us_c Vc_s Vc_n
        Cs_cs_all(:,:,jf) = single(real(ccs)); Cs_cn_all(:,:,jf) = single(real(ccn));
        IS.WE_QRTM_Unreg(:,im) = IS.WE_QRTM_Unreg(:,im) + real(sum(ccs, 2));
        IN.WE_QRTM_Unreg(:,im) = IN.WE_QRTM_Unreg(:,im) + real(sum(ccn, 2));

        % 4) Zhu et al. (2014) Frequency-Tapered Stabilized True Q-RTM
        wl = w_lp_vec(jf);
        if wl >= 1.0 - 1e-9
            IS.WE_QRTM_ZhuLP(:,im) = IS.WE_QRTM_ZhuLP(:,im) + real(sum(ccs, 2));
            IN.WE_QRTM_ZhuLP(:,im) = IN.WE_QRTM_ZhuLP(:,im) + real(sum(ccn, 2));
        elseif wl <= 1e-9
            IS.WE_QRTM_ZhuLP(:,im) = IS.WE_QRTM_ZhuLP(:,im) + real(sum(cds, 2));
            IN.WE_QRTM_ZhuLP(:,im) = IN.WE_QRTM_ZhuLP(:,im) + real(sum(cdn, 2));
        else
            vc_z = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'comp', wl);
            [Lz,Uz,Pz,Qz,Rz] = lu(core.helm_op_visco(vc_z, v_mig, f, P));
            we_lu_counts.WE_QRTM_ZhuLP_extra = we_lu_counts.WE_QRTM_ZhuLP_extra + 1;
            Us_z = conj(core.solve_helm_shot(Lz,Uz,Pz,Qz,Rz, b_src)); Us_z = Us_z(lin,:)*w^2;
            Vz_s = core.solve_helm_adj(Lz,Uz,Pz,Qz,Rz, b_vi, P.dx);
            Vz_n = core.solve_helm_adj(Lz,Uz,Pz,Qz,Rz, b_nu, P.dx);
            clear Lz Uz Pz Qz Rz
            IS.WE_QRTM_ZhuLP(:,im) = IS.WE_QRTM_ZhuLP(:,im) + real(sum(Us_z .* Vz_s(lin,:), 2));
            IN.WE_QRTM_ZhuLP(:,im) = IN.WE_QRTM_ZhuLP(:,im) + real(sum(Us_z .* Vz_n(lin,:), 2));
            clear Us_z Vz_s Vz_n
        end

        % 5) Wang / Sun-Zhu (2018) Tikhonov Gain-Stabilized True Q-RTM
        b2 = b_WE2.^2; ws_reg = b2 ./ (b2 + s70);
        crs = ws_reg .* ccs + (1 - ws_reg) .* cds;
        crn = ws_reg .* ccn + (1 - ws_reg) .* cdn;
        IS.WE_QRTM_Reg(:,im)     = IS.WE_QRTM_Reg(:,im)     + real(sum(crs, 2));
        IN.WE_QRTM_Reg(:,im)     = IN.WE_QRTM_Reg(:,im)     + real(sum(crn, 2));
        IS.DSA_WE_QRTM_Reg(:,im) = IS.DSA_WE_QRTM_Reg(:,im) + real(sum(w_v2_d .* crs, 2));
        IN.DSA_WE_QRTM_Reg(:,im) = IN.DSA_WE_QRTM_Reg(:,im) + real(sum(w_v2_d .* crn, 2));
    end

    % Fair upgraded est_eb_v2 inverse SNR in WE_Q_DispOnly SoftDSABent_v2 domain!
    [iv_wed_eb, ~] = core.band_inv_snr_eb_v2(I_wed_t, I_wed_f1, I_wed_f3, neff_v2, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);

    for jf = 1:nf
        f = freqs(jf);
        cds = double(Cs_ds_all(:,:,jf)); cdn = double(Cs_dn_all(:,:,jf));
        ccs = double(Cs_cs_all(:,:,jf)); ccn = double(Cs_cn_all(:,:,jf));
        b_WE2 = double(bWE2_all(:,:,jf)); b2 = b_WE2.^2;
        iv_w = double(iv_wed_eb(:, jf));

        ws_w1b = b2 ./ (b2 + s70 + b2 .* iv_w);
        IS.DSA_WE_QRTM_W1b(:,im) = IS.DSA_WE_QRTM_W1b(:,im) + real(sum(w_v2_d .* (ws_w1b .* ccs + (1 - ws_w1b) .* cds), 2));
        IN.DSA_WE_QRTM_W1b(:,im) = IN.DSA_WE_QRTM_W1b(:,im) + real(sum(w_v2_d .* (ws_w1b .* ccn + (1 - ws_w1b) .* cdn), 2));

        ts_we = min(max(-log(b_WE2) / (pi * f), 0.0), xg_we(end) - 1e-6);
        T1_amp = uq_tab(f, xg_we, sig, f);
        u = ts_we / dxg_we; i0 = min(floor(u), numel(xg_we)-2); ww = u - i0; i0 = i0 + 1;
        A1a = T1_amp.A(i0).*(1-ww) + T1_amp.A(i0+1).*ww;
        C1a = T1_amp.C(i0).*(1-ww) + T1_amp.C(i0+1).*ww;
        H_hyb = (A1a + s70*C1a + iv_w) ./ (1 + s70*C1a + iv_w);
        IS.WE_Disp_UQW1b_25(:,im) = IS.WE_Disp_UQW1b_25(:,im) + real(sum((w_v2_d .* H_hyb) .* cds, 2));
        IN.WE_Disp_UQW1b_25(:,im) = IN.WE_Disp_UQW1b_25(:,im) + real(sum((w_v2_d .* H_hyb) .* cdn, 2));
        if im == m1_idx
            H_hyb0 = (A1a + s70*C1a) ./ (1 + s70*C1a);
            IS_nf0.WE_Disp_UQW1b_25 = IS_nf0.WE_Disp_UQW1b_25 + real(sum((w_v2_d .* H_hyb0) .* cds, 2));
            ws_reg0 = b2 ./ (b2 + s70);
            IS_nf0.DSA_WE_QRTM_W1b  = IS_nf0.DSA_WE_QRTM_W1b  + real(sum(w_v2_d .* (ws_reg0 .* ccs + (1 - ws_reg0) .* cds), 2));
        end
    end
    clear Cs_ds_all Cs_dn_all Cs_cs_all Cs_cn_all bWE2_all
    fprintf('  [WE-QRTM m=%.2f (%d/%d)] done in %.1fs\n', ms(im), im, nm, toc(t_m));
end
time_we_total = toc(t_we);

%% PHASE 5: Score ALL 18 Methods (Noise-Free m=1 Oracle + Noisy All-m W_deep)
ref_2d = core.prep_image(I_ref, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_hf = core.highpass_kz(ref_2d, P.dx, 10.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf = log10(rms_w(ref_2d, W_targ) / max(rms_w(ref_2d, W_flank), 1e-30));

out = struct('model', mname, 'q_err_desc', q_desc, 'seed', seed, 'snr_db', snr_db, 'm', ms, ...
    'dip_stats', dip_stats, 'xmir_stats', xmir_stats, 'noise_acc', noise_acc, ...
    'compute_cost', struct('acoustic_LU_total', nf, 'we_qrtm_LU_per_m', nf, ...
        'we_qrtm_LU_total_all_m', nf*nm, 'we_lu_counts', we_lu_counts, ...
        'time_acoustic_plus_fwd_s', time_acoustic_mig, 'time_uq_eval_s', time_uq_eval, ...
        'time_we_qrtm_all_s', time_we_total), ...
    'NoiseFree_m1', struct(), 'W_deep', struct(), 'elapsed_s', 0);

save_imgs = struct('ref_2d', single(ref_2d), 'z_in', z_in, 'x_in', x_in);
nf0_keys = {'DSA_Str_UQW1b_25','DSA_Bent_v1_UQW1b_25','SoftDSABent_v2_W1b_25', ...
            'SoftDSABent_v2_UQW1b_25','WE_Disp_UQW1b_25','DSA_WE_QRTM_W1b'};

for k = 1:numel(mnames)
    key = mnames{k}; Sm = IS.(key); Nm = IN.(key); nc = size(Sm, 2);
    c_m1 = min(m1_idx, nc);
    if ismember(key, nf0_keys)
        S_m1 = core.prep_image(IS_nf0.(key), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    else
        S_m1 = core.prep_image(Sm(:, c_m1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    end
    S_m1_hf = core.highpass_kz(S_m1, P.dx, 10.0);
    nf_e1 = core.score_e1(S_m1, ref_2d, iz_w, ix_w);
    nf_hf = core.score_e1(S_m1_hf, ref_hf, iz_w, ix_w);
    nf_ea = abs(log10(rms_w(S_m1, W_targ) / max(rms_w(S_m1, W_flank), 1e-30)) - ref_rcf);
    out.NoiseFree_m1.(key) = struct('E1', nf_e1, 'E1_HF', nf_hf, 'E_amp', nf_ea);

    e1 = zeros(1,nc); e1h = e1; eamp = e1; snr = e1; smf = e1;
    for c = 1:nc
        S2 = core.prep_image(Sm(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        N2 = core.prep_image(Nm(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        T2 = S2 + N2; Th = core.highpass_kz(T2, P.dx, 10.0);
        e1(c)   = core.score_e1(T2, ref_2d, iz_w, ix_w);
        e1h(c)  = core.score_e1(Th, ref_hf, iz_w, ix_w);
        snr(c)  = 10*log10(sum(S2(iz_w,ix_w).^2,'all') / max(sum(N2(iz_w,ix_w).^2,'all'), 1e-30));
        eamp(c) = abs(log10(rms_w(T2, W_targ) / max(rms_w(T2, W_flank), 1e-30)) - ref_rcf);
        smf(c)  = core.steep_smile_frac(T2(ovb_z, ovb_x), P.dx, 35.0, 4.0, 35.0);
        if c == 1 && nc > 1 && ismember(key, {'WE_QRTM_Unreg','DSA_WE_QRTM_W1b','DSA_Bent_v1_UQW1b_25','SoftDSABent_v2_UQW1b_25'})
            save_imgs.([key '_mlow']) = single(T2);
        end
    end
    out.W_deep.(key) = struct('E1', e1, 'E1_mean', mean(e1), 'E1_HF', e1h, 'E1_HF_mean', mean(e1h), ...
        'E_amp', eamp, 'E_amp_mean', mean(eamp), 'SNR_img_dB', snr, 'SNR_img_dB_mean', mean(snr), ...
        'Smile_Frac', smf, 'Smile_Frac_mean', mean(smf));
    fprintf('  %-24s | NF(m=1): %.4f (%.3f) | Noisy: %.4f (m_lo=%.3f) Eamp=%.3f SNR=%+5.2fdB Sm=%.1f%%\n', ...
        key, nf_e1, nf_ea, mean(e1), e1(1), mean(eamp), mean(snr), mean(smf)*100);
end

out.elapsed_s = toc(t_all);
save(fullfile(img_dir, ['imgs_' mname '.mat']), '-struct', 'save_imgs', '-v7.3');
end
