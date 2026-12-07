function run_synth_p0_s1_s6(model_filter, nthreads)
% P0-3 Synthetic Suite Runner: Complete S1-S6 Benchmark (24 Methods)
%   - Canonical eb9b961 base (eikonal_factored + valid-weighted RK2 + coherence cone + est_eb_v2)
%   - Cleanly ports S6_VolveTwin_ChalkGrad onto eikonal_factored base
%   - Reuses cached time-domain 8th-order GSLS FD gathers for S5_FD_GSLS_NoInvCrime
%   - Replaces dormant 70-dB WE_QRTM_Reg & DSA_WE_QRTM_W1b with ACTIVE 15 / 20 / 25 dB
%     stabilization across ALL THREE wave-equation Q-RTM families:
%       * WE_QRTM_Reg15 / Reg20 / Reg25
%       * DSA_WE_QRTM_Reg15 / Reg20 / Reg25
%       * DSA_WE_QRTM_Reg15_W1b / Reg20_W1b / Reg25_W1b
%   - Records explicit |WE_QRTM_Unreg - WE_QRTM_Reg*| E1 & relative-L2 activation deltas +
%     operator weight quantiles (ws p10/med/p90) in JSON to prove genuine activation.

if nargin < 1 || isempty(model_filter), model_filter = {}; end
if nargin < 2 || isempty(nthreads), nthreads = 5; end
if ischar(model_filter) || isstring(model_filter), model_filter = {char(model_filter)}; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);
core = uq_rtm_p0_core();

all_models = { ...
    'S1_Chimney_Base', 'S2_StrongGrad_SteepDip', 'S3_SharpQ_Multipath', ...
    'S4_NonScalar_SpatialQ', 'S5_FD_GSLS_NoInvCrime', 'S6_VolveTwin_ChalkGrad'};

% Pre-freeze 34-freq verified SNR calibration (RAW_R0 SNR_img ~ +4.0 to +4.7 dB):
%   S1-S5 identical to canonical eb9b961; S6 verified on cal_seed=20261699 (+4.51 dB at +5.0 dB)
snr_map = struct( ...
    'S1_Chimney_Base',        0.5, ...
    'S2_StrongGrad_SteepDip', 15.0, ...
    'S3_SharpQ_Multipath',    0.5, ...
    'S4_NonScalar_SpatialQ',  0.5, ...
    'S5_FD_GSLS_NoInvCrime',  3.4, ...
    'S6_VolveTwin_ChalkGrad', 5.0);

if isempty(model_filter), run_list = all_models; else, run_list = model_filter; end

for im = 1:numel(run_list)
    mname = run_list{im};
    fn = fullfile(res_dir, ['synth_' mname '.json']);
    if isfile(fn)
        fprintf('Skipping %s (already exists: %s)\n', mname, fn);
        continue;
    end
    res = run_one_synth_p0(mname, snr_map.(mname), core);
    fid = fopen(fn, 'w'); fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char'); fclose(fid);
    fprintf('Saved %s (total %.1fs)\n\n', fn, res.elapsed_s);
end
end

function out = run_one_synth_p0(mname, snr_db, core)
t_all = tic;
[P, v_true, v_mig, Q_true, Q_mig_base, rec_mask, W_targ, W_flank, ms, seed, q_desc, cfg_preset] = ...
    build_synth_model_p0(mname, core);
cfg = core.default_cfg(cfg_preset);

ns = numel(P.ixs); nr = numel(P.ixr); N = P.nz * P.nx; nm = numel(ms);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2}); lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
isrc = sub2ind([P.nz P.nx], P.izs*ones(1,ns), P.ixs);
irec = sub2ind([P.nz P.nx], P.izs*ones(1,nr), P.ixr);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2}); [Zin, Xin] = ndgrid(z_in, x_in);
xs = P.x(P.ixs); xr = P.x(P.ixr);
xr_lo = arrayfun(@(k) min(xr(rec_mask(:,k))), 1:ns);
xr_hi = arrayfun(@(k) max(xr(rec_mask(:,k))), 1:ns);

iz_w = find(z_in >= 560 & z_in <= 950); ix_w = find(x_in >= 180 & x_in <= 1420);
w_deep_mask = (Zin(:) >= 560 & Zin(:) <= 950) & (Xin(:) >= 180 & Xin(:) <= 1420);
ovb_z = find(z_in >= 180 & z_in <= 520); ovb_x = find(x_in >= 180 & x_in <= 1420);

freqs = 4.0:1.0:37.0; nf = numel(freqs);
fref = 25.0; fpeak = 22.0; sig = cfg.sig;
% Active stabilization parameters for ALL wave-equation Q-RTM families (ZERO dormant 70 dB!)
s15 = gain_s(15); s20 = gain_s(20); s25 = gain_s(25);
% Numerical floor strictly for ray-based IQ70 / UQW1b / Hybrid formulas (never used in WE_QRTM_Reg*)
s_ray_floor = gain_s(70);
m1_idx = find(abs(ms - 1.0) < 1e-9, 1);

corr_sig = 5.0; rc = ceil(3 * corr_sig);
g_nc = exp(-0.5 * ((-rc:rc)' / corr_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));
is_fd_s5 = strcmp(mname, 'S5_FD_GSLS_NoInvCrime');
time_fd_gen = 0.0;

if is_fd_s5
    fd_cache = 'D:\tmp_uqrtm_xmir_qrtm_20261126\s5_fd_gsls_gathers.mat';
    if ~isfile(fd_cache)
        error('Missing required cached S5 GSLS FD gathers: %s', fd_cache);
    end
    S_fd = load(fd_cache);
    D_el_all  = S_fd.D_el_all;
    D_vi_all  = S_fd.D_vi_all;
    W_src_vec = S_fd.W_src_vec;
    if isfield(S_fd, 'time_fd_gen'), time_fd_gen = S_fd.time_fd_gen; end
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

% Additive-Factored Eikonal F_T and single-leg F_ts on ALL S1-S6
s_mig = 1.0 ./ v_mig; eps_q = 0.5;
F_T = zeros(P.nz, P.nx, ns, 'single'); F_ts = F_T;
for k = 1:ns
    F_T(:,:,k)  = single(core.eikonal_factored(s_mig, P.dx, P.izs, P.ixs(k), 6));
    F_ts(:,:,k) = single((eikonal_fs(s_mig.*(1+eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k)) - ...
                          eikonal_fs(s_mig.*(1-eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k))) / (2*eps_q));
end

% Clean RNG order (identical to canonical eb9b961): flip signs first, then strict seed(seed) for noise
rng(seed + 1,   'twister'); EPS_B1   = 2*(rand(nr, ns) > 0.5) - 1;
rng(seed + 300, 'twister'); sgn_B300 = 2*(rand(1, ns)  > 0.5) - 1;
rng(seed,       'twister');

%% PHASE 1: Data Generation + Acoustic RTM Wavefields (1 LU / freq)
t_ac = tic;
Cs_sig_all = zeros(nin, ns, nf, 'single'); Cs_nu_all = Cs_sig_all; Cs_b1_all = Cs_sig_all;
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

    b_el = zeros(N,ns); b_el(irec,:)=D_el; V_el = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_el, P.dx);
    b_vi = zeros(N,ns); b_vi(irec,:)=D_vi; V_vi = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_vi, P.dx);
    b_nu = zeros(N,ns); b_nu(irec,:)=N_f;  V_nu = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_nu, P.dx);
    b_b1 = zeros(N,ns); b_b1(irec,:)=(D_vi + N_f) .* EPS_B1; V_b1 = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_b1, P.dx);
    clear Lm Um Pm Qm Rm b_el b_vi b_nu b_b1

    I_ref = I_ref + real(sum(Us_c .* V_el(lin,:), 2)); clear V_el
    cs = Us_c .* V_vi(lin,:); cn = Us_c .* V_nu(lin,:); cb = Us_c .* V_b1(lin,:);
    Cs_sig_all(:,:,jf) = single(cs); Cs_nu_all(:,:,jf) = single(cn); Cs_b1_all(:,:,jf) = single(cb);
    I_R0_tot = I_R0_tot + real(sum(cs + cn, 2));
end
time_acoustic_mig = toc(t_ac);

%% PHASE 2: Blind Dip + Str vs Bent_v1 vs Bent_v2 + Symmetric est_eb_v2
R0_2d = core.prep_image(I_R0_tot, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[phi_eff, c_st] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);

[w_str,  TS_str,  xm_str] = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
[w_v1,   TS_v1,   ~]      = core.build_dsa_bent_v1(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, F_T, F_ts, cfg);
[w_bent, TS_bent, db]     = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, c_st, F_T, F_ts, cfg);

wd_mat = repmat(w_deep_mask, 1, ns);
act_wd = wd_mat & ((w_str > 0.1) | (w_bent > 0.1)) & (~db.turned);
w_str_d = double(w_str); w_v1_d = double(w_v1); w_bnt_d = double(w_bent);
n_eff_str = median(sum(w_str_d(w_deep_mask,:),2).^2 ./ max(sum(w_str_d(w_deep_mask,:).^2,2), 1e-12));
n_eff_v1  = median(sum(w_v1_d(w_deep_mask,:),2).^2  ./ max(sum(w_v1_d(w_deep_mask,:).^2,2),  1e-12));
n_eff_bnt = median(sum(w_bnt_d(w_deep_mask,:),2).^2 ./ max(sum(w_bnt_d(w_deep_mask,:).^2,2), 1e-12));

xmir_stats = struct( ...
    'W_deep_med_dxmir_m',   median(abs(double(db.xmir(act_wd)) - double(xm_str(act_wd)))), ...
    'W_deep_p90_dxmir_m',   prctile(abs(double(db.xmir(act_wd)) - double(xm_str(act_wd))), 90), ...
    'W_deep_gate_flip_pct', mean((w_str(wd_mat) > 0.5) ~= (w_bent(wd_mat) > 0.5)) * 100, ...
    'W_deep_med_dts_ms',    median(abs(double(TS_bent(act_wd)) - double(TS_str(act_wd)))) * 1e3, ...
    'W_deep_p90_dts_ms',    prctile(abs(double(TS_bent(act_wd)) - double(TS_str(act_wd))), 90) * 1e3, ...
    'W_deep_turned_pct',    mean(db.turned(wd_mat)) * 100, ...
    'W_deep_med_neff_str',  n_eff_str, ...
    'W_deep_med_neff_v1',   n_eff_v1, ...
    'W_deep_med_neff_v2',   n_eff_bnt);
dip_stats = struct( ...
    'med_abs_phi_deg', median(abs(rad2deg(phi_eff(w_deep_mask)))), ...
    'p90_abs_phi_deg', prctile(abs(rad2deg(phi_eff(w_deep_mask))), 90), ...
    'med_coh',         median(c_st(w_deep_mask)));

% Symmetric blind est_eb_v2 noise priors across Str, Bent_v1, and Bent_v2
I_str_t = zeros(nin, nf, 'single'); I_str_f1 = I_str_t; I_str_f3 = I_str_t;
I_v1_t  = I_str_t; I_v1_f1 = I_str_t; I_v1_f3 = I_str_t;
I_bnt_s = I_str_t; I_bnt_n = I_str_t; I_bnt_t = I_str_t; I_bnt_f1 = I_str_t; I_bnt_f3 = I_str_t;
for jf = 1:nf
    cs = double(Cs_sig_all(:,:,jf)); cn = double(Cs_nu_all(:,:,jf)); ct = cs + cn; cb = double(Cs_b1_all(:,:,jf));
    I_str_t(:,jf)  = single(real(sum(w_str_d.*ct, 2)));
    I_str_f1(:,jf) = single(real(sum(w_str_d.*cb, 2)));
    I_str_f3(:,jf) = single(real(sum((w_str_d.*ct).*sgn_B300, 2)));

    I_v1_t(:,jf)   = single(real(sum(w_v1_d.*ct, 2)));
    I_v1_f1(:,jf)  = single(real(sum(w_v1_d.*cb, 2)));
    I_v1_f3(:,jf)  = single(real(sum((w_v1_d.*ct).*sgn_B300, 2)));

    I_bnt_s(:,jf)  = single(real(sum(w_bnt_d.*cs, 2))); I_bnt_n(:,jf) = single(real(sum(w_bnt_d.*cn, 2)));
    I_bnt_t(:,jf)  = single(real(sum(w_bnt_d.*ct, 2))); I_bnt_f1(:,jf) = single(real(sum(w_bnt_d.*cb, 2)));
    I_bnt_f3(:,jf) = single(real(sum((w_bnt_d.*ct).*sgn_B300, 2)));
end
clear Cs_b1_all

iv_str_b1 = core.band_inv_snr(I_str_t, I_str_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_str_b3 = core.band_inv_snr(I_str_t, I_str_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[iv_str_eb, ~, ~] = core.est_eb_v2(iv_str_b1, iv_str_b3, n_eff_str, cfg.eb_eps_min);

iv_v1_b1 = core.band_inv_snr(I_v1_t, I_v1_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_v1_b3 = core.band_inv_snr(I_v1_t, I_v1_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[iv_v1_eb, ~, ~] = core.est_eb_v2(iv_v1_b1, iv_v1_b3, n_eff_v1, cfg.eb_eps_min);

iv_bnt_b1 = core.band_inv_snr(I_bnt_t, I_bnt_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_bnt_b3 = core.band_inv_snr(I_bnt_t, I_bnt_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[iv_bnt_eb, ~, iv_bnt_deb] = core.est_eb_v2(iv_bnt_b1, iv_bnt_b3, n_eff_bnt, cfg.eb_eps_min);
iv_tr_bnt = core.true_inv_snr(I_bnt_s, I_bnt_n, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);

fa = (freqs >= 10.0 & freqs <= 35.0);
l2e = @(e, t) median(arrayfun(@(j) median(log2(max(double(e(w_deep_mask,j)),1e-6)./max(double(t(w_deep_mask,j)),1e-6))), find(fa)));
noise_acc = struct( ...
    'n_eff_bnt',            n_eff_bnt, ...
    'DSA_B1_log2err',       l2e(iv_bnt_b1, iv_tr_bnt), ...
    'DSA_B300_raw_log2err', l2e(iv_bnt_b3, iv_tr_bnt), ...
    'DSA_B300_deb_log2err', l2e(iv_bnt_deb, iv_tr_bnt), ...
    'DSA_EBv2_log2err',     l2e(iv_bnt_eb, iv_tr_bnt));

fprintf('=== P0-3 %s (%s, snr_db=%+.1f dB, preset=%s) ===\n', mname, q_desc, snr_db, cfg_preset);
fprintf('  n_eff (Str/v1/v2)=%.1f/%.1f/%.1f | med|dx|=%.1fm | Noise l2: B1=%+.2f B300=%+.2f EBv2=%+.2f\n', ...
    n_eff_str, n_eff_v1, n_eff_bnt, xmir_stats.W_deep_med_dxmir_m, ...
    noise_acc.DSA_B1_log2err, noise_acc.DSA_B300_raw_log2err, noise_acc.DSA_EBv2_log2err);

%% PHASE 3: Evaluate Acoustic & Ray UQ Methods
mnames = { ...
    'RAW_R0', 'DSA_Str_R0', 'DSA_Bent_v1_R0', 'DSA_Bent_v2_R0', ...
    'WE_Q_Adj', 'WE_Q_DispOnly', 'DSA_WE_DispOnly', ...
    'WE_QRTM_Unreg', 'WE_QRTM_ZhuLP', ...
    'WE_QRTM_Reg15', 'WE_QRTM_Reg20', 'WE_QRTM_Reg25', ...
    'DSA_WE_QRTM_Reg15', 'DSA_WE_QRTM_Reg20', 'DSA_WE_QRTM_Reg25', ...
    'DSA_WE_QRTM_Reg15_W1b', 'DSA_WE_QRTM_Reg20_W1b', 'DSA_WE_QRTM_Reg25_W1b', ...
    'DSA_Str_IQ70_25', 'DSA_Str_UQW1b_25', 'DSA_Bent_v1_UQW1b_25', ...
    'DSA_Bent_v2_W1b_25', 'DSA_Bent_v2_UQW1b_25', 'WE_Disp_UQW1b_25'};
r0_list = {'RAW_R0', 'DSA_Str_R0', 'DSA_Bent_v1_R0', 'DSA_Bent_v2_R0'};

IS = struct(); IN = struct(); IS_nf0 = struct();
for k = 1:numel(mnames)
    nc = 1 + (nm - 1) * ~ismember(mnames{k}, r0_list);
    IS.(mnames{k}) = zeros(nin, nc); IN.(mnames{k}) = zeros(nin, nc); IS_nf0.(mnames{k}) = zeros(nin, 1);
end

t_uq_eval = tic;
xmax = 1.05 * max([max(double(TS_str(:))), max(double(TS_v1(:))), max(double(TS_bent(:)))]) / min(ms);
xg = linspace(0, xmax, 1201); dxg = xg(2);
TS_str_d = double(TS_str); TS_v1_d = double(TS_v1); TS_bent_d = double(TS_bent);

for jf = 1:nf
    f = freqs(jf);
    Cs_s = double(Cs_sig_all(:,:,jf)); Cs_n = double(Cs_nu_all(:,:,jf));
    T0_25 = uq_tab(f, xg, 0, fref); T1_25 = uq_tab(f, xg, sig, fref);

    IS.RAW_R0         = IS.RAW_R0         + real(sum(Cs_s, 2));           IN.RAW_R0         = IN.RAW_R0         + real(sum(Cs_n, 2));
    IS.DSA_Str_R0     = IS.DSA_Str_R0     + real(sum(w_str_d .* Cs_s, 2)); IN.DSA_Str_R0     = IN.DSA_Str_R0     + real(sum(w_str_d .* Cs_n, 2));
    IS.DSA_Bent_v1_R0 = IS.DSA_Bent_v1_R0 + real(sum(w_v1_d  .* Cs_s, 2)); IN.DSA_Bent_v1_R0 = IN.DSA_Bent_v1_R0 + real(sum(w_v1_d  .* Cs_n, 2));
    IS.DSA_Bent_v2_R0 = IS.DSA_Bent_v2_R0 + real(sum(w_bnt_d .* Cs_s, 2)); IN.DSA_Bent_v2_R0 = IN.DSA_Bent_v2_R0 + real(sum(w_bnt_d .* Cs_n, 2));

    ivs = double(iv_str_eb(:, jf));
    iv1 = double(iv_v1_eb(:, jf));
    ivb = double(iv_bnt_eb(:, jf));

    for im = 1:nm
        u = (TS_str_d / ms(im)) / dxg; i0 = min(floor(u), numel(xg)-2); ww = u - i0; i0 = i0 + 1;
        it = @(tb) tb(i0).*(1-ww) + tb(i0+1).*ww;
        A0=it(T0_25.A); C0=it(T0_25.C); P0=it(T0_25.P); A1=it(T1_25.A); C1=it(T1_25.C); P1=it(T1_25.P);
        Hiq_s = (A0 + s_ray_floor*P0.*C0) ./ (1 + s_ray_floor*C0);
        Huq_s = (A1 + s_ray_floor*P1.*C1 + P1.*ivs) ./ (1 + s_ray_floor*C1 + ivs);
        IS.DSA_Str_IQ70_25(:,im)  = IS.DSA_Str_IQ70_25(:,im)  + real(sum((w_str_d .* Hiq_s) .* Cs_s, 2));
        IN.DSA_Str_IQ70_25(:,im)  = IN.DSA_Str_IQ70_25(:,im)  + real(sum((w_str_d .* Hiq_s) .* Cs_n, 2));
        IS.DSA_Str_UQW1b_25(:,im) = IS.DSA_Str_UQW1b_25(:,im) + real(sum((w_str_d .* Huq_s) .* Cs_s, 2));
        IN.DSA_Str_UQW1b_25(:,im) = IN.DSA_Str_UQW1b_25(:,im) + real(sum((w_str_d .* Huq_s) .* Cs_n, 2));
        if im == m1_idx
            Huq_s0 = (A1 + s_ray_floor*P1.*C1) ./ (1 + s_ray_floor*C1);
            IS_nf0.DSA_Str_UQW1b_25 = IS_nf0.DSA_Str_UQW1b_25 + real(sum((w_str_d .* Huq_s0) .* Cs_s, 2));
        end

        u = (TS_v1_d / ms(im)) / dxg; i0 = min(floor(u), numel(xg)-2); ww = u - i0; i0 = i0 + 1;
        it = @(tb) tb(i0).*(1-ww) + tb(i0+1).*ww;
        A1=it(T1_25.A); C1=it(T1_25.C); P1=it(T1_25.P);
        Huq_v1 = (A1 + s_ray_floor*P1.*C1 + P1.*iv1) ./ (1 + s_ray_floor*C1 + iv1);
        IS.DSA_Bent_v1_UQW1b_25(:,im) = IS.DSA_Bent_v1_UQW1b_25(:,im) + real(sum((w_v1_d .* Huq_v1) .* Cs_s, 2));
        IN.DSA_Bent_v1_UQW1b_25(:,im) = IN.DSA_Bent_v1_UQW1b_25(:,im) + real(sum((w_v1_d .* Huq_v1) .* Cs_n, 2));
        if im == m1_idx
            Huq_v10 = (A1 + s_ray_floor*P1.*C1) ./ (1 + s_ray_floor*C1);
            IS_nf0.DSA_Bent_v1_UQW1b_25 = IS_nf0.DSA_Bent_v1_UQW1b_25 + real(sum((w_v1_d .* Huq_v10) .* Cs_s, 2));
        end

        u = (TS_bent_d / ms(im)) / dxg; i0 = min(floor(u), numel(xg)-2); ww = u - i0; i0 = i0 + 1;
        it = @(tb) tb(i0).*(1-ww) + tb(i0+1).*ww;
        A0=it(T0_25.A); C0=it(T0_25.C); P0=it(T0_25.P); A1=it(T1_25.A); C1=it(T1_25.C); P1=it(T1_25.P);
        Hw1_b = (A0 + s_ray_floor*P0.*C0 + P0.*ivb) ./ (1 + s_ray_floor*C0 + ivb);
        Huq_b = (A1 + s_ray_floor*P1.*C1 + P1.*ivb) ./ (1 + s_ray_floor*C1 + ivb);
        IS.DSA_Bent_v2_W1b_25(:,im)   = IS.DSA_Bent_v2_W1b_25(:,im)   + real(sum((w_bnt_d .* Hw1_b) .* Cs_s, 2));
        IN.DSA_Bent_v2_W1b_25(:,im)   = IN.DSA_Bent_v2_W1b_25(:,im)   + real(sum((w_bnt_d .* Hw1_b) .* Cs_n, 2));
        IS.DSA_Bent_v2_UQW1b_25(:,im) = IS.DSA_Bent_v2_UQW1b_25(:,im) + real(sum((w_bnt_d .* Huq_b) .* Cs_s, 2));
        IN.DSA_Bent_v2_UQW1b_25(:,im) = IN.DSA_Bent_v2_UQW1b_25(:,im) + real(sum((w_bnt_d .* Huq_b) .* Cs_n, 2));
        if im == m1_idx
            Hw1_b0 = (A0 + s_ray_floor*P0.*C0) ./ (1 + s_ray_floor*C0);
            Huq_b0 = (A1 + s_ray_floor*P1.*C1) ./ (1 + s_ray_floor*C1);
            IS_nf0.DSA_Bent_v2_W1b_25   = IS_nf0.DSA_Bent_v2_W1b_25   + real(sum((w_bnt_d .* Hw1_b0) .* Cs_s, 2));
            IS_nf0.DSA_Bent_v2_UQW1b_25 = IS_nf0.DSA_Bent_v2_UQW1b_25 + real(sum((w_bnt_d .* Huq_b0) .* Cs_s, 2));
        end
    end
end
clear Cs_sig_all Cs_nu_all
time_uq_eval = toc(t_uq_eval);

%% PHASE 4: True Viscoacoustic Wave-Equation Q-RTM (ACTIVE 15 / 20 / 25 dB Across ALL 3 Families!)
[xs_sort, ord_xs] = sort(xs(:));
q_rec = interp1(xs_sort, 1:ns, min(max(double(db.xmir), xs_sort(1)), xs_sort(end)));
k0_rec = min(floor(q_rec), ns - 1); ww_rec = q_rec - k0_rec;
row_v = repmat((1:nin)', 1, ns);
idx_r0 = sub2ind([nin ns], row_v, ord_xs(k0_rec));
idx_r1 = sub2ind([nin ns], row_v, ord_xs(k0_rec + 1));
w_lp_vec = core.cos_taper(28.0 - freqs, 0.0, 10.0);
xg_we = linspace(0, 0.35, 1401); dxg_we = xg_we(2);

t_we = tic;
we_lu_counts = struct('WE_Q_Adj', 0, 'WE_Q_DispOnly', 0, 'WE_QRTM_Unreg', 0, 'WE_QRTM_ZhuLP_extra', 0);
hf_mask = (freqs >= 20.0);
ws_diag = struct();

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

        % 1) Dispersive-only Viscoacoustic Wave Eq A_disp
        vc_d = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'disp', 0.0);
        [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_d, v_mig, f, P));
        we_lu_counts.WE_Q_DispOnly = we_lu_counts.WE_Q_DispOnly + 1;
        Us_d_in = core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd, b_src); Us_d_in = Us_d_in(lin,:);
        Us_d = conj(Us_d_in) * w^2;
        Vd_s  = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_vi, P.dx);
        Vd_n  = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_nu, P.dx);
        Vd_b1 = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_b1, P.dx); clear Ld Ud Pd Qd Rd
        cds = real(Us_d .* Vd_s(lin,:)); cdn = real(Us_d .* Vd_n(lin,:)); cdb = real(Us_d .* Vd_b1(lin,:));
        clear Vd_s Vd_n Vd_b1 Us_d
        IS.WE_Q_DispOnly(:,im)   = IS.WE_Q_DispOnly(:,im)   + sum(cds, 2);
        IN.WE_Q_DispOnly(:,im)   = IN.WE_Q_DispOnly(:,im)   + sum(cdn, 2);
        IS.DSA_WE_DispOnly(:,im) = IS.DSA_WE_DispOnly(:,im) + sum(w_bnt_d .* cds, 2);
        IN.DSA_WE_DispOnly(:,im) = IN.DSA_WE_DispOnly(:,im) + sum(w_bnt_d .* cdn, 2);
        cdt_b = w_bnt_d .* (cds + cdn);
        I_wed_t(:,jf)  = single(sum(cdt_b, 2));
        I_wed_f1(:,jf) = single(sum(w_bnt_d .* cdb, 2));
        I_wed_f3(:,jf) = single(sum(cdt_b .* sgn_B300, 2)); clear cdt_b cdb
        Cs_ds_all(:,:,jf) = single(cds); Cs_dn_all(:,:,jf) = single(cdn);

        % 2) Attenuating (Adjoint) Viscoacoustic Wave Eq A_att
        vc_a = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'att', 1.0);
        [La,Ua,Pa,Qa,Ra] = lu(core.helm_op_visco(vc_a, v_mig, f, P));
        we_lu_counts.WE_Q_Adj = we_lu_counts.WE_Q_Adj + 1;
        Us_a_in = core.solve_helm_shot(La,Ua,Pa,Qa,Ra, b_src); Us_a_in = Us_a_in(lin,:);
        Us_a = conj(Us_a_in) * w^2;
        Va_s = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_vi, P.dx);
        Va_n = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_nu, P.dx); clear La Ua Pa Qa Ra
        IS.WE_Q_Adj(:,im) = IS.WE_Q_Adj(:,im) + real(sum(Us_a .* Va_s(lin,:), 2));
        IN.WE_Q_Adj(:,im) = IN.WE_Q_Adj(:,im) + real(sum(Us_a .* Va_n(lin,:), 2)); clear Us_a Va_s Va_n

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
        Us_c = conj(core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src)); Us_c = Us_c(lin,:)*w^2;
        Vc_s = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_vi, P.dx);
        Vc_n = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_nu, P.dx); clear Lc Uc Pc Qc Rc
        ccs = real(Us_c .* Vc_s(lin,:)); ccn = real(Us_c .* Vc_n(lin,:)); clear Us_c Vc_s Vc_n
        Cs_cs_all(:,:,jf) = single(ccs); Cs_cn_all(:,:,jf) = single(ccn);
        IS.WE_QRTM_Unreg(:,im) = IS.WE_QRTM_Unreg(:,im) + sum(ccs, 2);
        IN.WE_QRTM_Unreg(:,im) = IN.WE_QRTM_Unreg(:,im) + sum(ccn, 2);

        % 4) Zhu et al. (2014) Frequency-Tapered Stabilized True Q-RTM
        wl = w_lp_vec(jf);
        if wl >= 1.0 - 1e-9
            IS.WE_QRTM_ZhuLP(:,im) = IS.WE_QRTM_ZhuLP(:,im) + sum(ccs, 2);
            IN.WE_QRTM_ZhuLP(:,im) = IN.WE_QRTM_ZhuLP(:,im) + sum(ccn, 2);
        elseif wl <= 1e-9
            IS.WE_QRTM_ZhuLP(:,im) = IS.WE_QRTM_ZhuLP(:,im) + sum(cds, 2);
            IN.WE_QRTM_ZhuLP(:,im) = IN.WE_QRTM_ZhuLP(:,im) + sum(cdn, 2);
        else
            vc_z = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'comp', wl);
            [Lz,Uz,Pz,Qz,Rz] = lu(core.helm_op_visco(vc_z, v_mig, f, P));
            we_lu_counts.WE_QRTM_ZhuLP_extra = we_lu_counts.WE_QRTM_ZhuLP_extra + 1;
            Us_z = conj(core.solve_helm_shot(Lz,Uz,Pz,Qz,Rz, b_src)); Us_z = Us_z(lin,:)*w^2;
            Vz_s = core.solve_helm_adj(Lz,Uz,Pz,Qz,Rz, b_vi, P.dx);
            Vz_n = core.solve_helm_adj(Lz,Uz,Pz,Qz,Rz, b_nu, P.dx); clear Lz Uz Pz Qz Rz
            IS.WE_QRTM_ZhuLP(:,im) = IS.WE_QRTM_ZhuLP(:,im) + real(sum(Us_z .* Vz_s(lin,:), 2));
            IN.WE_QRTM_ZhuLP(:,im) = IN.WE_QRTM_ZhuLP(:,im) + real(sum(Us_z .* Vz_n(lin,:), 2));
            clear Us_z Vz_s Vz_n
        end

        % 5) ACTIVE Wang (2006) / Sun-Zhu (2018) Stabilized Q-RTM: 15 dB, 20 dB, 25 dB!
        b2 = b_WE2.^2;
        ws15 = b2 ./ (b2 + s15);
        c15s = ws15 .* ccs + (1 - ws15) .* cds; c15n = ws15 .* ccn + (1 - ws15) .* cdn;
        IS.WE_QRTM_Reg15(:,im)     = IS.WE_QRTM_Reg15(:,im)     + sum(c15s, 2);
        IN.WE_QRTM_Reg15(:,im)     = IN.WE_QRTM_Reg15(:,im)     + sum(c15n, 2);
        IS.DSA_WE_QRTM_Reg15(:,im) = IS.DSA_WE_QRTM_Reg15(:,im) + sum(w_bnt_d .* c15s, 2);
        IN.DSA_WE_QRTM_Reg15(:,im) = IN.DSA_WE_QRTM_Reg15(:,im) + sum(w_bnt_d .* c15n, 2);

        ws20 = b2 ./ (b2 + s20);
        c20s = ws20 .* ccs + (1 - ws20) .* cds; c20n = ws20 .* ccn + (1 - ws20) .* cdn;
        IS.WE_QRTM_Reg20(:,im)     = IS.WE_QRTM_Reg20(:,im)     + sum(c20s, 2);
        IN.WE_QRTM_Reg20(:,im)     = IN.WE_QRTM_Reg20(:,im)     + sum(c20n, 2);
        IS.DSA_WE_QRTM_Reg20(:,im) = IS.DSA_WE_QRTM_Reg20(:,im) + sum(w_bnt_d .* c20s, 2);
        IN.DSA_WE_QRTM_Reg20(:,im) = IN.DSA_WE_QRTM_Reg20(:,im) + sum(w_bnt_d .* c20n, 2);

        ws25 = b2 ./ (b2 + s25);
        c25s = ws25 .* ccs + (1 - ws25) .* cds; c25n = ws25 .* ccn + (1 - ws25) .* cdn;
        IS.WE_QRTM_Reg25(:,im)     = IS.WE_QRTM_Reg25(:,im)     + sum(c25s, 2);
        IN.WE_QRTM_Reg25(:,im)     = IN.WE_QRTM_Reg25(:,im)     + sum(c25n, 2);
        IS.DSA_WE_QRTM_Reg25(:,im) = IS.DSA_WE_QRTM_Reg25(:,im) + sum(w_bnt_d .* c25s, 2);
        IN.DSA_WE_QRTM_Reg25(:,im) = IN.DSA_WE_QRTM_Reg25(:,im) + sum(w_bnt_d .* c25n, 2);
    end

    % Zero-parameter est_eb_v2 inverse SNR in WE_Q_DispOnly Bent-v2 domain
    iv_wed_b1 = core.band_inv_snr(I_wed_t, I_wed_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv_wed_b3 = core.band_inv_snr(I_wed_t, I_wed_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [iv_wed_eb, ~, ~] = core.est_eb_v2(iv_wed_b1, iv_wed_b3, n_eff_bnt, cfg.eb_eps_min);

    if im == 1 || im == m1_idx
        b_hf = double(bWE2_all(w_deep_mask, :, hf_mask));
        b2_hf = b_hf.^2;
        iv_hf = repmat(reshape(double(iv_wed_eb(w_deep_mask, hf_mask)), [], 1, sum(hf_mask)), 1, ns, 1);
        g_unreg_db = -20.0 * log10(max(b_hf(:), 1e-6));
        tag_m = sprintf('m_%03d', round(ms(im) * 100));
        ws_diag.(tag_m) = struct( ...
            'm_val',               ms(im), ...
            'bWE2_p10_med_p90',    prctile(b_hf(:), [10, 50, 90]), ...
            'unreg_gain_dB_p50_p90_max', [prctile(g_unreg_db, 50), prctile(g_unreg_db, 90), max(g_unreg_db)], ...
            'ws_Reg15_p10_med_p90',     prctile(reshape(b2_hf ./ (b2_hf + s15), [], 1), [10, 50, 90]), ...
            'ws_Reg20_p10_med_p90',     prctile(reshape(b2_hf ./ (b2_hf + s20), [], 1), [10, 50, 90]), ...
            'ws_Reg25_p10_med_p90',     prctile(reshape(b2_hf ./ (b2_hf + s25), [], 1), [10, 50, 90]), ...
            'ws_Reg15_W1b_p10_med_p90', prctile(reshape(b2_hf ./ (b2_hf + s15 + b2_hf.*iv_hf), [], 1), [10, 50, 90]), ...
            'ws_Reg20_W1b_p10_med_p90', prctile(reshape(b2_hf ./ (b2_hf + s20 + b2_hf.*iv_hf), [], 1), [10, 50, 90]), ...
            'ws_Reg25_W1b_p10_med_p90', prctile(reshape(b2_hf ./ (b2_hf + s25 + b2_hf.*iv_hf), [], 1), [10, 50, 90]));
        clear b_hf b2_hf iv_hf g_unreg_db
    end

    for jf = 1:nf
        f = freqs(jf);
        cds = double(Cs_ds_all(:,:,jf)); cdn = double(Cs_dn_all(:,:,jf));
        ccs = double(Cs_cs_all(:,:,jf)); ccn = double(Cs_cn_all(:,:,jf));
        b_WE2 = double(bWE2_all(:,:,jf)); b2 = b_WE2.^2;
        iv_w = double(iv_wed_eb(:, jf));

        % ACTIVE 15 / 20 / 25 dB Noise-Adaptive Wave-Equation Q-RTM (NO dormant s70!)
        ws15_w = b2 ./ (b2 + s15 + b2 .* iv_w);
        IS.DSA_WE_QRTM_Reg15_W1b(:,im) = IS.DSA_WE_QRTM_Reg15_W1b(:,im) + sum(w_bnt_d .* (ws15_w .* ccs + (1 - ws15_w) .* cds), 2);
        IN.DSA_WE_QRTM_Reg15_W1b(:,im) = IN.DSA_WE_QRTM_Reg15_W1b(:,im) + sum(w_bnt_d .* (ws15_w .* ccn + (1 - ws15_w) .* cdn), 2);

        ws20_w = b2 ./ (b2 + s20 + b2 .* iv_w);
        IS.DSA_WE_QRTM_Reg20_W1b(:,im) = IS.DSA_WE_QRTM_Reg20_W1b(:,im) + sum(w_bnt_d .* (ws20_w .* ccs + (1 - ws20_w) .* cds), 2);
        IN.DSA_WE_QRTM_Reg20_W1b(:,im) = IN.DSA_WE_QRTM_Reg20_W1b(:,im) + sum(w_bnt_d .* (ws20_w .* ccn + (1 - ws20_w) .* cdn), 2);

        ws25_w = b2 ./ (b2 + s25 + b2 .* iv_w);
        IS.DSA_WE_QRTM_Reg25_W1b(:,im) = IS.DSA_WE_QRTM_Reg25_W1b(:,im) + sum(w_bnt_d .* (ws25_w .* ccs + (1 - ws25_w) .* cds), 2);
        IN.DSA_WE_QRTM_Reg25_W1b(:,im) = IN.DSA_WE_QRTM_Reg25_W1b(:,im) + sum(w_bnt_d .* (ws25_w .* ccn + (1 - ws25_w) .* cdn), 2);

        % Hybrid WE_Disp + UQW1b amplitude kernel
        ts_we = min(max(-log(b_WE2) / (pi * f), 0.0), xg_we(end) - 1e-6);
        T1_amp = uq_tab(f, xg_we, sig, f);
        u = ts_we / dxg_we; i0 = min(floor(u), numel(xg_we)-2); ww = u - i0; i0 = i0 + 1;
        A1a = T1_amp.A(i0).*(1-ww) + T1_amp.A(i0+1).*ww;
        C1a = T1_amp.C(i0).*(1-ww) + T1_amp.C(i0+1).*ww;
        H_hyb = (A1a + s_ray_floor*C1a + iv_w) ./ (1 + s_ray_floor*C1a + iv_w);
        IS.WE_Disp_UQW1b_25(:,im) = IS.WE_Disp_UQW1b_25(:,im) + real(sum((w_bnt_d .* H_hyb) .* cds, 2));
        IN.WE_Disp_UQW1b_25(:,im) = IN.WE_Disp_UQW1b_25(:,im) + real(sum((w_bnt_d .* H_hyb) .* cdn, 2));

        if im == m1_idx
            H_hyb0 = (A1a + s_ray_floor*C1a) ./ (1 + s_ray_floor*C1a);
            IS_nf0.WE_Disp_UQW1b_25      = IS_nf0.WE_Disp_UQW1b_25      + real(sum((w_bnt_d .* H_hyb0) .* cds, 2));
            ws15_0 = b2 ./ (b2 + s15);
            ws20_0 = b2 ./ (b2 + s20);
            ws25_0 = b2 ./ (b2 + s25);
            IS_nf0.DSA_WE_QRTM_Reg15_W1b = IS_nf0.DSA_WE_QRTM_Reg15_W1b + sum(w_bnt_d .* (ws15_0 .* ccs + (1 - ws15_0) .* cds), 2);
            IS_nf0.DSA_WE_QRTM_Reg20_W1b = IS_nf0.DSA_WE_QRTM_Reg20_W1b + sum(w_bnt_d .* (ws20_0 .* ccs + (1 - ws20_0) .* cds), 2);
            IS_nf0.DSA_WE_QRTM_Reg25_W1b = IS_nf0.DSA_WE_QRTM_Reg25_W1b + sum(w_bnt_d .* (ws25_0 .* ccs + (1 - ws25_0) .* cds), 2);
        end
    end
    clear Cs_ds_all Cs_dn_all Cs_cs_all Cs_cn_all bWE2_all
    fprintf('  [%s WE-QRTM m=%.2f (%d/%d)] done in %.1fs\n', mname, ms(im), im, nm, toc(t_m));
end
time_we_total = toc(t_we);

%% PHASE 5: Score ALL 24 Methods + Explicit WE_QRTM_Reg15/20/25 Activation Deltas
ref_2d = core.prep_image(I_ref, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_hf = core.highpass_kz(ref_2d, P.dx, 10.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf = log10(rms_w(ref_2d, W_targ) / max(rms_w(ref_2d, W_flank), 1e-30));

out = struct( ...
    'model', mname, 'q_err_desc', q_desc, 'cfg_preset', cfg_preset, 'seed', seed, 'snr_db', snr_db, 'm', ms, ...
    'we_reg_params', struct('s15', s15, 's20', s20, 's25', s25, 'dormant_s70_removed_from_we_qrtm', true), ...
    'dip_stats', dip_stats, 'xmir_stats', xmir_stats, 'noise_acc', noise_acc, ...
    'compute_cost', struct( ...
        'time_fd_gsls_gen_s', time_fd_gen, 'acoustic_LU_total', nf, 'we_qrtm_LU_per_m', nf, ...
        'we_qrtm_LU_total_all_m', nf * nm, 'we_lu_counts', we_lu_counts, ...
        'time_acoustic_plus_fwd_s', time_acoustic_mig, 'time_uq_eval_s', time_uq_eval, ...
        'time_we_qrtm_all_s', time_we_total), ...
    'we_reg_activation', struct('ws_quantiles', ws_diag), ...
    'NoiseFree_m1', struct(), 'W_deep', struct(), 'elapsed_s', 0);

nf0_keys = { ...
    'DSA_Str_UQW1b_25', 'DSA_Bent_v1_UQW1b_25', 'DSA_Bent_v2_W1b_25', 'DSA_Bent_v2_UQW1b_25', ...
    'WE_Disp_UQW1b_25', 'DSA_WE_QRTM_Reg15_W1b', 'DSA_WE_QRTM_Reg20_W1b', 'DSA_WE_QRTM_Reg25_W1b'};

% Precompute WE_QRTM_Unreg prepared noisy images in W_deep for exact rel_L2 activation deltas
T_unreg = zeros(numel(iz_w), numel(ix_w), nm);
for c = 1:nm
    Su = core.prep_image(IS.WE_QRTM_Unreg(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    Nu = core.prep_image(IN.WE_QRTM_Unreg(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    Tu = Su + Nu;
    T_unreg(:,:,c) = Tu(iz_w, ix_w);
end

save_imgs = struct('ref_2d', single(ref_2d), 'z_in', z_in, 'x_in', x_in);
reg_rel_l2 = struct();
reg_keys = {'WE_QRTM_Reg15', 'WE_QRTM_Reg20', 'WE_QRTM_Reg25', ...
            'DSA_WE_QRTM_Reg15', 'DSA_WE_QRTM_Reg20', 'DSA_WE_QRTM_Reg25', ...
            'DSA_WE_QRTM_Reg15_W1b', 'DSA_WE_QRTM_Reg20_W1b', 'DSA_WE_QRTM_Reg25_W1b'};

for k = 1:numel(mnames)
    key = mnames{k}; Sm = IS.(key); Nm = IN.(key); nc = size(Sm, 2); c_m1 = min(m1_idx, nc);
    if ismember(key, nf0_keys)
        S_m1 = core.prep_image(IS_nf0.(key), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    else
        S_m1 = core.prep_image(Sm(:, c_m1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    end
    S_m1_hf = core.highpass_kz(S_m1, P.dx, 10.0);
    out.NoiseFree_m1.(key) = struct( ...
        'E1',    core.score_e1(S_m1, ref_2d, iz_w, ix_w), ...
        'E1_HF', core.score_e1(S_m1_hf, ref_hf, iz_w, ix_w), ...
        'E_amp', abs(log10(rms_w(S_m1, W_targ)/max(rms_w(S_m1, W_flank),1e-30)) - ref_rcf));

    e1 = zeros(1, nc); e1h = e1; eamp = e1; snr = e1; smf = e1; rl2 = zeros(1, nc);
    for c = 1:nc
        S2 = core.prep_image(Sm(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        N2 = core.prep_image(Nm(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        T2 = S2 + N2; Th = core.highpass_kz(T2, P.dx, 10.0);
        e1(c)   = core.score_e1(T2, ref_2d, iz_w, ix_w);
        e1h(c)  = core.score_e1(Th, ref_hf, iz_w, ix_w);
        snr(c)  = 10*log10(sum(S2(iz_w,ix_w).^2,'all') / max(sum(N2(iz_w,ix_w).^2,'all'), 1e-30));
        eamp(c) = abs(log10(rms_w(T2, W_targ)/max(rms_w(T2, W_flank),1e-30)) - ref_rcf);
        smf(c)  = core.steep_smile_frac(T2(ovb_z, ovb_x), P.dx, 35.0, 4.0, 35.0);
        if ismember(key, reg_keys)
            Tw = T2(iz_w, ix_w); Tu = T_unreg(:,:,c);
            rl2(c) = norm(Tw(:) - Tu(:)) / max(norm(Tu(:)), 1e-30);
        end
        if c == c_m1 && ismember(key, {'RAW_R0','WE_QRTM_Unreg','WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25','DSA_WE_QRTM_Reg15_W1b','DSA_Str_UQW1b_25','DSA_Bent_v2_UQW1b_25','WE_Disp_UQW1b_25'})
            save_imgs.([key '_m1']) = single(T2);
        end
        if c == 1 && nc > 1 && ismember(key, {'WE_QRTM_Unreg','WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25','DSA_WE_QRTM_Reg15_W1b','DSA_Str_UQW1b_25','DSA_Bent_v2_UQW1b_25','WE_Disp_UQW1b_25'})
            save_imgs.([key '_mlow']) = single(T2);
        end
    end
    if ismember(key, reg_keys), reg_rel_l2.(key) = rl2; end
    out.W_deep.(key) = struct( ...
        'E1', e1, 'E1_mean', mean(e1), 'E1_HF', e1h, 'E1_HF_mean', mean(e1h), ...
        'E_amp', eamp, 'E_amp_mean', mean(eamp), ...
        'SNR_img_dB', snr, 'SNR_img_dB_mean', mean(snr), ...
        'Smile_Frac', smf, 'Smile_Frac_mean', mean(smf));
    fprintf('  %-23s | NF(m=1): E1=%.4f Ea=%.3f | Noisy: E1=%.4f (m_lo=%.3f m1=%.3f) Ea=%.3f SNR=%+5.2fdB Sm=%.1f%%\n', ...
        key, out.NoiseFree_m1.(key).E1, out.NoiseFree_m1.(key).E_amp, mean(e1), e1(1), e1(c_m1), mean(eamp), mean(snr), mean(smf)*100);
end

% Explicit |WE_QRTM_Unreg - WE_QRTM_Reg*| activation summary block
e1_unr = out.W_deep.WE_QRTM_Unreg.E1;
for ik = 1:numel(reg_keys)
    rk = reg_keys{ik};
    d_e1 = out.W_deep.(rk).E1 - e1_unr;
    out.we_reg_activation.(rk) = struct( ...
        'delta_E1_vs_Unreg',          d_e1, ...
        'abs_delta_E1_m_lo',          abs(d_e1(1)), ...
        'abs_delta_E1_m1',            abs(d_e1(m1_idx)), ...
        'abs_delta_E1_max',           max(abs(d_e1)), ...
        'rel_L2_vs_Unreg',            reg_rel_l2.(rk), ...
        'rel_L2_vs_Unreg_m_lo',       reg_rel_l2.(rk)(1), ...
        'rel_L2_vs_Unreg_m1',         reg_rel_l2.(rk)(m1_idx));
end

out.elapsed_s = toc(t_all);
img_dir = 'D:\tmp_uqrtm_p0_remediation_20261202\synth_imgs';
if ~isfolder(img_dir), mkdir(img_dir); end
save(fullfile(img_dir, ['imgs_' mname '.mat']), '-struct', 'save_imgs', '-v7.3');
end
