function run_synth_p1_gsls_multiseed(mnames, n_seeds, nthreads)
% P1-1 + P1-2 + P1-3 + P1-4 Unified Independent GSLS-FD Multi-Seed Synthetic Benchmark (S1-S6)
%   - P1-1: Independent 8th-order staggered-grid 3-SLS time-domain GSLS-FD gathers (ZERO Helmholtz
%           inverse crime across ALL S1-S6!) + N=5 independent laterally correlated noise seeds
%           (per-seed blind dip, blind noise estimation, mean +/- std, paired t-stat & wins/5).
%   - P1-2: Dimensionless frequency-normalized velocity-weighted RTM Laplacian L_f[I_f] = cos^2(theta)*I_f
%           applied symmetrically per frequency to I_ref, B=1/B=300 noise estimation, and ALL 27 methods
%           (eliminates S6 Chalk-cap diving-wave backscattering with zero omega^2 tilt and zero 1/v^2 bias);
%           NoLap unfiltered scores are recorded side-by-side for full transparency.
%   - P1-3: True 2D Factored-Eikonal Soft-DSA-Bent-v2 (soft_dip_shrinkage phi0=8deg + decoupled
%           surf_max_deg / inc_max_deg) vs symmetric Soft-DSA-Str and legacy DSA_Str / DSA_Bent_v1/v2.
%   - P1-4: Full alpha-weighted relative-risk Bayesian Pareto frontier on Soft-DSA-Bent-v2:
%           UQW1b (alpha=0, s70), UQWRel025 (alpha=0.25, s70), UQWSym (alpha=0.50, s70),
%           and primary candidate UQWSym20 (alpha=0.50, s20), head-to-head against active
%           15 / 20 / 25 dB wave-equation Q-RTM (WE_QRTM_Reg*, SoftDSA_WE_QRTM_Reg*,
%           SoftDSA_WE_QRTM_Reg*_W1b — ZERO dormant s70 in WE-QRTM blocks).

if nargin < 1 || isempty(mnames)
    mnames = {'S1_Chimney_Base','S2_StrongGrad_SteepDip','S3_SharpQ_Multipath', ...
              'S4_NonScalar_SpatialQ','S5_FD_GSLS_NoInvCrime','S6_VolveTwin_ChalkGrad'};
end
if ischar(mnames) || isstring(mnames), mnames = {char(mnames)}; end
if nargin < 2 || isempty(n_seeds),  n_seeds  = 5; end
if nargin < 3 || isempty(nthreads), nthreads = 6; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-xmir-qrtm-20261126\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);
core = uq_rtm_p1_core();

for im = 1:numel(mnames)
    mname = mnames{im};
    fn_out = fullfile(res_dir, ['synth_' mname '.json']);
    if isfile(fn_out)
        fprintf('[P1 Synth] Skipping %s (already exists: %s)\n', mname, fn_out);
        continue;
    end
    out = run_one_model_p1(mname, n_seeds, core);
    fid = fopen(fn_out, 'w', 'n', 'UTF-8');
    fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
    fclose(fid);
    fprintf('[P1 Synth] Saved %s (%.1fs)\n\n', fn_out, out.elapsed_s);
end
end

function out = run_one_model_p1(mname, n_seeds, core)
t_all = tic;
[P, ~, v_mig, Q_true, Q_mig_base, rec_mask, W_targ, W_flank, ms, seed0, ~, q_desc, cfg_preset] = ...
    build_synth_model_p1(mname, core);
cfg = core.default_cfg(cfg_preset);

% Load strictly independent 8th-order time-domain 3-SLS GSLS-FD noise-free gathers
fd_file = fullfile('D:\tmp_uqrtm_p1_geophysics_20261202', ['gsls_fd_' mname '.mat']);
if ~isfile(fd_file)
    error('Missing GSLS-FD gather file %s. Run gen_gsls_fd_gathers_p1 first.', fd_file);
end
S_fd = load(fd_file);
D_el_all  = S_fd.D_el_all;
D_vi_all  = S_fd.D_vi_all;
W_src_vec = double(S_fd.W_src_vec);
freqs     = double(S_fd.freqs);
time_fd_gen = S_fd.time_fd_gen;
clear S_fd

nf = numel(freqs); nm = numel(ms);
m1_idx = find(abs(ms - 1.0) < 1e-9, 1);
ns = numel(P.ixs); nr = numel(P.ixr); N = P.nz * P.nx;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
isrc = sub2ind([P.nz P.nx], P.izs*ones(1,ns), P.ixs);
irec = sub2ind([P.nz P.nx], P.izs*ones(1,nr), P.ixr);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
v_in_2d = double(v_mig(P.in{1}, P.in{2}));
xs = P.x(P.ixs); xr = P.x(P.ixr);
xr_lo = zeros(1, ns); xr_hi = zeros(1, ns);
for k = 1:ns
    act_r = xr(rec_mask(:, k));
    xr_lo(k) = min(act_r); xr_hi(k) = max(act_r);
end
iz_w = find(z_in >= 560 & z_in <= 950);
ix_w = find(x_in >= 180 & x_in <= 1420);
w_deep_mask = (Zin(:) >= 560 & Zin(:) <= 950) & (Xin(:) >= 180 & Xin(:) <= 1420);
ovb_z = find(z_in >= 180 & z_in <= 520);
ovb_x = find(x_in >= 180 & x_in <= 1420);

fref = 25.0; sig = cfg.sig;
s15 = gain_s(15); s20 = gain_s(20); s25 = gain_s(25);
s_ray_floor = gain_s(70);

%% PHASE 1: Additive-Factored Eikonal T & t* (Computed ONCE per model)
t_eik = tic;
s_mig = 1.0 ./ v_mig; eps_q = 0.5;
F_T = zeros(P.nz, P.nx, ns, 'single'); F_ts = F_T;
for k = 1:ns
    F_T(:,:,k)  = single(core.eikonal_factored(s_mig, P.dx, P.izs, P.ixs(k), 6));
    F_ts(:,:,k) = single((eikonal_fs(s_mig.*(1 + eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k)) - ...
                          eikonal_fs(s_mig.*(1 - eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k))) / (2*eps_q));
end
time_eik = toc(t_eik);

%% Generate Independent Calibration Seed + N Evaluation Noise Seeds (l30 laterally correlated)
target_snr_dB = 4.0;
corr_sig = 5.0; rc = ceil(3*corr_sig);
g_nc = exp(-0.5*((-rc:rc)'/corr_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));
eval_seeds = seed0 + 100 * (0:(n_seeds - 1));
cal_seed   = seed0 - 1;

N_cal_unit = zeros(nr, ns, nf, 'single');
rng(cal_seed, 'twister');
for jf = 1:nf
    N_cal_unit(:,:,jf) = single(conv2(g_nc, 1, (1/sqrt(2))*(randn(nr,ns)+1i*randn(nr,ns)), 'same') .* rec_mask);
end

N_unit_all = zeros(nr, ns, nf, n_seeds, 'single');
EPS_B1_all = zeros(nr, ns, n_seeds, 'single');
sgn_B300_all = zeros(1, ns, n_seeds, 'single');
for is = 1:n_seeds
    sd = eval_seeds(is);
    rng(sd + 1,   'twister'); EPS_B1_all(:,:,is) = single(2*(rand(nr, ns) > 0.5) - 1);
    rng(sd + 300, 'twister'); sgn_B300_all(:,:,is) = single(2*(rand(1, ns) > 0.5) - 1);
    rng(sd,       'twister');
    for jf = 1:nf
        N_unit_all(:,:,jf,is) = single(conv2(g_nc, 1, (1/sqrt(2))*(randn(nr,ns)+1i*randn(nr,ns)), 'same') .* rec_mask);
    end
end

%% PHASE 2: Acoustic Helmholtz Migration (1 LU/freq shared across cal + ALL N seeds!)
t_ac = tic;
Cs_sig_all = zeros(nin, ns, nf, 'single');
Cs_nu_unit = zeros(nin, ns, nf, n_seeds, 'single');
Cs_b1_sig  = zeros(nin, ns, nf, n_seeds, 'single'); % V_adj(D_vi .* EPS_B1)
Cs_b1_nu   = zeros(nin, ns, nf, n_seeds, 'single'); % V_adj(N_unit .* EPS_B1)
I_ref_raw  = zeros(nin, 1); I_ref_lap  = zeros(nin, 1);
I_raw_s_lap = zeros(nin, 1); I_raw_ncal_lap = zeros(nin, 1);

for jf = 1:nf
    f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src);
    Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg

    D_el = double(D_el_all(:,:,jf)) .* rec_mask;
    D_vi = double(D_vi_all(:,:,jf)) .* rec_mask;

    % Batch solve: [D_el, D_vi, N_cal_unit, N_unit(1..n_seeds), D_vi.*EPS_B1(1..n_seeds), N_unit.*EPS_B1(1..n_seeds)]
    n_blk = 3 + 3 * n_seeds;
    b_all = zeros(N, ns * n_blk);
    b_all(irec, 1:ns)                 = D_el;
    b_all(irec, (ns+1):(2*ns))        = D_vi;
    b_all(irec, (2*ns+1):(3*ns))      = double(N_cal_unit(:,:,jf));
    for is = 1:n_seeds
        nu_is = double(N_unit_all(:,:,jf,is));
        e1_is = double(EPS_B1_all(:,:,is));
        o1 = (3 + (is-1))*ns;
        o2 = (3 + n_seeds + (is-1))*ns;
        o3 = (3 + 2*n_seeds + (is-1))*ns;
        b_all(irec, (o1+1):(o1+ns)) = nu_is;
        b_all(irec, (o2+1):(o2+ns)) = D_vi .* e1_is;
        b_all(irec, (o3+1):(o3+ns)) = nu_is .* e1_is;
    end
    V_all = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_all, P.dx);
    clear Lm Um Pm Qm Rm b_all

    V_el   = V_all(lin, 1:ns);
    V_vi   = V_all(lin, (ns+1):(2*ns));
    V_ncal = V_all(lin, (2*ns+1):(3*ns));

    ref_f = real(sum(Us_c .* V_el, 2));
    I_ref_raw = I_ref_raw + ref_f;
    I_ref_lap = I_ref_lap + reshape(core.laplacian_norm_2d(reshape(ref_f, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1);

    cs_f = Us_c .* V_vi;
    Cs_sig_all(:,:,jf) = single(cs_f);
    rs_f = real(sum(cs_f, 2));
    rn_cal_f = real(sum(Us_c .* V_ncal, 2));
    I_raw_s_lap    = I_raw_s_lap    + reshape(core.laplacian_norm_2d(reshape(rs_f, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1);
    I_raw_ncal_lap = I_raw_ncal_lap + reshape(core.laplacian_norm_2d(reshape(rn_cal_f, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1);

    for is = 1:n_seeds
        o1 = (3 + (is-1))*ns;
        o2 = (3 + n_seeds + (is-1))*ns;
        o3 = (3 + 2*n_seeds + (is-1))*ns;
        Cs_nu_unit(:,:,jf,is) = single(Us_c .* V_all(lin, (o1+1):(o1+ns)));
        Cs_b1_sig(:,:,jf,is)  = single(Us_c .* V_all(lin, (o2+1):(o2+ns)));
        Cs_b1_nu(:,:,jf,is)   = single(Us_c .* V_all(lin, (o3+1):(o3+ns)));
    end
    clear V_all
end
time_ac = toc(t_ac);

% Self-calibrate universal sig_n from independent cal_seed so RAW_R0 FreqNormLap SNR_img == +4.0 dB
S_cal_2d = core.prep_image(I_raw_s_lap,    P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
N_cal_2d = core.prep_image(I_raw_ncal_lap, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
snr_unit_lin = sum(S_cal_2d(iz_w, ix_w).^2, 'all') / max(sum(N_cal_2d(iz_w, ix_w).^2, 'all'), 1e-30);
sig_n = sqrt(snr_unit_lin / (10^(target_snr_dB / 10.0)));
[~, jf22] = min(abs(freqs - 22.0));
Dcal22 = double(D_vi_all(:,:,jf22)) .* rec_mask;
eff_data_snr_db = 20.0 * log10(sqrt(mean(abs(Dcal22(rec_mask)).^2)) / max(sig_n, 1e-30));

%% Per-Seed Blind Dip, Geometry (Str/SoftStr/BentV1/BentV2/SoftBentV2) & Noise Priors (Lap + NoLap)
geom_all = cell(1, n_seeds);
noise_acc_lap_seeds = cell(1, n_seeds);
noise_acc_raw_seeds = cell(1, n_seeds);
dip_stats_seeds = cell(1, n_seeds);
xmir_stats_seeds = cell(1, n_seeds);
fa = (freqs >= 10.0 & freqs <= 35.0);
l2e = @(e, t) median(arrayfun(@(j) median(log2(max(double(e(w_deep_mask,j)),1e-6)./max(double(t(w_deep_mask,j)),1e-6))), find(fa)));

for is = 1:n_seeds
    % Blind R0 image (FreqNormLap) for blind dip estimation on seed `is`
    I_R0_lap_is = zeros(nin, 1);
    for jf = 1:nf
        f = freqs(jf);
        raw_f = real(sum(double(Cs_sig_all(:,:,jf)) + sig_n * double(Cs_nu_unit(:,:,jf,is)), 2));
        I_R0_lap_is = I_R0_lap_is + reshape(core.laplacian_norm_2d(reshape(raw_f, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1);
    end
    R0_2d_is = core.prep_image(I_R0_lap_is, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [phi_eff, c_st, phi_raw] = core.blind_dip(R0_2d_is, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
    phi_soft = core.soft_dip_shrinkage(phi_raw, c_st, cfg.soft_phi0_deg);

    [w_str, TS_str, xm_str]  = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff(:),  F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
    [w_sstr, TS_sstr]        = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_soft(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
    [w_v1, TS_v1, ~]         = core.build_dsa_bent_v1(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, F_T, F_ts, cfg);
    [w_v2, TS_v2, ~]         = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, c_st, F_T, F_ts, cfg);
    [w_sv2, TS_sv2, db_sv2]  = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_soft, c_st, F_T, F_ts, cfg);

    % Compute frequency-normalized Laplacian & NoLap band-flip SNR priors for all 5 geometries
    glist = struct('str', w_str, 'sstr', w_sstr, 'v1', w_v1, 'v2', w_v2, 'sv2', w_sv2);
    gkeys = fieldnames(glist);
    iv_lap = struct(); iv_raw = struct(); n_eff_s = struct();
    sgn3 = double(sgn_B300_all(:,:,is));

    for ig = 1:numel(gkeys)
        gk = gkeys{ig}; wd = double(glist.(gk));
        n_eff_g = median(sum(wd(w_deep_mask,:),2).^2 ./ max(sum(wd(w_deep_mask,:).^2,2), 1e-12));
        n_eff_s.(gk) = n_eff_g;
        It_L = zeros(nin, nf, 'single'); If1_L = It_L; If3_L = It_L; Is_L = It_L; In_L = It_L;
        It_R = It_L; If1_R = It_L; If3_R = It_L; Is_R = It_L; In_R = It_L;
        for jf = 1:nf
            f = freqs(jf);
            cs = double(Cs_sig_all(:,:,jf));
            cn = sig_n * double(Cs_nu_unit(:,:,jf,is));
            ct = cs + cn;
            cb = double(Cs_b1_sig(:,:,jf,is)) + sig_n * double(Cs_b1_nu(:,:,jf,is));
            t_r  = real(sum(wd .* ct, 2));
            f1_r = real(sum(wd .* cb, 2));
            f3_r = real(sum((wd .* ct) .* sgn3, 2));
            It_R(:,jf)  = single(t_r);
            If1_R(:,jf) = single(f1_r);
            If3_R(:,jf) = single(f3_r);
            It_L(:,jf)  = single(reshape(core.laplacian_norm_2d(reshape(t_r,  P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1));
            If1_L(:,jf) = single(reshape(core.laplacian_norm_2d(reshape(f1_r, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1));
            If3_L(:,jf) = single(reshape(core.laplacian_norm_2d(reshape(f3_r, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1));
            if strcmp(gk, 'sv2')
                s_r = real(sum(wd .* cs, 2));
                n_r = real(sum(wd .* cn, 2));
                Is_R(:,jf) = single(s_r); In_R(:,jf) = single(n_r);
                Is_L(:,jf) = single(reshape(core.laplacian_norm_2d(reshape(s_r, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1));
                In_L(:,jf) = single(reshape(core.laplacian_norm_2d(reshape(n_r, P.nzi, P.nxi), v_in_2d, P.dx, f), nin, 1));
            end
        end
        b1_L = core.band_inv_snr(It_L, If1_L, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        b3_L = core.band_inv_snr(It_L, If3_L, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        [eb_L, ~, deb_L] = core.est_eb_v2(b1_L, b3_L, n_eff_g, cfg.eb_eps_min);
        iv_lap.(gk) = eb_L;

        b1_R = core.band_inv_snr(It_R, If1_R, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        b3_R = core.band_inv_snr(It_R, If3_R, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        [eb_R, ~, deb_R] = core.est_eb_v2(b1_R, b3_R, n_eff_g, cfg.eb_eps_min);
        iv_raw.(gk) = eb_R;

        if strcmp(gk, 'sv2')
            tr_L = core.true_inv_snr(Is_L, In_L, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
            tr_R = core.true_inv_snr(Is_R, In_R, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
            noise_acc_lap_seeds{is} = struct('n_eff_sv2', n_eff_g, 'B1_log2err', l2e(b1_L, tr_L), ...
                'B300_raw_log2err', l2e(b3_L, tr_L), 'B300_deb_log2err', l2e(deb_L, tr_L), 'EBv2_log2err', l2e(eb_L, tr_L));
            noise_acc_raw_seeds{is} = struct('n_eff_sv2', n_eff_g, 'B1_log2err', l2e(b1_R, tr_R), ...
                'B300_raw_log2err', l2e(b3_R, tr_R), 'B300_deb_log2err', l2e(deb_R, tr_R), 'EBv2_log2err', l2e(eb_R, tr_R));
        end
    end

    wd_mat = repmat(w_deep_mask, 1, ns);
    act_wd = wd_mat & ((w_str > 0.1) | (w_sv2 > 0.1)) & (~db_sv2.turned);
    xmir_stats_seeds{is} = struct( ...
        'n_eff_str', n_eff_s.str, 'n_eff_sstr', n_eff_s.sstr, 'n_eff_v1', n_eff_s.v1, ...
        'n_eff_v2', n_eff_s.v2, 'n_eff_sv2', n_eff_s.sv2, ...
        'W_deep_med_dxmir_m', median(abs(double(db_sv2.xmir(act_wd)) - double(xm_str(act_wd)))), ...
        'W_deep_turned_pct', mean(db_sv2.turned(wd_mat)) * 100);
    dip_stats_seeds{is} = struct( ...
        'med_abs_phi_eff_deg', median(abs(rad2deg(phi_eff(w_deep_mask)))), ...
        'med_abs_phi_soft_deg', median(abs(rad2deg(phi_soft(w_deep_mask)))), ...
        'med_coh', median(c_st(w_deep_mask)));

    geom_all{is} = struct( ...
        'w_str', w_str, 'TS_str', TS_str, 'w_sstr', w_sstr, 'TS_sstr', TS_sstr, ...
        'w_v1', w_v1, 'TS_v1', TS_v1, 'w_v2', w_v2, 'TS_v2', TS_v2, ...
        'w_sv2', w_sv2, 'TS_sv2', TS_sv2, 'iv_lap', iv_lap, 'iv_raw', iv_raw);
end
clear Cs_b1_sig Cs_b1_nu

fprintf('=== P1 %s (%s, N=%d seeds, eff_data_snr=%+.2f dB, preset=%s) ===\n', ...
    mname, q_desc, n_seeds, eff_data_snr_db, cfg_preset);
fprintf('  n_eff(Str/v1/v2/SoftV2)=%.1f/%.1f/%.1f/%.1f | Noise EBv2 l2: NoLap=%+.2f -> FreqNormLap=%+.2f\n', ...
    xmir_stats_seeds{1}.n_eff_str, xmir_stats_seeds{1}.n_eff_v1, xmir_stats_seeds{1}.n_eff_v2, xmir_stats_seeds{1}.n_eff_sv2, ...
    mean(cellfun(@(s) s.EBv2_log2err, noise_acc_raw_seeds)), mean(cellfun(@(s) s.EBv2_log2err, noise_acc_lap_seeds)));

%% PHASE 3: Evaluate ALL 27 Methods across ALL N=5 Seeds (BOTH FreqNormLap & NoLap!)
mnames = { ...
    'RAW_R0', 'DSA_Str_R0', 'SoftDSA_Str_R0', 'DSA_Bent_v1_R0', 'DSA_Bent_v2_R0', 'SoftDSA_Bent_v2_R0', ...
    'WE_Q_Adj', 'WE_Q_DispOnly', 'SoftDSA_WE_DispOnly', ...
    'WE_QRTM_Unreg', 'WE_QRTM_ZhuLP', ...
    'WE_QRTM_Reg15', 'WE_QRTM_Reg20', 'WE_QRTM_Reg25', ...
    'SoftDSA_WE_QRTM_Reg15', 'SoftDSA_WE_QRTM_Reg20', 'SoftDSA_WE_QRTM_Reg25', ...
    'SoftDSA_WE_QRTM_Reg15_W1b', 'SoftDSA_WE_QRTM_Reg20_W1b', 'SoftDSA_WE_QRTM_Reg25_W1b', ...
    'SoftDSA_Str_IQ70_25', 'SoftDSA_Str_UQW1b_25', 'SoftDSA_Str_UQWSym20_25', ...
    'DSA_Bent_v1_UQW1b_25', 'DSA_Bent_v2_UQW1b_25', 'SoftDSA_Bent_v2_W1b_25', ...
    'SoftDSA_Bent_v2_UQW1b_25', 'SoftDSA_Bent_v2_UQWRel025_25', 'SoftDSA_Bent_v2_UQWSym_25', ...
    'SoftDSA_Bent_v2_UQWSym20_25', 'WE_Disp_UQWSym20_25'};
r0_list = {'RAW_R0', 'DSA_Str_R0', 'SoftDSA_Str_R0', 'DSA_Bent_v1_R0', 'DSA_Bent_v2_R0', 'SoftDSA_Bent_v2_R0'};

IS_L = struct(); IN_L = struct(); IS_R = struct(); IN_R = struct(); IS_nf0_L = struct(); IS_nf0_R = struct();
for k = 1:numel(mnames)
    key = mnames{k};
    nc = 1 + (nm - 1) * ~ismember(key, r0_list);
    IS_L.(key) = zeros(nin, nc, n_seeds, 'single'); IN_L.(key) = zeros(nin, nc, n_seeds, 'single');
    IS_R.(key) = zeros(nin, nc, n_seeds, 'single'); IN_R.(key) = zeros(nin, nc, n_seeds, 'single');
    IS_nf0_L.(key) = zeros(nin, 1); IS_nf0_R.(key) = zeros(nin, 1);
end

t_uq = tic;
xmax_all = 0;
for is = 1:n_seeds
    g = geom_all{is};
    xmax_all = max(xmax_all, double(max([max(g.TS_str(:)), max(g.TS_sstr(:)), max(g.TS_v1(:)), max(g.TS_v2(:)), max(g.TS_sv2(:))])));
end
xmax = 1.05 * xmax_all / min(ms);
xg = linspace(0, xmax, 1201); dxg = xg(2);

lap_col = @(vec, f_val) single(reshape(core.laplacian_norm_2d(reshape(double(vec), P.nzi, P.nxi), v_in_2d, P.dx, f_val), nin, 1));

for jf = 1:nf
    f = freqs(jf);
    Cs_s = double(Cs_sig_all(:,:,jf));
    T0    = core.uq_tab_rel(f, xg, 0.0, 0.00, fref);
    Ta0   = core.uq_tab_rel(f, xg, sig, 0.00, fref);
    Ta025 = core.uq_tab_rel(f, xg, sig, 0.25, fref);
    Ta050 = core.uq_tab_rel(f, xg, sig, 0.50, fref);

    raw_s_r = single(real(sum(Cs_s, 2)));
    raw_s_l = lap_col(raw_s_r, f);

    for is = 1:n_seeds
        g = geom_all{is};
        Cs_n = sig_n * double(Cs_nu_unit(:,:,jf,is));
        raw_n_r = single(real(sum(Cs_n, 2)));
        raw_n_l = lap_col(raw_n_r, f);

        IS_R.RAW_R0(:,1,is) = IS_R.RAW_R0(:,1,is) + raw_s_r; IN_R.RAW_R0(:,1,is) = IN_R.RAW_R0(:,1,is) + raw_n_r;
        IS_L.RAW_R0(:,1,is) = IS_L.RAW_R0(:,1,is) + raw_s_l; IN_L.RAW_R0(:,1,is) = IN_L.RAW_R0(:,1,is) + raw_n_l;

        % R0 gated geometries
        r0_pairs = {{'DSA_Str_R0', g.w_str}, {'SoftDSA_Str_R0', g.w_sstr}, {'DSA_Bent_v1_R0', g.w_v1}, ...
                    {'DSA_Bent_v2_R0', g.w_v2}, {'SoftDSA_Bent_v2_R0', g.w_sv2}};
        for ip = 1:numel(r0_pairs)
            nm_p = r0_pairs{ip}{1}; wp = double(r0_pairs{ip}{2});
            sr = single(real(sum(wp .* Cs_s, 2))); nr_ = single(real(sum(wp .* Cs_n, 2)));
            IS_R.(nm_p)(:,1,is) = IS_R.(nm_p)(:,1,is) + sr; IN_R.(nm_p)(:,1,is) = IN_R.(nm_p)(:,1,is) + nr_;
            IS_L.(nm_p)(:,1,is) = IS_L.(nm_p)(:,1,is) + lap_col(sr, f); IN_L.(nm_p)(:,1,is) = IN_L.(nm_p)(:,1,is) + lap_col(nr_, f);
        end

        % Ray compensation operators (Lap uses iv_lap, NoLap uses iv_raw for strict consistency)
        w_sstr = double(g.w_sstr); TS_sstr = double(g.TS_sstr);
        w_v1   = double(g.w_v1);   TS_v1   = double(g.TS_v1);
        w_v2   = double(g.w_v2);   TS_v2   = double(g.TS_v2);
        w_sv2  = double(g.w_sv2);  TS_sv2  = double(g.TS_sv2);

        iv_sstr_L = double(g.iv_lap.sstr(:,jf)); iv_sstr_R = double(g.iv_raw.sstr(:,jf));
        iv_v1_L   = double(g.iv_lap.v1(:,jf));   iv_v1_R   = double(g.iv_raw.v1(:,jf));
        iv_v2_L   = double(g.iv_lap.v2(:,jf));   iv_v2_R   = double(g.iv_raw.v2(:,jf));
        iv_sv2_L  = double(g.iv_lap.sv2(:,jf));  iv_sv2_R  = double(g.iv_raw.sv2(:,jf));

        for im = 1:nm
            % --- SoftDSA_Str family ---
            [A0,C0,P0] = interp_tab_mat(T0,    TS_sstr/ms(im), dxg, numel(xg));
            [A1,C1,P1] = interp_tab_mat(Ta0,   TS_sstr/ms(im), dxg, numel(xg));
            [A5,C5,P5] = interp_tab_mat(Ta050, TS_sstr/ms(im), dxg, numel(xg));
            Hiq = (A0 + s_ray_floor*P0.*C0) ./ (1 + s_ray_floor*C0);
            sr = single(real(sum((w_sstr.*Hiq).*Cs_s,2))); nr_ = single(real(sum((w_sstr.*Hiq).*Cs_n,2)));
            IS_R.SoftDSA_Str_IQ70_25(:,im,is)=IS_R.SoftDSA_Str_IQ70_25(:,im,is)+sr; IN_R.SoftDSA_Str_IQ70_25(:,im,is)=IN_R.SoftDSA_Str_IQ70_25(:,im,is)+nr_;
            IS_L.SoftDSA_Str_IQ70_25(:,im,is)=IS_L.SoftDSA_Str_IQ70_25(:,im,is)+lap_col(sr,f); IN_L.SoftDSA_Str_IQ70_25(:,im,is)=IN_L.SoftDSA_Str_IQ70_25(:,im,is)+lap_col(nr_,f);

            H_L = (A1 + (s_ray_floor*C1 + iv_sstr_L).*P1) ./ (1 + s_ray_floor*C1 + iv_sstr_L);
            H_R = (A1 + (s_ray_floor*C1 + iv_sstr_R).*P1) ./ (1 + s_ray_floor*C1 + iv_sstr_R);
            IS_L.SoftDSA_Str_UQW1b_25(:,im,is)=IS_L.SoftDSA_Str_UQW1b_25(:,im,is)+lap_col(real(sum((w_sstr.*H_L).*Cs_s,2)),f);
            IN_L.SoftDSA_Str_UQW1b_25(:,im,is)=IN_L.SoftDSA_Str_UQW1b_25(:,im,is)+lap_col(real(sum((w_sstr.*H_L).*Cs_n,2)),f);
            IS_R.SoftDSA_Str_UQW1b_25(:,im,is)=IS_R.SoftDSA_Str_UQW1b_25(:,im,is)+single(real(sum((w_sstr.*H_R).*Cs_s,2)));
            IN_R.SoftDSA_Str_UQW1b_25(:,im,is)=IN_R.SoftDSA_Str_UQW1b_25(:,im,is)+single(real(sum((w_sstr.*H_R).*Cs_n,2)));

            Hs_L = (A5 + (s20*C5 + iv_sstr_L).*P5) ./ (1 + s20*C5 + iv_sstr_L);
            Hs_R = (A5 + (s20*C5 + iv_sstr_R).*P5) ./ (1 + s20*C5 + iv_sstr_R);
            IS_L.SoftDSA_Str_UQWSym20_25(:,im,is)=IS_L.SoftDSA_Str_UQWSym20_25(:,im,is)+lap_col(real(sum((w_sstr.*Hs_L).*Cs_s,2)),f);
            IN_L.SoftDSA_Str_UQWSym20_25(:,im,is)=IN_L.SoftDSA_Str_UQWSym20_25(:,im,is)+lap_col(real(sum((w_sstr.*Hs_L).*Cs_n,2)),f);
            IS_R.SoftDSA_Str_UQWSym20_25(:,im,is)=IS_R.SoftDSA_Str_UQWSym20_25(:,im,is)+single(real(sum((w_sstr.*Hs_R).*Cs_s,2)));
            IN_R.SoftDSA_Str_UQWSym20_25(:,im,is)=IN_R.SoftDSA_Str_UQWSym20_25(:,im,is)+single(real(sum((w_sstr.*Hs_R).*Cs_n,2)));

            if is == 1 && im == m1_idx
                H0a = (A1 + s_ray_floor*C1.*P1) ./ (1 + s_ray_floor*C1);
                H0s = (A5 + s20*C5.*P5) ./ (1 + s20*C5);
                s0a = real(sum((w_sstr.*H0a).*Cs_s,2)); s0s = real(sum((w_sstr.*H0s).*Cs_s,2));
                IS_nf0_R.SoftDSA_Str_UQW1b_25    = IS_nf0_R.SoftDSA_Str_UQW1b_25    + s0a;
                IS_nf0_L.SoftDSA_Str_UQW1b_25    = IS_nf0_L.SoftDSA_Str_UQW1b_25    + double(lap_col(s0a,f));
                IS_nf0_R.SoftDSA_Str_UQWSym20_25 = IS_nf0_R.SoftDSA_Str_UQWSym20_25 + s0s;
                IS_nf0_L.SoftDSA_Str_UQWSym20_25 = IS_nf0_L.SoftDSA_Str_UQWSym20_25 + double(lap_col(s0s,f));
            end

            % --- Legacy DSA_Bent_v1 & DSA_Bent_v2 ---
            [A1,C1,P1] = interp_tab_mat(Ta0, TS_v1/ms(im), dxg, numel(xg));
            H_L = (A1 + (s_ray_floor*C1 + iv_v1_L).*P1) ./ (1 + s_ray_floor*C1 + iv_v1_L);
            H_R = (A1 + (s_ray_floor*C1 + iv_v1_R).*P1) ./ (1 + s_ray_floor*C1 + iv_v1_R);
            IS_L.DSA_Bent_v1_UQW1b_25(:,im,is)=IS_L.DSA_Bent_v1_UQW1b_25(:,im,is)+lap_col(real(sum((w_v1.*H_L).*Cs_s,2)),f);
            IN_L.DSA_Bent_v1_UQW1b_25(:,im,is)=IN_L.DSA_Bent_v1_UQW1b_25(:,im,is)+lap_col(real(sum((w_v1.*H_L).*Cs_n,2)),f);
            IS_R.DSA_Bent_v1_UQW1b_25(:,im,is)=IS_R.DSA_Bent_v1_UQW1b_25(:,im,is)+single(real(sum((w_v1.*H_R).*Cs_s,2)));
            IN_R.DSA_Bent_v1_UQW1b_25(:,im,is)=IN_R.DSA_Bent_v1_UQW1b_25(:,im,is)+single(real(sum((w_v1.*H_R).*Cs_n,2)));
            if is == 1 && im == m1_idx
                H0 = (A1 + s_ray_floor*C1.*P1) ./ (1 + s_ray_floor*C1); s0 = real(sum((w_v1.*H0).*Cs_s,2));
                IS_nf0_R.DSA_Bent_v1_UQW1b_25 = IS_nf0_R.DSA_Bent_v1_UQW1b_25 + s0;
                IS_nf0_L.DSA_Bent_v1_UQW1b_25 = IS_nf0_L.DSA_Bent_v1_UQW1b_25 + double(lap_col(s0,f));
            end

            [A1,C1,P1] = interp_tab_mat(Ta0, TS_v2/ms(im), dxg, numel(xg));
            H_L = (A1 + (s_ray_floor*C1 + iv_v2_L).*P1) ./ (1 + s_ray_floor*C1 + iv_v2_L);
            H_R = (A1 + (s_ray_floor*C1 + iv_v2_R).*P1) ./ (1 + s_ray_floor*C1 + iv_v2_R);
            IS_L.DSA_Bent_v2_UQW1b_25(:,im,is)=IS_L.DSA_Bent_v2_UQW1b_25(:,im,is)+lap_col(real(sum((w_v2.*H_L).*Cs_s,2)),f);
            IN_L.DSA_Bent_v2_UQW1b_25(:,im,is)=IN_L.DSA_Bent_v2_UQW1b_25(:,im,is)+lap_col(real(sum((w_v2.*H_L).*Cs_n,2)),f);
            IS_R.DSA_Bent_v2_UQW1b_25(:,im,is)=IS_R.DSA_Bent_v2_UQW1b_25(:,im,is)+single(real(sum((w_v2.*H_R).*Cs_s,2)));
            IN_R.DSA_Bent_v2_UQW1b_25(:,im,is)=IN_R.DSA_Bent_v2_UQW1b_25(:,im,is)+single(real(sum((w_v2.*H_R).*Cs_n,2)));
            if is == 1 && im == m1_idx
                H0 = (A1 + s_ray_floor*C1.*P1) ./ (1 + s_ray_floor*C1); s0 = real(sum((w_v2.*H0).*Cs_s,2));
                IS_nf0_R.DSA_Bent_v2_UQW1b_25 = IS_nf0_R.DSA_Bent_v2_UQW1b_25 + s0;
                IS_nf0_L.DSA_Bent_v2_UQW1b_25 = IS_nf0_L.DSA_Bent_v2_UQW1b_25 + double(lap_col(s0,f));
            end

            % --- Primary SoftDSA_Bent_v2 Full P1-4 Pareto Frontier ---
            [A0,C0,P0] = interp_tab_mat(T0,    TS_sv2/ms(im), dxg, numel(xg));
            [A1,C1,P1] = interp_tab_mat(Ta0,   TS_sv2/ms(im), dxg, numel(xg));
            [A2,C2,P2] = interp_tab_mat(Ta025, TS_sv2/ms(im), dxg, numel(xg));
            [A5,C5,P5] = interp_tab_mat(Ta050, TS_sv2/ms(im), dxg, numel(xg));

            op_defs = { ...
                {'SoftDSA_Bent_v2_W1b_25',       A0, C0, P0, s_ray_floor}, ...
                {'SoftDSA_Bent_v2_UQW1b_25',     A1, C1, P1, s_ray_floor}, ...
                {'SoftDSA_Bent_v2_UQWRel025_25', A2, C2, P2, s_ray_floor}, ...
                {'SoftDSA_Bent_v2_UQWSym_25',    A5, C5, P5, s_ray_floor}, ...
                {'SoftDSA_Bent_v2_UQWSym20_25',  A5, C5, P5, s20}};
            for io = 1:numel(op_defs)
                ok = op_defs{io}{1}; Ao = op_defs{io}{2}; Co = op_defs{io}{3}; Po = op_defs{io}{4}; so = op_defs{io}{5};
                HL = (Ao + (so*Co + iv_sv2_L).*Po) ./ (1 + so*Co + iv_sv2_L);
                HR = (Ao + (so*Co + iv_sv2_R).*Po) ./ (1 + so*Co + iv_sv2_R);
                IS_L.(ok)(:,im,is) = IS_L.(ok)(:,im,is) + lap_col(real(sum((w_sv2.*HL).*Cs_s,2)), f);
                IN_L.(ok)(:,im,is) = IN_L.(ok)(:,im,is) + lap_col(real(sum((w_sv2.*HL).*Cs_n,2)), f);
                IS_R.(ok)(:,im,is) = IS_R.(ok)(:,im,is) + single(real(sum((w_sv2.*HR).*Cs_s,2)));
                IN_R.(ok)(:,im,is) = IN_R.(ok)(:,im,is) + single(real(sum((w_sv2.*HR).*Cs_n,2)));
                if is == 1 && im == m1_idx
                    H0 = (Ao + so*Co.*Po) ./ (1 + so*Co); s0 = real(sum((w_sv2.*H0).*Cs_s,2));
                    IS_nf0_R.(ok) = IS_nf0_R.(ok) + s0;
                    IS_nf0_L.(ok) = IS_nf0_L.(ok) + double(lap_col(s0, f));
                end
            end
        end
    end
end
clear Cs_sig_all Cs_nu_unit
time_uq = toc(t_uq);

%% PHASE 4: True Viscoacoustic Wave-Equation Q-RTM (15/20/25 dB Active, zero dormant 70 dB floor, 1 LU/(f,m) across ALL N seeds!)
t_we = tic;
xg_we = linspace(0, 0.25, 1201); dxg_we = xg_we(2);
ws_diag = struct();
for im = 1:nm
    t_m = tic;
    Q_est = ms(im) * Q_mig_base;
    m_tag = sprintf('m_%03d', round(ms(im)*100));
    ws15_all_f = []; ws20_all_f = []; ws25_all_f = [];

    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
        D_vi = double(D_vi_all(:,:,jf)) .* rec_mask;

        % Batch RHS: [D_vi, sig_n * N_unit(1..n_seeds)]
        b_batch = zeros(N, ns * (1 + n_seeds));
        b_batch(irec, 1:ns) = D_vi;
        for is = 1:n_seeds
            b_batch(irec, (is*ns+1):((is+1)*ns)) = sig_n * double(N_unit_all(:,:,jf,is));
        end

        % 1) Dispersion-only LU (shared across ALL N seeds)
        vc_d = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'disp', 0.0);
        [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_d, v_mig, f, P));
        U_d = core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd, b_src); Us_d = conj(U_d(lin,:)) * w^2; clear U_d
        V_db = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_batch, P.dx);
        clear Ld Ud Pd Qd Rd

        % 2) Amplitude-compensating viscoacoustic LU (shared across ALL N seeds)
        vc_c = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'comp', 1.0);
        [Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_c, v_mig, f, P));
        U_c = core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src); Us_c = conj(U_c(lin,:)) * w^2; clear U_c
        V_cb = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_batch, P.dx);
        clear Lc Uc Pc Qc Rc

        % 3) Adjoint attenuating LU (only for WE_Q_Adj baseline)
        vc_a = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'att', 1.0);
        [La,Ua,Pa,Qa,Ra] = lu(core.helm_op_visco(vc_a, v_mig, f, P));
        U_a = core.solve_helm_shot(La,Ua,Pa,Qa,Ra, b_src); Us_a = conj(U_a(lin,:)) * w^2; clear U_a
        V_ab = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_batch, P.dx);
        clear La Ua Pa Qa Ra b_batch

        % Exact wavefield attenuation factor b_WE2 = |Us_d|/|Us_c| * |V_ds|/|V_cs|
        r_src = abs(Us_d) ./ max(abs(Us_c), 1e-30);
        V_ds  = V_db(lin, 1:ns); V_cs = V_cb(lin, 1:ns); V_as = V_ab(lin, 1:ns);
        r_rec = abs(V_ds) ./ max(abs(V_cs), 1e-30);
        b_WE2 = min(max(r_src .* r_rec, 1e-6), 1.0);
        b2    = b_WE2.^2;

        ws15 = b2 ./ (b2 + s15);
        ws20 = b2 ./ (b2 + s20);
        ws25 = b2 ./ (b2 + s25);
        if f >= 18.0 && f <= 35.0
            ws15_all_f = [ws15_all_f; single(ws15(w_deep_mask, :))]; %#ok<AGROW>
            ws20_all_f = [ws20_all_f; single(ws20(w_deep_mask, :))]; %#ok<AGROW>
            ws25_all_f = [ws25_all_f; single(ws25(w_deep_mask, :))]; %#ok<AGROW>
        end

        % Zhu low-pass taper
        if f <= 26.0, wz_lp = 1.0; elseif f >= 34.0, wz_lp = 0.0;
        else, wz_lp = 0.5 * (1.0 + cos(pi * (f - 26.0) / 8.0)); end

        cds = real(Us_d .* V_ds);
        ccs = real(Us_c .* V_cs);
        cas = real(Us_a .* V_as);

        % Hybrid WE_Disp + UQWSym20 amplitude table (fref = f so phase is already exact from A_disp)
        ts_we = min(max(-log(b_WE2) / (pi * f), 0.0), xg_we(end) - 1e-6);
        T5_amp = core.uq_tab_rel(f, xg_we, sig, 0.50, f);
        [A5a, C5a, ~] = interp_tab_mat(T5_amp, ts_we, dxg_we, numel(xg_we));
        A5a = real(A5a); C5a = real(C5a);

        % Precompute unweighted signal slices (shared across all N seeds)
        adj_sr  = single(sum(cas, 2));                     adj_sl  = lap_col(adj_sr, f);
        disp_sr = single(sum(cds, 2));                     disp_sl = lap_col(disp_sr, f);
        unr_sr  = single(sum(ccs, 2));                     unr_sl  = lap_col(unr_sr, f);
        zhu_sr  = single(sum(wz_lp*ccs + (1-wz_lp)*cds,2)); zhu_sl = lap_col(zhu_sr, f);
        r15_sr  = single(sum(ws15.*ccs + (1-ws15).*cds,2)); r15_sl = lap_col(r15_sr, f);
        r20_sr  = single(sum(ws20.*ccs + (1-ws20).*cds,2)); r20_sl = lap_col(r20_sr, f);
        r25_sr  = single(sum(ws25.*ccs + (1-ws25).*cds,2)); r25_sl = lap_col(r25_sr, f);

        for is = 1:n_seeds
            g = geom_all{is}; w_sv2 = double(g.w_sv2);
            iv_L = double(g.iv_lap.sv2(:,jf)); iv_R = double(g.iv_raw.sv2(:,jf));
            cdn = real(Us_d .* V_db(lin, (is*ns+1):((is+1)*ns)));
            ccn = real(Us_c .* V_cb(lin, (is*ns+1):((is+1)*ns)));
            can = real(Us_a .* V_ab(lin, (is*ns+1):((is+1)*ns)));

            % Unweighted WE baselines
            an_r = single(sum(can,2)); IS_R.WE_Q_Adj(:,im,is)=IS_R.WE_Q_Adj(:,im,is)+adj_sr; IN_R.WE_Q_Adj(:,im,is)=IN_R.WE_Q_Adj(:,im,is)+an_r;
            IS_L.WE_Q_Adj(:,im,is)=IS_L.WE_Q_Adj(:,im,is)+adj_sl; IN_L.WE_Q_Adj(:,im,is)=IN_L.WE_Q_Adj(:,im,is)+lap_col(an_r,f);

            dn_r = single(sum(cdn,2)); IS_R.WE_Q_DispOnly(:,im,is)=IS_R.WE_Q_DispOnly(:,im,is)+disp_sr; IN_R.WE_Q_DispOnly(:,im,is)=IN_R.WE_Q_DispOnly(:,im,is)+dn_r;
            IS_L.WE_Q_DispOnly(:,im,is)=IS_L.WE_Q_DispOnly(:,im,is)+disp_sl; IN_L.WE_Q_DispOnly(:,im,is)=IN_L.WE_Q_DispOnly(:,im,is)+lap_col(dn_r,f);

            un_r = single(sum(ccn,2)); IS_R.WE_QRTM_Unreg(:,im,is)=IS_R.WE_QRTM_Unreg(:,im,is)+unr_sr; IN_R.WE_QRTM_Unreg(:,im,is)=IN_R.WE_QRTM_Unreg(:,im,is)+un_r;
            IS_L.WE_QRTM_Unreg(:,im,is)=IS_L.WE_QRTM_Unreg(:,im,is)+unr_sl; IN_L.WE_QRTM_Unreg(:,im,is)=IN_L.WE_QRTM_Unreg(:,im,is)+lap_col(un_r,f);

            zn_r = single(sum(wz_lp*ccn+(1-wz_lp)*cdn,2)); IS_R.WE_QRTM_ZhuLP(:,im,is)=IS_R.WE_QRTM_ZhuLP(:,im,is)+zhu_sr; IN_R.WE_QRTM_ZhuLP(:,im,is)=IN_R.WE_QRTM_ZhuLP(:,im,is)+zn_r;
            IS_L.WE_QRTM_ZhuLP(:,im,is)=IS_L.WE_QRTM_ZhuLP(:,im,is)+zhu_sl; IN_L.WE_QRTM_ZhuLP(:,im,is)=IN_L.WE_QRTM_ZhuLP(:,im,is)+lap_col(zn_r,f);

            n15_r = single(sum(ws15.*ccn+(1-ws15).*cdn,2)); IS_R.WE_QRTM_Reg15(:,im,is)=IS_R.WE_QRTM_Reg15(:,im,is)+r15_sr; IN_R.WE_QRTM_Reg15(:,im,is)=IN_R.WE_QRTM_Reg15(:,im,is)+n15_r;
            IS_L.WE_QRTM_Reg15(:,im,is)=IS_L.WE_QRTM_Reg15(:,im,is)+r15_sl; IN_L.WE_QRTM_Reg15(:,im,is)=IN_L.WE_QRTM_Reg15(:,im,is)+lap_col(n15_r,f);

            n20_r = single(sum(ws20.*ccn+(1-ws20).*cdn,2)); IS_R.WE_QRTM_Reg20(:,im,is)=IS_R.WE_QRTM_Reg20(:,im,is)+r20_sr; IN_R.WE_QRTM_Reg20(:,im,is)=IN_R.WE_QRTM_Reg20(:,im,is)+n20_r;
            IS_L.WE_QRTM_Reg20(:,im,is)=IS_L.WE_QRTM_Reg20(:,im,is)+r20_sl; IN_L.WE_QRTM_Reg20(:,im,is)=IN_L.WE_QRTM_Reg20(:,im,is)+lap_col(n20_r,f);

            n25_r = single(sum(ws25.*ccn+(1-ws25).*cdn,2)); IS_R.WE_QRTM_Reg25(:,im,is)=IS_R.WE_QRTM_Reg25(:,im,is)+r25_sr; IN_R.WE_QRTM_Reg25(:,im,is)=IN_R.WE_QRTM_Reg25(:,im,is)+n25_r;
            IS_L.WE_QRTM_Reg25(:,im,is)=IS_L.WE_QRTM_Reg25(:,im,is)+r25_sl; IN_L.WE_QRTM_Reg25(:,im,is)=IN_L.WE_QRTM_Reg25(:,im,is)+lap_col(n25_r,f);

            % SoftDSA-gated WE baselines
            sd_s = single(sum(w_sv2.*cds,2)); sd_n = single(sum(w_sv2.*cdn,2));
            IS_R.SoftDSA_WE_DispOnly(:,im,is)=IS_R.SoftDSA_WE_DispOnly(:,im,is)+sd_s; IN_R.SoftDSA_WE_DispOnly(:,im,is)=IN_R.SoftDSA_WE_DispOnly(:,im,is)+sd_n;
            IS_L.SoftDSA_WE_DispOnly(:,im,is)=IS_L.SoftDSA_WE_DispOnly(:,im,is)+lap_col(sd_s,f); IN_L.SoftDSA_WE_DispOnly(:,im,is)=IN_L.SoftDSA_WE_DispOnly(:,im,is)+lap_col(sd_n,f);

            for itier = 1:3
                if itier==1, ws_t=ws15; s_t=s15; kr='SoftDSA_WE_QRTM_Reg15'; kw='SoftDSA_WE_QRTM_Reg15_W1b';
                elseif itier==2, ws_t=ws20; s_t=s20; kr='SoftDSA_WE_QRTM_Reg20'; kw='SoftDSA_WE_QRTM_Reg20_W1b';
                else, ws_t=ws25; s_t=s25; kr='SoftDSA_WE_QRTM_Reg25'; kw='SoftDSA_WE_QRTM_Reg25_W1b'; end
                sr = single(sum(w_sv2.*(ws_t.*ccs + (1-ws_t).*cds),2));
                nr_ = single(sum(w_sv2.*(ws_t.*ccn + (1-ws_t).*cdn),2));
                IS_R.(kr)(:,im,is)=IS_R.(kr)(:,im,is)+sr; IN_R.(kr)(:,im,is)=IN_R.(kr)(:,im,is)+nr_;
                IS_L.(kr)(:,im,is)=IS_L.(kr)(:,im,is)+lap_col(sr,f); IN_L.(kr)(:,im,is)=IN_L.(kr)(:,im,is)+lap_col(nr_,f);

                ws_wL = b2 ./ (b2 + s_t + b2 .* iv_L);
                ws_wR = b2 ./ (b2 + s_t + b2 .* iv_R);
                IS_L.(kw)(:,im,is)=IS_L.(kw)(:,im,is)+lap_col(sum(w_sv2.*(ws_wL.*ccs + (1-ws_wL).*cds),2),f);
                IN_L.(kw)(:,im,is)=IN_L.(kw)(:,im,is)+lap_col(sum(w_sv2.*(ws_wL.*ccn + (1-ws_wL).*cdn),2),f);
                IS_R.(kw)(:,im,is)=IS_R.(kw)(:,im,is)+single(sum(w_sv2.*(ws_wR.*ccs + (1-ws_wR).*cds),2));
                IN_R.(kw)(:,im,is)=IN_R.(kw)(:,im,is)+single(sum(w_sv2.*(ws_wR.*ccn + (1-ws_wR).*cdn),2));
                if is == 1 && im == m1_idx
                    s0 = sum(w_sv2.*(ws_t.*ccs + (1-ws_t).*cds),2);
                    IS_nf0_R.(kw) = IS_nf0_R.(kw) + s0;
                    IS_nf0_L.(kw) = IS_nf0_L.(kw) + double(lap_col(s0,f));
                end
            end

            % Hybrid WE_Disp + UQWSym20
            Hh_L = (A5a + s20*C5a + iv_L) ./ (1 + s20*C5a + iv_L);
            Hh_R = (A5a + s20*C5a + iv_R) ./ (1 + s20*C5a + iv_R);
            IS_L.WE_Disp_UQWSym20_25(:,im,is)=IS_L.WE_Disp_UQWSym20_25(:,im,is)+lap_col(sum((w_sv2.*Hh_L).*cds,2),f);
            IN_L.WE_Disp_UQWSym20_25(:,im,is)=IN_L.WE_Disp_UQWSym20_25(:,im,is)+lap_col(sum((w_sv2.*Hh_L).*cdn,2),f);
            IS_R.WE_Disp_UQWSym20_25(:,im,is)=IS_R.WE_Disp_UQWSym20_25(:,im,is)+single(sum((w_sv2.*Hh_R).*cds,2));
            IN_R.WE_Disp_UQWSym20_25(:,im,is)=IN_R.WE_Disp_UQWSym20_25(:,im,is)+single(sum((w_sv2.*Hh_R).*cdn,2));
            if is == 1 && im == m1_idx
                Hh0 = (A5a + s20*C5a) ./ (1 + s20*C5a); s0 = sum((w_sv2.*Hh0).*cds,2);
                IS_nf0_R.WE_Disp_UQWSym20_25 = IS_nf0_R.WE_Disp_UQWSym20_25 + s0;
                IS_nf0_L.WE_Disp_UQWSym20_25 = IS_nf0_L.WE_Disp_UQWSym20_25 + double(lap_col(s0,f));
            end
        end
        clear V_db V_cb V_ab
    end
    ws_diag.(m_tag) = struct( ...
        'ws15_med', double(median(ws15_all_f(:))), 'ws20_med', double(median(ws20_all_f(:))), 'ws25_med', double(median(ws25_all_f(:))), ...
        'ws15_p10', double(prctile(ws15_all_f(:), 10)), 'ws20_p10', double(prctile(ws20_all_f(:), 10)), 'ws25_p10', double(prctile(ws25_all_f(:), 10)));
    fprintf('  [%s WE-QRTM m=%.2f (%d/%d)] done in %.1fs\n', mname, ms(im), im, nm, toc(t_m));
end
time_we = toc(t_we);

%% PHASE 5: Multi-Seed Scoring (Mean +/- Std & Paired Significance) for BOTH FreqNormLap and NoLap
ref_L = core.prep_image(I_ref_lap, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_R = core.prep_image(I_ref_raw, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_L_hf = core.highpass_kz(ref_L, P.dx, 10.0);
ref_R_hf = core.highpass_kz(ref_R, P.dx, 10.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf_L = log10(rms_w(ref_L, W_targ) / max(rms_w(ref_L, W_flank), 1e-30));
ref_rcf_R = log10(rms_w(ref_R, W_targ) / max(rms_w(ref_R, W_flank), 1e-30));

nf0_keys = { ...
    'SoftDSA_Str_UQW1b_25', 'SoftDSA_Str_UQWSym20_25', 'DSA_Bent_v1_UQW1b_25', 'DSA_Bent_v2_UQW1b_25', ...
    'SoftDSA_Bent_v2_W1b_25', 'SoftDSA_Bent_v2_UQW1b_25', 'SoftDSA_Bent_v2_UQWRel025_25', ...
    'SoftDSA_Bent_v2_UQWSym_25', 'SoftDSA_Bent_v2_UQWSym20_25', 'WE_Disp_UQWSym20_25', ...
    'SoftDSA_WE_QRTM_Reg15_W1b', 'SoftDSA_WE_QRTM_Reg20_W1b', 'SoftDSA_WE_QRTM_Reg25_W1b'};
reg_keys = {'WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25', ...
            'SoftDSA_WE_QRTM_Reg15','SoftDSA_WE_QRTM_Reg20','SoftDSA_WE_QRTM_Reg25', ...
            'SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b'};

[res_L, nf_L, act_L] = score_branch(IS_L, IN_L, IS_nf0_L, ref_L, ref_L_hf, ref_rcf_L, ...
    mnames, nf0_keys, reg_keys, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core);
[res_R, nf_R, act_R] = score_branch(IS_R, IN_R, IS_nf0_R, ref_R, ref_R_hf, ref_rcf_R, ...
    mnames, nf0_keys, reg_keys, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core);

% Paired difference statistics across the N=5 seeds (FreqNormLap primary branch)
paired = struct();
hero = 'SoftDSA_Bent_v2_UQWSym20_25';
comp_list = {'SoftDSA_Bent_v2_UQW1b_25', 'SoftDSA_Str_UQWSym20_25', 'SoftDSA_Bent_v2_W1b_25', ...
             'SoftDSA_WE_QRTM_Reg15_W1b', 'SoftDSA_Bent_v2_UQWSym_25', 'SoftDSA_Bent_v2_UQWRel025_25', 'DSA_Bent_v1_UQW1b_25'};
for ic = 1:numel(comp_list)
    ck = comp_list{ic};
    paired.(['vs_' ck]) = struct( ...
        'E1_mean',  paired_stats(res_L.(hero).E1_seed_mean,  res_L.(ck).E1_seed_mean,  true), ...
        'E1_m_lo',  paired_stats(res_L.(hero).E1_seed_m_lo,  res_L.(ck).E1_seed_m_lo,  true), ...
        'E1_m1',    paired_stats(res_L.(hero).E1_seed_m1,    res_L.(ck).E1_seed_m1,    true), ...
        'E_amp_m1', paired_stats(res_L.(hero).Eamp_seed_m1,  res_L.(ck).Eamp_seed_m1,  false), ...
        'E_amp',    paired_stats(res_L.(hero).Eamp_seed_mean,res_L.(ck).Eamp_seed_mean,false));
end

out = struct( ...
    'model', mname, 'q_err_desc', q_desc, 'cfg_preset', cfg_preset, ...
    'forward_solver', 'independent_8th_order_3SLS_GSLS_FD', ...
    'n_seeds', n_seeds, 'eval_seeds', eval_seeds, 'cal_seed', cal_seed, ...
    'target_raw_snr_dB', target_snr_dB, 'eff_data_snr_db', eff_data_snr_db, 'm', ms, ...
    'we_reg_params', struct('s15', s15, 's20', s20, 's25', s25, 'dormant_s70_removed_from_we_qrtm', true), ...
    'p1_4_operator_params', struct('primary', hero, 'alpha_primary', 0.50, 's_cap_primary_dB', 20.0, 'sig', sig, 'fref', fref), ...
    'dip_stats', aggregate_struct_cells(dip_stats_seeds), ...
    'xmir_stats', aggregate_struct_cells(xmir_stats_seeds), ...
    'noise_acc_lap', aggregate_struct_cells(noise_acc_lap_seeds), ...
    'noise_acc_nolap', aggregate_struct_cells(noise_acc_raw_seeds), ...
    'compute_cost', struct('time_fd_gsls_gen_s', time_fd_gen, 'time_eik_s', time_eik, ...
        'time_acoustic_all_seeds_s', time_ac, 'time_uq_eval_s', time_uq, 'time_we_qrtm_all_seeds_s', time_we, ...
        'acoustic_LU_total', nf, 'we_qrtm_LU_per_m', 3*nf, 'we_qrtm_LU_total_all_m', 3*nf*nm), ...
    'we_reg_activation_lap', struct('ws_quantiles', ws_diag, 'deltas', act_L), ...
    'we_reg_activation_nolap', struct('deltas', act_R), ...
    'NoiseFree_m1_lap', nf_L, 'NoiseFree_m1_nolap', nf_R, ...
    'W_deep_lap', res_L, 'W_deep_nolap', res_R, ...
    'paired_stats_lap', paired, 'elapsed_s', toc(t_all));

% Print compact hero vs key baselines summary
fprintf('  [FreqNormLap N=%d] Hero %-28s: E1=%.4f+/-%.4f (m_lo=%.4f) Eamp(m1)=%.4f+/-%.4f\n', ...
    n_seeds, hero, res_L.(hero).E1_mean, res_L.(hero).E1_std, res_L.(hero).E1_m_lo_mean, res_L.(hero).E_amp_m1_mean, res_L.(hero).E_amp_m1_std);
for bk = {'SoftDSA_Bent_v2_UQW1b_25', 'SoftDSA_Str_UQWSym20_25', 'SoftDSA_WE_QRTM_Reg15_W1b', 'WE_QRTM_Reg15', 'DSA_Bent_v1_UQW1b_25'}
    k = bk{1};
    fprintf('                     Ref  %-28s: E1=%.4f+/-%.4f (m_lo=%.4f) Eamp(m1)=%.4f+/-%.4f\n', ...
        k, res_L.(k).E1_mean, res_L.(k).E1_std, res_L.(k).E1_m_lo_mean, res_L.(k).E_amp_m1_mean, res_L.(k).E_amp_m1_std);
end
end

function [A, C, P_] = interp_tab_mat(T, ts_mat, dxg, ntab)
u  = min(max(ts_mat / dxg, 0.0), ntab - 2.0001);
i0 = floor(u); ww = u - i0; i0 = i0 + 1;
A  = T.A(i0).*(1 - ww) + T.A(i0 + 1).*ww;
C  = T.C(i0).*(1 - ww) + T.C(i0 + 1).*ww;
P_ = T.P(i0).*(1 - ww) + T.P(i0 + 1).*ww;
end

function [W_res, NF_res, act_out] = score_branch(IS, IN, IS_nf0, ref_2d, ref_hf, ref_rcf, ...
    mnames, nf0_keys, reg_keys, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core)
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
nm_u = size(IS.WE_QRTM_Unreg, 2);
T_unreg = zeros(numel(iz_w), numel(ix_w), nm_u, n_seeds);
for is = 1:n_seeds
    for c = 1:nm_u
        Su = core.prep_image(IS.WE_QRTM_Unreg(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        Nu = core.prep_image(IN.WE_QRTM_Unreg(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        Tu = Su + Nu; T_unreg(:,:,c,is) = Tu(iz_w, ix_w);
    end
end
W_res = struct(); NF_res = struct(); rl2_map = struct();
for k = 1:numel(mnames)
    key = mnames{k}; Sm = IS.(key); Nm = IN.(key); nc = size(Sm, 2); c_m1 = min(m1_idx, nc);
    if ismember(key, nf0_keys)
        S_m1 = core.prep_image(IS_nf0.(key), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    else
        S_m1 = core.prep_image(Sm(:, c_m1, 1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    end
    S_m1_hf = core.highpass_kz(S_m1, P.dx, 10.0);
    NF_res.(key) = struct('E1', core.score_e1(S_m1, ref_2d, iz_w, ix_w), ...
        'E1_HF', core.score_e1(S_m1_hf, ref_hf, iz_w, ix_w), ...
        'E_amp', abs(log10(rms_w(S_m1, W_targ)/max(rms_w(S_m1, W_flank),1e-30)) - ref_rcf));

    e1_m = zeros(n_seeds, nc); e1h_m = e1_m; eamp_m = e1_m; snr_m = e1_m; smf_m = e1_m; rl2_m = e1_m;
    for is = 1:n_seeds
        for c = 1:nc
            S2 = core.prep_image(Sm(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            N2 = core.prep_image(Nm(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            T2 = S2 + N2; Th = core.highpass_kz(T2, P.dx, 10.0);
            e1_m(is,c)   = core.score_e1(T2, ref_2d, iz_w, ix_w);
            e1h_m(is,c)  = core.score_e1(Th, ref_hf, iz_w, ix_w);
            snr_m(is,c)  = 10*log10(sum(S2(iz_w,ix_w).^2,'all') / max(sum(N2(iz_w,ix_w).^2,'all'), 1e-30));
            eamp_m(is,c) = abs(log10(rms_w(T2, W_targ)/max(rms_w(T2, W_flank),1e-30)) - ref_rcf);
            smf_m(is,c)  = core.steep_smile_frac(T2(ovb_z, ovb_x), P.dx, 35.0, 4.0, 35.0);
            if ismember(key, reg_keys)
                Tw = T2(iz_w, ix_w); Tu = T_unreg(:,:,c,is);
                rl2_m(is,c) = norm(Tw(:) - Tu(:)) / max(norm(Tu(:)), 1e-30);
            end
        end
    end
    if ismember(key, reg_keys), rl2_map.(key) = rl2_m; end
    e1_sm   = mean(e1_m, 2);   e1h_sm  = mean(e1h_m, 2);
    eamp_sm = mean(eamp_m, 2); snr_sm  = mean(snr_m, 2); smf_sm = mean(smf_m, 2);
    W_res.(key) = struct( ...
        'E1_by_m_mean', mean(e1_m, 1), 'E1_by_m_std', std(e1_m, 0, 1), ...
        'E1_seed_mean', e1_sm', 'E1_seed_m_lo', e1_m(:,1)', 'E1_seed_m1', e1_m(:,c_m1)', ...
        'E1_mean', mean(e1_sm), 'E1_std', std(e1_sm, 0), ...
        'E1_m_lo_mean', mean(e1_m(:,1)), 'E1_m_lo_std', std(e1_m(:,1), 0), ...
        'E1_m1_mean', mean(e1_m(:,c_m1)), 'E1_m1_std', std(e1_m(:,c_m1), 0), ...
        'E1_HF_mean', mean(e1h_sm), 'E1_HF_std', std(e1h_sm, 0), ...
        'E_amp_by_m_mean', mean(eamp_m, 1), ...
        'Eamp_seed_mean', eamp_sm', 'Eamp_seed_m1', eamp_m(:,c_m1)', ...
        'E_amp_mean', mean(eamp_sm), 'E_amp_std', std(eamp_sm, 0), ...
        'E_amp_m1_mean', mean(eamp_m(:,c_m1)), 'E_amp_m1_std', std(eamp_m(:,c_m1), 0), ...
        'SNR_img_dB_mean', mean(snr_sm), 'SNR_img_dB_std', std(snr_sm, 0), ...
        'Smile_Frac_mean', mean(smf_sm), 'Smile_Frac_std', std(smf_sm, 0));
end
act_out = struct();
e1_unr_m = W_res.WE_QRTM_Unreg.E1_by_m_mean;
for ik = 1:numel(reg_keys)
    rk = reg_keys{ik};
    d_e1 = W_res.(rk).E1_by_m_mean - e1_unr_m;
    rl2_mean = mean(rl2_map.(rk), 1);
    act_out.(rk) = struct( ...
        'delta_E1_by_m', d_e1, 'abs_delta_E1_m_lo', abs(d_e1(1)), 'abs_delta_E1_m1', abs(d_e1(m1_idx)), ...
        'rel_L2_by_m_mean', rl2_mean, 'rel_L2_m_lo_mean', rl2_mean(1), 'rel_L2_m1_mean', rl2_mean(m1_idx));
end
end

function ps = paired_stats(a, b, higher_is_better)
d = double(a(:)) - double(b(:));
n = numel(d);
md = mean(d); sd = std(d, 0);
se = sd / sqrt(max(n, 1));
if se > 1e-15
    tval = md / se;
elseif abs(md) <= 1e-15
    tval = 0.0;
else
    tval = sign(md) * 1e6;
end
if higher_is_better, wins = sum(d > 0); else, wins = sum(d < 0); end
ps = struct('mean_diff', md, 'std_diff', sd, 'se_diff', se, 't_stat', tval, 'wins', wins, 'n', n);
end

function agg = aggregate_struct_cells(sc)
flds = fieldnames(sc{1});
agg = struct();
for i = 1:numel(flds)
    fn = flds{i};
    vals = cellfun(@(s) double(s.(fn)), sc);
    agg.([fn '_mean']) = mean(vals);
    agg.([fn '_std'])  = std(vals, 0);
    agg.([fn '_seeds']) = vals;
end
end
