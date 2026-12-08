function run_synth_p2_s1_s6(mnames, n_seeds, nthreads)
% WP-1: Independent 8th-Order 4-SLS GSLS-FD Multi-Seed Synthetic Benchmark (S1-S6, P2)
%   Addresses EVERY synthetic-side finding from PEER_REVIEW_UQ_RTM_P1_20261207_ZH.md:
%     - M1: Adds fair 20 dB soft-cap baselines W1b20 (SoftDSA_Bent_v2 & SoftDSA_Str) + UQW1b20
%           (full 2x2 factorial alpha in {0,0.5} x cap in {s70,s20})
%     - M2: Adds orthogonal dip_cone ablation: SoftDSA_Str_Cone18 & SoftDSA_Bent_v2_NoCone
%     - M4c: Labels solver accurately as independent_8th_order_4SLS_GSLS_FD + records Q(f) deviation
%     - M5a: Adds blind smoothed noisy-wavefield b_WE2 wave-equation Q-RTM baselines (*_Blind)
%            alongside clean b_WE2 baselines (explicitly labeled Oracle-b in metadata/report)
%     - M5b: Computes INDEPENDENT blind dip from unfiltered I_R0_raw for the NoLap branch!
%     - M5c: Companion viscoacoustic-background subtraction check on S2 & S6 (GPU-accelerated)
%     - M5d: Records TRIPLE E_amp metrics: E_amp (noisy T2), E_amp_sig (signal-only S2, noise-unbiased!),
%            and NoiseFree_m1 E_amp, for BOTH m=1 AND all-m mean & by-m vectors!
%     - M6: Adds mean-unbiased LogNormal variant SoftDSA_Bent_v2_UQWSym20_MU_25
%     - Uses batch-vectorized laplacian_norm_2d_batch (~50x speedup) + factored eikonal t* (F_ts)!
%     - Default n_seeds = 10 (first 5 seeds identical to P1: seed0 + 100*(0:9)) to cut S2 EBv2 SE by sqrt(2).

if nargin < 1 || isempty(mnames)
    mnames = {'S1_Chimney_Base','S2_StrongGrad_SteepDip','S3_SharpQ_Multipath', ...
              'S4_NonScalar_SpatialQ','S5_FD_GSLS_NoInvCrime','S6_VolveTwin_ChalkGrad'};
end
if ischar(mnames) || isstring(mnames), mnames = {char(mnames)}; end
if nargin < 2 || isempty(n_seeds),  n_seeds  = 10; end
if nargin < 3 || isempty(nthreads), nthreads = 8;  end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
p2_scratch = 'D:\tmp_uqrtm_p2_geophysics_20261207\synth_p2';
if ~isfolder(p2_scratch), mkdir(p2_scratch); end

addpath(here);
core = uq_rtm_p2_core();

for im = 1:numel(mnames)
    mname = mnames{im};
    fn_out = fullfile(res_dir, ['synth_' mname '.json']);
    if isfile(fn_out)
        fprintf('[P2 Synth] Skipping %s (already exists)\n', mname);
        continue;
    end
    out = run_one_synth_p2(mname, n_seeds, core, p2_scratch, false);
    fid = fopen(fn_out, 'w', 'n', 'UTF-8');
    fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
    fclose(fid);
    fprintf('[P2 Synth] Saved %s (%.1fs)\n\n', fn_out, out.elapsed_s);
end

% M5c Companion Check: Viscoacoustic background subtraction (M_bg with Q=Q_true) on S2 & S6 (N=5)
for cm = {'S2_StrongGrad_SteepDip', 'S6_VolveTwin_ChalkGrad'}
    mname = cm{1};
    if ~any(strcmp(mnames, mname)), continue; end
    fn_vbg = fullfile(res_dir, ['synth_' mname '_viscobg.json']);
    if isfile(fn_vbg), continue; end
    out_v = run_one_synth_p2(mname, 5, core, p2_scratch, true);
    fid = fopen(fn_vbg, 'w', 'n', 'UTF-8');
    fwrite(fid, jsonencode(out_v, 'PrettyPrint', true), 'char');
    fclose(fid);
    fprintf('[P2 Synth M5c-ViscoBG] Saved %s (%.1fs)\n\n', fn_vbg, out_v.elapsed_s);
end
end

function out = run_one_synth_p2(mname, n_seeds, core, p2_scratch, use_visco_bg)
t_all = tic;
[P, v_true, v_mig, Q_true, Q_mig_base, rec_mask, W_targ, W_flank, ms, seed0, ~, q_desc, cfg_preset] = ...
    build_synth_model_p2(mname, core);
cfg = core.default_cfg(cfg_preset);
freqs_ref = 4.0:1.0:37.0;
gsls_acc = core.gsls_q_accuracy(Q_true, freqs_ref, 25.0);

if ~use_visco_bg
    fd_file = fullfile('D:\tmp_uqrtm_p1_geophysics_20261202', ['gsls_fd_' mname '.mat']);
    assert(isfile(fd_file), 'Missing P1 read-only 4-SLS GSLS-FD gather: %s', fd_file);
    S_fd = load(fd_file);
    bg_sub_mode = 'elastic_bg_Qinf_reused_from_P1';
else
    fd_file = fullfile(p2_scratch, ['gsls_fd_viscobg_' mname '.mat']);
    if ~isfile(fd_file)
        fprintf('[M5c ViscoBG GPU FD %s] Generating 4-SLS gathers with viscoacoustic M_bg(Q_true)...\n', mname);
        t_fd = tic;
        ns_ = numel(P.ixs); nr_ = numel(P.ixr); nf_ = numel(freqs_ref);
        opt = struct('dx', P.dx, 'dt', 0.0008, 'nt', 1875, 'fref', 25.0, 'npml', P.npml, ...
                     'rec', [P.izs*ones(nr_,1), P.ixr(:)]);
        t_vec = (0:opt.nt-1)' * opt.dt; t0_w = 0.08; tau_r = pi * 22.0 * (t_vec - t0_w);
        q_rik = (1.0 - 2.0 * tau_r.^2) .* exp(-tau_r.^2);
        nfft = 2500; df_fd = 1.0 / (nfft * opt.dt);
        Q_fft = fft(q_rik, nfft); idx_f = round(freqs_ref / df_fd) + 1;
        sh_fac = exp(1i * 2.0 * pi * freqs_ref(:) * t0_w);
        v_src0 = v_mig(P.izs, P.ixs(round(ns_/2)));
        W_src_vec = (1i * 2.0 * pi * freqs_ref(:) .* Q_fft(idx_f) .* sh_fac) / (v_src0^2);
        M_el = struct('v', v_true, 'rho', ones(P.nz,P.nx), 'Q', inf(P.nz,P.nx));
        M_be = struct('v', v_mig,  'rho', ones(P.nz,P.nx), 'Q', inf(P.nz,P.nx));
        M_vi = struct('v', v_true, 'rho', ones(P.nz,P.nx), 'Q', Q_true);
        M_bv = struct('v', v_mig,  'rho', ones(P.nz,P.nx), 'Q', Q_true);
        D_el_all = zeros(nr_, ns_, nf_, 'single');
        D_vi_all = zeros(nr_, ns_, nf_, 'single');
        for k = 1:ns_
            opt.src = [P.izs, P.ixs(k)];
            r_el = core.fd2d_visco_gpu(M_el, q_rik, opt) - core.fd2d_visco_gpu(M_be, q_rik, opt);
            r_vi = core.fd2d_visco_gpu(M_vi, q_rik, opt) - core.fd2d_visco_gpu(M_bv, q_rik, opt);
            Fe = fft(r_el, nfft, 1); Fv = fft(r_vi, nfft, 1);
            for jf = 1:nf_
                D_el_all(:,k,jf) = single(Fe(idx_f(jf),:).' * sh_fac(jf));
                D_vi_all(:,k,jf) = single(Fv(idx_f(jf),:).' * sh_fac(jf));
            end
        end
        freqs = freqs_ref; time_fd_gen = toc(t_fd);
        save(fd_file, 'D_el_all', 'D_vi_all', 'W_src_vec', 'freqs', 'time_fd_gen', '-v7.3');
    end
    S_fd = load(fd_file);
    bg_sub_mode = 'viscoacoustic_bg_Qtrue_exact_diving_cancel';
end

D_el_all = S_fd.D_el_all; D_vi_all = S_fd.D_vi_all;
W_src_vec = double(S_fd.W_src_vec); freqs = double(S_fd.freqs);
time_fd_gen = S_fd.time_fd_gen; clear S_fd

nf = numel(freqs); nm = numel(ms); m1_idx = find(abs(ms - 1.0) < 1e-9, 1);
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
for k = 1:ns, act_r = xr(rec_mask(:,k)); xr_lo(k) = min(act_r); xr_hi(k) = max(act_r); end

iz_w = find(z_in >= 560 & z_in <= 950);
ix_w = find(x_in >= 180 & x_in <= 1420);
w_deep_mask = (Zin(:) >= 560 & Zin(:) <= 950) & (Xin(:) >= 180 & Xin(:) <= 1420);
ovb_z = find(z_in >= 180 & z_in <= 520);
ovb_x = find(x_in >= 180 & x_in <= 1420);

fref = 25.0; sig = cfg.sig;
s15 = core.gain_s_exact(15); s20 = core.gain_s_exact(20); s25 = core.gain_s_exact(25);
s_ray_floor = core.gain_s_exact(70);

%% PHASE 1: Additive-Factored Eikonal T & Factored t* (fixes 1st-order eikonal_fs source singularity!)
t_eik = tic;
s_mig = 1.0 ./ v_mig;
F_T = zeros(P.nz, P.nx, ns, 'single'); F_ts = F_T;
for k = 1:ns
    F_T(:,:,k)  = single(core.eikonal_factored(s_mig, P.dx, P.izs, P.ixs(k), 6));
    F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Q_mig_base, P.dx, P.izs, P.ixs(k), 0.5, 6));
end
time_eik = toc(t_eik);

%% Generate Independent Calibration Seed + N Evaluation Noise Seeds (first 5 IDENTICAL to P1!)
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

%% PHASE 2: Memory-Lean Acoustic Helmholtz Migration (1 LU/freq; pre-save R0 images for dip first)
% To stay safely under ~3.5 GB RAM even at N=10 seeds, solve LU once per freq for R0+cal+sig+nu,
% store only compact real R0_lap/R0_raw + Cs_sig_all (213 MB) + Cs_nu_unit (213*N MB? N=10 -> 2.13 GB).
% Compute B=1 trace-flip images in a fast second pass over already-known geometries (or cache LU? No,
% 160x100 LU is only ~0.08s/freq -> 34 LUs = 2.7 seconds total!).
t_ac = tic;
I_ref_raw = zeros(nin, 1); I_ref_lap = zeros(nin, 1);
I_raw_s_lap = zeros(nin, 1); I_raw_s_raw = zeros(nin, 1);
I_raw_ncal_lap = zeros(nin, 1);
I_R0_n_lap = zeros(nin, n_seeds); I_R0_n_raw = zeros(nin, n_seeds);

for jf = 1:nf
    f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src);
    Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg
    D_el = double(D_el_all(:,:,jf)) .* rec_mask;
    D_vi = double(D_vi_all(:,:,jf)) .* rec_mask;
    b_all = zeros(N, ns * (3 + n_seeds));
    b_all(irec, 1:ns) = D_el;
    b_all(irec, (ns+1):(2*ns)) = D_vi;
    b_all(irec, (2*ns+1):(3*ns)) = double(N_cal_unit(:,:,jf));
    for is = 1:n_seeds
        o1 = (3 + (is-1))*ns;
        b_all(irec, (o1+1):(o1+ns)) = double(N_unit_all(:,:,jf,is));
    end
    V_all = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_all, P.dx);
    clear Lm Um Pm Qm Rm b_all

    cols_raw = zeros(nin, 3 + n_seeds);
    cols_raw(:,1) = real(sum(Us_c .* V_all(lin, 1:ns), 2));
    cols_raw(:,2) = real(sum(Us_c .* V_all(lin, (ns+1):(2*ns)), 2));
    cols_raw(:,3) = real(sum(Us_c .* V_all(lin, (2*ns+1):(3*ns)), 2));
    for is = 1:n_seeds
        o1 = (3 + (is-1))*ns;
        cols_raw(:, 3+is) = real(sum(Us_c .* V_all(lin, (o1+1):(o1+ns)), 2));
    end
    cols_lap = core.laplacian_norm_2d_batch(cols_raw, v_in_2d, P.dx, f);
    I_ref_raw      = I_ref_raw      + cols_raw(:,1);
    I_ref_lap      = I_ref_lap      + cols_lap(:,1);
    I_raw_s_raw    = I_raw_s_raw    + cols_raw(:,2);
    I_raw_s_lap    = I_raw_s_lap    + cols_lap(:,2);
    I_raw_ncal_lap = I_raw_ncal_lap + cols_lap(:,3);
    I_R0_n_raw     = I_R0_n_raw     + cols_raw(:, 4:end);
    I_R0_n_lap     = I_R0_n_lap     + cols_lap(:, 4:end);
    clear V_all
end

% Blind SNR calibration using strictly independent cal_seed
S_cal_2d = core.prep_image(I_raw_s_lap,    P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
N_cal_2d = core.prep_image(I_raw_ncal_lap, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
snr_unit_lin = sum(S_cal_2d(iz_w, ix_w).^2, 'all') / max(sum(N_cal_2d(iz_w, ix_w).^2, 'all'), 1e-30);
sig_n = sqrt(snr_unit_lin / (10^(target_snr_dB / 10.0)));
[~, jf22] = min(abs(freqs - 22.0));
Dcal22 = double(D_vi_all(:,:,jf22)) .* rec_mask;
eff_data_snr_db = 20.0 * log10(sqrt(mean(abs(Dcal22(rec_mask)).^2)) / max(sig_n, 1e-30));

%% Build Per-Seed INDEPENDENT Blind Dip Geometries for BOTH FreqNormLap AND NoLap (fixes M5b!)
gkeys = {'str','sstr','sstr_c18','v1','v2','sv2','sv2_nc'};
cfg_nocone = cfg; cfg_nocone.dip_cone_deg = 0.0;
cfg_cone18 = cfg; cfg_cone18.dip_cone_deg = 18.0;

geom_L = cell(1, n_seeds); geom_R = cell(1, n_seeds);
dip_stats_L = cell(1, n_seeds); dip_stats_R = cell(1, n_seeds);
xmir_stats_L = cell(1, n_seeds);
for is = 1:n_seeds
    % 1) FreqNormLap independent blind dip
    R0_L = core.prep_image(I_raw_s_lap + sig_n * I_R0_n_lap(:,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [peL, csL, prL] = core.blind_dip(R0_L, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
    psL = core.soft_dip_shrinkage(prL, csL, cfg.soft_phi0_deg);
    [geom_L{is}, xmir_stats_L{is}] = build_7_geoms(Xin, Zin, Zi, Xi, P, v_mig, xs, xr_lo, xr_hi, peL, psL, csL, F_T, F_ts, cfg, cfg_nocone, cfg_cone18, w_deep_mask, core);
    dip_stats_L{is} = struct('med_abs_phi_eff_deg', median(abs(rad2deg(peL(w_deep_mask)))), ...
        'med_abs_phi_soft_deg', median(abs(rad2deg(psL(w_deep_mask)))), 'med_coh', median(csL(w_deep_mask)));

    % 2) NoLap STRICTLY INDEPENDENT blind dip (no FreqNormLap leak — fixes M5b!)
    R0_R = core.prep_image(I_raw_s_raw + sig_n * I_R0_n_raw(:,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [peR, csR, prR] = core.blind_dip(R0_R, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
    psR = core.soft_dip_shrinkage(prR, csR, cfg.soft_phi0_deg);
    [geom_R{is}, ~] = build_7_geoms(Xin, Zin, Zi, Xi, P, v_mig, xs, xr_lo, xr_hi, peR, psR, csR, F_T, F_ts, cfg, cfg_nocone, cfg_cone18, w_deep_mask, core);
    dip_stats_R{is} = struct('med_abs_phi_eff_deg', median(abs(rad2deg(peR(w_deep_mask)))), ...
        'med_abs_phi_soft_deg', median(abs(rad2deg(psR(w_deep_mask)))), 'med_coh', median(csR(w_deep_mask)));
end

%% Accumulate Per-Geometry Flipped Noise Slices (streaming over f -> ultra-low RAM!)
It_L = cell(1, n_seeds); If1_L = It_L; If3_L = It_L; Is_sv2_L = zeros(nin, nf, n_seeds, 'single'); In_sv2_L = Is_sv2_L;
It_R = cell(1, n_seeds); If1_R = It_R; If3_R = It_R; Is_sv2_R = zeros(nin, nf, n_seeds, 'single'); In_sv2_R = Is_sv2_R;
ng = numel(gkeys);
for is = 1:n_seeds
    for ig = 1:ng
        gk = gkeys{ig};
        It_L{is}.(gk) = zeros(nin, nf, 'single'); If1_L{is}.(gk) = zeros(nin, nf, 'single'); If3_L{is}.(gk) = zeros(nin, nf, 'single');
        It_R{is}.(gk) = zeros(nin, nf, 'single'); If1_R{is}.(gk) = zeros(nin, nf, 'single'); If3_R{is}.(gk) = zeros(nin, nf, 'single');
    end
end

for jf = 1:nf
    f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src);
    Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg
    D_vi = double(D_vi_all(:,:,jf)) .* rec_mask;
    V_sig = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, sparse_rhs(N, ns, irec, D_vi), P.dx);
    cs = Us_c .* V_sig(lin, :); clear V_sig

    batch_L = zeros(nin, n_seeds * (3 * ng + 2));
    col_p = 0;
    for is = 1:n_seeds
        nu_is = sig_n * double(N_unit_all(:,:,jf,is));
        e1_is = double(EPS_B1_all(:,:,is));
        sgn3  = double(sgn_B300_all(:,:,is));
        b2 = zeros(N, 2*ns);
        b2(irec, 1:ns) = nu_is;
        b2(irec, (ns+1):(2*ns)) = (D_vi + nu_is) .* e1_is;
        V2 = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b2, P.dx);
        cn = Us_c .* V2(lin, 1:ns);
        cb = Us_c .* V2(lin, (ns+1):(2*ns));
        ct = cs + cn;
        gL = geom_L{is}; gR = geom_R{is};
        for ig = 1:ng
            gk = gkeys{ig};
            wL = double(gL.w.(gk)); wR = double(gR.w.(gk));
            batch_L(:, col_p+1) = real(sum(wL .* ct, 2));
            batch_L(:, col_p+2) = real(sum(wL .* cb, 2));
            batch_L(:, col_p+3) = real(sum((wL .* ct) .* sgn3, 2));
            col_p = col_p + 3;
            It_R{is}.(gk)(:,jf)  = single(real(sum(wR .* ct, 2)));
            If1_R{is}.(gk)(:,jf) = single(real(sum(wR .* cb, 2)));
            If3_R{is}.(gk)(:,jf) = single(real(sum((wR .* ct) .* sgn3, 2)));
        end
        wLs = double(gL.w.sv2); wRs = double(gR.w.sv2);
        batch_L(:, col_p+1) = real(sum(wLs .* cs, 2));
        batch_L(:, col_p+2) = real(sum(wLs .* cn, 2));
        col_p = col_p + 2;
        Is_sv2_R(:,jf,is) = single(real(sum(wRs .* cs, 2)));
        In_sv2_R(:,jf,is) = single(real(sum(wRs .* cn, 2)));
    end
    clear Lm Um Pm Qm Rm
    batch_Lo = core.laplacian_norm_2d_batch(batch_L, v_in_2d, P.dx, f);
    col_p = 0;
    for is = 1:n_seeds
        for ig = 1:ng
            gk = gkeys{ig};
            It_L{is}.(gk)(:,jf)  = single(batch_Lo(:, col_p+1));
            If1_L{is}.(gk)(:,jf) = single(batch_Lo(:, col_p+2));
            If3_L{is}.(gk)(:,jf) = single(batch_Lo(:, col_p+3));
            col_p = col_p + 3;
        end
        Is_sv2_L(:,jf,is) = single(batch_Lo(:, col_p+1));
        In_sv2_L(:,jf,is) = single(batch_Lo(:, col_p+2));
        col_p = col_p + 2;
    end
end
time_ac = toc(t_ac);

% Estimate empirical Bayes v2 noise priors (Lap & NoLap separately)
fa = (freqs >= 10.0 & freqs <= 35.0);
l2e = @(e, t) median(arrayfun(@(j) median(log2(max(double(e(w_deep_mask,j)),1e-6)./max(double(t(w_deep_mask,j)),1e-6))), find(fa)));
noise_acc_L = cell(1, n_seeds); noise_acc_R = cell(1, n_seeds);
for is = 1:n_seeds
    for ig = 1:ng
        gk = gkeys{ig};
        b1L = core.band_inv_snr(It_L{is}.(gk), If1_L{is}.(gk), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        b3L = core.band_inv_snr(It_L{is}.(gk), If3_L{is}.(gk), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        [ebL, webL, debL] = core.est_eb_v2(b1L, b3L, geom_L{is}.neff.(gk), cfg.eb_eps_min);
        geom_L{is}.iv.(gk) = ebL;

        b1R = core.band_inv_snr(It_R{is}.(gk), If1_R{is}.(gk), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        b3R = core.band_inv_snr(It_R{is}.(gk), If3_R{is}.(gk), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        [ebR, webR, debR] = core.est_eb_v2(b1R, b3R, geom_R{is}.neff.(gk), cfg.eb_eps_min);
        geom_R{is}.iv.(gk) = ebR;

        if strcmp(gk, 'sv2')
            trL = core.true_inv_snr(Is_sv2_L(:,:,is), In_sv2_L(:,:,is), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
            trR = core.true_inv_snr(Is_sv2_R(:,:,is), In_sv2_R(:,:,is), freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
            noise_acc_L{is} = struct('n_eff_sv2', geom_L{is}.neff.sv2, 'med_w_EB', double(median(webL)), ...
                'B1_log2err', l2e(b1L, trL), 'B300_raw_log2err', l2e(b3L, trL), 'B300_deb_log2err', l2e(debL, trL), 'EBv2_log2err', l2e(ebL, trL));
            noise_acc_R{is} = struct('n_eff_sv2', geom_R{is}.neff.sv2, 'med_w_EB', double(median(webR)), ...
                'B1_log2err', l2e(b1R, trR), 'B300_raw_log2err', l2e(b3R, trR), 'B300_deb_log2err', l2e(debR, trR), 'EBv2_log2err', l2e(ebR, trR));
        end
    end
end
clear It_L If1_L If3_L It_R If1_R If3_R Is_sv2_L In_sv2_L Is_sv2_R In_sv2_R

fprintf('=== P2 %s (N=%d, bg=%s, eff_snr=%+.2f dB) | EBv2 NoLap=%+.3f -> Lap=%+.3f ===\n', ...
    mname, n_seeds, bg_sub_mode, eff_data_snr_db, ...
    mean(cellfun(@(s) s.EBv2_log2err, noise_acc_R)), mean(cellfun(@(s) s.EBv2_log2err, noise_acc_L)));

%% PHASE 3: Evaluate ALL 42 Methods (31 P1 + 11 New Fair Ablation Methods!) with Batch FreqNormLap
mnames = { ...
    'RAW_R0', 'DSA_Str_R0', 'SoftDSA_Str_R0', 'SoftDSA_Str_Cone18_R0', ...
    'DSA_Bent_v1_R0', 'DSA_Bent_v2_R0', 'SoftDSA_Bent_v2_NoCone_R0', 'SoftDSA_Bent_v2_R0', ...
    'WE_Q_Adj', 'WE_Q_DispOnly', 'SoftDSA_WE_DispOnly', ...
    'WE_QRTM_Unreg', 'WE_QRTM_ZhuLP', ...
    'WE_QRTM_Reg15', 'WE_QRTM_Reg20', 'WE_QRTM_Reg25', 'WE_QRTM_Reg15_Blind', ...
    'SoftDSA_WE_QRTM_Reg15', 'SoftDSA_WE_QRTM_Reg20', 'SoftDSA_WE_QRTM_Reg25', ...
    'SoftDSA_WE_QRTM_Reg15_W1b', 'SoftDSA_WE_QRTM_Reg20_W1b', 'SoftDSA_WE_QRTM_Reg25_W1b', ...
    'SoftDSA_WE_QRTM_Reg15_W1b_Blind', 'SoftDSA_WE_QRTM_Reg20_W1b_Blind', ...
    'SoftDSA_Str_IQ70_25', 'SoftDSA_Str_W1b20_25', 'SoftDSA_Str_UQW1b_25', 'SoftDSA_Str_UQWSym20_25', ...
    'SoftDSA_Str_Cone18_UQWSym20_25', ...
    'DSA_Bent_v1_UQW1b_25', 'DSA_Bent_v2_UQW1b_25', 'SoftDSA_Bent_v2_NoCone_UQWSym20_25', ...
    'SoftDSA_Bent_v2_W1b_25', 'SoftDSA_Bent_v2_W1b20_25', ...
    'SoftDSA_Bent_v2_UQW1b_25', 'SoftDSA_Bent_v2_UQW1b20_25', ...
    'SoftDSA_Bent_v2_UQWRel025_25', 'SoftDSA_Bent_v2_UQWSym_25', ...
    'SoftDSA_Bent_v2_UQWSym20_25', 'SoftDSA_Bent_v2_UQWSym20_MU_25', 'WE_Disp_UQWSym20_25'};
r0_list = {'RAW_R0','DSA_Str_R0','SoftDSA_Str_R0','SoftDSA_Str_Cone18_R0', ...
           'DSA_Bent_v1_R0','DSA_Bent_v2_R0','SoftDSA_Bent_v2_NoCone_R0','SoftDSA_Bent_v2_R0'};

IS_L = struct(); IN_L = struct(); IS_R = struct(); IN_R = struct(); IS_nf0_L = struct(); IS_nf0_R = struct();
for k = 1:numel(mnames)
    key = mnames{k}; nc = 1 + (nm - 1) * ~ismember(key, r0_list);
    IS_L.(key) = zeros(nin, nc, n_seeds, 'single'); IN_L.(key) = zeros(nin, nc, n_seeds, 'single');
    IS_R.(key) = zeros(nin, nc, n_seeds, 'single'); IN_R.(key) = zeros(nin, nc, n_seeds, 'single');
    IS_nf0_L.(key) = zeros(nin, 1); IS_nf0_R.(key) = zeros(nin, 1);
end

t_uq = tic;
xmax_all = 0;
for is = 1:n_seeds
    for ig = 1:ng
        gk = gkeys{ig};
        xmax_all = max([xmax_all, double(max(geom_L{is}.TS.(gk)(:))), double(max(geom_R{is}.TS.(gk)(:)))]);
    end
end
xmax = 1.05 * xmax_all / min(ms);
xg = linspace(0, xmax, 1201); dxg = xg(2);

ray_defs = { ...
    {'SoftDSA_Str_IQ70_25',               'sstr',     'T0',     s_ray_floor, true}, ...
    {'SoftDSA_Str_W1b20_25',              'sstr',     'T0',     s20,         false}, ...
    {'SoftDSA_Str_UQW1b_25',              'sstr',     'Ta0',    s_ray_floor, false}, ...
    {'SoftDSA_Str_UQWSym20_25',           'sstr',     'Ta050',  s20,         false}, ...
    {'SoftDSA_Str_Cone18_UQWSym20_25',    'sstr_c18', 'Ta050',  s20,         false}, ...
    {'DSA_Bent_v1_UQW1b_25',              'v1',       'Ta0',    s_ray_floor, false}, ...
    {'DSA_Bent_v2_UQW1b_25',              'v2',       'Ta0',    s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_NoCone_UQWSym20_25','sv2_nc',   'Ta050',  s20,         false}, ...
    {'SoftDSA_Bent_v2_W1b_25',            'sv2',      'T0',     s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_W1b20_25',          'sv2',      'T0',     s20,         false}, ...
    {'SoftDSA_Bent_v2_UQW1b_25',          'sv2',      'Ta0',    s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_UQW1b20_25',        'sv2',      'Ta0',    s20,         false}, ...
    {'SoftDSA_Bent_v2_UQWRel025_25',      'sv2',      'Ta025',  s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_UQWSym_25',         'sv2',      'Ta050',  s_ray_floor, false}, ...
    {'SoftDSA_Bent_v2_UQWSym20_25',       'sv2',      'Ta050',  s20,         false}, ...
    {'SoftDSA_Bent_v2_UQWSym20_MU_25',    'sv2',      'Ta050mu',s20,         false}};
n_rdef = numel(ray_defs);
r0_pairs = {{'DSA_Str_R0','str'}, {'SoftDSA_Str_R0','sstr'}, {'SoftDSA_Str_Cone18_R0','sstr_c18'}, ...
            {'DSA_Bent_v1_R0','v1'}, {'DSA_Bent_v2_R0','v2'}, {'SoftDSA_Bent_v2_NoCone_R0','sv2_nc'}, {'SoftDSA_Bent_v2_R0','sv2'}};

for jf = 1:nf
    f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
    tabs = struct();
    tabs.T0      = core.uq_tab_rel(f, xg, 0.0, 0.00, fref, false);
    tabs.Ta0     = core.uq_tab_rel(f, xg, sig, 0.00, fref, false);
    tabs.Ta025   = core.uq_tab_rel(f, xg, sig, 0.25, fref, false);
    tabs.Ta050   = core.uq_tab_rel(f, xg, sig, 0.50, fref, false);
    tabs.Ta050mu = core.uq_tab_rel(f, xg, sig, 0.50, fref, true);

    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src);
    Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg
    D_vi = double(D_vi_all(:,:,jf)) .* rec_mask;
    b_all = zeros(N, ns * (1 + n_seeds));
    b_all(irec, 1:ns) = D_vi;
    for is = 1:n_seeds
        b_all(irec, (is*ns+1):((is+1)*ns)) = sig_n * double(N_unit_all(:,:,jf,is));
    end
    V_all = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_all, P.dx);
    clear Lm Um Pm Qm Rm b_all
    Cs_s = Us_c .* V_all(lin, 1:ns);

    raw_s_r = real(sum(Cs_s, 2));
    raw_s_l = core.laplacian_norm_2d_batch(raw_s_r, v_in_2d, P.dx, f);

    % Per seed: gather ALL columns for this seed into ONE batch FFT call (huge speedup!)
    ncols_s = 1 + 2*numel(r0_pairs) + 2*n_rdef*nm + (n_rdef); % extra slots for nf0 on is==1
    for is = 1:n_seeds
        Cs_n = Us_c .* V_all(lin, (is*ns+1):((is+1)*ns));
        gL = geom_L{is}; gR = geom_R{is};
        B_in = zeros(nin, ncols_s); cp = 0;

        raw_n_r = real(sum(Cs_n, 2));
        IS_R.RAW_R0(:,1,is) = IS_R.RAW_R0(:,1,is) + single(raw_s_r);
        IN_R.RAW_R0(:,1,is) = IN_R.RAW_R0(:,1,is) + single(raw_n_r);
        IS_L.RAW_R0(:,1,is) = IS_L.RAW_R0(:,1,is) + single(raw_s_l);
        cp = cp + 1; B_in(:,cp) = raw_n_r;

        for ip = 1:numel(r0_pairs)
            nm_p = r0_pairs{ip}{1}; gk = r0_pairs{ip}{2};
            wL = double(gL.w.(gk)); wR = double(gR.w.(gk));
            IS_R.(nm_p)(:,1,is) = IS_R.(nm_p)(:,1,is) + single(real(sum(wR .* Cs_s, 2)));
            IN_R.(nm_p)(:,1,is) = IN_R.(nm_p)(:,1,is) + single(real(sum(wR .* Cs_n, 2)));
            B_in(:, cp+1) = real(sum(wL .* Cs_s, 2));
            B_in(:, cp+2) = real(sum(wL .* Cs_n, 2));
            cp = cp + 2;
        end

        % Cache table interpolations per (gk, tab_name, im) to avoid duplicate interp!
        icache_L = struct(); icache_R = struct();
        for id = 1:n_rdef
            rd = ray_defs{id}; ok = rd{1}; gk = rd{2}; tn = rd{3}; sf_v = rd{4}; is_iq = rd{5};
            wL = double(gL.w.(gk)); wR = double(gR.w.(gk));
            ivL = double(gL.iv.(gk)(:,jf)); ivR = double(gR.iv.(gk)(:,jf));
            for im = 1:nm
                ck = sprintf('%s_%s_%d', gk, tn, im);
                if ~isfield(icache_L, ck)
                    [aL,cL,pL] = interp_tab_mat(tabs.(tn), double(gL.TS.(gk))/ms(im), dxg, numel(xg));
                    icache_L.(ck) = {aL,cL,pL};
                    [aR,cR,pR] = interp_tab_mat(tabs.(tn), double(gR.TS.(gk))/ms(im), dxg, numel(xg));
                    icache_R.(ck) = {aR,cR,pR};
                end
                tL = icache_L.(ck); tR = icache_R.(ck);
                if is_iq
                    HL = (tL{1} + sf_v*tL{2}.*tL{3}) ./ (1 + sf_v*tL{2});
                    HR = (tR{1} + sf_v*tR{2}.*tR{3}) ./ (1 + sf_v*tR{2});
                else
                    HL = (tL{1} + (sf_v*tL{2} + ivL).*tL{3}) ./ (1 + sf_v*tL{2} + ivL);
                    HR = (tR{1} + (sf_v*tR{2} + ivR).*tR{3}) ./ (1 + sf_v*tR{2} + ivR);
                end
                IS_R.(ok)(:,im,is) = IS_R.(ok)(:,im,is) + single(real(sum((wR .* HR) .* Cs_s, 2)));
                IN_R.(ok)(:,im,is) = IN_R.(ok)(:,im,is) + single(real(sum((wR .* HR) .* Cs_n, 2)));
                B_in(:, cp+1) = real(sum((wL .* HL) .* Cs_s, 2));
                B_in(:, cp+2) = real(sum((wL .* HL) .* Cs_n, 2));
                cp = cp + 2;
                if is == 1 && im == m1_idx
                    H0L = (tL{1} + sf_v*tL{2}.*tL{3}) ./ (1 + sf_v*tL{2});
                    H0R = (tR{1} + sf_v*tR{2}.*tR{3}) ./ (1 + sf_v*tR{2});
                    IS_nf0_R.(ok) = IS_nf0_R.(ok) + real(sum((wR .* H0R) .* Cs_s, 2));
                    cp = cp + 1; B_in(:, cp) = real(sum((wL .* H0L) .* Cs_s, 2));
                end
            end
        end
        B_out = core.laplacian_norm_2d_batch(B_in(:, 1:cp), v_in_2d, P.dx, f);
        cp = 1; IN_L.RAW_R0(:,1,is) = IN_L.RAW_R0(:,1,is) + single(B_out(:,1));
        for ip = 1:numel(r0_pairs)
            nm_p = r0_pairs{ip}{1};
            IS_L.(nm_p)(:,1,is) = IS_L.(nm_p)(:,1,is) + single(B_out(:, cp+1));
            IN_L.(nm_p)(:,1,is) = IN_L.(nm_p)(:,1,is) + single(B_out(:, cp+2));
            cp = cp + 2;
        end
        for id = 1:n_rdef
            ok = ray_defs{id}{1};
            for im = 1:nm
                IS_L.(ok)(:,im,is) = IS_L.(ok)(:,im,is) + single(B_out(:, cp+1));
                IN_L.(ok)(:,im,is) = IN_L.(ok)(:,im,is) + single(B_out(:, cp+2));
                cp = cp + 2;
                if is == 1 && im == m1_idx
                    cp = cp + 1; IS_nf0_L.(ok) = IS_nf0_L.(ok) + B_out(:, cp);
                end
            end
        end
    end
    clear V_all
end
time_uq = toc(t_uq);

%% PHASE 4: Active 15/20/25 dB Wave-Equation Q-RTM (ZERO dormant 70 dB floor! Clean + Blind b_WE2!)
t_we = tic;
xg_we = linspace(0, 0.25, 1201); dxg_we = xg_we(2);
ws_diag = struct();
for im = 1:nm
    Q_est = ms(im) * Q_mig_base;
    m_tag = sprintf('m_%03d', round(ms(im)*100));
    ws15_all_f = []; ws20_all_f = []; ws25_all_f = []; ws15b_all_f = [];

    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
        D_vi = double(D_vi_all(:,:,jf)) .* rec_mask;
        b_batch = zeros(N, ns * (1 + n_seeds));
        b_batch(irec, 1:ns) = D_vi;
        for is = 1:n_seeds
            b_batch(irec, (is*ns+1):((is+1)*ns)) = sig_n * double(N_unit_all(:,:,jf,is));
        end

        vc_d = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'disp', 0.0);
        [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_d, v_mig, f, P));
        U_d = core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd, b_src); Us_d = conj(U_d(lin,:)) * w^2; clear U_d
        V_db = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_batch, P.dx); clear Ld Ud Pd Qd Rd

        vc_c = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'comp', 1.0);
        [Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_c, v_mig, f, P));
        U_c = core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src); Us_c = conj(U_c(lin,:)) * w^2; clear U_c
        V_cb = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_batch, P.dx); clear Lc Uc Pc Qc Rc

        vc_a = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'att', 1.0);
        [La,Ua,Pa,Qa,Ra] = lu(core.helm_op_visco(vc_a, v_mig, f, P));
        U_a = core.solve_helm_shot(La,Ua,Pa,Qa,Ra, b_src); Us_a = conj(U_a(lin,:)) * w^2; clear U_a
        V_ab = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_batch, P.dx); clear La Ua Pa Qa Ra b_batch

        % 1) Clean-receiver b_WE2 (backward-compatible with P1, labeled [Oracle-b] per M5a)
        r_src = abs(Us_d) ./ max(abs(Us_c), 1e-30);
        V_ds = V_db(lin, 1:ns); V_cs = V_cb(lin, 1:ns); V_as = V_ab(lin, 1:ns);
        r_rec = abs(V_ds) ./ max(abs(V_cs), 1e-30);
        b_WE2 = min(max(r_src .* r_rec, 1e-6), 1.0);
        b2 = b_WE2.^2;
        ws15 = b2 ./ (b2 + s15); ws20 = b2 ./ (b2 + s20); ws25 = b2 ./ (b2 + s25);
        if f >= 18.0 && f <= 35.0
            ws15_all_f = [ws15_all_f; single(ws15(w_deep_mask,:))]; %#ok<AGROW>
            ws20_all_f = [ws20_all_f; single(ws20(w_deep_mask,:))]; %#ok<AGROW>
            ws25_all_f = [ws25_all_f; single(ws25(w_deep_mask,:))]; %#ok<AGROW>
        end

        if f <= 26.0, wz_lp = 1.0; elseif f >= 34.0, wz_lp = 0.0;
        else, wz_lp = 0.5 * (1.0 + cos(pi * (f - 26.0) / 8.0)); end

        cds = real(Us_d .* V_ds); ccs = real(Us_c .* V_cs); cas = real(Us_a .* V_as);
        ts_we = min(max(-log(b_WE2) / (pi * f), 0.0), xg_we(end) - 1e-6);
        T5_amp = core.uq_tab_rel(f, xg_we, sig, 0.50, f, false);
        [A5a, C5a, ~] = interp_tab_mat(T5_amp, ts_we, dxg_we, numel(xg_we));
        A5a = real(A5a); C5a = real(C5a);

        sig_unw = [sum(cas,2), sum(cds,2), sum(ccs,2), sum(wz_lp*ccs+(1-wz_lp)*cds,2), ...
                   sum(ws15.*ccs+(1-ws15).*cds,2), sum(ws20.*ccs+(1-ws20).*cds,2), sum(ws25.*ccs+(1-ws25).*cds,2)];
        sig_unw_L = core.laplacian_norm_2d_batch(sig_unw, v_in_2d, P.dx, f);

        unw_keys = {'WE_Q_Adj','WE_Q_DispOnly','WE_QRTM_Unreg','WE_QRTM_ZhuLP','WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25'};

        % 2) Per-seed batched Laplace & Blind smoothed noisy-receiver b_WE2 (fixes M5a!)
        for is = 1:n_seeds
            gL = geom_L{is}; gR = geom_R{is};
            wL = double(gL.w.sv2); wR = double(gR.w.sv2);
            ivL = double(gL.iv.sv2(:,jf)); ivR = double(gR.iv.sv2(:,jf));
            V_dn = V_db(lin, (is*ns+1):((is+1)*ns));
            V_cn = V_cb(lin, (is*ns+1):((is+1)*ns));
            V_an = V_ab(lin, (is*ns+1):((is+1)*ns));
            cdn = real(Us_d .* V_dn); ccn = real(Us_c .* V_cn); can = real(Us_a .* V_an);

            % Blind spatially smoothed noisy receiver-wavefield ratio (box 50 m = 5 px)
            p_dt = movmean(movmean(reshape(abs(V_ds + V_dn).^2, P.nzi, P.nxi, ns), 5, 1), 5, 2);
            p_ct = movmean(movmean(reshape(abs(V_cs + V_cn).^2, P.nzi, P.nxi, ns), 5, 1), 5, 2);
            r_rec_b = sqrt(reshape(p_dt, nin, ns) ./ max(reshape(p_ct, nin, ns), 1e-30));
            b_blind = min(max(r_src .* r_rec_b, 1e-6), 1.0);
            b2b = b_blind.^2;
            ws15b = b2b ./ (b2b + s15);
            if is == 1 && f >= 18.0 && f <= 35.0
                ws15b_all_f = [ws15b_all_f; single(ws15b(w_deep_mask,:))]; %#ok<AGROW>
            end

            ws_w15L = b2 ./ (b2 + s15 + b2 .* ivL); ws_w15R = b2 ./ (b2 + s15 + b2 .* ivR);
            ws_w20L = b2 ./ (b2 + s20 + b2 .* ivL); ws_w20R = b2 ./ (b2 + s20 + b2 .* ivR);
            ws_w25L = b2 ./ (b2 + s25 + b2 .* ivL); ws_w25R = b2 ./ (b2 + s25 + b2 .* ivR);
            ws_b15L = b2b ./ (b2b + s15 + b2b .* ivL); ws_b15R = b2b ./ (b2b + s15 + b2b .* ivR);
            ws_b20L = b2b ./ (b2b + s20 + b2b .* ivL); ws_b20R = b2b ./ (b2b + s20 + b2b .* ivR);
            HhL = (A5a + s20*C5a + ivL) ./ (1 + s20*C5a + ivL);
            HhR = (A5a + s20*C5a + ivR) ./ (1 + s20*C5a + ivR);

            % Accumulate unweighted signal (shared) & gather noise/gated cols for ONE batch FFT
            for iu = 1:7
                uk = unw_keys{iu};
                IS_R.(uk)(:,im,is) = IS_R.(uk)(:,im,is) + single(sig_unw(:,iu));
                IS_L.(uk)(:,im,is) = IS_L.(uk)(:,im,is) + single(sig_unw_L(:,iu));
            end
            no_unw = [sum(can,2), sum(cdn,2), sum(ccn,2), sum(wz_lp*ccn+(1-wz_lp)*cdn,2), ...
                      sum(ws15.*ccn+(1-ws15).*cdn,2), sum(ws20.*ccn+(1-ws20).*cdn,2), sum(ws25.*ccn+(1-ws25).*cdn,2)];
            for iu = 1:7, IN_R.(unw_keys{iu})(:,im,is) = IN_R.(unw_keys{iu})(:,im,is) + single(no_unw(:,iu)); end

            b15_sr = sum(ws15b.*ccs+(1-ws15b).*cds,2); b15_nr = sum(ws15b.*ccn+(1-ws15b).*cdn,2);
            IS_R.WE_QRTM_Reg15_Blind(:,im,is) = IS_R.WE_QRTM_Reg15_Blind(:,im,is) + single(b15_sr);
            IN_R.WE_QRTM_Reg15_Blind(:,im,is) = IN_R.WE_QRTM_Reg15_Blind(:,im,is) + single(b15_nr);

            g_pairs = { ...
                {'SoftDSA_WE_DispOnly',             cds, cdn, cds, cdn}, ...
                {'SoftDSA_WE_QRTM_Reg15',           ws15.*ccs+(1-ws15).*cds, ws15.*ccn+(1-ws15).*cdn, ws15.*ccs+(1-ws15).*cds, ws15.*ccn+(1-ws15).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg20',           ws20.*ccs+(1-ws20).*cds, ws20.*ccn+(1-ws20).*cdn, ws20.*ccs+(1-ws20).*cds, ws20.*ccn+(1-ws20).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg25',           ws25.*ccs+(1-ws25).*cds, ws25.*ccn+(1-ws25).*cdn, ws25.*ccs+(1-ws25).*cds, ws25.*ccn+(1-ws25).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg15_W1b',       ws_w15L.*ccs+(1-ws_w15L).*cds, ws_w15L.*ccn+(1-ws_w15L).*cdn, ws_w15R.*ccs+(1-ws_w15R).*cds, ws_w15R.*ccn+(1-ws_w15R).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg20_W1b',       ws_w20L.*ccs+(1-ws_w20L).*cds, ws_w20L.*ccn+(1-ws_w20L).*cdn, ws_w20R.*ccs+(1-ws_w20R).*cds, ws_w20R.*ccn+(1-ws_w20R).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg25_W1b',       ws_w25L.*ccs+(1-ws_w25L).*cds, ws_w25L.*ccn+(1-ws_w25L).*cdn, ws_w25R.*ccs+(1-ws_w25R).*cds, ws_w25R.*ccn+(1-ws_w25R).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg15_W1b_Blind', ws_b15L.*ccs+(1-ws_b15L).*cds, ws_b15L.*ccn+(1-ws_b15L).*cdn, ws_b15R.*ccs+(1-ws_b15R).*cds, ws_b15R.*ccn+(1-ws_b15R).*cdn}, ...
                {'SoftDSA_WE_QRTM_Reg20_W1b_Blind', ws_b20L.*ccs+(1-ws_b20L).*cds, ws_b20L.*ccn+(1-ws_b20L).*cdn, ws_b20R.*ccs+(1-ws_b20R).*cds, ws_b20R.*ccn+(1-ws_b20R).*cdn}, ...
                {'WE_Disp_UQWSym20_25',             HhL.*cds, HhL.*cdn, HhR.*cds, HhR.*cdn}};
            ngp = numel(g_pairs);
            W_in = zeros(nin, 7 + 2 + 2*ngp + 6);
            W_in(:, 1:7) = no_unw; W_in(:, 8) = b15_sr; W_in(:, 9) = b15_nr;
            cp = 9;
            for igp = 1:ngp
                gp = g_pairs{igp}; kn = gp{1};
                IS_R.(kn)(:,im,is) = IS_R.(kn)(:,im,is) + single(sum(wR .* gp{4}, 2));
                IN_R.(kn)(:,im,is) = IN_R.(kn)(:,im,is) + single(sum(wR .* gp{5}, 2));
                W_in(:, cp+1) = sum(wL .* gp{2}, 2);
                W_in(:, cp+2) = sum(wL .* gp{3}, 2);
                cp = cp + 2;
            end
            has_nf = (is == 1 && im == m1_idx);
            if has_nf
                Hh0 = (A5a + s20*C5a) ./ (1 + s20*C5a);
                nf_defs = { ...
                    {'SoftDSA_WE_QRTM_Reg15_W1b', ws15.*ccs+(1-ws15).*cds}, ...
                    {'SoftDSA_WE_QRTM_Reg20_W1b', ws20.*ccs+(1-ws20).*cds}, ...
                    {'SoftDSA_WE_QRTM_Reg25_W1b', ws25.*ccs+(1-ws25).*cds}, ...
                    {'SoftDSA_WE_QRTM_Reg15_W1b_Blind', ws15.*ccs+(1-ws15).*cds}, ...
                    {'SoftDSA_WE_QRTM_Reg20_W1b_Blind', ws20.*ccs+(1-ws20).*cds}, ...
                    {'WE_Disp_UQWSym20_25', Hh0.*cds}};
                for infd = 1:numel(nf_defs)
                    IS_nf0_R.(nf_defs{infd}{1}) = IS_nf0_R.(nf_defs{infd}{1}) + sum(wR .* nf_defs{infd}{2}, 2);
                    cp = cp + 1; W_in(:, cp) = sum(wL .* nf_defs{infd}{2}, 2);
                end
            end
            W_out = core.laplacian_norm_2d_batch(W_in(:, 1:cp), v_in_2d, P.dx, f);
            for iu = 1:7, IN_L.(unw_keys{iu})(:,im,is) = IN_L.(unw_keys{iu})(:,im,is) + single(W_out(:,iu)); end
            IS_L.WE_QRTM_Reg15_Blind(:,im,is) = IS_L.WE_QRTM_Reg15_Blind(:,im,is) + single(W_out(:,8));
            IN_L.WE_QRTM_Reg15_Blind(:,im,is) = IN_L.WE_QRTM_Reg15_Blind(:,im,is) + single(W_out(:,9));
            cp = 9;
            for igp = 1:ngp
                kn = g_pairs{igp}{1};
                IS_L.(kn)(:,im,is) = IS_L.(kn)(:,im,is) + single(W_out(:, cp+1));
                IN_L.(kn)(:,im,is) = IN_L.(kn)(:,im,is) + single(W_out(:, cp+2));
                cp = cp + 2;
            end
            if has_nf
                for infd = 1:numel(nf_defs)
                    cp = cp + 1; IS_nf0_L.(nf_defs{infd}{1}) = IS_nf0_L.(nf_defs{infd}{1}) + W_out(:, cp);
                end
            end
        end
        clear V_db V_cb V_ab
    end
    ws_diag.(m_tag) = struct( ...
        'ws15_med', double(median(ws15_all_f(:))), 'ws20_med', double(median(ws20_all_f(:))), ...
        'ws25_med', double(median(ws25_all_f(:))), 'ws15_blind_med', double(median(ws15b_all_f(:))));
end
time_we = toc(t_we);

%% PHASE 5: Multi-Seed Scoring (with TRIPLE E_amp: noisy T2, noise-unbiased signal S2, NF0!)
ref_L = core.prep_image(I_ref_lap, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_R = core.prep_image(I_ref_raw, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_L_hf = core.highpass_kz(ref_L, P.dx, 10.0);
ref_R_hf = core.highpass_kz(ref_R, P.dx, 10.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf_L = log10(rms_w(ref_L, W_targ) / max(rms_w(ref_L, W_flank), 1e-30));
ref_rcf_R = log10(rms_w(ref_R, W_targ) / max(rms_w(ref_R, W_flank), 1e-30));

nf0_keys = [cellfun(@(c) c{1}, ray_defs, 'UniformOutput', false), ...
    {'SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b', ...
     'SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind','WE_Disp_UQWSym20_25'}];
reg_keys = {'WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25','WE_QRTM_Reg15_Blind', ...
            'SoftDSA_WE_QRTM_Reg15','SoftDSA_WE_QRTM_Reg20','SoftDSA_WE_QRTM_Reg25', ...
            'SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b', ...
            'SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind'};

[res_L, nf_L, act_L] = score_branch_p2(IS_L, IN_L, IS_nf0_L, ref_L, ref_L_hf, ref_rcf_L, ...
    mnames, nf0_keys, reg_keys, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core);
[res_R, nf_R, act_R] = score_branch_p2(IS_R, IN_R, IS_nf0_R, ref_R, ref_R_hf, ref_rcf_R, ...
    mnames, nf0_keys, reg_keys, m1_idx, n_seeds, P, z_in, x_in, iz_w, ix_w, ovb_z, ovb_x, W_targ, W_flank, cfg, core);

paired = struct();
hero = 'SoftDSA_Bent_v2_UQWSym20_25';
comp_list = {'SoftDSA_Bent_v2_UQW1b_25', 'SoftDSA_Bent_v2_UQW1b20_25', 'SoftDSA_Bent_v2_W1b_25', ...
             'SoftDSA_Bent_v2_W1b20_25', 'SoftDSA_Bent_v2_UQWSym_25', 'SoftDSA_Bent_v2_UQWSym20_MU_25', ...
             'SoftDSA_Str_UQWSym20_25', 'SoftDSA_Str_Cone18_UQWSym20_25', 'SoftDSA_Bent_v2_NoCone_UQWSym20_25', ...
             'SoftDSA_WE_QRTM_Reg15_W1b', 'SoftDSA_WE_QRTM_Reg15_W1b_Blind', 'DSA_Bent_v1_UQW1b_25'};
for ic = 1:numel(comp_list)
    ck = comp_list{ic};
    paired.(['vs_' ck]) = struct( ...
        'E1_mean',      paired_stats(res_L.(hero).E1_seed_mean,      res_L.(ck).E1_seed_mean,      true), ...
        'E1_m_lo',      paired_stats(res_L.(hero).E1_seed_m_lo,      res_L.(ck).E1_seed_m_lo,      true), ...
        'E1_m1',        paired_stats(res_L.(hero).E1_seed_m1,        res_L.(ck).E1_seed_m1,        true), ...
        'E_amp_m1',     paired_stats(res_L.(hero).Eamp_seed_m1,      res_L.(ck).Eamp_seed_m1,      false), ...
        'E_amp_all',    paired_stats(res_L.(hero).Eamp_seed_mean,    res_L.(ck).Eamp_seed_mean,    false), ...
        'E_amp_sig_m1', paired_stats(res_L.(hero).Eamp_sig_seed_m1,  res_L.(ck).Eamp_sig_seed_m1,  false), ...
        'E_amp_sig_all',paired_stats(res_L.(hero).Eamp_sig_seed_mean,res_L.(ck).Eamp_sig_seed_mean,false));
end

out = struct( ...
    'model', mname, 'q_err_desc', q_desc, 'cfg_preset', cfg_preset, 'bg_sub_mode', bg_sub_mode, ...
    'forward_solver', 'independent_8th_order_4SLS_GSLS_FD', 'gsls_4sls_accuracy', gsls_acc, ...
    'tstar_solver', 'additive_factored_eikonal_central_fd', ...
    'nolap_blind_dip_independent', true, 'n_methods', numel(mnames), ...
    'n_seeds', n_seeds, 'eval_seeds', eval_seeds, 'cal_seed', cal_seed, ...
    'target_raw_snr_dB', target_snr_dB, 'eff_data_snr_db', eff_data_snr_db, 'm', ms, ...
    'we_reg_params', struct('s15', s15, 's20', s20, 's25', s25, 'dormant_s70_removed_from_we_qrtm', true, ...
        'oracle_b_methods', {{'WE_QRTM_Reg15','WE_QRTM_Reg20','WE_QRTM_Reg25','SoftDSA_WE_QRTM_Reg15','SoftDSA_WE_QRTM_Reg20','SoftDSA_WE_QRTM_Reg25','SoftDSA_WE_QRTM_Reg15_W1b','SoftDSA_WE_QRTM_Reg20_W1b','SoftDSA_WE_QRTM_Reg25_W1b'}}, ...
        'blind_b_methods',  {{'WE_QRTM_Reg15_Blind','SoftDSA_WE_QRTM_Reg15_W1b_Blind','SoftDSA_WE_QRTM_Reg20_W1b_Blind'}}), ...
    'dip_stats_lap', aggregate_struct_cells(dip_stats_L), 'dip_stats_nolap', aggregate_struct_cells(dip_stats_R), ...
    'xmir_stats_lap', aggregate_struct_cells(xmir_stats_L), ...
    'noise_acc_lap', aggregate_struct_cells(noise_acc_L), 'noise_acc_nolap', aggregate_struct_cells(noise_acc_R), ...
    'compute_cost', struct('time_fd_gsls_gen_s', time_fd_gen, 'time_eik_s', time_eik, ...
        'time_acoustic_s', time_ac, 'time_uq_eval_s', time_uq, 'time_we_qrtm_s', time_we, ...
        'acoustic_LU_total', nf, 'we_qrtm_LU_per_m', 3*nf, 'we_qrtm_LU_total_all_m', 3*nf*nm), ...
    'we_reg_activation_lap', struct('ws_quantiles', ws_diag, 'deltas', act_L), ...
    'we_reg_activation_nolap', struct('deltas', act_R), ...
    'NoiseFree_m1_lap', nf_L, 'NoiseFree_m1_nolap', nf_R, ...
    'W_deep_lap', res_L, 'W_deep_nolap', res_R, 'paired_stats_lap', paired, 'elapsed_s', toc(t_all));

fprintf('  [N=%d t=%.0fs (ac=%.0f uq=%.0f we=%.0f)] Hero E1=%.4f m_lo=%.4f (vs W1b20 %+.4f, vs W1b %+.4f) | Eamp_sig(m1)=%.4f (UQW1b=%.4f)\n', ...
    n_seeds, out.elapsed_s, time_ac, time_uq, time_we, ...
    res_L.(hero).E1_mean, res_L.(hero).E1_m_lo_mean, ...
    res_L.(hero).E1_m_lo_mean - res_L.SoftDSA_Bent_v2_W1b20_25.E1_m_lo_mean, ...
    res_L.(hero).E1_m_lo_mean - res_L.SoftDSA_Bent_v2_W1b_25.E1_m_lo_mean, ...
    res_L.(hero).E_amp_sig_m1_mean, res_L.SoftDSA_Bent_v2_UQW1b_25.E_amp_sig_m1_mean);

% Save compact seed-1 sections of S6 & S2 for publication figure plotting
if ~use_visco_bg && (strcmp(mname, 'S6_VolveTwin_ChalkGrad') || strcmp(mname, 'S2_StrongGrad_SteepDip') || strcmp(mname, 'S1_Chimney_Base'))
    sec_fn = fullfile(p2_scratch, ['plot_sec_' mname '.mat']);
    img_ref_L = single(ref_L); img_ref_R = single(ref_R);
    img_raw_L = single(core.prep_image(IS_L.RAW_R0(:,1,1)+IN_L.RAW_R0(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    img_raw_R = single(core.prep_image(IS_R.RAW_R0(:,1,1)+IN_R.RAW_R0(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    img_sym20_L_m1  = single(core.prep_image(IS_L.(hero)(:,m1_idx,1)+IN_L.(hero)(:,m1_idx,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    img_sym20_L_mlo = single(core.prep_image(IS_L.(hero)(:,1,1)+IN_L.(hero)(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    img_sym20_R_m1  = single(core.prep_image(IS_R.(hero)(:,m1_idx,1)+IN_R.(hero)(:,m1_idx,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    img_w1b20_L_mlo = single(core.prep_image(IS_L.SoftDSA_Bent_v2_W1b20_25(:,1,1)+IN_L.SoftDSA_Bent_v2_W1b20_25(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    img_uq1_L_m1    = single(core.prep_image(IS_L.SoftDSA_Bent_v2_UQW1b_25(:,m1_idx,1)+IN_L.SoftDSA_Bent_v2_UQW1b_25(:,m1_idx,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    img_we15_L_mlo  = single(core.prep_image(IS_L.SoftDSA_WE_QRTM_Reg15_W1b(:,1,1)+IN_L.SoftDSA_WE_QRTM_Reg15_W1b(:,1,1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
    save(sec_fn, 'z_in','x_in','v_true','Q_true','img_ref_L','img_ref_R','img_raw_L','img_raw_R', ...
         'img_sym20_L_m1','img_sym20_L_mlo','img_sym20_R_m1','img_w1b20_L_mlo','img_uq1_L_m1','img_we15_L_mlo', '-v7');
end
end

function B = sparse_rhs(N, ns, irec, D)
B = zeros(N, ns); B(irec, :) = D;
end

function [G, xst] = build_7_geoms(Xin, Zin, Zi, Xi, P, v_mig, xs, xr_lo, xr_hi, phi_eff, phi_soft, c_st, F_T, F_ts, cfg, cfg_nc, cfg_c18, w_deep_mask, core)
[w_str,  TS_str, xm_str] = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff(:),  F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
[w_sstr, TS_sstr]        = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_soft(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
[w_sc18, TS_sc18]        = core.build_dsa_str_ex(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_soft(:), c_st(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg_c18);
[w_v1,   TS_v1]          = core.build_dsa_bent_v1(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, F_T, F_ts, cfg);
[w_v2,   TS_v2]          = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, c_st, F_T, F_ts, cfg);
[w_sv2,  TS_sv2, db_sv2] = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_soft, c_st, F_T, F_ts, cfg);
[w_svnc, TS_svnc]        = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_soft, c_st, F_T, F_ts, cfg_nc);
G.w  = struct('str',w_str,'sstr',w_sstr,'sstr_c18',w_sc18,'v1',w_v1,'v2',w_v2,'sv2',w_sv2,'sv2_nc',w_svnc);
G.TS = struct('str',TS_str,'sstr',TS_sstr,'sstr_c18',TS_sc18,'v1',TS_v1,'v2',TS_v2,'sv2',TS_sv2,'sv2_nc',TS_svnc);
G.iv = struct();
ne = @(w) median(sum(double(w(w_deep_mask,:)),2).^2 ./ max(sum(double(w(w_deep_mask,:)).^2,2), 1e-12));
G.neff = struct('str',ne(w_str),'sstr',ne(w_sstr),'sstr_c18',ne(w_sc18),'v1',ne(w_v1),'v2',ne(w_v2),'sv2',ne(w_sv2),'sv2_nc',ne(w_svnc));
wd_mat = repmat(w_deep_mask, 1, numel(xs));
act_wd = wd_mat & ((w_str > 0.1) | (w_sv2 > 0.1)) & (~db_sv2.turned);
xst = struct('n_eff_str',G.neff.str,'n_eff_sstr',G.neff.sstr,'n_eff_sstr_c18',G.neff.sstr_c18, ...
    'n_eff_v1',G.neff.v1,'n_eff_v2',G.neff.v2,'n_eff_sv2',G.neff.sv2,'n_eff_sv2_nc',G.neff.sv2_nc, ...
    'W_deep_med_dxmir_m', median(abs(double(db_sv2.xmir(act_wd)) - double(xm_str(act_wd)))), ...
    'W_deep_turned_pct', mean(db_sv2.turned(wd_mat)) * 100);
end

function [A, C, P_] = interp_tab_mat(T, ts_mat, dxg, ntab)
u  = min(max(ts_mat / dxg, 0.0), ntab - 2.0001);
i0 = floor(u); ww = u - i0; i0 = i0 + 1;
A  = T.A(i0).*(1 - ww) + T.A(i0 + 1).*ww;
C  = T.C(i0).*(1 - ww) + T.C(i0 + 1).*ww;
P_ = T.P(i0).*(1 - ww) + T.P(i0 + 1).*ww;
end

function [W_res, NF_res, act_out] = score_branch_p2(IS, IN, IS_nf0, ref_2d, ref_hf, ref_rcf, ...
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

    e1_m = zeros(n_seeds, nc); e1h_m = e1_m; eamp_m = e1_m; eamp_s = e1_m; snr_m = e1_m; smf_m = e1_m; rl2_m = e1_m;
    for is = 1:n_seeds
        for c = 1:nc
            S2 = core.prep_image(Sm(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            N2 = core.prep_image(Nm(:,c,is), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            T2 = S2 + N2; Th = core.highpass_kz(T2, P.dx, 10.0);
            e1_m(is,c)   = core.score_e1(T2, ref_2d, iz_w, ix_w);
            e1h_m(is,c)  = core.score_e1(Th, ref_hf, iz_w, ix_w);
            snr_m(is,c)  = 10*log10(sum(S2(iz_w,ix_w).^2,'all') / max(sum(N2(iz_w,ix_w).^2,'all'), 1e-30));
            eamp_m(is,c) = abs(log10(rms_w(T2, W_targ)/max(rms_w(T2, W_flank),1e-30)) - ref_rcf);
            eamp_s(is,c) = abs(log10(rms_w(S2, W_targ)/max(rms_w(S2, W_flank),1e-30)) - ref_rcf); % noise-unbiased M5d!
            smf_m(is,c)  = core.steep_smile_frac(T2(ovb_z, ovb_x), P.dx, 35.0, 4.0, 35.0);
            if ismember(key, reg_keys)
                Tw = T2(iz_w, ix_w); Tu = T_unreg(:,:,c,is);
                rl2_m(is,c) = norm(Tw(:) - Tu(:)) / max(norm(Tu(:)), 1e-30);
            end
        end
    end
    if ismember(key, reg_keys), rl2_map.(key) = rl2_m; end
    e1_sm = mean(e1_m, 2); e1h_sm = mean(e1h_m, 2);
    ea_sm = mean(eamp_m, 2); eas_sm = mean(eamp_s, 2); snr_sm = mean(snr_m, 2); smf_sm = mean(smf_m, 2);
    W_res.(key) = struct( ...
        'E1_by_m_mean', mean(e1_m, 1), 'E1_by_m_std', std(e1_m, 0, 1), ...
        'E1_seed_mean', e1_sm', 'E1_seed_m_lo', e1_m(:,1)', 'E1_seed_m1', e1_m(:,c_m1)', ...
        'E1_mean', mean(e1_sm), 'E1_std', std(e1_sm, 0), ...
        'E1_m_lo_mean', mean(e1_m(:,1)), 'E1_m_lo_std', std(e1_m(:,1), 0), ...
        'E1_m1_mean', mean(e1_m(:,c_m1)), 'E1_m1_std', std(e1_m(:,c_m1), 0), ...
        'E1_HF_mean', mean(e1h_sm), 'E1_HF_std', std(e1h_sm, 0), ...
        'E_amp_by_m_mean', mean(eamp_m, 1), 'Eamp_seed_mean', ea_sm', 'Eamp_seed_m1', eamp_m(:,c_m1)', ...
        'E_amp_mean', mean(ea_sm), 'E_amp_std', std(ea_sm, 0), ...
        'E_amp_m1_mean', mean(eamp_m(:,c_m1)), 'E_amp_m1_std', std(eamp_m(:,c_m1), 0), ...
        'E_amp_sig_by_m_mean', mean(eamp_s, 1), 'Eamp_sig_seed_mean', eas_sm', 'Eamp_sig_seed_m1', eamp_s(:,c_m1)', ...
        'E_amp_sig_mean', mean(eas_sm), 'E_amp_sig_std', std(eas_sm, 0), ...
        'E_amp_sig_m1_mean', mean(eamp_s(:,c_m1)), 'E_amp_sig_m1_std', std(eamp_s(:,c_m1), 0), ...
        'SNR_img_dB_mean', mean(snr_sm), 'SNR_img_dB_std', std(snr_sm, 0), ...
        'Smile_Frac_mean', mean(smf_sm), 'Smile_Frac_std', std(smf_sm, 0));
end
act_out = struct();
e1_unr_m = W_res.WE_QRTM_Unreg.E1_by_m_mean;
for ik = 1:numel(reg_keys)
    rk = reg_keys{ik}; d_e1 = W_res.(rk).E1_by_m_mean - e1_unr_m; rl2_mean = mean(rl2_map.(rk), 1);
    act_out.(rk) = struct('delta_E1_by_m', d_e1, 'abs_delta_E1_m_lo', abs(d_e1(1)), 'abs_delta_E1_m1', abs(d_e1(m1_idx)), ...
        'rel_L2_by_m_mean', rl2_mean, 'rel_L2_m_lo_mean', rl2_mean(1), 'rel_L2_m1_mean', rl2_mean(m1_idx));
end
end

function ps = paired_stats(a, b, higher_is_better)
d = double(a(:)) - double(b(:)); n = numel(d); md = mean(d); sd = std(d, 0); se = sd / sqrt(max(n, 1));
if se > 1e-15, tval = md / se; elseif abs(md) <= 1e-15, tval = 0.0; else, tval = sign(md) * 1e6; end
if higher_is_better, wins = sum(d > 0); else, wins = sum(d < 0); end
ps = struct('mean_diff', md, 'std_diff', sd, 'se_diff', se, 't_stat', tval, 'wins', wins, 'n', n);
end

function agg = aggregate_struct_cells(sc)
flds = fieldnames(sc{1}); agg = struct();
for i = 1:numel(flds)
    fn = flds{i}; vals = cellfun(@(s) double(s.(fn)), sc);
    agg.([fn '_mean']) = mean(vals); agg.([fn '_std']) = std(vals, 0); agg.([fn '_seeds']) = vals;
end
end
