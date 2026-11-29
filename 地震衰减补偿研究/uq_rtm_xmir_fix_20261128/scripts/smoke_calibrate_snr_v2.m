function smoke_calibrate_snr_v2()
% PRE-FREEZE FULL-34-FREQUENCY SMOKE SNR CALIBRATION (Calibration Seed 20261699 ONLY!)
% Purpose: eliminate the 2026-11-26 S2/S5 SNR calibration miss by measuring exact
% full-34-freq (4:1:37 Hz) RAW_R0 W_deep SNR_img_dB on an independent calibration
% noise seed, targeting +4.0 dB (safely centered in [+2.0, +6.0] dB) for ALL 6 models:
%   S1_Chimney_Base, S2_StrongGrad_SteepDip, S3_SharpQ_Multipath,
%   S4_NonScalar_SpatialQ, S5_FD_GSLS_NoInvCrime, S6_VolveTwin_ChalkGrad.
%
% Also caches S5 49-shot 8th-order time-domain GSLS FD clean forward gathers
% (signal-only, deterministic) so WP3 blind evaluation reuses exact FD data with
% brand-new unseen noise seed 20261605!

maxNumCompThreads(16);
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'deps'));
addpath(here);
core = uq_rtm_xmir_qrtm_v2_core();

cache_dir = fullfile(root, 'cache');
if ~isfolder(cache_dir), mkdir(cache_dir); end

freqs = 4.0:1.0:37.0; nf = numel(freqs); fref = 25.0; fpeak = 22.0;
cal_seed = 20261699;
target_snr = 4.0; % dB (centered in [+2, +6] dB)

% 1) Calibrate Helmholtz models S1, S2, S3, S4, S6
helm_models = {'S1_Chimney_Base', 'S2_StrongGrad_SteepDip', 'S3_SharpQ_Multipath', ...
               'S4_NonScalar_SpatialQ', 'S6_VolveTwin_ChalkGrad'};
cal_out = struct();

fprintf('=== PRE-FREEZE 34-FREQ SMOKE SNR CALIBRATION (cal_seed=%d, target=%.1f dB) ===\n', cal_seed, target_snr);
for im = 1:numel(helm_models)
    mname = helm_models{im};
    t0 = tic;
    [P, v_true, v_mig, Q_true, ~, rec_mask] = build_synth_model_v2(mname, core);
    ns = numel(P.ixs); nr = numel(P.ixr); N = P.nz * P.nx;
    [Zi, Xi] = ndgrid(P.in{1}, P.in{2}); lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
    isrc = sub2ind([P.nz P.nx], P.izs*ones(1,ns), P.ixs);
    irec = sub2ind([P.nz P.nx], P.izs*ones(1,nr), P.ixr);
    z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
    iz_w = find(z_in >= 560 & z_in <= 950); ix_w = find(x_in >= 180 & x_in <= 1420);

    % 22 Hz reference amplitude
    W22 = exp(-1.0); b22 = zeros(N, ns); b22(sub2ind([N ns], isrc, 1:ns)) = -W22 / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, 22, P));
    Ub = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b22); Dbg22 = Ub(irec,:); clear Ub Lm Um Pm Qm Rm
    vc22 = core.make_visco_vel(v_true, Q_true, 22, fref, P.npml, 'att', 1.0);
    [Lv,Uv,Pv,Qv,Rv] = lu(core.helm_op_visco(vc22, v_true, 22, P));
    Uv22 = core.solve_helm_shot(Lv,Uv,Pv,Qv,Rv, b22); Dcal = (Uv22(irec,:) - Dbg22) .* rec_mask; clear Uv22 Lv Uv Pv Qv Rv
    sig_n0 = sqrt(mean(abs(Dcal(rec_mask)).^2)); % snr_db = 0 dB unit noise

    rng(cal_seed + im, 'twister');
    corr_sig = 5.0; rc = ceil(3*corr_sig); g_nc = exp(-0.5*((-rc:rc)'/corr_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));

    Is = zeros(nin, 1); In = zeros(nin, 1);
    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f; W_src = (f/fpeak)^2 * exp(-(f/fpeak)^2);
        b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
        [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
        U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src); D_bg = U_bg(irec,:); Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg
        vc_t = core.make_visco_vel(v_true, Q_true, f, fref, P.npml, 'att', 1.0);
        [Lv,Uv,Pv,Qv,Rv] = lu(core.helm_op_visco(vc_t, v_true, f, P));
        U_vi = core.solve_helm_shot(Lv,Uv,Pv,Qv,Rv, b_src); D_vi = (U_vi(irec,:) - D_bg) .* rec_mask; clear U_vi Lv Uv Pv Qv Rv
        N_f = conv2(g_nc, 1, sig_n0 * (1/sqrt(2)) * (randn(nr, ns) + 1i*randn(nr, ns)), 'same') .* rec_mask;
        b_vi = zeros(N, ns); b_vi(irec,:) = D_vi; V_vi = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_vi, P.dx);
        b_nu = zeros(N, ns); b_nu(irec,:) = N_f;  V_nu = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_nu, P.dx);
        clear Lm Um Pm Qm Rm
        Is = Is + real(sum(Us_c .* V_vi(lin,:), 2));
        In = In + real(sum(Us_c .* V_nu(lin,:), 2));
    end
    S2 = core.prep_image(Is, P.nzi, P.nxi, z_in, P.dx, 50.0, 160.0);
    N2 = core.prep_image(In, P.nzi, P.nxi, z_in, P.dx, 50.0, 160.0);
    snr_at_0 = 10*log10(sum(S2(iz_w,ix_w).^2,'all') / max(sum(N2(iz_w,ix_w).^2,'all'), 1e-30));
    snr_db_rec = round((target_snr - snr_at_0) * 2) / 2; % clean 0.5 dB step
    cal_out.(mname) = struct('snr_img_at_0dB', snr_at_0, 'recommended_snr_db', snr_db_rec, ...
                             'predicted_snr_img_dB', snr_at_0 + snr_db_rec, 'elapsed_s', toc(t0));
    fprintf('  %-24s | SNR_img(snr_db=0)=%+6.2f dB -> lock snr_db=%+5.1f dB (pred %+.2f dB) [%.1fs]\n', ...
        mname, snr_at_0, snr_db_rec, snr_at_0 + snr_db_rec, toc(t0));
end

% 2) Generate/Cache S5 49-shot Time-Domain 8th-Order GSLS FD Gathers + Exact 34-freq SNR Calibration
t_s5 = tic;
[P5, v_true5, v_mig5, Q_true5] = build_synth_model_v2('S5_FD_GSLS_NoInvCrime', core);
ns5 = numel(P5.ixs); nr5 = numel(P5.ixr); N5 = P5.nz * P5.nx;
[Zi5, Xi5] = ndgrid(P5.in{1}, P5.in{2}); lin5 = sub2ind([P5.nz P5.nx], Zi5(:), Xi5(:)); nin5 = numel(lin5);
isrc5 = sub2ind([P5.nz P5.nx], P5.izs*ones(1,ns5), P5.ixs);
irec5 = sub2ind([P5.nz P5.nx], P5.izs*ones(1,nr5), P5.ixr);
z_in5 = P5.z(P5.in{1}); x_in5 = P5.x(P5.in{2});
iz_w5 = find(z_in5 >= 560 & z_in5 <= 950); ix_w5 = find(x_in5 >= 180 & x_in5 <= 1420);

fd_cache = fullfile(cache_dir, 's5_fd_gsls_gathers.mat');
if isfile(fd_cache)
    S_fd = load(fd_cache);
    D_el_all = S_fd.D_el_all; D_vi_all = S_fd.D_vi_all; W_src_vec = S_fd.W_src_vec; time_fd_gen = S_fd.time_fd_gen;
    fprintf('  Loaded cached S5 GSLS FD gathers (%.1fs original gen)\n', time_fd_gen);
else
    fprintf('  Running 49-shot 8th-order time-domain GSLS FD forward modeling (fd2d_visco.m)...\n');
    t_fd = tic;
    opt.dx = P5.dx; opt.dt = 0.001; opt.nt = 1500; opt.fref = fref; opt.npml = P5.npml;
    opt.rec = [P5.izs * ones(nr5, 1), P5.ixr(:)];
    t_vec = (0:opt.nt-1)' * opt.dt; t0_w = 0.08;
    tau_r = pi * fpeak * (t_vec - t0_w);
    q_rik = (1 - 2*tau_r.^2) .* exp(-tau_r.^2);
    nfft = 2000; df_fd = 1 / (nfft * opt.dt); Q_fft = fft(q_rik, nfft);
    idx_f_vec = round(freqs / df_fd) + 1;
    sh_fac = exp(1i * 2 * pi * freqs(:) * t0_w);
    v_src0 = v_mig5(P5.izs, P5.ixs(round(ns5/2)));
    W_src_vec = (1i * 2*pi*freqs(:) .* Q_fft(idx_f_vec) .* sh_fac) / (v_src0^2);

    M_el = struct('v', v_true5, 'rho', ones(P5.nz, P5.nx), 'Q', inf(P5.nz, P5.nx));
    M_bg = struct('v', v_mig5,  'rho', ones(P5.nz, P5.nx), 'Q', inf(P5.nz, P5.nx));
    M_vi = struct('v', v_true5, 'rho', ones(P5.nz, P5.nx), 'Q', Q_true5);

    D_el_all = zeros(nr5, ns5, nf, 'single');
    D_vi_all = zeros(nr5, ns5, nf, 'single');
    for k = 1:ns5
        opt.src = [P5.izs, P5.ixs(k)];
        r_bg = fd2d_visco(M_bg, q_rik, opt);
        r_el = fd2d_visco(M_el, q_rik, opt) - r_bg;
        r_vi = fd2d_visco(M_vi, q_rik, opt) - r_bg;
        F_el = fft(r_el, nfft, 1); F_vi = fft(r_vi, nfft, 1);
        for jf = 1:nf
            D_el_all(:, k, jf) = single(F_el(idx_f_vec(jf), :).' * sh_fac(jf));
            D_vi_all(:, k, jf) = single(F_vi(idx_f_vec(jf), :).' * sh_fac(jf));
        end
        if mod(k, 10) == 0 || k == ns5
            fprintf('    FD shot %2d/%d (%.1fs)\n', k, ns5, toc(t_fd));
        end
    end
    time_fd_gen = toc(t_fd);
    save(fd_cache, 'D_el_all', 'D_vi_all', 'W_src_vec', 'time_fd_gen', '-v7.3');
end

[~, jf22] = min(abs(freqs - 22.0));
sig_n0_5 = sqrt(mean(abs(double(D_vi_all(:,:,jf22))).^2, 'all'));
rng(cal_seed + 50, 'twister');
corr_sig = 5.0; rc = ceil(3*corr_sig); g_nc = exp(-0.5*((-rc:rc)'/corr_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));
Is5 = zeros(nin5, 1); In5 = zeros(nin5, 1);
for jf = 1:nf
    f = freqs(jf); w = 2*pi*f;
    b_src = zeros(N5, ns5); b_src(sub2ind([N5 ns5], isrc5, 1:ns5)) = -W_src_vec(jf) / P5.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig5, v_mig5, f, P5));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src); Us_c = conj(U_bg(lin5,:)) * w^2; clear U_bg
    N_f = conv2(g_nc, 1, sig_n0_5 * (1/sqrt(2)) * (randn(nr5, ns5) + 1i*randn(nr5, ns5)), 'same');
    b_vi = zeros(N5, ns5); b_vi(irec5,:) = double(D_vi_all(:,:,jf)); V_vi = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_vi, P5.dx);
    b_nu = zeros(N5, ns5); b_nu(irec5,:) = N_f;                      V_nu = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_nu, P5.dx);
    clear Lm Um Pm Qm Rm
    Is5 = Is5 + real(sum(Us_c .* V_vi(lin5,:), 2));
    In5 = In5 + real(sum(Us_c .* V_nu(lin5,:), 2));
end
S2_5 = core.prep_image(Is5, P5.nzi, P5.nxi, z_in5, P5.dx, 50.0, 160.0);
N2_5 = core.prep_image(In5, P5.nzi, P5.nxi, z_in5, P5.dx, 50.0, 160.0);
snr5_at_0 = 10*log10(sum(S2_5(iz_w5,ix_w5).^2,'all') / max(sum(N2_5(iz_w5,ix_w5).^2,'all'), 1e-30));
snr5_rec  = round((target_snr - snr5_at_0) * 2) / 2;
cal_out.S5_FD_GSLS_NoInvCrime = struct('snr_img_at_0dB', snr5_at_0, 'recommended_snr_db', snr5_rec, ...
    'predicted_snr_img_dB', snr5_at_0 + snr5_rec, 'elapsed_s', toc(t_s5));
fprintf('  %-24s | SNR_img(snr_db=0)=%+6.2f dB -> lock snr_db=%+5.1f dB (pred %+.2f dB) [%.1fs]\n', ...
    'S5_FD_GSLS_NoInvCrime', snr5_at_0, snr5_rec, snr5_at_0 + snr5_rec, toc(t_s5));

fn = fullfile(cache_dir, 'pre_freeze_snr_calibration.json');
fid = fopen(fn, 'w'); fwrite(fid, jsonencode(cal_out, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved calibration to %s\n', fn);
end
