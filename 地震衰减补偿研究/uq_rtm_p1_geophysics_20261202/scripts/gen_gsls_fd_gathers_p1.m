function gen_gsls_fd_gathers_p1(mnames, nthreads)
% P1-1 Independent 8th-Order Staggered-Grid 3-SLS Time-Domain GSLS-FD Gather Generator
%   Generates strictly zero-inverse-crime noise-free elastic & viscoacoustic gathers
%   (D_el_all, D_vi_all) for S1-S6 using fd2d_visco.m (dt=0.0008s, nt=1875, nfft=2500 ->
%   df=0.5 Hz exact integer frequency bins for 4:1:37 Hz, CFL < 0.72 on all models incl. S2/S6).
%   Saved once per model in D:\tmp_uqrtm_p1_geophysics_20261202\gsls_fd_<model>.mat and reused
%   across all N=5 independent noise seeds.

if nargin < 1 || isempty(mnames)
    mnames = {'S1_Chimney_Base','S2_StrongGrad_SteepDip','S3_SharpQ_Multipath', ...
              'S4_NonScalar_SpatialQ','S5_FD_GSLS_NoInvCrime','S6_VolveTwin_ChalkGrad'};
end
if ischar(mnames) || isstring(mnames), mnames = {char(mnames)}; end
if nargin < 2 || isempty(nthreads), nthreads = 6; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-xmir-qrtm-20261126\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);
core = uq_rtm_p1_core();

out_dir = 'D:\tmp_uqrtm_p1_geophysics_20261202';
if ~isfolder(out_dir), mkdir(out_dir); end

freqs = 4.0:1.0:37.0; nf = numel(freqs);
fref  = 25.0; fpeak = 22.0;

for im = 1:numel(mnames)
    mname = mnames{im};
    fn = fullfile(out_dir, ['gsls_fd_' mname '.mat']);
    if isfile(fn)
        fprintf('[GSLS-FD %s] Already exists: %s\n', mname, fn);
        continue;
    end
    t0_mod = tic;
    [P, v_true, v_mig, Q_true] = build_synth_model_p1(mname, core);
    ns = numel(P.ixs); nr = numel(P.ixr);

    opt = struct();
    opt.dx = P.dx; opt.dt = 0.0008; opt.nt = 1875; opt.fref = fref; opt.npml = P.npml;
    opt.rec = [P.izs * ones(nr, 1), P.ixr(:)];
    t_vec = (0:opt.nt-1)' * opt.dt;
    t0 = 0.08;
    tau_r = pi * fpeak * (t_vec - t0);
    q_rik = (1.0 - 2.0 * tau_r.^2) .* exp(-tau_r.^2);
    nfft = 2500; df_fd = 1.0 / (nfft * opt.dt); % exactly 0.5 Hz -> freqs 4:1:37 hit exact bins!
    Q_fft = fft(q_rik, nfft);
    idx_f_vec = round(freqs / df_fd) + 1;
    assert(max(abs((idx_f_vec - 1) * df_fd - freqs)) < 1e-12, 'Exact FFT frequency bin mismatch');
    sh_fac = exp(1i * 2.0 * pi * freqs(:) * t0);
    v_src0 = v_mig(P.izs, P.ixs(round(ns/2)));
    W_src_vec = (1i * 2.0 * pi * freqs(:) .* Q_fft(idx_f_vec) .* sh_fac) / (v_src0^2);

    M_el = struct('v', v_true, 'rho', ones(P.nz, P.nx), 'Q', inf(P.nz, P.nx));
    M_bg = struct('v', v_mig,  'rho', ones(P.nz, P.nx), 'Q', inf(P.nz, P.nx));
    M_vi = struct('v', v_true, 'rho', ones(P.nz, P.nx), 'Q', Q_true);

    % Log conservative CFL diagnostic
    c_fd = [1225/1024 -245/3072 49/5120 -5/7168];
    cfl_approx = max(v_true(:)) * 1.06 * opt.dt / opt.dx * sqrt(2) * sum(abs(c_fd));
    fprintf('[GSLS-FD %s] Starting %d shots (dt=%.4fs, nt=%d, nfft=%d, approx CFL=%.3f)...\n', ...
        mname, ns, opt.dt, opt.nt, nfft, cfl_approx);

    D_el_all = zeros(nr, ns, nf, 'single');
    D_vi_all = zeros(nr, ns, nf, 'single');
    for k = 1:ns
        opt.src = [P.izs, P.ixs(k)];
        r_bg = fd2d_visco(M_bg, q_rik, opt);
        r_el = fd2d_visco(M_el, q_rik, opt) - r_bg;
        r_vi = fd2d_visco(M_vi, q_rik, opt) - r_bg;
        F_el = fft(r_el, nfft, 1);
        F_vi = fft(r_vi, nfft, 1);
        for jf = 1:nf
            D_el_all(:, k, jf) = single(F_el(idx_f_vec(jf), :).' * sh_fac(jf));
            D_vi_all(:, k, jf) = single(F_vi(idx_f_vec(jf), :).' * sh_fac(jf));
        end
        if mod(k, 16) == 0 || k == ns
            fprintf('  [%s] shot %d/%d (%.1fs)\n', mname, k, ns, toc(t0_mod));
        end
    end
    time_fd_gen = toc(t0_mod);
    dt_fd = opt.dt; nt_fd = opt.nt;
    save(fn, 'D_el_all', 'D_vi_all', 'W_src_vec', 'freqs', 'dt_fd', 'nt_fd', 'nfft', 'cfl_approx', 'time_fd_gen', '-v7.3');
    fprintf('[GSLS-FD %s] Saved %s in %.1fs\n', mname, fn, time_fd_gen);
end
end
