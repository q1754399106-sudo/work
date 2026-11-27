function run_synth_fd_gsls_s5_v2(nthreads)
% WP3 (Round 2): Independent Time-Domain 8th-Order GSLS Finite-Difference Verification (S5_FD_GSLS_NoInvCrime)
% Full 18-method showdown (xmir_bent_v2 + est_eb_v2 + literature-standard 15/20 dB Wang/Sun-Zhu WE-QRTM).
% Fresh seed 20261605; 34-freq verified snr_db = +3.4 dB -> RAW_R0 SNR_img ~ +4.0 dB.

if nargin < 1 || isempty(nthreads), nthreads = 6; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
fn_out = fullfile(res_dir, 'synth_S5_FD_GSLS_NoInvCrime.json');
if isfile(fn_out)
    fprintf('Skipping S5_FD_GSLS_NoInvCrime (already exists: %s)\n', fn_out);
    return;
end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
core = uq_rtm_xmir_qrtm_v2_core();
cfg  = core.default_cfg('synth_10m');

mname = 'S5_FD_GSLS_NoInvCrime'; seed = 20261605; snr_db = 3.4;
q_desc = 'independent_8th_order_timedomain_GSLS_FD_dipping_chimney';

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
xr_lo = repmat(min(xr), 1, ns); xr_hi = repmat(max(xr), 1, ns);

z1 = 235.0 - 0.06*(Xfull - 800.0);
z2 = 615.0 + 0.24*(Xfull - 800.0) - 25.0 * exp(-((Xfull - 760.0)/280.0).^2);
z3 = 755.0 + 0.18*(Xfull - 800.0) - 20.0 * exp(-((Xfull - 780.0)/300.0).^2);
z4 = 890.0 - 0.12*(Xfull - 800.0);
v_true = 1820.0*ones(P.nz,P.nx); v_true(Zfull>=z1)=2180; v_true(Zfull>=z2)=2620; v_true(Zfull>=z3)=3000; v_true(Zfull>=z4)=3380;
v_mig = core.smooth2d(v_true, 2.5);

invQ_cont = (1/85)*ones(P.nz, P.nx); invQ_cont(Zfull < 80) = 0.0;
invQ_cont = invQ_cont + (1/15 - 1/85) * exp(-(((Xfull - 800)/210).^2 + ((Zfull - 410)/135).^2).^1.5);
Q_levels = [15, 18, 22, 28, 36, 48, 64, 85, Inf];
Q_true = inf(P.nz, P.nx);
for idx_q = 1:numel(Q_true)
    if Zfull(idx_q) >= 80
        [~, ib] = min(abs(1./Q_levels(1:end-1) - invQ_cont(idx_q)));
        Q_true(idx_q) = Q_levels(ib);
    end
end
Q_mig_base = Q_true;
W_targ = {[600 1000], [560 950]}; W_flank = {[200 480], [560 950]};
iz_w = find(z_in >= 560 & z_in <= 950); ix_w = find(x_in >= 180 & x_in <= 1420);
w_deep_mask = (Zin(:) >= 560 & Zin(:) <= 950) & (Xin(:) >= 180 & Xin(:) <= 1420);
ovb_z = find(z_in >= 180 & z_in <= 520); ovb_x = find(x_in >= 180 & x_in <= 1420);

ms = [0.5, 0.7, 1.0, 1.4, 2.0]; nm = numel(ms); m1_idx = 3;
freqs = 4.0:1.0:37.0; nf = numel(freqs); fref = 25.0; fpeak = 22.0; sig = cfg.sig;
s70 = gain_s(70); s20 = gain_s(20); s15 = gain_s(15);

% Reuse exact deterministic noise-free 49-shot GSLS FD gathers (identical model geometry) or compute if missing
fd_cache_r1 = 'D:\tmp_uqrtm_xmir_qrtm_20261126\s5_fd_gsls_gathers.mat';
scratch_dir = 'D:\tmp_uqrtm_xmir_qrtm_v2_20261126';
if ~isfolder(scratch_dir), mkdir(scratch_dir); end
fd_cache = fullfile(scratch_dir, 's5_fd_gsls_gathers.mat');
if isfile(fd_cache)
    S_fd = load(fd_cache);
elseif isfile(fd_cache_r1)
    S_fd = load(fd_cache_r1);
else
    t_fd = tic;
    opt.dx = P.dx; opt.dt = 0.001; opt.nt = 1500; opt.fref = fref; opt.npml = P.npml;
    opt.rec = [P.izs * ones(nr, 1), P.ixr(:)];
    t_vec = (0:opt.nt-1)' * opt.dt; t0 = 0.08; tau_r = pi * fpeak * (t_vec - t0);
    q_rik = (1 - 2*tau_r.^2) .* exp(-tau_r.^2);
    nfft = 2000; df_fd = 1/(nfft*opt.dt); Q_fft = fft(q_rik, nfft);
    idx_f_vec = round(freqs / df_fd) + 1; sh_fac = exp(1i * 2 * pi * freqs(:) * t0);
    v_src0 = v_mig(P.izs, P.ixs(round(ns/2)));
    W_src_vec = (1i * 2*pi*freqs(:) .* Q_fft(idx_f_vec) .* sh_fac) / (v_src0^2);
    M_el = struct('v', v_true, 'rho', ones(P.nz,P.nx), 'Q', inf(P.nz,P.nx));
    M_bg = struct('v', v_mig,  'rho', ones(P.nz,P.nx), 'Q', inf(P.nz,P.nx));
    M_vi = struct('v', v_true, 'rho', ones(P.nz,P.nx), 'Q', Q_true);
    D_el_all = zeros(nr, ns, nf, 'single'); D_vi_all = D_el_all;
    for k = 1:ns
        opt.src = [P.izs, P.ixs(k)];
        r_bg = fd2d_visco(M_bg, q_rik, opt);
        F_el = fft(fd2d_visco(M_el, q_rik, opt) - r_bg, nfft, 1);
        F_vi = fft(fd2d_visco(M_vi, q_rik, opt) - r_bg, nfft, 1);
        for jf = 1:nf
            D_el_all(:,k,jf) = single(F_el(idx_f_vec(jf),:).' * sh_fac(jf));
            D_vi_all(:,k,jf) = single(F_vi(idx_f_vec(jf),:).' * sh_fac(jf));
        end
    end
    time_fd_gen = toc(t_fd);
    save(fd_cache, 'D_el_all', 'D_vi_all', 'W_src_vec', 'time_fd_gen', '-v7.3');
    S_fd = struct('D_el_all', D_el_all, 'D_vi_all', D_vi_all, 'W_src_vec', W_src_vec, 'time_fd_gen', time_fd_gen);
end
D_el_all = S_fd.D_el_all; D_vi_all = S_fd.D_vi_all; W_src_vec = S_fd.W_src_vec; time_fd_gen = S_fd.time_fd_gen;

corr_sig = 5.0; rc = ceil(3*corr_sig); g_nc = exp(-0.5*((-rc:rc)'/corr_sig).^2); g_nc = g_nc / sqrt(sum(g_nc.^2));
[~, jf22] = min(abs(freqs - 22.0)); Dcal = double(D_vi_all(:,:,jf22));
sig_n = sqrt(mean(abs(Dcal(:)).^2)) * 10^(-snr_db/20);

rng(seed + 1,   'twister'); EPS_B1   = 2*(rand(nr, ns) > 0.5) - 1;
rng(seed + 300, 'twister'); sgn_B300 = 2*(rand(1, ns)  > 0.5) - 1;
rng(seed,       'twister');
N_f_all = zeros(nr, ns, nf, 'single');
for jf = 1:nf
    N_f_all(:,:,jf) = single(conv2(g_nc, 1, sig_n*(1/sqrt(2))*(randn(nr,ns)+1i*randn(nr,ns)), 'same'));
end

s_mig = 1.0 ./ v_mig; eps_q = 0.5;
F_T = zeros(P.nz, P.nx, ns, 'single'); F_ts = F_T;
for k = 1:ns
    F_T(:,:,k)  = single(core.eikonal_factored(s_mig, P.dx, P.izs, P.ixs(k), 6));
    F_ts(:,:,k) = single((eikonal_fs(s_mig.*(1+eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k)) - ...
                          eikonal_fs(s_mig.*(1-eps_q./Q_mig_base), P.dx, P.izs, P.ixs(k))) / (2*eps_q));
end

%% PHASE 2: Acoustic RTM Wavefields (1 LU / freq)
t_ac = tic;
Cs_sig_all = zeros(nin, ns, nf, 'single'); Cs_nu_all = Cs_sig_all; Cs_b1_all = Cs_sig_all;
I_ref = zeros(nin, 1); I_R0_tot = zeros(nin, 1);
for jf = 1:nf
    f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc, 1:ns)) = -W_src / P.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src); Us_c = conj(U_bg(lin,:)) * w^2; clear U_bg
    D_el = double(D_el_all(:,:,jf)); D_vi = double(D_vi_all(:,:,jf)); N_f = double(N_f_all(:,:,jf));
    b_el=zeros(N,ns); b_el(irec,:)=D_el; V_el=core.solve_helm_adj(Lm,Um,Pm,Qm,Rm,b_el,P.dx);
    b_vi=zeros(N,ns); b_vi(irec,:)=D_vi; V_vi=core.solve_helm_adj(Lm,Um,Pm,Qm,Rm,b_vi,P.dx);
    b_nu=zeros(N,ns); b_nu(irec,:)=N_f;  V_nu=core.solve_helm_adj(Lm,Um,Pm,Qm,Rm,b_nu,P.dx);
    b_b1=zeros(N,ns); b_b1(irec,:)=(D_vi+N_f).*EPS_B1; V_b1=core.solve_helm_adj(Lm,Um,Pm,Qm,Rm,b_b1,P.dx);
    clear Lm Um Pm Qm Rm
    I_ref = I_ref + real(sum(Us_c.*V_el(lin,:),2));
    cs = Us_c.*V_vi(lin,:); cn = Us_c.*V_nu(lin,:); cb = Us_c.*V_b1(lin,:);
    Cs_sig_all(:,:,jf)=single(cs); Cs_nu_all(:,:,jf)=single(cn); Cs_b1_all(:,:,jf)=single(cb);
    I_R0_tot = I_R0_tot + real(sum(cs+cn, 2));
end
time_ac = toc(t_ac);

R0_2d = core.prep_image(I_R0_tot, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[phi_eff, c_st] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
[w_str, TS_str, xm_str] = core.build_dsa_str(Xin(:), Zin(:), P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
[w_bent, TS_bent, db]   = core.build_dsa_bent_v2(v_mig, P, P.z(P.izs), P.z(P.izs), xs, xr_lo, xr_hi, phi_eff, c_st, F_T, F_ts, cfg);

wd_mat = repmat(w_deep_mask, 1, ns); act_wd = wd_mat & ((w_str>0.1)|(w_bent>0.1)) & (~db.turned);
xmir_stats = struct('W_deep_med_dxmir_m', median(abs(double(db.xmir(act_wd))-double(xm_str(act_wd)))), ...
    'W_deep_p90_dxmir_m', prctile(abs(double(db.xmir(act_wd))-double(xm_str(act_wd))),90), ...
    'W_deep_gate_flip_pct', mean((w_str(wd_mat)>0.5)~=(w_bent(wd_mat)>0.5))*100, ...
    'W_deep_med_dts_ms', median(abs(double(TS_bent(act_wd))-double(TS_str(act_wd))))*1e3, ...
    'W_deep_p90_dts_ms', prctile(abs(double(TS_bent(act_wd))-double(TS_str(act_wd))),90)*1e3, ...
    'W_deep_turned_pct', mean(db.turned(wd_mat))*100);
dip_stats = struct('med_abs_phi_deg', median(abs(rad2deg(phi_eff(w_deep_mask)))), ...
                   'p90_abs_phi_deg', prctile(abs(rad2deg(phi_eff(w_deep_mask))),90), 'med_coh', median(c_st(w_deep_mask)));

I_str_t = zeros(nin,nf,'single'); I_str_f1 = I_str_t; I_str_f3 = I_str_t;
I_bnt_s = I_str_t; I_bnt_n = I_str_t; I_bnt_t = I_str_t; I_bnt_f1 = I_str_t; I_bnt_f3 = I_str_t;
w_str_d = double(w_str); w_bnt_d = double(w_bent);
for jf = 1:nf
    cs = double(Cs_sig_all(:,:,jf)); cn = double(Cs_nu_all(:,:,jf)); ct = cs+cn; cb = double(Cs_b1_all(:,:,jf));
    I_str_t(:,jf)=single(real(sum(w_str_d.*ct,2))); I_str_f1(:,jf)=single(real(sum(w_str_d.*cb,2))); I_str_f3(:,jf)=single(real(sum((w_str_d.*ct).*sgn_B300,2)));
    I_bnt_s(:,jf)=single(real(sum(w_bnt_d.*cs,2))); I_bnt_n(:,jf)=single(real(sum(w_bnt_d.*cn,2)));
    I_bnt_t(:,jf)=single(real(sum(w_bnt_d.*ct,2))); I_bnt_f1(:,jf)=single(real(sum(w_bnt_d.*cb,2))); I_bnt_f3(:,jf)=single(real(sum((w_bnt_d.*ct).*sgn_B300,2)));
end
clear Cs_b1_all

n_eff_str = median(sum(w_str_d(w_deep_mask,:),2).^2 ./ max(sum(w_str_d(w_deep_mask,:).^2,2), 1e-12));
n_eff_bnt = median(sum(w_bnt_d(w_deep_mask,:),2).^2 ./ max(sum(w_bnt_d(w_deep_mask,:).^2,2), 1e-12));
iv_str_b1 = core.band_inv_snr(I_str_t, I_str_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_str_b3 = core.band_inv_snr(I_str_t, I_str_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[iv_str_eb, ~, ~] = core.est_eb_v2(iv_str_b1, iv_str_b3, n_eff_str, cfg.eb_eps_min);

iv_bnt_b1 = core.band_inv_snr(I_bnt_t, I_bnt_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv_bnt_b3 = core.band_inv_snr(I_bnt_t, I_bnt_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[iv_bnt_eb, ~, iv_bnt_deb] = core.est_eb_v2(iv_bnt_b1, iv_bnt_b3, n_eff_bnt, cfg.eb_eps_min);
iv_tr_bnt = core.true_inv_snr(I_bnt_s, I_bnt_n, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
fa = (freqs>=10 & freqs<=35);
l2e = @(e, t) median(arrayfun(@(j) median(log2(max(double(e(w_deep_mask,j)),1e-6)./max(double(t(w_deep_mask,j)),1e-6))), find(fa)));
noise_acc = struct('n_eff_bnt', n_eff_bnt, 'DSA_B1_log2err', l2e(iv_bnt_b1, iv_tr_bnt), ...
                   'DSA_B300_raw_log2err', l2e(iv_bnt_b3, iv_tr_bnt), ...
                   'DSA_B300_deb_log2err', l2e(iv_bnt_deb, iv_tr_bnt), 'DSA_EBv2_log2err', l2e(iv_bnt_eb, iv_tr_bnt));

%% PHASE 3: Evaluate ALL 18 Methods
mnames = { ...
    'RAW_R0', 'DSA_Str_R0', 'DSA_Bent_v2_R0', ...
    'WE_Q_Adj', 'WE_Q_DispOnly', 'DSA_WE_DispOnly', ...
    'WE_QRTM_Unreg', 'WE_QRTM_ZhuLP', ...
    'WE_QRTM_Reg20', 'DSA_WE_QRTM_Reg20', 'WE_QRTM_Reg15', 'DSA_WE_QRTM_Reg15', ...
    'DSA_WE_QRTM_W1b', ...
    'DSA_Str_IQ70_25', 'DSA_Str_UQW1b_25', ...
    'DSA_Bent_v2_W1b_25', 'DSA_Bent_v2_UQW1b_25', 'WE_Disp_UQW1b_25'};
r0_list = {'RAW_R0', 'DSA_Str_R0', 'DSA_Bent_v2_R0'};
IS = struct(); IN = struct(); IS_nf0 = struct();
for k = 1:numel(mnames)
    nc = 1 + (nm - 1) * ~ismember(mnames{k}, r0_list);
    IS.(mnames{k}) = zeros(nin, nc); IN.(mnames{k}) = zeros(nin, nc); IS_nf0.(mnames{k}) = zeros(nin, 1);
end

t_uq = tic;
xmax = 1.05 * max(max(double(TS_str(:))), max(double(TS_bent(:)))) / min(ms);
xg = linspace(0, xmax, 1201); dxg = xg(2);
TS_str_d = double(TS_str); TS_bent_d = double(TS_bent);
for jf = 1:nf
    f = freqs(jf); Cs_s = double(Cs_sig_all(:,:,jf)); Cs_n = double(Cs_nu_all(:,:,jf));
    T0_25 = uq_tab(f, xg, 0, fref); T1_25 = uq_tab(f, xg, sig, fref);
    IS.RAW_R0         = IS.RAW_R0         + real(sum(Cs_s, 2));          IN.RAW_R0         = IN.RAW_R0         + real(sum(Cs_n, 2));
    IS.DSA_Str_R0     = IS.DSA_Str_R0     + real(sum(w_str_d .* Cs_s, 2)); IN.DSA_Str_R0     = IN.DSA_Str_R0     + real(sum(w_str_d .* Cs_n, 2));
    IS.DSA_Bent_v2_R0 = IS.DSA_Bent_v2_R0 + real(sum(w_bnt_d .* Cs_s, 2)); IN.DSA_Bent_v2_R0 = IN.DSA_Bent_v2_R0 + real(sum(w_bnt_d .* Cs_n, 2));
    ivs = double(iv_str_eb(:, jf)); ivb = double(iv_bnt_eb(:, jf));
    for im = 1:nm
        u = (TS_str_d/ms(im))/dxg; i0=min(floor(u),numel(xg)-2); ww=u-i0; i0=i0+1; it=@(tb) tb(i0).*(1-ww)+tb(i0+1).*ww;
        A0=it(T0_25.A); C0=it(T0_25.C); P0=it(T0_25.P); A1=it(T1_25.A); C1=it(T1_25.C); P1=it(T1_25.P);
        Hiq_s=(A0+s70*P0.*C0)./(1+s70*C0); Huq_s=(A1+s70*P1.*C1+P1.*ivs)./(1+s70*C1+ivs);
        IS.DSA_Str_IQ70_25(:,im)=IS.DSA_Str_IQ70_25(:,im)+real(sum((w_str_d.*Hiq_s).*Cs_s,2));
        IN.DSA_Str_IQ70_25(:,im)=IN.DSA_Str_IQ70_25(:,im)+real(sum((w_str_d.*Hiq_s).*Cs_n,2));
        IS.DSA_Str_UQW1b_25(:,im)=IS.DSA_Str_UQW1b_25(:,im)+real(sum((w_str_d.*Huq_s).*Cs_s,2));
        IN.DSA_Str_UQW1b_25(:,im)=IN.DSA_Str_UQW1b_25(:,im)+real(sum((w_str_d.*Huq_s).*Cs_n,2));
        if im==m1_idx, Huq_s0=(A1+s70*P1.*C1)./(1+s70*C1); IS_nf0.DSA_Str_UQW1b_25=IS_nf0.DSA_Str_UQW1b_25+real(sum((w_str_d.*Huq_s0).*Cs_s,2)); end

        u = (TS_bent_d/ms(im))/dxg; i0=min(floor(u),numel(xg)-2); ww=u-i0; i0=i0+1; it=@(tb) tb(i0).*(1-ww)+tb(i0+1).*ww;
        A0=it(T0_25.A); C0=it(T0_25.C); P0=it(T0_25.P); A1=it(T1_25.A); C1=it(T1_25.C); P1=it(T1_25.P);
        Hw1_b=(A0+s70*P0.*C0+P0.*ivb)./(1+s70*C0+ivb); Huq_b=(A1+s70*P1.*C1+P1.*ivb)./(1+s70*C1+ivb);
        IS.DSA_Bent_v2_W1b_25(:,im)=IS.DSA_Bent_v2_W1b_25(:,im)+real(sum((w_bnt_d.*Hw1_b).*Cs_s,2));
        IN.DSA_Bent_v2_W1b_25(:,im)=IN.DSA_Bent_v2_W1b_25(:,im)+real(sum((w_bnt_d.*Hw1_b).*Cs_n,2));
        IS.DSA_Bent_v2_UQW1b_25(:,im)=IS.DSA_Bent_v2_UQW1b_25(:,im)+real(sum((w_bnt_d.*Huq_b).*Cs_s,2));
        IN.DSA_Bent_v2_UQW1b_25(:,im)=IN.DSA_Bent_v2_UQW1b_25(:,im)+real(sum((w_bnt_d.*Huq_b).*Cs_n,2));
        if im==m1_idx
            Hw1_b0=(A0+s70*P0.*C0)./(1+s70*C0); Huq_b0=(A1+s70*P1.*C1)./(1+s70*C1);
            IS_nf0.DSA_Bent_v2_W1b_25=IS_nf0.DSA_Bent_v2_W1b_25+real(sum((w_bnt_d.*Hw1_b0).*Cs_s,2));
            IS_nf0.DSA_Bent_v2_UQW1b_25=IS_nf0.DSA_Bent_v2_UQW1b_25+real(sum((w_bnt_d.*Huq_b0).*Cs_s,2));
        end
    end
end
clear Cs_sig_all Cs_nu_all
time_uq = toc(t_uq);

[xs_sort, ord_xs] = sort(xs(:));
q_rec = interp1(xs_sort, 1:ns, min(max(double(db.xmir), xs_sort(1)), xs_sort(end)));
k0_rec = min(floor(q_rec), ns-1); ww_rec = q_rec - k0_rec; row_v = repmat((1:nin)', 1, ns);
idx_r0 = sub2ind([nin ns], row_v, ord_xs(k0_rec)); idx_r1 = sub2ind([nin ns], row_v, ord_xs(k0_rec+1));
w_lp_vec = core.cos_taper(28.0 - freqs, 0.0, 10.0); xg_we = linspace(0, 0.35, 1401); dxg_we = xg_we(2);

t_we = tic; we_lu_counts = struct('WE_Q_Adj',0,'WE_Q_DispOnly',0,'WE_QRTM_Unreg',0,'WE_QRTM_ZhuLP_extra',0);
for im = 1:nm
    Q_est = ms(im) * Q_mig_base; t_m = tic;
    I_wed_t = zeros(nin,nf,'single'); I_wed_f1 = I_wed_t; I_wed_f3 = I_wed_t;
    Cs_ds_all = zeros(nin,ns,nf,'single'); Cs_dn_all = Cs_ds_all;
    Cs_cs_all = zeros(nin,ns,nf,'single'); Cs_cn_all = Cs_cs_all; bWE2_all = Cs_cs_all;
    for jf = 1:nf
        f = freqs(jf); w = 2*pi*f; W_src = W_src_vec(jf);
        b_src = zeros(N,ns); b_src(sub2ind([N ns],isrc,1:ns))=-W_src/P.dx^2;
        D_vi = double(D_vi_all(:,:,jf)); N_f = double(N_f_all(:,:,jf));
        b_vi = zeros(N,ns); b_vi(irec,:)=D_vi; b_nu = zeros(N,ns); b_nu(irec,:)=N_f;
        b_b1 = zeros(N,ns); b_b1(irec,:)=(D_vi+N_f).*EPS_B1;

        vc_d = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'disp', 0.0);
        [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_d, v_mig, f, P)); we_lu_counts.WE_Q_DispOnly = we_lu_counts.WE_Q_DispOnly+1;
        Us_d_in = core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd,b_src); Us_d_in = Us_d_in(lin,:); Us_d = conj(Us_d_in)*w^2;
        Vd_s = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd,b_vi,P.dx); Vd_n = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd,b_nu,P.dx);
        Vd_b1 = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd,b_b1,P.dx); clear Ld Ud Pd Qd Rd
        cds = Us_d.*Vd_s(lin,:); cdn = Us_d.*Vd_n(lin,:); cdb = Us_d.*Vd_b1(lin,:); clear Us_d Vd_s Vd_n Vd_b1
        IS.WE_Q_DispOnly(:,im)=IS.WE_Q_DispOnly(:,im)+real(sum(cds,2)); IN.WE_Q_DispOnly(:,im)=IN.WE_Q_DispOnly(:,im)+real(sum(cdn,2));
        IS.DSA_WE_DispOnly(:,im)=IS.DSA_WE_DispOnly(:,im)+real(sum(w_bnt_d.*cds,2)); IN.DSA_WE_DispOnly(:,im)=IN.DSA_WE_DispOnly(:,im)+real(sum(w_bnt_d.*cdn,2));
        cdt_b = w_bnt_d.*(cds+cdn);
        I_wed_t(:,jf)=single(real(sum(cdt_b,2))); I_wed_f1(:,jf)=single(real(sum(w_bnt_d.*cdb,2))); I_wed_f3(:,jf)=single(real(sum(cdt_b.*sgn_B300,2))); clear cdt_b cdb
        Cs_ds_all(:,:,jf)=single(cds); Cs_dn_all(:,:,jf)=single(cdn);

        vc_a = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'att', 1.0);
        [La,Ua,Pa,Qa,Ra] = lu(core.helm_op_visco(vc_a, v_mig, f, P)); we_lu_counts.WE_Q_Adj = we_lu_counts.WE_Q_Adj+1;
        Us_a_in = core.solve_helm_shot(La,Ua,Pa,Qa,Ra,b_src); Us_a_in = Us_a_in(lin,:); Us_a = conj(Us_a_in)*w^2;
        Va_s = core.solve_helm_adj(La,Ua,Pa,Qa,Ra,b_vi,P.dx); Va_n = core.solve_helm_adj(La,Ua,Pa,Qa,Ra,b_nu,P.dx); clear La Ua Pa Qa Ra
        IS.WE_Q_Adj(:,im)=IS.WE_Q_Adj(:,im)+real(sum(Us_a.*Va_s(lin,:),2)); IN.WE_Q_Adj(:,im)=IN.WE_Q_Adj(:,im)+real(sum(Us_a.*Va_n(lin,:),2)); clear Us_a Va_s Va_n

        b_S = zeros(nin,ns);
        for ks = 1:ns
            pa = movmean(movmean(reshape(abs(Us_a_in(:,ks)).^2,P.nzi,P.nxi),3,1),3,2);
            pd = movmean(movmean(reshape(abs(Us_d_in(:,ks)).^2,P.nzi,P.nxi),3,1),3,2);
            b_S(:,ks) = min(max(sqrt(pa(:)./max(pd(:),1e-30)),1e-4),1.0);
        end
        clear Us_a_in Us_d_in
        b_R = (1-ww_rec).*b_S(idx_r0) + ww_rec.*b_S(idx_r1);
        b_WE2 = min(max(b_S.*b_R, 1e-5), 1.0); bWE2_all(:,:,jf) = single(b_WE2);

        vc_c = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'comp', 1.0);
        [Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_c, v_mig, f, P)); we_lu_counts.WE_QRTM_Unreg = we_lu_counts.WE_QRTM_Unreg+1;
        Us_c = conj(core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc,b_src)); Us_c = Us_c(lin,:)*w^2;
        Vc_s = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc,b_vi,P.dx); Vc_n = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc,b_nu,P.dx); clear Lc Uc Pc Qc Rc
        ccs = Us_c.*Vc_s(lin,:); ccn = Us_c.*Vc_n(lin,:); clear Us_c Vc_s Vc_n
        Cs_cs_all(:,:,jf)=single(ccs); Cs_cn_all(:,:,jf)=single(ccn);
        IS.WE_QRTM_Unreg(:,im)=IS.WE_QRTM_Unreg(:,im)+real(sum(ccs,2)); IN.WE_QRTM_Unreg(:,im)=IN.WE_QRTM_Unreg(:,im)+real(sum(ccn,2));

        wl = w_lp_vec(jf);
        if wl >= 1-1e-9
            IS.WE_QRTM_ZhuLP(:,im)=IS.WE_QRTM_ZhuLP(:,im)+real(sum(ccs,2)); IN.WE_QRTM_ZhuLP(:,im)=IN.WE_QRTM_ZhuLP(:,im)+real(sum(ccn,2));
        elseif wl <= 1e-9
            IS.WE_QRTM_ZhuLP(:,im)=IS.WE_QRTM_ZhuLP(:,im)+real(sum(cds,2)); IN.WE_QRTM_ZhuLP(:,im)=IN.WE_QRTM_ZhuLP(:,im)+real(sum(cdn,2));
        else
            vc_z = core.make_visco_vel(v_mig, Q_est, f, fref, P.npml, 'comp', wl);
            [Lz,Uz,Pz,Qz,Rz] = lu(core.helm_op_visco(vc_z, v_mig, f, P)); we_lu_counts.WE_QRTM_ZhuLP_extra = we_lu_counts.WE_QRTM_ZhuLP_extra+1;
            Us_z = conj(core.solve_helm_shot(Lz,Uz,Pz,Qz,Rz,b_src)); Us_z = Us_z(lin,:)*w^2;
            Vz_s = core.solve_helm_adj(Lz,Uz,Pz,Qz,Rz,b_vi,P.dx); Vz_n = core.solve_helm_adj(Lz,Uz,Pz,Qz,Rz,b_nu,P.dx); clear Lz Uz Pz Qz Rz
            IS.WE_QRTM_ZhuLP(:,im)=IS.WE_QRTM_ZhuLP(:,im)+real(sum(Us_z.*Vz_s(lin,:),2)); IN.WE_QRTM_ZhuLP(:,im)=IN.WE_QRTM_ZhuLP(:,im)+real(sum(Us_z.*Vz_n(lin,:),2)); clear Us_z Vz_s Vz_n
        end

        b2 = b_WE2.^2;
        ws20 = b2./(b2+s20); c20s=ws20.*ccs+(1-ws20).*cds; c20n=ws20.*ccn+(1-ws20).*cdn;
        IS.WE_QRTM_Reg20(:,im)=IS.WE_QRTM_Reg20(:,im)+real(sum(c20s,2)); IN.WE_QRTM_Reg20(:,im)=IN.WE_QRTM_Reg20(:,im)+real(sum(c20n,2));
        IS.DSA_WE_QRTM_Reg20(:,im)=IS.DSA_WE_QRTM_Reg20(:,im)+real(sum(w_bnt_d.*c20s,2)); IN.DSA_WE_QRTM_Reg20(:,im)=IN.DSA_WE_QRTM_Reg20(:,im)+real(sum(w_bnt_d.*c20n,2));

        ws15 = b2./(b2+s15); c15s=ws15.*ccs+(1-ws15).*cds; c15n=ws15.*ccn+(1-ws15).*cdn;
        IS.WE_QRTM_Reg15(:,im)=IS.WE_QRTM_Reg15(:,im)+real(sum(c15s,2)); IN.WE_QRTM_Reg15(:,im)=IN.WE_QRTM_Reg15(:,im)+real(sum(c15n,2));
        IS.DSA_WE_QRTM_Reg15(:,im)=IS.DSA_WE_QRTM_Reg15(:,im)+real(sum(w_bnt_d.*c15s,2)); IN.DSA_WE_QRTM_Reg15(:,im)=IN.DSA_WE_QRTM_Reg15(:,im)+real(sum(w_bnt_d.*c15n,2));
    end
    iv_wed_b1 = core.band_inv_snr(I_wed_t, I_wed_f1, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv_wed_b3 = core.band_inv_snr(I_wed_t, I_wed_f3, freqs, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [iv_wed_eb, ~, ~] = core.est_eb_v2(iv_wed_b1, iv_wed_b3, n_eff_bnt, cfg.eb_eps_min);
    for jf = 1:nf
        f = freqs(jf); cds=double(Cs_ds_all(:,:,jf)); cdn=double(Cs_dn_all(:,:,jf));
        ccs=double(Cs_cs_all(:,:,jf)); ccn=double(Cs_cn_all(:,:,jf));
        b_WE2=double(bWE2_all(:,:,jf)); b2=b_WE2.^2; iv_w=double(iv_wed_eb(:,jf));
        ws_w1b = b2./(b2+s70+b2.*iv_w);
        IS.DSA_WE_QRTM_W1b(:,im)=IS.DSA_WE_QRTM_W1b(:,im)+real(sum(w_bnt_d.*(ws_w1b.*ccs+(1-ws_w1b).*cds),2));
        IN.DSA_WE_QRTM_W1b(:,im)=IN.DSA_WE_QRTM_W1b(:,im)+real(sum(w_bnt_d.*(ws_w1b.*ccn+(1-ws_w1b).*cdn),2));
        ts_we = min(max(-log(b_WE2)/(pi*f),0), xg_we(end)-1e-6); T1_amp = uq_tab(f, xg_we, sig, f);
        u = ts_we/dxg_we; i0=min(floor(u),numel(xg_we)-2); ww=u-i0; i0=i0+1;
        A1a=T1_amp.A(i0).*(1-ww)+T1_amp.A(i0+1).*ww; C1a=T1_amp.C(i0).*(1-ww)+T1_amp.C(i0+1).*ww;
        H_hyb=(A1a+s70*C1a+iv_w)./(1+s70*C1a+iv_w);
        IS.WE_Disp_UQW1b_25(:,im)=IS.WE_Disp_UQW1b_25(:,im)+real(sum((w_bnt_d.*H_hyb).*cds,2));
        IN.WE_Disp_UQW1b_25(:,im)=IN.WE_Disp_UQW1b_25(:,im)+real(sum((w_bnt_d.*H_hyb).*cdn,2));
        if im==m1_idx
            H_hyb0=(A1a+s70*C1a)./(1+s70*C1a); IS_nf0.WE_Disp_UQW1b_25=IS_nf0.WE_Disp_UQW1b_25+real(sum((w_bnt_d.*H_hyb0).*cds,2));
            ws_r0=b2./(b2+s70); IS_nf0.DSA_WE_QRTM_W1b=IS_nf0.DSA_WE_QRTM_W1b+real(sum(w_bnt_d.*(ws_r0.*ccs+(1-ws_r0).*cds),2));
        end
    end
    clear Cs_ds_all Cs_dn_all Cs_cs_all Cs_cn_all bWE2_all
    fprintf('  [S5-v2 WE-QRTM m=%.2f (%d/%d)] done in %.1fs\n', ms(im), im, nm, toc(t_m));
end
time_we = toc(t_we);

ref_2d = core.prep_image(I_ref, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
ref_hf = core.highpass_kz(ref_2d, P.dx, 10.0);
rms_w = @(A, W) sqrt(mean(A(z_in>=W{2}(1)&z_in<=W{2}(2), x_in>=W{1}(1)&x_in<=W{1}(2)).^2, 'all'));
ref_rcf = log10(rms_w(ref_2d, W_targ) / max(rms_w(ref_2d, W_flank), 1e-30));

out = struct('model', mname, 'q_err_desc', q_desc, 'seed', seed, 'snr_db', snr_db, 'm', ms, ...
             'dip_stats', dip_stats, 'xmir_stats', xmir_stats, 'noise_acc', noise_acc, ...
             'compute_cost', struct('time_fd_gsls_gen_s', time_fd_gen, 'acoustic_LU_total', nf, ...
                 'we_qrtm_LU_per_m', nf, 'we_qrtm_LU_total_all_m', nf * nm, 'we_lu_counts', we_lu_counts, ...
                 'time_acoustic_mig_s', time_ac, 'time_uq_eval_s', time_uq, 'time_we_qrtm_all_s', time_we), ...
             'NoiseFree_m1', struct(), 'W_deep', struct(), 'elapsed_s', 0);

for k = 1:numel(mnames)
    key = mnames{k}; Sm = IS.(key); Nm = IN.(key); nc = size(Sm, 2); c_m1 = min(m1_idx, nc);
    if ismember(key, {'DSA_Str_UQW1b_25','DSA_Bent_v2_W1b_25','DSA_Bent_v2_UQW1b_25','WE_Disp_UQW1b_25','DSA_WE_QRTM_W1b'})
        S_m1 = core.prep_image(IS_nf0.(key), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    else
        S_m1 = core.prep_image(Sm(:, c_m1), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    end
    S_m1_hf = core.highpass_kz(S_m1, P.dx, 10.0);
    out.NoiseFree_m1.(key) = struct('E1', core.score_e1(S_m1, ref_2d, iz_w, ix_w), ...
        'E1_HF', core.score_e1(S_m1_hf, ref_hf, iz_w, ix_w), ...
        'E_amp', abs(log10(rms_w(S_m1, W_targ)/max(rms_w(S_m1, W_flank),1e-30)) - ref_rcf));
    e1 = zeros(1, nc); e1h = e1; eamp = e1; snr = e1; smf = e1;
    for c = 1:nc
        S2 = core.prep_image(Sm(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        N2 = core.prep_image(Nm(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        T2 = S2 + N2; Th = core.highpass_kz(T2, P.dx, 10.0);
        e1(c)   = core.score_e1(T2, ref_2d, iz_w, ix_w);
        e1h(c)  = core.score_e1(Th, ref_hf, iz_w, ix_w);
        snr(c)  = 10*log10(sum(S2(iz_w,ix_w).^2,'all')/max(sum(N2(iz_w,ix_w).^2,'all'),1e-30));
        eamp(c) = abs(log10(rms_w(T2, W_targ)/max(rms_w(T2, W_flank),1e-30)) - ref_rcf);
        smf(c)  = core.steep_smile_frac(T2(ovb_z, ovb_x), P.dx, 35.0, 4.0, 35.0);
    end
    out.W_deep.(key) = struct('E1', e1, 'E1_mean', mean(e1), 'E1_HF', e1h, 'E1_HF_mean', mean(e1h), ...
                              'E_amp', eamp, 'E_amp_mean', mean(eamp), ...
                              'SNR_img_dB', snr, 'SNR_img_dB_mean', mean(snr), ...
                              'Smile_Frac', smf, 'Smile_Frac_mean', mean(smf));
    fprintf('  %-20s | NF(m=1): E1=%.4f Ea=%.3f | Noisy: E1=%.4f (m0.5=%.3f m1=%.3f) Ea=%.3f SNR=%+5.2fdB\n', ...
        key, out.NoiseFree_m1.(key).E1, out.NoiseFree_m1.(key).E_amp, mean(e1), e1(1), e1(c_m1), mean(eamp), mean(snr));
end
out.elapsed_s = toc(t_all);
fid = fopen(fn_out, 'w'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('Saved %s (total %.1fs)\n', fn_out, out.elapsed_s);
end
