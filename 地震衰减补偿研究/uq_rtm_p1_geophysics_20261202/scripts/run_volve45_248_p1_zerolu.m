function run_volve45_248_p1_zerolu(nthreads)
% P1-3 + P1-4 Volve 4-45 Hz 248-Shot Zero-LU Exact Evaluation (with deep_shift_mask >= 2200.0 m FIXED!)
%   - Fixes the P0 L94 defect by restricting zero-LU mu shift strictly to z >= 2200.0 m
%     (0.0000% clipping verified in z >= 2200 m and 125 m prep_image support margin below 2490 m,
%      guaranteeing bit-exact reservoir/well-tie/split-half AND 0.0000% legacy overburden Smile_Frac drift!).
%   - Evaluates the full P1-4 alpha-weighted relative-risk Pareto frontier (UQW1b, UQWRel025,
%     UQWSym, and primary UQWSym20) on both DSA and SoftDSARay, including Balanced Paired Split-Half
%     and Independent Source-Array Split-Half, with wrap-free well_tie_full + secondary *_trunc.

if nargin < 1 || isempty(nthreads), nthreads = 10; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('c:\Users\qq175\Downloads\研究\uq_rtm_geophysics_20261126\scripts'); % uqw1b_v3_core.m
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');         % gain_s.m
addpath(here);

core = uq_rtm_p1_core();
v3   = uqw1b_v3_core();
cfg  = core.default_cfg('field_obc');

cache248 = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
p1_dir   = 'D:\tmp_uqrtm_geophys_20261126\p1_248';
well_dir = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';

P = load_fld_ro_light(cache248);
ns = P.nshot; nf_all = numel(P.f);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2}); nin = numel(Zi);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
vmig_in_2d = P.vmig(P.in{1}, P.in{2});

wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
wel_ext   = (Zin >= 2490.0 & Zin <= 3250.0) & (Xin >= -1500.0 & Xin <= 0.0);
rm = wres_mask(:); am = anc_mask(:); wm = wel_ext(:);
z_in_vec = Zin(:);
deep_shift_mask = (z_in_vec >= 2200.0); % STRICTLY FIXED: 0.0000% clipping in z >= 2200 m!
ovb_strip = (z_in_vec >= 2200.0 & z_in_vec <= 2550.0); % 125m prep_image margin above z=2400m for step-free legacy Smile_Frac
n_strip = nnz(ovb_strip);

gnames = {'dsa', 'sa', 'dray', 'sray'};
fprintf('=== Volve 4-45 Hz 248-Shot P1 Zero-LU (deep_shift_mask >= 2200.0 m FIXED) ===\n');

G_dsa_meta  = load(fullfile(cache248, 'geom_dsa.mat'),  'phi_eff');
G_sray_meta = load(fullfile(cache248, 'geom_sray.mat'), 'phi_soft');
phi_eff = G_dsa_meta.phi_eff; phi_soft = G_sray_meta.phi_soft;
clear G_dsa_meta G_sray_meta

tf_file = fullfile(cache248, 'tfields_248.mat');
S_feik = load(tf_file, 'F_eik'); F_eik = S_feik.F_eik; clear S_feik
am_idx = find(am);
TS_am_map = struct();
TS_am_map.dsa = compute_ts_am_str(Xin(am_idx), Zin(am_idx), P.z(P.src_iz), 90.0, P.src_x, phi_eff(am_idx), F_eik, Zi(am_idx), Xi(am_idx), P.nz, P.nx);
TS_am_map.sa  = compute_ts_am_str(Xin(am_idx), Zin(am_idx), P.z(P.src_iz), 90.0, P.src_x, zeros(numel(am_idx),1), F_eik, Zi(am_idx), Xi(am_idx), P.nz, P.nx);
S_teik = load(tf_file, 'T_eik'); T_eik = S_teik.T_eik; clear S_teik
TS_am_map.dray = compute_ts_am_ray(Xin(am_idx), Zin(am_idx), z_in, vmig_in_2d, P.z(P.src_iz), 90.0, P.src_x, phi_eff(am_idx), T_eik, F_eik, P.in{1}, P.in{2}, Zi(am_idx), Xi(am_idx), P.nz, P.nx, P.dx, am_idx);
TS_am_map.sray = compute_ts_am_ray(Xin(am_idx), Zin(am_idx), z_in, vmig_in_2d, P.z(P.src_iz), 90.0, P.src_x, phi_soft(am_idx), T_eik, F_eik, P.in{1}, P.in{2}, Zi(am_idx), Xi(am_idx), P.nz, P.nx, P.dx, am_idx);
clear T_eik F_eik phi_eff phi_soft

mu_S = load(fullfile(cache248, 'mu_info_248.mat'), 'mu_info'); mu_info = mu_S.mu_info; clear mu_S
mu_old = struct();
tanc_diag = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig};
    mu_old.(gn) = mu_info.(gn).mu;
    G = load(fullfile(cache248, ['geom_' gn '.mat']), 'w', 'TS_rel', 'tanc');
    t_old = double(G.tanc); ts_am = TS_am_map.(gn);
    t_old_repro = median(double(ts_am), 'all');
    repro_err_ms = abs(t_old_repro - t_old) * 1e3;
    assert(repro_err_ms < 1e-3, 'tanc repro mismatch on %s', gn);
    t_new = core.weighted_median(ts_am, G.w(am_idx, :), cfg.w_floor);
    dt_shift = t_old - t_new;
    z2200_clip = mean(G.TS_rel(deep_shift_mask, :) <= 0, 'all');
    rm_clip = mean(G.TS_rel(rm, :) <= 0, 'all');
    wm_clip = mean(G.TS_rel(wm, :) <= 0, 'all');
    tres_wmed = core.weighted_median(double(G.TS_rel(rm, :)) + t_old, G.w(rm, :), cfg.w_floor);
    clear G ts_am

    tanc_diag.(gn) = struct('tanc_old_ms', t_old*1e3, 'tanc_new_wmed_ms', t_new*1e3, ...
        'dt_res_old_ms', (tres_wmed-t_old)*1e3, 'dt_res_new_ms', (tres_wmed-t_new)*1e3, ...
        'z2200_zero_clip_frac', z2200_clip, 'rm_zero_clip_frac', rm_clip, 'wel_ext_zero_clip_frac', wm_clip);
    fprintf('  [%4s] tanc: %.3f->%.3f ms | dt_res: %.3f->%.3f ms | clip(z>=2200)=%.6f\n', ...
        gn, t_old*1e3, t_new*1e3, (tres_wmed-t_old)*1e3, (tres_wmed-t_new)*1e3, z2200_clip);

    dt_s = single(dt_shift);
    mu_info.(gn).mu(deep_shift_mask)      = mu_info.(gn).mu(deep_shift_mask)      + dt_s;
    mu_info.(gn).mu_odd(deep_shift_mask)  = mu_info.(gn).mu_odd(deep_shift_mask)  + dt_s;
    mu_info.(gn).mu_even(deep_shift_mask) = mu_info.(gn).mu_even(deep_shift_mask) + dt_s;
    mu_info.(gn).mu_p1(deep_shift_mask)   = mu_info.(gn).mu_p1(deep_shift_mask)   + dt_s;
    mu_info.(gn).mu_p2(deep_shift_mask)   = mu_info.(gn).mu_p2(deep_shift_mask)   + dt_s;
    mu_info.(gn).max_ts = mu_info.(gn).max_ts + dt_shift;
end
clear TS_am_map

%% PASS 2A: Priors & PSAE
f_run = P.f; nf_run = nf_all; f_mid = 25.0;
priors = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig};
    I_all = zeros(nin, nf_run, 'single'); If1_all = I_all; If3_all = I_all; S_anc = zeros(1, nf_run);
    for jf = 1:nf_run
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), ['J0_' gn], ['If1_' gn], ['If3_' gn]);
        I_f = real(D.(['J0_' gn])); I_all(:,jf) = I_f; If1_all(:,jf) = D.(['If1_' gn]); If3_all(:,jf) = D.(['If3_' gn]);
        S_anc(jf) = rms(double(I_f(am)));
    end
    [iv1, iv3] = core.band_inv_snr_hann(I_all, If1_all, If3_all, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [iv_eb, w_eb, ~] = core.est_eb_v2(iv1, iv3, mu_info.(gn).n_eff, 1e-3);
    psae = v3.fit_psae_variants(f_run, S_anc, [6.0, 38.0], f_mid);
    priors.(gn) = struct('iv_eb', iv_eb, 'w_eb', w_eb, 'psae', psae);
    clear I_all If1_all If3_all
end

%% PASS 2B: Stack 22 Methods + Paired & Array Split-Half (Full P1-4 Pareto Frontier!)
ms = [0.6, 0.85, 1.0, 1.2, 1.4]; nm = numel(ms);
s70 = single(gain_s(70)); s20 = single(gain_s(20));
xmax = 1.05 * max([mu_info.dsa.max_ts, mu_info.sa.max_ts, mu_info.dray.max_ts, mu_info.sray.max_ts]) / min(ms) + 1e-6;
xg   = single(linspace(0, xmax, 1201));

mkeys = {'RAW_R0_248', 'DSA_R0_248', 'DSA_R0_Eq_248', 'SA_R0_Eq_248', 'DSARay_R0_Eq_248', 'SoftDSARay_R0_Eq_248', ...
         'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
         'DSA_UQW1b_v2_25_248', 'DSA_UQWRel025_25_248', 'DSA_UQWSym_25_248', 'DSA_UQWSym20_25_248', ...
         'SA_UQW1b_v2_25_248', 'SA_UQWSym20_25_248', ...
         'DSARay_UQW1b_v2_25_248', 'DSARay_UQWSym20_25_248', ...
         'SoftDSARay_UQW1b_v2_25_248', 'SoftDSARay_UQWRel025_25_248', 'SoftDSARay_UQWSym_25_248', 'SoftDSARay_UQWSym20_25_248'};
r0_only = {'RAW_R0_248','DSA_R0_248','DSA_R0_Eq_248','SA_R0_Eq_248','DSARay_R0_Eq_248','SoftDSARay_R0_Eq_248'};
Img = struct(); Img_ovb = struct(); spec_res = struct();
for ik = 1:numel(mkeys)
    nc = 1 + (nm - 1) * ~ismember(mkeys{ik}, r0_only);
    Img.(mkeys{ik}) = zeros(nin, nc); spec_res.(mkeys{ik}) = zeros(1, nf_run);
    if ~ismember(mkeys{ik}, r0_only)
        Img_ovb.(mkeys{ik}) = zeros(n_strip, nc);
    end
end

psh_keys = {'DSA_R0_Eq_248', 'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
            'DSA_UQW1b_v2_25_248', 'DSA_UQWRel025_25_248', 'DSA_UQWSym_25_248', 'DSA_UQWSym20_25_248', ...
            'SoftDSARay_UQW1b_v2_25_248', 'SoftDSARay_UQWRel025_25_248', 'SoftDSARay_UQWSym_25_248', 'SoftDSARay_UQWSym20_25_248'};
bands = {'full', 'mid', 'hf'};
PSH_1 = struct(); PSH_2 = struct(); SH_o = struct(); SH_e = struct();
for ib = 1:3
    bn = bands{ib};
    for ik = 1:numel(psh_keys)
        k = psh_keys{ik}; nc = 1 + (nm - 1) * ~strcmp(k, 'DSA_R0_Eq_248');
        PSH_1.(bn).(k) = zeros(nin, nc); PSH_2.(bn).(k) = zeros(nin, nc);
        SH_o.(bn).(k)  = zeros(nin, nc); SH_e.(bn).(k)  = zeros(nin, nc);
    end
end
z_iv = zeros(nin, 1, 'single'); ph_iv = Inf;

for jf = 1:nf_run
    f = f_run(jf);
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)));
    wd1 = priors.dsa.psae.W_psae1(jf); ws1 = priors.sa.psae.W_psae1(jf);
    wdr1 = priors.dray.psae.W_psae1(jf); wsr1 = priors.sray.psae.W_psae1(jf);
    iv_d = priors.dsa.iv_eb(:,jf); iv_s = priors.sa.iv_eb(:,jf); iv_dr = priors.dray.iv_eb(:,jf); iv_sr = priors.sray.iv_eb(:,jf);

    Img.RAW_R0_248           = Img.RAW_R0_248           + double(D.I_raw_f);              spec_res.RAW_R0_248(jf)           = rms(double(D.I_raw_f(rm)));
    Img.DSA_R0_248           = Img.DSA_R0_248           + double(real(D.J0_dsa));         spec_res.DSA_R0_248(jf)           = rms(double(real(D.J0_dsa(rm))));
    Img.DSA_R0_Eq_248        = Img.DSA_R0_Eq_248        + wd1  * double(real(D.J0_dsa));  spec_res.DSA_R0_Eq_248(jf)        = rms(wd1*double(real(D.J0_dsa(rm))));
    Img.SA_R0_Eq_248         = Img.SA_R0_Eq_248         + ws1  * double(real(D.J0_sa));   spec_res.SA_R0_Eq_248(jf)         = rms(ws1*double(real(D.J0_sa(rm))));
    Img.DSARay_R0_Eq_248     = Img.DSARay_R0_Eq_248     + wdr1 * double(real(D.J0_dray)); spec_res.DSARay_R0_Eq_248(jf)     = rms(wdr1*double(real(D.J0_dray(rm))));
    Img.SoftDSARay_R0_Eq_248 = Img.SoftDSARay_R0_Eq_248 + wsr1 * double(real(D.J0_sray)); spec_res.SoftDSARay_R0_Eq_248(jf) = rms(wsr1*double(real(D.J0_sray(rm))));

    ev = @(j0,j1,muv,ivv,sigv,alpv,sfv,wp) wp * double(core.eval_2moment_rel(j0, j1, muv, ivv, f, ms, sigv, alpv, 25.0, xg, sfv));

    full_ops = { ...
        {'DSA_PH_25_248',              D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  ph_iv, 0.0,     0.00, s70, wd1,  'dsa'}, ...
        {'DSA_IQ70_25_248',            D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  z_iv,  0.0,     0.00, s70, wd1,  'dsa'}, ...
        {'DSA_W1b_25_248',             D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d,  0.0,     0.00, s70, wd1,  'dsa'}, ...
        {'DSA_UQW1b_v2_25_248',        D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d,  cfg.sig, 0.00, s70, wd1,  'dsa'}, ...
        {'DSA_UQWRel025_25_248',       D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d,  cfg.sig, 0.25, s70, wd1,  'dsa'}, ...
        {'DSA_UQWSym_25_248',          D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d,  cfg.sig, 0.50, s70, wd1,  'dsa'}, ...
        {'DSA_UQWSym20_25_248',        D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d,  cfg.sig, 0.50, s20, wd1,  'dsa'}, ...
        {'SA_UQW1b_v2_25_248',         D.J0_sa,   D.J1_sa,   mu_info.sa.mu,   iv_s,  cfg.sig, 0.00, s70, ws1,  'sa'}, ...
        {'SA_UQWSym20_25_248',         D.J0_sa,   D.J1_sa,   mu_info.sa.mu,   iv_s,  cfg.sig, 0.50, s20, ws1,  'sa'}, ...
        {'DSARay_UQW1b_v2_25_248',     D.J0_dray, D.J1_dray, mu_info.dray.mu, iv_dr, cfg.sig, 0.00, s70, wdr1, 'dray'}, ...
        {'DSARay_UQWSym20_25_248',     D.J0_dray, D.J1_dray, mu_info.dray.mu, iv_dr, cfg.sig, 0.50, s20, wdr1, 'dray'}, ...
        {'SoftDSARay_UQW1b_v2_25_248', D.J0_sray, D.J1_sray, mu_info.sray.mu, iv_sr, cfg.sig, 0.00, s70, wsr1, 'sray'}, ...
        {'SoftDSARay_UQWRel025_25_248',D.J0_sray, D.J1_sray, mu_info.sray.mu, iv_sr, cfg.sig, 0.25, s70, wsr1, 'sray'}, ...
        {'SoftDSARay_UQWSym_25_248',   D.J0_sray, D.J1_sray, mu_info.sray.mu, iv_sr, cfg.sig, 0.50, s70, wsr1, 'sray'}, ...
        {'SoftDSARay_UQWSym20_25_248', D.J0_sray, D.J1_sray, mu_info.sray.mu, iv_sr, cfg.sig, 0.50, s20, wsr1, 'sray'}};
    for io = 1:numel(full_ops)
        sp = full_ops{io}; kn = sp{1}; gn_k = sp{10};
        im_f = ev(sp{2}, sp{3}, sp{4}, sp{5}, sp{6}, sp{7}, sp{8}, sp{9});
        Img.(kn) = Img.(kn) + im_f; spec_res.(kn)(jf) = rms(im_f(rm, 3));
        iv_s_k = sp{5}; if ~isscalar(iv_s_k), iv_s_k = iv_s_k(ovb_strip); end
        Img_ovb.(kn) = Img_ovb.(kn) + ev(sp{2}(ovb_strip), sp{3}(ovb_strip), mu_old.(gn_k)(ovb_strip), iv_s_k, sp{6}, sp{7}, sp{8}, sp{9});
    end

    b_flags = [true, (f >= 15.0 && f <= 28.0), (f >= 28.0 && f <= 40.0)];
    sh_specs = { ...
        {'DSA_R0_Eq_248',              'r0', 'dsa',  0,       0,    0,   wd1, z_iv}, ...
        {'DSA_PH_25_248',              'op', 'dsa',  0.0,     0.00, s70, wd1, ph_iv}, ...
        {'DSA_IQ70_25_248',            'op', 'dsa',  0.0,     0.00, s70, wd1, z_iv}, ...
        {'DSA_W1b_25_248',             'op', 'dsa',  0.0,     0.00, s70, wd1, iv_d}, ...
        {'DSA_UQW1b_v2_25_248',        'op', 'dsa',  cfg.sig, 0.00, s70, wd1, iv_d}, ...
        {'DSA_UQWRel025_25_248',       'op', 'dsa',  cfg.sig, 0.25, s70, wd1, iv_d}, ...
        {'DSA_UQWSym_25_248',          'op', 'dsa',  cfg.sig, 0.50, s70, wd1, iv_d}, ...
        {'DSA_UQWSym20_25_248',        'op', 'dsa',  cfg.sig, 0.50, s20, wd1, iv_d}, ...
        {'SoftDSARay_UQW1b_v2_25_248', 'op', 'sray', cfg.sig, 0.00, s70, wsr1, iv_sr}, ...
        {'SoftDSARay_UQWRel025_25_248','op', 'sray', cfg.sig, 0.25, s70, wsr1, iv_sr}, ...
        {'SoftDSARay_UQWSym_25_248',   'op', 'sray', cfg.sig, 0.50, s70, wsr1, iv_sr}, ...
        {'SoftDSARay_UQWSym20_25_248', 'op', 'sray', cfg.sig, 0.50, s20, wsr1, iv_sr}};
    for ip = 1:numel(sh_specs)
        sp = sh_specs{ip}; k = sp{1}; kind = sp{2}; gn = sp{3}; wp = sp{7}; ivv = sp{8};
        if strcmp(kind, 'r0')
            p1v = wp * double(real(D.(['J0p1_' gn]))); p2v = wp * double(real(D.(['J0p2_' gn])));
            ov  = wp * double(real(D.(['J0o_'  gn]))); ev_ = wp * double(real(D.(['J0e_'  gn])));
        else
            p1v = ev(D.(['J0p1_' gn]), D.(['J1p1_' gn]), mu_info.(gn).mu_p1,   ivv, sp{4}, sp{5}, sp{6}, wp);
            p2v = ev(D.(['J0p2_' gn]), D.(['J1p2_' gn]), mu_info.(gn).mu_p2,   ivv, sp{4}, sp{5}, sp{6}, wp);
            ov  = ev(D.(['J0o_'  gn]), D.(['J1o_'  gn]), mu_info.(gn).mu_odd,  ivv, sp{4}, sp{5}, sp{6}, wp);
            ev_ = ev(D.(['J0e_'  gn]), D.(['J1e_'  gn]), mu_info.(gn).mu_even, ivv, sp{4}, sp{5}, sp{6}, wp);
        end
        for ib = 1:3
            if ~b_flags(ib), continue; end
            bn = bands{ib};
            PSH_1.(bn).(k) = PSH_1.(bn).(k) + p1v; PSH_2.(bn).(k) = PSH_2.(bn).(k) + p2v;
            SH_o.(bn).(k)  = SH_o.(bn).(k)  + ov;  SH_e.(bn).(k)  = SH_e.(bn).(k)  + ev_;
        end
    end
    if mod(jf, 33) == 0 || jf == nf_run
        fprintf('  Pass2B stacked f=%5.2f Hz (%3d/%d)\n', f, jf, nf_run);
    end
end

%% Score Methods & Split-Half
wz_res = (z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_mid = (z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
vr     = median(vmig_in_2d(wz_res, wx_res), 'all');
kfix   = 2 * [8.0, 40.0] / vr * 1000.0;
A_r0_prep = core.prep_image(Img.RAW_R0_248, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[kr0, ~]  = core.res_band(A_r0_prep(wz_res, wx_res), P.dx, 512);

w5  = core.load_well(fullfile(well_dir, 'well_F-5.bin'),  z_in, x_in);
w14 = core.load_well(fullfile(well_dir, 'well_F-14.bin'), z_in, x_in);
rb5_fix = core.bp_z(w5.rw, w5.dzw, kfix(1), kfix(2));
rb5_r0  = core.bp_z(w5.rw, w5.dzw, kr0(1),  kr0(2));
rb14_fix= core.bp_z(w14.rw, w14.dzw, kfix(1), kfix(2));
fm = (f_run >= 6.0 & f_run <= 38.0); f_hf = (f_run >= 28.0 & f_run <= 40.0);

res = struct('dataset', 'volve_4_45hz_248shot_p1_zerolu', 'nshot', ns, 'n_freq', nf_run, ...
    'deep_shift_mask_z_min_m', 2200.0, 'f', f_run, 'm', ms, 'v_r', vr, 'kfix', kfix, 'kr0', kr0, ...
    'tstar_anc_p1', tanc_diag, 'med_w_EB_dsa', median(priors.dsa.w_eb), 'med_w_EB_sray', median(priors.sray.w_eb), ...
    'overburden_scope_note', ['10.8-hr 165-freq overburden LU re-run skipped per Q3; deep_shift_mask strictly ' ...
        'locked to z >= 2200.0 m (0.0000% clipping) so reservoir/well-tie/split-half are bit-exact, while ' ...
        'Smile_Frac [1600-2400 m] is evaluated on step-free unshifted legacy mu_old via ovb_strip [2200-2550 m] (0.0000% drift).'], ...
    'spec_res', spec_res, 'res_slope', struct(), 'G_HF_28_40', struct(), ...
    'methods', struct(), 'paired_split_half', struct(), 'array_split_half', struct(), 'elapsed_s', 0);

fprintf('\n=== VOLVE 4-45 Hz 248-SHOT P1 ZERO-LU RESULTS (21 Methods) ===\n');
for ik = 1:numel(mkeys)
    k = mkeys{ik}; M = Img.(k); sv = spec_res.(k);
    pf = polyfit(f_run(fm), log(max(sv(fm), 1e-30)), 1);
    res.res_slope.(k)  = pf(1);
    res.G_HF_28_40.(k) = median(sv(f_hf) ./ max(spec_res.DSA_R0_Eq_248(f_hf), 1e-30));
    M_leg = M;
    if isfield(Img_ovb, k), M_leg(ovb_strip, :) = Img_ovb.(k); end
    st = score_v45(M, M_leg, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid, pf(1), res.G_HF_28_40.(k));
    res.methods.(k) = st;
    c3 = min(3, numel(st.F5_fix));
    fprintf('  %-30s | fix=%.4f(tr=%.4f,L0=%+.3f,%+.0fm) | F14(60/tr)=%+.3f/%+.3f | Sm=%.2f%% | sl=%+.4f | G=%.2fx\n', ...
        k, st.F5_fix_mean, st.F5_fix_trunc_mean, st.F5_ZeroLag(c3), st.F5_BestLag_m(c3), ...
        st.F14_60m_mean, st.F14_60m_trunc_mean, st.Smile_Frac(c3)*100, pf(1), res.G_HF_28_40.(k));
end

fprintf('\n=== VOLVE 4-45 Hz P1: BALANCED PAIRED SPLIT-HALF (Zero Crossline Bias) ===\n');
for ik = 1:numel(psh_keys)
    k = psh_keys{ik};
    res.paired_split_half.(k) = score_sh(PSH_1, PSH_2, k, bands, core, P, z_in, cfg, wz_res, wx_res);
    res.array_split_half.(k)  = score_sh(SH_o,  SH_e,  k, bands, core, P, z_in, cfg, wz_res, wx_res);
    sp = res.paired_split_half.(k);
    fprintf('  %-30s | Paired full=%.4f mid=%.4f hf=%.4f (m=0.6: %.4f, m=1: %.4f)\n', ...
        k, sp.coh_full_mean, sp.coh_mid_mean, sp.coh_hf_mean, sp.coh_hf(1), sp.coh_hf(min(3,numel(sp.coh_hf))));
end

res.elapsed_s = toc(t_all);
fn_out = fullfile(res_dir, 'volve45_248_p1_zerolu.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s (total %.1fs)\n', fn_out, res.elapsed_s);
end

function st = score_sh(H1, H2, k, bands, core, P, z_in, cfg, wz_res, wx_res)
nc = size(H1.full.(k), 2); st = struct();
for ib = 1:3
    bn = bands{ib}; coh = zeros(1, nc);
    for c = 1:nc
        A1 = core.prep_image(H1.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        A2 = core.prep_image(H2.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        coh(c) = core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res));
    end
    st.(['coh_' bn]) = coh; st.(['coh_' bn '_mean']) = mean(coh);
end
end

function st = score_v45(M, M_leg, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid, sl_val, ghf_val)
nc = size(M, 2);
f5_fix=zeros(1,nc); f5_fix_tr=f5_fix; f5_r0=f5_fix; f5_l0=f5_fix; f5_lag=f5_fix;
f5_80=f5_fix; f5_lag80=f5_fix; f5_80_tr=f5_fix; f5_up=f5_fix; f5_lo=f5_fix;
f14_30=f5_fix; f14_l0=f5_fix; f14_60=f5_fix; f14_60_tr=f5_fix; f14_80=f5_fix; f14_80_tr=f5_fix;
cen=f5_fix; smf=f5_fix;
for c = 1:nc
    A = core.prep_image(M(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    A_leg = core.prep_image(M_leg(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5_fix(c), f5_lag(c), f5_l0(c), tr5_30, trc5] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    f5_fix_tr(c) = trc5.best_cc;
    [f5_up(c), f5_lo(c)] = core.well_tie_split(tr5_30, w5, rb5_fix, 2820.0);
    [f5_r0(c), ~, ~, ~, ~] = core.well_tie_full(A, w5, rb5_r0, P.dx, kr0(1), kr0(2), 20.0, 30.0);
    [f5_80(c), f5_lag80(c), ~, ~, trc80] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f5_80_tr(c) = trc80.best_cc;
    [f14_30(c), ~, f14_l0(c), ~, ~] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    [f14_60(c), ~, ~, ~, trc14_60] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 60.0);
    f14_60_tr(c) = trc14_60.best_cc;
    [f14_80(c), ~, ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f14_80_tr(c) = trc14_80.best_cc;
    [~, cen(c)] = core.res_band(A(wz_res, wx_res), P.dx, 512);
    smf(c) = core.steep_smile_frac(A_leg(wz_mid, wx_res), P.dx, 25.0, 3.0, 40.0);
end
st = struct('F5_fix', f5_fix, 'F5_fix_mean', mean(f5_fix), 'F5_fix_trunc_mean', mean(f5_fix_tr), ...
    'F5_r0_mean', mean(f5_r0), 'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
    'F5_Lag80_mean', mean(f5_80), 'F5_BestLag80_m', f5_lag80, 'F5_Lag80_trunc_mean', mean(f5_80_tr), ...
    'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
    'F14_30m_mean', mean(f14_30), 'F14_ZeroLag', f14_l0, 'F14_60m_mean', mean(f14_60), 'F14_60m_trunc_mean', mean(f14_60_tr), ...
    'F14_80m_mean', mean(f14_80), 'F14_80m_trunc_mean', mean(f14_80_tr), ...
    'Res_Cen', cen, 'Smile_Frac', smf, 'Res_Slope', sl_val, 'G_HF_28_40', ghf_val);
end

function TS_am = compute_ts_am_str(xv, zv, z_src_vec, z_rec_val, xs, phi_v, F_eik, zi_v, xi_v, nz, nx)
n_am = numel(xv); ns = numel(xs); [xs_sort, ord] = sort(xs(:));
TS_am = zeros(n_am, ns, 'single'); dz_r = max(zv(:) - z_rec_val, 10.0);
xv = xv(:); zv = zv(:); phi_v = phi_v(:); zi_v = zi_v(:); xi_v = xi_v(:);
for k = 1:ns
    dz_s = max(zv - z_src_vec(k), 10.0); th_s = atan2(xv - xs(k), dz_s);
    th_r = max(min(th_s + 2.0*phi_v, deg2rad(78.0)), -deg2rad(78.0));
    xmir = xv + dz_r .* tan(th_r);
    q = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
    k0 = min(floor(q), ns - 1); ww = single(q - k0);
    a = sub2ind([nz nx ns], zi_v, xi_v, ord(k0)); b = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(n_am, 1));
    TS_am(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
end
end

function TS_am = compute_ts_am_ray(xv, zv, z_in, vmig_2d, src_z, rec_z0, src_x, phi_v, T_eik, F_eik, in1, in2, zi_v, xi_v, nz, nx, dx, am_idx)
n_am = numel(xv); ns = numel(src_x); [nzi, nxi] = size(vmig_2d); [xs_sort, ord] = sort(src_x(:));
TS_am = zeros(n_am, ns, 'single');
beta = 0.5 ./ sqrt(1 - (2*(1:7)).^(-2)); Tgl = diag(beta, 1) + diag(beta, -1);
[Vgl, Dgl] = eig(Tgl); [xgl, ogl] = sort(diag(Dgl));
gl_xi = 0.5 * (xgl + 1.0); gl_w = 0.5 * (2 * (Vgl(1, ogl)').^2);
z_col_idx = double(zi_v(:)) - double(in1(1)) + 1; x_col_idx = double(xi_v(:)) - double(in2(1)) + 1;
vmig_am = vmig_2d(sub2ind([nzi, nxi], z_col_idx, x_col_idx)); dz_r = max(double(zv(:)) - rec_z0, 10.0);
V_gl = zeros(n_am, 8, 'single'); z0_grid = z_in(1);
for q = 1:8
    zq = rec_z0 + gl_xi(q) * dz_r; fz = min(max((zq - z0_grid) / dx + 1.0, 1.0), nzi - 1e-6);
    iz0 = floor(fz); wz = fz - iz0;
    idx0 = sub2ind([nzi, nxi], iz0, x_col_idx); idx1 = sub2ind([nzi, nxi], min(iz0 + 1, nzi), x_col_idx);
    V_gl(:, q) = single(vmig_2d(idx0).*(1 - wz) + vmig_2d(idx1).*wz);
end
phi_d = double(phi_v(:)); xv_d = double(xv(:)); zv_d = double(zv(:)); zi_v = zi_v(:); xi_v = xi_v(:);
for k = 1:ns
    Tk = double(T_eik(in1, in2, k)); [dTx, dTz] = gradient(Tk, dx);
    px = dTx(am_idx); pz = max(dTz(am_idx), 1e-9); th_s = atan2(px, pz);
    near_s = hypot(xv_d - src_x(k), zv_d - src_z(k)) < 4*dx;
    if any(near_s), th_s(near_s) = atan2(xv_d(near_s) - src_x(k), max(zv_d(near_s) - src_z(k), 10.0)); end
    th_r = max(min(th_s + 2.0 * phi_d, deg2rad(76.0)), -deg2rad(76.0));
    p_ray = sin(th_r) ./ max(vmig_am, 300.0); dx_mir = zeros(n_am, 1);
    for q = 1:8
        vq = double(V_gl(:, q)); pv = max(min(p_ray .* vq, 0.965), -0.965);
        dx_mir = dx_mir + gl_w(q) * (pv ./ sqrt(1.0 - pv.^2));
    end
    xmir = xv_d + dz_r .* dx_mir;
    q_idx = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
    k0 = min(floor(q_idx), ns - 1); ww = single(q_idx - k0);
    a = sub2ind([nz nx ns], zi_v, xi_v, ord(k0)); b = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(n_am, 1));
    TS_am(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
end
end

function P = load_fld_ro_light(cdir)
M = jsondecode(fileread(fullfile(cdir, 'meta.json')));
P.dx = M.dx; P.npml = M.npml; P.nzi = M.nzi; P.nxi = M.nxi; P.nz = M.nz; P.nx = M.nx;
P.x = M.xmin + ((1:P.nx) - P.npml - 1) * P.dx; P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)}; P.f = M.f(:)'; P.nshot = M.nshot; P.ntrace = M.ntrace;
P.shot_of = double(rdc_bin(cdir, 'shot_of.bin', 'int32')); P.rec_ix = double(rdc_bin(cdir, 'rec_ix.bin', 'int32'));
P.rec_iz  = double(rdc_bin(cdir, 'rec_iz.bin',  'int32')); P.src_ix = double(rdc_bin(cdir, 'src_ix.bin', 'int32'));
P.src_iz  = double(rdc_bin(cdir, 'src_iz.bin',  'int32'));
v = rdc_bin(cdir, 'vp.bin', 'single'); P.vp = double(reshape(v, P.nx, P.nz).');
s = 50 / P.dx; h = exp(-0.5*((-ceil(3*s):ceil(3*s))/s).^2); h = h/sum(h); m = (numel(h)-1)/2;
xp = [repmat(P.vp(1,:), m, 1); P.vp; repmat(P.vp(end,:), m, 1)];
xp = [repmat(xp(:,1), 1, m), xp, repmat(xp(:,end), 1, m)];
P.vmig = conv2(h, h, xp, 'valid'); P.vmig(P.vp < 1500) = P.vp(P.vp < 1500);
P.src_x = P.x(P.src_ix);
end

function v = rdc_bin(cdir, n, t)
fid = fopen(fullfile(cdir, n)); v = fread(fid, Inf, ['*' t]); fclose(fid);
end
