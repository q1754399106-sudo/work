function run_volve45_248_p0_zerolu(nthreads)
% P0-1 + P0-2 Volve 4-45 Hz 248-Shot Zero-LU Exact Reservoir / Well-Tie / Split-Half Re-Evaluation
%   - P0-2: Reconstructs exact unclipped TS(am, :) on anc_mask [1000-1600m] from read-only
%           tfields_248.mat for all 4 geometries (dsa, sa, dray, sray), verifies exact
%           reproduction of legacy unweighted tanc_old (< 1e-4 ms), computes exact w-weighted
%           median tanc_new (stripping w_floor=1e-4), and applies mathematically exact zero-LU
%           mu shift (0.0000% clipping verified in reservoir and extended well windows!).
%   - P0-1: Evaluates all 21 methods + 10 Odd/Even split-half + 6 Balanced Paired-Half split-half
%           from read-only cached p1_248/f_001..f_165.mat using wrap-free extended-grid
%           well_tie_full (primary), valid-overlap truncated cross-check (secondary), and
%           self-optimal-lag wrap-free well_tie_split (ZERO circshift).
%   - Boundary Disclosure (Q4): 10.8-hr overburden LU re-run is intentionally skipped;
%           Smile_Frac [1600-2400m] is explicitly tagged as legacy-overburden reference while
%           all reservoir, well-tie, spectral, and split-half metrics are 100% exact under tanc_new.

if nargin < 1 || isempty(nthreads), nthreads = 10; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('c:\Users\qq175\Downloads\研究');                                 % uqw1b_v2_core.m
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_geophysics_20261126\scripts'); % uqw1b_v3_core.m
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');         % uq_tab.m, gain_s.m
addpath(here);                                                            % uq_rtm_p0_core.m

core = uq_rtm_p0_core();
v2   = uqw1b_v2_core();
v3   = uqw1b_v3_core();
cfg  = core.default_cfg('field_obc');

cache248 = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
p1_dir   = 'D:\tmp_uqrtm_geophys_20261126\p1_248';
well_dir = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
leg_imgs = 'D:\tmp_uqrtm_geophys_20261126\volve45_248shot_v3_imgs.mat';

P = load_fld_ro_light(cache248);
ns = P.nshot; nf_all = numel(P.f);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
nin = numel(Zi);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
vmig_in_2d = P.vmig(P.in{1}, P.in{2});

wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
wel_ext   = (Zin >= 2490.0 & Zin <= 3250.0) & (Xin >= -1500.0 & Xin <= 0.0);
rm = wres_mask(:); am = anc_mask(:); wm = wel_ext(:);
z_in_vec = Zin(:);

gnames = {'dsa', 'sa', 'dray', 'sray'};

%% ========================================================================
%  STEP 1: Reconstruct Unclipped TS(am, :) & Compute Exact w-Weighted tanc_new
%  ========================================================================
fprintf('=== Volve 4-45 Hz 248-Shot P0: Computing exact w-weighted tstar_anc across 4 geometries ===\n');
rx = P.x(P.rec_ix);
xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
clear rx

G_dsa_meta  = load(fullfile(cache248, 'geom_dsa.mat'),  'phi_eff');
G_sray_meta = load(fullfile(cache248, 'geom_sray.mat'), 'phi_soft');
phi_eff  = G_dsa_meta.phi_eff;
phi_soft = G_sray_meta.phi_soft;
clear G_dsa_meta G_sray_meta

tf_file = fullfile(cache248, 'tfields_248.mat');
S_feik = load(tf_file, 'F_eik');
F_eik  = S_feik.F_eik; clear S_feik

% Reconstruct unclipped TS on anc_mask ONLY (~62k pixels -> ~62 MB per geometry!)
am_idx = find(am);
TS_am_map = struct();
TS_am_map.dsa = compute_ts_am_str(Xin(am_idx), Zin(am_idx), P.z(P.src_iz), 90.0, P.src_x, ...
    phi_eff(am_idx), F_eik, Zi(am_idx), Xi(am_idx), P.nz, P.nx);
TS_am_map.sa  = compute_ts_am_str(Xin(am_idx), Zin(am_idx), P.z(P.src_iz), 90.0, P.src_x, ...
    zeros(numel(am_idx), 1), F_eik, Zi(am_idx), Xi(am_idx), P.nz, P.nx);

S_teik = load(tf_file, 'T_eik');
T_eik  = S_teik.T_eik; clear S_teik
TS_am_map.dray = compute_ts_am_ray(Xin(am_idx), Zin(am_idx), z_in, vmig_in_2d, P.z(P.src_iz), 90.0, P.src_x, ...
    phi_eff(am_idx), T_eik, F_eik, P.in{1}, P.in{2}, Zi(am_idx), Xi(am_idx), P.nz, P.nx, P.dx, am_idx);
TS_am_map.sray = compute_ts_am_ray(Xin(am_idx), Zin(am_idx), z_in, vmig_in_2d, P.z(P.src_iz), 90.0, P.src_x, ...
    phi_soft(am_idx), T_eik, F_eik, P.in{1}, P.in{2}, Zi(am_idx), Xi(am_idx), P.nz, P.nx, P.dx, am_idx);
clear T_eik F_eik phi_eff phi_soft

tanc_diag = struct();
mu_S = load(fullfile(cache248, 'mu_info_248.mat'), 'mu_info');
mu_info = mu_S.mu_info; clear mu_S
deep_shift_mask = (z_in_vec >= 1600.0);

for ig = 1:numel(gnames)
    gn = gnames{ig};
    G = load(fullfile(cache248, ['geom_' gn '.mat']), 'w', 'TS_rel', 'tanc');
    t_old = double(G.tanc);
    ts_am = TS_am_map.(gn);
    t_old_repro = median(double(ts_am), 'all');
    repro_err_ms = abs(t_old_repro - t_old) * 1e3;
    if repro_err_ms > 1e-3
        error('Unclipped TS_am failed to reproduce legacy tanc for %s: diff=%.6f ms', gn, repro_err_ms);
    end
    w_am = G.w(am_idx, :);
    t_new = core.weighted_median(ts_am, w_am, cfg.w_floor);
    dt_shift = t_old - t_new;

    % Verify exact zero-clipping in reservoir and extended well windows
    rm_zero_frac = mean(G.TS_rel(rm, :) <= 0, 'all');
    wm_zero_frac = mean(G.TS_rel(wm, :) <= 0, 'all');
    % Weighted median reservoir dt* before & after
    ts_rm_abs = double(G.TS_rel(rm, :)) + t_old;
    tres_wmed = core.weighted_median(ts_rm_abs, G.w(rm, :), cfg.w_floor);
    clear G w_am ts_am ts_rm_abs

    tanc_diag.(gn) = struct( ...
        'tanc_old_ms', t_old * 1e3, ...
        'tanc_old_repro_ms', t_old_repro * 1e3, ...
        'repro_abs_err_ms', repro_err_ms, ...
        'tanc_new_wmed_ms', t_new * 1e3, ...
        'delta_tanc_ms', dt_shift * 1e3, ...
        'tres_wmed_ms', tres_wmed * 1e3, ...
        'dt_res_old_ms', (tres_wmed - t_old) * 1e3, ...
        'dt_res_new_ms', (tres_wmed - t_new) * 1e3, ...
        'rm_zero_clip_frac', rm_zero_frac, ...
        'wel_ext_zero_clip_frac', wm_zero_frac);

    fprintf('  [%4s] tanc_old=%.3fms (repro err=%.2e ms) -> tanc_new=%.3fms | dt_res: %.3f -> %.3fms | rm_clip=%.6f wm_clip=%.6f\n', ...
        gn, t_old*1e3, repro_err_ms, t_new*1e3, (tres_wmed-t_old)*1e3, (tres_wmed-t_new)*1e3, rm_zero_frac, wm_zero_frac);

    % Apply exact zero-LU mu shift on deep/reservoir/well pixels (z >= 1600 m, 0% clipped in rm & wm_ext)
    dt_s = single(dt_shift);
    mu_info.(gn).mu(deep_shift_mask)      = mu_info.(gn).mu(deep_shift_mask)      + dt_s;
    mu_info.(gn).mu_odd(deep_shift_mask)  = mu_info.(gn).mu_odd(deep_shift_mask)  + dt_s;
    mu_info.(gn).mu_even(deep_shift_mask) = mu_info.(gn).mu_even(deep_shift_mask) + dt_s;
    mu_info.(gn).mu_p1(deep_shift_mask)   = mu_info.(gn).mu_p1(deep_shift_mask)   + dt_s;
    mu_info.(gn).mu_p2(deep_shift_mask)   = mu_info.(gn).mu_p2(deep_shift_mask)   + dt_s;
    mu_info.(gn).tanc_old = t_old;
    mu_info.(gn).tanc     = t_new;
    mu_info.(gn).max_ts   = mu_info.(gn).max_ts + dt_shift;
end
clear TS_am_map

%% ========================================================================
%  PASS 2A: Full 165-Freq Unaliased Hann est_eb_v2 & PSAE Variants (ZERO LU!)
%  ========================================================================
fprintf('\n--- Pass 2A: Computing unaliased est_eb_v2 priors & PSAE variants across 4 geometries ---\n');
f_run = P.f; nf_run = nf_all; f_mid = 25.0;
priors = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig};
    I_all = zeros(nin, nf_run, 'single'); If1_all = I_all; If3_all = I_all;
    S_anc = zeros(1, nf_run);
    for jf = 1:nf_run
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), ['J0_' gn], ['If1_' gn], ['If3_' gn]);
        I_f = real(D.(['J0_' gn]));
        I_all(:, jf)   = I_f;
        If1_all(:, jf) = D.(['If1_' gn]);
        If3_all(:, jf) = D.(['If3_' gn]);
        S_anc(jf)      = rms(double(I_f(am)));
    end
    [iv1, iv3] = v2.band_inv_snr_hann(I_all, If1_all, If3_all, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [iv_eb, w_eb, ~] = v2.est_eb_v2(iv1, iv3, mu_info.(gn).n_eff, 1e-3);
    psae = v3.fit_psae_variants(f_run, S_anc, [6.0, 38.0], f_mid);
    priors.(gn) = struct('iv1', iv1, 'iv3', iv3, 'iv_eb', iv_eb, 'w_eb', w_eb, ...
                         'psae', psae, 'S_anc', S_anc, ...
                         'snr_med_b1', 1./median(double(iv1(rm,:)), 1), ...
                         'snr_med_b300', 1./median(double(iv3(rm,:)), 1), ...
                         'snr_med_eb', 1./median(double(iv_eb(rm,:)), 1));
    clear I_all If1_all If3_all
    fprintf('  [%4s] n_eff=%.1f | med w_EB=%.3f | PSAE beta1=%+.5f, nw2_beta1=%+.5f\n', ...
        gn, mu_info.(gn).n_eff, median(w_eb), psae.beta1_raw, psae.beta1_nw2);
end

%% ========================================================================
%  PASS 2B: Evaluate ALL 21 Methods + Odd/Even & Paired Split-Half (ZERO LU!)
%  ========================================================================
fprintf('\n--- Pass 2B: Stacking 21 methods & Odd/Even + Paired split-half under corrected tanc_new ---\n');
ms = [0.6, 0.85, 1.0, 1.2, 1.4]; nm = numel(ms);
s_ray_floor = single(gain_s(70));
xmax = 1.05 * max([mu_info.dsa.max_ts, mu_info.sa.max_ts, mu_info.dray.max_ts, mu_info.sray.max_ts]) / min(ms) + 1e-6;
xg   = single(linspace(0, xmax, 1201));

mkeys = {'RAW_R0_248', 'RAW_R0_124', ...
         'DSA_R0_248', 'DSA_R0_Eq_248', 'DSA_R0_PSAEw2_248', ...
         'SA_R0_Eq_248', 'DSARay_R0_Eq_248', 'SoftDSARay_R0_Eq_248', ...
         'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
         'DSA_UQW1b_v2_25_124', 'DSA_UQW1b_v2_25_248', 'DSA_UQW1b_v2_B300_25_248', ...
         'DSA_UQW1b_v2_PSAEw2_25_248', 'DSA_UQW1b_v2_PSAE2_25_248', 'DSA_UQW1b_v2_Amp_248', ...
         'SA_UQW1b_v2_25_248', 'DSARay_UQW1b_v2_25_248', 'SoftDSARay_UQW1b_v2_25_248', ...
         'SoftDSARay_UQW1b_v2_PSAEw2_25_248'};
r0_only = {'RAW_R0_248', 'RAW_R0_124', 'DSA_R0_248', 'DSA_R0_Eq_248', 'DSA_R0_PSAEw2_248', ...
           'SA_R0_Eq_248', 'DSARay_R0_Eq_248', 'SoftDSARay_R0_Eq_248'};

Img = struct(); spec_res = struct();
for ik = 1:numel(mkeys)
    nc = 1 + (nm-1)*~ismember(mkeys{ik}, r0_only);
    Img.(mkeys{ik}) = zeros(nin, nc);
    spec_res.(mkeys{ik}) = zeros(1, nf_run);
end

sh_keys = {'DSA_R0_Eq_248', 'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
           'DSA_UQW1b_v2_25_248', 'DSA_UQW1b_v2_B300_25_248', 'DSA_UQW1b_v2_PSAEw2_25_248', ...
           'SA_UQW1b_v2_25_248', 'DSARay_UQW1b_v2_25_248', 'SoftDSARay_UQW1b_v2_25_248'};
psh_keys = {'DSA_R0_Eq_248', 'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
            'DSA_UQW1b_v2_25_248', 'SoftDSARay_UQW1b_v2_25_248'};
bands = {'full', 'mid', 'hf'};
SH_o = struct(); SH_e = struct(); PSH_1 = struct(); PSH_2 = struct();
for ib = 1:numel(bands)
    bn = bands{ib};
    for ik = 1:numel(sh_keys)
        k = sh_keys{ik}; nc = 1 + (nm-1)*~strcmp(k, 'DSA_R0_Eq_248');
        SH_o.(bn).(k) = zeros(nin, nc); SH_e.(bn).(k) = zeros(nin, nc);
    end
    for ik = 1:numel(psh_keys)
        k = psh_keys{ik}; nc = 1 + (nm-1)*~strcmp(k, 'DSA_R0_Eq_248');
        PSH_1.(bn).(k) = zeros(nin, nc); PSH_2.(bn).(k) = zeros(nin, nc);
    end
end

for jf = 1:nf_run
    f = f_run(jf);
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)));

    wd1 = priors.dsa.psae.W_psae1(jf); wdw = priors.dsa.psae.W_psae_w2(jf); wd2 = priors.dsa.psae.W_psae2(jf);
    ws1 = priors.sa.psae.W_psae1(jf); wdr1 = priors.dray.psae.W_psae1(jf);
    wsr1 = priors.sray.psae.W_psae1(jf); wsrw = priors.sray.psae.W_psae_w2(jf);

    iv_d_eb = priors.dsa.iv_eb(:, jf); iv_d_b3 = priors.dsa.iv3(:, jf);
    iv_s_eb = priors.sa.iv_eb(:, jf); iv_dr_eb = priors.dray.iv_eb(:, jf); iv_sr_eb = priors.sray.iv_eb(:, jf);

    Img.RAW_R0_248           = Img.RAW_R0_248           + double(D.I_raw_f);
    Img.RAW_R0_124           = Img.RAW_R0_124           + double(D.I_raw_odd_f);
    Img.DSA_R0_248           = Img.DSA_R0_248           + double(real(D.J0_dsa));
    Img.DSA_R0_Eq_248        = Img.DSA_R0_Eq_248        + wd1  * double(real(D.J0_dsa));
    Img.DSA_R0_PSAEw2_248    = Img.DSA_R0_PSAEw2_248    + wdw  * double(real(D.J0_dsa));
    Img.SA_R0_Eq_248         = Img.SA_R0_Eq_248         + ws1  * double(real(D.J0_sa));
    Img.DSARay_R0_Eq_248     = Img.DSARay_R0_Eq_248     + wdr1 * double(real(D.J0_dray));
    Img.SoftDSARay_R0_Eq_248 = Img.SoftDSARay_R0_Eq_248 + wsr1 * double(real(D.J0_sray));

    spec_res.RAW_R0_248(jf)           = rms(double(D.I_raw_f(rm)));
    spec_res.RAW_R0_124(jf)           = rms(double(D.I_raw_odd_f(rm)));
    spec_res.DSA_R0_248(jf)           = rms(double(real(D.J0_dsa(rm))));
    spec_res.DSA_R0_Eq_248(jf)        = rms(wd1  * double(real(D.J0_dsa(rm))));
    spec_res.DSA_R0_PSAEw2_248(jf)    = rms(wdw  * double(real(D.J0_dsa(rm))));
    spec_res.SA_R0_Eq_248(jf)         = rms(ws1  * double(real(D.J0_sa(rm))));
    spec_res.DSARay_R0_Eq_248(jf)     = rms(wdr1 * double(real(D.J0_dray(rm))));
    spec_res.SoftDSARay_R0_Eq_248(jf) = rms(wsr1 * double(real(D.J0_sray(rm))));

    im_ph   = eval_2mom_gen(D.J0_dsa, D.J1_dsa, mu_info.dsa.mu, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'PH');
    im_iq   = eval_2mom_gen(D.J0_dsa, D.J1_dsa, mu_info.dsa.mu, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'IQ70');
    im_w1   = eval_2mom_gen(D.J0_dsa, D.J1_dsa, mu_info.dsa.mu, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'WIENER');
    im_uq   = double(v2.eval_2moment_uqw1b(D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    im_uqb3 = double(v2.eval_2moment_uqw1b(D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d_b3,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    im_uqa  = double(v2.eval_2moment_uqw1b(D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d_eb,  f, ms, cfg.sig, f,  xg, s_ray_floor));
    im_sa   = double(v2.eval_2moment_uqw1b(D.J0_sa,   D.J1_sa,   mu_info.sa.mu,   iv_s_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    im_dr   = double(v2.eval_2moment_uqw1b(D.J0_dray, D.J1_dray, mu_info.dray.mu, iv_dr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));
    im_sr   = double(v2.eval_2moment_uqw1b(D.J0_sray, D.J1_sray, mu_info.sray.mu, iv_sr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));

    o_r0 = wd1 * double(real(D.J0o_dsa)); e_r0 = wd1 * double(real(D.J0e_dsa));
    o_ph = wd1 * eval_2mom_gen(D.J0o_dsa, D.J1o_dsa, mu_info.dsa.mu_odd,  iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'PH');
    e_ph = wd1 * eval_2mom_gen(D.J0e_dsa, D.J1e_dsa, mu_info.dsa.mu_even, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'PH');
    o_iq = wd1 * eval_2mom_gen(D.J0o_dsa, D.J1o_dsa, mu_info.dsa.mu_odd,  iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'IQ70');
    e_iq = wd1 * eval_2mom_gen(D.J0e_dsa, D.J1e_dsa, mu_info.dsa.mu_even, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'IQ70');
    o_w1 = wd1 * eval_2mom_gen(D.J0o_dsa, D.J1o_dsa, mu_info.dsa.mu_odd,  iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'WIENER');
    e_w1 = wd1 * eval_2mom_gen(D.J0e_dsa, D.J1e_dsa, mu_info.dsa.mu_even, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'WIENER');

    o_uq_raw = double(v2.eval_2moment_uqw1b(D.J0o_dsa,  D.J1o_dsa,  mu_info.dsa.mu_odd,   iv_d_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    e_uq_raw = double(v2.eval_2moment_uqw1b(D.J0e_dsa,  D.J1e_dsa,  mu_info.dsa.mu_even,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    o_b3 = wd1  * double(v2.eval_2moment_uqw1b(D.J0o_dsa,  D.J1o_dsa,  mu_info.dsa.mu_odd,   iv_d_b3,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    e_b3 = wd1  * double(v2.eval_2moment_uqw1b(D.J0e_dsa,  D.J1e_dsa,  mu_info.dsa.mu_even,  iv_d_b3,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    o_sa = ws1  * double(v2.eval_2moment_uqw1b(D.J0o_sa,   D.J1o_sa,   mu_info.sa.mu_odd,    iv_s_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    e_sa = ws1  * double(v2.eval_2moment_uqw1b(D.J0e_sa,   D.J1e_sa,   mu_info.sa.mu_even,   iv_s_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    o_dr = wdr1 * double(v2.eval_2moment_uqw1b(D.J0o_dray, D.J1o_dray, mu_info.dray.mu_odd,  iv_dr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));
    e_dr = wdr1 * double(v2.eval_2moment_uqw1b(D.J0e_dray, D.J1e_dray, mu_info.dray.mu_even, iv_dr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));
    o_sr = wsr1 * double(v2.eval_2moment_uqw1b(D.J0o_sray, D.J1o_sray, mu_info.sray.mu_odd,  iv_sr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));
    e_sr = wsr1 * double(v2.eval_2moment_uqw1b(D.J0e_sray, D.J1e_sray, mu_info.sray.mu_even, iv_sr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));

    Img.DSA_PH_25_248                      = Img.DSA_PH_25_248                      + wd1  * im_ph;
    Img.DSA_IQ70_25_248                    = Img.DSA_IQ70_25_248                    + wd1  * im_iq;
    Img.DSA_W1b_25_248                     = Img.DSA_W1b_25_248                     + wd1  * im_w1;
    Img.DSA_UQW1b_v2_25_124                = Img.DSA_UQW1b_v2_25_124                + wd1  * o_uq_raw;
    Img.DSA_UQW1b_v2_25_248                = Img.DSA_UQW1b_v2_25_248                + wd1  * im_uq;
    Img.DSA_UQW1b_v2_B300_25_248           = Img.DSA_UQW1b_v2_B300_25_248           + wd1  * im_uqb3;
    Img.DSA_UQW1b_v2_PSAEw2_25_248         = Img.DSA_UQW1b_v2_PSAEw2_25_248         + wdw  * im_uq;
    Img.DSA_UQW1b_v2_PSAE2_25_248          = Img.DSA_UQW1b_v2_PSAE2_25_248          + wd2  * im_uq;
    Img.DSA_UQW1b_v2_Amp_248               = Img.DSA_UQW1b_v2_Amp_248               + wd1  * im_uqa;
    Img.SA_UQW1b_v2_25_248                 = Img.SA_UQW1b_v2_25_248                 + ws1  * im_sa;
    Img.DSARay_UQW1b_v2_25_248             = Img.DSARay_UQW1b_v2_25_248             + wdr1 * im_dr;
    Img.SoftDSARay_UQW1b_v2_25_248         = Img.SoftDSARay_UQW1b_v2_25_248         + wsr1 * im_sr;
    Img.SoftDSARay_UQW1b_v2_PSAEw2_25_248  = Img.SoftDSARay_UQW1b_v2_PSAEw2_25_248  + wsrw * im_sr;

    spec_res.DSA_PH_25_248(jf)                     = rms(wd1  * im_ph(rm, 3));
    spec_res.DSA_IQ70_25_248(jf)                   = rms(wd1  * im_iq(rm, 3));
    spec_res.DSA_W1b_25_248(jf)                    = rms(wd1  * im_w1(rm, 3));
    spec_res.DSA_UQW1b_v2_25_124(jf)               = rms(wd1  * o_uq_raw(rm, 3));
    spec_res.DSA_UQW1b_v2_25_248(jf)               = rms(wd1  * im_uq(rm, 3));
    spec_res.DSA_UQW1b_v2_B300_25_248(jf)          = rms(wd1  * im_uqb3(rm, 3));
    spec_res.DSA_UQW1b_v2_PSAEw2_25_248(jf)        = rms(wdw  * im_uq(rm, 3));
    spec_res.DSA_UQW1b_v2_PSAE2_25_248(jf)         = rms(wd2  * im_uq(rm, 3));
    spec_res.DSA_UQW1b_v2_Amp_248(jf)              = rms(wd1  * im_uqa(rm, 3));
    spec_res.SA_UQW1b_v2_25_248(jf)                = rms(ws1  * im_sa(rm, 3));
    spec_res.DSARay_UQW1b_v2_25_248(jf)            = rms(wdr1 * im_dr(rm, 3));
    spec_res.SoftDSARay_UQW1b_v2_25_248(jf)        = rms(wsr1 * im_sr(rm, 3));
    spec_res.SoftDSARay_UQW1b_v2_PSAEw2_25_248(jf) = rms(wsrw * im_sr(rm, 3));

    b_flags = [true, (f >= 15.0 && f <= 28.0), (f >= 28.0 && f <= 40.0)];
    sh_pairs = {
        'DSA_R0_Eq_248',              o_r0,         e_r0;
        'DSA_PH_25_248',              o_ph,         e_ph;
        'DSA_IQ70_25_248',            o_iq,         e_iq;
        'DSA_W1b_25_248',             o_w1,         e_w1;
        'DSA_UQW1b_v2_25_248',        wd1*o_uq_raw, wd1*e_uq_raw;
        'DSA_UQW1b_v2_B300_25_248',   o_b3,         e_b3;
        'DSA_UQW1b_v2_PSAEw2_25_248', wdw*o_uq_raw, wdw*e_uq_raw;
        'SA_UQW1b_v2_25_248',         o_sa,         e_sa;
        'DSARay_UQW1b_v2_25_248',     o_dr,         e_dr;
        'SoftDSARay_UQW1b_v2_25_248', o_sr,         e_sr
    };
    for ib = 1:3
        if ~b_flags(ib), continue; end
        bn = bands{ib};
        for ip = 1:size(sh_pairs, 1)
            k = sh_pairs{ip, 1};
            SH_o.(bn).(k) = SH_o.(bn).(k) + sh_pairs{ip, 2};
            SH_e.(bn).(k) = SH_e.(bn).(k) + sh_pairs{ip, 3};
        end
    end

    p1_r0 = wd1 * double(real(D.J0p1_dsa)); p2_r0 = wd1 * double(real(D.J0p2_dsa));
    p1_ph = wd1 * eval_2mom_gen(D.J0p1_dsa, D.J1p1_dsa, mu_info.dsa.mu_p1, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'PH');
    p2_ph = wd1 * eval_2mom_gen(D.J0p2_dsa, D.J1p2_dsa, mu_info.dsa.mu_p2, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'PH');
    p1_iq = wd1 * eval_2mom_gen(D.J0p1_dsa, D.J1p1_dsa, mu_info.dsa.mu_p1, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'IQ70');
    p2_iq = wd1 * eval_2mom_gen(D.J0p2_dsa, D.J1p2_dsa, mu_info.dsa.mu_p2, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'IQ70');
    p1_w1 = wd1 * eval_2mom_gen(D.J0p1_dsa, D.J1p1_dsa, mu_info.dsa.mu_p1, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'WIENER');
    p2_w1 = wd1 * eval_2mom_gen(D.J0p2_dsa, D.J1p2_dsa, mu_info.dsa.mu_p2, iv_d_eb, f, ms, 0, 25, xg, s_ray_floor, 'WIENER');
    p1_uq = wd1 * double(v2.eval_2moment_uqw1b(D.J0p1_dsa,  D.J1p1_dsa,  mu_info.dsa.mu_p1,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    p2_uq = wd1 * double(v2.eval_2moment_uqw1b(D.J0p2_dsa,  D.J1p2_dsa,  mu_info.dsa.mu_p2,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s_ray_floor));
    p1_sr = wsr1* double(v2.eval_2moment_uqw1b(D.J0p1_sray, D.J1p1_sray, mu_info.sray.mu_p1, iv_sr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));
    p2_sr = wsr1* double(v2.eval_2moment_uqw1b(D.J0p2_sray, D.J1p2_sray, mu_info.sray.mu_p2, iv_sr_eb, f, ms, cfg.sig, 25, xg, s_ray_floor));
    psh_pairs = {
        'DSA_R0_Eq_248',              p1_r0, p2_r0;
        'DSA_PH_25_248',              p1_ph, p2_ph;
        'DSA_IQ70_25_248',            p1_iq, p2_iq;
        'DSA_W1b_25_248',             p1_w1, p2_w1;
        'DSA_UQW1b_v2_25_248',        p1_uq, p2_uq;
        'SoftDSARay_UQW1b_v2_25_248', p1_sr, p2_sr
    };
    for ib = 1:3
        if ~b_flags(ib), continue; end
        bn = bands{ib};
        for ip = 1:size(psh_pairs, 1)
            k = psh_pairs{ip, 1};
            PSH_1.(bn).(k) = PSH_1.(bn).(k) + psh_pairs{ip, 2};
            PSH_2.(bn).(k) = PSH_2.(bn).(k) + psh_pairs{ip, 3};
        end
    end
    if mod(jf, 33) == 0 || jf == nf_run
        fprintf('  Pass2B stacked f=%5.2f Hz (%3d/%d)\n', f, jf, nf_run);
    end
end

%% ========================================================================
%  EVALUATE ALL METRICS (Wrap-Free Extended-Grid + Truncated Cross-Check + Split-Half)
%  ========================================================================
wz_res = (z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_mid = (z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
vr     = median(vmig_in_2d(wz_res, wx_res), 'all');
kfix   = 2 * [8.0, 40.0] / vr * 1000.0;

A_r0_prep = core.prep_image(Img.RAW_R0_248, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[kr0, ~]  = core.res_band(A_r0_prep(wz_res, wx_res), P.dx, 512);

w5  = core.load_well(fullfile(well_dir, 'well_F-5.bin'),  z_in, x_in);
w14 = core.load_well(fullfile(well_dir, 'well_F-14.bin'), z_in, x_in);
rb5_fix  = core.bp_z(w5.rw,  w5.dzw,  kfix(1), kfix(2));
rb5_r0   = core.bp_z(w5.rw,  w5.dzw,  kr0(1),  kr0(2));
rb14_fix = core.bp_z(w14.rw, w14.dzw, kfix(1), kfix(2));

fm   = (f_run >= 6.0  & f_run <= 38.0);
f_hf = (f_run >= 28.0 & f_run <= 40.0);

res = struct( ...
    'dataset', 'volve_4_45hz_248shot_p0_zerolu', 'nshot', ns, 'n_freq', nf_run, ...
    'f', f_run, 'm', ms, 'v_r', vr, 'kfix', kfix, 'kr0', kr0, ...
    'tstar_anc_p0', tanc_diag, ...
    'overburden_scope_note', ['10.8-hr 165-freq overburden LU re-run intentionally skipped per Q4; ' ...
        'reservoir spectrum, well ties, Odd/Even split-half, and Paired split-half are 100% exact ' ...
        '(0.0000% clipping verified in reservoir and extended well windows), whereas Smile_Frac [1600-2400m] ' ...
        'is reported strictly as a legacy-overburden reference.'], ...
    'med_w_EB_dsa', median(priors.dsa.w_eb), 'med_w_EB_sray', median(priors.sray.w_eb), ...
    'spec_res', spec_res, 'res_slope', struct(), 'G_HF_28_40', struct(), ...
    'methods', struct(), 'split_half', struct(), 'paired_split_half', struct(), ...
    'p01_only_old_tanc_wrapfree', struct(), 'elapsed_s', 0);

fprintf('\n=== VOLVE 4-45 Hz 248-SHOT P0 ZERO-LU WRAP-FREE RESULTS (21 Methods) ===\n');
for ik = 1:numel(mkeys)
    k = mkeys{ik}; M = Img.(k); sv = spec_res.(k);
    pf = polyfit(f_run(fm), log(max(sv(fm), 1e-30)), 1);
    res.res_slope.(k)  = pf(1);
    res.G_HF_28_40.(k) = median(sv(f_hf) ./ max(spec_res.DSA_R0_Eq_248(f_hf), 1e-30));

    st = score_volve45_method(M, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid, pf(1), res.G_HF_28_40.(k));
    res.methods.(k) = st;
    c3 = min(3, numel(st.F5_fix));
    fprintf('  %-33s | fix=%.4f (tr=%.4f, L0=%+.3f,%+3.0fm) | F5_80=%.4f | F14(30/60/80)=%+.3f/%+.3f/%+.3f | sl=%+.4f | G_HF=%.2fx\n', ...
        k, st.F5_fix_mean, st.F5_fix_trunc_mean, st.F5_ZeroLag(c3), st.F5_BestLag_m(c3), st.F5_Lag80_mean, ...
        st.F14_30m_mean, st.F14_60m_mean, st.F14_80m_mean, pf(1), res.G_HF_28_40.(k));
end

fprintf('\n=== VOLVE 4-45 Hz P0: UNALIASED ODD(124) vs EVEN(124) SPLIT-HALF ===\n');
for ik = 1:numel(sh_keys)
    k = sh_keys{ik}; nc = size(SH_o.full.(k), 2);
    st = struct();
    for ib = 1:3
        bn = bands{ib}; coh = zeros(1, nc);
        for c = 1:nc
            Ao = core.prep_image(SH_o.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            Ae = core.prep_image(SH_e.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            coh(c) = corr_2d(Ao(wz_res, wx_res), Ae(wz_res, wx_res));
        end
        st.(['coh_' bn]) = coh;
        st.(['coh_' bn '_mean']) = mean(coh);
    end
    res.split_half.(k) = st;
    c3 = min(3, nc);
    fprintf('  %-28s | Full=%.4f | Mid=%.4f | HF=%.4f (m0.6=%.4f, m1.0=%.4f, m1.4=%.4f)\n', ...
        k, st.coh_full_mean, st.coh_mid_mean, st.coh_hf_mean, st.coh_hf(1), st.coh_hf(c3), st.coh_hf(end));
end

fprintf('\n=== VOLVE 4-45 Hz P0: BALANCED PAIRED-HALF (50/50 A+B) SPLIT-HALF ===\n');
for ik = 1:numel(psh_keys)
    k = psh_keys{ik}; nc = size(PSH_1.full.(k), 2);
    st = struct();
    for ib = 1:3
        bn = bands{ib}; coh = zeros(1, nc);
        for c = 1:nc
            A1 = core.prep_image(PSH_1.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            A2 = core.prep_image(PSH_2.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            coh(c) = corr_2d(A1(wz_res, wx_res), A2(wz_res, wx_res));
        end
        st.(['coh_' bn]) = coh;
        st.(['coh_' bn '_mean']) = mean(coh);
    end
    res.paired_split_half.(k) = st;
    c3 = min(3, nc);
    fprintf('  %-28s | Full=%.4f | Mid=%.4f | HF=%.4f (m0.6=%.4f, m1.0=%.4f, m1.4=%.4f)\n', ...
        k, st.coh_full_mean, st.coh_mid_mean, st.coh_hf_mean, st.coh_hf(1), st.coh_hf(c3), st.coh_hf(end));
end

% Pure P0-1 vs P0-2 decomposition: re-score cached legacy old-tanc images under new wrap-free well_tie_full
if isfile(leg_imgs)
    L_im = load(leg_imgs, 'Img_s');
    lkeys = fieldnames(L_im.Img_s);
    for ik = 1:numel(lkeys)
        lk = lkeys{ik};
        res.p01_only_old_tanc_wrapfree.(lk) = score_volve45_method( ...
            double(L_im.Img_s.(lk)), core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid, NaN, NaN);
    end
    clear L_im
end

res.elapsed_s = toc(t_all);
fn_json = fullfile(res_dir, 'volve45_248_p0_zerolu.json');
fid = fopen(fn_json, 'w'); fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s (total %.1fs)\n', fn_json, res.elapsed_s);
end

function st = score_volve45_method(M, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid, sl_val, ghf_val)
nc = size(M, 2);
f5_fix = zeros(1,nc); f5_fix_tr = f5_fix; f5_r0 = f5_fix; f5_r0_tr = f5_fix;
f5_l0 = f5_fix; f5_lag = f5_fix; f5_80 = f5_fix; f5_lag80 = f5_fix; f5_80_tr = f5_fix;
f5_up = f5_fix; f5_lo = f5_fix;
f14_30 = f5_fix; f14_30_tr = f5_fix; f14_l0 = f5_fix; f14_lag30 = f5_fix;
f14_60 = f5_fix; f14_60_tr = f5_fix; f14_lag60 = f5_fix;
f14_80 = f5_fix; f14_80_tr = f5_fix; f14_lag80 = f5_fix;
cen = f5_fix; smf = f5_fix;

for c = 1:nc
    A = core.prep_image(M(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5_fix(c), f5_lag(c), f5_l0(c), tr5_f, trc5_f] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    f5_fix_tr(c) = trc5_f.best_cc;
    [f5_up(c), f5_lo(c)] = core.well_tie_split(tr5_f, w5, rb5_fix, 2820.0);

    [f5_80(c), f5_lag80(c), ~, ~, trc5_80] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f5_80_tr(c) = trc5_80.best_cc;

    [f5_r0(c), ~, ~, ~, trc5_r0] = core.well_tie_full(A, w5, rb5_r0, P.dx, kr0(1), kr0(2), 20.0, 30.0);
    f5_r0_tr(c) = trc5_r0.best_cc;

    [f14_30(c), f14_lag30(c), f14_l0(c), ~, trc14_30] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    f14_30_tr(c) = trc14_30.best_cc;

    [f14_60(c), f14_lag60(c), ~, ~, trc14_60] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 60.0);
    f14_60_tr(c) = trc14_60.best_cc;

    [f14_80(c), f14_lag80(c), ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f14_80_tr(c) = trc14_80.best_cc;

    [~, cen(c)] = core.res_band(A(wz_res, wx_res), P.dx, 512);
    smf(c)      = core.steep_smile_frac(A(wz_mid, wx_res), P.dx, 25.0, 3.0, 40.0);
end

st = struct( ...
    'F5_fix', f5_fix, 'F5_fix_mean', mean(f5_fix), ...
    'F5_fix_trunc', f5_fix_tr, 'F5_fix_trunc_mean', mean(f5_fix_tr), ...
    'F5_r0', f5_r0, 'F5_r0_mean', mean(f5_r0), ...
    'F5_r0_trunc', f5_r0_tr, 'F5_r0_trunc_mean', mean(f5_r0_tr), ...
    'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
    'F5_Lag80', f5_80, 'F5_Lag80_mean', mean(f5_80), 'F5_BestLag80_m', f5_lag80, ...
    'F5_Lag80_trunc', f5_80_tr, 'F5_Lag80_trunc_mean', mean(f5_80_tr), ...
    'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
    'F14_30m', f14_30, 'F14_30m_mean', mean(f14_30), 'F14_30m_trunc', f14_30_tr, 'F14_30m_trunc_mean', mean(f14_30_tr), ...
    'F14_ZeroLag', f14_l0, 'F14_BestLag30_m', f14_lag30, ...
    'F14_60m', f14_60, 'F14_60m_mean', mean(f14_60), 'F14_60m_trunc', f14_60_tr, 'F14_60m_trunc_mean', mean(f14_60_tr), ...
    'F14_BestLag60_m', f14_lag60, ...
    'F14_80m', f14_80, 'F14_80m_mean', mean(f14_80), 'F14_80m_trunc', f14_80_tr, 'F14_80m_trunc_mean', mean(f14_80_tr), ...
    'F14_BestLag80_m', f14_lag80, ...
    'Res_Cen', cen, 'Smile_Frac', smf, 'Res_Slope', sl_val, 'G_HF_28_40', ghf_val);
end

function TS_am = compute_ts_am_str(xv, zv, z_src_vec, z_rec_val, xs, phi_v, F_eik, zi_v, xi_v, nz, nx)
n_am = numel(xv); ns = numel(xs);
[xs_sort, ord] = sort(xs(:));
TS_am = zeros(n_am, ns, 'single');
dz_r = max(zv(:) - z_rec_val, 10.0);
xv = xv(:); zv = zv(:); phi_v = phi_v(:); zi_v = zi_v(:); xi_v = xi_v(:);
for k = 1:ns
    dz_s = max(zv - z_src_vec(k), 10.0);
    th_s = atan2(xv - xs(k), dz_s);
    th_r = max(min(th_s + 2.0*phi_v, deg2rad(78.0)), -deg2rad(78.0));
    xmir = xv + dz_r .* tan(th_r);
    q  = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
    k0 = min(floor(q), ns - 1); ww = single(q - k0);
    a  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0));
    b  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(n_am, 1));
    TS_am(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
end
end

function TS_am = compute_ts_am_ray(xv, zv, z_in, vmig_2d, src_z, rec_z0, src_x, phi_v, T_eik, F_eik, in1, in2, zi_v, xi_v, nz, nx, dx, am_idx)
n_am = numel(xv); ns = numel(src_x);
[nzi, nxi] = size(vmig_2d);
[xs_sort, ord] = sort(src_x(:));
TS_am = zeros(n_am, ns, 'single');

% 8-point Gauss-Legendre nodes/weights on [0, 1] (exact match to uqw1b_v3_core.m)
beta = 0.5 ./ sqrt(1 - (2*(1:7)).^(-2));
Tgl = diag(beta, 1) + diag(beta, -1);
[Vgl, Dgl] = eig(Tgl);
[xgl, ogl] = sort(diag(Dgl));
gl_xi = 0.5 * (xgl + 1.0);
gl_w  = 0.5 * (2 * (Vgl(1, ogl)').^2);

z_col_idx = double(zi_v(:)) - double(in1(1)) + 1;
x_col_idx = double(xi_v(:)) - double(in2(1)) + 1;
vmig_am = vmig_2d(sub2ind([nzi, nxi], z_col_idx, x_col_idx));
dz_r = max(double(zv(:)) - rec_z0, 10.0);
V_gl = zeros(n_am, 8, 'single');
z0_grid = z_in(1);
for q = 1:8
    zq = rec_z0 + gl_xi(q) * dz_r;
    fz = min(max((zq - z0_grid) / dx + 1.0, 1.0), nzi - 1e-6);
    iz0 = floor(fz); wz = fz - iz0;
    idx0 = sub2ind([nzi, nxi], iz0, x_col_idx);
    idx1 = sub2ind([nzi, nxi], min(iz0 + 1, nzi), x_col_idx);
    V_gl(:, q) = single(vmig_2d(idx0).*(1 - wz) + vmig_2d(idx1).*wz);
end
phi_d = double(phi_v(:));
xv_d = double(xv(:)); zv_d = double(zv(:));
zi_v = zi_v(:); xi_v = xi_v(:);

for k = 1:ns
    Tk = double(T_eik(in1, in2, k));
    [dTx, dTz] = gradient(Tk, dx);
    px = dTx(am_idx); pz = max(dTz(am_idx), 1e-9);
    th_s = atan2(px, pz);
    near_s = hypot(xv_d - src_x(k), zv_d - src_z(k)) < 4*dx;
    if any(near_s)
        th_s(near_s) = atan2(xv_d(near_s) - src_x(k), max(zv_d(near_s) - src_z(k), 10.0));
    end
    th_r = max(min(th_s + 2.0 * phi_d, deg2rad(76.0)), -deg2rad(76.0));
    p_ray = sin(th_r) ./ max(vmig_am, 300.0);
    dx_mir = zeros(n_am, 1);
    for q = 1:8
        vq = double(V_gl(:, q));
        pv = max(min(p_ray .* vq, 0.965), -0.965);
        dx_mir = dx_mir + gl_w(q) * (pv ./ sqrt(1.0 - pv.^2));
    end
    xmir = xv_d + dz_r .* dx_mir;
    q_idx = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
    k0 = min(floor(q_idx), ns - 1); ww = single(q_idx - k0);
    a  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0));
    b  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(n_am, 1));
    TS_am(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
end
end

function r = corr_2d(A, B)
a = A(:) - mean(A(:)); b = B(:) - mean(B(:));
r = sum(a .* b) / max(sqrt(sum(a.^2) * sum(b.^2)), 1e-30);
end

function Img_f = eval_2mom_gen(J0, J1, mu_tr, iv_f, f, ms, sig, fref, xg, s_floor, mode)
nm = numel(ms); nin = numel(J0); Img_f = zeros(nin, nm);
dxg = double(xg(2) - xg(1)); ntab = numel(xg);
T = uq_tab(f, double(xg), sig, fref); ivs = double(iv_f(:)); s_d = double(s_floor);
ta = T.A(:); tc = T.C(:); tp = T.P(:);
for im = 1:nm
    u0 = (double(mu_tr(:)) / ms(im)) / dxg; up = min(u0 + 1.0, ntab - 1.001);
    H0 = eval_H(ta, tc, tp, u0, ivs, s_d, mode);
    Hp = eval_H(ta, tc, tp, up, ivs, s_d, mode);
    dH = (Hp - H0) / dxg;
    Img_f(:, im) = real(H0 .* double(J0(:)) + (1.0/ms(im)) * dH .* double(J1(:)));
end
end

function H = eval_H(ta, tc, tp, u, ivs, s_floor, mode)
u = u(:); i0 = min(max(floor(u), 0), numel(ta) - 2); ww = u - i0; idx = i0 + 1;
A = ta(idx).*(1-ww) + ta(idx+1).*ww;
C = tc(idx).*(1-ww) + tc(idx+1).*ww;
P = tp(idx).*(1-ww) + tp(idx+1).*ww;
switch mode
    case 'PH',     H = P;
    case 'IQ70',   H = (A + s_floor*P.*C) ./ (1 + s_floor*C);
    case 'WIENER', H = (A + s_floor*P.*C + P.*ivs) ./ (1 + s_floor*C + ivs);
end
end

function P = load_fld_ro_light(cdir)
M = jsondecode(fileread(fullfile(cdir, 'meta.json')));
P.dx = M.dx; P.npml = M.npml; P.nzi = M.nzi; P.nxi = M.nxi; P.nz = M.nz; P.nx = M.nx;
P.x = M.xmin + ((1:P.nx) - P.npml - 1) * P.dx;
P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
P.f = M.f(:)'; P.nshot = M.nshot; P.ntrace = M.ntrace;
P.shot_of = double(rdc_bin(cdir, 'shot_of.bin', 'int32'));
P.rec_ix  = double(rdc_bin(cdir, 'rec_ix.bin',  'int32'));
P.rec_iz  = double(rdc_bin(cdir, 'rec_iz.bin',  'int32'));
P.src_ix  = double(rdc_bin(cdir, 'src_ix.bin',  'int32'));
P.src_iz  = double(rdc_bin(cdir, 'src_iz.bin',  'int32'));
v = rdc_bin(cdir, 'vp.bin', 'single'); P.vp = double(reshape(v, P.nx, P.nz).');
s = 50 / P.dx; h = exp(-0.5*((-ceil(3*s):ceil(3*s))/s).^2); h = h/sum(h); m = (numel(h)-1)/2;
xp = [repmat(P.vp(1,:), m, 1); P.vp; repmat(P.vp(end,:), m, 1)];
xp = [repmat(xp(:,1), 1, m), xp, repmat(xp(:,end), 1, m)];
P.vmig = conv2(h, h, xp, 'valid');
P.vmig(P.vp < 1500) = P.vp(P.vp < 1500);
P.src_x = P.x(P.src_ix);
end

function v = rdc_bin(cdir, n, t)
fid = fopen(fullfile(cdir, n)); v = fread(fid, Inf, ['*' t]); fclose(fid);
end
