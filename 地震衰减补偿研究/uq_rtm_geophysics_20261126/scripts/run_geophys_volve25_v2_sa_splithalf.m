function run_geophys_volve25_v2_sa_splithalf()
% Geophysics Remediation Exp 2:
%   Volve 4-25 Hz (85 freqs, 10 m grid) Single-Pass Unified UQW1b-v2 (est_eb_v2 + J0/J1 + DSA(f) + f_ref=25 Hz)
%   + Flat-layer SA_UQW1b control (resolving SA vs DSA contradiction on 4.6 deg Volve)
%   + Odd/Even Shot Split-Half Coherence (full-band & 18-24 Hz high-frequency band)
%
% Strictly read-only on D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld.
% Outputs: results/geophys_volve25_v2_sa_splithalf.json (100% zero-omission).

maxNumCompThreads(10);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('c:\Users\qq175\Downloads\研究'); % uqw1b_v2_core.m
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_closure_20261125\scripts');
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_20261117\scripts');

core = uq_rtm_unified_core();
v2   = uqw1b_v2_core();
cfg  = core.default_cfg('field_obc');

fld_cache = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
P = load_fld_ro(fld_cache);
ns = P.nshot; N = P.nz * P.nx; nf = numel(P.f);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin  = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
irec = sub2ind([P.nz P.nx], P.rec_iz, P.rec_ix);
isrc = sub2ind([P.nz P.nx], P.src_iz, P.src_ix);
col  = sub2ind([N ns], irec, P.shot_of);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
vmig_in = P.vmig(lin);
dxs = median(diff(sort(P.src_x)));

wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
rm = wres_mask(:);

% Blind dip from Stage-4 cached R0
S1 = load(fullfile(fld_cache, 'state1.mat'), 'I');
R0_cached = double(sum(S1.I, 2)); clear S1
R0_2d = core.prep_image(R0_cached, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[phi_eff, c_st] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);

% Precompute DSA & SA geometry + two-way attenuation
rx = P.x(P.rec_ix);
xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
TF = load(fullfile(fld_cache, 'tfields.mat'), 'F');
[th_s_d, th_r_d, t_arr_d, TS_dsa] = v2.precomp_dsa_geom(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, ...
    xr_lo, xr_hi, phi_eff(:), TF.F, Zi(:), Xi(:), P.nz, P.nx);
[th_s_s, th_r_s, t_arr_s, TS_sa]  = v2.precomp_dsa_geom(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, ...
    xr_lo, xr_hi, zeros(nin,1), TF.F, Zi(:), Xi(:), P.nz, P.nx);
clear TF

tstar_anc_dsa = median(double(TS_dsa(anc_mask(:), :)), 'all');
tstar_anc_sa  = median(double(TS_sa(anc_mask(:), :)),  'all');
TS_dsa_rel = max(TS_dsa - single(tstar_anc_dsa), single(0));
TS_sa_rel  = max(TS_sa  - single(tstar_anc_sa),  single(0));

% Block-flip signs (B=1 trace-flip & B=300 shot-flip)
[sgn_b1, sgn_b300] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b1   = single(sgn_b1(:));
sgn_b300 = single(sgn_b300(:).');

% Odd / Even shot split-half masks (sorted by shot x to guarantee interleaved odd/even geometry!)
[~, shot_ord] = sort(P.src_x);
odd_mask  = false(1, ns); odd_mask(shot_ord(1:2:ns))  = true;
even_mask = false(1, ns); even_mask(shot_ord(2:2:ns)) = true;

fprintf('=== Exp 2: Volve 4-25 Hz Single-Pass UQW1b-v2 + SA Control + Odd/Even Split-Half (nf=%d, ns=%d, dxs=%.1fm) ===\n', ...
    nf, ns, dxs);

% Single-pass 2-moment storage (tiny RAM: ~250 MB total for all 85 freqs!)
J0_d = complex(zeros(nin, nf, 'single')); J1_d = J0_d; mu_d = zeros(nin, nf, 'single');
J0_s = complex(zeros(nin, nf, 'single')); J1_s = J0_s; mu_s = zeros(nin, nf, 'single');
J0_odd  = complex(zeros(nin, nf, 'single')); J1_odd  = J0_odd;  mu_odd  = zeros(nin, nf, 'single');
J0_even = complex(zeros(nin, nf, 'single')); J1_even = J0_even; mu_even = zeros(nin, nf, 'single');

I_raw = zeros(nin, nf, 'single');
I_dsa = zeros(nin, nf, 'single'); If1_dsa = I_dsa; If3_dsa = I_dsa;
I_sa  = zeros(nin, nf, 'single'); If1_sa  = I_sa;  If3_sa  = I_sa;
n_eff_d_vec = zeros(1, nf); n_eff_s_vec = zeros(1, nf);

for jf = 1:nf
    t0 = tic; f = P.f(jf);
    [L, U, Pp, Qq, R] = lu(helm_op(P.vmig, f, P));
    b = zeros(N, ns); b(sub2ind([N ns], isrc, (1:ns)')) = -P.W(jf) / P.dx^2;
    Us = Qq * (U \ (L \ (Pp * (R \ b))));
    Us = conj(single(Us(lin, :))) * single((2*pi*f)^2);

    b = zeros(N, ns); b(col) = P.D(:, jf);
    V = -(R \ (Pp' * (L' \ (U' \ (Qq' * b))))) / P.dx^2;
    V_in = single(V(lin, :));

    b = zeros(N, ns); b(col) = P.D(:, jf) .* sgn_b1;
    Vf1 = -(R \ (Pp' * (L' \ (U' \ (Qq' * b))))) / P.dx^2;
    Vf1_in = single(Vf1(lin, :));
    clear L U Pp Qq R b V Vf1

    % Frequency-dependent Nyquist DSA(f) & SA(f)
    w_d = v2.dsa_nyquist_weights(th_s_d, th_r_d, t_arr_d, vmig_in, dxs, f, 50.0);
    w_s = v2.dsa_nyquist_weights(th_s_s, th_r_s, t_arr_s, vmig_in, dxs, f, 50.0);
    n_eff_d_vec(jf) = median((sum(w_d(rm,:), 2).^2) ./ max(sum(w_d(rm,:).^2, 2), 1e-12));
    n_eff_s_vec(jf) = median((sum(w_s(rm,:), 2).^2) ./ max(sum(w_s(rm,:).^2, 2), 1e-12));

    % RAW R0
    I_raw(:, jf) = sum(real(Us .* V_in), 2);

    % DSA(f) 2-moment + B=300 & B=1
    [J0_d(:,jf), J1_d(:,jf), mu_d(:,jf), I_dsa(:,jf), If3_dsa(:,jf)] = ...
        v2.accum_2moment_step(Us, V_in, w_d, TS_dsa_rel, sgn_b300);
    If1_dsa(:, jf) = sum(w_d .* real(Us .* Vf1_in), 2);

    % SA(f) 2-moment + B=300 & B=1
    [J0_s(:,jf), J1_s(:,jf), mu_s(:,jf), I_sa(:,jf), If3_sa(:,jf)] = ...
        v2.accum_2moment_step(Us, V_in, w_s, TS_sa_rel, sgn_b300);
    If1_sa(:, jf)  = sum(w_s .* real(Us .* Vf1_in), 2);

    % Odd / Even shot split-half 2-moment in DSA(f)
    w_odd  = w_d(:, odd_mask);  w_even = w_d(:, even_mask);
    [J0_odd(:,jf),  J1_odd(:,jf),  mu_odd(:,jf),  ~, ~] = ...
        v2.accum_2moment_step(Us(:,odd_mask),  V_in(:,odd_mask),  w_odd,  TS_dsa_rel(:,odd_mask),  sgn_b300(odd_mask));
    [J0_even(:,jf), J1_even(:,jf), mu_even(:,jf), ~, ~] = ...
        v2.accum_2moment_step(Us(:,even_mask), V_in(:,even_mask), w_even, TS_dsa_rel(:,even_mask), sgn_b300(even_mask));

    clear Us V_in Vf1_in w_d w_s w_odd w_even
    if mod(jf, 15) == 0 || jf == nf || jf == 1
        fprintf('  Pass1 f=%5.2f Hz (%2d/%d): %.1fs\n', f, jf, nf, toc(t0));
    end
end

% Hann-windowed inverse SNR & Zero-parameter Empirical Bayes est_eb_v2
[iv1_d, iv3_d] = v2.band_inv_snr_hann(I_dsa, If1_dsa, If3_dsa, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
[iv1_s, iv3_s] = v2.band_inv_snr_hann(I_sa,  If1_sa,  If3_sa,  P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
[iv_eb_d, w_eb_d, ~] = v2.est_eb_v2(iv1_d, iv3_d, median(n_eff_d_vec), 1e-3);
[iv_eb_s, w_eb_s, ~] = v2.est_eb_v2(iv1_s, iv3_s, median(n_eff_s_vec), 1e-3);

% PSAE shallow spectral anchor [1000-1600 m]
f_mid = 14.5;
[W_eq_d, beta_d, ~, ~] = v2.fit_psae_anchor(P.f, I_dsa, anc_mask, [6.0, 22.0], f_mid, TS_dsa);
[W_eq_s, beta_s, ~, ~] = v2.fit_psae_anchor(P.f, I_sa,  anc_mask, [6.0, 22.0], f_mid, TS_sa);
fprintf('PSAE beta: DSA(f)=%+.5f /Hz | SA(f)=%+.5f /Hz | med w_EB: DSA=%.3f, SA=%.3f\n', ...
    beta_d, beta_s, median(w_eb_d), median(w_eb_s));

% Evaluate full-shot & odd/even split-half images via 2-moment (instantaneous!)
ms = [0.5, 0.7, 1.0, 1.4, 2.0]; nm = numel(ms);
s70 = single(gain_s(70));
xmax = 1.05 * max(double(max(TS_dsa_rel(:))), double(max(TS_sa_rel(:)))) / min(ms) + 1e-6;
xg   = single(linspace(0, xmax, 1201));

mkeys = {'RAW_R0', 'DSA_R0', 'DSA_R0_Eq', 'SA_R0', 'SA_R0_Eq', ...
         'DSA_PH_25', 'DSA_IQ70_25', 'DSA_W1b_25', ...
         'DSA_UQW1b_v2_25', 'DSA_UQW1b_v2_Amp', 'SA_UQW1b_v2_25'};
r0_only = {'RAW_R0', 'DSA_R0', 'DSA_R0_Eq', 'SA_R0', 'SA_R0_Eq'};

Img = struct(); spec_res = struct();
for ik = 1:numel(mkeys)
    nc = 1 + (nm-1)*~ismember(mkeys{ik}, r0_only);
    Img.(mkeys{ik}) = zeros(nin, nc);
    spec_res.(mkeys{ik}) = zeros(1, nf);
end

% Split-half keys (both full-band 4-25 Hz and HF band 18-24 Hz!)
sh_keys = {'DSA_R0_Eq', 'DSA_PH_25', 'DSA_IQ70_25', 'DSA_W1b_25', 'DSA_UQW1b_v2_25'};
SH_odd_full  = struct(); SH_even_full = struct();
SH_odd_hf    = struct(); SH_even_hf   = struct();
for ik = 1:numel(sh_keys)
    nc = 1 + (nm-1)*~strcmp(sh_keys{ik}, 'DSA_R0_Eq');
    SH_odd_full.(sh_keys{ik})  = zeros(nin, nc); SH_even_full.(sh_keys{ik}) = zeros(nin, nc);
    SH_odd_hf.(sh_keys{ik})    = zeros(nin, nc); SH_even_hf.(sh_keys{ik})   = zeros(nin, nc);
end

for jf = 1:nf
    f = P.f(jf); wd = double(W_eq_d(jf)); ws = double(W_eq_s(jf));
    is_hf = (f >= 18.0 && f <= 24.0);

    Img.RAW_R0    = Img.RAW_R0    + double(I_raw(:,jf));
    Img.DSA_R0    = Img.DSA_R0    + double(I_dsa(:,jf));
    Img.DSA_R0_Eq = Img.DSA_R0_Eq + wd * double(I_dsa(:,jf));
    Img.SA_R0     = Img.SA_R0     + double(I_sa(:,jf));
    Img.SA_R0_Eq  = Img.SA_R0_Eq  + ws * double(I_sa(:,jf));

    spec_res.RAW_R0(jf)    = rms(double(I_raw(rm,jf)));
    spec_res.DSA_R0(jf)    = rms(double(I_dsa(rm,jf)));
    spec_res.DSA_R0_Eq(jf) = rms(wd * double(I_dsa(rm,jf)));
    spec_res.SA_R0(jf)     = rms(double(I_sa(rm,jf)));
    spec_res.SA_R0_Eq(jf)  = rms(ws * double(I_sa(rm,jf)));

    % 2-moment evaluations
    im_ph   = eval_2mom_gen(J0_d(:,jf), J1_d(:,jf), mu_d(:,jf), iv_eb_d(:,jf), f, ms, 0.0,     25.0, xg, s70, 'PH');
    im_iq   = eval_2mom_gen(J0_d(:,jf), J1_d(:,jf), mu_d(:,jf), iv_eb_d(:,jf), f, ms, 0.0,     25.0, xg, s70, 'IQ70');
    im_w1b  = eval_2mom_gen(J0_d(:,jf), J1_d(:,jf), mu_d(:,jf), iv_eb_d(:,jf), f, ms, 0.0,     25.0, xg, s70, 'WIENER');
    im_uq25 = double(v2.eval_2moment_uqw1b(J0_d(:,jf), J1_d(:,jf), mu_d(:,jf), iv_eb_d(:,jf), f, ms, cfg.sig, 25.0, xg, s70));
    im_uqa  = double(v2.eval_2moment_uqw1b(J0_d(:,jf), J1_d(:,jf), mu_d(:,jf), iv_eb_d(:,jf), f, ms, cfg.sig, f,    xg, s70));
    im_sa25 = double(v2.eval_2moment_uqw1b(J0_s(:,jf), J1_s(:,jf), mu_s(:,jf), iv_eb_s(:,jf), f, ms, cfg.sig, 25.0, xg, s70));

    Img.DSA_PH_25        = Img.DSA_PH_25        + wd * im_ph;
    Img.DSA_IQ70_25      = Img.DSA_IQ70_25      + wd * im_iq;
    Img.DSA_W1b_25       = Img.DSA_W1b_25       + wd * im_w1b;
    Img.DSA_UQW1b_v2_25  = Img.DSA_UQW1b_v2_25  + wd * im_uq25;
    Img.DSA_UQW1b_v2_Amp = Img.DSA_UQW1b_v2_Amp + wd * im_uqa;
    Img.SA_UQW1b_v2_25   = Img.SA_UQW1b_v2_25   + ws * im_sa25;

    spec_res.DSA_PH_25(jf)        = rms(wd * im_ph(rm, 3));
    spec_res.DSA_IQ70_25(jf)      = rms(wd * im_iq(rm, 3));
    spec_res.DSA_W1b_25(jf)       = rms(wd * im_w1b(rm, 3));
    spec_res.DSA_UQW1b_v2_25(jf)  = rms(wd * im_uq25(rm, 3));
    spec_res.DSA_UQW1b_v2_Amp(jf) = rms(wd * im_uqa(rm, 3));
    spec_res.SA_UQW1b_v2_25(jf)   = rms(ws * im_sa25(rm, 3));

    % Odd / Even split-half images (using same iv_eb_d scaled by 2 for half-fold)
    iv_half = iv_eb_d(:, jf);
    o_r0 = wd * double(real(J0_odd(:,jf)));  e_r0 = wd * double(real(J0_even(:,jf)));
    o_ph = wd * eval_2mom_gen(J0_odd(:,jf),  J1_odd(:,jf),  mu_odd(:,jf),  iv_half, f, ms, 0.0, 25.0, xg, s70, 'PH');
    e_ph = wd * eval_2mom_gen(J0_even(:,jf), J1_even(:,jf), mu_even(:,jf), iv_half, f, ms, 0.0, 25.0, xg, s70, 'PH');
    o_iq = wd * eval_2mom_gen(J0_odd(:,jf),  J1_odd(:,jf),  mu_odd(:,jf),  iv_half, f, ms, 0.0, 25.0, xg, s70, 'IQ70');
    e_iq = wd * eval_2mom_gen(J0_even(:,jf), J1_even(:,jf), mu_even(:,jf), iv_half, f, ms, 0.0, 25.0, xg, s70, 'IQ70');
    o_w1 = wd * eval_2mom_gen(J0_odd(:,jf),  J1_odd(:,jf),  mu_odd(:,jf),  iv_half, f, ms, 0.0, 25.0, xg, s70, 'WIENER');
    e_w1 = wd * eval_2mom_gen(J0_even(:,jf), J1_even(:,jf), mu_even(:,jf), iv_half, f, ms, 0.0, 25.0, xg, s70, 'WIENER');
    o_uq = wd * double(v2.eval_2moment_uqw1b(J0_odd(:,jf),  J1_odd(:,jf),  mu_odd(:,jf),  iv_half, f, ms, cfg.sig, 25.0, xg, s70));
    e_uq = wd * double(v2.eval_2moment_uqw1b(J0_even(:,jf), J1_even(:,jf), mu_even(:,jf), iv_half, f, ms, cfg.sig, 25.0, xg, s70));

    SH_odd_full.DSA_R0_Eq       = SH_odd_full.DSA_R0_Eq       + o_r0; SH_even_full.DSA_R0_Eq       = SH_even_full.DSA_R0_Eq       + e_r0;
    SH_odd_full.DSA_PH_25       = SH_odd_full.DSA_PH_25       + o_ph; SH_even_full.DSA_PH_25       = SH_even_full.DSA_PH_25       + e_ph;
    SH_odd_full.DSA_IQ70_25     = SH_odd_full.DSA_IQ70_25     + o_iq; SH_even_full.DSA_IQ70_25     = SH_even_full.DSA_IQ70_25     + e_iq;
    SH_odd_full.DSA_W1b_25      = SH_odd_full.DSA_W1b_25      + o_w1; SH_even_full.DSA_W1b_25      = SH_even_full.DSA_W1b_25      + e_w1;
    SH_odd_full.DSA_UQW1b_v2_25 = SH_odd_full.DSA_UQW1b_v2_25 + o_uq; SH_even_full.DSA_UQW1b_v2_25 = SH_even_full.DSA_UQW1b_v2_25 + e_uq;

    if is_hf
        SH_odd_hf.DSA_R0_Eq       = SH_odd_hf.DSA_R0_Eq       + o_r0; SH_even_hf.DSA_R0_Eq       = SH_even_hf.DSA_R0_Eq       + e_r0;
        SH_odd_hf.DSA_PH_25       = SH_odd_hf.DSA_PH_25       + o_ph; SH_even_hf.DSA_PH_25       = SH_even_hf.DSA_PH_25       + e_ph;
        SH_odd_hf.DSA_IQ70_25     = SH_odd_hf.DSA_IQ70_25     + o_iq; SH_even_hf.DSA_IQ70_25     = SH_even_hf.DSA_IQ70_25     + e_iq;
        SH_odd_hf.DSA_W1b_25      = SH_odd_hf.DSA_W1b_25      + o_w1; SH_even_hf.DSA_W1b_25      = SH_even_hf.DSA_W1b_25      + e_w1;
        SH_odd_hf.DSA_UQW1b_v2_25 = SH_odd_hf.DSA_UQW1b_v2_25 + o_uq; SH_even_hf.DSA_UQW1b_v2_25 = SH_even_hf.DSA_UQW1b_v2_25 + e_uq;
    end
end

% Evaluate Well Ties, Smile, Slope, G_HF, and Split-Half Coherence
w5  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z_in, x_in);
w14 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z_in, x_in);
lo_r0 = 3.515625; hi_r0 = 12.890625; hi_br = 16.0;
rb5_r0  = core.bp_z(w5.rw,  w5.dzw,  lo_r0, hi_r0);
rb5_br  = core.bp_z(w5.rw,  w5.dzw,  lo_r0, hi_br);
rb14_r0 = core.bp_z(w14.rw, w14.dzw, lo_r0, hi_r0);

wz_res = (z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_mid = (z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
fm     = (P.f >= 6.0 & P.f <= 22.0);
fhf    = (P.f >= 18.0 & P.f <= 24.0);

res = struct('dataset', 'volve_4_25hz_v2_sa_splithalf', 'n_freq', nf, 'm', ms, ...
             'med_w_EB_dsa', median(w_eb_d), 'med_w_EB_sa', median(w_eb_s), ...
             'beta_anc_dsa', beta_d, 'beta_anc_sa', beta_s, ...
             'methods', struct(), 'split_half', struct(), 'elapsed_s', 0);

fprintf('\n=== Exp 2 Volve 4-25 Hz Results (DSA(f) vs SA(f) + UQW1b-v2) ===\n');
for ik = 1:numel(mkeys)
    k = mkeys{ik}; M = Img.(k); nc = size(M, 2);
    f5_r0 = zeros(1,nc); f5_br = zeros(1,nc); f5_l0 = zeros(1,nc); f5_lag = zeros(1,nc);
    f14_r0 = zeros(1,nc); f14_l0 = zeros(1,nc); f14_lag = zeros(1,nc);
    cen = zeros(1,nc); smf = zeros(1,nc);
    for c = 1:nc
        A = core.prep_image(M(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        [f5_r0(c),  f5_lag(c),  f5_l0(c) ] = core.well_tie_full(A, w5,  rb5_r0,  P.dx, lo_r0, hi_r0, 20.0, 30.0);
        [f5_br(c),  ~,          ~        ] = core.well_tie_full(A, w5,  rb5_br,  P.dx, lo_r0, hi_br, 20.0, 30.0);
        [f14_r0(c), f14_lag(c), f14_l0(c)] = core.well_tie_full(A, w14, rb14_r0, P.dx, lo_r0, hi_r0, 20.0, 30.0);
        [~, cen(c)] = core.res_band(A(wz_res, wx_res), P.dx, 256);
        smf(c) = core.steep_smile_frac(A(wz_mid, wx_res), P.dx, 25.0, 3.0, 25.0);
    end
    sv = spec_res.(k);
    pf = polyfit(P.f(fm), log(max(sv(fm), 1e-30)), 1);
    ghf = median(sv(fhf) ./ max(spec_res.DSA_R0_Eq(fhf), 1e-30));
    res.methods.(k) = struct('F5_R0band', f5_r0, 'F5_R0band_mean', mean(f5_r0), ...
        'F5_Broad', f5_br, 'F5_Broad_mean', mean(f5_br), ...
        'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
        'F14_R0band', f14_r0, 'F14_R0band_mean', mean(f14_r0), ...
        'F14_ZeroLag', f14_l0, 'F14_BestLag_m', f14_lag, ...
        'Res_Cen', cen, 'Smile_Frac', smf, 'Res_Slope', pf(1), 'G_HF_18_24', ghf);
    fprintf('  %-18s | F5_R0=%.4f | F5_Br=%.4f | L0=%+.3f(%+3.0fm) | F14=%+.3f | Sm=%.3f | sl=%+.4f | G_HF=%.3fx\n', ...
        k, mean(f5_r0), mean(f5_br), f5_l0(min(3,nc)), f5_lag(min(3,nc)), mean(f14_r0), smf(min(3,nc)), pf(1), ghf);
end

fprintf('\n=== Exp 2 Volve 4-25 Hz Odd/Even Shot Split-Half Coherence (Reservoir Window) ===\n');
for ik = 1:numel(sh_keys)
    k = sh_keys{ik}; nc = size(SH_odd_full.(k), 2);
    cc_full = zeros(1, nc); cc_hf = zeros(1, nc);
    for c = 1:nc
        Ao = core.prep_image(SH_odd_full.(k)(:,c),  P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        Ae = core.prep_image(SH_even_full.(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        cc_full(c) = corr_2d(Ao(wz_res, wx_res), Ae(wz_res, wx_res));
        Ho = core.prep_image(SH_odd_hf.(k)(:,c),    P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        He = core.prep_image(SH_even_hf.(k)(:,c),   P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        cc_hf(c)   = corr_2d(Ho(wz_res, wx_res), He(wz_res, wx_res));
    end
    res.split_half.(k) = struct('coh_full', cc_full, 'coh_full_mean', mean(cc_full), ...
                                'coh_hf_18_24', cc_hf, 'coh_hf_18_24_mean', mean(cc_hf));
    fprintf('  %-18s | Full coh=%.4f (m0.5=%.4f, m1=%.4f) | HF[18-24Hz] coh=%.4f (m0.5=%.4f, m1=%.4f)\n', ...
        k, mean(cc_full), cc_full(1), cc_full(min(3,nc)), mean(cc_hf), cc_hf(1), cc_hf(min(3,nc)));
end

res.elapsed_s = toc(t_all);
fn = fullfile(res_dir, 'geophys_volve25_v2_sa_splithalf.json');
fid = fopen(fn, 'w'); fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s (total %.1fs)\n', fn, res.elapsed_s);
end

function r = corr_2d(A, B)
a = A(:) - mean(A(:)); b = B(:) - mean(B(:));
r = sum(a .* b) / max(sqrt(sum(a.^2) * sum(b.^2)), 1e-30);
end

function Img_f = eval_2mom_gen(J0, J1, mu_tr, iv_f, f, ms, sig, fref, xg, s70, mode)
nm = numel(ms); nin = numel(J0); Img_f = zeros(nin, nm);
dxg = double(xg(2) - xg(1)); ntab = numel(xg);
T = uq_tab(f, double(xg), sig, fref);
ivs = double(iv_f(:)); s70d = double(s70);
for im = 1:nm
    u0 = (double(mu_tr(:)) / ms(im)) / dxg;
    up = min(u0 + 1.0, ntab - 1.001);
    H0 = eval_H(T, u0, ivs, s70d, mode);
    Hp = eval_H(T, up, ivs, s70d, mode);
    dH = (Hp - H0) / dxg;
    Img_f(:, im) = real(H0 .* double(J0(:)) + (1.0/ms(im)) * dH .* double(J1(:)));
end
end

function H = eval_H(T, u, ivs, s70, mode)
u = u(:); ta = T.A(:); tc = T.C(:); tp = T.P(:);
i0 = min(max(floor(u), 0), numel(ta) - 2); ww = u - i0; idx = i0 + 1;
A = ta(idx).*(1-ww) + ta(idx+1).*ww;
C = tc(idx).*(1-ww) + tc(idx+1).*ww;
P = tp(idx).*(1-ww) + tp(idx+1).*ww;
switch mode
    case 'PH',     H = P;
    case 'IQ70',   H = (A + s70*P.*C) ./ (1 + s70*C);
    case 'WIENER', H = (A + s70*P.*C + P.*ivs) ./ (1 + s70*C + ivs);
end
end

function P = load_fld_ro(cdir)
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
d = rdc_bin(cdir, 'D.bin', 'single'); d = reshape(d, 2, numel(P.f), P.ntrace);
P.D = single(squeeze(complex(d(1,:,:), d(2,:,:))).');
v = rdc_bin(cdir, 'vp.bin', 'single'); P.vp = double(reshape(v, P.nx, P.nz).');
s = 50 / P.dx; h = exp(-0.5*((-ceil(3*s):ceil(3*s))/s).^2); h = h/sum(h); m = (numel(h)-1)/2;
xp = [repmat(P.vp(1,:), m, 1); P.vp; repmat(P.vp(end,:), m, 1)];
xp = [repmat(xp(:,1), 1, m), xp, repmat(xp(:,end), 1, m)];
P.vmig = conv2(h, h, xp, 'valid');
P.vmig(P.vp < 1500) = P.vp(P.vp < 1500);
f = P.f; fm = max(f); w = ones(size(f));
a = f < 6; w(a) = 0.5*(1 - cos(pi*(f(a)-4)/2));
a = f > fm-2; w(a) = 0.5*(1 + cos(pi*(f(a)-fm+2)/2));
P.W = w;
P.src_x = P.x(P.src_ix);
end

function v = rdc_bin(cdir, n, t)
fid = fopen(fullfile(cdir, n)); v = fread(fid, Inf, ['*' t]); fclose(fid);
end
