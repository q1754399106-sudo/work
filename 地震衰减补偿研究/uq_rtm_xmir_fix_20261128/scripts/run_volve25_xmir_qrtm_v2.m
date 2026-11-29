function run_volve25_xmir_qrtm_v2(fld_cache_dir, smoke)
% WP4 (Drop-In Fixed Real Field Script): Volve 4-25 Hz 85-freq Unaliased Showdown
% Fixes 2026-11-26 Gate X7 defect:
%   - Uses uq_rtm_xmir_qrtm_v2_core.m with:
%       * surface-emergence anti-aliasing cap cfg.surf_max_deg = 40 deg
%       * relaxed local reflector incidence cap cfg.inc_max_deg = 72 deg (was 55 deg)
%       * continuous soft-dip shrinkage (phi0 = 8 deg) + coherence-driven xmir tolerance
%       * zero-free-parameter finite-fold debiased est_eb_v2 noise estimator
%   - Retains BOTH DSA_Str_UQW1b_PAnc_25, DSA_Bent_v1_inc55_UQW1b_PAnc_25, and
%     SoftDSABent_v2_UQW1b_PAnc_25 alongside all 7 True Viscoacoustic Q-RTM variants.
%
% Usage on host holding Volve cache/fld:
%   run_volve25_xmir_qrtm_v2('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld', false)

if nargin < 1 || isempty(fld_cache_dir)
    fld_cache_dir = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
end
if nargin < 2, smoke = false; end

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'deps'));
addpath(here);

if ~isfolder(fld_cache_dir) || ~isfile(fullfile(fld_cache_dir, 'meta.json'))
    error('Volve field cache not found at: %s (expected meta.json, D.bin, vp.bin, tfields.mat, state1.mat).', fld_cache_dir);
end

maxNumCompThreads(12);
t_all = tic;
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
if smoke, sfx = '_smoke'; else, sfx = ''; end
fn_out = fullfile(res_dir, ['volve25_xmir_qrtm_v2' sfx '.json']);

core = uq_rtm_xmir_qrtm_v2_core();
cfg  = core.default_cfg('field_obc');

% Load Volve setup directly from fld_cache_dir
P = load_fld_from_dir(fld_cache_dir);
ns = P.nshot; N = P.nz * P.nx; nf_all = numel(P.f);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
irec = sub2ind([P.nz P.nx], P.rec_iz, P.rec_ix);
isrc = sub2ind([P.nz P.nx], P.src_iz, P.src_ix);
col  = sub2ind([N ns], irec, P.shot_of);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);

wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
am = anc_mask(:); rm = wres_mask(:);

S1 = load(fullfile(fld_cache_dir, 'state1.mat'), 'I');
R0_cached = double(sum(S1.I, 2)); clear S1
R0_2d = core.prep_image(R0_cached, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[phi_eff, c_st] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);

s_f = 1.0 ./ P.vmig;
F_T = zeros(P.nz, P.nx, ns, 'single');
for k = 1:ns
    F_T(:,:,k) = single(eikonal_fs(s_f, P.dx, P.src_iz(k), P.src_ix(k)));
end
TF = load(fullfile(fld_cache_dir, 'tfields.mat'), 'F');
rx = P.x(P.rec_ix);
xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);

[w_str,  TS_str]  = core.build_dsa_str(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_eff(:), TF.F, Zi(:), Xi(:), P.nz, P.nx, cfg);
cfg_v1 = cfg; cfg_v1.inc_max_v1_override = true;
[w_bv1,  TS_bv1]  = core.build_dsa_bent_v1(P.vmig, P, P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_eff, F_T, TF.F, cfg_v1);
[w_bv2,  TS_bv2]  = core.build_dsa_bent_v2(P.vmig, P, P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_eff, c_st, F_T, TF.F, cfg);
clear F_T TF

neff_v2 = (sum(double(w_bv2), 2).^2) ./ max(sum(double(w_bv2).^2, 2), 1e-12);
tstar_anc_str = median(double(TS_str(am, :)), 'all');
tstar_anc_bv1 = median(double(TS_bv1(am, :)), 'all');
tstar_anc_bv2 = median(double(TS_bv2(am, :)), 'all');
TS_str_rel = max(TS_str - single(tstar_anc_str), single(0));
TS_bv1_rel = max(TS_bv1 - single(tstar_anc_bv1), single(0));
TS_bv2_rel = max(TS_bv2 - single(tstar_anc_bv2), single(0));

[EPS_b1, ~] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 1, cfg.flip_seed);
[~, sgn_b300] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b300 = sgn_b300(:).';

if smoke, jf_list = [9, 43, 73]; else, jf_list = 1:nf_all; end
nf_run = numel(jf_list); f_run = P.f(jf_list); f_mid = 14.5;
ms = [0.5, 1.0, 2.0]; nm = numel(ms); m1_idx = 2;

scratch_dir = fullfile(root, 'cache', 'volve25_v2_cs');
if ~isfolder(scratch_dir), mkdir(scratch_dir); end

% PASS 1: Acoustic 85-freq pass -> unaliased B=1 & B=300 for est_eb_v2 + PSAE
I_raw_f = zeros(nin, nf_run, 'single');
I_str_f = I_raw_f; I_str_f3 = I_raw_f;
I_bv1_f = I_raw_f; I_bv1_f3 = I_raw_f;
I_bv2_f = I_raw_f; I_bv2_f1 = I_raw_f; I_bv2_f3 = I_raw_f;

for idx_f = 1:nf_run
    jf = jf_list(idx_f); f = P.f(jf);
    [L,U,Pp,Qq,R] = lu(core.helm_op_visco(P.vmig, P.vmig, f, P));
    bs = zeros(N, ns); bs(sub2ind([N ns], isrc, (1:ns)')) = -P.W(jf) / P.dx^2;
    Us = core.solve_helm_shot(L,U,Pp,Qq,R, bs);
    Us = conj(single(Us(lin, :))) * single((2*pi*f)^2);
    br = zeros(N, ns); br(col) = P.D(:, jf);
    V  = core.solve_helm_adj(L,U,Pp,Qq,R, br, P.dx);
    Cs = Us .* single(V(lin, :));
    br1 = zeros(N, ns); br1(col) = P.D(:, jf) .* EPS_b1;
    V1  = core.solve_helm_adj(L,U,Pp,Qq,R, br1, P.dx);
    Cr1 = real(Us .* single(V1(lin, :)));
    clear L U Pp Qq R bs br br1 V V1 Us

    Cr = real(Cs);
    I_raw_f(:, idx_f)  = sum(Cr, 2);
    Cs_s = w_str .* Cr; I_str_f(:, idx_f) = sum(Cs_s, 2); I_str_f3(:, idx_f) = sum(Cs_s .* sgn_b300, 2);
    Cs_1 = w_bv1 .* Cr; I_bv1_f(:, idx_f) = sum(Cs_1, 2); I_bv1_f3(:, idx_f) = sum(Cs_1 .* sgn_b300, 2);
    Cs_2 = w_bv2 .* Cr; I_bv2_f(:, idx_f) = sum(Cs_2, 2); I_bv2_f3(:, idx_f) = sum(Cs_2 .* sgn_b300, 2);
    I_bv2_f1(:, idx_f) = sum(w_bv2 .* Cr1, 2);
    clear Cr Cr1 Cs_s Cs_1 Cs_2

    cfile = fullfile(scratch_dir, sprintf('cs_%03d.bin', jf));
    fid = fopen(cfile, 'w'); fwrite(fid, [real(Cs(:)), imag(Cs(:))].', 'single'); fclose(fid);
    clear Cs
end

INV3_Str = core.band_inv_snr(I_str_f, I_str_f3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
INV3_BV1 = core.band_inv_snr(I_bv1_f, I_bv1_f3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[INV_EB2, w_eb_med] = core.band_inv_snr_eb_v2(I_bv2_f, I_bv2_f1, I_bv2_f3, neff_v2, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);

[W_eq_str, beta_str] = core.fit_psae(f_run, arrayfun(@(q) rms(double(I_str_f(am,q))), 1:nf_run), [6.0, 22.0], f_mid);
[W_eq_bv1, beta_bv1] = core.fit_psae(f_run, arrayfun(@(q) rms(double(I_bv1_f(am,q))), 1:nf_run), [6.0, 22.0], f_mid);
[W_eq_bv2, beta_bv2] = core.fit_psae(f_run, arrayfun(@(q) rms(double(I_bv2_f(am,q))), 1:nf_run), [6.0, 22.0], f_mid);

% PASS 2: Evaluate Acoustic Str vs Bent-v1(inc55) vs SoftDSABent-v2(surf40+inc72+EBv2)
mkeys = {'RAW_R0','DSA_Str_R0_Eq','DSA_Bent_v1_R0_Eq','SoftDSABent_v2_R0','SoftDSABent_v2_R0_Eq', ...
         'DSA_Str_UQW1b_PAnc_25','DSA_Bent_v1_UQW1b_PAnc_25','SoftDSABent_v2_PH_PAnc_25', ...
         'SoftDSABent_v2_W1b_PAnc_25','SoftDSABent_v2_UQW1b_PAnc_25'};
r0_only = {'RAW_R0','DSA_Str_R0_Eq','DSA_Bent_v1_R0_Eq','SoftDSABent_v2_R0','SoftDSABent_v2_R0_Eq'};
Img = struct(); spec_res = struct();
for ik = 1:numel(mkeys)
    nc = 1 + (nm - 1) * ~ismember(mkeys{ik}, r0_only);
    Img.(mkeys{ik}) = zeros(nin, nc);
    spec_res.(mkeys{ik}) = zeros(1, nf_run);
end

s70 = single(gain_s(70));
xmax_rel = 1.05 * double(max([max(TS_str_rel(:)), max(TS_bv1_rel(:)), max(TS_bv2_rel(:))])) / min(ms) + 1e-6;
xg_rel = single(linspace(0, xmax_rel, 1201)); dxg_rel = single(xg_rel(2)); ntab_m2 = single(1199);

for idx_f = 1:nf_run
    jf = jf_list(idx_f); f = P.f(jf);
    fid = fopen(fullfile(scratch_dir, sprintf('cs_%03d.bin', jf)));
    a = fread(fid, [2, nin*ns], '*single'); fclose(fid);
    Cs = reshape(complex(a(1,:), a(2,:)), nin, ns); clear a
    T0 = uq_tab(f, xg_rel, 0, 25.0); T1 = uq_tab(f, xg_rel, cfg.sig, 25.0);
    P0r = single(real(T0.P)); P0i = single(imag(T0.P));
    D0r = single(real(T0.A - T0.P)); D0i = single(imag(T0.A - T0.P)); E0_t = single(1 + double(s70)*real(T0.C));
    P1r = single(real(T1.P)); P1i = single(imag(T1.P));
    D1r = single(real(T1.A - T1.P)); D1i = single(imag(T1.A - T1.P)); E1_t = single(1 + double(s70)*real(T1.C));

    ws = single(W_eq_str(idx_f)); w1 = single(W_eq_bv1(idx_f)); w2 = single(W_eq_bv2(idx_f));
    Img.RAW_R0               = Img.RAW_R0               + double(I_raw_f(:,idx_f)); spec_res.RAW_R0(idx_f)               = rms(double(I_raw_f(rm,idx_f)));
    Img.DSA_Str_R0_Eq        = Img.DSA_Str_R0_Eq        + double(ws*I_str_f(:,idx_f)); spec_res.DSA_Str_R0_Eq(idx_f)     = rms(double(ws*I_str_f(rm,idx_f)));
    Img.DSA_Bent_v1_R0_Eq    = Img.DSA_Bent_v1_R0_Eq    + double(w1*I_bv1_f(:,idx_f)); spec_res.DSA_Bent_v1_R0_Eq(idx_f) = rms(double(w1*I_bv1_f(rm,idx_f)));
    Img.SoftDSABent_v2_R0    = Img.SoftDSABent_v2_R0    + double(I_bv2_f(:,idx_f)); spec_res.SoftDSABent_v2_R0(idx_f)    = rms(double(I_bv2_f(rm,idx_f)));
    Img.SoftDSABent_v2_R0_Eq = Img.SoftDSABent_v2_R0_Eq + double(w2*I_bv2_f(:,idx_f)); spec_res.SoftDSABent_v2_R0_Eq(idx_f)= rms(double(w2*I_bv2_f(rm,idx_f)));

    ivs = INV3_Str(:,idx_f); iv1 = INV3_BV1(:,idx_f); iv2 = INV_EB2(:,idx_f);
    a_suq = zeros(nin,nm,'single'); a_b1 = a_suq; a_b2ph = a_suq; a_b2w1 = a_suq; a_b2uq = a_suq;
    for c = 1:ceil(ns/31)
        sh = (c-1)*31+1 : min(c*31, ns);
        Cr = real(Cs(:,sh)); Ci = imag(Cs(:,sh));
        for k = 1:nm
            invm = single(1.0 / ms(k));
            [idx, ww] = core.tab_idx(TS_str_rel(:,sh)*invm, dxg_rel, ntab_m2); ow = 1 - ww;
            d1r = ow.*D1r(idx) + ww.*D1r(idx+1); d1i = ow.*D1i(idx) + ww.*D1i(idx+1);
            p1r = ow.*P1r(idx) + ww.*P1r(idx+1); p1i = ow.*P1i(idx) + ww.*P1i(idx+1);
            e1  = ow.*E1_t(idx) + ww.*E1_t(idx+1);
            hr = p1r + d1r./(e1 + ivs); hi = p1i + d1i./(e1 + ivs);
            a_suq(:,k) = a_suq(:,k) + sum(w_str(:,sh).*(hr.*Cr - hi.*Ci), 2);

            [idx, ww] = core.tab_idx(TS_bv1_rel(:,sh)*invm, dxg_rel, ntab_m2); ow = 1 - ww;
            d1r = ow.*D1r(idx) + ww.*D1r(idx+1); d1i = ow.*D1i(idx) + ww.*D1i(idx+1);
            p1r = ow.*P1r(idx) + ww.*P1r(idx+1); p1i = ow.*P1i(idx) + ww.*P1i(idx+1);
            e1  = ow.*E1_t(idx) + ww.*E1_t(idx+1);
            hr = p1r + d1r./(e1 + iv1); hi = p1i + d1i./(e1 + iv1);
            a_b1(:,k) = a_b1(:,k) + sum(w_bv1(:,sh).*(hr.*Cr - hi.*Ci), 2);

            [idx, ww] = core.tab_idx(TS_bv2_rel(:,sh)*invm, dxg_rel, ntab_m2); ow = 1 - ww;
            d0r = ow.*D0r(idx) + ww.*D0r(idx+1); d0i = ow.*D0i(idx) + ww.*D0i(idx+1);
            p0r = ow.*P0r(idx) + ww.*P0r(idx+1); p0i = ow.*P0i(idx) + ww.*P0i(idx+1);
            e0  = ow.*E0_t(idx) + ww.*E0_t(idx+1);
            d1r = ow.*D1r(idx) + ww.*D1r(idx+1); d1i = ow.*D1i(idx) + ww.*D1i(idx+1);
            p1r = ow.*P1r(idx) + ww.*P1r(idx+1); p1i = ow.*P1i(idx) + ww.*P1i(idx+1);
            e1  = ow.*E1_t(idx) + ww.*E1_t(idx+1);
            wb_sh = w_bv2(:,sh);
            a_b2ph(:,k) = a_b2ph(:,k) + sum(wb_sh.*(p0r.*Cr - p0i.*Ci), 2);
            hr = p0r + d0r./(e0 + iv2); hi = p0i + d0i./(e0 + iv2);
            a_b2w1(:,k) = a_b2w1(:,k) + sum(wb_sh.*(hr.*Cr - hi.*Ci), 2);
            hr = p1r + d1r./(e1 + iv2); hi = p1i + d1i./(e1 + iv2);
            a_b2uq(:,k) = a_b2uq(:,k) + sum(wb_sh.*(hr.*Cr - hi.*Ci), 2);
        end
    end
    Img.DSA_Str_UQW1b_PAnc_25        = Img.DSA_Str_UQW1b_PAnc_25        + double(ws * a_suq);  spec_res.DSA_Str_UQW1b_PAnc_25(idx_f)        = rms(double(ws*a_suq(rm,m1_idx)));
    Img.DSA_Bent_v1_UQW1b_PAnc_25    = Img.DSA_Bent_v1_UQW1b_PAnc_25    + double(w1 * a_b1);   spec_res.DSA_Bent_v1_UQW1b_PAnc_25(idx_f)    = rms(double(w1*a_b1(rm,m1_idx)));
    Img.SoftDSABent_v2_PH_PAnc_25    = Img.SoftDSABent_v2_PH_PAnc_25    + double(w2 * a_b2ph); spec_res.SoftDSABent_v2_PH_PAnc_25(idx_f)    = rms(double(w2*a_b2ph(rm,m1_idx)));
    Img.SoftDSABent_v2_W1b_PAnc_25   = Img.SoftDSABent_v2_W1b_PAnc_25   + double(w2 * a_b2w1); spec_res.SoftDSABent_v2_W1b_PAnc_25(idx_f)   = rms(double(w2*a_b2w1(rm,m1_idx)));
    Img.SoftDSABent_v2_UQW1b_PAnc_25 = Img.SoftDSABent_v2_UQW1b_PAnc_25 + double(w2 * a_b2uq); spec_res.SoftDSABent_v2_UQW1b_PAnc_25(idx_f) = rms(double(w2*a_b2uq(rm,m1_idx)));
end

% Score F-5 & blind F-14 wells
w5  = core.load_well(fullfile(fld_cache_dir, 'well_F-5.bin'),  z_in, x_in);
w14 = core.load_well(fullfile(fld_cache_dir, 'well_F-14.bin'), z_in, x_in);
r0_2d = core.prep_image(Img.RAW_R0, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[bw10_r0, ~] = core.res_band(r0_2d(z_in>=cfg.res_z_m(1)&z_in<=cfg.res_z_m(2), x_in>=cfg.res_x_m(1)&x_in<=cfg.res_x_m(2)), P.dx);
rb5_r0  = core.bp_z(w5.rw,  w5.dzw,  bw10_r0(1), bw10_r0(2));
rb5_br  = core.bp_z(w5.rw,  w5.dzw,  2.0, 20.0);
rb14_r0 = core.bp_z(w14.rw, w14.dzw, bw10_r0(1), bw10_r0(2));

iz_res = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
ix_res = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
iz_ovb = find(z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));

out = struct('dataset', 'volve_4_25hz_xmir_qrtm_v2', 'f', f_run, 'm', ms, ...
    'psae_beta', struct('str', beta_str, 'bv1', beta_bv1, 'bv2', beta_bv2), ...
    'w_eb_med', w_eb_med, 'spec_res', spec_res, 'res_slope', struct(), 'G_HF_18_24', struct(), ...
    'methods', struct(), 'elapsed_s', toc(t_all));

fb_sl = (f_run >= 8.0 & f_run <= 22.0);
fb_hf = (f_run >= 18.0 & f_run <= 24.0);
ref_sp = spec_res.SoftDSABent_v2_R0_Eq;
for ik = 1:numel(mkeys)
    mk = mkeys{ik}; nc = size(Img.(mk), 2);
    f5r = zeros(1,nc); f5b = f5r; f5l0 = f5r; f5lg = f5r;
    f14r = f5r; f14l0 = f5r; f14lg = f5r; cen = f5r; smf = f5r;
    for c = 1:nc
        A = core.prep_image(Img.(mk)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        [f5r(c), f5lg(c), f5l0(c)]   = core.well_tie_full(A, w5,  rb5_r0,  P.dx, bw10_r0(1), bw10_r0(2), 20, 30);
        [f5b(c), ~, ~]               = core.well_tie_full(A, w5,  rb5_br,  P.dx, 2.0, 20.0, 20, 30);
        [f14r(c), f14lg(c), f14l0(c)]= core.well_tie_full(A, w14, rb14_r0, P.dx, bw10_r0(1), bw10_r0(2), 20, 30);
        [~, cen(c)] = core.res_band(A(iz_res, ix_res), P.dx);
        smf(c)      = core.steep_smile_frac(A(iz_ovb, ix_res), P.dx, 25.0, 3.0, 25.0);
    end
    p_sl = polyfit(f_run(fb_sl), log(max(spec_res.(mk)(fb_sl), 1e-30)), 1);
    out.res_slope.(mk)  = p_sl(1);
    out.G_HF_18_24.(mk) = median(spec_res.(mk)(fb_hf) ./ max(ref_sp(fb_hf), 1e-30));
    out.methods.(mk) = struct('F5_R0band', f5r, 'F5_R0band_mean', mean(f5r), ...
        'F5_Broad', f5b, 'F5_Broad_mean', mean(f5b), 'F5_ZeroLag', f5l0, 'F5_BestLag_m', f5lg, ...
        'F14_R0band', f14r, 'F14_R0band_mean', mean(f14r), 'F14_ZeroLag', f14l0, 'F14_BestLag_m', f14lg, ...
        'Res_Cen', cen, 'Smile_Frac', smf);
end

fid = fopen(fn_out, 'w'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('Saved %s (%.1fs)\n', fn_out, out.elapsed_s);
end

function P = load_fld_from_dir(cdir)
M = jsondecode(fileread(fullfile(cdir, 'meta.json')));
P.cache = cdir; P.dx = M.dx; P.npml = M.npml; P.nzi = M.nzi; P.nxi = M.nxi; P.nz = M.nz; P.nx = M.nx;
P.x = M.xmin + ((1:P.nx) - P.npml - 1)*P.dx; P.z = ((1:P.nz) - P.npml - 1)*P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)}; P.f = M.f(:)'; P.nshot = M.nshot; P.ntrace = M.ntrace;
rd = @(n, t) read_bin(fullfile(cdir, n), t);
P.shot_of = double(rd('shot_of.bin','int32')); P.rec_ix = double(rd('rec_ix.bin','int32')); P.rec_iz = double(rd('rec_iz.bin','int32'));
P.src_ix  = double(rd('src_ix.bin','int32'));  P.src_iz = double(rd('src_iz.bin','int32'));
d = rd('D.bin','single'); d = reshape(d, 2, numel(P.f), P.ntrace); P.D = single(squeeze(complex(d(1,:,:), d(2,:,:))).');
v = rd('vp.bin','single'); P.vp = double(reshape(v, P.nx, P.nz).');
core = uq_rtm_xmir_qrtm_v2_core();
P.vmig = core.smooth2d(P.vp, 50/P.dx); P.vmig(P.vp < 1500) = P.vp(P.vp < 1500);
P.Qm = 120*ones(P.nz, P.nx); P.Qm(P.vp < 1500) = Inf;
f = P.f; w = ones(size(f)); a = f<6; w(a)=.5*(1-cos(pi*(f(a)-4)/2)); a = f>23; w(a)=.5*(1+cos(pi*(f(a)-23)/2)); P.W = w;
P.src_x = P.x(P.src_ix);
end

function v = read_bin(fn, t)
fid = fopen(fn); v = fread(fid, Inf, ['*' t]); fclose(fid);
end
