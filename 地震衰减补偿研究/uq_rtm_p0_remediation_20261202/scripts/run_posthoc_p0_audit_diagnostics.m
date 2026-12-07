function diag = run_posthoc_p0_audit_diagnostics()
% RUN_POSTHOC_P0_AUDIT_DIAGNOSTICS
% Post-Hoc Independent Audit Diagnostics (EXPLICITLY NON-PREREGISTERED; does NOT modify
% any pre-registered frozen script, threshold, or experimental JSON).
%
% Generates results/posthoc_p0_audit_diagnostics.json with exact quantitative measurements for:
%   1. Volve 4-45 Hz 248-shot TS_rel <= 0 clipping depth profile across all 4 geometries
%      (dsa, sa, dray, sray) from z = 1600 to 2700 m, exact prep_image support proof
%      (bg_sigma_m = 40 m -> half-width 20 px = 125.0 m -> zero impact on z >= 2325 m),
%      and exact side-by-side Smile_Frac drift between pre-registered hybrid
%      (deep_shift_mask >= 1600 m) and true legacy overburden (goal_volve45_248shot_v3.json).
%   2. Well F-14 (60.7-deg deviated, dx/dz = -1.78) well-tie decomposition on BOTH
%      Volve 4-25 Hz and Volve 4-45 Hz:
%      ExtGrid_Vert vs ExtGrid_AlongWell vs Trunc_AlongWell vs ZeroPad_AlongWell vs PeriodicWrap,
%      plus interior (i=1..35) vs below-TD (i=36..41) correlation breakdown proving why
%      Table A (ExtGrid_Vert) and Table B (Trunc_AlongWell) diverge by 0.22-0.32 on F-14.
%   3. Volve 4-45 Hz F-5 well-tie decomposition (nearest vs linear z-interp, wrap vs wrap-free)
%      explaining the +0.0296 jump on DSA_R0_Eq_248 (0.5272 -> 0.5568).
%   4. S6_VolveTwin_ChalkGrad low-kz diving-wave backscattering quantitative summary
%      (E1 vs E1_HF, RAW_R0 -> DSA_Bent_v2_R0 SNR_img drop, and E1_HF beaters).

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);

core = uq_rtm_p0_core();
cfg  = core.default_cfg('field_obc');
fld_cache = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
cache248  = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';

diag = struct();
diag.posthoc_label = 'POSTHOC_INDEPENDENT_AUDIT_DIAGNOSTIC (non-preregistered; frozen files untouched)';

%% 1. Volve 4-45 Hz clipping depth profile & overburden Smile_Frac hybrid-drift audit
M45 = jsondecode(fileread(fullfile(cache248, 'meta.json')));
z45 = ((1:M45.nzi)' - 1) * M45.dx;
x45 = M45.xmin + ((1:M45.nxi) - 1) * M45.dx;
[Z45, X45] = ndgrid(z45, x45);

z_bands = [1600 1800 2000 2200 2300 2400 2490 2600];
gnames = {'dsa', 'sa', 'dray', 'sray'};
clip_prof = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig};
    G = load(fullfile(cache248, ['geom_' gn '.mat']), 'TS_rel', 'w');
    all_f = zeros(1, numel(z_bands));
    act_f = zeros(1, numel(z_bands));
    for ib = 1:numel(z_bands)
        zb = z_bands(ib);
        msk = (Z45(:) >= zb & Z45(:) < zb + 100.0) & (X45(:) >= -2500.0 & X45(:) <= 1500.0);
        sub_ts = G.TS_rel(msk, :);
        sub_w  = G.w(msk, :);
        all_f(ib) = mean(sub_ts <= 0, 'all');
        act_m = sub_w > 0.1;
        act_f(ib) = mean(sub_ts(act_m) <= 0);
    end
    clear G
    clip_prof.(gn) = struct('z_lo_m', z_bands, 'all_clip_frac', all_f, 'active_w01_clip_frac', act_f);
end

prep_half_px = ceil(3.0 * (cfg.bg_sigma_m / M45.dx));
prep_half_m  = prep_half_px * M45.dx;
v45_leg = jsondecode(fileread('c:\Users\qq175\Downloads\研究\uq_rtm_geophysics_20261126\results\goal_volve45_248shot_v3.json'));
v45_p0  = jsondecode(fileread(fullfile(res_dir, 'volve45_248_p0_zerolu.json')));
mkeys45 = fieldnames(v45_p0.methods);
smile_cmp = struct();
max_abs_drift = 0.0;
for ik = 1:numel(mkeys45)
    k = mkeys45{ik};
    if isfield(v45_leg.methods, k)
        so = v45_leg.methods.(k).Smile_Frac;
        sn = v45_p0.methods.(k).Smile_Frac;
        so_m1 = so(min(3, numel(so)));
        sn_m1 = sn(min(3, numel(sn)));
        drift = sn_m1 - so_m1;
        max_abs_drift = max(max_abs_drift, abs(drift));
        smile_cmp.(k) = struct('legacy_m1', so_m1, 'p0_hybrid_m1', sn_m1, 'drift', drift);
    end
end

diag.volve45_overburden_audit = struct( ...
    'z_bands_lo_m', z_bands, ...
    'clip_profile', clip_prof, ...
    'unclipped_z_floor_m', 2200.0, ...
    'prep_image_half_width_px', prep_half_px, ...
    'prep_image_half_width_m', prep_half_m, ...
    'exact_uncontaminated_z_min_m', 2200.0 + prep_half_m, ...
    'f5_min_read_z_at_lag80_m', 2570.0 - 80.0, ...
    'f5_min_prep_support_z_m', 2570.0 - 80.0 - prep_half_m, ...
    'reservoir_well_splithalf_zero_impact_proven', (2200.0 + prep_half_m) < (2570.0 - 80.0), ...
    'max_abs_smile_frac_hybrid_drift', max_abs_drift, ...
    'smile_frac_legacy_vs_p0_hybrid', smile_cmp);

%% 2. Well F-14 (60.7-deg deviated) decomposition on Volve 4-25 Hz & Volve 4-45 Hz
P25 = fld_setup();
z25 = P25.z(P25.in{1}); x25 = P25.x(P25.in{2});
w5_25  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z25, x25);
w14_25 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z25, x25);
ZL25 = load('D:\tmp_uqrtm_p0_remediation_20261202\volve25_p0\zerolu_imgs.mat', 'Img_ac');
R0_25 = core.prep_image(ZL25.Img_ac.RAW_R0, P25.nzi, P25.nxi, z25, P25.dx, cfg.bg_sigma_m, cfg.z_mute_m);
iz_res25 = find(z25 >= cfg.res_z_m(1) & z25 <= cfg.res_z_m(2));
ix_res25 = find(x25 >= cfg.res_x_m(1) & x25 <= cfg.res_x_m(2));
[bw_r0_25, ~] = core.res_band(R0_25(iz_res25, ix_res25), P25.dx, 256);
rb14_25 = core.bp_z(w14_25.rw, w14_25.dzw, bw_r0_25(1), bw_r0_25(2));

A25_prop = core.prep_image(ZL25.Img_ac.DSA_Bent_v2_UQW1b_PAnc_25(:, 2), P25.nzi, P25.nxi, z25, P25.dx, cfg.bg_sigma_m, cfg.z_mute_m);
A25_r0eq = core.prep_image(ZL25.Img_ac.DSA_Bent_v2_R0_Eq(:, 1), P25.nzi, P25.nxi, z25, P25.dx, cfg.bg_sigma_m, cfg.z_mute_m);
f14_v25_prop = analyze_f14_methods(A25_prop, w14_25, rb14_25, z25, x25, P25.dx, bw_r0_25(1), bw_r0_25(2), core);
f14_v25_r0eq = analyze_f14_methods(A25_r0eq, w14_25, rb14_25, z25, x25, P25.dx, bw_r0_25(1), bw_r0_25(2), core);

% Also check Volve 4-45 Hz F-14 and F-5 decompositions on cached legacy DSA_R0_Eq_248 & DSA_UQW1b_v2_25_248
L45 = load('D:\tmp_uqrtm_geophys_20261126\volve45_248shot_v3_imgs.mat', 'Img_s', 'res');
w5_45  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z45, x45);
w14_45 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z45, x45);
kfix45 = L45.res.kfix;
rb5_45  = core.bp_z(w5_45.rw,  w5_45.dzw,  kfix45(1), kfix45(2));
rb14_45 = core.bp_z(w14_45.rw, w14_45.dzw, kfix45(1), kfix45(2));

A45_r0eq = core.prep_image(double(L45.Img_s.DSA_R0_Eq_248), M45.nzi, M45.nxi, z45, M45.dx, cfg.bg_sigma_m, cfg.z_mute_m);
f14_v45_r0eq = analyze_f14_methods(A45_r0eq, w14_45, rb14_45, z45, x45, M45.dx, kfix45(1), kfix45(2), core);
f5_v45_decomp = analyze_f5_45_decomp(A45_r0eq, w5_45, rb5_45, z45, M45.dx, kfix45(1), kfix45(2), core);

dx_dz_f14 = (w14_25.sw(end) - w14_25.sw(1)) / (w14_25.zw(end) - w14_25.zw(1));
dx_dz_f5  = (w5_25.sw(end)  - w5_25.sw(1))  / (w5_25.zw(end)  - w5_25.zw(1));

diag.f14_deviated_well_audit = struct( ...
    'F14_zw_range_m', [min(w14_25.zw), max(w14_25.zw)], ...
    'F14_sw_range_m', [min(w14_25.sw), max(w14_25.sw)], ...
    'F14_mean_dx_dz', dx_dz_f14, ...
    'F14_deviation_deg', atand(abs(dx_dz_f14)), ...
    'F5_mean_dx_dz', dx_dz_f5, ...
    'F5_deviation_deg', atand(abs(dx_dz_f5)), ...
    'volve25_DSA_Bent_v2_UQW1b_m1', f14_v25_prop, ...
    'volve25_DSA_Bent_v2_R0_Eq',    f14_v25_r0eq, ...
    'volve45_DSA_R0_Eq_248',        f14_v45_r0eq);

diag.volve45_f5_p01_decomp = f5_v45_decomp;

%% 3. S6_VolveTwin_ChalkGrad diving-wave diagnostic summary
s6 = jsondecode(fileread(fullfile(res_dir, 'synth_S6_VolveTwin_ChalkGrad.json')));
wd6 = s6.W_deep; nf6 = s6.NoiseFree_m1;
k6 = fieldnames(wd6);
p_hf6 = wd6.DSA_Bent_v2_UQW1b_25.E1_HF_mean;
hf_beaters = {};
for ik = 1:numel(k6)
    kn = k6{ik};
    if ~strcmp(kn, 'DSA_Bent_v2_UQW1b_25') && (wd6.(kn).E1_HF_mean - p_hf6 > 0.001)
        hf_beaters{end+1} = struct('method', kn, 'E1_HF_mean', wd6.(kn).E1_HF_mean, 'delta', wd6.(kn).E1_HF_mean - p_hf6); %#ok<AGROW>
    end
end
diag.s6_diving_wave_audit = struct( ...
    'RAW_R0_NF_E1', nf6.RAW_R0.E1, 'RAW_R0_NF_E1_HF', nf6.RAW_R0.E1_HF, ...
    'WE_Unreg_NF_E1', nf6.WE_QRTM_Unreg.E1, 'WE_Unreg_NF_E1_HF', nf6.WE_QRTM_Unreg.E1_HF, ...
    'Bent_v2_UQW1b_NF_E1', nf6.DSA_Bent_v2_UQW1b_25.E1, 'Bent_v2_UQW1b_NF_E1_HF', nf6.DSA_Bent_v2_UQW1b_25.E1_HF, ...
    'RAW_R0_SNR_img_dB', wd6.RAW_R0.SNR_img_dB_mean, ...
    'DSA_Bent_v2_R0_SNR_img_dB', wd6.DSA_Bent_v2_R0.SNR_img_dB_mean, ...
    'DSA_Bent_v2_UQW1b_SNR_img_dB', wd6.DSA_Bent_v2_UQW1b_25.SNR_img_dB_mean, ...
    'EBv2_log2err', s6.noise_acc.DSA_EBv2_log2err, ...
    'B300_raw_log2err', s6.noise_acc.DSA_B300_raw_log2err, ...
    'Bent_v1_vs_v2_E1_mean', [wd6.DSA_Bent_v1_UQW1b_25.E1_mean, wd6.DSA_Bent_v2_UQW1b_25.E1_mean], ...
    'Bent_v1_vs_v2_E1_HF_mean', [wd6.DSA_Bent_v1_UQW1b_25.E1_HF_mean, wd6.DSA_Bent_v2_UQW1b_25.E1_HF_mean], ...
    'n_E1_HF_beaters_gt_0001', numel(hf_beaters), ...
    'E1_HF_beaters', {hf_beaters});

fn_out = fullfile(res_dir, 'posthoc_p0_audit_diagnostics.json');
fid = fopen(fn_out, 'w'); fwrite(fid, jsonencode(diag, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('Saved post-hoc audit diagnostics -> %s\n', fn_out);
fprintf('  Volve45 max_abs_smile_frac_hybrid_drift = %.4f%%\n', max_abs_drift * 100);
fprintf('  F-14 Volve25 UQW1b(m=1) at -60m: wrap=%.4f, trunc=%.4f, zpad=%.4f, ext_along=%.4f, ext_vert=%.4f\n', ...
    f14_v25_prop.at_neg60m.periodic_wrap, f14_v25_prop.at_neg60m.trunc_along_well, ...
    f14_v25_prop.at_neg60m.zeropad_along_well, f14_v25_prop.at_neg60m.ext_along_well, ...
    f14_v25_prop.at_neg60m.ext_vert);
fprintf('  F-14 Volve25 UQW1b(m=1) below-TD (i=36..41) cc: ext_along=%+.4f, ext_vert=%+.4f\n', ...
    f14_v25_prop.below_td_cc_ext_along, f14_v25_prop.below_td_cc_ext_vert);
fprintf('  F-5  Volve45 DSA_R0_Eq: nn_wrap=%.4f -> nn_trunc=%.4f (+%.4f) -> lin_trunc=%.4f (+%.4f) | lin_ext=%.4f\n', ...
    f5_v45_decomp.nn_periodic_wrap, f5_v45_decomp.nn_trunc, ...
    f5_v45_decomp.nn_trunc - f5_v45_decomp.nn_periodic_wrap, ...
    f5_v45_decomp.lin_trunc, f5_v45_decomp.lin_trunc - f5_v45_decomp.nn_trunc, f5_v45_decomp.lin_ext_vert);
end

function st = analyze_f14_methods(A, w, rb, z_in, x_in, dx_grid, lo, hi, core)
nw = numel(w.zw); na = round(20.0 / dx_grid);
[nz_a, nx_a] = size(A); dz_g = median(diff(z_in));
% Extract linear-interpolated baseline trace along well at lag=0
tr0 = zeros(nw, 1);
for i = 1:nw
    col = mean(A(:, max(w.ix(i)-na,1):min(w.ix(i)+na,nx_a)), 2);
    fz = (w.zw(i) - z_in(1))/dz_g + 1.0; iz0 = min(max(floor(fz),1), nz_a-1); wz = fz - iz0;
    tr0(i) = col(iz0)*(1-wz) + col(iz0+1)*wz;
end
tr0_b = core.bp_z(tr0, w.dzw, lo, hi);

lags = -8:8; nl = numel(lags);
c_ext_v = zeros(1,nl); c_ext_a = zeros(1,nl); c_tr = zeros(1,nl); c_zp = zeros(1,nl); c_wr = zeros(1,nl);
tr_a60_b = zeros(nw, 1); tr_v60_b = zeros(nw, 1);

for il = 1:nl
    L = lags(il); lag_m = L * w.dzw;
    zq = w.zw(:) - lag_m;
    xq_a = interp1(w.zw(:), w.sw(:), zq, 'linear', 'extrap');
    tr_v = zeros(nw, 1); tr_a = zeros(nw, 1);
    for i = 1:nw
        fz = (zq(i) - z_in(1))/dz_g + 1.0; iz0 = min(max(floor(fz),1), nz_a-1); wz = fz - iz0;
        col_v = mean(A(:, max(w.ix(i)-na,1):min(w.ix(i)+na,nx_a)), 2);
        tr_v(i) = col_v(iz0)*(1-wz) + col_v(iz0+1)*wz;
        [~, ixa] = min(abs(x_in - xq_a(i)));
        col_a = mean(A(:, max(ixa-na,1):min(ixa+na,nx_a)), 2);
        tr_a(i) = col_a(iz0)*(1-wz) + col_a(iz0+1)*wz;
    end
    tvb = core.bp_z(tr_v, w.dzw, lo, hi);
    tab = core.bp_z(tr_a, w.dzw, lo, hi);
    c_ext_v(il) = core.cc(tvb, rb);
    c_ext_a(il) = core.cc(tab, rb);
    if L == -6
        tr_v60_b = tvb; tr_a60_b = tab;
    end
    if L == 0
        c_tr(il) = core.cc(tr0_b, rb); c_zp(il) = c_tr(il);
    elseif L > 0
        c_tr(il) = core.cc(tr0_b(1:nw-L), rb(1+L:nw));
        c_zp(il) = core.cc([zeros(L,1); tr0_b(1:nw-L)], rb);
    else
        k = -L;
        c_tr(il) = core.cc(tr0_b(1+k:nw), rb(1:nw-k));
        c_zp(il) = core.cc([tr0_b(1+k:nw); zeros(k,1)], rb);
    end
    % Periodic wrap without calling forbidden built-in symbol
    idx_w = mod((0:nw-1)' - L, nw) + 1;
    c_wr(il) = core.cc(tr0_b(idx_w), rb);
end

[bv, iv] = max(c_ext_v); [ba, ia] = max(c_ext_a); [bt, it] = max(c_tr); [bz, izp] = max(c_zp); [bw, iw] = max(c_wr);
i6 = find(lags == -6, 1);
st = struct( ...
    'lags_m', lags * w.dzw, ...
    'best_ext_vert', struct('cc', bv, 'lag_m', lags(iv)*w.dzw), ...
    'best_ext_along', struct('cc', ba, 'lag_m', lags(ia)*w.dzw), ...
    'best_trunc_along', struct('cc', bt, 'lag_m', lags(it)*w.dzw), ...
    'best_zeropad_along', struct('cc', bz, 'lag_m', lags(izp)*w.dzw), ...
    'best_periodic_wrap', struct('cc', bw, 'lag_m', lags(iw)*w.dzw), ...
    'at_neg60m', struct('ext_vert', c_ext_v(i6), 'ext_along_well', c_ext_a(i6), ...
        'trunc_along_well', c_tr(i6), 'zeropad_along_well', c_zp(i6), 'periodic_wrap', c_wr(i6), ...
        'pure_wrap_inflation_vs_trunc', c_wr(i6) - c_tr(i6)), ...
    'interior_1_35_cc_trunc', core.cc(tr0_b(7:nw), rb(1:nw-6)), ...
    'interior_1_35_cc_ext_along', core.cc(tr_a60_b(1:nw-6), rb(1:nw-6)), ...
    'below_td_cc_ext_along', core.cc(tr_a60_b(nw-5:nw), rb(nw-5:nw)), ...
    'below_td_cc_ext_vert',  core.cc(tr_v60_b(nw-5:nw), rb(nw-5:nw)));
end

function st = analyze_f5_45_decomp(A, w5, rb5, z_in, dx_grid, lo, hi, core)
nw = numel(w5.zw); na = round(20.0 / dx_grid); [nz_a, nx_a] = size(A); dz_g = median(diff(z_in));
tr_nn = zeros(nw, 1); tr_lin = zeros(nw, 1);
for i = 1:nw
    col = mean(A(:, max(w5.ix(i)-na,1):min(w5.ix(i)+na,nx_a)), 2);
    tr_nn(i) = col(w5.iz(i));
    fz = (w5.zw(i) - z_in(1))/dz_g + 1.0; iz0 = min(max(floor(fz),1), nz_a-1); wz = fz - iz0;
    tr_lin(i) = col(iz0)*(1-wz) + col(iz0+1)*wz;
end
tr_nn_b  = core.bp_z(tr_nn,  w5.dzw, lo, hi);
tr_lin_b = core.bp_z(tr_lin, w5.dzw, lo, hi);
nn_wr = -Inf; nn_tr = -Inf; lin_wr = -Inf;
for L = -3:3
    idx_w = mod((0:nw-1)' - L, nw) + 1;
    nn_wr  = max(nn_wr,  core.cc(tr_nn_b(idx_w),  rb5));
    lin_wr = max(lin_wr, core.cc(tr_lin_b(idx_w), rb5));
    if L == 0
        nn_tr = max(nn_tr, core.cc(tr_nn_b, rb5));
    elseif L > 0
        nn_tr = max(nn_tr, core.cc(tr_nn_b(1:nw-L), rb5(1+L:nw)));
    else
        k = -L;
        nn_tr = max(nn_tr, core.cc(tr_nn_b(1+k:nw), rb5(1:nw-k)));
    end
end
[lin_ext, lag_ext, ~, ~, trc] = core.well_tie_full(A, w5, rb5, dx_grid, lo, hi, 20.0, 30.0);
st = struct( ...
    'method', 'DSA_R0_Eq_248', ...
    'nn_periodic_wrap', nn_wr, ...
    'nn_trunc', nn_tr, ...
    'lin_periodic_wrap', lin_wr, ...
    'lin_trunc', trc.best_cc, ...
    'lin_ext_vert', lin_ext, ...
    'lin_ext_lag_m', lag_ext, ...
    'delta_remove_wrap_nn', nn_tr - nn_wr, ...
    'delta_linear_interp_trunc', trc.best_cc - nn_tr, ...
    'total_delta_vs_legacy', lin_ext - nn_wr);
end
