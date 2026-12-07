function extract_rtm_bg_spectra(nthreads)
% WP-2 Step 1 (Zero-LU): Extract multi-depth, multi-anchor spectral diagnostics (Layer A)
% and strictly well-masked (F-5 & F-14 +-300 m excluded) 10-block spatial background
% spectra (Layer B Source 2) for BOTH Volve 4-25 Hz and Volve 4-45 Hz 248-shot.
% All historical caches are 100% READ-ONLY.

if nargin < 1 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p1_geophysics_20261202\scripts');
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_geophysics_20261126\scripts');
addpath(here);

core  = uq_rtm_p1_core();
ccore = uq_rtm_coupling_core();
v3    = uqw1b_v3_core();
cfg   = core.default_cfg('field_obc');

fld_cache = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
v25_dir   = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';
cache248  = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
p1_dir    = 'D:\tmp_uqrtm_geophys_20261126\p1_248';

z_4win = [1000, 1600; 1600, 2100; 2100, 2600; 2600, 3200];
anc_defs = { ...
    'A1_600_1100',   [600.0,  1100.0]; ...
    'A2_800_1300',   [800.0,  1300.0]; ...
    'A3_1000_1600',  [1000.0, 1600.0]; ...
    'A4_1200_1800',  [1200.0, 1800.0]; ...
    'A5_1400_2000',  [1400.0, 2000.0]; ...
    'A6_1000_2200',  [1000.0, 2200.0]};

out = struct();

%% ========================================================================
%  1. VOLVE 4-25 Hz (85 freqs, full depth)
%  ========================================================================
fprintf('=== [WP-2 Extract 1/2] Volve 4-25 Hz (85 freqs) ===\n');
P25 = fld_setup();
z25 = P25.z(P25.in{1}); x25 = P25.x(P25.in{2});
[Z25, X25] = ndgrid(z25, x25);
nin25 = numel(Z25); nf25 = numel(P25.f);

w5_25  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z25, x25);
w14_25 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z25, x25);
[bg_x25, winfo25] = ccore.well_exclusion_mask(x25, cfg.res_x_m, w5_25.sw, w14_25.sw, 300.0);
assert(winfo25.min_dist_F5_m >= 300.0 && winfo25.min_dist_F14_m >= 300.0, 'V25 well exclusion failed!');
fprintf('  V25 well exclusion: kept %d/%d cols (masked %d), min_d(F5)=%.1fm, min_d(F14)=%.1fm\n', ...
    winfo25.n_cols_kept_bg, winfo25.n_cols_total_in_range, winfo25.n_cols_masked_out, ...
    winfo25.min_dist_F5_m, winfo25.min_dist_F14_m);
blk_cols25 = make_10_bg_blocks(x25, bg_x25, winfo25.F5_s_range_m(1) - 300.0);

G25 = load(fullfile(v25_dir, 'volve25_p1_geom.mat'), 'w_sb2', 'TS_sb2', 'w_str', 'TS_str', 'neff_res', 'tanc_new', 'tres_wmed');
g25_list = {'sb2', 'str'};
I25 = struct(); If1_25 = struct(); If3_25 = struct();
for ig = 1:numel(g25_list)
    gn = g25_list{ig};
    I25.(gn)   = zeros(nin25, nf25, 'single');
    If1_25.(gn)= zeros(nin25, nf25, 'single');
    If3_25.(gn)= zeros(nin25, nf25, 'single');
end
for w = 1:3
    S = load(fullfile(v25_dir, sprintf('ac_worker_%dof3.mat', w)), 'jf_list', ...
        'I_sb2', 'If1_sb2', 'If3_sb2', 'I_str', 'If1_str', 'If3_str');
    jf = S.jf_list;
    for ig = 1:numel(g25_list)
        gn = g25_list{ig};
        I25.(gn)(:, jf)    = S.(['I_' gn]);
        If1_25.(gn)(:, jf) = S.(['If1_' gn]);
        If3_25.(gn)(:, jf) = S.(['If3_' gn]);
    end
    clear S
end

x_full25 = (X25 >= cfg.res_x_m(1) & X25 <= cfg.res_x_m(2));
rm25 = (Z25 >= cfg.res_z_m(1) & Z25 <= cfg.res_z_m(2)) & x_full25;
am25 = (Z25 >= cfg.anc_z_m(1) & Z25 <= cfg.anc_z_m(2)) & x_full25;
bg_2d25 = repmat(bg_x25(:)', numel(z25), 1);

geoms25 = struct();
for ig = 1:numel(g25_list)
    gn = g25_list{ig};
    wg = G25.(['w_' gn]); tg = G25.(['TS_' gn]);
    iv1 = core.band_inv_snr(I25.(gn), If1_25.(gn), P25.f, P25.nzi, P25.nxi, P25.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv3 = core.band_inv_snr(I25.(gn), If3_25.(gn), P25.f, P25.nzi, P25.nxi, P25.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [iv_eb, ~, ~] = core.est_eb_v2(iv1, iv3, G25.neff_res.(gn), cfg.eb_eps_min);

    S_anc_def = arrayfun(@(q) rms(double(I25.(gn)(am25(:), q))), 1:nf25);
    S_res_def = arrayfun(@(q) rms(double(I25.(gn)(rm25(:), q))), 1:nf25);
    [W_eq, beta_p, ~] = core.fit_psae(P25.f, S_anc_def, [6.0, 22.0], 14.5);

    % 4 depth slices strictly inside well-masked background (10 spatial blocks!)
    P_blk_cell = cell(10, 1);
    for kb = 1:10, P_blk_cell{kb} = zeros(4, nf25); end
    tau_4win = zeros(1, 4);
    snr_4win = zeros(4, nf25);
    S_full_4win = zeros(4, nf25);
    for iw = 1:4
        zm = (z25 >= z_4win(iw, 1) & z25 <= z_4win(iw, 2));
        m_bg_w = repmat(zm(:), 1, numel(x25)) & bg_2d25;
        m_fu_w = repmat(zm(:), 1, numel(x25)) & x_full25;
        tau_4win(iw) = 120.0 * core.weighted_median(tg(m_bg_w(:), :), wg(m_bg_w(:), :), cfg.w_floor);
        snr_4win(iw, :) = 1.0 ./ max(median(double(iv_eb(m_bg_w(:), :)), 1), 1e-3);
        S_full_4win(iw, :) = arrayfun(@(q) rms(double(I25.(gn)(m_fu_w(:), q))), 1:nf25);
        for kb = 1:10
            cx = false(1, numel(x25)); cx(blk_cols25{kb}) = true;
            mbk = repmat(zm(:), 1, numel(x25)) & repmat(cx, numel(z25), 1);
            P_blk_cell{kb}(iw, :) = mean(double(I25.(gn)(mbk(:), :)).^2, 1);
        end
    end

    % 6 shallow anchor depth windows (Layer A H3 diagnostic)
    t_res_full = double(G25.tres_wmed.(gn));
    anc_sens = struct();
    for ia = 1:size(anc_defs, 1)
        an = anc_defs{ia, 1}; zr = anc_defs{ia, 2};
        ma = (Z25 >= zr(1) & Z25 <= zr(2)) & x_full25;
        ta = core.weighted_median(tg(ma(:), :), wg(ma(:), :), cfg.w_floor);
        sa = arrayfun(@(q) rms(double(I25.(gn)(ma(:), q))), 1:nf25);
        anc_sens.(an) = struct('z_range_m', zr, 'tstar_wmed_ms', ta*1e3, ...
            'dtau_to_res_s', 120.0 * (t_res_full - ta), 'S_anc', sa);
    end

    geoms25.(gn) = struct( ...
        'beta_psae1', beta_p, 'W_psae1', W_eq, ...
        'tanc_wmed_ms', double(G25.tanc_new.(gn))*1e3, 'tres_wmed_ms', t_res_full*1e3, ...
        'dtau_full_anc_to_res_s', 120.0 * (t_res_full - double(G25.tanc_new.(gn))), ...
        'S_full_anc_default', S_anc_def, 'S_full_res', S_res_def, ...
        'S_full_4win', S_full_4win, 'z_4win_m', z_4win, ...
        'tau_4win_s', tau_4win, 'snr_4win', snr_4win, ...
        'P_blk_4win', {P_blk_cell}, 'anchor_sensitivity', anc_sens);
    fprintf('  [V25 %s] beta_psae=%.5f, tau_4win=[%.3f %.3f %.3f %.3f] s (dtau_bg=%.3f s)\n', ...
        gn, beta_p, tau_4win(1), tau_4win(2), tau_4win(3), tau_4win(4), tau_4win(4)-tau_4win(1));
end
clear G25 I25 If1_25 If3_25
out.volve25 = struct('f', P25.f, 'dx', P25.dx, 'well_exclusion', winfo25, 'geoms', geoms25);

%% ========================================================================
%  2. VOLVE 4-45 Hz 248-SHOT (165 freqs, exact unclipped shallow t* from F_eik)
%  ========================================================================
fprintf('\n=== [WP-2 Extract 2/2] Volve 4-45 Hz 248-shot (165 freqs) ===\n');
P45 = load_fld_ro_light(cache248);
[Zi45, Xi45] = ndgrid(P45.in{1}, P45.in{2});
z45 = P45.z(P45.in{1}); x45 = P45.x(P45.in{2});
[Z45, X45] = ndgrid(z45, x45);
vmig45_in = P45.vmig(P45.in{1}, P45.in{2});
nin45 = numel(Z45); nf45 = numel(P45.f);

w5_45  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z45, x45);
w14_45 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z45, x45);
[bg_x45, winfo45] = ccore.well_exclusion_mask(x45, cfg.res_x_m, w5_45.sw, w14_45.sw, 300.0);
assert(winfo45.min_dist_F5_m >= 300.0 && winfo45.min_dist_F14_m >= 300.0, 'V45 well exclusion failed!');
fprintf('  V45 well exclusion: kept %d/%d cols (masked %d), min_d(F5)=%.1fm, min_d(F14)=%.1fm\n', ...
    winfo45.n_cols_kept_bg, winfo45.n_cols_total_in_range, winfo45.n_cols_masked_out, ...
    winfo45.min_dist_F5_m, winfo45.min_dist_F14_m);
blk_cols45 = make_10_bg_blocks(x45, bg_x45, winfo45.F5_s_range_m(1) - 300.0);

x_full45 = (X45 >= cfg.res_x_m(1) & X45 <= cfg.res_x_m(2));
rm45 = (Z45 >= cfg.res_z_m(1) & Z45 <= cfg.res_z_m(2)) & x_full45;
am45 = (Z45 >= cfg.anc_z_m(1) & Z45 <= cfg.anc_z_m(2)) & x_full45;
bg_2d45 = repmat(bg_x45(:)', numel(z45), 1);

mu_S = load(fullfile(cache248, 'mu_info_248.mat'), 'mu_info'); mu_info = mu_S.mu_info; clear mu_S
G_dsa_m  = load(fullfile(cache248, 'geom_dsa.mat'),  'phi_eff');
G_sray_m = load(fullfile(cache248, 'geom_sray.mat'), 'phi_soft');
phi_map = struct('dsa', G_dsa_m.phi_eff, 'sray', G_sray_m.phi_soft);
clear G_dsa_m G_sray_m

tf_file = fullfile(cache248, 'tfields_248.mat');
Sf = load(tf_file, 'F_eik'); F_eik = Sf.F_eik; clear Sf
St = load(tf_file, 'T_eik'); T_eik = St.T_eik; clear St

g45_list = {'dsa', 'sray'};
% Precompute exact unclipped w-weighted median t* on all needed windows (stride 2 on alt anchors for speed)
tstar_meta45 = struct();
for ig = 1:numel(g45_list)
    gn = g45_list{ig};
    Gg = load(fullfile(cache248, ['geom_' gn '.mat']), 'w', 'TS_rel', 'tanc');
    t_old = double(Gg.tanc);
    t_res_full = core.weighted_median(double(Gg.TS_rel(rm45(:), :)) + t_old, Gg.w(rm45(:), :), cfg.w_floor);
    % Exact default anchor [1000, 1600] (stride 1)
    am_idx = find(am45(:));
    ts_am = eval_ts_subset(gn, am_idx, X45, Z45, z45, vmig45_in, P45, phi_map.(gn), T_eik, F_eik, Zi45, Xi45);
    t_anc_full = core.weighted_median(ts_am, Gg.w(am_idx, :), cfg.w_floor);
    clear ts_am

    % 4 background slices (stride 2x2 for shallow z<2200, exact unclipped TS_rel+t_old for z>=2200!)
    tau_4 = zeros(1, 4);
    for iw = 1:4
        zm = (z45 >= z_4win(iw, 1) & z45 <= z_4win(iw, 2));
        mbw = repmat(zm(:), 1, numel(x45)) & bg_2d45;
        if z_4win(iw, 1) >= 2200.0
            idx_w = find(mbw(:));
            tau_4(iw) = 120.0 * core.weighted_median(double(Gg.TS_rel(idx_w, :)) + t_old, Gg.w(idx_w, :), cfg.w_floor);
        else
            sub_m = false(size(mbw)); sub_m(1:2:end, 1:2:end) = true;
            idx_w = find(mbw(:) & sub_m(:));
            ts_w = eval_ts_subset(gn, idx_w, X45, Z45, z45, vmig45_in, P45, phi_map.(gn), T_eik, F_eik, Zi45, Xi45);
            tau_4(iw) = 120.0 * core.weighted_median(ts_w, Gg.w(idx_w, :), cfg.w_floor);
            clear ts_w
        end
    end

    % 6 shallow anchor windows (stride 2x2 except A3 exact)
    t_anc_alt = struct();
    for ia = 1:size(anc_defs, 1)
        an = anc_defs{ia, 1}; zr = anc_defs{ia, 2};
        if strcmp(an, 'A3_1000_1600')
            t_anc_alt.(an) = t_anc_full;
        else
            ma = (Z45 >= zr(1) & Z45 <= zr(2)) & x_full45;
            sub_m = false(size(ma)); sub_m(1:2:end, 1:2:end) = true;
            idx_a = find(ma(:) & sub_m(:));
            ts_a = eval_ts_subset(gn, idx_a, X45, Z45, z45, vmig45_in, P45, phi_map.(gn), T_eik, F_eik, Zi45, Xi45);
            t_anc_alt.(an) = core.weighted_median(ts_a, Gg.w(idx_a, :), cfg.w_floor);
            clear ts_a
        end
    end
    tstar_meta45.(gn) = struct('t_old', t_old, 't_anc_full', t_anc_full, 't_res_full', t_res_full, ...
        'tau_4win', tau_4, 't_anc_alt', t_anc_alt);
    clear Gg
end
clear F_eik T_eik phi_map

geoms45 = struct();
for ig = 1:numel(g45_list)
    gn = g45_list{ig};
    I_all = zeros(nin45, nf45, 'single'); If1_all = I_all; If3_all = I_all;
    S_anc_def = zeros(1, nf45); S_res_def = zeros(1, nf45);
    S_full_4win = zeros(4, nf45);
    P_blk_cell = cell(10, 1);
    for kb = 1:10, P_blk_cell{kb} = zeros(4, nf45); end
    S_anc_alt = zeros(size(anc_defs, 1), nf45);

    % Precompute linear indices for fast single-pass extraction
    am_lin = find(am45(:)); rm_lin = find(rm45(:));
    fu4_lin = cell(4, 1); bg4_lin = cell(4, 1); bk4_lin = cell(10, 4);
    for iw = 1:4
        zm = (z45 >= z_4win(iw, 1) & z45 <= z_4win(iw, 2));
        fu4_lin{iw} = find(repmat(zm(:), 1, numel(x45)) & x_full45);
        bg4_lin{iw} = find(repmat(zm(:), 1, numel(x45)) & bg_2d45);
        for kb = 1:10
            cx = false(1, numel(x45)); cx(blk_cols45{kb}) = true;
            bk4_lin{kb, iw} = find(repmat(zm(:), 1, numel(x45)) & repmat(cx, numel(z45), 1));
        end
    end
    anc_lin = cell(size(anc_defs, 1), 1);
    for ia = 1:size(anc_defs, 1)
        zr = anc_defs{ia, 2};
        anc_lin{ia} = find((Z45 >= zr(1) & Z45 <= zr(2)) & x_full45);
    end

    for jf = 1:nf45
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), ['J0_' gn], ['If1_' gn], ['If3_' gn]);
        If = real(D.(['J0_' gn]));
        I_all(:, jf) = If; If1_all(:, jf) = D.(['If1_' gn]); If3_all(:, jf) = D.(['If3_' gn]);
        S_anc_def(jf) = rms(double(If(am_lin)));
        S_res_def(jf) = rms(double(If(rm_lin)));
        for iw = 1:4
            S_full_4win(iw, jf) = rms(double(If(fu4_lin{iw})));
            for kb = 1:10
                P_blk_cell{kb}(iw, jf) = mean(double(If(bk4_lin{kb, iw})).^2);
            end
        end
        for ia = 1:size(anc_defs, 1)
            S_anc_alt(ia, jf) = rms(double(If(anc_lin{ia})));
        end
    end
    [iv1, iv3] = core.band_inv_snr_hann(I_all, If1_all, If3_all, P45.f, P45.nzi, P45.nxi, P45.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [iv_eb, ~, ~] = core.est_eb_v2(iv1, iv3, mu_info.(gn).n_eff, 1e-3);
    clear I_all If1_all If3_all iv1 iv3

    snr_4win = zeros(4, nf45);
    for iw = 1:4
        snr_4win(iw, :) = 1.0 ./ max(median(double(iv_eb(bg4_lin{iw}, :)), 1), 1e-3);
    end
    clear iv_eb

    psae = v3.fit_psae_variants(P45.f, S_anc_def, [6.0, 38.0], 25.0);
    tm = tstar_meta45.(gn);
    anc_sens = struct();
    for ia = 1:size(anc_defs, 1)
        an = anc_defs{ia, 1}; zr = anc_defs{ia, 2};
        ta = tm.t_anc_alt.(an);
        anc_sens.(an) = struct('z_range_m', zr, 'tstar_wmed_ms', ta*1e3, ...
            'dtau_to_res_s', 120.0 * (tm.t_res_full - ta), 'S_anc', S_anc_alt(ia, :));
    end

    geoms45.(gn) = struct( ...
        'beta_psae1', psae.beta1_raw, 'W_psae1', double(psae.W_psae1(:)'), ...
        'tanc_old_ms', tm.t_old*1e3, 'tanc_wmed_ms', tm.t_anc_full*1e3, 'tres_wmed_ms', tm.t_res_full*1e3, ...
        'dtau_full_anc_to_res_s', 120.0 * (tm.t_res_full - tm.t_anc_full), ...
        'S_full_anc_default', S_anc_def, 'S_full_res', S_res_def, ...
        'S_full_4win', S_full_4win, 'z_4win_m', z_4win, ...
        'tau_4win_s', tm.tau_4win, 'snr_4win', snr_4win, ...
        'P_blk_4win', {P_blk_cell}, 'anchor_sensitivity', anc_sens);
    fprintf('  [V45 %s] beta_psae=%.5f, tau_4win=[%.3f %.3f %.3f %.3f] s (dtau_bg=%.3f s)\n', ...
        gn, psae.beta1_raw, tm.tau_4win(1), tm.tau_4win(2), tm.tau_4win(3), tm.tau_4win(4), tm.tau_4win(4)-tm.tau_4win(1));
end
out.volve45 = struct('f', P45.f, 'dx', P45.dx, 'well_exclusion', winfo45, 'geoms', geoms45);
out.elapsed_s = toc(t_all);

fn_out = fullfile(res_dir, 'rtm_bg_spectra.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(out), 'char'); fclose(fid);
fprintf('Saved %s in %.1fs\n', fn_out, out.elapsed_s);
end

function blk_cols = make_10_bg_blocks(x_vec, bg_mask, x_split_left)
left_idx  = find(bg_mask(:) & (x_vec(:) <= x_split_left));
right_idx = find(bg_mask(:) & (x_vec(:) >  x_split_left));
blk_cols = cell(10, 1);
el = round(linspace(1, numel(left_idx) + 1, 5));
for i = 1:4, blk_cols{i} = left_idx(el(i):(el(i+1)-1)); end
er = round(linspace(1, numel(right_idx) + 1, 7));
for i = 1:6, blk_cols{4 + i} = right_idx(er(i):(er(i+1)-1)); end
end

function TS_sub = eval_ts_subset(gn, idx_v, X_in, Z_in, z_in, vmig_2d, P, phi_v, T_eik, F_eik, Zi, Xi)
xv = X_in(idx_v); zv = Z_in(idx_v); zi_v = Zi(idx_v); xi_v = Xi(idx_v); ph = phi_v(idx_v);
ns = P.nshot; n_s = numel(idx_v); [xs_sort, ord] = sort(P.src_x(:));
TS_sub = zeros(n_s, ns, 'single');
src_z = P.z(P.src_iz); rec_z0 = 90.0;
dz_r = max(double(zv(:)) - rec_z0, 10.0);
xv_d = double(xv(:)); zv_d = double(zv(:)); ph_d = double(ph(:));
zi_v = zi_v(:); xi_v = xi_v(:);
if strcmp(gn, 'dsa')
    for k = 1:ns
        dz_s = max(zv_d - src_z(k), 10.0);
        th_s = atan2(xv_d - P.src_x(k), dz_s);
        th_r = max(min(th_s + 2.0*ph_d, deg2rad(78.0)), -deg2rad(78.0));
        xmir = xv_d + dz_r .* tan(th_r);
        q = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
        k0 = min(floor(q), ns - 1); ww = single(q - k0);
        a = sub2ind([P.nz P.nx ns], zi_v, xi_v, ord(k0));
        b = sub2ind([P.nz P.nx ns], zi_v, xi_v, ord(k0 + 1));
        s0 = sub2ind([P.nz P.nx ns], zi_v, xi_v, k * ones(n_s, 1));
        TS_sub(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
    end
else
    [nzi, nxi] = size(vmig_2d);
    beta = 0.5 ./ sqrt(1 - (2*(1:7)).^(-2)); Tgl = diag(beta, 1) + diag(beta, -1);
    [Vgl, Dgl] = eig(Tgl); [xgl, ogl] = sort(diag(Dgl));
    gl_xi = 0.5 * (xgl + 1.0); gl_w = 0.5 * (2 * (Vgl(1, ogl)').^2);
    z_col = double(zi_v) - double(P.in{1}(1)) + 1; x_col = double(xi_v) - double(P.in{2}(1)) + 1;
    vm_am = vmig_2d(sub2ind([nzi, nxi], z_col, x_col));
    V_gl = zeros(n_s, 8, 'single'); z0_g = z_in(1);
    for q = 1:8
        zq = rec_z0 + gl_xi(q) * dz_r; fz = min(max((zq - z0_g)/P.dx + 1.0, 1.0), nzi - 1e-6);
        iz0 = floor(fz); wz = fz - iz0;
        i0 = sub2ind([nzi, nxi], iz0, x_col); i1 = sub2ind([nzi, nxi], min(iz0+1, nzi), x_col);
        V_gl(:, q) = single(vmig_2d(i0).*(1-wz) + vmig_2d(i1).*wz);
    end
    for k = 1:ns
        Tk = double(T_eik(P.in{1}, P.in{2}, k)); [dTx, dTz] = gradient(Tk, P.dx);
        px = dTx(idx_v); pz = max(dTz(idx_v), 1e-9); th_s = atan2(px, pz);
        near_s = hypot(xv_d - P.src_x(k), zv_d - src_z(k)) < 4*P.dx;
        if any(near_s), th_s(near_s) = atan2(xv_d(near_s) - P.src_x(k), max(zv_d(near_s) - src_z(k), 10.0)); end
        th_r = max(min(th_s + 2.0*ph_d, deg2rad(76.0)), -deg2rad(76.0));
        p_ray = sin(th_r) ./ max(vm_am, 300.0); dx_mir = zeros(n_s, 1);
        for q = 1:8
            vq = double(V_gl(:, q)); pv = max(min(p_ray .* vq, 0.965), -0.965);
            dx_mir = dx_mir + gl_w(q) * (pv ./ sqrt(1.0 - pv.^2));
        end
        xmir = xv_d + dz_r .* dx_mir;
        qi = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
        k0 = min(floor(qi), ns - 1); ww = single(qi - k0);
        a = sub2ind([P.nz P.nx ns], zi_v, xi_v, ord(k0));
        b = sub2ind([P.nz P.nx ns], zi_v, xi_v, ord(k0 + 1));
        s0 = sub2ind([P.nz P.nx ns], zi_v, xi_v, k * ones(n_s, 1));
        TS_sub(:, k) = F_eik(s0) + (1 - ww).*F_eik(a) + ww.*F_eik(b);
    end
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
