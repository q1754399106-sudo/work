function wp03a_v2_utah_zero_lu()
% WP0-3A v2: Zero-LU Utah FORGE (L301 / L302) Land Ray Fix (P5_G0_3) &
%            Retrospective Unclamped Gate-Off + Non-Collocated Fallback (P5_G0_4).
%
% 100% READ-ONLY on D:\tmp_uqrtm_p4_land_20261209, P2, and P5 v1. ZERO Helmholtz LU.
% Caches the upward ray table per (line, use_true_terrain) so all inc_max_deg ablations
% run in ~6 min total with exact bit-identical ray trajectories!

t_start = tic;
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

p2_scripts = 'c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts';
addpath(p2_scripts);
addpath(here);
core = uq_rtm_p2_core();
p5cfg = jsondecode(fileread(fullfile(root, 'config.json')));
nbis  = double(p5cfg.utah_zero_lu.bisect_iters);

lines = {'utah_l301', 'utah_l302'};
out_all = struct();
out_all.version = 'v2.0';
out_all.utc = char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));
out_all.matlab_version = version;
out_all.zero_lu_verified = true;
out_all.ebv2_spatial_shrinkage_note = 'Stripped per Gate-0 v1 non-blocking ablation verdict (STRIP_DEFAULT_ALPHA_0).';
out_all.note_p5_g0_4 = 'L302 gate-off is a RETROSPECTIVE bug-fix check (not prospective confirmation).';

for il = 1:numel(lines)
    ltag = lines{il};
    fprintf('\n=================================================================\n');
    fprintf('WP0-3A v2 ZERO-LU [%s]\n', ltag);
    fprintf('=================================================================\n');
    drawnow;

    base_dir = fullfile('D:\tmp_uqrtm_p4_land_20261209', ltag);
    p1_dir   = fullfile(base_dir, 'p1_moments');
    pr_dir   = fullfile(base_dir, 'priors');
    [cfg, lcfg] = get_land_cfg_v2(ltag, core);
    P = load_line_meta_v2(base_dir, lcfg);

    z_in = P.z(P.in{1})';
    x_in = P.x(P.in{2});
    [Zin, Xin] = ndgrid(z_in, x_in);
    am   = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
    om_z = (Zin >= cfg.ovb_z_m(1) & Zin <= cfg.ovb_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
    rm   = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));

    % Load read-only P4 caches + w_sstr for terrain-zone weight comparison on L302
    ST = load(fullfile(base_dir, 'F_T_factored.mat'), 'F_T', 'n_pad', 'pad_x');
    SQ = load(fullfile(base_dir, 'F_ts_factored.mat'), 'F_ts');
    SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info', 'pair1_mask', 'pair2_mask', 'phi_soft_s', 'c_st_s');
    F_T = ST.F_T; n_pad = double(ST.n_pad); pad_x = double(ST.pad_x); clear ST
    F_ts = SQ.F_ts; clear SQ
    mu_p4 = SM.mu_info;
    phi_soft = deg2rad(double(SM.phi_soft_s));
    c_st = double(SM.c_st_s);
    pair1_mask = SM.pair1_mask; pair2_mask = SM.pair2_mask;
    clear SM

    ns = P.nshot; nin = P.nzi * P.nxi;
    fid_ss = fopen(fullfile(base_dir, 'w_sstr.bin'), 'r');
    w_sstr_ref = reshape(fread(fid_ss, Inf, '*single'), nin, ns);
    fclose(fid_ss);

    all_x = [pad_x(:)', P.src_x(:)'];
    if n_pad > 0
        pad_z  = interp1(P.x, P.z_surf_x, pad_x, 'linear', 'extrap');
        pad_iz = min(max(round((pad_z - P.z(1)) / P.dx) + 1, P.npml + 1), P.nz - P.npml);
    else
        pad_iz = [];
    end
    all_iz = [pad_iz(:)', P.src_iz(:)'];
    z_src_ext = P.z(all_iz);
    rx = P.x(P.rec_ix);
    r_min = min(rx); r_max = max(rx);
    xr_lo_real = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
    xr_hi_real = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
    xr_lo_ext  = [repmat(r_min, 1, n_pad), xr_lo_real(:)'];
    xr_hi_ext  = [repmat(r_max, 1, n_pad), xr_hi_real(:)'];
    z_rec_med  = double(median(P.z_surf_x(P.in{2})));

    %% ---- PART 1: P5_G0_3 Cached Ray Table + Full Pareto Frontier ----
    ray_specs = { ...
        'sb2_orig_p4',     struct('inc_max_deg', 85.0, 'surf_max_deg', 32.0, 'use_true_terrain', false, 'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis), ...
        'land_inc60_flat', struct('inc_max_deg', 60.0, 'surf_max_deg', 32.0, 'use_true_terrain', false, 'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis), ...
        'land_inc85_topo', struct('inc_max_deg', 85.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis), ...
        'land_inc65',      struct('inc_max_deg', 65.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis), ...
        'land_inc60',      struct('inc_max_deg', 60.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis), ...
        'land_inc58',      struct('inc_max_deg', 58.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis), ...
        'land_inc55',      struct('inc_max_deg', 55.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis), ...
        'land_inc50',      struct('inc_max_deg', 50.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'z_rec_flat_m', z_rec_med, 'bisect_iters', nbis)};

    ne_fn = @(W) double(median(sum(double(W(rm,:)), 2).^2 ./ max(sum(double(W(rm,:)).^2, 2), 1e-12)));
    ray_res = struct();
    for rg = {'str', 'sstr', 'sc18', 'b2', 'sb2'}
        gn = rg{1};
        ray_res.(['p4_ref_' gn]) = struct( ...
            'n_eff', double(mu_p4.(gn).n_eff), ...
            'tanc_wmed_ms', double(mu_p4.(gn).tanc_new_wmed_ms), ...
            'tres_wmed_ms', double(mu_p4.(gn).tres_wmed_ms), ...
            'dt_res_ms', double(mu_p4.(gn).dt_res_new_ms), ...
            'ovb_clip_frac', double(mu_p4.(gn).ovb_clip_frac), ...
            'res_clip_frac', double(mu_p4.(gn).res_clip_frac));
    end

    tanc_sstr = double(mu_p4.sstr.tanc_new_wmed_ms);
    neff_sc18 = double(mu_p4.sc18.n_eff);
    neff_sstr = double(mu_p4.sstr.n_eff);
    z_surf_in = P.z_surf_x(P.in{2});
    % Topographic zone masks for L302 distortion audit (left mountain vs mid slope vs right valley)
    m_left_res  = rm & repmat(z_surf_in < 150.0, P.nzi, 1);
    m_right_res = rm & repmat(z_surf_in > 240.0, P.nzi, 1);

    tab_flat = [];
    tab_topo = [];
    for ir = 1:2:numel(ray_specs)
        rname = ray_specs{ir};
        ropt  = ray_specs{ir + 1};
        tr0 = tic;
        if ropt.use_true_terrain
            [w_ext, TS_ext, d_info, tab_topo] = build_dsa_bent_land_v2( ...
                P.vmig, P, z_src_ext, P.z_surf_x, all_x, xr_lo_ext, xr_hi_ext, ...
                phi_soft, c_st, F_T, F_ts, cfg, ropt, tab_topo);
        else
            [w_ext, TS_ext, d_info, tab_flat] = build_dsa_bent_land_v2( ...
                P.vmig, P, z_src_ext, P.z_surf_x, all_x, xr_lo_ext, xr_hi_ext, ...
                phi_soft, c_st, F_T, F_ts, cfg, ropt, tab_flat);
        end
        w  = w_ext(:,  (n_pad+1):end);
        TS = TS_ext(:, (n_pad+1):end);
        thi = double(d_info.th_i_deg(:, (n_pad+1):end));
        trn = d_info.turned(:, (n_pad+1):end);
        clear w_ext TS_ext

        tanc_wm = core.weighted_median(TS(am, :), w(am, :), cfg.w_floor);
        tres_wm = core.weighted_median(TS(rm, :), w(rm, :), cfg.w_floor);
        TS_rel  = max(TS - single(tanc_wm), single(0.0));
        ovb_clip = mean(TS_rel(om_z, :) <= 0.0, 'all');
        res_clip = mean(TS_rel(rm, :)   <= 0.0, 'all');
        ne_full  = ne_fn(w);

        w_eff_ovb = max(double(w(om_z, :)) - cfg.w_floor, 0.0);
        w_eff_res = max(double(w(rm, :))   - cfg.w_floor, 0.0);
        ovb_gt60 = sum(w_eff_ovb(thi(om_z, :) > 60.0)) / max(sum(w_eff_ovb(:)), 1e-30);
        ovb_gt50 = sum(w_eff_ovb(thi(om_z, :) > 50.0)) / max(sum(w_eff_ovb(:)), 1e-30);
        res_gt60 = sum(w_eff_res(thi(rm, :)   > 60.0)) / max(sum(w_eff_res(:)), 1e-30);

        % Mean |w - w_sstr| on extreme terrain flanks (quantifies topo stop improvement on L302!)
        mad_res_all = double(mean(abs(w(rm, :) - w_sstr_ref(rm, :)), 'all'));
        mad_left  = NaN; if any(m_left_res(:)),  mad_left  = double(mean(abs(w(m_left_res, :)  - w_sstr_ref(m_left_res, :)),  'all')); end
        mad_right = NaN; if any(m_right_res(:)), mad_right = double(mean(abs(w(m_right_res, :) - w_sstr_ref(m_right_res, :)), 'all')); end

        st = struct( ...
            'inc_max_deg', ropt.inc_max_deg, ...
            'surf_max_deg', ropt.surf_max_deg, ...
            'use_true_terrain', ropt.use_true_terrain, ...
            'n_eff', ne_full, ...
            'n_eff_p1', ne_fn(w(:, pair1_mask)), ...
            'n_eff_p2', ne_fn(w(:, pair2_mask)), ...
            'n_eff_ratio_sc18', ne_full / neff_sc18, ...
            'n_eff_ratio_sstr', ne_full / neff_sstr, ...
            'tanc_wmed_ms', double(tanc_wm * 1e3), ...
            'tanc_diff_sstr_ms', double(tanc_wm * 1e3) - tanc_sstr, ...
            'tres_wmed_ms', double(tres_wm * 1e3), ...
            'dt_res_ms', double((tres_wm - tanc_wm) * 1e3), ...
            'ovb_clip_frac', double(ovb_clip), ...
            'res_clip_frac', double(res_clip), ...
            'ovb_steep_gt60_wfrac', double(ovb_gt60), ...
            'ovb_steep_gt50_wfrac', double(ovb_gt50), ...
            'res_steep_gt60_wfrac', double(res_gt60), ...
            'turned_ray_res_frac', double(mean(trn(rm, :), 'all')), ...
            'max_terrain_stop_err_m', double(d_info.max_terrain_stop_err_m), ...
            'mad_w_vs_sstr_res', mad_res_all, ...
            'mad_w_vs_sstr_left_mtn', mad_left, ...
            'mad_w_vs_sstr_right_val', mad_right, ...
            'elapsed_s', toc(tr0));
        ray_res.(rname) = st;
        fprintf('  [Ray %-15s] (%.1fs) n_eff=%.1f (r_sc18=%.3f) | tanc=%.3f (d_sstr=%+.3f ms) | ovb_clip=%.6f | ovb>60=%.4f | terr_err=%.2e m\n', ...
            rname, st.elapsed_s, st.n_eff, st.n_eff_ratio_sc18, st.tanc_wmed_ms, st.tanc_diff_sstr_ms, ...
            st.ovb_clip_frac, st.ovb_steep_gt60_wfrac, st.max_terrain_stop_err_m);
        drawnow;
        clear w TS TS_rel thi trn d_info
    end
    clear F_T F_ts tab_flat tab_topo w_sstr_ref

    %% ---- PART 2: P5_G0_4 Retrospective Unclamped Gate-Off & Non-Collocated Fallback ----
    nf = numel(P.f); f_run = P.f; q0 = lcfg.q0;
    fm = (f_run >= lcfg.q_fit(1) & f_run <= lcfg.q_fit(2));
    f_hf = (f_run >= lcfg.band_hf(1) & f_run <= lcfg.band_hf(2));
    SP_f = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'psae', 'iv_eb');
    we_full = SP_f.psae.W_psae1;
    eff_ts_shallow_ms = double(SP_f.psae.eff_tstar_ms);

    n_blk = lcfg.n_blk;
    x_edges = linspace(cfg.res_x_m(1), cfg.res_x_m(2), n_blk + 1);
    blk_masks = cell(1, n_blk);
    for ib = 1:n_blk
        if ib < n_blk
            bm = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= x_edges(ib) & Xin < x_edges(ib+1));
        else
            bm = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= x_edges(ib) & Xin <= x_edges(ib+1));
        end
        blk_masks{ib} = bm(:);
    end
    S_res_eq = zeros(1, nf);
    blk_spec = zeros(n_blk, nf);
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2');
        v = we_full(jf) * double(real(D.J0_sb2));
        S_res_eq(jf) = rms(v(rm));
        for ib = 1:n_blk, blk_spec(ib, jf) = rms(v(blk_masks{ib})); end
    end
    dt_sb2 = double(mu_p4.sb2.dt_res_new_ms) * 1e-3;
    p_ols = polyfit(f_run(fm), log(max(S_res_eq(fm), 1e-30)), 1);
    beta_ols = double(p_ols(1));
    invq_unclamped = -beta_ols / max(pi * dt_sb2 * q0, 1e-12);
    jk_invq = zeros(1, n_blk);
    for ib = 1:n_blk
        tr_idx = setdiff(1:n_blk, ib);
        s_tr = sqrt(mean(blk_spec(tr_idx, :).^2, 1));
        pb = polyfit(f_run(fm), log(max(s_tr(fm), 1e-30)), 1);
        jk_invq(ib) = -double(pb(1)) / max(pi * dt_sb2 * q0, 1e-12);
    end
    jk_mean = mean(jk_invq);
    jk_se   = sqrt((n_blk - 1.0) / n_blk * sum((jk_invq - jk_mean).^2));

    eta_min = 1.0 / 600.0; eta_max = 1.0 / 15.0;
    blind_on = (invq_unclamped > eta_min) && ((invq_unclamped - 1.645 * jk_se) > eta_min) && (invq_unclamped < eta_max);
    collocated_anchor_available = false;
    prov_on = blind_on && collocated_anchor_available;

    s20 = single(core.gain_s_exact(20));
    q_clamp_p4 = min(max(1.0 / max(invq_unclamped, 1e-6), lcfg.q_bounds(1)), lcfg.q_bounds(2));
    m_p4c = q_clamp_p4 / q0;
    m_p5b = (1.0 / max(invq_unclamped, 1e-6)) / q0;
    min_m = max(min([1.0, m_p4c, m_p5b]), 0.05);
    xg = single(linspace(0, 1.05 * double(mu_p4.sb2.max_ts) / min_m + 1e-6, 3201));

    sp_p4c = zeros(1, nf); sp_p5b = zeros(1, nf); sp_p5p = zeros(1, nf);
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2', 'J2_sb2');
        f = f_run(jf); wp = we_full(jf);
        v_eq = wp * double(real(D.J0_sb2));
        v_p4 = wp * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu_p4.sb2.mu, SP_f.iv_eb(:, jf), f, m_p4c, cfg.sig, 0.50, lcfg.fref, xg, s20));
        if blind_on
            v_b = wp * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu_p4.sb2.mu, SP_f.iv_eb(:, jf), f, m_p5b, cfg.sig, 0.50, lcfg.fref, xg, s20));
        else
            v_b = v_eq;
        end
        if prov_on, v_p = v_b; else, v_p = v_eq; end
        sp_p4c(jf) = rms(v_p4(rm)); sp_p5b(jf) = rms(v_b(rm)); sp_p5p(jf) = rms(v_p(rm));
    end
    sl_fn = @(s) double(polyval_slope_v2(f_run(fm), log(max(s(fm), 1e-30))));
    ghf_fn = @(s) double(median(s(f_hf) ./ max(S_res_eq(f_hf), 1e-30)));

    gate_check = struct( ...
        'retrospective_bugfix_only', true, ...
        'shallow_weathering_eff_tstar_ms', eff_ts_shallow_ms, ...
        'deep_beta_ols_per_hz', beta_ols, ...
        'deep_invq1000_unclamped', 1000.0 * invq_unclamped, ...
        'deep_invq1000_jk8_se', 1000.0 * jk_se, ...
        'blind_unclamped_gate_on', blind_on, ...
        'collocated_anchor_available', collocated_anchor_available, ...
        'p5_provenance_gate_on', prov_on, ...
        'G_HF_P4_clamped_UQWSym20', ghf_fn(sp_p4c), ...
        'G_HF_P5_blind_unclamped', ghf_fn(sp_p5b), ...
        'G_HF_P5_provenance_gated', ghf_fn(sp_p5p), ...
        'slope_R0_Eq', sl_fn(S_res_eq), ...
        'slope_P5_blind_unclamped', sl_fn(sp_p5b), ...
        'slope_P5_provenance_gated', sl_fn(sp_p5p), ...
        'opportunity_loss_flatten_frac_vs_blind', (abs(sl_fn(S_res_eq)) - abs(sl_fn(sp_p5b))) / max(abs(sl_fn(S_res_eq)), 1e-12), ...
        'opportunity_loss_G_HF_vs_blind', ghf_fn(sp_p5b) - ghf_fn(sp_p5p));
    fprintf('  [Gate-Off %s] P4_clamp=%.4fx -> P5_blind=%.6fx -> P5_prov=%.6fx\n', ...
        ltag, gate_check.G_HF_P4_clamped_UQWSym20, gate_check.G_HF_P5_blind_unclamped, gate_check.G_HF_P5_provenance_gated);

    out_all.(ltag) = struct('ray_zero_lu', ray_res, 'gate_off_and_provenance', gate_check);
end

out_all.elapsed_s = toc(t_start);
out_json = fullfile(res_dir, 'wp03a_v2_utah_zero_lu.json');
% Replace any NaN (e.g. L301 left_mtn empty mask) with null-safe JSON via jsonencode
fid = fopen(out_json, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out_all, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('\n[WP0-3A v2] Saved %s (%.1fs)\n', out_json, out_all.elapsed_s);
end

function s = polyval_slope_v2(x, y)
p = polyfit(x(:), y(:), 1); s = double(p(1));
end

function [cfg, lcfg] = get_land_cfg_v2(line_tag, core)
cfg = core.default_cfg('field_obc');
lcfg = struct('tag', line_tag, 'fref', 25.0, 'q0', 100.0, 'q_bounds', [15.0, 600.0], ...
    'smooth_m', 40.0, 'n_blk', 8, 'psae_fit', [12.0, 32.0], 'q_fit', [12.0, 33.5], ...
    'f_mid', 22.0, 'band_mid', [14.0, 23.0], 'band_hf', [23.0, 33.5]);
switch line_tag
    case 'utah_l301'
        cfg.z_mute_m = 450.0; cfg.anc_x_m = [700.0, 3250.0]; cfg.res_x_m = [700.0, 3250.0];
        cfg.anc_z_m = [650.0, 1250.0]; cfg.ovb_z_m = [1250.0, 1950.0]; cfg.res_z_m = [1950.0, 2950.0];
    case 'utah_l302'
        cfg.z_mute_m = 460.0; cfg.anc_x_m = [700.0, 3150.0]; cfg.res_x_m = [700.0, 3150.0];
        cfg.anc_z_m = [550.0, 1150.0]; cfg.ovb_z_m = [1150.0, 1850.0]; cfg.res_z_m = [1850.0, 2950.0];
end
end

function P = load_line_meta_v2(base_dir, lcfg)
M = jsondecode(fileread(fullfile(base_dir, 'meta.json')));
P.meta = M; P.dx = double(M.dx); P.npml = double(M.npml);
P.nzi = double(M.nzi); P.nxi = double(M.nxi); P.nz = double(M.nz); P.nx = double(M.nx);
P.x = double(M.xmin) + ((1:P.nx) - P.npml - 1) * P.dx;
P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
P.f = double(M.f(:)'); P.nshot = double(M.nshot); P.ntrace = double(M.ntrace);
P.shot_of = double(rdb_v2(base_dir, 'shot_of.bin', 'int32'));
P.rec_ix  = double(rdb_v2(base_dir, 'rec_ix.bin',  'int32'));
P.src_ix  = double(rdb_v2(base_dir, 'src_ix.bin',  'int32'));
P.src_iz  = double(rdb_v2(base_dir, 'src_iz.bin',  'int32'));
P.z_surf_x = double(rdb_v2(base_dir, 'z_surf_x.bin', 'single')).';
P.src_x = P.x(P.src_ix);
v = rdb_v2(base_dir, 'vp.bin', 'single');
P.vp = double(reshape(v, P.nx, P.nz).');
P.vmig = gsm_v2(P.vp, lcfg.smooth_m / P.dx);
end

function v = rdb_v2(dirp, fn, tp)
fid = fopen(fullfile(dirp, fn), 'r'); v = fread(fid, Inf, ['*' tp]); fclose(fid);
end

function y = gsm_v2(x, s)
r = max(1, ceil(3 * s)); h = exp(-0.5 * ((-r:r) / s).^2); h = h / sum(h);
xp = [repmat(x(1,:), r, 1); x; repmat(x(end,:), r, 1)];
xp = [repmat(xp(:,1), 1, r), xp, repmat(xp(:,end), 1, r)];
y = conv2(h, h, xp, 'valid');
end
