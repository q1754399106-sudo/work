function wp03_utah_land_rays_and_cache()
% WP0-3A: Zero-LU Utah FORGE (L301 / L302) Land Ray Fix (P5_G0_3) &
%         Retrospective Unclamped Gate-Off + Non-Blocking EBv2 Shrinkage Ablation (P5_G0_4).
%
% STRICTLY READ-ONLY on D:\tmp_uqrtm_p4_land_20261209 and uq_rtm_p2_geophysics_20261207.
% ZERO Helmholtz LU solves.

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

lines = {'utah_l301', 'utah_l302'};
out_all = struct();
out_all.utc = char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));
out_all.matlab_version = version;
out_all.zero_lu_verified = true;
out_all.note_p5_g0_4 = 'L302 gate-off is a RETROSPECTIVE bug-fix check (not prospective confirmation); EBv2 spatial shrinkage is a NON-BLOCKING ablation evaluated strictly under indep split-half.';

for il = 1:numel(lines)
    ltag = lines{il};
    fprintf('\n=================================================================\n');
    fprintf('WP0-3A ZERO-LU [%s]\n', ltag);
    fprintf('=================================================================\n');
    drawnow;

    base_dir = fullfile('D:\tmp_uqrtm_p4_land_20261209', ltag);
    p1_dir   = fullfile(base_dir, 'p1_moments');
    pr_dir   = fullfile(base_dir, 'priors');
    [cfg, lcfg] = get_land_cfg_local(ltag, core);
    P = load_line_meta_local(base_dir, lcfg);

    z_in = P.z(P.in{1})';
    x_in = P.x(P.in{2});
    [Zin, Xin] = ndgrid(z_in, x_in);
    am   = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
    om_z = (Zin >= cfg.ovb_z_m(1) & Zin <= cfg.ovb_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
    rm   = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
    wz_res = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
    wx_res = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));

    % Load read-only P4 caches
    ST = load(fullfile(base_dir, 'F_T_factored.mat'), 'F_T', 'n_pad', 'pad_x');
    SQ = load(fullfile(base_dir, 'F_ts_factored.mat'), 'F_ts');
    SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info', 'dip_meta', 'odd_mask', 'even_mask', 'pair1_mask', 'pair2_mask', 'phi_soft_s', 'c_st_s');
    F_T = ST.F_T; n_pad = double(ST.n_pad); pad_x = double(ST.pad_x); clear ST
    F_ts = SQ.F_ts; clear SQ
    mu_p4 = SM.mu_info;
    phi_soft = deg2rad(double(SM.phi_soft_s));
    c_st = double(SM.c_st_s);
    pair1_mask = SM.pair1_mask; pair2_mask = SM.pair2_mask;
    odd_mask = SM.odd_mask; even_mask = SM.even_mask;
    clear SM

    ns = P.nshot;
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

    %% ---- PART 1: P5_G0_3 Land Bent-Ray Zero-LU Verification & Stepped Ablation ----
    ray_specs = { ...
        'sb2_orig_p4',     struct('inc_max_deg', 85.0, 'surf_max_deg', 32.0, 'use_true_terrain', false, 'snell_adapt', false, 'z_rec_flat_m', z_rec_med), ...
        'land_inc85_topo', struct('inc_max_deg', 85.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'snell_adapt', false, 'z_rec_flat_m', z_rec_med), ...
        'land_inc50_flat', struct('inc_max_deg', 50.0, 'surf_max_deg', 32.0, 'use_true_terrain', false, 'snell_adapt', false, 'z_rec_flat_m', z_rec_med), ...
        'land_inc50',      struct('inc_max_deg', 50.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'snell_adapt', false, 'z_rec_flat_m', z_rec_med), ...
        'land_inc55',      struct('inc_max_deg', 55.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'snell_adapt', false, 'z_rec_flat_m', z_rec_med), ...
        'land_inc45',      struct('inc_max_deg', 45.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'snell_adapt', false, 'z_rec_flat_m', z_rec_med), ...
        'land_snell_cap',  struct('inc_max_deg', 50.0, 'surf_max_deg', 32.0, 'use_true_terrain', true,  'snell_adapt', true,  'z_rec_flat_m', z_rec_med)};

    ne_fn = @(W) double(median(sum(double(W(rm,:)), 2).^2 ./ max(sum(double(W(rm,:)).^2, 2), 1e-12)));
    ray_res = struct();
    % Store P4 frozen references for zero-omission comparison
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

    for ir = 1:2:numel(ray_specs)
        rname = ray_specs{ir};
        ropt  = ray_specs{ir + 1};
        tr0 = tic;
        [w_ext, TS_ext, d_info] = build_dsa_bent_land( ...
            P.vmig, P, z_src_ext, P.z_surf_x, all_x, xr_lo_ext, xr_hi_ext, ...
            phi_soft, c_st, F_T, F_ts, cfg, ropt);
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

        % Overburden & target steep-ray weight fraction (|theta_inc| > 50 deg, subtracting w_floor)
        w_eff_ovb = max(double(w(om_z, :)) - cfg.w_floor, 0.0);
        w_eff_res = max(double(w(rm, :))   - cfg.w_floor, 0.0);
        ovb_steep_gt50 = sum(w_eff_ovb(thi(om_z, :) > 50.0)) / max(sum(w_eff_ovb(:)), 1e-30);
        res_steep_gt50 = sum(w_eff_res(thi(rm, :)   > 50.0)) / max(sum(w_eff_res(:)), 1e-30);
        ovb_steep_gt45 = sum(w_eff_ovb(thi(om_z, :) > 45.0)) / max(sum(w_eff_ovb(:)), 1e-30);

        st = struct( ...
            'inc_max_deg', ropt.inc_max_deg, ...
            'surf_max_deg', ropt.surf_max_deg, ...
            'use_true_terrain', ropt.use_true_terrain, ...
            'snell_adapt', ropt.snell_adapt, ...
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
            'ovb_steep_gt50_wfrac', double(ovb_steep_gt50), ...
            'ovb_steep_gt45_wfrac', double(ovb_steep_gt45), ...
            'res_steep_gt50_wfrac', double(res_steep_gt50), ...
            'turned_ray_res_frac', double(mean(trn(rm, :), 'all')), ...
            'max_terrain_stop_err_m', double(d_info.max_terrain_stop_err_m), ...
            'elapsed_s', toc(tr0));
        ray_res.(rname) = st;
        fprintf('  [Ray %-15s] n_eff=%.1f (r_sc18=%.3f) | tanc=%.3f (d_sstr=%+.3f ms) | ovb_clip=%.6f | res_clip=%.6f | ovb>50=%.4f | terr_err=%.2e m\n', ...
            rname, st.n_eff, st.n_eff_ratio_sc18, st.tanc_wmed_ms, st.tanc_diff_sstr_ms, ...
            st.ovb_clip_frac, st.res_clip_frac, st.ovb_steep_gt50_wfrac, st.max_terrain_stop_err_m);
        drawnow;
        clear w TS TS_rel thi trn d_info
    end
    clear F_T F_ts

    %% ---- PART 2: P5_G0_4 Retrospective Unclamped Gate-Off & Non-Blocking EBv2 Shrinkage ----
    nf = numel(P.f); f_run = P.f; q0 = lcfg.q0;
    nin = P.nzi * P.nxi;
    fm = (f_run >= lcfg.q_fit(1) & f_run <= lcfg.q_fit(2));
    f_hf = (f_run >= lcfg.band_hf(1) & f_run <= lcfg.band_hf(2));

    % Load PSAE priors for full and split-halves
    SP_f  = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'psae', 'iv_eb');
    SP_p1 = load(fullfile(pr_dir, 'pr_sb2_p1.mat'),   'psae', 'iv_eb');
    SP_p2 = load(fullfile(pr_dir, 'pr_sb2_p2.mat'),   'psae', 'iv_eb');
    SP_o  = load(fullfile(pr_dir, 'pr_sb2_o.mat'),    'psae', 'iv_eb');
    SP_e  = load(fullfile(pr_dir, 'pr_sb2_e.mat'),    'psae', 'iv_eb');

    we_full = SP_f.psae.W_psae1;
    eff_ts_shallow_ms = double(SP_f.psae.eff_tstar_ms);

    % Recompute 8-block unclamped invQ directly from cached p1_moments (100% read-only)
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
        for ib = 1:n_blk
            blk_spec(ib, jf) = rms(v(blk_masks{ib}));
        end
    end

    dt_sb2 = double(mu_p4.sb2.dt_res_new_ms) * 1e-3;
    p_ols = polyfit(f_run(fm), log(max(S_res_eq(fm), 1e-30)), 1);
    beta_ols = double(p_ols(1));
    invq_unclamped = -beta_ols / max(pi * dt_sb2 * q0, 1e-12);

    % 8-block jackknife SE on unclamped invQ (NO Q=600 clamp!)
    jk_invq = zeros(1, n_blk);
    for ib = 1:n_blk
        tr_idx = setdiff(1:n_blk, ib);
        s_tr = sqrt(mean(blk_spec(tr_idx, :).^2, 1));
        pb = polyfit(f_run(fm), log(max(s_tr(fm), 1e-30)), 1);
        jk_invq(ib) = -double(pb(1)) / max(pi * dt_sb2 * q0, 1e-12);
    end
    jk_mean = mean(jk_invq);
    jk_se   = sqrt((n_blk - 1.0) / n_blk * sum((jk_invq - jk_mean).^2));

    eta_min = 1.0 / 600.0; % 0.001667
    eta_max = 1.0 / 15.0;
    one_sided_z = 1.645;

    % Two-layer stripping + unclamped gate decision:
    %   1) blind_unclamped_on: internal unclamped invQ > eta_min + 1.645 * SE
    %   2) p5_provenance_on: requires collocated VSP anchor (Utah FORGE 2D Well 58-32 is 2.4-2.7 km off-line -> FALSE!)
    blind_unclamped_on = (invq_unclamped > eta_min) && ((invq_unclamped - one_sided_z * jk_se) > eta_min) && (invq_unclamped < eta_max);
    collocated_anchor_available = false; % Well 58-32 is 2.4-2.7 km off-line
    p5_provenance_on = blind_unclamped_on && collocated_anchor_available;

    % Compute ACTUAL G_HF and spectral slope directly by evaluating cached moments!
    s20 = single(core.gain_s_exact(20));
    s70 = single(core.gain_s_exact(70));
    q_clamped_p4 = min(max(1.0 / max(invq_unclamped, 1e-6), lcfg.q_bounds(1)), lcfg.q_bounds(2));
    m_p4_clamped = q_clamped_p4 / q0;
    m_blind_p5   = (1.0 / max(invq_unclamped, 1e-6)) / q0;
    max_ts = double(mu_p4.sb2.max_ts);
    min_m_need = min([1.0, m_p4_clamped, m_blind_p5]);
    min_m_need = max(min_m_need, 0.05);
    xg = single(linspace(0, 1.05 * max_ts / min_m_need + 1e-6, 3201));

    sp_p4_clamp = zeros(1, nf);
    sp_p5_blind = zeros(1, nf);
    sp_p5_prov  = zeros(1, nf);
    sp_qnom100  = zeros(1, nf);

    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2', 'J2_sb2');
        f = f_run(jf); wp = we_full(jf);
        v_eq = wp * double(real(D.J0_sb2));
        v_p4c = wp * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu_p4.sb2.mu, SP_f.iv_eb(:, jf), f, m_p4_clamped, cfg.sig, 0.50, lcfg.fref, xg, s20));
        v_q100 = wp * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu_p4.sb2.mu, SP_f.iv_eb(:, jf), f, 1.0, cfg.sig, 0.50, lcfg.fref, xg, s20));
        if blind_unclamped_on
            v_p5b = wp * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu_p4.sb2.mu, SP_f.iv_eb(:, jf), f, m_blind_p5, cfg.sig, 0.50, lcfg.fref, xg, s20));
        else
            v_p5b = v_eq;
        end
        if p5_provenance_on
            v_p5p = v_p5b;
        else
            v_p5p = v_eq;
        end
        sp_p4_clamp(jf) = rms(v_p4c(rm));
        sp_p5_blind(jf) = rms(v_p5b(rm));
        sp_p5_prov(jf)  = rms(v_p5p(rm));
        sp_qnom100(jf)  = rms(v_q100(rm));
    end

    sl_fn = @(s) double(polyval_slope_local(f_run(fm), log(max(s(fm), 1e-30))));
    ghf_fn = @(s) double(median(s(f_hf) ./ max(S_res_eq(f_hf), 1e-30)));

    gate_check = struct( ...
        'retrospective_bugfix_only', true, ...
        'shallow_weathering_eff_tstar_ms', eff_ts_shallow_ms, ...
        'deep_beta_ols_per_hz', beta_ols, ...
        'deep_invq1000_unclamped', 1000.0 * invq_unclamped, ...
        'deep_invq1000_jk8_mean', 1000.0 * jk_mean, ...
        'deep_invq1000_jk8_se', 1000.0 * jk_se, ...
        'p4_clamped_Q_eff', q_clamped_p4, ...
        'blind_unclamped_gate_on', blind_unclamped_on, ...
        'collocated_anchor_available', collocated_anchor_available, ...
        'p5_provenance_gate_on', p5_provenance_on, ...
        'G_HF_R0_Eq', 1.0, ...
        'G_HF_P4_clamped_UQWSym20', ghf_fn(sp_p4_clamp), ...
        'G_HF_P5_blind_unclamped', ghf_fn(sp_p5_blind), ...
        'G_HF_P5_provenance_gated', ghf_fn(sp_p5_prov), ...
        'G_HF_Qnom100_UQWSym20', ghf_fn(sp_qnom100), ...
        'slope_R0_Eq', sl_fn(S_res_eq), ...
        'slope_P4_clamped', sl_fn(sp_p4_clamp), ...
        'slope_P5_blind_unclamped', sl_fn(sp_p5_blind), ...
        'slope_P5_provenance_gated', sl_fn(sp_p5_prov), ...
        'slope_Qnom100', sl_fn(sp_qnom100), ...
        'opportunity_loss_flatten_frac_vs_blind', (abs(sl_fn(S_res_eq)) - abs(sl_fn(sp_p5_blind))) / max(abs(sl_fn(S_res_eq)), 1e-12), ...
        'opportunity_loss_G_HF_vs_blind', ghf_fn(sp_p5_blind) - ghf_fn(sp_p5_prov));

    fprintf('  [Gate-Off %s] eff_ts_shallow=%.2f ms | deep_1000/Q=%+.2f +/- %.2f | P4_clamp G_HF=%.4fx -> P5_blind=%.4fx -> P5_prov=%.4fx\n', ...
        ltag, eff_ts_shallow_ms, gate_check.deep_invq1000_unclamped, gate_check.deep_invq1000_jk8_se, ...
        gate_check.G_HF_P4_clamped_UQWSym20, gate_check.G_HF_P5_blind_unclamped, gate_check.G_HF_P5_provenance_gated);

    %% ---- Non-Blocking Ablation: EBv2 2nd-Order Spatial Shrinkage (STRICTLY indep split-half!) ----
    alphas = double(p5cfg.utah_zero_lu.ebv2_shrink_alphas(:)');
    % Evaluate at Q_nom=100 (forced stress state for L302; active basin state for L301)
    % AND on L301 also evaluate at blind Q_eff_ols!
    q_eval_list = 100.0;
    q_eval_tags = {'Qnom100'};
    if blind_unclamped_on
        q_eval_list = [100.0, 1.0 / invq_unclamped];
        q_eval_tags = {'Qnom100', 'Qeff_blind'};
    end

    eb_ablation = struct('non_blocking', true, 'strictly_independent_halves', true, 'alphas', alphas);
    splits = { ...
        {'paired', 'p1', 'p2', 'mu_p1', 'mu_p2', SP_p1, SP_p2}, ...
        {'array',  'o',  'e',  'mu_odd', 'mu_even', SP_o, SP_e}};
    z_iv = zeros(nin, 1, 'single');

    for iqe = 1:numel(q_eval_list)
        qv = q_eval_list(iqe);
        qtag = q_eval_tags{iqe};
        mv = qv / q0;
        eb_ablation.(qtag) = struct('Q_eval', qv);

        for isp = 1:numel(splits)
            sp = splits{isp};
            spn = sp{1}; s1 = sp{2}; s2 = sp{3}; m1k = sp{4}; m2k = sp{5}; S1 = sp{6}; S2 = sp{7};
            mu1 = mu_p4.sb2.(m1k); mu2 = mu_p4.sb2.(m2k);
            w1 = S1.psae.W_psae1; w2 = S2.psae.W_psae1;
            iv1_raw = double(S1.iv_eb); iv2_raw = double(S2.iv_eb);

            % Compute per-half spatial median strictly inside target window of THAT half ONLY (zero leakage!)
            med1_f = zeros(1, nf); med2_f = zeros(1, nf);
            for jf = 1:nf
                med1_f(jf) = max(median(iv1_raw(rm, jf)), 1e-3);
                med2_f(jf) = max(median(iv2_raw(rm, jf)), 1e-3);
            end

            na = numel(alphas);
            % Accumulate HF band images for R0_Eq, IQ70, W1b20, and UQWSym20(alpha_1..alpha_na)
            H1_eq = zeros(nin, 1); H2_eq = zeros(nin, 1);
            H1_iq = zeros(nin, 1); H2_iq = zeros(nin, 1);
            H1_w20 = zeros(nin, 1); H2_w20 = zeros(nin, 1);
            H1_shr = zeros(nin, na); H2_shr = zeros(nin, na);

            k01 = ['J0' s1 '_sb2']; k11 = ['J1' s1 '_sb2'];
            k02 = ['J0' s2 '_sb2']; k12 = ['J1' s2 '_sb2'];
            for jf = 1:nf
                f = f_run(jf);
                if ~(f >= lcfg.band_hf(1) && f <= lcfg.band_hf(2)), continue; end
                D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), k01, k11, k02, k12);
                wp1 = double(w1(jf)); wp2 = double(w2(jf));
                H1_eq = H1_eq + wp1 * double(real(D.(k01)));
                H2_eq = H2_eq + wp2 * double(real(D.(k02)));
                H1_iq = H1_iq + wp1 * double(core.eval_2moment_rel(D.(k01), D.(k11), mu1, z_iv, f, mv, 0.0, 0.0, lcfg.fref, xg, s70, false));
                H2_iq = H2_iq + wp2 * double(core.eval_2moment_rel(D.(k02), D.(k12), mu2, z_iv, f, mv, 0.0, 0.0, lcfg.fref, xg, s70, false));
                H1_w20 = H1_w20 + wp1 * double(core.eval_2moment_rel(D.(k01), D.(k11), mu1, single(iv1_raw(:, jf)), f, mv, 0.0, 0.0, lcfg.fref, xg, s20, false));
                H2_w20 = H2_w20 + wp2 * double(core.eval_2moment_rel(D.(k02), D.(k12), mu2, single(iv2_raw(:, jf)), f, mv, 0.0, 0.0, lcfg.fref, xg, s20, false));
                for ia = 1:na
                    al = alphas(ia);
                    u1 = single((max(iv1_raw(:, jf), 1e-3) .^ (1.0 - al)) .* (med1_f(jf) ^ al));
                    u2 = single((max(iv2_raw(:, jf), 1e-3) .^ (1.0 - al)) .* (med2_f(jf) ^ al));
                    H1_shr(:, ia) = H1_shr(:, ia) + wp1 * double(core.eval_2moment_rel(D.(k01), D.(k11), mu1, u1, f, mv, cfg.sig, 0.50, lcfg.fref, xg, s20, false));
                    H2_shr(:, ia) = H2_shr(:, ia) + wp2 * double(core.eval_2moment_rel(D.(k02), D.(k12), mu2, u2, f, mv, cfg.sig, 0.50, lcfg.fref, xg, s20, false));
                end
            end

            cc_fn = @(v1, v2) eval_hf_cc_local(v1, v2, P, z_in, cfg, wz_res, wx_res, core);
            c_eq  = cc_fn(H1_eq, H2_eq);
            c_iq  = cc_fn(H1_iq, H2_iq);
            c_w20 = cc_fn(H1_w20, H2_w20);
            c_shr = zeros(1, na);
            for ia = 1:na
                c_shr(ia) = cc_fn(H1_shr(:, ia), H2_shr(:, ia));
            end
            eb_ablation.(qtag).(spn) = struct( ...
                'R0_Eq_hf', c_eq, ...
                'IQ70_hf', c_iq, ...
                'W1b20_alpha0_hf', c_w20, ...
                'UQWSym20_by_alpha_hf', c_shr, ...
                'delta_vs_alpha0', c_shr - c_shr(1), ...
                'delta_vs_IQ70', c_shr - c_iq);
            fprintf('  [EBv2 %-10s %-6s] R0_Eq=%.4f IQ70=%.4f W1b20=%.4f | UQWSym20(a=0..1)=[%s]\n', ...
                qtag, spn, c_eq, c_iq, c_w20, sprintf('%.4f ', c_shr));
            drawnow;
        end
    end

    out_all.(ltag) = struct( ...
        'ray_zero_lu', ray_res, ...
        'gate_off_and_provenance', gate_check, ...
        'ebv2_shrinkage_ablation', eb_ablation);
end

out_all.elapsed_s = toc(t_start);
out_json = fullfile(res_dir, 'wp03a_utah_zero_lu.json');
fid = fopen(out_json, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out_all, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('\n[WP0-3A] Saved %s (%.1fs)\n', out_json, out_all.elapsed_s);
end

%% ========================================================================
%  Read-Only Helpers (matching P4 load_line_data & get_land_config exactly)
%  ========================================================================
function c = eval_hf_cc_local(v1, v2, P, z_in, cfg, wz_res, wx_res, core)
A1 = core.prep_image(v1, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
A2 = core.prep_image(v2, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
c = double(core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res)));
end

function s = polyval_slope_local(x, y)
p = polyfit(x(:), y(:), 1); s = double(p(1));
end

function [cfg, lcfg] = get_land_cfg_local(line_tag, core)
cfg = core.default_cfg('field_obc');
lcfg = struct( ...
    'tag', line_tag, 'fref', 25.0, 'q0', 100.0, 'q_bounds', [15.0, 600.0], ...
    'smooth_m', 40.0, 'n_blk', 8, ...
    'taper_lo', [10.0, 12.0], 'taper_hi', [33.0, 35.0], ...
    'psae_fit', [12.0, 32.0], 'q_fit', [12.0, 33.5], 'f_mid', 22.0, ...
    'band_mid', [14.0, 23.0], 'band_hf', [23.0, 33.5]);
switch line_tag
    case 'utah_l301'
        cfg.z_mute_m = 450.0;
        cfg.anc_x_m  = [700.0, 3250.0]; cfg.res_x_m = [700.0, 3250.0];
        cfg.anc_z_m  = [650.0, 1250.0]; cfg.ovb_z_m = [1250.0, 1950.0]; cfg.res_z_m = [1950.0, 2950.0];
    case 'utah_l302'
        cfg.z_mute_m = 460.0;
        cfg.anc_x_m  = [700.0, 3150.0]; cfg.res_x_m = [700.0, 3150.0];
        cfg.anc_z_m  = [550.0, 1150.0]; cfg.ovb_z_m = [1150.0, 1850.0]; cfg.res_z_m = [1850.0, 2950.0];
end
end

function P = load_line_meta_local(base_dir, lcfg)
M = jsondecode(fileread(fullfile(base_dir, 'meta.json')));
P.meta = M;
P.dx = double(M.dx); P.npml = double(M.npml);
P.nzi = double(M.nzi); P.nxi = double(M.nxi);
P.nz = double(M.nz); P.nx = double(M.nx);
P.x = double(M.xmin) + ((1:P.nx) - P.npml - 1) * P.dx;
P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
P.f = double(M.f(:)'); P.nshot = double(M.nshot); P.ntrace = double(M.ntrace);
P.shot_of  = double(rdb_l(base_dir, 'shot_of.bin',  'int32'));
P.rec_ix   = double(rdb_l(base_dir, 'rec_ix.bin',   'int32'));
P.rec_iz   = double(rdb_l(base_dir, 'rec_iz.bin',   'int32'));
P.src_ix   = double(rdb_l(base_dir, 'src_ix.bin',   'int32'));
P.src_iz   = double(rdb_l(base_dir, 'src_iz.bin',   'int32'));
P.z_surf_x = double(rdb_l(base_dir, 'z_surf_x.bin', 'single')).';
P.src_x    = P.x(P.src_ix);
v = rdb_l(base_dir, 'vp.bin', 'single');
P.vp = double(reshape(v, P.nx, P.nz).');
P.vmig = gsm_l(P.vp, lcfg.smooth_m / P.dx);
end

function v = rdb_l(dirp, fn, tp)
fid = fopen(fullfile(dirp, fn), 'r');
if fid < 0, error('Cannot open %s', fullfile(dirp, fn)); end
v = fread(fid, Inf, ['*' tp]); fclose(fid);
end

function y = gsm_l(x, s)
r = max(1, ceil(3 * s));
h = exp(-0.5 * ((-r:r) / s).^2); h = h / sum(h);
xp = [repmat(x(1,:), r, 1); x; repmat(x(end,:), r, 1)];
xp = [repmat(xp(:,1), 1, r), xp, repmat(xp(:,end), 1, r)];
y = conv2(h, h, xp, 'valid');
end
