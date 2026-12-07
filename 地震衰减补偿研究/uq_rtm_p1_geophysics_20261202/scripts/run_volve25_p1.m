function run_volve25_p1(mode, arg, nthreads, n_workers)
% P1-3 + P1-4 Volve 4-25 Hz (85 freqs, df=0.25 Hz) Full-Depth Acoustic Benchmark
%   - P1-3: True 2D Additive-Factored Eikonal Soft-DSA-Bent-v2 (soft_dip_shrinkage phi0=8deg +
%           decoupled surf_max=32deg / inc_max=85deg) head-to-head against symmetric Soft-DSA-Str
%           and legacy DSA_Str / DSA_Bent_v1 / DSA_Bent_v2 (reusing cached volve10m_FT_factored.mat).
%   - P1-4: Full alpha-weighted relative-risk Bayesian Pareto frontier on Soft-DSA-Bent-v2:
%           UQW1b (alpha=0, s70), UQWRel025 (alpha=0.25, s70), UQWSym (alpha=0.50, s70),
%           and primary candidate UQWSym20 (alpha=0.50, s20), plus symmetric Soft-DSA-Str UQWSym20.
%   - Inherits P0 fixes: exact w-weighted median tstar_anc (0% overburden clipping), symmetric
%           est_eb_v2 across all 5 geometries, wrap-free well_tie_full + *_trunc + self-lag split.
%   - Modes: 'prep_geom' | 'ac_worker' (arg=1..n_workers) | 'finalize'

if nargin < 1 || isempty(mode), mode = 'prep_geom'; end
if nargin < 2, arg = []; end
if nargin < 3 || isempty(nthreads), nthreads = 6; end
if nargin < 4 || isempty(n_workers), n_workers = 3; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);
core = uq_rtm_p1_core();
cfg  = core.default_cfg('field_obc');

fld_cache   = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
leg_scratch = 'D:\tmp_uqrtm_xmir_qrtm_v2_20261126';
p1_scratch  = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';
if ~isfolder(p1_scratch), mkdir(p1_scratch); end
geom_file = fullfile(p1_scratch, 'volve25_p1_geom.mat');

P = fld_setup();
ns = P.nshot; N = P.nz * P.nx; nf_all = numel(P.f);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin  = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
irec = sub2ind([P.nz P.nx], P.rec_iz, P.rec_ix);
isrc = sub2ind([P.nz P.nx], P.src_iz, P.src_ix);
col  = sub2ind([N ns], irec, P.shot_of);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);

wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
ovb_mask  = (Zin >= cfg.ovb_z_m(1) & Zin <= cfg.ovb_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
am = anc_mask(:); rm = wres_mask(:); om = ovb_mask(:);
ms = [0.5, 1.0, 2.0]; nm = numel(ms); m1_idx = 2; f_mid = 14.5;

%% MODE 'prep_geom': Build ALL 5 geometries (Str, SoftStr, Bent_v1, Bent_v2, SoftBent_v2) using cached F_Tf
if strcmp(mode, 'prep_geom')
    if isfile(geom_file)
        fprintf('[Volve25 P1 prep_geom] Already exists: %s\n', geom_file);
        return;
    end
    t_g = tic;
    fprintf('[Volve25 P1 prep_geom] Building 5 geometries from cached volve10m_FT_factored.mat + tfields.mat...\n');
    S1 = load(fullfile(fld_cache, 'state1.mat'), 'I');
    R0_2d = core.prep_image(sum(double(S1.I), 2), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    clear S1
    [phi_eff, c_st, phi_raw] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
    phi_soft = core.soft_dip_shrinkage(phi_raw, c_st, cfg.soft_phi0_deg);

    rx = P.x(P.rec_ix);
    xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
    xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
    src_x = P.x(P.src_ix); src_z = P.z(P.src_iz); rec_z0 = median(P.z(P.rec_iz));

    FT = load(fullfile(leg_scratch, 'volve10m_FT_factored.mat'), 'F_Tf');
    FF = load(fullfile(fld_cache, 'tfields.mat'), 'F');
    F_T = FT.F_Tf; F_ts = FF.F; clear FT FF

    [w_str,  TS_str]      = core.build_dsa_str(Xin(:), Zin(:), src_z, rec_z0, src_x, xr_lo, xr_hi, phi_eff(:),  F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
    [w_sstr, TS_sstr]     = core.build_dsa_str(Xin(:), Zin(:), src_z, rec_z0, src_x, xr_lo, xr_hi, phi_soft(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
    [w_b1,   TS_b1, ~]    = core.build_dsa_bent_v1(P.vmig, P, src_z, rec_z0, src_x, xr_lo, xr_hi, phi_eff, F_T, F_ts, cfg);
    [w_b2,   TS_b2, ~]    = core.build_dsa_bent_v2(P.vmig, P, src_z, rec_z0, src_x, xr_lo, xr_hi, phi_eff, c_st, F_T, F_ts, cfg);
    [w_sb2,  TS_sb2, db]  = core.build_dsa_bent_v2(P.vmig, P, src_z, rec_z0, src_x, xr_lo, xr_hi, phi_soft, c_st, F_T, F_ts, cfg);
    clear F_T F_ts

    glist = {'str','sstr','b1','b2','sb2'};
    Ws = struct('str',w_str,'sstr',w_sstr,'b1',w_b1,'b2',w_b2,'sb2',w_sb2);
    Ts = struct('str',TS_str,'sstr',TS_sstr,'b1',TS_b1,'b2',TS_b2,'sb2',TS_sb2);
    tanc_old = struct(); tanc_new = struct(); tres_wmed = struct(); neff_res = struct(); ovb_clip_new = struct();
    for i = 1:numel(glist)
        gn = glist{i}; wg = Ws.(gn); tg = Ts.(gn);
        tanc_old.(gn)  = median(double(tg(am,:)), 'all');
        tanc_new.(gn)  = core.weighted_median(tg(am,:), wg(am,:), cfg.w_floor);
        tres_wmed.(gn) = core.weighted_median(tg(rm,:), wg(rm,:), cfg.w_floor);
        neff_res.(gn)  = median(sum(double(wg(rm,:)),2).^2 ./ max(sum(double(wg(rm,:)).^2,2), 1e-12));
        ovb_clip_new.(gn) = mean(double(tg(om,:)) < tanc_new.(gn) & double(wg(om,:)) > 0.1, 'all') / max(mean(double(wg(om,:)) > 0.1, 'all'), 1e-12);
        fprintf('  [%4s] n_eff=%.1f | tanc: %.3f -> %.3f ms | dt*_res=%.3f ms | ovb_clip=%.4f\n', ...
            gn, neff_res.(gn), tanc_old.(gn)*1e3, tanc_new.(gn)*1e3, (tres_wmed.(gn)-tanc_new.(gn))*1e3, ovb_clip_new.(gn));
    end
    dip_meta = struct('med_phi_eff_deg', median(abs(rad2deg(phi_eff(rm)))), ...
                      'med_phi_soft_deg', median(abs(rad2deg(phi_soft(rm)))), ...
                      'med_coh', median(c_st(rm)), 'turned_pct_res', mean(db.turned(rm,:),'all')*100);
    save(geom_file, 'w_str','TS_str','w_sstr','TS_sstr','w_b1','TS_b1','w_b2','TS_b2','w_sb2','TS_sb2', ...
         'tanc_old','tanc_new','tres_wmed','neff_res','ovb_clip_new','dip_meta', '-v7.3');
    fprintf('[Volve25 P1 prep_geom] Saved %s in %.1fs\n', geom_file, toc(t_g));
    return;
end

G = load(geom_file);
glist = {'str','sstr','b1','b2','sb2'};
W_map = struct('str',G.w_str,'sstr',G.w_sstr,'b1',G.w_b1,'b2',G.w_b2,'sb2',G.w_sb2);
TS_rel_map = struct(); mu_map = struct(); max_ts_rel = 0.0;
for i = 1:numel(glist)
    gn = glist{i};
    tr = max(G.(['TS_' gn]) - single(G.tanc_new.(gn)), single(0));
    TS_rel_map.(gn) = tr;
    mu_map.(gn) = sum(W_map.(gn) .* tr, 2) ./ max(sum(W_map.(gn), 2), single(1e-12));
    max_ts_rel = max(max_ts_rel, double(max(tr(:))));
end
tanc_old = G.tanc_old; tanc_new = G.tanc_new; tres_wmed = G.tres_wmed;
neff_res = G.neff_res; ovb_clip_new = G.ovb_clip_new; dip_meta = G.dip_meta;
clear G

[EPS_b1, ~] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 1,   cfg.flip_seed);
[~, sgn_b3] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b3 = sgn_b3(:).';

%% MODE 'ac_worker': 85-Freq Full-Depth Parallel Acoustic Run for ALL 5 Geometries
if strcmp(mode, 'ac_worker')
    wid = double(arg);
    if n_workers == 3, chunks = {1:29, 30:57, 58:nf_all};
    elseif n_workers == 2, chunks = {1:43, 44:nf_all};
    else, error('Unsupported n_workers=%d', n_workers); end
    jf_list = chunks{wid}; nloc = numel(jf_list);
    out_w = fullfile(p1_scratch, sprintf('ac_worker_%dof%d.mat', wid, n_workers));
    if isfile(out_w)
        fprintf('[Volve25 P1 ac_worker %d/%d] Already exists: %s\n', wid, n_workers, out_w);
        return;
    end
    t_w = tic;
    fprintf('[Volve25 P1 ac_worker %d/%d] Starting %d freqs (5 geometries, nthreads=%d)\n', wid, n_workers, nloc, nthreads);
    I_raw = zeros(nin, nloc, 'single');
    S_out = struct();
    for i = 1:numel(glist)
        gn = glist{i};
        S_out.(['I_'   gn]) = zeros(nin, nloc, 'single');
        S_out.(['If1_' gn]) = zeros(nin, nloc, 'single');
        S_out.(['If3_' gn]) = zeros(nin, nloc, 'single');
        S_out.(['J0_'  gn]) = complex(zeros(nin, nloc, 'single'));
        S_out.(['J1_'  gn]) = complex(zeros(nin, nloc, 'single'));
        S_out.(['J2_'  gn]) = complex(zeros(nin, nloc, 'single'));
    end

    for ii = 1:nloc
        jf = jf_list(ii); f = P.f(jf); t0 = tic;
        [L,U,Pp,Qq,R] = lu(core.helm_op_visco(P.vmig, P.vmig, f, P));
        bs = zeros(N, ns); bs(sub2ind([N ns], isrc, (1:ns)')) = -P.W(jf) / P.dx^2;
        Us = core.solve_helm_shot(L,U,Pp,Qq,R, bs);
        Us = conj(single(Us(lin, :))) * single((2*pi*f)^2);
        br  = zeros(N, ns); br(col)  = P.D(:, jf);
        br1 = zeros(N, ns); br1(col) = P.D(:, jf) .* EPS_b1;
        V   = core.solve_helm_adj(L,U,Pp,Qq,R, br,  P.dx);
        V1  = core.solve_helm_adj(L,U,Pp,Qq,R, br1, P.dx);
        clear L U Pp Qq R bs br br1

        Cs  = Us .* single(V(lin, :));        clear V
        Cr1 = real(Us .* single(V1(lin, :))); clear V1 Us
        I_raw(:, ii) = sum(real(Cs), 2);

        for i = 1:numel(glist)
            gn = glist{i};
            [j0,j1,j2,f1,f3] = accum_3mom(Cs, Cr1, W_map.(gn), TS_rel_map.(gn), mu_map.(gn), sgn_b3);
            S_out.(['I_'   gn])(:,ii) = real(j0);
            S_out.(['If1_' gn])(:,ii) = f1;
            S_out.(['If3_' gn])(:,ii) = f3;
            S_out.(['J0_'  gn])(:,ii) = j0;
            S_out.(['J1_'  gn])(:,ii) = j1;
            S_out.(['J2_'  gn])(:,ii) = j2;
        end
        clear Cs Cr1
        if mod(ii, 5) == 0 || ii == 1 || ii == nloc
            fprintf('  [Volve25 P1 worker %d/%d] f=%5.2f Hz (%2d/%d): %.1fs\n', wid, n_workers, f, ii, nloc, toc(t0));
        end
    end
    S_out.jf_list = jf_list; S_out.dt_w = toc(t_w); S_out.I_raw = I_raw;
    save(out_w, '-struct', 'S_out', '-v7.3');
    fprintf('[Volve25 P1 ac_worker %d/%d] Done in %.1fs -> %s\n', wid, n_workers, S_out.dt_w, out_w);
    return;
end

%% MODE 'finalize': Merge Workers & Score ALL 23 Acoustic Methods
if strcmp(mode, 'finalize')
    t_eval = tic;
    I_raw = zeros(nin, nf_all, 'single');
    D_all = struct();
    for i = 1:numel(glist)
        gn = glist{i};
        D_all.(['I_'   gn]) = zeros(nin, nf_all, 'single');
        D_all.(['If1_' gn]) = zeros(nin, nf_all, 'single');
        D_all.(['If3_' gn]) = zeros(nin, nf_all, 'single');
        D_all.(['J0_'  gn]) = complex(zeros(nin, nf_all, 'single'));
        D_all.(['J1_'  gn]) = complex(zeros(nin, nf_all, 'single'));
        D_all.(['J2_'  gn]) = complex(zeros(nin, nf_all, 'single'));
    end
    dt_ac_workers = zeros(1, n_workers);
    for w = 1:n_workers
        S = load(fullfile(p1_scratch, sprintf('ac_worker_%dof%d.mat', w, n_workers)));
        jf = S.jf_list; dt_ac_workers(w) = S.dt_w; I_raw(:,jf) = S.I_raw;
        for i = 1:numel(glist)
            gn = glist{i};
            for pf = {'I_','If1_','If3_','J0_','J1_','J2_'}
                fn = [pf{1} gn]; D_all.(fn)(:,jf) = S.(fn);
            end
        end
        clear S
    end

    S1 = load(fullfile(fld_cache, 'state1.mat'), 'I');
    R0_cached = double(sum(S1.I, 2)); clear S1
    r0_rel_err = norm(double(sum(I_raw, 2)) - R0_cached) / max(norm(R0_cached), 1e-30);
    fprintf('[Volve25 P1 finalize] RAW_R0 exact repro vs state1.mat: rel_L2 = %.2e\n', r0_rel_err);

    % Symmetric zero-parameter est_eb_v2 & PSAE for ALL 5 geometries
    INV = struct(); W_eq = struct(); beta_psae = struct();
    for i = 1:numel(glist)
        gn = glist{i};
        iv1 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If1_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        iv3 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If3_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
        [INV.(gn), ~, ~] = core.est_eb_v2(iv1, iv3, neff_res.(gn), cfg.eb_eps_min);
        S_anc = arrayfun(@(q) rms(double(D_all.(['I_' gn])(am, q))), 1:nf_all);
        [W_eq.(gn), beta_psae.(gn), ~] = core.fit_psae(P.f, S_anc, [6.0, 22.0], f_mid);
    end

    s70 = gain_s(70); s20 = gain_s(20);
    xmax_rel = 1.05 * max_ts_rel / min(ms) + 1e-6;
    xg_rel = linspace(0, xmax_rel, 1201);

    mkeys = { ...
        'RAW_R0', 'DSA_Str_R0', 'DSA_Str_R0_Eq', 'SoftDSA_Str_R0_Eq', ...
        'DSA_Bent_v1_R0_Eq', 'DSA_Bent_v2_R0_Eq', 'SoftDSA_Bent_v2_R0', 'SoftDSA_Bent_v2_R0_Eq', ...
        'DSA_Str_UQW1b_PAnc_25', 'SoftDSA_Str_IQ70_PAnc_25', 'SoftDSA_Str_W1b_PAnc_25', ...
        'SoftDSA_Str_UQW1b_PAnc_25', 'SoftDSA_Str_UQWSym20_PAnc_25', ...
        'DSA_Bent_v1_UQW1b_PAnc_25', 'DSA_Bent_v2_UQW1b_PAnc_25', 'DSA_Bent_v2_UQWSym20_PAnc_25', ...
        'SoftDSA_Bent_v2_PH_PAnc_25', 'SoftDSA_Bent_v2_IQ70_PAnc_25', 'SoftDSA_Bent_v2_W1b_PAnc_25', ...
        'SoftDSA_Bent_v2_UQW1b_PAnc_25', 'SoftDSA_Bent_v2_UQWRel025_PAnc_25', ...
        'SoftDSA_Bent_v2_UQWSym_PAnc_25', 'SoftDSA_Bent_v2_UQWSym20_PAnc_25'};
    r0_set = {'RAW_R0','DSA_Str_R0','DSA_Str_R0_Eq','SoftDSA_Str_R0_Eq', ...
              'DSA_Bent_v1_R0_Eq','DSA_Bent_v2_R0_Eq','SoftDSA_Bent_v2_R0','SoftDSA_Bent_v2_R0_Eq'};
    Img = struct(); spec_res = struct();
    for ik = 1:numel(mkeys)
        nc = 1 + (nm - 1) * ~ismember(mkeys{ik}, r0_set);
        Img.(mkeys{ik}) = zeros(nin, nc); spec_res.(mkeys{ik}) = zeros(1, nf_all);
    end

    for jf = 1:nf_all
        f = P.f(jf);
        v_r0 = double(I_raw(:,jf));      Img.RAW_R0 = Img.RAW_R0 + v_r0; spec_res.RAW_R0(jf) = rms(v_r0(rm));
        v_s0 = double(D_all.I_str(:,jf)); Img.DSA_Str_R0 = Img.DSA_Str_R0 + v_s0; spec_res.DSA_Str_R0(jf) = rms(v_s0(rm));
        v_sb0= double(D_all.I_sb2(:,jf)); Img.SoftDSA_Bent_v2_R0 = Img.SoftDSA_Bent_v2_R0 + v_sb0; spec_res.SoftDSA_Bent_v2_R0(jf) = rms(v_sb0(rm));

        r0_eq_pairs = {{'DSA_Str_R0_Eq','str'}, {'SoftDSA_Str_R0_Eq','sstr'}, {'DSA_Bent_v1_R0_Eq','b1'}, ...
                       {'DSA_Bent_v2_R0_Eq','b2'}, {'SoftDSA_Bent_v2_R0_Eq','sb2'}};
        for ip = 1:numel(r0_eq_pairs)
            kn = r0_eq_pairs{ip}{1}; gn = r0_eq_pairs{ip}{2};
            ve = W_eq.(gn)(jf) * double(D_all.(['I_' gn])(:,jf));
            Img.(kn) = Img.(kn) + ve; spec_res.(kn)(jf) = rms(ve(rm));
        end

        % Helper to accumulate any 3-moment operator
        acc_op = @(gn, sig_v, alp_v, sf_v, iv_override) ...
            W_eq.(gn)(jf) * double(core.eval_3moment_rel(D_all.(['J0_' gn])(:,jf), D_all.(['J1_' gn])(:,jf), ...
                D_all.(['J2_' gn])(:,jf), mu_map.(gn), iv_override, f, ms, sig_v, alp_v, 25.0, xg_rel, sf_v));

        z_iv = zeros(nin, 1, 'single');
        ph_iv = Inf; % exact phase-only limit H = P0

        op_specs = { ...
            {'DSA_Str_UQW1b_PAnc_25',           'str',  cfg.sig, 0.00, s70, INV.str(:,jf)}, ...
            {'SoftDSA_Str_IQ70_PAnc_25',        'sstr', 0.0,     0.00, s70, z_iv}, ...
            {'SoftDSA_Str_W1b_PAnc_25',         'sstr', 0.0,     0.00, s70, INV.sstr(:,jf)}, ...
            {'SoftDSA_Str_UQW1b_PAnc_25',       'sstr', cfg.sig, 0.00, s70, INV.sstr(:,jf)}, ...
            {'SoftDSA_Str_UQWSym20_PAnc_25',    'sstr', cfg.sig, 0.50, s20, INV.sstr(:,jf)}, ...
            {'DSA_Bent_v1_UQW1b_PAnc_25',       'b1',   cfg.sig, 0.00, s70, INV.b1(:,jf)}, ...
            {'DSA_Bent_v2_UQW1b_PAnc_25',       'b2',   cfg.sig, 0.00, s70, INV.b2(:,jf)}, ...
            {'DSA_Bent_v2_UQWSym20_PAnc_25',    'b2',   cfg.sig, 0.50, s20, INV.b2(:,jf)}, ...
            {'SoftDSA_Bent_v2_PH_PAnc_25',      'sb2',  0.0,     0.00, s70, ph_iv}, ...
            {'SoftDSA_Bent_v2_IQ70_PAnc_25',    'sb2',  0.0,     0.00, s70, z_iv}, ...
            {'SoftDSA_Bent_v2_W1b_PAnc_25',     'sb2',  0.0,     0.00, s70, INV.sb2(:,jf)}, ...
            {'SoftDSA_Bent_v2_UQW1b_PAnc_25',   'sb2',  cfg.sig, 0.00, s70, INV.sb2(:,jf)}, ...
            {'SoftDSA_Bent_v2_UQWRel025_PAnc_25','sb2', cfg.sig, 0.25, s70, INV.sb2(:,jf)}, ...
            {'SoftDSA_Bent_v2_UQWSym_PAnc_25',  'sb2',  cfg.sig, 0.50, s70, INV.sb2(:,jf)}, ...
            {'SoftDSA_Bent_v2_UQWSym20_PAnc_25','sb2',  cfg.sig, 0.50, s20, INV.sb2(:,jf)}};
        for io = 1:numel(op_specs)
            sp = op_specs{io}; kn = sp{1};
            im_f = acc_op(sp{2}, sp{3}, sp{4}, sp{5}, sp{6});
            Img.(kn) = Img.(kn) + im_f;
            spec_res.(kn)(jf) = rms(im_f(rm, m1_idx));
        end
    end

    w5  = core.load_well(fullfile(fld_cache, 'well_F-5.bin'),  z_in, x_in);
    w14 = core.load_well(fullfile(fld_cache, 'well_F-14.bin'), z_in, x_in);
    R0_img = core.prep_image(Img.RAW_R0, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    iz_res = find(z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
    ix_res = find(x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
    iz_ovb = find(z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
    [bw_r0, ~] = core.res_band(R0_img(iz_res, ix_res), P.dx, 256);
    rb5_r0  = core.bp_z(w5.rw,  w5.dzw,  bw_r0(1), bw_r0(2));
    rb5_br  = core.bp_z(w5.rw,  w5.dzw,  bw_r0(1), 16.0);
    rb14_r0 = core.bp_z(w14.rw, w14.dzw, bw_r0(1), bw_r0(2));

    fm_sl = (P.f >= 6.0 & P.f <= 23.0);
    fb_hf = (P.f >= 18.0 & P.f <= 24.0);
    sb_eq = spec_res.SoftDSA_Bent_v2_R0_Eq;

    tanc_meta = struct('tanc_old_ms', scale_fields(tanc_old, 1e3), 'tanc_new_wmed_ms', scale_fields(tanc_new, 1e3), ...
                       'tres_wmed_ms', scale_fields(tres_wmed, 1e3), 'ovb_clip_new', ovb_clip_new);
    out = struct( ...
        'dataset', 'volve_4_25hz_p1_fulldepth', 'f', P.f, 'm', ms, 'r0_repro_rel_l2', r0_rel_err, ...
        'bw_r0_cyckm', bw_r0, 'dip_meta', dip_meta, 'n_eff', neff_res, 'psae', beta_psae, ...
        'tstar_anc_p1', tanc_meta, 'compute_cost', struct('acoustic_LU_total', nf_all, 'dt_ac_workers_s', dt_ac_workers, 'dt_eval_s', 0), ...
        'methods', struct(), 'spec_res', spec_res, 'res_slope', struct(), 'G_HF_18_24', struct());

    fprintf('\n=== Volve 4-25 Hz P1 Full-Depth Results (23 Methods) ===\n');
    for ik = 1:numel(mkeys)
        key = mkeys{ik};
        st_m = score_v25(Img.(key), core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb);
        out.methods.(key) = st_m;
        p_sl = polyfit(P.f(fm_sl), log(max(spec_res.(key)(fm_sl), 1e-30)), 1);
        out.res_slope.(key) = p_sl(1);
        ghf = median(spec_res.(key)(fb_hf) ./ max(sb_eq(fb_hf), 1e-30));
        out.G_HF_18_24.(key) = ghf;
        c_m1 = min(m1_idx, numel(st_m.F5_R0band));
        fprintf('  %-34s | F5(30)=%.4f(tr=%.4f) F5(80)=%.4f | L0=%+.3f(%+.0fm) | F14(80/tr)=%+.3f/%+.3f | Sm=%.1f%% | sl=%+.4f | G=%.2fx\n', ...
            key, st_m.F5_R0band_mean, st_m.F5_R0band_trunc_mean, st_m.F5_Lag80_mean, st_m.F5_ZeroLag(c_m1), st_m.F5_BestLag_m(c_m1), ...
            st_m.F14_Lag80_mean, st_m.F14_Lag80_trunc_mean, st_m.Smile_Frac(c_m1)*100, p_sl(1), ghf);
    end
    out.compute_cost.dt_eval_s = toc(t_eval);
    fn_out = fullfile(res_dir, 'volve25_p1_fulldepth.json');
    fid = fopen(fn_out, 'w', 'n', 'UTF-8'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
    fprintf('Saved %s (eval %.1fs)\n', fn_out, out.compute_cost.dt_eval_s);
end
end

function s = scale_fields(st, fac)
f = fieldnames(st); s = struct();
for i = 1:numel(f), s.(f{i}) = st.(f{i}) * fac; end
end

function [J0, J1, J2, If1, If3] = accum_3mom(Cs, Cr1, w, ts_rel, mu_tr, sgn_b3)
[nin, ns] = size(Cs);
J0 = complex(zeros(nin, 1, 'single')); J1 = J0; J2 = J0;
If1 = zeros(nin, 1, 'single'); If3 = If1; s3 = single(sgn_b3);
for c = 1:ceil(ns/31)
    sh = (c-1)*31+1 : min(c*31, ns);
    wc = w(:, sh) .* Cs(:, sh);
    d  = ts_rel(:, sh) - mu_tr;
    J0 = J0 + sum(wc, 2); J1 = J1 + sum(d .* wc, 2); J2 = J2 + sum((d .* d) .* wc, 2);
    If1 = If1 + sum(w(:, sh) .* Cr1(:, sh), 2);
    If3 = If3 + sum(real(wc) .* s3(sh), 2);
end
end

function st = score_v25(M, core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb)
nc = size(M, 2);
f5_r0=zeros(1,nc); f5_l0=f5_r0; f5_lag=f5_r0; f5_r0_tr=f5_r0; f5_br=f5_r0;
f5_80=f5_r0; f5_lag80=f5_r0; f5_80_tr=f5_r0; f5_up=f5_r0; f5_lo=f5_r0;
f14_r0=f5_r0; f14_l0=f5_r0; f14_lag=f5_r0; f14_80=f5_r0; f14_lag80=f5_r0; f14_80_tr=f5_r0;
cen=f5_r0; smf=f5_r0;
for c = 1:nc
    A = core.prep_image(M(:, c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5_r0(c), f5_lag(c), f5_l0(c), tr5_30, trc5_30] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
    f5_r0_tr(c) = trc5_30.best_cc;
    [f5_up(c), f5_lo(c)] = core.well_tie_split(tr5_30, w5, rb5_r0, 2820.0);
    [f5_80(c), f5_lag80(c), ~, ~, trc5_80] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
    f5_80_tr(c) = trc5_80.best_cc;
    [f5_br(c), ~, ~, ~, ~] = core.well_tie_full(A, w5, rb5_br, P.dx, bw_r0(1), 16.0, 20.0, 30.0);
    [f14_r0(c), f14_lag(c), f14_l0(c), ~, ~] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
    [f14_80(c), f14_lag80(c), ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
    f14_80_tr(c) = trc14_80.best_cc;
    [~, cen(c)] = core.res_band(A(iz_res, ix_res), P.dx, 256);
    smf(c) = core.steep_smile_frac(A(iz_ovb, ix_res), P.dx, 25.0, 3.0, 25.0);
end
st = struct('F5_R0band', f5_r0, 'F5_R0band_mean', mean(f5_r0), 'F5_R0band_trunc', f5_r0_tr, 'F5_R0band_trunc_mean', mean(f5_r0_tr), ...
    'F5_Broad', f5_br, 'F5_Broad_mean', mean(f5_br), 'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
    'F5_Lag80', f5_80, 'F5_Lag80_mean', mean(f5_80), 'F5_BestLag80_m', f5_lag80, 'F5_Lag80_trunc_mean', mean(f5_80_tr), ...
    'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
    'F14_R0band', f14_r0, 'F14_R0band_mean', mean(f14_r0), 'F14_ZeroLag', f14_l0, 'F14_BestLag_m', f14_lag, ...
    'F14_Lag80', f14_80, 'F14_Lag80_mean', mean(f14_80), 'F14_Lag80_trunc_mean', mean(f14_80_tr), ...
    'Res_Cen', cen, 'Smile_Frac', smf);
end
