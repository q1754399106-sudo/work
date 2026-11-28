function run_volve25_xmir_qrtm_v2(mode, arg, nthreads)
% WP4 (Round 2): Volve 4-25 Hz Real OBC Full-Band (85 freqs, df=0.25 Hz, ZERO Aliasing) 25-Method Showdown
%
% Upgrades over Round 1:
%   1) Evaluates Legacy Str, Round-1 Bent_v1 (reproducing the Chalk over-pruning bug),
%      Upgraded Bent_v2 (factored eikonal + valid-weighted X_tab + surf_max=32 deg / inc_max=85 deg +
%      coherence dip cone + est_eb_v2), AND DSA_Bent_v2_UQW1b_AbsPhase (testing F-14 phase hypothesis).
%   2) Genuine 100% Wave-Equation True Viscoacoustic Q-RTM solving BOTH A_comp (255 LUs) AND A_disp (255 LUs)
%      across m in {0.5, 1.0, 2.0} (ZERO acoustic ray-phase fallback cph_sh!), including literature-standard
%      15 dB & 20 dB Wang/Sun-Zhu Reg, ZhuLP, DispOnly, Unreg, and est_eb_v2 DSA_WE_QRTM_W1b.
%   3) Reports BOTH +-30 m & +-80 m well-tie windows AND F5_upper (<2820m Chalk) / F5_lower (>=2820m Res) split.
%   4) Zero-disk-bloat 3-moment (J0, J1, J2) acoustic streaming + parallel multi-worker modes:
%      mode = 'all' | 'geom' | 'ac_worker' (arg=1..3) | 'ac_merge' | 'we_worker' (arg=1..3 for m) | 'finalize'

if nargin < 1 || isempty(mode), mode = 'all'; end
if nargin < 2, arg = []; end
if nargin < 3 || isempty(nthreads), nthreads = 10; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
core = uq_rtm_xmir_qrtm_v2_core();
cfg  = core.default_cfg('field_obc');

fld_cache   = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
scratch_dir = 'D:\tmp_uqrtm_xmir_qrtm_v2_20261126';
v2_dir      = fullfile(scratch_dir, 'volve25_v2');
if ~isfolder(v2_dir), mkdir(v2_dir); end

if strcmp(mode, 'all')
    run_volve25_xmir_qrtm_v2('geom', [], nthreads);
    for w = 1:3, run_volve25_xmir_qrtm_v2('ac_worker', w, nthreads); end
    run_volve25_xmir_qrtm_v2('ac_merge', [], nthreads);
    for im = 1:3, run_volve25_xmir_qrtm_v2('we_worker', im, nthreads); end
    run_volve25_xmir_qrtm_v2('finalize', [], nthreads);
    return;
end

P = fld_setup();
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

geom_file = fullfile(scratch_dir, 'volve25_v2_geom.mat');
ms = [0.5, 1.0, 2.0]; nm = numel(ms); m1_idx = 2; f_mid = 14.5;

%% ========================================================================
%  MODE 'geom': Factored Eikonal + Str / Bent_v1 / Bent_v2 Geometry
%  ========================================================================
if strcmp(mode, 'geom')
    if isfile(geom_file)
        fprintf('[WP4-v2 geom] Reusing existing %s\n', geom_file);
        return;
    end
    ft_cache = fullfile(scratch_dir, 'volve10m_FT_factored.mat');
    if isfile(ft_cache)
        S_ft = load(ft_cache, 'F_Tf'); F_Tf = S_ft.F_Tf; clear S_ft
    else
        t_eik = tic; s_f = 1.0 ./ P.vmig;
        F_Tf = zeros(P.nz, P.nx, ns, 'single');
        for k = 1:ns, F_Tf(:,:,k) = single(core.eikonal_factored(s_f, P.dx, P.src_iz(k), P.src_ix(k), 6)); end
        fprintf('[WP4-v2 geom] 124-shot factored F_T computed in %.1fs\n', toc(t_eik));
        save(ft_cache, 'F_Tf', '-v7.3');
    end
    S1 = load(fullfile(fld_cache, 'state1.mat'), 'I');
    R0_2d = core.prep_image(double(sum(S1.I, 2)), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m); clear S1
    [phi_f, c_st_f] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
    TF = load(fullfile(fld_cache, 'tfields.mat'), 'F');
    rx = P.x(P.rec_ix);
    xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
    xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
    [w_str, TS_str, xm_str] = core.build_dsa_str(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_f(:), TF.F, Zi(:), Xi(:), P.nz, P.nx, cfg);
    [w_b1,  TS_b1,  ~]      = core.build_dsa_bent_v1(P.vmig, P, P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_f, F_Tf, TF.F, cfg);
    [w_b2,  TS_b2,  db2]    = core.build_dsa_bent_v2(P.vmig, P, P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_f, c_st_f, F_Tf, TF.F, cfg);
    clear F_Tf TF
    res_mat = repmat(rm, 1, ns); act2 = res_mat & ((w_str>0.1)|(w_b2>0.1)) & (~db2.turned);
    t1c = struct('res_med_dxmir_m', median(abs(double(db2.xmir(act2))-double(xm_str(act2)))), ...
                 'res_p90_dxmir_m', prctile(abs(double(db2.xmir(act2))-double(xm_str(act2))), 90), ...
                 'res_gate_flip_pct', mean((w_str(res_mat)>0.5)~=(w_b2(res_mat)>0.5))*100);
    save(geom_file, 'w_str', 'TS_str', 'w_b1', 'TS_b1', 'w_b2', 'TS_b2', 't1c', '-v7.3');
    fprintf('[WP4-v2 geom] Saved %s\n', geom_file);
    return;
end

G = load(geom_file);
w_str = G.w_str; TS_str = G.TS_str;
w_b1  = G.w_b1;  TS_b1  = G.TS_b1;
w_b2  = G.w_b2;  TS_b2  = G.TS_b2;
xmir_stats = G.t1c;
clear G

tstar_anc_str = median(double(TS_str(am, :)), 'all');
tstar_anc_b1  = median(double(TS_b1(am, :)),  'all');
tstar_anc_b2  = median(double(TS_b2(am, :)),  'all');
TS_str_rel = max(TS_str - single(tstar_anc_str), single(0));
TS_b1_rel  = max(TS_b1  - single(tstar_anc_b1),  single(0));
TS_b2_rel  = max(TS_b2  - single(tstar_anc_b2),  single(0));

[EPS_b1, ~] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 1,   cfg.flip_seed);
[~, sgn_b3] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b3 = sgn_b3(:).';

% Precompute aperture-weighted mean relative t* for exact 3-moment Taylor expansion (J0, J1, J2)
mu_str = sum(w_str .* TS_str_rel, 2) ./ max(sum(w_str, 2), single(1e-12));
mu_b1  = sum(w_b1  .* TS_b1_rel,  2) ./ max(sum(w_b1,  2), single(1e-12));
mu_b2  = sum(w_b2  .* TS_b2_rel,  2) ./ max(sum(w_b2,  2), single(1e-12));
mu_b2_abs = sum(w_b2 .* TS_b2, 2) ./ max(sum(w_b2, 2), single(1e-12));

%% ========================================================================
%  MODE 'ac_worker': Parallel Acoustic 3-Moment Streaming (arg = 1, 2, or 3)
%  ========================================================================
if strcmp(mode, 'ac_worker')
    wid = double(arg);
    chunks = {1:29, 30:57, 58:nf_all};
    jf_list = chunks{wid}; nloc = numel(jf_list);
    out_w = fullfile(v2_dir, sprintf('ac_worker_%d.mat', wid));
    if isfile(out_w)
        fprintf('[WP4-v2 ac_worker %d] Already exists: %s\n', wid, out_w);
        return;
    end
    t_w = tic;
    I_raw = zeros(nin, nloc, 'single');
    I_str = I_raw; If1_str = I_raw; If3_str = I_raw;
    I_b1  = I_raw; If1_b1  = I_raw; If3_b1  = I_raw;
    I_b2  = I_raw; If1_b2  = I_raw; If3_b2  = I_raw;
    J0_str = complex(zeros(nin, nloc, 'single')); J1_str = J0_str; J2_str = J0_str;
    J0_b1  = complex(zeros(nin, nloc, 'single')); J1_b1  = J0_b1;  J2_b1  = J0_b1;
    J0_b2  = complex(zeros(nin, nloc, 'single')); J1_b2  = J0_b2;  J2_b2  = J0_b2;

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

        Cs  = Us .* single(V(lin, :));  clear V
        Cr1 = real(Us .* single(V1(lin, :))); clear V1 Us

        I_raw(:, ii) = sum(real(Cs), 2);
        % Exact 3-moment (J0, J1, J2) + B=1/B=300 flip accumulation per aperture (chunked for low RAM!)
        [j0s,j1s,j2s,f1s,f3s] = accum_3mom(Cs, Cr1, w_str, TS_str_rel, mu_str, sgn_b3);
        [j01,j11,j21,f11,f31] = accum_3mom(Cs, Cr1, w_b1,  TS_b1_rel,  mu_b1,  sgn_b3);
        [j02,j12,j22,f12,f32] = accum_3mom(Cs, Cr1, w_b2,  TS_b2_rel,  mu_b2,  sgn_b3);
        clear Cs Cr1

        I_str(:,ii)=real(j0s); If1_str(:,ii)=f1s; If3_str(:,ii)=f3s; J0_str(:,ii)=j0s; J1_str(:,ii)=j1s; J2_str(:,ii)=j2s;
        I_b1(:,ii) =real(j01); If1_b1(:,ii) =f11; If3_b1(:,ii) =f31; J0_b1(:,ii) =j01; J1_b1(:,ii) =j11; J2_b1(:,ii) =j21;
        I_b2(:,ii) =real(j02); If1_b2(:,ii) =f12; If3_b2(:,ii) =f32; J0_b2(:,ii) =j02; J1_b2(:,ii) =j12; J2_b2(:,ii) =j22;

        if mod(ii, 5) == 0 || ii == 1 || ii == nloc
            fprintf('  [ac_worker %d] f=%5.2f Hz (%2d/%d): %.1fs\n', wid, f, ii, nloc, toc(t0));
        end
    end
    dt_w = toc(t_w);
    save(out_w, 'jf_list', 'dt_w', 'I_raw', ...
        'I_str','If1_str','If3_str','J0_str','J1_str','J2_str', ...
        'I_b1','If1_b1','If3_b1','J0_b1','J1_b1','J2_b1', ...
        'I_b2','If1_b2','If3_b2','J0_b2','J1_b2','J2_b2', '-v7.3');
    fprintf('[WP4-v2 ac_worker %d] Done in %.1fs -> %s\n', wid, dt_w, out_w);
    return;
end

%% ========================================================================
%  MODE 'ac_merge': Merge 3 Workers -> Compute est_eb_v2 + All 14 Acoustic Methods
%  ========================================================================
if strcmp(mode, 'ac_merge')
    t_m = tic;
    I_raw = zeros(nin, nf_all, 'single');
    I_str = I_raw; If1_str = I_raw; If3_str = I_raw;
    I_b1  = I_raw; If1_b1  = I_raw; If3_b1  = I_raw;
    I_b2  = I_raw; If1_b2  = I_raw; If3_b2  = I_raw;
    J0_str = complex(zeros(nin, nf_all, 'single')); J1_str = J0_str; J2_str = J0_str;
    J0_b1  = complex(zeros(nin, nf_all, 'single')); J1_b1  = J0_b1;  J2_b1  = J0_b1;
    J0_b2  = complex(zeros(nin, nf_all, 'single')); J1_b2  = J0_b2;  J2_b2  = J0_b2;
    dt_ac_workers = zeros(1, 3);
    for w = 1:3
        S = load(fullfile(v2_dir, sprintf('ac_worker_%d.mat', w)));
        jf = S.jf_list; dt_ac_workers(w) = S.dt_w;
        I_raw(:,jf) = S.I_raw;
        I_str(:,jf)=S.I_str; If1_str(:,jf)=S.If1_str; If3_str(:,jf)=S.If3_str; J0_str(:,jf)=S.J0_str; J1_str(:,jf)=S.J1_str; J2_str(:,jf)=S.J2_str;
        I_b1(:,jf) =S.I_b1;  If1_b1(:,jf) =S.If1_b1;  If3_b1(:,jf) =S.If3_b1;  J0_b1(:,jf) =S.J0_b1;  J1_b1(:,jf) =S.J1_b1;  J2_b1(:,jf) =S.J2_b1;
        I_b2(:,jf) =S.I_b2;  If1_b2(:,jf) =S.If1_b2;  If3_b2(:,jf) =S.If3_b2;  J0_b2(:,jf) =S.J0_b2;  J1_b2(:,jf) =S.J1_b2;  J2_b2(:,jf) =S.J2_b2;
        clear S
    end

    S1 = load(fullfile(fld_cache, 'state1.mat'), 'I');
    R0_cached = double(sum(S1.I, 2)); clear S1
    r0_rel_err = norm(double(sum(I_raw, 2)) - R0_cached) / max(norm(R0_cached), 1e-30);
    fprintf('[WP4-v2 ac_merge] Exact RAW_R0 repro vs state1.mat: rel L2 = %.2e\n', r0_rel_err);

    % Effective fold n_eff in reservoir window for exact 1/n_eff est_eb_v2 debiasing!
    neff_fn = @(W) median(sum(double(W(rm,:)),2).^2 ./ max(sum(double(W(rm,:)).^2,2), 1e-12));
    neff_str = neff_fn(w_str); neff_b1 = neff_fn(w_b1); neff_b2 = neff_fn(w_b2);
    fprintf('  Volve Res effective fold n_eff: Str=%.1f | Bent_v1=%.1f | Bent_v2=%.1f\n', neff_str, neff_b1, neff_b2);

    iv1_str = core.band_inv_snr(I_str, If1_str, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv3_str = core.band_inv_snr(I_str, If3_str, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [INV_str, ~, ~] = core.est_eb_v2(iv1_str, iv3_str, neff_str, cfg.eb_eps_min);

    iv1_b1 = core.band_inv_snr(I_b1, If1_b1, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv3_b1 = core.band_inv_snr(I_b1, If3_b1, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [INV_b1, ~, ~] = core.est_eb_v2(iv1_b1, iv3_b1, neff_b1, cfg.eb_eps_min);

    iv1_b2 = core.band_inv_snr(I_b2, If1_b2, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv3_b2 = core.band_inv_snr(I_b2, If3_b2, P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [INV_b2, ~, ~] = core.est_eb_v2(iv1_b2, iv3_b2, neff_b2, cfg.eb_eps_min);

    S_anc_str = arrayfun(@(q) rms(double(I_str(am, q))), 1:nf_all);
    S_anc_b1  = arrayfun(@(q) rms(double(I_b1(am,  q))), 1:nf_all);
    S_anc_b2  = arrayfun(@(q) rms(double(I_b2(am,  q))), 1:nf_all);
    [W_eq_str, beta_str, ~] = core.fit_psae(P.f, S_anc_str, [6.0, 22.0], f_mid);
    [W_eq_b1,  beta_b1,  ~] = core.fit_psae(P.f, S_anc_b1,  [6.0, 22.0], f_mid);
    [W_eq_b2,  beta_b2,  ~] = core.fit_psae(P.f, S_anc_b2,  [6.0, 22.0], f_mid);
    fprintf('  Acoustic PSAE [6-22 Hz]: Str=%.5f | Bent_v1=%.5f | Bent_v2=%.5f /Hz\n', beta_str, beta_b1, beta_b2);

    % Evaluate ALL 14 Acoustic Methods via exact 3-moment Taylor expansion (J0, J1, J2)!
    s70 = gain_s(70);
    xmax_rel = 1.05 * double(max([max(TS_str_rel(:)), max(TS_b1_rel(:)), max(TS_b2_rel(:))])) / min(ms) + 1e-6;
    xg_rel = linspace(0, xmax_rel, 1201);

    ac_keys = {'RAW_R0', 'DSA_Str_R0', 'DSA_Str_R0_Eq', 'DSA_Bent_v1_R0', 'DSA_Bent_v1_R0_Eq', ...
               'DSA_Bent_v2_R0', 'DSA_Bent_v2_R0_Eq', ...
               'DSA_Str_PH_PAnc_25', 'DSA_Str_IQ70_PAnc_25', 'DSA_Str_UQW1b_PAnc_25', ...
               'DSA_Bent_v1_UQW1b_PAnc_25', ...
               'DSA_Bent_v2_PH_PAnc_25', 'DSA_Bent_v2_W1b_PAnc_25', 'DSA_Bent_v2_UQW1b_PAnc_25', ...
               'DSA_Bent_v2_UQW1b_AbsPhase'};
    r0_set = {'RAW_R0','DSA_Str_R0','DSA_Str_R0_Eq','DSA_Bent_v1_R0','DSA_Bent_v1_R0_Eq','DSA_Bent_v2_R0','DSA_Bent_v2_R0_Eq'};
    Img_ac = struct(); spec_ac = struct();
    for ik = 1:numel(ac_keys)
        nc = 1 + (nm - 1) * ~ismember(ac_keys{ik}, r0_set);
        Img_ac.(ac_keys{ik}) = zeros(nin, nc); spec_ac.(ac_keys{ik}) = zeros(1, nf_all);
    end

    dt_abs_b2 = double(mu_b2_abs - mu_b2); % exact overburden anchor t* per pixel (equals tstar_anc_b2 in reservoir!)
    for jf = 1:nf_all
        f = P.f(jf);
        ws = W_eq_str(jf); w1 = W_eq_b1(jf); w2 = W_eq_b2(jf);
        T0 = uq_tab(f, xg_rel, 0, 25.0); T1 = uq_tab(f, xg_rel, cfg.sig, 25.0);
        k_disp = 2.0 * f * log(max(f, 1e-6) / 25.0);

        v_r0 = double(I_raw(:,jf)); Img_ac.RAW_R0 = Img_ac.RAW_R0 + v_r0; spec_ac.RAW_R0(jf) = rms(v_r0(rm));
        v_s0 = double(I_str(:,jf)); Img_ac.DSA_Str_R0 = Img_ac.DSA_Str_R0 + v_s0; spec_ac.DSA_Str_R0(jf) = rms(v_s0(rm));
        v_se = ws*v_s0; Img_ac.DSA_Str_R0_Eq = Img_ac.DSA_Str_R0_Eq + v_se; spec_ac.DSA_Str_R0_Eq(jf) = rms(v_se(rm));
        v_10 = double(I_b1(:,jf)); Img_ac.DSA_Bent_v1_R0 = Img_ac.DSA_Bent_v1_R0 + v_10; spec_ac.DSA_Bent_v1_R0(jf) = rms(v_10(rm));
        v_1e = w1*v_10; Img_ac.DSA_Bent_v1_R0_Eq = Img_ac.DSA_Bent_v1_R0_Eq + v_1e; spec_ac.DSA_Bent_v1_R0_Eq(jf) = rms(v_1e(rm));
        v_20 = double(I_b2(:,jf)); Img_ac.DSA_Bent_v2_R0 = Img_ac.DSA_Bent_v2_R0 + v_20; spec_ac.DSA_Bent_v2_R0(jf) = rms(v_20(rm));
        v_2e = w2*v_20; Img_ac.DSA_Bent_v2_R0_Eq = Img_ac.DSA_Bent_v2_R0_Eq + v_2e; spec_ac.DSA_Bent_v2_R0_Eq(jf) = rms(v_2e(rm));

        % Str methods
        [sph, siq, ~, suq] = eval_3mom_set(J0_str(:,jf), J1_str(:,jf), J2_str(:,jf), mu_str, INV_str(:,jf), T0, T1, xg_rel, ms, s70, ws);
        Img_ac.DSA_Str_PH_PAnc_25    = Img_ac.DSA_Str_PH_PAnc_25    + sph; spec_ac.DSA_Str_PH_PAnc_25(jf)    = rms(sph(rm, m1_idx));
        Img_ac.DSA_Str_IQ70_PAnc_25  = Img_ac.DSA_Str_IQ70_PAnc_25  + siq; spec_ac.DSA_Str_IQ70_PAnc_25(jf)  = rms(siq(rm, m1_idx));
        Img_ac.DSA_Str_UQW1b_PAnc_25 = Img_ac.DSA_Str_UQW1b_PAnc_25 + suq; spec_ac.DSA_Str_UQW1b_PAnc_25(jf) = rms(suq(rm, m1_idx));

        % Bent_v1 reference
        [~, ~, ~, b1uq] = eval_3mom_set(J0_b1(:,jf), J1_b1(:,jf), J2_b1(:,jf), mu_b1, INV_b1(:,jf), T0, T1, xg_rel, ms, s70, w1);
        Img_ac.DSA_Bent_v1_UQW1b_PAnc_25 = Img_ac.DSA_Bent_v1_UQW1b_PAnc_25 + b1uq; spec_ac.DSA_Bent_v1_UQW1b_PAnc_25(jf) = rms(b1uq(rm, m1_idx));

        % Bent_v2 proposed + AbsPhase diagnostic!
        [b2ph, ~, b2w1, b2uq, b2uq_c] = eval_3mom_set(J0_b2(:,jf), J1_b2(:,jf), J2_b2(:,jf), mu_b2, INV_b2(:,jf), T0, T1, xg_rel, ms, s70, w2);
        Img_ac.DSA_Bent_v2_PH_PAnc_25    = Img_ac.DSA_Bent_v2_PH_PAnc_25    + b2ph; spec_ac.DSA_Bent_v2_PH_PAnc_25(jf)    = rms(b2ph(rm, m1_idx));
        Img_ac.DSA_Bent_v2_W1b_PAnc_25   = Img_ac.DSA_Bent_v2_W1b_PAnc_25   + b2w1; spec_ac.DSA_Bent_v2_W1b_PAnc_25(jf)   = rms(b2w1(rm, m1_idx));
        Img_ac.DSA_Bent_v2_UQW1b_PAnc_25 = Img_ac.DSA_Bent_v2_UQW1b_PAnc_25 + b2uq; spec_ac.DSA_Bent_v2_UQW1b_PAnc_25(jf) = rms(b2uq(rm, m1_idx));
        b2_abs = zeros(nin, nm);
        for im = 1:nm
            rot = exp(-1i * k_disp * dt_abs_b2 / ms(im));
            b2_abs(:, im) = real(b2uq_c(:, im) .* rot);
        end
        Img_ac.DSA_Bent_v2_UQW1b_AbsPhase = Img_ac.DSA_Bent_v2_UQW1b_AbsPhase + b2_abs;
        spec_ac.DSA_Bent_v2_UQW1b_AbsPhase(jf) = rms(b2_abs(rm, m1_idx));
    end

    dt_merge = toc(t_m);
    save(fullfile(v2_dir, 'ac_merged.mat'), 'Img_ac', 'spec_ac', 'INV_b2', 'S_anc_b2', 'W_eq_b2', ...
         'beta_str', 'beta_b1', 'beta_b2', 'r0_rel_err', 'neff_str', 'neff_b1', 'neff_b2', ...
         'dt_ac_workers', 'dt_merge', '-v7.3');
    fprintf('[WP4-v2 ac_merge] Evaluated 15 acoustic methods in %.1fs -> ac_merged.mat\n', dt_merge);
    return;
end

%% ========================================================================
%  MODE 'we_worker': Genuine A_comp + Genuine A_disp for ONE m (arg = 1, 2, or 3)
%  ========================================================================
if strcmp(mode, 'we_worker')
    im = double(arg); mv = ms(im); Q_est = mv * P.Qm;
    out_we = fullfile(v2_dir, sprintf('we_m_%03d.mat', round(mv*100)));
    if isfile(out_we)
        fprintf('[WP4-v2 we_worker m=%.2f] Already exists: %s\n', mv, out_we);
        return;
    end
    A_m = load(fullfile(v2_dir, 'ac_merged.mat'), 'INV_b2', 'S_anc_b2', 'W_eq_b2');
    INV_b2 = A_m.INV_b2; S_anc_b2 = A_m.S_anc_b2; W_eq_b2 = A_m.W_eq_b2; clear A_m

    w_lp_v = core.cos_taper(23.0 - P.f, 0.0, 7.0);
    s70 = single(gain_s(70)); s20 = single(gain_s(20)); s15 = single(gain_s(15));
    m_ckpt_dir = fullfile(v2_dir, sprintf('ckpt_m_%03d', round(mv*100)));
    if ~isfolder(m_ckpt_dir), mkdir(m_ckpt_dir); end

    t_we = tic;
    I_disp_raw = zeros(nin, nf_all, 'single'); I_disp_dsa = I_disp_raw;
    I_unr_raw  = I_disp_raw; I_unr_rel = I_disp_raw; I_unr_dsa = I_disp_raw;
    I_zhu_raw  = I_disp_raw;
    I_r20_raw  = I_disp_raw; I_r20_dsa = I_disp_raw;
    I_r15_raw  = I_disp_raw; I_r15_dsa = I_disp_raw;
    I_w1b_dsa  = I_disp_raw;

    for jf = 1:nf_all
        f = P.f(jf);
        ck = fullfile(m_ckpt_dir, sprintf('f_%03d.mat', jf));
        if isfile(ck)
            D = load(ck);
            I_disp_raw(:,jf)=D.disp_raw; I_disp_dsa(:,jf)=D.disp_dsa;
            I_unr_raw(:,jf)=D.unr_raw;   I_unr_rel(:,jf)=D.unr_rel; I_unr_dsa(:,jf)=D.unr_dsa;
            I_zhu_raw(:,jf)=D.zhu_raw;
            I_r20_raw(:,jf)=D.r20_raw;   I_r20_dsa(:,jf)=D.r20_dsa;
            I_r15_raw(:,jf)=D.r15_raw;   I_r15_dsa(:,jf)=D.r15_dsa;
            I_w1b_dsa(:,jf)=D.w1b_dsa;
            continue;
        end
        t0 = tic;
        bs = zeros(N, ns); bs(sub2ind([N ns], isrc, (1:ns)')) = -P.W(jf) / P.dx^2;
        br = zeros(N, ns); br(col) = P.D(:, jf);

        % 1) GENUINE Viscoacoustic Dispersive-Only Wave Equation A_disp (ZERO acoustic ray-phase approximation!)
        vc_d = core.make_visco_vel(P.vmig, Q_est, f, 25.0, P.npml, 'disp', 0.0);
        [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_d, P.vmig, f, P));
        Usd = core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd, bs); Usd = conj(single(Usd(lin,:))) * single((2*pi*f)^2);
        Vd  = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, br, P.dx); clear Ld Ud Pd Qd Rd
        Cd  = real(Usd .* single(Vd(lin,:))); clear Usd Vd

        % 2) GENUINE Viscoacoustic Compensated Wave Equation A_comp (interior complex velocity + real C-PML!)
        vc_c = core.make_visco_vel(P.vmig, Q_est, f, 25.0, P.npml, 'comp', 1.0);
        [Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_c, P.vmig, f, P));
        Usc = core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, bs); Usc = conj(single(Usc(lin,:))) * single((2*pi*f)^2);
        Vc  = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, br, P.dx); clear Lc Uc Pc Qc Rc bs br
        Cc  = real(Usc .* single(Vc(lin,:))); clear Usc Vc

        iv_b = INV_b2(:, jf);
        inv_g = single(exp(-pi * f * tstar_anc_b2 / mv));
        wl = single(w_lp_v(jf));

        disp_raw = zeros(nin,1,'single'); disp_dsa = disp_raw;
        unr_raw  = disp_raw; unr_rel = disp_raw; unr_dsa = disp_raw;
        zhu_raw  = disp_raw; r20_raw = disp_raw; r20_dsa = disp_raw;
        r15_raw  = disp_raw; r15_dsa = disp_raw; w1b_dsa = disp_raw;
        for c = 1:ceil(ns/31)
            sh = (c-1)*31+1 : min(c*31, ns);
            cd_sh = Cd(:, sh);
            cc_sh = Cc(:, sh);
            cc_rel = cc_sh * inv_g;
            wb_sh = w_b2(:, sh);
            ts_r  = TS_b2_rel(:, sh) / single(mv);
            b_rel = exp(-single(pi * f) * ts_r); b2 = b_rel .* b_rel;

            ws20  = b2 ./ (b2 + s20);
            ws15  = b2 ./ (b2 + s15);
            wsw1b = b2 ./ (b2 + s70 + b2 .* iv_b);

            c20 = ws20  .* cc_rel + (single(1) - ws20)  .* cd_sh;
            c15 = ws15  .* cc_rel + (single(1) - ws15)  .* cd_sh;
            cw1 = wsw1b .* cc_rel + (single(1) - wsw1b) .* cd_sh;
            czh = wl    *  cc_rel + (single(1) - wl)    *  cd_sh;

            disp_raw = disp_raw + sum(cd_sh, 2);
            disp_dsa = disp_dsa + sum(wb_sh .* cd_sh, 2);
            unr_raw  = unr_raw  + sum(cc_sh, 2);
            unr_rel  = unr_rel  + sum(cc_rel, 2);
            unr_dsa  = unr_dsa  + sum(wb_sh .* cc_rel, 2);
            zhu_raw  = zhu_raw  + sum(czh, 2);
            r20_raw  = r20_raw  + sum(c20, 2);
            r20_dsa  = r20_dsa  + sum(wb_sh .* c20, 2);
            r15_raw  = r15_raw  + sum(c15, 2);
            r15_dsa  = r15_dsa  + sum(wb_sh .* c15, 2);
            w1b_dsa  = w1b_dsa  + sum(wb_sh .* cw1, 2);
        end
        clear Cd Cc
        save(ck, 'disp_raw','disp_dsa','unr_raw','unr_rel','unr_dsa','zhu_raw','r20_raw','r20_dsa','r15_raw','r15_dsa','w1b_dsa','-v6');
        I_disp_raw(:,jf)=disp_raw; I_disp_dsa(:,jf)=disp_dsa;
        I_unr_raw(:,jf)=unr_raw;   I_unr_rel(:,jf)=unr_rel; I_unr_dsa(:,jf)=unr_dsa;
        I_zhu_raw(:,jf)=zhu_raw;   I_r20_raw(:,jf)=r20_raw; I_r20_dsa(:,jf)=r20_dsa;
        I_r15_raw(:,jf)=r15_raw;   I_r15_dsa(:,jf)=r15_dsa; I_w1b_dsa(:,jf)=w1b_dsa;
        if mod(jf, 10) == 0 || jf <= 2 || jf == nf_all
            fprintf('  [WE-v2 m=%.2f] f=%5.2f Hz (%2d/%d): %.1fs\n', mv, f, jf, nf_all, toc(t0));
        end
    end

    % Fit blind shallow [1000-1600m] PSAE matching anchor RMS at f_mid to DSA_Bent_v2_R0_Eq
    [~, im_mid] = min(abs(P.f - f_mid));
    ref_anc_mid = S_anc_b2(im_mid) * W_eq_b2(im_mid);
    f_psae = @(M) norm_psae(core, P.f, M, am, [6.0, 22.0], f_mid, im_mid, ref_anc_mid);

    we_names = {'WE_Q_DispOnly_PAnc','DSA_WE_DispOnly_PAnc','WE_QRTM_Unreg_Raw','WE_QRTM_Unreg_PAnc', ...
                'DSA_WE_QRTM_Unreg_PAnc','WE_QRTM_ZhuLP_PAnc','WE_QRTM_Reg20_PAnc','DSA_WE_QRTM_Reg20_PAnc', ...
                'WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_W1b_PAnc'};
    mats = {I_disp_raw, I_disp_dsa, I_unr_raw, I_unr_rel, I_unr_dsa, I_zhu_raw, ...
            I_r20_raw, I_r20_dsa, I_r15_raw, I_r15_dsa, I_w1b_dsa};
    Img_we = struct(); spec_we = struct();
    for k = 1:numel(we_names)
        kn = we_names{k}; Mk = mats{k};
        if strcmp(kn, 'WE_QRTM_Unreg_Raw')
            Wk = ones(1, nf_all);
        else
            Wk = f_psae(Mk);
        end
        img_k = zeros(nin, 1); sp_k = zeros(1, nf_all);
        for jf = 1:nf_all
            v = double(Mk(:, jf)) * Wk(jf);
            img_k = img_k + v; sp_k(jf) = rms(v(rm));
        end
        Img_we.(kn) = img_k; spec_we.(kn) = sp_k;
    end
    dt_we = toc(t_we);
    save(out_we, 'mv', 'dt_we', 'Img_we', 'spec_we', '-v7.3');
    try rmdir(m_ckpt_dir, 's'); catch, end
    fprintf('[WP4-v2 we_worker m=%.2f] Done in %.1fs -> %s\n', mv, dt_we, out_we);
    return;
end

%% ========================================================================
%  MODE 'finalize': Assemble All 26 Methods + Dual-Lag & Chalk/Res Split Scoring
%  ========================================================================
if strcmp(mode, 'finalize')
    AC = load(fullfile(v2_dir, 'ac_merged.mat'));
    Img = AC.Img_ac; spec_res = AC.spec_ac;
    dt_we_workers = zeros(1, nm);
    we_names = {'WE_Q_DispOnly_PAnc','DSA_WE_DispOnly_PAnc','WE_QRTM_Unreg_Raw','WE_QRTM_Unreg_PAnc', ...
                'DSA_WE_QRTM_Unreg_PAnc','WE_QRTM_ZhuLP_PAnc','WE_QRTM_Reg20_PAnc','DSA_WE_QRTM_Reg20_PAnc', ...
                'WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_W1b_PAnc'};
    for k = 1:numel(we_names), Img.(we_names{k}) = zeros(nin, nm); end
    for im = 1:nm
        W = load(fullfile(v2_dir, sprintf('we_m_%03d.mat', round(ms(im)*100))));
        dt_we_workers(im) = W.dt_we;
        for k = 1:numel(we_names)
            kn = we_names{k};
            Img.(kn)(:, im) = W.Img_we.(kn);
            if im == m1_idx, spec_res.(kn) = W.spec_we.(kn); end
        end
    end

    mkeys = fieldnames(Img);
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

    out = struct('dataset', 'volve_4_25hz_xmir_qrtm_v2', 'f', P.f, 'm', ms, ...
                 'r0_repro_rel_l2', AC.r0_rel_err, 'bw_r0_cyckm', bw_r0, ...
                 'xmir_stats', xmir_stats, ...
                 'n_eff', struct('Str', AC.neff_str, 'Bent_v1', AC.neff_b1, 'Bent_v2', AC.neff_b2), ...
                 'psae', struct('beta_str', AC.beta_str, 'beta_b1', AC.beta_b1, 'beta_b2', AC.beta_b2, ...
                                'tstar_anc_str_ms', tstar_anc_str*1e3, 'tstar_anc_b2_ms', tstar_anc_b2*1e3), ...
                 'compute_cost', struct('acoustic_LU_total', nf_all, ...
                                        'we_qrtm_A_comp_LU_total', nf_all * nm, ...
                                        'we_qrtm_A_disp_LU_total', nf_all * nm, ...
                                        'we_qrtm_LU_total', 2 * nf_all * nm, ...
                                        'dt_ac_workers_s', AC.dt_ac_workers, 'dt_ac_merge_s', AC.dt_merge, ...
                                        'dt_we_workers_s', dt_we_workers), ...
                 'methods', struct(), 'spec_res', spec_res, 'res_slope', struct(), 'G_HF_18_24', struct());

    fm_sl = (P.f >= 6.0 & P.f <= 23.0);
    fb_hf = (P.f >= 18.0 & P.f <= 24.0);
    sb_eq = spec_res.DSA_Bent_v2_R0_Eq;

    fprintf('\n=== Volve 4-25 Hz Round-2 Full %d-Method Results (bw_r0=[%.2f, %.2f] cyc/km) ===\n', numel(mkeys), bw_r0(1), bw_r0(2));
    saved_2d = struct('z_in', z_in, 'x_in', x_in);
    for ik = 1:numel(mkeys)
        key = mkeys{ik}; M = Img.(key); nc = size(M, 2); c_m1 = min(m1_idx, nc);
        f5_r0 = zeros(1,nc); f5_br = f5_r0; f5_l0 = f5_r0; f5_lag = f5_r0;
        f5_80 = f5_r0; f5_lag80 = f5_r0; f5_up = f5_r0; f5_lo = f5_r0;
        f14_r0 = f5_r0; f14_l0 = f5_r0; f14_lag = f5_r0; f14_80 = f5_r0; f14_lag80 = f5_r0;
        cen = f5_r0; smf = f5_r0;
        for c = 1:nc
            A = core.prep_image(M(:, c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            [f5_r0(c), f5_lag(c), f5_l0(c), tr5] = core.well_tie_full(A, w5,  rb5_r0,  P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
            [f5_80(c), f5_lag80(c), ~, ~]        = core.well_tie_full(A, w5,  rb5_r0,  P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
            [f5_up(c), f5_lo(c)]                 = core.well_tie_split(tr5, w5, rb5_r0, -30.0, 2820.0);
            [f5_br(c), ~, ~, ~]                  = core.well_tie_full(A, w5,  rb5_br,  P.dx, bw_r0(1), 16.0,     20.0, 30.0);
            [f14_r0(c), f14_lag(c), f14_l0(c), ~]= core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
            [f14_80(c), f14_lag80(c), ~, ~]      = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
            [~, cen(c)] = core.res_band(A(iz_res, ix_res), P.dx, 256);
            smf(c) = core.steep_smile_frac(A(iz_ovb, ix_res), P.dx, 25.0, 3.0, 25.0);
            if c == c_m1 && ismember(key, {'RAW_R0','DSA_Str_UQW1b_PAnc_25','DSA_Bent_v1_UQW1b_PAnc_25','DSA_Bent_v2_R0_Eq','DSA_Bent_v2_UQW1b_PAnc_25','WE_QRTM_Unreg_PAnc','DSA_WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_W1b_PAnc'})
                saved_2d.([key '_m1']) = single(A);
            end
        end
        p_sl = polyfit(P.f(fm_sl), log(max(spec_res.(key)(fm_sl), 1e-30)), 1);
        out.res_slope.(key) = p_sl(1);
        ghf = median(spec_res.(key)(fb_hf) ./ max(sb_eq(fb_hf), 1e-30));
        out.G_HF_18_24.(key) = ghf;

        out.methods.(key) = struct('F5_R0band', f5_r0, 'F5_R0band_mean', mean(f5_r0), ...
            'F5_Broad', f5_br, 'F5_Broad_mean', mean(f5_br), ...
            'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
            'F5_Lag80', f5_80, 'F5_BestLag80_m', f5_lag80, ...
            'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
            'F14_R0band', f14_r0, 'F14_R0band_mean', mean(f14_r0), ...
            'F14_ZeroLag', f14_l0, 'F14_BestLag_m', f14_lag, ...
            'F14_Lag80', f14_80, 'F14_BestLag80_m', f14_lag80, ...
            'Res_Cen', cen, 'Smile_Frac', smf);
        fprintf('  %-27s | F5=%.4f (m0.5=%.3f m1=%.3f) [Up=%.3f Lo=%.3f] | L0=%+.3f | F14(30)=%+.3f F14(80)=%+.3f(%+.0fm) | Sm=%.1f%% | G_HF=%.2fx\n', ...
            key, mean(f5_r0), f5_r0(1), f5_r0(c_m1), f5_up(c_m1), f5_lo(c_m1), f5_l0(c_m1), ...
            mean(f14_r0), mean(f14_80), f14_lag80(c_m1), smf(c_m1)*100, ghf);
    end

    fn_out = fullfile(res_dir, 'volve25_xmir_qrtm_v2.json');
    fid = fopen(fn_out, 'w'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
    save(fullfile(scratch_dir, 'volve25_v2_imgs.mat'), '-struct', 'saved_2d', '-v7.3');
    fprintf('\nSaved %s\n', fn_out);
end
end

function [J0, J1, J2, If1, If3] = accum_3mom(Cs, Cr1, w, ts_rel, mu_tr, sgn_b3)
[nin, ns] = size(Cs);
J0 = complex(zeros(nin, 1, 'single')); J1 = J0; J2 = J0;
If1 = zeros(nin, 1, 'single'); If3 = If1;
s3 = single(sgn_b3);
for c = 1:ceil(ns/31)
    sh = (c-1)*31+1 : min(c*31, ns);
    wc = w(:, sh) .* Cs(:, sh);
    d  = ts_rel(:, sh) - mu_tr;
    J0 = J0 + sum(wc, 2);
    J1 = J1 + sum(d .* wc, 2);
    J2 = J2 + sum((d .* d) .* wc, 2);
    If1 = If1 + sum(w(:, sh) .* Cr1(:, sh), 2);
    If3 = If3 + sum(real(wc) .* s3(sh), 2);
end
end

function [I_ph, I_iq, I_w1, I_uq, I_uq_c] = eval_3mom_set(J0, J1, J2, mu_tr, iv_f, T0, T1, xg, ms, s70, w_psae)
nin = numel(J0); nm = numel(ms); dxg = xg(2) - xg(1); ntab = numel(xg);
J0d = double(J0); J1d = double(J1); J2d = double(J2);
mud = double(mu_tr); ivd = double(iv_f);
I_ph = zeros(nin, nm); I_iq = I_ph; I_w1 = I_ph; I_uq = I_ph; I_uq_c = complex(I_ph);
h_step = max(2.0 * dxg, 1e-5);
for im = 1:nm
    invm = 1.0 / ms(im); x0 = mud * invm;
    xm = max(x0 - h_step, 0.0); xp = min(x0 + h_step, xg(end) - 1e-7);
    dx2 = max(xp - xm, 1e-8);
    mid_ok = (x0 >= h_step) & (x0 <= xg(end) - h_step - 1e-7);
    [Hph0, Hiq0, Hw10, Huq0] = eval_H(x0, ivd, T0, T1, dxg, ntab, s70);
    [Hphm, Hiqm, Hw1m, Huqm] = eval_H(xm, ivd, T0, T1, dxg, ntab, s70);
    [Hphp, Hiqp, Hw1p, Huqp] = eval_H(xp, ivd, T0, T1, dxg, ntab, s70);

    d1 = @(hp, hm) (hp - hm) ./ dx2;
    d2 = @(hp, h0, hm) double(mid_ok) .* ((hp - 2*h0 + hm) ./ (h_step^2));
    tay = @(h0, hp, hm) w_psae * (h0.*J0d + (invm * d1(hp,hm)).*J1d + (0.5*invm^2 * d2(hp,h0,hm)).*J2d);

    I_ph(:, im) = real(tay(Hph0, Hphp, Hphm));
    I_iq(:, im) = real(tay(Hiq0, Hiqp, Hiqm));
    I_w1(:, im) = real(tay(Hw10, Hw1p, Hw1m));
    c_uq = tay(Huq0, Huqp, Huqm);
    I_uq(:, im)   = real(c_uq);
    I_uq_c(:, im) = c_uq;
end
end

function [Hph, Hiq, Hw1, Huq] = eval_H(x_q, ivd, T0, T1, dxg, ntab, s70)
x_q = x_q(:); ivd = ivd(:);
u = x_q / dxg; i0 = min(max(floor(u), 0), ntab - 2); ww = u - i0; idx = i0 + 1; ow = 1 - ww;
A0t = T0.A(:); C0t = T0.C(:); P0t = T0.P(:);
A1t = T1.A(:); C1t = T1.C(:); P1t = T1.P(:);
A0 = A0t(idx).*ow + A0t(idx+1).*ww; C0 = C0t(idx).*ow + C0t(idx+1).*ww; P0 = P0t(idx).*ow + P0t(idx+1).*ww;
A1 = A1t(idx).*ow + A1t(idx+1).*ww; C1 = C1t(idx).*ow + C1t(idx+1).*ww; P1 = P1t(idx).*ow + P1t(idx+1).*ww;
Hph = P0;
Hiq = (A0 + s70*P0.*C0) ./ (1 + s70*C0);
Hw1 = (A0 + s70*P0.*C0 + P0.*ivd) ./ (1 + s70*C0 + ivd);
Huq = (A1 + s70*P1.*C1 + P1.*ivd) ./ (1 + s70*C1 + ivd);
end

function W_norm = norm_psae(core, f_run, M, am, f_band, f_mid, im_mid, ref_anc_mid)
S_anc = arrayfun(@(q) rms(double(M(am, q))), 1:numel(f_run));
[W_eq, ~, ~] = core.fit_psae(f_run, S_anc, f_band, f_mid);
scale = ref_anc_mid / max(S_anc(im_mid) * W_eq(im_mid), 1e-30);
W_norm = W_eq * scale;
end
