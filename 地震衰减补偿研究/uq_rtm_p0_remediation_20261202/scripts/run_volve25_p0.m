function run_volve25_p0(mode, arg, nthreads, n_workers)
% P0-1 + P0-2 Volve 4-25 Hz (85 freqs, df=0.25 Hz) Remediation Runner
%   - P0-1: Wrap-free extended-grid sliding well_tie_full (primary) + valid-overlap truncated
%           well-tie cross-check (secondary) + self-optimal-lag wrap-free well_tie_split.
%   - P0-2: Exact w-weighted median tstar_anc (stripping w_floor=1e-4 muted far-offset shots)
%           + symmetric est_eb_v2 across Str / Bent_v1 / Bent_v2.
%   - Modes:
%       * 'zerolu'    : Exact zero-LU reservoir/well-tie re-evaluation from read-only cached
%                       ac_worker_1..3.mat + pure P0-1 decomposition on legacy ac_merged.mat +
%                       wrap-free re-scoring of legacy we_m_* wavefields (clearly labeled).
%       * 'ac_worker' : Parallel 85-freq full-depth unclipped acoustic re-run (arg = 1..n_workers,
%                       default n_workers = 2 -> {1:43, 44:85}, or n_workers = 3 -> {1:29,30:57,58:85}).
%       * 'finalize'  : Merges full-depth workers, scores all 15 acoustic methods (unclipped
%                       overburden Smile_Frac + reservoir/well ties) + cross-verifies exact
%                       Zero-LU vs Full-Depth agreement + includes labeled legacy we_m_* re-score.

if nargin < 1 || isempty(mode), mode = 'zerolu'; end
if nargin < 2, arg = []; end
if nargin < 3 || isempty(nthreads), nthreads = 7; end
if nargin < 4 || isempty(n_workers), n_workers = 2; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(here);
core = uq_rtm_p0_core();
cfg  = core.default_cfg('field_obc');

% Read-only legacy directories (NEVER modified)
fld_cache   = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
leg_scratch = 'D:\tmp_uqrtm_xmir_qrtm_v2_20261126';
leg_v2_dir  = fullfile(leg_scratch, 'volve25_v2');
geom_file   = fullfile(leg_scratch, 'volve25_v2_geom.mat');

% Fresh writable scratch directory for P0 remediation
p0_scratch  = 'D:\tmp_uqrtm_p0_remediation_20261202\volve25_p0';
if ~isfolder(p0_scratch), mkdir(p0_scratch); end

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
wel_ext   = (Zin >= 2490.0 & Zin <= 3250.0) & (Xin >= -1500.0 & Xin <= 0.0);
am = anc_mask(:); rm = wres_mask(:); om = ovb_mask(:); wm = wel_ext(:);

ms = [0.5, 1.0, 2.0]; nm = numel(ms); m1_idx = 2; f_mid = 14.5;

% Load read-only geometry and compute exact w-weighted median tstar_anc (P0-2)
G = load(geom_file);
w_str = G.w_str; TS_str = G.TS_str;
w_b1  = G.w_b1;  TS_b1  = G.TS_b1;
w_b2  = G.w_b2;  TS_b2  = G.TS_b2;
xmir_stats = G.t1c;
clear G

tanc_old = struct( ...
    'str', median(double(TS_str(am, :)), 'all'), ...
    'b1',  median(double(TS_b1(am, :)),  'all'), ...
    'b2',  median(double(TS_b2(am, :)),  'all'));
tanc_new = struct( ...
    'str', core.weighted_median(TS_str(am, :), w_str(am, :), cfg.w_floor), ...
    'b1',  core.weighted_median(TS_b1(am, :),  w_b1(am, :),  cfg.w_floor), ...
    'b2',  core.weighted_median(TS_b2(am, :),  w_b2(am, :),  cfg.w_floor));
tres_wmed = struct( ...
    'str', core.weighted_median(TS_str(rm, :), w_str(rm, :), cfg.w_floor), ...
    'b1',  core.weighted_median(TS_b1(rm, :),  w_b1(rm, :),  cfg.w_floor), ...
    'b2',  core.weighted_median(TS_b2(rm, :),  w_b2(rm, :),  cfg.w_floor));

clip_diag = struct( ...
    'rm_clip_old_b2',  mean(double(TS_b2(rm, :)) < tanc_old.b2, 'all'), ...
    'rm_clip_new_b2',  mean(double(TS_b2(rm, :)) < tanc_new.b2, 'all'), ...
    'wel_clip_old_b2', mean(double(TS_b2(wm, :)) < tanc_old.b2, 'all'), ...
    'wel_clip_new_b2', mean(double(TS_b2(wm, :)) < tanc_new.b2, 'all'), ...
    'ovb_clip_old_b2_act', mean(double(TS_b2(om & true, :)) < tanc_old.b2 & double(w_b2(om & true, :)) > 0.1, 'all') / max(mean(double(w_b2(om & true, :)) > 0.1, 'all'), 1e-12), ...
    'ovb_clip_new_b2_act', mean(double(TS_b2(om & true, :)) < tanc_new.b2 & double(w_b2(om & true, :)) > 0.1, 'all') / max(mean(double(w_b2(om & true, :)) > 0.1, 'all'), 1e-12));

TS_str_rel = max(TS_str - single(tanc_new.str), single(0));
TS_b1_rel  = max(TS_b1  - single(tanc_new.b1),  single(0));
TS_b2_rel  = max(TS_b2  - single(tanc_new.b2),  single(0));

mu_str    = sum(w_str .* TS_str_rel, 2) ./ max(sum(w_str, 2), single(1e-12));
mu_b1     = sum(w_b1  .* TS_b1_rel,  2) ./ max(sum(w_b1,  2), single(1e-12));
mu_b2     = sum(w_b2  .* TS_b2_rel,  2) ./ max(sum(w_b2,  2), single(1e-12));
mu_b2_abs = sum(w_b2  .* TS_b2,      2) ./ max(sum(w_b2,  2), single(1e-12));
max_ts_rel = double(max([max(TS_str_rel(:)), max(TS_b1_rel(:)), max(TS_b2_rel(:))]));

dt_res_b2_new_ms = (tres_wmed.b2 - tanc_new.b2) * 1e3;
dt_res_b2_old_ms = (tres_wmed.b2 - tanc_old.b2) * 1e3;
tstar_anc_meta = struct( ...
    'tanc_old_ms', struct('str', tanc_old.str*1e3, 'b1', tanc_old.b1*1e3, 'b2', tanc_old.b2*1e3), ...
    'tanc_new_wmed_ms', struct('str', tanc_new.str*1e3, 'b1', tanc_new.b1*1e3, 'b2', tanc_new.b2*1e3), ...
    'tres_wmed_ms', struct('str', tres_wmed.str*1e3, 'b1', tres_wmed.b1*1e3, 'b2', tres_wmed.b2*1e3), ...
    'dt_res_old_ms', struct('str', (tres_wmed.str-tanc_old.str)*1e3, 'b1', (tres_wmed.b1-tanc_old.b1)*1e3, 'b2', dt_res_b2_old_ms), ...
    'dt_res_new_ms', struct('str', (tres_wmed.str-tanc_new.str)*1e3, 'b1', (tres_wmed.b1-tanc_new.b1)*1e3, 'b2', dt_res_b2_new_ms), ...
    'max_gain_24Hz_m1_dB',  20*log10(exp(pi * 24.0 * (tres_wmed.b2 - tanc_new.b2))), ...
    'max_gain_24Hz_m05_dB', 20*log10(exp(pi * 24.0 * (tres_wmed.b2 - tanc_new.b2) / 0.5)), ...
    'clip_diag', clip_diag);

% Free raw TS matrices immediately to save ~324 MB RAM per worker
clear TS_str TS_b1 TS_b2

[EPS_b1, ~] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 1,   cfg.flip_seed);
[~, sgn_b3] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b3 = sgn_b3(:).';

%% ========================================================================
%  MODE 'ac_worker': Full-Depth 85-Freq Unclipped Parallel Acoustic Re-run
%  ========================================================================
if strcmp(mode, 'ac_worker')
    wid = double(arg);
    if n_workers == 2
        chunks = {1:43, 44:nf_all};
    elseif n_workers == 3
        chunks = {1:29, 30:57, 58:nf_all};
    else
        error('Unsupported n_workers=%d (use 2 or 3)', n_workers);
    end
    jf_list = chunks{wid}; nloc = numel(jf_list);
    out_w = fullfile(p0_scratch, sprintf('ac_worker_%dof%d.mat', wid, n_workers));
    if isfile(out_w)
        fprintf('[Volve25 P0 ac_worker %d/%d] Already exists: %s\n', wid, n_workers, out_w);
        return;
    end
    t_w = tic;
    fprintf('[Volve25 P0 ac_worker %d/%d] Starting %d freqs (tanc_new b2=%.3fms, nthreads=%d)\n', ...
        wid, n_workers, nloc, tanc_new.b2*1e3, nthreads);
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

        Cs  = Us .* single(V(lin, :));        clear V
        Cr1 = real(Us .* single(V1(lin, :))); clear V1 Us

        I_raw(:, ii) = sum(real(Cs), 2);
        [j0s,j1s,j2s,f1s,f3s] = accum_3mom(Cs, Cr1, w_str, TS_str_rel, mu_str, sgn_b3);
        [j01,j11,j21,f11,f31] = accum_3mom(Cs, Cr1, w_b1,  TS_b1_rel,  mu_b1,  sgn_b3);
        [j02,j12,j22,f12,f32] = accum_3mom(Cs, Cr1, w_b2,  TS_b2_rel,  mu_b2,  sgn_b3);
        clear Cs Cr1

        I_str(:,ii)=real(j0s); If1_str(:,ii)=f1s; If3_str(:,ii)=f3s; J0_str(:,ii)=j0s; J1_str(:,ii)=j1s; J2_str(:,ii)=j2s;
        I_b1(:,ii) =real(j01); If1_b1(:,ii) =f11; If3_b1(:,ii) =f31; J0_b1(:,ii) =j01; J1_b1(:,ii) =j11; J2_b1(:,ii) =j21;
        I_b2(:,ii) =real(j02); If1_b2(:,ii) =f12; If3_b2(:,ii) =f32; J0_b2(:,ii) =j02; J1_b2(:,ii) =j12; J2_b2(:,ii) =j22;

        if mod(ii, 5) == 0 || ii == 1 || ii == nloc
            fprintf('  [Volve25 P0 worker %d/%d] f=%5.2f Hz (%2d/%d): %.1fs\n', wid, n_workers, f, ii, nloc, toc(t0));
        end
    end
    dt_w = toc(t_w);
    save(out_w, 'jf_list', 'dt_w', 'I_raw', ...
        'I_str','If1_str','If3_str','J0_str','J1_str','J2_str', ...
        'I_b1','If1_b1','If3_b1','J0_b1','J1_b1','J2_b1', ...
        'I_b2','If1_b2','If3_b2','J0_b2','J1_b2','J2_b2', '-v7.3');
    fprintf('[Volve25 P0 ac_worker %d/%d] Done in %.1fs -> %s\n', wid, n_workers, dt_w, out_w);
    return;
end

%% ========================================================================
%  MODE 'zerolu' OR 'finalize': Evaluate 15 Acoustic + Labeled Legacy WE
%  ========================================================================
if strcmp(mode, 'zerolu') || strcmp(mode, 'finalize')
    t_eval = tic;
    is_full = strcmp(mode, 'finalize');
    I_raw = zeros(nin, nf_all, 'single');
    I_str = I_raw; If1_str = I_raw; If3_str = I_raw;
    I_b1  = I_raw; If1_b1  = I_raw; If3_b1  = I_raw;
    I_b2  = I_raw; If1_b2  = I_raw; If3_b2  = I_raw;
    J0_str = complex(zeros(nin, nf_all, 'single')); J1_str = J0_str; J2_str = J0_str;
    J0_b1  = complex(zeros(nin, nf_all, 'single')); J1_b1  = J0_b1;  J2_b1  = J0_b1;
    J0_b2  = complex(zeros(nin, nf_all, 'single')); J1_b2  = J0_b2;  J2_b2  = J0_b2;

    if is_full
        dt_ac_workers = zeros(1, n_workers);
        for w = 1:n_workers
            S = load(fullfile(p0_scratch, sprintf('ac_worker_%dof%d.mat', w, n_workers)));
            jf = S.jf_list; dt_ac_workers(w) = S.dt_w;
            I_raw(:,jf) = S.I_raw;
            I_str(:,jf)=S.I_str; If1_str(:,jf)=S.If1_str; If3_str(:,jf)=S.If3_str; J0_str(:,jf)=S.J0_str; J1_str(:,jf)=S.J1_str; J2_str(:,jf)=S.J2_str;
            I_b1(:,jf) =S.I_b1;  If1_b1(:,jf) =S.If1_b1;  If3_b1(:,jf) =S.If3_b1;  J0_b1(:,jf) =S.J0_b1;  J1_b1(:,jf) =S.J1_b1;  J2_b1(:,jf) =S.J2_b1;
            I_b2(:,jf) =S.I_b2;  If1_b2(:,jf) =S.If1_b2;  If3_b2(:,jf) =S.If3_b2;  J0_b2(:,jf) =S.J0_b2;  J1_b2(:,jf) =S.J1_b2;  J2_b2(:,jf) =S.J2_b2;
            clear S
        end
        src_tag = 'p0_fulldepth_new_tanc';
    else
        dt_ac_workers = [0, 0, 0];
        for w = 1:3
            S = load(fullfile(leg_v2_dir, sprintf('ac_worker_%d.mat', w)));
            jf = S.jf_list;
            I_raw(:,jf) = S.I_raw;
            I_str(:,jf)=S.I_str; If1_str(:,jf)=S.If1_str; If3_str(:,jf)=S.If3_str; J0_str(:,jf)=S.J0_str; J1_str(:,jf)=S.J1_str; J2_str(:,jf)=S.J2_str;
            I_b1(:,jf) =S.I_b1;  If1_b1(:,jf) =S.If1_b1;  If3_b1(:,jf) =S.If3_b1;  J0_b1(:,jf) =S.J0_b1;  J1_b1(:,jf) =S.J1_b1;  J2_b1(:,jf) =S.J2_b1;
            I_b2(:,jf) =S.I_b2;  If1_b2(:,jf) =S.If1_b2;  If3_b2(:,jf) =S.If3_b2;  J0_b2(:,jf) =S.J0_b2;  J1_b2(:,jf) =S.J1_b2;  J2_b2(:,jf) =S.J2_b2;
            clear S
        end
        src_tag = 'p0_zerolu_new_tanc';
    end

    S1 = load(fullfile(fld_cache, 'state1.mat'), 'I');
    R0_cached = double(sum(S1.I, 2)); clear S1
    r0_rel_err = norm(double(sum(I_raw, 2)) - R0_cached) / max(norm(R0_cached), 1e-30);
    fprintf('[Volve25 P0 %s] Exact RAW_R0 repro vs state1.mat: rel L2 = %.2e\n', mode, r0_rel_err);

    neff_fn = @(W) median(sum(double(W(rm,:)),2).^2 ./ max(sum(double(W(rm,:)).^2,2), 1e-12));
    neff_str = neff_fn(w_str); neff_b1 = neff_fn(w_b1); neff_b2 = neff_fn(w_b2);

    % Symmetric zero-parameter est_eb_v2 for ALL 3 geometries (Str / Bent_v1 / Bent_v2)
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

    s_ray_floor = gain_s(70);
    xmax_rel = 1.05 * max_ts_rel / min(ms) + 1e-6;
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

    dt_abs_b2 = double(mu_b2_abs - mu_b2);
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

        [sph, siq, ~, suq] = eval_3mom_set(J0_str(:,jf), J1_str(:,jf), J2_str(:,jf), mu_str, INV_str(:,jf), T0, T1, xg_rel, ms, s_ray_floor, ws);
        Img_ac.DSA_Str_PH_PAnc_25    = Img_ac.DSA_Str_PH_PAnc_25    + sph; spec_ac.DSA_Str_PH_PAnc_25(jf)    = rms(sph(rm, m1_idx));
        Img_ac.DSA_Str_IQ70_PAnc_25  = Img_ac.DSA_Str_IQ70_PAnc_25  + siq; spec_ac.DSA_Str_IQ70_PAnc_25(jf)  = rms(siq(rm, m1_idx));
        Img_ac.DSA_Str_UQW1b_PAnc_25 = Img_ac.DSA_Str_UQW1b_PAnc_25 + suq; spec_ac.DSA_Str_UQW1b_PAnc_25(jf) = rms(suq(rm, m1_idx));

        [~, ~, ~, b1uq] = eval_3mom_set(J0_b1(:,jf), J1_b1(:,jf), J2_b1(:,jf), mu_b1, INV_b1(:,jf), T0, T1, xg_rel, ms, s_ray_floor, w1);
        Img_ac.DSA_Bent_v1_UQW1b_PAnc_25 = Img_ac.DSA_Bent_v1_UQW1b_PAnc_25 + b1uq; spec_ac.DSA_Bent_v1_UQW1b_PAnc_25(jf) = rms(b1uq(rm, m1_idx));

        [b2ph, ~, b2w1, b2uq, b2uq_c] = eval_3mom_set(J0_b2(:,jf), J1_b2(:,jf), J2_b2(:,jf), mu_b2, INV_b2(:,jf), T0, T1, xg_rel, ms, s_ray_floor, w2);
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

    if ~is_full
        save(fullfile(p0_scratch, 'zerolu_imgs.mat'), 'Img_ac', 'spec_ac', '-v7.3');
    end

    % Load read-only legacy 11 WE-QRTM wavefields (explicitly labeled as old-tstar_anc wavefield
    % re-scored with new wrap-free well_tie_full; 510-LU WE re-run intentionally skipped per Q4)
    we_names = {'WE_Q_DispOnly_PAnc','DSA_WE_DispOnly_PAnc','WE_QRTM_Unreg_Raw','WE_QRTM_Unreg_PAnc', ...
                'DSA_WE_QRTM_Unreg_PAnc','WE_QRTM_ZhuLP_PAnc','WE_QRTM_Reg20_PAnc','DSA_WE_QRTM_Reg20_PAnc', ...
                'WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_W1b_PAnc'};
    Img = Img_ac; spec_res = spec_ac;
    for k = 1:numel(we_names), Img.(we_names{k}) = zeros(nin, nm); end
    for im = 1:nm
        W = load(fullfile(leg_v2_dir, sprintf('we_m_%03d.mat', round(ms(im)*100))));
        for k = 1:numel(we_names)
            kn = we_names{k};
            Img.(kn)(:, im) = W.Img_we.(kn);
            if im == m1_idx, spec_res.(kn) = W.spec_we.(kn); end
        end
    end

    % Well-tie setup (wrap-free extended-grid + truncated cross-check + self-optimal-lag split)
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
    sb_eq = spec_res.DSA_Bent_v2_R0_Eq;

    out = struct( ...
        'dataset', ternary(is_full, 'volve_4_25hz_p0_fulldepth', 'volve_4_25hz_p0_zerolu'), ...
        'mode', mode, 'f', P.f, 'm', ms, 'r0_repro_rel_l2', r0_rel_err, 'bw_r0_cyckm', bw_r0, ...
        'xmir_stats', xmir_stats, ...
        'n_eff', struct('Str', neff_str, 'Bent_v1', neff_b1, 'Bent_v2', neff_b2), ...
        'psae', struct('beta_str', beta_str, 'beta_b1', beta_b1, 'beta_b2', beta_b2), ...
        'tstar_anc_p0', tstar_anc_meta, ...
        'legacy_we_scope_note', ['Legacy 11 WE-QRTM wavefields (we_m_050/100/200.mat) were NOT re-run ' ...
            '(510-LU skipped per Q4) and are re-scored here strictly with the new wrap-free well_tie_full ' ...
            'and self-optimal-lag well_tie_split; their wavefields retain the legacy tstar_anc=16.37ms ' ...
            'regularization gate. Even at corrected dt*_res=10.50ms, 24 Hz m=1 peak gain is +6.9 dB.'], ...
        'compute_cost', struct('acoustic_LU_total', ternary(is_full, nf_all, 0), ...
            'dt_ac_workers_s', dt_ac_workers, 'dt_eval_s', 0), ...
        'methods', struct(), 'spec_res', spec_res, 'res_slope', struct(), 'G_HF_18_24', struct());

    mkeys = fieldnames(Img);
    fprintf('\n=== Volve 4-25 Hz P0 (%s) Full %d-Method Wrap-Free Results (bw_r0=[%.2f, %.2f] cyc/km) ===\n', ...
        mode, numel(mkeys), bw_r0(1), bw_r0(2));
    for ik = 1:numel(mkeys)
        key = mkeys{ik};
        tag_k = ternary(ismember(key, we_names), 'legacy_old_tanc_we_rescored_wrapfree', src_tag);
        st_m = score_volve25_method(Img.(key), core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb, tag_k);
        out.methods.(key) = st_m;
        p_sl = polyfit(P.f(fm_sl), log(max(spec_res.(key)(fm_sl), 1e-30)), 1);
        out.res_slope.(key) = p_sl(1);
        ghf = median(spec_res.(key)(fb_hf) ./ max(sb_eq(fb_hf), 1e-30));
        out.G_HF_18_24.(key) = ghf;
        c_m1 = min(m1_idx, numel(st_m.F5_R0band));
        fprintf('  %-27s | F5(30)=%.4f (tr=%.4f) | F5(80)=%.4f(%+.0fm) | L0=%+.3f | Up/Lo=%+.3f/%+.3f | F14(30/80)=%+.3f/%+.3f | Sm=%.1f%% | G=%.2fx\n', ...
            key, st_m.F5_R0band_mean, st_m.F5_R0band_trunc_mean, st_m.F5_Lag80_mean, st_m.F5_BestLag80_m(c_m1), ...
            st_m.F5_ZeroLag(c_m1), st_m.F5_UpperChalk(c_m1), st_m.F5_LowerRes(c_m1), ...
            st_m.F14_R0band_mean, st_m.F14_Lag80_mean, st_m.Smile_Frac(c_m1)*100, ghf);
    end

    % Pure P0-1 vs P0-2 marginal decomposition: re-score legacy old-tanc ac_merged.mat with wrap-free well_tie_full!
    AC_leg = load(fullfile(leg_v2_dir, 'ac_merged.mat'), 'Img_ac');
    p01_only = struct();
    decomp_keys = {'RAW_R0', 'DSA_Str_R0_Eq', 'DSA_Bent_v2_R0_Eq', 'DSA_Str_UQW1b_PAnc_25', ...
                   'DSA_Bent_v1_UQW1b_PAnc_25', 'DSA_Bent_v2_W1b_PAnc_25', 'DSA_Bent_v2_UQW1b_PAnc_25', 'DSA_Bent_v2_UQW1b_AbsPhase'};
    for ik = 1:numel(decomp_keys)
        dk = decomp_keys{ik};
        if isfield(AC_leg.Img_ac, dk)
            p01_only.(dk) = score_volve25_method(AC_leg.Img_ac.(dk), core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb, 'legacy_old_tanc_ac_rescored_wrapfree');
        end
    end
    clear AC_leg
    out.p01_only_old_tanc_wrapfree = p01_only;

    % If finalize (full-depth), cross-verify EXACT Zero-LU vs Full-Depth agreement!
    if is_full && isfile(fullfile(p0_scratch, 'zerolu_imgs.mat'))
        ZL = load(fullfile(p0_scratch, 'zerolu_imgs.mat'), 'Img_ac');
        zl_json = jsondecode(fileread(fullfile(res_dir, 'volve25_p0_zerolu.json')));
        ag = struct('per_method_res_rel_L2', struct(), 'max_res_rel_L2', 0.0, ...
                    'max_F5_R0band_abs_diff', 0.0, 'max_F5_Lag80_abs_diff', 0.0, ...
                    'max_F14_Lag80_abs_diff', 0.0, 'max_ovb_Smile_Frac_abs_diff', 0.0);
        for ik = 1:numel(ac_keys)
            ak = ac_keys{ik};
            M_fd = Img_ac.(ak); M_zl = ZL.Img_ac.(ak);
            rl2_m = norm(M_fd(rm, :) - M_zl(rm, :), 'fro') / max(norm(M_fd(rm, :), 'fro'), 1e-30);
            ag.per_method_res_rel_L2.(ak) = rl2_m;
            ag.max_res_rel_L2 = max(ag.max_res_rel_L2, rl2_m);
            ag.max_F5_R0band_abs_diff = max(ag.max_F5_R0band_abs_diff, abs(out.methods.(ak).F5_R0band_mean - zl_json.methods.(ak).F5_R0band_mean));
            ag.max_F5_Lag80_abs_diff  = max(ag.max_F5_Lag80_abs_diff,  abs(out.methods.(ak).F5_Lag80_mean  - zl_json.methods.(ak).F5_Lag80_mean));
            ag.max_F14_Lag80_abs_diff = max(ag.max_F14_Lag80_abs_diff, abs(out.methods.(ak).F14_Lag80_mean - zl_json.methods.(ak).F14_Lag80_mean));
            ag.max_ovb_Smile_Frac_abs_diff = max(ag.max_ovb_Smile_Frac_abs_diff, max(abs(out.methods.(ak).Smile_Frac(:) - zl_json.methods.(ak).Smile_Frac(:))));
        end
        out.zerolu_vs_fulldepth_agreement = ag;
        fprintf('\n[Zero-LU vs Full-Depth Cross-Check] max res rel_L2 = %.3e | max |dF5_30|=%.3e | max |dF5_80|=%.3e | max |dF14_80|=%.3e | max |dSmile_ovb|=%.4f\n', ...
            ag.max_res_rel_L2, ag.max_F5_R0band_abs_diff, ag.max_F5_Lag80_abs_diff, ag.max_F14_Lag80_abs_diff, ag.max_ovb_Smile_Frac_abs_diff);
    end

    out.compute_cost.dt_eval_s = toc(t_eval);
    fn_out = fullfile(res_dir, ternary(is_full, 'volve25_p0_fulldepth.json', 'volve25_p0_zerolu.json'));
    fid = fopen(fn_out, 'w'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
    fprintf('Saved %s (eval %.1fs)\n', fn_out, out.compute_cost.dt_eval_s);
end
end

function st = score_volve25_method(M, core, P, z_in, cfg, w5, w14, rb5_r0, rb5_br, rb14_r0, bw_r0, iz_res, ix_res, iz_ovb, src_tag)
nc = size(M, 2);
f5_r0 = zeros(1,nc); f5_l0 = f5_r0; f5_lag = f5_r0; f5_r0_tr = f5_r0; f5_lag_tr = f5_r0;
f5_br = f5_r0;
f5_80 = f5_r0; f5_lag80 = f5_r0; f5_80_tr = f5_r0; f5_lag80_tr = f5_r0;
f5_up = f5_r0; f5_lo = f5_r0; f5_up80 = f5_r0; f5_lo80 = f5_r0;
f14_r0 = f5_r0; f14_l0 = f5_r0; f14_lag = f5_r0; f14_r0_tr = f5_r0;
f14_80 = f5_r0; f14_lag80 = f5_r0; f14_80_tr = f5_r0; f14_lag80_tr = f5_r0;
cen = f5_r0; smf = f5_r0;

for c = 1:nc
    A = core.prep_image(M(:, c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5_r0(c), f5_lag(c), f5_l0(c), tr5_30, trc5_30] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
    f5_r0_tr(c)  = trc5_30.best_cc;
    f5_lag_tr(c) = trc5_30.best_lag_m;
    [f5_up(c), f5_lo(c)] = core.well_tie_split(tr5_30, w5, rb5_r0, 2820.0);

    [f5_80(c), f5_lag80(c), ~, tr5_80, trc5_80] = core.well_tie_full(A, w5, rb5_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
    f5_80_tr(c)    = trc5_80.best_cc;
    f5_lag80_tr(c) = trc5_80.best_lag_m;
    [f5_up80(c), f5_lo80(c)] = core.well_tie_split(tr5_80, w5, rb5_r0, 2820.0);

    [f5_br(c), ~, ~, ~, ~] = core.well_tie_full(A, w5, rb5_br, P.dx, bw_r0(1), 16.0, 20.0, 30.0);

    [f14_r0(c), f14_lag(c), f14_l0(c), ~, trc14_30] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 30.0);
    f14_r0_tr(c) = trc14_30.best_cc;

    [f14_80(c), f14_lag80(c), ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_r0, P.dx, bw_r0(1), bw_r0(2), 20.0, 80.0);
    f14_80_tr(c)    = trc14_80.best_cc;
    f14_lag80_tr(c) = trc14_80.best_lag_m;

    [~, cen(c)] = core.res_band(A(iz_res, ix_res), P.dx, 256);
    smf(c)      = core.steep_smile_frac(A(iz_ovb, ix_res), P.dx, 25.0, 3.0, 25.0);
end

st = struct( ...
    'source_tag', src_tag, ...
    'F5_R0band', f5_r0, 'F5_R0band_mean', mean(f5_r0), ...
    'F5_R0band_trunc', f5_r0_tr, 'F5_R0band_trunc_mean', mean(f5_r0_tr), 'F5_BestLag_trunc_m', f5_lag_tr, ...
    'F5_Broad', f5_br, 'F5_Broad_mean', mean(f5_br), ...
    'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
    'F5_Lag80', f5_80, 'F5_Lag80_mean', mean(f5_80), 'F5_BestLag80_m', f5_lag80, ...
    'F5_Lag80_trunc', f5_80_tr, 'F5_Lag80_trunc_mean', mean(f5_80_tr), 'F5_BestLag80_trunc_m', f5_lag80_tr, ...
    'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
    'F5_UpperChalk_80', f5_up80, 'F5_LowerRes_80', f5_lo80, ...
    'F14_R0band', f14_r0, 'F14_R0band_mean', mean(f14_r0), ...
    'F14_R0band_trunc', f14_r0_tr, 'F14_R0band_trunc_mean', mean(f14_r0_tr), ...
    'F14_ZeroLag', f14_l0, 'F14_BestLag_m', f14_lag, ...
    'F14_Lag80', f14_80, 'F14_Lag80_mean', mean(f14_80), 'F14_BestLag80_m', f14_lag80, ...
    'F14_Lag80_trunc', f14_80_tr, 'F14_Lag80_trunc_mean', mean(f14_80_tr), 'F14_BestLag80_trunc_m', f14_lag80_tr, ...
    'Res_Cen', cen, 'Smile_Frac', smf);
end

function s = ternary(cond, a, b)
if cond, s = a; else, s = b; end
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

function [I_ph, I_iq, I_w1, I_uq, I_uq_c] = eval_3mom_set(J0, J1, J2, mu_tr, iv_f, T0, T1, xg, ms, s_floor, w_psae)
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
    [Hph0, Hiq0, Hw10, Huq0] = eval_H(x0, ivd, T0, T1, dxg, ntab, s_floor);
    [Hphm, Hiqm, Hw1m, Huqm] = eval_H(xm, ivd, T0, T1, dxg, ntab, s_floor);
    [Hphp, Hiqp, Hw1p, Huqp] = eval_H(xp, ivd, T0, T1, dxg, ntab, s_floor);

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

function [Hph, Hiq, Hw1, Huq] = eval_H(x_q, ivd, T0, T1, dxg, ntab, s_floor)
x_q = x_q(:); ivd = ivd(:);
u = x_q / dxg; i0 = min(max(floor(u), 0), ntab - 2); ww = u - i0; idx = i0 + 1; ow = 1 - ww;
A0t = T0.A(:); C0t = T0.C(:); P0t = T0.P(:);
A1t = T1.A(:); C1t = T1.C(:); P1t = T1.P(:);
A0 = A0t(idx).*ow + A0t(idx+1).*ww; C0 = C0t(idx).*ow + C0t(idx+1).*ww; P0 = P0t(idx).*ow + P0t(idx+1).*ww;
A1 = A1t(idx).*ow + A1t(idx+1).*ww; C1 = C1t(idx).*ow + C1t(idx+1).*ww; P1 = P1t(idx).*ow + P1t(idx+1).*ww;
Hph = P0;
Hiq = (A0 + s_floor*P0.*C0) ./ (1 + s_floor*C0);
Hw1 = (A0 + s_floor*P0.*C0 + P0.*ivd) ./ (1 + s_floor*C0 + ivd);
Huq = (A1 + s_floor*P1.*C1 + P1.*ivd) ./ (1 + s_floor*C1 + ivd);
end
