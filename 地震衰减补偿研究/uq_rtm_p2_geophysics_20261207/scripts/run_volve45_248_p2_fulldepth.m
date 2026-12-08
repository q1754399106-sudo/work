function run_volve45_248_p2_fulldepth(mode, nthreads)
% WP-3: Volve 4-45 Hz FULL 248-Shot (6.25 m, 165 freqs, df=0.25 Hz)
%       True 2D Factored-Eikonal SoftDSA_Bent_v2 Full-Depth Streaming Rerun
%   Addresses peer-review M1, M3, M5e, M6, M7 & P1_G5/P1_G6:
%     - Unified 2D factored-eikonal traveltime F_T & factored t* F_ts (removes 1st-order source singularity)
%     - 4 geometries: str (DSA_Str), sstr (SoftDSA_Str), b2 (DSA_Bent_v2), sb2 (SoftDSA_Bent_v2)
%       ALL built with exact w-weighted median tstar_anc (0.0000% overburden clipping across full depth!)
%     - Strictly INDEPENDENT half-dataset iv_eb & PSAE for Balanced Paired (P1/P2) and Source-Array
%       (Odd/Even) split-half coherence (fixes M5e!), alongside shared full-248-shot control!
%     - Fair 20 dB deterministic cap W1b20 + UQW1b20 + mean-unbiased UQWSym20_MU (M1, M6)
%     - Zero-well-leakage data-driven Q_eff (Full OLS/Huber + P1->P2 cross-validated + 8-block spatial CV
%       + blue-reflectivity color sensitivity) + Multi-Q sweep + Real-data FreqNormLap ablation (M3)
%     - Exact legacy overburden Smile_Frac zero-drift check on untouched fld45_248/p1_248 cache (P2_G7)
%     - Resumable per-frequency atomic checkpoints (-v6); peak RAM <= 6.5 GB (31-shot chunks).
%
%   Usage:
%     run_volve45_248_p2_fulldepth('prep_geom')
%     run_volve45_248_p2_fulldepth('pass1')
%     run_volve45_248_p2_fulldepth('pass2')
%     run_volve45_248_p2_fulldepth('all')

if nargin < 1 || isempty(mode),     mode = 'all'; end
if nargin < 2 || isempty(nthreads), nthreads = 10; end
maxNumCompThreads(nthreads);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
addpath(here);
core = uq_rtm_p2_core();
cfg  = core.default_cfg('field_obc');

% Strictly READ-ONLY historical caches (never written to!)
cache248_ro = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
p1_ro       = 'D:\tmp_uqrtm_geophys_20261126\p1_248';
well_dir_ro = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
leg_json_ro = 'c:\Users\qq175\Downloads\研究\uq_rtm_geophysics_20261126\results\goal_volve45_248shot_v3.json';

% Isolated P2 cache on D: (268 GB free)
p2_dir = 'D:\tmp_uqrtm_p2_geophysics_20261207\volve45_248';
p1_dir = fullfile(p2_dir, 'p1_165');
if ~isfolder(p2_dir), mkdir(p2_dir); end
if ~isfolder(p1_dir), mkdir(p1_dir); end

if strcmp(mode, 'prep_geom') || strcmp(mode, 'all')
    do_prep_geom(cache248_ro, p1_ro, p2_dir, core, cfg);
end
if strcmp(mode, 'pass1') || strcmp(mode, 'all')
    do_pass1(cache248_ro, p2_dir, p1_dir, core, cfg);
end
if strcmp(mode, 'pass2') || strcmp(mode, 'all')
    do_pass2(cache248_ro, p1_ro, well_dir_ro, leg_json_ro, p2_dir, p1_dir, res_dir, core, cfg);
end
end

%% ========================================================================
%  STAGE 1: Factored-Eikonal T & t* + 4 Unified Full-Depth Geometries
%  ========================================================================
function do_prep_geom(cache248_ro, p1_ro, p2_dir, core, cfg)
mu_file = fullfile(p2_dir, 'mu_info_p2_248.mat');
gnames = {'str', 'sstr', 'b2', 'sb2'};
all_ok = isfile(mu_file) && all(cellfun(@(g) isfile(fullfile(p2_dir, ['w_' g '.bin'])) && isfile(fullfile(p2_dir, ['ts_' g '.bin'])), gnames));
if all_ok
    fprintf('[Volve45 P2 prep_geom] All factored-eikonal binaries & mu_info already exist.\n');
    return;
end
t0 = tic;
P = load_fld_ro_meta(cache248_ro);
ns = P.nshot; nf = numel(P.f);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
nin = numel(Zi);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
anc_mask = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
res_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
ovb_mask = (Zin >= cfg.ovb_z_m(1) & Zin <= cfg.ovb_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
am = anc_mask(:); rm = res_mask(:); om_z = ovb_mask(:);

% 1) Additive-factored eikonal T & t* (248 shots on 641x1073, resumable)
ft_file = fullfile(p2_dir, 'F_T_factored_248.mat');
fq_file = fullfile(p2_dir, 'F_ts_factored_248.mat');
s_mig = 1.0 ./ P.vmig;
if isfile(ft_file)
    ST = load(ft_file, 'F_T'); F_T = ST.F_T; clear ST
else
    fprintf('[Volve45 P2] Computing 248-shot additive-factored eikonal F_T (%dx%d)...\n', P.nz, P.nx);
    te = tic;
    F_T = zeros(P.nz, P.nx, ns, 'single');
    for k = 1:ns
        F_T(:,:,k) = single(core.eikonal_factored(s_mig, P.dx, P.src_iz(k), P.src_ix(k), 6));
        if mod(k, 31) == 0 || k == 1 || k == ns
            fprintf('  F_T shot %3d/%d (%.1f min)\n', k, ns, toc(te)/60);
        end
    end
    tmpf = [ft_file '.tmp']; save(tmpf, 'F_T', '-v7.3', '-mat'); movefile(tmpf, ft_file, 'f');
end
if isfile(fq_file)
    SQ = load(fq_file, 'F_ts'); F_ts = SQ.F_ts; clear SQ
else
    fprintf('[Volve45 P2] Computing 248-shot additive-factored eikonal F_ts (Q=120, Inf in water)...\n');
    te = tic;
    Qm = 120.0 * ones(P.nz, P.nx); Qm(P.vp < 1500.0) = Inf;
    F_ts = zeros(P.nz, P.nx, ns, 'single');
    for k = 1:ns
        F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Qm, P.dx, P.src_iz(k), P.src_ix(k), 0.5, 6));
        if mod(k, 31) == 0 || k == 1 || k == ns
            fprintf('  F_ts shot %3d/%d (%.1f min)\n', k, ns, toc(te)/60);
        end
    end
    tmpf = [fq_file '.tmp']; save(tmpf, 'F_ts', '-v7.3', '-mat'); movefile(tmpf, fq_file, 'f');
end

% 2) Blind dip from full 248-shot unaliased acoustic R0 (zero Q/well circularity)
fprintf('[Volve45 P2] Summing read-only 248-shot acoustic I_raw_f for blind dip estimation...\n');
R0_sum = zeros(nin, 1, 'double');
for jf = 1:nf
    Dr = load(fullfile(p1_ro, sprintf('f_%03d.mat', jf)), 'I_raw_f');
    R0_sum = R0_sum + double(Dr.I_raw_f);
end
R0_2d = core.prep_image(R0_sum, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
clear R0_sum
[phi_eff, c_st, phi_raw] = core.blind_dip(R0_2d, P.dx, cfg.dip_sigma_m, cfg.dip_cap_deg);
phi_soft = core.soft_dip_shrinkage(phi_raw, c_st, cfg.soft_phi0_deg);
dip_meta = struct( ...
    'res_med_abs_phi_eff_deg',  median(abs(rad2deg(phi_eff(res_mask)))), ...
    'res_p90_abs_phi_eff_deg',  prctile(abs(rad2deg(phi_eff(res_mask))), 90), ...
    'res_med_abs_phi_soft_deg', median(abs(rad2deg(phi_soft(res_mask)))), ...
    'res_p90_abs_phi_soft_deg', prctile(abs(rad2deg(phi_soft(res_mask))), 90), ...
    'res_med_coh',              median(c_st(res_mask)));
fprintf('  Dip (Res): phi_eff med=%.2f/p90=%.2f deg | phi_soft med=%.2f/p90=%.2f deg | coh=%.3f\n', ...
    dip_meta.res_med_abs_phi_eff_deg, dip_meta.res_p90_abs_phi_eff_deg, ...
    dip_meta.res_med_abs_phi_soft_deg, dip_meta.res_p90_abs_phi_soft_deg, dip_meta.res_med_coh);

% Exact shot split-half masks sorted by src_x (identical to v3/P1!)
[~, shot_ord] = sort(P.src_x);
odd_mask   = false(1, ns); odd_mask(shot_ord(1:2:ns))  = true;
even_mask  = false(1, ns); even_mask(shot_ord(2:2:ns)) = true;
pair1_mask = false(1, ns); pair1_mask([shot_ord(1:4:ns); shot_ord(2:4:ns)]) = true;
pair2_mask = false(1, ns); pair2_mask([shot_ord(3:4:ns); shot_ord(4:4:ns)]) = true;

rx = P.x(P.rec_ix);
xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
z_src_v = P.z(P.src_iz);
z_rec_0 = 90.0;

mu_info = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig};
    fprintf('[Volve45 P2] Building full-depth geometry [%s] (248 shots, w-weighted tstar_anc)...\n', gn);
    tg = tic;
    switch gn
        case 'str'
            [w, TS] = core.build_dsa_str(Xin(:), Zin(:), z_src_v, z_rec_0, P.src_x, xr_lo, xr_hi, phi_eff(:),  F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
        case 'sstr'
            [w, TS] = core.build_dsa_str(Xin(:), Zin(:), z_src_v, z_rec_0, P.src_x, xr_lo, xr_hi, phi_soft(:), F_ts, Zi(:), Xi(:), P.nz, P.nx, cfg);
        case 'b2'
            [w, TS] = core.build_dsa_bent_v2(P.vmig, P, z_src_v, z_rec_0, P.src_x, xr_lo, xr_hi, phi_eff,  c_st, F_T, F_ts, cfg);
        case 'sb2'
            [w, TS] = core.build_dsa_bent_v2(P.vmig, P, z_src_v, z_rec_0, P.src_x, xr_lo, xr_hi, phi_soft, c_st, F_T, F_ts, cfg);
    end
    tanc_old = median(double(TS(am, :)), 'all');
    tanc_new = core.weighted_median(TS(am, :), w(am, :), cfg.w_floor);
    tres_wm  = core.weighted_median(TS(rm, :), w(rm, :), cfg.w_floor);
    TS_rel   = max(TS - single(tanc_new), single(0.0));
    clear TS

    ovb_clip = mean(TS_rel(om_z, :) <= 0.0, 'all');
    res_clip = mean(TS_rel(rm, :)   <= 0.0, 'all');
    ne_fn = @(W) double(median(sum(double(W(rm,:)), 2).^2 ./ max(sum(double(W(rm,:)).^2, 2), 1e-12)));
    ws_full = max(sum(w, 2), single(1e-12));
    ws_p1   = max(sum(w(:, pair1_mask), 2), single(1e-12));
    ws_p2   = max(sum(w(:, pair2_mask), 2), single(1e-12));
    ws_o    = max(sum(w(:, odd_mask),   2), single(1e-12));
    ws_e    = max(sum(w(:, even_mask),  2), single(1e-12));

    mu_info.(gn) = struct( ...
        'mu',         sum(w .* TS_rel, 2) ./ ws_full, ...
        'mu_p1',      sum(w(:, pair1_mask) .* TS_rel(:, pair1_mask), 2) ./ ws_p1, ...
        'mu_p2',      sum(w(:, pair2_mask) .* TS_rel(:, pair2_mask), 2) ./ ws_p2, ...
        'mu_odd',     sum(w(:, odd_mask)   .* TS_rel(:, odd_mask),   2) ./ ws_o, ...
        'mu_even',    sum(w(:, even_mask)  .* TS_rel(:, even_mask),  2) ./ ws_e, ...
        'n_eff',      ne_fn(w), ...
        'n_eff_p1',   ne_fn(w(:, pair1_mask)), ...
        'n_eff_p2',   ne_fn(w(:, pair2_mask)), ...
        'n_eff_odd',  ne_fn(w(:, odd_mask)), ...
        'n_eff_even', ne_fn(w(:, even_mask)), ...
        'tanc_old_unw_ms',  tanc_old * 1e3, ...
        'tanc_new_wmed_ms', tanc_new * 1e3, ...
        'tres_wmed_ms',     tres_wm  * 1e3, ...
        'dt_res_new_ms',    (tres_wm - tanc_new) * 1e3, ...
        'ovb_clip_frac',    ovb_clip, ...
        'res_clip_frac',    res_clip, ...
        'max_ts',           double(max(TS_rel(:))));

    wb = fullfile(p2_dir, ['w_'  gn '.bin']); tb = fullfile(p2_dir, ['ts_' gn '.bin']);
    fid = fopen([wb '.tmp'], 'w'); fwrite(fid, w, 'single'); fclose(fid); movefile([wb '.tmp'], wb, 'f');
    fid = fopen([tb '.tmp'], 'w'); fwrite(fid, TS_rel, 'single'); fclose(fid); movefile([tb '.tmp'], tb, 'f');
    clear w TS_rel
    fprintf('  [%4s] %.1fs | n_eff=%.1f | tanc: %.3f->%.3f ms | dt_res=%.3f ms | ovb_clip=%.6f\n', ...
        gn, toc(tg), mu_info.(gn).n_eff, tanc_old*1e3, tanc_new*1e3, (tres_wm-tanc_new)*1e3, ovb_clip);
end
tmpf = [mu_file '.tmp'];
save(tmpf, 'mu_info', 'dip_meta', 'odd_mask', 'even_mask', 'pair1_mask', 'pair2_mask', '-v7.3', '-mat');
movefile(tmpf, mu_file, 'f');
fprintf('[Volve45 P2 prep_geom] Done in %.1f min!\n', toc(t0)/60);
end

%% ========================================================================
%  STAGE 2: Single-Pass 165-Freq Zero-Swap Streaming Helmholtz (31-shot chunks)
%  ========================================================================
function do_pass1(cache248_ro, p2_dir, p1_dir, core, cfg)
P = load_fld_ro_full(cache248_ro);
ns = P.nshot; N = P.nz * P.nx; nf = numel(P.f);
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin  = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
irec = sub2ind([P.nz P.nx], P.rec_iz, P.rec_ix);
isrc = sub2ind([P.nz P.nx], P.src_iz, P.src_ix);

SM = load(fullfile(p2_dir, 'mu_info_p2_248.mat'), 'mu_info', 'odd_mask', 'even_mask', 'pair1_mask', 'pair2_mask');
mu_info = SM.mu_info; odd_mask = SM.odd_mask; even_mask = SM.even_mask;
pair1_mask = SM.pair1_mask; pair2_mask = SM.pair2_mask; clear SM

[sgn_b1, ~]   = core.make_block_signs(P.shot_of, P.rec_ix, ns, 1,   cfg.flip_seed);
[~, sgn_b300] = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b1   = single(sgn_b1(:));
sgn_b300 = single(sgn_b300(:).');

gnames  = {'str', 'sstr', 'b2', 'sb2'};
sh_gset = {'str', 'sstr', 'sb2'}; % full independent-half split-half accumulators (fixes M5e!)
n_done  = sum(arrayfun(@(j) isfile(fullfile(p1_dir, sprintf('f_%03d.mat', j))), 1:nf));
fprintf('=== Volve 4-45 Hz 248-Shot P2 Pass 1 (%d/%d cached, 31-shot streaming) ===\n', n_done, nf);
t_all = tic;

for jf = 1:nf
    f = P.f(jf);
    p1f = fullfile(p1_dir, sprintf('f_%03d.mat', jf));
    if isfile(p1f), continue; end
    t0 = tic;
    [L, U, Pp, Qq, R] = lu(core.helm_op_visco(P.vmig, P.vmig, f, P));
    t_lu = toc(t0);

    I_raw_f = zeros(nin, 1, 'single');
    S_out = struct('f', f);
    fids_w = zeros(1, numel(gnames)); fids_t = zeros(1, numel(gnames));
    for ig = 1:numel(gnames)
        gn = gnames{ig};
        S_out.(['J0_'  gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J1_'  gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['If1_' gn]) = zeros(nin, 1, 'single');
        S_out.(['If3_' gn]) = zeros(nin, 1, 'single');
        if ismember(gn, sh_gset)
            for suf = {'p1','p2','o','e'}
                sf = suf{1};
                S_out.(['J0'  sf '_' gn]) = complex(zeros(nin, 1, 'single'));
                S_out.(['J1'  sf '_' gn]) = complex(zeros(nin, 1, 'single'));
                S_out.(['If1' sf '_' gn]) = zeros(nin, 1, 'single');
                S_out.(['If3' sf '_' gn]) = zeros(nin, 1, 'single');
            end
        end
        fids_w(ig) = fopen(fullfile(p2_dir, ['w_'  gn '.bin']), 'r');
        fids_t(ig) = fopen(fullfile(p2_dir, ['ts_' gn '.bin']), 'r');
    end

    w_src_fac = -P.W(jf) / P.dx^2;
    w2_fac    = single((2 * pi * f)^2);
    inv_dx2   = 1.0 / P.dx^2;
    D_jf      = P.D(:, jf);
    D_jf_b1   = D_jf .* sgn_b1;
    chk = 31; % 8 x 31 = 248 shots (<= 6.5 GB peak RAM)
    t_back = 0.0; t_geom = 0.0;

    for c0 = 1:chk:ns
        tb0 = tic;
        sh = c0 : min(c0 + chk - 1, ns); nc_s = numel(sh);
        bs = zeros(N, nc_s);
        bs(sub2ind([N nc_s], isrc(sh), (1:nc_s)')) = w_src_fac;
        u_c = Qq * (U \ (L \ (Pp * (R \ bs))));
        Us_c = conj(single(u_c(lin, :))) * w2_fac;
        clear bs u_c

        tr_m = (P.shot_of >= sh(1)) & (P.shot_of <= sh(end));
        loc_col = sub2ind([N nc_s], irec(tr_m), P.shot_of(tr_m) - sh(1) + 1);
        br = zeros(N, nc_s); br(loc_col) = double(D_jf(tr_m));
        v_c = -(R \ (Pp' * (L' \ (U' \ (Qq' * br))))) * inv_dx2;
        V_c = single(v_c(lin, :));
        clear br v_c

        bf = zeros(N, nc_s); bf(loc_col) = double(D_jf_b1(tr_m));
        vf_c = -(R \ (Pp' * (L' \ (U' \ (Qq' * bf))))) * inv_dx2;
        Vf1_c = single(vf_c(lin, :));
        clear bf vf_c
        t_back = t_back + toc(tb0);

        tg0 = tic;
        Cs_c  = Us_c .* V_c;
        Cf1_c = real(Us_c .* Vf1_c);
        clear Us_c V_c Vf1_c
        I_raw_f = I_raw_f + real(sum(Cs_c, 2));

        om  = odd_mask(sh);   em  = even_mask(sh);
        p1m = pair1_mask(sh); p2m = pair2_mask(sh);
        s3_c = sgn_b300(sh);

        for ig = 1:numel(gnames)
            gn = gnames{ig};
            w_c  = fread(fids_w(ig), [nin, nc_s], '*single');
            ts_c = fread(fids_t(ig), [nin, nc_s], '*single');
            wc   = w_c .* Cs_c;
            wf1  = w_c .* Cf1_c;
            wf3  = real(wc) .* s3_c;
            S_out.(['J0_'  gn]) = S_out.(['J0_'  gn]) + sum(wc, 2);
            S_out.(['J1_'  gn]) = S_out.(['J1_'  gn]) + sum((ts_c - mu_info.(gn).mu) .* wc, 2);
            S_out.(['If1_' gn]) = S_out.(['If1_' gn]) + sum(wf1, 2);
            S_out.(['If3_' gn]) = S_out.(['If3_' gn]) + sum(wf3, 2);
            if ismember(gn, sh_gset)
                if any(p1m)
                    S_out.(['J0p1_'  gn]) = S_out.(['J0p1_'  gn]) + sum(wc(:, p1m), 2);
                    S_out.(['J1p1_'  gn]) = S_out.(['J1p1_'  gn]) + sum((ts_c(:, p1m) - mu_info.(gn).mu_p1) .* wc(:, p1m), 2);
                    S_out.(['If1p1_' gn]) = S_out.(['If1p1_' gn]) + sum(wf1(:, p1m), 2);
                    S_out.(['If3p1_' gn]) = S_out.(['If3p1_' gn]) + sum(wf3(:, p1m), 2);
                end
                if any(p2m)
                    S_out.(['J0p2_'  gn]) = S_out.(['J0p2_'  gn]) + sum(wc(:, p2m), 2);
                    S_out.(['J1p2_'  gn]) = S_out.(['J1p2_'  gn]) + sum((ts_c(:, p2m) - mu_info.(gn).mu_p2) .* wc(:, p2m), 2);
                    S_out.(['If1p2_' gn]) = S_out.(['If1p2_' gn]) + sum(wf1(:, p2m), 2);
                    S_out.(['If3p2_' gn]) = S_out.(['If3p2_' gn]) + sum(wf3(:, p2m), 2);
                end
                if any(om)
                    S_out.(['J0o_'  gn]) = S_out.(['J0o_'  gn]) + sum(wc(:, om), 2);
                    S_out.(['J1o_'  gn]) = S_out.(['J1o_'  gn]) + sum((ts_c(:, om) - mu_info.(gn).mu_odd) .* wc(:, om), 2);
                    S_out.(['If1o_' gn]) = S_out.(['If1o_' gn]) + sum(wf1(:, om), 2);
                    S_out.(['If3o_' gn]) = S_out.(['If3o_' gn]) + sum(wf3(:, om), 2);
                end
                if any(em)
                    S_out.(['J0e_'  gn]) = S_out.(['J0e_'  gn]) + sum(wc(:, em), 2);
                    S_out.(['J1e_'  gn]) = S_out.(['J1e_'  gn]) + sum((ts_c(:, em) - mu_info.(gn).mu_even) .* wc(:, em), 2);
                    S_out.(['If1e_' gn]) = S_out.(['If1e_' gn]) + sum(wf1(:, em), 2);
                    S_out.(['If3e_' gn]) = S_out.(['If3e_' gn]) + sum(wf3(:, em), 2);
                end
            end
            clear w_c ts_c wc wf1 wf3
        end
        clear Cs_c Cf1_c
        t_geom = t_geom + toc(tg0);
    end
    for ig = 1:numel(gnames), fclose(fids_w(ig)); fclose(fids_t(ig)); end
    clear L U Pp Qq R
    S_out.I_raw_f = I_raw_f;
    tmpf = [p1f '.tmp'];
    save(tmpf, '-struct', 'S_out', '-v6', '-mat');
    movefile(tmpf, p1f, 'f');
    clear S_out
    if mod(jf, 5) == 0 || jf <= 3 || jf == nf
        fprintf('  Pass1 f=%5.2f Hz (%3d/%d): %.1fs (lu=%.1f, back=%.1f, geom=%.1f) | wall=%.1f min\n', ...
            f, jf, nf, toc(t0), t_lu, t_back, t_geom, toc(t_all)/60);
    end
end
fprintf('=== Volve 4-45 Hz P2 Pass 1 COMPLETE (%.2f h) ===\n', toc(t_all)/3600);
end

%% ========================================================================
%  STAGE 3: Zero-Well-Leakage Blind Q_eff + Independent Split-Half + P2_G7
%  ========================================================================
function do_pass2(cache248_ro, p1_ro, well_dir_ro, leg_json_ro, p2_dir, p1_dir, res_dir, core, cfg)
t_all = tic;
P = load_fld_ro_meta(cache248_ro);
ns = P.nshot; nf = numel(P.f); f_run = P.f; f_mid = 25.0;
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in); nin = numel(Zin);
vmig_in_2d = P.vmig(P.in{1}, P.in{2});
wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
anc_mask  = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
rm = wres_mask(:); am = anc_mask(:);
wz_res = (z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_mid = (z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));

SM = load(fullfile(p2_dir, 'mu_info_p2_248.mat'), 'mu_info', 'dip_meta');
mu_info = SM.mu_info; dip_meta = SM.dip_meta; clear SM

gnames = {'str', 'sstr', 'b2', 'sb2'};
sh_gset = {'str', 'sstr', 'sb2'};
pr_dir = fullfile(p2_dir, 'priors_v6');
if ~isfolder(pr_dir), mkdir(pr_dir); end

fprintf('=== Volve 4-45 Hz 248-Shot P2 Pass 2A: Full + Strictly Independent-Half EBv2 Priors ===\n');
psae_map = struct(); w_eb_meta = struct();
tasks = {};
for ig = 1:numel(gnames)
    gn = gnames{ig};
    tasks{end+1} = {gn, '', mu_info.(gn).n_eff}; %#ok<AGROW>
    if ismember(gn, sh_gset)
        tasks{end+1} = {gn, 'p1', mu_info.(gn).n_eff_p1}; %#ok<AGROW>
        tasks{end+1} = {gn, 'p2', mu_info.(gn).n_eff_p2}; %#ok<AGROW>
        tasks{end+1} = {gn, 'o',  mu_info.(gn).n_eff_odd}; %#ok<AGROW>
        tasks{end+1} = {gn, 'e',  mu_info.(gn).n_eff_even}; %#ok<AGROW>
    end
end
for it = 1:numel(tasks)
    gn = tasks{it}{1}; sf = tasks{it}{2}; ne = tasks{it}{3};
    tag = [gn '_' sf]; if isempty(sf), tag = [gn '_full']; end
    pf = fullfile(pr_dir, ['pr_' tag '.mat']);
    if isfile(pf)
        SP = load(pf, 'psae', 'med_w_eb', 'mean_w_eb');
        psae_map.(tag) = SP.psae; w_eb_meta.(tag) = struct('med', SP.med_w_eb, 'mean', SP.mean_w_eb);
        continue;
    end
    j0k = ['J0' sf '_' gn]; f1k = ['If1' sf '_' gn]; f3k = ['If3' sf '_' gn];
    Ia = zeros(nin, nf, 'single'); F1 = Ia; F3 = Ia; S_anc = zeros(1, nf);
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), j0k, f1k, f3k);
        Ir = real(D.(j0k)); Ia(:,jf) = Ir; F1(:,jf) = D.(f1k); F3(:,jf) = D.(f3k);
        S_anc(jf) = rms(double(Ir(am)));
    end
    [iv1, iv3] = core.band_inv_snr_hann(Ia, F1, F3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [iv_eb, w_eb, ~] = core.est_eb_v2(iv1, iv3, ne, 1e-3);
    psae = core.fit_psae_variants(f_run, S_anc, [6.0, 38.0], f_mid);
    med_w_eb = double(median(w_eb)); mean_w_eb = double(mean(w_eb));
    clear Ia F1 F3 iv1 iv3
    tmpf = [pf '.tmp']; save(tmpf, 'iv_eb', 'w_eb', 'psae', 'med_w_eb', 'mean_w_eb', 'S_anc', '-v6', '-mat'); movefile(tmpf, pf, 'f');
    clear iv_eb
    psae_map.(tag) = psae; w_eb_meta.(tag) = struct('med', med_w_eb, 'mean', mean_w_eb);
    fprintf('  [Prior %-10s] n_eff=%5.1f | med_w_EB=%.3f | beta1=%+.5f\n', tag, ne, med_w_eb, psae.beta1_raw);
end

%% Zero-Well-Leakage Blind Q_eff Estimation (BEFORE loading well_F-5.bin / well_F-14.bin!)
q0 = 120.0;
dt_res_sb2 = mu_info.sb2.dt_res_new_ms * 1e-3;
S_res_full = zeros(1, nf); S_res_p1 = zeros(1, nf); S_res_p2 = zeros(1, nf);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J0p1_sb2', 'J0p2_sb2');
    S_res_full(jf) = rms(psae_map.sb2_full.W_psae1(jf) * double(real(D.J0_sb2(rm))));
    S_res_p1(jf)   = rms(psae_map.sb2_p1.W_psae1(jf)   * double(real(D.J0p1_sb2(rm))));
    S_res_p2(jf)   = rms(psae_map.sb2_p2.W_psae1(jf)   * double(real(D.J0p2_sb2(rm))));
end
q_est_full = core.est_q_eff_spectral_ratio(f_run, S_res_full, dt_res_sb2, q0, [6.0, 38.0], [30.0, 600.0], [0.0, 0.15, 0.28]);
q_est_p1   = core.est_q_eff_spectral_ratio(f_run, S_res_p1,   dt_res_sb2, q0, [6.0, 38.0], [30.0, 600.0], [0.0, 0.15, 0.28]);
q_est_p2   = core.est_q_eff_spectral_ratio(f_run, S_res_p2,   dt_res_sb2, q0, [6.0, 38.0], [30.0, 600.0], [0.0, 0.15, 0.28]);
q_eff_ols  = q_est_full.Q_eff_ols;
q_eff_hub  = q_est_full.Q_eff_huber;
fprintf('  [Blind Q_eff 4-45 Hz] Full OLS=%.1f Huber=%.1f | P1 OLS=%.1f | P2 OLS=%.1f | blue[0,.15,.28]=[%.1f,%.1f,%.1f]\n', ...
    q_eff_ols, q_eff_hub, q_est_p1.Q_eff_ols, q_est_p2.Q_eff_ols, ...
    q_est_full.Q_eff_blue_sens(1), q_est_full.Q_eff_blue_sens(2), q_est_full.Q_eff_blue_sens(3));

% Cross-validated P1 -> P2 slope flattening on independent P2 half (strictly using P2's own iv_eb & PSAE!)
ms_base = [0.6, 0.85, 1.0, 1.2, 1.4];
s70 = single(core.gain_s_exact(70)); s20 = single(core.gain_s_exact(20));
max_ts_all = max([mu_info.str.max_ts, mu_info.sstr.max_ts, mu_info.b2.max_ts, mu_info.sb2.max_ts]);
min_m_all  = min(ms_base) * min(1.0, 80.0 / q0);
xg = single(linspace(0, 1.05 * max_ts_all / min_m_all + 1e-6, 1601));
fm = (f_run >= 6.0 & f_run <= 38.0); f_hf = (f_run >= 28.0 & f_run <= 40.0);

SP2 = load(fullfile(pr_dir, 'pr_sb2_p2.mat'), 'iv_eb'); iv_sb2_p2 = SP2.iv_eb; clear SP2
m_p1_to_p2 = q_est_p1.Q_eff_ols / q0;
s_p2_sym20 = zeros(1, nf); s_p2_uq1 = zeros(1, nf); s_p2_w20 = zeros(1, nf);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0p2_sb2', 'J1p2_sb2');
    wp = psae_map.sb2_p2.W_psae1(jf);
    j0 = D.J0p2_sb2(rm); j1 = D.J1p2_sb2(rm); mr = mu_info.sb2.mu_p2(rm); iv = iv_sb2_p2(rm, jf);
    s_p2_sym20(jf) = rms(wp * double(core.eval_2moment_rel(j0, j1, mr, iv, f_run(jf), m_p1_to_p2, cfg.sig, 0.50, 25.0, xg, s20)));
    s_p2_uq1(jf)   = rms(wp * double(core.eval_2moment_rel(j0, j1, mr, iv, f_run(jf), m_p1_to_p2, cfg.sig, 0.00, 25.0, xg, s70)));
    s_p2_w20(jf)   = rms(wp * double(core.eval_2moment_rel(j0, j1, mr, iv, f_run(jf), m_p1_to_p2, 0.0,     0.00, 25.0, xg, s20)));
end
clear iv_sb2_p2
p_eq = polyfit(f_run(fm), log(max(S_res_p2(fm), 1e-30)), 1);
p_s2 = polyfit(f_run(fm), log(max(s_p2_sym20(fm), 1e-30)), 1);
p_u1 = polyfit(f_run(fm), log(max(s_p2_uq1(fm), 1e-30)), 1);
p_w2 = polyfit(f_run(fm), log(max(s_p2_w20(fm), 1e-30)), 1);
cv_p1_p2 = struct( ...
    'Q_train_P1_ols', q_est_p1.Q_eff_ols, 'Q_test_P2_ols', q_est_p2.Q_eff_ols, ...
    'P2_slope_R0_Eq', p_eq(1), 'P2_slope_UQWSym20', p_s2(1), 'P2_slope_UQW1b', p_u1(1), 'P2_slope_W1b20', p_w2(1), ...
    'P2_flatten_frac_UQWSym20', (abs(p_eq(1)) - abs(p_s2(1))) / max(abs(p_eq(1)), 1e-12), ...
    'P2_flatten_frac_UQW1b',    (abs(p_eq(1)) - abs(p_u1(1))) / max(abs(p_eq(1)), 1e-12), ...
    'P2_G_HF_UQWSym20', median(s_p2_sym20(f_hf) ./ max(S_res_p2(f_hf), 1e-30)), ...
    'P2_G_HF_UQW1b',    median(s_p2_uq1(f_hf)   ./ max(S_res_p2(f_hf), 1e-30)));
fprintf('  [CV P1->P2] Q_P1=%.1f -> P2 slope %+.5f -> Sym20 %+.5f (flat=%.1f%%, G_HF=%.3fx)\n', ...
    q_est_p1.Q_eff_ols, p_eq(1), p_s2(1), cv_p1_p2.P2_flatten_frac_UQWSym20*100, cv_p1_p2.P2_G_HF_UQWSym20);

%% Load Well Logs Strictly AFTER Blind Q_eff Estimation (Zero Leak!)
vr   = median(vmig_in_2d(wz_res, wx_res), 'all');
kfix = 2.0 * [8.0, 40.0] / vr * 1000.0;
w5   = core.load_well(fullfile(well_dir_ro, 'well_F-5.bin'),  z_in, x_in);
w14  = core.load_well(fullfile(well_dir_ro, 'well_F-14.bin'), z_in, x_in);
rb5_fix  = core.bp_z(w5.rw,  w5.dzw,  kfix(1), kfix(2));
rb14_fix = core.bp_z(w14.rw, w14.dzw, kfix(1), kfix(2));

% Precompute kr0 from RAW_R0_248
raw_r0_stack = zeros(nin, 1, 'double');
for jf = 1:nf
    Dr = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f');
    raw_r0_stack = raw_r0_stack + double(Dr.I_raw_f);
end
A_r0_prep = core.prep_image(raw_r0_stack, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[kr0, ~] = core.res_band(A_r0_prep(wz_res, wx_res), P.dx, 512);
rb5_r0 = core.bp_z(w5.rw, w5.dzw, kr0(1), kr0(2));
clear raw_r0_stack A_r0_prep

%% Evaluate Full 248-Shot Suites at (1) Nominal Q=120 and (2) Blind Q_eff_ols (Full-Depth!)
[suite_q120, plot_imgs_120] = eval_v45_suite(120.0, ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, ...
    rm, wz_res, wx_res, wz_mid, fm, f_hf, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, xg, s70, s20, core, true);
[suite_qeff, plot_imgs_qeff] = eval_v45_suite(q_eff_ols, ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, ...
    rm, wz_res, wx_res, wz_mid, fm, f_hf, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, xg, s70, s20, core, true);

%% Strictly INDEPENDENT-HALF Split-Half Coherence (Primary, fixes M5e!) + Shared Control
fprintf('=== Pass 2C: Independent-Half & Shared-Prior Split-Half Coherence (Paired & Array) ===\n');
sh_indep_q120 = eval_v45_splithalf(120.0,     ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, wz_res, wx_res, xg, s70, s20, core, true);
sh_share_q120 = eval_v45_splithalf(120.0,     ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, wz_res, wx_res, xg, s70, s20, core, false);
sh_indep_qeff = eval_v45_splithalf(q_eff_ols, ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, wz_res, wx_res, xg, s70, s20, core, true);

%% Multi-Q Sensitivity Sweep on SoftDSA_Bent_v2 (m=1 at each Q_nom)
fprintf('=== Pass 2D: Multi-Q Sensitivity Sweep (SoftDSA_Bent_v2) ===\n');
q_grid = unique(round([80, 100, 120, 160, 200, 250, 300, q_eff_ols, q_eff_hub], 2));
multi_q = eval_v45_multiq(q_grid, q0, p1_dir, pr_dir, psae_map.sb2_full.W_psae1, mu_info.sb2.mu, S_res_full, ...
    f_run, P, z_in, cfg, rm, wz_res, wx_res, wz_mid, fm, f_hf, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, xg, s70, s20, core);

%% Real-Data FreqNormLap Ablation on SoftDSA_Bent_v2 (closing M3!)
fprintf('=== Pass 2E: Real-Data FreqNormLap Ablation (SoftDSA_Bent_v2) ===\n');
lap_ab = eval_v45_lap_ablation(q_eff_ols, q0, p1_dir, mu_info.sb2, f_run, P, z_in, vmig_in_2d, cfg, ...
    am, rm, wz_res, wx_res, wz_mid, fm, f_hf, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, xg, s70, s20, core);

%% Exact Legacy Overburden Smile_Frac Zero-Drift Check (P2_G7) on Untouched fld45_248/p1_248
fprintf('=== Pass 2F: Legacy Overburden Smile_Frac Zero-Drift Verification (P2_G7) ===\n');
leg_check = eval_legacy_smile_repro(cache248_ro, p1_ro, leg_json_ro, P, z_in, cfg, am, wz_mid, wx_res, core);

% Save compact 2D reservoir/overburden image sections for publication plotting
save(fullfile(p2_dir, 'volve45_248_p2_plot_sections.mat'), 'z_in', 'x_in', 'plot_imgs_120', 'plot_imgs_qeff', ...
     'q_grid', 'multi_q', 'q_est_full', 'cv_p1_p2', '-v7.3');

% Compact geometry metadata (exclude giant pixel arrays mu)
gmeta = struct();
for ig = 1:numel(gnames)
    gn = gnames{ig}; m = mu_info.(gn);
    gmeta.(gn) = struct('n_eff', m.n_eff, 'n_eff_p1', m.n_eff_p1, 'n_eff_p2', m.n_eff_p2, ...
        'n_eff_odd', m.n_eff_odd, 'n_eff_even', m.n_eff_even, ...
        'tanc_old_unw_ms', m.tanc_old_unw_ms, 'tanc_new_wmed_ms', m.tanc_new_wmed_ms, ...
        'tres_wmed_ms', m.tres_wmed_ms, 'dt_res_new_ms', m.dt_res_new_ms, ...
        'ovb_clip_frac', m.ovb_clip_frac, 'res_clip_frac', m.res_clip_frac, 'max_ts', m.max_ts);
end
psae_meta = struct();
pfn = fieldnames(psae_map);
for i = 1:numel(pfn)
    psae_meta.(pfn{i}) = struct('beta1_raw', psae_map.(pfn{i}).beta1_raw, 'eff_tstar_ms', psae_map.(pfn{i}).eff_tstar_ms);
end

out = struct( ...
    'dataset', 'volve_4_45hz_248shot_p2_fulldepth', 'nshot', ns, 'n_freq', nf, 'f', f_run, 'm_rel', ms_base, ...
    'v_r', vr, 'kfix', kfix, 'kr0', kr0, 'tstar_solver', 'additive_factored_eikonal_central_fd', ...
    'dip_meta', dip_meta, 'geom_meta', gmeta, 'w_eb_meta', w_eb_meta, 'psae_meta', psae_meta, ...
    'blind_q_eff_full', q_est_full, 'blind_q_eff_p1', q_est_p1, 'blind_q_eff_p2', q_est_p2, ...
    'cv_p1_to_p2', cv_p1_p2, ...
    'suite_Q120_nominal', suite_q120, 'suite_Qeff_ols', suite_qeff, ...
    'split_half_indep_Q120', sh_indep_q120, 'split_half_shared_Q120', sh_share_q120, ...
    'split_half_indep_Qeff', sh_indep_qeff, ...
    'multi_Q_sweep', multi_q, 'freqnormlap_ablation', lap_ab, ...
    'legacy_overburden_repro_p2_g7', leg_check, ...
    'elapsed_s', toc(t_all));

fn_out = fullfile(res_dir, 'volve45_248_p2_fulldepth.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('=== Saved %s (%.1f min) ===\n', fn_out, out.elapsed_s/60);
end

%% ========================================================================
%  Pass 2 Helper Functions (Memory-Lean Streaming!)
%  ========================================================================
function [suite, pimgs] = eval_v45_suite(q_nom, ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, ...
    rm, wz_res, wx_res, wz_mid, fm, f_hf, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, xg, s70, s20, core, save_plot)
nf = numel(f_run); nin = P.nzi * P.nxi;
ms_eval = ms_base * (q_nom / 120.0); nm = numel(ms_eval); m1_idx = 3;
z_iv = zeros(nin, 1, 'single');

% Evaluate ONE geometry at a time to keep RAM < 3.5 GB!
suite = struct('Q_nom', q_nom, 'm_rel', ms_base, 'methods', struct(), 'res_slope', struct(), 'res_slope_by_m', struct(), 'G_HF_28_40', struct());
pimgs = struct();

% 1) RAW_R0
Img_raw = zeros(nin, 1); sp_raw = zeros(1, nf);
for jf = 1:nf
    Dr = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f');
    v = double(Dr.I_raw_f); Img_raw = Img_raw + v; sp_raw(jf) = rms(v(rm));
end
if save_plot, pimgs.RAW_R0 = single(core.prep_image(Img_raw, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m)); end
suite.methods.RAW_R0_248 = score_v45_single(Img_raw, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid);
p_r = polyfit(f_run(fm), log(max(sp_raw(fm), 1e-30)), 1);
suite.res_slope.RAW_R0_248 = p_r(1); suite.res_slope_by_m.RAW_R0_248 = p_r(1);
clear Img_raw

g_specs = { ...
    {'sb2', 'SoftDSA_Bent_v2', { ...
        {'R0',         'r0', 0,       0,    s70, false}, ...
        {'R0_Eq',      'eq', 0,       0,    s70, false}, ...
        {'PH',         'ph', 0,       0,    s70, false}, ...
        {'IQ70',       'iq', 0,       0,    s70, false}, ...
        {'W1b',        'op', 0,       0,    s70, false}, ...
        {'W1b20',      'op', 0,       0,    s20, false}, ...
        {'UQW1b',      'op', cfg.sig, 0.00, s70, false}, ...
        {'UQW1b20',    'op', cfg.sig, 0.00, s20, false}, ...
        {'UQWRel025',  'op', cfg.sig, 0.25, s70, false}, ...
        {'UQWSym',     'op', cfg.sig, 0.50, s70, false}, ...
        {'UQWSym20',   'op', cfg.sig, 0.50, s20, false}, ...
        {'UQWSym20_MU','op', cfg.sig, 0.50, s20, true}}}, ...
    {'b2', 'DSA_Bent_v2', { ...
        {'R0_Eq',      'eq', 0,       0,    s70, false}, ...
        {'UQW1b',      'op', cfg.sig, 0.00, s70, false}, ...
        {'UQWSym20',   'op', cfg.sig, 0.50, s20, false}}}, ...
    {'sstr', 'SoftDSA_Str', { ...
        {'R0_Eq',      'eq', 0,       0,    s70, false}, ...
        {'IQ70',       'iq', 0,       0,    s70, false}, ...
        {'W1b',        'op', 0,       0,    s70, false}, ...
        {'W1b20',      'op', 0,       0,    s20, false}, ...
        {'UQW1b',      'op', cfg.sig, 0.00, s70, false}, ...
        {'UQWSym20',   'op', cfg.sig, 0.50, s20, false}}}, ...
    {'str', 'DSA_Str', { ...
        {'R0',         'r0', 0,       0,    s70, false}, ...
        {'R0_Eq',      'eq', 0,       0,    s70, false}, ...
        {'W1b',        'op', 0,       0,    s70, false}, ...
        {'W1b20',      'op', 0,       0,    s20, false}, ...
        {'UQW1b',      'op', cfg.sig, 0.00, s70, false}, ...
        {'UQWSym20',   'op', cfg.sig, 0.50, s20, false}}}};

sp_ref_sb2 = [];
sp_store = struct('RAW_R0_248', sp_raw);
for ig = 1:numel(g_specs)
    gn = g_specs{ig}{1}; pref = g_specs{ig}{2}; ops = g_specs{ig}{3};
    SP = load(fullfile(pr_dir, ['pr_' gn '_full.mat']), 'iv_eb'); iv_mat = SP.iv_eb; clear SP
    weq = psae_map.([gn '_full']).W_psae1;
    muv = mu_info.(gn).mu;
    Img = struct(); sp_m = struct();
    for io = 1:numel(ops)
        on = ops{io}{1}; kind = ops{io}{2};
        nc = 1 + (nm - 1) * ~ismember(kind, {'r0','eq'});
        Img.(on) = zeros(nin, nc, 'double');
        sp_m.(on) = zeros(nc, nf);
    end
    for jf = 1:nf
        f = f_run(jf); wp = weq(jf);
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), ['J0_' gn], ['J1_' gn]);
        j0 = D.(['J0_' gn]); j1 = D.(['J1_' gn]); iv = iv_mat(:, jf);
        for io = 1:numel(ops)
            op = ops{io}; on = op{1}; kind = op{2};
            if strcmp(kind, 'r0')
                v = double(real(j0));
            elseif strcmp(kind, 'eq')
                v = wp * double(real(j0));
            else
                if strcmp(kind, 'ph'), ivu = Inf; elseif strcmp(kind, 'iq'), ivu = z_iv; else, ivu = iv; end
                v = wp * double(core.eval_2moment_rel(j0, j1, muv, ivu, f, ms_eval, op{3}, op{4}, 25.0, xg, op{5}, op{6}));
            end
            Img.(on) = Img.(on) + v;
            sp_m.(on)(:, jf) = sqrt(mean(v(rm, :).^2, 1))';
        end
    end
    clear iv_mat
    for io = 1:numel(ops)
        on = ops{io}{1}; kind = ops{io}{2};
        kn = [pref '_' on '_248'];
        if ismember(kind, {'ph','iq','op'}), kn = [pref '_' on '_25_248']; end
        suite.methods.(kn) = score_v45_single(Img.(on), core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid);
        nc = size(sp_m.(on), 1); c_ref = min(m1_idx, nc);
        sl_v = zeros(1, nc);
        for c = 1:nc
            pf = polyfit(f_run(fm), log(max(sp_m.(on)(c, fm), 1e-30)), 1);
            sl_v(c) = pf(1);
        end
        suite.res_slope.(kn) = sl_v(c_ref);
        suite.res_slope_by_m.(kn) = sl_v;
        sp_store.(kn) = sp_m.(on)(c_ref, :);
        if strcmp(gn, 'sb2') && strcmp(on, 'R0_Eq'), sp_ref_sb2 = sp_m.(on)(1, :); end
        if save_plot && strcmp(gn, 'sb2') && ismember(on, {'R0_Eq','W1b20','UQW1b','UQWSym20'})
            pimgs.(on) = single(core.prep_image(Img.(on)(:, c_ref), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m));
        end
    end
    clear Img
end
sfn = fieldnames(sp_store);
for i = 1:numel(sfn)
    kn = sfn{i};
    suite.G_HF_28_40.(kn) = median(sp_store.(kn)(f_hf) ./ max(sp_ref_sb2(f_hf), 1e-30));
end
fprintf('  [Q=%.1f] sb2 UQWSym20: F5=%.4f (L0=%+.3f) F14(60)=%+.3f Sm=%.2f%% sl=%+.5f G=%.2fx\n', ...
    q_nom, suite.methods.SoftDSA_Bent_v2_UQWSym20_25_248.F5_fix_mean, ...
    suite.methods.SoftDSA_Bent_v2_UQWSym20_25_248.F5_ZeroLag(m1_idx), ...
    suite.methods.SoftDSA_Bent_v2_UQWSym20_25_248.F14_60m_mean, ...
    suite.methods.SoftDSA_Bent_v2_UQWSym20_25_248.Smile_Frac(m1_idx)*100, ...
    suite.res_slope.SoftDSA_Bent_v2_UQWSym20_25_248, suite.G_HF_28_40.SoftDSA_Bent_v2_UQWSym20_25_248);
end

function sh_out = eval_v45_splithalf(q_nom, ms_base, p1_dir, pr_dir, psae_map, mu_info, f_run, P, z_in, cfg, wz_res, wx_res, xg, s70, s20, core, indep)
nf = numel(f_run); nin = P.nzi * P.nxi; ms_eval = ms_base * (q_nom / 120.0); nm = numel(ms_eval);
z_iv = zeros(nin, 1, 'single');
bands = {'full', 'mid', 'hf'};
sh_out = struct('paired', struct(), 'array', struct(), 'independent_half_priors', indep);
splits = {{'paired', 'p1', 'p2', 'mu_p1', 'mu_p2'}, {'array', 'o', 'e', 'mu_odd', 'mu_even'}};
ops_base = { ...
    {'R0_Eq',       'eq', 0,       0,    s70, false}, ...
    {'PH',          'ph', 0,       0,    s70, false}, ...
    {'IQ70',        'iq', 0,       0,    s70, false}, ...
    {'W1b',         'op', 0,       0,    s70, false}, ...
    {'W1b20',       'op', 0,       0,    s20, false}, ...
    {'UQW1b',       'op', cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',     'op', cfg.sig, 0.00, s20, false}, ...
    {'UQWRel025',   'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',      'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op', cfg.sig, 0.50, s20, true}};
g_list = {{'sb2','SoftDSA_Bent_v2', ops_base}, ...
          {'sstr','SoftDSA_Str',    ops_base([1 4 5 6 10])}, ...
          {'str','DSA_Str',         ops_base([1 4 5 6 10])}};

for ig = 1:numel(g_list)
    gn = g_list{ig}{1}; pref = g_list{ig}{2}; ops = g_list{ig}{3};
    for isp = 1:2
        spn = splits{isp}{1}; s1 = splits{isp}{2}; s2 = splits{isp}{3}; m1k = splits{isp}{4}; m2k = splits{isp}{5};
        if indep
            t1 = [gn '_' s1]; t2 = [gn '_' s2];
            S1 = load(fullfile(pr_dir, ['pr_' t1 '.mat']), 'iv_eb'); iv1 = S1.iv_eb; clear S1
            S2 = load(fullfile(pr_dir, ['pr_' t2 '.mat']), 'iv_eb'); iv2 = S2.iv_eb; clear S2
            w1 = psae_map.(t1).W_psae1; w2 = psae_map.(t2).W_psae1;
        else
            tf = [gn '_full'];
            Sf = load(fullfile(pr_dir, ['pr_' tf '.mat']), 'iv_eb'); iv1 = Sf.iv_eb; iv2 = Sf.iv_eb; clear Sf
            w1 = psae_map.(tf).W_psae1; w2 = w1;
        end
        mu1 = mu_info.(gn).(m1k); mu2 = mu_info.(gn).(m2k);
        % Evaluate in small batches (1 op at a time? No, all ops in single disk pass, using single precision!)
        H1 = struct(); H2 = struct();
        for ib = 1:3
            bn = bands{ib};
            for io = 1:numel(ops)
                on = ops{io}{1}; nc = 1 + (nm - 1) * ~strcmp(ops{io}{2}, 'eq');
                H1.(bn).(on) = zeros(nin, nc, 'single'); H2.(bn).(on) = zeros(nin, nc, 'single');
            end
        end
        k01 = ['J0' s1 '_' gn]; k11 = ['J1' s1 '_' gn]; k02 = ['J0' s2 '_' gn]; k12 = ['J1' s2 '_' gn];
        for jf = 1:nf
            f = f_run(jf);
            bf = [true, (f >= 15.0 && f <= 28.0), (f >= 28.0 && f <= 40.0)];
            D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), k01, k11, k02, k12);
            wp1 = single(w1(jf)); wp2 = single(w2(jf));
            for io = 1:numel(ops)
                op = ops{io}; on = op{1}; kind = op{2};
                if strcmp(kind, 'eq')
                    v1 = wp1 * real(D.(k01)); v2 = wp2 * real(D.(k02));
                else
                    if strcmp(kind, 'ph'), u1 = Inf; u2 = Inf;
                    elseif strcmp(kind, 'iq'), u1 = z_iv; u2 = z_iv;
                    else, u1 = iv1(:,jf); u2 = iv2(:,jf); end
                    v1 = wp1 * core.eval_2moment_rel(D.(k01), D.(k11), mu1, u1, f, ms_eval, op{3}, op{4}, 25.0, xg, op{5}, op{6});
                    v2 = wp2 * core.eval_2moment_rel(D.(k02), D.(k12), mu2, u2, f, ms_eval, op{3}, op{4}, 25.0, xg, op{5}, op{6});
                end
                for ib = 1:3
                    if bf(ib)
                        bn = bands{ib};
                        H1.(bn).(on) = H1.(bn).(on) + v1;
                        H2.(bn).(on) = H2.(bn).(on) + v2;
                    end
                end
            end
        end
        clear iv1 iv2
        for io = 1:numel(ops)
            on = ops{io}{1}; kind = ops{io}{2};
            kn = [pref '_' on '_248']; if ~strcmp(kind, 'eq'), kn = [pref '_' on '_25_248']; end
            st = struct(); nc = size(H1.full.(on), 2);
            for ib = 1:3
                bn = bands{ib}; coh = zeros(1, nc);
                for c = 1:nc
                    A1 = core.prep_image(H1.(bn).(on)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
                    A2 = core.prep_image(H2.(bn).(on)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
                    coh(c) = core.cc(A1(wz_res, wx_res), A2(wz_res, wx_res));
                end
                st.(['coh_' bn]) = coh; st.(['coh_' bn '_mean']) = mean(coh);
            end
            sh_out.(spn).(kn) = st;
        end
        clear H1 H2
    end
end
end

function mq = eval_v45_multiq(q_grid, q0, p1_dir, pr_dir, weq, muv, s_eq_ref, f_run, P, z_in, cfg, rm, wz_res, wx_res, wz_mid, fm, f_hf, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, xg, s70, s20, core)
nf = numel(f_run); nin = P.nzi * P.nxi; nq = numel(q_grid); ms_q = q_grid / q0;
SP = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'iv_eb'); iv_mat = SP.iv_eb; clear SP
sw_defs = { ...
    {'W1b',         'op', 0,       0,    s70, false}, ...
    {'W1b20',       'op', 0,       0,    s20, false}, ...
    {'UQW1b',       'op', cfg.sig, 0.00, s70, false}, ...
    {'UQWRel025',   'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',      'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op', cfg.sig, 0.50, s20, true}};
mq = struct('Q_grid', q_grid, 'methods', struct());
for id = 1:numel(sw_defs)
    sd = sw_defs{id}; kn = sd{1};
    M_img = zeros(nin, nq, 'double'); sp_m = zeros(nq, nf);
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2');
        imf = weq(jf) * double(core.eval_2moment_rel(D.J0_sb2, D.J1_sb2, muv, iv_mat(:,jf), f_run(jf), ms_q, sd{3}, sd{4}, 25.0, xg, sd{5}, sd{6}));
        M_img = M_img + imf;
        sp_m(:, jf) = sqrt(mean(imf(rm, :).^2, 1))';
    end
    sl_v = zeros(1, nq); ghf_v = zeros(1, nq);
    for iq = 1:nq
        p_sl = polyfit(f_run(fm), log(max(sp_m(iq, fm), 1e-30)), 1);
        sl_v(iq) = p_sl(1); ghf_v(iq) = median(sp_m(iq, f_hf) ./ max(s_eq_ref(f_hf), 1e-30));
    end
    st = score_v45_single(M_img, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid);
    mq.methods.(kn) = struct('res_slope', sl_v, 'G_HF', ghf_v, 'F5_fix', st.F5_fix, 'F5_L0', st.F5_ZeroLag, 'F14_60', st.F14_60m, 'Smile_Frac', st.Smile_Frac);
end
clear iv_mat
end

function lap_ab = eval_v45_lap_ablation(q_eff_ols, q0, p1_dir, mu_sb2, f_run, P, z_in, vmig_in_2d, cfg, am, rm, wz_res, wx_res, wz_mid, fm, f_hf, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, xg, s70, s20, core)
nf = numel(f_run); nin = P.nzi * P.nxi;
Ia = zeros(nin, nf, 'single'); F1 = Ia; F3 = Ia; S_anc = zeros(1, nf);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'If1_sb2', 'If3_sb2');
    L3 = core.laplacian_norm_2d_batch([real(D.J0_sb2), D.If1_sb2, D.If3_sb2], vmig_in_2d, P.dx, f_run(jf));
    Ia(:,jf) = single(L3(:,1)); F1(:,jf) = single(L3(:,2)); F3(:,jf) = single(L3(:,3));
    S_anc(jf) = rms(L3(am, 1));
end
[iv1, iv3] = core.band_inv_snr_hann(Ia, F1, F3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
[iv_L, w_eb_L, ~] = core.est_eb_v2(iv1, iv3, mu_sb2.n_eff, 1e-3);
psae_L = core.fit_psae_variants(f_run, S_anc, [6.0, 38.0], 25.0);
clear Ia F1 F3 iv1 iv3

lap_ab = struct('med_w_EB_lap', double(median(w_eb_L)), 'beta1_psae_lap', psae_L.beta1_raw, 'Q120', struct(), 'Qeff', struct());
ops = {{'R0_Eq','eq',0,0,s70}, {'RAW_R0','raw',0,0,s70}, {'W1b20','op',0,0,s20}, {'UQW1b','op',cfg.sig,0,s70}, {'UQWSym20','op',cfg.sig,0.50,s20}};
for qt = 1:2
    if qt == 1, qtag = 'Q120'; qv = 120.0; else, qtag = 'Qeff'; qv = q_eff_ols; end
    m_val = qv / q0;
    s_eq_L = zeros(1, nf);
    for io = 1:numel(ops)
        op = ops{io}; kn = op{1}; kind = op{2};
        M = zeros(nin, 1); sp = zeros(1, nf);
        for jf = 1:nf
            f = f_run(jf);
            if strcmp(kind, 'raw')
                D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f');
                rc = double(D.I_raw_f);
            elseif strcmp(kind, 'eq')
                D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2');
                rc = psae_L.W_psae1(jf) * double(real(D.J0_sb2));
            else
                D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2');
                rc = psae_L.W_psae1(jf) * double(core.eval_2moment_rel(D.J0_sb2, D.J1_sb2, mu_sb2.mu, iv_L(:,jf), f, m_val, op{3}, op{4}, 25.0, xg, op{5}));
            end
            lf = core.laplacian_norm_2d_batch(rc, vmig_in_2d, P.dx, f);
            M = M + lf; sp(jf) = rms(lf(rm));
        end
        if strcmp(kind, 'eq'), s_eq_L = sp; end
        psl = polyfit(f_run(fm), log(max(sp(fm), 1e-30)), 1);
        st = score_v45_single(M, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid);
        st.res_slope = psl(1); st.G_HF_28_40 = median(sp(f_hf) ./ max(s_eq_L(f_hf), 1e-30));
        lap_ab.(qtag).(kn) = st;
    end
end
clear iv_L
end

function lc = eval_legacy_smile_repro(cache248_ro, p1_ro, leg_json_ro, P, z_in, cfg, am, wz_mid, wx_res, core)
% Verifies exact 0.0 drift on untouched legacy fld45_248/p1_248 overburden Smile_Frac [1600-2400 m]
% using exact unshifted xg_old (fixes the 6.93e-6 P1_G6 interpolation/fd-stencil drift!).
nf = numel(P.f); f_run = P.f; nin = P.nzi * P.nxi;
SM = load(fullfile(cache248_ro, 'mu_info_248.mat'), 'mu_info'); mu_old = SM.mu_info; clear SM
ms = [0.6, 0.85, 1.0, 1.2, 1.4]; nm = numel(ms);
s70 = single(core.gain_s_exact(70));
xmax_old = 1.05 * max([mu_old.dsa.max_ts, mu_old.sa.max_ts, mu_old.dray.max_ts, mu_old.sray.max_ts]) / min(ms) + 1e-6;
xg_old = single(linspace(0, xmax_old, 1201));

% Compute legacy dsa & sray priors identically to v3
pr = struct();
for g = {'dsa', 'sray'}
    gn = g{1};
    Ia = zeros(nin, nf, 'single'); F1 = Ia; F3 = Ia; Sa = zeros(1, nf);
    for jf = 1:nf
        D = load(fullfile(p1_ro, sprintf('f_%03d.mat', jf)), ['J0_' gn], ['If1_' gn], ['If3_' gn]);
        Ir = real(D.(['J0_' gn])); Ia(:,jf) = Ir; F1(:,jf) = D.(['If1_' gn]); F3(:,jf) = D.(['If3_' gn]);
        Sa(jf) = rms(double(Ir(am)));
    end
    [i1, i3] = core.band_inv_snr_hann(Ia, F1, F3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
    [ie, ~, ~] = core.est_eb_v2(i1, i3, mu_old.(gn).n_eff, 1e-3);
    ps = core.fit_psae_variants(f_run, Sa, [6.0, 38.0], 25.0);
    pr.(gn) = struct('iv', ie, 'w', ps.W_psae1);
    clear Ia F1 F3 i1 i3
end

% Restrict to z <= 2560 m? Better: stack full nin (only 6 methods, < 150 MB)
keys = {'DSA_R0_Eq_248','DSA_PH_25_248','DSA_IQ70_25_248','DSA_W1b_25_248','DSA_UQW1b_v2_25_248','SoftDSARay_UQW1b_v2_25_248'};
Mfwd = struct(); Mcen = struct();
for ik = 1:numel(keys)
    nc = 1 + (nm - 1) * ~strcmp(keys{ik}, 'DSA_R0_Eq_248');
    Mfwd.(keys{ik}) = zeros(nin, nc); Mcen.(keys{ik}) = zeros(nin, nc);
end
z_iv = zeros(nin, 1, 'single');
for jf = 1:nf
    f = f_run(jf);
    D = load(fullfile(p1_ro, sprintf('f_%03d.mat', jf)), 'J0_dsa','J1_dsa','J0_sray','J1_sray');
    wd = pr.dsa.w(jf); ws = pr.sray.w(jf);
    Mfwd.DSA_R0_Eq_248 = Mfwd.DSA_R0_Eq_248 + wd * double(real(D.J0_dsa));
    Mcen.DSA_R0_Eq_248 = Mcen.DSA_R0_Eq_248 + wd * double(real(D.J0_dsa));
    specs = { ...
        {'DSA_PH_25_248',             D.J0_dsa,  D.J1_dsa,  mu_old.dsa.mu,  Inf,              0.0,     wd}, ...
        {'DSA_IQ70_25_248',           D.J0_dsa,  D.J1_dsa,  mu_old.dsa.mu,  z_iv,             0.0,     wd}, ...
        {'DSA_W1b_25_248',            D.J0_dsa,  D.J1_dsa,  mu_old.dsa.mu,  pr.dsa.iv(:,jf),  0.0,     wd}, ...
        {'DSA_UQW1b_v2_25_248',       D.J0_dsa,  D.J1_dsa,  mu_old.dsa.mu,  pr.dsa.iv(:,jf),  cfg.sig, wd}, ...
        {'SoftDSARay_UQW1b_v2_25_248',D.J0_sray, D.J1_sray, mu_old.sray.mu, pr.sray.iv(:,jf), cfg.sig, ws}};
    for is = 1:numel(specs)
        sp = specs{is}; kn = sp{1};
        Mfwd.(kn) = Mfwd.(kn) + sp{7} * eval_2mom_fwd_legacy(core, sp{2}, sp{3}, sp{4}, sp{5}, f, ms, sp{6}, 25.0, xg_old, s70);
        Mcen.(kn) = Mcen.(kn) + sp{7} * double(core.eval_2moment_rel(sp{2}, sp{3}, sp{4}, sp{5}, f, ms, sp{6}, 0.0, 25.0, xg_old, s70));
    end
end
clear pr

leg = jsondecode(fileread(leg_json_ro));
max_fwd = 0.0; max_cen = 0.0; per_k = struct();
for ik = 1:numel(keys)
    kn = keys{ik}; nc = size(Mfwd.(kn), 2);
    sf_f = zeros(1, nc); sf_c = zeros(1, nc);
    for c = 1:nc
        Af = core.prep_image(Mfwd.(kn)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        Ac = core.prep_image(Mcen.(kn)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        sf_f(c) = core.steep_smile_frac(Af(wz_mid, wx_res), P.dx, 25.0, 3.0, 40.0);
        sf_c(c) = core.steep_smile_frac(Ac(wz_mid, wx_res), P.dx, 25.0, 3.0, 40.0);
    end
    so = double(leg.methods.(kn).Smile_Frac(:)');
    df = max(abs(sf_f - so)); dc = max(abs(sf_c - so));
    max_fwd = max(max_fwd, df); max_cen = max(max_cen, dc);
    per_k.(kn) = struct('max_diff_exact_fwd', df, 'max_diff_central_diff', dc, 'smile_ref', so, 'smile_fwd', sf_f);
end
fprintf('  [P2_G7 Legacy Smile Repro] max_diff_exact_fwd = %.3e | max_diff_central_diff = %.3e\n', max_fwd, max_cen);
lc = struct('xmax_old', xmax_old, 'max_diff_exact_fwd', max_fwd, 'max_diff_central_diff', max_cen, 'per_method', per_k);
end

function Img_f = eval_2mom_fwd_legacy(core, J0, J1, mu_tr, iv_f, f, ms, sig, fref, xg, s70)
nm = numel(ms); nin = numel(J0); Img_f = zeros(nin, nm);
dxg = double(xg(2) - xg(1)); ntab = numel(xg);
T = core.uq_tab_rel(f, double(xg), sig, 0.0, fref, false);
ta = T.A(:); tc = T.C(:); tp = T.P(:); s70d = double(s70);
is_ph = isscalar(iv_f) && isinf(iv_f);
if ~is_ph, ivs = double(iv_f(:)); end
for im = 1:nm
    u0 = (double(mu_tr(:)) / ms(im)) / dxg; up = min(u0 + 1.0, ntab - 1.001);
    H0 = eval_H_leg(ta, tc, tp, u0, ivs_or_empty(is_ph, iv_f), s70d, is_ph);
    Hp = eval_H_leg(ta, tc, tp, up, ivs_or_empty(is_ph, iv_f), s70d, is_ph);
    dH = (Hp - H0) / dxg;
    Img_f(:, im) = real(H0 .* double(J0(:)) + (1.0 / ms(im)) * dH .* double(J1(:)));
end
end

function v = ivs_or_empty(is_ph, iv_f)
if is_ph, v = []; else, v = double(iv_f(:)); end
end

function H = eval_H_leg(ta, tc, tp, u, ivs, s70, is_ph)
i0 = min(max(floor(u), 0), numel(ta) - 2); ww = u - i0; idx = i0 + 1;
A = ta(idx).*(1-ww) + ta(idx+1).*ww;
C = tc(idx).*(1-ww) + tc(idx+1).*ww;
P = tp(idx).*(1-ww) + tp(idx+1).*ww;
if is_ph, H = P;
else, H = (A + s70*P.*C + P.*ivs) ./ (1.0 + s70*C + ivs); end
end

function st = score_v45_single(M, core, P, z_in, cfg, w5, w14, rb5_fix, rb5_r0, rb14_fix, kfix, kr0, wz_res, wx_res, wz_mid)
nc = size(M, 2);
f5_fix=zeros(1,nc); f5_fix_tr=f5_fix; f5_r0=f5_fix; f5_l0=f5_fix; f5_lag=f5_fix;
f5_80=f5_fix; f5_lag80=f5_fix; f5_80_tr=f5_fix; f5_up=f5_fix; f5_lo=f5_fix;
f14_30=f5_fix; f14_l0=f5_fix; f14_60=f5_fix; f14_60_tr=f5_fix; f14_80=f5_fix; f14_lag80=f5_fix; f14_80_tr=f5_fix;
cen=f5_fix; smf=f5_fix;
for c = 1:nc
    A = core.prep_image(M(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f5_fix(c), f5_lag(c), f5_l0(c), tr5_30, trc5] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    f5_fix_tr(c) = trc5.best_cc;
    [f5_up(c), f5_lo(c)] = core.well_tie_split(tr5_30, w5, rb5_fix, 2820.0);
    [f5_r0(c), ~, ~, ~, ~] = core.well_tie_full(A, w5, rb5_r0, P.dx, kr0(1), kr0(2), 20.0, 30.0);
    [f5_80(c), f5_lag80(c), ~, ~, trc80] = core.well_tie_full(A, w5, rb5_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f5_80_tr(c) = trc80.best_cc;
    [f14_30(c), ~, f14_l0(c), ~, ~] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
    [f14_60(c), ~, ~, ~, trc14_60] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 60.0);
    f14_60_tr(c) = trc14_60.best_cc;
    [f14_80(c), f14_lag80(c), ~, ~, trc14_80] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 80.0);
    f14_80_tr(c) = trc14_80.best_cc;
    [~, cen(c)] = core.res_band(A(wz_res, wx_res), P.dx, 512);
    smf(c) = core.steep_smile_frac(A(wz_mid, wx_res), P.dx, 25.0, 3.0, 40.0);
end
st = struct('F5_fix', f5_fix, 'F5_fix_mean', mean(f5_fix), 'F5_fix_trunc_mean', mean(f5_fix_tr), ...
    'F5_r0_mean', mean(f5_r0), 'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
    'F5_Lag80_mean', mean(f5_80), 'F5_BestLag80_m', f5_lag80, 'F5_Lag80_trunc_mean', mean(f5_80_tr), ...
    'F5_UpperChalk', f5_up, 'F5_LowerRes', f5_lo, ...
    'F14_30m_mean', mean(f14_30), 'F14_ZeroLag', f14_l0, 'F14_60m', f14_60, 'F14_60m_mean', mean(f14_60), ...
    'F14_60m_trunc_mean', mean(f14_60_tr), 'F14_80m_mean', mean(f14_80), 'F14_BestLag80_m', f14_lag80, ...
    'F14_80m_trunc_mean', mean(f14_80_tr), 'Res_Cen', cen, 'Smile_Frac', smf);
end

function P = load_fld_ro_meta(cdir)
M = jsondecode(fileread(fullfile(cdir, 'meta.json')));
P.dx = M.dx; P.npml = M.npml; P.nzi = M.nzi; P.nxi = M.nxi; P.nz = M.nz; P.nx = M.nx;
P.x = M.xmin + ((1:P.nx) - P.npml - 1) * P.dx; P.z = ((1:P.nz) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)}; P.f = M.f(:)'; P.nshot = M.nshot; P.ntrace = M.ntrace;
P.shot_of = double(rdc_bin(cdir, 'shot_of.bin', 'int32'));
P.rec_ix  = double(rdc_bin(cdir, 'rec_ix.bin',  'int32'));
P.rec_iz  = double(rdc_bin(cdir, 'rec_iz.bin',  'int32'));
P.src_ix  = double(rdc_bin(cdir, 'src_ix.bin',  'int32'));
P.src_iz  = double(rdc_bin(cdir, 'src_iz.bin',  'int32'));
v = rdc_bin(cdir, 'vp.bin', 'single'); P.vp = double(reshape(v, P.nx, P.nz).');
s = 50 / P.dx; h = exp(-0.5*((-ceil(3*s):ceil(3*s))/s).^2); h = h/sum(h); m = (numel(h)-1)/2;
xp = [repmat(P.vp(1,:), m, 1); P.vp; repmat(P.vp(end,:), m, 1)];
xp = [repmat(xp(:,1), 1, m), xp, repmat(xp(:,end), 1, m)];
P.vmig = conv2(h, h, xp, 'valid'); P.vmig(P.vp < 1500) = P.vp(P.vp < 1500);
f = P.f; fm = max(f); w = ones(size(f));
a = f < 6; w(a) = 0.5*(1 - cos(pi*(f(a)-4)/2));
a = f > fm-2; w(a) = 0.5*(1 + cos(pi*(f(a)-fm+2)/2));
P.W = w; P.src_x = P.x(P.src_ix);
end

function P = load_fld_ro_full(cdir)
P = load_fld_ro_meta(cdir);
d = rdc_bin(cdir, 'D.bin', 'single'); d = reshape(d, 2, numel(P.f), P.ntrace);
P.D = single(squeeze(complex(d(1,:,:), d(2,:,:))).');
end

function v = rdc_bin(cdir, n, t)
fid = fopen(fullfile(cdir, n)); v = fread(fid, Inf, ['*' t]); fclose(fid);
end
