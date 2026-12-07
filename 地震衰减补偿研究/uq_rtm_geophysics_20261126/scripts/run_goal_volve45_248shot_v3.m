function run_goal_volve45_248shot_v3(smoke)
% Goal Stage C: FULL 248-Shot (dxs = 21.62 m) Volve 4-45 Hz (165 freqs, df = 0.25 Hz, 6.25 m grid)
% Single-Pass 2-Moment Unified UQW1b-v2/v3 Production Rerun + Complete Unaliased Odd/Even Split-Half
%
% Features:
%   - ZERO [::2] shot decimation -> 248 shots (45 Hz Nyquist angle = 90 deg; odd/even half spacing = 43.2 m!)
%   - Single-pass 2-moment (J0, J1) with per-frequency resumable checkpoints (<4.5 GB peak RAM!)
%   - Exact head-to-head comparison of:
%       * 248-shot vs 124-shot [::2] subset
%       * SA vs Legacy DSA vs Eikonal Snell-Bent DSA-Ray vs Continuous Soft-DSA-Ray
%       * PSAE-1 (legacy) vs PSAE-w2 (exact de-w^2) vs PSAE-2 (curvature-constrained)
%       * R0_Eq vs PH vs IQ70 vs W1b vs UQW1b-v2 (f_ref=25 Hz) vs Amp
%   - 100% UNALIASED (df=0.25 Hz, dxs_half=43.2 m) Odd/Even Shot Split-Half Coherence in:
%       * Full band [4-45 Hz], Mid band [15-28 Hz], High-Frequency target band [28-40 Hz]
%   - Full zero-omission well ties on F-5 & blind well F-14 (both +-30m & +-60m), L0, lag, Smile, Slope, G_HF!

if nargin < 1, smoke = false; end
maxNumCompThreads(12);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('c:\Users\qq175\Downloads\研究'); % uqw1b_v2_core.m
addpath(here);                            % uqw1b_v3_core.m
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_closure_20261125\scripts');
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_20261117\scripts');

core = uq_rtm_unified_core();
v2   = uqw1b_v2_core();
v3   = uqw1b_v3_core();
cfg  = core.default_cfg('field_obc');

cache248 = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
well_dir = 'D:\ChatGPT\研究\.claude\worktrees\study-research-docs-plan-c4d4c6\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
p1_dir   = fullfile('D:\tmp_uqrtm_geophys_20261126', ternary(smoke, 'p1_248_smoke', 'p1_248'));
if ~isfolder(p1_dir), mkdir(p1_dir); end

P = load_fld_ro(cache248);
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
rm = wres_mask(:); am = anc_mask(:);

% Odd / Even interleaved 124-shot split-half masks sorted by shot x
%   odd_mask  (1:2:248) = Source Array A (cl~116m, exact match to [::2] 124-shot!)
%   even_mask (2:2:248) = Source Array B (cl~67m, dual-source flip-flop pair!)
% Also Paired Half-1 / Half-2 ({1,2,5,6,...} vs {3,4,7,8,...}) with IDENTICAL 50/50 A+B crossline balance!
[~, shot_ord] = sort(P.src_x);
odd_mask  = false(1, ns); odd_mask(shot_ord(1:2:ns))  = true;
even_mask = false(1, ns); even_mask(shot_ord(2:2:ns)) = true;
p1_idx = [shot_ord(1:4:ns); shot_ord(2:4:ns)];
p2_idx = [shot_ord(3:4:ns); shot_ord(4:4:ns)];
pair1_mask = false(1, ns); pair1_mask(p1_idx) = true;
pair2_mask = false(1, ns); pair2_mask(p2_idx) = true;

% Block-flip signs for B=1 (trace-flip) and B=300 (shot-flip)
[sgn_b1, ~]    = core.make_block_signs(P.shot_of, P.rec_ix, ns, 1,   cfg.flip_seed);
[~, sgn_b300]  = core.make_block_signs(P.shot_of, P.rec_ix, ns, 300, cfg.flip_seed);
sgn_b1   = single(sgn_b1(:));
sgn_b300 = single(sgn_b300(:).');

% Precompute frequency-independent aperture means mu_tr & n_eff for all 4 geometries ONCE!
gnames = {'dsa', 'sa', 'dray', 'sray'};
mu_info = struct();
mu_file = fullfile(cache248, 'mu_info_248.mat');
if ~isfile(mu_file)
    fprintf('Precomputing frequency-independent aperture means mu_tr for 4 geometries...\n');
    for ig = 1:numel(gnames)
        gn = gnames{ig};
        G = load(fullfile(cache248, ['geom_' gn '.mat']), 'w', 'TS_rel', 'tanc');
        ws_full  = max(sum(G.w, 2), single(1e-12));
        ws_odd   = max(sum(G.w(:, odd_mask),   2), single(1e-12));
        ws_even  = max(sum(G.w(:, even_mask),  2), single(1e-12));
        ws_p1    = max(sum(G.w(:, pair1_mask), 2), single(1e-12));
        ws_p2    = max(sum(G.w(:, pair2_mask), 2), single(1e-12));
        mu_info.(gn).mu      = sum(G.w .* G.TS_rel, 2) ./ ws_full;
        mu_info.(gn).mu_odd  = sum(G.w(:,odd_mask)   .* G.TS_rel(:,odd_mask),   2) ./ ws_odd;
        mu_info.(gn).mu_even = sum(G.w(:,even_mask)  .* G.TS_rel(:,even_mask),  2) ./ ws_even;
        mu_info.(gn).mu_p1   = sum(G.w(:,pair1_mask) .* G.TS_rel(:,pair1_mask), 2) ./ ws_p1;
        mu_info.(gn).mu_p2   = sum(G.w(:,pair2_mask) .* G.TS_rel(:,pair2_mask), 2) ./ ws_p2;
        mu_info.(gn).n_eff   = median((sum(G.w(rm,:), 2).^2) ./ max(sum(G.w(rm,:).^2, 2), 1e-12));
        mu_info.(gn).tanc    = G.tanc;
        mu_info.(gn).max_ts  = max(double(G.TS_rel(:)));
        clear G
    end
    save(mu_file, 'mu_info', '-v7.3');
else
    S = load(mu_file, 'mu_info'); mu_info = S.mu_info; clear S
    if ~isfield(mu_info.dsa, 'mu_p1')
        fprintf('Updating mu_info_248.mat with balanced paired-half means...\n');
        for ig = 1:numel(gnames)
            gn = gnames{ig};
            G = load(fullfile(cache248, ['geom_' gn '.mat']), 'w', 'TS_rel');
            ws_p1 = max(sum(G.w(:, pair1_mask), 2), single(1e-12));
            ws_p2 = max(sum(G.w(:, pair2_mask), 2), single(1e-12));
            mu_info.(gn).mu_p1 = sum(G.w(:,pair1_mask) .* G.TS_rel(:,pair1_mask), 2) ./ ws_p1;
            mu_info.(gn).mu_p2 = sum(G.w(:,pair2_mask) .* G.TS_rel(:,pair2_mask), 2) ./ ws_p2;
            clear G
        end
        save(mu_file, 'mu_info', '-v7.3');
    end
end

% Ensure fast raw float32 binary files exist for zero-swap 31-shot streaming (one-time ~6s)
for ig = 1:numel(gnames)
    gn = gnames{ig};
    wb = fullfile(cache248, ['w_' gn '.bin']);
    tb = fullfile(cache248, ['ts_' gn '.bin']);
    if ~isfile(wb) || ~isfile(tb)
        fprintf('Converting geom_%s.mat to fast streaming float32 binaries...\n', gn);
        G = load(fullfile(cache248, ['geom_' gn '.mat']), 'w', 'TS_rel');
        fid = fopen(wb, 'w'); fwrite(fid, single(G.w),      'single'); fclose(fid);
        fid = fopen(tb, 'w'); fwrite(fid, single(G.TS_rel), 'single'); fclose(fid);
        clear G
    end
end

if smoke
    jf_list = [17, 85, 145];
else
    jf_list = 1:nf_all;
end
nf_run = numel(jf_list); f_run = P.f(jf_list);
fprintf('=== Goal Stage C: Volve 4-45 Hz FULL 248-Shot Zero-Swap Streaming 2-Moment (nf=%d, ns=%d, smoke=%d) ===\n', ...
    nf_run, ns, smoke);

%% ========================================================================
%  PASS 1: Single Helmholtz Pass (165 LU solves, 31-shot streaming, ~6.4 GB peak RAM!)
%  ========================================================================
for idx_f = 1:nf_run
    jf = jf_list(idx_f); f = P.f(jf);
    p1f = fullfile(p1_dir, sprintf('f_%03d.mat', jf));
    if isfile(p1f)
        if mod(idx_f, 15) == 0 || idx_f == nf_run || idx_f <= 5
            fprintf('  [Cache] f=%5.2f Hz (%3d/%d)\n', f, idx_f, nf_run);
        end
        continue;
    end
    t0 = tic;
    [L, U, Pp, Qq, R] = lu(helm_op(P.vmig, f, P));
    t_lu = toc(t0);

    % Initialize lightweight 1D accumulators (<120 MB total across all 4 geometries!)
    I_raw_f = zeros(nin, 1, 'single'); I_raw_odd_f = zeros(nin, 1, 'single');
    S_out = struct('f', f);
    fids_w = zeros(1, numel(gnames)); fids_t = zeros(1, numel(gnames));
    for ig = 1:numel(gnames)
        gn = gnames{ig};
        S_out.(['J0_'  gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J1_'  gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J0o_' gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J1o_' gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J0e_' gn]) = complex(zeros(nin, 1, 'single'));
        S_out.(['J1e_' gn]) = complex(zeros(nin, 1, 'single'));
        if strcmp(gn, 'dsa') || strcmp(gn, 'sray')
            S_out.(['J0p1_' gn]) = complex(zeros(nin, 1, 'single'));
            S_out.(['J1p1_' gn]) = complex(zeros(nin, 1, 'single'));
            S_out.(['J0p2_' gn]) = complex(zeros(nin, 1, 'single'));
            S_out.(['J1p2_' gn]) = complex(zeros(nin, 1, 'single'));
        end
        S_out.(['If1_' gn]) = zeros(nin, 1, 'single');
        S_out.(['If3_' gn]) = zeros(nin, 1, 'single');
        fids_w(ig) = fopen(fullfile(cache248, ['w_'  gn '.bin']), 'r');
        fids_t(ig) = fopen(fullfile(cache248, ['ts_' gn '.bin']), 'r');
    end

    w_src_fac = -P.W(jf) / P.dx^2;
    w2_fac    = single((2*pi*f)^2);
    inv_dx2   = 1.0 / P.dx^2;
    D_jf      = P.D(:, jf);
    D_jf_b1   = D_jf .* sgn_b1;
    chk = 31; % 8 chunks x 31 shots = 248 shots (peak RAM ~6.4 GB -> ZERO Windows swap!)
    t_back_acc = 0.0; t_geom_acc = 0.0;

    for c0 = 1:chk:ns
        tb0 = tic;
        sh = c0 : min(c0 + chk - 1, ns);
        nc_s = numel(sh);

        % Source wavefield (31 cols: 0.34 GB RHS)
        bs = zeros(N, nc_s);
        bs(sub2ind([N nc_s], isrc(sh), (1:nc_s)')) = w_src_fac;
        u_c = Qq * (U \ (L \ (Pp * (R \ bs))));
        Us_c = conj(single(u_c(lin, :))) * w2_fac;
        clear bs u_c

        % Receiver wavefield (31 cols)
        tr_m = (P.shot_of >= sh(1)) & (P.shot_of <= sh(end));
        loc_col = sub2ind([N nc_s], irec(tr_m), P.shot_of(tr_m) - sh(1) + 1);
        br = zeros(N, nc_s); br(loc_col) = double(D_jf(tr_m));
        v_c = -(R \ (Pp' * (L' \ (U' \ (Qq' * br))))) * inv_dx2;
        V_c = single(v_c(lin, :));
        clear br v_c

        % B=1 trace-flip receiver wavefield (31 cols)
        bf = zeros(N, nc_s); bf(loc_col) = double(D_jf_b1(tr_m));
        vf_c = -(R \ (Pp' * (L' \ (U' \ (Qq' * bf))))) * inv_dx2;
        Vf1_c = single(vf_c(lin, :));
        clear bf vf_c
        t_back_acc = t_back_acc + toc(tb0);

        tg0 = tic;
        Cs_c   = Us_c .* V_c;
        Cr_c   = real(Cs_c);
        Cf1_c  = real(Us_c .* Vf1_c);
        clear Us_c V_c Vf1_c

        om = odd_mask(sh); em = even_mask(sh);
        p1m = pair1_mask(sh); p2m = pair2_mask(sh);
        s3_c = sgn_b300(sh);

        I_raw_f     = I_raw_f     + sum(Cr_c, 2);
        if any(om), I_raw_odd_f = I_raw_odd_f + sum(Cr_c(:, om), 2); end
        clear Cr_c

        for ig = 1:numel(gnames)
            gn = gnames{ig};
            w_c  = fread(fids_w(ig), [nin, nc_s], '*single');
            ts_c = fread(fids_t(ig), [nin, nc_s], '*single');
            wc   = w_c .* Cs_c;
            S_out.(['J0_'  gn]) = S_out.(['J0_'  gn]) + sum(wc, 2);
            S_out.(['J1_'  gn]) = S_out.(['J1_'  gn]) + sum((ts_c - mu_info.(gn).mu) .* wc, 2);
            S_out.(['If3_' gn]) = S_out.(['If3_' gn]) + real(sum(wc .* s3_c, 2));
            S_out.(['If1_' gn]) = S_out.(['If1_' gn]) + sum(w_c .* Cf1_c, 2);
            if any(om)
                S_out.(['J0o_' gn]) = S_out.(['J0o_' gn]) + sum(wc(:, om), 2);
                S_out.(['J1o_' gn]) = S_out.(['J1o_' gn]) + sum((ts_c(:, om) - mu_info.(gn).mu_odd) .* wc(:, om), 2);
            end
            if any(em)
                S_out.(['J0e_' gn]) = S_out.(['J0e_' gn]) + sum(wc(:, em), 2);
                S_out.(['J1e_' gn]) = S_out.(['J1e_' gn]) + sum((ts_c(:, em) - mu_info.(gn).mu_even) .* wc(:, em), 2);
            end
            if strcmp(gn, 'dsa') || strcmp(gn, 'sray')
                if any(p1m)
                    S_out.(['J0p1_' gn]) = S_out.(['J0p1_' gn]) + sum(wc(:, p1m), 2);
                    S_out.(['J1p1_' gn]) = S_out.(['J1p1_' gn]) + sum((ts_c(:, p1m) - mu_info.(gn).mu_p1) .* wc(:, p1m), 2);
                end
                if any(p2m)
                    S_out.(['J0p2_' gn]) = S_out.(['J0p2_' gn]) + sum(wc(:, p2m), 2);
                    S_out.(['J1p2_' gn]) = S_out.(['J1p2_' gn]) + sum((ts_c(:, p2m) - mu_info.(gn).mu_p2) .* wc(:, p2m), 2);
                end
            end
            clear w_c ts_c wc
        end
        clear Cs_c Cf1_c
        t_geom_acc = t_geom_acc + toc(tg0);
    end
    for ig = 1:numel(gnames), fclose(fids_w(ig)); fclose(fids_t(ig)); end
    clear L U Pp Qq R

    S_out.I_raw_f = I_raw_f; S_out.I_raw_odd_f = I_raw_odd_f;
    save(p1f, '-struct', 'S_out', '-v6');
    clear S_out
    if mod(idx_f, 5) == 0 || idx_f == nf_run || idx_f <= 8
        fprintf('  Pass1 f=%5.2f Hz (%3d/%d): total=%.1fs (lu=%.1fs, back=%.1fs, geom+io=%.1fs)\n', ...
            f, idx_f, nf_run, toc(t0), t_lu, t_back_acc, t_geom_acc);
    end
end

%% ========================================================================
%  PASS 2A: Full 165-Freq Unaliased Hann est_eb_v2 & PSAE Variants (ZERO LU!)
%  ========================================================================
fprintf('\n--- Pass 2A: Computing unaliased est_eb_v2 priors & PSAE variants across 4 geometries ---\n');
priors = struct();
f_mid = 25.0;
for ig = 1:numel(gnames)
    gn = gnames{ig};
    I_all = zeros(nin, nf_run, 'single'); If1_all = I_all; If3_all = I_all;
    S_anc = zeros(1, nf_run);
    for idx_f = 1:nf_run
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf_list(idx_f))), ['J0_' gn], ['If1_' gn], ['If3_' gn]);
        I_f = real(D.(['J0_' gn]));
        I_all(:, idx_f)   = I_f;
        If1_all(:, idx_f) = D.(['If1_' gn]);
        If3_all(:, idx_f) = D.(['If3_' gn]);
        S_anc(idx_f)      = rms(double(I_f(am)));
    end
    if smoke
        iv1 = ones(nin, nf_run, 'single') * single(0.2); iv3 = iv1; iv_eb = iv1; w_eb = zeros(1, nf_run);
    else
        [iv1, iv3] = v2.band_inv_snr_hann(I_all, If1_all, If3_all, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3);
        [iv_eb, w_eb, ~] = v2.est_eb_v2(iv1, iv3, mu_info.(gn).n_eff, 1e-3);
    end
    psae = v3.fit_psae_variants(f_run, S_anc, [6.0, 38.0], f_mid);
    priors.(gn) = struct('iv1', iv1, 'iv3', iv3, 'iv_eb', iv_eb, 'w_eb', w_eb, ...
                         'psae', psae, 'S_anc', S_anc, ...
                         'snr_med_b1', 1./median(double(iv1(rm,:)), 1), ...
                         'snr_med_b300', 1./median(double(iv3(rm,:)), 1), ...
                         'snr_med_eb', 1./median(double(iv_eb(rm,:)), 1));
    clear I_all If1_all If3_all
    fprintf('  [%4s] n_eff=%.1f | med w_EB=%.3f | PSAE beta1=%+.5f, nw2_beta1=%+.5f, b2=%+.6f\n', ...
        gn, mu_info.(gn).n_eff, median(w_eb), psae.beta1_raw, psae.beta1_nw2, psae.b2_nw2);
    for fchk = [10, 20, 30, 35, 40, 44]
        [~, ic] = min(abs(f_run - fchk));
        fprintf('    f=%4.1f Hz | B1=%+5.1f dB | B300=%+5.1f dB | EBv2=%+5.1f dB (w_EB=%.2f)\n', ...
            f_run(ic), 10*log10(priors.(gn).snr_med_b1(ic)), 10*log10(priors.(gn).snr_med_b300(ic)), ...
            10*log10(priors.(gn).snr_med_eb(ic)), w_eb(ic));
    end
end

%% ========================================================================
%  PASS 2B: Evaluate All 18 Methods + Full Unaliased Odd/Even Split-Half (<3 min!)
%  ========================================================================
fprintf('\n--- Pass 2B: Stacking 18 methods & unaliased Odd/Even split-half across 3 bands ---\n');
ms = [0.6, 0.85, 1.0, 1.2, 1.4]; nm = numel(ms);
s70 = single(gain_s(70));
xmax = 1.05 * max([mu_info.dsa.max_ts, mu_info.sa.max_ts, mu_info.dray.max_ts, mu_info.sray.max_ts]) / min(ms) + 1e-6;
xg   = single(linspace(0, xmax, 1201));

mkeys = {'RAW_R0_248', 'RAW_R0_124', ...
         'DSA_R0_248', 'DSA_R0_Eq_248', 'DSA_R0_PSAEw2_248', ...
         'SA_R0_Eq_248', 'DSARay_R0_Eq_248', 'SoftDSARay_R0_Eq_248', ...
         'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
         'DSA_UQW1b_v2_25_124', 'DSA_UQW1b_v2_25_248', 'DSA_UQW1b_v2_B300_25_248', ...
         'DSA_UQW1b_v2_PSAEw2_25_248', 'DSA_UQW1b_v2_PSAE2_25_248', 'DSA_UQW1b_v2_Amp_248', ...
         'SA_UQW1b_v2_25_248', 'DSARay_UQW1b_v2_25_248', 'SoftDSARay_UQW1b_v2_25_248', ...
         'SoftDSARay_UQW1b_v2_PSAEw2_25_248'};
r0_only = {'RAW_R0_248', 'RAW_R0_124', 'DSA_R0_248', 'DSA_R0_Eq_248', 'DSA_R0_PSAEw2_248', ...
           'SA_R0_Eq_248', 'DSARay_R0_Eq_248', 'SoftDSARay_R0_Eq_248'};

Img = struct(); spec_res = struct();
for ik = 1:numel(mkeys)
    nc = 1 + (nm-1)*~ismember(mkeys{ik}, r0_only);
    Img.(mkeys{ik}) = zeros(nin, nc);
    spec_res.(mkeys{ik}) = zeros(1, nf_run);
end

% Split-half targets across 3 bands: Full [4-45], Mid [15-28], High [28-40]
sh_keys = {'DSA_R0_Eq_248', 'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
           'DSA_UQW1b_v2_25_248', 'DSA_UQW1b_v2_B300_25_248', 'DSA_UQW1b_v2_PSAEw2_25_248', ...
           'SA_UQW1b_v2_25_248', 'DSARay_UQW1b_v2_25_248', 'SoftDSARay_UQW1b_v2_25_248'};
bands = {'full', 'mid', 'hf'};
SH_o = struct(); SH_e = struct();
for ib = 1:numel(bands)
    bn = bands{ib};
    for ik = 1:numel(sh_keys)
        k = sh_keys{ik}; nc = 1 + (nm-1)*strcmp(k, 'DSA_R0_Eq_248')*0;
        if strcmp(k, 'DSA_R0_Eq_248'), nc = 1; else, nc = nm; end
        SH_o.(bn).(k) = zeros(nin, nc);
        SH_e.(bn).(k) = zeros(nin, nc);
    end
end

% Balanced Paired-Half targets (zero crossline bias: 50/50 A+B in both halves!)
psh_keys = {'DSA_R0_Eq_248', 'DSA_PH_25_248', 'DSA_IQ70_25_248', 'DSA_W1b_25_248', ...
            'DSA_UQW1b_v2_25_248', 'SoftDSARay_UQW1b_v2_25_248'};
PSH_1 = struct(); PSH_2 = struct();
for ib = 1:numel(bands)
    bn = bands{ib};
    for ik = 1:numel(psh_keys)
        k = psh_keys{ik}; nc = 1 + (nm-1)*~strcmp(k, 'DSA_R0_Eq_248');
        PSH_1.(bn).(k) = zeros(nin, nc);
        PSH_2.(bn).(k) = zeros(nin, nc);
    end
end

for idx_f = 1:nf_run
    jf = jf_list(idx_f); f = P.f(jf);
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)));

    wd1 = priors.dsa.psae.W_psae1(idx_f);
    wdw = priors.dsa.psae.W_psae_w2(idx_f);
    wd2 = priors.dsa.psae.W_psae2(idx_f);
    ws1 = priors.sa.psae.W_psae1(idx_f);
    wdr1 = priors.dray.psae.W_psae1(idx_f);
    wsr1 = priors.sray.psae.W_psae1(idx_f);
    wsrw = priors.sray.psae.W_psae_w2(idx_f);

    iv_d_eb = priors.dsa.iv_eb(:, idx_f);
    iv_d_b3 = priors.dsa.iv3(:, idx_f);
    iv_s_eb = priors.sa.iv_eb(:, idx_f);
    iv_dr_eb = priors.dray.iv_eb(:, idx_f);
    iv_sr_eb = priors.sray.iv_eb(:, idx_f);

    % R0 variants
    Img.RAW_R0_248           = Img.RAW_R0_248           + double(D.I_raw_f);
    Img.RAW_R0_124           = Img.RAW_R0_124           + double(D.I_raw_odd_f);
    Img.DSA_R0_248           = Img.DSA_R0_248           + double(real(D.J0_dsa));
    Img.DSA_R0_Eq_248        = Img.DSA_R0_Eq_248        + wd1  * double(real(D.J0_dsa));
    Img.DSA_R0_PSAEw2_248    = Img.DSA_R0_PSAEw2_248    + wdw  * double(real(D.J0_dsa));
    Img.SA_R0_Eq_248         = Img.SA_R0_Eq_248         + ws1  * double(real(D.J0_sa));
    Img.DSARay_R0_Eq_248     = Img.DSARay_R0_Eq_248     + wdr1 * double(real(D.J0_dray));
    Img.SoftDSARay_R0_Eq_248 = Img.SoftDSARay_R0_Eq_248 + wsr1 * double(real(D.J0_sray));

    spec_res.RAW_R0_248(idx_f)           = rms(double(D.I_raw_f(rm)));
    spec_res.RAW_R0_124(idx_f)           = rms(double(D.I_raw_odd_f(rm)));
    spec_res.DSA_R0_248(idx_f)           = rms(double(real(D.J0_dsa(rm))));
    spec_res.DSA_R0_Eq_248(idx_f)        = rms(wd1  * double(real(D.J0_dsa(rm))));
    spec_res.DSA_R0_PSAEw2_248(idx_f)    = rms(wdw  * double(real(D.J0_dsa(rm))));
    spec_res.SA_R0_Eq_248(idx_f)         = rms(ws1  * double(real(D.J0_sa(rm))));
    spec_res.DSARay_R0_Eq_248(idx_f)     = rms(wdr1 * double(real(D.J0_dray(rm))));
    spec_res.SoftDSARay_R0_Eq_248(idx_f) = rms(wsr1 * double(real(D.J0_sray(rm))));

    % Evaluate Odd & Even 2-moment pairs; Full 248 = Odd + Even (or directly from J0/J1)
    % Using exact full J0/J1 for full-shot images, and J0o/J1o vs J0e/J1e for split-half!
    im_ph   = eval_2mom_gen(D.J0_dsa, D.J1_dsa, mu_info.dsa.mu, iv_d_eb, f, ms, 0, 25, xg, s70, 'PH');
    im_iq   = eval_2mom_gen(D.J0_dsa, D.J1_dsa, mu_info.dsa.mu, iv_d_eb, f, ms, 0, 25, xg, s70, 'IQ70');
    im_w1   = eval_2mom_gen(D.J0_dsa, D.J1_dsa, mu_info.dsa.mu, iv_d_eb, f, ms, 0, 25, xg, s70, 'WIENER');
    im_uq   = double(v2.eval_2moment_uqw1b(D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s70));
    im_uqb3 = double(v2.eval_2moment_uqw1b(D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d_b3,  f, ms, cfg.sig, 25, xg, s70));
    im_uqa  = double(v2.eval_2moment_uqw1b(D.J0_dsa,  D.J1_dsa,  mu_info.dsa.mu,  iv_d_eb,  f, ms, cfg.sig, f,  xg, s70));
    im_sa   = double(v2.eval_2moment_uqw1b(D.J0_sa,   D.J1_sa,   mu_info.sa.mu,   iv_s_eb,  f, ms, cfg.sig, 25, xg, s70));
    im_dr   = double(v2.eval_2moment_uqw1b(D.J0_dray, D.J1_dray, mu_info.dray.mu, iv_dr_eb, f, ms, cfg.sig, 25, xg, s70));
    im_sr   = double(v2.eval_2moment_uqw1b(D.J0_sray, D.J1_sray, mu_info.sray.mu, iv_sr_eb, f, ms, cfg.sig, 25, xg, s70));

    % Odd / Even halves
    o_r0 = wd1 * double(real(D.J0o_dsa)); e_r0 = wd1 * double(real(D.J0e_dsa));
    o_ph = wd1 * eval_2mom_gen(D.J0o_dsa, D.J1o_dsa, mu_info.dsa.mu_odd,  iv_d_eb, f, ms, 0, 25, xg, s70, 'PH');
    e_ph = wd1 * eval_2mom_gen(D.J0e_dsa, D.J1e_dsa, mu_info.dsa.mu_even, iv_d_eb, f, ms, 0, 25, xg, s70, 'PH');
    o_iq = wd1 * eval_2mom_gen(D.J0o_dsa, D.J1o_dsa, mu_info.dsa.mu_odd,  iv_d_eb, f, ms, 0, 25, xg, s70, 'IQ70');
    e_iq = wd1 * eval_2mom_gen(D.J0e_dsa, D.J1e_dsa, mu_info.dsa.mu_even, iv_d_eb, f, ms, 0, 25, xg, s70, 'IQ70');
    o_w1 = wd1 * eval_2mom_gen(D.J0o_dsa, D.J1o_dsa, mu_info.dsa.mu_odd,  iv_d_eb, f, ms, 0, 25, xg, s70, 'WIENER');
    e_w1 = wd1 * eval_2mom_gen(D.J0e_dsa, D.J1e_dsa, mu_info.dsa.mu_even, iv_d_eb, f, ms, 0, 25, xg, s70, 'WIENER');

    o_uq_raw = double(v2.eval_2moment_uqw1b(D.J0o_dsa,  D.J1o_dsa,  mu_info.dsa.mu_odd,   iv_d_eb,  f, ms, cfg.sig, 25, xg, s70));
    e_uq_raw = double(v2.eval_2moment_uqw1b(D.J0e_dsa,  D.J1e_dsa,  mu_info.dsa.mu_even,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s70));
    o_b3 = wd1  * double(v2.eval_2moment_uqw1b(D.J0o_dsa,  D.J1o_dsa,  mu_info.dsa.mu_odd,   iv_d_b3,  f, ms, cfg.sig, 25, xg, s70));
    e_b3 = wd1  * double(v2.eval_2moment_uqw1b(D.J0e_dsa,  D.J1e_dsa,  mu_info.dsa.mu_even,  iv_d_b3,  f, ms, cfg.sig, 25, xg, s70));
    o_sa = ws1  * double(v2.eval_2moment_uqw1b(D.J0o_sa,   D.J1o_sa,   mu_info.sa.mu_odd,    iv_s_eb,  f, ms, cfg.sig, 25, xg, s70));
    e_sa = ws1  * double(v2.eval_2moment_uqw1b(D.J0e_sa,   D.J1e_sa,   mu_info.sa.mu_even,   iv_s_eb,  f, ms, cfg.sig, 25, xg, s70));
    o_dr = wdr1 * double(v2.eval_2moment_uqw1b(D.J0o_dray, D.J1o_dray, mu_info.dray.mu_odd,  iv_dr_eb, f, ms, cfg.sig, 25, xg, s70));
    e_dr = wdr1 * double(v2.eval_2moment_uqw1b(D.J0e_dray, D.J1e_dray, mu_info.dray.mu_even, iv_dr_eb, f, ms, cfg.sig, 25, xg, s70));
    o_sr = wsr1 * double(v2.eval_2moment_uqw1b(D.J0o_sray, D.J1o_sray, mu_info.sray.mu_odd,  iv_sr_eb, f, ms, cfg.sig, 25, xg, s70));
    e_sr = wsr1 * double(v2.eval_2moment_uqw1b(D.J0e_sray, D.J1e_sray, mu_info.sray.mu_even, iv_sr_eb, f, ms, cfg.sig, 25, xg, s70));

    % Stack full images
    Img.DSA_PH_25_248                      = Img.DSA_PH_25_248                      + wd1  * im_ph;
    Img.DSA_IQ70_25_248                    = Img.DSA_IQ70_25_248                    + wd1  * im_iq;
    Img.DSA_W1b_25_248                     = Img.DSA_W1b_25_248                     + wd1  * im_w1;
    Img.DSA_UQW1b_v2_25_124                = Img.DSA_UQW1b_v2_25_124                + wd1  * o_uq_raw;
    Img.DSA_UQW1b_v2_25_248                = Img.DSA_UQW1b_v2_25_248                + wd1  * im_uq;
    Img.DSA_UQW1b_v2_B300_25_248           = Img.DSA_UQW1b_v2_B300_25_248           + wd1  * im_uqb3;
    Img.DSA_UQW1b_v2_PSAEw2_25_248         = Img.DSA_UQW1b_v2_PSAEw2_25_248         + wdw  * im_uq;
    Img.DSA_UQW1b_v2_PSAE2_25_248          = Img.DSA_UQW1b_v2_PSAE2_25_248          + wd2  * im_uq;
    Img.DSA_UQW1b_v2_Amp_248               = Img.DSA_UQW1b_v2_Amp_248               + wd1  * im_uqa;
    Img.SA_UQW1b_v2_25_248                 = Img.SA_UQW1b_v2_25_248                 + ws1  * im_sa;
    Img.DSARay_UQW1b_v2_25_248             = Img.DSARay_UQW1b_v2_25_248             + wdr1 * im_dr;
    Img.SoftDSARay_UQW1b_v2_25_248         = Img.SoftDSARay_UQW1b_v2_25_248         + wsr1 * im_sr;
    Img.SoftDSARay_UQW1b_v2_PSAEw2_25_248  = Img.SoftDSARay_UQW1b_v2_PSAEw2_25_248  + wsrw * im_sr;

    spec_res.DSA_PH_25_248(idx_f)                     = rms(wd1  * im_ph(rm, 3));
    spec_res.DSA_IQ70_25_248(idx_f)                   = rms(wd1  * im_iq(rm, 3));
    spec_res.DSA_W1b_25_248(idx_f)                    = rms(wd1  * im_w1(rm, 3));
    spec_res.DSA_UQW1b_v2_25_124(idx_f)               = rms(wd1  * o_uq_raw(rm, 3));
    spec_res.DSA_UQW1b_v2_25_248(idx_f)               = rms(wd1  * im_uq(rm, 3));
    spec_res.DSA_UQW1b_v2_B300_25_248(idx_f)          = rms(wd1  * im_uqb3(rm, 3));
    spec_res.DSA_UQW1b_v2_PSAEw2_25_248(idx_f)        = rms(wdw  * im_uq(rm, 3));
    spec_res.DSA_UQW1b_v2_PSAE2_25_248(idx_f)         = rms(wd2  * im_uq(rm, 3));
    spec_res.DSA_UQW1b_v2_Amp_248(idx_f)              = rms(wd1  * im_uqa(rm, 3));
    spec_res.SA_UQW1b_v2_25_248(idx_f)                = rms(ws1  * im_sa(rm, 3));
    spec_res.DSARay_UQW1b_v2_25_248(idx_f)            = rms(wdr1 * im_dr(rm, 3));
    spec_res.SoftDSARay_UQW1b_v2_25_248(idx_f)        = rms(wsr1 * im_sr(rm, 3));
    spec_res.SoftDSARay_UQW1b_v2_PSAEw2_25_248(idx_f) = rms(wsrw * im_sr(rm, 3));

    % Accumulate Odd / Even Split-Half in Full, Mid [15-28], and High [28-40]
    b_flags = [true, (f >= 15.0 && f <= 28.0), (f >= 28.0 && f <= 40.0)];
    sh_pairs = {
        'DSA_R0_Eq_248',              o_r0,         e_r0;
        'DSA_PH_25_248',              o_ph,         e_ph;
        'DSA_IQ70_25_248',            o_iq,         e_iq;
        'DSA_W1b_25_248',             o_w1,         e_w1;
        'DSA_UQW1b_v2_25_248',        wd1*o_uq_raw, wd1*e_uq_raw;
        'DSA_UQW1b_v2_B300_25_248',   o_b3,         e_b3;
        'DSA_UQW1b_v2_PSAEw2_25_248', wdw*o_uq_raw, wdw*e_uq_raw;
        'SA_UQW1b_v2_25_248',         o_sa,         e_sa;
        'DSARay_UQW1b_v2_25_248',     o_dr,         e_dr;
        'SoftDSARay_UQW1b_v2_25_248', o_sr,         e_sr
    };
    for ib = 1:3
        if ~b_flags(ib), continue; end
        bn = bands{ib};
        for ip = 1:size(sh_pairs, 1)
            k = sh_pairs{ip, 1};
            SH_o.(bn).(k) = SH_o.(bn).(k) + sh_pairs{ip, 2};
            SH_e.(bn).(k) = SH_e.(bn).(k) + sh_pairs{ip, 3};
        end
    end

    % Balanced Paired-Half (Half-1 vs Half-2, zero 3D crossline offset mismatch!)
    p1_r0 = wd1 * double(real(D.J0p1_dsa)); p2_r0 = wd1 * double(real(D.J0p2_dsa));
    p1_ph = wd1 * eval_2mom_gen(D.J0p1_dsa, D.J1p1_dsa, mu_info.dsa.mu_p1, iv_d_eb, f, ms, 0, 25, xg, s70, 'PH');
    p2_ph = wd1 * eval_2mom_gen(D.J0p2_dsa, D.J1p2_dsa, mu_info.dsa.mu_p2, iv_d_eb, f, ms, 0, 25, xg, s70, 'PH');
    p1_iq = wd1 * eval_2mom_gen(D.J0p1_dsa, D.J1p1_dsa, mu_info.dsa.mu_p1, iv_d_eb, f, ms, 0, 25, xg, s70, 'IQ70');
    p2_iq = wd1 * eval_2mom_gen(D.J0p2_dsa, D.J1p2_dsa, mu_info.dsa.mu_p2, iv_d_eb, f, ms, 0, 25, xg, s70, 'IQ70');
    p1_w1 = wd1 * eval_2mom_gen(D.J0p1_dsa, D.J1p1_dsa, mu_info.dsa.mu_p1, iv_d_eb, f, ms, 0, 25, xg, s70, 'WIENER');
    p2_w1 = wd1 * eval_2mom_gen(D.J0p2_dsa, D.J1p2_dsa, mu_info.dsa.mu_p2, iv_d_eb, f, ms, 0, 25, xg, s70, 'WIENER');
    p1_uq = wd1 * double(v2.eval_2moment_uqw1b(D.J0p1_dsa,  D.J1p1_dsa,  mu_info.dsa.mu_p1,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s70));
    p2_uq = wd1 * double(v2.eval_2moment_uqw1b(D.J0p2_dsa,  D.J1p2_dsa,  mu_info.dsa.mu_p2,  iv_d_eb,  f, ms, cfg.sig, 25, xg, s70));
    p1_sr = wsr1* double(v2.eval_2moment_uqw1b(D.J0p1_sray, D.J1p1_sray, mu_info.sray.mu_p1, iv_sr_eb, f, ms, cfg.sig, 25, xg, s70));
    p2_sr = wsr1* double(v2.eval_2moment_uqw1b(D.J0p2_sray, D.J1p2_sray, mu_info.sray.mu_p2, iv_sr_eb, f, ms, cfg.sig, 25, xg, s70));
    psh_pairs = {
        'DSA_R0_Eq_248',              p1_r0, p2_r0;
        'DSA_PH_25_248',              p1_ph, p2_ph;
        'DSA_IQ70_25_248',            p1_iq, p2_iq;
        'DSA_W1b_25_248',             p1_w1, p2_w1;
        'DSA_UQW1b_v2_25_248',        p1_uq, p2_uq;
        'SoftDSARay_UQW1b_v2_25_248', p1_sr, p2_sr
    };
    for ib = 1:3
        if ~b_flags(ib), continue; end
        bn = bands{ib};
        for ip = 1:size(psh_pairs, 1)
            k = psh_pairs{ip, 1};
            PSH_1.(bn).(k) = PSH_1.(bn).(k) + psh_pairs{ip, 2};
            PSH_2.(bn).(k) = PSH_2.(bn).(k) + psh_pairs{ip, 3};
        end
    end
    if mod(idx_f, 30) == 0 || idx_f == nf_run
        fprintf('  Pass2B stacked f=%5.2f Hz (%3d/%d)\n', f, idx_f, nf_run);
    end
end

%% ========================================================================
%  EVALUATE ALL METRICS (F-5, F-14 +-30m & +-60m, Smile, Slope, G_HF, Split-Half)
%  ========================================================================
wz_res = (z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_mid = (z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
vm_in  = P.vmig(P.in{1}, P.in{2});
vr     = median(vm_in(wz_res, wx_res), 'all');
kfix   = 2 * [8.0, 40.0] / vr * 1000.0;

A_r0_prep = core.prep_image(Img.RAW_R0_248, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
[kr0, ~]  = core.res_band(A_r0_prep(wz_res, wx_res), P.dx, 512);

w5  = core.load_well(fullfile(well_dir, 'well_F-5.bin'),  z_in, x_in);
w14 = core.load_well(fullfile(well_dir, 'well_F-14.bin'), z_in, x_in);
rb5_fix  = core.bp_z(w5.rw,  w5.dzw,  kfix(1), kfix(2));
rb5_r0   = core.bp_z(w5.rw,  w5.dzw,  kr0(1),  kr0(2));
rb14_fix = core.bp_z(w14.rw, w14.dzw, kfix(1), kfix(2));

fm   = (f_run >= 6.0  & f_run <= 38.0);
f_hf = (f_run >= 28.0 & f_run <= 40.0);

res = struct('dataset', 'volve_4_45hz_248shot_v3', 'smoke', smoke, 'nshot', ns, 'n_freq', nf_run, ...
             'f', f_run, 'm', ms, 'v_r', vr, 'kfix', kfix, 'kr0', kr0, ...
             'med_w_EB_dsa', median(priors.dsa.w_eb), 'med_w_EB_sray', median(priors.sray.w_eb), ...
             'snr_dsa_eb', priors.dsa.snr_med_eb, 'snr_dsa_b300', priors.dsa.snr_med_b300, ...
             'snr_sray_eb', priors.sray.snr_med_eb, ...
             'spec_res', spec_res, 'res_slope', struct(), 'G_HF_28_40', struct(), ...
             'methods', struct(), 'split_half', struct(), 'elapsed_s', 0);

fprintf('\n=== GOAL STAGE C: VOLVE 4-45 Hz FULL 248-SHOT RESULTS (21 Methods) ===\n');
for ik = 1:numel(mkeys)
    k = mkeys{ik}; M = Img.(k); nc = size(M, 2); sv = spec_res.(k);
    pf = polyfit(f_run(fm), log(max(sv(fm), 1e-30)), 1);
    res.res_slope.(k) = pf(1);
    res.G_HF_28_40.(k) = median(sv(f_hf) ./ max(spec_res.DSA_R0_Eq_248(f_hf), 1e-30));

    f5_fix = zeros(1,nc); f5_r0 = zeros(1,nc); f5_l0 = zeros(1,nc); f5_lag = zeros(1,nc);
    f14_30 = zeros(1,nc); f14_l0 = zeros(1,nc); f14_lag30 = zeros(1,nc);
    f14_60 = zeros(1,nc); f14_lag60 = zeros(1,nc);
    cen = zeros(1,nc); smf = zeros(1,nc);
    for c = 1:nc
        A = core.prep_image(M(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        [f5_fix(c),  f5_lag(c),    f5_l0(c) ] = core.well_tie_full(A, w5,  rb5_fix,  P.dx, kfix(1), kfix(2), 20.0, 30.0);
        [f5_r0(c),   ~,            ~        ] = core.well_tie_full(A, w5,  rb5_r0,   P.dx, kr0(1),  kr0(2),  20.0, 30.0);
        [f14_30(c),  f14_lag30(c), f14_l0(c)] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 30.0);
        [f14_60(c),  f14_lag60(c), ~        ] = core.well_tie_full(A, w14, rb14_fix, P.dx, kfix(1), kfix(2), 20.0, 60.0);
        [~, cen(c)] = core.res_band(A(wz_res, wx_res), P.dx, 512);
        smf(c) = core.steep_smile_frac(A(wz_mid, wx_res), P.dx, 25.0, 3.0, 40.0);
    end
    res.methods.(k) = struct('F5_fix', f5_fix, 'F5_fix_mean', mean(f5_fix), ...
        'F5_r0', f5_r0, 'F5_r0_mean', mean(f5_r0), ...
        'F5_ZeroLag', f5_l0, 'F5_BestLag_m', f5_lag, ...
        'F14_30m', f14_30, 'F14_30m_mean', mean(f14_30), 'F14_ZeroLag', f14_l0, 'F14_BestLag30_m', f14_lag30, ...
        'F14_60m', f14_60, 'F14_60m_mean', mean(f14_60), 'F14_BestLag60_m', f14_lag60, ...
        'Res_Cen', cen, 'Smile_Frac', smf, 'Res_Slope', pf(1), 'G_HF_28_40', res.G_HF_28_40.(k));
    c3 = min(3, nc);
    fprintf('  %-33s | fix=%.4f (L0=%+.3f,%+3.0fm) | F14(30/60)=%+.3f/%+.3f | Sm=%.3f | sl=%+.4f | G_HF=%.2fx\n', ...
        k, mean(f5_fix), f5_l0(c3), f5_lag(c3), mean(f14_30), mean(f14_60), smf(c3), pf(1), res.G_HF_28_40.(k));
end

fprintf('\n=== GOAL STAGE C: UNALIASED ODD(124) vs EVEN(124) SHOT SPLIT-HALF COHERENCE ===\n');
for ik = 1:numel(sh_keys)
    k = sh_keys{ik}; nc = size(SH_o.full.(k), 2);
    st = struct();
    for ib = 1:3
        bn = bands{ib}; coh = zeros(1, nc);
        for c = 1:nc
            Ao = core.prep_image(SH_o.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            Ae = core.prep_image(SH_e.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            coh(c) = corr_2d(Ao(wz_res, wx_res), Ae(wz_res, wx_res));
        end
        st.(['coh_' bn]) = coh;
        st.(['coh_' bn '_mean']) = mean(coh);
    end
    res.split_half.(k) = st;
    c3 = min(3, nc);
    fprintf('  %-28s | Full=%.4f | Mid[15-28]=%.4f | HF[28-40]=%.4f (m0.6=%.4f, m1.0=%.4f, m1.4=%.4f)\n', ...
        k, st.coh_full_mean, st.coh_mid_mean, st.coh_hf_mean, st.coh_hf(1), st.coh_hf(c3), st.coh_hf(end));
end

fprintf('\n=== GOAL STAGE C: BALANCED PAIRED-HALF (50/50 A+B) SPLIT-HALF COHERENCE ===\n');
res.paired_split_half = struct();
for ik = 1:numel(psh_keys)
    k = psh_keys{ik}; nc = size(PSH_1.full.(k), 2);
    st = struct();
    for ib = 1:3
        bn = bands{ib}; coh = zeros(1, nc);
        for c = 1:nc
            A1 = core.prep_image(PSH_1.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            A2 = core.prep_image(PSH_2.(bn).(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
            coh(c) = corr_2d(A1(wz_res, wx_res), A2(wz_res, wx_res));
        end
        st.(['coh_' bn]) = coh;
        st.(['coh_' bn '_mean']) = mean(coh);
    end
    res.paired_split_half.(k) = st;
    c3 = min(3, nc);
    fprintf('  %-28s | Full=%.4f | Mid[15-28]=%.4f | HF[28-40]=%.4f (m0.6=%.4f, m1.0=%.4f, m1.4=%.4f)\n', ...
        k, st.coh_full_mean, st.coh_mid_mean, st.coh_hf_mean, st.coh_hf(1), st.coh_hf(c3), st.coh_hf(end));
end

res.elapsed_s = toc(t_all);
tag = ternary(smoke, '_smoke', '');
fn_json = fullfile(res_dir, ['goal_volve45_248shot_v3' tag '.json']);
fid = fopen(fn_json, 'w'); fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s (total %.1fs)\n', fn_json, res.elapsed_s);

if ~smoke
    Img_s = struct();
    keep_imgs = {'RAW_R0_248', 'RAW_R0_124', 'DSA_R0_Eq_248', 'DSA_W1b_25_248', ...
                 'DSA_UQW1b_v2_25_248', 'DSA_UQW1b_v2_PSAEw2_25_248', ...
                 'SA_UQW1b_v2_25_248', 'DSARay_UQW1b_v2_25_248', 'SoftDSARay_UQW1b_v2_25_248'};
    for ik = 1:numel(keep_imgs), Img_s.(keep_imgs{ik}) = single(Img.(keep_imgs{ik})); end
    save(fullfile('D:\tmp_uqrtm_geophys_20261126', 'volve45_248shot_v3_imgs.mat'), 'Img_s', 'res', 'z_in', 'x_in', '-v7.3');
    fprintf('Saved compact 2D images for plotting.\n');
end
end

function s = ternary(cond, a, b)
if cond, s = a; else, s = b; end
end

function r = corr_2d(A, B)
a = A(:) - mean(A(:)); b = B(:) - mean(B(:));
r = sum(a .* b) / max(sqrt(sum(a.^2) * sum(b.^2)), 1e-30);
end

function Img_f = eval_2mom_gen(J0, J1, mu_tr, iv_f, f, ms, sig, fref, xg, s70, mode)
nm = numel(ms); nin = numel(J0); Img_f = zeros(nin, nm);
dxg = double(xg(2) - xg(1)); ntab = numel(xg);
T = uq_tab(f, double(xg), sig, fref); ivs = double(iv_f(:)); s70d = double(s70);
ta = T.A(:); tc = T.C(:); tp = T.P(:);
for im = 1:nm
    u0 = (double(mu_tr(:)) / ms(im)) / dxg; up = min(u0 + 1.0, ntab - 1.001);
    H0 = eval_H(ta, tc, tp, u0, ivs, s70d, mode);
    Hp = eval_H(ta, tc, tp, up, ivs, s70d, mode);
    dH = (Hp - H0) / dxg;
    Img_f(:, im) = real(H0 .* double(J0(:)) + (1.0/ms(im)) * dH .* double(J1(:)));
end
end

function H = eval_H(ta, tc, tp, u, ivs, s70, mode)
u = u(:); i0 = min(max(floor(u), 0), numel(ta) - 2); ww = u - i0; idx = i0 + 1;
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
