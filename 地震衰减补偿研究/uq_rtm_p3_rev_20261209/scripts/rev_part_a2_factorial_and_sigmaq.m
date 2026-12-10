function rev_part_a2_factorial_and_sigmaq(nthreads)
% R-WP2 (Part A2): Same-Cap Single-Factor Operator Decomposition, Matched-Gain Frontier,
% and Fixed sigma_Q vs Training-Data-Estimated sigma_hat_Q (Field + Synthetic MC + Marmousi-II).
% (uq_rtm_p3_rev_20261209). Strictly read-only on P1/P2/P3 caches.
%
% Outputs:
%   results/rev_a2_factorial_and_sigmaq.json

if nargin < 1 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
addpath(here);
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
U    = p3_rev_utils();
cfg  = core.default_cfg('field_obc');
s70  = single(core.gain_s_exact(70));
s20  = single(core.gain_s_exact(20));

out = struct( ...
    'experiment', 'uq_rtm_p3_rev_20261209_part_a2_factorial_and_sigmaq', ...
    'status_label', 'POST_HOC_REVISION_ANALYSIS_AND_SYNTHETIC_MC_BENCHMARK', ...
    'alpha_degeneracy_proof_note', ['In uq_rtm_p2_core.uq_tab_rel (L183-188), when sig == 0 the prior ' ...
        'collapses to a Dirac delta at x = x_hat, so alpha drops out identically (T.A = exp((pi*f - i*k)*x)). ' ...
        'Therefore (sig=0, alpha=0) [W1b20] -> (sig=0.447, alpha=0) [UQW1b20] -> (sig=0.447, alpha=0.50) [UQWSym20] ' ...
        'is the unique valid two-step single-factor path; mean_unbiased (false -> true) is additionally factored ' ...
        'via UQW1b20_MU and UQWSym20_MU to remove the lognormal mean shift exp(0.5*0.447^2) = 1.1051 (+10.51%).'], ...
    'lognormal_mean_ratio_sig0447', exp(0.5 * cfg.sig^2), ...
    'field_matched_gain_and_factorial', struct(), ...
    'field_fixed_vs_estimated_sigma_cv8', struct(), ...
    'synthetic_mc_2000trials', struct(), ...
    'marmousi2_sigma_sweep_signal_and_p2_5seed', struct());

line_specs = { ...
    struct('tag','volve5065', 'q0',120.0, 'fref',25.0, 'z_mute',150.0, 'anc_z',[1000,1600], 'ovb_z',[1600,2400], 'res_z',[2600,3200], ...
           'x_rng',[-2500,1500], 'psae_fit',[6,22], 'f_mid',14.5, 'q_fit',[6,23], 'band_hf',[18,24], 'n_blk',8), ...
    struct('tag','viking_w4', 'q0',100.0, 'fref',25.0, 'z_mute',400.0, 'anc_z',[900,1500],  'ovb_z',[1500,2200], 'res_z',[2200,3100], ...
           'x_rng',[10300,13100], 'psae_fit',[10,32], 'f_mid',21.5, 'q_fit',[10,34], 'band_hf',[24,34], 'n_blk',8), ...
    struct('tag','viking_w5', 'q0',100.0, 'fref',25.0, 'z_mute',400.0, 'anc_z',[900,1500],  'ovb_z',[1500,2500], 'res_z',[2500,3700], ...
           'x_rng',[19850,22650], 'psae_fit',[10,32], 'f_mid',21.5, 'q_fit',[10,34], 'band_hf',[24,34], 'n_blk',8)};

m_grid = [0.45, 0.52, 0.60, 0.72, 0.85, 1.00, 1.20, 1.50, 2.00];

% Load A1 strict fold estimates if available so sigma_hat_se / sigma_hat_pred match A1 verbatim
a1_path = fullfile(res_dir, 'rev_a1_strict_cv_and_id.json');
assert(isfile(a1_path), 'Run rev_part_a1_strict_cv_and_id first so A2 shares exact fold estimates.');
A1 = jsondecode(fileread(a1_path));

chk_dir = 'D:\tmp_uqrtm_p3_rev_20261209\a2_chk';
if ~isfolder(chk_dir), mkdir(chk_dir); end

mc_chk = fullfile(chk_dir, 'mc_2000.mat');
if isfile(mc_chk)
    SM_mc = load(mc_chk, 'mc'); out.synthetic_mc_2000trials = SM_mc.mc; clear SM_mc
else
    fprintf('=== [Part A2] Running 2,000-trial 5-regime synthetic MC (coverage + ID-Rule + sigma_Q) ===\n');
    drawnow;
    mc = run_synthetic_mc(2000, 20261209, cfg.sig, double(s20), core, U);
    save([mc_chk '.tmp'], 'mc', '-v7.3', '-mat'); movefile([mc_chk '.tmp'], mc_chk, 'f');
    out.synthetic_mc_2000trials = mc; clear mc
end

mm_chk = fullfile(chk_dir, 'marm2_sigma.mat');
if isfile(mm_chk)
    SM_mm = load(mm_chk, 'mm'); out.marmousi2_sigma_sweep_signal_and_p2_5seed = SM_mm.mm; clear SM_mm
else
    fprintf('=== [Part A2] Evaluating Marmousi-II cached 4-SLS GSLS-FD multi-sigma signal fidelity + P2 5-seed table ===\n');
    drawnow;
    mm = run_marmousi2_sigma_check(cfg.sig, s20, core, U);
    save([mm_chk '.tmp'], 'mm', '-v7.3', '-mat'); movefile([mm_chk '.tmp'], mm_chk, 'f');
    out.marmousi2_sigma_sweep_signal_and_p2_5seed = mm; clear mm
end

for il = 1:numel(line_specs)
    ls = line_specs{il};
    cfg_l = cfg; cfg_l.z_mute_m = ls.z_mute;
    lchk = fullfile(chk_dir, ['line_' ls.tag '.mat']);
    if isfile(lchk)
        SL = load(lchk, 'fg', 'fs'); fg = SL.fg; fs = SL.fs; clear SL
        fprintf('=== [Part A2] Loaded checkpoint %s ===\n', ls.tag);
    else
        fprintf('=== [Part A2] Field factorial, matched-gain & sigma_Q test: %s ===\n', ls.tag);
        drawnow;
        [fg, fs] = run_field_factorial_and_sigma(ls, cfg_l, m_grid, A1.p3_lines.(ls.tag), s70, s20, core, U);
        save([lchk '.tmp'], 'fg', 'fs', '-v7.3', '-mat'); movefile([lchk '.tmp'], lchk, 'f');
    end
    out.field_matched_gain_and_factorial.(ls.tag)   = fg;
    out.field_fixed_vs_estimated_sigma_cv8.(ls.tag) = fs;
end

out.elapsed_s = toc(t_all);
fn_out = fullfile(res_dir, 'rev_a2_factorial_and_sigmaq.json');
U.write_json_atomic(fn_out, out);
fprintf('=== [Part A2] Saved %s in %.1f s ===\n', fn_out, out.elapsed_s);
end

function [fg, fs] = run_field_factorial_and_sigma(ls, cfg, m_grid, a1_line, s70, s20, core, U)
t0 = tic;
base_dir = fullfile('D:\tmp_uqrtm_p3_field_20261209', ls.tag);
p1_dir   = fullfile(base_dir, 'p1_moments');
pr_dir   = fullfile(base_dir, 'priors');
M = jsondecode(fileread(fullfile(base_dir, 'meta.json')));
dx = double(M.dx); npml = double(M.npml);
nzi = double(M.nzi); nxi = double(M.nxi); nin = nzi * nxi;
x_in = double(M.xmin) + ((1:double(M.nx)) - npml - 1) * dx; x_in = x_in(npml + (1:nxi));
z_in = ((1:double(M.nz)) - npml - 1) * dx; z_in = z_in(npml + (1:nzi));
[Zin, Xin] = ndgrid(z_in, x_in);
f_run = double(M.f(:)'); nf = numel(f_run); nm = numel(m_grid);
fm = (f_run >= ls.q_fit(1) - 1e-9) & (f_run <= ls.q_fit(2) + 1e-9);
f_hf = (f_run >= ls.band_hf(1) - 1e-9) & (f_run <= ls.band_hf(2) + 1e-9);
wz_res = find(z_in >= ls.res_z(1) & z_in <= ls.res_z(2));
wx_res = find(x_in >= ls.x_rng(1) & x_in <= ls.x_rng(2));
wz_ovb = find(z_in >= ls.ovb_z(1) & z_in <= ls.ovb_z(2));
rm = find((Zin >= ls.res_z(1) & Zin <= ls.res_z(2)) & (Xin >= ls.x_rng(1) & Xin <= ls.x_rng(2)));

SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info');
mu_sb = SM.mu_info.sb2; clear SM
xg = single(linspace(0, 1.05 * double(mu_sb.max_ts) / (0.40 * 30.0 / ls.q0) + 1e-6, 1601));

SPf = load(fullfile(pr_dir, 'pr_sb2_full.mat'), 'iv_eb', 'psae');
iv_f = SPf.iv_eb; we_f = single(SPf.psae.W_psae1); clear SPf
SP1 = load(fullfile(pr_dir, 'pr_sb2_p1.mat'), 'iv_eb', 'psae');
iv_p1 = SP1.iv_eb; we_p1 = single(SP1.psae.W_psae1); clear SP1
SP2 = load(fullfile(pr_dir, 'pr_sb2_p2.mat'), 'iv_eb', 'psae');
iv_p2 = SP2.iv_eb; we_p2 = single(SP2.psae.W_psae1); clear SP2

% Operators for fine matched-gain frontier at Q_nom (sb2)
ops_m = { ...
    {'W1b20',       0.0,     0.00, s20, false}, ...
    {'UQW1b20',     cfg.sig, 0.00, s20, false}, ...
    {'UQW1b20_MU',  cfg.sig, 0.00, s20, true},  ...
    {'UQWRel025_20',cfg.sig, 0.25, s20, false}, ...
    {'UQWSym20',    cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', cfg.sig, 0.50, s20, true},  ...
    {'W1b',         0.0,     0.00, s70, false}, ...
    {'UQW1b',       cfg.sig, 0.00, s70, false}, ...
    {'UQWSym',      cfg.sig, 0.50, s70, false}};

% Exact vertically-padded ROI indices (mathematically bit-identical to full-interior prep_image!)
pad_z = ceil(3.0 * cfg.bg_sigma_m / dx);
iz_f  = max(1, min([wz_ovb(:); wz_res(:)]) - pad_z) : min(nzi, max([wz_ovb(:); wz_res(:)]) + pad_z);
iz_h  = max(1, min(wz_res) - pad_z) : min(nzi, max(wz_res) + pad_z);
nz_f  = numel(iz_f); nz_h = numel(iz_h); nx_r = numel(wx_res);
n_rf  = nz_f * nx_r; n_rh = nz_h * nx_r;
[Zgf, Xgf] = ndgrid(iz_f, wx_res); roi_f = sub2ind([nzi, nxi], Zgf(:), Xgf(:));
[Zgh, Xgh] = ndgrid(iz_h, wx_res); roi_h = sub2ind([nzi, nxi], Zgh(:), Xgh(:));
z_rf = z_in(iz_f); z_rh = z_in(iz_h);
loc_res_f = wz_res - iz_f(1) + 1;
loc_ovb_f = wz_ovb - iz_f(1) + 1;
loc_res_h = wz_res - iz_h(1) + 1;
[Zlr_f, Xlr_f] = ndgrid(loc_res_f, 1:nx_r); rm_in_f = sub2ind([nz_f, nx_r], Zlr_f(:), Xlr_f(:));
[Zlr_h, Xlr_h] = ndgrid(loc_res_h, 1:nx_r); rm_in_h = sub2ind([nz_h, nx_r], Zlr_h(:), Xlr_h(:));
mu_rf = mu_sb.mu(roi_f); mu_p1_rh = mu_sb.mu_p1(roi_h); mu_p2_rh = mu_sb.mu_p2(roi_h);

Img_f = struct(); sp_f = struct();
H1_i = struct(); H2_i = struct(); H1_s = struct(); H2_s = struct();
sp_p1_i = struct(); sp_p2_i = struct();
for io = 1:numel(ops_m)
    on = ops_m{io}{1};
    Img_f.(on) = zeros(n_rf, nm, 'single');
    sp_f.(on)  = zeros(nm, nf);
    H1_i.(on)  = zeros(n_rh, nm, 'single'); H2_i.(on) = zeros(n_rh, nm, 'single');
    H1_s.(on)  = zeros(n_rh, nm, 'single'); H2_s.(on) = zeros(n_rh, nm, 'single');
    sp_p1_i.(on) = zeros(nm, nf); sp_p2_i.(on) = zeros(nm, nf);
end
Img_eq = zeros(n_rf, 1, 'single'); sp_eq = zeros(1, nf);
H1_eq_i = zeros(n_rh, 1, 'single'); H2_eq_i = H1_eq_i; H1_eq_s = H1_eq_i; H2_eq_s = H1_eq_i;
sp_p1_eq = zeros(1, nf); sp_p2_eq = zeros(1, nf);

for jf = 1:nf
    f = f_run(jf); in_hf = f_hf(jf);
    if in_hf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), ...
            'J0_sb2','J1_sb2','J2_sb2','J0p1_sb2','J1p1_sb2','J0p2_sb2','J1p2_sb2');
    else
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2','J1_sb2','J2_sb2');
    end
    j0f = D.J0_sb2(roi_f); j1f = D.J1_sb2(roi_f); j2f = D.J2_sb2(roi_f);
    ve = we_f(jf) * real(j0f);
    Img_eq = Img_eq + ve;
    sp_eq(jf) = sqrt(mean(double(ve(rm_in_f)).^2));
    if in_hf
        j01 = D.J0p1_sb2(roi_h); j11 = D.J1p1_sb2(roi_h);
        j02 = D.J0p2_sb2(roi_h); j12 = D.J1p2_sb2(roi_h);
        v1i = we_p1(jf) * real(j01); v2i = we_p2(jf) * real(j02);
        v1s = we_f(jf)  * real(j01); v2s = we_f(jf)  * real(j02);
        H1_eq_i = H1_eq_i + v1i; H2_eq_i = H2_eq_i + v2i;
        H1_eq_s = H1_eq_s + v1s; H2_eq_s = H2_eq_s + v2s;
        sp_p1_eq(jf) = sqrt(mean(double(v1i(rm_in_h)).^2));
        sp_p2_eq(jf) = sqrt(mean(double(v2i(rm_in_h)).^2));
        ivj1 = iv_p1(roi_h, jf); ivj2 = iv_p2(roi_h, jf); ivfh = iv_f(roi_h, jf);
    end
    ivjf = iv_f(roi_f, jf);
    for io = 1:numel(ops_m)
        op = ops_m{io}; on = op{1};
        vf = we_f(jf) * core.eval_3moment_rel(j0f, j1f, j2f, mu_rf, ivjf, f, m_grid, op{2}, op{3}, ls.fref, xg, op{4}, op{5});
        Img_f.(on) = Img_f.(on) + vf;
        sp_f.(on)(:, jf) = sqrt(mean(double(vf(rm_in_f, :)).^2, 1))';
        if in_hf
            u1i = we_p1(jf) * core.eval_2moment_rel(j01, j11, mu_p1_rh, ivj1, f, m_grid, op{2}, op{3}, ls.fref, xg, op{4}, op{5});
            u2i = we_p2(jf) * core.eval_2moment_rel(j02, j12, mu_p2_rh, ivj2, f, m_grid, op{2}, op{3}, ls.fref, xg, op{4}, op{5});
            H1_i.(on) = H1_i.(on) + u1i; H2_i.(on) = H2_i.(on) + u2i;
            sp_p1_i.(on)(:, jf) = sqrt(mean(double(u1i(rm_in_h, :)).^2, 1))';
            sp_p2_i.(on)(:, jf) = sqrt(mean(double(u2i(rm_in_h, :)).^2, 1))';

            u1s = we_f(jf) * core.eval_2moment_rel(j01, j11, mu_p1_rh, ivfh, f, m_grid, op{2}, op{3}, ls.fref, xg, op{4}, op{5});
            u2s = we_f(jf) * core.eval_2moment_rel(j02, j12, mu_p2_rh, ivfh, f, m_grid, op{2}, op{3}, ls.fref, xg, op{4}, op{5});
            H1_s.(on) = H1_s.(on) + u1s; H2_s.(on) = H2_s.(on) + u2s;
        end
    end
end
clear iv_p1 iv_p2

% Score R0_Eq & all frontier curves
Aeq = core.prep_image(Img_eq, nz_f, nx_r, z_rf, dx, cfg.bg_sigma_m, cfg.z_mute_m);
[~, cen_eq] = core.res_band(Aeq(loc_res_f, :), dx, 256);
sm_eq = core.steep_smile_frac(Aeq(loc_ovb_f, :), dx, 25.0, 3.0, 25.0);
sl_eq = U.polyval_slope(f_run(fm), log(max(sp_eq(fm), 1e-30)));
A1eq = core.prep_image(H1_eq_i, nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
A2eq = core.prep_image(H2_eq_i, nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
ci_eq = core.cc(A1eq(loc_res_h, :), A2eq(loc_res_h, :));
A1es = core.prep_image(H1_eq_s, nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
A2es = core.prep_image(H2_eq_s, nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
cs_eq = core.cc(A1es(loc_res_h, :), A2es(loc_res_h, :));

curves = struct();
for io = 1:numel(ops_m)
    on = ops_m{io}{1};
    ghf_f = zeros(1, nm); ghf_hi = zeros(1, nm); sl_v = zeros(1, nm);
    cen_v = zeros(1, nm); sm_v = zeros(1, nm); ci_v = zeros(1, nm); cs_v = zeros(1, nm);
    for c = 1:nm
        ghf_f(c) = median(sp_f.(on)(c, f_hf) ./ max(sp_eq(f_hf), 1e-30));
        g1 = median(sp_p1_i.(on)(c, f_hf) ./ max(sp_p1_eq(f_hf), 1e-30));
        g2 = median(sp_p2_i.(on)(c, f_hf) ./ max(sp_p2_eq(f_hf), 1e-30));
        ghf_hi(c) = sqrt(g1 * g2);
        sl_v(c) = U.polyval_slope(f_run(fm), log(max(sp_f.(on)(c, fm), 1e-30)));
        Af = core.prep_image(Img_f.(on)(:, c), nz_f, nx_r, z_rf, dx, cfg.bg_sigma_m, cfg.z_mute_m);
        [~, cen_v(c)] = core.res_band(Af(loc_res_f, :), dx, 256);
        sm_v(c) = core.steep_smile_frac(Af(loc_ovb_f, :), dx, 25.0, 3.0, 25.0);
        B1 = core.prep_image(H1_i.(on)(:, c), nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
        B2 = core.prep_image(H2_i.(on)(:, c), nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
        ci_v(c) = core.cc(B1(loc_res_h, :), B2(loc_res_h, :));
        C1 = core.prep_image(H1_s.(on)(:, c), nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
        C2 = core.prep_image(H2_s.(on)(:, c), nz_h, nx_r, z_rh, dx, cfg.bg_sigma_m, cfg.z_mute_m);
        cs_v(c) = core.cc(C1(loc_res_h, :), C2(loc_res_h, :));
    end
    curves.(on) = struct('sig', ops_m{io}{2}, 'alpha', ops_m{io}{3}, 'mean_unbiased', ops_m{io}{5}, ...
        'G_HF_full', ghf_f, 'G_HF_half_geom', ghf_hi, 'res_slope', sl_v, ...
        'Res_Cen', cen_v, 'Smile_Frac', sm_v, 'coh_hf_indep_paired', ci_v, 'coh_hf_shared_paired', cs_v);
end
clear Img_f H1_i H2_i H1_s H2_s

% Interpolate all s20 operators onto matched G_HF_full targets (at UQWSym20 m=1.0 and UQWSym20 m=0.6!)
i06 = find(abs(m_grid - 0.60) < 1e-9, 1);
i10 = find(abs(m_grid - 1.00) < 1e-9, 1);
g_targets = [curves.UQW1b20.G_HF_full(i10), curves.W1b20.G_HF_full(i10), curves.UQWSym20.G_HF_full(i06)];
g_labels  = {'at_UQW1b20_m10', 'at_W1b20_m10', 'at_UQWSym20_m06'};
matched = struct();
for ig = 1:numel(g_targets)
    gt = g_targets(ig);
    st_g = struct('target_G_HF_full', gt);
    for on_c = {'W1b20','UQW1b20','UQW1b20_MU','UQWRel025_20','UQWSym20','UQWSym20_MU'}
        on = on_c{1}; cv = curves.(on);
        [gu, ui] = unique(cv.G_HF_full, 'stable');
        [gs, ord] = sort(gu);
        ci_s = cv.coh_hf_indep_paired(ui(ord));
        cs_s = cv.coh_hf_shared_paired(ui(ord));
        cn_s = cv.Res_Cen(ui(ord));
        sl_s = cv.res_slope(ui(ord));
        if gt >= gs(1) && gt <= gs(end)
            st_g.(on) = struct( ...
                'coh_indep', interp1(gs, ci_s, gt, 'linear'), ...
                'coh_shared', interp1(gs, cs_s, gt, 'linear'), ...
                'Res_Cen', interp1(gs, cn_s, gt, 'linear'), ...
                'res_slope', interp1(gs, sl_s, gt, 'linear'));
        else
            st_g.(on) = struct('coh_indep', NaN, 'coh_shared', NaN, 'Res_Cen', NaN, 'res_slope', NaN);
        end
    end
    matched.(g_labels{ig}) = st_g;
end

% Exact single-factor summary at m=0.6 and m=1.0
sf_at = struct();
for pair = {{'m06', i06}, {'m10', i10}}
    lbl = pair{1}{1}; idx = pair{1}{2};
    w = curves.W1b20; u = curves.UQW1b20; um = curves.UQW1b20_MU; s = curves.UQWSym20; smu = curves.UQWSym20_MU;
    sf_at.(lbl) = struct( ...
        'W1b20',       struct('G_HF',w.G_HF_full(idx),'slope',w.res_slope(idx),'Res_Cen',w.Res_Cen(idx),'coh_indep',w.coh_hf_indep_paired(idx),'coh_shared',w.coh_hf_shared_paired(idx)), ...
        'UQW1b20',     struct('G_HF',u.G_HF_full(idx),'slope',u.res_slope(idx),'Res_Cen',u.Res_Cen(idx),'coh_indep',u.coh_hf_indep_paired(idx),'coh_shared',u.coh_hf_shared_paired(idx)), ...
        'UQW1b20_MU',  struct('G_HF',um.G_HF_full(idx),'slope',um.res_slope(idx),'Res_Cen',um.Res_Cen(idx),'coh_indep',um.coh_hf_indep_paired(idx),'coh_shared',um.coh_hf_shared_paired(idx)), ...
        'UQWSym20',    struct('G_HF',s.G_HF_full(idx),'slope',s.res_slope(idx),'Res_Cen',s.Res_Cen(idx),'coh_indep',s.coh_hf_indep_paired(idx),'coh_shared',s.coh_hf_shared_paired(idx)), ...
        'UQWSym20_MU', struct('G_HF',smu.G_HF_full(idx),'slope',smu.res_slope(idx),'Res_Cen',smu.Res_Cen(idx),'coh_indep',smu.coh_hf_indep_paired(idx),'coh_shared',smu.coh_hf_shared_paired(idx)), ...
        'step1_sig_0_to_0447_a0',      struct('d_G_HF',u.G_HF_full(idx)-w.G_HF_full(idx),'d_coh_indep',u.coh_hf_indep_paired(idx)-w.coh_hf_indep_paired(idx),'d_coh_shared',u.coh_hf_shared_paired(idx)-w.coh_hf_shared_paired(idx),'d_Res_Cen',u.Res_Cen(idx)-w.Res_Cen(idx)), ...
        'step2_alpha_0_to_050_s0447',  struct('d_G_HF',s.G_HF_full(idx)-u.G_HF_full(idx),'d_coh_indep',s.coh_hf_indep_paired(idx)-u.coh_hf_indep_paired(idx),'d_coh_shared',s.coh_hf_shared_paired(idx)-u.coh_hf_shared_paired(idx),'d_Res_Cen',s.Res_Cen(idx)-u.Res_Cen(idx)), ...
        'step3_mu_false_to_true_a050', struct('d_G_HF',smu.G_HF_full(idx)-s.G_HF_full(idx),'d_coh_indep',smu.coh_hf_indep_paired(idx)-s.coh_hf_indep_paired(idx),'d_coh_shared',smu.coh_hf_shared_paired(idx)-s.coh_hf_shared_paired(idx),'d_Res_Cen',smu.Res_Cen(idx)-s.Res_Cen(idx)), ...
        'step1_mu_sig_0_to_0447_a0',   struct('d_G_HF',um.G_HF_full(idx)-w.G_HF_full(idx),'d_coh_indep',um.coh_hf_indep_paired(idx)-w.coh_hf_indep_paired(idx),'d_coh_shared',um.coh_hf_shared_paired(idx)-w.coh_hf_shared_paired(idx),'d_Res_Cen',um.Res_Cen(idx)-w.Res_Cen(idx)), ...
        'step2_mu_alpha_0_to_050',     struct('d_G_HF',smu.G_HF_full(idx)-um.G_HF_full(idx),'d_coh_indep',smu.coh_hf_indep_paired(idx)-um.coh_hf_indep_paired(idx),'d_coh_shared',smu.coh_hf_shared_paired(idx)-um.coh_hf_shared_paired(idx),'d_Res_Cen',smu.Res_Cen(idx)-um.Res_Cen(idx)));
end

fg = struct('q_nom', ls.q0, 'm_grid', m_grid, ...
    'R0_Eq', struct('G_HF_full',1.0,'res_slope',sl_eq,'Res_Cen',cen_eq,'Smile_Frac',sm_eq,'coh_hf_indep_paired',ci_eq,'coh_hf_shared_paired',cs_eq), ...
    'curves', curves, 'single_factor', sf_at, 'matched_gain_interp', matched);

% ---- Field decisive test: fixed sig=0.447 vs training-estimated sig_hat_se & sig_hat_pred ----
% Re-uses exact strict fold training Q_clamped, beta_anc, sig_hat_se, sig_hat_pred from A1
B = ls.n_blk;
x_edges = linspace(ls.x_rng(1), ls.x_rng(2), B + 1);
in_res_z = (Zin >= ls.res_z(1) & Zin <= ls.res_z(2));
core_x_2d = (Xin >= ls.x_rng(1) & Xin <= ls.x_rng(2));
blk_lin = cell(1, B); blk_col = cell(1, B);
for ib = 1:B
    if ib < B, bx = (Xin >= x_edges(ib) & Xin < x_edges(ib+1));
    else, bx = (Xin >= x_edges(ib) & Xin <= x_edges(ib+1)); end
    blk_col{ib} = bx;
    blk_lin{ib} = find(in_res_z & bx);
end
Ia = zeros(nin, nf, 'single'); F1 = Ia; F3 = Ia;
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'If1_sb2', 'If3_sb2');
    Ia(:, jf) = real(D.J0_sb2); F1(:, jf) = D.If1_sb2; F3(:, jf) = D.If3_sb2;
end
iv_te = cell(1, B);
for ib = 1:B
    mt = blk_col{ib}; mtr = core_x_2d & (~mt);
    [i1r, i3r] = U.band_inv_snr_hann_masked(Ia, F1, F3, f_run, nzi, nxi, dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3, mtr);
    [i1e, i3e] = U.band_inv_snr_hann_masked(Ia, F1, F3, f_run, nzi, nxi, dx, cfg.snr_band_hz, cfg.snr_box_m, 1e-3, mt);
    [iv_te{ib}, ~] = U.est_eb_v2_train_apply(i1r, i3r, find(mtr), i1e, i3e, blk_lin{ib}, double(mu_sb.n_eff), 1e-3);
    clear i1r i3r i1e i3e
end
clear Ia F1 F3 iv_f

q_tr  = double(a1_line.folds.train_Q_clamped_strict(:)');
b_anc = double(a1_line.folds.train_beta_anc_psae(:)');
s_se  = double(a1_line.folds.train_sig_hat_se(:)');
s_pr  = double(a1_line.folds.train_sig_hat_pred(:)');
id_v1 = logical(a1_line.folds.train_id_v1(:)');

sig_modes = {'det0', 'hat_se', 'hat_pred', 'fixed0447'};
loss_cfgs = { ...
    {'a0_med',   0.00, false}, ...
    {'a0_mu',    0.00, true},  ...
    {'a050_med', 0.50, false}, ...
    {'a050_mu',  0.50, true}};

sp_eq_b = zeros(B, nf);
sp_sig = struct();
for ilc = 1:numel(loss_cfgs)
    lc = loss_cfgs{ilc}{1};
    for ism = 1:numel(sig_modes)
        sp_sig.([lc '_' sig_modes{ism}]) = zeros(B, nf);
    end
end
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'J0_sb2', 'J1_sb2', 'J2_sb2');
    f = f_run(jf);
    for ib = 1:B
        bm = blk_lin{ib};
        wp = exp(-b_anc(ib) * (f - ls.f_mid));
        j0 = D.J0_sb2(bm); j1 = D.J1_sb2(bm); j2 = D.J2_sb2(bm);
        mub = mu_sb.mu(bm); ivb = iv_te{ib}(:, jf);
        sp_eq_b(ib, jf) = wp * sqrt(mean(double(real(j0)).^2));
        m_b = q_tr(ib) / ls.q0;
        svals = [0.0, s_se(ib), s_pr(ib), cfg.sig];
        for ilc = 1:numel(loss_cfgs)
            lc = loss_cfgs{ilc}{1}; al = loss_cfgs{ilc}{2}; mu_fl = loss_cfgs{ilc}{3};
            for ism = 1:numel(sig_modes)
                kn = [lc '_' sig_modes{ism}];
                vv = core.eval_3moment_rel(j0, j1, j2, mub, ivb, f, m_b, svals(ism), al, ls.fref, xg, s20, mu_fl);
                sp_sig.(kn)(ib, jf) = wp * sqrt(mean(double(vv).^2));
            end
        end
    end
end
clear iv_te

sl_eq_b = arrayfun(@(ib) U.polyval_slope(f_run(fm), log(max(sp_eq_b(ib, fm), 1e-30))), 1:B);
res_sig = struct('sig_hat_se_by_blk', s_se, 'sig_hat_pred_by_blk', s_pr, 'sig_fixed', cfg.sig, ...
    'train_id_v1_by_blk', id_v1, 'R0_Eq_mean_abs_slope', mean(abs(sl_eq_b)), 'variants', struct(), 'paired_vs_fixed0447', struct(), 'paired_vs_det0', struct());
t7 = U.student_t_975(B - 1);
for ilc = 1:numel(loss_cfgs)
    lc = loss_cfgs{ilc}{1};
    abs_map = struct();
    for ism = 1:numel(sig_modes)
        smn = sig_modes{ism}; kn = [lc '_' smn];
        sl_b = arrayfun(@(ib) U.polyval_slope(f_run(fm), log(max(sp_sig.(kn)(ib, fm), 1e-30))), 1:B);
        ghf_b = arrayfun(@(ib) median(sp_sig.(kn)(ib, f_hf) ./ max(sp_eq_b(ib, f_hf), 1e-30)), 1:B);
        st = U.slope_metrics_blocks(sl_eq_b, sl_b);
        st.G_HF_mean = mean(ghf_b);
        res_sig.variants.(kn) = st;
        abs_map.(smn) = abs(sl_b);
    end
    for smn_c = {'det0', 'hat_se', 'hat_pred'}
        smn = smn_c{1};
        dfix = abs_map.(smn) - abs_map.fixed0447; % negative = better (flatter) than fixed0447
        res_sig.paired_vs_fixed0447.([lc '_' smn '_minus_fixed']) = struct( ...
            'mean_diff_abs_slope', mean(dfix), 'se', std(dfix, 0)/sqrt(B), ...
            'ci95', mean(dfix) + [-t7, t7] * std(dfix, 0)/sqrt(B), ...
            'n_better_than_fixed', sum(dfix < -1e-15));
    end
    for smn_c = {'hat_se', 'hat_pred', 'fixed0447'}
        smn = smn_c{1};
        ddet = abs_map.(smn) - abs_map.det0;
        res_sig.paired_vs_det0.([lc '_' smn '_minus_det0']) = struct( ...
            'mean_diff_abs_slope', mean(ddet), 'se', std(ddet, 0)/sqrt(B), ...
            'ci95', mean(ddet) + [-t7, t7] * std(ddet, 0)/sqrt(B), ...
            'n_better_than_det0', sum(ddet < -1e-15));
    end
end
fs = res_sig;
fprintf('  [%s] done (%.1fs) | sig_hat_se mean=%.3f, sig_hat_pred mean=%.3f | matched@W1b20_m10 indep: W1b20=%.4f UQW1b20=%.4f UQWSym20=%.4f UQWSym20_MU=%.4f\n', ...
    ls.tag, toc(t0), mean(s_se), mean(s_pr), ...
    matched.at_W1b20_m10.W1b20.coh_indep, matched.at_W1b20_m10.UQW1b20.coh_indep, ...
    matched.at_W1b20_m10.UQWSym20.coh_indep, matched.at_W1b20_m10.UQWSym20_MU.coh_indep);
drawnow;
end

function MC = run_synthetic_mc(n_trials, seed, sig_fixed, s20, core, U)
% Controlled 2,000-trial 8-block viscoacoustic spectral-ratio & compensation benchmark with KNOWN truth.
% Mimics Viking/Volve spectral grid: f = 10:0.25:34 Hz (97 bins), dt_2w = 1.0 s (K = pi s), fref = 25 Hz.
f = (10.0:0.25:34.0)';
nf = numel(f); f_mid = 22.0; fref = 25.0;
dt_2w = 1.0; K = pi * dt_2w; % eta = 1/Q_eff => exp(-pi * f * dt_2w * eta)
B = 8; t7 = U.student_t_975(B - 1); t_f = U.student_t_975(nf - 2); z95 = 1.959963984540054;
k_disp = 2.0 * f .* log(f / fref);
% Correlated spectral reflectivity smoothing kernel (sigma = 1.5 bins = 0.375 Hz -> finite-window thin-bed corr)
kg = exp(-0.5 * ((-5:5)' / 1.5).^2); kg = kg / sqrt(sum(kg.^2));
q_bounds = [30.0, 600.0]; eta_min = 1/600; eta_max = 1/30;
inv_snr = 0.08; % moderate additive frequency-domain noise (SNR ~ 11 dB)
sig_n = sqrt(inv_snr);

regimes = { ...
    struct('id','SA0_LowNoise_NarrowQ', 'eta0',1/120, 'sig_blk',0.15, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.002, 'desc','Low-noise (27 dB) white refl, Q~120, block log-SD=0.15'), ...
    struct('id','SB0_LowNoise_WideQ',   'eta0',1/120, 'sig_blk',0.45, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.002, 'desc','Low-noise (27 dB) white refl, Q~120, block log-SD=0.45'), ...
    struct('id','SA_White_NarrowQ',     'eta0',1/120, 'sig_blk',0.15, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.08,  'desc','Noisy (11 dB, unsubtracted floor) white refl, Q~120, block log-SD=0.15'), ...
    struct('id','SB_White_WideQ',       'eta0',1/120, 'sig_blk',0.45, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.08,  'desc','Noisy (11 dB, unsubtracted floor) white refl, Q~120, block log-SD=0.45'), ...
    struct('id','SC_White_HomogQ',      'eta0',1/120, 'sig_blk',0.00, 'sig_dbeta',0.0, 'mult_amp',0.0, 'inv_snr',0.08,  'desc','Noisy (11 dB, unsubtracted floor) white refl, exact homog Q=120'), ...
    struct('id','SD_ColoredRefl_Drift', 'eta0',1/120, 'sig_blk',0.20, 'sig_dbeta',0.60,'mult_amp',0.0, 'inv_snr',0.002, 'desc','Low-noise + basin-shared colored refl drift dBeta~N(0,0.6^2), Q~120'), ...
    struct('id','SE0_WeakAtt_MultOnly', 'eta0',1/800, 'sig_blk',0.20, 'sig_dbeta',0.0, 'mult_amp',0.42,'inv_snr',0.08,  'desc','Near-zero att (Q=800) + 0.471s periodic multiple (no color drift)'), ...
    struct('id','SE_WeakAtt_MultColor', 'eta0',1/800, 'sig_blk',0.20, 'sig_dbeta',0.40,'mult_amp',0.42,'inv_snr',0.08,  'desc','Near-zero att (Q=800) + 0.471s multiple + color drift (W5-like)')};

rng(seed, 'twister');
MC = struct('n_trials', n_trials, 'n_blocks', B, 'f_range_hz', [f(1), f(end)], 'df_hz', 0.25, ...
    'dt_2w_s', dt_2w, 'inv_snr', inv_snr, 'regimes', struct());

% Precompute quadrature nodes for fast exact uq_tab_rel on scalar x_hat
[eg, wg] = gh41_m(); lw = log(wg / sum(wg));

for ir = 1:numel(regimes)
    rg = regimes{ir};
    inv_snr = rg.inv_snr; sig_n = sqrt(inv_snr);
    cov_ols = 0; cov_nw4 = 0; cov_nw10 = 0; cov_jk = 0;
    id_v1_cnt = 0; id_v1b_cnt = 0;
    eta_hat_all = zeros(n_trials, 1);
    sig_se_all  = zeros(n_trials, 1);
    sig_pr_all  = zeros(n_trials, 1);

    % 20 variants evaluated on held-out test block (9th independent block drawn from same distribution!)
    vnames = {'R0_Eq', ...
        'ung_a0_det0','ung_a0_hat_se','ung_a0_hat_pred','ung_a0_fixed0447','ung_a0_oracle', ...
        'ung_a050_med_hat_se','ung_a050_med_hat_pred','ung_a050_med_fixed0447','ung_a050_med_oracle', ...
        'ung_a050_mu_hat_se','ung_a050_mu_hat_pred','ung_a050_mu_fixed0447','ung_a050_mu_oracle', ...
        'idv1_a0_det0','idv1_a0_hat_pred','idv1_a0_fixed0447','idv1_a050_med_fixed0447','idv1_a050_mu_fixed0447', ...
        'ebsh_a050_mu_hat_pred'};
    nv = numel(vnames);
    l2_mat = zeros(n_trials, nv);
    sl_mat = zeros(n_trials, nv);
    cc_mat = zeros(n_trials, nv);

    xc = f - mean(f); sxx = sum(xc.^2);
    logf = log(f / f_mid);
    for it = 1:n_trials
        eta_tr = rg.eta0 * exp(rg.sig_blk * randn(1, B) - 0.5 * rg.sig_blk^2);
        eta_te = rg.eta0 * exp(rg.sig_blk * randn(1)    - 0.5 * rg.sig_blk^2);
        dbeta_line = rg.sig_dbeta * randn(1); % shared basin stratigraphic color bias across blocks
        ph_m = 2 * pi * rand(1);
        mult_fac = 1.0 + rg.mult_amp * cos(2 * pi * f * 0.471 + ph_m) .* exp(-0.04 * (f - 10.0));
        color_fac = exp(dbeta_line * logf);

        % 8 training blocks + 1 held-out block complex reflectivity spectra (unit RMS white underlying)
        Zr = (randn(nf + 10, B + 1) + 1i * randn(nf + 10, B + 1)) / sqrt(2);
        R_blk = zeros(nf, B + 1);
        for b = 1:(B + 1)
            R_blk(:, b) = conv(Zr(:, b), kg, 'valid');
        end
        R_blk = R_blk .* (color_fac .* mult_fac);
        att_tr = exp((-pi * f * dt_2w - 1i * k_disp * dt_2w) * eta_tr);
        N_tr   = sig_n * (randn(nf, B) + 1i * randn(nf, B)) / sqrt(2);
        % Equalized observed amplitude spectra per training block (average over 6 sub-traces per block for realistic scatter)
        S_tr = zeros(nf, B);
        for b = 1:B
            sub = (randn(nf + 10, 6) + 1i * randn(nf + 10, 6)) / sqrt(2);
            sub = conv2(sub, kg, 'valid') .* (color_fac .* mult_fac);
            y_b = sub .* att_tr(:, b) + sig_n * (randn(nf, 6) + 1i * randn(nf, 6)) / sqrt(2);
            S_tr(:, b) = sqrt(mean(abs(y_b).^2, 2));
        end
        s_pool = sqrt(mean(S_tr.^2, 2));
        yy = log(max(s_pool, 1e-30));
        b_ols = sum(xc .* (yy - mean(yy))) / sxx;
        eta_hat = -b_ols / K;
        eta_hat_all(it) = eta_hat;
        % Huber check
        wh = ones(nf, 1); bh = b_ols;
        for ih = 1:8
            sw = sum(wh); mxh = sum(wh .* f)/sw; myh = sum(wh .* yy)/sw;
            bh = sum(wh .* (f - mxh) .* (yy - myh)) / max(sum(wh .* (f - mxh).^2), 1e-30);
            rv = yy - (myh - bh*mxh + bh*f);
            ms = max(1.4826 * median(abs(rv - median(rv))), 1e-6);
            wh = min(1.0, (1.345 * ms) ./ max(abs(rv), 1e-12));
        end
        [se_nw4, se_ols] = U.newey_west_slope_se(f, yy, 4);
        [se_nw10, ~]     = U.newey_west_slope_se(f, yy, 10);
        jk = zeros(B, 1);
        s2_sum = sum(S_tr.^2, 2);
        for b = 1:B
            yb = 0.5 * log(max((s2_sum - S_tr(:, b).^2) / (B - 1), 1e-30));
            jk(b) = -(sum(xc .* (yb - mean(yb))) / sxx) / K;
        end
        jkm = mean(jk); jkse = sqrt((B - 1)/B * sum((jk - jkm).^2));

        eta_true_target = rg.eta0;
        if abs(eta_hat - eta_true_target) <= t_f * (se_ols / K),   cov_ols  = cov_ols + 1; end
        if abs(eta_hat - eta_true_target) <= z95 * (se_nw4 / K),   cov_nw4  = cov_nw4 + 1; end
        if abs(eta_hat - eta_true_target) <= z95 * (se_nw10 / K),  cov_nw10 = cov_nw10 + 1; end
        if abs(jkm     - eta_true_target) <= t7  * jkse,           cov_jk   = cov_jk + 1; end

        is_v1  = (b_ols < 0) && (eta_hat > eta_min) && (eta_hat < eta_max) && (jkm - t7 * jkse > 0) && (bh < 0);
        is_v1b = is_v1 && (eta_hat - z95 * (se_nw4 / K) > 0);
        id_v1_cnt  = id_v1_cnt  + is_v1;
        id_v1b_cnt = id_v1b_cnt + is_v1b;

        if jkm > 1e-6
            sh_se = min(max(jkse / jkm, 0.0), 1.0);
            sh_pr = min(max(sqrt(B + 1.0) * jkse / jkm, 0.0), 1.0);
        else
            sh_se = 1.0; sh_pr = 1.0;
        end
        sig_se_all(it) = sh_se; sig_pr_all(it) = sh_pr;

        eta_cl = min(max(eta_hat, eta_min), eta_max);
        if is_v1, eta_v1 = eta_hat; else, eta_v1 = 0.0; end
        sfac = 0.0; if jkm > 0, sfac = max(0.0, 1.0 - jkse^2 / (jkm^2 + 1e-18)); end
        eta_eb = min(sfac * max(jkm, 0.0), eta_max);
        if eta_eb < 1e-6, eta_eb = 0.0; end

        % Held-out block clean unattenuated target spectrum R_true vs observed attenuated + noisy y_te
        R_true = R_blk(:, B + 1);
        y_te = R_true .* exp((-pi * f * dt_2w - 1i * k_disp * dt_2w) * eta_te) + ...
               sig_n * (randn(nf, 1) + 1i * randn(nf, 1)) / sqrt(2);
        r_norm = max(norm(R_true), 1e-30);
        sl_true = sum(xc .* (log(max(abs(R_true), 1e-30)) - mean(log(max(abs(R_true), 1e-30))))) / sxx;

        % Oracle predictive log-SD combines true block SD and estimation SD
        sig_ora = min(sqrt(rg.sig_blk^2 + (jkse / max(rg.eta0, 1e-6))^2), 1.0);

        specs_v = [ ...
            0.0,    0.0,       0.0,  0; ...
            eta_cl, 0.0,       0.0,  0; ...
            eta_cl, sh_se,     0.0,  0; ...
            eta_cl, sh_pr,     0.0,  0; ...
            eta_cl, sig_fixed, 0.0,  0; ...
            eta_cl, sig_ora,   0.0,  0; ...
            eta_cl, sh_se,     0.50, 0; ...
            eta_cl, sh_pr,     0.50, 0; ...
            eta_cl, sig_fixed, 0.50, 0; ...
            eta_cl, sig_ora,   0.50, 0; ...
            eta_cl, sh_se,     0.50, 1; ...
            eta_cl, sh_pr,     0.50, 1; ...
            eta_cl, sig_fixed, 0.50, 1; ...
            eta_cl, sig_ora,   0.50, 1; ...
            eta_v1, 0.0,       0.0,  0; ...
            eta_v1, sh_pr,     0.0,  0; ...
            eta_v1, sig_fixed, 0.0,  0; ...
            eta_v1, sig_fixed, 0.50, 0; ...
            eta_v1, sig_fixed, 0.50, 1; ...
            eta_eb, sh_pr,     0.50, 1];

        for iv = 1:nv
            et = specs_v(iv, 1); sg = specs_v(iv, 2); al = specs_v(iv, 3); muf = specs_v(iv, 4);
            if et <= 0.0
                r_hat = y_te;
            else
                H = fast_uq_op(f, k_disp, dt_2w * et, sg, al, muf > 0, s20, inv_snr, eg, lw);
                r_hat = H .* y_te;
            end
            l2_mat(it, iv) = norm(r_hat - R_true) / r_norm;
            ly = log(max(abs(r_hat), 1e-30));
            sl_hat = sum(xc .* (ly - mean(ly))) / sxx;
            sl_mat(it, iv) = abs(sl_hat - sl_true);
            cc_mat(it, iv) = real(r_hat' * R_true) / max(norm(r_hat) * r_norm, 1e-30);
        end
    end

    vt = struct();
    for iv = 1:nv
        vt.(vnames{iv}) = struct( ...
            'rel_L2_mean', mean(l2_mat(:, iv)), 'rel_L2_se', std(l2_mat(:, iv), 0) / sqrt(n_trials), ...
            'slope_mae_mean', mean(sl_mat(:, iv)), 'cc_mean', mean(cc_mat(:, iv)));
    end
    MC.regimes.(rg.id) = struct( ...
        'description', rg.desc, 'inv_snr', rg.inv_snr, 'true_invq1000', 1e3 * rg.eta0, 'true_sig_blk', rg.sig_blk, ...
        'sig_dbeta', rg.sig_dbeta, 'mult_amp', rg.mult_amp, ...
        'est_invq1000_mean', 1e3 * mean(eta_hat_all), 'est_invq1000_sd', 1e3 * std(eta_hat_all, 0), ...
        'cov95_ols', cov_ols / n_trials, 'cov95_nw4', cov_nw4 / n_trials, ...
        'cov95_nw10', cov_nw10 / n_trials, 'cov95_jk8', cov_jk / n_trials, ...
        'id_v1_pass_rate', id_v1_cnt / n_trials, 'id_v1b_nw4_pass_rate', id_v1b_cnt / n_trials, ...
        'sig_hat_se_mean', mean(sig_se_all), 'sig_hat_pred_mean', mean(sig_pr_all), ...
        'variants', vt);
    fprintf('  [MC %-20s] cov95: OLS=%.3f NW4=%.3f NW10=%.3f JK8=%.3f | IDv1=%.1f%% | L2: R0=%.4f det0=%.4f hatPr(a0)=%.4f fix(a0)=%.4f fix(a050)=%.4f IDv1_fixMU=%.4f\n', ...
        rg.id, cov_ols/n_trials, cov_nw4/n_trials, cov_nw10/n_trials, cov_jk/n_trials, 100*id_v1_cnt/n_trials, ...
        vt.R0_Eq.rel_L2_mean, vt.ung_a0_det0.rel_L2_mean, vt.ung_a0_hat_pred.rel_L2_mean, ...
        vt.ung_a0_fixed0447.rel_L2_mean, vt.ung_a050_med_fixed0447.rel_L2_mean, vt.idv1_a050_mu_fixed0447.rel_L2_mean);
end
end

function [x, w] = gh41_m()
n = 41; b = sqrt(1:n-1); J = diag(b, 1) + diag(b, -1);
[V, D] = eig(J); x0 = diag(D); w0 = sqrt(2 * pi) * V(1, :)'.^2;
[x, i] = sort(x0); w = w0(i);
end

function H = fast_uq_op(f, k_disp, x_hat, sig, alpha, mean_unbiased, s_floor, inv_snr, e, lw)
if sig <= 0.0
    A = exp((pi * f - 1i * k_disp) * x_hat);
    C = exp(2.0 * pi * f * x_hat);
    P = exp(-1i * k_disp * x_hat);
else
    sh = 0.0; if mean_unbiased, sh = -0.5 * sig * sig; end
    xs = x_hat * exp(sig * e' + sh); % 1 x 41
    ld = -2.0 * (1.0 - alpha) * pi * (f * xs) + lw'; % nf x 41
    mx = max(ld, [], 2);
    Ld = mx + log(sum(exp(ld - mx), 2));
    A = sum(exp(-(1.0 - 2.0 * alpha) * pi * (f * xs) - 1i * (k_disp * xs) + lw' - Ld), 2);
    C = exp(-Ld / (1.0 - alpha));
    P = sum(exp(-1i * (k_disp * xs) + lw'), 2);
end
d = s_floor * C + inv_snr;
H = (A + d .* P) ./ (1.0 + d);
end

function M_out = run_marmousi2_sigma_check(sig_fixed, s20, core, ~)
% 1) Extract frozen 5-seed noisy single-factor results from P2 synth_Marm2_*.json.
% 2) Sweep sig in {0, 0.15, 0.30, 0.447, 0.60, 0.75} on cached clean 4-SLS GSLS-FD signal Cs_sig
%    gated by seed-1 noisy EBv2 inverse-SNR iv_L_all{1}.sv2 (explicitly labeled as signal-component + noisy-EBv2-gate).
p2_res = 'c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results';
marm_dir = 'D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2';
M_out = struct('note', ['Part (a) quotes frozen P2 5-seed noisy 4-SLS GSLS-FD metrics verbatim for ' ...
    'same-cap W1b20 -> UQW1b20 -> UQWSym20 -> UQWSym20_MU. Part (b) evaluates continuous sig sweep ' ...
    'on cached noise-free 4-SLS GSLS-FD signal cross-correlations Cs_sig (64 freqs) gated by seed-1 ' ...
    'noisy EBv2 iv_L_all{1}.sv2 (no new Helmholtz LU solves).'], ...
    'p2_frozen_5seed_noisy', struct(), 'signal_component_sigma_sweep', struct());

sig_grid = [0.0, 0.15, 0.30, sig_fixed, 0.60, 0.75];
for mn_c = {'Marm2_ScalarQ', 'Marm2_SpatialQErr'}
    mn = mn_c{1};
    jf_p2 = fullfile(p2_res, ['synth_' mn '.json']);
    if isfile(jf_p2)
        jp = jsondecode(fileread(jf_p2));
        sub = struct('W_deep_lap', struct(), 'NoiseFree_m1_lap', struct());
        for op_c = {'SoftDSA_Bent_v2_R0','SoftDSA_Bent_v2_W1b_18','SoftDSA_Bent_v2_W1b20_18', ...
                    'SoftDSA_Bent_v2_UQW1b_18','SoftDSA_Bent_v2_UQW1b20_18','SoftDSA_Bent_v2_UQWRel025_18', ...
                    'SoftDSA_Bent_v2_UQWSym_18','SoftDSA_Bent_v2_UQWSym20_18','SoftDSA_Bent_v2_UQWSym20_MU_18'}
            op = op_c{1};
            if isfield(jp, 'W_deep_lap') && isfield(jp.W_deep_lap, op)
                sub.W_deep_lap.(op) = jp.W_deep_lap.(op);
            end
            if isfield(jp, 'NoiseFree_m1_lap') && isfield(jp.NoiseFree_m1_lap, op)
                sub.NoiseFree_m1_lap.(op) = jp.NoiseFree_m1_lap.(op);
            end
        end
        M_out.p2_frozen_5seed_noisy.(mn) = sub;
    end

    chk_dir = fullfile(marm_dir, ['chk_' mn]);
    g1_f = fullfile(chk_dir, 'geoms', 'geom_s1.mat');
    eb_f = fullfile(chk_dir, 'eb_priors.mat');
    r0_f = fullfile(chk_dir, 'r0_cal.mat');
    fd_f = fullfile(marm_dir, 'gsls_fd_marm2.mat');
    if ~(isfile(g1_f) && isfile(eb_f) && isfile(r0_f) && isfile(fd_f)), continue; end

    [P, ~, v_mig, ~, ~, ~, W_targ, ~, ms, ~, ~, ~, cfg_preset] = build_synth_model_p2(mn, core);
    cfg_m = core.default_cfg(cfg_preset);
    Sfd = load(fd_f, 'freqs', 'fref'); freqs = double(Sfd.freqs); fref = double(Sfd.fref); clear Sfd
    nf = numel(freqs); nin = P.nzi * P.nxi;
    z_in = P.z(P.in{1}); x_in = P.x(P.in{2}); v_in = double(v_mig(P.in{1}, P.in{2}));
    ix_t = find(x_in >= W_targ{1}(1) & x_in <= W_targ{1}(2));
    iz_t = find(z_in >= W_targ{2}(1) & z_in <= W_targ{2}(2));
    SR0 = load(r0_f, 'I_ref_lap');
    A_ref = core.prep_image(SR0.I_ref_lap, P.nzi, P.nxi, z_in, P.dx, cfg_m.bg_sigma_m, cfg_m.z_mute_m);
    clear SR0
    ref_t = A_ref(iz_t, ix_t); ref_nrm = norm(ref_t(:));

    SG = load(g1_f, 'w_L', 'TS_L');
    w = SG.w_L.sv2; ts = SG.TS_L.sv2; clear SG
    ws = max(sum(w, 2), single(1e-12));
    mu = sum(w .* ts, 2) ./ ws;
    max_ts = double(max(ts(:)));
    SE = load(eb_f, 'iv_L_all');
    iv1 = SE.iv_L_all{1}.sv2; clear SE

    % Stream ac_sig_cache once to build 3-moment stacks for sv2
    J0 = complex(zeros(nin, nf, 'single')); J1 = J0; J2 = J0;
    dt_s = ts - mu;
    for jf = 1:nf
        SC = load(fullfile(marm_dir, 'ac_sig_cache', sprintf('cs_%03d.mat', jf)), 'Cs_sig');
        wc = w .* SC.Cs_sig; clear SC
        J0(:, jf) = sum(wc, 2);
        J1(:, jf) = sum(dt_s .* wc, 2);
        J2(:, jf) = sum((dt_s .* dt_s) .* wc, 2);
        clear wc
    end
    clear w ts dt_s
    xg = single(linspace(0, 1.05 * max_ts / min(ms) + 1e-6, 1201));

    % Estimate effective Marmousi-II block-jackknife sigma_hat directly from clean J0 anchor/res ratio
    [Zin, Xin] = ndgrid(z_in, x_in);
    B = 8; xe = linspace(cfg_m.res_x_m(1), cfg_m.res_x_m(2), B + 1);
    sa = zeros(B, nf); sr = zeros(B, nf);
    for ib = 1:B
        if ib < B, bx = (Xin >= xe(ib) & Xin < xe(ib+1)); else, bx = (Xin >= xe(ib) & Xin <= xe(ib+1)); end
        am_b = find((Zin >= cfg_m.anc_z_m(1) & Zin <= cfg_m.anc_z_m(2)) & bx);
        rm_b = find((Zin >= cfg_m.res_z_m(1) & Zin <= cfg_m.res_z_m(2)) & bx);
        sa(ib, :) = sqrt(mean(double(real(J0(am_b, :))).^2, 1));
        sr(ib, :) = sqrt(mean(double(real(J0(rm_b, :))).^2, 1));
    end
    fm_m = (freqs >= 6.0 & freqs <= 22.0);
    jk_b = zeros(B, 1);
    for ib = 1:B
        tr = [1:(ib-1), (ib+1):B];
        ya = log(max(sqrt(mean(sa(tr, fm_m).^2, 1)), 1e-30));
        yr = log(max(sqrt(mean(sr(tr, fm_m).^2, 1)), 1e-30));
        p = polyfit(freqs(fm_m), yr - ya, 1);
        jk_b(ib) = -p(1);
    end
    jkm = mean(jk_b); jkse = sqrt((B - 1)/B * sum((jk_b - jkm).^2));
    sh_se = min(max(jkse / max(jkm, 1e-12), 0.0), 1.0);
    sh_pr = min(max(sqrt(B + 1.0) * jkse / max(jkm, 1e-12), 0.0), 1.0);
    sig_eval = [sig_grid, sh_se, sh_pr];
    sig_names = {'s000','s015','s030','s0447','s060','s075','hat_se','hat_pred'};

    sw = struct('ms', ms, 'sig_hat_se', sh_se, 'sig_hat_pred', sh_pr, 'results', struct());
    for lc = {{'a0_med',0.0,false}, {'a050_med',0.50,false}, {'a050_mu',0.50,true}}
        lcn = lc{1}{1}; al = lc{1}{2}; muf = lc{1}{3};
        for isg = 1:numel(sig_eval)
            sg = sig_eval(isg);
            img = zeros(nin, numel(ms), 'double');
            for jf = 1:nf
                vf = double(core.eval_3moment_rel(J0(:,jf), J1(:,jf), J2(:,jf), mu, iv1(:,jf), freqs(jf), ms, sg, al, fref, xg, s20, muf));
                img = img + core.laplacian_norm_2d_batch(vf, v_in, P.dx, freqs(jf));
            end
            ncc_v = zeros(1, numel(ms)); e1_v = ncc_v; rl2_v = ncc_v;
            for c = 1:numel(ms)
                A = core.prep_image(img(:, c), P.nzi, P.nxi, z_in, P.dx, cfg_m.bg_sigma_m, cfg_m.z_mute_m);
                at = A(iz_t, ix_t);
                ncc_v(c) = core.cc(at, ref_t);
                e1_v(c)  = core.score_e1(A, A_ref, iz_t, ix_t);
                rl2_v(c) = norm(at(:) - ref_t(:)) / max(ref_nrm, 1e-30);
            end
            sw.results.([lcn '_' sig_names{isg}]) = struct('sig', sg, 'NCC', ncc_v, 'NCC_mean', mean(ncc_v), ...
                'E1', e1_v, 'E1_mean', mean(e1_v), 'rel_L2', rl2_v, 'rel_L2_mean', mean(rl2_v));
        end
    end
    clear J0 J1 J2 iv1
    M_out.signal_component_sigma_sweep.(mn) = sw;
    fprintf('  [Marm2 %-17s] hat_se=%.3f hat_pred=%.3f | a050_mu rel_L2_mean: s0=%.4f hat_se=%.4f hat_pred=%.4f s0447=%.4f\n', ...
        mn, sh_se, sh_pr, sw.results.a050_mu_s000.rel_L2_mean, sw.results.a050_mu_hat_se.rel_L2_mean, ...
        sw.results.a050_mu_hat_pred.rel_L2_mean, sw.results.a050_mu_s0447.rel_L2_mean);
end
end
