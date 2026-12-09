function run_p3_volve5081_f11a_blind(nthreads)
% F-WP2A: Zero-LU Post-Hoc Blind 3rd Volve Well (15/9-F-11A) Evaluation on
%         Untouched P2 Volve dline=5081 Caches (4-25 Hz 124-shot & 4-45 Hz 248-shot).
%
%   15/9-F-11A (15_9_F_11A_NPD7079.las, Equinor Open Data License) crosses dline=5081
%   at min|dCL| = 1 m (TVDSS 2600 m) and was NEVER used in P0/P1/P2!
%   Uses ONLY read-only historical caches and previously frozen P2 blind Q_eff values
%   (zero new Q estimation, zero new LU solves).
%   Reports ALL methods (zero omission) on BOTH:
%     - F-11A_full     (TVDSS 2400-3040 m, deviates to 615 m crossline at bottom)
%     - F-11A_near5081 (TVDSS 2400-2700 m, |dCL| <= 250 m near-line crossing)
%   with L0, best_lag_m, best_cc, and trunc_cc at BOTH +-30 m and +-80 m.

if nargin < 1 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

p2_scripts = 'c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts';
p2_res     = 'c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results';
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
addpath(p2_scripts);
core = uq_rtm_p2_core();
cfg  = core.default_cfg('field_obc');

wdir_f11a = 'D:\tmp_uqrtm_p3_field_20261209\volve_wells';
s70 = core.gain_s_exact(70);
s20 = core.gain_s_exact(20);

%% ---- Part A: Volve dline=5081 4-25 Hz (read-only P1 3-moment cache) ----
fprintf('=== [F-WP2A] Scoring blind 3rd well F-11A on Volve 5081 4-25 Hz ===\n');
j25 = jsondecode(fileread(fullfile(p2_res, 'volve25_p2_fulldepth.json')));
qeff_25 = double(j25.blind_q_eff_zero_well_leak.Q_eff_ols);
bw_r0_25 = double(j25.bw_r0_cyckm(:)');

P = fld_setup();
nf = numel(P.f);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
nin = P.nzi * P.nxi;
am = ((Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2))); am = am(:);

p1_scratch = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';
G = load(fullfile(p1_scratch, 'volve25_p1_geom.mat'), ...
    'w_str','TS_str','w_sstr','TS_sstr','w_b2','TS_b2','w_sb2','TS_sb2','tanc_new','neff_res');
glist = {'str','sstr','b2','sb2'};
mu_map = struct(); max_ts_rel = 0.0;
for i = 1:numel(glist)
    gn = glist{i};
    tr = max(G.(['TS_' gn]) - single(G.tanc_new.(gn)), single(0));
    mu_map.(gn) = sum(G.(['w_' gn]) .* tr, 2) ./ max(sum(G.(['w_' gn]), 2), single(1e-12));
    max_ts_rel = max(max_ts_rel, double(max(tr(:))));
end
neff_res = G.neff_res; clear G

I_raw = zeros(nin, nf, 'single');
D_all = struct();
for i = 1:numel(glist)
    gn = glist{i};
    for pf = {'I_','If1_','If3_'}, D_all.([pf{1} gn]) = zeros(nin, nf, 'single'); end
    for pf = {'J0_','J1_','J2_'},  D_all.([pf{1} gn]) = complex(zeros(nin, nf, 'single')); end
end
for w = 1:3
    S = load(fullfile(p1_scratch, sprintf('ac_worker_%dof3.mat', w)));
    jf = S.jf_list; I_raw(:, jf) = S.I_raw;
    for i = 1:numel(glist)
        gn = glist{i};
        for pf = {'I_','If1_','If3_','J0_','J1_','J2_'}
            fn = [pf{1} gn]; D_all.(fn)(:, jf) = S.(fn);
        end
    end
    clear S
end

INV = struct(); W_eq = struct();
for i = 1:numel(glist)
    gn = glist{i};
    iv1 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If1_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    iv3 = core.band_inv_snr(D_all.(['I_' gn]), D_all.(['If3_' gn]), P.f, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
    [INV.(gn), ~, ~] = core.est_eb_v2(iv1, iv3, neff_res.(gn), cfg.eb_eps_min);
    S_anc = arrayfun(@(q) rms(double(D_all.(['I_' gn])(am, q))), 1:nf);
    [W_eq.(gn), ~, ~] = core.fit_psae(P.f, S_anc, [6.0, 22.0], 14.5);
end

w_full_25 = core.load_well(fullfile(wdir_f11a, 'well_F-11A_full.bin'), z_in, x_in);
w_near_25 = core.load_well(fullfile(wdir_f11a, 'well_F-11A_near5081.bin'), z_in, x_in);
rb_full_25 = core.bp_z(w_full_25.rw, w_full_25.dzw, bw_r0_25(1), bw_r0_25(2));
rb_near_25 = core.bp_z(w_near_25.rw, w_near_25.dzw, bw_r0_25(1), bw_r0_25(2));

xg_25 = linspace(0, 1.05 * max_ts_rel / 0.3 + 1e-6, 1601);
ms_25 = [0.5, 1.0, 2.0];
v25_q120 = eval_f11a_25(120.0,   ms_25, I_raw, D_all, mu_map, INV, W_eq, P, z_in, cfg, w_full_25, w_near_25, rb_full_25, rb_near_25, bw_r0_25, xg_25, s70, s20, core);
v25_qeff = eval_f11a_25(qeff_25, ms_25, I_raw, D_all, mu_map, INV, W_eq, P, z_in, cfg, w_full_25, w_near_25, rb_full_25, rb_near_25, bw_r0_25, xg_25, s70, s20, core);
clear I_raw D_all INV W_eq mu_map

%% ---- Part B: Volve dline=5081 4-45 Hz 248-shot (read-only P2 2-moment cache) ----
fprintf('=== [F-WP2A] Scoring blind 3rd well F-11A on Volve 5081 4-45 Hz (248 shots) ===\n');
j45 = jsondecode(fileread(fullfile(p2_res, 'volve45_248_p2_fulldepth.json')));
qeff_45 = double(j45.blind_q_eff_full.Q_eff_ols);
kfix_45 = double(j45.kfix(:)');
kr0_45  = double(j45.kr0(:)');

cache248_ro = 'D:\tmp_uqrtm_geophys_20261126\fld45_248';
M45 = jsondecode(fileread(fullfile(cache248_ro, 'meta.json')));
dx45 = double(M45.dx); np45 = double(M45.npml); nzi45 = double(M45.nzi); nxi45 = double(M45.nxi);
z45 = ((1:double(M45.nz)) - np45 - 1) * dx45;
x45 = double(M45.xmin) + ((1:double(M45.nx)) - np45 - 1) * dx45;
z_in45 = z45(np45 + (1:nzi45)); x_in45 = x45(np45 + (1:nxi45));
f45 = double(M45.f(:)'); nf45 = numel(f45); nin45 = nzi45 * nxi45;

p2_v45_dir = 'D:\tmp_uqrtm_p2_geophysics_20261207\volve45_248';
p1_v45_dir = fullfile(p2_v45_dir, 'p1_165');
pr_v45_dir = fullfile(p2_v45_dir, 'priors_v6');
SM = load(fullfile(p2_v45_dir, 'mu_info_p2_248.mat'), 'mu_info');
mu45 = SM.mu_info; clear SM

w_full_45 = core.load_well(fullfile(wdir_f11a, 'well_F-11A_full.bin'), z_in45, x_in45);
w_near_45 = core.load_well(fullfile(wdir_f11a, 'well_F-11A_near5081.bin'), z_in45, x_in45);
rb_full_45_fix = core.bp_z(w_full_45.rw, w_full_45.dzw, kfix_45(1), kfix_45(2));
rb_near_45_fix = core.bp_z(w_near_45.rw, w_near_45.dzw, kfix_45(1), kfix_45(2));
rb_near_45_r0  = core.bp_z(w_near_45.rw, w_near_45.dzw, kr0_45(1),  kr0_45(2));

max_ts_45 = max([mu45.str.max_ts, mu45.sstr.max_ts, mu45.b2.max_ts, mu45.sb2.max_ts]);
xg_45 = single(linspace(0, 1.05 * max_ts_45 / (0.6 * 80/120) + 1e-6, 1601));
ms_45 = [0.6, 0.85, 1.0, 1.2, 1.4];
v45_q120 = eval_f11a_45(120.0,   ms_45, p1_v45_dir, pr_v45_dir, mu45, f45, nzi45, nxi45, dx45, z_in45, cfg, ...
    w_full_45, w_near_45, rb_full_45_fix, rb_near_45_fix, rb_near_45_r0, kfix_45, kr0_45, xg_45, single(s70), single(s20), core);
v45_qeff = eval_f11a_45(qeff_45, ms_45, p1_v45_dir, pr_v45_dir, mu45, f45, nzi45, nxi45, dx45, z_in45, cfg, ...
    w_full_45, w_near_45, rb_full_45_fix, rb_near_45_fix, rb_near_45_r0, kfix_45, kr0_45, xg_45, single(s70), single(s20), core);

fprintf('  [4-25 Qeff=%.1f] near5081(30m): R0_Eq=%.4f W1b=%.4f W1b20=%.4f UQWSym20=%.4f\n', qeff_25, ...
    v25_qeff.SoftDSA_Bent_v2_R0_Eq.near_30_mean, v25_qeff.SoftDSA_Bent_v2_W1b.near_30_mean, ...
    v25_qeff.SoftDSA_Bent_v2_W1b20.near_30_mean, v25_qeff.SoftDSA_Bent_v2_UQWSym20.near_30_mean);
fprintf('  [4-45 Qeff=%.1f] near5081(30m fix): R0_Eq=%.4f W1b=%.4f W1b20=%.4f UQWSym20=%.4f\n', qeff_45, ...
    v45_qeff.SoftDSA_Bent_v2_R0_Eq.near_30_mean, v45_qeff.SoftDSA_Bent_v2_W1b.near_30_mean, ...
    v45_qeff.SoftDSA_Bent_v2_W1b20.near_30_mean, v45_qeff.SoftDSA_Bent_v2_UQWSym20.near_30_mean);

out = struct( ...
    'experiment', 'P3_FWP2A_volve5081_blind_well_F11A_zerolu', ...
    'note', 'Post-hoc zero-LU scoring of previously untouched blind well 15/9-F-11A (min |dCL|=1 m to dline=5081) using frozen P2 caches & frozen P2 blind Q_eff.', ...
    'well_meta_full', jsondecode(fileread(fullfile(wdir_f11a, 'well_F-11A_full.json'))), ...
    'well_meta_near5081', jsondecode(fileread(fullfile(wdir_f11a, 'well_F-11A_near5081.json'))), ...
    'volve5081_4_25hz', struct('Q_eff_ols', qeff_25, 'bw_r0_cyckm', bw_r0_25, 'm_rel', ms_25, 'Q120', v25_q120, 'Qeff', v25_qeff), ...
    'volve5081_4_45hz', struct('Q_eff_ols', qeff_45, 'kfix_cyckm', kfix_45, 'kr0_cyckm', kr0_45, 'm_rel', ms_45, 'Q120', v45_q120, 'Qeff', v45_qeff), ...
    'elapsed_s', toc(t_all));
fn_out = fullfile(res_dir, 'p3_volve5081_f11a_blind.json');
fid = fopen(fn_out, 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('Saved %s in %.1fs\n', fn_out, out.elapsed_s);
end

function res = eval_f11a_25(q_nom, ms_base, I_raw, D_all, mu_map, INV, W_eq, P, z_in, cfg, wf, wn, rbf, rbn, bw, xg, s70, s20, core)
nf = numel(P.f); nin = size(I_raw, 1); ms_eval = ms_base * (q_nom / 120.0); nm = numel(ms_eval);
z_iv = zeros(nin, 1, 'single');
res = struct();
res.RAW_R0 = score_f11a(double(sum(I_raw, 2)), P.nzi, P.nxi, P.dx, z_in, cfg, wf, wn, rbf, rbn, bw, core);
specs = { ...
    {'DSA_Str_R0_Eq',               'str',  'eq', 0,       0,    s70, false}, ...
    {'DSA_Str_W1b',                 'str',  'op', 0,       0,    s70, false}, ...
    {'DSA_Str_W1b20',               'str',  'op', 0,       0,    s20, false}, ...
    {'DSA_Str_UQW1b',               'str',  'op', cfg.sig, 0.00, s70, false}, ...
    {'DSA_Str_UQWSym20',            'str',  'op', cfg.sig, 0.50, s20, false}, ...
    {'SoftDSA_Str_R0_Eq',           'sstr', 'eq', 0,       0,    s70, false}, ...
    {'SoftDSA_Str_IQ70',            'sstr', 'iq', 0,       0,    s70, false}, ...
    {'SoftDSA_Str_W1b',             'sstr', 'op', 0,       0,    s70, false}, ...
    {'SoftDSA_Str_W1b20',           'sstr', 'op', 0,       0,    s20, false}, ...
    {'SoftDSA_Str_UQW1b',           'sstr', 'op', cfg.sig, 0.00, s70, false}, ...
    {'SoftDSA_Str_UQWSym20',        'sstr', 'op', cfg.sig, 0.50, s20, false}, ...
    {'DSA_Bent_v2_R0_Eq',           'b2',   'eq', 0,       0,    s70, false}, ...
    {'DSA_Bent_v2_UQW1b',           'b2',   'op', cfg.sig, 0.00, s70, false}, ...
    {'DSA_Bent_v2_UQWSym20',        'b2',   'op', cfg.sig, 0.50, s20, false}, ...
    {'SoftDSA_Bent_v2_R0_Eq',       'sb2',  'eq', 0,       0,    s70, false}, ...
    {'SoftDSA_Bent_v2_PH',          'sb2',  'ph', 0,       0,    s70, false}, ...
    {'SoftDSA_Bent_v2_IQ70',        'sb2',  'iq', 0,       0,    s70, false}, ...
    {'SoftDSA_Bent_v2_W1b',         'sb2',  'op', 0,       0,    s70, false}, ...
    {'SoftDSA_Bent_v2_W1b20',       'sb2',  'op', 0,       0,    s20, false}, ...
    {'SoftDSA_Bent_v2_UQW1b',       'sb2',  'op', cfg.sig, 0.00, s70, false}, ...
    {'SoftDSA_Bent_v2_UQW1b20',     'sb2',  'op', cfg.sig, 0.00, s20, false}, ...
    {'SoftDSA_Bent_v2_UQW1b_MU',    'sb2',  'op', cfg.sig, 0.00, s70, true},  ...
    {'SoftDSA_Bent_v2_UQWRel025',   'sb2',  'op', cfg.sig, 0.25, s70, false}, ...
    {'SoftDSA_Bent_v2_UQWSym',      'sb2',  'op', cfg.sig, 0.50, s70, false}, ...
    {'SoftDSA_Bent_v2_UQWSym20',    'sb2',  'op', cfg.sig, 0.50, s20, false}, ...
    {'SoftDSA_Bent_v2_UQWSym20_MU', 'sb2',  'op', cfg.sig, 0.50, s20, true}};
for is = 1:numel(specs)
    sp = specs{is}; kn = sp{1}; gn = sp{2}; kd = sp{3};
    nc = 1 + (nm - 1) * ~strcmp(kd, 'eq');
    M = zeros(nin, nc);
    for jf = 1:nf
        wp = W_eq.(gn)(jf);
        if strcmp(kd, 'eq')
            M = M + wp * double(D_all.(['I_' gn])(:, jf));
        else
            if strcmp(kd, 'ph'), ivv = Inf; elseif strcmp(kd, 'iq'), ivv = z_iv; else, ivv = INV.(gn)(:, jf); end
            M = M + wp * double(core.eval_3moment_rel(D_all.(['J0_' gn])(:,jf), D_all.(['J1_' gn])(:,jf), ...
                D_all.(['J2_' gn])(:,jf), mu_map.(gn), ivv, P.f(jf), ms_eval, sp{4}, sp{5}, 25.0, xg, sp{6}, sp{7}));
        end
    end
    res.(kn) = score_f11a(M, P.nzi, P.nxi, P.dx, z_in, cfg, wf, wn, rbf, rbn, bw, core);
end
end

function res = eval_f11a_45(q_nom, ms_base, p1_dir, pr_dir, mu_info, f_run, nzi, nxi, dx, z_in, cfg, ...
    wf, wn, rbf, rbn, rbn_r0, kfix, kr0, xg, s70, s20, core)
nf = numel(f_run); nin = nzi * nxi; ms_eval = ms_base * (q_nom / 120.0); nm = numel(ms_eval);
z_iv = zeros(nin, 1, 'single');
res = struct();
raw_s = zeros(nin, 1);
for jf = 1:nf
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f');
    raw_s = raw_s + double(D.I_raw_f);
end
res.RAW_R0 = score_f11a(raw_s, nzi, nxi, dx, z_in, cfg, wf, wn, rbf, rbn, kfix, core, rbn_r0, kr0);
clear raw_s

ops_full = { ...
    {'R0_Eq',       'eq', 0,       0,    s70, false}, ...
    {'PH',          'ph', 0,       0,    s70, false}, ...
    {'IQ70',        'iq', 0,       0,    s70, false}, ...
    {'W1b',         'op', 0,       0,    s70, false}, ...
    {'W1b20',       'op', 0,       0,    s20, false}, ...
    {'UQW1b',       'op', cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',     'op', cfg.sig, 0.00, s20, false}, ...
    {'UQW1b_MU',    'op', cfg.sig, 0.00, s70, true},  ...
    {'UQWRel025',   'op', cfg.sig, 0.25, s70, false}, ...
    {'UQWSym',      'op', cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op', cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op', cfg.sig, 0.50, s20, true}};
g_list = { ...
    {'str',  'DSA_Str',         ops_full([1 4 5 6 11])}, ...
    {'sstr', 'SoftDSA_Str',     ops_full([1 3 4 5 6 11])}, ...
    {'b2',   'DSA_Bent_v2',     ops_full([1 6 11])}, ...
    {'sb2',  'SoftDSA_Bent_v2', ops_full}};
for ig = 1:numel(g_list)
    gn = g_list{ig}{1}; pref = g_list{ig}{2}; ops = g_list{ig}{3};
    SP = load(fullfile(pr_dir, ['pr_' gn '_full.mat']), 'iv_eb', 'psae');
    ivm = SP.iv_eb; weq = SP.psae.W_psae1; clear SP
    muv = mu_info.(gn).mu;
    Img = struct();
    for io = 1:numel(ops)
        on = ops{io}{1}; nc = 1 + (nm - 1) * ~strcmp(ops{io}{2}, 'eq');
        Img.(on) = zeros(nin, nc, 'single');
    end
    k0 = ['J0_' gn]; k1 = ['J1_' gn];
    for jf = 1:nf
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), k0, k1);
        wp = single(weq(jf)); f = f_run(jf);
        for io = 1:numel(ops)
            op = ops{io}; on = op{1}; kd = op{2};
            if strcmp(kd, 'eq')
                Img.(on) = Img.(on) + wp * real(D.(k0));
            else
                if strcmp(kd, 'ph'), ivv = Inf; elseif strcmp(kd, 'iq'), ivv = z_iv; else, ivv = ivm(:,jf); end
                Img.(on) = Img.(on) + wp * core.eval_2moment_rel(D.(k0), D.(k1), muv, ivv, f, ms_eval, op{3}, op{4}, 25.0, xg, op{5}, op{6});
            end
        end
    end
    clear ivm
    for io = 1:numel(ops)
        on = ops{io}{1};
        res.([pref '_' on]) = score_f11a(double(Img.(on)), nzi, nxi, dx, z_in, cfg, wf, wn, rbf, rbn, kfix, core, rbn_r0, kr0);
    end
    clear Img
end
end

function st = score_f11a(M, nzi, nxi, dx, z_in, cfg, wf, wn, rbf, rbn, bw, core, rbn_r0, kr0)
has_r0 = (nargin >= 14 && ~isempty(rbn_r0));
nc = size(M, 2);
f30=zeros(1,nc); fl0=f30; flag30=f30; f30tr=f30; f80=f30; flag80=f30; f80tr=f30;
n30=f30; nl0=f30; nlag30=f30; n30tr=f30; n80=f30; nlag80=f30; n80tr=f30;
nr0_30=f30;
for c = 1:nc
    A = core.prep_image(M(:,c), nzi, nxi, z_in, dx, cfg.bg_sigma_m, cfg.z_mute_m);
    [f30(c), flag30(c), fl0(c), ~, tf30] = core.well_tie_full(A, wf, rbf, dx, bw(1), bw(2), 20.0, 30.0); f30tr(c) = tf30.best_cc;
    [f80(c), flag80(c), ~,      ~, tf80] = core.well_tie_full(A, wf, rbf, dx, bw(1), bw(2), 20.0, 80.0); f80tr(c) = tf80.best_cc;
    [n30(c), nlag30(c), nl0(c), ~, tn30] = core.well_tie_full(A, wn, rbn, dx, bw(1), bw(2), 20.0, 30.0); n30tr(c) = tn30.best_cc;
    [n80(c), nlag80(c), ~,      ~, tn80] = core.well_tie_full(A, wn, rbn, dx, bw(1), bw(2), 20.0, 80.0); n80tr(c) = tn80.best_cc;
    if has_r0
        [nr0_30(c), ~, ~, ~, ~] = core.well_tie_full(A, wn, rbn_r0, dx, kr0(1), kr0(2), 20.0, 30.0);
    end
end
st = struct( ...
    'full_30', f30, 'full_30_mean', mean(f30), 'full_30_trunc_mean', mean(f30tr), 'full_L0', fl0, 'full_lag30_m', flag30, ...
    'full_80', f80, 'full_80_mean', mean(f80), 'full_80_trunc_mean', mean(f80tr), 'full_lag80_m', flag80, ...
    'near_30', n30, 'near_30_mean', mean(n30), 'near_30_trunc_mean', mean(n30tr), 'near_L0', nl0, 'near_lag30_m', nlag30, ...
    'near_80', n80, 'near_80_mean', mean(n80), 'near_80_trunc_mean', mean(n80tr), 'near_lag80_m', nlag80);
if has_r0, st.near_30_r0band_mean = mean(nr0_30); end
end
