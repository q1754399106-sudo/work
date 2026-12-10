function rev_part_a3_fixed_reg_welltie(nthreads)
% R-WP3 (Part A3): Independent-Segment Fixed-Registration Blind Well-Tie Analysis,
% Target Horizon Depth Error, Sub-Band Coherence Breakdown (F-11A), and Autocorrelation-Aware
% Moving-Block Bootstrap (MBB) 95% CIs (uq_rtm_p3_rev_20261209).
%
% Strictly read-only on P1/P2/P3 historical caches.
% Outputs:
%   results/rev_a3_fixed_reg_welltie.json
%
% Calibration -> Blind Test Splits (all registrations estimated STRICTLY on baseline R0_Eq,
% then frozen identically across RAW_R0, R0_Eq, PH, IQ70, W1b, W1b20, UQW1b, UQW1b20,
% UQW1b20_MU, UQWSym, UQWSym20, UQWSym20_MU):
%   1. Volve dline=5081 4-25 Hz (Q=120 & Q_eff=296.3): Cal = F-5 + F-14 -> Blind = F-11A (near5081 & full)
%   2. Volve dline=5081 4-45 Hz (Q=120 & Q_eff=217.6): Cal = F-5 + F-14 -> Blind = F-11A (near5081 & full)
%      + Sub-band breakdown [4-15, 10-25, 18-32, 25-42] Hz on F-11A (near5081 & full)
%   3. Volve dline=5065 4-25 Hz (Q=120 & Q_eff=142.4): Cal = F-5 + F-14 -> Blind = F-11A (near5065 & full)
%   4. Viking Line 12 W4 8-35 Hz (Q=100 & Q_eff=161.3): Cal = Well 4 upper (1016-2200 m) -> Blind = VG4_res (2208-3112 m)
%   5. Viking Line 12 W5 8-35 Hz (Q=100, ungated Q_eff=600, gated ID-Rule v1.0 = R0_Eq):
%      Cal = Well 5 upperVP (1000-2672 m) -> Blind = VG5_deepAI (3192-3760 m)
%      [Also reports Viking W4 upper -> VG5_deepAI? No, distinct shot lines/depths; keep same-well upper->deep
%       AND transparently disclose that polarity is NOT flipped on the test interval.]
%
% TRANSPARENT VELOCITY BLINDNESS DISCLOSURE:
%   viking_initial_vp_12.5m.npy (Wang 2026, CC BY 4.0) uses first-arrival tomography in 0-1.2 km
%   and a smoothed velocity trend from Wells 4 & 5 below 1.7 km. Therefore Viking well-tie blinding
%   covers Q estimation and compensation ONLY, not the deep background migration velocity trend.

if nargin < 1 || isempty(nthreads), nthreads = 8; end
maxNumCompThreads(nthreads);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
addpath(here);
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
core = uq_rtm_p2_core();
U    = p3_rev_utils();
cfg  = core.default_cfg('field_obc');
s70  = single(core.gain_s_exact(70));
s20  = single(core.gain_s_exact(20));

ops_all = { ...
    {'RAW_R0',      'raw', 0.0,     0.00, s70, false}, ...
    {'R0_Eq',       'eq',  0.0,     0.00, s70, false}, ...
    {'PH',          'ph',  0.0,     0.00, s70, false}, ...
    {'IQ70',        'iq',  0.0,     0.00, s70, false}, ...
    {'W1b',         'op',  0.0,     0.00, s70, false}, ...
    {'W1b20',       'op',  0.0,     0.00, s20, false}, ...
    {'UQW1b',       'op',  cfg.sig, 0.00, s70, false}, ...
    {'UQW1b20',     'op',  cfg.sig, 0.00, s20, false}, ...
    {'UQW1b20_MU',  'op',  cfg.sig, 0.00, s20, true},  ...
    {'UQWSym',      'op',  cfg.sig, 0.50, s70, false}, ...
    {'UQWSym20',    'op',  cfg.sig, 0.50, s20, false}, ...
    {'UQWSym20_MU', 'op',  cfg.sig, 0.50, s20, true}};

out = struct( ...
    'experiment', 'uq_rtm_p3_rev_20261209_part_a3_fixed_reg_welltie', ...
    'status_label', 'POST_HOC_FIXED_REGISTRATION_WELL_TIE_AUDIT', ...
    'mbb_settings', struct('n_boot', 2000, 'seed', 20261209, 'block_lengths_m', [40, 60, 80], ...
        'primary_block_length_m', 60, 'note', 'Moving-block bootstrap accounts for vertical bandpass autocorrelation along the well trace.'), ...
    'velocity_blinding_disclosure', ['Mobil AVO Viking Graben starting velocity (viking_initial_vp_12.5m.npy, Wang 2026, CC BY 4.0) ' ...
        'uses first-arrival tomography for 0-1.2 km and a smoothed velocity trend from Wells 4 & 5 below 1.7 km. ' ...
        'Hence Viking well-tie blinding covers Q estimation and compensation operators ONLY, not the deep background velocity trend.'], ...
    'volve5081_4_25hz', struct(), ...
    'volve5081_4_45hz', struct(), ...
    'volve5081_4_45hz_f11a_subbands', struct(), ...
    'volve5065_4_25hz', struct(), ...
    'viking_w4_8_35hz', struct(), ...
    'viking_w5_8_35hz', struct());

wdir_old = 'D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\cache\fld';
wdir_f11 = 'D:\tmp_uqrtm_p3_field_20261209\volve_wells';
wdir_vg  = 'D:\tmp_uqrtm_p3_field_20261209\viking_wells';

%% 1. Volve 5081 4-25 Hz (m=1 at Q=120 and Q_eff)
fprintf('=== [Part A3] 1/5 Volve 5081 4-25 Hz ===\n'); drawnow;
out.volve5081_4_25hz = run_volve5081_25(ops_all, wdir_old, wdir_f11, cfg, core, U);

%% 2. Volve 5081 4-45 Hz (m=1 at Q=120 and Q_eff) + sub-band breakdown on F-11A
fprintf('=== [Part A3] 2/5 Volve 5081 4-45 Hz + sub-band breakdown ===\n'); drawnow;
[out.volve5081_4_45hz, out.volve5081_4_45hz_f11a_subbands] = run_volve5081_45(ops_all, wdir_old, wdir_f11, cfg, core, U);

%% 3. Volve 5065 4-25 Hz
fprintf('=== [Part A3] 3/5 Volve 5065 4-25 Hz ===\n'); drawnow;
out.volve5065_4_25hz = run_p3_volve5065(ops_all, wdir_old, wdir_f11, cfg, core, U);

%% 4. Viking W4 8-35 Hz (upper 1016-2200 m -> deep 2208-3112 m)
fprintf('=== [Part A3] 4/5 Viking W4 8-35 Hz ===\n'); drawnow;
out.viking_w4_8_35hz = run_p3_viking('viking_w4', [100.0, 161.26252193604873], {'Q100','Qeff'}, ...
    wdir_vg, 'well_VG4_full.bin', [1016.0, 2200.0], 'well_VG4_res.bin', cfg, core, U, ops_all);

%% 5. Viking W5 8-35 Hz (upperVP 1000-2672 m -> deepAI 3192-3760 m)
fprintf('=== [Part A3] 5/5 Viking W5 8-35 Hz ===\n'); drawnow;
out.viking_w5_8_35hz = run_p3_viking('viking_w5', [100.0, 600.0, Inf], {'Q100','Qeff_ungated_600','Q_idv1_gated_Inf'}, ...
    wdir_vg, 'well_VG5_upperVP.bin', [1000.0, 2672.0], 'well_VG5_deepAI.bin', cfg, core, U, ops_all);

out.elapsed_s = toc(t_all);
fn_out = fullfile(res_dir, 'rev_a3_fixed_reg_welltie.json');
U.write_json_atomic(fn_out, out);
fprintf('=== [Part A3] Saved %s in %.1f s ===\n', fn_out, out.elapsed_s);
end

function R = eval_suite_fixed_reg(imgs, z_in, dx, cfg, cal_w_list, cal_rb_list, test_defs, lo, hi, cal_max_lag, allow_flip, diag_lag, pk_search, U, core)
% imgs.(opname) = 2D prepped image (nzi x nxi)
A_ref = imgs.R0_Eq;
cal_pos = U.calibrate_well_reg(A_ref, cal_w_list, cal_rb_list, dx, lo, hi, 20.0, cal_max_lag, false, core);
if allow_flip
    cal_main = U.calibrate_well_reg(A_ref, cal_w_list, cal_rb_list, dx, lo, hi, 20.0, cal_max_lag, true, core);
else
    cal_main = cal_pos;
end
R = struct('band_cyckm', [lo, hi], 'calibration_main', cal_main, 'calibration_pos_only', cal_pos, ...
    'z_range_n', numel(z_in), 'targets', struct());
op_names = fieldnames(imgs);
for it = 1:numel(test_defs)
    td = test_defs{it}; tn = td{1}; w = td{2}; rb = td{3};
    min_sep = max(2, round(40.0 / w.dzw));
    pk_idx = U.pick_top_peaks(rb, 3, min_sep);
    pk_z = w.zw(pk_idx).';
    pk_sgn = sign(rb(pk_idx)).';
    tr_fix_map = struct(); tr_l0_map = struct(); tr_ph_map = struct();
    meth = struct();
    for io = 1:numel(op_names)
        on = op_names{io};
        [sc, t0, tf, tp] = U.score_fixed_reg(imgs.(on), w, rb, cal_main, dx, lo, hi, 20.0, pk_idx, pk_search, diag_lag, core);
        meth.(on) = sc;
        tr_l0_map.(on) = t0; tr_fix_map.(on) = tf; tr_ph_map.(on) = tp;
    end
    % Moving-block bootstrap paired 95% CIs at L_blk = 40, 60, 80 m (primary = 60 m)
    pairs = { ...
        {'W1b20_minus_R0Eq',       'W1b20',       'R0_Eq'}, ...
        {'UQW1b20_minus_R0Eq',     'UQW1b20',     'R0_Eq'}, ...
        {'UQWSym20_minus_R0Eq',    'UQWSym20',    'R0_Eq'}, ...
        {'UQWSym20MU_minus_R0Eq',  'UQWSym20_MU', 'R0_Eq'}, ...
        {'UQW1b20_minus_W1b20',    'UQW1b20',     'W1b20'}, ...
        {'UQW1b20MU_minus_W1b20',  'UQW1b20_MU',  'W1b20'}, ...
        {'UQWSym20_minus_UQW1b20', 'UQWSym20',    'UQW1b20'}, ...
        {'UQWSym20_minus_W1b20',   'UQWSym20',    'W1b20'}, ...
        {'UQWSym20MU_minus_W1b20', 'UQWSym20_MU', 'W1b20'}, ...
        {'UQWSym20_minus_W1b',     'UQWSym20',    'W1b'}};
    mbb = struct();
    for ip = 1:numel(pairs)
        pn = pairs{ip}{1}; oa = pairs{ip}{2}; ob = pairs{ip}{3};
        if ~(isfield(imgs, oa) && isfield(imgs, ob)), continue; end
        sub = struct();
        for lm = [40, 60, 80]
            lsamp = max(1, round(lm / w.dzw));
            tag_l = sprintf('blk%dm', lm);
            sub.(['fixed_' tag_l]) = U.mbb_paired_cc_ci(tr_fix_map.(oa), tr_fix_map.(ob), rb, lsamp, 2000, 20261209 + ip);
            if lm == 60
                sub.(['L0_' tag_l])    = U.mbb_paired_cc_ci(tr_l0_map.(oa), tr_l0_map.(ob), rb, lsamp, 2000, 20262209 + ip);
                sub.(['phase_' tag_l]) = U.mbb_paired_cc_ci(tr_ph_map.(oa), tr_ph_map.(ob), rb, lsamp, 2000, 20263209 + ip);
            end
        end
        mbb.(pn) = sub;
    end
    R.targets.(tn) = struct('n_samp', numel(w.zw), 'dz_m', w.dzw, 'z_range_m', [min(w.zw), max(w.zw)], ...
        'top3_peak_z_m', pk_z, 'top3_peak_sign', pk_sgn, 'methods', meth, 'paired_mbb_ci95', mbb);
    fprintf('    [%-14s] cal lag=%+.0fm pol=%+d (cc=%.3f) | fixed cc: R0=%.4f W1b20=%.4f UQW1b20=%.4f Sym20=%.4f (Sym20-W1b20=%+.4f, 60m MBB=[%+.4f,%+.4f]) | L0 Sym20=%.4f\n', ...
        tn, cal_main.lag_m, cal_main.pol, cal_main.cal_cc, ...
        meth.R0_Eq.cc_fixed_signed, meth.W1b20.cc_fixed_signed, meth.UQW1b20.cc_fixed_signed, meth.UQWSym20.cc_fixed_signed, ...
        mbb.UQWSym20_minus_W1b20.fixed_blk60m.delta, mbb.UQWSym20_minus_W1b20.fixed_blk60m.ci95(1), mbb.UQWSym20_minus_W1b20.fixed_blk60m.ci95(2), ...
        meth.UQWSym20.cc_L0_signed);
end
end

function ws = subset_well_z(w, z_lo, z_hi)
m = (w.zw >= z_lo - 1e-6) & (w.zw <= z_hi + 1e-6);
ws = w;
ws.zw = w.zw(m); ws.sw = w.sw(m); ws.rw = w.rw(m); ws.iz = w.iz(m); ws.ix = w.ix(m);
end

function out = run_volve5081_25(ops_all, wdir_old, wdir_f11, cfg, core, U)
p1_sc = 'D:\tmp_uqrtm_p1_geophysics_20261202\volve25_p1';
j25 = jsondecode(fileread('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results\volve25_p2_fulldepth.json'));
qeff = double(j25.blind_q_eff_zero_well_leak.Q_eff_ols);
bw = double(j25.bw_r0_cyckm(:)');
P = fld_setup();
f_run = double(P.f(:)'); nf = numel(f_run);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2}); nin = P.nzi * P.nxi;
[Zin, Xin] = ndgrid(z_in, x_in);
am = (Zin >= cfg.anc_z_m(1) & Zin <= cfg.anc_z_m(2)) & (Xin >= cfg.anc_x_m(1) & Xin <= cfg.anc_x_m(2));
G = load(fullfile(p1_sc, 'volve25_p1_geom.mat'), 'w_sb2', 'TS_sb2', 'tanc_new', 'neff_res');
tr = max(G.TS_sb2 - single(G.tanc_new.sb2), single(0));
mu = sum(G.w_sb2 .* tr, 2) ./ max(sum(G.w_sb2, 2), single(1e-12));
max_ts = double(max(tr(:))); ne = G.neff_res.sb2; clear G tr
Ir = zeros(nin, nf, 'single'); I = Ir; F1 = Ir; F3 = Ir; J0 = complex(Ir); J1 = J0; J2 = J0;
for w = 1:3
    S = load(fullfile(p1_sc, sprintf('ac_worker_%dof3.mat', w)), 'jf_list','I_raw','I_sb2','If1_sb2','If3_sb2','J0_sb2','J1_sb2','J2_sb2');
    jf = S.jf_list; Ir(:,jf)=S.I_raw; I(:,jf)=S.I_sb2; F1(:,jf)=S.If1_sb2; F3(:,jf)=S.If3_sb2;
    J0(:,jf)=S.J0_sb2; J1(:,jf)=S.J1_sb2; J2(:,jf)=S.J2_sb2; clear S
end
iv1 = core.band_inv_snr(I, F1, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
iv3 = core.band_inv_snr(I, F3, f_run, P.nzi, P.nxi, P.dx, cfg.snr_band_hz, cfg.snr_box_m, cfg.snr_cap);
[iv, ~, ~] = core.est_eb_v2(iv1, iv3, ne, cfg.eb_eps_min);
S_anc = arrayfun(@(q) rms(double(I(am(:), q))), 1:nf);
[we, ~, ~] = core.fit_psae(f_run, S_anc, [6.0, 22.0], 14.5);
xg = single(linspace(0, 1.05 * max_ts / 0.3 + 1e-6, 1601));
clear I F1 F3 iv1 iv3

wf5 = core.load_well(fullfile(wdir_old, 'well_F-5.bin'), z_in, x_in);
wf14 = core.load_well(fullfile(wdir_old, 'well_F-14.bin'), z_in, x_in);
wfn = core.load_well(fullfile(wdir_f11, 'well_F-11A_near5081.bin'), z_in, x_in);
wff = core.load_well(fullfile(wdir_f11, 'well_F-11A_full.bin'), z_in, x_in);
cal_w = {wf5, wf14};
cal_r = {core.bp_z(wf5.rw, wf5.dzw, bw(1), bw(2)), core.bp_z(wf14.rw, wf14.dzw, bw(1), bw(2))};
tdefs = {{'F11A_near5081', wfn, core.bp_z(wfn.rw, wfn.dzw, bw(1), bw(2))}, ...
         {'F11A_full',     wff, core.bp_z(wff.rw, wff.dzw, bw(1), bw(2))}};

z_iv = zeros(nin, 1, 'single');
out = struct('calibration_wells', 'F-5 + F-14 (on R0_Eq)', 'Q_eff_ols', qeff, 'm_eval_note', 'Single nominal scale m_rel=1.0');
for pair = {{'Q120', 120.0}, {'Qeff', qeff}}
    qt = pair{1}{1}; qv = pair{1}{2}; m_s = qv / 120.0;
    imgs = struct();
    for io = 1:numel(ops_all)
        op = ops_all{io}; on = op{1}; kd = op{2};
        acc = zeros(nin, 1);
        for jf = 1:nf
            if strcmp(kd, 'raw'), acc = acc + double(Ir(:, jf));
            elseif strcmp(kd, 'eq'), acc = acc + we(jf) * double(real(J0(:, jf)));
            else
                if strcmp(kd, 'ph'), ivv = Inf; elseif strcmp(kd, 'iq'), ivv = z_iv; else, ivv = iv(:, jf); end
                acc = acc + we(jf) * double(core.eval_3moment_rel(J0(:,jf), J1(:,jf), J2(:,jf), mu, ivv, f_run(jf), m_s, op{3}, op{4}, 25.0, xg, op{5}, op{6}));
            end
        end
        imgs.(on) = core.prep_image(acc, P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
    end
    fprintf('  [Volve5081 4-25 %s (Q=%.1f)]\n', qt, qv);
    out.(qt) = eval_suite_fixed_reg(imgs, z_in, P.dx, cfg, cal_w, cal_r, tdefs, bw(1), bw(2), 60.0, false, 80.0, 40.0, U, core);
end
end

function [out, subb] = run_volve5081_45(ops_all, wdir_old, wdir_f11, cfg, core, U)
j45 = jsondecode(fileread('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results\volve45_248_p2_fulldepth.json'));
qeff = double(j45.blind_q_eff_full.Q_eff_ols);
kfix = double(j45.kfix(:)');
kr0  = double(j45.kr0(:)');
vr_approx = 2.0 * 40.0 / kfix(2) * 1000.0; % infer exact conversion used in kfix
M45 = jsondecode(fileread('D:\tmp_uqrtm_geophys_20261126\fld45_248\meta.json'));
dx = double(M45.dx); np = double(M45.npml); nzi = double(M45.nzi); nxi = double(M45.nxi); nin = nzi * nxi;
z_in = ((1:double(M45.nz)) - np - 1) * dx; z_in = z_in(np + (1:nzi));
x_in = double(M45.xmin) + ((1:double(M45.nx)) - np - 1) * dx; x_in = x_in(np + (1:nxi));
f_run = double(M45.f(:)'); nf = numel(f_run);
p2_v45 = 'D:\tmp_uqrtm_p2_geophysics_20261207\volve45_248';
p1_dir = fullfile(p2_v45, 'p1_165');
SP = load(fullfile(p2_v45, 'priors_v6', 'pr_sb2_full.mat'), 'iv_eb', 'psae');
iv = SP.iv_eb; we = double(SP.psae.W_psae1); clear SP
SM = load(fullfile(p2_v45, 'mu_info_p2_248.mat'), 'mu_info');
mu = SM.mu_info.sb2.mu; max_ts = double(SM.mu_info.sb2.max_ts); clear SM
xg = single(linspace(0, 1.05 * max_ts / (0.6 * 80/120) + 1e-6, 1601));

wf5 = core.load_well(fullfile(wdir_old, 'well_F-5.bin'), z_in, x_in);
wf14 = core.load_well(fullfile(wdir_old, 'well_F-14.bin'), z_in, x_in);
wfn = core.load_well(fullfile(wdir_f11, 'well_F-11A_near5081.bin'), z_in, x_in);
wff = core.load_well(fullfile(wdir_f11, 'well_F-11A_full.bin'), z_in, x_in);
cal_w = {wf5, wf14};
cal_r = {core.bp_z(wf5.rw, wf5.dzw, kfix(1), kfix(2)), core.bp_z(wf14.rw, wf14.dzw, kfix(1), kfix(2))};
tdefs = {{'F11A_near5081', wfn, core.bp_z(wfn.rw, wfn.dzw, kfix(1), kfix(2))}, ...
         {'F11A_full',     wff, core.bp_z(wff.rw, wff.dzw, kfix(1), kfix(2))}};

z_iv = zeros(nin, 1, 'single');
out = struct('calibration_wells', 'F-5 + F-14 (on R0_Eq)', 'Q_eff_ols', qeff, 'kfix_cyckm', kfix, 'kr0_cyckm', kr0);
sub_bands_hz = {[4, 15], [10, 25], [18, 32], [25, 42]};
sub_names = {'b_04_15Hz', 'b_10_25Hz', 'b_18_32Hz', 'b_25_42Hz'};
subb = struct('Q_eff_ols', qeff, 'bands_hz', {sub_bands_hz}, 'vr_inferred_ms', vr_approx, 'bands', struct());

for pair = {{'Q120', 120.0}, {'Qeff', qeff}}
    qt = pair{1}{1}; qv = pair{1}{2}; m_s = qv / 120.0;
    do_sub = strcmp(qt, 'Qeff');
    acc_map = struct(); sub_map = struct();
    for io = 1:numel(ops_all)
        on = ops_all{io}{1}; acc_map.(on) = zeros(nin, 1);
        if do_sub && ismember(on, {'R0_Eq','W1b20','UQW1b20','UQWSym20','UQWSym20_MU'})
            for ib = 1:4, sub_map.(on).(sub_names{ib}) = zeros(nin, 1); end
        end
    end
    for jf = 1:nf
        f = f_run(jf);
        D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f', 'J0_sb2', 'J1_sb2');
        for io = 1:numel(ops_all)
            op = ops_all{io}; on = op{1}; kd = op{2};
            if strcmp(kd, 'raw'), vf = double(D.I_raw_f);
            elseif strcmp(kd, 'eq'), vf = we(jf) * double(real(D.J0_sb2));
            else
                if strcmp(kd, 'ph'), ivv = Inf; elseif strcmp(kd, 'iq'), ivv = z_iv; else, ivv = iv(:, jf); end
                vf = we(jf) * double(core.eval_2moment_rel(D.J0_sb2, D.J1_sb2, mu, ivv, f, m_s, op{3}, op{4}, 25.0, xg, op{5}, op{6}));
            end
            acc_map.(on) = acc_map.(on) + vf;
            if do_sub && isfield(sub_map, on)
                for ib = 1:4
                    br = sub_bands_hz{ib};
                    if f >= br(1) && f <= br(2)
                        sub_map.(on).(sub_names{ib}) = sub_map.(on).(sub_names{ib}) + vf;
                    end
                end
            end
        end
    end
    imgs = struct();
    for io = 1:numel(ops_all)
        on = ops_all{io}{1};
        imgs.(on) = core.prep_image(acc_map.(on), nzi, nxi, z_in, dx, cfg.bg_sigma_m, cfg.z_mute_m);
    end
    fprintf('  [Volve5081 4-45 %s (Q=%.1f)]\n', qt, qv);
    out.(qt) = eval_suite_fixed_reg(imgs, z_in, dx, cfg, cal_w, cal_r, tdefs, kfix(1), kfix(2), 60.0, false, 80.0, 40.0, U, core);

    if do_sub
        lag_frz = out.(qt).calibration_main.lag_m;
        subb.frozen_lag_from_fullband_cal_m = lag_frz;
        for ib = 1:4
            bn = sub_names{ib}; br = sub_bands_hz{ib};
            kb = 2.0 * br / vr_approx * 1000.0;
            rbn = core.bp_z(wfn.rw, wfn.dzw, kb(1), kb(2));
            rbf = core.bp_z(wff.rw, wff.dzw, kb(1), kb(2));
            st_b = struct('f_hz', br, 'k_cyckm', kb, 'ops', struct());
            for on_c = {'R0_Eq','W1b20','UQW1b20','UQWSym20','UQWSym20_MU'}
                on = on_c{1};
                A_b = core.prep_image(sub_map.(on).(bn), nzi, nxi, z_in, dx, cfg.bg_sigma_m, cfg.z_mute_m);
                [tn0, ~] = U.extract_well_trace(A_b, wfn, 0.0,     dx, kb(1), kb(2), 20.0, core);
                [tnf, ~] = U.extract_well_trace(A_b, wfn, lag_frz, dx, kb(1), kb(2), 20.0, core);
                [tff, ~] = U.extract_well_trace(A_b, wff, lag_frz, dx, kb(1), kb(2), 20.0, core);
                [bn30, ln30] = core.well_tie_full(A_b, wfn, rbn, dx, kb(1), kb(2), 20.0, 30.0);
                st_b.ops.(on) = struct('near_L0', core.cc(tn0, rbn), 'near_fixed', core.cc(tnf, rbn), ...
                    'full_fixed', core.cc(tff, rbf), 'near_free30', bn30, 'near_free30_lag_m', ln30);
            end
            subb.bands.(bn) = st_b;
            fprintf('    [Sub-band %-9s] near_fixed: R0=%.4f W1b20=%.4f UQW1b20=%.4f Sym20=%.4f | near_free30: R0=%.4f Sym20=%.4f\n', ...
                bn, st_b.ops.R0_Eq.near_fixed, st_b.ops.W1b20.near_fixed, st_b.ops.UQW1b20.near_fixed, ...
                st_b.ops.UQWSym20.near_fixed, st_b.ops.R0_Eq.near_free30, st_b.ops.UQWSym20.near_free30);
        end
    end
end
clear iv
end

function out = run_p3_volve5065(ops_all, wdir_old, wdir_f11, cfg, core, U)
base_dir = 'D:\tmp_uqrtm_p3_field_20261209\volve5065';
jp = jsondecode(fileread('c:\Users\qq175\Downloads\研究\uq_rtm_p3_field_20261209\results\p3_volve5065_fulldepth.json'));
qeff = double(jp.blind_q_eff_full.Q_eff_ols);
kr0  = double(jp.kr0_cyckm(:)');
[M, z_in, x_in, f_run, mu, iv, we, xg] = load_p3_sb2(base_dir, 120.0);
dx = double(M.dx); nzi = double(M.nzi); nxi = double(M.nxi);
wf5 = core.load_well(fullfile(wdir_old, 'well_F-5.bin'), z_in, x_in);
wf14 = core.load_well(fullfile(wdir_old, 'well_F-14.bin'), z_in, x_in);
wfn = core.load_well(fullfile(wdir_f11, 'well_F-11A_near5065.bin'), z_in, x_in);
wff = core.load_well(fullfile(wdir_f11, 'well_F-11A_full.bin'), z_in, x_in);
cal_w = {wf5, wf14};
cal_r = {core.bp_z(wf5.rw, wf5.dzw, kr0(1), kr0(2)), core.bp_z(wf14.rw, wf14.dzw, kr0(1), kr0(2))};
tdefs = {{'F11A_near5065', wfn, core.bp_z(wfn.rw, wfn.dzw, kr0(1), kr0(2))}, ...
         {'F11A_full',     wff, core.bp_z(wff.rw, wff.dzw, kr0(1), kr0(2))}};
out = struct('calibration_wells', 'F-5 + F-14 (on R0_Eq)', 'Q_eff_ols', qeff, 'kr0_cyckm', kr0);
p1_dir = fullfile(base_dir, 'p1_moments');
for pair = {{'Q120', 120.0}, {'Qeff', qeff}}
    qt = pair{1}{1}; qv = pair{1}{2};
    imgs = build_p3_imgs(p1_dir, ops_all, f_run, nzi, nxi, z_in, dx, cfg, mu, iv, we, xg, qv, 120.0, core);
    fprintf('  [Volve5065 4-25 %s (Q=%.1f)]\n', qt, qv);
    out.(qt) = eval_suite_fixed_reg(imgs, z_in, dx, cfg, cal_w, cal_r, tdefs, kr0(1), kr0(2), 60.0, false, 80.0, 40.0, U, core);
end
end

function out = run_p3_viking(tag, q_vals, q_tags, wdir_vg, cal_fn, cal_z, test_fn, cfg, core, U, ops_all)
base_dir = fullfile('D:\tmp_uqrtm_p3_field_20261209', tag);
jp = jsondecode(fileread(fullfile('c:\Users\qq175\Downloads\研究\uq_rtm_p3_field_20261209\results', ['p3_' tag '_fulldepth.json'])));
kr0 = double(jp.kr0_cyckm(:)');
cfg_v = cfg; cfg_v.z_mute_m = 400.0;
[M, z_in, x_in, f_run, mu, iv, we, xg] = load_p3_sb2(base_dir, 100.0);
dx = double(M.dx); nzi = double(M.nzi); nxi = double(M.nxi);
wc = subset_well_z(core.load_well(fullfile(wdir_vg, cal_fn), z_in, x_in), cal_z(1), cal_z(2));
wt = core.load_well(fullfile(wdir_vg, test_fn), z_in, x_in);
cal_w = {wc}; cal_r = {core.bp_z(wc.rw, wc.dzw, kr0(1), kr0(2))};
tdefs = {{strrep(strrep(test_fn,'well_',''),'.bin',''), wt, core.bp_z(wt.rw, wt.dzw, kr0(1), kr0(2))}};
out = struct('calibration_segment', sprintf('%s [%.0f-%.0f m] on R0_Eq (allow_flip=true, max_lag=160m)', cal_fn, cal_z(1), cal_z(2)), ...
    'test_segment', test_fn, 'kr0_cyckm', kr0, ...
    'blinding_caveat', 'Deep background velocity (>1.7 km) includes smoothed Wells 4 & 5 trend; blinding covers Q estimation only.');
p1_dir = fullfile(base_dir, 'p1_moments');
for iq = 1:numel(q_vals)
    qt = q_tags{iq}; qv = q_vals(iq);
    imgs = build_p3_imgs(p1_dir, ops_all, f_run, nzi, nxi, z_in, dx, cfg_v, mu, iv, we, xg, qv, 100.0, core);
    fprintf('  [%s %s (Q=%.1f)]\n', tag, qt, qv);
    out.(qt) = eval_suite_fixed_reg(imgs, z_in, dx, cfg_v, cal_w, cal_r, tdefs, kr0(1), kr0(2), 160.0, true, 160.0, 40.0, U, core);
end
end

function [M, z_in, x_in, f_run, mu, iv, we, xg] = load_p3_sb2(base_dir, q0)
M = jsondecode(fileread(fullfile(base_dir, 'meta.json')));
dx = double(M.dx); np = double(M.npml); nzi = double(M.nzi); nxi = double(M.nxi);
z_in = ((1:double(M.nz)) - np - 1) * dx; z_in = z_in(np + (1:nzi));
x_in = double(M.xmin) + ((1:double(M.nx)) - np - 1) * dx; x_in = x_in(np + (1:nxi));
f_run = double(M.f(:)');
SM = load(fullfile(base_dir, 'mu_info.mat'), 'mu_info');
mu = SM.mu_info.sb2.mu; max_ts = double(SM.mu_info.sb2.max_ts); clear SM
SP = load(fullfile(base_dir, 'priors', 'pr_sb2_full.mat'), 'iv_eb', 'psae');
iv = SP.iv_eb; we = double(SP.psae.W_psae1); clear SP
xg = single(linspace(0, 1.05 * max_ts / (0.6 * 60.0 / q0) + 1e-6, 1601));
end

function imgs = build_p3_imgs(p1_dir, ops_all, f_run, nzi, nxi, z_in, dx, cfg, mu, iv, we, xg, qv, q0, core)
nf = numel(f_run); nin = nzi * nxi;
z_iv = zeros(nin, 1, 'single');
is_zero_comp = isinf(qv);
acc = struct();
for io = 1:numel(ops_all), acc.(ops_all{io}{1}) = zeros(nin, 1); end
for jf = 1:nf
    f = f_run(jf);
    D = load(fullfile(p1_dir, sprintf('f_%03d.mat', jf)), 'I_raw_f', 'J0_sb2', 'J1_sb2', 'J2_sb2');
    for io = 1:numel(ops_all)
        op = ops_all{io}; on = op{1}; kd = op{2};
        if strcmp(kd, 'raw')
            vf = double(D.I_raw_f);
        elseif strcmp(kd, 'eq') || is_zero_comp
            vf = we(jf) * double(real(D.J0_sb2));
        else
            if strcmp(kd, 'ph'), ivv = Inf; elseif strcmp(kd, 'iq'), ivv = z_iv; else, ivv = iv(:, jf); end
            vf = we(jf) * double(core.eval_3moment_rel(D.J0_sb2, D.J1_sb2, D.J2_sb2, mu, ivv, f, qv / q0, op{3}, op{4}, 25.0, xg, op{5}, op{6}));
        end
        acc.(on) = acc.(on) + vf;
    end
end
imgs = struct();
for io = 1:numel(ops_all)
    on = ops_all{io}{1};
    imgs.(on) = core.prep_image(acc.(on), nzi, nxi, z_in, dx, cfg.bg_sigma_m, cfg.z_mute_m);
end
end
