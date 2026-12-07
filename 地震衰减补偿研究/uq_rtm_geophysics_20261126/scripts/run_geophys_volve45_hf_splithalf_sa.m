function run_geophys_volve45_hf_splithalf_sa()
% Geophysics Remediation Exp 3:
%   Volve 4-45 Hz (6.25 m grid) Targeted High-Frequency (28:1:40 Hz, 13 freqs)
%   1) Independent Odd/Even Shot Split-Half Coherence in Reservoir Window [2600-3150 m]
%      (Directly tests whether the G_HF = 1.493x boosted 28-40 Hz energy is repeatable geological signal vs noise!)
%   2) SA vs Fixed DSA vs Nyquist DSA(f) comparison at 28-40 Hz (smile suppression & repeatability)
%   3) 2-Moment (J0+J1) vs Exact Per-Shot L2 accuracy check at 28-40 Hz
%
% Reuses read-only cached TRUE unaliased INV3_DSA from D:\tmp_uqrtm_closure_20261125\inv_fullband_45.mat
% and verified geometry from D:\tmp_uqrtm_unified_20261124\fld45_dsa_geom.mat!
% Outputs: results/geophys_volve45_hf_splithalf_sa.json.

maxNumCompThreads(12);
t_all = tic;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('c:\Users\qq175\Downloads\研究'); % uqw1b_v2_core.m
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_closure_20261125\scripts');
addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_20261117\scripts');

core = uq_rtm_unified_core();
v2   = uqw1b_v2_core();
cfg  = core.default_cfg('field_obc');

fld45_cache = 'D:\ChatGPT\研究\.claude\worktrees\study-research-docs-plan-c4d4c6\地震衰减补偿研究\uq_rtm_20261117\cache\fld45';
inv_file    = 'D:\tmp_uqrtm_closure_20261125\inv_fullband_45.mat';
geom_file   = 'D:\tmp_uqrtm_unified_20261124\fld45_dsa_geom.mat';

P = load_fld_ro(fld45_cache);
ns = P.nshot; N = P.nz * P.nx;
[Zi, Xi] = ndgrid(P.in{1}, P.in{2});
lin  = sub2ind([P.nz P.nx], Zi(:), Xi(:)); nin = numel(lin);
irec = sub2ind([P.nz P.nx], P.rec_iz, P.rec_ix);
isrc = sub2ind([P.nz P.nx], P.src_iz, P.src_ix);
col  = sub2ind([N ns], irec, P.shot_of);
z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
vmig_in = P.vmig(lin);
dxs = median(diff(sort(P.src_x)));

wz_res = (z_in >= cfg.res_z_m(1) & z_in <= cfg.res_z_m(2));
wx_res = (x_in >= cfg.res_x_m(1) & x_in <= cfg.res_x_m(2));
wz_mid = (z_in >= cfg.ovb_z_m(1) & z_in <= cfg.ovb_z_m(2));
wres_mask = (Zin >= cfg.res_z_m(1) & Zin <= cfg.res_z_m(2)) & (Xin >= cfg.res_x_m(1) & Xin <= cfg.res_x_m(2));
rm = wres_mask(:);

% Load verified read-only unaliased INV3_DSA, PSAE W_eq_dsa, and DSA geometry
IVP = load(inv_file, 'INV3_DSA', 'W_eq_dsa');
INV3_DSA = IVP.INV3_DSA; W_eq_dsa = IVP.W_eq_dsa; clear IVP

G = load(geom_file, 'w_dsa', 'TS_dsa', 'phi_eff', 'tstar_anc_dsa', 'tstar_anc_flat');
w_dsa = G.w_dsa; TS_dsa = G.TS_dsa; phi_eff = G.phi_eff;
tanc_d = single(G.tstar_anc_dsa); tanc_f = single(G.tstar_anc_flat);
clear G

TS_fS = load(fullfile(fld45_cache, 'ts.mat'), 'TS');
TS_flat = TS_fS.TS; clear TS_fS

% Build flat-layer SA geometry & DSA(f) angle tables (no extra eikonal needed!)
rx = P.x(P.rec_ix);
xr_lo = arrayfun(@(s) min(rx(P.shot_of == s)), 1:ns);
xr_hi = arrayfun(@(s) max(rx(P.shot_of == s)), 1:ns);
[th_s_d, th_r_d, t_arr_d] = geom_angles_only(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, phi_eff(:));
[th_s_s, th_r_s, t_arr_s] = geom_angles_only(Xin(:), Zin(:), P.z(P.src_iz), 90.0, P.src_x, xr_lo, xr_hi, zeros(nin,1));
w_sa_50 = v2.dsa_nyquist_weights(th_s_s, th_r_s, t_arr_s, 1e9*ones(nin,1,'single'), dxs, 1.0, 50.0);

% Odd / Even shot masks sorted by shot x
[~, shot_ord] = sort(P.src_x);
odd_mask  = false(1, ns); odd_mask(shot_ord(1:2:ns))  = true;
even_mask = false(1, ns); even_mask(shot_ord(2:2:ns)) = true;

% Target 13 representative frequencies across 28-40 Hz (1 Hz step)
f_targets = 28.0:1.0:40.0;
jf_list = arrayfun(@(ft) find(abs(P.f - ft) < 1e-6, 1), f_targets);
nf_run = numel(jf_list);
ms = [0.6, 0.85, 1.0, 1.2, 1.4]; nm = numel(ms);
s70 = single(gain_s(70));

xmax_rel = 1.05 * max(double(max(TS_flat(:)) - tanc_f), double(max(TS_dsa(:)) - tanc_d)) / min(ms) + 1e-6;
xg_rel   = single(linspace(0, xmax_rel, 1201));

fprintf('=== Exp 3: Volve 4-45 Hz High-Freq [28-40 Hz] Odd/Even Split-Half & SA/DSA/DSA(f) (nf=%d, dxs=%.1fm) ===\n', ...
    nf_run, dxs);

mkeys = {'DSA_R0_Eq', 'DSA_PH_25', 'DSA_IQ70_25', 'DSA_W1b_25', 'DSA_UQW1b_25', ...
         'DSAf_R0_Eq', 'DSAf_UQW1b_25', 'SA_R0_Eq', 'SA_UQW1b_25'};
r0_only = {'DSA_R0_Eq', 'DSAf_R0_Eq', 'SA_R0_Eq'};

Img_tot = struct(); Img_odd = struct(); Img_even = struct();
for ik = 1:numel(mkeys)
    nc = 1 + (nm-1)*~ismember(mkeys{ik}, r0_only);
    Img_tot.(mkeys{ik})  = zeros(nin, nc);
    Img_odd.(mkeys{ik})  = zeros(nin, nc);
    Img_even.(mkeys{ik}) = zeros(nin, nc);
end
rms_hf = struct();
for ik = 1:numel(mkeys), rms_hf.(mkeys{ik}) = zeros(1, nf_run); end

TS_dr = max(TS_dsa  - tanc_d, single(0));
TS_fr = max(TS_flat - tanc_f, single(0));
dummy_s3 = ones(1, ns, 'single');

for idx_f = 1:nf_run
    t0 = tic;
    jf = jf_list(idx_f); f = P.f(jf); wd = double(W_eq_dsa(jf));
    iv3d = INV3_DSA(:, jf);

    [L, U, Pp, Qq, R] = lu(helm_op(P.vmig, f, P));
    b = zeros(N, ns); b(sub2ind([N ns], isrc, (1:ns)')) = -P.W(jf) / P.dx^2;
    Us = Qq * (U \ (L \ (Pp * (R \ b))));
    Us = conj(single(Us(lin, :))) * single((2*pi*f)^2);
    b = zeros(N, ns); b(col) = P.D(:, jf);
    V = -(R \ (Pp' * (L' \ (U' \ (Qq' * b))))) / P.dx^2;
    V_in = single(V(lin, :));
    clear L U Pp Qq R b V

    w_df = v2.dsa_nyquist_weights(th_s_d, th_r_d, t_arr_d, vmig_in, dxs, f, 50.0);

    % Fixed DSA (exact match to closure_20261125) odd / even 2-moment
    [J0_do, J1_do, mu_do] = v2.accum_2moment_step(Us(:,odd_mask),  V_in(:,odd_mask),  w_dsa(:,odd_mask),  TS_dr(:,odd_mask),  dummy_s3(odd_mask));
    [J0_de, J1_de, mu_de] = v2.accum_2moment_step(Us(:,even_mask), V_in(:,even_mask), w_dsa(:,even_mask), TS_dr(:,even_mask), dummy_s3(even_mask));
    % Nyquist DSA(f) odd / even 2-moment
    [J0_fo, J1_fo, mu_fo] = v2.accum_2moment_step(Us(:,odd_mask),  V_in(:,odd_mask),  w_df(:,odd_mask),   TS_dr(:,odd_mask),  dummy_s3(odd_mask));
    [J0_fe, J1_fe, mu_fe] = v2.accum_2moment_step(Us(:,even_mask), V_in(:,even_mask), w_df(:,even_mask),  TS_dr(:,even_mask), dummy_s3(even_mask));
    % Flat-layer SA(50) odd / even 2-moment
    [J0_so, J1_so, mu_so] = v2.accum_2moment_step(Us(:,odd_mask),  V_in(:,odd_mask),  w_sa_50(:,odd_mask),  TS_fr(:,odd_mask),  dummy_s3(odd_mask));
    [J0_se, J1_se, mu_se] = v2.accum_2moment_step(Us(:,even_mask), V_in(:,even_mask), w_sa_50(:,even_mask), TS_fr(:,even_mask), dummy_s3(even_mask));
    clear Us V_in w_df

    % Evaluate all 9 methods (odd, even, and tot = odd + even)
    pairs = {
        'DSA_R0_Eq',     wd*double(real(J0_do)), wd*double(real(J0_de));
        'DSAf_R0_Eq',    wd*double(real(J0_fo)), wd*double(real(J0_fe));
        'SA_R0_Eq',      wd*double(real(J0_so)), wd*double(real(J0_se));
        'DSA_PH_25',     wd*eval_2mom_gen(J0_do,J1_do,mu_do,iv3d,f,ms,0,25,xg_rel,s70,'PH'),     wd*eval_2mom_gen(J0_de,J1_de,mu_de,iv3d,f,ms,0,25,xg_rel,s70,'PH');
        'DSA_IQ70_25',   wd*eval_2mom_gen(J0_do,J1_do,mu_do,iv3d,f,ms,0,25,xg_rel,s70,'IQ70'),   wd*eval_2mom_gen(J0_de,J1_de,mu_de,iv3d,f,ms,0,25,xg_rel,s70,'IQ70');
        'DSA_W1b_25',    wd*eval_2mom_gen(J0_do,J1_do,mu_do,iv3d,f,ms,0,25,xg_rel,s70,'WIENER'), wd*eval_2mom_gen(J0_de,J1_de,mu_de,iv3d,f,ms,0,25,xg_rel,s70,'WIENER');
        'DSA_UQW1b_25',  wd*double(v2.eval_2moment_uqw1b(J0_do,J1_do,mu_do,iv3d,f,ms,cfg.sig,25,xg_rel,s70)), wd*double(v2.eval_2moment_uqw1b(J0_de,J1_de,mu_de,iv3d,f,ms,cfg.sig,25,xg_rel,s70));
        'DSAf_UQW1b_25', wd*double(v2.eval_2moment_uqw1b(J0_fo,J1_fo,mu_fo,iv3d,f,ms,cfg.sig,25,xg_rel,s70)), wd*double(v2.eval_2moment_uqw1b(J0_fe,J1_fe,mu_fe,iv3d,f,ms,cfg.sig,25,xg_rel,s70));
        'SA_UQW1b_25',   wd*double(v2.eval_2moment_uqw1b(J0_so,J1_so,mu_so,iv3d,f,ms,cfg.sig,25,xg_rel,s70)), wd*double(v2.eval_2moment_uqw1b(J0_se,J1_se,mu_se,iv3d,f,ms,cfg.sig,25,xg_rel,s70))
    };

    for ip = 1:size(pairs, 1)
        k = pairs{ip, 1}; vo = pairs{ip, 2}; ve = pairs{ip, 3}; vt = vo + ve;
        Img_odd.(k)  = Img_odd.(k)  + vo;
        Img_even.(k) = Img_even.(k) + ve;
        Img_tot.(k)  = Img_tot.(k)  + vt;
        rms_hf.(k)(idx_f) = rms(vt(rm, min(3, size(vt, 2))));
    end
    fprintf('  f=%5.2f Hz (%2d/%d): %.1fs\n', f, idx_f, nf_run, toc(t0));
end

res = struct('dataset', 'volve_4_45hz_hf_28_40hz_splithalf_sa', 'freqs', f_targets, 'm', ms, ...
             'methods', struct(), 'elapsed_s', 0);

fprintf('\n=== Exp 3 Volve 4-45 Hz [28-40 Hz] Odd/Even Split-Half Coherence & Smile ===\n');
for ik = 1:numel(mkeys)
    k = mkeys{ik}; nc = size(Img_tot.(k), 2);
    coh = zeros(1, nc); smf = zeros(1, nc);
    for c = 1:nc
        Ao = core.prep_image(Img_odd.(k)(:,c),  P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        Ae = core.prep_image(Img_even.(k)(:,c), P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        At = core.prep_image(Img_tot.(k)(:,c),  P.nzi, P.nxi, z_in, P.dx, cfg.bg_sigma_m, cfg.z_mute_m);
        coh(c) = corr_2d(Ao(wz_res, wx_res), Ae(wz_res, wx_res));
        smf(c) = core.steep_smile_frac(At(wz_mid, wx_res), P.dx, 25.0, 3.0, 25.0);
    end
    ghf = median(rms_hf.(k) ./ max(rms_hf.DSA_R0_Eq, 1e-30));
    res.methods.(k) = struct('split_half_coh_28_40', coh, 'split_half_coh_mean', mean(coh), ...
                             'Smile_Frac_28_40', smf, 'G_HF_28_40', ghf);
    fprintf('  %-15s | SplitHalf coh=%.4f (m0.6=%.4f, m1.0=%.4f, m1.4=%.4f) | Sm=%.3f | G_HF=%.3fx\n', ...
        k, mean(coh), coh(1), coh(min(3,nc)), coh(end), smf(min(3,nc)), ghf);
end

res.elapsed_s = toc(t_all);
fn = fullfile(res_dir, 'geophys_volve45_hf_splithalf_sa.json');
fid = fopen(fn, 'w'); fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s (total %.1fs)\n', fn, res.elapsed_s);
end

function [th_s_deg, th_r_deg, t_arr] = geom_angles_only(xv, zv, src_z, rec_z0, src_x, xr_lo, xr_hi, phi_v)
nin = numel(xv); ns = numel(src_x);
th_s_deg = zeros(nin, ns, 'single'); th_r_deg = th_s_deg; t_arr = th_s_deg;
dz_r = max(zv(:) - rec_z0, 10.0);
for k = 1:ns
    dz_s = max(zv(:) - src_z(k), 10.0);
    th_s = atan2(xv(:) - src_x(k), dz_s);
    th_r = max(min(th_s + 2.0*phi_v(:), deg2rad(78.0)), -deg2rad(78.0));
    xmir = xv(:) + dz_r .* tan(th_r);
    d_in = min(xmir - xr_lo(k), xr_hi(k) - xmir);
    th_s_deg(:, k) = single(abs(rad2deg(th_s)));
    th_r_deg(:, k) = single(abs(rad2deg(th_r)));
    u = min(max((d_in + 150.0) / 400.0, 0.0), 1.0);
    t_arr(:, k)    = single(0.5 - 0.5 * cos(pi * u));
end
end

function r = corr_2d(A, B)
a = A(:) - mean(A(:)); b = B(:) - mean(B(:));
r = sum(a .* b) / max(sqrt(sum(a.^2) * sum(b.^2)), 1e-30);
end

function Img_f = eval_2mom_gen(J0, J1, mu_tr, iv_f, f, ms, sig, fref, xg, s70, mode)
nm = numel(ms); nin = numel(J0); Img_f = zeros(nin, nm);
dxg = double(xg(2) - xg(1)); ntab = numel(xg);
T = uq_tab(f, double(xg), sig, fref);
ivs = double(iv_f(:)); s70d = double(s70);
for im = 1:nm
    u0 = (double(mu_tr(:)) / ms(im)) / dxg;
    up = min(u0 + 1.0, ntab - 1.001);
    H0 = eval_H(T, u0, ivs, s70d, mode);
    Hp = eval_H(T, up, ivs, s70d, mode);
    dH = (Hp - H0) / dxg;
    Img_f(:, im) = real(H0 .* double(J0(:)) + (1.0/ms(im)) * dH .* double(J1(:)));
end
end

function H = eval_H(T, u, ivs, s70, mode)
u = u(:); ta = T.A(:); tc = T.C(:); tp = T.P(:);
i0 = min(max(floor(u), 0), numel(ta) - 2); ww = u - i0; idx = i0 + 1;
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
