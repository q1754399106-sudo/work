function run_wp1_physics_verify_v2()
% WP1 (Round 2): Analytical Circular-Arc Factored-Eikonal xmir_bent_v2 Verification,
%                True Viscoacoustic Q-RTM (Unreg / Reg20 / Reg15) No-Strawman Proof,
%                and Volve 10m Real Velocity Field Str vs Bent_v1 vs Bent_v2 Audit.

maxNumCompThreads(12);
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

addpath('D:\ChatGPT\研究\地震衰减补偿研究\uq_rtm_20261117\scripts');
core = uq_rtm_xmir_qrtm_v2_core();
out = struct();

%% ========================================================================
%  TEST 1A: Exact Analytical Circular-Arc Snell Ray Test in v(z) = 1500 + 0.8*z
%           Comparing xmir_str vs xmir_bent_v1 (1st-order eik) vs xmir_bent_v2 (factored eik)
%  ========================================================================
fprintf('=== WP1-v2 Test 1A: Analytical Circular-Arc Snell Ray (v(z) = 1500 + 0.8*z) ===\n');
P.dx = 10.0; P.npml = 18; P.nzi = 200; P.nxi = 300;
P.nz = P.nzi + 2*P.npml; P.nx = P.nxi + 2*P.npml;
P.z = ((1:P.nz)' - P.npml - 1) * P.dx;
P.x = ((1:P.nx)  - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
v0 = 1500.0; g = 0.8;
[Zfull, ~] = ndgrid(P.z, P.x);
v_lin = v0 + g * max(Zfull, 0.0);
s_lin = 1.0 ./ v_lin;

z_src = 0.0; iz_src = P.npml + 1; ix_src = P.npml + 101; xs_val = P.x(ix_src);
F_T_v1 = eikonal_fs(s_lin, P.dx, iz_src, ix_src);
F_T_v2 = core.eikonal_factored(s_lin, P.dx, iz_src, ix_src, 6);
F_ts   = zeros(P.nz, P.nx, 1, 'single');

z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
[Zi_f, Xi_f] = ndgrid(P.in{1}, P.in{2});
eval_mask = (Zin >= 500 & Zin <= 1800) & (Xin - xs_val >= 200 & Xin - xs_val <= 1400);

zc = -v0 / g; dx_m = Xin - xs_val;
xc_arc = 0.5 * (xs_val + Xin) + (Zin ./ max(2 * dx_m, 1e-6)) .* (Zin - 2*zc);
th_s_exact = atan2(Zin - zc, xc_arc - Xin);

cfg_t = core.default_cfg('synth_10m');
cfg_t.dip_cone_deg = 0.0; % exact single-dip analytical test
dips_deg = [-20, -10, 0, 10, 20];
t1a = struct();
for id = 1:numel(dips_deg)
    phi_d = dips_deg(id);
    phi_2d = deg2rad(phi_d) * ones(P.nzi, P.nxi);
    th_r_ex = th_s_exact + 2 * phi_2d;
    v_loc = v0 + g * Zin; px_ex = sin(th_r_ex) ./ v_loc;
    sin_s = px_ex * v0;
    valid = eval_mask & (abs(th_r_ex) < deg2rad(80)) & (abs(sin_s) < 0.98) & (abs(px_ex) > 1e-9);
    th_srf = asin(min(max(sin_s, -1), 1));
    xm_ex = Xin + (cos(th_srf) - cos(th_r_ex)) ./ (g * max(abs(px_ex), 1e-12)) .* sign(px_ex);
    xm_ex(abs(px_ex) <= 1e-9) = Xin(abs(px_ex) <= 1e-9);

    [~, ~, xm_s, ths_s] = core.build_dsa_str(Xin(:), Zin(:), z_src, z_src, xs_val, -1e5, 1e5, phi_2d(:), F_ts, Zi_f(:), Xi_f(:), P.nz, P.nx, cfg_t);
    [~, ~, d1] = core.build_dsa_bent_v2(v_lin, P, z_src, z_src, xs_val, -1e5, 1e5, phi_2d, ones(P.nzi,P.nxi), F_T_v1, F_ts, cfg_t);
    [~, ~, d2] = core.build_dsa_bent_v2(v_lin, P, z_src, z_src, xs_val, -1e5, 1e5, phi_2d, ones(P.nzi,P.nxi), F_T_v2, F_ts, cfg_t);

    es  = abs(reshape(double(xm_s),   P.nzi, P.nxi) - xm_ex);
    eb1 = abs(reshape(double(d1.xmir), P.nzi, P.nxi) - xm_ex);
    eb2 = abs(reshape(double(d2.xmir), P.nzi, P.nxi) - xm_ex);
    ts_s  = abs(reshape(double(ths_s), P.nzi, P.nxi) - rad2deg(th_s_exact));
    ts_b1 = abs(reshape(double(d1.th_s_deg), P.nzi, P.nxi) - rad2deg(th_s_exact));
    ts_b2 = abs(reshape(double(d2.th_s_deg), P.nzi, P.nxi) - rad2deg(th_s_exact));

    red1 = (1 - median(eb1(valid)) / max(median(es(valid)), 1e-9)) * 100;
    red2 = (1 - median(eb2(valid)) / max(median(es(valid)), 1e-9)) * 100;
    fprintf('  dip=%+3d deg (N=%5d): th_s Str=%.2f v1=%.2f v2=%.3f deg | xmir Str=%6.1fm v1=%5.1fm v2=%5.2fm (p90=%5.2fm) | red_v2=%.2f%%\n', ...
        phi_d, nnz(valid), median(ts_s(valid)), median(ts_b1(valid)), median(ts_b2(valid)), ...
        median(es(valid)), median(eb1(valid)), median(eb2(valid)), prctile(eb2(valid), 90), red2);

    key = sprintf('dip_%s%d', ternary(phi_d<0,'m','p'), abs(phi_d));
    t1a.(key) = struct('dip_deg', phi_d, 'n_pts', nnz(valid), ...
        'th_s_med_err_str_deg', median(ts_s(valid)), 'th_s_med_err_v1_deg', median(ts_b1(valid)), 'th_s_med_err_v2_deg', median(ts_b2(valid)), ...
        'xmir_med_err_str_m', median(es(valid)), 'xmir_p90_err_str_m', prctile(es(valid), 90), ...
        'xmir_med_err_v1_m', median(eb1(valid)), 'xmir_p90_err_v1_m', prctile(eb1(valid), 90), ...
        'xmir_med_err_v2_m', median(eb2(valid)), 'xmir_p90_err_v2_m', prctile(eb2(valid), 90), ...
        'error_reduction_v1_pct', red1, 'error_reduction_v2_pct', red2);
end
out.test1a_analytical_ray = t1a;

%% ========================================================================
%  TEST 1B: Noise-Free True Viscoacoustic Q-RTM Physics Proof (Unreg / Reg20 / Reg15)
%  ========================================================================
fprintf('\n=== WP1-v2 Test 1B: Noise-Free True Viscoacoustic Wave-Eq Q-RTM Verification ===\n');
P2.dx = 10.0; P2.npml = 18; P2.nzi = 100; P2.nxi = 160;
P2.nz = P2.nzi + 2*P2.npml; P2.nx = P2.nxi + 2*P2.npml;
P2.z = ((1:P2.nz)' - P2.npml - 1) * P2.dx; P2.x = ((1:P2.nx) - P2.npml - 1) * P2.dx;
P2.in = {P2.npml + (1:P2.nzi), P2.npml + (1:P2.nxi)};
P2.izs = P2.npml + 3; P2.ixs = P2.npml + 1 + (8:3:152); P2.ixr = P2.npml + 1 + (0:1:P2.nxi-1);
ns = numel(P2.ixs); nr = numel(P2.ixr); N = P2.nz * P2.nx;
[Zi2, Xi2] = ndgrid(P2.in{1}, P2.in{2}); lin2 = sub2ind([P2.nz P2.nx], Zi2(:), Xi2(:)); nin2 = numel(lin2);
isrc2 = sub2ind([P2.nz P2.nx], P2.izs*ones(1,ns), P2.ixs);
irec2 = sub2ind([P2.nz P2.nx], P2.izs*ones(1,nr), P2.ixr);
[Zf2, Xf2] = ndgrid(P2.z, P2.x); z_in2 = P2.z(P2.in{1}); x_in2 = P2.x(P2.in{2});

z1 = 230.0 - 14.0 * exp(-((Xf2 - 770.0)/330.0).^2);
z2 = 625.0 - 36.0 * exp(-((Xf2 - 790.0)/300.0).^2) + 0.08*(Xf2 - 800.0);
z3 = 760.0 - 26.0 * exp(-((Xf2 - 790.0)/330.0).^2) + 0.06*(Xf2 - 800.0);
z4 = 890.0 - 14.0 * exp(-((Xf2 - 800.0)/370.0).^2);
v_true = 1850.0 * ones(P2.nz, P2.nx); v_true(Zf2>=z1)=2160; v_true(Zf2>=z2)=2580; v_true(Zf2>=z3)=2940; v_true(Zf2>=z4)=3320;
v_mig  = core.smooth2d(v_true, 2.5);
invQ_t = (1/90)*ones(P2.nz, P2.nx); invQ_t(Zf2 < 80) = 1/1000;
invQ_t = invQ_t + (1/14 - 1/90)*exp(-(((Xf2 - 790)/210).^2 + ((Zf2 - 415)/140).^2).^1.5);
Q_true = 1 ./ invQ_t;

freqs = 6.0:2.0:36.0; nf = numel(freqs); fref = 25.0; fpeak = 22.0;
I_ref = zeros(nin2,1); I_r0 = zeros(nin2,1); I_adj = zeros(nin2,1);
I_disp = zeros(nin2,1); I_comp = zeros(nin2,1);
for jf = 1:nf
    f = freqs(jf); w = 2*pi*f; W_src = (f/fpeak)^2 * exp(-(f/fpeak)^2);
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc2, 1:ns)) = -W_src / P2.dx^2;
    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P2));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src); D_bg = U_bg(irec2,:); Us_m = conj(U_bg(lin2,:))*w^2; clear U_bg
    [Le,Ue,Pe,Qe,Re] = lu(core.helm_op_visco(v_true, v_true, f, P2));
    U_el = core.solve_helm_shot(Le,Ue,Pe,Qe,Re, b_src); D_el = U_el(irec2,:) - D_bg; clear U_el Le Ue Pe Qe Re
    vc_t = core.make_visco_vel(v_true, Q_true, f, fref, P2.npml, 'att', 1.0);
    [Lv,Uv,Pv,Qv,Rv] = lu(core.helm_op_visco(vc_t, v_true, f, P2));
    U_vi = core.solve_helm_shot(Lv,Uv,Pv,Qv,Rv, b_src); D_vi = U_vi(irec2,:) - D_bg; clear U_vi Lv Uv Pv Qv Rv
    b_el = zeros(N,ns); b_el(irec2,:)=D_el; V_el = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_el, P2.dx);
    b_vi = zeros(N,ns); b_vi(irec2,:)=D_vi; V_r0 = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_vi, P2.dx); clear Lm Um Pm Qm Rm
    I_ref = I_ref + real(sum(Us_m.*V_el(lin2,:),2)); I_r0 = I_r0 + real(sum(Us_m.*V_r0(lin2,:),2)); clear V_el V_r0

    vc_a = core.make_visco_vel(v_mig, Q_true, f, fref, P2.npml, 'att', 1.0);
    [La,Ua,Pa,Qa,Ra] = lu(core.helm_op_visco(vc_a, v_mig, f, P2));
    Us_a = conj(core.solve_helm_shot(La,Ua,Pa,Qa,Ra, b_src)); Us_a = Us_a(lin2,:)*w^2;
    V_a  = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_vi, P2.dx); clear La Ua Pa Qa Ra
    I_adj = I_adj + real(sum(Us_a.*V_a(lin2,:),2)); clear Us_a V_a

    vc_d = core.make_visco_vel(v_mig, Q_true, f, fref, P2.npml, 'disp', 0.0);
    [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_d, v_mig, f, P2));
    Us_d = conj(core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd, b_src)); Us_d = Us_d(lin2,:)*w^2;
    V_d  = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_vi, P2.dx); clear Ld Ud Pd Qd Rd
    I_disp = I_disp + real(sum(Us_d.*V_d(lin2,:),2)); clear Us_d V_d

    vc_c = core.make_visco_vel(v_mig, Q_true, f, fref, P2.npml, 'comp', 1.0);
    [Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_c, v_mig, f, P2));
    Us_c = conj(core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src)); Us_c = Us_c(lin2,:)*w^2;
    V_c  = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_vi, P2.dx); clear Lc Uc Pc Qc Rc
    I_comp = I_comp + real(sum(Us_c.*V_c(lin2,:),2)); clear Us_c V_c
end
iz_w = find(z_in2>=560 & z_in2<=950); ix_w = find(x_in2>=180 & x_in2<=1420);
W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};
rms_w = @(A, W) sqrt(mean(A(z_in2>=W{2}(1)&z_in2<=W{2}(2), x_in2>=W{1}(1)&x_in2<=W{1}(2)).^2, 'all'));
R_ref  = core.prep_image(I_ref,  P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_r0   = core.prep_image(I_r0,   P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_adj  = core.prep_image(I_adj,  P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_disp = core.prep_image(I_disp, P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_comp = core.prep_image(I_comp, P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
ref_rcf = log10(rms_w(R_ref, W_targ) / max(rms_w(R_ref, W_flank), 1e-30));
eval_nf = @(A) struct('E1', core.score_e1(A, R_ref, iz_w, ix_w), ...
    'E_amp', abs(log10(rms_w(A, W_targ)/max(rms_w(A, W_flank),1e-30)) - ref_rcf));

vc_m05 = core.make_visco_vel(v_mig, 0.5*Q_true, 36.0, fref, P2.npml, 'comp', 1.0);
[Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_m05, v_mig, 36.0, P2));
U_m05 = core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src);
t1b = struct('RAW_R0', eval_nf(R_r0), 'WE_Q_Adj', eval_nf(R_adj), ...
             'WE_Q_DispOnly', eval_nf(R_disp), 'WE_QRTM_Unreg', eval_nf(R_comp), ...
             'm05_f36_finite', all(isfinite(U_m05(:))), 'm05_f36_max_amp', max(abs(U_m05(lin2,:)),[],'all'));
fprintf('  [NF m=1] R0=%.4f(Ea=%.3f) | Adj=%.4f(Ea=%.3f) | Disp=%.4f(Ea=%.3f) | Unreg=%.4f(Ea=%.3f) | m05_fin=%d\n', ...
    t1b.RAW_R0.E1, t1b.RAW_R0.E_amp, t1b.WE_Q_Adj.E1, t1b.WE_Q_Adj.E_amp, ...
    t1b.WE_Q_DispOnly.E1, t1b.WE_Q_DispOnly.E_amp, t1b.WE_QRTM_Unreg.E1, t1b.WE_QRTM_Unreg.E_amp, t1b.m05_f36_finite);
out.test1b_we_qrtm_physics = t1b;

%% ========================================================================
%  TEST 1C: Volve 10m Real Velocity Field Str vs Bent_v1 vs Bent_v2 Audit
%  ========================================================================
fprintf('\n=== WP1-v2 Test 1C: Volve 10m Field Geometry Audit (Str vs Bent_v1 vs Bent_v2) ===\n');
Pf = fld_setup();
cfg_f = core.default_cfg('field_obc');
z_f = Pf.z(Pf.in{1}); x_f = Pf.x(Pf.in{2});
[Zfi, Xfi] = ndgrid(z_f, x_f); [Zif, Xif] = ndgrid(Pf.in{1}, Pf.in{2});
w5  = core.load_well(fullfile(Pf.cache, 'well_F-5.bin'),  z_f, x_f);
w14 = core.load_well(fullfile(Pf.cache, 'well_F-14.bin'), z_f, x_f);

% Use cached Volve factored F_T if already built by WP4 geom, else compute now & share!
scratch_dir = 'D:\tmp_uqrtm_xmir_qrtm_v2_20261126';
if ~isfolder(scratch_dir), mkdir(scratch_dir); end
ft_cache = fullfile(scratch_dir, 'volve10m_FT_factored.mat');
if isfile(ft_cache)
    S_ft = load(ft_cache, 'F_Tf'); F_Tf = S_ft.F_Tf; clear S_ft
else
    t_eik = tic; s_f = 1.0 ./ Pf.vmig;
    F_Tf = zeros(Pf.nz, Pf.nx, Pf.nshot, 'single');
    for k = 1:Pf.nshot
        F_Tf(:,:,k) = single(core.eikonal_factored(s_f, Pf.dx, Pf.src_iz(k), Pf.src_ix(k), 6));
    end
    fprintf('  Volve 10m 124-shot factored eikonal F_T computed in %.1fs\n', toc(t_eik));
    save(ft_cache, 'F_Tf', '-v7.3');
end

S1 = load(fullfile(Pf.cache, 'state1.mat'), 'I');
R0_f = core.prep_image(double(sum(S1.I, 2)), Pf.nzi, Pf.nxi, z_f, Pf.dx, cfg_f.bg_sigma_m, cfg_f.z_mute_m);
clear S1
[phi_f, c_st_f] = core.blind_dip(R0_f, Pf.dx, cfg_f.dip_sigma_m, cfg_f.dip_cap_deg);
TF = load(fullfile(Pf.cache, 'tfields.mat'), 'F');
rx = Pf.x(Pf.rec_ix);
xr_lo = arrayfun(@(s) min(rx(Pf.shot_of == s)), 1:Pf.nshot);
xr_hi = arrayfun(@(s) max(rx(Pf.shot_of == s)), 1:Pf.nshot);

[w_str, TS_str, xm_str] = core.build_dsa_str(Xfi(:), Zfi(:), Pf.z(Pf.src_iz), 90.0, Pf.src_x, xr_lo, xr_hi, phi_f(:), TF.F, Zif(:), Xif(:), Pf.nz, Pf.nx, cfg_f);
[w_b1,  TS_b1,  db1]    = core.build_dsa_bent_v1(Pf.vmig, Pf, Pf.z(Pf.src_iz), 90.0, Pf.src_x, xr_lo, xr_hi, phi_f, F_Tf, TF.F, cfg_f);
[w_b2,  TS_b2,  db2]    = core.build_dsa_bent_v2(Pf.vmig, Pf, Pf.z(Pf.src_iz), 90.0, Pf.src_x, xr_lo, xr_hi, phi_f, c_st_f, F_Tf, TF.F, cfg_f);
clear TF F_Tf

res_m = (Zfi(:) >= 2600 & Zfi(:) <= 3200) & (Xfi(:) >= -2500 & Xfi(:) <= 1500);
ovb_m = (Zfi(:) >= 1600 & Zfi(:) <= 2400) & (Xfi(:) >= -2500 & Xfi(:) <= 1500);
idx_f5  = sub2ind([Pf.nzi Pf.nxi], w5.iz(:),  w5.ix(:));
idx_f14 = sub2ind([Pf.nzi Pf.nxi], w14.iz(:), w14.ix(:));
f5u = idx_f5(w5.zw < 2820); f5l = idx_f5(w5.zw >= 2820);

res_mat = repmat(res_m, 1, Pf.nshot);
act2 = res_mat & ((w_str > 0.1) | (w_b2 > 0.1)) & (~db2.turned);
dx_mir = abs(double(db2.xmir(act2)) - double(xm_str(act2)));
steep_m = res_m & (abs(rad2deg(phi_f(:))) >= 5.0);
steep_act = repmat(steep_m, 1, Pf.nshot) & ((w_str > 0.1) | (w_b2 > 0.1)) & (~db2.turned);
dx_steep = abs(double(db2.xmir(steep_act)) - double(xm_str(steep_act)));

t1c = struct( ...
    'res_med_dxmir_m', median(dx_mir), 'res_p90_dxmir_m', prctile(dx_mir, 90), ...
    'res_steep5_med_dxmir_m', median(dx_steep), 'res_steep5_p90_dxmir_m', prctile(dx_steep, 90), ...
    'res_gate_flip_pct', mean((w_str(res_mat)>0.5) ~= (w_b2(res_mat)>0.5)) * 100, ...
    'fold_ovb_str_v1_v2', [median(sum(double(w_str(ovb_m,:)),2)), median(sum(double(w_b1(ovb_m,:)),2)), median(sum(double(w_b2(ovb_m,:)),2))], ...
    'fold_f5_upper_str_v1_v2', [median(sum(double(w_str(f5u,:)),2)), median(sum(double(w_b1(f5u,:)),2)), median(sum(double(w_b2(f5u,:)),2))], ...
    'fold_f5_lower_str_v1_v2', [median(sum(double(w_str(f5l,:)),2)), median(sum(double(w_b1(f5l,:)),2)), median(sum(double(w_b2(f5l,:)),2))], ...
    'fold_f14_str_v1_v2', [median(sum(double(w_str(idx_f14,:)),2)), median(sum(double(w_b1(idx_f14,:)),2)), median(sum(double(w_b2(idx_f14,:)),2))]);
fprintf('  Volve Res |xmir_v2 - xmir_str|: med=%.1fm p90=%.1fm (dip>=5: med=%.1fm p90=%.1fm) | flip=%.1f%%\n', ...
    t1c.res_med_dxmir_m, t1c.res_p90_dxmir_m, t1c.res_steep5_med_dxmir_m, t1c.res_steep5_p90_dxmir_m, t1c.res_gate_flip_pct);
fprintf('  Volve Fold (Str / Bent_v1 / Bent_v2): Ovb=%.1f/%.1f/%.1f | F5_up=%.1f/%.1f/%.1f | F5_lo=%.1f/%.1f/%.1f | F14=%.1f/%.1f/%.1f\n', ...
    t1c.fold_ovb_str_v1_v2, t1c.fold_f5_upper_str_v1_v2, t1c.fold_f5_lower_str_v1_v2, t1c.fold_f14_str_v1_v2);
out.test1c_volve_xmir_audit = t1c;

% Also save Volve Str/v1/v2 geometry for immediate reuse by WP4!
save(fullfile(scratch_dir, 'volve25_v2_geom.mat'), 'w_str', 'TS_str', 'w_b1', 'TS_b1', 'w_b2', 'TS_b2', 't1c', '-v7.3');

fn = fullfile(res_dir, 'wp1_physics_verify_v2.json');
fid = fopen(fn, 'w'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s\n', fn);
end

function s = ternary(cond, a, b)
if cond, s = a; else, s = b; end
end
