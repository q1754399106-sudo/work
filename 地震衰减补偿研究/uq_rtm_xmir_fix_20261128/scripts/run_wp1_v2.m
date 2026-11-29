function run_wp1_v2()
% WP1 (Round-2 Pre-Registered): Physics & Numerical Unit Verification Suite
%   Test 1A: Exact analytical circular-arc Snell ray test in v(z) = 1500 + 0.8*z (Str vs Bent)
%   Test 1B: Exact noise-free Viscoacoustic Wave-Equation Q-RTM recovery & m=0.5 (Q_min=7) C-PML stability
%   Test 1C: Strong-Gradient Chalk-Inversion Volve-Twin (S6) Geometry & Fold-Kill Audit:
%            Direct comparison of v1 (inc_max=55 deg) vs v2 (surf_max=40 deg + inc_max=72 deg)

maxNumCompThreads(16);
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'deps'));
addpath(here);
res_dir = fullfile(root, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end

core = uq_rtm_xmir_qrtm_v2_core();
out  = struct();

%% ========================================================================
%  TEST 1A: Exact Analytical Circular-Arc Snell Ray Test in v(z) = 1500 + 0.8*z
%  ========================================================================
fprintf('=== Test 1A: Exact Circular-Arc Snell Ray Verification (v(z) = 1500 + 0.8*z) ===\n');
P.dx = 10.0; P.npml = 18; P.nzi = 200; P.nxi = 300;
P.nz = P.nzi + 2*P.npml; P.nx = P.nxi + 2*P.npml;
P.z = ((1:P.nz)' - P.npml - 1) * P.dx;
P.x = ((1:P.nx)  - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
v0 = 1500.0; g = 0.8;
[Zfull, ~] = ndgrid(P.z, P.x);
v_lin = v0 + g * max(Zfull, 0.0);
s_lin = 1.0 ./ v_lin;

z_src = 0.0; iz_src = P.npml + 1;
ix_src = P.npml + 101; xs_val = P.x(ix_src);
F_T  = eikonal_fs(s_lin, P.dx, iz_src, ix_src);
F_ts = zeros(P.nz, P.nx, 1, 'single');

z_in = P.z(P.in{1}); x_in = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
[Zi_f, Xi_f] = ndgrid(P.in{1}, P.in{2});
eval_mask = (Zin >= 500 & Zin <= 1800) & (Xin - xs_val >= 200 & Xin - xs_val <= 1400);

zc = -v0 / g;
dx_m = Xin - xs_val;
xc_arc = 0.5 * (xs_val + Xin) + (Zin ./ max(2 * dx_m, 1e-6)) .* (Zin - 2*zc);
th_s_exact = atan2(Zin - zc, xc_arc - Xin);

cfg_t = core.default_cfg('synth_10m');
dips_deg = [-20, -10, 0, 10, 20];
t1a = struct();
for id = 1:numel(dips_deg)
    phi_d = dips_deg(id);
    phi_2d = deg2rad(phi_d) * ones(P.nzi, P.nxi);

    th_r_exact = th_s_exact + 2 * phi_2d;
    v_loc = v0 + g * Zin;
    px_ex = sin(th_r_exact) ./ v_loc;
    sin_surf = px_ex * v0;
    valid_ex = eval_mask & (abs(th_r_exact) < deg2rad(80)) & (abs(sin_surf) < 0.98) & (abs(px_ex) > 1e-9);
    th_surf_ex = asin(min(max(sin_surf, -1), 1));
    xmir_exact = Xin + (cos(th_surf_ex) - cos(th_r_exact)) ./ (g * max(abs(px_ex), 1e-12)) .* sign(px_ex);
    zero_px = abs(px_ex) <= 1e-9;
    xmir_exact(zero_px) = Xin(zero_px);

    [~, ~, xm_str, ths_str] = core.build_dsa_str(Xin(:), Zin(:), z_src, z_src, xs_val, ...
        -1e5, 1e5, phi_2d(:), F_ts, Zi_f(:), Xi_f(:), P.nz, P.nx, cfg_t);
    xm_str  = reshape(double(xm_str),  P.nzi, P.nxi);
    ths_str = reshape(double(ths_str), P.nzi, P.nxi);

    % Test exact ray tracer kinematics (raw phi_2d, no soft shrinkage so analytical dip matches!)
    [~, ~, d_bent] = core.build_dsa_bent_v1(v_lin, P, z_src, z_src, xs_val, ...
        -1e5, 1e5, phi_2d, F_T, F_ts, cfg_t);
    xm_bent  = reshape(double(d_bent.xmir),     P.nzi, P.nxi);
    ths_bent = reshape(double(d_bent.th_s_deg), P.nzi, P.nxi);

    err_str  = abs(xm_str(valid_ex)  - xmir_exact(valid_ex));
    err_bent = abs(xm_bent(valid_ex) - xmir_exact(valid_ex));
    err_ths_str  = abs(ths_str(valid_ex)  - rad2deg(th_s_exact(valid_ex)));
    err_ths_bent = abs(ths_bent(valid_ex) - rad2deg(th_s_exact(valid_ex)));
    red_pct = (1 - median(err_bent) / max(median(err_str), 1e-9)) * 100;

    fprintf('  dip=%+3d deg (N=%5d): th_s err Str=%.2f vs Bent=%.2f deg | xmir med Str=%6.1fm vs Bent=%5.1fm | red=%.1f%%\n', ...
        phi_d, nnz(valid_ex), median(err_ths_str), median(err_ths_bent), median(err_str), median(err_bent), red_pct);

    if phi_d < 0, key = sprintf('dip_m%d', abs(phi_d)); else, key = sprintf('dip_p%d', abs(phi_d)); end
    t1a.(key) = struct('dip_deg', phi_d, 'n_pts', nnz(valid_ex), ...
        'th_s_med_err_str_deg', median(err_ths_str), 'th_s_med_err_bent_deg', median(err_ths_bent), ...
        'xmir_med_err_str_m', median(err_str), 'xmir_p90_err_str_m', prctile(err_str, 90), ...
        'xmir_med_err_bent_m', median(err_bent), 'xmir_p90_err_bent_m', prctile(err_bent, 90), ...
        'error_reduction_pct', red_pct);
end
out.test1a_analytical_ray = t1a;

%% ========================================================================
%  TEST 1B: Exact Noise-Free Viscoacoustic Wave-Equation Q-RTM Verification
%  ========================================================================
fprintf('\n=== Test 1B: Noise-Free True Viscoacoustic Wave-Equation Q-RTM Physics Proof ===\n');
[P2, v_true, v_mig, Q_true, ~, ~, W_targ, W_flank] = build_synth_model_v2('S1_Chimney_Base', core);
ns = numel(P2.ixs); nr = numel(P2.ixr); N = P2.nz * P2.nx;
[Zi2, Xi2] = ndgrid(P2.in{1}, P2.in{2}); lin2 = sub2ind([P2.nz P2.nx], Zi2(:), Xi2(:)); nin2 = numel(lin2);
isrc2 = sub2ind([P2.nz P2.nx], P2.izs*ones(1,ns), P2.ixs);
irec2 = sub2ind([P2.nz P2.nx], P2.izs*ones(1,nr), P2.ixr);
z_in2 = P2.z(P2.in{1}); x_in2 = P2.x(P2.in{2});

freqs = 6.0:2.0:36.0; nf = numel(freqs); fref = 25.0; fpeak = 22.0;
I_ref = zeros(nin2, 1); I_r0 = zeros(nin2, 1);
I_adj = zeros(nin2, 1); I_disp = zeros(nin2, 1); I_comp = zeros(nin2, 1);
max_comp_ratio = zeros(1, nf);
for jf = 1:nf
    f = freqs(jf); w = 2*pi*f;
    W_src = (f/fpeak)^2 * exp(-(f/fpeak)^2);
    b_src = zeros(N, ns); b_src(sub2ind([N ns], isrc2, 1:ns)) = -W_src / P2.dx^2;

    [Lm,Um,Pm,Qm,Rm] = lu(core.helm_op_visco(v_mig, v_mig, f, P2));
    U_bg = core.solve_helm_shot(Lm,Um,Pm,Qm,Rm, b_src); D_bg = U_bg(irec2,:); Us_m = conj(U_bg(lin2,:))*w^2; clear U_bg
    [Le,Ue,Pe,Qe,Re] = lu(core.helm_op_visco(v_true, v_true, f, P2));
    U_el = core.solve_helm_shot(Le,Ue,Pe,Qe,Re, b_src); D_el = U_el(irec2,:) - D_bg; clear U_el Le Ue Pe Qe Re
    vc_att_true = core.make_visco_vel(v_true, Q_true, f, fref, P2.npml, 'att', 1.0);
    [Lv,Uv,Pv,Qv,Rv] = lu(core.helm_op_visco(vc_att_true, v_true, f, P2));
    U_vi = core.solve_helm_shot(Lv,Uv,Pv,Qv,Rv, b_src); D_vi = U_vi(irec2,:) - D_bg; clear U_vi Lv Uv Pv Qv Rv

    b_el = zeros(N, ns); b_el(irec2,:) = D_el; V_el = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_el, P2.dx);
    b_vi = zeros(N, ns); b_vi(irec2,:) = D_vi; V_r0 = core.solve_helm_adj(Lm,Um,Pm,Qm,Rm, b_vi, P2.dx);
    clear Lm Um Pm Qm Rm
    I_ref = I_ref + real(sum(Us_m .* V_el(lin2,:), 2));
    I_r0  = I_r0  + real(sum(Us_m .* V_r0(lin2,:), 2)); clear V_el V_r0

    vc_att = core.make_visco_vel(v_mig, Q_true, f, fref, P2.npml, 'att', 1.0);
    [La,Ua,Pa,Qa,Ra] = lu(core.helm_op_visco(vc_att, v_mig, f, P2));
    Us_a = conj(core.solve_helm_shot(La,Ua,Pa,Qa,Ra, b_src)); Us_a = Us_a(lin2,:)*w^2;
    V_a  = core.solve_helm_adj(La,Ua,Pa,Qa,Ra, b_vi, P2.dx); clear La Ua Pa Qa Ra
    I_adj = I_adj + real(sum(Us_a .* V_a(lin2,:), 2)); clear Us_a V_a

    vc_disp = core.make_visco_vel(v_mig, Q_true, f, fref, P2.npml, 'disp', 0.0);
    [Ld,Ud,Pd,Qd,Rd] = lu(core.helm_op_visco(vc_disp, v_mig, f, P2));
    Us_d = conj(core.solve_helm_shot(Ld,Ud,Pd,Qd,Rd, b_src)); Us_d = Us_d(lin2,:)*w^2;
    V_d  = core.solve_helm_adj(Ld,Ud,Pd,Qd,Rd, b_vi, P2.dx); clear Ld Ud Pd Qd Rd
    I_disp = I_disp + real(sum(Us_d .* V_d(lin2,:), 2)); clear Us_d V_d

    vc_comp = core.make_visco_vel(v_mig, Q_true, f, fref, P2.npml, 'comp', 1.0);
    [Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_comp, v_mig, f, P2));
    Us_c = core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src);
    max_comp_ratio(jf) = max(abs(Us_c(lin2,:)), [], 'all') / max(abs(Us_m(:)/w^2), [], 'all');
    Us_c = conj(Us_c(lin2,:))*w^2;
    V_c  = core.solve_helm_adj(Lc,Uc,Pc,Qc,Rc, b_vi, P2.dx); clear Lc Uc Pc Qc Rc
    I_comp = I_comp + real(sum(Us_c .* V_c(lin2,:), 2)); clear Us_c V_c
end

iz_w = find(z_in2>=560 & z_in2<=950); ix_w = find(x_in2>=180 & x_in2<=1420);
rms_w = @(A, W) sqrt(mean(A(z_in2>=W{2}(1)&z_in2<=W{2}(2), x_in2>=W{1}(1)&x_in2<=W{1}(2)).^2, 'all'));
R_ref  = core.prep_image(I_ref,  P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_r0   = core.prep_image(I_r0,   P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_adj  = core.prep_image(I_adj,  P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_disp = core.prep_image(I_disp, P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
R_comp = core.prep_image(I_comp, P2.nzi, P2.nxi, z_in2, P2.dx, 50, 160);
ref_rcf = log10(rms_w(R_ref, W_targ) / max(rms_w(R_ref, W_flank), 1e-30));

eval_nf = @(A) struct('E1', core.score_e1(A, R_ref, iz_w, ix_w), ...
    'E_amp', abs(log10(rms_w(A, W_targ)/max(rms_w(A, W_flank),1e-30)) - ref_rcf), ...
    'rel_L2_scaled', norm(A(iz_w,ix_w)/norm(A(iz_w,ix_w),'fro') - R_ref(iz_w,ix_w)/norm(R_ref(iz_w,ix_w),'fro'), 'fro'));

t1b = struct('RAW_R0', eval_nf(R_r0), 'WE_Q_Adj', eval_nf(R_adj), ...
             'WE_Q_DispOnly', eval_nf(R_disp), 'WE_QRTM_Unreg', eval_nf(R_comp), ...
             'max_comp_wave_ratio_f36', max_comp_ratio(end));
vc_m05 = core.make_visco_vel(v_mig, 0.5*Q_true, 36.0, fref, P2.npml, 'comp', 1.0);
[Lc,Uc,Pc,Qc,Rc] = lu(core.helm_op_visco(vc_m05, v_mig, 36.0, P2));
U_m05 = core.solve_helm_shot(Lc,Uc,Pc,Qc,Rc, b_src);
t1b.m05_f36_finite  = all(isfinite(U_m05(:)));
t1b.m05_f36_max_amp = max(abs(U_m05(lin2,:)), [], 'all');
fprintf('  [NF m=1] RAW_R0=%.4f (Eamp=%.4f) | WE_QRTM_Unreg=%.4f (Eamp=%.4f) | m0.5@36Hz finite=%d\n', ...
    t1b.RAW_R0.E1, t1b.RAW_R0.E_amp, t1b.WE_QRTM_Unreg.E1, t1b.WE_QRTM_Unreg.E_amp, t1b.m05_f36_finite);
out.test1b_we_qrtm_physics = t1b;

%% ========================================================================
%  TEST 1C: Volve-Twin Strong-Gradient Chalk-Cap Angle-Cap & Fold-Kill Audit
%  ========================================================================
fprintf('\n=== Test 1C: Volve-Twin (S6) Strong-Gradient Angle-Cap & Fold-Kill Audit (v1 inc55 vs v2 surf40+inc72) ===\n');
[P6, ~, v_mig6, ~, Q_mig6] = build_synth_model_v2('S6_VolveTwin_ChalkGrad', core);
cfg6 = core.default_cfg('synth_volve_twin');
ns6 = numel(P6.ixs);
[Zi6, Xi6] = ndgrid(P6.in{1}, P6.in{2});
z6 = P6.z(P6.in{1}); x6 = P6.x(P6.in{2}); [Z6, X6] = ndgrid(z6, x6);
xs6 = P6.x(P6.ixs); xr6 = P6.x(P6.ixr);
xr_lo6 = repmat(min(xr6), 1, ns6); xr_hi6 = repmat(max(xr6), 1, ns6);
s6 = 1.0 ./ v_mig6; eps_q = 0.5;
F_T6 = zeros(P6.nz, P6.nx, ns6, 'single'); F_ts6 = F_T6;
for k = 1:ns6
    F_T6(:,:,k)  = single(eikonal_fs(s6, P6.dx, P6.izs, P6.ixs(k)));
    F_ts6(:,:,k) = single((eikonal_fs(s6.*(1+eps_q./Q_mig6), P6.dx, P6.izs, P6.ixs(k)) - ...
                           eikonal_fs(s6.*(1-eps_q./Q_mig6), P6.dx, P6.izs, P6.ixs(k))) / (2*eps_q));
end
phi_ref6 = deg2rad(-8.5) * ones(P6.nzi, P6.nxi);
c_ref6   = 0.85 * ones(P6.nzi, P6.nxi);

[w_str6, ~, xm_str6, ths_str6] = core.build_dsa_str(X6(:), Z6(:), P6.z(P6.izs), P6.z(P6.izs), xs6, xr_lo6, xr_hi6, phi_ref6(:), F_ts6, Zi6(:), Xi6(:), P6.nz, P6.nx, cfg6);
cfg6_v1 = cfg6; cfg6_v1.inc_max_v1_override = true;
[w_v1_6, ~, db_v1_6] = core.build_dsa_bent_v1(v_mig6, P6, P6.z(P6.izs), P6.z(P6.izs), xs6, xr_lo6, xr_hi6, phi_ref6, F_T6, F_ts6, cfg6_v1);
[w_v2_6, ~, db_v2_6] = core.build_dsa_bent_v2(v_mig6, P6, P6.z(P6.izs), P6.z(P6.izs), xs6, xr_lo6, xr_hi6, phi_ref6, c_ref6, F_T6, F_ts6, cfg6);

res6 = (Z6(:) >= 600 & Z6(:) <= 900) & (X6(:) >= 250 & X6(:) <= 1350);
res6_mat = repmat(res6, 1, ns6);
act6 = res6_mat & ((w_str6 > 0.1) | (w_v2_6 > 0.1)) & (~db_v2_6.turned);
fold_str6 = median(sum(double(w_str6(res6, :)), 2));
fold_v1_6 = median(sum(double(w_v1_6(res6, :)), 2));
fold_v2_6 = median(sum(double(w_v2_6(res6, :)), 2));
t1c = struct( ...
    'vmig_top_m_s', median(v_mig6(P6.npml+4, P6.in{2})), ...
    'vmig_res_m_s', median(v_mig6(P6.in{1}(z6>=600 & z6<=900), P6.in{2}), 'all'), ...
    'res_med_dxmir_m', median(abs(double(db_v2_6.xmir(act6)) - double(xm_str6(act6)))), ...
    'res_p90_dxmir_m', prctile(abs(double(db_v2_6.xmir(act6)) - double(xm_str6(act6))), 90), ...
    'res_p90_ths_str_deg', prctile(abs(double(ths_str6(act6))), 90), ...
    'res_p90_ths_eik_deg', prctile(abs(double(db_v2_6.th_s_deg(act6))), 90), ...
    'res_p90_thr_surf_deg', prctile(abs(double(db_v2_6.th_r_surf_deg(act6))), 90), ...
    'res_med_fold_str', fold_str6, ...
    'res_med_fold_v1_inc55', fold_v1_6, ...
    'res_med_fold_v2_surf40_inc72', fold_v2_6, ...
    'fold_recovery_pct', (fold_v2_6 - fold_v1_6) / max(fold_v1_6, 1e-9) * 100.0);
fprintf('  S6 Volve-Twin: v=%.0f->%.0f m/s | p90 |th_s|: Str=%.1f deg vs Eik=%.1f deg (surf=%.1f deg)\n', ...
    t1c.vmig_top_m_s, t1c.vmig_res_m_s, t1c.res_p90_ths_str_deg, t1c.res_p90_ths_eik_deg, t1c.res_p90_thr_surf_deg);
fprintf('  S6 Volve-Twin Fold: Str=%.1f | v1(inc55)=%.1f | v2(surf40+inc72)=%.1f (recovery %+.1f%%)\n', ...
    t1c.res_med_fold_str, t1c.res_med_fold_v1_inc55, t1c.res_med_fold_v2_surf40_inc72, t1c.fold_recovery_pct);
out.test1c_volvetwin_anglecap_audit = t1c;

fn = fullfile(res_dir, 'wp1_physics_verify_v2.json');
fid = fopen(fn, 'w'); fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('\nSaved %s\n', fn);
end
