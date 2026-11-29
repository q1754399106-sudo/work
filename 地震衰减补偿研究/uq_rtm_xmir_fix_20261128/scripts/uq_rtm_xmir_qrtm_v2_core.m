function core = uq_rtm_xmir_qrtm_v2_core()
% UQ_RTM_XMIR_QRTM_V2_CORE
% Round-2 Pre-Registered Upgrade fixing 2026-11-26/27 diagnosed boundaries:
%   1) Strong-Gradient Angle Cap Fix (fixes X7 Volve F-5 fold collapse):
%      - Anti-aliasing aperture gating driven by conserved surface emergence angle
%        (th_s_surf, th_r_surf) rather than tight local refracted angle.
%      - Local reflector incidence cap relaxed from 55 deg -> 72 deg (field_obc)
%        and 75 deg (synth_10m), eliminating false muting of refracted deep rays.
%   2) Dip-Uncertainty-Aware Soft-DSA-Bent (fixes X3 crossing-dip boundary):
%      - Continuous soft-dip shrinkage phi_soft = phi_eff * phi_eff^2/(phi_eff^2 + phi0^2)
%        with phi0 = 8 deg (eliminates binary SA/DSA switching).
%      - Geometric specular emergence tolerance delta_xmir derived from structure-tensor
%        coherence ambiguity delta_phi = (1 - c_st)^2 * phi_cap: tight specular muting
%        where c_st -> 1, graceful aperture widening where opposing dips cross (c_st low).
%   3) Zero-Free-Parameter Finite-Fold Debiased Empirical Bayes Noise Estimator (est_eb_v2):
%      - Analytically removes 1/N_eff finite-fold signal leakage from B=300 shot-flip power,
%        then applies James-Stein empirical Bayes shrinkage between B=1 and debiased B=300.
%   4) Exact Viscoacoustic Wave-Equation Q-RTM operators (Kjartansson/Kolsky interior,
%      strictly real lossless C-PML) preserved unchanged for fair head-to-head benchmarking.

core.default_cfg          = @default_cfg;
core.blind_dip            = @blind_dip;
core.soft_dip_shrinkage   = @soft_dip_shrinkage;
core.build_dsa_str        = @build_dsa_str;
core.build_dsa_bent_v1    = @build_dsa_bent_v1;
core.build_dsa_bent_v2    = @build_dsa_bent_v2;
core.trace_upward_rk2     = @trace_upward_rk2;
core.make_visco_vel       = @make_visco_vel;
core.helm_op_visco        = @helm_op_visco;
core.solve_helm_shot      = @solve_helm_shot;
core.solve_helm_adj       = @solve_helm_adj;
core.make_block_signs     = @make_block_signs;
core.band_inv_snr         = @band_inv_snr;
core.band_inv_snr_eb_v2   = @band_inv_snr_eb_v2;
core.true_inv_snr         = @true_inv_snr;
core.fit_psae             = @fit_psae;
core.tab_idx              = @tab_idx;
core.prep_image           = @prep_image;
core.steep_smile_frac     = @steep_smile_frac;
core.res_band             = @res_band;
core.bp_z                 = @bp_z;
core.load_well            = @load_well;
core.well_tie_full        = @well_tie_full;
core.cos_taper            = @cos_taper;
core.smooth2d             = @smooth2d;
core.highpass_kz          = @highpass_kz;
core.score_e1             = @score_e1;
core.cc                   = @cc;
end

function cfg = default_cfg(preset)
if nargin < 1, preset = 'synth_10m'; end
cfg = struct();
cfg.B              = 300;
cfg.sig            = 0.447;
cfg.gamma          = 1.0;
cfg.fref           = 25.0;
cfg.dip_cap_deg    = 35.0;
cfg.soft_phi0_deg  = 8.0;       % continuous soft-dip shrinkage pivot (deg)
cfg.snr_band_hz    = 5.0;
cfg.snr_cap        = 1e3;
cfg.w_floor        = 1e-4;
cfg.flip_seed      = 20261128;
cfg.xmir_unc_cap_m = 600.0;     % upper bound on coherence-driven emergence tolerance (m)
switch preset
    case 'field_obc'
        cfg.anchor_mode   = 'psae';
        cfg.bg_sigma_m    = 40.0;
        cfg.z_mute_m      = 150.0;
        cfg.dip_sigma_m   = 60.0;
        cfg.arr_taper_m   = [-150.0, 250.0];
        cfg.theta_max_deg = 50.0;      % legacy straight-ray gate
        cfg.theta_tap_deg = 10.0;
        cfg.surf_max_deg  = 40.0;      % primary Nyquist anti-aliasing cap at surface
        cfg.inc_max_deg   = 72.0;      % FIXED (was 55.0): allows refracted deep rays in strong v(z)
        cfg.inc_max_v1    = 55.0;      % preserved for direct v1-vs-v2 ablation
        cfg.snr_box_m     = 400.0;
        cfg.anc_z_m       = [1000.0, 1600.0];
        cfg.anc_x_m       = [-2500.0, 1500.0];
        cfg.res_z_m       = [2600.0, 3200.0];
        cfg.res_x_m       = [-2500.0, 1500.0];
        cfg.ovb_z_m       = [1600.0, 2400.0];
    case 'synth_10m'
        cfg.anchor_mode   = 'none';
        cfg.bg_sigma_m    = 50.0;
        cfg.z_mute_m      = 160.0;
        cfg.dip_sigma_m   = 40.0;
        cfg.arr_taper_m   = [-80.0, 120.0];
        cfg.theta_max_deg = 75.0;
        cfg.theta_tap_deg = 10.0;
        cfg.surf_max_deg  = 70.0;
        cfg.inc_max_deg   = 75.0;
        cfg.inc_max_v1    = 55.0;
        cfg.snr_box_m     = 160.0;
        cfg.anc_z_m       = [190.0, 320.0];
        cfg.anc_x_m       = [240.0, 1360.0];
        cfg.res_z_m       = [560.0, 950.0];
        cfg.res_x_m       = [180.0, 1420.0];
    case 'synth_volve_twin'
        cfg.anchor_mode   = 'none';
        cfg.bg_sigma_m    = 50.0;
        cfg.z_mute_m      = 160.0;
        cfg.dip_sigma_m   = 40.0;
        cfg.arr_taper_m   = [-80.0, 120.0];
        cfg.theta_max_deg = 50.0;      % matches field_obc legacy straight-ray cap
        cfg.theta_tap_deg = 10.0;
        cfg.surf_max_deg  = 40.0;      % matches field_obc surface emergence cap
        cfg.inc_max_deg   = 72.0;      % FIXED local cap (vs v1 55.0 deg)
        cfg.inc_max_v1    = 55.0;      % legacy v1 bug cap for exact ablation
        cfg.snr_box_m     = 160.0;
        cfg.anc_z_m       = [190.0, 320.0];
        cfg.anc_x_m       = [240.0, 1360.0];
        cfg.res_z_m       = [560.0, 950.0];
        cfg.res_x_m       = [180.0, 1420.0];
    otherwise
        error('Unknown preset: %s', preset);
end
end

function [phi_eff, c_st, phi_raw] = blind_dip(R0_2d, dx, sig_m, cap_deg)
if nargin < 4, cap_deg = 35.0; end
sig_px = max(sig_m / dx, 1.0);
[gx, gz] = gradient(double(R0_2d), dx);
Jxx = smooth2d(gx.^2, sig_px);
Jzz = smooth2d(gz.^2, sig_px);
Jxz = smooth2d(gx.*gz, sig_px);
phi_raw = max(min(-0.5 * atan2(2*Jxz, Jzz - Jxx), deg2rad(cap_deg)), -deg2rad(cap_deg));
c_st    = sqrt((Jzz - Jxx).^2 + 4*Jxz.^2) ./ max(Jzz + Jxx, 1e-30);
phi_eff = c_st .* phi_raw;
end

function phi_soft = soft_dip_shrinkage(phi_eff, phi0_deg)
if nargin < 2, phi0_deg = 8.0; end
p0 = deg2rad(phi0_deg);
phi_soft = phi_eff .* (phi_eff.^2 ./ (phi_eff.^2 + p0^2));
end

function [w_dsa, TS_dsa, xmir_all, th_s_all, th_r_all] = build_dsa_str(xv, zv, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_v, F_ts_full, zi_v, xi_v, nz, nx, cfg)
% Legacy straight-ray homogeneous DSA geometry
nin = numel(xv); ns = numel(xs);
if numel(z_src_vec) == 1, z_src_vec = repmat(z_src_vec, ns, 1); end
[xs_sort, ord] = sort(xs(:));
w_dsa    = zeros(nin, ns, 'single');
TS_dsa   = zeros(nin, ns, 'single');
xmir_all = zeros(nin, ns, 'single');
th_s_all = zeros(nin, ns, 'single');
th_r_all = zeros(nin, ns, 'single');
dz_r     = max(zv(:) - z_rec_val, 10.0);
xv = xv(:); zv = zv(:); phi_v = phi_v(:);
zi_v = zi_v(:); xi_v = xi_v(:);
for k = 1:ns
    dz_s = max(zv - z_src_vec(k), 10.0);
    th_s = atan2(xv - xs(k), dz_s);
    th_r = max(min(th_s + 2*phi_v, deg2rad(78)), -deg2rad(78));
    xmir = xv + dz_r .* tan(th_r);
    d_in = min(xmir - xr_lo(k), xr_hi(k) - xmir);
    t_arr = cos_taper(d_in, cfg.arr_taper_m(1), cfg.arr_taper_m(2));
    t_gs  = cos_taper(cfg.theta_max_deg - abs(rad2deg(th_s)), 0.0, cfg.theta_tap_deg);
    t_gr  = cos_taper(cfg.theta_max_deg - abs(rad2deg(th_r)), 0.0, cfg.theta_tap_deg);
    w_dsa(:, k)    = single(max(t_arr .* t_gs .* t_gr, cfg.w_floor));
    xmir_all(:, k) = single(xmir);
    th_s_all(:, k) = single(rad2deg(th_s));
    th_r_all(:, k) = single(rad2deg(th_r));

    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(nin, 1));
    if ns == 1
        TS_dsa(:, k) = 2.0 * single(F_ts_full(s0));
    else
        q  = interp1(xs_sort, 1:ns, min(max(xmir, xs_sort(1)), xs_sort(end)));
        k0 = min(floor(q), ns - 1); ww = single(q - k0);
        a  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0));
        b  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
        TS_dsa(:, k) = single(F_ts_full(s0)) + (1 - ww).*single(F_ts_full(a)) + ww.*single(F_ts_full(b));
    end
end
end

function [w_bent, TS_bent, diag_info] = build_dsa_bent_v1(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_2d, F_T_full, F_ts_full, cfg)
% Exact reproduction of 2026-11-26 v1 bent-ray DSA (no soft-dip shrinkage,
% no coherence uncertainty widening, uses cfg.inc_max_v1 when requested).
c_ones = ones(size(phi_2d));
cfg_v1 = cfg;
cfg_v1.use_soft_dip   = false;
cfg_v1.use_unc_taper  = false;
if isfield(cfg, 'inc_max_v1_override') && cfg.inc_max_v1_override
    cfg_v1.inc_max_deg = cfg.inc_max_v1;
end
[w_bent, TS_bent, diag_info] = build_dsa_bent_impl(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_2d, c_ones, F_T_full, F_ts_full, cfg_v1);
end

function [w_bent, TS_bent, diag_info] = build_dsa_bent_v2(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_eff, c_st, F_T_full, F_ts_full, cfg)
% Upgraded v2 Soft-DSA-Bent:
%   1) Continuous soft-dip shrinkage phi_soft (pivot cfg.soft_phi0_deg = 8 deg)
%   2) Exact 2D eikonal gradient + RK2 upward ray tracing in heterogeneous s(z,x)
%   3) Anti-aliasing driven by conserved surface emergence angle (cfg.surf_max_deg)
%      with relaxed local incidence cap (cfg.inc_max_deg = 72/75 deg)
%   4) Coherence-driven specular emergence tolerance delta_xmir(c_st):
%      protects intersecting opposing dips (low c_st) from false active-array truncation
%      while preserving tight specular smile suppression where c_st -> 1.
cfg_v2 = cfg;
cfg_v2.use_soft_dip  = true;
cfg_v2.use_unc_taper = true;
[w_bent, TS_bent, diag_info] = build_dsa_bent_impl(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_eff, c_st, F_T_full, F_ts_full, cfg_v2);
end

function [w_bent, TS_bent, diag_info] = build_dsa_bent_impl(v_mig, P, z_src_vec, z_rec_val, xs, xr_lo, xr_hi, phi_eff, c_st, F_T_full, F_ts_full, cfg)
nzi = P.nzi; nxi = P.nxi; nin = nzi * nxi; ns = numel(xs);
nz  = P.nz;  nx  = P.nx;  dx  = P.dx;
if numel(z_src_vec) == 1, z_src_vec = repmat(z_src_vec, ns, 1); end

if cfg.use_soft_dip
    phi_2d = soft_dip_shrinkage(phi_eff, cfg.soft_phi0_deg);
else
    phi_2d = phi_eff;
end

z_in = P.z(P.in{1}); z_in = z_in(:);
x_in = P.x(P.in{2}); x_in = x_in(:)';
[Zin, Xin] = ndgrid(z_in, x_in);
[Zi_full, Xi_full] = ndgrid(P.in{1}, P.in{2});
zi_v = Zi_full(:); xi_v = Xi_full(:);

s_full = 1.0 ./ double(v_mig);
[sx_full, ~] = gradient(s_full, dx);
[~, iz_rec] = min(abs(P.z(:) - z_rec_val));
v_surf_row = double(v_mig(iz_rec, :));
x_full = P.x(:)';
[xs_sort, ord] = sort(xs(:));

w_bent     = zeros(nin, ns, 'single');
TS_bent    = zeros(nin, ns, 'single');
xmir_all   = zeros(nin, ns, 'single');
ths_all    = zeros(nin, ns, 'single');
thr_all    = zeros(nin, ns, 'single');
thrs_all   = zeros(nin, ns, 'single');
turned_all = false(nin, ns);

v_in = double(v_mig(P.in{1}, P.in{2}));
dz_r_2d = max(Zin - z_rec_val, 0.0);

% Dip uncertainty from structure-tensor ambiguity (0 when c_st = 1, grows when opposing dips cross)
delta_phi_2d = ((1.0 - min(max(c_st, 0.0), 1.0)).^2) * deg2rad(cfg.dip_cap_deg);

use_table = (double(nin) * double(ns) > 2.0e6);
if use_table
    sub = 2;
    iz_c = P.in{1}(1:sub:end); if iz_c(end) ~= P.in{1}(end), iz_c(end+1) = P.in{1}(end); end
    ix_c = P.in{2}(1:sub:end); if ix_c(end) ~= P.in{2}(end), ix_c(end+1) = P.in{2}(end); end
    th_grid = deg2rad(-82.5:2.5:82.5); n_th = numel(th_grid);
    nzc = numel(iz_c); nxc = numel(ix_c);
    vc_in = double(v_mig(iz_c, ix_c));
    X_tab  = zeros(nzc, nxc, n_th, 'single');
    PX_tab = zeros(nzc, nxc, n_th, 'single');
    TR_tab = zeros(nzc, nxc, n_th, 'single');
    for it = 1:n_th
        [xm_t, px_t, tr_t] = trace_upward_rk2( ...
            s_full, sx_full, iz_c, ix_c, iz_rec, x_full, dx, repmat(th_grid(it), nzc, nxc), vc_in);
        X_tab(:, :, it)  = single(xm_t);
        PX_tab(:, :, it) = single(px_t);
        TR_tab(:, :, it) = single(tr_t);
    end
    zc_vec = P.z(iz_c); xc_vec = P.x(ix_c);
    dth = th_grid(2) - th_grid(1); th0 = th_grid(1);
    rz_q = min(max(interp1(zc_vec, 1:nzc, z_in, 'linear', 'extrap'), 1), nzc - 1e-6);
    rx_q = min(max(interp1(xc_vec, 1:nxc, x_in, 'linear', 'extrap'), 1), nxc - 1e-6);
    iz0 = floor(rz_q(:)); wz = rz_q(:) - iz0; iz1 = min(iz0 + 1, nzc);
    ix0 = floor(rx_q(:)'); wx = rx_q(:)' - ix0; ix1 = min(ix0 + 1, nxc);
    [IZ0_m, IX0_m] = ndgrid(iz0, ix0); [IZ1_m, IX1_m] = ndgrid(iz1, ix1);
    [WZ_m,  WX_m ] = ndgrid(wz,  wx );
    w00 = single((1 - WZ_m) .* (1 - WX_m)); w10 = single(WZ_m .* (1 - WX_m));
    w01 = single((1 - WZ_m) .* WX_m);       w11 = single(WZ_m .* WX_m);
    b00 = sub2ind([nzc nxc], IZ0_m(:), IX0_m(:));
    b10 = sub2ind([nzc nxc], IZ1_m(:), IX0_m(:));
    b01 = sub2ind([nzc nxc], IZ0_m(:), IX1_m(:));
    b11 = sub2ind([nzc nxc], IZ1_m(:), IX1_m(:));
    stride_th = nzc * nxc;
end

for k = 1:ns
    Tk = double(F_T_full(:, :, k));
    [dTdx_f, dTdz_f] = gradient(Tk, dx);
    gx_T = dTdx_f(P.in{1}, P.in{2});
    gz_T = dTdz_f(P.in{1}, P.in{2});
    th_eik = atan2(gx_T, gz_T);

    dz_s = Zin - z_src_vec(k);
    dx_s = Xin - xs(k);
    r_s  = hypot(dx_s, dz_s);
    th_chord = atan2(dx_s, max(dz_s, 1.0));
    bl = cos_taper(r_s, 2.0*dx, 4.5*dx);
    th_s = bl .* th_eik + (1.0 - bl) .* th_chord;

    th_inc = th_s + phi_2d;
    th_r   = th_s + 2.0 * phi_2d;

    if ~use_table
        [xmir_2d, px_surf_2d, turned_2d] = trace_upward_rk2( ...
            s_full, sx_full, P.in{1}, P.in{2}, iz_rec, x_full, dx, th_r, v_in);
    else
        tr_bad = abs(th_r(:)) >= deg2rad(82.5);
        th_cl  = min(max(th_r(:), th0), th_grid(end) - 1e-6);
        u_th   = (th_cl - th0) / dth + 1.0;
        it0    = min(max(floor(u_th), 1), n_th - 1);
        wt     = single(u_th - it0); owt = single(1.0) - wt;
        off0   = (it0 - 1) * stride_th;
        off1   = it0 * stride_th;
        interp3_fast = @(T) owt .* (w00(:).*T(b00+off0) + w10(:).*T(b10+off0) + w01(:).*T(b01+off0) + w11(:).*T(b11+off0)) + ...
                            wt  .* (w00(:).*T(b00+off1) + w10(:).*T(b10+off1) + w01(:).*T(b01+off1) + w11(:).*T(b11+off1));
        xmir_2d    = reshape(double(interp3_fast(X_tab)),  nzi, nxi);
        px_surf_2d = reshape(double(interp3_fast(PX_tab)), nzi, nxi);
        turned_2d  = reshape(tr_bad | (interp3_fast(TR_tab) > 0.25), nzi, nxi);
    end

    xmir_cl = min(max(xmir_2d, x_full(1)), x_full(end));
    v_at_mir = interp1(x_full, v_surf_row, xmir_cl, 'linear', 'extrap');
    th_r_surf = asin(min(max(px_surf_2d .* v_at_mir, -1.0), 1.0));
    [~, ix_sk] = min(abs(x_full - xs(k)));
    v_at_src = double(v_mig(min(max(round((z_src_vec(k) - P.z(1))/dx) + 1, 1), nz), ix_sk));
    px_s_loc = sin(th_s) ./ v_in;
    th_s_surf = asin(min(max(px_s_loc * v_at_src, -1.0), 1.0));

    % Active-array distance + coherence-driven specular uncertainty tolerance
    d_in = min(xmir_2d - xr_lo(k), xr_hi(k) - xmir_2d);
    if cfg.use_unc_taper
        sec2_cl = min(1.0 ./ max(cos(th_r).^2, 0.25), 4.0);
        dx_unc  = min(2.0 * dz_r_2d .* sec2_cl .* delta_phi_2d, cfg.xmir_unc_cap_m);
        d_in    = d_in + dx_unc;
    end
    d_in(turned_2d) = -1e6;

    t_arr   = cos_taper(d_in, cfg.arr_taper_m(1), cfg.arr_taper_m(2));
    t_inc   = cos_taper(cfg.inc_max_deg - abs(rad2deg(th_inc)), 0.0, cfg.theta_tap_deg);
    t_up    = cos_taper(84.0 - abs(rad2deg(th_r)), 0.0, 8.0);
    t_s_srf = cos_taper(cfg.surf_max_deg - abs(rad2deg(th_s_surf)), 0.0, cfg.theta_tap_deg);
    t_r_srf = cos_taper(cfg.surf_max_deg - abs(rad2deg(th_r_surf)), 0.0, cfg.theta_tap_deg);

    wk = max(t_arr .* t_inc .* t_up .* t_s_srf .* t_r_srf, cfg.w_floor);
    w_bent(:, k)    = single(wk(:));
    xmir_all(:, k)  = single(xmir_2d(:));
    ths_all(:, k)   = single(rad2deg(th_s(:)));
    thr_all(:, k)   = single(rad2deg(th_r(:)));
    thrs_all(:, k)  = single(rad2deg(th_r_surf(:)));
    turned_all(:,k) = turned_2d(:);

    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(nin, 1));
    if ns == 1
        TS_bent(:, k) = 2.0 * single(F_ts_full(s0));
    else
        xm_v = xmir_2d(:);
        xm_v(turned_2d(:)) = xs(k);
        q  = interp1(xs_sort, 1:ns, min(max(xm_v, xs_sort(1)), xs_sort(end)));
        k0 = min(floor(q), ns - 1); ww = single(q - k0);
        a  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0));
        b  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
        TS_bent(:, k) = single(F_ts_full(s0)) + (1 - ww).*single(F_ts_full(a)) + ww.*single(F_ts_full(b));
    end
end

diag_info = struct('xmir', xmir_all, 'th_s_deg', ths_all, 'th_r_deg', thr_all, ...
                   'th_r_surf_deg', thrs_all, 'turned', turned_all);
end

function [xmir_2d, px_surf_2d, turned_2d] = trace_upward_rk2(s_full, sx_full, iz_in, ix_in, iz_rec, x_full, dx, th_r_2d, v_in)
nzi = numel(iz_in); nxi = numel(ix_in);
x0_full = x_full(1); nx_full = numel(x_full);
inv_dx  = 1.0 / dx;

x_init  = repmat(x_full(ix_in), nzi, 1);
px_init = sin(th_r_2d) ./ v_in;
bad0    = abs(th_r_2d) >= deg2rad(85.0);

x_cur   = x_init;
px_cur  = px_init;
trn_cur = bad0;
cos_min = cosd(86.5);
iz_bot  = iz_in(end);

for iz_f = iz_bot:-1:(iz_rec + 1)
    r_start = find(iz_in >= iz_f, 1, 'first');
    if isempty(r_start), continue; end
    rows = r_start:nzi;

    xc  = x_cur(rows, :);
    pxc = px_cur(rows, :);
    tr  = trn_cur(rows, :);

    s_r0  = s_full(iz_f, :);
    sx_r0 = sx_full(iz_f, :);
    s_rm  = 0.5 * (s_full(iz_f, :) + s_full(iz_f - 1, :));
    sx_rm = 0.5 * (sx_full(iz_f, :) + sx_full(iz_f - 1, :));

    u1  = min(max((xc - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    i1  = floor(u1); w1 = u1 - i1;
    s1  = s_r0(i1)  .* (1.0 - w1) + s_r0(i1 + 1)  .* w1;
    sx1 = sx_r0(i1) .* (1.0 - w1) + sx_r0(i1 + 1) .* w1;

    pz2_1 = s1.^2 - pxc.^2;
    tr = tr | (pz2_1 <= (s1 * cos_min).^2);
    pz1 = sqrt(max(pz2_1, (s1 * cos_min).^2));

    x_mid  = xc  + (0.5 * dx) * (pxc ./ pz1);
    px_mid = pxc + (0.5 * dx) * ((s1 .* sx1) ./ pz1);

    u2  = min(max((x_mid - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    i2  = floor(u2); w2 = u2 - i2;
    s2  = s_rm(i2)  .* (1.0 - w2) + s_rm(i2 + 1)  .* w2;
    sx2 = sx_rm(i2) .* (1.0 - w2) + sx_rm(i2 + 1) .* w2;

    pz2_2 = s2.^2 - px_mid.^2;
    tr = tr | (pz2_2 <= (s2 * cos_min).^2);
    pz2 = sqrt(max(pz2_2, (s2 * cos_min).^2));

    xn  = xc  + dx * (px_mid ./ pz2);
    pxn = pxc + dx * ((s2 .* sx2) ./ pz2);

    xn(tr)  = xc(tr);
    pxn(tr) = pxc(tr);

    x_cur(rows, :)   = xn;
    px_cur(rows, :)  = pxn;
    trn_cur(rows, :) = tr;
end

above = (iz_in <= iz_rec);
if any(above)
    x_cur(above, :)   = x_init(above, :);
    px_cur(above, :)  = px_init(above, :);
    trn_cur(above, :) = false;
end

xmir_2d    = x_cur;
px_surf_2d = px_cur;
turned_2d  = trn_cur;
end

function vc = make_visco_vel(v_real, Q_est, f, fref, npml, mode, w_amp)
if nargin < 7 || isempty(w_amp), w_amp = 1.0; end
[nz, nx] = size(v_real);
in_mask = false(nz, nx);
in_mask((npml+1):(nz-npml), (npml+1):(nx-npml)) = true;

invQ = zeros(nz, nx);
finQ = isfinite(Q_est) & (Q_est > 0);
invQ(finQ) = 1.0 ./ double(Q_est(finQ));

ds_disp = -(invQ / pi) * log(max(f, 1e-6) / fref);
re_fac  = min(max(1.0 + ds_disp, 0.5), 2.0);

ds_att = (0.5 * w_amp) * invQ;
ds_att(~in_mask) = 0.0;

switch mode
    case 'acoustic'
        vc = double(v_real);
    case 'disp'
        vc = double(v_real) ./ re_fac;
    case 'att'
        vc = double(v_real) ./ (re_fac - 1i * ds_att);
    case 'comp'
        vc = double(v_real) ./ (re_fac + 1i * ds_att);
    otherwise
        error('Unknown viscoacoustic mode: %s', mode);
end
end

function A = helm_op_visco(vc, v_real, f, P)
[nz, nx] = size(vc); h = P.dx; w = 2*pi*f; np = P.npml; L = np*h;
s0 = 3.0 * max(double(v_real(:))) * log(1e4) / (2.0 * L);
Az = lap1_visco(nz, np, h, w, s0, L);
Bx = lap1_visco(nx, np, h, w, s0, L);
A  = kron(speye(nx), Az) + kron(Bx, speye(nz)) + spdiags((w ./ vc(:)).^2, 0, nz*nx, nz*nx);
end

function D = lap1_visco(n, np, h, w, s0, L)
d = @(y) min(max(max(np+1-y, y-(n-np)), 0), np) * h;
s = @(y) 1.0 - 1i * s0 * (d(y)/L).^2 / w;
i = (1:n)'; si = s(i); sp = s(i+0.5); sm = s(i-0.5);
pml = d(i)>0 | d(i-1)>0 | d(i+1)>0 | d(i-2)>0 | d(i+2)>0;
c_m = 1.0 ./ (si .* sm) / h^2;
c_p = 1.0 ./ (si .* sp) / h^2;
c_0 = -(c_m + c_p);
e = ones(n, 1);
q = [-e/12, 4*e/3, -5*e/2, 4*e/3, -e/12] / h^2;
B = zeros(n, 5);
B(pml, 2) = c_m(pml); B(pml, 3) = c_0(pml); B(pml, 4) = c_p(pml);
B(~pml, :) = q(~pml, :);
r = []; c = []; vals = []; off = -2:2;
for k = 1:5
    j = i + off(k); ok = j >= 1 & j <= n & B(:, k) ~= 0;
    r = [r; i(ok)]; c = [c; j(ok)]; vals = [vals; B(ok, k)]; %#ok<AGROW>
end
D = sparse(r, c, vals, n, n);
end

function U = solve_helm_shot(L, Uf, Pp, Qq, R, b)
U = Qq * (Uf \ (L \ (Pp * (R \ b))));
end

function V = solve_helm_adj(L, Uf, Pp, Qq, R, b, dx)
V = -(R \ (Pp' * (L' \ (Uf' \ (Qq' * b))))) / dx^2;
end

function [EPS_tr, shot_sgn] = make_block_signs(shot_of, rec_ix, ns, B, flip_seed)
ntrace = numel(shot_of);
if B == 1
    rng(flip_seed, 'twister');
    EPS_tr = single(2*(rand(ntrace, 1) > 0.5) - 1);
    shot_sgn = [];
elseif B >= 300
    rng(flip_seed + B, 'twister');
    shot_sgn = single(2*(rand(ns, 1) > 0.5) - 1);
    EPS_tr = shot_sgn(shot_of(:));
else
    nper = accumarray(shot_of(:), 1, [ns 1]);
    nb = ceil(max(nper) / B);
    rng(flip_seed + B, 'twister');
    s = single(2*(rand(nb, ns) > 0.5) - 1);
    blk = zeros(ntrace, 1);
    for k = 1:ns
        t = find(shot_of == k);
        [~, o] = sort(rec_ix(t));
        r = zeros(numel(t), 1); r(o) = 1:numel(t);
        blk(t) = ceil(r / B);
    end
    EPS_tr = s(sub2ind([nb ns], blk, shot_of(:)));
    shot_sgn = [];
end
end

function iv = band_inv_snr(I_mat, If_mat, freqs, nzi, nxi, dx, band_hz, box_m, cap)
if nargin < 9, cap = 1e3; end
[nin, nf] = size(I_mat);
bw = max(1, round(box_m / dx));
iv = zeros(nin, nf, 'single');
for j = 1:nf
    bnd = abs(freqs - freqs(j)) <= band_hz + 1e-9;
    s_tot = sum(double(I_mat(:, bnd)), 2);
    s_flp = sum(double(If_mat(:, bnd)), 2);
    p  = box_pow(s_tot, nzi, nxi, bw);
    pf = box_pow(s_flp, nzi, nxi, bw);
    iv(:, j) = single(min(pf ./ max(p - pf, realmin('single')), cap));
end
end

function [iv_eb, w_eb_med] = band_inv_snr_eb_v2(I_mat, If1_mat, If3_mat, n_eff_vec, freqs, nzi, nxi, dx, band_hz, box_m, cap)
% Zero-free-parameter Empirical Bayes noise estimator with exact finite-fold
% (1/N_eff) signal-leakage debiasing on B=300 shot-level polarity flipping.
%   E[P_f3] = P_noise + (1/N_eff) * P_sig,  E[P_tot] = P_sig + P_noise
%   => P_noise_deb = (P_f3 - P_tot / N_eff) / (1 - 1/N_eff)
%   => James-Stein shrinkage in log-power space between P_f1 and P_noise_deb.
if nargin < 11, cap = 1e3; end
[nin, nf] = size(I_mat);
bw = max(1, round(box_m / dx));
neff = max(double(n_eff_vec(:)), 2.5);
neff_sm = reshape(movmean(movmean(reshape(neff, nzi, nxi), bw, 1), bw, 2), nin, 1);
neff_sm = max(neff_sm, 2.5);
inv_neff = 1.0 ./ neff_sm;
sig2_stat = 2.0 ./ max(neff_sm - 1.0, 1.0);

iv_eb = zeros(nin, nf, 'single');
w_eb_all = zeros(nf, 1);
for j = 1:nf
    bnd = abs(freqs - freqs(j)) <= band_hz + 1e-9;
    p   = box_pow(sum(double(I_mat(:, bnd)), 2), nzi, nxi, bw);
    pf1 = box_pow(sum(double(If1_mat(:, bnd)), 2), nzi, nxi, bw);
    pf3 = box_pow(sum(double(If3_mat(:, bnd)), 2), nzi, nxi, bw);

    % Exact finite-fold signal-leakage debiasing of B=300 noise power
    pn_deb = (pf3 - inv_neff .* p) ./ max(1.0 - inv_neff, 0.25);
    pn_deb = max(pn_deb, pf1);

    % Empirical Bayes James-Stein shrinkage toward B=1 when excess over B=1 <= sampling noise
    delta = log(max(pn_deb, 1e-30) ./ max(pf1, 1e-30));
    w_eb  = max(delta.^2 - sig2_stat, 0.0) ./ (delta.^2 + 1e-12);
    w_eb_all(j) = median(w_eb);

    pn_eb = exp((1.0 - w_eb) .* log(max(pf1, 1e-30)) + w_eb .* log(max(pn_deb, 1e-30)));
    ps_eb = max(p - pn_eb, realmin('single'));
    iv_eb(:, j) = single(min(pn_eb ./ ps_eb, cap));
end
w_eb_med = median(w_eb_all);
end

function iv = true_inv_snr(Is_mat, In_mat, freqs, nzi, nxi, dx, band_hz, box_m, cap)
if nargin < 9, cap = 1e3; end
[nin, nf] = size(Is_mat);
bw = max(1, round(box_m / dx));
iv = zeros(nin, nf, 'single');
for j = 1:nf
    bnd = abs(freqs - freqs(j)) <= band_hz + 1e-9;
    ps = box_pow(sum(double(Is_mat(:, bnd)), 2), nzi, nxi, bw);
    pn = box_pow(sum(double(In_mat(:, bnd)), 2), nzi, nxi, bw);
    iv(:, j) = single(min(pn ./ max(ps, realmin('single')), cap));
end
end

function y = box_pow(v, nzi, nxi, bw)
y = reshape(v, nzi, nxi).^2;
y = movmean(movmean(y, bw, 1), bw, 2);
y = y(:);
end

function [W_eq, beta_anc, eff_tstar_ms] = fit_psae(freqs, S_anc, f_fit_range, f_mid)
fm = (freqs >= f_fit_range(1)) & (freqs <= f_fit_range(2));
p = polyfit(freqs(fm), log(max(S_anc(fm), 1e-30)), 1);
beta_anc = p(1);
eff_tstar_ms = -beta_anc / pi * 1e3;
W_eq = exp(-beta_anc * (freqs - f_mid));
end

function [idx, ww] = tab_idx(ts_m, dxg, ntab_m2)
u = ts_m / dxg;
i0 = min(max(floor(u), 0), ntab_m2);
ww = u - i0;
idx = int32(i0) + 1;
end

function y = prep_image(v, nzi, nxi, z_in, dx, bg_sigma_m, z_mute_m)
y = reshape(double(v), nzi, nxi);
s = bg_sigma_m / dx;
m = ceil(3 * s);
h = exp(-0.5 * ((-m:m) / s).^2); h = h / sum(h);
yp = [repmat(y(1,:), m, 1); y; repmat(y(end,:), m, 1)];
y = y - conv2(h', 1, yp, 'valid');
y(z_in < z_mute_m, :) = 0;
end

function fr = steep_smile_frac(A_mid, dx, deg_cut, k_lo_cyckm, k_hi_cyckm)
if nargin < 3, deg_cut = 25.0; end
if nargin < 4, k_lo_cyckm = 3.0; end
if nargin < 5, k_hi_cyckm = 25.0; end
[nz, nx] = size(A_mid);
win = hann_win(nz) * hann_win(nx)';
F2 = abs(fftshift(fft2(A_mid .* win))).^2;
kz = ((-floor(nz/2)):(ceil(nz/2)-1))' / (nz * dx);
kx = ((-floor(nx/2)):(ceil(nx/2)-1))  / (nx * dx);
[KZ, KX] = ndgrid(kz, kx);
k_mag = sqrt(KX.^2 + KZ.^2);
in_band = (k_mag >= k_lo_cyckm / 1000) & (k_mag <= k_hi_cyckm / 1000);
steep = in_band & (abs(KX) > tand(deg_cut) * max(abs(KZ), 1e-9));
fr = sum(F2(steep), 'all') / max(sum(F2(in_band), 'all'), 1e-30);
end

function [bw10, cen] = res_band(A_res, dx, nfft)
if nargin < 3, nfft = 256; end
kz = (0:nfft/2) / (nfft * dx) * 1000;
s = mean(abs(fft(A_res .* hann_win(size(A_res, 1)), nfft, 1)), 2);
s = s(1:nfft/2+1)';
[mx, i] = max(s); t = mx * 10^(-10/20);
l = find(s(1:i) < t, 1, 'last'); if isempty(l), l = 1; end
h = i - 1 + find(s(i:end) < t, 1); if isempty(h), h = numel(s); end
bw10 = [kz(l), kz(h)];
cen = sum(kz .* (s.^2)) / max(sum(s.^2), 1e-30);
end

function w = hann_win(n)
if n <= 1
    w = ones(n, 1);
else
    w = 0.5 * (1.0 - cos(2.0 * pi * (0:(n-1))' / (n - 1)));
end
end

function y = bp_z(r, dz, lo, hi)
n = 2^nextpow2(4 * numel(r));
R = fft(r, n);
k = abs([0:n/2, -n/2+1:-1]') / (n * dz) * 1000;
y = real(ifft(R .* (k >= lo & k <= hi)));
y = y(1:numel(r));
end

function w = load_well(fn, z, x)
fid = fopen(fn); a = fread(fid, Inf, 'single'); fclose(fid);
a = reshape(a, 4, [])';
w.zw = double(a(:, 1)); w.sw = double(a(:, 2)); w.rw = double(a(:, 4));
w.dzw = median(diff(w.zw));
[~, w.iz] = min(abs(z(:) - w.zw'), [], 1);
w.ix = arrayfun(@(xv) find(abs(x - xv) == min(abs(x - xv)), 1), w.sw);
end

function [best_cc, best_lag_m, zero_cc, tr_b] = well_tie_full(A, w, rb, dx_grid, lo, hi, half_avg_m, max_lag_m)
if nargin < 7, half_avg_m = 20.0; end
if nargin < 8, max_lag_m  = 30.0; end
na = round(half_avg_m / dx_grid);
nw = numel(w.zw); tr = zeros(nw, 1);
for i = 1:nw
    tr(i) = mean(A(w.iz(i), max(w.ix(i) - na, 1):min(w.ix(i) + na, size(A, 2))));
end
tr_b = bp_z(tr, w.dzw, lo, hi);
zero_cc = cc(tr_b, rb);
ns_ = round(max_lag_m / w.dzw);
best_cc = -Inf; best_lag_m = 0;
for L = -ns_:ns_
    c = cc(circshift(tr_b, L), rb);
    if c > best_cc
        best_cc = c;
        best_lag_m = L * w.dzw;
    end
end
end

function t = cos_taper(x, x0, x1)
u = min(max((x - x0) / max(x1 - x0, 1e-12), 0), 1);
t = 0.5 - 0.5 * cos(pi * u);
end

function B = smooth2d(A, sig)
r = max(1, ceil(3 * sig));
g = exp(-0.5 * ((-r:r) / sig).^2); g = g / sum(g);
Ap = [repmat(A(1,:), r, 1); A; repmat(A(end,:), r, 1)];
B1 = conv2(g', 1, Ap, 'valid');
B1p = [repmat(B1(:,1), 1, r), B1, repmat(B1(:,end), 1, r)];
B = conv2(1, g, B1p, 'valid');
end

function yh = highpass_kz(y, dx, kz_cut)
n = 2^nextpow2(2 * size(y, 1));
Y = fft(y, n, 1);
kz = abs([0:n/2, -n/2+1:-1]') / (n * dx) * 1000;
g = 0.5 - 0.5 * cos(pi * min(max((kz - (kz_cut - 2)) / 4, 0), 1));
yh = real(ifft(Y .* g, n, 1));
yh = yh(1:size(y, 1), :);
end

function s = score_e1(a, r, iz, ix)
rr = r(iz, ix);
c0 = cc(a(iz, ix), rr);
cl = c0;
nz = size(a, 1);
for L = [-2 -1 1 2]
    cl = max(cl, cc(a(min(max(iz + L, 1), nz), ix), rr));
end
s = 0.5 * (c0 + cl);
end

function c = cc(a, b)
a = a(:) - mean(a(:));
b = b(:) - mean(b(:));
c = (a' * b) / max(sqrt((a' * a) * (b' * b)), 1e-30);
end
