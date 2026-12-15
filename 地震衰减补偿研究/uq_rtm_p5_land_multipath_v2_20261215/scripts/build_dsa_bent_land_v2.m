function [w_bent, TS_bent, diag_info, ray_tab_out] = build_dsa_bent_land_v2(v_mig, P, z_src_vec, z_surf_full, xs, xr_lo, xr_hi, phi_2d, c_st_2d, F_T_full, F_ts_full, cfg, land_opt, ray_tab_in)
% P5 Gate-0 v2 Onshore Land Bent-Ray DSA Operator (ZERO edits to frozen P2 or P5 v1).
%
% Key v2 fixes grounded in Gate-0 v1 P5_G0_3 findings:
%   1. Exact 42-step bisection topographic intersection in `trace_upward_rk2_terrain_v2`:
%      Eliminates v1's 0.330 m Newton grazing-ray overshoot on L302's 258.4 m steep cliff.
%      Guaranteed <= 2^-42 * dx (~2e-12 m) elevation stop error for ALL angles up to +/-85 deg.
%   2. Reusable precomputed ray table `ray_tab_in` / `ray_tab_out`:
%      Upward ray trajectories depend only on (v_mig, z_surf) and NOT on inc_max_deg, giving
%      bit-identical results across inc_max_deg ablations at ~5x faster runtime.
%   3. Physically Snell-calibrated land subsurface cap default `inc_max_deg = 60.0 deg`
%      (vs marine 85 deg turning-wave default and overly tight 50 deg that clipped L301 target n_eff).

if nargin < 13 || isempty(land_opt), land_opt = struct(); end
if nargin < 14, ray_tab_in = []; end
if ~isfield(land_opt, 'inc_max_deg'),      land_opt.inc_max_deg      = 60.0; end
if ~isfield(land_opt, 'surf_max_deg'),     land_opt.surf_max_deg     = cfg.surf_max_deg; end
if ~isfield(land_opt, 'use_true_terrain'), land_opt.use_true_terrain = true; end
if ~isfield(land_opt, 'z_rec_flat_m'),     land_opt.z_rec_flat_m     = double(median(z_surf_full(P.in{2}))); end
if ~isfield(land_opt, 'force_table'),      land_opt.force_table      = []; end
if ~isfield(land_opt, 'bisect_iters'),     land_opt.bisect_iters     = 42; end

[nz, nx] = size(v_mig);
ns  = numel(xs);
dx  = P.dx;
nzi = P.nzi; nxi = P.nxi; nin = nzi * nxi;
x_full = P.x(:)';
z_full = P.z(:);
z_in   = P.z(P.in{1})';
x_in   = P.x(P.in{2});
[Zin, Xin] = ndgrid(z_in, x_in);
[Zi,  Xi ] = ndgrid(P.in{1}, P.in{2});
zi_v = Zi(:); xi_v = Xi(:);

z_surf_row = double(z_surf_full(:)');
if isscalar(z_src_vec), z_src_vec = repmat(double(z_src_vec), 1, ns); else, z_src_vec = double(z_src_vec(:)'); end
if isscalar(xr_lo), xr_lo = repmat(double(xr_lo), 1, ns); else, xr_lo = double(xr_lo(:)'); end
if isscalar(xr_hi), xr_hi = repmat(double(xr_hi), 1, ns); else, xr_hi = double(xr_hi(:)'); end

s_full = 1.0 ./ double(v_mig);
[sx_full, ~] = gradient(s_full, dx);
v_in = double(v_mig(P.in{1}, P.in{2}));

iz_rec_flat = min(max(round((land_opt.z_rec_flat_m - P.z(1)) / dx) + 1, 1), nz);
if land_opt.use_true_terrain
    iz_surf_col = min(max(round((z_surf_row - P.z(1)) / dx) + 1, 1), nz);
    v_surf_row = arrayfun(@(j) double(v_mig(iz_surf_col(j), j)), 1:nx);
else
    v_surf_row = double(v_mig(iz_rec_flat, :));
end

[xs_sort, ord] = sort(double(xs(:)'));
ord = ord(:);
w_bent  = zeros(nin, ns, 'single');
TS_bent = zeros(nin, ns, 'single');

want_diag = (nargout >= 3);
if want_diag
    xmir_all   = zeros(nin, ns, 'single');
    zstop_all  = zeros(nin, ns, 'single');
    turned_all = false(nin, ns);
    thi_all    = zeros(nin, ns, 'single');
    max_terr_err_m = 0.0;
end

use_cone = isfield(cfg, 'dip_cone_deg') && (cfg.dip_cone_deg > 0.0);
if use_cone
    cap_r = deg2rad(cfg.dip_cap_deg);
    dphi  = (1.0 - double(c_st_2d)) * deg2rad(cfg.dip_cone_deg);
    phi_branches = {phi_2d, min(phi_2d + dphi, cap_r), max(phi_2d - dphi, -cap_r)};
else
    phi_branches = {phi_2d};
end
n_br = numel(phi_branches);

if isempty(land_opt.force_table)
    use_table = (double(nin) * double(ns) > 2.0e6);
else
    use_table = logical(land_opt.force_table);
end

ray_tab_out = [];
if use_table
    if ~isempty(ray_tab_in) && (ray_tab_in.use_true_terrain == land_opt.use_true_terrain)
        rt = ray_tab_in;
    else
        sub = 2;
        iz_c = P.in{1}(1:sub:end); if iz_c(end) ~= P.in{1}(end), iz_c(end+1) = P.in{1}(end); end
        ix_c = P.in{2}(1:sub:end); if ix_c(end) ~= P.in{2}(end), ix_c(end+1) = P.in{2}(end); end
        th_grid = deg2rad(-82.5:2.5:82.5); n_th = numel(th_grid);
        nzc = numel(iz_c); nxc = numel(ix_c);
        vc_in = double(v_mig(iz_c, ix_c));
        VX_tab  = zeros(nzc, nxc, n_th, 'single');
        VPX_tab = zeros(nzc, nxc, n_th, 'single');
        V_tab   = zeros(nzc, nxc, n_th, 'single');
        tab_terr_err = 0.0;
        for it = 1:n_th
            if land_opt.use_true_terrain
                [xm_t, zs_t, px_t, tr_t, sb_t, ar_t] = trace_upward_rk2_terrain_v2( ...
                    s_full, sx_full, iz_c, ix_c, z_full, x_full, z_surf_row, dx, repmat(th_grid(it), nzc, nxc), vc_in, land_opt.bisect_iters);
                % Only non-turned rays that actually reached the surface inside the domain
                chk = (~tr_t) & sb_t & ar_t & (xm_t >= x_full(1) + 0.5*dx) & (xm_t <= x_full(end) - 0.5*dx);
                if any(chk(:))
                    et = max(abs(zs_t(chk) - interp1(x_full, z_surf_row, xm_t(chk), 'linear', 'extrap')));
                    if et > tab_terr_err, tab_terr_err = et; end
                end
            else
                [xm_t, px_t, tr_t] = trace_upward_rk2_flat_v2( ...
                    s_full, sx_full, iz_c, ix_c, iz_rec_flat, x_full, dx, repmat(th_grid(it), nzc, nxc), vc_in);
            end
            val_t = single(~tr_t);
            V_tab(:, :, it)   = val_t;
            VX_tab(:, :, it)  = val_t .* single(xm_t);
            VPX_tab(:, :, it) = val_t .* single(px_t);
        end
        zc_vec = P.z(iz_c); xc_vec = P.x(ix_c);
        dth = th_grid(2) - th_grid(1); th0 = th_grid(1);
        rz_q = min(max(interp1(zc_vec, 1:nzc, z_in, 'linear', 'extrap'), 1), nzc - 1e-6);
        rx_q = min(max(interp1(xc_vec, 1:nxc, x_in, 'linear', 'extrap'), 1), nxc - 1e-6);
        iz0 = floor(rz_q(:)); wz = rz_q(:) - iz0; iz1 = min(iz0 + 1, nzc);
        ix0 = floor(rx_q(:)'); wx = rx_q(:)' - ix0; ix1 = min(ix0 + 1, nxc);
        [IZ0_m, IX0_m] = ndgrid(iz0, ix0); [IZ1_m, IX1_m] = ndgrid(iz1, ix1);
        [WZ_m,  WX_m ] = ndgrid(wz,  wx );
        rt = struct( ...
            'use_true_terrain', land_opt.use_true_terrain, ...
            'th_grid', th_grid, 'n_th', n_th, 'dth', dth, 'th0', th0, ...
            'V_tab', V_tab, 'VX_tab', VX_tab, 'VPX_tab', VPX_tab, ...
            'w00', single((1 - WZ_m) .* (1 - WX_m)), 'w10', single(WZ_m .* (1 - WX_m)), ...
            'w01', single((1 - WZ_m) .* WX_m),       'w11', single(WZ_m .* WX_m), ...
            'b00', sub2ind([nzc nxc], IZ0_m(:), IX0_m(:)), ...
            'b10', sub2ind([nzc nxc], IZ1_m(:), IX0_m(:)), ...
            'b01', sub2ind([nzc nxc], IZ0_m(:), IX1_m(:)), ...
            'b11', sub2ind([nzc nxc], IZ1_m(:), IX1_m(:)), ...
            'stride_th', nzc * nxc, ...
            'max_terr_err_m', tab_terr_err);
    end
    ray_tab_out = rt;
    if want_diag && land_opt.use_true_terrain
        max_terr_err_m = rt.max_terr_err_m;
    end
end

surf_tap = cfg.theta_tap_deg;
if isfield(cfg, 'surf_tap_deg'), surf_tap = cfg.surf_tap_deg; end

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
    bl = cos_taper_v2(r_s, 2.0*dx, 4.5*dx);
    th_s = bl .* th_eik + (1.0 - bl) .* th_chord;

    [~, ix_sk] = min(abs(x_full - xs(k)));
    v_at_src = double(v_mig(min(max(round((z_src_vec(k) - P.z(1))/dx) + 1, 1), nz), ix_sk));
    px_s_loc = sin(th_s) ./ v_in;
    th_s_surf = asin(min(max(px_s_loc * v_at_src, -1.0), 1.0));
    t_s_srf = cos_taper_v2(land_opt.surf_max_deg - abs(rad2deg(th_s_surf)), 0.0, surf_tap);

    wk_best     = zeros(nzi, nxi);
    xmir_best   = Xin;
    zstop_best  = repmat(z_full(iz_rec_flat), nzi, nxi);
    turned_best = false(nzi, nxi);
    thi_best    = zeros(nzi, nxi);

    for ib = 1:n_br
        phi_b  = phi_branches{ib};
        th_inc = th_s + phi_b;
        th_r   = th_s + 2.0 * phi_b;

        if ~use_table
            if land_opt.use_true_terrain
                [xmir_b, zstop_b, px_s_b, tr_b, sb_b, ar_b] = trace_upward_rk2_terrain_v2( ...
                    s_full, sx_full, P.in{1}, P.in{2}, z_full, x_full, z_surf_row, dx, th_r, v_in, land_opt.bisect_iters);
                if want_diag
                    chk = (~tr_b) & sb_b & ar_b & (xmir_b >= x_full(1) + 0.5*dx) & (xmir_b <= x_full(end) - 0.5*dx);
                    if any(chk(:))
                        et = max(abs(zstop_b(chk) - interp1(x_full, z_surf_row, xmir_b(chk), 'linear', 'extrap')));
                        if et > max_terr_err_m, max_terr_err_m = et; end
                    end
                end
            else
                [xmir_b, px_s_b, tr_b] = trace_upward_rk2_flat_v2( ...
                    s_full, sx_full, P.in{1}, P.in{2}, iz_rec_flat, x_full, dx, th_r, v_in);
                zstop_b = repmat(z_full(iz_rec_flat), nzi, nxi);
            end
            w_val_b = double(~tr_b);
        else
            tr_ang = abs(th_r(:)) >= deg2rad(82.5);
            th_cl  = min(max(th_r(:), rt.th0), rt.th_grid(end) - 1e-6);
            u_th   = (th_cl - rt.th0) / rt.dth + 1.0;
            it0    = min(max(floor(u_th), 1), rt.n_th - 1);
            wt     = single(u_th - it0); owt = single(1.0) - wt;
            off0   = (it0 - 1) * rt.stride_th;
            off1   = it0 * rt.stride_th;
            i3 = @(T) owt .* (rt.w00(:).*T(rt.b00+off0) + rt.w10(:).*T(rt.b10+off0) + rt.w01(:).*T(rt.b01+off0) + rt.w11(:).*T(rt.b11+off0)) + ...
                      wt  .* (rt.w00(:).*T(rt.b00+off1) + rt.w10(:).*T(rt.b10+off1) + rt.w01(:).*T(rt.b01+off1) + rt.w11(:).*T(rt.b11+off1));
            wv_v   = double(i3(rt.V_tab));
            wv_v(tr_ang) = 0.0;
            inv_wv = 1.0 ./ max(wv_v, 1e-6);
            xmir_b = reshape(double(i3(rt.VX_tab))  .* inv_wv, nzi, nxi);
            px_s_b = reshape(double(i3(rt.VPX_tab)) .* inv_wv, nzi, nxi);
            w_val_b = reshape(wv_v, nzi, nxi);
            tr_b   = (w_val_b < 0.25);
            if land_opt.use_true_terrain
                zstop_b = interp1(x_full, z_surf_row, min(max(xmir_b, x_full(1)), x_full(end)), 'linear', 'extrap');
            else
                zstop_b = repmat(z_full(iz_rec_flat), nzi, nxi);
            end
        end

        xmir_cl  = min(max(xmir_b, x_full(1)), x_full(end));
        v_at_mir = interp1(x_full, v_surf_row, xmir_cl, 'linear', 'extrap');
        th_r_srf = asin(min(max(px_s_b .* v_at_mir, -1.0), 1.0));
        abs_thi_deg = abs(rad2deg(th_inc));

        d_in    = min(xmir_b - xr_lo(k), xr_hi(k) - xmir_b);
        t_val   = cos_taper_v2(w_val_b, 0.25, 0.85);
        t_arr   = cos_taper_v2(d_in, cfg.arr_taper_m(1), cfg.arr_taper_m(2));
        t_inc   = cos_taper_v2(land_opt.inc_max_deg - abs_thi_deg, 0.0, cfg.theta_tap_deg);
        t_up    = cos_taper_v2(84.0 - abs(rad2deg(th_r)), 0.0, 8.0);
        t_r_srf = cos_taper_v2(land_opt.surf_max_deg - abs(rad2deg(th_r_srf)), 0.0, surf_tap);

        wb = t_val .* t_arr .* t_inc .* t_up .* t_s_srf .* t_r_srf;
        if ib == 1
            wk_best = wb; xmir_best = xmir_b; zstop_best = zstop_b; turned_best = tr_b; thi_best = abs_thi_deg;
        else
            better = wb > wk_best;
            wk_best(better)     = wb(better);
            xmir_best(better)   = xmir_b(better);
            zstop_best(better)  = zstop_b(better);
            turned_best(better) = tr_b(better);
            thi_best(better)    = abs_thi_deg(better);
        end
    end

    w_bent(:, k) = single(max(wk_best(:), cfg.w_floor));
    if want_diag
        xmir_all(:, k)   = single(xmir_best(:));
        zstop_all(:, k)  = single(zstop_best(:));
        turned_all(:, k) = turned_best(:);
        thi_all(:, k)    = single(thi_best(:));
    end

    s0 = sub2ind([nz nx ns], zi_v, xi_v, k * ones(nin, 1));
    if ns == 1
        TS_bent(:, k) = 2.0 * single(F_ts_full(s0));
    else
        xm_v = xmir_best(:);
        bad_v = (wk_best(:) <= cfg.w_floor) | ~isfinite(xm_v);
        xm_v(bad_v) = xs(k);
        q  = interp1(xs_sort, 1:ns, min(max(xm_v, xs_sort(1)), xs_sort(end)));
        k0 = min(floor(q), ns - 1); ww = single(q - k0);
        a  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0));
        b  = sub2ind([nz nx ns], zi_v, xi_v, ord(k0 + 1));
        TS_bent(:, k) = single(F_ts_full(s0)) + (1 - ww).*single(F_ts_full(a)) + ww.*single(F_ts_full(b));
    end
end

if want_diag
    diag_info = struct( ...
        'xmir', xmir_all, 'z_stop', zstop_all, 'turned', turned_all, 'th_i_deg', thi_all, ...
        'max_terrain_stop_err_m', max_terr_err_m, ...
        'inc_max_deg', land_opt.inc_max_deg, 'surf_max_deg', land_opt.surf_max_deg, ...
        'use_true_terrain', land_opt.use_true_terrain, 'used_table', use_table);
end
end

%% ========================================================================
%  Exact 42-Step Bisection True-Topography Upward RK2 Tracer (<= 2e-12 m!)
%  ========================================================================
function [xmir_2d, zstop_2d, px_surf_2d, turned_2d, sub_below_2d, arr_cur] = trace_upward_rk2_terrain_v2( ...
    s_full, sx_full, iz_in, ix_in, z_full, x_full, z_surf_row, dx, th_r_2d, v_in, n_bisect)

nzi = numel(iz_in); nxi = numel(ix_in);
x0_full = x_full(1); nx_full = numel(x_full); inv_dx = 1.0 / dx;
z_surf_col = z_surf_row(:);
x_init  = repmat(x_full(ix_in), nzi, 1);
z_init  = repmat(z_full(iz_in), 1, nxi);
z_surf_init = repmat(z_surf_row(ix_in), nzi, 1);
sub_below_2d = (z_init > z_surf_init);

px_init = sin(th_r_2d) ./ v_in;
bad0    = abs(th_r_2d) >= deg2rad(85.0);
x_cur   = x_init;
z_cur   = z_init;
px_cur  = px_init;
trn_cur = bad0;
arr_cur = ~sub_below_2d;

cos_min = cosd(86.5);
iz_bot  = iz_in(end);
z_min_surf = min(z_surf_row);
iz_top_stop = max(1, floor((z_min_surf - z_full(1)) / dx) + 1);

for iz_f = iz_bot:-1:(iz_top_stop + 1)
    r_start = find(iz_in >= iz_f, 1, 'first');
    if isempty(r_start), continue; end
    rows = r_start:nzi;

    xc  = x_cur(rows, :);
    zc  = z_cur(rows, :);
    pxc = px_cur(rows, :);
    tr  = trn_cur(rows, :);
    ar  = arr_cur(rows, :);

    active = (~tr) & (~ar);
    if ~any(active(:)), continue; end

    z_level_cur  = z_full(iz_f);
    z_level_next = z_full(iz_f - 1);

    u_t = min(max((xc - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    it0 = floor(u_t); wt0 = u_t - it0;
    z_terr_c = reshape(z_surf_row(it0), size(xc)) .* (1.0 - wt0) + reshape(z_surf_row(it0 + 1), size(xc)) .* wt0;

    % Guard: any ray starting right on/above terrain stops cleanly at exact terrain z_terr_c
    already_up = active & (z_level_cur <= z_terr_c);
    if any(already_up(:))
        zc(already_up) = z_terr_c(already_up);
        ar(already_up) = true;
    end
    active = (~tr) & (~ar);
    if ~any(active(:))
        z_cur(rows, :) = zc; arr_cur(rows, :) = ar;
        continue;
    end

    s_r0  = s_full(iz_f, :);
    sx_r0 = sx_full(iz_f, :);
    s_rm  = 0.5 * (s_r0 + s_full(iz_f - 1, :));
    sx_rm = 0.5 * (sx_r0 + sx_full(iz_f - 1, :));

    s1  = reshape(s_r0(it0), size(xc))  .* (1.0 - wt0) + reshape(s_r0(it0 + 1), size(xc))  .* wt0;
    sx1 = reshape(sx_r0(it0), size(xc)) .* (1.0 - wt0) + reshape(sx_r0(it0 + 1), size(xc)) .* wt0;
    pz2_1 = s1.^2 - pxc.^2;
    tr = tr | (active & (pz2_1 <= (s1 * cos_min).^2));
    pz1 = sqrt(max(pz2_1, (s1 * cos_min).^2));

    x_mid  = xc  + (0.5 * dx) * (pxc ./ pz1);
    px_mid = pxc + (0.5 * dx) * ((s1 .* sx1) ./ pz1);

    u2 = min(max((x_mid - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    i2 = floor(u2); w2 = u2 - i2;
    s2  = reshape(s_rm(i2), size(xc))  .* (1.0 - w2) + reshape(s_rm(i2 + 1), size(xc))  .* w2;
    sx2 = reshape(sx_rm(i2), size(xc)) .* (1.0 - w2) + reshape(sx_rm(i2 + 1), size(xc)) .* w2;
    pz2_2 = s2.^2 - px_mid.^2;
    tr = tr | (active & (~tr) & (pz2_2 <= (s2 * cos_min).^2));
    pz2 = sqrt(max(pz2_2, (s2 * cos_min).^2));

    xn  = xc  + dx * (px_mid ./ pz2);
    pxn = pxc + dx * ((s2 .* sx2) ./ pz2);
    zn  = repmat(z_level_next, size(xc));

    u_n = min(max((xn - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    in0 = floor(u_n); wn0 = u_n - in0;
    z_terr_n = reshape(z_surf_row(in0), size(xc)) .* (1.0 - wn0) + reshape(z_surf_row(in0 + 1), size(xc)) .* wn0;

    still_act = active & (~tr);
    crossed = still_act & (z_level_next <= z_terr_n);
    if any(crossed(:))
        % Exact guaranteed bisection on f(frac) = (z_level_cur - frac*dx) - z_surf(xc + frac*dx_c)
        % Strictly f(0) > 0 and f(1) <= 0 -> 42 iterations guarantees bracket <= 2^-42 * dx ~ 1.8e-12 m!
        idx_c = find(crossed);
        xc_c  = xc(idx_c);
        dx_c  = xn(idx_c) - xc_c;
        dpx_c = pxn(idx_c) - pxc(idx_c);
        lo = zeros(size(idx_c));
        hi = ones(size(idx_c));
        for it_b = 1:n_bisect
            mid = 0.5 * (lo + hi);
            x_m = xc_c + mid .* dx_c;
            z_m = z_level_cur - mid * dx;
            um  = min(max((x_m - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
            im0 = floor(um); wm0 = um - im0;
            zt_m = z_surf_col(im0) .* (1.0 - wm0) + z_surf_col(im0 + 1) .* wm0;
            above_m = (z_m > zt_m);
            lo(above_m)  = mid(above_m);
            hi(~above_m) = mid(~above_m);
        end
        frac = 0.5 * (lo + hi);
        xn(idx_c)  = xc_c + frac .* dx_c;
        zn(idx_c)  = z_level_cur - frac * dx;
        pxn(idx_c) = pxc(idx_c) + frac .* dpx_c;
        ar(idx_c)  = true;
    end

    freeze = ~still_act;
    xn(freeze)  = xc(freeze);
    zn(freeze)  = zc(freeze);
    pxn(freeze) = pxc(freeze);

    x_cur(rows, :)   = xn;
    z_cur(rows, :)   = zn;
    px_cur(rows, :)  = pxn;
    trn_cur(rows, :) = tr;
    arr_cur(rows, :) = ar;
end

above = ~sub_below_2d;
if any(above(:))
    x_cur(above)   = x_init(above);
    z_cur(above)   = z_init(above);
    px_cur(above)  = px_init(above);
    trn_cur(above) = false;
end
xmir_2d    = x_cur;
zstop_2d   = z_cur;
px_surf_2d = px_cur;
turned_2d  = trn_cur;
end

function [xmir_2d, px_surf_2d, turned_2d] = trace_upward_rk2_flat_v2(s_full, sx_full, iz_in, ix_in, iz_rec, x_full, dx, th_r_2d, v_in)
nzi = numel(iz_in); nxi = numel(ix_in);
x0_full = x_full(1); nx_full = numel(x_full); inv_dx = 1.0 / dx;
x_init  = repmat(x_full(ix_in), nzi, 1);
px_init = sin(th_r_2d) ./ v_in;
bad0    = abs(th_r_2d) >= deg2rad(85.0);
x_cur = x_init; px_cur = px_init; trn_cur = bad0;
cos_min = cosd(86.5);
iz_bot = iz_in(end);

for iz_f = iz_bot:-1:(iz_rec + 1)
    r_start = find(iz_in >= iz_f, 1, 'first');
    if isempty(r_start), continue; end
    rows = r_start:nzi;
    xc = x_cur(rows, :); pxc = px_cur(rows, :); tr = trn_cur(rows, :);
    s_r0 = s_full(iz_f, :); sx_r0 = sx_full(iz_f, :);
    s_rm = 0.5 * (s_full(iz_f, :) + s_full(iz_f - 1, :));
    sx_rm = 0.5 * (sx_full(iz_f, :) + sx_full(iz_f - 1, :));

    u1 = min(max((xc - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    i1 = floor(u1); w1 = u1 - i1;
    s1 = s_r0(i1).*(1.0 - w1) + s_r0(i1 + 1).*w1;
    sx1 = sx_r0(i1).*(1.0 - w1) + sx_r0(i1 + 1).*w1;
    pz2_1 = s1.^2 - pxc.^2;
    tr = tr | (pz2_1 <= (s1 * cos_min).^2);
    pz1 = sqrt(max(pz2_1, (s1 * cos_min).^2));
    x_mid  = xc  + (0.5 * dx) * (pxc ./ pz1);
    px_mid = pxc + (0.5 * dx) * ((s1 .* sx1) ./ pz1);

    u2 = min(max((x_mid - x0_full) * inv_dx + 1.0, 1.0), nx_full - 1.0001);
    i2 = floor(u2); w2 = u2 - i2;
    s2 = s_rm(i2).*(1.0 - w2) + s_rm(i2 + 1).*w2;
    sx2 = sx_rm(i2).*(1.0 - w2) + sx_rm(i2 + 1).*w2;
    pz2_2 = s2.^2 - px_mid.^2;
    tr = tr | (pz2_2 <= (s2 * cos_min).^2);
    pz2 = sqrt(max(pz2_2, (s2 * cos_min).^2));
    xn  = xc  + dx * (px_mid ./ pz2);
    pxn = pxc + dx * ((s2 .* sx2) ./ pz2);

    xn(tr) = xc(tr); pxn(tr) = pxc(tr);
    x_cur(rows, :) = xn; px_cur(rows, :) = pxn; trn_cur(rows, :) = tr;
end

above = (iz_in <= iz_rec);
if any(above)
    x_cur(above, :) = x_init(above, :); px_cur(above, :) = px_init(above, :); trn_cur(above, :) = false;
end
xmir_2d = x_cur; px_surf_2d = px_cur; turned_2d = trn_cur;
end

function t = cos_taper_v2(x, x0, x1)
u = min(max((x - x0) ./ max(x1 - x0, 1e-12), 0.0), 1.0);
t = 0.5 * (1.0 - cos(pi * u));
end
