function [P, v_true, v_mig, Q_true, Q_mig_base, rec_mask, W_targ, W_flank, ms, seed0, snr_db, q_desc, cfg_preset] = build_synth_model_p2(mname, core)
% Unified Pre-Registered Zero-Inverse-Crime Model Builder for RTM P2 (uq_rtm_p2_geophysics_20261207)
%   - S1-S6: identical geometries & discrete 8-level Q_true to P1 so independent 8th-order
%     time-domain 4-SLS GSLS-FD gathers (gsls_fd_S*.mat) reuse bit-identically (and S2/S6 add
%     viscoacoustic-background subtraction verification for M5c).
%   - Marm2_ScalarQ / Marm2_SpatialQErr: official AGL/SEG Marmousi-II (Martin et al., 2006, TLE;
%     CC BY 4.0) central fault/anticline core x in [7000, 11800) m, z in [0, 3000) m at dx=12.5 m
%     (240 x 384 interior + 20 PML = 280 x 424), with two pre-registered low-Q gas chimneys over
%     velocity-correlated background Q_bg quantized to 8 discrete 4-SLS levels (Inf in water).

if startsWith(mname, 'Marm2_')
    S = load('D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2\marmousi2_vp_12p5m_full.mat', 'vp_12p5', 'x_m', 'z_m', 'dx_m');
    xm = (S.x_m >= 7000.0) & (S.x_m < 11800.0);
    vp_in = double(S.vp_12p5(1:240, xm));
    P.dx = double(S.dx_m); % 12.5 m
    P.npml = 20;
    [P.nzi, P.nxi] = size(vp_in); % 240 x 384 (3.0 km x 4.8 km)
    P.nz = P.nzi + 2 * P.npml;
    P.nx = P.nxi + 2 * P.npml;
    P.z = ((1:P.nz)' - P.npml - 1) * P.dx;
    P.x = ((1:P.nx)  - P.npml - 1) * P.dx;
    P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)};
    P.izs = P.npml + 3; % z = 25 m inside 450 m water layer
    % 88 shots at dx_s = 50 m (4 * 12.5 m): 24 Hz water Nyquist angle = 38.7 deg (> surf_max=35 deg!)
    P.ixs = P.npml + (17:4:365);
    P.ixr = P.npml + (1:1:P.nxi);
    ns = numel(P.ixs); nr = numel(P.ixr);
    rec_mask = true(nr, ns);

    % Replicate-pad into PML (no artificial boundary step)
    v_true = [repmat(vp_in(1,:), P.npml, 1); vp_in; repmat(vp_in(end,:), P.npml, 1)];
    v_true = [repmat(v_true(:,1), 1, P.npml), v_true, repmat(v_true(:,end), 1, P.npml)];
    % Smooth migration velocity while keeping water layer (Vp < 1510 m/s) exact
    v_mig = core.smooth2d(v_true, 2.5);
    water = (v_true < 1510.0);
    v_mig(water) = v_true(water);

    [Zfull, Xfull] = ndgrid(P.z, P.x);
    % Velocity-correlated background Q_bg (65..140 in sediments) + 2 pre-registered gas chimneys (Zhu 2014 style)
    Q_bg = min(max(40.0 + 28.0 * (v_mig / 1000.0), 65.0), 140.0);
    invQ = 1.0 ./ Q_bg;
    ch1 = exp(-(((Xfull - 1850.0)/480.0).^2 + ((Zfull - 1180.0)/360.0).^2).^1.5);
    ch2 = exp(-(((Xfull - 3250.0)/420.0).^2 + ((Zfull - 1350.0)/340.0).^2).^1.5);
    invQ = invQ + (1/18.0 - invQ) .* max(ch1, 0.85 * ch2);
    invQ(water) = 0.0;
    q_levs = [18, 23, 30, 40, 55, 75, 105, 140];
    Q_true = inf(P.nz, P.nx);
    sub = find(~water);
    [~, ib] = min(abs(invQ(sub) - (1.0 ./ q_levs)), [], 2);
    Q_true(sub) = q_levs(ib);

    W_targ  = {[1400, 3650], [1600, 2850]}; % beneath twin gas chimneys (deep faulted anticline)
    W_flank = {[450,  1150], [1600, 2850]}; % unattenuated left flank control
    cfg_preset = 'marmousi2';
    snr_db = 4.0;
    if strcmp(mname, 'Marm2_ScalarQ')
        seed0 = 20263101;
        ms = [0.5, 0.7, 1.0, 1.4, 2.0];
        Q_mig_base = Q_true;
        q_desc = 'marmousi2_4sls_gsls_fd_twin_chimney_scalar_m';
    elseif strcmp(mname, 'Marm2_SpatialQErr')
        seed0 = 20263201;
        ms = [0.6, 1.0, 1.4];
        % Non-scalar spatial Q mismatch: lateral shift (+250 m / -200 m), 1.25x broadening, depth flip (1.25 shallow / 0.80 deep)
        invQm = 1.0 ./ Q_bg;
        cm1 = exp(-(((Xfull - 2100.0)/(480.0*1.25)).^2 + ((Zfull - 1180.0)/360.0).^2).^1.5);
        cm2 = exp(-(((Xfull - 3050.0)/(420.0*1.25)).^2 + ((Zfull - 1350.0)/340.0).^2).^1.5);
        invQm = invQm + (1/18.0 - invQm) .* max(cm1, 0.85 * cm2);
        Q_mig_base = inf(P.nz, P.nx);
        Q_mig_base(sub) = 1.0 ./ invQm(sub);
        Q_mig_base(~water & Zfull < 1400.0)  = 1.25 * Q_mig_base(~water & Zfull < 1400.0);
        Q_mig_base(~water & Zfull >= 1400.0) = 0.80 * Q_mig_base(~water & Zfull >= 1400.0);
        q_desc = 'marmousi2_4sls_gsls_fd_nonscalar_shifted_broadened_depthflip';
    else
        error('Unknown Marmousi-II model: %s', mname);
    end
    return;
end

% Standard S1-S6 models (bit-identical geometry & Q_true to P1 for direct 4-SLS GSLS-FD gather reuse)
P.dx = 10.0; P.npml = 18; P.nzi = 100; P.nxi = 160;
P.nz = P.nzi + 2*P.npml; P.nx = P.nxi + 2*P.npml;
P.z = ((1:P.nz)' - P.npml - 1) * P.dx; P.x = ((1:P.nx) - P.npml - 1) * P.dx;
P.in = {P.npml + (1:P.nzi), P.npml + (1:P.nxi)}; P.izs = P.npml + 3;
P.ixs = P.npml + 1 + (8:3:152); P.ixr = P.npml + 1 + (0:1:P.nxi-1);
ns = numel(P.ixs); nr = numel(P.ixr);
[Zfull, Xfull] = ndgrid(P.z, P.x);
xs = P.x(P.ixs); xr = P.x(P.ixr);
rec_mask = true(nr, ns);
ms = [0.5, 0.7, 1.0, 1.4, 2.0];
cfg_preset = 'synth_10m';
quant_q = @(invQ_c, q_levs) quantize_q_field(invQ_c, Zfull, q_levs);

switch mname
    case 'S1_Chimney_Base'
        seed0 = 20262101; snr_db = 3.0; q_desc = '4sls_gsls_fd_scalar_m_chimney_base';
        z1 = 230.0 - 14.0 * exp(-((Xfull - 770.0)/330.0).^2);
        z2 = 625.0 - 36.0 * exp(-((Xfull - 790.0)/300.0).^2) + 0.08*(Xfull - 800.0);
        z3 = 760.0 - 26.0 * exp(-((Xfull - 790.0)/330.0).^2) + 0.06*(Xfull - 800.0);
        z4 = 890.0 - 14.0 * exp(-((Xfull - 800.0)/370.0).^2);
        v_true = 1850.0 * ones(P.nz, P.nx);
        v_true(Zfull>=z1)=2160; v_true(Zfull>=z2)=2580; v_true(Zfull>=z3)=2940; v_true(Zfull>=z4)=3320;
        invQ = (1/90)*ones(P.nz, P.nx); invQ(Zfull < 80) = 0.0;
        invQ = invQ + (1/14 - 1/90)*exp(-(((Xfull - 790)/210).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_true = quant_q(invQ, [14, 17, 21, 27, 35, 47, 65, 90]);
        Q_mig_base = Q_true;
        W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S2_StrongGrad_SteepDip'
        seed0 = 20262201; snr_db = 14.0; q_desc = '4sls_gsls_fd_strong_grad_24deg_dip_asymmetric_cable';
        v_bg = 1550.0 + 2.1 * max(Zfull, 0.0) + 0.35 * (Xfull - 800.0) .* (max(Zfull, 0.0)/1000.0);
        Zg = Zfull;
        hw = (Xfull < 840.0 - (Zfull - 180.0) / tand(62.0)) & (Zfull > 180.0);
        Zg(hw) = Zg(hw) + 35.0;
        z1 = 220.0 - 0.06*(Xfull - 800.0);
        z2 = 640.0 + 0.44*(Xfull - 800.0);
        z3 = 775.0 - 0.36*(Xfull - 800.0);
        z4 = 895.0 + 0.15*(Xfull - 800.0);
        v_true = v_bg;
        v_true(Zg>=z1) = v_true(Zg>=z1) + 220.0;
        v_true(Zg>=z2) = v_true(Zg>=z2) + 340.0;
        v_true(Zg>=z3) = v_true(Zg>=z3) + 320.0;
        v_true(Zg>=z4) = v_true(Zg>=z4) + 300.0;
        v_true = min(max(v_true, 1500.0), 4200.0);
        invQ = (1/85)*ones(P.nz, P.nx); invQ(Zfull < 80) = 0.0;
        invQ = invQ + (1/15 - 1/85)*exp(-(((Xfull - 880)/230).^2 + ((Zfull - 380)/120).^2).^1.5);
        Q_true = quant_q(invQ, [15, 18, 22, 28, 36, 48, 64, 85]);
        Q_mig_base = Q_true;
        for k = 1:ns
            rec_mask(:, k) = (xr(:) >= xs(k) - 120.0) & (xr(:) <= xs(k) + 760.0);
        end
        W_targ = {[700 1120], [560 950]}; W_flank = {[220 540], [560 950]};

    case 'S3_SharpQ_Multipath'
        seed0 = 20262301; snr_db = 3.0; q_desc = '4sls_gsls_fd_sharp_Q12_and_minus22pct_lens_multipath';
        z1 = 220.0 - 10.0 * exp(-((Xfull - 800.0)/350.0).^2);
        z2 = 640.0 - 20.0 * exp(-((Xfull - 800.0)/320.0).^2) + 0.05*(Xfull - 800.0);
        z3 = 770.0 - 15.0 * exp(-((Xfull - 800.0)/340.0).^2) + 0.04*(Xfull - 800.0);
        z4 = 895.0 * ones(P.nz, P.nx);
        v_true = 1900.0 * ones(P.nz, P.nx);
        v_true(Zfull>=z1)=2250; v_true(Zfull>=z2)=2700; v_true(Zfull>=z3)=3050; v_true(Zfull>=z4)=3400;
        lens = exp(-(((Xfull - 800.0)/130.0).^2 + ((Zfull - 410.0)/85.0).^2).^2.0);
        v_true = v_true .* (1.0 - 0.22 * lens);
        invQ = (1/95)*ones(P.nz, P.nx); invQ(Zfull < 80) = 0.0;
        invQ = invQ + (1/12 - 1/95) * lens;
        Q_true = quant_q(invQ, [12, 15, 19, 25, 34, 48, 68, 95]);
        Q_mig_base = Q_true;
        W_targ = {[620 980], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S4_NonScalar_SpatialQ'
        seed0 = 20262401; snr_db = 3.0; q_desc = '4sls_gsls_fd_nonscalar_shifted160m_widened1.35x_shallow1.3_deep0.75';
        ms = [0.6, 1.0, 1.4];
        z1 = 230.0 - 14.0 * exp(-((Xfull - 770.0)/330.0).^2);
        z2 = 625.0 - 36.0 * exp(-((Xfull - 790.0)/300.0).^2) + 0.08*(Xfull - 800.0);
        z3 = 760.0 - 26.0 * exp(-((Xfull - 790.0)/330.0).^2) + 0.06*(Xfull - 800.0);
        z4 = 890.0 - 14.0 * exp(-((Xfull - 800.0)/370.0).^2);
        v_true = 1850.0 * ones(P.nz, P.nx);
        v_true(Zfull>=z1)=2160; v_true(Zfull>=z2)=2580; v_true(Zfull>=z3)=2940; v_true(Zfull>=z4)=3320;
        invQ = (1/90)*ones(P.nz, P.nx); invQ(Zfull < 80) = 0.0;
        invQ = invQ + (1/14 - 1/90)*exp(-(((Xfull - 790)/210).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_true = quant_q(invQ, [14, 17, 21, 27, 35, 47, 65, 90]);
        invQm = (1/90)*ones(P.nz, P.nx); invQm(Zfull < 80) = 0.0;
        invQm = invQm + (1/14 - 1/90)*exp(-(((Xfull - 950)/(210*1.35)).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_mig_base = inf(P.nz, P.nx);
        m_sub = Zfull >= 80;
        Q_mig_base(m_sub) = 1.0 ./ invQm(m_sub);
        Q_mig_base(Zfull >= 80 & Zfull < 480) = 1.30 * Q_mig_base(Zfull >= 80 & Zfull < 480);
        Q_mig_base(Zfull >= 480)              = 0.75 * Q_mig_base(Zfull >= 480);
        W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S5_FD_GSLS_NoInvCrime'
        seed0 = 20262501; snr_db = 3.4; q_desc = '4sls_gsls_fd_dipping_chimney_canonical';
        z1 = 235.0 - 0.06*(Xfull - 800.0);
        z2 = 615.0 + 0.24*(Xfull - 800.0) - 25.0 * exp(-((Xfull - 760.0)/280.0).^2);
        z3 = 755.0 + 0.18*(Xfull - 800.0) - 20.0 * exp(-((Xfull - 780.0)/300.0).^2);
        z4 = 890.0 - 0.12*(Xfull - 800.0);
        v_true = 1820.0 * ones(P.nz, P.nx);
        v_true(Zfull>=z1)=2180.0; v_true(Zfull>=z2)=2620.0; v_true(Zfull>=z3)=3000.0; v_true(Zfull>=z4)=3380.0;
        invQ = (1/85)*ones(P.nz, P.nx); invQ(Zfull < 80) = 0.0;
        invQ = invQ + (1/15 - 1/85)*exp(-(((Xfull - 800)/210).^2 + ((Zfull - 410)/135).^2).^1.5);
        Q_true = quant_q(invQ, [15, 18, 22, 28, 36, 48, 64, 85]);
        Q_mig_base = Q_true;
        W_targ = {[600 1000], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S6_VolveTwin_ChalkGrad'
        seed0 = 20262601; snr_db = 8.0; q_desc = '4sls_gsls_fd_volve_twin_2.4x_grad_chalk_cap_strong_refraction';
        cfg_preset = 'synth_volve_twin';
        v_bg = 1650.0 + 2.35 * max(Zfull, 0.0);
        z_ch_top = 430.0 - 0.08 * (Xfull - 800.0);
        z_ch_bot = 550.0 - 0.10 * (Xfull - 800.0);
        z_res1   = 650.0 - 0.15 * (Xfull - 820.0) - 22.0 * exp(-((Xfull - 820.0)/300.0).^2);
        z_res2   = 770.0 - 0.13 * (Xfull - 820.0) - 18.0 * exp(-((Xfull - 820.0)/320.0).^2);
        z_base   = 895.0 - 0.06 * (Xfull - 800.0);
        v_true = v_bg;
        v_true(Zfull >= z_ch_top & Zfull < z_ch_bot) = v_true(Zfull >= z_ch_top & Zfull < z_ch_bot) + 360.0;
        v_true(Zfull >= z_res1) = v_true(Zfull >= z_res1) + 280.0;
        v_true(Zfull >= z_res2) = v_true(Zfull >= z_res2) + 260.0;
        v_true(Zfull >= z_base) = v_true(Zfull >= z_base) + 240.0;
        v_true = min(max(v_true, 1500.0), 4250.0);
        invQ = (1/90)*ones(P.nz, P.nx); invQ(Zfull < 80) = 0.0;
        invQ = invQ + (1/15 - 1/90)*exp(-(((Xfull - 810)/220).^2 + ((Zfull - 400)/130).^2).^1.5);
        Q_true = quant_q(invQ, [15, 18, 22, 28, 36, 48, 65, 90]);
        Q_mig_base = Q_true;
        W_targ = {[600 1020], [560 950]}; W_flank = {[200 480], [560 950]};

    otherwise
        error('Unknown model: %s', mname);
end
v_mig = core.smooth2d(v_true, 2.5);
end

function Q_out = quantize_q_field(invQ_cont, Zfull, q_levs)
Q_out = inf(size(invQ_cont));
inv_levs = 1.0 ./ q_levs(:)';
sub = find(Zfull >= 80.0);
vals = invQ_cont(sub);
[~, ib] = min(abs(vals(:) - inv_levs), [], 2);
Q_out(sub) = q_levs(ib);
end
