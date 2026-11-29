function [P, v_true, v_mig, Q_true, Q_mig_base, rec_mask, W_targ, W_flank, ms, seed, q_desc, cfg_preset] = build_synth_model_v2(mname, core)
% Shared model builder for Round-2 Pre-Registered Suite (S1-S6)
% Brand-new unseen evaluation seeds: 20261601-20261606 (distinct from 20261501-20261505).
% Includes S6_VolveTwin_ChalkGrad: synthetic strong-gradient (1680 -> 3950 m/s) +
% high-velocity Shetland-Chalk cap inversion + OBC geometry reproducing the exact
% Volve Diag A local-incidence refraction regime (p90 |th_s_eik| > 60 deg vs surf < 30 deg).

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

switch mname
    case 'S1_Chimney_Base'
        seed = 20261601; q_desc = 'scalar_m_chimney_base_newseed';
        z1 = 230.0 - 14.0 * exp(-((Xfull - 770.0)/330.0).^2);
        z2 = 625.0 - 36.0 * exp(-((Xfull - 790.0)/300.0).^2) + 0.08*(Xfull - 800.0);
        z3 = 760.0 - 26.0 * exp(-((Xfull - 790.0)/330.0).^2) + 0.06*(Xfull - 800.0);
        z4 = 890.0 - 14.0 * exp(-((Xfull - 800.0)/370.0).^2);
        v_true = 1850.0 * ones(P.nz, P.nx); v_true(Zfull>=z1)=2160; v_true(Zfull>=z2)=2580; v_true(Zfull>=z3)=2940; v_true(Zfull>=z4)=3320;
        invQ_t = (1/90)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/14 - 1/90)*exp(-(((Xfull - 790)/210).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_true = 1 ./ invQ_t; Q_mig_base = Q_true;
        W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S2_StrongGrad_SteepDip'
        seed = 20261602; q_desc = 'strong_grad_24deg_crossing_dip_asymmetric_cable_newseed';
        v_bg = 1550.0 + 2.1 * max(Zfull, 0.0) + 0.35 * (Xfull - 800.0) .* (max(Zfull,0)/1000.0);
        Zg = Zfull;
        hw = (Xfull < 840.0 - (Zfull - 180.0) / tand(62.0)) & (Zfull > 180.0); Zg(hw) = Zg(hw) + 35.0;
        z1 = 220.0 - 0.06*(Xfull - 800);
        z2 = 640.0 + 0.44*(Xfull - 800);
        z3 = 775.0 - 0.36*(Xfull - 800);
        z4 = 895.0 + 0.15*(Xfull - 800);
        v_true = v_bg;
        v_true(Zg>=z1) = v_true(Zg>=z1) + 220.0;
        v_true(Zg>=z2) = v_true(Zg>=z2) + 340.0;
        v_true(Zg>=z3) = v_true(Zg>=z3) + 320.0;
        v_true(Zg>=z4) = v_true(Zg>=z4) + 300.0;
        v_true = min(max(v_true, 1500.0), 4200.0);
        invQ_t = (1/85)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/15 - 1/85)*exp(-(((Xfull - 880)/230).^2 + ((Zfull - 380)/120).^2).^1.5);
        Q_true = 1 ./ invQ_t; Q_mig_base = Q_true;
        for k = 1:ns
            rec_mask(:, k) = (xr(:) >= xs(k) - 120.0) & (xr(:) <= xs(k) + 760.0);
        end
        W_targ = {[700 1120], [560 950]}; W_flank = {[220 540], [560 950]};

    case 'S3_SharpQ_Multipath'
        seed = 20261603; q_desc = 'sharp_Q12_and_minus22pct_velocity_lens_multipath_newseed';
        z1 = 220.0 - 10.0 * exp(-((Xfull - 800.0)/350.0).^2);
        z2 = 640.0 - 20.0 * exp(-((Xfull - 800.0)/320.0).^2) + 0.05*(Xfull - 800.0);
        z3 = 770.0 - 15.0 * exp(-((Xfull - 800.0)/340.0).^2) + 0.04*(Xfull - 800.0);
        z4 = 895.0 * ones(P.nz, P.nx);
        v_true = 1900.0 * ones(P.nz, P.nx); v_true(Zfull>=z1)=2250; v_true(Zfull>=z2)=2700; v_true(Zfull>=z3)=3050; v_true(Zfull>=z4)=3400;
        lens = exp(-(((Xfull - 800.0)/130.0).^2 + ((Zfull - 410.0)/85.0).^2).^2.0);
        v_true = v_true .* (1.0 - 0.22 * lens);
        invQ_t = (1/95)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/12 - 1/95) * lens;
        Q_true = 1 ./ invQ_t; Q_mig_base = Q_true;
        W_targ = {[620 980], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S4_NonScalar_SpatialQ'
        seed = 20261604; q_desc = 'nonscalar_shifted160m_widened1.35x_plus_shallow1.3_deep0.75_newseed';
        ms = [0.6, 1.0, 1.4];
        z1 = 230.0 - 14.0 * exp(-((Xfull - 770.0)/330.0).^2);
        z2 = 625.0 - 36.0 * exp(-((Xfull - 790.0)/300.0).^2) + 0.08*(Xfull - 800.0);
        z3 = 760.0 - 26.0 * exp(-((Xfull - 790.0)/330.0).^2) + 0.06*(Xfull - 800.0);
        z4 = 890.0 - 14.0 * exp(-((Xfull - 800.0)/370.0).^2);
        v_true = 1850.0 * ones(P.nz, P.nx); v_true(Zfull>=z1)=2160; v_true(Zfull>=z2)=2580; v_true(Zfull>=z3)=2940; v_true(Zfull>=z4)=3320;
        invQ_t = (1/90)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/14 - 1/90)*exp(-(((Xfull - 790)/210).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_true = 1 ./ invQ_t;
        invQ_m = (1/90)*ones(P.nz, P.nx); invQ_m(Zfull < 80) = 1/1000;
        invQ_m = invQ_m + (1/14 - 1/90)*exp(-(((Xfull - 950)/(210*1.35)).^2 + ((Zfull - 415)/140).^2).^1.5);
        Q_mig_base = 1 ./ invQ_m;
        Q_mig_base(Zfull >= 80 & Zfull < 480) = 1.30 * Q_mig_base(Zfull >= 80 & Zfull < 480);
        Q_mig_base(Zfull >= 480)              = 0.75 * Q_mig_base(Zfull >= 480);
        W_targ = {[580 1000], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S5_FD_GSLS_NoInvCrime'
        seed = 20261605; q_desc = 'independent_8th_order_timedomain_GSLS_FD_dipping_chimney_newseed';
        z1 = 235.0 - 0.06*(Xfull - 800.0);
        z2 = 615.0 + 0.24*(Xfull - 800.0) - 25.0 * exp(-((Xfull - 760.0)/280.0).^2);
        z3 = 755.0 + 0.18*(Xfull - 800.0) - 20.0 * exp(-((Xfull - 780.0)/300.0).^2);
        z4 = 890.0 - 0.12*(Xfull - 800.0);
        v_true = 1820.0 * ones(P.nz, P.nx);
        v_true(Zfull>=z1) = 2180.0; v_true(Zfull>=z2) = 2620.0; v_true(Zfull>=z3) = 3000.0; v_true(Zfull>=z4) = 3380.0;
        invQ_cont = (1/85)*ones(P.nz, P.nx); invQ_cont(Zfull < 80) = 0.0;
        invQ_cont = invQ_cont + (1/15 - 1/85)*exp(-(((Xfull - 800)/210).^2 + ((Zfull - 410)/135).^2).^1.5);
        Q_levels = [15, 18, 22, 28, 36, 48, 64, 85, Inf];
        Q_true = inf(P.nz, P.nx);
        for idx_q = 1:numel(invQ_cont)
            if Zfull(idx_q) < 80
                Q_true(idx_q) = Inf;
            else
                [~, ib] = min(abs(1./Q_levels(1:end-1) - invQ_cont(idx_q)));
                Q_true(idx_q) = Q_levels(ib);
            end
        end
        Q_mig_base = Q_true;
        W_targ = {[600 1000], [560 950]}; W_flank = {[200 480], [560 950]};

    case 'S6_VolveTwin_ChalkGrad'
        % Synthetic twin of Volve North Sea OBC strong velocity gradient (1650 -> 3950 m/s, 2.4x)
        % + high-velocity Shetland-Chalk overburden cap + gentle-to-moderate dipping reservoir (-8 deg)
        % Designed specifically to test v1 inc_max_deg=55 deg fold-kill vs v2 surf40+inc72 fix!
        seed = 20261606; q_desc = 'volve_twin_2.4x_grad_chalk_cap_strong_refraction';
        cfg_preset = 'synth_volve_twin';
        v_bg = 1650.0 + 2.35 * max(Zfull, 0.0);
        % High-velocity chalk cap layer (z in [430, 560] m, +320 m/s velocity kick -> slight inversion below)
        z_ch_top = 430.0 - 0.08 * (Xfull - 800.0);
        z_ch_bot = 550.0 - 0.10 * (Xfull - 800.0);
        z_res1   = 650.0 - 0.15 * (Xfull - 800.0) - 22.0 * exp(-((Xfull - 820.0)/300.0).^2); % ~-8.5 deg dip like Volve F-5
        z_res2   = 770.0 - 0.13 * (Xfull - 800.0) - 18.0 * exp(-((Xfull - 820.0)/320.0).^2);
        z_base   = 895.0 - 0.06 * (Xfull - 800.0);
        v_true = v_bg;
        v_true(Zfull >= z_ch_top & Zfull < z_ch_bot) = v_true(Zfull >= z_ch_top & Zfull < z_ch_bot) + 360.0;
        v_true(Zfull >= z_res1) = v_true(Zfull >= z_res1) + 280.0;
        v_true(Zfull >= z_res2) = v_true(Zfull >= z_res2) + 260.0;
        v_true(Zfull >= z_base) = v_true(Zfull >= z_base) + 240.0;
        v_true = min(max(v_true, 1500.0), 4250.0);
        invQ_t = (1/90)*ones(P.nz, P.nx); invQ_t(Zfull < 80) = 1/1000;
        invQ_t = invQ_t + (1/15 - 1/90)*exp(-(((Xfull - 810)/220).^2 + ((Zfull - 400)/130).^2).^1.5);
        Q_true = 1 ./ invQ_t; Q_mig_base = Q_true;
        W_targ = {[600 1020], [560 950]}; W_flank = {[200 480], [560 950]};

    otherwise
        error('Unknown model: %s', mname);
end
v_mig = core.smooth2d(v_true, 2.5);
end
