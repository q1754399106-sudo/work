function make_figures_v2()
% Generate 3 publication-grade 300-DPI figures for Round-2 Pre-Registered Verification
%   fig1_wp1_snell_and_volvetwin.png : Analytical Snell arc error + S6 Volve-Twin fold recovery (v1 inc55 vs v2)
%   fig2_synth_s1_s6_head_to_head.png: S1-S6 E1(m) curves vs True Wave-Eq Q-RTM (6 panels)
%   fig3_synth_2d_sections_s2_s6.png : 2D migrated sections on S2 (crossing dips) & S6 (Volve-Twin strong grad)

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir), mkdir(fig_dir); end

set(0, 'DefaultAxesFontName', 'DejaVu Sans', 'DefaultTextFontName', 'DejaVu Sans');

%% FIG 1: WP1 Analytical Snell Arc Error & S6 Volve-Twin Angle-Cap Fold Recovery
wp1_p = fullfile(res_dir, 'wp1_physics_verify_v2.json');
if isfile(wp1_p)
    wp1 = jsondecode(fileread(wp1_p));
    t1a = wp1.test1a_analytical_ray;
    keys_d = {'dip_m20','dip_m10','dip_p0','dip_p10','dip_p20'};
    dips = [-20, -10, 0, 10, 20];
    e_str_med = arrayfun(@(i) t1a.(keys_d{i}).xmir_med_err_str_m,  1:5);
    e_bnt_med = arrayfun(@(i) t1a.(keys_d{i}).xmir_med_err_bent_m, 1:5);
    th_str    = arrayfun(@(i) t1a.(keys_d{i}).th_s_med_err_str_deg,  1:5);
    th_bnt    = arrayfun(@(i) t1a.(keys_d{i}).th_s_med_err_bent_deg, 1:5);

    f1 = figure('Visible','off','Position',[50 50 1380 460],'Color','w');
    subplot(1,3,1);
    b = bar(dips, [e_str_med(:), e_bnt_med(:)], 'grouped');
    b(1).FaceColor = [0.85 0.33 0.10]; b(2).FaceColor = [0.00 0.45 0.74];
    grid on; xlabel('Reflector Dip \phi (deg)'); ylabel('Median |x_{mir} - x_{mir,exact}| (m)');
    title('(a) Analytical v(z)=1500+0.8z Specular Error');
    legend({'Straight-Ray x_{mir}', 'Bent-Ray RK2 x_{mir}'}, 'Location','northwest','FontSize',8);

    subplot(1,3,2);
    b2 = bar(dips, [th_str(:), th_bnt(:)], 'grouped');
    b2(1).FaceColor = [0.85 0.33 0.10]; b2(2).FaceColor = [0.00 0.45 0.74];
    grid on; xlabel('Reflector Dip \phi (deg)'); ylabel('Median |\theta_s - \theta_{s,exact}| (deg)');
    title('(b) Local Incident Ray Angle Error');
    legend({'Straight Chord \theta_s', 'Eikonal \nablaT \theta_s'}, 'Location','northeast','FontSize',8);

    subplot(1,3,3);
    t1c = wp1.test1c_volvetwin_anglecap_audit;
    vals = [t1c.res_med_fold_str, t1c.res_med_fold_v1_inc55, t1c.res_med_fold_v2_surf40_inc72];
    bh = bar(1:3, vals, 0.55, 'FaceColor', 'flat');
    bh.CData = [0.45 0.45 0.45; 0.85 0.33 0.10; 0.00 0.45 0.74];
    set(gca, 'XTick', 1:3, 'XTickLabel', {'Str (th50)', 'v1 Bent (inc55)', 'v2 Bent (surf40+inc72)'}, 'FontSize', 8);
    for k = 1:3
        text(k, vals(k) + max(vals)*0.03, sprintf('%.1f', vals(k)), 'HorizontalAlignment','center','FontWeight','bold','FontSize',9);
    end
    ylim([0, max(vals)*1.20]); grid on; ylabel('Reservoir Median Effective Fold (shots)');
    title(sprintf('(c) S6 Volve-Twin Fold Recovery (%+.1f%%)', t1c.fold_recovery_pct));
    exportgraphics(f1, fullfile(fig_dir, 'fig1_wp1_snell_and_volvetwin.png'), 'Resolution', 300);
    close(f1);
end

%% FIG 2: Synthetic S1-S6 Head-to-Head Curves (6 Panels)
s_files = {'synth_S1_Chimney_Base.json', 'synth_S2_StrongGrad_SteepDip.json', ...
           'synth_S3_SharpQ_Multipath.json', 'synth_S4_NonScalar_SpatialQ.json', ...
           'synth_S5_FD_GSLS_NoInvCrime.json', 'synth_S6_VolveTwin_ChalkGrad.json'};
s_titles = {'S1: Chimney Base', 'S2: Crossing Steep Dip + AsymCable', ...
            'S3: Sharp Q=12/-22%v Multipath', 'S4: NonScalar Spatial Q Err', ...
            'S5: Indep. 8th-Order GSLS FD', 'S6: Volve-Twin 2.4x Grad + Chalk'};

plot_methods = {'RAW_R0','WE_QRTM_Unreg','WE_QRTM_ZhuLP','WE_QRTM_Reg','DSA_WE_QRTM_W1b', ...
                'DSA_Str_UQW1b_25','DSA_Bent_v1_UQW1b_25','SoftDSABent_v2_UQW1b_25','WE_Disp_UQW1b_25'};
plot_labels  = {'RAW R0','WE-QRTM Unreg','WE-QRTM ZhuLP','WE-QRTM Reg','DSA WE-QRTM W1b', ...
                'DSA Str UQW1b','v1 Bent UQW1b','v2 SoftDSABent UQW1b (Prop)','WE-Disp UQW1b (Hyb)'};
cols = [0.45 0.45 0.45; 0.85 0.15 0.15; 0.90 0.50 0.10; 0.65 0.20 0.70; 0.15 0.60 0.25; ...
        0.35 0.72 0.92; 0.75 0.40 0.00; 0.00 0.28 0.80; 0.00 0.00 0.00];
lsty = {':','--','-.','--','-','-.','--','-','-'};
lwid = [1.4, 1.4, 1.4, 1.5, 1.9, 1.6, 1.8, 2.7, 1.8];
mk   = {'none','x','s','d','^','v','<','o','p'};

f2 = figure('Visible','off','Position',[30 30 1600 840],'Color','w');
for idx = 1:6
    fp = fullfile(res_dir, s_files{idx});
    if ~isfile(fp), continue; end
    D = jsondecode(fileread(fp));
    ms = D.m(:)';
    subplot(2, 3, idx); hold on;
    for im = 1:numel(plot_methods)
        k = plot_methods{im};
        if ~isfield(D.W_deep, k), continue; end
        y = D.W_deep.(k).E1(:)';
        if numel(y) == 1, y = repmat(y, size(ms)); end
        plot(ms, y, 'Color', cols(im,:), 'LineStyle', lsty{im}, 'LineWidth', lwid(im), 'Marker', mk{im}, 'MarkerSize', 5);
    end
    grid on; xlabel('Q Perturbation Factor m = Q_{est}/Q_{true}'); ylabel('W_{deep} E1');
    title(sprintf('(%c) %s (SNR=%+.1fdB)', 'a'+idx-1, s_titles{idx}, D.W_deep.RAW_R0.SNR_img_dB_mean), 'FontSize', 9.5);
    if idx == 1
        legend(plot_labels, 'Location','southeast','FontSize',6.8);
    end
end
exportgraphics(f2, fullfile(fig_dir, 'fig2_synth_s1_s6_head_to_head.png'), 'Resolution', 300);
close(f2);

%% FIG 3: 2D Migrated Sections on S2 (Crossing Dips) & S6 (Volve-Twin Strong Grad)
img_dir = fullfile(root, 'cache', 'imgs');
p2 = fullfile(img_dir, 'imgs_S2_StrongGrad_SteepDip.mat');
p6 = fullfile(img_dir, 'imgs_S6_VolveTwin_ChalkGrad.mat');
if isfile(p2) && isfile(p6)
    I2 = load(p2); I6 = load(p6);
    f3 = figure('Visible','off','Position',[40 40 1580 760],'Color','w');
    panels = {'ref_2d', 'WE_QRTM_Unreg_mlow', 'DSA_WE_QRTM_W1b_mlow', 'DSA_Bent_v1_UQW1b_25_mlow', 'SoftDSABent_v2_UQW1b_25_mlow'};
    t2 = {'S2 Elastic Ref', 'S2 WE-QRTM Unreg (m=0.5)', 'S2 DSA WE-QRTM W1b (m=0.5)', 'S2 v1 Bent UQW1b (m=0.5)', 'S2 v2 SoftDSABent (m=0.5)'};
    t6 = {'S6 Elastic Ref', 'S6 WE-QRTM Unreg (m=0.5)', 'S6 DSA WE-QRTM W1b (m=0.5)', 'S6 v1 Bent inc55 (m=0.5)', 'S6 v2 SoftDSABent inc72 (m=0.5)'};
    for ip = 1:5
        subplot(2, 5, ip);
        A = double(I2.(panels{ip}));
        clm = prctile(abs(A(I2.z_in>=450,:)), 98.5, 'all'); if clm <= 0, clm = 1; end
        imagesc(I2.x_in, I2.z_in, A, [-clm clm]); colormap(gca, gray);
        ylim([160 980]); title(t2{ip}, 'FontSize', 8.5);
        if ip == 1, ylabel('Depth z (m)'); else, set(gca,'YTickLabel',[]); end
    end
    for ip = 1:5
        subplot(2, 5, 5 + ip);
        A = double(I6.(panels{ip}));
        clm = prctile(abs(A(I6.z_in>=450,:)), 98.5, 'all'); if clm <= 0, clm = 1; end
        imagesc(I6.x_in, I6.z_in, A, [-clm clm]); colormap(gca, gray);
        ylim([160 980]); xlabel('x (m)'); title(t6{ip}, 'FontSize', 8.5);
        if ip == 1, ylabel('Depth z (m)'); else, set(gca,'YTickLabel',[]); end
    end
    exportgraphics(f3, fullfile(fig_dir, 'fig3_synth_2d_sections_s2_s6.png'), 'Resolution', 300);
    close(f3);
end
fprintf('Generated all 3 publication-grade 300-DPI figures in %s\n', fig_dir);
end
