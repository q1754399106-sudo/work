function make_figures_v2_zh()
% 生成 3 张全中文标注 300-DPI 出版级图件（不改动已冻结的英文版 make_figures_v2.m）
%   figures/fig1_wp1_snell_and_volvetwin_zh.png  : 解析 Snell 圆弧误差 + S6 Volve-Twin 有效覆盖恢复
%   figures/fig2_synth_s1_s6_head_to_head_zh.png : S1-S6 18法硬刚真 Q-RTM 稳健曲线（6子图）
%   figures/fig3_synth_2d_sections_s2_s6_zh.png  : S2 交叉陡倾与 S6 强梯度白垩盖层 m=0.5 二维偏移剖面

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir), mkdir(fig_dir); end

fn_zh = 'Microsoft YaHei';
set(0, 'DefaultAxesFontName', fn_zh, 'DefaultTextFontName', fn_zh, 'DefaultLegendFontName', fn_zh);

%% 图 1：WP1 解析圆弧射线误差与 S6 Volve-Twin 有效覆盖恢复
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

    f1 = figure('Visible','off','Position',[50 50 1440 480],'Color','w');
    subplot(1,3,1);
    b = bar(dips, [e_str_med(:), e_bnt_med(:)], 'grouped');
    b(1).FaceColor = [0.85 0.33 0.10]; b(2).FaceColor = [0.00 0.45 0.74];
    grid on; xlabel('反射层倾角 \phi (°)', 'FontName', fn_zh);
    ylabel('出射点中位误差 |x_{mir} - x_{mir,真值}| (m)', 'FontName', fn_zh);
    title('(a) 解析线性梯度 v(z)=1500+0.8z 镜面出射误差', 'FontName', fn_zh, 'FontSize', 10);
    legend({'直射线近似 x_{mir,str}', 'RK2 弯曲射线 x_{mir,bent}'}, 'Location','northwest','FontSize',8.5,'FontName',fn_zh);

    subplot(1,3,2);
    b2 = bar(dips, [th_str(:), th_bnt(:)], 'grouped');
    b2(1).FaceColor = [0.85 0.33 0.10]; b2(2).FaceColor = [0.00 0.45 0.74];
    grid on; xlabel('反射层倾角 \phi (°)', 'FontName', fn_zh);
    ylabel('局部入射角中位误差 |\theta_s - \theta_{s,真值}| (°)', 'FontName', fn_zh);
    title('(b) 局部入射角误差（直射线弦角 vs 程函梯度）', 'FontName', fn_zh, 'FontSize', 10);
    legend({'直射线弦角 \theta_s', '程函梯度 \nablaT 提取 \theta_s'}, 'Location','northeast','FontSize',8.5,'FontName',fn_zh);

    subplot(1,3,3);
    t1c = wp1.test1c_volvetwin_anglecap_audit;
    vals = [t1c.res_med_fold_str, t1c.res_med_fold_v1_inc55, t1c.res_med_fold_v2_surf40_inc72];
    bh = bar(1:3, vals, 0.52, 'FaceColor', 'flat');
    bh.CData = [0.45 0.45 0.45; 0.85 0.33 0.10; 0.00 0.45 0.74];
    set(gca, 'XTick', 1:3, 'XTickLabel', {'直射线 (50°)', '旧版 v1 弯射线 (55°)', '新版 v2 (地表40°+局部72°)'}, 'FontSize', 8.5, 'FontName', fn_zh);
    for k = 1:3
        text(k, vals(k) + max(vals)*0.03, sprintf('%.1f 炮', vals(k)), 'HorizontalAlignment','center','FontWeight','bold','FontSize',9,'FontName',fn_zh);
    end
    ylim([0, max(vals)*1.22]); grid on;
    ylabel('储层中位有效覆盖次数（炮）', 'FontName', fn_zh);
    title(sprintf('(c) S6 强梯度白垩盖层覆盖恢复 (%+.1f%%)', t1c.fold_recovery_pct), 'FontName', fn_zh, 'FontSize', 10);
    exportgraphics(f1, fullfile(fig_dir, 'fig1_wp1_snell_and_volvetwin_zh.png'), 'Resolution', 300);
    close(f1);
end

%% 图 2：合成套件 S1-S6 硬刚真 Q-RTM 稳健曲线（6 子图全中文）
s_files = {'synth_S1_Chimney_Base.json', 'synth_S2_StrongGrad_SteepDip.json', ...
           'synth_S3_SharpQ_Multipath.json', 'synth_S4_NonScalar_SpatialQ.json', ...
           'synth_S5_FD_GSLS_NoInvCrime.json', 'synth_S6_VolveTwin_ChalkGrad.json'};
s_titles = {'S1：基线气烟囱模型', 'S2：强梯度+交叉陡倾+非对称缆', ...
            'S3：尖锐 Q=12/-22%v 多路径透镜', 'S4：非标量错位+深浅反向 Q 误差', ...
            'S5：独立 8 阶时域 GSLS 有限差分', 'S6：Volve 孪生 2.4x 梯度+高速白垩盖层'};

plot_methods = {'RAW_R0','WE_QRTM_Unreg','WE_QRTM_ZhuLP','WE_QRTM_Reg','DSA_WE_QRTM_W1b', ...
                'DSA_Str_UQW1b_25','DSA_Bent_v1_UQW1b_25','SoftDSABent_v2_UQW1b_25','WE_Disp_UQW1b_25'};
plot_labels  = {'无补偿原图 RAW R0','无正则真 Q-RTM','ZhuLP 频截真 Q-RTM','增益稳定真 Q-RTM','同域自适应真 Q-RTM (W1b)', ...
                '直射线 UQW1b','旧版 v1 弯射线 UQW1b','主推 v2 软倾角弯射线 UQW1b','混合频散波方程+UQW1b'};
cols = [0.45 0.45 0.45; 0.85 0.15 0.15; 0.90 0.50 0.10; 0.65 0.20 0.70; 0.15 0.60 0.25; ...
        0.35 0.72 0.92; 0.75 0.40 0.00; 0.00 0.28 0.80; 0.00 0.00 0.00];
lsty = {':','--','-.','--','-','-.','--','-','-'};
lwid = [1.4, 1.4, 1.4, 1.5, 1.9, 1.6, 1.8, 2.7, 1.8];
mk   = {'none','x','s','d','^','v','<','o','p'};

f2 = figure('Visible','off','Position',[30 30 1650 880],'Color','w');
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
    grid on;
    xlabel('Q 扰动倍数 m = Q_{估计} / Q_{真值}', 'FontName', fn_zh);
    ylabel('深部目标窗波形指标 E1', 'FontName', fn_zh);
    title(sprintf('(%c) %s（信噪比 %+.1f dB）', 'a'+idx-1, s_titles{idx}, D.W_deep.RAW_R0.SNR_img_dB_mean), 'FontSize', 9.5, 'FontName', fn_zh);
    if idx == 1
        legend(plot_labels, 'Location','southeast','FontSize',7.2,'FontName',fn_zh);
    end
end
exportgraphics(f2, fullfile(fig_dir, 'fig2_synth_s1_s6_head_to_head_zh.png'), 'Resolution', 300);
close(f2);

%% 图 3：S2 交叉陡倾与 S6 强梯度白垩盖层 m=0.5 过补偿端二维偏移剖面对比（全中文）
img_dir = fullfile(root, 'cache', 'imgs');
p2 = fullfile(img_dir, 'imgs_S2_StrongGrad_SteepDip.mat');
p6 = fullfile(img_dir, 'imgs_S6_VolveTwin_ChalkGrad.mat');
if isfile(p2) && isfile(p6)
    I2 = load(p2); I6 = load(p6);
    f3 = figure('Visible','off','Position',[40 40 1620 790],'Color','w');
    panels = {'ref_2d', 'WE_QRTM_Unreg_mlow', 'DSA_WE_QRTM_W1b_mlow', 'DSA_Bent_v1_UQW1b_25_mlow', 'SoftDSABent_v2_UQW1b_25_mlow'};
    t2 = {'S2 弹性无衰减参考真值', 'S2 无正则真 Q-RTM (m=0.5)', 'S2 同域自适应真 Q-RTM (m=0.5)', 'S2 旧版 v1 弯射线 UQW1b (m=0.5)', 'S2 主推 v2 软倾角弯射线 (m=0.5)'};
    t6 = {'S6 弹性无衰减参考真值', 'S6 无正则真 Q-RTM (m=0.5)', 'S6 同域自适应真 Q-RTM (m=0.5)', 'S6 旧版 v1 55°限角 (m=0.5)', 'S6 主推 v2 72°限角 (m=0.5)'};
    for ip = 1:5
        subplot(2, 5, ip);
        A = double(I2.(panels{ip}));
        clm = prctile(abs(A(I2.z_in>=450,:)), 98.5, 'all'); if clm <= 0, clm = 1; end
        imagesc(I2.x_in, I2.z_in, A, [-clm clm]); colormap(gca, gray);
        ylim([160 980]); title(t2{ip}, 'FontSize', 8.8, 'FontName', fn_zh);
        if ip == 1, ylabel('深度 z (m)', 'FontName', fn_zh); else, set(gca,'YTickLabel',[]); end
    end
    for ip = 1:5
        subplot(2, 5, 5 + ip);
        A = double(I6.(panels{ip}));
        clm = prctile(abs(A(I6.z_in>=450,:)), 98.5, 'all'); if clm <= 0, clm = 1; end
        imagesc(I6.x_in, I6.z_in, A, [-clm clm]); colormap(gca, gray);
        ylim([160 980]); xlabel('水平距离 x (m)', 'FontName', fn_zh);
        title(t6{ip}, 'FontSize', 8.8, 'FontName', fn_zh);
        if ip == 1, ylabel('深度 z (m)', 'FontName', fn_zh); else, set(gca,'YTickLabel',[]); end
    end
    exportgraphics(f3, fullfile(fig_dir, 'fig3_synth_2d_sections_s2_s6_zh.png'), 'Resolution', 300);
    close(f3);
end
fprintf('Generated all 3 Chinese 300-DPI figures in %s\n', fig_dir);
end
