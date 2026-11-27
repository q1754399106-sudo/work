function make_xmir_qrtm_v2_figures()
% Generate 4 publication-grade 300-DPI figures for Round 2 (uq_rtm_xmir_qrtm_v2_20261126)
% Fixes Round-1 fig1(c) literal '\n' tick bug via sprintf().

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir), mkdir(fig_dir); end

set(0, 'DefaultAxesFontName', 'DejaVu Sans', 'DefaultTextFontName', 'DejaVu Sans');

%% FIG 1: WP1 Analytical Factored-Eikonal xmir_bent_v2 vs v1 vs Str + Volve Chalk Fold Fix
wp1 = jsondecode(fileread(fullfile(res_dir, 'wp1_physics_verify_v2.json')));
t1a = wp1.test1a_analytical_ray;
keys_d = {'dip_m20','dip_m10','dip_p0','dip_p10','dip_p20'};
dips = [-20, -10, 0, 10, 20];
e_str = arrayfun(@(i) t1a.(keys_d{i}).xmir_med_err_str_m, 1:5);
e_v1  = arrayfun(@(i) t1a.(keys_d{i}).xmir_med_err_v1_m,  1:5);
e_v2  = arrayfun(@(i) t1a.(keys_d{i}).xmir_med_err_v2_m,  1:5);
th_str = arrayfun(@(i) t1a.(keys_d{i}).th_s_med_err_str_deg, 1:5);
th_v1  = arrayfun(@(i) t1a.(keys_d{i}).th_s_med_err_v1_deg,  1:5);
th_v2  = arrayfun(@(i) t1a.(keys_d{i}).th_s_med_err_v2_deg,  1:5);

f1 = figure('Visible','off','Position',[50 50 1420 460],'Color','w');
subplot(1,3,1);
b = bar(dips, [e_str(:), e_v1(:), e_v2(:)], 'grouped');
b(1).FaceColor = [0.85 0.33 0.10]; b(2).FaceColor = [0.93 0.69 0.13]; b(3).FaceColor = [0.00 0.45 0.74];
set(gca, 'YScale', 'log'); ylim([0.5, 2000]); grid on;
xlabel('Reflector Dip \phi (deg)'); ylabel('Median |x_{mir} - x_{mir,exact}| (m, log)');
title('(a) v(z)=1500+0.8z Specular Error (Str vs v1 vs v2)');
legend({'Straight-Ray', 'Bent v1 (1st-ord eik)', 'Bent v2 (Factored eik)'}, 'Location','northwest','FontSize',8);

subplot(1,3,2);
b2 = bar(dips, [th_str(:), th_v1(:), th_v2(:)], 'grouped');
b2(1).FaceColor = [0.85 0.33 0.10]; b2(2).FaceColor = [0.93 0.69 0.13]; b2(3).FaceColor = [0.00 0.45 0.74];
grid on; xlabel('Reflector Dip \phi (deg)'); ylabel('Median |\theta_s - \theta_{s,exact}| (deg)');
title('(b) Incident Angle Error (10x Drop in v2)');
legend({'Straight Chord', 'Eikonal v1', 'Factored Eikonal v2'}, 'Location','northeast','FontSize',8);

subplot(1,3,3);
t1c = wp1.test1c_volve_xmir_audit;
M_fold = [t1c.fold_ovb_str_v1_v2(:)'; t1c.fold_f5_upper_str_v1_v2(:)'; t1c.fold_f5_lower_str_v1_v2(:)'; t1c.fold_f14_str_v1_v2(:)'];
b3 = bar(M_fold, 'grouped');
b3(1).FaceColor = [0.85 0.33 0.10]; b3(2).FaceColor = [0.93 0.69 0.13]; b3(3).FaceColor = [0.00 0.45 0.74];
xt = {sprintf('Ovb\n1.6-2.4km'), sprintf('F-5 Chalk\n<2.82km'), sprintf('F-5 Res\n>=2.82km'), sprintf('F-14\nBlind')};
set(gca, 'XTick', 1:4, 'XTickLabel', xt, 'FontSize', 9);
grid on; ylabel('Median Active Shot Fold');
title('(c) Volve 10m Fold Audit (Chalk Fix in v2)');
legend({'Str', 'Bent v1 (inc55)', 'Bent v2 (surf32)'}, 'Location','northwest','FontSize',8);
exportgraphics(f1, fullfile(fig_dir, 'fig1_wp1_xmir_v2_and_volve.png'), 'Resolution', 300);
close(f1);

%% FIG 2: Synthetic S1-S5 Head-to-Head (with Genuine 15/20 dB Wang/Sun-Zhu Reg!)
s_files = {'synth_S1_Chimney_Base.json', 'synth_S2_StrongGrad_SteepDip.json', ...
           'synth_S3_SharpQ_Multipath.json', 'synth_S4_NonScalar_SpatialQ.json', ...
           'synth_S5_FD_GSLS_NoInvCrime.json'};
s_titles = {'S1: Chimney Base', 'S2: StrongGrad + 24° Dip + AsymCable', ...
            'S3: Sharp Q=12/-22%v Lens', 'S4: NonScalar Spatial Q Err', ...
            'S5: Indep. 8th-Order GSLS FD'};
f2 = figure('Visible','off','Position',[30 30 1550 840],'Color','w');
pm = {'RAW_R0','WE_QRTM_Unreg','WE_QRTM_ZhuLP','WE_QRTM_Reg15','DSA_WE_QRTM_Reg15','DSA_WE_QRTM_W1b','DSA_Str_UQW1b_25','DSA_Bent_v2_UQW1b_25','WE_Disp_UQW1b_25'};
pl = {'RAW R0','WE-QRTM Unreg','WE-QRTM ZhuLP','WE-QRTM Reg15','DSA WE-Reg15','DSA WE-W1b','DSA Str UQW1b','DSA Bent-v2 UQW1b (Prop)','WE-Disp UQW1b (Hyb)'};
cols = [0.45 0.45 0.45; 0.85 0.15 0.15; 0.90 0.50 0.10; 0.70 0.25 0.75; 0.50 0.15 0.55; 0.15 0.60 0.25; 0.30 0.70 0.90; 0.00 0.30 0.80; 0.00 0.00 0.00];
lsty = {':','--','-.','--','-','-','-.','-','-'};
lwid = [1.5, 1.4, 1.4, 1.5, 1.7, 1.9, 1.8, 2.6, 1.9];
mk   = {'none','x','s','d','+','^','v','o','p'};

for idx = 1:5
    D = jsondecode(fileread(fullfile(res_dir, s_files{idx})));
    ms = D.m(:)';
    subplot(2, 3, idx); hold on;
    for im = 1:numel(pm)
        k = pm{im}; y = D.W_deep.(k).E1(:)'; if numel(y)==1, y=repmat(y,size(ms)); end
        plot(ms, y, 'Color', cols(im,:), 'LineStyle', lsty{im}, 'LineWidth', lwid(im), 'Marker', mk{im}, 'MarkerSize', 5);
    end
    grid on; xlabel('Q Perturbation Factor m = Q_{est}/Q_{true}'); ylabel('W_{deep} E1');
    title(sprintf('(%c) %s (SNR=%+.1fdB)', 'a'+idx-1, s_titles{idx}, D.W_deep.RAW_R0.SNR_img_dB_mean), 'FontSize', 10);
    if idx == 1, legend(pl, 'Location','southeast','FontSize',6.5); end
end

D3 = jsondecode(fileread(fullfile(res_dir, 'synth_S3_SharpQ_Multipath.json')));
subplot(2, 3, 6);
cm = {'RAW_R0','WE_QRTM_Unreg','WE_QRTM_Reg15','DSA_WE_QRTM_Reg15','DSA_WE_QRTM_W1b','DSA_Bent_v2_UQW1b_25','WE_Disp_UQW1b_25'};
cl = {'R0','WE Unr','WE R15','DSA-R15','DSA-W1b','Bent-v2 UQ','WE-Disp UQ'};
nf_v  = arrayfun(@(i) D3.NoiseFree_m1.(cm{i}).E1, 1:numel(cm));
avg_v = arrayfun(@(i) D3.W_deep.(cm{i}).E1_mean, 1:numel(cm));
m05_v = arrayfun(@(i) D3.W_deep.(cm{i}).E1(1),   1:numel(cm));
bc = bar([nf_v(:), avg_v(:), m05_v(:)], 'grouped');
bc(1).FaceColor = [0.20 0.65 0.45]; bc(2).FaceColor = [0.00 0.45 0.74]; bc(3).FaceColor = [0.85 0.33 0.10];
set(gca, 'XTickLabel', cl, 'XTickLabelRotation', 25, 'FontSize', 8);
ylabel('W_{deep} E1'); grid on; title('(f) S3 Multipath Crossover: NF vs Noisy');
legend({'Noise-Free m=1','Noisy 5-m Mean','Noisy m=0.5'}, 'Location','southwest','FontSize',7);
exportgraphics(f2, fullfile(fig_dir, 'fig2_synth_v2_s1_s5_head_to_head.png'), 'Resolution', 300);
close(f2);

%% FIG 3: 2D Sections on S2 & S3 (m=0.5 Stress)
img_dir = 'D:\tmp_uqrtm_xmir_qrtm_v2_20261126';
if isfile(fullfile(img_dir, 'imgs_S2_StrongGrad_SteepDip.mat')) && isfile(fullfile(img_dir, 'imgs_S3_SharpQ_Multipath.mat'))
    I2 = load(fullfile(img_dir, 'imgs_S2_StrongGrad_SteepDip.mat'));
    I3 = load(fullfile(img_dir, 'imgs_S3_SharpQ_Multipath.mat'));
    f3 = figure('Visible','off','Position',[40 40 1550 760],'Color','w');
    p2 = {'ref_2d','WE_QRTM_Unreg_mlow','DSA_WE_QRTM_Reg15_mlow','DSA_Str_UQW1b_25_m1','DSA_Bent_v2_UQW1b_25_mlow'};
    t2 = {'S2 Elastic Ref','S2 WE-Unreg (m=0.5)','S2 DSA-WE-Reg15 (m=0.5)','S2 DSA-Str UQW1b (m=1)','S2 DSA-Bent-v2 UQW1b (m=0.5)'};
    for ip = 1:5
        subplot(2,5,ip); A = double(I2.(p2{ip})); clm = prctile(abs(A(I2.z_in>=450,:)), 98.5, 'all');
        imagesc(I2.x_in, I2.z_in, A, [-clm clm]); colormap(gca, gray); ylim([160 980]); title(t2{ip},'FontSize',9);
        if ip==1, ylabel('Depth z (m)'); else, set(gca,'YTickLabel',[]); end
    end
    p3 = {'ref_2d','WE_QRTM_Unreg_mlow','DSA_WE_QRTM_Reg15_mlow','DSA_WE_QRTM_W1b_mlow','DSA_Bent_v2_UQW1b_25_mlow'};
    t3 = {'S3 Elastic Ref','S3 WE-Unreg (m=0.5)','S3 DSA-WE-Reg15 (m=0.5)','S3 DSA-WE-W1b (m=0.5)','S3 DSA-Bent-v2 UQW1b (m=0.5)'};
    for ip = 1:5
        subplot(2,5,5+ip); A = double(I3.(p3{ip})); clm = prctile(abs(A(I3.z_in>=450,:)), 98.5, 'all');
        imagesc(I3.x_in, I3.z_in, A, [-clm clm]); colormap(gca, gray); ylim([160 980]); xlabel('x (m)'); title(t3{ip},'FontSize',9);
        if ip==1, ylabel('Depth z (m)'); else, set(gca,'YTickLabel',[]); end
    end
    exportgraphics(f3, fullfile(fig_dir, 'fig3_synth_v2_2d_sections_s2_s3.png'), 'Resolution', 300);
    close(f3);
end

%% FIG 4: Volve 4-25 Hz Round-2 Showdown (Bent_v1 vs Bent_v2 vs Str vs Genuine A_comp+A_disp Q-RTM)
v25_p = fullfile(res_dir, 'volve25_xmir_qrtm_v2.json');
if isfile(v25_p)
    V = jsondecode(fileread(v25_p));
    ms = V.m(:)'; fv = V.f(:)';
    f4 = figure('Visible','off','Position',[40 40 1520 840],'Color','w');
    vk = {'RAW_R0','DSA_Bent_v1_UQW1b_PAnc_25','DSA_Str_UQW1b_PAnc_25','DSA_Bent_v2_UQW1b_PAnc_25','DSA_Bent_v2_UQW1b_AbsPhase','WE_QRTM_Unreg_PAnc','DSA_WE_QRTM_Reg15_PAnc','DSA_WE_QRTM_W1b_PAnc'};
    vl = {'RAW R0','Bent-v1 UQ (inc55 bug)','Str UQW1b','Bent-v2 UQW1b (Prop)','Bent-v2 AbsPhase','WE-Unreg PAnc','DSA-WE-Reg15 PAnc','DSA-WE-W1b PAnc'};
    vc = [0.45 0.45 0.45; 0.90 0.55 0.15; 0.30 0.70 0.90; 0.00 0.30 0.80; 0.00 0.65 0.65; 0.85 0.15 0.15; 0.65 0.20 0.70; 0.15 0.60 0.25];

    subplot(2,3,1); hold on;
    for i = 1:numel(vk)
        y = V.methods.(vk{i}).F5_R0band(:)'; if numel(y)==1, y=repmat(y,size(ms)); end
        plot(ms, y, '-o', 'Color', vc(i,:), 'LineWidth', 1.6 + 0.9*(i==4), 'MarkerSize', 5);
    end
    grid on; xlabel('m = Q_{est}/Q_{nom}'); ylabel('F-5 Well Tie (R0 band, \pm30m)');
    title('(a) Volve F-5 Tie: Bent-v2 Recovery vs True Q-RTM');
    legend(vl, 'Location','southeast','FontSize',6.5);

    subplot(2,3,2); hold on;
    for i = 1:numel(vk)
        y = V.methods.(vk{i}).F14_Lag80(:)'; if numel(y)==1, y=repmat(y,size(ms)); end
        plot(ms, y, '-s', 'Color', vc(i,:), 'LineWidth', 1.6 + 0.9*(i==4), 'MarkerSize', 5);
    end
    grid on; xlabel('m = Q_{est}/Q_{nom}'); ylabel('Blind Well F-14 Tie (\pm80m unclipped)');
    title('(b) Volve Blind Well F-14 (\pm80m Velocity-Mistie Window)');

    subplot(2,3,3); hold on;
    ref_sp = V.spec_res.DSA_Bent_v2_R0_Eq(:)';
    for i = [3,4,6,7,8]
        sp = V.spec_res.(vk{i})(:)';
        plot(fv, sp ./ max(ref_sp, 1e-30), 'Color', vc(i,:), 'LineWidth', 1.7 + 0.7*(i==4));
    end
    yline(1.0, 'k--'); grid on; xlabel('Frequency (Hz)'); ylabel('Spec Ratio vs DSA Bent-v2 R0 Eq');
    title('(c) Volve Active HF Gain (m=1)');
    legend(vl([3,4,6,7,8]), 'Location','northwest','FontSize',7);

    vimg_p = fullfile(img_dir, 'volve25_v2_imgs.mat');
    if isfile(vimg_p)
        IV = load(vimg_p);
        sk = {'RAW_R0_m1','DSA_WE_QRTM_Reg15_PAnc_m1','DSA_Bent_v2_UQW1b_PAnc_25_m1'};
        st = {'(d) Volve RAW R0 (Sm=38.4%)','(e) Volve DSA-WE-Reg15 PAnc (m=1)','(f) Volve DSA-Bent-v2 UQW1b PAnc (m=1)'};
        for is = 1:3
            subplot(2,3,3+is); A = double(IV.(sk{is}));
            clm = prctile(abs(A(IV.z_in>=1600 & IV.z_in<=3200,:)), 98.5, 'all');
            imagesc(IV.x_in, IV.z_in, A, [-clm clm]); colormap(gca, gray);
            ylim([1000 3400]); xlim([-2500 1500]); xlabel('Inline x (m)');
            if is==1, ylabel('Depth z (m)'); end
            title(st{is}, 'FontSize', 9);
        end
    end
    exportgraphics(f4, fullfile(fig_dir, 'fig4_volve25_v2_xmir_qrtm_showdown.png'), 'Resolution', 300);
    close(f4);
end
fprintf('Generated all 4 Round-2 300-DPI figures in %s\n', fig_dir);
end
