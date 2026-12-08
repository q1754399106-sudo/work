function make_p2_figures()
% Generate Publication-Ready 300-DPI PNG Figures for UQ-RTM P2 (Geophysics)
% All curves/panels read directly from frozen raw JSONs and saved .mat plot sections.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir), mkdir(fig_dir); end
addpath(here);
core = uq_rtm_p2_core();
set(0, 'DefaultFigureVisible', 'off');

%% Fig 1: alpha-Weighted Relative-Risk Bayesian Operator Family & M6 Mean-Unbiased Comparison
fig = figure('Position', [100 100 1100 420], 'Color', 'w');
xg = linspace(0, 0.055, 501); f = 25.0; sig = 0.447;
s70 = core.gain_s_exact(70); s20 = core.gain_s_exact(20);
T0 = core.uq_tab_rel(f, xg, 0, 0, f, false);
Ta0 = core.uq_tab_rel(f, xg, sig, 0, f, false);
Ta25 = core.uq_tab_rel(f, xg, sig, 0.25, f, false);
Ta50 = core.uq_tab_rel(f, xg, sig, 0.50, f, false);
Ta50m = core.uq_tab_rel(f, xg, sig, 0.50, f, true);

subplot(1,2,1); hold on; grid on;
plot(xg*1e3, abs(T0.A)./abs(T0.A), 'k--', 'LineWidth', 1.2, 'DisplayName', 'Det. exp(\pifx)');
plot(xg*1e3, abs(Ta0.A)./abs(T0.A), 'Color', [0.00 0.45 0.74], 'LineWidth', 2.0, 'DisplayName', '\alpha=0 (UQW1b)');
plot(xg*1e3, abs(Ta25.A)./abs(T0.A), 'Color', [0.47 0.67 0.19], 'LineWidth', 1.8, 'DisplayName', '\alpha=0.25 (Rel025)');
plot(xg*1e3, abs(Ta50.A)./abs(T0.A), 'Color', [0.85 0.33 0.10], 'LineWidth', 2.0, 'DisplayName', '\alpha=0.50 (Sym, med-unb)');
plot(xg*1e3, abs(Ta50m.A)./abs(T0.A), 'Color', [0.64 0.08 0.18], 'LineStyle', ':', 'LineWidth', 2.0, 'DisplayName', '\alpha=0.50 (Sym, mean-unb)');
xlabel('Nominal \Deltat* (ms)'); ylabel('|A_\alpha| / exp(\pi f \Deltat*)');
title('(a) Posterior Shrinkage Ratio (f=25 Hz, \sigma=0.447)'); ylim([0 1.12]); legend('Location','southwest','FontSize',8);

subplot(1,2,2); hold on; grid on;
iv0 = 0.02;
hfn = @(T, sf) 20*log10(abs((T.A + (sf*T.C + iv0).*T.P)./(1 + sf*T.C + iv0)));
plot(xg*1e3, hfn(T0, s70), 'k--', 'LineWidth', 1.2, 'DisplayName', 'W1b (\sigma=0, s_{70})');
plot(xg*1e3, hfn(T0, s20), 'k-',  'LineWidth', 1.5, 'DisplayName', 'W1b20 (\sigma=0, s_{20})');
plot(xg*1e3, hfn(Ta0, s70), 'Color', [0.00 0.45 0.74], 'LineWidth', 2.0, 'DisplayName', 'UQW1b (\alpha=0, s_{70})');
plot(xg*1e3, hfn(Ta50, s70),'Color', [0.93 0.69 0.13], 'LineWidth', 1.7, 'DisplayName', 'UQWSym (\alpha=0.5, s_{70})');
plot(xg*1e3, hfn(Ta50, s20),'Color', [0.85 0.33 0.10], 'LineWidth', 2.2, 'DisplayName', 'UQWSym20 (\alpha=0.5, s_{20})');
plot(xg*1e3, hfn(Ta50m,s20),'Color', [0.64 0.08 0.18], 'LineStyle', ':', 'LineWidth', 2.0, 'DisplayName', 'UQWSym20-MU');
xlabel('Nominal \Deltat* (ms)'); ylabel('Filter Gain |H| (dB)');
title('(b) Wiener-Regularized Gain Curves (SNR = 17 dB)'); ylim([-2 24]); legend('Location','northwest','FontSize',8);
exportgraphics(fig, fullfile(fig_dir, 'fig1_operator_family_theory.png'), 'Resolution', 300); close(fig);

%% Fig 2: S1-S6 Pareto Frontier E1(m_lo) vs Noise-Unbiased E_amp_sig(m=1) + W1b20 Ablation
s_mods = {'S1_Chimney_Base','S2_StrongGrad_SteepDip','S3_SharpQ_Multipath', ...
          'S4_NonScalar_SpatialQ','S5_FD_GSLS_NoInvCrime','S6_VolveTwin_ChalkGrad'};
s_lbl = {'S1 Base','S2 SteepDip','S3 SharpQ','S4 SpatialQ','S5 GSLS-Dip','S6 VolveTwin'};
fig = figure('Position', [100 100 1250 720], 'Color', 'w');
pts = { ...
    {'SoftDSA_Bent_v2_W1b_25',       'W1b',       's', [0.3 0.3 0.3]}, ...
    {'SoftDSA_Bent_v2_W1b20_25',     'W1b20',     'd', [0.0 0.0 0.0]}, ...
    {'SoftDSA_Bent_v2_UQW1b_25',     'UQW1b',     'o', [0.00 0.45 0.74]}, ...
    {'SoftDSA_Bent_v2_UQWRel025_25', 'Rel025',    '^', [0.47 0.67 0.19]}, ...
    {'SoftDSA_Bent_v2_UQWSym_25',    'UQWSym',    'v', [0.93 0.69 0.13]}, ...
    {'SoftDSA_Bent_v2_UQWSym20_25',  'UQWSym20',  'p', [0.85 0.33 0.10]}, ...
    {'SoftDSA_WE_QRTM_Reg15_W1b',    'WE15-Ora',  'x', [0.49 0.18 0.56]}, ...
    {'SoftDSA_WE_QRTM_Reg15_W1b_Blind','WE15-Bld','+', [0.64 0.08 0.18]}};
for i = 1:6
    fn = fullfile(res_dir, ['synth_' s_mods{i} '.json']);
    if ~isfile(fn), continue; end
    D = jsondecode(fileread(fn)); wl = D.W_deep_lap;
    subplot(2,3,i); hold on; grid on;
    for ip = 1:numel(pts)
        pk = pts{ip}{1}; if ~isfield(wl, pk), continue; end
        xv = wl.(pk).E_amp_sig_m1_mean; yv = wl.(pk).E1_m_lo_mean;
        msz = 9; if strcmp(pts{ip}{2}, 'UQWSym20'), msz = 13; end
        plot(xv, yv, pts{ip}{3}, 'Color', pts{ip}{4}, 'MarkerFaceColor', pts{ip}{4}, 'MarkerSize', msz, 'LineWidth', 1.6, 'DisplayName', pts{ip}{2});
    end
    xlabel('E_{amp,sig}(m=1) [lower better]'); ylabel('E_1(m_{lo}) [higher better]');
    title(s_lbl{i});
    if i == 1, legend('Location','best','FontSize',7); end
end
sgtitle('S1-S6 Multi-Seed Pareto Trade-Off: Over-Comp Robustness vs Noise-Unbiased Amplitude Error');
exportgraphics(fig, fullfile(fig_dir, 'fig2_s1_s6_pareto_frontier.png'), 'Resolution', 300); close(fig);

%% Fig 3: S6 FreqNormLap Diving-Wave Suppression Comparison (if plot section saved)
s6_mat = 'D:\tmp_uqrtm_p2_geophysics_20261207\synth_p2\plot_sec_S6_VolveTwin_ChalkGrad.mat';
if isfile(s6_mat)
    S = load(s6_mat);
    fig = figure('Position', [100 100 1200 420], 'Color', 'w');
    panels = {{S.img_ref_L,'(a) Acoustic Ref (Lap)'}, {S.img_sym20_R_m1,'(b) UQWSym20 NoLap (m=1)'}, {S.img_sym20_L_m1,'(c) UQWSym20 FreqNormLap (m=1)'}};
    for ip = 1:3
        subplot(1,3,ip); A = double(panels{ip}{1}); cl = prctile(abs(A(:)), 99);
        imagesc(S.x_in, S.z_in, A, [-cl cl]); colormap(gray); axis tight;
        xlabel('x (m)'); ylabel('z (m)'); title(panels{ip}{2});
    end
    exportgraphics(fig, fullfile(fig_dir, 'fig3_s6_freqnormlap_comparison.png'), 'Resolution', 300); close(fig);
end

%% Fig 4: Marmousi-II Velocity, Twin Low-Q Gas Chimneys, & Imaging Comparison
m_mat = 'D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2\plot_sec_Marm2_ScalarQ.mat';
if isfile(m_mat)
    S = load(m_mat);
    fig = figure('Position', [100 100 1300 780], 'Color', 'w');
    subplot(2,3,1); imagesc(S.x_in, S.z_in, S.vp_in); colorbar; title('(a) Marmousi-II V_p (m/s)'); xlabel('x (m)'); ylabel('z (m)');
    subplot(2,3,2); iq = 1000./double(S.qt_in); iq(~isfinite(iq))=0; imagesc(S.x_in, S.z_in, iq); colorbar; title('(b) True 1000/Q (Twin Chimneys)'); xlabel('x (m)'); ylabel('z (m)');
    pl = {{S.img_ref_L,'(c) Elastic Ref (Lap)'}, {S.img_raw_L,'(d) RAW R0 (4 dB SNR)'}, ...
          {S.img_w1b20_mlo,'(e) W1b20 (m=0.5)'}, {S.img_sym20_mlo,'(f) UQWSym20 (m=0.5)'}};
    for ip = 1:4
        ax = subplot(2,3,2+ip); A = double(pl{ip}{1}); cl = prctile(abs(A(S.z_in>=1400,:)), 99, 'all');
        imagesc(S.x_in, S.z_in, A, [-cl cl]); colormap(ax, gray); title(pl{ip}{2}); xlabel('x (m)'); ylabel('z (m)');
    end
    sgtitle('Official Marmousi-II (CC BY 4.0, Martin et al. 2006) 4-SLS GSLS-FD Benchmark');
    exportgraphics(fig, fullfile(fig_dir, 'fig4_marmousi2_sections.png'), 'Resolution', 300); close(fig);
end

%% Fig 5: Volve 4-25 Hz Multi-Q Sensitivity & Blind Q_eff Closure
v25_fn = fullfile(res_dir, 'volve25_p2_fulldepth.json');
if isfile(v25_fn)
    V = jsondecode(fileread(v25_fn)); mq = V.multi_Q_sweep; qg = mq.Q_grid;
    fig = figure('Position', [100 100 1100 420], 'Color', 'w');
    subplot(1,2,1); hold on; grid on;
    plot(qg, mq.methods.R0_Eq.res_slope, 'k--', 'LineWidth', 1.4, 'DisplayName', 'R0\_Eq');
    plot(qg, mq.methods.W1b20.res_slope, 'k-o', 'LineWidth', 1.4, 'DisplayName', 'W1b20');
    plot(qg, mq.methods.UQW1b.res_slope, '-s', 'Color', [0.00 0.45 0.74], 'LineWidth', 1.8, 'DisplayName', 'UQW1b');
    plot(qg, mq.methods.UQWSym20.res_slope, '-p', 'Color', [0.85 0.33 0.10], 'LineWidth', 2.0, 'DisplayName', 'UQWSym20');
    plot(qg, mq.methods.UQWSym20_MU.res_slope, ':d', 'Color', [0.64 0.08 0.18], 'LineWidth', 1.8, 'DisplayName', 'UQWSym20-MU');
    yline(0, 'r:', 'Flat (0)'); xline(V.blind_q_eff_zero_well_leak.Q_eff_ols, 'b--', 'Blind Q_{eff}');
    xlabel('Nominal Q'); ylabel('Reservoir Log-Spec Slope (Hz^{-1})'); title('(a) Volve 4-25 Hz Slope vs Q'); legend('Location','southeast','FontSize',8);

    subplot(1,2,2); hold on; grid on;
    plot(qg, mq.methods.W1b20.G_HF, 'k-o', 'LineWidth', 1.4, 'DisplayName', 'W1b20');
    plot(qg, mq.methods.UQW1b.G_HF, '-s', 'Color', [0.00 0.45 0.74], 'LineWidth', 1.8, 'DisplayName', 'UQW1b');
    plot(qg, mq.methods.UQWSym20.G_HF, '-p', 'Color', [0.85 0.33 0.10], 'LineWidth', 2.0, 'DisplayName', 'UQWSym20');
    plot(qg, mq.methods.UQWSym20_MU.G_HF, ':d', 'Color', [0.64 0.08 0.18], 'LineWidth', 1.8, 'DisplayName', 'UQWSym20-MU');
    xline(V.blind_q_eff_zero_well_leak.Q_eff_ols, 'b--', 'Blind Q_{eff}');
    xlabel('Nominal Q'); ylabel('G_{HF} [18-24 Hz] (ratio)'); title('(b) High-Frequency Gain vs Q'); legend('Location','northeast','FontSize',8);
    exportgraphics(fig, fullfile(fig_dir, 'fig5_volve25_multi_q_sweep.png'), 'Resolution', 300); close(fig);
end

%% Fig 6: Volve 4-45 Hz 248-Shot True 2D SoftDSA_Bent_v2 Sections + Independent Split-Half HF Coherence
v45_mat = 'D:\tmp_uqrtm_p2_geophysics_20261207\volve45_248\volve45_248_p2_plot_sections.mat';
v45_fn  = fullfile(res_dir, 'volve45_248_p2_fulldepth.json');
if isfile(v45_mat) && isfile(v45_fn)
    S = load(v45_mat); V45 = jsondecode(fileread(v45_fn));
    iz_z = S.z_in >= 2450 & S.z_in <= 3300; ix_z = S.x_in >= -2200 & S.x_in <= 600;
    fig = figure('Position', [100 100 1300 720], 'Color', 'w');
    pp = {{S.plot_imgs_120.R0_Eq,'(a) SoftDSA-Bent-v2 R0\_Eq'}, ...
          {S.plot_imgs_qeff.UQWSym20, sprintf('(b) UQWSym20 (Blind Q=%.0f)', V45.blind_q_eff_full.Q_eff_ols)}, ...
          {S.plot_imgs_120.UQWSym20,'(c) UQWSym20 (Q=120 stress)'}};
    for ip = 1:3
        ax = subplot(2,2,ip); A = double(pp{ip}{1}(iz_z, ix_z)); cl = prctile(abs(A(:)), 99);
        imagesc(S.x_in(ix_z), S.z_in(iz_z), A, [-cl cl]); colormap(ax, gray);
        xlabel('x (m)'); ylabel('z (m)'); title(pp{ip}{2});
    end
    subplot(2,2,4); hold on; grid on;
    ms = V45.m_rel; psh = V45.split_half_indep_Q120.paired;
    plot(ms, psh.SoftDSA_Bent_v2_IQ70_25_248.coh_hf, 'k:^', 'LineWidth', 1.3, 'DisplayName', 'IQ70');
    plot(ms, psh.SoftDSA_Bent_v2_W1b_25_248.coh_hf, 'k--s', 'LineWidth', 1.4, 'DisplayName', 'W1b');
    plot(ms, psh.SoftDSA_Bent_v2_W1b20_25_248.coh_hf, 'k-d', 'LineWidth', 1.6, 'DisplayName', 'W1b20');
    plot(ms, psh.SoftDSA_Bent_v2_UQW1b_25_248.coh_hf, '-o', 'Color', [0.00 0.45 0.74], 'LineWidth', 2.0, 'DisplayName', 'UQW1b');
    plot(ms, psh.SoftDSA_Bent_v2_UQWSym20_25_248.coh_hf, '-p', 'Color', [0.85 0.33 0.10], 'LineWidth', 2.1, 'DisplayName', 'UQWSym20');
    xlabel('Q Scale Factor m (Q=120 nominal)'); ylabel('Paired Split-Half HF Coh [28-40 Hz]');
    title('(d) Independent-Half Paired Repeatability'); legend('Location','southeast','FontSize',8);
    exportgraphics(fig, fullfile(fig_dir, 'fig6_volve45_248_sections_and_sh.png'), 'Resolution', 300); close(fig);
end
fprintf('Generated P2 300-DPI PNG figures in %s\n', fig_dir);
end
