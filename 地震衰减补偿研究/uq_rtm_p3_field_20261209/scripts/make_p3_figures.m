function make_p3_figures()
% Publication-grade 300-DPI PNG figures for UQ-RTM P3 Multi-Field Validation
% (uq_rtm_p3_field_20261209). Reads raw JSONs & compact plot_sections.mat on D:\.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir), mkdir(fig_dir); end
d_base = 'D:\tmp_uqrtm_p3_field_20261209';
set(0, 'DefaultFigureVisible', 'off');

%% ---- Fig 1: 7-Well Blue-Reflectivity beta_c + 4-Well VSP Q + Reconciliation ----
wv = jsondecode(fileread(fullfile(res_dir, 'p3_well_vsp_synthesis.json')));
f1 = figure('Position', [50 50 1350 480], 'Color', 'w');

subplot(1,3,1); hold on; grid on; box on;
lbls = {'Volve F-1A','Volve F-11A','Volve F-1B','VG W4 (full)','VG W4 (anc)','VG W4 (res)','VG W5 (deepAI)'};
wdata = { ...
    wv.wells.Volve_F_1A.beta_time_1ms.x6_45Hz, ...
    wv.wells.Volve_F_11A.beta_time_1ms.x6_45Hz, ...
    wv.wells.Volve_F_1B.beta_time_1ms.x6_45Hz, ...
    wv.wells.Viking_Well4.segments.full_1012_3114m.beta_time_1ms.x6_45Hz, ...
    wv.wells.Viking_Well4.segments.shallow_anc_1012_1650m.beta_time_1ms.x6_45Hz, ...
    wv.wells.Viking_Well4.segments.deep_res_2200_3114m.beta_time_1ms.x6_45Hz, ...
    wv.wells.Viking_Well5.segments.deep_AI_3184_3762m.beta_time_1ms.x6_45Hz};
yv = 1:numel(lbls);
for i = 1:numel(lbls)
    d = wdata{i};
    if isempty(d.slope_ols) || ~isfinite(d.slope_ols), continue; end
    errorbar(d.slope_ols, yv(i), 0, 0, d.slope_ols - d.ci95(1), d.ci95(2) - d.slope_ols, 'o', ...
        'Color', [0.10 0.38 0.68], 'MarkerFaceColor', [0.10 0.38 0.68], 'LineWidth', 1.4, 'CapSize', 5);
end
xline(0, '--k', 'White'); xline(0.28, ':r', '0.28', 'LineWidth', 1.2);
set(gca, 'YTick', yv, 'YTickLabel', lbls, 'YDir', 'reverse', 'FontSize', 9);
xlabel('Amplitude Spectral Exponent \beta_c (6-45 Hz, 95% CI)');
title('(a) Real North Sea Well-Log \beta_c');

subplot(1,3,2); hold on; grid on; box on;
vj = jsondecode(fileread('D:\ChatGPT\研究\地震衰减补偿研究\field_vsp_f15a_20261113\results\vsp_q2.json'));
t15 = vj.t; ts15 = vj.x15_100 * 1e3;
plot(t15(vj.tvd < 2600), ts15(vj.tvd < 2600), '.', 'Color', [0.15 0.55 0.35], 'MarkerSize', 8, 'DisplayName', 'Volve F-15A VSP (15-100Hz)');
% Overlay Viking well4/5/7.Q cumulative t* = t1w/Q (shifted to 0 at shallowest for slope comparison)
cols_v = {[0.80 0.25 0.20], [0.12 0.35 0.72], [0.65 0.40 0.10]};
qfiles = {'well4.Q','well5.Q','well7.Q'};
qnames = {'Viking W4.Q','Viking W5.Q','Viking W7.Q'};
for k = 1:3
    qa = read_viking_q_m(fullfile(d_base, 'viking_line12', 'wells_extracted', qfiles{k}));
    plot(qa(:,2), (qa(:,2)./qa(:,4) - qa(1,2)/qa(1,4))*1e3, '-', 'Color', cols_v{k}, 'LineWidth', 1.7, 'DisplayName', qnames{k});
end
xlabel('One-Way Traveltime (s)'); ylabel('Relative One-Way \Deltat^* (ms)');
title('(b) Four Independent VSP Q Profiles');
legend('Location', 'northwest', 'FontSize', 7.5);

subplot(1,3,3); hold on; grid on; box on;
bgrid = linspace(-0.1, 0.8, 120);
for ic = 1:2
    if ic == 1
        rc = wv.p2_volve_reconciliation.Volve_5081_4_25Hz; ff = 6:0.25:23; nm = 'Volve 5081 (4-25 Hz)'; cc = [0.15 0.42 0.75];
    else
        rc = wv.p2_volve_reconciliation.Volve_5081_4_45Hz; ff = 6:0.25:38; nm = 'Volve 5081 (4-45 Hz)'; cc = [0.80 0.28 0.18];
    end
    sl_lf = cov(ff, log(ff), 1); sl_lf = sl_lf(1,2) / var(ff, 1);
    iq = (1/rc.Q_eff_ols) + (bgrid * sl_lf) / (pi * rc.dt_res_q0_ms * 1e-3 * rc.q0);
    qc = min(max(1 ./ max(iq, 1e-6), 30), 600);
    plot(bgrid, qc, 'Color', cc, 'LineWidth', 2.0, 'DisplayName', nm);
end
fill([-0.1 0.8 0.8 -0.1], [61 61 88 88], [0.2 0.7 0.4], 'FaceAlpha', 0.18, 'EdgeColor', 'none', 'DisplayName', 'F-15A VSP Q (61-88)');
yline(120, '--k', 'Q=120'); xline(0.28, ':r', '\beta_c=0.28');
ylim([30 400]); xlim([-0.1 0.8]);
xlabel('Net Blue-Reflectivity Exponent \beta_c'); ylabel('Color-Corrected Q_{corr}');
title('(c) Reflection Q_{eff} vs VSP Q');
legend('Location', 'northeast', 'FontSize', 7.5);
exportgraphics(f1, fullfile(fig_dir, 'fig1_north_sea_beta_and_vsp_q.png'), 'Resolution', 300);
close(f1);

%% ---- Figs 2, 3, 4: Section Comparisons for volve5065, viking_w4, viking_w5 ----
plot_line_fig(d_base, res_dir, fig_dir, 'volve5065', 'fig2_volve5065_sections_and_crosscable.png', ...
    'Volve Parallel OBC Cable dline=5065 (248 shots, 4-25 Hz, \Deltay=340.5 m)', [1.4 3.4], [-2.5 1.5], -1.16);
plot_line_fig(d_base, res_dir, fig_dir, 'viking_w4', 'fig3_viking_w4_sections_and_tie.png', ...
    'Viking Graben Line 12 — Window A @ Well 4 (CDP 808, 8-35 Hz, Towed Streamer)', [0.8 3.3], [10.3 13.1], 11.706);
plot_line_fig(d_base, res_dir, fig_dir, 'viking_w5', 'fig4_viking_w5_sections_and_tie.png', ...
    'Viking Graben Line 12 — Window B @ Well 5 (CDP 1572, 8-35 Hz, Towed Streamer)', [0.8 3.8], [19.85 22.65], 21.256);

%% ---- Fig 5: Cross-Survey Independent Split-Half HF, Stepped Cap/Bayes & 4-Geom Comparison ----
j65 = jsondecode(fileread(fullfile(res_dir, 'p3_volve5065_fulldepth.json')));
jw4 = jsondecode(fileread(fullfile(res_dir, 'p3_viking_w4_fulldepth.json')));
jw5 = jsondecode(fileread(fullfile(res_dir, 'p3_viking_w5_fulldepth.json')));
j45 = jsondecode(fileread('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\results\volve45_248_p2_fulldepth.json'));

f5 = figure('Position', [50 50 1400 460], 'Color', 'w');
snames = {'Volve 5081\newline4-45 Hz (P2)','Volve 5065\newline4-25 Hz (P3)','Viking W4\newline8-35 Hz (P3)','Viking W5\newline8-35 Hz (P3)'};

subplot(1,3,1); hold on; grid on; box on;
mat_op = zeros(4, 6); % R0_Eq, IQ70, W1b, W1b20, UQW1b, UQWSym20
s45 = j45.split_half_indep_Q120.paired;
mat_op(1,:) = [s45.SoftDSA_Bent_v2_R0_Eq_248.coh_hf(1), s45.SoftDSA_Bent_v2_IQ70_25_248.coh_hf(1), ...
               s45.SoftDSA_Bent_v2_W1b_25_248.coh_hf(1), s45.SoftDSA_Bent_v2_W1b20_25_248.coh_hf(1), ...
               s45.SoftDSA_Bent_v2_UQW1b_25_248.coh_hf(1), s45.SoftDSA_Bent_v2_UQWSym20_25_248.coh_hf(1)];
js_arr = {j65, jw4, jw5};
for k = 1:3
    sp = js_arr{k}.split_half_indep_Qnom.paired;
    mat_op(k+1,:) = [sp.SoftDSA_Bent_v2_R0_Eq.coh_hf(1), sp.SoftDSA_Bent_v2_IQ70.coh_hf(1), ...
                     sp.SoftDSA_Bent_v2_W1b.coh_hf(1), sp.SoftDSA_Bent_v2_W1b20.coh_hf(1), ...
                     sp.SoftDSA_Bent_v2_UQW1b.coh_hf(1), sp.SoftDSA_Bent_v2_UQWSym20.coh_hf(1)];
end
b1 = bar(mat_op, 'grouped');
cc_op = [0.55 0.55 0.55; 0.85 0.35 0.30; 0.90 0.62 0.15; 0.25 0.68 0.55; 0.20 0.48 0.82; 0.10 0.22 0.58];
for j = 1:6, b1(j).FaceColor = cc_op(j,:); end
set(gca, 'XTick', 1:4, 'XTickLabel', snames, 'FontSize', 8.5);
ylabel('Independent Split-Half Paired HF CC (m=0.6)');
ylim([max(0, min(mat_op(:)) - 0.08), 1.0]);
legend({'R0\_Eq','IQ70','W1b','W1b20','UQW1b','UQWSym20'}, 'Location', 'southoutside', 'NumColumns', 3, 'FontSize', 7.5);
title('(a) Operator Repeatability (m=0.6, Q_{nom})');

subplot(1,3,2); hold on; grid on; box on;
d_cap = mat_op(:,4) - mat_op(:,3);
d_bay = mat_op(:,6) - mat_op(:,4);
b2 = bar([d_cap, d_bay], 'stacked');
b2(1).FaceColor = [0.25 0.68 0.55]; b2(2).FaceColor = [0.10 0.22 0.58];
yline(0, '-k');
set(gca, 'XTick', 1:4, 'XTickLabel', snames, 'FontSize', 8.5);
ylabel('\Delta HF CC Relative to W1b (m=0.6)');
legend({'W1b \rightarrow W1b20 (s20 cap)','W1b20 \rightarrow UQWSym20 (Bayes \alpha=0.5)'}, 'Location', 'southoutside', 'FontSize', 7.5);
title('(b) Stepped Marginal Attribution');

subplot(1,3,3); hold on; grid on; box on;
mat_g = zeros(3, 4); % str, sstr, sc18, sb2 on 3 NEW lines
for k = 1:3
    sp = js_arr{k}.split_half_indep_Qnom.paired;
    mat_g(k,:) = [sp.DSA_Str_UQWSym20.coh_hf(1), sp.SoftDSA_Str_UQWSym20.coh_hf(1), ...
                  sp.SoftDSA_Str_Cone18_UQWSym20.coh_hf(1), sp.SoftDSA_Bent_v2_UQWSym20.coh_hf(1)];
end
b3 = bar(mat_g, 'grouped');
cc_g = [0.65 0.65 0.65; 0.85 0.45 0.20; 0.25 0.68 0.55; 0.10 0.28 0.65];
for j = 1:4, b3(j).FaceColor = cc_g(j,:); end
set(gca, 'XTick', 1:3, 'XTickLabel', snames(2:4), 'FontSize', 8.5);
ylabel('Independent Split-Half Paired HF CC (m=0.6)');
ylim([max(0, min(mat_g(:)) - 0.05), min(1.0, max(mat_g(:)) + 0.03)]);
legend({'DSA\_Str','SoftDSA\_Str','SoftDSA\_Str\_Cone18','SoftDSA\_Bent\_v2'}, 'Location', 'southoutside', 'NumColumns', 2, 'FontSize', 7.5);
title('(c) Orthogonal Geometry Comparison (P3)');

exportgraphics(f5, fullfile(fig_dir, 'fig5_cross_survey_splithalf_and_geom.png'), 'Resolution', 300);
close(f5);
fprintf('Saved all 5 300-DPI P3 figures in %s\n', fig_dir);
end

function plot_line_fig(d_base, res_dir, fig_dir, tag, out_png, ttl, z_lim_km, x_lim_km, well_x_km)
S = load(fullfile(d_base, tag, [tag '_plot_sections.mat']));
J = jsondecode(fileread(fullfile(res_dir, ['p3_' tag '_fulldepth.json'])));
xkm = S.x_in / 1e3; zkm = S.z_in / 1e3;
iz = find(zkm >= z_lim_km(1) & zkm <= z_lim_km(2));
ix = find(xkm >= x_lim_km(1) & xkm <= x_lim_km(2));
fg = figure('Position', [40 40 1500 760], 'Color', 'w');
sgtitle(ttl, 'FontSize', 12, 'FontWeight', 'bold');

subplot(2,3,1);
imagesc(xkm(ix), zkm(iz), S.vmig_plot(iz, ix)/1e3); colorbar; colormap(gca, parula);
hold on; xline(well_x_km, '--w', 'LineWidth', 1.2);
xlabel('x (km)'); ylabel('Depth (km)'); title('Migration V_p (km/s)');

panels = { ...
    {2, 'RAW_R0', 'RAW R_0 (Unweighted)'}, ...
    {3, 'SoftDSA_Bent_v2_R0_Eq', 'SoftDSA\_Bent\_v2 R_0 Eq'}, ...
    {4, 'SoftDSA_Bent_v2_W1b_m06', 'W1b (m=0.6, Q_{nom})'}, ...
    {5, 'SoftDSA_Bent_v2_UQWSym20_m06', 'UQWSym20 (m=0.6, Q_{nom})'}};
for ip = 1:numel(panels)
    pp = panels{ip};
    subplot(2,3,pp{1});
    A = double(S.pimgs_qnom.(pp{2})(iz, ix));
    cl = prctile(abs(A(:)), 98.5); if cl <= 0, cl = 1; end
    imagesc(xkm(ix), zkm(iz), A, [-cl cl]); colormap(gca, gray);
    hold on; xline(well_x_km, '--r', 'LineWidth', 1.0);
    xlabel('x (km)'); ylabel('Depth (km)'); title(pp{3}, 'FontSize', 9.5);
end

subplot(2,3,6); hold on; grid on; box on;
f = J.f(:)'; sp = J.suite_Qeff_ols.spec_res;
plot(f, log(max(sp.SoftDSA_Bent_v2_R0_Eq, 1e-30)), 'k-', 'LineWidth', 1.6, 'DisplayName', 'R0\_Eq');
plot(f, log(max(sp.SoftDSA_Bent_v2_W1b20, 1e-30)), '--', 'Color', [0.2 0.65 0.5], 'LineWidth', 1.4, 'DisplayName', 'W1b20');
plot(f, log(max(sp.SoftDSA_Bent_v2_UQWSym20, 1e-30)), '-', 'Color', [0.1 0.28 0.72], 'LineWidth', 1.7, 'DisplayName', 'UQWSym20');
xlabel('Frequency (Hz)'); ylabel('ln(Reservoir RMS Amp)');
qe = J.blind_q_eff_full;
title(sprintf('Q_{eff}=%.0f (R^2=%.2f)', qe.Q_eff_ols, qe.r2_ols), 'FontSize', 9.5);
legend('Location', 'best', 'FontSize', 8);

exportgraphics(fg, fullfile(fig_dir, out_png), 'Resolution', 300);
close(fg);
end

function a = read_viking_q_m(fn)
lines = splitlines(fileread(fn));
sep = find(contains(lines, '____'), 1, 'last');
rows = [];
for i = (sep+1):numel(lines)
    v = sscanf(lines{i}, '%f');
    if numel(v) == 4, rows(end+1, :) = v'; end %#ok<AGROW>
end
[~, o] = sort(rows(:,1)); a = rows(o, :);
end
