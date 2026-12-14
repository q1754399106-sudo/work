function make_p4_figures()
% Publication-Grade 300-DPI Figure Suite for UQ-RTM P4 Onshore Land Validation (5 figures)
% Clean legend hygiene: 'HandleVisibility','off' on all xline/yline/box overlays (no data1/data2!).
% Clean spectral axes: mask out zero-tapered endpoint freqs (W_taper > 0.05) before log plotting!
fprintf('STARTED make_p4_figures\n'); drawnow;
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir), mkdir(fig_dir); end
base_tmp = 'D:\tmp_uqrtm_p4_land_20261209';

j301 = jsondecode(fileread(fullfile(res_dir, 'p4_utah_l301_fulldepth.json')));
j302 = jsondecode(fileread(fullfile(res_dir, 'p4_utah_l302_fulldepth.json')));
w58  = jsondecode(fileread(fullfile(res_dir, 'p4_well58_32_ref.json')));
s301 = load(fullfile(base_tmp, 'utah_l301', 'utah_l301_plot_sections.mat'));
s302 = load(fullfile(base_tmp, 'utah_l302', 'utah_l302_plot_sections.mat'));

%% ---- FIG 1: Utah FORGE Onshore Geometry, Vp (flood removed) & Zero-AGC Shot Prep QC ----
gm = load(fullfile(base_tmp, 'p4_geometry_map.mat'));
q1 = load(fullfile(base_tmp, 'utah_l301', 'qc_gather_prep.mat'));
q2 = load(fullfile(base_tmp, 'utah_l302', 'qc_gather_prep.mat'));
f1 = figure('Visible', 'off', 'Color', 'w', 'Position', [30 30 1650 960]);
tlo = tiledlayout(f1, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) UTM map
ax = nexttile(tlo, 1); hold(ax, 'on');
plot(ax, gm.l301_rec_e/1e3, gm.l301_rec_n/1e3, 'b-', 'LineWidth', 2.2, 'DisplayName', 'Line 301 (80 shots)');
plot(ax, gm.l302_rec_e/1e3, gm.l302_rec_n/1e3, 'r-', 'LineWidth', 2.2, 'DisplayName', 'Line 302 (84 shots)');
plot(ax, gm.w58_32_e/1e3, gm.w58_32_n/1e3, 'k^', 'MarkerSize', 9, 'MarkerFaceColor', [1 0.8 0], 'DisplayName', 'Well 58-32 (ref only)');
text(ax, gm.w58_32_e/1e3, gm.w58_32_n/1e3 - 0.32, sprintf('2.69 km / 2.41 km\noff-line'), 'HorizontalAlignment', 'center', 'FontSize', 7.5);
xlabel(ax, 'UTM 12N Easting (km)'); ylabel(ax, 'Northing (km)');
title(ax, sprintf('(a) Utah FORGE Map (gap %.2f km)', gm.min_gap_m/1e3), 'FontSize', 9.5);
legend(ax, 'Location', 'south', 'FontSize', 7.2); grid(ax, 'on'); axis(ax, 'padded');

% (b) Line 301 Vp with topography & windows
plot_vp_panel(nexttile(tlo, 2), s301, j301, '(b) Line 301 V_p (\Delta z=78.3 m)');
% (c) Line 301 raw shot (10-35 Hz trace-norm)
plot_shot_panel(nexttile(tlo, 3), q1.off_signed, q1.dt, double(q1.D_raw), true, '(c) L301 Raw Shot (10–35 Hz)');
% (d) Line 301 cleaned shot
plot_shot_panel(nexttile(tlo, 4), q1.off_signed, q1.dt, double(q1.D_clean), false, '(d) L301 Cleaned (Zero-AGC)');

% (e) Line 301 vs 302 elevation profiles
ax = nexttile(tlo, 5); hold(ax, 'on');
plot(ax, s301.x_in/1e3, 1800.0 - double(s301.z_surf_in), 'b-', 'LineWidth', 1.8, 'DisplayName', 'Line 301 (datum 1800 m)');
plot(ax, s302.x_in/1e3, 2100.0 - double(s302.z_surf_in), 'r-', 'LineWidth', 1.8, 'DisplayName', 'Line 302 (datum 2100 m)');
xlabel(ax, 'Along-Line Distance x (km)'); ylabel(ax, 'Surface Elevation (m asl)');
title(ax, '(e) True Surface Topography', 'FontSize', 9.5);
legend(ax, 'Location', 'best', 'FontSize', 7.5); grid(ax, 'on');

% (f) Line 302 Vp with topography & windows
plot_vp_panel(nexttile(tlo, 6), s302, j302, '(f) Line 302 V_p (\Delta z=258.4 m)');
% (g) Line 302 raw shot
plot_shot_panel(nexttile(tlo, 7), q2.off_signed, q2.dt, double(q2.D_raw), true, '(g) L302 Raw Shot (10–35 Hz)');
% (h) Line 302 cleaned shot
plot_shot_panel(nexttile(tlo, 8), q2.off_signed, q2.dt, double(q2.D_clean), false, '(h) L302 Cleaned (Zero-AGC)');

exportgraphics(f1, fullfile(fig_dir, 'fig1_p4_land_acquisition_and_prep_qc.png'), 'Resolution', 300);
close(f1);

%% ---- FIG 2 & FIG 3: Full-Depth Sections, Masked Spectrum & Split-Half (L301 & L302) ----
make_line_fig(s301, j301, 'Utah FORGE Line 301 (Milford Valley Basin)', fullfile(fig_dir, 'fig2_p4_utah_l301_fulldepth.png'));
make_line_fig(s302, j302, 'Utah FORGE Line 302 (Mineral Mountains Flank)', fullfile(fig_dir, 'fig3_p4_utah_l302_fulldepth.png'));

%% ---- FIG 4: 5-Geometry Orthogonal Ablation, indep vs share, Multi-Q & 8-Block CV ----
f4 = figure('Visible', 'off', 'Color', 'w', 'Position', [30 30 1600 860]);
tlo = tiledlayout(f4, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
for row = 1:2
    if row == 1, dj = j301; tg = 'L301'; else, dj = j302; tg = 'L302'; end
    off = (row - 1) * 4;

    % (1) 4-geom paired HF m=0.6 (indep vs share)
    ax = nexttile(tlo, off + 1);
    gl = {'str', 'sstr', 'sc18', 'sb2'};
    gp = {'DSA_Str', 'SoftDSA_Str', 'SoftDSA_Str_Cone18', 'SoftDSA_Bent_v2'};
    vi = arrayfun(@(i) first_v(dj.split_half_indep_Qnom.paired.([gp{i} '_UQWSym20']).coh_hf), 1:4);
    vs = arrayfun(@(i) first_v(dj.split_half_shared_Qnom.paired.([gp{i} '_UQWSym20']).coh_hf), 1:4);
    b = bar(ax, 1:4, [vi(:), vs(:)]);
    b(1).FaceColor = [0.18 0.44 0.72]; b(2).FaceColor = [0.62 0.78 0.92];
    set(ax, 'XTick', 1:4, 'XTickLabel', {'Str', 'SoftStr', 'Cone18', 'BentV2'}, 'FontSize', 8);
    ylabel(ax, 'Paired HF Coh (m=0.6)');
    title(ax, sprintf('%s: Geom Ablation (Q=100)', tg), 'FontSize', 9.2);
    legend(ax, {'Indep prior', 'Shared prior'}, 'Location', 'south', 'FontSize', 7.0);
    ylo = max(0, min([vi, vs]) - 0.03); yhi = min(1.0, max([vi, vs]) + 0.015);
    if yhi > ylo, ylim(ax, [ylo yhi]); end
    grid(ax, 'on');

    % (2) 5-geom Smile % (m=1)
    ax = nexttile(tlo, off + 2);
    gp5 = {'RAW_R0', 'DSA_Str_UQWSym20', 'SoftDSA_Str_UQWSym20', 'SoftDSA_Str_Cone18_UQWSym20', 'DSA_Bent_v2_UQWSym20', 'SoftDSA_Bent_v2_UQWSym20'};
    sm5 = zeros(1, 6);
    sm5(1) = dj.suite_Qnom.methods.RAW_R0.Smile_Frac_mean * 100;
    for i = 2:6, sm5(i) = nth_v(dj.suite_Qnom.methods.(gp5{i}).Smile_Frac, 3) * 100; end
    bar(ax, 1:6, sm5, 'FaceColor', [0.82 0.36 0.24]);
    set(ax, 'XTick', 1:6, 'XTickLabel', {'RAW', 'Str', 'SStr', 'C18', 'B2', 'SB2'}, 'FontSize', 7.5);
    ylabel(ax, 'Overburden Smile (%)');
    title(ax, sprintf('%s: Steep Smile%% (m=1)', tg), 'FontSize', 9.2);
    grid(ax, 'on');

    % (3) Multi-Q G_HF sweep
    ax = nexttile(tlo, off + 3); hold(ax, 'on');
    qg = dj.multi_Q_sweep.Q_grid; mq = dj.multi_Q_sweep.methods;
    plot(ax, qg, mq.IQ70.G_HF, 'k--', 'LineWidth', 1.2, 'DisplayName', 'IQ70');
    plot(ax, qg, mq.W1b.G_HF, 'r-o', 'MarkerSize', 3.5, 'LineWidth', 1.2, 'DisplayName', 'W1b');
    plot(ax, qg, mq.W1b20.G_HF, 'm-s', 'MarkerSize', 3.5, 'LineWidth', 1.2, 'DisplayName', 'W1b20');
    plot(ax, qg, mq.UQW1b.G_HF, 'c-^', 'MarkerSize', 3.5, 'LineWidth', 1.2, 'DisplayName', 'UQW1b');
    plot(ax, qg, mq.UQWSym20.G_HF, 'b-d', 'MarkerSize', 4.0, 'LineWidth', 1.8, 'DisplayName', 'UQWSym20');
    xline(ax, 100, ':k', 'HandleVisibility', 'off');
    yline(ax, 1.0, ':k', 'HandleVisibility', 'off');
    xlabel(ax, 'Assumed Q'); ylabel(ax, 'Target HF Gain G_{HF} (\times)');
    title(ax, sprintf('%s: Multi-Q Gain Sweep', tg), 'FontSize', 9.2);
    legend(ax, 'Location', 'northeast', 'FontSize', 6.8); grid(ax, 'on');

    % (4) 8-block spatial CV 1000/Q_indiv
    ax = nexttile(tlo, off + 4); hold(ax, 'on');
    cv = dj.spatial_8block_cv;
    iq_blk = 1000.0 ./ cv.blk_Q_indiv;
    bar(ax, 1:cv.n_blocks, iq_blk, 'FaceColor', [0.28 0.62 0.45]);
    yline(ax, cv.jackknife_invq1000_mean, 'r-', 'LineWidth', 1.5, 'DisplayName', sprintf('JK %.2f\\pm%.2f', cv.jackknife_invq1000_mean, cv.jackknife_invq1000_se));
    yline(ax, 10.0, 'k--', 'LineWidth', 1.1, 'DisplayName', 'LSNS Q=100');
    xlabel(ax, 'Lateral Block Index'); ylabel(ax, '1000 / Q_{eff}');
    title(ax, sprintf('%s: 8-Block Spatial CV', tg), 'FontSize', 9.2);
    legend(ax, 'Location', 'best', 'FontSize', 7.0); grid(ax, 'on');
end
exportgraphics(f4, fullfile(fig_dir, 'fig4_p4_onshore_ablations_and_multiq.png'), 'Resolution', 300);
close(f4);

%% ---- FIG 5: Cross-Survey Marine (P2+P3) vs Onshore Land (P4) Scorecard + Well beta_c ----
p3_dir = 'c:\Users\qq175\Downloads\研究\uq_rtm_p3_field_20261209\results';
v65 = jsondecode(fileread(fullfile(p3_dir, 'p3_volve5065_fulldepth.json')));
vw4 = jsondecode(fileread(fullfile(p3_dir, 'p3_viking_w4_fulldepth.json')));
vw5 = jsondecode(fileread(fullfile(p3_dir, 'p3_viking_w5_fulldepth.json')));
p3w = jsondecode(fileread(fullfile(p3_dir, 'p3_well_vsp_synthesis.json')));

ds_list = {v65, vw4, vw5, j301, j302};
ds_lbls = {'Volve 5065\n(OBC)', 'Viking W4\n(Streamer)', 'Viking W5\n(Streamer)', 'Utah L301\n(Land Vib)', 'Utah L302\n(Land Vib)'};
n_ds = numel(ds_list);

f5 = figure('Visible', 'off', 'Color', 'w', 'Position', [30 30 1550 520]);
tlo = tiledlayout(f5, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) Delta indep paired HF m=0.6 relative to W1b
ax = nexttile(tlo, 1);
d_cap = zeros(1, n_ds); d_bay = zeros(1, n_ds);
for i = 1:n_ds
    sm = ds_list{i}.split_half_indep_Qnom.stepped_marginal_hf_m06.paired_sb2;
    d_cap(i) = sm.d_s20_cap;
    d_bay(i) = sm.d_bayes_alpha05;
end
bh = bar(ax, 1:n_ds, [d_cap(:), d_bay(:)], 'stacked');
bh(1).FaceColor = [0.85 0.58 0.22]; bh(2).FaceColor = [0.16 0.45 0.72];
yline(ax, 0, 'k-', 'HandleVisibility', 'off');
set(ax, 'XTick', 1:n_ds, 'XTickLabel', strrep(ds_lbls, '\n', ' '), 'XTickLabelRotation', 20, 'FontSize', 7.8);
ylabel(ax, '\Delta Paired HF Coh vs W1b (m=0.6)');
title(ax, '(a) Marine vs Land Stepped Marginals', 'FontSize', 9.5);
legend(ax, {'s_{20} cap', 'Bayes (\alpha=0.5)'}, 'Location', 'best', 'FontSize', 7.5);
grid(ax, 'on');

% (b) Overburden Smile % RAW -> SoftDSA_Bent_v2
ax = nexttile(tlo, 2);
sr = arrayfun(@(i) ds_list{i}.suite_Qnom.methods.RAW_R0.Smile_Frac_mean * 100, 1:n_ds);
ss = arrayfun(@(i) nth_v(ds_list{i}.suite_Qnom.methods.SoftDSA_Bent_v2_UQWSym20.Smile_Frac, 3) * 100, 1:n_ds);
bs = bar(ax, 1:n_ds, [sr(:), ss(:)]);
bs(1).FaceColor = [0.68 0.68 0.68]; bs(2).FaceColor = [0.16 0.45 0.72];
yline(ax, 15.0, 'r--', 'HandleVisibility', 'off');
set(ax, 'XTick', 1:n_ds, 'XTickLabel', strrep(ds_lbls, '\n', ' '), 'XTickLabelRotation', 20, 'FontSize', 7.8);
ylabel(ax, 'Overburden Steep Smile (%)');
title(ax, '(b) Smile Suppression Across Geometries', 'FontSize', 9.5);
legend(ax, {'RAW\_R0', 'SoftDSA\_Bent\_v2'}, 'Location', 'best', 'FontSize', 7.5);
grid(ax, 'on');

% (c) Well reflectivity spectral color beta_c (6-45 Hz): 7 North Sea marine + Utah FORGE 58-32 land
ax = nexttile(tlo, 3); hold(ax, 'on');
wnms = fieldnames(p3w.wells);
b_lbl = {}; b_val = []; is_land = [];
for i = 1:numel(wnms)
    w = p3w.wells.(wnms{i});
    if isfield(w, 'fine_ai') && isstruct(w.fine_ai) && isfield(w.fine_ai, 'x6_45Hz') && isstruct(w.fine_ai.x6_45Hz)
        b_lbl{end+1} = strrep(wnms{i}, '_', ' '); %#ok<AGROW>
        b_val(end+1) = w.fine_ai.x6_45Hz.beta_c; %#ok<AGROW>
        is_land(end+1) = 0; %#ok<AGROW>
    end
end
b_lbl{end+1} = 'UF 58-32 Full'; b_val(end+1) = w58.intervals_beta_c.full_log_655_2307m.x6_45Hz.beta_c; is_land(end+1) = 1;
b_lbl{end+1} = 'UF 58-32 Gran'; b_val(end+1) = w58.intervals_beta_c.granite_basement_1050_2307m.x6_45Hz.beta_c; is_land(end+1) = 1;
for i = 1:numel(b_val)
    fc = [0.24 0.52 0.78]; if is_land(i) == 1, fc = [0.84 0.37 0.18]; end
    bar(ax, i, b_val(i), 'FaceColor', fc, 'HandleVisibility', 'off');
end
bar(ax, NaN, NaN, 'FaceColor', [0.24 0.52 0.78], 'DisplayName', 'North Sea Marine (AI)');
bar(ax, NaN, NaN, 'FaceColor', [0.84 0.37 0.18], 'DisplayName', 'Utah FORGE Land (Vp)');
yline(ax, 0, 'k-', 'HandleVisibility', 'off');
set(ax, 'XTick', 1:numel(b_lbl), 'XTickLabel', b_lbl, 'XTickLabelRotation', 28, 'FontSize', 7.2);
ylabel(ax, 'Reflectivity Color Slope \beta_c (6–45 Hz)');
title(ax, '(c) Borehole \beta_c: Marine vs Land Ref', 'FontSize', 9.5);
legend(ax, 'Location', 'best', 'FontSize', 7.2);
grid(ax, 'on');

exportgraphics(f5, fullfile(fig_dir, 'fig5_p4_cross_survey_marine_vs_land.png'), 'Resolution', 300);
close(f5);
fprintf('FINISHED make_p4_figures (5 PNGs saved to %s)\n', fig_dir);
end

function v = first_v(x)
if numel(x) > 1, v = double(x(1)); else, v = double(x); end
end

function v = nth_v(x, n)
if numel(x) >= n, v = double(x(n)); else, v = double(x(1)); end
end

function plot_vp_panel(ax, S, dj, ttl)
imagesc(ax, S.x_in/1e3, S.z_in/1e3, double(S.vp_plot));
colormap(ax, turbo); cb = colorbar(ax); cb.Label.String = 'm/s'; cb.FontSize = 7;
caxis(ax, [1200 5400]); hold(ax, 'on');
plot(ax, S.x_in/1e3, double(S.z_surf_in)/1e3, 'k-', 'LineWidth', 1.6, 'HandleVisibility', 'off');
w = dj.windows;
rectangle(ax, 'Position', [w.anc_x(1)/1e3, w.anc_z(1)/1e3, diff(w.anc_x)/1e3, diff(w.anc_z)/1e3], 'EdgeColor', 'w', 'LineStyle', '--', 'LineWidth', 1.1);
rectangle(ax, 'Position', [w.res_x(1)/1e3, w.res_z(1)/1e3, diff(w.res_x)/1e3, diff(w.res_z)/1e3], 'EdgeColor', 'y', 'LineStyle', '-', 'LineWidth', 1.3);
xlabel(ax, 'x (km)'); ylabel(ax, 'z below datum (km)');
title(ax, ttl, 'FontSize', 9.2);
end

function plot_shot_panel(ax, off, dt, D, do_bp, ttl)
[~, nt] = size(D); t = (0:nt-1)*double(dt);
if do_bp
    fr = (0:nt-1)/(nt*double(dt));
    bp = (fr>=10 & fr<=35) | (fr>=1/double(dt)-35 & fr<=1/double(dt)-10);
    D = real(ifft(fft(D, [], 2) .* bp, [], 2));
end
r = sqrt(mean(D(:, t>=0.35 & t<=2.85).^2, 2));
Dn = zeros(size(D)); ok = r > 1e-12;
Dn(ok, :) = D(ok, :) ./ r(ok);
imagesc(ax, double(off)/1e3, t, Dn.');
colormap(ax, gray); caxis(ax, [-2.5 2.5]); ylim(ax, [0 3.0]);
xlabel(ax, 'Offset (km)'); ylabel(ax, 't (s)');
title(ax, ttl, 'FontSize', 9.2);
end

function make_line_fig(S, dj, sup_title, out_png)
f = figure('Visible', 'off', 'Color', 'w', 'Position', [20 20 1680 960]);
tlo = tiledlayout(f, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tlo, sup_title, 'FontSize', 12, 'FontWeight', 'bold');
w = dj.windows;
pn = dj.suite_Qnom; pe = dj.suite_Qeff_ols;
qe = dj.blind_q_eff_full;

plot_sec(nexttile(tlo, 1), S.x_in, S.z_in, S.z_surf_in, double(S.psdm_plot), w, '(a) LSNS 2019 PSDM (Ref Only)');
plot_sec(nexttile(tlo, 2), S.x_in, S.z_in, S.z_surf_in, double(S.pimgs_qnom.RAW_R0), w, ...
    sprintf('(b) RAW\\_R0 (Smile %.1f%%)', pn.methods.RAW_R0.Smile_Frac_mean*100));
plot_sec(nexttile(tlo, 3), S.x_in, S.z_in, S.z_surf_in, double(S.pimgs_qnom.SoftDSA_Bent_v2_R0_Eq), w, ...
    sprintf('(c) SB2 R0\\_Eq (Smile %.1f%%)', pn.methods.SoftDSA_Bent_v2_R0_Eq.Smile_Frac_mean*100));
plot_sec(nexttile(tlo, 4), S.x_in, S.z_in, S.z_surf_in, double(S.pimgs_qnom.SoftDSA_Bent_v2_W1b), w, ...
    sprintf('(d) SB2 W1b Q100 (G_{HF} %.2f\\times)', pn.G_HF.SoftDSA_Bent_v2_W1b));
plot_sec(nexttile(tlo, 5), S.x_in, S.z_in, S.z_surf_in, double(S.pimgs_qnom.SoftDSA_Bent_v2_UQWSym20), w, ...
    sprintf('(e) SB2 UQWSym20 Q100 (G %.2f\\times, Sm %.1f%%)', pn.G_HF.SoftDSA_Bent_v2_UQWSym20, nth_v(pn.methods.SoftDSA_Bent_v2_UQWSym20.Smile_Frac,3)*100));
plot_sec(nexttile(tlo, 6), S.x_in, S.z_in, S.z_surf_in, double(S.pimgs_qeff.SoftDSA_Bent_v2_UQWSym20), w, ...
    sprintf('(f) SB2 UQWSym20 Q_{eff}=%.0f (G %.2f\\times)', qe.Q_eff_ols, pe.G_HF.SoftDSA_Bent_v2_UQWSym20));

% (g) Target ln(RMS Amp) spectra masked to W_taper > 0.05 (NO -69 endpoint spike!)
ax = nexttile(tlo, 7); hold(ax, 'on');
fr = double(S.f_run(:)'); wt = double(S.w_taper(:)');
vis = wt > 0.05;
sp = pe.spec_res;
y_eq = log(max(double(sp.SoftDSA_Bent_v2_R0_Eq), 1e-30));
y_off = mean(y_eq(vis));
plot(ax, fr(vis), y_eq(vis) - y_off, 'k-', 'LineWidth', 1.5, 'DisplayName', 'R0\_Eq');
plot(ax, fr(vis), log(max(double(pn.spec_res.SoftDSA_Bent_v2_UQWSym20(vis)), 1e-30)) - y_off, 'g-', 'LineWidth', 1.3, 'DisplayName', 'Sym20 (Q100)');
plot(ax, fr(vis), log(max(double(sp.SoftDSA_Bent_v2_W1b(vis)), 1e-30)) - y_off, 'r--', 'LineWidth', 1.2, 'DisplayName', 'W1b (Q_{eff})');
plot(ax, fr(vis), log(max(double(sp.SoftDSA_Bent_v2_UQWSym20(vis)), 1e-30)) - y_off, 'b-', 'LineWidth', 1.7, 'DisplayName', sprintf('Sym20 (Q_{eff}=%.0f)', qe.Q_eff_ols));
xline(ax, dj.bands_hz.q_fit(1), ':k', 'HandleVisibility', 'off');
xline(ax, dj.bands_hz.q_fit(2), ':k', 'HandleVisibility', 'off');
xlabel(ax, 'Frequency (Hz)'); ylabel(ax, 'Relative ln(Target RMS)');
title(ax, sprintf('(g) Target Spectrum (\\beta=%+.4f, R^2=%.3f)', qe.beta_ols, qe.r2_ols), 'FontSize', 9.0);
legend(ax, 'Location', 'southwest', 'FontSize', 6.8); grid(ax, 'on');

% (h) Independent & shared paired HF m=0.6 across core operators
ax = nexttile(tlo, 8);
okeys = {'R0_Eq', 'IQ70', 'W1b', 'W1b20', 'UQW1b', 'UQWSym20'};
olbls = {'R0\_Eq', 'IQ70', 'W1b', 'W1b20', 'UQW1b', 'Sym20'};
ci = arrayfun(@(i) first_v(dj.split_half_indep_Qnom.paired.(['SoftDSA_Bent_v2_' okeys{i}]).coh_hf), 1:6);
cs = arrayfun(@(i) first_v(dj.split_half_shared_Qnom.paired.(['SoftDSA_Bent_v2_' okeys{i}]).coh_hf), 1:6);
bb = bar(ax, 1:6, [ci(:), cs(:)]);
bb(1).FaceColor = [0.16 0.45 0.72]; bb(2).FaceColor = [0.64 0.80 0.93];
set(ax, 'XTick', 1:6, 'XTickLabel', olbls, 'XTickLabelRotation', 22, 'FontSize', 7.5);
ylabel(ax, 'Paired HF Coh (m=0.6, Q100)');
sm_bay = dj.split_half_indep_Qnom.stepped_marginal_hf_m06.paired_sb2;
title(ax, sprintf('(h) Split-Half (Bayes %.0f%%)', sm_bay.share_bayes_pct), 'FontSize', 9.0);
legend(ax, {'Indep', 'Shared'}, 'Location', 'south', 'FontSize', 7.0);
ylo = max(0, min([ci, cs]) - 0.04); yhi = min(1.0, max([ci, cs]) + 0.015);
if yhi > ylo, ylim(ax, [ylo yhi]); end
grid(ax, 'on');

exportgraphics(f, out_png, 'Resolution', 300);
close(f);
end

function plot_sec(ax, x_in, z_in, z_surf, img, w, ttl)
wz = find(z_in >= w.anc_z(1) & z_in <= w.res_z(2));
wx = find(x_in >= w.res_x(1) & x_in <= w.res_x(2));
sc = prctile(abs(img(wz, wx)), 98.5, 'all');
if sc <= 0 || ~isfinite(sc), sc = 1.0; end
imagesc(ax, double(x_in)/1e3, double(z_in)/1e3, img);
colormap(ax, gray); caxis(ax, [-sc sc]); hold(ax, 'on');
plot(ax, double(x_in)/1e3, double(z_surf)/1e3, 'r-', 'LineWidth', 1.1, 'HandleVisibility', 'off');
rectangle(ax, 'Position', [w.anc_x(1)/1e3, w.anc_z(1)/1e3, diff(w.anc_x)/1e3, diff(w.anc_z)/1e3], 'EdgeColor', 'c', 'LineStyle', '--', 'LineWidth', 0.9);
rectangle(ax, 'Position', [w.res_x(1)/1e3, w.res_z(1)/1e3, diff(w.res_x)/1e3, diff(w.res_z)/1e3], 'EdgeColor', 'y', 'LineStyle', '-', 'LineWidth', 1.1);
ylim(ax, [0, max(double(z_in))/1e3]);
xlabel(ax, 'x (km)'); ylabel(ax, 'z (km)');
title(ax, ttl, 'FontSize', 8.6);
end
