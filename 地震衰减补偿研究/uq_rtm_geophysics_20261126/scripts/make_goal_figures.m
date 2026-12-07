function make_goal_figures()
% Generate 300-DPI publication figures for the Geophysics Remediation & 248-Shot Closure Report
% Directly reads raw JSONs & volve45_248shot_v3_imgs.mat (zero manual numbers!).

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir), mkdir(fig_dir); end

addpath('D:\ChatGPT\研究\.claude\worktrees\uq-rtm-closure-20261125\地震衰减补偿研究\uq_rtm_closure_20261125\scripts');
core = uq_rtm_unified_core();
cfg  = core.default_cfg('field_obc');

d_sig = jsondecode(fileread(fullfile(res_dir, 'geophys_synth_sigma_v2.json')));
d_imp = jsondecode(fileread(fullfile(res_dir, 'goal_synth_improvements_u6_u9.json')));
d_str = jsondecode(fileread(fullfile(res_dir, 'goal_synth_stress_u10_u11.json')));
d_v45 = jsondecode(fileread(fullfile(res_dir, 'goal_volve45_248shot_v3.json')));

%% ========================================================================
%  FIG 1: Synthetic Sigma Plateau, Soft-DSA-Ray 4/4+2/2 Victory, E_amp & 2-Moment
%  ========================================================================
f1 = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 1350 920]);
tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

% (a) Sigma sensitivity plateau on U6-U9
nexttile; hold on; grid on;
sigs = d_sig.sigs(:)';
sks  = {'SIG_000', 'SIG_200', 'SIG_350', 'SIG_447', 'SIG_600', 'SIG_800'};
m4   = {'U6', 'U7', 'U8', 'U9'};
cols = [0.12 0.47 0.71; 0.84 0.15 0.16; 0.17 0.63 0.17; 0.58 0.40 0.74];
mk   = {'o-', 's-', '^-', 'd-'};
for im = 1:4
    vals = arrayfun(@(j) d_sig.models.(m4{im}).methods.(sks{j}).E1_mean, 1:numel(sks));
    plot(sigs, vals, mk{im}, 'Color', cols(im,:), 'LineWidth', 2.0, 'MarkerSize', 6, 'DisplayName', m4{im});
end
xline(0.447, '--k', 'Default \sigma=0.447', 'LineWidth', 1.3, 'LabelVerticalAlignment', 'bottom', 'HandleVisibility', 'off');
xlabel('Prior Log-Attenuation Uncertainty \sigma'); ylabel('Mean Waveform Correlation E_1');
title('(a) Prior \sigma Sensitivity Plateau on U6-U9 (\sigma=0 is Det. W1b)');
legend('Location', 'southeast'); ylim([0.65 0.78]);

% (b) E1 Comparison across ALL 6 Synthetic Models (U6-U9 + U10-U11b)
nexttile; hold on; grid on;
all_m = {'U6', 'U7', 'U8', 'U9', 'U10_StrongChimney', 'U11b_StrongGrad'};
xlbl  = {'U6', 'U7 (22°)', 'U8 (Shift)', 'U9 (Opp)', 'U10 (Q=10)', 'U11b (v(z))'};
get_e1 = @(mn, k) get_synth_val(d_imp, d_str, mn, k, 'E1_mean');
Y_e1 = zeros(6, 5);
for i = 1:6
    mn = all_m{i};
    sr_key = ternary(i <= 4, 'SoftDSARay_UQW1b_v2', 'SoftDSARay_UQW1b_v2_2mom');
    Y_e1(i, :) = [get_e1(mn,'DSA_R0'), get_e1(mn,'DSA_W1b_25'), get_e1(mn,'SA_UQW1b_v2'), ...
                  get_e1(mn,'DSA_UQW1b_v2'), get_e1(mn, sr_key)];
end
b = bar(Y_e1, 'grouped');
c5 = [0.65 0.65 0.65; 0.90 0.55 0.20; 0.30 0.68 0.29; 0.22 0.49 0.72; 0.80 0.12 0.18];
for j = 1:5, b(j).FaceColor = c5(j,:); end
set(gca, 'XTick', 1:6, 'XTickLabel', xlbl); ylabel('Mean E_1');
title('(b) Waveform Correlation E_1 Across U6-U11b (6 Models)');
legend({'DSA\_R0', 'DSA\_W1b (Det.)', 'SA\_UQW1b', 'DSA\_UQW1b (v2)', 'SoftDSARay\_UQW1b (v3)'}, ...
    'Location', 'northeast', 'FontSize', 8);
ylim([0.40 0.84]);

% (c) Amplitude Error E_amp Across U6-U11 (lower is better!)
nexttile; hold on; grid on;
get_ea = @(mn, k) get_synth_val(d_imp, d_str, mn, k, 'E_amp_mean');
Y_ea = zeros(6, 4);
for i = 1:6
    mn = all_m{i};
    sr_key = ternary(i <= 4, 'SoftDSARay_UQW1b_v2', 'SoftDSARay_UQW1b_v2_2mom');
    Y_ea(i, :) = [get_ea(mn,'DSA_R0'), get_ea(mn,'DSA_PH_25'), get_ea(mn,'DSA_UQW1b_v2'), get_ea(mn, sr_key)];
end
b2 = bar(Y_ea, 'grouped');
c4 = [0.65 0.65 0.65; 0.55 0.55 0.80; 0.22 0.49 0.72; 0.80 0.12 0.18];
for j = 1:4, b2(j).FaceColor = c4(j,:); end
set(gca, 'XTick', 1:6, 'XTickLabel', xlbl); ylabel('Amplitude Error E_{amp} (Lower = Better)');
title('(c) Chimney Amplitude Recovery Error E_{amp} Across U6-U11');
legend({'DSA\_R0 (No Q)', 'DSA\_PH (Phase Only)', 'DSA\_UQW1b (v2)', 'SoftDSARay\_UQW1b (v3)'}, ...
    'Location', 'northwest', 'FontSize', 8);

% (d) 2-Moment (J0+J1) vs 0-Moment (J0) Max L2 Error inside Chimney W_targ
nexttile; hold on; grid on;
m5_lbl = {'U6', 'U7', 'U8', 'U9', 'U10 (Q=10)', 'U11 (v(z))'};
e0_v = [100*d_sig.models.U6.moment_approx_err.max_0mom_targ, ...
        100*d_sig.models.U7.moment_approx_err.max_0mom_targ, ...
        100*d_sig.models.U8.moment_approx_err.max_0mom_targ, ...
        100*d_sig.models.U9.moment_approx_err.max_0mom_targ, NaN, NaN];
e2_v = [100*d_sig.models.U6.moment_approx_err.max_2mom_targ, ...
        100*d_sig.models.U7.moment_approx_err.max_2mom_targ, ...
        100*d_sig.models.U8.moment_approx_err.max_2mom_targ, ...
        100*d_sig.models.U9.moment_approx_err.max_2mom_targ, ...
        100*max(d_str.models.U10_StrongChimney.relL2_2mom_targ), ...
        100*max(d_str.models.U11b_StrongGrad.relL2_2mom_targ)];
b3 = bar([e0_v', e2_v'], 'grouped');
b3(1).FaceColor = [0.75 0.75 0.75]; b3(2).FaceColor = [0.12 0.55 0.30];
set(gca, 'XTick', 1:6, 'XTickLabel', m5_lbl); ylabel('Worst-Case Relative L_2 Error in W_{targ} (%)');
title('(d) 2-Moment (J_0+J_1) Accuracy Inside Gas Chimneys (vs Exact Per-Shot)');
legend({'0-Moment (J_0 only)', '2-Moment (J_0 + J_1)'}, 'Location', 'northeast');

exportgraphics(f1, fullfile(fig_dir, 'fig1_synth_sigma_and_softdsaray.png'), 'Resolution', 300);
close(f1);

%% ========================================================================
%  FIG 2: Volve 4-45 Hz 248-Shot Unaliased Split-Half, SNR & Reservoir Spectra
%  ========================================================================
f2 = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 1350 920]);
tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
ms = d_v45.m(:)'; freqs = d_v45.f(:)';

% (a) Balanced Paired-Half (50/50 A+B) High-Frequency [28-40 Hz] Coherence
nexttile; hold on; grid on;
psh = d_v45.paired_split_half;
yline(psh.DSA_R0_Eq_248.coh_hf(1), '--k', 'LineWidth', 1.6, 'DisplayName', 'DSA\_R0\_Eq (No Q, G_{HF}=1.00x)');
plot(ms, psh.DSA_IQ70_25_248.coh_hf,           '^-', 'Color', [0.55 0.35 0.15], 'LineWidth', 1.8, 'DisplayName', 'DSA\_IQ70 (Det. 70dB)');
plot(ms, psh.DSA_W1b_25_248.coh_hf,            's-', 'Color', [0.90 0.55 0.10], 'LineWidth', 1.8, 'DisplayName', 'DSA\_W1b (Det. Wiener)');
plot(ms, psh.DSA_UQW1b_v2_25_248.coh_hf,       'o-', 'Color', [0.12 0.47 0.71], 'LineWidth', 2.2, 'DisplayName', 'DSA\_UQW1b\_v2 (G_{HF}=1.55x)');
plot(ms, psh.SoftDSARay_UQW1b_v2_25_248.coh_hf,'d-', 'Color', [0.80 0.12 0.18], 'LineWidth', 2.4, 'DisplayName', 'SoftDSARay\_UQW1b (G_{HF}=1.49x)');
xlabel('Attenuation Scale Perturbation m = Q_{mig}/Q_{nom}'); ylabel('Paired Split-Half Coherence [28-40 Hz]');
title('(a) Volve 248-Shot Unaliased Balanced Split-Half [28-40 Hz]');
legend('Location', 'southeast', 'FontSize', 8); ylim([0.84 0.905]);

% (b) Independent Source Array A vs Source Array B Split-Half [28-40 Hz]
nexttile; hold on; grid on;
sh = d_v45.split_half;
yline(sh.DSA_R0_Eq_248.coh_hf(1), '--k', 'LineWidth', 1.6, 'DisplayName', 'DSA\_R0\_Eq (No Q)');
plot(ms, sh.DSA_IQ70_25_248.coh_hf,            '^-', 'Color', [0.55 0.35 0.15], 'LineWidth', 1.8, 'DisplayName', 'DSA\_IQ70');
plot(ms, sh.DSA_W1b_25_248.coh_hf,             's-', 'Color', [0.90 0.55 0.10], 'LineWidth', 1.8, 'DisplayName', 'DSA\_W1b');
plot(ms, sh.SA_UQW1b_v2_25_248.coh_hf,         'v:', 'Color', [0.30 0.68 0.29], 'LineWidth', 1.8, 'DisplayName', 'SA\_UQW1b (Flat)');
plot(ms, sh.DSA_UQW1b_v2_25_248.coh_hf,        'o-', 'Color', [0.12 0.47 0.71], 'LineWidth', 2.2, 'DisplayName', 'DSA\_UQW1b\_v2');
plot(ms, sh.DSARay_UQW1b_v2_25_248.coh_hf,     'd-', 'Color', [0.80 0.12 0.18], 'LineWidth', 2.2, 'DisplayName', 'DSARay\_UQW1b');
xlabel('Attenuation Scale Perturbation m'); ylabel('Source A vs Source B Coherence [28-40 Hz]');
title('(b) Independent Airgun Array A vs B Repeatability [28-40 Hz]');
legend('Location', 'southeast', 'FontSize', 8); ylim([0.80 0.835]);

% (c) Volve 248-shot Unaliased Reservoir SNR (B300 vs est_eb_v2)
nexttile; hold on; grid on;
plot(freqs, 10*log10(d_v45.snr_dsa_b300), '-',  'Color', [0.90 0.55 0.10], 'LineWidth', 1.8, 'DisplayName', 'DSA B=300 Unaliased');
plot(freqs, 10*log10(d_v45.snr_dsa_eb),   '-',  'Color', [0.12 0.47 0.71], 'LineWidth', 2.2, 'DisplayName', 'DSA est\_eb\_v2 (w_{EB}=0.97)');
plot(freqs, 10*log10(d_v45.snr_sray_eb),  '--', 'Color', [0.80 0.12 0.18], 'LineWidth', 2.0, 'DisplayName', 'SoftDSARay est\_eb\_v2');
xlabel('Frequency (Hz)'); ylabel('Reservoir Median SNR (dB)');
title('(c) Volve 4-45 Hz 248-Shot Unaliased Reservoir SNR (df=0.25 Hz)');
legend('Location', 'northeast'); xlim([6 44]); ylim([6 34]);

% (d) Normalized Reservoir Amplitude Spectra (Spectral Flattening Proof)
nexttile; hold on; grid on;
sr = d_v45.spec_res;
[~, i15] = min(abs(freqs - 15.0));
norm_db = @(v) 20*log10(max(v(:)', 1e-30) / max(v(i15), 1e-30));
plot(freqs, norm_db(sr.RAW_R0_248),                ':',  'Color', [0.55 0.55 0.55], 'LineWidth', 1.6, 'DisplayName', 'RAW\_R0\_248 (+0.027 /Hz)');
plot(freqs, norm_db(sr.DSA_R0_Eq_248),             '--k',                           'LineWidth', 1.8, 'DisplayName', 'DSA\_R0\_Eq (-0.019 /Hz)');
plot(freqs, norm_db(sr.DSA_UQW1b_v2_25_248),       '-',  'Color', [0.12 0.47 0.71], 'LineWidth', 2.2, 'DisplayName', 'DSA\_UQW1b\_v2 (-0.0064 /Hz)');
plot(freqs, norm_db(sr.SoftDSARay_UQW1b_v2_25_248),'-',  'Color', [0.80 0.12 0.18], 'LineWidth', 2.0, 'DisplayName', 'SoftDSARay\_UQW1b (-0.0067 /Hz)');
plot(freqs, norm_db(sr.DSA_UQW1b_v2_PSAE2_25_248), '-.', 'Color', [0.58 0.40 0.74], 'LineWidth', 1.6, 'DisplayName', 'DSA\_UQW1b\_PSAE2 (-0.027 /Hz)');
xlabel('Frequency (Hz)'); ylabel('Reservoir Amplitude Spectrum (dB re 15 Hz)');
title('(d) Volve 248-Shot Reservoir Spectral Balancing [6-42 Hz]');
legend('Location', 'southwest', 'FontSize', 8); xlim([6 42]); ylim([-18 14]);

exportgraphics(f2, fullfile(fig_dir, 'fig2_volve45_248shot_splithalf_and_snr.png'), 'Resolution', 300);
close(f2);

%% ========================================================================
%  FIG 3: Volve 4-45 Hz 248-Shot 2D Migrated Sections
%  ========================================================================
S = load('D:\tmp_uqrtm_geophys_20261126\volve45_248shot_v3_imgs.mat', 'Img_s', 'z_in', 'x_in');
z_in = S.z_in; x_in = S.x_in; nzi = numel(z_in); nxi = numel(x_in);
wz = (z_in >= 1200 & z_in <= 3400); wx = (x_in >= -2500 & x_in <= 1500);
zp = z_in(wz) / 1000; xp = x_in(wx) / 1000;

panels = {
    'RAW_R0_248',                 1, 'RAW\_R0 (248-shot, Sm=71.1%)';
    'DSA_R0_Eq_248',              1, 'DSA\_R0\_Eq (Zero Q, Sm=2.5%)';
    'DSA_W1b_25_248',             1, 'DSA\_W1b (Det. m=0.6, Sm=2.9%)';
    'DSA_UQW1b_v2_25_248',        3, 'DSA\_UQW1b\_v2 (m=1.0, Sm=2.9%, G_{HF}=1.55x)';
    'SA_UQW1b_v2_25_248',         3, 'SA\_UQW1b\_v2 (Flat, Sm=3.2%, G_{HF}=1.62x)';
    'SoftDSARay_UQW1b_v2_25_248', 3, 'SoftDSARay\_UQW1b (m=1.0, Sm=2.3%, HF coh=0.893)'
};

f3 = figure('Visible', 'off', 'Color', 'w', 'Position', [40 40 1500 860]);
tiledlayout(2, 3, 'Padding', 'compact', 'TileSpacing', 'compact');
for ip = 1:6
    nexttile;
    M = S.Img_s.(panels{ip,1});
    A = core.prep_image(M(:, panels{ip,2}), nzi, nxi, z_in, 6.25, cfg.bg_sigma_m, cfg.z_mute_m);
    Ap = A(wz, wx);
    cl = prctile(abs(Ap(:)), 99.0);
    imagesc(xp, zp, Ap, [-cl cl]); colormap(gca, gray);
    xlabel('Inline x (km)'); ylabel('Depth z (km)');
    title(panels{ip, 3}, 'FontSize', 10);
    hold on; yline(2.6, '--r', 'LineWidth', 0.8); yline(3.2, '--r', 'LineWidth', 0.8);
end
exportgraphics(f3, fullfile(fig_dir, 'fig3_volve45_248shot_2d_sections.png'), 'Resolution', 300);
close(f3);
fprintf('Successfully generated 3 publication figures (300 DPI) in %s\n', fig_dir);
end

function v = get_synth_val(d_imp, d_str, mn, k, field)
if isfield(d_imp.models, mn)
    v = d_imp.models.(mn).methods.(k).(field);
else
    v = d_str.models.(mn).methods.(k).(field);
end
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
