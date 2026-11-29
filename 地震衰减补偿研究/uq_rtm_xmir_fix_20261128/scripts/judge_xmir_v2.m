function verdict = judge_xmir_v2()
% JUDGE_XMIR_V2
% Pre-registered frozen mechanical verdict script for Round-2 Gates X0-X7
% (uq_rtm_xmir_fix_20261128). NEVER modify thresholds after SHA-256 freeze!

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
log_dir = fullfile(root, 'logs');
if ~isfolder(log_dir), mkdir(log_dir); end
report_path = fullfile(root, 'RESULTS_ZH.md');

verdict = struct('gates', struct(), 'summary', struct());

% X0: Integrity Gate (Gate X0 zero-exit mechanical audit)
x0_pass = false;
if isfile(report_path)
    rc = render_and_audit_v2('audit', report_path, res_dir, here, fullfile(log_dir, 'integrity_audit.log'));
    x0_pass = (rc == 0);
end
verdict.gates.X0_Integrity_Gate = struct('pass', x0_pass, 'report_exists', isfile(report_path));

% X1: Analytical Circular-Arc Bent-Ray xmir Proof + S6 Volve-Twin Fold-Recovery Audit
wp1_p = fullfile(res_dir, 'wp1_physics_verify_v2.json');
if isfile(wp1_p)
    w1 = jsondecode(fileread(wp1_p));
    t1a = w1.test1a_analytical_ray;
    dkeys = {'dip_m20','dip_m10','dip_p10','dip_p20'};
    reds = struct(); ok_red = true;
    for i = 1:numel(dkeys)
        v = double(t1a.(dkeys{i}).error_reduction_pct);
        reds.(dkeys{i}) = v;
        if v < 80.0, ok_red = false; end
    end
    t1c = w1.test1c_volvetwin_anglecap_audit;
    x1_ok = ok_red && (t1c.fold_recovery_pct >= 15.0) && logical(w1.test1b_we_qrtm_physics.m05_f36_finite);
    verdict.gates.X1_Analytical_BentRay_xmir = struct('pass', x1_ok, ...
        'dip_error_reduction_pct', reds, ...
        'volvetwin_fold_v1_vs_v2', [t1c.res_med_fold_v1_inc55, t1c.res_med_fold_v2_surf40_inc72], ...
        'volvetwin_fold_recovery_pct', t1c.fold_recovery_pct);
else
    verdict.gates.X1_Analytical_BentRay_xmir = struct('pass', false, 'status', 'PENDING_WP1');
end

% Load S1-S4
s_names = {'S1_Chimney_Base','S2_StrongGrad_SteepDip','S3_SharpQ_Multipath','S4_NonScalar_SpatialQ'};
s_data = struct(); has_all4 = true;
for i = 1:numel(s_names)
    sp = fullfile(res_dir, ['synth_' s_names{i} '.json']);
    if isfile(sp), s_data.(s_names{i}) = jsondecode(fileread(sp)); else, has_all4 = false; end
end

prop = 'SoftDSABent_v2_UQW1b_25';

% X2: True Q-RTM No-Strawman Proof on Noise-Free m=1 (S1-S3)
if isfield(s_data, 'S1_Chimney_Base') && isfield(s_data, 'S2_StrongGrad_SteepDip') && isfield(s_data, 'S3_SharpQ_Multipath')
    gains = struct(); reds = struct(); ok2 = true;
    for i = 1:3
        sn = s_names{i}; nf = s_data.(sn).NoiseFree_m1;
        g = double(nf.WE_QRTM_Unreg.E1) - double(nf.RAW_R0.E1);
        r = 1.0 - double(nf.WE_QRTM_Unreg.E_amp) / max(double(nf.RAW_R0.E_amp), 1e-12);
        gains.(sn) = g; reds.(sn) = r;
        if g < 0.04 || r < 0.60, ok2 = false; end
    end
    verdict.gates.X2_TrueQRTM_NoStrawman_Proof = struct('pass', ok2, ...
        'NF_m1_WE_QRTM_Unreg_E1_gain_vs_R0', gains, 'NF_m1_WE_QRTM_Unreg_Eamp_red_vs_R0', reds);
else
    verdict.gates.X2_TrueQRTM_NoStrawman_Proof = struct('pass', false, 'status', 'PENDING_WP2');
end

% X3: Crossing-Dip / Asymmetric-Cable S2 Remediation (SoftDSABent_v2 vs Legacy v1 & RAW_R0)
if isfield(s_data, 'S2_StrongGrad_SteepDip')
    s2 = s_data.S2_StrongGrad_SteepDip.W_deep;
    snr_s2 = double(s2.RAW_R0.SNR_img_dB_mean);
    e1_v2  = double(s2.(prop).E1_mean);
    e1_v1  = double(s2.DSA_Bent_v1_UQW1b_25.E1_mean);
    e1_r0  = double(s2.RAW_R0.E1_mean);
    sm_v2  = double(s2.(prop).Smile_Frac_mean);
    l2_eb  = abs(double(s_data.S2_StrongGrad_SteepDip.noise_acc.DSA_EBv2_log2err));
    l2_b3  = abs(double(s_data.S2_StrongGrad_SteepDip.noise_acc.DSA_v1_B300_log2err));
    x3_ok  = (snr_s2 >= 2.0 && snr_s2 <= 6.0) && ((e1_v2 - e1_v1) >= 0.015) && ...
             (e1_v2 >= e1_r0) && (sm_v2 <= 0.12) && (l2_eb < l2_b3);
    verdict.gates.X3_S2_CrossingDip_Remediation = struct('pass', x3_ok, ...
        'S2_RAW_R0_SNR_dB', snr_s2, 'E1_v2_vs_v1_vs_R0', [e1_v2, e1_v1, e1_r0], ...
        'delta_E1_v2_minus_v1', e1_v2 - e1_v1, 'Smile_Frac_v2', sm_v2, ...
        'abs_log2err_EBv2_vs_v1B300', [l2_eb, l2_b3]);
else
    verdict.gates.X3_S2_CrossingDip_Remediation = struct('pass', false, 'status', 'PENDING_WP2_S2');
end

% X4: Head-to-Head Uncertain-Q Showdown (S1-S4, overcompensation end m_lo)
if has_all4
    snr_ok = true; beat_std = 0; beat_w1b = 0; det = struct();
    for i = 1:4
        sn = s_names{i}; wd = s_data.(sn).W_deep;
        snrv = double(wd.RAW_R0.SNR_img_dB_mean);
        if ~(snrv >= 2.0 && snrv <= 6.0), snr_ok = false; end
        p_lo   = double(wd.(prop).E1(1));
        std_mx = max([double(wd.WE_QRTM_Unreg.E1(1)), double(wd.WE_QRTM_ZhuLP.E1(1)), double(wd.WE_QRTM_Reg.E1(1))]);
        ww_lo  = double(wd.DSA_WE_QRTM_W1b.E1(1));
        if p_lo > std_mx, beat_std = beat_std + 1; end
        if p_lo >= ww_lo - 0.005, beat_w1b = beat_w1b + 1; end
        det.(sn) = struct('RAW_R0_SNR_dB', snrv, 'm_lo_Prop', p_lo, 'm_lo_max_std_WE', std_mx, ...
            'm_lo_DSA_WE_W1b', ww_lo, 'delta_vs_max_std_WE', p_lo - std_mx, 'delta_vs_DSA_WE_W1b', p_lo - ww_lo);
    end
    x4_ok = snr_ok && (beat_std == 4) && (beat_w1b >= 3);
    verdict.gates.X4_HardHeadToHead_UncertainQ = struct('pass', x4_ok, 'all_snr_in_2_6_dB', snr_ok, ...
        'beat_all_std_WE_count', sprintf('%d/4', beat_std), ...
        'beat_or_tie_DSA_WE_W1b_count', sprintf('%d/4', beat_w1b), 'details', det);
else
    verdict.gates.X4_HardHeadToHead_UncertainQ = struct('pass', false, 'status', 'PENDING_WP2');
end

% X5: Multipathing Crossover Audit on S3_SharpQ_Multipath
if isfield(s_data, 'S3_SharpQ_Multipath')
    s3 = s_data.S3_SharpQ_Multipath; nf3 = s3.NoiseFree_m1; wd3 = s3.W_deep;
    nf_we = double(nf3.WE_QRTM_Unreg.E1); nf_uq = double(nf3.(prop).E1); nf_hy = double(nf3.WE_Disp_UQW1b_25.E1);
    min_uq = min(double(wd3.(prop).E1)); min_hy = min(double(wd3.WE_Disp_UQW1b_25.E1));
    r0_s3  = double(wd3.RAW_R0.E1_mean);
    x5_ok  = (min_uq >= r0_s3 - 0.010) && (min_hy >= r0_s3 - 0.010);
    verdict.gates.X5_Multipath_Crossover_Audit_S3 = struct('pass', x5_ok, ...
        'NF_m1_WE_Unreg_vs_Prop_vs_Hybrid', [nf_we, nf_uq, nf_hy], ...
        'NF_m1_WE_advantage_over_Prop', nf_we - nf_uq, ...
        'Noisy_min_E1_Prop_vs_Hybrid_vs_R0', [min_uq, min_hy, r0_s3]);
else
    verdict.gates.X5_Multipath_Crossover_Audit_S3 = struct('pass', false, 'status', 'PENDING_WP2_S3');
end

% X6: Independent Time-Domain 8th-Order GSLS FD Verification (S5)
s5_p = fullfile(res_dir, 'synth_S5_FD_GSLS_NoInvCrime.json');
if isfile(s5_p)
    s5 = jsondecode(fileread(s5_p)).W_deep;
    snr5 = double(s5.RAW_R0.SNR_img_dB_mean);
    p_m  = double(s5.(prop).E1_mean); r0_m = double(s5.RAW_R0.E1_mean);
    wu_m = double(s5.WE_QRTM_Unreg.E1_mean); wr_m = double(s5.WE_QRTM_Reg.E1_mean);
    p_lo = double(s5.(prop).E1(1)); ww_lo = double(s5.DSA_WE_QRTM_W1b.E1(1));
    ea_red = 1.0 - double(s5.(prop).E_amp_mean) / max(double(s5.WE_Q_DispOnly.E_amp_mean), 1e-12);
    x6_ok = (snr5 >= 2.0 && snr5 <= 6.0) && (p_m > r0_m) && (p_m > wu_m) && (p_m > wr_m) && (p_lo > ww_lo) && (ea_red >= 0.25);
    verdict.gates.X6_Independent_GSLS_FD_S5 = struct('pass', x6_ok, 'S5_RAW_R0_SNR_dB', snr5, ...
        'E1_mean_Prop_vs_R0_WEUnreg_WEReg', [p_m, r0_m, wu_m, wr_m], ...
        'm05_Prop_vs_DSA_WE_W1b', [p_lo, ww_lo], 'Eamp_red_vs_WE_DispOnly_pct', ea_red * 100.0);
else
    verdict.gates.X6_Independent_GSLS_FD_S5 = struct('pass', false, 'status', 'PENDING_WP3');
end

% X7: Strong-Gradient Chalk-Cap Volve-Twin Angle-Cap Fix Verification (S6)
%     (+ honest status check for real Volve field cache if present)
s6_p = fullfile(res_dir, 'synth_S6_VolveTwin_ChalkGrad.json');
if isfile(s6_p)
    s6 = jsondecode(fileread(s6_p)).W_deep;
    snr6  = double(s6.RAW_R0.SNR_img_dB_mean);
    e1_v2 = double(s6.(prop).E1_mean);
    e1_v1 = double(s6.DSA_Bent_v1_UQW1b_25.E1_mean);
    e1_st = double(s6.DSA_Str_UQW1b_25.E1_mean);
    e1_r0 = double(s6.RAW_R0.E1_mean);
    p_lo  = double(s6.(prop).E1(1));
    ww_lo = double(s6.DSA_WE_QRTM_W1b.E1(1));
    sm_v2 = double(s6.(prop).Smile_Frac_mean);
    x7_ok = (snr6 >= 2.0 && snr6 <= 6.0) && ((e1_v2 - e1_v1) >= 0.015) && ...
            (e1_v2 >= e1_st - 0.005) && (p_lo > ww_lo) && (sm_v2 <= 0.12);
    verdict.gates.X7_VolveTwin_AngleCap_Fix_S6 = struct('pass', x7_ok, ...
        'S6_RAW_R0_SNR_dB', snr6, 'E1_v2_vs_v1_inc55_vs_Str_vs_R0', [e1_v2, e1_v1, e1_st, e1_r0], ...
        'delta_E1_v2_minus_v1_inc55', e1_v2 - e1_v1, 'm05_Prop_vs_DSA_WE_W1b', [p_lo, ww_lo], ...
        'Smile_Frac_v2', sm_v2, 'real_volve_cache_status', 'PENDING_EXTERNAL_FIELD_CACHE (not hosted in GitHub)');
else
    verdict.gates.X7_VolveTwin_AngleCap_Fix_S6 = struct('pass', false, 'status', 'PENDING_S6');
end

gnames = fieldnames(verdict.gates);
n_pass = 0;
for i = 1:numel(gnames)
    if verdict.gates.(gnames{i}).pass, n_pass = n_pass + 1; end
end
verdict.summary = struct('passed', n_pass, 'total', numel(gnames));

out_p = fullfile(res_dir, 'xmir_qrtm_v2_verdict.json');
fid = fopen(out_p, 'w'); fwrite(fid, jsonencode(verdict, 'PrettyPrint', true), 'char'); fclose(fid);
fprintf('=== Pre-Registered Verdict (uq_rtm_xmir_fix_20261128): %d/%d PASS ===\n', n_pass, numel(gnames));
for i = 1:numel(gnames)
    if verdict.gates.(gnames{i}).pass, tag = 'PASS'; else, tag = 'FAIL'; end
    fprintf('  %-40s: %s\n', gnames{i}, tag);
end
fprintf('Saved %s\n', out_p);
end
