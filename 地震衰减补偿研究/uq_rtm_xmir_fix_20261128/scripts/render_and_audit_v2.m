function rc = render_and_audit_v2(mode, varargin)
% RENDER_AND_AUDIT_V2
% Native MATLAB zero-omission mechanical Markdown table renderer & Gate X0
% Scientific Integrity Auditor (zero Python dependency; enforces all 6 Iron Laws).
%   mode = 'render': render_and_audit_v2('render', results_dir, out_md_path)
%   mode = 'audit' : rc = render_and_audit_v2('audit', report_path, results_dir, scripts_dir, log_out)

rc = 0;
switch mode
    case 'render'
        res_dir = varargin{1};
        out_md  = varargin{2};
        render_all_tables(res_dir, out_md);
    case 'audit'
        report_path = varargin{1};
        res_dir     = varargin{2};
        scripts_dir = varargin{3};
        log_out     = varargin{4};
        rc = audit_report(report_path, res_dir, scripts_dir, log_out);
    otherwise
        error('Unknown mode: %s', mode);
end
end

function render_all_tables(res_dir, out_md)
files = dir(fullfile(res_dir, 'synth_*.json'));
[~, ord] = sort({files.name}); files = files(ord);
prop = 'SoftDSABent_v2_UQW1b_25';
chunks = {};
for i = 1:numel(files)
    fp = fullfile(res_dir, files(i).name);
    D = jsondecode(fileread(fp));
    chunks{end+1} = render_one_synth(D, prop); %#ok<AGROW>
end
fid = fopen(out_md, 'w', 'n', 'UTF-8');
fprintf(fid, '%s\n', strjoin(chunks, sprintf('\n\n')));
fclose(fid);
fprintf('Mechanically rendered %d full zero-omission tables to %s\n', numel(chunks), out_md);
end

function txt = render_one_synth(D, prop)
ds_id = D.model;
md = D.W_deep; nf = D.NoiseFree_m1;
ms = D.m(:)';
m_hdr = strjoin(arrayfun(@(x) sprintf('%g', x), ms, 'UniformOutput', false), '/');
m1_idx = find(abs(ms - 1.0) < 1e-9, 1); if isempty(m1_idx), m1_idx = ceil(numel(ms)/2); end
na = D.noise_acc; dip = D.dip_stats; xm = D.xmir_stats;
mnames = fieldnames(md);

lines = {};
lines{end+1} = sprintf(['### 合成模型 `%s`（全 %d 种方法零省略表，`RAW_R0 SNR_img = %+.2f dB`，', ...
    '盲倾角中位 `%.2f°` / `p90=%.2f°`（`med_coh=%.3f`），`|xmir_v2-xmir_str|` 中位 `%.1f m` / `p90=%.1f m`，', ...
    '估噪 `EBv2=%+.2f` vs `v1_B300=%+.2f` vs `B1=%+.2f log2`）'], ...
    ds_id, numel(mnames), double(md.RAW_R0.SNR_img_dB_mean), ...
    double(dip.med_abs_phi_deg), double(dip.p90_abs_phi_deg), double(dip.med_coh), ...
    double(xm.W_deep_med_dxmir_m), double(xm.W_deep_p90_dxmir_m), ...
    double(na.DSA_EBv2_log2err), double(na.DSA_v1_B300_log2err), double(na.DSA_B1_log2err));
lines{end+1} = '';
lines{end+1} = sprintf('| 方法 | 无噪 `m=1` (`E1` / `E_amp`) | 含噪 `E1` 均值 | 含噪 `E1` (`m=%s`) | 高频 `E1_HF` 均值 | 振幅误差 `E_amp` 均值 (`m=1`) | `SNR_img` 均值 (dB) | `Smile_Frac` |', m_hdr);
lines{end+1} = '|---|---:|---:|---|---:|---:|---:|---:|';

p_score = double(md.(prop).E1_mean);
p_eamp  = double(md.(prop).E_amp_mean);
p_nf    = double(nf.(prop).E1);
beaters = {}; eamp_b = {}; nf_b = {};

for k = 1:numel(mnames)
    m = mnames{k}; mv = md.(m);
    e1m = double(mv.E1_mean); e1h = double(mv.E1_HF_mean);
    eam = double(mv.E_amp_mean); snr = double(mv.SNR_img_dB_mean);
    smf = double(mv.Smile_Frac_mean);
    e1v = double(mv.E1(:)');
    eav = double(mv.E_amp(:)');
    if numel(e1v) == 1
        e1_str = sprintf('%.3f (const)', e1v);
        ea1 = eav(1);
    else
        e1_str = strjoin(arrayfun(@(x) sprintf('%.3f', x), e1v, 'UniformOutput', false), ' / ');
        ea1 = eav(min(m1_idx, numel(eav)));
    end
    nfe1 = double(nf.(m).E1); nfea = double(nf.(m).E_amp);
    nf_str = sprintf('`%.4f` / `%.4f`', nfe1, nfea);
    if strcmp(m, prop), m_disp = sprintf('**`%s`（主推）**', m); else, m_disp = sprintf('`%s`', m); end
    lines{end+1} = sprintf('| %s | %s | `%.4f` | `%s` | `%.4f` | `%.4f` (`%.4f`) | `%+.2f` | `%.1f%%` |', ...
        m_disp, nf_str, e1m, e1_str, e1h, eam, ea1, snr, smf*100.0);
    if ~strcmp(m, prop)
        if (e1m - p_score) > 0.001, beaters{end+1} = sprintf('`%s = %.4f`（较主推 `%+.4f`）', m, e1m, e1m - p_score); end %#ok<AGROW>
        if (p_eamp - eam) > 0.005,  eamp_b{end+1}  = sprintf('`%s E_amp=%.4f`', m, eam); end %#ok<AGROW>
        if (nfe1 - p_nf)  > 0.001,  nf_b{end+1}    = sprintf('`%s=%.4f`', m, nfe1); end %#ok<AGROW>
    end
end
lines{end+1} = '';
if isempty(beaters), b_str = sprintf('本模型无基线在含噪 `E1` 均值上超出主推 `%s` 达 `+0.001` 以上', prop); else, b_str = strjoin(beaters, '；'); end
if isempty(eamp_b),  ea_str = sprintf('无基线 `E_amp` 低于主推 `%s` (`%.4f`) 超过 `0.005`', prop, p_eamp); else, ea_str = strjoin(eamp_b, '；'); end
if isempty(nf_b),    nf_bs = '无'; else, nf_bs = strjoin(nf_b, '；'); end
lines{end+1} = sprintf('- **反超主推 / 恶化项核查**：① 含噪 `E1` 均值高于主推 `%s`（`%.4f`）> `+0.001` 的方法：%s；② `E_amp` 振幅误差优于主推（`%.4f`）的方法：%s；③ 无噪 `m=1` 理想真 $Q$ 基准高于主推（`%.4f`）的方法：%s。', ...
    prop, p_score, b_str, p_eamp, ea_str, p_nf, nf_bs);

% Stepwise marginal attribution (RAW_R0 -> SoftDSABent_v2_R0 -> SoftDSABent_v2_UQW1b_25)
s0 = double(md.RAW_R0.E1_mean);
s1 = double(md.SoftDSABent_v2_R0.E1_mean);
s2 = double(md.(prop).E1_mean);
tot = s2 - s0;
if abs(tot) > 1e-6
    p1 = sprintf('%+.1f%%', (s1 - s0)/tot*100); p2 = sprintf('%+.1f%%', (s2 - s1)/tot*100);
else
    p1 = 'N/A'; p2 = 'N/A';
end
lines{end+1} = '';
lines{end+1} = sprintf('#### `%s` 阶梯边际归因表（`RAW_R0 → SoftDSABent_v2_R0 → %s`）', ds_id, prop);
lines{end+1} = '';
lines{end+1} = sprintf('| 阶梯阶段 | 方法 | `E1` 均值 | 阶段边际增量 `ΔE1` | 占总增量 (`%+.4f`) 比例 | `E_amp` 均值 |', tot);
lines{end+1} = '|---|---|---:|---:|---:|---:|';
lines{end+1} = sprintf('| Step 0（无补偿原图） | `RAW_R0` | `%.4f` | `0.0000` | `0.0%%` | `%.4f` |', s0, double(md.RAW_R0.E_amp_mean));
lines{end+1} = sprintf('| Step 1（+`SoftDSABent_v2` 门控） | `SoftDSABent_v2_R0` | `%.4f` | `%+.4f` | `%s` | `%.4f` |', s1, s1-s0, p1, double(md.SoftDSABent_v2_R0.E_amp_mean));
lines{end+1} = sprintf('| Step 2（+`est_eb_v2 + UQW1b` Q 补偿） | **`%s`** | **`%.4f`** | **`%+.4f`** | **`%s`** | **`%.4f`** |', prop, s2, s2-s1, p2, p_eamp);

txt = strjoin(lines, newline);
end

function rc = audit_report(report_path, res_dir, scripts_dir, log_out)
logs = {}; failures = {};
    function emit(msg), fprintf('%s\n', msg); logs{end+1} = msg; end
    function fail(gate, msg), s = sprintf('[FAIL][%s] %s', gate, msg); emit(s); failures{end+1} = s; end
    function ok(gate, msg), emit(sprintf('[PASS][%s] %s', gate, msg)); end

if ~isfile(report_path) || ~isfolder(res_dir)
    fail('IO', 'Missing report or results directory'); rc = 1; return;
end
md_text = fileread(report_path);
md_lines = splitlines(md_text);
files = dir(fullfile(res_dir, 'synth_*.json'));
if isempty(files), fail('IO', 'No synth_*.json found'); rc = 1; return; end

emit('=== Scientific Integrity Mechanical Audit (Gate X0, MATLAB Native) ===');
emit(sprintf('Report      : %s', report_path));
emit(sprintf('Results Dir : %s (%d experimental JSON files)', res_dir, numel(files)));

prop = 'SoftDSABent_v2_UQW1b_25';
g1_err = 0; g2_err = 0; g3_err = 0;

for i = 1:numel(files)
    D = jsondecode(fileread(fullfile(res_dir, files(i).name)));
    ds_id = D.model; md = D.W_deep; mnames = fieldnames(md);
    % Locate dataset section in report
    sec_idx = find(contains(md_lines, ['`' ds_id '`']) & startsWith(strtrim(md_lines), '###'), 1);
    if isempty(sec_idx)
        fail('Gate1-ZeroRowOmission', sprintf('Dataset %s has NO section in report!', ds_id));
        g1_err = g1_err + 1; continue;
    end
    next_sec = find((1:numel(md_lines))' > sec_idx & startsWith(strtrim(md_lines), '### '), 1);
    if isempty(next_sec), next_sec = numel(md_lines) + 1; end
    sec_blob = strjoin(md_lines(sec_idx:next_sec-1), newline);

    % Gate 1: Every method in dedicated row
    for k = 1:numel(mnames)
        m = mnames{k};
        pat = ['\|\s*(?:\*\*)?`' m '`'];
        if isempty(regexp(sec_blob, pat, 'once'))
            fail('Gate1-ZeroRowOmission', sprintf('Dataset %s omits method %s', ds_id, m));
            g1_err = g1_err + 1;
        end
    end

    % Gate 2: Mandatory columns present
    req_cols = {'E1', 'E1_HF', 'E_amp', 'SNR_img', 'Smile_Frac'};
    for k = 1:numel(req_cols)
        if ~contains(sec_blob, req_cols{k})
            fail('Gate2-ZeroColumnOmission', sprintf('Dataset %s missing column %s', ds_id, req_cols{k}));
            g2_err = g2_err + 1;
        end
    end

    % Gate 3: Better-baseline disclosure
    if ~contains(sec_blob, '反超主推 / 恶化项核查')
        fail('Gate3-BetterBaselineDisclosure', sprintf('Dataset %s missing disclosure block', ds_id));
        g3_err = g3_err + 1;
    else
        p_sc = double(md.(prop).E1_mean);
        disc_pos = strfind(sec_blob, '反超主推 / 恶化项核查');
        disc_blob = sec_blob(disc_pos(1):end);
        for k = 1:numel(mnames)
            m = mnames{k};
            if ~strcmp(m, prop) && (double(md.(m).E1_mean) - p_sc) > 0.001
                if isempty(regexp(disc_blob, ['(?<![A-Za-z0-9_])' m '(?![A-Za-z0-9_])'], 'once'))
                    fail('Gate3-BetterBaselineDisclosure', sprintf('Dataset %s omits beating baseline %s', ds_id, m));
                    g3_err = g3_err + 1;
                end
            end
        end
    end
end
if g1_err == 0, ok('Gate1-ZeroRowOmission', sprintf('100%% of methods across all %d JSON files appear in dedicated rows.', numel(files))); end
if g2_err == 0, ok('Gate2-ZeroColumnOmission', 'All tables contain 100% of mandatory evaluation columns.'); end
if g3_err == 0, ok('Gate3-BetterBaselineDisclosure', 'Every table accurately discloses all beating baselines (>+0.001).'); end

% Gate 4: Stepwise marginal attribution present
if contains(md_text, '阶梯边际归因')
    ok('Gate4-MarginalAttribution', 'Step-by-step marginal attribution tables verified.');
else
    fail('Gate4-MarginalAttribution', 'Missing mandatory 阶梯边际归因 tables.');
end

% Gate 5: Anti-Hype banned phrases check
banned = {'全面击败','完胜','碾压','独占第一','绝对第一','显著超越','全面超越','全面领先','大胜'};
g5_err = 0;
for ln = 1:numel(md_lines)
    L = md_lines{ln};
    if contains(L, '黑名单') || contains(L, '禁用') || contains(L, '夸大词'), continue; end
    for b = 1:numel(banned)
        if contains(L, banned{b})
            fail('Gate5-AntiHype', sprintf('Banned term "%s" on line %d', banned{b}, ln));
            g5_err = g5_err + 1;
        end
    end
end
if g5_err == 0, ok('Gate5-AntiHype', 'Zero banned hype terms detected in report.'); end

% Gate 6: Code wiring checklist & exact line-number validation
g6_err = 0;
w_idx = find(contains(md_lines, '代码接线与实际增益核查表'), 1);
if isempty(w_idx)
    fail('Gate6-WiringChecklist', 'Missing 代码接线与实际增益核查表 section.');
    g6_err = g6_err + 1;
else
    next_h = find((1:numel(md_lines))' > w_idx & startsWith(strtrim(md_lines), '## '), 1);
    if isempty(next_h), next_h = numel(md_lines) + 1; end
    w_blob = strjoin(md_lines(w_idx:next_h-1), newline);
    toks = regexp(w_blob, '([A-Za-z0-9_]+\.m)`?\s*L(\d+)(?:-L?(\d+))?', 'tokens');
    if isempty(toks)
        fail('Gate6-WiringChecklist', 'Wiring table does not cite exact MATLAB script line numbers!');
        g6_err = g6_err + 1;
    else
        for t = 1:numel(toks)
            sname = toks{t}{1}; ls = str2double(toks{t}{2});
            if numel(toks{t}) < 3 || isempty(toks{t}{3}), le = ls; else, le = str2double(toks{t}{3}); end
            sp = fullfile(scripts_dir, sname);
            if ~isfile(sp)
                fail('Gate6-WiringChecklist', sprintf('Non-existent script cited: %s', sname));
                g6_err = g6_err + 1;
            else
                sl = splitlines(fileread(sp));
                if ls < 1 || le > numel(sl) || ls > le
                    fail('Gate6-WiringChecklist', sprintf('Invalid line range L%d-L%d in %s (len=%d)', ls, le, sname, numel(sl)));
                    g6_err = g6_err + 1;
                end
            end
        end
    end
end
if g6_err == 0, ok('Gate6-WiringChecklist', 'Code wiring & exact script line-number table verified.'); end

emit(repmat('=', 1, 72));
if isempty(failures)
    emit('FINAL AUDIT VERDICT: PASS (0 violations, 0 warnings — cleared for archiving)');
    rc = 0;
else
    emit(sprintf('FINAL AUDIT VERDICT: FAIL (%d integrity violations detected)', numel(failures)));
    rc = 1;
end
emit(repmat('=', 1, 72));

if ~isempty(log_out)
    ldir = fileparts(log_out); if ~isfolder(ldir), mkdir(ldir); end
    fid = fopen(log_out, 'w', 'n', 'UTF-8');
    fprintf(fid, '%s\n', strjoin(logs, newline));
    fclose(fid);
end
end
