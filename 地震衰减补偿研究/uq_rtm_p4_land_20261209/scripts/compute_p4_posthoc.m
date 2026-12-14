function compute_p4_posthoc()
% Read-only post-hoc companion diagnostic script (P4, NON-PRE-REGISTERED).
% 1. Recomputes exact wrap-free PSDM_wf_abs40 (lag40 m) & PSDM_wf_abs80 (lag80 m)
%    (fixing the frozen wrapfree_psdm_cc c_b40=-Inf initialization bug without editing any frozen file).
% 2. Computes multi-subband blind Q_eff sensitivity strictly from saved S_res_sb2_full spectra.
fprintf('STARTED compute_p4_posthoc\n'); drawnow;
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
res_dir = fullfile(root, 'results');
addpath('c:\Users\qq175\Downloads\研究\uq_rtm_p2_geophysics_20261207\scripts');
core = uq_rtm_p2_core();
base_tmp = 'D:\tmp_uqrtm_p4_land_20261209';

tags = {'utah_l301', 'utah_l302'};
psdm_out = struct();
sb_rows = {};
bands = { ...
    {[12.0, 33.5], '预登记全带（复核）'}, ...
    {[12.0, 22.0], '中低频带（弱静校正退相干）'}, ...
    {[14.0, 26.0], '核心主频带'}, ...
    {[16.0, 30.0], '中高反射带'}, ...
    {[18.0, 33.5], '高频带（避开低频残余面波/调谐）'}};

for it = 1:numel(tags)
    tg = tags{it};
    dj = jsondecode(fileread(fullfile(res_dir, ['p4_' tg '_fulldepth.json'])));
    S  = load(fullfile(base_tmp, tg, [tg '_plot_sections.mat']), 'z_in', 'x_in', 'psdm_plot', 'pimgs_qnom', 'f_run', 'S_res_sb2_full');
    dx = double(dj.dx_m);
    wz = find(S.z_in >= dj.windows.res_z(1) & S.z_in <= dj.windows.res_z(2));
    wx = find(S.x_in >= dj.windows.res_x(1) & S.x_in <= dj.windows.res_x(2));
    Rw = double(S.psdm_plot);
    Re = col_env(Rw);
    fn_list = fieldnames(S.pimgs_qnom);
    sub = struct();
    for k = 1:numel(fn_list)
        mk = fn_list{k};
        A = double(S.pimgs_qnom.(mk));
        Ae = col_env(A);
        cl0 = core.cc(A(wz, wx), Rw(wz, wx));
        el0 = core.cc(Ae(wz, wx), Re(wz, wx));
        L40 = floor(40.0 / dx); L80 = floor(80.0 / dx);
        cb40 = 0.0; lag40 = 0.0; cb80 = 0.0; lag80 = 0.0;
        eb80 = -Inf; elag80 = 0.0;
        nzi = size(A, 1);
        for L = -L80:L80
            wza = wz + L; ok = (wza >= 1) & (wza <= nzi);
            if sum(ok) < max(10, floor(0.7 * numel(wz))), continue; end
            cw = core.cc(A(wza(ok), wx), Rw(wz(ok), wx));
            ce = core.cc(Ae(wza(ok), wx), Re(wz(ok), wx));
            if abs(cw) > abs(cb80), cb80 = cw; lag80 = L * dx; end
            if abs(L) <= L40 && abs(cw) > abs(cb40), cb40 = cw; lag40 = L * dx; end
            if ce > eb80, eb80 = ce; elag80 = L * dx; end
        end
        sub.(mk) = struct('wf_L0', cl0, 'wf_abs40', cb40, 'lag40_m', lag40, 'wf_abs80', cb80, 'lag80_m', lag80, ...
            'env_L0', el0, 'env_b80', eb80, 'elag80_m', elag80);
    end
    psdm_out.(tg) = sub;

    dt_s = double(dj.geom_meta.sb2.dt_res_new_ms) * 1e-3;
    for ib = 1:numel(bands)
        br = bands{ib}{1}; nt = bands{ib}{2};
        est = core.est_q_eff_spectral_ratio(double(S.f_run), double(S.S_res_sb2_full), dt_s, 100.0, br, [15.0, 600.0], [0.0, 0.28]);
        sb_rows{end+1} = struct('line_tag', tg, 'band_hz', br, 'beta_ols', est.beta_ols, 'r2_ols', est.r2_ols, ...
            'Q_eff_ols', est.Q_eff_ols, 'Q_eff_huber', est.Q_eff_huber, 'note', nt); %#ok<AGROW>
    end
end

out = struct('note', 'POST-HOC read-only companion diagnostic (non-pre-registered; frozen PRE_RUN_HASHES files untouched)', ...
    'psdm_wf_lag_recomputed', psdm_out, 'subband_q_diagnostic', {sb_rows});
out_p = fullfile(res_dir, 'p4_posthoc_diagnostics.json');
fid = fopen([out_p '.tmp'], 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(out, 'PrettyPrint', true), 'char');
fclose(fid);
movefile([out_p '.tmp'], out_p, 'f');
fprintf('SAVED %s\n', out_p);
end

function E = col_env(X)
n = size(X, 1); h = zeros(n, 1);
if mod(n, 2) == 0, h([1, n/2+1]) = 1.0; h(2:n/2) = 2.0;
else, h(1) = 1.0; h(2:(n+1)/2) = 2.0; end
E = abs(ifft(fft(double(X), [], 1) .* h, [], 1));
end
