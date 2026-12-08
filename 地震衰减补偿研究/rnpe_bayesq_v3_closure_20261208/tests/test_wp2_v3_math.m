function test_wp2_v3_math()
% MATLAB unit tests for rnpe_bayesq_v3_closure_20261208 WP-2 cached fast evaluators.
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'scripts'));
addpath('c:\Users\qq175\Downloads\研究\bayes_q_rtm_coupling_20261207\scripts');

ccore = uq_rtm_coupling_core();
fcore = uq_rtm_v3_fast();

rng(20261208, 'twister');
nin = 4096;
J0 = complex(randn(nin, 1, 'single'), randn(nin, 1, 'single'));
J1 = complex(randn(nin, 1, 'single')*1e-2, randn(nin, 1, 'single')*1e-2);
J2 = complex(randn(nin, 1, 'single')*1e-4, randn(nin, 1, 'single')*1e-4);
mu = single(rand(nin, 1) * 0.025);
iv = single(rand(nin, 1) * 0.2 + 1e-3);
[xg_ext, xg_old, ~] = ccore.make_extended_xg(0.028, 0.090, 1201);
ms = [0.6, 1.0, 1.4] * (231.7 / 120.0);
s20 = single(ccore.gain_s_local(20.0));
s70 = single(ccore.gain_s_local(70.0));

% T1: 2-moment cached vs uncached (non-bent + bent)
B_nb = fcore.build_tab_bundle(ccore, 31.5, xg_ext, ms, 0.45, 0.50, 25.0, 0.0, 120.0);
v2_c = fcore.eval_2moment_cached(J0, J1, mu, iv, B_nb, s20);
v2_u = ccore.eval_2moment_rel_bent(J0, J1, mu, iv, 31.5, ms, 0.45, 0.50, 25.0, xg_ext, s20, 0.0, 120.0);
e1a = double(max(abs(v2_c(:) - v2_u(:))));

B_bt = fcore.build_tab_bundle(ccore, 31.5, xg_ext, ms, 0.35, 0.50, 25.0, 0.85, 120.0);
v2b_c = fcore.eval_2moment_cached(J0, J1, mu, iv, B_bt, s20);
v2b_u = ccore.eval_2moment_rel_bent(J0, J1, mu, iv, 31.5, ms, 0.35, 0.50, 25.0, xg_ext, s20, 0.85, 120.0);
e1b = double(max(abs(v2b_c(:) - v2b_u(:))));
assert(e1a == 0.0 && e1b == 0.0, sprintf('T1 failed: %.3e / %.3e', e1a, e1b));
fprintf('  [T1 PASS] 2-moment cached vs uncached BIT-EXACT: non_bent=%.3e, bent=%.3e\n', e1a, e1b);

% T2: 3-moment cached vs uncached (non-bent + bent + phase-only)
v3_c = fcore.eval_3moment_cached(J0, J1, J2, mu, iv, B_nb, s70);
v3_u = ccore.eval_3moment_rel_bent(J0, J1, J2, mu, iv, 31.5, ms, 0.45, 0.50, 25.0, xg_ext, s70, 0.0, 120.0);
e2a = double(max(abs(v3_c(:) - v3_u(:))));
v3b_c = fcore.eval_3moment_cached(J0, J1, J2, mu, iv, B_bt, s20);
v3b_u = ccore.eval_3moment_rel_bent(J0, J1, J2, mu, iv, 31.5, ms, 0.35, 0.50, 25.0, xg_ext, s20, 0.85, 120.0);
e2b = double(max(abs(v3b_c(:) - v3b_u(:))));
v3p_c = fcore.eval_3moment_cached(J0, J1, J2, mu, Inf, B_nb, s70);
v3p_u = ccore.eval_3moment_rel_bent(J0, J1, J2, mu, Inf, 31.5, ms, 0.45, 0.50, 25.0, xg_ext, s70, 0.0, 120.0);
e2c = double(max(abs(v3p_c(:) - v3p_u(:))));
assert(e2a == 0.0 && e2b == 0.0 && e2c == 0.0, sprintf('T2 failed: %.3e/%.3e/%.3e', e2a, e2b, e2c));
fprintf('  [T2 PASS] 3-moment cached vs uncached BIT-EXACT: nb=%.3e, bent=%.3e, ph=%.3e\n', e2a, e2b, e2c);

% T3: Q=Inf null identity & xg_ext bit-exact prefix
B_inf = fcore.build_tab_bundle(ccore, 22.0, xg_ext, [Inf, 1e9], 0.45, 0.50, 25.0, 0.5, 120.0);
vi2 = fcore.eval_2moment_cached(J0, J1, mu, iv, B_inf, s20);
vi3 = fcore.eval_3moment_cached(J0, J1, J2, mu, iv, B_inf, s20);
e3 = max(double(max(abs(vi2(:,1) - real(J0)))), double(max(abs(vi3(:,2) - real(J0)))));
assert(e3 == 0.0 && isequal(xg_ext(1:numel(xg_old)), xg_old), 'T3 failed');
fprintf('  [T3 PASS] Q=Inf exact real(J0) err=%.3e | xg_ext prefix bit-exact=1\n', e3);

% T4: Static scan verifying ZERO circshift across all v3 MATLAB scripts
mf = dir(fullfile(root, 'scripts', '*.m'));
hits = 0;
for k = 1:numel(mf)
    txt = fileread(fullfile(mf(k).folder, mf(k).name));
    if contains(txt, 'circshift')
        hits = hits + 1;
        fprintf('  ERROR: circshift found in %s\n', mf(k).name);
    end
end
assert(hits == 0, 'T4 failed: circshift detected');
fprintf('  [T4 PASS] Static scan: 0 circshift across %d scripts\n', numel(mf));

fprintf('ALL_WP2_V3_UNIT_TESTS_PASS=true\n');
end
