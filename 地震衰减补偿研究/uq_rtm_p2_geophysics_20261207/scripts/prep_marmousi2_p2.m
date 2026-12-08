function info = prep_marmousi2_p2()
% Prepare official AGL/SEG Marmousi-II P-wave velocity model (Martin et al., 2006, TLE; CC BY 4.0)
% Source: elastic-marmousi-model.tar.gz (SHA-256 b6fe8d10ce6a6dfadf203a8d0e1a040ce9f2c6cb52c1366193d35113d61797fe)
% Performs exact slowness (1/Vp) 10x10 block averaging from 1.25 m -> 12.5 m (traveltime-preserving
% anti-aliased decimation) and saves to D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2\.

mdir = 'D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2';
segy = fullfile(mdir, 'elastic-marmousi-model', 'model', 'MODEL_P-WAVE_VELOCITY_1.25m.segy');
out_mat = fullfile(mdir, 'marmousi2_vp_12p5m_full.mat');
assert(isfile(segy), 'Missing SEG-Y: %s', segy);

t0 = tic;
fid = fopen(segy, 'r', 'ieee-be');
fseek(fid, 3600, 'bof');
ns_raw = 2801; ntr_raw = 13601;
rec_words = 60 + ns_raw; % 240-byte trace header = 60 uint32 words
% Stream in column chunks of 1000 traces (10x block average directly -> <80 MB RAM!)
dec = 10; % 1.25 m * 10 = 12.5 m
nz_out = floor((ns_raw - 1) / dec);   % 280 -> 0..3487.5 m (3.5 km)
nx_out = floor((ntr_raw - 1) / dec);  % 1360 -> 0..16987.5 m (17.0 km)
S_acc = zeros(nz_out, nx_out, 'double');
n_blk = 100; % 100 output columns = 1000 raw traces per chunk
for bx = 1:n_blk:nx_out
    bx1 = min(bx + n_blk - 1, nx_out);
    ncol = bx1 - bx + 1;
    nraw = ncol * dec;
    raw = fread(fid, [rec_words, nraw], '*uint32');
    u = raw(61:(60 + nz_out * dec), :);
    % Vectorized IBM 32-bit float -> IEEE double
    sgn  = double(bitget(u, 32));
    expo = double(bitand(bitshift(u, -24), uint32(127))) - 64.0;
    frac = double(bitand(u, uint32(16777215))) / 16777216.0;
    vp_c = (1.0 - 2.0 * sgn) .* frac .* (16.0 .^ expo);
    vp_c(u == 0) = 1500.0;
    % Slowness block averaging (10 x 10)
    sc = 1.0 ./ max(vp_c, 300.0);
    sc4 = reshape(sc, dec, nz_out, dec, ncol);
    S_acc(:, bx:bx1) = squeeze(mean(mean(sc4, 1), 3));
end
fclose(fid);

vp_12p5 = single(1.0 ./ S_acc);
dx_m = 12.5;
z_m = ((0:nz_out-1)' + 0.5) * dx_m;
x_m = ((0:nx_out-1)  + 0.5) * dx_m;
provenance = struct( ...
    'source', 'AGL/SEG Open-Data Elastic Marmousi (Marmousi2)', ...
    'citation', 'Martin, G. S., Wiley, R., Marfurt, K. J., 2006, The Leading Edge, 25(2), 156-166, doi:10.1190/1.2172306', ...
    'license', 'CC BY 4.0 (https://creativecommons.org/licenses/by/4.0)', ...
    'archive_sha256', 'b6fe8d10ce6a6dfadf203a8d0e1a040ce9f2c6cb52c1366193d35113d61797fe', ...
    'raw_segy', 'MODEL_P-WAVE_VELOCITY_1.25m.segy', ...
    'raw_dx_m', 1.25, 'decimation_factor', dec, 'method', '10x10_slowness_block_average');
save(out_mat, 'vp_12p5', 'dx_m', 'z_m', 'x_m', 'provenance', '-v7');

fprintf('Saved %s [%dx%d] dx=%.1fm in %.2fs | Vp range=[%.1f, %.1f] m/s\n', ...
    out_mat, nz_out, nx_out, dx_m, toc(t0), min(vp_12p5(:)), max(vp_12p5(:)));

% Also inspect lateral complexity in 5-km windows to verify classic structural core
[gx, gz] = gradient(double(vp_12p5), dx_m);
gmag = hypot(gx, gz);
fprintf('Lateral structural complexity (mean |grad Vp| in z=[600,3000]m) per 5.0 km window:\n');
zm = (z_m >= 600 & z_m <= 3000);
for x0 = 1000:1000:11000
    xm = (x_m >= x0 & x_m <= x0 + 5000);
    subv = vp_12p5(zm, xm);
    fprintf('  x=[%5d,%5d] m: mean|grad|=%.2f (s^-1), std(Vp)=%.0f, range=[%.0f, %.0f] m/s, water_z_med=%.0fm\n', ...
        x0, x0+5000, mean(gmag(zm,xm),'all'), std(double(subv(:))), min(subv(:)), max(subv(:)), ...
        median(sum(vp_12p5(:,xm) < 1510, 1)) * dx_m);
end
info = provenance;
end
