function wave_bridge(core_dir, out_stem, seed, part, n_part, df, leak_test)
% WAVE_BRIDGE  Wave-equation measurement of the image-domain transfer of a local 1/Q decision.
%
% Born data in a viscoacoustic background -> acoustic RTM with the frozen P2 core operators
% (helm_op_visco, solve_helm_shot/adj, build_dsa_str, uq_tab_rel, eval_3moment_rel, laplacian_norm_2d_batch; NOT modified).
% As in production, the per-frequency image is passed through the normalised RTM Laplacian (cos^2 theta weight).
% For every frequency, data set (eta_true, colour), applied eta_hat and operator the script stores the complex
% single-frequency image in the anchor window (gate OFF) and in two reservoir windows (<out_stem>.bin + .json).
% leak_test = true removes all reflectivity above z = 950 m (cross-depth leakage test).
% All predictions and judgements are made afterwards in Python (analyse_bridge.py).
%
%   core_dir : folder holding uq_rtm_p2_core.m ; part/n_part : frequency split for parallel workers ; df : Hz
if nargin < 7, leak_test = false; end
addpath(core_dir); core = uq_rtm_p2_core();
t0 = tic;
Q0 = 100; fref = 25.0; freqs_all = 10:df:34; freqs = freqs_all(part:n_part:end);
P = struct('dx', 10, 'npml', 20);
nxi = 401; nzi = 221; P.nx = nxi + 2*P.npml; P.nz = nzi + 2*P.npml;
x_in = (0:nxi-1) * P.dx; z_in = (0:nzi-1) * P.dx;
z_all = ((1:P.nz) - P.npml - 1) * P.dx; x_all = ((1:P.nx) - P.npml - 1) * P.dx;
v = repmat(1800 + 0.5 * max(min(z_all(:), z_in(end)), 0), 1, P.nx);
izs = P.npml + 2;                                   % source/receiver depth 10 m
ixs = P.npml + 1 + (10:8:390); ixr = P.npml + 1 + (0:2:400); ns = numel(ixs); nr = numel(ixr); N = P.nz * P.nx;
isrc = sub2ind([P.nz P.nx], izs*ones(1,ns), ixs); irec = sub2ind([P.nz P.nx], izs*ones(1,nr), ixr);

% windows (x decimated by 2)
win = struct('name', {'anc','res1','res2'}, 'z', {[400 700], [1100 1500], [1700 2100]});
izr = find(z_in >= 300 & z_in <= 2200); nzr = numel(izr);
[A, B] = ndgrid(izr + P.npml, (1:nxi) + P.npml); Zi = A(:); Xi = B(:); lin = sub2ind([P.nz P.nx], Zi, Xi);
Zr = z_all(Zi).'; Xr = x_all(Xi).'; vr = reshape(v(lin), nzr, nxi); iwin = cell(1,3);
for iw = 1:3, iwin{iw} = find(Zr >= win(iw).z(1) & Zr <= win(iw).z(2) & Xr >= 800 & Xr <= 3200 & mod(Xi - P.npml - 1, 4) == 0); end
lap = @(M, f) complex(core.laplacian_norm_2d_batch(real(M), vr, P.dx, f), core.laplacian_norm_2d_batch(imag(M), vr, P.dx, f));

% geometry: t* at Q0 and DSA weights (flat dip = 0)
s_mig = 1 ./ v; F_ts = zeros(P.nz, P.nx, ns, 'single');
for k = 1:ns, F_ts(:,:,k) = single(core.eikonal_factored_tstar(s_mig, Q0*ones(P.nz,P.nx), P.dx, izs, ixs(k), 0.5, 6)); end
cfg = core.default_cfg('synth_10m'); cfg.theta_max_deg = 40; cfg.theta_tap_deg = 10; cfg.arr_taper_m = [-80 120];
xs = x_all(ixs); xlo = min(x_all(ixr))*ones(1,ns); xhi = max(x_all(ixr))*ones(1,ns);
[w, TS] = core.build_dsa_str(Xr, Zr, z_all(izs), z_all(izs), xs, xlo, xhi, zeros(numel(Xr),1), F_ts, Zi, Xi, P.nz, P.nx, cfg);
w = double(w); TS = double(TS); clear F_ts
tanc = core.weighted_median(TS(iwin{1},:), w(iwin{1},:), cfg.w_floor);
tres_m = [core.weighted_median(TS(iwin{2},:), w(iwin{2},:), cfg.w_floor), core.weighted_median(TS(iwin{3},:), w(iwin{3},:), cfg.w_floor)];
TS = max(TS - tanc, 0); mu_all = sum(w.*TS,2) ./ sum(w,2); dT = TS - mu_all; var_all = sum(w.*dT.^2,2) ./ sum(w,2);
out = struct(); out.geom = struct('tanc_s', tanc, 'Q0', Q0, 'fref', fref, 'n_shots', ns, 'n_rec', nr);
for iw = 2:3
    tw_ = TS(iwin{iw},:);
    g = struct('window', win(iw).name, 'z_m', Zr(iwin{iw}).', 'x_m', Xr(iwin{iw}).', 'ts_rel_wmed_s', tres_m(iw-1) - tanc, ...
        'clip_frac', mean(tw_(:) <= 0), 'mu_s', round(mu_all(iwin{iw}).', 9), 'var_s2', var_all(iwin{iw}).');
    out.geom.(win(iw).name) = g;
end
out.geom.anc = struct('window', 'anc', 'z_m', Zr(iwin{1}).', 'x_m', Xr(iwin{1}).');

% random reflectivity designed in two-way vertical time; colour f^dbc applied to the part below z = 900 m
dbcs = [0, -0.8, -0.4, 0.4];
rng(seed, 'twister');
dt = 0.002; tw = 4*log((1800+0.5*z_in)/1800); nt = 2048; f_ax = [0:nt/2, -(nt/2-1):-1].' / (nt*dt); fa = abs(f_ax);
R = randn(nt, nxi); gx = exp(-0.5*((-45:45)/15).^2); gx = gx/sum(gx);
R = conv2(1, gx, [R(:,46:-1:2), R, R(:,end-1:-1:end-45)], 'valid');
bp = core.cos_taper(fa, 2, 5) .* (1 - core.cos_taper(fa, 48, 60)); RF = fft(R) .* bp;
blend = core.cos_taper(z_in(:), 850, 950); dm = cell(1, numel(dbcs));
base = interp1((0:nt-1)*dt, real(ifft(RF)), tw(:), 'spline');
for ic = 1:numel(dbcs)
    col = (max(fa, 1)/20).^dbcs(ic);
    rc = interp1((0:nt-1)*dt, real(ifft(RF .* col)), tw(:), 'spline');
    d = zeros(P.nz, P.nx); d(P.npml+(1:nzi), P.npml+(1:nxi)) = (1-blend).*base + blend.*rc;
    d(z_all < 150 | z_all > 2180, :) = 0; if leak_test,d(z_all < 950, :) = 0; end
    dm{ic} = 1e-9 * d(:);
end

% data sets: [eta, colour index]; reference for each colour is its eta = 0 image
etas = [0 0.004 0.010];
sets = [1 1; 1 2; 1 3; 1 4; 2 1; 2 2; 2 3; 2 4; 3 1]; nd = size(sets,1);
eh = (0:4:28) / 1e3; ne = numel(eh);
s20 = core.gain_s_exact(20);
ops = {'ideal', 0, 0, 0; 'W1b20', 0, 0, s20; 'UQWSym20', 0.447, 0.5, s20}; no = size(ops,1);
ts_max = max(TS(:));
xg = linspace(0, 1.05*ts_max*Q0*eh(end)*1.05 + 1e-6, 4001); dxg = xg(2)-xg(1);
xgp = single(linspace(0, 1.05*ts_max/(0.45*30/Q0) + 1e-6, 1601));   % production table grid
out.freqs = freqs; out.eta_true = etas; out.sets = sets; out.dbcs = dbcs; out.eta_hat = eh; out.ops = ops(:,1).'; out.seed = seed;
nf = numel(freqs);
mom_err = zeros(nf,2,no-1,3); np_ = cellfun(@numel, iwin); out.n_pix = np_; out.leak_test = leak_test;
fid = fopen([out_stem '.bin'], 'w'); wr = @(M) fwrite(fid, [real(M(:)).'; imag(M(:)).'], 'single');
for jf = 1:nf
    f = freqs(jf); om = 2*pi*f; tf = tic;
    Dat = cell(1, nd); b = zeros(N, ns); b(sub2ind([N ns], isrc, 1:ns)) = -1/P.dx^2;
    for ie = numel(etas):-1:1
        if etas(ie) == 0, vc = v; else, vc = core.make_visco_vel(v, (1/etas(ie))*ones(P.nz,P.nx), f, fref, P.npml, 'att'); end
        [L,U,Pp,Qq,Rr] = lu(core.helm_op_visco(vc, v, f, P));
        Us = core.solve_helm_shot(L,U,Pp,Qq,Rr,b);
        for id = find(sets(:,1).' == ie)
            X = core.solve_helm_shot(L,U,Pp,Qq,Rr, -om^2 * (dm{sets(id,2)} .* Us));
            Dat{id} = X(irec,:);
        end
    end                                             % loop ends on eta = 0: L,U,... and Us are the acoustic ones
    C = cell(nd,1); m0 = zeros(numel(lin), nd);
    for id = 1:nd
        bb = zeros(N, ns); bb(irec,:) = Dat{id};
        V = core.solve_helm_adj(L,U,Pp,Qq,Rr, bb, P.dx);
        C{id} = om^2 * conj(Us(lin,:)) .* V(lin,:) .* w; m0(:,id) = sum(C{id},2);
    end
    clear L U Pp Qq Rr V X
    M0 = lap(m0, f);                                % gate OFF images (H = 1); sets 1-4 are the eta = 0 references
    wr(M0(iwin{1},:));                              % layout per f: anc[npix,nd]; then op, eta_hat, window: [npix,nd]
    j0 = single(m0(:,9)); j1 = single(sum(dT.*C{9},2)); j2 = single(sum(dT.^2.*C{9},2));
    for io = 1:no
        T = core.uq_tab_rel(f, xg, ops{io,2}, ops{io,3}, fref, false);
        tabH = (T.A + ops{io,4}*T.C.*T.P) ./ (1 + ops{io,4}*T.C); tabH = tabH(:);
        for ih = 1:ne
            u = TS*Q0*eh(ih)/dxg; i0 = min(floor(u), numel(xg)-2); fr = u - i0;
            H = reshape(tabH(i0(:)+1).*(1-fr(:)) + tabH(i0(:)+2).*fr(:), size(TS));
            mc = zeros(numel(lin), nd); for id = 1:nd, mc(:,id) = sum(C{id}.*H, 2); end
            Mc = lap(mc, f);
            for iw = 2:3, wr(Mc(iwin{iw},:)); end
            % production three-moment evaluation vs exact per-shot sum (set 9, eta_hat = 4, 12, 20 /1000), before Laplacian
            kk = find(abs(eh(ih) - [0.004 0.012 0.020]) < 1e-12, 1);
            if io >= 2 && ~isempty(kk)
                im3 = core.eval_3moment_rel(j0, j1, j2, single(mu_all), zeros(numel(lin),1,'single'), f, 1/(Q0*eh(ih)), ...
                    ops{io,2}, ops{io,3}, fref, xgp, ops{io,4}, false);
                for iw = 2:3
                    ex = real(mc(iwin{iw},9)); mom_err(jf,iw-1,io-1,kk) = norm(double(im3(iwin{iw}))-ex)/norm(ex);
                end
            end
        end
    end
    fprintf('part %d: f=%.2f done in %.1fs (total %.0fs)\n', part, f, toc(tf), toc(t0));
end
fclose(fid); out.mom_err = mom_err; out.elapsed_s = toc(t0);
fid = fopen([out_stem '.json'], 'w'); fwrite(fid, jsonencode(out), 'char'); fclose(fid);
end
