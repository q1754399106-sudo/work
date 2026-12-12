function p44_fixture(inputFile, outputFile)
% Independently evaluate fixed observed inputs. No random draws or toolbox required.
assert(~isfile(outputFile), 'Use a new output file.');
rngBefore = rng;
restoreRng = onCleanup(@() rng(rngBefore)); %#ok<NASGU>

D = jsondecode(fileread(inputFile));
C = D.config;
f = D.f(:)';
k = 2*f.*log(f/C.reference_frequency);
w = 2*pi*f;
t = C.times;
hf = f >= 30;
dt = t(1)-t(2);
etaMin = 1/C.q_range(2);
etaMax = 1/C.q_range(1);
powers = tensor(D.powers);
cross = tensor(D.cross_real) + 1i * tensor(D.cross_imag);
obs = tensor(D.observed_real) + 1i * tensor(D.observed_imag);
truth = tensor(D.truth_real) + 1i * tensor(D.truth_imag);
external = tensor(D.external);
long = tensor(D.long);
floorPower = tensor(D.floor);
n = size(obs,1);
m = nan(n,1);
se = m;
phaseFit = nan(n,3);
rms = m;
oldPhase = false(n,1);
delayPhase = oldPhase;
strong = oldPhase;
consistent = oldPhase;
smooth = zeros(n,length(f));
design = [ones(length(f),1), (dt*k)', w'];
for i = 1:n
    x = zeros(C.blocks,1);
    mid = x;
    for b = 1:C.blocks
        a = reshape(powers(i,b,1,:),1,[]);
        x(b) = centroid(a,reshape(powers(i,b,2,:),1,[]),dt,f);
        mid(b) = centroid(a,reshape(powers(i,b,3,:),1,[]),t(1)-t(3),f);
    end
    m(i) = mean(x);
    se(i) = standardError(x);
    lo = m(i)-C.t7*se(i);
    strong(i) = m(i)>etaMin && m(i)<etaMax && lo>etaMin;
    differences = x-mid;
    consistent(i) = abs(mean(differences)) <= C.t7*standardError(differences);
    currentCross = reshape(cross(i,:,:),C.blocks,length(f));
    rotated = currentCross .* exp(1i*dt*x*k);
    den = sum(k.^2.*real(rotated),2);
    dp = -2*sum(k.*imag(rotated),2)./den;
    dp(den<=0) = NaN;
    oldPhase(i) = abs(mean(dp)) <= C.t7*standardError(dp);
    phase = -unwrap(angle(sum(currentCross,1)))';
    phaseFit(i,:) = (design \ phase)';
    rms(i) = sqrt(mean((phase-design*phaseFit(i,:)').^2));
    delayPhase(i) = all(isfinite(phaseFit(i,:))) && rms(i)<=0.5 && ...
        abs(phaseFit(i,2)-m(i)) <= C.phase_eta_tolerance+2*se(i);
    for j = 1:length(f)
        smooth(i,j) = mean(long(i,max(1,j-3):min(length(f),j+3)));
    end
end
sig = C.external_sigma;
physical = [m-external(:,1), external(:,2:3)];
err = [hypot(se,sig(1)), repmat(sig(2:3)',n,1)];
weight = 1./err.^2;
sumWeight = sum(weight,2);
eta = sum(physical.*weight,2)./sumWeight;
sigma = sqrt(1./sumWeight);
z = zeros(n,3);
pairs = [1 2; 1 3; 2 3];
for j = 1:3
    a = pairs(j,1); b = pairs(j,2);
    z(:,j) = abs(physical(:,a)-physical(:,b))./hypot(err(:,a),err(:,b));
end
invalid = ~isfinite(m);
rejected = invalid | ~isfinite(eta) | ~isfinite(sigma);
ready = ~rejected & max(z,[],2)<=C.z_agreement & ...
    eta-C.critical_one_sided*sigma>etaMin & eta<etaMax;
open = ready & delayPhase;
bounded = min(max(m,0),etaMax);
never = false(n,1);
S.version = version;
S.metrics.R0 = score(m,m,never,never);
S.metrics.P43_6 = score(m,m,strong & consistent & oldPhase,invalid);
S.metrics.accurate_fused = score(eta,eta,open,rejected);
S.metrics.accurate_fused_old_check = score(eta,eta,ready & oldPhase,rejected);
S.metrics.accurate_fused_gate_only = score(bounded,bounded,open,rejected);
S.metrics.accurate_fused_matched_gain = score(bounded,eta,open,rejected);
S.diagnostics = struct('m',m,'se',se,'phase_fit',phaseFit,'phase_rms',rms, ...
    'old_phase',oldPhase,'delay_phase',delayPhase);
file = fopen(outputFile,'w','n','UTF-8');
assert(file>0, 'Cannot open result file.');
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
fprintf(file,'%s\n',jsonencode(S));

    function result = score(ampEta, phaseEta, on, reject)
        ampEta(~on) = 0;
        phaseEta(~on) = 0;
        gain = min(max(exp(pi*ampEta*f).*(1-floorPower./max(smooth,1e-12)),1),C.max_gain);
        gain(~on,:) = 1;
        output = gain.*exp(1i*phaseEta*k).*obs;
        result = struct('l2',vecnorm(output-truth,2,2)./vecnorm(truth,2,2), ...
            'on',on,'reject',reject, ...
            'gain_db',20*log10(vecnorm(output(:,hf),2,2)./vecnorm(obs(:,hf),2,2)));
    end
end

function x = centroid(long, short, dt, f)
x = 0;
d = f-22;
for step = 1:8
    h = exp(pi*dt*d*x);
    a = long.*h;
    b = short./h;
    sa = sum(a);
    sb = sum(b);
    ma = sum(a.*d)/sa;
    mb = sum(b.*d)/sb;
    e = ma-mb;
    v = sum(a.*d.^2)/sa-ma^2+sum(b.*d.^2)/sb-mb^2;
    if ~(sa>0 && sb>0 && v>0)
        break;
    end
    if abs(e)<1e-7
        return;
    end
    x = x-e/(pi*dt*v);
    if abs(x)>0.08
        break;
    end
end
x = NaN;
end

function se = standardError(x)
se = std(x,0)/sqrt(numel(x));
end

function a = tensor(field)
shape = field.shape(:)';
if numel(shape)==1
    a = field.values(:);
else
    a = permute(reshape(field.values,fliplr(shape)),numel(shape):-1:1);
end
end
