function p45_fixture(inputFile, outputFile)
% Evaluate P4.5 independently from fixed block estimates and observed spectra.
assert(~isfile(outputFile), 'Choose an unused output file.');
D = jsondecode(fileread(inputFile));
P = D.phase;
S.version = version;
for i = 1:numel(D.samples)
    sample = D.samples(i);
    S.samples(i).id = sample.id;
    S.samples(i).computed = evaluate(sample.observations, P, D);
end
for i = 1:numel(D.boundaries)
    b = D.boundaries(i);
    S.boundaries(i) = guard(b.gap,b.se,b.info,P);
end
fid = fopen(outputFile,'w','n','UTF-8');
assert(fid>0, 'Could not write MATLAB result.');
closer = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(S));
end

function R = evaluate(obs, P, D)
f = obs.f(:)';
x = obs.x(:);
count = numel(x);
nf = numel(f);
cross = reshape(obs.cross_re + 1i*obs.cross_im,nf,count)';
cross = conj(cross); % transpose from row-major fixture storage
longCross = sum(cross,1);
omit = longCross-cross;
phase = -unwrap(angle(longCross),[],2);
leavePhase = -unwrap(angle(omit),[],2);
warn = any(abs(angle(longCross(2:end).*conj(longCross(1:end-1)))) >= P.unwrap_step) || ...
    any(abs(angle(omit(:,2:end).*conj(omit(:,1:end-1)))) >= P.unwrap_step,'all');
k = 2*f.*log(f/25);
basis = [ones(nf,1),0.5*k',2*pi*f'];
valid = all(isfinite(x)) && all(isfinite(cross),'all') && ...
    min(abs(longCross))>1e-12 && min(abs(omit),[],'all')>1e-12;
rejected = ~valid || warn || rank(basis)<3;
amplitude = mean(x);
ampLeave = (sum(x)-x)/(count-1);
constrained = leavePhase - ampLeave*basis(:,2)';
weight = abs(cross);
wholeWeight = max(sum(weight,2),1e-60);
for j = 1:2
    B = basis(:,1:j+1);
    inverse = pinv(B);
    fit{j} = phase*inverse'; %#ok<AGROW>
    left = leavePhase*inverse';
    leave{j} = left(:,2); %#ok<AGROW>
    rms(j) = sqrt(mean((phase-fit{j}*B').^2)); %#ok<AGROW>
    if j==1
        nuisance = basis(:,1);
    else
        nuisance = basis(:,[1 3]);
    end
    pred = ampLeave*basis(:,2)' + constrained*pinv(nuisance)'*nuisance';
    total = weight-real(cross.*exp(1i*pred));
    cv(:,j) = sum(total,2)./wholeWeight; %#ok<AGROW>
    totalFree = weight-real(cross.*exp(1i*(left*B')));
    freeCv(:,j) = sum(totalFree,2)./wholeWeight; %#ok<AGROW>
end
actualTau = fit{2}(3);
improvement = cv(:,1)-cv(:,2);
selected = mean(improvement)>P.cv_gain+P.cv_se_factor*std(improvement,0)/sqrt(count) && ...
    abs(actualTau)<=P.clip_tau_s;
index = 1+double(selected);
gap = fit{index}(2)-amplitude;
gapFull = fit{2}(2)-amplitude;
leaveGap = leave{index}-ampLeave;
errorSE = jack(leaveGap);
fullSE = jack(leave{2}-ampLeave);
sePhase = jack(leave{index});
seAmp = jack(ampLeave);
covar = (count-1)*mean((leave{index}-mean(leave{index})).*(ampLeave-mean(ampLeave)));
leverage = max(abs(leaveGap-mean(leaveGap)))/max(std(leaveGap,1),1e-14);
hi = abs(gap)+P.t_90*errorSE;
lo = lower(gap,errorSE,P);
loss = mean(cv(:,index));
info = ~rejected && loss<=P.cv_max_loss && rms(index)<=P.rms_max && leverage<=P.leverage_limit;
paired = ~rejected && rms(2)<=P.rms_max && abs(actualTau)<=P.clip_tau_s && ...
    fullSE<=P.equiv_max_se && abs(gapFull)+P.t_90*fullSE<=P.equiv_tol;
equiv = info && errorSE<=P.equiv_max_se && hi<=P.equiv_tol;
guarded = guard(gap,errorSE,info,P);
R = struct('paired_equiv',paired,'adaptive_equiv',equiv,'adaptive_guard',guarded, ...
    'reject',rejected,'unwrap',warn,'high_leverage',leverage>P.leverage_limit, ...
    'choose_delay',selected,'tau',actualTau,'gap',gap,'gap_full',gapFull, ...
    'se',errorSE,'se_full',fullSE,'se_phase',sePhase,'se_amplitude',seAmp, ...
    'covariance',covar,'upper',hi,'lower',lo,'cv',loss,'rms',rms(index), ...
    'cv_improvement',mean(improvement),'free_cv_improvement',mean(freeCv(:,1)-freeCv(:,2)));
if any(~isfinite(x))
    R.high_leverage = false;
end

values = obs.values(:)';
errors = obs.sigma(:)';
values(1) = amplitude-values(1);
errors(1) = hypot(std(x,0)/sqrt(count),errors(1));
[R.eta,R.eta_se,R.support,R.source_reject,R.conflict] = ...
    lineage(values,errors,obs.groups(:)',obs.anchor,D.source);
physical = 0;
if isfinite(R.eta) && isfinite(amplitude) && ~rejected
    physical = max(0,min(R.eta,1/D.q(1)));
end
R.rejected = ~isfinite(amplitude) || rejected || R.source_reject;
R.on = ~R.rejected && guarded && R.support && ...
    R.eta-D.critical*R.eta_se>1/D.q(2) && R.eta<1/D.q(1);
seen = obs.observed_re(:)'+1i*obs.observed_im(:)';
truth = obs.truth_re(:)'+1i*obs.truth_im(:)';
if R.on
    gain = min(max(exp(pi*physical*f).*(1-obs.floor./max(obs.smooth(:)',1e-12)),1),D.max_gain);
    restored = gain.*exp(1i*physical*k).*seen;
else
    restored = seen;
end
R.loss = norm(restored-truth)/norm(truth);
hf = f>=30 & f<=34;
R.gain_db = 20*log10(norm(restored(hf))/norm(seen(hf)));
end

function out = lower(gap,se,P)
if ~isfinite(gap) || ~isfinite(se)
    out = NaN;
else
    out = max(0,abs(gap)-P.t_90*se);
end
end

function yes = guard(gap,se,info,P)
yes = info && se<=P.guard_max_se && lower(gap,se,P)<=P.guard_tol;
end

function value = jack(x)
value = sqrt(numel(x)-1)*std(x,1);
end

function [eta,se,ok,rejected,conflict] = lineage(value,err,group,anchor,S)
finite = isfinite(value)&isfinite(err)&err>0;
anchor = anchor && finite(4);
primary = finite(1:3)&group>0;
dedup = primary;
for i = 1:3
    for j = 1:3
        earlier = err(j)<err(i) || (err(j)==err(i) && j<i);
        if i~=j && primary(j) && group(j)==group(i) && earlier
            dedup(i) = false;
        end
    end
end
prefer = dedup;
conflict = false;
if anchor
    independent = abs(value(1:3)-value(4)) <= S.anchor_z*hypot(err(1:3),err(4));
    prefer = dedup & independent;
    conflict = any(dedup & ~independent);
end
enough = anchor || nnz(dedup)>=S.min_independent_primary;
keep = [prefer anchor];
if any(keep)
    weights = 1./err(keep).^2;
    eta = sum(value(keep).*weights)/sum(weights);
    se = 1/sqrt(sum(weights));
else
    eta = NaN;
    se = NaN;
end
agreement = true;
for i = 1:3
    for j = i+1:3
        if dedup(i) && dedup(j) && abs(value(i)-value(j))>S.anchor_z*hypot(err(i),err(j))
            agreement = false;
        end
    end
end
rejected = ~enough || ~any(keep);
ok = ~rejected && (anchor || agreement);
end
