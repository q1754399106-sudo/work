function p46_fixture(inputFile, outputFile)
% Fixed P4.6 checks use local variables and never change the working directory.
assert(~isfile(outputFile),'Choose a new output file.');
D = jsondecode(fileread(inputFile));
O.version = version;
for j = 1:numel(D.samples)
    s = D.samples(j);
    O.samples(j).id = s.id;
    O.samples(j).result = evaluate(s.inputs,D);
end
for j = 1:numel(D.boundaries)
    b = D.boundaries(j);
    O.boundaries(j) = b.improvement>D.p45_phase.cv_gain+D.p45_phase.cv_se_factor*b.se && ...
        abs(b.tau)<=D.p45_phase.clip_tau_s;
end
file = fopen(outputFile,'w','n','UTF-8');
assert(file>0,'Could not open output.');
closeFile = onCleanup(@() fclose(file)); %#ok<NASGU>
fprintf(file,'%s\n',jsonencode(O));
end

function R = evaluate(s,D)
f = s.f(:)';
k = 2*f.*log(f/25);
w = 2*pi*f;
x = s.x(:);
blocks = numel(x);
nf = numel(f);
cross = reshape(s.cross_real + 1i*s.cross_imag,nf,blocks).';
total = sum(cross,1);
loo = total - cross;
phase = -unwrap(angle(loo),[],2);
full = -unwrap(angle(total),[],2);
basis = [ones(nf,1),0.5*k',w'];
a = (sum(x)-x)/(blocks-1);
joint = phase*pinv(basis)';
restricted = centered_time(phase,a,basis);
r = phase-a*basis(:,2)'-restricted*w;
restricted_pred = mean(r,2)+a*basis(:,2)'+restricted*w;
free_pred = joint*basis';
weight = abs(cross);
total_weight = max(sum(weight,2),1e-60);
cv_restricted = mean(sum(weight-real(cross.*exp(1i*restricted_pred)),2)./total_weight);
cv_free = mean(sum(weight-real(cross.*exp(1i*free_pred)),2)./total_weight);
R=struct('tau_constrained',centered_time(full,mean(x),basis), ...
    'tau_constrained_se',knife(restricted),'tau_free_se',knife(joint(:,3)), ...
    'constrained_cv_loss',cv_restricted,'free_cv_loss',cv_free, ...
    'nested_se',knife(s.outer_gap(:)), ...
    'flip',mean(logical(s.outer_choice(:))~=logical(s.full_choice)));
trueValue = s.calibration(:)';
errors = s.reported_sigma(:)';
if isempty(s.mean) || isempty(s.mean_se)
    trueValue(1) = NaN;
    errors(1) = NaN;
else
    trueValue(1) = s.mean-trueValue(1);
    errors(1) = hypot(s.mean_se,errors(1));
end
[eta,eta_se,support,source_reject,R.conflict] = ...
    lineage(trueValue,errors,s.lineage(:)',s.anchor,D.source);
fit=s.features;
R.reject=source_reject || ~support || fit.phase_rejected || ~isfinite(eta) || ~isfinite(eta_se);
R.ready=~R.reject && eta-D.lower_z*eta_se>D.q_min && eta<D.q_max;
R.eta=0;
if isfinite(eta)
    R.eta=min(max(eta,0),D.q_max);
end
R.alpha=0;
if R.ready && fit.risk_eligible
    if fit.choose_delay || ~fit.fixed
        z=D.profile;
        noise=max(fit.noise_ratio-z.noise_start,0)/z.noise_span;
        spread=max(fit.spread-z.spread_start,0)/z.spread_span;
        cv=max(fit.cv-D.phase.cv_excess_start,0)/D.phase.cv_excess_scale;
        confidence=min(max(1-max(noise,spread)-D.phase.flip_penalty*fit.flip-cv,z.minimum),1);
        R.alpha=confidence;
        if ~fit.fixed
            R.alpha=R.alpha*z.extra;
        end
    else
        R.alpha=1;
    end
end
R.active=R.alpha>0;
obs=s.obs_re(:)'+1i*s.obs_im(:)';
truth=s.truth_re(:)'+1i*s.truth_im(:)';
H=operator(R.eta,R.alpha,s.floor,s.smooth(:)',f,k,D.max_gain);
r=H.*obs;
R.l2=norm(r-truth)/norm(truth);
hf=f>=30 & f<=34;
R.gain=20*log10(norm(r(hf))/norm(obs(hf)));
for j = 1:3
    a=[0,0.37,1];
    h=operator(0.008,a(j),s.floor,s.smooth(:)',f,k,D.max_gain);
    R.operators(j)=struct('alpha',a(j),'real',real(h),'imag',imag(h));
end
end

function value = centered_time(phase,eta,basis)
w = basis(:,3)-mean(basis(:,3));
value = (phase-eta*basis(:,2)')*w/(w'*w);
end

function se=knife(values)
se=sqrt(numel(values)-1)*std(values,1);
end

function H=operator(eta,alpha,floor,smooth,f,k,maxGain)
g=min(max(exp(pi*f*eta).*(1-floor./max(smooth,1e-12)),1),maxGain);
H=exp(alpha*(log(g)+1i*eta*k));
end

function [eta,se,ok,rejected,conflict] = lineage(values,err,group,anchor,S)
finite=isfinite(values)&isfinite(err)&err>0;
anchor=anchor && finite(4);
primary=finite(1:3)&group>0;
dedup=primary;
for j=1:3
    for k=1:3
        dominates=(err(k)<err(j)) || (err(k)==err(j) && k<j);
        if j~=k && primary(k) && group(k)==group(j) && dominates
            dedup(j)=false;
        end
    end
end
accepted=dedup;
conflict=false;
if anchor
    agrees=abs(values(1:3)-values(4))<=S.anchor_z*hypot(err(1:3),err(4));
    conflict=any(dedup & ~agrees);
    accepted=accepted & agrees;
end
enough=anchor || nnz(dedup)>=S.min_independent_primary;
between=true;
for j=1:3
    for k=j+1:3
        if dedup(j) && dedup(k) && abs(values(j)-values(k))>S.anchor_z*hypot(err(j),err(k))
            between=false;
        end
    end
end
keep=[accepted anchor];
eta=NaN; se=NaN;
if any(keep)
    weight=1./err(keep).^2;
    eta=sum(values(keep).*weight)/sum(weight);
    se=1/sqrt(sum(weight));
end
rejected=~enough || ~any(keep);
ok=~rejected && (anchor || between);
end
