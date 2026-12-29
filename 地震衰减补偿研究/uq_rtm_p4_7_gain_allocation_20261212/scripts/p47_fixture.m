function p47_fixture(inputFile, outputFile)
% Independent MATLAB evaluation of fixed P4.7 allocation cases.
assert(~isfile(outputFile),'Choose a fresh output file.');
D = jsondecode(fileread(inputFile));
O.version=version;
for j=1:numel(D.cases)
    x=D.cases(j);
    O.cases(j).name=x.name;
    O.cases(j).values=evaluate(x.inputs,D.fit,D.steps);
end
file=fopen(outputFile,'w','n','UTF-8');
assert(file>0,'Could not write MATLAB outputs.');
closer=onCleanup(@() fclose(file)); %#ok<NASGU>
fprintf(file,'%s\n',jsonencode(O));
end

function out=evaluate(x,fit,steps)
f=x.features(:);
z=min(max((f-fit.center(:))./fit.scale(:),-4),4);
preferred=min(max(fit.coef(1)+z'*fit.coef(2:end),.08),1);
w=reshape(x.weights,x.n_hf,x.n).';
lg=reshape(x.logs,x.n_hf,x.n).';
on=logical(x.mask(:));
offset=x.offset(:);
target=x.target;
alpha=zeros(x.n,1);
center=0;
reach=abs(target)<=1e-10;
plateau=true;
if any(on)
    upper=mean(gain(w,lg,double(on)));
    reach=target>=-1e-10 && target<=upper+1e-10;
    plateau=upper<=1e-12;
    lo=-max(offset(on));
    hi=1-min(offset(on));
    if plateau
        center=preferred;
    elseif target<=0
        center=lo;
    elseif target>=upper
        center=hi;
    else
        for i=1:steps
            mid=(lo+hi)/2;
            if mean(gain(w,lg,dose(mid,on,offset)))<target
                lo=mid;
            else
                hi=mid;
            end
        end
        center=(lo+hi)/2;
    end
    alpha=dose(center,on,offset);
end
actual=mean(gain(w,lg,alpha));
logop=reshape(x.log_real+1i*x.log_imag,x.n_freq,x.n).';
seen=reshape(x.obs_re+1i*x.obs_im,x.n_freq,x.n).';
truth=reshape(x.truth_re+1i*x.truth_im,x.n_freq,x.n).';
restored=seen.*exp(alpha.*logop);
quotient=vecnorm(restored-truth,2,2)./vecnorm(truth,2,2);
cert=x.verification(:);
a=x.anchor(:);
usable=isfinite(cert)&isfinite(a);
disagree=usable & abs(cert-a)>3*hypot(x.anchor_sigma(:),x.verification_sigma(:));
refused=logical(x.required(:)) & (~logical(x.attested(:)) | ~usable | disagree);
out=struct('alpha',alpha,'active',alpha>0,'l2',quotient,'predicted_dose',preferred, ...
    'source_reject',refused,'source_disagreement',disagree,'target',target,'actual',actual, ...
    'center',center,'reachable',reach,'plateau',plateau,'zero_clip',nnz(on & alpha<=0), ...
    'one_clip',nnz(on & alpha>=1));
end

function a=dose(center,on,offset)
a=min(max(center+offset,0),1);
a(~on)=0;
end

function d=gain(w,l,a)
t=sum(w,2);
value=sum(w.*exp(2*l.*a),2);
positive=t>0;
d=zeros(size(t));
d(positive)=10*log10(value(positive)./t(positive));
end
