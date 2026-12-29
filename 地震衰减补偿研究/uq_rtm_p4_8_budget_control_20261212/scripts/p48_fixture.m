function p48_fixture(inputFile, outputFile)
% Independently evaluate the P4.8 fixed input rows in an existing MATLAB session.
assert(~isfile(outputFile));
D=jsondecode(fileread(inputFile));
distribution=reshape(D.distribution,3,[]).';
O.version=version;
for j=1:numel(D.cases)
    x=D.cases(j);
    O.cases(j).name=x.name;
    O.cases(j).values=calculate(x.inputs,D.fit,D.steps,D.shrink,distribution);
end
file=fopen(outputFile,'w','n','UTF-8');
assert(file>0);
closer=onCleanup(@() fclose(file)); %#ok<NASGU>
fprintf(file,'%s\n',jsonencode(O));
end

function y=calculate(x,fit,steps,shrink,distribution)
train=reshape(x.train,3,[]).';
lg=reshape(x.lg,3,[]).';
raw=reshape(x.raw,3,[]).';
a=x.dose(:);
on=a>0;
z=min(max((x.features(:)-fit.center(:))./fit.scale(:),-4),4);
pred=min(max(fit.coef(1)+z'*fit.coef(2:end),.08),1);
b46=budget(train,lg,a);
b47=budget(train,lg,pred*on);
fallback=x.n<8 || any(~isfinite(raw),'all');
w=.5;
if ~fallback
    raw=sort(raw,1);
    i=1+(x.n-1)*.25;
    j=1+(x.n-1)*.75;
    lo=raw(floor(i),:)+(i-floor(i))*(raw(ceil(i),:)-raw(floor(i),:));
    hi=raw(floor(j),:)+(j-floor(j))*(raw(ceil(j),:)-raw(floor(j),:));
    p=mean(distribution<=(hi-lo),1);
    w=min(max((mean(p)-.25)/.5,0),1);
end
weights=[0,.25,.5,.75,1,w];
targets=b46+weights*(b47-b46);
alpha=zeros(x.n,6);
offset=zeros(x.n,1);
prefer=0;
if any(on)
    prefer=mean(a(on));
    offset(on)=shrink*(a(on)-prefer);
end
for j=1:6
    alpha(:,j)=match(train,lg,on,offset,targets(j),prefer+weights(j)*(pred-prefer),steps);
end
[fixed,reach,plateau]=match(train,lg,on,offset,x.target,pred,steps);
a=x.anchor(:);
v=x.verification(:);
se=x.se(:);
usable=isfinite(a)&isfinite(v);
conflict=usable&abs(a-v)>3*hypot(se,se);
required=logical(x.required(:));
old=required&(~usable|conflict);
distinct=x.root1(:)>0 & x.root2(:)>0 & x.root1(:)~=x.root2(:);
chain=old | (required & (~distinct | ~isfinite(se) | se<=0));
y=struct('pred',pred,'b46',b46,'b47',b47,'weights',weights,'fallback',fallback, ...
    'targets',targets,'alpha',alpha(:),'fixed_alpha',fixed,'fixed_reachable',reach,'fixed_plateau',plateau, ...
    'fixed_actual',budget(train,lg,fixed),'fixed_zero',nnz(on & fixed<=0),'fixed_one',nnz(on & fixed>=1), ...
    'old_refused',old,'chain_refused',chain,'source_conflict',conflict);
end

function [alpha,reach,plateau]=match(train,lg,on,offset,target,preferred,steps)
alpha=zeros(size(on));
top=budget(train,lg,double(on));
reach=target>=-1e-10 && target<=top+1e-10;
plateau=top<=1e-12;
if ~any(on)
    return;
end
lo=-max(offset(on));
hi=1-min(offset(on));
if plateau
    center=preferred;
elseif target<=0
    center=lo;
elseif target>=top
    center=hi;
else
    for i=1:steps
        mid=(lo+hi)/2;
        if budget(train,lg,dose(mid,on,offset))<target
            lo=mid;
        else
            hi=mid;
        end
    end
    center=(lo+hi)/2;
end
alpha=dose(center,on,offset);
end

function alpha=dose(c,on,offset)
alpha=min(max(c+offset,0),1);
alpha(~on)=0;
end

function db=budget(train,lg,a)
q=sum(train,2);
p=sum(train.*exp(2*lg.*a),2);
ratio=ones(size(q));
positive=q>0;
ratio(positive)=p(positive)./q(positive);
db=mean(10*log10(ratio));
end
