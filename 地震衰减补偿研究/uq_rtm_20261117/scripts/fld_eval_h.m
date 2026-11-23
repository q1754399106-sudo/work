function R=fld_eval_h(dname)
% Stage 4H indicators (PLAN_STAGE4H_ZH.md section 4) -> analysis/stage4h_field.json.
% As fld_eval.m (same reservoir window, wells, +-20 m trace average, +-30 m depth shift, 40 m background removal),
% with lengths in metres (6.25 m grid), the well series at its own 10 m spacing, and two tie bands:
%  tie_fix : FIXED wavenumber band k = 2 f / v_r for f = 8-40 Hz, v_r = median migration velocity in the reservoir window
%            (primary; does not depend on any image);
%  tie_r0  : the R0 -10 dB band, as stage 4 (descriptive).
if nargin<1,dname='fld45';end
P=fld_setup(dname);I=load(fullfile(P.cache,'images.mat'));S=load(fullfile(P.cache,'inv.mat'));
z=P.z(P.in{1});x=P.x(P.in{2});meth=[{'R0'} I.meta.methods];ms=I.meta.m;
img=@(q,k) prep(I.(q)(:,min(k,size(I.(q),2))),P);
wz=z>=2600&z<=3200;wx=x>=-2500&x<=1500;vm=P.vmig(P.in{1},P.in{2});vr=median(vm(wz,wx),'all');
R.v_r=vr;R.kfix=2*[8 40]/vr*1000;                                            % cycles / km
n=512;kz=(0:n/2)/(n*P.dx)*1000;spec=@(A) mean(abs(fft(A(wz,wx).*hann(nnz(wz)),n)),2);
s0=spec(img('R0',1));s0=s0(1:n/2+1);[R.R0.bw10,R.R0.cen]=band(kz,s0);R.kz=kz;
for q=meth(2:end)
 for k=1:numel(ms),s=spec(img(q{1},k));s=s(1:n/2+1);[b,c]=band(kz,s);R.(q{1}).bw10(k,:)=b;R.(q{1}).cen(k)=c;end
end
na=round(20/P.dx);
for w={'F-5','F-14'}
 fid=fopen(fullfile(P.root,'cache','fld',['well_' w{1} '.bin']));a=fread(fid,Inf,'single');fclose(fid);a=reshape(a,4,[])';
 zw=a(:,1);sw=a(:,2);rw=a(:,4);dzw=median(diff(zw));ns_=round(30/dzw);[~,iz]=min(abs(z(:)-zw'),[],1);
 for bnd={'fix','r0'}
  if strcmp(bnd{1},'fix'),lo=R.kfix(1);hi=R.kfix(2);else,lo=R.R0.bw10(1);hi=R.R0.bw10(2);end
  rb=bandpass_z(rw,dzw,lo,hi);
  for q=meth
   for k=1:(1+(numel(ms)-1)*~strcmp(q{1},'R0'))
    A=img(q{1},k);tr=zeros(numel(zw),1);
    for i=1:numel(zw),[~,j]=min(abs(x-sw(i)));tr(i)=mean(A(iz(i),max(j-na,1):min(j+na,numel(x))));end
    tr=bandpass_z(tr,dzw,lo,hi);best=-Inf;for L=-ns_:ns_,c=cc(circshift(tr,L),rb);if c>best,best=c;end,end
    R.(q{1}).(['tie_' bnd{1} '_' strrep(w{1},'-','')])(k)=best;
   end
  end
 end
end
wr=wz'&wx;R.snr_med=1./median(S.iv(wr(:),:),1);R.snr_med_b300=1./median(S.iv3(wr(:),:),1);R.f=P.f;R.fcut=I.meta.fcut;R.m=ms;R.methods=meth;
fid=fopen(fullfile(P.root,'analysis','stage4h_field.json'),'w');fprintf(fid,'%s',jsonencode(R,'PrettyPrint',true));fclose(fid);
fprintf('v_r %.0f m/s, fixed band %.1f-%.1f cycles/km, R0 band %.1f-%.1f\n',vr,R.kfix,R.R0.bw10);
for q=meth
 fprintf('%-6s fix F5 %s | F14 %s || r0 F5 %s\n',q{1},mat2str(R.(q{1}).tie_fix_F5,3),mat2str(R.(q{1}).tie_fix_F14,3),mat2str(R.(q{1}).tie_r0_F5,3));
end
end

function [b,c]=band(k,s)
s=s(:)';[m,i]=max(s);t=m*10^(-10/20);l=find(s(1:i)<t,1,'last');h=i-1+find(s(i:end)<t,1);
if isempty(l),l=1;end;if isempty(h),h=numel(s);end;b=[k(l) k(h)];c=sum(k.*s.^2)/sum(s.^2);
end

function y=bandpass_z(r,dx,lo,hi)
n=2^nextpow2(4*numel(r));R=fft(r,n);k=abs([0:n/2 -n/2+1:-1]')/(n*dx)*1000;y=real(ifft(R.*(k>=lo&k<=hi)));y=y(1:numel(r));
end

function c=cc(a,b),a=a-mean(a);b=b-mean(b);c=(a'*b)/sqrt((a'*a)*(b'*b));end

function y=prep(img,P)
y=reshape(double(img),P.nzi,P.nxi);s=40/P.dx;m=ceil(3*s);h=exp(-.5*((-m:m)/s).^2);h=h/sum(h);   % 40 m background removal
y=y-conv2(h',1,[repmat(y(1,:),m,1);y;repmat(y(end,:),m,1)],'valid');y(P.z(P.in{1})<150,:)=0;
end
