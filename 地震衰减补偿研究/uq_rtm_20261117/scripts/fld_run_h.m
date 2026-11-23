function fld_run_h(dname)
% Stage 4H (PLAN_STAGE4H_ZH.md): the stage-4 field migration (fld_run.m) on the 6.25 m grid, 4-45 Hz (cache/<dname>,
% default 'fld45'). Changes against fld_run.m, all fixed before the run:
%  - pass 1 (noise estimate) on every second frequency; the band-summed 1/snr (+-5 Hz, 400 m box) is formed from those
%    frequencies and interpolated linearly in f to all frequencies;
%  - pass 1 also forms the block-polarity estimate B = 300 (one random sign per shot, PLAN_BLOCKFLIP_ZH.md);
%  - pass 2: m = 0.6 0.85 1 1.2 1.4; methods of stage 4 plus W1b, UQW1b (W1, UQW1 with the B = 300 estimate).
% Outputs cache/<dname>/inv.mat, images.mat; resumable (state1.mat, state2.mat every 5 frequencies).
if nargin<1,dname='fld45';end
P=fld_setup(dname);maxNumCompThreads(P.threads);out=P.cache;
ns=P.nshot;N=P.nz*P.nx;[Zi,Xi]=ndgrid(P.in{1},P.in{2});lin=sub2ind([P.nz P.nx],Zi(:),Xi(:));nin=numel(lin);
irec=sub2ind([P.nz P.nx],P.rec_iz,P.rec_ix);isrc=sub2ind([P.nz P.nx],P.src_iz,P.src_ix);
col=sub2ind([N ns],irec,P.shot_of);W=P.W;nf=numel(P.f);
rng(20261118,'twister');EPS=single(2*(rand(P.ntrace,1)>.5)-1);              % B = 1, as stage 4
rng(20261118+300,'twister');s3=single(2*(rand(ns,1)>.5)-1);EPS3=s3(P.shot_of);   % B = 300: one sign per shot
J1=unique([1:2:nf nf]);                                                     % pass-1 frequencies
% ---------------- pass 1 ----------------
fi=fullfile(out,'inv.mat');
if ~isfile(fi)
 ck=fullfile(out,'state1.mat');I=zeros(nin,numel(J1),'single');If=I;If3=I;q0=0;
 if isfile(ck),S=load(ck);I=S.I;If=S.If;If3=S.If3;q0=S.q;end
 for q=q0+1:numel(J1)
  j=J1(q);t0=tic;f=P.f(j);[L,U,Pp,Qq,R]=lu(helm_op(P.vmig,f,P));
  b=zeros(N,ns);b(sub2ind([N ns],isrc,(1:ns)'))=-W(j)/P.dx^2;Us=Qq*(U\(L\(Pp*(R\b))));Us=conj(single(Us(lin,:)))*(2*pi*f)^2;
  for r=1:3
   b=zeros(N,ns);d=P.D(:,j);if r==2,d=d.*EPS;elseif r==3,d=d.*EPS3;end;b(col)=d;
   V=-(R\(Pp'*(L'\(U'\(Qq'*b)))))/P.dx^2;img=real(sum(Us.*single(V(lin,:)),2));clear V
   if r==1,I(:,q)=img;elseif r==2,If(:,q)=img;else,If3(:,q)=img;end
  end
  clear L U Pp Qq R Us b
  if mod(q,5)==0||q==numel(J1),save(ck,'I','If','If3','q','-v7.3');end
  fprintf('fldh pass 1 f %5.2f Hz (%d/%d): %.0f s\n',f,q,numel(J1),toc(t0));
 end
 bw=round(400/P.dx);f1=P.f(J1);iv1=zeros(nin,numel(J1),'single');iv31=iv1;
 for q=1:numel(J1)
  bnd=abs(f1-f1(q))<=5+1e-9;p=box(sum(I(:,bnd),2),P,bw);pf=box(sum(If(:,bnd),2),P,bw);pf3=box(sum(If3(:,bnd),2),P,bw);
  iv1(:,q)=min(pf./max(p-pf,realmin('single')),1e3);iv31(:,q)=min(pf3./max(p-pf3,realmin('single')),1e3);
 end
 iv=interp1(f1',double(iv1'),P.f')';iv=single(iv);iv3=single(interp1(f1',double(iv31'),P.f')');
 save(fi,'iv','iv3','-v7.3');clear I If If3 iv1 iv31
end
S=load(fi);INV=S.iv;INV3=S.iv3;
TS=fld_tstar(P,lin);
z=P.z(P.in{1});x=P.x(P.in{2});wr=(z>=2600&z<=3200)'&(x>=-2500&x<=1500);sm=1./median(INV(wr(:),:),1);
j0=find(P.f>=10,1);jj=j0;while jj<nf&&sm(jj+1)>=1,jj=jj+1;end;if sm(j0)<1,jj=j0;end;fcut=P.f(jj);
fprintf('LP cut-off %.2f Hz\n',fcut);
% ---------------- pass 2 ----------------
meth={'PH','IQ30','IQ70','LP','W0','UQW0','W1','UQW1','W1b','UQW1b'};ms=[.6 .85 1 1.2 1.4];
xmax=1.05*double(max(TS(:)))/min(ms);xg=single(linspace(0,xmax,1201));dxg=double(xg(2));
s30=gain_s(30);s70=gain_s(70);ck=fullfile(out,'state2.mat');Img=struct();j0=0;
if isfile(ck),S=load(ck);Img=S.Img;j0=S.j;end
for j=j0+1:nf
 t0=tic;f=P.f(j);[L,U,Pp,Qq,R]=lu(helm_op(P.vmig,f,P));
 b=zeros(N,ns);b(sub2ind([N ns],isrc,(1:ns)'))=-W(j)/P.dx^2;Us=Qq*(U\(L\(Pp*(R\b))));Us=conj(single(Us(lin,:)))*(2*pi*f)^2;
 b=zeros(N,ns);b(col)=P.D(:,j);V=single(-(R\(Pp'*(L'\(U'\(Qq'*b)))))/P.dx^2);V=V(lin,:);clear L U Pp Qq R b
 T0=uq_tab(f,xg,0,P.fref);T1=uq_tab(f,xg,P.sig,P.fref);iv=INV(:,j);iv3=INV3(:,j);
 Lf=single(f<=fcut-5)+single(f>fcut-5&f<fcut)*.5*(1+cos(pi*(f-fcut+5)/5));
 acc=struct();acc.R0=zeros(nin,1,'single');for q=meth,acc.(q{1})=zeros(nin,numel(ms),'single');end
 for c=1:ceil(ns/31)
  sh=(c-1)*31+1:min(c*31,ns);Cs=Us(:,sh).*V(:,sh);acc.R0=acc.R0+real(sum(Cs,2));
  for k=1:numel(ms)
   u=TS(:,sh)/ms(k)/dxg;i0=min(floor(u),numel(xg)-2);ww=u-single(i0);i0=i0+1;it=@(tb) tb(i0).*(1-ww)+tb(i0+1).*ww;
   A0=it(single(T0.A));C0=it(single(T0.C));P0=it(single(T0.P));A1=it(single(T1.A));C1=it(single(T1.C));P1=it(single(T1.P));
   for q=meth
    switch q{1}
     case 'PH',H=P0;
     case 'IQ30',H=(A0+s30*P0.*C0)./(1+s30*C0);
     case 'IQ70',H=(A0+s70*P0.*C0)./(1+s70*C0);
     case 'LP',H=A0*Lf;
     case 'W0',H=A0./(1+s70*C0+iv);
     case 'UQW0',H=A1./(1+s70*C1+iv);
     case 'W1',H=(A0+s70*P0.*C0+P0.*iv)./(1+s70*C0+iv);
     case 'UQW1',H=(A1+s70*P1.*C1+P1.*iv)./(1+s70*C1+iv);
     case 'W1b',H=(A0+s70*P0.*C0+P0.*iv3)./(1+s70*C0+iv3);
     case 'UQW1b',H=(A1+s70*P1.*C1+P1.*iv3)./(1+s70*C1+iv3);
    end
    acc.(q{1})(:,k)=acc.(q{1})(:,k)+real(sum(H.*Cs,2));
   end
  end
 end
 clear Us V Cs
 for q=fieldnames(acc)',if isfield(Img,q{1}),Img.(q{1})=Img.(q{1})+acc.(q{1});else,Img.(q{1})=acc.(q{1});end,end
 if mod(j,5)==0||j==nf,save(ck,'Img','j','-v7.3');end
 fprintf('fldh pass 2 f %5.2f Hz (%d/%d): %.0f s\n',f,j,nf,toc(t0));
end
Img.meta=struct('methods',{meth},'m',ms,'fcut',fcut);save(fullfile(out,'images.mat'),'-struct','Img','-v7.3');
end

function y=box(v,P,bw)
y=reshape(v,P.nzi,P.nxi).^2;y=movmean(movmean(y,bw,1),bw,2);y=y(:);
end
