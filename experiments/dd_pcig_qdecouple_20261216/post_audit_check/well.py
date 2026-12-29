# Auditor's independent W pipeline (own LAS parser, processing, bootstrap, forward). No executor import.
import os
for k in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='4'
import numpy as np, json, sys, csv, time
R=sys.argv[1]; D=sys.argv[2]; sys.path.insert(0,R+'/review_probe_v3'); import pk, pk3
Z=np.load(R+'/results/per_seed.npz'); J=json.load(open(R+'/results/raw_results.json',encoding='utf8')); FZ=json.load(open(R+'/results/freeze_params.json'))['t_cal']['wide']; T=[FZ['res1'],FZ['res2']]
def las(f):
    c=[];d=[];s=''
    for l in open(f,encoding='latin1'):
        if l.startswith('~'): s=l[1].upper(); continue
        if l.startswith('#') or not l.strip(): continue
        if s=='C': c.append(l.split('.')[0].strip())
        if s=='A': d.append([float(x) for x in l.split()])
    a=np.array(d); a[a==-999.25]=np.nan; return {k:a[:,i] for i,k in enumerate(c)},c
def medf(x,n):
    h=n//2; p=np.concatenate([np.full(h,np.nan),x,np.full(h,np.nan)]); w=np.sort(np.lib.stride_tricks.sliding_window_view(p,n),axis=1); k=np.isfinite(w).sum(1); o=np.full(x.size,np.nan); g=k>0; i=np.where(g)[0]
    o[g]=.5*(w[i,(k[g]-1)//2]+w[i,k[g]//2]); return o
def proc(L,sv,n=11,dt=.002):
    md=L[next(iter(L))]; tv=np.interp(md,sv['md_m'],sv['tvdss_m']); raw=[304800/L['DT'],304800/L['DTS'],L['RHOB']]; q=[medf(np.where(np.isfinite(x),x,np.nan),n) for x in raw]
    ok=np.isfinite(q[0])&np.isfinite(q[1])&np.isfinite(q[2]); rt=q[0]/q[1]; ok&=(rt>=1.4)&(rt<=4)&(q[2]>=1.8)&(q[2]<=3.2); rawbad=~np.isfinite(np.array(raw)).all(0)
    g=np.where(ok)[0]; br=np.where(np.diff(md[g])>10)[0]+1; S=[]
    for s in np.split(g,br):
        a,b=s[0],s[-1]+1; m=md[a:b]; vp,vs,rh=[np.interp(m,md[s],x[s]) for x in q]; tz=tv[a:b]; t=np.concatenate([[0],np.cumsum(np.diff(tz)*(1/vp[1:]+1/vp[:-1]))])
        if t[-1]<.15: print('  short seg MD %.1f-%.1f twt %.3f'%(m[0],m[-1],t[-1])); continue
        assert (np.diff(t)>=0).all(); k=(t/dt).astype(int); u=np.unique(k); B=[]
        for j in u: i=k==j; B.append([rh[i].mean(),1/np.mean(1/(rh[i]*vp[i]**2)),1/np.mean(1/(rh[i]*vs[i]**2))])
        B=np.array(B); l=np.log(np.c_[np.sqrt(B[:,1]/B[:,0]),np.sqrt(B[:,2]/B[:,0]),B[:,0]]); S.append(dict(md=(m[0],m[-1]),tvd=(tz[0],tz[-1]),twt=t[-1],x=np.diff(l,axis=0),K=B[:,2]/B[:,1],n=b-a,miss=int((~ok|rawbad)[a:b].sum()),missfilt=int((~ok)[a:b].sum())))
    return S
def Sig(xs,dt=.002,hi=26):
    f=np.fft.rfftfreq(4096,dt); i=(f>=10)&(f<=hi); s=0
    for x in xs:
        n=len(x); e=np.minimum(np.arange(n),n-1-np.arange(n))/(.1*n); w=np.where(e<1,.5-.5*np.cos(np.pi*e),1); X=np.fft.rfft((x-x.mean(0))*w[:,None],4096,axis=0)[i]; s=s+np.einsum('fi,fj->ij',X,X.conj()).real
    return s
def Cf(S,K): v,U=np.linalg.eigh(S); c=np.array([[.5,0,.5],[0,-4*K,-2*K],[.5,0,0]])@(U*np.sqrt(np.clip(v,0,None)))@U.T; return c/np.linalg.norm(c)
W={'F-11 A':('15_9_F_11A_NPD7079.las','15_9_F_11A_survey.csv',490011),'F-1 A':('15_9_F_1A_NPD7224.las','15_9_F_1A_survey.csv',490012)}
C=[];own=[]
for wi,(nm,(f,s,sd)) in enumerate(W.items()):
    L,names=las(D+'/'+f); rows=list(csv.DictReader(open(D+'/'+s,encoding='utf-8-sig'))); sv={k:np.array([float(r[k]) for r in rows]) for k in('md_m','tvdss_m')}
    print(nm,'curves',names[:30]); S=proc(L,sv); xs=[q['x'] for q in S]; K=np.mean(np.concatenate([q['K'] for q in S])); Sg=Sig(xs); w=J['well'][nm]
    for q in S: print('  seg',q['md'],q['tvd'],'twt %.6f n %d miss %d (after filter only %d) nd %d'%(q['twt'],q['n'],q['miss'],q['missfilt'],len(q['x'])))
    print('  K',K,w['K'],' max|dSigma|',abs(Sg-np.array(w['Sigma'])).max(),' corr',(Sg/np.sqrt(np.outer(np.diag(Sg),np.diag(Sg))))[[0,0,1],[1,2,2]],w['corr'])
    A=np.array([.5,0,.5]);B=np.array([.5,-4*K,-2*K]); print('  corrAB',A@Sg@B/np.sqrt((A@Sg@A)*(B@Sg@B)),w['corr_AB'],' A->B regression slope',A@Sg@B/(A@Sg@A))
    off=204*wi; c0=Cf(Sg,K); print('  coeff diff',abs(c0-Z['coeff'][off]).max()); C.append(c0)
    rg=np.random.default_rng(sd); same=[Cf(Sig([rg.multivariate_normal(np.zeros(3),Sg,len(x)) for x in xs]),K) for _ in range(200)]; print('  same-seed bootstrap coeff diff',max(abs(a-b).max() for a,b in zip(same,Z['coeff'][off+1:off+201])))
    sen=[Cf(Sig(xs,hi=60),K)]; 
    for n,dt in((31,.002),(11,.001)): Q=proc(L,sv,n,dt); sen.append(Cf(Sig([q['x'] for q in Q],dt),np.mean(np.concatenate([q['K'] for q in Q]))))
    print('  sensitivity coeff diff',[float(abs(a-b).max()) for a,b in zip(sen,Z['coeff'][off+201:off+204])]); C+=same+sen
    if len(L)and 'CALI' in L: cc=L['CALI']-L['BS']; print('  CALI-BS>2 frac all',np.mean(cc[np.isfinite(cc)]>2))
C=np.array(C); N=int(sys.argv[3]); M=pk3.mats({0:pk.cst(0.),10:pk.cst(.01)},basis=3); G={q:pk.design(pk3.W,q)[0] for q in('res1','res2')}; t0=time.time()
def est(Y):  # Y window-> (3 factors,3 chan,cells,x) ; block Gram then contraction for all coeffs
    LL={}
    for w,y in Y.items():
        y=y.reshape(9,-1,8,5); g=np.einsum('acbx,dcbx->cbad',y,y.conj()).real; c=C.reshape(len(C),9); P=np.einsum('na,cbad,nd->ncb',c,g,c,optimize=True); P=P; t=P.sum(2,keepdims=True); LL[w]=.5*np.log(np.concatenate([t,t-P],2))
    o=[]
    for q in G: y=1e3*np.einsum('c,ncj->nj',G[q],LL[q]-LL['anc']); d=y[:,1:]; o.append(np.stack([y[:,0],np.sqrt(7/8*((d-d.mean(1,keepdims=True))**2).sum(1))],-1))
    return np.stack(o,1)
ids=np.arange(600) if N>=600 else np.random.default_rng(1).choice(600,N,replace=False); H=[];m=0;m0=0
for a,n in enumerate(ids):
    r=[pk.refl(s+n) for s in(450001,460001,470001)]
    h=est({w:np.array([[M[w][10,b]@x for x in r] for b in range(3)]) for w in M}); H.append(h); m=max(m,np.abs(h-Z['h10'][n]).max())
    h0=est({w:np.array([[M[w][0,b]@x for x in r] for b in range(3)]) for w in M})[[0,204]]; m0=max(m0,np.abs(h0-Z['h0'][n]).max())
H=np.array(H); print('forward: realisations',len(ids),'max|diff| h10 %.2e h0 %.2e'%(m,m0),'%.0fs'%(time.time()-t0))
on=lambda h:(h[...,0]>1000/600)&(h[...,0]<1000/30)&(h[...,0]/h[...,1]>np.array(T))
for src,h in(('mine',H),('npz',Z['h10'])):
    p=on(h).mean(0)
    for wi,nm in enumerate(W):
        o=204*wi; ci=np.percentile(p[o+1:o+201],[2.5,97.5],axis=0).T
        for a,q in enumerate(G): print(src,nm,q,'P=%.4f CI=[%.4f,%.4f]'%(p[o,a],*ci[a]),'FAIL' if ci[a][1]<.5 else 'PASS' if ci[a][0]>=.5 else 'UNDET','max boot P %.3f'%p[o+1:o+201,a].max(),'sens',p[o+201:o+204,a],'| est mean %.2f sd %.2f median %.2f'%(h[:,o,a,0].mean(),h[:,o,a,0].std(ddof=1),np.median(h[:,o,a,0])),'mean SE %.2f'%h[:,o,a,1].mean(),'frac<1.67 %.3f frac>33.3 %.3f'%((h[:,o,a,0]<=1000/600).mean(),(h[:,o,a,0]>=1000/30).mean()))
