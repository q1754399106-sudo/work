# Auditor re-simulation on the SAME seeds (verification only, not a new experiment). Uses auditor's pk.py/pk3.py + own code; no executor import.
import os
for k in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='4'
import numpy as np, json, sys, time
R=sys.argv[1]; sys.path.insert(0,R+'/review_probe_v3'); import pk, pk3
Z=np.load(R+'/results/per_seed.npz'); J=json.load(open(R+'/results/raw_results.json',encoding='utf8'))
cs=[c for c in J['cells'] if c['res']=='res1' and c['method']=='R1@t_cal']; prim=[i for i,c in enumerate(cs) if c['group'] in('G1','G5','G6','G7','G8')]; pi={i:k for k,i in enumerate(prim)}
RES=('res1','res2'); CC=(0,-.8,-.4,.4); V={'VG':pk.VG,'VC':pk.VC,'VR':pk.VR}; t0=time.time()
say=lambda *a:print('[%5.0fs]'%(time.time()-t0),*a,flush=True)
def jk(Er,Ea,G):   # returns full + 8 delete-one
    L=lambda E:.5*np.log(np.column_stack([E.sum(1),E.sum(1,keepdims=True)-E])); return 1e3*(G@(L(Er)-L(Ea)))
def rs(y): J_=y[...,1:]; return y[...,0],np.sqrt(7/8*((J_-J_.mean(-1,keepdims=True))**2).sum(-1))
def dsg(w,v): return {r:np.array(pk.design(pk.WINS[w],r,v)[:2]) for r in RES}
D={(w,v):dsg(w,V[v]) for w in('wide','mid','std') for v in V}
def rd(M,r,w='wide',v='VG'):  # M dict window-> matrix ; returns dict res-> (2 estimators, 9)
    E={k:pk.EB(m,r) for k,m in M.items()}; return {q:jk(E[q],E['anc'],D[w,v][q]) for q in RES}
et={e:pk.cst(e/1000) for e in(0,4,10)}
# ---- stage 1: DEV all seeds all windows
MM={w:pk.build(w,et) for w in('wide','mid','std')}; say('mats')
mx={}
nd=int(sys.argv[2])
for s in range(nd):
    i=s if nd==1000 else s*(1000//nd)
    rc=[pk.refl(310001+i,c) for c in CC]
    for w in MM:
        M={k:MM[w]['8-38t3','flat'][k][0] for k in('anc',)+RES}
        for c in range(4):
            o=rd(M,rc[c],w)
            for a,q in enumerate(RES):
                h,se=rs(o[q]); d=np.abs(np.array([h,se]).T-Z[w][i,c,:,a]); mx[w]=np.maximum(mx.get(w,0),d.max(0))
say('DEV seeds',nd,'max |diff| (est,se)',{k:v.tolist() for k,v in mx.items()})
# ---- stage 2: CONFIRM matrices
ov={e:pk.ovb(e/1000) for e in(0,4,10)}; mats={}
for w in MM:
    for wav in('flat','rick'): mats[w,'VG',400,True,wav]=MM[w]['8-38t3',wav]
mats['wide','VG',400,False,'flat']=pk.build('wide',et,jac=False)['8-38t3','flat']
for hm in(300,600): mats['wide','VG',hm,True,'flat']=pk.build('wide',{0:et[0]},hmax=hm)['8-38t3','flat']
for v in V: mats['ov',v]=pk.build('wide',ov if v=='VG' else {0:ov[0]},v=V[v])['8-38t3','flat']
for v in('VC','VR'): mats['wide',v,400,True,'flat']=pk.build('wide',{0:et[0]},v=V[v])['8-38t3','flat']
AB,KK,MSK,TAU=pk3.mats({e:et[e] for e in(0,10)},basis=3,keepK=True); say('mats2')
# fixed-f ablation, own implementation
F=pk3.FS; P=pk3.PG; H=np.arange(-400,401,10.); wh=np.where(abs(H)<=300,1,.5+.5*np.cos(np.pi*(abs(H)-300)/100)); fa=np.arange(14,28.01,.5); kk=np.linspace(0,.6,12001); CW=np.cos(np.outer(kk,H))@wh; Wh=lambda k:np.interp(abs(k),kk,CW,right=0.)
def abl(w,res):
    a,b=pk.WINS[w][res]; vr=pk.VG((a+b)/2); out={}; KQ={}
    for q in('anc',res):
        i,hw,zc=pk.widx(pk.WINS[w][q]); vc=pk.VG(zc); rows=[];kh=[]
        for f in fa:
            for th in pk.TH:
                p=np.sin(th)/vr; co=np.sqrt(1-(p*vc)**2); ft=f*co; T=pk.tau(p,pk.VG); rows.append(hw*np.exp(-2j*np.pi*ft/co*(T[i]-np.interp(zc,pk.z,T)))); kh.append(4*np.pi*ft*(p*vc/co)/vc)
        ph=np.array(rows); kh=np.array(kh); KQ[q]=[]
        for x in F:
            g=pk.wf(x,(8,38,3)); E=MSK[:,i]*np.exp(2j*np.pi*x*TAU[:,i]); k=4*np.pi*x*P
            KQ[q].append((Wh(k-kh[:,None])*(ph@E.T)*g,Wh(k+kh[:,None])*(ph@E.conj().T)*g))
    A=[]; 
    for q in('anc',res):
        i,hw,zc=pk.widx(pk.WINS[w][q]); A.append(np.array([(hw**2*pk.att(np.sin(t)/vr,pk.VG,pk.cst(1.),pk.z[i])).sum()/(hw**2).sum() for t in pk.TH]))
    A=A[1]-A[0]; X=-np.pi*np.outer(fa-fa.mean(),A-A.mean()); return KQ,(X/(X*X).sum()).ravel()
ATT={e:np.array([pk.att(q,pk.VG,et[e]) for q in P]) for e in et}
def abm(KQ,e,jac=True,S2=False):
    o={}
    for q,L in KQ.items():
        m=0
        for x,(k1,k2) in zip(F,L):
            d=MSK*np.exp(-2j*np.pi*x*TAU-np.pi*x*ATT[e]); m=m+(k1@d+k2@d.conj())*(x if jac else 1)*(pk.rick(x)**2 if S2 else 1)
        o[q]=m
    return o
need=set((c['window_set'],c['group']!='G8',c['whitened'] is False,c['eta']) for c in cs if c['group'] in('G1','G5','G6','G7','G8'))
AK={(w,q):abl(w,q) for w in MM for q in RES}; AM={(w,q,j,b,e):abm(AK[w,q][0],e,j,b) for (w,j,b,e) in need for q in RES}; say('abl mats')
zm=(pk.z>=1000)&(pk.z<=2200); g18=lambda g:(np.maximum(pk.fa,1)/18)**g
pickn=int(sys.argv[3]); seeds=np.random.default_rng(20261299).choice(1000,pickn,replace=False); W={}; WI={}
def hold(tag,d,i): 
    d=float(np.max(d)); 
    if d>W.get(tag,-1): W[tag]=d; WI[tag]=int(i)
for n,i in enumerate(seeds):
    RF=pk.noise_tr(410001+i); ones=pk.ones; rr={}
    def rf(c,v,ref=20): 
        b=pk.synth(RF,ones,V[v]); return b if c==0 else (1-pk.bl)*b+pk.bl*pk.synth(RF,(np.maximum(pk.fa,1)/ref)**c,V[v])
    base=rf(0,'VG'); ind=pk.refl(430001+i)
    nz=np.random.default_rng(420001+i).standard_normal((76,201,40,2)); nz=(nz[...,0]+1j*nz[...,1])/2**.5
    sd=[pk.rick(x)*(MSK*np.exp(-2j*np.pi*x*TAU))[:,zm]@base[zm] for x in F]; rms=np.sqrt(np.mean(np.abs(np.array(sd))**2))
    def nproj(K,b,jacin):   # K list of (K1,K2); pk3 K already include f ; abl K do not
        o=0
        for m,(x,kp) in enumerate(zip(F,K)):
            if kp is None or pk.rick(x)==0: continue
            u=nz[m]*(pk.rick(x) if b else 1/pk.rick(x))*(1 if jacin else x); o=o+kp[0]@u+kp[1]@u.conj()
        return o*rms
    NP={b:{q:nproj(KK[q],b,True) for q in KK} for b in(0,1)}; NA={(b,r):{q:nproj(AK['wide',r][0][q],b,False) for q in AK['wide',r][0]} for b in(0,1) for r in RES}
    for k,c in enumerate(cs):
        g,w,v,e=c['group'],c['window_set'],c['velocity'],c['eta']; un=c['whitened'] is False
        r=rf(c['colour'],v) if g!='G4' else base
        if g=='G4':
            a=c['AB']; b=2 if a['psi']=='tan' else 1; gm=a['gamma']; Y={}
            def B(x,own):
                return (1-pk.bl)*x+pk.bl*pk.synth(RF,g18(gm),pk.VG) if gm else x
            rb=a['rho']*B(base,1)+np.sqrt(1-a['rho']**2)*ind
            E={q:pk3.EBx(AB[q][e,0]@base+a['rho0']*(AB[q][e,b]@rb)) for q in AB}; o={q:jk(E[q],E['anc'],D['wide','VG'][q]) for q in RES}
        else:
            M=mats['ov',v] if c['overburden'] else mats[w,v,c['hmax'],g!='G8','rick' if un else 'flat']
            amp=None if c['snr_db'] is None else 10**(-c['snr_db']/20)
            E={q:pk3.EBx(M[q][e]@r+(0 if amp is None else amp*NP[int(un)][q])) for q in M}; o={q:jk(E[q],E['anc'],D[w,v][q]) for q in RES}
        for a_,q in enumerate(RES):
            h,s=rs(o[q]); hold(g+' R1',abs(np.array([h[0],s[0]])-Z['dd'][i,k,a_]),410001+i)
            if k in pi:
                hold(g+' loc',abs(np.array([h[1],s[1]])-Z['comparators'][i,pi[k],0,a_]),410001+i)
                m=AM[w,q,g!='G8',un,e]; E2={x:pk3.EBx(m[x]@r+(0 if amp is None else amp*NA[int(un),q][x])) for x in m}; ya=jk(E2[q],E2['anc'],AK[w,q][1][None])[0]; hA,sA=rs(ya)
                hold(g+' Abl',abs(np.array([hA,sA])-Z['comparators'][i,pi[k],1,a_]),410001+i)
                d=o[q][0]; l=o[q][1]; c_=lambda x,y:7/8*((x[1:]-x[1:].mean())*(y[1:]-y[1:].mean())).sum(); dl=l-d; wv=np.clip((c_(d,d)-c_(l,d))/(c_(dl,dl)+max(dl[0]**2-c_(dl,dl),0)),0,1); hR,sR=rs(d+wv*dl)
                hold(g+' R2',abs(np.array([hR,sR])-Z['comparators'][i,pi[k],2,a_]),410001+i)
    if n%5==4: say(n+1,{k:round(v,5) for k,v in W.items()})
say('FINAL',pickn,'seeds'); 
for k in sorted(W): print('%-8s max|diff|=%.3e seed %d'%(k,W[k],WI[k]))
