"""Audit probe v3 (NOT production code). Adds to pk.py: angle factor applied at the LOCAL angle asin(p v(z)) (bases 1, sin2, tan2),
per-window calibration, data-domain noise with Ricker whitening. Wide window, 8-38 Hz / 3 Hz taper only. Seeds 75xxxxx / 76xxxxx."""
import numpy as np, pk
W=pk.WINS['wide']; BD=(8,38,3); FS=np.arange(8,38.01,.4); RES=('res1','res2'); PG=np.arange(-.40,.4001,.004)*1e-3
def mats(etas,basis=3,v=pk.VG,keepK=False,hmax=400.):
    z=pk.z; h=np.arange(-hmax,hmax+1,10.); hf=.75*hmax; wh=np.where(np.abs(h)<=hf,1,.5+.5*np.cos(np.pi*(np.abs(h)-hf)/(hmax-hf)))
    kk=np.linspace(0,.6,12001); C=np.cos(np.outer(kk,h))@wh; Wh=lambda k:np.interp(np.abs(k),kk,C,right=0.)
    s=np.abs(PG)[:,None]*v(z)[None]; MSK=np.clip((.97-s)/.06,0,1); s2=np.minimum(s,.97)**2; AMP=[np.ones_like(s2),s2,s2/(1-s2)][:basis]
    TAU=np.array([pk.tau(q,v) for q in PG]); AT={e:np.array([pk.att(q,v,etas[e]) for q in PG]) for e in etas}
    M={w:{(e,b):0 for e in etas for b in range(basis)} for w in W}; KK={w:[] for w in W}
    for w,ab in W.items():
        i,hw,zc=pk.widx(ab)
        ph=np.array([hw*np.exp(-2j*np.pi*ft/np.cos(t)*(pk.tau(np.sin(t)/v(zc),v)[i]-np.interp(zc,z,pk.tau(np.sin(t)/v(zc),v)))) for ft in pk.FT for t in pk.TH])
        kh=np.array([4*np.pi*ft*np.tan(t)/v(zc) for ft in pk.FT for t in pk.TH])
        for f in FS:
            a=pk.wf(f,BD)
            if a==0: KK[w].append(None); continue
            E=MSK[:,i]*np.exp(2j*np.pi*f*TAU[:,i]); k=4*np.pi*f*PG
            K1=Wh(k[None]-kh[:,None])*(ph@E.T)*a*f; K2=Wh(k[None]+kh[:,None])*(ph@E.conj().T)*a*f
            if keepK: KK[w].append((K1,K2))
            for e in etas:
                D=MSK*np.exp(-2j*np.pi*f*TAU-np.pi*f*AT[e])
                for b in range(basis): M[w][e,b]=M[w][e,b]+(K1*1)@(D*AMP[b])+K2@(D*AMP[b]).conj()
    return (M,KK,MSK,TAU) if keepK else M
EBx=lambda X:(lambda P:P.reshape(P.shape[0],pk.B,-1).sum(2))(np.abs(X)**2)
