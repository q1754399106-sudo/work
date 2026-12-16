"""Audit probe v2 (NOT production code): 1D v(z) kinematic model of tier A as written in 01_PROPOSAL_v2. Seeds 71xxxxx only."""
import numpy as np
TH=np.deg2rad([0,12,20,26,32,38.]); FT=np.arange(12,24.01,.5)
WINS={'std':dict(anc=(400,700),res1=(1100,1500),res2=(1700,2100)),'mid':dict(anc=(400,800),res1=(1050,1550),res2=(1650,2150)),
      'wide':dict(anc=(400,850),res1=(1000,1600),res2=(1600,2200))}
DZ=5.; zg=np.arange(0,2400+DZ,DZ); zm=zg[:-1]+DZ/2; z=np.arange(150,2280.1,5.)
VG=lambda q:1800+.5*np.asarray(q,float); VC=lambda q:2400+0*np.asarray(q,float); VR=lambda q:2400-.35*np.asarray(q,float)
cum=lambda y:np.concatenate([[0],np.cumsum(y*DZ)])
def tau(p,v): return np.interp(z,zg,cum(2*np.sqrt(np.maximum(v(zm)**-2-p*p,1e-12))))
def att(p,v,eta,at=z): return np.interp(at,zg,cum(2*eta(zm)/v(zm)/np.sqrt(np.maximum(1-(p*v(zm))**2,1e-3))))
cst=lambda e:(lambda q:e+0*q); ovb=lambda d:(lambda q:np.where(q<=400,.025,d))
def widx(w): a,b=w; i=np.where((z>=a)&(z<=b))[0]; return i,.5-.5*np.cos(2*np.pi*(z[i]-a)/(b-a)),(a+b)/2
def abar(w,v,eta,vref=None):
    i,hw,zc=widx(w); vr=v if vref is None else vref
    return np.array([(hw**2*att(np.sin(t)/vr(zc),v,eta,z[i])).sum()/(hw**2).sum() for t in TH])
def design(W,r,v=VG):
    A=(abar(W[r],v,cst(1.))-abar(W['anc'],v,cst(1.)))/np.cos(TH); x=-np.pi*np.outer(FT-FT.mean(),A-A.mean())
    g=(x/(x*x).sum()).ravel()                      # two-way centred weights: estimate = g . dL
    a0=A[0]; xv=FT-FT.mean(); gv=np.zeros((FT.size,TH.size)); gv[:,0]=-xv/(xv*xv).sum()/np.pi/a0
    return g,gv.ravel(),A,a0
def pred(W,r,eta,v=VG): g=design(W,r,v)[0]; return float(g@(-np.pi*np.outer(FT,(abar(W[r],v,eta)-abar(W['anc'],v,eta))/np.cos(TH))).ravel())
rick=lambda f:(f/20)**2*np.exp(1-(f/20)**2)
def wf(f,band):
    lo,hi,t=band
    if f<lo-1e-9 or f>hi+1e-9: return 0.
    if t==0: return 1.
    e=min(f-lo,hi-f); return 1. if e>=t else .5-.5*np.cos(np.pi*e/t)
BANDS={'10-34':(10,34,0),'10-34t2':(10,34,2),'8-38t3':(8,38,3)}
def build(win,etas,bands=('8-38t3',),v=VG,jac=True,hmax=400,S2=True):
    """returns M[(band,wav)][window][eta] : complex (nFT*nTH, nz) matrix acting on real reflectivity r(z)"""
    W=WINS[win]; p=np.arange(-.40,.4001,.004)*1e-3; h=np.arange(-hmax,hmax+1,10.); hf=.75*hmax
    MSK=np.clip((.97-np.abs(p)[:,None]*v(z)[None])/.06,0,1); TAU=np.array([tau(q,v) for q in p])
    wh=np.where(np.abs(h)<=hf,1,.5+.5*np.cos(np.pi*(np.abs(h)-hf)/(hmax-hf))); C=np.cos(np.outer(np.linspace(0,.6,12001),h))@wh
    Wh=lambda k:np.interp(np.abs(k),np.linspace(0,.6,12001),C,right=0.)
    fs=np.arange(8,38.01,.4); out={(b,s):{w:{e:0 for e in etas} for w in W} for b in bands for s in('flat','rick')}
    AT={e:np.array([att(q,v,etas[e]) for q in p]) for e in etas}
    for w,ab in W.items():
        i,hw,zc=widx(ab)
        ph=np.array([hw*np.exp(-2j*np.pi*ft/np.cos(t)*(tau(np.sin(t)/v(zc),v)[i]-np.interp(zc,z,tau(np.sin(t)/v(zc),v)))) for ft in FT for t in TH])
        kh=np.array([4*np.pi*ft*np.tan(t)/v(zc) for ft in FT for t in TH])
        for bnd in bands:
            for x in fs:
                f=x if bnd=='8-38t3' else x  # 0.4 Hz grid; 10-34 uses the subset 10.0:0.4:34
                a=wf(f,BANDS[bnd])
                if a==0: continue
                E=MSK[:,i]*np.exp(2j*np.pi*f*TAU[:,i]); k=4*np.pi*f*p
                K1=Wh(k[None]-kh[:,None])*(ph@E.T); K2=Wh(k[None]+kh[:,None])*(ph@E.conj().T)
                for e in etas:
                    Dm=MSK*np.exp(-2j*np.pi*f*TAU-np.pi*f*AT[e]); m=(K1@Dm+K2@Dm.conj())*a*(f if jac else 1.)
                    out[bnd,'flat'][w][e]=out[bnd,'flat'][w][e]+m; s=rick(f); out[bnd,'rick'][w][e]=out[bnd,'rick'][w][e]+m*(s*s if S2 else s)
    return out
nt=4096; dt=.002; fa=np.abs(np.fft.fftfreq(nt,dt)); NX=40; B=8
bp=np.clip((fa-2)/3,0,1)*np.clip((60-fa)/12,0,1); bl=np.clip((z-850)/100,0,1)[:,None]
def tw(v): return np.interp(z,zg,cum(2/v(zm)))
def noise_tr(seed,nx=NX,dx=50.,sx=150.):
    r=np.random.default_rng(seed); m=int(4*sx/dx); g=np.exp(-.5*(np.arange(-m,m+1)*dx/sx)**2); g/=np.sqrt((g*g).sum())
    R=r.standard_normal((nt,nx+2*m)); return np.fft.fft(np.array([np.convolve(q,g,'valid') for q in R]),axis=0)*bp[:,None]
def synth(RF,col,v=VG):
    q=np.fft.ifft(RF*col[:,None],axis=0).real; t=tw(v)/dt; j=t.astype(int); fr=(t-j)[:,None]
    a=[-fr*(fr-1)*(fr-2)/6,(fr+1)*(fr-1)*(fr-2)/2,-(fr+1)*fr*(fr-2)/2,(fr+1)*fr*(fr-1)/6]
    return sum(a[k]*q[j-1+k] for k in range(4))
ones=np.ones(nt); colr=lambda c:(np.maximum(fa,1)/20)**c
def refl(seed,c=0,v=VG):
    RF=noise_tr(seed); b=synth(RF,ones,v); return b if c==0 else (1-bl)*b+bl*synth(RF,colr(c),v)
def EB(M,d): P=np.abs(M@d)**2; return P.reshape(P.shape[0],B,-1).sum(2)      # block power sums
def reads(Er,Ea,G):
    """G (k,ncell) weights -> full estimates and jackknife SE, in 1000/Q"""
    L=lambda E:.5*np.log(np.column_stack([E.sum(1),E.sum(1,keepdims=True)-E])); Y=1e3*(G@(L(Er)-L(Ea)))
    J=Y[:,1:]; return Y[:,0],np.sqrt((B-1)/B*((J-J.mean(1,keepdims=True))**2).sum(1))
