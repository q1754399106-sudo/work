"""Literal re-implementation from the text of 02_REVIEW_AND_SPEC_v3_FROZEN.md sections 3 and 4.5, compared with pk3.py. Self-test seeds 300001..300010; descriptive baselines 7800001..7800040."""
import numpy as np, pk, pk3
v=lambda z:1800+.5*z; zg=np.arange(0,2401,5.); zm=zg[:-1]+2.5; z=np.arange(150,2281,5.); p=np.arange(201)*.004e-3-.4e-3; f=8+.4*np.arange(76)
TH=np.deg2rad([0,12,20,26,32,38.]); FT=12+.5*np.arange(25); W={'anc':(400,850),'res1':(1000,1600),'res2':(1600,2200)}
cs=lambda y:np.concatenate([[0],np.cumsum(5*y)])
def tau(q,at): return np.interp(at,zg,cs(2*np.sqrt(np.maximum(v(zm)**-2-q*q,1e-12))))
def ts(q,e,at): return np.interp(at,zg,cs(2*e/(v(zm)*np.sqrt(np.maximum(1-(q*v(zm))**2,1e-3)))))
def refl(seed):
    r=np.random.default_rng(seed).standard_normal((4096,64)); k=np.arange(-12,13)*50.; g=np.exp(-k*k/2/150**2); g/=np.sqrt((g*g).sum())
    X=np.stack([np.convolve(a,g,'valid') for a in r]); F=np.abs(np.fft.fftfreq(4096,.002)); X=np.fft.ifft(np.fft.fft(X,axis=0)*(np.clip((F-2)/3,0,1)*np.clip((60-F)/12,0,1))[:,None],axis=0).real
    t=tau(0,z)/.002; j=np.floor(t).astype(int); a=(t-j)[:,None]
    return X[j-1]*(-a*(a-1)*(a-2)/6)+X[j]*((a+1)*(a-1)*(a-2)/2)+X[j+1]*(-(a+1)*a*(a-2)/2)+X[j+2]*((a+1)*a*(a-1)/6)
m=np.clip((.97-np.abs(p)[:,None]*v(z))/.06,0,1); T=np.array([tau(q,z) for q in p]); e_=np.minimum(f-8,38-f); wf=np.where(e_>=3,1,.5-.5*np.cos(np.pi*np.clip(e_,0,3)/3))
h=np.arange(-400,401,10.); wh=np.where(np.abs(h)<=300,1,.5+.5*np.cos(np.pi*(np.abs(h)-300)/100)); Wh=lambda k:np.cos(k[...,None]*h)@wh
def win(w): a,b=W[w]; i=(z>=a)&(z<=b); return i,.5-.5*np.cos(2*np.pi*(z[i]-a)/(b-a)),(a+b)/2
def abar(w,q): i,H,c=win(w); return (H**2*ts(q,1.,z[i])).sum()/(H**2).sum()
def data(r,eta): A=np.array([ts(q,eta,z) for q in p]); return np.concatenate([(m*np.exp(-2j*np.pi*F*T-np.pi*F*A))@r for F in f])
KCACHE={}
def oper(w,ft,q,kh,h0):
    key=(w,round(ft,9),round(q*1e9,3),round(kh,9),h0)
    if key not in KCACHE:
        i,H,c=win(w); ph=2*np.pi*ft/np.sqrt(1-(q*v(c))**2)*(tau(q,z[i])-tau(q,c)); g=H*np.exp(-1j*ph); P=np.exp(2j*np.pi*f[:,None,None]*T[None][:,:,i])*m[None][:,:,i]
        k=4*np.pi*f[:,None]*p; s_=(wf*f)[:,None]; KCACHE[key]=(((1 if h0 else Wh(k-kh))*s_*(P@g)).ravel(),((1 if h0 else Wh(k+kh))*s_*(P.conj()@g)).ravel())
    return KCACHE[key]
def project(D,w,ft,q,kh,h0=False):
    K1,K2=oper(w,ft,q,kh,h0); X=K1@D+K2@D.conj(); P=(np.abs(X)**2).reshape(8,5).sum(1); return .5*np.log(np.r_[P.sum(),P.sum()-P])
def dd(D,r):
    L={w:np.array([[project(D,w,ft,np.sin(t)/v(win(w)[2]),4*np.pi*ft*np.tan(t)/v(win(w)[2])) for t in TH] for ft in FT]) for w in('anc',r)}
    A=np.array([(abar(r,np.sin(t)/v(win(r)[2]))-abar('anc',np.sin(t)/v(win('anc')[2])))/np.cos(t) for t in TH]); x=-np.pi*np.outer(FT-FT.mean(),A-A.mean()); y=1e3*np.einsum('ij,ijk->k',x,L[r]-L['anc'])/(x*x).sum()
    return y[0],np.sqrt(7/8*((y[1:]-y[1:].mean())**2).sum()),A[0]
if __name__=='__main__':
    M=pk3.mats({0:pk.cst(0.),10:pk.cst(.01)},1); mx=0
    for s in(300001,300002):
        r=refl(s)
        for e in(0,10):
            D=data(r,e/1e3)
            for q in('res1','res2'):
                a=dd(D,q); b=pk.reads(pk3.EBx(M[q][e,0]@pk.refl(s)),pk3.EBx(M['anc'][e,0]@pk.refl(s)),pk.design(pk3.W,q)[0][None]); mx=max(mx,abs(a[0]-b[0][0]),abs(a[1]-b[1][0])); print(s,e,q,'spec %.4f %.4f  pk3 %.4f %.4f  a0 %.4f'%(a[0],a[1],b[0][0],b[1][0],a[2]),flush=True)
    print('max abs difference',mx,flush=True)
    ok=[]
    for s in range(7800001,7800041):
        r=refl(s); o=[]
        for e in(0,10):
            D=data(r,e/1e3)
            for q in('res1','res2'):
                a0=abar(q,0.)-abar('anc',0.)
                for lo,hi in((14,30),(12,24)):
                    F0=np.arange(lo,hi+.01,1.); d=np.array([project(D,q,x,0.,0.,True)[0]-project(D,'anc',x,0.,0.,True)[0] for x in F0]); o.append(-1e3*((F0-F0.mean())*d).sum()/np.pi/a0/((F0-F0.mean())**2).sum())
                F0=np.arange(14,28.01,1.); vc=v(win(q)[2]); va=v(win('anc')[2]); pk_=np.sin(TH)/vc; A=np.array([abar(q,x)-abar('anc',x) for x in pk_]); x=-np.pi*np.outer(F0-F0.mean(),A-A.mean())
                d=np.array([[project(D,q,F*np.sqrt(1-(g*vc)**2),g,4*np.pi*F*g)[0]-project(D,'anc',F*np.sqrt(1-(g*va)**2),g,4*np.pi*F*g)[0] for g in pk_] for F in F0]); o.append(1e3*(x*d).sum()/(x*x).sum())
        ok.append(o)
    O=np.array(ok); 
    for i,n in enumerate(['%s %s eta%d'%(b,q,e) for e in(0,10) for q in('res1','res2') for b in('loc_h0 14-30','loc_h0 12-24','DD_f')]): print('%-24s mean %6.2f sd %6.2f'%(n,O[:,i].mean(),O[:,i].std(ddof=1)))
    print('paired response', np.round((O[:,6:]-O[:,:6]).mean(0)/10,3))
