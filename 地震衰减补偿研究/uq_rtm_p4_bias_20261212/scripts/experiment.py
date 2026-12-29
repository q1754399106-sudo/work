"""P4.1 paired spectral experiments. Run with Python >=3.10 and NumPy >=1.24."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
F = np.arange(10.,34.01,.25)
D = F-22.
K = 2*F*np.log(F/25.)
S20 = float(np.float32(1/(4*10*9)))  # gain_s_exact(20)
B, N, SEED = 8, 2000, 20261212
T7 = 2.3646242515927844
# name: Q, block log-SD, shared colour SD, multiple amplitude, noise variance, short-path colour exponent
REG = dict(SA0=(120,.15,0,0,.002,0), SB0=(120,.45,0,0,.002,0),
           SA=(120,.15,0,0,.08,0), SB=(120,.45,0,0,.08,0),
           SC=(120,0,0,0,.08,0), SD=(120,.2,.6,0,.002,0),
           SE0=(800,.2,0,.42,.08,0), SE=(800,.2,.4,.42,.08,0),
           NULL=(np.inf,0,0,0,.08,0), SHIFT=(120,.2,0,0,.08,.15))
OPS = {'Det':(0.,0.,False), 'U0':(.447,0.,False), 'Sym':(.447,.5,False), 'MU':(.447,.5,True)}
GRID = np.linspace(0,1/30,1001)
def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def response(x,sig,alpha,mu):
    # Recreate P3 A,C,P. P3 inverse uses -iK, conjugate for the chosen -iK forward.
    x=np.asarray(x).reshape(-1,1)
    if not sig:
        return np.exp((np.pi*F-1j*K)*x),np.exp(2*np.pi*F*x),np.exp(-1j*K*x)
    nodes,weights=np.polynomial.hermite_e.hermegauss(41)
    A=C=P=0.
    for s,w in zip(nodes,weights/weights.sum()):
        xs=x*np.exp(sig*s-.5*sig**2*mu)
        ph=np.exp(-1j*K*xs)
        A=A+w*ph*np.exp(-(1-2*alpha)*np.pi*F*xs)
        C=C+w*np.exp(-2*(1-alpha)*np.pi*F*xs)
        P=P+w*ph
    return A/C,C**(-1/(1-alpha)),P

def filt(tab,x,n):
    pos=np.clip(x/GRID[-1],0,1)*(len(GRID)-1)
    i=np.minimum(pos.astype(int),len(GRID)-2)
    A,C,P=(v[i]+(v[i+1]-v[i])*(pos-i)[:,None] for v in tab)
    d=S20*C+n[:,None]
    return (A+d*P)/(1+d)

def generate(rng,n,reg):
    q,sd,colour,mult,noise,shift=reg
    eta=np.exp(sd*rng.normal(size=(n,9,1))-sd**2/2)/q
    db=colour*rng.normal(size=(n,1,1))
    phi=rng.uniform(0,2*np.pi,(n,1,1))
    fac=(F/22)**db
    m=1+mult*np.cos(2*np.pi*F*.471+phi)*np.exp(-.04*(F-10))
    ker=np.exp(-.5*(np.arange(-5,6)/1.5)**2)
    ker/=np.linalg.norm(ker)
    def z(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    def refl(b):
        raw=z((n,b,len(F)+10))
        return np.lib.stride_tricks.sliding_window_view(raw,11,axis=-1)@ker
    def forward(t):
        return np.exp((-np.pi*F-1j*K)*eta*t)
    long=forward(1.)
    short=forward(.5)[:,:8]*(F/22)**shift
    pl=ps=0.
    for j in range(6):
        ref=refl(8)*fac*m
        pl=pl+abs(ref*long[:,:8]+np.sqrt(noise)*z(ref.shape))**2/6
        ps=ps+abs(ref*short+np.sqrt(noise)*z(ref.shape))**2/6
    # independent noise-only windows, 6 traces per block; no access to the signal.
    floor=noise*rng.gamma(6*len(F),1/(6*len(F)),(n,8,1))
    primary=(refl(1)*fac)[:,0]
    clean=primary*m[:,0]
    y=clean*long[:,8]+np.sqrt(noise)*z(clean.shape)
    return pl,ps,floor,y,clean,primary

def slope(p):
    return -(np.log(p)*D).sum(-1)/(2*np.pi*(D@D))

def huber(p):
    y=.5*np.log(p)
    w=np.ones_like(y)
    for _ in range(8):
        cx=D-(w*D).sum(1,keepdims=True)/w.sum(1,keepdims=True)
        cy=y-(w*y).sum(1,keepdims=True)/w.sum(1,keepdims=True)
        b=(w*cx*cy).sum(1)/(w*cx**2).sum(1)
        r=cy-b[:,None]*cx
        mad=np.median(abs(r-np.median(r,1,keepdims=True)),1)
        w=np.minimum(1,1.345*np.maximum(mad[:,None]*1.4826,1e-6)/np.maximum(abs(r),1e-12))
    return b<0

def moment(p,short=None):
    """Centre corrected spectra, retain signed power; invalid moments force abstention."""
    x=np.zeros(p.shape[:-1])
    ok=np.ones_like(x,dtype=bool)
    def stats(a):
        s=a.sum(-1)
        den=np.where(s>1e-9,s,1.)
        m=(a*D).sum(-1)/den
        v=(a*D**2).sum(-1)/den-m*m
        return m,v,(s>1e-9)&(v>1e-6)
    # Single path: cancel exp(-2 pi f eta). Pair: tilt both to a common mid-path.
    for _ in range(9):
        c=2*np.pi if short is None else .5*np.pi
        u=np.exp(c*D*x[...,None])
        r,v,good=stats(p*u)
        if short is not None:
            m2,v2,g2=stats(short/u)
            r,v,good=r-m2,v+v2,good&g2
        ok &= good
        x=np.clip(x-r/(c*np.where(good,v,1.)),-.08,.08)
    return x,ok&(abs(r)<1e-6)

def estimates(pl,ps,floor):
    def stack(p):
        return np.concatenate([p.mean(1,keepdims=True),(p.sum(1,keepdims=True)-p)/7],1)
    def emit(k,x,ok,pooled):
        if not pooled:
            x=np.column_stack([x.mean(1),(x.sum(1,keepdims=True)-x)/7])
        jk=x[:,1:]
        se=np.sqrt(7/8*((jk-jk.mean(1,keepdims=True))**2).sum(1))
        return k,x[:,0],jk.mean(1),se,ok.all(1)
    for k,x,pool in [('E0',slope(stack(pl)),True),('E2',slope(pl),False)]:
        yield emit(k,x,np.isfinite(x),pool)
    for k,scale,pool in [('M0',0,True),('M2',0,False),('E1',1,True),('E3',1,False),
                         ('E3lo',.75,False),('E3hi',1.25,False),('E4',1,False)]:
        a=pl-floor*scale
        x,ok=moment(stack(a) if pool else a,ps-floor if k=='E4' else None)
        yield emit(k,x,ok,pool)

def gates(k,x,jk,se,valid,h):
    inside=valid&(x>1/600)&(x<1/30)
    g={'G0':valid,'G1':valid&(x>0),'G2':inside,'G3':inside&(jk>T7*se)}
    if k=='E0':
        g['G4']=g['G3']&h
    return g

def loss(h,y,target):
    return np.linalg.norm(h*y-target,axis=1)/np.linalg.norm(target,axis=1)

def experiment(tag,reg,tables):
    rng=np.random.default_rng(SEED+list(REG).index(tag))
    ebuf,dbuf={},{}
    for _ in range(N//100):
        pl,ps,floor,y,t,p=generate(rng,100,reg)
        h=huber(pl.mean(1))
        ref=loss(1,y,t)
        base2=loss(1,y,p)
        def record(key,on,l,l2,gain):
            dbuf.setdefault(key,[]).append(np.column_stack([on,l,l-ref,l2,gain]))
        record(('base','off','R0','none'),np.zeros(100),ref,base2,np.ones(100))
        for k,x,jk,se,valid in estimates(pl,ps,floor):
            ebuf.setdefault(k,[]).append(np.column_stack([x,jk,se,valid]))
            gs=gates(k,x,jk,se,valid,h)
            for op in OPS if k in ('E0','E4') else ['Det']:
                raw=filt(tables[op],np.clip(x,1/600,1/30),floor.mean((1,2)))
                for phase in (['legacy','fixed'] if k in ('E0','E4') else ['fixed']):
                    H=raw if phase=='legacy' else raw.conj()
                    l,l2=loss(H,y,t),loss(H,y,p)
                    gain=np.sqrt((abs(H[:,F>=25])**2).mean(1))
                    for g,on in gs.items():
                        if (phase=='legacy' or op!='Det') and g not in ('G0','G3'): continue
                        record((k,g,op,phase),on,np.where(on,l,ref),np.where(on,l2,base2),np.where(on,gain,1))
    erows,drows=[],[]
    for k,parts in ebuf.items():
        x,jk,se,v=np.vstack(parts).T
        q=1000/reg[0]
        err=x[v>0]*1000-q
        cover=(abs(jk-1/reg[0])<=T7*se)&(v>0)
        erows.append(dict(case=tag,est=k,n=N,valid=int(v.sum()),truth=q,mean=q+err.mean(),
                          bias=err.mean(),rmse=np.sqrt((err**2).mean()),cover_valid=cover.sum()/v.sum(),
                          cover_all=cover.mean()))
    for (k,g,op,phase),parts in dbuf.items():
        on,l,d,l2,gain=np.vstack(parts).T
        drows.append(dict(case=tag,est=k,gate=g,op=op,phase=phase,n=N,on=on.mean(),
                    L2=l.mean(),delta=d.mean(),paired_se=d.std(ddof=1)/np.sqrt(N),worse=(d>1e-12).mean(),
                    primary_L2=l2.mean(),gain25_34=gain.mean()))
    return erows,drows

def check():
    x=np.array([1/30,1/80,1/120,1/600])
    fwd=np.exp((-np.pi*F-1j*K)*x[:,None])
    inv=response(x,*OPS['Det'])[0]
    fixed=abs(fwd*inv.conj()-1).max()
    legacy=abs(fwd*inv-1).max()
    assert fixed<1e-12 and legacy>.1
    for z in [np.ones_like(F),(F/22)**1.2]:
        p=abs(fwd)**2*z
        r,ok=moment(p,abs(fwd)*z)
        assert ok.all() and max(abs(r-x))<1e-12
    _,ok=moment(-np.ones((2,len(F))))
    assert not ok.any()
    return {'fixed':float(fixed),'legacy':float(legacy)}

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    test=check()
    print('Phase closure',test,flush=True)
    tables={k:response(GRID,*v) for k,v in OPS.items()}
    er,dr=[],[]
    for key,rg in REG.items():
        a,b=experiment(key,rg,tables)
        print('Finished',key,flush=True)
        er.extend(a); dr.extend(b)
    save('estimators.csv',er)
    save('decisions.csv',dr)
    (OUT/'checks.json').write_text(json.dumps(dict(closure=test,python=sys.version,numpy=np.__version__,
        seed=SEED,trials=N,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2),encoding='utf-8')
