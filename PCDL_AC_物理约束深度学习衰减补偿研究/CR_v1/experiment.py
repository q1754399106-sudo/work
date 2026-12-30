from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'A81_QBias/scripts'))
from run_a81 import load,eval_tf
from solvers_a81 import *
from scipy.linalg import toeplitz
def prior():
    rng=np.random.default_rng(961782)
    S=np.zeros((N,N))
    for _ in range(256):
        j=np.arange(128);r=np.zeros((501,128))
        fault=rng.integers(32,96);throw=rng.integers(5,19)
        for l,time in enumerate(np.arange(38,465,22)):
            u=time+rng.uniform(-.15,.15)*(j-64)+4*np.sin(j/33+l)+throw*(j>fault)*(l>6)
            v=rng.normal()*(1+.2*np.sin(j/20+l))
            for shift,scale in [(0,1),(2+j//30,-.8 if l%3==0 else 0)]:
                m=np.floor(u+shift).astype(int);w=u+shift-m
                r[m,j]+=v*scale*(1-w);r[m+1,j]+=v*scale*w
        S+=r@r.T
    S=S/S.diagonal().mean()
    I=np.eye(N);C=.95*S+.05*I
    lag=toeplitz([np.trace(S,k)/N for k in range(N)])
    return dict(I=I,D=np.diag(C.diagonal()),Full=C,Lag=.95*lag+.05*I)
def tensor(a):return t.as_tensor(a,device=dev,dtype=t.float64)
@lru_cache(150)
def op(q):return A(100/float(q))
def W(f):return wmat(tensor([f]))[0]
def fit(y,db,F):
    frac=1/(1+10**(db/10));obs=y/y.square().mean().sqrt()
    def loss(q):
        h=op(float(q))@F
        c=h@h.T;c*=(1-frac)/c.diagonal().mean()
        c.diagonal().add_(frac)
        L=t.linalg.cholesky(c)
        z=t.linalg.solve_triangular(L,obs,upper=False)
        return float(2*L.diagonal().log().mean()+z.square().mean())
    grid=np.arange(20,151,5)
    j=np.argmin([loss(q) for q in grid])
    return minimize_scalar(loss,bounds=(grid[max(j-1,0)],grid[min(j+1,26)]),method='bounded',options={'xatol':.001}).x
def solve(y,q,db):
    w=W(30);h=op(q)@w;reg=h.square().sum()/N/10**(db/10)
    r=t.zeros_like(y)
    for _ in range(6):r=cg5(h,y,r,reg)
    return w@r
def paired():
    rng=np.random.default_rng(180221)
    for j,q in enumerate([25,35,50,75,110]*2):
        v=tensor(rng.normal(size=(501,128)));n=tensor(rng.normal(size=(501,128)))
        for m in ['I','Lag']:
            x=W(30)@factors[m]@v;y=op(q)@x
            y+=n*(y.norm()/n.norm()*10**(-15/20))
            yield 'P'+m+str(j),y,x,q,15,30
def datasets():
    for tag in [*cases,*sorted(z.stem for z in (p/'data').glob('*.npz'))]:
        y,x,q,db=load(tag)
        f=30 if tag in cases else int(np.load(p/'data'/(tag+'.npz'))['f'])
        yield tag,tensor(y),tensor(x),q,db,f
    yield from paired()
@t.no_grad()
def main():
    global factors
    C=prior();np.savez(here/'priors.npz',**C)
    factors={m:t.linalg.cholesky(tensor(c)) for m,c in C.items()}
    baseline={r['case']:r for r in csv.DictReader(open(p/'summary.csv')) if r['model']=='B0_CG_fixed'}
    rows=[]
    for tag,y,x,q,db,truef in datasets():
        B=eval_tf(x)
        for f in ([30] if tag.startswith('P') else sorted({27,30,33,truef})):
            for m in (['I','Lag'] if tag.startswith('P') else factors):
                u=fit(y,db,W(f)@factors[m])
                z=solve(y,u,db);Z=eval_tf(z)
                def snr(j):return float(20*t.log10(x[j:].norm()/(z-x)[j:].norm()))
                ph=float((t.angle(Z*B.conj()).abs()*B.abs().square()).sum()/B.abs().square().sum())*180/np.pi
                if tag in baseline and m=='I' and f==30:
                    assert abs(u-float(baseline[tag]['Q']))<1e-4 and abs(snr(0)-float(baseline[tag]['SNR']))<1e-4
                rows.append(dict(case=tag,model=m,f=f,truef=truef,true=q,Q=u,bias=u-q,mae=abs(u-q),SNR=snr(0),deep=snr(350),phase=ph))
                np.save(here/'out'/f'{tag}_{m}_{f}.npy',z.cpu().numpy())
        write(here/'scores.csv',rows)
        print(tag,len(rows),flush=True)
if __name__=='__main__':main()
