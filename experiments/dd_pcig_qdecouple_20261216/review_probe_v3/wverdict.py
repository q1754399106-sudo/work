"""PASS / FAIL / UNDETERMINED rates of the frozen W1 rule on synthetic logs (tapered-segment covariance + parametric bootstrap). No field log is read. Seeds 77xxxxx."""
import numpy as np,time
from multiprocessing import Pool
import pk,pk3,wellpow as WP
TC=(2.68,2.89); TW={'F11A':.257,'F1A':.374}; K=.16; L0=WP.BAS(K)
def S0(r): sd=np.array([1,1.3,.25]); return (np.full((3,3),r)+np.eye(3)*(1-r))*np.outer(sd,sd)
def est(S,T,rng,dt=.002):
    n=int(round(T/dt)); x=WP.chol(S)@rng.standard_normal((3,n)); x-=x.mean(1,keepdims=True); m=max(1,int(round(.1*n))); w=np.ones(n); w[:m]=.5-.5*np.cos(np.pi*(np.arange(m)+.5)/m); w[-m:]=w[:m][::-1]
    X=np.fft.rfft(x*w,4096,axis=1); f=np.fft.rfftfreq(4096,dt); X=X[:,(f>=10)&(f<=26)]; return (X@X.conj().T).real
def init():
    global M,G; M=pk3.mats({10:pk.cst(.01)},3); G={r:pk.design(pk3.W,r)[0][None] for r in pk3.RES}
def job(a):
    s,LS=a; X=[pk.synth(pk.noise_tr(s+k*300000),pk.ones) for k in range(3)]; o=np.zeros((len(LS),2),bool); V=np.array([L.ravel() for L in LS])
    Q={w:np.array([(M[w][10,b]@x).astype(np.complex64).ravel() for b in range(3) for x in X]) for w in pk3.W}
    for i in range(0,len(LS),50):
        E={w:(np.abs(V[i:i+50].astype(np.float32)@Q[w])**2).reshape(-1,150,pk.B,pk.NX//pk.B).sum(3) for w in Q}
        for j in range(len(E['anc'])):
            for k,r in enumerate(pk3.RES): y,se=pk.reads(E[r][j],E['anc'][j],G[r]); o[i+j,k]=(1e3/600<y[0]<1e3/30) and y[0]>TC[k]*se[0]
    return o
if __name__=='__main__':
    t0=time.time(); rng=np.random.default_rng(7799999); RH=(1.,.999,.995,.99,.97,.9); NO,NBT,n=24,100,200; LS=[]; tag=[]
    for r in RH:
        LS.append(L0@WP.chol(S0(r))); tag.append((r,'true',0,0))
        for w,T in TW.items():
            for o in range(NO):
                S=est(S0(r),T,rng); LS.append(L0@WP.chol(S)); tag.append((r,w,o,-1))
                for b in range(NBT): LS.append(L0@WP.chol(est(S,T,rng))); tag.append((r,w,o,b))
    LS=[L/np.linalg.norm(L) for L in LS]; P=np.zeros((len(LS),2))
    with Pool(6,init) as pl:
        for q in pl.imap_unordered(job,[(s,LS) for s in range(7700001,7700001+n)]): P+=q
    P/=n; print('sec %.0f'%(time.time()-t0)); ix={t:i for i,t in enumerate(tag)}
    for r in RH:
        print('rho %.3f true P_ON10 %.2f %.2f'%(r,*P[ix[r,'true',0,0]]))
        for k,nm in enumerate(pk3.RES):
            V={}
            for w in TW:
                v=[]
                for o in range(NO): q=P[[ix[r,w,o,b] for b in range(NBT)],k]; lo,hi=np.percentile(q,(2.5,97.5)); v.append('P' if lo>=.5 else 'F' if hi<.5 else 'U')
                V[w]=v
            J=['P' if a==b=='P' else 'F' if a==b=='F' else 'U' for a in V['F11A'] for b in V['F1A']]
            print('   %s '%nm+' | '.join('%s PASS %.2f FAIL %.2f UNDET %.2f'%(w,*[v.count(c)/len(v) for c in 'PFU']) for w,v in list(V.items())+[('both',J)]))
