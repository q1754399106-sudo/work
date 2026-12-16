"""Resolving power of the planned well check, on SYNTHETIC logs only (no field log is read here). Seeds 76xxxxx."""
import numpy as np,os,sys,time
from multiprocessing import Pool
import pk,pk3
ETA={0:pk.cst(0.),10:pk.cst(.01)}; TC={'res1':float(os.environ.get('T1','2.6')),'res2':float(os.environ.get('T2','3.0'))}
def init():
    global M,G; M=pk3.mats(ETA,3); G={r:pk.design(pk3.W,r)[0][None] for r in pk3.RES}
def proj(s): # responses of three independent unit white processes through the three angle bases
    X=[pk.synth(pk.noise_tr(s+k*300000),pk.ones) for k in range(3)]
    return {(w,e):np.array([[(M[w][e,b]@x).astype(np.complex64) for x in X] for b in range(3)]) for w in pk3.W for e in ETA}
def job(a):
    s,LS=a; Q=proj(s); o=np.zeros((len(LS),2,2,2),np.float32)   # LS: list of (3 bases x 3 processes) loading matrices
    for i,L in enumerate(LS):
        for j,e in enumerate(ETA):
            E={w:pk3.EBx(np.tensordot(L,Q[w,e],((0,1),(0,1)))) for w in pk3.W}
            for k,r in enumerate(pk3.RES): y,se=pk.reads(E[r],E['anc'],G[r]); o[i,j,k]=y[0],se[0]
    return o
KV=.25 # (Vs/Vp)^2
BAS=lambda K:np.array([[.5,0,.5],[0,-4*K,-2*K],[.5,0,0]])   # rows: 1, sin2, tan2 ; columns: dlnVp, dlnVs, dlnRho  (Aki-Richards)
def cov(r): # dlnVp, dlnVs, dlnRho : fully coherent rock trend plus independent parts with correlation r
    sd=np.array([1,1.3,.35]); C=np.full((3,3),r)+np.eye(3)*(1-r); return C*np.outer(sd,sd)
def chol(S): w,v=np.linalg.eigh(S); return v*np.sqrt(np.maximum(w,0))
def est(S,T,rng,band=(10,26),dt=.002): # band-limited zero-lag covariance of a T-second log with true covariance S
    n=int(round(T/dt)); nn=4096; x=chol(S)@rng.standard_normal((3,nn)); f=np.abs(np.fft.fftfreq(nn,dt))
    H=((f>=band[0])&(f<=band[1]))*1.; y=np.fft.ifft(np.fft.fft(x,axis=1)*H,axis=1).real[:,1000:1000+n]; return y@y.T/n
if __name__=='__main__':
    t0=time.time(); rng=np.random.default_rng(7699999); RH=(1.,.99,.97,.95,.9,.8,.6); nb=40; LS=[];tag=[]
    for r in RH:
        LS.append(BAS(KV)@chol(cov(r))); tag.append((r,'true',0))
        for nm,T,bd in(('F11A',.257,(10,26)),('F1A',.374,(10,26)),('F11A',.257,(10,60)),('F1A',.374,(10,60))):
            for b in range(nb): LS.append(BAS(KV)@chol(est(cov(r),T,rng,bd))); tag.append((r,nm+'_%d'%bd[1],b))
    n=600
    with Pool(6,init) as P: O=np.concatenate(P.map(job,[(s,LS) for s in range(7600001,7600001+n)],chunksize=5)).reshape(n,len(LS),2,2,2)
    np.save(os.path.join(os.environ['TMPOUT'],'wp.npy'),O); print('sec %.0f'%(time.time()-t0),'t_cal',TC)
    y,se=O[...,0],O[...,1]
    on=np.stack([(y[...,k]>1e3/600)&(y[...,k]<1e3/30)&(y[...,k]>TC[r]*se[...,k]) for k,r in enumerate(pk3.RES)],-1).mean(0)
    for r in RH:
        i=[k for k,t in enumerate(tag) if t[0]==r and t[1]=='true'][0]; print('rho %.2f TRUE  P_ON10 res1 %.2f res2 %.2f | null %.3f %.3f | sd %.2f %.2f'%(r,*on[i,1],*on[i,0],*y[:,i,0].std(0)))
        for nm in('F11A_26','F1A_26','F11A_60','F1A_60'):
            q=on[[k for k,t in enumerate(tag) if t[0]==r and t[1]==nm],1]; print('   log %-8s estimated P_ON10: res1 med %.2f [%.2f %.2f] | res2 med %.2f [%.2f %.2f]'%(nm,*np.percentile(q[:,0],(50,5,95)),*np.percentile(q[:,1],(50,5,95))))
