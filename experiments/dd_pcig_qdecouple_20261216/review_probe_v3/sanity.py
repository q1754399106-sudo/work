"""Checks of pk3/wellpow: (1) collapse to pk.py; (2) two-term case against fix_check.log; (3) independent per-angle route for the three-term case;
(4) sensitivity to Vs loading and (Vs/Vp)^2; (5) data noise with Ricker whitening; (6) same-spectrum A/B null at local angle. Seeds 7650001.."""
import numpy as np
from multiprocessing import Pool
import pk,pk3,wellpow as WP
ETA={0:pk.cst(0.),10:pk.cst(.01)}; TC=(2.68,2.89)
def C3(r,vs,rh): sd=np.array([1,vs,rh]); return (np.full((3,3),r)+np.eye(3)*(1-r))*np.outer(sd,sd)
AB=lambda r0,q,psi:np.array([[1,0,0],[r0*q,r0*np.sqrt(1-q*q),0] if psi=='s' else [0,0,0],[r0*q,r0*np.sqrt(1-q*q),0] if psi=='t' else [0,0,0]],float)
CASES=[('R=1',np.array([[1,0,0],[0,0,0],[0,0,0.]]))]+[('B/A=%.1f %s rho=%.2f'%(a,p,q),AB(a,q,p)) for a,p in((-.5,'s'),(-.5,'t'),(-1.,'s')) for q in(1.,.97)]
for K,vs,rh in((.25,1.3,.35),(.25,1.,.35),(.25,1.,0.),(.16,1.3,.25),(.25,1.7,.25)):
    for r in(1.,.99,.95): CASES.append(('AR K=%.2f sdVs %.1f sdRho %.2f rho=%.2f'%(K,vs,rh,r),WP.BAS(K)@WP.chol(C3(r,vs,rh))))
PS=np.array([np.ones(6),np.sin(pk.TH)**2,np.tan(pk.TH)**2])
SNR=(None,15,6)
def init():
    global M,KK,MSK,TAU,G,DS,SR; M,KK,MSK,TAU=pk3.mats(ETA,3,keepK=True); WP.M=M; G={r:pk.design(pk3.W,r)[0][None] for r in pk3.RES}
    SR=np.array([pk.rick(f) for f in pk3.FS]); DS=np.array([MSK*np.exp(-2j*np.pi*f*TAU) for f in pk3.FS])
def rd(E): return [(lambda a:(a[0][0],a[1][0]))(pk.reads(E[r],E['anc'],G[r])) for r in pk3.RES]
def job(s):
    Q=WP.proj(s); o=np.zeros((len(CASES),2,2,2)); alt=np.zeros((len(CASES),2,2))
    for i,(n,L) in enumerate(CASES):
        for j,e in enumerate(ETA): o[i,j]=rd({w:pk3.EBx(np.tensordot(L,Q[w,e],((0,1),(0,1)))) for w in pk3.W})
        # independent route: output-angle weights applied per theta row
        H=np.tile(PS,25).T@L; alt[i]=rd({w:pk3.EBx(sum(H[:,[p]]*Q[w,0][0,p] for p in range(3))) for w in pk3.W})
    d=pk.synth(pk.noise_tr(s),pk.ones); zz=(pk.z>=1000)&(pk.z<=2200); rng=np.random.default_rng(s+2000000); nz=np.zeros((2,3,2,2,2))
    sig=[np.sqrt(np.mean(np.abs(SR[:,None,None]*np.einsum('fpz,zx->fpx',DS[:,:,zz],d[zz]))**2))][0]; n0=(rng.standard_normal((len(SR),len(pk3.PG),pk.NX))+1j*rng.standard_normal((len(SR),len(pk3.PG),pk.NX)))/np.sqrt(2)
    NI={}
    for iw,wh in enumerate(('white','raw')): # whitened: n/S ; unwhitened: S*n
        for w in pk3.W: NI[iw,w]=sum(k[0]@(n0[q]*(1/SR[q] if iw==0 else SR[q]))+k[1]@(n0[q]*(1/SR[q] if iw==0 else SR[q])).conj() for q,k in enumerate(KK[w]) if k is not None)
    for q,db in enumerate(SNR):
        a=0 if db is None else sig*10**(-db/20)
        for j,e in enumerate(ETA): nz[0,q,j]=rd({w:pk3.EBx(M[w][e,0]@d+a*NI[0,w]) for w in pk3.W})
    # loc (theta=0) under the same noise
    gl=[pk.design(pk3.W,r)[1][None] for r in pk3.RES]
    for q,db in enumerate(SNR):
        a=0 if db is None else sig*10**(-db/20)
        for j,e in enumerate(ETA):
            E={w:pk3.EBx(M[w][e,0]@d+a*NI[0,w]) for w in pk3.W}
            for k,r in enumerate(pk3.RES): y,se=pk.reads(E[r],E['anc'],gl[k]); nz[1,q,j,k]=y[0],se[0]
    return o,alt,nz
if __name__=='__main__':
    n=400
    with Pool(6,init) as P: R=P.map(job,range(7650001,7650001+n),chunksize=5)
    O=np.array([r[0] for r in R]); A=np.array([r[1] for r in R]); Z=np.array([r[2] for r in R])
    f=lambda X:' | '.join('res%d mean %6.2f sd %5.2f'%(k+1,X[:,k,0].mean(),X[:,k,0].std(ddof=1)) for k in(0,1))
    on=lambda X:' '.join('%.2f'%np.mean((X[:,k,0]>1e3/600)&(X[:,k,0]<1e3/30)&(X[:,k,0]>TC[k]*X[:,k,1])) for k in(0,1))
    for i,(c,L) in enumerate(CASES): print('%-42s local: %s P_ON10 %s null %s || row-weights: %s'%(c,f(O[:,i,0]),on(O[:,i,1]),on(O[:,i,0]),f(A[:,i])))
    for m,nm in enumerate(('DD','loc_theta0')):
        for q,db in enumerate(SNR): print('whitened Ricker, data SNR %s dB, %s: eta0 %s P_ON %s | eta10 %s P_ON %s'%(db,nm,f(Z[:,m,q,0]),on(Z[:,m,q,0]),f(Z[:,m,q,1]),on(Z[:,m,q,1])))
