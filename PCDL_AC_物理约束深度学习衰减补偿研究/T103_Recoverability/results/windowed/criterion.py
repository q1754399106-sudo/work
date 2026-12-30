"""T10.3. Physics matched held-out tests of curved weak arrivals."""
import numpy as np
from functools import lru_cache
from scipy.fft import rfft,irfft,rfftfreq
from scipy.signal.windows import tukey
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr,ndtri
N=501
DT=.002
FREQ=rfftfreq(N,DT)
TIMES=np.arange(337,471)
def roll_on(f,a,b):
    return .5-.5*np.cos(np.pi*np.clip((f-a)/(b-a),0,1))
# Restrict both measurement and response to the same deep aperture.
APERTURE=tukey(N,.1)*roll_on(np.arange(N),260,315)*(1-roll_on(np.arange(N),465,500))
@lru_cache(12)
def dictionary(q):
    from data103 import op
    u=(np.pi*35*DT*(np.arange(N)[:,None]-TIMES))**2
    atom=(1-2*u)*np.exp(-u)
    return atom,rfft((op(q)@atom)*APERTURE[:,None],axis=0,norm='ortho')

def project(y,q,train):
    win=tukey(N,.1)
    Y=rfft(y*win[:,None],axis=0,norm='ortho')
    power=np.mean(abs(np.diff(Y[:,train],axis=1))**2,axis=1)/2/np.mean(win**2)
    pn=gaussian_filter1d(power,2.0)
    pn=np.maximum(pn,1e-7*np.mean(y[:,train]**2))
    w=roll_on(FREQ,21,27)*(1-roll_on(FREQ,60,73))
    # Downweight bins dominated by coherent background power.
    total=gaussian_filter1d(np.mean(abs(Y[:,train])**2,axis=1)/np.mean(win**2),1)
    w*=np.minimum(1,(1.3*pn/np.maximum(total,1e-30))**2)
    Y=rfft(y*APERTURE[:,None],axis=0,norm="ortho")
    atom,A=dictionary(q)
    filt=(w/pn)[:,None]*A
    corr=2*(filt.conj().T@Y).real
    var=2*(abs(filt)**2*pn[:,None]).sum(0)
    return corr,A,w,pn,atom,Y

def track(scores,train,beta=.85):
    # A Markov prior on arrival and velocity every six traces. Jump mixture
    # allows a fault. Reverse messages are the transpose of the same kernel.
    n,nx=scores.shape
    ix=np.arange(nx)
    blocks=np.arange(0,nx,6)
    vel=np.arange(-3,4)
    nv=len(vel)
    P=np.exp(-.5*((vel[:,None]-vel)/.98)**2)
    P/=P.sum(1,keepdims=True)
    def shift(x,d):
        z=np.roll(x,d)
        if d>0:z[:d]=0
        if d<0:z[d:]=0
        return z
    def step(w,back=False):
        jump=.055*gaussian_filter1d(w.mean(0),9,mode='constant')[None]
        if back:
            z=P@np.array([shift(r,-d) for d,r in zip(vel,w)])
        else:
            z=np.array([shift(r,d) for d,r in zip(vel,P.T@w)])
        return .945*z+jump
    obs=[]
    for b in blocks:
        sel=ix[(ix>=b)&(ix<b+6)&train]
        agg=scores[:,sel].sum(1)
        obs.append(np.exp(beta*(agg-agg.max())))
    start=np.broadcast_to(np.exp(-.5*(vel[:,None]/1.6)**2),(nv,n))
    front=[]
    for j,em in enumerate(obs):
        t=(step(front[-1]) if j else start)*em
        front.append(t/t.sum())
    weights=np.zeros((len(blocks),n))
    back=np.ones((nv,n))
    for j in reversed(range(len(obs))):
        p=(front[j]*back).sum(0)
        weights[j]=p/p.sum()
        back=step(back*obs[j],True)
        back/=back.max()
    # Soft paths preserve ambiguity instead of making a peak pick at each trace.
    centers=np.minimum(blocks+2.5,nx-1)
    return np.array([np.interp(ix,centers,row) for row in weights.T])

def estimate(y,q=(50.,50.),alpha=.01):
    cand=[]
    for parity in (0,1):
        train=np.arange(y.shape[1])%2==parity
        corr,A,w,pn,atom,Y=project(y,q,train)
        # Sandwich variance accounts for the spectral taper and correlation
        # among neighboring arrival-time hypotheses.
        gram=2*(A.conj().T@((w*w/pn)[:,None]*A)).real
        scores=corr/np.maximum(np.diag(gram)[:,None],1e-20)**.5
        w=w*roll_on(FREQ,27,33)
        corr=2*((A*(w/pn)[:,None]).conj().T@Y).real
        gram=2*(A.conj().T@((w*w/pn)[:,None]*A)).real
        for sign in (1,-1):
            p=track(sign*scores,train)
            ph=p[:,~train]
            sd=np.sqrt(np.sum(ph*(gram@ph)))
            stat=sign*(ph*corr[:,~train]).sum()/max(sd,1e-12)
            info=2*np.sum((w/pn)[:,None]*abs(A@ph)**2)
            se=sd/max(info,1e-12)
            # Direct band evidence is reported separately from template extrapolation.
            ah=A@ph
            ib=(FREQ>=40)&(FREQ<=70)
            hpower=2*np.sum(abs(ah[ib])**2/pn[ib,None])
            hz=sign*2*np.sum((ah[ib].conj()*Y[ib][:,~train]).real/pn[ib,None])/np.sqrt(max(hpower,1e-20))
            cand.append((stat,sign,p,se,hz,info))
    z,sign,p,se,hz,info=max(cand,key=lambda row:row[0])
    threshold=ndtri(1-alpha/4)
    amp=z*se
    # Estimate from validation traces. Keep the geometry fixed and shrink
    # by one standard error. A posterior mixture may have low total energy.
    est=sign*(atom@p)*max(0,amp-se)
    return est,dict(z=z,p_approx=min(1.,4*ndtr(-z)),amp=amp,se=se,hf_z=hz,
                    amp_min=se*max(3.,threshold),direct=int(hz>=threshold),
                    accepted=int(z>=max(3.,threshold) and hz>=-1.645))

