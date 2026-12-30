"""Frozen generators. No reference used as a model input."""
from model102 import *
from scipy.signal import hilbert,lfilter,resample_poly
SEED=10291201
Q=(50.,50.)
def noise(clean,kind,i):
    g=np.random.default_rng(i)
    x=g.standard_normal(clean.shape)
    if kind=='ar':x=lfilter([1],[1,-.75],x,axis=0)
    if kind=='native':x=resample_poly(x[:251],2,1,axis=0)[:501]
    return clean+x*np.sqrt((clean**2).sum()/(x**2).sum())*10**(-.75)

def wav(delay,hz,angle):
    u=(np.pi*hz*delay)**2
    return (hilbert((1-2*u)*np.exp(-u),axis=0)*np.exp(1j*np.deg2rad(angle))).real

def fault(i):
    rng=np.random.default_rng(SEED+i)
    x=np.linspace(-1,1,241)[None,:]
    t=DT*np.arange(501)[:,None]
    shift=rng.uniform(-.2,.2)
    phase=rng.uniform(15,35)
    out=0.
    for j in range(19):
        tc=.075+.047*j
        line=tc-.064*np.exp(-((x-shift)/.39)**2)+.021*np.sin(6*x+3*tc)+rng.uniform(-.019,.019)*x
        line-=rng.uniform(.022,.046)*(x>shift+.4*tc)
        line+=.015*(x<-.6+.28*tc)
        amp=rng.choice([-1,1])*rng.uniform(.55,1.1)*(.23 if j in [12,15,17] else 1.)
        hz=rng.uniform(26,36)
        out+=amp*wav(t-line,hz,phase)
        if j==11:out-=amp*wav(t-line-.018*(1+x),hz,phase)
    return out

def injections(i):
    g=np.random.default_rng(SEED+400+i)
    x=np.arange(128)[None,:]
    t=np.arange(501)[:,None]*DT
    bg=np.zeros((501,128))
    for j in range(13):
        bg+=g.normal()*wav(t-.06-j*.072-.009*np.sin(x/21+j),g.uniform(7,11),0.)
    bg/=bg.std()
    tau=g.uniform(.795,.867)+g.uniform(-.00035,.00035)*(x-64)+g.uniform(.008,.021)*np.sin(x/g.uniform(18,34)+g.uniform(0,6))
    tau+=g.choice([-1,1])*g.uniform(.008,.026)*(x>=g.integers(35,93))
    return bg,wav(t-tau,g.uniform(32,40),g.uniform(-35,35))

