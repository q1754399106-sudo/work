import numpy as np
from physics_ops import build_gsls_viscoelastic_matrix,build_attenuation_matrix
N=1200
dt=.001
NF=4096
names=['Legacy','KF','Wang','KJ']
def rate(k,f,q=50):
    w=2*np.pi*f
    g=1/(np.pi*q)
    r=np.maximum(f/500,1e-12)
    a=w/(2*q)
    if k=='Legacy':
        b=r**g
        return -a*b+1j*w*(b-1)
    if k=='KF' or k=='KF500':
        b=1-g*np.log(r*(500/30 if k=='KF' else 1))
    if k=='Wang': b=r**(-g)
    if k=='KJ':
        h=np.arctan(1/q)/np.pi
        b=r**(-h)
        a=w*b*np.tan(np.pi*h/2)
    return -a-1j*w*(b-1)
def matrix(k,q=50,offset=0):
    if k=='G':
        return build_gsls_viscoelastic_matrix(N,dt,q)[0]
    f=np.fft.rfftfreq(NF,dt)
    t=np.arange(N)[:,None]*dt
    H=np.exp((t+offset)*rate(k,f,q)+2j*np.pi*t*f)
    return np.fft.irfft(H.conj(),n=NF,axis=1)[:,:N].copy()
