from study import run,names
import study,operators
import numpy as np
import json
from pathlib import Path
from diagnose import gs
def aligned(k,q=50):
    if not k.startswith('A'):return operators.matrix(k,q)
    f=np.fft.rfftfreq(operators.NF,operators.dt)
    t=np.arange(operators.N)[:,None]*operators.dt
    f0=np.array([30.])
    target=gs(f0,json.loads(Path('diag.json').read_text())).imag[0]
    correction=(target-operators.rate(k[1:],f0,q).imag[0])/30
    R=operators.rate(k[1:],f,q)+1j*f*correction
    H=np.exp(t*(R+2j*np.pi*f))
    return np.fft.irfft(H.conj(),n=operators.NF,axis=1)[:,:operators.N].copy()
if __name__=='__main__':
    study.matrix=aligned
    for k in names:run('G','A'+k,4,62001,30)
