"""Adversarial nulls for an assumption check. No model selection."""
from simulation import generate
from model103 import *
from scipy.signal import lfilter
rows=[]
for i in range(30):
    y,d,bg=generate(i,'ar',1038400)
    clean=op()@bg
    e=y-clean
    # Full-band versus band-limited lateral correlation. High-band checks
    # can miss acquisition footprints that are spatially coherent only in-band.
    u=lfilter([1],[1,-.55],e,axis=1)*np.sqrt(1-.55**2)
    f=rfftfreq(501,.002)[:,None]
    selective=e+np.fft.irfft(np.fft.rfft(u-e,axis=0)*((f>19)&(f<68)),n=501,axis=0)
    for k,n in [('all',u),('inband',selective)]:
        obs=clean+n
        _,diag=estimate(obs)
        rho=lateral_risk(obs)
        spatial=band_risk(obs)
        rows.append(dict(case=i,kind=k,rho=rho,spatial=spatial,z=diag['z'],test=diag['accepted'],
            after_corr_guard=int(max(abs(rho),abs(spatial))<=.12)*diag['accepted']))
save(RESULT/'stress.csv',rows)
for k in ['all','inband']:
    print(k,np.mean([[r['test'],r['after_corr_guard']] for r in rows if r['kind']==k],axis=0))

