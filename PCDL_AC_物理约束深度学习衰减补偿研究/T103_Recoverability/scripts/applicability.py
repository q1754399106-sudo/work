"""Measure guard coverage and counterfactual use of a single template."""
from model103 import *
from simulation import generate
from eval103 import read
from itertools import chain
from net101 import psd
import eval103
def counterfactual():
    # Same scoring and same input arrays. Force single-template corrections.
    safe=eval103.plan
    def unguarded(y,q,support):
        z,d=estimate(y,q)
        return z,dict(active=1,**d)
    eval103.plan=unguarded
    # This routine must not overwrite the primary results.
    folder=RESULT/'unguarded'
    folder.mkdir(exist_ok=True)
    import data103
    eval103.RESULT=folder
    eval103.evaluate()
    eval103.plan=safe
def check():
    net=restore101(91)
    rows=[]
    with torch.no_grad():
        for i in range(120):
            y,d,bg=generate(i,['white','ar','native'][i%3],1034700)
            for a in [0.,.5,.8,1.2]:
                obs=y+op()@(a*d)
                t=torch.Tensor(obs)
                _,p,pn=net.statistics(t/t.std())
                f=torch.fft.rfftfreq(len(t),.002)
                j=(f>=43)&(f<=62)
                support=float(((p[j].mean()/(pn[j].mean()+1e-10)-1.08)/.95).clamp(0,1))
                rho=lateral_risk(obs)
                med=band_risk(obs)
                rows.append(dict(i=i,amp0=a,active=int(abs(rho)<=.12 and abs(med)<=.12 and support<1-1e-6),rho=rho,med=med,support=support))
    save(RESULT/'coverage.csv',rows)
if __name__=='__main__':
    check()
    counterfactual()

