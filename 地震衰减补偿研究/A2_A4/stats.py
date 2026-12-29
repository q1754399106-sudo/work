import numpy as np, csv, json
from pathlib import Path
root=Path(__file__).resolve().parent
meta=json.loads((root.parent/'M6_PhysicsCoupled/data/pilot_meta.json').read_text())
seeds=[73,74,75]
def table(k):
    a=np.stack([np.loadtxt(f'{k}_{s}.csv',delimiter=',',skiprows=1)[:,1:] for s in seeds])
    assert a.shape==(3,24,6) and np.isfinite(a).all()
    return np.concatenate([a,(a[:,:,2]-a[:,:,1])[...,None]],2)
a,b=map(table,['A2','A4'])
names=['input','fixed','snr','beta_rmse','q_rmse','init_q_rmse','snr_gain']
regs=np.array([r['regime'] for r in meta])
groups=[np.flatnonzero(regs==k) for k in sorted(set(regs))]
with open('summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['model','group']+names)
    for k,x in [('A2',a),('A4',b),('A4-A2',b-a)]:
        for s,z in zip(['all',*sorted(set(regs)),*seeds],[x,*[x[:,g] for g in groups],*x]):
            w.writerow([k,s,*z.reshape(-1,7).mean(0)])
        print(k,x.mean((0,1)), 'wins vs fixed',sum(x.mean(0)[:,-1]>0))
rng=np.random.default_rng(41)
ix=np.concatenate([rng.choice(g,(10000,len(g))) for g in groups],axis=1)
with open('paired.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['contrast','mean','low','high'])
    for name,d in [('snr A4-A2',(b-a)[:,:,2]),('beta A4-A2',(b-a)[:,:,3]),('Q A4-A2',(b-a)[:,:,4]),('A2 gain',a[:,:,-1]),('A4 gain',b[:,:,-1])]:
        ci=np.quantile(d.mean(0)[ix].mean(1),[.025,.975])
        print(name,d.mean(1),ci)
        w.writerow([name,d.mean(),*ci])
