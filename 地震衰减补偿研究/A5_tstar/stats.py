import numpy as np,csv
from pathlib import Path
models=['A2','A4','A5']
seeds=[73,74,75]
def read(m,s):
    r=list(csv.DictReader(open(f'metrics_{m}_{s}.csv')))
    assert len(r)==90
    assert [a['group'] for a in r[2::3]]==sum(([k]*6 for k in ['T1a','T1b','T1c','T1d','shadow']),[])
    v=np.array([[float(x or 'nan') for x in list(a.values())[5:]] for a in r]).reshape(30,3,8)
    assert np.isfinite(v[:,2,:5]).all()
    old=Path('../A2_A4' if m!='A5' else '.')/f'{m}_{s}.csv'
    if old.exists():np.testing.assert_allclose(v[:24,2,[4,1,0]],np.loadtxt(old,delimiter=',',skiprows=1)[:,[3,4,5]],atol=1e-4)
    return v
a=np.array([[read(m,s) for s in seeds] for m in models])
names=['Q_RMSE','beta_RMSE','corr','tstar_ms','SNR','contrast_true','contrast','core_MAE']
with open('summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['model','set','stage']+names)
    for m,v in zip(models,a):
        for g,sl in [('pilot',slice(24)),('T1c',slice(12,18)),('shadow',slice(24,30))]:
            for k in range(3):
                mean=v[:,sl,k].mean((0,1))
                if k==2:print(m,g,mean.round(4))
                w.writerow([m,g,k+1]+[x if np.isfinite(x) else '' for x in mean])
rng=np.random.default_rng(42)
with open('paired.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['difference','metric','set',*seeds,'mean','lo','hi'])
    for base in [1,0]:
        for j in [0,1,2,3,4,6,7]:
            d=(a[2]-a[base])[:,:,2,j]
            if j<5:
                d=d[:,:24];ix=np.hstack([rng.integers(i,i+6,(10000,6)) for i in range(0,24,6)])
            else:
                d=d[:,12:18];ix=rng.integers(0,6,(10000,6))
            ci=np.quantile(d.mean(0)[ix].mean(1),[.025,.975])
            w.writerow(['A5-'+models[base],names[j],'pilot' if j<5 else 'T1c',*d.mean(1),d.mean(),*ci])
            if base==1:print(names[j],d.mean(1).round(4),ci.round(4))
