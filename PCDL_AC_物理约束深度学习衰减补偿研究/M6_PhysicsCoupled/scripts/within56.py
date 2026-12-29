from stats import *
data=read(R/'vs56_sections.csv')
out=[]
for split in ['standard','H']:
    for arch in ['M2','M4']:
        def vec(arm):
            rows=[r for r in data if r['split']==split and arch+'_'+arm in r['name']]
            return np.array([[float(r['snr']),float(r['beta'])] for r in rows]).reshape(3,-1,2)
        a=vec('full')-vec('base')
        d=a.mean(0)
        rng=np.random.default_rng(61221)
        ids=np.column_stack([rng.choice(g,(10000,len(g))) for g in np.array_split(np.arange(len(d)),4 if split=='standard' else 1)])
        lo,hi=np.quantile(d[ids].mean(1),[.025,.975],axis=0)
        for i,k in enumerate(['snr','beta']):
            out.append(dict(split=split,arch=arch,metric=k,delta=d[:,i].mean(),lo=lo[i],hi=hi[i],seed1=a[0,:,i].mean(),seed2=a[1,:,i].mean(),seed3=a[2,:,i].mean()))
export('vs56_within.csv',out)
