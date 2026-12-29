from pathlib import Path
import csv,json,numpy as np,itertools
R=Path('results')
def read(k):
    with open(R/(str(k)+'.csv')) as f:return list(csv.DictReader(f))
def save(k,rows):
    with open(R/(k+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
groups={'0':np.arange(48),'256':np.arange(48,96),'384':np.arange(96,144),'late':np.arange(48,144),'strong':np.r_[84:96,132:144]}
keys='snr phase noise change deep cleanSNR beta misfit residual bound'.split()
cube=['pred','trueQ','hist','both','edge','qe','he','full']
def summarize():
    rows=sum([read(k) for k in range(61001,61004)],[])
    arms=list(dict.fromkeys(r['arm'] for r in rows))
    assert len(arms)==18
    vals={}
    for arm in arms:
        v=[r for r in rows if r['arm']==arm]
        assert [int(r['parent']) for r in v]==list(range(144))*3
        vals[arm]=np.array([[float(r[k]) for k in keys] for r in v]).reshape(3,144,-1)
    rng=np.random.default_rng(64291202);means=[];stats=[];detail=[]
    for group,ids in groups.items():
        n=len(ids)
        ix=np.column_stack([rng.choice(g,(10000,6)) for g in np.arange(n//2).reshape(-1,6)])
        freq=np.zeros((10000,n//2))
        np.add.at(freq,(np.arange(10000)[:,None],ix),2/n)
        def report(label,metric,x):
            z=x.mean(0).reshape(-1,2).mean(1)
            lo,hi=np.percentile(freq@z,[2.5,97.5])
            stats.append(dict(group=group,contrast=label,metric=metric,mean=x.mean(),lo=lo,hi=hi,**dict(zip(['s1','s2','s3'],x.mean(1)))))
        A={k:v[:,ids] for k,v in vals.items()}
        for k,v in A.items():
            means.append(dict(group=group,arm=k,**dict(zip(keys,v.mean((0,1))))))
            if group in ['0','256','384']:
                for j in range(4):
                    detail.append(dict(group=group,regime=j,arm=k,**dict(zip(keys,v[:,12*j:12*j+12].mean((0,1))))))
        pairs=[(a,'pred') for a in arms if a not in ['pred','raw']]+[('pred',a) for a in ['raw','q60','mean','swap','constant','smooth','jitter','low','high']]+[('noNoise','full'),('q60','constant'),('both','hist'),('full','he'),('full','both'),('full','qe'),('he','edge'),('qe','edge')]
        for a,b in pairs:
            for j,k in enumerate(keys):
                if k=='bound' or ('raw' in (a,b) and j>=6):continue
                report(a+'-'+b,k,A[a][:,:,j]-A[b][:,:,j])
        for j,k in enumerate(['snr','phase','noise','change','deep','cleanSNR']):
            for bit,tag in [(1,'Q'),(2,'history'),(4,'boundary')]:
                contributions=[]
                for perm in itertools.permutations([1,2,4]):
                    i=sum(perm[:perm.index(bit)])
                    contributions.append(A[cube[i+bit]][:,:,j]-A[cube[i]][:,:,j])
                report('Shapley_'+tag,k,np.mean(contributions,axis=0))
    save('means',means);save('paired',stats);save('regime',detail)
    def v(c,g='late',k='snr',f='lo'):
        return float(next(a for a in stats if (a['group'],a['contrast'],a['metric'])==(g,c,k))[f])
    indep={k:v('pred-'+k)>0 for k in ['q60','mean','swap']}
    c='trueQ-pred'
    train=dict(gain=v(c,f='mean')>=.2,win256=v(c,'256')>0,win384=v(c,'384')>0,strong=v(c,'strong')>=-.05,noise=v(c,'strong','noise','hi')<=.02)
    redesign={k:v(k+'-pred',f='mean')>=.2 and v(k+'-pred')>0 for k in ['hist','edge']}
    gate=dict(proceed=all(train.values()),train=train,spatial=all(indep.values()),controls=indep,redesign=redesign)
    print(gate);(R/'gate.json').write_text(json.dumps(gate,indent=2))
if __name__=='__main__':summarize()
