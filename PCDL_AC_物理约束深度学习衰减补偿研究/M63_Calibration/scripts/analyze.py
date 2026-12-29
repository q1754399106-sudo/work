import csv,numpy as np,json
from pathlib import Path
R=Path('results')
def read(n):
    with open(R/(n+'.csv')) as f:return list(csv.DictReader(f))
def write(n,rows):
    with open(R/(n+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def tail(v):return np.sort(v,axis=-1)[...,:3].mean(-1)
data=sum([read(str(k)) for k in range(61001,61004)],[])
rng=np.random.default_rng(62281202)
means=[];stats=[];detail=[]
keys='snr phase noise beta prefix_ms change deep gate clean_gate proxy clean_proxy actual_noise est clean_est err0 err1 physics reconstruction mr mn rn'.split()
arms=['raw','fixed','time','noiseOnly','adaptive','cal','half']
for group in ['0','128','256','384','strong','192']:
    ids=np.r_[132:144,180:192] if group=='strong' else np.arange(48)+(192 if group=="192" else 48*(int(group)//128))
    n=len(ids);k=(n+9)//10
    ix=np.column_stack([rng.choice(g,(10000,12)) for g in np.arange(n).reshape(-1,12)])
    def bottom(x):return np.sort(x,axis=-1)[...,:k].mean(-1)
    for model in ['E','F52']:
        A={}
        for arm in arms:
            rows=[r for r in data if r['model']==model and r['arm']==arm and int(r['parent']) in ids]
            assert [int(r['parent']) for r in rows]==list(ids)*3
            a=A[arm]=np.array([[float(r[j]) for j in keys] for r in rows]).reshape(3,n,-1)
            means.append(dict(model=model,group=group,arm=arm,**dict(zip(keys,a.mean((0,1)))),tail=bottom(a[:,:,0]).mean()))
            for h in range(0,n,12):
                detail.append(dict(model=model,group=group,regime=ids[h]%48//12,ms=[0,128,256,384,192][ids[h]//48],arm=arm,**dict(zip(keys,a[:,h:h+12].mean((0,1))))))
        for left,right in [(b,'raw') for b in arms[1:]]+[('adaptive',b) for b in arms[1:4]]+[(k,j) for k in ["cal","half"] for j in arms[1:arms.index(k)]]:
            a,b=A[left],A[right]
            for metric in ['snr','phase','noise','deep','tail']+(['mae'] if (left,right)==('cal','adaptive') else []):
                if metric=='tail':
                    v=bottom(a[:,:,0])-bottom(b[:,:,0])
                    sample=(bottom(a[:,:,0][:,ix])-bottom(b[:,:,0][:,ix])).mean(0)
                else:
                    z=a[:,:,keys.index("err1")]-b[:,:,keys.index("err0")] if metric=="mae" else (a-b)[:,:,keys.index(metric)]
                    v=z.mean(1);sample=z.mean(0)[ix].mean(1)
                lo,hi=np.percentile(sample,[2.5,97.5])
                stats.append(dict(model=model,group=group,pair=left+'-'+right,metric=metric,mean=v.mean(),lo=lo,hi=hi,s1=v[0],s2=v[1],s3=v[2]))
write('means',means);write('paired',stats);write('regime',detail)

def get(pair,group,metric='snr'):
    return next(a for a in stats if (a['group'],a['model'],a['pair'],a['metric'])==(group,'E',pair,metric))
def original(k):
    a=get(k+'-raw','256')
    def v(g,j,r='raw'):return get(k+'-'+r,g,j)
    return dict(mean=a['mean']>=.2,lower=a['lo']>0,seeds=sum(a[j]>0 for j in ['s1','s2','s3'])>=2,phase=v('256','phase')['hi']<=2,noise=v('256','noise')['hi']<=.1,tail=v('256','tail')['lo']>=-.2,standard=v('0','snr')['mean']>=-.05,strongSNR=v('strong','snr')['lo']>=-.05,strongNoise=v('strong','noise')['hi']<=.02,vsFixedNoise=v('strong','noise','fixed')['hi']<0,vsFixedSNR=v('strong','snr','fixed')['mean']>=0)
L=['256','384']
h=[get('half-cal',g)['lo'] for g in L]
groups=dict(adaptive=original('adaptive'),cal=original('cal'),extra=dict(recover=get('cal-adaptive','384')['lo']>0,preserve=get('cal-adaptive','256')['lo']>=-.05,**{'mae'+g:get('cal-adaptive',g,'mae')['hi']<0 for g in L}),step=dict(improve=max(h)>0,preserve=min(h)>=-.05,safe=get('half-cal','strong','noise')['hi']<=.01))
out=dict(proceed=all(all(d.values()) for d in groups.values()),checks={k:{j:bool(x) for j,x in d.items()} for k,d in groups.items()})
print(out);(R/'gate.json').write_text(json.dumps(out,indent=2))
