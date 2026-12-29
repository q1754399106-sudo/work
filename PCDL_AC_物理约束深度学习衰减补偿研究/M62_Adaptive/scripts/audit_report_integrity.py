from core import check,json,np,Path,csv
check()
R=Path('results')
def rows(name):
    with open(R/(name+'.csv')) as f:return list(csv.DictReader(f))
m=json.load(open('data/test_meta.json'))
assert len(m)==len(set(a['refl_sha256'] for a in m))==192
D={}
for seed in range(61001,61004):
    for a in rows(str(seed)):
        p=int(a['parent']);s=int(a['start']);reg=int(a['regime'])
        assert seed==int(a['seed']) and s==m[p]['start']==p//48*32 and reg==m[p]['regime']==p%48//12
        key=seed,p,a['model'],a['arm']
        assert key not in D
        D[key]=v={k:float(x) for k,x in a.items() if k not in ['arm','model']}
        assert np.isfinite(list(v.values())).all()
        for prefix in ('','clean_'):
            t=int(s>=64);n=np.clip((.54-v[prefix+'proxy'])/.22,0,1)
            assert abs(v[prefix+'gate']-dict(raw=0,fixed=1,time=t,noiseOnly=n,adaptive=t*n)[a['arm']])<1e-6
assert len(D)==5760
for (seed,p,model,arm),v in D.items():
    raw=D[seed,p,model,'raw']
    assert all(v[k]==raw[k] for k in ['beta','prefix_ms','proxy','actual_noise'])
    if v['gate']==v['clean_gate']==0:
        assert all(v[k]==raw[k] for k in ['snr','noise','phase','change','deep'])
    assert abs(v['change']-v['gate']*D[seed,p,model,'fixed']['change'])<1e-5
for f in R.glob('case*.npz'):
    a=np.load(f);p=int(f.stem[4:])
    g=D[61001,p,'E','adaptive']['gate']
    assert np.allclose(a['adaptive'],a['raw']+g*(a['fixed']-a['raw']),atol=1e-6)
    for k in ['raw','fixed','adaptive']:
        val=20*np.log10(np.linalg.norm(a['truth'])/np.linalg.norm(a[k]-a['truth']))
        assert abs(val-D[61001,p,'E',k]['snr'])<1e-4
print('PASS frozen hashes, metadata, 5760 rows, paired gates, case arrays')
rng=np.random.default_rng(62281202)
stats={}
for gr in ['0','128','256','384','strong']:
    ids=[p for p in range(192) if (p>=96 and p%48>=36 if gr=='strong' else str(p//48*128)==gr)]
    ix=np.hstack([rng.integers(h,h+12,(10000,12)) for h in range(0,len(ids),12)])
    for r in rows('paired'):
        if r['group']!=gr or r['model']!='E' or r['pair'] not in ['adaptive-raw','adaptive-fixed']:continue
        metric=r['metric'];k='snr' if metric=='tail' else metric
        def calc(arm):
            a=np.array([[D[s,p,'E',arm][k] for p in ids] for s in range(61001,61004)])
            if metric!='tail':return a.mean(),a[:,ix].mean((0,2))
            n=3 if gr=='strong' else 5
            return np.sort(a)[:,:n].mean(),np.sort(a[:,ix])[:,:,:n].mean((0,2))
        (a,x),(b,y)=map(calc,r['pair'].split('-'))
        vals=[a-b,*np.quantile(x-y,[.025,.975])]
        assert np.allclose(vals,[float(r[j]) for j in ['mean','lo','hi']],atol=1e-9)
        stats[gr,r['pair'],metric]=vals
def pick(k='snr',g='256',ref='raw'):return stats[g,'adaptive-'+ref,k]
z=pick()
tests=[z[0]>=.2,z[1]>0,sum(sum(D[s,p,'E','adaptive']['snr']-D[s,p,'E','raw']['snr'] for p in range(96,144))>0 for s in range(61001,61004))>=2,pick('phase')[2]<=2,pick('noise')[2]<=.1,pick('tail')[1]>=-.2,pick(g='0')[0]>=-.05,pick(g='strong')[1]>=-.05,pick('noise','strong')[2]<=.02,pick('noise','strong','fixed')[2]<0,pick('snr','strong','fixed')[0]>=0]
gate=json.load(open(R/'gate.json'))
assert tests==list(gate['checks'].values()) and all(tests)==gate['proceed']
assert len(rows('field'))==36 and len(rows('timing'))==60
print('PASS independent E intervals and decisions',gate)
