from core import check,json,np,Path,csv
check()
R=Path('results')
def rows(name):
    with open(R/(name+'.csv')) as f:return list(csv.DictReader(f))
m=json.load(open('data/test_meta.json'))
assert len(m)==len(set(a['refl_sha256'] for a in m))==240
D={}
for seed in range(61001,61004):
    for a in rows(str(seed)):
        p=int(a['parent']);s=int(a['start']);reg=int(a['regime'])
        assert seed==int(a['seed']) and s==m[p]['start']==[0,32,64,96,48][p//48] and reg==m[p]['regime']==p%48//12
        key=seed,p,a['model'],a['arm']
        assert key not in D
        D[key]=v={k:float(x) for k,x in a.items() if k not in ['arm','model']}
        assert np.isfinite(list(v.values())).all()
        for prefix in ('','clean_'):
            t=np.clip(s/32-1,0,1);q=t*np.clip((.54-v[prefix+"est"])/.22,0,1);n=np.clip((.54-v[prefix+'proxy'])/.22,0,1)
            assert abs(v[prefix+'gate']-dict(raw=0,fixed=1,time=t,noiseOnly=n,adaptive=t*n,cal=q,half=q)[a['arm']])<1e-6
assert len(D)==10080
for (seed,p,model,arm),v in D.items():
    raw=D[seed,p,model,'raw']
    assert all(v[k]==raw[k] for k in ['beta','prefix_ms','proxy','actual_noise'])
    if v['gate']==v['clean_gate']==0:
        assert all(v[k]==raw[k] for k in ['snr','noise','phase','change','deep'])
    assert abs(v['proxy']**2-v['physics']**2-v['reconstruction']**2-v['actual_noise']**2-2*(v['mr']-v['mn']-v['rn']))<1e-5
    if arm!='half':assert abs(v['change']-v['gate']*D[seed,p,model,'fixed']['change'])<1e-5
for f in R.glob('case*.npz'):
    a=np.load(f);p=int(f.stem[4:])
    g=D[61001,p,'E','adaptive']['gate']
    assert np.allclose(a['adaptive'],a['raw']+g*(a['fixed']-a['raw']),atol=1e-6)
    for k in ['raw','fixed','adaptive','cal','half']:
        val=20*np.log10(np.linalg.norm(a['truth'])/np.linalg.norm(a[k]-a['truth']))
        assert abs(val-D[61001,p,'E',k]['snr'])<1e-4
print('PASS frozen hashes, metadata, 10080 rows, paired gates, case arrays')
rng=np.random.default_rng(62281202)
stats={}
for gr in ['0','128','256','384','strong','192']:
    ids=[p for p in range(240) if (96<=p<192 and p%48>=36 if gr=='strong' else str([0,128,256,384,192][p//48])==gr)]
    ix=np.hstack([rng.integers(h,h+12,(10000,12)) for h in range(0,len(ids),12)])
    for r in rows('paired'):
        if r['group']!=gr or r['model']!='E' or r['pair'] not in ['adaptive-raw','adaptive-fixed','cal-raw','cal-fixed','cal-adaptive','half-cal']:continue
        metric=r['metric'];k='snr' if metric=='tail' else metric
        def calc(arm):
            key=('err1' if arm=='cal' else 'err0') if k=='mae' else k
            a=np.array([[D[s,p,'E',arm][key] for p in ids] for s in range(61001,61004)])
            if metric!='tail':return a.mean(),a[:,ix].mean((0,2))
            n=3 if gr=='strong' else 5
            return np.sort(a)[:,:n].mean(),np.sort(a[:,ix])[:,:,:n].mean((0,2))
        (a,x),(b,y)=map(calc,r['pair'].split('-'))
        vals=[a-b,*np.quantile(x-y,[.025,.975])]
        assert np.allclose(vals,[float(r[j]) for j in ['mean','lo','hi']],atol=1e-9)
        stats[gr,r['pair'],metric]=vals

gate=json.load(open(R/'gate.json'))
for arm in ['adaptive','cal']:
    def pick(k='snr',g='256',ref='raw'):return stats[g,arm+'-'+ref,k]
    z=pick()
    tests=[z[0]>=.2,z[1]>0,sum(sum(D[s,p,'E',arm]['snr']-D[s,p,'E','raw']['snr'] for p in range(96,144))>0 for s in range(61001,61004))>=2,pick('phase')[2]<=2,pick('noise')[2]<=.1,pick('tail')[1]>=-.2,pick(g='0')[0]>=-.05,pick(g='strong')[1]>=-.05,pick('noise','strong')[2]<=.02,pick('noise','strong','fixed')[2]<0,pick('snr','strong','fixed')[0]>=0]

    assert tests==list(gate['checks'][arm].values())
z=[stats[g,'cal-adaptive','snr'][1] for g in ['384','256']]
assert [z[0]>0,z[1]>=-.05]+[stats[g,'cal-adaptive','mae'][2]<0 for g in ['256','384']]==list(gate['checks']['extra'].values())
z=[stats[g,'half-cal','snr'][1] for g in ['384','256']]
assert [max(z)>0,min(z)>=-.05,stats['strong','half-cal','noise'][2]<=.01]==list(gate['checks']['step'].values())
assert all(all(d.values()) for d in gate['checks'].values())==gate['proceed']
assert len(rows('field'))==48 and len(rows('timing'))==60
assert not set(json.load(open('data/history.json'))).intersection(v['refl_sha256'] for v in m)
from calibration import features
fit=np.load(R/'calibration.npz');X,Y=fit['X'],fit['Y']
cfg=json.load(open('cal.json'))
Z=(X-X.mean(0))/X.std(0)
assert np.allclose(np.linalg.lstsq(np.vstack((Z,np.eye(15))),np.r_[Y-Y.mean(),np.zeros(15)],rcond=None)[0],cfg['coef'])
f=np.load('data/test.npz');obs=f['D_obs'];clean=f['D_clean_att']
for p in range(240):
    s=m[p]['start'];y,c=[v[p:p+1,s:s+256] for v in [obs,clean]]
    for seed in range(61001,61004):
        v=D[seed,p,'E','cal']
        assert abs(np.linalg.norm(y-c)/np.linalg.norm(y)-v['actual_noise'])<1e-5
        for sample,prefix in [(y,''),(c,'clean_')]:
            x=features(sample,s,np.array([v[prefix+'proxy']]))
            est=np.clip((x-cfg['mean'])/cfg['sd']@cfg['coef']+cfg['offset'],0,1)
            assert abs(est.item()-v[prefix+'est'])<1e-4
print('PASS calibration refit, history, true noise, E intervals and decisions',gate)
